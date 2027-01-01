#include "server-context.h"
#include <atomic>
#include <thread>
#include "base64.hpp"
#include "server-chat.h"
#include "server-common.h"
#include "server-decision.h"
#include "server-http.h"
#include "server-spec-escalate.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-realtime.h"
#include "server-schema.h"
#include "server-slot-sched.h"
#include "server-stream.h"

#include "build-info.h"
#include "common.h"
#include "fit.h"
#include "llama.h"
#include "llama-cacheblend.h"
#include "llama-cls-v2.h"
#include "llama-deepconf.h"
#include "llama-kvzip.h"
#include "fast-cache.h"
#include "llama-judi-verify.h"
#include "llama-suffix-tree.h"
#include "../../src/llama-ext.h" // staging API: llama_get_embeddings_pool_span
#include "log.h"
#include "sampling.h"
#include "fly-verify.h"
#include "speculative.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "base64.hpp"
#include "s3-model-cache.h"
#include "server-db.h"
#include "gguf.h"
#include "../../src/llama-tp-cmd.h" // tp_ckpt_enabled (prefix reuse under tensor parallelism)

#include <algorithm>
#include <cstddef>
#include <cinttypes>
#include <deque>
#include <exception>
#include <memory>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <utility>

// fix problem with std::min and std::max
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

constexpr int HTTP_POLLING_SECONDS = 1;

extern bool common_llg_can_compile(const llama_vocab * vocab, const char * grammar_kind,
                                   const char * grammar_data, bool * out_cache_hit);
extern bool common_llg_last_init_cache_hit();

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


static common_speculative_output_limits server_output_limits(const common_params & params) {
    if (!params.mmproj.path.empty()) {
        const auto mcaps = mtmd_get_cap_from_file(params.mmproj.path.c_str());
        if (mcaps.gen_audio) {
            // some TTS models decode with embeddings output for the whole batch
            return { params.n_batch, params.n_batch };
        }
    }

    if (params.embedding ||
            (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED && params.pooling_type != LLAMA_POOLING_TYPE_NONE)) {
        return { params.n_batch, 1 };
    }

    auto result = common_speculative_get_output_limits(
            params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));

    // Reserve output capacity for OpenAI `prediction.content` (FastApply) drafting up to
    // 127 draft tokens (+1 anchor = 128 outputs) bounded by n_ubatch and n_batch, even when
    // the server is launched without `--spec-type` or with small `--spec-draft-n-max` (e.g. MTP=2).
    // At high concurrency with backend sampling (n_parallel >= 8), keep per_seq at the speculative
    // limit so build_sampling does not multiply graph nodes by n_parallel * 128.
    if (!params.sampling.backend_sampling || params.n_parallel < 8) {
        const int32_t ubatch_eff = params.n_ubatch > 0
                ? std::min<int32_t>(params.n_ubatch, params.n_batch)
                : params.n_batch;
        const int32_t fastapply_per_seq = std::min<int32_t>(ubatch_eff, 128);
        result.per_seq = std::min<int32_t>(params.n_batch, std::max<int32_t>(result.per_seq, fastapply_per_seq));
        result.total   = std::min<int32_t>(params.n_batch, std::max<int32_t>(result.total, result.per_seq));
    }

    result.total   = std::max<int32_t>(1, result.total);
    result.per_seq = std::max<int32_t>(1, result.per_seq);
    return result;
}

// a checkpoint restore dropped tokens the target had accepted - re-accept them rather than verify again
static std::vector<llama_token> server_accept_replay(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    for (size_t i = 0; i < draft.size(); ++i) {
        // the token is discarded - the call is what advances the sampler over this position
        common_sampler_sample(smpl, ctx, idxs[i]);
        common_sampler_accept(smpl, draft[i], true);
        result.push_back(draft[i]);
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// Classify whether a sampler chain qualifies for the batched 2D GPU path:
//   - pure greedy: 1 active "greedy" stage (with optional no-op "?..." stages)
//   - 2D top-k prefilter: first active stage is "top-k" (1 <= top_k <= 256), n_probs == 0,
//     and all remaining active stages are pure post-top-k stages.
static bool server_sampler_chain_is_batched_2d_eligible(
        llama_sampler                * chain,
        const common_params_sampling & sp,
        bool                         & out_is_pure_greedy) {
    out_is_pure_greedy = false;
    if (!chain) {
        return false;
    }

    auto strip_prefix = [](const char * name) -> const char * {
        if (!name) {
            return "";
        }
        if (name[0] == '+' || name[0] == '-') {
            return name + 1;
        }
        return name;
    };

    auto is_post_topk = [](const char * base) -> bool {
        return std::strcmp(base, "top-k")       == 0 ||
               std::strcmp(base, "top-p")       == 0 ||
               std::strcmp(base, "min-p")       == 0 ||
               std::strcmp(base, "typical")     == 0 ||
               std::strcmp(base, "temp")        == 0 ||
               std::strcmp(base, "temp-ext")    == 0 ||
               std::strcmp(base, "xtc")         == 0 ||
               std::strcmp(base, "mirostat")    == 0 ||
               std::strcmp(base, "mirostat-v2") == 0 ||
               std::strcmp(base, "adaptive-p")  == 0 ||
               std::strcmp(base, "dist")        == 0 ||
               std::strcmp(base, "greedy")      == 0;
    };

    const int n = llama_sampler_chain_n(chain);
    int         n_active   = 0;
    const char * first_base = nullptr;
    bool        all_post_topk_ok = true;

    for (int i = 0; i < n; ++i) {
        const llama_sampler * s = llama_sampler_chain_get(chain, i);
        const char * raw = s ? llama_sampler_name(s) : nullptr;
        if (!raw || raw[0] == '?') {
            continue;
        }
        const char * base = strip_prefix(raw);
        if (n_active == 0) {
            first_base = base;
        } else if (!is_post_topk(base)) {
            all_post_topk_ok = false;
        }
        ++n_active;
    }

    if (n_active == 1 && first_base != nullptr && std::strcmp(first_base, "greedy") == 0) {
        out_is_pure_greedy = true;
        return server_sampling_is_pure_greedy(sp) && sp.n_probs == 0;
    }

    if (n_active >= 1 && first_base != nullptr && std::strcmp(first_base, "top-k") == 0 && all_post_topk_ok) {
        return sp.top_k >= 1 && sp.top_k <= 256 && sp.n_probs == 0;
    }

    return false;
}

// synthetic draft verification for benchmarking - accept draft tokens at random instead of by match with the target
// on replay the draft was already accepted before a context checkpoint restore, so repeat the same decisions
static std::vector<llama_token> server_sample_and_accept_synth(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft,
        const std::vector<double> & synth_probs,
        std::mt19937 & rng,
        bool is_replay) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);
    GGML_ASSERT(synth_probs.size() >= draft.size());

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    for (size_t i = 0; i < draft.size(); ++i) {
        const llama_token id = common_sampler_sample(smpl, ctx, idxs[i]);
        const bool accept = is_replay || dist(rng) < synth_probs[i];
        // do not accept a drafted EOG token - it would end the generation early
        // on replay the last token is from the target and can be EOG, so skip this check
        if (accept && (is_replay || !llama_vocab_is_eog(vocab, draft[i]))) {
            // synthetic draft tokens do not advance grammar or reasoning state
            // the last replay token is from the target and must advance both
            const bool is_replay_target = is_replay && i + 1 == draft.size();
            common_sampler_accept(smpl, draft[i], is_replay_target);
            result.push_back(draft[i]);
            continue;
        }

        common_sampler_accept(smpl, id, true);
        result.push_back(id);
        return result;
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}


// state diagram: https://github.com/ggml-org/llama.cpp/pull/9283
enum slot_state {
    SLOT_STATE_IDLE,
    SLOT_STATE_WAIT_OTHER, // after assigning a task, but waiting for the parent or donor slot to process prompt
    SLOT_STATE_STARTED,    // after assigning a task and about to process prompt
    SLOT_STATE_PROCESSING_PROMPT,
    SLOT_STATE_DONE_PROMPT,
    SLOT_STATE_GENERATING,
    SLOT_STATE_PREEMPTED,  // KV cells freed because the cache was full
};

struct server_slot; // forward declaration

struct server_batch {
    common_batch view; // the rendered sub-batch [off, off + n_tokens), see render()

    struct token {
        int32_t id_slot;
        llama_token token;
        std::array<llama_pos, GGML_MROPE_SECTIONS> pos; // only pos[0] is used for text tokens
        bool output;
        bool is_prompt; // for stats tracking
        int32_t span = 0;
        int32_t span_type = 0;
        int32_t attn_scope = 0;
        int32_t i_embd = -1; // row in embd, -1 if this is a token
    };
    std::vector<token> tokens;
    int32_t n_tokens_alloc = 0;
    int32_t n_embd = 0;

    // track if given slot can be batched with slots already in the batch
    server_slot * slot_batched = nullptr;

    // embedding entries, they can be mixed with tokens if the context supports it
    std::vector<float> embd; // n_embd per row

    float  alora_scale       = -1.0f;
    size_t alora_disabled_id = 0;

    void init(llama_context * ctx, int32_t n_tokens_alloc, int32_t n_embd) {
        this->n_tokens_alloc = n_tokens_alloc;
        this->n_embd = n_embd;
        view = common_batch(ctx);
        tokens.reserve(n_tokens_alloc);
    }

    bool add(int32_t id_slot, llama_token token, llama_pos pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, token, { pos, 0, 0, 0 }, output, is_prompt });
        return true;
    }

    // embd_in has n_embd values, pos has GGML_MROPE_SECTIONS values
    bool add_embd(int32_t id_slot, const float * embd_in, const llama_pos * pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, LLAMA_TOKEN_NULL, { pos[0], pos[1], pos[2], pos[3] }, output, is_prompt });
        tokens.back().i_embd = (int32_t) (embd.size() / n_embd);
        embd.insert(embd.end(), embd_in, embd_in + n_embd);
        return true;
    }

    bool has_embd() const {
        return !embd.empty();
    }

    void clear() {
        tokens.clear();
        embd.clear();
        view.clear();
        slot_batched      = nullptr;
        alora_scale       = -1.0f;
        alora_disabled_id = 0;
    }

    int32_t size() const {
        return (int32_t)tokens.size();
    }

    // remove the entries after the first n
    void truncate(int32_t n) {
        GGML_ASSERT(n >= 0 && n <= size());
        for (int32_t i = n; i < size(); i++) {
            if (tokens[i].i_embd >= 0) {
                embd.resize((size_t) tokens[i].i_embd * n_embd);
                break;
            }
        }
        tokens.resize(n);
    }

    // remove the entries of a slot from index `from` on, only for slots that feed tokens, not embeddings
    void remove_slot(int32_t id_slot, int32_t from) {
        tokens.erase(std::remove_if(tokens.begin() + from, tokens.end(), [&](const auto & t) {
            GGML_ASSERT(t.id_slot != id_slot || t.i_embd < 0);
            return t.id_slot == id_slot;
        }), tokens.end());
    }

    void set_output(int32_t idx, bool output) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].output = output;
    }

    void set_span(int32_t idx, int32_t span, int32_t type) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].span      = span;
        tokens[idx].span_type = type;
    }

    void set_attn_scope(int32_t idx, int32_t scope) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].attn_scope = scope;
    }

    // render the sub-batch [off, off + n_tokens) into view, index i in view is index off + i here
    void render(int32_t off, int32_t n_tokens) {
        GGML_ASSERT(off >= 0 && off < size());
        GGML_ASSERT(n_tokens > 0 && off + n_tokens <= size());

        view.clear();
        for (int32_t i = off; i < off + n_tokens; i++) {
            const auto & t = tokens[i];
            if (t.i_embd >= 0) {
                view.add_embd({ embd.data() + (size_t) t.i_embd * n_embd, 1, (size_t) n_embd }, t.pos.data(), t.id_slot, t.output);
            } else {
                view.add(t.token, t.pos[0], t.id_slot, t.output);
            }
            view.tokens.back().span       = t.span;
            view.tokens.back().span_type  = t.span_type;
            view.tokens.back().attn_scope = t.attn_scope;
        }
    }
};

struct server_slot {
    int id;

    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;

    common_memory mem;

    // multimodal
    mtmd_context * mctx = nullptr;
    mtmd::batch_ptr mbatch = nullptr;

    bool spec_needs_checkpoint = false; // true for recurrent/hybrid models
    int32_t spec_rollback_max  = 0;
    void * spec_checkpoint = nullptr;

    // Cross-precision speculative escalation engine session (--spec-escalate)
    std::unique_ptr<server_spec_escalate_session> spec_escalate;
    bool spec_escalate_active = false;

    struct tts_ctx {
        mtmd_helper::gen_audio ctx;
        std::vector<float> h_state_prompt; // the first h_state after step_prompt done
        const float * h_state;
        llama_token   sampled;
        int32_t       n_decoded;
        bool          stop;
        bool is_supported() const {
            return ctx.valid();
        }
        void reset() {
            ctx.reset();
            h_state_prompt.clear();
            h_state   = nullptr;
            sampled   = LLAMA_TOKEN_NULL;
            n_decoded = 0;
            stop      = false;
        }
    };
    tts_ctx tts;


    // speculative decoding
    common_speculative * spec;

    llama_tokens spec_draft;

    // draft candidates per token in spec_draft; only draft-simple and draft-mtp fill it
    std::vector<std::vector<llama_token_data>> spec_draft_q;
    // optional DDTree speculative verification tree (single-seq mode)
    common_speculative_verify_tree spec_tree;
    llama_pos                      spec_tree_pos0 = 0;
    // FLy (ICLR 2026) entropy-gated verifier state (--spec-fly)
    std::unique_ptr<common_fly_verifier> spec_fly;
    // JuDi / FSD training-free KL-divergence relaxed verifier state (--spec-judi-kl)
    struct judi_state_deleter {
        void operator()(llama_judi_state * s) const { delete s; }
    };
    std::unique_ptr<llama_judi_state, judi_state_deleter> spec_judi;
    llama_judi_config spec_judi_cfg = llama_judi_config_default();
    llama_tokens spec_prompt;
    std::vector<int32_t> spec_i_batch;
    common_prompt_checkpoint spec_ckpt;
    bool spec_is_replay = false;
    std::mt19937 spec_synth_rng;

    // Zero-VRAM CPU SuffixDecoding + OpenAI prediction (FastApply) + llguidance Jump-Forward state
    std::unique_ptr<llama_suffix_tree, void (*)(llama_suffix_tree *)> suffix_tree{
        nullptr, &llama_suffix_tree_destroy
    };
    llama_suffix_match suffix_last_match{};
    bool               suffix_draft_active        = false;
    bool               spec_draft_from_prediction = false;
    bool               ctx_tgt_can_seq_rm         = false;
    bool               ctx_tgt_can_ckpt_rollback  = false;
    bool               spec_ckpt_full_flags       = false;
    int32_t            pred_accepted_tokens       = 0;
    int32_t            pred_rejected_tokens       = 0;
    size_t             pred_replay_orig_draft     = 0;
    llama_tokens       ff_batch_tokens;
    uint64_t           ff_tokens_injected         = 0;
    uint64_t           ff_jumps                   = 0;
    bool               llg_grammar_cache_hit      = false;
    // Batched rollout sampling telemetry & thread-local reusable scratch buffer (zero per-step allocs)
    int32_t            n_batch_slots_max          = 1;
    int64_t            t_sampling_us              = 0;
    std::vector<llama_token_data> sample_cur_buf;

    // TODO: move members that belong to the task (such as `generated`, `has_new_line`) to task_results_state
    //       see https://github.com/ggml-org/llama.cpp/pull/18283#issuecomment-3710175837
    std::unique_ptr<const server_task> task;
    std::unique_ptr<const server_task> task_prev; // used for debugging

    // used to determine the slot that has been used the longest
    int64_t t_last_used = -1;

    // generation props
    int32_t n_ctx   = 0;  // context size per slot
    int32_t n_keep  = 0;
    int32_t i_batch = -1;

    // effective generation limit for the current task, -1 means unlimited
    int32_t n_predict_max = -1;

    size_t last_nl_pos = 0;

    common_chat_input generated;
    std::string  debug_generated_text;
    llama_tokens generated_tokens;
    size_t n_sent_text = 0; // number of sent text character (i.e. handle partial UTF-8 on streaming)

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

    // TiDAR single-forward checkpointed hybrid AR-verify + bidirectional block-diffusion state
    llama_tokens                                tidar_pending_draft;
    std::vector<int32_t>                        tidar_parents;
    std::vector<int32_t>                        tidar_verify_rows;
    std::vector<common_speculative_tidar_block> tidar_blocks;
    int32_t                                     tidar_n_verify = 0;
    llama_pos                                   tidar_pos0     = 0;

    // Hybrid-CLS-v3: Single-stream DeepConf <think> confidence brake (reset per request)
    llama_deepconf_think_brake deepconf_brake;

    // Inkling-2-Loop monotonic dynamic early-exit state (reset per request)
    bool         inkling_seen_think   = false;
    bool         inkling_exited_think = false;
    int32_t      inkling_passes_cur   = 0;
    float        inkling_h_ema        = -1.0f;
    int32_t      inkling_h_steps      = 0;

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

    // the slot waits for the task of another slot to process the start of the prompt, then copies it
    int     id_slot_donor  = -1;
    int     id_task_donor  = -1;
    int32_t n_tokens_donor = 0;

    // the batch of the prompt ends at this point: a waiting slot copies the state from here, -1 if none
    int32_t n_tokens_split = -1;


    // some cells of the sequence may belong to another slot too, they must not be shifted
    // set on both slots by copy_prefix_to(), stays until the sequence is removed
    bool shares_cells = false;
    // KV preemption: tokens to recompute, the state to go back to and the number of releases seen when it was paused
    // the checkpoints stay valid, the recompute makes the same tokens
    llama_tokens preempt_tokens;
    decltype(server_prompt::checkpoints) preempt_checkpoints;
    slot_state   preempt_state = SLOT_STATE_IDLE;
    uint64_t     preempt_epoch = 0;

    bool prompt_save(server_prompt_cache & prompt_cache) const {
        if (prompt.tokens.size() == 0) {
            return false;

        }

        const int64_t t_start = ggml_time_us();

        const size_t cur_size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t cur_size_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

        if (cur_size_tgt == 0) {
            SRV_WRN("%s", " - the context returned no state, prompt not cached\n");
            return false;
        }

        const size_t cur_size = cur_size_tgt + cur_size_dft;

        SRV_TRC(" - saving prompt with length %d, total state size = %.3f MiB (draft: %.3f MiB)\n",
                (int) prompt.tokens.size(), cur_size / (1024.0 * 1024.0), cur_size_dft / (1024.0 * 1024.0));

        auto * cur = prompt_cache.alloc(prompt, cur_size_tgt, cur_size_dft);
        if (cur == nullptr) {
            return false;
        }

        const size_t n_tgt = llama_state_seq_get_data_ext(ctx_tgt, cur->data.main.data(), cur_size_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t n_dft = ctx_dft ? llama_state_seq_get_data_ext(ctx_dft, cur->data.drft.data(), cur_size_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
        if (n_tgt != cur_size_tgt || n_dft != cur_size_dft) {
            SLT_ERR(*this, "%s", "failed to save complete prompt state\n");
            prompt_cache.states.pop_back();
            return false;
        }

        SLT_TRC(*this, "prompt cache save took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);

        return true;

    }

    bool prompt_load(server_prompt_cache & prompt_cache, const server_tokens & tokens, const std::vector<common_adapter_lora_info> & lora_new) {
        bool res = prompt_cache.load(prompt, tokens, lora_new, ctx_tgt, ctx_dft, id, n_ctx);
        if (!res) {
            SLT_WRN(*this, "%s", "failed to load prompt from cache\n");
        }

        return res;
    }

    void prompt_clear() {
        SLT_TRC(*this, "clearing prompt with %zu tokens\n", prompt.tokens.size());

        mem.seq_rm(id, -1, -1);
        if (ctx_tgt) {
            llama_memory_clear_pool_tombstones(llama_get_memory(ctx_tgt), id);
        }

        prompt.clear();

        shares_cells = false;
        cls_context_id.clear();
        cls_pending_materialize       = false;
        cls_pending_tombstones        = false;
        cls_materialize_prefix_tokens = 0;
        cls_materialize_start_us      = 0;

    }

    std::string cls_context_id;
    bool        cls_pending_materialize       = false;
    bool        cls_pending_tombstones        = false;
    size_t      cls_materialize_prefix_tokens = 0;
    int64_t     cls_materialize_start_us      = 0;

    std::vector<common_adapter_lora_info> lora;
    int32_t alora_invocation_start = -1;

    // sampling
    json json_schema;

    common_sampler_ptr smpl;

    llama_token sampled; // in speculative mode, this is the last accepted token

    // for TTS models, this is the embd generated from prev step, decode this to generate next hidden state
    // corresponding to one token position (size = n_embd)
    // for realtime transcription, these are the rows from the last audio stream step (size = n_rows * n_embd)
    std::vector<float> inp_embd;

    // realtime transcription, see SERVER_TASK_TYPE_TRANSCRIBE_RT
    mtmd::audio_stream_ptr audio_stream;
    bool audio_wait = false; // the stream needs more audio before it can produce rows
    std::deque<int64_t> audio_commit_rows; // end row of each non-final commit not yet completed

    // realtime conversation, see SERVER_TASK_TYPE_REALTIME
    std::unique_ptr<server_realtime_slot> rt;

    server_slot_stats stats;

    // accepted tokens per draft position
    // not in server_slot_stats to avoid copying to every task result
    std::vector<uint64_t> n_accepted_per_pos;

    std::function<void(int /* id_slot */)>   callback_on_release;
    std::function<void(const server_slot &)> callback_on_reset; // called before reset()

    // this is for printing timings with slot progress, not part of metrics
    int64_t t_print_last = 0;
    int32_t n_gen_last = 0;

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

        spec_is_replay = false;

        last_nl_pos    = 0;
        generated      = {};
        has_new_line   = false;
        truncated      = false;
        embd_inp_done  = false;
        mem_cleared    = false;
        mem_keep       = false;
        dsv4_capture_at = 0;
        stop           = STOP_TYPE_NONE;
        stopping_word  = "";
        n_sent_text    = 0;

        id_slot_donor  = -1;
        id_task_donor  = -1;
        n_tokens_donor = 0;
        n_tokens_split = -1;

        if (can_speculate()) {
            spec_draft.clear();
            spec_tree.clear();
            spec_i_batch.clear();
            spec_ckpt.clear();
        }
        suffix_draft_active        = false;
        spec_draft_from_prediction = false;
        spec_ckpt_full_flags       = false;
        pred_accepted_tokens       = 0;
        pred_rejected_tokens       = 0;
        pred_replay_orig_draft     = 0;
        ff_batch_tokens.clear();
        ff_tokens_injected         = 0;
        ff_jumps                   = 0;
        llg_grammar_cache_hit      = false;
        n_batch_slots_max          = 1;
        t_sampling_us              = 0;
        if (suffix_tree) {
            llama_suffix_tree_clear_source(suffix_tree.get(), LLAMA_SUFFIX_SRC_PREDICTION);
            llama_suffix_tree_clear_source(suffix_tree.get(), LLAMA_SUFFIX_SRC_PROMPT);
            llama_suffix_tree_clear_source(suffix_tree.get(), LLAMA_SUFFIX_SRC_REPO_CLS);
        }
        if (spec_fly) {
            spec_fly->reset_runtime();
        }
        if (spec_judi) {
            llama_judi_state_reset(spec_judi.get());
        }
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

        tidar_pending_draft.clear();
        tidar_parents.clear();
        tidar_verify_rows.clear();
        tidar_blocks.clear();
        tidar_n_verify      = 0;
        tidar_pos0          = 0;

        inkling_seen_think   = false;
        inkling_exited_think = false;
        inkling_passes_cur   = 0;
        inkling_h_ema        = -1.0f;
        inkling_h_steps      = 0;

        generated_tokens.clear();
        generated_token_probs.clear();

        if (spec_checkpoint) {
            llama_memory_checkpoint_free(spec_checkpoint);
            spec_checkpoint = nullptr;
        }

        json_schema = json();

        preempt_tokens.clear();
        preempt_checkpoints.clear();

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
        deepconf_brake.reset();
        cls_pending_materialize       = false;
        cls_pending_tombstones        = false;
        cls_materialize_prefix_tokens = 0;
        cls_materialize_start_us      = 0;

        task_prev = std::move(task);
        task.reset();

        // note: callback_on_reset() must have run before this, see release()
        stats = {};
        n_accepted_per_pos.clear();

        n_predict_max = -1;

        llama_set_sampler(ctx_tgt, id, nullptr);

        // clear alora start
        alora_invocation_start = -1;

        // clear multimodal state
        mbatch.reset();

        tts.reset();

        audio_stream.reset();
        audio_wait = false;
        audio_commit_rows.clear();
        inp_embd.clear();
        rt.reset();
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

        if (task->params.thinking_forced_open) {
            common_sampler_set_in_think(smpl.get(), true);
        }

        SLT_TRC(*this, "init sampler, took %0.2f ms, tokens: text = %d, total = %d\n",

                (ggml_time_us() - t_start) / 1000.0, n_text, (int) prompt.tokens.size());
    }

    bool need_embd() const {
        GGML_ASSERT(task);
        return task->need_embd();
    }

    bool can_split() const {
        GGML_ASSERT(task);
        // a decision over a non-causal context reads the whole prompt in one batch
        if (task->type == SERVER_TASK_TYPE_DECISION && !llama_get_causal_attn(ctx_tgt)) {
            return false;
        }
        // MTP supports splitting - uses task->need_embd() not need_embd()
        if (!task->need_embd()) {
            return true;
        }
        // if the context does not have a memory module then all embeddings have to be computed within a single ubatch
        if (!llama_get_memory(ctx_tgt)) {
            return false;
        }
        // context can be chunked/split if the pooling type is LAST
        const auto pooling = llama_pooling_type(ctx_tgt);
        if (pooling == LLAMA_POOLING_TYPE_LAST) {
            return true;
        }
        // causal rerankers read the last token and have a KV cache, so they can also be chunked/split.
        if (pooling == LLAMA_POOLING_TYPE_RANK && llama_get_causal_attn(ctx_tgt)) {
            return true;
        }
        // a decision task reads its outputs from the last batch
        if (task->type == SERVER_TASK_TYPE_DECISION) {
            return true;
        }
        return false;
    }

    // set the span and attn scope of the last entry from prompt token i
    void set_batch_decision(server_batch & batch, int32_t i) const {
        const auto & decision = task->decision;
        if (!decision.span.empty() && decision.span[i] != 0) {
            batch.set_span(batch.size() - 1, decision.span[i], decision.span_types[decision.span[i] - 1]);
        }
        if (!decision.attn_scope.empty()) {
            batch.set_attn_scope(batch.size() - 1, decision.attn_scope[i]);
        }
    }

    bool can_batch_with(server_slot & other_slot) const {
        GGML_ASSERT(task);

        // a joint decision head reads the whole batch
        if (!task->decision.span.empty() || !other_slot.task->decision.span.empty()) {
            return false;
        }

        // lfm3 d1 has no memory, its prompt is read as one flat ubatch and the short convs would mix the sequences
        // TODO: batch them along the sequence dimension, this needs ubatches of sequences with unequal lengths
        if (task->decision.no_batching || other_slot.task->decision.no_batching) {
            return false;
        }

        return task->type == other_slot.task->type
            && inp_embd.size() == other_slot.inp_embd.size()
            && are_lora_equal(lora, other_slot.lora);
    }

    // returns -1 if the generation is limitless
    int32_t n_remaining() const {
        return n_predict_max == -1 ? -1 : n_predict_max - (int32_t) stats.n_gen;
    }

    bool has_budget() const {
        return n_predict_max == -1 || n_remaining() > 0;
    }

    bool is_processing() const {
        return state != SLOT_STATE_IDLE;
    }

    bool can_prediction_speculate() const {
        return (ctx_tgt_can_seq_rm || ctx_tgt_can_ckpt_rollback) &&
               task && task->params.has_prediction && !task->params.prediction_tokens.empty();
    }

    bool can_speculate() const {
        return !!spec || can_prediction_speculate();
    }

    bool can_spec_escalate() const {
        return !!spec_escalate;
    }

    // at temp 0 both p and q are point masses, so rejection is the same as sample-and-match
    bool use_spec_rejection() const {
        return task && task->params.sampling.temp > 0.0f;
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
        // note: slot.prompt is not yet expanded with the `id` token sampled above
        //       also, need to leave space for 1 extra token to allow context shifts
        int n_draft_max = n_ctx - prompt.n_tokens() - 2;

        if (n_remaining() > 0) {
            n_draft_max = std::min(n_draft_max, n_remaining() - 1);
        }

        SLT_DBG(*this, "max possible draft: %d\n", n_draft_max);

        return n_draft_max;
    }

    // add sampled token of this slot to the batch, optionally add the speculative draft tokens if any
    void handle_last_sampled_token(server_batch & batch) {
        bool add_ok = true;
        // Batch-inject any deterministic llguidance Jump-Forward prefix tokens in this same forward pass.
        // Check remaining batch capacity and verify batch.add() BEFORE pushing into prompt.tokens so
        // KV positions never desync under n_parallel > 1 batch pressure.
        if (!ff_batch_tokens.empty()) {
            const int32_t batch_rem = std::max<int32_t>(0, batch.n_tokens_alloc - batch.size());
            if (batch_rem <= 0) {
                i_batch = -1;
                return;
            }
            size_t added_ff = 0;
            for (; added_ff < ff_batch_tokens.size() && (int32_t) added_ff < batch_rem; ++added_ff) {
                const llama_token ff_tok = ff_batch_tokens[added_ff];
                if (!batch.add(id, ff_tok, prompt.tokens.pos_next(), false, false)) {
                    break;
                }
                prompt.tokens.push_back(ff_tok);
            }
            if (added_ff < ff_batch_tokens.size()) {
                ff_batch_tokens.erase(ff_batch_tokens.begin(), ff_batch_tokens.begin() + (ptrdiff_t) added_ff);
                i_batch = -1;
                return;
            }
            ff_batch_tokens.clear();
            if (batch.size() >= batch.n_tokens_alloc) {
                // Prefix FF tokens filled the batch; defer `sampled` (logits=true) to next iteration cleanly.
                i_batch = -1;
                return;
            }
        }
        // the audio stream has no token before the first step, track the position with a dummy token
        const llama_token tok_track = sampled == LLAMA_TOKEN_NULL ? 0 : sampled;
        if (!spec_tree.empty()) {
            SLT_DBG(*this, "generate_draft_tree: id=%d, #tokens=%zu, #tree=%zu, pos_next=%d\n",
                    sampled, prompt.tokens.size(), spec_tree.tokens.size(), prompt.tokens.pos_next());

            GGML_ASSERT(spec_i_batch.empty());

            spec_tree_pos0 = prompt.tokens.pos_next();
            for (size_t u = 0; u < spec_tree.tokens.size(); ++u) {
                spec_i_batch.push_back(batch.size());
                add_ok &= batch.add(id, spec_tree.tokens[u], spec_tree_pos0 + spec_tree.depths[u], true, false);
            }

            GGML_ASSERT(add_ok && "batch must be large enough to hold the speculative tree");
            return;
        }

        if (spec_draft.empty()) {
            // no speculative decoding
            i_batch = batch.size();

            if (!inp_embd.empty()) {
                const int32_t n_rows = (int32_t) inp_embd.size() / batch.n_embd;
                GGML_ASSERT((int32_t) inp_embd.size() == n_rows * batch.n_embd);
                i_batch = batch.size() + n_rows - 1;
                for (int32_t i = 0; i < n_rows; i++) {
                    // text embeddings broadcast the same position across the M-RoPE sections
                    const llama_pos p = prompt.tokens.pos_next();
                    const llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, 0 };
                    add_ok &= batch.add_embd(id, inp_embd.data() + (size_t) i * batch.n_embd, pos, i == n_rows - 1, false);
                    if (i < n_rows - 1) {
                        prompt.tokens.push_back(tok_track);
                    }
                }
                if (audio_stream) {
                    inp_embd.clear(); // rows are consumed, the next step produces new ones
                }
            } else {
                add_ok &= batch.add(id, sampled, prompt.tokens.pos_next(), true, false);
            }

            SLT_DBG(*this, "slot decode token, id=%d, n_ctx = %d, n_tokens = %d, truncated = %d\n",
                    sampled, n_ctx, prompt.n_tokens(), truncated);
        } else {
            SLT_DBG(*this, "generate_draft: id=%d, #tokens=%zu, #draft=%zu, pos_next=%d\n",
                    sampled, prompt.tokens.size(), spec_draft.size(), prompt.tokens.pos_next());

            GGML_ASSERT(spec_i_batch.empty());

            spec_i_batch.push_back(batch.size());
            for (size_t i = 0; i < spec_draft.size(); i++) {
                spec_i_batch.push_back(batch.size() + i + 1);
            }

            auto pos0 = prompt.tokens.pos_next();

            add_ok &= batch.add(id, sampled, pos0++, true, false);
            for (auto token : spec_draft) {
                add_ok &= batch.add(this->id, token, pos0++, true, false);
            }
        }

        GGML_ASSERT(add_ok && "batch must be large enough to hold the sampled and draft tokens");

        prompt.tokens.push_back(tok_track);
        prompt.tokens.insert(spec_draft);
    }

    void release() {
        if (is_processing()) {
            GGML_ASSERT(task);

            SLT_INF(*this, "stop processing: n_tokens = %d, truncated = %d\n", prompt.n_tokens(), truncated);

            t_last_used = ggml_time_us();

            if (server_bench_rows * bench = server_bench_rows::get()) {
                bench->reset();
            }

            state = SLOT_STATE_IDLE;

            // do not keep context of the child slots - the parent's context is enough
            // nor of the stateless slots - no task ever reuses it
            if (task->is_child() || task->is_stateless() || audio_stream || task->type == SERVER_TASK_TYPE_REALTIME) {
                prompt_clear();
            }

            // mtmd_helper always re-eval the whole prompt
            if (task->type == SERVER_TASK_TYPE_TTS) {
                prompt_clear();
            }

            callback_on_reset(*this);

            reset();

            callback_on_release(id);
        }
    }

    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) {
        GGML_ASSERT(task);

        size_t stop_pos = std::string::npos;

        for (const std::string & word : task->params.antiprompt) {
            if (word.empty()) {
                continue;
            }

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

    void print_timings_tg() {
        if (stats.n_gen < 100) {
            return;
        }

        const int64_t t_now = ggml_time_us();

        if (t_now - t_print_last < 3*1000*1000) {
            return;
        }

        const double n_gen_second     = stats.n_gen_tps();
        const double n_gen_second_win = 1e6 / (t_now - t_print_last) * (stats.n_gen - n_gen_last);

        t_print_last = t_now;
        n_gen_last = stats.n_gen;

        SLT_INF(*this, "n_gen = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s\n", (int) stats.n_gen, n_gen_second, n_gen_second_win);
    }

    void print_timings_pp() const {
        const double t_prompt_total = stats.t_prompt_ms();

        if (t_prompt_total < 3000.0) {
            return;
        }

        const double n_prompt_second = stats.n_prompt_tps();
        const double f_progress = task->n_tokens() > 0 ? (double) prompt.n_tokens() / task->n_tokens() : 0.0;

        SLT_INF(*this, "prompt processing, n_tokens = %6d, progress = %.2f, t = %6.2f s / %.2f tokens per second\n",
                (int) stats.n_prompt_processed, f_progress, t_prompt_total / 1e3, n_prompt_second);
    }

    void print_timings() const {
        const double t_prompt_total = stats.t_prompt_ms();
        const double t_gen_total    = stats.t_gen_ms();

        const double t_prompt        = stats.t_prompt_per_token_ms();
        const double n_prompt_second = stats.n_prompt_tps();

        const double t_gen        = stats.t_gen_per_token_ms();
        const double n_gen_second = stats.n_gen_tps();

        SLT_INF(*this,
                "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_prompt_total, (int) stats.n_prompt_processed, t_prompt, n_prompt_second);

        SLT_INF(*this,
                "       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_gen_total, (int) stats.n_gen, t_gen, n_gen_second);

        SLT_INF(*this,
                "      total time = %10.2f ms / %5d tokens\n",
                t_prompt_total + t_gen_total, (int) (stats.n_prompt_processed + stats.n_gen));

        if (ff_tokens_injected > 0 || ff_jumps > 0 || (task && task->params.llg_jump_forward)) {
            SLT_INF(*this,
                    "llguidance jump-forward: jumps=%" PRIu64 ", ff_tokens=%" PRIu64 ", grammar_cache_hit=%s\n",
                    ff_jumps, ff_tokens_injected, llg_grammar_cache_hit ? "true" : "false");
        }

        SLT_INF(*this,
                "   graphs reused = %10d\n",
                llama_perf_context(ctx_tgt).n_reused);

        SLT_INF(*this,
                "  graph reallocs = %10d    / %5d        (same size) / (changed size)\n",
                llama_perf_context(ctx_tgt).n_reallocs_same, llama_perf_context(ctx_tgt).n_reallocs_diff);

        const int32_t n_draft_total       = stats.n_draft_tokens;
        const int32_t n_draft_accepted    = stats.n_draft_accepted;
        const int32_t n_draft_verif_steps = stats.n_draft_verif_steps;

        if (n_draft_total > 0) {
            const float  draft_ratio  = (float) n_draft_accepted / n_draft_total;
            const double mean_acc_len = n_draft_verif_steps > 0 ? 1.0 + (double) n_draft_accepted / (double) n_draft_verif_steps : 1.0;

            std::string acceptance_rates_per_pos;
            if (n_draft_verif_steps > 0) {
                for (size_t i = 0; i < n_accepted_per_pos.size(); ++i) {
                    if (i > 0) {
                        acceptance_rates_per_pos += ", ";
                    }
                    acceptance_rates_per_pos += string_format("%.3f", (double) n_accepted_per_pos[i] / (double) n_draft_verif_steps);
                }
            }

            SLT_INF(*this,
                    "draft acceptance = %0.5f (%5d accepted / %5d generated), mean len = %5.2f\n",
                    draft_ratio, n_draft_accepted, n_draft_total, mean_acc_len);
            SLT_TRC(*this,
                    "     acc per pos = (%s)\n", acceptance_rates_per_pos.c_str());
        }

        common_speculative_print_stats(spec);

        if (spec_judi) {
            const uint64_t j_exact    = spec_judi->n_exact_accepted;
            const uint64_t j_relaxed  = spec_judi->n_relaxed_accepted;
            const uint64_t j_rejected = spec_judi->n_rejected;
            if (j_exact + j_relaxed + j_rejected > 0) {
                const double mean_kl  = j_relaxed > 0 ? (spec_judi->cum_kl / (double) j_relaxed) : 0.0;
                const double mean_tau = n_draft_verif_steps > 0
                        ? (1.0 + (double) n_draft_accepted / (double) n_draft_verif_steps)
                        : 1.0;
                SLT_INF(*this,
                        "JuDi/FSD stats: exact = %llu, relaxed = %llu, rejected = %llu, mean_kl = %.4f, mean_tau = %.2f\n",
                        (unsigned long long) j_exact,
                        (unsigned long long) j_relaxed,
                        (unsigned long long) j_rejected,
                        mean_kl,
                        mean_tau);
            }
        }

        if (spec && common_speculative_is_sdhc(spec)) {
            llama_sdhc_stats st{};
            if (common_speculative_sdhc_stats(spec, &st)) {
                const double mean_wait_ms = st.total_steps > 0 ? (st.draft_wait_ms / (double) st.total_steps) : 0.0;
                SLT_INF(*this,
                        "SD-HC stats: steps = %llu, primary_hits = %llu, mirror_hits = %llu, misses = %llu, draft_hidden_pct = %.1f%%, mean_wait_ms = %.2f, kv_rollbacks = %llu\n",
                        (unsigned long long) st.total_steps,
                        (unsigned long long) st.primary_overlap_hits,
                        (unsigned long long) st.mirror_branch_hits,
                        (unsigned long long) st.overlap_misses,
                        100.0 * st.hidden_latency_ratio,
                        mean_wait_ms,
                        (unsigned long long) st.kv_rollbacks);
            }
        }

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

        if (ctx_tgt != nullptr) {
            char dynaexq_buf[512] = {};
            if (llama_model_dynaexq_stats_json(llama_get_model(ctx_tgt), dynaexq_buf, sizeof(dynaexq_buf))) {
                res["dynaexq"] = json::parse_no_throw(dynaexq_buf);
            }
        }

        const auto & ptask = task ? task : task_prev;

        if (ptask) {
            res["id_task"] = ptask->id;
            res["n_prompt_tokens"]           = (int32_t) prompt.tokens.size();
            res["n_prompt_tokens_processed"] = stats.n_prompt_processed;
            res["n_prompt_tokens_cache"]     = stats.n_prompt_cached;
            res["params"] = ptask->params.to_json(only_metrics);
            res["next_token"] = json::array({
                {
                    {"has_next_token", has_next_token},
                    {"has_new_line",   has_new_line},
                    {"n_remain",       n_remaining()},
                    {"n_decoded",      stats.n_gen},
                }
            });

            if (!only_metrics) {
                res["prompt"] = ptask->tokens.detokenize(ctx_tgt, true);
                res["generated"] = generated.empty() ? debug_generated_text : generated.text;
            }
        }

        return res;
    }

    // the other slot continues from the tokens processed so far
    void copy_prompt_to(server_slot & other) const {
        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);

        other.prompt = prompt.clone();
    }

    // the other slot continues from the first n_tokens tokens, no data is copied: the cells are shared
    // only for a unified KV cache, see can_share_prompt
    void copy_prefix_to(server_slot & other, int32_t n_tokens, bool exact) {
        mem.seq_rm(other.id, -1, -1);

        other.prompt.tokens = prompt.tokens.clone();
        other.prompt.checkpoints = prompt.checkpoints;

        if (exact || n_tokens == prompt.n_tokens()) {
            // the receiving slot restores the checkpoint before trimming the KV
            mem.seq_cp(id, other.id, -1, -1);
        } else {
            other.prompt.tokens.keep_first(n_tokens);
            mem.seq_cp(id, other.id, 0, other.prompt.tokens.pos_next());
        }

        shares_cells       = true;
        other.shares_cells = true;
    }

    bool copy_state_to(server_slot & other, bool tp = false) {

        GGML_ASSERT(state == SLOT_STATE_DONE_PROMPT);

        mem.seq_rm(other.id, -1, -1);
        if (tp) {
            llama_memory_t m = llama_get_memory(ctx_tgt);
            if (!llama_memory_seq_cp_prefix(m, id, other.id, llama_memory_seq_pos_max(m, id) + 1)) {
                return false;
            }
        } else {
            mem.seq_cp(id, other.id, -1, -1);
        }

        shares_cells       = true;
        other.shares_cells = true;

        other.i_batch = i_batch;

        other.stats = stats;

        other.prompt = prompt.clone();
        other.init_sampler();
        return true;
    }
};

// encode the mtmd chunk at idx, batched with as many of the next chunks as possible
// returns 0 on success
static int encode_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx) {
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);

    mbatch.reset(mtmd_batch_init(mctx));
    int32_t res = mtmd_batch_add_chunk(mbatch.get(), chunk.get());
    GGML_ASSERT(res == 0); // we should never have an empty batch

    // try batching as much as possible
    int n_added = 1;
    size_t idx_cur = idx;
    while (res == 0) {
        auto [next_chunk, next_idx] = input_tokens.find_next_media_chunk(idx_cur);
        if (next_chunk == nullptr) {
            break;
        }
        res = mtmd_batch_add_chunk(mbatch.get(), next_chunk->get());
        n_added += (res == 0 ? 1 : 0);
        idx_cur = next_idx;
        SLT_DBG(slot, "try adding media chunk idx = %zu to batch, res = %d\n", next_idx, res);
        // if res != 0, batch is full or chunk is not compatible -> this loop breaks
    }

    // TODO @ngxson : move this log line to debug when it become more stable
    SLT_TRC(slot, "encoding mtmd batch from idx = %zu, n_chunks = %d\n", idx, n_added);

    res = mtmd_batch_encode(mbatch.get());
    if (res != 0) {
        SLT_ERR(slot, "failed to encode mtmd batch for chunk idx = %zu, res = %d\n", idx, res);
        return -1;
    }

    return 0;
}

// returns 0 on success
// caller need to update prompt.tokens after a successful call to keep track of the processing progress
// note: this is not a member of server_slot because we want to run it inside yield_to_queue
//       slot is passed as const to avoid accidental modification of the slot state
//       some pointers are allowed to be used, they are not used by to_json()
static int process_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx, size_t & n_tokens_out) {
    GGML_ASSERT(slot.mctx);
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);
    int32_t res = 0;

    auto try_decode = [&]() -> int32_t {
        if (mbatch) {
            float * embd = mtmd_batch_get_output_embd(mbatch.get(), chunk.get());
            if (embd) {
                struct cb_data_t {
                    common_speculative * spec;
                    llama_context * ctx;
                } cb_data = { slot.spec, slot.ctx_tgt };

                static auto cb = [](const mtmd_helper_embd_batch * b, void * user_data) {
                    const auto * data = static_cast<cb_data_t *>(user_data);

                    common_batch batch(data->ctx);
                    for (int32_t i = 0; i < b->n_tokens; ++i) {
                        llama_pos pos[GGML_MROPE_SECTIONS] = { 0, 0, 0, 0 };
                        for (int32_t j = 0; j < b->n_pos; ++j) {
                            pos[j] = b->pos[j * b->n_tokens + i];
                        }
                        batch.add_embd({ b->embd + (size_t) i * b->n_embd, 1, (size_t) b->n_embd }, pos, b->seq_id, false);
                    }

                    return common_speculative_process(data->spec, batch) ? 0 : 1;
                };

                llama_pos new_n_past; // unused for now
                res = mtmd_helper_decode_image_chunk(
                    mctx,
                    slot.ctx_tgt,
                    chunk.get(),
                    embd,
                    slot.prompt.tokens.pos_next(),
                    slot.id,
                    llama_n_batch(slot.ctx_tgt),
                    &new_n_past,
                    cb,
                    &cb_data
                );
                if (res != 0) {
                    SLT_ERR(slot, "failed to decode mtmd chunk, idx = %zu, res = %d\n", idx, res);
                    return -1;
                }
                n_tokens_out = mtmd_input_chunk_get_n_tokens(chunk.get());
                return 0; // success
            }
        }
        return 1; // (non-error) need to create & encode batch
    };

    // if the batch is already exist, try searching & encode
    res = try_decode();
    if (res == 0) {
        return 0;
    }
    if (res < 0) {
        // fatal error
        return res;
    }

    // otherwise, the batch is either uninitialized or is used up
    // we need to create & encode a new batch
    if (encode_mtmd_chunk(slot, mbatch, idx) != 0) {
        return -1;
    }

    return try_decode();
}

// add an encoded mtmd chunk to the batch of the text tokens, instead of decoding it on its own like process_mtmd_chunk()
// embd is the output of the encoder for this chunk
// returns false if the batch is full
static bool add_mtmd_chunk(const server_slot & slot, const mtmd_input_chunk * chunk, const float * embd, server_batch & batch) {
    // positions are the ones of mtmd_helper_decode_image_chunk()
    const auto * image    = mtmd_input_chunk_get_tokens_image(chunk);
    const bool   is_mrope = mtmd_decode_use_mrope(slot.mctx);
    const size_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
    const size_t n_embd   = batch.n_embd;
    const llama_pos pos_0 = slot.prompt.tokens.pos_next();

    for (size_t i = 0; i < n_tokens; i++) {
        const llama_pos p = pos_0 + (llama_pos) i;
        llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, p };
        if (is_mrope && image) {
            const mtmd_decoder_pos rel = mtmd_image_tokens_get_decoder_pos(image, pos_0, i);
            pos[0] = rel.t;
            pos[1] = rel.y;
            pos[2] = rel.x;
            pos[3] = rel.z;
        }
        if (!batch.add_embd(slot.id, embd + i * n_embd, pos, slot.need_embd(), /* is_prompt */ true)) {
            return false;
        }
    }
    return true;
}

//
// server_context_impl (private implementation)
//

struct server_context_impl {
    friend struct server_context;

public:
    // only use these pointers outside of this class:
    //  - when not in sleeping state
    //  - and, with thread-safe APIs (e.g., tokenizer calls)
    llama_model * model_tgt = nullptr;

    mtmd_context * mctx = nullptr;
    llama_adapter_lora * vision_lora = nullptr;
    mtmd_helper_cap mtmd_cap = {};
    // note: video_params.ffmpeg_bin_dir points into params_base, which outlives this struct
    mtmd_helper_init_opt init_opt = mtmd_helper_init_opt_default();
    const llama_vocab * vocab = nullptr;

    // prompt of the "asr" chat template, for live ASR
    llama_tokens asr_prompt;

    // its cross attention state is not part of the cached prompt, and it is shared by the slots
    bool is_enc_dec = false;

    bool has_cap_tts() const {
        return mtmd_cap.audio_gen;
    }

    bool has_cap_chat() const {
        return mtmd_cap.chat;
    }

    server_decision_context decision;

    server_queue    queue_tasks;
    server_response queue_results;

    // note: chat_params must not be refreshed upon existing sleeping state
    server_chat_params chat_params;

    server_state_callback_t callback_state = [](server_state, json) -> void {};

    server_context_impl() {
        mtmd_helper_log_set(common_log_default_callback, nullptr);
    }

    ~server_context_impl() {
        if (!sleeping) {
            // destroy() is already called when entering sleeping state
            // we don't call it again here to avoid double free
            destroy();
        }
    }

    server_metrics get_metrics() const {
        return metrics;
    }

    void reset_metrics_bucket() {
        metrics.reset_bucket();
    }

private:
    // note: accessing these fields outside of this class is not thread-safe
    // use server_context methods instead

    common_params params_base;

    // note: keep these alive - they determine the lifetime of the model, context, etc.
    common_init_result_ptr llama_init;

    llama_context * ctx_tgt = nullptr;

    server_batch batch;

    llama_model   * model_dft = nullptr;
    llama_context * ctx_dft   = nullptr;
    std::vector<llama_adapter_lora_ptr> lora_dft; // LoRA adapters for draft model
    std::shared_ptr<server_spec_divergence_logger> spec_escalate_div_logger;
    std::vector<llama_adapter_lora_ptr> dynamic_lora_ptrs;
    int32_t batch_zaya_sf_nv = 0;
    int64_t t_zaya_step_start = 0;

    // TiDAR Single-Forward batch state
    server_slot * batch_tidar_slot = nullptr;


    common_speculative_init_result_ptr spec_init;

    common_context_seq_rm_type ctx_tgt_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    common_context_seq_rm_type ctx_dft_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    // a new task can wait for a busy slot with the same prompt prefix and copy it, see find_donor()
    bool can_share_prompt = false;

    // the memory has no partial copy: the donor splits its prompt at the end of the shared tokens, see n_tokens_split
    bool share_prompt_exact = false;

    common_speculative_ptr spec;

    // SP-MoE + Cascade runtime controller (used for MoE FastApply prediction & runtime config)
    std::unique_ptr<llama_spmoe_controller, void (*)(llama_spmoe_controller *)> spmoe_ctrl{
        nullptr, &llama_spmoe_controller_destroy
    };

    // Reusable C++17 worker threadpool for parallel multi-slot sampling in batched decode
    server_parallel_sampler_pool sample_pool;

    bool add_bos_token = true;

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

    // set to llama_model_n_swa(model)
    // if swa_full is enabled, this is set to 0 to simulate a non-SWA model
    int32_t n_swa;

    // n_swa for server_prompt::get_reuse(): 0 with a recurrent state, which holds one position only
    int32_t n_swa_reuse;

    // slots / clients
    std::vector<server_slot> slots;

    int trace = 0;        // env: LLAMA_TRACE
    int slots_debug = 0;  // env: LLAMA_SERVER_SLOTS_DEBUG
    int slots_n_diff = 0; // env: LLAMA_SERVER_SLOTS_N_DIFF

    int n_empty_consecutive = 0;

    // KV preemption: number of released slots, a paused request retries only after this changes
    uint64_t n_slot_release = 0;

    std::unique_ptr<server_prompt_cache> prompt_cache;

    server_metrics metrics;

    // queued prompt stats - llama_decode() is async, so the timing is only valid after a sync
    // note: kept out of server_metrics, which is copied as-is into the task result
    int64_t  t_decode_start  = 0; // start of the last submitted decode
    int64_t  t_prompt_start  = 0; // start of the oldest queued prompt decode
    uint64_t n_prompt_queued = 0;

    json json_ui_settings = json::object();

    server_slot_sched slot_sched;

    std::string model_name; // name of the loaded model, to be used by API
    std::set<std::string> model_aliases; // additional names for the model
    std::set<std::string> model_tags;    // informational tags

    bool sleeping = false;

    // Online DeepConf parallel decoding calibration state per parent group task ID
    struct deepconf_group_state {
        llama_deepconf_branch_coordinator coordinator;
        float              eta                  = 0.0f;
        int32_t            total_members        = 1;
        int32_t            warmup_target        = 1;
        int32_t            finished_members     = 0;
        bool               calibrated           = false;
        float              calibrated_threshold = 0.0f;
    };
    std::unordered_map<int, deepconf_group_state> deepconf_groups;

    // training mode — when true, inference slot processing is blocked
    std::atomic<bool> training_mode{false};

    int64_t t_last_load_progress_ms = 0;

    // keeps the prompts for the next start, the idle slots included
    void flush_prompt_cache() {
        if (!prompt_cache || !prompt_cache->disk) {
            return;
        }

        for (auto & slot : slots) {
            if (!slot.is_processing()) {
                slot.prompt_save(*prompt_cache);
            }
        }

        prompt_cache->flush_to_disk();
    }


    void destroy() {
        for (server_slot & slot : slots) {
            slot.spec_escalate.reset();
        }
        spec_escalate_div_logger.reset();
        deepconf_groups.clear();
        llama_cls_context_manager::global(llama_fast_cache::global().kv_cache_dir()).set_gpu_compose_handler(nullptr);

        flush_prompt_cache();

        spec.reset();
        spec_init.reset();

        ctx_dft   = nullptr;
        model_dft = nullptr;


        llama_init.reset();

        ctx_tgt = nullptr;
        model_tgt = nullptr;

        if (vision_lora) {
            if (mctx) {
                mtmd_vision_set_lora(mctx, nullptr, 0.0f);
            }
            mtmd_vision_adapter_lora_free(vision_lora);
            vision_lora = nullptr;
        }
        mtmd_free(mctx);
        mctx = nullptr;
    }

    void handle_sleeping_state(bool new_state) {
        GGML_ASSERT(sleeping != new_state);
        if (new_state) {
            if (callback_state) {
                callback_state(SERVER_STATE_SLEEPING, {});
                // note: for sleeping == false, event is emitted by load_model()
            }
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

    struct load_progress_data {
        server_context_impl * ctx;
        std::string stage;
        std::vector<std::string> stages;
        int64_t t_last_load_progress_ms = 0;
        load_progress_data(server_context_impl * ctx, const std::string & stage) : ctx(ctx), stage(stage) {}
    };
    static bool load_progress_callback(float progress, void * user_data) {
        auto * d = static_cast<load_progress_data *>(user_data);
        GGML_ASSERT(d);
        // always emit the first and final sample; throttle the rest to one per 200ms
        {
            auto & t_last = d->t_last_load_progress_ms;
            const int64_t t_now = ggml_time_ms();
            const bool first = t_last == 0;
            const bool done  = progress >= 1.0f;
            const bool throttled = !first && !done && (t_now - t_last) < 200;
            if (throttled) {
                return true;
            }
            t_last = t_now;
        }
        if (d->ctx->callback_state) {
            d->ctx->callback_state(SERVER_STATE_LOADING, {
                {"stages", d->stages},
                {"current", d->stage},
                {"value", progress},
            });
        }
        return true;
    }

    // load the model and initialize llama_context
    // this may also be called to resume from sleeping state
    bool load_model(common_params & params) {
        load_progress_data load_progress_text  (this, "text_model");
        load_progress_data load_progress_mmproj(this, "mmproj_model");
        load_progress_data load_progress_spec  (this, "spec_model");

        const bool is_resume = sleeping;

        // Auto-enable GPU backend sampling at high concurrency (n_parallel >= 8) to eliminate
        // >100 MB/step FP32 logit D2H copies and CPU sampling overhead, while still allowing
        // per-slot CPU fallback for grammar, logprobs, or unsupported samplers.
        if (params.n_parallel >= 8 &&
                !params.sampling.backend_sampling &&
                !common_auto_backend_sampling_disabled(params) &&
                !params.tp_enabled() &&
                params.split_mode != LLAMA_SPLIT_MODE_TENSOR &&
                !params.embedding) {
            params.sampling.backend_sampling = true;
            SRV_INF("auto-enabling backend sampling for n_parallel = %d (set LLAMA_NO_AUTO_BACKEND_SAMPLING=1 to disable)\n",
                    params.n_parallel);
        }

        params_base = params;

        // Auto-enable rs_replay rollback ring depth (n_rs_seq = 127 -> verify batch up to 128)
        // for low-concurrency servers (n_parallel <= 4, < 95 MB/slot) so standalone OpenAI
        // `prediction.content` on DeltaNet/KDA models avoids 63 MB/step checkpoint copies and
        // duplicate replay passes without risking OOM on high-concurrency -np 128 deployments.
        if (params_base.n_parallel <= 4 && !params_base.embedding && !params_base.tp_enabled()) {
            const char * env_n_rs  = std::getenv("LLAMA_N_RS_SEQ");
            const char * env_no_rs = std::getenv("LLAMA_NO_AUTO_RS_REPLAY");
            const bool   rs_off    = (env_n_rs != nullptr && std::strcmp(env_n_rs, "0") == 0) ||
                                     (env_no_rs != nullptr && env_no_rs[0] != '\0' &&
                                      std::strcmp(env_no_rs, "0") != 0 &&
                                      std::strcmp(env_no_rs, "false") != 0 &&
                                      std::strcmp(env_no_rs, "FALSE") != 0 &&
                                      std::strcmp(env_no_rs, "off") != 0 &&
                                      std::strcmp(env_no_rs, "OFF") != 0);
            if (!rs_off) {
                uint32_t target_rs = 127u;
                if (env_n_rs != nullptr && env_n_rs[0] != '\0') {
                    const int parsed = std::atoi(env_n_rs);
                    if (parsed > 0) {
                        target_rs = (uint32_t) std::min(parsed, 127);
                    }
                }
                params_base.n_rs_seq_min = std::max<uint32_t>(params_base.n_rs_seq_min, target_rs);
            }
        }

        const auto output_limits = server_output_limits(params_base);
        params_base.n_outputs_max = output_limits.total;
        params_base.n_outputs_max_per_seq = output_limits.per_seq;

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

        const bool has_mmproj = !params.mmproj.path.empty();
        const bool has_draft = params.speculative.has_dft();
        const bool spec_mtp = std::find(params_base.speculative.types.begin(),
                                        params_base.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end();
        const bool has_spec = has_draft || spec_mtp;


        if (callback_state) {
            std::vector<std::string> stages = {"text_model"};
            if (has_spec) {
                stages.push_back("spec_model");
            }
            if (has_mmproj) {
                stages.push_back("mmproj_model");
            }
            load_progress_text.stages   = stages;
            load_progress_mmproj.stages = stages;
            load_progress_spec.stages   = stages;

            // trigger 0% progress
            load_progress_callback(0.0f, &load_progress_text);
        }


        SRV_INF("loading model '%s'\n", params.model.get_name().c_str());
        SRV_TRC("local path '%s'\n", params.model.path.c_str());


        std::string & mmproj_path = params_base.mmproj.path;
        const std::string media_marker = get_media_marker();
        mtmd_context_params mparams = mtmd_context_params_default();
        if (has_mmproj) {
            mparams.use_gpu          = params_base.mmproj_use_gpu;
            mparams.device           = params_base.mmproj_device;
            mparams.print_timings    = false;
            mparams.n_threads        = params_base.cpuparams.n_threads;
            mparams.flash_attn_type  = params_base.flash_attn_type;
            mparams.warmup           = params_base.warmup;
            mparams.image_min_tokens = params_base.image_min_tokens;
            mparams.image_max_tokens = params_base.image_max_tokens;
            mparams.batch_max_tokens = params_base.mtmd_batch_max_tokens;
            mparams.media_marker     = media_marker.c_str();
            // progress callback
            mparams.progress_callback           = load_progress_callback;
            mparams.progress_callback_user_data = &load_progress_mmproj;
        }

        // get the memory usage of mmproj, also used to check image_max_tokens against n_ubatch
        mtmd_memory_usage mmproj_usage = {{}, -1, false};
        int64_t mmproj_usage_t_us = 0;
        if (has_mmproj) {
            int64_t t_start = ggml_time_us();
            mmproj_usage = mtmd_get_memory_usage(mmproj_path.c_str(), mparams);
            mmproj_usage_t_us = ggml_time_us() - t_start;
        }

        // optionally fit mmproj memory usage
        // on resume params_base already holds the margin from the first load
        if (has_mmproj && params_base.fit_params && !is_resume) {
            const auto & mmproj_mem = mmproj_usage.backend_mem_usage;
            const int64_t t_elapsed = mmproj_usage_t_us;
            if (!mmproj_mem.empty()) {
                size_t total = 0;
                for (auto & [dev, size] : mmproj_mem) {
                    total += size;
                }
                SRV_TRC("[mtmd] estimated worst-case memory usage of mmproj is %.2f MiB (took %.2f ms)\n", total / (1024.0 * 1024.0), t_elapsed / 1000.0);
                GGML_ASSERT(!params_base.fit_params_target.empty());
                for (auto & [dev, size] : mmproj_mem) {
                    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                        if (ggml_backend_dev_get(i) == dev) {
                            if (i < params_base.fit_params_target.size()) {
                                SRV_DBG("[mtmd] adding %.2f MiB to fit_params_target for device %s\n", size / (1024.0 * 1024.0), ggml_backend_dev_name(dev));
                                params_base.fit_params_target[i] += size;
                            }
                            break;
                        }
                    }
                }
            } else {
                SRV_ERR("%s", "[mtmd] failed to get memory usage of mmproj\n");
            }
        }

        // note: the draft / MTP context is fitted together with the target model, see common_fit_extra_model
        // it is created with the target context as its ctx_other below (common_speculative_init_from_params)
        params_base.speculative.draft.ctx_paired = true;

        // attach a progress callback
        {
            params_base.load_progress_callback = load_progress_callback;
            params_base.load_progress_callback_user_data = &load_progress_text;
        }

        llama_init = common_init_from_params(params_base);

        model_tgt = llama_init->model();
        ctx_tgt   = llama_init->context();

        if (model_tgt == nullptr) {
            SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
            return false;
        }

        if (ctx_tgt == nullptr) {
            SRV_ERR("failed to create_context with model '%s'\n", params_base.model.path.c_str());
            return false;
        }

        vocab = llama_model_get_vocab(model_tgt);

        is_enc_dec = llama_model_has_encoder(model_tgt) && llama_model_has_decoder(model_tgt);
        if (is_enc_dec && params_base.n_parallel != 1) {
            SRV_ERR("%s", "encoder-decoder models only support one slot (-np 1)\n");
            return false;
        }

        try {
            decision.init(model_tgt);
            decision.n_spans_max = llama_n_spans_max(ctx_tgt);
        } catch (const std::exception & e) {
            SRV_ERR("failed to init decision model: %s\n", e.what());
            return false;
        }

        n_ctx = llama_n_ctx(ctx_tgt);

        add_bos_token = llama_vocab_get_add_bos(vocab);

        if (has_spec) {
            // spec_mtp doesn't use load a model internally, so we report 0.0 and 1.0 manually
            load_progress_callback(0.0f, &load_progress_spec);
            load_progress_spec.t_last_load_progress_ms = 0;  // reset so internal cbs aren't delayed

            {
                common_params params_dft = common_base_params_to_speculative(params_base);

                // progress callback
                params_dft.load_progress_callback           = load_progress_callback;
                params_dft.load_progress_callback_user_data = &load_progress_spec;

                spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
                model_dft = spec_init->model();
                ctx_dft   = spec_init->context();

                if (has_draft && model_dft == nullptr) {
                    SRV_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
                    return false;
                }

                if (ctx_dft == nullptr) {
                    SRV_ERR("%s", "failed to create MTP context\n");
                    return false;
                }

                params_base.speculative.draft.ctx_tgt = ctx_tgt;
                params_base.speculative.draft.ctx_dft = ctx_dft;
            }

            load_progress_callback(1.0f, &load_progress_spec);
        }

        if (has_mmproj) {
            if (!is_resume) {
                mtmd_helper_log_set(common_log_default_callback, nullptr);
            }

            // the image must fit in one ubatch if the model needs non-causal attention on it
            // a non-causal model also has the text of the prompt in that ubatch, leave half of it to the text
            {
                const int n_ubatch = llama_n_ubatch(ctx_tgt);
                const bool is_mixed = use_mixed_batch();
                if (is_mixed || mmproj_usage.use_non_causal) {
                    const int n_max = is_mixed ? n_ubatch / 2 : n_ubatch;
                    if (mmproj_usage.image_max_tokens > n_max) {
                        SRV_WRN("cap image_max_tokens (original=%d) to %d (n_ubatch = %d) because %s\n", mmproj_usage.image_max_tokens, n_max, n_ubatch,
                                is_mixed ? "the model processes the prompt in one ubatch" : "model needs non-causal attention on image");
                        SRV_WRN("%s\n", "increase n_ubatch (-ub) to increase vision token budget");
                        mparams.image_max_tokens = n_max;
                        mparams.image_min_tokens = std::min(mparams.image_min_tokens, n_max);
                    }
                }
            }

            mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mparams);
            if (mctx == nullptr) {
                SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
                return false;
            }
            SRV_INF("loaded multimodal model, '%s'\n", mmproj_path.c_str());

            if (!params_base.vision_lora.empty()) {
                vision_lora = mtmd_vision_adapter_lora_load(mctx, params_base.vision_lora.c_str(), 1.0f);
                if (!vision_lora) {
                    SRV_ERR("failed to load vision LoRA, '%s'\n", params_base.vision_lora.c_str());
                    return false;
                }
                SRV_INF("loaded vision LoRA, '%s'\n", params_base.vision_lora.c_str());
            }

            init_opt.video_params.fps_target = params_base.video_fps;
            init_opt.video_params.timestamp_interval_ms = params_base.video_timestamp_interval_ms;
            init_opt.video_params.ffmpeg_bin_dir = params_base.video_ffmpeg_bin_dir.empty()
                                ? nullptr : params_base.video_ffmpeg_bin_dir.c_str();


            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by multimodal, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
            }
        }

        mtmd_cap = mtmd_helper_get_capabilities(model_tgt, mctx);
        // the helper only knows about the built-in video decoder
        mtmd_cap.video = mtmd_cap.video || (mtmd_cap.vision && init_opt.video_params.decoder != nullptr);

        if (!llama_memory_can_shift(llama_get_memory(ctx_tgt))) {
            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by this context, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by this context, it will be disabled");
            }
        }

        if (llama_model_n_swa(model_tgt) == 0) {
            if (params_base.swa_full) {
                params_base.swa_full = false;
                SRV_WRN("%s\n", "swa_full is not supported by this model, it will be disabled");
            }
        }

        n_swa = params_base.swa_full ? 0 : llama_model_n_swa(model_tgt);

        // the min position of a hybrid memory is the position of its recurrent state, not the start of the SWA window
        n_swa_reuse = llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt) ? 0 : n_swa;

        // Necessary similarity of prompt for slot selection
        slot_sched.slot_prompt_similarity = params_base.slot_prompt_similarity;

        const int n_ctx_train = llama_model_n_ctx_train(model_tgt);

        {
            // note: the capping itself is done in n_ctx_slot(), here we only report it
            const int n_ctx_seq = llama_n_ctx_seq(ctx_tgt);

            if (params_base.kv_unified_per_slot > 0) {
                if (n_ctx_seq > params_base.kv_unified_per_slot) {
                    SRV_INF("capping per-slot context (%d) to --kv-unified-per-slot (%d)\n",
                            n_ctx_seq, params_base.kv_unified_per_slot);
                } else if (params_base.kv_unified_per_slot > n_ctx_seq) {
                    // cap is above the per-slot pool capacity, so it can never bind
                    SRV_WRN(
                        "--kv-unified-per-slot (%d) exceeds the per-slot pool capacity (%d) - cap has no effect, "
                        "slots are limited to %d (raise the KV pool with -c, or unset -c to size it to "
                        "n_parallel * kv_unified_per_slot)\n",
                        params_base.kv_unified_per_slot, n_ctx_seq, n_ctx_seq);
                }
            }

            const int n_ctx_capped = params_base.kv_unified_per_slot > 0 ?
                std::min(n_ctx_seq, params_base.kv_unified_per_slot) : n_ctx_seq;

            if (n_ctx_capped > n_ctx_train) {
                SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - capping\n",
                        n_ctx_capped, n_ctx_train);
            }
        }

        slots.clear();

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
                const int32_t v_dft  = llama_vocab_n_tokens(llama_model_get_vocab(model_dft));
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

        ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            SRV_WRN("%s", "speculative decoding not supported by this context\n");
        }

        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            SRV_TRC("%s", "speculative decoding will use checkpoints\n");
        }

        // setup slots
        SRV_INF("initializing, n_slots = %d, n_ctx_slot = %d, kv_unified = '%s'\n",
                params_base.n_parallel, n_ctx_slot(), params_base.kv_unified ? "true" : "false");


        // initialize slots
        for (int i = 0; i < params_base.n_parallel; i++) {
            slots.emplace_back();
        }

        // try speculative decoding
        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            try {
                spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));
            } catch (const std::exception & e) {
                SRV_ERR("failed to initialize speculative decoding context: %s\n", e.what());
                if (params_base.speculative.has_synth()) {
                    return false;
                }
            }
        }

        if (ctx_dft) {
            ctx_dft_seq_rm_type = common_context_can_seq_rm(ctx_dft);
        }

        if (spec) {
            SRV_TRC("%s", "speculative decoding context initialized\n");
        } else {
            spec_init.reset();
            ctx_dft   = nullptr;
            model_dft = nullptr;
        }

        if (!spec && params_base.speculative.has_synth()) {
            SRV_ERR("%s", "synthetic acceptance requires an initialized speculative decoding context\n");
            return false;
        }

        // the copy shares the KV cells between 2 slots, and shifting a shared cell would move it for both
        {
            // a part of a sequence can be copied only if all of its cells are kept
            const auto is_exact = [](common_context_seq_rm_type type) {
                return type != COMMON_CONTEXT_SEQ_RM_TYPE_PART;
            };
            share_prompt_exact = is_exact(ctx_tgt_seq_rm_type) || (ctx_dft && is_exact(ctx_dft_seq_rm_type));

            // TODO: test the memory with a bounded rollback (RS), then enable it
            const auto is_supported = [](common_context_seq_rm_type type) {
                return type == COMMON_CONTEXT_SEQ_RM_TYPE_PART || type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
            };

            const char * reason = nullptr;
            if (params_base.n_parallel < 2) {
                reason = "single slot";
            } else if (!params_base.kv_unified) {
                reason = "it needs --kv-unified";
            } else if (params_base.ctx_shift) {
                reason = "not compatible with --context-shift";
            } else if (params_base.n_cache_reuse > 0) {
                reason = "not compatible with --cache-reuse";
            } else if (n_swa > 0) {
                // TODO: the SWA cache reuses a cell only if it has 1 sequence, so the shared cells fill it up
                reason = "not supported with a sliding window, it needs --swa-full";
            } else if (!is_supported(ctx_tgt_seq_rm_type)) {
                reason = "not supported by the memory of this model";
            } else if (ctx_dft && !is_supported(ctx_dft_seq_rm_type)) {
                reason = "not supported by the memory of the draft model";
            } else if (!llama_uses_kv_rows(ctx_tgt)) {
                reason = "the model does not use KV rows";
            } else if (ctx_dft && !llama_uses_kv_rows(ctx_dft)) {
                reason = "the draft model does not use KV rows";
            }

            can_share_prompt = reason == nullptr;
            slot_sched.donor_exact = share_prompt_exact;

            if (can_share_prompt) {
                SRV_INF("prompt sharing between slots is enabled%s\n", share_prompt_exact ? " (copy at the end of the shared tokens only)" : "");
            } else {
                SRV_INF("prompt sharing between slots is disabled: %s\n", reason);
            }
        }

        {
            llama_spmoe_config spcfg = llama_spmoe_config_from_env();
            spcfg.k_max = 64;
            const int32_t n_exp = llama_model_n_expert(model_tgt);
            if (n_exp > 1) {
                spcfg.n_expert = n_exp;
                int32_t n_exp_used = std::clamp<int32_t>(params_base.speculative.ecospec.top_k, 1, n_exp);
                char arch_buf[64] = {};
                if (llama_model_meta_val_str(model_tgt, "general.architecture", arch_buf, sizeof(arch_buf)) > 0) {
                    char key_buf[128] = {};
                    char val_buf[64]  = {};
                    std::snprintf(key_buf, sizeof(key_buf), "%s.expert_used_count", arch_buf);
                    if (llama_model_meta_val_str(model_tgt, key_buf, val_buf, sizeof(val_buf)) > 0) {
                        const int v = std::atoi(val_buf);
                        if (v >= 1 && v <= n_exp) {
                            n_exp_used = v;
                        }
                    }
                }
                spcfg.n_expert_used = n_exp_used;
            }
            spmoe_ctrl.reset(llama_spmoe_controller_create(&spcfg));
        }

        const bool tgt_can_ckpt_rollback =
                (llama_get_memory(ctx_tgt) != nullptr) &&
                (llama_state_seq_get_size_ext(ctx_tgt, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) > 0 ||
                 llama_state_seq_get_size_ext(ctx_tgt, 0, LLAMA_STATE_SEQ_FLAGS_NONE) > 0 ||
                 params_base.n_ctx_checkpoints > 0);
        SRV_INF("FastApply prediction rollback: seq_rm_type=%d, can_seq_rm=%d, can_ckpt_rollback=%d, n_outputs_max=%d, n_outputs_max_per_seq=%d\n",
                (int) ctx_tgt_seq_rm_type,
                (int) (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO),
                (int) tgt_can_ckpt_rollback,
                params_base.n_outputs_max,
                params_base.n_outputs_max_per_seq);

        for (int i = 0; i < params_base.n_parallel; i++) {
            server_slot & slot = slots[i];

            slot.id                        = i;
            slot.ctx_tgt                   = ctx_tgt;
            slot.ctx_dft                   = ctx_dft;
            slot.mem.init(ctx_tgt, ctx_dft);
            slot.spec                      = spec.get();
            slot.ctx_tgt_can_seq_rm        = (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO);
            slot.ctx_tgt_can_ckpt_rollback = tgt_can_ckpt_rollback;
            slot.suffix_tree.reset(llama_suffix_tree_create(nullptr));
            slot.n_ctx              = n_ctx_slot();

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
                    slot.spec_escalate = server_spec_escalate_session::create_remote(scfg, slot.ctx_tgt, slot.id);
                    if (slot.spec_escalate) {
                        SLT_INF(slot, "speculative escalation initialized (remote verifier = '%s', depth=[%d..%d], init=%d, branch=%d, max_nodes=%d)\n",
                                scfg.verifier_url.c_str(), scfg.depth_min, scfg.depth_max, scfg.depth_init, scfg.beam_width, scfg.max_tree_nodes);
                    } else {
                        SLT_ERR(slot, "failed to initialize remote speculative escalation session (verifier_url = '%s')\n",
                                scfg.verifier_url.c_str());
                    }
                } else {
                    llama_context * ctx_dft = llama_init_from_model(model_dft, common_context_params_to_llama(params_base));
                    if (ctx_dft != nullptr) {
                        std::vector<llama_adapter_lora *> loras_dft;
                        std::vector<float> scales_dft;
                        for (const auto & la : params_base.speculative.lora_adapters_dft) {
                            if (la.ptr) {
                                loras_dft.push_back(la.ptr);
                                scales_dft.push_back(la.scale);
                            }
                        }
                        if (!loras_dft.empty()) {
                            llama_set_adapters_lora(ctx_dft, loras_dft.data(), loras_dft.size(), scales_dft.data());
                        }
                        slot.spec_escalate = server_spec_escalate_session::create_local(
                                scfg, ctx_dft, /*owns_draft_ctx=*/ true, /*draft_seq_id=*/ 0, slot.ctx_tgt, slot.id);
                        if (slot.spec_escalate) {
                            SLT_INF(slot, "speculative escalation initialized (local dual-context, depth=[%d..%d], init=%d, branch=%d, max_nodes=%d)\n",
                                    scfg.depth_min, scfg.depth_max, scfg.depth_init, scfg.beam_width, scfg.max_tree_nodes);
                        }
                    } else {
                        SLT_ERR(slot, "%s\n", "failed to create draft context for speculative escalation");
                    }
                }
            }

            if (has_cap_tts()) {
                slot.tts.ctx.init(ctx_tgt, mctx);
                if (!slot.tts.is_supported()) {
                    SRV_ERR("%s", "the context cannot run the audio generation of this model\n");
                    return false;

                }
            }

            SLT_TRC(slot, "new slot, n_ctx = %d\n", slot.n_ctx);

            slot.callback_on_release = [this](int id_slot) {
                n_slot_release++;
                queue_tasks.pop_deferred_tasks(id_slot);
            };

            slot.callback_on_reset = [this](const server_slot & slot) {
                // flush the generated token stats before reset()
                if (slot.stats.n_gen > 0) {
                    metrics_on_prediction(slot);
                }
            };

            slot.reset();
        }

        {
            const char * LLAMA_TRACE = getenv("LLAMA_TRACE");
            trace = LLAMA_TRACE ? atoi(LLAMA_TRACE) : 0;

            if (trace) {
                SRV_WRN("LLAMA_TRACE = %d\n", trace);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_DEBUG = getenv("LLAMA_SERVER_SLOTS_DEBUG");
            slots_debug = LLAMA_SERVER_SLOTS_DEBUG ? atoi(LLAMA_SERVER_SLOTS_DEBUG) : 0;

            if (slots_debug) {
                SRV_WRN("LLAMA_SERVER_SLOTS_DEBUG = %d\n", slots_debug);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_N_DIFF = getenv("LLAMA_SERVER_SLOTS_N_DIFF");
            slots_n_diff = LLAMA_SERVER_SLOTS_N_DIFF ? atoi(LLAMA_SERVER_SLOTS_N_DIFF) : 0;

            if (slots_n_diff) {
                SRV_WRN("LLAMA_SERVER_SLOTS_N_DIFF = %d\n", slots_n_diff);
            }
        }

        // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
        // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
        {
            const int32_t n_batch = llama_n_batch(ctx_tgt);
            const int32_t n_embd  = llama_model_n_embd_inp(model_tgt);
            batch.init(ctx_tgt, std::max(n_batch, params_base.n_parallel), n_embd);
        }

        // decision requests rarely repeat a state, the prompt cache is opt-in for decision models
        if (decision.type != COMMON_DECISION_TYPE_NONE && !params_base.cache_ram_explicit) {
            SRV_INF("%s", "decision model: prompt cache disabled by default, use `--cache-ram N` to enable it\n");
            params_base.cache_ram_mib    = 0;
            params_base.cache_idle_slots = false;
        }

        if (params_base.cache_ram_mib != 0) {
            if (params_base.cache_ram_mib < 0) {
                SRV_TRC("prompt cache is enabled, size limit: %s\n", "no limit");
            } else {
                SRV_TRC("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
            }
            SRV_TRC("%s", "use `--cache-ram 0` to disable the prompt cache\n");

            prompt_cache = std::make_unique<server_prompt_cache>(params_base.cache_ram_mib, n_ctx);

            if (!params_base.cache_disk_path.empty()) {
                const size_t limit_size = 1024ull*1024ull*(params_base.cache_disk_max_size_mib < 0 ? 0 : params_base.cache_disk_max_size_mib);

                SRV_WRN("%s", "--cache-disk is experimental, its behavior and file format can change in the future\n");

                const auto id_tgt = llama_state_seq_compat_id(ctx_tgt);
                const auto id_dft = ctx_dft ? std::optional<uint64_t>(llama_state_seq_compat_id(ctx_dft)) : std::nullopt;
                prompt_cache->disk = std::make_unique<server_prompt_cache_disk>(
                        params_base.cache_disk_path, server_prompt_cache_disk_compat(params_base, id_tgt, id_dft), limit_size, mctx != nullptr);
                prompt_cache->disk->min_tokens = params_base.cache_disk_min_tokens;
                prompt_cache->disk->lora       = params_base.lora_adapters;
            }
        } else {
            SRV_TRC("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");

            if (!params_base.cache_disk_path.empty()) {
                SRV_WRN("%s", "--cache-disk needs the prompt cache, it is ignored\n");
            }
        }
        SRV_TRC("%s", "for more info see https://github.com/ggml-org/llama.cpp/pull/16391\n");

        if (params_base.n_ctx_checkpoints > 0) {
            SRV_TRC("context checkpoints enabled, max = %d, min spacing = %d\n",
                    params_base.n_ctx_checkpoints, params_base.checkpoint_min_step);
        } else {
            SRV_TRC("%s", "context checkpoints disabled\n");
        }

        model_name = server_get_model_name(params_base);

        model_aliases = params_base.model_alias;
        model_tags    = params_base.model_tags;

        // Wire Hybrid-CLS-v2 HKV-L4 store & optional 3-layer-ahead SLKP lookahead prefetcher
        {
            const std::string l4_dir = llama_fast_cache::global().kv_cache_dir();
            if (llama_memory_attach_hkv_l4(llama_get_memory(ctx_tgt), l4_dir.c_str(), 256ULL << 20)) {
                SRV_INF("Hybrid-CLS-v2: attached HKV-L4 store to native QSA hybrid-idx memory (dir=%s, kpool=%u)\n",
                        l4_dir.c_str(), llama_model_indexer_kpool(model_tgt));
            }
            auto & cls_mgr = llama_cls_context_manager::global(l4_dir);
            if (!params_base.cls.lookahead_file.empty()) {
                std::string slkp_err;
                if (cls_mgr.load_lookahead_sidecar(params_base.cls.lookahead_file, slkp_err)) {
                    const auto st = cls_mgr.lookahead_stats();
                    SRV_INF("Hybrid-CLS-v2: loaded SLKP lookahead sidecar '%s' (n_layers=%u, lead_layers=%u)\n",
                            params_base.cls.lookahead_file.c_str(), st.n_layers, st.lead_layers);
                } else {
                    SRV_WRN("Hybrid-CLS-v2: failed to load SLKP lookahead sidecar '%s': %s\n",
                            params_base.cls.lookahead_file.c_str(), slkp_err.c_str());
                }
            }
        }

        // propagate new defaults back to caller
        params = params_base;

        if (!is_resume) {
            return init();
        }

        if (callback_state) {
            callback_state(SERVER_STATE_READY, {});
        }

        return true;
    }

    // unlike load_model(), this is only called once during initialization
    bool init() {
        GGML_ASSERT(ctx_tgt   != nullptr);
        GGML_ASSERT(model_tgt != nullptr);

        GGML_ASSERT(!sleeping);

        // wiring up server queues
        queue_tasks.on_new_task([this](server_task && task, bool is_yielding) {
            return process_single_task(std::move(task), is_yielding);
        });
        queue_tasks.on_update_slots([this]() {
            update_slots();
        });
        queue_tasks.on_sleeping_state([this](bool sleeping) {
            handle_sleeping_state(sleeping);
        });

        metrics.init();

        if (params_base.cache_idle_slots) {
            if (params_base.cache_ram_mib == 0) {
                SRV_WRN("%s", "--cache-idle-slots requires --cache-ram, disabling\n");
                params_base.cache_idle_slots = false;
            } else {
                if (params_base.kv_unified) {
                    SRV_TRC("%s", "idle slots will be saved to prompt cache and cleared upon starting a new task\n");
                } else {
                    // without a unified KV cache, clearing a slot frees no reusable room, so we only
                    // publish a RAM-cache copy of idle slots (their KV stays in VRAM) [TAG_IDLE_SLOT_CLEAR]
                    SRV_TRC("%s", "idle slots will be saved to prompt cache upon starting a new task\n");
                }
                SRV_DBG("%s", "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__\n");
            }
        }

        {
            const std::string & cfg = params_base.ui_config_json;
            if (!cfg.empty()) {
                try {
                    json json_settings = json::parse(cfg);
                    json_ui_settings = json_settings;
                } catch (const std::exception & e) {
                    SRV_ERR("%s: failed to parse UI config: %s\n", __func__, e.what());
                    return false;
                }
            }
        }

        // populate chat template params
        {
            common_chat_templates_ptr chat_templates;
            bool enable_thinking = false;

            try {
                chat_templates = common_chat_templates_init(model_tgt, params_base.chat_template);

                SRV_TRC("%s: chat template, example_format: '%s'\n", __func__,
                    common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

                // thinking is enabled if:
                // 1. It's not explicitly disabled via --reasoning off
                // 2. The chat template supports it
                const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
                enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;
                SRV_TRC("%s: chat template, thinking = %d\n", __func__, enable_thinking);
            } catch (const std::exception & e) {
                SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
                SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
                SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
                return false;
            }

            try {
                asr_prompt = server_chat_get_asr_prompt(model_tgt);
            } catch (const std::exception & e) {
                SRV_ERR("%s: \"asr\" chat template error: %s\n", __func__, e.what());
                return false;
            }

            // IMPORTANT: chat_params is reused across sleeping / resuming states,
            //            never store llama_context/llama_model pointers in chat_params,
            //            as they may be invalidated after sleeping
            chat_params = {
                /* use_jinja             */ params_base.use_jinja,
                /* prefill_assistant     */ params_base.prefill_assistant,
                /* reasoning_format      */ params_base.reasoning_format,
                /* chat_template_kwargs  */ params_base.default_template_kwargs,
                /* tmpls                 */ std::move(chat_templates),
                /* allow_image           */ mtmd_cap.vision,
                /* allow_audio           */ mtmd_cap.audio,
                /* allow_video           */ mtmd_cap.video,
                /* enable_thinking       */ enable_thinking,
                /* reasoning_budget      */ params_base.sampling.reasoning_budget_tokens,
                /* reasoning_budget_msg  */ params_base.sampling.reasoning_budget_message,
                /* media_path            */ params_base.media_path,
                /* media_allow_private   */ params_base.media_allow_private_urls,
                /* force_pure_content    */ params_base.force_pure_content_parser,
                /* json_schema           */ params_base.sampling.json_schema
            };
            chat_params.allow_video = mctx ? mtmd_support_video(mctx) : false;
            {
                char arch[64] = { 0 };
                if (model_tgt && llama_model_meta_val_str(model_tgt, "general.architecture", arch, sizeof(arch)) > 0) {
                    server_arch_chat_policy(arch, chat_params);
                    hyb_per_slot_reset = params_base.n_parallel > 1 && (llama_model_is_hybrid(model_tgt) || llama_model_is_recurrent(model_tgt));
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
                                    llama_n_ctx_seq(ctx_tgt), dsv4_prefill_chunk, dsv4_decode_per_chunk, dsv4_spec_max_active);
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
                            const int32_t n_mem_seq = (int32_t) llama_n_seq_max(ctx_tgt);
                            for (int32_t s = params_base.n_parallel; s < n_mem_seq && params_base.n_seq_pool > 0; ++s) {
                                dsv4_pool_entry e;
                                e.seq = s;
                                dsv4_pool.push_back(std::move(e));
                            }
                            if (dsv4_pool_on()) {
                                SRV_INF("%s: deepseek4 prefix pool: %zu pool sequences (ids %d .. %d, %d positions each), prefixes of >= %d tokens cut at multiples of %d\n", __func__,
                                        dsv4_pool.size(), dsv4_pool.front().seq, dsv4_pool.back().seq, llama_n_ctx_seq(ctx_tgt), dsv4_pool_min, dsv4_pool_align);
                            }
                        }
                    } else if (params_base.tp_enabled() && params_base.n_parallel > 1 && strcmp(arch, "qwen4exp") == 0) {
                        // qwen4exp: one KV stream per slot (the context forces kv_unified off), per-slot GDN / PLE recurrent rows sharded by head on
                        // every rank; batches, seq_rm, checkpoints and the n_cmpl copy are lockstep commands (test-qwen4exp-multiseq). The generic slot loop runs it.
                        SRV_INF("%s: qwen4exp under tensor parallelism: %d slots (%d positions each)\n", __func__, params_base.n_parallel, llama_n_ctx_seq(ctx_tgt));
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

            {
                auto caps = common_chat_templates_get_caps(chat_params.tmpls.get());
                auto it = params_base.default_template_kwargs.find("preserve_reasoning");
                bool supported = caps.at("supports_preserve_reasoning").get<bool>();
                bool specified = params_base.preserve_reasoning_specified;
                // note: the kwarg is enabled by default if not specified explicitly, so check the value
                bool enabled = it != params_base.default_template_kwargs.end() && it->second == "true";
                if (supported) {
                    SRV_TRC("preserve_reasoning kwarg: %s\n",
                            it == params_base.default_template_kwargs.end() ? "unset (template default)" : it->second.c_str());
                } else {
                    SRV_TRC("%s", "preserve_reasoning kwarg: not supported by template\n");
                }
                if (supported && !specified) {
                    SRV_WRN("%s", "chat template supports preserving reasoning, it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)\n");
                }
                if (supported && !enabled) {
                    SRV_INF("%s", "chat template supports preserving reasoning, consider enabling it via --reasoning-preserve\n");
                }
                if (!supported && specified && enabled) {
                    SRV_WRN("%s", "chat template does NOT support preserving reasoning, --reasoning-preserve has no effect\n");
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
        return !e.tokens.empty() && llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), e.seq) + 1 == (llama_pos) e.tokens.size();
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
        auto * mem = llama_get_memory(ctx_tgt);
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
        auto * mem = llama_get_memory(ctx_tgt);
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

    server_slot * get_slot_by_cmpl_id(const std::string & cmpl_id) {
        if (cmpl_id.empty()) {
            return nullptr;
        }

        for (server_slot & slot : slots) {
            if (slot.is_processing() && slot.task && slot.task->params.oaicompat_cmpl_id == cmpl_id) {
                return &slot;
            }
        }

        return nullptr;
    }

    std::vector<server_slot_info> get_slot_infos() const {
        std::vector<server_slot_info> res;
        for (const server_slot & slot : slots) {
            server_slot_info info = { slot.id, slot.task.get(), slot.is_processing(), slot.t_last_used, &slot.prompt, slot.n_ctx };

            info.is_running = slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT || slot.state == SLOT_STATE_GENERATING;
            info.is_paused = slot.state == SLOT_STATE_PREEMPTED;
            info.is_alora = lora_all_alora(slot.lora);
            info.is_text_only = slot.prompt.tokens.n_media() == 0;
            info.audio_wait = slot.audio_wait;
            info.preempt_epoch = slot.preempt_epoch;
            info.n_preempt_tokens = (int32_t) slot.preempt_tokens.size();

            res.push_back(info);
        }
        return res;
    }

    // the tasks that can give or take the start of a prompt
    static bool can_share_task(const server_task & task) {
        return (task.type == SERVER_TASK_TYPE_COMPLETION || task.type == SERVER_TASK_TYPE_INFILL)
            && !task.is_parent()
            && !task.is_child()
            && !task.is_stateless()
            && task.params.cache_prompt
            && task.params.cls_context_id.empty()
            && task.n_tokens_shared == 0;
    }

    // a busy slot that the task can copy the start of its prompt from, call after the prompt cache update
    server_slot_donor find_donor(const server_slot & slot, const server_task & task) {
        if (!can_share_prompt || !can_share_task(task)) {
            return {};
        }

        // the state is only valid for the same adapters, see launch_slot_with_task()
        const auto task_loras = get_task_lora(task);
        if (lora_all_alora(task_loras)) {
            return {};
        }

        auto infos = get_slot_infos();
        for (size_t i = 0; i < infos.size(); i++) {
            const server_slot & other = slots[i];
            infos[i].can_donate = other.is_processing()
                && other.task->type == task.type
                && can_share_task(*other.task)
                && are_lora_equal(other.lora, task_loras);

            const bool is_started = other.state != SLOT_STATE_IDLE && other.state != SLOT_STATE_WAIT_OTHER && other.state != SLOT_STATE_STARTED;
            infos[i].n_task_done = is_started ? other.prompt.n_tokens() : -1;
        }

        // the cached tokens are kept only if the adapters do not change
        const int32_t n_have = are_lora_equal(slot.lora, task_loras) ? slot.prompt.get_shareable_prefix(task.tokens, share_prompt_exact) : 0;

        return slot_sched.select_donor(infos, task, slot.id, n_have);
    }

    // start the slots that wait for a donor, with the start of the prompt copied from it if possible
    // call only when no token is pending in the batch: the copy takes the cells that exist now
    void start_waiting_slots() {
        for (auto & slot : slots) {
            slot.n_tokens_split = -1;
        }

        for (auto & slot : slots) {
            if (slot.state != SLOT_STATE_WAIT_OTHER || slot.id_slot_donor == -1) {
                continue;
            }

            server_slot & donor = *get_slot_by_id(slot.id_slot_donor);

            const bool same_task = donor.is_processing() && donor.task->id == slot.id_task_donor;
            const bool is_pending = same_task &&
                (donor.state == SLOT_STATE_WAIT_OTHER || donor.state == SLOT_STATE_STARTED || donor.state == SLOT_STATE_PROCESSING_PROMPT);

            const int32_t n_donor = same_task && are_lora_equal(donor.lora, slot.lora)
                ? donor.prompt.get_shareable_prefix(slot.task->tokens, share_prompt_exact) : 0;

            const bool past_split = donor.state == SLOT_STATE_PROCESSING_PROMPT && donor.prompt.n_tokens() > slot.n_tokens_donor;
            if (is_pending && n_donor < slot.n_tokens_donor && !past_split) {
                // the nearest split first, the donor goes on to the next one after the copy
                if (share_prompt_exact && (donor.n_tokens_split == -1 || donor.n_tokens_split > slot.n_tokens_donor)) {
                    donor.n_tokens_split = slot.n_tokens_donor;
                }
                continue;
            }

            const int32_t n_have = slot.prompt.get_shareable_prefix(slot.task->tokens, share_prompt_exact);

            if (n_donor > n_have) {
                SLT_INF(slot, "copying the first %d tokens of the prompt from slot %d (n_have = %d, n_wait = %d)\n", n_donor, donor.id, n_have, slot.n_tokens_donor);
                SLT_DBG(slot, "%s", "__TEST_TAG_SHARE_PROMPT__\n");

                donor.copy_prefix_to(slot, n_donor, share_prompt_exact);
            } else {
                SLT_WRN(slot, "nothing to copy from slot %d (n_donor = %d, n_have = %d, n_wait = %d)\n", donor.id, n_donor, n_have, slot.n_tokens_donor);
            }

            slot.id_slot_donor  = -1;
            slot.id_task_donor  = -1;
            slot.n_tokens_donor = 0;

            slot.state = SLOT_STATE_STARTED;
        }
    }

    // save idle slots (except id_slot_keep) to the prompt cache; with a unified KV cache, also clear them
    void cache_idle_slots(int32_t id_slot_keep = -1) {
        if (!params_base.cache_idle_slots) {
            return;
        }

        for (auto & slot : slots) {
            if (slot.id != id_slot_keep && !slot.is_processing()) {
                SLT_TRC(slot, "%s", "saving idle slot to prompt cache\n");

                if (slot.prompt_save(*prompt_cache)) {
                    SLT_DBG(slot, "%s", "__TEST_TAG_CACHE_IDLE_SLOT__\n");
                    prompt_cache->update();
                }

                if (params_base.kv_unified) {
                    // [TAG_IDLE_SLOT_CLEAR]
                    slot.prompt_clear();
                }
            }
        }
    }

    // call only when the task is sure to launch on the slot
    void update_prompt_cache(server_slot & slot, const server_task & task) {
        SRV_TRC("%s", "updating prompt cache\n");

        const int64_t t_start = ggml_time_us();

        slot.prompt_save(*prompt_cache);

        const auto lora = get_task_lora(task);

        if (!slot.prompt_load(*prompt_cache, task.tokens, lora)) {
            slot.prompt_clear();

            // with a unified KV cache, the restore can fail because idle slots still hold the cells it needs
            // the cache entry is kept on failure, so free those slots and retry once
            if (params_base.kv_unified && params_base.cache_idle_slots) {
                cache_idle_slots(slot.id);

                SLT_INF(slot, "%s", "retrying prompt restore after clearing idle slots\n");

                if (!slot.prompt_load(*prompt_cache, task.tokens, lora)) {
                    slot.prompt_clear();
                }
            }
        }

        prompt_cache->update();

        SRV_TRC("prompt cache update took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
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

                slot.prompt_clear();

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

    // per-request lora if given, otherwise the global config
    std::vector<common_adapter_lora_info> get_task_lora(const server_task & task) const {
        return task.params.lora.empty() ? params_base.lora_adapters : construct_lora_list(task.params.lora);
    }

    bool launch_slot_with_task(server_slot & slot, server_task && task) {
        slot.t_queued_us = ggml_time_us();
        auto task_loras = get_task_lora(task);

        // the state can come from the prompt cache, so it is compared with its own lora config, not with the one of the last task
        if (!are_lora_equal(task_loras, slot.prompt.lora)) {
            // if lora has changed, check to see if the cache should be cleared
            if (lora_should_clear_cache(slot.prompt.lora, task_loras)) {
                SLT_TRC(slot, "clearing cache for lora change. %zu loras -> %zu loras\n", slot.prompt.lora.size(), task_loras.size());
                slot.prompt.clear();
            } else {
                SLT_TRC(slot, "keeping cache for alora. %zu target loras\n", task_loras.size());

            }
        }
        slot.lora = task_loras;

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

        slot.prompt.lora = slot.lora;

        slot.prompt.n_system = -1;
        slot.prompt.last_user_pos = task.params.message_spans.last_user_message_pos();
        for (const auto & span : task.params.message_spans.spans) {
            if (span.role == COMMON_CHAT_ROLE_USER) {
                slot.prompt.n_system = (int32_t) span.pos;
                break;
            }
        }

        if (!task.tokens.validate(ctx_tgt)) {
            send_error(task, "Prompt contains invalid tokens", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        SLT_DBG(slot, "launching slot : %s\n", safe_json_to_str(slot.to_json()).c_str());

        if (task.type == SERVER_TASK_TYPE_TTS) {
            GGML_ASSERT(has_cap_tts()); // should already checked in route handler
            if (!slot.tts.is_supported()) {
                slot.tts.ctx.init(ctx_tgt, slot.mctx);
            }
            // mtmd_helper always re-eval the whole prompt
            slot.prompt_clear();
            task.tts_inp.data.seq_id = slot.id;
            const int32_t ret = slot.tts.ctx.set_input(task.tts_inp.get());
            if (ret == 2) {
                send_error(task, "invalid TTS input: the model may not support \"speed\", \"loudness\", \"cfg_scale\" or \"flow_steps\", see the server log", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            if (ret != 0) {
                send_error(task, "failed to process TTS prompt", ERROR_TYPE_SERVER);
                return false;
            }
        }

        // realtime transcription: the rows come from the audio stream, the helper may bias some tokens
        if (task.type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            auto sparams = mtmd_audio_stream_params_default();
            sparams.prompt   = asr_prompt.data();
            sparams.n_prompt = asr_prompt.size();
            slot.audio_stream.reset(mtmd_audio_stream_init(mctx, sparams));
            if (!slot.audio_stream) {
                send_error(task, "failed to initialize the audio stream", ERROR_TYPE_SERVER);
                return false;
            }
            if (!asr_prompt.empty()) {
                for (const auto & b : mtmd_helper::audio_stream_logit_bias(mctx, model_tgt)) {
                    task.params.sampling.logit_bias.push_back(b);
                }
            }
        }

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

            // Prefer native cached llguidance grammar directly for non-lazy OpenAI response_format
            // / json_schema requests so we avoid compiling GBNF from scratch and unlock zero-clone
            // Jump-Forward + O(1) speculative rollback.
            bool upgraded_to_llg = false;
            bool llg_was_cached  = false;
            if (task.params.llg_jump_forward && common_llg_jump_forward_enabled() &&
                !task.params.llg_jump_forward_schema.empty() &&
                !sampling.grammar_lazy &&
                sampling.grammar_triggers.empty()) {
                const std::string llg_lark = "%llguidance {}\nstart: %json " + task.params.llg_jump_forward_schema;
                if (common_llg_can_compile(vocab, "lark", llg_lark.c_str(), &llg_was_cached)) {
                    sampling.grammar = common_grammar(COMMON_GRAMMAR_TYPE_USER, llg_lark);
                    upgraded_to_llg  = true;
                }
            }

            // Auto-enable GPU greedy argmax backend sampling for strictly greedy FastApply
            // (`has_prediction` with temp == 0, no grammar, no n_probs, no penalties/biases) so
            // 16..128-token verify batches transfer 512 bytes of token IDs instead of ~127 MB FP32 logits.
            const bool pred_greedy_eligible =
                    task.params.has_prediction &&
                    server_sampling_is_pure_greedy(sampling) &&
                    sampling.temp == 0.0f &&
                    sampling.n_probs == 0 &&
                    !task.params.llg_jump_forward &&
                    task.params.n_cmpl <= 1 &&
                    !params_base.tp_enabled() &&
                    params_base.split_mode != LLAMA_SPLIT_MODE_TENSOR &&
                    !common_auto_backend_sampling_disabled(params_base);
            if (pred_greedy_eligible && !sampling.backend_sampling) {
                sampling.backend_sampling             = true;
                task.params.sampling.backend_sampling = true;
            }

            try {
                slot.smpl.reset(common_sampler_init(model_tgt, sampling));
            } catch (std::exception & e) {
                std::string err_msg = std::string("Failed to initialize samplers: ") + e.what();
                send_error(task, err_msg, ERROR_TYPE_INVALID_REQUEST);

                return false;
            }

            if (task.params.thinking_forced_open) {
                common_sampler_set_in_think(slot.smpl.get(), true);
            }

            const bool need_pre_sample_logits = task.params.sampling.n_probs > 0 && !task.params.post_sampling_probs;


            if (const std::string why = tp_refusal(params_base, task.params.sampling.backend_sampling ? "backend_sampling" : ""); !why.empty()) {
                send_error(task, why, ERROR_TYPE_INVALID_REQUEST);
                return false;
            }

            bool use_backend_sampling = sampling.backend_sampling;


            // Logprobs / pre-sampling logits and grammars fall back seamlessly to CPU sampling per slot
            use_backend_sampling &= !need_pre_sample_logits;
            use_backend_sampling &= (sampling.n_probs == 0);
            use_backend_sampling &= common_grammar_value(sampling.grammar).empty();
            use_backend_sampling &= common_sampler_is_backend_sampling(slot.smpl.get());

            use_backend_sampling &= !(slot.spec_escalate && task.params.spec_escalate.enabled);
            // TODO: check verify if this actually works with TTS
            use_backend_sampling &= task.type != SERVER_TASK_TYPE_TTS;


            // think-branch-penalty and reasoning-budget are CPU samplers
            use_backend_sampling &= !(sampling.think_branch_penalty > 0.0f || sampling.reasoning_budget >= 0);
            use_backend_sampling &= !sampling.confidence_tracking;
            use_backend_sampling &= !(task.params.deepconf_brake_threshold > 0.0f);
            const llama_judi_config judi_cfg_task = common_speculative_judi_resolve_config(
                    params_base.speculative.judi, sampling.temp);
            use_backend_sampling &= !(params_base.speculative.fly.enabled && slot.spec_fly);
            use_backend_sampling &= !llama_judi_is_active(&judi_cfg_task);
            use_backend_sampling &= !(params_base.speculative.judge_eps > 0.0f && sampling.temp <= 0.0f);
            use_backend_sampling &= !(params_base.inkling_exit_entropy > 0.0f && slots.size() == 1);

            // Stochastic `has_prediction` requires raw logits for rejection sampling; strictly greedy
            // verification only needs argmax(logits[i]) and uses the 2D GPU argmax backend fast-path.
            bool is_pure_greedy_chain = false;
            const bool batched_2d_ok = server_sampler_chain_is_batched_2d_eligible(
                    common_sampler_get(slot.smpl.get()), sampling, is_pure_greedy_chain);
            const bool pred_greedy_ok =
                    is_pure_greedy_chain &&
                    server_sampling_is_pure_greedy(sampling) &&
                    sampling.n_probs == 0;
            use_backend_sampling &= (!task.params.has_prediction || pred_greedy_ok);
            use_backend_sampling &= !task.params.llg_jump_forward;
            // For n > 1 shared-prefix forks (G=8 RLVR rollouts), sibling slots sample independently
            // from the shared prefill logit row using distinct RNG seeds (seed + k).
            // Pure greedy (deterministic argmax) and batched 2D top-k prefiltering (each sibling
            // samples its own CPU dist(seed + k) over the shared top-K candidates) preserve exact
            // per-sibling independence while eliminating full-vocab logit D2H copies.
            use_backend_sampling &= (task.params.n_cmpl <= 1 || batched_2d_ok);
            if (params_base.n_parallel >= 8) {
                // Never enter the slow N-chain serial backend path at high concurrency;
                // only offload slots eligible for batched 2D GPU greedy or batched 2D GPU top-k.
                use_backend_sampling &= batched_2d_ok;
            }

            if (slot.smpl) {
                // Gate GBNF rollback snapshotting strictly on speculative / FastApply tasks (0 clones otherwise).
                common_sampler_set_rollback_enabled(slot.smpl.get(), slot.spec != nullptr || task.params.has_prediction);
                if (task.params.llg_jump_forward && common_llg_jump_forward_enabled()) {
                    common_sampler_set_jump_forward(slot.smpl.get(), true, task.params.llg_jump_forward_schema);
                    slot.llg_grammar_cache_hit = upgraded_to_llg ? llg_was_cached : common_llg_last_init_cache_hit();
                } else if (upgraded_to_llg) {
                    slot.llg_grammar_cache_hit = llg_was_cached;
                }
            }

            // Arm single-stream DeepConf <think> confidence brake when opted-in
            if (task.params.deepconf_brake_threshold > 0.0f) {
                llama_deepconf_brake_config bcfg;
                bcfg.brake_threshold    = task.params.deepconf_brake_threshold;
                bcfg.min_think_tokens   = task.params.deepconf_min_think_tokens;
                bcfg.convergence_window = task.params.deepconf_convergence_window;
                bcfg.max_think_budget   = task.params.sampling.reasoning_budget_tokens > 0
                        ? task.params.sampling.reasoning_budget_tokens
                        : (task.params.n_predict > 0 ? task.params.n_predict : 1024);
                slot.deepconf_brake.configure(bcfg);
                const auto & gp = task.params.sampling.generation_prompt;
                const size_t open_p  = gp.rfind("<think>");
                const size_t close_p = gp.rfind("</think>");
                if (open_p != std::string::npos && (close_p == std::string::npos || open_p > close_p)) {
                    slot.deepconf_brake.set_in_think(true);
                }
            } else {
                slot.deepconf_brake.reset();
            }

            if (slot.smpl && task.params.n_cmpl > 1 && task.params.sampling.deepconf_eta > 0.0f) {
                const int group_id = task.is_child() ? task.id_parent : task.id;
                auto & grp = deepconf_groups[group_id];
                if (grp.eta <= 0.0f) {
                    grp.eta           = llama_deepconf_normalize_eta_pct(task.params.sampling.deepconf_eta);
                    grp.total_members = task.params.n_cmpl;
                    grp.warmup_target = std::max<int32_t>(1, task.params.n_cmpl / 4);
                    grp.coordinator.configure(grp.total_members, grp.eta, grp.warmup_target, 16);
                }
                grp.coordinator.register_branch(task.id);
                if (grp.calibrated && task.params.sampling.deepconf_min_conf <= 0.0f) {
                    common_sampler_set_confidence_threshold(slot.smpl.get(), grp.calibrated_threshold);
                }
            }

            // Seed slot-local Zero-VRAM CPU SuffixTree + Tier-0 speculative suffix tree with
            // Hybrid-CLS-v2 repo spans and OpenAI `prediction` (FastApply) content tokens.
            if (slot.suffix_tree) {
                llama_suffix_tree_clear_source(slot.suffix_tree.get(), LLAMA_SUFFIX_SRC_PREDICTION);
                llama_suffix_tree_clear_source(slot.suffix_tree.get(), LLAMA_SUFFIX_SRC_REPO_CLS);
                if (!task.params.cls_context_id.empty()) {
                    auto & cls_mgr = llama_cls_context_manager::global(llama_fast_cache::global().kv_cache_dir());
                    llama_suffix_tree_ingest_cls_context(slot.suffix_tree.get(), cls_mgr, task.params.cls_context_id);
                }
                if (task.params.has_prediction && !task.params.prediction_tokens.empty()) {
                    llama_suffix_tree_append(
                            slot.suffix_tree.get(),
                            LLAMA_SUFFIX_SRC_PREDICTION,
                            task.params.prediction_tokens.data(),
                            task.params.prediction_tokens.size());
                }
            }
            if (spec) {
                // Keep FastApply prediction.content owned exclusively by slot.suffix_tree
                // (up to 128-token adaptive window) so spec cleanly serves as edit-hunk fallback
                // without conflicting prediction cursors or MoE K-cap throttling.
                common_speculative_clear_prediction(spec.get(), slot.id);
                if (!task.params.cls_prefix_tokens.empty()) {
                    llama_tokens cls_toks(task.params.cls_prefix_tokens.begin(), task.params.cls_prefix_tokens.end());
                    common_speculative_seed_cls_spans(spec.get(), slot.id, cls_toks);
                }
            }

            // TODO: tmp until backend sampling is fully implemented
            if (use_backend_sampling) {
                llama_set_sampler(ctx_tgt, slot.id, common_sampler_get(slot.smpl.get()));
            } else {
                llama_set_sampler(ctx_tgt, slot.id, nullptr);
            }

            SLT_TRC(slot, "sampler chain: %s\n", common_sampler_print(slot.smpl.get()).c_str());
            SLT_TRC(slot, "sampler params: \n%s\n", task.params.sampling.print().c_str());

            if (spec && !common_speculative_get_synth_probs(spec.get()).empty()) {
                const uint32_t seed = task.params.sampling.seed == LLAMA_DEFAULT_SEED
                    ? std::random_device{}()
                    : task.params.sampling.seed;
                slot.spec_synth_rng.seed(seed);
            }
        } else {
            slot.smpl.reset();
        }

        slot.spec_escalate_active = (slot.spec_escalate != nullptr && task.params.spec_escalate.enabled && task.need_sampling() && !mctx);

        // the per-request limit takes priority over the global one
        slot.n_predict_max = task.params.n_predict != -1 ? task.params.n_predict : params_base.n_predict;


        slot.task = std::make_unique<const server_task>(std::move(task));

        if (slot.task->type == SERVER_TASK_TYPE_TTS) {
            slot.state = SLOT_STATE_PROCESSING_PROMPT;
        } else {
            slot.state = slot.task->is_child()
                ? SLOT_STATE_WAIT_OTHER // wait for the parent to process prompt
                : SLOT_STATE_STARTED;
        }

        // no prompt, the rows come from the audio stream, which audio controls reach from now on
        if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            slot.prompt_clear();
            slot.init_sampler();
            slot.sampled = LLAMA_TOKEN_NULL;
            slot.i_batch = -1;
            slot.stats.update_prompt_start();
            slot.state = SLOT_STATE_GENERATING;
            send_partial_response(slot, {}, false, true);
        }

        // no prompt either, the session appends text and audio and asks for responses with its controls
        if (slot.task->type == SERVER_TASK_TYPE_REALTIME) {
            slot.rt = std::make_unique<server_realtime_slot>(ctx_tgt, mctx, slot.id, slot.n_ctx, slot.task->params.sampling,
                                                             queue_results, slot.task->id, slot.task->index);
            slot.prompt_clear();
            slot.stats.update_prompt_start();
            slot.state      = SLOT_STATE_GENERATING;
            slot.audio_wait = true;
            send_partial_response(slot, {}, false, true);
        }

        // reset server kill-switch counter
        n_empty_consecutive = 0;

        SLT_INF(slot, "processing task, is_child = %d\n", slot.task->is_child());
        return true;
    }

    bool process_token(completion_token_output & result, server_slot & slot) {
        // remember which tokens were sampled - used for repetition penalties during sampling
        const std::string token_str = result.text_to_send;
        slot.sampled = result.tok;

        slot.generated.append(token_str, result.tok);
        if (slot.task->params.return_tokens) {
            slot.generated_tokens.push_back(result.tok);
        }
        slot.has_next_token = true;

        // Inkling-2-Loop monotonic post-thinking early-exit (--inkling-exit-after-think):
        // Keep full 3-pass reasoning during <think>/<|content_thinking|>, then drop to
        // inkling_exit_after_think passes once the answer section starts (KV-cache exact).
        if (params_base.inkling_exit_after_think > 0 && slots.size() == 1 && !slot.inkling_exited_think) {
            if (!slot.inkling_seen_think &&
                (token_str.find("<|content_thinking|>") != std::string::npos ||
                 token_str.find("<think>") != std::string::npos)) {
                slot.inkling_seen_think = true;
            } else if (slot.inkling_seen_think &&
                       (token_str.find("<|content_text|>") != std::string::npos ||
                        token_str.find("</think>") != std::string::npos)) {
                slot.inkling_exited_think = true;
                const int32_t target_p = params_base.inkling_exit_after_think;
                if (slot.inkling_passes_cur == 0 || target_p < slot.inkling_passes_cur) {
                    slot.inkling_passes_cur = target_p;
                    llama_set_inkling_max_passes(ctx_tgt, target_p);
                    SLT_INF(slot, "inkling early-exit: post-think transition -> max_passes=%d\n", target_p);
                }
            }
        }

        // check if there is incomplete UTF-8 character at the end
        bool incomplete = validate_utf8(slot.generated.text) < slot.generated.text.size();

        // search stop word and delete it
        if (!incomplete) {
            size_t pos = std::min(slot.n_sent_text, slot.generated.text.size());

            const std::string str_test = slot.generated.text.substr(pos);
            bool send_text = true;

            size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                slot.generated.truncate(pos + stop_pos);
                pos = std::min(slot.n_sent_text, slot.generated.text.size());
            } else if (slot.has_next_token && !llama_vocab_is_eog(vocab, result.tok) ) {
                stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            // check if there is any token to predict
            if (send_text) {
                // no send the stop word in the response
                result.text_to_send = slot.generated.text.substr(pos, std::string::npos);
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
            slot.stop           = STOP_TYPE_LIMIT_CONTEXT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped due to running out of context capacity, prompt.n_tokens() = %d, task.n_tokens = %d, n_gen = %d, n_ctx = %d\n",
                    slot.prompt.n_tokens(), slot.task->n_tokens(), (int) slot.stats.n_gen, slot.n_ctx);
        }

        // check the limits
        if (slot.stats.n_gen > 0 && slot.has_next_token && !slot.has_budget()) {
            slot.stop           = STOP_TYPE_LIMIT_TOKEN;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped by limit, n_gen = %d, n_predict = %d\n", (int) slot.stats.n_gen, slot.task->params.n_predict);
        }

        if (slot.has_next_token && slot.smpl) {
            const llama_confidence_stats conf_st = common_sampler_get_confidence_stats(slot.smpl.get());

            // Mode 1: Single-stream DeepConf <think> confidence brake (convergence & loop detection)
            if (slot.deepconf_brake.is_enabled()) {
                const auto bst = slot.deepconf_brake.observe(
                        result.tok, token_str, conf_st.last_token_conf, conf_st.group_conf, conf_st.active);
                if (bst.inject_close_think) {
                    common_sampler_reasoning_budget_force(slot.smpl.get());
                    SLT_INF(slot, "DeepConf <think> brake triggered (%s) at think_tokens=%d -> forcing </think> (est_saved=%d)\n",
                            bst.brake_reason.c_str(), bst.think_tokens, bst.tokens_saved);
                }
            }

            // Mode 2: Parallel Best-of-N mid-flight branch pruning
            bool coord_pruned = false;
            if (conf_st.active && slot.task && slot.task->params.n_cmpl > 1 &&
                slot.task->params.sampling.deepconf_eta > 0.0f) {
                const int group_id = slot.task->is_child() ? slot.task->id_parent : slot.task->id;
                auto git = deepconf_groups.find(group_id);
                if (git != deepconf_groups.end()) {
                    auto & grp = git->second;
                    coord_pruned = grp.coordinator.update_branch(
                            slot.task->id, conf_st.n_tokens, conf_st.group_conf, conf_st.min_group_conf);

                    if (!grp.calibrated && slot.task->params.sampling.deepconf_min_conf <= 0.0f) {
                        const int32_t min_warm_toks = std::max<int32_t>(32, std::min<int32_t>(128, slot.task->params.sampling.deepconf_window));
                        std::vector<int> newly_pruned;
                        if (grp.coordinator.try_calibrate_online(min_warm_toks, newly_pruned, &llama_deepconf_calibrate_threshold)) {
                            grp.calibrated           = true;
                            grp.calibrated_threshold = grp.coordinator.calibrated_threshold();
                            for (auto & other : slots) {
                                if (!other.is_processing() || !other.task || !other.smpl) continue;
                                const int other_gid = other.task->is_child() ? other.task->id_parent : other.task->id;
                                if (other_gid == group_id) {
                                    common_sampler_set_confidence_threshold(other.smpl.get(), grp.calibrated_threshold);
                                }
                            }
                            if (std::find(newly_pruned.begin(), newly_pruned.end(), slot.task->id) != newly_pruned.end()) {
                                coord_pruned = true;
                            }
                        }
                    }
                }
            }

            if (conf_st.active && (conf_st.should_prune || coord_pruned)) {
                slot.stop           = STOP_TYPE_PRUNED;
                slot.has_next_token = false;
                SLT_INF(slot, "pruned by DeepConf (group_conf=%.4f, min_group_conf=%.4f, threshold=%.4f, n_tokens=%d)\n",
                        conf_st.group_conf, conf_st.min_group_conf, conf_st.prune_threshold, conf_st.n_tokens);
            }
        }

        const bool hit_token_or_context_limit = slot.stop == STOP_TYPE_LIMIT_TOKEN || slot.stop == STOP_TYPE_LIMIT_CONTEXT;

        if (slot.has_new_line) {
            // require that each new line has a whitespace prefix (i.e. indentation) of at least slot.params.n_indent
            if (slot.task->params.n_indent > 0) {
                // check the current indentation
                // TODO: improve by not doing it more than once for each new line
                if (slot.last_nl_pos > 0) {
                    size_t pos = slot.last_nl_pos;

                    int n_indent = 0;
                    while (pos < slot.generated.text.size() && (slot.generated.text[pos] == ' ' || slot.generated.text[pos] == '\t')) {
                        n_indent++;
                        pos++;
                    }

                    if (pos < slot.generated.text.size() && n_indent < slot.task->params.n_indent) {
                        // Still trim the line if the token or context limit stopped generation.
                        if (!hit_token_or_context_limit) {
                            slot.stop = STOP_TYPE_LIMIT_INDENTATION;
                            SLT_DBG(slot, "stopped by indentation limit, n_gen = %d, n_indent = %d\n", (int) slot.stats.n_gen, n_indent);
                        }
                        slot.has_next_token = false;

                        // cut the last line
                        slot.generated.truncate(pos);
                    }
                }

                // find the next new line
                {
                    const size_t pos = slot.generated.text.find('\n', slot.last_nl_pos);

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
            if (slot.stop == STOP_TYPE_NONE && slot.task->params.t_max_predict_ms > 0 && slot.stats.t_gen_ms() > slot.task->params.t_max_predict_ms) {
                slot.stop           = STOP_TYPE_LIMIT_TIME;
                slot.has_next_token = false;

                SLT_DBG(slot, "stopped by time limit, n_gen = %d, t_max_predict_ms = %d ms\n", (int) slot.stats.n_gen, (int) slot.task->params.t_max_predict_ms);
            }
        }

        if (llama_vocab_is_eog(vocab, result.tok)) {
            slot.stop           = STOP_TYPE_EOS;
            slot.has_next_token = false;

            SLT_DBG(slot, "%s", "stopped by EOS\n");
        }

        SLT_DBG(slot, "n_gen = %d, n_remaining = %d, next token: %5d '%s'\n", (int) slot.stats.n_gen, slot.n_remaining(), result.tok, token_str.c_str());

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
                // Some samplers do return 0.0 probabilities, others don't.
                // Filter 0.0 probailities, to ensure the behavior is consistent.
                if (cur_p->data[i].p == 0.0) {
                    break;
                }

                result.probs.push_back({
                    cur_p->data[i].id,
                    common_token_to_piece(ctx_tgt, cur_p->data[i].id, special),
                    cur_p->data[i].p
                });
            }
        } else {
            std::vector<llama_token_data> cur = get_token_probabilities(ctx_tgt, idx, n_probs_request);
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
                    common_token_to_piece(ctx_tgt, cur[i].id, special),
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

    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress, bool is_begin = false) {
        auto res = std::make_unique<server_task_result_cmpl_partial>();

        res->id    = slot.task->id;
        res->index = slot.task->index;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = slot.task->n_tokens();
            res->progress.cache     = slot.stats.n_prompt_cached;
            res->progress.processed = slot.prompt.tokens.size();
            res->progress.time_ms   = slot.stats.t_elapsed_us() / 1000;
        }
        if (is_begin) {
            res->is_begin = true;
        } else {
            res->content = slot.generated.substr(slot.n_sent_text - tkn.text_to_send.size(), tkn.text_to_send.size());
            res->tokens.assign(1, tkn.tok);
        }

        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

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
            res->stats = slot.stats;
        }

        queue_results.send(std::move(res));
    }

    void send_tts_result(server_slot & slot, int32_t sample_rate, const char * data, size_t data_len, bool final) {
        auto res = std::make_unique<server_task_result_tts>();

        res->id          = slot.task->id;
        res->index       = slot.task->index;
        res->sample_rate = sample_rate;
        res->audio.assign(data, data_len);
        res->final       = final;

        queue_results.send(std::move(res));
    }

    void send_final_response(server_slot & slot) {
        auto res = std::make_unique<server_task_result_cmpl_final>();

        res->id      = slot.task->id;
        res->id_slot = slot.id;

        res->index = slot.task->index;

        // keep copy of last generated text for debugging purposes
        if (slots_debug) {
            slot.debug_generated_text = slot.generated.text;
        }

        // in stream mode, content and tokens are already in last partial chunk
        if (slot.task->params.stream) {
            res->content     = {};
            res->tokens      = llama_tokens{};
        } else {
            res->content     = std::move(slot.generated);
            res->tokens      = std::move(slot.generated_tokens);
        }
        res->stats           = slot.stats;
        res->prompt          = slot.task->tokens.detokenize(ctx_tgt, true);
        res->response_fields = std::move(slot.task->params.response_fields);

        res->truncated                  = slot.truncated;
        res->n_decoded                  = slot.stats.n_gen;
        res->n_prompt_tokens            = slot.task->n_tokens();
        res->n_prompt_tokens_cache      = slot.stats.n_prompt_cached;
        res->n_tokens_cached            = slot.prompt.n_tokens();
        res->has_prediction             = slot.task->params.has_prediction;
        res->accepted_prediction_tokens = slot.pred_accepted_tokens;
        res->rejected_prediction_tokens = slot.pred_rejected_tokens;
        res->llg_jump_forward_active    = slot.task->params.llg_jump_forward;
        res->llg_ff_tokens_injected     = slot.ff_tokens_injected;
        res->llg_ff_jumps               = slot.ff_jumps;
        res->llg_grammar_cache_hit      = slot.llg_grammar_cache_hit;
        res->n_batch_slots              = slot.n_batch_slots_max;
        res->sampling_ms                = (double) slot.t_sampling_us / 1000.0;
        res->has_new_line               = slot.has_new_line;
        res->stopping_word         = slot.stopping_word;
        res->stop                  = slot.stop;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        if (slot.smpl) {
            res->confidence = common_sampler_get_confidence_stats(slot.smpl.get());
        }
        if (slot.deepconf_brake.is_enabled()) {
            const auto bst = slot.deepconf_brake.status();
            res->deepconf_brake_enabled   = bst.enabled;
            res->deepconf_brake_triggered = bst.brake_triggered;
            res->deepconf_brake_reason    = bst.brake_reason;
            res->deepconf_think_tokens    = bst.think_tokens;
            res->deepconf_tokens_saved    = bst.tokens_saved;
        }
        if (res->confidence.active && slot.task->params.n_cmpl > 1 && slot.task->params.sampling.deepconf_eta > 0.0f) {
            const int group_id = slot.task->is_child() ? slot.task->id_parent : slot.task->id;
            auto & grp = deepconf_groups[group_id];
            if (grp.eta <= 0.0f) {
                grp.eta           = llama_deepconf_normalize_eta_pct(slot.task->params.sampling.deepconf_eta);
                grp.total_members = slot.task->params.n_cmpl;
                grp.warmup_target = std::max<int32_t>(1, slot.task->params.n_cmpl / 4);
                grp.coordinator.configure(grp.total_members, grp.eta, grp.warmup_target, 16);
            }
            ++grp.finished_members;
            std::vector<int> newly_pruned;
            const bool just_calibrated = grp.coordinator.finish_branch(
                    slot.task->id,
                    res->confidence.n_tokens,
                    res->confidence.min_group_conf,
                    res->stop == STOP_TYPE_PRUNED,
                    newly_pruned,
                    &llama_deepconf_calibrate_threshold);
            if (just_calibrated && slot.task->params.sampling.deepconf_min_conf <= 0.0f) {
                grp.calibrated           = true;
                grp.calibrated_threshold = grp.coordinator.calibrated_threshold();
                for (auto & other : slots) {
                    if (!other.is_processing() || !other.task || !other.smpl) {
                        continue;
                    }
                    const int other_gid = other.task->is_child() ? other.task->id_parent : other.task->id;
                    if (other_gid == group_id) {
                        common_sampler_set_confidence_threshold(other.smpl.get(), grp.calibrated_threshold);
                    }
                }
            }
            const auto gsum = grp.coordinator.summary();
            res->deepconf_branches_total  = gsum.total_branches;
            res->deepconf_branches_pruned = gsum.pruned_branches;
            res->deepconf_tokens_saved   += gsum.tokens_saved_est;
            if (grp.finished_members >= grp.total_members) {
                deepconf_groups.erase(group_id);
            }
        }

        res->verbose           = slot.task->params.verbose;
        res->stream            = slot.task->params.stream;
        res->include_usage     = slot.task->params.include_usage;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            if (!slot.task->params.stream && slot.stop == STOP_TYPE_WORD) {
                const llama_tokens stop_word_toks = common_tokenize(ctx_tgt, slot.stopping_word, false);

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

    void send_embedding(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_embd>();
        res->id        = slot.task->id;
        res->index     = slot.task->index;
        res->n_tokens  = slot.task->n_tokens();
        res->res_type  = slot.task->params.res_type;

        const int n_embd_out = llama_model_n_embd_out(model_tgt);

        std::vector<float> embd_res(n_embd_out, 0.0f);

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = nullptr;
            if (llama_pooling_type(slot.ctx_tgt) == LLAMA_POOLING_TYPE_NONE) {
                embd = llama_get_embeddings_ith(slot.ctx_tgt, i);
            } else {
                embd = llama_get_embeddings_seq(slot.ctx_tgt, batch.tokens[i].seq_id);
            }

            if (embd == nullptr) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->embedding.push_back(std::vector<float>(n_embd_out, 0.0f));
                continue;
            }

            // normalize only when there is pooling
            if (llama_pooling_type(slot.ctx_tgt) != LLAMA_POOLING_TYPE_NONE) {
                common_embd_normalize(embd, embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
                res->embedding.push_back(embd_res);
                break;
            }

            res->embedding.emplace_back(embd, embd + n_embd_out);
        }

        SLT_DBG(slot, "%s", "sending embeddings\n");

        queue_results.send(std::move(res));
    }

    void send_decision(const server_slot & slot, const common_batch & batch, int32_t i_batch) {
        auto res = std::make_unique<server_task_result_decision>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        const auto & decision = slot.task->decision;

        if (decision.pooled) {
            const float * embd = llama_get_embeddings_seq(slot.ctx_tgt, slot.id);
            if (embd == nullptr) {
                send_error(slot, "failed to get the class scores", ERROR_TYPE_SERVER);
                return;
            }
            res->scores.assign(embd, embd + llama_model_n_embd_out(model_tgt));
        } else if (!decision.labels.empty()) {
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            const size_t  n_out   = decision.label_groups.empty() ? decision.labels.size() : decision.label_groups.size();
            GGML_ASSERT(decision.label_pos.empty() || decision.label_pos.size() == n_out);
            size_t i = 0;
            for (size_t o = 0; o < n_out; o++) {
                const int32_t i_out  = decision.label_pos.empty() ? i_batch : i_batch - (slot.task->n_tokens() - 1 - decision.label_pos[o]);
                const float * logits = llama_get_logits_ith(slot.ctx_tgt, i_out);
                if (logits == nullptr) {
                    send_error(slot, "failed to get logits", ERROR_TYPE_SERVER);
                    return;
                }
                const size_t n = decision.label_groups.empty() ? 1 : decision.label_groups[o];
                GGML_ASSERT(n > 0 && i + n <= decision.labels.size());
                float score = -INFINITY;
                for (size_t j = i; j < i + n; j++) {
                    GGML_ASSERT(decision.labels[j] >= 0 && decision.labels[j] < n_vocab);
                    score = std::max(score, logits[decision.labels[j]]);
                }
                res->scores.push_back(score);
                i += n;
            }
        } else {
            // the outputs of this slot in this batch are the last tokens of the prompt
            std::vector<int32_t> idx;
            for (int i = 0; i < batch.size(); ++i) {
                if (batch.tokens[i].output && batch.tokens[i].seq_id == slot.id) {
                    idx.push_back(i);
                }
            }
            const int32_t pos_first = slot.prompt.n_tokens() - (int32_t) idx.size();
            auto get_embd = [&](int32_t pos) -> const float * {
                const int32_t i = pos - pos_first;
                return i >= 0 && i < (int32_t) idx.size() ? llama_get_embeddings_ith(slot.ctx_tgt, idx[i]) : nullptr;
            };

            // joint head (decision model): one score per option span
            for (size_t i = 0; i < decision.span_types.size(); i++) {
                if (decision.span_types[i] != LLAMA_POOL_SPAN_TYPE_DECISION_OPTION) {
                    continue;
                }
                const float * embd = llama_get_embeddings_pool_span(slot.ctx_tgt, i + 1);
                if (embd == nullptr) {
                    send_error(slot, "failed to get embeddings", ERROR_TYPE_SERVER);
                    return;
                }
                res->scores.push_back(embd[0]);
            }

            const int32_t n_embd_out = llama_model_n_embd_out(model_tgt);
            const int32_t n_pointer  = n_embd_out / 2;
            const float * embd_q = decision.pointer >= 0 ? get_embd(decision.pointer) : nullptr;
            GGML_ASSERT(decision.column >= 0 && decision.column < n_embd_out);

            for (const int32_t marker : decision.markers) {
                const float * embd = get_embd(marker);
                if (embd == nullptr || (decision.pointer >= 0 && embd_q == nullptr)) {
                    send_error(slot, "failed to get embeddings, the question and its options must fit in one batch", ERROR_TYPE_SERVER);
                    return;
                }
                if (decision.pointer < 0) {
                    res->scores.push_back(embd[decision.column]);
                    continue;
                }
                float dot = 0.0f;
                for (int32_t i = 0; i < n_pointer; i++) {
                    dot += embd_q[i] * embd[n_pointer + i];
                }
                res->scores.push_back(dot / sqrtf((float) n_pointer));
            }
        }

        SLT_DBG(slot, "%s", "sending decision result\n");

        queue_results.send(std::move(res));
    }

    void send_rerank(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_rerank>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = llama_get_embeddings_seq(ctx_tgt, batch.tokens[i].seq_id);
            if (embd == NULL) {
                embd = llama_get_embeddings_ith(ctx_tgt, i);
            }

            if (embd == NULL) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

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
                task.tokens = process_mtmd_prompt(mctx, prompt, task.cli_files, init_opt);
            } else {
                task.tokens = std::move(tokenize_input_prompts(vocab, mctx, prompt, true, true, init_opt)[0]);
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
        for (int id : slot_sched.get_free_slots(get_slot_infos(), n_slots_needed, exclude_id_slot)) {
            free_slots.push_back(get_slot_by_id(id));
        }
        return free_slots;
    }

    // launch multiple slots for parent + child tasks
    bool launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task) {
        GGML_ASSERT(!parent_slot.is_processing());
        GGML_ASSERT(parent_task.is_parent());
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());

        int id_parent = parent_task.id;

        SRV_TRC("launching slots for parent task id_task = %d with %zu child tasks\n", id_parent, parent_task.child_tasks.size());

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
            // keep the state that the child task is about to overwrite
            if (prompt_cache && slot->prompt_save(*prompt_cache)) {
                prompt_cache->update();
            }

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

    // n_tokens_cur: the number of tokens added to the batch for the current slot
    void create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max) {
        const int id_task = slot.task->id;

        // the checkpoints of the current task, of the last min-step tokens and the oldest one are kept
        // before the last min-step tokens, only the newest checkpoint of every min-step span is kept
        {
            const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;

            int64_t next = n_tokens_new;
            for (auto it = slot.prompt.checkpoints.end(); it != slot.prompt.checkpoints.begin(); ) {
                --it;
                const auto & cur = **it;

                const bool keep =
                    cur.id_task == id_task ||
                    it == slot.prompt.checkpoints.begin() ||
                    cur.n_tokens + params_base.checkpoint_min_step >= n_tokens_new ||
                    cur.n_tokens + params_base.checkpoint_min_step <= next;

                if (!keep) {
                    SLT_TRC(slot, "erasing context checkpoint too close to a later one (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                            cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

                    it = slot.prompt.checkpoints.erase(it);
                    continue;
                }

                next = cur.n_tokens;
            }
        }

        while (slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints) {
            // make room for the new checkpoint, if needed
            const auto & cur = *slot.prompt.checkpoints.front();

            SLT_WRN(slot, "erasing old context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                    cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

            slot.prompt.checkpoints.erase(slot.prompt.checkpoints.begin());
        }

        // replace an existing checkpoint at the same n_tokens instead of appending a duplicate
        {
            const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;
            for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end(); ) {
                if ((*it)->n_tokens == n_tokens_new) {
                    SLT_TRC(slot, "superseding context checkpoint at n_tokens = %" PRId64 "\n", (*it)->n_tokens);
                    it = slot.prompt.checkpoints.erase(it);
                } else {
                    ++it;
                }
            }
        }

        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        auto & cur = *ckpt;

        cur.id_task = id_task;

        // [TAG_CHECKPOINTS_FIX_POS_MIN]
        // TODO: here we incorrectly deterimne that the saved checkpoint data covers the [pos_min, pos_max] range
        //       this is not true for SWA models: https://github.com/ggml-org/llama.cpp/pull/24411#issuecomment-4677983225
        cur.update_pos(slot.prompt.n_tokens() - n_tokens_cur, pos_min, pos_max);

        cur.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        cur.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        // stash the draft's speculative state with the checkpoint
        common_speculative_get_state(spec.get(), slot.id, cur.data_spec);

        slot.prompt.checkpoints.push_back(std::move(ckpt));

        SLT_TRC(slot,
                "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                (int) slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints, cur.pos_min,
                cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);
    }

    // checkpoints are appended to the slot save file, after the llama state payload
    // they cannot be recreated from the final state alone (a recurrent state cannot be rewound)
    static constexpr uint32_t SLOT_CKPT_MAGIC   = 0x504b4353; // "SCKP"
    static constexpr uint32_t SLOT_CKPT_VERSION = 1;

    static bool ckpt_read(std::ifstream & ifs, void * dst, size_t size, size_t & n_read) {
        if (!ifs.read((char *) dst, size)) {
            return false;
        }
        n_read += size;
        return true;
    }

    template <typename Buf>
    static bool ckpt_read_buf(std::ifstream & ifs, Buf & buf, size_t n_avail, size_t & n_read) {
        uint64_t n = 0;
        // check the size against the bytes left in the file before allocating, the size field may be corrupted
        if (!ckpt_read(ifs, &n, sizeof(n), n_read) || n > n_avail - n_read) {
            return false;
        }
        buf.resize(n);
        return n == 0 || ckpt_read(ifs, buf.data(), n, n_read);
    }

    static void ckpt_write(std::ofstream & ofs, const void * src, size_t size, size_t & n_written) {
        ofs.write((const char *) src, size);
        n_written += size;
    }

    template <typename Buf>
    static void ckpt_write_buf(std::ofstream & ofs, const Buf & buf, size_t & n_written) {
        const uint64_t n = buf.size();
        ckpt_write(ofs, &n, sizeof(n), n_written);
        if (n > 0) {
            ckpt_write(ofs, buf.data(), n, n_written);
        }
    }

    // returns false if the appendix could not be written completely
    bool save_slot_checkpoints(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        if (slot.prompt.checkpoints.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_CKPT_MAGIC;
        const uint32_t version = SLOT_CKPT_VERSION;
        const uint32_t count   = (uint32_t) slot.prompt.checkpoints.size();
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write(ofs, &count,   sizeof(count),   n_written);
        for (const auto & ckpt : slot.prompt.checkpoints) {
            const auto & cur = *ckpt;
            ckpt_write(ofs, &cur.n_tokens, sizeof(cur.n_tokens), n_written);
            ckpt_write(ofs, &cur.pos_min,  sizeof(cur.pos_min),  n_written);
            ckpt_write(ofs, &cur.pos_max,  sizeof(cur.pos_max),  n_written);
            ckpt_write_buf(ofs, cur.data_tgt,  n_written);
            ckpt_write_buf(ofs, cur.data_dft,  n_written);
            ckpt_write_buf(ofs, cur.data_spec, n_written);
        }
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s' - the appendix is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended %u context checkpoint(s) (%.3f MiB) to '%s'\n",
                count, (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable appendix
    size_t load_slot_checkpoints(const std::string & filepath, size_t offset, server_slot & slot) const {
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset; // bytes after the llama state payload
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        uint32_t count   = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_CKPT_MAGIC) {
            return 0;
        }
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_CKPT_VERSION ||
            !ckpt_read(ifs, &count,   sizeof(count),   n_read)) {
            SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        std::list<std::shared_ptr<common_prompt_checkpoint>> checkpoints;
        for (uint32_t i = 0; i < count; ++i) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            auto & cur = *ckpt;
            cur.id_task = -1; // not created by a task - marks a checkpoint restored from a slot file
            if (!ckpt_read(ifs, &cur.n_tokens, sizeof(cur.n_tokens), n_read) ||
                !ckpt_read(ifs, &cur.pos_min,  sizeof(cur.pos_min),  n_read) ||
                !ckpt_read(ifs, &cur.pos_max,  sizeof(cur.pos_max),  n_read) ||
                !ckpt_read_buf(ifs, cur.data_tgt,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_dft,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_spec, n_avail, n_read)) {
                SLT_WRN(slot, "truncated context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            // a saved checkpoint always holds a target state - an empty blob would roll back without restoring anything
            if (cur.data_tgt.empty()) {
                SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            checkpoints.push_back(std::move(ckpt));
            if (checkpoints.size() > (size_t) params_base.n_ctx_checkpoints) {
                checkpoints.pop_front();
            }
        }
        // the slot file does not check the draft context - test-load one draft checkpoint, drop the draft data if it does not fit
        if (ctx_dft != nullptr && !checkpoints.empty() && !checkpoints.back()->data_dft.empty()) {
            const bool ok = checkpoints.back()->load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
            if (!ok) {
                SLT_WRN(slot, "draft context checkpoint data in '%s' does not match the draft context - dropped\n", filepath.c_str());
                for (auto & cur : checkpoints) {
                    cur->clear_dft();
                }
            }
        }
        slot.prompt.checkpoints.assign(checkpoints.begin(), checkpoints.end());
        SLT_INF(slot, "restored %zu context checkpoint(s) from '%s'\n", slot.prompt.checkpoints.size(), filepath.c_str());
        return n_read;
    }

    // the live draft state follows the checkpoints: the full draft context and the speculative state
    // the llama state payload holds the target context only
    static constexpr uint32_t SLOT_DRAFT_MAGIC   = 0x54464453; // "SDFT"
    static constexpr uint32_t SLOT_DRAFT_VERSION = 1;

    // returns false if the draft state could not be written completely
    bool save_slot_draft(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (ctx_dft != nullptr) {
            data_dft.resize(llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE));
            llama_state_seq_get_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        }
        common_speculative_get_state(spec.get(), slot.id, data_spec);
        if (data_dft.empty() && data_spec.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_DRAFT_MAGIC;
        const uint32_t version = SLOT_DRAFT_VERSION;
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write_buf(ofs, data_dft,  n_written);
        ckpt_write_buf(ofs, data_spec, n_written);
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s' - the draft state is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended the draft state (%.3f MiB) to '%s'\n", (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable draft state
    // the draft starts empty unless the file holds a draft state that fits the draft context
    size_t load_slot_draft(const std::string & filepath, size_t offset, server_slot & slot) const {
        if (ctx_dft != nullptr) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
        }
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset;
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_DRAFT_MAGIC) {
            return 0;
        }
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_DRAFT_VERSION ||
            !ckpt_read_buf(ifs, data_dft,  n_avail, n_read) ||
            !ckpt_read_buf(ifs, data_spec, n_avail, n_read)) {
            SLT_WRN(slot, "invalid draft state in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        if (!data_dft.empty()) {
            if (ctx_dft == nullptr ||
                llama_state_seq_set_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) != data_dft.size()) {
                if (ctx_dft != nullptr) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
                }
                SLT_WRN(slot, "draft state in '%s' does not match the draft context - dropped\n", filepath.c_str());
                return n_read;
            }
        }
        if (!data_spec.empty()) {
            common_speculative_set_state(spec.get(), slot.id, data_spec);
        }
        SLT_INF(slot, "restored the draft state (%.3f MiB) from '%s'\n", (float) n_read / 1024 / 1024, filepath.c_str());
        return n_read;
    }

    // returns false to decline the task, it is offered again after the decode is done
    bool process_single_task(server_task && task, bool is_yielding) {
        // while yielding, an encode / decode is running and only reading the server state is safe
        if (is_yielding && task.type != SERVER_TASK_TYPE_METRICS && task.type != SERVER_TASK_TYPE_SLOT_GET) {
            SRV_DBG("decoding, decline task, id_task = %d\n", task.id);
            return false;
        }

        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
            case SERVER_TASK_TYPE_REALTIME:
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
            case SERVER_TASK_TYPE_TTS:
            case SERVER_TASK_TYPE_DECISION:
                {
                    // reject new inference work while training mode is active
                    if (training_mode.load()) {
                        send_error(task, "Server is in training mode, inference requests are temporarily unavailable", ERROR_TYPE_UNAVAILABLE);
                        break;
                    }

                    if (task.need_sampling() && !decision.can_generate()) {
                        send_error(task, "This model is a decision model without text generation, use /v1/systemone", ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }


                    // special case: if input is provided via CLI, tokenize it first
                    // otherwise, no need to tokenize as it's already done inside the HTTP thread
                    if (task.cli) {
                        if (!tokenize_cli_input(task)) {
                            break;
                        }
                    }

                    const int id_task = task.id;

                    const auto plan = slot_sched.select(get_slot_infos(), task, get_task_lora(task), prompt_cache.get());

                    server_slot * slot = plan.id_slot == -1 ? nullptr : get_slot_by_id(plan.id_slot);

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

                    std::vector<server_slot *> child_slots;
                    if (task.is_parent()) {
                        // try getting free slots for all child tasks
                        size_t n_child_tasks = task.child_tasks.size();
                        child_slots = get_free_slots(n_child_tasks, slot->id);
                        if (child_slots.size() < n_child_tasks) {
                            SRV_DBG("not enough free slots for child tasks, n_free = %zu, n_children = %zu, defer task, id_task = %d\n", child_slots.size(), n_child_tasks, id_task);
                            queue_tasks.defer(std::move(task));
                            break;
                        }
                    }

                    // the task is not deferred past this point
                    if (plan.update_cache && prompt_cache && task.params.cls_context_id.empty()) {
                        update_prompt_cache(*slot, task);
                    }

                    const auto donor = find_donor(*slot, task);

                    if (task.is_parent()) {
                        if (!launch_slots_with_parent_task(*slot, child_slots, std::move(task))) {
                            SRV_ERR("failed to launch slot with parent task, id_task = %d\n", id_task);
                            break; // drop the task
                        }
                    } else if (!launch_slot_with_task(*slot, std::move(task))) {
                        SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                        break; // drop the task
                    }

                    if (donor.id_slot != -1) {
                        const server_slot & slot_donor = *get_slot_by_id(donor.id_slot);

                        SLT_INF(*slot, "waiting for slot %d to process the first %d tokens of the prompt\n", donor.id_slot, donor.n_tokens);
                        SLT_DBG(*slot, "%s", "__TEST_TAG_WAIT_DONOR_SLOT__\n");

                        slot->id_slot_donor  = donor.id_slot;
                        slot->id_task_donor  = slot_donor.task->id;
                        slot->n_tokens_donor = donor.n_tokens;

                        slot->state = SLOT_STATE_WAIT_OTHER;
                    }

                    cache_idle_slots();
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
            case SERVER_TASK_TYPE_CONTROL:
                {
                    auto res = std::make_unique<server_task_result_control>();
                    res->id = task.id;

                    server_slot * slot = get_slot_by_cmpl_id(task.params.control_cmpl_id);
                    if (slot == nullptr) {
                        SRV_WRN("control %d on unknown completion id=%s, no live slot\n",
                                (int) task.params.control_action, task.params.control_cmpl_id.c_str());
                        res->success = false;
                        res->message = "no active completion for this id";
                        queue_results.send(std::move(res));
                        break;
                    }

                    if (task.params.control_action == SERVER_CONTROL_ACTION_REASONING_END) {
                        // the budget sampler only exists when reasoning control was armed
                        if (!slot->task->params.sampling.reasoning_control) {
                            res->success = false;
                            res->message = "reasoning control not enabled for this completion";
                            queue_results.send(std::move(res));
                            break;
                        }
                        // act on the live slot mid generation, never defer
                        common_sampler_reasoning_budget_force(slot->smpl.get());
                        res->success = true;
                    } else if (slot->rt) {
                        // a cancel acts now, everything else runs after what is already queued
                        if (task.params.control_action == SERVER_CONTROL_ACTION_RESPONSE_CANCEL) {
                            slot->rt->cancel();
                        } else {
                            slot->rt->push({
                                task.params.control_action,
                                std::move(task.params.control_text),
                                std::move(task.params.control_audio),
                                task.params.control_response,
                            });
                        }
                        slot->audio_wait = false;
                        res->success = true;
                    } else if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END) {
                        if (!slot->audio_stream) {
                            res->success = false;
                            res->message = "not a realtime transcription slot";
                        } else {
                            auto * stream = slot->audio_stream.get();
                            if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND) {
                                mtmd_audio_stream_push(stream, task.params.control_audio.data(), task.params.control_audio.size());
                            } else {
                                const int32_t ret = mtmd_audio_stream_flush(stream, task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END);
                                // a non-final commit completes its item once the rows of its audio are decoded
                                if (ret == 0 && task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT) {
                                    slot->audio_commit_rows.push_back(mtmd_audio_stream_get_n_rows_flushed(stream));
                                }
                            }
                            slot->audio_wait = false;
                            res->success = true;
                        }
                    } else {
                        res->success = false;
                        res->message = "unknown control action";
                    }

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_NEXT_RESPONSE:
                {
                    // do nothing
                } break;
            case SERVER_TASK_TYPE_METRICS:
                {
                    int n_processing_slots = 0;

                    for (server_slot & slot : slots) {
                        if (slot.is_processing()) {
                            n_processing_slots++;
                        }
                    }
                    SRV_DBG("n_processing_slots = %d\n", n_processing_slots);

                    auto res = std::make_unique<server_task_result_metrics>();
                    res->id                  = task.id;
                    res->n_processing_slots  = n_processing_slots;
                    res->n_tasks_deferred    = queue_tasks.queue_tasks_deferred_size();
                    res->metrics             = metrics;

                    if (prompt_cache && prompt_cache->disk) {
                        res->cache_disk = prompt_cache->disk->get_stats();
                    }

                    if (task.metrics_reset_bucket) {
                        metrics.reset_bucket();
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_GET:
                {
                    json slots_data = json::array();

                    int n_idle_slots = 0;

                    for (server_slot & slot : slots) {
                        if (!slot.is_processing()) {
                            n_idle_slots++;
                        }

                        slots_data.push_back(slot.to_json(slots_debug == 0));
                    }
                    SRV_DBG("n_idle_slots = %d\n", n_idle_slots);

                    auto res = std::make_unique<server_task_result_slots>();
                    res->id           = task.id;
                    res->slots_data   = std::move(slots_data);
                    res->n_idle_slots = n_idle_slots;

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_CLS_PREFILL:
            case SERVER_TASK_TYPE_CLS_UPDATE_DIFF:
            case SERVER_TASK_TYPE_CLS_EVICT:
            case SERVER_TASK_TYPE_CLS_COMPOSE:
                {
                    auto make_cls_json = [](const llama_cls_context_info & info,
                                            const llama_cls_context_manager & mgr) -> json {
                        json files = json::array();
                        for (const auto & f : info.files) {
                            files.push_back(json {
                                {"path",         f.path},
                                {"content_hash", f.content_hash},
                                {"pool_start",   f.pool_start},
                                {"pool_count",   f.pool_count},
                                {"token_start",  f.token_start},
                                {"token_count",  f.token_count},
                                {"token_est",    f.token_est},
                                {"tombstoned",   f.tombstoned},
                            });
                        }
                        const auto hst = mgr.store_stats();
                        const auto lst = mgr.lookahead_stats();
                        json j = json {
                            {"object",            "cls_context"},
                            {"context_id",        info.context_id},
                            {"parent_context_id", info.parent_context_id.empty() ? json(nullptr) : json(info.parent_context_id)},
                            {"segment_id",        info.segment_id},
                            {"parent_segment_id", info.parent_segment_id},
                            {"mode",              info.mode},
                            {"kpool_size",        info.kpool_size},
                            {"native_kpool",       info.native_kpool},
                            {"prefilled_on_gpu",   info.prefilled_on_gpu},
                            {"gpu_materialized",   info.gpu_materialized},
                            {"materialized_tokens",info.materialized_tokens},
                            {"total_pools",        info.total_pools},
                            {"live_pools",        info.live_pools},
                            {"tombstoned_pools",  info.tombstoned_pools},
                            {"total_tokens",      info.total_tokens},
                            {"total_tokens_est",  info.total_tokens_est},
                            {"compacted_noise",   info.compacted_noise},
                            {"deltanet_primed",   info.deltanet_primed},
                            {"active_vram_bytes", info.active_vram_bytes},
                            {"hot_state_bytes",   info.hot_state_bytes},
                            {"gpu_prefill_ms",    info.gpu_prefill_ms},
                            {"tombstone_list",    info.tombstone_list},
                            {"kvzip_applied",     info.kvzip_applied},
                            {"kvzip_kept_pools",  info.kvzip_kept_pools},
                            {"kvzip_pruned_pools",info.kvzip_pruned_pools},
                            {"kvzip_ratio",       info.kvzip_ratio},
                            {"kvzip_recon_cosine",info.kvzip_recon_cosine},
                            {"files",             files},
                            {"hkv_l4", {
                                {"l4_online",           hst.l4_online},
                                {"o_direct_active",     hst.o_direct_active},
                                {"io_uring_active",     hst.io_uring_active},
                                {"io_uring_batches",    hst.io_uring_batches},
                                {"io_uring_ops",        hst.io_uring_ops},
                                {"l2_active_vram_bytes",hst.l2_active_vram_bytes},
                                {"l4_disk_bytes",       hst.l4_disk_bytes},
                                {"dc_box_count",        hst.dc_box_count},
                                {"dc_boxes_pruned",     hst.dc_boxes_pruned},
                                {"l4_pread_calls",      hst.l4_pread_calls},
                            }},
                            {"lookahead", {
                                {"loaded",              lst.loaded},
                                {"n_layers",            lst.n_layers},
                                {"lead_layers",         lst.lead_layers},
                                {"predictions",         lst.predictions},
                                {"prefetches_enqueued", lst.prefetches_enqueued},
                                {"pages_prefetched",    lst.pages_prefetched},
                            }},
                        };
                        if (info.is_composed) {
                            j["chunks_stitched"]              = info.compose_telemetry.chunks_stitched;
                            j["recompute_ratio"]              = info.compose_telemetry.recompute_ratio;
                            j["recompute_tokens"]             = info.compose_telemetry.recompute_tokens;
                            j["actual_recomputed_tokens"]     = info.compose_telemetry.actual_recomputed_tokens;
                            j["actual_recompute_ratio"]       = info.compose_telemetry.actual_recompute_ratio;
                            j["deltanet_prefix_reuse_tokens"] = info.compose_telemetry.deltanet_prefix_reuse_tokens;
                            j["deltanet_tail_tokens"]         = info.compose_telemetry.deltanet_tail_tokens;
                            j["deltanet_only_refresh_tokens"] = info.compose_telemetry.deltanet_only_refresh_tokens;
                            j["primer_tokens_stripped"]       = info.compose_telemetry.primer_tokens_stripped;
                            j["deltanet_chunkwise_refresh"]   = info.compose_telemetry.deltanet_chunkwise_refresh;
                            j["epic_sinks_suppressed"]        = info.compose_telemetry.epic_sinks_suppressed;
                            j["estimated_ttft_speedup"]       = info.compose_telemetry.estimated_ttft_speedup;
                        }
                        return j;
                    };

                    auto & mgr = llama_cls_context_manager::global(llama_fast_cache::global().kv_cache_dir());

                    if (task.type == SERVER_TASK_TYPE_CLS_EVICT) {
                        const std::string & cid = task.cls_action.context_id;
                        bool any_busy = false;
                        for (auto & s : slots) {
                            if (s.is_processing() && s.cls_context_id == cid) {
                                any_busy = true;
                                break;
                            }
                        }
                        if (any_busy) {
                            queue_tasks.defer(std::move(task));
                            break;
                        }
                        for (auto & s : slots) {
                            if (!s.is_processing() && s.cls_context_id == cid) {
                                s.prompt_clear();
                                llama_memory_clear_pool_tombstones(llama_get_memory(ctx_tgt), s.id);
                            }
                        }
                        std::string err;
                        if (!mgr.evict_vram(cid, err)) {
                            send_error(task, err, ERROR_TYPE_NOT_FOUND);
                            break;
                        }
                        llama_cls_context_info info;
                        mgr.get_context(cid, info);
                        auto res = std::make_unique<server_task_result_slot_kv_op>();
                        res->id      = task.id;
                        res->payload = make_cls_json(info, mgr);
                        queue_results.send(std::move(res));
                        break;
                    }

                    server_slot * slot = nullptr;
                    for (auto & s : slots) {
                        if (!s.is_processing()) {
                            slot = &s;
                            if (task.type == SERVER_TASK_TYPE_CLS_UPDATE_DIFF && s.cls_context_id == task.cls_action.parent_context_id) {
                                break;
                            }
                        }
                    }
                    if (slot == nullptr) {
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    auto decode_tokens_on_slot = [&](server_slot & s, const std::vector<int32_t> & toks, int32_t pos_start, std::string & err) -> bool {
                        if (toks.empty()) {
                            return true;
                        }
                        if (pos_start + (int32_t) toks.size() >= s.n_ctx) {
                            err = string_format("CLS context (%d tokens) exceeds slot n_ctx (%d)",
                                                pos_start + (int32_t) toks.size(), s.n_ctx);
                            return false;
                        }
                        const int32_t chunk_max = std::max<int32_t>(1, (int32_t) llama_n_ubatch(ctx_tgt));
                        llama_batch b = llama_batch_init(chunk_max, 0, 1);
                        size_t off = 0;
                        bool ok = true;
                        while (off < toks.size()) {
                            const size_t n_cur = std::min<size_t>((size_t) chunk_max, toks.size() - off);
                            b.n_tokens = 0;
                            for (size_t i = 0; i < n_cur; ++i) {
                                const int32_t bi = b.n_tokens++;
                                b.token[bi]     = toks[off + i];
                                b.pos[bi]       = pos_start + (llama_pos) (off + i);
                                b.n_seq_id[bi]  = 1;
                                b.seq_id[bi][0] = s.id;
                                b.logits[bi]    = (off + i + 1 == toks.size()) ? 1 : 0;
                            }
                            if (llama_decode(ctx_tgt, b) != 0) {
                                err = "llama_decode failed during CLS-v2 GPU prefill/diff";
                                ok = false;
                                break;
                            }
                            off += n_cur;
                        }
                        llama_batch_free(b);
                        return ok;
                    };

                    llama_token pad_tok = llama_vocab_nl(vocab);
                    {
                        const auto sp_toks = common_tokenize(vocab, "\n", false, false);
                        if (!sp_toks.empty()) {
                            pad_tok = sp_toks[0];
                        } else {
                            const auto ws_toks = common_tokenize(vocab, " ", false, false);
                            if (!ws_toks.empty()) {
                                pad_tok = ws_toks[0];
                            }
                        }
                    }

                    auto fnv_hex = [](const std::string & s) -> std::string {
                        uint64_t h = 14695981039346656037ULL;
                        for (unsigned char c : s) {
                            h ^= c;
                            h *= 1099511628211ULL;
                        }
                        char buf[17];
                        std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long) h);
                        return std::string(buf);
                    };

                    const uint32_t model_kpool = llama_model_indexer_kpool(model_tgt);
                    const bool     native_kpool = (model_kpool > 0);
                    const uint32_t eff_kpool    = native_kpool ? model_kpool : 64u;

                    auto make_aligned_span = [&](const std::string & path,
                                                 const std::string & formatted_text,
                                                 const std::string & raw_body,
                                                 bool add_special,
                                                 uint32_t & cur_pool,
                                                 llama_cls_file_span & sp) {
                        auto toks = common_tokenize(vocab, formatted_text, add_special, false);
                        if (toks.empty()) {
                            toks.push_back(pad_tok);
                        }
                        const uint32_t orig_n = (uint32_t) toks.size();
                        const uint32_t n_pools = std::max<uint32_t>(1, (orig_n + eff_kpool - 1u) / eff_kpool);
                        const uint32_t padded_n = n_pools * eff_kpool;
                        toks.resize(padded_n, pad_tok);

                        sp.path         = path;
                        sp.content_hash = fnv_hex(raw_body);
                        sp.pool_start   = cur_pool;
                        sp.pool_count   = n_pools;
                        sp.token_start  = cur_pool * eff_kpool;
                        sp.token_count  = padded_n;
                        sp.token_est    = orig_n;
                        sp.tombstoned   = false;
                        sp.tokens.assign(toks.begin(), toks.end());
                        cur_pool += n_pools;
                    };

                    const int64_t t0_us = ggml_time_us();

                    if (task.type == SERVER_TASK_TYPE_CLS_COMPOSE) {
                        const auto & cids = task.cls_action.file_context_ids;
                        if (cids.empty() || cids.size() > 256u) {
                            send_error(task, "'file_context_ids' must contain 1..256 context IDs", ERROR_TYPE_INVALID_REQUEST);
                            break;
                        }
                        const bool is_hybrid = task.cls_action.is_hybrid_deltanet || llama_model_is_hybrid(model_tgt);
                        std::vector<llama_cacheblend_chunk_input> cb_inputs;
                        std::vector<llama_cls_file_span> composed_spans;
                        cb_inputs.reserve(cids.size());
                        uint32_t cur_pool = 0;

                        bool all_found = true;
                        bool seen_primer_span = false;
                        uint32_t stripped_primer_tokens = 0;
                        for (size_t cidx = 0; cidx < cids.size(); ++cidx) {
                            const auto & cid = cids[cidx];
                            llama_cls_context_info cinfo;
                            std::vector<int32_t> ctoks;
                            if (!mgr.get_context(cid, cinfo)) {
                                send_error(task, "context not found for compose: " + cid, ERROR_TYPE_NOT_FOUND);
                                all_found = false;
                                break;
                            }
                            mgr.get_context_tokens(cid, ctoks);

                            // Deduplicate __deltanet_primer_64__ spans explicitly so chunks 1..N-1 strip
                            // ONLY exact primer span tokens and never eat into real file headers/content.
                            uint32_t strip_toks = 0;
                            std::string chunk_label;
                            uint32_t first_live_start = 0;
                            bool found_first_live = false;
                            for (const auto & sp : cinfo.files) {
                                if (sp.tombstoned) continue;
                                if (llama_cacheblend_is_primer_span(sp.path)) {
                                    if (cidx == 0 && !seen_primer_span) {
                                        seen_primer_span = true;
                                        if (!found_first_live) {
                                            first_live_start = sp.token_start;
                                            found_first_live = true;
                                        }
                                        if (chunk_label.empty()) chunk_label = sp.path;
                                    } else {
                                        const uint32_t sp_tok = !sp.tokens.empty()
                                                ? static_cast<uint32_t>(sp.tokens.size())
                                                : (sp.token_count > 0 ? sp.token_count : sp.token_est);
                                        strip_toks += sp_tok;
                                        continue;
                                    }
                                } else {
                                    if (!found_first_live) {
                                        first_live_start = sp.token_start;
                                        found_first_live = true;
                                    }
                                    if (chunk_label.empty()) chunk_label = sp.path;
                                }
                                llama_cls_file_span nsp = sp;
                                nsp.pool_start  = cur_pool;
                                nsp.token_start = cur_pool * eff_kpool;
                                cur_pool += std::max<uint32_t>(1u, nsp.pool_count);
                                composed_spans.push_back(std::move(nsp));
                            }

                            llama_cacheblend_chunk_input ci;
                            ci.context_id    = cid;
                            ci.label         = chunk_label.empty() ? cid : chunk_label;
                            ci.segment_id    = cinfo.segment_id;
                            ci.old_start_pos = first_live_start;
                            if (!ctoks.empty()) {
                                const size_t off = std::min<size_t>(strip_toks, ctoks.size() > 1u ? (ctoks.size() - 1u) : 0u);
                                stripped_primer_tokens += static_cast<uint32_t>(off);
                                ci.tokens.assign(ctoks.begin() + static_cast<std::ptrdiff_t>(off), ctoks.end());
                                ci.n_tokens = static_cast<uint32_t>(ci.tokens.size());
                            } else {
                                const uint32_t raw_tok = std::max<uint32_t>(1u, cinfo.total_tokens_est);
                                const uint32_t eff_strip = (strip_toks < raw_tok) ? strip_toks : 0u;
                                stripped_primer_tokens += eff_strip;
                                ci.n_tokens = std::max<uint32_t>(1u, raw_tok - eff_strip);
                            }
                            cb_inputs.push_back(std::move(ci));
                        }
                        if (!all_found) {
                            break;
                        }

                        llama_cacheblend_config cb_cfg;
                        cb_cfg.blend_ratio        = task.cls_action.blend_ratio;
                        cb_cfg.is_hybrid_deltanet = is_hybrid;
                        cb_cfg.kpool_size         = eff_kpool;

                        llama_cacheblend_compose_result cb_res;
                        std::string cb_err;
                        if (!llama_cacheblend_compose(cb_inputs, cb_cfg, cb_res, cb_err)) {
                            send_error(task, cb_err, ERROR_TYPE_INVALID_REQUEST);
                            break;
                        }

                        // Execute GPU decode with genuine chunk-0 prefix reuse from L4 hot_state.bin
                        // and 100% honest actual vs planned telemetry!
                        llama_cls_context_info composed_info;
                        std::string comp_err;
                        bool has_gpu_tokens = !cb_res.composed_tokens.empty() &&
                                std::any_of(cb_res.composed_tokens.begin(), cb_res.composed_tokens.end(), [](int32_t t) { return t != 0; });

                        uint32_t actual_reused_tokens     = 0;
                        uint32_t actual_recomputed_tokens = static_cast<uint32_t>(cb_res.composed_tokens.size());
                        float    actual_recompute_ratio   = 1.0f;
                        double   actual_ttft_speedup      = 1.0;

                        if (has_gpu_tokens && (int32_t) cb_res.composed_tokens.size() < slot->n_ctx) {
                            const uint32_t total_tok = static_cast<uint32_t>(cb_res.composed_tokens.size());
                            bool reused_chunk0 = false;

                            // Attempt genuine chunk-0 prefix reuse if chunk 0 is an exact prefix match
                            // and has a valid saved L4 hot_state.bin (or is already resident on `slot`)!
                            if (!cb_res.plan.chunks.empty() && cb_res.plan.chunks[0].exact_prefix_match) {
                                llama_cls_context_info c0_info;
                                std::vector<int32_t> c0_tokens;
                                if (mgr.get_context(cids[0], c0_info) &&
                                    mgr.get_context_tokens(cids[0], c0_tokens) &&
                                    !c0_tokens.empty() &&
                                    c0_info.tombstoned_pools == 0 &&
                                    c0_tokens.size() <= cb_res.composed_tokens.size() &&
                                    std::equal(c0_tokens.begin(), c0_tokens.end(), cb_res.composed_tokens.begin())) {

                                    uint32_t c0_mat = 0;
                                    const bool c0_full = mgr.is_hot_state_materialized(cids[0], &c0_mat);
                                    const size_t c0_cap = c0_mat > 0
                                            ? std::min<size_t>(c0_tokens.size(), c0_mat)
                                            : (c0_full ? c0_tokens.size() : 0u);
                                    const llama_pos cur_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot->id);
                                    const llama_pos cur_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot->id);
                                    const bool already_hot = (slot->cls_context_id == cids[0] &&
                                            cur_min >= 0 && cur_max >= 0 && cur_min <= cur_max &&
                                            cur_max + 1 == (llama_pos) c0_tokens.size() &&
                                            slot->prompt.tokens.size() == c0_tokens.size() &&
                                            slot->prompt.tokens.get_common_prefix(
                                                server_tokens(llama_tokens(c0_tokens.begin(), c0_tokens.end()), false)) == c0_tokens.size());
                                    if (already_hot) {
                                        reused_chunk0        = true;
                                        actual_reused_tokens = static_cast<uint32_t>(c0_tokens.size());
                                    } else if (c0_cap > 0) {
                                        llama_hkv_l4_hot_state hs0;
                                        std::string lerr;
                                        if (mgr.load_gpu_hot_state(c0_info.segment_id, hs0, lerr) && !hs0.deltanet_ssm.empty()) {
                                            slot->prompt_clear();
                                            llama_memory_clear_pool_tombstones(llama_get_memory(ctx_tgt), slot->id);
                                            const size_t n_set = llama_state_seq_set_data_ext(
                                                    ctx_tgt, hs0.deltanet_ssm.data(), hs0.deltanet_ssm.size(),
                                                    slot->id, LLAMA_STATE_SEQ_FLAGS_NONE);
                                            if (n_set == hs0.deltanet_ssm.size()) {
                                                const llama_pos mmin = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot->id);
                                                const llama_pos mmax = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot->id);
                                                const size_t mem_n = (mmin >= 0 && mmax >= 0 && mmin <= mmax)
                                                        ? static_cast<size_t>(mmax + 1) : 0u;
                                                const size_t got_n = std::min<size_t>(mem_n, c0_cap);
                                                if (got_n > 0) {
                                                    reused_chunk0        = true;
                                                    actual_reused_tokens = static_cast<uint32_t>(got_n);
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            if (!reused_chunk0) {
                                slot->prompt_clear();
                                llama_memory_clear_pool_tombstones(llama_get_memory(ctx_tgt), slot->id);
                            }

                            std::vector<int32_t> suffix_tokens(
                                    cb_res.composed_tokens.begin() + static_cast<std::ptrdiff_t>(actual_reused_tokens),
                                    cb_res.composed_tokens.end());
                            actual_recomputed_tokens = static_cast<uint32_t>(suffix_tokens.size());
                            actual_recompute_ratio   = total_tok > 0
                                    ? static_cast<float>(actual_recomputed_tokens) / static_cast<float>(total_tok)
                                    : 1.0f;
                            actual_ttft_speedup      = (actual_recomputed_tokens == 0)
                                    ? 20.0
                                    : (actual_reused_tokens > 0
                                            ? std::min(20.0, static_cast<double>(total_tok) / static_cast<double>(actual_recomputed_tokens))
                                            : 1.0);

                            std::string derr;
                            if (!suffix_tokens.empty() &&
                                !decode_tokens_on_slot(*slot, suffix_tokens, static_cast<int32_t>(actual_reused_tokens), derr)) {
                                slot->prompt_clear();
                                send_error(task, derr, ERROR_TYPE_SERVER);
                                break;
                            }
                            const size_t st_sz = llama_state_seq_get_size_ext(ctx_tgt, slot->id, LLAMA_STATE_SEQ_FLAGS_NONE);
                            std::vector<uint8_t> gpu_state(st_sz);
                            const size_t n_got = llama_state_seq_get_data_ext(ctx_tgt, gpu_state.data(), st_sz, slot->id, LLAMA_STATE_SEQ_FLAGS_NONE);
                            if (n_got != st_sz) {
                                slot->prompt_clear();
                                send_error(task, "failed to capture GPU sequence state after CacheBlend compose", ERROR_TYPE_SERVER);
                                break;
                            }

                            // Populate honest actual execution metrics in compose_telemetry
                            llama_cls_compose_telemetry ct;
                            ct.chunks_stitched              = cb_res.plan.chunks_stitched;
                            ct.recompute_tokens             = actual_recomputed_tokens;
                            ct.recompute_ratio              = actual_recompute_ratio;
                            ct.actual_recomputed_tokens     = actual_recomputed_tokens;
                            ct.actual_recompute_ratio       = actual_recompute_ratio;
                            ct.deltanet_prefix_reuse_tokens = actual_reused_tokens;
                            ct.deltanet_tail_tokens         = is_hybrid ? actual_recomputed_tokens : 0u;
                            ct.deltanet_only_refresh_tokens = 0u;
                            ct.primer_tokens_stripped       = stripped_primer_tokens + cb_res.plan.primer_tokens_stripped;
                            ct.deltanet_chunkwise_refresh   = is_hybrid && (actual_recomputed_tokens > 0);
                            ct.epic_sinks_suppressed        = cb_res.plan.epic_sinks_suppressed;
                            ct.estimated_ttft_speedup       = actual_ttft_speedup;

                            const double elapsed_ms = (ggml_time_us() - t0_us) / 1000.0;
                            if (!mgr.register_gpu_composed_context(
                                    composed_spans, cb_res.composed_tokens, gpu_state,
                                    eff_kpool, native_kpool, elapsed_ms, ct, composed_info, comp_err)) {
                                slot->prompt_clear();
                                send_error(task, comp_err, ERROR_TYPE_SERVER);
                                break;
                            }
                            slot->prompt.tokens  = server_tokens(llama_tokens(cb_res.composed_tokens.begin(), cb_res.composed_tokens.end()), false);
                            slot->cls_context_id = composed_info.context_id;
                            mgr.trigger_lookahead_prefetch(composed_info.segment_id);
                        } else {
                            if (!mgr.compose_contexts(cids, task.cls_action.blend_ratio, is_hybrid, composed_info, comp_err)) {
                                send_error(task, comp_err, ERROR_TYPE_INVALID_REQUEST);
                                break;
                            }
                            actual_recomputed_tokens = composed_info.compose_telemetry.recompute_tokens;
                            actual_reused_tokens     = composed_info.total_tokens > actual_recomputed_tokens
                                    ? (composed_info.total_tokens - actual_recomputed_tokens) : 0u;
                            actual_recompute_ratio   = composed_info.compose_telemetry.recompute_ratio;
                            actual_ttft_speedup      = composed_info.compose_telemetry.estimated_ttft_speedup;
                        }

                        json payload = make_cls_json(composed_info, mgr);
                        payload["actual_recomputed_tokens"] = actual_recomputed_tokens;
                        payload["actual_reused_tokens"]     = actual_reused_tokens;
                        payload["actual_recompute_ratio"]   = actual_recompute_ratio;
                        payload["actual_ttft_speedup"]      = actual_ttft_speedup;
                        payload["planned_blend_ratio"]      = cb_res.plan.recompute_ratio;
                        payload["planned_ttft_speedup"]     = cb_res.plan.estimated_ttft_speedup;

                        auto res = std::make_unique<server_task_result_slot_kv_op>();
                        res->id      = task.id;
                        res->payload = std::move(payload);
                        queue_results.send(std::move(res));
                        break;
                    }

                    if (task.type == SERVER_TASK_TYPE_CLS_PREFILL) {
                        if (task.cls_action.files.empty()) {
                            send_error(task, "'files' array is required and must be non-empty", ERROR_TYPE_INVALID_REQUEST);
                            break;
                        }
                        uint32_t cur_pool = 0;
                        std::vector<llama_cls_file_span> spans;
                        std::vector<int32_t> all_tokens;

                        if (task.cls_action.prime_deltanet) {
                            llama_cls_file_span primer_sp;
                            const std::string ptxt = llama_deltanet_static_prefix_64();
                            make_aligned_span("__deltanet_primer_64__", ptxt, ptxt, true, cur_pool, primer_sp);
                            all_tokens.insert(all_tokens.end(), primer_sp.tokens.begin(), primer_sp.tokens.end());
                            spans.push_back(std::move(primer_sp));
                        }

                        for (size_t fi = 0; fi < task.cls_action.files.size(); ++fi) {
                            const auto & f = task.cls_action.files[fi];
                            std::string body = f.content;
                            if (task.cls_action.compact_noise) {
                                body = llama_ambient_noise_compact(body).compacted;
                            }
                            const std::string formatted = "\n--- FILE: " + f.path + " ---\n" + body + "\n--- END FILE: " + f.path + " ---\n";
                            llama_cls_file_span sp;
                            const bool add_bos = (!task.cls_action.prime_deltanet && fi == 0);
                            make_aligned_span(f.path, formatted, body, add_bos, cur_pool, sp);
                            all_tokens.insert(all_tokens.end(), sp.tokens.begin(), sp.tokens.end());
                            spans.push_back(std::move(sp));
                        }

                        slot->prompt_clear();
                        llama_memory_clear_pool_tombstones(llama_get_memory(ctx_tgt), slot->id);

                        std::string derr;
                        if (!decode_tokens_on_slot(*slot, all_tokens, 0, derr)) {
                            slot->prompt_clear();
                            send_error(task, derr, ERROR_TYPE_SERVER);
                            break;
                        }

                        const size_t st_sz = llama_state_seq_get_size_ext(ctx_tgt, slot->id, LLAMA_STATE_SEQ_FLAGS_NONE);
                        std::vector<uint8_t> gpu_state(st_sz);
                        const size_t n_got = llama_state_seq_get_data_ext(ctx_tgt, gpu_state.data(), st_sz, slot->id, LLAMA_STATE_SEQ_FLAGS_NONE);
                        if (n_got != st_sz) {
                            slot->prompt_clear();
                            send_error(task, "failed to capture GPU sequence state after CLS prefill", ERROR_TYPE_SERVER);
                            break;
                        }

                        const double elapsed_ms = (ggml_time_us() - t0_us) / 1000.0;
                        llama_cls_context_info info;
                        std::string reg_err;
                        if (!mgr.register_gpu_context(spans, all_tokens, gpu_state, eff_kpool, native_kpool,
                                                      task.cls_action.compact_noise, task.cls_action.prime_deltanet,
                                                      elapsed_ms, info, reg_err)) {
                            slot->prompt_clear();
                            send_error(task, reg_err, ERROR_TYPE_SERVER);
                            break;
                        }

                        slot->prompt.tokens  = server_tokens(llama_tokens(all_tokens.begin(), all_tokens.end()), false);
                        slot->cls_context_id = info.context_id;
                        mgr.trigger_lookahead_prefetch(info.segment_id);

                        SLT_INF(*slot, "CLS-v2 GPU prefill: %s (%s, %u tokens, %u pools, %.1f ms, state=%.2f MiB)\n",
                                info.context_id.c_str(), info.mode.c_str(), info.total_tokens, info.total_pools,
                                info.gpu_prefill_ms, (double) info.hot_state_bytes / (1024.0 * 1024.0));

                        auto res = std::make_unique<server_task_result_slot_kv_op>();
                        res->id      = task.id;
                        res->payload = make_cls_json(info, mgr);
                        queue_results.send(std::move(res));
                        break;
                    }

                    // SERVER_TASK_TYPE_CLS_UPDATE_DIFF
                    {
                        const std::string & parent_id = task.cls_action.parent_context_id;
                        llama_cls_context_info parent_info;
                        std::vector<int32_t> parent_tokens;
                        if (!mgr.get_context(parent_id, parent_info) || !mgr.get_context_tokens(parent_id, parent_tokens)) {
                            send_error(task, "parent context not found: " + parent_id, ERROR_TYPE_NOT_FOUND);
                            break;
                        }

                        std::unordered_set<std::string> touched;
                        for (const auto & d : task.cls_action.deleted_paths) touched.insert(d);
                        for (const auto & u : task.cls_action.files) touched.insert(u.path);

                        // Ensure parent GPU state is loaded into slot (materializing any unmaterialized
                        // composed parent suffix before applying a diff).
                        auto restore_parent_into_slot = [&](bool emit_error) -> bool {
                            const llama_pos cur_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot->id);
                            const llama_pos cur_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot->id);
                            if (slot->cls_context_id == parent_id &&
                                cur_min >= 0 && cur_max >= 0 && cur_min <= cur_max &&
                                cur_max + 1 == (llama_pos) parent_tokens.size() &&
                                slot->prompt.tokens.size() == parent_tokens.size() &&
                                slot->prompt.tokens.get_common_prefix(server_tokens(llama_tokens(parent_tokens.begin(), parent_tokens.end()), false)) == parent_tokens.size()) {
                                return true;
                            }
                            uint32_t logical_mat = 0;
                            const bool logical_full = mgr.is_hot_state_materialized(parent_id, &logical_mat);
                            size_t actual_restored = 0;
                            llama_hkv_l4_hot_state hs;
                            std::string lerr;
                            if (mgr.load_gpu_hot_state(parent_info.segment_id, hs, lerr) && !hs.deltanet_ssm.empty()) {
                                slot->prompt_clear();
                                const size_t n_set = llama_state_seq_set_data_ext(ctx_tgt, hs.deltanet_ssm.data(), hs.deltanet_ssm.size(), slot->id, LLAMA_STATE_SEQ_FLAGS_NONE);
                                if (n_set == hs.deltanet_ssm.size()) {
                                    const llama_pos mmin = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot->id);
                                    const llama_pos mmax = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot->id);
                                    const size_t mem_n = (mmin >= 0 && mmax >= 0 && mmin <= mmax) ? static_cast<size_t>(mmax + 1) : 0u;
                                    const size_t cap = logical_mat > 0
                                            ? std::min<size_t>(parent_tokens.size(), logical_mat)
                                            : (logical_full ? parent_tokens.size() : 0u);
                                    actual_restored = std::min<size_t>(mem_n, cap);
                                    if (actual_restored == 0) {
                                        slot->prompt_clear();
                                    }
                                } else {
                                    slot->prompt_clear();
                                    if (emit_error && logical_full) {
                                        send_error(task, "failed to restore parent GPU state into slot", ERROR_TYPE_SERVER);
                                        return false;
                                    }
                                }
                            } else {
                                if (emit_error && logical_full) {
                                    send_error(task, "failed to load parent L4 hot_state.bin: " + lerr, ERROR_TYPE_SERVER);
                                    return false;
                                }
                                slot->prompt_clear();
                            }

                            if (actual_restored < parent_tokens.size()) {
                                const int64_t t_mat0 = ggml_time_us();
                                llama_memory_clear_pool_tombstones(llama_get_memory(ctx_tgt), slot->id);
                                std::vector<int32_t> suffix(
                                        parent_tokens.begin() + static_cast<std::ptrdiff_t>(actual_restored),
                                        parent_tokens.end());
                                std::string derr;
                                if (!decode_tokens_on_slot(*slot, suffix, static_cast<int32_t>(actual_restored), derr)) {
                                    slot->prompt_clear();
                                    if (emit_error) {
                                        send_error(task, derr, ERROR_TYPE_SERVER);
                                    }
                                    return false;
                                }
                                const size_t st_sz = llama_state_seq_get_size_ext(ctx_tgt, slot->id, LLAMA_STATE_SEQ_FLAGS_NONE);
                                std::vector<uint8_t> mat_state(st_sz);
                                if (st_sz > 0 &&
                                    llama_state_seq_get_data_ext(ctx_tgt, mat_state.data(), st_sz, slot->id, LLAMA_STATE_SEQ_FLAGS_NONE) == st_sz) {
                                    std::string merr;
                                    mgr.cache_materialized_hot_state(
                                            parent_id, mat_state,
                                            static_cast<uint32_t>(parent_tokens.size()),
                                            static_cast<uint32_t>(suffix.size()),
                                            (ggml_time_us() - t_mat0) / 1000.0,
                                            merr);
                                }
                            }
                            slot->prompt.tokens  = server_tokens(llama_tokens(parent_tokens.begin(), parent_tokens.end()), false);
                            slot->cls_context_id = parent_id;
                            return true;
                        };

                        if (native_kpool) {
                            if (!restore_parent_into_slot(/*emit_error=*/true)) {
                                break;
                            }
                            std::vector<llama_cls_file_span> child_spans = parent_info.files;
                            std::unordered_set<uint32_t> tomb_set(parent_info.tombstone_list.begin(), parent_info.tombstone_list.end());
                            for (auto & sp : child_spans) {
                                if (!sp.tombstoned && touched.count(sp.path) > 0) {
                                    sp.tombstoned = true;
                                    for (uint32_t i = 0; i < sp.pool_count; ++i) {
                                        tomb_set.insert(sp.pool_start + i);
                                    }
                                }
                            }
                            std::vector<uint32_t> tombs(tomb_set.begin(), tomb_set.end());
                            std::sort(tombs.begin(), tombs.end());

                            llama_memory_clear_pool_tombstones(llama_get_memory(ctx_tgt), slot->id);
                            if (!tombs.empty()) {
                                llama_memory_tombstone_pools(llama_get_memory(ctx_tgt), slot->id, tombs.data(), tombs.size());
                            }

                            uint32_t cur_pool = parent_info.total_pools;
                            std::vector<int32_t> delta_tokens;
                            for (const auto & f : task.cls_action.files) {
                                std::string body = f.content;
                                if (task.cls_action.compact_noise) {
                                    body = llama_ambient_noise_compact(body).compacted;
                                }
                                const std::string formatted = "\n--- FILE: " + f.path + " (UPDATED) ---\n" + body + "\n--- END FILE: " + f.path + " ---\n";
                                llama_cls_file_span sp;
                                make_aligned_span(f.path, formatted, body, false, cur_pool, sp);
                                delta_tokens.insert(delta_tokens.end(), sp.tokens.begin(), sp.tokens.end());
                                child_spans.push_back(std::move(sp));
                            }

                            std::string derr;
                            if (!decode_tokens_on_slot(*slot, delta_tokens, (int32_t) parent_tokens.size(), derr)) {
                                slot->prompt_clear();
                                send_error(task, derr, ERROR_TYPE_SERVER);
                                break;
                            }

                            std::vector<int32_t> child_tokens = parent_tokens;
                            child_tokens.insert(child_tokens.end(), delta_tokens.begin(), delta_tokens.end());

                            const size_t st_sz = llama_state_seq_get_size_ext(ctx_tgt, slot->id, LLAMA_STATE_SEQ_FLAGS_NONE);
                            std::vector<uint8_t> gpu_state(st_sz);
                            const size_t n_got = llama_state_seq_get_data_ext(ctx_tgt, gpu_state.data(), st_sz, slot->id, LLAMA_STATE_SEQ_FLAGS_NONE);
                            if (n_got != st_sz) {
                                slot->prompt_clear();
                                send_error(task, "failed to capture child GPU state after CLS diff", ERROR_TYPE_SERVER);
                                break;
                            }

                            const double elapsed_ms = (ggml_time_us() - t0_us) / 1000.0;
                            llama_cls_context_info child_info;
                            std::string reg_err;
                            if (!mgr.register_gpu_diff(parent_id, child_spans, tombs, child_tokens, gpu_state,
                                                       eff_kpool, true, task.cls_action.compact_noise,
                                                       elapsed_ms, child_info, reg_err)) {
                                slot->prompt_clear();
                                send_error(task, reg_err, ERROR_TYPE_SERVER);
                                break;
                            }

                            slot->prompt.tokens  = server_tokens(llama_tokens(child_tokens.begin(), child_tokens.end()), false);
                            slot->cls_context_id = child_info.context_id;
                            mgr.trigger_lookahead_prefetch(child_info.segment_id);

                            SLT_INF(*slot, "CLS-v2 native QSA diff: %s -> %s (delta=%zu tok, tombstones=%zu pools, %.1f ms)\n",
                                    parent_id.c_str(), child_info.context_id.c_str(), delta_tokens.size(), tombs.size(), elapsed_ms);

                            auto res = std::make_unique<server_task_result_slot_kv_op>();
                            res->id      = task.id;
                            res->payload = make_cls_json(child_info, mgr);
                            queue_results.send(std::move(res));
                        } else {
                            size_t first_dirty_idx = parent_info.files.size();
                            for (size_t i = 0; i < parent_info.files.size(); ++i) {
                                const auto & sp = parent_info.files[i];
                                if (!sp.tombstoned && touched.count(sp.path) > 0) {
                                    first_dirty_idx = i;
                                    break;
                                }
                            }

                            std::vector<llama_cls_file_span> child_spans;
                            std::vector<int32_t> child_tokens;
                            uint32_t cur_pool = 0;
                            for (size_t i = 0; i < first_dirty_idx; ++i) {
                                child_spans.push_back(parent_info.files[i]);
                                child_tokens.insert(child_tokens.end(), parent_info.files[i].tokens.begin(), parent_info.files[i].tokens.end());
                                cur_pool += parent_info.files[i].pool_count;
                            }
                            const size_t prefix_token_count = child_tokens.size();

                            std::vector<int32_t> suffix_tokens;
                            for (size_t i = first_dirty_idx; i < parent_info.files.size(); ++i) {
                                const auto & old_sp = parent_info.files[i];
                                if (old_sp.tombstoned || touched.count(old_sp.path) > 0) {
                                    continue;
                                }
                                llama_cls_file_span kept = old_sp;
                                kept.pool_start  = cur_pool;
                                kept.token_start = cur_pool * eff_kpool;
                                cur_pool += kept.pool_count;
                                suffix_tokens.insert(suffix_tokens.end(), kept.tokens.begin(), kept.tokens.end());
                                child_tokens.insert(child_tokens.end(), kept.tokens.begin(), kept.tokens.end());
                                child_spans.push_back(std::move(kept));
                            }
                            for (const auto & f : task.cls_action.files) {
                                std::string body = f.content;
                                if (task.cls_action.compact_noise) {
                                    body = llama_ambient_noise_compact(body).compacted;
                                }
                                const std::string formatted = "\n--- FILE: " + f.path + " (UPDATED) ---\n" + body + "\n--- END FILE: " + f.path + " ---\n";
                                llama_cls_file_span sp;
                                make_aligned_span(f.path, formatted, body, child_tokens.empty(), cur_pool, sp);
                                suffix_tokens.insert(suffix_tokens.end(), sp.tokens.begin(), sp.tokens.end());
                                child_tokens.insert(child_tokens.end(), sp.tokens.begin(), sp.tokens.end());
                                child_spans.push_back(std::move(sp));
                            }

                            bool used_prefix_rollback = false;
                            if (prefix_token_count > 0 && restore_parent_into_slot(/*emit_error=*/false)) {
                                if (llama_memory_seq_rm(llama_get_memory(ctx_tgt), slot->id, (llama_pos) prefix_token_count, -1)) {
                                    used_prefix_rollback = true;
                                }
                            }

                            std::string derr;
                            bool dec_ok = false;
                            if (used_prefix_rollback) {
                                dec_ok = decode_tokens_on_slot(*slot, suffix_tokens, (int32_t) prefix_token_count, derr);
                            } else {
                                slot->prompt_clear();
                                dec_ok = decode_tokens_on_slot(*slot, child_tokens, 0, derr);
                            }
                            if (!dec_ok) {
                                slot->prompt_clear();
                                send_error(task, derr, ERROR_TYPE_SERVER);
                                break;
                            }

                            const size_t st_sz = llama_state_seq_get_size_ext(ctx_tgt, slot->id, LLAMA_STATE_SEQ_FLAGS_NONE);
                            std::vector<uint8_t> gpu_state(st_sz);
                            const size_t n_got = llama_state_seq_get_data_ext(ctx_tgt, gpu_state.data(), st_sz, slot->id, LLAMA_STATE_SEQ_FLAGS_NONE);
                            if (n_got != st_sz) {
                                slot->prompt_clear();
                                send_error(task, "failed to capture universal child GPU state after CLS diff", ERROR_TYPE_SERVER);
                                break;
                            }

                            const double elapsed_ms = (ggml_time_us() - t0_us) / 1000.0;
                            llama_cls_context_info child_info;
                            std::string reg_err;
                            if (!mgr.register_gpu_diff(parent_id, child_spans, {}, child_tokens, gpu_state,
                                                       eff_kpool, false, task.cls_action.compact_noise,
                                                       elapsed_ms, child_info, reg_err)) {
                                slot->prompt_clear();
                                send_error(task, reg_err, ERROR_TYPE_SERVER);
                                break;
                            }

                            slot->prompt.tokens  = server_tokens(llama_tokens(child_tokens.begin(), child_tokens.end()), false);
                            slot->cls_context_id = child_info.context_id;
                            mgr.trigger_lookahead_prefetch(child_info.segment_id);

                            SLT_INF(*slot, "CLS-v2 universal fallback diff: %s -> %s (rollback=%s, prefix=%zu, suffix=%zu, %.1f ms)\n",
                                    parent_id.c_str(), child_info.context_id.c_str(),
                                    used_prefix_rollback ? "yes" : "full", prefix_token_count, suffix_tokens.size(), elapsed_ms);

                            auto res = std::make_unique<server_task_result_slot_kv_op>();
                            res->id      = task.id;
                            res->payload = make_cls_json(child_info, mgr);
                            queue_results.send(std::move(res));
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_SLOT_SAVE:
                {
                    if (const std::string why = tp_refusal(params_base, "slot_save"); !why.empty()) {
                        send_error(task, why, ERROR_TYPE_NOT_SUPPORTED);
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

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    std::vector<char> packed;
                    try {
                        packed = slot->prompt.tokens.serialize();
                    } catch (const std::exception & err) {
                        send_error(task, err.what(), ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    GGML_ASSERT(packed.size() % sizeof(llama_token) == 0);
                    const size_t nwrite = llama_state_seq_save_file(
                        ctx_tgt, filepath.c_str(), slot->id,
                        reinterpret_cast<const llama_token *>(packed.data()), packed.size() / sizeof(llama_token));
                    if (nwrite == 0) {
                        send_error(task, "Unable to save slot", ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_ckpt = 0;
                    if (!save_slot_checkpoints(filepath, *slot, nwrite_ckpt)) {
                        send_error(task, "Unable to save slot: incomplete context checkpoints", ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_dft = 0;
                    if (!save_slot_draft(filepath, *slot, nwrite_dft)) {
                        send_error(task, "Unable to save slot: incomplete draft state", ERROR_TYPE_SERVER);
                        break;
                    }

                    const int64_t t_end = ggml_time_us();
                    const double t_save_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = true;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nwrite + nwrite_ckpt + nwrite_dft;
                    res->t_ms     = t_save_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_RESTORE:
                {
                    if (const std::string why = tp_refusal(params_base, "slot_restore"); !why.empty()) {
                        send_error(task, why, ERROR_TYPE_NOT_SUPPORTED);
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

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    size_t nread = 0;
                    try {
                        size_t n_packed = 0;
                        llama_tokens packed;
                        nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, nullptr, 0, &n_packed);
                        if (nread != 0) {
                            packed.resize(std::max<size_t>(1, n_packed));
                            nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, packed.data(), packed.size(), &n_packed);
                        }
                        if (nread == 0) {
                            throw std::runtime_error("No available space in KV cache or invalid slot save file");
                        }
                        packed.resize(n_packed);

                        server_tokens restored = server_tokens::deserialize(packed, mctx != nullptr);

                        if (restored.size() > (size_t) slot->n_ctx) {
                            throw std::runtime_error("Restored prompt does not fit in the slot context");
                        }

                        if (!restored.validate(ctx_tgt)) {
                            throw std::runtime_error("Invalid tokens in slot save file");
                        }

                        slot->prompt.clear();
                        slot->prompt.tokens = std::move(restored);
                    } catch (const std::exception & err) {
                        slot->prompt_clear();
                        send_error(task, std::string("Unable to restore slot: ") + err.what(), ERROR_TYPE_INVALID_REQUEST);

                        break;
                    }

                    // nread is the end offset of the llama state payload within the file
                    const size_t nread_ckpt = load_slot_checkpoints(filepath, nread, *slot);
                    const size_t nread_dft  = load_slot_draft(filepath, nread + nread_ckpt, *slot);


                    const int64_t t_end = ggml_time_us();
                    const double t_restore_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = false;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nread + nread_ckpt + nread_dft;
                    res->t_ms     = t_restore_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_ERASE:
                {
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

                    slot->prompt_clear();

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
                        SRV_TRC("set lora adapter idx=%zu scale=%f\n", i, new_loras[i].scale);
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
                    auto * lora_ptr = llama_adapter_lora_init(model_tgt, task.load_lora_path.c_str());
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
                    if (!ctx_tgt || !model_tgt || !vocab) {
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
                    llama_memory_t mem = llama_get_memory(ctx_tgt);
                    common_set_adapter_lora(ctx_tgt, params_base.lora_adapters);
                    llama_set_embeddings(ctx_tgt, false);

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
                    const int32_t n_batch_max = std::max<int32_t>(1, (int32_t) llama_n_batch(ctx_tgt));
                    for (int32_t pos = best_lcp; pos < n_past; ) {
                        const int32_t chunk = std::min<int32_t>(n_batch_max, n_past - pos);
                        llama_batch pbatch = llama_batch_init(chunk, 0, 1);
                        for (int32_t j = 0; j < chunk; ++j) {
                            const llama_token tok = (llama_token) task.spec_verify.prefix_tokens[(size_t) (pos + j)];
                            common_batch_add(pbatch, tok, (llama_pos) (pos + j), { best_slot->id }, false);
                            best_slot->prompt.tokens.push_back(tok);
                        }
                        const int ret = llama_decode(ctx_tgt, pbatch);
                        llama_batch_free(pbatch);
                        if (ret != 0) {
                            prefill_ok = false;
                            break;
                        }
                        pos += chunk;
                    }

                    if (!prefill_ok) {
                        best_slot->prompt_clear();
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
                            ctx_tgt, tree, n_past, avail_seqs, n_vocab, logits, &eval_state);

                    // Always discard tree nodes >= n_past so `best_slot` retains clean prefix `[0 .. n_past - 1]`
                    server_spec_discard_tree_on_context(ctx_tgt, n_past, best_slot->id, eval_state);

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

        return true;
    }

    void iterate(std::vector<server_slot> & slots, std::function<void(server_slot &)> callback) {
        for (int pass = 0; pass < 2; ++pass) {
            for (auto & slot : slots) {
                const bool is_child = slot.is_processing() && slot.task->is_child();
                if (is_child != (pass == 1)) {
                    continue;
                }
                try {
                    callback(slot);
                } catch (const std::exception & e) {
                    SLT_ERR(slot, "got exception: %s\n", e.what());
                    send_error(slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                    slot.release();
                }
            }
        }
    }

    void iterate(std::vector<server_slot *> & slots, std::function<void(server_slot &)> callback) {
        for (auto & slot : slots) {
            try {
                callback(*slot);
            } catch (const std::exception & e) {
                SLT_ERR(*slot, "got exception: %s\n", e.what());
                send_error(*slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                slot->release();
            }
        }
    }

    void abort_all_slots(const std::string & reason) {
        for (auto & slot : slots) {
            if (slot.is_processing()) {
                send_error(slot, reason, ERROR_TYPE_SERVER);
                slot.release();

                // the failed batch may not have reached the memory, so the cached prompt cannot be trusted
                slot.prompt_clear();
            }
        }
    }

    // @ngxson : for debugging only
    int64_t t_pre_decode  = 0;
    int64_t t_decode      = 0;
    int64_t t_post_decode = 0;
    int64_t t_sampl       = 0;
    int64_t n_pre_decode  = 0;
    int64_t n_decode      = 0;
    int64_t n_post_decode = 0;
    int64_t n_sampl       = 0;
// #define DEBUG_TIMINGS
#ifdef DEBUG_TIMINGS
    struct scoped_timer {
        int64_t & t;
        int64_t & n;
        int64_t t_start;
        scoped_timer(int64_t & t_, int64_t & n_) : t(t_), n(n_) {
            t_start = ggml_time_us();
        }
        ~scoped_timer() {
            t += ggml_time_us() - t_start;
            n++;
        }
    };
#else
    struct scoped_timer {
        scoped_timer(int64_t &, int64_t &) {}
        ~scoped_timer() {}
    };
#endif

    // fill slot.inp_embd with the next rows of the audio stream
    // returns false if the slot has nothing to decode now
    bool slot_audio_step(server_slot & slot) {
        if (!slot.inp_embd.empty()) {
            return true; // rows from a previous step, not decoded yet
        }

        const int32_t n = mtmd_audio_stream_step(slot.audio_stream.get(), slot.sampled);

        // complete the commits whose rows have their text sampled, before the new rows: their text goes to the next item
        const int64_t n_rows = mtmd_audio_stream_get_n_rows(slot.audio_stream.get());
        while (!slot.audio_commit_rows.empty() && slot.audio_commit_rows.front() <= n_rows) {
            slot.audio_commit_rows.pop_front();
            auto res = std::make_unique<server_task_result_cmpl_partial>();
            res->id                   = slot.task->id;
            res->index                = slot.task->index;
            res->n_decoded            = slot.stats.n_gen;
            res->n_prompt_tokens      = slot.task->n_tokens();
            res->res_type             = slot.task->params.res_type;
            res->oaicompat_model      = slot.task->params.oaicompat_model;
            res->oaicompat_cmpl_id    = slot.task->params.oaicompat_cmpl_id;
            res->audio_commit_drained = true;
            queue_results.send(std::move(res));
        }

        if (n > 0) {
            // new sequence (e.g. live ASR restart): drop the old one, the text goes on in a new line
            if (mtmd_audio_stream_is_seq_start(slot.audio_stream.get())) {
                slot.prompt_clear();
                if (slot.n_sent_text > 0) {
                    completion_token_output sep;
                    sep.tok          = LLAMA_TOKEN_NULL;
                    sep.text_to_send = "\n";
                    slot.generated.append(common_chat_input(sep.text_to_send));
                    slot.n_sent_text += sep.text_to_send.size();
                    send_partial_response(slot, sep, false);
                }
            }
            const float * rows = mtmd_audio_stream_get_output_embd(slot.audio_stream.get());
            slot.inp_embd.assign(rows, rows + (size_t) n * batch.n_embd);
            slot.audio_wait = false;
            return true;
        }
        if (n == 0) {
            slot.audio_wait = true;
            return false;
        }
        if (n == -2) {
            send_error(slot, "audio stream error", ERROR_TYPE_SERVER);
            slot.release();
            return false;
        }

        // end of stream
        slot.stop           = STOP_TYPE_EOS;
        slot.has_next_token = false;
        slot.print_timings();
        send_final_response(slot);
        slot.release();
        return false;
    }

    bool slot_make_checkpoint(server_slot & slot, llama_pos pos_min, llama_pos pos_max) {
        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        ckpt->update_pos(slot.prompt.n_tokens(), pos_min, pos_max);
        ckpt->update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        if (ckpt->data_tgt.empty()) {
            SLT_ERR(slot, "failed to create context checkpoint (pos_min = %d, pos_max = %d)\n", pos_min, pos_max);
            return false;
        }
        while (slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints) {
            const auto & cur = *slot.prompt.checkpoints.front();
            SLT_WRN(slot, "erasing old context checkpoint (pos_min = %d, pos_max = %d, size = %.3f MiB)\n",
                    cur.pos_min, cur.pos_max, (float) cur.size() / 1024 / 1024);
            slot.prompt.checkpoints.erase(slot.prompt.checkpoints.begin());
        }
        slot.prompt.checkpoints.push_back(ckpt);
        SLT_WRN(slot, "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, size = %.3f MiB)\n",
                (int) slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints, ckpt->pos_min, ckpt->pos_max, (float) ckpt->size() / 1024 / 1024);
        return true;
    }

    int32_t dsv4_resolve_prefix(server_slot & slot, int32_t n_past) {
        auto * mem = llama_get_memory(ctx_tgt);
        const int32_t n_mem = (int32_t) llama_memory_seq_pos_max(mem, slot.id) + 1;
        const int32_t lo    = (int32_t) llama_memory_seq_min_truncate_pos(mem, slot.id);
        auto drop_beyond = [&](int32_t n) {
            for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                if ((*it)->pos_max + 1 > n) {
                    SLT_WRN(slot, "erased context checkpoint (pos_max = %d) beyond the reusable prefix %d\n", (*it)->pos_max, n);
                    it = slot.prompt.checkpoints.erase(it);
                } else {
                    ++it;
                }
            }
        };
        n_past = std::min(n_past, n_mem);
        if (n_past >= lo) {
            drop_beyond(n_past);
            SLT_INF(slot, "deepseek4 prefix reuse: live state, n_past = %d (memory holds %d, lowest exact truncation %d)\n", n_past, n_mem, lo);
            return n_past;
        }
        for (auto it = slot.prompt.checkpoints.rbegin(); it != slot.prompt.checkpoints.rend(); ++it) {
            const auto & ck = **it;
            if (ck.pos_max + 1 > n_past) {
                continue;
            }
            if (ck.data_tgt.empty() || !ck.load_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
                SLT_ERR(slot, "failed to restore the context checkpoint (pos_max = %d, size = %.3f MiB): full re-processing\n", ck.pos_max, (float) ck.size() / 1024 / 1024);
                break;
            }
            const int32_t n_ck = ck.pos_max + 1;
            SLT_WRN(slot, "deepseek4 prefix reuse: restored context checkpoint (pos_max = %d, size = %.3f MiB) for a divergence at %d\n",
                    ck.pos_max, (float) ck.size() / 1024 / 1024, n_past);
            drop_beyond(n_ck);
            return n_ck;
        }
        SLT_WRN(slot, "deepseek4 prefix reuse: divergence at %d is below the live rollback bound %d and no checkpoint covers it: full re-processing\n", n_past, lo);
        slot.prompt.checkpoints.clear();
        return 0;
    }

    bool dsv4_logits_finite(int32_t idx) const {
        const float * lg = llama_get_logits_ith(ctx_tgt, idx);
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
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

#ifdef DEBUG_TIMINGS
        static int64_t t_prev = 0;
        int64_t t_start = ggml_time_us();
        if (t_start - t_prev > 5 * 1000 * 1000) { // every 5 seconds
            t_prev = t_start;
            SRV_INF("n_pre_decode      = %" PRId64 "\n", n_pre_decode);
            SRV_INF("avg t_pre_decode  = %f ms\n", (double) t_pre_decode / n_pre_decode / 1000.0);
            SRV_INF("avg t_decode      = %f ms\n", (double) t_decode / n_decode / 1000.0);
            SRV_INF("avg t_post_decode = %f ms\n", (double) t_post_decode / n_post_decode / 1000.0);
            SRV_INF("avg t_sampl       = %f ms\n", (double) t_sampl / n_sampl / 1000.0);
        }
#endif


        // check if all slots are idle
        // a realtime slot waiting for audio has no work, the next audio control task wakes the loop
        {
            bool all_idle = true;

            for (auto & slot : slots) {
                if (slot.is_processing() && !slot.audio_wait) {
                    all_idle = false;
                    break;
                }
            }

            if (all_idle) {
                SRV_TRC("%s", "all slots are idle\n");

                metrics_flush_idle();

                return; // skip further processing

            } else {
                SRV_DBG("%s", "posting NEXT_RESPONSE\n");

                server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
                task.id = queue_tasks.get_new_id();
                queue_tasks.post(std::move(task));
            }
        }

        try {
            scoped_timer t(t_pre_decode, n_pre_decode);
            pre_decode();
        } catch (const std::exception & e) {
            SRV_ERR("pre_decode() failed: %s\n", e.what());
            abort_all_slots("pre_decode() failed: " + std::string(e.what()));

            // the batch is half-built and not rendered, skip now to avoid UB
            return;
        }

        // note: TTS slots bypass the shared batch entirely
        try {
            process_tts_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_tts_slots() failed: %s\n", e.what());
            abort_all_slots("process_tts_slots() failed: " + std::string(e.what()));
        }

        // so do the realtime conversations
        try {
            process_realtime_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_realtime_slots() failed: %s\n", e.what());
            abort_all_slots("process_realtime_slots() failed: " + std::string(e.what()));
        }

        GGML_ASSERT(batch.slot_batched || batch.size() == 0);

        if (batch.slot_batched) {
            auto & slot_batched      = batch.slot_batched;
            auto & alora_scale       = batch.alora_scale;
            auto & alora_disabled_id = batch.alora_disabled_id;

            // TODO @ngxson : alora handling is too messy, need to refactor it to be more clear and maintainable
            // apply lora, only need to do it once per batch
            common_set_adapter_lora(ctx_tgt, slot_batched->lora);

            // if the lora is temporarily disabled for an alora, re-enable it
            // for next time
            if (alora_scale > 0.0f) {
                SRV_DBG("re-enabling alora with scale %f\n", alora_scale);
                slot_batched->lora[alora_disabled_id].scale = alora_scale;
            }

            llama_set_embeddings(ctx_tgt, slot_batched->need_embd());
        }

        int32_t off_next = 0;
        int32_t n_batch = llama_n_batch(ctx_tgt);
        for (int32_t off = 0; off < batch.size(); off = off_next) {
            const int32_t n_tokens = std::min(n_batch, batch.size() - off);
            try {
                scoped_timer t(t_decode, n_decode);
                // TODO @ngxson : maybe handle n_batch == 1 here instead of inside decode()

                batch.render(off, n_tokens);
                bool ok = decode(n_batch, off);
#ifdef DEBUG_TIMINGS
                llama_synchronize(ctx_tgt);
#endif

                if (ok) {
                    // move the head of the batch forward with the number of tokens we just processed
                    off_next = off + n_tokens;

                    // on successful decode, restore the original batch size
                    n_batch = llama_n_batch(ctx_tgt);
                } else {
                    // try again with the updated n_batch
                    continue;
                }
            } catch (const std::exception & e) {
                SRV_ERR("decode() failed: %s\n", e.what());
                abort_all_slots("decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }

            try {
                scoped_timer t(t_post_decode, n_post_decode);
                post_decode(n_tokens, off);
            } catch (const std::exception & e) {
                SRV_ERR("post_decode() failed: %s\n", e.what());
                abort_all_slots("post_decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }
        }
    }

    // realtime conversations (SERVER_TASK_TYPE_REALTIME) drive their own decode loop, see server_realtime_slot
    void process_realtime_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || !slot.rt) {
                return;
            }
            if (!slot.rt->update()) {
                send_error(slot, slot.rt->error, slot.rt->error_type);
                slot.release();
                return;
            }
            slot.audio_wait = slot.rt->is_idle();
        });
    }

    void process_tts_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || slot.task->type != SERVER_TASK_TYPE_TTS) {
                return;
            }

            llama_set_embeddings(ctx_tgt, true);

            if (slot.state == SLOT_STATE_PROCESSING_PROMPT) {
                const int32_t ret = slot.tts.ctx.step_prompt(llama_n_batch(ctx_tgt));
                if (ret < 0) {
                    send_error(slot, "TTS prompt processing failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (ret == 0) {
                    // done prompt, do sample and save h_state_prompt
                    slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                    common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
                    const float * h_embd = llama_get_embeddings_ith(ctx_tgt, -1);
                    slot.tts.h_state_prompt.assign(h_embd, h_embd + llama_model_n_embd(model_tgt));
                    slot.tts.h_state = slot.tts.h_state_prompt.data();
                    slot.state = SLOT_STATE_GENERATING;
                }
                return;
            }

            const int32_t n_predict = slot.tts.ctx.max_frames(slot.n_predict_max);
            if (slot.tts.stop || slot.tts.n_decoded >= n_predict) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                // generation truly ends here: force out any sub-window remainder still buffered
                if (slot.tts.ctx.flush() != 0 || slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "failed to finalize TTS output", ERROR_TYPE_SERVER);
                } else {
                    send_tts_result(slot, sample_rate, data, data_len, true);
                }
                slot.release();
                return;
            }

            const float * h_state_next = nullptr;
            bool          stop         = false;
            if (slot.tts.ctx.step_gen(slot.tts.sampled, slot.tts.h_state, &h_state_next, &stop) != 0) {
                send_error(slot, "TTS generation failed", ERROR_TYPE_SERVER);
                slot.release();
                return;
            }
            if (h_state_next == nullptr) {
                // end-of-speech without a new frame (e.g. pocket-tts eos head)
                slot.tts.stop = true;
                return;
            }
            slot.tts.h_state = h_state_next;
            slot.tts.n_decoded++;
            slot.tts.stop = stop;

            if (!stop) {
                slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
            }

            if (slot.task->params.stream) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                if (slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "TTS streaming output failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (data_len > 0) {
                    send_tts_result(slot, sample_rate, data, data_len, false);
                }
            }
        });
    }

    void pre_decode() {
        start_waiting_slots();
        // the recomputed tokens of a paused request are decoded by now, it goes on where it was
        iterate(slots, [&](server_slot & slot) {
            if (slot.state == SLOT_STATE_PREEMPTED && slot.prompt.n_tokens() == (int32_t) slot.preempt_tokens.size()) {
                SLT_INF(slot, "recomputed %d tokens, resuming the request\n", slot.prompt.n_tokens());
                slot.state = slot.preempt_state;
                slot.preempt_tokens.clear();
                slot.prompt.checkpoints = std::move(slot.preempt_checkpoints);

                if (slot.state == SLOT_STATE_GENERATING && slot.can_speculate() && spec) {
                    common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
                }

                // to prevent starvation, requests that waited while a request was paused can start again
                queue_tasks.pop_deferred_tasks(slot.id);
            }
        });

        // apply context-shift if needed
        // TODO: simplify and improve
        iterate(slots, [&](server_slot & slot) {
            if (slot.task && (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME)) {
                // TTS and realtime conversation slots drive their own decode loop, never enter the shared batch
                return;
            }
            if (slot.state == SLOT_STATE_GENERATING && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
                if (!params_base.ctx_shift) {
                    // this check is redundant (for good)
                    // we should never get here, because generation should already stopped in process_token()
                    send_error(slot, "context shift is disabled", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                if (mctx) {
                    // we should never reach this because params_base.ctx_shift is automatically disabled if mmproj is loaded
                    // we don't support ctx_shift because an image chunk may contains multiple tokens
                    GGML_ABORT("not supported by multimodal");
                }

                if (slot.task->is_parent() || slot.task->is_child()) {
                    send_error(slot, "context shift cannot be used for shared prompt", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                // Shift context
                int n_keep = slot.task->params.n_keep < 0 ? slot.task->n_tokens() : slot.task->params.n_keep;

                if (add_bos_token) {
                    n_keep += 1;
                }

                n_keep = std::min(slot.n_ctx - 4, n_keep);

                const int n_left    = slot.prompt.n_tokens() - n_keep;
                int       n_discard = slot.task->params.n_discard ? slot.task->params.n_discard : (n_left / 2);

                // ref: https://github.com/ggml-org/llama.cpp/pull/24786
                n_discard = std::clamp(n_discard, 0, std::max(0, n_left - 1));

                SLT_WRN(slot, "slot context shift, n_keep = %d, n_left = %d, n_discard = %d\n", n_keep, n_left, n_discard);

                slot.mem.seq_rm (slot.id, n_keep            , n_keep + n_discard);
                slot.mem.seq_add(slot.id, n_keep + n_discard, slot.prompt.tokens.pos_next(), -n_discard);

                // add generated tokens to cache
                // ref: https://github.com/ggml-org/llama.cpp/pull/16818#discussion_r2473269481
                {
                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                    llama_tokens new_tokens = slot.prompt.tokens.get_tokens(); // copy
                    for (size_t i = n_keep + n_discard; i < new_tokens.size(); i++) {
                        new_tokens[i - n_discard] = new_tokens[i];
                    }

                    new_tokens.resize(slot.prompt.tokens.size() - n_discard);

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
        });

        // start populating the batch for this iteration
        batch.clear();

        // track if given slot can be batched with slots already in the batch
        auto & slot_batched = batch.slot_batched;

        std::vector<server_slot *> generating;
        std::vector<server_slot *> drafting;
        std::vector<server_slot *> pred_drafted;

        const int32_t ctx_out_max     = params_base.n_outputs_max > 0 ? params_base.n_outputs_max : (int32_t) llama_n_batch(ctx_tgt);
        const int32_t ctx_out_per_seq = params_base.n_outputs_max_per_seq > 0 ? params_base.n_outputs_max_per_seq : ctx_out_max;
        const int32_t ctx_ubatch      = (int32_t) llama_n_ubatch(ctx_tgt);

        constexpr int32_t kFastApplyMaxDraft = 127; // 127 + 1 anchor = 128 exact power-of-2 verify batch
        auto fastapply_bucket_floor = [](int32_t k) -> int32_t {
            if (k >= 127) { return 127; }
            if (k >= 63)  { return 63;  }
            if (k >= 31)  { return 31;  }
            if (k >= 15)  { return 15;  }
            return k;
        };

        auto try_fastapply_prediction_draft = [&](server_slot & slot, int32_t max_budget_rem, bool allow_non_pred_fallback) -> bool {
            if (!slot.spec_draft.empty()) {
                return false;
            }
            slot.suffix_draft_active        = false;
            slot.spec_draft_from_prediction = false;
            if (!slot.can_prediction_speculate() || !slot.suffix_tree || !slot.ff_batch_tokens.empty()) {
                return false;
            }

            const int32_t batch_rem_cap = std::max<int32_t>(0, batch.n_tokens_alloc - batch.size() - 1);
            const int32_t k_cap = std::min<int32_t>({
                    kFastApplyMaxDraft,
                    batch_rem_cap,
                    task_params::clamp_prediction_draft_len(
                            slot.get_n_draft_max(),
                            ctx_ubatch, ctx_out_max, ctx_out_per_seq, max_budget_rem)
            });
            if (k_cap <= 0) {
                return false;
            }

            slot.spec_prompt = slot.prompt.tokens.get_text_tokens();
            llama_suffix_tree_sync_source(
                    slot.suffix_tree.get(),
                    LLAMA_SUFFIX_SRC_PROMPT,
                    slot.spec_prompt.data(),
                    slot.spec_prompt.size());

            const size_t tail_n  = std::min<size_t>(slot.spec_prompt.size(), 64u);
            const size_t start_i = slot.spec_prompt.size() - tail_n;
            int32_t ctx_buf[65];
            for (size_t j = 0; j < tail_n; ++j) {
                ctx_buf[j] = slot.spec_prompt[start_i + j];
            }
            ctx_buf[tail_n] = slot.sampled;

            llama_suffix_match smatch{};
            if (!llama_suffix_tree_lookup(slot.suffix_tree.get(), ctx_buf, tail_n + 1u, k_cap, &smatch)) {
                return false;
            }
            if (smatch.n_draft <= 0) {
                return false;
            }

            const bool from_pred = (smatch.source == LLAMA_SUFFIX_SRC_PREDICTION);
            if (!from_pred) {
                if (!allow_non_pred_fallback || smatch.match_len < 2 || smatch.confidence < 0.65f) {
                    return false;
                }
            } else if (smatch.confidence < 0.50f) {
                return false;
            }

            // Locked FastApply prediction drafts use the 4-bucket ladder {15, 31, 63, 127}
            // (n_verify in {16, 32, 64, 128}) for hot CUDA graph reuse, while preserving exact
            // end-of-prediction remainders (< 15); non-prediction fallbacks stay capped at 31.
            int32_t k_emit = std::min<int32_t>(smatch.n_draft, from_pred ? k_cap : std::min<int32_t>(k_cap, 31));
            if (from_pred && k_emit >= 15) {
                k_emit = fastapply_bucket_floor(k_emit);
            }
            if (k_emit <= 0) {
                return false;
            }
            smatch.n_draft = k_emit;

            slot.spec_ckpt.update_pos(
                    slot.prompt.n_tokens(),
                    llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id),
                    llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id));
            slot.spec_draft.assign(smatch.draft_tokens, smatch.draft_tokens + k_emit);
            slot.spec_draft_q.clear();
            slot.spec_tree.clear();
            slot.suffix_last_match          = smatch;
            slot.suffix_draft_active        = true;
            slot.spec_draft_from_prediction = from_pred;
            pred_drafted.push_back(&slot);
            return true;
        };

        batch_zaya_sf_nv = 0;
        batch_tidar_slot = nullptr;
        t_zaya_step_start = ggml_time_us();

        // Cross-precision speculative escalation step (--spec-escalate):
        // Each active slot runs one batched draft-tree + lossless verify + KV commit/rollback round
        // (either local dual-context `ctx_dft` + `ctx`, or remote HTTP verifier + local `ctx` as drafter).
        bool ran_spec_escalate = false;
        for (auto & slot : slots) {
            if (slot.state != SLOT_STATE_GENERATING || !slot.spec_escalate_active || !slot.spec_escalate) {
                continue;
            }

            ran_spec_escalate = true;

            common_set_adapter_lora(ctx_tgt, slot.prompt.lora);
            llama_set_embeddings(ctx_tgt, false);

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
            if ((slot.n_predict_max >= 0) && (slot.n_predict_max - (int32_t) slot.stats.n_gen) > 0) {
                max_tokens_step = std::min<int32_t>(max_tokens_step, (slot.n_predict_max - (int32_t) slot.stats.n_gen));
            }
            if (max_tokens_step <= 0) {
                slot.stop = (slot.n_predict_max >= 0 && (int32_t) slot.stats.n_gen >= slot.n_predict_max)
                        ? STOP_TYPE_LIMIT_TOKEN
                        : STOP_TYPE_LIMIT_CONTEXT;
                slot.has_next_token = false;
                slot.print_timings();
                send_final_response(slot);
                
                slot.release();
                continue;
            }

            const int32_t eos_tok = slot.task->params.sampling.ignore_eos
                    ? -1
                    : (int32_t) llama_vocab_eos(vocab);

            const int32_t n_past_before = slot.prompt.n_tokens();
            const llama_token anchor_tok = slot.sampled;

            llama_spec_step_result sres = slot.spec_escalate->step(anchor_tok, max_tokens_step, eos_tok);
            

            if (!sres.ok || sres.verify.accepted_tokens.empty()) {
                const std::string err_msg = slot.spec_escalate->last_error().empty()
                        ? "speculative escalation step failed"
                        : ("speculative escalation failed: " + slot.spec_escalate->last_error());
                SLT_ERR(slot, "%s\n", err_msg.c_str());
                send_error(slot, err_msg, ERROR_TYPE_SERVER);
                slot.prompt_clear();
                slot.release();
                continue;
            }

            const int32_t evaluated = (sres.draft_depth_used > 0)
                    ? std::min<int32_t>(sres.draft_depth_used, sres.verify.n_draft_accepted + 1)
                    : 0;
            slot.stats.n_draft_tokens    += evaluated;
            slot.stats.n_draft_accepted += sres.verify.n_draft_accepted;

            // Commit `[anchor_tok, accepted_tokens[0 .. M-2]]` into slot.prompt.tokens to match KV cache
            slot.prompt.tokens.push_back(anchor_tok);
            for (size_t j = 0; j + 1 < sres.verify.accepted_tokens.size(); ++j) {
                slot.prompt.tokens.push_back((llama_token) sres.verify.accepted_tokens[j]);
            }
            slot.sampled = (llama_token) sres.verify.accepted_tokens.back();

            if (slot.stats.t_prompt_last == 0) {
                slot.stats.update_prompt_last();
            }
            slot.stats.update_gen_last();

            for (size_t j = 0; j < sres.verify.accepted_tokens.size(); ++j) {
                const llama_token tok = (llama_token) sres.verify.accepted_tokens[j];
                common_sampler_accept(slot.smpl.get(), tok, true);
                slot.stats.n_gen += 1;

                const bool accept_special = params_base.special ||
                    slot.task->params.sampling.preserved_tokens.find(tok) != slot.task->params.sampling.preserved_tokens.end();

                completion_token_output result;
                result.tok          = tok;
                result.text_to_send = common_token_to_piece(ctx_tgt, result.tok, accept_special);
                result.prob         = 1.0f;

                if (!process_token(result, slot)) {
                    const int32_t keep_len = n_past_before + 1 + (int32_t) j;
                    if (slot.prompt.n_tokens() > keep_len) {
                        slot.prompt.tokens.keep_first((size_t) keep_len);
                        slot.spec_escalate->truncate_after_stop(keep_len);
                    }
                    slot.print_timings();
                    send_final_response(slot);
                    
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


        // determine which slots are generating and drafting
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || slot.spec_escalate_active || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                return;
            }

            if (slot.audio_stream && !slot_audio_step(slot)) {
                return; // waiting for audio, or the stream ended

            }

            // check if we can batch this slot with the previous one
            if (!slot_batched) {
                slot_batched = &slot;
            } else if (!slot_batched->can_batch_with(slot)) {
                return;
            }

            generating.push_back(&slot);


            if (spec) {
                common_speculative_get_draft_params(spec.get(), slot.id).drafting = false;

                const bool use_ckpt_tgt = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                                          ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO;
                const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

                const int n_draft_max = slot.ff_batch_tokens.empty() ? slot.get_n_draft_max() : 0;
                if (dsv4_spec_off) {
                    slot.zaya_sf_pending_draft.clear();
                }
                int n_draft_eff = dsv4_spec_off ? 0 : task_params::clamp_prediction_draft_len(
                        n_draft_max, ctx_ubatch, ctx_out_max, ctx_out_per_seq);
                if (slot.task && slot.task->params.has_prediction) {
                    n_draft_eff = std::min<int32_t>(n_draft_eff, kFastApplyMaxDraft);
                }
                if (n_draft_eff > 0 && common_speculative_is_zaya_sf(spec.get())) {
                    int n_busy = 0;
                    for (const auto & other : slots) {
                        n_busy += other.is_processing() ? 1 : 0;
                    }
                    if (n_busy > 1) {
                        n_draft_eff = 0;
                        slot.zaya_sf_pending_draft.clear();
                    }
                }
                slot.zaya_sf_bs1_step = false;
                const bool zaya_sf_avail = (n_draft_eff > 0 && common_speculative_is_zaya_sf(spec.get()) && !server_bench_rows::get() && batch.size() == 0);
                static const bool zaya_sf_adaptive = []() {
                    const char * e = getenv("LLAMA_ZAYA_SF_ADAPTIVE");
                    return !e || e[0] != '0';
                }();
                if (zaya_sf_avail && zaya_sf_adaptive && (slot.zaya_bs1_steps < 4 || slot.zaya_sf_bypass)) {
                    slot.zaya_sf_bs1_step = true;
                    slot.zaya_sf_pending_draft.clear();
                    n_draft_eff = 0;
                }
                if (zaya_sf_avail && n_draft_eff > 0) {
                    const int32_t k_sf = common_speculative_zaya_sf_draft_len(spec.get(), n_draft_eff);
                    const int32_t n_pending = std::min<int32_t>((int32_t) slot.zaya_sf_pending_draft.size(), n_draft_eff);
                    const int32_t c_want = common_speculative_zaya_sf_canvas_len(spec.get(), k_sf);
                    const int32_t ctx_rem = slot.n_ctx - slot.prompt.n_tokens() - (1 + n_pending) - 1;
                    const int32_t c_sf = std::min<int32_t>(c_want, ctx_rem);
                    if (k_sf > 0 && c_sf >= k_sf) {
                        llama_tokens draft = std::move(slot.zaya_sf_pending_draft);
                        slot.zaya_sf_pending_draft.clear();
                        if ((int32_t) draft.size() > n_draft_eff) {
                            draft.resize((size_t) n_draft_eff);
                        }
                        slot.spec_i_batch.clear();
                        slot.spec_draft.clear();
                        if (draft.empty()) {
                            slot.i_batch = batch.size();
                            batch.add(slot.id, slot.sampled, slot.prompt.tokens.pos_next(), true, false);
                            slot.prompt.tokens.push_back(slot.sampled);
                        } else {
                            slot.i_batch = -1;
                            slot.spec_i_batch.push_back(batch.size());
                            batch.add(slot.id, slot.sampled, slot.prompt.tokens.pos_next(), true, false);
                            slot.prompt.tokens.push_back(slot.sampled);
                            slot.stats.n_draft_tokens += draft.size();
                            slot.spec_draft = std::move(draft);
                            for (size_t di = 0; di < slot.spec_draft.size(); ++di) {
                                slot.spec_i_batch.push_back(batch.size());
                                batch.add(slot.id, slot.spec_draft[di], slot.prompt.tokens.pos_next(), true, false);
                                slot.prompt.tokens.push_back(slot.spec_draft[di]);
                            }
                        }
                        const llama_token mask_tok = common_speculative_zaya_sf_mask_token(spec.get());
                        const llama_pos pos_base = slot.prompt.tokens.pos_next();
                        for (int32_t c = 0; c < c_sf; ++c) {
                            batch.add(slot.id, mask_tok, pos_base + c, false, false);
                        }
                        slot.zaya_sf_n_verify  = 1 + (int32_t) slot.spec_draft.size();
                        slot.zaya_sf_n_canvas  = c_sf;
                        slot.zaya_sf_draft_len = k_sf;
                        batch_zaya_sf_nv       = slot.zaya_sf_n_verify;
                        // Already populated batch directly; prevent handle_last_sampled_token() from re-adding.
                        generating.pop_back();
                        return;
                    }
                }

                // TiDAR single-forward checkpointed hybrid AR-verify + bidirectional block-diffusion
                const bool tidar_avail = (n_draft_eff > 0 &&
                                          common_speculative_is_tidar(spec.get()) &&
                                          batch.size() == 0 &&
                                          slots.size() == 1 &&
                                          ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_FULL);
                if (tidar_avail) {
                    const int32_t d_cap = common_speculative_tidar_draft_max(spec.get(), params_base.speculative, n_draft_eff);
                    llama_tokens draft  = std::move(slot.tidar_pending_draft);
                    slot.tidar_pending_draft.clear();
                    if ((int32_t) draft.size() > d_cap) {
                        draft.resize((size_t) d_cap);
                    }
                    const int32_t ctx_rem = slot.n_ctx - slot.prompt.n_tokens() - 1;
                    if ((int32_t) draft.size() >= ctx_rem - 2) {
                        draft.resize((size_t) std::max<int32_t>(0, ctx_rem - 3));
                    }
                    const int32_t n_verify = 1 + (int32_t) draft.size();
                    std::vector<common_speculative_tidar_block> blocks;
                    const int32_t n_mask = common_speculative_tidar_plan_blocks(
                            spec.get(), params_base.speculative, n_verify, ctx_rem, blocks);
                    if (n_mask >= 2 && !blocks.empty()) {
                        const llama_pos   pos0            = slot.prompt.tokens.pos_next();
                        const llama_token mask_tok        = common_speculative_tidar_mask_token(spec.get());
                        const bool        mask_need_logit = !common_speculative_tidar_uses_slrh(spec.get());

                        slot.spec_i_batch.clear();
                        slot.spec_draft.clear();
                        slot.spec_draft_q.clear();
                        slot.spec_tree.clear();
                        slot.tidar_parents.clear();
                        slot.tidar_verify_rows.assign((size_t) n_verify, 0);

                        // Build all verify + MASK nodes, then stable-sort by non-decreasing pos
                        // (required by llama_batch_allocr::init, matching DDTree BFS ordering).
                        struct tidar_node_tmp {
                            llama_token tok;
                            llama_pos   pos;
                            bool        need_logit;
                            bool        is_verify;
                            int32_t     idx; // verify index k or block index bi
                            int32_t     slot_j;
                        };
                        std::vector<tidar_node_tmp> nodes;
                        nodes.reserve((size_t) (n_verify + n_mask));

                        nodes.push_back({ slot.sampled, pos0, true, true, 0, 0 });
                        slot.prompt.tokens.push_back(slot.sampled);
                        if (!draft.empty()) {
                            slot.stats.n_draft_tokens += draft.size();
                            slot.spec_draft = std::move(draft);
                            for (size_t di = 0; di < slot.spec_draft.size(); ++di) {
                                nodes.push_back({ slot.spec_draft[di], pos0 + 1 + (llama_pos) di, true, true, (int32_t) (di + 1), 0 });
                                slot.prompt.tokens.push_back(slot.spec_draft[di]);
                            }
                        }
                        for (size_t bi = 0; bi < blocks.size(); ++bi) {
                            blocks[bi].rows.assign((size_t) blocks[bi].len, 0);
                            for (int32_t j = 0; j < blocks[bi].len; ++j) {
                                nodes.push_back({ mask_tok, pos0 + 1 + blocks[bi].anchor + j, mask_need_logit, false, (int32_t) bi, j });
                            }
                        }

                        std::stable_sort(nodes.begin(), nodes.end(), [](const tidar_node_tmp & a, const tidar_node_tmp & b) {
                            if (a.pos != b.pos) {
                                return a.pos < b.pos;
                            }
                            if (a.is_verify != b.is_verify) {
                                return a.is_verify; // verify node always precedes MASK nodes at same pos
                            }
                            return a.idx < b.idx;
                        });

                        // Pass 1: emit sorted batch tokens and record batch row indices
                        for (int32_t r = 0; r < (int32_t) nodes.size(); ++r) {
                            const auto & nd = nodes[(size_t) r];
                            batch.add(slot.id, nd.tok, nd.pos, nd.need_logit, false);
                            if (nd.is_verify) {
                                slot.tidar_verify_rows[(size_t) nd.idx] = r;
                            } else {
                                blocks[(size_t) nd.idx].rows[(size_t) nd.slot_j] = r;
                            }
                        }

                        // Pass 2: build parent/block array using exact sorted verify batch row indices
                        slot.tidar_parents.resize(nodes.size(), -1);
                        for (int32_t r = 0; r < (int32_t) nodes.size(); ++r) {
                            const auto & nd = nodes[(size_t) r];
                            if (nd.is_verify) {
                                slot.tidar_parents[(size_t) r] = (nd.idx == 0) ? -1 : slot.tidar_verify_rows[(size_t) (nd.idx - 1)];
                            } else {
                                const int32_t anchor_row = slot.tidar_verify_rows[(size_t) blocks[(size_t) nd.idx].anchor];
                                slot.tidar_parents[(size_t) r] = -2 - ((nd.idx << 10) | (anchor_row & 0x3FF));
                            }
                        }

                        if (n_verify == 1) {
                            slot.i_batch = slot.tidar_verify_rows[0];
                        } else {
                            slot.i_batch = -1;
                            slot.spec_i_batch = slot.tidar_verify_rows;
                        }

                        slot.tidar_blocks   = std::move(blocks);
                        slot.tidar_n_verify = n_verify;
                        slot.tidar_pos0     = pos0;
                        batch_tidar_slot    = &slot;
                        generating.pop_back();
                        return;
                    }
                }


                if (n_draft_eff > 0) {
                    GGML_ASSERT(slot.can_speculate());

                    // stale candidates: a replay never reads them, a new draft refills them
                    slot.spec_draft_q.clear();
                    slot.spec_tree.clear();

                    if (!slot.spec_draft.empty()) {
                        // we have a previous (partial) draft to reuse
                        if (use_ckpt_tgt) {
                            GGML_ASSERT(!slot.spec_ckpt.empty());
                        }
                    } else if (slot.can_prediction_speculate() &&
                               try_fastapply_prediction_draft(slot, /*max_budget_rem=*/ -1, /*allow_non_pred_fallback=*/ false)) {
                        // Locked FastApply prediction draft emitted directly (up to 128 tokens);
                        // if unlocked (e.g. inside an edit hunk), falls through cleanly to `spec`.
                    } else {
                        GGML_ASSERT(slot.spec_i_batch.empty());

                        slot.spec_ckpt.update_pos(
                                slot.prompt.n_tokens(),
                                llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id),
                                llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id));

                        if (use_ckpt_dft) {
                            slot.spec_ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                        }

                        slot.spec_prompt = slot.prompt.tokens.get_text_tokens();

                        const bool spec_reject = slot.use_spec_rejection();
                        const int32_t tree_rb_cap = std::max<int32_t>(
                                (int32_t) llama_n_rs_seq(ctx_tgt) + 1,
                                llama_memory_spec_rollback_max(llama_get_memory(ctx_tgt)));
                        const bool use_tree    = params_base.speculative.draft.tree_nodes >= 2 &&
                                                 slots.size() == 1 && !spec_reject &&
                                                 ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_FULL &&
                                                 (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                                                  tree_rb_cap >= params_base.speculative.draft.tree_nodes);

                        common_speculative_get_draft_params(spec.get(), slot.id) = {
                            /* .drafting    = */ true,
                            /* .n_max       = */ n_draft_max,
                            /* .pos0        = */ slot.prompt.tokens.pos_next(),
                            /* .id_last     = */ slot.sampled,
                            /* .prompt      = */ &slot.spec_prompt,
                            /* .result      = */ &slot.spec_draft,
                            /* .result_q    = */ spec_reject ? &slot.spec_draft_q : nullptr,
                            /* .result_tree = */ use_tree ? &slot.spec_tree : nullptr,
                            /* .temp        = */ slot.task->params.sampling.temp,
                            /* .seed        = */ slot.task->params.sampling.seed,
                        };

                        drafting.push_back(&slot);
                    }

                }
            }
        });

        // Compute safe total output budget across all generating slots in this batch so
        // llama_context::output_reserve() can never exceed cparams.n_outputs_max.
        int32_t outputs_budget_rem    = std::max<int32_t>(0, ctx_out_max - (int32_t) generating.size());
        // Deduct any existing replay drafts already reserved in generating slots (excluding newly pred_drafted)
        iterate(generating, [&](server_slot & slot) {
            if (!slot.spec_draft.empty() &&
                std::find(pred_drafted.begin(), pred_drafted.end(), &slot) == pred_drafted.end()) {
                outputs_budget_rem = std::max<int32_t>(0, outputs_budget_rem - (int32_t) slot.spec_draft.size());
            }
        });

        // Clamp newly produced FastApply prediction drafts against remaining multi-slot output budget
        for (server_slot * sp : pred_drafted) {
            if (!sp->spec_draft.empty()) {
                const int32_t safe_len = task_params::clamp_prediction_draft_len(
                        (int32_t) sp->spec_draft.size(),
                        ctx_ubatch, ctx_out_max, ctx_out_per_seq, outputs_budget_rem);
                if ((int32_t) sp->spec_draft.size() > safe_len) {
                    int32_t clamped = safe_len;
                    if (sp->spec_draft_from_prediction && clamped >= 15) {
                        clamped = fastapply_bucket_floor(clamped);
                    }
                    sp->spec_draft.resize((size_t) clamped);
                    if (sp->suffix_draft_active) {
                        sp->suffix_last_match.n_draft = clamped;
                    }
                }
                outputs_budget_rem = std::max<int32_t>(0, outputs_budget_rem - (int32_t) sp->spec_draft.size());
            }
        }

        // generate the actual drafts (if any)
        if (!drafting.empty()) {
            queue_tasks.yield_to_queue([&]() {
                common_speculative_draft(spec.get());
            });
            for (server_slot * sp : drafting) {
                sp->spec_draft_from_prediction = common_speculative_last_was_prediction(spec.get(), sp->id);
                if (!sp->spec_draft.empty()) {
                    const int32_t safe_len = task_params::clamp_prediction_draft_len(
                            (int32_t) sp->spec_draft.size(),
                            ctx_ubatch, ctx_out_max, ctx_out_per_seq, outputs_budget_rem);
                    if ((int32_t) sp->spec_draft.size() > safe_len) {
                        sp->spec_draft.resize((size_t) safe_len);
                        if (sp->spec_draft_q.size() > (size_t) safe_len) {
                            sp->spec_draft_q.resize((size_t) safe_len);
                        }
                    }
                    outputs_budget_rem = std::max<int32_t>(0, outputs_budget_rem - (int32_t) sp->spec_draft.size());
                }
            }
        }

        // Include FastApply prediction drafts in checkpointing & draft telemetry
        for (server_slot * sp : pred_drafted) {
            if (!sp->spec_draft.empty()) {
                drafting.push_back(sp);
            }
        }

        // FastApply prediction-only CPU SuffixDecoding when no external `spec` context is loaded
        if (!spec) {
            iterate(generating, [&](server_slot & slot) {
                if (!slot.spec_draft.empty()) {
                    // Checkpoint replay in progress: preserve spec_draft_from_prediction & suffix state.
                    return;
                }
                if (try_fastapply_prediction_draft(slot, outputs_budget_rem, /*allow_non_pred_fallback=*/ true)) {
                    outputs_budget_rem = std::max<int32_t>(0, outputs_budget_rem - (int32_t) slot.spec_draft.size());
                    drafting.push_back(&slot);
                }
            });
        }

        // make checkpoints if needed
        iterate(drafting, [&](server_slot & slot) {
            auto & draft = slot.spec_draft;
            auto & ckpt  = slot.spec_ckpt;


            slot.stats.n_draft_tokens += !slot.spec_tree.empty()
                    ? (slot.spec_tree.tokens.size() - 1)
                    : draft.size();

            // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
            const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

            if (ctx_dft) {
                if (use_ckpt_dft) {
                    GGML_ASSERT(ckpt.load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                }

                if (!llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, ckpt.pos_max + 1, -1)) {
                    GGML_ABORT("failed to remove sequence %d\n", slot.id);
                }
            }

            if (!draft.empty()) {
                const int32_t rb_max_tgt = std::max<int32_t>(
                        (int32_t) llama_n_rs_seq(ctx_tgt),
                        llama_memory_spec_rollback_max(llama_get_memory(ctx_tgt)));
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO ||
                   (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && (int32_t) draft.size() > rb_max_tgt);

                const bool use_ckpt_dft =
                   (ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_dft));

                if (use_ckpt_tgt) {
                    //const int64_t t_start = ggml_time_us();

                    slot.spec_ckpt_full_flags = false;
                    ckpt.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                    if (ckpt.data_tgt.empty() && ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
                        slot.spec_ckpt_full_flags = true;
                        ckpt.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
                    }

                    //const int64_t t_total = ggml_time_us() - t_start;
                    //printf("checkpoint total: %f ms\n", t_total / 1000.0);

                    SLT_DBG(slot, "created speculative checkpoint (pos_min = %d, pos_max = %d, n_tokens = %d, size = %.3f MiB, draft = %.3f MiB)\n",
                            ckpt.pos_min, ckpt.pos_max, slot.prompt.n_tokens(),
                            (float) ckpt.size() / 1024 / 1024,
                            (float) ckpt.data_dft.size() / 1024 / 1024);
                }

                if (use_ckpt_dft) {
                    ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
            }
        });

        // update the batch with the sampled/drafted tokens
        iterate(generating, [&](server_slot & slot) {
            slot.handle_last_sampled_token(batch);
        });

        // process in chunks of params.n_batch
        int32_t n_batch  = llama_n_batch(ctx_tgt);
        int32_t n_ubatch = llama_n_ubatch(ctx_tgt);

        auto & alora_scale       = batch.alora_scale;
        auto & alora_disabled_id = batch.alora_disabled_id;

        // next, batch any pending prompts without exceeding n_batch
        if (batch_zaya_sf_nv == 0 && batch_tidar_slot == nullptr && (params_base.cont_batching || batch.size() == 0)) {
            bool add_ok = true; // false means the batch is full, skip remaining slots

            iterate(slots, [&](server_slot & slot) {
                if (!add_ok || batch.size() >= n_batch) {
                    return; // batch is full, skip remaining slots
                }

                if (!slot.is_processing() || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                    return;

                }

                // check if we can batch this slot with the previous one
                if (slot_batched && !slot_batched->can_batch_with(slot)) {
                    return;
                }

                // check if this is a child slot, or a slot that waits for a donor
                if (slot.state == SLOT_STATE_WAIT_OTHER) {
                    if (slot.id_slot_donor == -1) {
                        SLT_DBG(slot, "%s", "waiting for parent slot to complete\n");
                        SLT_DBG(slot, "%s", "__TEST_TAG_WAIT_PARENT_SLOT__\n");
                    }
                    return;
                }

                // no prompt, the rows come from the audio stream
                if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
                    return;
                }

                // paused because the KV cache was full: recompute the tokens it had, then go on where it was
                if (slot.state == SLOT_STATE_PREEMPTED) {
                    if (!slot_sched.can_resume(get_slot_infos(), slot.id, n_slot_release, (int32_t) llama_n_ctx(ctx_tgt))) {
                        return;
                    }

                    // the recomputed tokens are not counted as prompt tokens again, they must not change the prompt timings and metrics
                    while (slot.prompt.n_tokens() < (int32_t) slot.preempt_tokens.size() && batch.size() < n_batch) {
                        const llama_token cur_tok = slot.preempt_tokens[slot.prompt.n_tokens()];
                        add_ok &= batch.add(slot.id, cur_tok, slot.prompt.tokens.pos_next(), slot.need_embd(), /* is_prompt = */ false);
                        slot.prompt.tokens.push_back(cur_tok);
                    }

                    if (!slot_batched) {
                        slot_batched = &slot;
                    }
                    return;
                }

                // this slot still has a prompt to be processed
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                    const auto & input_tokens = slot.task->tokens;

                    // used to determine the number of tokens added to the batch for the current slot
                    const auto n_tokens_prev = batch.size();

                    // TODO: maybe move branch to outside of this loop in the future
                    bool restored_exact_ckpt = false;
                    if (slot.state == SLOT_STATE_STARTED) {
                        if ((params_base.inkling_exit_after_think > 0 || params_base.inkling_exit_entropy > 0.0f) && slots.size() == 1) {
                            slot.inkling_seen_think   = false;
                            slot.inkling_exited_think = false;
                            slot.inkling_passes_cur   = params_base.inkling_max_passes;
                            slot.inkling_h_ema        = -1.0f;
                            slot.inkling_h_steps      = 0;
                            llama_set_inkling_max_passes(ctx_tgt, params_base.inkling_max_passes);
                        }
                        slot.stats.update_prompt_start();

                        slot.state = SLOT_STATE_PROCESSING_PROMPT;

                        SLT_TRC(slot, "new prompt, n_ctx_slot = %d, n_keep = %d, task.n_tokens = %d\n",
                                slot.n_ctx, slot.task->params.n_keep, slot.task->n_tokens());

                        // print prompt tokens (for debugging)
                        /*if (1) {
                            // first 16 tokens (avoid flooding logs)
                            for (int i = 0; i < std::min<int>(16, input_tokens.size()); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        } else {
                            // all
                            for (int i = 0; i < (int) input_tokens.size(); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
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

                            return;
                        }

                        // TODO: support memory-less logits computation
                        // a decision reads its logits from the one batch of its prompt
                        if (slot.task->need_logits() && !llama_get_memory(ctx_tgt) && slot.task->type != SERVER_TASK_TYPE_DECISION) {
                            send_error(slot, "the current context does not support logits computation. skipping", ERROR_TYPE_SERVER);
                            slot.release();
                            return;
                        }

                        if (!slot.can_split()) {
                            if (slot.task->n_tokens() > n_ubatch) {
                                send_error(slot,
                                           string_format(
                                               "input (%d tokens) is too large to process. increase the physical batch "
                                               "size (current batch size: %d)",
                                               slot.task->n_tokens(), n_ubatch),
                                           ERROR_TYPE_INVALID_REQUEST);
                                slot.release();
                                return;
                            }

                            if (slot.task->n_tokens() > slot.n_ctx) {
                                send_error(
                                    slot,
                                    string_format(
                                        "input (%d tokens) is larger than the max context size (%d tokens). skipping",
                                        slot.task->n_tokens(), slot.n_ctx),
                                    ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }
                        } else {
                            if (slot.task->n_tokens() >= slot.n_ctx) {
                                send_error(slot,
                                           string_format("request (%d tokens) exceeds the available context size (%d "
                                                         "tokens), try increasing it",
                                                         slot.task->n_tokens(), slot.n_ctx),
                                           ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }

                            // the outputs of a decision are read from one batch
                            const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;
                            if (n_decision_first >= 0 && slot.task->n_tokens() - n_decision_first > n_batch) {
                                send_error(slot,
                                           string_format("the question and its options (%d tokens) are too large to process. "
                                                         "increase the batch size (current batch size: %d)",
                                                         slot.task->n_tokens() - n_decision_first, n_batch),
                                           ERROR_TYPE_INVALID_REQUEST);
                                slot.release();
                                return;
                            }

                            // an encoder-decoder model processes the prompt again, so its media chunks go to the encoder again
                            slot.cls_pending_materialize       = false;
                            slot.cls_pending_tombstones        = false;
                            slot.cls_materialize_prefix_tokens = 0;
                            slot.cls_materialize_start_us      = 0;

                            if (!slot.task->params.cls_context_id.empty()) {
                                auto & cls_mgr = llama_cls_context_manager::global(llama_fast_cache::global().kv_cache_dir());
                                const auto & want_cid    = slot.task->params.cls_context_id;
                                const auto & want_prefix = slot.task->params.cls_prefix_tokens;
                                const server_tokens want_prefix_st(llama_tokens(want_prefix.begin(), want_prefix.end()), false);

                                uint32_t logical_mat = 0;
                                const bool logical_fully_mat = cls_mgr.is_hot_state_materialized(want_cid, &logical_mat);

                                const llama_pos cur_pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                                const llama_pos cur_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);
                                const bool cur_mem_ok = (cur_pos_min >= 0 && cur_pos_max >= 0 && cur_pos_min <= cur_pos_max);
                                const bool can_trim_tail = (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART);

                                const bool warm_hit = (slot.cls_context_id == want_cid) &&
                                                      cur_mem_ok &&
                                                      (cur_pos_max + 1 >= (llama_pos) want_prefix.size()) &&
                                                      (can_trim_tail || slot.prompt.tokens.size() == want_prefix.size()) &&
                                                      (slot.prompt.tokens.size() >= want_prefix.size()) &&
                                                      (slot.prompt.tokens.get_common_prefix(want_prefix_st) == want_prefix.size());

                                if (!warm_hit && slot.task->params.cls_segment_id != 0) {
                                    // Fast path: if chunk 0's materialized prefix is already hot on this slot, reuse directly
                                    const bool prefix_already_hot = !logical_fully_mat &&
                                                                    logical_mat > 0 &&
                                                                    logical_mat <= want_prefix.size() &&
                                                                    cur_mem_ok &&
                                                                    (cur_pos_max + 1 == (llama_pos) logical_mat) &&
                                                                    (slot.prompt.tokens.size() == logical_mat) &&
                                                                    (slot.prompt.tokens.get_common_prefix(want_prefix_st) == logical_mat);
                                    if (prefix_already_hot) {
                                        slot.cls_context_id.clear();
                                        SLT_INF(slot, "CLS-v2 CacheBlend hot prefix reuse: %s (%u/%zu tokens resident; materializing %zu suffix tokens)\n",
                                                want_cid.c_str(), logical_mat, want_prefix.size(),
                                                want_prefix.size() - logical_mat);
                                    } else {
                                        llama_hkv_l4_hot_state hs;
                                        std::string lerr;
                                        const int64_t t_res_us = ggml_time_us();
                                        if (cls_mgr.load_gpu_hot_state(slot.task->params.cls_segment_id, hs, lerr) && !hs.deltanet_ssm.empty()) {
                                            slot.prompt_clear();
                                            const size_t n_set = llama_state_seq_set_data_ext(
                                                    ctx_tgt, hs.deltanet_ssm.data(), hs.deltanet_ssm.size(),
                                                    slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
                                            if (n_set == hs.deltanet_ssm.size()) {
                                                // Verify actual token coverage restored into live GPU KV + DeltaNet state.
                                                // Composed contexts initially alias chunk 0's hot_state (prefix only); we MUST
                                                // clamp slot.prompt.tokens to the genuinely restored prefix so update_slots()
                                                // materializes [actual_restored .. want_prefix.size()) into live GPU state!
                                                const llama_pos mem_pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                                                const llama_pos mem_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);
                                                const size_t mem_restored = (mem_pos_min >= 0 && mem_pos_max >= 0 && mem_pos_min <= mem_pos_max)
                                                        ? static_cast<size_t>(mem_pos_max + 1)
                                                        : 0u;
                                                const size_t cap = logical_mat > 0
                                                        ? std::min<size_t>(want_prefix.size(), logical_mat)
                                                        : (logical_fully_mat ? want_prefix.size() : 0u);
                                                const size_t actual_restored = std::min<size_t>(mem_restored, cap);

                                                if (actual_restored > 0) {
                                                    slot.prompt.tokens = server_tokens(
                                                            llama_tokens(want_prefix.begin(), want_prefix.begin() + static_cast<std::ptrdiff_t>(actual_restored)),
                                                            false);
                                                    if (actual_restored == want_prefix.size()) {
                                                        slot.cls_context_id = want_cid;
                                                        cls_mgr.mark_vram_resident(want_cid, hs.deltanet_ssm.size());
                                                        SLT_INF(slot, "CLS-v2 L4 restore: %s (%zu tokens, %.2f MiB in %.2f ms)\n",
                                                                want_cid.c_str(), actual_restored,
                                                                (double) hs.deltanet_ssm.size() / (1024.0 * 1024.0),
                                                                (ggml_time_us() - t_res_us) / 1000.0);
                                                    } else {
                                                        slot.cls_context_id.clear();
                                                        SLT_INF(slot, "CLS-v2 L4 prefix restore: %s (%zu/%zu tokens, %.2f MiB in %.2f ms; materializing %zu suffix tokens on GPU)\n",
                                                                want_cid.c_str(), actual_restored, want_prefix.size(),
                                                                (double) hs.deltanet_ssm.size() / (1024.0 * 1024.0),
                                                                (ggml_time_us() - t_res_us) / 1000.0,
                                                                want_prefix.size() - actual_restored);
                                                    }
                                                } else {
                                                    slot.prompt_clear();
                                                    SLT_WRN(slot, "CLS-v2 L4 restore for %s covered 0 prefix tokens (mem_max=%d, logical=%u); falling back to full prefill\n",
                                                            want_cid.c_str(), (int) mem_pos_max, logical_mat);
                                                }
                                            } else {
                                                slot.prompt_clear();
                                                SLT_WRN(slot, "CLS-v2 L4 restore failed for %s; falling back to re-prefill\n", want_cid.c_str());
                                            }
                                        } else {
                                            slot.prompt_clear();
                                        }
                                    }
                                }
                                llama_memory_clear_pool_tombstones(llama_get_memory(ctx_tgt), slot.id);
                                cls_mgr.trigger_lookahead_prefetch(slot.task->params.cls_segment_id);
                            } else {
                                llama_memory_clear_pool_tombstones(llama_get_memory(ctx_tgt), slot.id);
                                slot.cls_context_id.clear();
                            }

                            if (slot.task->params.cache_prompt && !slot.task->is_stateless() && !is_enc_dec) {
                                // reuse any previously computed tokens that are common with the new prompt
                                n_past = slot.prompt.tokens.get_common_prefix(input_tokens);

                                // embedding prefix invalidates prompt cache (different embeddings each time)
                                if (!slot.task->embedding_input.empty()) {
                                    n_past = 0;
                                }

                                // the children start from the shared prefix, do not go past it
                                if (slot.task->n_tokens_shared > 0) {
                                    n_past = std::min(n_past, slot.task->n_tokens_shared);
                                }

                                // the outputs of a decision are read from the batch, so its first position must be evaluated
                                if (n_decision_first >= 0) {
                                    n_past = std::min(n_past, n_decision_first);
                                }


                                // if there is an alora invoked, don't cache after the invocation start
                                if (slot.alora_invocation_start > 0) {
                                    SLT_DBG(slot, "only caching to alora invocation start (n_past = %d, alora_invocation_start = %d)\n", n_past, slot.alora_invocation_start);
                                    n_past = std::min(n_past, slot.alora_invocation_start - 1);
                                }

                                const auto n_cache_reuse = slot.task->params.n_cache_reuse;

                                // a shared cell cannot be shifted, it would move for the other slot too
                                const bool can_cache_reuse =
                                    llama_memory_can_shift(llama_get_memory(ctx_tgt)) &&
                                    !slot.prompt.tokens.has_mtmd &&
                                    !slot.shares_cells;

                                if (!can_cache_reuse && n_cache_reuse > 0) {
                                    SLT_WRN(slot, "cache reuse is not supported%s - ignoring n_cache_reuse = %d\n",
                                            slot.shares_cells ? " for a prompt shared with another slot" : "", n_cache_reuse);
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
                                            SLT_TRC(slot, "reusing chunk with size %zu, shifting KV cache [%zu, %zu) -> [%zu, %zu)\n", n_match, head_c, head_c + n_match, head_p, head_p + n_match);
                                            //for (size_t i = head_p; i < head_p + n_match; i++) {
                                            //    SLT_DBG(slot, "cache token %3zu: %6d '%s'\n", i, prompt_tokens[i], common_token_to_piece(ctx_tgt, prompt_tokens[i]).c_str());
                                            //}

                                            const int64_t kv_shift = (int64_t) head_p - (int64_t) head_c;

                                            slot.mem.seq_rm (slot.id, head_p, head_c);
                                            slot.mem.seq_add(slot.id, head_c, head_c + n_match, kv_shift);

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

                            llama_pos pos_next = slot.prompt.tokens.pos_next(n_past);

                            // number of cached tokens shared with the new prompt, before any checkpoint is restored
                            const int n_prefix = n_past;

                            // ref: https://github.com/ggml-org/llama.cpp/pull/24110
                            const bool has_new_tokens = (n_past < slot.task->n_tokens());

                            if (n_past > 0 && n_past <= slot.prompt.n_tokens()) {
                                const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);

                                if (pos_min == -1) {
                                    SLT_ERR(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d\n", n_past, (int) slot.prompt.tokens.size(), slot.id, pos_min);
                                    GGML_ABORT("pos_min == -1, but n_past > 0 - should not happen: https://github.com/ggml-org/llama.cpp/pull/13833#discussion_r2116181237");
                                }

                                // when the prompt prefix does not match, print the tokens around the mismatch
                                // this is useful for debugging prompt caching
                                if (slots_debug) {
                                    const int np0 = std::max<int>(n_past - slots_n_diff, 0);
                                    const int np1 = std::min<int>(n_past + slots_n_diff + 2, std::min(slot.prompt.tokens.size(), slot.task->tokens.size()));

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
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss0 << piece;
                                            st0 << std::setw(8) << token;
                                        }

                                        {
                                            const auto token = slot.task->tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss1 << piece;
                                            st1 << std::setw(8) << token;
                                        }
                                    }

                                    SLT_WRN(slot, "%s\n", ss0.str().c_str());
                                    SLT_WRN(slot, "%s\n", ss1.str().c_str());

                                    SLT_WRN(slot, "%s\n", st0.str().c_str());
                                    SLT_WRN(slot, "%s\n", st1.str().c_str());
                                }

                                auto reuse = slot.prompt.get_reuse(n_past, has_new_tokens, n_swa_reuse, pos_min);

                                if (reuse.ckpt) {
                                    const auto & cur = *reuse.ckpt;

                                    // restore the context checkpoint
                                    if (!cur.load_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) ||
                                        !cur.load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
                                        if (cur.id_task != -1) {
                                            GGML_ABORT("failed to restore context checkpoint\n");
                                        }
                                        // restored from a slot file, not guaranteed to load - fall back to full prompt re-processing
                                        SLT_WRN(slot, "%s", "failed to load context checkpoint restored from a slot file\n");
                                        reuse = {};
                                    } else {
                                        // restore the draft's speculative state
                                        common_speculative_set_state(spec.get(), slot.id, cur.data_spec);
                                        restored_exact_ckpt = true;

                                        SLT_TRC(slot, "restored context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_past = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, reuse.n_past, (float) cur.size() / 1024 / 1024);

                                    }
                                }

                                if (reuse.n_past == 0 && !reuse.ckpt) {
                                    SLT_TRC(slot, "forcing full prompt re-processing due to lack of cache data (likely due to SWA or hybrid/recurrent memory, see %s)\n",
                                            "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");
                                }

                                pos_next = reuse.pos_next;
                                n_past   = reuse.n_past;
                            }

                            {
                                // erase any checkpoints with pos_max > pos_next, or that cover tokens not shared with the new prompt
                                for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                                    const auto & cur = **it;
                                    if (cur.pos_max > pos_next || cur.n_tokens > n_prefix) {
                                        SLT_TRC(slot, "erased invalidated context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_swa = %d, pos_next = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, n_swa, pos_next, (float) cur.size() / 1024 / 1024);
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
                                (llama_model_is_hybrid(model_tgt) || llama_model_is_recurrent(model_tgt))) {
                            const llama_pos r = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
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

                        // Verify that ctx_dft (DFlash2/DFlare/DSpark/EAGLE3) KV cache covers the reused
                        // prompt prefix [need_min, pos_need - 1]. If SWA rolled over or a cache hit skipped
                        // populating ctx_dft, force a clean prompt re-eval so draft acceptance never degrades.
                        if (ctx_dft != nullptr && spec != nullptr && n_past > 0) {
                            const llama_pos pos_need = slot.prompt.tokens.pos_next(n_past);
                            const llama_pos dft_min  = llama_memory_seq_pos_min(llama_get_memory(ctx_dft), slot.id);
                            const llama_pos dft_max  = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), slot.id);
                            const int32_t   n_swa_d  = llama_model_n_swa(llama_get_model(ctx_dft));
                            const llama_pos need_min = n_swa_d > 0 ? std::max<llama_pos>(0, pos_need - n_swa_d + 1) : 0;
                            if (pos_need > 0 && (dft_min < 0 || dft_min > need_min || dft_max < pos_need - 1)) {
                                SLT_WRN(slot, "draft KV [%d, %d] out of sync with cached prefix (need [<=%d, >=%d]); forcing clean prompt re-eval\n",
                                        (int) dft_min, (int) dft_max, (int) need_min, (int) (pos_need - 1));
                                n_past = 0;
                                slot.mem_keep = false;
                                restored_exact_ckpt = false;
                                llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
                            }
                        }

                        slot.stats.n_prompt_cached    = n_past;
                        slot.stats.n_prompt_processed = 0;

                        metrics.add_prompt_cached(n_past);


                        slot.prompt.tokens.keep_first(n_past);

                        // Finalize CLS-v2 materialization & pool tombstone scheduling based on actual n_past:
                        // If fewer than cls_prefix_tokens are resident in live GPU memory, decode the remaining
                        // suffix cleanly without tombstones, snapshot & cache the materialized hot_state at the
                        // exact cls_prefix_tokens boundary, and apply tombstones before decoding query tokens.
                        if (!slot.task->params.cls_context_id.empty()) {
                            const size_t want_n = slot.task->params.cls_prefix_tokens.size();
                            if ((size_t) n_past < want_n) {
                                llama_memory_clear_pool_tombstones(llama_get_memory(ctx_tgt), slot.id);
                                slot.cls_context_id.clear();
                                slot.cls_materialize_prefix_tokens = (size_t) n_past;
                                slot.cls_materialize_start_us      = ggml_time_us();
                                auto & cls_mgr = llama_cls_context_manager::global(llama_fast_cache::global().kv_cache_dir());
                                slot.cls_pending_materialize       = !cls_mgr.is_hot_state_materialized(slot.task->params.cls_context_id);
                                slot.cls_pending_tombstones        = !slot.task->params.cls_tombstoned_pools.empty();
                            } else {
                                slot.cls_pending_materialize = false;
                                slot.cls_pending_tombstones  = false;
                                llama_memory_clear_pool_tombstones(llama_get_memory(ctx_tgt), slot.id);
                                if (!slot.task->params.cls_tombstoned_pools.empty()) {
                                    llama_memory_tombstone_pools(llama_get_memory(ctx_tgt), slot.id,
                                                                 slot.task->params.cls_tombstoned_pools.data(),
                                                                 slot.task->params.cls_tombstoned_pools.size());
                                }
                            }
                        }

                        // this is to signal the client that the request has started processing
                        if (slot.task->params.stream) {
                            if (slot.task->params.return_progress) {
                                // send initial 0% progress update if needed
                                send_partial_response(slot, {}, true);
                            } else {
                                // otherwise, for streaming without progress, signal HTTP to send the headers (i.e. 200 status)
                                send_partial_response(slot, {}, false, true);
                            }
                        }
                    } // end of SLOT_STATE_STARTED

                    if (!slot.can_split()) {
                        // cannot fit the prompt in the current batch - will try next iter
                        // with non-causal attention the whole batch must fit in one ubatch, see llama_decode
                        const int32_t n_batch_max = llama_get_causal_attn(ctx_tgt) ? n_batch : std::min(n_batch, n_ubatch);
                        if (batch.size() + slot.task->n_tokens() > n_batch_max) {
                            return;
                        }
                    }

                    // note: the prompt timing is advanced in post_decode(), so it does not cover
                    //       the tokens added to the batch below
                    slot.print_timings_pp();

                    // truncate any tokens that are beyond n_past for this slot
                    const llama_pos p0 = slot.prompt.tokens.pos_next();

                    SLT_TRC(slot, "cached n_tokens = %d, memory_seq_rm [%d, end)\n", slot.prompt.n_tokens(), p0);

                    if ((llama_model_is_hybrid(model_tgt) || llama_model_is_recurrent(model_tgt)) &&
                        !slot.mem_cleared && slot.mem_keep) {
                        if (!llama_memory_seq_rm_attn_only(llama_get_memory(ctx_tgt), slot.id, p0, -1)) {
                            SLT_WRN(slot, "failed to truncate the attention cache at %d - clearing the memory\n", p0);
                            slot.mem.seq_rm(slot.id, -1, -1);
                            slot.prompt.clear();
                            slot.stats.n_prompt_cached = 0;
                        }
                        slot.mem_cleared = true;
                    } else if ((llama_model_is_hybrid(model_tgt) || llama_model_is_recurrent(model_tgt)) && !slot.mem_cleared) {
                        if (hyb_per_slot_reset) {
                            slot.mem.seq_rm(slot.id, -1, -1);
                        } else {
                            llama_memory_clear(llama_get_memory(ctx_tgt), true);
                        }
                        if (ctx_dft != nullptr && p0 == 0) {
                            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
                        }
                        slot.prompt.clear();
                        slot.stats.n_prompt_cached = 0;
                        slot.mem_cleared = true;
                    } else if (llama_model_is_hybrid(model_tgt) || llama_model_is_recurrent(model_tgt)) {
                        // already cleared for this task; the prompt continues
                    } else {
                        slot.mem.seq_rm(slot.id, p0, -1);
                    }

                    if (p0 == 0) {
                        slot.shares_cells = false;
                    }

                    // shared prompt prefix: once it is processed, the children continue from it with their own prompt
                    bool wait_shared = false;
                    if (slot.task->n_tokens_shared > 0) {
                        const bool is_shared_done = slot.prompt.n_tokens() == slot.task->n_tokens_shared;
                        for (auto & other : slots) {
                            if (other.state != SLOT_STATE_WAIT_OTHER || other.task->id_parent != slot.task->id) {
                                continue;
                            }
                            if (is_shared_done) {
                                SLT_TRC(slot, " - copying shared prompt (%d tokens) to child %d\n", slot.prompt.n_tokens(), other.id);
                                slot.copy_prompt_to(other);
                                other.state = SLOT_STATE_STARTED;
                            } else {
                                wait_shared = true;
                            }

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
                    // - the model does not support partial sequence removal
                    // - the model uses SWA (and we are not using `swa_full`)
                    // - the model supports partial sequence removal but only up to a fixed bound
                    const int32_t n_swa_dft = ctx_dft ? llama_model_n_swa(llama_get_model(ctx_dft)) : 0;
                    do_checkpoint = do_checkpoint && !restored_exact_ckpt && (
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                            n_swa > 0 || dsv4_reuse ||
                            ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                            ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                            n_swa_dft > 0);

                    // TODO: do the same for all models, then remove process_mtmd_chunk()
                    if (use_mixed_batch() && !slot.can_split() && input_tokens.has_mtmd) {
                        if (!add_prompt_mixed(slot)) {
                            return;
                        }
                    }

                    bool has_mtmd = false;

                    // check if we should process the mtmd chunk
                    while (true) {
                        auto cur_token_idx = slot.prompt.n_tokens();
                        if (
                            cur_token_idx >= slot.task->n_tokens() ||
                            input_tokens[cur_token_idx] != LLAMA_TOKEN_NULL || // encountered a text token
                            cur_token_idx == slot.n_tokens_split
                        ) {
                            break;
                        }

                        // process the mtmd chunk
                        // note: it submits its own decode, potentially be async
                        //       so the timing is queued and flushed on the next sync
                        metrics_pre_decode();

                        // encode on the worker thread, so we can still handle metrics tasks
                        size_t n_tokens_out = 0;
                        int32_t res = 0;
                        queue_tasks.yield_to_queue([&]() {
                            res = process_mtmd_chunk(slot, slot.mbatch, cur_token_idx, n_tokens_out);
                        });

                        if (res != 0) {
                            SLT_ERR(slot, "failed to process mtmd chunk, res = %d\n", res);
                            send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                            slot.release();
                            return; // the slot is done, skip it entirely
                        }

                        metrics_queue_prompt(n_tokens_out);
                        slot.stats.n_prompt_processed += n_tokens_out;
                        slot.stats.update_prompt_last();

                        // add the mtmd chunk to cache
                        {
                            const auto & chunk = input_tokens.find_chunk(cur_token_idx);
                            // the chunk is already in the KV cache at this point, so we don't need to keep its data around
                            slot.prompt.tokens.push_back_placeholder(chunk.get());
                        }

                        has_mtmd = true;
                    }

                    const auto & spans = slot.task->params.message_spans;
                    const auto last_user_pos = spans.last_user_message_pos();

                    const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;


                    // deepseek4: a checkpoint every dsv4_stride tokens of a long prompt (the memory holds exactly slot.prompt.n_tokens() tokens here: the previous
                    // batch of this prompt has been decoded). A later request that shares a prefix with this one and diverges further back than the live rollback
                    // restores the newest of them. The distance adapts so that one prompt fills at most n_ctx_checkpoints - 1 of them.
                    if (dsv4_reuse && do_checkpoint && dsv4_stride > 0 && !slot.task->need_embd()) {
                        const int32_t n_cur  = slot.prompt.n_tokens();
                        const int32_t n_task = slot.task->n_tokens();
                        const int32_t room   = std::max(1, params_base.n_ctx_checkpoints - 1);
                        const int32_t stride = std::max(dsv4_stride, (n_task + room - 1) / room);
                        const int32_t last   = slot.prompt.checkpoints.empty() ? 0 : slot.prompt.checkpoints.back()->pos_max + 1;
                        // not too close to the previous one (the end-of-prompt checkpoint below covers the last batch)
                        if (n_cur >= 64 && n_cur - last >= stride && n_task > n_cur) {
                            const llama_pos pm = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                            const llama_pos px = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);
                            if (pm >= 0 && px + 1 == n_cur) {
                                slot_make_checkpoint(slot, pm, px);
                            }
                        }
                    }

                    // add prompt tokens for processing in the current batch
                    while (slot.prompt.n_tokens() < slot.task->n_tokens() && batch.size() < n_batch) {
                        // Stop at the exact CLS context prefix boundary while materializing a composed
                        // context (or deferring tombstones) so post_decode can snapshot the clean,
                        // query-free GPU KV + DeltaNet state before decoding user query tokens.
                        if ((slot.cls_pending_materialize || slot.cls_pending_tombstones) &&
                            !slot.task->params.cls_prefix_tokens.empty() &&
                            slot.prompt.n_tokens() == (int32_t) slot.task->params.cls_prefix_tokens.size()) {
                            break;
                        }

                        // get next token to process
                        llama_token cur_tok = input_tokens[slot.prompt.n_tokens()];
                        if (cur_tok == LLAMA_TOKEN_NULL) {
                            break; // end of text chunk
                        }

                        // stop at the end of the shared prefix, the children are started from this state
                        if (wait_shared && slot.prompt.n_tokens() == slot.task->n_tokens_shared) {
                            break;
                        }

                        // a waiting slot copies the state from here in the next iteration
                        if (slot.prompt.n_tokens() == slot.n_tokens_split) {
                            break;
                        }

                        // the outputs of a decision are read from one batch, do not split them
                        if (slot.prompt.n_tokens() == n_decision_first && batch.size() + slot.task->n_tokens() - n_decision_first > n_batch) {
                            break;
                        }

                        // if this is an alora request with pre-invocation
                        // tokens that are not cached, we need to stop filling
                        // this batch at those pre-invocation tokens.
                        if (alora_scale > 0 && slot.prompt.n_tokens() == slot.alora_invocation_start - 1) {
                            SLT_DBG(slot, "stop prompt batch filling at (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                            break;
                        }

                        // embedding requires all tokens in the batch to be output;
                        // MTP also wants logits at every prompt position so the
                        // streaming hook can mirror t_h_nextn into ctx_dft.
                        add_ok &= batch.add(slot.id,
                            cur_tok,
                            /* pos       = */ slot.prompt.tokens.pos_next(),
                            /* output    = */ slot.need_embd(),
                            /* is_prompt = */ true);
                        slot.set_batch_decision(batch, slot.prompt.n_tokens());
                        slot.prompt.tokens.push_back(cur_tok);

                        // break at the last user message, or at user messages at least min step past the last checkpoint
                        if (do_checkpoint && spans.is_user_start(slot.prompt.n_tokens())) {
                            const auto pos = slot.prompt.n_tokens();
                            const auto & checkpoints = slot.prompt.checkpoints;

                            if (pos == last_user_pos || checkpoints.empty() || pos > checkpoints.back()->n_tokens + params_base.checkpoint_min_step) {
                                break;
                            }
                        }

                        // process the last few tokens of the prompt separately in order to allow for a checkpoint to be created.
                        // create checkpoints that many tokens before the end of the prompt:
                        //  - 4 + n_ubatch
                        //  - 4
                        // ref: https://github.com/ggml-org/llama.cpp/pull/20288
                        if (do_checkpoint) {
                            static const int checkpoint_offsets[] = {4 + n_ubatch, 4};

                            bool should_break = false;
                            for (int offset : checkpoint_offsets) {
                                const int n_last = std::min(n_batch, offset);
                                if (slot.task->n_tokens() == slot.prompt.n_tokens() + n_last) {
                                    should_break = true;
                                    break;
                                }
                            }
                            if (should_break) {
                                break;
                            }

                        }
                    }

                    // the number of tokens added to the batch for the current slot
                    const auto n_tokens_cur = batch.size() - n_tokens_prev;

                    const auto n_tokens_start = slot.prompt.n_tokens() - n_tokens_cur;

                    const bool near_prompt_end = slot.task->n_tokens() < slot.prompt.n_tokens() + n_ubatch;

                    const bool is_user_start = spans.is_user_start(n_tokens_start);
                    const bool is_last_user_message = n_tokens_start == last_user_pos;

                    // entire prompt has been processed
                    if (slot.prompt.n_tokens() == slot.task->n_tokens()) {
                        if (batch.size() == 0) {
                            SLT_ERR(slot, "prompt ended with a media chunk - no text tokens for logits extraction, n_tokens = %d\n", slot.task->n_tokens());
                            send_error(slot,
                                "Prompt ended with a media chunk (image/audio). The chat template "
                                "must produce at least one text token after any media content for "
                                "the model to generate from.",
                                ERROR_TYPE_SERVER);
                            slot.release();
                            slot.prompt_clear();
                            return;
                        }

                        slot.state = SLOT_STATE_DONE_PROMPT;

                        GGML_ASSERT(batch.size() > 0);


                        // extract the logits only for the last token
                        batch.set_output(batch.size() - 1, true);

                        // and at the answer of each packed question
                        for (const int32_t pos : slot.task->decision.label_pos) {
                            batch.set_output(batch.size() - slot.task->n_tokens() + pos, true);
                        }

                        slot.stats.n_gen = 0;
                        slot.i_batch     = batch.size() - 1;

                        slot.init_sampler();
                    } else {
                        // skip ordinary mid-prompt checkpoints, unless the batch starts a user
                        // message or we are near the end of the prompt
                        if (!is_user_start && !near_prompt_end) {
                            do_checkpoint = false;

                        }
                    }

                    const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                    const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);

                    // nothing to checkpoint yet
                    // TODO: is this check needed?
                    if (do_checkpoint && pos_min < 0) {
                        do_checkpoint = false;
                    }

                    // do not checkpoint after mtmd chunks
                    do_checkpoint = do_checkpoint && !has_mtmd;

                    // no need to create checkpoints that are too close together, unless it's the last user message
                    do_checkpoint = do_checkpoint && (
                            slot.prompt.checkpoints.empty() ||
                            is_last_user_message || near_prompt_end ||
                            n_tokens_start > slot.prompt.checkpoints.back()->n_tokens + params_base.checkpoint_min_step);
                    SLT_DBG(slot, "main/do_checkpoint = %s, pos_min = %d, pos_max = %d\n", do_checkpoint ? "yes" : "no", pos_min, pos_max);

                    // note: we create the checkpoint before calling llama_decode(), so the current batch is not
                    //       yet processed and therefore it is not part of the checkpoint.
                    if (do_checkpoint) {
                        create_checkpoint(slot, n_tokens_cur, pos_min, pos_max);
                    }
                }

                if (!slot_batched) {
                    slot_batched = &slot;
                }
            });

        }
    }

    // see https://github.com/ggml-org/llama.cpp/pull/29969
    // TODO @ngxson : maybe remove this once we use "mixed" batch everywhere
    bool use_mixed_batch() const {
        return !llama_get_memory(ctx_tgt) || !llama_get_causal_attn(ctx_tgt);
    }

    // add the rest of the prompt to the batch, the mtmd chunks are added as embeddings next to the text tokens
    // the caller makes sure that it fits in the batch
    // returns false on error, the slot is then released
    bool add_prompt_mixed(server_slot & slot) {
        const auto & input_tokens = slot.task->tokens;
        const auto n_tokens_prev = batch.size();

        while (slot.prompt.n_tokens() < slot.task->n_tokens()) {
            const auto cur_token_idx = slot.prompt.n_tokens();
            const llama_token cur_tok = input_tokens[cur_token_idx];

            if (cur_tok != LLAMA_TOKEN_NULL) {
                const bool add_ok = batch.add(slot.id,
                    cur_tok,
                    /* pos       = */ slot.prompt.tokens.pos_next(),
                    /* output    = */ slot.need_embd(),
                    /* is_prompt = */ true);
                GGML_ASSERT(add_ok);
                slot.set_batch_decision(batch, cur_token_idx);
                slot.prompt.tokens.push_back(cur_tok);
                continue;
            }

            const auto & chunk = input_tokens.find_chunk(cur_token_idx);

            float * embd = slot.mbatch ? mtmd_batch_get_output_embd(slot.mbatch.get(), chunk.get()) : nullptr;
            if (!embd) {
                // encode on the worker thread, so we can still handle metrics tasks
                int32_t res = 0;
                queue_tasks.yield_to_queue([&]() {
                    res = encode_mtmd_chunk(slot, slot.mbatch, cur_token_idx);
                });
                embd = res == 0 ? mtmd_batch_get_output_embd(slot.mbatch.get(), chunk.get()) : nullptr;
            }

            const int32_t n_batch_before = batch.size();
            if (!embd || !add_mtmd_chunk(slot, chunk.get(), embd, batch)) {
                SLT_ERR(slot, "%s", "failed to process mtmd chunk\n");
                // the batch must not keep the entries of a released slot
                batch.truncate(n_tokens_prev);
                send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                slot.release();
                return false;
            }
            // lfm3-d1: a spoken question is in the attention scope of its question
            if (!slot.task->decision.attn_scope.empty()) {
                for (int32_t i = n_batch_before; i < batch.size(); i++) {
                    batch.set_attn_scope(i, slot.task->decision.attn_scope[cur_token_idx + i - n_batch_before]);
                }
            }

            slot.prompt.tokens.push_back_placeholder(chunk.get());
        }

        return true;
    }

    // the KV cache is full: pause the request that the scheduler picks so that the others can go on
    // the batch entries from `off` on are not decoded yet, the ones of the paused request are dropped
    // returns false when no request can be paused to make room
    bool preempt_slot(int32_t off) {
        GGML_ASSERT(off >= 0 && off < batch.size());

        // tokens of each slot in the batch that are not decoded yet
        std::vector<int32_t> n_undecoded;
        for (const auto & slot : slots) {
            n_undecoded.push_back((int32_t) std::count_if(batch.tokens.begin() + off, batch.tokens.end(), [&](const auto & t) { return t.id_slot == slot.id; }));
        }

        const int id_victim = slot_sched.select_preempt_victim(get_slot_infos(), batch.tokens[off].id_slot, n_undecoded);
        if (id_victim < 0) {
            return false;
        }

        server_slot * victim = get_slot_by_id(id_victim);

        // the entries of the victim that are not decoded yet and sit before batch index i
        const auto n_removed_before = [&](int32_t i) {
            return (int32_t) std::count_if(batch.tokens.begin() + off, batch.tokens.begin() + std::max(i, off),
                    [&](const auto & t) { return t.id_slot == victim->id; });
        };

        // fix the batch index of the other slots, then drop the entries of the victim
        victim->i_batch = -1;

        for (auto & slot : slots) {
            if (slot.i_batch >= 0) {
                slot.i_batch -= n_removed_before(slot.i_batch);
            }
            for (auto & i : slot.spec_i_batch) {
                i -= n_removed_before(i);
            }
        }

        const int32_t n_removed = n_removed_before(batch.size());
        batch.remove_slot(victim->id, off);

        victim->prompt.tokens.keep_first(victim->prompt.n_tokens() - n_removed);

        // the drafts were in the entries removed above, they are made again after resuming
        if (victim->can_speculate()) {
            victim->spec_draft.clear();
            victim->spec_draft_q.clear();
            victim->spec_tree.clear();
            victim->spec_i_batch.clear();
            victim->spec_ckpt.clear();
            victim->spec_is_replay = false;
        }

        if (victim->state != SLOT_STATE_PREEMPTED) {
            victim->preempt_tokens = victim->prompt.tokens.get_text_tokens();
            victim->preempt_checkpoints = std::move(victim->prompt.checkpoints);
            victim->preempt_state  = victim->state == SLOT_STATE_GENERATING ? SLOT_STATE_GENERATING : SLOT_STATE_PROCESSING_PROMPT;
        }

        metrics.n_kv_preempted++;
        metrics.n_kv_preempted_tokens += victim->prompt.n_tokens();

        // cells shared with another slot (see copy_prefix_to) stay with it, only the cells of this request are freed
        // prompt_clear() ends the sharing, the recompute fills cells of its own
        victim->prompt_clear();
        victim->state         = SLOT_STATE_PREEMPTED;
        victim->preempt_epoch = n_slot_release;

        return true;
    }

    // returns true = success ; false = retry with smaller batch size
    // throw std::runtime_error on fatal error
    bool decode(int32_t & n_batch, int32_t off) {
        SRV_DBG("n_batch (effective) = %d, off = %d\n", n_batch, off);

        metrics_pre_decode();

        if (batch.size() == 0) {
            SRV_WRN("%s", "no tokens to decode\n");

            if (++n_empty_consecutive > 3) {
                GGML_ABORT("fatal error - please provide logs and repro in %s\n", "https://github.com/ggml-org/llama.cpp/pull/20277");
            }

            return true; // nothing to decode
        } else {
            n_empty_consecutive = 0;
        }

        // TODO @ngxson : dft model may have different n_embd than the tgt model, so we check & reject if that's the case
        // this case is not currently used by any models, but may need to be supported in the future
        if (spec && batch.has_embd()) {
            if (llama_model_n_embd_inp(model_dft) != llama_model_n_embd_inp(model_tgt)) {
                SRV_ERR("%s", "unsupported batch.has_embd + spec case\n");
                throw std::runtime_error("unsupported batch.has_embd + spec case");
            }
        }

        bool has_output = false;
        for (int i = off; i < off + batch.view.size(); ++i) {
            has_output |= batch.tokens[i].output;
        }

        // Check if this sub-batch is a single-sequence DDTree or TiDAR verification batch
        server_slot * tree_slot = nullptr;
        if (slots.size() == 1 && !slots[0].spec_tree.empty() && !slots[0].spec_i_batch.empty() &&
                slots[0].spec_i_batch[0] == off &&
                batch.view.size() == (int32_t) slots[0].spec_tree.tokens.size()) {
            tree_slot = &slots[0];
            llama_set_spec_tree(ctx_tgt, tree_slot->spec_tree.parents.data(), (int32_t) tree_slot->spec_tree.parents.size());
        } else if (batch_tidar_slot != nullptr && off == 0 &&
                batch.view.size() == (int32_t) batch_tidar_slot->tidar_parents.size()) {
            llama_set_spec_tree(ctx_tgt, batch_tidar_slot->tidar_parents.data(), (int32_t) batch_tidar_slot->tidar_parents.size());
        } else {
            llama_set_spec_tree(ctx_tgt, nullptr, 0);
        }

        // yield to the queue, so we can still handle metrics tasks while decoding
        // note: the sync is done here too, so that the wait is also covered by the yield
        int ret = 0;
        queue_tasks.yield_to_queue([&]() {
            if (batch_zaya_sf_nv > 0) {
                llama_set_zaya_single_forward(ctx_tgt, (off == 0 && batch.view.size() == batch.size()) ? batch_zaya_sf_nv : 0);
            }
            ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.view.get());
            if (batch_zaya_sf_nv > 0) {
                llama_set_zaya_single_forward(ctx_tgt, 0);
            }
            if (ret == 0 && has_output) {
                llama_synchronize(ctx_tgt);
            }
        });

        if (ret != 0) {
            if (tree_slot || batch_tidar_slot != nullptr) {
                llama_set_spec_tree(ctx_tgt, nullptr, 0);
            }
            // a failing batch is retried in halves, so with a single token the one at `off` is the one that cannot
            // get a cell and no smaller batch can fit: make room by pausing a request.
            // A smaller batch splits the drafts of a slot, which is not supported, so with speculative decoding
            // a request is paused at the first failure
            // TODO: should a request be paused before n_batch is halved down to 1?
            if (ret == 1 && params_base.kv_unified_preempt && params_base.kv_unified && (n_batch == 1 || spec)) {
                // idle slots keep their cells until the next task, free them before pausing a running request
                if (try_clear_idle_slots() || preempt_slot(off)) {
                    return false; // retry, cells were freed
                }
            }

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

                // TODO: handle ret == 2 (abort) when we start aborting

                if (!err.empty()) {
                    SRV_ERR("%s off = %d, n_batch = %d, ret = %d\n", err.c_str(), off, n_batch, ret);

                    for (auto & slot : slots) {
                        if (slot.is_processing()) {
                            send_error(slot, err);
                            slot.release();

                            // note: it's complicated to keep track of how much of the current batch has been
                            //       processed before the error occurred, so we simply clear the entire context
                            slot.prompt_clear();
                        }
                    }

                    // stop, do not retry with smaller batch size
                    throw std::runtime_error(err);
                }
            }

            // retry with half the batch size to try to find a free slot in the KV cache
            if (!try_clear_idle_slots()) {
                n_batch /= 2;
            }

            SRV_WRN("failed to find free space in the KV cache, retrying with smaller batch size, off = %d, n_batch = %d, ret = %d\n", off, n_batch, ret);

            return false; // retry with the updated n_batch
        } else {
            // success, apply batch metrics
            metrics_post_decode(off, batch.view.size(), has_output);
        }

        // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
        //       for now, always re-evaluate for simplicity
        //       ref: https://github.com/ggml-org/llama.cpp/pull/22728#issuecomment-4400925384
        // for DDTree batches, post_decode injects only the accepted path rows via common_speculative_process_rows
        if (spec && batch_zaya_sf_nv == 0 && !tree_slot && batch_tidar_slot == nullptr) {
            bool ok = true;
            queue_tasks.yield_to_queue([&]() {
                ok = common_speculative_process(spec.get(), batch.view);
            });

            if (!ok) {
                SRV_ERR("%s", "failed to process speculative batch\n");

                // TODO: handle error
                throw std::runtime_error("failed to process speculative batch");
            }
        }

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
                    SLT_TRC(slot, " - copying state to child %d\n", child->id);

                    GGML_ASSERT(child->state == SLOT_STATE_WAIT_OTHER);
                    // children with their own prompt are started at the end of the shared prefix
                    GGML_ASSERT(slot.task->n_tokens_shared == 0);

                    if (!slot.copy_state_to(*child, params_base.tp_enabled())) {
                        send_error(*child, "failed to copy slot state", ERROR_TYPE_SERVER);
                        child->release();
                        continue;
                    }
                    child->state = SLOT_STATE_DONE_PROMPT;
                }
            }
        }

        return true;
    }

    void post_decode(int32_t n_batch_tokens, int32_t off) {
        // for checking if a given batch index is inside the current sub-batch
        auto is_inside_view = [&](int32_t idx) {
            return idx >= off && idx < off + n_batch_tokens;
        };

        // TODO @ngxson : it's tricky to make sub-batch compatible with common_sampler_sample_and_accept_n,
        // so for now we will throw an error in this case: https://github.com/ggml-org/llama.cpp/issues/24840
        iterate(slots, [&](server_slot & slot) {
            for (auto & i : slot.spec_i_batch) {
                if (!is_inside_view(i)) {
                    throw std::runtime_error(string_format("speculative batch index %d is not inside the current sub-batch [%d, %d)", i, off, off + n_batch_tokens));
                }
            }
        });

        auto accept_special_token = [&](server_slot & slot, llama_token token) {
            return params_base.special ||
                slot.task->params.sampling.preserved_tokens.find(token) != slot.task->params.sampling.preserved_tokens.end();
        };

        // Fast-forward deterministic JSON / tool-call boilerplate tokens into `slot.ff_batch_tokens`
        // so the next decode iteration evaluates them in a single batched forward pass.
        auto try_llg_jump_forward = [&](server_slot & slot) -> bool {
            if (slot.state != SLOT_STATE_GENERATING || !slot.task || !slot.smpl) {
                return true;
            }
            if (!common_sampler_is_jump_forward_enabled(slot.smpl.get())) {
                return true;
            }
            int32_t max_ff = std::min<int32_t>(32, slot.n_ctx - slot.prompt.n_tokens() - (int32_t) slot.ff_batch_tokens.size() - 3);
            if (slot.n_remaining() >= 0) {
                max_ff = std::min<int32_t>(max_ff, slot.n_remaining());
            }
            const int32_t per_slot_batch_cap = std::max<int32_t>(
                    0, (int32_t) llama_n_batch(ctx_tgt) / std::max<int32_t>(1, (int32_t) slots.size()) - 2);
            const int32_t ubatch_cap = std::max<int32_t>(0, (int32_t) llama_n_ubatch(ctx_tgt) - 2);
            max_ff = std::min<int32_t>({ max_ff, ubatch_cap, per_slot_batch_cap });
            if (max_ff <= 0) {
                return true;
            }

            const std::vector<llama_token> ff_toks = common_sampler_compute_ff_tokens(slot.smpl.get(), (size_t) max_ff);
            if (ff_toks.empty()) {
                return true;
            }

            // Queue current `slot.sampled` into `ff_batch_tokens` so it is evaluated before `ff_toks`
            slot.ff_jumps += 1;
            slot.ff_batch_tokens.push_back(slot.sampled);
            for (size_t fi = 0; fi < ff_toks.size(); ++fi) {
                const llama_token ftok = ff_toks[fi];
                common_sampler_accept(slot.smpl.get(), ftok, true);
                slot.stats.n_gen += 1;
                slot.ff_tokens_injected += 1;

                if (slot.suffix_tree) {
                    llama_suffix_tree_append(slot.suffix_tree.get(), LLAMA_SUFFIX_SRC_HISTORY, &ftok, 1);
                }
                if (spec) {
                    const llama_tokens one_tok = { ftok };
                    common_speculative_append_history(spec.get(), slot.id, one_tok);
                }

                completion_token_output ff_res;
                ff_res.tok          = ftok;
                ff_res.text_to_send = common_token_to_piece(slot.ctx_tgt, ftok, accept_special_token(slot, ftok));
                ff_res.prob         = 1.0f;

                if (!process_token(ff_res, slot)) {
                    slot.print_timings();
                    send_final_response(slot);
                    slot.release();
                    return false;
                }
                if (fi + 1 < ff_toks.size()) {
                    slot.ff_batch_tokens.push_back(ftok);
                }
            }
            return true;
        };

        struct pending_sample_item {
            server_slot * slot         = nullptr;
            int           tok_idx      = -1;
            const float * logits       = nullptr;
            llama_token   sampled      = LLAMA_TOKEN_NULL;
            bool          can_parallel = false;
            bool          pure_greedy  = false;
        };
        std::vector<pending_sample_item> pending_samples;
        pending_samples.reserve(slots.size());

        // Finalize any pending CLS-v2 CacheBlend suffix materialization once the full batch finishes
        // at the exact `cls_prefix_tokens` boundary (BEFORE user query tokens are decoded!).
        if (off + n_batch_tokens == batch.size()) {
            iterate(slots, [&](server_slot & slot) {
                if ((!slot.cls_pending_materialize && !slot.cls_pending_tombstones) ||
                    !slot.task || slot.task->params.cls_context_id.empty()) {
                    return;
                }
                const size_t want_n = slot.task->params.cls_prefix_tokens.size();
                if (want_n == 0 || (size_t) slot.prompt.n_tokens() != want_n) {
                    return;
                }
                const llama_pos mem_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);
                if (mem_pos_max + 1 < (llama_pos) want_n) {
                    return;
                }

                const std::string & want_cid = slot.task->params.cls_context_id;
                if (slot.cls_pending_materialize) {
                    llama_synchronize(ctx_tgt);
                    const size_t st_sz = llama_state_seq_get_size_ext(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
                    std::vector<uint8_t> gpu_state(st_sz);
                    const size_t n_got = st_sz > 0
                            ? llama_state_seq_get_data_ext(ctx_tgt, gpu_state.data(), st_sz, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE)
                            : 0;
                    if (st_sz > 0 && n_got == st_sz) {
                        auto & cls_mgr = llama_cls_context_manager::global(llama_fast_cache::global().kv_cache_dir());
                        const double mat_ms = slot.cls_materialize_start_us > 0
                                ? (ggml_time_us() - slot.cls_materialize_start_us) / 1000.0
                                : 0.0;
                        const uint32_t decoded_suffix = want_n > slot.cls_materialize_prefix_tokens
                                ? static_cast<uint32_t>(want_n - slot.cls_materialize_prefix_tokens)
                                : 0u;
                        std::string merr;
                        if (cls_mgr.cache_materialized_hot_state(
                                want_cid, gpu_state, static_cast<uint32_t>(want_n), decoded_suffix, mat_ms, merr)) {
                            SLT_INF(slot, "CLS-v2 CacheBlend materialized & cached: %s (reused=%zu tok, decoded=%u tok in %.1f ms, state=%.2f MiB)\n",
                                    want_cid.c_str(), slot.cls_materialize_prefix_tokens, decoded_suffix, mat_ms,
                                    (double) gpu_state.size() / (1024.0 * 1024.0));
                        } else {
                            SLT_WRN(slot, "CLS-v2 CacheBlend materialize cache save failed for %s: %s\n",
                                    want_cid.c_str(), merr.c_str());
                        }
                    } else {
                        SLT_WRN(slot, "CLS-v2 CacheBlend failed to capture GPU state for %s (got=%zu, want=%zu)\n",
                                want_cid.c_str(), n_got, st_sz);
                    }
                    slot.cls_pending_materialize = false;
                }

                slot.cls_context_id = want_cid;

                if (slot.cls_pending_tombstones) {
                    llama_memory_clear_pool_tombstones(llama_get_memory(ctx_tgt), slot.id);
                    if (!slot.task->params.cls_tombstoned_pools.empty()) {
                        llama_memory_tombstone_pools(llama_get_memory(ctx_tgt), slot.id,
                                                     slot.task->params.cls_tombstoned_pools.data(),
                                                     slot.task->params.cls_tombstoned_pools.size());
                    }
                    slot.cls_pending_tombstones = false;
                }
            });
        }

        iterate(slots, [&](server_slot & slot) {
            // optionally send prompt processing progress
            if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->params.stream && slot.task->params.return_progress) {
                    send_partial_response(slot, {}, true);
                }
            }

            if (!is_inside_view(slot.i_batch)) {
                // the required token not in this sub-batch, skip
                return;
            }

            if (slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->type == SERVER_TASK_TYPE_EMBEDDING) {
                    // prompt evaluated for embedding
                    send_embedding(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_RERANK) {
                    send_rerank(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_DECISION) {
                    send_decision(slot, batch.view, slot.i_batch - off);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                GGML_ASSERT(slot.task->need_sampling());

                // prompt evaluated for next-token prediction
                slot.state = SLOT_STATE_GENERATING;

                if (slot.can_speculate()) {
                    const auto prompt_toks = slot.prompt.tokens.get_text_tokens();
                    if (slot.suffix_tree) {
                        llama_suffix_tree_sync_source(
                                slot.suffix_tree.get(),
                                LLAMA_SUFFIX_SRC_PROMPT,
                                prompt_toks.data(),
                                prompt_toks.size());
                    }
                    if (spec) {
                        common_speculative_begin(spec.get(), slot.id, prompt_toks);
                    }
                    if (params_base.speculative.fly.enabled) {
                        if (!slot.spec_fly) {
                            slot.spec_fly = std::make_unique<common_fly_verifier>();
                            slot.spec_fly->init_from_vocab(llama_model_get_vocab(llama_get_model(slot.ctx_tgt)), params_base.speculative.fly);
                        } else {
                            slot.spec_fly->cfg = params_base.speculative.fly;
                            slot.spec_fly->reset_runtime();
                        }
                        for (llama_token pt : prompt_toks) {
                            slot.spec_fly->observe_committed(pt);
                        }
                    }
                    slot.spec_judi_cfg = common_speculative_judi_resolve_config(
                            params_base.speculative.judi, slot.task->params.sampling.temp);
                    if (llama_judi_is_active(&slot.spec_judi_cfg)) {
                        if (!slot.spec_judi) {
                            slot.spec_judi.reset(new llama_judi_state{});
                        }
                        llama_judi_state_reset(slot.spec_judi.get());
                    } else if (slot.spec_judi) {
                        llama_judi_state_reset(slot.spec_judi.get());
                    }
                }
            } else if (slot.state != SLOT_STATE_GENERATING) {
                return;
            }

            if (slot.can_speculate() && (!slot.spec_draft.empty() || !slot.spec_tree.empty())) {
                return; // sample using speculative decoding
            }

            pending_samples.push_back({ &slot, slot.i_batch - off, nullptr, LLAMA_TOKEN_NULL, false, false });
        });

        // Parallel multi-slot sampling across reusable C++17 threadpool when >= 4 slots decode concurrently.
        if (!pending_samples.empty()) {
            const int32_t n_batch_slots_step = (int32_t) pending_samples.size();
            const int32_t n_vocab_tgt        = llama_vocab_n_tokens(vocab);

            // Synchronize GPU compute ONCE on main thread before any worker reads host logits.
            llama_synchronize(ctx_tgt);

            const int64_t t_samp_start = ggml_time_us();

            if (pending_samples.size() >= 4 && n_vocab_tgt > 0) {
                std::vector<size_t> par_indices;
                par_indices.reserve(pending_samples.size());
                for (size_t pi = 0; pi < pending_samples.size(); ++pi) {
                    auto & item = pending_samples[pi];
                    const auto & sp = item.slot->task->params.sampling;
                    const llama_token backend_id = llama_get_sampled_token_ith(item.slot->ctx_tgt, item.tok_idx);
                    if (backend_id != LLAMA_TOKEN_NULL && sp.n_probs == 0) {
                        item.sampled = backend_id;
                        continue;
                    }
                    const bool has_grammar = !common_grammar_value(sp.grammar).empty();
                    const bool needs_post_probs = (sp.n_probs > 0 && item.slot->task->params.post_sampling_probs);
                    if (backend_id == LLAMA_TOKEN_NULL && !has_grammar && !sp.reasoning_control && !needs_post_probs) {
                        const float * sampled_logits = llama_get_sampled_logits_ith(item.slot->ctx_tgt, item.tok_idx);
                        const float * sampled_probs  = llama_get_sampled_probs_ith(item.slot->ctx_tgt, item.tok_idx);
                        if (sampled_logits != nullptr || sampled_probs != nullptr) {
                            // Batched 2D GPU top-K prefiltered candidates: finish the CPU sampler
                            // chain directly over the compact K_max candidates without reading full logits.
                            if (sp.n_probs == 0) {
                                const uint32_t n_cand = sampled_probs
                                    ? llama_get_sampled_probs_count_ith(item.slot->ctx_tgt, item.tok_idx)
                                    : llama_get_sampled_logits_count_ith(item.slot->ctx_tgt, item.tok_idx);
                                const llama_token * sampled_ids = llama_get_sampled_candidates_ith(item.slot->ctx_tgt, item.tok_idx);
                                if (n_cand > 0 && sampled_ids != nullptr) {
                                    auto & buf = item.slot->sample_cur_buf;
                                    buf.resize(n_cand);
                                    for (uint32_t ci = 0; ci < n_cand; ++ci) {
                                        buf[ci] = llama_token_data{
                                            sampled_ids[ci],
                                            sampled_logits ? sampled_logits[ci] : 0.0f,
                                            sampled_probs  ? sampled_probs[ci]  : 0.0f,
                                        };
                                    }
                                    llama_token_data_array cur_p = { buf.data(), buf.size(), -1, false };
                                    llama_sampler_apply(common_sampler_get(item.slot->smpl.get()), &cur_p);
                                    GGML_ASSERT(cur_p.selected >= 0 && (size_t) cur_p.selected < cur_p.size);
                                    item.sampled = cur_p.data[cur_p.selected].id;
                                }
                            }
                            continue;
                        }
                        item.logits = llama_get_logits_ith(item.slot->ctx_tgt, item.tok_idx);
                        if (item.logits != nullptr) {
                            item.can_parallel = true;
                            item.pure_greedy  = server_sampling_is_pure_greedy(sp);
                            par_indices.push_back(pi);
                        }
                    }
                }

                if (par_indices.size() >= 4) {
                    sample_pool.parallel_for(par_indices.size(), [&](size_t work_i) {
                        auto & item = pending_samples[par_indices[work_i]];
                        item.sampled = server_sample_logits_direct(
                                item.slot->smpl.get(),
                                item.logits,
                                n_vocab_tgt,
                                item.pure_greedy,
                                item.slot->sample_cur_buf);
                    });
                }
            }

            // Fallback serial sample for < 4 parallelizable slots or slots with grammar/reasoning_control/post_probs
            for (auto & item : pending_samples) {
                if (item.sampled == LLAMA_TOKEN_NULL) {
                    item.sampled = common_sampler_sample(item.slot->smpl.get(), item.slot->ctx_tgt, item.tok_idx);
                }
            }

            const int64_t t_samp_us = ggml_time_us() - t_samp_start;
            t_sampl += t_samp_us;
            n_sampl += (int64_t) pending_samples.size();

            // Post-sample commit on main thread in deterministic slot order
            const int64_t t_now = ggml_time_us();
            for (auto & item : pending_samples) {
                server_slot & slot    = *item.slot;
                const int     tok_idx = item.tok_idx;
                const llama_token id  = item.sampled;

                slot.n_batch_slots_max = std::max<int32_t>(slot.n_batch_slots_max, n_batch_slots_step);
                slot.t_sampling_us    += t_samp_us;

                slot.i_batch = -1;

                common_sampler_accept(slot.smpl.get(), id, true);

                if (slot.zaya_sf_bs1_step) {
                    slot.zaya_sf_bs1_step = false;
                    if (slot.zaya_bs1_steps >= 2) {
                        const double step_tps = 1e6 / (double) std::max<int64_t>(1, t_now - t_zaya_step_start);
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
                        }
                    }
                }
                if (slot.zaya_sf_n_canvas > 0) {
                    const int32_t sf_nv = slot.zaya_sf_n_verify;
                    const int32_t sf_nc = slot.zaya_sf_n_canvas;
                    const int32_t sf_k  = slot.zaya_sf_draft_len;
                    slot.zaya_sf_n_verify = 0;
                    slot.zaya_sf_n_canvas = 0;
                    slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1);
                    slot.zaya_sf_pending_draft = common_speculative_zaya_sf_draft_from_canvas(
                        spec.get(), slot.task->params.speculative, sf_nv, sf_nc, 0, id, sf_k, slot.id);
                }
                if (slot.tidar_n_verify > 0) {
                    const int32_t   t_nv = slot.tidar_n_verify;
                    const llama_pos t_p0 = slot.tidar_pos0;
                    auto t_blocks = std::move(slot.tidar_blocks);
                    slot.tidar_n_verify = 0;
                    slot.tidar_parents.clear();
                    slot.tidar_blocks.clear();
                    const int32_t keep_node = slot.tidar_verify_rows.empty() ? 0 : slot.tidar_verify_rows[0];
                    slot.tidar_verify_rows.clear();
                    const bool ok_c = llama_commit_spec_tree(slot.ctx_tgt, slot.id, &keep_node, 1, t_p0);
                    GGML_ASSERT(ok_c && "llama_commit_spec_tree (tidar V=1) failed");
                    slot.tidar_pending_draft = common_speculative_tidar_extract_draft(
                            spec.get(), params_base.speculative, t_nv, 0, id, t_blocks, slot.id);
                }

                slot.stats.n_gen += 1;

                if (slot.stats.n_gen == 1) {
                    slot.stats.update_prompt_last();
                    slot.t_print_last = t_now;
                    slot.n_gen_last = 0;
                }

                slot.stats.update_gen_last();

                completion_token_output result;
                result.tok          = id;
                result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
                result.prob         = 1.0f; // TODO: set it here instead of doing inside populate_token_probs

                if (slot.task->params.sampling.n_probs > 0) {
                    populate_token_probs(slot, result, slot.task->params.post_sampling_probs, params_base.special, tok_idx);
                }

                if (!process_token(result, slot)) {
                    // release slot because of stop condition
                    slot.print_timings();
                    send_final_response(slot);
                    slot.release();

                    continue;
                }

                if (slot.suffix_tree) {
                    llama_suffix_tree_append(slot.suffix_tree.get(), LLAMA_SUFFIX_SRC_HISTORY, &id, 1);
                }
                if (!try_llg_jump_forward(slot)) {
                    continue;
                }

                slot.print_timings_tg();
            }
        }

        // speculative decoding - main model sample and accept
        iterate(slots, [&](server_slot & slot) {
            if (slot.state == SLOT_STATE_GENERATING && slot.can_speculate() &&
                    !slot.spec_tree.empty() && !slot.spec_i_batch.empty()) {
                auto spec_i_batch = std::move(slot.spec_i_batch);
                const auto tree   = std::move(slot.spec_tree);
                slot.spec_tree.clear();

                const size_t n_tree = tree.tokens.size();
                GGML_ASSERT(n_tree >= 2 && spec_i_batch.size() == n_tree);

                std::vector<int32_t>     path_nodes = { 0 };
                std::vector<llama_token> ids;
                int32_t cur = 0;

                const float judge_eps   = params_base.speculative.judge_eps;
                const float judge_min_p = params_base.speculative.judge_min_p;
                const float judge_min_h = params_base.speculative.judge_min_entropy;
                const bool  use_judge   = (judge_eps > 0.0f && slot.task->params.sampling.temp <= 0.0f);
                const bool  track_exit_h = (params_base.inkling_exit_entropy > 0.0f && slots.size() == 1);
                const bool  has_grammar = common_sampler_has_grammar(slot.smpl.get());
                common_fly_verifier * fly = (params_base.speculative.fly.enabled && slot.spec_fly && !has_grammar)
                    ? slot.spec_fly.get()
                    : nullptr;
                llama_judi_state * judi = (!fly && !has_grammar && slot.spec_judi && llama_judi_is_active(&slot.spec_judi_cfg))
                    ? slot.spec_judi.get()
                    : nullptr;
                const int32_t n_vocab_j = (use_judge || judi != nullptr || track_exit_h)
                    ? llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(slot.ctx_tgt)))
                    : 0;

                // Optional monotonic entropy-gated early-exit (3 -> 2 -> 1 passes, KV-cache exact)
                if (track_exit_h && n_vocab_j > 0) {
                    const int32_t i_root = spec_i_batch[0] - off;
                    const float * lg0 = llama_get_logits_ith(slot.ctx_tgt, i_root);
                    if (lg0 != nullptr) {
                        float mx = lg0[0];
                        for (int32_t v = 1; v < n_vocab_j; ++v) {
                            if (lg0[v] > mx) mx = lg0[v];
                        }
                        double sum_e = 0.0, sum_xe = 0.0;
                        for (int32_t v = 0; v < n_vocab_j; ++v) {
                            const float d = lg0[v] - mx;
                            if (d > -18.0f) {
                                const double e = std::exp((double) d);
                                sum_e  += e;
                                sum_xe += (double) d * e;
                            }
                        }
                        const float h_cur = (float) (std::log(std::max(1e-30, sum_e)) - sum_xe / std::max(1e-30, sum_e));
                        slot.inkling_h_ema = (slot.inkling_h_ema < 0.0f) ? h_cur : (0.85f * slot.inkling_h_ema + 0.15f * h_cur);
                        slot.inkling_h_steps++;
                        const int32_t cur_p = slot.inkling_passes_cur > 0 ? slot.inkling_passes_cur : 3;
                        if (slot.stats.n_gen >= 16 && cur_p > 2 && slot.inkling_h_ema <= params_base.inkling_exit_entropy) {
                            slot.inkling_passes_cur = 2;
                            llama_set_inkling_max_passes(ctx_tgt, 2);
                            SLT_INF(slot, "inkling early-exit: H_ema=%.3f <= %.3f -> max_passes=2\n", slot.inkling_h_ema, params_base.inkling_exit_entropy);
                        } else if (slot.stats.n_gen >= 32 && cur_p > 1 && slot.inkling_h_ema <= 0.65f * params_base.inkling_exit_entropy) {
                            slot.inkling_passes_cur = 1;
                            llama_set_inkling_max_passes(ctx_tgt, 1);
                            SLT_INF(slot, "inkling early-exit: H_ema=%.3f <= %.3f -> max_passes=1\n", slot.inkling_h_ema, 0.65f * params_base.inkling_exit_entropy);
                        }
                    }
                }

                if (fly) {
                    const llama_vocab * vocab   = llama_model_get_vocab(llama_get_model(slot.ctx_tgt));
                    const int32_t       n_vocab = llama_vocab_n_tokens(vocab);
                    const float         eval_t  = slot.task->params.sampling.temp;

                    common_fly_round_state rs;
                    common_sampler_ptr smpl_confirm_ckpt;

                    while (true) {
                        const int32_t row_cur = spec_i_batch[cur] - off;
                        const llama_token tok = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, row_cur, true);

                        int32_t next_node = -1;
                        if (!llama_vocab_is_eog(vocab, tok)) {
                            for (size_t c = (size_t) cur + 1; c < n_tree; ++c) {
                                if (tree.parents[c] == cur && tree.tokens[c] == tok) {
                                    next_node = (int32_t) c;
                                    break;
                                }
                            }
                        }
                        if (next_node >= 0) {
                            common_sampler_accept(slot.smpl.get(), tok, true);
                            ids.push_back(tok);
                            fly->on_exact_match(rs, (int32_t) ids.size());
                            smpl_confirm_ckpt.reset();
                            path_nodes.push_back(next_node);
                            cur = next_node;
                            continue;
                        }

                        // Exact miss: scan child branches under `cur` for highest-probability FLy-eligible child
                        const float * logits = llama_get_logits_ith(slot.ctx_tgt, row_cur);
                        int32_t best_fly_child = -1;
                        float   best_fly_p     = -1.0f;
                        float   best_fly_kl    = 0.0f;
                        if (logits != nullptr && !fly->is_strict_region()) {
                            const common_fly_dist dist = common_fly_verifier::compute_top64_dist(logits, n_vocab, eval_t);
                            for (size_t c = (size_t) cur + 1; c < n_tree; ++c) {
                                if (tree.parents[c] != cur) {
                                    continue;
                                }
                                float d_kl = 0.0f, p_d = 0.0f;
                                if (fly->can_accept_relaxed(dist, logits, n_vocab, tok, tree.tokens[c], rs, &d_kl, &p_d)) {
                                    if (p_d > best_fly_p) {
                                        best_fly_p     = p_d;
                                        best_fly_kl    = d_kl;
                                        best_fly_child = (int32_t) c;
                                    }
                                }
                            }
                        }

                        if (best_fly_child >= 0) {
                            if (!rs.has_pending()) {
                                smpl_confirm_ckpt.reset(common_sampler_clone(slot.smpl.get()));
                            }
                            fly->on_tentative_fly(rs, best_fly_kl, tok);
                            const llama_token ctok = tree.tokens[(size_t) best_fly_child];
                            common_sampler_accept(slot.smpl.get(), ctok, true);
                            ids.push_back(ctok);
                            path_nodes.push_back(best_fly_child);
                            cur = best_fly_child;
                            continue;
                        }

                        const llama_token rollback_tok = rs.rollback_tok;
                        const int32_t     last_exact   = rs.last_exact_len;
                        if (fly->finalize_round(rs)) {
                            const size_t n_rewind = ids.size() > (size_t) last_exact ? (ids.size() - (size_t) last_exact) : 0;
                            ids.resize((size_t) last_exact);
                            path_nodes.resize((size_t) last_exact + 1);
                            if (n_rewind > 0 && common_sampler_is_rollback_enabled(slot.smpl.get()) &&
                                common_sampler_rollback(slot.smpl.get(), n_rewind)) {
                                if (smpl_confirm_ckpt) {
                                    common_sampler_restore_non_grammar(smpl_confirm_ckpt.get(), slot.smpl.get());
                                }
                            } else if (smpl_confirm_ckpt) {
                                common_sampler_copy(smpl_confirm_ckpt.get(), slot.smpl.get());
                            }
                            common_sampler_accept(slot.smpl.get(), rollback_tok, true);
                            ids.push_back(rollback_tok);
                        } else {
                            common_sampler_accept(slot.smpl.get(), tok, true);
                            ids.push_back(tok);
                        }
                        break;
                    }

                    for (llama_token committed : ids) {
                        fly->observe_committed(committed);
                    }
                } else {
                    while (true) {
                        const int32_t i_tok = spec_i_batch[cur] - off;
                        llama_token tok = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, i_tok, true);

                        int32_t next_node = -1;
                        for (size_t c = (size_t) cur + 1; c < n_tree; ++c) {
                            if (tree.parents[c] == cur && tree.tokens[c] == tok) {
                                next_node = (int32_t) c;
                                break;
                            }
                        }

                        if (judi != nullptr) {
                            if (next_node >= 0) {
                                judi->n_exact_accepted++;
                                judi->cur_streak = 0;
                            } else if (n_vocab_j > 0) {
                                const float * logits = llama_get_logits_ith(slot.ctx_tgt, i_tok);
                                const int32_t best_c = common_speculative_judi_select_tree_child(
                                        tree, cur, logits, n_vocab_j, slot.spec_judi_cfg, *judi);
                                if (best_c >= 0) {
                                    tok       = tree.tokens[(size_t) best_c];
                                    next_node = best_c;
                                }
                            }
                        }

                        // Judge Decoding (Bachmann et al., 2025) + FLy Entropy Gate (ICLR 2026):
                        // if exact greedy token missed, accept highest-logit child c when
                        // max_logit - logits[c] <= judge_eps, P_tgt(c) >= judge_min_p, and H(P_tgt) >= judge_min_h.
                        if (next_node < 0 && judi == nullptr && use_judge && n_vocab_j > 0) {
                            const float * logits = llama_get_logits_ith(slot.ctx_tgt, i_tok);
                            if (logits != nullptr && tok >= 0 && tok < n_vocab_j) {
                                const float max_lg = logits[tok];
                                int32_t best_c  = -1;
                                float   best_lg = -1e30f;
                                for (size_t c = (size_t) cur + 1; c < n_tree; ++c) {
                                    if (tree.parents[c] == cur) {
                                        const llama_token ct = tree.tokens[c];
                                        if (ct >= 0 && ct < n_vocab_j && logits[ct] > best_lg) {
                                            best_lg = logits[ct];
                                            best_c  = (int32_t) c;
                                        }
                                    }
                                }
                                if (best_c >= 0 && (max_lg - best_lg) <= judge_eps) {
                                    bool pass_gate = true;
                                    if (judge_min_p > 0.0f || judge_min_h > 0.0f) {
                                        double sum_e  = 0.0;
                                        double sum_xe = 0.0;
                                        for (int32_t v = 0; v < n_vocab_j; ++v) {
                                            const float d = logits[v] - max_lg;
                                            if (d > -18.0f) {
                                                const double e = std::exp((double) d);
                                                sum_e  += e;
                                                sum_xe += (double) d * e;
                                            }
                                        }
                                        const double inv_s = 1.0 / std::max(1e-30, sum_e);
                                        if (judge_min_p > 0.0f) {
                                            const double p_c = std::exp((double) (best_lg - max_lg)) * inv_s;
                                            if (p_c < (double) judge_min_p) pass_gate = false;
                                        }
                                        if (pass_gate && judge_min_h > 0.0f) {
                                            const double entropy = std::log(std::max(1e-30, sum_e)) - sum_xe * inv_s;
                                            if (entropy < (double) judge_min_h) pass_gate = false;
                                        }
                                    }
                                    if (pass_gate) {
                                        tok       = tree.tokens[(size_t) best_c];
                                        next_node = best_c;
                                    }
                                }
                            }
                        }

                        common_sampler_accept(slot.smpl.get(), tok, true);
                        ids.push_back(tok);

                        if (next_node < 0) {
                            break;
                        }
                        path_nodes.push_back(next_node);
                        cur = next_node;
                    }
                }

                const llama_pos pos_start = slot.spec_tree_pos0;
                const bool ok_commit = llama_commit_spec_tree(
                        slot.ctx_tgt, slot.id, path_nodes.data(), (int32_t) path_nodes.size(), pos_start);
                GGML_ASSERT(ok_commit && "llama_commit_spec_tree failed");

                if (spec) {
                    std::vector<int32_t>   acc_rows;
                    std::vector<llama_pos> acc_pos;
                    acc_rows.reserve(path_nodes.size());
                    acc_pos.reserve(path_nodes.size());
                    for (size_t k = 0; k < path_nodes.size(); ++k) {
                        acc_rows.push_back(spec_i_batch[path_nodes[k]] - off);
                        acc_pos.push_back(pos_start + (llama_pos) k);
                    }
                    const bool ok_inj = common_speculative_process_rows(spec.get(), slot.id, acc_rows, acc_pos);
                    GGML_ASSERT(ok_inj && "common_speculative_process_rows failed");

                    if (params_base.speculative.draft.dflow_enabled && params_base.speculative.draft.dflow_max_rows > 0) {
                        common_speculative_dflow_relay relay;
                        relay.pos_next = pos_start + (llama_pos) path_nodes.size();
                        relay.rows     = common_speculative_select_dflow_rows(
                                tree, path_nodes, spec_i_batch, off, params_base.speculative.draft.dflow_max_rows);
                        if (!relay.rows.empty()) {
                            common_speculative_relay_rejected(spec.get(), slot.id, relay);
                        }
                    }
                }

                const size_t n_accepted = ids.size() - 1;
                if (trace > 0) {
                    SLT_INF(slot, "accepted %2zu/%2zu draft tree nodes\n", n_accepted, n_tree - 1);
                }

                common_speculative_accept(spec.get(), slot.id, (uint16_t) n_accepted);

                slot.stats.update_gen_last();
                slot.stats.n_draft_accepted += n_accepted;
                slot.stats.n_draft_verif_steps += 1;

                auto & n_accepted_per_pos = slot.n_accepted_per_pos;
                if (n_accepted_per_pos.size() < n_accepted) {
                    n_accepted_per_pos.resize(std::max<size_t>(n_accepted, (size_t) common_speculative_n_max(spec.get())), 0);
                }
                for (size_t i = 0; i < n_accepted && i < n_accepted_per_pos.size(); ++i) {
                    n_accepted_per_pos[i]++;
                }

                // Commit root + accepted draft tokens into prompt; bonus token becomes next root
                slot.prompt.tokens.push_back(tree.tokens[0]);
                if (ids.size() > 1) {
                    slot.prompt.tokens.insert({ ids.begin(), ids.end() - 1 });
                }
                slot.sampled = ids.back();

                for (size_t i = 0; i < ids.size(); ++i) {
                    completion_token_output result;
                    result.tok          = ids[i];
                    result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
                    result.prob         = 1.0f;

                    if (slot.task->params.sampling.n_probs > 0 && !slot.task->params.post_sampling_probs) {
                        populate_token_probs(slot, result, false, params_base.special, spec_i_batch[path_nodes[i]] - off);
                    }

                    slot.stats.n_gen += 1;
                    if (!process_token(result, slot)) {
                        slot.print_timings();
                        send_final_response(slot);
                        slot.release();
                        return;
                    }
                }

                slot.print_timings_tg();
                return;
            }

            if (slot.state != SLOT_STATE_GENERATING || !slot.can_speculate() ||
                    slot.spec_draft.empty() || slot.spec_i_batch.empty()) {
                return;
            }

            // save the original draft size
            const size_t n_draft = slot.spec_draft.size();

            GGML_ASSERT(n_draft > 0);

            // batch indices of the draft tokens, used to get the token probabilities below
            auto spec_i_batch = std::move(slot.spec_i_batch);

            // verify and try to accept the draft
            {
                // the recurrent snapshots are only guaranteed for batches of up to max(n_rs_seq, spec_rollback_max) + 1 tokens, so a longer draft uses its checkpoint
                const int32_t rb_max = std::max<int32_t>(
                        (int32_t) llama_n_rs_seq(ctx_tgt),
                        llama_memory_spec_rollback_max(llama_get_memory(ctx_tgt)));
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO ||
                    (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && (int32_t) n_draft > rb_max);

                // Only snapshot the sampler upfront when target checkpoint-restore may actually be needed
                common_sampler_ptr smpl_save(use_ckpt_tgt ? common_sampler_clone(slot.smpl.get()) : nullptr);

                GGML_ASSERT(spec_i_batch.size() == n_draft + 1);
                GGML_ASSERT(slot.spec_draft_q.empty() || (slot.spec_draft_q.size() == slot.spec_draft.size()));
                static const std::vector<double> k_empty_synth_probs;
                const auto & synth_probs = spec ? common_speculative_get_synth_probs(spec.get()) : k_empty_synth_probs;

                // drafters that fill no distribution fall back here; OpenAI prediction FastApply is strictly lossless
                const bool use_rejection = slot.use_spec_rejection() && !slot.spec_draft_q.empty();
                const bool strict_lossless_pred = slot.spec_draft_from_prediction;

                std::vector<llama_token> accepted;
                if (!synth_probs.empty() && !strict_lossless_pred) {
                    // synthetic acceptance replaces verification entirely, so it comes first
                    accepted = server_sample_and_accept_synth(
                            slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft,
                            synth_probs, slot.spec_synth_rng, slot.spec_is_replay);
                } else if (slot.spec_is_replay) {
                    accepted = server_accept_replay(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
                } else if (use_rejection) {
                    accepted = common_sampler_sample_and_accept_n_rejection(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, slot.spec_draft_q);
                } else if (!strict_lossless_pred && params_base.speculative.fly.enabled && slot.spec_fly) {
                    std::vector<int> fly_idxs(spec_i_batch.size());
                    for (size_t k = 0; k < spec_i_batch.size(); ++k) {
                        fly_idxs[k] = spec_i_batch[k] - off;
                    }
                    accepted = common_sampler_sample_and_accept_n_fly(
                            slot.smpl.get(), slot.ctx_tgt, fly_idxs, slot.spec_draft,
                            slot.spec_fly.get(), slot.task->params.sampling.temp);
                } else if (!strict_lossless_pred && slot.spec_judi && llama_judi_is_active(&slot.spec_judi_cfg) && !common_sampler_has_grammar(slot.smpl.get())) {
                    const int32_t n_vocab_j = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(slot.ctx_tgt)));
                    accepted.reserve(slot.spec_draft.size() + 1);
                    for (size_t i = 0; i < spec_i_batch.size(); ++i) {
                        const int32_t i_tok = spec_i_batch[i] - off;
                        llama_token tok = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, i_tok, true);
                        bool matched = false;
                        if (i < slot.spec_draft.size()) {
                            const llama_token dt = slot.spec_draft[i];
                            const float * logits = (dt == tok) ? nullptr : llama_get_logits_ith(slot.ctx_tgt, i_tok);
                            if (common_speculative_judi_verify_token(logits, n_vocab_j, tok, dt, slot.spec_judi_cfg, *slot.spec_judi)) {
                                tok     = dt;
                                matched = true;
                            }
                        } else {
                            slot.spec_judi->cur_streak = 0;
                        }
                        common_sampler_accept(slot.smpl.get(), tok, true);
                        accepted.push_back(tok);
                        if (!matched) {
                            break;
                        }
                    }
                } else if (!strict_lossless_pred && params_base.speculative.judge_eps > 0.0f && slot.task->params.sampling.temp <= 0.0f) {
                    // Linear Judge Decoding (Bachmann et al., 2025) + FLy Entropy Gate (ICLR 2026)
                    const float judge_eps   = params_base.speculative.judge_eps;
                    const float judge_min_p = params_base.speculative.judge_min_p;
                    const float judge_min_h = params_base.speculative.judge_min_entropy;
                    const int32_t n_vocab_j = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(slot.ctx_tgt)));
                    accepted.reserve(slot.spec_draft.size() + 1);
                    for (size_t i = 0; i < spec_i_batch.size(); ++i) {
                        const int32_t i_tok = spec_i_batch[i];
                        llama_token tok = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, i_tok, true);
                        bool matched = (i < slot.spec_draft.size() && tok == slot.spec_draft[i]);
                        if (!matched && i < slot.spec_draft.size()) {
                            const llama_token dt = slot.spec_draft[i];
                            const float * logits = llama_get_logits_ith(slot.ctx_tgt, i_tok);
                            if (logits != nullptr && tok >= 0 && tok < n_vocab_j && dt >= 0 && dt < n_vocab_j) {
                                const float max_lg = logits[tok];
                                const float d_lg   = logits[dt];
                                if ((max_lg - d_lg) <= judge_eps) {
                                    bool pass_gate = true;
                                    if (judge_min_p > 0.0f || judge_min_h > 0.0f) {
                                        double sum_e  = 0.0;
                                        double sum_xe = 0.0;
                                        for (int32_t v = 0; v < n_vocab_j; ++v) {
                                            const float d = logits[v] - max_lg;
                                            if (d > -18.0f) {
                                                const double e = std::exp((double) d);
                                                sum_e  += e;
                                                sum_xe += (double) d * e;
                                            }
                                        }
                                        const double inv_s = 1.0 / std::max(1e-30, sum_e);
                                        if (judge_min_p > 0.0f) {
                                            const double p_d = std::exp((double) (d_lg - max_lg)) * inv_s;
                                            if (p_d < (double) judge_min_p) pass_gate = false;
                                        }
                                        if (pass_gate && judge_min_h > 0.0f) {
                                            const double entropy = std::log(std::max(1e-30, sum_e)) - sum_xe * inv_s;
                                            if (entropy < (double) judge_min_h) pass_gate = false;
                                        }
                                    }
                                    if (pass_gate) {
                                        tok     = dt;
                                        matched = true;
                                    }
                                }
                            }
                        }
                        common_sampler_accept(slot.smpl.get(), tok, true);
                        accepted.push_back(tok);
                        if (!matched) {
                            break;
                        }
                    }
                } else {
                    accepted = common_sampler_sample_and_accept_n(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
                }

                GGML_ASSERT(accepted.size() >= 1);

                const uint32_t n_rollback = slot.spec_draft.size() + 1 - accepted.size();

                // check for partial draft acceptance
                if (n_rollback > 0) {
                    if (use_ckpt_tgt) {
                        if (trace > 0) {
                            SLT_INF(slot, "accepted %2zu/%2zu draft tokens (restore checkpoint)\n", accepted.size() - 1, slot.spec_draft.size());
                        }

                        // Rewind grammar/PDA state cleanly via O(1) rollback before restoring chain/rbudget/rng checkpoint
                        const size_t n_rewind = accepted.size();
                        if (common_sampler_is_rollback_enabled(slot.smpl.get()) &&
                            common_sampler_rollback(slot.smpl.get(), n_rewind)) {
                            if (smpl_save) {
                                common_sampler_restore_non_grammar(smpl_save.get(), slot.smpl.get());
                            }
                        } else if (smpl_save) {
                            common_sampler_copy(smpl_save.get(), slot.smpl.get());
                        }

                        // Observe exact pre-replay acceptance on suffix tree & SP-MoE controller so
                        // DeltaNet checkpoint rollbacks keep cursor alignment & adaptive window exact.
                        if (slot.suffix_draft_active && slot.suffix_tree) {
                            llama_suffix_tree_observe(slot.suffix_tree.get(), &slot.suffix_last_match, (int32_t) (accepted.size() - 1));
                            if (spmoe_ctrl) {
                                llama_spmoe_observe_step(spmoe_ctrl.get(), (int32_t) n_draft, (int32_t) (accepted.size() - 1), 0.0f);
                            }
                            slot.suffix_draft_active = false;
                        }
                        if (slot.spec_draft_from_prediction) {
                            slot.pred_replay_orig_draft = n_draft;
                        }

                        // partial acceptance is not supported by the context -> truncate the draft and restore the state
                        slot.spec_is_replay = true;
                        slot.spec_draft = std::move(accepted);

                        const auto & ckpt = slot.spec_ckpt;

                        SLT_DBG(slot, "restoring speculative checkpoint (pos_min = %d, pos_max = %d, size = %zu)\n", ckpt.pos_min, ckpt.pos_max, ckpt.size());

                        const llama_state_seq_flags ckpt_flags = slot.spec_ckpt_full_flags
                                ? LLAMA_STATE_SEQ_FLAGS_NONE
                                : LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
                        GGML_ASSERT(ckpt.load_tgt(slot.ctx_tgt, slot.id, ckpt_flags));

                        if (slot.ctx_dft) {
                            GGML_ASSERT(ckpt.load_dft(slot.ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                        }

                        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
                            slot.mem.seq_rm(slot.id, ckpt.pos_max + 1, -1);
                        } else {
                            llama_memory_seq_rm(llama_get_memory(slot.ctx_tgt), slot.id, ckpt.pos_max + 1, -1);
                        }

                        slot.prompt.tokens.keep_first(ckpt.n_tokens);

                        return;
                    }
                }

                if (trace > 0) {
                    SLT_INF(slot, "accepted %2zu/%2zu draft tokens\n", accepted.size() - 1, n_draft);
                }

                const bool was_slot_suffix_draft = slot.suffix_draft_active;
                if (spec && !was_slot_suffix_draft && !slot.spec_draft_from_prediction) {
                    common_speculative_accept(spec.get(), slot.id, accepted.size() - 1);
                }
                if (slot.suffix_draft_active && slot.suffix_tree) {
                    llama_suffix_tree_observe(slot.suffix_tree.get(), &slot.suffix_last_match, (int32_t) (accepted.size() - 1));
                    if (spmoe_ctrl) {
                        llama_spmoe_observe_step(spmoe_ctrl.get(), (int32_t) n_draft, (int32_t) (accepted.size() - 1), 0.0f);
                    }
                    slot.suffix_draft_active = false;
                }

                slot.spec_draft = std::move(accepted);
            }

            const auto ids = std::move(slot.spec_draft);

            size_t n_accepted = ids.size() - 1;
            if (slot.spec_is_replay && n_accepted > 0) {
                n_accepted--;
            }
            slot.spec_is_replay = false;

            if (slot.spec_draft_from_prediction) {
                const size_t orig_draft = slot.pred_replay_orig_draft > 0 ? slot.pred_replay_orig_draft : n_draft;
                slot.pred_accepted_tokens += (int32_t) n_accepted;
                slot.pred_rejected_tokens += (int32_t) (orig_draft > n_accepted ? (orig_draft - n_accepted) : 0);
                slot.spec_draft_from_prediction = false;
                slot.pred_replay_orig_draft     = 0;
            }
            if (slot.suffix_tree && !ids.empty()) {
                llama_suffix_tree_append(slot.suffix_tree.get(), LLAMA_SUFFIX_SRC_HISTORY, ids.data(), ids.size());
            }
            if (spec && !ids.empty()) {
                common_speculative_append_history(spec.get(), slot.id, ids);
            }

            slot.stats.update_gen_last();

            // update how many tokens out of those tested were accepted
            slot.stats.n_draft_accepted += n_accepted;
            slot.stats.n_draft_verif_steps += 1;

            auto & n_accepted_per_pos = slot.n_accepted_per_pos;
            if (n_accepted_per_pos.empty()) {
                const int32_t cap_pos = spec
                        ? std::max<int32_t>(common_speculative_n_max(spec.get()), LLAMA_SUFFIX_MAX_DRAFT_TOKENS)
                        : LLAMA_SUFFIX_MAX_DRAFT_TOKENS;
                n_accepted_per_pos.resize((size_t) std::max<int32_t>(cap_pos, (int32_t) n_accepted), 0);
            }
            for (size_t i = 0; i < n_accepted && i < n_accepted_per_pos.size(); ++i) {
                n_accepted_per_pos[i]++;
            }

            // add accepted tokens to the prompt
            slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_draft);
            slot.prompt.tokens.insert({ids.begin(), ids.end() - 1});

            slot.sampled = ids.back(); // last accepted token
            SLT_DBG(slot, "add accepted tokens: sampled=%d, ids.size=%zu, n_draft=%zu\n", slot.sampled, ids.size(), n_draft);

            if (slot.tidar_n_verify > 0) {
                const size_t n_keep = std::min<size_t>(1 + n_accepted, slot.tidar_verify_rows.size());
                std::vector<int32_t> keep_nodes(n_keep);
                for (size_t k = 0; k < n_keep; ++k) {
                    keep_nodes[k] = slot.tidar_verify_rows[k];
                }
                slot.tidar_verify_rows.clear();
                const bool ok_c = llama_commit_spec_tree(
                        slot.ctx_tgt, slot.id, keep_nodes.data(), (int32_t) keep_nodes.size(), slot.tidar_pos0);
                GGML_ASSERT(ok_c && "llama_commit_spec_tree (tidar V>1) failed");
            } else if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
                slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1);
            } else {
                llama_memory_seq_rm(llama_get_memory(slot.ctx_tgt), slot.id, slot.prompt.tokens.pos_next(), -1);
            }

            if (spec && params_base.speculative.draft.dflow_enabled &&
                    params_base.speculative.draft.dflow_max_rows > 0 && n_accepted < n_draft) {
                common_speculative_dflow_relay relay;
                relay.pos_next = slot.prompt.tokens.pos_next();
                const size_t max_r = (size_t) params_base.speculative.draft.dflow_max_rows;
                for (size_t k = n_accepted + 1; k < spec_i_batch.size() && relay.rows.size() < max_r; ++k) {
                    const int32_t r = spec_i_batch[k] - off;
                    if (r >= 0) {
                        relay.rows.push_back(r);
                    }
                }
                if (!relay.rows.empty()) {
                    common_speculative_relay_rejected(spec.get(), slot.id, relay);
                }
            }

            for (size_t i = 0; i < ids.size(); ++i) {
                completion_token_output result;

                result.tok          = ids[i];
                result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
                result.prob         = 1.0f; // set later

                // post_sampling_probs is not supported with speculative decoding
                if (slot.task->params.sampling.n_probs > 0 && !slot.task->params.post_sampling_probs) {
                    populate_token_probs(slot, result, false, params_base.special, spec_i_batch[i]);
                }

                slot.stats.n_gen += 1;

                if (!process_token(result, slot)) {
                    slot.print_timings();
                    send_final_response(slot);
                    slot.release();

                    return;
                }
            }

            if (!try_llg_jump_forward(slot)) {
                return;
            }

            if (slot.zaya_sf_n_canvas > 0) {
                const int32_t sf_nv = slot.zaya_sf_n_verify;
                const int32_t sf_nc = slot.zaya_sf_n_canvas;
                const int32_t sf_k  = slot.zaya_sf_draft_len;
                slot.zaya_sf_n_verify = 0;
                slot.zaya_sf_n_canvas = 0;
                if (slot.state == SLOT_STATE_GENERATING && slot.task) {
                    slot.zaya_sf_pending_draft = common_speculative_zaya_sf_draft_from_canvas(
                        spec.get(), slot.task->params.speculative, sf_nv, sf_nc, (int32_t) n_accepted, slot.sampled, sf_k, slot.id);
                    if (sf_nv > 1 && slot.zaya_bs1_ema_tps > 0.0) {
                        const int64_t dt_us = std::max<int64_t>(1, ggml_time_us() - t_zaya_step_start);
                        const double step_tps = (double) (1 + n_accepted) * 1e6 / (double) dt_us;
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
                            } else {
                                slot.zaya_sf_cooldown = 32;
                            }
                        }
                    }
                }
            }
            if (slot.tidar_n_verify > 0) {
                const int32_t t_nv = slot.tidar_n_verify;
                auto t_blocks = std::move(slot.tidar_blocks);
                slot.tidar_n_verify = 0;
                slot.tidar_parents.clear();
                slot.tidar_blocks.clear();
                if (slot.state == SLOT_STATE_GENERATING && slot.task) {
                    slot.tidar_pending_draft = common_speculative_tidar_extract_draft(
                            spec.get(), params_base.speculative, t_nv, (int32_t) n_accepted, slot.sampled, t_blocks, slot.id);
                }
            }

            slot.print_timings_tg();

            SLT_DBG(slot, "accepted %d/%d draft tokens, new n_tokens = %d\n", (int) n_accepted, (int) n_draft, slot.prompt.n_tokens());
        });
    }

    // context size of a single slot, capped by --kv-unified-per-slot and by the training context of the model
    int n_ctx_slot() const {
        int res = llama_n_ctx_seq(ctx_tgt);

        if (params_base.kv_unified_per_slot > 0) {
            res = std::min(res, params_base.kv_unified_per_slot);
        }

        return std::min(res, llama_model_n_ctx_train(model_tgt));
    }

    server_response_reader get_response_reader() {
        return server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
    }

    //
    // metrics helpers
    //

    // call before submitting a decode, so that the queued prompt stats can be timed
    void metrics_pre_decode() {
        t_decode_start = ggml_time_us();
    }

    // the batch is submitted, but its compute may not be done yet
    void metrics_queue_prompt(uint64_t n_tokens) {
        if (n_tokens == 0) {
            return;
        }
        if (n_prompt_queued == 0) {
            t_prompt_start = t_decode_start;
        }
        n_prompt_queued += n_tokens;
    }

    // call only after the context is synchronized, otherwise the time is meaningless
    void metrics_flush_prompt() {
        if (n_prompt_queued == 0) {
            return;
        }
        metrics.add_prompt(n_prompt_queued, ggml_time_us() - t_prompt_start);
        n_prompt_queued = 0;
    }

    // has_output is computed by the caller, which also already synchronized the context if it is set
    void metrics_post_decode(int32_t off, int32_t n_tokens, bool has_output) {
        metrics.n_decode++;
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                metrics.n_busy_slots++;
            }
            metrics.n_tokens_max = std::max(metrics.n_tokens_max, (uint64_t) slot.prompt.n_tokens());
        }

        // apply enqueued prompt tokens stats
        // note: a slot can be released before we get here, which clears its stats
        //       the tokens were still computed, counted in the global metrics, not in slot
        uint64_t n_prompt_tokens = 0;

        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];

            if (!t.is_prompt) {
                continue; // generated tokens are handled after sampling
            }

            n_prompt_tokens++;

            auto & slot = slots[t.id_slot];
            if (slot.stats.is_set()) {
                slot.stats.n_prompt_processed++;
            }
        }

        metrics_queue_prompt(n_prompt_tokens);

        if (has_output) {
            // the context is already synchronized, so the timings are correct
            metrics_flush_prompt();
        }

        // advance the prompt timing of the slots that had tokens in this batch
        // note: a second pass, it must run after the sync to reflect the compute
        const int64_t t_now = ggml_time_us();
        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];
            auto & slot = slots[t.id_slot];
            if (t.is_prompt && slot.stats.is_set()) {
                slot.stats.set_prompt_last(t_now);
            }
        }
    }

    // flush any queued prompt metrics if all slots are now idle
    void metrics_flush_idle() {
        if (n_prompt_queued == 0) {
            return;
        }

        llama_synchronize(ctx_tgt);
        metrics_flush_prompt();
    }

    void metrics_on_prediction(const server_slot & slot) {
        const uint64_t t_us    = slot.stats.t_gen_us();
        const uint64_t n       = slot.stats.n_gen;
        const uint64_t n_steps = slot.stats.n_gen_steps();

        metrics.predict       .add(n, n_steps, t_us);
        metrics.predict_bucket.add(n, n_steps, t_us);

        metrics.n_draft_tokens      += slot.stats.n_draft_tokens;
        metrics.n_draft_accepted    += slot.stats.n_draft_accepted;
        metrics.n_draft_verif_steps += slot.stats.n_draft_verif_steps;

        auto & dst = metrics.n_accepted_per_pos;
        const auto & src = slot.n_accepted_per_pos;

        if (dst.size() < src.size()) {
            dst.resize(src.size(), 0);
        }
        for (size_t i = 0; i < src.size(); i++) {
            dst[i] += src[i];
        }
    }
};

//
// server_context (public API)
//

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params) {
    return impl->load_model(params);
}

void server_context::start_loop() {
    auto & params = impl->params_base;
    impl->queue_tasks.start_loop(params.sleep_idle_seconds * 1000);
}

void server_context::terminate() {
    impl->queue_tasks.terminate();
    impl->queue_results.terminate();
}

llama_context * server_context::get_llama_context() const {
    return impl->ctx_tgt;
}

server_response_reader server_context::get_response_reader() {
    return impl->get_response_reader();
}

server_context_meta server_context::get_meta() const {
    auto bos_id = llama_vocab_bos(impl->vocab);
    auto eos_id = llama_vocab_eos(impl->vocab);
    auto bos_token_str = bos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, bos_id, true) : "";
    auto eos_token_str = eos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, eos_id, true) : "";

    const char * ftype_name = llama_ftype_name(llama_model_ftype(impl->model_tgt));

    std::vector<std::string> tts_voices;
    if (impl->mctx) {
        for (int32_t i = 0; i < mtmd_gen_audio_get_info(impl->mctx).n_voices; i++) {
            tts_voices.push_back(mtmd_gen_audio_voice_name(impl->mctx, i));
        }
    }

    return server_context_meta {
        /* build_info              */ std::string(llama_build_info()),
        /* model_name              */ impl->model_name,
        /* model_aliases           */ impl->model_aliases,
        /* model_tags              */ impl->model_tags,
        /* model_path              */ impl->params_base.model.path,
        /* model_output_modalities */ server_model_output_modalities(impl->model_tgt, impl->has_cap_chat(), impl->has_cap_tts()),
        /* has_mtmd                */ impl->mctx != nullptr,
        /* has_inp_image           */ impl->chat_params.allow_image,
        /* has_inp_audio           */ impl->chat_params.allow_audio,
        /* has_inp_video           */ impl->chat_params.allow_video,
        /* has_cap_chat            */ impl->has_cap_chat(),
        /* has_cap_tts             */ impl->has_cap_tts(),
        /* has_audio_stream        */ impl->mtmd_cap.audio_stream,
        /* tts_voices              */ std::move(tts_voices),
        /* json_ui_settings        */ impl->json_ui_settings,
        /* slot_n_ctx              */ impl->n_ctx_slot(),
        /* n_ubatch                */ (int) llama_n_ubatch(impl->ctx_tgt),
        /* pooling_type            */ llama_pooling_type(impl->ctx_tgt),


        /* chat_params             */ impl->chat_params,
        /* chat_template_caps      */ common_chat_templates_get_caps(impl->chat_params.tmpls.get()),

        /* bos_token_str           */ bos_token_str,
        /* eos_token_str           */ eos_token_str,
        /* fim_pre_token           */ llama_vocab_fim_pre(impl->vocab),
        /* fim_sub_token           */ llama_vocab_fim_suf(impl->vocab),
        /* fim_mid_token           */ llama_vocab_fim_mid(impl->vocab),
        /* fim_pad_token           */ llama_vocab_fim_pad(impl->vocab),
        /* fim_rep_token           */ llama_vocab_fim_rep(impl->vocab),
        /* fim_sep_token           */ llama_vocab_fim_sep(impl->vocab),

        /* logit_bias_eog          */ impl->params_base.sampling.logit_bias_eog,

        /* model_vocab_type        */ llama_vocab_type(impl->vocab),
        /* model_vocab_n_tokens    */ llama_vocab_n_tokens(impl->vocab),
        /* model_n_ctx_train       */ llama_model_n_ctx_train(impl->model_tgt),
        /* model_n_embd_inp        */ llama_model_n_embd(impl->model_tgt),
        /* model_n_params          */ llama_model_n_params(impl->model_tgt),
        /* model_size              */ llama_model_size(impl->model_tgt),
        /* model_ftype             */ ftype_name,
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
    return impl->model_tgt;
}

bool server_context::is_mmap_loaded() const {
    return impl->params_base.load_mode == LLAMA_LOAD_MODE_MMAP || impl->params_base.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK || impl->params_base.load_mode == LLAMA_LOAD_MODE_AUTO;
}


// generator-like API for HTTP response generation
// may have bypass_sleep = true if the task does not use ctx_server
struct server_res_generator : server_res_spipe {
    server_response_reader rd;
    server_queue * queue_awake = nullptr; // set while this response keeps the server awake
    server_res_generator(server_queue & queue_tasks, server_response & queue_results, int sleep_idle_seconds, bool bypass_sleep = false)
            : rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS) {
        // fast path in case sleeping is disabled
        bypass_sleep |= sleep_idle_seconds < 0;
        if (!bypass_sleep) {
            queue_tasks.wait_until_no_sleep();
            queue_awake = &queue_tasks;
        }
    }
    ~server_res_generator() {
        if (queue_awake) {
            queue_awake->release_inflight();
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

void server_context::set_state_callback(server_state_callback_t callback) {
    impl->callback_state = std::move(callback);
}

void server_context::set_video_decoder(const mtmd_helper_video_decoder * decoder) {
    impl->init_opt.video_params.decoder = decoder;
}

//
// server_routes
//

std::unique_ptr<server_res_generator> server_routes::handle_completions_impl(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type,
            const common_chat_session & chat_session) {
    GGML_ASSERT(type == SERVER_TASK_TYPE_COMPLETION || type == SERVER_TASK_TYPE_INFILL);

    auto res = create_response();
    auto completion_id = gen_chatcmplid();
    auto & rd = res->rd;
    auto & params = this->params;

    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_chat()) {
        res->error(format_error_response("this server does not support chat/completions", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    int32_t sse_ping_interval = params.sse_ping_interval;

    try {
        std::vector<server_task> tasks;

        const auto & prompt = data.at("prompt");
        // TODO: this log can become very long, put it behind a flag or think about a more compact format
        //SRV_DBG("Prompt: %s\n", prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());

        if (!params.path_prompts_log_dir.empty()) {
            const auto file_path = std::filesystem::path(params.path_prompts_log_dir) / string_format("%012" PRId64 ".txt", ggml_time_ms());
            std::ofstream f(file_path);
            if (f) {
                f << (prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());
            } else {
                SRV_ERR("failed to create %s\n", file_path.string().c_str());
            }
        }

        // process prompt
        std::vector<server_tokens> inputs;

        if (chat_session.has_template()) {
            // OAI compatible chat path, the session holds the rendered prompt split into template and user input parts
            inputs.push_back(tokenize_chat_prompt(ctx_server.vocab, ctx_server.mctx, chat_session, files, params.chat_input_special, ctx_server.init_opt));
        } else if (res_type != TASK_RESPONSE_TYPE_NONE && ctx_server.mctx != nullptr) {
            // OAI compatible path with MTMD and a raw prompt string. TODO It can be moved to the path below.
            inputs.push_back(process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files, ctx_server.init_opt));
        } else {
            // Everything else, including multimodal completions.
            inputs = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true, ctx_server.init_opt);
        }

        // Resolve optional Hybrid-CLS-v2 context_id before creating tasks
        const std::string cls_ctx_id = json_value(data, "context_id", std::string());
        llama_cls_context_info cls_info;
        std::vector<int32_t> cls_tokens;
        if (!cls_ctx_id.empty()) {
            auto & cls_mgr = llama_cls_context_manager::global(llama_fast_cache::global().kv_cache_dir());
            if (!cls_mgr.get_context(cls_ctx_id, cls_info) || !cls_mgr.get_context_tokens(cls_ctx_id, cls_tokens)) {
                res->error(format_error_response("CLS context_id not found: " + cls_ctx_id, ERROR_TYPE_NOT_FOUND));
                return res;
            }
        }

        // tasks.reserve(inputs.size()); // TODO: this is inaccurate due to child tasks

        for (size_t i = 0; i < inputs.size(); i++) {
            // the cross attention reads the output of one encode, a long audio gives one media chunk per segment
            // TODO: one task per media chunk, then join the transcripts
            if (ctx_server.is_enc_dec && inputs[i].n_media() > 1) {
                throw std::invalid_argument("this encoder-decoder model takes a single media chunk, the audio may be too long");
            }

            server_task task = server_task(type);

            task.id = rd.get_new_id();

            if (!cls_ctx_id.empty() && !cls_tokens.empty()) {
                server_tokens merged(llama_tokens(cls_tokens.begin(), cls_tokens.end()), false);
                const llama_token bos_tok = llama_vocab_bos(ctx_server.vocab);
                const bool skip_dup_bos = (!inputs[i].has_mtmd && inputs[i].size() > 0 &&
                                           bos_tok != LLAMA_TOKEN_NULL &&
                                           cls_tokens[0] == bos_tok && inputs[i][0] == bos_tok);
                if (!inputs[i].has_mtmd) {
                    for (size_t k = skip_dup_bos ? 1 : 0; k < inputs[i].size(); ++k) {
                        merged.push_back(inputs[i][k]);
                    }
                } else {
                    merged.push_back(inputs[i]);
                }
                task.tokens = std::move(merged);
            } else {
                task.tokens = std::move(inputs[i]);
            }
            task.params = server_schema::eval_llama_cmpl_schema(
                    ctx_server.vocab,
                    params,
                    meta->logit_bias_eog,
                    data);

            // Hybrid-CLS-v3: Dual-Mode DeepConf reasoning compression params
            {
                const float env_brake = llama_deepconf_brake_threshold_from_env();
                task.params.deepconf_brake_threshold    = json_value(data, "deepconf_brake_threshold", env_brake);
                task.params.deepconf_min_think_tokens   = std::max<int32_t>(1, json_value(data, "deepconf_min_think_tokens", 128));
                task.params.deepconf_convergence_window = std::clamp<int32_t>(json_value(data, "deepconf_convergence_window", 32), 4, 2048);
                task.params.deepconf_branches           = std::max<int32_t>(0, json_value(data, "deepconf_branches", 0));

                if (task.params.deepconf_branches > 1) {
                    task.params.n_cmpl = std::max(task.params.n_cmpl, task.params.deepconf_branches);
                }
                if (task.params.sampling.deepconf_eta > 0.0f) {
                    task.params.sampling.deepconf_eta        = llama_deepconf_normalize_eta_pct(task.params.sampling.deepconf_eta);
                    task.params.sampling.confidence_tracking = true;
                }
                if (task.params.deepconf_brake_threshold > 0.0f) {
                    task.params.sampling.confidence_tracking = true;
                    task.params.sampling.reasoning_control   = true;
                    if (task.params.sampling.reasoning_budget_start.empty() || task.params.sampling.reasoning_budget_end.empty()) {
                        auto start_toks = common_tokenize(ctx_server.vocab, "<think>",  false, true);
                        auto end_toks   = common_tokenize(ctx_server.vocab, "</think>", false, true);
                        if (!start_toks.empty() && !end_toks.empty()) {
                            task.params.sampling.reasoning_budget_start  = start_toks;
                            task.params.sampling.reasoning_budget_end    = { end_toks };
                            task.params.sampling.reasoning_budget_forced = end_toks;
                        }
                    }
                }
            }

            if (!cls_ctx_id.empty()) {
                task.params.cls_context_id       = cls_ctx_id;
                task.params.cls_segment_id       = cls_info.segment_id;
                task.params.cls_tombstoned_pools = cls_info.tombstone_list;
                task.params.cls_prefix_tokens    = cls_tokens;
                task.params.cache_prompt         = true;
            }

            // OpenAI `prediction` (FastApply) content tokenization with DoS/CPU-stall guardrails
            if (json_value(data, "__llama_has_prediction", false)) {
                task.params.has_prediction     = true;
                task.params.prediction_content = json_value(data, "__llama_prediction_content", std::string());
                if (task.params.prediction_content.size() > task_params::kMaxPredictionBytes) {
                    throw std::invalid_argument("prediction.content exceeds 1 MiB limit");
                }
                if (!task.params.prediction_content.empty()) {
                    const std::string pred_slice = task_params::cap_prediction_for_tokenize(task.params.prediction_content);
                    task.params.prediction_tokens = common_tokenize(
                            ctx_server.vocab,
                            pred_slice,
                            /*add_special=*/ false,
                            /*parse_special=*/ false);
                }
            }

            // Auto-enabled llguidance Jump-Forward on response_format (json_schema) / tool_choice / native json_schema
            if (common_llg_jump_forward_enabled()) {
                if (json_value(data, "__llama_jf_enable", false)) {
                    task.params.llg_jump_forward        = true;
                    task.params.llg_jump_forward_schema = json_value(data, "__llama_jf_schema", std::string());
                } else if (data.contains("json_schema") && data.at("json_schema").is_object()) {
                    task.params.llg_jump_forward        = true;
                    task.params.llg_jump_forward_schema = data.at("json_schema").dump();
                }
            }

            task.apply_chat_session(chat_session);

            task.id_slot = json_value(data, "id_slot", -1);
            sse_ping_interval = task.params.sse_ping_interval;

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

            // prepare child tasks (zero-copy prefix fork via llama_memory_seq_cp for OpenAI n > 1 / G=8 RLVR rollouts)
            if (task.params.n_cmpl > 1) {
                if (task.params.n_cmpl > params.n_parallel) {
                    throw std::invalid_argument(string_format(
                            "requested n=%d exceeds server parallel slot capacity (--parallel %d)",
                            task.params.n_cmpl, params.n_parallel));
                }
                int n_children = task.params.n_cmpl - 1;
                for (int j = 0; j < n_children; j++) {
                    task.add_child(task.id, rd.get_new_id());
                }
            }

            tasks.push_back(std::move(task));
        }

        rd.post_tasks(std::move(tasks), chat_session);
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
                json & usage   = arr[0]["usage"];
                std::vector<json> sorted_choices;
                sorted_choices.reserve(arr.size());
                for (size_t i = 0; i < arr.size(); i++) {
                    sorted_choices.push_back(std::move(arr[i]["choices"][0]));
                }
                std::sort(sorted_choices.begin(), sorted_choices.end(), [](const json & a, const json & b) {
                    return a.value("index", 0) < b.value("index", 0);
                });
                json choices = json::array();
                for (auto & ch : sorted_choices) {
                    choices.push_back(std::move(ch));
                }
                arr[0]["choices"] = std::move(choices);

                // OAI counts generated tokens across all choices
                int64_t n_completion_tokens = 0;
                int32_t max_batch_slots     = 1;
                double  max_sampling_ms     = 0.0;
                for (auto & item : arr) {
                    n_completion_tokens += item["usage"]["completion_tokens"].get<int64_t>();
                    if (item.contains("timings") && item["timings"].is_object()) {
                        max_batch_slots = std::max<int32_t>(max_batch_slots, item["timings"].value("n_batch_slots", 1));
                        max_sampling_ms = std::max<double>(max_sampling_ms, item["timings"].value("sampling_ms", 0.0));
                    }
                }
                usage["completion_tokens"] = n_completion_tokens;
                usage["total_tokens"]      = usage["prompt_tokens"].get<int64_t>() + n_completion_tokens;
                if (arr[0].contains("timings") && arr[0]["timings"].is_object()) {
                    arr[0]["timings"]["n_batch_slots"] = max_batch_slots;
                    arr[0]["timings"]["sampling_ms"]   = max_sampling_ms;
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
        if (first_result_json == nullptr) {
            res->data = ""; // simply send HTTP headers and status code
        } else if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
            res->data = format_anthropic_sse(first_result_json);
        } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
            res->data = format_oai_resp_sse(first_result_json);
        } else {
            res->data = format_oai_sse(first_result_json);
        }
        res->status = 200;
        res->content_type = "text/event-stream";
        res->set_next([res_this = res.get(), res_type, sse_ping_interval](std::string & output) -> bool {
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

            auto effective_should_stop = [&res_this]() {
                return res_this->should_stop();
            };

            try {
                if (effective_should_stop()) {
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
                bool timeout = false;
                int64_t start_time = ggml_time_ms();
                auto result = rd.next([&timeout, &start_time, sse_ping_interval, &effective_should_stop]() {
                    if (effective_should_stop()) {
                        return true; // should_stop condition met
                    } else if (sse_ping_interval > 0 && ggml_time_ms() - start_time > (int64_t)sse_ping_interval * 1000) {
                        timeout = true;
                        return true; // timeout
                    }
                    return false;
                });

                if (timeout) {
                    // some clients may time out (e.g. undici) will time out if no data is received for a while, so we need to send a ping to keep the connection alive
                    SRV_DBG("%s", "sending SSE ping\n");
                    output = ":\n\n";
                    return true;
                }

                if (result == nullptr) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    GGML_ASSERT(effective_should_stop());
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
        });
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

    // note: this must be registered before load_model()
    //       so that on sleep phase, the callback is called before ctx is destroyed
    queue_tasks.on_sleeping_state([this](bool is_sleeping) {
        update_cached_responses(is_sleeping);
    });
}

static json get_res_model_info(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return {
        {"id",       meta.model_name},
        {"aliases",  meta.model_aliases},
        {"tags",     meta.model_tags},
        {"object",   "model"},
        {"architecture", server_model_architecture_json(
            meta.has_inp_image,
            meta.has_inp_audio,
            meta.has_inp_video,
            meta.model_output_modalities)},
        {"created",  std::time(0)},
        {"owned_by", "llamacpp"},
        {"meta",     {
            {"vocab_type",  meta.model_vocab_type},
            {"n_vocab",     meta.model_vocab_n_tokens},
            {"n_ctx",       meta.slot_n_ctx},
            {"n_ctx_train", meta.model_n_ctx_train},
            {"n_embd",      meta.model_n_embd_inp},
            {"n_params",    meta.model_n_params},
            {"size",        meta.model_size},
            {"ftype",       meta.model_ftype},
        }},
    };
}

static json get_res_models(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return json{
        {"models", json::array({
            {
                {"name",  meta.model_name},
                {"model", meta.model_name},
                {"modified_at", ""},
                {"size", ""},
                {"digest", ""}, // dummy value, llama.cpp does not support managing model file's hash
                {"type", "model"},
                {"description", ""},
                {"tags", json::array({""})},
                {"capabilities", meta.has_mtmd ? json::array({"completion","multimodal"}) : json::array({"completion"})},
                {"parameters", ""},
                {"details", {
                    {"parent_model", ""},
                    {"format", "gguf"},
                    {"family", ""},
                    {"families", json::array({""})},
                    {"parameter_size", ""},
                    {"quantization_level", ""}
                }}
            }
        })},
        {"object", "list"},
        {"data", json::array({
            get_res_model_info(meta),
        })}
    };
}

static json get_res_props(const server_context_meta & meta, const common_params & params, bool is_sleeping) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    task_params tparams;
    tparams.sampling = params.sampling;
    json default_generation_settings_for_props = json {
        { "params", tparams.to_json(true) },
        { "n_ctx",  meta.slot_n_ctx },
    };

    std::string tmpl_default = common_chat_templates_source(meta.chat_params.tmpls.get(), "");
    std::string tmpl_tools   = common_chat_templates_source(meta.chat_params.tmpls.get(), "tool_use");

    json props = {
        { "default_generation_settings", default_generation_settings_for_props },
        { "total_slots",                 params.n_parallel },
        { "model_alias",                 meta.model_name },
        { "model_ftype",                 meta.model_ftype },
        { "model_path",                  meta.model_path },
        { "modalities",                  json {
            {"vision", meta.has_inp_image},
            {"video",  meta.has_inp_video},
            {"audio",  meta.has_inp_audio},
        } },
        { "media_marker",                get_media_marker() },
        { "endpoint_slots",              params.endpoint_slots },
        { "endpoint_props",              params.endpoint_props },
        { "endpoint_metrics",            params.endpoint_metrics },
        { "ui",                          params.ui },
        { "ui_settings",                 meta.json_ui_settings },
        { "chat_template",               tmpl_default },
        { "chat_template_caps",          meta.chat_template_caps },
        { "bos_token",                   meta.bos_token_str },
        { "eos_token",                   meta.eos_token_str },
        { "build_info",                  meta.build_info },
        { "is_sleeping",                 is_sleeping },
        { "cors_proxy_enabled",          params.ui_mcp_proxy },
    };

    if (!params.server_connect_code.empty()) {
        props["connect_code"] = params.server_connect_code;
    }
    if (!meta.tts_voices.empty()) {
        props["voices"] = meta.tts_voices;
    }
    if (params.use_jinja) {
        if (!tmpl_tools.empty()) {
            props["chat_template_tool_use"] = tmpl_tools;
        }
    }

    return props;
}

json server_routes::get_model_info() const {
    return get_res_model_info(*meta);
}

// body of /tts and /v1/audio/speech; multipart form fields arrive as strings, the numeric and boolean params get their types back
static json parse_tts_body(const server_http_req & req) {
    json body = json::parse(req.body);
    for (const char * k : { "top_k", "n_predict", "max_tokens", "seed", "flow_steps" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stoll(body[k].get<std::string>());
        }
    }
    for (const char * k : { "top_p", "temperature", "repeat_penalty", "repetition_penalty", "speed", "loudness", "cfg_scale" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stof(body[k].get<std::string>());
        }
    }
    if (body.contains("stream") && body["stream"].is_string()) {
        body["stream"] = body["stream"] == "true";
    }
    return body;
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
            {"build_number", llama_build_number()},
            {"commit",       llama_commit()},
            {"compiler",     llama_compiler()},
            {"build_target", llama_build_target()},
            {"build_date",   __DATE__},
            {"build_time",   __TIME__},
            {"build_info",   llama_build_info()},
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
        auto res = create_response(true);
        if (!params.endpoint_metrics) {
            res->error(format_error_response("This server does not support metrics endpoint. Start it with `--metrics`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // render response using cached_metrics
        auto use_cached_metrics = [&]() {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->headers["Process-Start-Time-Unix"] = std::to_string(cached_metrics.t_start);
            server_task_result_metrics tmp;
            tmp.metrics = cached_metrics;
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = tmp.to_metrics();
            // the gauges are averaged over the window between two scrapes
            cached_metrics.reset_bucket();
            should_reset_buckets = true;
        };

        if (queue_tasks.is_sleeping()) {
            use_cached_metrics();

        } else {
            // request slots data using task queue
            {
                server_task task(SERVER_TASK_TYPE_METRICS);
                task.id = res->rd.get_new_id();
                // the gauges are averaged over the window between two scrapes
                task.metrics_reset_bucket = true;
                res->rd.post_task(std::move(task), true); // high-priority task
            }

            // a task posted right before sleeping is never processed, do not wait for it
            auto result = res->rd.next([&]{
                return req.should_stop() || queue_tasks.is_sleeping();
            });
            if (!result) {
                if (!req.should_stop()) {
                    use_cached_metrics();
                }
                return res;
            }

            if (result->is_error()) {
                res->error(result->to_json());
                return res;
            }

            auto res_task = dynamic_cast<server_task_result_metrics*>(result.get());
            GGML_ASSERT(res_task != nullptr);

            res->headers["Process-Start-Time-Unix"] = std::to_string(res_task->metrics.t_start);
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = res_task->to_metrics();
        }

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
            server_task task(SERVER_TASK_TYPE_SLOT_GET);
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

        auto * res_task = dynamic_cast<server_task_result_slots*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // optionally return "fail_on_no_slot" error
        if (!req.get_param("fail_on_no_slot").empty()) {
            if (res_task->n_idle_slots == 0) {
                res->error(format_error_response("no slot available", ERROR_TYPE_UNAVAILABLE));
                return res;
            }
        }

        res->ok(res_task->to_json());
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
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_props);
        } else {
            res->ok(get_res_props(*meta, params, false));

        }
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
        std::vector<server_tokens> tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, false, true, ctx_server.init_opt);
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
            tokenized_prompts[0].get_tokens() // TODO: this could maybe be multimodal.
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
        json body = json::parse(req.body);
        bool        has_pred_req  = false;
        std::string pred_text_req;
        std::string pred_err_req;
        if (!task_params::parse_prediction_field(body, has_pred_req, pred_text_req, pred_err_req)) {
            res->error(format_error_response(pred_err_req, ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (has_pred_req) {
            body["__llama_has_prediction"]     = true;
            body["__llama_prediction_content"] = std::move(pred_text_req);
        }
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
        json body = json::parse(req.body);
        bool        has_pred_req  = false;
        std::string pred_text_req;
        std::string pred_err_req;
        if (!task_params::parse_prediction_field(body, has_pred_req, pred_text_req, pred_err_req)) {
            res->error(format_error_response(pred_err_req, ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (has_pred_req) {
            body["__llama_has_prediction"]     = true;
            body["__llama_prediction_content"] = std::move(pred_text_req);
        }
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
        const bool compact_tools = body.value("compact_tool_noise", params.cls.compact_tool_noise);
        if (compact_tools && body.contains("messages") && body.at("messages").is_array()) {
            size_t total_in = 0, total_out = 0;
            for (auto & msg : body["messages"]) {
                if (msg.is_object() && msg.value("role", std::string()) == "tool" &&
                    msg.contains("content") && msg.at("content").is_string()) {
                    const std::string raw = msg.at("content").get<std::string>();
                    if (raw.size() >= 128) {
                        auto comp = llama_ambient_noise_compact(raw);
                        total_in  += comp.bytes_in;
                        total_out += comp.bytes_out;
                        msg["content"] = std::move(comp.compacted);
                    }
                }
            }
            if (total_in > total_out) {
                SRV_INF("CLS-v2 tool-noise compaction: %zu -> %zu bytes (%.2fx)\n",
                        total_in, total_out, total_out > 0 ? (double) total_in / (double) total_out : 1.0);
            }
        }
        // Validate OpenAI `prediction.content` <= 1 MiB before running template/tokenization work
        bool        has_pred_req  = false;
        std::string pred_text_req;
        std::string pred_err_req;
        if (!task_params::parse_prediction_field(body, has_pred_req, pred_text_req, pred_err_req)) {
            res->error(format_error_response(pred_err_req, ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        if (body.contains("context_id") && body.at("context_id").is_string()) {
            body_parsed["context_id"] = body.at("context_id");
        }
        if (has_pred_req) {
            body_parsed["__llama_has_prediction"]     = true;
            body_parsed["__llama_prediction_content"] = std::move(pred_text_req);
        }
        // Auto-enable llguidance Jump-Forward on OpenAI response_format (json_schema) and tool_choice
        if (common_llg_jump_forward_enabled()) {
            bool enable_jf = false;
            std::string jf_schema;
            if (body.contains("response_format") && body.at("response_format").is_object()) {
                const auto & rf = body.at("response_format");
                const std::string rf_type = json_value(rf, "type", std::string());
                if (rf_type == "json_schema" || rf_type == "json_object") {
                    enable_jf = true;
                    if (rf.contains("json_schema") && rf.at("json_schema").is_object() &&
                        rf.at("json_schema").contains("schema") && rf.at("json_schema").at("schema").is_object()) {
                        jf_schema = rf.at("json_schema").at("schema").dump();
                    } else if (rf.contains("schema") && rf.at("schema").is_object()) {
                        jf_schema = rf.at("schema").dump();
                    }
                }
            }
            if (body.contains("tool_choice") && !body.at("tool_choice").is_null()) {
                const auto & tc = body.at("tool_choice");
                if (!(tc.is_string() && tc.get<std::string>() == "none")) {
                    enable_jf = true;
                }
            }
            if (enable_jf) {
                body_parsed["__llama_jf_enable"] = true;
                if (!jf_schema.empty()) {
                    body_parsed["__llama_jf_schema"] = std::move(jf_schema);
                }
            }
        }
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_CHAT,
            session);
    };

    this->post_chat_completions_tok = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    this->post_control = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        const std::string cmpl_id = json_value(body, "id", std::string());
        const std::string action  = json_value(body, "action", std::string());
        if (cmpl_id.empty()) {
            res->error(format_error_response("missing completion id", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (action != "reasoning_end") {
            res->error(format_error_response("unknown control action", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id              = rd.get_new_id();
            task.params.control_cmpl_id = cmpl_id;
            task.params.control_action  = SERVER_CONTROL_ACTION_REASONING_END;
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
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(ctx_server.vocab, chat_body, meta->chat_params, files, session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_CHAT,
            session);
    };

    this->post_responses_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json raw_req = json::parse(req.body);
        json body = server_chat_convert_responses_to_chatcmpl(raw_req);
        if (raw_req.contains("context_id") && raw_req.at("context_id").is_string()) {
            body["context_id"] = raw_req.at("context_id");
        }
        const bool compact_tools = raw_req.value("compact_tool_noise", params.cls.compact_tool_noise);
        if (compact_tools && body.contains("messages") && body.at("messages").is_array()) {
            for (auto & msg : body["messages"]) {
                if (msg.is_object() && msg.value("role", std::string()) == "tool" &&
                    msg.contains("content") && msg.at("content").is_string()) {
                    const std::string raw = msg.at("content").get<std::string>();
                    if (raw.size() >= 128) {
                        msg["content"] = llama_ambient_noise_compact(raw).compacted;
                    }
                }
            }
        }
        SRV_DBG("%s\n", "Request converted: OpenAI Responses -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        // Validate OpenAI `prediction.content` <= 1 MiB before running template/tokenization work
        bool        has_pred_req  = false;
        std::string pred_text_req;
        std::string pred_err_req;
        if (!task_params::parse_prediction_field(body, has_pred_req, pred_text_req, pred_err_req)) {
            res->error(format_error_response(pred_err_req, ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        common_chat_session session;

        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        if (body.contains("context_id") && body.at("context_id").is_string()) {
            body_parsed["context_id"] = body.at("context_id");
        }
        if (has_pred_req) {
            body_parsed["__llama_has_prediction"]     = true;
            body_parsed["__llama_prediction_content"] = std::move(pred_text_req);
        }
        // Auto-enable llguidance Jump-Forward on OpenAI response_format (json_schema) and tool_choice
        if (common_llg_jump_forward_enabled()) {
            bool enable_jf = false;
            std::string jf_schema;
            if (body.contains("response_format") && body.at("response_format").is_object()) {
                const auto & rf = body.at("response_format");
                const std::string rf_type = json_value(rf, "type", std::string());
                if (rf_type == "json_schema" || rf_type == "json_object") {
                    enable_jf = true;
                    if (rf.contains("json_schema") && rf.at("json_schema").is_object() &&
                        rf.at("json_schema").contains("schema") && rf.at("json_schema").at("schema").is_object()) {
                        jf_schema = rf.at("json_schema").at("schema").dump();
                    } else if (rf.contains("schema") && rf.at("schema").is_object()) {
                        jf_schema = rf.at("schema").dump();
                    }
                }
            }
            if (body.contains("tool_choice") && !body.at("tool_choice").is_null()) {
                const auto & tc = body.at("tool_choice");
                if (!(tc.is_string() && tc.get<std::string>() == "none")) {
                    enable_jf = true;
                }
            }
            if (enable_jf) {
                body_parsed["__llama_jf_enable"] = true;
                if (!jf_schema.empty()) {
                    body_parsed["__llama_jf_schema"] = std::move(jf_schema);
                }
            }
        }
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_RESP,
            session);
    };

    this->post_responses_tok_oai = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_RESP);
    };

    this->post_transcriptions_oai = [this](const server_http_req & req) {
        auto res = create_response();

        if (!meta->has_mtmd || !meta->chat_params.allow_audio) {
            res->error(format_error_response("The current model does not support audio input.", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::vector<raw_buffer> files;
        json body = convert_transcriptions_to_chatcmpl(
            json::parse(req.body),
            meta->chat_params.tmpls.get(),
            req.files,
            files);
        SRV_DBG("%s\n", "Request converted: OpenAI Transcriptions -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session,
            /* allow_media_marker_parts */ true);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_ASR,
            session);
    };

    // realtime transcription over websocket, modeled after the OpenAI realtime API
    // audio is PCM16 mono at the model sample rate, sent as base64 in input_audio_buffer.append events
    // input_audio_buffer.commit with "final": true ends the input, closing the socket also ends it
    this->ws_realtime = [this](const server_http_req & req, server_http_context::ws_conn & conn) {
        // make sure sleep state is handled by create_response()
        auto res = create_response();

        auto send_event = [&conn](json ev) {
            ev["event_id"] = "event_" + random_string();
            conn.send(safe_json_to_str(ev));
        };
        auto send_error_event = [&send_event](const std::string & message, const std::string & type) {
            send_event(json {
                {"type", "error"},
                {"error", {
                    {"type",    type},
                    {"code",    nullptr},
                    {"message", message},
                    {"param",   nullptr},
                }},
            });
        };

        // models that answer after the audio hold a conversation, see server-realtime.h
        // live transcription: Voxtral Realtime (no chat), or an "asr" model in a session opened with ?intent=transcription
        const bool live_asr = !ctx_server.asr_prompt.empty() && req.get_param("intent") == "transcription";
        if (ctx_server.mtmd_cap.audio_duplex || (ctx_server.mtmd_cap.audio_stream && ctx_server.mtmd_cap.chat && !live_asr)) {
            server_realtime_conversation({queue_tasks, queue_results, *meta, params, ctx_server.mctx, ctx_server.mtmd_cap, ctx_server.vocab}, conn);
            return;
        }

        if (!meta->has_audio_stream) {
            send_error_event("The current model does not support realtime transcription.", "invalid_request_error");
            conn.close();
            return;
        }

        const std::string session_id = "sess_" + random_string();
        const int model_rate = mtmd_get_audio_sample_rate(ctx_server.mctx);
        json session_config = json {
            {"id",     session_id},
            {"object", "realtime.transcription_session"},
            {"type",   "transcription"},
            {"audio",  {{"input", {
                {"format",          {{"type", "audio/pcm"}, {"rate", model_rate}}},
                {"transcription",   {{"model", meta->model_name}}},
                {"turn_detection",  nullptr},
                {"noise_reduction", nullptr},
            }}}},
        };

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_TRANSCRIBE_RT);
            task.id = rd.get_new_id();
            task.params.sampling          = params.sampling;
            task.params.stream            = true;
            task.params.oaicompat_cmpl_id = session_id;
            task.params.oaicompat_model   = meta->model_name;
            rd.post_task(std::move(task));
        }

        // the slot answers once its audio stream is live, the session starts there
        {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result || result->is_error()) {
                if (result) {
                    send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                }
                conn.close();
                return;
            }
        }
        send_event(json {{"type", "session.created"}, {"session", session_config}});

        // one item per committed audio buffer, deltas are attributed to the current item
        std::mutex  mutex_item;
        std::string item_id = "item_" + random_string();
        std::string item_prev; // the committed item before item_id, empty for the first one
        std::string item_text;

        // called with mutex_item held
        auto send_completed = [&]() {
            send_event(json {
                {"type",          "conversation.item.input_audio_transcription.completed"},
                {"item_id",       item_id},
                {"content_index", 0},
                {"transcript",    item_text},
            });
            item_text.clear();
        };

        auto post_control = [&](server_control_action action, std::vector<float> && audio) {
            server_response_reader ctl(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id                     = ctl.get_new_id();
            task.params.control_action  = action;
            task.params.control_cmpl_id = session_id;
            task.params.control_audio   = std::move(audio);
            ctl.post_task(std::move(task));
            auto result = ctl.next([&conn]() { return !conn.is_open(); });
            auto * control = result ? dynamic_cast<server_task_result_control *>(result.get()) : nullptr;
            return control && control->success;
        };

        // client events are read on this thread, the transcript is sent from the thread below
        std::atomic<bool> input_ended{false};
        std::thread reader([&]() {
            int                        input_rate = model_rate;
            mtmd_helper::resampler_ptr resampler; // input_rate -> model_rate
            std::string msg;
            while (conn.read(msg) != 0) {
                json ev;
                try {
                    ev = json::parse(msg);
                } catch (const std::exception &) {
                    send_error_event("invalid JSON", "invalid_request_error");
                    continue;
                }
                const std::string type = json_value(ev, "type", std::string());
                if (type == "session.update" || type == "transcription_session.update") {
                    const json session = json_value(ev, "session", json::object());
                    const json audio   = session.is_object() ? session.value("audio", json::object()) : json::object();
                    const json in      = audio.is_object() ? audio.value("input", json::object()) : json::object();
                    if (in.is_object() && in.contains("format") && in["format"].is_object()) {
                        const int rate = json_value(in["format"], "rate", input_rate);
                        if (rate < 8000 || rate > 192000) {
                            send_error_event("session.update: the input audio rate must be between 8000 and 192000 Hz", "invalid_request_error");
                            continue;
                        }
                        if (rate != input_rate) {
                            input_rate = rate;
                            resampler.reset();
                            session_config["audio"]["input"]["format"]["rate"] = rate;
                        }
                    }
                    send_event(json {{"type", "session.updated"}, {"session", session_config}});
                } else if (type == "input_audio_buffer.append") {
                    std::string pcm;
                    try {
                        pcm = base64::decode(json_value(ev, "audio", std::string()));
                    } catch (const std::exception &) {
                        send_error_event("invalid base64 audio", "invalid_request_error");
                        continue;
                    }
                    std::vector<float> samples(pcm.size() / 2);
                    for (size_t i = 0; i < samples.size(); i++) {
                        int16_t v;
                        memcpy(&v, pcm.data() + 2 * i, sizeof(v));
                        samples[i] = v / 32768.0f;
                    }
                    if (!resampler) {
                        resampler.reset(mtmd_helper_resampler_init(input_rate, model_rate));
                        if (!resampler) {
                            send_error_event("failed to initialize the audio resampler", "server_error");
                            break;
                        }
                    }
                    const float * out = nullptr;
                    const int64_t n   = mtmd_helper_resampler_process(resampler.get(), samples.data(), samples.size(), &out);
                    if (n < 0) {
                        send_error_event("failed to resample the audio", "server_error");
                        break;
                    }
                    if (n == 0) {
                        continue;
                    }
                    if (out != samples.data()) {
                        samples.assign(out, out + n);
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_APPEND, std::move(samples))) {
                        break;
                    }
                } else if (type == "input_audio_buffer.commit") {
                    // "final": true ends the input, the last item is completed when the stream drains
                    if (json_value(ev, "final", false)) {
                        input_ended = true;
                        post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
                        continue;
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_COMMIT, {})) {
                        break;
                    }
                    // completed is sent once the rows of the committed audio are decoded (audio_commit_drained below)
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_event(json {
                        {"type",             "input_audio_buffer.committed"},
                        {"previous_item_id", item_prev.empty() ? json(nullptr) : json(item_prev)},
                        {"item_id",          item_id},
                    });
                } else if (type == "input_audio_buffer.clear") {
                    send_event(json {{"type", "input_audio_buffer.cleared"}});
                } else {
                    send_error_event("unknown event type: " + type, "invalid_request_error");
                }
            }
            if (!input_ended.exchange(true)) {
                post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
            }
            // the result loop waits on the socket, nobody reads it from here on
            conn.close();
        });

        while (true) {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result) {
                break; // connection closed
            }
            if (result->is_error()) {
                send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                break;
            }
            if (auto * partial = dynamic_cast<server_task_result_cmpl_partial *>(result.get())) {
                if (partial->audio_commit_drained) {
                    // complete the committed item and open the next one
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_completed();
                    item_prev = item_id;
                    item_id   = "item_" + random_string();
                } else if (!partial->content.text.empty()) {
                    std::lock_guard<std::mutex> lock(mutex_item);
                    item_text += partial->content.text;
                    send_event(json {
                        {"type",          "conversation.item.input_audio_transcription.delta"},
                        {"item_id",       item_id},
                        {"content_index", 0},
                        {"delta",         partial->content.text},
                    });
                }
            } else if (result->is_stop()) {
                std::lock_guard<std::mutex> lock(mutex_item);
                send_completed();
                break;
            }
        }

        input_ended = true;
        conn.close();
        reader.join();
    };

    this->post_anthropic_messages = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;

        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_ANTHROPIC,
            session);
    };

    this->post_anthropic_count_tokens = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_ANTHROPIC);

    };

    // same with handle_chat_completions, but without inference part
    this->post_apply_template = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy, unused
        common_chat_session session;   // dummy, unused
        json body = json::parse(req.body);
        json data = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    this->get_models = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_models);
        } else {
            res->ok(get_res_models(*meta));
        }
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
            const llama_tokens tokens = body.at("tokens").get<llama_tokens>();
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
        return handle_rerank_impl(req);
    };

    this->post_tts = [this](const server_http_req & req) {
        return handle_tts_impl(req, parse_tts_body(req));
    };

    this->post_speech_oai = [this](const server_http_req & req) {
        json body = convert_speech_to_tts(parse_tts_body(req));
        SRV_DBG("%s\n", "Request converted: OpenAI Speech -> TTS");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        return handle_tts_impl(req, std::move(body));
    };

    this->post_systemone = [this](const server_http_req & req) {
        auto res = create_response();
        const auto & decision = ctx_server.decision;
        if (decision.type == COMMON_DECISION_TYPE_NONE) {
            res->error(format_error_response("This model is not a decision model", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        const json body = json::parse(req.body);
        const auto questions = decision.parse_questions(body, meta->has_inp_audio);
        const auto dparams = decision.parse_params(body);
        auto set_ends = decision.split_sets(questions, dparams);

        std::vector<raw_buffer> files;
        const json state = decision.prepare_state(decision.parse_state(body, files));
        if (!files.empty() && (!decision.can_use_images() || !meta->has_inp_image)) {
            res->error(format_error_response("This server does not support image input for decisions. For a model that supports it, start it with `--mmproj`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // one task per variant of each question, or one task for all the questions, or per packed set
        const bool is_packed = decision.is_joint() || !set_ends.empty();
        auto & rd = res->rd;
        {
            std::vector<server_task> tasks;
            if (decision.is_joint()) {
                server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                task.id = rd.get_new_id();
                decision.fill_task_joint(state, questions, files, ctx_server.mctx, ctx_server.init_opt, task);
                tasks.push_back(std::move(task));
            } else if (!set_ends.empty()) {
                auto fill_sets = [&]() {
                    tasks.clear();
                    for (size_t i = 0; i < set_ends.size(); i++) {
                        const std::vector<server_decision_question> set(questions.begin() + (i == 0 ? 0 : set_ends[i - 1]), questions.begin() + set_ends[i]);
                        server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                        task.id = rd.get_new_id();
                        decision.fill_task_set(state, set, files, ctx_server.mctx, ctx_server.init_opt, task);
                        tasks.push_back(std::move(task));
                    }
                };
                fill_sets();
                // the sizes are only known once tokenized, use smaller sets if one does not fit in a ubatch
                const auto set_ends_fit = decision.split_sets(questions, dparams, server_decision_set_tokens(tasks), meta->n_ubatch);
                if (set_ends_fit != set_ends) {
                    set_ends = set_ends_fit;
                    fill_sets();
                }
            } else {
                for (const auto & question : questions) {
                    for (size_t variant = 0; variant < decision.n_variants(question); variant++) {
                        server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                        task.id = rd.get_new_id();
                        decision.fill_task(state, questions, question, variant, files, ctx_server.mctx, ctx_server.init_opt, task);
                        tasks.push_back(std::move(task));
                    }
                }
            }
            if (decision.can_share_prompt()) {
                tasks = server_decision_group_tasks(std::move(tasks), params.n_parallel);
            }
            rd.post_tasks(std::move(tasks));
        }

        auto all_results = rd.wait_for_all(req.should_stop);

        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        }

        json answers = json::object();
        int32_t n_tokens = 0;
        size_t i_result = 0;
        size_t i_score  = 0;
        for (const auto & question : questions) {
            std::vector<std::vector<float>> scores;
            if (is_packed) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result].get());
                const size_t n_scores = decision.n_outputs(question);
                GGML_ASSERT(result != nullptr && i_score + n_scores <= result->scores.size());
                scores.emplace_back(result->scores.begin() + i_score, result->scores.begin() + i_score + n_scores);
                if (i_score == 0) {
                    n_tokens += result->n_tokens;
                }
                i_score += n_scores;
                if (i_score == result->scores.size()) {
                    i_result++;
                    i_score = 0;
                }
            }
            for (size_t variant = 0; !is_packed && variant < decision.n_variants(question); variant++) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result++].get());
                GGML_ASSERT(result != nullptr);
                scores.push_back(result->scores);
                n_tokens += result->n_tokens;
            }
            answers[question.id] = decision.format_answer(question, scores, !files.empty(), dparams);
        }

        res->ok(json{
            {"model",   meta->model_name},
            {"answers", answers},
            {"usage",   {
                {"input_tokens",  n_tokens},
                {"output_tokens", 0},
            }},
        });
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

    this->post_cls_prefill_files = [this](const server_http_req & req) {
        auto res = create_response();
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            res->error(format_error_response(std::string("Invalid JSON: ") + e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (!body.is_object() || !body.contains("files") || !body.at("files").is_array()) {
            res->error(format_error_response("'files' array is required", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_CLS_PREFILL);
            task.id = rd.get_new_id();
            task.cls_action.compact_noise  = body.value("compact_noise", false);
            task.cls_action.prime_deltanet = body.value("prime_deltanet", true);
            for (const auto & item : body.at("files")) {
                if (!item.is_object()) continue;
                task.cls_action.files.push_back({ item.value("path", std::string()), item.value("content", std::string()) });
            }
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

    this->post_cls_update_diff = [this](const server_http_req & req) {
        auto res = create_response();
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            res->error(format_error_response(std::string("Invalid JSON: ") + e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        const std::string parent_id = body.value("parent_context_id", body.value("context_id", std::string()));
        if (parent_id.empty()) {
            res->error(format_error_response("'parent_context_id' is required", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_CLS_UPDATE_DIFF);
            task.id = rd.get_new_id();
            task.cls_action.parent_context_id = parent_id;
            task.cls_action.compact_noise     = body.value("compact_noise", false);
            if (body.contains("files") && body.at("files").is_array()) {
                for (const auto & item : body.at("files")) {
                    if (!item.is_object()) continue;
                    task.cls_action.files.push_back({ item.value("path", std::string()), item.value("content", std::string()) });
                }
            }
            if (body.contains("deleted_paths") && body.at("deleted_paths").is_array()) {
                for (const auto & p : body.at("deleted_paths")) {
                    if (p.is_string()) task.cls_action.deleted_paths.push_back(p.get<std::string>());
                }
            }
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

    this->post_cls_evict = [this](const server_http_req & req) {
        auto res = create_response();
        const std::string id = req.get_param("id");
        if (id.empty()) {
            res->error(format_error_response("context id is required", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_CLS_EVICT);
            task.id = rd.get_new_id();
            task.cls_action.context_id = id;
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

    this->get_cls_context = [this](const server_http_req & req) {
        auto res = create_response();
        const std::string id = req.get_param("id");
        auto & mgr = llama_cls_context_manager::global(llama_fast_cache::global().kv_cache_dir());
        llama_cls_context_info info;
        if (!mgr.get_context(id, info)) {
            res->error(format_error_response("context not found: " + id, ERROR_TYPE_NOT_FOUND));
            return res;
        }
        json files = json::array();
        for (const auto & f : info.files) {
            files.push_back(json {
                {"path",         f.path},
                {"content_hash", f.content_hash},
                {"pool_start",   f.pool_start},
                {"pool_count",   f.pool_count},
                {"token_start",  f.token_start},
                {"token_count",  f.token_count},
                {"token_est",    f.token_est},
                {"tombstoned",   f.tombstoned},
            });
        }
        const auto hst = mgr.store_stats();
        const auto lst = mgr.lookahead_stats();
        json ctx_j = json {
            {"object",            "cls_context"},
            {"context_id",        info.context_id},
            {"parent_context_id", info.parent_context_id.empty() ? json(nullptr) : json(info.parent_context_id)},
            {"segment_id",        info.segment_id},
            {"parent_segment_id", info.parent_segment_id},
            {"mode",              info.mode},
            {"kpool_size",        info.kpool_size},
            {"native_kpool",       info.native_kpool},
            {"prefilled_on_gpu",   info.prefilled_on_gpu},
            {"gpu_materialized",   info.gpu_materialized},
            {"materialized_tokens",info.materialized_tokens},
            {"total_pools",        info.total_pools},
            {"live_pools",        info.live_pools},
            {"tombstoned_pools",  info.tombstoned_pools},
            {"total_tokens",      info.total_tokens},
            {"total_tokens_est",  info.total_tokens_est},
            {"compacted_noise",   info.compacted_noise},
            {"deltanet_primed",   info.deltanet_primed},
            {"active_vram_bytes", info.active_vram_bytes},
            {"hot_state_bytes",   info.hot_state_bytes},
            {"gpu_prefill_ms",    info.gpu_prefill_ms},
            {"tombstone_list",    info.tombstone_list},
            {"kvzip_applied",     info.kvzip_applied},
            {"kvzip_kept_pools",  info.kvzip_kept_pools},
            {"kvzip_pruned_pools",info.kvzip_pruned_pools},
            {"kvzip_ratio",       info.kvzip_ratio},
            {"kvzip_recon_cosine",info.kvzip_recon_cosine},
            {"files",             files},
            {"hkv_l4", {
                {"l4_online",            hst.l4_online},
                {"o_direct_active",      hst.o_direct_active},
                {"io_uring_active",      hst.io_uring_active},
                {"io_uring_batches",     hst.io_uring_batches},
                {"io_uring_ops",         hst.io_uring_ops},
                {"l2_active_vram_bytes", hst.l2_active_vram_bytes},
                {"l4_disk_bytes",        hst.l4_disk_bytes},
                {"dc_box_count",         hst.dc_box_count},
                {"dc_boxes_pruned",      hst.dc_boxes_pruned},
                {"l4_pread_calls",       hst.l4_pread_calls},
            }},
            {"lookahead", {
                {"loaded",              lst.loaded},
                {"n_layers",            lst.n_layers},
                {"lead_layers",         lst.lead_layers},
                {"predictions",         lst.predictions},
                {"prefetches_enqueued", lst.prefetches_enqueued},
                {"pages_prefetched",    lst.pages_prefetched},
            }},
        };
        if (info.is_composed) {
            ctx_j["chunks_stitched"]              = info.compose_telemetry.chunks_stitched;
            ctx_j["recompute_ratio"]              = info.compose_telemetry.recompute_ratio;
            ctx_j["recompute_tokens"]             = info.compose_telemetry.recompute_tokens;
            ctx_j["actual_recomputed_tokens"]     = info.compose_telemetry.actual_recomputed_tokens;
            ctx_j["actual_recompute_ratio"]       = info.compose_telemetry.actual_recompute_ratio;
            ctx_j["deltanet_prefix_reuse_tokens"] = info.compose_telemetry.deltanet_prefix_reuse_tokens;
            ctx_j["deltanet_tail_tokens"]         = info.compose_telemetry.deltanet_tail_tokens;
            ctx_j["deltanet_only_refresh_tokens"] = info.compose_telemetry.deltanet_only_refresh_tokens;
            ctx_j["primer_tokens_stripped"]       = info.compose_telemetry.primer_tokens_stripped;
            ctx_j["deltanet_chunkwise_refresh"]   = info.compose_telemetry.deltanet_chunkwise_refresh;
            ctx_j["epic_sinks_suppressed"]        = info.compose_telemetry.epic_sinks_suppressed;
            ctx_j["estimated_ttft_speedup"]       = info.compose_telemetry.estimated_ttft_speedup;
        }
        res->ok(ctx_j);
        return res;
    };

    // Wire GPU-backed CacheBlend + EPIC /v1/contexts/compose handler into CLS manager
    {
        auto & cls_mgr = llama_cls_context_manager::global(llama_fast_cache::global().kv_cache_dir());
        cls_mgr.set_gpu_compose_handler(
                [this](const std::vector<std::string> & file_context_ids,
                       float blend_ratio,
                       bool is_hybrid_deltanet,
                       llama_cls_context_info & out_info,
                       std::string & err) -> bool {
                    if (!ctx_server.vocab || !ctx_server.has_cap_chat()) {
                        auto & m = llama_cls_context_manager::global(llama_fast_cache::global().kv_cache_dir());
                        return m.compose_contexts(file_context_ids, blend_ratio, is_hybrid_deltanet, out_info, err);
                    }
                    server_response_reader rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
                    {
                        server_task task(SERVER_TASK_TYPE_CLS_COMPOSE);
                        task.id                            = rd.get_new_id();
                        task.cls_action.file_context_ids   = file_context_ids;
                        task.cls_action.blend_ratio        = blend_ratio;
                        task.cls_action.is_hybrid_deltanet = is_hybrid_deltanet;
                        rd.post_task(std::move(task));
                    }
                    auto result = rd.next([]() { return false; });
                    if (!result || result->is_error()) {
                        err = result ? result->to_json().dump() : "compose task cancelled";
                        return false;
                    }
                    const json payload = result->to_json();
                    const std::string cid = payload.value("context_id", std::string());
                    auto & m = llama_cls_context_manager::global(llama_fast_cache::global().kv_cache_dir());
                    return !cid.empty() && m.get_context(cid, out_info);
                });
    }

    this->get_cls_stats = [this](const server_http_req &) {
        auto res = create_response();
        auto & mgr = llama_cls_context_manager::global(llama_fast_cache::global().kv_cache_dir());
        const auto hst = mgr.store_stats();
        const auto lst = mgr.lookahead_stats();
        res->ok(json {
            {"object",       "cls_stats"},
            {"contexts",     mgr.list_context_ids()},
            {"compact_tool_noise_default", params.cls.compact_tool_noise},
            {"hkv_l4", {
                {"l4_online",            hst.l4_online},
                {"o_direct_active",      hst.o_direct_active},
                {"io_uring_active",      hst.io_uring_active},
                {"io_uring_batches",     hst.io_uring_batches},
                {"io_uring_ops",         hst.io_uring_ops},
                {"l2_active_vram_bytes", hst.l2_active_vram_bytes},
                {"l3_resident_bytes",    hst.l3_resident_bytes},
                {"l4_disk_bytes",        hst.l4_disk_bytes},
                {"dc_box_count",         hst.dc_box_count},
                {"dc_boxes_pruned",      hst.dc_boxes_pruned},
                {"l4_pread_calls",       hst.l4_pread_calls},
                {"l4_pages_coalesced",   hst.l4_pages_coalesced},
            }},
            {"lookahead", {
                {"loaded",              lst.loaded},
                {"n_layers",            lst.n_layers},
                {"lead_layers",         lst.lead_layers},
                {"predictions",         lst.predictions},
                {"prefetches_enqueued", lst.prefetches_enqueued},
                {"pages_prefetched",    lst.pages_prefetched},
            }},
        });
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

    // RANK pooling yields n_cls_out scores per sequence, not an n_embd_out embedding
    if (meta->pooling_type == LLAMA_POOLING_TYPE_RANK) {
        res->error(format_error_response("Pooling type 'rank' does not produce embeddings. Please use the /rerank endpoint instead", ERROR_TYPE_INVALID_REQUEST));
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

    // same shapes as tokenize_input_prompts(), plus OAI content: { "content": [ { "type": "text"|"image_url"|"input_audio"|"input_video", ... } ] }
    auto tokenize_entry = [&](const json & p) {
        if (p.is_object() && p.contains("content")) {
            return tokenize_oai_content_array(ctx_server.vocab, ctx_server.mctx, meta->chat_params, p.at("content"), true, true, ctx_server.init_opt);
        }
        return tokenize_input_subprompt(ctx_server.vocab, ctx_server.mctx, p, true, true, ctx_server.init_opt);
    };

    // dispatch to the appropriate tokenizer based on the shape of the input
    std::vector<server_tokens> tokenized_prompts;
    if (prompt.is_array() && !json_is_array_and_contains_numbers(prompt)) {
        for (const auto & p : prompt) {
            tokenized_prompts.push_back(tokenize_entry(p));
        }
    } else {
        tokenized_prompts.push_back(tokenize_entry(prompt));
    }
    if (tokenized_prompts.empty()) {
        res->error(format_error_response("\"input\" must not be empty", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    for (const auto & tokens : tokenized_prompts) {
        // this check is necessary for models that do not add BOS token to the input
        if (tokens.empty()) {
            res->error(format_error_response("Input content cannot be empty", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int embd_normalize = params.embd_normalize;
    if (body.count("embd_normalize") != 0) {
        embd_normalize = body.at("embd_normalize").get<int>();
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

std::unique_ptr<server_res_generator> server_routes::handle_rerank_impl(const server_http_req & req) {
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

    // expand one rerank input item: plain string or {"text": str|[str], "image": url|data-uri|raw-base64|[urls]}
    auto parse_item = [&](const json & item, std::string & out_text, std::vector<raw_buffer> & out_files) {
        if (item.is_string()) {
            out_text = item.get<std::string>();
            return;
        }
        if (!item.is_object()) {
            throw std::invalid_argument("rerank input must be a string or an object of the form {\"text\": ..., \"image\": ...}");
        }
        if (item.contains("video") || item.contains("fps") || item.contains("max_frames")) {
            throw std::invalid_argument("video/fps/max_frames are not supported for rerank input");
        }
        json text = item.value("text", json());
        if (text.is_string()) {
            out_text += text.get<std::string>();
        } else if (text.is_array()) {
            for (const auto & t : text) {
                if (!t.is_string()) {
                    throw std::invalid_argument("\"text\" array elements must be strings");
                }
                out_text += t.get<std::string>();
            }
        } else if (!text.is_null()) {
            throw std::invalid_argument("\"text\" must be a string or an array of strings");
        }
        json image = item.value("image", json());
        auto add_image = [&](const std::string & url) {
            // marker is appended by format_prompt_rerank, one per decoded file
            try {
                handle_media(out_files, url, params.media_path, params.media_allow_private_urls);
            } catch (const std::runtime_error & e) {
                throw std::invalid_argument(e.what());
            }
        };
        if (image.is_string()) {
            add_image(image.get<std::string>());
        } else if (image.is_array()) {
            for (const auto & u : image) {
                if (!u.is_string()) {
                    throw std::invalid_argument("\"image\" array elements must be strings");
                }
                add_image(u.get<std::string>());
            }
        } else if (!image.is_null()) {
            throw std::invalid_argument("\"image\" must be a string or an array of strings");
        }
    };

    // Parse query
    std::string query_str;
    std::vector<raw_buffer> query_files;
    if (body.count("query") == 1) {
        try {
            parse_item(body.at("query"), query_str, query_files);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    } else {
        res->error(format_error_response("\"query\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Resolve Jina/TEI format ambiguity
    json documents_json = json_value(body, "documents",
        json_value(body, "texts", json::array()));
    if (!documents_json.is_array() || documents_json.empty()) {
        res->error(format_error_response("\"documents\" must be a non-empty array of strings or objects", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Parse documents
    std::vector<std::string>          documents(documents_json.size());
    std::vector<std::vector<raw_buffer>> document_files(documents_json.size());
    for (size_t i = 0; i < documents_json.size(); i++) {
        try {
            parse_item(documents_json[i], documents[i], document_files[i]);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int top_n = json_value(body, "top_n", (int)documents.size());
    if (top_n < 0) {
        res->error(format_error_response("\"top_n\" must be >= 0", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        tasks.reserve(documents.size());
        for (size_t i = 0; i < documents.size(); i++) {
            auto tmp = format_prompt_rerank(ctx_server.model_tgt, ctx_server.vocab, ctx_server.mctx, query_str, documents[i], query_files, document_files[i], ctx_server.init_opt);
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
}

std::unique_ptr<server_res_generator> server_routes::handle_tts_impl(const server_http_req & req, json body) {
    auto res = create_response();
    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_tts()) {
        res->error(format_error_response("this server does not support audio generation", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const auto info = mtmd_gen_audio_get_info(ctx_server.mctx);

    std::string prompt = json_value(body, "input", json_value(body, "prompt", std::string()));
    if (prompt.empty()) {
        res->error(format_error_response("\"input\" must be a non-empty string", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const std::string response_format = json_value(body, "response_format", std::string("wav"));
    const bool pcm16 = response_format == "pcm16";

    server_task task(SERVER_TASK_TYPE_TTS);
    server_schema::eval_tts_schema(params, task, body);
    const bool stream = task.params.stream;
    // a model with a "tts" chat template (e.g. LFM3-Audio) speaks the prompt rendered from it
    const std::string lang       = json_value(body, "lang", params.tts_lang);
    // speaker_ref in the request overrides the default voice
    const bool has_speaker_ref   = req.files.count("speaker_ref") > 0 || !json_value(body, "speaker_ref_b64", std::string()).empty();
    const std::string voice      = json_value(body, "voice", has_speaker_ref ? std::string() : params.tts_voice);
    // raw_prompt: the input goes to the model as is (e.g. phonemes), the "tts" chat template is skipped
    const bool raw_prompt        = json_value(body, "raw_prompt", false);
    const auto g2p = [this](const std::string & word) {
        char buf[512];
        return mtmd_gen_audio_g2p(ctx_server.mctx, word.c_str(), buf, sizeof(buf)) > 0 ? std::string(buf) : std::string();
    };
    const std::string tts_prompt = raw_prompt ? std::string() : common_chat_get_tts_prompt(meta->chat_params.tmpls.get(), prompt, lang, voice, g2p);
    // a model with predefined voices only speaks with one of them
    mtmd::bitmap_ptr voice_ref;
    if (!voice.empty() && info.n_voices > 0) {
        voice_ref.reset(mtmd_gen_audio_get_voice(ctx_server.mctx, voice.c_str()));
        if (!voice_ref) {
            res->error(format_error_response("unknown voice \"" + voice + "\", see \"voices\" in GET /props", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }
    task.tts_inp.set_prompt(tts_prompt.empty() ? prompt : tts_prompt);
    task.tts_inp.set_lang(lang);
    task.tts_inp.set_speaker_ref_text(json_value(body, "speaker_ref_text", std::string()));
    task.tts_inp.data.stream    = stream;
    task.tts_inp.data.out_type  = response_format == "pcm" || pcm16
        ? MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM
        : MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    // note: -1 is clamped to 0 by the sampler, it will disable the penalty
    task.params.sampling.penalty_last_n = task.params.n_predict > 0 ? task.params.n_predict : 512;
    task.params.sampling.seed = task.tts_inp.data.seed; // same seed for the codec/vocoder RNG
    if (task.tts_inp.data.top_k > 0) {
        task.params.sampling.top_k = task.tts_inp.data.top_k;
    }
    if (task.tts_inp.data.top_p > 0) {
        task.params.sampling.top_p = task.tts_inp.data.top_p;
    }
    if (task.tts_inp.data.temp >= 0) {
        task.params.sampling.temp = task.tts_inp.data.temp;
    }

    // speaker reference: either an uploaded form file ("speaker_ref") or a base64 JSON field ("speaker_ref_b64")
    const unsigned char * speaker_ref_data = nullptr;
    size_t speaker_ref_len  = 0;
    std::string speaker_ref_b64_decoded;

    auto speaker_ref_file = req.files.find("speaker_ref");
    if (speaker_ref_file != req.files.end()) {
        speaker_ref_data = speaker_ref_file->second.data.data();
        speaker_ref_len  = speaker_ref_file->second.data.size();
    } else {
        std::string speaker_ref_b64 = json_value(body, "speaker_ref_b64", std::string());
        if (!speaker_ref_b64.empty()) {
            try {
                speaker_ref_b64_decoded = base64::decode(speaker_ref_b64);
            } catch (const std::exception &) {
                res->error(format_error_response("\"speaker_ref_b64\" is not valid base64", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            speaker_ref_data = (const unsigned char *) speaker_ref_b64_decoded.data();
            speaker_ref_len  = speaker_ref_b64_decoded.size();
        }
    }

    if (speaker_ref_len > 0) {
        if (voice_ref) {
            res->error(format_error_response("\"voice\" and \"speaker_ref\" cannot be used together", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (!mtmd_support_audio(ctx_server.mctx)) {
            res->error(format_error_response("this model has no voice encoder, \"speaker_ref\" cannot be used", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        auto wrapper = mtmd_helper_bitmap_init_from_buf(ctx_server.mctx, speaker_ref_data, speaker_ref_len, false, ctx_server.init_opt);
        if (!wrapper.bitmap) {
            res->error(format_error_response("failed to decode \"speaker_ref\"", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(wrapper.bitmap));
    } else if (voice_ref) {
        task.tts_inp.set_speaker_ref(std::move(voice_ref));
    } else if (info.n_voices > 0) {
        // without a voice prompt the model produces near silence: the first voice is the default
        const char * first = mtmd_gen_audio_voice_name(ctx_server.mctx, 0);
        SRV_WRN("no voice given, speaking with \"%s\"\n", first);
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(mtmd_gen_audio_get_voice(ctx_server.mctx, first)));
    } else {
        SRV_WRN("%s", "no speaker reference provided, the model may behave randomly\n");
    }

    auto & rd = res->rd;
    task.id = rd.get_new_id();
    rd.post_task(std::move(task));

    // raw LE samples, channels interleaved; audio/L16 would imply 16-bit big-endian (RFC 2586)
    const std::string pcm_type = "audio/pcm;rate=" + std::to_string(info.sample_rate) +
        (info.n_channels > 1 ? ";channels=" + std::to_string(info.n_channels) : "");
    const std::string content_type = pcm16 ? pcm_type + ";encoding=signed-int;bits=16"
        : response_format == "pcm" ? pcm_type + ";encoding=float;bits=32"
        : "audio/wav";

    // the pipeline outputs float32 samples
    auto take_audio = [pcm16](server_task_result_tts * tts_res) {
        const std::string & audio = tts_res->audio;
        return pcm16 ? pcm_f32_to_s16((const float *) audio.data(), audio.size() / sizeof(float)) : std::move(tts_res->audio);
    };

    if (!stream) {
        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
        GGML_ASSERT(tts_res != nullptr);
        res->status       = 200;
        res->content_type = content_type;
        res->data         = take_audio(tts_res);
        return res;
    } else {
        auto first_result = rd.next(req.should_stop);
        if (!first_result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }
        auto * first_tts_res = dynamic_cast<server_task_result_tts *>(first_result.get());
        GGML_ASSERT(first_tts_res != nullptr);

        res->status       = 200;
        res->content_type = content_type;
        res->data          = take_audio(first_tts_res);
        bool is_done       = first_tts_res->final;

        res->set_next([res_this = res.get(), is_done, take_audio](std::string & output) mutable -> bool {
            // flush buffered audio before is_done - the first result can already be final
            if (!res_this->data.empty()) {
                output = std::move(res_this->data);
                res_this->data.clear();
                return true;
            }
            if (is_done) {
                return false;
            }
            if (res_this->should_stop()) {
                return false;
            }

            server_response_reader & rd = res_this->rd;
            if (!rd.has_next()) {
                return false;
            }
            auto result = rd.next([&res_this]() { return res_this->should_stop(); });
            if (!result || result->is_error()) {
                return false;
            }
            auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
            GGML_ASSERT(tts_res != nullptr);
            output  = take_audio(tts_res);
            is_done = tts_res->final;
            return true;
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_count_tokens(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    std::vector<raw_buffer> files;
    json body = json::parse(req.body);
    bool is_oai = false;

    switch (res_type) {
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            {
                is_oai = true;
            } break;
        case TASK_RESPONSE_TYPE_OAI_RESP:
            {
                is_oai = true;
                body = server_chat_convert_responses_to_chatcmpl(body);
            } break;
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            {
                body = server_chat_convert_anthropic_to_oai(body);
            } break;
        default:
            res->error(format_error_response("invalid res_type", ERROR_TYPE_INVALID_REQUEST));
            return res;
    }

    common_chat_session session;
    oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);

    size_t n_tokens = tokenize_chat_prompt(ctx_server.vocab, ctx_server.mctx, session, files, params.chat_input_special, ctx_server.init_opt, /* is_placeholder */ true).size();

    json response = {{"input_tokens", static_cast<int64_t>(n_tokens)}};
    if (is_oai) {
        response["object"] = "response.input_tokens";
    }
    res->ok(response);
    return res;
}

void server_routes::update_cached_responses(bool is_sleeping) {
    // caller is task_queue, so ctx_server can be accessed without holding locks
    std::unique_lock<std::mutex> lock(mutex_cache);

    if (is_sleeping) {
        cached_models  = get_res_models(*meta);
        cached_props   = get_res_props(*meta, params, true);
        cached_metrics = ctx_server.get_metrics();

        should_reset_buckets = false;

        SRV_DBG("%s\n", "cached responses updated");

    } else if (should_reset_buckets) {
        // a scrape during sleep already reported these buckets
        ctx_server.reset_metrics_bucket();

        should_reset_buckets = false;
    }
}
