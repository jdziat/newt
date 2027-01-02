#include "speculative.h"

#include "common.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "../src/llama-ext.h"
#include "../src/llama-batch.h"
#include "llama-mtp.h"
#include "llama-eagle3.h"
#include "llama-medusa.h"
#include "llama-dflash.h"
#include "llama-deagle.h"
#include "llama-dsv4.h"
#include "llama-tidar.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "suffix-draft.h"
#include "sampling.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <queue>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <random>
#include <cinttypes>

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

// Rebuild seq_id's draft sampler at the target's temperature: rejection weighs q against p, so
// both have to sample alike. Only temp and seed carry over; the draft keeps its own top_k.
static void spec_retune(
        std::vector<common_sampler_ptr> & smpls,
        std::vector<common_params_sampling> & cfg,
        const llama_model * model,
        llama_seq_id seq_id,
        float temp,
        uint32_t seed) {
    if (cfg.size() != smpls.size()) {
        const size_t n_old = cfg.size();
        cfg.resize(smpls.size());

        // the initial sampler has no temperature, so no request may match the cache and skip a rebuild
        for (size_t i = n_old; i < cfg.size(); ++i) {
            cfg[i].temp = NAN;
        }
    }

    auto & cur = cfg[seq_id];

    if (cur.temp == temp && cur.seed == seed) {
        return;
    }

    cur.temp = temp;
    cur.seed = seed;

    common_params_sampling sparams;
    sparams.no_perf  = false;
    sparams.top_k    = 10;
    sparams.temp     = cur.temp;
    // must be explicit, the default reseeds at random; mixed so it differs from the target's
    sparams.seed     = cur.seed == LLAMA_DEFAULT_SEED ? cur.seed : cur.seed ^ 0x85ebca6bu;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };

    smpls[seq_id].reset(common_sampler_init(model, sparams));
}

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",           COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",   COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",   COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",      COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-dflash",   COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",   COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"draft-dflash2",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2},
    {"draft-lilicorr", COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR},
    {"ngram-simple",   COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v",  COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",      COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE},
    {"auto",           COMMON_SPECULATIVE_TYPE_AUTO},
    {"draft",          COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"suffix",         COMMON_SPECULATIVE_TYPE_SUFFIX},
    {"suffix-tree",    COMMON_SPECULATIVE_TYPE_SUFFIX},
    {"sam",            COMMON_SPECULATIVE_TYPE_SUFFIX},
    {"eagle3",         COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"ngram_simple",   COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram_map_k",    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram_map_k4v",  COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram_mod",      COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram_cache",    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE},
    {"mtp",            COMMON_SPECULATIVE_TYPE_MTP},
    {"medusa",         COMMON_SPECULATIVE_TYPE_MEDUSA},
    {"dflash",         COMMON_SPECULATIVE_TYPE_DFLASH},
    {"deagle",         COMMON_SPECULATIVE_TYPE_DEAGLE},
    {"dspark",         COMMON_SPECULATIVE_TYPE_DSPARK},
    {"zaya_diff",      COMMON_SPECULATIVE_TYPE_ZAYA_DIFF},
    {"zaya-diff",      COMMON_SPECULATIVE_TYPE_ZAYA_DIFF},
    {"single_forward", COMMON_SPECULATIVE_TYPE_ZAYA_DIFF},
    {"single-forward", COMMON_SPECULATIVE_TYPE_ZAYA_DIFF},
    {"pearl",          COMMON_SPECULATIVE_TYPE_PEARL},
    {"pearl_spec",     COMMON_SPECULATIVE_TYPE_PEARL},
    {"pearl-spec",     COMMON_SPECULATIVE_TYPE_PEARL},
    {"sdhc",           COMMON_SPECULATIVE_TYPE_SDHC},
    {"sd-hc",          COMMON_SPECULATIVE_TYPE_SDHC},
    {"mirror-sd",      COMMON_SPECULATIVE_TYPE_SDHC},
    {"peagle",         COMMON_SPECULATIVE_TYPE_PEAGLE},
    {"p_eagle",        COMMON_SPECULATIVE_TYPE_PEAGLE},
    {"p-eagle",        COMMON_SPECULATIVE_TYPE_PEAGLE},
    {"tidar",          COMMON_SPECULATIVE_TYPE_TIDAR}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;
    int32_t n_max; // maximum draft length after implementation-specific limits

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_impl(common_speculative_type type, uint32_t n_seq, int32_t n_max) : type(type), n_seq(n_seq), n_max(n_max) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const common_batch & batch) = 0;

    // optional row-selective feature injection for accepted tree verification paths
    virtual bool process_rows(
            llama_seq_id                   /*seq_id*/,
            const std::vector<int32_t>   & /*rows*/,
            const std::vector<llama_pos> & /*positions*/) {
        return true;
    }

    // optional DFlow rejected-suffix hidden-state relay into ephemeral draft KV
    virtual bool relay_rejected(
            llama_seq_id                           /*seq_id*/,
            const common_speculative_dflow_relay & /*relay*/) {
        return true;
    }

    // optional live target verify latency model (v0 + slope * k) for suffix optimizer calibration
    virtual bool get_live_verify_model(double & /*v0*/, double & /*slope*/) const {
        return false;
    }

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) const { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {}

    // (optional) zero-cost neural branch seeding into Saguaro cache from already-computed draft state
    // (never mutates live ctx_dft KV or hidden-state buffers).
    virtual int32_t seed_saguaro_branches(
            llama_seq_id                /*seq_id*/,
            llama_saguaro_engine * /*saguaro*/,
            int64_t                     /*anchor_pos*/,
            const llama_token    * /*tail_prefix*/,
            size_t                      /*n_tail*/,
            size_t                      /*total_len*/,
            uint64_t                    /*pre_hash*/,
            int32_t                     /*horizon*/,
            int32_t                     /*max_branches*/) const {
        return 0;
    }

    // (optional) expose per-sequence top-B candidate verification alternatives captured during drafting
    // (e.g. DSpark logits top-2..4 alternatives) so Saguaro pre-speculates realistic branch outcomes.
    virtual void get_saguaro_candidate_alts(
            llama_seq_id                                     /*seq_id*/,
            std::vector<llama_saguaro_candidate_alt>  & /*out_alts*/) const {
    }
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;

    // zero row at the draft input width, stands in for target embeddings the draft cannot read
    std::vector<float> zeros;
    bool zeros_warned = false; // the substitution is reported once

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        if (!ctx_dft) {
            throw std::runtime_error("draft-simple requires a draft context");
        }

        zeros.assign(llama_model_n_embd_inp(llama_get_model(ctx_dft)), 0.0f);

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers.assign(1, COMMON_SAMPLER_TYPE_TOP_K);

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
    }

    bool process(const common_batch & batch_in) override {
        auto * ctx_dft = params.ctx_dft;

        // copy the entries to a batch owned by the draft context, only the last token is output
        batch.clear();
        const int32_t n_tokens = batch_in.size();
        for (int32_t k = 0; k < n_tokens; ++k) {
            const auto & t = batch_in.tokens[k];
            const bool output = k == n_tokens - 1;
            if (t.id != LLAMA_TOKEN_NULL) {
                const int32_t idx = batch.add(t.id, t.pos[0], t.seq_id, output);
                if (t.embd.data) {
                    batch.set_embd(idx, t.embd);
                }
            } else {
                // mtmd input is projected by the target encoder, a draft with a different width cannot read it
                // it gets zeros instead, keeping its positions contiguous
                // ref: https://github.com/ggml-org/llama.cpp/pull/29385#discussion_r4124743243
                const size_t n_embd = t.embd.n_rows * t.embd.n_embd;
                const bool same_width = n_embd == zeros.size();
                if (!same_width && !zeros_warned) {
                    SPC_WRN("target embeddings of size %zu do not fit the draft input width %zu, "
                            "the draft receives zero rows for them and drafts after multimodal input will be poor\n",
                            n_embd, zeros.size());
                    zeros_warned = true;
                }
                const llama_embd embd = same_width ? t.embd : llama_embd{ zeros.data(), 1, zeros.size() };
                batch.add_embd(embd, t.pos.data(), t.seq_id, output);
            }
        }

        if (batch.size() == 0) {
            return true;
        }

        const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            batch.add(dp.id_last, dp.pos0, seq_id, true);
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                batch.add(id, dp.pos0 + i + 1, seq_id, true);
            }

            if (batch.size() == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    common_batch batch;     // decoder input, (token, g_embd) pairs
    common_batch batch_enc; // encoder input, built from the extracted target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size
    int32_t n_layer_tgt = 0;      // target model layer count

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] — number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;
        n_layer_tgt = llama_model_n_layer(model_tgt);

        batch     = common_batch(ctx_dft);
        batch_enc = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' hidden states
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            if (target_layer_ids[k] < n_layer_tgt) {
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
            } else if (target_layer_ids[k] == n_layer_tgt) {
                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
            } else {
                GGML_ABORT("EAGLE3: target layer id %d exceeds target n_layer %d", target_layer_ids[k], n_layer_tgt);
            }
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() || batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = target_layer_ids[k] < n_layer_tgt
                ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k])
                : llama_get_embeddings_nextn(ctx_tgt);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_process() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            // the per-token encoder does not use positions, generate placeholder ones from the memory state
            batch_enc.clear();
            llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0) + 1;
            for (int32_t j = 0; j < n_chunk; ++j) {
                batch_enc.add_embd({ features_buf.data() + (size_t) (i + j) * n_embd_enc, 1, (size_t) n_embd_enc }, &pos, 0, true);
                pos++;
            }

            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_ENCODE, batch_enc.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        batch.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.tokens[beg].pos[0]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    const int32_t idx = batch.add(batch_in.tokens[beg].id, pending_pos, seq_id, /*output=*/ false);
                    batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                const int32_t idx = batch.add(batch_in.tokens[k + 1].id, batch_in.tokens[k].pos[0], seq_id, /*output=*/ false);
                batch.set_embd(idx, { g_embd + (size_t) k * n_embd_dec, 1, (size_t) n_embd_dec });
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.tokens[beg].pos[0];
            pending_pos_last[seq_id] = batch_in.tokens[end].pos[0];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.size() > 0) {
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.size(), (int) batch_in.tokens[0].pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            const int32_t idx = batch.add(dp.id_last, pending_pos_last[seq_id], seq_id, true);
            batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
        }

        if (batch.size() == 0) {
            return;
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                const int32_t idx = batch.add(id, pending_pos_last[seq_id] + (i + 1), seq_id, true);
                batch.set_embd(idx, { prenorm, 1, (size_t) n_embd_dec });
            }

            if (batch.size() == 0) {
                break;
            }

            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!need_boundary_stash()) {
            return;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }
};

// DFlash: block-diffusion drafting with a draft-side KV cache injection
struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;        // noise tokens
    common_batch batch_inject; // target features for KV cache injection

    std::vector<float> features_buf; // [n_chunk, n_embd_enc] gathered target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    // block-internal attention
    bool causal_attn = false;

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // inject target features from the target's device buffer instead of host copies (env LLAMA_DFLASH_DEV=0 disables)
    bool use_dev_features = false;

    // when positive, use SWA Bounded Replay
    // ref: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf
    int32_t swa_bound = 0;

    // DFlow (arXiv:2609.06498) rejected-suffix relay telemetry
    bool     dft_can_partial_seq_rm = false;
    uint64_t n_dflow_relays = 0;
    uint64_t n_dflow_rows   = 0;

    // EcoSpec (arXiv:2607.12696) expert-reuse-aware speculative tree selection
    common_params_speculative_ecospec ecospec_params;
    llama_ecospec_predictor         * ecospec_pred         = nullptr;
    uint64_t                          ecospec_calls        = 0;
    double                            ecospec_exp_sel_sum  = 0.0;
    double                            ecospec_exp_base_sum = 0.0;

    llama_ecospec_predictor * ensure_ecospec_predictor() {
        if (ecospec_pred != nullptr) {
            return ecospec_pred;
        }
        if (!params.ctx_tgt) {
            return nullptr;
        }
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
        const int32_t n_layers    = std::max<int32_t>(1, llama_model_n_layer(model_tgt));
        const int32_t model_n_exp = llama_model_n_expert(model_tgt);
        const int32_t n_expert    = std::clamp<int32_t>(
                model_n_exp > 0 ? model_n_exp : ecospec_params.n_experts,
                1, LLAMA_ECOSPEC_MAX_EXPERTS);
        const int32_t top_k       = std::clamp<int32_t>(ecospec_params.top_k, 1, n_expert);
        const int32_t n_vocab     = std::max<int32_t>(1, llama_vocab_n_tokens(vocab_tgt));

        ecospec_pred = llama_ecospec_predictor_create(
                n_layers, n_expert, top_k, n_vocab, /*n_clusters=*/ 4096, /*ema_decay=*/ 0.90f);
        if (ecospec_pred) {
            LOG_INF("%s: EcoSpec router proxy initialized (layers=%d, experts=%d, top_k=%d, lambda=%.3f, budget=%d)\n",
                    __func__, n_layers, n_expert, top_k,
                    (double) ecospec_params.lambda, ecospec_params.budget_experts);
        }
        return ecospec_pred;
    }

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
    {
        const int32_t n_blocks_cfg = std::clamp<int32_t>(params.draft.dflash2_blocks, 1, 4);
        // DFlash/DFlare input is [id_last, <mask> * (block_size-1)] per block; each forward pass stays <= block_size
        init({
            /* .n_draft_max      = */ (block_size - 1) * n_blocks_cfg,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ true,
        });
    }

protected:
    // what init() sets up, per draft type
    struct dflash_options {
        int32_t n_draft_max;      // longest draft a block yields, n_max and n_min are clamped to it
        bool    backend_sampling; // the block logits can be sampled on the backend
        bool    dev_features;     // the target features can come from the target's device buffer
        bool    nextn_masked;     // h_nextn is only read at the output rows
    };

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type)
        : common_speculative_impl(type, n_seq, params.draft.n_max)
        , params(params.draft)
        , ecospec_params(params.ecospec)
    {
        if (!ecospec_params.enabled) {
            const llama_ecospec_config env_cfg = llama_ecospec_config_from_env();
            if (env_cfg.enabled) {
                ecospec_params.enabled        = true;
                ecospec_params.lambda         = env_cfg.lambda;
                ecospec_params.budget_experts = env_cfg.max_expert_budget;
                ecospec_params.top_k          = env_cfg.top_k;
            }
        }
        if (ecospec_params.budget_experts <= 0) {
            if (const char * env_b = std::getenv("LLAMA_ECOSPEC_BUDGET")) {
                if (env_b[0] != '\0') {
                    char * end = nullptr;
                    errno = 0;
                    const long parsed = std::strtol(env_b, &end, 10);
                    if (end != env_b && errno == 0 && parsed >= 0 && parsed <= LLAMA_ECOSPEC_MAX_EXPERTS) {
                        ecospec_params.budget_experts = (int32_t) parsed;
                    }
                }
            }
        }
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        GGML_ASSERT(target_layer_ids_n > 0 && "DFlash model has no target_layer_ids");

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        // read the trained block size from the dflash.block_size metadata key
        block_size = 16;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                causal_attn = std::strcmp(buf, "true") == 0;
            }
        }

        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));
        if (mask_token_id == LLAMA_TOKEN_NULL) {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.mask_token_id", buf, sizeof(buf)) >= 0 && buf[0] != '\0') {
                char * end = nullptr;
                const long parsed = std::strtol(buf, &end, 10);
                if (end != buf && *end == '\0' && parsed >= 0 && parsed <= INT32_MAX) {
                    mask_token_id = (llama_token) parsed;
                }
            }
        }

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        LOG_INF("%s: - block_size=%d, mask_token_id=%d, n_extract=%u\n", __func__,
                block_size, mask_token_id, target_layer_ids_n);
    }

    void init(const dflash_options & opt) {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const llama_model * model_dft = llama_get_model(ctx_dft);

        const int32_t n_swa_dft = llama_model_n_swa(model_dft);

        {
            const bool is_swa_bounded = n_swa_dft > 1 && llama_model_meta_val_str(model_dft, "dflash.hyper_connection.count", nullptr, 0) >= 0;
            if (is_swa_bounded) {
                GGML_ASSERT(llama_model_n_layer(model_dft) == llama_model_n_layer_swa(model_dft));
                swa_bound = n_swa_dft - 1 + (int32_t) llama_n_rs_seq(ctx_tgt);
            }
        }

        const int32_t n_draft_max = opt.n_draft_max;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }
        this->n_max = this->params.n_max;
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min);

        batch        = common_batch(ctx_dft);
        batch_inject = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling && opt.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }

        // the hidden state the draft was trained on: layer_input (default), attn_input / hc_mixed, or hc_gated (HyperDFlash)
        {
            char tap[32] = {};
            const bool has_tap =
                (llama_model_meta_val_str(model_dft, "dflash.target_feature_tap", tap, sizeof(tap)) >= 0) ||
                (llama_model_meta_val_str(model_dft, "dflash.target_feature", tap, sizeof(tap)) >= 0);
            if (has_tap && std::strcmp(tap, "layer_input") != 0 && std::strcmp(tap, "hc_mean") != 0) {
                if (std::strcmp(tap, "attn_input") == 0 || std::strcmp(tap, "hc_mixed") == 0) {
                    if (!llama_set_embeddings_layer_inp_attn(ctx_tgt, true)) {
                        throw std::runtime_error("DFlash: the draft reads the attention input, which this target does not expose");
                    }
                } else if (std::strcmp(tap, "hc_gated") == 0) {
                    if (!llama_set_embeddings_layer_inp_hc_gated(ctx_tgt, true)) {
                        throw std::runtime_error("DFlash: the draft reads hc_gated features, which this target does not expose");
                    }
                } else {
                    throw std::runtime_error(std::string("DFlash: unknown target_feature_tap: ") + tap);
                }
            }
        }

        // the device buffer keeps layers in ascending id order, the fc input expects target_layer_ids order
        {
            const char * env = getenv("LLAMA_DFLASH_DEV");
            const bool ascending = std::adjacent_find(target_layer_ids, target_layer_ids + target_layer_ids_n,
                    [](int32_t a, int32_t b) { return a >= b; }) == target_layer_ids + target_layer_ids_n;

            use_dev_features = opt.dev_features && ascending && (env == nullptr || atoi(env) != 0);
            if (use_dev_features) {
                llama_set_embeddings_layer_inp_dev(ctx_tgt, true);
                use_dev_features = llama_supports_embd_row(ctx_dft);
                if (!use_dev_features) {
                    llama_set_embeddings_layer_inp_dev(ctx_tgt, false);
                }
            }
            LOG_INF("%s: DFlash target features via %s\n", __func__, use_dev_features ? "device buffer" : "host copies");
        }

        llama_set_embeddings_nextn(ctx_dft, true, opt.nextn_masked);
        llama_set_causal_attn(ctx_dft, causal_attn); // DFlash needs non-causal attention unless the model says otherwise
        // Cache partial seq_rm capability once while ctx_dft is empty (common_context_can_seq_rm clears memory!)
        dft_can_partial_seq_rm = (common_context_can_seq_rm(ctx_dft) != COMMON_CONTEXT_SEQ_RM_TYPE_FULL);
    }

    // LiliCorr and the Inkling2 DSpark keep context features from h_nextn; the other heads only need the KV cache
    // called after the injection of a chunk, while h_nextn still holds the context features of batch_inject
    virtual void store_context_features(llama_seq_id /*seq_id*/, int32_t /*n_chunk*/) {}

public:
    ~common_speculative_impl_draft_dflash() override {
        if (ecospec_pred) {
            if (ecospec_calls > 0) {
                LOG_INF("%s: EcoSpec summary: calls=%llu, avg_unique_experts=%.2f (baseline=%.2f)\n",
                        __func__,
                        (unsigned long long) ecospec_calls,
                        ecospec_exp_sel_sum / (double) ecospec_calls,
                        ecospec_exp_base_sum / (double) ecospec_calls);
            }
            llama_ecospec_predictor_destroy(ecospec_pred);
            ecospec_pred = nullptr;
        }
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        const llama_pos pos_min = llama_memory_seq_pos_min(llama_get_memory(params.ctx_dft), seq_id);
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        const int32_t   n_swa_d = llama_model_n_swa(llama_get_model(params.ctx_dft));
        const llama_pos need_min = n_swa_d > 0 ? std::max<llama_pos>(0, N - n_swa_d) : 0;
        if (pos_max < N - 1 || pos_min < 0 || pos_min > need_min) {
            LOG_WRN("%s: ctx_dft KV [%d, %d] does not cover required prefix [%d, %d] - process() did not cover every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_min, (int) pos_max, (int) need_min, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        // Target prefill may contain token IDs or multimodal embeddings. Both
        // produce the target-layer features used to seed the draft KV cache, so
        // embeddings are injected too, except the pinned ones skipped below.
        // TODO: revisit after https://github.com/ggml-org/llama.cpp/pull/24669 is merged
        const bool has_tokens     = batch_in.has_token();
        const bool has_embeddings = batch_in.has_embd();
        if (has_tokens == has_embeddings) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            // an M-RoPE image pins all its rows to one position, so a windowed draft
            // cache cannot free cells for it - skip it, the draft can jump over the gap
            const bool pos_pinned = batch_in.tokens[i_batch_beg[seq_id]].pos[0] == batch_in.tokens[i_batch_end[seq_id]].pos[0];
            if (has_embeddings && n_rows > 1 && pos_pinned) {
                continue;
            }

            int32_t start_offset = 0;
            if (swa_bound > 0) {
                const llama_pos pos_max = batch_in.tokens[i_batch_end[seq_id]].pos[0];
                start_offset = n_rows;
                while (start_offset > 0 &&
                        (int64_t) pos_max - (int64_t) batch_in.tokens[i_batch_beg[seq_id] + start_offset - 1].pos[0] < swa_bound) {
                    --start_offset;
                }
            }
            {
                const llama_pos p_first = batch_in.tokens[i_batch_beg[seq_id] + start_offset].pos[0];
                const llama_pos p_last  = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (p_last >= 0) {
                    if (p_first <= p_last) {
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, p_first, -1);
                    } else if (p_first != p_last + 1) {
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                    }
                }
            }
            for (int32_t offset = start_offset; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                if (use_dev_features) {
                    // the features are the target batch rows in the target's device buffer
                    batch_inject.clear();
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t   row        = i_batch_beg[seq_id] + offset + i;
                        const llama_pos p          = batch_in.tokens[row].pos[0];
                        const llama_pos pos_arr[4] = { p, p, p, 0 };
                        batch_inject.add_embd_row(row, pos_arr, seq_id, false);
                    }

                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                    if (rc != 0) {
                        LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                                __func__, rc, (int) n_chunk, (int) offset);
                        return false;
                    }
                    store_context_features(seq_id, n_chunk);
                    continue;
                }

                // gather target features per extract layer; the fused decode encodes and
                // injects them into the K/V cache at the target positions
                features_buf.resize((size_t) n_chunk * n_embd_enc);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) (i_batch_beg[seq_id] + offset + i) * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }

                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const llama_pos p = batch_in.tokens[i_batch_beg[seq_id] + offset + i].pos[0];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                if (rc != 0) {
                    LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }
                store_context_features(seq_id, n_chunk);
            }
        }

        return true;
    }

    bool process_rows(
            llama_seq_id                   seq_id,
            const std::vector<int32_t>   & rows,
            const std::vector<llama_pos> & positions) override {
        if (rows.empty() || seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return true;
        }
        GGML_ASSERT(rows.size() == positions.size());

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Evict any leftover ephemeral DFlow or noise-block KV at or past the first committed position.
        {
            const llama_pos p_first = positions[0];
            const llama_pos p_last  = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
            if (p_last >= 0 && p_first <= p_last) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, p_first, -1);
            }
        }

        const int32_t n_rows   = (int32_t) rows.size();
        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);

        for (int32_t offset = 0; offset < n_rows; offset += n_ubatch) {
            const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

            if (use_dev_features) {
                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const int32_t   row        = rows[offset + i];
                    const llama_pos p          = positions[offset + i];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd_row(row, pos_arr, seq_id, false);
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                if (rc != 0) {
                    LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }
                store_context_features(seq_id, n_chunk);
                continue;
            }

            features_buf.resize((size_t) n_chunk * n_embd_enc);
            for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                if (!layer) {
                    GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                }
                for (int32_t i = 0; i < n_chunk; ++i) {
                    float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                    const float * src = layer + (size_t) rows[offset + i] * n_embd_tgt;
                    std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                }
            }

            batch_inject.clear();
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos p          = positions[offset + i];
                const llama_pos pos_arr[4] = { p, p, p, 0 };
                batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
            }
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
            if (rc != 0) {
                LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        __func__, rc, (int) n_chunk, (int) offset);
                return false;
            }
            store_context_features(seq_id, n_chunk);
        }

        return true;
    }

    // DFlow (arXiv:2609.06498): zero-copy rejected-suffix hidden-state relay into ephemeral ctx_dft KV.
    // Ephemeral positions start at relay.pos_next (right after committed KV ckpt.pos_max) and are
    // attenuated by dflow_alpha inside build_inject() / build_inject_ctx_mix().
    // Subsequent llama_memory_seq_rm(ctx_dft, seq_id, ckpt.pos_max + 1, -1) after draft() evicts
    // BOTH the noise block(s) AND all ephemeral DFlow KV so zero stale KV leaks.
    bool relay_rejected(
            llama_seq_id                           seq_id,
            const common_speculative_dflow_relay & relay) override {
        if (!params.dflow_enabled || params.dflow_max_rows <= 0 || relay.rows.empty()) {
            return true;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return true;
        }
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        if (!ctx_tgt || !ctx_dft) {
            return true;
        }
        if (!dft_can_partial_seq_rm) {
            return true;
        }

        const float alpha = (relay.alpha >= 0.0f) ? relay.alpha : params.dflow_alpha;
        if (alpha <= 0.0f) {
            return true;
        }

        int32_t n_rows = std::min<int32_t>((int32_t) relay.rows.size(), params.dflow_max_rows);
        const llama_pos max_ctx_pos = (llama_pos) llama_n_ctx_seq(ctx_dft);
        if (relay.pos_next < 0 || relay.pos_next >= max_ctx_pos) {
            return true;
        }
        n_rows = std::min<int32_t>(n_rows, (int32_t) (max_ctx_pos - relay.pos_next));
        if (n_rows <= 0) {
            return true;
        }

        // Clean any stale ephemeral KV at >= relay.pos_next before writing fresh relayed rows
        const llama_pos p_last = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (p_last >= relay.pos_next) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, relay.pos_next, -1);
        }

        struct dflow_scale_guard {
            float prev;
            explicit dflow_scale_guard(float s) : prev(llama_dflash_get_dflow_scale()) {
                llama_dflash_set_dflow_scale(s);
            }
            ~dflow_scale_guard() {
                llama_dflash_set_dflow_scale(prev);
            }
        } scale_guard(alpha);

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t offset = 0; offset < n_rows; offset += n_ubatch) {
            const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

            if (use_dev_features) {
                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const int32_t   row        = relay.rows[offset + i];
                    const llama_pos p          = relay.pos_next + offset + i;
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd_row(row, pos_arr, seq_id, false);
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                if (rc != 0) {
                    LOG_WRN("%s: DFlow embd_row inject failed rc=%d (n_chunk=%d)\n", __func__, rc, (int) n_chunk);
                    return false;
                }
                continue;
            }

            features_buf.resize((size_t) n_chunk * n_embd_enc);
            for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                if (!layer) {
                    return true;
                }
                for (int32_t i = 0; i < n_chunk; ++i) {
                    float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                    const float * src = layer + (size_t) relay.rows[offset + i] * n_embd_tgt;
                    std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                }
            }

            batch_inject.clear();
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos p          = relay.pos_next + offset + i;
                const llama_pos pos_arr[4] = { p, p, p, 0 };
                batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
            }
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
            if (rc != 0) {
                LOG_WRN("%s: DFlow host inject failed rc=%d (n_chunk=%d)\n", __func__, rc, (int) n_chunk);
                return false;
            }
        }

        n_dflow_relays++;
        n_dflow_rows += (uint64_t) n_rows;
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        const int32_t n_blocks_cfg = std::clamp<int32_t>(params.dflash2_blocks, 1, 4);
        const int32_t per_block_draft = std::max<int32_t>(1, block_size - 1);
        const float   cal_temp = std::max(0.05f, params.tree_temp);

        struct slot_cand {
            llama_token id;
            float       p;
        };

        std::vector<std::vector<std::vector<slot_cand>>> seq_slots(n_seq);
        std::vector<llama_token> seq_anchor(n_seq, LLAMA_TOKEN_NULL);
        std::vector<float>       seq_tail_prob(n_seq, 1.0f);
        std::vector<bool>        seq_alive(n_seq, false);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (dparams[seq_id].drafting) {
                seq_alive[seq_id]  = true;
                seq_anchor[seq_id] = dparams[seq_id].id_last;
            }
        }

        for (int32_t blk = 0; blk < n_blocks_cfg; ++blk) {
            batch.clear();
            std::vector<int32_t> i_block_beg(n_seq, -1);
            std::vector<int32_t> n_block    (n_seq,  0);

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!seq_alive[seq_id]) {
                    continue;
                }
                auto & dp = dparams[seq_id];
                if (blk > 0 && seq_tail_prob[seq_id] < params.dflash2_chain_p_min) {
                    seq_alive[seq_id] = false;
                    continue;
                }

                const int32_t drafted_so_far = blk * per_block_draft;
                const int32_t rem_cfg        = params.n_max - drafted_so_far;
                if (rem_cfg <= 0) {
                    seq_alive[seq_id] = false;
                    continue;
                }
                const int32_t n_draft_blk    = std::min<int32_t>(per_block_draft, rem_cfg);
                const int32_t n_block_tokens = n_draft_blk + 1; // strictly <= block_size
                const llama_pos pos_anchor   = dp.pos0 + drafted_so_far;

                if ((uint64_t) pos_anchor + (uint64_t) n_block_tokens > llama_n_ctx_seq(ctx_dft)) {
                    seq_alive[seq_id] = false;
                    continue;
                }

                if (blk > 0) {
                    // Keep Block 0..blk-1 KV at pos0..pos_anchor-1, trim pos_anchor..
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pos_anchor, -1);
                }

                common_sampler_reset(smpls[seq_id].get());
                i_block_beg[seq_id] = batch.size();
                n_block    [seq_id] = n_block_tokens;
                for (int32_t i = 0; i < n_block_tokens; ++i) {
                    batch.add(i == 0 ? seq_anchor[seq_id] : mask_token_id, pos_anchor + i, seq_id, true);
                }
            }

            if (batch.size() == 0) {
                break;
            }

            llama_batch_ext * b = batch.get();
            llama_batch_ext_set_allow_pos_overlap(b, params.dflow_enabled);
            int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, b);
            if (ret != 0) {
                LOG_WRN("%s: llama_process returned %d (blk=%d)\n", __func__, ret, blk);
                break;
            }

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_block_beg[seq_id] < 0) {
                    continue;
                }
                const int32_t beg            = i_block_beg[seq_id];
                const int32_t n_block_tokens = n_block[seq_id];
                auto * smpl                  = smpls[seq_id].get();

                bool stopped = false;
                for (int32_t i = 1; i < n_block_tokens; ++i) {
                    common_sampler_sample(smpl, ctx_dft, beg + i, true);
                    const auto * cur_p = common_sampler_get_candidates(smpl, true);
                    if (!cur_p || cur_p->size == 0) {
                        stopped = true;
                        break;
                    }

                    const int32_t tk = std::min<int32_t>((int32_t) cur_p->size, 10);
                    std::vector<slot_cand> cands;
                    cands.reserve((size_t) tk);

                    float max_l = -1e30f;
                    bool  has_logits = true;
                    for (int32_t k = 0; k < tk; ++k) {
                        if (!std::isfinite(cur_p->data[k].logit)) {
                            has_logits = false;
                            break;
                        }
                        if (cur_p->data[k].logit > max_l) {
                            max_l = cur_p->data[k].logit;
                        }
                    }

                    if (has_logits && (cal_temp != 1.0f || cur_p->data[0].p <= 0.0f)) {
                        float sum = 0.0f;
                        for (int32_t k = 0; k < tk; ++k) {
                            const float e = std::exp((cur_p->data[k].logit - max_l) / cal_temp);
                            cands.push_back({ cur_p->data[k].id, e });
                            sum += e;
                        }
                        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                        for (auto & c : cands) {
                            c.p *= inv;
                        }
                    } else {
                        for (int32_t k = 0; k < tk; ++k) {
                            cands.push_back({ cur_p->data[k].id, cur_p->data[k].p });
                        }
                    }

                    const llama_token top_id = cands[0].id;
                    const float       top_p  = cands[0].p;

                    common_sampler_accept(smpl, top_id, true);
                    seq_slots[seq_id].push_back(std::move(cands));
                    seq_tail_prob[seq_id] *= std::clamp(top_p, 0.0f, 1.0f);
                    seq_anchor[seq_id]     = top_id;
                }

                if (stopped) {
                    seq_alive[seq_id] = false;
                }
            }
        }

        // Emit either DDTree (when requested via --spec-tree-nodes) or linear draft
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting || seq_slots[seq_id].empty()) {
                continue;
            }
            const auto & slots = seq_slots[seq_id];

            if (dp.result_tree != nullptr && params.tree_nodes >= 2) {
                auto & tree = *dp.result_tree;
                tree.clear();

                const int32_t max_depth = std::min<int32_t>((int32_t) slots.size(), dp.n_max > 0 ? dp.n_max : (int32_t) slots.size());
                const int32_t n_max_cap = std::min<int32_t>(GGML_TREE_MAX_NODES, params.tree_nodes);
                const int32_t max_nodes = n_max_cap;

                if (max_depth >= 1 && max_nodes >= 2) {
                    struct cand_t {
                        float       cum_prob;
                        int32_t     parent;
                        int32_t     depth;
                        llama_token tok;
                        bool operator<(const cand_t & o) const {
                            return cum_prob < o.cum_prob;
                        }
                    };

                    std::priority_queue<cand_t> pq;
                    tree.tokens.reserve((size_t) max_nodes);
                    tree.parents.reserve((size_t) max_nodes);
                    tree.depths.reserve((size_t) max_nodes);

                    tree.tokens.push_back(dp.id_last);
                    tree.parents.push_back(-1);
                    tree.depths.push_back(0);

                    auto push_level = [&](int32_t parent_idx, int32_t next_depth, float parent_prob) {
                        if (next_depth > max_depth) {
                            return;
                        }
                        const auto & cands = slots[(size_t) (next_depth - 1)];
                        for (size_t k = 0; k < cands.size(); ++k) {
                            const float cp = parent_prob * cands[k].p;
                            if (cp >= 0.01f || (parent_idx == 0 && k == 0)) {
                                pq.push({ cp, parent_idx, next_depth, cands[k].id });
                            }
                        }
                    };

                    push_level(0, 1, 1.0f);

                    while (!pq.empty() && (int32_t) tree.tokens.size() < max_nodes) {
                        const cand_t c = pq.top();
                        pq.pop();

                        bool dup = false;
                        for (size_t u = 1; u < tree.tokens.size(); ++u) {
                            if (tree.parents[u] == c.parent && tree.tokens[u] == c.tok) {
                                dup = true;
                                break;
                            }
                        }
                        if (dup) {
                            continue;
                        }

                        const int32_t u = (int32_t) tree.tokens.size();
                        tree.tokens.push_back(c.tok);
                        tree.parents.push_back(c.parent);
                        tree.depths.push_back(c.depth);

                        push_level(u, c.depth + 1, c.cum_prob);
                    }

                    // Canonicalize into depth-major (BFS) order
                    const size_t n_final = tree.tokens.size();
                    if (n_final >= 2) {
                        std::vector<int32_t> order(n_final);
                        for (size_t i = 0; i < n_final; ++i) order[i] = (int32_t) i;
                        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
                            return tree.depths[a] < tree.depths[b];
                        });
                        std::vector<int32_t> old_to_new(n_final, -1);
                        for (size_t ni = 0; ni < n_final; ++ni) old_to_new[order[ni]] = (int32_t) ni;
                        std::vector<llama_token> n_tok(n_final);
                        std::vector<int32_t>     n_par(n_final);
                        std::vector<int32_t>     n_dep(n_final);
                        for (size_t ni = 0; ni < n_final; ++ni) {
                            const int32_t oi = order[ni];
                            n_tok[ni] = tree.tokens[oi];
                            n_par[ni] = (tree.parents[oi] < 0) ? -1 : old_to_new[tree.parents[oi]];
                            n_dep[ni] = tree.depths[oi];
                        }
                        tree.tokens  = std::move(n_tok);
                        tree.parents = std::move(n_par);
                        tree.depths  = std::move(n_dep);
                    }

                    if ((int32_t) tree.tokens.size() - 1 < params.n_min) {
                        tree.clear();
                    }
                    continue;
                }
            }

            auto & result = *dp.result;
            for (size_t i = 0; i < slots.size(); ++i) {
                if (slots[i].empty() || slots[i][0].p < params.p_min) {
                    break;
                }
                result.push_back(slots[i][0].id);
            }
            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

// DSpark: a semi-autoregressive Markov head (+ Confidence head) on the block, anchor-first block layout
struct common_speculative_impl_draft_dspark final : public common_speculative_impl_draft_dflash {
    // bonus anchor (SpecForge exports) when false: slot 0 is a bonus token, not a prediction slot
    bool sample_from_anchor = true;

    // the Markov head reads the context state of the last committed token (Inkling2 f_rnn)
    // it comes back from the injection as h_nextn, kept for the last ctx_rows positions of each sequence
    bool has_markov_context  = false;
    bool has_confidence_head = false;
    size_t ctx_rows = 0;
    std::vector<float>     ctx_embd;
    std::vector<llama_pos> ctx_pos;

    // per-token state of the block tokens, n_embd_dec wide: the context state on the anchor row, [uniform | 1/temp] on the draft rows, see llama_batch_ext_select_n_embd_state
    // with probabilistic drafting the graph draws each block token from it and returns [token, k, ids, probs] in h_nextn
    std::vector<float>        block_state;
    std::vector<std::mt19937> draw_rng;
    std::vector<int64_t>      draw_seed; // the seed each generator was last seeded with (-1: reseed)
    std::vector<std::vector<llama_saguaro_candidate_alt>> last_saguaro_alts;
    std::vector<llama_tokens>                                  last_draft_spine;
    std::vector<std::vector<float>>                            last_draft_probs;

    common_speculative_impl_draft_dspark(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
    {
        last_saguaro_alts.resize(n_seq);
        last_draft_spine.resize(n_seq);
        last_draft_probs.resize(n_seq);
        const llama_model * model_dft = llama_get_model(this->params.ctx_dft);

        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
                sample_from_anchor = std::strcmp(buf, "true") == 0;
            }
            if (llama_model_meta_val_str(model_dft, "dflash.has_markov_context", buf, sizeof(buf)) >= 0) {
                has_markov_context = std::strcmp(buf, "true") == 0;
            }
            if (llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) >= 0) {
                has_confidence_head = std::strcmp(buf, "true") == 0;
            } else {
                has_confidence_head = !has_markov_context;
            }
        }

        if (has_markov_context) {
            ctx_rows = (size_t) block_size + 1;
            ctx_embd.resize((size_t) n_seq * ctx_rows * (size_t) n_embd_dec);
            ctx_pos.assign((size_t) n_seq * ctx_rows, -1);
            block_state.reserve((size_t) n_seq * block_size * n_embd_dec);
            draw_rng.resize(n_seq);
            draw_seed.assign(n_seq, -1);
        }

        if (this->params.p_min > 0.0f && !has_markov_context) {
            char buf[16] = {};
            const bool has_conf =
                llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "true") == 0;
            if (!has_conf) {
                throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0");
            }
        }

        LOG_INF("%s: - sample_from_anchor=%s, has_markov_context=%s, has_confidence_head=%s\n", __func__,
                sample_from_anchor ? "true" : "false", has_markov_context ? "true" : "false",
                has_confidence_head ? "true" : "false");

        // anchor-first DSpark yields a full block_size draft tokens
        // the context state is read back from h_nextn at every injected row
        // the markov context head returns its draft tokens in h_nextn, so its block logits are not sampled
        init({
            /* .n_draft_max      = */ sample_from_anchor ? block_size : block_size - 1,
            /* .backend_sampling = */ !has_markov_context,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ !has_markov_context,
        });
    }

protected:
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        if (!has_markov_context) {
            return;
        }
        const float * state = llama_get_embeddings_nextn(params.ctx_dft);
        if (!state) {
            return;
        }
        const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
        for (int32_t i = 0; i < n_chunk; ++i) {
            const llama_pos pos = batch_inject.tokens[i].pos[0];
            if (pos < pos_min) {
                continue;
            }
            const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
            std::memcpy(ctx_embd.data() + slot * (size_t) n_embd_dec, state + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
            ctx_pos[slot] = pos;
        }
    }

    // context state of the token before the block, nullptr if it was not injected
    const float * get_context_state(llama_seq_id seq_id, llama_pos pos) const {
        if (pos < 0) {
            return nullptr;
        }
        const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
        return ctx_pos[slot] == pos ? ctx_embd.data() + slot * (size_t) n_embd_dec : nullptr;
    }

public:
    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // the markov context draws: reseed per request rather than per round, or two identical requests differ
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            if (has_markov_context) {
                draw_seed[seq_id] = -1;
            }
            last_saguaro_alts[(size_t) seq_id].clear();
            last_draft_spine[(size_t) seq_id].clear();
            last_draft_probs[(size_t) seq_id].clear();
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void get_saguaro_candidate_alts(
            llama_seq_id                                    seq_id,
            std::vector<llama_saguaro_candidate_alt> & out_alts) const override {
        if (seq_id < 0 || (size_t) seq_id >= last_saguaro_alts.size()) {
            return;
        }
        const auto & src = last_saguaro_alts[(size_t) seq_id];
        out_alts.insert(out_alts.end(), src.begin(), src.end());
    }

    // Seed verified partial-accept suffix continuations from DSpark's own multi-step block
    // directly into Saguaro cache (zero extra GPU work; when target accepts k < n_draft tokens
    // and emits a bonus token matching DSpark's spine/alt, Saguaro serves the verified tail!).
    int32_t seed_saguaro_branches(
            llama_seq_id                seq_id,
            llama_saguaro_engine * saguaro,
            int64_t                     anchor_pos,
            const llama_token    * tail_prefix,
            size_t                      n_tail,
            size_t                      total_len,
            uint64_t                    pre_hash,
            int32_t                     horizon,
            int32_t                     max_branches) const override {
        if (!saguaro || !tail_prefix || n_tail == 0u || max_branches <= 0 ||
            seq_id < 0 || (size_t) seq_id >= last_draft_spine.size()) {
            return 0;
        }
        const auto & spine = last_draft_spine[(size_t) seq_id];
        const auto & probs = last_draft_probs[(size_t) seq_id];
        const int32_t nd = (int32_t) spine.size();
        if (nd < 3) {
            return 0;
        }

        int32_t seeded = 0;
        // Seed top-B partial-accept continuation sub-chains (k = 1 .. min(max_branches, nd - 2)):
        // If target accepts k tokens and emits spine[k] as bonus (or agrees with spine[k]),
        // the remaining high-confidence tail spine[k+1..nd-1] is immediately cached!
        for (int32_t k = 0; k + 2 < nd && seeded < max_branches; ++k) {
            const float p_next = ((size_t) (k + 1) < probs.size()) ? probs[(size_t) (k + 1)] : 0.75f;
            if (p_next < 0.55f) {
                continue;
            }
            const int32_t rem = std::min<int32_t>(nd - (k + 1), LLAMA_SAGUARO_MAX_TREE_NODES - 1);
            if (rem < 2) {
                continue;
            }
            llama_saguaro_tree tree{};
            tree.n_nodes             = 1 + rem;
            tree.tokens[0]           = spine[(size_t) k];
            tree.parents[0]          = -1;
            tree.depths[0]           = 0;
            tree.probs[0]            = 1.0f;
            tree.verified_len        = k;
            tree.accepted_last_token = spine[(size_t) k];
            tree.prefix_hash         = pre_hash;
            for (int32_t j = 0; j < rem; ++j) {
                const size_t idx = (size_t) (k + 1 + j);
                tree.tokens[1 + j]  = spine[idx];
                tree.parents[1 + j] = j;
                tree.depths[1 + j]  = j + 1;
                const float pj = (idx < probs.size() && probs[idx] > 0.0f) ? probs[idx] : 0.75f;
                tree.probs[1 + j]   = std::clamp(pj, 0.05f, 0.99f);
            }

            std::vector<llama_token> work_tail(tail_prefix, tail_prefix + n_tail);
            for (int32_t j = 0; j <= k; ++j) {
                work_tail.push_back(spine[(size_t) j]);
            }
            const size_t work_total = total_len + (size_t) (k + 1);
            const uint64_t post_hash = llama_saguaro_hash_prefix_window(
                    work_tail.data(), work_tail.size(), work_total);
            llama_saguaro_put(saguaro, post_hash, 0, spine[(size_t) k], &tree);
            if (pre_hash != 0u) {
                llama_saguaro_put(saguaro, pre_hash, k, spine[(size_t) k], &tree);
            }
            if (anchor_pos >= 0) {
                const uint64_t ahash = llama_saguaro_hash_anchor_outcome(
                        anchor_pos + k + 1, work_tail.data(), work_tail.size(), horizon);
                if (ahash != post_hash) {
                    llama_saguaro_put(saguaro, ahash, 0, spine[(size_t) k], &tree);
                }
            }
            seeded++;
        }
        return seeded;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);
        std::vector<bool>    sampled    (n_seq,  false);

        block_state.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            // the Markov head reads the context state of the token before the block, no draft without it
            const float * state = has_markov_context ? get_context_state(seq_id, dp.pos0 - 1) : nullptr;
            if (has_markov_context && !state) {
                continue;
            }

            // the graph draws the block at the target's temperature, the verifier then does rejection sampling with q
            sampled[seq_id] = has_markov_context && params.probabilistic && dp.result_q && dp.temp > 0.0f && std::isfinite(dp.temp);
            if (sampled[seq_id] && draw_seed[seq_id] != dp.seed) {
                draw_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                draw_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + (sample_from_anchor ? 0 : 1);

            // all blocks share one decode: a block that does not fit in the draft context fails every sequence's draft
            if ((uint64_t) dp.pos0 + n_block_tokens > llama_n_ctx_seq(ctx_dft)) {
                continue;
            }

            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, !has_markov_context);
                if (state) {
                    // reserved up front, so the views of the earlier tokens stay valid
                    GGML_ASSERT(block_state.size() + n_embd_dec <= block_state.capacity());
                    float * row = block_state.data() + block_state.size();
                    if (i == 0) {
                        block_state.insert(block_state.end(), state, state + n_embd_dec);
                    } else {
                        block_state.resize(block_state.size() + n_embd_dec, 0.0f);
                        if (sampled[seq_id]) {
                            // u in [0, 1): a draw in double can round up to 1 in float
                            const float u = (float) std::uniform_real_distribution<double>(0.0, 1.0)(draw_rng[seq_id]);
                            row[0] = std::min(u, std::nextafter(1.0f, 0.0f));
                            row[1] = 1.0f / dp.temp;
                        }
                    }
                    batch.set_embd_state(idx, { row, 1, (size_t) n_embd_dec });
                }
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // bonus-anchor drafts read the mask positions only, like DFlash
            const int32_t i_draft_beg = sample_from_anchor ? 0 : 1;

            if (sampled[seq_id]) {
                // the tokens the graph drew, and the distribution q each one was drawn from
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    const float * row = draws + (size_t) (beg + i) * n_embd_dec;
                    const llama_token tok = (llama_token) row[0];
                    const int32_t n_cand = (int32_t) row[1];

                    if (params.p_min > 0.0f) {
                        float p_tok = 0.0f;
                        for (int32_t k = 0; k < n_cand; ++k) {
                            if ((llama_token) row[2 + k] == tok) {
                                p_tok = row[2 + n_cand + k];
                                break;
                            }
                        }
                        if (p_tok < params.p_min) {
                            break;
                        }
                    }

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(n_cand);
                    for (int32_t k = 0; k < n_cand; ++k) {
                        const float p = row[2 + n_cand + k];
                        q.push_back({ (llama_token) row[2 + k], std::log(p), p });
                    }
                    result.push_back(tok);
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                    dp.result_q->clear();
                }
                continue;
            } else if (has_markov_context) {
                // greedy drafts: [token, conf_or_max_prob] packed in h_nextn; truncate below p_min when enabled
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                last_saguaro_alts[(size_t) seq_id].clear();
                last_draft_spine[(size_t) seq_id].clear();
                last_draft_probs[(size_t) seq_id].clear();
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    const float * row = draws + (size_t) (beg + i) * n_embd_dec;
                    if (params.p_min > 0.0f && row[1] < params.p_min) {
                        break;
                    }
                    const llama_token tok = (llama_token) row[0];
                    result.push_back(tok);
                    last_draft_spine[(size_t) seq_id].push_back(tok);
                    last_draft_probs[(size_t) seq_id].push_back(row[1]);
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                    last_draft_spine[(size_t) seq_id].clear();
                    last_draft_probs[(size_t) seq_id].clear();
                }
                continue;
            }

            // DSpark: read from the first draft slot, truncate below the confidence threshold
            const float * conf = params.p_min > 0.0f ? llama_get_embeddings_nextn(ctx_dft) : nullptr;
            last_saguaro_alts[(size_t) seq_id].clear();
            last_draft_spine[(size_t) seq_id].clear();
            last_draft_probs[(size_t) seq_id].clear();
            for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                const int32_t idx = beg + i;

                if (conf && conf[(size_t) idx * n_embd_dec] < params.p_min) {
                    break;
                }

                common_sampler_sample(smpl, ctx_dft, idx, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;
                const int32_t pos_out = (int32_t) result.size();
                for (int k = 1; k < std::min(4, (int) cur_p->size); ++k) {
                    if (cur_p->data[k].id != id && cur_p->data[k].p >= 0.08f) {
                        llama_saguaro_candidate_alt alt{};
                        alt.verified_len = pos_out;
                        alt.token        = cur_p->data[k].id;
                        alt.prob         = cur_p->data[k].p;
                        last_saguaro_alts[(size_t) seq_id].push_back(alt);
                    }
                }

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
                last_draft_spine[(size_t) seq_id].push_back(id);
                last_draft_probs[(size_t) seq_id].push_back(cur_p->size > 0 ? cur_p->data[0].p : 0.75f);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
                last_saguaro_alts[(size_t) seq_id].clear();
                last_draft_spine[(size_t) seq_id].clear();
                last_draft_probs[(size_t) seq_id].clear();
            }
        }
    }
};

// EAGLE-Harness online hardware-adaptive tree profiler methods
constexpr int32_t common_speculative_eagle_harness::kAnchors[common_speculative_eagle_harness::kNumBuckets];
constexpr double  common_speculative_eagle_harness::kPriorRatio[common_speculative_eagle_harness::kNumBuckets];

int32_t common_speculative_eagle_harness::bucket_for(int32_t tree_nodes) {
    for (int32_t b = 0; b < kNumBuckets - 1; ++b) {
        if (tree_nodes <= kAnchors[b]) {
            return b;
        }
    }
    return kNumBuckets - 1;
}

void common_speculative_eagle_harness::observe_draft_ms(double ms) {
    if (!enabled || !std::isfinite(ms) || ms < 0.05 || ms > 500.0) {
        return;
    }
    if (!has_draft_obs) {
        draft_ms      = ms;
        has_draft_obs = true;
    } else {
        draft_ms = (1.0 - ema_alpha) * draft_ms + ema_alpha * ms;
    }
}

void common_speculative_eagle_harness::observe_verify_ms(int32_t tree_nodes, double ms) {
    if (!enabled || tree_nodes < 2 || !std::isfinite(ms) || ms < 0.1 || ms > 2000.0) {
        return;
    }
    const int32_t b = bucket_for(tree_nodes);
    if (bucket_count[b] == 0) {
        bucket_ms[b] = ms;
    } else {
        bucket_ms[b] = (1.0 - ema_alpha) * bucket_ms[b] + ema_alpha * ms;
    }
    bucket_count[b]++;
    total_verify_obs++;

    // Re-anchor the unmeasured prior scale to the actual measured hardware speed
    double sum_base = 0.0;
    int32_t n_meas  = 0;
    for (int32_t i = 0; i < kNumBuckets; ++i) {
        if (bucket_count[i] > 0) {
            sum_base += bucket_ms[i] / kPriorRatio[i];
            n_meas++;
        }
    }
    if (n_meas > 0) {
        scale_base_ms = std::max(0.1, sum_base / (double) n_meas);
    }
}

double common_speculative_eagle_harness::predict_verify_ms(int32_t tree_nodes) const {
    double v[kNumBuckets];
    for (int32_t b = 0; b < kNumBuckets; ++b) {
        v[b] = (enabled && bucket_count[b] > 0) ? bucket_ms[b] : (scale_base_ms * kPriorRatio[b]);
        if (b > 0 && v[b] < v[b - 1]) {
            v[b] = v[b - 1];
        }
    }
    if (tree_nodes <= kAnchors[0]) {
        return v[0];
    }
    for (int32_t b = 0; b < kNumBuckets - 1; ++b) {
        if (tree_nodes <= kAnchors[b + 1]) {
            const double t = (double) (tree_nodes - kAnchors[b]) / (double) (kAnchors[b + 1] - kAnchors[b]);
            return v[b] + t * (v[b + 1] - v[b]);
        }
    }
    return v[kNumBuckets - 1];
}

int32_t common_speculative_eagle_harness::select_tree_size(
        const std::vector<float> & node_cum_prob,
        int32_t                    max_nodes,
        int32_t                    n_active_seqs) {
    const int32_t n_built = (int32_t) node_cum_prob.size();
    if (n_built <= 8) {
        return n_built;
    }

    const int32_t conc    = std::max<int32_t>(1, n_active_seqs);
    const int32_t eff_cap = std::min<int32_t>(max_nodes, GGML_TREE_MAX_NODES);
    const int32_t eff_max = std::min<int32_t>(n_built, std::max<int32_t>(8, eff_cap / conc));
    if (eff_max <= 8) {
        return eff_max;
    }

    double  exp_tok   = 1.0;
    double  best_rate = -1.0;
    int32_t best_k    = 8;
    for (int32_t k = 2; k <= eff_max; ++k) {
        exp_tok += (double) node_cum_prob[(size_t) (k - 1)];
        if (k >= 8) {
            const double cost = std::max(0.1, draft_ms + predict_verify_ms(k));
            const double rate = exp_tok / cost;
            if (rate > best_rate) {
                best_rate = rate;
                best_k    = k;
            }
        }
    }

    select_calls++;
    if (enabled && explore_interval > 0 && total_verify_obs >= 2 && (select_calls % (uint64_t) explore_interval) == 0) {
        // Probe the lowest unmeasured bucket within eff_max if candidates have non-trivial mass
        for (int32_t b = 0; b < kNumBuckets; ++b) {
            if (bucket_count[b] == 0 && kAnchors[b] <= eff_max && kAnchors[b] != best_k) {
                if (node_cum_prob[(size_t) (kAnchors[b] - 1)] >= 0.02f) {
                    return kAnchors[b];
                }
                break;
            }
        }
    }

    return best_k;
}

std::vector<int32_t> common_speculative_select_dflow_rows(
        const common_speculative_verify_tree & tree,
        const std::vector<int32_t>           & path_nodes,
        const std::vector<int32_t>           & batch_rows,
        int32_t                                batch_off,
        int32_t                                max_rows) {
    std::vector<int32_t> out;
    const size_t n_tree = tree.tokens.size();
    if (max_rows <= 0 || n_tree <= 1 || batch_rows.size() != n_tree) {
        return out;
    }

    std::vector<uint8_t> on_path(n_tree, 0);
    for (int32_t u : path_nodes) {
        if (u >= 0 && (size_t) u < n_tree) {
            on_path[(size_t) u] = 1;
        }
    }

    const int32_t diverge = path_nodes.empty() ? 0 : path_nodes.back();

    // Walk strictly the highest-priority rejected continuation spine descending from `diverge`
    // (1 row per depth d_diverge + 1, +2, ...) so every relayed hidden state has exact
    // pos_next + k RoPE alignment with zero stale past-depth siblings.
    out.reserve((size_t) max_rows);
    int32_t cur = diverge;
    while (cur >= 0 && (size_t) cur < n_tree && (int32_t) out.size() < max_rows) {
        int32_t next_child = -1;
        for (size_t u = (size_t) cur + 1; u < n_tree; ++u) {
            if (!on_path[u] && tree.parents[u] == cur) {
                next_child = (int32_t) u;
                break; // tree is in priority/BFS order -> first child is highest-priority continuation
            }
        }
        if (next_child < 0) {
            break;
        }
        const int32_t r = batch_rows[(size_t) next_child] - batch_off;
        if (r >= 0) {
            out.push_back(r);
        }
        cur = next_child;
    }
    return out;
}

float common_speculative_dflash2_greedy_tail_prob(
        const common_speculative_dflash2_lattice_block & blk,
        float                                            cal_temp,
        std::vector<llama_token>                       * out_tokens,
        std::vector<int32_t>                           * out_k_idx) {
    if (out_tokens) out_tokens->clear();
    if (out_k_idx)  out_k_idx->clear();

    const int32_t top_k = blk.top_k;
    const int32_t stride = blk.row_stride;
    if (blk.n_block_tokens <= 1 || top_k <= 0 || stride < top_k + top_k * top_k ||
            (int64_t) blk.data.size() < (int64_t) blk.n_block_tokens * stride) {
        return 0.0f;
    }

    const float temp = std::max(0.05f, cal_temp);
    const int32_t tk_cap = std::min<int32_t>(top_k, 64);

    if (out_tokens) out_tokens->reserve((size_t) (blk.n_block_tokens - 1));
    if (out_k_idx)  out_k_idx->reserve((size_t) (blk.n_block_tokens - 1));

    int32_t pred = 0;
    double  cum_p = 1.0;
    for (int32_t i = 1; i < blk.n_block_tokens; ++i) {
        const float * row    = blk.data.data() + (size_t) i * (size_t) stride;
        const float * scores = row + top_k + (size_t) pred * (size_t) top_k;

        int32_t best_k = 0;
        float   s_max  = scores[0];
        for (int32_t k = 1; k < tk_cap; ++k) {
            if (scores[k] > s_max) {
                s_max  = scores[k];
                best_k = k;
            }
        }
        double sum = 0.0;
        for (int32_t k = 0; k < tk_cap; ++k) {
            sum += std::exp((double) (scores[k] - s_max) / (double) temp);
        }
        const double p_best = (sum > 0.0) ? (1.0 / sum) : 0.0;
        cum_p *= p_best;
        pred   = best_k;

        if (out_tokens) out_tokens->push_back((llama_token) row[best_k]);
        if (out_k_idx)  out_k_idx->push_back(best_k);
    }
    return (float) cum_p;
}

static common_speculative_verify_tree common_speculative_build_stitched_dflash2_tree_impl(
        llama_token                                                   id_last,
        const std::vector<common_speculative_dflash2_lattice_block> & blocks,
        int32_t                                                       max_nodes,
        int32_t                                                       max_depth,
        float                                                         cal_temp,
        const llama_tokens                                          * prompt,
        common_token_recycle_tts                                    * recycle_tts,
        bool                                                          enable_tts,
        bool                                                          enable_recycle,
        bool                                                          canonicalize_bfs,
        std::vector<float>                                          * out_cum_probs,
        std::vector<int32_t>                                        * out_attach_nodes) {
    common_speculative_verify_tree tree;
    if (out_cum_probs)    out_cum_probs->clear();
    if (out_attach_nodes) out_attach_nodes->clear();

    const int32_t n_blocks = (int32_t) blocks.size();
    const int32_t cap_nodes = std::min<int32_t>(GGML_TREE_MAX_NODES, max_nodes);
    if (n_blocks <= 0 || cap_nodes < 2 || max_depth < 1) {
        return tree;
    }

    const float temp = std::max(0.05f, cal_temp);

    // Precompute greedy candidate index sequences for each block so Block b+1 attaches strictly
    // to Block b's deepest greedy leaf (attach_node[b+1]).
    std::vector<std::vector<int32_t>> greedy_k((size_t) n_blocks);
    std::vector<int32_t>              blk_len((size_t) n_blocks, 0);
    for (int32_t b = 0; b < n_blocks; ++b) {
        if (blocks[(size_t) b].n_block_tokens <= 1 || blocks[(size_t) b].top_k <= 0) {
            break;
        }
        blk_len[(size_t) b] = blocks[(size_t) b].n_block_tokens - 1;
        common_speculative_dflash2_greedy_tail_prob(blocks[(size_t) b], temp, nullptr, &greedy_k[(size_t) b]);
    }
    if (blk_len[0] <= 0) {
        return tree;
    }

    struct cand_t {
        float       cum_prob;
        int32_t     parent;
        int32_t     depth;
        int32_t     block_idx;
        int32_t     slot_in_blk; // 1..blk_len[block_idx]
        int32_t     k_idx;       // 0..top_k-1, or -1 for token-recycle
        bool        on_greedy_spine;
        llama_token tok;

        bool operator<(const cand_t & o) const {
            return cum_prob < o.cum_prob;
        }
    };

    std::priority_queue<cand_t> pq;
    std::vector<float>          probs;
    std::vector<float>          node_cum_prob;
    std::vector<int32_t>        attach_nodes((size_t) n_blocks, -1);

    node_cum_prob.reserve((size_t) cap_nodes);
    tree.tokens.reserve((size_t) cap_nodes);
    tree.parents.reserve((size_t) cap_nodes);
    tree.depths.reserve((size_t) cap_nodes);

    // Root node 0 = anchor token (id_last)
    tree.tokens.push_back(id_last);
    tree.parents.push_back(-1);
    tree.depths.push_back(0);
    node_cum_prob.push_back(1.0f);
    attach_nodes[0] = 0;

    auto push_slot_children = [&](int32_t parent_idx,
                                  int32_t next_depth,
                                  int32_t block_idx,
                                  int32_t next_slot,
                                  int32_t prev_k,
                                  float   parent_prob,
                                  bool    parent_on_spine) {
        if (next_depth > max_depth || block_idx < 0 || block_idx >= n_blocks) {
            return;
        }
        const auto & blk = blocks[(size_t) block_idx];
        if (next_slot < 1 || next_slot >= blk.n_block_tokens || blk.top_k <= 0) {
            return;
        }

        const llama_token parent_tok = tree.tokens[(size_t) parent_idx];
        const llama_token grand_tok  = (tree.parents[(size_t) parent_idx] >= 0)
            ? tree.tokens[(size_t) tree.parents[(size_t) parent_idx]]
            : (prompt && !prompt->empty() ? prompt->back() : -1);

        if (prev_k >= 0) {
            const int32_t top_k  = blk.top_k;
            const int32_t tk_cap = std::min<int32_t>(top_k, 64);
            const float * row    = blk.data.data() + (size_t) next_slot * (size_t) blk.row_stride;
            const float * scores = row + top_k + (size_t) prev_k * (size_t) top_k;

            float adj_scores[64];
            float s_max = -1e30f;
            for (int32_t k = 0; k < tk_cap; ++k) {
                float sc = scores[k];
                if (enable_tts && recycle_tts) {
                    sc += recycle_tts->get_tts_bias(parent_tok, (llama_token) row[k]);
                }
                adj_scores[k] = sc;
                if (sc > s_max) s_max = sc;
            }
            probs.resize((size_t) tk_cap);
            float sum = 0.0f;
            for (int32_t k = 0; k < tk_cap; ++k) {
                probs[(size_t) k] = std::exp((adj_scores[k] - s_max) / temp);
                sum += probs[(size_t) k];
            }
            const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            const int32_t spine_k = (next_slot - 1 < (int32_t) greedy_k[(size_t) block_idx].size())
                ? greedy_k[(size_t) block_idx][(size_t) (next_slot - 1)]
                : -1;

            for (int32_t k = 0; k < tk_cap; ++k) {
                const float cp = parent_prob * (probs[(size_t) k] * inv_sum);
                const bool is_spine = parent_on_spine && (k == spine_k);
                const bool force_keep = (parent_idx == 0 && k == 0) || (is_spine && cp >= 0.0005f);
                if (cp >= 0.005f || force_keep) {
                    pq.push({ cp, parent_idx, next_depth, block_idx, next_slot, k, is_spine, (llama_token) row[k] });
                }
            }
        }

        if (enable_recycle && recycle_tts && parent_prob >= 0.15f) {
            llama_token rtok[common_token_recycle_tts::kMaxCand];
            float       rprob[common_token_recycle_tts::kMaxCand];
            const int rn = recycle_tts->query(grand_tok, parent_tok, rtok, rprob, 2);
            for (int ri = 0; ri < rn; ++ri) {
                const float cp = parent_prob * rprob[ri] * 0.85f;
                if (cp >= 0.08f) {
                    pq.push({ cp, parent_idx, next_depth, block_idx, next_slot, -1, false, rtok[ri] });
                }
            }
        }
    };

    push_slot_children(0, 1, 0, 1, 0, 1.0f, true);

    while (!pq.empty() && (int32_t) tree.tokens.size() < cap_nodes) {
        const cand_t c = pq.top();
        pq.pop();

        bool dup = false;
        for (size_t u = 1; u < tree.tokens.size(); ++u) {
            if (tree.parents[u] == c.parent && tree.tokens[u] == c.tok) {
                dup = true;
                break;
            }
        }
        if (dup) {
            continue;
        }

        const int32_t u = (int32_t) tree.tokens.size();
        tree.tokens.push_back(c.tok);
        tree.parents.push_back(c.parent);
        tree.depths.push_back(c.depth);
        node_cum_prob.push_back(c.cum_prob);

        if (c.slot_in_blk < blk_len[(size_t) c.block_idx]) {
            push_slot_children(u, c.depth + 1, c.block_idx, c.slot_in_blk + 1, c.k_idx, c.cum_prob, c.on_greedy_spine);
        } else if (c.on_greedy_spine && c.block_idx + 1 < n_blocks && blk_len[(size_t) (c.block_idx + 1)] > 0) {
            // Strictly attach Block b+1 at Block b's deepest greedy leaf `u`!
            attach_nodes[(size_t) (c.block_idx + 1)] = u;
            push_slot_children(u, c.depth + 1, c.block_idx + 1, 1, 0, c.cum_prob, true);
        }
    }

    if (canonicalize_bfs && tree.tokens.size() >= 2) {
        const size_t n_final = tree.tokens.size();
        std::vector<int32_t> order(n_final);
        for (size_t i = 0; i < n_final; ++i) order[i] = (int32_t) i;
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            return tree.depths[(size_t) a] < tree.depths[(size_t) b];
        });
        std::vector<int32_t> old_to_new(n_final, -1);
        for (size_t ni = 0; ni < n_final; ++ni) old_to_new[(size_t) order[ni]] = (int32_t) ni;

        std::vector<llama_token> n_tok(n_final);
        std::vector<int32_t>     n_par(n_final);
        std::vector<int32_t>     n_dep(n_final);
        std::vector<float>       n_cp(n_final);
        for (size_t ni = 0; ni < n_final; ++ni) {
            const size_t oi = (size_t) order[ni];
            n_tok[ni] = tree.tokens[oi];
            n_par[ni] = (tree.parents[oi] < 0) ? -1 : old_to_new[(size_t) tree.parents[oi]];
            n_dep[ni] = tree.depths[oi];
            n_cp[ni]  = node_cum_prob[oi];
        }
        tree.tokens   = std::move(n_tok);
        tree.parents  = std::move(n_par);
        tree.depths   = std::move(n_dep);
        node_cum_prob = std::move(n_cp);

        for (int32_t & an : attach_nodes) {
            if (an >= 0 && (size_t) an < n_final) {
                an = old_to_new[(size_t) an];
            } else {
                an = -1;
            }
        }
    }

    if (out_cum_probs)    *out_cum_probs    = std::move(node_cum_prob);
    if (out_attach_nodes) *out_attach_nodes = std::move(attach_nodes);
    return tree;
}

common_speculative_verify_tree common_speculative_build_stitched_dflash2_tree(
        llama_token                                                   id_last,
        const std::vector<common_speculative_dflash2_lattice_block> & blocks,
        int32_t                                                       max_nodes,
        int32_t                                                       max_depth,
        float                                                         cal_temp,
        std::vector<float>                                          * out_cum_probs,
        std::vector<int32_t>                                        * out_attach_nodes) {
    return common_speculative_build_stitched_dflash2_tree_impl(
            id_last, blocks, max_nodes, max_depth, cal_temp,
            nullptr, nullptr, false, false, true,
            out_cum_probs, out_attach_nodes);
}

common_speculative_suffix_tree_budget common_speculative_compute_suffix_tree_budget(
        bool    tgt_is_recurrent,
        int32_t max_tree_nodes,
        int32_t n_nodes_cur,
        int32_t max_depth_cur,
        int32_t dp_n_max) {
    common_speculative_suffix_tree_budget b;
    int32_t cap = tgt_is_recurrent
            ? std::min<int32_t>(max_tree_nodes, 32)
            : std::min<int32_t>(max_tree_nodes, GGML_TREE_MAX_NODES);
    if (dp_n_max > 0) {
        cap = std::min<int32_t>(cap, dp_n_max + 1);
    }
    b.tree_cap = cap;
    b.k_rem    = std::max<int32_t>(0, cap - n_nodes_cur);
    b.k_rem_d  = tgt_is_recurrent
            ? std::max<int32_t>(0, std::min<int32_t>(b.k_rem, 15 - max_depth_cur))
            : b.k_rem;
    return b;
}

// DFlash2: walks the lattice of the selector over the top-k candidates of the block
// Supports chained multi-block drafting (--spec-dflash2-blocks 1..4) with unified stitched DDTree.
struct common_speculative_impl_draft_dflash2 final : public common_speculative_impl_draft_dflash {
    int32_t selector_top_k = 0;

    // probabilistic drafting: one generator per sequence and the seed it was last seeded with (-1: reseed)
    std::vector<std::mt19937> dflash2_rng;
    std::vector<int64_t>      dflash2_seed;

    // EAGLE-Harness online hardware-adaptive tree profiler
    common_speculative_eagle_harness eagle_harness;
    std::vector<int64_t>             last_tree_draft_end_us;
    std::vector<int32_t>             last_tree_nodes;

    // Lever 4: Auto-calibrated live EVICT latency model + Online TTS + Token Recycling
    double   draft_ms_ema      = 3.0;
    double   verify_ms_v0      = 12.0; // intercept (ms)
    double   verify_ms_slope   = 2.0;  // marginal ms per extra verify node
    bool     verify_model_init = false;
    std::vector<int64_t>     last_draft_end_us;
    std::vector<int32_t>     last_tree_k;
    std::vector<size_t>      tts_obs_len;
    std::vector<llama_token> last_root_tok;
    std::vector<llama_token> last_pred_child;
    common_token_recycle_tts recycle_tts;

    // Isolated CPU snapshot of Block 0 selector lattice for zero-cost Saguaro branch seeding
    // (read-only after draft(); never touches live ctx_dft KV or hidden-state buffers).
    std::vector<common_speculative_dflash2_lattice_block> last_lattice_blk0;
    float last_cal_temp = 1.0f;

    static int32_t seed_lattice_branches_into_saguaro(
            const common_speculative_dflash2_lattice_block & blk0,
            llama_saguaro_engine                      * saguaro,
            int64_t                                          anchor_pos,
            const llama_token                         * tail_prefix,
            size_t                                           n_tail,
            size_t                                           total_len,
            uint64_t                                         pre_hash,
            int32_t                                          horizon,
            int32_t                                          max_branches,
            float                                            cal_temp) {
        if (!saguaro || !tail_prefix || n_tail == 0u || max_branches <= 0 ||
            blk0.n_block_tokens < 3 || blk0.top_k < 2 || blk0.data.empty()) {
            return 0;
        }
        const int32_t L     = blk0.n_block_tokens;
        const int32_t top_k = blk0.top_k;
        const float   temp  = std::max(0.05f, cal_temp);

        std::vector<llama_token> g_toks;
        std::vector<int32_t>     g_k;
        common_speculative_dflash2_greedy_tail_prob(blk0, temp, &g_toks, &g_k);
        if ((int32_t) g_toks.size() < L - 1 || (int32_t) g_k.size() < L - 1) {
            return 0;
        }

        struct branch_cand {
            float       prob;
            int32_t     pos;    // block slot index in [1 .. L - 2]
            int32_t     k_idx;  // candidate rank index in row `pos`
            llama_token tok;
        };
        std::vector<branch_cand> cands;
        const int32_t max_pos = std::min<int32_t>(L - 2, 8);
        cands.reserve((size_t) max_pos);

        for (int32_t pos = 1; pos <= max_pos; ++pos) {
            const int32_t prev_k = (pos == 1) ? 0 : g_k[(size_t) (pos - 2)];
            const float * row    = blk0.data.data() + (size_t) pos * (size_t) blk0.row_stride;
            const float * scores = row + top_k + (size_t) prev_k * (size_t) top_k;
            const int32_t best_k = g_k[(size_t) (pos - 1)];

            float s_max = scores[0];
            for (int32_t k = 1; k < top_k; ++k) {
                if (scores[k] > s_max) s_max = scores[k];
            }
            float sum_e = 0.0f;
            int32_t alt_k = -1;
            float   alt_s = -1e30f;
            for (int32_t k = 0; k < top_k; ++k) {
                sum_e += std::exp((scores[k] - s_max) / temp);
                if (k != best_k && scores[k] > alt_s && (llama_token) row[k] != g_toks[(size_t) (pos - 1)]) {
                    alt_s = scores[k];
                    alt_k = k;
                }
            }
            if (alt_k >= 0 && sum_e > 0.0f) {
                const float p_alt = std::exp((alt_s - s_max) / temp) / sum_e;
                if (p_alt >= 0.06f) {
                    cands.push_back({ p_alt, pos, alt_k, (llama_token) row[alt_k] });
                }
            }
        }

        if (cands.empty()) {
            return 0;
        }
        std::sort(cands.begin(), cands.end(), [](const branch_cand & a, const branch_cand & b) {
            return a.prob > b.prob;
        });

        const int32_t n_emit = std::min<int32_t>((int32_t) cands.size(), max_branches);
        std::vector<llama_token> work_tail;
        work_tail.reserve(n_tail + (size_t) L + 2u);
        int32_t seeded = 0;

        for (int32_t bi = 0; bi < n_emit; ++bi) {
            const auto & bc = cands[(size_t) bi];
            llama_saguaro_tree tree{};
            tree.n_nodes             = 1;
            tree.tokens[0]           = bc.tok;
            tree.parents[0]          = -1;
            tree.depths[0]           = 0;
            tree.probs[0]            = 1.0f;
            tree.verified_len        = bc.pos - 1;
            tree.accepted_last_token = bc.tok;
            tree.prefix_hash         = pre_hash;

            int32_t pred_k = bc.k_idx;
            for (int32_t j = bc.pos + 1; j < L && tree.n_nodes < LLAMA_SAGUARO_MAX_TREE_NODES; ++j) {
                const float * row    = blk0.data.data() + (size_t) j * (size_t) blk0.row_stride;
                const float * scores = row + top_k + (size_t) pred_k * (size_t) top_k;
                int32_t next_k = 0;
                float   s_max  = scores[0];
                for (int32_t k = 1; k < top_k; ++k) {
                    if (scores[k] > s_max) { s_max = scores[k]; next_k = k; }
                }
                float sum_e = 0.0f;
                for (int32_t k = 0; k < top_k; ++k) {
                    sum_e += std::exp((scores[k] - s_max) / temp);
                }
                const float p_next = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                const int32_t idx = tree.n_nodes++;
                tree.tokens[idx]  = (llama_token) row[next_k];
                tree.parents[idx] = idx - 1;
                tree.depths[idx]  = idx;
                tree.probs[idx]   = std::clamp(p_next, 0.05f, 1.0f);
                pred_k = next_k;
            }

            if (tree.n_nodes < 2) {
                continue;
            }

            work_tail.assign(tail_prefix, tail_prefix + n_tail);
            for (int32_t p = 0; p < bc.pos - 1; ++p) {
                work_tail.push_back(g_toks[(size_t) p]);
            }
            work_tail.push_back(bc.tok);

            const size_t   work_total = total_len + (size_t) bc.pos;
            const uint64_t post_hash  = llama_saguaro_hash_prefix_window(
                    work_tail.data(), work_tail.size(), work_total);
            llama_saguaro_put(saguaro, post_hash, 0, bc.tok, &tree);
            if (pre_hash != 0u) {
                llama_saguaro_put(saguaro, pre_hash, bc.pos - 1, bc.tok, &tree);
            }
            if (anchor_pos >= 0) {
                const uint64_t ahash = llama_saguaro_hash_anchor_outcome(
                        anchor_pos + bc.pos, work_tail.data(), work_tail.size(), horizon);
                if (ahash != post_hash) {
                    llama_saguaro_put(saguaro, ahash, 0, bc.tok, &tree);
                }
            }
            seeded++;
        }
        return seeded;
    }

    int32_t seed_saguaro_branches(
            llama_seq_id                seq_id,
            llama_saguaro_engine * saguaro,
            int64_t                     anchor_pos,
            const llama_token    * tail_prefix,
            size_t                      n_tail,
            size_t                      total_len,
            uint64_t                    pre_hash,
            int32_t                     horizon,
            int32_t                     max_branches) const override {
        if (seq_id < 0 || (size_t) seq_id >= last_lattice_blk0.size()) {
            return 0;
        }
        return seed_lattice_branches_into_saguaro(
                last_lattice_blk0[(size_t) seq_id], saguaro, anchor_pos,
                tail_prefix, n_tail, total_len, pre_hash, horizon, max_branches, last_cal_temp);
    }

    common_speculative_impl_draft_dflash2(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2)
    {
        selector_top_k = llama_model_dflash_selector_top_k(llama_get_model(this->params.ctx_dft));
        dflash2_rng.resize(n_seq);
        dflash2_seed.assign(n_seq, -1);
        last_tree_draft_end_us.assign(n_seq, 0);
        last_tree_nodes.assign(n_seq, 0);

        const char * env_eh = std::getenv("LLAMA_EAGLE_HARNESS");
        if (env_eh != nullptr && std::strcmp(env_eh, "0") == 0) {
            eagle_harness.enabled = false;
        }

        last_draft_end_us.assign(n_seq, 0);
        last_tree_k.assign(n_seq, 0);
        tts_obs_len.assign(n_seq, 0);
        last_root_tok.assign(n_seq, -1);
        last_pred_child.assign(n_seq, -1);
        last_lattice_blk0.resize(n_seq);

        const int32_t n_blocks_cfg = std::clamp<int32_t>(params.draft.dflash2_blocks, 1, 4);
        // When the user did not explicitly set --spec-draft-n-max, default to the model's full trained block size
        // instead of the generic draft-simple default (3).
        if (!params.n_max_set && block_size > 1) {
            this->params.n_max = (block_size - 1) * n_blocks_cfg;
        }
        // DFlash2 reads its selector lattice from h_nextn and never consumes raw logits.
        // Relax n_draft_max across chained blocks while clamping each individual forward pass to <= block_size.
        init({
            /* .n_draft_max      = */ (block_size - 1) * n_blocks_cfg,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ false,
        });
    }

    bool get_live_verify_model(double & v0, double & slope) const override {
        if (!verify_model_init) {
            return false;
        }
        v0    = verify_ms_v0;
        slope = verify_ms_slope;
        return true;
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            // reseed per request rather than per round, or two identical requests differ
            dflash2_seed[seq_id]           = -1;
            last_tree_draft_end_us[seq_id] = 0;
            last_tree_nodes[seq_id]        = 0;
            last_draft_end_us[seq_id]      = 0;
            last_tree_k[seq_id]            = 0;
            tts_obs_len[seq_id]            = 0;
            last_root_tok[seq_id]          = -1;
            last_pred_child[seq_id]        = -1;
            if ((size_t) seq_id < last_lattice_blk0.size()) {
                last_lattice_blk0[(size_t) seq_id] = {};
            }
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            if (!is_other) {
                const int64_t t_end = last_tree_draft_end_us[seq_id];
                const int32_t nodes = last_tree_nodes[seq_id];
                if (t_end > 0 && nodes >= 2) {
                    const int64_t now_us = ggml_time_us();
                    const double verify_ms = (double) (now_us - t_end) / 1000.0;
                    eagle_harness.observe_verify_ms(nodes, verify_ms);
                }
            }
            last_tree_draft_end_us[seq_id] = 0;
            last_tree_nodes[seq_id]        = 0;
        }
        common_speculative_impl_draft_dflash::accept(seq_id, n_accepted, is_other);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        const int32_t n_blocks_cfg    = std::clamp<int32_t>(params.dflash2_blocks, 1, 4);
        const int32_t per_block_draft = std::max<int32_t>(1, block_size - 1);
        const float   cal_temp        = std::max(0.05f, params.tree_temp);
        const int32_t row_used        = selector_top_k + selector_top_k * selector_top_k;

        batch.clear();

        // Block 0: build one batch holding every drafting sequence's first noise block (<= block_size tokens)
        // Auto-gate DFlash2 above context crossover where batched verify KV scan overtakes decode
        // (default 32768; override with LLAMA_DFLASH_MAX_CTX, 0=unlimited).
        static const int64_t dflash_max_ctx = []() -> int64_t {
            const char * v = std::getenv("LLAMA_DFLASH_MAX_CTX");
            if (v && v[0] != '\0') {
                return std::max<int64_t>(0, std::atoll(v));
            }
            return 0;
        }();
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }
            if (dflash_max_ctx > 0 && (int64_t) dp.pos0 > dflash_max_ctx) {
                continue;
            }

            last_tree_draft_end_us[seq_id] = 0;
            last_tree_nodes[seq_id]        = 0;

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;
            const int32_t n_draft_0 = std::min<int32_t>(per_block_draft, params.n_max);
            const int32_t n_block_tokens = n_draft_0 + 1; // strictly <= block_size
            if ((uint64_t) dp.pos0 + (uint64_t) n_block_tokens > llama_n_ctx_seq(ctx_dft)) {
                continue;
            }
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        int32_t n_active_seqs = 0;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] >= 0) {
                n_active_seqs++;
            }
        }

        // Lever 4: Update live verify timing EMA + Online TTS & Token Recycling from newly committed target tokens
        static const bool enable_tts = []() {
            const char * v = std::getenv("LLAMA_DFLASH2_TTS");
            return !v || v[0] != '0';
        }();
        static const bool enable_recycle = []() {
            const char * v = std::getenv("LLAMA_TOKEN_RECYCLE");
            return !v || v[0] != '0';
        }();
        static const bool enable_auto_evict = []() {
            const char * v = std::getenv("LLAMA_DDTREE_AUTO_EVICT");
            return !v || v[0] != '0';
        }();

        const int64_t t_pre_draft = ggml_time_us();
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) continue;
            auto & dp = dparams[seq_id];
            if (last_draft_end_us[seq_id] > 0 && last_tree_k[seq_id] >= 2) {
                const double obs_v_ms = (double) (t_pre_draft - last_draft_end_us[seq_id]) / 1000.0;
                if (obs_v_ms > 0.5 && obs_v_ms < 250.0) {
                    const double k = (double) last_tree_k[seq_id];
                    if (!verify_model_init) {
                        verify_ms_v0      = obs_v_ms * 0.45;
                        verify_ms_slope   = (obs_v_ms * 0.55) / std::max(1.0, k);
                        verify_model_init = true;
                    } else {
                        const double pred = verify_ms_v0 + verify_ms_slope * k;
                        const double err  = obs_v_ms - pred;
                        const double denom = 1.0 + 0.04 * k * k;
                        verify_ms_v0    = std::clamp(verify_ms_v0    + 0.15 * err / denom, 1.0, 120.0);
                        verify_ms_slope = std::clamp(verify_ms_slope + 0.15 * err * (0.04 * k) / denom, 0.10, 8.0);
                    }
                }
            }
            if ((enable_tts || enable_recycle) && dp.prompt != nullptr) {
                const auto & pr = *dp.prompt;
                const size_t n_pr = pr.size();
                if (tts_obs_len[seq_id] > n_pr) {
                    tts_obs_len[seq_id] = 0;
                }
                const size_t start = (tts_obs_len[seq_id] > 0) ? tts_obs_len[seq_id] : (n_pr > 64 ? n_pr - 64 : 0);
                for (size_t i = start; i < n_pr; ++i) {
                    const llama_token cur_t = pr[i];
                    if (i >= 1) {
                        recycle_tts.observe_transition(pr[i - 1], cur_t, enable_tts ? 0.25f : 0.0f);
                    }
                    if (i >= 2 && enable_recycle) {
                        recycle_tts.observe_trigram(pr[i - 2], pr[i - 1], cur_t);
                    }
                }
                if (n_pr >= 1) {
                    const llama_token prev_t = pr[n_pr - 1];
                    recycle_tts.observe_transition(prev_t, dp.id_last, enable_tts ? 0.45f : 0.0f);
                    if (n_pr >= 2 && enable_recycle) {
                        recycle_tts.observe_trigram(pr[n_pr - 2], prev_t, dp.id_last);
                    }
                }
                if (enable_tts && last_root_tok[seq_id] >= 0 && last_pred_child[seq_id] >= 0 && n_pr > start) {
                    const llama_token actual_first = (start < n_pr) ? pr[start] : dp.id_last;
                    if (actual_first != last_pred_child[seq_id]) {
                        recycle_tts.penalize_rejection(last_root_tok[seq_id], last_pred_child[seq_id], -0.35f);
                        recycle_tts.observe_transition(last_root_tok[seq_id], actual_first, 0.55f);
                    }
                }
                tts_obs_len[seq_id] = n_pr;
            }
        }

        // Decode Block 0 noise block in a single batch
        const int64_t t_dft0 = ggml_time_us();
        llama_batch_ext * b0 = batch.get();
        llama_batch_ext_set_allow_pos_overlap(b0, params.dflow_enabled);
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, b0);
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        // Optional 2-step iterative remasking (DFlash-3 / Fast-dLLM style):
        // Unmask high-confidence prefix tokens from Pass 1 and re-denoise remaining slots
        // over the same KV cache, keeping Pass 1's sharp lattice on already-unmasked prefix slots
        // while using Pass 2's sharpened conditional lattice on the remasked suffix.
        std::vector<float> remask_saved_lat1;
        int32_t            remask_prefix_len = 0;
        if (params.remask_thresh > 0.0f && n_active_seqs == 1) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_block_beg[seq_id] < 0) continue;
                const auto & dp = dparams[seq_id];
                const int32_t beg            = i_block_beg[seq_id];
                const int32_t n_block_tokens = n_block[seq_id];
                const float * lat1 = llama_get_embeddings_nextn(ctx_dft);
                if (lat1 && n_block_tokens >= 3 && selector_top_k > 0) {
                    std::vector<llama_token> pass2_toks((size_t) n_block_tokens, mask_token_id);
                    pass2_toks[0] = dp.id_last;
                    int32_t n_unmasked = 0;
                    int32_t prev_k = 0;
                    const int32_t tk_cap = std::min<int32_t>(selector_top_k, 64);
                    for (int32_t pos = 1; pos < n_block_tokens - 1; ++pos) {
                        const float * row    = lat1 + (size_t) (beg + pos) * n_embd_dec;
                        const float * scores = row + selector_top_k + (size_t) prev_k * selector_top_k;
                        int32_t best_k = 0;
                        float   s_max  = scores[0];
                        for (int32_t k = 1; k < tk_cap; ++k) {
                            if (scores[k] > s_max) { s_max = scores[k]; best_k = k; }
                        }
                        float sum_e = 0.0f;
                        for (int32_t k = 0; k < tk_cap; ++k) {
                            sum_e += std::exp(scores[k] - s_max);
                        }
                        const float p_best = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                        if (p_best >= params.remask_thresh) {
                            pass2_toks[(size_t) pos] = (llama_token) row[best_k];
                            prev_k = best_k;
                            n_unmasked++;
                        } else {
                            break;
                        }
                    }
                    if (n_unmasked >= 1 && n_unmasked < n_block_tokens - 2) {
                        remask_saved_lat1.assign(
                                lat1 + (size_t) beg * n_embd_dec,
                                lat1 + (size_t) (beg + n_unmasked + 1) * n_embd_dec);
                        remask_prefix_len = n_unmasked;

                        const int32_t n = (int32_t) dp.pos0;
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, n, -1);

                        batch.clear();
                        for (int32_t i = 0; i < n_block_tokens; ++i) {
                            batch.add(pass2_toks[(size_t) i], n + i, seq_id, false);
                        }
                        {
                            llama_batch_ext * b_rm = batch.get();
                            llama_batch_ext_set_allow_pos_overlap(b_rm, params.dflow_enabled);
                            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, b_rm);
                        }
                        if (ret != 0) {
                            LOG_WRN("%s: remask pass 2 llama_process returned %d (falling back to pass 1)\n", __func__, ret);
                            remask_prefix_len = 0;
                            remask_saved_lat1.clear();
                        }
                    }
                }
            }
        }

        const float * lattice_0 = llama_get_embeddings_nextn(ctx_dft);
        GGML_ASSERT(lattice_0 && "DFlash2 selector produced no lattice");

        // Store Block 0 lattice per sequence (compact width = row_used) + compute greedy leaf & P_tail
        std::vector<std::vector<common_speculative_dflash2_lattice_block>> lattice_blocks(n_seq);
        std::vector<llama_token> chain_anchor(n_seq, LLAMA_TOKEN_NULL);
        std::vector<float>       chain_tail_p(n_seq, 0.0f);
        std::vector<bool>        chain_alive(n_seq, false);

        auto copy_lattice_block = [&](const float * src_lattice, int32_t beg, int32_t n_tok, bool apply_remask_splice = false) {
            common_speculative_dflash2_lattice_block blk;
            blk.n_block_tokens = n_tok;
            blk.top_k          = selector_top_k;
            blk.row_stride     = row_used;
            blk.data.resize((size_t) n_tok * (size_t) row_used);
            for (int32_t i = 0; i < n_tok; ++i) {
                const bool use_lat1 = apply_remask_splice && remask_prefix_len > 0 && i <= remask_prefix_len;
                const float * src_row = use_lat1
                    ? (remask_saved_lat1.data() + (size_t) i * (size_t) n_embd_dec)
                    : (src_lattice + (size_t) (beg + i) * (size_t) n_embd_dec);
                std::memcpy(blk.data.data() + (size_t) i * (size_t) row_used,
                            src_row,
                            (size_t) row_used * sizeof(float));
            }
            // At the Pass-1 -> Pass-2 splice boundary (row remask_prefix_len + 1), remap prev_k
            // transition rows from Pass-2's previous row token order to Pass-1's previous row token order.
            if (apply_remask_splice && remask_prefix_len > 0 && remask_prefix_len + 1 < n_tok && selector_top_k > 0) {
                const int32_t splice_i = remask_prefix_len + 1;
                const float * prev_lat1_row = remask_saved_lat1.data() + (size_t) remask_prefix_len * (size_t) n_embd_dec;
                const float * prev_lat2_row = src_lattice + (size_t) (beg + remask_prefix_len) * (size_t) n_embd_dec;
                const float * orig_row      = src_lattice + (size_t) (beg + splice_i) * (size_t) n_embd_dec;
                float       * dst_row       = blk.data.data() + (size_t) splice_i * (size_t) row_used;
                for (int32_t pk1 = 0; pk1 < selector_top_k; ++pk1) {
                    const llama_token ptok = (llama_token) prev_lat1_row[pk1];
                    int32_t pk2 = 0;
                    for (int32_t k2 = 0; k2 < selector_top_k; ++k2) {
                        if ((llama_token) prev_lat2_row[k2] == ptok) {
                            pk2 = k2;
                            break;
                        }
                    }
                    std::memcpy(dst_row  + selector_top_k + (size_t) pk1 * (size_t) selector_top_k,
                                orig_row + selector_top_k + (size_t) pk2 * (size_t) selector_top_k,
                                (size_t) selector_top_k * sizeof(float));
                }
            }
            return blk;
        };

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto blk0 = copy_lattice_block(lattice_0, i_block_beg[seq_id], n_block[seq_id], /*apply_remask_splice=*/true);
            if ((size_t) seq_id < last_lattice_blk0.size()) {
                last_lattice_blk0[(size_t) seq_id] = blk0;
                last_cal_temp                      = cal_temp;
            }
            if (n_blocks_cfg >= 2) {
                std::vector<llama_token> g_toks;
                const float p_tail = common_speculative_dflash2_greedy_tail_prob(blk0, cal_temp, &g_toks);
                chain_tail_p[seq_id] = p_tail;
                if (!g_toks.empty() && n_block[seq_id] == block_size) {
                    chain_anchor[seq_id] = g_toks.back();
                    chain_alive[seq_id]  = true;
                }
            }
            lattice_blocks[seq_id].push_back(std::move(blk0));
        }

        // Chained Multi-Block DFlash2 (Blocks 1..n_blocks_cfg-1):
        // When P_tail >= dflash2_chain_p_min, keep previous block K/V at pos0..pos_anchor_b-1,
        // trim pos_anchor_b.., and run Block b anchored at Block b-1's deepest greedy leaf.
        if (n_blocks_cfg >= 2) {
            for (int32_t blk_i = 1; blk_i < n_blocks_cfg; ++blk_i) {
                batch.clear();
                std::vector<int32_t> i_cbeg(n_seq, -1);
                std::vector<int32_t> n_cblk(n_seq,  0);

                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (!chain_alive[seq_id] || i_block_beg[seq_id] < 0) {
                        continue;
                    }
                    auto & dp = dparams[seq_id];
                    const bool sample = params.probabilistic && dp.result_q;
                    if (sample) {
                        chain_alive[seq_id] = false;
                        continue;
                    }
                    // Adaptive tail-probability gate: skip Block 2+ when tail confidence is low
                    if (chain_tail_p[seq_id] < params.dflash2_chain_p_min) {
                        chain_alive[seq_id] = false;
                        continue;
                    }

                    const int32_t drafted_so_far = blk_i * per_block_draft;
                    const int32_t rem_cfg        = params.n_max - drafted_so_far;
                    if (rem_cfg <= 0) {
                        chain_alive[seq_id] = false;
                        continue;
                    }
                    if (dp.n_max > 0 && drafted_so_far >= dp.n_max) {
                        chain_alive[seq_id] = false;
                        continue;
                    }
                    // For tree mode, ensure tree node budget has space past the previous block's greedy spine
                    if (dp.result_tree != nullptr && params.tree_nodes >= 2) {
                        const int32_t cap_nodes = std::min<int32_t>(GGML_TREE_MAX_NODES, params.tree_nodes);
                        if (drafted_so_far + 2 > cap_nodes) {
                            chain_alive[seq_id] = false;
                            continue;
                        }
                    }

                    const int32_t n_draft_b      = std::min<int32_t>(per_block_draft, rem_cfg);
                    const int32_t n_block_tokens = n_draft_b + 1; // strictly <= block_size
                    const llama_pos pos_anchor_b = dp.pos0 + drafted_so_far;
                    if ((uint64_t) pos_anchor_b + (uint64_t) n_block_tokens > llama_n_ctx_seq(ctx_dft)) {
                        chain_alive[seq_id] = false;
                        continue;
                    }

                    // Keep Block 0..blk_i-1 K/V at pos0..pos_anchor_b-1, trim pos_anchor_b..
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pos_anchor_b, -1);

                    i_cbeg[seq_id] = batch.size();
                    n_cblk[seq_id] = n_block_tokens;
                    for (int32_t i = 0; i < n_block_tokens; ++i) {
                        batch.add(i == 0 ? chain_anchor[seq_id] : mask_token_id, pos_anchor_b + i, seq_id, false);
                    }
                }

                if (batch.size() == 0) {
                    break;
                }

                llama_batch_ext * bb = batch.get();
                llama_batch_ext_set_allow_pos_overlap(bb, params.dflow_enabled);
                const int rc_b = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, bb);
                if (rc_b != 0) {
                    LOG_WRN("%s: chained llama_process blk=%d returned %d\n", __func__, blk_i, rc_b);
                    break;
                }

                const float * lattice_b = llama_get_embeddings_nextn(ctx_dft);
                if (!lattice_b) {
                    break;
                }

                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_cbeg[seq_id] < 0) {
                        continue;
                    }
                    auto blkb = copy_lattice_block(lattice_b, i_cbeg[seq_id], n_cblk[seq_id]);
                    std::vector<llama_token> g_toks;
                    const float p_blk = common_speculative_dflash2_greedy_tail_prob(blkb, cal_temp, &g_toks);
                    chain_tail_p[seq_id] *= p_blk;
                    if (!g_toks.empty() && n_cblk[seq_id] == block_size) {
                        chain_anchor[seq_id] = g_toks.back();
                    } else {
                        chain_alive[seq_id] = false;
                    }
                    lattice_blocks[seq_id].push_back(std::move(blkb));
                }
            }
        }

        const double dft_ms = (double) (ggml_time_us() - t_dft0) / 1000.0;
        if (dft_ms > 0.05 && dft_ms < 100.0) {
            draft_ms_ema = 0.80 * draft_ms_ema + 0.20 * dft_ms;
        }
        eagle_harness.observe_draft_ms(dft_ms);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0 || lattice_blocks[seq_id].empty()) {
                continue;
            }
            auto & dp = dparams[seq_id];
            auto & result = *dp.result;
            const auto & seq_blks = lattice_blocks[seq_id];

            // DFlash2 can instead sample each step and hand q to the verifier for rejection sampling
            const bool sample = params.probabilistic && dp.result_q;

            // Training-free DDTree: build ONE unified BFS priority-queue DDTree across lattice_blocks[0..M-1]
            // rooted at root=0 with Block 2+ children expanding strictly from attach_node[b].
            if (dp.result_tree != nullptr && params.tree_nodes >= 2 && !sample) {
                auto & tree = *dp.result_tree;
                tree.clear();

                int32_t total_depth = 0;
                for (const auto & b : seq_blks) {
                    total_depth += std::max<int32_t>(0, b.n_block_tokens - 1);
                }
                const int32_t max_depth = std::min<int32_t>(total_depth, dp.n_max > 0 ? dp.n_max : total_depth);
                const int32_t n_max_cap = std::min<int32_t>(GGML_TREE_MAX_NODES, params.tree_nodes);
                const int32_t max_nodes = n_max_cap;

                if (max_depth >= 1 && max_nodes >= 2 && selector_top_k > 0) {
                    std::vector<float> node_cum_prob;
                    tree = common_speculative_build_stitched_dflash2_tree_impl(
                            dp.id_last, seq_blks, max_nodes, max_depth, cal_temp,
                            dp.prompt, &recycle_tts, enable_tts, enable_recycle,
                            /*canonicalize_bfs=*/false, &node_cum_prob, nullptr);

                    // MoE-aware Auto-EVICT pruning (Lever 4) with EAGLE-Harness hardware-adaptive fallback
                    static const bool fixed_budget = (std::getenv("LLAMA_DDTREE_FIXED") != nullptr);
                    const int32_t n_built = (int32_t) tree.tokens.size();
                    int32_t target_k = n_built;
                    if (!fixed_budget && n_built > 4) {
                        int32_t best_k = n_built;
                        if (enable_auto_evict && verify_model_init) {
                            auto verify_ms = [&](int32_t k) -> double {
                                return std::max(1.0, verify_ms_v0 + verify_ms_slope * (double) k);
                            };
                            const double cur_draft_ms = draft_ms_ema;
                            const int32_t min_k = 4;
                            double exp_tok   = 1.0;
                            double best_rate = -1.0;
                            best_k = std::min<int32_t>(min_k, n_built);
                            for (int32_t k = 2; k <= n_built; ++k) {
                                exp_tok += (double) node_cum_prob[(size_t) (k - 1)];
                                if (k >= min_k) {
                                    const double rate = exp_tok / (cur_draft_ms + verify_ms(k));
                                    if (rate > best_rate) {
                                        best_rate = rate;
                                        best_k    = k;
                                    }
                                }
                            }
                        } else if (eagle_harness.enabled && n_built > 8) {
                            best_k = eagle_harness.select_tree_size(node_cum_prob, max_nodes, n_active_seqs);
                        }
                        target_k = std::clamp<int32_t>(best_k, 2, n_built);
                    }

                    // Pillar 1: EcoSpec (arXiv:2607.12696) expert-reuse-aware subtree selection
                    bool ecospec_pruned = false;
                    if (ecospec_params.enabled && n_built >= 2) {
                        llama_ecospec_predictor * pred = ensure_ecospec_predictor();
                        if (pred != nullptr) {
                            const int32_t eco_cap = std::clamp<int32_t>(target_k, 2, std::min<int32_t>(max_nodes, n_built));
                            common_speculative_ecospec_prune_stats es_stats{};
                            if (common_speculative_ecospec_prune_tree(pred, tree, node_cum_prob, ecospec_params, eco_cap, &es_stats)) {
                                ecospec_pruned        = true;
                                ecospec_calls        += 1;
                                ecospec_exp_sel_sum  += (double) es_stats.avg_unique_experts_selected;
                                ecospec_exp_base_sum += (double) es_stats.avg_unique_experts_baseline;
                            }
                        }
                    }

                    if (!ecospec_pruned && target_k < n_built) {
                        tree.tokens.resize((size_t) target_k);
                        tree.parents.resize((size_t) target_k);
                        tree.depths.resize((size_t) target_k);
                    }

                    last_root_tok[seq_id]     = dp.id_last;
                    last_pred_child[seq_id]   = (tree.tokens.size() >= 2) ? tree.tokens[1] : -1;
                    last_tree_k[seq_id]       = (int32_t) tree.tokens.size();
                    last_draft_end_us[seq_id] = ggml_time_us();

                    // Canonicalize into depth-major (BFS) order so positions pos0 + depth[u]
                    // are monotonically non-decreasing for llama_batch_allocr while preserving
                    // strict topological order parents[u] < u!
                    const size_t n_final = tree.tokens.size();
                    if (n_final >= 2) {
                        std::vector<int32_t> order(n_final);
                        for (size_t i = 0; i < n_final; ++i) order[i] = (int32_t) i;
                        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
                            return tree.depths[a] < tree.depths[b];
                        });
                        std::vector<int32_t> old_to_new(n_final, -1);
                        for (size_t ni = 0; ni < n_final; ++ni) old_to_new[order[ni]] = (int32_t) ni;
                        std::vector<llama_token> n_tok(n_final);
                        std::vector<int32_t>     n_par(n_final);
                        std::vector<int32_t>     n_dep(n_final);
                        for (size_t ni = 0; ni < n_final; ++ni) {
                            const int32_t oi = order[ni];
                            n_tok[ni] = tree.tokens[oi];
                            n_par[ni] = (tree.parents[oi] < 0) ? -1 : old_to_new[tree.parents[oi]];
                            n_dep[ni] = tree.depths[oi];
                        }
                        tree.tokens  = std::move(n_tok);
                        tree.parents = std::move(n_par);
                        tree.depths  = std::move(n_dep);
                    }

                    if ((int32_t) tree.tokens.size() - 1 < params.n_min) {
                        tree.clear();
                        last_tree_draft_end_us[seq_id] = 0;
                        last_tree_nodes[seq_id]        = 0;
                    } else {
                        last_tree_draft_end_us[seq_id] = ggml_time_us();
                        last_tree_nodes[seq_id]        = (int32_t) tree.tokens.size();
                    }
                    continue;
                }
            }

            // greedy keeps temperature 1, sampling uses the target's
            const float temp = sample ? dp.temp : 1.0f;

            if (sample && dflash2_seed[seq_id] != dp.seed) {
                dflash2_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                dflash2_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            std::vector<float>   probs;
            std::vector<int32_t> sorted_idx;

            bool stop_early = false;
            for (size_t b = 0; b < seq_blks.size() && !stop_early; ++b) {
                const auto & blk = seq_blks[b];
                const int32_t top_k = blk.top_k;
                int32_t predecessor = 0;
                for (int32_t i = 1; i < blk.n_block_tokens; ++i) {
                    if ((int32_t) result.size() >= params.n_max) {
                        stop_early = true;
                        break;
                    }
                    const float * row    = blk.data.data() + (size_t) i * (size_t) blk.row_stride;
                    const float * scores = row + top_k + (size_t) predecessor * (size_t) top_k;

                    predecessor = (int32_t) std::distance(scores,
                            std::max_element(scores, scores + top_k));
                    if (params.p_min > 0.0f || sample) {
                        // softmax(scores / temp) at the argmax, i.e. 1 / sum(exp((s_k - s_max) / temp))
                        probs.resize((size_t) top_k);
                        float sum = 0.0f;
                        for (int32_t k = 0; k < top_k; ++k) {
                            probs[(size_t) k] = std::exp((scores[k] - scores[predecessor]) / temp);
                            sum += probs[(size_t) k];
                        }
                        if (1.0f / sum < params.p_min) {
                            stop_early = true;
                            break;
                        }
                        for (int32_t k = 0; k < top_k; ++k) {
                            probs[(size_t) k] /= sum;
                        }
                    }
                    if (sample) {
                        // ggml_top_k leaves candidates unordered, so walk them by token id to keep a seed's draft stable
                        sorted_idx.resize((size_t) top_k);
                        for (int32_t k = 0; k < top_k; ++k) {
                            sorted_idx[(size_t) k] = k;
                        }
                        std::sort(sorted_idx.begin(), sorted_idx.end(), [row](int32_t a, int32_t b) { return row[a] < row[b]; });

                        // a round-off overshoot keeps the argmax, which has q > 0
                        double u = std::uniform_real_distribution<double>(0.0, 1.0)(dflash2_rng[seq_id]);
                        for (const int32_t k : sorted_idx) {
                            u -= probs[(size_t) k];
                            if (u < 0.0) {
                                predecessor = k;
                                break;
                            }
                        }

                        auto & q = dp.result_q->emplace_back();
                        q.reserve((size_t) top_k);
                        for (int32_t k = 0; k < top_k; ++k) {
                            q.push_back({ (llama_token) row[k], scores[k], probs[(size_t) k] });
                        }
                    }
                    result.push_back((llama_token) row[predecessor]);
                }
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
                if (sample) {
                    dp.result_q->clear();
                }
            }
        }
    }
};

// LiliCorr: walks the lattice of the scorer over the top-k candidates of the block, which reads the
// context features of the anchor; they come back from the injection and are kept per sequence
struct common_speculative_impl_draft_lilicorr final : public common_speculative_impl_draft_dflash {
    int32_t lilicorr_top_k = 0;

    // context features of the last lilicorr_rows positions of each sequence, indexed by position
    size_t lilicorr_rows = 0;
    std::vector<float> lilicorr_embd;
    std::vector<llama_pos> lilicorr_pos;

    common_speculative_impl_draft_lilicorr(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR)
    {
        char lilicorr_meta[32] = {};
        lilicorr_top_k = llama_model_meta_val_str(llama_get_model(this->params.ctx_dft), "lilicorr.candidate_topk", lilicorr_meta, sizeof(lilicorr_meta)) >= 0
                ? std::atoi(lilicorr_meta) : 0;
        lilicorr_rows = (size_t) block_size + 1;
        const size_t lilicorr_slots = (size_t) n_seq * lilicorr_rows;
        lilicorr_embd.resize(lilicorr_slots * (size_t) n_embd_dec);
        lilicorr_pos.assign(lilicorr_slots, -1);

        // the context features are read back from h_nextn after a host copy injection
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ false,
            /* .nextn_masked     = */ false,
        });
    }

protected:
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        // Ordinary DFlash can write to the KV cache, but LiliCorr needs to store embeddings across sequences.
        const float * projected = llama_get_embeddings_nextn(params.ctx_dft);
        if (projected) {
            const size_t seq_offset = (size_t) seq_id * lilicorr_rows;
            const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos pos = batch_inject.tokens[i].pos[0];
                if (pos < pos_min) {
                    continue;
                }
                const size_t slot = seq_offset + (size_t) pos % lilicorr_rows;
                std::memcpy(lilicorr_embd.data() + slot * (size_t) n_embd_dec,
                        projected + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
                lilicorr_pos[slot] = pos;
            }
        }
    }

public:
    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts, all blocks have the same size
        std::vector<int32_t> i_block_beg(n_seq, -1);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            // the scorer reads a full block
            i_block_beg[seq_id] = batch.size();
            for (int32_t i = 0; i < block_size; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
                // For LiliCorr drafting batch, set state embeddings for use in the associated transformer head.
                const llama_pos pos = dp.pos0 - 1;
                const size_t slot = (size_t) seq_id * lilicorr_rows + (size_t) pos % lilicorr_rows;
                batch.set_embd_state(idx, { lilicorr_embd.data() + slot * (size_t) n_embd_dec, 1, (size_t) n_embd_dec });
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg = i_block_beg[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "LiliCorr scorer produced no lattice");

            int32_t predecessor = 0;
            for (int32_t i = 1; i < params.n_max + 1; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = lilicorr_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f) {
                    // softmax(scores) at the argmax, i.e. 1 / sum(exp(s_k - s_max))
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        sum += std::exp(scores[k] - scores[predecessor]);
                    }
                    if (1.0f / sum < params.p_min) {
                        break;
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }
};

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    common_batch batch;

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;

    // target h rows on the device (llama_set_embeddings_nextn_dev): the catch-up in process() reads row k - 1 of the last
    // target decode in place, and row n_batch_tgt + seq_id for the first token of seq_id, uploaded from pending_h
    // pending_h stays on the host: process() and accept() fetch it before the next target decode overwrites the rows
    bool    dev_rows    = false;
    int32_t n_batch_tgt = 0;
    std::vector<int32_t> verify_row0; // [n_seq] device row of the first verify row, see verify_h_rows

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_nextn(llama_get_model(ctx_dft));
        GGML_ASSERT(n_embd == llama_model_n_embd_nextn(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt;
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ is_mem_shared);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }
        this->n_max = this->params.n_max;

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);

        n_batch_tgt = (int32_t) llama_n_batch(ctx_tgt);
        verify_row0.assign(n_seq, -1);

        // shared memory and chained heads keep the host rows
        if (!is_mem_shared && !chain_heads) {
            dev_rows = llama_set_embeddings_nextn_dev(ctx_tgt, true) && llama_set_ctx_state_src(ctx_dft, ctx_tgt);
            if (!dev_rows) {
                llama_set_ctx_state_src(ctx_dft, nullptr);
                llama_set_embeddings_nextn_dev(ctx_tgt, false);
            }
        }
        SPC_TRC("- target h rows on the device: %s\n", dev_rows ? "yes" : "no");
    }

    ~common_speculative_impl_draft_mtp() override {
        auto * ctx_dft = this->params.ctx_dft;
        if (dev_rows) {
            llama_set_ctx_state_src(ctx_dft, nullptr);
            llama_set_embeddings_nextn_dev(this->params.ctx_tgt, false);
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);

        if (pos_max < N - 1 && !is_mem_shared) {
            SPC_WRN("ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / output flag on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() && !batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // remember the first and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (batch_in.tokens[k].seq_id == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared) {
            batch.clear();

            // pair each token with the tgt embedding shifted right by one position, and
            // the first token of each sequence with the pending embedding from a previous run
            // assumes that the tokens in the batch are sequential for each sequence
            // i.e. we cannot have seq_id like this: [0, 0, 0, 1, 1, 0, 1, 1]
            //                                                       ^--- this is a problem
            // TODO:this is generally true, but would be nice to assert it
            if (dev_rows) {
                GGML_ASSERT(n_tokens <= n_batch_tgt && "the target batch exceeds the h_nextn device buffer");
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] >= 0) {
                        llama_set_embeddings_nextn_rows(ctx_tgt, n_batch_tgt + seq_id, 1, pending_h[seq_id].data());
                    }
                }
            }

            const float * h_tgt = dev_rows ? nullptr : llama_get_embeddings_nextn(ctx_tgt);

            for (int k = 0; k < n_tokens; ++k) {
                const auto & t = batch_in.tokens[k];

                const llama_seq_id seq_id = t.seq_id;

                // vision tokens carry an embedding instead of an id
                const int32_t idx = t.id != LLAMA_TOKEN_NULL
                    ? batch.add(t.id, t.pos[0], seq_id, false)
                    : batch.add_embd(t.embd, t.pos.data(), seq_id, false);

                if (dev_rows) {
                    batch.set_embd_state_row(idx, k == i_batch_beg[seq_id] ? n_batch_tgt + seq_id : k - 1);
                    continue;
                }

                const float * h_row = k == i_batch_beg[seq_id]
                    ? pending_h[seq_id].data()
                    : h_tgt + (size_t) (k - 1) * n_embd;

                batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
            }

            auto * mem_dft = llama_get_memory(ctx_dft);

            bool ok = true;
            for (int head = 0; head < n_mtp_layers; ++head) {
                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (i_batch_beg[seq_id] < 0) {
                            continue;
                        }
                        llama_memory_seq_rm(mem_dft, seq_id, batch_in.tokens[i_batch_beg[seq_id]].pos[0], -1);
                    }
                    llama_set_nextn_layer_offset(ctx_dft, head);
                }

                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (rc != 0) {
                    SPC_ERR("llama_process(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                            head, (int) rc, (int) batch_in.tokens[0].pos[0]);
                    ok = false;
                    break;
                }
            }

            if (chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
            }
            if (!ok) {
                return false;
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            if (is_mem_shared && !batch_in.tokens[i_batch_end[seq_id]].output) {
                verify_h_rows[seq_id] = 0;
                continue;
            }

            const bool all_rows_output = std::all_of(
                    batch_in.tokens.begin() + i_batch_beg[seq_id],
                    batch_in.tokens.begin() + i_batch_end[seq_id] + 1,
                    [](const common_batch::token & token) { return token.output; });
            const int32_t h_rows = is_mem_shared && !all_rows_output ? 1 : n_rows;
            const int32_t h_offset = is_mem_shared && !all_rows_output ? i_batch_end[seq_id] : i_batch_beg[seq_id];

            verify_h_rows[seq_id] = h_rows;

            if (dev_rows) {
                // the rows stay on the device until the next target decode, only the pending row comes to the host
                verify_row0[seq_id] = h_offset;
                llama_get_embeddings_nextn_rows(ctx_tgt, h_offset + h_rows - 1, 1, pending_h[seq_id].data());
                continue;
            }

            verify_h[seq_id].resize((size_t) h_rows * n_embd);

            for (int32_t i = 0; i < h_rows; ++i) {
                const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, h_offset + i);
                std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
            }

            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (h_rows - 1) * n_embd, row_bytes);
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
            batch.set_embd_state(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });

            i_last[seq_id] = idx;

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        int i = 0;

        while (n_drafting > 0) {
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < pos0
            // (prompt + accepted prefix) — nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is pos0, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].pos0, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        const int32_t idx = batch.add(tok, dp.pos0 + t, seq_id, t == n_rows - 1);
                        batch.set_embd_state(idx, { chain_h[seq_id].data() + (size_t) t * n_embd, 1, (size_t) n_embd });
                        i_last[seq_id] = idx;
                    }
                } else if (is_mem_shared) {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    const int32_t idx = batch.add(id, dp.pos0, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                } else {
                    const int32_t idx = batch.add(id, dp.pos0 + i + 1, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                }
            }

            if (batch.size() == 0) {
                break;
            }

            ++i;
        }

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        if (dev_rows) {
            // process() already fetched the last row
            if (i_h != n_rows - 1) {
                llama_get_embeddings_nextn_rows(params.ctx_tgt, verify_row0[seq_id] + i_h, 1, pending_h[seq_id].data());
            }
            return;
        }
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        data.resize(row_bytes);
        std::memcpy(data.data(), pending_h[seq_id].data(), row_bytes);
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        if (data.size() != row_bytes) {
            return;
        }
        std::memcpy(pending_h[seq_id].data(), data.data(), row_bytes);
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq, params.ngram_simple.size_m)
        , params(params.ngram_simple)
        , config(config)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq, config.size_value)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq, params.ngram_mod.n_max)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }
};

struct common_speculative_impl_suffix : public common_speculative_impl {
    common_params_speculative_suffix params;
    bool has_neural_fallback = false;
    std::vector<double> verify_ms;

    struct seq_info {
        common_suffix_draft sfx;
        common_suffix_cand  last_cand;
        int                 last_sent = 0;

        // hybrid tracking when combined with a neural drafter (e.g. draft-dflash2 / draft-mtp)
        common_suffix_cand  last_ext_cand;
        int                 last_ext_base        = 0;
        int                 last_ext_sent        = 0;
        int                 last_neural_gen      = 0;
        double              last_neural_draft_ms = 4.5;
        double              neural_rate          = -1.0; // EMA tokens/ms of the neural drafter
        double              neural_mean_acc      = 3.5;  // EMA committed tokens per neural verify round
        double              neural_full_ema      = 0.28; // EMA full-block acceptance rate of neural drafter
        uint64_t            n_preempted          = 0;
        uint64_t            n_extended           = 0;
        uint64_t            n_ext_acc            = 0;
    };

    std::vector<seq_info> seq_infos;
    int32_t max_tree_nodes   = 0;
    bool    tgt_is_recurrent = false;

    // Live target verify latency model (v0 + slope * k) fed from DFlash2/neural drafter EMA
    bool   has_live_verify_model = false;
    double live_verify_ms_v0     = 12.0;
    double live_verify_ms_slope  = 2.0;

    void set_live_verify_model(double v0, double slope) {
        if (std::isfinite(v0) && v0 > 0.0 && std::isfinite(slope) && slope >= 0.0) {
            live_verify_ms_v0     = v0;
            live_verify_ms_slope  = slope;
            has_live_verify_model = true;
        }
    }

    double get_verify_ms(int n_rows) const {
        if (has_live_verify_model) {
            return std::max(1.0, live_verify_ms_v0 + live_verify_ms_slope * (double) std::max(1, n_rows));
        }
        return common_suffix_draft::verify_ms_of(verify_ms, n_rows);
    }

    int best_suffix_len(const std::vector<float> & p, double draft_ms, double * out_rate) const {
        if (!has_live_verify_model) {
            return common_suffix_draft::best_len(p, verify_ms, draft_ms, out_rate);
        }
        const double base_cost = std::max(0.1, draft_ms + get_verify_ms(1));
        double best_rate = 1.0 / base_cost;
        int    best_k    = 0;
        double surv      = 1.0;
        double exp_tok   = 1.0;
        for (size_t k = 1; k <= p.size(); ++k) {
            surv    *= std::clamp<double>((double) p[k - 1], 0.0, 1.0);
            exp_tok += surv;
            const double cost = std::max(0.1, draft_ms + get_verify_ms((int) k + 1));
            const double rate = exp_tok / cost;
            if (rate > best_rate * (1.0 + 1e-6)) {
                best_rate = rate;
                best_k    = (int) k;
            }
        }
        if (out_rate) {
            *out_rate = best_rate;
        }
        return best_k;
    }

    common_speculative_impl_suffix(
            const common_params_speculative & params,
            uint32_t                          n_seq,
            bool                              has_neural_fallback)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_SUFFIX, n_seq, params.suffix.n_max)
        , params(params.suffix)
        , has_neural_fallback(has_neural_fallback)
        , max_tree_nodes(params.draft.tree_nodes)
        , tgt_is_recurrent(params.draft.ctx_tgt != nullptr &&
                           common_context_can_seq_rm(params.draft.ctx_tgt) == COMMON_CONTEXT_SEQ_RM_TYPE_RS)
    {
        if (const char * e = std::getenv("LLAMA_SUFFIX_KMAX")) {
            const int v = std::atoi(e);
            if (v >= 1 && v <= 256) {
                this->params.n_max = v;
                this->n_max        = v;
            }
        }
        if (const char * e = std::getenv("LLAMA_SUFFIX_MIN_MATCH")) {
            const int v = std::atoi(e);
            if (v >= 1 && v <= 64) {
                this->params.min_match = v;
            }
        }
        if (const char * e = std::getenv("LLAMA_SUFFIX_MARGIN")) {
            this->params.margin = std::stof(e);
        }
        if (const char * e = std::getenv("LLAMA_SUFFIX_EXTEND")) {
            this->params.extend = (std::atoi(e) != 0);
        }

        // Default verify cost table (ms for 1..32 rows), calibrated to KILN0 Q4_K_S on Strix Halo.
        // Absolute scale cancels out for standalone optimization; for hybrid neural preemption it pairs
        // with live measured neural draft ms. Overrideable via LLAMA_SUFFIX_VERIFY_MS="v1,v2,...".
        verify_ms = {
            12.8, 16.0, 18.4, 20.8, 22.8, 24.8, 26.8, 28.8, // 1..8
            32.5, 36.3, 38.2, 40.0, 42.6, 45.2, 46.4, 47.5, // 9..16
            52.0, 56.0, 58.8, 61.3, 62.1, 62.9, 63.7, 64.5, // 17..24
            65.1, 65.7, 66.2, 66.8, 67.3, 67.9, 68.4, 69.0  // 25..32
        };
        if (const char * ev = std::getenv("LLAMA_SUFFIX_VERIFY_MS")) {
            std::vector<double> parsed;
            for (const char * q = ev; *q;) {
                char * end = nullptr;
                const double x = std::strtod(q, &end);
                if (end == q) break;
                if (x > 0.0) parsed.push_back(x);
                q = (*end == ',') ? (end + 1) : end;
            }
            if (parsed.size() >= 2) {
                verify_ms = std::move(parsed);
            }
        }

        seq_infos.resize(n_seq);
        for (auto & s : seq_infos) {
            s.sfx.set_min_match(this->params.min_match);
        }

        SPC_INF("adding speculative implementation 'suffix' (n_max=%d, min_match=%d, margin=%.2f, hybrid=%d, extend=%d)\n",
                this->params.n_max, this->params.min_match, (double) this->params.margin,
                (int) this->has_neural_fallback, (int) this->params.extend);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) seq_infos.size()) {
            return;
        }
        auto & s = seq_infos[seq_id];
        s.sfx.reset();
        s.sfx.set_min_match(params.min_match);
        s.sfx.sync(prompt);
        s.last_cand            = {};
        s.last_sent            = 0;
        s.last_ext_cand        = {};
        s.last_ext_base        = 0;
        s.last_ext_sent        = 0;
        s.last_neural_gen      = 0;
        s.neural_rate          = -1.0;
        s.neural_mean_acc      = 3.5;
        s.neural_full_ema      = 0.28;
        s.n_preempted          = 0;
        s.n_extended           = 0;
        s.n_ext_acc            = 0;
    }

    bool process(const common_batch & /*batch*/) override {
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            auto & s = seq_infos[seq_id];
            s.sfx.sync(*dp.prompt);
            s.last_cand     = {};
            s.last_sent     = 0;
            s.last_ext_cand = {};
            s.last_ext_base = 0;
            s.last_ext_sent = 0;

            const int k_cap = (dp.n_max > 0) ? std::min<int>(params.n_max, dp.n_max) : params.n_max;
            if (k_cap <= 0) {
                continue;
            }

            common_suffix_cand cand = s.sfx.draft_after(&dp.id_last, 1, k_cap);
            if (cand.empty()) {
                continue;
            }

            double s_rate = 0.0;
            const int s_k = best_suffix_len(cand.p, 0.05, &s_rate);
            if (s_k <= 0) {
                continue;
            }

            bool emit = false;
            if (has_neural_fallback) {
                // Only preempt a strong neural drafter (e.g. DFlash2) on genuine multi-token suffix matches
                // (match_len >= 5 or high-confidence >= 4 with long continuation) whose calibrated tok/ms
                // beats the neural drafter's live EMA rate by `margin`.
                const bool strong_match = (cand.match_len >= 5 && cand.p[0] >= 0.72f) ||
                                          (cand.match_len >= 4 && s_k >= 6 && cand.p[0] >= 0.78f);
                if (strong_match) {
                    if (s.neural_rate > 0.0) {
                        emit = (s_rate >= (double) params.margin * s.neural_rate);
                    } else {
                        emit = (s_k >= 5 && cand.match_len >= 5 && cand.p[0] >= 0.78f);
                    }
                }
            } else {
                emit = (s_k >= params.n_min);
            }

            if (emit) {
                dp.result->assign(cand.tok.begin(), cand.tok.begin() + s_k);
                s.last_cand = std::move(cand);
                s.last_sent = s_k;
                if (has_neural_fallback) {
                    s.n_preempted++;
                }
            }
        }
    }

    // Called by common_speculative_draft() right after a neural drafter produces `result`
    // for `seq_id`. Appends high-confidence suffix continuation tokens when the neural draft
    // lands inside a repeated prompt/history span.
    size_t try_extend_neural_draft(
            llama_seq_id                          seq_id,
            const common_speculative_draft_params & dp,
            llama_tokens &                        result,
            double                                neural_draft_ms) {
        if (seq_id < 0 || seq_id >= (llama_seq_id) seq_infos.size()) {
            return 0;
        }
        auto & s = seq_infos[seq_id];
        s.last_neural_gen      = (int) result.size();
        s.last_neural_draft_ms = std::max(0.1, neural_draft_ms);
        s.last_ext_cand        = {};
        s.last_ext_base        = (int) result.size();
        s.last_ext_sent        = 0;

        // Only extend greedy drafts (probabilistic rejection requires q distributions per token).
        if (!params.extend || result.empty() || (dp.result_q && !dp.result_q->empty())) {
            return 0;
        }

        const int k_base = (int) result.size();
        const int k_cap  = (dp.n_max > 0) ? std::min<int>(params.n_max, dp.n_max) : params.n_max;
        const int k_rem  = k_cap - k_base;
        if (k_rem <= 0) {
            return 0;
        }

        std::vector<llama_token> ext_seq;
        ext_seq.reserve((size_t) k_base + 1);
        ext_seq.push_back(dp.id_last);
        ext_seq.insert(ext_seq.end(), result.begin(), result.end());

        common_suffix_cand ext = s.sfx.draft_after(ext_seq.data(), ext_seq.size(), k_rem);
        // Require a genuine repeated span (match_len >= 6) before paying extra verify rows past the neural block.
        if (ext.empty() || ext.match_len < 6 || ext.p[0] < 0.80f) {
            return 0;
        }

        // Price appending e tokens onto the neural draft of length k_base.
        const double base_v    = get_verify_ms(k_base + 1);
        const double base_gain = std::max(1.5, s.neural_mean_acc);
        const double base_rate = base_gain / (s.last_neural_draft_ms + base_v);
        const double p_tail    = std::clamp(s.neural_full_ema, 0.15, 0.90);

        int    best_e    = 0;
        double best_rate = base_rate * 1.08; // require >= 8% expected tok/ms gain to cross verify tier
        double surv      = 1.0;
        double ext_gain  = 0.0;
        for (size_t e = 1; e <= ext.p.size(); ++e) {
            surv     *= std::clamp<double>((double) ext.p[e - 1], 0.0, 1.0);
            ext_gain += surv;
            const double v_e = get_verify_ms(k_base + (int) e + 1);
            const double r_e = (base_gain + p_tail * ext_gain) / (s.last_neural_draft_ms + v_e);
            if (r_e > best_rate * (1.0 + 1e-6)) {
                best_rate = r_e;
                best_e    = (int) e;
            }
        }

        if (best_e > 0) {
            result.insert(result.end(), ext.tok.begin(), ext.tok.begin() + best_e);
            s.last_ext_cand = std::move(ext);
            s.last_ext_sent = best_e;
            s.n_extended++;
        }
        return (size_t) best_e;
    }

    // Same suffix tail extension for DDTree neural drafts: finds the highest-priority deepest
    // leaf in `tree` and appends a linear suffix continuation chain onto it when it lands in
    // a repeated prompt/history span (preserving BFS monotonic depths and topological parents).
    size_t try_extend_neural_tree(
            llama_seq_id                            seq_id,
            const common_speculative_draft_params & dp,
            common_speculative_verify_tree &        tree,
            double                                  neural_draft_ms) {
        if (seq_id < 0 || seq_id >= (llama_seq_id) seq_infos.size()) {
            return 0;
        }
        auto & s = seq_infos[seq_id];
        const int n_nodes = (int) tree.tokens.size();
        const int k_base  = std::max(0, n_nodes - 1);
        s.last_neural_gen      = k_base;
        s.last_neural_draft_ms = std::max(0.1, neural_draft_ms);
        s.last_ext_cand        = {};
        s.last_ext_base        = k_base;
        s.last_ext_sent        = 0;

        if (!params.extend || n_nodes < 2 || max_tree_nodes <= n_nodes || (dp.result_q && !dp.result_q->empty())) {
            return 0;
        }
        // First node with maximum depth is the highest-priority deepest greedy leaf.
        const int32_t max_d = tree.depths.back();
        // Pure-KV/iSWA targets unlock DDTree up to min(max_tree_nodes, GGML_TREE_MAX_NODES) and arbitrary depth.
        // Recurrent/hybrid targets retain tree_cap <= 32 and depth <= 15 (path len <= 16).
        const auto budget = common_speculative_compute_suffix_tree_budget(
                tgt_is_recurrent, max_tree_nodes, n_nodes, max_d, dp.n_max);
        if (budget.k_rem_d <= 0) {
            return 0;
        }
        int32_t leaf = n_nodes - 1;
        for (int32_t u = 1; u < n_nodes; ++u) {
            if (tree.depths[(size_t) u] == max_d) {
                leaf = u;
                break;
            }
        }

        std::vector<llama_token> ext_seq;
        ext_seq.reserve((size_t) max_d + 1);
        for (int32_t cur = leaf; cur >= 0; cur = tree.parents[(size_t) cur]) {
            ext_seq.push_back(tree.tokens[(size_t) cur]);
        }
        std::reverse(ext_seq.begin(), ext_seq.end());

        common_suffix_cand ext = s.sfx.draft_after(ext_seq.data(), ext_seq.size(), budget.k_rem_d);
        if (ext.empty() || ext.match_len < 4 || ext.p[0] < 0.78f) {
            return 0;
        }

        const double base_v    = get_verify_ms(n_nodes);
        const double base_gain = std::max(1.5, s.neural_mean_acc);
        const double base_rate = base_gain / (s.last_neural_draft_ms + base_v);
        const double p_tail    = std::clamp(s.neural_full_ema, 0.20, 0.90);

        int    best_e    = 0;
        double best_rate = base_rate * 1.05;
        double surv      = 1.0;
        double ext_gain  = 0.0;
        for (size_t e = 1; e <= ext.p.size(); ++e) {
            surv     *= std::clamp<double>((double) ext.p[e - 1], 0.0, 1.0);
            ext_gain += surv;
            const double v_e = get_verify_ms(n_nodes + (int) e);
            const double r_e = (base_gain + p_tail * ext_gain) / (s.last_neural_draft_ms + v_e);
            if (r_e > best_rate * (1.0 + 1e-6)) {
                best_rate = r_e;
                best_e    = (int) e;
            }
        }

        if (best_e > 0) {
            int32_t prev = leaf;
            int32_t d    = max_d;
            for (int e = 0; e < best_e; ++e) {
                const int32_t idx = (int32_t) tree.tokens.size();
                tree.tokens.push_back(ext.tok[(size_t) e]);
                tree.parents.push_back(prev);
                tree.depths.push_back(++d);
                prev = idx;
            }
            s.last_ext_cand = std::move(ext);
            s.last_ext_base = (int) max_d;
            s.last_ext_sent = best_e;
            s.n_extended++;
        }
        return (size_t) best_e;
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) seq_infos.size()) {
            return;
        }
        auto & s = seq_infos[seq_id];
        if (!is_other) {
            if (s.last_sent > 0) {
                s.sfx.observe(s.last_cand, (int) n_accepted, s.last_sent);
                s.last_sent = 0;
            }
            return;
        }

        // Another (neural) drafter ran this step: update its live realised tok/ms EMA
        // and calibrate any suffix tail extension that was reached.
        if (s.last_neural_gen > 0) {
            const int n_acc_base = std::min<int>((int) n_accepted, s.last_neural_gen);
            const double v_base  = get_verify_ms(s.last_neural_gen + 1);
            const double rate    = (1.0 + (double) n_acc_base) / (s.last_neural_draft_ms + v_base);
            s.neural_rate        = (s.neural_rate < 0.0) ? rate : (0.75 * s.neural_rate + 0.25 * rate);
            s.neural_mean_acc    = 0.80 * s.neural_mean_acc + 0.20 * (1.0 + (double) n_acc_base);
            const double full    = (n_acc_base >= s.last_neural_gen) ? 1.0 : 0.0;
            s.neural_full_ema    = 0.80 * s.neural_full_ema + 0.20 * full;

            if (s.last_ext_sent > 0 && (int) n_accepted >= s.last_ext_base) {
                const int n_acc_ext = (int) n_accepted - s.last_ext_base;
                s.sfx.observe(s.last_ext_cand, n_acc_ext, s.last_ext_sent);
                s.n_ext_acc += (uint64_t) std::max(0, n_acc_ext);
            }
            s.last_neural_gen = 0;
            s.last_ext_sent   = 0;
        }
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq, n_draft)
        , params(params.ngram_cache)
        , n_draft(n_draft)
    {
        const auto & ngram = params.ngram_cache;

        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s\n",
                n_draft,
                ngram.lookup_cache_static.empty() ? "none" : ngram.lookup_cache_static.c_str(),
                ngram.lookup_cache_dynamic.empty() ? "none" : ngram.lookup_cache_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!ngram.lookup_cache_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(ngram.lookup_cache_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (const std::ifstream::failure &) {
                SPC_ERR("failed to open static lookup cache: %s\n", ngram.lookup_cache_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!ngram.lookup_cache_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(ngram.lookup_cache_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (const std::ifstream::failure &) {
                std::error_code ec;
                const bool exists = std::filesystem::exists(ngram.lookup_cache_dynamic, ec);
                if (!exists && !ec) {
                    // missing file is created on destruction
                    SPC_WRN("dynamic lookup cache file does not exist: %s, starting with empty cache\n",
                            ngram.lookup_cache_dynamic.c_str());
                } else {
                    SPC_ERR("failed to open dynamic lookup cache: %s\n", ngram.lookup_cache_dynamic.c_str());
                    GGML_ABORT("Couldn't read dynamic lookup cache");
                }
            }
        }
    }

    ~common_speculative_impl_ngram_cache() override {
        if (params.lookup_cache_dynamic.empty() || sinfos.empty()) {
            return;
        }

        auto & dynamic_cache = sinfos.front().ngram_cache_dynamic;
        for (auto & sinfo : sinfos) {
            common_ngram_cache_merge(dynamic_cache, sinfo.ngram_cache_context);
        }

        SPC_INF("saving dynamic lookup cache at %s\n", params.lookup_cache_dynamic.c_str());
        common_ngram_cache_save(dynamic_cache, params.lookup_cache_dynamic);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        sinfos[seq_id].cache_size = 0;
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        if (sinfo.cache_size < inp.size()) {
            // Update context ngram cache with the full history so n-grams
            // ending at the new tokens have their preceding context
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    inp, inp.size() - sinfo.cache_size, false);
            sinfo.cache_size = inp.size();
        }

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};


// Adapter base class bridging single-sequence Newt speculative drafters into
// upstream's multi-sequence common_speculative_impl interface.
struct common_speculative_state : public common_speculative_impl {
    common_params_speculative legacy_params;

    common_speculative_state(
            common_speculative_type type,
            const common_params_speculative & p = {},
            uint32_t n_seq = 1)
        : common_speculative_impl(type, n_seq, p.draft.n_max > 0 ? p.draft.n_max : 16)
        , legacy_params(p) {}

    virtual void begin(const llama_tokens & /*prompt*/) {}

    virtual void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) = 0;

    virtual void accept(uint16_t /*n_accepted*/) {}

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & prompt) override {
        begin(prompt);
    }

    bool process(const common_batch & /*batch*/) override {
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        for (auto & dp : dparams) {
            if (!dp.drafting || !dp.prompt || !dp.result) {
                continue;
            }
            common_params_speculative p = legacy_params;
            if (dp.n_max > 0) {
                p.draft.n_max = p.draft.n_max > 0 ? std::min(p.draft.n_max, dp.n_max) : dp.n_max;
            }
            draft(p, *dp.prompt, dp.id_last, *dp.result);
            if (p.draft.n_max > 0 && (int) dp.result->size() > p.draft.n_max) {
                dp.result->resize(p.draft.n_max);
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t n_accepted, bool is_other) override {
        if (!is_other) {
            accept(n_accepted);
        }
    }
};

struct common_speculative_state_eagle3 : public common_speculative_state {
    std::vector<llama_eagle3 *> heads;
    std::vector<int64_t> head_select_counts;
    llama_context * ctx_tgt = nullptr;
    float cascade_p = 0.5f;

    common_speculative_state_eagle3(
            enum common_speculative_type type,
            llama_context * ctx_tgt,
            const std::vector<std::string> & model_paths,
            float cascade_p)
        : common_speculative_state(type), ctx_tgt(ctx_tgt), cascade_p(cascade_p) {

        // Load each head
        for (const auto & path : model_paths) {
            llama_eagle3 * h = llama_eagle3_init(path.c_str(), ctx_tgt);
            if (!h) {
                LOG_WRN("Failed to initialize EAGLE3 from %s, skipping\n", path.c_str());
                continue;
            }
            heads.push_back(h);
        }
        head_select_counts.resize(heads.size(), 0);

        if (heads.empty()) {
            LOG_WRN("No EAGLE3 heads loaded, speculation disabled\n");
            return;
        }

        // Compute union of all heads' layer indices and register with target model
        std::set<int32_t> union_set;
        for (auto * h : heads) {
            const int32_t * idx = llama_eagle3_get_layer_indices(h);
            int n = llama_eagle3_get_n_feature_layers(h);
            for (int i = 0; i < n; i++) {
                union_set.insert(idx[i]);
            }
        }
        std::vector<int32_t> all_indices(union_set.begin(), union_set.end());
        llama_set_layer_output_indices(ctx_tgt, all_indices.data(), (int32_t)all_indices.size());

        LOG_INF("EAGLE3 cascade: %zu head(s), %zu unique layer indices\n",
                heads.size(), all_indices.size());
    }

    ~common_speculative_state_eagle3() override {
        for (int i = 0; i < (int)heads.size(); i++) {
            if (head_select_counts[i] > 0) {
                LOG_INF("EAGLE3 head %d: selected %lld times\n", i, (long long)head_select_counts[i]);
            }
            llama_eagle3_free(heads[i]);
        }
    }

    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
        for (auto * h : heads) {
            llama_eagle3_reset(h);
        }
    }

    // Gather features for a specific head from captured layer outputs
    void gather_features(llama_eagle3 * head, float * h_last, int n_embd,
                         std::vector<float> & features) {
        const int n_feat = llama_eagle3_get_n_feature_layers(head);
        const int32_t * indices = llama_eagle3_get_layer_indices(head);
        features.resize(n_feat * n_embd);
        for (int j = 0; j < n_feat; j++) {
            float * layer_h = indices ? llama_get_layer_output(ctx_tgt, indices[j]) : nullptr;
            if (layer_h) {
                memcpy(features.data() + j * n_embd, layer_h, n_embd * sizeof(float));
            } else {
                memcpy(features.data() + j * n_embd, h_last, n_embd * sizeof(float));
            }
        }
    }

    // Helper: compute softmax probability of the max-logit token
    static float softmax_top1(const float * logits, int n_vocab, float max_logit) {
        float sum_exp = 0.0f;
        for (int v = 0; v < n_vocab; v++) {
            sum_exp += expf(logits[v] - max_logit);
        }
        return 1.0f / sum_exp;
    }

    // Helper: find argmax token and its logit value
    static llama_token argmax_logit(const float * logits, int n_vocab, float & out_max_logit) {
        llama_token best = 0;
        out_max_logit = -INFINITY;
        for (int v = 0; v < n_vocab; v++) {
            if (logits[v] > out_max_logit) {
                out_max_logit = logits[v];
                best = v;
            }
        }
        return best;
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {
        if (heads.empty()) {
            return;
        }
        result.clear();
        GGML_UNUSED(prompt_tgt);

        float * h_last = llama_get_embeddings_last(ctx_tgt);
        if (!h_last) {
            return;
        }

        const llama_model * model = llama_get_model(ctx_tgt);
        const auto * vocab = llama_model_get_vocab(model);
        const int n_vocab = llama_vocab_n_tokens(vocab);
        const int n_embd = llama_model_n_embd(model);

        // Cascade: evaluate each head's step-0, pick best or first above threshold
        int best_head_idx = 0;
        float best_p0 = -1.0f;
        llama_token best_t0 = 0;
        std::vector<float> features;

        for (int hi = 0; hi < (int)heads.size(); hi++) {
            llama_eagle3 * head = heads[hi];
            llama_eagle3_reset(head);

            gather_features(head, h_last, n_embd, features);

            float * logits = llama_eagle3_eval(head, features.data(), id_last);
            if (!logits) {
                continue;
            }

            // Compute step-0 confidence (softmax top-1 probability)
            float max_logit;
            llama_token t0 = argmax_logit(logits, n_vocab, max_logit);
            float p0 = softmax_top1(logits, n_vocab, max_logit);

            if (p0 > best_p0) {
                best_p0 = p0;
                best_head_idx = hi;
                best_t0 = t0;
            }

            // If above cascade threshold, stop trying more heads
            if (p0 >= cascade_p) {
                break;
            }
        }

        if (best_p0 < 0.0f) {
            return;
        }

        // Use the selected head for the full draft sequence
        llama_eagle3 * selected = heads[best_head_idx];
        head_select_counts[best_head_idx]++;

        // Compute tree search parameters from p_split
        const int beam_width = (params.draft.p_split <= 0.0f || params.draft.p_split >= 1.0f)
                                ? 1 : std::max(1, (int)(1.0f / params.draft.p_split));
        const int branch_width = (beam_width <= 1) ? 1 : std::min(4, beam_width);

        // Multi-step fast path: p_split < 0 → unrolled graph, all steps in one GPU call
        if (params.draft.p_split < 0.0f) {
            float * all_logits = llama_eagle3_eval_multistep(
                selected, features.data(), id_last, 0 /*dummy_token*/, params.draft.n_max);
            if (!all_logits) { return; }

            for (int i = 0; i < params.draft.n_max; i++) {
                float * step_logits = all_logits + (size_t)i * n_vocab;
                float max_logit;
                llama_token t_next = argmax_logit(step_logits, n_vocab, max_logit);

                if (params.draft.p_min > 0.0f && i > 0) {
                    float p_top = softmax_top1(step_logits, n_vocab, max_logit);
                    if (p_top < params.draft.p_min) { break; }
                }
                result.push_back(t_next);
            }
            return;
        }

        // Greedy fast path: beam_width == 1 → identical to original linear chain
        if (beam_width <= 1) {
            result.push_back(best_t0);
            llama_token t = best_t0;

            for (int i = 1; i < params.draft.n_max; ++i) {
                float * logits = llama_eagle3_eval(selected, nullptr, t);
                if (!logits) {
                    break;
                }

                float max_logit;
                llama_token t_next = argmax_logit(logits, n_vocab, max_logit);

                if (params.draft.p_min > 0.0f) {
                    float p_top = softmax_top1(logits, n_vocab, max_logit);
                    if (p_top < params.draft.p_min) {
                        break;
                    }
                }

                result.push_back(t_next);
                t = t_next;
            }
            return;
        }

        // --- Parallel chains with batch eval ---
        // Run K independent greedy chains simultaneously using batched GPU eval.
        // Step 0 already ran (single eval above). Get top-K starting tokens.
        {
            const int n_chains = std::min(branch_width, 4);

            // Get top-K tokens from step-0 logits
            float * logits0 = llama_eagle3_eval(selected, features.data(), id_last);
            if (!logits0) { return; }

            // Save step-0 hidden state (shared by all chains)
            const float * h0 = llama_eagle3_get_hidden(selected);
            std::vector<float> h0_save(h0, h0 + n_embd);

            // Find top-K tokens
            struct tok_prob { llama_token tok; float prob; };
            std::vector<tok_prob> top_k(n_chains);
            {
                std::vector<std::pair<float, llama_token>> scored(n_vocab);
                for (int v = 0; v < n_vocab; v++) { scored[v] = {logits0[v], (llama_token)v}; }
                std::partial_sort(scored.begin(), scored.begin() + n_chains, scored.end(),
                    [](const auto & a, const auto & b) { return a.first > b.first; });

                float max_l = scored[0].first;
                float sum_exp = 0;
                for (int v = 0; v < n_vocab; v++) { sum_exp += expf(logits0[v] - max_l); }
                for (int k = 0; k < n_chains; k++) {
                    top_k[k] = { scored[k].second, expf(scored[k].first - max_l) / sum_exp };
                }
            }

            // Initialize per-chain state
            struct chain_state {
                std::vector<llama_token> tokens;
                float cum_log_prob;
                bool stopped;
            };
            std::vector<chain_state> chains(n_chains);
            std::vector<float> h_batch((size_t)n_embd * n_chains);
            std::vector<llama_token> tok_batch(n_chains);

            for (int k = 0; k < n_chains; k++) {
                chains[k].tokens.push_back(top_k[k].tok);
                chains[k].cum_log_prob = logf(top_k[k].prob);
                chains[k].stopped = false;
                tok_batch[k] = top_k[k].tok;
                memcpy(h_batch.data() + (size_t)k * n_embd, h0_save.data(), n_embd * sizeof(float));
            }

            // Seed each chain's per-chain KV slot with the shared step-0
            // prefix so chain k's eval() at step 1 attends over [step 0 K,
            // chain k's step 1 K] — matches what the head was trained for.
            // Chain 0 already holds the right state from the eval() above;
            // fork chains 1..n_chains-1 from chain 0.
            const int max_chains_inf = llama_eagle3_get_max_chains(selected);
            if (n_chains > max_chains_inf) {
                LOG_WRN("EAGLE3 tree: n_chains=%d > MAX_CHAINS=%d, capping\n",
                        n_chains, max_chains_inf);
            }
            for (int k = 1; k < n_chains && k < max_chains_inf; k++) {
                if (llama_eagle3_fork_chain(selected, 0, k) != 0) {
                    LOG_WRN("EAGLE3 tree: fork_chain(0,%d) failed\n", k);
                }
            }

            // Steps 1..n_max-1: batch eval all chains together
            for (int step = 1; step < params.draft.n_max; step++) {
                // Count active chains
                int n_active = 0;
                for (int k = 0; k < n_chains; k++) {
                    if (!chains[k].stopped) { n_active++; }
                }
                if (n_active == 0) { break; }

                float * batch_logits = llama_eagle3_eval_batch(
                    selected, h_batch.data(), nullptr, tok_batch.data(), n_chains);
                if (!batch_logits) { break; }

                float * batch_hidden = llama_eagle3_get_hidden_batch(selected);

                // Greedy decode per chain
                for (int k = 0; k < n_chains; k++) {
                    if (chains[k].stopped) { continue; }

                    const float * chain_logits = batch_logits + (size_t)k * n_vocab;
                    float max_logit;
                    llama_token t_next = argmax_logit(chain_logits, n_vocab, max_logit);
                    float p_top = softmax_top1(chain_logits, n_vocab, max_logit);

                    if (params.draft.p_min > 0.0f && p_top < params.draft.p_min) {
                        chains[k].stopped = true;
                        continue;
                    }

                    chains[k].tokens.push_back(t_next);
                    chains[k].cum_log_prob += logf(p_top);
                    tok_batch[k] = t_next;
                    memcpy(h_batch.data() + (size_t)k * n_embd,
                           batch_hidden + (size_t)k * n_embd, n_embd * sizeof(float));
                }
            }

            // Pick best chain: longest with highest cumulative log probability
            int best_chain = 0;
            float best_score = -INFINITY;
            for (int k = 0; k < n_chains; k++) {
                float score = chains[k].cum_log_prob + 0.1f * (float)chains[k].tokens.size();
                if (score > best_score) {
                    best_score = score;
                    best_chain = k;
                }
            }

            result = chains[best_chain].tokens;

            LOG_DBG("EAGLE3 parallel chains: %d chains, best=%d (len=%zu, score=%.2f)\n",
                    n_chains, best_chain, result.size(), best_score);
            return;
        }

        // --- Tree beam search ---

        struct tree_node {
            llama_token    token;
            float               cum_log_prob;
            float               step_prob;
            int                 depth;
            int                 parent_idx;
            std::vector<float>  hidden_state;
        };

        std::vector<tree_node> nodes;

        // Root node from step-0 cascade result
        const float * root_hidden = llama_eagle3_get_hidden(selected);
        nodes.push_back({
            best_t0,
            logf(best_p0),
            best_p0,
            1,
            -1,
            std::vector<float>(root_hidden, root_hidden + n_embd),
        });

        // Reusable buffer for top-K extraction
        std::vector<std::pair<float, llama_token>> topk_buf(branch_width);

        // Level-by-level expansion
        size_t level_start = 0;
        size_t level_end = 1;

        while (level_start < level_end && (int)nodes.size() < params.draft.n_max) {
            struct candidate {
                llama_token    token;
                float               cum_log_prob;
                float               step_prob;
                int                 parent_idx;
                std::vector<float>  hidden;
            };
            std::vector<candidate> candidates;

            for (size_t ni = level_start; ni < level_end; ni++) {
                // Restore hidden state for this node
                llama_eagle3_set_hidden(selected, nodes[ni].hidden_state.data());

                float * logits = llama_eagle3_eval(selected, nullptr, nodes[ni].token);
                if (!logits) {
                    continue;
                }

                // Find top branch_width tokens via partial sort
                // First pass: find the Kth largest logit using nth_element on indices
                topk_buf.clear();

                if (branch_width >= n_vocab) {
                    // Degenerate case: consider all tokens
                    for (int v = 0; v < n_vocab; v++) {
                        topk_buf.push_back({logits[v], (llama_token)v});
                    }
                } else {
                    // Partial sort: maintain top-K heap
                    for (int v = 0; v < n_vocab; v++) {
                        if ((int)topk_buf.size() < branch_width) {
                            topk_buf.push_back({logits[v], (llama_token)v});
                            if ((int)topk_buf.size() == branch_width) {
                                // Build min-heap once we have K elements
                                std::make_heap(topk_buf.begin(), topk_buf.end(),
                                    [](const auto & a, const auto & b) { return a.first > b.first; });
                            }
                        } else if (logits[v] > topk_buf.front().first) {
                            std::pop_heap(topk_buf.begin(), topk_buf.end(),
                                [](const auto & a, const auto & b) { return a.first > b.first; });
                            topk_buf.back() = {logits[v], (llama_token)v};
                            std::push_heap(topk_buf.begin(), topk_buf.end(),
                                [](const auto & a, const auto & b) { return a.first > b.first; });
                        }
                    }
                }

                // Find max logit among top-K for softmax normalization
                float max_logit = -INFINITY;
                for (const auto & [l, _] : topk_buf) {
                    if (l > max_logit) {
                        max_logit = l;
                    }
                }

                // Compute softmax denominator over full vocab for accurate probabilities
                float sum_exp = 0.0f;
                for (int v = 0; v < n_vocab; v++) {
                    sum_exp += expf(logits[v] - max_logit);
                }

                // Save hidden state (same for all children of this node since eval already ran)
                const float * h = llama_eagle3_get_hidden(selected);
                std::vector<float> hidden_snapshot(h, h + n_embd);

                for (const auto & [logit_val, tok] : topk_buf) {
                    float prob = expf(logit_val - max_logit) / sum_exp;

                    // Skip candidates below split threshold
                    if (prob < params.draft.p_split) {
                        continue;
                    }

                    candidates.push_back({
                        tok,
                        nodes[ni].cum_log_prob + logf(prob),
                        prob,
                        (int)ni,
                        hidden_snapshot,
                    });
                }
            }

            if (candidates.empty()) {
                break;
            }

            // Sort by cumulative log-probability descending
            std::sort(candidates.begin(), candidates.end(),
                [](const candidate & a, const candidate & b) {
                    return a.cum_log_prob > b.cum_log_prob;
                });

            // Keep top beam_width candidates, respecting n_max budget
            int n_keep = std::min((int)candidates.size(),
                                  std::min(beam_width, params.draft.n_max - (int)nodes.size()));

            level_start = nodes.size();
            for (int i = 0; i < n_keep; i++) {
                auto & c = candidates[i];
                nodes.push_back({
                    c.token,
                    c.cum_log_prob,
                    c.step_prob,
                    nodes[c.parent_idx].depth + 1,
                    c.parent_idx,
                    std::move(c.hidden),
                });
            }
            level_end = nodes.size();
        }

        // Select best node: highest cumulative log-prob with small length bonus
        const float length_bonus = 0.1f;
        int best_idx = 0;
        float best_score = -INFINITY;

        for (int i = 0; i < (int)nodes.size(); i++) {
            float score = nodes[i].cum_log_prob + length_bonus * nodes[i].depth;
            if (score > best_score) {
                best_score = score;
                best_idx = i;
            }
        }

        // Trace path from best leaf back to root
        result.clear();
        for (int idx = best_idx; idx >= 0; idx = nodes[idx].parent_idx) {
            result.push_back(nodes[idx].token);
        }
        std::reverse(result.begin(), result.end());

        LOG_DBG("EAGLE3 tree: %zu nodes explored, best path depth %d, score %.2f\n",
                nodes.size(), nodes[best_idx].depth, best_score);
    }

    void accept(uint16_t n_accepted) override {
        GGML_UNUSED(n_accepted);
    }
};

struct common_speculative_state_mtp : public common_speculative_state {
    llama_mtp * mtp = nullptr;
    llama_context * ctx_tgt = nullptr;

    common_speculative_state_mtp(enum common_speculative_type type, llama_context * ctx_tgt)
        : common_speculative_state(type), ctx_tgt(ctx_tgt) {
        const auto * model = llama_get_model(ctx_tgt);
        mtp = llama_mtp_init(model);
        if (!mtp) {
            LOG_WRN("Model has no MTP layers, MTP speculation disabled\n");
        }
    }

    ~common_speculative_state_mtp() override {
        llama_mtp_free(mtp);
    }

    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {
        if (!mtp) return;

        result.clear();

        // Get hidden state from main model's last decode
        float * h = llama_get_embeddings_last(ctx_tgt);
        if (!h) return;

        llama_token t = id_last;
        const auto * model = llama_get_model(ctx_tgt);
        const auto * vocab = llama_model_get_vocab(model);
        const int n_vocab = llama_vocab_n_tokens(vocab);

        for (int i = 0; i < params.draft.n_max; ++i) {
            float * logits = llama_mtp_eval(mtp, h, t);
            if (!logits) break;

            // Greedy sample: find token with highest logit
            llama_token t_next = 0;
            float max_logit = -INFINITY;
            for (int v = 0; v < n_vocab; ++v) {
                if (logits[v] > max_logit) {
                    max_logit = logits[v];
                    t_next = v;
                }
            }

            // Confidence check via softmax approximation
            // If the top logit isn't sufficiently dominant, stop drafting
            if (params.draft.p_min > 0.0f && i > 0) {
                // Quick approximation: check if max_logit is far enough from second-best
                // A proper implementation would compute full softmax probability
                // For now, just use the draft token unconditionally
            }

            result.push_back(t_next);

            // Chain: use MTP hidden state for next step
            h = llama_mtp_get_hidden(mtp);
            t = t_next;
        }

        GGML_UNUSED(prompt_tgt);
    }

    void accept(uint16_t n_accepted) override {
        GGML_UNUSED(n_accepted);
    }
};

// GLM-5.3 built-in MTP (one NextN layer) run as a draft context on an MTP-only model (convert_hf_to_gguf.py --mtp-only,
// loaded with --model-draft and --spec-type mtp). MTP row j (target position j) consumes the target's pre-norm hidden h_j and the
// token t_{j+1} and predicts t_{j+2}; its DSA cache holds one row per target position of the current draft window (base..), at
// MTP position j - base (NoPE: only the order matters). The target hidden rows come from the last target batch (t_embd_raw):
// after a verify batch [id_last, d_1..d_k] at positions P'.., rows 0..n_accepted are the hiddens of P'..P'+n_accepted, which is
// exactly the catch-up a later draft needs; after a plain single-token decode only the last row exists. A gap (rows that were
// never seen, e.g. while drafting was paused) restarts the window at the oldest available row.
// Drafts are greedy (argmax). n_max > 1 chains the head on its own block output (DeepSeek-V3 style); chained rows are removed
// from the head's cache after drafting (only verified target hiddens are kept).
struct common_speculative_state_mtp_head : public common_speculative_state {
    llama_context * ctx_tgt;
    llama_context * ctx_dft;

    int32_t n_embd  = 0;
    int32_t n_vocab = 0;

    llama_pos base   = -1; // target position of MTP row 0
    llama_pos n_rows = 0;  // MTP rows 0 .. n_rows-1 = target positions base .. base + n_rows - 1

    llama_pos prev_start   = -1; // target position of the first token (id_last) of the batch verifying the last draft
    int32_t        prev_n_draft = 0;  // tokens drafted after it

    size_t n_resets = 0;

    std::vector<float> hbuf;
    llama_batch batch;
    llama_sampler * backend_greedy = nullptr;
    bool backend_greedy_attached   = false;

    common_speculative_state_mtp_head(enum common_speculative_type type, llama_context * ctx_tgt, llama_context * ctx_dft)
        : common_speculative_state(type), ctx_tgt(ctx_tgt), ctx_dft(ctx_dft) {
        const auto * model = llama_get_model(ctx_dft);
        // width of one hidden row: n_embd for glm-dsa, hc * n_embd (the wide hyper-connection residual) for the qwen4exp head
        n_embd  = llama_model_is_mtp_only(model) && llama_model_n_embd_out(model) > 0 ? llama_model_n_embd_out(model) : llama_model_n_embd(model);
        n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        batch   = llama_batch_init(std::max<int32_t>(llama_n_ubatch(ctx_dft), 8), 0, 1);
        const int32_t tgt_w = llama_model_n_embd_out(llama_get_model(ctx_tgt));
        if (llama_model_n_embd(llama_get_model(ctx_tgt)) != llama_model_n_embd(model)) {
            LOG_ERR("%s: MTP head n_embd %d != target n_embd %d\n", __func__, llama_model_n_embd(model), llama_model_n_embd(llama_get_model(ctx_tgt)));
        }
        GGML_UNUSED(tgt_w);
    }

    ~common_speculative_state_mtp_head() override {
        if (backend_greedy) {
            if (ctx_dft && backend_greedy_attached) {
                llama_set_sampler(ctx_dft, 0, nullptr);
            }
            llama_sampler_free(backend_greedy);
            backend_greedy = nullptr;
        }
        LOG_INF("%s: MTP head: %zu window restarts\n", __func__, n_resets);
        llama_batch_free(batch);
    }

    void reset(llama_pos new_base) {
        llama_memory_clear(llama_get_memory(ctx_dft), true);
        base   = new_base;
        n_rows = 0;
        n_resets++;
    }

    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
        reset(-1);
        prev_start   = -1;
        prev_n_draft = 0;
    }

    int argmax_last(float * p_top) const {
        const float * logits = llama_get_logits_ith(ctx_dft, -1);
        int best = 0;
        float best_val = logits[0];
        for (int v = 1; v < n_vocab; ++v) {
            if (logits[v] > best_val) {
                best_val = logits[v];
                best = v;
            }
        }
        if (p_top) {
            const float thresh = best_val - 20.0f;
            float sum = 0.0f;
            for (int v = 0; v < n_vocab; ++v) {
                const float lv = logits[v];
                if (lv > thresh) {
                    sum += std::exp(lv - best_val);
                }
            }
            *p_top = 1.0f / sum;
        }
        return best;
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {
        result.clear();
        const llama_pos s0      = prev_start;
        const int32_t        s0_n    = prev_n_draft;
        prev_start   = -1;
        prev_n_draft = 0;

        const llama_pos P = (llama_pos) prompt_tgt.size(); // target holds 0..P-1, id_last goes to P
        const int32_t n_out = llama_get_embeddings_raw_n_tokens(ctx_tgt);
        if (P == 0 || n_out <= 0 || params.draft.n_max <= 0) {
            return;
        }

        // target hidden rows available from the last target batch
        //   verify batch of the previous draft: output rows 0.. = positions s0..; otherwise only the last row (= position P-1)
        const bool from_verify = s0 >= 0 && P - 1 >= s0 && P - 1 - s0 <= s0_n && P - 1 - s0 < n_out;
        const llama_pos lo_avail = from_verify ? s0 : P - 1;
        auto row = [&](llama_pos p) -> int32_t { return from_verify ? (int32_t) (p - s0) : n_out - 1; };

        if (base < 0 || base + n_rows < lo_avail) {
            reset(lo_avail);                         // gap: hiddens of some positions were never seen
        } else if (base + n_rows > P - 1) {
            // rows at or past P-1 (the target rolled back, or the last row is recomputed for its logits)
            llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, P - 1 - base, -1);
            n_rows = P - 1 - base;
        }
        llama_pos lo = base + n_rows;
        if ((uint32_t) (P - lo) > llama_n_ubatch(ctx_dft)) {
            reset(P - 1);
            lo = P - 1;
        }

        // When p_min <= 0 (default), attach a GPU greedy sampler so ctx_dft runs argmax on-device
        // and copies 4 bytes instead of n_vocab * 4 bytes (~1 MB) per draft step.
        const bool want_backend_greedy = (params.draft.p_min <= 0.0f);
        if (want_backend_greedy && !backend_greedy) {
            backend_greedy = llama_sampler_chain_init(llama_sampler_chain_default_params());
            llama_sampler_chain_add(backend_greedy, llama_sampler_init_greedy());
            backend_greedy_attached = llama_set_sampler(ctx_dft, 0, backend_greedy);
            if (!backend_greedy_attached) {
                llama_sampler_free(backend_greedy);
                backend_greedy = nullptr;
            }
        } else if (!want_backend_greedy && backend_greedy_attached) {
            llama_set_sampler(ctx_dft, 0, nullptr);
            backend_greedy_attached = false;
        }

        // catch-up rows lo .. P-1 in one decode, logits for the last
        const int32_t n = P - lo;
        hbuf.resize((size_t) n * n_embd);
        common_batch_clear(batch);
        for (int32_t i = 0; i < n; ++i) {
            const llama_pos j = lo + i;
            const float * h = llama_get_embeddings_raw_ith(ctx_tgt, row(j));
            if (!h) {
                LOG_WRN("%s: no target hidden for position %d\n", __func__, (int) j);
                reset(-1);
                return;
            }
            std::memcpy(hbuf.data() + (size_t) i * n_embd, h, (size_t) n_embd * sizeof(float));
            const llama_token t = j + 1 < P ? prompt_tgt[j + 1] : id_last;
            common_batch_add(batch, t, j - base, { 0 }, i == n - 1);
        }
        llama_set_input_hidden(ctx_dft, hbuf.data(), n);
        if (llama_decode(ctx_dft, batch) != 0) {
            LOG_WRN("%s: MTP head decode failed\n", __func__);
            reset(-1);
            return;
        }
        n_rows = P - base;

        const llama_token d0 = backend_greedy_attached ? llama_get_sampled_token_ith(ctx_dft, -1) : LLAMA_TOKEN_NULL;
        result.push_back(d0 != LLAMA_TOKEN_NULL ? d0 : argmax_last(nullptr));

        // chained drafts: the head on its own block output
        for (int i = 1; i < params.draft.n_max; ++i) {
            const float * h = llama_get_embeddings_raw_ith(ctx_dft, llama_get_embeddings_raw_n_tokens(ctx_dft) - 1);
            if (!h) {
                break;
            }
            hbuf.assign(h, h + n_embd);
            common_batch_clear(batch);
            common_batch_add(batch, result.back(), P - 1 + i - base, { 0 }, true);
            llama_set_input_hidden(ctx_dft, hbuf.data(), 1);
            if (llama_decode(ctx_dft, batch) != 0) {
                break;
            }
            float p_top = 1.0f;
            const llama_token ds = backend_greedy_attached ? llama_get_sampled_token_ith(ctx_dft, -1) : LLAMA_TOKEN_NULL;
            const int d = (ds != LLAMA_TOKEN_NULL) ? (int) ds : argmax_last(params.draft.p_min > 0.0f ? &p_top : nullptr);
            if (params.draft.p_min > 0.0f && p_top < params.draft.p_min) {
                break;
            }
            result.push_back(d);
        }
        if (params.draft.n_max > 1) {
            // keep verified rows only (through target position P-1)
            llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, n_rows, -1);
        }

        // TEST HOOK (tools/server/tests/unit/test_qwen4exp_mtp.py, never set in production): LLAMA_MTP_TEST_ORACLE = a comma list of the token ids of
        // prompt + plain greedy continuation. The head above still runs (window, hidden export, rollback of its own cache), but the drafts it returns are
        // the plain run's next tokens, every LLAMA_MTP_TEST_FLIP-th one replaced by a wrong token: a tiny random head accepts nothing, and the
        // verify / checkpoint-rollback path of the server needs both accepted and rejected drafts to be tested.
        if (const char * orc = getenv("LLAMA_MTP_TEST_ORACLE")) {
            static std::vector<llama_token> seq;
            if (seq.empty()) {
                for (const char * c = orc; *c; ) {
                    seq.push_back((llama_token) strtol(c, (char **) &c, 10));
                    if (*c == ',') ++c;
                }
            }
            const int flip = getenv("LLAMA_MTP_TEST_FLIP") ? atoi(getenv("LLAMA_MTP_TEST_FLIP")) : 4;
            static int64_t n_calls = 0;
            const bool in_seq = (size_t) P < seq.size() && seq[P] == id_last;
            result.clear();
            for (int32_t i = 0; in_seq && i < params.draft.n_max && (size_t) (P + 1 + i) < seq.size(); ++i) {
                llama_token t = seq[P + 1 + i];
                if (flip > 0 && (++n_calls % flip) == 0) {
                    t = (t + 7) % n_vocab;
                }
                result.push_back(t);
            }
        }

        prev_start   = P;
        prev_n_draft = (int32_t) result.size();
    }

    void accept(uint16_t n_accepted) override {
        GGML_UNUSED(n_accepted);
    }
};

// Medusa-style speculative decoding (classic/hydra/eagle_lite heads on final hidden state)
struct common_speculative_state_medusa : public common_speculative_state {
    llama_medusa * medusa = nullptr;
    llama_context * ctx_tgt = nullptr;

    common_speculative_state_medusa(
            enum common_speculative_type type,
            llama_context * ctx_tgt,
            const std::string & model_path)
        : common_speculative_state(type), ctx_tgt(ctx_tgt) {
        medusa = llama_medusa_init(model_path.c_str(), ctx_tgt);
        if (!medusa) {
            LOG_WRN("Failed to initialize Medusa from %s, speculation disabled\n", model_path.c_str());
        }
    }

    ~common_speculative_state_medusa() override {
        llama_medusa_free(medusa);
    }

    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
        llama_medusa_reset(medusa);
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {
        if (!medusa) return;
        result.clear();

        float * h = llama_get_embeddings_last(ctx_tgt);
        if (!h) return;

        const llama_model * model = llama_get_model(ctx_tgt);
        const auto * vocab = llama_model_get_vocab(model);
        const int n_vocab = llama_vocab_n_tokens(vocab);
        const int n_heads = llama_medusa_get_n_heads(medusa);
        const auto mode = llama_medusa_get_mode(medusa);

        llama_token t = id_last;

        for (int i = 0; i < params.draft.n_max && i < n_heads; ++i) {
            float * logits = llama_medusa_eval(medusa, h, t, i);
            if (!logits) break;

            // Greedy sample
            llama_token t_next = 0;
            float max_logit = -INFINITY;
            for (int v = 0; v < n_vocab; ++v) {
                if (logits[v] > max_logit) {
                    max_logit = logits[v];
                    t_next = v;
                }
            }

            // Confidence check
            if (params.draft.p_min > 0.0f && i > 0) {
                float sum_exp = 0.0f;
                for (int v = 0; v < n_vocab; ++v) {
                    sum_exp += expf(logits[v] - max_logit);
                }
                float p_top = 1.0f / sum_exp;
                if (p_top < params.draft.p_min) break;
            }

            result.push_back(t_next);

            // For hydra/eagle_lite: chain through hidden states
            // For classic: h stays the same (each head independently uses h_last)
            if (mode != LLAMA_MEDUSA_CLASSIC) {
                h = llama_medusa_get_hidden(medusa);
            }
            t = t_next;
        }

        GGML_UNUSED(prompt_tgt);
    }

    void accept(uint16_t n_accepted) override {
        GGML_UNUSED(n_accepted);
    }
};

// ---------------------------------------------------------------------------
// Native ZAYA1.5 self-speculative diffusion + rank-R Markov draft heads
// (diff_output, diff_markov_w1, diff_markov_w2 embedded in the main GGUF).
//
// Default mode: fast zero-backbone GPU Markov rollout from the accepted final
// hidden state h_last (exact row n_accepted of t_embd_raw).
// Optional masked-block mode (LLAMA_ZAYA_DIFF_MASK=1): feeds K mask tokens
// (zaya.single_forward.mask_token_id) through ctx_tgt to obtain per-position
// hidden states h_0..h_{K-1}, runs diff_output + Markov chain, and rolls back
// the K mask slots via O(1) CCA recurrent snapshot rollback.
// ---------------------------------------------------------------------------
struct common_speculative_state_zaya_diff : public common_speculative_state {
    llama_context    * ctx_tgt = nullptr;
    llama_zaya_draft * zdft    = nullptr;
    int32_t                 seq_id  = 0;

    int32_t  block_size      = 16;
    int32_t  mask_token      = 4;
    bool     use_mask_block  = false;
    bool     use_single_fwd  = false;
    bool     use_adl         = false;
    bool     adl_has_obs     = false;
    float    adl_ema_acc     = 4.0f;
    int32_t  last_n_draft    = 0;
    int32_t  last_n_accepted = -1;

    common_speculative_state_zaya_diff(
            enum common_speculative_type type,
            llama_context * ctx_tgt,
            int32_t seq_id = 0)
        : common_speculative_state(type), ctx_tgt(ctx_tgt), seq_id(seq_id) {
        const auto * model = llama_get_model(ctx_tgt);
        zdft = llama_zaya_draft_init(ctx_tgt);
        if (!zdft) {
            LOG_WRN("%s: model has no ZAYA diffusion draft heads (diff_output), zaya_diff disabled\n", __func__);
            return;
        }
        if (llama_zaya_draft_is_cpu(zdft)) {
            const char * allow_cpu = getenv("LLAMA_ZAYA_DIFF_ALLOW_CPU");
            if (!allow_cpu || allow_cpu[0] == '0') {
                LOG_WRN("%s: zaya_diff draft head is on CPU; disabling zaya_diff (sparse MoE verify/canvas is slower than bs=1 on CPU; set LLAMA_ZAYA_DIFF_ALLOW_CPU=1 to force)\n", __func__);
                llama_zaya_draft_free(zdft);
                zdft = nullptr;
                return;
            }
        }
        block_size = std::max<int32_t>(2, (int32_t) llama_model_zaya_diff_block_size(model));
        mask_token = llama_model_zaya_diff_mask_token(model);
        const char * em = getenv("LLAMA_ZAYA_DIFF_MASK");
        use_mask_block = (em && em[0] == '1' && mask_token >= 0);
        const char * esf = getenv("LLAMA_ZAYA_SINGLE_FORWARD");
        if (!esf) {
            esf = getenv("LLAMA_ZAYA_DIFF_SF");
        }
        if (!esf) {
            esf = getenv("LLAMA_ZAYA_DIFF_SINGLE_FORWARD");
        }
        use_single_fwd = (mask_token >= 0) && (!esf || esf[0] != '0');
        const char * eadl = getenv("LLAMA_ZAYA_DIFF_ADL");
        use_adl = (eadl && eadl[0] != '\0' && eadl[0] != '0');
    }

    llama_tokens draft_from_canvas(
            const common_params_speculative & params,
            int32_t canvas_row0,
            int32_t n_canvas,
            int32_t n_accepted,
            llama_token id_last,
            int32_t n_draft) {
        llama_tokens result;
        if (!zdft || n_draft <= 0 || n_canvas <= 0) {
            return result;
        }
        const int32_t n_embd = llama_model_n_embd(llama_get_model(ctx_tgt));
        const int32_t n_raw  = llama_get_embeddings_raw_n_tokens(ctx_tgt);
        // Canvas row m sits at RoPE position P + 1 + m and predicts token x_{P + 1 + m}.
        // After accepting `n_accepted` drafts, `id_last` is the newly committed token at P + 1 + n_accepted,
        // so the first next-block draft (position P + 2 + n_accepted) starts at canvas index `n_accepted + 1`.
        const int32_t offset = n_accepted + 1;
        if (n_embd <= 0 || canvas_row0 < 0 || offset >= n_canvas || canvas_row0 + offset >= n_raw) {
            return result;
        }
        const int32_t start_row = canvas_row0 + offset;
        const int32_t avail     = std::min<int32_t>(n_draft, std::min<int32_t>(canvas_row0 + n_canvas - start_row, n_raw - start_row));
        if (avail <= 0) {
            return result;
        }
        std::vector<float> h_block((size_t) avail * (size_t) n_embd);
        for (int32_t i = 0; i < avail; ++i) {
            const float * hi = llama_get_embeddings_raw_ith(ctx_tgt, start_row + i);
            if (!hi) {
                return result;
            }
            std::memcpy(h_block.data() + (size_t) i * (size_t) n_embd, hi, (size_t) n_embd * sizeof(float));
        }
        result.resize((size_t) avail);
        const int32_t n_out = llama_zaya_draft_step(zdft, h_block.data(), avail, id_last, avail, params.draft.p_min, result.data());
        result.resize((size_t) std::max<int32_t>(0, n_out));
        return result;
    }

    ~common_speculative_state_zaya_diff() override {
        if (zdft) {
            llama_zaya_draft_free(zdft);
        }
    }

    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
        last_n_draft    = 0;
        last_n_accepted = -1;
        adl_has_obs     = false;
        adl_ema_acc     = std::max<float>(2.0f, 0.5f * (float) std::max<int32_t>(2, block_size - 1));
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {
        GGML_UNUSED(prompt_tgt);
        result.clear();
        if (!zdft) {
            return;
        }

        int32_t n_draft = std::min<int32_t>(params.draft.n_max, block_size - 1);
        if (use_adl && adl_has_obs) {
            const int32_t adl_target = std::clamp<int32_t>((int32_t) std::ceil(adl_ema_acc) + 2, 2, block_size - 1);
            n_draft = std::min<int32_t>(n_draft, adl_target);
        }
        const int32_t rb_max = llama_memory_spec_rollback_max(llama_get_memory(ctx_tgt));
        if (rb_max > 0) {
            n_draft = std::min<int32_t>(n_draft, rb_max);
        }
        if (n_draft <= 0) {
            return;
        }

        // Select the exact post-norm hidden row for the last accepted token:
        // after a verify batch of (1 + last_n_draft) tokens, row index is last_n_accepted (0 if accept() was not called).
        const int32_t n_raw = llama_get_embeddings_raw_n_tokens(ctx_tgt);
        float * h = nullptr;
        if (last_n_draft > 0 && n_raw > 1) {
            const int32_t row_idx = std::clamp<int32_t>(last_n_accepted > 0 ? last_n_accepted : 0, 0, n_raw - 1);
            h = llama_get_embeddings_raw_ith(ctx_tgt, row_idx);
        }
        if (!h) {
            h = llama_get_embeddings_last(ctx_tgt);
        }
        if (!h) {
            return;
        }

        result.resize((size_t) n_draft);
        int32_t n_out = 0;

        if (use_mask_block && n_draft >= 2) {
            // Optional masked-block mode: checkpoint recurrent state, run [id_last, MASK, ..., MASK] through
            // ctx_tgt to extract per-position diffusion hidden states, then restore recurrent + KV state cleanly.
            auto * mem = llama_get_memory(ctx_tgt);
            const llama_pos pos_max = llama_memory_seq_pos_max(mem, seq_id);
            const int32_t n_embd = llama_model_n_embd(llama_get_model(ctx_tgt));
            void * ckpt = (pos_max >= 0 && n_embd > 0 && llama_memory_supports_checkpoint(mem))
                    ? llama_memory_checkpoint_save(mem, seq_id) : nullptr;
            if (ckpt) {
                llama_batch mb = llama_batch_init(n_draft, 0, 1);
                for (int32_t i = 0; i < n_draft; ++i) {
                    common_batch_add(mb, i == 0 ? id_last : (llama_token) mask_token, pos_max + 1 + i, { seq_id }, true);
                }
                const int rc = llama_decode(ctx_tgt, mb);
                llama_batch_free(mb);
                std::vector<float> h_block;
                bool ok = (rc == 0);
                if (ok) {
                    h_block.resize((size_t) n_draft * (size_t) n_embd);
                    for (int32_t i = 0; i < n_draft; ++i) {
                        float * hi = llama_get_embeddings_raw_ith(ctx_tgt, i);
                        if (!hi) { ok = false; break; }
                        std::memcpy(h_block.data() + (size_t) i * (size_t) n_embd, hi, (size_t) n_embd * sizeof(float));
                    }
                }
                // Restore recurrent state + roll back KV cache to pos_max
                llama_memory_checkpoint_restore(mem, ckpt);
                llama_memory_seq_rm_attn_only(mem, seq_id, pos_max + 1, -1);
                if (ok) {
                    n_out = llama_zaya_draft_step(zdft, h_block.data(), n_draft, id_last, n_draft, params.draft.p_min, result.data());
                }
            }
        }

        if (n_out == 0) {
            // Fast zero-backbone GPU Markov rollout from h_last
            n_out = llama_zaya_draft_step(zdft, h, 1, id_last, n_draft, params.draft.p_min, result.data());
        }

        result.resize((size_t) std::max<int32_t>(0, n_out));
        last_n_accepted = 0;
        last_n_draft    = (int32_t) result.size();
    }

    void accept(uint16_t n_accepted) override {
        last_n_accepted = (int32_t) n_accepted;
        if (use_adl) {
            adl_ema_acc = adl_has_obs ? (0.7f * adl_ema_acc + 0.3f * (float) n_accepted) : (float) n_accepted;
            adl_has_obs = true;
        }
    }
};

// DFlash block diffusion speculative decoding
// ---------------------------------------------------------------------------
// DFlash v2: persistent KV materialization speculative decoding
// ---------------------------------------------------------------------------
struct common_speculative_state_dflash : public common_speculative_state {
    llama_dflash * dflash = nullptr;
    llama_context * ctx_tgt = nullptr;
    int n_steps = 1;
    bool features_stale = true;  // true = layer_output_bufs already materialized, skip

    common_speculative_state_dflash(
            enum common_speculative_type type,
            llama_context * ctx_tgt,
            const std::string & model_path,
            int n_steps)
        : common_speculative_state(type), ctx_tgt(ctx_tgt), n_steps(n_steps) {
        dflash = llama_dflash_init(model_path.c_str(), ctx_tgt);
        if (!dflash) {
            LOG_WRN("Failed to initialize DFlash from %s, speculation disabled\n", model_path.c_str());
        } else {
            // Register layer indices for feature capture
            const int32_t * indices = llama_dflash_get_layer_indices(dflash);
            int n_layers = llama_dflash_get_n_feature_layers(dflash);
            llama_set_layer_output_indices(ctx_tgt, indices, n_layers);

            // Always capture all tokens (needed for prefill + verify materialization)
            llama_set_layer_output_all_tokens(ctx_tgt, true);

            LOG_INF("DFlash v2: block_size=%d, n_feature_layers=%d, mask_token=%d%s\n",
                    llama_dflash_get_block_size(dflash), n_layers,
                    llama_dflash_get_mask_token_id(dflash),
                    llama_dflash_is_dflash2(dflash) ? ", dflash2-selector" : "");
        }
    }

    ~common_speculative_state_dflash() override {
        llama_dflash_free(dflash);
    }

    void begin(const llama_tokens & prompt) override {
        if (!dflash) { return; }

        llama_dflash_reset(dflash);

        // Don't materialize here — the prefill features may not be captured yet
        // (the eval callback fires during graph_compute, which may not have run yet
        // at the time begin() is called). Instead, mark features as pending and
        // materialize on the first accept() call when the verify pass captures
        // real features.
        features_stale = true;  // will be set to false by accept() when real features arrive

        GGML_UNUSED(prompt);
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {
        if (!dflash) { return; }
        result.clear();

        const llama_model * model = llama_get_model(ctx_tgt);
        const auto * vocab = llama_model_get_vocab(model);
        const int n_vocab = llama_vocab_n_tokens(vocab);
        const int block_size = llama_dflash_get_block_size(dflash);
        const int32_t mask_id = llama_dflash_get_mask_token_id(dflash);

        // If pool is empty, try to materialize from captured features.
        // This handles the first draft after begin() when features weren't ready at begin() time.
        const int pool_before = llama_dflash_get_kv_len(dflash);
        if (pool_before <= 0) {
            const int32_t * idx = llama_dflash_get_layer_indices(dflash);
            int nc = idx ? llama_get_layer_output_n_tokens(ctx_tgt, idx[0]) : 0;
            fprintf(stderr, "DFLASH_DRAFT: pool empty, attempting materialize (n_captured=%d, stale=%d)\n", nc, (int)features_stale);
            features_stale = false;
            materialize_captured_features();
            fprintf(stderr, "DFLASH_DRAFT: after materialize, pool_len=%d\n", llama_dflash_get_kv_len(dflash));
        }

        const int cur_seq_len = llama_dflash_get_kv_len(dflash);
        if (cur_seq_len <= 0) {
            fprintf(stderr, "DFLASH_DRAFT: pool still empty, skipping draft\n");
            return;
        }

        // Build block tokens: anchor (last verified) + mask tokens
        std::vector<llama_token> block_tokens(block_size, mask_id > 0 ? mask_id : id_last);
        block_tokens[0] = id_last;

        // Run decoder
        float * logits = llama_dflash_decode(dflash, block_tokens.data(), cur_seq_len);
        if (!logits) { return; }

        // DFlash2 (selector): drafts come from the greedy lattice walk and never
        // touch the raw logits
        const int32_t selector_top_k = llama_dflash_get_selector_top_k(dflash);
        if (selector_top_k > 0) {
            const float * lattice = llama_dflash_get_lattice(dflash);
            GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");

            const int32_t n_embd_row = llama_dflash_get_n_embd(dflash);
            std::vector<int32_t> walked(std::max(block_size - 1, 1));
            const int32_t n_walked = llama_dflash2_walk_lattice(
                    lattice, n_embd_row, selector_top_k, block_size,
                    params.draft.p_min, params.draft.n_min, walked.data());

            const int32_t n_take = std::min(n_walked, (int32_t) params.draft.n_max);
            for (int32_t i = 0; i < n_take; i++) {
                result.push_back((llama_token) walked[i]);
            }
            GGML_UNUSED(prompt_tgt);
            return;
        }

        // Greedy decode: skip position 0 (anchor prediction), use positions 1..block_size-1
        // SGLang does: draft_hidden[:, 1:, :] — position 0 is the anchor, its output is discarded.
        const int draft_start = 1;
        const int draft_count = std::min(block_size - 1, (int)params.draft.n_max);

        // Debug: check feature values
        {
            const int32_t * idx = llama_dflash_get_layer_indices(dflash);
            const int ne = llama_dflash_get_n_embd(dflash);
            int nc = llama_get_layer_output_n_tokens(ctx_tgt, idx ? idx[0] : 0);
            float * lh0 = idx ? llama_get_layer_output(ctx_tgt, idx[0]) : nullptr;
            float norm0 = 0;
            if (lh0 && nc > 0) {
                for (int i = 0; i < ne; i++) norm0 += lh0[(nc-1)*ne + i] * lh0[(nc-1)*ne + i];
            }
            fprintf(stderr, "DFLASH_DEBUG: anchor=%d, pool_len=%d, n_captured=%d, feat_norm=%.4f, drafting pos %d..%d\n",
                    id_last, cur_seq_len, nc, sqrtf(norm0), draft_start, draft_start + draft_count - 1);
        }

        for (int pos = draft_start; pos < draft_start + draft_count; pos++) {
            const float * pos_logits = logits + (size_t)pos * n_vocab;
            llama_token best = 0;
            float max_logit = -INFINITY;
            for (int v = 0; v < n_vocab; v++) {
                if (pos_logits[v] > max_logit) {
                    max_logit = pos_logits[v];
                    best = v;
                }
            }
            fprintf(stderr, "  pos[%2d]: best=%6d (%.2f)\n", pos, best, max_logit);
            result.push_back(best);
        }

        GGML_UNUSED(prompt_tgt);
    }

    void accept(uint16_t n_accepted) override {
        // Materialize accepted + bonus token features.
        // These were captured during the target's verify forward pass.
        features_stale = false;
        materialize_captured_features();
        GGML_UNUSED(n_accepted);
    }

private:
    // Gather captured layer outputs and materialize them into the draft KV pool.
    // Skips if features are stale (already materialized from the same forward pass).
    void materialize_captured_features() {
        if (features_stale) { return; }
        features_stale = true;  // mark as consumed — caller must set false before next call

        const int n_feat = llama_dflash_get_n_feature_layers(dflash);
        const int32_t * indices = llama_dflash_get_layer_indices(dflash);
        const int n_embd = llama_dflash_get_n_embd(dflash);

        if (!indices || n_feat <= 0) { return; }

        int n_captured = llama_get_layer_output_n_tokens(ctx_tgt, indices[0]);
        // Debug: check what's in the buffers at materialization time
        {
            float * lh0 = llama_get_layer_output(ctx_tgt, indices[0]);
            float norm = 0;
            if (lh0 && n_captured > 0) {
                int last = (n_captured - 1) * n_embd;
                for (int i = 0; i < std::min(64, n_embd); i++) norm += lh0[last + i] * lh0[last + i];
            }
            fprintf(stderr, "MATERIALIZE_DEBUG: n_captured=%d, feat_norm64=%.4f, pool_len=%d\n",
                    n_captured, sqrtf(norm), llama_dflash_get_kv_len(dflash));
        }
        if (n_captured <= 0) { return; }

        const int feat_dim = n_feat * n_embd;

        // Build interleaved features
        std::vector<float> features((size_t)feat_dim * n_captured);
        for (int t = 0; t < n_captured; t++) {
            for (int j = 0; j < n_feat; j++) {
                float * lh = llama_get_layer_output(ctx_tgt, indices[j]);
                if (lh) {
                    memcpy(features.data() + (size_t)t * feat_dim + (size_t)j * n_embd,
                           lh + (size_t)t * n_embd, n_embd * sizeof(float));
                }
            }
        }

        // Positions: kv_len, kv_len+1, ..., kv_len+n_captured-1
        const int kv_len = llama_dflash_get_kv_len(dflash);
        std::vector<int32_t> positions(n_captured);
        for (int i = 0; i < n_captured; i++) {
            positions[i] = kv_len + i;
        }

        llama_dflash_materialize(dflash, features.data(), positions.data(), n_captured);
    }
};

// DEagle hybrid speculative decoding (EAGLE3 features + DFlash block-parallel decoder)
struct common_speculative_state_deagle : public common_speculative_state {
    llama_deagle * deagle = nullptr;
    llama_context * ctx_tgt = nullptr;

    common_speculative_state_deagle(
            enum common_speculative_type type,
            llama_context * ctx_tgt,
            const std::string & model_path)
        : common_speculative_state(type), ctx_tgt(ctx_tgt) {
        deagle = llama_deagle_init(model_path.c_str(), ctx_tgt);
        if (!deagle) {
            LOG_WRN("Failed to initialize DEagle from %s, speculation disabled\n", model_path.c_str());
        } else {
            // Register layer indices for feature capture
            const int32_t * indices = llama_deagle_get_layer_indices(deagle);
            int n_layers = llama_deagle_get_n_feature_layers(deagle);
            llama_set_layer_output_indices(ctx_tgt, indices, n_layers);

            LOG_INF("DEagle: block_size=%d, n_decoder_layers=%d, n_feature_layers=%d\n",
                    llama_deagle_get_block_size(deagle),
                    llama_deagle_get_n_decoder_layers(deagle),
                    n_layers);
        }
    }

    ~common_speculative_state_deagle() override {
        llama_deagle_free(deagle);
    }

    void begin(const llama_tokens & prompt) override {
        if (!deagle) return;
        llama_deagle_reset(deagle);
        GGML_UNUSED(prompt);
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {
        if (!deagle) return;
        result.clear();

        float * h_last = llama_get_embeddings_last(ctx_tgt);
        if (!h_last) return;

        const llama_model * model = llama_get_model(ctx_tgt);
        const auto * vocab = llama_model_get_vocab(model);
        const int n_vocab = llama_vocab_n_tokens(vocab);
        const int n_embd = llama_model_n_embd(model);
        const int block_size = llama_deagle_get_block_size(deagle);
        const int n_feat = llama_deagle_get_n_feature_layers(deagle);
        const int32_t * indices = llama_deagle_get_layer_indices(deagle);

        // Gather features from captured layer outputs
        std::vector<float> features(n_feat * n_embd);
        for (int j = 0; j < n_feat; j++) {
            float * layer_h = indices ? llama_get_layer_output(ctx_tgt, indices[j]) : nullptr;
            if (layer_h) {
                memcpy(features.data() + j * n_embd, layer_h, n_embd * sizeof(float));
            } else {
                memcpy(features.data() + j * n_embd, h_last, n_embd * sizeof(float));
            }
        }

        // Check feature norms for sanity
        {
            float norm0 = 0;
            for (int i = 0; i < std::min(n_embd, 64); i++) norm0 += features[i] * features[i];
            LOG_INF("DEagle draft: anchor=%d, feat_norm64=%.4f, n_feat=%d\n", id_last, sqrtf(norm0), n_feat);
        }

        // Block decode: features + anchor -> logits [n_vocab * block_size]
        float * logits = llama_deagle_decode(deagle, features.data(), id_last);
        if (!logits) return;

        // Debug: show top-1 token at each position
        {
            LOG_INF("DEagle block logits:\n");
            for (int pos = 0; pos < block_size; pos++) {
                const float * pl = logits + (size_t)pos * n_vocab;
                llama_token best = 0;
                float best_l = -INFINITY;
                for (int v = 0; v < n_vocab; v++) {
                    if (pl[v] > best_l) { best_l = pl[v]; best = v; }
                }
                float sum_exp = 0;
                for (int v = 0; v < n_vocab; v++) sum_exp += expf(pl[v] - best_l);
                float prob = 1.0f / sum_exp;
                LOG_INF("  pos[%d]: token=%d logit=%.2f prob=%.4f\n", pos, best, best_l, prob);
            }
        }

        // Greedy decode positions 1..block_size-1 (position 0 predicts the anchor's next token)
        const int draft_count = std::min(block_size - 1, (int)params.draft.n_max);
        for (int pos = 1; pos <= draft_count; pos++) {
            const float * pos_logits = logits + (size_t)pos * n_vocab;
            llama_token best = 0;
            float max_logit = -INFINITY;
            for (int v = 0; v < n_vocab; v++) {
                if (pos_logits[v] > max_logit) {
                    max_logit = pos_logits[v];
                    best = v;
                }
            }

            // Confidence check (softmax top-1)
            if (params.draft.p_min > 0.0f && pos > 1) {
                float sum_exp = 0.0f;
                for (int v = 0; v < n_vocab; v++) {
                    sum_exp += expf(pos_logits[v] - max_logit);
                }
                float p_top = 1.0f / sum_exp;
                if (p_top < params.draft.p_min) break;
            }

            result.push_back(best);
        }

        GGML_UNUSED(prompt_tgt);
    }

    void accept(uint16_t n_accepted) override {
        GGML_UNUSED(n_accepted);
    }
};

// state of self-speculation (simple implementation, not ngram-map)
// DeepSeek V4 Flash DSpark (Task 16B): the 3 draft stages + Markov chain + confidence head that ship inside the main GGUF (src/llama-memory-dsv4-draft.h).
// The target exports the main hidden rows of its OUTPUT rows (LLAMA_DSV4_DSPARK_HIDDEN=1, set by common_context_params_to_llama for this type). The draft ring takes the
// rows of positions that the target ACCEPTED only: the rows of a verify batch beyond the accepted prefix are never fed, so a rejected draft needs no draft-side rollback; a
// target that rolled back below the draft's end (prompt reuse, a retried request) truncates the ring (<= R) or restarts it. After a long prompt only the last prompt row is
// an output row, so the ring starts with a masked gap: the draft sees little context until the window refills (quality, never correctness).
// LLAMA_DSPARK_CONF_MIN=<p>: cut the block at the first draft whose sigmoid(confidence) < p (default 0 = never; the reference evaluates with 0).
struct common_speculative_state_dspark : public common_speculative_state {
    llama_context * ctx_tgt;
    llama_dsv4_draft_handle * dft = nullptr;
    int32_t block = 0;
    int64_t width = 0;
    float conf_min = 0.0f;
    bool  debug = false;                                           // LLAMA_DSPARK_DEBUG=1: one log line per draft (position, anchor, ids, confidence)

    llama_pos prev_start   = -1; // target position of the anchor of the batch verifying the last draft
    int32_t        prev_n_draft = 0;
    size_t n_resets = 0, n_gaps = 0;
    int64_t t_extend_us = 0, t_run_us = 0, n_runs = 0;
    std::vector<float> rows;

    // Task 16E adaptive speculation (LLAMA_DSPARK_ADAPT=0 turns it off): the block length follows the confidence head and the measured verify cost of k + 1 rows
    // (LLAMA_DSPARK_VERIFY_MS = "v1,v2,.." ms of 1, 2, .. rows; the default is the Task 16D measurement), and a gate skips drafting while the measured tokens per ms of the drafted steps
    // stay below a plain step's (LLAMA_DSPARK_GATE_THR, default 1.0; probes with a doubling back-off). The draft call's own time is measured, so a faster draft (GPU) needs no setting.
    bool adapt = true;
    std::vector<double> verify_ms;
    llama_dsv4_gate_handle * gate = nullptr;
    int64_t  gate_P = -1;       // the P of the last drafted step (committed tokens of that step = the next P - gate_P)
    int32_t  gate_k = 0;        // drafts of the last drafted step
    double   gate_draft_ms = 0; // its draft call's cost
    uint64_t n_gate_skips = 0, n_len_cuts = 0, n_steps_drafted = 0, n_drafted_total = 0;

    // Task 18B hybrid (LLAMA_DSPARK_SUFFIX=1; off by default until it is measured on the cluster): a suffix-decoding candidate beside the DSpark block, chosen per step by the
    // calibrated expected-rate rule with two realised-rate gates (src/llama-dsv4-hybrid-ctrl.h). Replaces the adaptive block length and the gate above while on.
    //   LLAMA_SUFFIX_KMAX (default 7, also bounded by --spec-draft-n-max), LLAMA_SUFFIX_MARGIN (default 1.5: the suffix must beat DSpark's realised rate by this factor to
    //   skip the DSpark run), LLAMA_SUFFIX_MS (default 0.3, the lookup cost), LLAMA_SUFFIX_DEBUG=1 (one log line per step with the source)
    llama_dsv4_hybrid_handle * hyb = nullptr;
    bool     hyb_debug = false;
    int64_t  hyb_P = -1;                  // the P of the last hybrid step (its outcome is read at the next draft call)
    int32_t  hyb_k = 0;
    std::vector<int32_t> hyb_tok;

    int32_t seq = 0;                                               // the target sequence whose hidden rows this draft reads

    common_speculative_state_dspark(enum common_speculative_type type, llama_context * ctx_tgt, llama_dsv4_draft_handle * dft, int32_t seq = 0)
        : common_speculative_state(type), ctx_tgt(ctx_tgt), dft(dft), seq(seq) {
        block = llama_dsv4_draft_block(dft);
        width = llama_dsv4_draft_width(dft);
        if (const char * e = getenv("LLAMA_DSPARK_CONF_MIN")) {
            conf_min = (float) atof(e);
        }
        debug = getenv("LLAMA_DSPARK_DEBUG") && *getenv("LLAMA_DSPARK_DEBUG") == '1';
        const char * ea = getenv("LLAMA_DSPARK_ADAPT");
        adapt = !(ea && *ea == '0');
        // ms of 1..6 rows: Task 16F measurement (hash check on the last layer only, draft 12.7 ms with the fast argmax: fixed-K steps 70.6 / 80.6 / 86.9 / 92.3 / 99.8 ms
        // minus the draft); Task 16E was 51.5,61,71.5,79,88,97, the 16D CPU-draft build 52,64,76,82,96,104
        std::string vs = "48.6,57.9,67.9,74.2,79.6,87.1";
        if (const char * e = getenv("LLAMA_DSPARK_VERIFY_MS")) {
            vs = e;
        }
        for (size_t i = 0; i < vs.size();) {
            size_t j = vs.find(',', i);
            if (j == std::string::npos) j = vs.size();
            const double x = atof(vs.substr(i, j - i).c_str());
            if (x > 0) verify_ms.push_back(x);
            i = j + 1;
        }
        if (adapt && verify_ms.size() >= 2) {
            const char * et = getenv("LLAMA_DSPARK_GATE_THR");
            gate = llama_dsv4_gate_init(verify_ms.data(), (int32_t) verify_ms.size(), et ? atof(et) : 1.0, 16, 256);
        } else {
            adapt = false;
        }
        const char * es = getenv("LLAMA_DSPARK_SUFFIX");
        if (es && *es == '1') {
            auto envd = [](const char * n, double dflt) { const char * e = getenv(n); return e && *e ? atof(e) : dflt; };
            // Task 18B cluster measurement (build18b, suffix-only steps, no draft): ms of 4 .. 8 rows 79.8 85.2 94.1 101.2 108.4, one-row step 48.8, and a COST CLIFF at 9 rows (212 ms: the
            // grouped mul_mm_id path covers 2..8 rows). The hybrid prices candidates with this table and never proposes more than table.size() - 1 drafts (rows beyond it are not extrapolated).
            // LLAMA_SUFFIX_VERIFY_MS = "v1,v2,.." overrides it.
            std::vector<double> hv = { 48.8, 59.1, 69.5, 79.8, 85.2, 94.1, 101.2, 108.4 };
            if (const char * eh = getenv("LLAMA_SUFFIX_VERIFY_MS")) {
                hv.clear();
                for (const char * q = eh; *q;) {
                    char * end = nullptr;
                    const double x = strtod(q, &end);
                    if (end == q) break;
                    if (x > 0) hv.push_back(x);
                    q = *end == ',' ? end + 1 : end;
                }
            }
            const char * et = getenv("LLAMA_DSPARK_GATE_THR");
            hyb = hv.size() >= 2 ? llama_dsv4_hybrid_init(hv.data(), (int32_t) hv.size(), 12.7, envd("LLAMA_SUFFIX_MS", 0.3), envd("LLAMA_SUFFIX_MARGIN", 1.5),
                                              (int32_t) envd("LLAMA_SUFFIX_KMAX", 7), et ? atof(et) : 1.0, 16, 256) : nullptr;
            const char * ed = getenv("LLAMA_SUFFIX_DEBUG");
            hyb_debug = ed && *ed == '1';
            LOG_INF("%s: DSpark + suffix hybrid ON (kmax %d of a %zu-row cost table, margin %.2f)\n", __func__, (int) envd("LLAMA_SUFFIX_KMAX", 7), hv.size(), envd("LLAMA_SUFFIX_MARGIN", 1.5));
        }
    }

    ~common_speculative_state_dspark() override {
        LOG_INF("%s: DSpark draft: %zu ring restarts, %zu masked-gap catch-ups, %lld draft runs: %.1f ms per run + %.1f ms per run of ring extension\n", __func__, n_resets, n_gaps,
                (long long) n_runs, n_runs ? t_run_us / 1000.0 / n_runs : 0.0, n_runs ? t_extend_us / 1000.0 / n_runs : 0.0);
        if (adapt) {
            LOG_INF("%s: DSpark adaptive: %llu drafted steps (%llu drafts), %llu blocks cut by the confidence / cost rule, %llu steps skipped by the gate\n", __func__,
                    (unsigned long long) n_steps_drafted, (unsigned long long) n_drafted_total, (unsigned long long) n_len_cuts, (unsigned long long) n_gate_skips);
        }
        if (hyb) {
            uint64_t st[8];
            llama_dsv4_hybrid_stats(hyb, st);
            LOG_INF("%s: DSpark + suffix hybrid: %llu steps: suffix %llu, dspark %llu, merged %llu, none %llu; DSpark run skipped for a better suffix %llu, by its gate %llu; suffix gate %llu\n", __func__,
                    (unsigned long long) st[0], (unsigned long long) st[1], (unsigned long long) st[2], (unsigned long long) st[3], (unsigned long long) st[4], (unsigned long long) st[5],
                    (unsigned long long) st[6], (unsigned long long) st[7]);
            llama_dsv4_hybrid_free(hyb);
        }
        llama_dsv4_draft_free(dft);
        if (gate) {
            llama_dsv4_gate_free(gate);
        }
    }

    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
        llama_dsv4_draft_clear(dft);
        prev_start   = -1;
        prev_n_draft = 0;
        gate_P       = -1;
        if (gate) {
            llama_dsv4_gate_reset(gate);
        }
        if (hyb) {
            llama_dsv4_hybrid_reset(hyb);
            hyb_P = -1;
        }
    }

    // the DSpark draft run for the step at position P (id_last goes to P): catches the ring up with the accepted hidden rows, then runs the draft graphs. false: no draft this step.
    bool dspark_block(int64_t P, llama_token id_last, std::vector<int32_t> & ids, std::vector<float> & conf, double & run_ms) {
        // The hidden rows come from the target context's position-keyed host ring (Task 16D: every row of every ubatch, so a prompt that ends in a short ubatch and the rows of
        // a verify batch are all there). Only positions < P are read, i.e. only ACCEPTED rows: a rejected row of the verify batch is never fed to the draft.
        int64_t have = llama_dsv4_draft_n_tokens(dft);
        if (have > P) {                                               // the target rolled back below the ring (prompt reuse / a retried request)
            if (!llama_dsv4_draft_seq_rm(dft, P)) {
                llama_dsv4_draft_clear(dft);
                n_resets++;
            }
            have = llama_dsv4_draft_n_tokens(dft);
        }
        if (have < P) {
            // the longest contiguous suffix [s, P) of rows the ring holds, at most one window
            const int64_t win = std::min<int64_t>(P - have, 128);
            int64_t s = P;
            while (s > P - win && llama_dsv4_hidden_row_seq(ctx_tgt, seq, s - 1)) {
                --s;
            }
            if (s == P) {
                LOG_WRN("%s: no target hidden for position %d\n", __func__, (int) (P - 1));
                return false;
            }
            if (s > have) {
                n_gaps++;                                              // hiddens of the positions [have, s) were never exported: they stay masked
            }
            rows.clear();
            for (int64_t p = s; p < P; ++p) {
                const float * h = llama_dsv4_hidden_row_seq(ctx_tgt, seq, p);
                rows.insert(rows.end(), h, h + width);
            }
            const int64_t t0 = ggml_time_us();
            if (!llama_dsv4_draft_extend(dft, rows.data(), s, P - s)) {
                llama_dsv4_draft_clear(dft);
                n_resets++;
                return false;
            }
            t_extend_us += ggml_time_us() - t0;
        }
        if (llama_dsv4_draft_n_tokens(dft) != P) {
            return false;
        }
        ids.assign((size_t) block, 0);
        conf.assign((size_t) block, 0.0f);
        const int64_t t1 = ggml_time_us();
        run_ms = 0;
        if (!llama_dsv4_draft_run(dft, id_last, ids.data(), conf.data())) {
            LOG_WRN("%s: DSpark draft failed\n", __func__);
            return false;
        }
        t_run_us += ggml_time_us() - t1;
        run_ms = (ggml_time_us() - t1) / 1000.0;
        n_runs++;
        return true;
    }

    // Task 18B: one hybrid step. The outcome of the previous step is read from the stream itself: it committed P - hyb_P tokens (the anchor + the accepted drafts), the accepted drafts are
    // prompt_tgt[hyb_P + 1 .. P) and the bonus is id_last, i.e. exactly the target's tokens after the previous anchor.
    void draft_hybrid(const common_params_speculative & params, const llama_tokens & prompt_tgt, llama_token id_last, int64_t P, llama_tokens & result) {
        if (hyb_P >= 0 && P > hyb_P && P - hyb_P <= (int64_t) hyb_k + 1) {
            std::vector<int32_t> next(prompt_tgt.begin() + (hyb_P + 1), prompt_tgt.begin() + P);
            next.push_back(id_last);
            llama_dsv4_hybrid_end(hyb, (int32_t) (P - hyb_P), next.data(), (int32_t) next.size());
        } else if (hyb_P >= 0) {
            llama_dsv4_hybrid_end(hyb, 1, nullptr, 0);                // the step's outcome is unknown (the stream moved differently): count it as a plain step
        }
        hyb_P = -1;
        llama_dsv4_hybrid_sync(hyb, prompt_tgt.data(), P, id_last);
        const int32_t k_cap = std::min<int32_t>(params.draft.n_max, 16);
        std::vector<int32_t> ids, out((size_t) k_cap);
        std::vector<float>   conf;
        double run_ms = 0;
        int32_t n_d = 0;
        if (llama_dsv4_hybrid_begin(hyb, k_cap)) {
            if (dspark_block(P, id_last, ids, conf, run_ms)) {
                n_d = std::min<int32_t>((int32_t) ids.size(), std::min(block, k_cap));
            }
        }
        int32_t src = 0;
        const int32_t k = llama_dsv4_hybrid_finish(hyb, ids.data(), conf.data(), n_d, run_ms, out.data(), k_cap, &src);
        result.assign(out.begin(), out.begin() + k);
        if (hyb_debug) {
            LOG_INF("suffix-dbg P=%lld src=%d k=%d dspark_ran=%d run_ms=%.1f\n", (long long) P, (int) src, (int) k, (int) (n_d > 0), run_ms);
        }
        prev_start   = (llama_pos) P;
        prev_n_draft = k;
        hyb_P        = P;
        hyb_k        = k;
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {
        result.clear();
        prev_start   = -1;
        prev_n_draft = 0;

        const int64_t P = (int64_t) prompt_tgt.size();                // the target holds 0 .. P-1, id_last goes to P
        if (P == 0 || params.draft.n_max <= 0) {
            return;
        }
        if (hyb) {
            draft_hybrid(params, prompt_tgt, id_last, P, result);
            return;
        }
        if (gate) {
            // the realised outcome of the previous drafted step: it committed P - gate_P tokens (the anchor + the accepted drafts)
            if (gate_P >= 0 && P > gate_P && P - gate_P <= gate_k + 1) {
                llama_dsv4_gate_observe(gate, gate_k, (int32_t) (P - gate_P), gate_draft_ms);
            }
            gate_P = -1;
            if (llama_dsv4_gate_skip(gate)) {
                n_gate_skips++;
                return;                                                   // a plain step: no draft, the ring catches up at the next drafted step
            }
        }
        std::vector<int32_t> ids;
        std::vector<float>   conf;
        double run_ms = 0;
        const int64_t t1 = ggml_time_us();
        if (!dspark_block(P, id_last, ids, conf, run_ms)) {
            return;
        }
        int k = std::min<int>(block, params.draft.n_max);
        if (adapt) {
            const int kc = llama_dsv4_pick_len(conf.data(), k, verify_ms.data(), (int32_t) verify_ms.size());
            if (kc < k) {
                n_len_cuts++;
            }
            k = kc;
        }
        if (conf_min > 0.0f) {
            for (int i = 0; i < k; ++i) {
                if (1.0 / (1.0 + std::exp(-(double) conf[(size_t) i])) < (double) conf_min) {
                    k = i;
                    break;
                }
            }
        }
        result.assign(ids.begin(), ids.begin() + k);
        if (debug) {
            std::string l;
            for (int i = 0; i < (int) block; ++i) {
                l += std::to_string(ids[(size_t) i]) + ":" + std::to_string(1.0 / (1.0 + std::exp(-(double) conf[(size_t) i]))).substr(0, 4) + " ";
            }
            LOG_INF("dspark-dbg P=%lld anchor=%d known_lo=%lld drafts %s\n", (long long) P, (int) id_last, (long long) llama_dsv4_draft_known_lo(dft), l.c_str());
        }
        prev_start   = (llama_pos) P;
        prev_n_draft = (int32_t) result.size();
        if (gate) {
            gate_P        = P;
            gate_k        = (int32_t) result.size();
            gate_draft_ms = (ggml_time_us() - t1) / 1000.0;               // the draft run (the ring extension is small and not part of the steady state)
            n_steps_drafted++;
            n_drafted_total += result.size();
        }
    }

    void accept(uint16_t n_accepted) override {
        GGML_UNUSED(n_accepted);
    }
};

// ---------------------------------------------------------------------------
// TiDAR (arXiv:2511.08923) + S2D2 Single-Forward Checkpointed Block-Diffusion
//
// Runs one forward pass of Q <= q_budget tokens (default 64, <= GGML_TREE_MAX_NODES):
//   [ verify_tokens (V = 1 + D, causal) | K parallel bidirectional MASK blocks ]
// Each checkpoint block b anchored at a_b in [0..V-1] attends causally to committed
// prefix + verify[0..a_b] and bidirectionally within block b, at exact RoPE positions
// [pos0 + 1 + a_b .. pos0 + a_b + len_b]. After verification accepts A drafts + bonus
// token t_bonus, llama_commit_spec_tree() keeps only verify[0..A] in O(1) and drops
// rejected verify cells + all temporary MASK cells. Next drafts are extracted from the
// largest checkpoint block with a_b <= A (skipping (A - a_b) + 1 rows) using either:
//   - EAGLE-4 SLRH (--spec-lowrank-head) on final-norm hidden states t_layer_inp[n_layer]
//     (avoids computing full LM head on the M MASK rows), or
//   - exact full-vocab logits when no .slrh head is loaded.
// ---------------------------------------------------------------------------
struct common_speculative_state_tidar : public common_speculative_state {
    llama_context * ctx_tgt   = nullptr;
    int32_t         seq_id    = 0;
    int32_t         n_layer   = 0;
    int32_t         n_embd    = 0;
    int32_t         n_vocab   = 0;
    llama_token     mask_tok  = 201818;
    int32_t         q_budget  = 64;
    int32_t         d_max_def = 12;
    bool            exact_mode = false;
    bool            use_slrh   = false;

    llama_tidar_s2d2_state s2d2{};
    int32_t last_n_draft    = 0;
    int32_t last_n_accepted = -1;

    static bool parse_env_i32(const char * name, int32_t & out) {
        const char * e = std::getenv(name);
        if (!e || e[0] == '\0') {
            return false;
        }
        char * end = nullptr;
        errno = 0;
        const long v = std::strtol(e, &end, 10);
        if (end == e || errno == ERANGE || v < INT32_MIN || v > INT32_MAX) {
            return false;
        }
        out = (int32_t) v;
        return true;
    }

    common_speculative_state_tidar(
            enum common_speculative_type      type,
            llama_context                   * ctx_tgt,
            const common_params_speculative & params,
            int32_t                           seq_id = 0)
        : common_speculative_state(type), ctx_tgt(ctx_tgt), seq_id(seq_id) {
        const auto * model = llama_get_model(ctx_tgt);
        const auto * vocab = llama_model_get_vocab(model);
        n_layer = (int32_t) llama_model_n_layer(model);
        n_embd  = (int32_t) llama_model_n_embd(model);
        n_vocab = vocab ? (int32_t) llama_vocab_n_tokens(vocab) : 0;

        // Default mask token: env override, else Muse reserved 201818 (if in vocab), else EOS
        mask_tok = (llama_token) std::max<int32_t>(0, n_vocab - 1);
        if (n_vocab > 201818) {
            mask_tok = (llama_token) 201818;
        } else if (vocab) {
            const llama_token eos = llama_vocab_eos(vocab);
            if (eos >= 0) {
                mask_tok = eos;
            }
        }
        int32_t env_val = 0;
        if (parse_env_i32("LLAMA_TIDAR_MASK_TOKEN", env_val) && env_val >= 0 && env_val < n_vocab) {
            mask_tok = (llama_token) env_val;
        }
        if (parse_env_i32("LLAMA_TIDAR_Q_BUDGET", env_val)) {
            q_budget = std::clamp<int32_t>(env_val, 8, GGML_TREE_MAX_NODES);
        }
        if (const char * e = std::getenv("LLAMA_TIDAR_EXACT")) {
            exact_mode = (e[0] != '\0' && e[0] != '0');
        }
        d_max_def = exact_mode ? 6 : 12;
        if (params.n_max_set && params.draft.n_max > 0) {
            d_max_def = std::clamp<int32_t>(params.draft.n_max, 1, 31);
        }
        const char * env_lr = std::getenv("LLAMA_LOWRANK_HEAD_PATH");
        use_slrh = !params.lowrank_head_path.empty() || (env_lr != nullptr && env_lr[0] != '\0');
        if (use_slrh && n_layer > 0) {
            // Tap final-norm hidden states [Q, n_embd] so model.output only runs on V verify rows
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) n_layer, true);
        }

        llama_tidar_s2d2_config scfg = llama_tidar_s2d2_default_config(/*training_free_mode=*/false);
        const char * env_s2d2 = std::getenv("LLAMA_TIDAR_S2D2");
        scfg.enabled = (env_s2d2 != nullptr && env_s2d2[0] != '\0' && env_s2d2[0] != '0');
        scfg.d_min   = 2;
        scfg.d_max   = d_max_def;
        scfg.d_init  = d_max_def;
        llama_tidar_s2d2_init(&s2d2, &scfg);

        LOG_INF("%s: initialized single-forward TiDAR (mask_tok=%d, q_budget=%d, d_max=%d, exact=%d, slrh=%d, s2d2=%d)\n",
                __func__, (int) mask_tok, q_budget, d_max_def, (int) exact_mode, (int) use_slrh, (int) scfg.enabled);
    }

    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
        last_n_draft    = 0;
        last_n_accepted = -1;
        llama_tidar_s2d2_reset(&s2d2);
    }

    int32_t draft_max(const common_params_speculative & params, int32_t max_allowed) const {
        int32_t d = s2d2.cfg.enabled ? s2d2.current_d : d_max_def;
        if (params.n_max_set && params.draft.n_max > 0) {
            d = std::min<int32_t>(d, params.draft.n_max);
        }
        if (max_allowed > 0) {
            d = std::min<int32_t>(d, max_allowed);
        }
        return std::max<int32_t>(1, std::min<int32_t>(d, std::max<int32_t>(1, q_budget / 2)));
    }

    int32_t plan_blocks(
            const common_params_speculative             & params,
            int32_t                                       n_verify,
            int32_t                                       ctx_rem,
            std::vector<common_speculative_tidar_block> & out_blocks) const {
        out_blocks.clear();
        if (n_verify <= 0 || ctx_rem <= n_verify + 2) {
            return 0;
        }
        const int32_t q_lim = std::min<int32_t>(q_budget, std::min<int32_t>(GGML_TREE_MAX_NODES, ctx_rem));
        const int32_t m_rem = q_lim - n_verify;
        if (m_rem < 2) {
            return 0;
        }
        const int32_t d_want = draft_max(params, m_rem - 1);

        // Cold start (V == 1): single bidirectional block of length min(d_want + 1, m_rem) anchored at 0
        if (n_verify == 1) {
            const int32_t blen = std::min<int32_t>(d_want + 1, m_rem);
            out_blocks.push_back({ /*anchor=*/0, /*len=*/blen, {} });
            return blen;
        }

        // Exact multi-slot TiDAR (one block per possible A in 0..V-1) when requested and fits in budget
        if (exact_mode && n_verify * 2 <= m_rem) {
            const int32_t per_len = std::min<int32_t>(d_want + 1, m_rem / n_verify);
            int32_t off = n_verify;
            for (int32_t a = 0; a < n_verify && off + per_len <= q_lim; ++a) {
                out_blocks.push_back({ a, per_len, {} });
                off += per_len;
            }
            return off - n_verify;
        }

        // Checkpointed multi-block TiDAR:
        // Spread K checkpoints across [0 .. n_verify - 1], always including 0 and n_verify - 1.
        const int32_t min_blen = std::min<int32_t>(d_want + 1, std::max<int32_t>(4, m_rem));
        int32_t k_blocks = std::clamp<int32_t>(m_rem / std::max<int32_t>(6, min_blen - 1), 1, std::min<int32_t>(n_verify, 8));
        if (k_blocks == 1 && m_rem >= 12 && n_verify >= 2) {
            k_blocks = 2;
        }

        std::vector<int32_t> anchors;
        anchors.reserve((size_t) k_blocks);
        if (k_blocks == 1) {
            anchors.push_back(0);
        } else {
            for (int32_t b = 0; b < k_blocks; ++b) {
                const int32_t a = (int32_t) std::lround((double) b * (double) (n_verify - 1) / (double) (k_blocks - 1));
                if (anchors.empty() || a > anchors.back()) {
                    anchors.push_back(a);
                }
            }
            if (anchors.back() != n_verify - 1) {
                anchors.back() = n_verify - 1;
            }
        }

        const int32_t k_eff    = (int32_t) anchors.size();
        const int32_t base_len = m_rem / k_eff;
        const int32_t extra    = m_rem % k_eff;
        int32_t off = n_verify;
        for (int32_t b = 0; b < k_eff; ++b) {
            int32_t blen = base_len + ((b >= k_eff - extra) ? 1 : 0);
            const int32_t max_gap = (b + 1 < k_eff) ? (anchors[b + 1] - anchors[b] - 1) : 0;
            const int32_t cap_len = d_want + 1 + max_gap;
            blen = std::min<int32_t>(blen, std::min<int32_t>(cap_len, q_lim - off));
            if (blen < 2) {
                break;
            }
            out_blocks.push_back({ anchors[b], blen, {} });
            off += blen;
        }
        return off - n_verify;
    }

    llama_tokens extract_draft(
            const common_params_speculative                   & params,
            const llama_lowrank_head                          * slrh,
            int32_t                                             n_verify,
            int32_t                                             n_accepted,
            llama_token                                         t_bonus,
            const std::vector<common_speculative_tidar_block> & blocks) {
        GGML_UNUSED(t_bonus);
        llama_tokens res;
        if (blocks.empty() || n_verify <= 0) {
            return res;
        }

        // Select the largest checkpoint block with anchor <= n_accepted
        const common_speculative_tidar_block * chosen = &blocks[0];
        for (const auto & blk : blocks) {
            if (blk.anchor <= n_accepted) {
                chosen = &blk;
            } else {
                break;
            }
        }

        // Position alignment:
        //   block slot j is at pos = pos0 + 1 + chosen->anchor + j.
        //   t_bonus is at pos = pos0 + 1 + n_accepted.
        //   Next draft d'_0 belongs at pos = pos0 + 2 + n_accepted, so j0 = (n_accepted - chosen->anchor) + 1.
        const int32_t j0    = (n_accepted - chosen->anchor) + 1;
        if (j0 < 0) {
            return res;
        }
        const int32_t avail = std::min<int32_t>(chosen->len, (int32_t) chosen->rows.size()) - j0;
        const int32_t d_cap = draft_max(params, avail);
        const int32_t n_out = std::min<int32_t>(avail, d_cap);
        if (n_out <= 0) {
            return res;
        }

        res.reserve((size_t) n_out);
        float sum_conf = 0.0f;

        if (use_slrh && slrh != nullptr && n_layer > 0 && n_embd > 0) {
            const float * h_all = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) n_layer);
            if (h_all != nullptr) {
                std::vector<float>   h_gather((size_t) n_out * (size_t) n_embd);
                std::vector<int32_t> top_ids((size_t) n_out, 0);
                std::vector<float>   top_vals((size_t) n_out, 0.0f);
                bool rows_ok = true;
                for (int32_t i = 0; i < n_out; ++i) {
                    const int32_t r = chosen->rows[(size_t) (j0 + i)];
                    if (r < 0) {
                        rows_ok = false;
                        break;
                    }
                    std::memcpy(h_gather.data() + (size_t) i * (size_t) n_embd,
                                h_all + (size_t) r * (size_t) n_embd,
                                (size_t) n_embd * sizeof(float));
                }
                if (rows_ok && llama_lowrank_head_topk_f32(slrh, h_gather.data(), n_out, 1, top_ids.data(), top_vals.data(), nullptr, 0)) {
                    for (int32_t i = 0; i < n_out; ++i) {
                        res.push_back((llama_token) top_ids[(size_t) i]);
                    }
                    sum_conf = 0.75f * (float) n_out;
                }
            }
        }

        if (res.empty() && n_vocab > 0) {
            for (int32_t i = 0; i < n_out; ++i) {
                const int32_t r = chosen->rows[(size_t) (j0 + i)];
                const float * lg = (r >= 0) ? llama_get_logits_ith(ctx_tgt, r) : nullptr;
                if (!lg) {
                    break;
                }
                int32_t best_id = 0;
                float   best_v  = lg[0];
                for (int32_t v = 1; v < n_vocab; ++v) {
                    if (lg[v] > best_v) {
                        best_v  = lg[v];
                        best_id = v;
                    }
                }
                res.push_back((llama_token) best_id);
                sum_conf += 0.75f;
            }
        }

        if (s2d2.cfg.enabled && n_verify > 1) {
            const float acc_ratio = (float) n_accepted / (float) std::max<int32_t>(1, n_verify - 1);
            const float mean_conf = res.empty() ? 0.0f : (sum_conf / (float) res.size());
            llama_tidar_s2d2_update(&s2d2, acc_ratio, mean_conf);
        }

        last_n_accepted = n_accepted;
        last_n_draft    = (int32_t) res.size();
        return res;
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens              & prompt_tgt,
            llama_token                       id_last,
            llama_tokens                    & result) override {
        GGML_UNUSED(params);
        GGML_UNUSED(prompt_tgt);
        GGML_UNUSED(id_last);
        result.clear();
    }

    void accept(uint16_t n_accepted) override {
        last_n_accepted = (int32_t) n_accepted;
    }
};

struct common_speculative_state_pearl : public common_speculative_state {
    llama_context                            * ctx_tgt   = nullptr;
    std::unique_ptr<common_speculative_impl>   inner;
    llama_pearl_engine                       * engine    = nullptr;
    llama_sdhc_pipeline                      * sdhc_pipe = nullptr;
    llama_sdhc_config                          sdhc_cfg{};
    llama_sdhc_stats                           sdhc_stats{};
    llama_sdhc_kv_snapshot                     sdhc_kv_snap{};
    bool                                       sdhc_enabled          = false;
    common_params_speculative                  bg_params;
    int32_t                                    last_n_drafted        = 0;
    bool                                       async_overlap_enabled = false;
    bool                                       has_predicted_tail    = false;
    llama_token                                last_predicted_tail   = 0;

    // SD-HC + Mirror-SD async dual-branch prefetch worker (joined cleanly BEFORE inner destruction)
    std::mutex              sdhc_mu;
    std::condition_variable sdhc_cv_job;
    std::condition_variable sdhc_cv_done;
    std::thread             sdhc_worker;
    std::atomic<bool>       sdhc_cancel{ false };
    bool                    sdhc_shutdown        = false;
    bool                    sdhc_job_pending     = false;
    bool                    sdhc_job_running     = false;
    bool                    sdhc_has_inflight    = false;

    llama_tokens              sdhc_job_pri_prefix;
    int32_t                   sdhc_job_pri_n_draft = 0;
    bool                      sdhc_job_has_mirror  = false;
    llama_tokens              sdhc_job_mir_prefix;
    int32_t                   sdhc_job_mir_n_draft = 0;
    int32_t                   sdhc_job_mir_pos     = -1;
    llama_token               sdhc_job_mir_alt     = -1;
    int32_t                   sdhc_job_mir_n_past  = 0;

    llama_tokens              bg_primary_tokens;
    llama_tokens              bg_mirror_tokens;
    bool                      bg_has_mirror             = false;
    int32_t                   bg_mirror_pos             = -1;
    llama_token               bg_mirror_alt_token       = -1;
    int32_t                   bg_mirror_expected_n_past = 0;
    double                    bg_last_draft_ms          = 0.0;

    // Only independent-context drafters (separate ctx_dft or pure-CPU n-gram drafters)
    // may execute on the background worker thread concurrently with target verification.
    // Drafters that touch ctx_tgt (peagle, zaya_diff, eagle3, dflash, mtp, etc.) must
    // run synchronously on the caller thread.
    static bool is_async_safe_inner(const common_speculative_impl * st) {
        if (!st) {
            return false;
        }
        switch (st->type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
                return true;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
            case COMMON_SPECULATIVE_TYPE_SUFFIX:
                return true;
            default:
                return false;
        }
    }

    static bool env_flag_truthy(const char * name, bool fallback) {
        const char * v = std::getenv(name);
        if (!v || v[0] == '\0') {
            return fallback;
        }
        return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0;
    }

    static llama_sdhc_lane resolve_sdhc_lane(int32_t param_lane) {
        int32_t lane_i = param_lane;
        if (const char * env_l = std::getenv("LLAMA_SDHC_LANE")) {
            if (env_l[0] != '\0') {
                std::string s = env_l;
                std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char) std::tolower(c); });
                if (s == "xdna_npu" || s == "xdna-npu" || s == "xdna" || s == "npu" || s == "1") {
                    lane_i = (int32_t) LLAMA_SDHC_LANE_XDNA_NPU;
                } else if (s == "gpu_async" || s == "gpu-async" || s == "gpu" || s == "2") {
                    lane_i = (int32_t) LLAMA_SDHC_LANE_GPU_ASYNC;
                } else if (s == "cpu_avx512" || s == "cpu-avx512" || s == "cpu" || s == "avx512" || s == "0") {
                    lane_i = (int32_t) LLAMA_SDHC_LANE_CPU_AVX512;
                }
            }
        }
        return (llama_sdhc_lane) std::clamp<int32_t>(lane_i, 0, 2);
    }

    static int32_t pearl_bg_draft_cb(
            const llama_token * prefix_tokens,
            int32_t             n_prefix,
            int32_t             n_past,
            int32_t             n_draft,
            llama_token       * out_tokens,
            float             * out_probs,
            const void        * cancel_token,
            void              * user_data) {
        GGML_UNUSED(n_past);
        GGML_UNUSED(out_probs);
        auto * self = static_cast<common_speculative_state_pearl *>(user_data);
        if (!self || !self->inner || !self->async_overlap_enabled || !prefix_tokens || n_prefix <= 0 || n_draft <= 0) {
            return 0;
        }
        if (llama_pearl_is_cancelled(cancel_token)) {
            return 0;
        }
        llama_tokens prompt_pref;
        if (n_prefix > 1) {
            prompt_pref.assign(prefix_tokens, prefix_tokens + (n_prefix - 1));
        }
        const llama_token anchor = prefix_tokens[n_prefix - 1];
        llama_tokens drafted;
        common_speculative_draft_params_vec dp_vec(1);
        dp_vec[0].drafting = true;
        dp_vec[0].n_max    = n_draft;
        dp_vec[0].pos0     = (llama_pos) prompt_pref.size();
        dp_vec[0].id_last  = anchor;
        dp_vec[0].prompt   = &prompt_pref;
        dp_vec[0].result   = &drafted;
        self->inner->draft(dp_vec);
        if (llama_pearl_is_cancelled(cancel_token)) {
            return 0;
        }
        const int32_t k = std::min<int32_t>((int32_t) drafted.size(), n_draft);
        for (int32_t i = 0; i < k; ++i) {
            out_tokens[i] = drafted[(size_t) i];
        }
        return k;
    }

    static int32_t sdhc_bg_draft_cb(
            const llama_token * prefix_tokens,
            int32_t             n_prefix,
            int32_t             n_past,
            int32_t             n_draft,
            llama_sdhc_lane     lane,
            bool                is_mirror_branch,
            llama_token       * out_tokens,
            llama_token       * out_alt_tokens,
            float             * out_confidences,
            float             * out_probs,
            const void        * cancel_token,
            void              * user_data) {
        GGML_UNUSED(lane);
        GGML_UNUSED(is_mirror_branch);
        GGML_UNUSED(out_alt_tokens);
        GGML_UNUSED(out_confidences);
        return pearl_bg_draft_cb(prefix_tokens, n_prefix, n_past, n_draft, out_tokens, out_probs, cancel_token, user_data);
    }

    void run_inner_draft(const llama_tokens & prompt_pref, llama_token anchor, int32_t n_draft, llama_tokens & out) {
        out.clear();
        common_speculative_draft_params_vec dp_vec(1);
        dp_vec[0].drafting = true;
        dp_vec[0].n_max    = n_draft;
        dp_vec[0].pos0     = (llama_pos) prompt_pref.size();
        dp_vec[0].id_last  = anchor;
        dp_vec[0].prompt   = &prompt_pref;
        dp_vec[0].result   = &out;
        inner->draft(dp_vec);
    }

    void sdhc_worker_loop() {
        while (true) {
            llama_tokens pri_pref;
            int32_t      pri_n_draft = 0;
            bool         has_mir     = false;
            llama_tokens mir_pref;
            int32_t      mir_n_draft = 0;
            int32_t      mir_pos     = -1;
            llama_token  mir_alt     = -1;
            int32_t      mir_n_past  = 0;

            {
                std::unique_lock<std::mutex> lk(sdhc_mu);
                sdhc_cv_job.wait(lk, [&]() { return sdhc_shutdown || sdhc_job_pending; });
                if (sdhc_shutdown) {
                    return;
                }
                sdhc_job_pending = false;
                sdhc_job_running = true;
                pri_pref         = std::move(sdhc_job_pri_prefix);
                pri_n_draft      = sdhc_job_pri_n_draft;
                has_mir          = sdhc_job_has_mirror;
                mir_pref         = std::move(sdhc_job_mir_prefix);
                mir_n_draft      = sdhc_job_mir_n_draft;
                mir_pos          = sdhc_job_mir_pos;
                mir_alt          = sdhc_job_mir_alt;
                mir_n_past       = sdhc_job_mir_n_past;
            }

            const auto t0 = std::chrono::steady_clock::now();
            llama_tokens pri_out;
            llama_tokens mir_out;

            if (inner && pri_n_draft > 0 && !pri_pref.empty() && !sdhc_cancel.load(std::memory_order_acquire)) {
                llama_tokens prompt_pref;
                if (pri_pref.size() > 1) {
                    prompt_pref.assign(pri_pref.begin(), pri_pref.end() - 1);
                }
                run_inner_draft(prompt_pref, pri_pref.back(), pri_n_draft, pri_out);
                if (sdhc_cancel.load(std::memory_order_acquire)) {
                    pri_out.clear();
                } else if ((int32_t) pri_out.size() > pri_n_draft) {
                    pri_out.resize((size_t) pri_n_draft);
                }
            }

            if (inner && has_mir && mir_n_draft > 0 && !mir_pref.empty() && !sdhc_cancel.load(std::memory_order_acquire)) {
                llama_tokens prompt_pref;
                if (mir_pref.size() > 1) {
                    prompt_pref.assign(mir_pref.begin(), mir_pref.end() - 1);
                }
                run_inner_draft(prompt_pref, mir_pref.back(), mir_n_draft, mir_out);
                if (sdhc_cancel.load(std::memory_order_acquire)) {
                    mir_out.clear();
                } else if ((int32_t) mir_out.size() > mir_n_draft) {
                    mir_out.resize((size_t) mir_n_draft);
                }
            }

            const double elapsed = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();

            {
                std::lock_guard<std::mutex> lk(sdhc_mu);
                bg_primary_tokens         = std::move(pri_out);
                bg_mirror_tokens          = std::move(mir_out);
                bg_has_mirror             = has_mir && !bg_mirror_tokens.empty();
                bg_mirror_pos             = mir_pos;
                bg_mirror_alt_token       = mir_alt;
                bg_mirror_expected_n_past = mir_n_past;
                bg_last_draft_ms          = elapsed;
                sdhc_job_running          = false;
            }
            sdhc_cv_done.notify_all();
        }
    }

    void wait_sdhc_worker() {
        std::unique_lock<std::mutex> lk(sdhc_mu);
        sdhc_cv_done.wait(lk, [&]() { return !sdhc_job_running && !sdhc_job_pending; });
    }

    void cancel_and_drain_sdhc_worker() {
        sdhc_cancel.store(true, std::memory_order_release);
        std::unique_lock<std::mutex> lk(sdhc_mu);
        sdhc_job_pending  = false;
        sdhc_has_inflight = false;
        sdhc_cv_done.wait(lk, [&]() { return !sdhc_job_running; });
        bg_primary_tokens.clear();
        bg_mirror_tokens.clear();
        bg_has_mirror = false;
    }

    void stop_sdhc_worker() {
        sdhc_cancel.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(sdhc_mu);
            sdhc_shutdown     = true;
            sdhc_job_pending  = false;
            sdhc_has_inflight = false;
        }
        sdhc_cv_job.notify_all();
        if (sdhc_worker.joinable()) {
            sdhc_worker.join();
        }
    }

    void fill_sdhc_stats_locked(llama_sdhc_stats & out) const {
        out = sdhc_stats;
        const double denom = out.draft_hidden_ms + out.draft_wait_ms;
        out.hidden_latency_ratio = (denom > 1e-9) ? (out.draft_hidden_ms / denom) : 0.0;
        if (out.total_steps > 0) {
            out.mean_accept_len = (double) out.total_accepted / (double) out.total_steps;
        }
        if (out.total_wall_ms > 1e-9) {
            out.effective_tok_per_sec = (double) out.total_emitted / (out.total_wall_ms / 1000.0);
        }
    }

    common_speculative_state_pearl(
            enum common_speculative_type             type,
            llama_context                          * ctx_tgt,
            std::unique_ptr<common_speculative_impl> inner_drafter,
            const common_params_speculative        & params)
        : common_speculative_state(type)
        , ctx_tgt(ctx_tgt)
        , inner(std::move(inner_drafter))
        , bg_params(params) {
        const auto * model = llama_get_model(ctx_tgt);
        const auto * vocab = llama_model_get_vocab(model);
        const int32_t n_vocab = std::max<int32_t>(1, llama_vocab_n_tokens(vocab));
        async_overlap_enabled = is_async_safe_inner(inner.get());

        sdhc_enabled = (type == COMMON_SPECULATIVE_TYPE_SDHC) ||
                       params.sdhc.enabled ||
                       env_flag_truthy("LLAMA_SDHC_ENABLE", false);

        if (sdhc_enabled) {
            if (inner && !async_overlap_enabled) {
                LOG_WRN("%s: SD-HC inner drafter '%s' uses target context ctx_tgt; disabling async background worker overlap and running synchronously\n",
                        __func__, common_speculative_type_to_str(inner->type).c_str());
            }
            sdhc_cfg = llama_sdhc_config_default(n_vocab);
            sdhc_cfg.lane                 = resolve_sdhc_lane(params.sdhc.lane);
            sdhc_cfg.enable_mirror_branch = env_flag_truthy("LLAMA_SDHC_MIRROR", params.sdhc.enable_mirror);
            sdhc_cfg.enable_async_overlap = async_overlap_enabled;
            const int32_t cfg_k = params.sdhc.block_k > 0
                    ? params.sdhc.block_k
                    : (params.draft.n_max > 0 ? std::min<int32_t>(16, params.draft.n_max) : 8);
            sdhc_cfg.draft_block_size     = std::max<int32_t>(1, cfg_k);

            // Instantiate llama_sdhc_pipeline (disable internal unused thread; external dual-branch worker runs below).
            llama_sdhc_config pipe_cfg = sdhc_cfg;
            pipe_cfg.enable_async_overlap = false;
            sdhc_pipe = llama_sdhc_create(
                    &pipe_cfg,
                    async_overlap_enabled ? &common_speculative_state_pearl::sdhc_bg_draft_cb : nullptr,
                    nullptr,
                    nullptr,
                    this);
            if (async_overlap_enabled) {
                sdhc_worker = std::thread(&common_speculative_state_pearl::sdhc_worker_loop, this);
            }
            LOG_INF("%s: SD-HC + Mirror-SD active (lane=%s, mirror=%s, async=%s, block_k=%d)\n",
                    __func__,
                    llama_sdhc_lane_name(sdhc_cfg.lane),
                    sdhc_cfg.enable_mirror_branch ? "on" : "off",
                    async_overlap_enabled ? "on" : "off",
                    sdhc_cfg.draft_block_size);
        } else {
            if (inner && !async_overlap_enabled) {
                LOG_WRN("%s: PEARL inner drafter '%s' uses target context ctx_tgt; disabling async background worker overlap and running synchronously\n",
                        __func__, common_speculative_type_to_str(inner->type).c_str());
            }
            llama_pearl_config cfg = llama_pearl_config_default(n_vocab);
            cfg.gamma_max      = std::max<int32_t>(cfg.gamma_min, std::min<int32_t>(12, params.draft.n_max > 0 ? params.draft.n_max : 12));
            cfg.gamma_init     = std::clamp<int32_t>(4, cfg.gamma_min, cfg.gamma_max);
            cfg.enable_overlap = async_overlap_enabled;
            engine = llama_pearl_create(
                    &cfg,
                    async_overlap_enabled ? &common_speculative_state_pearl::pearl_bg_draft_cb : nullptr,
                    nullptr,
                    nullptr,
                    this);
        }
    }

    ~common_speculative_state_pearl() override {
        // Always stop & join background workers and destroy pipeline/engine BEFORE inner is destroyed.
        stop_sdhc_worker();
        if (sdhc_pipe) {
            llama_sdhc_stats st{};
            {
                std::lock_guard<std::mutex> lk(sdhc_mu);
                fill_sdhc_stats_locked(st);
            }
            const double mean_wait_ms = st.total_steps > 0 ? (st.draft_wait_ms / (double) st.total_steps) : 0.0;
            LOG_INF("%s: SD-HC stats: lane=%s, steps=%llu, primary_hits=%llu, mirror_hits=%llu, misses=%llu, draft_hidden_pct=%.1f%%, mean_wait_ms=%.2f, kv_rollbacks=%llu\n",
                    __func__,
                    llama_sdhc_lane_name(sdhc_cfg.lane),
                    (unsigned long long) st.total_steps,
                    (unsigned long long) st.primary_overlap_hits,
                    (unsigned long long) st.mirror_branch_hits,
                    (unsigned long long) st.overlap_misses,
                    100.0 * st.hidden_latency_ratio,
                    mean_wait_ms,
                    (unsigned long long) st.kv_rollbacks);
            llama_sdhc_destroy(sdhc_pipe);
            sdhc_pipe = nullptr;
        }
        if (engine) {
            llama_pearl_stats st{};
            llama_pearl_get_stats(engine, &st);
            LOG_INF("%s: PEARL stats: steps=%llu, hits=%llu, cancels=%llu, pre_rejects=%llu, mean_acc=%.2f, gamma=%d, overlapped=%.1f ms\n",
                    __func__,
                    (unsigned long long) st.total_steps,
                    (unsigned long long) st.overlap_hits,
                    (unsigned long long) st.overlap_cancels,
                    (unsigned long long) st.pre_verify_rejects,
                    st.mean_accept_len,
                    st.current_gamma,
                    st.overlapped_ms);
            // Always destroy engine BEFORE inner so the background worker thread joins cleanly.
            llama_pearl_destroy(engine);
            engine = nullptr;
        }
    }

    void begin(const llama_tokens & prompt) override {
        if (sdhc_enabled) {
            cancel_and_drain_sdhc_worker();
            if (sdhc_pipe) {
                llama_sdhc_reset(sdhc_pipe);
            }
            {
                std::lock_guard<std::mutex> lk(sdhc_mu);
                sdhc_stats   = llama_sdhc_stats{};
                sdhc_kv_snap = llama_sdhc_kv_snapshot{
                    (int32_t) prompt.size(),
                    (int32_t) prompt.size(),
                    (int32_t) prompt.size(),
                    0
                };
            }
        }
        if (engine) {
            llama_pearl_reset(engine);
        }
        if (inner) {
            inner->begin(0, prompt);
        }
        last_n_drafted      = 0;
        has_predicted_tail  = false;
        last_predicted_tail = 0;
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens              & prompt_tgt,
            llama_token                       id_last,
            llama_tokens                    & result) override {
        result.clear();
        if (!inner) {
            return;
        }

        if (sdhc_enabled && sdhc_pipe) {
            const int32_t n_past  = (int32_t) prompt_tgt.size();
            const int32_t block_k = std::clamp<int32_t>(
                    sdhc_cfg.draft_block_size, 1, std::max<int32_t>(1, params.draft.n_max));

            bool hit_primary = false;
            bool hit_mirror  = false;

            if (async_overlap_enabled && sdhc_has_inflight) {
                const auto t_wait0 = std::chrono::steady_clock::now();
                wait_sdhc_worker();
                const double wait_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_wait0).count();

                std::lock_guard<std::mutex> lk(sdhc_mu);
                sdhc_has_inflight = false;
                const double hidden_ms = std::max(0.0, bg_last_draft_ms - wait_ms);
                sdhc_stats.draft_wait_ms   += wait_ms;
                sdhc_stats.draft_hidden_ms += hidden_ms;
                sdhc_stats.total_draft_ms  += bg_last_draft_ms;

                const bool tail_matches = !prompt_tgt.empty() && has_predicted_tail && prompt_tgt.back() == last_predicted_tail;
                if (tail_matches && bg_primary_tokens.size() >= 2 && bg_primary_tokens[0] == id_last) {
                    const int32_t take = std::min<int32_t>((int32_t) bg_primary_tokens.size() - 1, block_k);
                    result.assign(bg_primary_tokens.begin() + 1, bg_primary_tokens.begin() + 1 + take);
                    sdhc_stats.primary_overlap_hits++;
                    sdhc_stats.overlap_hits++;
                    hit_primary = true;
                } else if (sdhc_cfg.enable_mirror_branch && bg_has_mirror &&
                           n_past == bg_mirror_expected_n_past && id_last == bg_mirror_alt_token &&
                           !bg_mirror_tokens.empty()) {
                    const int32_t take = std::min<int32_t>((int32_t) bg_mirror_tokens.size(), block_k);
                    result.assign(bg_mirror_tokens.begin(), bg_mirror_tokens.begin() + take);
                    sdhc_stats.mirror_branch_hits++;
                    sdhc_stats.overlap_hits++;
                    hit_mirror = true;
                } else {
                    sdhc_stats.overlap_misses++;
                }
                bg_primary_tokens.clear();
                bg_mirror_tokens.clear();
                bg_has_mirror = false;
            }

            if (!hit_primary && !hit_mirror) {
                if (async_overlap_enabled) {
                    cancel_and_drain_sdhc_worker();
                }
                const auto t_fg0 = std::chrono::steady_clock::now();
                run_inner_draft(prompt_tgt, id_last, block_k, result);
                if ((int32_t) result.size() > block_k) {
                    result.resize((size_t) block_k);
                }
                const double fg_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_fg0).count();
                std::lock_guard<std::mutex> lk(sdhc_mu);
                sdhc_stats.total_draft_ms += fg_ms;
                sdhc_stats.draft_wait_ms  += fg_ms;
            }

            has_predicted_tail = false;
            last_n_drafted     = (int32_t) result.size();

            {
                std::lock_guard<std::mutex> lk(sdhc_mu);
                sdhc_stats.total_steps++;
                sdhc_stats.total_drafted   += (uint64_t) result.size();
                sdhc_kv_snap.n_past         = n_past;
                sdhc_kv_snap.target_kv_pos  = n_past + 1 + (int32_t) result.size();
                sdhc_kv_snap.draft_kv_pos   = sdhc_kv_snap.target_kv_pos;
            }

            if (async_overlap_enabled && !result.empty()) {
                llama_tokens pri_prefix;
                pri_prefix.reserve(prompt_tgt.size() + 1 + result.size());
                pri_prefix.insert(pri_prefix.end(), prompt_tgt.begin(), prompt_tgt.end());
                pri_prefix.push_back(id_last);
                pri_prefix.insert(pri_prefix.end(), result.begin(), result.end());

                bool         submit_mirror = false;
                int32_t      mir_pos       = -1;
                llama_token  mir_alt       = -1;
                int32_t      mir_n_past    = 0;
                llama_tokens mir_prefix;

                if (sdhc_cfg.enable_mirror_branch) {
                    mir_pos = (int32_t) (result.size() / 2);
                    const llama_token cur_tok = result[(size_t) mir_pos];
                    if (id_last != cur_tok) {
                        mir_alt = id_last;
                    } else if (!prompt_tgt.empty() && prompt_tgt.back() != cur_tok) {
                        mir_alt = prompt_tgt.back();
                    }
                    if (mir_alt >= 0) {
                        submit_mirror = true;
                        mir_n_past    = n_past + 1 + mir_pos;
                        mir_prefix.reserve(prompt_tgt.size() + 2 + (size_t) mir_pos);
                        mir_prefix.insert(mir_prefix.end(), prompt_tgt.begin(), prompt_tgt.end());
                        mir_prefix.push_back(id_last);
                        for (int32_t i = 0; i < mir_pos; ++i) {
                            mir_prefix.push_back(result[(size_t) i]);
                        }
                        mir_prefix.push_back(mir_alt);
                    }
                }

                {
                    std::unique_lock<std::mutex> lk(sdhc_mu);
                    sdhc_cv_done.wait(lk, [&]() { return !sdhc_job_running && !sdhc_job_pending; });
                    if (!sdhc_shutdown) {
                        sdhc_cancel.store(false, std::memory_order_release);
                        sdhc_job_pri_prefix  = std::move(pri_prefix);
                        sdhc_job_pri_n_draft = 1 + block_k;
                        sdhc_job_has_mirror  = submit_mirror;
                        sdhc_job_mir_prefix  = std::move(mir_prefix);
                        sdhc_job_mir_n_draft = block_k;
                        sdhc_job_mir_pos     = mir_pos;
                        sdhc_job_mir_alt     = mir_alt;
                        sdhc_job_mir_n_past  = mir_n_past;
                        sdhc_job_pending     = true;
                        sdhc_has_inflight    = true;
                        last_predicted_tail  = result.back();
                        has_predicted_tail   = true;
                    }
                }
                sdhc_cv_job.notify_one();
            }
            return;
        }

        if (!engine) {
            return;
        }
        const int32_t n_past = (int32_t) prompt_tgt.size();
        const int32_t gamma  = std::clamp<int32_t>(
                llama_pearl_get_gamma(engine), 1, std::max<int32_t>(1, params.draft.n_max));

        // 1. Attempt zero-bubble overlap hit from the background post-verify worker (async-safe drafters only).
        //    take_prefetch validates bg_out_tokens[0] == id_last (target bonus token) and returns bg_out_tokens[1..].
        if (async_overlap_enabled) {
            const bool tail_matches = !prompt_tgt.empty() && has_predicted_tail && prompt_tgt.back() == last_predicted_tail;
            if (tail_matches) {
                result.resize((size_t) gamma);
                const int32_t hit = llama_pearl_take_prefetch(engine, id_last, n_past, result.data(), gamma);
                if (hit > 0) {
                    result.resize((size_t) hit);
                } else {
                    result.clear();
                }
            } else {
                llama_pearl_cancel_prefetch(engine);
            }
        }

        if (result.empty()) {
            if (async_overlap_enabled) {
                llama_pearl_cancel_prefetch(engine);
            }
            run_inner_draft(prompt_tgt, id_last, gamma, result);
            if ((int32_t) result.size() > gamma) {
                result.resize((size_t) gamma);
            }
        }

        has_predicted_tail = false;
        last_n_drafted     = (int32_t) result.size();

        // 2. Launch async post-verify speculative continuation while target verifies this draft:
        //    prefetch 1 + gamma tokens starting after `result` so slot 0 predicts the target bonus token
        //    (validated against next step's `id_last`) and slots 1..gamma provide the next draft.
        if (async_overlap_enabled && !result.empty()) {
            bg_params = params;
            llama_tokens predicted;
            predicted.reserve(prompt_tgt.size() + 1 + result.size());
            predicted.insert(predicted.end(), prompt_tgt.begin(), prompt_tgt.end());
            predicted.push_back(id_last);
            predicted.insert(predicted.end(), result.begin(), result.end());
            const int32_t prefetch_gamma = std::clamp<int32_t>(
                    llama_pearl_get_gamma(engine), 1, std::max<int32_t>(1, params.draft.n_max));
            if (llama_pearl_prefetch_async(
                        engine,
                        predicted.data(),
                        (int32_t) predicted.size(),
                        n_past + 1 + (int32_t) result.size(),
                        1 + prefetch_gamma)) {
                last_predicted_tail = result.back();
                has_predicted_tail  = true;
            }
        }
    }

    void accept(uint16_t n_accepted) override {
        if (sdhc_enabled && sdhc_pipe) {
            {
                std::lock_guard<std::mutex> lk(sdhc_mu);
                const int32_t new_n_past = sdhc_kv_snap.n_past + 1 + (int32_t) n_accepted;
                llama_sdhc_kv_rollback rb{};
                if (llama_sdhc_kv_compute_rollback(&sdhc_kv_snap, new_n_past, &rb)) {
                    if (rb.rolled_back) {
                        sdhc_stats.kv_rollbacks++;
                        sdhc_stats.kv_cells_dropped += (uint64_t) rb.cells_to_drop;
                    }
                    sdhc_kv_snap.n_past        = rb.new_n_past;
                    sdhc_kv_snap.target_kv_pos = rb.new_n_past;
                    sdhc_kv_snap.draft_kv_pos  = rb.new_n_past;
                    sdhc_kv_snap.seq_gen       = rb.seq_gen;
                }
                sdhc_stats.total_accepted += (uint64_t) n_accepted;
                sdhc_stats.total_emitted  += (uint64_t) (1 + n_accepted);
                if (sdhc_stats.total_steps > 0) {
                    sdhc_stats.mean_accept_len = (double) sdhc_stats.total_accepted / (double) sdhc_stats.total_steps;
                }
            }
            if (async_overlap_enabled) {
                bool keep_mirror = false;
                {
                    std::lock_guard<std::mutex> lk(sdhc_mu);
                    keep_mirror = sdhc_cfg.enable_mirror_branch && sdhc_has_inflight &&
                                  (sdhc_job_has_mirror || bg_has_mirror) &&
                                  ((int32_t) n_accepted == (sdhc_job_running || sdhc_job_pending ? sdhc_job_mir_pos : bg_mirror_pos));
                }
                if (last_n_drafted > 0 && (int32_t) n_accepted < last_n_drafted && !keep_mirror) {
                    cancel_and_drain_sdhc_worker();
                    has_predicted_tail = false;
                } else {
                    // Always drain background worker to idle before calling inner->accept() so
                    // inner->draft() and inner->accept() can never race.
                    wait_sdhc_worker();
                }
            }
            if (inner && n_accepted > 0) {
                inner->accept(0, n_accepted, false);
            }
            return;
        }
        if (engine) {
            if (async_overlap_enabled) {
                if (last_n_drafted > 0 && (int32_t) n_accepted < last_n_drafted) {
                    // Any rejection invalidates the speculative continuation: cancel & drain worker immediately.
                    llama_pearl_cancel_prefetch(engine);
                    has_predicted_tail = false;
                } else {
                    // Always drain background worker to idle before calling inner->accept() so
                    // inner->draft() and inner->accept() can never race.
                    llama_pearl_wait_prefetch(engine);
                }
            }
            llama_pearl_observe_accept(engine, last_n_drafted, (int32_t) n_accepted);
        }
        if (inner && n_accepted > 0) {
            inner->accept(0, n_accepted, false);
        }
    }
};

// ---------------------------------------------------------------------------
// P-EAGLE Single-Pass Parallel Block Drafting State
// ---------------------------------------------------------------------------
struct common_speculative_state_peagle : public common_speculative_state {
    llama_context        * ctx_tgt               = nullptr;
    llama_eagle3         * eagle3_head           = nullptr;
    llama_dflash         * dflash_head           = nullptr;
    llama_peagle_drafter * drafter               = nullptr;
    int32_t                     n_vocab               = 0;
    int32_t                     n_embd                = 0;
    int32_t                     block_size            = 8;
    bool                        dflash_features_stale = true;
    std::vector<float>          features_buf;

    void materialize_dflash_features() {
        if (!dflash_head || dflash_features_stale) {
            return;
        }
        dflash_features_stale = true;

        const int n_feat        = llama_dflash_get_n_feature_layers(dflash_head);
        const int32_t * indices = llama_dflash_get_layer_indices(dflash_head);
        const int df_n_embd     = llama_dflash_get_n_embd(dflash_head);
        if (!indices || n_feat <= 0 || df_n_embd <= 0) {
            return;
        }

        const int n_captured = llama_get_layer_output_n_tokens(ctx_tgt, indices[0]);
        if (n_captured <= 0) {
            return;
        }

        const int feat_dim = n_feat * df_n_embd;
        std::vector<float> features((size_t) feat_dim * (size_t) n_captured, 0.0f);
        for (int t = 0; t < n_captured; ++t) {
            for (int j = 0; j < n_feat; ++j) {
                float * lh = llama_get_layer_output(ctx_tgt, indices[j]);
                if (lh) {
                    std::memcpy(
                            features.data() + (size_t) t * (size_t) feat_dim + (size_t) j * (size_t) df_n_embd,
                            lh + (size_t) t * (size_t) df_n_embd,
                            (size_t) df_n_embd * sizeof(float));
                }
            }
        }

        const int kv_len = llama_dflash_get_kv_len(dflash_head);
        std::vector<int32_t> positions((size_t) n_captured);
        for (int i = 0; i < n_captured; ++i) {
            positions[(size_t) i] = kv_len + i;
        }

        llama_dflash_materialize(dflash_head, features.data(), positions.data(), n_captured);
    }

    static bool peagle_forward_cb(
            const llama_token * block_tokens,
            const float            * block_queries,
            const float            * attn_mask,
            int32_t                  n_past,
            int32_t                  block_len,
            float                  * out_logits,
            void                   * user_data) {
        GGML_UNUSED(block_queries);
        GGML_UNUSED(attn_mask);
        auto * self = static_cast<common_speculative_state_peagle *>(user_data);
        if (!self || !block_tokens || block_len <= 0 || !out_logits) {
            return false;
        }
        if (self->eagle3_head) {
            float * h_last = llama_get_embeddings_last(self->ctx_tgt);
            if (!h_last) {
                return false;
            }
            const int32_t d_vocab = llama_eagle3_get_draft_vocab_size(self->eagle3_head);
            const int32_t * d2t   = llama_eagle3_get_d2t(self->eagle3_head);
            if (d_vocab > 0 && d_vocab != self->n_vocab && !d2t) {
                // Compressed draft vocab without a d2t mapping cannot be safely expanded to target vocab.
                return false;
            }
            const int n_feat = llama_eagle3_get_n_feature_layers(self->eagle3_head);
            if (n_feat <= 0) {
                return false;
            }
            const int32_t * indices = llama_eagle3_get_layer_indices(self->eagle3_head);
            self->features_buf.resize((size_t) n_feat * (size_t) self->n_embd);
            for (int j = 0; j < n_feat; ++j) {
                float * lh = indices ? llama_get_layer_output(self->ctx_tgt, indices[j]) : nullptr;
                std::memcpy(
                        self->features_buf.data() + (size_t) j * (size_t) self->n_embd,
                        lh ? lh : h_last,
                        (size_t) self->n_embd * sizeof(float));
            }
            llama_eagle3_reset(self->eagle3_head);
            float * all_logits = llama_eagle3_eval_multistep(
                    self->eagle3_head,
                    self->features_buf.data(),
                    block_tokens[0],
                    block_len > 1 ? block_tokens[1] : 0,
                    block_len);
            if (!all_logits) {
                return false;
            }
            int32_t step_vocab = self->n_vocab;
            if (block_len >= 2) {
                const float * r0 = llama_eagle3_get_multistep_logits(self->eagle3_head, 0);
                const float * r1 = llama_eagle3_get_multistep_logits(self->eagle3_head, 1);
                if (!r0 || !r1 || r1 <= r0) {
                    return false;
                }
                step_vocab = (int32_t) (r1 - r0);
            }
            if (step_vocab == self->n_vocab) {
                for (int32_t s = 0; s < block_len; ++s) {
                    const float * step_logits = llama_eagle3_get_multistep_logits(self->eagle3_head, s);
                    if (!step_logits) {
                        return false;
                    }
                    std::memcpy(
                            out_logits + (size_t) s * (size_t) self->n_vocab,
                            step_logits,
                            (size_t) self->n_vocab * sizeof(float));
                }
                return true;
            }
            if (d_vocab > 0 && step_vocab == d_vocab && d2t != nullptr) {
                for (int32_t s = 0; s < block_len; ++s) {
                    const float * step_logits = llama_eagle3_get_multistep_logits(self->eagle3_head, s);
                    if (!step_logits) {
                        return false;
                    }
                    float * dst = out_logits + (size_t) s * (size_t) self->n_vocab;
                    std::fill(dst, dst + self->n_vocab, -INFINITY);
                    for (int32_t i = 0; i < d_vocab; ++i) {
                        const int32_t tgt_idx = i + d2t[i];
                        if (tgt_idx >= 0 && tgt_idx < self->n_vocab) {
                            const float b = step_logits[i];
                            if (dst[tgt_idx] == -INFINITY) {
                                dst[tgt_idx] = b;
                            } else {
                                const float a = dst[tgt_idx];
                                dst[tgt_idx] = (a > b) ? a + std::log1p(std::exp(b - a))
                                                       : b + std::log1p(std::exp(a - b));
                            }
                        }
                    }
                }
                return true;
            }
            return false;
        }
        if (self->dflash_head) {
            const int kv_len = llama_dflash_get_kv_len(self->dflash_head);
            if (kv_len <= 0) {
                return false;
            }
            const int df_blk = llama_dflash_get_block_size(self->dflash_head);
            if (df_blk < 2) {
                return false;
            }
            const int32_t mask_id = llama_dflash_get_mask_token_id(self->dflash_head);
            std::vector<llama_token> df_toks((size_t) df_blk, mask_id > 0 ? mask_id : block_tokens[0]);
            df_toks[0] = block_tokens[0];
            float * df_logits = llama_dflash_decode(self->dflash_head, df_toks.data(), kv_len);
            if (!df_logits) {
                return false;
            }
            const int n_copy = std::min<int>(block_len, df_blk - 1);
            // DFlash positions 1..n_copy predict the continuation tokens after anchor.
            std::memcpy(
                    out_logits,
                    df_logits + (size_t) self->n_vocab,
                    (size_t) n_copy * (size_t) self->n_vocab * sizeof(float));
            for (int j = n_copy; j < block_len; ++j) {
                std::memcpy(
                        out_logits + (size_t) j * (size_t) self->n_vocab,
                        df_logits + (size_t) n_copy * (size_t) self->n_vocab,
                        (size_t) self->n_vocab * sizeof(float));
            }
            GGML_UNUSED(n_past);
            return true;
        }
        return false;
    }

    common_speculative_state_peagle(
            enum common_speculative_type      type,
            llama_context              * ctx_tgt,
            const common_params_speculative & params)
        : common_speculative_state(type), ctx_tgt(ctx_tgt) {
        const auto * model = llama_get_model(ctx_tgt);
        const auto * vocab = llama_model_get_vocab(model);
        n_vocab    = std::max<int32_t>(1, llama_vocab_n_tokens(vocab));
        n_embd     = std::max<int32_t>(0, llama_model_n_embd(model));
        block_size = std::clamp<int32_t>(params.draft.n_max > 0 ? params.draft.n_max : 8, 1, 16);

        if (!params.eagle3_model_paths.empty()) {
            eagle3_head = llama_eagle3_init(params.eagle3_model_paths[0].c_str(), ctx_tgt);
            if (eagle3_head) {
                const int32_t * idx = llama_eagle3_get_layer_indices(eagle3_head);
                const int n_layers  = llama_eagle3_get_n_feature_layers(eagle3_head);
                llama_set_layer_output_indices(ctx_tgt, idx, n_layers);
            } else {
                LOG_WRN("%s: failed to initialize P-EAGLE EAGLE3 head from '%s'\n",
                        __func__, params.eagle3_model_paths[0].c_str());
            }
        } else if (!params.dflash_model_path.empty()) {
            dflash_head = llama_dflash_init(params.dflash_model_path.c_str(), ctx_tgt);
            if (dflash_head) {
                const int32_t * idx = llama_dflash_get_layer_indices(dflash_head);
                const int n_layers  = llama_dflash_get_n_feature_layers(dflash_head);
                llama_set_layer_output_indices(ctx_tgt, idx, n_layers);
                llama_set_layer_output_all_tokens(ctx_tgt, true);
                block_size = std::max<int32_t>(1, llama_dflash_get_block_size(dflash_head) - 1);
                dflash_features_stale = true;
            } else {
                LOG_WRN("%s: failed to initialize P-EAGLE DFlash head from '%s'\n",
                        __func__, params.dflash_model_path.c_str());
            }
        }

        llama_peagle_config cfg = llama_peagle_config_default(n_vocab, n_embd, block_size);
        cfg.p_min = params.draft.p_min > 0.0f ? params.draft.p_min : 0.0f;
        drafter   = llama_peagle_create(&cfg, &common_speculative_state_peagle::peagle_forward_cb, this);
    }

    ~common_speculative_state_peagle() override {
        if (drafter) {
            llama_peagle_stats st{};
            llama_peagle_get_stats(drafter, &st);
            LOG_INF("%s: P-EAGLE stats: blocks=%llu, forward_calls=%llu, mean_block=%.2f, total_ms=%.1f\n",
                    __func__,
                    (unsigned long long) st.total_blocks,
                    (unsigned long long) st.total_forward_calls,
                    st.mean_block_len,
                    st.total_draft_ms);
            llama_peagle_destroy(drafter);
            drafter = nullptr;
        }
        if (eagle3_head) {
            llama_eagle3_free(eagle3_head);
        }
        if (dflash_head) {
            llama_dflash_free(dflash_head);
        }
    }

    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
        if (drafter) {
            llama_peagle_reset(drafter);
        }
        if (eagle3_head) {
            llama_eagle3_reset(eagle3_head);
        }
        if (dflash_head) {
            llama_dflash_reset(dflash_head);
            dflash_features_stale = true;
        }
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens         & prompt_tgt,
            llama_token                  id_last,
            llama_tokens               & result) override {
        result.clear();
        if (!drafter || (!eagle3_head && !dflash_head)) {
            return;
        }
        if (dflash_head && llama_dflash_get_kv_len(dflash_head) <= 0) {
            dflash_features_stale = false;
            materialize_dflash_features();
        }
        const int32_t n_req = std::min<int32_t>(block_size, std::max<int32_t>(1, params.draft.n_max));
        result.resize((size_t) n_req);
        const float * h_last = llama_get_embeddings_last(ctx_tgt);
        if (!h_last) {
            result.clear();
            return;
        }
        const int32_t k = llama_peagle_draft_block(
                drafter,
                id_last,
                h_last,
                nullptr,
                (int32_t) prompt_tgt.size(),
                n_req,
                result.data(),
                nullptr,
                nullptr);
        result.resize((size_t) std::max<int32_t>(0, k));
    }

    void accept(uint16_t n_accepted) override {
        if (dflash_head) {
            dflash_features_stale = false;
            materialize_dflash_features();
        }
        GGML_UNUSED(n_accepted);
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;

    std::vector<double> synth_probs;

    // Optional EAGLE-4 SLRH low-rank draft LM head (RAII)
    std::unique_ptr<llama_lowrank_head, void (*)(llama_lowrank_head *)> lowrank_head{
        nullptr, &llama_lowrank_head_free
    };

    // Tier-0 multi-source Zero-VRAM CPU SuffixDecoding (runs ahead of neural drafters)
    bool tier0_enabled = true;
    bool has_neural    = false;
    bool has_dflash2   = false;
    bool has_dspark    = false;
    std::vector<std::unique_ptr<llama_suffix_tree, void (*)(llama_suffix_tree *)>> tier0_trees;
    std::vector<llama_suffix_match> tier0_last_match;
    std::vector<bool>                    tier0_last_used;
    std::vector<bool>                    tier0_last_pred;
    std::vector<int32_t>                 last_draft_len;

    // SP-MoE + Cascade lossless dynamic K controller & next-layer expert prefetch hints
    std::unique_ptr<llama_spmoe_controller, void (*)(llama_spmoe_controller *)> spmoe_ctrl{
        nullptr, &llama_spmoe_controller_destroy
    };
    std::unique_ptr<llama_ecospec_predictor, void (*)(llama_ecospec_predictor *)> spmoe_pred{
        nullptr, &llama_ecospec_predictor_destroy
    };
    std::vector<llama_spmoe_decision>       spmoe_last_dec;
    std::vector<llama_spmoe_prefetch_hints> spmoe_last_hints;

    // Saguaro Async Speculative Speculative Decoding (LLAMA_SAGUARO=1)
    // Strictly isolated scratch suffix trees per sequence: never touches live ctx_dft KV,
    // DSpark hidden states, or main-thread tier0_trees during async pre-speculation.
    bool saguaro_enabled = false;
    std::unique_ptr<llama_saguaro_engine, void (*)(llama_saguaro_engine *)> saguaro{
        nullptr, &llama_saguaro_destroy
    };
    std::vector<std::unique_ptr<llama_suffix_tree, void (*)(llama_suffix_tree *)>> saguaro_scratch_trees;
    std::vector<bool>     saguaro_last_used;
    std::vector<int32_t>  saguaro_last_verified_len;
    std::vector<uint64_t> saguaro_last_pre_hash;
    std::vector<int64_t>  saguaro_last_step_us;
    std::atomic<int32_t>  saguaro_active_seq{0};
    std::mutex            saguaro_cb_mu;

    // JetSpec++ Causal Parallel Tree Drafter + inter-block foresight state
    llama_jetspec_model * jetspec_model = nullptr;
    bool                       jetspec_owns  = false;
    llama_context            * ctx_tgt_ref   = nullptr;
    std::vector<std::vector<float>> jetspec_foresight;
    std::vector<bool>               jetspec_has_foresight;
    std::vector<bool>               jetspec_last_used;

    ~common_speculative() {
        // Destroy Saguaro worker thread first so callbacks never touch destroyed scratch trees.
        saguaro.reset();
        if (jetspec_owns && jetspec_model) {
            llama_jetspec_destroy(jetspec_model);
            jetspec_model = nullptr;
        }
    }
};

// Thread-safe isolated CPU suffix-backed async draft callback used by Saguaro pre-speculation worker.
// Reads ONLY from isolated saguaro_scratch_trees (never mutates live ctx_dft KV/hidden states or
// contends with main-thread tier0_trees), and enforces strict quality gating when neural drafters
// are active so low-confidence 1-token suffix guesses never override DSpark/DFlash2.
static int32_t common_speculative_saguaro_async_draft_cb(
        const llama_token * prefix,
        int32_t                  n_prefix,
        int32_t                  max_depth,
        llama_token       * out_tokens,
        float                  * out_probs,
        const void             * cancel_token,
        void                   * user_data) {
    auto * spec = static_cast<common_speculative *>(user_data);
    if (!spec || !prefix || n_prefix <= 0 || max_depth <= 0 || !out_tokens) {
        return 0;
    }
    if (llama_saguaro_is_cancelled(cancel_token)) {
        return -1;
    }
    std::lock_guard<std::mutex> lk(spec->saguaro_cb_mu);
    const int32_t sid = spec->saguaro_active_seq.load(std::memory_order_relaxed);
    llama_suffix_tree * stree = nullptr;
    if (sid >= 0 && (size_t) sid < spec->saguaro_scratch_trees.size() && spec->saguaro_scratch_trees[(size_t) sid]) {
        stree = spec->saguaro_scratch_trees[(size_t) sid].get();
    } else if (!spec->saguaro_scratch_trees.empty() && spec->saguaro_scratch_trees[0]) {
        stree = spec->saguaro_scratch_trees[0].get();
    }
    if (!stree) {
        return 0;
    }
    llama_suffix_match sm{};
    const int32_t k_cap = std::min<int32_t>(max_depth, LLAMA_SUFFIX_MAX_DRAFT_TOKENS);
    if (!llama_suffix_tree_lookup(
            stree, prefix, static_cast<size_t>(n_prefix), k_cap, &sm) ||
        sm.n_draft <= 0) {
        return 0;
    }

    // Quality gate: when a neural drafter (DSpark / DFlash2 / draft model) is present,
    // only populate Saguaro cache with high-confidence suffix matches so acceptance rate
    // never collapses below neural baseline.
    // For DFlash2, require very high confidence (>= 0.90) & long match (>= 6) so stale
    // unconditioned guesses NEVER replace fresh target-hidden-conditioned DFlash2 drafts!
    if (spec->has_dflash2) {
        const bool from_pred    = (sm.source == LLAMA_SUFFIX_SRC_PREDICTION);
        const float conf_thresh = from_pred ? 0.85f : 0.90f;
        const int32_t min_ml    = from_pred ? 4 : 6;
        const int32_t min_emit  = from_pred ? 4 : 6;
        if (sm.confidence < conf_thresh || sm.match_len < min_ml || sm.n_draft < min_emit) {
            return 0;
        }
    } else if (spec->has_neural) {
        const bool from_pred    = (sm.source == LLAMA_SUFFIX_SRC_PREDICTION);
        const float conf_thresh = from_pred ? 0.55f : (spec->has_dspark ? 0.70f : 0.80f);
        const int32_t min_ml    = from_pred ? 1 : (spec->has_dspark ? 2 : 4);
        const int32_t min_emit  = from_pred ? 1 : (spec->has_dspark ? 2 : 3);
        if (sm.confidence < conf_thresh || sm.match_len < min_ml || sm.n_draft < min_emit) {
            return 0;
        }
    }

    const int32_t n_emit = std::min<int32_t>(sm.n_draft, max_depth);
    for (int32_t i = 0; i < n_emit; ++i) {
        out_tokens[i] = sm.draft_tokens[i];
        if (out_probs) {
            out_probs[i] = sm.token_probs[i];
        }
    }
    return n_emit;
}

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static std::unique_ptr<common_speculative_impl_ngram_cache> create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq) {
    uint16_t n_draft = 8; // TODO get from config?

    return std::make_unique<common_speculative_impl_ngram_cache>(config.params, n_seq, n_draft);
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:           return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:   return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:   return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:      return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:   return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:   return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:  return "draft-dflash2";
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: return "draft-lilicorr";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:   return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:    return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:  return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:      return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:    return "ngram-cache";
        case COMMON_SPECULATIVE_TYPE_MTP:            return "mtp";
        case COMMON_SPECULATIVE_TYPE_MEDUSA:         return "medusa";
        case COMMON_SPECULATIVE_TYPE_DFLASH:         return "dflash";
        case COMMON_SPECULATIVE_TYPE_DEAGLE:         return "deagle";
        case COMMON_SPECULATIVE_TYPE_DSPARK:         return "dspark";
        case COMMON_SPECULATIVE_TYPE_ZAYA_DIFF:      return "zaya_diff";
        case COMMON_SPECULATIVE_TYPE_PEARL:          return "pearl";
        case COMMON_SPECULATIVE_TYPE_SDHC:           return "sdhc";
        case COMMON_SPECULATIVE_TYPE_PEAGLE:         return "peagle";
        case COMMON_SPECULATIVE_TYPE_TIDAR:          return "tidar";
        case COMMON_SPECULATIVE_TYPE_SUFFIX:         return "suffix";
        case COMMON_SPECULATIVE_TYPE_AUTO:           return "auto";
        default:                                     return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string & path) {
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return {};
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return {};
    }

    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch != "dflash") {
        const uint32_t block_count = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), (arch + ".block_count").c_str()));

        if (gguf_find_tensor(gguf_ctx.get(), ("blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight").c_str()) >= 0) {
            return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        }

        return {};
    }

    // draft-dflash runs every DFlash family draft, the head of the loaded draft picks the driver
    const auto type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;

    SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n", common_speculative_type_to_str(type).c_str());

    return { type };
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: {
                int32_t eff_n_max = std::max(0, spec->draft.n_max);
                if (!spec->n_max_set) {
                    const int32_t n_blocks = std::clamp<int32_t>(spec->draft.dflash2_blocks, 1, 4);
                    eff_n_max = std::max(eff_n_max, 15 * n_blocks);
                }
                n_max = std::max(n_max, eff_n_max);
                if (spec->draft.tree_nodes > 1) {
                    n_max = std::max(n_max, spec->draft.tree_nodes - 1);
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_MTP:
            case COMMON_SPECULATIVE_TYPE_MEDUSA:
            case COMMON_SPECULATIVE_TYPE_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DEAGLE:
            case COMMON_SPECULATIVE_TYPE_DSPARK:
            case COMMON_SPECULATIVE_TYPE_ZAYA_DIFF:
            case COMMON_SPECULATIVE_TYPE_PEARL:
            case COMMON_SPECULATIVE_TYPE_SDHC:
            case COMMON_SPECULATIVE_TYPE_PEAGLE:
            case COMMON_SPECULATIVE_TYPE_AUTO:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                if (spec->draft.tree_nodes > 1) {
                    n_max = std::max(n_max, spec->draft.tree_nodes - 1);
                }
                break;
            case COMMON_SPECULATIVE_TYPE_TIDAR:
                // Reserve enough output slots for single-forward [V verify | M MASK] when SLRH is not active
                n_max = std::max(n_max, std::max(64, spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case COMMON_SPECULATIVE_TYPE_SUFFIX:
                n_max = std::max(n_max, std::max(0, spec->suffix.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    if (n_max == 0) {
        if (const char * env_js = std::getenv("LLAMA_JETSPEC_MODEL_PATH")) {
            if (env_js[0] != '\0') {
                n_max = std::max<int32_t>(spec->draft.n_max, 8);
            }
        }
    }

    return n_max;
}

int32_t common_speculative_n_max(const common_speculative * spec) {
    int32_t n_max = 0;

    if (spec == nullptr) {
        return n_max;
    }

    for (const auto & impl : spec->impls) {
        n_max = std::max(n_max, std::max(0, impl->n_max));
    }

    if (spec->jetspec_model != nullptr) {
        llama_jetspec_config jcfg{};
        if (llama_jetspec_get_config(spec->jetspec_model, &jcfg)) {
            n_max = std::max<int32_t>(n_max, std::max<int32_t>(jcfg.block_size, jcfg.max_tree_nodes - 1));
        }
    }

    return n_max;
}

std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max) {
    const bool has_length = spec->synth_len != -1.0;
    const bool has_rates  = !spec->synth_rates.empty();

    if (!has_length && !has_rates) {
        return {};
    }
    if (has_length && has_rates) {
        throw std::invalid_argument("synthetic acceptance length and rates are mutually exclusive");
    }

    if (n_max <= 0) {
        throw std::invalid_argument("synthetic acceptance requires at least one speculative token");
    }

    if (has_rates) {
        const auto & rates = spec->synth_rates;
        if (rates.size() != (size_t) n_max) {
            throw std::invalid_argument(string_format(
                    "synthetic acceptance rates must contain %d values, got %zu", n_max, rates.size()));
        }

        for (size_t i = 0; i < rates.size(); ++i) {
            if (!std::isfinite(rates[i]) || rates[i] < 0.0 || rates[i] > 1.0) {
                throw std::invalid_argument("synthetic acceptance rates must be finite and within [0, 1]");
            }
            if (i > 0 && rates[i] > rates[i - 1]) {
                throw std::invalid_argument("synthetic acceptance rates must be monotonically non-increasing");
            }
        }

        return rates;
    }

    const double length = spec->synth_len;
    const double length_max = (double) n_max + 1.0;
    if (!std::isfinite(length) || length < 1.0 || length > length_max) {
        throw std::invalid_argument(string_format(
                "synthetic acceptance length must be finite and within [1, %.0f]", length_max));
    }

    double p = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        double p_min = 0.0;
        double p_max = 1.0;
        for (int i = 0; i < 32; ++i) {
            const double p_mid = 0.5 * (p_min + p_max);
            double sum = 0.0;
            double term = p_mid;
            for (int32_t j = 0; j < n_max; ++j) {
                sum += term;
                term *= p_mid;
            }

            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    std::vector<double> rates;
    rates.reserve(n_max);
    double rate = p;
    for (int32_t i = 0; i < n_max; ++i) {
        rates.push_back(rate);
        rate *= p;
    }

    return rates;
}

const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec) {
    GGML_ASSERT(spec);
    return spec->synth_probs;
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    result.embedding    = false;
    result.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;

    if (has_draft) {
        // default to global devices value
        if (!params_spec.devices.empty()) {
            result.devices           = params_spec.devices;
        }
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;

        // a draft pinned to a single device doesn't need the meta wrapper an inherited -sm tensor would give it
        // (the device list is null-terminated, so a single device means size 2)
        const size_t n_devs = std::count_if(params_spec.devices.begin(), params_spec.devices.end(),
                [](ggml_backend_dev_t d) { return d != nullptr; });
        if (n_devs == 1) {
            result.split_mode = LLAMA_SPLIT_MODE_LAYER;
        }

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.cache_type_k  = params_spec.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v;
    result.n_outputs_max = params.n_parallel;
    result.n_outputs_max_per_seq = 1;

    if (params_spec.n_ubatch > 0) {
        result.n_ubatch = params_spec.n_ubatch;
    }

    // the MoE cache is only used by the target context
    result.moe_cache_size = 0;
    result.moe_cache_fit  = false;

    // dflash/dspark decode the whole noise block in a single pass and sample every block position on the backend
    // TODO: refactor such properties to be announced by the speculative types
    //       something like `struct common_speculative_type_props common_speculative_type_get_props(...);`
    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });
    if (has_block_draft) {
        // per-seq output positions: DFlash decodes anchor + n_max masks (n_max + 1); DSpark n_max -> +1 covers both
        int32_t eff_n_max = std::max(0, params_spec.n_max);
        if (!params.speculative.n_max_set) {
            const int32_t n_blocks = std::clamp<int32_t>(params_spec.dflash2_blocks, 1, 4);
            eff_n_max = std::max(eff_n_max, 15 * n_blocks);
        }
        const int32_t per_seq = std::max(1, eff_n_max + 1);
        result.n_outputs_max = params.n_parallel * per_seq;
        if (params_spec.backend_sampling) {
            result.n_outputs_max_per_seq = per_seq;
        }
    }

    return result;
}

struct common_speculative_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    llama_model_ptr   model;
    llama_context_ptr context;
    std::vector<llama_adapter_lora_ptr> loras_dft;
};

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }

    // the draft context holds as many tokens per sequence as the target context
    cparams.n_ctx = llama_n_ctx(ctx_tgt);

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;
        LOG_INF("%s: loading draft model '%s'\n", __func__, model_path.c_str());

        llama_model * model_dft = common_model_load(params.speculative.draft.mparams.get_paths(), mparams);
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);

        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);

        // Apply LoRA adapters to draft context
        std::vector<llama_adapter_lora *> loras_dft;
        std::vector<float> scales_dft;
        for (auto & la : params.speculative.lora_adapters_dft) {
            if (!la.ptr && !la.path.empty()) {
                llama_adapter_lora_ptr lora(llama_adapter_lora_init(model_dft, la.path.c_str()));
                if (lora) {
                    la.ptr = lora.get();
                    pimpl->loras_dft.push_back(std::move(lora));
                }
            }
            if (la.ptr) {
                loras_dft.push_back(la.ptr);
                scales_dft.push_back(la.scale);
                LOG_INF("%s: applied draft LoRA adapter '%s' (scale=%.2f)\n", __func__, la.path.c_str(), la.scale);
            }
        }
        if (!loras_dft.empty()) {
            llama_set_adapters_lora(ctx_dft, loras_dft.data(), loras_dft.size(), scales_dft.data());
        }
    } else if (spec_mtp) {
        model_path = params.model.path;

        LOG_INF("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;

    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

// initialization of the speculative decoding system
//
bool common_speculative_is_compat(llama_context * ctx_tgt) {
    return common_context_can_seq_rm(ctx_tgt) != COMMON_CONTEXT_SEQ_RM_TYPE_NO;
}

common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        // the DFlash family types share the draft context, so one run uses at most one of them
        const uint32_t dflash_configs = enabled_configs & (
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)  | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) |
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR));
        if (dflash_configs & (dflash_configs - 1)) {
            throw std::runtime_error("draft-dflash, draft-dflash2, draft-dspark and draft-lilicorr cannot be combined");
        }

        auto add_config_if_enabled = [&](common_speculative_type type, bool available = true) {
            if (available && (enabled_configs & (1u << type))) {
                configs.emplace_back(type, params);
            }
        };

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 25);
        llama_context * ctx_tgt = params.draft.ctx_tgt;
        llama_context * ctx_dft = params.draft.ctx_dft;
        if ((enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_AUTO)) && ctx_tgt &&
            llama_model_has_zaya_diff_heads(llama_get_model(ctx_tgt))) {
            enabled_configs |= (1u << COMMON_SPECULATIVE_TYPE_ZAYA_DIFF);
        }
        if (!params.eagle3_model_paths.empty()) {
            enabled_configs |= (1u << COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3);
        }
        if (!params.medusa_model_path.empty()) {
            enabled_configs |= (1u << COMMON_SPECULATIVE_TYPE_MEDUSA);
        }
        if (!params.dflash_model_path.empty()) {
            enabled_configs |= (1u << COMMON_SPECULATIVE_TYPE_DFLASH);
        }
        if (!params.deagle_model_path.empty()) {
            enabled_configs |= (1u << COMMON_SPECULATIVE_TYPE_DEAGLE);
        }

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_SUFFIX);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);

        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,   ctx_dft != nullptr || !params.eagle3_model_paths.empty());
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_MTP,      ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,   ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,   ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2,  ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR, ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_MTP,            ctx_tgt != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_MEDUSA,         ctx_tgt != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DFLASH,         ctx_tgt != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DEAGLE,         ctx_tgt != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DSPARK,         ctx_tgt != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_ZAYA_DIFF,      ctx_tgt != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_PEARL,          ctx_tgt != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_SDHC,           ctx_tgt != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_PEAGLE,         ctx_tgt != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_TIDAR,          ctx_tgt != nullptr);
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                if (!params.eagle3_model_paths.empty() && params.draft.ctx_tgt != nullptr) {
                    impls.push_back(std::make_unique<common_speculative_state_eagle3>(
                        config.type, params.draft.ctx_tgt, params.eagle3_model_paths, params.eagle3_cascade_p));
                } else {
                    impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                if (llama_model_is_mtp_only(llama_get_model(config.params.draft.ctx_dft)) &&
                    llama_model_n_embd_nextn(llama_get_model(config.params.draft.ctx_dft)) !=
                    llama_model_n_embd_nextn(llama_get_model(config.params.draft.ctx_tgt))) {
                    impls.push_back(std::make_unique<common_speculative_state_mtp_head>(
                        COMMON_SPECULATIVE_TYPE_MTP, config.params.draft.ctx_tgt, config.params.draft.ctx_dft));
                } else {
                    impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq));
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: {
                common_speculative_type type_model = COMMON_SPECULATIVE_TYPE_NONE;
                switch (llama_model_dflash_variant(llama_get_model(config.params.draft.ctx_dft))) {
                    case LLAMA_DFLASH_VARIANT_DFLASH:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;   break;
                    case LLAMA_DFLASH_VARIANT_DFLASH2:  type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;  break;
                    case LLAMA_DFLASH_VARIANT_DSPARK:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;   break;
                    case LLAMA_DFLASH_VARIANT_LILICORR: type_model = COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR; break;
                    case LLAMA_DFLASH_VARIANT_NONE:     break;
                }
                if (type_model == COMMON_SPECULATIVE_TYPE_NONE) {
                    throw std::runtime_error(string_format("--spec-type %s requires a DFlash draft model",
                            common_speculative_type_to_str(config.type).c_str()));
                }

                // draft-dflash runs every DFlash family draft, the other types must match the head of the draft
                if (config.type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH && config.type != type_model) {
                    throw std::runtime_error(string_format("--spec-type %s does not match the draft model: use %s",
                            common_speculative_type_to_str(config.type).c_str(), common_speculative_type_to_str(type_model).c_str()));
                }

                switch (type_model) {
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dspark>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash2>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_lilicorr>(config.params, n_seq));
                        break;
                    default:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                        break;
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                impls.push_back(create_state_ngram_cache(config, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_MTP: {
                llama_context * ctx_tgt = params.draft.ctx_tgt;
                llama_context * ctx_dft = params.draft.ctx_dft;
                if (ctx_dft && llama_model_is_mtp_only(llama_get_model(ctx_dft))) {
                    impls.push_back(std::make_unique<common_speculative_state_mtp_head>(config.type, ctx_tgt, ctx_dft));
                } else {
                    impls.push_back(std::make_unique<common_speculative_state_mtp>(config.type, ctx_tgt));
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_SUFFIX: {
                const bool has_neural = std::any_of(configs.begin(), configs.end(), [](const common_speculative_config & c) {
                    return c.type == COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE   ||
                           c.type == COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3   ||
                           c.type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP      ||
                           c.type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH   ||
                           c.type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK   ||
                           c.type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2  ||
                           c.type == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR ||
                           c.type == COMMON_SPECULATIVE_TYPE_MEDUSA         ||
                           c.type == COMMON_SPECULATIVE_TYPE_DEAGLE         ||
                           c.type == COMMON_SPECULATIVE_TYPE_ZAYA_DIFF      ||
                           c.type == COMMON_SPECULATIVE_TYPE_TIDAR;
                });
                impls.push_back(
                        std::make_unique<common_speculative_impl_suffix>(config.params, n_seq, has_neural));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_MEDUSA: {
                impls.push_back(std::make_unique<common_speculative_state_medusa>(
                    config.type, params.draft.ctx_tgt, params.medusa_model_path));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DFLASH: {
                if (!params.dflash_model_path.empty()) {
                    impls.push_back(std::make_unique<common_speculative_state_dflash>(
                        config.type, params.draft.ctx_tgt, params.dflash_model_path, params.dflash_n_steps));
                } else if (params.draft.ctx_dft != nullptr) {
                    impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DEAGLE: {
                impls.push_back(std::make_unique<common_speculative_state_deagle>(
                    config.type, params.draft.ctx_tgt, params.deagle_model_path));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DSPARK: {
                llama_context * ctx_tgt = params.draft.ctx_tgt;
                llama_context * ctx_dft = params.draft.ctx_dft;
                const llama_model * model = ctx_dft ? llama_get_model(ctx_dft) : llama_get_model(ctx_tgt);
                if (!llama_model_has_dspark(model)) {
                    LOG_ERR("%s: --spec-type dspark needs the DSpark stages: --model-draft <stage-only GGUF (convert_hf_to_gguf.py --mtp-only)> or a deepseek4 GGUF that carries them (--include-mtp)\n", __func__);
                    return nullptr;
                }
                int dspark_threads = std::max(1, (int) std::thread::hardware_concurrency() / 4);
                if (const char * e = getenv("LLAMA_DSPARK_THREADS")) {
                    dspark_threads = std::max(1, atoi(e));
                }
                llama_dsv4_draft_handle * h = llama_dsv4_draft_init(model, ctx_tgt, dspark_threads);
                if (!h) {
                    LOG_ERR("%s: the DSpark draft could not be created (see above)\n", __func__);
                    return nullptr;
                }
                impls.push_back(std::make_unique<common_speculative_state_dspark>(config.type, ctx_tgt, h, 0));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_ZAYA_DIFF: {
                llama_context * ctx_tgt = params.draft.ctx_tgt;
                if (!llama_model_has_zaya_diff_heads(llama_get_model(ctx_tgt))) {
                    LOG_ERR("%s: --spec-type zaya_diff requires a ZAYA model with diff_output weights\n", __func__);
                    return nullptr;
                }
                impls.push_back(std::make_unique<common_speculative_state_zaya_diff>(config.type, ctx_tgt, 0));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_PEARL:
            case COMMON_SPECULATIVE_TYPE_SDHC: {
                llama_context * ctx_tgt = params.draft.ctx_tgt;
                llama_context * ctx_dft = params.draft.ctx_dft;
                std::unique_ptr<common_speculative_impl> inner;
                if (ctx_dft) {
                    inner = std::make_unique<common_speculative_impl_draft_simple>(config.params, 1);
                } else if (!params.eagle3_model_paths.empty() || !params.dflash_model_path.empty()) {
                    inner = std::make_unique<common_speculative_state_peagle>(
                            COMMON_SPECULATIVE_TYPE_PEAGLE, ctx_tgt, params);
                } else if (llama_model_has_zaya_diff_heads(llama_get_model(ctx_tgt))) {
                    inner = std::make_unique<common_speculative_state_zaya_diff>(
                            COMMON_SPECULATIVE_TYPE_ZAYA_DIFF, ctx_tgt, 0);
                } else {
                    common_ngram_simple_config ncfg { params.ngram_simple.size_n, params.ngram_simple.size_m };
                    inner = std::make_unique<common_speculative_impl_ngram_simple>(config.params, 1, ncfg);
                }
                impls.push_back(std::make_unique<common_speculative_state_pearl>(
                        config.type, ctx_tgt, std::move(inner), params));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_PEAGLE: {
                impls.push_back(std::make_unique<common_speculative_state_peagle>(
                        config.type, params.draft.ctx_tgt, params));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_TIDAR: {
                impls.push_back(std::make_unique<common_speculative_state_tidar>(
                        config.type, params.draft.ctx_tgt, params, 0));
                break;
            }
            default:
                break;
        }

        if (!impls.empty()) {
            if (auto * st = dynamic_cast<common_speculative_state *>(impls.back().get())) {
                st->legacy_params = config.params;
                if (config.params.draft.n_max > 0) {
                    st->n_max = config.params.draft.n_max;
                }
            }
        }
    }

    const char * env_js_pre = std::getenv("LLAMA_JETSPEC_MODEL_PATH");
    const bool has_env_jetspec = (env_js_pre != nullptr && env_js_pre[0] != '\0');

    if (impls.empty() && !has_env_jetspec) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    // the n-gram drafters ignore p_min, and DSpark uses it as the cutoff of its confidence head
    const bool uses_p_min = std::any_of(impls.begin(), impls.end(), [](const auto & impl) {
        switch (impl->type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
            case COMMON_SPECULATIVE_TYPE_SUFFIX:
                return false;
            default:
                return true;
        }
    });

    if (params.draft.probabilistic && params.draft.p_min > 0.0f && uses_p_min) {
        LOG_WRN("%s: --spec-draft-p-min %.2f stops sampled drafts early, consider setting it to 0 with --spec-draft-sampling probabilistic\n",
                __func__, (double) params.draft.p_min);
    }

    const bool has_neural_impl = std::any_of(impls.begin(), impls.end(), [](const auto & impl) {
        switch (impl->type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
            case COMMON_SPECULATIVE_TYPE_MEDUSA:
            case COMMON_SPECULATIVE_TYPE_DEAGLE:
            case COMMON_SPECULATIVE_TYPE_ZAYA_DIFF:
            case COMMON_SPECULATIVE_TYPE_TIDAR:
                return true;
            default:
                return false;
        }
    });

    const bool has_dflash2_impl = std::any_of(impls.begin(), impls.end(), [](const auto & impl) {
        return impl->type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
    });
    const bool has_dspark_impl = std::any_of(impls.begin(), impls.end(), [](const auto & impl) {
        return impl->type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
    });

    common_speculative_ptr result(new common_speculative {
        /* .dparams          = */ common_speculative_draft_params_vec(n_seq),
        /* .impls            = */ std::move(impls),
        /* .impl_last        = */ std::vector<common_speculative_impl *>(n_seq, nullptr),
        /* .synth_probs      = */ {},
        /* .lowrank_head     = */ { nullptr, &llama_lowrank_head_free },
        /* .tier0_enabled    = */ true,
        /* .has_neural       = */ has_neural_impl || has_env_jetspec,
        /* .has_dflash2      = */ has_dflash2_impl,
        /* .has_dspark       = */ has_dspark_impl,
        /* .tier0_trees      = */ {},
        /* .tier0_last_match = */ std::vector<llama_suffix_match>(n_seq),
        /* .tier0_last_used  = */ std::vector<bool>(n_seq, false),
        /* .tier0_last_pred  = */ std::vector<bool>(n_seq, false),
        /* .last_draft_len   = */ std::vector<int32_t>(n_seq, 0),
        /* .spmoe_ctrl       = */ { nullptr, &llama_spmoe_controller_destroy },
        /* .spmoe_pred       = */ { nullptr, &llama_ecospec_predictor_destroy },
        /* .spmoe_last_dec   = */ std::vector<llama_spmoe_decision>(n_seq),
        /* .spmoe_last_hints = */ std::vector<llama_spmoe_prefetch_hints>(n_seq),
        /* .saguaro_enabled         = */ false,
        /* .saguaro                 = */ { nullptr, &llama_saguaro_destroy },
        /* .saguaro_scratch_trees   = */ {},
        /* .saguaro_last_used       = */ std::vector<bool>(n_seq, false),
        /* .saguaro_last_verified_len = */ std::vector<int32_t>(n_seq, 0),
        /* .saguaro_last_pre_hash   = */ std::vector<uint64_t>(n_seq, 0u),
        /* .saguaro_last_step_us    = */ std::vector<int64_t>(n_seq, 0),
        /* .saguaro_active_seq      = */ { 0 },
        /* .saguaro_cb_mu           = */ {},
        /* .jetspec_model           = */ nullptr,
        /* .jetspec_owns            = */ false,
        /* .ctx_tgt_ref             = */ params.draft.ctx_tgt,
        /* .jetspec_foresight       = */ std::vector<std::vector<float>>(n_seq),
        /* .jetspec_has_foresight   = */ std::vector<bool>(n_seq, false),
        /* .jetspec_last_used       = */ std::vector<bool>(n_seq, false),
    });

    if (const char * env_sag = std::getenv("LLAMA_SAGUARO")) {
        if (env_sag[0] == '1' || std::strcmp(env_sag, "true") == 0 || std::strcmp(env_sag, "on") == 0) {
            llama_saguaro_config scfg = llama_saguaro_config_default();
            scfg.max_draft_depth = std::clamp<int32_t>(common_speculative_n_max(&params), 1, 32);
            result->saguaro.reset(llama_saguaro_create(
                    &scfg, &common_speculative_saguaro_async_draft_cb, result.get()));
            result->saguaro_enabled = (result->saguaro != nullptr);
            if (result->saguaro_enabled) {
                llama_saguaro_stats st{};
                llama_saguaro_get_stats(result->saguaro.get(), &st);
                SPC_INF("Saguaro async SSD enabled (mode=%s, fanout=%d, max_cache=%u)\n",
                        llama_saguaro_overlap_mode_name(st.resolved_mode),
                        scfg.fanout_branches,
                        scfg.max_cache_entries);
            }
        }
    }

    if (has_env_jetspec) {
        if (llama_jetspec_model * jm = llama_jetspec_load_gguf(env_js_pre)) {
            common_speculative_attach_jetspec(result.get(), jm, /*take_ownership=*/ true);
            SPC_INF("JetSpec++ causal parallel tree drafter auto-enabled from '%s'\n", env_js_pre);
        } else {
            SPC_WRN("Failed to load JetSpec++ GGUF from '%s'\n", env_js_pre);
            if (result->impls.empty()) {
                return nullptr;
            }
        }
    }

    if (const char * env_t0 = std::getenv("LLAMA_SUFFIX_TIER0")) {
        if (env_t0[0] == '0' || std::strcmp(env_t0, "false") == 0 || std::strcmp(env_t0, "off") == 0) {
            result->tier0_enabled = false;
        }
    }

    const llama_suffix_config sfx_cfg = llama_suffix_config_default();
    result->tier0_trees.reserve(n_seq);
    for (uint32_t i = 0; i < n_seq; ++i) {
        result->tier0_trees.emplace_back(
                llama_suffix_tree_create(&sfx_cfg),
                &llama_suffix_tree_destroy);
    }
    if (result->saguaro_enabled) {
        result->saguaro_scratch_trees.reserve(n_seq);
        for (uint32_t i = 0; i < n_seq; ++i) {
            result->saguaro_scratch_trees.emplace_back(
                    llama_suffix_tree_create(&sfx_cfg),
                    &llama_suffix_tree_destroy);
        }
    }

    // Initialize SP-MoE + Cascade controller calibrated to target model MoE geometry
    {
        llama_spmoe_config spcfg = llama_spmoe_config_from_env();
        spcfg.k_max = std::max<int32_t>(1, common_speculative_n_max(&params));
        if (params.draft.ctx_tgt != nullptr) {
            const llama_model * model_tgt = llama_get_model(params.draft.ctx_tgt);
            const int32_t n_exp = llama_model_n_expert(model_tgt);
            if (n_exp > 1) {
                spcfg.n_expert = n_exp;
                int32_t n_exp_used = std::clamp<int32_t>(params.ecospec.top_k, 1, n_exp);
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

                const int32_t n_layers = std::max<int32_t>(1, llama_model_n_layer(model_tgt));
                const int32_t n_vocab  = std::max<int32_t>(1, llama_vocab_n_tokens(llama_model_get_vocab(model_tgt)));
                result->spmoe_pred.reset(llama_ecospec_predictor_create(
                        n_layers, std::min<int32_t>(n_exp, LLAMA_ECOSPEC_MAX_EXPERTS),
                        n_exp_used, n_vocab, 4096, 0.90f));
            }
        }
        result->spmoe_ctrl.reset(llama_spmoe_controller_create(&spcfg));
    }

    // Optional EAGLE-4 SLRH low-rank draft LM head
    std::string lr_path = params.lowrank_head_path;
    if (lr_path.empty()) {
        if (const char * env_lr = std::getenv("LLAMA_LOWRANK_HEAD_PATH")) {
            lr_path = env_lr;
        }
    }
    if (!lr_path.empty()) {
        llama_lowrank_head * head = common_speculative_load_lowrank_head(lr_path.c_str());
        if (head != nullptr) {
            result->lowrank_head.reset(head);
            if (params.draft.ctx_dft != nullptr) {
                const auto info = llama_lowrank_head_get_info(head);
                size_t u_bytes = 0, v_bytes = 0;
                const void * u_ptr = llama_lowrank_head_u_data(head, &u_bytes);
                const void * v_ptr = llama_lowrank_head_v_data(head, &v_bytes);
                int32_t slrh_top_k = -1; // auto: 128-row exact GPU shortlist rerank if output.weight present, else 0
                if (const char * env_tk = std::getenv("LLAMA_SLRH_TOP_K")) {
                    if (env_tk[0] != '\0') {
                        slrh_top_k = std::max<int32_t>(0, std::atoi(env_tk));
                    }
                }
                llama_model * model_dft = const_cast<llama_model *>(llama_get_model(params.draft.ctx_dft));
                if (model_dft && u_ptr && v_ptr) {
                    if (!llama_model_attach_lowrank_head(
                                model_dft,
                                u_ptr, (int32_t) info.u_dtype,
                                v_ptr, (int32_t) info.v_dtype,
                                info.d_model, info.rank, info.n_vocab, slrh_top_k)) {
                        LOG_WRN("%s: could not attach GPU EAGLE-4 SLRH to draft model (check d_model/n_vocab)\n", __func__);
                    }
                }
            }
        }
    }

    const int32_t n_max_configured = common_speculative_n_max(&params);
    const int32_t n_max_effective  = common_speculative_n_max(result.get());
    const auto rates = common_speculative_synth_rates_resolve(&params, n_max_effective);

    std::vector<std::string> rates_str;
    rates_str.reserve(rates.size());
    result->synth_probs.reserve(rates.size());
    double rate_prev = 1.0;
    double acceptance_length = 1.0;
    for (const double rate : rates) {
        result->synth_probs.push_back(rate_prev > 0.0 ? rate / rate_prev : 0.0);
        rates_str.push_back(string_format("%.6g", rate));
        rate_prev = rate;
        acceptance_length += rate;
    }
    if (!result->synth_probs.empty()) {
        SPC_WRN("%s", "synthetic speculative acceptance is enabled for benchmarking; generated output is not valid\n");
        if (n_max_effective != n_max_configured) {
            SPC_WRN("synthetic acceptance draft limit was reduced from %d to %d by the initialized speculative implementations\n",
                    n_max_configured, n_max_effective);
        }
        SPC_INF("synthetic acceptance: n_max = %zu, mean length = %.6f, rates = [%s]\n",
                rates.size(), acceptance_length, string_join(rates_str, ", ").c_str());
    }

    return result.release();
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    if (seq_id >= 0 && (size_t) seq_id < spec->tier0_trees.size() && spec->tier0_trees[(size_t) seq_id]) {
        llama_suffix_tree_sync_source(
                spec->tier0_trees[(size_t) seq_id].get(),
                LLAMA_SUFFIX_SRC_PROMPT,
                prompt.data(),
                prompt.size());
        spec->tier0_last_used[(size_t) seq_id] = false;
        spec->tier0_last_pred[(size_t) seq_id] = false;
        spec->last_draft_len[(size_t) seq_id]  = 0;
    }

    if (seq_id >= 0 && (size_t) seq_id < spec->saguaro_scratch_trees.size() && spec->saguaro_scratch_trees[(size_t) seq_id]) {
        std::lock_guard<std::mutex> lk(spec->saguaro_cb_mu);
        llama_suffix_tree_sync_source(
                spec->saguaro_scratch_trees[(size_t) seq_id].get(),
                LLAMA_SUFFIX_SRC_PROMPT,
                prompt.data(),
                prompt.size());
    }

    if (seq_id >= 0 && (size_t) seq_id < spec->saguaro_last_used.size()) {
        spec->saguaro_last_used[(size_t) seq_id]         = false;
        spec->saguaro_last_verified_len[(size_t) seq_id] = 0;
        spec->saguaro_last_pre_hash[(size_t) seq_id]     = 0u;
        spec->saguaro_last_step_us[(size_t) seq_id]      = 0;
        spec->jetspec_has_foresight[(size_t) seq_id]     = false;
        spec->jetspec_last_used[(size_t) seq_id]         = false;
    }
    if (spec->saguaro_enabled && spec->saguaro) {
        llama_saguaro_cancel_prefetch(spec->saguaro.get());
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

bool common_speculative_process(common_speculative * spec, const common_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
    }

    return result;
}

bool common_speculative_process_rows(
        common_speculative           * spec,
        llama_seq_id                   seq_id,
        const std::vector<int32_t>   & rows,
        const std::vector<llama_pos> & positions) {
    bool result = true;

    if (spec == nullptr || rows.empty()) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process_rows(seq_id, rows, positions);
    }

    return result;
}

bool common_speculative_relay_rejected(
        common_speculative                   * spec,
        llama_seq_id                           seq_id,
        const common_speculative_dflow_relay & relay) {
    bool result = true;

    if (spec == nullptr || relay.rows.empty()) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->relay_rejected(seq_id, relay);
    }

    return result;
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    {
        int n_drafting = 0;

        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    common_speculative_impl_suffix * suffix_impl = nullptr;
    for (auto & impl : spec->impls) {
        if (impl->type == COMMON_SPECULATIVE_TYPE_SUFFIX) {
            suffix_impl = static_cast<common_speculative_impl_suffix *>(impl.get());
            break;
        }
    }

    // Feed live target verify latency model (verify_ms_v0, verify_ms_slope) from neural drafter into suffix optimizer
    if (suffix_impl) {
        for (auto & impl : spec->impls) {
            double v0 = 0.0, slope = 0.0;
            if (impl.get() != suffix_impl && impl->get_live_verify_model(v0, slope)) {
                suffix_impl->set_live_verify_model(v0, slope);
                break;
            }
        }
    }

    // Saguaro Async SSD cache lookup: O(1) lossless hit on pre-speculated verification outcome!
    // Uses an O(1) bounded 64-token stack window (zero full-prompt heap allocation per step),
    // never drops repeated id_last tokens (e.g. "\n\n"), never bypasses probabilistic rejection
    // sampling (dp.result_q != nullptr), and never blocks the main thread on worker locks.
    auto build_saguaro_tail_window = [](
            const llama_tokens & prompt,
            llama_token          id_last,
            llama_pos            pos0,
            llama_token     out_buf[65],
            size_t             & out_total_len) -> size_t {
        const size_t n_pr = prompt.size();
        // When pos0 == n_pr (standard server-context contract: prompt has [0..pos0-1], id_last is at pos0),
        // ALWAYS append id_last even if prompt.back() == id_last (repeated tokens like "\n\n" or spaces).
        const bool need_push = (n_pr == 0u) || ((llama_pos) n_pr <= pos0) || (prompt.back() != id_last);
        const size_t max_pr  = need_push ? 63u : 64u;
        const size_t tail_pr = std::min<size_t>(n_pr, max_pr);
        const size_t start_i = n_pr - tail_pr;
        for (size_t j = 0; j < tail_pr; ++j) {
            out_buf[j] = prompt[start_i + j];
        }
        size_t n_out = tail_pr;
        if (need_push) {
            out_buf[n_out++] = id_last;
        }
        out_total_len = n_pr + (need_push ? 1u : 0u);
        return n_out;
    };

    auto sync_saguaro_scratch_nonblocking = [&](llama_seq_id seq_id, const llama_tokens & prompt) {
        if (!spec->saguaro_enabled || seq_id < 0 || (size_t) seq_id >= spec->saguaro_scratch_trees.size() ||
            !spec->saguaro_scratch_trees[(size_t) seq_id]) {
            return;
        }
        std::unique_lock<std::mutex> lk(spec->saguaro_cb_mu, std::try_to_lock);
        if (lk.owns_lock()) {
            llama_suffix_tree_sync_source(
                    spec->saguaro_scratch_trees[(size_t) seq_id].get(),
                    LLAMA_SUFFIX_SRC_PROMPT,
                    prompt.data(),
                    prompt.size());
        }
    };

    auto launch_saguaro_prefetch_window = [&](
            llama_seq_id                                       seq_id,
            const common_speculative_draft_params            & dp,
            const llama_tokens                               & draft_spine,
            const std::vector<std::vector<llama_token_data>> * draft_q,
            const common_speculative_impl                    * neural_impl) {
        if (!spec->saguaro_enabled || !spec->saguaro || dp.prompt == nullptr || draft_spine.empty()) {
            return;
        }
        // Only prefetch on greedy / exact-match paths where Saguaro lookup can legally hit.
        if (dp.result_q != nullptr) {
            return;
        }
        llama_token tail_buf[65];
        size_t total_len = 0;
        const size_t n_tail = build_saguaro_tail_window(*dp.prompt, dp.id_last, dp.pos0, tail_buf, total_len);
        if (n_tail == 0u) {
            return;
        }
        const uint64_t pre_hash = llama_saguaro_hash_prefix_window(tail_buf, n_tail, total_len);
        const int32_t  horizon  = (dp.n_max > 0) ? dp.n_max : (int32_t) draft_spine.size();
        const int64_t  anchor_p = (dp.pos0 >= 0) ? (int64_t) dp.pos0 : (int64_t) (total_len - 1u);

        if (seq_id >= 0 && (size_t) seq_id < spec->saguaro_last_pre_hash.size()) {
            spec->saguaro_last_pre_hash[(size_t) seq_id] = pre_hash;
            spec->saguaro_active_seq.store((int32_t) seq_id, std::memory_order_relaxed);
        }

        // 1. Zero-cost neural branch seeding directly into Saguaro cache without touching live
        //    ctx_dft KV/hidden states. Skip low-confidence unconditioned rank-2 lattice stubs for
        //    DFlash2 (which regressed Strix Qwen4+DFlash2-B16 acceptance 42.2% -> 19.5%); DFlash2
        //    only serves verified high-confidence continuations (conf >= 0.90, len >= 6).
        if (neural_impl != nullptr && neural_impl->type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) {
            neural_impl->seed_saguaro_branches(
                    seq_id, spec->saguaro.get(), anchor_p, tail_buf, n_tail, total_len, pre_hash, horizon, 4);
        }

        // 2. Non-blocking scratch suffix sync (never stalls main thread if worker is busy).
        sync_saguaro_scratch_nonblocking(seq_id, *dp.prompt);

        // 3. Build top-B candidate verification alternatives:
        //    - Exclude impossible (vlen=pos, token=draft[pos]) self-collisions from draft_q
        //    - Include neural-captured top-B candidate alternatives (e.g. DSpark logits top-2..4)
        //    - Predict full-accept bonus token (vlen = n_draft) from isolated scratch suffix tree
        std::vector<llama_saguaro_candidate_alt> alts;
        if (neural_impl != nullptr) {
            neural_impl->get_saguaro_candidate_alts(seq_id, alts);
        }
        if (draft_q && !draft_q->empty()) {
            const size_t n_pos = std::min(draft_q->size(), draft_spine.size());
            for (size_t pos = 0; pos < n_pos; ++pos) {
                const auto & cands = (*draft_q)[pos];
                for (size_t c = 0; c < std::min<size_t>(cands.size(), 3u); ++c) {
                    if (cands[c].id == draft_spine[pos]) {
                        continue; // If target matches draft[pos], verification advances past pos!
                    }
                    llama_saguaro_candidate_alt alt{};
                    alt.verified_len = (int32_t) pos;
                    alt.token        = cands[c].id;
                    alt.prob         = (cands[c].p > 0.0f) ? cands[c].p : 0.20f;
                    alts.push_back(alt);
                }
            }
        }
        if (seq_id >= 0 && (size_t) seq_id < spec->saguaro_scratch_trees.size() &&
            spec->saguaro_scratch_trees[(size_t) seq_id]) {
            std::unique_lock<std::mutex> lk(spec->saguaro_cb_mu, std::try_to_lock);
            if (lk.owns_lock()) {
                std::vector<llama_token> full_acc;
                full_acc.reserve(n_tail + draft_spine.size());
                full_acc.assign(tail_buf, tail_buf + n_tail);
                full_acc.insert(full_acc.end(), draft_spine.begin(), draft_spine.end());
                llama_suffix_match bm{};
                if (llama_suffix_tree_lookup(
                        spec->saguaro_scratch_trees[(size_t) seq_id].get(),
                        full_acc.data(), full_acc.size(), 1, &bm) && bm.n_draft > 0) {
                    const bool ok_qual = spec->has_dflash2
                            ? (bm.source == LLAMA_SUFFIX_SRC_PREDICTION || (bm.confidence >= 0.90f && bm.match_len >= 6))
                            : (!spec->has_neural ||
                               bm.source == LLAMA_SUFFIX_SRC_PREDICTION ||
                               (bm.confidence >= (spec->has_dspark ? 0.68f : 0.75f) &&
                                bm.match_len >= (spec->has_dspark ? 2 : 4)));
                    if (ok_qual) {
                        llama_saguaro_candidate_alt alt{};
                        alt.verified_len = (int32_t) draft_spine.size();
                        alt.token        = bm.draft_tokens[0];
                        alt.prob         = 0.95f;
                        alts.push_back(alt);
                    }
                }
            }
        }

        llama_saguaro_prefetch_outcome_async(
                spec->saguaro.get(),
                anchor_p,
                tail_buf,
                (int32_t) n_tail,
                total_len,
                draft_spine.data(),
                (int32_t) draft_spine.size(),
                horizon,
                alts.empty() ? nullptr : alts.data(),
                (int32_t) alts.size());
    };

    if (spec->saguaro_enabled && spec->saguaro && spec->synth_probs.empty()) {
        int n_remaining = 0;
        const int64_t now_us = ggml_time_us();
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }
            const bool prev_hit = ((size_t) seq_id < spec->saguaro_last_used.size()) && spec->saguaro_last_used[(size_t) seq_id];
            if ((size_t) seq_id < spec->saguaro_last_step_us.size() && spec->saguaro_last_step_us[(size_t) seq_id] > 0) {
                const double step_us = (double) (now_us - spec->saguaro_last_step_us[(size_t) seq_id]);
                if (step_us > 100.0 && step_us < 2000000.0) {
                    llama_saguaro_observe_step_latency(spec->saguaro.get(), step_us, prev_hit);
                }
            }
            spec->saguaro_last_step_us[(size_t) seq_id] = now_us;
            spec->saguaro_last_used[(size_t) seq_id]    = false;

            // Never short-circuit probabilistic rejection sampling (dp.result_q != nullptr).
            if (dp.prompt != nullptr && dp.result != nullptr && dp.result_q == nullptr) {
                llama_token tail_buf[65];
                size_t total_len = 0;
                const size_t n_tail = build_saguaro_tail_window(*dp.prompt, dp.id_last, dp.pos0, tail_buf, total_len);
                const int32_t  vlen     = spec->saguaro_last_verified_len[(size_t) seq_id];
                const uint64_t pre_hash = spec->saguaro_last_pre_hash[(size_t) seq_id];
                const int64_t  anchor_p = (dp.pos0 >= 0) ? (int64_t) dp.pos0 : (int64_t) (total_len > 0u ? total_len - 1u : 0u);
                const int32_t  horizon  = (dp.n_max > 0) ? dp.n_max : 0;

                llama_saguaro_stats sag_st{};
                llama_saguaro_get_stats(spec->saguaro.get(), &sag_st);

                llama_saguaro_tree st{};
                if (!sag_st.circuit_breaker_open && n_tail > 0u && llama_saguaro_lookup_outcome(
                        spec->saguaro.get(),
                        anchor_p,
                        tail_buf,
                        n_tail,
                        total_len,
                        pre_hash,
                        vlen,
                        dp.id_last,
                        horizon,
                        &st) && st.n_nodes >= 2) {
                    llama_tokens sag_toks;
                    float sag_prob_sum = 0.0f;
                    int32_t sag_prob_n = 0;
                    int32_t cur = 0;
                    while (true) {
                        int32_t next = -1;
                        for (int32_t u = cur + 1; u < st.n_nodes; ++u) {
                            if (st.parents[u] == cur) {
                                next = u;
                                break;
                            }
                        }
                        if (next < 0) break;
                        sag_toks.push_back(st.tokens[next]);
                        if (sag_prob_n < 6) {
                            sag_prob_sum += st.probs[next];
                            sag_prob_n++;
                        }
                        cur = next;
                    }
                    // Guard for DFlash2: never override fresh target-hidden-conditioned DFlash2
                    // with a short or low-confidence cached stub; require >= 6 tokens & conf >= 0.90!
                    const float mean_conf = (sag_prob_n > 0) ? (sag_prob_sum / (float) sag_prob_n) : 0.0f;
                    const bool dflash2_ok = !spec->has_dflash2 || ((int32_t) sag_toks.size() >= 6 && mean_conf >= 0.90f);
                    if (!sag_toks.empty() && dflash2_ok) {
                        if (dp.n_max > 0 && (int32_t) sag_toks.size() > dp.n_max) {
                            sag_toks.resize((size_t) dp.n_max);
                        }
                        *dp.result = sag_toks;
                        if (dp.result_tree) {
                            const int32_t n_copy = std::min<int32_t>(st.n_nodes, (int32_t) sag_toks.size() + 1);
                            dp.result_tree->tokens.assign(st.tokens, st.tokens + n_copy);
                            dp.result_tree->parents.assign(st.parents, st.parents + n_copy);
                            dp.result_tree->depths.assign(st.depths, st.depths + n_copy);
                        }
                        dp.drafting = false;
                        spec->impl_last[(size_t) seq_id]         = nullptr;
                        spec->saguaro_last_used[(size_t) seq_id] = true;
                        spec->last_draft_len[(size_t) seq_id]    = (int32_t) dp.result->size();
                        launch_saguaro_prefetch_window(seq_id, dp, *dp.result, nullptr, nullptr);
                        continue;
                    }
                }
            }
            n_remaining++;
        }
        if (n_remaining == 0) {
            return;
        }
    }

    // Tier-0 Zero-VRAM CPU SuffixDecoding ahead of neural drafters (DSpark / DFlash2 / draft model).
    // Fires on exact/greedy paths (or whenever FastApply prediction is active) with zero GPU draft compute.
    if (spec->tier0_enabled && spec->synth_probs.empty()) {
        int n_remaining_draft = 0;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }
            spec->tier0_last_used[(size_t) seq_id] = false;
            spec->tier0_last_pred[(size_t) seq_id] = false;
            spec->last_draft_len[(size_t) seq_id]  = 0;

            llama_suffix_tree * stree = ((size_t) seq_id < spec->tier0_trees.size())
                    ? spec->tier0_trees[(size_t) seq_id].get()
                    : nullptr;
            const bool has_pred = llama_suffix_tree_has_prediction(stree);

            if (stree != nullptr && (dp.result_q == nullptr || has_pred) && dp.prompt != nullptr) {
                llama_suffix_tree_sync_source(stree, LLAMA_SUFFIX_SRC_PROMPT, dp.prompt->data(), dp.prompt->size());

                const size_t tail_n = std::min<size_t>(dp.prompt->size(), 64u);
                int32_t ctx_buf[65];
                const size_t start_i = dp.prompt->size() - tail_n;
                for (size_t j = 0; j < tail_n; ++j) {
                    ctx_buf[j] = (*dp.prompt)[start_i + j];
                }
                ctx_buf[tail_n] = dp.id_last;

                const int32_t k_cap = (dp.n_max > 0)
                        ? std::min<int32_t>(dp.n_max, has_pred ? 64 : LLAMA_SUFFIX_MAX_DRAFT_TOKENS)
                        : (has_pred ? 64 : 32);

                llama_suffix_match smatch{};
                if (k_cap > 0 && llama_suffix_tree_lookup(stree, ctx_buf, tail_n + 1u, k_cap, &smatch)) {
                    const bool from_pred    = (smatch.source == LLAMA_SUFFIX_SRC_PREDICTION);
                    const float conf_thresh = from_pred ? 0.55f : (spec->has_neural ? 0.80f : 0.60f);
                    const int32_t min_ml    = from_pred ? 1 : (spec->has_neural ? 4 : 2);
                    const int32_t min_emit  = from_pred ? 1 : (spec->has_neural ? 3 : 1);

                    if (smatch.confidence >= conf_thresh && smatch.match_len >= min_ml && smatch.n_draft >= min_emit) {
                        int32_t k_emit = std::min<int32_t>(smatch.n_draft, k_cap);
                        if (spec->spmoe_ctrl) {
                            const llama_spmoe_decision dec = llama_spmoe_select_k(
                                    spec->spmoe_ctrl.get(), k_emit, /*draft_cost_ratio=*/ 0.01f,
                                    smatch.token_probs, smatch.n_draft);
                            spec->spmoe_last_dec[(size_t) seq_id] = dec;
                            if (dec.optimal_k >= 1) {
                                k_emit = std::min<int32_t>(k_emit, dec.optimal_k);
                            }
                        }

                        dp.result->assign(smatch.draft_tokens, smatch.draft_tokens + k_emit);
                        dp.drafting = false;
                        if (dp.result_q) {
                            dp.result_q->clear();
                        }
                        spec->impl_last[(size_t) seq_id]        = nullptr;
                        spec->tier0_last_match[(size_t) seq_id] = smatch;
                        spec->tier0_last_used[(size_t) seq_id]  = true;
                        spec->tier0_last_pred[(size_t) seq_id]  = from_pred;
                        spec->last_draft_len[(size_t) seq_id]   = k_emit;
                        if (spec->spmoe_pred && !dp.result->empty()) {
                            llama_spmoe_compute_prefetch_hints(
                                    spec->spmoe_ctrl.get(),
                                    spec->spmoe_pred.get(),
                                    /*current_layer=*/ 0,
                                    dp.result->data(),
                                    (int32_t) dp.result->size(),
                                    &spec->spmoe_last_hints[(size_t) seq_id]);
                        }
                        if (spec->saguaro_enabled && spec->saguaro && dp.prompt != nullptr && !dp.result->empty()) {
                            launch_saguaro_prefetch_window(seq_id, dp, *dp.result, nullptr, nullptr);
                        }
                        continue;
                    }
                }
            }

            // Apply SP-MoE Cascade lossless dynamic K cap before running neural drafter on MoE targets
            if (spec->spmoe_ctrl && spec->has_neural) {
                const llama_spmoe_config spcfg = llama_spmoe_get_config(spec->spmoe_ctrl.get());
                if (spcfg.enabled && spcfg.n_expert > 1 && spcfg.n_expert_used > 0) {
                    const int32_t k_upper = (dp.n_max > 0) ? dp.n_max : spcfg.k_max;
                    const llama_spmoe_decision dec = llama_spmoe_select_k(
                            spec->spmoe_ctrl.get(), k_upper, /*neural_draft_cost=*/ 0.15f, nullptr, 0);
                    spec->spmoe_last_dec[(size_t) seq_id] = dec;
                    if (dec.optimal_k >= 1 && (dp.n_max <= 0 || dec.optimal_k < dp.n_max)) {
                        dp.n_max = dec.optimal_k;
                    }
                }
            }

            n_remaining_draft++;
        }

        if (n_remaining_draft == 0) {
            return;
        }
    }

    for (auto & impl : spec->impls) {
        int64_t draft_elapsed_us = 0;
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            const int64_t t0 = ggml_time_us();
            impl->draft(dparams);
            draft_elapsed_us = ggml_time_us() - t0;
            impl->n_call_draft++;
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            auto & result = *dp.result;
            const bool got_tree = (dp.result_tree != nullptr && !dp.result_tree->empty());

            // a new draft has been sampled (linear or DDTree)
            if (dp.drafting && (got_tree || !result.empty())) {
                dp.drafting = false;

                if (got_tree) {
                    if (suffix_impl && impl.get() != suffix_impl) {
                        suffix_impl->try_extend_neural_tree(seq_id, dp, *dp.result_tree, (double) draft_elapsed_us / 1000.0);
                    }
                    const size_t n_tree_draft = dp.result_tree->tokens.size() - 1;
                    SPC_DBG("called impl %s (tree), hist size = %zu, call_count = %zu, gen_nodes = %zu\n",
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, n_tree_draft);

                    spec->impl_last[seq_id] = impl.get();
                    spec->last_draft_len[seq_id] = (int32_t) n_tree_draft;
                    if (spec->spmoe_pred && !dp.result_tree->tokens.empty()) {
                        llama_spmoe_compute_prefetch_hints(
                                spec->spmoe_ctrl.get(),
                                spec->spmoe_pred.get(),
                                /*current_layer=*/ 0,
                                dp.result_tree->tokens.data(),
                                (int32_t) dp.result_tree->tokens.size(),
                                &spec->spmoe_last_hints[(size_t) seq_id]);
                    }

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += n_tree_draft;

                    if (spec->saguaro_enabled && spec->saguaro && dp.prompt != nullptr && dp.result_tree->tokens.size() >= 2) {
                        // Extract greedy spine from verified DDTree so DFlash2/tree drafters also populate
                        // Saguaro cache (both lattice correction branches and full-accept outcomes).
                        llama_tokens tree_spine;
                        int32_t cur_n = 0;
                        while (true) {
                            int32_t child = -1;
                            for (size_t u = (size_t) cur_n + 1; u < dp.result_tree->tokens.size(); ++u) {
                                if (dp.result_tree->parents[u] == cur_n) {
                                    child = (int32_t) u;
                                    break;
                                }
                            }
                            if (child < 0) break;
                            tree_spine.push_back(dp.result_tree->tokens[(size_t) child]);
                            cur_n = child;
                        }
                        if (!tree_spine.empty()) {
                            launch_saguaro_prefetch_window(seq_id, dp, tree_spine, nullptr, impl.get());
                        }
                    }
                } else {
                    if (suffix_impl && impl.get() != suffix_impl) {
                        suffix_impl->try_extend_neural_draft(seq_id, dp, result, (double) draft_elapsed_us / 1000.0);
                    }

                    if (dp.n_max > 0) {
                        if (!result.empty() && (int) result.size() > dp.n_max) {
                            SPC_DBG("truncating draft to %d tokens\n", dp.n_max);
                            result.resize(dp.n_max);

                            // trim the candidates only if the drafter produced them (n-gram drafters do not)
                            if (dp.result_q && !dp.result_q->empty()) {
                                dp.result_q->resize(dp.n_max);
                            }
                        }
                    }

                    if (!result.empty()) {
                        SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                                common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                                impl.get()->n_call_draft, result.size());

                        // remember which implementation was used
                        spec->impl_last[seq_id] = impl.get();
                        spec->last_draft_len[seq_id] = (int32_t) result.size();
                        if (spec->spmoe_pred) {
                            llama_spmoe_compute_prefetch_hints(
                                    spec->spmoe_ctrl.get(),
                                    spec->spmoe_pred.get(),
                                    /*current_layer=*/ 0,
                                    result.data(),
                                    (int32_t) result.size(),
                                    &spec->spmoe_last_hints[(size_t) seq_id]);
                        }

                        impl->n_gen_drafts++;
                        impl->n_gen_tokens += result.size();

                        if (spec->saguaro_enabled && spec->saguaro && dp.prompt != nullptr) {
                            launch_saguaro_prefetch_window(seq_id, dp, result, dp.result_q, impl.get());
                        }
                    }
                }
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // JetSpec++ Causal Parallel Tree Drafter fallback/live dispatch when attached.
    // Supports:
    //   1. Exact prefused hidden (`n_embd_tgt == jcfg.d_draft`)
    //   2. Exact multi-layer concat (`n_embd_tgt == jcfg.n_fusion_layers * jcfg.d_tgt`)
    //   3. Single-layer target hidden (`n_embd_tgt == jcfg.d_tgt` with `raw_concat == n_fusion_layers * d_tgt`),
    //      reading real 3-layer taps via `llama_get_layer_output` when populated, or cleanly tiling
    //      the target's final hidden state across all `n_fusion_layers` slots!
    if (spec->jetspec_model != nullptr && spec->ctx_tgt_ref != nullptr) {
        llama_jetspec_config jcfg{};
        const llama_model * model_tgt = llama_get_model(spec->ctx_tgt_ref);
        const llama_vocab * vocab_tgt = model_tgt ? llama_model_get_vocab(model_tgt) : nullptr;
        const int32_t n_vocab_tgt     = vocab_tgt ? llama_vocab_n_tokens(vocab_tgt) : 0;
        const int32_t n_embd_tgt      = model_tgt ? llama_model_n_embd(model_tgt) : 0;

        if (llama_jetspec_get_config(spec->jetspec_model, &jcfg) && n_vocab_tgt > 0 && n_embd_tgt > 0) {
            const int32_t n_raw_concat        = jcfg.n_fusion_layers * jcfg.d_tgt;
            const bool    vocab_ok            = (n_vocab_tgt == jcfg.n_vocab);
            const bool    dim_is_prefused     = (n_embd_tgt == jcfg.d_draft);
            const bool    dim_is_raw          = (n_embd_tgt == n_raw_concat);
            const bool    dim_is_single_layer = (n_embd_tgt == jcfg.d_tgt &&
                                                 jcfg.n_fusion_layers > 0 &&
                                                 n_raw_concat == jcfg.n_fusion_layers * n_embd_tgt);

            if (!vocab_ok || (!dim_is_prefused && !dim_is_raw && !dim_is_single_layer)) {
                static std::atomic<bool> s_jetspec_mismatch_warned{false};
                if (!s_jetspec_mismatch_warned.exchange(true, std::memory_order_relaxed)) {
                    SPC_WRN("skipping JetSpec++ live dispatch due to shape mismatch "
                            "(tgt vocab=%d embd=%d vs jetspec vocab=%d d_draft=%d d_tgt=%d raw_concat=%d)\n",
                            n_vocab_tgt, n_embd_tgt, jcfg.n_vocab, jcfg.d_draft, jcfg.d_tgt, n_raw_concat);
                }
            } else {
                std::vector<float> assembled_raw;
                const float * hidden_ptr = nullptr;
                int32_t hidden_dim       = 0;

                // Try real multi-layer taps first when single-layer target embd matches d_tgt.
                if (dim_is_single_layer && !dim_is_raw && jcfg.n_fusion_layers > 1) {
                    const int32_t n_layer = llama_model_n_layer(model_tgt);
                    if (n_layer >= jcfg.n_fusion_layers) {
                        std::vector<int32_t> tap_ids((size_t) jcfg.n_fusion_layers);
                        for (int32_t l = 0; l < jcfg.n_fusion_layers; ++l) {
                            tap_ids[(size_t) l] = (l == jcfg.n_fusion_layers - 1)
                                ? (n_layer - 1)
                                : ((l + 1) * n_layer / (jcfg.n_fusion_layers + 1));
                        }
                        bool all_taps_ok = true;
                        assembled_raw.resize((size_t) n_raw_concat);
                        for (int32_t l = 0; l < jcfg.n_fusion_layers; ++l) {
                            const float * lo = llama_get_layer_output(spec->ctx_tgt_ref, tap_ids[(size_t) l]);
                            const int32_t nt = llama_get_layer_output_n_tokens(spec->ctx_tgt_ref, tap_ids[(size_t) l]);
                            if (!lo || nt <= 0) {
                                all_taps_ok = false;
                                break;
                            }
                            const float * last_row = lo + (size_t) (nt - 1) * (size_t) n_embd_tgt;
                            std::memcpy(assembled_raw.data() + (size_t) l * (size_t) n_embd_tgt,
                                        last_row, (size_t) n_embd_tgt * sizeof(float));
                        }
                        if (all_taps_ok) {
                            hidden_ptr = assembled_raw.data();
                            hidden_dim = n_raw_concat;
                        }
                    }
                }

                if (hidden_ptr == nullptr) {
                    const float * embd_last  = llama_get_embeddings_last(spec->ctx_tgt_ref);
                    const float * embd_nextn = embd_last ? embd_last : llama_get_embeddings_nextn(spec->ctx_tgt_ref);
                    const float * embd_any   = embd_nextn ? embd_nextn : llama_get_embeddings(spec->ctx_tgt_ref);
                    if (embd_any != nullptr) {
                        hidden_ptr = embd_any;
                        hidden_dim = n_embd_tgt;
                        if (dim_is_single_layer && !dim_is_raw && !dim_is_prefused) {
                            static std::atomic<bool> s_jetspec_tile_logged{false};
                            if (!s_jetspec_tile_logged.exchange(true, std::memory_order_relaxed)) {
                                SPC_INF("JetSpec++ live dispatch tiling single-layer target hidden state "
                                        "[embd=%d -> %d*%d=%d]\n",
                                        n_embd_tgt, jcfg.n_fusion_layers, jcfg.d_tgt, n_raw_concat);
                            }
                        }
                    }
                }

                if (hidden_ptr != nullptr) {
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
                        auto & dp = dparams[seq_id];
                        if (!dp.drafting || !dp.result) {
                            continue;
                        }
                        common_speculative_verify_tree jtree;
                        const int32_t cap = (dp.n_max > 0) ? (dp.n_max + 1) : jcfg.max_tree_nodes;
                        if (common_speculative_jetspec_draft_tree_from_embd(
                                spec, seq_id, dp.id_last, hidden_ptr, hidden_dim, cap, jtree)) {
                            // Extract greedy spine into dp.result and full causal tree into dp.result_tree.
                            int32_t cur = 0;
                            while (true) {
                                int32_t child = -1;
                                for (size_t u = (size_t) cur + 1; u < jtree.tokens.size(); ++u) {
                                    if (jtree.parents[u] == cur) {
                                        child = (int32_t) u;
                                        break;
                                    }
                                }
                                if (child < 0) break;
                                dp.result->push_back(jtree.tokens[(size_t) child]);
                                cur = child;
                            }
                            if (dp.result_tree) {
                                *dp.result_tree = std::move(jtree);
                            }
                            dp.drafting = false;
                            spec->impl_last[(size_t) seq_id]         = nullptr;
                            spec->jetspec_last_used[(size_t) seq_id] = true;
                            spec->last_draft_len[(size_t) seq_id]    = (int32_t) dp.result->size();
                            if (spec->saguaro_enabled && spec->saguaro && dp.prompt != nullptr && !dp.result->empty()) {
                                launch_saguaro_prefetch_window(seq_id, dp, *dp.result, nullptr, nullptr);
                            }
                        }
                    }
                }
            }
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }
    }
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    if (spec == nullptr || seq_id < 0 || (size_t) seq_id >= spec->impl_last.size()) {
        return;
    }

    const int32_t n_drafted = spec->last_draft_len[(size_t) seq_id];
    const bool was_sag_hit  = ((size_t) seq_id < spec->saguaro_last_used.size()) && spec->saguaro_last_used[(size_t) seq_id];
    if (spec->saguaro_enabled && spec->saguaro) {
        if ((size_t) seq_id < spec->saguaro_last_verified_len.size()) {
            spec->saguaro_last_verified_len[(size_t) seq_id] = (int32_t) n_accepted;
        }
        if (n_drafted > 0) {
            llama_saguaro_observe_accept_source(spec->saguaro.get(), n_drafted, (int32_t) n_accepted, was_sag_hit);
        }
    }
    if (spec->spmoe_ctrl && n_drafted > 0) {
        const float obs_u = ((size_t) seq_id < spec->spmoe_last_hints.size() &&
                             spec->spmoe_last_hints[(size_t) seq_id].predicted_unique_experts > 0)
                ? (float) spec->spmoe_last_hints[(size_t) seq_id].predicted_unique_experts
                : 0.0f;
        llama_spmoe_observe_step(spec->spmoe_ctrl.get(), n_drafted, (int32_t) n_accepted, obs_u);
    }
    spec->last_draft_len[(size_t) seq_id] = 0;

    if ((size_t) seq_id < spec->saguaro_last_used.size() && spec->saguaro_last_used[(size_t) seq_id]) {
        spec->saguaro_last_used[(size_t) seq_id] = false;
        for (auto & impl_other : spec->impls) {
            impl_other->accept(seq_id, n_accepted, true);
        }
        return;
    }

    if ((size_t) seq_id < spec->jetspec_last_used.size() && spec->jetspec_last_used[(size_t) seq_id]) {
        spec->jetspec_last_used[(size_t) seq_id] = false;
        for (auto & impl_other : spec->impls) {
            impl_other->accept(seq_id, n_accepted, true);
        }
        return;
    }

    if (spec->tier0_last_used[(size_t) seq_id]) {
        if ((size_t) seq_id < spec->tier0_trees.size() && spec->tier0_trees[(size_t) seq_id]) {
            llama_suffix_tree_observe(
                    spec->tier0_trees[(size_t) seq_id].get(),
                    &spec->tier0_last_match[(size_t) seq_id],
                    (int32_t) n_accepted);
        }
        spec->tier0_last_used[(size_t) seq_id] = false;
        spec->tier0_last_pred[(size_t) seq_id] = false;
        for (auto & impl_other : spec->impls) {
            impl_other->accept(seq_id, n_accepted, true);
        }
        return;
    }

    common_speculative_impl * impl = spec->impl_last[seq_id];

    if (impl == nullptr) {
        GGML_ASSERT(n_accepted == 0);
        return;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }

    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str());
    }

    if (spec->saguaro_enabled && spec->saguaro) {
        llama_saguaro_stats st{};
        llama_saguaro_get_stats(spec->saguaro.get(), &st);
        SPC_INF("statistics %16s: mode=%s lookups=%" PRIu64 " hits=%" PRIu64 " misses=%" PRIu64 " fallbacks=%" PRIu64 " prefetch_done=%" PRIu64 " cancelled=%" PRIu64 " throttled=%" PRIu64 " breaker_trips=%" PRIu64 " cache=%u/%u\n",
                "saguaro-ssd",
                llama_saguaro_overlap_mode_name(st.resolved_mode),
                st.lookups, st.cache_hits, st.cache_misses, st.host_fallbacks,
                st.prefetch_completed, st.prefetch_cancelled,
                st.prefetch_throttled, st.circuit_breaker_trips,
                st.active_cache_entries, st.max_cache_entries);
    }
}


static common_speculative_state_zaya_diff * find_zaya_sf_impl(const common_speculative * spec) {
    if (!spec) {
        return nullptr;
    }
    for (const auto & impl : spec->impls) {
        if (impl && impl->type == COMMON_SPECULATIVE_TYPE_ZAYA_DIFF) {
            auto * z = static_cast<common_speculative_state_zaya_diff *>(impl.get());
            if (z->zdft && z->use_single_fwd) {
                return z;
            }
        }
    }
    return nullptr;
}

bool common_speculative_is_zaya_sf(const common_speculative * spec) {
    return find_zaya_sf_impl(spec) != nullptr;
}

llama_token common_speculative_zaya_sf_mask_token(const common_speculative * spec) {
    const auto * z = find_zaya_sf_impl(spec);
    return z ? (llama_token) z->mask_token : LLAMA_TOKEN_NULL;
}

int32_t common_speculative_zaya_sf_draft_len(const common_speculative * spec, int32_t n_draft_max) {
    const auto * z = find_zaya_sf_impl(spec);
    if (!z || n_draft_max <= 0) {
        return 0;
    }
    // Optimal Single-Forward draft count: up to 6 (canvas = min(2*K + 1, block_size) <= 13),
    // maximizing net tokens/sec across both code and prose without excess canvas batch overhead.
    int32_t k = std::min<int32_t>(n_draft_max, std::max<int32_t>(1, std::min<int32_t>(6, (z->block_size - 1) / 2)));
    const int32_t rb_max = llama_memory_spec_rollback_max(llama_get_memory(z->ctx_tgt));
    if (rb_max > 0) {
        k = std::min<int32_t>(k, rb_max);
    }
    if (z->use_adl && z->adl_has_obs && k > 1) {
        const int32_t adl_cap = std::clamp<int32_t>((int32_t) std::lround(z->adl_ema_acc + 1.5f), 1, k);
        k = std::min<int32_t>(k, adl_cap);
    }
    return k;
}

int32_t common_speculative_zaya_sf_canvas_len(const common_speculative * spec, int32_t n_draft) {
    const auto * z = find_zaya_sf_impl(spec);
    if (!z || n_draft <= 0) {
        return 0;
    }
    return std::min<int32_t>(z->block_size, 2 * n_draft + 1);
}

llama_tokens common_speculative_zaya_sf_draft_from_canvas(
        common_speculative * spec,
        const common_params_speculative & params,
        int32_t canvas_row0,
        int32_t n_canvas,
        int32_t n_accepted,
        llama_token id_last,
        int32_t n_draft,
        llama_seq_id seq_id) {
    auto * z = find_zaya_sf_impl(spec);
    if (!z) {
        return {};
    }
    if (seq_id >= 0 && (size_t) seq_id < spec->impl_last.size()) {
        spec->impl_last[(size_t) seq_id] = z;
    } else if (!spec->impl_last.empty()) {
        spec->impl_last[0] = z;
    }
    llama_tokens res;
    {
        common_time_meas tm(z->t_draft_us, !z->gen_perf);
        z->n_call_draft++;
        res = z->draft_from_canvas(params, canvas_row0, n_canvas, n_accepted, id_last, n_draft);
        if (!res.empty()) {
            z->n_gen_drafts++;
            z->n_gen_tokens += res.size();
        }
    }
    return res;
}

llama_zaya_sf_layout common_speculative_zaya_prepare_sf_batch(
        const common_speculative * spec,
        llama_batch              & batch,
        llama_token                id_last,
        const llama_tokens       & draft_tokens,
        int32_t                    fixed_n_draft,
        llama_pos                  n_past,
        llama_seq_id               seq_id) {
    llama_zaya_sf_layout layout{};
    auto * z = find_zaya_sf_impl(spec);
    if (!z || !z->use_single_fwd || fixed_n_draft <= 0) {
        return layout;
    }
    layout = llama_zaya_sf_plan(fixed_n_draft, z->block_size, (llama_token) z->mask_token, n_past);
    if (layout.total_tokens <= 0) {
        return llama_zaya_sf_layout{};
    }
    std::vector<llama_token> toks((size_t) layout.total_tokens);
    std::vector<llama_pos>   poss((size_t) layout.total_tokens);
    std::vector<int8_t>      lmask((size_t) layout.total_tokens);
    const int32_t built = llama_zaya_sf_build_batch(
            &layout,
            id_last,
            draft_tokens.empty() ? nullptr : draft_tokens.data(),
            (int32_t) draft_tokens.size(),
            toks.data(),
            poss.data(),
            lmask.data());
    if (built != layout.total_tokens) {
        return llama_zaya_sf_layout{};
    }
    common_batch_clear(batch);
    for (int32_t i = 0; i < layout.total_tokens; ++i) {
        common_batch_add(batch, toks[(size_t) i], poss[(size_t) i], { seq_id }, lmask[(size_t) i] != 0);
    }
    llama_set_zaya_single_forward(z->ctx_tgt, layout.n_verify);
    return layout;
}

llama_tokens common_speculative_zaya_single_forward(
        common_speculative              * spec,
        const common_params_speculative & params,
        int32_t                           n_verify,
        int32_t                           n_accepted,
        llama_token                       t_bonus,
        int32_t                           n_draft) {
    auto * z = find_zaya_sf_impl(spec);
    if (!z) {
        return {};
    }
    const int32_t n_raw    = llama_get_embeddings_raw_n_tokens(z->ctx_tgt);
    const int32_t n_canvas = std::max<int32_t>(0, n_raw - n_verify);
    return common_speculative_zaya_sf_draft_from_canvas(
            spec, params, n_verify, n_canvas, n_accepted, t_bonus, n_draft);
}

static common_speculative_state_tidar * find_tidar_impl(const common_speculative * spec) {
    if (!spec) {
        return nullptr;
    }
    for (const auto & impl : spec->impls) {
        if (impl->type == COMMON_SPECULATIVE_TYPE_TIDAR) {
            return static_cast<common_speculative_state_tidar *>(impl.get());
        }
    }
    return nullptr;
}

bool common_speculative_is_tidar(const common_speculative * spec) {
    return find_tidar_impl(spec) != nullptr;
}

llama_token common_speculative_tidar_mask_token(const common_speculative * spec) {
    auto * t = find_tidar_impl(spec);
    return t ? t->mask_tok : (llama_token) -1;
}

bool common_speculative_tidar_uses_slrh(const common_speculative * spec) {
    auto * t = find_tidar_impl(spec);
    return t != nullptr && t->use_slrh && spec->lowrank_head != nullptr;
}

int32_t common_speculative_tidar_draft_max(
        const common_speculative        * spec,
        const common_params_speculative & params,
        int32_t                           max_allowed) {
    auto * t = find_tidar_impl(spec);
    return t ? t->draft_max(params, max_allowed) : 0;
}

int32_t common_speculative_tidar_plan_blocks(
        const common_speculative                    * spec,
        const common_params_speculative             & params,
        int32_t                                       n_verify,
        int32_t                                       ctx_rem,
        std::vector<common_speculative_tidar_block> & out_blocks) {
    auto * t = find_tidar_impl(spec);
    return t ? t->plan_blocks(params, n_verify, ctx_rem, out_blocks) : 0;
}

llama_tokens common_speculative_tidar_extract_draft(
        common_speculative                                * spec,
        const common_params_speculative                   & params,
        int32_t                                             n_verify,
        int32_t                                             n_accepted,
        llama_token                                         t_bonus,
        const std::vector<common_speculative_tidar_block> & blocks,
        llama_seq_id                                        seq_id) {
    auto * t = find_tidar_impl(spec);
    if (!t) {
        return {};
    }
    llama_tokens res;
    {
        common_time_meas tm(t->t_draft_us, !t->gen_perf);
        res = t->extract_draft(params, spec->lowrank_head.get(), n_verify, n_accepted, t_bonus, blocks);
        t->n_call_draft++;
    }
    if (!res.empty()) {
        if (seq_id >= 0 && (size_t) seq_id < spec->impl_last.size()) {
            spec->impl_last[(size_t) seq_id] = t;
        } else if (!spec->impl_last.empty()) {
            spec->impl_last[0] = t;
        }
        t->n_gen_drafts++;
        t->n_gen_tokens += res.size();
    }
    return res;
}

static common_speculative_state_pearl * find_pearl_impl(const common_speculative * spec) {
    if (!spec) {
        return nullptr;
    }
    for (const auto & impl : spec->impls) {
        if (impl->type == COMMON_SPECULATIVE_TYPE_PEARL || impl->type == COMMON_SPECULATIVE_TYPE_SDHC) {
            return static_cast<common_speculative_state_pearl *>(impl.get());
        }
    }
    return nullptr;
}

bool common_speculative_is_pearl(const common_speculative * spec) {
    auto * p = find_pearl_impl(spec);
    return p != nullptr && p->engine != nullptr;
}

bool common_speculative_pearl_stats(const common_speculative * spec, llama_pearl_stats * out_stats) {
    auto * p = find_pearl_impl(spec);
    if (!p || !p->engine || !out_stats) {
        return false;
    }
    llama_pearl_get_stats(p->engine, out_stats);
    return true;
}

bool common_speculative_is_sdhc(const common_speculative * spec) {
    auto * p = find_pearl_impl(spec);
    return p != nullptr && p->sdhc_enabled && p->sdhc_pipe != nullptr;
}

bool common_speculative_sdhc_stats(const common_speculative * spec, llama_sdhc_stats * out_stats) {
    auto * p = find_pearl_impl(spec);
    if (!p || !p->sdhc_enabled || !p->sdhc_pipe || !out_stats) {
        return false;
    }
    std::lock_guard<std::mutex> lk(p->sdhc_mu);
    p->fill_sdhc_stats_locked(*out_stats);
    return true;
}

bool common_speculative_ecospec_prune_tree(
        const llama_ecospec_predictor           * pred,
        common_speculative_verify_tree          & tree,
        const std::vector<float>                & node_cum_prob,
        const common_params_speculative_ecospec & ecospec_params,
        int32_t                                   max_nodes,
        common_speculative_ecospec_prune_stats  * out_stats) {
    const int32_t n_cand = (int32_t) tree.tokens.size();
    if (!pred || n_cand < 2 || (int32_t) tree.parents.size() != n_cand || (int32_t) tree.depths.size() != n_cand) {
        return false;
    }
    if (tree.parents[0] != -1) {
        return false;
    }

    const int32_t cap = std::clamp<int32_t>(max_nodes, 2, n_cand);

    std::vector<int32_t> cand_tokens((size_t) n_cand);
    std::vector<float>   cand_cum_lp((size_t) n_cand, 0.0f);
    for (int32_t i = 0; i < n_cand; ++i) {
        cand_tokens[(size_t) i] = (int32_t) tree.tokens[(size_t) i];
        if (i == 0) {
            cand_cum_lp[0] = 0.0f;
        } else {
            const float p = ((size_t) i < node_cum_prob.size() && std::isfinite(node_cum_prob[(size_t) i]))
                    ? node_cum_prob[(size_t) i]
                    : 0.5f;
            cand_cum_lp[(size_t) i] = std::log(std::max(1e-7f, p));
        }
    }

    llama_ecospec_candidate_tree cand{};
    cand.n_candidates = n_cand;
    cand.token_ids    = cand_tokens.data();
    cand.parent_idx   = tree.parents.data();
    cand.logprobs     = nullptr;
    cand.cum_logprobs = cand_cum_lp.data();

    llama_ecospec_config cfg = llama_ecospec_config_default();
    cfg.enabled             = true;
    cfg.lambda              = std::max(0.0f, ecospec_params.lambda);
    cfg.max_nodes           = cap;
    cfg.max_depth           = 0;
    cfg.max_expert_budget   = std::max<int32_t>(0, ecospec_params.budget_experts);
    cfg.top_k               = std::max<int32_t>(1, ecospec_params.top_k);
    cfg.normalize_by_layers = true;

    std::vector<int32_t> sel_cand_idx((size_t) cap, -1);
    std::vector<int32_t> out_tok((size_t) cap, 0);
    std::vector<int32_t> out_par((size_t) cap, -1);
    std::vector<int32_t> out_pos((size_t) cap, 0);

    llama_ecospec_selected_tree sel{};
    sel.selected_cand_idx = sel_cand_idx.data();
    sel.out_token_ids     = out_tok.data();
    sel.out_parent_idx    = out_par.data();
    sel.out_positions     = out_pos.data();

    const int32_t n_sel = llama_ecospec_select_tree(pred, &cand, &cfg, &sel, cap);
    if (n_sel < 2) {
        return false;
    }

    if (out_stats) {
        out_stats->n_candidates                  = n_cand;
        out_stats->n_selected                    = n_sel;
        out_stats->avg_unique_experts_selected   = sel.avg_unique_experts_selected;
        out_stats->avg_unique_experts_baseline   = sel.avg_unique_experts_baseline;
        out_stats->total_unique_experts_selected = sel.total_unique_experts_selected;
        out_stats->total_unique_experts_baseline = sel.total_unique_experts_baseline;
        out_stats->expected_mass_selected        = sel.expected_mass_selected;
        out_stats->expected_mass_baseline        = sel.expected_mass_baseline;
    }

    // Recompute exact depths from remapped parents (strict topological order: out_par[0] == -1, 0 <= out_par[i] < i)
    std::vector<int32_t> dep((size_t) n_sel, 0);
    for (int32_t i = 1; i < n_sel; ++i) {
        const int32_t p = out_par[(size_t) i];
        dep[(size_t) i] = (p >= 0 && p < i) ? (dep[(size_t) p] + 1) : 1;
    }

    // Canonicalize into depth-major (BFS) order while preserving root=0 and parents[u] < u
    std::vector<int32_t> order((size_t) n_sel);
    for (int32_t i = 0; i < n_sel; ++i) {
        order[(size_t) i] = i;
    }
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        return dep[(size_t) a] < dep[(size_t) b];
    });

    std::vector<int32_t> old_to_new((size_t) n_sel, -1);
    for (int32_t ni = 0; ni < n_sel; ++ni) {
        old_to_new[(size_t) order[(size_t) ni]] = ni;
    }

    std::vector<llama_token> new_tok((size_t) n_sel);
    std::vector<int32_t>     new_par((size_t) n_sel, -1);
    std::vector<int32_t>     new_dep((size_t) n_sel, 0);
    for (int32_t ni = 0; ni < n_sel; ++ni) {
        const int32_t oi = order[(size_t) ni];
        new_tok[(size_t) ni] = (llama_token) out_tok[(size_t) oi];
        new_par[(size_t) ni] = (out_par[(size_t) oi] < 0) ? -1 : old_to_new[(size_t) out_par[(size_t) oi]];
        new_dep[(size_t) ni] = dep[(size_t) oi];
    }

    tree.tokens  = std::move(new_tok);
    tree.parents = std::move(new_par);
    tree.depths  = std::move(new_dep);
    return true;
}

static void judi_record_rejection(llama_judi_state & state, enum llama_judi_decision d) {
    state.n_rejected++;
    switch (d) {
        case LLAMA_JUDI_REJECT_ENTROPY: state.n_blocked_entropy++; break;
        case LLAMA_JUDI_REJECT_P_FLOOR: state.n_blocked_p_floor++; break;
        case LLAMA_JUDI_REJECT_KL:      state.n_blocked_kl++;      break;
        case LLAMA_JUDI_REJECT_BUDGET:  state.n_blocked_budget++;  break;
        case LLAMA_JUDI_REJECT_STREAK:  state.n_blocked_streak++;  break;
        case LLAMA_JUDI_REJECT_TV:      state.n_blocked_tv++;      break;
        default: break;
    }
}

llama_judi_config common_speculative_judi_resolve_config(
        const common_params_speculative_judi & params,
        float                                  eval_temp) {
    llama_judi_config cfg = llama_judi_config_default();
    if (params.enabled && params.relaxed_kl > 0.0f) {
        cfg.relaxed_kl    = params.relaxed_kl;
        cfg.entropy_min   = std::max(0.0f, params.min_entropy);
        cfg.p_floor       = std::clamp(params.p_floor, 0.0f, 1.0f);
        cfg.tv_max        = (params.tv_max > 0.0f && params.tv_max < 1.0f) ? params.tv_max : 0.0f;
        cfg.seq_kl_budget = (params.seq_kl_budget > 0.0f) ? params.seq_kl_budget : -1.0f;
        cfg.max_streak    = std::max<int32_t>(0, params.max_streak);
        cfg.eval_temp     = (eval_temp > 1e-6f) ? eval_temp : 1.0f;
        cfg.dist_top_k    = 0;
        return cfg;
    }

    // Fallback: honor LLAMA_JUDI_RELAXED_KL or LLAMA_SPEC_RELAXED_KL environment variables
    const llama_judi_config env_cfg = llama_judi_config_from_env();
    if (llama_judi_is_active(&env_cfg)) {
        cfg           = env_cfg;
        cfg.eval_temp = (eval_temp > 1e-6f) ? eval_temp : 1.0f;
        return cfg;
    }
    if (const char * env_kl = std::getenv("LLAMA_JUDI_RELAXED_KL")) {
        if (env_kl[0] != '\0') {
            char * end = nullptr;
            const float kl = std::strtof(env_kl, &end);
            if (end != env_kl && std::isfinite(kl) && kl > 0.0f) {
                cfg.relaxed_kl    = kl;
                cfg.entropy_min   = std::max(0.0f, params.min_entropy);
                cfg.p_floor       = std::clamp(params.p_floor, 0.0f, 1.0f);
                cfg.tv_max        = (params.tv_max > 0.0f && params.tv_max < 1.0f) ? params.tv_max : 0.0f;
                cfg.seq_kl_budget = (params.seq_kl_budget > 0.0f) ? params.seq_kl_budget : -1.0f;
                cfg.max_streak    = std::max<int32_t>(0, params.max_streak);
                cfg.eval_temp     = (eval_temp > 1e-6f) ? eval_temp : 1.0f;
                cfg.dist_top_k    = 0;
            }
        }
    }
    return cfg;
}

bool common_speculative_judi_verify_token(
        const float             * target_logits,
        int32_t                   n_vocab,
        llama_token               sampled_tok,
        llama_token               draft_tok,
        const llama_judi_config & cfg,
        llama_judi_state        & state,
        llama_judi_token_eval   * out_eval) {
    if (draft_tok == sampled_tok) {
        state.n_exact_accepted++;
        state.cur_streak = 0;
        if (out_eval) {
            *out_eval = llama_judi_token_eval{};
            out_eval->draft_token  = (int32_t) draft_tok;
            out_eval->argmax_token = (int32_t) sampled_tok;
            out_eval->decision     = LLAMA_JUDI_EXACT_ACCEPT;
            out_eval->accepted     = true;
        }
        return true;
    }

    if (!llama_judi_is_active(&cfg) || !target_logits || n_vocab <= 0) {
        state.cur_streak = 0;
        judi_record_rejection(state, LLAMA_JUDI_REJECT_OFF);
        if (out_eval) {
            *out_eval = llama_judi_token_eval{};
            out_eval->draft_token  = (int32_t) draft_tok;
            out_eval->argmax_token = (int32_t) sampled_tok;
            out_eval->decision     = LLAMA_JUDI_REJECT_OFF;
            out_eval->accepted     = false;
        }
        return false;
    }

    const llama_judi_token_eval ev = llama_judi_eval_token(
            target_logits, nullptr, n_vocab, (int32_t) draft_tok, state.cum_kl, state.cur_streak, &cfg);
    if (out_eval) {
        *out_eval = ev;
    }
    if (ev.accepted) {
        if (ev.decision == LLAMA_JUDI_EXACT_ACCEPT) {
            state.n_exact_accepted++;
            state.cur_streak = 0;
        } else {
            state.n_relaxed_accepted++;
            state.cum_kl += (double) ev.delta_kl;
            state.cur_streak++;
        }
        return true;
    }

    state.cur_streak = 0;
    judi_record_rejection(state, ev.decision);
    return false;
}

int32_t common_speculative_judi_select_tree_child(
        const common_speculative_verify_tree & tree,
        int32_t                                cur,
        const float                          * target_logits,
        int32_t                                n_vocab,
        const llama_judi_config              & cfg,
        llama_judi_state                     & state,
        llama_judi_token_eval                * out_eval) {
    if (!llama_judi_is_active(&cfg) || !target_logits || n_vocab <= 0 ||
        cur < 0 || (size_t) cur >= tree.tokens.size()) {
        state.cur_streak = 0;
        judi_record_rejection(state, LLAMA_JUDI_REJECT_OFF);
        return -1;
    }

    int32_t               best_c       = -1;
    float                 best_p       = -1.0f;
    llama_judi_token_eval best_ev{};
    bool                  had_child    = false;
    float                 best_rej_p   = -1.0f;
    llama_judi_token_eval best_rej_ev{};

    for (size_t c = (size_t) cur + 1; c < tree.tokens.size(); ++c) {
        if (tree.parents[c] != cur) {
            continue;
        }
        had_child = true;
        const llama_judi_token_eval ev = llama_judi_eval_token(
                target_logits, nullptr, n_vocab, (int32_t) tree.tokens[c], state.cum_kl, state.cur_streak, &cfg);
        if (ev.accepted) {
            if (ev.p_target_draft > best_p) {
                best_p  = ev.p_target_draft;
                best_c  = (int32_t) c;
                best_ev = ev;
            }
        } else if (ev.p_target_draft > best_rej_p) {
            best_rej_p  = ev.p_target_draft;
            best_rej_ev = ev;
        }
    }

    if (best_c >= 0) {
        if (out_eval) {
            *out_eval = best_ev;
        }
        if (best_ev.decision == LLAMA_JUDI_EXACT_ACCEPT) {
            state.n_exact_accepted++;
            state.cur_streak = 0;
        } else {
            state.n_relaxed_accepted++;
            state.cum_kl += (double) best_ev.delta_kl;
            state.cur_streak++;
        }
        return best_c;
    }

    state.cur_streak = 0;
    if (had_child) {
        judi_record_rejection(state, best_rej_ev.decision);
        if (out_eval) {
            *out_eval = best_rej_ev;
        }
    } else {
        judi_record_rejection(state, LLAMA_JUDI_REJECT_OFF);
    }
    return -1;
}

llama_lowrank_head * common_speculative_load_lowrank_head(const char * path) {
    if (!path || path[0] == '\0') {
        return nullptr;
    }
    llama_lowrank_head * head = llama_lowrank_head_load(path);
    if (!head) {
        SPC_WRN("failed to load EAGLE-4 SLRH low-rank head from '%s'\n", path);
        return nullptr;
    }
    const llama_lowrank_head_info info = llama_lowrank_head_get_info(head);
    const double weight_mib = (double) info.total_weight_bytes / (1024.0 * 1024.0);
    SPC_INF("loaded EAGLE-4 SLRH low-rank head '%s': vocab=%d, d_model=%d, rank=%d, U=%s, V=%s, weight=%.2f MiB, bw_reduction=%.1f%%\n",
            path,
            info.n_vocab,
            info.d_model,
            info.rank,
            llama_lowrank_dtype_name(info.u_dtype),
            llama_lowrank_dtype_name(info.v_dtype),
            weight_mib,
            100.0 * info.bandwidth_reduction_vs_f16);
    return head;
}

bool common_speculative_lowrank_head_project(
        const llama_lowrank_head * head,
        const float              * hidden,
        int32_t                    n_tokens,
        int32_t                    top_k,
        int32_t                  * out_ids,
        float                    * out_vals,
        float                    * out_logits_opt,
        int32_t                    n_threads) {
    if (!head || !hidden || n_tokens <= 0 || top_k <= 0 || !out_ids) {
        return false;
    }
    return llama_lowrank_head_topk_f32(
            head, hidden, n_tokens, top_k, out_ids, out_vals, out_logits_opt, n_threads);
}

const llama_lowrank_head * common_speculative_get_lowrank_head(const common_speculative * spec) {
    return spec ? spec->lowrank_head.get() : nullptr;
}

void common_speculative_seed_prediction(
        common_speculative * spec,
        llama_seq_id         seq_id,
        const llama_tokens & pred_tokens) {
    if (!spec || seq_id < 0 || (size_t) seq_id >= spec->tier0_trees.size() || !spec->tier0_trees[(size_t) seq_id]) {
        return;
    }
    llama_suffix_tree_clear_source(spec->tier0_trees[(size_t) seq_id].get(), LLAMA_SUFFIX_SRC_PREDICTION);
    if (!pred_tokens.empty()) {
        llama_suffix_tree_append(
                spec->tier0_trees[(size_t) seq_id].get(),
                LLAMA_SUFFIX_SRC_PREDICTION,
                pred_tokens.data(),
                pred_tokens.size());
    }
    if ((size_t) seq_id < spec->saguaro_scratch_trees.size() && spec->saguaro_scratch_trees[(size_t) seq_id]) {
        std::lock_guard<std::mutex> lk(spec->saguaro_cb_mu);
        llama_suffix_tree_clear_source(spec->saguaro_scratch_trees[(size_t) seq_id].get(), LLAMA_SUFFIX_SRC_PREDICTION);
        if (!pred_tokens.empty()) {
            llama_suffix_tree_append(
                    spec->saguaro_scratch_trees[(size_t) seq_id].get(),
                    LLAMA_SUFFIX_SRC_PREDICTION,
                    pred_tokens.data(),
                    pred_tokens.size());
        }
    }
}

void common_speculative_clear_prediction(common_speculative * spec, llama_seq_id seq_id) {
    if (!spec || seq_id < 0 || (size_t) seq_id >= spec->tier0_trees.size() || !spec->tier0_trees[(size_t) seq_id]) {
        return;
    }
    llama_suffix_tree_clear_source(spec->tier0_trees[(size_t) seq_id].get(), LLAMA_SUFFIX_SRC_PREDICTION);
    if ((size_t) seq_id < spec->saguaro_scratch_trees.size() && spec->saguaro_scratch_trees[(size_t) seq_id]) {
        std::lock_guard<std::mutex> lk(spec->saguaro_cb_mu);
        llama_suffix_tree_clear_source(spec->saguaro_scratch_trees[(size_t) seq_id].get(), LLAMA_SUFFIX_SRC_PREDICTION);
    }
}

void common_speculative_seed_cls_spans(
        common_speculative * spec,
        llama_seq_id         seq_id,
        const llama_tokens & cls_tokens) {
    if (!spec || seq_id < 0 || (size_t) seq_id >= spec->tier0_trees.size() || !spec->tier0_trees[(size_t) seq_id]) {
        return;
    }
    llama_suffix_tree_clear_source(spec->tier0_trees[(size_t) seq_id].get(), LLAMA_SUFFIX_SRC_REPO_CLS);
    if (!cls_tokens.empty()) {
        llama_suffix_tree_append(
                spec->tier0_trees[(size_t) seq_id].get(),
                LLAMA_SUFFIX_SRC_REPO_CLS,
                cls_tokens.data(),
                cls_tokens.size());
    }
    if ((size_t) seq_id < spec->saguaro_scratch_trees.size() && spec->saguaro_scratch_trees[(size_t) seq_id]) {
        std::lock_guard<std::mutex> lk(spec->saguaro_cb_mu);
        llama_suffix_tree_clear_source(spec->saguaro_scratch_trees[(size_t) seq_id].get(), LLAMA_SUFFIX_SRC_REPO_CLS);
        if (!cls_tokens.empty()) {
            llama_suffix_tree_append(
                    spec->saguaro_scratch_trees[(size_t) seq_id].get(),
                    LLAMA_SUFFIX_SRC_REPO_CLS,
                    cls_tokens.data(),
                    cls_tokens.size());
        }
    }
}

void common_speculative_append_history(
        common_speculative * spec,
        llama_seq_id         seq_id,
        const llama_tokens & hist_tokens) {
    if (!spec || hist_tokens.empty() || seq_id < 0 ||
        (size_t) seq_id >= spec->tier0_trees.size() || !spec->tier0_trees[(size_t) seq_id]) {
        return;
    }
    llama_suffix_tree_append(
            spec->tier0_trees[(size_t) seq_id].get(),
            LLAMA_SUFFIX_SRC_HISTORY,
            hist_tokens.data(),
            hist_tokens.size());
    if ((size_t) seq_id < spec->saguaro_scratch_trees.size() && spec->saguaro_scratch_trees[(size_t) seq_id]) {
        std::unique_lock<std::mutex> lk(spec->saguaro_cb_mu, std::try_to_lock);
        if (lk.owns_lock()) {
            llama_suffix_tree_append(
                    spec->saguaro_scratch_trees[(size_t) seq_id].get(),
                    LLAMA_SUFFIX_SRC_HISTORY,
                    hist_tokens.data(),
                    hist_tokens.size());
        }
    }
}

bool common_speculative_last_was_prediction(const common_speculative * spec, llama_seq_id seq_id) {
    if (!spec || seq_id < 0 || (size_t) seq_id >= spec->tier0_last_pred.size()) {
        return false;
    }
    return spec->tier0_last_pred[(size_t) seq_id];
}

bool common_speculative_last_was_suffix_tier0(const common_speculative * spec, llama_seq_id seq_id) {
    if (!spec || seq_id < 0 || (size_t) seq_id >= spec->tier0_last_used.size()) {
        return false;
    }
    return spec->tier0_last_used[(size_t) seq_id];
}

llama_suffix_tree * common_speculative_get_suffix_tree(common_speculative * spec, llama_seq_id seq_id) {
    if (!spec || seq_id < 0 || (size_t) seq_id >= spec->tier0_trees.size()) {
        return nullptr;
    }
    return spec->tier0_trees[(size_t) seq_id].get();
}

llama_spmoe_config common_speculative_spmoe_get_config(const common_speculative * spec) {
    if (!spec || !spec->spmoe_ctrl) {
        return llama_spmoe_config_from_env();
    }
    return llama_spmoe_get_config(spec->spmoe_ctrl.get());
}

llama_spmoe_decision common_speculative_spmoe_last_decision(
        const common_speculative * spec,
        llama_seq_id               seq_id) {
    llama_spmoe_decision empty{};
    if (!spec || seq_id < 0 || (size_t) seq_id >= spec->spmoe_last_dec.size()) {
        return empty;
    }
    return spec->spmoe_last_dec[(size_t) seq_id];
}

llama_spmoe_prefetch_hints common_speculative_spmoe_last_hints(
        const common_speculative * spec,
        llama_seq_id               seq_id) {
    llama_spmoe_prefetch_hints empty{};
    if (!spec || seq_id < 0 || (size_t) seq_id >= spec->spmoe_last_hints.size()) {
        return empty;
    }
    return spec->spmoe_last_hints[(size_t) seq_id];
}

bool common_speculative_spmoe_prefetch_hints(
        const common_speculative   * spec,
        int32_t                      current_layer,
        const llama_tokens         & draft_tokens,
        llama_spmoe_prefetch_hints * out_hints) {
    if (!spec || !spec->spmoe_ctrl || !spec->spmoe_pred || draft_tokens.empty()) {
        return false;
    }
    return llama_spmoe_compute_prefetch_hints(
            spec->spmoe_ctrl.get(),
            spec->spmoe_pred.get(),
            current_layer,
            draft_tokens.data(),
            (int32_t) draft_tokens.size(),
            out_hints);
}

// ============================================================================
// Saguaro Async Speculative Speculative Decoding (arXiv:2603.03251) Wiring
// ============================================================================

bool common_speculative_saguaro_is_enabled(const common_speculative * spec) {
    return spec != nullptr && spec->saguaro_enabled && spec->saguaro != nullptr;
}

bool common_speculative_saguaro_lookup(
        common_speculative             * spec,
        llama_seq_id                     seq_id,
        const llama_tokens             & prefix,
        int32_t                          verified_len,
        llama_token                      accepted_last_token,
        llama_tokens                   & out_tokens,
        common_speculative_verify_tree * out_tree) {
    (void) seq_id;
    out_tokens.clear();
    if (out_tree) {
        out_tree->clear();
    }
    if (!spec || !spec->saguaro_enabled || !spec->saguaro) {
        return false;
    }

    // Build full post-outcome prefix (prefix || accepted_last_token unless already terminated by it)
    // and query by hash(full_prefix) first with clean fallback to pre-verification (hash(prefix), vlen, tok).
    llama_tokens full_prefix;
    full_prefix.reserve(prefix.size() + 1u);
    full_prefix.assign(prefix.begin(), prefix.end());
    if (full_prefix.empty() || full_prefix.back() != accepted_last_token) {
        full_prefix.push_back(accepted_last_token);
    }
    const uint64_t pre_hash = prefix.empty() ? 0u : llama_saguaro_hash_prefix(prefix.data(), prefix.size());

    llama_saguaro_tree st{};
    if (!llama_saguaro_lookup_prefix(
            spec->saguaro.get(),
            full_prefix.data(),
            full_prefix.size(),
            pre_hash,
            verified_len,
            accepted_last_token,
            &st) ||
        st.n_nodes < 2) {
        return false;
    }

    // Extract spine tokens [1..n_nodes-1] following primary child chain from root 0.
    int32_t cur = 0;
    while (true) {
        int32_t next = -1;
        for (int32_t u = cur + 1; u < st.n_nodes; ++u) {
            if (st.parents[u] == cur) {
                next = u;
                break;
            }
        }
        if (next < 0) {
            break;
        }
        out_tokens.push_back(st.tokens[next]);
        cur = next;
    }

    if (out_tree) {
        out_tree->tokens.assign(st.tokens, st.tokens + st.n_nodes);
        out_tree->parents.assign(st.parents, st.parents + st.n_nodes);
        out_tree->depths.assign(st.depths, st.depths + st.n_nodes);
    }

    return !out_tokens.empty();
}

bool common_speculative_saguaro_prefetch_async(
        common_speculative                               * spec,
        llama_seq_id                                       seq_id,
        const llama_tokens                               & prefix,
        const llama_tokens                               & current_draft,
        const std::vector<std::vector<llama_token_data>> * draft_q) {
    if (!spec || !spec->saguaro_enabled || !spec->saguaro || prefix.empty()) {
        return false;
    }

    const uint64_t pre_hash = llama_saguaro_hash_prefix(prefix.data(), prefix.size());
    if (seq_id >= 0 && (size_t) seq_id < spec->saguaro_last_pre_hash.size()) {
        spec->saguaro_last_pre_hash[(size_t) seq_id] = pre_hash;
        spec->saguaro_active_seq.store((int32_t) seq_id, std::memory_order_relaxed);
    }

    std::vector<llama_saguaro_candidate_alt> alts;
    if (draft_q && !draft_q->empty()) {
        const size_t n_pos = std::min(draft_q->size(), current_draft.size());
        for (size_t pos = 0; pos < n_pos; ++pos) {
            const auto & cands = (*draft_q)[pos];
            for (size_t c = 0; c < std::min<size_t>(cands.size(), 3u); ++c) {
                if (cands[c].id == current_draft[pos]) {
                    continue;
                }
                llama_saguaro_candidate_alt alt{};
                alt.verified_len = (int32_t) pos;
                alt.token        = cands[c].id;
                alt.prob         = (cands[c].p > 0.0f) ? cands[c].p : 0.25f;
                alts.push_back(alt);
            }
        }
    } else if (!current_draft.empty() && seq_id >= 0 && (size_t) seq_id < spec->saguaro_scratch_trees.size() &&
               spec->saguaro_scratch_trees[(size_t) seq_id]) {
        // Predict likely bonus token after full draft acceptance (vlen = n_draft) using isolated scratch tree
        // so turn T+1 (prompt_T || draft || bonus) hits Saguaro in O(1).
        llama_tokens full_acc;
        full_acc.reserve(prefix.size() + current_draft.size());
        full_acc.assign(prefix.begin(), prefix.end());
        full_acc.insert(full_acc.end(), current_draft.begin(), current_draft.end());
        llama_suffix_match bm{};
        bool has_bonus = false;
        {
            std::lock_guard<std::mutex> lk(spec->saguaro_cb_mu);
            has_bonus = llama_suffix_tree_lookup(
                    spec->saguaro_scratch_trees[(size_t) seq_id].get(),
                    full_acc.data(), full_acc.size(), 1, &bm) && bm.n_draft > 0;
        }
        if (has_bonus) {
            llama_saguaro_candidate_alt alt{};
            alt.verified_len = (int32_t) current_draft.size();
            alt.token        = bm.draft_tokens[0];
            alt.prob         = 0.90f;
            alts.push_back(alt);
        }
    }

    return llama_saguaro_prefetch_async(
            spec->saguaro.get(),
            prefix.data(),
            (int32_t) prefix.size(),
            current_draft.empty() ? nullptr : current_draft.data(),
            (int32_t) current_draft.size(),
            alts.empty() ? nullptr : alts.data(),
            (int32_t) alts.size());
}

int32_t common_speculative_saguaro_seed_lattice_branches(
        common_speculative                             * spec,
        llama_seq_id                                     seq_id,
        int64_t                                          anchor_pos,
        const llama_tokens                             & prefix,
        const common_speculative_dflash2_lattice_block & blk0,
        int32_t                                          max_branches,
        float                                            cal_temp) {
    if (!spec || !spec->saguaro_enabled || !spec->saguaro || prefix.empty()) {
        return 0;
    }
    const size_t keep_n    = std::min<size_t>(prefix.size(), 64u);
    const size_t start_off = prefix.size() - keep_n;
    const uint64_t pre_hash = llama_saguaro_hash_prefix(prefix.data(), prefix.size());
    if (seq_id >= 0 && (size_t) seq_id < spec->saguaro_last_pre_hash.size()) {
        spec->saguaro_last_pre_hash[(size_t) seq_id] = pre_hash;
    }
    return common_speculative_impl_draft_dflash2::seed_lattice_branches_into_saguaro(
            blk0,
            spec->saguaro.get(),
            anchor_pos,
            prefix.data() + start_off,
            keep_n,
            prefix.size(),
            pre_hash,
            /*horizon=*/ blk0.n_block_tokens > 1 ? blk0.n_block_tokens - 1 : 0,
            max_branches,
            cal_temp);
}

bool common_speculative_saguaro_stats(
        const common_speculative * spec,
        llama_saguaro_stats * out_stats) {
    if (!spec || !spec->saguaro || !out_stats) {
        return false;
    }
    llama_saguaro_get_stats(spec->saguaro.get(), out_stats);
    return true;
}

// ============================================================================
// JetSpec++ Causal Parallel Tree Drafter (arXiv:2606.18394, 2610.19792) Wiring
// ============================================================================

bool common_speculative_attach_jetspec(
        common_speculative       * spec,
        llama_jetspec_model * model,
        bool                       take_ownership) {
    if (!spec) {
        return false;
    }
    if (spec->jetspec_owns && spec->jetspec_model && spec->jetspec_model != model) {
        llama_jetspec_destroy(spec->jetspec_model);
    }
    spec->jetspec_model = model;
    spec->jetspec_owns  = (model != nullptr) && take_ownership;
    for (auto & f : spec->jetspec_foresight) {
        f.clear();
    }
    std::fill(spec->jetspec_has_foresight.begin(), spec->jetspec_has_foresight.end(), false);
    return true;
}

bool common_speculative_has_jetspec(const common_speculative * spec) {
    return spec != nullptr && spec->jetspec_model != nullptr;
}

bool common_speculative_jetspec_draft_tree(
        common_speculative             * spec,
        llama_seq_id                     seq_id,
        llama_token                      id_last,
        const float                    * hidden_in,
        bool                             is_prefused,
        int32_t                          max_nodes,
        common_speculative_verify_tree & out_tree,
        std::vector<float>             * out_cum_probs,
        float                          * out_unref_entropy,
        float                          * out_ref_entropy) {
    out_tree.clear();
    if (out_cum_probs) {
        out_cum_probs->clear();
    }
    if (!spec || !spec->jetspec_model || !hidden_in || seq_id < 0 ||
        (size_t) seq_id >= spec->jetspec_foresight.size()) {
        return false;
    }

    llama_jetspec_config jcfg{};
    if (!llama_jetspec_get_config(spec->jetspec_model, &jcfg)) {
        return false;
    }

    const float * prev_fore = (spec->jetspec_has_foresight[(size_t) seq_id] &&
                               (int32_t) spec->jetspec_foresight[(size_t) seq_id].size() == jcfg.d_draft)
        ? spec->jetspec_foresight[(size_t) seq_id].data()
        : nullptr;

    std::vector<float> next_fore((size_t) jcfg.d_draft, 0.0f);
    llama_jetspec_tree jtree{};
    if (!llama_jetspec_draft_tree(
            spec->jetspec_model, id_last, hidden_in, is_prefused,
            prev_fore, max_nodes, &jtree, next_fore.data())) {
        return false;
    }

    spec->jetspec_foresight[(size_t) seq_id]     = std::move(next_fore);
    spec->jetspec_has_foresight[(size_t) seq_id] = jcfg.enable_foresight;

    out_tree.tokens.assign(jtree.tokens, jtree.tokens + jtree.n_nodes);
    out_tree.parents.assign(jtree.parents, jtree.parents + jtree.n_nodes);
    out_tree.depths.assign(jtree.depths, jtree.depths + jtree.n_nodes);
    if (out_cum_probs) {
        out_cum_probs->assign(jtree.cum_probs, jtree.cum_probs + jtree.n_nodes);
    }
    if (out_unref_entropy) {
        *out_unref_entropy = jtree.unrefined_entropy;
    }
    if (out_ref_entropy) {
        *out_ref_entropy = jtree.refined_entropy;
    }
    return true;
}

bool common_speculative_jetspec_draft_tree_from_embd(
        common_speculative             * spec,
        llama_seq_id                     seq_id,
        llama_token                      id_last,
        const float                    * hidden_in,
        int32_t                          hidden_dim,
        int32_t                          max_nodes,
        common_speculative_verify_tree & out_tree,
        std::vector<float>             * out_cum_probs,
        float                          * out_unref_entropy,
        float                          * out_ref_entropy) {
    out_tree.clear();
    if (out_cum_probs) {
        out_cum_probs->clear();
    }
    if (!spec || !spec->jetspec_model || !hidden_in || hidden_dim <= 0) {
        return false;
    }
    llama_jetspec_config jcfg{};
    if (!llama_jetspec_get_config(spec->jetspec_model, &jcfg)) {
        return false;
    }
    const int32_t n_raw_concat = jcfg.n_fusion_layers * jcfg.d_tgt;
    if (hidden_dim == n_raw_concat) {
        return common_speculative_jetspec_draft_tree(
                spec, seq_id, id_last, hidden_in, /*is_prefused=*/ false, max_nodes,
                out_tree, out_cum_probs, out_unref_entropy, out_ref_entropy);
    }
    if (hidden_dim == jcfg.d_draft) {
        return common_speculative_jetspec_draft_tree(
                spec, seq_id, id_last, hidden_in, /*is_prefused=*/ true, max_nodes,
                out_tree, out_cum_probs, out_unref_entropy, out_ref_entropy);
    }
    if (hidden_dim == jcfg.d_tgt && jcfg.n_fusion_layers > 0 && n_raw_concat == jcfg.n_fusion_layers * hidden_dim) {
        std::vector<float> tiled((size_t) n_raw_concat);
        for (int32_t l = 0; l < jcfg.n_fusion_layers; ++l) {
            std::memcpy(tiled.data() + (size_t) l * (size_t) hidden_dim,
                        hidden_in, (size_t) hidden_dim * sizeof(float));
        }
        return common_speculative_jetspec_draft_tree(
                spec, seq_id, id_last, tiled.data(), /*is_prefused=*/ false, max_nodes,
                out_tree, out_cum_probs, out_unref_entropy, out_ref_entropy);
    }
    return false;
}

bool common_speculative_jetspec_verify_tree_lossless(
        const common_speculative_verify_tree & tree,
        const float                          * target_logits_per_node,
        int32_t                                n_vocab,
        llama_tokens                         & out_accepted_tokens,
        std::vector<int32_t>                 * out_accepted_nodes) {
    out_accepted_tokens.clear();
    if (out_accepted_nodes) {
        out_accepted_nodes->clear();
    }
    if (tree.tokens.empty() || !target_logits_per_node || n_vocab <= 0 ||
        tree.tokens.size() != tree.parents.size() ||
        tree.tokens.size() > LLAMA_JETSPEC_MAX_TREE_NODES) {
        return false;
    }

    llama_jetspec_tree jtree{};
    jtree.n_nodes = (int32_t) tree.tokens.size();
    for (int32_t i = 0; i < jtree.n_nodes; ++i) {
        jtree.tokens[i]  = tree.tokens[(size_t) i];
        jtree.parents[i] = tree.parents[(size_t) i];
        jtree.depths[i]  = ((size_t) i < tree.depths.size()) ? tree.depths[(size_t) i] : 0;
    }

    llama_token acc_toks[LLAMA_JETSPEC_MAX_TREE_NODES];
    int32_t          acc_nodes[LLAMA_JETSPEC_MAX_TREE_NODES];
    const int32_t n_emit = llama_jetspec_verify_tree_lossless(
            &jtree, target_logits_per_node, n_vocab, acc_toks, acc_nodes,
            LLAMA_JETSPEC_MAX_TREE_NODES);
    if (n_emit <= 0) {
        return false;
    }

    out_accepted_tokens.assign(acc_toks, acc_toks + n_emit);
    if (out_accepted_nodes) {
        out_accepted_nodes->assign(acc_nodes, acc_nodes + n_emit);
    }
    return true;
}
