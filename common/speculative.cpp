#include "speculative.h"

#include "common.h"
#include "ggml.h"
#include "llama.h"
#include "llama-mtp.h"
#include "llama-eagle3.h"
#include "llama-medusa.h"
#include "llama-dflash.h"
#include "llama-deagle.h"
#include "llama-dsv4.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <map>
#include <set>
#include <thread>

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

const std::vector<enum common_speculative_type> common_speculative_types = {
    COMMON_SPECULATIVE_TYPE_NONE,
    COMMON_SPECULATIVE_TYPE_DRAFT,
    COMMON_SPECULATIVE_TYPE_EAGLE3,
    COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE,
    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K,
    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V,
    COMMON_SPECULATIVE_TYPE_NGRAM_MOD,
    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE,
    COMMON_SPECULATIVE_TYPE_MTP,
    COMMON_SPECULATIVE_TYPE_MEDUSA,
    COMMON_SPECULATIVE_TYPE_DFLASH,
    COMMON_SPECULATIVE_TYPE_DEAGLE,
    COMMON_SPECULATIVE_TYPE_DSPARK,
    COMMON_SPECULATIVE_TYPE_ZAYA_DIFF,
    COMMON_SPECULATIVE_TYPE_PEARL,
    COMMON_SPECULATIVE_TYPE_PEAGLE,
    COMMON_SPECULATIVE_TYPE_AUTO
};

const std::map<std::string, enum common_speculative_type> common_speculative_type_from_name_map = {
    {"none",           COMMON_SPECULATIVE_TYPE_NONE},
    {"auto",           COMMON_SPECULATIVE_TYPE_AUTO},
    {"draft",          COMMON_SPECULATIVE_TYPE_DRAFT},
    {"eagle3",         COMMON_SPECULATIVE_TYPE_EAGLE3},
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
    {"single_forward", COMMON_SPECULATIVE_TYPE_ZAYA_DIFF},
    {"pearl",          COMMON_SPECULATIVE_TYPE_PEARL},
    {"pearl_spec",     COMMON_SPECULATIVE_TYPE_PEARL},
    {"pearl-spec",     COMMON_SPECULATIVE_TYPE_PEARL},
    {"peagle",         COMMON_SPECULATIVE_TYPE_PEAGLE},
    {"p_eagle",        COMMON_SPECULATIVE_TYPE_PEAGLE},
    {"p-eagle",        COMMON_SPECULATIVE_TYPE_PEAGLE}
};

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

static bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const bool vocab_type_tgt = llama_vocab_type(vocab_tgt);
    LOG_DBG("%s: vocab_type tgt: %d\n", __func__, vocab_type_tgt);

    const bool vocab_type_dft = llama_vocab_type(vocab_dft);
    LOG_DBG("%s: vocab_type dft: %d\n", __func__, vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        LOG_DBG("%s: draft model vocab type must match target model to use speculation but ", __func__);
        LOG_DBG("vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (
        llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft) ||
        llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft)
    ) {
        LOG_DBG("%s: draft model special tokens must match target model to use speculation\n", __func__);
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            LOG_DBG("%s: draft model vocab must closely match target model to use speculation but ", __func__);
            LOG_DBG("target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                LOG_DBG("%s: draft model vocab must match target model to use speculation but ", __func__);
                LOG_DBG("token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_state
struct common_speculative_state {
    const enum common_speculative_type type;

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_state(enum common_speculative_type type) : type(type) {}

    virtual ~common_speculative_state() = default;

    virtual void begin(const llama_tokens & prompt) = 0;

    virtual void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) = 0;

    virtual void accept(uint16_t n_accepted) = 0;
};

struct common_speculative_state_draft : public common_speculative_state {
    llama_context * ctx_tgt; // only used for retokenizing from ctx_dft
    llama_context * ctx_dft;

    common_sampler * smpl;

    llama_batch  batch;
    llama_tokens prompt_dft;

    bool vocab_cmpt = true; // whether retokenization is needed
    std::unordered_map<std::string, std::string> vocab_map;

    common_speculative_state_draft(
            enum common_speculative_type type,
            llama_context * ctx_tgt,
            llama_context * ctx_dft,
            const std::vector<std::pair<std::string, std::string>> & replacements)
        : common_speculative_state(type)
        , ctx_tgt(ctx_tgt)
        , ctx_dft(ctx_dft)
    {
        batch = llama_batch_init(llama_n_batch(ctx_dft), 0, 1);
        smpl = nullptr;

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
        {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers = {
                COMMON_SAMPLER_TYPE_TOP_K,
            };

            smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        }

        vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        LOG_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            LOG_WRN("the target and draft vocabs are not compatible - tokens will be translated between the two\n");

            for (const auto & pair : replacements) {
                vocab_map[pair.first] = pair.second;
            }
        }
    }

    ~common_speculative_state_draft() override {
        llama_perf_context_print(ctx_dft);

        llama_free(ctx_dft);

        common_sampler_free(smpl);

        llama_batch_free(batch);
    }

    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {
        auto * spec = this;

        auto & batch      = spec->batch;
        auto & ctx_tgt    = spec->ctx_tgt;
        auto & ctx_dft    = spec->ctx_dft;
        auto & smpl       = spec->smpl;
        auto & prompt_dft = spec->prompt_dft;

        auto * mem_dft = llama_get_memory(ctx_dft);

        int reuse_i = 0;
        int reuse_n = 0;

        const int n_ctx = llama_n_ctx(ctx_dft) - params.n_max;

        llama_tokens prompt_cnv;
        if (!spec->vocab_cmpt) {
            std::string text;

            text = common_detokenize(ctx_tgt, prompt_tgt, true);
            text = replace_to_dft(text);

            LOG_DBG("%s: main->draft detokenized string: '%s'\n", __func__, text.c_str());

            prompt_cnv = common_tokenize(ctx_dft, text, false, true);

            // convert id_last to draft vocab. llama_detokenize is called directly to avoid an allocation
            const auto * model_tgt = llama_get_model(ctx_tgt);
            const auto * vocab_tgt = llama_model_get_vocab(model_tgt);

            int32_t n_chars = llama_detokenize(vocab_tgt, &id_last, 1, nullptr, 0, false, false);
            GGML_ASSERT(n_chars < 0 && "failed to detokenize id_last");

            text.resize(-n_chars);
            llama_detokenize(vocab_tgt, &id_last, 1, text.data(), text.size(), false, false);
            text = replace_to_dft(text);

            LOG_DBG("main->draft detokenized id_last(%d): '%s'\n", id_last, text.c_str());
            id_last = common_tokenize(ctx_dft, text, false, true)[0];
        }

        const llama_tokens & prompt_cur = spec->vocab_cmpt ? prompt_tgt : prompt_cnv;

        const int i_start = std::max<int>(0, (int) prompt_cur.size() - n_ctx);

        // reuse as much as possible from the old draft context
        // ideally, the draft context should be as big as the target context and we will always reuse the entire prompt
        for (int i = 0; i < (int) prompt_dft.size(); ++i) {
            int cur = 0;
            while (i_start + cur < (int) prompt_cur.size() &&
                    i       + cur < (int) prompt_dft.size() &&
                    prompt_cur[i_start + cur] == prompt_dft[i + cur]) {
                cur++;
            }

            if ((cur >= 256 || n_ctx >= (int) prompt_cur.size()) && cur > reuse_n) {
                reuse_i = i;
                reuse_n = cur;
            }
        }

        LOG_DBG("%s: reuse_i = %d, reuse_n = %d, prompt = %d\n", __func__, reuse_i, reuse_n, (int) prompt_dft.size());

        result.clear();
        result.reserve(params.n_max);

        if (reuse_n == 0) {
            llama_memory_clear(mem_dft, false);
            prompt_dft.clear();
        } else {
            // this happens when a previous draft has been discarded (for example, due to being too small), but the
            // target model agreed with it. in this case, we simply pass back the previous results to save compute
            if (reuse_i + reuse_n < (int) prompt_dft.size() && prompt_dft[reuse_i + reuse_n] == id_last) {
                for (int i = reuse_i + reuse_n + 1; i < (int) prompt_dft.size(); ++i) {
                    result.push_back(prompt_dft[i]);

                    if (params.n_max <= (int) result.size()) {
                        break;
                    }
                }

                return;
            }

            if (reuse_i > 0) {
                llama_memory_seq_rm (mem_dft, 0, 0, reuse_i);
                llama_memory_seq_add(mem_dft, 0, reuse_i, -1, -reuse_i);

                prompt_dft.erase(prompt_dft.begin(), prompt_dft.begin() + reuse_i);
            }

            if (reuse_n < (int) prompt_dft.size()) {
                llama_memory_seq_rm (mem_dft, 0, reuse_n, -1);
                prompt_dft.erase(prompt_dft.begin() + reuse_n, prompt_dft.end());
            }
        }

        // prepare a batch to evaluate any new tokens in the prompt
        common_batch_clear(batch);

        for (size_t i = i_start + reuse_n; i < prompt_cur.size(); ++i) {
            //LOG_DBG("i = %d, i_start = %d, reuse_n = %d, i - i_start = %d, id = %6d\n", i, i_start, reuse_n, i - i_start, prompt_cur[i]);
            common_batch_add(batch, prompt_cur[i], i - i_start, { 0 }, false);

            prompt_dft.push_back(prompt_cur[i]);
        }

        // we should rarely end-up here during normal decoding
        if (batch.n_tokens > 0) {
            //LOG_DBG("%s: draft prompt batch: %s\n", __func__, string_from(ctx, batch).c_str());

            llama_decode(ctx_dft, batch);
        }

        const llama_pos n_past = prompt_dft.size();

        LOG_DBG("%s: n_past = %d\n", __func__, n_past);

        common_batch_clear(batch);
        common_batch_add  (batch, id_last, n_past, { 0 }, true);

        prompt_dft.push_back(id_last);

        LOG_DBG("%s: draft prompt: %s\n", __func__, string_from(ctx_dft, prompt_dft).c_str());

        llama_decode(ctx_dft, batch);

        common_sampler_reset(smpl);

        // sample n_draft tokens from the draft model
        for (int i = 0; i < params.n_max; ++i) {
            common_batch_clear(batch);

            common_sampler_sample(smpl, ctx_dft, 0, true);

            const auto * cur_p = common_sampler_get_candidates(smpl, true);

            for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                LOG_DBG(" - draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                        k, i, cur_p->data[k].id, cur_p->data[k].p, common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
            }

            // add drafted token for each sequence
            const llama_token id = cur_p->data[0].id;

            common_sampler_accept(smpl, id, true);

            result.push_back(id);

            if (params.n_max <= (int) result.size()) {
                break;
            }

            // only collect very high-confidence draft tokens
            if (cur_p->data[0].p < params.p_min) {
                break;
            }

            common_batch_add(batch, id, n_past + i + 1, { 0 }, true);

            // evaluate the drafted tokens on the draft model
            llama_decode(ctx_dft, batch);

            prompt_dft.push_back(id);
        }

        if (!spec->vocab_cmpt) {
            std::string detokenized = common_detokenize(ctx_dft, result, true);
            detokenized = replace_to_tgt(detokenized);
            LOG_DBG("draft->main detokenized string: '%s'\n", detokenized.c_str());
            result = common_tokenize(ctx_tgt, detokenized, false, true);
            if (result.size() > (size_t)params.n_max) {
                result.resize(params.n_max);
            }
        }
    }

    void accept(uint16_t n_accepted) override {
        // noop
        GGML_UNUSED(n_accepted);
    }

    std::string replace_to_dft(const std::string & input) const {
        std::string result = input;

        for (const auto & pair : this->vocab_map) {
            size_t pos = result.find(pair.first);
            while (pos != std::string::npos) {
                result.replace(pos, pair.first.length(), pair.second);
                pos = result.find(pair.first, pos + pair.second.length());
            }
        }

        return result;
    }

    std::string replace_to_tgt(const std::string & input) const {
        std::string result = input;

        for (const auto & pair : this->vocab_map) {
            size_t pos = result.find(pair.second);
            while (pos != std::string::npos) {
                result.replace(pos, pair.second.length(), pair.first);
                pos = result.find(pair.second, pos + pair.first.length());
            }
        }

        return result;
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
        const int beam_width = (params.p_split <= 0.0f || params.p_split >= 1.0f)
                                ? 1 : std::max(1, (int)(1.0f / params.p_split));
        const int branch_width = (beam_width <= 1) ? 1 : std::min(4, beam_width);

        // Multi-step fast path: p_split < 0 → unrolled graph, all steps in one GPU call
        if (params.p_split < 0.0f) {
            float * all_logits = llama_eagle3_eval_multistep(
                selected, features.data(), id_last, 0 /*dummy_token*/, params.n_max);
            if (!all_logits) { return; }

            for (int i = 0; i < params.n_max; i++) {
                float * step_logits = all_logits + (size_t)i * n_vocab;
                float max_logit;
                llama_token t_next = argmax_logit(step_logits, n_vocab, max_logit);

                if (params.p_min > 0.0f && i > 0) {
                    float p_top = softmax_top1(step_logits, n_vocab, max_logit);
                    if (p_top < params.p_min) { break; }
                }
                result.push_back(t_next);
            }
            return;
        }

        // Greedy fast path: beam_width == 1 → identical to original linear chain
        if (beam_width <= 1) {
            result.push_back(best_t0);
            llama_token t = best_t0;

            for (int i = 1; i < params.n_max; ++i) {
                float * logits = llama_eagle3_eval(selected, nullptr, t);
                if (!logits) {
                    break;
                }

                float max_logit;
                llama_token t_next = argmax_logit(logits, n_vocab, max_logit);

                if (params.p_min > 0.0f) {
                    float p_top = softmax_top1(logits, n_vocab, max_logit);
                    if (p_top < params.p_min) {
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
            for (int step = 1; step < params.n_max; step++) {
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

                    if (params.p_min > 0.0f && p_top < params.p_min) {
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

        while (level_start < level_end && (int)nodes.size() < params.n_max) {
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
                    if (prob < params.p_split) {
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
                                  std::min(beam_width, params.n_max - (int)nodes.size()));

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

        for (int i = 0; i < params.n_max; ++i) {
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
            if (params.p_min > 0.0f && i > 0) {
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
        LOG_INF("%s: MTP head: %zu window restarts\n", __func__, n_resets);
        llama_free(ctx_dft);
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
        if (P == 0 || n_out <= 0 || params.n_max <= 0) {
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

        result.push_back(argmax_last(nullptr));

        // chained drafts: the head on its own block output
        for (int i = 1; i < params.n_max; ++i) {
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
            const int d = argmax_last(&p_top);
            if (p_top < params.p_min) {
                break;
            }
            result.push_back(d);
        }
        if (params.n_max > 1) {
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
            for (int32_t i = 0; in_seq && i < params.n_max && (size_t) (P + 1 + i) < seq.size(); ++i) {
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

        for (int i = 0; i < params.n_max && i < n_heads; ++i) {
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
            if (params.p_min > 0.0f && i > 0) {
                float sum_exp = 0.0f;
                for (int v = 0; v < n_vocab; ++v) {
                    sum_exp += expf(logits[v] - max_logit);
                }
                float p_top = 1.0f / sum_exp;
                if (p_top < params.p_min) break;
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
        const int32_t n_out = llama_zaya_draft_step(zdft, h_block.data(), avail, id_last, avail, params.p_min, result.data());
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

        int32_t n_draft = std::min<int32_t>(params.n_max, block_size - 1);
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
                    n_out = llama_zaya_draft_step(zdft, h_block.data(), n_draft, id_last, n_draft, params.p_min, result.data());
                }
            }
        }

        if (n_out == 0) {
            // Fast zero-backbone GPU Markov rollout from h_last
            n_out = llama_zaya_draft_step(zdft, h, 1, id_last, n_draft, params.p_min, result.data());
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
                    params.p_min, params.n_min, walked.data());

            const int32_t n_take = std::min(n_walked, (int32_t) params.n_max);
            for (int32_t i = 0; i < n_take; i++) {
                result.push_back((llama_token) walked[i]);
            }
            GGML_UNUSED(prompt_tgt);
            return;
        }

        // Greedy decode: skip position 0 (anchor prediction), use positions 1..block_size-1
        // SGLang does: draft_hidden[:, 1:, :] — position 0 is the anchor, its output is discarded.
        const int draft_start = 1;
        const int draft_count = std::min(block_size - 1, (int)params.n_max);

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
        const int draft_count = std::min(block_size - 1, (int)params.n_max);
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
            if (params.p_min > 0.0f && pos > 1) {
                float sum_exp = 0.0f;
                for (int v = 0; v < n_vocab; v++) {
                    sum_exp += expf(pos_logits[v] - max_logit);
                }
                float p_top = 1.0f / sum_exp;
                if (p_top < params.p_min) break;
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
        const int32_t k_cap = std::min<int32_t>(params.n_max, 16);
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
        if (P == 0 || params.n_max <= 0) {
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
        int k = std::min<int>(block, params.n_max);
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

struct common_speculative_state_ngram_simple : public common_speculative_state {
    common_ngram_simple_config config;

    common_speculative_state_ngram_simple(
            enum common_speculative_type type,
            common_ngram_simple_config config)
        : common_speculative_state(type), config(config) {}

    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {

        result = common_ngram_simple_draft(config, prompt_tgt, id_last);
        GGML_UNUSED(params);
    }

    void accept(uint16_t n_accepted) override {
        // noop
        GGML_UNUSED(n_accepted);
    }
};

struct common_speculative_state_ngram_map_k : public common_speculative_state {
    // draft ngram map for speculative decoding without draft model
    common_ngram_map map;

    common_speculative_state_ngram_map_k(
            enum common_speculative_type type,
            common_ngram_map map)
        : common_speculative_state(type), map(std::move(map)) {}

    void begin(const llama_tokens & prompt) override {
        common_ngram_map_begin(map, prompt);
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {
        common_ngram_map_draft(map, prompt_tgt, id_last, result);
        GGML_UNUSED(params);
    }

    void accept(uint16_t n_accepted) override {
        common_ngram_map_accept(map, n_accepted);
    }
};

struct common_speculative_state_ngram_mod : public common_speculative_state {
    common_ngram_mod & mod;

    // the last position in the prompt that was added to the ngram container
    size_t i_last = 0;

    // length of the last drafted n‑gram (number of tokens returned by draft)
    size_t n_draft_last = 0;

    // consecutive accept rounds with low acceptance fraction (< 0.5)
    int n_low = 0;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    common_speculative_state_ngram_mod(enum common_speculative_type type, common_ngram_mod & mod)
        : common_speculative_state(type), mod(mod), verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));
    }

    void begin(const llama_tokens & prompt) override {
        i_last = 0;

        n_draft_last = 0;

        const size_t n = mod.get_n();

        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        LOG_INF("%s: ngram_mod occupancy = %zu/%zu (%.2f)\n", __func__, mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            LOG_WRN("%s: ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", __func__, f, f_thold);

            mod.reset();
        }
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {
        GGML_UNUSED(params);

        n_draft_last = 0;

        const size_t cur_len = prompt_tgt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (i_last + 32 < cur_len) {
            for (size_t i = i_last; i < cur_len - n; ++i) {
                mod.add(prompt_tgt.data() + i);
            }

            i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt_tgt[cur_len - n + 1 + i];
        }
        result[n - 1] = id_last;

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

        // store length of drafted n‑gram for later acceptance analysis
        n_draft_last = result.size();
    }

    void accept(uint16_t n_accepted) override {
        if (verbose) {
            LOG_INF("%s: accepted %d tokens from %zu drafted tokens\n", __func__, n_accepted, n_draft_last);
        }

        // compute acceptance fraction if we have a recorded draft length
        if (n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)n_draft_last;
            if (f_acc < 0.5) {
                n_low++;
                if (n_low >= 3) {
                    LOG_WRN("%s: low acceptance streak (%d) – resetting ngram_mod\n", __func__, n_low);

                    mod.reset();
                    n_low = 0;
                }
            } else {
                n_low = 0;
            }
        }
    }
};

struct common_speculative_state_ngram_cache : public common_speculative_state {
    uint16_t n_draft;
    bool save_dynamic;
    bool save_static;

    common_ngram_cache ngram_cache_context;
    common_ngram_cache ngram_cache_dynamic;
    common_ngram_cache ngram_cache_static;

    size_t cache_size = 0; // number of tokens in n-gram cache

    common_speculative_state_ngram_cache(
            const enum common_speculative_type type,
            const std::string & path_static,
            const std::string & path_dynamic,
            uint16_t            n_draft,
            bool                save_dynamic,
            bool                save_static)
        : common_speculative_state(type)
        , n_draft(n_draft)
        , save_dynamic(save_dynamic)
        , save_static(save_static)
    {
        if (!path_static.empty()) {
            try {
                ngram_cache_static = common_ngram_cache_load(path_static);
            } catch (...) {
                LOG_ERR("failed to open static lookup cache: %s", path_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!path_dynamic.empty()) {
            try {
                ngram_cache_dynamic = common_ngram_cache_load(path_dynamic);
            } catch (...) {
                LOG_ERR("failed to open dynamic lookup cache: %s", path_dynamic.c_str());
                GGML_ABORT("Couldn't read dynamic lookup cache");
            }
        }
    }

    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) override {
        GGML_UNUSED(params);

        if (cache_size < prompt_tgt.size() + 1) {
            llama_tokens tokens_new;
            tokens_new.reserve(prompt_tgt.size() + 1 - cache_size);
            for (size_t j = cache_size; j < prompt_tgt.size(); ++j) {
                tokens_new.push_back(prompt_tgt[j]);
            }
            tokens_new.push_back(id_last); // add the last token

            // Update context ngram cache with new prompt_tgt:
            common_ngram_cache_update(ngram_cache_context, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    tokens_new, tokens_new.size(), false);
            cache_size = prompt_tgt.size() + 1;
        }

        llama_tokens inp;
        inp.reserve(prompt_tgt.size() + 1);
        for (size_t j = 0; j < prompt_tgt.size(); ++j) {
            inp.push_back(prompt_tgt[j]);
        }
        inp.push_back(id_last);

        result.push_back(id_last);

        common_ngram_cache_draft(inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                ngram_cache_context,
                ngram_cache_dynamic,
                ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    void accept(uint16_t n_accepted) override {
        // TODO: noop
        GGML_UNUSED(n_accepted);
    }
};

// ---------------------------------------------------------------------------
// PEARL Async Draft-Verify Overlap Speculative State (Liu et al. ICLR 2025/2026)
// ---------------------------------------------------------------------------
struct common_speculative_state_pearl : public common_speculative_state {
    llama_context                         * ctx_tgt = nullptr;
    std::unique_ptr<common_speculative_state>    inner;
    llama_pearl_engine                    * engine  = nullptr;
    common_params_speculative                    bg_params;
    int32_t                                      last_n_drafted        = 0;
    bool                                         async_overlap_enabled = false;
    bool                                         has_predicted_tail    = false;
    llama_token                             last_predicted_tail   = 0;

    // Only independent-context drafters (separate ctx_dft or pure-CPU n-gram drafters)
    // may execute on the background worker thread concurrently with target verification.
    // Drafters that touch ctx_tgt (peagle, zaya_diff, eagle3, dflash, mtp, etc.) must
    // run synchronously on the caller thread.
    static bool is_async_safe_inner(const common_speculative_state * st) {
        if (!st) {
            return false;
        }
        switch (st->type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT:
                return static_cast<const common_speculative_state_draft *>(st)->vocab_cmpt;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                return true;
            default:
                return false;
        }
    }

    static int32_t pearl_bg_draft_cb(
            const llama_token * prefix_tokens,
            int32_t                  n_prefix,
            int32_t                  n_past,
            int32_t                  n_draft,
            llama_token       * out_tokens,
            float                  * out_probs,
            const void             * cancel_token,
            void                   * user_data) {
        GGML_UNUSED(n_past);
        GGML_UNUSED(out_probs);
        auto * self = static_cast<common_speculative_state_pearl *>(user_data);
        if (!self || !self->inner || !self->async_overlap_enabled || !prefix_tokens || n_prefix <= 0 || n_draft <= 0) {
            return 0;
        }
        if (llama_pearl_is_cancelled(cancel_token)) {
            return 0;
        }
        common_params_speculative p = self->bg_params;
        p.n_max = n_draft;
        llama_tokens prompt_pref;
        if (n_prefix > 1) {
            prompt_pref.assign(prefix_tokens, prefix_tokens + (n_prefix - 1));
        }
        const llama_token anchor = prefix_tokens[n_prefix - 1];
        llama_tokens drafted;
        self->inner->draft(p, prompt_pref, anchor, drafted);
        if (llama_pearl_is_cancelled(cancel_token)) {
            return 0;
        }
        const int32_t k = std::min<int32_t>((int32_t) drafted.size(), n_draft);
        for (int32_t i = 0; i < k; ++i) {
            out_tokens[i] = drafted[(size_t) i];
        }
        return k;
    }

    common_speculative_state_pearl(
            enum common_speculative_type              type,
            llama_context                      * ctx_tgt,
            std::unique_ptr<common_speculative_state> inner_drafter,
            const common_params_speculative         & params)
        : common_speculative_state(type)
        , ctx_tgt(ctx_tgt)
        , inner(std::move(inner_drafter))
        , bg_params(params) {
        const auto * model = llama_get_model(ctx_tgt);
        const auto * vocab = llama_model_get_vocab(model);
        const int32_t n_vocab = std::max<int32_t>(1, llama_vocab_n_tokens(vocab));
        async_overlap_enabled = is_async_safe_inner(inner.get());
        if (inner && !async_overlap_enabled) {
            LOG_WRN("%s: PEARL inner drafter '%s' uses target context ctx_tgt; disabling async background worker overlap and running synchronously\n",
                    __func__, common_speculative_type_to_str(inner->type).c_str());
        }
        llama_pearl_config cfg = llama_pearl_config_default(n_vocab);
        cfg.gamma_max      = std::max<int32_t>(cfg.gamma_min, std::min<int32_t>(12, params.n_max > 0 ? params.n_max : 12));
        cfg.gamma_init     = std::clamp<int32_t>(4, cfg.gamma_min, cfg.gamma_max);
        cfg.enable_overlap = async_overlap_enabled;
        engine = llama_pearl_create(
                &cfg,
                async_overlap_enabled ? &common_speculative_state_pearl::pearl_bg_draft_cb : nullptr,
                nullptr,
                nullptr,
                this);
    }

    ~common_speculative_state_pearl() override {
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
        if (engine) {
            llama_pearl_reset(engine);
        }
        if (inner) {
            inner->begin(prompt);
        }
        last_n_drafted      = 0;
        has_predicted_tail  = false;
        last_predicted_tail = 0;
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens         & prompt_tgt,
            llama_token                  id_last,
            llama_tokens               & result) override {
        result.clear();
        if (!engine || !inner) {
            return;
        }
        const int32_t n_past = (int32_t) prompt_tgt.size();
        const int32_t gamma  = std::clamp<int32_t>(
                llama_pearl_get_gamma(engine), 1, std::max<int32_t>(1, params.n_max));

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
            common_params_speculative p = params;
            p.n_max = gamma;
            inner->draft(p, prompt_tgt, id_last, result);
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
                    llama_pearl_get_gamma(engine), 1, std::max<int32_t>(1, params.n_max));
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
            inner->accept(n_accepted);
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
        block_size = std::clamp<int32_t>(params.n_max > 0 ? params.n_max : 8, 1, 16);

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
        cfg.p_min = params.p_min > 0.0f ? params.p_min : 0.0f;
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
        const int32_t n_req = std::min<int32_t>(block_size, std::max<int32_t>(1, params.n_max));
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
    std::vector<std::unique_ptr<common_speculative_state>> impls; // list of implementations to use and their states
    common_speculative_state * curr_impl = nullptr; // current implementation in use (for stats)
};

static common_ngram_map get_common_ngram_map(const common_speculative_config & config) {
    uint16_t size_key   = config.params.ngram_size_n;
    uint16_t size_value = config.params.ngram_size_m;
    bool     key_only   = (config.type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
    uint16_t min_hits   = config.params.ngram_min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static common_speculative_state_ngram_cache create_state_ngram_cache(
        const std::string & path_static, const std::string & path_dynamic,
        const common_speculative_config & config) {
    uint16_t n_draft = 8; // TODO get from config?

    // TODO bool param in common/common.h to set save_static/save_dynamic?
    bool save_static = false;
    bool save_dynamic = false;

    common_speculative_state_ngram_cache state(config.type, path_static, path_dynamic, n_draft, save_static, save_dynamic);

    return state;
}

std::string common_speculative_type_name_str() {
    std::string result;
    for (size_t i = 0; i < common_speculative_types.size(); i++) {
        if (i > 0) {
            result += ", ";
        }
        result += common_speculative_type_to_str(common_speculative_types[i]);
    }
    return result;
}

std::string common_speculative_type_to_str(enum common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:          return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT:         return "draft";
        case COMMON_SPECULATIVE_TYPE_EAGLE3:        return "eagle3";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:  return "ngram_simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:   return "ngram_map_k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: return "ngram_map_k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:     return "ngram_mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:   return "ngram_cache";
        case COMMON_SPECULATIVE_TYPE_MTP:           return "mtp";
        case COMMON_SPECULATIVE_TYPE_DFLASH:        return "dflash";
        case COMMON_SPECULATIVE_TYPE_DEAGLE:       return "deagle";
        case COMMON_SPECULATIVE_TYPE_DSPARK:        return "dspark";
        case COMMON_SPECULATIVE_TYPE_ZAYA_DIFF:     return "zaya_diff";
        case COMMON_SPECULATIVE_TYPE_PEARL:         return "pearl";
        case COMMON_SPECULATIVE_TYPE_PEAGLE:        return "peagle";
        case COMMON_SPECULATIVE_TYPE_AUTO:          return "auto";
        default:                                    return "unknown";
    }
}

enum common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

bool common_speculative_is_compat(llama_context * ctx_tgt) {
    auto * mem = llama_get_memory(ctx_tgt);
    if (mem == nullptr) {
        return false;
    }

    bool res = true;

    llama_memory_clear(mem, true);

    // eval 2 tokens to check if the context is compatible
    std::vector<llama_token> tmp;
    tmp.push_back(0);
    tmp.push_back(0);

    int ret = llama_decode(ctx_tgt, llama_batch_get_one(tmp.data(), tmp.size()));
    if (ret != 0) {
        LOG_ERR("%s: llama_decode() failed: %d\n", __func__, ret);
        res = false;
        goto done;
    }

    // try to remove the last tokens
    if (!llama_memory_seq_rm(mem, 0, 1, -1)) {
        // seq_rm failed — check if checkpoint-based rollback is available (recurrent/hybrid models)
        if (!llama_memory_supports_checkpoint(mem)) {
            LOG_WRN("%s: the target context does not support partial sequence removal or checkpoint rollback\n", __func__);
            res = false;
            goto done;
        }
        LOG_INF("%s: using checkpoint-based rollback for speculative decoding\n", __func__);
    }

done:
    llama_memory_clear(mem, true);
    llama_synchronize(ctx_tgt);

    return res;
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(
        common_params_speculative & params,
        llama_context             * ctx_tgt,
        int32_t                          seq_id) {
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx_dft_guard(nullptr, &llama_free);
    llama_context * ctx_dft = nullptr;
    // DSpark: --model-draft is the stage-only GGUF; the draft is a llama_dsv4_draft on the host, not a context.
    // PEAGLE and ZAYA_DIFF do not consume a separate draft llama_context.
    if (params.model_dft &&
        params.type != COMMON_SPECULATIVE_TYPE_DSPARK &&
        params.type != COMMON_SPECULATIVE_TYPE_PEAGLE &&
        params.type != COMMON_SPECULATIVE_TYPE_ZAYA_DIFF) {
        ctx_dft = llama_init_from_model(params.model_dft, params.cparams_dft);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s", "failed to create draft context\n");
            return nullptr;
        }
        ctx_dft_guard.reset(ctx_dft);

        // Apply LoRA adapters to draft context
        for (const auto & la : params.lora_adapters_dft) {
            if (la.ptr) {
                llama_set_adapter_lora(ctx_dft, la.ptr, la.scale);
                LOG_INF("%s: applied draft LoRA adapter '%s' (scale=%.2f)\n", __func__, la.path.c_str(), la.scale);
            }
        }
    }

    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        bool has_draft = !params.mparams_dft.path.empty();
        bool has_draft_eagle3 = !params.eagle3_model_paths.empty() ||
                                 params.type == COMMON_SPECULATIVE_TYPE_EAGLE3;

        bool has_ngram_cache   = (params.type == COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);
        bool has_ngram_simple  = (params.type == COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        bool has_ngram_map_k   = (params.type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        bool has_ngram_map_k4v = (params.type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
        bool has_ngram_mod     = (params.type == COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        bool has_mtp           = (params.type == COMMON_SPECULATIVE_TYPE_MTP);
        bool has_medusa        = !params.medusa_model_path.empty() ||
                                  (params.type == COMMON_SPECULATIVE_TYPE_MEDUSA);
        bool has_dflash        = !params.dflash_model_path.empty() ||
                                  (params.type == COMMON_SPECULATIVE_TYPE_DFLASH);
        bool has_deagle        = !params.deagle_model_path.empty() ||
                                  (params.type == COMMON_SPECULATIVE_TYPE_DEAGLE);
        bool has_dspark        = (params.type == COMMON_SPECULATIVE_TYPE_DSPARK);
        bool has_zaya_diff     = (params.type == COMMON_SPECULATIVE_TYPE_ZAYA_DIFF) ||
                                 (params.type == COMMON_SPECULATIVE_TYPE_AUTO &&
                                  llama_model_has_zaya_diff_heads(llama_get_model(ctx_tgt)));
        bool has_pearl         = (params.type == COMMON_SPECULATIVE_TYPE_PEARL);
        bool has_peagle        = (params.type == COMMON_SPECULATIVE_TYPE_PEAGLE);

        // In a more complex implementation we could use the same implementation but with different parameters.
        // This was initially used in PR-18471 but removed to simplify the code.
        if (has_ngram_simple) {
            // This implementation can guess a lot of tokens without any draft model.
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, params));
        }
        if (has_ngram_map_k) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K, params));
        }
        if (has_ngram_map_k4v) {
            // This implementation can guess tokens with high acceptance rate but is more expensive.
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, params));
        }
        if (has_ngram_mod) {
            // shared instance for all speculative decoding contexts
            if (!params.ngram_mod) {
                params.ngram_mod = std::make_shared<common_ngram_mod>(params.ngram_size_n, 4*1024*1024);

                LOG_INF("%s: initialized ngram_mod with n=%d, size=%zu (%.3f MB)\n", __func__,
                        params.ngram_size_n, params.ngram_mod->size(),
                        (float)(params.ngram_mod->size_bytes())/1024/1024);

                if (params.ngram_size_n < 16) {
                    LOG_WRN("%s: ngram_mod n=%d is too small - poor quality is possible, see: https://github.com/ggml-org/llama.cpp/pull/19164\n", __func__, params.ngram_size_n);
                }
            }

            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, params));
        }
        if (has_ngram_cache) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, params));
        }
        if (has_draft && !has_mtp && !has_dspark && !has_pearl && !has_peagle) {
            // with --spec-type mtp the draft model is the MTP head (an MTP-only GGUF), see common_speculative_state_mtp_head
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT, params));
        }
        if (has_draft_eagle3 && !has_peagle && !has_pearl) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_EAGLE3, params));
        }
        if (has_mtp) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_MTP, params));
        }
        if (has_medusa && !has_peagle && !has_pearl) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_MEDUSA, params));
        }
        if (has_dflash && !has_peagle && !has_pearl) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DFLASH, params));
        }
        if (has_deagle && !has_peagle && !has_pearl) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DEAGLE, params));
        }
        if (has_dspark) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DSPARK, params));
        }
        if (has_zaya_diff && !has_pearl) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_ZAYA_DIFF, params));
        }
        if (has_pearl) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_PEARL, params));
        }
        if (has_peagle) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_PEAGLE, params));
        }
    }

    std::vector<std::unique_ptr<common_speculative_state>> impls = {};

    for (const common_speculative_config & config : configs) {
        LOG_DBG("%s: adding implementation %s\n", __func__, common_speculative_type_to_str(config.type).c_str());
        if (config.type == COMMON_SPECULATIVE_TYPE_PEARL) {
            std::unique_ptr<common_speculative_state> inner;
            if (ctx_dft) {
                inner = std::make_unique<common_speculative_state_draft>(
                        COMMON_SPECULATIVE_TYPE_DRAFT, ctx_tgt, ctx_dft_guard.release(), params.replacements);
                ctx_dft = nullptr;
            } else if (!params.eagle3_model_paths.empty() || !params.dflash_model_path.empty()) {
                inner = std::make_unique<common_speculative_state_peagle>(
                        COMMON_SPECULATIVE_TYPE_PEAGLE, ctx_tgt, params);
            } else if (llama_model_has_zaya_diff_heads(llama_get_model(ctx_tgt))) {
                inner = std::make_unique<common_speculative_state_zaya_diff>(
                        COMMON_SPECULATIVE_TYPE_ZAYA_DIFF, ctx_tgt, seq_id);
            } else {
                common_ngram_simple_config ncfg{ params.ngram_size_n, params.ngram_size_m };
                inner = std::make_unique<common_speculative_state_ngram_simple>(
                        COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, ncfg);
            }
            impls.push_back(std::make_unique<common_speculative_state_pearl>(
                    config.type, ctx_tgt, std::move(inner), params));
            continue;
        }
        if (config.type == COMMON_SPECULATIVE_TYPE_PEAGLE) {
            impls.push_back(std::make_unique<common_speculative_state_peagle>(
                    config.type, ctx_tgt, params));
            continue;
        }
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT: {
                impls.push_back(std::make_unique<common_speculative_state_draft>(config.type,
                    /* .ctx_tgt      = */ ctx_tgt,
                    /* .ctx_dft      = */ ctx_dft_guard.release(),
                    /* .replacements = */ params.replacements
                ));
                ctx_dft = nullptr;
                break;
            }
            case COMMON_SPECULATIVE_TYPE_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_state_eagle3>(
                    config.type, ctx_tgt, params.eagle3_model_paths, params.eagle3_cascade_p));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_MTP: {
                if (ctx_dft) {
                    // --spec-type mtp + --model-draft: the draft must be a glm-dsa MTP-only GGUF, anything else would be fed
                    // the target hidden state it cannot use and produce useless drafts
                    if (!llama_model_is_mtp_only(params.model_dft)) {
                        char desc[256] = {0};
                        llama_model_desc(params.model_dft, desc, sizeof(desc));
                        LOG_ERR("%s: --spec-type mtp with --model-draft '%s' (%s): expected an MTP-only GGUF (glm-dsa, or the qwen4exp head) "
                                "(convert_hf_to_gguf.py --mtp-only), got a model that is not one\n",
                                __func__, params.mparams_dft.path.c_str(), desc);
                        return nullptr;
                    }
                    impls.push_back(std::make_unique<common_speculative_state_mtp_head>(config.type, ctx_tgt, ctx_dft_guard.release()));
                    ctx_dft = nullptr; // owned by the state
                } else {
                    impls.push_back(std::make_unique<common_speculative_state_mtp>(config.type, ctx_tgt));
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_MEDUSA: {
                impls.push_back(std::make_unique<common_speculative_state_medusa>(
                    config.type, ctx_tgt, params.medusa_model_path));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DFLASH: {
                impls.push_back(std::make_unique<common_speculative_state_dflash>(
                    config.type, ctx_tgt, params.dflash_model_path, params.dflash_n_steps));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DSPARK: {
                // the stages come from --model-draft (the stage-only GGUF: rank 0 only under TP, the production layout) or, without it, from the main GGUF itself
                const llama_model * model = params.model_dft ? params.model_dft : llama_get_model(ctx_tgt);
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
                impls.push_back(std::make_unique<common_speculative_state_dspark>(config.type, ctx_tgt, h, seq_id));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_ZAYA_DIFF: {
                if (!llama_model_has_zaya_diff_heads(llama_get_model(ctx_tgt))) {
                    LOG_ERR("%s: --spec-type zaya_diff requires a ZAYA model with diff_output weights\n", __func__);
                    return nullptr;
                }
                impls.push_back(std::make_unique<common_speculative_state_zaya_diff>(config.type, ctx_tgt, seq_id));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DEAGLE: {
                impls.push_back(std::make_unique<common_speculative_state_deagle>(
                    config.type, ctx_tgt, params.deagle_model_path));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram      = */ ngram_size_key,
                    /* .size_mgram      = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_state_ngram_simple>(
                    /* .type            = */ config.type,
                    /* .state           = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(std::make_unique<common_speculative_state_ngram_map_k>(
                    (config.type),
                    get_common_ngram_map(config)
                ));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                GGML_ASSERT(config.params.ngram_mod);
                impls.push_back(std::make_unique<common_speculative_state_ngram_mod>(config.type, *config.params.ngram_mod));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                auto state = create_state_ngram_cache(
                        params.lookup_cache_static, params.lookup_cache_dynamic, config);
                impls.push_back(std::make_unique<common_speculative_state_ngram_cache>(state));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        LOG_WRN("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    auto * result = new common_speculative {
        /* .impls = */ std::move(impls)
    };

    return result;
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

void common_speculative_begin(common_speculative * spec, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(prompt);
        impl->n_call_begin++;
    }
}

llama_tokens common_speculative_draft(
        common_speculative * spec,
        const common_params_speculative & params,
        const llama_tokens & prompt_tgt, // specified in target model vocab
        llama_token id_last) {
    llama_tokens result;

    spec->curr_impl = nullptr; // reset current implementation

    for (auto & impl : spec->impls) {
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(params, prompt_tgt, id_last, result);
            impl->n_call_draft++;
        }

        if (!result.empty()) {
            LOG_DBG("%s: called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n", __func__,
                    common_speculative_type_to_str(impl.get()->type).c_str(), prompt_tgt.size(),
                    impl.get()->n_call_draft, result.size());

            spec->curr_impl = impl.get(); // set current implementation for stats
            impl->n_gen_drafts++;
            impl->n_gen_tokens += result.size();

            break; // We have a draft, so break out of the loop and return it.
        }
    }

    return result;
}

void common_speculative_accept(common_speculative * spec, uint16_t n_accepted) {
    if (spec == nullptr) {
        return;
    }

    common_speculative_state * impl = spec->curr_impl;

    if (n_accepted == 0) {
        if (impl != nullptr && (impl->type == COMMON_SPECULATIVE_TYPE_PEARL ||
                                impl->type == COMMON_SPECULATIVE_TYPE_ZAYA_DIFF)) {
            common_time_meas tm(impl->t_accept_us, !impl->gen_perf);
            impl->accept(0);
            impl->n_call_accept++;
        }
        return;
    }

    GGML_ASSERT(impl);

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);
        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(n_accepted);
        impl->n_call_accept++;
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

        LOG_INF("statistics %s: #calls(b,g,a) = %zu %zu %zu, #gen drafts = %zu, #acc drafts = %zu, #gen tokens = %zu, #acc tokens = %zu%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_perf.c_str());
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
        int32_t n_draft) {
    auto * z = find_zaya_sf_impl(spec);
    if (!z) {
        return {};
    }
    spec->curr_impl = z;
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

static common_speculative_state_pearl * find_pearl_impl(const common_speculative * spec) {
    if (!spec) {
        return nullptr;
    }
    for (const auto & impl : spec->impls) {
        if (impl->type == COMMON_SPECULATIVE_TYPE_PEARL) {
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
