#pragma once

#include "llama.h"

#include "common.h"

#include <string>
#include <vector>

// common_sampler extends llama_sampler with additional functionality:
//
//  - grammar support
//  - custom sampler logic based on the parameters
//  - history of the last accepted tokens
//  - performance metrics
//
// This goal is to have a common implementation of the sampling logic shared across the examples.
// For example, depending on the temperature, the sampling chain can be very simple (greedy) or more
// complex (top-k, top-p, etc).
//
// Another example is related to the grammar. In general, the grammar constraints applied on the full
// vocabulary can be very taxing. To improve performance, the grammar can be applied only to the sampled
// token in order to verify if it fits the grammar. And only if the token doesn't fit the grammar, the
// grammar constraints are applied to the full vocabulary and the token is resampled.
//
// The common_sampler also maintains a container with the last accepted tokens. In the future, this can
// be moved into the core llama library.
//
// For convenience, the common_sampler also maintains a container with the current candidate tokens.
// This can be used to access the probabilities of the rest of the non-sampled tokens.
//
// TODO: measure grammar performance
//

struct common_sampler;

// llama_sampler API overloads

// note: can mutate params in some cases
struct common_sampler * common_sampler_init(
        const struct llama_model * model,
        struct common_params_sampling & params);

void common_sampler_free(struct common_sampler * gsmpl);

// if is_generated is true, the token is accepted by the sampling chain, the reasoning budget sampler, and the grammar sampler
void                    common_sampler_accept(struct common_sampler * gsmpl, llama_token token, bool is_generated);
void                    common_sampler_reset (struct common_sampler * gsmpl);
struct common_sampler * common_sampler_clone (struct common_sampler * gsmpl);
void                    common_sampler_copy  (const struct common_sampler * src, struct common_sampler * dst);

// arguments can be nullptr to skip printing
void common_perf_print(const struct llama_context * ctx, const struct common_sampler * gsmpl);

// get the underlying llama_sampler_chain
struct llama_sampler * common_sampler_get(const struct common_sampler * gsmpl);

// returns true if backend sampling remained enabled after common_sampler_init compatibility checks
bool common_sampler_is_backend_sampling(const struct common_sampler * gsmpl);

// extended sampling implementation:
//
// - set logits
// - apply the configured sampler chain
// - check if the token fits the grammar (if any)
// - if not: resample by first applying the grammar constraints and then sampling again (slower path)
//
// if grammar_first is true, the grammar is applied before the samplers (slower)
// useful in cases where all the resulting candidates (not just the sampled one) must fit the grammar
//
llama_token common_sampler_sample(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, bool grammar_first = false);

// generalized version of common_sampler_sample
//
// will cross-reference the sampled tokens with a batch of draft tokens and accept those that match
// if the sampler disagrees at some point, we stop and return the accepted tokens up to now
//
//      common_sampler_sample_n(gsmpl, ctx, { idx }, {});
//
// is equivalent to
//
//      common_sampler_sample(gsmpl, ctx, idx);
//      common_sampler_accept(gsmpl, token, true);
//
// requires: idxs.size() == draft.size() + 1
//
// returns at least 1 token, up to idxs.size()
//
std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first = false);

// as above, but verifies by rejection sampling; draft_q holds the draft's candidates per token
std::vector<llama_token> common_sampler_sample_and_accept_n_rejection(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, bool grammar_first = false);

// assume idxs == [ 0, 1, 2, ..., draft.size() ]
std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const llama_tokens & draft, bool grammar_first = false);

struct common_fly_verifier;

// returns true if the sampler has an active grammar or reasoning-budget constraint
bool common_sampler_has_grammar(const struct common_sampler * gsmpl);

// FLy (ICLR 2026, arXiv:2511.22972) entropy-gated linear speculative verification with
// deferred confirmation rollback and arXiv:2610.23818 length-inflation guard.
std::vector<llama_token> common_sampler_sample_and_accept_n_fly(
        struct common_sampler  * gsmpl,
        struct llama_context   * ctx,
        const std::vector<int> & idxs,
        const llama_tokens     & draft,
        common_fly_verifier    * fly,
        float                    eval_temp     = 1.0f,
        bool                     grammar_first = false);

std::vector<llama_token> common_sampler_sample_and_accept_n_fly(
        struct common_sampler * gsmpl,
        struct llama_context  * ctx,
        const llama_tokens    & draft,
        common_fly_verifier   * fly,
        float                   eval_temp     = 1.0f,
        bool                    grammar_first = false);

uint32_t common_sampler_get_seed(const struct common_sampler * gsmpl);

// force the reasoning budget sampler (if any) to begin forcing its end sequence now.
bool common_sampler_reasoning_budget_force(struct common_sampler * gsmpl);

// helpers

// access the internal list of current candidate tokens
// if do_sort == true, the candidates are guaranteed to be sorted afterwards (in descending order of probability)
// the .sorted flag of the result indicates whether the returned candidates are sorted
llama_token_data_array * common_sampler_get_candidates(struct common_sampler * gsmpl, bool do_sort);

// get the last accepted token
llama_token common_sampler_last(const struct common_sampler * gsmpl);

// print the sampler chain into a string
std::string common_sampler_print(const struct common_sampler * gsmpl);

// get a string representation of the last accepted tokens
std::string common_sampler_prev_str(common_sampler * gsmpl, llama_context * ctx, int n);

char        common_sampler_type_to_chr(enum common_sampler_type cnstr);
std::string common_sampler_type_to_str(enum common_sampler_type cnstr);

std::vector<enum common_sampler_type> common_sampler_types_from_names(const std::vector<std::string> & names);
std::vector<enum common_sampler_type> common_sampler_types_from_chars(const std::string & chars);

// add the strings that are a single token in the vocab to the preserved tokens
void common_sampling_add_preserved_tokens(common_params_sampling & sampling, const llama_vocab * vocab, const std::vector<std::string> & tokens);

// add grammar triggers, a trigger word that is a single token becomes a token trigger and must be a preserved token
void common_sampling_add_grammar_triggers(common_params_sampling & sampling, const llama_vocab * vocab, std::vector<common_grammar_trigger> triggers);

llama_sampler * llama_sampler_init_llg(const llama_vocab * vocab,
                const char * grammar_kind, const char * grammar_data);

// Self-contained deterministic JSON-schema / structured-output PDA sampler from explicit vocab pieces
// (works identically with or without LLAMA_USE_LLGUIDANCE).
llama_sampler * llama_sampler_init_llg_from_pieces(
                const std::vector<std::string> & vocab_pieces,
                llama_token                      eos_token,
                const char                     * grammar_kind,
                const char                     * grammar_data);

bool                     common_llg_jump_forward_enabled();
bool                     llama_sampler_is_llg(const llama_sampler * smpl);
std::vector<llama_token> llama_sampler_llg_compute_ff_tokens(llama_sampler * smpl, size_t max_tokens = 64);
bool                     llama_sampler_llg_rollback(llama_sampler * smpl, size_t num_tokens);

// Jump-Forward + Speculative Rollback controls on common_sampler
void                     common_sampler_set_jump_forward(
                                struct common_sampler * gsmpl,
                                bool                    enabled,
                                const std::string     & json_schema = "");
bool                     common_sampler_is_jump_forward_enabled(const struct common_sampler * gsmpl);
void                     common_sampler_set_rollback_enabled(struct common_sampler * gsmpl, bool enabled);
bool                     common_sampler_is_rollback_enabled(const struct common_sampler * gsmpl);
size_t                   common_sampler_rollback_history_size(const struct common_sampler * gsmpl);
void                     common_sampler_apply_grammar(struct common_sampler * gsmpl, llama_token_data_array * cur_p);
std::vector<llama_token> common_sampler_compute_ff_tokens(struct common_sampler * gsmpl, size_t max_tokens = 64);
bool                     common_sampler_rollback(struct common_sampler * gsmpl, size_t n_tokens);
void                     common_sampler_restore_non_grammar(const struct common_sampler * src, struct common_sampler * dst);

// DeepConf + Self-Certainty confidence tracker (arXiv:2508.15260, 2502.18581):
// Zero-perturbation observer sampler placed at the front of the sampler chain.
struct llama_confidence_stats {
    bool    active          = false;
    int32_t n_tokens        = 0;
    float   last_token_conf = 0.0f;
    float   group_conf      = 0.0f;
    float   min_group_conf  = 0.0f;
    float   mean_conf       = 0.0f;
    float   self_certainty  = 0.0f;
    float   prune_threshold = 0.0f;
    bool    should_prune    = false;
};

llama_sampler * llama_sampler_init_confidence(
        int32_t topk            = 20,
        int32_t window          = 512,
        float   prune_threshold = 0.0f);

void                   llama_sampler_confidence_set_threshold(llama_sampler * smpl, float threshold);
llama_confidence_stats llama_sampler_confidence_get_stats(const llama_sampler * smpl);
llama_confidence_stats common_sampler_get_confidence_stats(const struct common_sampler * gsmpl);
void                   common_sampler_set_confidence_threshold(struct common_sampler * gsmpl, float threshold);
float                  llama_deepconf_calibrate_threshold(const std::vector<float> & warmup_min_confs, float eta_keep_pct);

// Training-free <think> overthinking-marker logit penalty sampler (Lotfi et al., 2026).
// Subtracts `penalty` from logits of reasoning-branch marker tokens only while inside <think>...</think>.
llama_sampler * llama_sampler_init_think_branch_penalty(
        const llama_vocab * vocab,
        float penalty,
        const std::vector<std::string> & markers = {});

// Variant built from explicit token-piece strings (indexed by token id), useful for standalone testing without a GGUF vocab.
llama_sampler * llama_sampler_init_think_branch_penalty_from_pieces(
        const std::vector<std::string> & vocab_pieces,
        float penalty,
        const std::vector<std::string> & markers = {});

void llama_sampler_think_branch_penalty_set_in_think(llama_sampler * smpl, bool in_think);
bool llama_sampler_think_branch_penalty_get_in_think(const llama_sampler * smpl);

// Token-count budget sampler for reasoning blocks: after `budget` tokens inside <think>...</think>,
// masks all other logits to force the closing think token (e.g. `</think>`).
llama_sampler * llama_sampler_init_reasoning_budget(
        const llama_vocab * vocab,
        int32_t budget);

// Variant built from explicit token-piece strings (indexed by token id), useful for standalone testing without a GGUF vocab.
llama_sampler * llama_sampler_init_reasoning_budget_from_pieces(
        const std::vector<std::string> & vocab_pieces,
        int32_t budget);

void llama_sampler_reasoning_budget_set_in_think(llama_sampler * smpl, bool in_think);
bool llama_sampler_reasoning_budget_get_in_think(const llama_sampler * smpl);

// Set initial/current in-think state on any think-aware samplers attached to `gsmpl`.
void common_sampler_set_in_think(struct common_sampler * gsmpl, bool in_think);

struct common_sampler_deleter {
    void operator()(common_sampler * s) { common_sampler_free(s); }
};

typedef std::unique_ptr<common_sampler, common_sampler_deleter> common_sampler_ptr;
