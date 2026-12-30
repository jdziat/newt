#pragma once

#include "llama.h"
#include "llama-ecospec.h"
#include "llama-judi-verify.h"
#include "llama-lowrank-head.h"
#include "llama-pearl-spec.h"
#include "llama-saguaro.h"
#include "llama-jetspec.h"
#include "llama-suffix-tree.h"
#include "common.h"

#include <cstdint>
#include <vector>

struct common_speculative;

// comma separated list the provided types
std::string common_speculative_type_name_str(const std::vector<enum common_speculative_type> & types);

// comma separated list of all types
const char * common_speculative_all_types_str();

// parse user provided types
std::vector<enum common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names);

// infer the spec types from the GGUF metadata of a draft model; empty if unknown
std::vector<enum common_speculative_type> common_speculative_types_from_gguf(const std::string & path);

// convert string to type
enum common_speculative_type common_speculative_type_from_name(const std::string & name);

// convert type to string
std::string common_speculative_type_to_str(enum common_speculative_type type);

// check if the llama_context is compatible for speculative decoding
// note: clears the memory of the context
bool common_speculative_is_compat(llama_context * ctx_tgt);

// return the max number of draft tokens based on the speculative parameters
int32_t common_speculative_n_max(const common_params_speculative * spec);

// return the max number of draft tokens from the initialized implementations
int32_t common_speculative_n_max(const common_speculative * spec);

// validate and resolve the unconditional synthetic acceptance rates
std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max);

// return the conditional synthetic acceptance probabilities
const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec);

common_params common_base_params_to_speculative(const common_params & params);

struct common_speculative_output_limits {
    int32_t total;
    int32_t per_seq;
};

// return the output limits needed for speculative decoding
common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft);

// return true if the target and draft models have compatible vocabs
bool common_speculative_are_compatible(const llama_model * model_tgt, const llama_model * model_dft);

common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq);

void common_speculative_free(common_speculative * spec);

struct common_speculative_verify_tree {
    std::vector<llama_token> tokens;  // [N]: tokens[0] = root (id_last), tokens[1..N-1] = drafted tree nodes
    std::vector<int32_t>     parents; // [N]: parents[0] = -1, 0 <= parents[u] < u
    std::vector<int32_t>     depths;  // [N]: depths[0] = 0, depths[u] = depths[parents[u]] + 1

    void clear() {
        tokens.clear();
        parents.clear();
        depths.clear();
    }

    bool empty() const {
        return tokens.size() <= 1;
    }
};

struct common_speculative_draft_params {
    // this flag is used to chain the drafts through all the available implementations
    // after the first successful draft from an implementation, we set it
    //   to false to prevent further drafts for that sequence
    // at the end of the draft() call, all drafting flags will be reset to false
    bool drafting = false;

    // overrides individual configurations (-1 disabled)
    // can be used to constraint the max draft based on the remaining context size
    int32_t n_max = -1;

    llama_pos   pos0;
    llama_token id_last;

    // TODO: remove in the future by keeping track of the prompt from the _begin() call and the consecutive accept calls
    const llama_tokens * prompt;

    // the generated draft from the last _draft() call
    llama_tokens * result;

    // candidate distribution per drafted token; set it to make draft-simple, draft-mtp and draft-dflash2 sample
    std::vector<std::vector<llama_token_data>> * result_q = nullptr;

    // optional tree output (for single-sequence DDTree verification on DFlash2)
    common_speculative_verify_tree * result_tree = nullptr;

    // the target's temp and seed, read only when the drafter samples probabilistically
    float    temp = 1.0f;
    uint32_t seed = LLAMA_DEFAULT_SEED;
};

common_speculative_draft_params & common_speculative_get_draft_params(common_speculative * spec, llama_seq_id seq_id);

// optionally call once at the beginning of a new generation
void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt);

// process the batch and update the internal state of the speculative context
bool common_speculative_process(common_speculative * spec, const common_batch & batch);

// inject only specific accepted target batch rows (at their committed positions) into the draft context
bool common_speculative_process_rows(
        common_speculative           * spec,
        llama_seq_id                   seq_id,
        const std::vector<int32_t>   & rows,
        const std::vector<llama_pos> & positions);

// DFlow (arXiv:2609.06498) zero-copy rejected-suffix hidden-state relay descriptor
struct common_speculative_dflow_relay {
    llama_pos            pos_next = 0;     // first ephemeral position right after committed KV
    std::vector<int32_t> rows;             // target verify-batch row indices of rejected suffix tokens
    float                alpha    = -1.0f; // optional scale override (< 0 uses params.draft.dflow_alpha)
};

// Inject up to dflow_max_rows rejected-suffix target hidden states as attenuated ephemeral KV in ctx_dft
bool common_speculative_relay_rejected(
        common_speculative                   * spec,
        llama_seq_id                           seq_id,
        const common_speculative_dflow_relay & relay);

// Select up to max_rows rejected-suffix target batch rows from a verified DDTree
// (prioritizing rejected children/descendants of divergence node path_nodes.back(), then other unaccepted nodes).
std::vector<int32_t> common_speculative_select_dflow_rows(
        const common_speculative_verify_tree & tree,
        const std::vector<int32_t>           & path_nodes,
        const std::vector<int32_t>           & batch_rows,
        int32_t                                batch_off,
        int32_t                                max_rows);

// Single DFlash2 selector lattice block for multi-block chaining & stitched DDTree construction
struct common_speculative_dflash2_lattice_block {
    int32_t            n_block_tokens = 0; // includes anchor at slot 0; draft slots are 1..n_block_tokens-1
    int32_t            top_k          = 0;
    int32_t            row_stride     = 0; // floats per row (>= top_k + top_k * top_k)
    std::vector<float> data;               // [n_block_tokens * row_stride]
};

// Compute greedy spine tokens, greedy candidate indices, and cumulative survival probability P_tail for one lattice block.
float common_speculative_dflash2_greedy_tail_prob(
        const common_speculative_dflash2_lattice_block & blk,
        float                                            cal_temp,
        std::vector<llama_token>                       * out_tokens = nullptr,
        std::vector<int32_t>                           * out_k_idx  = nullptr);

// Build one unified BFS priority-queue DDTree stitched across 1..4 chained DFlash2 lattice blocks,
// rooted at root=0 (id_last) with Block b>=1 children expanding strictly from attach_node[b].
common_speculative_verify_tree common_speculative_build_stitched_dflash2_tree(
        llama_token                                                   id_last,
        const std::vector<common_speculative_dflash2_lattice_block> & blocks,
        int32_t                                                       max_nodes,
        int32_t                                                       max_depth,
        float                                                         cal_temp         = 1.0f,
        std::vector<float>                                          * out_cum_probs    = nullptr,
        std::vector<int32_t>                                        * out_attach_nodes = nullptr);

// Compute suffix tree extension node & depth budgets for recurrent vs pure-KV/iSWA target models.
struct common_speculative_suffix_tree_budget {
    int32_t tree_cap = 0;
    int32_t k_rem    = 0;
    int32_t k_rem_d  = 0;
};

common_speculative_suffix_tree_budget common_speculative_compute_suffix_tree_budget(
        bool    tgt_is_recurrent,
        int32_t max_tree_nodes,
        int32_t n_nodes_cur,
        int32_t max_depth_cur,
        int32_t dp_n_max);

// generate drafts for the sequences specified with `common_speculative_get_draft_params`
void common_speculative_draft(common_speculative * spec);

// informs the speculative context that n_accepted tokens were accepted by the target model
void common_speculative_accept(common_speculative * spec, llama_seq_id, uint16_t n_accepted);

// (optional) get/set internal state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data);
void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data);

// print statistics about the speculative decoding
void common_speculative_print_stats(const common_speculative * spec);
// ZAYA1.5 Single-Forward self-speculative helpers (verify + bidirectional mask canvas in 1 forward pass)
bool         common_speculative_is_zaya_sf(const common_speculative * spec);
llama_token  common_speculative_zaya_sf_mask_token(const common_speculative * spec);
int32_t      common_speculative_zaya_sf_draft_len(const common_speculative * spec, int32_t n_draft_max);
int32_t      common_speculative_zaya_sf_canvas_len(const common_speculative * spec, int32_t n_draft);
llama_tokens common_speculative_zaya_sf_draft_from_canvas(
        common_speculative * spec,
        const common_params_speculative & params,
        int32_t canvas_row0,
        int32_t n_canvas,
        int32_t n_accepted,
        llama_token id_last,
        int32_t n_draft,
        llama_seq_id seq_id = 0);

// Build a constant-size [id_last, draft_0..draft_{D-1}, MASK_0..MASK_{M-1}] batch for ZAYA1.5
// true single-forward masked verification (constant batch size keeps CUDA/HIP graphs enabled).
llama_zaya_sf_layout common_speculative_zaya_prepare_sf_batch(
        const common_speculative * spec,
        llama_batch              & batch,
        llama_token                id_last,
        const llama_tokens       & draft_tokens,
        int32_t                    fixed_n_draft,
        llama_pos                  n_past,
        llama_seq_id               seq_id = 0);

// True single-forward masked verification + next-block drafting: extracts exact masked hidden
// states `[n_verify + n_accepted + 1 ..]` from the verify pass and drafts the next block on GPU.
llama_tokens common_speculative_zaya_single_forward(
        common_speculative              * spec,
        const common_params_speculative & params,
        int32_t                           n_verify,
        int32_t                           n_accepted,
        llama_token                       t_bonus,
        int32_t                           n_draft);

// PEARL async overlap inspection helpers.
bool common_speculative_is_pearl(const common_speculative * spec);
bool common_speculative_pearl_stats(const common_speculative * spec, llama_pearl_stats * out_stats);

// TiDAR single-forward checkpointed hybrid AR-verify + bidirectional block-diffusion helpers
struct common_speculative_tidar_block {
    int32_t              anchor = 0; // verify index in [0 .. n_verify - 1] visible to this block
    int32_t              len    = 0; // number of bidirectional MASK tokens in this block
    std::vector<int32_t> rows;       // batch row indices [len] after non-decreasing pos sort
};

bool         common_speculative_is_tidar        (const common_speculative * spec);
llama_token  common_speculative_tidar_mask_token(const common_speculative * spec);
bool         common_speculative_tidar_uses_slrh (const common_speculative * spec);
int32_t      common_speculative_tidar_draft_max (const common_speculative * spec, const common_params_speculative & params, int32_t max_allowed);
int32_t      common_speculative_tidar_plan_blocks(
        const common_speculative                    * spec,
        const common_params_speculative             & params,
        int32_t                                       n_verify,
        int32_t                                       ctx_rem,
        std::vector<common_speculative_tidar_block> & out_blocks);
llama_tokens common_speculative_tidar_extract_draft(
        common_speculative                                * spec,
        const common_params_speculative                   & params,
        int32_t                                             n_verify,
        int32_t                                             n_accepted,
        llama_token                                         t_bonus,
        const std::vector<common_speculative_tidar_block> & blocks,
        llama_seq_id                                        seq_id = 0);

// SD-HC + Mirror-SD heterogeneous async overlap inspection helpers
bool common_speculative_is_sdhc(const common_speculative * spec);
bool common_speculative_sdhc_stats(const common_speculative * spec, llama_sdhc_stats * out_stats);

// EcoSpec (arXiv:2607.12696) expert-reuse-aware DDTree pruning helper
struct common_speculative_ecospec_prune_stats {
    int32_t n_candidates                  = 0;
    int32_t n_selected                    = 0;
    float   avg_unique_experts_selected   = 0.0f;
    float   avg_unique_experts_baseline   = 0.0f;
    int32_t total_unique_experts_selected = 0;
    int32_t total_unique_experts_baseline = 0;
    float   expected_mass_selected        = 0.0f;
    float   expected_mass_baseline        = 0.0f;
};

bool common_speculative_ecospec_prune_tree(
        const llama_ecospec_predictor           * pred,
        common_speculative_verify_tree          & tree,
        const std::vector<float>                & node_cum_prob,
        const common_params_speculative_ecospec & ecospec_params,
        int32_t                                   max_nodes,
        common_speculative_ecospec_prune_stats  * out_stats = nullptr);

// JuDi / FSD verification helpers (shared between server-context.cpp and tests)
llama_judi_config common_speculative_judi_resolve_config(
        const common_params_speculative_judi & params,
        float                                  eval_temp = 1.0f);

bool common_speculative_judi_verify_token(
        const float             * target_logits,
        int32_t                   n_vocab,
        llama_token               sampled_tok,
        llama_token               draft_tok,
        const llama_judi_config & cfg,
        llama_judi_state        & state,
        llama_judi_token_eval   * out_eval = nullptr);

int32_t common_speculative_judi_select_tree_child(
        const common_speculative_verify_tree & tree,
        int32_t                                cur,
        const float                          * target_logits,
        int32_t                                n_vocab,
        const llama_judi_config              & cfg,
        llama_judi_state                     & state,
        llama_judi_token_eval                * out_eval = nullptr);

// EAGLE-4 SLRH Low-Rank Draft LM Head helpers
llama_lowrank_head * common_speculative_load_lowrank_head(const char * path);

bool common_speculative_lowrank_head_project(
        const llama_lowrank_head * head,
        const float              * hidden,
        int32_t                    n_tokens,
        int32_t                    top_k,
        int32_t                  * out_ids,
        float                    * out_vals       = nullptr,
        float                    * out_logits_opt = nullptr,
        int32_t                    n_threads      = 0);

const llama_lowrank_head * common_speculative_get_lowrank_head(const common_speculative * spec);

// EAGLE-Harness online hardware-adaptive tree sizing profiler.
// Measures real draft and bucketed target verify latencies via EMA and picks the tree size k
// maximizing expected accepted tokens per millisecond across hardware profiles and concurrency.
struct common_speculative_eagle_harness {
    static constexpr int32_t kNumBuckets = 5;
    static constexpr int32_t kAnchors[kNumBuckets]    = { 8, 16, 32, 64, 128 };
    static constexpr double  kPriorRatio[kNumBuckets] = { 1.00, 1.50, 2.30, 3.60, 5.80 };

    bool    enabled          = true;
    double  ema_alpha        = 0.25;
    int32_t explore_interval = 16;

    double   draft_ms         = 4.5;
    bool     has_draft_obs    = false;
    double   scale_base_ms    = 28.8;
    double   bucket_ms[kNumBuckets]    = { 0.0, 0.0, 0.0, 0.0, 0.0 };
    uint32_t bucket_count[kNumBuckets] = { 0, 0, 0, 0, 0 };
    uint64_t total_verify_obs = 0;
    uint64_t select_calls     = 0;

    static int32_t bucket_for(int32_t tree_nodes);

    void   observe_draft_ms(double ms);
    void   observe_verify_ms(int32_t tree_nodes, double ms);
    double predict_verify_ms(int32_t tree_nodes) const;

    // Select optimal tree size k in [min(8, n_built), eff_max] given BFS/priority cumulative probs.
    int32_t select_tree_size(
            const std::vector<float> & node_cum_prob,
            int32_t                    max_nodes,
            int32_t                    n_active_seqs = 1);
};

// Tier-0 multi-source Zero-VRAM CPU SuffixDecoding + SP-MoE Cascade controls
void common_speculative_seed_prediction(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & pred_tokens);
void common_speculative_clear_prediction(common_speculative * spec, llama_seq_id seq_id);
void common_speculative_seed_cls_spans(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & cls_tokens);
void common_speculative_append_history(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & hist_tokens);
bool common_speculative_last_was_prediction(const common_speculative * spec, llama_seq_id seq_id);
bool common_speculative_last_was_suffix_tier0(const common_speculative * spec, llama_seq_id seq_id);
llama_suffix_tree * common_speculative_get_suffix_tree(common_speculative * spec, llama_seq_id seq_id);

llama_spmoe_config         common_speculative_spmoe_get_config(const common_speculative * spec);
llama_spmoe_decision       common_speculative_spmoe_last_decision(const common_speculative * spec, llama_seq_id seq_id);
llama_spmoe_prefetch_hints common_speculative_spmoe_last_hints(const common_speculative * spec, llama_seq_id seq_id);
bool                       common_speculative_spmoe_prefetch_hints(
        const common_speculative   * spec,
        int32_t                      current_layer,
        const llama_tokens         & draft_tokens,
        llama_spmoe_prefetch_hints * out_hints);

// Saguaro Async Speculative Speculative Decoding (arXiv:2603.03251) controls (LLAMA_SAGUARO=1)
bool common_speculative_saguaro_is_enabled(const common_speculative * spec);

bool common_speculative_saguaro_lookup(
        common_speculative             * spec,
        llama_seq_id                     seq_id,
        const llama_tokens             & prefix,
        int32_t                          verified_len,
        llama_token                      accepted_last_token,
        llama_tokens                   & out_tokens,
        common_speculative_verify_tree * out_tree = nullptr);

bool common_speculative_saguaro_prefetch_async(
        common_speculative                               * spec,
        llama_seq_id                                       seq_id,
        const llama_tokens                               & prefix,
        const llama_tokens                               & current_draft,
        const std::vector<std::vector<llama_token_data>> * draft_q = nullptr);

// Seed zero-cost DFlash2 selector-lattice partial-accept correction branches directly into
// the Saguaro speculation cache without touching ctx_dft KV or hidden-state buffers.
int32_t common_speculative_saguaro_seed_lattice_branches(
        common_speculative                             * spec,
        llama_seq_id                                     seq_id,
        int64_t                                          anchor_pos,
        const llama_tokens                             & prefix,
        const common_speculative_dflash2_lattice_block & blk0,
        int32_t                                          max_branches = 4,
        float                                            cal_temp     = 1.0f);

bool common_speculative_saguaro_stats(
        const common_speculative * spec,
        llama_saguaro_stats * out_stats);

// JetSpec++ Causal Parallel Tree Drafter (arXiv:2606.18394, 2610.19792) controls
bool common_speculative_attach_jetspec(
        common_speculative       * spec,
        llama_jetspec_model * model,
        bool                       take_ownership = false);

bool common_speculative_has_jetspec(const common_speculative * spec);

bool common_speculative_jetspec_draft_tree(
        common_speculative             * spec,
        llama_seq_id                     seq_id,
        llama_token                      id_last,
        const float                    * hidden_in,
        bool                             is_prefused,
        int32_t                          max_nodes,
        common_speculative_verify_tree & out_tree,
        std::vector<float>             * out_cum_probs     = nullptr,
        float                          * out_unref_entropy = nullptr,
        float                          * out_ref_entropy   = nullptr);

// Live single-layer / multi-layer shape-adaptive JetSpec++ dispatch helper:
// Accepts `hidden_dim == d_draft` (prefused), `hidden_dim == n_fusion_layers * d_tgt` (raw concat),
// OR `hidden_dim == d_tgt` (single target hidden state automatically tiled across `n_fusion_layers` slots).
bool common_speculative_jetspec_draft_tree_from_embd(
        common_speculative             * spec,
        llama_seq_id                     seq_id,
        llama_token                      id_last,
        const float                    * hidden_in,
        int32_t                          hidden_dim,
        int32_t                          max_nodes,
        common_speculative_verify_tree & out_tree,
        std::vector<float>             * out_cum_probs     = nullptr,
        float                          * out_unref_entropy = nullptr,
        float                          * out_ref_entropy   = nullptr);

bool common_speculative_jetspec_verify_tree_lossless(
        const common_speculative_verify_tree & tree,
        const float                          * target_logits_per_node,
        int32_t                                n_vocab,
        llama_tokens                         & out_accepted_tokens,
        std::vector<int32_t>                 * out_accepted_nodes = nullptr);

struct common_speculative_deleter {
    void operator()(common_speculative * s) { common_speculative_free(s); }
};

typedef std::unique_ptr<common_speculative, common_speculative_deleter> common_speculative_ptr;

struct common_speculative_init_result {
    common_speculative_init_result(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
    ~common_speculative_init_result();

    llama_model   * model();
    llama_context * context();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using common_speculative_init_result_ptr = std::unique_ptr<common_speculative_init_result>;

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
