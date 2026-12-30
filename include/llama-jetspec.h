#pragma once

// ============================================================================
// 1. Weights That Stay: Persistent On-Chip Vocab-Shard DSpark Megakernel API
//    Plugin-safe ABI (zero CUDA SDK headers required in callers).
//
// 2. JetSpec++ Causal Parallel Tree Drafter (arXiv:2606.18394, 2610.19792)
//    - Strict ancestor-only tree-causal attention mask builder
//    - Fused target hidden-state projection + parallel tree draft head
//    - Intra-block self-refinement (iterative sharpening over parallel block logits)
//    - Inter-block foresight drafting (next-block hidden state prediction handoff)
//    - Lossless single-pass tree-causal verification & GGUF export/load
// ============================================================================

#include "llama.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Part 1: Weights That Stay - DSpark Persistent Megakernel Runtime & Telemetry
// ============================================================================

typedef struct llama_dspark_mega_params {
    const float   * base_logits;   // [n_blocks, n_steps, n_vocab]
    const float   * w1;            // [n_vocab_in, rank]
    const float   * w2;            // [n_vocab, rank]
    const float   * w2_b;          // optional [n_vocab]

    // Optional RNN head
    const float   * hidden;        // optional [n_blocks, n_steps, n_embd]
    const float   * f_rnn;         // optional [n_blocks, n_embd]
    const float   * joint_proj;    // optional [3 * rank, n_joint]
    const float   * joint_proj_b;  // optional [3 * rank]

    // Optional calibrated confidence head
    const float   * conf_inp;      // optional [n_blocks, n_steps, n_embd]
    const float   * conf_proj;     // optional [n_embd + rank]
    const float   * conf_proj_b;   // optional [1]

    // Optional draft->target vocab map
    const int32_t * d2t;           // optional [n_vocab]

    // Anchor token per block
    const int32_t * anchor_tokens; // [n_blocks]

    // Outputs
    int32_t       * out_tokens;    // [n_blocks, n_steps]
    float         * out_probs;     // [n_blocks, n_steps]
    float         * out_confs;     // [n_blocks, n_steps]
    int32_t       * out_n_steps;   // [n_blocks]

    // Dimensions & parameters
    int32_t         n_blocks;
    int32_t         n_steps;
    int32_t         n_vocab;
    int32_t         n_vocab_in;
    int32_t         rank;
    int32_t         n_embd;
    int32_t         n_joint;

    float           softcap;
    float           p_min;
    void          * stream;
} llama_dspark_mega_params;

typedef struct llama_dspark_mega_stats {
    uint64_t gpu_mega_dispatches; // Genuine GPU megakernel dispatches (CUDA/KILN/Metal)
    uint64_t host_fallbacks;      // Honest count of CPU/host tiled fallbacks
    uint64_t total_steps_emitted;
    uint64_t early_stops;
} llama_dspark_mega_stats;

// Returns true if LLAMA_DSPARK_MEGAKERNEL=1 or auto-enabled with a live GPU proc address.
LLAMA_API bool llama_dspark_mega_is_enabled(void);

// Returns true if a live GPU megakernel proc address (CUDA or KILN) is currently registered.
LLAMA_API bool llama_dspark_mega_has_gpu_proc(void);

// Exact reference baseline serial DSpark walk (CPU).
LLAMA_API int llama_dspark_mega_walk_reference(
        const llama_dspark_mega_params * params);

// Live runtime walk: dispatches to registered GPU megakernel (CUDA / KILN) when enabled
// and available, otherwise executes persistent vocab-sharded host walk and records honest
// `host_fallbacks` telemetry (never inflating `gpu_mega_dispatches`).
LLAMA_API int llama_dspark_mega_walk(
        const llama_dspark_mega_params * params);

LLAMA_API void llama_dspark_mega_get_stats(llama_dspark_mega_stats * out_stats);
LLAMA_API void llama_dspark_mega_reset_stats(void);

// ============================================================================
// Part 2: JetSpec++ Causal Parallel Tree Drafter (arXiv:2606.18394, 2610.19792)
// ============================================================================

#define LLAMA_JETSPEC_MAX_TREE_NODES 64
#define LLAMA_JETSPEC_MAX_BLOCK_SIZE 32

typedef struct llama_jetspec_config {
    int32_t d_tgt;            // Target model hidden dimension (per tapped layer)
    int32_t n_fusion_layers;  // Number of tapped target hidden layers (default: 3)
    int32_t d_draft;          // Compact draft hidden dimension
    int32_t n_vocab;          // Draft vocabulary size
    int32_t block_size;       // Parallel block length K (default: 8)
    int32_t n_refine_steps;   // Intra-block self-refinement iterations (default: 2)
    int32_t branch_top_k;     // Branching factor at high-uncertainty slots (default: 2)
    int32_t max_tree_nodes;   // Default max candidate tree nodes (default: 16)
    float   foresight_alpha;  // Inter-block foresight blend weight in [0, 1] (default: 0.35f)
    bool    enable_foresight; // Enable inter-block foresight hidden state handoff
    char    target_arch[64];  // Target model label (e.g., "qwen4-35b-a3b")
} llama_jetspec_config;

typedef struct llama_jetspec_tree {
    int32_t          n_nodes;                                       // [1..LLAMA_JETSPEC_MAX_TREE_NODES]
    llama_token tokens[LLAMA_JETSPEC_MAX_TREE_NODES];     // tokens[0] = anchor (id_last)
    int32_t          parents[LLAMA_JETSPEC_MAX_TREE_NODES];    // parents[0] = -1, 0 <= parents[u] < u
    int32_t          depths[LLAMA_JETSPEC_MAX_TREE_NODES];     // depths[0] = 0
    float            probs[LLAMA_JETSPEC_MAX_TREE_NODES];      // conditional probability
    float            cum_probs[LLAMA_JETSPEC_MAX_TREE_NODES];  // cumulative path probability
    float            unrefined_entropy;                             // mean Shannon entropy before self-refinement
    float            refined_entropy;                               // mean Shannon entropy after self-refinement
    bool             used_foresight;                                // true if inter-block foresight state was active
} llama_jetspec_tree;

typedef struct llama_jetspec_train_metrics {
    float kl_loss_unrefined;
    float kl_loss_refined;
    float refine_gain;        // kl_loss_unrefined - kl_loss_refined
    float foresight_mse;
    float total_loss;
    float top1_acc_refined;
} llama_jetspec_train_metrics;

struct llama_jetspec_model;

LLAMA_API llama_jetspec_config llama_jetspec_config_default(void);

// Named preset configs: "qwen4-35b-a3b", "inkling-2-mini", "nemochonk-95b", "tiny-test".
LLAMA_API llama_jetspec_config llama_jetspec_config_preset(const char * preset_name);

// Build strict tree-causal attention mask of shape [n_nodes, n_prefix + n_nodes].
// Every node u attends ONLY to prefix [0..n_prefix-1], itself (u), and its direct ancestors
// along parents[u] -> ... -> 0. Strictly zero future or sibling/cousin leakage!
// Returns true on valid topological tree, false on invalid arguments/cycles.
LLAMA_API bool llama_jetspec_build_tree_mask(
        int32_t         n_prefix,
        const int32_t * parents,
        int32_t         n_nodes,
        float         * out_mask_f32,    // optional [n_nodes * (n_prefix + n_nodes)] (0.0f or -INFINITY)
        uint8_t       * out_allowed_u8,  // optional [n_nodes * (n_prefix + n_nodes)] (1 or 0)
        int32_t       * out_depths);     // optional [n_nodes]

LLAMA_API struct llama_jetspec_model * llama_jetspec_create(
        const llama_jetspec_config * cfg,
        uint64_t                          seed);

LLAMA_API void llama_jetspec_destroy(struct llama_jetspec_model * model);

LLAMA_API bool llama_jetspec_get_config(
        const struct llama_jetspec_model * model,
        llama_jetspec_config             * out_cfg);

// Project concatenated target hidden states [n_fusion_layers * d_tgt] -> fused [d_draft].
LLAMA_API bool llama_jetspec_fuse_target_hidden(
        const struct llama_jetspec_model * model,
        const float                           * target_layers_concat,
        float                                 * out_fused_d_draft);

// Run parallel block drafting + intra-block self-refinement + inter-block foresight prediction.
// `fused_or_raw_hidden`: if `is_prefused` is true, shape [d_draft]; else [n_fusion_layers * d_tgt].
LLAMA_API bool llama_jetspec_draft_block(
        const struct llama_jetspec_model * model,
        llama_token                        id_last,
        const float                           * hidden_in,
        bool                                    is_prefused,
        const float                           * prev_foresight_opt,
        float                                 * out_logits_unrefined_opt,
        float                                 * out_logits_refined,
        float                                 * out_next_foresight_opt,
        float                                 * out_unrefined_entropy_opt,
        float                                 * out_refined_entropy_opt);

// Build a causal parallel draft tree ready for lossless single-pass verification.
LLAMA_API bool llama_jetspec_draft_tree(
        const struct llama_jetspec_model * model,
        llama_token                        id_last,
        const float                           * hidden_in,
        bool                                    is_prefused,
        const float                           * prev_foresight_opt,
        int32_t                                 max_nodes,
        llama_jetspec_tree               * out_tree,
        float                                 * out_next_foresight_opt);

// Lossless greedy tree-causal verification against target logits [tree->n_nodes, n_vocab].
// Walks from root=0 following matching child tokens; writes at most `max_out` emitted tokens
// (truncating if `max_out < tree->n_nodes + 1`) and returns the number of tokens written in [0, max_out].
LLAMA_API int32_t llama_jetspec_verify_tree_lossless(
        const llama_jetspec_tree * tree,
        const float                   * target_logits_per_node,
        int32_t                         n_vocab,
        llama_token              * out_accepted_tokens,
        int32_t                       * out_accepted_nodes_opt,
        int32_t                         max_out);

// One AdamW distillation training step (Top-K KL loss + intra-block self-refinement loss +
// inter-block foresight MSE loss).
// `target_topk_ids`   : [block_size, top_k]
// `target_topk_probs` : [block_size, top_k] (normalized probabilities summing to ~1 per slot)
LLAMA_API bool llama_jetspec_train_step(
        struct llama_jetspec_model  * model,
        llama_token                   id_last,
        const float                      * target_layers_concat,
        const int32_t                    * target_topk_ids,
        const float                      * target_topk_probs,
        int32_t                            top_k,
        const float                      * next_target_layers_concat_opt,
        float                              lr,
        float                              lambda_refine,
        float                              lambda_foresight,
        llama_jetspec_train_metrics * out_metrics);

// GGUF serialization & deserialization.
LLAMA_API bool llama_jetspec_save_gguf(
        const struct llama_jetspec_model * model,
        const char                            * path);

LLAMA_API struct llama_jetspec_model * llama_jetspec_load_gguf(
        const char * path);

#ifdef __cplusplus
}
#endif
