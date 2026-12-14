#pragma once

// Hardware-Native Cross-Precision Speculative Escalation Engine
//
// Pairs an ultra-compressed fast drafter (e.g. ~45 GiB LittleBit 1-bit, Sub-MoE, or MTP tree
// drafter) with a high-precision verifier (e.g. Q4_K / Q6_K / FP8 local host-RAM streamed
// verifier or remote Strix Halo HTTP/RPC cluster verifier) while guaranteeing 100% lossless
// recovery of the exact verifier output distribution at near-draft throughput.
//
// Backend-agnostic design via three pluggable precision-tier callbacks:
//   1. draft_step_fn   — fast low-precision tier producing draft logits for a tree node
//   2. verify_batch_fn — high-precision tier evaluating all N tree nodes in ONE batched pass
//   3. commit_nodes_fn — commits the accepted tree path and rolls back rejected branches on KV caches
//
// Reuses `llama_spec_tree` and `llama_spec_tree_verify` from `llama-spec-tree.h`.

#include "llama.h"

#if defined(__has_include)
#    if __has_include("llama-spec-tree.h")
#        include "llama-spec-tree.h"
#    else
#        include "../src/llama-spec-tree.h"
#    endif
#else
#    include "llama-spec-tree.h"
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <random>
#include <vector>

// ---------------------------------------------------------------------------------------------------------------------
// Verification Mode & Precision-Tier Callbacks
// ---------------------------------------------------------------------------------------------------------------------

enum llama_spec_verify_mode {
    // Greedy argmax when temperature <= 0; exact deterministic-tree sampling (EAGLE-3) when temperature > 0.
    LLAMA_SPEC_VERIFY_AUTO         = 0,
    // EAGLE-3 deterministic top-k tree verification (passes draft_probs == nullptr to llama_spec_tree_verify).
    // Lossless recovery of verifier distribution for any deterministic top-k tree or linear chain.
    LLAMA_SPEC_VERIFY_EXACT_TREE   = 1,
    // Leviathan / SpecInfer i.i.d. residual rejection sampling (passes draft_probs != nullptr).
    // Samples draft children i.i.d. from draft softmax and verifies via residual r <- norm(max(0, r - q)).
    LLAMA_SPEC_VERIFY_RESIDUAL_IID = 2,
};

// Fast low-precision draft step callback (LittleBit 1-bit / Sub-MoE / MTP / in-process draft context).
// Given the partially-built speculative tree, the node index `node_idx` being expanded
// (ancestor path available via `tree.path_to_node(node_idx)`), and committed prefix length `n_past`,
// writes `[n_vocab]` draft logits into `out_logits`. Returns false to stop expanding `node_idx`.
using llama_spec_draft_step_fn = std::function<bool(
        const llama_spec_tree & tree,
        int32_t                      node_idx,
        int32_t                      n_past,
        std::vector<float> &         out_logits)>;

// High-precision batched verifier callback (local Q4_K/Q6_K/FP8, host-RAM streamed, or remote RPC verifier).
// Given the flattened speculative tree (`N = tree.n_nodes()`), its causal ancestor attention mask
// `mask_f32` of shape `[N, n_past + N]` (row-major: 0.0f for visible prefix/ancestors, -INFINITY otherwise),
// and `n_past`, runs ONE batched forward pass and writes `[N * n_vocab]` node-major verifier logits
// into `out_logits` (`out_logits[u * n_vocab + v]`). Returns false on verifier error.
using llama_spec_verify_batch_fn = std::function<bool(
        const llama_spec_tree & tree,
        const std::vector<float> &   mask_f32,
        int32_t                      n_past,
        std::vector<float> &         out_logits)>;

// KV rollback / commit callback invoked once per verify round.
// Commits `accepted_nodes` (indices into `tree`, always beginning with root 0) to both draft and
// verifier KV caches and rolls back all rejected tree branches. `accepted_tokens` holds the
// `accepted_nodes.size()` emitted tokens (accepted drafts + bonus token); `n_past` is the KV length
// prior to committing this round (post-commit KV length is `n_past + accepted_nodes.size()`).
using llama_spec_commit_nodes_fn = std::function<bool(
        const llama_spec_tree & tree,
        const std::vector<int32_t> & accepted_nodes,
        const std::vector<int32_t> & accepted_tokens,
        int32_t                      n_past)>;

// Record emitted whenever the low-precision drafter's primary prediction disagrees with the
// high-precision verifier along the verified path (directly usable for live Silver Bullet / OPDVR
// divergence data collection).
struct llama_spec_divergence_event {
    int32_t position             = 0;     // absolute sequence position (n_past + node_depth)
    int32_t node_depth           = 0;     // depth inside speculative tree where disagreement occurred
    int32_t draft_token          = -1;    // drafter's primary (top-1 or sampled) token prediction
    int32_t verifier_token       = -1;    // verifier's exact accepted/bonus token at this node
    int32_t verifier_argmax      = -1;    // verifier's greedy argmax token at this node
    float   draft_prob_at_ver    = 0.0f;  // draft softmax probability assigned to verifier_token
    float   verifier_prob_at_ver = 0.0f;  // verifier softmax probability assigned to verifier_token
    float   kl_div               = 0.0f;  // KL(p_verifier || p_draft) in nats at this position
    bool    accepted_via_branch  = false; // true if a non-top-1 sibling tree branch matched verifier_token
};

using llama_spec_divergence_fn = std::function<void(const llama_spec_divergence_event &)>;

struct llama_spec_escalate_callbacks {
    llama_spec_draft_step_fn    draft_step_fn;
    llama_spec_verify_batch_fn  verify_batch_fn;
    llama_spec_commit_nodes_fn  commit_nodes_fn;   // optional
    llama_spec_divergence_fn    on_divergence_fn;  // optional live OPDVR / Silver Bullet hook
};

// ---------------------------------------------------------------------------------------------------------------------
// Tree Builder Helper (Linear Chains & Branching EAGLE-3 Top-K Trees)
// ---------------------------------------------------------------------------------------------------------------------

// Build a flattened top-k speculative draft tree (or linear chain when `beam_width == 1`) rooted at
// `root_token` using `llama_spec_tree::expand(...)`.
// Optionally populates `out_node_logits[u]` for every expanded node `u` (empty for unexpanded leaves)
// and `out_draft_steps` with the exact count of `draft_step_fn` invocations performed.
LLAMA_API bool llama_spec_tree_build_greedy_topk(
        llama_spec_tree &                tree,
        int32_t                               root_token,
        int32_t                               n_past,
        int32_t                               max_depth,
        int32_t                               beam_width,
        int32_t                               max_nodes,
        float                                 draft_temp,
        float                                 min_cum_logprob,
        const llama_spec_draft_step_fn & draft_step_fn,
        std::vector<std::vector<float>> *     out_node_logits = nullptr,
        int32_t *                             out_draft_steps = nullptr);

// ---------------------------------------------------------------------------------------------------------------------
// Adaptive Draft-Depth Controller (AIMD / EWMA Acceptance-Rate & Latency-Ratio Controller)
// ---------------------------------------------------------------------------------------------------------------------

struct llama_spec_depth_config {
    int32_t k_min                 = 1;     // minimum draft depth (>= 0)
    int32_t k_max                 = 16;    // maximum draft depth (>= k_min)
    int32_t k_init                = 4;     // initial draft depth
    double  ewma_beta             = 0.25;  // EWMA smoothing factor in (0, 1]
    double  aimd_inc              = 1.0;   // additive increase step when k_opt > current_k
    double  aimd_dec              = 0.5;   // multiplicative decrease factor in (0, 1) when k_opt < current_k
    double  latency_ratio_alpha   = 8.0;   // verifier-to-draft latency ratio alpha = t_verify / t_draft
    double  verify_batch_overhead = 0.01;  // marginal verifier cost per extra draft step (fraction of t_verify)
    bool    auto_measure_alpha    = false; // if true, EWMA-update alpha from observed verify/draft timings
    bool    enabled               = true;  // if false, keeps depth fixed at k_init
};

class LLAMA_API llama_spec_depth_controller {
public:
    explicit llama_spec_depth_controller(const llama_spec_depth_config & cfg = {});

    void reset(const llama_spec_depth_config & cfg);
    void reset();

    // Exact throughput-maximizing draft depth K* in [k_min, k_max] given acceptance rate `p` and
    // verifier-to-draft latency ratio `alpha = t_verify / t_draft`.
    int32_t optimal_k(double accept_rate, double alpha) const;

    // Observe the outcome of one verified round (n_accepted in [0, k_used]) and optional per-step
    // draft time / verify pass time in microseconds. Updates EWMA acceptance rate (and optionally
    // alpha), applies AIMD adjustment toward `optimal_k`, and returns the updated target depth K.
    int32_t observe(
            int32_t n_accepted,
            int32_t k_used,
            double  t_draft_step_us = 0.0,
            double  t_verify_us     = 0.0);

    void set_latency_ratio_alpha(double alpha);

    int32_t current_k()       const { return current_k_; }
    double  ewma_acceptance() const { return ewma_acc_; }
    double  current_alpha()   const { return alpha_; }
    const llama_spec_depth_config & config() const { return cfg_; }

private:
    llama_spec_depth_config cfg_;
    int32_t current_k_   = 4;
    double  ewma_num_    = 0.0;
    double  ewma_den_    = 0.0;
    double  ewma_acc_    = 0.5;
    double  alpha_       = 8.0;
    bool    initialized_ = false;
};

// ---------------------------------------------------------------------------------------------------------------------
// Cross-Precision Speculative Escalation Engine & Telemetry
// ---------------------------------------------------------------------------------------------------------------------

struct llama_spec_escalate_config {
    int32_t                      n_vocab                 = 0;     // vocabulary size (required > 0)
    int32_t                      beam_width              = 1;     // 1 = linear chain; > 1 = branching EAGLE-3 / SpecInfer tree
    int32_t                      max_tree_nodes          = 32;    // max total nodes per verify pass (including root)
    float                        temperature             = 0.0f;  // <= 0: exact greedy; > 0: lossless stochastic verification
    float                        draft_temperature       = 0.0f;  // <= 0: match `temperature` (or 1.0f if greedy)
    float                        min_cum_logprob         = -std::numeric_limits<float>::infinity();
    uint64_t                     seed                    = 42;    // RNG seed for stochastic verification / i.i.d. drafting
    llama_spec_verify_mode  verify_mode             = LLAMA_SPEC_VERIFY_AUTO;
    llama_spec_depth_config depth_cfg               = {};
    bool                         record_divergence_log   = false; // store full divergence events in stats.divergence_log
    size_t                       max_divergence_log_size = 4096;  // cap on stored divergence events (0 = unlimited)
};

struct llama_spec_escalate_stats {
    uint64_t total_tokens              = 0;   // total emitted tokens (accepted drafts + bonus tokens)
    uint64_t draft_steps               = 0;   // total draft_step_fn invocations
    uint64_t verify_calls              = 0;   // total batched verifier forward passes
    uint64_t total_draft_accepted      = 0;   // total draft tokens accepted across all verify passes
    uint64_t total_draft_evaluated     = 0;   // total drafted positions evaluated along verified paths
    uint64_t total_tree_nodes_verified = 0;   // cumulative tree nodes processed by verifier
    uint64_t divergence_events         = 0;   // exact count of drafted positions where draft disagreed with verifier
    uint64_t rejection_events          = 0;   // count of verify passes where no draft child matched verifier token
    uint64_t tree_rescued_divergences  = 0;   // disagreements where draft top-1 failed but a sibling branch matched
    double   mean_accepted_per_verify  = 0.0; // total_tokens / verify_calls (>= 1.0)
    double   acceptance_rate           = 0.0; // total_draft_accepted / total_draft_evaluated in [0, 1]
    double   effective_speedup_est     = 1.0; // estimated speedup vs standalone verifier using alpha = t_verify / t_draft
    double   total_draft_time_us       = 0.0; // cumulative wall time in draft tier (microseconds)
    double   total_verify_time_us      = 0.0; // cumulative wall time in verify tier (microseconds)
    double   total_commit_time_us      = 0.0; // cumulative wall time in KV commit/rollback (microseconds)
    int32_t  last_draft_depth          = 0;   // depth K used on the last verify pass
    int32_t  current_draft_depth       = 0;   // controller's current target depth K
    std::vector<llama_spec_divergence_event> divergence_log;
};

struct llama_spec_step_result {
    bool                          ok               = false;
    llama_spec_verify_result verify;
    int32_t                       draft_depth_used = 0;
    int32_t                       tree_nodes       = 0;
    int32_t                       draft_steps      = 0;
    int32_t                       divergences      = 0;
    int32_t                       next_anchor      = -1;
};

class LLAMA_API llama_spec_escalate_engine {
public:
    llama_spec_escalate_engine(
            const llama_spec_escalate_config &    cfg,
            const llama_spec_escalate_callbacks & cbs);

    // Reset RNG, depth controller, telemetry, and committed KV prefix length.
    void reset(int32_t n_past = 0, uint64_t seed_override = 0, bool use_seed_override = false);

    // Execute one speculative escalation round starting from `anchor_token` at KV position `n_past()`.
    // If `max_tokens_this_step > 0`, clamps draft depth to `min(current_k, max_tokens_this_step - 1)`
    // so the round emits at most `max_tokens_this_step` tokens.
    // If `eos_token >= 0`, truncates the committed tokens/nodes at the first `eos_token` (inclusive)
    // so KV caches and emitted outputs stay strictly synchronized.
    llama_spec_step_result step(int32_t anchor_token, int32_t max_tokens_this_step = 0, int32_t eos_token = -1);

    // Run a full speculative escalation loop generating up to `max_new_tokens` tokens starting from
    // `initial_anchor`. Stops early if `eos_token >= 0` is emitted (including `eos_token` in output).
    bool generate(
            int32_t                initial_anchor,
            int32_t                max_new_tokens,
            std::vector<int32_t> & out_tokens,
            int32_t                eos_token = -1);

    void set_latency_ratio_alpha(double alpha);
    void set_n_past(int32_t n_past) { n_past_ = (n_past > 0) ? n_past : 0; }

    const llama_spec_escalate_config &  config()           const { return cfg_; }
    const llama_spec_escalate_stats &   stats()            const { return stats_; }
    const llama_spec_depth_controller & depth_controller() const { return depth_ctrl_; }
    int32_t                                  n_past()           const { return n_past_; }

private:
    llama_spec_escalate_config    cfg_;
    llama_spec_escalate_callbacks cbs_;
    llama_spec_depth_controller   depth_ctrl_;
    llama_spec_escalate_stats     stats_;
    std::mt19937_64                    rng_;
    int32_t                            n_past_ = 0;
};
