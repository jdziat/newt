#pragma once

// Server-side adapter for Cross-Precision Speculative Escalation
// (`include/llama-spec-escalate.h`).
//
// Supports two deployment topologies:
//   1. Local dual-context mode: fast low-bit draft `llama_context` (`--model-draft`)
//      paired with the local high-precision target `llama_context` (`ctx`).
//   2. Remote HTTP verifier mode (`--spec-escalate-verifier-url`): local fast low-bit
//      `llama_context` drafting speculative trees and verifying them in ONE batched
//      RPC (`POST /v1/spec/verify-tree`) against a remote high-precision `llama-server`
//      (e.g. Strix Halo FP8/Q6_K cluster).
//
// Also provides:
//   - Wire-protocol JSON serialization / deserialization and sparse top-K logit packing
//     for `POST /v1/spec/verify-tree`
//   - Thread-safe JSONL divergence logger (`--spec-escalate-divergence-log`) for offline
//     Stage-3 OPDVR / Silver-Bullet training
//   - Telemetry JSON export (`spec_escalate_stats_to_json`) attached to completion timings

#include "common.h"
#include "llama.h"
#include "llama-spec-escalate.h"
#include "server-common.h"

#include <cstdint>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------------------------------------------------
// Wire Protocol: POST /v1/spec/verify-tree
// ---------------------------------------------------------------------------------------------------------------------

struct server_spec_verify_tree_request {
    std::vector<int32_t> prefix_tokens; // committed prefix tokens before root [0 .. n_past - 1]
    std::vector<int32_t> tree_tokens;   // flattened speculative tree token IDs [N] (node 0 = root/anchor)
    std::vector<int32_t> tree_parents;  // parent index per node [N] (tree_parents[0] == -1, 0 <= p < i)
    int32_t              top_k = 64;    // > 0: sparse top-K logits per node; <= 0: dense [N * n_vocab] logits
};

struct server_spec_verify_tree_node_sparse {
    float                floor = -1e4f; // fill value for non-top-K vocabulary entries
    std::vector<int32_t> indices;       // top-K vocabulary token IDs
    std::vector<float>   values;        // exact float32 verifier logits for `indices`
};

struct server_spec_verify_tree_response {
    int32_t                                          n_vocab  = 0;
    int32_t                                          n_nodes  = 0;
    bool                                             is_dense = false;
    std::vector<float>                               dense_logits; // [n_nodes * n_vocab] when is_dense == true
    std::vector<server_spec_verify_tree_node_sparse> sparse_nodes; // [n_nodes] when is_dense == false
};

json server_spec_verify_tree_request_to_json(const server_spec_verify_tree_request & req);
bool server_spec_verify_tree_request_from_json(
        const json &                      j,
        server_spec_verify_tree_request & out,
        std::string &                     err);

json server_spec_verify_tree_response_to_json(const server_spec_verify_tree_response & resp);
bool server_spec_verify_tree_response_from_json(
        const json &                       j,
        server_spec_verify_tree_response & out,
        std::string &                      err);

// Pack dense `[n_nodes * n_vocab]` verifier logits into either sparse top-K (`top_k > 0 && top_k < n_vocab`)
// or dense response format.
server_spec_verify_tree_response server_spec_pack_verify_logits(
        const float * logits,
        int32_t       n_nodes,
        int32_t       n_vocab,
        int32_t       top_k);

// Reconstruct dense `[expected_n_nodes * expected_n_vocab]` logits from either dense or sparse response.
bool server_spec_unpack_verify_logits(
        const server_spec_verify_tree_response & resp,
        int32_t                                  expected_n_nodes,
        int32_t                                  expected_n_vocab,
        std::vector<float> &                     out_logits,
        std::string &                            err);

// Build a `llama_spec_tree` from flat `(tree_tokens, tree_parents)` arrays.
// Returns false if the tree structure violates topological invariants.
bool server_spec_tree_from_arrays(
        const std::vector<int32_t> & tree_tokens,
        const std::vector<int32_t> & tree_parents,
        llama_spec_tree &       out_tree,
        std::string &                err);

// POST `/v1/spec/verify-tree` to a remote `llama-server` verifier over HTTP/HTTPS.
bool server_spec_http_verify_tree(
        const std::string &                     verifier_url,
        const std::string &                     api_key,
        const server_spec_verify_tree_request & req,
        int32_t                                 timeout_ms,
        server_spec_verify_tree_response &      out_resp,
        std::string &                           err);

// ---------------------------------------------------------------------------------------------------------------------
// Telemetry & Silver-Bullet / OPDVR Divergence JSONL Logger
// ---------------------------------------------------------------------------------------------------------------------

json spec_escalate_stats_to_json(const llama_spec_escalate_stats & stats);

class server_spec_divergence_logger {
public:
    explicit server_spec_divergence_logger(const std::string & path);
    ~server_spec_divergence_logger();

    server_spec_divergence_logger(const server_spec_divergence_logger &) = delete;
    server_spec_divergence_logger & operator=(const server_spec_divergence_logger &) = delete;

    bool enabled() const { return !path_.empty(); }
    const std::string & path() const { return path_; }

    bool log(
            const llama_spec_divergence_event & ev,
            int32_t                                  slot_id    = -1,
            const std::string &                      model_name = "");

    uint64_t events_written() const;

private:
    std::string        path_;
    mutable std::mutex mtx_;
    std::ofstream      ofs_;
    uint64_t           written_ = 0;
};

// ---------------------------------------------------------------------------------------------------------------------
// Batched Tree Evaluation & KV Commit/Rollback Helpers on `llama_context`
// ---------------------------------------------------------------------------------------------------------------------

struct server_spec_tree_eval_state {
    bool                           used_multi_seq = false;
    std::vector<llama_seq_id> leaf_seq_ids;    // [L] when used_multi_seq == true
    std::vector<int32_t>           node_first_leaf; // [N] index into leaf_seq_ids for any leaf in subtree(u)
    std::vector<int32_t>           last_seq_path;   // nodes currently decoded on base_seq_id >= n_past (single-seq fallback)
};

// Evaluate all N nodes of `tree` on `ctx` conditioned on prefix KV `[0 .. n_past - 1]` on `avail_seq_ids[0]`.
// - When `L <= avail_seq_ids.size()` (where L is the number of leaves in `tree`), evaluates the ENTIRE
//   tree in ONE single `llama_decode` pass using shared-ancestor `seq_id` tagging.
// - Otherwise falls back cleanly to exact LCA-incremental evaluation on `avail_seq_ids[0]`.
// Writes `[N * n_vocab]` node-major logits into `out_logits`.
bool server_spec_eval_tree_on_context(
        llama_context *                   ctx,
        const llama_spec_tree &           tree,
        int32_t                                n_past,
        const std::vector<llama_seq_id> & avail_seq_ids,
        int32_t                                n_vocab,
        std::vector<float> &                   out_logits,
        server_spec_tree_eval_state *          out_state = nullptr);

// Commit `accepted_nodes` to `base_seq_id` and roll back all rejected tree branches and temporary sequences.
bool server_spec_commit_tree_on_context(
        llama_context *                ctx,
        const llama_spec_tree &        tree,
        const std::vector<int32_t> &        accepted_nodes,
        int32_t                             n_past,
        llama_seq_id                   base_seq_id,
        const server_spec_tree_eval_state & eval_state);

// Discard all evaluated tree nodes at `>= n_past` and any temporary sequences, preserving `[0 .. n_past - 1]`.
void server_spec_discard_tree_on_context(
        llama_context *                ctx,
        int32_t                             n_past,
        llama_seq_id                   base_seq_id,
        const server_spec_tree_eval_state & eval_state);

// ---------------------------------------------------------------------------------------------------------------------
// Server Speculative Escalation Session (wraps `llama_spec_escalate_engine` for a server slot)
// ---------------------------------------------------------------------------------------------------------------------

struct server_spec_escalate_session_config {
    int32_t     n_vocab             = 0;
    int32_t     beam_width          = 2;
    int32_t     max_tree_nodes      = 24;
    int32_t     depth_min           = 1;
    int32_t     depth_max           = 16;
    int32_t     depth_init          = 6;
    bool        enable_aimd         = true;
    bool        auto_measure_alpha  = true;
    double      latency_ratio_alpha = 8.0;
    std::string verifier_url;
    std::string verifier_api_key;
    int32_t     verifier_top_k      = 64;
    int32_t     verifier_timeout_ms = 30000;
    int32_t     slot_id             = -1;
    std::string model_name;
    std::shared_ptr<server_spec_divergence_logger> divergence_logger;
};

class server_spec_escalate_session {
public:
    // Local dual-context mode: fast low-bit `ctx_draft` + high-precision local `ctx_verify`.
    static std::unique_ptr<server_spec_escalate_session> create_local(
            const server_spec_escalate_session_config & cfg,
            llama_context *                        ctx_draft,
            bool                                        owns_draft_ctx,
            llama_seq_id                           draft_seq_id,
            llama_context *                        ctx_verify,
            llama_seq_id                           verify_seq_id);

    // Remote HTTP verifier mode: local fast low-bit `ctx_draft` + remote `/v1/spec/verify-tree` verifier.
    static std::unique_ptr<server_spec_escalate_session> create_remote(
            const server_spec_escalate_session_config & cfg,
            llama_context *                        ctx_draft,
            llama_seq_id                           draft_seq_id);

    // Remote HTTP verifier mode with pluggable draft callback (for hermetic end-to-end tests).
    static std::unique_ptr<server_spec_escalate_session> create_remote_with_drafter(
            const server_spec_escalate_session_config & cfg,
            llama_spec_draft_step_fn               custom_draft_fn);

    ~server_spec_escalate_session();

    server_spec_escalate_session(const server_spec_escalate_session &) = delete;
    server_spec_escalate_session & operator=(const server_spec_escalate_session &) = delete;

    // Prepare session for a new generation sequence conditioned on `prefix_tokens` (length `n_past`).
    // If `draft_kv_already_synced` is true (e.g. remote mode where `ctx_draft == slot.ctx` after prompt eval),
    // skips prefilling `ctx_draft` and records `prefix_tokens` as already present in KV cache.
    bool begin_sequence(
            const std::vector<int32_t> &           prefix_tokens,
            float                                  temperature,
            uint64_t                               seed,
            bool                                   draft_kv_already_synced = false,
            const std::vector<llama_seq_id> & avail_verify_seqs       = {});

    // Update available sequence IDs on the local verifier context (e.g. idle sibling slots).
    void set_avail_verify_seqs(const std::vector<llama_seq_id> & seqs);

    // Run one cross-precision speculative escalation round from `anchor_token`.
    llama_spec_step_result step(
            int32_t anchor_token,
            int32_t max_tokens_this_step = 0,
            int32_t eos_token            = -1);

    // Resynchronize prefix tracking (and local draft KV cache) after a server slot context shift.
    bool on_context_shift(const std::vector<int32_t> & new_prefix_tokens, bool draft_kv_already_shifted = false);

    // Truncate committed KV caches & prefix tracking if a stop string terminated mid-batch.
    void truncate_after_stop(int32_t new_n_past);

    bool is_remote_verifier() const { return !cfg_.verifier_url.empty(); }

    const llama_spec_escalate_stats & stats() const;
    json stats_json() const;

    const std::string & last_error() const { return last_error_; }
    const std::vector<int32_t> & committed_prefix() const { return committed_prefix_tokens_; }

private:
    server_spec_escalate_session() = default;

    bool sync_draft_kv(const std::vector<int32_t> & target_prefix);
    bool draft_step_local(
            const llama_spec_tree & tree,
            int32_t                      node_idx,
            int32_t                      n_past,
            std::vector<float> &         out_logits);
    bool verify_batch_local(
            const llama_spec_tree & tree,
            const std::vector<float> &   mask_f32,
            int32_t                      n_past,
            std::vector<float> &         out_logits);
    bool verify_batch_remote(
            const llama_spec_tree & tree,
            const std::vector<float> &   mask_f32,
            int32_t                      n_past,
            std::vector<float> &         out_logits);
    bool commit_nodes_impl(
            const llama_spec_tree & tree,
            const std::vector<int32_t> & accepted_nodes,
            const std::vector<int32_t> & accepted_tokens,
            int32_t                      n_past);

    void rebuild_engine(float temperature, uint64_t seed);

    server_spec_escalate_session_config cfg_;

    llama_context * ctx_draft_      = nullptr;
    bool                 owns_draft_ctx_ = false;
    llama_seq_id    draft_seq_id_   = 0;

    llama_context *           ctx_verify_    = nullptr;
    llama_seq_id              verify_seq_id_ = 0;
    std::vector<llama_seq_id> avail_verify_seqs_;

    llama_spec_draft_step_fn custom_draft_fn_;

    std::vector<int32_t>        committed_prefix_tokens_;
    std::vector<int32_t>        draft_committed_tokens_;
    std::vector<int32_t>        draft_active_suffix_;
    server_spec_tree_eval_state last_verify_state_;

    std::unique_ptr<llama_spec_escalate_engine> engine_;
    llama_spec_escalate_stats                   empty_stats_;
    std::string                                      last_error_;
};
