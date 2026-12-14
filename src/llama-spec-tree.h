#pragma once

// Dynamic Tree-Attention Speculative Decoding (EAGLE-3 / DFlash / MTP)
// & Joint Draft-Head QAT Alignment Loss.
//
// Header-only C++17 module providing:
//   1. llama_spec_tree         — dynamic best-first speculative tree builder (up to max_nodes),
//                                     topological flattening, and exact causal ancestor tree-attention mask
//                                     builder (both host F32/F16 arrays and ggml_tensor *).
//   2. llama_spec_tree_verify  — exact longest-path tree verifier supporting:
//                                     - greedy verification (temperature <= 0),
//                                     - lossless stochastic tree sampling (EAGLE-3 deterministic top-k trees),
//                                     - lossless Leviathan/SpecInfer iterative residual resampling (when draft_probs supplied).
//   3. llama_draft_head_kl_loss — differentiable ggml graph builder computing KL / RKL / JSD alignment loss
//                                     between target teacher logits and compressed student draft heads
//                                     (MTP / EAGLE-3 / dspark_markov diffusion draft heads).

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

// ---------------------------------------------------------------------------------------------------------------------
// 1. Dynamic Speculative Tree Builder & Causal Ancestor Tree-Attention Mask
// ---------------------------------------------------------------------------------------------------------------------

struct llama_spec_tree_config {
    int32_t max_nodes       = 32;        // maximum total nodes in tree including root (typical: 16..64)
    int32_t max_depth       = 6;         // maximum depth below root (depth 0 = root)
    int32_t top_k           = 4;         // branching factor per expanded node
    float   min_cum_logprob = -INFINITY; // optional cumulative log-prob pruning floor
    float   draft_temp      = 1.0f;      // temperature applied to draft logits when computing log-probs
};

namespace llama_spec_detail {

static inline void compute_log_softmax(
        const float * logits,
        int32_t       n_vocab,
        float         temp,
        std::vector<float> & out_logp) {
    out_logp.resize((size_t) n_vocab);
    if (n_vocab <= 0) {
        return;
    }
    const double inv_t = (temp > 0.0f) ? (1.0 / (double) temp) : 1.0;
    double max_v = -std::numeric_limits<double>::infinity();
    for (int32_t v = 0; v < n_vocab; ++v) {
        const double x = (double) logits[v] * inv_t;
        if (x > max_v) {
            max_v = x;
        }
    }
    double sum_exp = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        sum_exp += std::exp((double) logits[v] * inv_t - max_v);
    }
    const double lse = max_v + std::log(std::max(sum_exp, 1e-30));
    for (int32_t v = 0; v < n_vocab; ++v) {
        out_logp[(size_t) v] = (float) ((double) logits[v] * inv_t - lse);
    }
}

static inline void compute_softmax_f64(
        const float * logits,
        int32_t       n_vocab,
        float         temp,
        std::vector<double> & out_p) {
    out_p.resize((size_t) n_vocab);
    if (n_vocab <= 0) {
        return;
    }
    const double inv_t = (temp > 0.0f) ? (1.0 / (double) temp) : 1.0;
    double max_v = -std::numeric_limits<double>::infinity();
    for (int32_t v = 0; v < n_vocab; ++v) {
        const double x = (double) logits[v] * inv_t;
        if (x > max_v) {
            max_v = x;
        }
    }
    double sum_exp = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        const double e = std::exp((double) logits[v] * inv_t - max_v);
        out_p[(size_t) v] = e;
        sum_exp += e;
    }
    const double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : (1.0 / (double) n_vocab);
    for (int32_t v = 0; v < n_vocab; ++v) {
        out_p[(size_t) v] *= inv_sum;
    }
}

static inline std::vector<std::pair<int32_t, float>> select_topk(
        const std::vector<float> & scores,
        int32_t                    k) {
    const int32_t n = (int32_t) scores.size();
    const int32_t take = std::max<int32_t>(0, std::min<int32_t>(k, n));
    std::vector<std::pair<int32_t, float>> items;
    items.reserve((size_t) n);
    for (int32_t i = 0; i < n; ++i) {
        items.emplace_back(i, scores[(size_t) i]);
    }
    auto cmp = [](const std::pair<int32_t, float> & a, const std::pair<int32_t, float> & b) {
        if (a.second != b.second) {
            return a.second > b.second;
        }
        return a.first < b.first;
    };
    if (take < n) {
        std::partial_sort(items.begin(), items.begin() + take, items.end(), cmp);
        items.resize((size_t) take);
    } else {
        std::sort(items.begin(), items.end(), cmp);
    }
    return items;
}

static inline int32_t sample_categorical(const std::vector<double> & probs, std::mt19937_64 & rng) {
    if (probs.empty()) {
        return -1;
    }
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const double u = uni(rng);
    double cdf = 0.0;
    int32_t last_nonzero = 0;
    for (int32_t v = 0; v < (int32_t) probs.size(); ++v) {
        if (probs[(size_t) v] > 0.0) {
            last_nonzero = v;
        }
        cdf += probs[(size_t) v];
        if (u < cdf) {
            return v;
        }
    }
    return last_nonzero;
}

} // namespace llama_spec_detail

struct llama_spec_tree {
    // Flattened tree arrays in strict topological order (parent_idx[0] == -1; 0 <= parent_idx[i] < i for i > 0).
    std::vector<int32_t> token_ids;    // [N] token id at each node (node 0 = root / last accepted token)
    std::vector<int32_t> positions;    // [N] relative depth from root (positions[0] == 0)
    std::vector<int32_t> parent_idx;   // [N] parent node index (-1 for root)
    std::vector<float>   logprobs;     // [N] conditional draft log-prob log q(tok | ancestors)
    std::vector<float>   cum_logprobs; // [N] cumulative path log-prob from root

    void clear() {
        token_ids.clear();
        positions.clear();
        parent_idx.clear();
        logprobs.clear();
        cum_logprobs.clear();
    }

    void reset(int32_t root_token) {
        clear();
        token_ids.push_back(root_token);
        positions.push_back(0);
        parent_idx.push_back(-1);
        logprobs.push_back(0.0f);
        cum_logprobs.push_back(0.0f);
    }

    int32_t n_nodes() const {
        return (int32_t) token_ids.size();
    }

    bool empty() const {
        return token_ids.empty();
    }

    int32_t max_node_depth() const {
        int32_t d = 0;
        for (int32_t p : positions) {
            if (p > d) {
                d = p;
            }
        }
        return d;
    }

    // Add a child node under `parent`. Returns the new node's index (or -1 on invalid parent).
    int32_t add_node(int32_t parent, int32_t token_id, float logprob = 0.0f) {
        if (parent < 0 || parent >= n_nodes()) {
            return -1;
        }
        const int32_t idx   = n_nodes();
        const int32_t depth = positions[(size_t) parent] + 1;
        const float   cum   = cum_logprobs[(size_t) parent] + logprob;

        token_ids.push_back(token_id);
        positions.push_back(depth);
        parent_idx.push_back(parent);
        logprobs.push_back(logprob);
        cum_logprobs.push_back(cum);
        return idx;
    }

    // Returns true iff `anc == node` or `anc` is a strict ancestor of `node`.
    bool is_ancestor(int32_t anc, int32_t node) const {
        const int32_t N = n_nodes();
        if (anc < 0 || anc >= N || node < 0 || node >= N) {
            return false;
        }
        int32_t cur = node;
        while (cur >= 0) {
            if (cur == anc) {
                return true;
            }
            if (cur < anc) {
                // Topological invariant: parent_idx[cur] < cur, so anc cannot be reached above cur.
                return false;
            }
            cur = parent_idx[(size_t) cur];
        }
        return false;
    }

    // Validate rooted DAG, topological ordering, depth consistency, and sibling token uniqueness.
    bool is_valid() const {
        const size_t N = token_ids.size();
        if (N == 0 ||
            positions.size() != N ||
            parent_idx.size() != N ||
            logprobs.size() != N ||
            cum_logprobs.size() != N) {
            return false;
        }
        if (parent_idx[0] != -1 || positions[0] != 0) {
            return false;
        }
        std::vector<std::unordered_set<int32_t>> child_tokens(N);
        for (size_t i = 1; i < N; ++i) {
            const int32_t p = parent_idx[i];
            if (p < 0 || (size_t) p >= i) {
                return false; // violates topological order or rooted tree invariant
            }
            if (positions[i] != positions[(size_t) p] + 1) {
                return false;
            }
            if (!child_tokens[(size_t) p].insert(token_ids[i]).second) {
                return false; // duplicate sibling token under same parent
            }
        }
        return true;
    }

    // Node indices from root (0) down to `node_idx` inclusive.
    std::vector<int32_t> path_to_node(int32_t node_idx) const {
        std::vector<int32_t> path;
        if (node_idx < 0 || node_idx >= n_nodes()) {
            return path;
        }
        int32_t cur = node_idx;
        while (cur >= 0) {
            path.push_back(cur);
            cur = parent_idx[(size_t) cur];
        }
        std::reverse(path.begin(), path.end());
        return path;
    }

    // Direct child node indices of `node_idx` in topological order.
    std::vector<int32_t> children_of(int32_t node_idx) const {
        std::vector<int32_t> kids;
        const int32_t N = n_nodes();
        if (node_idx < 0 || node_idx >= N) {
            return kids;
        }
        for (int32_t i = node_idx + 1; i < N; ++i) {
            if (parent_idx[(size_t) i] == node_idx) {
                kids.push_back(i);
            }
        }
        return kids;
    }

    // Dynamic best-first speculative tree expansion (EAGLE-3 style):
    //   `logits_fn(const llama_spec_tree & tree, int32_t node_idx, std::vector<float> & out_logits)`
    //   fills `out_logits` with draft logits [V] conditioned on the path ending at `node_idx`.
    // Because log-probabilities are <= 0, best-first priority-queue expansion selects the
    // provably highest cumulative log-probability prefix tree up to `cfg.max_nodes` and `cfg.max_depth`
    // while strictly maintaining topological order (`parent_idx[i] < i`).
    template <typename LogitsFn>
    void expand(int32_t root_token, const llama_spec_tree_config & cfg, LogitsFn && logits_fn) {
        reset(root_token);

        const int32_t max_nodes = std::max<int32_t>(1, cfg.max_nodes);
        const int32_t max_depth = std::max<int32_t>(0, cfg.max_depth);
        const int32_t top_k     = std::max<int32_t>(1, cfg.top_k);
        if (max_nodes <= 1 || max_depth <= 0) {
            return;
        }

        struct frontier_cand {
            float   cum_logprob;
            float   logprob;
            int32_t parent;
            int32_t token;
            int32_t depth;

            bool operator<(const frontier_cand & o) const {
                if (cum_logprob != o.cum_logprob) {
                    return cum_logprob < o.cum_logprob; // max-heap by cum_logprob
                }
                if (depth != o.depth) {
                    return depth > o.depth; // prefer shallower on tie
                }
                return token > o.token; // deterministic tie-break
            }
        };

        std::priority_queue<frontier_cand> pq;
        std::vector<float> logits;
        std::vector<float> logp;

        auto expand_node = [&](int32_t node_idx) {
            const int32_t next_depth = positions[(size_t) node_idx] + 1;
            if (next_depth > max_depth) {
                return;
            }
            logits.clear();
            logits_fn(*this, node_idx, logits);
            if (logits.empty()) {
                return;
            }
            llama_spec_detail::compute_log_softmax(
                    logits.data(), (int32_t) logits.size(), cfg.draft_temp, logp);
            const auto top = llama_spec_detail::select_topk(logp, top_k);
            const float parent_cum = cum_logprobs[(size_t) node_idx];
            for (const auto & kv : top) {
                const float clp = parent_cum + kv.second;
                if (clp < cfg.min_cum_logprob) {
                    continue;
                }
                pq.push(frontier_cand{ clp, kv.second, node_idx, kv.first, next_depth });
            }
        };

        expand_node(0);

        while (n_nodes() < max_nodes && !pq.empty()) {
            const frontier_cand best = pq.top();
            pq.pop();

            if (best.cum_logprob < cfg.min_cum_logprob) {
                break;
            }
            const int32_t new_idx = add_node(best.parent, best.token, best.logprob);
            if (new_idx >= 0 && n_nodes() < max_nodes && best.depth < max_depth) {
                expand_node(new_idx);
            }
        }
    }

    // Convenience builder when depth-indexed draft logits `level_logits[d]` (d = 0..D-1, each [V])
    // are precomputed in parallel (e.g. DFlash / Medusa / multi-head draft output).
    void build_from_level_logits(
            int32_t                                 root_token,
            const std::vector<std::vector<float>> & level_logits,
            const llama_spec_tree_config &     cfg) {
        llama_spec_tree_config eff = cfg;
        eff.max_depth = std::min<int32_t>(eff.max_depth, (int32_t) level_logits.size());
        expand(root_token, eff, [&](const llama_spec_tree & tree, int32_t node_idx, std::vector<float> & out) {
            const int32_t d = tree.positions[(size_t) node_idx];
            if (d >= 0 && (size_t) d < level_logits.size()) {
                out = level_logits[(size_t) d];
            }
        });
    }

    // Build exact causal ancestor tree-attention mask in F32.
    // Layout: [n_kv, n_q] = [n_past + N, N] (row i = query node i, col j = key index j,
    // matching ggml_soft_max_ext / ggml_flash_attn_ext mask layout mask[i * (n_past + N) + j]).
    //   - Prefix KV columns [0 .. n_past-1]: 0.0f (all tree nodes attend to accepted prefix)
    //   - Tree KV columns   [n_past .. n_past+N-1]: 0.0f if key j is ancestor of query i (or j == i), else -INFINITY.
    void build_attention_mask_f32(std::vector<float> & mask_out, int32_t n_past = 0) const {
        const int32_t N    = n_nodes();
        const int32_t past = std::max<int32_t>(0, n_past);
        const int32_t n_kv = past + N;
        mask_out.assign((size_t) N * (size_t) n_kv, -INFINITY);

        for (int32_t i = 0; i < N; ++i) {
            float * row = mask_out.data() + (size_t) i * (size_t) n_kv;
            for (int32_t k = 0; k < past; ++k) {
                row[k] = 0.0f;
            }
            // Walk ancestors of node i up to root 0 in O(depth).
            int32_t cur = i;
            while (cur >= 0) {
                row[past + cur] = 0.0f;
                cur = parent_idx[(size_t) cur];
            }
        }
    }

    // Build exact causal ancestor tree-attention mask in F16 (for FlashAttention / FP16 SDPA kernels).
    void build_attention_mask_f16(std::vector<ggml_fp16_t> & mask_out, int32_t n_past = 0) const {
        std::vector<float> f32;
        build_attention_mask_f32(f32, n_past);
        mask_out.resize(f32.size());
        if (!f32.empty()) {
            ggml_fp32_to_fp16_row(f32.data(), mask_out.data(), (int64_t) f32.size());
        }
    }

    // Populate an existing allocated [n_past + N, N] mask tensor (F32 or F16, host or GPU buffer).
    void fill_attention_mask_tensor(ggml_tensor * mask_tensor, int32_t n_past = 0) const {
        if (!mask_tensor) {
            return;
        }
        const int32_t N    = n_nodes();
        const int32_t past = std::max<int32_t>(0, n_past);
        GGML_ASSERT(mask_tensor->ne[0] == (int64_t) (past + N));
        GGML_ASSERT(mask_tensor->ne[1] == (int64_t) N);

        if (mask_tensor->type == GGML_TYPE_F32) {
            std::vector<float> f32;
            build_attention_mask_f32(f32, past);
            const size_t nbytes = f32.size() * sizeof(float);
            if (mask_tensor->buffer) {
                ggml_backend_tensor_set(mask_tensor, f32.data(), 0, nbytes);
            } else if (mask_tensor->data) {
                std::memcpy(mask_tensor->data, f32.data(), nbytes);
            }
        } else if (mask_tensor->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> f16;
            build_attention_mask_f16(f16, past);
            const size_t nbytes = f16.size() * sizeof(ggml_fp16_t);
            if (mask_tensor->buffer) {
                ggml_backend_tensor_set(mask_tensor, f16.data(), 0, nbytes);
            } else if (mask_tensor->data) {
                std::memcpy(mask_tensor->data, f16.data(), nbytes);
            }
        } else {
            throw std::invalid_argument("llama_spec_tree: attention mask tensor must be F32 or F16");
        }
    }

    // Create a ggml_tensor [n_past + N, N] ready for ggml_soft_max_ext / ggml_flash_attn_ext.
    // If `ctx` allocates memory (!ggml_get_no_alloc(ctx)), fills the mask immediately;
    // otherwise marks it as a graph input for later filling via fill_attention_mask_tensor().
    ggml_tensor * build_attention_mask_tensor(
            ggml_context * ctx,
            int32_t        n_past = 0,
            ggml_type      type   = GGML_TYPE_F32) const {
        const int32_t N    = n_nodes();
        const int32_t past = std::max<int32_t>(0, n_past);
        ggml_tensor * t = ggml_new_tensor_2d(ctx, type, (int64_t) (past + N), (int64_t) N);
        ggml_set_name(t, "spec_tree_mask");
        if (!ggml_get_no_alloc(ctx)) {
            fill_attention_mask_tensor(t, past);
        } else {
            ggml_set_input(t);
        }
        return t;
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// 2. Exact Tree Rejection Sampler & Greedy / Stochastic Verifier
// ---------------------------------------------------------------------------------------------------------------------

struct llama_spec_verify_params {
    float         temperature = 0.0f;    // <= 0.0f: exact greedy; > 0.0f: exact lossless stochastic verification
    uint64_t      seed        = 42;      // RNG seed used by the convenience overload without external RNG
    const float * draft_probs = nullptr; // optional [V, N] normalized draft distributions for Leviathan/SpecInfer residual mode
};

struct llama_spec_verify_result {
    std::vector<int32_t> accepted_tokens; // [n_draft_accepted + 1]: accepted draft tokens + final bonus/correction token
    std::vector<int32_t> accepted_nodes;  // [n_draft_accepted + 1]: accepted tree node indices starting from root 0 (for KV compaction)
    int32_t              n_draft_accepted = 0;
    int32_t              bonus_token      = -1;
    int32_t              last_node_idx    = 0;
};

// Walk `tree` against target model logits `target_logits[V, N]` (node-major: node `u` is at `target_logits + u * V`):
//   - Greedy (temperature <= 0): accepts the longest path matching target argmax and appends target's bonus token.
//   - Stochastic without draft_probs (EAGLE-3 deterministic top-k tree):
//       samples from target softmax(logits/T), accepts matching child if present, else emits sampled bonus token.
//       Provably exact target distribution p(x) at every step with maximal acceptance rate sum_{c} p(x_c).
//   - Stochastic without draft_probs (EAGLE-3 / deterministic or arbitrary tree):
//       samples directly from target p; if the sampled token matches a child, accepts it and continues.
//       Lossless recovery of p(x) for ANY child set (top-k beam, fixed tree, etc.).
//   - Stochastic with draft_probs (Leviathan / SpecInfer i.i.d. stochastic draft tree):
//       REQUIRES each child c of node `cur` to have been sampled i.i.d. from `draft_probs[cur * n_vocab ..]`.
//       Maintains residual distribution r (initialized to target p), iteratively tests each child c with
//       acceptance probability min(1, r(x_c) / q(x_c)) and updates r <- norm(max(0, r - q)) on rejection,
//       sampling the bonus token from the final residual r when no child is accepted.
//       Provably lossless recovery of target distribution p(x) under i.i.d. draft sampling; callers with
//       deterministic/top-k trees MUST leave `draft_probs == nullptr`.
static inline llama_spec_verify_result llama_spec_tree_verify(
        const llama_spec_tree &          tree,
        const float *                         target_logits,
        int32_t                               n_vocab,
        const llama_spec_verify_params & params,
        std::mt19937_64 &                     rng) {
    llama_spec_verify_result res;
    const int32_t N = tree.n_nodes();
    if (N <= 0 || !target_logits || n_vocab <= 0) {
        return res;
    }

    // Build adjacency list once in O(N).
    std::vector<std::vector<int32_t>> children((size_t) N);
    for (int32_t i = 1; i < N; ++i) {
        const int32_t p = tree.parent_idx[(size_t) i];
        if (p >= 0 && p < N) {
            children[(size_t) p].push_back(i);
        }
    }

    int32_t cur = 0;
    res.accepted_nodes.push_back(0);

    std::vector<double> target_p;
    std::vector<double> residual;
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    while (true) {
        const float * cur_logits = target_logits + (size_t) cur * (size_t) n_vocab;
        const auto & kids        = children[(size_t) cur];

        if (params.temperature <= 0.0f) {
            // Greedy: exact argmax match
            int32_t best_tok = 0;
            float   best_val = cur_logits[0];
            for (int32_t v = 1; v < n_vocab; ++v) {
                if (cur_logits[v] > best_val) {
                    best_val = cur_logits[v];
                    best_tok = v;
                }
            }

            int32_t matched_child = -1;
            for (int32_t c : kids) {
                if (tree.token_ids[(size_t) c] == best_tok) {
                    matched_child = c;
                    break;
                }
            }

            res.accepted_tokens.push_back(best_tok);
            if (matched_child >= 0) {
                res.accepted_nodes.push_back(matched_child);
                res.n_draft_accepted++;
                cur = matched_child;
                continue;
            }
            res.bonus_token   = best_tok;
            res.last_node_idx = cur;
            break;
        }

        // Stochastic verification (temperature > 0)
        llama_spec_detail::compute_softmax_f64(cur_logits, n_vocab, params.temperature, target_p);

        if (params.draft_probs == nullptr) {
            // Exact deterministic-tree sampling (EAGLE-3 / top-k tree):
            // Sample directly from target p; if it lands in kids, accept that child and advance.
            const int32_t sampled = llama_spec_detail::sample_categorical(target_p, rng);
            int32_t matched_child = -1;
            for (int32_t c : kids) {
                if (tree.token_ids[(size_t) c] == sampled) {
                    matched_child = c;
                    break;
                }
            }

            res.accepted_tokens.push_back(sampled);
            if (matched_child >= 0) {
                res.accepted_nodes.push_back(matched_child);
                res.n_draft_accepted++;
                cur = matched_child;
                continue;
            }
            res.bonus_token   = sampled;
            res.last_node_idx = cur;
            break;
        }

        // Exact Leviathan / SpecInfer iterative residual rejection sampling
        residual = target_p;
        const float * q_row = params.draft_probs + (size_t) cur * (size_t) n_vocab;
        int32_t accepted_child = -1;

        for (int32_t c : kids) {
            const int32_t tok = tree.token_ids[(size_t) c];
            if (tok < 0 || tok >= n_vocab) {
                continue;
            }
            const double rv = residual[(size_t) tok];
            const double qv = std::max(0.0, (double) q_row[(size_t) tok]);
            const double u  = uni(rng);
            const bool accept = (qv <= 0.0) ? (rv > 0.0) : (u * qv < rv);
            if (accept) {
                accepted_child = c;
                break;
            }

            // Update residual r <- norm(max(0, r - q))
            double z = 0.0;
            for (int32_t v = 0; v < n_vocab; ++v) {
                const double diff = std::max(0.0, residual[(size_t) v] - std::max(0.0, (double) q_row[(size_t) v]));
                residual[(size_t) v] = diff;
                z += diff;
            }
            if (z > 1e-15) {
                const double inv_z = 1.0 / z;
                for (int32_t v = 0; v < n_vocab; ++v) {
                    residual[(size_t) v] *= inv_z;
                }
            } else {
                // Exact distribution match (r == q up to rounding): keep target_p as safe fallback
                residual = target_p;
            }
        }

        if (accepted_child >= 0) {
            res.accepted_tokens.push_back(tree.token_ids[(size_t) accepted_child]);
            res.accepted_nodes.push_back(accepted_child);
            res.n_draft_accepted++;
            cur = accepted_child;
            continue;
        }

        const int32_t bonus = llama_spec_detail::sample_categorical(residual, rng);
        res.accepted_tokens.push_back(bonus);
        res.bonus_token   = bonus;
        res.last_node_idx = cur;
        break;
    }

    return res;
}

static inline llama_spec_verify_result llama_spec_tree_verify(
        const llama_spec_tree &          tree,
        const float *                         target_logits,
        int32_t                               n_vocab,
        const llama_spec_verify_params & params = {}) {
    std::mt19937_64 rng(params.seed);
    return llama_spec_tree_verify(tree, target_logits, n_vocab, params, rng);
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. Joint Draft-Head QAT Alignment Loss (MTP / EAGLE-3 / DSpark Markov Diffusion Draft Heads)
// ---------------------------------------------------------------------------------------------------------------------

enum llama_draft_head_div_type {
    LLAMA_DRAFT_LOSS_KL  = 0, // Forward KL: KL(p_teacher || p_draft)
    LLAMA_DRAFT_LOSS_RKL = 1, // Reverse KL: KL(p_draft || p_teacher)
    LLAMA_DRAFT_LOSS_JSD = 2, // Generalized JSD: beta*KL(p_T || m) + (1-beta)*KL(p_D || m)
};

struct llama_draft_head_loss_params {
    llama_draft_head_div_type div_type         = LLAMA_DRAFT_LOSS_KL;
    float                          temperature      = 1.0f;  // distillation temperature (> 0)
    float                          jsd_beta         = 0.5f;  // mixing weight for JSD in (0, 1)
    float                          weight           = 1.0f;  // scalar loss multiplier lambda_draft
    float                          norm_eps         = 1e-5f; // RMSNorm epsilon for draft head norms
    bool                           scale_by_temp_sq = true;  // scale KL/JSD by temperature^2 (Hinton KD)
    bool                           exact_f32        = true;  // use GGML_PREC_F32 for draft head matmuls
};

// Differentiable draft head weight bundle covering MTP, EAGLE-3, and dspark_markov heads:
//   - MTP:          next_tok_embd + e_norm_w + h_norm_w + eh_proj_w [2*E, E] + out_norm_w + lm_head_w [E, V]
//   - EAGLE-3:      h_student [K*E, T] + eh_proj_w (fc_w [K*E, E]) + out_norm_w + lm_head_w [E, V]
//   - DSpark/Linear: h_student [E, T] + optional (h_norm_w / eh_proj_w / out_norm_w) + lm_head_w [E, V]
struct llama_draft_head_weights {
    ggml_tensor * next_tok_embd = nullptr; // optional [n_embd, T] previous-token embeddings (MTP)
    ggml_tensor * e_norm_w      = nullptr; // optional [n_embd] RMSNorm weight for token embeddings
    ggml_tensor * h_norm_w      = nullptr; // optional [n_embd_in] RMSNorm weight for h_student
    ggml_tensor * eh_proj_w     = nullptr; // optional [2*n_embd, n_embd] (MTP) or [n_embd_in, n_embd_out]
    ggml_tensor * out_norm_w    = nullptr; // optional [n_embd_out] pre-LM-head RMSNorm weight
    ggml_tensor * lm_head_w     = nullptr; // required [n_embd_out, V] draft output head
};

// Forward pass of a differentiable draft head given student compressed hidden states `h_student [E_in, T]`.
// Returns draft logits tensor [V, T].
static inline ggml_tensor * llama_draft_head_forward(
        ggml_context *                        ctx,
        ggml_tensor *                         h_student,
        const llama_draft_head_weights & head,
        float                                 norm_eps  = 1e-5f,
        bool                                  exact_f32 = true) {
    GGML_ASSERT(ctx && h_student && head.lm_head_w);

    ggml_tensor * h = h_student;
    if (head.h_norm_w) {
        h = ggml_mul(ctx, ggml_rms_norm(ctx, h, norm_eps), head.h_norm_w);
    }

    ggml_tensor * x = h;
    if (head.next_tok_embd) {
        ggml_tensor * e = head.next_tok_embd;
        if (head.e_norm_w) {
            e = ggml_mul(ctx, ggml_rms_norm(ctx, e, norm_eps), head.e_norm_w);
        }
        ggml_tensor * cat = ggml_concat(ctx, e, h, 0);
        GGML_ASSERT(head.eh_proj_w && "MTP draft head with next_tok_embd requires eh_proj_w");
        x = ggml_mul_mat(ctx, head.eh_proj_w, cat);
        if (exact_f32) {
            ggml_mul_mat_set_prec(x, GGML_PREC_F32);
        }
    } else if (head.eh_proj_w) {
        x = ggml_mul_mat(ctx, head.eh_proj_w, h);
        if (exact_f32) {
            ggml_mul_mat_set_prec(x, GGML_PREC_F32);
        }
    }

    if (head.out_norm_w) {
        x = ggml_mul(ctx, ggml_rms_norm(ctx, x, norm_eps), head.out_norm_w);
    }

    ggml_tensor * draft_logits = ggml_mul_mat(ctx, head.lm_head_w, x);
    if (exact_f32) {
        ggml_mul_mat_set_prec(draft_logits, GGML_PREC_F32);
    }
    return draft_logits;
}

// Token-mean KL / RKL / JSD loss between precomputed `draft_logits [V, T]` and `teacher_logits [V, T]`.
// Returns a differentiable scalar [1] ggml_tensor compatible with ggml_build_backward_expand.
static inline ggml_tensor * llama_draft_head_logits_kl_loss(
        ggml_context *                            ctx,
        ggml_tensor *                             draft_logits,
        ggml_tensor *                             teacher_logits,
        const llama_draft_head_loss_params & params = {}) {
    GGML_ASSERT(ctx && draft_logits && teacher_logits);
    GGML_ASSERT(ggml_are_same_shape(draft_logits, teacher_logits));

    const float temp = (params.temperature > 0.0f) ? params.temperature : 1.0f;
    ggml_tensor * d_scaled = (temp != 1.0f) ? ggml_scale(ctx, draft_logits,   1.0f / temp) : draft_logits;
    ggml_tensor * t_scaled = (temp != 1.0f) ? ggml_scale(ctx, teacher_logits, 1.0f / temp) : teacher_logits;

    ggml_tensor * p_t = ggml_soft_max(ctx, t_scaled);
    ggml_tensor * loss = nullptr;

    if (params.div_type == LLAMA_DRAFT_LOSS_KL) {
        // Exact forward KL(p_T || p_D) = H(p_T, p_D) - H(p_T) >= 0 with numerically stable cross_entropy_loss_back.
        loss = ggml_sub(ctx,
                ggml_cross_entropy_loss(ctx, d_scaled, p_t),
                ggml_cross_entropy_loss(ctx, t_scaled, p_t));
    } else {
        const float inv_t = 1.0f / (float) std::max<int64_t>(1, ggml_nrows(d_scaled));
        const float eps   = 1e-7f;
        ggml_tensor * p_d   = ggml_soft_max(ctx, d_scaled);
        ggml_tensor * p_t_c = ggml_clamp(ctx, p_t, eps, 1.0f);
        ggml_tensor * p_d_c = ggml_clamp(ctx, p_d, eps, 1.0f);

        if (params.div_type == LLAMA_DRAFT_LOSS_RKL) {
            ggml_tensor * term = ggml_mul(ctx, p_d, ggml_sub(ctx, ggml_log(ctx, p_d_c), ggml_log(ctx, p_t_c)));
            loss = ggml_scale(ctx, ggml_sum(ctx, term), inv_t);
        } else {
            // Generalized JSD: beta * KL(p_T || m) + (1 - beta) * KL(p_D || m)
            const float b = std::max(1e-4f, std::min(1.0f - 1e-4f, params.jsd_beta));
            ggml_tensor * m     = ggml_add(ctx, ggml_scale(ctx, p_t, b), ggml_scale(ctx, p_d, 1.0f - b));
            ggml_tensor * log_m = ggml_log(ctx, ggml_clamp(ctx, m, eps, 1.0f));
            ggml_tensor * kl_tm = ggml_mul(ctx, p_t, ggml_sub(ctx, ggml_log(ctx, p_t_c), log_m));
            ggml_tensor * kl_dm = ggml_mul(ctx, p_d, ggml_sub(ctx, ggml_log(ctx, p_d_c), log_m));
            ggml_tensor * total = ggml_add(ctx, ggml_scale(ctx, kl_tm, b), ggml_scale(ctx, kl_dm, 1.0f - b));
            loss = ggml_scale(ctx, ggml_sum(ctx, total), inv_t);
        }
    }

    float scale = params.weight;
    if (params.scale_by_temp_sq && temp != 1.0f) {
        scale *= temp * temp;
    }
    if (scale != 1.0f) {
        loss = ggml_scale(ctx, loss, scale);
    }
    return loss;
}

// Joint Draft-Head QAT Alignment Loss:
// Projects student's compressed hidden states `h_student` through the draft head (MTP / EAGLE-3 / DSpark)
// and computes KL / RKL / JSD divergence against target `teacher_logits [V, T]`.
static inline ggml_tensor * llama_draft_head_kl_loss(
        ggml_context *                            ctx,
        ggml_tensor *                             h_student,
        const llama_draft_head_weights &     head,
        ggml_tensor *                             teacher_logits,
        const llama_draft_head_loss_params & params           = {},
        ggml_tensor **                            out_draft_logits = nullptr) {
    ggml_tensor * draft_logits = llama_draft_head_forward(
            ctx, h_student, head, params.norm_eps, params.exact_f32);
    if (out_draft_logits) {
        *out_draft_logits = draft_logits;
    }
    return llama_draft_head_logits_kl_loss(ctx, draft_logits, teacher_logits, params);
}

// Shorthand overload for a direct linear draft head `draft_lm_head_w [n_embd, V]`.
static inline ggml_tensor * llama_draft_head_kl_loss(
        ggml_context *                            ctx,
        ggml_tensor *                             h_student,
        ggml_tensor *                             draft_lm_head_w,
        ggml_tensor *                             teacher_logits,
        const llama_draft_head_loss_params & params           = {},
        ggml_tensor **                            out_draft_logits = nullptr) {
    llama_draft_head_weights head;
    head.lm_head_w = draft_lm_head_w;
    return llama_draft_head_kl_loss(ctx, h_student, head, teacher_logits, params, out_draft_logits);
}
