#include "server-spec-escalate.h"

#include "log.h"

#ifdef LLAMA_USE_HTTPLIB
#include "http.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>
#include <utility>

namespace {

static std::string normalize_verify_tree_path(const std::string & base_path) {
    static const std::string k_suffix = "/v1/spec/verify-tree";
    std::string p = base_path;
    while (p.size() > 1 && p.back() == '/') {
        p.pop_back();
    }
    if (p == "/") {
        p.clear();
    }
    if (p.size() >= k_suffix.size() &&
        p.compare(p.size() - k_suffix.size(), k_suffix.size(), k_suffix) == 0) {
        return p;
    }
    return p + k_suffix;
}

static bool decode_linear_tokens(
        llama_context *         ctx,
        const std::vector<int32_t> & tokens,
        int32_t                      start_idx,
        int32_t                      start_pos,
        llama_seq_id            seq_id,
        bool                         last_logits) {
    if (!ctx) {
        return false;
    }
    const int32_t total = (int32_t) tokens.size();
    if (start_idx >= total) {
        return true;
    }

    const int32_t n_batch_max = std::max<int32_t>(1, (int32_t) llama_n_batch(ctx));
    int32_t       idx         = start_idx;
    int32_t       pos         = start_pos;

    while (idx < total) {
        const int32_t chunk = std::min<int32_t>(n_batch_max, total - idx);
        llama_batch batch = llama_batch_init(chunk, 0, 1);
        for (int32_t j = 0; j < chunk; ++j) {
            const bool want_logits = last_logits && (idx + j + 1 == total);
            common_batch_add(batch, (llama_token) tokens[(size_t) (idx + j)], (llama_pos) (pos + j), { seq_id }, want_logits);
        }
        const int ret = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (ret != 0) {
            return false;
        }
        idx += chunk;
        pos += chunk;
    }

    return true;
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Wire Protocol: POST /v1/spec/verify-tree
// ---------------------------------------------------------------------------------------------------------------------

json server_spec_verify_tree_request_to_json(const server_spec_verify_tree_request & req) {
    return json {
        {"prefix_tokens", req.prefix_tokens},
        {"tree_tokens",   req.tree_tokens},
        {"tree_parents",  req.tree_parents},
        {"top_k",         req.top_k},
    };
}

bool server_spec_verify_tree_request_from_json(
        const json &                      j,
        server_spec_verify_tree_request & out,
        std::string &                     err) {
    out = server_spec_verify_tree_request{};
    err.clear();

    if (!j.is_object()) {
        err = "request body must be a JSON object";
        return false;
    }

    if (j.contains("prefix_tokens") && !j.at("prefix_tokens").is_null()) {
        if (!j.at("prefix_tokens").is_array()) {
            err = "'prefix_tokens' must be an array of integers";
            return false;
        }
        out.prefix_tokens.reserve(j.at("prefix_tokens").size());
        for (const auto & v : j.at("prefix_tokens")) {
            if (!v.is_number_integer()) {
                err = "'prefix_tokens' entries must be integers";
                return false;
            }
            out.prefix_tokens.push_back(v.get<int32_t>());
        }
    }

    if (!j.contains("tree_tokens") || !j.at("tree_tokens").is_array() || j.at("tree_tokens").empty()) {
        err = "'tree_tokens' must be a non-empty array of integers";
        return false;
    }
    if (!j.contains("tree_parents") || !j.at("tree_parents").is_array()) {
        err = "'tree_parents' must be an array of integers";
        return false;
    }

    const auto & jt = j.at("tree_tokens");
    const auto & jp = j.at("tree_parents");
    if (jt.size() != jp.size()) {
        err = "'tree_tokens' and 'tree_parents' must have the same length";
        return false;
    }

    out.tree_tokens.reserve(jt.size());
    out.tree_parents.reserve(jp.size());
    for (size_t i = 0; i < jt.size(); ++i) {
        if (!jt[i].is_number_integer() || !jp[i].is_number_integer()) {
            err = "'tree_tokens' and 'tree_parents' entries must be integers";
            return false;
        }
        out.tree_tokens.push_back(jt[i].get<int32_t>());
        out.tree_parents.push_back(jp[i].get<int32_t>());
    }

    if (j.contains("top_k") && !j.at("top_k").is_null()) {
        if (!j.at("top_k").is_number_integer()) {
            err = "'top_k' must be an integer";
            return false;
        }
        out.top_k = j.at("top_k").get<int32_t>();
    }

    // Validate tree topology early
    llama_spec_tree check_tree;
    if (!server_spec_tree_from_arrays(out.tree_tokens, out.tree_parents, check_tree, err)) {
        return false;
    }

    return true;
}

json server_spec_verify_tree_response_to_json(const server_spec_verify_tree_response & resp) {
    if (resp.is_dense) {
        return json {
            {"n_vocab",  resp.n_vocab},
            {"n_nodes",  resp.n_nodes},
            {"encoding", "dense"},
            {"logits",   resp.dense_logits},
        };
    }

    json nodes = json::array();
    for (const auto & n : resp.sparse_nodes) {
        nodes.push_back(json {
            {"floor",   n.floor},
            {"indices", n.indices},
            {"values",  n.values},
        });
    }

    return json {
        {"n_vocab",  resp.n_vocab},
        {"n_nodes",  resp.n_nodes},
        {"encoding", "sparse_topk"},
        {"nodes",    std::move(nodes)},
    };
}

bool server_spec_verify_tree_response_from_json(
        const json &                       j,
        server_spec_verify_tree_response & out,
        std::string &                      err) {
    out = server_spec_verify_tree_response{};
    err.clear();

    if (!j.is_object()) {
        err = "verify-tree response must be a JSON object";
        return false;
    }
    if (!j.contains("n_vocab") || !j.at("n_vocab").is_number_integer() ||
        !j.contains("n_nodes") || !j.at("n_nodes").is_number_integer()) {
        err = "verify-tree response missing integer 'n_vocab' or 'n_nodes'";
        return false;
    }

    out.n_vocab = j.at("n_vocab").get<int32_t>();
    out.n_nodes = j.at("n_nodes").get<int32_t>();
    if (out.n_vocab <= 0 || out.n_nodes <= 0) {
        err = "verify-tree response has non-positive 'n_vocab' or 'n_nodes'";
        return false;
    }

    const std::string encoding = j.value("encoding", j.contains("logits") ? "dense" : "sparse_topk");
    if (encoding == "dense") {
        if (!j.contains("logits") || !j.at("logits").is_array()) {
            err = "dense verify-tree response missing 'logits' array";
            return false;
        }
        const auto & arr = j.at("logits");
        const size_t expected = (size_t) out.n_nodes * (size_t) out.n_vocab;
        if (arr.size() != expected) {
            err = "dense verify-tree response 'logits' length mismatch";
            return false;
        }
        out.is_dense = true;
        out.dense_logits.reserve(expected);
        for (const auto & v : arr) {
            if (!v.is_number()) {
                err = "dense verify-tree 'logits' entries must be numbers";
                return false;
            }
            out.dense_logits.push_back(v.get<float>());
        }
        return true;
    }

    if (encoding == "sparse_topk") {
        if (!j.contains("nodes") || !j.at("nodes").is_array()) {
            err = "sparse verify-tree response missing 'nodes' array";
            return false;
        }
        const auto & arr = j.at("nodes");
        if ((int32_t) arr.size() != out.n_nodes) {
            err = "sparse verify-tree response 'nodes' length != 'n_nodes'";
            return false;
        }
        out.is_dense = false;
        out.sparse_nodes.resize((size_t) out.n_nodes);
        for (int32_t u = 0; u < out.n_nodes; ++u) {
            const auto & nj = arr[(size_t) u];
            if (!nj.is_object() ||
                !nj.contains("indices") || !nj.at("indices").is_array() ||
                !nj.contains("values")  || !nj.at("values").is_array()) {
                err = "sparse verify-tree node missing 'indices' or 'values' array";
                return false;
            }
            const auto & idx_arr = nj.at("indices");
            const auto & val_arr = nj.at("values");
            if (idx_arr.size() != val_arr.size()) {
                err = "sparse verify-tree node 'indices' and 'values' length mismatch";
                return false;
            }
            auto & dst = out.sparse_nodes[(size_t) u];
            if (nj.contains("floor")) {
                if (!nj.at("floor").is_number()) {
                    err = "sparse verify-tree node 'floor' must be a number";
                    return false;
                }
                dst.floor = nj.at("floor").get<float>();
            } else {
                dst.floor = -1e4f;
            }
            dst.indices.reserve(idx_arr.size());
            dst.values.reserve(val_arr.size());
            for (size_t k = 0; k < idx_arr.size(); ++k) {
                if (!idx_arr[k].is_number_integer() || !val_arr[k].is_number()) {
                    err = "sparse verify-tree node entries have invalid type";
                    return false;
                }
                dst.indices.push_back(idx_arr[k].get<int32_t>());
                dst.values.push_back(val_arr[k].get<float>());
            }
        }
        return true;
    }

    err = "unknown verify-tree response encoding: " + encoding;
    return false;
}

server_spec_verify_tree_response server_spec_pack_verify_logits(
        const float * logits,
        int32_t       n_nodes,
        int32_t       n_vocab,
        int32_t       top_k) {
    server_spec_verify_tree_response resp;
    resp.n_vocab = n_vocab;
    resp.n_nodes = n_nodes;

    if (!logits || n_nodes <= 0 || n_vocab <= 0) {
        return resp;
    }

    if (top_k <= 0 || top_k >= n_vocab) {
        resp.is_dense = true;
        resp.dense_logits.assign(logits, logits + (size_t) n_nodes * (size_t) n_vocab);
        return resp;
    }

    resp.is_dense = false;
    resp.sparse_nodes.resize((size_t) n_nodes);

    std::vector<std::pair<float, int32_t>> items((size_t) n_vocab);
    for (int32_t u = 0; u < n_nodes; ++u) {
        const float * row = logits + (size_t) u * (size_t) n_vocab;
        float min_val = std::numeric_limits<float>::infinity();
        for (int32_t v = 0; v < n_vocab; ++v) {
            const float lv = std::isfinite(row[v]) ? row[v] : -1e4f;
            items[(size_t) v] = { lv, v };
            if (lv < min_val) {
                min_val = lv;
            }
        }

        auto cmp = [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
            if (a.first != b.first) {
                return a.first > b.first;
            }
            return a.second < b.second;
        };

        std::partial_sort(items.begin(), items.begin() + top_k, items.end(), cmp);

        const float kth_val = items[(size_t) (top_k - 1)].first;
        const float floor_val = std::max<float>(-1e4f, std::min<float>(min_val, kth_val - 20.0f));

        auto & node = resp.sparse_nodes[(size_t) u];
        node.floor = std::isfinite(floor_val) ? floor_val : -1e4f;
        node.indices.resize((size_t) top_k);
        node.values.resize((size_t) top_k);
        for (int32_t k = 0; k < top_k; ++k) {
            node.indices[(size_t) k] = items[(size_t) k].second;
            node.values[(size_t) k]  = items[(size_t) k].first;
        }
    }

    return resp;
}

bool server_spec_unpack_verify_logits(
        const server_spec_verify_tree_response & resp,
        int32_t                                  expected_n_nodes,
        int32_t                                  expected_n_vocab,
        std::vector<float> &                     out_logits,
        std::string &                            err) {
    err.clear();
    if (resp.n_nodes != expected_n_nodes || resp.n_vocab != expected_n_vocab) {
        err = "verify-tree response shape mismatch (got " +
              std::to_string(resp.n_nodes) + "x" + std::to_string(resp.n_vocab) +
              ", expected " + std::to_string(expected_n_nodes) + "x" + std::to_string(expected_n_vocab) + ")";
        return false;
    }

    const size_t total = (size_t) expected_n_nodes * (size_t) expected_n_vocab;
    if (resp.is_dense) {
        if (resp.dense_logits.size() != total) {
            err = "dense verify-tree logits buffer size mismatch";
            return false;
        }
        out_logits = resp.dense_logits;
        return true;
    }

    if ((int32_t) resp.sparse_nodes.size() != expected_n_nodes) {
        err = "sparse verify-tree nodes count mismatch";
        return false;
    }

    out_logits.resize(total);
    for (int32_t u = 0; u < expected_n_nodes; ++u) {
        const auto & node = resp.sparse_nodes[(size_t) u];
        float * row = out_logits.data() + (size_t) u * (size_t) expected_n_vocab;
        std::fill(row, row + expected_n_vocab, std::isfinite(node.floor) ? node.floor : -1e4f);
        const size_t n_ent = std::min(node.indices.size(), node.values.size());
        for (size_t k = 0; k < n_ent; ++k) {
            const int32_t tok = node.indices[k];
            if (tok >= 0 && tok < expected_n_vocab) {
                row[tok] = node.values[k];
            }
        }
    }
    return true;
}

bool server_spec_tree_from_arrays(
        const std::vector<int32_t> & tree_tokens,
        const std::vector<int32_t> & tree_parents,
        llama_spec_tree &       out_tree,
        std::string &                err) {
    out_tree.clear();
    err.clear();

    if (tree_tokens.empty() || tree_tokens.size() != tree_parents.size()) {
        err = "tree_tokens must be non-empty and match tree_parents length";
        return false;
    }
    if (tree_parents[0] != -1) {
        err = "tree_parents[0] must be -1 (root node)";
        return false;
    }

    out_tree.reset(tree_tokens[0]);
    for (size_t i = 1; i < tree_tokens.size(); ++i) {
        const int32_t p = tree_parents[i];
        if (p < 0 || (size_t) p >= i) {
            err = "tree_parents violates topological ordering at node " + std::to_string(i);
            out_tree.clear();
            return false;
        }
        if (out_tree.add_node(p, tree_tokens[i], 0.0f) < 0) {
            err = "failed to add tree node " + std::to_string(i);
            out_tree.clear();
            return false;
        }
    }

    // Note: allow duplicate sibling tokens for stochastic i.i.d. residual trees if ever sent over wire;
    // verify basic structural invariants here.
    if (out_tree.n_nodes() != (int32_t) tree_tokens.size()) {
        err = "constructed tree node count mismatch";
        out_tree.clear();
        return false;
    }
    return true;
}

bool server_spec_http_verify_tree(
        const std::string &                     verifier_url,
        const std::string &                     api_key,
        const server_spec_verify_tree_request & req,
        int32_t                                 timeout_ms,
        server_spec_verify_tree_response &      out_resp,
        std::string &                           err) {
    err.clear();
#ifndef LLAMA_USE_HTTPLIB
    (void) verifier_url;
    (void) api_key;
    (void) req;
    (void) timeout_ms;
    (void) out_resp;
    err = "remote HTTP verifier requires LLAMA_HTTPLIB=ON";
    return false;
#else
    if (verifier_url.empty()) {
        err = "verifier_url is empty";
        return false;
    }

    try {
        std::string full_url = verifier_url;
        if (full_url.find("://") == std::string::npos) {
            full_url = "http://" + full_url;
        }

        common_http_url parts = common_http_parse_url(full_url);
        if (parts.host.empty()) {
            err = "invalid verifier URL (empty host): " + verifier_url;
            return false;
        }

#ifndef CPPHTTPLIB_OPENSSL_SUPPORT
        if (parts.scheme == "https") {
            err = "HTTPS verifier URL requested but OpenSSL support is disabled";
            return false;
        }
#endif

        httplib::Client cli(parts.scheme + "://" + parts.host);
        if (!parts.user.empty()) {
            cli.set_basic_auth(parts.user, parts.password);
        }

        const int32_t clamped_ms = std::max<int32_t>(100, timeout_ms);
        const time_t  sec        = clamped_ms / 1000;
        const time_t  usec       = (clamped_ms % 1000) * 1000;
        cli.set_connection_timeout(sec, usec);
        cli.set_read_timeout(sec, usec);
        cli.set_write_timeout(sec, usec);
        cli.set_keep_alive(true);

        httplib::Headers headers;
        if (!api_key.empty()) {
            headers.emplace("Authorization", "Bearer " + api_key);
        }

        const std::string endpoint = normalize_verify_tree_path(parts.path);
        const std::string payload  = server_spec_verify_tree_request_to_json(req).dump(-1, ' ', false, json::error_handler_t::replace);

        auto res = cli.Post(endpoint, headers, payload, "application/json");
        if (!res) {
            err = "HTTP POST " + parts.scheme + "://" + parts.host + endpoint +
                  " failed: " + httplib::to_string(res.error());
            return false;
        }
        if (res->status != 200) {
            err = "remote verifier returned HTTP " + std::to_string(res->status);
            if (!res->body.empty()) {
                err += ": " + res->body.substr(0, 256);
            }
            return false;
        }

        const json resp_json = json::parse(res->body);
        if (!server_spec_verify_tree_response_from_json(resp_json, out_resp, err)) {
            return false;
        }
        return true;
    } catch (const std::exception & e) {
        err = std::string("remote verifier error: ") + e.what();
        return false;
    }
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// Telemetry & Silver-Bullet / OPDVR Divergence JSONL Logger
// ---------------------------------------------------------------------------------------------------------------------

json spec_escalate_stats_to_json(const llama_spec_escalate_stats & stats) {
    return json {
        {"verify_calls",              stats.verify_calls},
        {"total_tokens",              stats.total_tokens},
        {"draft_steps",               stats.draft_steps},
        {"total_draft_accepted",      stats.total_draft_accepted},
        {"total_draft_evaluated",     stats.total_draft_evaluated},
        {"total_tree_nodes_verified", stats.total_tree_nodes_verified},
        {"acceptance_rate",           stats.acceptance_rate},
        {"mean_accepted_per_verify",  stats.mean_accepted_per_verify},
        {"current_draft_depth",       stats.current_draft_depth},
        {"last_draft_depth",          stats.last_draft_depth},
        {"divergence_events",         stats.divergence_events},
        {"rejection_events",          stats.rejection_events},
        {"tree_rescued_divergences",  stats.tree_rescued_divergences},
        {"effective_speedup_est",     stats.effective_speedup_est},
        {"total_draft_time_ms",       stats.total_draft_time_us / 1000.0},
        {"total_verify_time_ms",      stats.total_verify_time_us / 1000.0},
        {"total_commit_time_ms",      stats.total_commit_time_us / 1000.0},
    };
}

server_spec_divergence_logger::server_spec_divergence_logger(const std::string & path)
    : path_(path) {
}

server_spec_divergence_logger::~server_spec_divergence_logger() {
    std::lock_guard<std::mutex> lock(mtx_);
    if (ofs_.is_open()) {
        ofs_.flush();
        ofs_.close();
    }
}

bool server_spec_divergence_logger::log(
        const llama_spec_divergence_event & ev,
        int32_t                                  slot_id,
        const std::string &                      model_name) {
    if (path_.empty()) {
        return false;
    }

    json row = {
        {"position",             ev.position},
        {"node_depth",           ev.node_depth},
        {"draft_token",          ev.draft_token},
        {"verifier_token",       ev.verifier_token},
        {"verifier_argmax",      ev.verifier_argmax},
        {"draft_prob_at_ver",    ev.draft_prob_at_ver},
        {"verifier_prob_at_ver", ev.verifier_prob_at_ver},
        {"kl_div",               ev.kl_div},
        {"accepted_via_branch",  ev.accepted_via_branch},
    };
    if (slot_id >= 0) {
        row["slot_id"] = slot_id;
    }
    if (!model_name.empty()) {
        row["model"] = model_name;
    }

    const std::string line = row.dump(-1, ' ', false, json::error_handler_t::replace);

    std::lock_guard<std::mutex> lock(mtx_);
    if (!ofs_.is_open()) {
        ofs_.open(path_, std::ios::out | std::ios::app);
        if (!ofs_.is_open()) {
            LOG_WRN("%s: failed to open divergence log '%s'\n", __func__, path_.c_str());
            return false;
        }
    }
    ofs_ << line << '\n';
    ofs_.flush();
    if (!ofs_.good()) {
        return false;
    }
    written_++;
    return true;
}

uint64_t server_spec_divergence_logger::events_written() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return written_;
}

// ---------------------------------------------------------------------------------------------------------------------
// Batched Tree Evaluation & KV Commit/Rollback Helpers on `llama_context`
// ---------------------------------------------------------------------------------------------------------------------

bool server_spec_eval_tree_on_context(
        llama_context *                   ctx,
        const llama_spec_tree &           tree,
        int32_t                                n_past,
        const std::vector<llama_seq_id> & avail_seq_ids,
        int32_t                                n_vocab,
        std::vector<float> &                   out_logits,
        server_spec_tree_eval_state *          out_state) {
    if (!ctx || tree.empty() || avail_seq_ids.empty() || n_vocab <= 0 || n_past < 0) {
        return false;
    }

    const int32_t N = tree.n_nodes();
    std::vector<bool> has_child((size_t) N, false);
    for (int32_t i = 1; i < N; ++i) {
        const int32_t p = tree.parent_idx[(size_t) i];
        if (p < 0 || p >= i) {
            return false;
        }
        has_child[(size_t) p] = true;
    }

    std::vector<int32_t> leaves;
    leaves.reserve((size_t) N);
    for (int32_t i = 0; i < N; ++i) {
        if (!has_child[(size_t) i]) {
            leaves.push_back(i);
        }
    }
    if (leaves.empty()) {
        return false;
    }

    const int32_t L = (int32_t) leaves.size();
    llama_memory_t mem      = llama_get_memory(ctx);
    const llama_seq_id base_seq = avail_seq_ids[0];
    const int32_t n_batch_max        = (int32_t) llama_n_batch(ctx);

    // Fast path: evaluate the ENTIRE speculative tree in ONE batched `llama_decode` call
    // when enough sequence IDs are available (L <= avail_seq_ids.size()) and N fits in n_batch.
    if (L <= (int32_t) avail_seq_ids.size() && N <= n_batch_max) {
        std::vector<std::vector<int32_t>> node_leaf_indices((size_t) N);
        for (int32_t k = 0; k < L; ++k) {
            int32_t cur = leaves[(size_t) k];
            while (cur >= 0) {
                node_leaf_indices[(size_t) cur].push_back(k);
                cur = tree.parent_idx[(size_t) cur];
            }
        }

        std::vector<llama_seq_id> leaf_seq_ids(avail_seq_ids.begin(), avail_seq_ids.begin() + L);

        // Clear any trailing entries beyond n_past on base_seq and clone prefix KV [0 .. n_past)
        // onto temporary branch sequences leaf_seq_ids[1 .. L - 1].
        llama_memory_seq_rm(mem, base_seq, (llama_pos) n_past, -1);
        for (int32_t k = 1; k < L; ++k) {
            llama_memory_seq_rm(mem, leaf_seq_ids[(size_t) k], -1, -1);
            if (n_past > 0) {
                llama_memory_seq_cp(mem, base_seq, leaf_seq_ids[(size_t) k], 0, (llama_pos) n_past);
            }
        }

        llama_batch batch = llama_batch_init(N, 0, L);
        std::vector<llama_seq_id> seqs;
        seqs.reserve((size_t) L);
        for (int32_t u = 0; u < N; ++u) {
            seqs.clear();
            for (int32_t k : node_leaf_indices[(size_t) u]) {
                seqs.push_back(leaf_seq_ids[(size_t) k]);
            }
            common_batch_add(
                    batch,
                    (llama_token) tree.token_ids[(size_t) u],
                    (llama_pos) (n_past + tree.positions[(size_t) u]),
                    seqs,
                    true);
        }

        const int ret = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (ret != 0) {
            llama_memory_seq_rm(mem, base_seq, (llama_pos) n_past, -1);
            for (int32_t k = 1; k < L; ++k) {
                llama_memory_seq_rm(mem, leaf_seq_ids[(size_t) k], -1, -1);
            }
            return false;
        }

        out_logits.resize((size_t) N * (size_t) n_vocab);
        for (int32_t u = 0; u < N; ++u) {
            const float * row = llama_get_logits_ith(ctx, u);
            if (!row) {
                return false;
            }
            std::memcpy(
                    out_logits.data() + (size_t) u * (size_t) n_vocab,
                    row,
                    (size_t) n_vocab * sizeof(float));
        }

        if (out_state) {
            out_state->used_multi_seq = true;
            out_state->leaf_seq_ids   = std::move(leaf_seq_ids);
            out_state->node_first_leaf.resize((size_t) N);
            for (int32_t u = 0; u < N; ++u) {
                out_state->node_first_leaf[(size_t) u] = node_leaf_indices[(size_t) u][0];
            }
            out_state->last_seq_path.clear();
        }
        return true;
    }

    // Fallback path when fewer sequence IDs are available than tree leaves (e.g. --parallel 1
    // with branching tree): exact LCA-incremental evaluation on `base_seq`.
    llama_memory_seq_rm(mem, base_seq, (llama_pos) n_past, -1);
    out_logits.assign((size_t) N * (size_t) n_vocab, 0.0f);

    std::vector<bool>    evaluated((size_t) N, false);
    std::vector<int32_t> cur_path;

    for (int32_t leaf_idx : leaves) {
        const std::vector<int32_t> path = tree.path_to_node(leaf_idx);
        int32_t lcp = 0;
        const int32_t lim = (int32_t) std::min(cur_path.size(), path.size());
        while (lcp < lim && cur_path[(size_t) lcp] == path[(size_t) lcp]) {
            ++lcp;
        }

        if (lcp < (int32_t) cur_path.size()) {
            llama_memory_seq_rm(mem, base_seq, (llama_pos) (n_past + lcp), -1);
            cur_path.resize((size_t) lcp);
        }

        const int32_t suffix_len = (int32_t) path.size() - lcp;
        if (suffix_len > 0) {
            llama_batch batch = llama_batch_init(suffix_len, 0, 1);
            for (int32_t j = 0; j < suffix_len; ++j) {
                const int32_t u = path[(size_t) (lcp + j)];
                common_batch_add(
                        batch,
                        (llama_token) tree.token_ids[(size_t) u],
                        (llama_pos) (n_past + tree.positions[(size_t) u]),
                        { base_seq },
                        !evaluated[(size_t) u]);
            }
            const int ret = llama_decode(ctx, batch);
            llama_batch_free(batch);
            if (ret != 0) {
                llama_memory_seq_rm(mem, base_seq, (llama_pos) n_past, -1);
                return false;
            }
            for (int32_t j = 0; j < suffix_len; ++j) {
                const int32_t u = path[(size_t) (lcp + j)];
                if (!evaluated[(size_t) u]) {
                    const float * row = llama_get_logits_ith(ctx, j);
                    if (!row) {
                        return false;
                    }
                    std::memcpy(
                            out_logits.data() + (size_t) u * (size_t) n_vocab,
                            row,
                            (size_t) n_vocab * sizeof(float));
                    evaluated[(size_t) u] = true;
                }
            }
            cur_path = path;
        }
    }

    if (out_state) {
        out_state->used_multi_seq = false;
        out_state->leaf_seq_ids.clear();
        out_state->node_first_leaf.clear();
        out_state->last_seq_path = std::move(cur_path);
    }
    return true;
}

bool server_spec_commit_tree_on_context(
        llama_context *                ctx,
        const llama_spec_tree &        tree,
        const std::vector<int32_t> &        accepted_nodes,
        int32_t                             n_past,
        llama_seq_id                   base_seq_id,
        const server_spec_tree_eval_state & eval_state) {
    if (!ctx || accepted_nodes.empty()) {
        return false;
    }

    llama_memory_t mem = llama_get_memory(ctx);
    const int32_t M         = (int32_t) accepted_nodes.size();

    if (eval_state.used_multi_seq) {
        const int32_t last_node = accepted_nodes.back();
        if (last_node < 0 || (size_t) last_node >= eval_state.node_first_leaf.size()) {
            return false;
        }
        const int32_t leaf_idx = eval_state.node_first_leaf[(size_t) last_node];
        if (leaf_idx < 0 || (size_t) leaf_idx >= eval_state.leaf_seq_ids.size()) {
            return false;
        }
        const llama_seq_id keep_seq = eval_state.leaf_seq_ids[(size_t) leaf_idx];

        if (keep_seq != base_seq_id) {
            llama_memory_seq_rm(mem, base_seq_id, (llama_pos) n_past, -1);
            llama_memory_seq_cp(mem, keep_seq, base_seq_id, (llama_pos) n_past, (llama_pos) (n_past + M));
        } else {
            llama_memory_seq_rm(mem, base_seq_id, (llama_pos) (n_past + M), -1);
        }

        for (size_t k = 1; k < eval_state.leaf_seq_ids.size(); ++k) {
            llama_memory_seq_rm(mem, eval_state.leaf_seq_ids[k], -1, -1);
        }
        return true;
    }

    // Single-seq LCA rollback + minimal commit decode
    int32_t lcp = 0;
    const int32_t lim = (int32_t) std::min(eval_state.last_seq_path.size(), accepted_nodes.size());
    while (lcp < lim && eval_state.last_seq_path[(size_t) lcp] == accepted_nodes[(size_t) lcp]) {
        ++lcp;
    }
    if (lcp < (int32_t) eval_state.last_seq_path.size()) {
        llama_memory_seq_rm(mem, base_seq_id, (llama_pos) (n_past + lcp), -1);
    }
    if (lcp < M) {
        std::vector<int32_t> suffix;
        suffix.reserve((size_t) (M - lcp));
        for (int32_t i = lcp; i < M; ++i) {
            suffix.push_back(tree.token_ids[(size_t) accepted_nodes[(size_t) i]]);
        }
        if (!decode_linear_tokens(ctx, suffix, 0, n_past + lcp, base_seq_id, false)) {
            return false;
        }
    }
    return true;
}

void server_spec_discard_tree_on_context(
        llama_context *                ctx,
        int32_t                             n_past,
        llama_seq_id                   base_seq_id,
        const server_spec_tree_eval_state & eval_state) {
    if (!ctx) {
        return;
    }
    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_seq_rm(mem, base_seq_id, (llama_pos) n_past, -1);
    if (eval_state.used_multi_seq) {
        for (size_t k = 1; k < eval_state.leaf_seq_ids.size(); ++k) {
            llama_memory_seq_rm(mem, eval_state.leaf_seq_ids[k], -1, -1);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// server_spec_escalate_session
// ---------------------------------------------------------------------------------------------------------------------

std::unique_ptr<server_spec_escalate_session> server_spec_escalate_session::create_local(
        const server_spec_escalate_session_config & cfg,
        llama_context *                        ctx_draft,
        bool                                        owns_draft_ctx,
        llama_seq_id                           draft_seq_id,
        llama_context *                        ctx_verify,
        llama_seq_id                           verify_seq_id) {
    if (!ctx_draft || !ctx_verify || cfg.n_vocab <= 0) {
        if (owns_draft_ctx && ctx_draft) {
            llama_free(ctx_draft);
        }
        return nullptr;
    }

    auto sess = std::unique_ptr<server_spec_escalate_session>(new server_spec_escalate_session());
    sess->cfg_               = cfg;
    sess->cfg_.verifier_url.clear(); // force local mode
    sess->ctx_draft_         = ctx_draft;
    sess->owns_draft_ctx_    = owns_draft_ctx;
    sess->draft_seq_id_      = draft_seq_id;
    sess->ctx_verify_        = ctx_verify;
    sess->verify_seq_id_     = verify_seq_id;
    sess->avail_verify_seqs_ = { verify_seq_id };
    sess->rebuild_engine(0.0f, 42);
    return sess;
}

std::unique_ptr<server_spec_escalate_session> server_spec_escalate_session::create_remote(
        const server_spec_escalate_session_config & cfg,
        llama_context *                        ctx_draft,
        llama_seq_id                           draft_seq_id) {
    if (!ctx_draft || cfg.verifier_url.empty() || cfg.n_vocab <= 0) {
        return nullptr;
    }

    auto sess = std::unique_ptr<server_spec_escalate_session>(new server_spec_escalate_session());
    sess->cfg_            = cfg;
    sess->ctx_draft_      = ctx_draft;
    sess->owns_draft_ctx_ = false;
    sess->draft_seq_id_   = draft_seq_id;
    sess->ctx_verify_     = nullptr;
    sess->rebuild_engine(0.0f, 42);
    return sess;
}

std::unique_ptr<server_spec_escalate_session> server_spec_escalate_session::create_remote_with_drafter(
        const server_spec_escalate_session_config & cfg,
        llama_spec_draft_step_fn               custom_draft_fn) {
    if (cfg.verifier_url.empty() || cfg.n_vocab <= 0) {
        return nullptr;
    }

    auto sess = std::unique_ptr<server_spec_escalate_session>(new server_spec_escalate_session());
    sess->cfg_             = cfg;
    sess->ctx_draft_       = nullptr;
    sess->owns_draft_ctx_  = false;
    sess->ctx_verify_      = nullptr;
    sess->custom_draft_fn_ = std::move(custom_draft_fn);
    sess->rebuild_engine(0.0f, 42);
    return sess;
}

server_spec_escalate_session::~server_spec_escalate_session() {
    if (owns_draft_ctx_ && ctx_draft_) {
        llama_free(ctx_draft_);
        ctx_draft_ = nullptr;
    }
}

void server_spec_escalate_session::rebuild_engine(float temperature, uint64_t seed) {
    llama_spec_escalate_config ecfg;
    ecfg.n_vocab                  = cfg_.n_vocab;
    ecfg.beam_width               = std::max<int32_t>(1, cfg_.beam_width);
    ecfg.max_tree_nodes           = std::max<int32_t>(1, cfg_.max_tree_nodes);
    ecfg.temperature              = temperature;
    ecfg.draft_temperature        = (temperature > 0.0f) ? temperature : 1.0f;
    ecfg.seed                     = seed;
    ecfg.verify_mode              = LLAMA_SPEC_VERIFY_AUTO;
    ecfg.depth_cfg.k_min          = std::max<int32_t>(0, cfg_.depth_min);
    ecfg.depth_cfg.k_max          = std::max<int32_t>(ecfg.depth_cfg.k_min, cfg_.depth_max);
    ecfg.depth_cfg.k_init         = std::max<int32_t>(ecfg.depth_cfg.k_min, std::min<int32_t>(ecfg.depth_cfg.k_max, cfg_.depth_init));
    ecfg.depth_cfg.enabled        = cfg_.enable_aimd;
    ecfg.depth_cfg.auto_measure_alpha  = cfg_.auto_measure_alpha;
    ecfg.depth_cfg.latency_ratio_alpha = (cfg_.latency_ratio_alpha > 0.0)
            ? cfg_.latency_ratio_alpha
            : (is_remote_verifier() ? 16.0 : 8.0);

    llama_spec_escalate_callbacks cbs;

    if (custom_draft_fn_) {
        cbs.draft_step_fn = custom_draft_fn_;
    } else {
        cbs.draft_step_fn = [this](
                const llama_spec_tree & tree,
                int32_t                      node_idx,
                int32_t                      n_past,
                std::vector<float> &         out_logits) -> bool {
            return draft_step_local(tree, node_idx, n_past, out_logits);
        };
    }

    if (is_remote_verifier()) {
        cbs.verify_batch_fn = [this](
                const llama_spec_tree & tree,
                const std::vector<float> &   mask_f32,
                int32_t                      n_past,
                std::vector<float> &         out_logits) -> bool {
            return verify_batch_remote(tree, mask_f32, n_past, out_logits);
        };
    } else {
        cbs.verify_batch_fn = [this](
                const llama_spec_tree & tree,
                const std::vector<float> &   mask_f32,
                int32_t                      n_past,
                std::vector<float> &         out_logits) -> bool {
            return verify_batch_local(tree, mask_f32, n_past, out_logits);
        };
    }

    cbs.commit_nodes_fn = [this](
            const llama_spec_tree & tree,
            const std::vector<int32_t> & accepted_nodes,
            const std::vector<int32_t> & accepted_tokens,
            int32_t                      n_past) -> bool {
        return commit_nodes_impl(tree, accepted_nodes, accepted_tokens, n_past);
    };

    if (cfg_.divergence_logger && cfg_.divergence_logger->enabled()) {
        cbs.on_divergence_fn = [this](const llama_spec_divergence_event & ev) {
            cfg_.divergence_logger->log(ev, cfg_.slot_id, cfg_.model_name);
        };
    }

    engine_ = std::make_unique<llama_spec_escalate_engine>(ecfg, cbs);
}

bool server_spec_escalate_session::sync_draft_kv(const std::vector<int32_t> & target_prefix) {
    if (!ctx_draft_) {
        draft_committed_tokens_ = target_prefix;
        draft_active_suffix_.clear();
        return true;
    }

    const int32_t n_ctx_dft = (int32_t) llama_n_ctx_seq(ctx_draft_);
    if ((int32_t) target_prefix.size() >= n_ctx_dft) {
        last_error_ = "draft context length exceeded during prefix sync";
        return false;
    }

    int32_t lcp = 0;
    const int32_t lim = (int32_t) std::min(draft_committed_tokens_.size(), target_prefix.size());
    while (lcp < lim && draft_committed_tokens_[(size_t) lcp] == target_prefix[(size_t) lcp]) {
        ++lcp;
    }

    llama_memory_t mem_dft = llama_get_memory(ctx_draft_);
    if (lcp == 0) {
        llama_memory_seq_rm(mem_dft, draft_seq_id_, -1, -1);
    } else {
        llama_memory_seq_rm(mem_dft, draft_seq_id_, (llama_pos) lcp, -1);
    }

    if (lcp < (int32_t) target_prefix.size()) {
        if (!decode_linear_tokens(ctx_draft_, target_prefix, lcp, lcp, draft_seq_id_, false)) {
            last_error_ = "failed to prefill draft context prefix";
            draft_committed_tokens_.clear();
            draft_active_suffix_.clear();
            return false;
        }
    }

    draft_committed_tokens_ = target_prefix;
    draft_active_suffix_.clear();
    return true;
}

bool server_spec_escalate_session::begin_sequence(
        const std::vector<int32_t> &           prefix_tokens,
        float                                  temperature,
        uint64_t                               seed,
        bool                                   draft_kv_already_synced,
        const std::vector<llama_seq_id> & avail_verify_seqs) {
    last_error_.clear();

    if (!avail_verify_seqs.empty()) {
        avail_verify_seqs_ = avail_verify_seqs;
        verify_seq_id_     = avail_verify_seqs[0];
    }

    if (draft_kv_already_synced) {
        draft_committed_tokens_ = prefix_tokens;
        draft_active_suffix_.clear();
    } else if (!sync_draft_kv(prefix_tokens)) {
        return false;
    }

    committed_prefix_tokens_ = prefix_tokens;
    rebuild_engine(temperature, seed);
    engine_->reset((int32_t) prefix_tokens.size(), seed, true);
    return true;
}

void server_spec_escalate_session::set_avail_verify_seqs(const std::vector<llama_seq_id> & seqs) {
    if (!seqs.empty()) {
        avail_verify_seqs_ = seqs;
        verify_seq_id_     = seqs[0];
    }
}

llama_spec_step_result server_spec_escalate_session::step(
        int32_t anchor_token,
        int32_t max_tokens_this_step,
        int32_t eos_token) {
    last_error_.clear();
    if (!engine_) {
        last_error_ = "speculative escalation engine not initialized";
        return llama_spec_step_result{};
    }
    return engine_->step(anchor_token, max_tokens_this_step, eos_token);
}

bool server_spec_escalate_session::on_context_shift(
        const std::vector<int32_t> & new_prefix_tokens,
        bool                         draft_kv_already_shifted) {
    last_error_.clear();
    committed_prefix_tokens_ = new_prefix_tokens;
    if (draft_kv_already_shifted) {
        draft_committed_tokens_ = new_prefix_tokens;
        draft_active_suffix_.clear();
    } else if (!sync_draft_kv(new_prefix_tokens)) {
        return false;
    }
    if (engine_) {
        engine_->set_n_past((int32_t) new_prefix_tokens.size());
    }
    return true;
}

void server_spec_escalate_session::truncate_after_stop(int32_t new_n_past) {
    const int32_t clamped = std::max<int32_t>(0, new_n_past);
    if ((int32_t) committed_prefix_tokens_.size() > clamped) {
        committed_prefix_tokens_.resize((size_t) clamped);
    }
    if ((int32_t) draft_committed_tokens_.size() > clamped) {
        draft_committed_tokens_.resize((size_t) clamped);
    }
    draft_active_suffix_.clear();

    if (ctx_draft_) {
        llama_memory_seq_rm(llama_get_memory(ctx_draft_), draft_seq_id_, (llama_pos) clamped, -1);
    }
    if (ctx_verify_) {
        llama_memory_seq_rm(llama_get_memory(ctx_verify_), verify_seq_id_, (llama_pos) clamped, -1);
    }
    if (engine_) {
        engine_->set_n_past(clamped);
    }
}

const llama_spec_escalate_stats & server_spec_escalate_session::stats() const {
    return engine_ ? engine_->stats() : empty_stats_;
}

json server_spec_escalate_session::stats_json() const {
    return spec_escalate_stats_to_json(stats());
}

bool server_spec_escalate_session::draft_step_local(
        const llama_spec_tree & tree,
        int32_t                      node_idx,
        int32_t                      n_past,
        std::vector<float> &         out_logits) {
    if (!ctx_draft_) {
        return false;
    }

    const std::vector<int32_t> path = tree.path_to_node(node_idx);
    if (path.empty()) {
        return false;
    }

    std::vector<int32_t> path_tokens;
    path_tokens.reserve(path.size());
    for (int32_t u : path) {
        path_tokens.push_back(tree.token_ids[(size_t) u]);
    }

    const int32_t n_ctx_dft = (int32_t) llama_n_ctx_seq(ctx_draft_);
    if (n_past + (int32_t) path_tokens.size() >= n_ctx_dft) {
        return false;
    }

    int32_t lcp = 0;
    const int32_t lim = (int32_t) std::min(draft_active_suffix_.size(), path_tokens.size());
    while (lcp < lim && draft_active_suffix_[(size_t) lcp] == path_tokens[(size_t) lcp]) {
        ++lcp;
    }
    // Always re-evaluate the final token so we obtain fresh logits for `node_idx`.
    if (lcp == (int32_t) path_tokens.size()) {
        lcp = (int32_t) path_tokens.size() - 1;
    }

    llama_memory_t mem_dft = llama_get_memory(ctx_draft_);
    if (lcp < (int32_t) draft_active_suffix_.size()) {
        llama_memory_seq_rm(mem_dft, draft_seq_id_, (llama_pos) (n_past + lcp), -1);
    }

    const int32_t suffix_len = (int32_t) path_tokens.size() - lcp;
    llama_batch batch = llama_batch_init(suffix_len, 0, 1);
    for (int32_t j = 0; j < suffix_len; ++j) {
        common_batch_add(
                batch,
                (llama_token) path_tokens[(size_t) (lcp + j)],
                (llama_pos) (n_past + lcp + j),
                { draft_seq_id_ },
                j + 1 == suffix_len);
    }

    const int ret = llama_decode(ctx_draft_, batch);
    llama_batch_free(batch);
    if (ret != 0) {
        llama_memory_seq_rm(mem_dft, draft_seq_id_, (llama_pos) n_past, -1);
        draft_active_suffix_.clear();
        return false;
    }

    const float * logits = llama_get_logits_ith(ctx_draft_, suffix_len - 1);
    if (!logits) {
        return false;
    }

    out_logits.assign(logits, logits + cfg_.n_vocab);
    draft_active_suffix_ = std::move(path_tokens);
    return true;
}

bool server_spec_escalate_session::verify_batch_local(
        const llama_spec_tree & tree,
        const std::vector<float> &   /*mask_f32*/,
        int32_t                      n_past,
        std::vector<float> &         out_logits) {
    if (!ctx_verify_) {
        last_error_ = "local verifier context is null";
        return false;
    }
    if (avail_verify_seqs_.empty()) {
        avail_verify_seqs_ = { verify_seq_id_ };
    }
    if (!server_spec_eval_tree_on_context(
                ctx_verify_, tree, n_past, avail_verify_seqs_, cfg_.n_vocab, out_logits, &last_verify_state_)) {
        last_error_ = "local batched tree verification failed";
        return false;
    }
    return true;
}

bool server_spec_escalate_session::verify_batch_remote(
        const llama_spec_tree & tree,
        const std::vector<float> &   /*mask_f32*/,
        int32_t                      n_past,
        std::vector<float> &         out_logits) {
    if ((int32_t) committed_prefix_tokens_.size() != n_past) {
        last_error_ = "committed prefix length mismatch before remote verify-tree (" +
                      std::to_string(committed_prefix_tokens_.size()) + " vs " + std::to_string(n_past) + ")";
        return false;
    }

    server_spec_verify_tree_request req;
    req.prefix_tokens = committed_prefix_tokens_;
    req.tree_tokens   = tree.token_ids;
    req.tree_parents  = tree.parent_idx;
    req.top_k         = cfg_.verifier_top_k;

    server_spec_verify_tree_response resp;
    std::string err;
    if (!server_spec_http_verify_tree(
                cfg_.verifier_url, cfg_.verifier_api_key, req, cfg_.verifier_timeout_ms, resp, err)) {
        last_error_ = err;
        return false;
    }

    if (!server_spec_unpack_verify_logits(resp, tree.n_nodes(), cfg_.n_vocab, out_logits, err)) {
        last_error_ = err;
        return false;
    }
    return true;
}

bool server_spec_escalate_session::commit_nodes_impl(
        const llama_spec_tree & tree,
        const std::vector<int32_t> & accepted_nodes,
        const std::vector<int32_t> & /*accepted_tokens*/,
        int32_t                      n_past) {
    if (accepted_nodes.empty()) {
        return false;
    }

    // 1. Commit accepted path & roll back rejected branches on local verifier KV cache (if local mode).
    if (!is_remote_verifier() && ctx_verify_) {
        if (!server_spec_commit_tree_on_context(
                    ctx_verify_, tree, accepted_nodes, n_past, verify_seq_id_, last_verify_state_)) {
            last_error_ = "failed to commit accepted tree path on verifier KV cache";
            return false;
        }
    }

    // 2. Collect committed tree node tokens `[anchor, accepted_draft_0, ..., accepted_draft_{k-1}]`.
    std::vector<int32_t> committed_toks;
    committed_toks.reserve(accepted_nodes.size());
    for (int32_t u : accepted_nodes) {
        if (u < 0 || u >= tree.n_nodes()) {
            last_error_ = "invalid accepted node index during commit";
            return false;
        }
        committed_toks.push_back(tree.token_ids[(size_t) u]);
    }

    // 3. Commit accepted path & roll back rejected branches on local draft KV cache (if present).
    if (ctx_draft_) {
        int32_t lcp = 0;
        const int32_t lim = (int32_t) std::min(draft_active_suffix_.size(), committed_toks.size());
        while (lcp < lim && draft_active_suffix_[(size_t) lcp] == committed_toks[(size_t) lcp]) {
            ++lcp;
        }
        llama_memory_t mem_dft = llama_get_memory(ctx_draft_);
        if (lcp < (int32_t) draft_active_suffix_.size()) {
            llama_memory_seq_rm(mem_dft, draft_seq_id_, (llama_pos) (n_past + lcp), -1);
        }
        if (lcp < (int32_t) committed_toks.size()) {
            if (!decode_linear_tokens(ctx_draft_, committed_toks, lcp, n_past + lcp, draft_seq_id_, false)) {
                last_error_ = "failed to commit accepted tree path on draft KV cache";
                return false;
            }
        }
        draft_committed_tokens_.insert(draft_committed_tokens_.end(), committed_toks.begin(), committed_toks.end());
    }

    committed_prefix_tokens_.insert(committed_prefix_tokens_.end(), committed_toks.begin(), committed_toks.end());
    draft_active_suffix_.clear();
    return true;
}
