#include "embed-train-data.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <fstream>
#include <unordered_map>

using json = nlohmann::json;

bool embed_load_triplets_jsonl(
        const std::string          & path,
        const embed_dataset_params & params,
        const embed_tokenize_fn    & tokenize,
        llama_token              eos_token,
        std::vector<embed_seq>     & out_seqs,
        embed_parse_error          & err) {
    out_seqs.clear();

    std::ifstream f(path);
    if (!f.is_open()) {
        err.line    = 0;
        err.message = "cannot open file: " + path;
        return false;
    }

    std::string line;
    int64_t     line_no = 0;

    while (std::getline(f, line)) {
        line_no++;

        if (line.find_first_not_of(" \t\r\n") == std::string::npos) {
            // blank line: skip parsing, but line_no (and thus group_id below) still
            // tracks the file line number, leaving an intentional gap in group ids so
            // error messages continue to report true file line numbers
            continue;
        }

        json j = json::parse(line, /*cb*/ nullptr, /*allow_exceptions*/ false);
        if (j.is_discarded() || !j.is_object()) {
            err.line    = line_no;
            err.message = "malformed JSON";
            return false;
        }

        if (!j.contains("query") || !j.at("query").is_string() || j.at("query").get<std::string>().empty()) {
            err.line    = line_no;
            err.message = "missing or empty 'query' field";
            return false;
        }
        if (!j.contains("positive") || !j.at("positive").is_string() || j.at("positive").get<std::string>().empty()) {
            err.line    = line_no;
            err.message = "missing or empty 'positive' field";
            return false;
        }

        const std::string query_text    = j.at("query").get<std::string>();
        const std::string positive_text = j.at("positive").get<std::string>();

        std::vector<std::string> negatives;
        if (j.contains("negatives")) {
            const json & neg_arr = j.at("negatives");
            if (!neg_arr.is_array()) {
                err.line    = line_no;
                err.message = "'negatives' must be an array";
                return false;
            }
            for (const auto & neg : neg_arr) {
                if (!neg.is_string()) {
                    err.line    = line_no;
                    err.message = "'negatives' entries must be strings";
                    return false;
                }
                if ((int32_t) negatives.size() >= params.max_negatives_per_query) {
                    break;
                }
                negatives.push_back(neg.get<std::string>());
            }
        }

        const int32_t group_id = (int32_t) (line_no - 1);

        // NOTE: tokenize() with add_special=true already appends EOS for vocabs that set
        // tokenizer.ggml.add_eos_token=true (e.g. Qwen3-Embedding-0.6B; see
        // common_tokenize -> append_eos in src/llama-vocab.cpp). Unconditionally
        // push_back-ing eos_token here would double it, shifting the pooled position away
        // from the single-EOS sequence that /v1/embeddings inference produces (train/serve
        // mismatch). Only append when the sequence doesn't already end with EOS, so every
        // sequence ends with exactly one EOS token.
        embed_seq q_seq;
        q_seq.tokens = tokenize(params.query_prefix + query_text, /*add_special*/ true);
        if (q_seq.tokens.empty() || q_seq.tokens.back() != eos_token) {
            q_seq.tokens.push_back(eos_token);
        }
        q_seq.role     = EMBED_ROLE_QUERY;
        q_seq.group_id = group_id;
        out_seqs.push_back(std::move(q_seq));

        embed_seq p_seq;
        p_seq.tokens = tokenize(params.document_prefix + positive_text, /*add_special*/ true);
        if (p_seq.tokens.empty() || p_seq.tokens.back() != eos_token) {
            p_seq.tokens.push_back(eos_token);
        }
        p_seq.role     = EMBED_ROLE_POSITIVE;
        p_seq.group_id = group_id;
        out_seqs.push_back(std::move(p_seq));

        for (const auto & neg_text : negatives) {
            embed_seq n_seq;
            n_seq.tokens = tokenize(params.document_prefix + neg_text, /*add_special*/ true);
            if (n_seq.tokens.empty() || n_seq.tokens.back() != eos_token) {
                n_seq.tokens.push_back(eos_token);
            }
            n_seq.role     = EMBED_ROLE_NEGATIVE;
            n_seq.group_id = group_id;
            out_seqs.push_back(std::move(n_seq));
        }
    }

    return true;
}

bool embed_pack_bins(
        const std::vector<embed_seq> & seqs,
        const embed_dataset_params   & params,
        llama_token                pad_token,
        std::vector<embed_bin>       & out_bins,
        embed_parse_error            & err) {
    out_bins.clear();
    if (seqs.empty()) {
        return true;
    }

    // group sequences by group_id, preserving first-seen order
    std::vector<int32_t>                            group_order;
    std::unordered_map<int32_t, std::vector<size_t>> group_seq_idx;
    for (size_t i = 0; i < seqs.size(); i++) {
        const int32_t gid = seqs[i].group_id;
        auto it = group_seq_idx.find(gid);
        if (it == group_seq_idx.end()) {
            group_order.push_back(gid);
            group_seq_idx.emplace(gid, std::vector<size_t>{ i });
        } else {
            it->second.push_back(i);
        }
    }

    // per-group total token count; reject groups that can never fit a bin
    std::vector<int64_t> group_tokens(group_order.size(), 0);
    for (size_t gi = 0; gi < group_order.size(); gi++) {
        int64_t total = 0;
        for (size_t idx : group_seq_idx.at(group_order[gi])) {
            total += (int64_t) seqs[idx].tokens.size();
        }
        group_tokens[gi] = total;
        if (total > params.bin_size) {
            err.line    = (int64_t) group_order[gi] + 1;
            err.message = "group " + std::to_string(group_order[gi]) + " has " + std::to_string(total) +
                          " tokens, exceeding bin_size " + std::to_string(params.bin_size);
            return false;
        }
    }

    // best-fit-decreasing over groups
    std::vector<size_t> order(group_order.size());
    for (size_t i = 0; i < order.size(); i++) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return group_tokens[a] > group_tokens[b];
    });

    struct bin_builder {
        std::vector<llama_token> tokens;
        std::vector<int32_t>          seq_ids;
        std::vector<int32_t>          positions;
        std::vector<int32_t>          pool_idx;
        std::vector<embed_seq_role>   roles;
        std::vector<int32_t>          group_ids;
        int32_t                       n_seqs    = 0;
        int64_t                       remaining = 0;
    };
    std::vector<bin_builder> bins;

    for (size_t oi : order) {
        const int64_t need = group_tokens[oi];

        int     best_bin       = -1;
        int64_t best_remaining = INT64_MAX;
        for (size_t bi = 0; bi < bins.size(); bi++) {
            if (bins[bi].remaining >= need && bins[bi].remaining < best_remaining) {
                best_bin       = (int) bi;
                best_remaining = bins[bi].remaining;
            }
        }

        bin_builder * b;
        if (best_bin >= 0) {
            b = &bins[best_bin];
        } else {
            bins.emplace_back();
            b            = &bins.back();
            b->remaining = params.bin_size;
        }

        for (size_t idx : group_seq_idx.at(group_order[oi])) {
            const embed_seq & sq  = seqs[idx];
            const int32_t      sid = b->n_seqs++;
            for (size_t t = 0; t < sq.tokens.size(); t++) {
                b->tokens.push_back(sq.tokens[t]);
                b->seq_ids.push_back(sid);
                b->positions.push_back((int32_t) t);
            }
            b->pool_idx.push_back((int32_t) (b->tokens.size() - 1));
            b->roles.push_back(sq.role);
            b->group_ids.push_back(sq.group_id);
        }
        b->remaining -= need;
    }

    out_bins.reserve(bins.size());
    for (auto & b : bins) {
        embed_bin eb;
        eb.tokens    = std::move(b.tokens);
        eb.seq_ids   = std::move(b.seq_ids);
        eb.positions = std::move(b.positions);
        eb.pool_idx  = std::move(b.pool_idx);
        eb.roles     = std::move(b.roles);
        eb.group_ids = std::move(b.group_ids);
        eb.n_seqs    = b.n_seqs;

        // pad to bin_size
        while ((int32_t) eb.tokens.size() < params.bin_size) {
            eb.tokens.push_back(pad_token);
            eb.seq_ids.push_back(eb.n_seqs);
            eb.positions.push_back(0);
        }

        // derived contrastive layout
        for (int32_t s = 0; s < eb.n_seqs; s++) {
            if (eb.roles[s] == EMBED_ROLE_QUERY) {
                eb.query_seqs.push_back(s);
            } else {
                eb.cand_seqs.push_back(s);
            }
        }
        eb.positive_cand.assign(eb.query_seqs.size(), -1);
        for (size_t qi = 0; qi < eb.query_seqs.size(); qi++) {
            const int32_t q_group = eb.group_ids[eb.query_seqs[qi]];
            for (size_t ci = 0; ci < eb.cand_seqs.size(); ci++) {
                const int32_t cs = eb.cand_seqs[ci];
                if (eb.roles[cs] == EMBED_ROLE_POSITIVE && eb.group_ids[cs] == q_group) {
                    eb.positive_cand[qi] = (int32_t) ci;
                    break;
                }
            }
        }

        out_bins.push_back(std::move(eb));
    }

    return true;
}

void embed_bin_fill_loss_inputs(
        const embed_bin       & bin,
        bool                     in_batch_negatives,
        int32_t                  n_seq_max,
        int32_t                  n_q_max,
        int32_t                  n_c_max,
        std::vector<int32_t>   & pool_idx,
        std::vector<int32_t>   & query_idx,
        std::vector<int32_t>   & cand_idx,
        std::vector<float>     & labels,
        std::vector<float>     & sim_mask) {
    pool_idx.assign(n_seq_max, 0);
    query_idx.assign(n_q_max, 0);
    cand_idx.assign(n_c_max, 0);
    labels.assign((size_t) n_c_max * (size_t) n_q_max, 0.0f);
    sim_mask.assign((size_t) n_c_max * (size_t) n_q_max, 0.0f);

    const int32_t n_real_seq = bin.n_seqs;
    for (int32_t s = 0; s < n_real_seq && s < n_seq_max; s++) {
        pool_idx[s] = bin.pool_idx[s];
    }

    const int32_t n_real_q = (int32_t) bin.query_seqs.size();
    const int32_t n_real_c = (int32_t) bin.cand_seqs.size();

    for (int32_t qi = 0; qi < n_real_q && qi < n_q_max; qi++) {
        query_idx[qi] = bin.query_seqs[qi];
    }
    for (int32_t ci = 0; ci < n_real_c && ci < n_c_max; ci++) {
        cand_idx[ci] = bin.cand_seqs[ci];
    }

    for (int32_t qi = 0; qi < n_q_max; qi++) {
        const bool    q_real  = qi < n_real_q;
        const int32_t q_group = q_real ? bin.group_ids[bin.query_seqs[qi]] : -1;
        const int32_t pos_ci  = (q_real && qi < (int32_t) bin.positive_cand.size()) ? bin.positive_cand[qi] : -1;

        for (int32_t ci = 0; ci < n_c_max; ci++) {
            float mask_val = 0.0f;
            if (!q_real || ci >= n_real_c) {
                mask_val = -1e9f;
            } else if (!in_batch_negatives) {
                const int32_t cand_seq = bin.cand_seqs[ci];
                if (bin.group_ids[cand_seq] != q_group) {
                    mask_val = -1e9f;
                }
            }
            sim_mask[qi * n_c_max + ci] = mask_val;
            labels[qi * n_c_max + ci]   = (q_real && ci == pos_ci) ? 1.0f : 0.0f;
        }
    }
}
