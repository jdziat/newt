#pragma once
#include "llama.h"
#include <algorithm>
#include <functional>
#include <string>
#include <vector>

// One tokenized sequence with its contrastive role.
enum embed_seq_role : int32_t { EMBED_ROLE_QUERY = 0, EMBED_ROLE_POSITIVE = 1, EMBED_ROLE_NEGATIVE = 2 };

struct embed_seq {
    std::vector<llama_token> tokens;   // includes trailing EOS
    embed_seq_role role;
    int32_t group_id;                       // triplet-group index (line number in the JSONL)
};

// One packed bin ready for a training step.
struct embed_bin {
    std::vector<llama_token> tokens;    // concatenated sequences, padded to bin_size
    std::vector<int32_t>          seq_ids;   // per-token local seq id (pad tokens get n_seqs)
    std::vector<int32_t>          positions; // per-token position within its sequence
    // per-sequence metadata, all length n_seqs:
    std::vector<int32_t>          pool_idx;  // flat index (into tokens) of each sequence's last token
    std::vector<embed_seq_role>   roles;
    std::vector<int32_t>          group_ids;
    int32_t n_seqs = 0;
    // derived contrastive layout:
    std::vector<int32_t>          query_seqs;    // seq indices that are queries
    std::vector<int32_t>          cand_seqs;     // seq indices that are candidates (positives + negatives)
    std::vector<int32_t>          positive_cand; // per query: index into cand_seqs of its positive
};

struct embed_dataset_params {
    int32_t bin_size;                  // n_ctx for training
    int32_t max_negatives_per_query = 4;
    bool    in_batch_negatives      = true;
    std::string query_prefix;
    std::string document_prefix;
};

// Parse errors carry the 1-based line number.
struct embed_parse_error {
    int64_t     line;
    std::string message;
};

// tokenize_fn(text, add_special) -> tokens. Injected so the packer is unit-testable
// without a model; production passes a lambda over common_tokenize(ctx, text, true, true).
using embed_tokenize_fn = std::function<std::vector<llama_token>(const std::string &, bool)>;

// Parse triplet JSONL ({"query","positive","negatives":[...]}) into sequences.
// Returns false and fills `err` on the first malformed line / empty query / empty positive.
bool embed_load_triplets_jsonl(
    const std::string      & path,
    const embed_dataset_params & params,
    const embed_tokenize_fn    & tokenize,
    llama_token             eos_token,
    std::vector<embed_seq>     & out_seqs,
    embed_parse_error          & err);

// Group-aware best-fit-decreasing packing. Groups are placed whole (never span
// bins). Returns false and fills `err` (line = group_id + 1) if any group's total
// token count exceeds bin_size, listing the offender.
bool embed_pack_bins(
    const std::vector<embed_seq> & seqs,
    const embed_dataset_params   & params,
    llama_token               pad_token,
    std::vector<embed_bin>       & out_bins,
    embed_parse_error            & err);

// Fill the padded host-side buffers for one bin, matching the graph shapes of
// llama_embd_infonce_loss. sim_mask excludes: candidate rows >= real n_cand
// (padding), a query's own group's other candidates when in_batch_negatives==false,
// and same-group duplicates (a query's own positive stays allowed only as the label).
void embed_bin_fill_loss_inputs(
    const embed_bin & bin,
    bool     in_batch_negatives,
    int32_t  n_seq_max, int32_t n_q_max, int32_t n_c_max,
    std::vector<int32_t> & pool_idx,   // [n_seq_max]
    std::vector<int32_t> & query_idx,  // [n_q_max]
    std::vector<int32_t> & cand_idx,   // [n_c_max]
    std::vector<float>   & labels,     // [n_c_max * n_q_max] row-major per query column
    std::vector<float>   & sim_mask);  // [n_c_max * n_q_max]
