#include "embed-train-data.h"
#include <cstdio>
#include <cstring>
#include <fstream>

static std::vector<llama_token> fake_tokenize(const std::string & s, bool) {
    std::vector<llama_token> t;
    for (char c : s) t.push_back((llama_token) c);
    return t;
}

static int failures = 0;
#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); failures++; } } while (0)

int main() {
    const llama_token EOS = 999, PAD = 0;
    embed_dataset_params P;
    P.bin_size = 32;
    P.max_negatives_per_query = 2;

    // --- write a temp JSONL ---
    const char * path = "/tmp/test-embed-triplets.jsonl";
    {
        std::ofstream f(path);
        f << R"({"query":"abc","positive":"defg","negatives":["hi","jk","lmnop"]})" << "\n"; // 3rd neg dropped (max 2)
        f << R"({"query":"xy","positive":"z"})" << "\n";                                     // no negatives: ok
    }

    std::vector<embed_seq> seqs;
    embed_parse_error err;
    CHECK(embed_load_triplets_jsonl(path, P, fake_tokenize, EOS, seqs, err), "load ok");
    // group 0: query(3+eos) + pos(4+eos) + 2 negs; group 1: query + pos
    CHECK(seqs.size() == 6, "6 sequences (3rd negative dropped by max_negatives_per_query)");
    CHECK(seqs[0].role == EMBED_ROLE_QUERY && seqs[0].tokens.back() == EOS, "query has EOS");
    CHECK(seqs[0].tokens.size() == 4, "query 'abc' + EOS = 4 tokens");
    CHECK(seqs[1].role == EMBED_ROLE_POSITIVE && seqs[1].group_id == 0, "positive role/group");

    // --- error cases ---
    { std::ofstream f(path); f << R"({"positive":"x"})" << "\n"; }
    CHECK(!embed_load_triplets_jsonl(path, P, fake_tokenize, EOS, seqs, err) && err.line == 1,
          "missing query rejected with line number");
    { std::ofstream f(path); f << R"({"query":"","positive":"x"})" << "\n"; }
    CHECK(!embed_load_triplets_jsonl(path, P, fake_tokenize, EOS, seqs, err), "empty query rejected");
    { std::ofstream f(path); f << "not json\n"; }
    CHECK(!embed_load_triplets_jsonl(path, P, fake_tokenize, EOS, seqs, err), "malformed json rejected");

    // --- packing invariants ---
    { std::ofstream f(path);
      for (int i = 0; i < 8; i++)
          f << R"({"query":"aaaa","positive":"bbbb","negatives":["cccc"]})" << "\n"; }
    CHECK(embed_load_triplets_jsonl(path, P, fake_tokenize, EOS, seqs, err), "load 8 groups");
    std::vector<embed_bin> bins;
    CHECK(embed_pack_bins(seqs, P, PAD, bins, err), "pack ok");
    // each group = 3 seqs * 5 tokens = 15 tokens; bin_size 32 -> 2 groups/bin -> 4 bins
    CHECK(bins.size() == 4, "8 groups of 15 tokens into 32-token bins = 4 bins");
    for (const auto & b : bins) {
        CHECK((int) b.tokens.size() == P.bin_size, "bin padded to bin_size");
        CHECK(b.n_seqs == 6, "2 whole groups per bin (groups never split)");
        // every group fully inside one bin:
        for (int gi : b.group_ids)
            CHECK(std::count(b.group_ids.begin(), b.group_ids.end(), gi) == 3, "group intact in bin");
        // pool_idx points at the true last token of each seq (== EOS):
        for (int s = 0; s < b.n_seqs; s++)
            CHECK(b.tokens[b.pool_idx[s]] == EOS, "pool_idx targets EOS token");
        // positions restart per sequence:
        CHECK(b.positions[0] == 0, "first token position 0");
        // contrastive layout:
        CHECK(b.query_seqs.size() == 2 && b.cand_seqs.size() == 4, "2 queries, 4 candidates per bin");
        for (size_t qi = 0; qi < b.query_seqs.size(); qi++)
            CHECK(b.roles[b.cand_seqs[b.positive_cand[qi]]] == EMBED_ROLE_POSITIVE
                  && b.group_ids[b.cand_seqs[b.positive_cand[qi]]] == b.group_ids[b.query_seqs[qi]],
                  "positive_cand maps to same-group positive");
    }

    // --- oversized group rejected ---
    { std::ofstream f(path);
      f << R"({"query":")" << std::string(40, 'a') << R"(","positive":"b"})" << "\n"; }
    CHECK(embed_load_triplets_jsonl(path, P, fake_tokenize, EOS, seqs, err), "load oversized");
    CHECK(!embed_pack_bins(seqs, P, PAD, bins, err) && err.line == 1, "oversized group rejected with line");

    // --- loss-input fill: padding + masks ---
    { std::ofstream f(path);
      f << R"({"query":"aaaa","positive":"bbbb","negatives":["cccc"]})" << "\n"; }
    embed_load_triplets_jsonl(path, P, fake_tokenize, EOS, seqs, err);
    embed_pack_bins(seqs, P, PAD, bins, err);
    const int NS = 8, NQ = 4, NC = 6;
    std::vector<int32_t> pool, qidx, cidx; std::vector<float> labels, mask;
    embed_bin_fill_loss_inputs(bins[0], /*in_batch*/ true, NS, NQ, NC, pool, qidx, cidx, labels, mask);
    CHECK((int) pool.size() == NS && (int) labels.size() == NC*NQ, "padded sizes");
    // 1 query, 2 candidates real; padded query columns all-zero labels:
    for (int qi = 1; qi < NQ; qi++)
        for (int ci = 0; ci < NC; ci++)
            CHECK(labels[qi*NC + ci] == 0.0f, "padded query column zero labels");
    // padded candidate rows masked for real queries:
    for (int ci = 2; ci < NC; ci++)
        CHECK(mask[0*NC + ci] <= -1e8f, "padded candidate masked");
    CHECK(labels[0*NC + bins[0].positive_cand[0]] == 1.0f, "one-hot at positive");

    if (failures) { fprintf(stderr, "%d failures\n", failures); return 1; }
    printf("OK test-embed-train-data\n");
    return 0;
}
