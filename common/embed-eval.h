#pragma once
#include <cstdint>
#include <vector>

struct embed_retrieval_metrics {
    double recall_at_1 = 0.0;
    double recall_at_5 = 0.0;
    double mrr         = 0.0;
    int64_t n_queries  = 0;
};

// One query's ranking problem: similarity to each candidate, and which
// candidate index is the positive.
struct embed_ranking_case {
    std::vector<float> sims;
    int32_t positive;
};

embed_retrieval_metrics embed_compute_retrieval_metrics(const std::vector<embed_ranking_case> & cases);

// cosine similarity of two vectors of length n (used by the eval driver on
// llama_opt_embd_encode outputs; rms-normed inputs make this a plain dot
// product up to a constant, but compute the real cosine for robustness)
float embed_cosine_sim(const float * a, const float * b, int64_t n);
