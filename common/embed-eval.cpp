#include "embed-eval.h"
#include <cassert>
#include <cmath>
#include <algorithm>

float embed_cosine_sim(const float * a, const float * b, int64_t n) {
    // Compute cosine similarity: dot(a, b) / (||a|| * ||b|| + 1e-12)
    float dot = 0.0f;
    float norm_a = 0.0f;
    float norm_b = 0.0f;

    for (int64_t i = 0; i < n; i++) {
        dot += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }

    norm_a = std::sqrt(norm_a);
    norm_b = std::sqrt(norm_b);

    float denom = norm_a * norm_b + 1e-12f;
    return dot / denom;
}

embed_retrieval_metrics embed_compute_retrieval_metrics(const std::vector<embed_ranking_case> & cases) {
    embed_retrieval_metrics metrics;
    metrics.n_queries = (int64_t) cases.size();

    if (cases.empty()) {
        return metrics;
    }

    int64_t recall_at_1_count = 0;
    int64_t recall_at_5_count = 0;
    double mrr_sum = 0.0;

    for (const auto & case_item : cases) {
        const auto & sims = case_item.sims;
        int32_t positive_idx = case_item.positive;

        if (sims.empty()) {
            // an empty case still counts in n_queries and scores as always-wrong (rank = infinity)
            continue;
        }

        // an out-of-range positive index is a caller bug — fail loudly rather than read OOB
        assert(positive_idx >= 0 && (size_t) positive_idx < sims.size());

        float positive_sim = sims[positive_idx];

        // Compute rank: 1 + count(sims[i] >= sims[positive] for i != positive)
        // Pessimistic on ties: count sims[i] >= positive_sim
        int32_t rank = 1;
        for (size_t i = 0; i < sims.size(); i++) {
            if ((int32_t)i != positive_idx && sims[i] >= positive_sim) {
                rank++;
            }
        }

        // recall@1
        if (rank == 1) {
            recall_at_1_count++;
        }

        // recall@5
        if (rank <= 5) {
            recall_at_5_count++;
        }

        // MRR: mean reciprocal rank
        mrr_sum += 1.0 / rank;
    }

    metrics.recall_at_1 = (double)recall_at_1_count / metrics.n_queries;
    metrics.recall_at_5 = (double)recall_at_5_count / metrics.n_queries;
    metrics.mrr = mrr_sum / metrics.n_queries;

    return metrics;
}
