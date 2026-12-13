#include "embed-eval.h"
#include <cmath>
#include <cstdio>

static int failures = 0;
#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); failures++; } } while (0)

int main() {
    // case A: positive ranked 1st; case B: positive ranked 3rd; case C: ranked 2nd
    std::vector<embed_ranking_case> cases = {
        { {0.9f, 0.1f, 0.2f}, 0 },                   // rank 1
        { {0.5f, 0.6f, 0.4f, 0.7f}, 2 },             // sims: 0.7,0.6,0.5,0.4 -> positive(0.4) rank 4
        { {0.3f, 0.8f}, 0 },                          // rank 2
    };
    auto m = embed_compute_retrieval_metrics(cases);
    CHECK(m.n_queries == 3, "3 queries");
    CHECK(std::fabs(m.recall_at_1 - 1.0/3.0) < 1e-9, "recall@1 = 1/3");
    CHECK(std::fabs(m.recall_at_5 - 3.0/3.0) < 1e-9, "recall@5 = 1 (all ranks <=5)");
    CHECK(std::fabs(m.mrr - (1.0 + 0.25 + 0.5)/3.0) < 1e-9, "MRR = (1 + 1/4 + 1/2)/3");

    // ties: positive tied with a higher-index candidate counts at the worse rank
    std::vector<embed_ranking_case> tie = { { {0.5f, 0.5f}, 1 } };
    auto mt = embed_compute_retrieval_metrics(tie);
    CHECK(std::fabs(mt.mrr - 0.5) < 1e-9, "tie counted pessimistically (rank 2)");

    float a[3] = {1,0,0}, b[3] = {0,1,0}, c[3] = {2,0,0};
    CHECK(std::fabs(embed_cosine_sim(a,b,3)) < 1e-9, "orthogonal = 0");
    CHECK(std::fabs(embed_cosine_sim(a,c,3) - 1.0f) < 1e-6, "parallel = 1");

    if (failures) return 1;
    printf("OK test-embed-eval\n");
    return 0;
}
