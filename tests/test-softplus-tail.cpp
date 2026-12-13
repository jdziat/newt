// Task 24: GGML_OP_UNARY SOFTPLUS in the far negative tail, and the DeepSeek-V4 router normalisation that broke on it.
//
// The V4 router computes scores = sqrt(softplus(logits)) and renormalises the six selected scores by their sum (model.py:576, 583-588). The float expression
// log(1 + exp(x)) is exactly 0 for x < -16.6 (1 + exp(x) rounds to 1), so a token whose six selected experts all have such logits (the selection adds a bias, so a
// very negative logit can still be selected) had a zero sum, weights 0 / 0 = NaN, a NaN row in the MoE sum, and a NaN in the next all-reduce: on the production
// 3-node cluster a cold prefill of C++ source text failed that way at 8.6k tokens and took down all three units.
//
//   softplus_tail_matches_double     x = -40 .. 30: relative error against log1p(exp(x)) in double (bound 2e-6 for x <= -17: a device exp() is a few ulp; the tail must be accurate, not just nonzero)
//   softplus_keeps_original_bits     x >= -16 (the range the old expression served): bit-identical to logf(1 + expf(x)) / x
//   router_weights_finite            six selected logits of -17.5 .. -30: weights = scores / sum(scores) are finite and sum to 1 (the production NaN, in a 6-element graph)
// Runs on the CPU backend and on a device backend when one is present (env SOFTPLUS_TEST_BACKEND, default: the first non-CPU device); the device half prints SKIP without one.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int g_fail = 0;
#define CHECK(c, ...)                                                      \
    do {                                                                   \
        if (!(c)) {                                                        \
            fprintf(stderr, "  CHECK FAILED %s:%d: %s: ", __FILE__, __LINE__, #c); \
            fprintf(stderr, __VA_ARGS__);                                  \
            fprintf(stderr, "\n");                                         \
            g_fail++;                                                      \
        }                                                                  \
    } while (0)

// out = sqrt(softplus(x)) (scores) and out2 = scores / sum_rows(scores) (weights) for x of n logits in one row
static void run_router(ggml_backend_t be, const std::vector<float> & x, std::vector<float> & sp, std::vector<float> & weights) {
    ggml_init_params ip = { 16u * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    const int64_t n = (int64_t) x.size();
    ggml_tensor * X  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, 1);
    ggml_tensor * SP = ggml_softplus(ctx, X);
    ggml_tensor * S  = ggml_sqrt(ctx, SP);
    ggml_tensor * W  = ggml_div(ctx, S, ggml_sum_rows(ctx, S));
    ggml_set_output(SP);
    ggml_set_output(W);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, SP);
    ggml_build_forward_expand(gf, W);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_tensor_set(X, x.data(), 0, x.size() * sizeof(float));
    ggml_backend_graph_compute(be, gf);
    sp.resize(x.size());
    weights.resize(x.size());
    ggml_backend_tensor_get(SP, sp.data(), 0, sp.size() * sizeof(float));
    ggml_backend_tensor_get(W, weights.data(), 0, weights.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void test_backend(ggml_backend_t be, const char * name) {
    printf("[%s]\n", name);
    // 1. the whole range against double, and the original bits where the original expression served
    std::vector<float> x;
    for (float v = -40.0f; v <= 30.0f; v += 0.25f) x.push_back(v);
    std::vector<float> sp, w;
    run_router(be, x, sp, w);
    int worst_i = -1;
    double worst = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        const double ref = std::log1p(std::exp((double) x[i]));
        if (x[i] <= -17.0f) {
            const double rel = std::fabs((double) sp[i] - ref) / ref;
            if (rel > worst) { worst = rel; worst_i = (int) i; }
            CHECK(sp[i] > 0.0f, "softplus(%g) = %g: the tail underflowed to 0", (double) x[i], (double) sp[i]);
        }
    }
    printf("  softplus_tail_matches_double: worst relative error for x <= -17: %.3e (x = %g)\n", worst, worst_i >= 0 ? (double) x[worst_i] : 0.0);
    CHECK(worst < 2e-6, "tail relative error %.3e", worst);   // a device exp() is a few ulp; the point is "accurate", the old result was 100 percent wrong
    if (std::strcmp(name, "CPU") == 0) {
        size_t n_same = 0, n_checked = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            if (x[i] < -16.0f) continue;
            const float old = (x[i] > 20.0f) ? x[i] : logf(1.0f + expf(x[i]));
            n_checked++;
            if (std::memcmp(&old, &sp[i], sizeof(float)) == 0) n_same++;
        }
        printf("  softplus_keeps_original_bits: %zu of %zu values with x >= -16 identical to logf(1 + expf(x))\n", n_same, n_checked);
        CHECK(n_same == n_checked, "the original range changed bits");
    }
    // 2. the production NaN: six selected experts, every logit far negative; plus a mix with a normal one
    for (float base : { -17.5f, -20.0f, -30.0f }) {
        std::vector<float> lg(6);
        for (int i = 0; i < 6; ++i) lg[i] = base - 0.5f * (float) i;
        run_router(be, lg, sp, w);
        double sum = 0;
        bool ok = true;
        for (float v : w) { ok = ok && std::isfinite(v) && v > 0.0f; sum += v; }
        CHECK(ok, "router weights for logits %g..: not finite / positive (w0 = %g)", (double) base, (double) w[0]);
        CHECK(std::fabs(sum - 1.0) < 1e-5, "router weights sum to %g", sum);
    }
    printf("  router_weights_finite: done\n");
}

int main() {
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_cpu_init();
    test_backend(cpu, "CPU");
    ggml_backend_free(cpu);
    const char * want = getenv("SOFTPLUS_TEST_BACKEND");
    bool ran_device = false;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) continue;
        if (want && std::strcmp(ggml_backend_dev_name(dev), want) != 0) continue;
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        if (!be) continue;
        test_backend(be, ggml_backend_dev_name(dev));
        ggml_backend_free(be);
        ran_device = true;
        break;
    }
    if (!ran_device) printf("SKIP (no device backend)\n");
    if (g_fail) { printf("FAILED (%d checks)\n", g_fail); return 1; }
    printf("ALL PASS\n");
    return 0;
}
