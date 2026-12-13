// GGML_OP_GET_ROWS backward for a 3-D source (the MoE router pick: probs [1, n_expert, T], ids [n_used, T] -> weights [1, n_used, T], what build_moe_ffn does).
// ggml_compute_backward used to hand such a source a ZERO gradient (get_rows_back only knows a matrix grad and a vector of indices), so in every MoE model built
// through build_moe_ffn the router, and everything below a layer's router, silently missed the gradient of the expert weights. The fix expresses the scatter-add as a
// one-hot contraction of existing ops, which every backend runs.
//
//   * forward: the gather returns scores[idx[i, t], t] (bit-exact)
//   * backward: d sum(w * c) / d scores == c at the picked entries and 0 elsewhere (bit-exact: one-hot * c, no rounding), with duplicated indices summed
//   * the 2-D / vector case keeps GET_ROWS_BACK (the embedding path): same values as before, and the node is still there
//   * the same on a 4-D source (batch dims ne2 and ne3)
// The RED half is the run on the old ggml.c (zero gradient): see the task report.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); g_fail++; } } while (0)

static std::vector<float> get_f32(const ggml_tensor * t) { std::vector<float> v(ggml_nelements(t)); ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4); return v; }

// scores [D, NE, B2, B3], idx [NU, B2, B3] (I32), c [D, NU, B2, B3]: loss = sum(get_rows(scores, idx) * c). Returns the gathered values and d loss / d scores.
struct result { std::vector<float> fwd, grad; bool has_back_node = false; int n_get_rows_back = 0; };

static result run(ggml_backend_t cpu, int64_t D, int64_t NE, int64_t NU, int64_t B2, int64_t B3, const std::vector<float> & sv, const std::vector<int32_t> & iv, const std::vector<float> & cv) {
    result r;
    ggml_init_params ip = { 64u * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * sc  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, NE, B2, B3);
    ggml_tensor * idx = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, NU, B2, B3);
    ggml_tensor * c   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, NU, B2, B3);
    ggml_set_param(sc); ggml_set_input(idx); ggml_set_input(c);
    ggml_tensor * w   = ggml_get_rows(ctx, sc, idx);              // [D, NU, B2, B3]
    ggml_tensor * wo  = ggml_cont(ctx, w);
    ggml_set_output(wo);
    ggml_tensor * loss = ggml_sum(ctx, ggml_mul(ctx, wo, c));
    ggml_set_loss(loss);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 512, true);
    ggml_build_forward_expand(gf, loss);
    ggml_build_backward_expand(ctx, gf, nullptr, GGML_TYPE_F32, nullptr);
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        if (ggml_graph_node(gf, i)->op == GGML_OP_GET_ROWS_BACK) r.n_get_rows_back++;
    }
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
    CHECK(ggml_gallocr_alloc_graph(ga, gf), "alloc");
    ggml_graph_reset(gf);
    ggml_backend_tensor_set(sc, sv.data(), 0, sv.size() * 4);
    ggml_backend_tensor_set(c, cv.data(), 0, cv.size() * 4);
    ggml_backend_tensor_set(idx, iv.data(), 0, iv.size() * 4);
    CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS, "compute");
    r.fwd  = get_f32(wo);
    r.grad = get_f32(ggml_graph_get_grad(gf, sc));
    ggml_gallocr_free(ga);
    ggml_free(ctx);
    return r;
}

static void one_case(ggml_backend_t cpu, const char * name, int64_t D, int64_t NE, int64_t NU, int64_t B2, int64_t B3, bool dup, bool expect_back_node) {
    std::vector<float> sv(D * NE * B2 * B3), cv(D * NU * B2 * B3), want_w(D * NU * B2 * B3), want_g(D * NE * B2 * B3, 0.0f);
    std::vector<int32_t> iv(NU * B2 * B3);
    for (size_t i = 0; i < sv.size(); ++i) sv[i] = 0.1f * (float) (i % 11) + 0.3f;
    for (size_t i = 0; i < cv.size(); ++i) cv[i] = 1.0f + 0.5f * (float) (i % 13);
    for (int64_t b = 0; b < B2 * B3; ++b) for (int64_t i = 0; i < NU; ++i) iv[b * NU + i] = (int32_t) (dup ? (i % 2) : ((b + 2 * i) % NE));   // dup: slots 0,1,0,1: repeats
    for (int64_t b = 0; b < B2 * B3; ++b) {
        for (int64_t i = 0; i < NU; ++i) {
            const int64_t r = iv[b * NU + i];
            for (int64_t d = 0; d < D; ++d) {
                want_w[(b * NU + i) * D + d] = sv[(b * NE + r) * D + d];
                want_g[(b * NE + r) * D + d] += cv[(b * NU + i) * D + d];
            }
        }
    }
    const result r = run(cpu, D, NE, NU, B2, B3, sv, iv, cv);
    double dw = 0, dg = 0;
    for (size_t i = 0; i < want_w.size(); ++i) dw = std::max(dw, (double) std::fabs(r.fwd[i] - want_w[i]));
    for (size_t i = 0; i < want_g.size(); ++i) dg = std::max(dg, (double) std::fabs(r.grad[i] - want_g[i]));
    double mag = 0;
    for (float x : want_g) mag = std::max(mag, (double) std::fabs(x));
    printf("  %-34s forward max|diff| %.3e   gradient max|diff| %.3e (|g| up to %.1f)   GET_ROWS_BACK nodes %d\n", name, dw, dg, mag, r.n_get_rows_back);
    CHECK(dw == 0.0, "%s: forward differs", name);
    CHECK(dg <= 1e-5 * mag, "%s: gradient differs from the scatter-add of c (max|diff| %.3e)", name, dg);
    CHECK(mag > 1.0, "%s: vacuous (reference gradient is ~0)", name);
    CHECK((r.n_get_rows_back > 0) == expect_back_node, "%s: GET_ROWS_BACK node presence %d, expected %d", name, r.n_get_rows_back > 0, expect_back_node);
}

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 2);
    printf("get_rows backward\n");
    one_case(cpu, "router pick [1,E,T] ids [U,T]", 1, 8, 3, 7, 1, false, false);
    one_case(cpu, "router pick, repeated ids", 1, 8, 4, 5, 1, true, false);
    one_case(cpu, "3-D, D=5", 5, 6, 2, 4, 1, false, false);
    one_case(cpu, "4-D (ne2 x ne3 batches)", 3, 6, 2, 3, 2, false, false);
    // the matrix source with a vector of indices (token embedding lookup) keeps its fast kernel
    {
        const int64_t D = 4, NE = 9, NU = 5;
        ggml_init_params ip = { 16u * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * sc = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, NE);
        ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, NU);
        ggml_set_param(sc); ggml_set_input(idx);
        ggml_tensor * loss = ggml_sum(ctx, ggml_sqr(ctx, ggml_get_rows(ctx, sc, idx)));
        ggml_set_loss(loss);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, true);
        ggml_build_forward_expand(gf, loss);
        ggml_build_backward_expand(ctx, gf, nullptr, GGML_TYPE_F32, nullptr);
        int n = 0;
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) n += ggml_graph_node(gf, i)->op == GGML_OP_GET_ROWS_BACK;
        printf("  matrix source, vector indices: GET_ROWS_BACK nodes %d\n", n);
        CHECK(n == 1, "the embedding-lookup case must keep GET_ROWS_BACK");
        ggml_free(ctx);
    }
    ggml_backend_free(cpu);
    printf("%s\n", g_fail == 0 ? "ALL PASS" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}
