// GGML_OP_MUL_MAT_ID_BACK_W (the expert-weight gradient of ggml_mul_mat_id), CPU backend, against an explicit
// double-precision loop that shares no code with the kernel:
//   * the raw op: F32/F16/BF16 b, F32/BF16 grad, src1 broadcast, an expert with no tokens, repeated experts inside
//     one token, 1 vs 7 threads bit-identical (the result must not depend on the thread count)
//   * a full ggml_mul_mat_id graph through ggml_build_backward_expand: d_as and d_b against analytic references
//     (the finite-difference version lives in test-backend-ops grad mode, test_mul_mat_id_grad)

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); g_fail++; } } while (0)

static std::vector<float> rnd(size_t n, std::mt19937 & g) {
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (auto & x : v) { x = d(g); }
    return v;
}

static void set_typed(ggml_tensor * t, const std::vector<float> & v) {
    // returns by writing the (possibly rounded) values; callers read the rounded values back through get_f32
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    } else {
        std::vector<char> buf(ggml_nbytes(t));
        ggml_get_type_traits(t->type)->from_float_ref(v.data(), buf.data(), (int64_t) v.size());
        ggml_backend_tensor_set(t, buf.data(), 0, buf.size());
    }
}

static std::vector<float> get_f32(const ggml_tensor * t) {
    const int64_t n = ggml_nelements(t);
    std::vector<float> out(n);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
    } else {
        std::vector<char> buf(ggml_nbytes(t));
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
        ggml_get_type_traits(t->type)->to_float(buf.data(), out.data(), n);
    }
    return out;
}

struct routing {
    int64_t n_used, n_tok, n_exp;
    std::vector<int32_t> ids; // [n_used, n_tok]
};

// last expert never selected; token 1 uses the same expert in every slot; the rest repeat across tokens
static routing make_routing(int64_t n_used, int64_t n_tok, int64_t n_exp, std::mt19937 & g) {
    routing r{n_used, n_tok, n_exp, std::vector<int32_t>(n_used*n_tok)};
    std::uniform_int_distribution<int> pick(0, (int) n_exp - 2);
    for (auto & x : r.ids) { x = pick(g); }
    for (int64_t s = 0; s < n_used; ++s) { r.ids[1*n_used + s] = 0; }
    return r;
}

// double-precision reference: dst[i, j, e] = sum_{t,s: ids[s,t]==e} grad[j,s,t] * b[i, s % n_b_used, t]
static std::vector<double> ref_back_w(const routing & r, int64_t k, int64_t m, int64_t n_b_used,
                                      const std::vector<float> & b, const std::vector<float> & grad) {
    std::vector<double> d(k*m*r.n_exp, 0.0);
    for (int64_t t = 0; t < r.n_tok; ++t) {
        for (int64_t s = 0; s < r.n_used; ++s) {
            const int64_t e = r.ids[t*r.n_used + s];
            for (int64_t j = 0; j < m; ++j) {
                for (int64_t i = 0; i < k; ++i) {
                    d[(e*m + j)*k + i] += (double) grad[(t*r.n_used + s)*m + j] * (double) b[(t*n_b_used + s % n_b_used)*k + i];
                }
            }
        }
    }
    return d;
}

static ggml_backend_t g_cpu;

static std::vector<float> run_op(const routing & r, ggml_type tb, ggml_type tg, int64_t k, int64_t m, int64_t n_b_used,
                                 const std::vector<float> & b, const std::vector<float> & grad, int threads,
                                 std::vector<float> * b_rounded, std::vector<float> * g_rounded) {
    ggml_init_params ip = { ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tb_ = ggml_new_tensor_3d(ctx, tb, k, n_b_used, r.n_tok);
    ggml_tensor * tg_ = ggml_new_tensor_3d(ctx, tg, m, r.n_used, r.n_tok);
    ggml_tensor * ti  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, r.n_used, r.n_tok);
    ggml_tensor * out = ggml_mul_mat_id_back_w(ctx, tb_, tg_, ti, r.n_exp);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, g_cpu);
    set_typed(tb_, b);
    set_typed(tg_, grad);
    ggml_backend_tensor_set(ti, r.ids.data(), 0, ggml_nbytes(ti));
    *b_rounded = get_f32(tb_);
    *g_rounded = get_f32(tg_);
    ggml_backend_cpu_set_n_threads(g_cpu, threads);
    // poison the output so an unwritten (zero-token) expert cannot pass by accident
    std::vector<float> poison(ggml_nelements(out), 12345.0f);
    ggml_backend_tensor_set(out, poison.data(), 0, ggml_nbytes(out));
    CHECK(ggml_backend_graph_compute(g_cpu, gf) == GGML_STATUS_SUCCESS, "compute");
    std::vector<float> res = get_f32(out);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

static void test_op(ggml_type tb, ggml_type tg, int64_t n_b_used, std::mt19937 & g) {
    const int64_t k = 37, m = 23, n_used = 4, n_tok = 11, n_exp = 6;
    routing r = make_routing(n_used, n_tok, n_exp, g);
    std::vector<float> b = rnd(k*n_b_used*n_tok, g), grad = rnd(m*n_used*n_tok, g);
    std::vector<float> br, gr;
    std::vector<float> d1 = run_op(r, tb, tg, k, m, n_b_used, b, grad, 1, &br, &gr);
    std::vector<float> d7 = run_op(r, tb, tg, k, m, n_b_used, b, grad, 7, &br, &gr);
    // reference uses the same (rounded) inputs the kernel saw
    std::vector<double> ref = ref_back_w(r, k, m, n_b_used, br, gr);
    double max_err = 0;
    for (size_t i = 0; i < ref.size(); ++i) { max_err = std::fmax(max_err, std::fabs(ref[i] - d1[i])); }
    CHECK(max_err < 1e-4, "tb=%s tg=%s n_b_used=%lld: max abs err %g", ggml_type_name(tb), ggml_type_name(tg), (long long) n_b_used, max_err);
    CHECK(memcmp(d1.data(), d7.data(), d1.size()*sizeof(float)) == 0, "result depends on the thread count");
    // the never-routed expert is exactly zero and the reference is not trivially zero elsewhere
    double sum_unused = 0, sum_used = 0;
    for (int64_t i = 0; i < k*m; ++i) {
        sum_unused += std::fabs(d1[(n_exp - 1)*k*m + i]);
    }
    for (int64_t i = 0; i < k*m*(n_exp - 1); ++i) { sum_used += std::fabs(d1[i]); }
    CHECK(sum_unused == 0.0, "unused expert not zero: %g", sum_unused);
    CHECK(sum_used > 1.0, "used experts are all ~zero: %g", sum_used);
}

// out = mul_mat_id(as, b, ids) * w ; loss = sum(out). d_out = w, so
//   d_as[:,:,e] = sum_{t,s: ids==e} out_prod(b[:, s % nb, t], w[:, s, t]) and
//   d_b[i, sb, t] = sum_{s: s % nb == sb} sum_j as[i, j, ids[s,t]] * w[j, s, t]
static void test_graph(int64_t n_b_used, std::mt19937 & g) {
    const int64_t k = 5, m = 7, n_used = 2, n_tok = 6, n_exp = 4;
    routing r = make_routing(n_used, n_tok, n_exp, g);

    ggml_init_params ip = { ggml_tensor_overhead()*64 + ggml_graph_overhead_custom(256, true)*2, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * as  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, m, n_exp);
    ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n_b_used, n_tok);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * w   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, m, n_used, n_tok);
    ggml_set_param(as);
    ggml_set_param(b);
    ggml_tensor * loss = ggml_sum(ctx, ggml_mul(ctx, ggml_mul_mat_id(ctx, as, b, ids), w));
    ggml_set_loss(loss);
    ggml_cgraph * gb = ggml_new_graph_custom(ctx, 256, true);
    ggml_build_forward_expand(gb, loss);
    ggml_build_backward_expand(ctx, gb, nullptr, GGML_TYPE_F32, nullptr);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, g_cpu);

    std::vector<float> asv = rnd(k*m*n_exp, g), bv = rnd(k*n_b_used*n_tok, g), wv = rnd(m*n_used*n_tok, g);
    set_typed(as, asv);
    set_typed(b, bv);
    set_typed(w, wv);
    ggml_backend_tensor_set(ids, r.ids.data(), 0, ggml_nbytes(ids));
    ggml_graph_reset(gb);
    ggml_backend_cpu_set_n_threads(g_cpu, 3);
    CHECK(ggml_backend_graph_compute(g_cpu, gb) == GGML_STATUS_SUCCESS, "compute");

    std::vector<float> gas = get_f32(ggml_graph_get_grad(gb, as));
    std::vector<float> gbv = get_f32(ggml_graph_get_grad(gb, b));
    std::vector<double> ref_as = ref_back_w(r, k, m, n_b_used, bv, wv);
    double e_as = 0;
    for (size_t i = 0; i < ref_as.size(); ++i) { e_as = std::fmax(e_as, std::fabs(ref_as[i] - gas[i])); }
    CHECK(e_as < 1e-4, "graph d_as max abs err %g (n_b_used=%lld)", e_as, (long long) n_b_used);

    std::vector<double> ref_b(k*n_b_used*n_tok, 0.0);
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t s = 0; s < n_used; ++s) {
            const int64_t e = r.ids[t*n_used + s];
            for (int64_t i = 0; i < k; ++i) {
                for (int64_t j = 0; j < m; ++j) {
                    ref_b[(t*n_b_used + s % n_b_used)*k + i] += (double) asv[(e*m + j)*k + i] * (double) wv[(t*n_used + s)*m + j];
                }
            }
        }
    }
    double e_b = 0;
    for (size_t i = 0; i < ref_b.size(); ++i) { e_b = std::fmax(e_b, std::fabs(ref_b[i] - gbv[i])); }
    CHECK(e_b < 1e-4, "graph d_b max abs err %g (n_b_used=%lld)", e_b, (long long) n_b_used);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main() {
    ggml_backend_load_all();
    g_cpu = ggml_backend_cpu_init();
    std::mt19937 g(1234);

    for (ggml_type tb : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        for (ggml_type tg : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
            for (int64_t nb : {1, 2, 4}) {
                test_op(tb, tg, nb, g);
            }
        }
    }
    test_graph(2, g);
    test_graph(1, g);

    ggml_backend_free(g_cpu);
    if (g_fail) {
        fprintf(stderr, "%d check(s) failed\n", g_fail);
        return 1;
    }
    printf("test-mul-mat-id-back-w: OK\n");
    return 0;
}
