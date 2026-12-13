// MUL_MAT backward when src0 is broadcast over dim 2 (grouped-query attention: K / V have n_head_kv heads, Q has n_head, q = n_head / n_head_kv queries share a K head).
// d loss / d src0 must sum the contributions of the q queries that share a head. Reference: the explicit double-precision sum. Both operands are checked (src0 = K/V side,
// src1 = Q side), for a ratio of 1 (MHA control), 2 and 4, and with src0 a strided view (the KV-cache read is a view).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int g_fail = 0;
// a GPU backend may accumulate the matmul in TF32 / a split order: 1e-4 absolute on gradients of magnitude ~1 is a CPU-only bar
static double tol() { return getenv("MULMAT_GRAD_GPU") ? 5e-3 : 1e-4; }

static void run(ggml_backend_t cpu, int64_t HK, int64_t H, bool strided_src0, bool kv_layout = false) {
    const int64_t n = 5, m = 3, p = 4;
    ggml_init_params ip = { 64u << 20, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    // a strided src0: a view of a wider tensor (the cache holds more columns than the graph reads)
    ggml_tensor * Awide = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, m + 2, HK);
    ggml_tensor * A = strided_src0 ? ggml_view_3d(ctx, Awide, n, m, HK, Awide->nb[1], Awide->nb[2], 0) : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, m, HK);
    ggml_tensor * B = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, p, H);
    ggml_tensor * C = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, m, p, H);
    ggml_tensor * Aparam = strided_src0 ? Awide : A;
    // the KV-cache layout: stored [n, HK, m] (head dim fastest, then kv head, then position) and read through a permutation to [n, m, HK], like build_attn_mha does
    ggml_tensor * Akv = nullptr;
    if (kv_layout) {
        Akv = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, HK, m);
        A = ggml_permute(ctx, Akv, 0, 2, 1, 3);
        Aparam = Akv;
    }
    ggml_set_param(Aparam); ggml_set_param(B); ggml_set_input(C);
    ggml_tensor * loss = ggml_sum(ctx, ggml_mul(ctx, ggml_mul_mat(ctx, A, B), C));
    ggml_set_loss(loss);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, true);
    ggml_build_forward_expand(gf, loss);
    ggml_build_backward_expand(ctx, gf, nullptr, GGML_TYPE_F32, nullptr);
    // the gradient of a parameter that sits behind a permutation is itself a permuted VIEW of the matmul result (ggml_add_or_set stores it without a copy): materialise it
    // in logical order so the host read below sees [n, ...] row-major data
    ggml_tensor * gA_c = ggml_cont(ctx, ggml_graph_get_grad(gf, Aparam));
    ggml_tensor * gB_c = ggml_cont(ctx, ggml_graph_get_grad(gf, B));
    ggml_build_forward_expand(gf, gA_c);
    ggml_build_forward_expand(gf, gB_c);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
    if (!ggml_gallocr_alloc_graph(ga, gf)) { fprintf(stderr, "alloc failed\n"); exit(1); }
    ggml_graph_reset(gf);
    std::vector<float> a(ggml_nelements(Aparam)), b(n * p * H), c(m * p * H);
    for (size_t i = 0; i < a.size(); ++i) a[i] = sinf(0.7f * (float) i);
    for (size_t i = 0; i < b.size(); ++i) b[i] = cosf(0.3f * (float) i);
    for (size_t i = 0; i < c.size(); ++i) c[i] = 1.0f + 0.1f * (float) (i % 7);
    ggml_backend_tensor_set(Aparam, a.data(), 0, a.size() * 4);
    ggml_backend_tensor_set(B, b.data(), 0, b.size() * 4);
    ggml_backend_tensor_set(C, c.data(), 0, c.size() * 4);
    ggml_backend_graph_compute(cpu, gf);
    std::vector<float> gA(a.size()), gB(b.size());
    ggml_backend_tensor_get(gA_c, gA.data(), 0, gA.size() * 4);
    ggml_backend_tensor_get(gB_c, gB.data(), 0, gB.size() * 4);
    const int64_t mw = strided_src0 ? m + 2 : m;
    const int64_t q = H / HK;
    std::vector<double> rA(a.size(), 0.0), rB(b.size(), 0.0);
    for (int64_t h = 0; h < H; ++h) for (int64_t pp = 0; pp < p; ++pp) for (int64_t mm = 0; mm < m; ++mm) for (int64_t k = 0; k < n; ++k) {
        const double cc = c[mm + m * (pp + p * h)];
        const int64_t ai = kv_layout ? k + n * ((h / q) + HK * mm) : k + n * (mm + mw * (h / q));
        rA[ai] += cc * b[k + n * (pp + p * h)];
        rB[k + n * (pp + p * h)] += cc * a[ai];
    }
    double dA = 0, dB = 0, mA = 0;
    for (size_t i = 0; i < a.size(); ++i) { dA = fmax(dA, fabs(gA[i] - rA[i])); mA = fmax(mA, fabs(rA[i])); }
    for (size_t i = 0; i < b.size(); ++i) dB = fmax(dB, fabs(gB[i] - rB[i]));
    printf("  heads %lld / kv heads %lld%s%s: max|d src0| diff %.3e (|g| up to %.2f), max|d src1| diff %.3e\n", (long long) H, (long long) HK, strided_src0 ? " (strided src0)" : "", kv_layout ? " (KV-cache layout, permuted src0)" : "", dA, mA, dB);
    if (!(dA < tol() && dB < tol() && mA > 0.5)) { fprintf(stderr, "FAIL: broadcast MUL_MAT gradient wrong\n"); g_fail++; }
    ggml_gallocr_free(ga);
    ggml_free(ctx);
}

// The KV-cache pattern of build_attn with kv_grad_passthrough (K path): kcur [D, HK, T] is written into a cache [D*HK, NKV] with SET_ROWS, the cache is read back as a
// 4-D view of the SET_ROWS RESULT [D, HK, NKV, 1], permuted to [D, NKV, HK], and multiplied with q [D, T, H] (H = HK * group). d loss / d kcur is, per kv head, the sum over
// the queries of the group of c * q, checked against double-precision sums.
static void run_cache(ggml_backend_t cpu, int64_t HK, int64_t H, bool pad_cache) {
    const int64_t D = 4, T = 6, NKV = pad_cache ? 16 : T;
    ggml_init_params ip = { 64u << 20, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D * HK, NKV);
    ggml_tensor * kcur  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, HK, T);
    ggml_tensor * idx   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    ggml_tensor * q     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, T, H);
    ggml_tensor * c     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, NKV, T, H);
    ggml_set_param(kcur); ggml_set_input(idx); ggml_set_input(q); ggml_set_input(c); ggml_set_input(cache);
    ggml_tensor * written = ggml_set_rows(ctx, cache, ggml_view_2d(ctx, kcur, D * HK, T, kcur->nb[2], 0), idx);
    ggml_tensor * k = ggml_view_4d(ctx, written, D, HK, NKV, 1, ggml_row_size(GGML_TYPE_F32, D), ggml_row_size(GGML_TYPE_F32, D * HK), ggml_row_size(GGML_TYPE_F32, D * HK * NKV), 0);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);                                  // [D, NKV, HK, 1]
    ggml_tensor * kq = ggml_mul_mat(ctx, k, q);                            // [NKV, T, H]
    ggml_tensor * loss = ggml_sum(ctx, ggml_mul(ctx, kq, c));
    ggml_set_loss(loss);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, true);
    ggml_build_forward_expand(gf, loss);
    ggml_build_backward_expand(ctx, gf, nullptr, GGML_TYPE_F32, nullptr);
    ggml_tensor * g_c = ggml_cont(ctx, ggml_graph_get_grad(gf, kcur));
    ggml_build_forward_expand(gf, g_c);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
    if (!ggml_gallocr_alloc_graph(ga, gf)) { fprintf(stderr, "alloc failed\n"); exit(1); }
    ggml_graph_reset(gf);
    std::vector<float> kv(D * HK * T), qv(D * T * H), cv(NKV * T * H), cachev(D * HK * NKV, 0.5f);
    std::vector<int32_t> iv(T);
    for (size_t i = 0; i < kv.size(); ++i) kv[i] = sinf(0.7f * (float) i);
    for (size_t i = 0; i < qv.size(); ++i) qv[i] = cosf(0.3f * (float) i);
    for (size_t i = 0; i < cv.size(); ++i) cv[i] = 1.0f + 0.1f * (float) (i % 7);
    for (int64_t t = 0; t < T; ++t) iv[t] = (int32_t) t;
    ggml_backend_tensor_set(kcur, kv.data(), 0, kv.size() * 4); ggml_backend_tensor_set(q, qv.data(), 0, qv.size() * 4);
    ggml_backend_tensor_set(c, cv.data(), 0, cv.size() * 4); ggml_backend_tensor_set(idx, iv.data(), 0, iv.size() * 4);
    ggml_backend_tensor_set(cache, cachev.data(), 0, cachev.size() * 4);
    ggml_backend_graph_compute(cpu, gf);
    std::vector<float> g(kv.size());
    ggml_backend_tensor_get(g_c, g.data(), 0, g.size() * 4);
    // score[j, t, h] = sum_d K[d, hk(h), j] * q[d, t, h]; K[:, :, j] = kcur[:, :, j] for j < T
    const int64_t grp = H / HK;
    std::vector<double> r(kv.size(), 0.0);
    for (int64_t h = 0; h < H; ++h) for (int64_t t = 0; t < T; ++t) for (int64_t j = 0; j < T; ++j) for (int64_t d = 0; d < D; ++d)
        r[d + D * ((h / grp) + HK * j)] += (double) cv[j + NKV * (t + T * h)] * qv[d + D * (t + T * h)];
    double dd = 0, mg = 0;
    for (size_t i = 0; i < g.size(); ++i) { dd = fmax(dd, fabs(g[i] - r[i])); mg = fmax(mg, fabs(r[i])); }
    printf("  KV-cache pattern, heads %lld / kv heads %lld, cache %lld cols: max|d k_cur| diff %.3e (|g| up to %.2f)\n", (long long) H, (long long) HK, (long long) NKV, dd, mg);
    if (!(dd < tol() && mg > 0.5)) { fprintf(stderr, "FAIL: KV-cache K gradient wrong\n"); g_fail++; }
    ggml_gallocr_free(ga);
    ggml_free(ctx);
}

// The V path of build_attn without flash attention (cpy_v, v_trans): the cache is stored TRANSPOSED [kv_size, D*HK], written one element per row (set_rows into a
// [1, n] view with an index per element), read back as a view of the SET_ROWS result [n_kv, HK, D, 1] permuted to [n_kv, D, HK] and used as src0 of mul_mat(v, kq).
// d loss / d vcur[d + D*hk, t] = sum over t', over the queries h of the group of c[d, t', h] * kq[t, t', h].
static void run_vcache(ggml_backend_t cpu, int64_t HK, int64_t H) {
    const int64_t D = 4, T = 6, KV = 16, NKV = T;
    ggml_init_params ip = { 64u << 20, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, KV, D * HK);
    ggml_tensor * vcur  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, HK, T);
    ggml_tensor * idx   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T * D * HK);
    ggml_tensor * kq    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, NKV, T, H);
    ggml_tensor * c     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, T, H);
    ggml_set_param(vcur); ggml_set_input(idx); ggml_set_input(kq); ggml_set_input(c); ggml_set_input(cache);
    ggml_tensor * v2 = ggml_reshape_2d(ctx, vcur, D * HK, T);
    ggml_tensor * written = ggml_set_rows(ctx, ggml_reshape_2d(ctx, cache, 1, ggml_nelements(cache)), ggml_reshape_2d(ctx, v2, 1, ggml_nelements(v2)), idx);
    ggml_tensor * v = ggml_view_4d(ctx, written, NKV, HK, D, 1, ggml_row_size(GGML_TYPE_F32, KV * D), ggml_row_size(GGML_TYPE_F32, KV), ggml_row_size(GGML_TYPE_F32, KV * D * HK), 0);
    v = ggml_permute(ctx, v, 0, 2, 1, 3);                                  // [NKV, D, HK, 1]
    ggml_tensor * out = ggml_mul_mat(ctx, v, kq);                          // [D, T, H]
    ggml_tensor * loss = ggml_sum(ctx, ggml_mul(ctx, out, c));
    ggml_set_loss(loss);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, true);
    ggml_build_forward_expand(gf, loss);
    ggml_build_backward_expand(ctx, gf, nullptr, GGML_TYPE_F32, nullptr);
    ggml_tensor * g_c = ggml_cont(ctx, ggml_graph_get_grad(gf, vcur));
    ggml_build_forward_expand(gf, g_c);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
    if (!ggml_gallocr_alloc_graph(ga, gf)) { fprintf(stderr, "alloc failed\n"); exit(1); }
    ggml_graph_reset(gf);
    std::vector<float> vv(D * HK * T), kqv(NKV * T * H), cv(D * T * H), cachev(KV * D * HK, 0.5f);
    std::vector<int32_t> iv(T * D * HK);
    for (size_t i = 0; i < vv.size(); ++i) vv[i] = sinf(0.7f * (float) i);
    for (size_t i = 0; i < kqv.size(); ++i) kqv[i] = cosf(0.3f * (float) i);
    for (size_t i = 0; i < cv.size(); ++i) cv[i] = 1.0f + 0.1f * (float) (i % 7);
    for (int64_t t = 0; t < T; ++t) for (int64_t j = 0; j < D * HK; ++j) iv[t * D * HK + j] = (int32_t) (j * KV + t);
    ggml_backend_tensor_set(vcur, vv.data(), 0, vv.size() * 4); ggml_backend_tensor_set(kq, kqv.data(), 0, kqv.size() * 4);
    ggml_backend_tensor_set(c, cv.data(), 0, cv.size() * 4); ggml_backend_tensor_set(idx, iv.data(), 0, iv.size() * 4);
    ggml_backend_tensor_set(cache, cachev.data(), 0, cachev.size() * 4);
    ggml_backend_graph_compute(cpu, gf);
    std::vector<float> g(vv.size());
    ggml_backend_tensor_get(g_c, g.data(), 0, g.size() * 4);
    const int64_t grp = H / HK;
    std::vector<double> r(vv.size(), 0.0);
    for (int64_t h = 0; h < H; ++h) for (int64_t t2 = 0; t2 < T; ++t2) for (int64_t t = 0; t < T; ++t) for (int64_t d = 0; d < D; ++d)
        r[d + D * ((h / grp) + HK * t)] += (double) cv[d + D * (t2 + T * h)] * kqv[t + NKV * (t2 + T * h)];
    double dd = 0, mg = 0;
    for (size_t i = 0; i < g.size(); ++i) { dd = fmax(dd, fabs(g[i] - r[i])); mg = fmax(mg, fabs(r[i])); }
    printf("  V-cache (transposed) pattern, heads %lld / kv heads %lld: max|d v_cur| diff %.3e (|g| up to %.2f)\n", (long long) H, (long long) HK, dd, mg);
    if (!(dd < tol() && mg > 0.5)) { fprintf(stderr, "FAIL: transposed V-cache gradient wrong\n"); g_fail++; }
    ggml_gallocr_free(ga);
    ggml_free(ctx);
}

int main() {
    // MULMAT_GRAD_GPU=1 runs the same cases on the best non-CPU backend (CUDA): the backward graph is built by ggml, the kernels differ per backend
    ggml_backend_t cpu = nullptr;
    if (getenv("MULMAT_GRAD_GPU")) {
        cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
        if (!cpu) { fprintf(stderr, "no GPU backend\n"); return 1; }
    } else {
        cpu = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(cpu, 2);
    }
    printf("mul_mat broadcast backward (%s)\n", ggml_backend_name(cpu));
    run(cpu, 4, 4, false);
    run(cpu, 2, 4, false);
    run(cpu, 1, 4, false);
    run(cpu, 2, 4, true);
    run(cpu, 2, 8, false);
    run(cpu, 4, 4, false, true);
    run(cpu, 2, 4, false, true);
    run(cpu, 1, 4, false, true);
    run_cache(cpu, 4, 4, false);
    run_cache(cpu, 2, 4, false);
    run_cache(cpu, 2, 4, true);
    run_cache(cpu, 1, 4, true);
    run_vcache(cpu, 4, 4);
    run_vcache(cpu, 2, 4);
    run_vcache(cpu, 1, 4);
    ggml_backend_free(cpu);
    printf("%s\n", g_fail == 0 ? "ALL PASS" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}
