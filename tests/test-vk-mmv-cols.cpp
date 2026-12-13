// Task 21 / 23A: the 9..32 column mat-vec path of the Vulkan backend (DeepSeek-V4 verify of 9..32 rows; Task 23A took the limit from 16 to 32). On a device backend (env VK_TEST_BACKEND, default "Vulkan0"):
//   MUL_MAT F32 / F16 / Q8_0 at the V4 decode shapes and MUL_MAT_ID MXFP4 (256 experts, 6 used) with n = 1..32 columns / tokens:
//     * column j of an n-column result is BIT-IDENTICAL to the 2..8 column mat-vec result of the same input (the mat-vec path accumulates every column the same way,
//       whatever the column count; the mat-mat path (what n >= 9 used to take) does not),
//     * and matches the CPU backend within a tolerance (the CPU rounds activations to Q8_0 in front of Q8_0 / MXFP4 weights).
// SKIP (exit 0) without a device backend. Exit 1 on any failure.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

static std::mt19937 g_rng(4242);

static std::vector<float> rnd(size_t n, float lo, float hi) {
    std::vector<float> v(n);
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto & x : v) x = d(g_rng);
    return v;
}

static std::vector<uint8_t> weights(ggml_type t, int64_t k, int64_t rows) {
    std::vector<float> f = rnd((size_t) k * rows, -1.0f, 1.0f);
    std::vector<uint8_t> out(ggml_row_size(t, k) * rows);
    if (t == GGML_TYPE_F32) {
        memcpy(out.data(), f.data(), out.size());
    } else if (t == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(f.data(), (ggml_fp16_t *) out.data(), f.size());
    } else {
        ggml_quantize_chunk(t, f.data(), out.data(), 0, rows, k, nullptr);
    }
    return out;
}

// Runs out = mul_mat(W, X) (or mul_mat_id) on `be` and returns the F32 output (ne0 x ne1 x ne2 x 1, tightly packed).
struct op_case {
    bool        id = false;
    ggml_type   wt = GGML_TYPE_F32;
    int64_t     k = 0, m = 0;
    int64_t     n_expert = 256, n_used = 6;
    bool        per_slot = false;   // MUL_MAT_ID: src1 has n_used columns (the down projection) instead of 1
    const std::vector<uint8_t> * w = nullptr;
};

static bool run(ggml_backend_t be, const op_case & c, int64_t n, const std::vector<float> & x, const std::vector<int32_t> & ids, std::vector<float> & out) {
    ggml_init_params ip = { 64u * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * W, * X, * I = nullptr, * Y;
    if (!c.id) {
        W = ggml_new_tensor_2d(ctx, c.wt, c.k, c.m);
        X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.k, n);
        Y = ggml_mul_mat(ctx, W, X);
    } else {
        W = ggml_new_tensor_3d(ctx, c.wt, c.k, c.m, c.n_expert);
        X = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.k, c.per_slot ? c.n_used : 1, n);
        I = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_used, n);
        Y = ggml_mul_mat_id(ctx, W, X, I);
    }
    ggml_set_output(Y);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, Y);
    if (!ggml_backend_supports_op(be, Y)) {
        ggml_free(ctx);
        return false;
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) {
        ggml_free(ctx);
        return false;
    }
    ggml_backend_tensor_set(W, c.w->data(), 0, c.w->size());
    ggml_backend_tensor_set(X, x.data(), 0, x.size() * sizeof(float));
    if (I) {
        ggml_backend_tensor_set(I, ids.data(), 0, ids.size() * sizeof(int32_t));
    }
    const bool ok = ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS;
    out.resize(ggml_nelements(Y));
    if (ok) {
        ggml_backend_tensor_get(Y, out.data(), 0, out.size() * sizeof(float));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    double e = 0, r = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - b[i];
        e += d * d;
        r += (double) b[i] * b[i];
    }
    return r > 0 ? e / r : e;
}

int main() {
    const char * bn = getenv("VK_TEST_BACKEND");
    ggml_backend_t dev = ggml_backend_init_by_name(bn && *bn ? bn : "Vulkan0", nullptr);
    if (!dev) {
        printf("SKIP (no device backend %s)\n", bn && *bn ? bn : "Vulkan0");
        return 0;
    }
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 3);

    struct shape { const char * name; op_case c; double tol; };
    std::vector<shape> shapes;
    auto mm = [&](const char * name, ggml_type t, int64_t k, int64_t m, double tol) { op_case c; c.wt = t; c.k = k; c.m = m; shapes.push_back({ name, c, tol }); };
    mm("F32 hc-mix   m=24    k=16384", GGML_TYPE_F32, 16384, 24, 1e-6);
    mm("F16 router   m=256   k=4096 ", GGML_TYPE_F16, 4096, 256, 1e-6);
    mm("F16 indexer  m=1024  k=4096 ", GGML_TYPE_F16, 4096, 1024, 1e-6);
    mm("Q8_0 wq_a    m=1024  k=4096 ", GGML_TYPE_Q8_0, 4096, 1024, 5e-5);
    mm("Q8_0 wq_b    m=8192  k=1024 ", GGML_TYPE_Q8_0, 1024, 8192, 5e-5);
    mm("Q8_0 shexp   m=512   k=4096 ", GGML_TYPE_Q8_0, 4096, 512, 5e-5);
    auto mid = [&](const char * name, int64_t k, int64_t m, bool per_slot) { op_case c; c.id = true; c.wt = GGML_TYPE_MXFP4; c.k = k; c.m = m; c.per_slot = per_slot; shapes.push_back({ name, c, 5e-4 }); };
    mid("MXFP4 ID gate/up m=768  k=4096", 4096, 768, false);
    mid("MXFP4 ID down    m=4096 k=768 ", 768, 4096, true);

    int fails = 0, cases = 0;
    for (auto & s : shapes) {
        std::vector<uint8_t> w = weights(s.c.wt, s.c.k, s.c.m * (s.c.id ? s.c.n_expert : 1));
        s.c.w = &w;
        const int64_t nmax = 32;
        const int64_t xcols = s.c.id ? (s.c.per_slot ? s.c.n_used : 1) : 1;
        std::vector<float> xall = rnd((size_t) s.c.k * xcols * nmax, -1.0f, 1.0f);
        std::vector<int32_t> idall(s.c.n_used * nmax);
        for (int64_t t = 0; t < nmax; ++t) {
            // a few experts shared between tokens (the case the grouped path handles), the rest distinct
            for (int64_t u = 0; u < s.c.n_used; ++u) {
                idall[t * s.c.n_used + u] = (int32_t) ((u < 2 ? (u * 37 + t % 3) : (t * 11 + u * 17 + 5)) % s.c.n_expert);
            }
        }
        // single-column / single-token reference (the mat-vec path with one column)
        const size_t xs = (size_t) s.c.k * xcols;
        std::vector<std::vector<float>> single(nmax);
        bool have = true;
        // reference: a 2-column run of [column j, column j] (the 2..8 column mat-vec path, whose Q8_0 activation rounding the 9..32 columns must share; 1 column takes the
        // float-activation path of a different shader); column 0 of it is the single result
        for (int64_t j = 0; j < nmax && have; ++j) {
            std::vector<float> x2, y2;
            std::vector<int32_t> i2;
            for (int r = 0; r < 2; ++r) {
                x2.insert(x2.end(), xall.begin() + j * xs, xall.begin() + (j + 1) * xs);
                i2.insert(i2.end(), idall.begin() + j * s.c.n_used, idall.begin() + (j + 1) * s.c.n_used);
            }
            have = run(dev, s.c, 2, x2, i2, y2);
            single[j].assign(y2.begin(), y2.begin() + y2.size() / 2);
        }
        if (!have) {
            printf("UNSUPPORTED %s\n", s.name);
            continue;
        }
        for (int64_t n = 1; n <= nmax; ++n) {
            std::vector<float> x(xall.begin(), xall.begin() + n * xs), yd, yc;
            std::vector<int32_t> ids(idall.begin(), idall.begin() + n * s.c.n_used);
            const bool okd = run(dev, s.c, n, x, ids, yd);
            const bool okc = run(cpu, s.c, n, x, ids, yc);
            ++cases;
            bool bit = okd;   // n = 1 takes the float-activation shader for Q8_0, not the reference path: only the CPU tolerance applies there
            if (okd && n >= 2) {
                const size_t per = yd.size() / n;
                for (int64_t j = 0; j < n && bit; ++j) {
                    bit = memcmp(yd.data() + j * per, single[j].data(), per * sizeof(float)) == 0;
                }
            }
            const double e = (okd && okc) ? nmse(yd, yc) : 1.0;
            const bool pass = okd && okc && bit && e <= s.tol;
            if (!pass) ++fails;
            if (!pass || n == 1 || n == 8 || n == 9 || n == 16 || n == 17 || n == 32) {
                printf("%s %-30s n=%2lld  bitwise-vs-ref %s  nmse-vs-cpu %.2e (tol %.0e)\n", pass ? "ok  " : "FAIL", s.name, (long long) n, bit ? "yes" : "NO ", e, s.tol);
            }
        }
    }
    printf("%d cases, %d failures\n", cases, fails);
    ggml_backend_free(dev);
    ggml_backend_free(cpu);
    return fails ? 1 : 0;
}
