// GGML_OP_FLASH_ATTN_BACK on every GPU backend that advertises it, against an independent double-precision host
// reference of the attention gradient (dQ, dK, dV).
//
//   * head sizes 32, 64, 80, 96, 128, 256; GQA ratio 1 and 8; F32 and F16 K/V,
//   * causal mask, causal mask with a KV prefix (M > N), and a packed (block-diagonal, 3 documents) mask, no mask,
//   * with and without the forward output O and the forward log-sum-exp (the training graph passes both),
//     and with O/LSE written by the CUDA forward kernel itself when that kernel supports the shape.
//
// Every case is run FATTN_BACK_REPEAT times (default 16) on fresh buffers: a race fails only a few percent of single
// runs. On a failure the log names the bad elements; FATTN_BACK_DUMP_DIR=<dir> also dumps GPU and reference gradients.
//
// A shape the backend claims to support (supports_op) must match the reference; a shape it does not claim is
// reported as UNSUPPORTED (the graph falls back to the unfused path), never as a pass.
// Prints SKIP and exits 0 when no GPU backend is present.
//
// Sinks: GGML_OP_FLASH_ATTN_BACK has no sink input, so sink gradients are out of scope for this op.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>


struct problem {
    int D, N, M, nh, nkv, B;
    bool kv_f16;
    int mask_kind; // 0 none, 1 causal, 2 causal with KV prefix (M > N), 3 packed (3 causal documents)
    float dscale;  // scale of the incoming gradient dO (training gradients are tiny)
    int ol;        // 0 no O/LSE, 1 O/LSE from the host reference, 2 O/LSE written by the GPU forward kernel
};

static const char * mask_name(int k) {
    switch (k) { case 0: return "nomask"; case 1: return "causal"; case 2: return "prefix"; default: return "packed"; }
}
static const char * ol_name(int k) {
    switch (k) { case 0: return "noOL"; case 1: return "refOL"; default: return "fwdOL"; }
}

static float h2f(ggml_fp16_t x) { return ggml_fp16_to_fp32(x); }

struct data {
    std::vector<float> q, k, v, dO, mask;     // k, v already rounded to the K/V type
    std::vector<ggml_fp16_t> k16, v16;
    int Npad = 0;
};

static size_t qi(const problem & p, int d, int n, int h, int b) { return d + (size_t) p.D*(n + (size_t) p.N*(h + (size_t) p.nh*b)); }
static size_t ki(const problem & p, int d, int m, int g, int b) { return d + (size_t) p.D*(m + (size_t) p.M*(g + (size_t) p.nkv*b)); }
static size_t oi(const problem & p, int d, int h, int n, int b) { return d + (size_t) p.D*(h + (size_t) p.nh*(n + (size_t) p.N*b)); }

static data make_data(const problem & p, std::mt19937 & rng) {
    data x;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    x.q.resize((size_t) p.D*p.N*p.nh*p.B);
    x.k.resize((size_t) p.D*p.M*p.nkv*p.B);
    x.v.resize(x.k.size());
    x.dO.resize((size_t) p.D*p.nh*p.N*p.B);
    for (auto & e : x.q)  { e = nd(rng); }
    for (auto & e : x.k)  { e = nd(rng); }
    for (auto & e : x.v)  { e = nd(rng); }
    for (auto & e : x.dO) { e = nd(rng) * p.dscale; }
    if (p.kv_f16) {
        x.k16.resize(x.k.size()); x.v16.resize(x.v.size());
        for (size_t i = 0; i < x.k.size(); ++i) {
            x.k16[i] = ggml_fp32_to_fp16(x.k[i]); x.k[i] = h2f(x.k16[i]);
            x.v16[i] = ggml_fp32_to_fp16(x.v[i]); x.v[i] = h2f(x.v16[i]);
        }
    }
    x.Npad = (p.N + 63) / 64 * 64;
    if (p.mask_kind) {
        x.mask.assign((size_t) p.M*x.Npad, -INFINITY);
        const int off = p.M - p.N;
        const int d1 = p.N/3, d2 = 2*p.N/3; // packed document boundaries (N == M for kind 3)
        for (int n = 0; n < p.N; ++n) {
            for (int m = 0; m < p.M; ++m) {
                bool ok = false;
                if (p.mask_kind == 1) { ok = m <= n; }
                if (p.mask_kind == 2) { ok = m <= n + off; }
                if (p.mask_kind == 3) {
                    const int dn = n < d1 ? 0 : n < d2 ? 1 : 2, dm = m < d1 ? 0 : m < d2 ? 1 : 2;
                    ok = dn == dm && m <= n;
                }
                if (ok) { x.mask[(size_t) m + (size_t) p.M*n] = 0.0f; }
            }
        }
    }
    return x;
}

struct reference {
    std::vector<double> dq, dk, dv, O, lse; // O: [D, nh, N, B]; lse: [nh, N, B]
};

static reference host_reference(const problem & p, const data & x, float scale) {
    reference r;
    r.dq.assign(x.q.size(), 0.0); r.dk.assign(x.k.size(), 0.0); r.dv.assign(x.v.size(), 0.0);
    r.O.assign(x.dO.size(), 0.0); r.lse.assign((size_t) p.nh*p.N*p.B, 0.0);
    const int ratio = p.nh / p.nkv;
    std::vector<double> s(p.M), pr(p.M);
    for (int b = 0; b < p.B; ++b) for (int h = 0; h < p.nh; ++h) {
        const int g = h / ratio;
        for (int n = 0; n < p.N; ++n) {
            double mx = -INFINITY;
            for (int m = 0; m < p.M; ++m) {
                const float mk = p.mask_kind ? x.mask[(size_t) m + (size_t) p.M*n] : 0.0f;
                if (mk == -INFINITY) { s[m] = -INFINITY; continue; }
                double acc = 0;
                for (int d = 0; d < p.D; ++d) { acc += (double) x.q[qi(p, d, n, h, b)] * x.k[ki(p, d, m, g, b)]; }
                s[m] = acc*scale + mk;
                mx = std::max(mx, s[m]);
            }
            double sum = 0;
            for (int m = 0; m < p.M; ++m) { pr[m] = s[m] == -INFINITY ? 0.0 : std::exp(s[m] - mx); sum += pr[m]; }
            for (int m = 0; m < p.M; ++m) { pr[m] /= sum; }
            r.lse[((size_t) b*p.N + n)*p.nh + h] = mx + std::log(sum);
            double Di = 0;
            std::vector<double> dP(p.M, 0.0);
            for (int m = 0; m < p.M; ++m) {
                if (pr[m] == 0.0) { continue; }
                double a = 0;
                for (int d = 0; d < p.D; ++d) {
                    a += (double) x.dO[oi(p, d, h, n, b)] * x.v[ki(p, d, m, g, b)];
                    r.O[oi(p, d, h, n, b)] += pr[m] * x.v[ki(p, d, m, g, b)];
                }
                dP[m] = a;
                Di += pr[m]*a;
            }
            for (int m = 0; m < p.M; ++m) {
                if (pr[m] == 0.0) { continue; }
                const double dS = pr[m]*(dP[m] - Di)*scale;
                for (int d = 0; d < p.D; ++d) {
                    r.dq[qi(p, d, n, h, b)] += dS*x.k[ki(p, d, m, g, b)];
                    r.dk[ki(p, d, m, g, b)] += dS*x.q[qi(p, d, n, h, b)];
                    r.dv[ki(p, d, m, g, b)] += pr[m]*x.dO[oi(p, d, h, n, b)];
                }
            }
        }
    }
    return r;
}

struct gpu_out { std::vector<float> dq, dk, dv, lse_fwd; bool ran = false; const char * why = ""; };

static gpu_out run_gpu(ggml_backend_t be, const problem & p, const data & x, const reference & ref, float scale) {
    gpu_out out;
    ggml_init_params ip = { ggml_tensor_overhead()*32 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    const ggml_type kt = p.kv_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, p.D, p.N, p.nh,  p.B);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, kt,            p.D, p.M, p.nkv, p.B);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, kt,            p.D, p.M, p.nkv, p.B);
    ggml_tensor * d = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, p.D, p.nh, p.N,  p.B);
    ggml_tensor * mask = p.mask_kind ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p.M, x.Npad) : nullptr;
    ggml_tensor * O = nullptr, * lse = nullptr, * fwd = nullptr, * mask16 = nullptr;
    ggml_tensor * back = ggml_flash_attn_ext_back(ctx, q, k, v, d, mask, scale, 0.0f, 0.0f);
    if (!ggml_backend_supports_op(be, back)) { ggml_free(ctx); out.why = "supports_op=false"; return out; }
    if (p.ol == 1) {
        O   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, p.D, p.nh, p.N, p.B);
        lse = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) p.N*p.nh*p.B);
        back->src[5] = O; back->src[6] = lse;
    } else if (p.ol == 2) {
        // the forward kernel takes an F16 mask, the backward kernel an F32 one (the graph builder casts)
        mask16 = mask ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, p.M, x.Npad) : nullptr;
        fwd = ggml_flash_attn_ext(ctx, q, k, v, mask16, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(fwd, GGML_PREC_F32);
        if (!ggml_backend_supports_op(be, fwd)) { ggml_free(ctx); out.why = "forward unsupported"; return out; }
        lse = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) p.N*p.nh*p.B);
        ggml_set_output(lse);
        fwd->src[5] = lse;
        back->src[5] = fwd; back->src[6] = lse;
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    if (fwd) { ggml_build_forward_expand(gf, fwd); }
    ggml_build_forward_expand(gf, back);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) { ggml_free(ctx); out.why = "alloc failed"; return out; }
    ggml_backend_tensor_set(q, x.q.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k, p.kv_f16 ? (const void *) x.k16.data() : (const void *) x.k.data(), 0, ggml_nbytes(k));
    ggml_backend_tensor_set(v, p.kv_f16 ? (const void *) x.v16.data() : (const void *) x.v.data(), 0, ggml_nbytes(v));
    ggml_backend_tensor_set(d, x.dO.data(), 0, ggml_nbytes(d));
    if (mask) { ggml_backend_tensor_set(mask, x.mask.data(), 0, ggml_nbytes(mask)); }
    if (mask16) {
        std::vector<ggml_fp16_t> m16(x.mask.size());
        for (size_t i = 0; i < m16.size(); ++i) { m16[i] = ggml_fp32_to_fp16(x.mask[i]); }
        ggml_backend_tensor_set(mask16, m16.data(), 0, ggml_nbytes(mask16));
    }
    if (p.ol == 1) {
        std::vector<float> of(ref.O.begin(), ref.O.end()), lf(ref.lse.begin(), ref.lse.end());
        ggml_backend_tensor_set(O, of.data(), 0, ggml_nbytes(O));
        ggml_backend_tensor_set(lse, lf.data(), 0, ggml_nbytes(lse));
    }
    const ggml_status st = ggml_backend_graph_compute(be, gf);
    if (st != GGML_STATUS_SUCCESS) { ggml_backend_buffer_free(buf); ggml_free(ctx); out.why = "compute failed"; return out; }
    if (p.ol == 2) {
        out.lse_fwd.resize(ggml_nelements(lse));
        ggml_backend_tensor_get(lse, out.lse_fwd.data(), 0, ggml_nbytes(lse));
    }
    std::vector<float> all(ggml_nelements(back));
    ggml_backend_tensor_get(back, all.data(), 0, ggml_nbytes(back));
    const size_t tsize = sizeof(float);
    const size_t offs_k = GGML_PAD(ggml_nelements(q)*tsize, GGML_MEM_ALIGN);
    const size_t offs_v = offs_k + GGML_PAD(ggml_nelements(k)*tsize, GGML_MEM_ALIGN);
    out.dq.assign(all.begin(), all.begin() + ggml_nelements(q));
    out.dk.assign(all.begin() + offs_k/tsize, all.begin() + offs_k/tsize + ggml_nelements(k));
    out.dv.assign(all.begin() + offs_v/tsize, all.begin() + offs_v/tsize + ggml_nelements(v));
    out.ran = true;
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

// Where the error sits: the number of elements off by more than 5 % of the reference RMS, and the worst one.
// A race or a stale buffer corrupts a few rows (a handful of bad elements), a numerics problem smears
// the error over everything; the nightly log has to tell the two apart without a rerun.
static void describe_error(const char * name, const std::vector<float> & a, const std::vector<double> & ref) {
    double den = 0;
    for (double r : ref) { den += r*r; }
    const double rms = std::sqrt(den / std::max<size_t>(ref.size(), 1));
    size_t bad = 0, worst = 0;
    double worst_e = -1;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double e = std::fabs((double) a[i] - ref[i]);
        if (!(e <= worst_e)) { worst_e = e; worst = i; }
        if (!(e <= 0.05*rms)) { bad++; }
    }
    fprintf(stderr, "    %s: %zu of %zu elements off by > 5%% of rms %.3e; worst index %zu gpu=%.6e ref=%.6e\n",
            name, bad, ref.size(), rms, worst, (double) a[worst], ref[worst]);
}

// FATTN_BACK_DUMP_DIR=<dir>: write the failing run's gradients, the reference and the case index there
static void dump_failure(size_t idx, int rep, const gpu_out & g, const reference & ref) {
    const char * dir = getenv("FATTN_BACK_DUMP_DIR");
    if (!dir) { return; }
    auto put = [&](const char * name, const void * p, size_t bytes) {
        char path[512];
        snprintf(path, sizeof(path), "%s/fattn-back-case%zu-rep%d-%s.bin", dir, idx, rep, name);
        if (FILE * f = fopen(path, "wb")) { fwrite(p, 1, bytes, f); fclose(f); }
    };
    put("gpu-dq", g.dq.data(), g.dq.size()*sizeof(float));
    put("gpu-dk", g.dk.data(), g.dk.size()*sizeof(float));
    put("gpu-dv", g.dv.data(), g.dv.size()*sizeof(float));
    put("ref-dq", ref.dq.data(), ref.dq.size()*sizeof(double));
    put("ref-dk", ref.dk.data(), ref.dk.size()*sizeof(double));
    put("ref-dv", ref.dv.data(), ref.dv.size()*sizeof(double));
}

// relative L2 error ||a - ref|| / ||ref||
static double rel_err(const std::vector<float> & a, const std::vector<double> & ref) {
    double num = 0, den = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double e = a[i] - ref[i];
        if (!std::isfinite((double) a[i])) { return INFINITY; }
        num += e*e; den += ref[i]*ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

static std::vector<problem> all_cases() {
    std::vector<problem> v;
    for (int D : { 32, 64, 80, 96, 128, 256 }) for (int gqa : { 1, 8 }) for (int f16 : { 0, 1 }) for (int mk : { 0, 1, 2, 3 }) for (int ol : { 0, 1, 2 }) {
        problem p;
        p.D = D; p.nh = gqa == 1 ? 2 : 8; p.nkv = p.nh / gqa; p.B = (mk == 3) ? 2 : 1;
        p.N = (mk == 3) ? 192 : (mk == 2 ? 96 : 130); // 130 is not a multiple of any tile size
        p.M = (mk == 2) ? 224 : p.N;
        p.kv_f16 = f16; p.mask_kind = mk; p.ol = ol; p.dscale = 1.0f;
        if (D == 256 && mk == 2) { p.M = 160; }
        v.push_back(p);
    }
    // long KV: the generic (D=256) kernel needs > 48 KB of dynamic shared memory once M is a few thousand
    for (int D : { 128, 256 }) for (int f16 : { 0, 1 }) {
        problem p;
        p.D = D; p.nh = 2; p.nkv = 2; p.B = 1; p.N = 64; p.M = 6400; p.kv_f16 = f16; p.mask_kind = 2; p.ol = 1; p.dscale = 1.0f;
        v.push_back(p);
    }
    // tiny incoming gradients (a low-precision dO would flush to zero)
    for (int D : { 64, 128, 256 }) for (int f16 : { 0, 1 }) for (int ol : { 0, 1 }) {
        problem p;
        p.D = D; p.nh = 4; p.nkv = 2; p.B = 1; p.N = 130; p.M = 130; p.kv_f16 = f16; p.mask_kind = 1; p.ol = ol; p.dscale = 1e-5f;
        v.push_back(p);
    }
    return v;
}

static double g_tol() { return getenv("FATTN_BACK_TOL") ? atof(getenv("FATTN_BACK_TOL")) : 5e-3; }

// exit codes of a single case: 0 pass, 1 wrong gradient, 10 not claimed supported / not runnable, 11 no GPU
static int run_one(size_t idx) {
    ggml_backend_t be = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && !be; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            be = ggml_backend_dev_init(dev, nullptr);
            if (be && idx == 0) { printf("GPU backend: %s\n", ggml_backend_dev_name(dev)); }
        }
    }
    if (!be) { return 11; }
    const problem p = all_cases()[idx];
    std::mt19937 rng(1234 + (unsigned) idx);
    const float scale = 1.0f / std::sqrt((float) p.D);
    data x = make_data(p, rng);
    reference ref = host_reference(p, x, scale);
    char tag[160];
    snprintf(tag, sizeof(tag), "D=%-3d gqa=%d kv=%s %-6s %-5s N=%d M=%d B=%d dO*%.0e", p.D, p.nh/p.nkv, p.kv_f16 ? "f16" : "f32", mask_name(p.mask_kind), ol_name(p.ol), p.N, p.M, p.B, (double) p.dscale);
    // The same problem is run FATTN_BACK_REPEAT times (default 16) on a fresh graph and buffers each time. A kernel
    // with a race fails a few percent of single runs, which one nightly run per case turns into a coin flip on
    // an unrelated night; the repeats make that failure certain instead of intermittent.
    const int reps = getenv("FATTN_BACK_REPEAT") ? std::max(1, atoi(getenv("FATTN_BACK_REPEAT"))) : 16;
    const double tol = g_tol();
    int n_bad = 0;
    double w_eq = 0, w_ek = 0, w_ev = 0, w_lse = 0;
    for (int rep = 0; rep < reps; ++rep) {
        gpu_out g = run_gpu(be, p, x, ref, scale);
        if (!g.ran) { printf("UNSUPPORTED %s (%s)\n", tag, g.why); return 10; }
        const double eq = rel_err(g.dq, ref.dq), ek = rel_err(g.dk, ref.dk), ev = rel_err(g.dv, ref.dv);
        bool ok = eq < tol && ek < tol && ev < tol;
        double lse_err = 0;
        if (p.ol == 2 && g.lse_fwd.size() != ref.lse.size()) { printf("FAIL %s  forward LSE has %zu elements, expected %zu\n", tag, g.lse_fwd.size(), ref.lse.size()); return 1; }
        if (p.ol == 2) { // the forward kernel's own LSE must be the log-sum-exp of the scaled, masked logits
            for (size_t i = 0; i < ref.lse.size(); ++i) {
                lse_err = std::max(lse_err, std::fabs((double) g.lse_fwd[i] - ref.lse[i])); if (getenv("FATTN_BACK_DEBUG") && i < 4) { fprintf(stderr, "lse[%zu] gpu=%f ref=%f\n", i, g.lse_fwd[i], ref.lse[i]); }
            }
            ok = ok && lse_err < 5e-3;
        }
        if (!ok) {
            n_bad++;
            fprintf(stderr, "  case %zu repeat %d/%d FAILED: dQ=%.2e dK=%.2e dV=%.2e lse=%.2e\n", idx, rep, reps, eq, ek, ev, lse_err);
            describe_error("dQ", g.dq, ref.dq); describe_error("dK", g.dk, ref.dk); describe_error("dV", g.dv, ref.dv);
            dump_failure(idx, rep, g, ref);
        }
        w_eq = std::max(w_eq, eq); w_ek = std::max(w_ek, ek); w_ev = std::max(w_ev, ev); w_lse = std::max(w_lse, lse_err);
    }
    printf("%s %s  err dQ=%.2e dK=%.2e dV=%.2e", n_bad == 0 ? "PASS" : "FAIL", tag, w_eq, w_ek, w_ev);
    if (p.ol == 2) { printf("  fwd-LSE max|diff|=%.2e", w_lse); }
    printf("  (worst of %d runs", reps);
    if (n_bad) { printf(", %d FAILED", n_bad); }
    printf(")\n");
    return n_bad == 0 ? 0 : 1;
}

// Every case runs in its own process: a shape that supports_op claims but that aborts the process is a failure,
// and one bad case must not hide the rest of the matrix.
int main(int argc, char ** argv) {
    if (argc == 3 && !strcmp(argv[1], "--case")) { return run_one((size_t) atoi(argv[2])); }
    const size_t n = all_cases().size();
    int n_run = 0, n_pass = 0, n_fail = 0, n_unsupp = 0;
    for (size_t i = 0; i < n; ++i) {
        fflush(stdout);
        const pid_t pid = fork();
        if (pid == 0) {
            const std::string idx = std::to_string(i);
            execl("/proc/self/exe", argv[0], "--case", idx.c_str(), (char *) nullptr);
            _exit(127);
        }
        int st = 0;
        waitpid(pid, &st, 0);
        const int rc = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
        if (rc == 11) { printf("SKIP (no GPU backend)\n"); return 0; }
        if (rc == 0) { n_run++; n_pass++; }
        else if (rc == 10) { n_unsupp++; }
        else if (rc == 1) { n_run++; n_fail++; }
        else { n_run++; n_fail++; printf("FAIL case %zu: process aborted (status %d)\n", i, st); }
    }
    printf("%d cases ran, %d passed, %d failed, %d unsupported (tol %.1e)\n", n_run, n_pass, n_fail, n_unsupp, g_tol());
    return n_fail ? 1 : 0;
}
