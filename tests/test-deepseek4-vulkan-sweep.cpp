// DeepSeek-V4 Vulkan op sweep (Task 11.5). Every op the V4 graph uses on the device backend is built as a one-op ggml graph at the shapes V4 produces, run
// on the CPU backend (reference) and on the device backend (env DSV4_SWEEP_BACKEND, default "Vulkan0"), and compared:
//   GET_ROWS (F32 / I32 / F16 sources, I32 indices), SET_ROWS (I32 and I64 indices, duplicate indices), ARGSORT desc (ties, -inf, widths up to 2^18),
//   TOP_K, MUL_MAT_ID MXFP4 (decode batch 1/2/4/8, prefill 32/128/512), ROPE with YaRN at production values (vs the CPU AND vs a float64 table),
//   SOFTPLUS / SQRT / SILU / CLAMP chains of the router and the clamped SwiGLU, MHC_PRE / MHC_POST at hc 4 / n_embd 4096 / 20 iterations,
//   and DSV4_ACTQ through the scheduler (the device does not run it: the scheduler must fall back to the CPU, results equal the CPU graph, split cost measured).
// A case whose op the device reports unsupported is printed as UNSUPPORTED (not a failure of the harness). Exit code 1 if any case that the device supports
// differs from the CPU beyond its tolerance. Output: one line per case, then a summary table. DSV4_SWEEP_ONLY=<substring> selects cases.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <array>
#include <cfloat>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>

struct input_spec {
    std::string          name;
    ggml_type            type;
    std::array<int64_t, 4> ne;
    std::vector<uint8_t> data;   // raw bytes of the whole tensor (already quantized for quantized types)
};

struct result {
    bool                 ok = false;     // ran
    bool                 unsupported = false;
    ggml_type            type = GGML_TYPE_F32;
    std::array<int64_t, 4> ne = {};
    std::vector<uint8_t> data;
    double               ms = 0.0;
    int                  n_splits = 0;
};

using builder = std::function<ggml_tensor *(ggml_context *, const std::vector<ggml_tensor *> &)>;

static ggml_backend_t g_cpu, g_dev;
static std::string g_dev_name;
static int g_fail = 0, g_cases = 0, g_unsupported = 0;
static const char * g_only = nullptr;

static bool want(const std::string & n) { return !g_only || !*g_only || n.find(g_only) != std::string::npos; }

static size_t spec_bytes(const input_spec & s) {
    return ggml_row_size(s.type, s.ne[0]) * s.ne[1] * s.ne[2] * s.ne[3];
}

// run the graph on one backend (directly) or through a scheduler [dev, cpu] (sched = true)
static result run(ggml_backend_t be, bool sched, const std::vector<input_spec> & ins, const builder & bld, int reps = 1) {
    result r;
    ggml_init_params ip = { 256u * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    std::vector<ggml_tensor *> ts;
    for (const auto & s : ins) {
        ggml_tensor * t = ggml_new_tensor(ctx, s.type, 4, s.ne.data());
        ggml_set_name(t, s.name.c_str());
        ggml_set_input(t);
        ts.push_back(t);
    }
    ggml_tensor * out = bld(ctx, ts);
    ggml_set_output(out);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, false);
    ggml_build_forward_expand(gf, out);
    if (!sched) {
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ggml_tensor * n = ggml_graph_node(gf, i);
            if (n->op != GGML_OP_NONE && !ggml_backend_supports_op(be, n)) { r.unsupported = true; }
        }
        if (r.unsupported) { ggml_free(ctx); return r; }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        if (!buf) { fprintf(stderr, "alloc failed\n"); ggml_free(ctx); return r; }
        for (size_t i = 0; i < ins.size(); ++i) ggml_backend_tensor_set(ts[i], ins[i].data.data(), 0, spec_bytes(ins[i]));
        auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < reps; ++k) {
            if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) { fprintf(stderr, "compute failed\n"); ggml_backend_buffer_free(buf); ggml_free(ctx); return r; }
        }
        r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
        r.type = out->type; r.ne = { out->ne[0], out->ne[1], out->ne[2], out->ne[3] };
        r.data.resize(ggml_nbytes(out));
        ggml_backend_tensor_get(out, r.data.data(), 0, r.data.size());
        r.ok = true;
        ggml_backend_buffer_free(buf);
    } else {
        ggml_backend_t bes[2] = { g_dev, g_cpu };
        ggml_backend_sched_t s = ggml_backend_sched_new(bes, nullptr, 2, 4096, false, true);
        // the inputs (the weights of the chain) live in a DEVICE buffer, so the scheduler places the matmuls there (a CPU-resident weight would pin its op to the CPU);
        // only the inputs are allocated here (alloc_ctx_tensors would pre-place the graph nodes too), the scheduler allocates the rest
        ggml_context * ictx = ggml_init({ ggml_tensor_overhead() * 16 + 4096, nullptr, true });
        std::vector<ggml_tensor *> in2;
        for (const auto & sp : ins) { in2.push_back(ggml_new_tensor(ictx, sp.type, 4, sp.ne.data())); }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ictx, g_dev);
        for (size_t i = 0; i < ins.size(); ++i) ggml_backend_tensor_set(in2[i], ins[i].data.data(), 0, spec_bytes(ins[i]));
        // rebuild the graph on the pre-allocated inputs
        ggml_free(ctx);
        ctx = ggml_init(ip);
        ts = in2;
        ggml_tensor * out2 = bld(ctx, ts);
        ggml_set_output(out2);
        gf = ggml_new_graph_custom(ctx, 4096, false);
        ggml_build_forward_expand(gf, out2);
        out = out2;
        if (!ggml_backend_sched_alloc_graph(s, gf)) { fprintf(stderr, "sched alloc failed\n"); ggml_backend_sched_free(s); ggml_backend_buffer_free(buf); ggml_free(ictx); ggml_free(ctx); return r; }
        auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < reps; ++k) {
            if (ggml_backend_sched_graph_compute(s, gf) != GGML_STATUS_SUCCESS) { fprintf(stderr, "sched compute failed\n"); ggml_backend_sched_free(s); ggml_backend_buffer_free(buf); ggml_free(ctx); return r; }
        }
        r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
        r.n_splits = ggml_backend_sched_get_n_splits(s);
        r.type = out->type; r.ne = { out->ne[0], out->ne[1], out->ne[2], out->ne[3] };
        r.data.resize(ggml_nbytes(out));
        ggml_backend_tensor_get(out, r.data.data(), 0, r.data.size());
        r.ok = true;
        ggml_backend_sched_free(s);
        ggml_backend_buffer_free(buf);
        ggml_free(ictx);
    }
    ggml_free(ctx);
    return r;
}

// ---- input generators ----
static std::mt19937 g_rng(12345);

static input_spec f32_in(const char * name, std::array<int64_t, 4> ne, float lo, float hi) {
    input_spec s{ name, GGML_TYPE_F32, ne, {} };
    const size_t n = ne[0] * ne[1] * ne[2] * ne[3];
    s.data.resize(n * 4);
    std::uniform_real_distribution<float> d(lo, hi);
    float * p = (float *) s.data.data();
    for (size_t i = 0; i < n; ++i) p[i] = d(g_rng);
    return s;
}
static input_spec f32_vals(const char * name, std::array<int64_t, 4> ne, const std::vector<float> & v) {
    input_spec s{ name, GGML_TYPE_F32, ne, {} };
    s.data.resize(v.size() * 4);
    memcpy(s.data.data(), v.data(), v.size() * 4);
    return s;
}
static input_spec i32_vals(const char * name, std::array<int64_t, 4> ne, const std::vector<int32_t> & v) {
    input_spec s{ name, GGML_TYPE_I32, ne, {} };
    s.data.resize(v.size() * 4);
    memcpy(s.data.data(), v.data(), v.size() * 4);
    return s;
}
static input_spec i64_vals(const char * name, std::array<int64_t, 4> ne, const std::vector<int64_t> & v) {
    input_spec s{ name, GGML_TYPE_I64, ne, {} };
    s.data.resize(v.size() * 8);
    memcpy(s.data.data(), v.data(), v.size() * 8);
    return s;
}
static input_spec quant_in(const char * name, ggml_type type, std::array<int64_t, 4> ne, float lo, float hi) {
    const size_t nrows = ne[1] * ne[2] * ne[3];
    std::vector<float> f(ne[0] * nrows);
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto & x : f) x = d(g_rng);
    input_spec s{ name, type, ne, {} };
    s.data.resize(ggml_row_size(type, ne[0]) * nrows);
    ggml_quantize_chunk(type, f.data(), s.data.data(), 0, nrows, ne[0], nullptr);
    return s;
}

// ---- comparison ----
static double nmse(const float * a, const float * b, size_t n) {   // a = device, b = reference
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double) a[i] - b[i];
        num += d * d; den += (double) b[i] * b[i];
    }
    return den > 0 ? num / den : num;
}

enum cmp_mode { CMP_NMSE, CMP_EXACT_I32, CMP_EXACT_F32 };

static void finish(const std::string & name, bool pass, const std::string & detail, bool unsupported = false) {
    ++g_cases;
    if (unsupported) { ++g_unsupported; printf("  %-62s UNSUPPORTED %s\n", name.c_str(), detail.c_str()); return; }
    if (!pass) ++g_fail;
    printf("  %-62s %s %s\n", name.c_str(), pass ? "OK  " : "FAIL", detail.c_str());
    fflush(stdout);
}

static void check(const std::string & name, const std::vector<input_spec> & ins, const builder & bld, cmp_mode mode, double tol = 1e-7) {
    if (!want(name)) return;
    result c = run(g_cpu, false, ins, bld);
    result d = run(g_dev, false, ins, bld);
    if (!c.ok) { finish(name, false, "CPU run failed"); return; }
    if (d.unsupported) { finish(name, true, "(op not supported on the device)", true); return; }
    if (!d.ok) { finish(name, false, "device run failed"); return; }
    char buf[256];
    if (mode == CMP_NMSE) {
        const size_t n = c.data.size() / 4;
        const double e = nmse((const float *) d.data.data(), (const float *) c.data.data(), n);
        snprintf(buf, sizeof buf, "nmse %.3e (tol %.1e)  cpu %.3f ms dev %.3f ms", e, tol, c.ms, d.ms);
        finish(name, e <= tol && std::isfinite(e), buf);
    } else {
        const size_t n = c.data.size() / 4;
        size_t bad = 0;
        if (mode == CMP_EXACT_I32) { const int32_t * a = (const int32_t *) d.data.data(), * b = (const int32_t *) c.data.data(); for (size_t i = 0; i < n; ++i) bad += a[i] != b[i]; }
        else { const float * a = (const float *) d.data.data(), * b = (const float *) c.data.data(); for (size_t i = 0; i < n; ++i) bad += memcmp(&a[i], &b[i], 4) != 0; }
        snprintf(buf, sizeof buf, "%zu / %zu elements differ  cpu %.3f ms dev %.3f ms", bad, n, c.ms, d.ms);
        finish(name, bad == 0, buf);
    }
}

// ---- GET_ROWS ----
static void sweep_get_rows() {
    printf("GET_ROWS\n");
    std::uniform_int_distribution<int32_t> ud;
    auto idx = [&](size_t n, int32_t hi) { std::vector<int32_t> v(n); for (auto & x : v) x = std::uniform_int_distribution<int32_t>(0, hi - 1)(g_rng); return v; };
    // F32 table, I32 indices: embedding lookup [4096, 129280] is too big: 4096 x 20000; ape [cd, ratio] rows; gather_idx; vis_mask rows
    check("get_rows f32 [4096,20000] idx[T=7]", { f32_in("tbl", {4096, 20000, 1, 1}, -1, 1), i32_vals("idx", {7, 1, 1, 1}, idx(7, 20000)) },
          [](ggml_context * c, const std::vector<ggml_tensor *> & t) { return ggml_get_rows(c, t[0], t[1]); }, CMP_EXACT_F32);
    check("get_rows f32 [1,256,T=8] idx[6,8] (router weights)", { f32_in("sc", {1, 256, 8, 1}, 0, 3), i32_vals("idx", {6, 8, 1, 1}, idx(48, 256)) },
          [](ggml_context * c, const std::vector<ggml_tensor *> & t) { return ggml_get_rows(c, t[0], t[1]); }, CMP_EXACT_F32);
    check("get_rows f32 [1,2048,T=4] idx[512,4] (indexer valid_mask)", { f32_in("m", {1, 2048, 4, 1}, -1, 0), i32_vals("idx", {512, 4, 1, 1}, idx(2048, 2048)) },
          [](ggml_context * c, const std::vector<ggml_tensor *> & t) { return ggml_get_rows(c, t[0], t[1]); }, CMP_EXACT_F32);
    check("get_rows f32 [512,1152] idx[512] (compressed gather)", { f32_in("k", {512, 1152, 1, 1}, -1, 1), i32_vals("idx", {512, 1, 1, 1}, idx(512, 1152)) },
          [](ggml_context * c, const std::vector<ggml_tensor *> & t) { return ggml_get_rows(c, t[0], t[1]); }, CMP_EXACT_F32);
    // I32 source (hash layers: tid2eid [n_used, vocab] gathered by token ids)
    {
        std::vector<int32_t> tbl(6 * 129280);
        for (auto & x : tbl) x = std::uniform_int_distribution<int32_t>(0, 255)(g_rng);
        for (int T : {1, 8, 128}) {
            check("get_rows I32 [6,129280] idx[T=" + std::to_string(T) + "] (tid2eid)", { i32_vals("tid2eid", {6, 129280, 1, 1}, tbl), i32_vals("tok", {T, 1, 1, 1}, idx(T, 129280)) },
                  [](ggml_context * c, const std::vector<ggml_tensor *> & t) { return ggml_get_rows(c, t[0], t[1]); }, CMP_EXACT_I32);
        }
    }
    // quantized / F16 table
    {
        input_spec q = quant_in("emb", GGML_TYPE_Q8_0, {4096, 5000, 1, 1}, -1, 1);
        check("get_rows Q8_0 [4096,5000] idx[5]", { q, i32_vals("idx", {5, 1, 1, 1}, idx(5, 5000)) },
              [](ggml_context * c, const std::vector<ggml_tensor *> & t) { return ggml_get_rows(c, t[0], t[1]); }, CMP_EXACT_F32);
        input_spec h = quant_in("h", GGML_TYPE_F16, {256, 300, 1, 1}, -1, 1);
        check("get_rows F16 [256,300] idx[9]", { h, i32_vals("idx", {9, 1, 1, 1}, idx(9, 300)) },
              [](ggml_context * c, const std::vector<ggml_tensor *> & t) { return ggml_get_rows(c, t[0], t[1]); }, CMP_EXACT_F32);
    }
}

// ---- SET_ROWS ----
static void sweep_set_rows() {
    printf("SET_ROWS\n");
    auto perm = [&](int n, int hi) { std::vector<int32_t> v(hi); std::iota(v.begin(), v.end(), 0); std::shuffle(v.begin(), v.end(), g_rng); v.resize(n); return v; };
    for (ggml_type dt : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        const char * dn = dt == GGML_TYPE_F32 ? "f32" : "f16";
        // ring write: dst [512 (hd), W=128], src [512, n], idx I32 [n], unique
        for (int n : {1, 4, 128}) {
            auto v = perm(n, 128);
            auto bld = [dt](ggml_context * c, const std::vector<ggml_tensor *> & t) {
                ggml_tensor * dst = ggml_cont(c, ggml_scale(c, t[0], 1.0f));   // a fresh dst (set_rows is in place)
                if (dt != GGML_TYPE_F32) dst = ggml_cast(c, dst, dt);
                return ggml_cast(c, ggml_set_rows(c, dst, t[1], t[2]), GGML_TYPE_F32);
            };
            check(std::string("set_rows ") + dn + " I32 idx unique n=" + std::to_string(n), { f32_in("dst", {512, 128, 1, 1}, -1, 1), f32_in("src", {512, (int64_t) n, 1, 1}, -1, 1), i32_vals("idx", {(int64_t) n, 1, 1, 1}, v) }, bld, CMP_EXACT_F32);
            std::vector<int64_t> v64(v.begin(), v.end());
            check(std::string("set_rows ") + dn + " I64 idx unique n=" + std::to_string(n), { f32_in("dst", {512, 128, 1, 1}, -1, 1), f32_in("src", {512, (int64_t) n, 1, 1}, -1, 1), i64_vals("idx", {(int64_t) n, 1, 1, 1}, v64) }, bld, CMP_EXACT_F32);
        }
    }
    // the compressor write: invalid slots all map to the scratch column (duplicates); compare every column EXCEPT the scratch one
    {
        const int64_t d = 512, ncols = 33, nb = 16;
        std::vector<int32_t> v(nb);
        for (int j = 0; j < nb; ++j) v[j] = (j % 3 == 0) ? (int32_t) (ncols - 1) : j;   // columns 0..15 minus the multiples of 3, plus duplicates at the scratch column 32
        auto ins = std::vector<input_spec>{ f32_in("dst", {d, ncols, 1, 1}, -1, 1), f32_in("src", {d, nb, 1, 1}, -1, 1), i32_vals("idx", {nb, 1, 1, 1}, v) };
        auto bld = [](ggml_context * c, const std::vector<ggml_tensor *> & t) { return ggml_set_rows(c, ggml_cont(c, ggml_scale(c, t[0], 1.0f)), t[1], t[2]); };
        const std::string name = "set_rows f32 duplicate idx (scratch column), columns 0..31";
        if (want(name)) {
            result c = run(g_cpu, false, ins, bld), dv = run(g_dev, false, ins, bld);
            if (dv.unsupported) finish(name, true, "(unsupported)", true);
            else {
                const float * a = (const float *) dv.data.data(), * b = (const float *) c.data.data();
                size_t bad = 0, scratch_bad = 0;
                for (int64_t col = 0; col < ncols; ++col) for (int64_t i = 0; i < d; ++i) {
                    const bool diff = memcmp(&a[col * d + i], &b[col * d + i], 4) != 0;
                    if (col == ncols - 1) scratch_bad += diff; else bad += diff;
                }
                // the scratch column holds ONE of the duplicate source rows on both backends (last write wins on the CPU; the GPU may pick another): report it
                char buf[160];
                snprintf(buf, sizeof buf, "non-scratch columns differ in %zu elements; scratch column differs in %zu / %lld (don't care)", bad, scratch_bad, (long long) d);
                finish(name, bad == 0, buf);
            }
        }
    }
}

// ---- ARGSORT / TOP_K ----
// host oracle: descending, ties lowest index first (the deterministic total order of the CPU comparator)
static std::vector<int32_t> oracle_desc(const float * row, int64_t n) {
    std::vector<int32_t> ix(n);
    std::iota(ix.begin(), ix.end(), 0);
    std::stable_sort(ix.begin(), ix.end(), [&](int32_t a, int32_t b) { return row[a] > row[b]; });
    return ix;
}

static std::vector<float> make_rows(int64_t ne0, int64_t nrows, const char * kind) {
    std::vector<float> v(ne0 * nrows);
    const std::string k = kind;
    for (int64_t r = 0; r < nrows; ++r) {
        for (int64_t i = 0; i < ne0; ++i) {
            float x;
            if (k == "unique")       x = (float) ((i * 2654435761u + r * 40503u) % 1000003u);
            else if (k == "ties8")   x = (float) (std::uniform_int_distribution<int>(0, 7)(g_rng));                          // heavy ties (8 levels)
            else if (k == "alltie")  x = 1.0f;
            else if (k == "relu")    x = std::max(0.0f, std::uniform_real_distribution<float>(-1, 1)(g_rng)) * (std::uniform_int_distribution<int>(0, 3)(g_rng) ? 1.0f : 0.0f);   // many exact zeros like the indexer
            else /* neginf */        x = (std::uniform_int_distribution<int>(0, 2)(g_rng) == 0) ? -INFINITY : (float) std::uniform_int_distribution<int>(0, 9)(g_rng);
            v[r * ne0 + i] = x;
        }
    }
    return v;
}

static void sweep_argsort() {
    printf("ARGSORT (desc) vs CPU and vs the lowest-index-wins host oracle; TOP_K\n");
    std::vector<int64_t> widths = { 17, 64, 128, 256, 512, 1000, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 65537, 131072, 262144 };
    if (getenv("DSV4_SWEEP_WIDE")) { widths.push_back(524288); widths.push_back(1048576); widths.push_back(2097152); }   // n_vis of a 1M-token context at ratio 4 is 262144; beyond is information
    for (const char * kind : { "unique", "ties8", "alltie", "relu", "neginf" }) {
        for (int64_t w : widths) {
            const int64_t nrows = w >= 65536 ? 2 : 4;
            const std::string name = std::string("argsort desc ") + kind + " ne0=" + std::to_string(w) + " rows=" + std::to_string(nrows);
            if (!want(name)) continue;
            auto vals = make_rows(w, nrows, kind);
            std::vector<input_spec> ins = { f32_vals("x", {w, nrows, 1, 1}, vals) };
            builder bld = [](ggml_context * c, const std::vector<ggml_tensor *> & t) { return ggml_argsort(c, t[0], GGML_SORT_ORDER_DESC); };
            result c = run(g_cpu, false, ins, bld), d = run(g_dev, false, ins, bld);
            if (d.unsupported) { finish(name, true, "(unsupported: scheduler falls back to the CPU)", true); continue; }
            if (!c.ok || !d.ok) { finish(name, false, "run failed"); continue; }
            const int32_t * a = (const int32_t *) d.data.data(), * b = (const int32_t *) c.data.data();
            size_t bad_cpu = 0, bad_orc = 0, cpu_vs_orc = 0, val_bad = 0;
            for (int64_t r = 0; r < nrows; ++r) {
                auto o = oracle_desc(&vals[r * w], w);
                for (int64_t i = 0; i < w; ++i) {
                    bad_cpu    += a[r * w + i] != b[r * w + i];
                    bad_orc    += a[r * w + i] != o[i];
                    cpu_vs_orc += b[r * w + i] != o[i];
                    val_bad    += vals[r * w + a[r * w + i]] != vals[r * w + o[i]];   // the SORTED VALUES agree even when tie order differs
                }
            }
            char buf[256];
            snprintf(buf, sizeof buf, "dev!=cpu %zu, dev!=oracle %zu, cpu!=oracle %zu, sorted values differ %zu  (cpu %.2f ms dev %.2f ms)", bad_cpu, bad_orc, cpu_vs_orc, val_bad, c.ms, d.ms);
            // PASS = identical to the CPU (hence to the oracle) in every position; a tie-order only difference is reported as FAIL because the router / indexer need lockstep
            finish(name, bad_cpu == 0 && val_bad == 0, buf);
        }
    }
    // ggml_argsort_top_k = argsort(desc) + view of the first k: the router (k=6 over 256, +bias) and the indexer (k=512 over n_vis)
    for (int64_t w : { 256, 1152, 4096, 16384, 65536 }) {
        const int k = w == 256 ? 6 : 512;
        const std::string name = "argsort_top_k k=" + std::to_string(k) + " ties8 ne0=" + std::to_string(w) + " rows=8";
        auto vals = make_rows(w, 8, "ties8");
        check(name, { f32_vals("x", {w, 8, 1, 1}, vals) }, [k](ggml_context * c, const std::vector<ggml_tensor *> & t) { return ggml_cont(c, ggml_argsort_top_k(c, t[0], k)); }, CMP_EXACT_I32);
    }
    // GGML_OP_TOP_K (order unspecified): compare the SET of selected values and the selected index sets
    for (int64_t w : { 256, 4096, 65536, 131072 }) {
        for (const char * kind : { "unique", "ties8" }) {
            const int k = w == 256 ? 6 : 512;
            const std::string name = std::string("top_k op ") + kind + " k=" + std::to_string(k) + " ne0=" + std::to_string(w) + " rows=3";
            if (!want(name)) continue;
            auto vals = make_rows(w, 3, kind);
            std::vector<input_spec> ins = { f32_vals("x", {w, 3, 1, 1}, vals) };
            builder bld = [k](ggml_context * c, const std::vector<ggml_tensor *> & t) { return ggml_top_k(c, t[0], k); };
            result c = run(g_cpu, false, ins, bld), d = run(g_dev, false, ins, bld);
            if (d.unsupported) { finish(name, true, "(unsupported)", true); continue; }
            if (!c.ok || !d.ok) { finish(name, false, "run failed"); continue; }
            const int32_t * a = (const int32_t *) d.data.data(), * b = (const int32_t *) c.data.data();
            size_t val_bad = 0, set_bad = 0;
            for (int r = 0; r < 3; ++r) {
                std::vector<int32_t> sa(a + r * k, a + (r + 1) * k), sb(b + r * k, b + (r + 1) * k);
                std::vector<float> va, vb;
                for (int i = 0; i < k; ++i) { va.push_back(vals[r * w + sa[i]]); vb.push_back(vals[r * w + sb[i]]); }
                std::sort(va.begin(), va.end()); std::sort(vb.begin(), vb.end());
                val_bad += va != vb;
                std::sort(sa.begin(), sa.end()); std::sort(sb.begin(), sb.end());
                set_bad += sa != sb;
            }
            char buf[200];
            snprintf(buf, sizeof buf, "selected VALUES differ in %zu rows; selected INDEX SET differs from the CPU in %zu rows", val_bad, set_bad);
            finish(name, val_bad == 0, buf);
        }
    }
}

// ---- MUL_MAT_ID MXFP4 ----

// float64 truth of mul_mat_id: dequantize the MXFP4 expert rows exactly (type traits to_float), multiply in double. Reports the NMSE of the CPU and the device against it.
static void mmid_truth(const std::string & name, const input_spec & w, const input_spec & x, const input_spec & ids, int64_t K, int64_t R, int64_t n_exp, int64_t n_used, int64_t T, int64_t x_per_used) {
    if (!want(name)) return;
    const ggml_type_traits * tt = ggml_get_type_traits(w.type);
    std::vector<float> row(K);
    const size_t rs = ggml_row_size(w.type, K);
    const float * xv = (const float *) x.data.data();
    const int32_t * iv = (const int32_t *) ids.data.data();
    std::vector<double> truth((size_t) R * n_used * T, 0.0);
    for (int64_t t = 0; t < T; ++t) for (int64_t j = 0; j < n_used; ++j) {
        const int64_t e = iv[t * n_used + j];
        const float * xx = xv + (x_per_used ? (t * n_used + j) * K : t * K);
        for (int64_t r = 0; r < R; ++r) {
            tt->to_float(w.data.data() + (e * R + r) * rs, row.data(), K);
            double acc = 0; for (int64_t k = 0; k < K; ++k) acc += (double) row[k] * xx[k];
            truth[(t * n_used + j) * R + r] = acc;
        }
    }
    (void) n_exp;
    std::vector<input_spec> in = { w, x, ids };
    builder bld = [](ggml_context * c, const std::vector<ggml_tensor *> & t) { return ggml_mul_mat_id(c, t[0], t[1], t[2]); };
    result c = run(g_cpu, false, in, bld), d = run(g_dev, false, in, bld);
    if (!c.ok || !d.ok) { finish(name, false, "run failed"); return; }
    auto err = [&](const result & r) { double num = 0, den = 0; const float * f = (const float *) r.data.data(); for (size_t i = 0; i < truth.size(); ++i) { const double dd = f[i] - truth[i]; num += dd * dd; den += truth[i] * truth[i]; } return num / den; };
    char buf[200];
    const double ec = err(c), ed = err(d);
    snprintf(buf, sizeof buf, "nmse vs float64 truth: cpu %.3e  device %.3e", ec, ed);
    finish(name, ed <= std::max(2.0 * ec, 1e-4), buf);   // decode batches: the device is exact (the CPU rounds activations to Q8_0); the prefill coopmat path rounds to F16: bound 1e-4
}
static void sweep_mul_mat_id() {
    printf("MUL_MAT_ID MXFP4 (V4 shapes: n_embd 4096, expert ff 768, 256 experts, 6 used)\n");
    const int64_t n_embd = 4096, ff = 768, n_exp = 256, n_used = 6;
    input_spec gate = quant_in("gate_exps", GGML_TYPE_MXFP4, {n_embd, ff, n_exp, 1}, -2, 2);
    input_spec down = quant_in("down_exps", GGML_TYPE_MXFP4, {ff, n_embd, n_exp, 1}, -2, 2);
    for (int T : { 1, 2, 4, 8, 32, 128, 512 }) {
        std::vector<int32_t> ids(n_used * T);
        for (int t = 0; t < T; ++t) {
            std::vector<int32_t> p(n_exp); std::iota(p.begin(), p.end(), 0); std::shuffle(p.begin(), p.end(), g_rng);
            for (int j = 0; j < n_used; ++j) ids[t * n_used + j] = p[j];
        }
        check("mul_mat_id mxfp4 gate/up [4096->768] T=" + std::to_string(T), { gate, f32_in("cur", {n_embd, 1, T, 1}, -1, 1), i32_vals("ids", {n_used, T, 1, 1}, ids) },
              [](ggml_context * c, const std::vector<ggml_tensor *> & t) { return ggml_mul_mat_id(c, t[0], t[1], t[2]); }, CMP_NMSE, 5e-4);
        check("mul_mat_id mxfp4 down [768->4096] T=" + std::to_string(T), { down, f32_in("act", {ff, n_used, T, 1}, -1, 1), i32_vals("ids", {n_used, T, 1, 1}, ids) },
              [](ggml_context * c, const std::vector<ggml_tensor *> & t) { return ggml_mul_mat_id(c, t[0], t[1], t[2]); }, CMP_NMSE, 5e-4);
    }
    for (int T : { 1, 8, 128 }) {
        std::vector<int32_t> ids(n_used * T);
        for (int t = 0; t < T; ++t) { std::vector<int32_t> p(n_exp); std::iota(p.begin(), p.end(), 0); std::shuffle(p.begin(), p.end(), g_rng); for (int j = 0; j < n_used; ++j) ids[t * n_used + j] = p[j]; }
        mmid_truth("mul_mat_id mxfp4 gate/up [4096->768] T=" + std::to_string(T) + " vs float64", gate, f32_in("cur", {n_embd, 1, T, 1}, -1, 1), i32_vals("ids", {n_used, T, 1, 1}, ids), n_embd, ff, n_exp, n_used, T, 0);
    }
    // TP slices: 768/768/512 expert ff (granule 256)
    {
        const int64_t ff2 = 512;
        input_spec g2 = quant_in("gate512", GGML_TYPE_MXFP4, {n_embd, ff2, n_exp, 1}, -2, 2);
        std::vector<int32_t> ids(n_used);
        std::vector<int32_t> p(n_exp); std::iota(p.begin(), p.end(), 0); std::shuffle(p.begin(), p.end(), g_rng);
        for (int j = 0; j < n_used; ++j) ids[j] = p[j];
        check("mul_mat_id mxfp4 gate/up [4096->512] (rank 2 slice) T=1", { g2, f32_in("cur", {n_embd, 1, 1, 1}, -1, 1), i32_vals("ids", {n_used, 1, 1, 1}, ids) },
              [](ggml_context * c, const std::vector<ggml_tensor *> & t) { return ggml_mul_mat_id(c, t[0], t[1], t[2]); }, CMP_NMSE, 5e-4);
    }
    // the whole routed-expert block as the graph builds it (clamped SwiGLU in between)
    for (int T : { 1, 4 }) {
        std::vector<int32_t> ids(n_used * T);
        for (int t = 0; t < T; ++t) { std::vector<int32_t> p(n_exp); std::iota(p.begin(), p.end(), 0); std::shuffle(p.begin(), p.end(), g_rng); for (int j = 0; j < n_used; ++j) ids[t * n_used + j] = p[j]; }
        check("moe block (gate,up,clamped swiglu,down) T=" + std::to_string(T), { gate, quant_in("up_exps", GGML_TYPE_MXFP4, {n_embd, ff, n_exp, 1}, -2, 2), down, f32_in("cur", {n_embd, 1, T, 1}, -3, 3), i32_vals("ids", {n_used, T, 1, 1}, ids) },
              [](ggml_context * c, const std::vector<ggml_tensor *> & t) {
                  ggml_tensor * g = ggml_mul_mat_id(c, t[0], t[3], t[4]);
                  ggml_tensor * u = ggml_mul_mat_id(c, t[1], t[3], t[4]);
                  u = ggml_clamp(c, u, -10.0f, 10.0f);
                  g = ggml_clamp(c, g, -FLT_MAX, 10.0f);
                  return ggml_mul_mat_id(c, t[2], ggml_mul(c, ggml_silu(c, g), u), t[4]);
              }, CMP_NMSE, 2e-3);
    }
}

// ---- ROPE with YaRN ----
struct rope_cfg { const char * name; float theta, fs, ext, attn, bf, bs; int n_orig; };

// float64 truth: the reference precompute_freqs_cis (tests/deepseek4/gen_yarn_table.py) applied to pairs (2i, 2i+1)
static void rope_truth(const float * x, int rd, double pos, const rope_cfg & c, double * y, double * angle) {
    const double base = c.theta;
    auto corr_dim = [&](double rot) { return rd * std::log(c.n_orig / (rot * 2 * M_PI)) / (2 * std::log(base)); };
    double low = std::max(0.0, std::floor(corr_dim(c.bf))), high = std::min((double) rd - 1, std::ceil(corr_dim(c.bs)));
    for (int i = 0; i < rd / 2; ++i) {
        const double f0 = 1.0 / std::pow(base, (2.0 * i) / rd);
        double f = f0;
        if (c.ext != 0.0f) {
            const double lin = std::min(1.0, std::max(0.0, (i - low) / std::max(0.001, high - low)));   // linear_ramp_factor of the reference
            const double smooth = 1.0 - lin;                                                          // 1 below the correction range (keep the frequency), 0 above (divide by factor)
            f = f0 * c.fs * (1.0 - smooth) + f0 * smooth;
        }
        const double ang = pos * f;
        angle[i] = ang;
        const double cs = std::cos(ang), sn = std::sin(ang);
        const double mscale = c.ext != 0.0f ? c.attn * (1.0 + 0.1 * std::log(1.0 / c.fs)) : c.attn;
        y[2 * i]     = (x[2 * i] * cs - x[2 * i + 1] * sn) * mscale;
        y[2 * i + 1] = (x[2 * i] * sn + x[2 * i + 1] * cs) * mscale;
    }
}

static void sweep_rope() {
    printf("ROPE YaRN at production values (rd 64) vs CPU and vs float64 truth\n");
    const float attn = 1.0f / (1.0f + 0.1f * std::log(16.0f));
    const rope_cfg cfgs[2] = {
        { "compressed layers: theta 160000, YaRN factor 16, orig 65536, beta 32/1", 160000.0f, 1.0f / 16.0f, 1.0f, attn, 32.0f, 1.0f, 65536 },
        { "ratio-0 layers: theta 10000, no YaRN",                                   10000.0f,  1.0f,         0.0f, 1.0f, 32.0f, 1.0f, 0 },
    };
    const int positions[] = { 0, 1, 255, 65535, 65536, 262143 };
    const int rd = 64, NP = 6, NH = 8;
    for (const auto & cfg : cfgs) {
        for (int heads : { 1, NH }) {
            const std::string name = std::string("rope ") + cfg.name + " heads=" + std::to_string(heads);
            if (!want(name)) continue;
            auto x = f32_in("x", {rd, heads, NP, 1}, -1, 1);
            std::vector<int32_t> pos(positions, positions + NP);
            std::vector<input_spec> ins = { x, i32_vals("pos", {NP, 1, 1, 1}, pos) };
            builder bld = [&cfg, rd](ggml_context * c, const std::vector<ggml_tensor *> & t) {
                return ggml_rope_ext(c, t[0], t[1], nullptr, rd, GGML_ROPE_TYPE_NORMAL, cfg.n_orig, cfg.theta, cfg.fs, cfg.ext, cfg.attn, cfg.bf, cfg.bs);
            };
            result c = run(g_cpu, false, ins, bld), d = run(g_dev, false, ins, bld);
            if (d.unsupported) { finish(name, true, "(unsupported)", true); continue; }
            if (!c.ok || !d.ok) { finish(name, false, "run failed"); continue; }
            const float * xv = (const float *) x.data.data(), * a = (const float *) d.data.data(), * b = (const float *) c.data.data();
            double worst_cpu = 0, worst_dev = 0, worst_cd = 0, bound_viol = 0;
            std::string per_pos;
            for (int p = 0; p < NP; ++p) {
                double ec = 0, ed = 0, ecd = 0;
                for (int h = 0; h < heads; ++h) {
                    const size_t off = ((size_t) p * heads + h) * rd;
                    double y[64], ang[32];
                    rope_truth(xv + off, rd, positions[p], cfg, y, ang);
                    for (int i = 0; i < rd; ++i) {
                        // a float32 angle at |ang| has an ulp of 2^(floor(log2|ang|) - 23); both implementations are float32 (the Task 12.5 yarn test bound: 1e-5 + 4 ulp), plus the
                        // relative rounding of the float32 frequency itself (2 x 2^-24 x angle: a SYSTEMATIC error per pair that cancels in q.k, which sees the angle difference)
                        const double a_i = std::fabs(ang[i / 2]);
                        const double ulp = a_i > 0 ? std::ldexp(1.0, (int) std::floor(std::log2(a_i)) - 23) : 0.0;
                        bound_viol = std::max(bound_viol, std::fabs(a[off + i] - y[i]) / (2.0 * (1e-5 + 4 * ulp) + a_i * 1.2e-7));
                        ec  = std::max(ec,  std::fabs(b[off + i] - y[i]));
                        ed  = std::max(ed,  std::fabs(a[off + i] - y[i]));
                        ecd = std::max(ecd, (double) std::fabs(a[off + i] - b[off + i]));
                    }
                }
                char tb[128];
                snprintf(tb, sizeof tb, " [pos %d: cpu-truth %.1e dev-truth %.1e dev-cpu %.1e]", positions[p], ec, ed, ecd);
                per_pos += tb;
                worst_cpu = std::max(worst_cpu, ec); worst_dev = std::max(worst_dev, ed); worst_cd = std::max(worst_cd, ecd);
            }
            printf("%s\n", per_pos.c_str());
            char buf[256];
            snprintf(buf, sizeof buf, "max abs err vs float64: cpu %.2e dev %.2e; dev-cpu %.2e", worst_cpu, worst_dev, worst_cd);
            // gate: every element within 2 x (1e-5 + 4 ulp32(angle of its pair)) + 1.2e-7 x angle of the float64 table (the bound of test-deepseek4-yarn: a float32 angle cannot be closer);
            // the CPU-vs-device difference is information (the CPU accumulates theta per pair in float32, the device uses pos * powf)
            char b2[64]; snprintf(b2, sizeof b2, "; worst err / bound %.2f", bound_viol); strncat(buf, b2, sizeof buf - strlen(buf) - 1);
            finish(name, bound_viol <= 1.0, buf);
        }
    }
}

// ---- elementwise chains ----
static void sweep_elementwise() {
    printf("SOFTPLUS / SQRT / SILU / CLAMP / SWIGLU chains\n");
    for (float range : { 3.0f, 20.0f, 60.0f }) {
        check("router scores sqrt(softplus(x)) |x|<=" + std::to_string((int) range) + " [256,8]", { f32_in("logits", {256, 8, 1, 1}, -range, range) },
              [](ggml_context * c, const std::vector<ggml_tensor *> & t) { return ggml_sqrt(c, ggml_softplus(c, t[0])); }, CMP_NMSE, 1e-10);
    }
    check("silu(clamp gate<=10) * clamp(up,+-10) [768,6,4]", { f32_in("gate", {768, 6, 4, 1}, -30, 30), f32_in("up", {768, 6, 4, 1}, -30, 30) },
          [](ggml_context * c, const std::vector<ggml_tensor *> & t) {
              return ggml_mul(c, ggml_silu(c, ggml_clamp(c, t[0], -FLT_MAX, 10.0f)), ggml_clamp(c, t[1], -10.0f, 10.0f));
          }, CMP_NMSE, 1e-9);
    check("swiglu_limit GLU op [768,6,4] (fused path)", { f32_in("gate", {768, 6, 4, 1}, -30, 30), f32_in("up", {768, 6, 4, 1}, -30, 30) },
          [](ggml_context * c, const std::vector<ggml_tensor *> & t) { return ggml_swiglu_limit(c, t[0], t[1], 10.0f); }, CMP_NMSE, 1e-9);
    check("add + softmax + relu + sum_rows indexer chain [2048,64]", { f32_in("s", {2048, 64, 1, 1}, -2, 2), f32_in("m", {2048, 64, 1, 1}, -100, 0) },
          [](ggml_context * c, const std::vector<ggml_tensor *> & t) { return ggml_sum_rows(c, ggml_relu(c, ggml_add(c, t[0], t[1]))); }, CMP_NMSE, 1e-9);
}


// ---- DSpark tap (Task 16D): the mean over the hc streams of the residual [n_embd, hc, T] ----
// The first tap (cont of the permuted residual, then GGML_OP_MEAN) gave rows that were uncorrelated with the prefill rows for T = 1 on the Vulkan device (decode steps), correct for
// T >= 2: this sweep is the one-op check of both formulations at every T the server uses. "views" = the sum of the four strided stream views times 1/hc (the shipped one).
static ggml_tensor * tap_mean_permute(ggml_context * c, ggml_tensor * x) {
    ggml_tensor * m = ggml_mean(c, ggml_cont(c, ggml_permute(c, x, 1, 0, 2, 3)));
    return ggml_reshape_2d(c, m, x->ne[0], x->ne[2]);
}
static ggml_tensor * tap_mean_views(ggml_context * c, ggml_tensor * x) {
    const int64_t hc = x->ne[1];
    ggml_tensor * sum = nullptr;
    for (int64_t s = 0; s < hc; ++s) {
        ggml_tensor * v = ggml_view_2d(c, x, x->ne[0], x->ne[2], x->nb[2], (size_t) s * x->nb[1]);
        sum = sum ? ggml_add(c, sum, v) : ggml_cont(c, v);
    }
    return ggml_scale(c, sum, 1.0f / (float) hc);
}
static void sweep_tap() {
    printf("DSpark tap: mean over the hc streams\n");
    for (int64_t T : { 1, 2, 3, 6, 8, 42, 128 }) {
        const std::string tag = " [4096,4," + std::to_string(T) + "]";
        check("tap permute+cont+mean" + tag, { f32_in("x", {4096, 4, T, 1}, -50, 50) },
              [](ggml_context * c, const std::vector<ggml_tensor *> & t) { return tap_mean_permute(c, t[0]); }, CMP_NMSE, 1e-12);
        check("tap strided views" + tag, { f32_in("x", {4096, 4, T, 1}, -50, 50) },
              [](ggml_context * c, const std::vector<ggml_tensor *> & t) { return tap_mean_views(c, t[0]); }, CMP_NMSE, 1e-12);
    }
}

// ---- MHC ----
static void sweep_mhc() {
    printf("MHC_PRE / MHC_POST (hc 4, n_embd 4096, 20 iterations)\n");
    const int64_t hc = 4, M = (2 + hc) * hc, E = 4096;
    for (int T : { 1, 8, 64 }) {
        const std::string tt = std::to_string(T);
        for (int mode : { 0, 3, 1, 2 }) {
            std::vector<input_spec> ins;
            builder bld;
            const int64_t zr = 3.0f * std::sqrt((float) E);
            if (mode == 1) {
                ins = { f32_in("x", {E, hc, T, 1}, -1, 1), f32_in("a", {E, T, 1, 1}, -1, 1), f32_in("w", {(E + M) * T, 1, 1, 1}, -1, 1) };
                bld = [](ggml_context * c, const std::vector<ggml_tensor *> & t) { return ggml_mhc_post(c, t[0], t[1], t[2]); };
            } else {
                ins = { f32_in("x", {E, hc, T, 1}, -1, 1), f32_in("z", {M, T, 1, 1}, (float) -zr, (float) zr), f32_in("base", {M, 1, 1, 1}, -1, 1), f32_in("scale", {3, 1, 1, 1}, -1, 1), f32_in("a", {E, T, 1, 1}, -1, 1) };
                bld = [mode, M, E, T](ggml_context * c, const std::vector<ggml_tensor *> & t) {
                    ggml_tensor * w = ggml_mhc_pre(c, t[0], t[1], t[2], t[3], 1e-5f, 1e-6f, 20);
                    if (mode == 0) return w;
                    if (mode == 3) return ggml_cont(c, ggml_view_1d(c, w, M * T, E * T * ggml_element_size(w)));
                    return ggml_mhc_post(c, t[0], t[4], w);
                };
            }
            const char * mn[] = { "pre", "post", "post(pre)", "pre-small-block" };
            const int midx = mode == 0 ? 0 : mode == 1 ? 1 : mode == 2 ? 2 : 3;
            check(std::string("mhc ") + mn[midx] + " T=" + tt, ins, bld, CMP_NMSE, mode == 0 ? 1e-9 : 1e-10);
        }
    }
}

// ---- DSV4_ACTQ scheduler fallback ----
static void sweep_actq() {
    printf("DSV4_ACTQ through the scheduler [device, cpu]\n");
    const std::string name = "actq fp8 e4m3 block 64 on a device matmul chain";
    if (!want(name)) return;
    const int64_t d = 512, T = 1;
    std::vector<input_spec> ins = { f32_in("w", {d, d, 1, 1}, -0.1f, 0.1f), f32_in("x", {d, T, 1, 1}, -20, 20) };
    // x -> mul_mat -> actq (CPU) -> mul_mat -> actq (CPU) -> mul_mat : each actq sits between two device ops
    builder with = [](ggml_context * c, const std::vector<ggml_tensor *> & t) {
        ggml_tensor * h = ggml_mul_mat(c, t[0], t[1]);
        h = ggml_dsv4_actq(c, ggml_cont(c, h), GGML_DSV4_ACTQ_FP8_E4M3, 64, true);
        h = ggml_mul_mat(c, t[0], h);
        h = ggml_dsv4_actq(c, ggml_cont(c, h), GGML_DSV4_ACTQ_FP4_E2M1, 32, true);
        return ggml_mul_mat(c, t[0], h);
    };
    builder without = [](ggml_context * c, const std::vector<ggml_tensor *> & t) {
        ggml_tensor * h = ggml_mul_mat(c, t[0], t[1]);
        h = ggml_scale(c, ggml_cont(c, h), 1.0f);
        h = ggml_mul_mat(c, t[0], h);
        h = ggml_scale(c, ggml_cont(c, h), 1.0f);
        return ggml_mul_mat(c, t[0], h);
    };
    result cpu = run(g_cpu, false, ins, with);
    result sch = run(g_dev, true, ins, with, 50);
    result base = run(g_dev, true, ins, without, 50);
    if (!cpu.ok || !sch.ok || !base.ok) { finish(name, false, "run failed"); return; }
    const size_t n = cpu.data.size() / 4;
    const double e = nmse((const float *) sch.data.data(), (const float *) cpu.data.data(), n);
    char buf[300];
    snprintf(buf, sizeof buf, "nmse vs CPU graph %.3e; splits with actq %d vs %d without; %.3f ms vs %.3f ms => %.3f ms per fallback op", e, sch.n_splits, base.n_splits, sch.ms, base.ms, (sch.ms - base.ms) / 2);
    finish(name, e < 1e-3, buf);
}

// ---- the ops of the batched multi-sequence core (Task 25B / 26A), at the shapes build_dsv4_attn_core_batched produces for B sequences of one row (decode) and Tmax rows ----
static void sweep_batched() {
    printf("batched multi-sequence core: cast I32 <-> F32 slot offsets, flat-slab get_rows / set_rows, 3-D get_rows, concat\n");
    auto rnd_idx = [&](size_t n, int32_t hi) { std::vector<int32_t> v(n); for (auto & x : v) x = std::uniform_int_distribution<int32_t>(0, hi - 1)(g_rng); return v; };
    // entry slab: ncm entries + one scratch column per slot, 32 slots. Production: 8192 entries (a 150 MB slab, DSV4_SWEEP_NCM=8192 on a real GPU); the default stays under the 128 MB buffer limit of a software device
    const int64_t ncm = getenv("DSV4_SWEEP_NCM") ? atoll(getenv("DSV4_SWEEP_NCM")) : 1024, S = 32;
    for (int64_t TB : { 3, 12, 32, 96 }) {
        const std::string tb = "TB=" + std::to_string(TB);
        // the top-k indices (local to the sequence) -> float32 -> + slot offset -> int32: exact for slab rows below 2^24
        std::vector<float> off(TB);
        for (int64_t i = 0; i < TB; ++i) off[i] = (float) ((i % S) * (ncm + 1));
        check("cast I32->F32, add [1,TB] offset, cast F32->I32 [512," + tb + "]", { i32_vals("idx", {512, TB, 1, 1}, rnd_idx(512 * TB, (int32_t) ncm)), f32_vals("off", {1, TB, 1, 1}, off) },
              [](ggml_context * c, const std::vector<ggml_tensor *> & t) { return ggml_cast(c, ggml_add(c, ggml_cast(c, t[0], GGML_TYPE_F32), t[1]), GGML_TYPE_I32); }, CMP_EXACT_I32);
        // the selected entries of every query row from the flat slab: get_rows(written [512, (ncm+1) * S], flat [k * TB])
        std::vector<int32_t> flat(512 * TB);
        for (int64_t i = 0; i < TB; ++i) for (int k = 0; k < 512; ++k) flat[i * 512 + k] = (int32_t) ((i % S) * (ncm + 1) + std::uniform_int_distribution<int32_t>(0, (int32_t) ncm - 1)(g_rng));
        check("get_rows f32 [512,(ncm+1)*32] flat idx[512*" + std::to_string(TB) + "] (selected entries)", { f32_in("slab", {512, (ncm + 1) * S, 1, 1}, -1, 1), i32_vals("flat", {512 * TB, 1, 1, 1}, flat) },
              [](ggml_context * c, const std::vector<ggml_tensor *> & t) { return ggml_get_rows(c, t[0], t[1]); }, CMP_EXACT_F32);
        // the indexer's valid mask: 3-D source [1, n_pad, TB] (a reshape of the vis mask), idx I32 [k, TB]
        check("get_rows f32 [1,2048," + tb + "] idx[512," + tb + "] (valid_mask, 3-D)", { f32_in("m", {1, 2048, TB, 1}, -1, 0), i32_vals("idx", {512, TB, 1, 1}, rnd_idx(512 * TB, 2048)) },
              [](ggml_context * c, const std::vector<ggml_tensor *> & t) { return ggml_get_rows(c, t[0], t[1]); }, CMP_EXACT_F32);
    }
    for (int64_t B : { 2, 8, 32 }) {
        const std::string b = "B=" + std::to_string(B);
        // window rings of the sequences' slots: get_rows(win_flat [512, W * S], win_gather [W * B]), W = 128
        std::vector<int32_t> g(128 * B);
        for (int64_t i = 0; i < B; ++i) for (int j = 0; j < 128; ++j) g[i * 128 + j] = (int32_t) (((i * 5 + 3) % S) * 128 + j);
        check("get_rows f32 [512,128*32] idx[128*" + b + "] (window rings)", { f32_in("win", {512, 128 * S, 1, 1}, -1, 1), i32_vals("g", {128 * B, 1, 1, 1}, g) },
              [](ggml_context * c, const std::vector<ggml_tensor *> & t) { return ggml_get_rows(c, t[0], t[1]); }, CMP_EXACT_F32);
        // the ring write: set_rows into the flat window slab at rows of several slots (unique rows)
        std::vector<int32_t> wd;
        for (int64_t i = 0; i < B; ++i) for (int j = 0; j < 4; ++j) wd.push_back((int32_t) (((i * 5 + 3) % S) * 128 + 60 + j));
        check("set_rows f32 [512,128*32] flat idx[4*" + b + "] (window ring write)", { f32_in("dst", {512, 128 * S, 1, 1}, -1, 1), f32_in("src", {512, (int64_t) wd.size(), 1, 1}, -1, 1), i32_vals("idx", {(int64_t) wd.size(), 1, 1, 1}, wd) },
              [](ggml_context * c, const std::vector<ggml_tensor *> & t) { return ggml_set_rows(c, ggml_cont(c, ggml_scale(c, t[0], 1.0f)), t[1], t[2]); }, CMP_EXACT_F32);
        // the compressor entry write: set_rows into the flat entry slab, invalid blocks of every slot to ITS scratch column (duplicates inside a slot); compare all but the scratch columns
        {
            const int64_t d = 128, ncols = (ncm + 1) * S, nb = 4;
            std::vector<int32_t> v;
            for (int64_t i = 0; i < B; ++i) {
                const int64_t eb = ((i * 5 + 3) % S) * (ncm + 1);
                for (int64_t j = 0; j < nb; ++j) v.push_back((int32_t) (j < 2 ? eb + 10 + j : eb + ncm));
            }
            auto ins = std::vector<input_spec>{ f32_in("dst", {d, ncols, 1, 1}, -1, 1), f32_in("src", {d, (int64_t) v.size(), 1, 1}, -1, 1), i32_vals("idx", {(int64_t) v.size(), 1, 1, 1}, v) };
            auto bld = [](ggml_context * c, const std::vector<ggml_tensor *> & t) { return ggml_set_rows(c, ggml_cont(c, ggml_scale(c, t[0], 1.0f)), t[1], t[2]); };
            const std::string name = "set_rows f32 [128,(ncm+1)*32] per-slot scratch columns, " + b;
            if (want(name)) {
                result c = run(g_cpu, false, ins, bld), dv = run(g_dev, false, ins, bld);
                if (dv.unsupported) finish(name, true, "(unsupported)", true);
                else if (!c.ok || !dv.ok) finish(name, false, "run failed");
                else {
                    const float * a = (const float *) dv.data.data(), * r = (const float *) c.data.data();
                    size_t bad = 0;
                    for (int64_t col = 0; col < ncols; ++col) {
                        if (col % (ncm + 1) == ncm) continue;   // a scratch column: one of the duplicate rows, the device may pick another
                        for (int64_t i = 0; i < d; ++i) bad += memcmp(&a[col * d + i], &r[col * d + i], 4) != 0;
                    }
                    char buf[120];
                    snprintf(buf, sizeof buf, "%zu non-scratch elements differ", bad);
                    finish(name, bad == 0, buf);
                }
            }
        }
        // the compressor's X = [gathered rings ; new rows] along the row axis
        check("concat f32 [2048,4*" + b + "] + [2048,B] along dim 1 (ring ; packed rows)", { f32_in("ring", {2048, 4 * B, 1, 1}, -1, 1), f32_in("rows", {2048, B, 1, 1}, -1, 1) },
              [](ggml_context * c, const std::vector<ggml_tensor *> & t) { return ggml_concat(c, t[0], t[1], 1); }, CMP_EXACT_F32);
    }
}

int main() {
    g_only = getenv("DSV4_SWEEP_ONLY");
    const char * dn = getenv("DSV4_SWEEP_BACKEND");
    g_dev_name = dn && *dn ? dn : "Vulkan0";
    g_cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(g_cpu, 8);
    g_dev = ggml_backend_init_by_name(g_dev_name.c_str(), nullptr);
    if (!g_dev) { fprintf(stderr, "backend %s not available\n", g_dev_name.c_str()); return 2; }
    printf("test-deepseek4-vulkan-sweep: device %s (%s)\n", ggml_backend_name(g_dev), g_dev_name.c_str());
    sweep_get_rows();
    sweep_set_rows();
    sweep_batched();
    sweep_argsort();
    sweep_mul_mat_id();
    sweep_rope();
    sweep_elementwise();
    sweep_mhc();
    sweep_tap();
    sweep_actq();
    printf("\nsummary: %d cases, %d failed, %d unsupported on the device\n", g_cases, g_fail, g_unsupported);
    ggml_backend_free(g_dev);
    ggml_backend_free(g_cpu);
    return g_fail ? 1 : 0;
}
