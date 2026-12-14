// GGML_OP_OPT_STEP_EX (Lion / Adafactor / 8-bit AdamW / SGD momentum / AdamW on F32, BF16, F16 parameters, stochastic rounding)
//
//  1. rounding units: the software bf16 / f16 conversions equal ggml's; stochastic rounding is unbiased, round-to-nearest loses small
//     updates, the RNG is a pure function of (seed, salt, step, stream, index)
//  2. every rule on every backend against an independent scalar reference written in this file
//  3. Adafactor on a 3-D (per-expert) tensor == the 2-D rule on each expert alone
//  4. BF16 / F16 parameters: the mean of the stochastically rounded update equals the F32 update; with an F32 master copy the master is the
//     exact F32 update and the parameter its round-to-nearest value
//  5. determinism: the same inputs give the same bits on every run, on every thread count (data parallel ranks stay identical)
//  6. CUDA (or any GPU backend that supports the op) against the CPU backend
//
// MUTATE=round|factor|... (compiled in with -DOPT_STEP_MUTATION_TEST) is documented in docs/training-optimizers.md; the checks below are what fail.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "../ggml/src/ggml-opt-step.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); g_fail++; } } while (0)

// ------------------------------------------------------------------------------------------------------------------------------
// 1. rounding

static void test_conversions() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    int bad_bf = 0, bad_h = 0, n = 0;
    auto check = [&](float f) {
        ++n;
        if (ggml_opt_f32_to_bf16_rn(f) != ggml_fp32_to_bf16(f).bits && !std::isnan(f)) ++bad_bf;
        if (ggml_opt_f32_to_f16_rn(f) != ggml_fp32_to_fp16(f) && !std::isnan(f)) ++bad_h;
        if (std::isfinite(f) && std::fabs(f) < 60000.0f) {
            const uint16_t h = ggml_fp32_to_fp16(f);
            if (ggml_opt_f16_to_f32(h) != ggml_fp16_to_fp32(h)) ++bad_h;
        }
    };
    for (int i = 0; i < 4000000; ++i) {
        uint32_t u = rng();
        float f; memcpy(&f, &u, 4);
        check(f);
        check(ud(rng) * std::ldexp(1.0f, (int) (rng() % 40) - 25));
    }
    for (float f : { 0.0f, -0.0f, 65504.0f, 65519.9f, 65520.0f, 6e-8f, 5.9604645e-8f, 2.9802322e-8f, 3e-8f, 6.1035156e-5f, 6.0e-5f, 1e30f, -1e30f, INFINITY, -INFINITY }) check(f);
    CHECK(bad_bf == 0, "bf16 round-to-nearest differs from ggml in %d / %d", bad_bf, n);
    CHECK(bad_h == 0, "f16 conversions differ from ggml in %d / %d", bad_h, n);
}

// unbiasedness: x = base + delta, rounded n times with different counters. mean(round) - x must vanish for SR, equal -delta for RN (bf16: delta < ulp/2)
static void test_sr_unbiased(bool bf16) {
    const int n = 1 << 20;
    const float base = 1.0f;
    const float ulp  = bf16 ? 1.0f/128 : 1.0f/1024;
    const float delta = ulp * 0.037f;
    const float x = base + delta;
    double sum_sr = 0, sum_rn = 0;
    for (int i = 0; i < n; ++i) {
        const uint32_t r = ggml_opt_sr_rand(1234, 99, 5, 0, (uint64_t) i);
        const uint16_t h = bf16 ? ggml_opt_f32_to_bf16_sr(x, r) : ggml_opt_f32_to_f16_sr(x, r);
        sum_sr += bf16 ? ggml_opt_bf16_to_f32(h) : ggml_opt_f16_to_f32(h);
        const uint16_t g = bf16 ? ggml_opt_f32_to_bf16_rn(x) : ggml_opt_f32_to_f16_rn(x);
        sum_rn += bf16 ? ggml_opt_bf16_to_f32(g) : ggml_opt_f16_to_f32(g);
    }
    const double err_sr = sum_sr/n - x, err_rn = sum_rn/n - x;
    const double sigma = ulp*0.5/std::sqrt((double) n);   // sd of the mean of a Bernoulli(p) times ulp
    CHECK(std::fabs(err_sr) < 5*sigma, "%s SR mean error %.3g (5 sigma = %.3g)", bf16 ? "bf16" : "f16", err_sr, 5*sigma);
    CHECK(std::fabs(err_rn + delta) < 1e-6, "%s RN should lose the whole update: err %.3g, delta %.3g", bf16 ? "bf16" : "f16", err_rn, delta);
    CHECK(std::fabs(err_sr) < std::fabs(err_rn)/100, "SR must be far less biased than RN");
}

static void test_sr_edges() {
    // the neighbours: negative, subnormal and the exact values never move
    std::mt19937 rng(3);
    for (int t = 0; t < 200000; ++t) {
        float f = std::ldexp((float) (rng() % 2000001 - 1000000) / 1e6f, (int) (rng() % 30) - 22);
        const uint32_t r = rng();
        for (int bf = 0; bf < 2; ++bf) {
            const uint16_t h = bf ? ggml_opt_f32_to_bf16_sr(f, r) : ggml_opt_f32_to_f16_sr(f, r);
            const uint16_t n = bf ? ggml_opt_f32_to_bf16_rn(f) : ggml_opt_f32_to_f16_rn(f);
            const float fh = bf ? ggml_opt_bf16_to_f32(h) : ggml_opt_f16_to_f32(h);
            const float fn = bf ? ggml_opt_bf16_to_f32(n) : ggml_opt_f16_to_f32(n);
            // SR returns one of the two representable neighbours: never farther than one ulp from RN's choice
            const float ulp = std::max(std::fabs(fn) * (bf ? 1.0f/128 : 1.0f/1024), bf ? 1e-38f : 6e-8f);
            if (!(std::fabs(fh - f) <= ulp * 1.0001f)) { CHECK(false, "SR(%g) = %g is not a neighbour (rn %g)", f, fh, fn); return; }
            if (fn == f) { CHECK(fh == f, "an exactly representable value (%g) must not move", f); return; }
        }
    }
}

static void test_rng_pure() {
    CHECK(ggml_opt_sr_rand(1, 2, 3, 0, 4) == ggml_opt_sr_rand(1, 2, 3, 0, 4), "RNG not a pure function");
    CHECK(ggml_opt_sr_rand(1, 2, 3, 0, 4) != ggml_opt_sr_rand(2, 2, 3, 0, 4), "seed unused");
    CHECK(ggml_opt_sr_rand(1, 2, 3, 0, 4) != ggml_opt_sr_rand(1, 9, 3, 0, 4), "salt unused");
    CHECK(ggml_opt_sr_rand(1, 2, 3, 0, 4) != ggml_opt_sr_rand(1, 2, 4, 0, 4), "step unused");
    CHECK(ggml_opt_sr_rand(1, 2, 3, 0, 4) != ggml_opt_sr_rand(1, 2, 3, 1, 4), "stream unused");
    CHECK(ggml_opt_sr_rand(1, 2, 3, 0, 4) != ggml_opt_sr_rand(1, 2, 3, 0, 5), "index unused");
    // uniformity of the low 16 bits (what bf16 SR consumes)
    std::vector<int> hist(16, 0);
    for (int i = 0; i < 1 << 20; ++i) hist[ggml_opt_sr_rand(7, 8, 9, 0, i) & 15]++;
    for (int h : hist) CHECK(std::abs(h - (1 << 16)) < 1200, "RNG low bits not uniform (%d)", h);
}

// ------------------------------------------------------------------------------------------------------------------------------
// op harness

struct op_case {
    int rule = GGML_OPT_STEP_RULE_ADAMW;
    ggml_type ptype = GGML_TYPE_F32;
    int64_t ne[4] = { 37, 5, 1, 1 };
    bool master = false;
    int round = GGML_OPT_STEP_ROUND_STOCHASTIC;
    uint32_t seed = 11, salt = 22;
    int64_t off = 0;
    int block = 32;
    float pars[GGML_OPT_STEP_N_PARS] = {};
    std::vector<float> x0;            // initial parameter (F32 values, rounded to ptype when stored)
    std::vector<float> g;             // gradient
    int steps = 1;
    float grad_scale_per_step = 1.0f;
    int n_threads = 1;
    std::vector<std::vector<float>> gseq;   // a different gradient per step (overrides g / grad_scale_per_step)
    std::vector<int> snap_steps;            // steps after which the parameter and the state are recorded (op_out::snaps)
};

struct op_out {
    std::vector<float> x;                       // parameter as F32
    std::vector<float> master;
    std::vector<std::vector<uint8_t>> st;       // raw state bytes
    std::vector<std::vector<float>> stf;        // F32 states (empty for i8)
    std::vector<op_out> snaps;                  // one per op_case::snap_steps
};

static void default_pars(op_case & c, int t) {
    float * p = c.pars;
    p[GGML_OPT_STEP_PAR_LR] = 0.01f; p[GGML_OPT_STEP_PAR_BETA1] = 0.9f; p[GGML_OPT_STEP_PAR_BETA2] = 0.99f; p[GGML_OPT_STEP_PAR_EPS] = 1e-8f; p[GGML_OPT_STEP_PAR_WD] = 0.01f;
    p[GGML_OPT_STEP_PAR_BETA1H] = 1.0f/(1.0f - powf(0.9f, (float) t)); p[GGML_OPT_STEP_PAR_BETA2H] = 1.0f/(1.0f - powf(0.99f, (float) t));
    p[GGML_OPT_STEP_PAR_STEP_F] = (float) t; const uint32_t u = t; memcpy(&p[GGML_OPT_STEP_PAR_STEP_U32], &u, 4);
    p[GGML_OPT_STEP_PAR_CLIP_D] = 1.0f; p[GGML_OPT_STEP_PAR_MOMENTUM] = 0.9f; p[GGML_OPT_STEP_PAR_ACTIVE] = 1.0f; p[GGML_OPT_STEP_PAR_RHO] = 0.2f;
}

static std::vector<float> to_f32(const void * raw, ggml_type t, int64_t n) {
    std::vector<float> v(n);
    if (t == GGML_TYPE_F32) memcpy(v.data(), raw, n*4);
    else if (t == GGML_TYPE_BF16) for (int64_t i = 0; i < n; ++i) v[i] = ggml_opt_bf16_to_f32(((const uint16_t *) raw)[i]);
    else for (int64_t i = 0; i < n; ++i) v[i] = ggml_opt_f16_to_f32(((const uint16_t *) raw)[i]);
    return v;
}

static bool op_supported(ggml_backend_t be, const op_case & c) {
    ggml_init_params ip = { 64*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor(ctx, c.ptype, 4, c.ne); ggml_set_param(a);
    ggml_tensor * g = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, c.ne);
    ggml_tensor * p = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, GGML_OPT_STEP_N_PARS);
    ggml_type types[4]; int64_t n[4];
    const int ns = ggml_opt_step_ex_state_layout(c.rule, c.ne, c.block, types, n);
    ggml_tensor * st[4] = {};
    for (int i = 0; i < ns; ++i) st[i] = ggml_new_tensor_1d(ctx, types[i], n[i]);
    ggml_tensor * m = c.master ? ggml_new_tensor(ctx, GGML_TYPE_F32, 4, c.ne) : nullptr;
    ggml_tensor * out = ggml_opt_step_ex(ctx, a, g, p, m, st[0], st[1], st[2], st[3], c.rule, c.round, c.seed, c.salt, c.off, c.block);
    const bool ok = ggml_backend_supports_op(be, out);
    ggml_free(ctx);
    return ok;
}

static op_out run_op(ggml_backend_t be, const op_case & c) {
    ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor(ctx, c.ptype, 4, c.ne); ggml_set_param(a);
    ggml_tensor * g = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, c.ne);
    ggml_tensor * p = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, GGML_OPT_STEP_N_PARS);
    ggml_type types[4]; int64_t n[4];
    const int ns = ggml_opt_step_ex_state_layout(c.rule, c.ne, c.block, types, n);
    ggml_tensor * st[4] = {};
    for (int i = 0; i < ns; ++i) st[i] = ggml_new_tensor_1d(ctx, types[i], n[i]);
    ggml_tensor * m = c.master ? ggml_new_tensor(ctx, GGML_TYPE_F32, 4, c.ne) : nullptr;
    ggml_tensor * out = ggml_opt_step_ex(ctx, a, g, p, m, st[0], st[1], st[2], st[3], c.rule, c.round, c.seed, c.salt, c.off, c.block);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    CHECK(buf != nullptr, "alloc");
    const int64_t ne = ggml_nelements(a);
    // initial parameter, rounded to its type
    std::vector<uint8_t> raw(ggml_nbytes(a));
    for (int64_t i = 0; i < ne; ++i) {
        if (c.ptype == GGML_TYPE_F32) ((float *) raw.data())[i] = c.x0[i];
        else if (c.ptype == GGML_TYPE_BF16) ((uint16_t *) raw.data())[i] = ggml_opt_f32_to_bf16_rn(c.x0[i]);
        else ((uint16_t *) raw.data())[i] = ggml_opt_f32_to_f16_rn(c.x0[i]);
    }
    ggml_backend_tensor_set(a, raw.data(), 0, raw.size());
    if (m) { std::vector<float> mv = to_f32(raw.data(), c.ptype, ne); ggml_backend_tensor_set(m, mv.data(), 0, ne*4); }
    for (int i = 0; i < ns; ++i) { std::vector<uint8_t> z(ggml_nbytes(st[i]), 0); ggml_backend_tensor_set(st[i], z.data(), 0, z.size()); }
    if (ggml_backend_is_cpu(be)) ggml_backend_cpu_set_n_threads(be, c.n_threads);
    std::vector<op_out> o_snaps;
    auto read_out = [&]() {
        op_out o;
        ggml_backend_tensor_get(a, raw.data(), 0, raw.size());
        o.x = to_f32(raw.data(), c.ptype, ne);
        if (m) { o.master.resize(ne); ggml_backend_tensor_get(m, o.master.data(), 0, ne*4); }
        for (int i = 0; i < ns; ++i) {
            std::vector<uint8_t> b(ggml_nbytes(st[i]));
            ggml_backend_tensor_get(st[i], b.data(), 0, b.size());
            o.st.push_back(b);
            o.stf.push_back(types[i] == GGML_TYPE_F32 ? to_f32(b.data(), GGML_TYPE_F32, n[i]) : std::vector<float>());
        }
        return o;
    };
    for (int t = 1; t <= c.steps; ++t) {
        op_case cc = c; default_pars(cc, t);
        // the caller's pars override the defaults where it set them (non zero)
        for (int k = 0; k < GGML_OPT_STEP_N_PARS; ++k) if (c.pars[k] != 0.0f && k != GGML_OPT_STEP_PAR_STEP_F && k != GGML_OPT_STEP_PAR_STEP_U32 && k != GGML_OPT_STEP_PAR_BETA1H && k != GGML_OPT_STEP_PAR_BETA2H) cc.pars[k] = c.pars[k];
        if (c.pars[GGML_OPT_STEP_PAR_BETA1] != 0.0f) cc.pars[GGML_OPT_STEP_PAR_BETA1H] = 1.0f/(1.0f - powf(cc.pars[GGML_OPT_STEP_PAR_BETA1], (float) t));
        if (c.pars[GGML_OPT_STEP_PAR_BETA2] != 0.0f) cc.pars[GGML_OPT_STEP_PAR_BETA2H] = 1.0f/(1.0f - powf(cc.pars[GGML_OPT_STEP_PAR_BETA2], (float) t));
        ggml_backend_tensor_set(p, cc.pars, 0, sizeof(cc.pars));
        std::vector<float> gv = c.gseq.empty() ? c.g : c.gseq[t - 1];
        if (c.gseq.empty()) for (auto & x : gv) x *= powf(c.grad_scale_per_step, (float) (t - 1));
        ggml_backend_tensor_set(g, gv.data(), 0, ne*4);
        CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute");
        if (std::find(c.snap_steps.begin(), c.snap_steps.end(), t) != c.snap_steps.end()) o_snaps.push_back(read_out());
    }
    op_out o = read_out();
    o.snaps = std::move(o_snaps);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return o;
}

// ------------------------------------------------------------------------------------------------------------------------------
// independent scalar reference (double precision, formulas of scripts/littlebit/qat_opt.py)

static void fill_case(op_case & c, uint32_t seed, float gscale = 1.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int64_t n = c.ne[0]*c.ne[1]*c.ne[2]*c.ne[3];
    c.x0.resize(n); c.g.resize(n);
    for (auto & v : c.x0) v = nd(rng)*0.5f;
    for (auto & v : c.g)  v = nd(rng)*gscale;
}

struct ref_state { std::vector<double> a, b, c; std::vector<double> mq, vq, ms, vs; };

static std::vector<double> reference(const op_case & c, ref_state & rs) {
    const int64_t n = c.ne[0]*c.ne[1]*c.ne[2]*c.ne[3];
    std::vector<double> x(c.x0.begin(), c.x0.end());
    const double lr = c.pars[GGML_OPT_STEP_PAR_LR] != 0 ? c.pars[GGML_OPT_STEP_PAR_LR] : 0.01;
    const double wd = c.pars[GGML_OPT_STEP_PAR_WD] != 0 ? c.pars[GGML_OPT_STEP_PAR_WD] : 0.01;
    const double b1 = c.pars[GGML_OPT_STEP_PAR_BETA1] != 0 ? c.pars[GGML_OPT_STEP_PAR_BETA1] : 0.9;
    const double b2 = c.pars[GGML_OPT_STEP_PAR_BETA2] != 0 ? c.pars[GGML_OPT_STEP_PAR_BETA2] : 0.99;
    const double eps = 1e-8, mom = 0.9;
    rs.a.assign(n, 0); rs.b.assign(n, 0);
    const int64_t C = c.ne[0], R = c.ne[1], L = c.ne[2]*c.ne[3];
    if (c.rule == GGML_OPT_STEP_RULE_ADAFACTOR) { rs.a.assign(L*R, 0); rs.b.assign(L*C, 0); }
    for (int t = 1; t <= c.steps; ++t) {
        std::vector<double> g(n);
        for (int64_t i = 0; i < n; ++i) g[i] = c.g[i]*std::pow((double) c.grad_scale_per_step, t - 1);
        for (auto & v : x) v *= 1.0 - lr*wd;   // decoupled decay first (the reference applies it before the rule)
        switch (c.rule) {
            case GGML_OPT_STEP_RULE_ADAMW:
                for (int64_t i = 0; i < n; ++i) {
                    rs.a[i] = b1*rs.a[i] + (1 - b1)*g[i]; rs.b[i] = b2*rs.b[i] + (1 - b2)*g[i]*g[i];
                    x[i] -= lr*(rs.a[i]/(1 - std::pow(b1, t))) / (std::sqrt(rs.b[i]/(1 - std::pow(b2, t))) + eps);
                } break;
            case GGML_OPT_STEP_RULE_SGDM:
                for (int64_t i = 0; i < n; ++i) { rs.a[i] = mom*rs.a[i] + g[i]; x[i] -= lr*rs.a[i]; } break;
            case GGML_OPT_STEP_RULE_LION:
                for (int64_t i = 0; i < n; ++i) {
                    const double cc = rs.a[i]*b1 + g[i]*(1 - b1);
                    x[i] -= lr*(cc > 0 ? 1.0 : (cc < 0 ? -1.0 : 0.0));
                    rs.a[i] = rs.a[i]*b2 + g[i]*(1 - b2);
                } break;
            case GGML_OPT_STEP_RULE_ADAFACTOR: {
                const double beta = 1.0 - std::pow((double) t, -0.8);
                for (int64_t l = 0; l < L; ++l) {
                    std::vector<double> rowm(R, 0), colm(C, 0);
                    for (int64_t r = 0; r < R; ++r) for (int64_t cc = 0; cc < C; ++cc) { const double g2 = g[(l*R + r)*C + cc]*g[(l*R + r)*C + cc] + 1e-30; rowm[r] += g2/C; colm[cc] += g2/R; }
                    double rsum = 0;
                    for (int64_t r = 0; r < R; ++r) { rs.a[l*R + r] = rs.a[l*R + r]*beta + rowm[r]*(1 - beta); rsum += rs.a[l*R + r]; }
                    for (int64_t cc = 0; cc < C; ++cc) rs.b[l*C + cc] = rs.b[l*C + cc]*beta + colm[cc]*(1 - beta);
                    const double rmean = std::max(rsum/R, 1e-30);
                    std::vector<double> u(R*C); double sq = 0;
                    for (int64_t r = 0; r < R; ++r) for (int64_t cc = 0; cc < C; ++cc) {
                        const double v = rs.a[l*R + r]*(rs.b[l*C + cc]/rmean);
                        u[r*C + cc] = g[(l*R + r)*C + cc]/std::sqrt(std::max(v, 1e-30)); sq += u[r*C + cc]*u[r*C + cc];
                    }
                    const double rms = std::sqrt(sq/(R*C));
                    for (int64_t i = 0; i < R*C; ++i) x[l*R*C + i] -= lr*u[i]/std::max(rms, 1.0);
                }
            } break;
            default: break;
        }
    }
    return x;
}

static double max_rel(const std::vector<float> & a, const std::vector<double> & b, double floor_ = 1e-3) {
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i])/std::max(floor_, std::fabs(b[i])));
    return m;
}

static const char * rule_name(int r) { static const char * n[] = { "adamw", "sgdm", "lion", "adafactor", "adamw8bit", "meqmuon", "normuon", "resqadam", "adamw4bit", "lion8bit", "lion4bit", "adopt", "apollo", "dion", "dion3", "mars_m", "schedule_free" }; return n[r]; }

static void test_vs_reference(ggml_backend_t be, const char * be_name) {
    for (int rule : { GGML_OPT_STEP_RULE_ADAMW, GGML_OPT_STEP_RULE_SGDM, GGML_OPT_STEP_RULE_LION, GGML_OPT_STEP_RULE_ADAFACTOR }) {
        for (int shape = 0; shape < 4; ++shape) {
            op_case c; c.rule = rule; c.steps = 5;
            const int64_t shapes[4][4] = { { 37, 1, 1, 1 }, { 37, 5, 1, 1 }, { 19, 4, 3, 1 }, { 8, 3, 2, 2 } };
            memcpy(c.ne, shapes[shape], sizeof(c.ne));
            fill_case(c, 100 + rule*10 + shape);
            if (!op_supported(be, c)) continue;
            op_out o = run_op(be, c);
            ref_state rs;
            const std::vector<double> ref = reference(c, rs);
            const double err = max_rel(o.x, ref);
            // SGDM / Adamw / Adafactor are smooth: F32 vs double. Lion's sign flips for |c| ~ 0 are not: allow a few elements.
            if (rule == GGML_OPT_STEP_RULE_LION) {
                int bad = 0; for (size_t i = 0; i < ref.size(); ++i) if (std::fabs(o.x[i] - ref[i]) > 1e-5) ++bad;
                CHECK(bad <= (int) ref.size()/100, "[%s] lion shape %d: %d / %zu elements differ", be_name, shape, bad, ref.size());
            } else {
                CHECK(err < 2e-4, "[%s] %s shape %d: max relative error %.3g", be_name, rule_name(rule), shape, err);
            }
            if (rule == GGML_OPT_STEP_RULE_ADAFACTOR) {
                CHECK(max_rel(o.stf[0], rs.a, 1e-12) < 2e-4, "[%s] adafactor row state shape %d", be_name, shape);
                CHECK(max_rel(o.stf[1], rs.b, 1e-12) < 2e-4, "[%s] adafactor col state shape %d", be_name, shape);
            } else if (rule == GGML_OPT_STEP_RULE_ADAMW || rule == GGML_OPT_STEP_RULE_SGDM) {
                CHECK(max_rel(o.stf[0], rs.a, 1e-6) < 2e-4, "[%s] %s first state shape %d", be_name, rule_name(rule), shape);
            }
        }
    }
}

// 8-bit AdamW: against the reference of qat_opt.py written with the SAME stochastic rounding stream
static void test_adamw8bit(ggml_backend_t be, const char * be_name) {
    for (int shape = 0; shape < 3; ++shape) {
        op_case c; c.rule = GGML_OPT_STEP_RULE_ADAMW8BIT; c.steps = 6; c.block = 32;
        const int64_t shapes[3][4] = { { 100, 1, 1, 1 }, { 64, 4, 1, 1 }, { 33, 3, 2, 1 } };
        memcpy(c.ne, shapes[shape], sizeof(c.ne));
        fill_case(c, 900 + shape);
        c.off = 1000;
        if (!op_supported(be, c)) continue;
        op_out o = run_op(be, c);
        // reference
        const int64_t n = c.ne[0]*c.ne[1]*c.ne[2]*c.ne[3], B = c.block, nb = (n + B - 1)/B;
        std::vector<double> x(c.x0.begin(), c.x0.end());
        std::vector<int> mq(nb*B, 0), vq(nb*B, 0); std::vector<float> ms(nb, 0), vs(nb, 0);
        const double lr = 0.01, wd = 0.01, b1 = 0.9, b2 = 0.99, eps = 1e-8;
        for (int t = 1; t <= c.steps; ++t) {
            for (auto & v : x) v *= 1.0 - lr*wd;
            std::vector<double> m(n), v(n);
            for (int64_t i = 0; i < n; ++i) {
                const double mo = ggml_opt_q8_decode(mq[i], ms[i/B], 127.0f), vo = ggml_opt_q8_decode(vq[i], vs[i/B], 255.0f);
                m[i] = mo + (c.g[i] - mo)*(1 - b1); v[i] = vo*b2 + (double) c.g[i]*c.g[i]*(1 - b2);
            }
            for (int64_t b = 0; b < nb; ++b) {
                double am = 0, av = 0;
                for (int64_t i = b*B; i < std::min(n, (b + 1)*B); ++i) { am = std::max(am, std::fabs(m[i])); av = std::max(av, v[i]); }
                for (int64_t i = b*B; i < std::min(n, (b + 1)*B); ++i) {
                    mq[i] = ggml_opt_q8_encode((float) m[i], (float) am, 127.0f, true,  ggml_opt_sr_rand(c.seed, c.salt, t, 1, c.off + i));
                    vq[i] = ggml_opt_q8_encode((float) v[i], (float) av, 255.0f, false, ggml_opt_sr_rand(c.seed, c.salt, t, 2, c.off + i));
                    const double floor_ = (0.5/255.0)*(0.5/255.0)*av;
                    x[i] -= lr*(m[i]/(1 - std::pow(b1, t))) / (std::sqrt(std::max(v[i], floor_)/(1 - std::pow(b2, t))) + eps);
                }
                ms[b] = (float) am; vs[b] = (float) av;
            }
        }
        // the quantised codes can differ by one level where F32 and double straddle a rounding threshold: check the codes and the params leniently
        int bad_codes = 0;
        for (int64_t i = 0; i < n; ++i) {
            if (std::abs((int) ((const int8_t *) o.st[0].data())[i] - mq[i]) > 1) ++bad_codes;
            if (std::abs((int) ((const uint8_t *) o.st[2].data())[i] - vq[i]) > 1) ++bad_codes;
        }
        CHECK(bad_codes == 0, "[%s] adamw8bit shape %d: %d codes more than one level from the reference", be_name, shape, bad_codes);
        CHECK(max_rel(o.stf[1], std::vector<double>(ms.begin(), ms.end()), 1e-9) < 1e-3, "[%s] adamw8bit m absmax shape %d", be_name, shape);
        CHECK(max_rel(o.stf[3], std::vector<double>(vs.begin(), vs.end()), 1e-9) < 1e-3, "[%s] adamw8bit v absmax shape %d", be_name, shape);
        CHECK(max_rel(o.x, x, 1e-2) < 2e-2, "[%s] adamw8bit params shape %d: max rel %.3g", be_name, shape, max_rel(o.x, x, 1e-2));
        // and it trains like AdamW: the update direction agrees with the 32-bit rule
        op_case ca = c; ca.rule = GGML_OPT_STEP_RULE_ADAMW;
        op_out oa = run_op(be, ca);
        double dot = 0, na = 0, nq = 0;
        for (int64_t i = 0; i < n; ++i) { const double da = oa.x[i] - c.x0[i], dq = o.x[i] - c.x0[i]; dot += da*dq; na += da*da; nq += dq*dq; }
        CHECK(dot/std::sqrt(na*nq) > 0.98, "[%s] adamw8bit update direction cosine %.4f vs adamw", be_name, dot/std::sqrt(na*nq));
    }
}

// 3. Adafactor [C, R, E] == E independent [C, R] matrices
static void test_adafactor_experts(ggml_backend_t be, const char * be_name) {
    op_case c; c.rule = GGML_OPT_STEP_RULE_ADAFACTOR; c.steps = 7; c.ne[0] = 23; c.ne[1] = 6; c.ne[2] = 5; c.ne[3] = 1;
    fill_case(c, 4242);
    // experts of very different gradient scale, and one that no token reached (gradient 0): the per-matrix clipping must keep them apart
    const int64_t mat = c.ne[0]*c.ne[1];
    const float scales[5] = { 1.0f, 100.0f, 0.01f, 0.0f, 3.0f };
    for (int e = 0; e < 5; ++e) for (int64_t i = 0; i < mat; ++i) c.g[e*mat + i] *= scales[e];
    if (!op_supported(be, c)) return;
    op_out whole = run_op(be, c);
    for (int e = 0; e < 5; ++e) {
        op_case s = c; s.ne[2] = 1;
        s.x0.assign(c.x0.begin() + e*mat, c.x0.begin() + (e + 1)*mat);
        s.g.assign(c.g.begin() + e*mat, c.g.begin() + (e + 1)*mat);
        op_out one = run_op(be, s);
        double d = 0;
        for (int64_t i = 0; i < mat; ++i) d = std::max(d, (double) std::fabs(one.x[i] - whole.x[e*mat + i]));
        CHECK(d < 1e-6, "[%s] adafactor expert %d differs from the 2-D rule on it alone: %.3g", be_name, e, d);
        for (int64_t i = 0; i < c.ne[1]; ++i) CHECK(std::fabs(one.stf[0][i] - whole.stf[0][e*c.ne[1] + i]) <= 1e-6f*std::fabs(one.stf[0][i]) + 1e-30f, "[%s] row state expert %d", be_name, e);
        for (int64_t i = 0; i < c.ne[0]; ++i) CHECK(std::fabs(one.stf[1][i] - whole.stf[1][e*c.ne[0] + i]) <= 1e-6f*std::fabs(one.stf[1][i]) + 1e-30f, "[%s] col state expert %d", be_name, e);
    }
    for (float v : whole.x) CHECK(std::isfinite(v), "[%s] adafactor produced a non finite value (idle expert)", be_name);
    // the clip is per matrix: with a 100x gradient the expert moves as far as one with the gradient 1x (lr bound), not 100x
    double mv1 = 0, mv100 = 0;
    for (int64_t i = 0; i < mat; ++i) { mv1 = std::max(mv1, (double) std::fabs(whole.x[i] - c.x0[i])); mv100 = std::max(mv100, (double) std::fabs(whole.x[mat + i] - c.x0[mat + i])); }
    CHECK(mv100 < 20*mv1, "[%s] per-expert clipping: moves %.3g vs %.3g", be_name, mv1, mv100);
}

// 4. BF16 / F16 parameters
static void test_low_precision(ggml_backend_t be, const char * be_name) {
    for (ggml_type t : { GGML_TYPE_BF16, GGML_TYPE_F16 }) {
        for (int rule : { GGML_OPT_STEP_RULE_SGDM, GGML_OPT_STEP_RULE_ADAMW, GGML_OPT_STEP_RULE_LION, GGML_OPT_STEP_RULE_ADAFACTOR, GGML_OPT_STEP_RULE_ADAMW8BIT }) {
            op_case c; c.rule = rule; c.ptype = t; c.steps = 1;
            c.ne[0] = 4096; c.ne[1] = 16; c.ne[2] = 1; c.ne[3] = 1; c.block = 256;
            const int64_t n = c.ne[0]*c.ne[1];
            c.x0.assign(n, 1.0f);                 // exactly representable; one ulp of bf16 at 1.0 is 7.8e-3, of f16 9.8e-4
            c.g.assign(n, 1.0f);
            for (int64_t i = 0; i < n; ++i) c.g[i] = 1.0f + 0.1f*std::sin((float) i);
            c.pars[GGML_OPT_STEP_PAR_LR] = 1e-4f; c.pars[GGML_OPT_STEP_PAR_WD] = 0; c.pars[GGML_OPT_STEP_PAR_MOMENTUM] = 0.0f;
            if (!op_supported(be, c)) continue;
            // the exact F32 update, from the same op on an F32 parameter
            op_case f = c; f.ptype = GGML_TYPE_F32;
            op_out of = run_op(be, f);
            c.round = GGML_OPT_STEP_ROUND_STOCHASTIC; op_out osr = run_op(be, c);
            c.round = GGML_OPT_STEP_ROUND_NEAREST;    op_out orn = run_op(be, c);
            double upd = 0, esr = 0, ern = 0;
            for (int64_t i = 0; i < n; ++i) { upd += of.x[i] - 1.0; esr += osr.x[i] - of.x[i]; ern += orn.x[i] - of.x[i]; }
            upd /= n; esr /= n; ern /= n;
            const double ulp = t == GGML_TYPE_BF16 ? 1.0/128 : 1.0/1024;
            const double sigma = ulp*0.5/std::sqrt((double) n);
            CHECK(std::fabs(upd) > 5e-5, "[%s] test setup: update %.3g", be_name, upd);
            CHECK(std::fabs(esr) < 6*sigma, "[%s] %s %s: mean(SR) - mean(F32 update) = %.3g (6 sigma = %.3g)", be_name, ggml_type_name(t), rule_name(rule), esr, 6*sigma);
            CHECK(std::fabs(ern + upd) < 0.05*std::fabs(upd) || rule == GGML_OPT_STEP_RULE_ADAFACTOR || rule == GGML_OPT_STEP_RULE_ADAMW8BIT,
                  "[%s] %s %s: round-to-nearest should have lost the update (err %.3g, update %.3g)", be_name, ggml_type_name(t), rule_name(rule), ern, upd);
            // the elements of one run are rounded to two neighbours only
            for (int64_t i = 0; i < n; ++i) { if (std::fabs(osr.x[i] - of.x[i]) > ulp*1.001) { CHECK(false, "[%s] SR result is not a neighbour", be_name); break; } }
            // master mode
            c.master = true; c.round = GGML_OPT_STEP_ROUND_STOCHASTIC;
            op_out om = run_op(be, c);
            double dm = 0; int64_t off = 0;
            for (int64_t i = 0; i < n; ++i) {
                dm = std::max(dm, (double) std::fabs(om.master[i] - of.x[i]));
                const uint16_t h = t == GGML_TYPE_BF16 ? ggml_opt_f32_to_bf16_rn(om.master[i]) : ggml_opt_f32_to_f16_rn(om.master[i]);
                const float back = t == GGML_TYPE_BF16 ? ggml_opt_bf16_to_f32(h) : ggml_opt_f16_to_f32(h);
                if (back != om.x[i]) ++off;
            }
            CHECK(dm < 1e-5 || rule == GGML_OPT_STEP_RULE_ADAMW8BIT, "[%s] %s %s master is not the F32 update (%.3g)", be_name, ggml_type_name(t), rule_name(rule), dm);
            CHECK(off == 0, "[%s] %s %s: parameter is not the round-to-nearest value of the master (%lld elements)", be_name, ggml_type_name(t), rule_name(rule), (long long) off);
        }
    }
}

// 5. determinism
static void test_determinism(ggml_backend_t be, const char * be_name) {
    for (int rule : { GGML_OPT_STEP_RULE_ADAMW, GGML_OPT_STEP_RULE_LION, GGML_OPT_STEP_RULE_ADAFACTOR, GGML_OPT_STEP_RULE_ADAMW8BIT }) {
        op_case c; c.rule = rule; c.ptype = GGML_TYPE_BF16; c.steps = 4; c.ne[0] = 513; c.ne[1] = 9; c.ne[2] = 3; c.block = 64;
        fill_case(c, 31 + rule);
        c.pars[GGML_OPT_STEP_PAR_LR] = 3e-3f;
        if (!op_supported(be, c)) continue;
        op_out a = run_op(be, c), b = run_op(be, c);
        CHECK(a.x == b.x, "[%s] %s: two identical runs differ (a rank would diverge)", be_name, rule_name(rule));
        op_case c4 = c; c4.n_threads = 4;
        op_out d = run_op(be, c4);
        CHECK(a.x == d.x, "[%s] %s: 1 thread vs 4 threads differ", be_name, rule_name(rule));
        for (size_t i = 0; i < a.st.size(); ++i) CHECK(a.st[i] == d.st[i], "[%s] %s: state %zu differs between thread counts", be_name, rule_name(rule), i);
        op_case cs = c; cs.seed = c.seed + 1;
        op_out e = run_op(be, cs);
        CHECK(a.x != e.x, "[%s] %s: the seed does not change the rounding", be_name, rule_name(rule));
        // sharding: the second half of the tensor with elem_offset reproduces the second half of the whole
        if (rule == GGML_OPT_STEP_RULE_ADAMW || rule == GGML_OPT_STEP_RULE_LION) {
            op_case h = c; const int64_t n = c.ne[0]*c.ne[1]*c.ne[2], half = n/2;
            h.ne[0] = n - half; h.ne[1] = 1; h.ne[2] = 1; h.off = half;
            h.x0.assign(c.x0.begin() + half, c.x0.end()); h.g.assign(c.g.begin() + half, c.g.end());
            op_out oh = run_op(be, h);
            bool same = true; for (int64_t i = 0; i < n - half; ++i) same = same && oh.x[i] == a.x[half + i];
            CHECK(same, "[%s] %s: a shard with elem_offset does not reproduce the whole tensor's rounding", be_name, rule_name(rule));
        }
    }
}

// 6. a GPU backend against the CPU backend
static void test_backend_vs_cpu(ggml_backend_t be, ggml_backend_t cpu, const char * be_name) {
    for (ggml_type t : { GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_F16 }) {
        for (int rule = 0; rule < 17; ++rule) {
            for (int master = 0; master < 2; ++master) {
                if (master && t == GGML_TYPE_F32) continue;
                op_case c; c.rule = rule; c.ptype = t; c.master = master; c.steps = 5; c.ne[0] = 70; c.ne[1] = 7; c.ne[2] = 3; c.ne[3] = 1;
                c.block = (rule == GGML_OPT_STEP_RULE_RESQADAM || rule == GGML_OPT_STEP_RULE_DION || rule == GGML_OPT_STEP_RULE_DION3) ? 4 : (rule == GGML_OPT_STEP_RULE_APOLLO ? 1 : 64);
                c.off = 12345;
                fill_case(c, 555 + rule);
                c.pars[GGML_OPT_STEP_PAR_LR] = 2e-3f;
                if (rule == GGML_OPT_STEP_RULE_RESQADAM || rule == GGML_OPT_STEP_RULE_APOLLO) c.pars[GGML_OPT_STEP_PAR_INTERVAL] = 3.0f;
                if (rule == GGML_OPT_STEP_RULE_DION || rule == GGML_OPT_STEP_RULE_DION3) c.pars[GGML_OPT_STEP_PAR_RHO] = 0.2f;
                if (rule == GGML_OPT_STEP_RULE_MARS_M) c.pars[GGML_OPT_STEP_PAR_MARS_GAMMA] = 0.025f;
                if (rule == GGML_OPT_STEP_RULE_SCHEDULE_FREE) c.pars[GGML_OPT_STEP_PAR_SF_BETA] = 0.9f;
                if (!op_supported(be, c)) { printf("  [%s] %s %s: not supported, skipped\n", be_name, ggml_type_name(t), rule_name(rule)); continue; }
                op_out g = run_op(be, c), r = run_op(cpu, c);
                // F32 arithmetic may differ in the last bit (FMA); a rounded or sign-flipped element may then land on the neighbour: at most 0.5 %
                int bad = 0; double worst = 0;
                for (size_t i = 0; i < g.x.size(); ++i) {
                    const double d = std::fabs(g.x[i] - r.x[i]);
                    const double tol = t == GGML_TYPE_F32 ? 2e-4*std::fabs(r.x[i]) + 1e-6 : (t == GGML_TYPE_BF16 ? 1.0/128 : 1.0/1024)*2;
                    if (d > tol) ++bad;
                    worst = std::max(worst, d);
                }
                const double frac = (double) bad/g.x.size();
                CHECK(frac < (rule == GGML_OPT_STEP_RULE_LION || rule == GGML_OPT_STEP_RULE_LION8BIT || rule == GGML_OPT_STEP_RULE_LION4BIT || rule == GGML_OPT_STEP_RULE_ADAMW8BIT || rule == GGML_OPT_STEP_RULE_ADAMW4BIT || rule == GGML_OPT_STEP_RULE_RESQADAM || rule == GGML_OPT_STEP_RULE_DION || rule == GGML_OPT_STEP_RULE_DION3 ? 0.01 : 0.002), "[%s] %s %s%s: %.3f%% of the parameters differ from the CPU (worst %.3g)", be_name, ggml_type_name(t), rule_name(rule), master ? " +master" : "", 100*frac, worst);
                for (size_t k = 0; k < g.stf.size() && rule != GGML_OPT_STEP_RULE_ADAMW8BIT && rule != GGML_OPT_STEP_RULE_ADAMW4BIT && rule != GGML_OPT_STEP_RULE_LION8BIT && rule != GGML_OPT_STEP_RULE_LION4BIT; ++k) {
                    if (g.stf[k].empty()) continue;
                    double d = 0; for (size_t i = 0; i < g.stf[k].size(); ++i) d = std::max(d, std::fabs((double) g.stf[k][i] - r.stf[k][i])/std::max(1e-6, (double) std::fabs(r.stf[k][i])));
                    if (!(rule == GGML_OPT_STEP_RULE_ADAFACTOR && k == 2) && rule != GGML_OPT_STEP_RULE_RESQADAM && rule != GGML_OPT_STEP_RULE_DION && rule != GGML_OPT_STEP_RULE_DION3) CHECK(d < 2e-3, "[%s] %s state %zu differs from the CPU by %.3g", be_name, rule_name(rule), k, d);
                }
            }
        }
    }
    // Verify CWD and Polar Express parity between GPU backend and CPU
    for (int rule : { GGML_OPT_STEP_RULE_ADAMW, GGML_OPT_STEP_RULE_MEQMUON, GGML_OPT_STEP_RULE_NORMUON, GGML_OPT_STEP_RULE_DION3, GGML_OPT_STEP_RULE_MARS_M, GGML_OPT_STEP_RULE_SCHEDULE_FREE }) {
        op_case c; c.rule = rule; c.ptype = GGML_TYPE_F32; c.steps = 4; c.ne[0] = 32; c.ne[1] = 8; c.ne[2] = 2; c.ne[3] = 1; c.block = 4;
        fill_case(c, 777 + rule);
        c.pars[GGML_OPT_STEP_PAR_LR] = 5e-3f;
        c.pars[GGML_OPT_STEP_PAR_WD] = 0.1f;
        c.pars[GGML_OPT_STEP_PAR_CWD] = 1.0f;
        if (rule == GGML_OPT_STEP_RULE_MEQMUON || rule == GGML_OPT_STEP_RULE_NORMUON) c.pars[GGML_OPT_STEP_PAR_POLAR_EXPRESS] = 1.0f;
        if (rule == GGML_OPT_STEP_RULE_MARS_M) c.pars[GGML_OPT_STEP_PAR_MARS_GAMMA] = 0.025f;
        if (rule == GGML_OPT_STEP_RULE_SCHEDULE_FREE) c.pars[GGML_OPT_STEP_PAR_SF_BETA] = 0.9f;
        if (!op_supported(be, c)) continue;
        op_out g = run_op(be, c), r = run_op(cpu, c);
        double worst = 0.0;
        for (size_t i = 0; i < g.x.size(); ++i) worst = std::max(worst, (double) std::fabs(g.x[i] - r.x[i]));
        CHECK(worst < 1e-4, "[%s] %s CWD/PE differs from CPU by %.3g", be_name, rule_name(rule), worst);
    }
}


// 7. matrix rules (MeqMuon, NorMuon) ------------------------------------------------------------------------------------------------
// 7a. an independent double-precision implementation, written from the paper equations (not from the kernel and not from the Python code)
struct dmat { int64_t r, c; std::vector<double> v; double & at(int64_t i, int64_t j) { return v[i*c + j]; } double at(int64_t i, int64_t j) const { return v[i*c + j]; } };
static dmat dtranspose(const dmat & a) { dmat t{ a.c, a.r, std::vector<double>(a.v.size()) }; for (int64_t i = 0; i < a.r; ++i) for (int64_t j = 0; j < a.c; ++j) t.at(j, i) = a.at(i, j); return t; }
static dmat dmul(const dmat & a, const dmat & b) { dmat o{ a.r, b.c, std::vector<double>(a.r*b.c, 0.0) }; for (int64_t i = 0; i < a.r; ++i) for (int64_t k = 0; k < a.c; ++k) for (int64_t j = 0; j < b.c; ++j) o.at(i, j) += a.at(i, k)*b.at(k, j); return o; }
static dmat dns5(dmat x) {
    const bool tr = x.r > x.c;
    dmat y = tr ? dtranspose(x) : x;
    double ss = 0; for (double v : y.v) ss += v*v;
    for (double & v : y.v) v /= std::sqrt(ss) + 1e-7;
    for (int it = 0; it < 5; ++it) {
        dmat A = dmul(y, dtranspose(y)), A2 = dmul(A, A);
        dmat B = A; for (size_t i = 0; i < B.v.size(); ++i) B.v[i] = -4.7750*A.v[i] + 2.0315*A2.v[i];
        dmat By = dmul(B, y);
        for (size_t i = 0; i < y.v.size(); ++i) y.v[i] = 3.4445*y.v[i] + By.v[i];
    }
    return tr ? dtranspose(y) : y;
}
static double dcv(const std::vector<double> & x) {
    int64_t cnt = 0; double sum = 0;
    for (double v : x) if (v > 0) { ++cnt; sum += v; }
    const double mean = sum/std::max<int64_t>(cnt, 1);
    double var = 0; for (double v : x) if (v > 0) var += (v - mean)*(v - mean);
    return std::sqrt(var/std::max<int64_t>(cnt, 1))/std::max(mean, 1e-30);
}
// state returned in rs.a (momentum) and rs.b (v)
static std::vector<double> matrix_reference(const op_case & c, ref_state & rs, double lr, double wd, double b1, double b2, double eps, double rho) {
    const int64_t Cn = c.ne[0], R = c.ne[1], L = c.ne[2]*c.ne[3], n = Cn*R*L;
    std::vector<double> x(c.x0.begin(), c.x0.end());
    rs.a.assign(n, 0); rs.b.assign(L*R, 0);
    for (int t = 1; t <= c.steps; ++t) {
        const std::vector<float> & gt = c.gseq.empty() ? c.g : c.gseq[t - 1];
        for (int64_t l = 0; l < L; ++l) {
            dmat M{ R, Cn, std::vector<double>(R*Cn) };
            for (int64_t i = 0; i < R*Cn; ++i) {
                const double g = gt[l*R*Cn + i];
                double & m = rs.a[l*R*Cn + i];
                m = c.rule == GGML_OPT_STEP_RULE_MEQMUON ? b1*m + g : b1*m + (1 - b1)*g;
                M.v[i] = m;
            }
            dmat O = dns5(M);
            for (int64_t i = 0; i < R*Cn; ++i) x[l*R*Cn + i] *= 1.0 - lr*wd;
            if (c.rule == GGML_OPT_STEP_RULE_MEQMUON) {
                std::vector<double> rr(R, 0), cc(Cn, 0);
                for (int64_t i = 0; i < R; ++i) for (int64_t j = 0; j < Cn; ++j) { rr[i] += O.at(i, j)*O.at(i, j)/Cn; cc[j] += O.at(i, j)*O.at(i, j)/R; }
                for (double & v : rr) v = std::sqrt(v);
                for (double & v : cc) v = std::sqrt(v);
                const bool rows = dcv(rr) >= dcv(cc);
                for (int64_t i = 0; i < R; ++i) for (int64_t j = 0; j < Cn; ++j) {
                    const double d = rows ? (rr[i] > 0 ? rr[i] : 1.0) : (cc[j] > 0 ? cc[j] : 1.0);
                    x[l*R*Cn + i*Cn + j] -= lr*rho*O.at(i, j)/d;
                }
            } else {
                double fro = 0; dmat Oh = O;
                for (int64_t i = 0; i < R; ++i) {
                    double ms = 0; for (int64_t j = 0; j < Cn; ++j) ms += O.at(i, j)*O.at(i, j)/Cn;
                    double & v = rs.b[l*R + i]; v = b2*v + (1 - b2)*ms;
                    for (int64_t j = 0; j < Cn; ++j) { Oh.at(i, j) = O.at(i, j)/(std::sqrt(v) + eps); fro += Oh.at(i, j)*Oh.at(i, j); }
                }
                const double eta = rho*lr*std::sqrt((double) R*Cn)/std::max(std::sqrt(fro), 1e-30);
                for (int64_t i = 0; i < R*Cn; ++i) x[l*R*Cn + i] -= Oh.v[i]*eta;
            }
        }
    }
    return x;
}

static void matrix_pars(op_case & c, float lr, float wd, float b1, float b2) {
    c.pars[GGML_OPT_STEP_PAR_LR] = lr; c.pars[GGML_OPT_STEP_PAR_WD] = wd; c.pars[GGML_OPT_STEP_PAR_BETA1] = b1; c.pars[GGML_OPT_STEP_PAR_BETA2] = b2;
    c.pars[GGML_OPT_STEP_PAR_EPS] = 1e-8f; c.pars[GGML_OPT_STEP_PAR_RHO] = 0.2f;
}

// relative to the size of the trajectory: ||a - b|| / ||b - x0|| (a latent that did not move would make an absolute tolerance vacuous)
static double traj_err(const std::vector<float> & a, const std::vector<double> & b, const std::vector<float> & x0) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) { num += (a[i] - b[i])*(a[i] - b[i]); den += (b[i] - x0[i])*(b[i] - x0[i]); }
    return std::sqrt(num/std::max(den, 1e-300));
}

static void test_matrix_vs_double(ggml_backend_t be, const char * be_name) {
    for (int rule : { GGML_OPT_STEP_RULE_MEQMUON, GGML_OPT_STEP_RULE_NORMUON }) {
        const int64_t shapes[6][4] = { { 6, 48, 1, 1 }, { 40, 6, 1, 1 }, { 16, 16, 1, 1 }, { 5, 20, 3, 1 }, { 32, 128, 1, 1 }, { 1, 9, 1, 1 } };
        for (int sh = 0; sh < 6; ++sh) {
            op_case c; c.rule = rule; c.steps = 4;
            memcpy(c.ne, shapes[sh], sizeof(c.ne));
            fill_case(c, 7000 + rule*10 + sh, 0.05f);
            matrix_pars(c, 5e-3f, 0.01f, 0.95f, rule == GGML_OPT_STEP_RULE_NORMUON ? 0.95f : 0.0f);
            if (!op_supported(be, c)) { printf("  [%s] %s: not supported, skipped\n", be_name, rule_name(rule)); continue; }
            const int64_t n = c.ne[0]*c.ne[1]*c.ne[2]*c.ne[3];
            c.gseq.clear();
            std::mt19937 rng(99 + sh);
            std::normal_distribution<float> nd(0.0f, 0.05f);
            for (int t = 0; t < c.steps; ++t) { std::vector<float> g(n); for (auto & v : g) v = nd(rng); c.gseq.push_back(g); }
            op_out o = run_op(be, c);
            ref_state rs;
            const std::vector<double> ref = matrix_reference(c, rs, 5e-3, 0.01, 0.95, c.pars[GGML_OPT_STEP_PAR_BETA2], 1e-8, 0.2);
            const double e = traj_err(o.x, ref, c.x0);
            CHECK(e < 5e-4, "[%s] %s shape %d (%lldx%lldx%lld): latent trajectory error %.3g vs the double reference", be_name, rule_name(rule), sh, (long long) c.ne[1], (long long) c.ne[0], (long long) (c.ne[2]*c.ne[3]), e);
            CHECK(max_rel(o.stf[0], rs.a, 1e-2) < 1e-5, "[%s] %s momentum shape %d", be_name, rule_name(rule), sh);
            if (rule == GGML_OPT_STEP_RULE_NORMUON) CHECK(max_rel(o.stf[1], rs.b, 1e-12) < 5e-4, "[%s] normuon v shape %d: %.3g", be_name, sh, max_rel(o.stf[1], rs.b, 1e-12));
        }
    }
}

// 7b. the pinned Python trace (tests/data/littlebit-optstep.bin, written by scripts/littlebit/make_optstep_fixture.py running qat_opt.LBOpt)
struct fixture_case {
    std::string name; int rule; int64_t ne[4]; int steps; float hp[6];
    std::vector<float> x0; std::vector<std::vector<float>> grads;
    std::vector<float> x[2], m[2], v[2];
};
static bool load_fixture(const std::string & path, std::vector<fixture_case> & out) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[8]; uint32_t nc = 0;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "LBOS0001", 8) != 0 || fread(&nc, 4, 1, f) != 1) { fclose(f); return false; }
    bool ok = true;
    for (uint32_t k = 0; k < nc && ok; ++k) {
        fixture_case c; char nm[32]; int32_t hdr[6];
        ok = fread(nm, 1, 32, f) == 32 && fread(hdr, 4, 6, f) == 6 && fread(c.hp, 4, 6, f) == 6;
        if (!ok) break;
        c.name = nm; c.rule = hdr[0]; for (int i = 0; i < 4; ++i) c.ne[i] = hdr[1 + i]; c.steps = hdr[5];
        const int64_t n = c.ne[0]*c.ne[1]*c.ne[2]*c.ne[3];
        c.x0.resize(n); ok = fread(c.x0.data(), 4, n, f) == (size_t) n;
        c.grads.assign(c.steps, std::vector<float>(n));
        for (int t = 0; t < c.steps && ok; ++t) ok = fread(c.grads[t].data(), 4, n, f) == (size_t) n;
        for (int s = 0; s < 2 && ok; ++s) {
            c.x[s].resize(n); c.m[s].resize(n);
            ok = fread(c.x[s].data(), 4, n, f) == (size_t) n && fread(c.m[s].data(), 4, n, f) == (size_t) n;
            if (ok && c.rule == GGML_OPT_STEP_RULE_NORMUON) { c.v[s].resize(c.ne[1]*c.ne[2]*c.ne[3]); ok = fread(c.v[s].data(), 4, c.v[s].size(), f) == c.v[s].size(); }
        }
        if (ok) out.push_back(std::move(c));
    }
    fclose(f);
    return ok && out.size() == nc;
}
static double rel_l2(const std::vector<float> & a, const std::vector<float> & b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) { num += (double) (a[i] - b[i])*(a[i] - b[i]); den += (double) b[i]*b[i]; }
    return std::sqrt(num/std::max(den, 1e-300));
}
// the gate: latent and state after 1 and 100 steps. Returns the worst numbers for the report.
static void test_matrix_vs_python(ggml_backend_t be, const char * be_name, double * worst_latent, double * worst_state) {
    const char * dir = getenv("LB_OPTSTEP_FIXTURE");
    std::string path = dir ? dir : LLAMA_TEST_DATA_DIR "/littlebit-optstep.bin";
    std::vector<fixture_case> fx;
    if (!load_fixture(path, fx)) {
        if (dir) {
            CHECK(false, "cannot read the Python trace %s (run scripts/littlebit/make_optstep_fixture.py)", path.c_str());
        } else {
            printf("  [%s] skipped Python trace parity: %s not present (run scripts/littlebit/make_optstep_fixture.py to generate)\n", be_name, path.c_str());
        }
        return;
    }
    for (const fixture_case & f : fx) {
        op_case c; c.rule = f.rule; c.steps = f.steps; memcpy(c.ne, f.ne, sizeof(c.ne));
        c.x0 = f.x0; c.gseq = f.grads; c.snap_steps = { 1, f.steps };
        matrix_pars(c, f.hp[0], f.hp[1], f.hp[2], f.hp[3]);
        c.pars[GGML_OPT_STEP_PAR_EPS] = f.hp[4]; c.pars[GGML_OPT_STEP_PAR_RHO] = f.hp[5];
        if (!op_supported(be, c)) { printf("  [%s] %s: not supported, skipped\n", be_name, f.name.c_str()); continue; }
        op_out o = run_op(be, c);
        for (int s = 0; s < 2; ++s) {
            const op_out & snap = o.snaps[s];
            const double ex = rel_l2(snap.x, f.x[s]), em = rel_l2(snap.stf[0], f.m[s]);
            const double ev = f.rule == GGML_OPT_STEP_RULE_NORMUON ? rel_l2(snap.stf[1], f.v[s]) : 0.0;
            *worst_latent = std::max(*worst_latent, ex); *worst_state = std::max(*worst_state, std::max(em, ev));
            const std::string vtxt = f.rule == GGML_OPT_STEP_RULE_NORMUON ? ", v " + std::to_string(ev) : std::string();
            printf("  [%s] %-24s step %3d: latent rel L2 %.3g, momentum %.3g%s\n", be_name, f.name.c_str(), s ? f.steps : 1, ex, em, vtxt.c_str());
            CHECK(ex < 2e-4, "[%s] %s latent after %d steps differs from Python: rel L2 %.3g", be_name, f.name.c_str(), s ? f.steps : 1, ex);
            CHECK(em < 2e-4 && ev < 2e-4, "[%s] %s state after %d steps differs from Python: momentum %.3g v %.3g", be_name, f.name.c_str(), s ? f.steps : 1, em, ev);
        }
        // POWER: the comparison must be able to fail. A perturbed hyper-parameter (rho +5 %, mu -0.05, a skipped weight decay) must be rejected by 10x
        // the tolerance, else the 2e-4 above would pass anything of the right shape.
        if (f.name.find("tall48x6") != std::string::npos || f.name.find("expert") != std::string::npos) {
            struct { const char * what; int par; float val; } mut[] = { { "rho*1.05", GGML_OPT_STEP_PAR_RHO, f.hp[5]*1.05f }, { "wd off", GGML_OPT_STEP_PAR_WD, 0.0f }, { "lr*1.02", GGML_OPT_STEP_PAR_LR, f.hp[0]*1.02f } };
            for (auto & mu : mut) {
                op_case cm = c; cm.pars[mu.par] = mu.val == 0.0f ? 1e-30f : mu.val; cm.snap_steps = { f.steps };
                op_out om = run_op(be, cm);
                const double e = rel_l2(om.snaps[0].x, f.x[1]);
                CHECK(e > 2e-3, "[%s] %s: the mutant '%s' is NOT rejected (rel L2 %.3g): the gate has no power", be_name, f.name.c_str(), mu.what, e);
            }
        }
    }
}

// 7c. structure: per expert, zero matrix, non-finite gradient, thread counts
static void test_matrix_structure(ggml_backend_t be, const char * be_name) {
    for (int rule : { GGML_OPT_STEP_RULE_MEQMUON, GGML_OPT_STEP_RULE_NORMUON }) {
        op_case c; c.rule = rule; c.steps = 6; c.ne[0] = 12; c.ne[1] = 30; c.ne[2] = 4; c.ne[3] = 1;
        fill_case(c, 8100 + rule, 0.05f);
        matrix_pars(c, 4e-3f, 1e-30f, 0.95f, 0.95f);   // wd 0 would mean "default" in this harness: 1e-30 is exactly no decay
        if (!op_supported(be, c)) continue;
        const int64_t mat = c.ne[0]*c.ne[1];
        for (int64_t i = 0; i < mat; ++i) c.g[mat + i] = 0.0f;           // expert 1: a matrix no token reached
        c.g[2*mat + 5] = NAN; c.g[2*mat + 9] = INFINITY;                 // expert 2: non-finite entries
        op_out whole = run_op(be, c);
        for (float v : whole.x) CHECK(std::isfinite(v), "[%s] %s produced a non finite latent", be_name, rule_name(rule));
        for (int64_t i = 0; i < mat; ++i) CHECK(whole.x[mat + i] == c.x0[mat + i], "[%s] %s: the zero-gradient expert moved (%g -> %g)", be_name, rule_name(rule), c.x0[mat + i], whole.x[mat + i]);
        for (int e = 0; e < 4; ++e) {
            op_case s = c; s.ne[2] = 1;
            s.x0.assign(c.x0.begin() + e*mat, c.x0.begin() + (e + 1)*mat);
            s.g.assign(c.g.begin() + e*mat, c.g.begin() + (e + 1)*mat);
            op_out one = run_op(be, s);
            bool same = true; for (int64_t i = 0; i < mat; ++i) same = same && one.x[i] == whole.x[e*mat + i];
            CHECK(same, "[%s] %s: expert %d of the stack differs from the 2-D rule on it alone (bit-exact expected)", be_name, rule_name(rule), e);
        }
        if (ggml_backend_is_cpu(be)) {
            // thread count must not change a bit (data parallel ranks stay identical)
            op_case c7 = c; c7.n_threads = 7; c7.ptype = GGML_TYPE_BF16;
            op_case c1 = c; c1.n_threads = 1; c1.ptype = GGML_TYPE_BF16;
            op_out a = run_op(be, c1), b = run_op(be, c7);
            CHECK(a.x == b.x, "[%s] %s: 1 thread vs 7 threads differ", be_name, rule_name(rule));
            for (size_t i = 0; i < a.st.size(); ++i) CHECK(a.st[i] == b.st[i], "[%s] %s: state %zu differs between thread counts", be_name, rule_name(rule), i);
        }
    }
    // low precision parameters: stochastic rounding keeps the F32 update in expectation, master keeps it exactly
    for (ggml_type t : { GGML_TYPE_BF16, GGML_TYPE_F16 }) {
        for (int rule : { GGML_OPT_STEP_RULE_MEQMUON, GGML_OPT_STEP_RULE_NORMUON }) {
            op_case c; c.rule = rule; c.ptype = t; c.steps = 1; c.ne[0] = 32; c.ne[1] = 64; c.ne[2] = 1; c.ne[3] = 1;
            fill_case(c, 8200 + rule, 0.05f);
            for (auto & v : c.x0) v = 1.0f;
            matrix_pars(c, 1e-4f, 1e-30f, 0.95f, 0.95f);
            if (!op_supported(be, c)) continue;
            op_case f = c; f.ptype = GGML_TYPE_F32;
            op_out of = run_op(be, f);
            c.master = true;
            op_out om = run_op(be, c);
            double dm = 0; for (size_t i = 0; i < of.x.size(); ++i) dm = std::max(dm, (double) std::fabs(om.master[i] - of.x[i]));
            CHECK(dm < 1e-5, "[%s] %s %s: the master is not the F32 update (%.3g)", be_name, ggml_type_name(t), rule_name(rule), dm);
        }
    }
}

// 8. ResQAdam (arXiv 2611.08924): independent double-precision reference (exact SVD via Jacobi on M^T M or M M^T),
//    multi-step refresh + LDAdam transport, 3-D expert structure, thread determinism, low precision + power mutants.
static void d_top_r_svd(const dmat & M, int64_t r, dmat & U, dmat & V) {
    const int64_t R = M.r, C = M.c;
    const bool wide = R <= C;
    const int64_t m = wide ? R : C;
    // Exact Gram matrix G = M M^T (if R <= C) or M^T M (if R > C)
    dmat G = wide ? dmul(M, dtranspose(M)) : dmul(dtranspose(M), M);
    std::vector<double> S = G.v, E(m*m);
    ggml_opt_resqadam_jacobi_sym((int) m, S.data(), E.data());
    U = { R, r, std::vector<double>(R*r, 0.0) };
    V = { C, r, std::vector<double>(C*r, 0.0) };
    if (wide) {
        for (int64_t i = 0; i < R; ++i) for (int64_t k = 0; k < r; ++k) U.at(i, k) = E[i*m + k];
        dmat MtU = dmul(dtranspose(M), U);
        for (int64_t k = 0; k < r; ++k) {
            double nrm = 0; for (int64_t i = 0; i < C; ++i) nrm += MtU.at(i, k)*MtU.at(i, k);
            nrm = std::sqrt(nrm);
            if (nrm > 1e-12) {
                for (int64_t i = 0; i < C; ++i) V.at(i, k) = MtU.at(i, k)/nrm;
            } else {
                for (int64_t c0 = 0; c0 < C; ++c0) {
                    for (int64_t i = 0; i < C; ++i) V.at(i, k) = (i == c0) ? 1.0 : 0.0;
                    for (int64_t p = 0; p < k; ++p) {
                        double d = 0; for (int64_t i = 0; i < C; ++i) d += V.at(i, p)*V.at(i, k);
                        for (int64_t i = 0; i < C; ++i) V.at(i, k) -= d*V.at(i, p);
                    }
                    double n2 = 0; for (int64_t i = 0; i < C; ++i) n2 += V.at(i, k)*V.at(i, k);
                    if (n2 > 0.01) { for (int64_t i = 0; i < C; ++i) V.at(i, k) /= std::sqrt(n2); break; }
                }
            }
        }
    } else {
        for (int64_t i = 0; i < C; ++i) for (int64_t k = 0; k < r; ++k) V.at(i, k) = E[i*m + k];
        dmat MV = dmul(M, V);
        for (int64_t k = 0; k < r; ++k) {
            double nrm = 0; for (int64_t i = 0; i < R; ++i) nrm += MV.at(i, k)*MV.at(i, k);
            nrm = std::sqrt(nrm);
            if (nrm > 1e-12) {
                for (int64_t i = 0; i < R; ++i) U.at(i, k) = MV.at(i, k)/nrm;
            } else {
                for (int64_t r0 = 0; r0 < R; ++r0) {
                    for (int64_t i = 0; i < R; ++i) U.at(i, k) = (i == r0) ? 1.0 : 0.0;
                    for (int64_t p = 0; p < k; ++p) {
                        double d = 0; for (int64_t i = 0; i < R; ++i) d += U.at(i, p)*U.at(i, k);
                        for (int64_t i = 0; i < R; ++i) U.at(i, k) -= d*U.at(i, p);
                    }
                    double n2 = 0; for (int64_t i = 0; i < R; ++i) n2 += U.at(i, k)*U.at(i, k);
                    if (n2 > 0.01) { for (int64_t i = 0; i < R; ++i) U.at(i, k) /= std::sqrt(n2); break; }
                }
            }
        }
    }
    for (int64_t k = 0; k < r; ++k) {
        int64_t best = 0; double ba = std::fabs(V.at(0, k));
        for (int64_t i = 1; i < C; ++i) if (std::fabs(V.at(i, k)) > ba) { ba = std::fabs(V.at(i, k)); best = i; }
        if (V.at(best, k) < 0.0) {
            for (int64_t i = 0; i < C; ++i) V.at(i, k) = -V.at(i, k);
            for (int64_t i = 0; i < R; ++i) U.at(i, k) = -U.at(i, k);
        }
    }
}

static std::vector<double> resqadam_reference(
        const op_case & c, double lr, double wd, double b1, double b2, double eps, int tau, bool with_transport = true) {
    const int64_t C = c.ne[0], R = c.ne[1], L = c.ne[2]*c.ne[3];
    const int64_t r = ggml_opt_resqadam_eff_rank(R, C, c.block);
    std::vector<double> x(c.x0.begin(), c.x0.end());
    std::vector<uint16_t> m_bf16((size_t) (L*R*C), 0);
    std::vector<dmat> U(L), V(L), m_sub(L, dmat{ r, r, std::vector<double>(r*r, 0.0) }), v_sub(L, dmat{ r, r, std::vector<double>(r*r, 0.0) });
    for (int t = 1; t <= c.steps; ++t) {
        const std::vector<float> & gt = c.gseq.empty() ? c.g : c.gseq[t - 1];
        const bool refresh = ((t - 1) % tau) == 0;
        for (int64_t l = 0; l < L; ++l) {
            dmat M{ R, C, std::vector<double>(R*C) }, G{ R, C, std::vector<double>(R*C) };
            for (int64_t i = 0; i < R*C; ++i) {
                const double g = std::isfinite(gt[l*R*C + i]) ? gt[l*R*C + i] : 0.0;
                const double mp = ggml_opt_bf16_to_f32(m_bf16[l*R*C + i]);
                const uint16_t mh = ggml_opt_f32_to_bf16_rn((float) (b1*mp + (1.0 - b1)*g));
                m_bf16[l*R*C + i] = mh;
                M.v[i] = ggml_opt_bf16_to_f32(mh);
                G.v[i] = g;
            }
            if (refresh) {
                dmat Un, Vn;
                d_top_r_svd(M, r, Un, Vn);
                if (t > 1 && with_transport) {
                    dmat P = dmul(dtranspose(Un), U[l]);
                    dmat Q = dmul(dtranspose(V[l]), Vn);
                    const double bc1 = 1.0 - std::pow(b1, t - 1), bc2 = 1.0 - std::pow(b2, t - 1);
                    dmat mh{ r, r, std::vector<double>(r*r) }, var{ r, r, std::vector<double>(r*r) };
                    for (int64_t i = 0; i < r*r; ++i) {
                        mh.v[i] = m_sub[l].v[i]/bc1;
                        var.v[i] = v_sub[l].v[i]/bc2 - mh.v[i]*mh.v[i];
                    }
                    dmat mh_new = dmul(dmul(P, mh), Q);
                    dmat P2 = P, Q2 = Q;
                    for (double & z : P2.v) z *= z;
                    for (double & z : Q2.v) z *= z;
                    dmat vt = dmul(dmul(P2, var), Q2);
                    for (int64_t i = 0; i < r*r; ++i) {
                        const double vh_new = std::max(vt.v[i] + mh_new.v[i]*mh_new.v[i], 0.0);
                        m_sub[l].v[i] = bc1*mh_new.v[i];
                        v_sub[l].v[i] = bc2*vh_new;
                    }
                }
                U[l] = Un; V[l] = Vn;
            }
            dmat Gp = dmul(dmul(dtranspose(U[l]), G), V[l]);
            dmat Ah{ r, r, std::vector<double>(r*r) };
            const double bc1 = 1.0 - std::pow(b1, t), bc2 = 1.0 - std::pow(b2, t);
            for (int64_t i = 0; i < r*r; ++i) {
                m_sub[l].v[i] = b1*m_sub[l].v[i] + (1.0 - b1)*Gp.v[i];
                v_sub[l].v[i] = b2*v_sub[l].v[i] + (1.0 - b2)*Gp.v[i]*Gp.v[i];
                Ah.v[i] = (m_sub[l].v[i]/bc1)/(std::sqrt(std::max(v_sub[l].v[i]/bc2, 0.0)) + eps);
            }
            const double alpha_r = std::sqrt((double) R*C)/(double) r;
            dmat Dp = dmul(dmul(U[l], Ah), dtranspose(V[l]));
            for (double & z : Dp.v) z *= alpha_r;
            dmat CM = dmul(dmul(dtranspose(U[l]), M), V[l]);
            dmat Mp = dmul(dmul(U[l], CM), dtranspose(V[l]));
            double sm = 0, smp = 0, smr = 0, sd = 0, sdp = 0;
            std::vector<double> sgn(R*C);
            for (int64_t i = 0; i < R*C; ++i) {
                const double mr = M.v[i] - Mp.v[i];
                sgn[i] = mr > 0 ? 1.0 : (mr < 0 ? -1.0 : 0.0);
                sm += M.v[i]*M.v[i]; smp += Mp.v[i]*Mp.v[i]; smr += mr*mr; sd += sgn[i]*sgn[i]; sdp += Dp.v[i]*Dp.v[i];
            }
            const double nm = std::sqrt(sm), nmp = std::sqrt(smp), nmr = std::sqrt(smr), nd = std::sqrt(sd), ndp = std::sqrt(sdp);
            const double rpar = nmp/(nm + eps), rperp = nmr/(nm + eps);
            const double sc_perp = rperp*ndp/(nd + eps);
            for (int64_t i = 0; i < R*C; ++i) {
                x[l*R*C + i] = x[l*R*C + i]*(1.0 - lr*wd) - lr*(rpar*Dp.v[i] + sc_perp*sgn[i]);
            }
        }
    }
    return x;
}

static void test_resqadam(ggml_backend_t be, const char * be_name) {
    // 8a. Full-rank and low-rank multi-step trajectory vs exact double-precision reference (crossing refresh boundary tau=3)
    struct rq_shape { int64_t ne[4]; int rank; };
    const rq_shape shapes[] = {
        { { 6, 16, 1, 1 }, 6 },   // tall, full rank
        { { 16, 6, 1, 1 }, 6 },   // wide, full rank
        { { 12, 12, 1, 1 }, 4 },  // square, low rank (tests residual sign + energy fusion + LDAdam transport)
        { { 8, 14, 3, 1 }, 4 },   // 3-D expert stack, low rank
        { { 1, 9, 1, 1 }, 4 },    // 1-D edge case (r clamped to 1)
    };
    for (int sh = 0; sh < 5; ++sh) {
        op_case c; c.rule = GGML_OPT_STEP_RULE_RESQADAM; c.steps = 6; c.block = shapes[sh].rank;
        memcpy(c.ne, shapes[sh].ne, sizeof(c.ne));
        fill_case(c, 9100 + sh, 0.2f);
        c.pars[GGML_OPT_STEP_PAR_LR] = 5e-3f; c.pars[GGML_OPT_STEP_PAR_WD] = 0.01f;
        c.pars[GGML_OPT_STEP_PAR_BETA1] = 0.9f; c.pars[GGML_OPT_STEP_PAR_BETA2] = 0.999f;
        c.pars[GGML_OPT_STEP_PAR_EPS] = 1e-8f; c.pars[GGML_OPT_STEP_PAR_INTERVAL] = 3.0f;
        if (!op_supported(be, c)) { printf("  [%s] resqadam: not supported, skipped\n", be_name); return; }
        const int64_t n = c.ne[0]*c.ne[1]*c.ne[2]*c.ne[3];
        c.gseq.clear();
        std::mt19937 rng(4242 + sh);
        std::normal_distribution<float> nd(0.0f, 0.1f);
        // Give gradients a well-separated rank-4 spectrum + small dispersed residual so subspace iter matches exact top-r SVD
        const int64_t C = c.ne[0], R = c.ne[1], L = c.ne[2];
        for (int t = 0; t < c.steps; ++t) {
            std::vector<float> g(n);
            for (int64_t l = 0; l < L; ++l) {
                for (int64_t r0 = 0; r0 < R; ++r0) {
                    for (int64_t c0 = 0; c0 < C; ++c0) {
                        const float sig = 2.0f*std::sin((float) (r0 + 1 + t*0.2))*std::cos((float) (c0 + 1 + l))
                                        + 1.2f*std::cos((float) (2*r0 + 1))*std::sin((float) (2*c0 + 1 + t*0.1))
                                        + 0.7f*std::sin((float) (3*r0 + 1 + t*0.1))*std::cos((float) (3*c0 + 1 + l))
                                        + 0.4f*std::cos((float) (4*r0 + 1))*std::sin((float) (4*c0 + 1));
                        g[l*R*C + r0*C + c0] = sig + 0.02f*nd(rng);
                    }
                }
            }
            c.gseq.push_back(std::move(g));
        }
        op_out o = run_op(be, c);
        const std::vector<double> ref = resqadam_reference(c, 5e-3, 0.01, 0.9, 0.999, 1e-8, 3, true);
        const double err = traj_err(o.x, ref, c.x0);
        printf("  [%s] resqadam shape %d (%lldx%lldx%lld, r=%d): traj err %.3g\n",
               be_name, sh, (long long) R, (long long) C, (long long) L, c.block, err);
        CHECK(err < 5e-3, "[%s] resqadam shape %d: trajectory error %.3g vs exact double reference", be_name, sh, err);
        // Power mutant on shape 2 (low-rank, crosses refresh): skipping LDAdam transport or changing LR must fail by >10x
        if (sh == 2) {
            const std::vector<double> ref_notrans = resqadam_reference(c, 5e-3, 0.01, 0.9, 0.999, 1e-8, 3, false);
            const double e_notrans = traj_err(o.x, ref_notrans, c.x0);
            CHECK(e_notrans > 2e-2, "[%s] resqadam transport power check failed (err %.3g)", be_name, e_notrans);
            op_case cm = c; cm.pars[GGML_OPT_STEP_PAR_LR] = 5e-3f * 1.1f;
            const double e_lr = traj_err(run_op(be, cm).x, ref, c.x0);
            CHECK(e_lr > 5e-2, "[%s] resqadam lr mutant power check failed (err %.3g)", be_name, e_lr);
        }
    }

    // 8b. 3-D MoE structure: idle expert untouched, NaN/Inf safe, 1 vs 7 threads bit-identical on CPU, BF16+SR and BF16+master
    {
        op_case c; c.rule = GGML_OPT_STEP_RULE_RESQADAM; c.steps = 5; c.block = 4;
        c.ne[0] = 10; c.ne[1] = 16; c.ne[2] = 4; c.ne[3] = 1;
        fill_case(c, 9200, 0.1f);
        c.pars[GGML_OPT_STEP_PAR_LR] = 3e-3f; c.pars[GGML_OPT_STEP_PAR_WD] = 1e-30f;
        c.pars[GGML_OPT_STEP_PAR_BETA1] = 0.9f; c.pars[GGML_OPT_STEP_PAR_BETA2] = 0.999f;
        c.pars[GGML_OPT_STEP_PAR_EPS] = 1e-8f; c.pars[GGML_OPT_STEP_PAR_INTERVAL] = 2.0f;
        const int64_t mat = c.ne[0]*c.ne[1];
        for (int64_t i = 0; i < mat; ++i) c.g[mat + i] = 0.0f;       // expert 1: zero gradient
        c.g[2*mat + 3] = NAN; c.g[2*mat + 7] = INFINITY;             // expert 2: non-finite entries
        op_out whole = run_op(be, c);
        for (float v : whole.x) CHECK(std::isfinite(v), "[%s] resqadam produced non-finite weight", be_name);
        for (int64_t i = 0; i < mat; ++i) {
            CHECK(whole.x[mat + i] == c.x0[mat + i], "[%s] resqadam: idle expert moved (%g -> %g)", be_name, c.x0[mat + i], whole.x[mat + i]);
        }
        if (ggml_backend_is_cpu(be)) {
            op_case c1 = c, c7 = c; c1.n_threads = 1; c7.n_threads = 7; c1.ptype = c7.ptype = GGML_TYPE_BF16;
            op_out a = run_op(be, c1), b = run_op(be, c7);
            CHECK(a.x == b.x, "[%s] resqadam: 1 vs 7 threads differ", be_name);
            for (size_t i = 0; i < a.st.size(); ++i) CHECK(a.st[i] == b.st[i], "[%s] resqadam: state %zu differs between thread counts", be_name, i);
        }
    }
    for (ggml_type t : { GGML_TYPE_BF16, GGML_TYPE_F16 }) {
        op_case c; c.rule = GGML_OPT_STEP_RULE_RESQADAM; c.ptype = t; c.steps = 2; c.block = 4;
        c.ne[0] = 16; c.ne[1] = 24; c.ne[2] = 1; c.ne[3] = 1;
        fill_case(c, 9300, 0.1f);
        for (auto & v : c.x0) v = 1.0f;
        c.pars[GGML_OPT_STEP_PAR_LR] = 2e-4f; c.pars[GGML_OPT_STEP_PAR_WD] = 1e-30f;
        c.pars[GGML_OPT_STEP_PAR_BETA1] = 0.9f; c.pars[GGML_OPT_STEP_PAR_BETA2] = 0.999f;
        c.pars[GGML_OPT_STEP_PAR_EPS] = 1e-8f; c.pars[GGML_OPT_STEP_PAR_INTERVAL] = 2.0f;
        op_case f = c; f.ptype = GGML_TYPE_F32;
        op_out of = run_op(be, f);
        c.master = true;
        op_out om = run_op(be, c);
        double dm = 0; for (size_t i = 0; i < of.x.size(); ++i) dm = std::max(dm, (double) std::fabs(om.master[i] - of.x[i]));
        CHECK(dm < 1e-5, "[%s] %s resqadam: master differs from F32 update (%.3g)", be_name, ggml_type_name(t), dm);
    }
}

// 9. ZIP-SR 4-bit AdamW (arXiv 2610.12444) and Cautious sign-alignment masking (arXiv 2411.16085)
static void test_adamw4bit_and_cautious(ggml_backend_t be, const char * be_name) {
    // 9a. ZIP-SR preconditioner-space SR is unbiased in preconditioner space phi(v) = 1/(sqrt(v)+eps)
    {
        const float vmax = 1.0f, eps = 1e-4f, v_test = 2e-4f;
        const float phi_true = 1.0f / (sqrtf(v_test) + eps);
        double phi_sum = 0.0;
        const int M = 100000;
        for (int i = 0; i < M; ++i) {
            const int code = ggml_opt_v4_encode_zipsr(v_test, vmax, 1.0f, eps, ggml_opt_sr_rand(7, 13, 1, 2, (uint64_t) i));
            const float vd = ggml_opt_v4_decode(code, vmax);
            phi_sum += 1.0 / (std::sqrt((double) vd) + eps);
        }
        const double rel_err = std::fabs(phi_sum / M - phi_true) / phi_true;
        CHECK(rel_err < 0.02, "[%s] ZIP-SR preconditioner expectation error %.4g", be_name, rel_err);
    }
    // 9b. adamw4bit tracks F32 AdamW closely across 20 steps, handles non-block-aligned sizes & NaN/Inf, and is thread-deterministic
    {
        op_case f; f.rule = GGML_OPT_STEP_RULE_ADAMW; f.steps = 20; f.ne[0] = 300; f.ne[1] = 4; f.ne[2] = 1; f.ne[3] = 1; f.block = 128;
        fill_case(f, 9400, 0.2f);
        f.pars[GGML_OPT_STEP_PAR_LR] = 5e-3f; f.pars[GGML_OPT_STEP_PAR_WD] = 1e-30f;
        op_case q4 = f; q4.rule = GGML_OPT_STEP_RULE_ADAMW4BIT;
        if (!op_supported(be, q4)) { printf("  [%s] adamw4bit: not supported, skipped\n", be_name); return; }
        op_out of = run_op(be, f), o4 = run_op(be, q4);
        double dot = 0, nf = 0, n4 = 0;
        for (size_t i = 0; i < f.x0.size(); ++i) {
            const double df = of.x[i] - f.x0[i], d4 = o4.x[i] - f.x0[i];
            dot += df*d4; nf += df*df; n4 += d4*d4;
        }
        const double cosv = dot / std::sqrt(std::max(nf*n4, 1e-30));
        printf("  [%s] adamw4bit vs F32 AdamW (20 steps): cos %.4f\n", be_name, cosv);
        CHECK(cosv > 0.94, "[%s] adamw4bit trajectory diverged from F32 AdamW (cos %.4f)", be_name, cosv);
        if (ggml_backend_is_cpu(be)) {
            op_case q1 = q4, q7 = q4; q1.n_threads = 1; q7.n_threads = 7; q1.ptype = q7.ptype = GGML_TYPE_BF16;
            op_out a = run_op(be, q1), b = run_op(be, q7);
            CHECK(a.x == b.x, "[%s] adamw4bit: 1 vs 7 threads differ", be_name);
            for (size_t i = 0; i < a.st.size(); ++i) CHECK(a.st[i] == b.st[i], "[%s] adamw4bit: state %zu differs across threads", be_name, i);
        }
    }
    // 9c. Cautious masking: coordinates where update opposes current gradient must NOT move (beyond wd), aligned ones move more
    for (int rule : { GGML_OPT_STEP_RULE_ADAMW, GGML_OPT_STEP_RULE_LION, GGML_OPT_STEP_RULE_ADAMW8BIT, GGML_OPT_STEP_RULE_ADAMW4BIT, GGML_OPT_STEP_RULE_LION8BIT, GGML_OPT_STEP_RULE_LION4BIT, GGML_OPT_STEP_RULE_RESQADAM, GGML_OPT_STEP_RULE_ADOPT, GGML_OPT_STEP_RULE_DION }) {
        op_case c; c.rule = rule; c.steps = 2; c.ne[0] = 32; c.ne[1] = 8; c.ne[2] = 1; c.ne[3] = 1;
        c.block = (rule == GGML_OPT_STEP_RULE_RESQADAM || rule == GGML_OPT_STEP_RULE_DION) ? 4 : 128;
        c.x0.assign(256, 1.0f);
        std::vector<float> g1(256, 1.0f), g2(256, 1.0f);
        // Flip gradient sign on odd indices on step 2 so half of EVERY block has momentum (+1) opposing g2 (-0.2)!
        for (int i = 1; i < 256; i += 2) g2[i] = -0.2f;
        c.gseq = { g1, g2 };
        c.pars[GGML_OPT_STEP_PAR_LR] = 0.01f; c.pars[GGML_OPT_STEP_PAR_WD] = 1e-30f;
        c.pars[GGML_OPT_STEP_PAR_BETA1] = 0.9f;
        c.pars[GGML_OPT_STEP_PAR_BETA2] = (rule == GGML_OPT_STEP_RULE_LION || rule == GGML_OPT_STEP_RULE_LION8BIT || rule == GGML_OPT_STEP_RULE_LION4BIT) ? 0.9f : 0.999f;
        c.pars[GGML_OPT_STEP_PAR_EPS] = 1e-8f; c.pars[GGML_OPT_STEP_PAR_INTERVAL] = 10.0f;
        c.pars[GGML_OPT_STEP_PAR_RHO] = 0.2f;
        c.pars[GGML_OPT_STEP_PAR_CAUTIOUS] = 1.0f;
        c.snap_steps = { 1, 2 };
        if (!op_supported(be, c)) continue;
        op_out oc = run_op(be, c);
        if (rule != GGML_OPT_STEP_RULE_RESQADAM && rule != GGML_OPT_STEP_RULE_DION) {
            double max_opp = 0.0, mean_align = 0.0;
            for (int i = 1; i < 256; i += 2) max_opp = std::max(max_opp, (double) std::fabs(oc.snaps[1].x[i] - oc.snaps[0].x[i]));
            for (int i = 0; i < 256; i += 2) mean_align += std::fabs(oc.snaps[1].x[i] - oc.snaps[0].x[i]);
            mean_align /= 128.0;
            CHECK(max_opp < 1e-6, "[%s] cautious %s: opposed coordinates moved by %.3g", be_name, rule_name(rule), max_opp);
            CHECK(mean_align > 0.015, "[%s] cautious %s: aligned coordinates did not rescale (mean %.4g)", be_name, rule_name(rule), mean_align);
        } else {
            op_case cn = c; cn.pars[GGML_OPT_STEP_PAR_CAUTIOUS] = 0.0f;
            op_out on = run_op(be, cn);
            double diff = 0.0;
            for (size_t i = 0; i < oc.x.size(); ++i) diff = std::max(diff, (double) std::fabs(oc.x[i] - on.x[i]));
            const double min_diff = (rule == GGML_OPT_STEP_RULE_DION) ? 1e-4 : 1e-3;
            CHECK(diff > min_diff, "[%s] cautious %s had no effect (diff %.3g)", be_name, rule_name(rule), diff);
        }
    }
    // 9d. Independent double-precision oracle for ADOPT (bias correction + decorrelated v_{t-1}) and Dion zero-grad invariance
    {
        op_case c; c.rule = GGML_OPT_STEP_RULE_ADOPT; c.steps = 3; c.ne[0] = 8; c.ne[1] = 1; c.ne[2] = 1; c.ne[3] = 1;
        c.x0 = { 1.0f, -0.5f, 0.25f, 2.0f, -1.5f, 0.0f, 0.75f, -0.25f };
        c.gseq = {
            {  1.0f, -2.0f,  0.5f,  3.0f, -0.1f,  0.0f,  1.5f, -0.8f },
            { -1.0f,  0.4f,  0.5f, -1.0f, -0.2f,  0.0f, -0.5f,  0.8f },
            {  0.2f, -0.8f, -0.2f,  0.5f,  0.4f,  0.0f,  0.3f, -0.1f },
        };
        const double lr = 0.05, b1 = 0.9, b2 = 0.5, eps = 1e-6, wd = 0.01;
        c.pars[GGML_OPT_STEP_PAR_LR] = (float) lr; c.pars[GGML_OPT_STEP_PAR_WD] = (float) wd;
        c.pars[GGML_OPT_STEP_PAR_BETA1] = (float) b1; c.pars[GGML_OPT_STEP_PAR_BETA2] = (float) b2;
        c.pars[GGML_OPT_STEP_PAR_EPS] = (float) eps;
        if (op_supported(be, c)) {
            op_out got = run_op(be, c);
            std::vector<double> xr(8), mr(8, 0.0), vr(8, 0.0);
            for (int i = 0; i < 8; ++i) xr[i] = c.x0[i];
            for (int t = 1; t <= 3; ++t) {
                const double clip = std::pow((double) t, 0.25);
                const double b1h = 1.0 / (1.0 - std::pow(b1, (double) t));
                for (int i = 0; i < 8; ++i) {
                    const double g = c.gseq[t - 1][i];
                    if (t == 1) {
                        vr[i] = g * g;
                        const double gn = std::max(-clip, std::min(clip, g / std::max(std::sqrt(vr[i]), eps)));
                        mr[i] = (1.0 - b1) * gn;
                    } else {
                        const double gn = std::max(-clip, std::min(clip, g / std::max(std::sqrt(vr[i]), eps)));
                        mr[i] = b1 * mr[i] + (1.0 - b1) * gn;
                        vr[i] = b2 * vr[i] + (1.0 - b2) * g * g;
                    }
                    xr[i] = xr[i] * (1.0 - lr * wd) - lr * mr[i] * b1h;
                }
            }
            double max_d = 0.0;
            for (int i = 0; i < 8; ++i) max_d = std::max(max_d, std::fabs((double) got.x[i] - xr[i]));
            CHECK(max_d < 1e-5, "[%s] adopt oracle mismatch %.3g", be_name, max_d);
        }
    }
    {
        // Dion must produce zero parameter drift when gradients are identically zero (unused MoE experts)
        op_case c; c.rule = GGML_OPT_STEP_RULE_DION; c.steps = 3; c.ne[0] = 16; c.ne[1] = 8; c.ne[2] = 1; c.ne[3] = 1; c.block = 4;
        c.x0.assign(128, 0.5f);
        c.g.assign(128, 0.0f);
        c.pars[GGML_OPT_STEP_PAR_LR] = 0.1f; c.pars[GGML_OPT_STEP_PAR_WD] = 1e-30f; c.pars[GGML_OPT_STEP_PAR_RHO] = 0.2f;
        if (op_supported(be, c)) {
            op_out got = run_op(be, c);
            double drift = 0.0;
            for (size_t i = 0; i < got.x.size(); ++i) drift = std::max(drift, std::fabs((double) got.x[i] - 0.5));
            CHECK(drift < 1e-7, "[%s] dion zero-grad drifted by %.3g", be_name, drift);
        }
    }
}

// 10. Next-gen optimizer stack upgrades: CWD, Polar Express, Dion3, MARS-M, Schedule-Free AdamW
static dmat d_polar_express_ns(dmat x, bool polar_express) {
    const bool tr = x.r > x.c;
    dmat y = tr ? dtranspose(x) : x;
    double ss = 0.0; for (double v : y.v) ss += v * v;
    for (double & v : y.v) v /= std::sqrt(ss) + (double) GGML_OPT_NS_EPS;
    for (int it = 0; it < GGML_OPT_NS_STEPS; ++it) {
        float ak, bk, ck;
        ggml_opt_ns_step_coeffs(it, polar_express, &ak, &bk, &ck);
        dmat A = dmul(y, dtranspose(y)), A2 = dmul(A, A);
        dmat B = A; for (size_t i = 0; i < B.v.size(); ++i) B.v[i] = (double) bk * A.v[i] + (double) ck * A2.v[i];
        dmat By = dmul(B, y);
        for (size_t i = 0; i < y.v.size(); ++i) y.v[i] = (double) ak * y.v[i] + By.v[i];
    }
    return tr ? dtranspose(y) : y;
}

static bool d_polar_gram_ortho(const dmat & B, dmat & U, double eps) {
    double s2 = 0.0;
    for (double v : B.v) s2 += v * v;
    if (s2 <= eps * eps) {
        U = dmat{ B.r, B.c, std::vector<double>(B.v.size(), 0.0) };
        return false;
    }
    const double inv = 1.0 / (std::sqrt(s2) + (double) GGML_OPT_NS_EPS);
    dmat B0 = B;
    for (double & v : B0.v) v *= inv;
    const int64_t r = B.c;
    dmat G = dmul(dtranspose(B0), B0);
    dmat T{ r, r, std::vector<double>(r * r, 0.0) };
    for (int64_t i = 0; i < r; ++i) T.at(i, i) = 1.0;
    for (int it = 0; it < GGML_OPT_DION3_GRAM_STEPS; ++it) {
        float ak, bk, ck;
        ggml_opt_polar_express_coeffs(it, &ak, &bk, &ck);
        dmat G2 = dmul(G, G);
        dmat W{ r, r, std::vector<double>(r * r, 0.0) };
        for (int64_t i = 0; i < r; ++i) {
            for (int64_t j = 0; j < r; ++j) {
                W.at(i, j) = (i == j ? (double) ak : 0.0) + (double) bk * G.at(i, j) + (double) ck * G2.at(i, j);
            }
        }
        T = dmul(T, W);
        G = dmul(dmul(W, G), W);
    }
    U = dmul(B0, T);
    return true;
}

static void test_nextgen_upgrades(ggml_backend_t be, const char * be_name) {
    // 10a. Cautious Weight Decay (CWD, ICLR 2026) sign-gating across all 13 supported optimizers
    {
        const int cwd_rules[] = {
            GGML_OPT_STEP_RULE_ADAMW, GGML_OPT_STEP_RULE_LION,
            GGML_OPT_STEP_RULE_ADAMW8BIT, GGML_OPT_STEP_RULE_ADAMW4BIT,
            GGML_OPT_STEP_RULE_LION8BIT, GGML_OPT_STEP_RULE_LION4BIT,
            GGML_OPT_STEP_RULE_MEQMUON, GGML_OPT_STEP_RULE_NORMUON,
            GGML_OPT_STEP_RULE_ADOPT, GGML_OPT_STEP_RULE_DION,
            GGML_OPT_STEP_RULE_DION3, GGML_OPT_STEP_RULE_MARS_M,
            GGML_OPT_STEP_RULE_SCHEDULE_FREE,
        };
        for (int rule : cwd_rules) {
            op_case base;
            base.rule = rule; base.ptype = GGML_TYPE_F32; base.steps = 1;
            base.ne[0] = 32; base.ne[1] = 8; base.ne[2] = 1; base.ne[3] = 1;
            base.block = (rule == GGML_OPT_STEP_RULE_DION || rule == GGML_OPT_STEP_RULE_DION3) ? 4 : 64;
            fill_case(base, 10100 + rule, 0.5f);
            // Make weights well away from 0 with balanced positive & negative signs
            for (size_t i = 0; i < base.x0.size(); ++i) base.x0[i] = (i % 2 == 0) ? 2.0f : -2.0f;
            base.pars[GGML_OPT_STEP_PAR_LR] = 0.05f;
            base.pars[GGML_OPT_STEP_PAR_RHO] = 0.2f;
            base.pars[GGML_OPT_STEP_PAR_MARS_GAMMA] = 0.025f;
            base.pars[GGML_OPT_STEP_PAR_SF_BETA] = 0.9f;
            if (!op_supported(be, base)) continue;

            op_case c_nowd = base; c_nowd.pars[GGML_OPT_STEP_PAR_WD] = 1e-30f; c_nowd.pars[GGML_OPT_STEP_PAR_CWD] = 0.0f;
            op_case c_std  = base; c_std.pars[GGML_OPT_STEP_PAR_WD]  = 0.5f;   c_std.pars[GGML_OPT_STEP_PAR_CWD]  = 0.0f;
            op_case c_cwd  = base; c_cwd.pars[GGML_OPT_STEP_PAR_WD]  = 0.5f;   c_cwd.pars[GGML_OPT_STEP_PAR_CWD]  = 1.0f;

            op_out o_nowd = run_op(be, c_nowd);
            op_out o_std  = run_op(be, c_std);
            op_out o_cwd  = run_op(be, c_cwd);

            int n_same = 0, n_opp = 0;
            double max_err_same = 0.0, max_err_opp = 0.0;
            for (size_t i = 0; i < base.x0.size(); ++i) {
                const double delta = (double) base.x0[i] - (double) o_nowd.x[i];
                const double prod  = delta * (double) base.x0[i];
                if (prod > 1e-5) {
                    ++n_same;
                    max_err_same = std::max(max_err_same, std::fabs((double) o_cwd.x[i] - (double) o_std.x[i]));
                } else if (prod < -1e-5) {
                    ++n_opp;
                    max_err_opp = std::max(max_err_opp, std::fabs((double) o_cwd.x[i] - (double) o_nowd.x[i]));
                }
            }
            CHECK(n_same > 20 && n_opp > 20, "[%s] CWD %s: test setup needs both aligned (%d) and opposed (%d) coords", be_name, rule_name(rule), n_same, n_opp);
            CHECK(max_err_same < 1e-5, "[%s] CWD %s: aligned coords did not apply WD (err %.3g)", be_name, rule_name(rule), max_err_same);
            CHECK(max_err_opp  < 1e-5, "[%s] CWD %s: opposed coords wrongly applied WD (err %.3g)", be_name, rule_name(rule), max_err_opp);
        }
    }

    // 10b. Polar Express spectral orthogonality: ||U^T U - I||_F strictly smaller than heuristic NS5, plus MeqMuon/NorMuon op parity
    {
        // Build an ill-conditioned 16x32 matrix with geometric singular values in [1e-2, 1.0]
        const int64_t R = 16, C = 32;
        std::mt19937 rng(2026);
        std::normal_distribution<double> nd(0.0, 1.0);
        dmat U0{ R, R, std::vector<double>(R * R) }, V0{ C, R, std::vector<double>(C * R) };
        for (auto & v : U0.v) v = nd(rng);
        for (auto & v : V0.v) v = nd(rng);
        auto mgs = [](dmat & M) {
            for (int64_t j = 0; j < M.c; ++j) {
                for (int pass = 0; pass < 2; ++pass) {
                    for (int64_t p = 0; p < j; ++p) {
                        double dot = 0.0; for (int64_t i = 0; i < M.r; ++i) dot += M.at(i, p) * M.at(i, j);
                        for (int64_t i = 0; i < M.r; ++i) M.at(i, j) -= dot * M.at(i, p);
                    }
                }
                double n2 = 0.0; for (int64_t i = 0; i < M.r; ++i) n2 += M.at(i, j) * M.at(i, j);
                const double inv = 1.0 / std::sqrt(n2);
                for (int64_t i = 0; i < M.r; ++i) M.at(i, j) *= inv;
            }
        };
        mgs(U0); mgs(V0);
        dmat M{ R, C, std::vector<double>(R * C, 0.0) };
        for (int64_t i = 0; i < R; ++i) {
            for (int64_t j = 0; j < C; ++j) {
                double s = 0.0;
                for (int64_t k = 0; k < R; ++k) {
                    const double sv = std::pow(10.0, -2.0 * (double) k / (double) (R - 1));
                    s += U0.at(i, k) * sv * V0.at(j, k);
                }
                M.at(i, j) = s;
            }
        }
        dmat O_pe  = d_polar_express_ns(M, true);
        dmat O_ns5 = d_polar_express_ns(M, false);
        auto ortho_err = [&](const dmat & O) {
            dmat G = dmul(O, dtranspose(O));
            double s = 0.0;
            for (int64_t i = 0; i < R; ++i) for (int64_t j = 0; j < R; ++j) { const double d = G.at(i, j) - (i == j ? 1.0 : 0.0); s += d * d; }
            return std::sqrt(s);
        };
        const double err_pe = ortho_err(O_pe), err_ns5 = ortho_err(O_ns5);
        printf("  [%s] Polar Express spectral ||U U^T - I||_F: PE=%.4f vs NS5=%.4f\n", be_name, err_pe, err_ns5);
        CHECK(err_pe < 0.7 * err_ns5, "[%s] Polar Express spectral error %.4f not significantly tighter than heuristic NS5 %.4f", be_name, err_pe, err_ns5);

        // Verify GGML_OPT_STEP_PAR_POLAR_EXPRESS in MeqMuon and NorMuon matches the exact double reference and differs from heuristic NS5
        for (int rule : { GGML_OPT_STEP_RULE_MEQMUON, GGML_OPT_STEP_RULE_NORMUON }) {
            op_case c; c.rule = rule; c.steps = 1; c.ne[0] = C; c.ne[1] = R; c.ne[2] = 1; c.ne[3] = 1;
            c.x0.assign(R * C, 0.0f);
            c.g.resize(R * C);
            for (int64_t i = 0; i < R * C; ++i) c.g[i] = (float) M.v[i];
            matrix_pars(c, 0.05f, 1e-30f, 0.95f, rule == GGML_OPT_STEP_RULE_NORMUON ? 0.95f : 0.0f);
            c.pars[GGML_OPT_STEP_PAR_POLAR_EXPRESS] = 1.0f;
            if (!op_supported(be, c)) continue;
            op_out ope = run_op(be, c);
            op_case cns = c; cns.pars[GGML_OPT_STEP_PAR_POLAR_EXPRESS] = 0.0f;
            op_out ons = run_op(be, cns);

            // Compute expected update from O_pe directly
            std::vector<double> ref(R * C, 0.0);
            if (rule == GGML_OPT_STEP_RULE_MEQMUON) {
                std::vector<double> rr(R, 0.0), cc(C, 0.0);
                for (int64_t i = 0; i < R; ++i) for (int64_t j = 0; j < C; ++j) { rr[i] += O_pe.at(i, j)*O_pe.at(i, j)/C; cc[j] += O_pe.at(i, j)*O_pe.at(i, j)/R; }
                for (double & v : rr) v = std::sqrt(v);
                for (double & v : cc) v = std::sqrt(v);
                const bool use_rows = dcv(rr) >= dcv(cc);
                for (int64_t i = 0; i < R; ++i) for (int64_t j = 0; j < C; ++j) {
                    const double d = use_rows ? (rr[i] > 0 ? rr[i] : 1.0) : (cc[j] > 0 ? cc[j] : 1.0);
                    ref[i*C + j] = -0.05 * 0.2 * O_pe.at(i, j) / d;
                }
            } else {
                double fro = 0.0; dmat Oh = O_pe;
                for (int64_t i = 0; i < R; ++i) {
                    double ms = 0.0; for (int64_t j = 0; j < C; ++j) ms += O_pe.at(i, j)*O_pe.at(i, j)/C;
                    const double v = (1.0 - 0.95) * ms;
                    for (int64_t j = 0; j < C; ++j) { Oh.at(i, j) = O_pe.at(i, j) / (std::sqrt(v) + 1e-8); fro += Oh.at(i, j)*Oh.at(i, j); }
                }
                const double eta = 0.2 * 0.05 * std::sqrt((double) R * C) / std::max(std::sqrt(fro), 1e-30);
                for (int64_t i = 0; i < R * C; ++i) ref[i] = -Oh.v[i] * eta;
            }
            const double te = traj_err(ope.x, ref, c.x0);
            CHECK(te < 5e-4, "[%s] %s Polar Express traj error %.3g", be_name, rule_name(rule), te);
            double diff = 0.0;
            for (size_t i = 0; i < ope.x.size(); ++i) diff = std::max(diff, (double) std::fabs(ope.x[i] - ons.x[i]));
            CHECK(diff > 1e-4, "[%s] %s Polar Express had no effect vs NS5 (diff %.3g)", be_name, rule_name(rule), diff);
        }
    }

    // 10c. Dion3: independent Gram-Polar-Express reference, Q^T Q orthonormality, MoE stack + zero-grad invariance + thread determinism
    {
        op_case c; c.rule = GGML_OPT_STEP_RULE_DION3; c.steps = 5; c.ne[0] = 16; c.ne[1] = 12; c.ne[2] = 3; c.ne[3] = 1; c.block = 4;
        fill_case(c, 10300, 0.3f);
        // Expert 1 has zero gradient (unrouted MoE expert)
        const int64_t C = c.ne[0], R = c.ne[1], L = c.ne[2], r = 4, mat = R * C;
        for (int64_t i = 0; i < mat; ++i) c.g[mat + i] = 0.0f;
        c.pars[GGML_OPT_STEP_PAR_LR] = 0.02f; c.pars[GGML_OPT_STEP_PAR_WD] = 1e-30f;
        c.pars[GGML_OPT_STEP_PAR_BETA1] = 0.95f; c.pars[GGML_OPT_STEP_PAR_RHO] = 0.2f; c.pars[GGML_OPT_STEP_PAR_EPS] = 1e-8f;
        if (op_supported(be, c)) {
            op_out got = run_op(be, c);
            // Independent double-precision reference
            std::vector<double> xref(c.x0.begin(), c.x0.end());
            std::vector<dmat> Mref(L, dmat{ R, C, std::vector<double>(mat, 0.0) });
            std::vector<dmat> Qref(L, dmat{ C, r, std::vector<double>(C * r, 0.0) });
            const double scale_rc = std::sqrt((double) R / (double) C);
            for (int t = 1; t <= c.steps; ++t) {
                for (int64_t l = 0; l < L; ++l) {
                    for (int64_t i = 0; i < mat; ++i) Mref[l].v[i] += c.g[l * mat + i];
                    if (t == 1) {
                        for (int64_t col = 0; col < C; ++col) for (int64_t k = 0; k < r; ++k) {
                            Qref[l].at(col, k) = (double) ggml_opt_resqadam_sketch_val(c.seed, c.salt, 1u, (uint64_t) ((l * C + col) * r + k));
                        }
                        d_polar_gram_ortho(Qref[l], Qref[l], 1e-8);
                    }
                    dmat P;
                    if (!d_polar_gram_ortho(dmul(Mref[l], Qref[l]), P, 1e-8)) continue;
                    dmat Rm = dmul(dtranspose(Mref[l]), P);
                    dmat PR = dmul(P, dtranspose(Rm));
                    for (int64_t i = 0; i < mat; ++i) Mref[l].v[i] -= (1.0 - 0.95) * PR.v[i];
                    dmat Qn;
                    if (d_polar_gram_ortho(Rm, Qn, 1e-8)) Qref[l] = Qn;
                    dmat U = dmul(P, dtranspose(Qref[l]));
                    for (int64_t i = 0; i < mat; ++i) xref[l * mat + i] -= 0.02 * 0.2 * scale_rc * U.v[i];
                }
            }
            const double te = traj_err(got.x, xref, c.x0);
            CHECK(te < 1e-3, "[%s] dion3 MoE stack traj err %.3g vs double reference", be_name, te);
            // Idle expert 1 untouched
            double drift = 0.0;
            for (int64_t i = 0; i < mat; ++i) drift = std::max(drift, std::fabs((double) got.x[mat + i] - (double) c.x0[mat + i]));
            CHECK(drift < 1e-7, "[%s] dion3 idle expert drifted by %.3g", be_name, drift);
            // Active expert 0 Q_basis has orthonormal columns (||Q^T Q - I_r||_F small)
            double q_err = 0.0;
            for (int64_t a = 0; a < r; ++a) {
                for (int64_t b = 0; b < r; ++b) {
                    double dot = 0.0;
                    for (int64_t col = 0; col < C; ++col) dot += (double) got.stf[1][col * r + a] * (double) got.stf[1][col * r + b];
                    const double d = dot - (a == b ? 1.0 : 0.0);
                    q_err += d * d;
                }
            }
            CHECK(std::sqrt(q_err) < 0.35, "[%s] dion3 right basis Q not orthonormal (||Q^T Q - I||_F = %.4f)", be_name, std::sqrt(q_err));
            if (ggml_backend_is_cpu(be)) {
                op_case c1 = c, c4 = c; c1.n_threads = 1; c4.n_threads = 4; c1.ptype = c4.ptype = GGML_TYPE_BF16;
                op_out a = run_op(be, c1), b = run_op(be, c4);
                CHECK(a.x == b.x, "[%s] dion3: 1 vs 4 threads differ", be_name);
            }
        }
    }

    // 10d. MARS-M: double-precision oracle + variance-reduction on oscillating gradients
    {
        op_case c; c.rule = GGML_OPT_STEP_RULE_MARS_M; c.steps = 5; c.ne[0] = 8; c.ne[1] = 1; c.ne[2] = 1; c.ne[3] = 1;
        c.x0 = { 1.0f, -0.5f, 0.25f, 2.0f, -1.5f, 0.4f, 0.75f, -0.25f };
        c.gseq = {
            {  1.0f, -2.0f,  0.5f,  3.0f, -0.1f,  0.2f,  1.5f, -0.8f },
            {  0.2f, -1.0f,  0.8f,  1.0f, -0.5f, -0.2f,  0.5f,  0.4f },
            {  0.9f, -1.8f,  0.1f,  2.5f,  0.2f,  0.4f,  1.2f, -0.6f },
            { -0.1f, -0.4f,  0.6f,  0.5f, -0.3f, -0.1f,  0.2f,  0.3f },
            {  0.7f, -1.2f,  0.3f,  1.8f,  0.1f,  0.3f,  0.9f, -0.4f },
        };
        const double lr = 0.05, b1 = 0.95, b2 = 0.99, eps = 1e-8, wd = 0.01, gamma = 0.025;
        c.pars[GGML_OPT_STEP_PAR_LR] = (float) lr; c.pars[GGML_OPT_STEP_PAR_WD] = (float) wd;
        c.pars[GGML_OPT_STEP_PAR_BETA1] = (float) b1; c.pars[GGML_OPT_STEP_PAR_BETA2] = (float) b2;
        c.pars[GGML_OPT_STEP_PAR_EPS] = (float) eps; c.pars[GGML_OPT_STEP_PAR_MARS_GAMMA] = (float) gamma;
        if (op_supported(be, c)) {
            op_out got = run_op(be, c);
            std::vector<double> xr(8), mr(8, 0.0), vr(8, 0.0), gp(8, 0.0);
            for (int i = 0; i < 8; ++i) xr[i] = c.x0[i];
            const double vr_coeff = gamma * (b1 / (1.0 - b1));
            for (int t = 1; t <= 5; ++t) {
                const double b1h = 1.0 / (1.0 - std::pow(b1, (double) t));
                const double b2h = 1.0 / (1.0 - std::pow(b2, (double) t));
                for (int i = 0; i < 8; ++i) {
                    const double g = c.gseq[t - 1][i];
                    double ct = g;
                    if (t > 1) {
                        const double lim = 4.0 * std::max(std::fabs(g), std::fabs(gp[i])) + 1e-6;
                        ct = g + std::max(-lim, std::min(lim, vr_coeff * (g - gp[i])));
                    }
                    gp[i] = g;
                    mr[i] = b1 * mr[i] + (1.0 - b1) * ct;
                    vr[i] = b2 * vr[i] + (1.0 - b2) * ct * ct;
                    const double u = (mr[i] * b1h) / (std::sqrt(vr[i] * b2h) + eps);
                    xr[i] = xr[i] * (1.0 - lr * wd) - lr * u;
                }
            }
            double max_d = 0.0;
            for (int i = 0; i < 8; ++i) max_d = std::max(max_d, std::fabs((double) got.x[i] - xr[i]));
            CHECK(max_d < 1e-5, "[%s] mars_m oracle mismatch %.3g", be_name, max_d);
            // Verify MARS-M differs from plain AdamW due to recursive gradient correction
            op_case ca = c; ca.rule = GGML_OPT_STEP_RULE_ADAMW;
            op_out oa = run_op(be, ca);
            double diff = 0.0;
            for (int i = 0; i < 8; ++i) diff = std::max(diff, (double) std::fabs(got.x[i] - oa.x[i]));
            CHECK(diff > 1e-3, "[%s] mars_m did not apply recursive variance reduction (diff %.3g vs AdamW)", be_name, diff);
        }
    }

    // 10e. Schedule-Free AdamW: exact double oracle for (x, z, y) + eval/train mode round-trip
    {
        op_case c; c.rule = GGML_OPT_STEP_RULE_SCHEDULE_FREE; c.steps = 8; c.ne[0] = 8; c.ne[1] = 1; c.ne[2] = 1; c.ne[3] = 1;
        c.x0 = { 1.0f, -0.5f, 0.25f, 2.0f, -1.5f, 0.4f, 0.75f, -0.25f };
        c.g  = { 0.8f, -1.2f, 0.3f, 1.5f, -0.9f, 0.6f, -0.4f, 0.7f };
        c.grad_scale_per_step = 0.9f;
        const double lr = 0.05, beta = 0.9, b2 = 0.99, eps = 1e-8, wd = 0.01;
        c.pars[GGML_OPT_STEP_PAR_LR] = (float) lr; c.pars[GGML_OPT_STEP_PAR_WD] = (float) wd;
        c.pars[GGML_OPT_STEP_PAR_BETA1] = (float) beta; c.pars[GGML_OPT_STEP_PAR_BETA2] = (float) b2;
        c.pars[GGML_OPT_STEP_PAR_EPS] = (float) eps; c.pars[GGML_OPT_STEP_PAR_SF_BETA] = (float) beta;
        if (op_supported(be, c)) {
            op_out got = run_op(be, c);
            // Explicit (x, z, y) Defazio et al. reference
            std::vector<double> xr(c.x0.begin(), c.x0.end()), zr(c.x0.begin(), c.x0.end()), yr(c.x0.begin(), c.x0.end()), vr(8, 0.0);
            for (int t = 1; t <= c.steps; ++t) {
                const double b2h = 1.0 / (1.0 - std::pow(b2, (double) t));
                const double ck  = 1.0 / (double) t;
                for (int i = 0; i < 8; ++i) {
                    const double g = c.g[i] * std::pow((double) c.grad_scale_per_step, t - 1);
                    vr[i] = b2 * vr[i] + (1.0 - b2) * g * g;
                    const double u = g / (std::sqrt(vr[i] * b2h) + eps);
                    const double step_u = lr * u + lr * wd * yr[i];
                    zr[i] = zr[i] - step_u;
                    xr[i] = (1.0 - ck) * xr[i] + ck * zr[i];
                    yr[i] = (1.0 - beta) * zr[i] + beta * xr[i];
                }
            }
            double max_dy = 0.0, max_dz = 0.0, max_dx = 0.0;
            for (int i = 0; i < 8; ++i) {
                max_dy = std::max(max_dy, std::fabs((double) got.x[i] - yr[i]));
                max_dz = std::max(max_dz, std::fabs((double) got.stf[0][i] - zr[i]));
                const double x_eval = ((double) got.x[i] - (1.0 - beta) * (double) got.stf[0][i]) / beta;
                max_dx = std::max(max_dx, std::fabs(x_eval - xr[i]));
            }
            CHECK(max_dy < 1e-5, "[%s] schedule_free y oracle mismatch %.3g", be_name, max_dy);
            CHECK(max_dz < 1e-5, "[%s] schedule_free z oracle mismatch %.3g", be_name, max_dz);
            CHECK(max_dx < 1e-5, "[%s] schedule_free x_eval oracle mismatch %.3g", be_name, max_dx);

            // Verify in-kernel SF_MODE train->eval (+1) and eval->train (-1) round-trip
            ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8); ggml_set_param(a);
            ggml_tensor * g = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
            ggml_tensor * p = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, GGML_OPT_STEP_N_PARS);
            ggml_tensor * z = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
            ggml_tensor * v = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
            ggml_tensor * out = ggml_opt_step_ex(ctx, a, g, p, nullptr, z, v, nullptr, nullptr, GGML_OPT_STEP_RULE_SCHEDULE_FREE, GGML_OPT_STEP_ROUND_NEAREST, 1, 2, 0, 32);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(a, got.x.data(), 0, 8 * sizeof(float));
            ggml_backend_tensor_set(z, got.stf[0].data(), 0, 8 * sizeof(float));
            ggml_backend_tensor_set(v, got.stf[1].data(), 0, 8 * sizeof(float));
            std::vector<float> z0(8, 0.0f);
            ggml_backend_tensor_set(g, z0.data(), 0, 8 * sizeof(float));
            float pars[GGML_OPT_STEP_N_PARS] = {};
            pars[GGML_OPT_STEP_PAR_ACTIVE] = 1.0f;
            pars[GGML_OPT_STEP_PAR_SF_BETA] = (float) beta;
            pars[GGML_OPT_STEP_PAR_SF_MODE] = 1.0f;
            ggml_backend_tensor_set(p, pars, 0, sizeof(pars));
            CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "sf eval compute");
            std::vector<float> x_dev(8);
            ggml_backend_tensor_get(a, x_dev.data(), 0, 8 * sizeof(float));
            double err_eval = 0.0;
            for (int i = 0; i < 8; ++i) err_eval = std::max(err_eval, std::fabs((double) x_dev[i] - xr[i]));
            CHECK(err_eval < 1e-5, "[%s] schedule_free SF_MODE=+1 eval switch error %.3g", be_name, err_eval);
            pars[GGML_OPT_STEP_PAR_SF_MODE] = -1.0f;
            ggml_backend_tensor_set(p, pars, 0, sizeof(pars));
            CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "sf train compute");
            std::vector<float> y_dev(8);
            ggml_backend_tensor_get(a, y_dev.data(), 0, 8 * sizeof(float));
            double err_back = 0.0;
            for (int i = 0; i < 8; ++i) err_back = std::max(err_back, std::fabs((double) y_dev[i] - yr[i]));
            CHECK(err_back < 1e-5, "[%s] schedule_free SF_MODE=-1 train restore error %.3g", be_name, err_back);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }
}

int main() {
    ggml_backend_load_all();
    test_conversions();
    test_sr_unbiased(true);
    test_sr_unbiased(false);
    test_sr_edges();
    test_rng_pure();
    printf("rounding units: %s\n", g_fail ? "FAIL" : "ok");

    ggml_backend_t cpu = ggml_backend_cpu_init();
    std::vector<std::pair<ggml_backend_t, std::string>> bes = { { cpu, "CPU" } };
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU && (!getenv("OPT_TEST_DEV") || strcmp(getenv("OPT_TEST_DEV"), ggml_backend_dev_name(d)) == 0)) {
            ggml_backend_t b = ggml_backend_dev_init(d, nullptr);
            if (b) bes.push_back({ b, ggml_backend_dev_name(d) });
        }
    }
    for (auto & [be, name] : bes) {
        printf("backend %s\n", name.c_str());
        test_vs_reference(be, name.c_str());
        test_adamw8bit(be, name.c_str());
        test_adafactor_experts(be, name.c_str());
        test_low_precision(be, name.c_str());
        test_determinism(be, name.c_str());
        test_matrix_vs_double(be, name.c_str());
        double wl = 0, ws = 0;
        test_matrix_vs_python(be, name.c_str(), &wl, &ws);
        printf("  [%s] matrix rules vs the Python trace: worst latent rel L2 %.3g, worst state rel L2 %.3g\n", name.c_str(), wl, ws);
        test_matrix_structure(be, name.c_str());
        test_resqadam(be, name.c_str());
        test_adamw4bit_and_cautious(be, name.c_str());
        test_nextgen_upgrades(be, name.c_str());
        if (be != cpu) test_backend_vs_cpu(be, cpu, name.c_str());
    }
    for (auto & [be, name] : bes) ggml_backend_free(be);
    if (g_fail) { printf("test-opt-step-ex: %d FAILED\n", g_fail); return 1; }
    printf("test-opt-step-ex: OK\n");
    return 0;
}
