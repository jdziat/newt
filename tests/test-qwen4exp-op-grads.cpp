// Per-op gradient checks for every op pattern of the qwen4exp (Qwen4-35B-A3B) graph: the analytic gradient of ggml_build_backward_expand against a central finite
// difference of the forward graph, CPU. Each case builds loss = sum(w * f(x...)) over small random inputs (w a fixed random weighting, so no gradient is accidentally
// uniform) and compares dL/dx for every input that is a parameter.
//
// Cases (the patterns qwen4exp.cpp builds):
//   repeat_permuted_grad   ggml_repeat whose upstream gradient is a permuted view (the hyper-connection stream broadcast, the GDN q/k head repeat)
//   rms_group_norm         the group RMS norm of the gated residual / PLE (rms_norm over [n_embd, hc, T] then a [hc * n_embd] gamma)
//   l2_norm_eps            q4x_l2_norm = scale(rms_norm(x, eps / n), scale / sqrt(n)) with small vectors (sum of squares near eps)
//   ple_gate               sigmoid(sgn(s) * sqrt(clamp(|s|, 1e-6, inf)))
//   softplus_gate          -exp(A_log) * softplus(alpha + dt_bias) (the GDN decay)
//   ssm_conv_silu          silu(ssm_conv(concat(state, x), w)) (the GDN causal conv)
//   cumsum_decay           exp(cumsum(g)) and the chunk decay mask built from it
//   solve_tri              the GDN chunk solve (lower, unit-free) wrt both operands
//   rope_multi             mrope-interleaved rope on q / k (rope_multi backward)
//   topk_mask_attention    sparse attention with a top-k selected mask (the selection is a constant; the scores still get no gradient)
//   moe_expert_ffn         mul_mat_id (experts) + softmax top-k weights + weighted sum: wrt activations, router weights and the expert stack
//   get_rows_table         the PLE table gather: scatter-add into the table rows (repeated row ids)
//
// QWEN4EXP_OPGRAD_ONLY=<substring> runs one case. Exit code 1 on any failure.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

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
static ggml_backend_t g_cpu = nullptr;          // the backend under test (the CPU, or the first GPU)
static ggml_backend_t g_fallback = nullptr;     // GPU mode: the CPU backend a scheduler falls back to for an op the GPU backend does not support


struct input_t {
    ggml_tensor * t;
    std::vector<float> v;   // current values (set before every evaluation)
    bool param;
    bool no_grad_ok = false;   // a parameter that only feeds a discrete choice: the absence of a gradient is the expected result
};

struct graph_case {
    ggml_context * ctx = nullptr;
    std::vector<input_t> in;
    ggml_tensor * loss = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_gallocr_t ga = nullptr;
    ggml_backend_sched_t sched = nullptr;
    std::vector<ggml_tensor *> grads;
    ggml_tensor * ints = nullptr;   // an optional I32 input rewritten before every evaluation
    std::vector<int32_t> ints_v;
};

static std::vector<float> rnd(size_t n, float scale, uint32_t seed, float shift = 0.0f) {
    std::mt19937 g(seed);
    std::normal_distribution<float> nd(shift, scale);
    std::vector<float> v(n);
    for (auto & x : v) x = nd(g);
    return v;
}

static ggml_tensor * add_input(graph_case & c, ggml_tensor * t, std::vector<float> v, bool param) {
    c.in.push_back({ t, std::move(v), param, false });
    ggml_set_input(t);   // the allocator must not reuse the buffer
    if (param) ggml_set_param(t);
    return t;
}

// loss = sum(w * y): w fixed random, so dL/dy is not uniform
static void finish(graph_case & c, ggml_tensor * y, bool backward) {
    ggml_tensor * w = ggml_new_tensor(c.ctx, GGML_TYPE_F32, GGML_MAX_DIMS, y->ne);
    add_input(c, w, rnd(ggml_nelements(y), 1.0f, 99), false);
    c.loss = ggml_sum(c.ctx, ggml_mul(c.ctx, ggml_cont(c.ctx, y), w));
    ggml_set_loss(c.loss);
    ggml_set_output(c.loss);   // the allocator must not reuse the loss buffer for a backward node before it is read
    c.gf = ggml_new_graph_custom(c.ctx, 4096, true);
    ggml_build_forward_expand(c.gf, c.loss);
    if (backward) {
        ggml_build_backward_expand(c.ctx, c.gf, nullptr, GGML_TYPE_F32, nullptr);
        for (auto & i : c.in) {
            if (!i.param) { c.grads.push_back(nullptr); continue; }
            ggml_tensor * g = ggml_graph_get_grad(c.gf, i.t);
            if (!g) { c.grads.push_back(nullptr); continue; }
            g = ggml_cont(c.ctx, g);
            ggml_set_output(g);
            ggml_build_forward_expand(c.gf, g);
            c.grads.push_back(g);
        }
    }
    if (g_fallback) {   // GPU mode: a scheduler, as the real training path uses, so an op the GPU kernel set cannot do runs on the CPU instead of silently on the wrong kernel
        ggml_backend_t bes[2] = { g_cpu, g_fallback };
        c.sched = ggml_backend_sched_new(bes, nullptr, 2, 4096, false, true);
        if (!ggml_backend_sched_alloc_graph(c.sched, c.gf)) { fprintf(stderr, "sched alloc failed\n"); exit(1); }
    } else {
        c.ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(g_cpu));
        if (!ggml_gallocr_alloc_graph(c.ga, c.gf)) { fprintf(stderr, "alloc failed\n"); exit(1); }
    }
    ggml_graph_reset(c.gf);
}

static double run_loss(graph_case & c) {
    ggml_graph_reset(c.gf);   // zero the parameter gradient accumulators, loss gradient = 1
    for (auto & i : c.in) ggml_backend_tensor_set(i.t, i.v.data(), 0, i.v.size() * 4);
    if (c.ints) ggml_backend_tensor_set(c.ints, c.ints_v.data(), 0, c.ints_v.size() * 4);
    if (c.sched) ggml_backend_sched_graph_compute(c.sched, c.gf); else ggml_backend_graph_compute(g_cpu, c.gf);
    float l;
    ggml_backend_tensor_get(c.loss, &l, 0, 4);
    return l;
}

// central differences of the loss along `n_probe` random coordinates of every parameter (and the full analytic gradient); worst relative error over the probes
static void check(const char * name, graph_case & c, double rel_tol, int n_probe = 24, double h = 2e-3, bool expect_zero_for_none = false) {
    if (getenv("QWEN4EXP_OPGRAD_H")) h = atof(getenv("QWEN4EXP_OPGRAD_H"));
    GGML_UNUSED(expect_zero_for_none);
    run_loss(c);   // the analytic gradients below belong to this base point; every finite-difference evaluation after it overwrites the buffers only through the loss
    double worst = 0, gmax = 0;
    int dead = 0, total = 0;
    std::mt19937 rng(5);
    for (size_t k = 0; k < c.in.size(); ++k) {
        if (!c.in[k].param) continue;
        if (!c.grads[k]) {
            if (c.in[k].no_grad_ok) continue;   // an input that only chooses a discrete selection: no gradient node is the correct answer
            printf("    input %zu: NO GRADIENT NODE\n", k); dead++; continue;
        }
        std::vector<float> g(ggml_nelements(c.grads[k]));
        ggml_backend_tensor_get(c.grads[k], g.data(), 0, g.size() * 4);
        double gn = 0;
        for (float x : g) gn += (double) x * x;
        if (gn == 0.0) { printf("    input %zu: gradient is exactly zero\n", k); dead++; }
        // the largest-|g| coordinates, in descending order: half of the probes go to distinct ones (small coordinates sit at the float noise floor)
        std::vector<size_t> by_mag(g.size());
        for (size_t i = 0; i < g.size(); ++i) by_mag[i] = i;
        std::partial_sort(by_mag.begin(), by_mag.begin() + std::min<size_t>(g.size(), (size_t) n_probe), by_mag.end(), [&](size_t a, size_t b) { return std::fabs(g[a]) > std::fabs(g[b]); });
        for (int p = 0; p < n_probe; ++p) {
            size_t j;
            if (p % 2 == 0) j = by_mag[std::min<size_t>(p / 2, g.size() - 1)];
            else j = rng() % g.size();
            const float x0 = c.in[k].v[j];
            c.in[k].v[j] = x0 + (float) h; const double lp = run_loss(c);
            c.in[k].v[j] = x0 - (float) h; const double lm = run_loss(c);
            c.in[k].v[j] = x0;
            const double fd = (lp - lm) / (2 * h);
            const double err = std::fabs(fd - g[j]) / (std::fabs(fd) + std::fabs((double) g[j]) + 1e-3);
            worst = std::max(worst, err);
            if (err > rel_tol && getenv("QWEN4EXP_OPGRAD_VERBOSE")) printf("    input %zu coord %zu: analytic %.5f fd %.5f\n", k, j, g[j], fd);
            gmax = std::max(gmax, (double) std::fabs(g[j]));
            total++;
        }
    }
    const bool ok = dead == 0 && worst < rel_tol && gmax > 1e-3;
    printf("  %-26s %3d probes, worst rel err %.3e (tol %.1e), |g|max %.3f, dead %d  %s\n", name, total, worst, rel_tol, gmax, dead, ok ? "ok" : "FAIL");
    if (!ok) g_fail++;
}

static bool want(const char * n) { const char * o = getenv("QWEN4EXP_OPGRAD_ONLY"); return !o || strstr(n, o); }

static ggml_context * new_ctx() { ggml_init_params ip = { 256u << 20, nullptr, true }; return ggml_init(ip); }

static void done(graph_case & c) { if (c.sched) ggml_backend_sched_free(c.sched); else ggml_gallocr_free(c.ga); ggml_free(c.ctx); }

// ---------------------------------------------------------------------------------------------------------------------------------------------------

// the hyper-connection write: R + repeat(y [n_embd, 1, T]) * w, with y reached through a permuted / transposed producer
static void case_repeat_permuted_grad() {
    graph_case c; c.ctx = new_ctx();
    const int64_t E = 6, HC = 4, T = 5;
    ggml_tensor * yt = add_input(c, ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, T, E), rnd(T * E, 1, 1), true);   // [T, E], used transposed
    ggml_tensor * w  = add_input(c, ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, 1, HC, T), rnd(HC * T, 1, 2), true);
    ggml_tensor * y  = ggml_transpose(c.ctx, yt);                                                          // [E, T] non-contiguous
    ggml_tensor * b  = ggml_repeat_4d(c.ctx, ggml_reshape_3d(c.ctx, ggml_cont(c.ctx, y), E, 1, T), E, HC, T, 1);
    // and the GDN q/k repeat over heads of a permuted tensor
    ggml_tensor * out = ggml_mul(c.ctx, b, w);
    finish(c, out, true);
    check("repeat (via transpose)", c, 2e-2);
    done(c);

    // the GDN chunk loop: v_new = repeat(v_chunk, v_prime) - v_prime, then cont(transpose(v_new)): the gradient that reaches REPEAT is a transposed view
    graph_case d; d.ctx = new_ctx();
    ggml_tensor * x  = add_input(d, ggml_new_tensor_2d(d.ctx, GGML_TYPE_F32, 4, 3), rnd(12, 1, 3), true);
    ggml_tensor * vp = add_input(d, ggml_new_tensor_3d(d.ctx, GGML_TYPE_F32, 4, 3, 2), rnd(24, 1, 5), true);
    ggml_tensor * vn = ggml_sub(d.ctx, ggml_repeat(d.ctx, x, vp), vp);                                      // [4, 3, 2]
    finish(d, ggml_cont(d.ctx, ggml_transpose(d.ctx, vn)), true);                                         // [3, 4, 2]
    check("repeat, transposed grad", d, 2e-2);
    done(d);
}


// l2 norm as the graph builds it
static void case_l2_norm_eps() {
    graph_case c; c.ctx = new_ctx();
    const int64_t D = 16, H = 3, T = 4;
    auto x = add_input(c, ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, D, H, T), rnd(D * H * T, 0.02f, 7), true);   // sum of squares ~ 16 * 4e-4 near eps = 1e-6 * ... small vectors
    ggml_tensor * y = ggml_scale(c.ctx, ggml_rms_norm(c.ctx, x, 1e-6f / (float) D), 1.0f / sqrtf((float) D));
    finish(c, y, true);
    check("l2 norm (rms_norm form)", c, 2e-2, 24, 1e-4);
    done(c);
}

// the GDN decay: g = softplus(alpha + dt_bias) * a, then exp(cumsum(g)) and the chunk decay mask
static void case_gdn_decay() {
    graph_case c; c.ctx = new_ctx();
    const int64_t C = 8, NC = 3, H = 2;
    auto alpha = add_input(c, ggml_new_tensor_4d(c.ctx, GGML_TYPE_F32, C, 1, NC, H), rnd(C * NC * H, 1.0f, 11), true);
    auto dt    = add_input(c, ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, 1), rnd(1, 0.5f, 12), true);
    auto a     = add_input(c, ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, 1), std::vector<float>{ -0.7f }, false);
    ggml_tensor * g = ggml_mul(c.ctx, ggml_softplus(c.ctx, ggml_add(c.ctx, alpha, dt)), a);
    ggml_tensor * gcs = ggml_cumsum(c.ctx, g);
    ggml_tensor * gcs_j = ggml_reshape_4d(c.ctx, gcs, 1, C, NC, H);
    ggml_tensor * dm = ggml_sub(c.ctx, ggml_repeat_4d(c.ctx, gcs_j, C, C, NC, H), gcs);
    // masks as the graph builds them (constants)
    ggml_tensor * causal = ggml_tri(c.ctx, ggml_fill(c.ctx, ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, C, C), 1.0f), GGML_TRI_TYPE_LOWER);
    ggml_tensor * ident  = ggml_diag(c.ctx, ggml_fill(c.ctx, ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, C), 1.0f));
    ggml_tensor * diagm  = ggml_add(c.ctx, causal, ident);
    ggml_tensor * decay = ggml_mul(c.ctx, ggml_exp(c.ctx, ggml_mul(c.ctx, dm, diagm)), diagm);
    // the last cumsum entry and the chunk-to-chunk decay factors
    ggml_tensor * g_last = ggml_cont(c.ctx, ggml_view_4d(c.ctx, gcs, 1, 1, NC, H, gcs->nb[1], gcs->nb[2], gcs->nb[3], (C - 1) * sizeof(float)));
    ggml_tensor * gdiff = ggml_exp(c.ctx, ggml_neg(c.ctx, ggml_sub(c.ctx, gcs, g_last)));
    ggml_tensor * out = ggml_sum_rows(c.ctx, decay);   // [1, C, NC, H]
    finish(c, ggml_add(c.ctx, ggml_reshape_1d(c.ctx, out, C * NC * H), ggml_scale(c.ctx, ggml_sum_rows(c.ctx, ggml_reshape_1d(c.ctx, ggml_cont(c.ctx, gdiff), C * NC * H)), 0.5f)), true);
    check("gdn decay (softplus, cumsum, exp)", c, 2e-2, 24, 5e-3);
    done(c);
}

// the GDN chunk solve: A = I - strict_lower(M) with M also the right-hand side, X = solve_tri(A, M), out = X * causal + I
static void case_solve_tri() {
    graph_case c; c.ctx = new_ctx();
    const int64_t C = 8, NC = 2, H = 2;
    auto m = add_input(c, ggml_new_tensor_4d(c.ctx, GGML_TYPE_F32, C, C, NC, H), rnd(C * C * NC * H, 0.25f, 21), true);
    ggml_tensor * causal = ggml_tri(c.ctx, ggml_fill(c.ctx, ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, C, C), 1.0f), GGML_TRI_TYPE_LOWER);
    ggml_tensor * ident  = ggml_diag(c.ctx, ggml_fill(c.ctx, ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, C), 1.0f));
    ggml_tensor * attn = ggml_neg(c.ctx, ggml_mul(c.ctx, m, causal));
    ggml_tensor * attn_lower = ggml_mul(c.ctx, attn, causal);
    ggml_tensor * lhs = ggml_sub(c.ctx, ggml_repeat(c.ctx, ident, attn_lower), attn_lower);
    ggml_tensor * x = ggml_add(c.ctx, ggml_mul(c.ctx, ggml_solve_tri(c.ctx, lhs, attn, true, true, false), causal), ident);
    finish(c, x, true);
    check("solve_tri (lhs = rhs source)", c, 2e-2, 24, 5e-3);
    done(c);
}

// the causal conv: silu(ssm_conv(concat(state, x), w))
static void case_ssm_conv() {
    graph_case c; c.ctx = new_ctx();
    const int64_t K = 4, CH = 128, T = 7, NS = 1;   // the CUDA kernel needs the channel count to be a multiple of 128
    auto state = add_input(c, ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, K - 1, CH, NS), rnd((K - 1) * CH * NS, 0.5f, 31), false);
    auto xin = add_input(c, ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, CH, T, NS), rnd(CH * T * NS, 1.0f, 32), true);
    auto w = add_input(c, ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, K, CH), rnd(K * CH, 0.6f, 33), true);
    ggml_tensor * conv_in = ggml_concat(c.ctx, state, ggml_permute(c.ctx, xin, 1, 0, 2, 3), 0);   // [K - 1 + T, CH, NS]
    finish(c, ggml_silu(c.ctx, ggml_ssm_conv(c.ctx, conv_in, w)), true);
    check("ssm_conv + silu", c, 2e-2, 24, 5e-3);
    done(c);
}

// the group RMS norm of the gated residual / PLE: rms_norm over [n_embd, hc, T], then the [hc * n_embd] gamma
static void case_group_norm() {
    graph_case c; c.ctx = new_ctx();
    const int64_t E = 8, HC = 4, T = 3;
    auto x = add_input(c, ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, E, HC, T), rnd(E * HC * T, 1.0f, 41), true);
    auto g = add_input(c, ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, E * HC), rnd(E * HC, 0.5f, 42, 1.0f), true);
    ggml_tensor * xn = ggml_rms_norm(c.ctx, x, 1e-6f);
    xn = ggml_mul(c.ctx, ggml_reshape_2d(c.ctx, xn, E * HC, T), g);
    // the hyper-connection gate on top: sigmoid(up(silu(down(xn) / hc))) and the stream mix
    finish(c, ggml_mul(c.ctx, xn, ggml_sigmoid(c.ctx, ggml_silu(c.ctx, xn))), true);
    check("group rms norm + gate", c, 2e-2, 24, 5e-3);
    done(c);
}

// PLE gate: sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))
static void case_ple_gate() {
    graph_case c; c.ctx = new_ctx();
    auto s = add_input(c, ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, 1, 4, 5), rnd(20, 1.0f, 51), true);   // |s| well above 1e-6
    ggml_tensor * mag = ggml_sqrt(c.ctx, ggml_clamp(c.ctx, ggml_abs(c.ctx, s), 1e-6f, INFINITY));
    finish(c, ggml_sigmoid(c.ctx, ggml_mul(c.ctx, ggml_sgn(c.ctx, s), mag)), true);
    check("ple gate (sgn, abs, clamp, sqrt)", c, 2e-2, 20, 2e-3);
    done(c);
}

// multi-axis interleaved rope on q / k (the full-attention layers and the indexer)
static void case_rope_multi() {
    graph_case c; c.ctx = new_ctx();
    const int D = 16, H = 2, T = 5, n_rot = 8;
    auto x = add_input(c, ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, D, H, T), rnd(D * H * T, 1.0f, 61), true);
    ggml_tensor * pos = ggml_new_tensor_1d(c.ctx, GGML_TYPE_I32, 4 * T);
    ggml_set_input(pos);
    int sections[4] = { 2, 1, 1, 0 };
    ggml_tensor * r = ggml_rope_multi(c.ctx, x, pos, nullptr, n_rot, sections, GGML_ROPE_TYPE_IMROPE, 4096, 1e7f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    finish(c, r, true);
    c.ints = pos;
    c.ints_v.resize(4 * T);
    for (int i = 0; i < T; ++i) { c.ints_v[i] = i; c.ints_v[T + i] = i; c.ints_v[2 * T + i] = 2 * i; c.ints_v[3 * T + i] = 0; }
    check("rope_multi (imrope)", c, 2e-2, 24, 2e-3);
    done(c);
}


// the full-attention Q path of qwen4exp: q and its gate are interleaved per head in ONE projection output; q is a strided view, then rms_norm * gamma, then imrope, then the gated attention product.
// (On CUDA this exact chain had a wrong gradient: the attn_q LoRA was 12 % off at every attention layer while K and V were exact.)
static void case_q_strided_view_norm_rope() {
    graph_case c; c.ctx = new_ctx();
    const int D = 256, H = 16, T = 5, n_rot = 64;   // the Qwen4 geometry: head dim 256, 16 heads, partial rotary 64, sections 11 / 11 / 10
    auto qfull = add_input(c, ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, 2 * D * H, T, 1), rnd(2 * D * H * T, 1.0f, 81), true);
    auto gam = add_input(c, ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, D), rnd(D, 0.3f, 82, 1.0f), true);
    ggml_tensor * pos = ggml_new_tensor_1d(c.ctx, GGML_TYPE_I32, 4 * T);
    ggml_set_input(pos);
    ggml_tensor * q2 = ggml_reshape_2d(c.ctx, qfull, 2 * D * H, T);
    ggml_tensor * q = ggml_view_3d(c.ctx, q2, D, H, T, sizeof(float) * D * 2, sizeof(float) * D * 2 * H, 0);
    ggml_tensor * gate = ggml_view_3d(c.ctx, q2, D, H, T, sizeof(float) * D * 2, sizeof(float) * D * 2 * H, sizeof(float) * D);
    q = ggml_mul(c.ctx, ggml_rms_norm(c.ctx, q, 1e-6f), gam);
    int sections[4] = { 11, 11, 10, 0 };
    q = ggml_rope_multi(c.ctx, q, pos, nullptr, n_rot, sections, GGML_ROPE_TYPE_IMROPE, 4096, 1e7f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    ggml_tensor * out = ggml_mul(c.ctx, q, ggml_sigmoid(c.ctx, gate));
    finish(c, out, true);
    c.ints = pos;
    c.ints_v.resize(4 * T);
    for (int i = 0; i < T; ++i) { c.ints_v[i] = i; c.ints_v[T + i] = i; c.ints_v[2 * T + i] = 2 * i; c.ints_v[3 * T + i] = 0; }
    check("q path (strided view, norm, rope)", c, 2e-2, 48, 2e-2);   // 82k outputs summed in float32: a large step keeps the slope above the loss rounding
    done(c);
}


// grouped-query attention as build_attn_mha writes it for training (no flash): q [D, H, T] and k, v [D, Hkv, Tk] permuted to heads-major, kq = mul_mat(k, q) with k broadcast over the
// query heads, soft_max_ext with a causal mask, kqv = mul_mat(v^T, p). The gradient of q (the full-head operand) runs through the broadcast backward; k and v reduce over the group.
static void case_gqa_attention() {
    graph_case c; c.ctx = new_ctx();
    const int D = getenv("GQA_D") ? atoi(getenv("GQA_D")) : 64, H = 16, HK = 2, T = getenv("GQA_T") ? atoi(getenv("GQA_T")) : 6;
    auto q = add_input(c, ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, D, H, T), rnd(D * H * T, 1.0f, 91), true);
    auto k = add_input(c, ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, D, HK, T), rnd(D * HK * T, 1.0f, 92), true);
    auto v = add_input(c, ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, D, HK, T), rnd(D * HK * T, 1.0f, 93), true);
    ggml_tensor * mask = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, T, T);
    ggml_set_input(mask);
    ggml_tensor * qp = ggml_permute(c.ctx, q, 0, 2, 1, 3);   // [D, T, H]
    ggml_tensor * kp = ggml_permute(c.ctx, k, 0, 2, 1, 3);   // [D, Tk, Hkv]
    ggml_tensor * vp = ggml_permute(c.ctx, v, 0, 2, 1, 3);
    ggml_tensor * kq = ggml_mul_mat(c.ctx, kp, qp);          // [Tk, T, H]
    ggml_tensor * p = ggml_soft_max_ext(c.ctx, kq, mask, 1.0f / sqrtf((float) D), 0.0f);
    ggml_tensor * vt = ggml_cont(c.ctx, ggml_transpose(c.ctx, vp));   // [Tk, D, Hkv]
    ggml_tensor * kqv = ggml_mul_mat(c.ctx, vt, p);          // [D, T, H]
    finish(c, kqv, true);
    c.ints = nullptr;
    std::vector<float> m(T * T);
    for (int i = 0; i < T; ++i) for (int j = 0; j < T; ++j) m[i * T + j] = j <= i ? 0.0f : -INFINITY;
    c.in.push_back({ mask, m, false, false });
    check("gqa attention (q, k, v)", c, 2e-2, 48, 4e-2);
    done(c);
}


// the fused LoRA matmul (GGML_OP_MUL_MAT_LORA): y = W^T x + scale * B^T (A^T x). Three output sizes: the model's projections range from 64 to 8192 rows (attn_q is 2 x 256 x 16).
static void case_mul_mat_lora_one(const char * name, int in, int out, int T) {
    graph_case c; c.ctx = new_ctx();
    const int R = 4;
    auto x = add_input(c, ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, in, T), rnd((size_t) in * T, 1.0f, 101), true);
    auto a = add_input(c, ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, in, R), rnd((size_t) in * R, 0.2f, 102), true);
    auto b = add_input(c, ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, R, out), rnd((size_t) R * out, 0.2f, 103), true);
    auto w = add_input(c, ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, in, out), rnd((size_t) in * out, 0.2f, 104), false);
    ggml_tensor * y = ggml_mul_mat_lora(c.ctx, w, x, a, b, 0.5f);
    finish(c, y, true);
    check(name, c, 2e-2, 48, 3e-3);   // up to 196k outputs summed in float32: the error is not monotone in the step (loss rounding), 3e-3 measured best across the three sizes
    done(c);
}
static void case_mul_mat_lora() {
    case_mul_mat_lora_one("lora matmul 64 -> 64", 64, 64, 24);
    case_mul_mat_lora_one("lora matmul 64 -> 512", 64, 512, 24);
    case_mul_mat_lora_one("lora matmul 64 -> 8192 (attn_q)", 64, 8192, 24);
}


// VALUE check of RMS_NORM_BACK against the closed form on a STRIDED x (the qwen4exp Q projection stores q and its gate interleaved per head, so the Q norm's input is a view with
// row stride 2 * head_dim): dx = rsqrt(mean(x^2) + eps) * (dz - x * sum(x dz) / (sum(x^2) + n eps)). The CUDA kernel used to address x as a dense array, which read the wrong rows
// (the attn_q LoRA gradient was 12 % off at every full-attention layer; the finite-difference cases above cannot resolve a 1 % error at these sizes, a value check can).
static void case_rms_norm_back_strided() {
    ggml_context * ctx = new_ctx();
    const int D = 32, H = 3, T = 4;
    const float eps = 1e-6f;
    ggml_tensor * full = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2 * D, H, T);   // [q | gate] per head
    ggml_set_input(full);
    ggml_tensor * x  = ggml_view_3d(ctx, full, D, H, T, full->nb[1], full->nb[2], 0);   // row stride 2 * D floats
    ggml_tensor * dz = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, T);
    ggml_set_input(dz);
    ggml_tensor * dx = ggml_rms_norm_back(ctx, dz, x, eps);
    ggml_set_output(dx);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dx);
    // straight on the backend under test (not through a scheduler: it is free to put a graph with unallocated inputs on the CPU, and then this would not test the device kernel)
    GGML_ASSERT(ggml_backend_supports_op(g_cpu, dx));
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(g_cpu));
    if (!ggml_gallocr_alloc_graph(ga, gf)) { fprintf(stderr, "alloc failed\n"); exit(1); }
    const std::vector<float> fv = rnd((size_t) 2 * D * H * T, 1.0f, 111), dv = rnd((size_t) D * H * T, 1.0f, 112);
    ggml_backend_tensor_set(full, fv.data(), 0, fv.size() * 4);
    ggml_backend_tensor_set(dz, dv.data(), 0, dv.size() * 4);
    ggml_backend_graph_compute(g_cpu, gf);
    std::vector<float> got((size_t) D * H * T);
    ggml_backend_tensor_get(dx, got.data(), 0, got.size() * 4);
    double worst = 0, gmax = 0;
    for (int r = 0; r < H * T; ++r) {
        const float * xr = &fv[(size_t) r * 2 * D];   // row r of the strided view: the first D floats of the r-th [q | gate] record
        const float * dr = &dv[(size_t) r * D];
        double sxx = 0, sxd = 0;
        for (int i = 0; i < D; ++i) { sxx += (double) xr[i] * xr[i]; sxd += (double) xr[i] * dr[i]; }
        const double sg = 1.0 / sqrt(sxx / D + eps);
        for (int i = 0; i < D; ++i) {
            const double ref = sg * (dr[i] - xr[i] * sxd / (sxx + D * (double) eps));
            worst = std::max(worst, fabs(ref - got[(size_t) r * D + i]));
            gmax = std::max(gmax, fabs(ref));
        }
    }
    const bool ok = worst < 1e-5 * std::max(1.0, gmax);
    printf("  %-26s max |ref - got| %.3e (|dx|max %.3f)  %s\n", "rms_norm_back, strided x", worst, gmax, ok ? "ok" : "FAIL");
    if (!ok) g_fail++;
    ggml_gallocr_free(ga);
    ggml_free(ctx);
}

// sparse attention: scores -> top-k block selection (a constant) -> -inf mask by set_rows -> soft_max(q k + mask) v
static void case_topk_mask_attention() {
    graph_case c; c.ctx = new_ctx();
    const int D = 8, T = 6, NB = 6, K = 3;   // T queries over NB key blocks of one key each
    auto q = add_input(c, ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, D, T), rnd(D * T, 1.0f, 71), true);
    auto k = add_input(c, ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, D, NB), rnd(D * NB, 1.0f, 72), true);
    auto v = add_input(c, ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, D, NB), rnd(D * NB, 1.0f, 73), true);
    auto sel_scores = add_input(c, ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, NB, T), rnd(NB * T, 1.0f, 74), true);   // the indexer scores: a PARAMETER whose gradient must be zero
    c.in.back().no_grad_ok = true;
    ggml_tensor * sel = ggml_top_k(c.ctx, sel_scores, K);                                                          // I32 [K, T]
    ggml_tensor * maskb = ggml_fill(c.ctx, ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, 1, NB, T), -INFINITY);
    ggml_tensor * zeros = ggml_fill(c.ctx, ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, 1, K, T), 0.0f);
    maskb = ggml_set_rows(c.ctx, maskb, zeros, sel);
    ggml_tensor * mask = ggml_reshape_2d(c.ctx, maskb, NB, T);
    ggml_tensor * kq = ggml_mul_mat(c.ctx, k, q);                                     // [NB, T]
    ggml_tensor * p = ggml_soft_max_ext(c.ctx, kq, mask, 1.0f / sqrtf((float) D), 0.0f);
    ggml_tensor * out = ggml_mul_mat(c.ctx, ggml_cont(c.ctx, ggml_transpose(c.ctx, v)), p);   // [D, T]
    finish(c, out, true);
    check("top-k masked attention", c, 2e-2, 32, 8e-3);
    // the score input must receive NO gradient (it only chooses the mask): either no node or an all-zero one, and the finite difference of the loss along it is zero
    {
        const size_t k_idx = 3;
        double fd_max = 0;
        run_loss(c);
        for (int j = 0; j < NB * T; j += 5) {
            const float x0 = c.in[k_idx].v[j];
            c.in[k_idx].v[j] = x0 + 1e-3f; const double lp = run_loss(c);
            c.in[k_idx].v[j] = x0 - 1e-3f; const double lm = run_loss(c);
            c.in[k_idx].v[j] = x0;
            fd_max = std::max(fd_max, std::fabs((lp - lm) / 2e-3));
        }
        double g_max = 0;
        if (c.grads[k_idx]) { std::vector<float> g(ggml_nelements(c.grads[k_idx])); ggml_backend_tensor_get(c.grads[k_idx], g.data(), 0, g.size() * 4); for (float x : g) g_max = std::max(g_max, (double) std::fabs(x)); }
        printf("  %-26s selection scores: |analytic grad| max %.3e, |finite difference| max %.3e (a fixed selection: both must be ~0)  %s\n", "", g_max, fd_max, (g_max < 1e-6 && fd_max < 1e-2) ? "ok" : "FAIL");
        if (!(g_max < 1e-6 && fd_max < 1e-2)) g_fail++;
    }
    done(c);
}

// routed experts: softmax router, top-k, renormalised weights, mul_mat_id up / down, weighted sum: wrt the activations, the router logits and the expert stacks
static void case_moe_expert_ffn() {
    graph_case c; c.ctx = new_ctx();
    const int H = 8, F = 6, E = 5, K = 2, T = 4;
    auto x = add_input(c, ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, H, 1, T), rnd(H * T, 1.0f, 81), true);
    auto logits = add_input(c, ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, E, T), rnd(E * T, 1.0f, 82), true);
    auto up   = add_input(c, ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, H, F, E), rnd(H * F * E, 0.4f, 83), true);
    auto down = add_input(c, ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, F, H, E), rnd(F * H * E, 0.4f, 84), true);
    ggml_tensor * probs = ggml_soft_max(c.ctx, logits);                                                // [E, T]
    ggml_tensor * sel = ggml_top_k(c.ctx, probs, K);                                                    // [K, T]
    ggml_tensor * w = ggml_get_rows(c.ctx, ggml_reshape_3d(c.ctx, probs, 1, E, T), sel);               // [1, K, T]
    ggml_tensor * w2 = ggml_reshape_2d(c.ctx, w, K, T);
    w2 = ggml_div(c.ctx, w2, ggml_repeat(c.ctx, ggml_sum_rows(c.ctx, w2), w2));                      // renormalise over the K selected
    w = ggml_reshape_3d(c.ctx, w2, 1, K, T);
    ggml_tensor * h = ggml_silu(c.ctx, ggml_mul_mat_id(c.ctx, up, x, sel));                            // [F, K, T]
    ggml_tensor * y = ggml_mul_mat_id(c.ctx, down, h, sel);                                            // [H, K, T]
    y = ggml_mul(c.ctx, y, w);
    ggml_tensor * out = nullptr;
    for (int i = 0; i < K; ++i) {
        ggml_tensor * s = ggml_cont(c.ctx, ggml_view_2d(c.ctx, y, H, T, y->nb[2], i * y->nb[1]));
        out = out ? ggml_add(c.ctx, out, s) : s;
    }
    finish(c, out, true);
    check("moe experts (mul_mat_id)", c, 2e-2, 40, 2e-3);
    done(c);
}

// the PLE table gather: get_rows with repeated ids scatters-adds into the table gradient
static void case_get_rows_table() {
    graph_case c; c.ctx = new_ctx();
    const int D = 6, V = 10, N = 12;
    auto table = add_input(c, ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, D, V), rnd(D * V, 1.0f, 91), true);
    ggml_tensor * ids = ggml_new_tensor_1d(c.ctx, GGML_TYPE_I32, N);
    std::vector<int32_t> id(N);
    for (int i = 0; i < N; ++i) id[i] = (i * 3) % 5;   // repeats
    ggml_set_input(ids);
    finish(c, ggml_get_rows(c.ctx, table, ids), true);
    ggml_backend_tensor_set(ids, id.data(), 0, id.size() * 4);
    check("get_rows table (repeated ids)", c, 2e-2, 40, 2e-3);
    done(c);
}

int main() {
    // QWEN4EXP_OPGRAD_BACKEND=gpu runs every case on the first GPU backend (CUDA / Vulkan): the finite-difference slope is then taken on the device's own forward, so a
    // kernel whose backward disagrees with its forward (or is missing) fails here. GPU matmuls may round through TF32: the tolerances of the cases are wide enough for it.
    if (getenv("QWEN4EXP_OPGRAD_BACKEND") && strcmp(getenv("QWEN4EXP_OPGRAD_BACKEND"), "gpu") == 0) {
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!dev) { fprintf(stderr, "no GPU backend\n"); return 2; }
        g_cpu = ggml_backend_dev_init(dev, nullptr);
        g_fallback = ggml_backend_cpu_init();
        printf("backend: %s\n", ggml_backend_name(g_cpu));
    } else {
        g_cpu = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(g_cpu, 4);
    }
    printf("test-qwen4exp-op-grads\n");
    if (want("repeat")) case_repeat_permuted_grad();
    if (want("l2")) case_l2_norm_eps();
    if (want("decay")) case_gdn_decay();
    if (want("solve")) case_solve_tri();
    if (want("conv")) case_ssm_conv();
    if (want("group")) case_group_norm();
    if (want("ple")) case_ple_gate();
    if (want("rope")) case_rope_multi();
    if (want("q_path") || want("strided")) case_q_strided_view_norm_rope();
    if (want("gqa")) case_gqa_attention();
    if (want("lora")) case_mul_mat_lora();
    if (want("rms_norm_back") || want("strided_x")) case_rms_norm_back_strided();
    if (want("topk")) case_topk_mask_attention();
    if (want("moe")) case_moe_expert_ffn();
    if (want("get_rows")) case_get_rows_table();
    if (g_fail) printf("FAILED: %d case(s)\n", g_fail); else printf("all op gradients match finite differences\n");
    ggml_backend_free(g_cpu);
    if (g_fallback) ggml_backend_free(g_fallback);
    return g_fail ? 1 : 0;
}
