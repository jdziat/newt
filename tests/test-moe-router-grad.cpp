// The routing-weight chain of build_moe_ffn (src/llama-graph.cpp), gradient vs central finite difference of the same graph's loss, per element:
//   logits = W x  ->  probs = softmax  ->  top-k ids (argsort, no gradient)  ->  w = get_rows(probs [1, E, T], ids)  ->  [optional] w / clamp(sum_rows(w))  ->  loss = sum(w * c)
// The routed experts are not part of it: this isolates the path that reaches the router matrix W and the activations x (everything below a layer's router).
// Two shared-layer defects were behind it: GET_ROWS of a 3-D source had a ZERO gradient (ggml.c), and once it had one, ggml_gallocr ran SOFT_MAX_BACK in place on its
// second operand (the forward softmax output, which the kernel still reads after it began writing dst), corrupting the gradient of everything below the router. The
// allocator part only shows when the gradient entering SOFT_MAX_BACK is a view (it cannot be reused), exactly the shape the pick produces (ggml-alloc.c).
// Modes: 0 control (softmax only), 1 / 2 top-k pick un-normalised / normalised (ids from argsort), 3 / 4 the same with the ids as an input (hand-computed reference too),
// 5 / 6 bisect: the pick straight off a parameter / behind a softmax.
// The finite difference holds the selected experts fixed (ids are the argsort of the unperturbed probs; the perturbation is far below the gap between the k-th and (k+1)-th probability).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int g_fail = 0;

// mode 0: control, loss = sum(softmax(logits) * c_full) (softmax + matmul backward only); 1: the top-k pick; 2: the pick, normalised
static void run(ggml_backend_t cpu, int mode) {
    const bool norm_w = mode == 2 || mode == 4;
    const int64_t D = 6, E = 5, U = 2, T = 4;
    ggml_init_params ip = { 64u << 20, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * W = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, E);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T);
    ggml_tensor * c = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, U, T);
    ggml_tensor * cfull = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, T);
    ggml_set_param(W); ggml_set_param(x); ggml_set_input(c); ggml_set_input(cfull);
    ggml_tensor * logits = ggml_mul_mat(ctx, W, x);                       // [E, T]
    ggml_tensor * probs  = ggml_soft_max(ctx, logits);
    if (mode == 5) probs = ggml_cont(ctx, ggml_view_2d(ctx, x, E, T, x->nb[1], 0));   // bisect: no softmax, no matmul in front of the pick
    if (mode == 6) probs = ggml_soft_max(ctx, ggml_cont(ctx, ggml_view_2d(ctx, x, E, T, x->nb[1], 0)));   // bisect: softmax in front of the pick, no matmul
    ggml_tensor * ids    = ggml_argsort_top_k(ctx, probs, U);             // [U, T]
    ggml_tensor * ids_in = nullptr;
    if (mode >= 3) {   // the same pick with the ids as a host input (the control of the get_rows test): isolates the argsort view
        ids_in = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, U, T);
        ggml_set_input(ids_in);
        ids = ids_in;
    }
    ggml_tensor * w      = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, E, T), ids);   // [1, U, T]
    if (norm_w) {
        w = ggml_reshape_2d(ctx, w, U, T);
        ggml_tensor * s = ggml_clamp(ctx, ggml_sum_rows(ctx, w), 6.103515625e-5, INFINITY);
        w = ggml_reshape_3d(ctx, ggml_div(ctx, w, s), 1, U, T);
    }
    ggml_tensor * loss = ggml_sum(ctx, ggml_mul(ctx, w, c));
    if (mode == 0) {   // control: no pick at all
        loss = ggml_sum(ctx, ggml_mul(ctx, probs, cfull));
    }
    ggml_set_loss(loss);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 512, true);
    ggml_build_forward_expand(gf, loss);
    ggml_build_backward_expand(ctx, gf, nullptr, GGML_TYPE_F32, nullptr);
    ggml_tensor * gW = mode >= 5 ? ggml_cont(ctx, ggml_scale(ctx, W, 0.0f)) : ggml_cont(ctx, ggml_graph_get_grad(gf, W));   // mode 5: W is not in the graph
    ggml_tensor * gx = ggml_cont(ctx, ggml_graph_get_grad(gf, x));
    ggml_build_forward_expand(gf, gW);
    ggml_build_forward_expand(gf, gx);
    ggml_set_output(loss);
    // the gradient accumulators of the parameters are graph nodes with op NONE that ggml_graph_reset zeroes before every run: keep the allocator from handing their memory to
    // an earlier node (the trainer allocates them separately, ggml-opt.cpp)
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        if (ggml_graph_node(gf, i)->op == GGML_OP_NONE) ggml_set_output(ggml_graph_node(gf, i));
    }
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
    if (!ggml_gallocr_alloc_graph(ga, gf)) { fprintf(stderr, "alloc failed\n"); exit(1); }
    std::vector<float> wv(D * E), xv(D * T), cv(U * T), cfv(E * T);
    for (size_t i = 0; i < cfv.size(); ++i) cfv[i] = 0.3f + 0.41f * (float) ((i * 3) % 5);
    for (size_t i = 0; i < wv.size(); ++i) wv[i] = 0.8f * sinf(1.3f * (float) i + 0.2f);
    for (size_t i = 0; i < xv.size(); ++i) xv[i] = cosf(0.9f * (float) i);
    for (size_t i = 0; i < cv.size(); ++i) cv[i] = 0.5f + 0.37f * (float) ((i * 5) % 7);
    auto eval = [&](const std::vector<float> & w_, const std::vector<float> & x_) {
        ggml_graph_reset(gf);
        ggml_backend_tensor_set(W, w_.data(), 0, w_.size() * 4);
        ggml_backend_tensor_set(x, x_.data(), 0, x_.size() * 4);
        if (c->buffer) ggml_backend_tensor_set(c, cv.data(), 0, cv.size() * 4);   // an input the mode does not use is not allocated
        if (ids_in) { std::vector<int32_t> iv(U * T); for (int64_t t = 0; t < T; ++t) for (int64_t i = 0; i < U; ++i) iv[t * U + i] = (int32_t) ((t + 2 * i) % E); ggml_backend_tensor_set(ids_in, iv.data(), 0, iv.size() * 4); }
        if (cfull->buffer) ggml_backend_tensor_set(cfull, cfv.data(), 0, cfv.size() * 4);
        ggml_backend_graph_compute(cpu, gf);
        float l;
        ggml_backend_tensor_get(loss, &l, 0, 4);
        return (double) l;
    };
    eval(wv, xv);
    std::vector<float> gWv(wv.size()), gxv(xv.size());
    ggml_backend_tensor_get(gW, gWv.data(), 0, gWv.size() * 4);
    ggml_backend_tensor_get(gx, gxv.data(), 0, gxv.size() * 4);
    const double h = 2e-3;
    double dW = 0, dx = 0, mag = 0;
    for (size_t i = 0; i < wv.size(); ++i) {
        auto p = wv, m = wv; p[i] += (float) h; m[i] -= (float) h;
        const double fd = (eval(p, xv) - eval(m, xv)) / (2 * h);
        dW = fmax(dW, fabs(fd - gWv[i])); mag = fmax(mag, fabs(fd));
    }
    for (size_t i = 0; i < xv.size(); ++i) {
        auto p = xv, m = xv; p[i] += (float) h; m[i] -= (float) h;
        const double fd = (eval(wv, p) - eval(wv, m)) / (2 * h);
        dx = fmax(dx, fabs(fd - gxv[i])); mag = fmax(mag, fabs(fd));
    }
    if (mode == 3) {   // hand reference for the fixed-ids, un-normalised case: d loss / d W = sum_t (dL/dlogits_t) x_t^T
        std::vector<double> ref(wv.size(), 0.0);
        for (int64_t t = 0; t < T; ++t) {
            std::vector<double> lg(E), p(E), dp(E, 0.0), dl(E);
            double mx = -1e30;
            for (int64_t e = 0; e < E; ++e) { lg[e] = 0; for (int64_t d = 0; d < D; ++d) lg[e] += (double) wv[d + D * e] * xv[d + D * t]; mx = fmax(mx, lg[e]); }
            double z = 0;
            for (int64_t e = 0; e < E; ++e) { p[e] = exp(lg[e] - mx); z += p[e]; }
            for (int64_t e = 0; e < E; ++e) p[e] /= z;
            for (int64_t i = 0; i < U; ++i) dp[(t + 2 * i) % E] += cv[t * U + i];
            double dot = 0;
            for (int64_t e = 0; e < E; ++e) dot += dp[e] * p[e];
            for (int64_t e = 0; e < E; ++e) dl[e] = p[e] * (dp[e] - dot);
            for (int64_t e = 0; e < E; ++e) for (int64_t d = 0; d < D; ++d) ref[d + D * e] += dl[e] * xv[d + D * t];
        }
        double dref = 0, dfd = 0, m2 = 0;
        for (size_t i = 0; i < wv.size(); ++i) {
            auto pp = wv, mm = wv; pp[i] += (float) h; mm[i] -= (float) h;
            const double fd = (eval(pp, xv) - eval(mm, xv)) / (2 * h);
            dref = fmax(dref, fabs(ref[i] - gWv[i])); dfd = fmax(dfd, fabs(ref[i] - fd)); m2 = fmax(m2, fabs(ref[i]));
        }
        printf("    hand reference (|g| up to %.3f): analytic differs %.3e, finite difference differs %.3e\n", m2, dref, dfd);
    }
    printf("  %-34s max|d W| diff %.3e, max|d x| diff %.3e (|fd| up to %.3f)\n", mode == 0 ? "control: full softmax" : mode == 1 ? "top-k weights, softmax values" : mode == 2 ? "top-k weights, normalised" : mode == 3 ? "fixed ids (input), softmax values" : mode == 4 ? "fixed ids (input), normalised" : mode == 5 ? "bisect: pick straight off a param" : "bisect: softmax then pick (param)", dW, dx, mag);
    if (!(dW < 2e-3 && dx < 2e-3 && mag > 0.05)) { fprintf(stderr, "FAIL: router weight gradient does not match the finite difference\n"); g_fail++; }
    ggml_gallocr_free(ga);
    ggml_free(ctx);
}

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 2);
    printf("moe router weight chain gradient\n");
    run(cpu, 0);
    run(cpu, 1);
    run(cpu, 2);
    run(cpu, 3);
    run(cpu, 4);
    run(cpu, 5);
    run(cpu, 6);
    ggml_backend_free(cpu);
    printf("%s\n", g_fail == 0 ? "ALL PASS" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}
