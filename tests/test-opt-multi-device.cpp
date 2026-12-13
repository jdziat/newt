// ggml-opt on two devices: the optimizer state (gradient accumulators, AdamW m / v) of a parameter must live on the parameter's own device.
//
// The model is two 16x16 layers, W0 in a buffer of device A and W1 in a buffer of device B (the layout of a layer-split model:
// llama's loader puts each layer on its device, partial offload puts the upper or lower layers in host memory). The same
// model is trained twice for 12 AdamW steps from the same start on the same data:
//   reference: W0 and W1 both on device A (one device)
//   split    : W0 on device A, W1 on device B
// and the run passes when the two trajectories agree (W0, W1 and the AdamW first moment of W1 after every step).
//
// Before the fix every m / v lived on scheduler backend 0. The AdamW node of W1 runs on W1's backend (it is a view of W1), so the
// scheduler copied m / v of W1 to device B as split inputs, the step updated the COPIES and the originals stayed zero: every step
// of W1 was a first step (m = (1 - beta1) g), i.e. momentum was silently lost for every parameter off backend 0.
//
// Devices: MD_DEV_A / MD_DEV_B name them (ggml device names, e.g. CUDA0, Vulkan0, CPU). Default: A = the first GPU device,
// B = CPU. Prints SKIP when fewer than two distinct devices exist (a CPU-only build has one).
// Both ggml-opt graph modes are run: static graphs (ggml_opt_init with a compute context) and the non-static, reuse_graphs mode
// llama's training loop uses.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-opt.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)

static const int     N      = 16;   // layer width
static const int     B      = 8;    // datapoints per batch
static const int     STEPS  = 12;
static const float   LR     = 0.05f;

static ggml_opt_optimizer_params opt_pars(void *) {
    ggml_opt_optimizer_params p = ggml_opt_get_default_optimizer_params(nullptr);
    p.adamw.alpha = LR;
    p.adamw.beta1 = 0.9f;
    p.adamw.beta2 = 0.999f;
    p.adamw.eps   = 1e-8f;
    p.adamw.wd    = 0.0f;
    return p;
}

static ggml_backend_dev_t find_dev(const char * name) {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (strcmp(ggml_backend_dev_name(d), name) == 0) {
            return d;
        }
    }
    return nullptr;
}

struct run_result {
    std::vector<std::vector<float>> w0, w1, m1;   // after every step
    std::vector<float> loss;
    int n_splits = -1;
};

static std::vector<float> get(const ggml_tensor * t) {
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
    return v;
}

// the AdamW first moment the step node of `param` reads (looked up in the graph the scheduler allocated)
static std::vector<float> first_moment(ggml_opt_context_t opt, const char * param_name) {
    ggml_cgraph * g = ggml_opt_allocated_graph(opt);
    CHECK(g);
    for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
        ggml_tensor * n = ggml_graph_node(g, i);
        if (n->op == GGML_OP_OPT_STEP_ADAMW && strcmp(n->src[0]->name, param_name) == 0) {
            return get(n->src[2]);
        }
    }
    CHECK(false && "no AdamW step for the parameter");
    return {};
}

static run_result train(ggml_backend_dev_t dev_a, ggml_backend_dev_t dev_b, bool split, bool static_graphs) {
    ggml_backend_t be_a   = ggml_backend_dev_init(dev_a, nullptr);
    ggml_backend_t be_b   = ggml_backend_dev_init(dev_b, nullptr);
    ggml_backend_t be_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    CHECK(be_a && be_b && be_cpu);
    const bool b_is_cpu = ggml_backend_dev_type(dev_b) == GGML_BACKEND_DEVICE_TYPE_CPU;
    std::vector<ggml_backend_t> backends = { be_a };
    if (!b_is_cpu) {
        backends.push_back(be_b);
    }
    backends.push_back(be_cpu);   // the scheduler wants the CPU backend last
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends.data(), nullptr, (int) backends.size(), GGML_DEFAULT_GRAPH_SIZE, false, true);

    // parameters, one buffer per device
    ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w0 = ggml_init(ip);
    ggml_context * ctx_w1 = ggml_init(ip);
    ggml_tensor * w0 = ggml_new_tensor_2d(ctx_w0, GGML_TYPE_F32, N, N);
    ggml_tensor * w1 = ggml_new_tensor_2d(ctx_w1, GGML_TYPE_F32, N, N);
    ggml_set_name(w0, "w0");
    ggml_set_name(w1, "w1");
    ggml_backend_buffer_t buf_w0 = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w0, ggml_backend_dev_buffer_type(dev_a));
    ggml_backend_buffer_t buf_w1 = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w1, ggml_backend_dev_buffer_type(split ? dev_b : dev_a));
    CHECK(buf_w0 && buf_w1);
    ggml_backend_buffer_set_usage(buf_w0, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_set_usage(buf_w1, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    {
        std::mt19937 rng(1234);
        std::normal_distribution<float> nd(0.0f, 0.3f);
        std::vector<float> v(N * N);
        for (auto & x : v) x = nd(rng);
        ggml_backend_tensor_set(w0, v.data(), 0, v.size() * sizeof(float));
        for (auto & x : v) x = nd(rng);
        ggml_backend_tensor_set(w1, v.data(), 0, v.size() * sizeof(float));
    }

    // data: STEPS batches of x and y = target(x)
    std::vector<std::vector<float>> xs(STEPS), ys(STEPS);
    {
        std::mt19937 rng(99);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int s = 0; s < STEPS; ++s) {
            xs[s].resize(N * B);
            ys[s].resize(N * B);
            for (auto & x : xs[s]) x = nd(rng);
            for (int b = 0; b < B; ++b) {
                for (int i = 0; i < N; ++i) {
                    ys[s][b * N + i] = std::sin(xs[s][b * N + i]) + 0.5f * xs[s][b * N + (i + 1) % N];
                }
            }
        }
    }

    auto build = [&](ggml_context * ctx, ggml_tensor ** inp, ggml_tensor ** out) {
        *inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, B);
        ggml_set_name(*inp, "x");
        ggml_set_input(*inp);
        ggml_set_param(w0);
        ggml_set_param(w1);
        ggml_tensor * h = ggml_tanh(ctx, ggml_mul_mat(ctx, w0, *inp));
        *out = ggml_mul_mat(ctx, w1, h);
        ggml_set_name(*out, "y");
        ggml_set_output(*out);
    };

    run_result r;
    const size_t ctx_size = GGML_DEFAULT_GRAPH_SIZE * ggml_tensor_overhead() + 3 * ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true);
    ggml_opt_params op = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR);
    op.get_opt_pars = opt_pars;
    op.optimizer    = GGML_OPT_OPTIMIZER_TYPE_ADAMW;

    ggml_context * ctx_static_graph = nullptr;
    ggml_tensor * inp = nullptr;
    ggml_tensor * out = nullptr;
    if (static_graphs) {
        ctx_static_graph = ggml_init({ ctx_size, nullptr, true });
        build(ctx_static_graph, &inp, &out);
        // static graphs need statically allocated inputs
        ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors_from_buft(ctx_static_graph, ggml_backend_dev_buffer_type(dev_a));
        CHECK(buf_in);
        op.ctx_compute = ctx_static_graph;
        op.inputs      = inp;
        op.outputs     = out;
    }
    ggml_opt_context_t opt = ggml_opt_init(op);
    ggml_context * ctx_compute = nullptr;
    ggml_cgraph  * gf = nullptr;

    for (int s = 0; s < STEPS; ++s) {
        if (!static_graphs) {
            if (!ctx_compute) {
                ctx_compute = ggml_init({ ctx_size, nullptr, true });
                build(ctx_compute, &inp, &out);
                gf = ggml_new_graph_custom(ctx_compute, GGML_DEFAULT_GRAPH_SIZE, true);
                ggml_build_forward_expand(gf, out);
                ggml_opt_set_reuse_graphs(opt, true);
            }
            ggml_opt_prepare_alloc(opt, ctx_compute, gf, inp, out);
        }
        ggml_opt_alloc(opt, true);
        CHECK(!ggml_opt_alloc_failed(opt));
        ggml_backend_tensor_set(ggml_opt_inputs(opt), xs[s].data(), 0, xs[s].size() * sizeof(float));
        ggml_backend_tensor_set(ggml_opt_labels(opt), ys[s].data(), 0, ys[s].size() * sizeof(float));
        ggml_opt_result_t res = ggml_opt_result_init();
        ggml_opt_eval(opt, res);
        CHECK(ggml_opt_last_compute_status(opt) == GGML_STATUS_SUCCESS);
        double loss = 0;
        ggml_opt_result_loss(res, &loss, nullptr);
        ggml_opt_result_free(res);
        r.loss.push_back((float) loss);
        r.w0.push_back(get(w0));
        r.w1.push_back(get(w1));
        r.m1.push_back(first_moment(opt, "w1"));
        if (s == 0) {
            r.n_splits = ggml_backend_sched_get_n_splits(sched);
        }
    }

    ggml_opt_free(opt);
    if (ctx_compute) ggml_free(ctx_compute);
    if (ctx_static_graph) ggml_free(ctx_static_graph);
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(buf_w0);
    ggml_backend_buffer_free(buf_w1);
    ggml_free(ctx_w0);
    ggml_free(ctx_w1);
    ggml_backend_free(be_cpu);
    if (!b_is_cpu) ggml_backend_free(be_b);
    ggml_backend_free(be_a);
    return r;
}

static double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, (double) std::fabs(a[i] - b[i]));
    return m;
}
static double max_abs(const std::vector<float> & a) {
    double m = 0;
    for (float x : a) m = std::max(m, (double) std::fabs(x));
    return m;
}

int main() {
    ggml_backend_load_all();

    ggml_backend_dev_t dev_a = nullptr;
    ggml_backend_dev_t dev_b = nullptr;
    if (const char * a = getenv("MD_DEV_A")) dev_a = find_dev(a);
    else                                     dev_a = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (const char * b = getenv("MD_DEV_B")) dev_b = find_dev(b);
    else                                     dev_b = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev_a || !dev_b || dev_a == dev_b) {
        printf("SKIP (needs two distinct devices; set MD_DEV_A / MD_DEV_B, e.g. CUDA0 and CPU)\n");
        return 0;
    }
    printf("device A = %s, device B = %s\n", ggml_backend_dev_name(dev_a), ggml_backend_dev_name(dev_b));

    // tolerance: the two runs compute layer 1 on different hardware (A vs B), so they differ by F32 rounding of the matmuls (~1e-7
    // relative); AdamW divides by sqrt(v) and 12 steps magnify that to ~2e-4 in the parameters (measured CUDA0 vs CPU: dW 4e-4, dm 1e-5).
    // The bug this guards against moves W1 by 0.33 (measured, same pair): the first moment is lost every step, a different
    // algorithm. 2e-3 is 5x above the rounding noise and 150x below the bug.
    const double TOL_W = 2e-3;
    const double TOL_M = 2e-3;

    int n_fail = 0;
    for (int mode = 0; mode < 2; ++mode) {
        const bool static_graphs = mode == 0;
        const char * mname = static_graphs ? "static graphs" : "reuse graphs";
        run_result ref = train(dev_a, dev_b, /*split =*/ false, static_graphs);
        run_result spl = train(dev_a, dev_b, /*split =*/ true,  static_graphs);
        printf("[%s] graph splits: one device %d, two devices %d\n", mname, ref.n_splits, spl.n_splits);
        double dw0 = 0, dw1 = 0, dm1 = 0, mref = 0;
        for (int s = 0; s < STEPS; ++s) {
            dw0  = std::max(dw0, max_abs_diff(ref.w0[s], spl.w0[s]));
            dw1  = std::max(dw1, max_abs_diff(ref.w1[s], spl.w1[s]));
            dm1  = std::max(dm1, max_abs_diff(ref.m1[s], spl.m1[s]));
            mref = std::max(mref, max_abs(ref.m1[s]));
        }
        printf("[%s] loss one device %.6f -> %.6f, two devices %.6f -> %.6f\n", mname, ref.loss.front(), ref.loss.back(), spl.loss.front(), spl.loss.back());
        printf("[%s] max |dW0| %.3e  max |dW1| %.3e  max |dm(W1)| %.3e (|m(W1)| up to %.3e)  tolerance %.0e\n", mname, dw0, dw1, dm1, mref, TOL_W);
        const bool ok = dw0 < TOL_W && dw1 < TOL_W && dm1 < TOL_M && mref > 1e-3 && ref.loss.back() < ref.loss.front();
        printf("[%s] %s\n", mname, ok ? "PASS" : "FAIL");
        n_fail += !ok;
    }
    printf("%s\n", n_fail == 0 ? "OK" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
