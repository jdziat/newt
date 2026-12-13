// ggml-opt on two device-like backends that never share a buffer: the optimizer step of a parameter on device B must be schedulable.
//
// Found on 8 x RTX 4070 (W13 M6, section 18.3): a model split over several CUDA devices aborts in the first optimizer step with
//   pre-allocated tensor (sgd step for blk.7.ffn_up_exps.weight) in a buffer (CUDA6) that cannot run the operation (OPT_STEP_SGD)
// although the scheduler holds every device. Cause: the optimizer's small per-step input tensors (the SGD / AdamW parameter vector, the
// clip max norm, the global-norm input) were allocated in the default buffer of scheduler backend 0, so a step node of a parameter on
// any other device had a source on a foreign device, and a device backend refuses an op whose sources sit in another device's buffer
// (CUDA: "check if all the sources are allocated on this device"). No backend supported both the parameter's buffer and the op.
//
// This test needs no GPU: two fake devices (type GPU, host memory underneath, distinct buffer types) with exactly that supports_op rule,
// and the CPU backend last. Two layers, W0 in A's buffer, W1 in B's buffer; the model is trained a few SGD steps (plain graph and the
// data-parallel step graph the expert-parallel path uses), and the weights must equal the run with both layers on A.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-opt.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)

static const int   N     = 16;
static const int   B     = 8;
static const int   STEPS = 4;
static const float LR    = 0.05f;

// ---- the fake device: host memory, its own buffer type, CUDA's source-device rule ---------------------------------------------------
struct fake_dev {
    int                    id = 0;
    ggml_backend_device    dev {};
    ggml_backend_buffer_type buft {};
    char                   name[16] {};
    ggml_backend_t         cpu = nullptr;   // computes the graphs
};
static fake_dev g_dev[2];

static fake_dev * fake_of_buft(ggml_backend_buffer_type_t buft) {
    for (auto & d : g_dev) { if (buft == &d.buft) { return &d; } }
    return nullptr;
}

static void   fb_free(ggml_backend_buffer_t b) { free(b->context); }
static void * fb_base(ggml_backend_buffer_t b) { return (void *) (((uintptr_t) b->context + 63) & ~(uintptr_t) 63); }
static void   fb_set(ggml_backend_buffer_t, ggml_tensor * t, const void * d, size_t o, size_t n) { memcpy((char *) t->data + o, d, n); }
static void   fb_get(ggml_backend_buffer_t, const ggml_tensor * t, void * d, size_t o, size_t n) { memcpy(d, (const char *) t->data + o, n); }
static void   fb_memset(ggml_backend_buffer_t, ggml_tensor * t, uint8_t v, size_t o, size_t n) { memset((char *) t->data + o, v, n); }
static void   fb_clear(ggml_backend_buffer_t b, uint8_t v) { memset(fb_base(b), v, b->size); }

static const char * fbt_name(ggml_backend_buffer_type_t b) { return fake_of_buft(b)->name; }
static ggml_backend_buffer_t fbt_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_buffer_i i {};
    i.free_buffer = fb_free; i.get_base = fb_base; i.set_tensor = fb_set; i.get_tensor = fb_get; i.memset_tensor = fb_memset; i.clear = fb_clear;
    void * mem = malloc(size + 64);
    CHECK(mem);
    return ggml_backend_buffer_init(buft, i, mem, size);
}
static size_t fbt_align(ggml_backend_buffer_type_t) { return 64; }
static bool   fbt_host(ggml_backend_buffer_type_t) { return false; }

static fake_dev * fd(ggml_backend_dev_t d) { return (fake_dev *) d->context; }
static const char * fdev_name(ggml_backend_dev_t d) { return fd(d)->name; }
static const char * fdev_desc(ggml_backend_dev_t) { return "fake device"; }
static void fdev_mem(ggml_backend_dev_t, size_t * f, size_t * t) { *f = *t = (size_t) 1 << 30; }
static enum ggml_backend_dev_type fdev_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
static void fdev_props(ggml_backend_dev_t d, ggml_backend_dev_props * p) {
    *p = {}; p->name = fdev_name(d); p->description = fdev_desc(d); p->type = GGML_BACKEND_DEVICE_TYPE_GPU;
}
static ggml_backend_buffer_type_t fdev_buft(ggml_backend_dev_t d) { return &fd(d)->buft; }

static const char * fbe_name(ggml_backend_t b) { return ((fake_dev *) b->context)->name; }
static void fbe_free(ggml_backend_t b) { delete b; }
static enum ggml_status fbe_compute(ggml_backend_t b, ggml_cgraph * g) { return ggml_backend_graph_compute(((fake_dev *) b->context)->cpu, g); }
static ggml_backend_t fdev_init(ggml_backend_dev_t d, const char *) {
    ggml_backend_i i {};
    i.get_name = fbe_name; i.free = fbe_free; i.graph_compute = fbe_compute;
    static ggml_guid guid = { 0xfa, 0x4e, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14 };
    return new ggml_backend { &guid, i, d, fd(d) };
}
// CUDA's rule (ggml_backend_cuda_device_supports_op): every source that lives in a device buffer must live in THIS device's buffer
static bool fdev_supports_op(ggml_backend_dev_t d, const ggml_tensor * op) {
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (op->src[i] && op->src[i]->buffer) {
            fake_dev * o = fake_of_buft(op->src[i]->buffer->buft);
            if (o && o != fd(d)) { return false; }
        }
    }
    return true;
}
static bool fdev_supports_buft(ggml_backend_dev_t d, ggml_backend_buffer_type_t buft) { return buft == &fd(d)->buft; }

static void init_fake(int i, ggml_backend_t cpu) {
    fake_dev & f = g_dev[i];
    f.id = i;
    snprintf(f.name, sizeof f.name, "FAKE%d", i);
    f.cpu = cpu;
    f.dev.iface.get_name = fdev_name; f.dev.iface.get_description = fdev_desc; f.dev.iface.get_memory = fdev_mem; f.dev.iface.get_type = fdev_type;
    f.dev.iface.get_props = fdev_props; f.dev.iface.init_backend = fdev_init; f.dev.iface.get_buffer_type = fdev_buft;
    f.dev.iface.supports_op = fdev_supports_op; f.dev.iface.supports_buft = fdev_supports_buft;
    f.dev.reg = nullptr; f.dev.context = &f;
    f.buft.iface.get_name = fbt_name; f.buft.iface.alloc_buffer = fbt_alloc; f.buft.iface.get_alignment = fbt_align; f.buft.iface.is_host = fbt_host;
    f.buft.device = &f.dev; f.buft.context = &f;
}

// ---- the run ----------------------------------------------------------------------------------------------------------------------
static ggml_opt_optimizer_params sgd_pars(void *) {
    ggml_opt_optimizer_params p = ggml_opt_get_default_optimizer_params(nullptr);
    p.sgd.alpha = LR;
    p.sgd.wd    = 0.0f;
    return p;
}
static bool noop_reduce(ggml_tensor * const *, int, void *) { return true; }

struct result { std::vector<float> w0, w1, w1_init; float loss0 = 0, loss1 = 0; };

static result train(ggml_backend_t cpu, bool split, bool data_parallel) {
    ggml_backend_t be[3] = { fdev_init(&g_dev[0].dev, nullptr), fdev_init(&g_dev[1].dev, nullptr), cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(be, nullptr, 3, GGML_DEFAULT_GRAPH_SIZE, false, false);

    ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * cw0 = ggml_init(ip);
    ggml_context * cw1 = ggml_init(ip);
    ggml_tensor * w0 = ggml_new_tensor_2d(cw0, GGML_TYPE_F32, N, N);
    ggml_tensor * w1 = ggml_new_tensor_2d(cw1, GGML_TYPE_F32, N, N);
    ggml_set_name(w0, "w0");
    ggml_set_name(w1, "w1");
    ggml_backend_buffer_t bw0 = ggml_backend_alloc_ctx_tensors_from_buft(cw0, &g_dev[0].buft);
    ggml_backend_buffer_t bw1 = ggml_backend_alloc_ctx_tensors_from_buft(cw1, split ? &g_dev[1].buft : &g_dev[0].buft);
    CHECK(bw0 && bw1);
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 0.3f);
    std::vector<float> v(N * N);
    for (auto & x : v) { x = nd(rng); }
    ggml_backend_tensor_set(w0, v.data(), 0, v.size() * 4);
    for (auto & x : v) { x = nd(rng); }
    ggml_backend_tensor_set(w1, v.data(), 0, v.size() * 4);
    const std::vector<float> w1_init = v;

    const size_t ctx_size = GGML_DEFAULT_GRAPH_SIZE * ggml_tensor_overhead() + 3 * ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true);
    ggml_opt_params op = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR);
    op.get_opt_pars = sgd_pars;
    op.optimizer    = GGML_OPT_OPTIMIZER_TYPE_SGD;
    ggml_opt_context_t opt = ggml_opt_init(op);
    if (data_parallel) { ggml_opt_set_data_parallel(opt, noop_reduce, nullptr, nullptr); }
    ggml_opt_set_reuse_graphs(opt, true);

    ggml_context * ctx = ggml_init({ ctx_size, nullptr, true });
    ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, B);
    ggml_set_name(inp, "x");
    ggml_set_input(inp);
    ggml_set_param(w0);
    ggml_set_param(w1);
    ggml_tensor * out = ggml_mul_mat(ctx, w1, ggml_tanh(ctx, ggml_mul_mat(ctx, w0, inp)));
    ggml_set_name(out, "y");
    ggml_set_output(out);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, true);
    ggml_build_forward_expand(gf, out);

    result r;
    std::mt19937 drng(99);
    std::normal_distribution<float> dn(0.0f, 1.0f);
    for (int s = 0; s < STEPS; ++s) {
        std::vector<float> x(N * B), y(N * B);
        for (auto & e : x) { e = dn(drng); }
        for (int b = 0; b < B; ++b) { for (int i = 0; i < N; ++i) { y[b * N + i] = std::sin(x[b * N + i]); } }
        ggml_opt_prepare_alloc(opt, ctx, gf, inp, out);
        ggml_opt_alloc(opt, true);     // GGML_ABORT here on the unfixed code: step of w1 has a source on the wrong device
        CHECK(!ggml_opt_alloc_failed(opt));
        ggml_backend_tensor_set(ggml_opt_inputs(opt), x.data(), 0, x.size() * 4);
        ggml_backend_tensor_set(ggml_opt_labels(opt), y.data(), 0, y.size() * 4);
        ggml_opt_result_t res = ggml_opt_result_init();
        ggml_opt_eval(opt, res);
        CHECK(ggml_opt_last_compute_status(opt) == GGML_STATUS_SUCCESS);
        double loss = 0;
        ggml_opt_result_loss(res, &loss, nullptr);
        ggml_opt_result_free(res);
        if (s == 0) { r.loss0 = (float) loss; }
        r.loss1 = (float) loss;
    }
    r.w0.resize(N * N); r.w1.resize(N * N);
    ggml_backend_tensor_get(w0, r.w0.data(), 0, N * N * 4);
    ggml_backend_tensor_get(w1, r.w1.data(), 0, N * N * 4);
    // the parameters of the other device are never shared: w1's step input lives wherever the optimizer put it, but never in A's buffer when w1 is on B
    ggml_opt_free(opt);
    ggml_free(ctx);
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(bw0);
    ggml_backend_buffer_free(bw1);
    ggml_free(cw0);
    ggml_free(cw1);
    ggml_backend_free(be[0]);
    ggml_backend_free(be[1]);
    r.w1_init = w1_init;
    return r;
}

static double max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) { m = std::max(m, (double) std::fabs(a[i] - b[i])); }
    return m;
}

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu);
    init_fake(0, cpu);
    init_fake(1, cpu);
    int n_fail = 0;
    for (int dp = 0; dp < 2; ++dp) {
        const char * mode = dp ? "data-parallel step graph" : "plain step";
        result ref = train(cpu, /*split =*/ false, dp);
        result spl = train(cpu, /*split =*/ true,  dp);
        const double d0 = max_diff(ref.w0, spl.w0), d1 = max_diff(ref.w1, spl.w1);
        const double moved = max_diff(spl.w1, spl.w1_init);   // training must have changed the weights that live on the second device
        printf("[%s] loss %.5f -> %.5f; max |dW0| %.3e max |dW1| %.3e vs both-on-A\n", mode, spl.loss0, spl.loss1, d0, d1);
        const bool ok = d0 == 0.0 && d1 == 0.0 && spl.loss1 < spl.loss0 && moved > 0.0;
        printf("[%s] %s\n", mode, ok ? "PASS" : "FAIL");
        n_fail += !ok;
    }
    ggml_backend_free(cpu);
    printf("%s\n", n_fail == 0 ? "OK" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
