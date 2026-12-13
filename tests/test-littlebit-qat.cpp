// Native LittleBit QAT against the pinned Python trace (plan P6a / P6c).
//
// tests/data/littlebit-qat-trace.bin is written by scripts/littlebit/make_qat_trace.py running the recipe of scripts/littlebit/qat.py on a
// two-layer toy student (residual paths, a frozen head, KL + 10 * hidden MSE, MeqMuon on the latents, AdamW on the scales, global-norm
// clipping, cosine schedule with warm-up). The native graph (src/llama-lbqat.h) and the native optimizer (ggml_opt with
// GGML_OPT_OPTIMIZER_TYPE_MEQMUON on the matrices) must reproduce it:
//   1. ggml_sign_ste: forward values and the backward factors of SmoothSign
//   2. step 0: taps, logits, KL, MSE, loss and the gradient of every one of the 20 parameters
//   3. 100 training steps: every latent / scale and the optimizer state after step 1 and after step 100, the loss of every step,
//      the exported signs (sign of the latent) after step 100
//   4. stop / restart at step 50 equals the uninterrupted run, bit for bit
//   5. POWER: a mutant (matrix lr x 1.05, no clipping, k = 50) is rejected by far more than the tolerance
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-opt.h"

#include "../src/llama-lbqat.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

static int g_fail = 0;
static bool g_quiet = false;   // a mutant is SUPPOSED to fail the comparison: its FAIL lines are not printed
#define CHECK(cond, ...) do { if (!(cond)) { if (!g_quiet) { fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } g_fail++; } } while (0)

struct blob { std::vector<int64_t> dims; std::vector<float> v; };
static std::map<std::string, blob> g_fx;

static bool load_fixture(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[8]; uint32_t n = 0;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "LBQT0001", 8) != 0 || fread(&n, 4, 1, f) != 1) { fclose(f); return false; }
    for (uint32_t i = 0; i < n; ++i) {
        char name[40]; uint32_t nd, dims[4];
        if (fread(name, 1, 40, f) != 40 || fread(&nd, 4, 1, f) != 1 || fread(dims, 4, 4, f) != 4) { fclose(f); return false; }
        blob b; int64_t cnt = 1;
        for (uint32_t d = 0; d < nd; ++d) { b.dims.push_back(dims[d]); cnt *= dims[d]; }
        b.v.resize(cnt);
        if (fread(b.v.data(), 4, cnt, f) != (size_t) cnt) { fclose(f); return false; }
        g_fx[name] = std::move(b);
    }
    fclose(f);
    return true;
}
static const blob & fx(const std::string & k) { auto it = g_fx.find(k); if (it == g_fx.end()) { fprintf(stderr, "fixture lacks %s\n", k.c_str()); exit(2); } return it->second; }

static const int T = 8, D_IN = 40, D_HID = 24, RANK = 6, VOCAB = 16;
static const char * kLayers[2] = { "l1", "l2" };
static const char * kPaths[2]  = { "pri", "res" };
static const char * kNames[5]  = { "u", "v", "h", "g", "l" };

static double rel_l2(const std::vector<float> & a, const std::vector<float> & b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) { num += (double) (a[i] - b[i])*(a[i] - b[i]); den += (double) b[i]*b[i]; }
    return std::sqrt(num/std::max(den, 1e-300));
}

// ---------------------------------------------------------------------------------------------------------------------------------
struct model {
    ggml_backend_t be;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::map<std::string, ggml_tensor *> p;   // "l1.pri_u" -> parameter
    ggml_tensor * w1, * w2, * head;
    std::vector<llama_lb_path> path[2];

    explicit model(ggml_backend_t b) : be(b) {
        ggml_init_params ip = { 64*ggml_tensor_overhead(), nullptr, true };
        ctx = ggml_init(ip);
        for (int l = 0; l < 2; ++l) for (int q = 0; q < 2; ++q) {
            llama_lb_path lp;
            ggml_tensor ** slots[5] = { &lp.u, &lp.v, &lp.h, &lp.g, &lp.l };
            for (int k = 0; k < 5; ++k) {
                const std::string name = std::string(kLayers[l]) + "." + kPaths[q] + "_" + kNames[k];
                const blob & b0 = fx("init." + name);
                int64_t ne[4] = { 1, 1, 1, 1 };
                for (size_t d = 0; d < b0.dims.size(); ++d) ne[d] = b0.dims[b0.dims.size() - 1 - d];   // PyTorch row-major [A, B] is ggml ne [B, A]
                ggml_tensor * t = ggml_new_tensor(ctx, GGML_TYPE_F32, (int) b0.dims.size(), ne);
                ggml_set_name(t, name.c_str());
                *slots[k] = t; p[name] = t;
            }
            path[l].push_back(lp);
        }
        w1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D_IN, D_HID);  ggml_set_name(w1, "teacher.w1");
        w2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D_HID, D_HID); ggml_set_name(w2, "teacher.w2");
        head = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D_HID, VOCAB); ggml_set_name(head, "head");
        buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        reset();
    }
    void reset() {
        for (auto & kv : p) { const blob & b = fx("init." + kv.first); ggml_backend_tensor_set(kv.second, b.v.data(), 0, b.v.size()*4); }
        ggml_backend_tensor_set(w1, fx("teacher.w1").v.data(), 0, fx("teacher.w1").v.size()*4);
        ggml_backend_tensor_set(w2, fx("teacher.w2").v.data(), 0, fx("teacher.w2").v.size()*4);
        ggml_backend_tensor_set(head, fx("head").v.data(), 0, fx("head").v.size()*4);
    }
    ~model() { ggml_backend_buffer_free(buf); ggml_free(ctx); }
};

struct graph_out { ggml_tensor * x, * loss, * kl, * mse, * logits, * t_logits, * h[2], * t_h[2]; ggml_cgraph * gf; ggml_context * ctx; };

static graph_out build_graph(model & m, float k, float lam) {
    const size_t sz = 4096*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(4096, true);
    graph_out g;
    g.ctx = ggml_init({ sz, nullptr, true });
    g.x = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, D_IN, T); ggml_set_input(g.x);
    for (auto & kv : m.p) ggml_set_param(kv.second);
    ggml_tensor * h1 = llama_lb_linear_train(g.ctx, m.path[0], g.x, k, true);
    ggml_tensor * h2 = llama_lb_linear_train(g.ctx, m.path[1], h1, k, true);
    auto mm = [&](ggml_tensor * a, ggml_tensor * b) { ggml_tensor * r = ggml_mul_mat(g.ctx, a, b); ggml_mul_mat_set_prec(r, GGML_PREC_F32); return r; };
    g.logits = mm(m.head, h2);
    ggml_tensor * t1 = mm(m.w1, g.x), * t2 = mm(m.w2, t1);
    g.t_logits = mm(m.head, t2);
    g.h[0] = h1; g.h[1] = h2; g.t_h[0] = t1; g.t_h[1] = t2;
    g.loss = llama_lb_distill_loss(g.ctx, g.logits, { h1, h2 }, g.t_logits, { t1, t2 }, lam, &g.kl, &g.mse);
    for (ggml_tensor * t : { g.logits, g.t_logits, h1, h2, t1, t2, g.kl, g.mse, g.loss }) ggml_set_output(t);
    g.gf = ggml_new_graph_custom(g.ctx, 4096, true);
    ggml_build_forward_expand(g.gf, g.loss);
    return g;
}

struct sched_holder {
    ggml_backend_t be, cpu; ggml_backend_sched_t sched;
    explicit sched_holder(ggml_backend_t b) : be(b) {
        cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        ggml_backend_cpu_set_n_threads(cpu, 4);
        std::vector<ggml_backend_t> bs = { be };
        if (!ggml_backend_is_cpu(be)) bs.push_back(cpu);
        sched = ggml_backend_sched_new(bs.data(), nullptr, (int) bs.size(), 4096, false, true);
        if (ggml_backend_is_cpu(be)) ggml_backend_cpu_set_n_threads(be, 4);
    }
    ~sched_holder() { ggml_backend_sched_free(sched); ggml_backend_free(cpu); }
};

static std::vector<float> get(const ggml_tensor * t) { std::vector<float> v(ggml_nelements(t)); ggml_backend_tensor_get(t, v.data(), 0, v.size()*4); return v; }

static ggml_opt_optimizer_params frozen_pars_cb(void *) {
    ggml_opt_optimizer_params p = ggml_opt_get_default_optimizer_params(nullptr);
    p.adamw.alpha = 1e-30f;
    return p;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// 1. ggml_sign_ste on the probe vector
static void test_sign_ste(ggml_backend_t be, const char * name) {
    const blob & x = fx("ss.x"), & y = fx("ss.y"), & dy = fx("ss.dydx");
    sched_holder sh(be);
    ggml_context * cw = ggml_init({ 4*ggml_tensor_overhead(), nullptr, true });
    ggml_tensor * px = ggml_new_tensor_1d(cw, GGML_TYPE_F32, x.v.size()); ggml_set_name(px, "probe");
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(cw, be);
    ggml_backend_tensor_set(px, x.v.data(), 0, x.v.size()*4);
    ggml_set_param(px);
    ggml_context * cc = ggml_init({ 256*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(256, true), nullptr, true });
    ggml_tensor * dummy = ggml_new_tensor_1d(cc, GGML_TYPE_F32, 1); ggml_set_input(dummy);
    ggml_tensor * s = ggml_sign_ste(cc, px, 100.0f); ggml_set_output(s);
    ggml_tensor * out = ggml_sum(cc, s);
    ggml_cgraph * gf = ggml_new_graph_custom(cc, 256, true);
    ggml_build_forward_expand(gf, out);
    ggml_opt_params op = ggml_opt_default_params(sh.sched, GGML_OPT_LOSS_TYPE_SUM);
    op.get_opt_pars = frozen_pars_cb;   // a step with a learning rate of 1e-30: the parameters stay put, the gradient accumulators hold the gradient
    ggml_opt_context_t opt = ggml_opt_init(op);
    ggml_opt_set_reuse_graphs(opt, true);   // keep the graphs after the eval: the gradient accumulators are read from them
    ggml_opt_prepare_alloc(opt, cc, gf, dummy, out);
    ggml_opt_alloc(opt, true);
    ggml_opt_result_t res = ggml_opt_result_init();
    ggml_opt_eval(opt, res);
    const std::vector<float> fy = get(s), fg = get(ggml_opt_grad_acc(opt, px));
    int bad_y = 0; double worst_g = 0;
    for (size_t i = 0; i < x.v.size(); ++i) {
        if (fy[i] != y.v[i]) ++bad_y;
        worst_g = std::max(worst_g, std::fabs((double) fg[i] - dy.v[i])/std::max(1e-3, (double) std::fabs(dy.v[i])));
    }
    CHECK(bad_y == 0, "[%s] sign_ste forward differs from SmoothSign in %d of %zu probes (0 must give +1)", name, bad_y, x.v.size());
    // GPU: 1 - tanh^2 cancels near saturation, so the error of the device tanh shows up at 2e-3 there
    CHECK(worst_g < (ggml_backend_is_cpu(be) ? 1e-5 : 1e-2), "[%s] sign_ste backward differs from k (1 - tanh(kx)^2): worst relative error %.3g", name, worst_g);
    printf("  [%s] sign_ste: forward exact on %zu probes, backward worst rel error %.2g\n", name, x.v.size(), worst_g);
    ggml_opt_result_free(res); ggml_opt_free(opt); ggml_free(cc); ggml_backend_buffer_free(bw); ggml_free(cw);
}

// 2. step 0: forward numbers and the gradients
static void test_step0(ggml_backend_t be, const char * name, bool is_cpu) {
    model m(be);
    sched_holder sh(be);
    graph_out g = build_graph(m, 100.0f, 10.0f);
    ggml_opt_params op = ggml_opt_default_params(sh.sched, GGML_OPT_LOSS_TYPE_SUM);
    op.get_opt_pars = frozen_pars_cb;   // a step with a learning rate of 1e-30: the parameters stay put, the gradient accumulators hold the gradient
    ggml_opt_context_t opt = ggml_opt_init(op);
    ggml_opt_set_reuse_graphs(opt, true);
    ggml_opt_prepare_alloc(opt, g.ctx, g.gf, g.x, g.loss);
    ggml_opt_alloc(opt, true);
    ggml_backend_tensor_set(ggml_opt_inputs(opt), fx("x").v.data(), 0, T*D_IN*4);
    ggml_opt_result_t res = ggml_opt_result_init();
    ggml_opt_eval(opt, res);
    struct { const char * key; ggml_tensor * t; double tol; } fw[] = {
        { "s0.logits", g.logits, 2e-5 }, { "s0.t_logits", g.t_logits, 2e-5 }, { "s0.h1", g.h[0], 2e-5 }, { "s0.h2", g.h[1], 2e-5 },
        { "s0.t_h1", g.t_h[0], 2e-5 }, { "s0.t_h2", g.t_h[1], 2e-5 }, { "s0.kl", g.kl, 5e-5 }, { "s0.mse", g.mse, 5e-5 }, { "s0.loss", g.loss, 5e-5 } };
    for (auto & f : fw) {
        const double e = rel_l2(get(f.t), fx(f.key).v);
        CHECK(e < f.tol*(is_cpu ? 1.0 : 20.0), "[%s] %s differs from the Python trace: rel L2 %.3g", name, f.key, e);
        printf("  [%s] %-12s rel L2 %.2e\n", name, f.key, e);
    }
    double worst = 0; std::string worst_name;
    for (auto & kv : m.p) {
        const double e = rel_l2(get(ggml_opt_grad_acc(opt, kv.second)), fx("s0.grad." + kv.first).v);
        if (e > worst) { worst = e; worst_name = kv.first; }
        CHECK(e < (is_cpu ? 5e-5 : 1e-3), "[%s] gradient of %s differs from PyTorch autograd: rel L2 %.3g", name, kv.first.c_str(), e);
    }
    printf("  [%s] step-0 gradients of 20 parameters: worst rel L2 %.2e (%s)\n", name, worst, worst_name.c_str());
    ggml_opt_result_free(res); ggml_opt_free(opt); ggml_free(g.ctx);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// 3. training
struct train_cfg { float matrix_lr_scale = 1.0f; float clip = -1.0f; float k = 100.0f; int steps = 100; int threads = 4; };
static int g_cur_step = 0; static float g_lr_scale = 1.0f;
static ggml_opt_optimizer_params pars_cb(void *) {
    const blob & lrs = fx("lrs");
    ggml_opt_optimizer_params p = ggml_opt_get_default_optimizer_params(nullptr);
    p.meqmuon.alpha = lrs.v[g_cur_step*2 + 0]*g_lr_scale; p.meqmuon.mu = 0.95f; p.meqmuon.rho = 0.2f; p.meqmuon.wd = 0.0f;
    p.adamw.alpha = lrs.v[g_cur_step*2 + 1]; p.adamw.beta1 = 0.9f; p.adamw.beta2 = 0.999f; p.adamw.eps = 1e-8f; p.adamw.wd = 0.0f;
    return p;
}

struct snapshot { std::map<std::string, std::vector<float>> param, state; int64_t iter = 1; };
struct train_out { std::vector<float> loss, gnorm; snapshot s1, s100, mid; };

static snapshot take(ggml_opt_context_t opt, model & m) {
    snapshot s;
    for (auto & kv : m.p) s.param[kv.first] = get(kv.second);
    for (int i = 0; i < ggml_opt_state_count(opt); ++i) {
        const ggml_tensor * p; const char * key; ggml_tensor * t;
        ggml_opt_state_get(opt, i, &p, &key, &t);
        s.state[std::string(p->name) + "/" + key] = get(t);
    }
    s.iter = ggml_opt_get_iter(opt);
    return s;
}

static train_out train(ggml_backend_t be, const train_cfg & c, const snapshot * resume = nullptr, int first = 0, int stop_at = -1) {
    model m(be);
    if (resume) for (auto & kv : m.p) ggml_backend_tensor_set(kv.second, resume->param.at(kv.first).data(), 0, resume->param.at(kv.first).size()*4);
    sched_holder sh(be);
    graph_out g = build_graph(m, c.k, 10.0f);
    const blob & hp = fx("hp");
    ggml_opt_params op = ggml_opt_default_params(sh.sched, GGML_OPT_LOSS_TYPE_SUM);
    op.get_opt_pars = pars_cb;
    op.optimizer = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    op.max_grad_norm = c.clip >= 0 ? c.clip : hp.v[1];
    op.force_non_chunked_ce = true;
    ggml_opt_context_t opt = ggml_opt_init(op);
    for (auto & kv : m.p) {
        const std::string & n = kv.first;
        const bool scale = n.size() > 2 && (n.compare(n.size() - 2, 2, "_h") == 0 || n.compare(n.size() - 2, 2, "_g") == 0 || n.compare(n.size() - 2, 2, "_l") == 0);
        if (!scale) ggml_opt_set_param_optimizer(opt, kv.second, GGML_OPT_OPTIMIZER_TYPE_MEQMUON);
    }
    ggml_opt_set_reuse_graphs(opt, true);
    train_out out;
    g_lr_scale = c.matrix_lr_scale;
    bool restored = resume == nullptr;
    const int n = stop_at >= 0 ? stop_at : c.steps;
    for (int s = first; s < n; ++s) {
        g_cur_step = s;
        ggml_opt_prepare_alloc(opt, g.ctx, g.gf, g.x, g.loss);
        ggml_opt_alloc(opt, true);
        CHECK(!ggml_opt_alloc_failed(opt), "alloc");
        if (!restored) {
            for (int i = 0; i < ggml_opt_state_count(opt); ++i) {
                const ggml_tensor * p; const char * key; ggml_tensor * t;
                ggml_opt_state_get(opt, i, &p, &key, &t);
                auto it = resume->state.find(std::string(p->name) + "/" + key);
                CHECK(it != resume->state.end(), "checkpoint lacks %s/%s", p->name, key);
                if (it != resume->state.end()) ggml_backend_tensor_set(t, it->second.data(), 0, it->second.size()*4);
            }
            ggml_opt_set_iter(opt, resume->iter);
            restored = true;
        }
        ggml_backend_tensor_set(ggml_opt_inputs(opt), fx("x").v.data() + (size_t) s*T*D_IN, 0, T*D_IN*4);
        ggml_opt_result_t res = ggml_opt_result_init();
        ggml_opt_eval(opt, res);
        CHECK(ggml_opt_last_compute_status(opt) == GGML_STATUS_SUCCESS, "compute failed at step %d", s);
        double loss = 0; ggml_opt_result_loss(res, &loss, nullptr); ggml_opt_result_free(res);
        out.loss.push_back((float) loss); out.gnorm.push_back(ggml_opt_grad_norm(opt));
        if (s + 1 == 1) out.s1 = take(opt, m);
        if (s + 1 == c.steps) out.s100 = take(opt, m);
    }
    if (stop_at >= 0) out.mid = take(opt, m);
    ggml_opt_free(opt); ggml_free(g.ctx);
    return out;
}

// the Python name of a native state entry
static std::string py_state_key(const std::string & native) {
    const size_t sl = native.rfind('/');
    const std::string p = native.substr(0, sl), key = native.substr(sl + 1);
    return key == "m" ? p + ".exp_avg" : key == "v" ? p + ".exp_avg_sq" : p + "." + key;
}

static std::string g_worst_name;
static void compare(const char * be_name, const char * tag, const snapshot & s, const char * ftag, double * worst_latent, double * worst_state, double tol_latent, double tol_state) {
    for (auto & kv : s.param) {
        const double e = rel_l2(kv.second, fx(std::string(ftag) + ".param." + kv.first).v);
        if (e > *worst_latent) g_worst_name = kv.first;
        *worst_latent = std::max(*worst_latent, e);
        CHECK(e < tol_latent, "[%s] %s: %s differs from the Python trace after %s: rel L2 %.3g", be_name, tag, kv.first.c_str(), ftag, e);
    }
    for (auto & kv : s.state) {
        const std::string key = std::string(ftag) + ".state." + py_state_key(kv.first);
        if (!g_fx.count(key)) { CHECK(false, "[%s] no Python state %s for native %s", be_name, key.c_str(), kv.first.c_str()); continue; }
        const double e = rel_l2(kv.second, fx(key).v);
        *worst_state = std::max(*worst_state, e);
        CHECK(e < tol_state, "[%s] %s: state %s differs from the Python trace after %s: rel L2 %.3g", be_name, tag, kv.first.c_str(), ftag, e);
    }
}

static double worst_loss_err(const train_out & o) {
    double w = 0;
    for (int s = 0; s < 100; ++s) w = std::max(w, std::fabs((double) o.loss[s] - fx("losses").v[s])/fx("losses").v[s]);
    return w;
}

static void test_training(ggml_backend_t be, const char * name, bool cpu) {
    train_cfg c;
    train_out o = train(be, c);
    // CPU: measured worst 7.6e-7 (latents) and 3.3e-5 (state) after 100 steps; the mutants below are off by 3e-2 and more.
    // GPU: the first AdamW step is ~lr * sign(g), so an element whose gradient is ~1e-8 flips its update when the GEMM reduction order of the GPU differs from
    // PyTorch's: the latents of the two runs agree to 4e-4 after one step and drift to a few 1e-2 after 100 (the loss curve still agrees to 1e-6). The op
    // itself, fed identical gradients, equals the Python trace to 1e-6 on the GPU (test-opt-step-ex). So on a GPU the one-step snapshot is gated tightly and the
    // 100-step comparison by the loss curve, the signs and a loose latent bound.
    const double tol_l = cpu ? 1e-4 : 1e-3, tol_s = cpu ? 1e-3 : 1e-3;
    double wl1 = 0, ws1 = 0, wl100 = 0, ws100 = 0;
    compare(name, "step 1", o.s1, "t1", &wl1, &ws1, tol_l, tol_s);
    g_worst_name.clear();
    if (cpu) compare(name, "step 100", o.s100, "t100", &wl100, &ws100, tol_l, tol_s);
    else {   // report and bound loosely
        const int before = g_fail; g_quiet = true; compare(name, "step 100", o.s100, "t100", &wl100, &ws100, 1e9, 1e9); g_quiet = false; g_fail = before;
        CHECK(wl100 < 0.15, "[%s] latents drifted from the Python trace by %.3g after 100 steps (bound 0.15)", name, wl100);
    }
    printf("  [%s] after 1 step: worst latent/scale rel L2 %.2e, worst state %.2e; after 100 steps: %.2e / %.2e (worst tensor %s)\n", name, wl1, ws1, wl100, ws100, g_worst_name.c_str());
    // loss and gradient norm of every step
    const double wloss = worst_loss_err(o);
    double wgn = 0;
    for (int s = 0; s < 100; ++s) wgn = std::max(wgn, std::fabs((double) o.gnorm[s] - fx("gnorms").v[s])/fx("gnorms").v[s]);
    CHECK(wloss < (cpu ? 1e-5 : 1e-4), "[%s] per-step loss differs from the Python trace: worst relative %.3g", name, wloss);
    CHECK(wgn < (cpu ? 1e-4 : 3e-2), "[%s] per-step gradient norm differs: worst relative %.3g", name, wgn);
    printf("  [%s] 100 per-step losses: worst rel error %.2e; gradient norms: %.2e; loss %.4f -> %.4f (Python %.4f -> %.4f)\n", name, wloss, wgn, o.loss.front(), o.loss.back(), fx("losses").v.front(), fx("losses").v.back());
    // the exported signs: sign(latent) (>= 0 -> +1) of every U and V after step 100
    int64_t n_sign = 0, n_diff = 0;
    for (auto & kv : o.s100.param) {
        const std::string & nm = kv.first;
        if (nm.compare(nm.size() - 2, 2, "_u") != 0 && nm.compare(nm.size() - 2, 2, "_v") != 0) continue;
        const std::vector<float> & py = fx("t100.param." + nm).v;
        for (size_t i = 0; i < py.size(); ++i) { ++n_sign; if ((kv.second[i] >= 0) != (py[i] >= 0)) ++n_diff; }
    }
    CHECK(n_diff <= (cpu ? 1 : 7), "[%s] exported signs differ from Python in %lld of %lld entries", name, (long long) n_diff, (long long) n_sign);
    printf("  [%s] exported signs after 100 steps: %lld of %lld differ from Python (Python flipped %.0f signs since the start)\n", name, (long long) n_diff, (long long) n_sign, fx("t100.flips").v[0]);

    // POWER: mutants must be rejected by far more than the tolerance (otherwise the tolerance would accept anything of the right shape).
    // Rejected = the comparison the backend is gated by fails: CPU the 100-step latent / state compare, GPU the loss curve (100x the honest error).
    struct { const char * what; train_cfg c; } mut[3];
    mut[0].what = "matrix lr x 1.05"; mut[0].c.matrix_lr_scale = 1.05f;
    mut[1].what = "no gradient clipping"; mut[1].c.clip = 0.0f;
    mut[2].what = "smooth-sign k = 50"; mut[2].c.k = 50.0f;
    for (auto & mu : mut) {
        train_out om = train(be, mu.c);
        double wl = 0, ws = 0;
        const int before = g_fail;
        g_quiet = true;
        compare(name, mu.what, om.s100, "t100", &wl, &ws, tol_l, tol_s);
        g_quiet = false;
        const double le = worst_loss_err(om);
        const bool rejected = cpu ? g_fail > before : le > 1e-2   /* 100x the honest GPU loss-curve error of 1e-4 */;
        g_fail = before;   // the mutant is supposed to fail the comparison: that is the pass
        CHECK(rejected, "[%s] the gate does NOT reject the mutant '%s' (latent %.3g, state %.3g, loss curve %.3g)", name, mu.what, wl, ws, le);
        printf("  [%s] mutant '%s': latent rel L2 %.2e, state %.2e, loss curve %.2e -> %s\n", name, mu.what, wl, ws, le, rejected ? "rejected" : "NOT REJECTED");
    }

    if (cpu) {
        // 4. stop at 50, restore, finish: bit-identical to the uninterrupted run
        train_out half = train(be, c, nullptr, 0, 50);
        train_out rest = train(be, c, &half.mid, 50);
        int bad = 0;
        for (auto & kv : o.s100.param) if (rest.s100.param.at(kv.first) != kv.second) ++bad;
        for (auto & kv : o.s100.state) if (rest.s100.state.at(kv.first) != kv.second) ++bad;
        CHECK(bad == 0, "[%s] stop / restart at step 50 differs from the uninterrupted run in %d tensors", name, bad);
        CHECK(rest.s100.iter == o.s100.iter, "[%s] step counter %lld vs %lld", name, (long long) rest.s100.iter, (long long) o.s100.iter);
        printf("  [%s] stop at step 50 and resume: %s (%zu parameters, %zu state tensors compared bit for bit)\n", name, bad ? "DIFFERS" : "bit-identical", o.s100.param.size(), o.s100.state.size());
    }
}

int main() {
    ggml_backend_load_all();
    const char * dir = getenv("LB_QAT_FIXTURE");
    const std::string path = dir ? dir : LLAMA_TEST_DATA_DIR "/littlebit-qat-trace.bin";
    if (!load_fixture(path)) { fprintf(stderr, "cannot read %s (run scripts/littlebit/make_qat_trace.py)\n", path.c_str()); return 1; }
    ggml_backend_t cpu = ggml_backend_cpu_init();
    std::vector<std::pair<ggml_backend_t, std::string>> bes = { { cpu, "CPU" } };
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU && (!getenv("OPT_TEST_DEV") || strcmp(getenv("OPT_TEST_DEV"), ggml_backend_dev_name(d)) == 0)) {
            if (ggml_backend_t b = ggml_backend_dev_init(d, nullptr)) bes.push_back({ b, ggml_backend_dev_name(d) });
        }
    }
    for (auto & [be, name] : bes) {
        printf("backend %s\n", name.c_str());
        test_sign_ste(be, name.c_str());
        test_step0(be, name.c_str(), be == cpu);
        test_training(be, name.c_str(), be == cpu);
    }
    for (auto & [be, n] : bes) ggml_backend_free(be);
    if (g_fail) { printf("test-littlebit-qat: %d FAILED\n", g_fail); return 1; }
    printf("test-littlebit-qat: OK\n");
    return 0;
}
