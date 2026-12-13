// ggml_opt with every optimizer and with F32 / BF16 / F16 trainable parameters (tiny two layer regression, CPU and any GPU backend):
//  - the loss falls with every optimizer, and BF16 parameters (stochastic rounding, or an F32 master copy) track the F32 run
//  - BF16 parameters with updates far below one ulp: round-to-nearest never moves, stochastic rounding does
//  - the optimizer state memory is what the docs promise (ggml_opt_state_bytes)
//  - two independent runs ("data parallel ranks") with identical gradients stay bit-identical, on any thread count
//  - the optimizer state (+ master copy + step counter) round-trips through a checkpoint: stop / restart == uninterrupted

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-opt.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); g_fail++; } } while (0)

static const int N = 16, B = 8;

struct cfg {
    ggml_opt_optimizer_type opt = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    ggml_type ptype = GGML_TYPE_F32;
    bool master = false;
    bool round_nearest = false;
    float lr = 0.01f;
    int steps = 40;
    int threads = 1;
    uint32_t seed = 1;
    int q8_block = 32;
    // QAT layout: w0 and w1 stepped by `matrix_opt` (when not the context optimizer), plus a 1-D scale vector `s` (scales h of a LittleBit
    // linear) that always stays on the context optimizer. `matrix_lr` is the learning rate of the matrix rule.
    bool use_scale = false;
    ggml_opt_optimizer_type matrix_opt = GGML_OPT_OPTIMIZER_TYPE_COUNT;
    float matrix_lr = 7e-3f;
};

struct ckpt {                                   // what a checkpoint holds
    std::map<std::string, std::vector<uint8_t>> state;   // "param/key" -> raw bytes
    std::map<std::string, std::vector<uint8_t>> params;
    int64_t iter = 1;
};

struct result {
    std::vector<float> loss;
    std::map<std::string, std::vector<uint8_t>> params;
    size_t state_bytes = 0;
    ckpt snap;
};

static ggml_opt_optimizer_params pars_cb(void * ud) {
    const cfg * c = (const cfg *) ud;
    ggml_opt_optimizer_params p = ggml_opt_get_default_optimizer_params(nullptr);
    p.adamw.alpha = p.sgd.alpha = p.lion.alpha = p.adafactor.alpha = p.adamw8bit.alpha = p.adamw4bit.alpha = p.lion8bit.alpha = p.lion4bit.alpha = p.sgdm.alpha = c->lr;
    p.sgdm.momentum = 0.9f;
    p.meqmuon.alpha = p.normuon.alpha = p.resqadam.alpha = c->matrix_lr;
    p.resqadam.interval = 5;
    p.lion.beta2 = p.lion8bit.beta2 = p.lion4bit.beta2 = 0.99f;
    p.adamw.beta2 = p.adamw8bit.beta2 = p.adamw4bit.beta2 = 0.99f;
    return p;
}

static std::vector<uint8_t> get_raw(const ggml_tensor * t) { std::vector<uint8_t> v(ggml_nbytes(t)); ggml_backend_tensor_get(t, v.data(), 0, v.size()); return v; }

static float bf(uint16_t h) { uint32_t u = (uint32_t) h << 16; float f; memcpy(&f, &u, 4); return f; }

static void set_init(ggml_tensor * w, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.3f);
    std::vector<float> f(ggml_nelements(w));
    for (auto & x : f) x = nd(rng);
    std::vector<uint8_t> raw(ggml_nbytes(w));
    ggml_get_type_traits_cpu(w->type);
    if (w->type == GGML_TYPE_F32) memcpy(raw.data(), f.data(), raw.size());
    else if (w->type == GGML_TYPE_BF16) ggml_fp32_to_bf16_row(f.data(), (ggml_bf16_t *) raw.data(), f.size());
    else ggml_fp32_to_fp16_row(f.data(), (ggml_fp16_t *) raw.data(), f.size());
    ggml_backend_tensor_set(w, raw.data(), 0, raw.size());
}

// train `c.steps` steps on the fixed batches; `resume` restores a checkpoint first, `stop_at` > 0 records one after that many steps
static result train(ggml_backend_t be, const cfg & c, const ckpt * resume = nullptr, int first_step = 0) {
    ggml_backend_t be_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (ggml_backend_is_cpu(be)) ggml_backend_cpu_set_n_threads(be, c.threads);
    ggml_backend_cpu_set_n_threads(be_cpu, c.threads);
    std::vector<ggml_backend_t> backends = { be };
    if (be != be_cpu && !ggml_backend_is_cpu(be)) backends.push_back(be_cpu);
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends.data(), nullptr, (int) backends.size(), GGML_DEFAULT_GRAPH_SIZE, false, true);

    ggml_init_params ip = { 16 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_tensor * w0 = ggml_new_tensor_2d(ctx_w, c.ptype, N, N); ggml_set_name(w0, "w0");
    ggml_tensor * w1 = ggml_new_tensor_2d(ctx_w, c.ptype, N, N); ggml_set_name(w1, "w1");
    ggml_tensor * sv = c.use_scale ? ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, N) : nullptr;
    if (sv) ggml_set_name(sv, "s");
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, be);
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    set_init(w0, 1234); set_init(w1, 5678);
    if (sv) { std::vector<float> ones(N, 1.0f); ggml_backend_tensor_set(sv, ones.data(), 0, N*4); }

    std::vector<std::vector<float>> xs(c.steps + first_step), ys(c.steps + first_step);
    {
        std::mt19937 rng(99);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (size_t s = 0; s < xs.size(); ++s) {
            xs[s].resize(N * B); ys[s].resize(N * B);
            for (auto & x : xs[s]) x = nd(rng);
            for (int b = 0; b < B; ++b) for (int i = 0; i < N; ++i) ys[s][b * N + i] = std::sin(xs[s][b * N + i]) + 0.5f * xs[s][b * N + (i + 1) % N];
        }
    }
    result r;
    if (resume) {
        for (auto & kv : resume->params) {
            ggml_tensor * w = kv.first == "w0" ? w0 : (kv.first == "w1" ? w1 : sv);
            ggml_backend_tensor_set(w, kv.second.data(), 0, kv.second.size());
        }
    }
    const size_t ctx_size = GGML_DEFAULT_GRAPH_SIZE * ggml_tensor_overhead() + 3 * ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true);
    cfg cc = c;
    ggml_opt_params op = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR);
    op.get_opt_pars = pars_cb; op.get_opt_pars_ud = &cc;
    op.optimizer = c.opt;
    op.master_weights = c.master ? GGML_OPT_MASTER_FP32 : GGML_OPT_MASTER_NONE;
    op.sr_seed = c.seed; op.q8_block = c.q8_block; op.round_nearest = c.round_nearest;
    ggml_opt_context_t opt = ggml_opt_init(op);
    ggml_context * ctx_compute = nullptr; ggml_cgraph * gf = nullptr; ggml_tensor * inp = nullptr; ggml_tensor * out = nullptr;
    bool restored = resume == nullptr;
    for (int s = 0; s < c.steps; ++s) {
        if (!ctx_compute) {
            ctx_compute = ggml_init({ ctx_size, nullptr, true });
            inp = ggml_new_tensor_2d(ctx_compute, GGML_TYPE_F32, N, B); ggml_set_input(inp);
            ggml_set_param(w0); ggml_set_param(w1);
            if (sv) ggml_set_param(sv);
            if (c.matrix_opt != GGML_OPT_OPTIMIZER_TYPE_COUNT) { ggml_opt_set_param_optimizer(opt, w0, c.matrix_opt); ggml_opt_set_param_optimizer(opt, w1, c.matrix_opt); }
            ggml_tensor * h = ggml_tanh(ctx_compute, ggml_mul_mat(ctx_compute, w0, inp));
            if (sv) h = ggml_mul(ctx_compute, h, sv);
            out = ggml_mul_mat(ctx_compute, w1, h); ggml_set_output(out);
            gf = ggml_new_graph_custom(ctx_compute, GGML_DEFAULT_GRAPH_SIZE, true);
            ggml_build_forward_expand(gf, out);
            ggml_opt_set_reuse_graphs(opt, true);
        }
        ggml_opt_prepare_alloc(opt, ctx_compute, gf, inp, out);
        ggml_opt_alloc(opt, true);
        CHECK(!ggml_opt_alloc_failed(opt), "alloc");
        if (!restored) {   // the state exists once the graph is built
            const int n = ggml_opt_state_count(opt);
            for (int i = 0; i < n; ++i) {
                const ggml_tensor * p; const char * key; ggml_tensor * t;
                ggml_opt_state_get(opt, i, &p, &key, &t);
                auto it = resume->state.find(std::string(p->name) + "/" + key);
                CHECK(it != resume->state.end() && it->second.size() == ggml_nbytes(t), "checkpoint lacks %s/%s", p->name, key);
                if (it != resume->state.end()) ggml_backend_tensor_set(t, it->second.data(), 0, it->second.size());
            }
            ggml_opt_set_iter(opt, resume->iter);
            if (c.master) ggml_opt_master_loaded(opt);
            restored = true;
        }
        const int step = first_step + s;
        ggml_backend_tensor_set(ggml_opt_inputs(opt), xs[step].data(), 0, xs[step].size() * sizeof(float));
        ggml_backend_tensor_set(ggml_opt_labels(opt), ys[step].data(), 0, ys[step].size() * sizeof(float));
        ggml_opt_result_t res = ggml_opt_result_init();
        ggml_opt_eval(opt, res);
        CHECK(ggml_opt_last_compute_status(opt) == GGML_STATUS_SUCCESS, "compute");
        double loss = 0; ggml_opt_result_loss(res, &loss, nullptr); ggml_opt_result_free(res);
        r.loss.push_back((float) loss);
    }
    r.state_bytes = ggml_opt_state_bytes(opt);
    r.params["w0"] = get_raw(w0); r.params["w1"] = get_raw(w1);
    if (sv) r.params["s"] = get_raw(sv);
    r.snap.params = r.params;
    r.snap.iter = ggml_opt_get_iter(opt);
    for (int i = 0; i < ggml_opt_state_count(opt); ++i) {
        const ggml_tensor * p; const char * key; ggml_tensor * t;
        ggml_opt_state_get(opt, i, &p, &key, &t);
        r.snap.state[std::string(p->name) + "/" + key] = get_raw(t);
    }
    ggml_opt_free(opt);
    if (ctx_compute) ggml_free(ctx_compute);
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    ggml_backend_free(be_cpu);
    return r;
}

static const char * oname(ggml_opt_optimizer_type o) { return ggml_opt_optimizer_name(o); }

// bytes of state the docs promise for the two N x N parameters
static size_t expected_state(const cfg & c) {
    const size_t n = N * N, per_param_master = c.master && c.ptype != GGML_TYPE_F32 ? 4 * n : 0;
    size_t per = 0;
    switch (c.opt) {
        case GGML_OPT_OPTIMIZER_TYPE_ADAMW:     per = 8 * n; break;
        case GGML_OPT_OPTIMIZER_TYPE_SGD:       per = c.ptype == GGML_TYPE_F32 ? 0 : 4 * n; break;   // SGD on BF16 = momentum 0 through the SGDM state
        case GGML_OPT_OPTIMIZER_TYPE_SGDM:
        case GGML_OPT_OPTIMIZER_TYPE_LION:      per = 4 * n; break;
        case GGML_OPT_OPTIMIZER_TYPE_ADAFACTOR: per = 4 * (N + N + (N + 2)); break;
        case GGML_OPT_OPTIMIZER_TYPE_ADAMW8BIT: per = 2 * n + 8 * ((n + c.q8_block - 1) / c.q8_block); break;
        case GGML_OPT_OPTIMIZER_TYPE_ADAMW4BIT: per = n + 8 * ((n + c.q8_block - 1) / c.q8_block); break;
        case GGML_OPT_OPTIMIZER_TYPE_LION8BIT:  per = n + 4 * ((n + c.q8_block - 1) / c.q8_block); break;
        case GGML_OPT_OPTIMIZER_TYPE_LION4BIT:  per = n / 2 + 4 * ((n + c.q8_block - 1) / c.q8_block); break;
        default: break;
    }
    return 2 * (per + per_param_master);
}

int main() {
    ggml_backend_load_all();
    std::vector<std::pair<ggml_backend_t, std::string>> bes = { { ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr), "CPU" } };
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU && (!getenv("OPT_TEST_DEV") || strcmp(getenv("OPT_TEST_DEV"), ggml_backend_dev_name(d)) == 0)) {
            if (ggml_backend_t b = ggml_backend_dev_init(d, nullptr)) bes.push_back({ b, ggml_backend_dev_name(d) });
        }
    }
    struct oc { ggml_opt_optimizer_type o; float lr; };
    const oc opts[] = { { GGML_OPT_OPTIMIZER_TYPE_ADAMW, 0.01f }, { GGML_OPT_OPTIMIZER_TYPE_SGD, 0.05f }, { GGML_OPT_OPTIMIZER_TYPE_SGDM, 0.01f },
                        { GGML_OPT_OPTIMIZER_TYPE_LION, 0.003f }, { GGML_OPT_OPTIMIZER_TYPE_ADAFACTOR, 0.01f },
                        { GGML_OPT_OPTIMIZER_TYPE_ADAMW8BIT, 0.01f }, { GGML_OPT_OPTIMIZER_TYPE_ADAMW4BIT, 0.01f },
                        { GGML_OPT_OPTIMIZER_TYPE_LION8BIT, 0.003f }, { GGML_OPT_OPTIMIZER_TYPE_LION4BIT, 0.003f } };
    for (auto & [be, bname] : bes) {
        printf("backend %s\n", bname.c_str());
        for (const oc & o : opts) {
            cfg base; base.opt = o.o; base.lr = o.lr; base.steps = 80;
            result f32 = train(be, base);
            CHECK(f32.loss.back() < 0.6f * f32.loss.front(), "[%s] %s F32: loss %.4f -> %.4f does not fall", bname.c_str(), oname(o.o), f32.loss.front(), f32.loss.back());
            CHECK(f32.state_bytes == expected_state(base), "[%s] %s F32 state %zu B, expected %zu B", bname.c_str(), oname(o.o), f32.state_bytes, expected_state(base));
            printf("  %-9s F32           loss %.4f -> %.4f  state %6zu B\n", oname(o.o), f32.loss.front(), f32.loss.back(), f32.state_bytes);
            for (ggml_type t : { GGML_TYPE_BF16, GGML_TYPE_F16 }) {
                for (int master = 0; master < 2; ++master) {
                    cfg c = base; c.ptype = t; c.master = master;
                    result r = train(be, c);
                    // BF16 has 8 bits of mantissa: the end loss may differ from F32, but the run must train and stay in the same league
                    CHECK(r.loss.back() < 0.7f * r.loss.front(), "[%s] %s %s%s: loss %.4f -> %.4f does not fall", bname.c_str(), oname(o.o), ggml_type_name(t), master ? "+master" : "", r.loss.front(), r.loss.back());
                    CHECK(r.loss.back() < 1.6f * f32.loss.back() + 0.02f, "[%s] %s %s%s: end loss %.4f vs F32 %.4f", bname.c_str(), oname(o.o), ggml_type_name(t), master ? "+master" : "", r.loss.back(), f32.loss.back());
                    CHECK(r.state_bytes == expected_state(c), "[%s] %s %s%s state %zu B, expected %zu B", bname.c_str(), oname(o.o), ggml_type_name(t), master ? "+master" : "", r.state_bytes, expected_state(c));
                    printf("  %-9s %-4s%-8s  loss %.4f -> %.4f  state %6zu B\n", oname(o.o), ggml_type_name(t), master ? "+master" : "+SR", r.loss.front(), r.loss.back(), r.state_bytes);
                }
            }
            // DP ranks: identical inputs and seed -> identical bits, whatever the thread count
            {
                cfg c = base; c.ptype = GGML_TYPE_BF16; c.steps = 25;
                result a = train(be, c);
                c.threads = 4;
                result b = train(be, c);
                CHECK(a.params == b.params, "[%s] %s: two ranks (1 vs 4 threads) diverged", bname.c_str(), oname(o.o));
                CHECK(a.loss == b.loss, "[%s] %s: two ranks have different losses", bname.c_str(), oname(o.o));
                cfg d = c; d.seed = 2; d.threads = 1;
                CHECK(train(be, d).params != a.params, "[%s] %s: the seed does not reach the rounding", bname.c_str(), oname(o.o));
            }
            // checkpoint: 12 steps, save, restore into a fresh context, 12 more == 24 uninterrupted
            for (int master = 0; master < 2; ++master) {
                cfg full = base; full.ptype = GGML_TYPE_BF16; full.master = master; full.steps = 24;
                cfg half = full; half.steps = 12;
                result whole = train(be, full);
                result first = train(be, half);
                result rest  = train(be, half, &first.snap, 12);
                CHECK(rest.params == whole.params, "[%s] %s bf16%s: stop / restart differs from the uninterrupted run", bname.c_str(), oname(o.o), master ? "+master" : "");
                CHECK(rest.snap.state == whole.snap.state, "[%s] %s bf16%s: the state after the restart differs", bname.c_str(), oname(o.o), master ? "+master" : "");
                CHECK(rest.snap.iter == whole.snap.iter, "[%s] %s: step counter %lld vs %lld", bname.c_str(), oname(o.o), (long long) rest.snap.iter, (long long) whole.snap.iter);
            }
        }
        // updates far below one ulp: round to nearest never moves a bf16 weight, stochastic rounding does
        for (ggml_opt_optimizer_type ot : { GGML_OPT_OPTIMIZER_TYPE_LION, GGML_OPT_OPTIMIZER_TYPE_SGDM, GGML_OPT_OPTIMIZER_TYPE_ADAMW }) {
            cfg c; c.opt = ot; c.ptype = GGML_TYPE_BF16; c.steps = 300; c.lr = ot == GGML_OPT_OPTIMIZER_TYPE_SGDM ? 1e-4f : 5e-5f;   // bf16 ulp at 0.3 is 2e-3
            result sr = train(be, c);
            c.round_nearest = true;
            result rn = train(be, c);
            cfg c0 = c; c0.steps = 0;
            result init = train(be, c0);
            c.ptype = GGML_TYPE_F32; c.round_nearest = false;
            result ref = train(be, c);
            // displacement of the weights from their (bf16) start
            auto vals = [](const result & r, ggml_type t) {
                std::vector<float> v;
                for (const char * k : { "w0", "w1" }) {
                    const auto & raw = r.params.at(k);
                    if (t == GGML_TYPE_F32) { const float * f = (const float *) raw.data(); v.insert(v.end(), f, f + raw.size()/4); }
                    else for (size_t i = 0; i < raw.size()/2; ++i) v.push_back(bf(((const uint16_t *) raw.data())[i]));
                }
                return v;
            };
            const std::vector<float> v0 = vals(init, GGML_TYPE_BF16), vs = vals(sr, GGML_TYPE_BF16), vr = vals(rn, GGML_TYPE_BF16), vf = vals(ref, GGML_TYPE_F32);
            double dot = 0, n_sr = 0, n_f = 0, n_rn = 0;
            for (size_t i = 0; i < v0.size(); ++i) {
                const double ds = vs[i] - v0[i], df = vf[i] - v0[i], dr = vr[i] - v0[i];
                dot += ds*df; n_sr += ds*ds; n_f += df*df; n_rn += dr*dr;
            }
            const double cosv = dot/std::sqrt(n_sr*n_f), ratio = std::sqrt(n_sr/n_f);
            printf("  tiny updates %-7s: |dW| F32 %.4f  bf16+SR %.4f (cos %.3f)  bf16+RN %.4f\n", oname(ot), std::sqrt(n_f), std::sqrt(n_sr), cosv, std::sqrt(n_rn));
            CHECK(std::sqrt(n_f) > 0.02, "[%s] %s: test setup, the F32 run barely moves (%.4f)", bname.c_str(), oname(ot), std::sqrt(n_f));
            // (weights near zero have a finer ulp and do move; the bulk of the weights, at 0.3, cannot)
            CHECK(std::sqrt(n_rn) < 0.3*std::sqrt(n_f), "[%s] %s: round-to-nearest should be mostly stuck (|dW| %.5f vs F32 %.5f)", bname.c_str(), oname(ot), std::sqrt(n_rn), std::sqrt(n_f));
            CHECK(std::sqrt(n_sr) > 2*std::sqrt(n_rn), "[%s] %s: stochastic rounding must move far more than round-to-nearest", bname.c_str(), oname(ot));
            CHECK(cosv > 0.7 && ratio > 0.6 && ratio < 1.8, "[%s] %s: stochastic rounding should follow the F32 trajectory (cos %.3f, norm ratio %.3f)", bname.c_str(), oname(ot), cosv, ratio);
        }
    }
    // QAT layout: the 2-D latents on a matrix rule, a 1-D scale vector on AdamW, in one context
    for (auto & [be, bname] : bes) {
        for (ggml_opt_optimizer_type mo : { GGML_OPT_OPTIMIZER_TYPE_MEQMUON, GGML_OPT_OPTIMIZER_TYPE_NORMUON, GGML_OPT_OPTIMIZER_TYPE_RESQADAM }) {
            cfg c; c.opt = GGML_OPT_OPTIMIZER_TYPE_ADAMW; c.matrix_opt = mo; c.use_scale = true; c.lr = 0.01f; c.matrix_lr = 7e-3f; c.steps = 80;
            result r = train(be, c);
            CHECK(r.loss.back() < 0.7f * r.loss.front(), "[%s] mixed adamw + %s: loss %.4f -> %.4f does not fall", bname.c_str(), oname(mo), r.loss.front(), r.loss.back());
            // state: AdamW on the 1-D scale (8 B/param, the legacy F32 path), and matrix rule on each N x N latent
            size_t per_mat = 4*N*N;
            if (mo == GGML_OPT_OPTIMIZER_TYPE_NORMUON) per_mat = 4*N*N + 4*N;
            if (mo == GGML_OPT_OPTIMIZER_TYPE_RESQADAM) {
                const size_t rk = std::min<size_t>(32, N);   // default resqadam_rank = 32 clamped to N
                per_mat = 2*N*N + 4*(N*rk + N*rk + 2*rk*rk);
            }
            const size_t want = 8*N + 2*per_mat;
            CHECK(r.state_bytes == want, "[%s] mixed %s: state %zu B, expected %zu B", bname.c_str(), oname(mo), r.state_bytes, want);
            // the matrices really are on the matrix rule: the state keys say so
            const std::string mkey = mo == GGML_OPT_OPTIMIZER_TYPE_RESQADAM ? "/m_bf16" : "/momentum";
            bool saw_mom = false, saw_m = false;
            for (auto & kv : r.snap.state) {
                if (kv.first.size() > mkey.size() && kv.first.compare(kv.first.size() - mkey.size(), mkey.size(), mkey) == 0) saw_mom = true;
                if (kv.first == "s/m") saw_m = true;
            }
            CHECK(saw_mom && saw_m, "[%s] mixed %s: expected %s state on the latents and AdamW m on the scale", bname.c_str(), oname(mo), mkey.c_str());
            printf("  mixed adamw+%-8s loss %.4f -> %.4f  state %zu B\n", oname(mo), r.loss.front(), r.loss.back(), r.state_bytes);
            // checkpoint round trip: 12 + 12 == 24, F32 parameters, bit exact
            cfg full = c; full.steps = 24; cfg half = c; half.steps = 12;
            result whole = train(be, full), first = train(be, half), rest = train(be, half, &first.snap, 12);
            CHECK(rest.params == whole.params, "[%s] mixed %s: stop / restart differs from the uninterrupted run", bname.c_str(), oname(mo));
            CHECK(rest.snap.state == whole.snap.state, "[%s] mixed %s: the state after the restart differs", bname.c_str(), oname(mo));
            // one thread vs four: bit-identical (data parallel ranks)
            cfg t4 = c; t4.steps = 12; t4.threads = 4; cfg t1 = c; t1.steps = 12;
            CHECK(train(be, t4).params == train(be, t1).params, "[%s] mixed %s: 1 vs 4 threads differ", bname.c_str(), oname(mo));
            // the matrix rule is what moves the latents: a zero matrix learning rate leaves them untouched, the scale still trains
            cfg z = c; z.matrix_lr = 1e-30f; z.steps = 10;
            result rz = train(be, z), r0 = [&] { cfg c0 = z; c0.steps = 0; return train(be, c0); }();
            CHECK(rz.params.at("w0") == r0.params.at("w0") && rz.params.at("w1") == r0.params.at("w1"), "[%s] mixed %s: latents moved at matrix lr 0", bname.c_str(), oname(mo));
            CHECK(rz.params.at("s") != r0.params.at("s"), "[%s] mixed %s: the AdamW scale did not train", bname.c_str(), oname(mo));
        }
    }
    for (auto & [be, n] : bes) ggml_backend_free(be);
    if (g_fail) { printf("test-opt-optimizers: %d FAILED\n", g_fail); return 1; }
    printf("test-opt-optimizers: OK\n");
    return 0;
}
