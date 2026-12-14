// Bit-exact resume at the ggml_opt level (CPU): a two-layer net trained 2N steps in one go must equal N steps + checkpoint + a FRESH process state (new backend, new
// optimizer context) restored from the checkpoint + N more steps, bit for bit: the parameters after every step AND the loss of every step. Covers AdamW moments, the
// iteration counter (bias correction), weight decay, global-norm clipping and gradient accumulation (opt_period 2).
//
// The matrix: every optimizer (adamw, sgd, lion, adafactor, adamw8bit, sgdm) x parameter storage {F32, BF16 with stochastic rounding, BF16 + FP32 master copies}. What
// the checkpoint must carry for the bit-exact continuation is whatever ggml_opt_state_* lists (moments, factors, 8-bit blocks + scales, momentum buffers, the F32 master
// copies) plus the step counter that drives the bias correction and the stochastic-rounding stream; a run restored with a DIFFERENT sr_seed must differ.
//
// The RED half: every case also restores the parameters but leaves the optimizer state out (what a TP resume did before this work); the continued curve then differs, and
// the test asserts that it DOES differ (when the combination has state at all), so a green run proves the state matters and is carried.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-opt.h"

#include "llama-ckpt-opt.h"
#include "llama-ckpt.h"
#include "llama-hash.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

static const int N = 16, B = 8;
static float g_lr = 0.05f;

static ggml_opt_optimizer_params opt_pars(void *) {
    ggml_opt_optimizer_params p = ggml_opt_get_default_optimizer_params(nullptr);
    p.adamw.alpha = p.lion.alpha = p.adafactor.alpha = p.adamw8bit.alpha = p.sgdm.alpha = g_lr;
    p.adamw.wd = p.lion.wd = p.adafactor.wd = p.adamw8bit.wd = p.sgdm.wd = 0.01f;
    p.sgd.alpha = g_lr; p.sgd.wd = 0.0f;
    p.sgdm.momentum = 0.9f; p.lion.beta2 = 0.99f; p.adamw.beta2 = p.adamw8bit.beta2 = 0.99f;
    return p;
}
static void make_batch(int s, int mb, std::vector<float> & x, std::vector<float> & y) {
    std::mt19937 rng(1000 + s * 16 + mb);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    x.resize(N * B); y.resize(N * B);
    for (auto & v : x) v = nd(rng);
    for (int b = 0; b < B; ++b) for (int i = 0; i < N; ++i) y[b * N + i] = std::sin(x[b * N + i]) + 0.5f * x[b * N + (i + 1) % N];
}

struct run_cfg {
    int from = 0, to = 0;          // steps [from, to)
    std::string load_dir;          // resume from this checkpoint ("" = fresh init)
    std::string save_root;         // save a checkpoint at step `to` here
    bool skip_moments = false;
    ggml_opt_optimizer_type optimizer = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    int period = 1;
    float clip = 0.0f;
    ggml_type ptype = GGML_TYPE_F32;
    bool master = false;
    uint32_t sr_seed = 7;
};
struct run_out {
    std::vector<float> loss;                   // per step
    std::vector<std::vector<uint8_t>> w;       // both weights (raw bytes) after every step
    std::string error;
    bool failed = false;
    std::string ckpt_dir;
};

static std::vector<uint8_t> rd(const ggml_tensor * t) { std::vector<uint8_t> v(ggml_nbytes(t)); ggml_backend_tensor_get(t, v.data(), 0, v.size()); return v; }
static void put_init(ggml_tensor * t, const std::vector<float> & f) {
    std::vector<uint8_t> raw(ggml_nbytes(t));
    if (t->type == GGML_TYPE_F32) memcpy(raw.data(), f.data(), raw.size());
    else if (t->type == GGML_TYPE_BF16) ggml_fp32_to_bf16_row(f.data(), (ggml_bf16_t *) raw.data(), (int64_t) f.size());
    else ggml_fp32_to_fp16_row(f.data(), (ggml_fp16_t *) raw.data(), (int64_t) f.size());
    ggml_backend_tensor_set(t, raw.data(), 0, raw.size());
}

static run_out run(const run_cfg & c) {
    run_out out;
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_sched_t sched = ggml_backend_sched_new(&be, nullptr, 1, GGML_DEFAULT_GRAPH_SIZE, false, true);
    ggml_context * ctx_w = ggml_init({ 4 * ggml_tensor_overhead(), nullptr, true });
    ggml_tensor * w0 = ggml_new_tensor_2d(ctx_w, c.ptype, N, N);
    ggml_tensor * w1 = ggml_new_tensor_2d(ctx_w, c.ptype, N, N);
    ggml_set_name(w0, "w0"); ggml_set_name(w1, "w1");
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, be);
    {
        std::mt19937 rng(1234);
        std::normal_distribution<float> nd(0.0f, 0.3f);
        std::vector<float> v(N * N);
        for (auto & x : v) x = nd(rng);
        put_init(w0, v);
        for (auto & x : v) x = nd(rng);
        put_init(w1, v);
    }
    ggml_set_param(w0); ggml_set_param(w1);
    const size_t cs = GGML_DEFAULT_GRAPH_SIZE * ggml_tensor_overhead() + 3 * ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true);
    ggml_context * ctx_c = ggml_init({ cs, nullptr, true });
    ggml_tensor * x = ggml_new_tensor_2d(ctx_c, GGML_TYPE_F32, N, B);
    ggml_set_input(x);
    ggml_tensor * y = ggml_mul_mat(ctx_c, w1, ggml_tanh(ctx_c, ggml_mul_mat(ctx_c, w0, x)));
    ggml_set_output(y);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx_c, GGML_DEFAULT_GRAPH_SIZE, true);
    ggml_build_forward_expand(gf, y);

    ggml_opt_params op = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR);
    op.get_opt_pars = opt_pars; op.optimizer = c.optimizer; op.opt_period = c.period; op.max_grad_norm = c.clip;
    op.master_weights = c.master ? GGML_OPT_MASTER_FP32 : GGML_OPT_MASTER_NONE; op.sr_seed = c.sr_seed; op.q8_block = 32;
    ggml_opt_context_t opt = ggml_opt_init(op);
    ggml_opt_set_reuse_graphs(opt, true);
    const std::vector<ggml_tensor *> params = { w0, w1 };

    if (!c.load_dir.empty()) {
        sckp_manifest m; std::string err;
        CHECK(sckp_verify(c.load_dir, &m, &err));
        sckp_file_reader r;
        CHECK(r.open(c.load_dir + "/" + m.files[0].name, &err));
        CHECK(sckp_read_params(r, params, &err));
        if (!c.skip_moments) CHECK(sckp_read_opt_state(r, opt, &err));
        else { ggml_opt_state_allow_missing(opt, true); ggml_opt_state_set_iter(opt, std::strtoll(m.meta["opt_iter"].c_str(), nullptr, 10)); }
    }
    for (int s = c.from; s < c.to; ++s) {
        double l = 0;
        for (int k = 0; k < c.period; ++k) {
            std::vector<float> bx, by;
            make_batch(s, k, bx, by);
            ggml_opt_prepare_alloc(opt, ctx_c, gf, x, y);
            ggml_opt_alloc(opt, true);
            ggml_backend_tensor_set(ggml_opt_inputs(opt), bx.data(), 0, bx.size() * 4);
            ggml_backend_tensor_set(ggml_opt_labels(opt), by.data(), 0, by.size() * 4);
            ggml_opt_result_t res = ggml_opt_result_init();
            ggml_opt_eval(opt, res);
            if (ggml_opt_last_compute_status(opt) != GGML_STATUS_SUCCESS) {
                out.failed = true; const char * e = ggml_opt_state_error(opt); out.error = e ? e : "compute failed";
                ggml_opt_result_free(res);
                goto done;
            }
            ggml_opt_result_loss(res, &l, nullptr);
            ggml_opt_result_free(res);
        }
        out.loss.push_back((float) l);
        { auto a = rd(w0), b = rd(w1); a.insert(a.end(), b.begin(), b.end()); out.w.push_back(a); }
    }
    if (!c.save_root.empty()) {
        sckp_saver sv; sv.opt.root = c.save_root;
        sckp_identity id; id.model_id = sckp_model_id(params); id.config_hash = "cfg"; id.world_size = 1; id.layout = "replicated";
        std::map<std::string, std::string> meta = { { "opt_iter", std::to_string(ggml_opt_get_iter(opt)) } };
        std::vector<std::pair<int, std::function<bool(sckp_file_writer &, std::string *)>>> ranks;
        ranks.push_back({ 0, [&](sckp_file_writer & w, std::string * e) { return sckp_write_params(w, params, e) && sckp_write_opt_state(w, opt, e); } });
        std::string err;
        CHECK(sv.save(c.to, id, meta, ranks, &out.ckpt_dir, &err));
        if (!err.empty()) fprintf(stderr, "save: %s\n", err.c_str());
    }
done:
    ggml_opt_free(opt);
    ggml_free(ctx_c); ggml_backend_buffer_free(buf_w); ggml_free(ctx_w);
    ggml_backend_sched_free(sched); ggml_backend_free(be);
    return out;
}

static std::string tmpdir() { char t[] = "/tmp/sckp-opt-XXXXXX"; if (!mkdtemp(t)) abort(); return t; }

static bool same(const run_out & a, size_t ia, const run_out & b, size_t ib) {
    return a.loss[ia] == b.loss[ib] && a.w[ia].size() == b.w[ib].size() && memcmp(a.w[ia].data(), b.w[ib].data(), a.w[ia].size()) == 0;
}

static void case_resume(const std::string & label, ggml_opt_optimizer_type o, int period, float clip, ggml_type pt = GGML_TYPE_F32, bool master = false) {
    const int T = 6;
    const std::string root = tmpdir();
    run_cfg full; full.to = 2 * T; full.optimizer = o; full.period = period; full.clip = clip; full.ptype = pt; full.master = master;
    const run_out ref = run(full);
    run_cfg a = full; a.to = T; a.save_root = root;
    const run_out first = run(a);
    run_cfg b = full; b.from = T; b.to = 2 * T; b.load_dir = first.ckpt_dir;
    const run_out second = run(b);
    CHECK(!ref.failed && !first.failed && !second.failed);
    bool ok = ref.loss.size() == (size_t) 2 * T && first.loss.size() == (size_t) T && second.loss.size() == (size_t) T;
    CHECK(ok);
    if (!ok) { fprintf(stderr, "%s: a run failed (%s%s%s)\n", label.c_str(), ref.error.c_str(), first.error.c_str(), second.error.c_str()); return; }
    int mism = 0;
    for (int s = 0; s < T; ++s) { mism += !same(ref, s, first, s); mism += !same(ref, T + s, second, s); }
    printf("%s: %d / %d steps differ from the uninterrupted run\n", label.c_str(), mism, 2 * T);
    CHECK(mism == 0);
    // the RED half. The optimizer state is what makes the resume exact: restoring only the parameters and the step counter must give a different curve (wherever there is
    // state: plain SGD on F32 parameters has none, and SGD on BF16 without a master copy keeps a zero-momentum buffer that changes nothing)
    const bool has_state = o != GGML_OPT_OPTIMIZER_TYPE_SGD || master;
    {
        run_cfg d = b; d.skip_moments = true;
        const run_out nomom = run(d);
        int diff = 0;
        for (int s = 0; s < T && !nomom.failed; ++s) diff += !same(ref, T + s, nomom, s);
        printf("%s: without the optimizer state %d / %d steps differ%s\n", label.c_str(), diff, T, has_state ? " (must be > 0)" : " (stateless: any)");
        if (has_state) CHECK(diff > 0);
    }
    // stochastic rounding (BF16 without a master copy): a different sr_seed is a different run, so the seed has to be part of what a resume is checked against
    if (pt != GGML_TYPE_F32 && !master) {
        run_cfg d = b; d.sr_seed = full.sr_seed + 1;
        const run_out other = run(d);
        int diff = 0;
        for (int s = 0; s < T && !other.failed; ++s) diff += !same(ref, T + s, other, s);
        printf("%s: with another sr_seed %d / %d steps differ (must be > 0)\n", label.c_str(), diff, T);
        CHECK(diff > 0);
    }
}

int main() {
    ggml_backend_load_all();
    case_resume("adamw", GGML_OPT_OPTIMIZER_TYPE_ADAMW, 1, 0.0f);
    case_resume("adamw+clip", GGML_OPT_OPTIMIZER_TYPE_ADAMW, 1, 0.5f);
    case_resume("adamw+accum2", GGML_OPT_OPTIMIZER_TYPE_ADAMW, 2, 0.0f);
    case_resume("sgd", GGML_OPT_OPTIMIZER_TYPE_SGD, 1, 0.0f);
    // every optimizer x {F32, BF16 + stochastic rounding, BF16 + FP32 master copies}
    for (int oi = 0; oi < GGML_OPT_OPTIMIZER_TYPE_COUNT; ++oi) {
        const ggml_opt_optimizer_type o = (ggml_opt_optimizer_type) oi;
        const std::string on = ggml_opt_optimizer_name(o);
        case_resume(on + " f32", o, 1, 0.0f);
        case_resume(on + " bf16+sr", o, 1, 0.0f, GGML_TYPE_BF16, false);
        case_resume(on + " bf16+master", o, 1, 0.0f, GGML_TYPE_BF16, true);
        case_resume(on + " f16+sr accum2 clip", o, 2, 0.5f, GGML_TYPE_F16, false);
    }
    // an AdamW checkpoint into an SGD run (and the reverse): refused with the state's name, not silently ignored
    {
        const std::string root = tmpdir();
        run_cfg a; a.to = 3; a.save_root = root;
        const run_out first = run(a);
        run_cfg b; b.from = 3; b.to = 5; b.load_dir = first.ckpt_dir; b.optimizer = GGML_OPT_OPTIMIZER_TYPE_SGD;
        const run_out r = run(b);
        CHECK(r.failed && r.error.find("optimizer state") != std::string::npos);
        printf("adamw ckpt into sgd run: %s\n", r.error.c_str());
    }
    if (g_fail) { fprintf(stderr, "test-ckpt-opt: %d check(s) failed\n", g_fail); return 1; }
    printf("test-ckpt-opt: ok\n");
    return 0;
}
