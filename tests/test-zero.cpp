// ZeRO sharding (stage 1: optimizer state sharded; stage 2: the gradient too; stage 3: the parameters too) over forked loopback ranks, CPU.
//
// (0) the matrix: {adamw, lion, adamw8bit, adafactor (with a 3-D tensor), sgd, sgdm} x {f32, bf16 + stochastic rounding, bf16 + fp32 master} x
//     2, 3, 4 ranks x stages 1, 2, 3: equal to plain data parallelism (f32: 2e-5; bf16: a few elements flip one rounding unit), ranks
//     bit-identical; the stochastic-rounding draws of a shard equal those of the whole tensor (op level, bit for bit); full and sharded
//     checkpoints of every optimizer (and across stages) resume exactly; rank death; mutants (a cut through a quantization block, through an
//     Adafactor matrix, a wrong rounding element index) are caught.
// (1) partition math: ggml_opt_zero_bounds / ggml_opt_zero_layout on odd sizes, tiny tensors, a 3-D tensor, a tied tensor.
// (2) 2-, 3- and 4-rank runs with AdamW, gradient accumulation and global-norm clipping: the parameters after every step agree with the NON-sharded
//     data-parallel run and with one process on the combined batch (F32 rounding), the ranks are bit-identical, and the global norm equals the
//     unsharded one (the all-reduce of shard norms).
// (3) optimizer-state checkpoints: a full state resumes into the same and into another world size and continues the same trajectory; a sharded
//     state resumes into the same world size and is refused into another.
// (4) a rank that dies mid-run makes every other rank exit non-zero (no hang).
// (5) mutation hooks (env ZERO_TEST_MUTATE, read by the test's own reduce wrapper and by the library's offset/gather paths) must be caught by (2).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-opt.h"

#include "../ggml/src/ggml-opt-step.h"
#include "llama-collective.h"
#include "llama-dp.h"
#include "llama-tp.h"

#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <functional>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int g_fail = 0;
#define EXPECT(c, ...) do { if (!(c)) { printf("  FAIL: "); printf(__VA_ARGS__); printf("\n"); g_fail++; } } while (0)

// ---------------------------------------------------------------------------------------------------------------------------------------------
// (1) partition math
static void test_partition() {
    printf("(1) partition math\n");
    for (int64_t total : { 0LL, 1LL, 2LL, 7LL, 97LL, 1000003LL }) {
        for (int world = 1; world <= 4; ++world) {
            std::vector<int64_t> b(world + 1);
            ggml_opt_zero_bounds(total, world, b.data());
            bool ok = b[0] == 0 && b[world] == total;
            int64_t mn = INT64_MAX, mx = 0;
            for (int r = 0; r < world; ++r) {
                ok = ok && b[r] <= b[r + 1];
                mn = std::min(mn, b[r + 1] - b[r]);
                mx = std::max(mx, b[r + 1] - b[r]);
            }
            EXPECT(ok, "bounds(total %lld, world %d) is not a partition", (long long) total, world);
            EXPECT(mx - mn <= 1, "bounds(total %lld, world %d) unbalanced (%lld..%lld)", (long long) total, world, (long long) mn, (long long) mx);
        }
    }
    {
        // a scalar, a short vector, a 2x3x5 (3-D) stack, an odd tensor, and a tied copy of the 3-D stack (adds no elements, starts where its target starts)
        const int64_t numel[] = { 1, 3, 2 * 3 * 5, 7, 2 * 3 * 5 };
        const int     alias[] = { -1, -1, -1, -1, 2 };
        int64_t off[6] = {};
        ggml_opt_zero_layout(numel, alias, 5, off);
        EXPECT(off[0] == 0 && off[1] == 1 && off[2] == 4 && off[3] == 34, "layout offsets %lld %lld %lld", (long long) off[1], (long long) off[2], (long long) off[3]);
        EXPECT(off[4] == off[2], "the tied tensor does not start where its target starts (%lld vs %lld)", (long long) off[4], (long long) off[2]);
        EXPECT(off[5] == 41, "the tied tensor added elements (total %lld, expected 41)", (long long) off[5]);
    }
    printf("  ok\n");
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// the network: W1 [IN,H] (odd count), b1 [H], W2 [H,OUT], E a 3-D [2,3,OUT] stack that enters the loss through a scalar, so every parameter has a gradient
static int IN = 5, H = 7, OUT = 3, B = 4;   // the benchmark mode (--bench) makes them large; the matrix uses bigger ones than the legacy tests
static const int STEPS = 6, ACC = 2;
static float g_lr = 0.02f;
static const float LR = 0.02f;
static int g_q8 = 32;

static ggml_opt_optimizer_params opt_pars(void *) {
    ggml_opt_optimizer_params p = ggml_opt_get_default_optimizer_params(nullptr);
    p.adamw.alpha = g_lr; p.adamw.wd = 0.01f;
    p.sgd.alpha   = g_lr; p.sgd.wd   = 0.0f;
    p.adamw8bit.alpha = g_lr; p.adamw8bit.wd = 0.01f;
    p.lion.alpha = g_lr; p.lion.wd = 0.01f; p.lion.beta2 = 0.99f;
    p.adafactor.alpha = g_lr; p.adafactor.wd = 0.01f;
    p.sgdm.alpha = g_lr; p.sgdm.wd = 0.0f; p.sgdm.momentum = 0.9f;
    return p;
}

// micro-batch `mb` of the k-th accumulation micro-step (deterministic)
static void make_batch(int k, int mb, std::vector<float> & x, std::vector<float> & y) {
    std::mt19937 rng(777 + k * 31 + mb);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    x.resize(IN * B);
    y.resize(OUT * B);
    for (auto & v : x) v = nd(rng);
    for (auto & v : y) v = nd(rng) * 0.5f;
}

static int DEPTH = 0;   // extra square [H,H] layers between W1 and W2 (the memory tests use a deep stack: stage 3 keeps one layer's gathered weights, not the whole model's)

struct net {
    ggml_context * ctx_w = nullptr;
    ggml_tensor *W1 = nullptr, *b1 = nullptr, *W2 = nullptr, *E = nullptr;
    std::vector<ggml_tensor *> L;
    std::vector<ggml_tensor *> all() const { std::vector<ggml_tensor *> v = { W1, b1, W2, E }; v.insert(v.end(), L.begin(), L.end()); return v; }
};

static void put_f32(ggml_tensor * t, const std::vector<float> & v) {
    if (t->type == GGML_TYPE_F32) { ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4); return; }
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_get_type_traits(t->type)->from_float_ref(v.data(), raw.data(), (int64_t) v.size());
    ggml_backend_tensor_set(t, raw.data(), 0, raw.size());
}
static std::vector<float> get_f32(const ggml_tensor * t) {
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    std::vector<float> v((size_t) ggml_nelements(t));
    if (t->type == GGML_TYPE_F32) { memcpy(v.data(), raw.data(), raw.size()); return v; }
    ggml_get_type_traits(t->type)->to_float(raw.data(), v.data(), (int64_t) v.size());
    return v;
}

static void build_weights(ggml_backend_t be, ggml_type pt, net & n, ggml_backend_buffer_t & bufw) {
    ggml_init_params ip = { (8 + DEPTH) * ggml_tensor_overhead(), nullptr, true };
    n.ctx_w = ggml_init(ip);
    n.W1 = ggml_new_tensor_2d(n.ctx_w, pt, IN, H);
    n.b1 = ggml_new_tensor_1d(n.ctx_w, pt, H);
    n.W2 = ggml_new_tensor_2d(n.ctx_w, pt, H, OUT);
    n.E  = ggml_new_tensor_3d(n.ctx_w, pt, 2, 3, OUT);
    ggml_set_name(n.W1, "W1"); ggml_set_name(n.b1, "b1"); ggml_set_name(n.W2, "W2"); ggml_set_name(n.E, "E");
    for (int k = 0; k < DEPTH; ++k) {
        n.L.push_back(ggml_new_tensor_2d(n.ctx_w, pt, H, H));
        ggml_set_name(n.L.back(), ("L" + std::to_string(k)).c_str());
    }
    bufw = ggml_backend_alloc_ctx_tensors(n.ctx_w, be);
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 0.3f);
    for (ggml_tensor * t : n.all()) {
        std::vector<float> v(ggml_nelements(t));
        for (auto & z : v) z = nd(rng);
        put_f32(t, v);
    }
}

// `use` maps a weight to the tensor the graph reads (identity, or the stage-3 gather node); the weights are made trainable by the caller
static void build_graph(const net & n, const std::function<ggml_tensor *(ggml_context *, ggml_tensor *)> & use, ggml_context *& ctx_c, ggml_cgraph *& gf, ggml_tensor *& x, ggml_tensor *& y) {
    ctx_c = ggml_init({ 512 * ggml_tensor_overhead() + 4 * ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true), nullptr, true });
    auto F = [&](ggml_tensor * t) { return t->type == GGML_TYPE_F32 ? t : ggml_cast(ctx_c, t, GGML_TYPE_F32); };
    x = ggml_new_tensor_2d(ctx_c, GGML_TYPE_F32, IN, B);
    ggml_set_input(x);
    ggml_tensor * W1 = use(ctx_c, n.W1), * b1 = use(ctx_c, n.b1), * W2 = use(ctx_c, n.W2), * E = use(ctx_c, n.E);
    ggml_tensor * bb = ggml_repeat(ctx_c, F(b1), ggml_new_tensor_2d(ctx_c, GGML_TYPE_F32, H, B));
    ggml_tensor * h  = ggml_tanh(ctx_c, ggml_add(ctx_c, ggml_mul_mat(ctx_c, W1, x), bb));   // [H, B]
    for (ggml_tensor * l : n.L) h = ggml_add(ctx_c, h, ggml_tanh(ctx_c, ggml_mul_mat(ctx_c, use(ctx_c, l), h)));   // residual layers (DEPTH)
    ggml_tensor * o  = ggml_mul_mat(ctx_c, W2, h);                                           // [OUT, B]
    ggml_tensor * es = ggml_sum(ctx_c, ggml_sqr(ctx_c, F(E)));                               // scalar over the 3-D stack
    o = ggml_add(ctx_c, o, ggml_repeat(ctx_c, ggml_scale(ctx_c, es, 1e-2f), o));
    y = o;   // the network output; the optimizer adds the labels and the loss
    ggml_set_output(o);
    gf = ggml_new_graph_custom(ctx_c, GGML_DEFAULT_GRAPH_SIZE, true);
    ggml_build_forward_expand(gf, o);
}

static std::vector<float> read_params(const net & n) {
    std::vector<float> v;
    for (ggml_tensor * t : n.all()) {
        std::vector<float> a = get_f32(t);
        v.insert(v.end(), a.begin(), a.end());
    }
    return v;
}

enum zmode { PLAIN_DP = 0, ZERO1 = 1, ZERO2 = 2, ZERO3 = 3 };

struct run_opts {
    zmode mode = PLAIN_DP;
    float clip = 0.0f;
    bool sgd = false;
    ggml_opt_optimizer_type opt = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    ggml_type ptype = GGML_TYPE_F32;
    bool master = false;                    // fp32 master copy of the bf16 parameters
    uint32_t seed = 12345;                  // stochastic-rounding seed
    const char * save_state = nullptr;      // after the run: write the optimizer state
    bool sharded_save = false;
    const char * load_state = nullptr;      // before the run: load it (the weights next to it too)
    bool skip_state = false;                // control: load the weights only, not the optimizer state
    int  start_step = 0;                    // the first step index (resume continues the batches)
    int  n_steps = STEPS;
    int  die_rank = -1, die_step = -1;      // fault injection: the rank exits
    int  mutate = 0;                        // 1 wrong shard offset, 2 skipped all-gather, 3 double-counted norm (the RED half: the checks must catch them)
    int  lib_mutate = 0;                    // library hooks: 1 cut through a quantization block, 2 through an Adafactor matrix, 3 wrong rounding element index
    int  window = 0;                        // collective window in floats (0 = default); small values exercise many windows
};

// mutated collectives: the real ones with one deliberate defect
static int g_mutate = 0;
// COLL_TOPOLOGY=star|ring|tree: the ZeRO collectives (reduce-scatter, all-gather, norm all-sum) go through the collective group built on the dp communicator
static collective_group * g_coll = nullptr;
static llama_dp *    g_coll_dp = nullptr;
static bool coll_post_step(struct ggml_tensor * const * p, int n, void *) { return llama_dp_post_step(p, n, g_coll_dp); }
static bool mut_reduce_scatter(const float * in, int64_t g0, int64_t n, const int64_t * b, float * out, void * ud) {
    auto * dp = (llama_dp *) ud;
    if (!llama_dp_zero_reduce_scatter(in, g0, n, b, out, ud)) return false;
    if (g_mutate == 1) {   // the owned slice is delivered one element late: a wrong shard offset
        const int64_t a = std::max(b[dp->cfg.rank], g0), e = std::min(b[dp->cfg.rank + 1], g0 + n);
        for (int64_t k = 0; k + 1 < e - a; ++k) out[k] = out[k + 1];
    }
    return true;
}
static bool mut_all_gather(float * buf, int64_t g0, int64_t n, const int64_t * b, void * ud) {
    if (g_mutate == 2) return true;   // the updated parameters are never exchanged
    return llama_dp_zero_all_gather(buf, g0, n, b, ud);
}
static bool mut_all_sum(double * v, int n, void * ud) {
    if (!llama_dp_zero_all_sum(v, n, ud)) return false;
    if (g_mutate == 3) for (int i = 0; i < n; ++i) v[i] *= 2.0;   // every shard's norm counted twice
    return true;
}

struct trace {
    std::vector<std::vector<float>> w;      // the parameters after every step
    std::vector<uint32_t> crc;
    std::vector<float> gnorm;
    ggml_opt_zero_stats zs{};
    bool zs_ok = false;
    uint64_t compute_bytes = 0;             // the scheduler's compute buffer of the graph (activations, gradients, transient full parameters)
};

static ggml_opt_optimizer_type opt_of(const run_opts & o) { return o.sgd ? GGML_OPT_OPTIMIZER_TYPE_SGD : o.opt; }

// rank < 0: one process on the combined batch (opt_period = world * ACC); else rank `rank` of `world` (its own micro-batches)
static trace train(int rank, int world, llama_dp * dp, const run_opts & o, ggml_backend_t be) {
    ggml_backend_sched_t sched = ggml_backend_sched_new(&be, nullptr, 1, GGML_DEFAULT_GRAPH_SIZE, false, true);
    net n; ggml_context * ctx_c = nullptr; ggml_cgraph * gf = nullptr; ggml_tensor * x = nullptr, * y = nullptr; ggml_backend_buffer_t bufw = nullptr;
    build_weights(be, o.ptype, n, bufw);
    for (ggml_tensor * t : n.all()) ggml_set_param(t);

    ggml_opt_params op = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR);
    op.get_opt_pars  = opt_pars;
    op.optimizer     = opt_of(o);
    op.opt_period    = rank < 0 ? world * ACC : ACC;
    op.max_grad_norm = o.clip;
    op.master_weights = o.master ? GGML_OPT_MASTER_FP32 : GGML_OPT_MASTER_NONE;
    op.sr_seed       = o.seed;
    op.q8_block      = g_q8;
    ggml_opt_context_t opt = ggml_opt_init(op);
    ggml_opt_set_reuse_graphs(opt, true);
    ggml_opt_zero_test_mutate(o.lib_mutate);
    if (dp) {
        if (o.mode == PLAIN_DP) {
            ggml_opt_set_data_parallel(opt, llama_dp_reduce_grads,
                                       dp->cfg.param_sync == LLAMA_DP_SYNC_NONE ? nullptr : llama_dp_post_step, dp);
        } else if (o.mutate) {
            g_mutate = o.mutate;
            ggml_opt_zero_comm c = {};
            c.stage = (int) o.mode; c.rank = dp->cfg.rank; c.world = dp->cfg.world;
            c.reduce_scatter = mut_reduce_scatter; c.all_gather = mut_all_gather; c.all_sum = mut_all_sum;
            c.post_step = nullptr; c.ud = dp; c.window_floats = o.window;
            ggml_opt_set_zero(opt, &c);
        } else if (g_coll) {
            ggml_opt_zero_comm c = {};
            c.stage = (int) o.mode; c.rank = dp->cfg.rank; c.world = dp->cfg.world;
            c.reduce_scatter = coll_zero_reduce_scatter; c.all_gather = coll_zero_all_gather; c.all_sum = coll_zero_all_sum;
            c.post_step = dp->cfg.param_sync == LLAMA_DP_SYNC_NONE ? nullptr : coll_post_step;
            c.ud = g_coll; c.window_floats = o.window;
            g_coll_dp = dp;
            ggml_opt_set_zero(opt, &c);
        } else if (!llama_dp_zero_install(opt, dp, (int) o.mode, o.window, nullptr)) {
            fprintf(stderr, "zero install failed\n");
            _exit(5);
        }
    }
    // optimizer state from a checkpoint, handed in BEFORE the first step (the optimizer is built lazily; the state is applied when it is)
    if (o.load_state && dp && o.mode != PLAIN_DP && !o.skip_state) {
        std::string why;
        if (!llama_dp_zero_load(opt, dp, o.load_state, &why)) {
            fprintf(stderr, "LOAD_REFUSED %s\n", why.c_str());
            _exit(6);
        }
    }

    // the weights of a resumed run come from the checkpoint too (the optimizer state alone would restart them from the initial values)
    if (o.load_state && dp) {
        std::string wf = std::string(o.load_state) + ".weights";
        if (FILE * f = fopen(wf.c_str(), "rb")) {
            std::vector<float> w(read_params(n).size());
            if (fread(w.data(), 4, w.size(), f) != w.size()) { _exit(8); }
            fclose(f);
            size_t off = 0;
            for (ggml_tensor * t : n.all()) {
                put_f32(t, std::vector<float>(w.begin() + (long) off, w.begin() + (long) (off + (size_t) ggml_nelements(t))));
                off += (size_t) ggml_nelements(t);
            }
        }
    }

    // stage 3 reads its parameters through gather nodes: the graph is built after the optimizer knows about the sharding and the weights are in place
    const bool z3 = dp && o.mode == ZERO3;
    build_graph(n, [&](ggml_context * c, ggml_tensor * w) { return z3 ? ggml_opt_zero_param(opt, c, w) : w; }, ctx_c, gf, x, y);
    // the parameters of the model as floats; with stage 3 they live as shards, so this is a collective (every rank calls it at the same points)
    auto read_all = [&]() {
        if (!z3) return read_params(n);
        std::vector<float> v;
        for (ggml_tensor * t : n.all()) {
            std::vector<uint8_t> raw(ggml_nbytes(t));
            if (!ggml_opt_zero_param_get(opt, t, raw.data())) { fprintf(stderr, "param get failed\n"); _exit(10); }
            std::vector<float> a((size_t) ggml_nelements(t));
            if (t->type == GGML_TYPE_F32) memcpy(a.data(), raw.data(), raw.size()); else ggml_get_type_traits(t->type)->to_float(raw.data(), a.data(), (int64_t) a.size());
            v.insert(v.end(), a.begin(), a.end());
        }
        return v;
    };

    if (z3) {   // the shards own the values now: drop the full copies, like a real stage-3 run (the memory report counts on it)
        ggml_backend_buffer_free(bufw);
        bufw = nullptr;
    }
    trace tr;
    auto one_ubatch = [&](int k, int mb) {
        std::vector<float> bx, by;
        make_batch(k, mb, bx, by);
        ggml_opt_prepare_alloc(opt, ctx_c, gf, x, y);
        ggml_opt_alloc(opt, true);
        ggml_backend_tensor_set(ggml_opt_inputs(opt), bx.data(), 0, bx.size() * 4);
        ggml_backend_tensor_set(ggml_opt_labels(opt), by.data(), 0, by.size() * 4);
        ggml_opt_result_t res = ggml_opt_result_init();
        ggml_opt_eval(opt, res);
        if (ggml_opt_last_compute_status(opt) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "compute failed\n");
            _exit(3);
        }
        ggml_opt_result_free(res);
    };
    if (o.n_steps == 0 && dp) {
        // build the optimizer without stepping (applies a loaded state), for the state round trip
        ggml_opt_prepare_alloc(opt, ctx_c, gf, x, y);
        ggml_opt_alloc(opt, true);
    }
    for (int s = o.start_step; s < o.start_step + o.n_steps; ++s) {
        for (int a = 0; a < ACC; ++a) {
            const int k = s * ACC + a;
            const int n_mb = rank < 0 ? world : 1;
            for (int j = 0; j < n_mb; ++j) {
                one_ubatch(k, rank < 0 ? j : rank);
            }
        }
        if (o.die_rank == rank && o.die_step == s) {
            _exit(7);   // fault injection: this rank dies in the middle of the run
        }
        std::vector<float> p = read_all();
        tr.w.push_back(p);
        tr.crc.push_back(tp_crc32c(0, p.data(), p.size() * 4));
        tr.gnorm.push_back(ggml_opt_grad_norm(opt));
    }
    if (dp && o.mode != PLAIN_DP) {
        tr.zs_ok = ggml_opt_zero_get_stats(opt, &tr.zs);
    }
    if (o.save_state && dp && o.mode != PLAIN_DP) {
        std::vector<float> w = read_all();
        if (rank == 0) {
            std::string wf = std::string(o.save_state) + ".weights";
            if (FILE * f = fopen(wf.c_str(), "wb")) { fwrite(w.data(), 4, w.size(), f); fclose(f); }
        }
        if (!llama_dp_zero_save(opt, dp, o.save_state, o.sharded_save, nullptr)) {
            fprintf(stderr, "save failed\n");
            _exit(9);
        }
    }
    tr.compute_bytes = ggml_backend_sched_get_buffer_size(sched, be);
    ggml_opt_free(opt);
    ggml_free(ctx_c);
    if (bufw) ggml_backend_buffer_free(bufw);
    ggml_free(n.ctx_w);
    ggml_backend_sched_free(sched);
    return tr;
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// forked ranks: each child trains and sends its trace back through a pipe (a child that dies closes the pipe without a trace)
static void wr(int fd, const void * p, size_t n) { const char * c = (const char *) p; while (n) { ssize_t k = write(fd, c, n); if (k <= 0) _exit(3); c += k; n -= (size_t) k; } }
static bool rd(int fd, void * p, size_t n) { char * c = (char *) p; while (n) { ssize_t k = read(fd, c, n); if (k <= 0) return false; c += k; n -= (size_t) k; } return true; }

static void send_trace(int fd, const trace & t) {
    uint32_t n = (uint32_t) t.w.size(), m = (uint32_t) (t.w.empty() ? 0 : t.w[0].size());
    wr(fd, &n, 4); wr(fd, &m, 4);
    for (auto & v : t.w) wr(fd, v.data(), m * 4);
    wr(fd, t.crc.data(), n * 4);
    wr(fd, t.gnorm.data(), n * 4);
    uint32_t ok = t.zs_ok;
    wr(fd, &ok, 4);
    wr(fd, &t.zs, sizeof t.zs);
    wr(fd, &t.compute_bytes, sizeof t.compute_bytes);
}
static bool recv_trace(int fd, trace & t) {
    uint32_t n = 0, m = 0;
    if (!rd(fd, &n, 4) || !rd(fd, &m, 4)) return false;
    t.w.assign(n, std::vector<float>(m));
    for (auto & v : t.w) if (!rd(fd, v.data(), m * 4)) return false;
    t.crc.resize(n); t.gnorm.resize(n);
    if (!rd(fd, t.crc.data(), n * 4) || !rd(fd, t.gnorm.data(), n * 4)) return false;
    uint32_t ok = 0;
    if (!rd(fd, &ok, 4) || !rd(fd, &t.zs, sizeof t.zs) || !rd(fd, &t.compute_bytes, sizeof t.compute_bytes)) return false;
    t.zs_ok = ok != 0;
    return true;
}

struct group_result {
    std::vector<trace> tr;     // per rank (empty trace when the rank failed)
    std::vector<int>   status; // exit status per rank
};

// world ranks (or one child for the single-process reference when single = true); every rank gets its own run_opts copy (fault injection)
static group_result run_group(int world, bool single, bool use_dp, const run_opts & o, int sync = LLAMA_DP_SYNC_VERIFY) {
    uint16_t port = 0;
    int lfd = tp_listen(0, &port);
    if (lfd < 0) { fprintf(stderr, "listen failed\n"); _exit(2); }
    const int nc = single ? 1 : world;
    std::vector<int> pipes(nc);
    std::vector<pid_t> pids(nc);
    for (int r = 0; r < nc; ++r) {
        int fds[2];
        if (pipe(fds) != 0) { _exit(2); }
        pid_t pid = fork();
        if (pid < 0) { _exit(2); }
        if (pid == 0) {
            close(fds[0]);
            ggml_backend_load_all();
            ggml_backend_t be = ggml_backend_cpu_init();
            llama_dp * dp = nullptr;
            if (!single && use_dp) {
                llama_dp_config c;
                c.rank = r; c.world = world; c.timeout_ms = 60000; c.connect_timeout_ms = 30000;
                c.param_sync = sync;
                if (r == 0) c.listen_fd = lfd; else { close(lfd); c.hub = "127.0.0.1:" + std::to_string(port); }
                dp = llama_dp_create(c);
                if (!dp) _exit(4);
                if (const char * ct = getenv("COLL_TOPOLOGY")) {
                    coll_config cc; cc.rank = r; cc.world = world; cc.op_timeout_ms = 60000;
                    if (!coll_topology_parse(ct, &cc.topology)) _exit(11);
                    std::string why;
                    static std::unique_ptr<collective_group> grp;
                    grp = collective_create(dp->comm.get(), cc, &why);
                    if (!grp) { fprintf(stderr, "collective: %s\n", why.c_str()); _exit(12); }
                    g_coll = grp.get();
                }
            } else {
                close(lfd);
            }
            trace t = train(single ? -1 : r, world, dp, o, be);
            send_trace(fds[1], t);
            close(fds[1]);
            if (dp) llama_dp_destroy(dp);
            ggml_backend_free(be);
            if (getenv("ZERO_BENCH_PRINT")) {
                // per-rank memory for the report: peak resident set of this process, the optimizer's own byte counts, the scheduler's compute buffer
                size_t hwm_kb = 0;
                if (FILE * f = fopen("/proc/self/status", "r")) { char line[256]; while (fgets(line, sizeof line, f)) { if (!strncmp(line, "VmHWM:", 6)) hwm_kb = (size_t) atol(line + 6); } fclose(f); }
                const int64_t N = (int64_t) IN * H + H + (int64_t) H * OUT + 6 * OUT + (int64_t) DEPTH * H * H;   // trainable elements: W1, b1, W2, E
                if (t.zs_ok) {
                    printf("BENCH %s world %d rank %d hwm_MiB %.1f params_MiB %.2f state_MiB %.2f grad_held_MiB %.2f step_grad_MiB %.2f compute_MiB %.1f gathered_peak_MiB %.2f gathered_if_kept_MiB %.2f owned %lld of %lld\n", getenv("ZERO_BENCH_PRINT"), world, r, hwm_kb / 1024.0,
                           t.zs.param_bytes / 1048576.0, t.zs.state_bytes / 1048576.0, t.zs.grad_persistent / 1048576.0, t.zs.grad_step_bytes / 1048576.0, (double) t.compute_bytes / 1048576.0, t.zs.gather_peak_bytes / 1048576.0, t.zs.gather_all_bytes / 1048576.0,
                           (long long) (t.zs.hi - t.zs.lo), (long long) t.zs.total_elems);
                } else {
                    printf("BENCH %s world %d rank %d hwm_MiB %.1f params_MiB %.2f state_MiB %.2f grad_held_MiB %.2f compute_MiB %.1f (full AdamW m+v and a full accumulator on every rank, by construction)\n", getenv("ZERO_BENCH_PRINT"), world, r,
                           hwm_kb / 1024.0, 4.0 * N / 1048576.0, 2.0 * 4 * N / 1048576.0, 4.0 * N / 1048576.0, (double) t.compute_bytes / 1048576.0);
                }
                fflush(stdout);
            }
            _exit(0);
        }
        close(fds[1]);
        pipes[r] = fds[0];
        pids[r] = pid;
    }
    close(lfd);
    group_result out;
    out.tr.resize(nc);
    out.status.resize(nc);
    for (int r = 0; r < nc; ++r) {
        if (!recv_trace(pipes[r], out.tr[r])) out.tr[r] = trace{};
        close(pipes[r]);
        int st = 0;
        waitpid(pids[r], &st, 0);
        out.status[r] = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
    }
    return out;
}

static double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return 1e30;
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, (double) std::fabs(a[i] - b[i]));
    return m;
}

struct verdict {
    bool alive = false;          // every rank exited cleanly
    int  n_bit = 0;              // CRC mismatches between ranks
    double maxdiff = 1e30;       // vs plain DP over every step
    double frac0 = 1.0;          // fraction of elements that differ from plain DP after the first step
    double moved = 0;
    bool ok = false;
};

static verdict judge(const group_result & z, const group_result & dp, int world, ggml_type pt) {
    verdict v;
    v.alive = true;
    for (int r = 0; r < world; ++r) v.alive = v.alive && z.status[r] == 0 && !z.tr[r].w.empty() && z.tr[r].w.size() == dp.tr[0].w.size();
    if (!v.alive || dp.tr[0].w.empty()) return v;
    v.maxdiff = 0;
    for (size_t s = 0; s < dp.tr[0].w.size(); ++s) {
        v.maxdiff = std::max(v.maxdiff, max_abs_diff(z.tr[0].w[s], dp.tr[0].w[s]));
        for (int r = 1; r < world; ++r) v.n_bit += z.tr[r].crc[s] != z.tr[0].crc[s];
    }
    size_t nd = 0;
    for (size_t i = 0; i < dp.tr[0].w[0].size(); ++i) nd += z.tr[0].w[0][i] != dp.tr[0].w[0][i];
    v.frac0 = (double) nd / (double) dp.tr[0].w[0].size();
    v.moved = max_abs_diff(dp.tr[0].w.back(), dp.tr[0].w.front());
    // f32: rounding of the summation order only. bf16: a few elements flip one rounding unit (a gradient that differs in the last bit crosses a rounding threshold)
    v.ok = v.n_bit == 0 && (pt == GGML_TYPE_F32 ? v.maxdiff < 2e-5 : (v.maxdiff < 1e-2 && v.frac0 < 0.02));
    return v;
}

static const char * mode_name(zmode m) { return m == PLAIN_DP ? "plain DP" : m == ZERO1 ? "ZeRO-1" : m == ZERO2 ? "ZeRO-2" : "ZeRO-3"; }

// (2) one configuration: single process vs plain DP vs ZeRO, every step
static void test_equivalence(int world, zmode mode, float clip, bool sgd = false) {
    printf("(2) %s, %d ranks, %s, clip %.3g, accumulation %d\n", mode_name(mode), world, sgd ? "SGD" : "AdamW", (double) clip, ACC);
    run_opts ref;
    ref.clip = clip; ref.sgd = sgd;
    const group_result single = run_group(world, /*single =*/ true, false, ref);
    EXPECT(single.status[0] == 0, "single-process reference exit %d", single.status[0]);

    run_opts dpo = ref; dpo.mode = PLAIN_DP;
    const group_result dp = run_group(world, false, true, dpo);
    for (int r = 0; r < world; ++r) EXPECT(dp.status[r] == 0, "plain DP rank %d exit %d", r, dp.status[r]);

    run_opts zo = ref; zo.mode = mode;
    const group_result zr = run_group(world, false, true, zo);
    for (int r = 0; r < world; ++r) EXPECT(zr.status[r] == 0, "%s rank %d exit %d", mode_name(mode), r, zr.status[r]);
    if (g_fail) return;

    // (a) every rank bit-identical after every step
    int n_bit = 0;
    for (int s = 0; s < STEPS; ++s) for (int r = 1; r < world; ++r) n_bit += zr.tr[r].crc[s] != zr.tr[0].crc[s];
    // (b) ZeRO vs non-sharded DP and vs the single process: F32 rounding
    double worst_dp = 0, worst_single = 0;
    for (int s = 0; s < STEPS; ++s) {
        worst_dp     = std::max(worst_dp,     max_abs_diff(zr.tr[0].w[s], dp.tr[0].w[s]));
        worst_single = std::max(worst_single, max_abs_diff(zr.tr[0].w[s], single.tr[0].w[s]));
    }
    // (c) the global norm (all-reduce of the shard norms) equals the unsharded one
    double worst_norm = 0;
    for (int s = 0; s < STEPS; ++s) {
        const double d = (double) std::fabs(zr.tr[0].gnorm[s] - dp.tr[0].gnorm[s]) / std::max(1.0f, dp.tr[0].gnorm[s]);
        worst_norm = std::isnan(d) ? 1e30 : std::max(worst_norm, d);   // NaN must fail, not vanish in std::max
    }
    // the trajectory must move: a run that never trains agrees with anything
    double moved = max_abs_diff(zr.tr[0].w[STEPS - 1], zr.tr[0].w[0]);
    EXPECT(moved > 1e-3, "the weights barely move (%.3e): the equivalence proves nothing", moved);

    printf("  ranks bit-identical after every step: %s (%d mismatching CRCs)\n", n_bit == 0 ? "yes" : "NO", n_bit);
    printf("  max |w| diff vs plain DP over %d steps: %.3e, vs single process: %.3e (tolerance 2e-5)\n", STEPS, worst_dp, worst_single);
    printf("  global norm, relative diff vs plain DP: %.3e\n", worst_norm);
    if (worst_dp >= 2e-5) {   // where does it go wrong: the largest difference per tensor (W1, b1, W2, E) after step 1 and 2
        const size_t sz[4] = { (size_t) IN * H, (size_t) H, (size_t) H * OUT, (size_t) 6 * OUT };
        for (int s = 0; s < 2; ++s) {
            size_t off = 0;
            printf("  step %d, largest |diff| per tensor W1 b1 W2 E:", s + 1);
            for (int t = 0; t < 4; ++t) {
                double d = 0;
                for (size_t i = 0; i < sz[t]; ++i) d = std::max(d, (double) std::fabs(zr.tr[0].w[s][off + i] - dp.tr[0].w[s][off + i]));
                printf(" %.3e", d);
                off += sz[t];
            }
            printf("\n");
        }
    }
    EXPECT(n_bit == 0, "%s: ranks differ", mode_name(mode));
    EXPECT(worst_dp < 2e-5, "%s: trajectory leaves plain DP (%.3e)", mode_name(mode), worst_dp);
    EXPECT(worst_single < 2e-5, "%s: trajectory leaves the single process (%.3e)", mode_name(mode), worst_single);
    EXPECT(worst_norm < 1e-4, "%s: global norm differs (%.3e)", mode_name(mode), worst_norm);
    if (clip > 0) {
        int n_clip = 0;
        for (int s = 0; s < STEPS; ++s) n_clip += dp.tr[0].gnorm[s] > clip;
        printf("  clipped steps: %d of %d\n", n_clip, STEPS);
        EXPECT(n_clip >= STEPS / 2, "the clip must act on most steps for the test to mean anything (%d)", n_clip);
    }
    // memory of this rank (the report): per rank, all ranks alike
    if (zr.tr[0].zs_ok) {
        const ggml_opt_zero_stats & z = zr.tr[0].zs;
        printf("  rank 0 owns %lld of %lld elements: state %zu B, step gradient %zu B, gradient held between micro-batches %zu B\n",
               (long long) (z.hi - z.lo), (long long) z.total_elems, z.state_bytes, z.grad_step_bytes, z.grad_persistent);
    }
}

// (3) checkpoints: resume exactly, and the refusal rules
static void test_resume() {
    printf("(3) optimizer state: save, resume, world change\n");
    const char * full = "/tmp/zero-test-full.state";
    const char * shard = "/tmp/zero-test-shard";
    run_opts base; base.mode = ZERO1;
    // reference: all STEPS steps in one run on 2 ranks
    const group_result ref = run_group(2, false, true, base);
    for (int r = 0; r < 2; ++r) EXPECT(ref.status[r] == 0, "reference rank %d exit %d", r, ref.status[r]);
    if (g_fail) return;

    // first half, save FULL and SHARDED
    run_opts first = base; first.n_steps = STEPS / 2; first.save_state = full; first.sharded_save = false;
    const group_result f1 = run_group(2, false, true, first);
    for (int r = 0; r < 2; ++r) EXPECT(f1.status[r] == 0, "first half rank %d exit %d", r, f1.status[r]);
    run_opts fs = first; fs.save_state = shard; fs.sharded_save = true;
    const group_result f2 = run_group(2, false, true, fs);
    for (int r = 0; r < 2; ++r) EXPECT(f2.status[r] == 0, "sharded save rank %d exit %d", r, f2.status[r]);
    if (g_fail) return;

    // (a) full state, same world: continue at step STEPS/2 and compare with the reference trajectory
    run_opts rs = base; rs.load_state = full; rs.start_step = STEPS / 2; rs.n_steps = STEPS - STEPS / 2;
    const group_result r1 = run_group(2, false, true, rs);
    for (int r = 0; r < 2; ++r) EXPECT(r1.status[r] == 0, "resume (full, 2 ranks) rank %d exit %d", r, r1.status[r]);
    double d1 = 0;
    for (int s = 0; s < STEPS - STEPS / 2; ++s) d1 = std::max(d1, max_abs_diff(r1.tr[0].w[s], ref.tr[0].w[STEPS / 2 + s]));
    printf("  full state, same world: resumed trajectory vs uninterrupted %.3e (tolerance 2e-5)\n", d1);
    EXPECT(d1 < 2e-5, "full-state resume does not continue the trajectory (%.3e)", d1);

    // (b) full state into 3 and into 4 ranks (resharding): the state must survive the new split bit for bit (load, build, save again, compare the payload),
    //     and the new group must train on from it
    for (int w : { 3, 4 }) {
        const std::string again = "/tmp/zero-test-again" + std::to_string(w);
        run_opts rt = base; rt.load_state = full; rt.n_steps = 0; rt.save_state = again.c_str();
        const group_result g = run_group(w, false, true, rt);
        for (int r = 0; r < w; ++r) EXPECT(g.status[r] == 0, "reshard round trip (%d ranks) rank %d exit %d", w, r, g.status[r]);
        auto slurp = [](const std::string & f) { std::vector<char> v; if (FILE * h = fopen(f.c_str(), "rb")) { char buf[4096]; size_t k; while ((k = fread(buf, 1, sizeof buf, h)) > 0) v.insert(v.end(), buf, buf + k); fclose(h); } return v; };
        const std::vector<char> a = slurp(full), c = slurp(again);
        // the header is {magic[8], u32 kind, world, rank, (pad), i64 total, lo, hi, iter, ...}: compare from the totals on (offset 24) so only the world / rank differ
        const bool same = a.size() == c.size() && a.size() > 64 && memcmp(a.data() + 24, c.data() + 24, a.size() - 24) == 0;
        printf("  full state of 2 ranks resharded to %d ranks and written again: payload %s\n", w, same ? "bit-identical" : "DIFFERENT");
        EXPECT(same, "resharding to %d ranks changed the optimizer state", w);
        remove(again.c_str()); remove((again + ".weights").c_str());
        run_opts cont = base; cont.load_state = full; cont.start_step = STEPS / 2; cont.n_steps = STEPS - STEPS / 2;
        const group_result g2 = run_group(w, false, true, cont);
        int ok = 0, equal = 1;
        for (int r = 0; r < w; ++r) { ok += g2.status[r] == 0; }
        for (int s = 0; s < STEPS - STEPS / 2 && ok == w; ++s) for (int r = 1; r < w; ++r) equal &= g2.tr[r].crc[s] == g2.tr[0].crc[s];
        printf("  continued on %d ranks from the 2-rank state: %d of %d ranks finished, ranks bit-identical: %s\n", w, ok, w, equal ? "yes" : "NO");
        EXPECT(ok == w && equal, "continuing on %d ranks failed", w);
    }

    // (c) sharded state, same world: resumes; sharded state into another world size: refused by every rank
    run_opts rsh = base; rsh.load_state = shard; rsh.start_step = STEPS / 2; rsh.n_steps = STEPS - STEPS / 2;
    const group_result rr = run_group(2, false, true, rsh);
    for (int r = 0; r < 2; ++r) EXPECT(rr.status[r] == 0, "sharded resume rank %d exit %d", r, rr.status[r]);
    double dsh = 0;
    for (int s = 0; s < STEPS - STEPS / 2; ++s) dsh = std::max(dsh, max_abs_diff(rr.tr[0].w[s], ref.tr[0].w[STEPS / 2 + s]));
    printf("  sharded state, same world: resumed trajectory vs uninterrupted %.3e\n", dsh);
    EXPECT(dsh < 2e-5, "sharded same-world resume does not continue (%.3e)", dsh);
    const group_result refused = run_group(3, false, true, rsh);
    int n_refused = 0;
    for (int r = 0; r < 3; ++r) n_refused += refused.status[r] == 6;
    printf("  sharded state into 3 ranks: refused by %d of 3 ranks (exit 6)\n", n_refused);
    EXPECT(n_refused == 3, "a sharded state of 2 ranks was accepted by 3 ranks");
    remove(full); remove((std::string(full) + ".weights").c_str()); remove((std::string(shard) + ".weights").c_str()); remove((std::string(shard) + ".rank0of2").c_str()); remove((std::string(shard) + ".rank1of2").c_str());
}

// (4) a rank that dies mid-run: the others must exit (non-zero), not hang
static void test_rank_death() {
    printf("(4) rank death aborts the others\n");
    run_opts o; o.mode = ZERO1; o.die_rank = 1; o.die_step = 2;
    const group_result r = run_group(3, false, true, o);
    int failed = 0;
    for (int k = 0; k < 3; ++k) failed += r.status[k] != 0;
    printf("  exit codes: %d %d %d (all must be non-zero)\n", r.status[0], r.status[1], r.status[2]);
    EXPECT(failed == 3, "a rank died and some ranks reported success");
}

// (5) the mutants must be caught by the same comparisons as (2)
static void test_mutations() {
    printf("(5) mutation checks (each defect must be detected)\n");
    const char * names[] = { "", "wrong shard offset", "skipped all-gather", "double-counted norm" };
    for (zmode mode : { ZERO1, ZERO2, ZERO3 }) {
        run_opts ref; ref.clip = 0.05f;
        run_opts dpo = ref; dpo.mode = PLAIN_DP;
        const group_result dp = run_group(3, false, true, dpo, LLAMA_DP_SYNC_NONE);
        for (int m = 1; m <= 3; ++m) {
            run_opts zo = ref; zo.mode = mode; zo.mutate = m;
            const group_result zr = run_group(3, false, true, zo, LLAMA_DP_SYNC_NONE);
            bool alive = true;
            for (int r = 0; r < 3; ++r) alive = alive && zr.status[r] == 0 && !zr.tr[r].w.empty();
            bool detected = !alive;
            double dev = 0; int n_bit = 0;
            if (alive) {
                for (int s = 0; s < STEPS; ++s) {
                    dev = std::max(dev, max_abs_diff(zr.tr[0].w[s], dp.tr[0].w[s]));
                    for (int r = 1; r < 3; ++r) n_bit += zr.tr[r].crc[s] != zr.tr[0].crc[s];
                }
                double dn = 0;
                for (int s = 0; s < STEPS; ++s) dn = std::max(dn, (double) std::fabs(zr.tr[0].gnorm[s] - dp.tr[0].gnorm[s]) / std::max(1.0f, dp.tr[0].gnorm[s]));
                if (m == 3) printf("  (norm relative deviation %.3e) ", dn);
                detected = dev >= 2e-5 || n_bit > 0 || dn >= 1e-4;   // the same three comparisons as (2): weights, rank CRCs, global norm
            }
            printf("  %s, %s: %s (deviation from plain DP %.3e, %d differing rank CRCs)\n", mode_name(mode), names[m], detected ? "caught" : "MISSED", dev, n_bit);
            EXPECT(detected, "%s with '%s' was not caught by the equivalence checks", mode_name(mode), names[m]);
        }
    }
    // stage 3 only: a gathered parameter that is NOT refreshed after the update (the first gather served again)
    {
        run_opts ref; ref.clip = 0.05f;
        run_opts dpo = ref; dpo.mode = PLAIN_DP;
        const group_result dp = run_group(3, false, true, dpo, LLAMA_DP_SYNC_NONE);
        run_opts zo = ref; zo.mode = ZERO3; zo.lib_mutate = 4;
        const group_result zr = run_group(3, false, true, zo, LLAMA_DP_SYNC_NONE);
        const verdict v = judge(zr, dp, 3, GGML_TYPE_F32);
        printf("  ZeRO-3, stale gathered parameter reused after the update: %s (deviation from plain DP %.3e)\n", v.ok ? "MISSED" : "caught", v.maxdiff);
        EXPECT(!v.ok, "a stale gathered parameter was not caught");
    }
    // the many-window path (a window much smaller than the model): the same answer as one window
    run_opts a; a.mode = ZERO1; a.clip = 0.05f; a.window = 7;
    run_opts b = a; b.window = 0;
    const group_result wa = run_group(3, false, true, a), wb = run_group(3, false, true, b);
    double d = 0;
    for (int s = 0; s < STEPS; ++s) d = std::max(d, max_abs_diff(wa.tr[0].w[s], wb.tr[0].w[s]));
    printf("  windows of 7 floats vs one window: %.3e\n", d);
    EXPECT(wa.status[0] == 0 && d == 0.0, "the windowed path differs from the single-window path (%.3e)", d);
}


// =====================================================================================================================================================
// (0) the matrix: optimizers x parameter types x ranks x stages against plain data parallelism
struct optcfg { ggml_opt_optimizer_type o; const char * name; float lr; };
static const optcfg OPTS[] = {
    { GGML_OPT_OPTIMIZER_TYPE_ADAMW,     "adamw",     0.02f },
    { GGML_OPT_OPTIMIZER_TYPE_LION,      "lion",      0.004f },
    { GGML_OPT_OPTIMIZER_TYPE_ADAMW8BIT, "adamw8bit", 0.02f },
    { GGML_OPT_OPTIMIZER_TYPE_ADAFACTOR, "adafactor", 0.02f },
    { GGML_OPT_OPTIMIZER_TYPE_SGD,       "sgd",       0.05f },
    { GGML_OPT_OPTIMIZER_TYPE_SGDM,      "sgdm",      0.02f },
};
struct dtcfg { ggml_type t; bool master; const char * name; };
static const dtcfg DTS[] = { { GGML_TYPE_F32, false, "f32" }, { GGML_TYPE_BF16, false, "bf16+sr" }, { GGML_TYPE_BF16, true, "bf16+master" } };

static void matrix_dims() { IN = 8; H = 24; OUT = 5; B = 4; g_q8 = 32; }   // W1 192, b1 24, W2 120, E 30 (a 3-D stack of 5 matrices): blocks of 32 are cut inside every tensor but E

static void test_matrix() {
    printf("(0) matrix: optimizer x {f32, bf16 + stochastic rounding, bf16 + fp32 master} x ranks 2,3,4 x ZeRO stages 1,2,3, each against plain data parallelism\n");
    matrix_dims();
    int cells = 0, bad = 0;
    double worst_f32 = 0, worst_bf16 = 0, worst_frac = 0;
    for (const optcfg & oc : OPTS) {
        g_lr = oc.lr;
        for (const dtcfg & dt : DTS) {
            for (int world : { 2, 3, 4 }) {
                run_opts base; base.opt = oc.o; base.ptype = dt.t; base.master = dt.master; base.clip = 0.3f;
                run_opts dpo = base; dpo.mode = PLAIN_DP;
                const group_result dp = run_group(world, false, true, dpo, LLAMA_DP_SYNC_NONE);
                bool dp_ok = true;
                for (int r = 0; r < world; ++r) dp_ok = dp_ok && dp.status[r] == 0 && !dp.tr[r].w.empty();
                EXPECT(dp_ok, "plain DP reference %s %s %d ranks failed (exit %d)", oc.name, dt.name, world, dp.status[0]);
                if (!dp_ok) continue;
                for (int stage = 1; stage <= 3; ++stage) {
                    run_opts zo = base; zo.mode = (zmode) stage;
                    const group_result zr = run_group(world, false, true, zo, LLAMA_DP_SYNC_NONE);
                    const verdict v = judge(zr, dp, world, dt.t);
                    ++cells;
                    if (!v.ok || v.moved < 1e-3) {
                        ++bad;
                        printf("  FAIL %-9s %-11s %d ranks ZeRO-%d: alive %d, rank CRC mismatches %d, max diff vs plain DP %.3e, elements differing after step 1 %.3f, weights moved %.3e\n",
                               oc.name, dt.name, world, stage, (int) v.alive, v.n_bit, v.maxdiff, v.frac0, v.moved);
                        g_fail++;
                    } else if (dt.t == GGML_TYPE_F32) {
                        worst_f32 = std::max(worst_f32, v.maxdiff);
                    } else {
                        worst_bf16 = std::max(worst_bf16, v.maxdiff); worst_frac = std::max(worst_frac, v.frac0);
                    }
                }
            }
        }
    }
    printf("  %d cells, %d failing; worst |w| diff vs plain DP: f32 %.3e (tolerance 2e-5), bf16 %.3e (tolerance 1e-2), worst fraction of bf16 elements differing after step 1: %.4f (limit 0.02)\n", cells, bad, worst_f32, worst_bf16, worst_frac);
    g_lr = LR;
}

// (0b) the stochastic-rounding draws of a shard are the draws of the whole tensor, bit for bit (the op, no optimizer context in between)
struct step_case { int rule; ggml_type pt; int64_t ne[4]; int block; std::vector<std::pair<int64_t, int64_t>> shards; const char * name; };

static std::vector<uint8_t> run_op(const step_case & c, const std::vector<std::pair<int64_t, int64_t>> & parts, bool wrong_offsets, std::vector<float> * states_out) {
    ggml_backend_t be = ggml_backend_cpu_init();
    const int64_t N = c.ne[0] * c.ne[1] * c.ne[2] * c.ne[3];
    const bool af = c.rule == GGML_OPT_STEP_RULE_ADAFACTOR;
    const int64_t S = c.ne[0] * c.ne[1];
    ggml_context * ctx = ggml_init({ 2048 * ggml_tensor_overhead() + ggml_graph_overhead_custom(2048, false), nullptr, true });
    ggml_tensor * P = ggml_new_tensor_1d(ctx, c.pt, N);
    ggml_tensor * G = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
    ggml_tensor * pars = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, GGML_OPT_STEP_N_PARS);
    struct part { ggml_tensor * view, * g; ggml_tensor * st[4]; int64_t lo, hi; int ns; };
    std::vector<part> ps;
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 2048, false);
    for (auto & pr : parts) {
        part p{}; p.lo = pr.first; p.hi = pr.second;
        const int64_t cnt = p.hi - p.lo;
        int64_t ne[4] = { cnt, 1, 1, 1 };
        if (af) { ne[0] = c.ne[0]; ne[1] = c.ne[1]; ne[2] = cnt / S; }
        const size_t ts = ggml_type_size(c.pt);
        p.view = af ? ggml_view_3d(ctx, P, ne[0], ne[1], ne[2], ne[0] * ts, ne[0] * ne[1] * ts, (size_t) p.lo * ts) : ggml_view_1d(ctx, P, cnt, (size_t) p.lo * ts);
        p.view->flags |= GGML_TENSOR_FLAG_PARAM;
        p.g = af ? ggml_view_3d(ctx, G, ne[0], ne[1], ne[2], ne[0] * 4, ne[0] * ne[1] * 4, (size_t) p.lo * 4) : ggml_view_1d(ctx, G, cnt, (size_t) p.lo * 4);
        enum ggml_type types[4]; int64_t nn[4];
        p.ns = ggml_opt_step_ex_state_layout(c.rule, ne, c.block, types, nn);
        for (int k = 0; k < p.ns; ++k) p.st[k] = ggml_new_tensor_1d(ctx, types[k], nn[k]);
        ggml_tensor * st = ggml_opt_step_ex(ctx, p.view, p.g, pars, nullptr, p.ns > 0 ? p.st[0] : nullptr, p.ns > 1 ? p.st[1] : nullptr, p.ns > 2 ? p.st[2] : nullptr, p.ns > 3 ? p.st[3] : nullptr,
                                            c.rule, GGML_OPT_STEP_ROUND_STOCHASTIC, 777u, ggml_opt_name_salt("W"), wrong_offsets ? 0 : p.lo, c.block);
        ggml_build_forward_expand(gf, st);
        ps.push_back(p);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 0.3f), gd(0.0f, 1.0f);
    std::vector<float> w(N), g(N);
    for (auto & z : w) z = nd(rng);
    for (auto & z : g) z = gd(rng) * 0.05f;
    put_f32(P, w);
    ggml_backend_tensor_set(G, g.data(), 0, g.size() * 4);
    for (auto & p : ps) for (int k = 0; k < p.ns; ++k) ggml_set_zero(p.st[k]);
    float pv[GGML_OPT_STEP_N_PARS] = {};
    uint32_t t32 = 7;
    pv[GGML_OPT_STEP_PAR_LR] = 0.02f; pv[GGML_OPT_STEP_PAR_BETA1] = 0.9f; pv[GGML_OPT_STEP_PAR_BETA2] = 0.99f; pv[GGML_OPT_STEP_PAR_EPS] = 1e-8f; pv[GGML_OPT_STEP_PAR_WD] = 0.01f;
    pv[GGML_OPT_STEP_PAR_BETA1H] = 1.0f / (1.0f - powf(0.9f, 7.0f)); pv[GGML_OPT_STEP_PAR_BETA2H] = 1.0f / (1.0f - powf(0.99f, 7.0f));
    pv[GGML_OPT_STEP_PAR_STEP_F] = 7.0f; pv[GGML_OPT_STEP_PAR_CLIP_D] = 1.0f; pv[GGML_OPT_STEP_PAR_MOMENTUM] = 0.9f; pv[GGML_OPT_STEP_PAR_ACTIVE] = 1.0f;
    // two steps: the second reads the state the first wrote
    for (int it = 0; it < 2; ++it) {
        t32 = 7 + (uint32_t) it; pv[GGML_OPT_STEP_PAR_STEP_F] = (float) t32;
        memcpy(&pv[GGML_OPT_STEP_PAR_STEP_U32], &t32, 4);
        ggml_backend_tensor_set(pars, pv, 0, sizeof pv);
        ggml_backend_graph_compute(be, gf);
    }
    std::vector<uint8_t> out(ggml_nbytes(P));
    ggml_backend_tensor_get(P, out.data(), 0, out.size());
    if (states_out && (c.rule == GGML_OPT_STEP_RULE_ADAMW || c.rule == GGML_OPT_STEP_RULE_LION || c.rule == GGML_OPT_STEP_RULE_SGDM)) {   // the element-wise state, in element order
        for (int k = 0; k < 2; ++k) for (auto & p : ps) {   // state tensor k of every part, in element order
            if (k >= p.ns) continue;
            std::vector<float> f((size_t) ggml_nelements(p.st[k]));
            ggml_backend_tensor_get(p.st[k], f.data(), 0, f.size() * 4);
            states_out->insert(states_out->end(), f.begin(), f.end());
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(be);
    return out;
}

static void test_rng_shards() {
    printf("(0b) stochastic rounding: a shard draws the numbers the whole tensor draws (bit for bit), op level\n");
    const step_case cases[] = {
        { GGML_OPT_STEP_RULE_ADAMW,     GGML_TYPE_BF16, { 1000, 1, 1, 1 }, 32, { { 0, 333 }, { 333, 667 }, { 667, 1000 } }, "adamw bf16, element cuts" },
        { GGML_OPT_STEP_RULE_ADAMW,     GGML_TYPE_F16,  { 1000, 1, 1, 1 }, 32, { { 0, 1 }, { 1, 998 }, { 998, 1000 } },     "adamw f16, element cuts" },
        { GGML_OPT_STEP_RULE_LION,      GGML_TYPE_BF16, { 1000, 1, 1, 1 }, 32, { { 0, 500 }, { 500, 1000 } },               "lion bf16" },
        { GGML_OPT_STEP_RULE_SGDM,      GGML_TYPE_BF16, { 1000, 1, 1, 1 }, 32, { { 0, 17 }, { 17, 1000 } },                 "sgdm bf16" },
        { GGML_OPT_STEP_RULE_ADAMW8BIT, GGML_TYPE_BF16, { 1000, 1, 1, 1 }, 32, { { 0, 320 }, { 320, 672 }, { 672, 1000 } },  "adamw8bit bf16, block cuts (the moments' rounding too)" },
        { GGML_OPT_STEP_RULE_ADAFACTOR, GGML_TYPE_BF16, { 6, 5, 7, 1 },    32, { { 0, 90 }, { 90, 150 }, { 150, 210 } },     "adafactor bf16, matrix cuts of a 3-D tensor" },
    };
    for (const step_case & c : cases) {
        const int64_t N = c.ne[0] * c.ne[1] * c.ne[2] * c.ne[3];
        std::vector<float> st_whole, st_shard, st_wrong;
        const std::vector<uint8_t> whole = run_op(c, { { 0, N } }, false, &st_whole);
        const std::vector<uint8_t> shard = run_op(c, c.shards, false, &st_shard);
        const std::vector<uint8_t> wrong = run_op(c, c.shards, true, &st_wrong);
        const bool same = whole == shard && st_whole == st_shard;
        // the control: shards that restart the element index at 0 draw other numbers (so the comparison can fail)
        const bool wrong_differs = whole != wrong;
        printf("  %-56s whole vs shards: %s; shards with a restarted element index differ: %s\n", c.name, same ? "bit-identical" : "DIFFERENT", wrong_differs ? "yes" : "NO");
        EXPECT(same, "%s: a shard does not draw the numbers of the whole tensor", c.name);
        EXPECT(wrong_differs, "%s: the control (restarted index) is not different: the comparison proves nothing", c.name);
    }
}

// (0c) mutants of the library itself (a cut through a quantization block / an Adafactor matrix / a wrong rounding index) must fail the matrix comparison
static void test_lib_mutants() {
    printf("(0c) library mutants must be caught by the matrix comparison\n");
    matrix_dims();
    struct mcase { ggml_opt_optimizer_type o; const char * oname; dtcfg dt; int mut; const char * what; int world; int stage; };
    const mcase cases[] = {
        { GGML_OPT_OPTIMIZER_TYPE_ADAMW8BIT, "adamw8bit", DTS[0], 1, "a cut through a quantization block", 3, 1 },
        { GGML_OPT_OPTIMIZER_TYPE_ADAMW8BIT, "adamw8bit", DTS[0], 1, "a cut through a quantization block", 3, 3 },
        { GGML_OPT_OPTIMIZER_TYPE_ADAFACTOR, "adafactor", DTS[0], 2, "Adafactor statistics split across ranks", 3, 1 },
        { GGML_OPT_OPTIMIZER_TYPE_ADAFACTOR, "adafactor", DTS[0], 2, "Adafactor statistics split across ranks", 4, 3 },
        { GGML_OPT_OPTIMIZER_TYPE_ADAMW,     "adamw",     DTS[1], 3, "a wrong stochastic-rounding element index", 3, 1 },
        { GGML_OPT_OPTIMIZER_TYPE_ADAMW,     "adamw",     DTS[1], 3, "a wrong stochastic-rounding element index", 3, 3 },
        { GGML_OPT_OPTIMIZER_TYPE_ADAMW8BIT, "adamw8bit", DTS[1], 3, "a wrong stochastic-rounding element index (8-bit moments too)", 3, 2 },
    };
    for (const mcase & m : cases) {
        g_lr = 0.02f;
        run_opts base; base.opt = m.o; base.ptype = m.dt.t; base.master = m.dt.master; base.clip = 0.3f;
        run_opts dpo = base; dpo.mode = PLAIN_DP;
        const group_result dp = run_group(m.world, false, true, dpo, LLAMA_DP_SYNC_NONE);
        run_opts good = base; good.mode = (zmode) m.stage;
        const group_result gr = run_group(m.world, false, true, good, LLAMA_DP_SYNC_NONE);
        run_opts bad = good; bad.lib_mutate = m.mut;
        const group_result br = run_group(m.world, false, true, bad, LLAMA_DP_SYNC_NONE);
        const verdict vg = judge(gr, dp, m.world, m.dt.t), vb = judge(br, dp, m.world, m.dt.t);
        printf("  %-9s %-8s ZeRO-%d, %d ranks, %-58s: correct %s (diff %.2e, %.3f differing); mutant %s (diff %.2e, %.3f differing)\n", m.oname, m.dt.name, m.stage, m.world, m.what,
               vg.ok ? "passes" : "FAILS", vg.maxdiff, vg.frac0, vb.ok ? "MISSED" : "caught", vb.maxdiff, vb.frac0);
        EXPECT(vg.ok, "the unmutated run must pass (%s)", m.what);
        EXPECT(!vb.ok, "the mutant '%s' (%s ZeRO-%d) was not caught", m.what, m.oname, m.stage);
    }
}

// (0d) checkpoints of every optimizer: full and sharded states resume exactly, reshard, cross the stages, and carry the state (a control without it differs)
static bool slurp_eq_from(const std::string & a, const std::string & b, size_t from) {
    auto slurp = [](const std::string & f) { std::vector<char> v; if (FILE * h = fopen(f.c_str(), "rb")) { char buf[4096]; size_t k; while ((k = fread(buf, 1, sizeof buf, h)) > 0) v.insert(v.end(), buf, buf + k); fclose(h); } return v; };
    const std::vector<char> x = slurp(a), y = slurp(b);
    return x.size() == y.size() && x.size() >= from && memcmp(x.data() + from, y.data() + from, x.size() - from) == 0;
}

static void test_resume_matrix() {
    printf("(0d) optimizer-state checkpoints, every optimizer: full + sharded round trips, resharding 2 -> 3, across stages, state control\n");
    matrix_dims();
    int n_cfg = 0;
    for (const optcfg & oc : OPTS) {
        g_lr = oc.lr;
        for (const dtcfg & dt : DTS) {
            for (int stage : { 1, 3 }) {
                if (stage == 3 && dt.t == GGML_TYPE_BF16 && !dt.master) continue;   // (stage 3 with stochastic rounding is covered by the matrix and the stage-1 row here)
                ++n_cfg;
                const std::string tag = std::string(oc.name) + " " + dt.name + " ZeRO-" + std::to_string(stage);
                const std::string full = std::string("/tmp/zero-rm-full-") + oc.name + dt.name + std::to_string(stage);
                const std::string shard = std::string("/tmp/zero-rm-shard-") + oc.name + dt.name + std::to_string(stage);
                run_opts base; base.opt = oc.o; base.ptype = dt.t; base.master = dt.master; base.mode = (zmode) stage; base.clip = 0.3f;
                const group_result ref = run_group(2, false, true, base, LLAMA_DP_SYNC_NONE);
                run_opts first = base; first.n_steps = STEPS / 2; first.save_state = full.c_str();
                run_opts fs = first; fs.save_state = shard.c_str(); fs.sharded_save = true;
                const group_result f1 = run_group(2, false, true, first, LLAMA_DP_SYNC_NONE), f2 = run_group(2, false, true, fs, LLAMA_DP_SYNC_NONE);
                bool ok = true;
                for (int r = 0; r < 2; ++r) ok = ok && ref.status[r] == 0 && f1.status[r] == 0 && f2.status[r] == 0;
                EXPECT(ok, "%s: the reference / save runs failed", tag.c_str());
                if (!ok) continue;
                auto resume = [&](const std::string & file, int world, bool skip_state) {
                    run_opts rs = base; rs.load_state = file.c_str(); rs.skip_state = skip_state; rs.start_step = STEPS / 2; rs.n_steps = STEPS - STEPS / 2;
                    return run_group(world, false, true, rs, LLAMA_DP_SYNC_NONE);
                };
                auto dist = [&](const group_result & g) {
                    double d = g.status[0] == 0 && !g.tr[0].w.empty() ? 0 : 1e30;
                    for (int s = 0; s < STEPS - STEPS / 2 && d < 1e29; ++s) d = std::max(d, max_abs_diff(g.tr[0].w[s], ref.tr[0].w[STEPS / 2 + s]));
                    return d;
                };
                const double d_full = dist(resume(full, 2, false)), d_shard = dist(resume(shard, 2, false)), d_none = dist(resume(full, 2, true));
                // the same world resumes EXACTLY: same state, same gradients, same arithmetic (a counter based RNG continues from the step counter)
                EXPECT(d_full == 0.0, "%s: full-state resume does not continue exactly (%.3e)", tag.c_str(), d_full);
                EXPECT(d_shard == 0.0, "%s: sharded-state resume does not continue exactly (%.3e)", tag.c_str(), d_shard);
                // the control: the same weights without the optimizer state must NOT continue the trajectory (so the state travels)
                const bool stateless = oc.o == GGML_OPT_OPTIMIZER_TYPE_SGD && dt.t == GGML_TYPE_F32;   // plain SGD on f32 keeps nothing but the step counter
                if (stateless) EXPECT(d_none == 0.0, "%s: plain SGD has no state, yet the weights alone do not continue the trajectory (%.3e)", tag.c_str(), d_none);
                else           EXPECT(d_none > 1e-6, "%s: restarting from the weights alone gives the same trajectory (%.3e): the state proves nothing", tag.c_str(), d_none);
                // a sharded state does not load into another world size
                const group_result refused = resume(shard, 3, false);
                int n_ref = 0; for (int r = 0; r < 3; ++r) n_ref += refused.status[r] == 6;
                EXPECT(n_ref == 3, "%s: a sharded state of 2 ranks was accepted by 3 ranks (%d refused)", tag.c_str(), n_ref);
                // a full state reshards: load into 3 ranks, write it again: the same payload
                const std::string again = full + ".again";
                run_opts rt = base; rt.load_state = full.c_str(); rt.n_steps = 0; rt.save_state = again.c_str();
                const group_result g3 = run_group(3, false, true, rt, LLAMA_DP_SYNC_NONE);
                bool ok3 = true; for (int r = 0; r < 3; ++r) ok3 = ok3 && g3.status[r] == 0;
                const bool same = ok3 && slurp_eq_from(full, again, 24);
                EXPECT(same, "%s: resharding the full state to 3 ranks changed it (or failed)", tag.c_str());
                remove(again.c_str()); remove((again + ".weights").c_str());
                printf("  %-34s resume full %s, sharded %s, no-state control moves %.2e, reshard 2->3 payload %s, sharded->3 ranks refused %d/3\n", tag.c_str(), d_full == 0.0 ? "exact" : "DIFF", d_shard == 0.0 ? "exact" : "DIFF", d_none, same ? "identical" : "DIFFERENT", n_ref);
                // across the stages: the full state of this stage loads under the other one and continues the trajectory
                if (dt.t == GGML_TYPE_F32 || dt.master) {
                    run_opts other = base; other.mode = stage == 1 ? ZERO3 : ZERO1; other.load_state = full.c_str(); other.start_step = STEPS / 2; other.n_steps = STEPS - STEPS / 2;
                    const group_result x = run_group(2, false, true, other, LLAMA_DP_SYNC_NONE);
                    const double dx = dist(x);
                    printf("  %-34s -> ZeRO-%d: continues the trajectory within %.2e\n", tag.c_str(), (int) other.mode, dx);
                    EXPECT(dx < (dt.t == GGML_TYPE_F32 ? 2e-5 : 1e-2), "%s: the state saved under ZeRO-%d does not continue under ZeRO-%d (%.3e)", tag.c_str(), stage, (int) other.mode, dx);
                }
                remove(full.c_str()); remove((full + ".weights").c_str()); remove((shard + ".weights").c_str());
                remove((shard + ".rank0of2").c_str()); remove((shard + ".rank1of2").c_str());
            }
        }
    }
    printf("  %d configurations\n", n_cfg);
    g_lr = LR;
}

// (0e) a dying rank under the new optimizers and stage 3
static void test_death_matrix() {
    printf("(0e) rank death under the new optimizers and ZeRO-3\n");
    matrix_dims();
    struct dcase { ggml_opt_optimizer_type o; zmode m; ggml_type t; const char * name; };
    const dcase cases[] = {
        { GGML_OPT_OPTIMIZER_TYPE_LION, ZERO1, GGML_TYPE_F32, "lion ZeRO-1" }, { GGML_OPT_OPTIMIZER_TYPE_ADAFACTOR, ZERO2, GGML_TYPE_F32, "adafactor ZeRO-2" },
        { GGML_OPT_OPTIMIZER_TYPE_ADAMW, ZERO3, GGML_TYPE_F32, "adamw ZeRO-3" }, { GGML_OPT_OPTIMIZER_TYPE_ADAMW8BIT, ZERO3, GGML_TYPE_BF16, "adamw8bit bf16 ZeRO-3" },
    };
    for (const dcase & c : cases) {
        run_opts o; o.opt = c.o; o.mode = c.m; o.ptype = c.t; o.die_rank = 1; o.die_step = 2;
        const group_result r = run_group(3, false, true, o);
        int failed = 0;
        for (int k = 0; k < 3; ++k) failed += r.status[k] != 0;
        printf("  %-24s exit codes %d %d %d\n", c.name, r.status[0], r.status[1], r.status[2]);
        EXPECT(failed == 3, "%s: a rank died and some ranks reported success", c.name);
    }
}

// (0f) stage 3 specifics: the parameter gather / set round trip, windows much smaller than a parameter
static void test_stage3_extras() {
    printf("(0f) ZeRO-3: small windows give the same answer; the gradient clip acts on the full gradient\n");
    matrix_dims();
    g_lr = 0.02f;
    run_opts a; a.mode = ZERO3; a.clip = 0.05f; a.window = 7;
    run_opts b = a; b.window = 0;
    const group_result wa = run_group(3, false, true, a), wb = run_group(3, false, true, b);
    double d = 0;
    for (int s = 0; s < STEPS && !wa.tr[0].w.empty() && !wb.tr[0].w.empty(); ++s) d = std::max(d, max_abs_diff(wa.tr[0].w[s], wb.tr[0].w[s]));
    printf("  windows of 7 floats vs one window: %.3e\n", d);
    EXPECT(wa.status[0] == 0 && wb.status[0] == 0 && d == 0.0, "the windowed stage-3 path differs from the single-window path (%.3e)", d);
    run_opts dpo; dpo.clip = 0.05f;
    const group_result dp = run_group(3, false, true, dpo, LLAMA_DP_SYNC_NONE);
    run_opts z = a; z.window = 0;
    const group_result zr = run_group(3, false, true, z, LLAMA_DP_SYNC_NONE);
    int n_clip = 0; double dn = 0, dw = 0;
    for (int s = 0; s < STEPS && !zr.tr[0].gnorm.empty() && !dp.tr[0].gnorm.empty(); ++s) {
        n_clip += dp.tr[0].gnorm[s] > 0.05f;
        dn = std::max(dn, (double) std::fabs(zr.tr[0].gnorm[s] - dp.tr[0].gnorm[s]) / std::max(1.0f, dp.tr[0].gnorm[s]));
        dw = std::max(dw, max_abs_diff(zr.tr[0].w[s], dp.tr[0].w[s]));
    }
    printf("  clipped steps %d of %d; global norm relative diff vs plain DP %.3e, weights %.3e\n", n_clip, STEPS, dn, dw);
    EXPECT(n_clip >= STEPS / 2 && dn < 1e-4 && dw < 2e-5, "stage 3 clipping differs from plain DP (clipped %d, norm %.3e, weights %.3e)", n_clip, dn, dw);

    // memory: the parameters a rank holds. Stage 2 keeps every parameter; stage 3 keeps its shard of each and gathers one full tensor around its use
    printf("(0g) ZeRO-3 memory: resident parameter shards + the gathered tensors alive at once, against ZeRO-2 (all parameters resident)\n");
    IN = 8; H = 24; OUT = 5; B = 4; DEPTH = 12;
    for (int world : { 2, 3, 4 }) {
        run_opts m2; m2.mode = ZERO2; run_opts m3; m3.mode = ZERO3;
        const group_result g2 = run_group(world, false, true, m2, LLAMA_DP_SYNC_NONE), g3 = run_group(world, false, true, m3, LLAMA_DP_SYNC_NONE);
        if (!g2.tr[0].zs_ok || !g3.tr[0].zs_ok) { EXPECT(false, "no memory statistics (%d ranks)", world); continue; }
        const ggml_opt_zero_stats & z2 = g2.tr[0].zs, & z3 = g3.tr[0].zs;
        const double all = (double) z2.param_bytes, res = (double) z3.param_bytes, peak = (double) z3.gather_peak_bytes, kept = (double) z3.gather_all_bytes;
        printf("  %d ranks: stage 2 holds %.0f B of parameters; stage 3 holds %.0f B (%.3f of them, 1/N = %.3f) + at most %.0f B gathered at once (all gathers together would be %.0f B); stage 3 peak %.0f B\n",
               world, all, res, res / all, 1.0 / world, peak, kept, res + peak);
        EXPECT(res < all, "stage 3 keeps %.0f B of parameters, stage 2 %.0f B (%d ranks)", res, all, world);
        EXPECT(res + peak < all, "stage 3 peak parameter memory %.0f B is not below stage 2's %.0f B (%d ranks)", res + peak, all, world);
        EXPECT(res <= all / world + 4.0 * 64, "the resident shard is not about 1/N of the parameters (%.0f of %.0f B, %d ranks)", res, all, world);
        EXPECT(peak > 0 && peak < kept / 2, "the gathered tensors are not released after use (peak %.0f B, all %.0f B)", peak, kept);
        EXPECT(res + peak < all / world + all / 4, "the peak is not about 1/N of the parameters plus a few blocks (%.0f B of %.0f B, %d ranks)", res + peak, all, world);
    }
    DEPTH = 0;
}

// per-rank memory, plain DP vs ZeRO-1 / 2 / 3 on a model large enough for the state to dominate (--bench WORLD)
static void bench(int world) {
    IN = H = 1024; OUT = 1024; B = 2; DEPTH = 16;   // 16 residual [1024,1024] layers: parameters dominate
    const struct { const char * name; zmode m; } cfgs[] = { { "plain-dp", PLAIN_DP }, { "zero1", ZERO1 }, { "zero2", ZERO2 }, { "zero3", ZERO3 } };
    for (auto & c : cfgs) {
        setenv("ZERO_BENCH_PRINT", c.name, 1);
        run_opts o; o.mode = c.m; o.clip = 1.0f;
        const group_result g = run_group(world, false, true, o, LLAMA_DP_SYNC_NONE);
        for (int r = 0; r < world; ++r) if (g.status[r] != 0) printf("rank %d of %s exited %d\n", r, c.name, g.status[r]);
    }
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    if (argc > 2 && !strcmp(argv[1], "--bench")) { bench(atoi(argv[2])); return 0; }
    // test-zero --only NAME runs one group (partition legacy resume death mutations rng matrix libmut ckpt deaths stage3); no argument runs all of them
    const char * only = argc > 2 && !strcmp(argv[1], "--only") ? argv[2] : nullptr;
    auto want = [&](const char * name) { return !only || !strcmp(only, name); };
    if (want("partition")) test_partition();
    if (want("legacy")) {
        test_equivalence(2, ZERO1, 0.0f);
        test_equivalence(2, ZERO2, 0.0f);
        test_equivalence(3, ZERO1, 0.05f);
        test_equivalence(3, ZERO2, 0.05f);
        test_equivalence(4, ZERO1, 0.05f);
        test_equivalence(4, ZERO2, 0.05f);
        test_equivalence(3, ZERO2, 0.05f, /*sgd =*/ true);
        test_equivalence(2, ZERO3, 0.0f);
        test_equivalence(3, ZERO3, 0.05f);
        test_equivalence(4, ZERO3, 0.05f);
    }
    if (want("resume")) test_resume();
    if (want("death")) test_rank_death();
    if (want("mutations")) test_mutations();
    if (want("rng")) {   // computes in this process (OpenMP / thread pool workers): run it in a child, so the groups that fork rank processes afterwards do not inherit a started thread pool (it deadlocks them)
        fflush(stdout);
        const pid_t c = fork();
        if (c == 0) { test_rng_shards(); fflush(stdout); _exit(g_fail ? 1 : 0); }
        int st = 0; waitpid(c, &st, 0);
        if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) { printf("  FAIL: the stochastic-rounding shard test failed\n"); ++g_fail; }
    }
    if (want("matrix")) test_matrix();
    if (want("libmut")) test_lib_mutants();
    if (want("ckpt")) test_resume_matrix();
    if (want("deaths")) test_death_matrix();
    if (want("stage3")) test_stage3_extras();
    printf("%s\n", g_fail == 0 ? "ALL PASS" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}
