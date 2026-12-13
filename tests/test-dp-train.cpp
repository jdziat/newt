// Data-parallel training (ggml_opt_set_data_parallel + src/llama-dp.cpp) over real processes on the loopback, CPU.
//
// A two-layer network is trained for STEPS AdamW steps three ways from the same initial weights:
//   single  one process, the combined batch of every step (WORLD micro-batches) accumulated in one optimizer period (opt_period = WORLD)
//   dp      WORLD forked processes ("ranks"), each on its own micro-batch of the step, the gradients averaged over the ranks before the step
//   dp-clip the same with global-norm clipping on (the clip must act on the REDUCED gradient, like the single process)
// and the parameters after every step are compared:
//   * single vs dp: equal to F32 rounding (the single process sums the micro-batch gradients in one accumulator, the group sums them in the hub's fixed order)
//   * rank r vs rank 0 inside dp: BIT-identical after every step (CRC of the parameters), with the verify mode checking it in the group itself
//   * the broadcast mode makes ranks identical even when one rank's step differs (a perturbed rank is overwritten by rank 0's parameters)
//   * the unreduced control (data parallel off, ranks on their own batches) drifts apart: the equivalence assertion can fail
// Mutation hooks for the RED half: DP_TEST_NO_REDUCE=1 skips the reduction in the rank callback (ranks then train on their own gradients only).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-opt.h"

#include "llama-collective.h"
#include "llama-dp.h"
#include "llama-tp.h"

#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); _exit(2); } } while (0)

static const int N = 16, B = 8, STEPS = 10;
static const float LR = 0.05f;

static ggml_opt_optimizer_type g_opt = GGML_OPT_OPTIMIZER_TYPE_ADAMW;   // DP_TEST_MATRIX: every optimizer
static ggml_type g_ptype = GGML_TYPE_F32;                               // ... and BF16 parameters (stochastic rounding): ranks must still be bit-identical
static bool g_sgd = false;   // set before the ranks fork: plain SGD, no weight decay (the update is then exactly lr * clipped gradient)

static ggml_opt_optimizer_params opt_pars(void *) {
    ggml_opt_optimizer_params p = ggml_opt_get_default_optimizer_params(nullptr);
    p.adamw.alpha = LR;
    p.adamw.wd    = 0.01f;
    p.sgd.alpha   = LR;
    p.sgd.wd      = 0.0f;
    p.lion.alpha = p.adafactor.alpha = p.adamw8bit.alpha = p.sgdm.alpha = g_opt == GGML_OPT_OPTIMIZER_TYPE_LION ? 0.005f : LR;
    p.lion.wd = p.adafactor.wd = p.adamw8bit.wd = p.sgdm.wd = 0.01f;
    return p;
}

// micro-batch `mb` of step `s` (WORLD micro-batches per step), deterministic
static void make_batch(int s, int mb, std::vector<float> & x, std::vector<float> & y) {
    std::mt19937 rng(1000 + s * 16 + mb);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    x.resize(N * B);
    y.resize(N * B);
    for (auto & v : x) v = nd(rng);
    for (int b = 0; b < B; ++b) for (int i = 0; i < N; ++i) y[b * N + i] = std::sin(x[b * N + i]) + 0.5f * x[b * N + (i + 1) % N];
}

// COLL_TOPOLOGY=star|ring|tree: the gradient all-reduce goes through the collective group (src/llama-collective.h) built on the dp communicator
static collective_group * g_coll = nullptr;

static bool coll_reduce(struct ggml_tensor * const * g, int n, void *) { return coll_dp_reduce_grads(g, n, g_coll); }

static bool noop_reduce(struct ggml_tensor * const *, int, void *) { return true; }   // the RED mutation: the gradients are not exchanged

struct trace {
    std::vector<std::vector<float>> w;   // both weight matrices after every step
    std::vector<uint32_t>           crc; // CRC of them
    std::vector<float>              loss;
    std::vector<float>              gnorm;
};

static std::vector<float> read(const ggml_tensor * t) {
    std::vector<float> v(ggml_nelements(t));
    if (t->type == GGML_TYPE_F32) { ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4); return v; }
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    ggml_get_type_traits(t->type)->to_float(raw.data(), v.data(), (int64_t) v.size());
    return v;
}
static void write_init(ggml_tensor * t, const std::vector<float> & v) {
    std::vector<uint8_t> raw(ggml_nbytes(t));
    if (t->type == GGML_TYPE_F32) memcpy(raw.data(), v.data(), raw.size());
    else if (t->type == GGML_TYPE_BF16) ggml_fp32_to_bf16_row(v.data(), (ggml_bf16_t *) raw.data(), (int64_t) v.size());
    else ggml_fp32_to_fp16_row(v.data(), (ggml_fp16_t *) raw.data(), (int64_t) v.size());
    ggml_backend_tensor_set(t, raw.data(), 0, raw.size());
}

// rank < 0: the single process (opt_period = world); else rank `rank` of `world` with the group dp (null = no reduction)
static trace train(int rank, int world, llama_dp * dp, float max_norm, bool perturb) {
    ggml_backend_t be_cpu = ggml_backend_cpu_init();
    ggml_backend_sched_t sched = ggml_backend_sched_new(&be_cpu, nullptr, 1, GGML_DEFAULT_GRAPH_SIZE, false, true);
    ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_tensor * w0 = ggml_new_tensor_2d(ctx_w, g_ptype, N, N);
    ggml_tensor * w1 = ggml_new_tensor_2d(ctx_w, g_ptype, N, N);
    ggml_set_name(w0, "w0"); ggml_set_name(w1, "w1");
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, be_cpu);
    {
        std::mt19937 rng(1234);
        std::normal_distribution<float> nd(0.0f, 0.3f);
        std::vector<float> v(N * N);
        for (auto & x : v) x = nd(rng);
        write_init(w0, v);
        for (auto & x : v) x = nd(rng);
        write_init(w1, v);
    }
    ggml_set_param(w0);
    ggml_set_param(w1);

    const size_t ctx_size = GGML_DEFAULT_GRAPH_SIZE * ggml_tensor_overhead() + 3 * ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true);
    ggml_context * ctx_c = ggml_init({ ctx_size, nullptr, true });
    ggml_tensor * x = ggml_new_tensor_2d(ctx_c, GGML_TYPE_F32, N, B);
    ggml_set_input(x);
    ggml_tensor * y = ggml_mul_mat(ctx_c, w1, ggml_tanh(ctx_c, ggml_mul_mat(ctx_c, w0, x)));
    ggml_set_output(y);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx_c, GGML_DEFAULT_GRAPH_SIZE, true);
    ggml_build_forward_expand(gf, y);

    ggml_opt_params op = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR);
    op.get_opt_pars  = opt_pars;
    op.optimizer     = g_sgd ? GGML_OPT_OPTIMIZER_TYPE_SGD : g_opt;
    op.sr_seed       = 7;
    op.q8_block      = 32;
    op.opt_period    = rank < 0 ? world : 1;
    op.max_grad_norm = max_norm;
    ggml_opt_context_t opt = ggml_opt_init(op);
    ggml_opt_set_reuse_graphs(opt, true);
    if (dp) {
        // one ud serves both callbacks (the dp, for the parameter sync), so the collective reduce reaches its group through g_coll
        ggml_opt_set_data_parallel(opt, getenv("DP_TEST_NO_REDUCE") ? noop_reduce : g_coll ? coll_reduce : llama_dp_reduce_grads,
                                   dp->cfg.param_sync == LLAMA_DP_SYNC_NONE ? nullptr : llama_dp_post_step, dp);
    }

    trace tr;
    for (int s = 0; s < STEPS; ++s) {
        const int n_mb = rank < 0 ? world : 1;
        for (int k = 0; k < n_mb; ++k) {
            const int mb = rank < 0 ? k : rank;
            std::vector<float> bx, by;
            make_batch(s, mb, bx, by);
            ggml_opt_prepare_alloc(opt, ctx_c, gf, x, y);
            ggml_opt_alloc(opt, true);
            CHECK(!ggml_opt_alloc_failed(opt));
            ggml_backend_tensor_set(ggml_opt_inputs(opt), bx.data(), 0, bx.size() * 4);
            ggml_backend_tensor_set(ggml_opt_labels(opt), by.data(), 0, by.size() * 4);
            ggml_opt_result_t res = ggml_opt_result_init();
            ggml_opt_eval(opt, res);
            CHECK(ggml_opt_last_compute_status(opt) == GGML_STATUS_SUCCESS);
            double l = 0;
            ggml_opt_result_loss(res, &l, nullptr);
            ggml_opt_result_free(res);
            if (k == n_mb - 1) tr.loss.push_back((float) l);
        }
        if (perturb && rank == 1) {
            // a rank whose step landed differently (different hardware): one parameter moves by an ulp-scale amount
            std::vector<float> pw = read(w1);
            pw[0] += 1e-6f;
            write_init(w1, pw);
        }
        std::vector<float> a = read(w0), b = read(w1);
        a.insert(a.end(), b.begin(), b.end());
        uint32_t crc = tp_crc32c(0, a.data(), a.size() * 4);
        tr.w.push_back(a);
        tr.crc.push_back(crc);
        const float gn = ggml_opt_grad_norm(opt);
        tr.gnorm.push_back(gn);
    }
    ggml_opt_free(opt);
    ggml_free(ctx_c);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    ggml_backend_sched_free(sched);
    ggml_backend_free(be_cpu);
    return tr;
}

// ---- one rank = one forked process; its trace goes back through a pipe -------------------------------------------------------------------------
static void write_all(int fd, const void * p, size_t n) { const char * c = (const char *) p; while (n) { ssize_t k = write(fd, c, n); if (k <= 0) _exit(3); c += k; n -= (size_t) k; } }
static void read_all(int fd, void * p, size_t n) { char * c = (char *) p; while (n) { ssize_t k = read(fd, c, n); if (k <= 0) { fprintf(stderr, "short read\n"); exit(4); } c += k; n -= (size_t) k; } }

static void send_trace(int fd, const trace & t) {
    uint32_t n = (uint32_t) t.w.size(), m = (uint32_t) t.w[0].size();
    write_all(fd, &n, 4); write_all(fd, &m, 4);
    for (auto & v : t.w) write_all(fd, v.data(), m * 4);
    write_all(fd, t.crc.data(), n * 4);
    write_all(fd, t.loss.data(), n * 4);
    write_all(fd, t.gnorm.data(), n * 4);
}
static trace recv_trace(int fd) {
    uint32_t n, m;
    read_all(fd, &n, 4); read_all(fd, &m, 4);
    trace t;
    t.w.resize(n);
    for (auto & v : t.w) { v.resize(m); read_all(fd, v.data(), m * 4); }
    t.crc.resize(n); t.loss.resize(n); t.gnorm.resize(n);
    read_all(fd, t.crc.data(), n * 4); read_all(fd, t.loss.data(), n * 4); read_all(fd, t.gnorm.data(), n * 4);
    return t;
}

// runs `world` ranks; returns their traces (rank order) and the exit status of every child
static std::vector<trace> run_group(int world, int sync, float max_norm, bool use_dp, bool perturb, std::vector<int> & status, bool single = false) {
    // single: ONE child trains the combined batch (opt_period = world) with no group; a child, because the parent must stay free of ggml threads before it forks
    uint16_t port = 0;
    int lfd = tp_listen(0, &port);
    CHECK(lfd >= 0);
    const int n_children = single ? 1 : world;
    std::vector<int> pipes(n_children);
    std::vector<pid_t> pids(n_children);
    for (int r = 0; r < n_children; ++r) {
        int fds[2];
        CHECK(pipe(fds) == 0);
        pid_t pid = fork();
        CHECK(pid >= 0);
        if (pid == 0) {
            close(fds[0]);
            llama_dp * dp = nullptr;
            if (single) {
                close(lfd);
            } else if (use_dp) {
                llama_dp_config c;
                c.rank = r; c.world = world; c.timeout_ms = 60000; c.connect_timeout_ms = 30000;
                c.param_sync = getenv("DP_TEST_NO_REDUCE") ? LLAMA_DP_SYNC_NONE : sync;   // the mutation must reach the equivalence assertion, not the verify check
                if (r == 0) c.listen_fd = lfd; else { close(lfd); c.hub = "127.0.0.1:" + std::to_string(port); }
                dp = llama_dp_create(c);
                CHECK(dp != nullptr);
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
            trace t = train(single ? -1 : r, world, dp, max_norm, perturb);
            send_trace(fds[1], t);
            close(fds[1]);
            if (dp) llama_dp_destroy(dp);
            _exit(0);
        }
        close(fds[1]);
        pipes[r] = fds[0];
        pids[r] = pid;
    }
    close(lfd);
    std::vector<trace> out;
    status.assign(n_children, 0);
    for (int r = 0; r < n_children; ++r) {
        // a rank that failed closes its pipe without sending: collect the status first for it
        uint32_t n = 0;
        ssize_t k = read(pipes[r], &n, 4);
        if (k == 4) {
            uint32_t m;
            read_all(pipes[r], &m, 4);
            trace t;
            t.w.resize(n);
            for (auto & v : t.w) { v.resize(m); read_all(pipes[r], v.data(), m * 4); }
            t.crc.resize(n); t.loss.resize(n); t.gnorm.resize(n);
            read_all(pipes[r], t.crc.data(), n * 4); read_all(pipes[r], t.loss.data(), n * 4); read_all(pipes[r], t.gnorm.data(), n * 4);
            out.push_back(std::move(t));
        } else {
            out.push_back(trace{});
        }
        close(pipes[r]);
        int st = 0;
        waitpid(pids[r], &st, 0);
        status[r] = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
    }
    return out;
}

static double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, (double) std::fabs(a[i] - b[i]));
    return m;
}

static int g_fail = 0;
#define EXPECT(c, ...) do { if (!(c)) { printf("  FAIL: "); printf(__VA_ARGS__); printf("\n"); g_fail++; } } while (0)

static void test_equivalence(int world, float max_norm, const char * label) {
    printf("%s (world %d)\n", label, world);
    ggml_backend_load_all();
    std::vector<int> st1;
    const trace single = run_group(world, 0, max_norm, false, false, st1, /*single =*/ true)[0];
    EXPECT(st1[0] == 0, "the single-process reference exited with %d", st1[0]);

    std::vector<int> st;
    const std::vector<trace> dp = run_group(world, LLAMA_DP_SYNC_VERIFY, max_norm, true, false, st);
    for (int r = 0; r < world; ++r) EXPECT(st[r] == 0, "rank %d exited with %d", r, st[r]);
    if (g_fail) return;

    double worst = 0;
    for (int s = 0; s < STEPS; ++s) worst = std::max(worst, max_abs_diff(single.w[s], dp[0].w[s]));
    // bit identity across ranks, every step
    int n_bit = 0;
    for (int s = 0; s < STEPS; ++s) {
        for (int r = 1; r < world; ++r) n_bit += dp[r].crc[s] != dp[0].crc[s];
    }
    printf("  single vs dp: max |w diff| over %d steps = %.3e (tolerance 1e-5)\n", STEPS, worst);
    printf("  ranks bit-identical after every step: %s (%d mismatching CRCs)\n", n_bit == 0 ? "yes" : "NO", n_bit);
    printf("  loss single %.6f -> %.6f, dp rank0 %.6f -> %.6f\n", single.loss.front(), single.loss.back(), dp[0].loss.front(), dp[0].loss.back());
    printf("  grad norm at the last step: single %.6f, dp %.6f\n", single.gnorm.back(), dp[0].gnorm.back());
    // F32 parameters: the group and the single process agree to F32 rounding. BF16 / F16: the summation order of the gradients flips a rounding decision on a few elements (one ulp)
    EXPECT(worst < (g_ptype == GGML_TYPE_F32 ? 1e-5 : 2e-2), "dp trajectory leaves the single-process one (%.3e)", worst);
    EXPECT(n_bit == 0, "ranks differ");
    EXPECT(std::fabs(single.gnorm.back() - dp[0].gnorm.back()) < 1e-5f * std::max(1.0f, single.gnorm.back()), "global gradient norm differs");
    EXPECT(single.loss.back() < single.loss.front(), "no learning");
}

// every optimizer x {F32, BF16 + stochastic rounding}: real forked ranks, gradients all-reduced, the ranks' parameters bit-identical after every step
static void test_matrix() {
    const ggml_opt_optimizer_type opts[] = { GGML_OPT_OPTIMIZER_TYPE_ADAMW, GGML_OPT_OPTIMIZER_TYPE_SGDM, GGML_OPT_OPTIMIZER_TYPE_LION, GGML_OPT_OPTIMIZER_TYPE_ADAFACTOR, GGML_OPT_OPTIMIZER_TYPE_ADAMW8BIT };
    for (ggml_type t : { GGML_TYPE_F32, GGML_TYPE_BF16 }) {
        for (auto o : opts) {
            g_opt = o; g_ptype = t;
            char label[96];
            snprintf(label, sizeof(label), "matrix: %s, %s parameters", ggml_opt_optimizer_name(o), ggml_type_name(t));
            test_equivalence(2, 0.5f, label);
        }
    }
    g_opt = GGML_OPT_OPTIMIZER_TYPE_ADAMW; g_ptype = GGML_TYPE_F32;
}

// the control: ranks on their own batches WITHOUT the reduction must diverge from the single process (so the equivalence above can fail)
static void test_unreduced_control() {
    printf("unreduced control (ranks do not exchange gradients)\n");
    std::vector<int> st1;
    const trace single = run_group(2, 0, 0.0f, false, false, st1, /*single =*/ true)[0];
    std::vector<int> st;
    const std::vector<trace> own = run_group(2, LLAMA_DP_SYNC_NONE, 0.0f, /*use_dp =*/ false, false, st);
    for (int r = 0; r < 2; ++r) EXPECT(st[r] == 0, "rank %d exited with %d", r, st[r]);
    double d_single = 0, d_ranks = 0;
    for (int s = 0; s < STEPS; ++s) {
        d_single = std::max(d_single, max_abs_diff(single.w[s], own[0].w[s]));
        d_ranks  = std::max(d_ranks,  max_abs_diff(own[1].w[s], own[0].w[s]));
    }
    printf("  rank 0 alone vs single: %.3e, rank 1 vs rank 0: %.3e (both must be far above the 1e-5 equivalence tolerance)\n", d_single, d_ranks);
    EXPECT(d_single > 1e-3 && d_ranks > 1e-3, "the control does not diverge: the equivalence test would not notice a missing reduction");
}

static void test_param_sync_modes() {
    printf("param sync: a rank whose step differs\n");
    {
        std::vector<int> st;
        run_group(2, LLAMA_DP_SYNC_VERIFY, 0.0f, true, /*perturb =*/ true, st);
        // verify mode: the perturbed rank makes the next collective fail on both ranks (exit status 2: the CHECK on the compute status)
        EXPECT(st[0] != 0 && st[1] != 0, "verify did not catch a perturbed rank (exit %d, %d)", st[0], st[1]);
        printf("  verify: perturbed rank detected (exit %d, %d)\n", st[0], st[1]);
    }
    {
        std::vector<int> st;
        const std::vector<trace> t = run_group(2, LLAMA_DP_SYNC_BROADCAST, 0.0f, true, /*perturb =*/ true, st);
        EXPECT(st[0] == 0 && st[1] == 0, "broadcast: exit %d, %d", st[0], st[1]);
        if (st[0] == 0 && st[1] == 0) {
            // the perturbation is applied AFTER the step and BEFORE the checksum of the trace, so the rank's trace shows it; the NEXT step's broadcast heals it
            int healed = 0;
            for (int s = 0; s + 1 < STEPS; ++s) {
                // after the broadcast of step s+1 both ranks hold rank 0's parameters (plus rank 1's perturbation of that step): compare the weights ignoring the 1 element
                healed += max_abs_diff(t[0].w[s + 1], t[1].w[s + 1]) < 2e-6;
            }
            printf("  broadcast: rank 1 within the perturbation of rank 0 after %d of %d steps\n", healed, STEPS - 1);
            EXPECT(healed == STEPS - 1, "broadcast did not keep the ranks together");
        }
    }
}

// SGD (update = lr * coeff * g): the global-norm clip bounds the norm of the step, computed on the REDUCED gradient, and every rank takes the same step
static void test_update_bound(int world, float clip) {
    printf("SGD update-norm bound, clip %.3g (world %d)\n", (double) clip, world);
    g_sgd = true;
    std::vector<int> st1, st;
    const trace single = run_group(world, 0, clip, false, false, st1, /*single =*/ true)[0];
    const std::vector<trace> dp = run_group(world, LLAMA_DP_SYNC_VERIFY, clip, true, false, st);
    const trace free_single = run_group(world, 0, 0.0f, false, false, st1, /*single =*/ true)[0];
    g_sgd = false;
    for (int r = 0; r < world; ++r) EXPECT(st[r] == 0, "rank %d exited with %d", r, st[r]);
    if (g_fail) return;
    int n_clipped = 0, n_exact = 0, n_free_over = 0;
    for (int s = 1; s < STEPS; ++s) {
        double sq = 0, sq_free = 0;
        for (size_t i = 0; i < dp[0].w[s].size(); ++i) {
            const double d = (double) dp[0].w[s][i] - dp[0].w[s - 1][i];
            sq += d * d;
            const double df = (double) free_single.w[s][i] - free_single.w[s - 1][i];
            sq_free += df * df;
        }
        const double U = std::sqrt(sq), bound = (double) LR * clip;
        EXPECT(U <= bound * 1.001, "step %d: update norm %.6g exceeds lr * clip = %.6g", s, U, bound);
        // the raw gradient norm (the clip's input) says whether the clip acted: then the update is exactly the bound
        const double expect = (double) LR * std::min((double) dp[0].gnorm[s], (double) clip);
        EXPECT(std::fabs(U - expect) <= 2e-3 * expect, "step %d: update norm %.6g, expected lr * min(||g||, clip) = %.6g", s, U, expect);
        n_clipped += dp[0].gnorm[s] > clip;
        n_exact   += std::fabs(U - bound) <= 2e-3 * bound;
        n_free_over += std::sqrt(sq_free) > bound * 1.5;
    }
    int n_bit = 0;
    for (int s = 0; s < STEPS; ++s) for (int r = 1; r < world; ++r) n_bit += dp[r].crc[s] != dp[0].crc[s];
    printf("  %d of %d steps clipped, update norm == lr * clip on %d of them; the unclipped control exceeds the bound by > 1.5x on %d steps; ranks bit-identical: %s\n",
           n_clipped, STEPS - 1, n_exact, n_free_over, n_bit == 0 ? "yes" : "NO");
    EXPECT(n_clipped >= (STEPS - 1) / 2, "the clip must act on most steps for the bound to mean anything (%d)", n_clipped);
    EXPECT(n_free_over >= (STEPS - 1) / 2, "the unclipped control must break the bound, or the bound proves nothing (%d)", n_free_over);
    EXPECT(n_bit == 0, "ranks differ");
    double worst = 0;
    for (int s = 0; s < STEPS; ++s) worst = std::max(worst, max_abs_diff(single.w[s], dp[0].w[s]));
    EXPECT(worst < 1e-5, "dp vs single (SGD, clipped): %.3e", worst);
}

int main() {
    ggml_backend_load_all();
    if (getenv("DP_TEST_MATRIX")) {
        test_matrix();
        printf("%s\n", g_fail == 0 ? "ALL PASS" : "FAILED");
        return g_fail == 0 ? 0 : 1;
    }
    test_update_bound(2, 0.05f);
    test_update_bound(3, 0.05f);
    test_equivalence(2, 0.0f, "equivalence, no clipping");
    test_equivalence(2, 0.05f, "equivalence, global-norm clipping 0.05 (acts on every step: the norms are 0.25 to 2)");
    test_equivalence(3, 0.0f, "equivalence, three ranks");
    test_unreduced_control();
    test_param_sync_modes();
    printf("%s\n", g_fail == 0 ? "ALL PASS" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}
