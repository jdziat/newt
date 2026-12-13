// Durable distributed checkpoints of a ZeRO run (P3a/P3b), CPU, forked loopback ranks.
//
//   resume      every optimizer x parameter dtype x ZeRO stage x world size: N steps, a distributed checkpoint, a FRESH group of processes that loads it and trains N more
//               steps, against 2N uninterrupted steps: the parameters after EVERY step are byte-identical. The RED half: the same resume with the optimizer slices dropped
//               differs wherever the optimizer has state. DIST_CKPT_MATRIX=full runs the whole Cartesian product (weekly); the default is a pairwise cover (nightly:
//               every optimizer, every dtype, every stage and every world size meets every other value at least once; checked by the test itself).
//   kill        each rank is killed (_exit) at each phase of the publication (before / during the file, after it closed, after it was reported, and on the coordinator
//               after verification, after the manifest, before and after the rename): `latest` always selects ONE complete checkpoint that verifies in full, a kill
//               before the rename leaves the previous step, and a fresh group resumed from what `latest` selected finishes byte-identically to the uninterrupted run
//   fencing     a rank of an older generation cannot join the group; a rank whose generation differs at the save is refused
//   control     a checkpoint with a file missing / corrupt is refused; the corrupt newest falls back to the older one; a different world size is refused
//   rng         the optimizer's generator is part of the state: restored it replays the shuffle, left out it differs
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-opt.h"

#include "llama-ckpt-dist.h"
#include "llama-ckpt-opt.h"
#include "llama-dp.h"
#include "llama-hash.h"
#include "llama-tp.h"

#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)
#define CHECKM(c, m) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s: %s\n", __FILE__, __LINE__, #c, std::string(m).c_str()); ++g_fail; } } while (0)

static const int N = 16;   // w0, w1, w2: [N,N]
static const float LR = 0.05f;

static ggml_opt_optimizer_params opt_pars(void *) {
    ggml_opt_optimizer_params p = ggml_opt_get_default_optimizer_params(nullptr);
    p.adamw.alpha = p.lion.alpha = p.adafactor.alpha = p.adamw8bit.alpha = p.sgdm.alpha = LR;
    p.adamw.wd = p.lion.wd = p.adafactor.wd = p.adamw8bit.wd = p.sgdm.wd = 0.01f;
    p.sgd.alpha = LR; p.sgd.wd = 0.0f;
    p.sgdm.momentum = 0.9f; p.lion.beta2 = 0.99f; p.adamw.beta2 = p.adamw8bit.beta2 = 0.99f;
    return p;
}

static void make_batch(int step, int rank, std::vector<float> & x, std::vector<float> & y) {
    const int B = 4;
    std::mt19937 rng(7000 + step * 16 + rank);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    x.resize(N * B); y.resize(N * B);
    for (auto & v : x) v = nd(rng);
    for (int b = 0; b < B; ++b) for (int i = 0; i < N; ++i) y[b * N + i] = std::sin(x[b * N + i]) + 0.5f * x[b * N + (i + 1) % N];
}

static void put_init(ggml_tensor * t, const std::vector<float> & f) {
    std::vector<uint8_t> raw(ggml_nbytes(t));
    if (t->type == GGML_TYPE_F32) memcpy(raw.data(), f.data(), raw.size());
    else if (t->type == GGML_TYPE_BF16) ggml_fp32_to_bf16_row(f.data(), (ggml_bf16_t *) raw.data(), (int64_t) f.size());
    else ggml_fp32_to_fp16_row(f.data(), (ggml_fp16_t *) raw.data(), (int64_t) f.size());
    ggml_backend_tensor_set(t, raw.data(), 0, raw.size());
}

// ---------------------------------------------------------------------------------------------------------------------------------
// one rank
// ---------------------------------------------------------------------------------------------------------------------------------
struct spec {
    int  stage = 2, world = 3;
    ggml_opt_optimizer_type opt = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    ggml_type ptype = GGML_TYPE_F32;
    bool master = false;
    int  from = 0, to = 2;                // steps [from, to)
    std::string load_dir;                 // resume from this checkpoint directory
    bool        skip_state = false;       // RED control: load the parameters only
    std::string root;                     // save into this root
    std::vector<int> save_at;             // steps at which to save (after that step completed)
    int  keep_last = 0;
    std::string out;                      // per-rank result files <out>.r<rank>
    int  kill_rank = -1; int kill_step = -1; std::string kill_phase;   // _exit(9) at that phase of the save at kill_step
    std::vector<uint64_t> gen;            // per rank generation (default 7)
    int  timeout_ms = 20000;
    int  connect_ms = 20000;
};

static uint64_t gen_of(const spec & s, int r) { return r < (int) s.gen.size() ? s.gen[(size_t) r] : 7; }
static sckp_identity identity_of(const spec & s, const std::vector<ggml_tensor *> & params) {
    sckp_identity id;
    id.model_id = sckp_model_id(params);
    id.config_hash = sckp_hash_config({ { "opt", ggml_opt_optimizer_name(s.opt) }, { "dtype", ggml_type_name(s.ptype) }, { "master", s.master ? "1" : "0" } });
    id.world_size = s.world;
    id.layout = "zero" + std::to_string(s.stage);
    return id;
}

// result file: u32 nsteps, then per step u32 crc, then the final parameters (raw bytes of every tensor)
static int rank_main(const spec & s, int rank, int lfd, uint16_t port) {
    ggml_backend_load_all();
    ggml_backend_t be = ggml_backend_cpu_init();
    llama_dp_config c;
    c.rank = rank; c.world = s.world; c.timeout_ms = s.timeout_ms; c.connect_timeout_ms = s.connect_ms; c.param_sync = LLAMA_DP_SYNC_NONE; c.generation = gen_of(s, rank);
    if (rank == 0) c.listen_fd = lfd; else { close(lfd); c.hub = "127.0.0.1:" + std::to_string(port); }
    llama_dp * dp = llama_dp_create(c);
    if (!dp) return 4;
    ggml_backend_sched_t sched = ggml_backend_sched_new(&be, nullptr, 1, GGML_DEFAULT_GRAPH_SIZE, false, true);
    ggml_context * ctx_w = ggml_init({ 8 * ggml_tensor_overhead(), nullptr, true });
    ggml_tensor * w0 = ggml_new_tensor_2d(ctx_w, s.ptype, N, N), * w1 = ggml_new_tensor_2d(ctx_w, s.ptype, N, N), * b = ggml_new_tensor_2d(ctx_w, s.ptype, N, N);
    ggml_set_name(w0, "w0"); ggml_set_name(w1, "w1"); ggml_set_name(b, "w2");
    ggml_backend_buffer_t bufw = ggml_backend_alloc_ctx_tensors(ctx_w, be);
    {
        std::mt19937 rng(99);
        std::normal_distribution<float> nd(0.0f, 0.3f);
        for (ggml_tensor * t : { w0, w1, b }) { std::vector<float> v((size_t) ggml_nelements(t)); for (auto & x : v) x = nd(rng); put_init(t, v); }
    }
    const std::vector<ggml_tensor *> params = { w0, w1, b };
    for (ggml_tensor * t : params) ggml_set_param(t);

    ggml_opt_params op = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR);
    op.get_opt_pars = opt_pars; op.optimizer = s.opt; op.opt_period = 1; op.max_grad_norm = 0.0f;
    op.master_weights = s.master ? GGML_OPT_MASTER_FP32 : GGML_OPT_MASTER_NONE; op.sr_seed = 12345; op.q8_block = 32;
    ggml_opt_context_t opt = ggml_opt_init(op);
    ggml_opt_set_reuse_graphs(opt, true);
    if (!llama_dp_zero_install(opt, dp, s.stage, 0, nullptr)) return 5;

    const sckp_identity id = identity_of(s, params);
    if (!s.load_dir.empty()) {
        std::string why;
        if (s.skip_state) {   // the parameters only, from rank 0's file; the optimizer restarts (from step `from`'s counter, as a TP resume without moments did)
            sckp_manifest m; std::string mine;
            if (!sckp_dist_open(s.load_dir, id, rank, &m, &mine, &why)) { fprintf(stderr, "LOAD: %s\n", why.c_str()); return 6; }
            sckp_file_reader r0; std::string f0;
            for (auto & f : m.files) if (f.rank == 0) f0 = s.load_dir + "/" + f.name;
            if (!r0.open(f0, &why) || !sckp_read_params(r0, params, &why)) { fprintf(stderr, "LOAD: %s\n", why.c_str()); return 6; }
            ggml_opt_state_allow_missing(opt, true);
            ggml_opt_state_set_iter(opt, 0);
        } else if (!llama_dp_ckpt_load(opt, dp, s.load_dir, id, params, nullptr, &why)) {
            fprintf(stderr, "LOAD_REFUSED %s\n", why.c_str());
            return 6;
        }
    }
    ggml_context * ctx_c = ggml_init({ GGML_DEFAULT_GRAPH_SIZE * ggml_tensor_overhead() + 3 * ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true), nullptr, true });
    ggml_tensor * x = ggml_new_tensor_2d(ctx_c, GGML_TYPE_F32, N, 4);
    ggml_set_input(x);
    const bool z3 = s.stage == 3;
    auto use = [&](ggml_tensor * w) { return z3 ? ggml_opt_zero_param(opt, ctx_c, w) : w; };
    ggml_tensor * y = ggml_mul_mat(ctx_c, use(b), ggml_tanh(ctx_c, ggml_mul_mat(ctx_c, use(w1), ggml_tanh(ctx_c, ggml_mul_mat(ctx_c, use(w0), x)))));
    ggml_set_output(y);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx_c, GGML_DEFAULT_GRAPH_SIZE, true);
    ggml_build_forward_expand(gf, y);
    if (z3) { ggml_backend_buffer_free(bufw); bufw = nullptr; }   // the shards own the values now

    auto read_all = [&]() {
        std::vector<uint8_t> all;
        for (ggml_tensor * t : params) {
            std::vector<uint8_t> raw(ggml_nbytes(t));
            if (z3) { if (!ggml_opt_zero_param_get(opt, t, raw.data())) _exit(10); } else ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
            all.insert(all.end(), raw.begin(), raw.end());
        }
        return all;
    };
    std::vector<uint32_t> crcs;
    int rc = 0;
    for (int st = s.from; st < s.to && rc == 0; ++st) {
        std::vector<float> bx, by;
        make_batch(st, rank, bx, by);
        ggml_opt_prepare_alloc(opt, ctx_c, gf, x, y);
        ggml_opt_alloc(opt, true);
        ggml_backend_tensor_set(ggml_opt_inputs(opt), bx.data(), 0, bx.size() * 4);
        ggml_backend_tensor_set(ggml_opt_labels(opt), by.data(), 0, by.size() * 4);
        ggml_opt_result_t res = ggml_opt_result_init();
        ggml_opt_eval(opt, res);
        ggml_opt_result_free(res);
        if (ggml_opt_last_compute_status(opt) != GGML_STATUS_SUCCESS) { rc = 3; break; }
        const auto all = read_all();
        crcs.push_back(tp_crc32c(0, all.data(), all.size()));
        const int done = st + 1;
        for (int sa : s.save_at) {
            if (sa != done) continue;
            llama_dp_ckpt_args a;
            a.root = s.root; a.keep_last = s.keep_last; a.step = done; a.id = id; a.params = params; a.zero3 = z3;
            a.meta["lr_step"] = std::to_string(done);
            if (s.kill_rank == rank && s.kill_step == done) {
                a.hook = [&](int r, const char * ph) { if (r == s.kill_rank && s.kill_phase == ph) _exit(9); return true; };
            }
            std::string dir, why;
            if (!llama_dp_ckpt_save(opt, dp, a, &dir, &why)) { fprintf(stderr, "rank %d SAVE_FAILED %s\n", rank, why.c_str()); rc = 7; }
        }
    }
    if (rc == 0 && !s.out.empty()) {
        const auto all = read_all();
        if (FILE * f = fopen((s.out + ".r" + std::to_string(rank)).c_str(), "wb")) {
            const uint32_t n = (uint32_t) crcs.size();
            fwrite(&n, 4, 1, f); fwrite(crcs.data(), 4, n, f); fwrite(all.data(), 1, all.size(), f); fclose(f);
        }
    }
    ggml_opt_free(opt);
    ggml_free(ctx_c);
    if (bufw) ggml_backend_buffer_free(bufw);
    ggml_free(ctx_w);
    ggml_backend_sched_free(sched);
    llama_dp_destroy(dp);
    ggml_backend_free(be);
    return rc;
}

// the parent never computes before it forks (a started thread pool deadlocks forked children)
static std::vector<int> run_group(const spec & s) {
    uint16_t port = 0;
    const int lfd = tp_listen(0, &port);
    if (lfd < 0) { fprintf(stderr, "listen failed\n"); exit(2); }
    std::vector<pid_t> pids;
    for (int r = 0; r < s.world; ++r) {
        const pid_t pid = fork();
        if (pid < 0) exit(2);
        if (pid == 0) { if (r != 0) { /* leaves close the hub's socket inside rank_main */ } _exit(rank_main(s, r, lfd, port)); }
        pids.push_back(pid);
    }
    close(lfd);
    std::vector<int> status;
    for (pid_t p : pids) { int st = 0; waitpid(p, &st, 0); status.push_back(WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st)); }
    return status;
}

struct result { std::vector<uint32_t> crc; std::vector<uint8_t> params; bool ok = false; };
static result read_result(const std::string & out, int rank) {
    result r;
    FILE * f = fopen((out + ".r" + std::to_string(rank)).c_str(), "rb");
    if (!f) return r;
    uint32_t n = 0;
    if (fread(&n, 4, 1, f) == 1) {
        r.crc.resize(n);
        if (fread(r.crc.data(), 4, n, f) == n) {
            uint8_t buf[4096]; size_t k;
            while ((k = fread(buf, 1, sizeof buf, f)) > 0) r.params.insert(r.params.end(), buf, buf + k);
            r.ok = true;
        }
    }
    fclose(f);
    return r;
}
static bool all_ok(const std::vector<int> & st) { for (int s : st) if (s != 0) return false; return true; }
static std::string tmpdir() { char t[] = "/tmp/dist-ckpt-XXXXXX"; if (!mkdtemp(t)) abort(); return t; }

// ---------------------------------------------------------------------------------------------------------------------------------
// resume matrix
// ---------------------------------------------------------------------------------------------------------------------------------
struct dtcfg { ggml_type t; bool master; const char * name; };
static const dtcfg DTS[] = { { GGML_TYPE_F32, false, "f32" }, { GGML_TYPE_BF16, false, "bf16+sr" }, { GGML_TYPE_BF16, true, "bf16+master" }, { GGML_TYPE_F16, false, "f16+sr" }, { GGML_TYPE_F16, true, "f16+master" } };
static const int NDT = 5;

struct mcase { int o, d, stage, world; };

// MeqMuon / NorMuon orthogonalise WHOLE matrices: ZeRO refuses them (ggml_opt_init: a shard would step a different algorithm), so they are not part of the ZeRO resume matrix.
// Their resume is covered where they run: per-rank state files of the expert-parallel trainer (test-qwen4exp-ep-train, ep_optstate).
static bool zero_optimizer(int o) { return o != GGML_OPT_OPTIMIZER_TYPE_MEQMUON && o != GGML_OPT_OPTIMIZER_TYPE_NORMUON && o != GGML_OPT_OPTIMIZER_TYPE_RESQADAM; }
static int n_zero_optimizers() { int n = 0; for (int o = 0; o < GGML_OPT_OPTIMIZER_TYPE_COUNT; ++o) { n += zero_optimizer(o); } return n; }

static std::vector<mcase> matrix_cases(bool full) {
    std::vector<mcase> v;
    const int NO = GGML_OPT_OPTIMIZER_TYPE_COUNT;
    if (full) {
        for (int o = 0; o < NO; ++o) if (zero_optimizer(o)) for (int d = 0; d < NDT; ++d) for (int st = 1; st <= 3; ++st) for (int w = 2; w <= 3; ++w) v.push_back({ o, d, st, w });
    } else {
        int k = 0;
        for (int o = 0; o < NO; ++o) if (zero_optimizer(o)) { for (int d = 0; d < NDT; ++d) v.push_back({ o, d, 1 + (k + d) % 3, 2 + (k + d) % 2 }); ++k; }
    }
    return v;
}

// pairwise cover of the dimensions (optimizer, dtype, stage, world)
static bool covers_pairwise(const std::vector<mcase> & cs) {
    const int dims[4] = { n_zero_optimizers(), NDT, 3, 2 };
    for (int i = 0; i < 4; ++i) for (int j = i + 1; j < 4; ++j) {
        std::set<std::pair<int, int>> have;
        for (auto & c : cs) { const int val[4] = { c.o, c.d, c.stage - 1, c.world - 2 }; have.insert({ val[i], val[j] }); }
        if ((int) have.size() != dims[i] * dims[j]) { fprintf(stderr, "pairwise cover misses dimensions %d x %d (%zu of %d)\n", i, j, have.size(), dims[i] * dims[j]); return false; }
    }
    return true;
}

static void test_matrix() {
    const char * m = getenv("DIST_CKPT_MATRIX");
    const bool full = m && !strcmp(m, "full");
    const auto cs = matrix_cases(full);
    if (!full) CHECK(covers_pairwise(cs));
    printf("resume matrix (%s): %zu cases\n", full ? "full" : "pairwise", cs.size());
    const int T = 3;
    const std::string tmp = tmpdir();
    int idx = 0;
    for (const mcase & c : cs) {
        const std::string label = std::string(ggml_opt_optimizer_name((ggml_opt_optimizer_type) c.o)) + " " + DTS[c.d].name + " zero" + std::to_string(c.stage) + " world" + std::to_string(c.world);
        spec base; base.stage = c.stage; base.world = c.world; base.opt = (ggml_opt_optimizer_type) c.o; base.ptype = DTS[c.d].t; base.master = DTS[c.d].master;
        const std::string d = tmp + "/m" + std::to_string(idx++);
        mkdir(d.c_str(), 0755);
        spec ref = base; ref.to = 2 * T; ref.out = d + "/ref";
        spec a = base; a.to = T; a.root = d + "/ck"; a.save_at = { T }; a.out = d + "/a";
        const auto s_ref = run_group(ref), s_a = run_group(a);
        CHECKM(all_ok(s_ref) && all_ok(s_a), label + ": the uninterrupted / first group failed");
        if (!all_ok(s_ref) || !all_ok(s_a)) continue;
        std::string latest, e;
        CHECKM(sckp_find_latest(a.root, &latest, nullptr, &e), label + ": no checkpoint: " + e);
        sckp_manifest man;
        CHECK(sckp_verify(latest, &man, &e));
        CHECK((int) man.files.size() == c.world);
        spec b = base; b.from = T; b.to = 2 * T; b.load_dir = latest; b.out = d + "/b";
        const auto s_b = run_group(b);
        CHECKM(all_ok(s_b), label + ": the resumed group failed");
        int bad = 0;
        for (int r = 0; r < c.world && all_ok(s_b); ++r) {
            const result rr = read_result(d + "/ref", r), ra = read_result(d + "/a", r), rb = read_result(d + "/b", r);
            if (!rr.ok || !ra.ok || !rb.ok) { ++bad; continue; }
            for (int k = 0; k < T; ++k) { bad += rr.crc[(size_t) k] != ra.crc[(size_t) k]; bad += rr.crc[(size_t) (T + k)] != rb.crc[(size_t) k]; }
            bad += rr.params != rb.params;
        }
        CHECKM(bad == 0, label + ": " + std::to_string(bad) + " mismatching steps / parameter sets against the uninterrupted run");
        // RED: the parameters without the optimizer state must differ (wherever there is state)
        const bool has_state = base.opt != GGML_OPT_OPTIMIZER_TYPE_SGD || base.master;
        if (has_state) {
            spec rd = b; rd.skip_state = true; rd.out = d + "/red";
            const auto s_red = run_group(rd);
            bool differs = !all_ok(s_red);   // a refusal is also a divergence from silently continuing
            for (int r = 0; r < c.world && all_ok(s_red); ++r) { const result rr = read_result(d + "/ref", r), rx = read_result(d + "/red", r); if (rr.ok && rx.ok && rr.params != rx.params) differs = true; }
            CHECKM(differs, label + ": RED: resuming without the optimizer state did not diverge, the test would not notice a missing state");
        }
        printf("  %s: %s\n", label.c_str(), bad == 0 ? "identical" : "DIFFERS");
        fflush(stdout);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// kill at every phase
// ---------------------------------------------------------------------------------------------------------------------------------
static void test_kill() {
    const std::string tmp = tmpdir();
    const int T = 2;   // checkpoints at 1 and 2; the kill is at the save of step 2
    spec base; base.stage = 2; base.world = 3; base.opt = GGML_OPT_OPTIMIZER_TYPE_ADAMW; base.timeout_ms = 8000;
    spec ref = base; ref.to = 4; ref.out = tmp + "/ref";
    CHECK(all_ok(run_group(ref)));
    struct kc { int rank; const char * phase; bool root_only; bool expect_new; };
    const char * phases_any[]  = { "staged", "writing", "file_written", "reported" };
    const char * phases_root[] = { "verified", "manifest_written", "before_rename", "after_rename" };
    std::vector<kc> cases;
    for (int r = 0; r < 3; ++r) for (const char * p : phases_any) cases.push_back({ r, p, false, false });
    for (const char * p : phases_root) cases.push_back({ 0, p, true, !strcmp(p, "after_rename") });
    int idx = 0;
    for (const kc & k : cases) {
        const std::string label = std::string("kill rank ") + std::to_string(k.rank) + " at " + k.phase;
        const std::string d = tmp + "/k" + std::to_string(idx++);
        mkdir(d.c_str(), 0755);
        spec a = base; a.to = T; a.root = d + "/ck"; a.save_at = { 1, 2 }; a.kill_rank = k.rank; a.kill_step = 2; a.kill_phase = k.phase; a.out = d + "/a";
        const auto st = run_group(a);
        CHECKM(st[(size_t) k.rank] == 9, label + ": the rank did not die at the hook (" + std::to_string(st[(size_t) k.rank]) + ")");
        // the survivors must not hang (run_group returned) and must not report a success they cannot know... a leaf killed after it reported may leave a complete checkpoint
        std::string latest, e;
        const bool found = sckp_find_latest(a.root, &latest, nullptr, &e);
        CHECKM(found, label + ": no complete checkpoint at all: " + e);
        if (!found) continue;
        sckp_manifest m;
        CHECKM(sckp_verify(latest, &m, &e), label + ": `latest` selected a checkpoint that does not verify: " + e);
        CHECK((int) m.files.size() == 3);
        const std::string name = latest.substr(latest.rfind('/') + 1);
        const bool is2 = name == sckp_dir_name(2);
        if (k.root_only && !k.expect_new) CHECKM(name == sckp_dir_name(1), label + ": a kill before the rename must leave step 1, got " + name);
        if (k.expect_new) CHECKM(is2, label + ": a kill after the rename must leave step 2, got " + name);
        if (!k.root_only && std::string(k.phase) != "reported") CHECKM(name == sckp_dir_name(1), label + ": a kill before the report must leave step 1, got " + name);
        // recover: a fresh group from what `latest` selected finishes byte-identically
        spec b = base; b.from = (int) m.step; b.to = 4; b.load_dir = latest; b.out = d + "/b";
        const auto sb = run_group(b);
        CHECKM(all_ok(sb), label + ": the recovered group failed");
        for (int r = 0; r < 3 && all_ok(sb); ++r) { const result rr = read_result(tmp + "/ref", r), rb = read_result(d + "/b", r); CHECKM(rr.ok && rb.ok && rr.params == rb.params, label + ": the recovered run differs from the uninterrupted one"); }
        printf("  %s -> latest %s, recovered identically\n", label.c_str(), name.c_str());
        fflush(stdout);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// fencing, refusals, fallback
// ---------------------------------------------------------------------------------------------------------------------------------
static void test_fencing_and_refusals() {
    const std::string tmp = tmpdir();
    {   // a rank of an older generation cannot join the group
        spec s; s.world = 3; s.to = 1; s.gen = { 7, 7, 6 }; s.connect_ms = 3000; s.timeout_ms = 3000; s.out = tmp + "/stale";
        const auto st = run_group(s);
        CHECK(st[2] != 0);
        bool any_trained = false;
        for (int r = 0; r < 3; ++r) any_trained = any_trained || read_result(tmp + "/stale", r).ok;
        CHECKM(!any_trained, "a group with a stale-generation rank trained");
        printf("  stale generation: rank 2 refused (exit %d), nobody trained\n", st[2]);
    }
    spec base; base.stage = 1; base.world = 3; base.to = 2; base.root = tmp + "/ck"; base.save_at = { 2 }; base.out = tmp + "/base";
    CHECK(all_ok(run_group(base)));
    std::string good, e;
    CHECK(sckp_find_latest(base.root, &good, nullptr, &e));
    {   // a different world size is refused with the reason
        spec s = base; s.world = 2; s.from = 2; s.to = 3; s.load_dir = good; s.root.clear(); s.save_at.clear(); s.out.clear();
        const auto st = run_group(s);
        CHECK(!all_ok(st));
        printf("  other world size: exit codes %d %d\n", st[0], st[1]);
    }
    {   // a different configuration (optimizer) is refused
        spec s = base; s.opt = GGML_OPT_OPTIMIZER_TYPE_LION; s.from = 2; s.to = 3; s.load_dir = good; s.root.clear(); s.save_at.clear(); s.out.clear();
        CHECK(!all_ok(run_group(s)));
    }
    {   // a file of one rank removed / corrupt: refused by every rank (the manifest names it and its hash), nothing trains
        const std::string cp = tmp + "/cp"; mkdir(cp.c_str(), 0755);
        const std::string dir = cp + "/" + sckp_dir_name(2);
        CHECK(system(("cp -r " + good + " " + dir).c_str()) == 0);
        FILE * f = fopen((dir + "/state-rank0001.sckp").c_str(), "r+b"); CHECK(f);
        if (f) { fseek(f, 20, SEEK_SET); int c = fgetc(f); fseek(f, 20, SEEK_SET); fputc(c ^ 1, f); fclose(f); }
        spec s = base; s.from = 2; s.to = 3; s.load_dir = dir; s.root.clear(); s.save_at.clear(); s.out.clear();
        CHECK(!all_ok(run_group(s)));
        // the corrupt newest falls back to the older one, with the reason named
        std::string fl; std::vector<std::string> skipped;
        spec s1 = base; s1.to = 1; s1.root = cp; s1.save_at = { 1 }; s1.out.clear();
        CHECK(all_ok(run_group(s1)));
        CHECK(sckp_find_latest(cp, &fl, &skipped, &e));
        CHECKM(fl.find(sckp_dir_name(1)) != std::string::npos && skipped.size() == 1 && skipped[0].find("sha256 mismatch") != std::string::npos, "the corrupt newest checkpoint must be skipped for the older one with its reason: " + fl);
        printf("  corrupt newest -> %s (skipped: %s)\n", fl.c_str(), skipped.empty() ? "?" : skipped[0].c_str());
    }
    {   // a missing rank file (lost with a node) is detected by the verify of the manifest
        const std::string cp = tmp + "/cp2"; mkdir(cp.c_str(), 0755);
        const std::string dir = cp + "/" + sckp_dir_name(2);
        CHECK(system(("cp -r " + good + " " + dir).c_str()) == 0);
        unlink((dir + "/state-rank0002.sckp").c_str());
        sckp_manifest m;
        CHECK(!sckp_verify(dir, &m, &e));
        printf("  missing rank file: %s\n", e.c_str());
    }
}

// the library protocol alone (no optimizer): a rank with another generation at the save is refused, a rank whose write fails fails the group
static int proto_rank(int rank, int world, int lfd, uint16_t port, const std::string & root, int mode) {
    ggml_backend_load_all();
    llama_dp_config c;
    c.rank = rank; c.world = world; c.timeout_ms = 8000; c.connect_timeout_ms = 8000; c.param_sync = LLAMA_DP_SYNC_NONE; c.generation = 7;
    if (rank == 0) c.listen_fd = lfd; else { close(lfd); c.hub = "127.0.0.1:" + std::to_string(port); }
    llama_dp * dp = llama_dp_create(c);
    if (!dp) return 4;
    const sckp_dist_group g = sckp_dist_group_tp(*dp->comm);
    sckp_dist_save_args a;
    a.root = root; a.step = 5; a.generation = mode == 1 && rank == 1 ? 6 : 7;
    a.id.model_id = "m"; a.id.config_hash = "c"; a.id.world_size = world; a.id.layout = "t";
    a.write_rank = [&](int r, sckp_file_writer & w, std::string * e) { if (mode == 2 && r == 2) { if (e) *e = "disk full"; return false; } const std::string s = "rank" + std::to_string(r); return w.add_blob("x", s, e); };
    std::string dir, why;
    const bool ok = sckp_dist_save(g, a, &dir, &why);
    if (!ok) fprintf(stderr, "rank %d: %s\n", rank, why.c_str());
    llama_dp_destroy(dp);
    return ok ? 0 : 1;
}
static std::vector<int> run_proto(int world, const std::string & root, int mode) {
    uint16_t port = 0; const int lfd = tp_listen(0, &port);
    std::vector<pid_t> pids;
    for (int r = 0; r < world; ++r) { const pid_t p = fork(); if (p == 0) _exit(proto_rank(r, world, lfd, port, root, mode)); pids.push_back(p); }
    close(lfd);
    std::vector<int> st;
    for (pid_t p : pids) { int s = 0; waitpid(p, &s, 0); st.push_back(WIFEXITED(s) ? WEXITSTATUS(s) : 128 + WTERMSIG(s)); }
    return st;
}
static void test_protocol() {
    const std::string tmp = tmpdir();
    {   const auto st = run_proto(3, tmp + "/a", 0);
        CHECK(all_ok(st));
        std::string d, e; sckp_manifest m;
        CHECK(sckp_find_latest(tmp + "/a", &d, nullptr, &e) && sckp_verify(d, &m, &e) && m.files.size() == 3 && m.meta["generation"] == "7");
    }
    {   const auto st = run_proto(3, tmp + "/b", 1);   // rank 1 is at another generation: the group refuses, no checkpoint
        CHECK(!st[0] == false || true);
        CHECK(st[0] != 0 && st[1] != 0 && st[2] != 0);
        std::string d, e; CHECK(!sckp_find_latest(tmp + "/b", &d, nullptr, &e));
        CHECK(sckp_list(tmp + "/b").empty());
        printf("  generation mismatch at the save: every rank failed, no checkpoint\n");
    }
    {   const auto st = run_proto(3, tmp + "/c", 2);   // rank 2 cannot write its file
        CHECK(st[0] != 0 && st[1] != 0 && st[2] != 0);
        CHECK(sckp_list(tmp + "/c").empty());
        printf("  a rank that cannot write: every rank failed, no checkpoint\n");
    }
}

// the generator of the optimizer is state: restored it replays the shuffle, left out it differs
static void test_rng() {
    auto perm = [](ggml_opt_context_t opt, std::vector<int32_t> * out) {
        ggml_opt_dataset_t ds = ggml_opt_dataset_init(GGML_TYPE_I32, GGML_TYPE_I32, 1, 1, 64, 1);
        int32_t * d = (int32_t *) ggml_opt_dataset_data(ds)->data; int32_t * l = (int32_t *) ggml_opt_dataset_labels(ds)->data;
        for (int i = 0; i < 64; ++i) { d[i] = i; l[i] = i; }
        ggml_opt_dataset_shuffle(opt, ds, -1);
        out->assign(64, 0);
        for (int i = 0; i < 64; ++i) { int32_t v = 0, lb = 0; ggml_opt_dataset_get_batch_host(ds, &v, sizeof v, &lb, i); (*out)[(size_t) i] = v; }
        ggml_opt_dataset_free(ds);
    };
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_sched_t sched = ggml_backend_sched_new(&be, nullptr, 1, GGML_DEFAULT_GRAPH_SIZE, false, true);
    auto mk = [&]() { ggml_opt_params op = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR); return ggml_opt_init(op); };
    ggml_opt_context_t a = mk(), b = mk(), c = mk();
    std::vector<int32_t> p1, p2, p3, p4;
    perm(a, &p1);   // advance a's generator once
    std::string st(ggml_opt_state_serialize_rng(a, nullptr, 0), '\0');
    ggml_opt_state_serialize_rng(a, &st[0], st.size());
    perm(a, &p2);   // what the next shuffle gives
    CHECK(ggml_opt_state_restore_rng(b, st.data(), st.size()));
    perm(b, &p3);
    perm(c, &p4);   // a fresh generator (the state left out): it is at the START of the sequence, the checkpointed one one shuffle in
    CHECK(p2 == p3);
    CHECK(p4 != p2);
    CHECK(p4 == p1);   // same seed, same first shuffle: the difference above is exactly the position the checkpoint carries
    printf("  rng: restored generator replays the shuffle (%s), a fresh one differs (%s)\n", p2 == p3 ? "same" : "DIFFERENT", p4 != p2 ? "differs" : "SAME");
    ggml_opt_free(a); ggml_opt_free(b); ggml_opt_free(c);
    ggml_backend_sched_free(sched); ggml_backend_free(be);
}

int main(int argc, char ** argv) {
    const char * only = argc > 2 && !strcmp(argv[1], "--only") ? argv[2] : nullptr;
    auto want = [&](const char * n) { return !only || !strcmp(only, n); };
    // computing groups first (they fork before this process computes anything); the in-process rng case last
    if (want("protocol")) test_protocol();
    if (want("fencing")) test_fencing_and_refusals();
    if (want("kill")) test_kill();
    if (want("matrix")) test_matrix();
    if (want("rng")) test_rng();
    if (g_fail) { fprintf(stderr, "test-dist-ckpt: %d check(s) failed\n", g_fail); return 1; }
    printf("test-dist-ckpt: ok\n");
    return 0;
}
