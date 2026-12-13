#include <cerrno>
#include "llama-dp.h"
#include "llama-ckpt-dist.h"
#include "llama-train-progress.h"
#include "llama-ckpt-opt.h"

#include "llama-tp.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <string>
#include <vector>

llama_dp * llama_dp_create(const llama_dp_config & cfg) {
    if (cfg.world < 1 || cfg.rank < 0 || cfg.rank >= cfg.world) {
        fprintf(stderr, "[dp] invalid rank %d / world %d\n", cfg.rank, cfg.world);
        return nullptr;
    }
    if (cfg.rank > 0 && cfg.hub.empty()) {
        fprintf(stderr, "[dp] rank %d needs the hub address (host:port of rank 0)\n", cfg.rank);
        return nullptr;
    }
    tp_config tc;
    tc.rank               = cfg.rank;
    tc.n_ranks            = cfg.world;
    tc.listen_port        = cfg.listen_port;
    tc.listen_fd          = cfg.listen_fd;
    tc.wire_f32           = true;   // the gradients cross the wire as F32: no half rounding
    tc.build_hash         = "llama-dp-1";
    if (cfg.generation != 0) tc.build_hash += ";generation=" + std::to_string(cfg.generation);   // a rank of another generation fails the handshake
    tc.connect_timeout_ms = cfg.connect_timeout_ms;
    if (cfg.rank > 0) {
        tc.peers = { cfg.hub };
    }
    {   // W13 M6: LLAMA_TP_P2P=1 + LLAMA_TP_P2P_PEERS give every pair of ranks its own link (the EP all-to-all then bypasses rank 0), N = 3..8
        std::string why;
        if (!tp_p2p_apply_env(tc, &why)) {
            fprintf(stderr, "[dp] rank %d: %s\n", cfg.rank, why.c_str());
            return nullptr;
        }
    }
    auto * dp = new llama_dp();
    dp->cfg   = cfg;
    dp->comm  = tp_comm::create(tc);
    if (!dp->comm) {
        delete dp;
        return nullptr;
    }
    dp->comm->set_timeout_ms(cfg.timeout_ms);
    // a gradient with a non-finite value must fail the step (the default); it is NOT passed through
    return dp;
}

llama_dp_scope::llama_dp_scope(llama_dp * dp, const char * name) : dp_(dp) { if (dp_ && dp_->progress) dp_->progress->set_collective(name); }
llama_dp_scope::~llama_dp_scope() { if (dp_ && dp_->progress) dp_->progress->set_collective(nullptr); }

void llama_dp_abort(llama_dp * dp, const char * reason) {
    if (dp && dp->comm) dp->comm->abort(reason ? reason : "aborted");
}

void llama_dp_zero_check_report(int rank, bool nccl);   // test hook, below

void llama_dp_destroy(llama_dp * dp) {
    if (dp) { llama_dp_zero_check_report(dp->cfg.rank, dp->zero_nccl != nullptr); dp->zero_nccl.reset(); dp->zero_stage.reset(); }   // the group (its communicator and stream) before the staging buffers it was told about
    delete dp;
}

uint32_t llama_dp_tensor_crc(const struct ggml_tensor * t) {
    std::vector<uint8_t> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    return tp_crc32c(0, buf.data(), buf.size());
}

bool llama_dp_reduce_grads(struct ggml_tensor * const * grads, int n, void * ud) {
    auto * dp = (llama_dp *) ud;
    if (!dp || !dp->comm) {
        return false;
    }
    llama_dp_scope scope(dp, "gradient_allreduce");
    // LLAMA_DP_TIMING=1: wall seconds of the whole gradient reduction (device-to-host copies, the all-reduce, scaling, host-to-device copies) and of the all-reduce alone, summed per optimizer step, printed to stderr
    static const bool timing = getenv("LLAMA_DP_TIMING") != nullptr;
    static double t_total = 0, t_wire = 0, t_bytes = 0; static long long t_calls = 0;
    static const auto t_first = std::chrono::steady_clock::now();   // the first gradient reduction: the end of step 0's compute is not part of the fraction's denominator
    const auto tm0 = std::chrono::steady_clock::now();
    double wire_s = 0;
    bool reduce_done = false;
    struct timing_report { bool on; llama_dp * dp; std::chrono::steady_clock::time_point t0; double * wire; bool * ok; ~timing_report() {
        if (!on || !*ok) return;   // a failed reduction is not a sample
        t_total += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); t_wire += *wire; ++t_calls;
        fprintf(stderr, "[dp-timing rank %d] reduce %lld total_s %.4f allreduce_s %.4f cum_total_s %.3f cum_allreduce_s %.3f MB %.1f wall_since_first_s %.3f\n", dp->cfg.rank, t_calls, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), *wire, t_total, t_wire, t_bytes / 1e6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_first).count());
    } } timing_guard { timing, dp, tm0, &wire_s, &reduce_done };
    const float inv_world = 1.0f / (float) dp->cfg.world;
    std::vector<float> buf;
    int i = 0;
    while (i < n) {
        // a bucket: consecutive gradients up to bucket_floats floats (a single larger gradient is its own bucket)
        std::vector<int> idx;
        size_t total = 0;
        while (i < n && (idx.empty() || total + (size_t) ggml_nelements(grads[i]) <= dp->cfg.bucket_floats)) {
            GGML_ASSERT(grads[i]->type == GGML_TYPE_F32);
            total += (size_t) ggml_nelements(grads[i]);
            idx.push_back(i++);
        }
        buf.resize(total);
        size_t off = 0;
        for (int k : idx) {
            ggml_backend_tensor_get(grads[k], buf.data() + off, 0, ggml_nbytes(grads[k]));
            off += (size_t) ggml_nelements(grads[k]);
        }
        const auto tw0 = std::chrono::steady_clock::now();
        const bool ar_ok = dp->comm->allreduce_sum_f16(buf.data(), total);
        if (timing) { wire_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count(); t_bytes += (double) total * 4; }
        if (!ar_ok) {
            dp->last_error = "gradient all-reduce failed: " + dp->comm->last_error();
            fprintf(stderr, "[dp rank %d] %s\n", dp->cfg.rank, dp->last_error.c_str());
            return false;
        }
        for (float & x : buf) {
            x *= inv_world;
        }
        off = 0;
        for (int k : idx) {
            ggml_backend_tensor_set(grads[k], buf.data() + off, 0, ggml_nbytes(grads[k]));
            off += (size_t) ggml_nelements(grads[k]);
        }
    }
    dp->n_reduces++;
    reduce_done = true;
    return true;
}

bool llama_dp_params_identical(llama_dp * dp, struct ggml_tensor * const * tensors, int n, std::string * why) {
    // each rank puts the CRC32C of all the bytes in its own pair of slots (two 16 bit halves: exact in an F32 sum); the all-reduce hands every rank every CRC
    const int world = dp->cfg.world;
    std::vector<float> slots((size_t) 2 * world, 0.0f);
    uint32_t crc = 0;
    std::vector<uint8_t> buf;
    for (int i = 0; i < n; ++i) {
        buf.resize(ggml_nbytes(tensors[i]));
        ggml_backend_tensor_get(tensors[i], buf.data(), 0, buf.size());
        crc = tp_crc32c(crc, buf.data(), buf.size());
    }
    slots[(size_t) 2 * dp->cfg.rank]     = (float) (crc & 0xffffu);
    slots[(size_t) 2 * dp->cfg.rank + 1] = (float) (crc >> 16);
    if (!dp->comm->allreduce_sum_f16(slots.data(), slots.size())) {
        dp->last_error = "parameter check all-reduce failed: " + dp->comm->last_error();
        if (why) *why = dp->last_error;
        return false;
    }
    for (int r = 1; r < world; ++r) {
        if (slots[(size_t) 2 * r] != slots[0] || slots[(size_t) 2 * r + 1] != slots[1]) {
            char m[160];
            snprintf(m, sizeof m, "parameters differ across ranks: crc rank 0 %08x, rank %d %08x",
                     (uint32_t) slots[0] | ((uint32_t) slots[1] << 16), r, (uint32_t) slots[(size_t) 2 * r] | ((uint32_t) slots[(size_t) 2 * r + 1] << 16));
            if (why) *why = m;
            return false;
        }
    }
    return true;
}

bool llama_dp_post_step(struct ggml_tensor * const * params, int n, void * ud) {
    auto * dp = (llama_dp *) ud;
    if (!dp || !dp->comm) {
        return false;
    }
    dp->n_syncs++;
    switch (dp->cfg.param_sync) {
        case LLAMA_DP_SYNC_NONE:
            return true;
        case LLAMA_DP_SYNC_VERIFY: {
            std::string why;
            if (!llama_dp_params_identical(dp, params, n, &why)) {
                dp->last_error = why;
                fprintf(stderr, "[dp rank %d] %s (step %llu); use --dp-param-sync broadcast on mixed hardware\n", dp->cfg.rank, why.c_str(),
                        (unsigned long long) dp->n_syncs);
                return false;
            }
            return true;
        }
        case LLAMA_DP_SYNC_BROADCAST: {
            std::vector<uint8_t> buf;
            for (int i = 0; i < n; ++i) {
                buf.resize(ggml_nbytes(params[i]));
                if (dp->cfg.rank == 0) {
                    ggml_backend_tensor_get(params[i], buf.data(), 0, buf.size());
                }
                if (!dp->comm->broadcast(buf.data(), buf.size())) {
                    dp->last_error = "parameter broadcast failed: " + dp->comm->last_error();
                    fprintf(stderr, "[dp rank %d] %s\n", dp->cfg.rank, dp->last_error.c_str());
                    return false;
                }
                if (dp->cfg.rank != 0) {
                    ggml_backend_tensor_set(params[i], buf.data(), 0, buf.size());
                }
            }
            return true;
        }
    }
    return false;
}

// ====== ZeRO transport ======

bool llama_dp_zero_reduce_scatter(const float * in, int64_t g0, int64_t n, const int64_t * bounds, float * out, void * ud);
bool llama_dp_zero_all_gather(float * buf, int64_t g0, int64_t n, const int64_t * bounds, void * ud);
bool llama_dp_zero_all_sum(double * v, int n, void * ud);

// ---- NCCL staging of the ZeRO windows -----------------------------------------------------------------------------------------------------------------------
// Two F32 buffers in this rank's GPU memory, grown on demand to the largest window: `a` holds the all-gather window / the reduce-scatter input, `b` the reduce-scatter
// output. They are plain ggml backend buffers of the GPU device, so the host copies are ggml_backend_tensor_set / get (synchronous), and the provider is handed their device
// pointers: it never sees a host pointer.
struct llama_dp::zero_nccl_stage {
    ggml_backend_dev_t   dev = nullptr;
    ggml_backend_t       backend = nullptr;
    struct buf { ggml_context * ctx = nullptr; ggml_backend_buffer_t b = nullptr; ggml_tensor * t = nullptr; int64_t cap = 0; };
    buf a, b;
    llama_dp_zero_nccl_stats st;
    ~zero_nccl_stage() { release(a); release(b); if (backend) ggml_backend_free(backend); }
    static void release(buf & x) { if (x.b) ggml_backend_buffer_free(x.b); if (x.ctx) ggml_free(x.ctx); x = {}; }
    bool ensure(buf & x, int64_t n, std::string * why) {
        if (x.cap >= n) return true;
        release(x);
        ggml_init_params ip = { 2 * ggml_tensor_overhead(), nullptr, true };
        x.ctx = ggml_init(ip);
        x.t   = ggml_new_tensor_1d(x.ctx, GGML_TYPE_F32, std::max<int64_t>(n, 1));
        x.b   = ggml_backend_alloc_ctx_tensors(x.ctx, backend);
        if (!x.b) { if (why) *why = "cannot allocate " + std::to_string(n * 4) + " bytes of device staging"; release(x); return false; }
        x.cap = n;
        return true;
    }
};

namespace {

// window-local bounds of a collective over [g0, g0+n): the provider wants world+1 offsets from 0 to n
std::vector<int64_t> window_bounds(const int64_t * bounds, int world, int64_t g0, int64_t n) {
    std::vector<int64_t> wb((size_t) world + 1);
    for (int r = 0; r <= world; ++r) wb[(size_t) r] = std::min(std::max(bounds[r], g0), g0 + n) - g0;
    wb[0] = 0; wb[(size_t) world] = n;
    return wb;
}

// Test hook: LLAMA_ZERO_TEST_SUM_ORDER = star (default, rank order) | ring (NCCL ring reduce-scatter: the chunk of owner k starts at rank k+1 and ends at k) | pairwise ((0+1)+(2+3), a tree) |
// reverse (rank W-1 down to 0) | drop_last (broken on purpose: the last rank is left out; the self-check must flag it). Used by tests/test-zero-base.cpp to measure how far a different valid summation order moves the optimizer; never set in production.
int zero_test_sum_order() {
    static const int o = [] {
        const char * e = getenv("LLAMA_ZERO_TEST_SUM_ORDER");
        if (!e) return 0;
        const std::string s(e);
        return s == "ring" ? 1 : s == "pairwise" ? 2 : s == "reverse" ? 3 : s == "drop_last" ? 4 : 0;
    }();
    return o;
}

float zero_test_sum(const float * v, int world, int owner, int order) {
    if (order == 1) { float a = v[(owner + 1) % world]; for (int j = 2; j <= world; ++j) a += v[(owner + j) % world]; return a; }
    if (order == 2) {
        std::vector<float> t(v, v + world);
        for (int w = world; w > 1; w = (w + 1) / 2) { for (int j = 0; j < w / 2; ++j) t[(size_t) j] = t[(size_t) (2 * j)] + t[(size_t) (2 * j + 1)]; if (w & 1) t[(size_t) (w / 2)] = t[(size_t) (w - 1)]; }
        return t[0];
    }
    if (order == 4) { float a = v[0]; for (int j = 1; j < world - 1; ++j) a += v[j]; return a; }   // BROKEN on purpose (RED control): the last rank's gradient is lost
    float a = v[world - 1]; for (int j = world - 2; j >= 0; --j) a += v[j]; return a;
}

// Test hook: LLAMA_ZERO_TEST_CHECK=<path> makes every ZeRO collective verify itself, over the TCP star, against an independent host computation, and writes the totals to <path>.rank<r> at
// destroy. Reduce-scatter: rank 0 gets every rank's input and output slice and compares the output with the FP64 mean (tolerance 4 units of 2^-23 x sum|x| / world, the P2c collective bound), counting
// elements that differ from the star-order F32 mean. All-gather: every rank's buffer must be bit-identical and keep every owner's own slice. Not for production: it moves every window through rank 0 again.
struct zero_check_stats {
    long long rs_calls = 0, rs_elems = 0, rs_vs_star = 0, rs_bad = 0, ag_calls = 0, ag_bad = 0;
    double rs_max_err_over_tol = 0, rs_max_abs_vs_star = 0, rs_max_abs_vs_f64 = 0;
    double rs_bad_val = 0, rs_bad_ref = 0; long long rs_bad_at = -1, rs_bad_g0 = -1, rs_bad_n = -1; int rs_bad_owner = -1;
};
zero_check_stats g_zc;
const char * zero_check_path() { static const char * p = getenv("LLAMA_ZERO_TEST_CHECK"); return p; }

void zero_check_report(int rank, bool nccl) {
    const char * p = zero_check_path();
    if (!p) return;
    FILE * f = fopen((std::string(p) + ".rank" + std::to_string(rank)).c_str(), "a");   // appended: one block per process (plain DP, TCP star, NCCL run in turn)
    if (!f) return;
    fprintf(f, "transport %s order %d\n", nccl ? "nccl" : "star", zero_test_sum_order());
    fprintf(f, "reduce_scatter calls %lld elems %lld differing_from_star_f32 %lld bad %lld max_err_over_tol %.6g max_abs_vs_star %.6g max_abs_vs_f64 %.6g\n", g_zc.rs_calls, g_zc.rs_elems, g_zc.rs_vs_star, g_zc.rs_bad,
            g_zc.rs_max_err_over_tol, g_zc.rs_max_abs_vs_star, g_zc.rs_max_abs_vs_f64);
    if (g_zc.rs_bad) fprintf(f, "first_bad owner %d window_g0 %lld window_n %lld index %lld value %.9g reference %.9g\n", g_zc.rs_bad_owner, g_zc.rs_bad_g0, g_zc.rs_bad_n, g_zc.rs_bad_at, g_zc.rs_bad_val, g_zc.rs_bad_ref);
    fprintf(f, "all_gather calls %lld bad %lld\n", g_zc.ag_calls, g_zc.ag_bad);
    fclose(f);
}

// `mine_out`: this rank's slice of the mean (already scaled), `wb`: window-local bounds (world + 1 offsets)
bool zero_check_rs(llama_dp * dp, const float * in, int64_t g0, int64_t n, const std::vector<int64_t> & wb, const float * mine_out) {
    const int world = dp->cfg.world, rank = dp->cfg.rank;
    const int64_t mine = wb[(size_t) rank + 1] - wb[(size_t) rank];
    if (rank != 0) {
        if (!dp->comm->send_to(0, in, (size_t) n * 4)) return false;
        if (mine > 0 && !dp->comm->send_to(0, mine_out, (size_t) mine * 4)) return false;
        return true;
    }
    std::vector<std::vector<float>> ins((size_t) world), outs((size_t) world);
    ins[0].assign(in, in + n); outs[0].assign(mine_out, mine_out + mine);
    for (int r = 1; r < world; ++r) {
        const int64_t m = wb[(size_t) r + 1] - wb[(size_t) r];
        ins[(size_t) r].resize((size_t) n); outs[(size_t) r].resize((size_t) m);
        if (!dp->comm->recv_from(r, ins[(size_t) r].data(), (size_t) n * 4)) return false;
        if (m > 0 && !dp->comm->recv_from(r, outs[(size_t) r].data(), (size_t) m * 4)) return false;
    }
    const float inv_world = 1.0f / (float) world;
    const double u = 1.1920928955078125e-07;   // 2^-23
    g_zc.rs_calls++;
    for (int r = 0; r < world; ++r) {
        for (int64_t i = wb[(size_t) r]; i < wb[(size_t) r + 1]; ++i) {
            float star = ins[0][(size_t) i]; double s64 = ins[0][(size_t) i], asum = std::fabs((double) ins[0][(size_t) i]);
            for (int q = 1; q < world; ++q) { star += ins[(size_t) q][(size_t) i]; s64 += ins[(size_t) q][(size_t) i]; asum += std::fabs((double) ins[(size_t) q][(size_t) i]); }
            star *= inv_world;
            const float v = outs[(size_t) r][(size_t) (i - wb[(size_t) r])];
            const double tol = (4.0 * u * asum) / world + u * std::fabs(s64 / world), err = std::fabs((double) v - s64 / world);
            g_zc.rs_elems++;
            if (v != star) g_zc.rs_vs_star++;
            g_zc.rs_max_abs_vs_star = std::max(g_zc.rs_max_abs_vs_star, std::fabs((double) v - (double) star));
            g_zc.rs_max_abs_vs_f64 = std::max(g_zc.rs_max_abs_vs_f64, err);
            if (tol > 0) g_zc.rs_max_err_over_tol = std::max(g_zc.rs_max_err_over_tol, err / tol); else if (err > 0) g_zc.rs_max_err_over_tol = std::max(g_zc.rs_max_err_over_tol, 1e30);
            if (err > tol) {
                if (!g_zc.rs_bad) { g_zc.rs_bad_owner = r; g_zc.rs_bad_g0 = g0; g_zc.rs_bad_n = n; g_zc.rs_bad_at = i; g_zc.rs_bad_val = v; g_zc.rs_bad_ref = s64 / world; }
                g_zc.rs_bad++;
            }
        }
    }
    return true;
}

// `snap`: this rank's own slice before the gather; `buf`: the whole window after it
bool zero_check_ag(llama_dp * dp, const float * buf, const std::vector<float> & snap, int64_t n, const std::vector<int64_t> & wb) {
    const int world = dp->cfg.world, rank = dp->cfg.rank;
    if (rank != 0) {
        if (!dp->comm->send_to(0, buf, (size_t) n * 4)) return false;
        if (!snap.empty() && !dp->comm->send_to(0, snap.data(), snap.size() * 4)) return false;
        return true;
    }
    std::vector<std::vector<float>> bufs((size_t) world), snaps((size_t) world);
    bufs[0].assign(buf, buf + n); snaps[0] = snap;
    for (int r = 1; r < world; ++r) {
        const int64_t m = wb[(size_t) r + 1] - wb[(size_t) r];
        bufs[(size_t) r].resize((size_t) n); snaps[(size_t) r].resize((size_t) m);
        if (!dp->comm->recv_from(r, bufs[(size_t) r].data(), (size_t) n * 4)) return false;
        if (m > 0 && !dp->comm->recv_from(r, snaps[(size_t) r].data(), (size_t) m * 4)) return false;
    }
    g_zc.ag_calls++;
    for (int q = 0; q < world; ++q) {
        for (int r = 0; r < world; ++r) {
            const int64_t m = wb[(size_t) r + 1] - wb[(size_t) r];
            if (m > 0 && memcmp(bufs[(size_t) q].data() + wb[(size_t) r], snaps[(size_t) r].data(), (size_t) m * 4) != 0) g_zc.ag_bad++;
        }
    }
    return true;
}

bool zero_nccl_fail(llama_dp * dp, const char * what, const std::string & why) {
    dp->last_error = std::string("zero ") + what + " (nccl) failed: " + why;
    fprintf(stderr, "[dp rank %d] %s\n", dp->cfg.rank, dp->last_error.c_str());
    return false;
}

bool zero_all_gather_nccl(float * buf, int64_t g0, int64_t n, const int64_t * bounds, llama_dp * dp) {
    auto & S = *dp->zero_stage;
    std::string why;
    if (!S.ensure(S.a, n, &why)) return zero_nccl_fail(dp, "all-gather", why);
    const int rank = dp->cfg.rank;
    const std::vector<int64_t> wb = window_bounds(bounds, dp->cfg.world, g0, n);
    const int64_t mine = wb[(size_t) rank + 1] - wb[(size_t) rank];
    std::vector<float> snap;
    if (zero_check_path() && mine > 0) snap.assign(buf + wb[(size_t) rank], buf + wb[(size_t) rank + 1]);
    if (mine > 0) { ggml_backend_tensor_set(S.a.t, buf + wb[(size_t) rank], (size_t) wb[(size_t) rank] * 4, (size_t) mine * 4); S.st.h2d_bytes += (uint64_t) mine * 4; }
    float * dev = (float *) ggml_backend_buffer_get_base(S.a.b);
    if (!dp->zero_nccl->all_gather(dev, (size_t) n, wb.data())) return zero_nccl_fail(dp, "all-gather", dp->zero_nccl->last_error());
    ggml_backend_tensor_get(S.a.t, buf, 0, (size_t) n * 4);
    S.st.d2h_bytes += (uint64_t) n * 4; S.st.windows++;
    if (zero_check_path() && !zero_check_ag(dp, buf, snap, n, wb)) return zero_nccl_fail(dp, "all-gather check", dp->comm->last_error());
    return true;
}

bool zero_reduce_scatter_nccl(const float * in, int64_t g0, int64_t n, const int64_t * bounds, float * out, llama_dp * dp) {
    auto & S = *dp->zero_stage;
    std::string why;
    const int rank = dp->cfg.rank;
    const std::vector<int64_t> wb = window_bounds(bounds, dp->cfg.world, g0, n);
    const int64_t mine = wb[(size_t) rank + 1] - wb[(size_t) rank];
    if (!S.ensure(S.a, n, &why) || !S.ensure(S.b, std::max<int64_t>(mine, 1), &why)) return zero_nccl_fail(dp, "reduce-scatter", why);
    ggml_backend_tensor_set(S.a.t, in, 0, (size_t) n * 4);
    S.st.h2d_bytes += (uint64_t) n * 4;
    if (!dp->zero_nccl->reduce_scatter((const float *) ggml_backend_buffer_get_base(S.a.b), (size_t) n, wb.data(), (float *) ggml_backend_buffer_get_base(S.b.b))) {
        return zero_nccl_fail(dp, "reduce-scatter", dp->zero_nccl->last_error());
    }
    if (mine > 0) {
        ggml_backend_tensor_get(S.b.t, out, 0, (size_t) mine * 4);
        const float inv_world = 1.0f / (float) dp->cfg.world;   // the provider sums; the mean is the sum scaled, as in the star
        for (int64_t i = 0; i < mine; ++i) out[i] *= inv_world;
        S.st.d2h_bytes += (uint64_t) mine * 4;
    }
    S.st.windows++;
    if (zero_check_path() && !zero_check_rs(dp, in, g0, n, wb, out)) return zero_nccl_fail(dp, "reduce-scatter check", dp->comm->last_error());
    return true;
}


bool zero_reduce_scatter_impl(const float * in, int64_t g0, int64_t n, const int64_t * bounds, float * out, void * ud) {
    auto * dp = (llama_dp *) ud;
    llama_dp_scope scope(dp, "reduce_scatter");
    if (dp->zero_nccl) return zero_reduce_scatter_nccl(in, g0, n, bounds, out, dp);
    const int world = dp->cfg.world, rank = dp->cfg.rank;
    auto slice = [&](int r, int64_t * a, int64_t * b) { *a = std::max(bounds[r], g0); *b = std::min(bounds[r + 1], g0 + n); if (*b < *a) *b = *a; };
    auto fail = [&](const char * what) {
        dp->last_error = std::string("zero ") + what + " failed: " + dp->comm->last_error();
        fprintf(stderr, "[dp rank %d] %s\n", rank, dp->last_error.c_str());
        return false;
    };
    const float inv_world = 1.0f / (float) world;
    if (rank == 0) {
        std::vector<float> acc(in, in + n), tmp((size_t) n);
        const int order = zero_test_sum_order();
        if (order == 0) {
            for (int r = 1; r < world; ++r) {
                if (!dp->comm->recv_from(r, tmp.data(), (size_t) n * sizeof(float))) return fail("reduce-scatter receive");
                for (int64_t i = 0; i < n; ++i) acc[(size_t) i] += tmp[(size_t) i];
            }
        } else {
            // test hook (LLAMA_ZERO_TEST_SUM_ORDER): the same sum in another valid order, per slice owner, to measure what a transport with its own order (NCCL) does to the optimizer
            std::vector<std::vector<float>> all((size_t) world);
            all[0].assign(in, in + n);
            for (int r = 1; r < world; ++r) {
                all[(size_t) r].resize((size_t) n);
                if (!dp->comm->recv_from(r, all[(size_t) r].data(), (size_t) n * sizeof(float))) return fail("reduce-scatter receive");
            }
            std::vector<float> v((size_t) world);
            for (int k = 0; k < world; ++k) {
                int64_t a, b; slice(k, &a, &b);
                for (int64_t i = a - g0; i < b - g0; ++i) {
                    for (int r = 0; r < world; ++r) v[(size_t) r] = all[(size_t) r][(size_t) i];
                    acc[(size_t) i] = zero_test_sum(v.data(), world, k, order);
                }
            }
        }
        for (float & x : acc) x *= inv_world;
        for (int r = 1; r < world; ++r) {
            int64_t a, b; slice(r, &a, &b);
            if (b > a && !dp->comm->send_to(r, acc.data() + (a - g0), (size_t) (b - a) * sizeof(float))) return fail("reduce-scatter send");
        }
        int64_t a, b; slice(0, &a, &b);
        if (b > a) memcpy(out, acc.data() + (a - g0), (size_t) (b - a) * sizeof(float));
        return true;
    }
    if (!dp->comm->send_to(0, in, (size_t) n * sizeof(float))) return fail("reduce-scatter send");
    int64_t a, b; slice(rank, &a, &b);
    if (b > a && !dp->comm->recv_from(0, out, (size_t) (b - a) * sizeof(float))) return fail("reduce-scatter receive");
    return true;
}

// the TCP star path, with the self-check of the test hook (the NCCL path checks itself inside zero_reduce_scatter_nccl)
bool zero_reduce_scatter(const float * in, int64_t g0, int64_t n, const int64_t * bounds, float * out, void * ud) {
    auto * dp = (llama_dp *) ud;
    if (!zero_reduce_scatter_impl(in, g0, n, bounds, out, ud)) return false;
    if (zero_check_path() && !dp->zero_nccl) {
        const std::vector<int64_t> wb = window_bounds(bounds, dp->cfg.world, g0, n);
        if (!zero_check_rs(dp, in, g0, n, wb, out)) return false;
    }
    return true;
}

bool zero_all_gather_impl(float * buf, int64_t g0, int64_t n, const int64_t * bounds, void * ud) {
    auto * dp = (llama_dp *) ud;
    llama_dp_scope scope(dp, "all_gather");
    if (dp->zero_nccl) return zero_all_gather_nccl(buf, g0, n, bounds, dp);
    const int world = dp->cfg.world, rank = dp->cfg.rank;
    auto fail = [&](const char * what) {
        dp->last_error = std::string("zero ") + what + " failed: " + dp->comm->last_error();
        fprintf(stderr, "[dp rank %d] %s\n", rank, dp->last_error.c_str());
        return false;
    };
    auto range = [&](int r, int64_t * a, int64_t * b) { *a = std::max(bounds[r], g0); *b = std::min(bounds[r + 1], g0 + n); if (*b < *a) *b = *a; };
    if (world == 1) return true;
    if (rank == 0) {
        for (int r = 1; r < world; ++r) {
            int64_t a, b; range(r, &a, &b);
            if (b > a && !dp->comm->recv_from(r, buf + (a - g0), (size_t) (b - a) * sizeof(float))) return fail("all-gather receive");
        }
    } else {
        int64_t a, b; range(rank, &a, &b);
        if (b > a && !dp->comm->send_to(0, buf + (a - g0), (size_t) (b - a) * sizeof(float))) return fail("all-gather send");
    }
    if (!dp->comm->broadcast(buf, (size_t) n * sizeof(float))) return fail("all-gather broadcast");
    return true;
}

bool zero_all_gather(float * buf, int64_t g0, int64_t n, const int64_t * bounds, void * ud) {
    auto * dp = (llama_dp *) ud;
    if (!zero_check_path() || dp->zero_nccl) return zero_all_gather_impl(buf, g0, n, bounds, ud);
    const std::vector<int64_t> wb = window_bounds(bounds, dp->cfg.world, g0, n);
    std::vector<float> snap;
    if (wb[(size_t) dp->cfg.rank + 1] > wb[(size_t) dp->cfg.rank]) snap.assign(buf + wb[(size_t) dp->cfg.rank], buf + wb[(size_t) dp->cfg.rank + 1]);
    if (!zero_all_gather_impl(buf, g0, n, bounds, ud)) return false;
    return zero_check_ag(dp, buf, snap, n, wb);
}

// sum of doubles over the ranks; every rank adds the same values in rank order, so the result is identical everywhere (each double travels as two exact floats)
bool zero_all_sum(double * v, int n, void * ud) {
    auto * dp = (llama_dp *) ud;
    llama_dp_scope scope(dp, "all_sum");
    const int world = dp->cfg.world, rank = dp->cfg.rank;
    if (world == 1) return true;
    if (!dp->comm->wire_f32()) {   // the hi / lo split of a double needs the exact F32 wire (a half-rounded sum would lose the low word)
        dp->last_error = "zero norm all-reduce needs the F32 wire";
        fprintf(stderr, "[dp rank %d] %s\n", rank, dp->last_error.c_str());
        return false;
    }
    std::vector<float> slots((size_t) world * n * 2, 0.0f);
    for (int i = 0; i < n; ++i) {
        const float hi = (float) v[i];
        slots[((size_t) rank * n + i) * 2]     = hi;
        slots[((size_t) rank * n + i) * 2 + 1] = (float) (v[i] - (double) hi);
    }
    if (!dp->comm->allreduce_sum_f16(slots.data(), slots.size())) {
        dp->last_error = "zero norm all-reduce failed: " + dp->comm->last_error();
        fprintf(stderr, "[dp rank %d] %s\n", rank, dp->last_error.c_str());
        return false;
    }
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int r = 0; r < world; ++r) s += (double) slots[((size_t) r * n + i) * 2] + (double) slots[((size_t) r * n + i) * 2 + 1];
        v[i] = s;
    }
    return true;
}

} // namespace

void llama_dp_zero_check_report(int rank, bool nccl) { zero_check_report(rank, nccl); }

// the collectives are public so that a test can wrap them (mutation checks)
bool llama_dp_zero_reduce_scatter(const float * in, int64_t g0, int64_t n, const int64_t * bounds, float * out, void * ud) { return zero_reduce_scatter(in, g0, n, bounds, out, ud); }
bool llama_dp_zero_all_gather(float * buf, int64_t g0, int64_t n, const int64_t * bounds, void * ud) { return zero_all_gather(buf, g0, n, bounds, ud); }
bool llama_dp_zero_all_sum(double * v, int n, void * ud) { return zero_all_sum(v, n, ud); }

bool llama_dp_zero_use_nccl(llama_dp * dp, int device, bool allow_tcp_fallback, std::string * why) {
    auto fail = [&](const std::string & m) { if (why) *why = m; return false; };
    if (!dp || !dp->comm) return fail("no connected data-parallel group");
    // the GPU device this rank stages through
    ggml_backend_dev_t gpu = nullptr;
    int seen = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU && seen++ == std::max(device, 0)) { gpu = d; break; }
    }
    coll_config cc;
    cc.rank = dp->cfg.rank; cc.world = dp->cfg.world; cc.topology = coll_topology::nccl;
    cc.op_timeout_ms = dp->cfg.timeout_ms; cc.connect_timeout_ms = dp->cfg.connect_timeout_ms;
    cc.allow_tcp_fallback = allow_tcp_fallback; cc.cuda_device = device;
    std::string w;
    std::unique_ptr<collective_group> g = collective_create(dp->comm.get(), cc, &w);   // the ranks vote over the star: an NCCL that fails anywhere fails everywhere
    if (!g) return fail("NCCL collectives: " + w);
    if (!g->caps().nccl) {   // the explicit TCP fallback was taken on every rank: the star it is
        dp->zero_nccl.reset();
        return true;
    }
    if (!gpu) return fail("NCCL collectives: no GPU device for the staging buffers");
    auto st = std::make_shared<llama_dp::zero_nccl_stage>();
    st->dev     = gpu;
    st->backend = ggml_backend_dev_init(gpu, nullptr);
    if (!st->backend) return fail("NCCL collectives: cannot open the GPU backend for the staging buffers");
    st->st.active = true;
    dp->zero_stage = std::move(st);
    dp->zero_nccl  = std::move(g);
    return true;
}

llama_dp_zero_nccl_stats llama_dp_zero_nccl_get_stats(const llama_dp * dp) {
    return dp && dp->zero_stage ? dp->zero_stage->st : llama_dp_zero_nccl_stats{};
}

bool llama_dp_zero_install(ggml_opt_context_t opt, llama_dp * dp, int stage, int64_t window_floats, std::string * why) {
    if (!dp || !dp->comm) { if (why) *why = "no connected data-parallel group"; return false; }
    if (stage < 1 || stage > 3) { if (why) *why = "--zero " + std::to_string(stage) + ": stages 1, 2 and 3 exist (docs/multi-gpu-training.md)"; return false; }
    ggml_opt_zero_comm c = {};
    c.stage          = stage;
    c.rank           = dp->cfg.rank;
    c.world          = dp->cfg.world;
    c.reduce_scatter = zero_reduce_scatter;
    c.all_gather     = zero_all_gather;
    c.all_sum        = zero_all_sum;
    c.post_step      = dp->cfg.param_sync == LLAMA_DP_SYNC_NONE ? nullptr : llama_dp_post_step;
    c.ud             = dp;
    c.window_floats  = window_floats;
    ggml_opt_set_zero(opt, &c);
    return true;
}

// ---- optimizer-state files ----------------------------------------------------------------------------------------------------------------------
// layout of "SZST2": a header {magic, u32 kind (0 full, 1 shard), world, rank, pad, i64 iter, u32 nrecords, u32 crc of everything after the header}, then the records, each a
// header {param name, key, type, full_numel, off, count} and `count` elements of the type: a slice [off, off+count) of the canonical full state tensor `key` of `param`
// (the key set depends on the optimizer: m / v, buf, row / col / scratch, m_q / m_s / v_q / v_s, master). A full file holds every tensor whole (off 0, count full_numel),
// in (param, key) order, so any world size and any ownership layout can take its slices from it; a shard holds the slices of one rank. Files are written whole to a temporary
// name and renamed, and are CRC checked on load.

namespace {

struct zero_hdr { char magic[8]; uint32_t kind, world, rank, pad; int64_t iter; uint32_t nrec, crc; };
struct zero_rec { char param[120]; char key[16]; int32_t type, pad; int64_t full_numel, off, count; };

struct zero_blob { zero_rec h; std::vector<uint8_t> data; };

bool zero_make_rec(const ggml_opt_zero_slice & s, zero_rec * r, std::string * why) {
    *r = {};
    if (strlen(s.param) >= sizeof r->param || strlen(s.key) >= sizeof r->key) {
        if (why) *why = std::string("parameter name too long for a checkpoint: ") + s.param;
        return false;
    }
    strcpy(r->param, s.param); strcpy(r->key, s.key);
    r->type = (int32_t) s.type; r->full_numel = s.full_numel; r->off = s.off; r->count = s.count;
    return true;
}

size_t zero_rec_bytes(const zero_rec & r) { return (size_t) r.count * ggml_type_size((enum ggml_type) r.type); }

bool zero_write(const std::string & path, uint32_t kind, uint32_t world, uint32_t rank, int64_t iter, const std::vector<zero_blob> & recs, std::string * why) {
    const std::string tmp = path + ".tmp";
    FILE * f = fopen(tmp.c_str(), "wb");
    if (!f) { if (why) *why = "cannot write " + tmp; return false; }
    zero_hdr h = {};
    memcpy(h.magic, "SZST2", 5);
    h.kind = kind; h.world = world; h.rank = rank; h.iter = iter; h.nrec = (uint32_t) recs.size();
    uint32_t crc = 0;
    for (const auto & r : recs) { crc = tp_crc32c(crc, &r.h, sizeof r.h); crc = tp_crc32c(crc, r.data.data(), r.data.size()); }
    h.crc = crc;
    bool ok = fwrite(&h, sizeof h, 1, f) == 1;
    for (const auto & r : recs) {
        ok = ok && fwrite(&r.h, sizeof r.h, 1, f) == 1 && (r.data.empty() || fwrite(r.data.data(), 1, r.data.size(), f) == r.data.size());
    }
    if (fclose(f) != 0 || !ok || rename(tmp.c_str(), path.c_str()) != 0) { if (why) *why = "cannot write " + path; return false; }
    return true;
}

bool zero_read(const std::string & path, zero_hdr * h, std::vector<zero_blob> * recs, std::string * why) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) { if (why) *why = "cannot open " + path; return false; }
    fseek(f, 0, SEEK_END);
    const long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    bool ok = fread(h, sizeof *h, 1, f) == 1 && memcmp(h->magic, "SZST2", 5) == 0 && fsize >= 0;
    uint32_t crc = 0;
    int64_t left = ok ? (int64_t) fsize - (int64_t) sizeof *h : 0;
    for (uint32_t i = 0; ok && i < h->nrec; ++i) {
        zero_blob b;
        // a header that claims more than the file holds must not size an allocation
        ok = left >= (int64_t) sizeof b.h && fread(&b.h, sizeof b.h, 1, f) == 1;
        if (!ok) break;
        left -= (int64_t) sizeof b.h;
        b.h.param[sizeof b.h.param - 1] = 0; b.h.key[sizeof b.h.key - 1] = 0;
        const bool type_ok = b.h.type >= 0 && b.h.type < GGML_TYPE_COUNT && (b.h.type == GGML_TYPE_F32 || b.h.type == GGML_TYPE_BF16 || b.h.type == GGML_TYPE_F16 || b.h.type == GGML_TYPE_I8);
        ok = type_ok && b.h.count >= 0 && b.h.off >= 0 && b.h.off + b.h.count <= b.h.full_numel && (int64_t) zero_rec_bytes(b.h) <= left;
        if (!ok) break;
        b.data.resize(zero_rec_bytes(b.h));
        ok = b.data.empty() || fread(b.data.data(), 1, b.data.size(), f) == b.data.size();
        left -= (int64_t) b.data.size();
        crc = tp_crc32c(crc, &b.h, sizeof b.h); crc = tp_crc32c(crc, b.data.data(), b.data.size());
        recs->push_back(std::move(b));
    }
    ok = ok && left == 0 && crc == h->crc;
    fclose(f);
    if (!ok && why) *why = path + " is not a complete optimizer-state file";
    return ok;
}

} // namespace

bool llama_dp_zero_save(ggml_opt_context_t opt, llama_dp * dp, const std::string & path, bool sharded, std::string * why) {
    ggml_opt_zero_stats st;
    if (!ggml_opt_zero_get_stats(opt, &st)) { if (why) *why = "the optimizer is not a ZeRO optimizer (or was not built yet)"; return false; }
    if (st.total_elems < 0) { if (why) *why = "the optimizer has not run yet: nothing to save"; return false; }
    const int n = ggml_opt_zero_slice_count(opt);   // 0 for an optimizer without state (plain SGD): the file then holds the step counter only
    std::vector<zero_blob> mine((size_t) n);
    for (int i = 0; i < n; ++i) {
        ggml_opt_zero_slice s;
        ggml_opt_zero_slice_info(opt, i, &s);
        if (!zero_make_rec(s, &mine[(size_t) i].h, why)) return false;
        mine[(size_t) i].data.resize(zero_rec_bytes(mine[(size_t) i].h));
        ggml_opt_zero_slice_read(opt, i, mine[(size_t) i].data.data());
    }
    auto order = [](const zero_blob & a, const zero_blob & b) {
        const int c = strcmp(a.h.param, b.h.param); if (c) return c < 0;
        const int d = strcmp(a.h.key, b.h.key);     if (d) return d < 0;
        return a.h.off < b.h.off;
    };
    std::sort(mine.begin(), mine.end(), order);
    if (sharded) {
        return zero_write(path + ".rank" + std::to_string(st.rank) + "of" + std::to_string(st.world), 1, (uint32_t) st.world, (uint32_t) st.rank, st.iter, mine, why);
    }
    // full: every rank sends its slices to rank 0, which puts them back together; only rank 0 writes
    bool ok = true;
    std::vector<zero_blob> full;
    if (st.rank != 0) {
        uint64_t cnt = mine.size();
        ok = dp->comm->send_to(0, &cnt, sizeof cnt);
        for (size_t i = 0; ok && i < mine.size(); ++i) {
            ok = dp->comm->send_to(0, &mine[i].h, sizeof mine[i].h) && (mine[i].data.empty() || dp->comm->send_to(0, mine[i].data.data(), mine[i].data.size()));
        }
        if (!ok) { dp->last_error = "state gather failed: " + dp->comm->last_error(); if (why) *why = dp->last_error; return false; }
    } else {
        std::vector<zero_blob> all = std::move(mine);
        for (int r = 1; r < st.world && ok; ++r) {
            uint64_t cnt = 0;
            ok = dp->comm->recv_from(r, &cnt, sizeof cnt);
            for (uint64_t i = 0; ok && i < cnt; ++i) {
                zero_blob b;
                ok = dp->comm->recv_from(r, &b.h, sizeof b.h);
                if (!ok) break;
                b.h.param[sizeof b.h.param - 1] = 0; b.h.key[sizeof b.h.key - 1] = 0;
                b.data.resize(zero_rec_bytes(b.h));
                ok = b.data.empty() || dp->comm->recv_from(r, b.data.data(), b.data.size());
                all.push_back(std::move(b));
            }
        }
        if (!ok) { dp->last_error = "state gather failed: " + dp->comm->last_error(); if (why) *why = dp->last_error; }
        std::sort(all.begin(), all.end(), order);
        for (size_t i = 0; ok && i < all.size();) {
            zero_blob w;
            w.h = all[i].h; w.h.off = 0; w.h.count = w.h.full_numel;
            const size_t ts = ggml_type_size((enum ggml_type) w.h.type);
            w.data.assign((size_t) w.h.full_numel * ts, 0);
            int64_t covered = 0;
            size_t j = i;
            for (; j < all.size() && !strcmp(all[j].h.param, all[i].h.param) && !strcmp(all[j].h.key, all[i].h.key); ++j) {
                memcpy(w.data.data() + (size_t) all[j].h.off * ts, all[j].data.data(), all[j].data.size());
                covered += all[j].h.count;
            }
            if (covered != w.h.full_numel) {
                ok = false;
                if (why) *why = std::string("the ranks' state slices of ") + w.h.param + " '" + w.h.key + "' do not add up to the whole (" + std::to_string(covered) + " of " + std::to_string(w.h.full_numel) + ")";
            }
            full.push_back(std::move(w));
            i = j;
        }
        if (ok && !zero_write(path, 0, (uint32_t) st.world, 0, st.iter, full, why)) ok = false;
    }
    // every rank learns whether rank 0 wrote it
    double flag = ok ? 0.0 : 1.0;
    if (!zero_all_sum(&flag, 1, dp)) { if (why) *why = dp->last_error; return false; }
    if (flag != 0.0) { if (why && why->empty()) *why = "rank 0 could not write the state"; return false; }
    return true;
}

bool llama_dp_zero_load(ggml_opt_context_t opt, llama_dp * dp, const std::string & path, std::string * why) {
    (void) dp;
    ggml_opt_zero_stats st;
    if (!ggml_opt_zero_get_stats(opt, &st)) { if (why) *why = "the optimizer is not a ZeRO optimizer (or was not built yet)"; return false; }
    zero_hdr h = {};
    std::vector<zero_blob> recs;
    std::string p = path;
    if (!zero_read(p, &h, &recs, nullptr)) {   // not a (readable) full state: the shard of this rank, if there is one
        p = path + ".rank" + std::to_string(st.rank) + "of" + std::to_string(st.world);
        recs.clear();
    }
    if (!zero_read(p, &h, &recs, why)) {
        if (why && p != path) *why += " (no full state at " + path + " and no shard for rank " + std::to_string(st.rank) + " of " + std::to_string(st.world) +
                                     "; a sharded state only loads into the world size it was saved with)";
        return false;
    }
    if (h.kind == 1 && ((int) h.world != st.world || (int) h.rank != st.rank)) {
        if (why) *why = "sharded state of rank " + std::to_string(h.rank) + " of " + std::to_string(h.world) + " does not fit rank " + std::to_string(st.rank) + " of " + std::to_string(st.world) + " (save a full state to change the world size)";
        return false;
    }
    for (const auto & r : recs) {
        if (!ggml_opt_zero_stage_state(opt, r.h.param, r.h.key, (enum ggml_type) r.h.type, r.h.full_numel, r.h.off, r.h.count, r.data.data())) {
            if (why) *why = std::string("cannot take the state slice ") + r.h.param + " '" + r.h.key + "'";
            return false;
        }
    }
    if (!ggml_opt_zero_commit_state(opt, h.iter)) { if (why) *why = "the state does not cover this rank's slices"; return false; }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// durable distributed checkpoints
// ---------------------------------------------------------------------------------------------------------------------------------
bool llama_dp_ckpt_save(ggml_opt_context_t opt, llama_dp * dp, const llama_dp_ckpt_args & a, std::string * out_dir, std::string * why) {
    llama_dp_scope scope(dp, "checkpoint");
    auto fail = [&](const std::string & m) { if (why) *why = m; return false; };
    ggml_opt_zero_stats st;
    if (!ggml_opt_zero_get_stats(opt, &st) || st.total_elems < 0) return fail("the optimizer is not a ZeRO optimizer or has not run yet: nothing to save");
    // the parameters: replicated (stage 1 / 2), or gathered from the shards (stage 3; collective: every rank walks the same order)
    std::vector<std::vector<uint8_t>> pbuf;
    for (ggml_tensor * t : a.params) {
        if (a.zero3_base) break;   // sharded: each rank writes its own shard below
        std::vector<uint8_t> b(ggml_nbytes(t));
        if (a.zero3) { if (!ggml_opt_zero_param_get(opt, t, b.data())) return fail(std::string("cannot gather parameter ") + ggml_get_name(t)); }
        else if (st.rank == 0) ggml_backend_tensor_get(t, b.data(), 0, b.size());
        if (st.rank == 0) pbuf.push_back(std::move(b));
    }
    const int n = ggml_opt_zero_slice_count(opt);
    sckp_dist_save_args da;
    da.root = a.root; da.keep_last = a.keep_last; da.is_pinned = a.is_pinned; da.step = a.step; da.generation = dp->cfg.generation;
    da.id = a.id; da.meta = a.meta; da.verify_hash = a.verify_hash; da.hook = a.hook;
    da.meta["zero_world"] = std::to_string(st.world);
    da.write_rank = [&](int rank, sckp_file_writer & w, std::string * e) {
        if (a.zero3_base) {   // this rank's shard of every parameter, in the order of a.params; the index carries the range so a load can check it
            std::string pindex;
            for (size_t i = 0; i < a.params.size(); ++i) {
                const ggml_tensor * t = a.params[i];
                int64_t lo = 0, hi = 0;
                if (!ggml_opt_zero_param_shard_range(opt, t, &lo, &hi)) { if (e) *e = std::string("no shard for parameter ") + ggml_get_name(t) + " (no step has built the graph yet)"; return false; }
                std::vector<uint8_t> b((size_t) (hi - lo) * ggml_type_size(t->type));
                if (!ggml_opt_zero_param_shard_get(opt, t, b.data())) { if (e) *e = std::string("cannot read the shard of ") + ggml_get_name(t); return false; }
                if (!w.add(std::string("pshard.") + ggml_get_name(t), ggml_type_name(t->type), { hi - lo }, b.data(), b.size(), e)) return false;
                pindex += std::string(ggml_get_name(t)) + "\t" + std::to_string((int) t->type) + "\t" + std::to_string((long long) ggml_nelements(t)) + "\t" + std::to_string((long long) lo) + "\t" + std::to_string((long long) hi) + "\n";
            }
            if (!w.add_blob("pshard.index", pindex, e)) return false;
        } else if (rank == 0) {
            for (size_t i = 0; i < a.params.size(); ++i) {
                const ggml_tensor * t = a.params[i];
                const std::vector<int64_t> shape(t->ne, t->ne + ggml_n_dims(t));
                if (!w.add(std::string("param.") + ggml_get_name(t), ggml_type_name(t->type), shape, pbuf[i].data(), pbuf[i].size(), e)) return false;
            }
        }
        std::string index;
        for (int i = 0; i < n; ++i) {
            ggml_opt_zero_slice s;
            if (!ggml_opt_zero_slice_info(opt, i, &s)) { if (e) *e = "optimizer slice " + std::to_string(i) + " is not available"; return false; }
            std::vector<uint8_t> data((size_t) s.count * ggml_type_size(s.type));
            if (!ggml_opt_zero_slice_read(opt, i, data.data())) { if (e) *e = std::string("cannot read the optimizer slice ") + s.param; return false; }
            index += std::to_string(i) + "\t" + s.param + "\t" + s.key + "\t" + std::to_string((int) s.type) + "\t" + std::to_string((long long) s.full_numel) + "\t" + std::to_string((long long) s.off) + "\t" + std::to_string((long long) s.count) + "\n";
            if (!w.add("zs." + std::to_string(i), ggml_type_name(s.type), { (int64_t) s.count }, data.data(), data.size(), e)) return false;
        }
        if (!w.add_blob("zs.index", index, e)) return false;
        const int64_t it = st.iter;
        if (!w.add("opt.iter", "i64", {}, &it, sizeof it, e)) return false;
        std::string rng(ggml_opt_state_serialize_rng(opt, nullptr, 0), '\0');
        ggml_opt_state_serialize_rng(opt, &rng[0], rng.size());
        return w.add_blob("opt.rng", rng, e);
    };
    const sckp_dist_group g = sckp_dist_group_tp(*dp->comm);
    return sckp_dist_save(g, da, out_dir, why);
}

bool llama_dp_ckpt_load(ggml_opt_context_t opt, llama_dp * dp, const std::string & dir, const sckp_identity & want, const std::vector<ggml_tensor *> & params,
                             sckp_manifest * manifest, std::string * why) {
    auto fail = [&](const std::string & m) { if (why) *why = m; return false; };
    ggml_opt_zero_stats st;
    if (!ggml_opt_zero_get_stats(opt, &st)) return fail("the optimizer is not a ZeRO optimizer (or was not built yet)");
    sckp_manifest m; std::string mine, e2;
    if (!sckp_dist_open(dir, want, st.rank, &m, &mine, &e2)) return fail(e2);
    // parameters: a base-weight stage 3 checkpoint carries each rank's own shards (pshard.*, staged below); otherwise rank 0's file holds the full parameters
    bool sharded_params = false;
    {
        sckp_file_reader rp;
        std::string pidx;
        sharded_params = rp.open(mine, &e2) && rp.find("pshard.index") != nullptr;
    }
    if (!sharded_params) {
        const sckp_file_info * f0 = nullptr;
        for (const auto & f : m.files) if (f.rank == 0) f0 = &f;
        if (!f0) return fail(dir + ": the manifest lists no state file for rank 0");
        sckp_file_reader r0;
        if (!r0.open(dir + "/" + f0->name, &e2) || !sckp_read_params(r0, params, &e2)) return fail(dir + ": " + e2);
    }
    sckp_file_reader r;
    if (!r.open(mine, &e2)) return fail(dir + ": " + e2);
    if (sharded_params) {
        std::string pidx;
        if (!r.read_blob("pshard.index", &pidx, &e2)) return fail(dir + ": " + e2);
        size_t pos = 0;
        while (pos < pidx.size()) {
            size_t nl = pidx.find('\n', pos);
            if (nl == std::string::npos) nl = pidx.size();
            std::vector<std::string> f; size_t b0 = pos;
            for (;;) { const size_t b = pidx.find('\t', b0); if (b == std::string::npos || b >= nl) { f.push_back(pidx.substr(b0, nl - b0)); break; } f.push_back(pidx.substr(b0, b - b0)); b0 = b + 1; }
            pos = nl + 1;
            if (f.size() != 5) return fail(dir + ": malformed parameter shard index");
            char * end = nullptr;
            const long ty = strtol(f[1].c_str(), &end, 10);
            const long long numel = strtoll(f[2].c_str(), &end, 10), lo = strtoll(f[3].c_str(), &end, 10), hi = strtoll(f[4].c_str(), &end, 10);
            const sckp_entry * pe = r.find("pshard." + f[0]);
            if (!pe || ty < 0 || ty >= GGML_TYPE_COUNT || lo < 0 || hi < lo || hi > numel || pe->nbytes != (uint64_t) (hi - lo) * ggml_type_size((enum ggml_type) ty)) return fail(dir + ": parameter shard " + f[0] + " is missing or malformed");
            std::vector<uint8_t> data((size_t) pe->nbytes);
            if (!r.read(*pe, data.data(), data.size(), &e2)) return fail(dir + ": " + e2);
            if (!ggml_opt_zero_param_shard_stage(opt, f[0].c_str(), (enum ggml_type) ty, numel, lo, hi, data.data()))
                return fail("the parameter shard " + f[0] + " of the checkpoint is not the one this rank owns (a different world size, optimizer or layout: sharded base weights resume only into the same world)");
        }
    }
    std::string index;
    int64_t iter = 0;
    const sckp_entry * ie = r.find("opt.iter");
    if (!ie || ie->nbytes != 8 || !r.read(*ie, &iter, 8, &e2) || !r.read_blob("zs.index", &index, &e2)) return fail(dir + ": " + (e2.empty() ? std::string("the state file lacks its index or step counter") : e2));
    size_t pos = 0;
    while (pos < index.size()) {
        size_t nl = index.find('\n', pos);
        if (nl == std::string::npos) nl = index.size();
        std::vector<std::string> f; size_t a = pos;
        for (;;) { const size_t b = index.find('\t', a); if (b == std::string::npos || b >= nl) { f.push_back(index.substr(a, nl - a)); break; } f.push_back(index.substr(a, b - a)); a = b + 1; }
        pos = nl + 1;
        if (f.size() != 7) return fail(dir + ": malformed slice index");
        const sckp_entry * e = r.find("zs." + f[0]);
        auto num = [](const std::string & x, int64_t * v) { char * end = nullptr; errno = 0; const long long q = strtoll(x.c_str(), &end, 10); *v = q; return !x.empty() && end && *end == 0 && errno == 0; };
        int64_t ty64 = -1, full = 0, off = 0, cnt = 0;
        if (!num(f[3], &ty64) || !num(f[4], &full) || !num(f[5], &off) || !num(f[6], &cnt)) return fail(dir + ": slice " + f[0] + " has a non-numeric index field");
        const int ty = (int) ty64;
        if (!e || ty < 0 || ty >= GGML_TYPE_COUNT || cnt < 0 || off < 0 || off + cnt > full || e->nbytes != (uint64_t) cnt * ggml_type_size((enum ggml_type) ty)) return fail(dir + ": slice " + f[0] + " is missing or malformed");
        std::vector<uint8_t> data((size_t) e->nbytes);
        if (!r.read(*e, data.data(), data.size(), &e2)) return fail(dir + ": " + e2);
        if (!ggml_opt_zero_stage_state(opt, f[1].c_str(), f[2].c_str(), (enum ggml_type) ty, full, off, cnt, data.data())) return fail(std::string("cannot take the state slice ") + f[1] + " '" + f[2] + "'");
    }
    std::string rng;
    if (!r.read_blob("opt.rng", &rng, &e2) || !ggml_opt_state_restore_rng(opt, rng.data(), rng.size())) return fail(dir + ": the generator state is missing or invalid");
    if (!ggml_opt_zero_commit_state(opt, iter)) return fail("the checkpoint does not cover this rank's slices (a different partition: same world size and layout are required)");
    (void) dp;
    if (manifest) *manifest = std::move(m);
    return true;
}
