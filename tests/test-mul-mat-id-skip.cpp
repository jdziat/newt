// MUL_MAT_ID with a NEGATIVE expert id = a skipped (token, slot) pair, CPU backend (the contract the expert-parallel sort-and-compact dispatch relies on, src/llama-ep.cpp):
//   forward   a skipped pair costs no matmul and its dst row is exactly zero (even when the dst buffer held garbage); every other row equals the same call with the skipped pairs removed
//   back_w    the weight gradient ignores skipped pairs (equal to the gradient with the pairs removed, whatever the gradient rows of the skipped pairs hold)
//   back_x    the F32 and the quantized (MUL_MAT_ID_BACK_X) paths give a zero input gradient for skipped pairs and the unchanged gradient elsewhere
// TEST_SKIP_BACKEND=gpu runs the same contract on the first GPU device (CUDA): extra types F16 / BF16 / Q4_K, and a Qwen4-shaped case (256 experts, top 8, FF 512) plus the
// sort-and-compact layout (one slot per row, 8-row blocks per expert, tail slots -1). A GPU result is compared to the same GPU kernel on the unskipped call with a relative
// tolerance (different tiles, TF32 on F32 experts), but a skipped row must still be EXACTLY zero. TEST_SKIP_BENCH=1 times padded vs compact layouts (see bench()).
// TEST_SKIP_MUTATE=1 makes the reference treat a skipped pair as expert 0 (the pre-contract kernel behaviour would crash or compute it): the test must then fail.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <chrono>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); g_fail++; } } while (0)

static int64_t K = 32, M = 24, E = 5, NU = 3, NT = 11;   // k, m, experts, slots, tokens (the Qwen4-shaped cases overwrite them)
static bool g_gpu = false;                                 // TEST_SKIP_BACKEND=gpu

static std::vector<float> rnd(size_t n, std::mt19937 & g) { std::uniform_real_distribution<float> d(-1, 1); std::vector<float> v(n); for (auto & x : v) { x = d(g); } return v; }

struct result { std::vector<float> y, dw, dx; };

// one graph: y = mul_mat_id(w, x, ids); loss = sum(y * r); gradients of w and x. `fill_garbage`: the dst buffer is poisoned with NaN first.
static bool x_bcast = true;   // x has one column per token (broadcast over the slots) or one per (token, slot)
static result run(ggml_type wtype, const std::vector<float> & w, const std::vector<float> & x, const std::vector<float> & r, const std::vector<int32_t> & ids, bool poison) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 3);
    ggml_backend_t gpu = g_gpu ? ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr) : nullptr;
    if (g_gpu && !gpu) { fprintf(stderr, "no GPU device\n"); exit(2); }
    ggml_backend_t be = gpu ? gpu : cpu;
    ggml_backend_t bes[2] = { be, cpu };
    ggml_context * cs = ggml_init({ ggml_tensor_overhead() * 8, nullptr, true });
    ggml_tensor * W = ggml_new_tensor_3d(cs, wtype, K, M, E);
    ggml_tensor * X = ggml_new_tensor_3d(cs, GGML_TYPE_F32, K, x_bcast ? 1 : NU, NT);
    ggml_tensor * R = ggml_new_tensor_3d(cs, GGML_TYPE_F32, M, NU, NT);
    if (wtype == GGML_TYPE_F32) { ggml_set_param(W); }
    ggml_set_param(X);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(cs, be);
    if (wtype == GGML_TYPE_F32) { ggml_backend_tensor_set(W, w.data(), 0, ggml_nbytes(W)); }
    else { std::vector<char> q(ggml_nbytes(W)); ggml_get_type_traits(wtype)->from_float_ref(w.data(), q.data(), (int64_t) w.size()); ggml_backend_tensor_set(W, q.data(), 0, q.size()); }
    ggml_backend_tensor_set(X, x.data(), 0, ggml_nbytes(X));
    ggml_backend_tensor_set(R, r.data(), 0, ggml_nbytes(R));
    ggml_context * c = ggml_init({ ggml_tensor_overhead() * 256 + ggml_graph_overhead_custom(256, true), nullptr, true });
    ggml_tensor * I = ggml_new_tensor_2d(c, GGML_TYPE_I32, NU, NT);
    ggml_set_input(I);
    ggml_tensor * y = ggml_mul_mat_id(c, W, X, I);
    ggml_set_output(y);   // read back after the graph: the allocator must not reuse its memory
    ggml_tensor * loss = ggml_sum(c, ggml_mul(c, y, R));
    ggml_set_loss(loss);
    ggml_cgraph * gf = ggml_new_graph_custom(c, 256, true);
    ggml_build_forward_expand(gf, loss);
    ggml_build_backward_expand(c, gf, nullptr, GGML_TYPE_F32, nullptr);
    ggml_backend_sched_t sched = ggml_backend_sched_new(bes, nullptr, gpu ? 2 : 1, 256, false, true);
    ggml_backend_sched_alloc_graph(sched, gf);
    ggml_graph_reset(gf);
    ggml_backend_tensor_set(I, ids.data(), 0, ids.size() * 4);
    if (poison) { std::vector<float> nan(ggml_nelements(y), NAN); ggml_backend_tensor_set(y, nan.data(), 0, nan.size() * 4); }
    CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "compute");
    result out;
    out.y.resize(ggml_nelements(y)); ggml_backend_tensor_get(y, out.y.data(), 0, out.y.size() * 4);
    if (ggml_tensor * g = ggml_graph_get_grad(gf, W)) { out.dw.resize(ggml_nelements(g)); ggml_backend_tensor_get(g, out.dw.data(), 0, out.dw.size() * 4); }
    if (ggml_tensor * g = ggml_graph_get_grad(gf, X)) { out.dx.resize(ggml_nelements(g)); ggml_backend_tensor_get(g, out.dx.data(), 0, out.dx.size() * 4); }
    ggml_backend_sched_free(sched); ggml_free(c); ggml_backend_buffer_free(buf); ggml_free(cs); if (gpu) { ggml_backend_free(gpu); } ggml_backend_free(cpu);
    return out;
}

static double maxdiff(const std::vector<float> & a, const std::vector<float> & b) { double m = 0; for (size_t i = 0; i < a.size(); ++i) { m = std::fmax(m, std::fabs((double) a[i] - b[i])); } return m; }

static double absmax(const std::vector<float> & a) { double m = 0; for (float v : a) { m = std::fmax(m, std::fabs((double) v)); } return m; }

// ids: the call under test (skipped pairs are -1, is_skip marks them). The reference is the same call with the skipped pairs routed to expert 0 and their gradient rows zeroed.
static void check_layout(ggml_type wtype, const char * name, const std::vector<int32_t> & ids, const std::vector<bool> & is_skip, std::mt19937 & g) {
    const auto w = rnd((size_t) (K * M * E), g), x = rnd((size_t) (K * (x_bcast ? 1 : NU) * NT), g), r = rnd((size_t) (M * NU * NT), g);
    std::vector<int32_t> skipped = ids, ref_ids = ids;
    // the reference routes a skipped pair to an expert its token does not use otherwise (the CUDA mmq / mmf kernels size an expert's column tile by the token count, so
    // a token listing one expert in two slots is outside what they promise; the skipped call itself has no such pair)
    for (size_t p = 0; p < ids.size(); ++p) {
        if (!is_skip[p]) { continue; }
        skipped[p] = -1;
        const size_t t0 = p / (size_t) NU * (size_t) NU;
        int32_t e = 0;
        for (bool clash = true; clash; ++e) { clash = false; for (size_t q = t0; q < t0 + (size_t) NU; ++q) { clash |= q != p && ref_ids[q] == e; } if (!clash) { break; } }
        ref_ids[p] = e;
    }
    std::vector<float> r0 = r;
    for (size_t p = 0; p < ids.size(); ++p) { if (is_skip[p]) { std::fill(r0.begin() + (long) p * M, r0.begin() + (long) (p + 1) * M, 0.0f); } }
    if (getenv("TEST_SKIP_MUTATE")) { r0 = r; }   // mutant: skipped pairs are expert 0 with their real gradient
    const result ref = run(wtype, w, x, r0, ref_ids, false);
    const result sk  = run(wtype, w, x, r, skipped, true);   // poisoned dst: a skipped row must still come out exactly zero
    const double tol = g_gpu ? 5e-3 : 0.0;                    // relative to the largest reference value; GPU tiles / TF32 differ between the two calls
    const double ys = absmax(ref.y);
    bool zero_rows = true, same_rows = true;
    size_t n_zero_bad = 0;
    for (size_t p = 0; p < ids.size(); ++p) {
        for (int64_t j = 0; j < M; ++j) {
            const float a = sk.y[(size_t) p * M + j];
            if (is_skip[p]) { if (a != 0.0f) { zero_rows = false; ++n_zero_bad; } }
            else { same_rows &= std::fabs((double) a - ref.y[(size_t) p * M + j]) <= tol * ys; }
        }
    }
    CHECK(zero_rows, "%s: a skipped pair's dst row is not exactly zero (%zu values)", name, n_zero_bad);
    { double lm = 0; for (size_t p = 0; p < ids.size(); ++p) { if (!is_skip[p]) { for (int64_t j = 0; j < M; ++j) { lm = std::fmax(lm, std::fabs((double) sk.y[(size_t) p * M + j] - ref.y[(size_t) p * M + j])); } } } printf("  %s: live rows worst gap %.2e (scale %.2e)\n", name, lm, ys);
        if (getenv("TEST_SKIP_VERBOSE")) { int shown = 0; for (size_t p = 0; p < ids.size() && shown < 12; ++p) { if (is_skip[p]) { continue; } double d = 0; for (int64_t j = 0; j < M; ++j) { d = std::fmax(d, std::fabs((double) sk.y[(size_t) p * M + j] - ref.y[(size_t) p * M + j])); } if (d > tol * ys) { printf("    pair %zu (token %zu slot %zu) expert %d: gap %.2e sk %.3f ref %.3f\n", p, p / (size_t) NU, p % (size_t) NU, ids[p], d, sk.y[(size_t) p * M], ref.y[(size_t) p * M]); ++shown; } } } }
    CHECK(same_rows, "%s: a live row differs from the unskipped call", name);
    if (!ref.dw.empty()) { const double d = maxdiff(sk.dw, ref.dw); printf("  %s: d(w) worst gap %.2e (scale %.2e)\n", name, d, absmax(ref.dw)); CHECK(d <= (g_gpu ? tol * absmax(ref.dw) : 1e-5), "%s: weight gradient differs with skipped pairs (%.2e)", name, d); }
    const double dxm = maxdiff(sk.dx, ref.dx);
    printf("  %s: d(x) worst gap %.2e (scale %.2e)\n", name, dxm, absmax(ref.dx));
    CHECK(dxm <= (g_gpu ? tol * absmax(ref.dx) : 1e-5), "%s: input gradient differs with skipped pairs (%.2e)", name, dxm);
    // a skipped pair's own x gradient row must be zero exactly (x per slot)
    if (!x_bcast) {
        size_t bad = 0;
        for (size_t p = 0; p < ids.size(); ++p) { if (is_skip[p]) { for (int64_t j = 0; j < K; ++j) { bad += sk.dx[(size_t) p * K + j] != 0.0f; } } }
        CHECK(bad == 0, "%s: %zu non-zero input-gradient values on skipped pairs", name, bad);
    }
}

// the small original shape: random experts, every 4th pair and token 7 skipped
static void check_type(ggml_type wtype, const char * name) {
    K = 32; M = 24; E = 5; NU = 3; NT = 11; x_bcast = true;
    std::mt19937 g(3);
    std::vector<int32_t> ids((size_t) (NU * NT));
    for (auto & i : ids) { i = (int32_t) (g() % E); }
    std::vector<bool> is_skip(ids.size(), false);
    for (size_t p = 0; p < ids.size(); ++p) { if (p % 4 == 1 || (p / NU) == 7) { is_skip[p] = true; } }
    check_layout(wtype, name, ids, is_skip, g);
}

// Qwen4-shaped: 256 experts, top 8 (slots per token), hidden / FF 512 (K % 256 == 0 for Q4_K); every 4th pair and token 7 skipped
static void check_qwen4_topk(ggml_type wtype, const char * name) {
    K = 512; M = 512; E = 256; NU = 8; NT = 48; x_bcast = true;
    std::mt19937 g(5);
    std::vector<int32_t> ids((size_t) (NU * NT));
    for (auto & i : ids) { i = (int32_t) (g() % E); }
    std::vector<bool> is_skip(ids.size(), false);
    for (size_t p = 0; p < ids.size(); ++p) { if (p % 4 == 1 || (p / NU) == 7) { is_skip[p] = true; } }
    check_layout(wtype, name, ids, is_skip, g);
}

// one token, top 8: the single-token decode kernels (mmvq / mmvf); slots 1, 4 and 6 skipped
static void check_single(ggml_type wtype, const char * name) {
    K = 512; M = 512; E = 256; NU = 8; NT = 1; x_bcast = true;
    std::mt19937 g(9);
    std::vector<int32_t> ids((size_t) NU);
    for (size_t i = 0; i < ids.size(); ++i) { ids[i] = (int32_t) ((i * 31 + g() % 7) % E); }
    std::vector<bool> is_skip(ids.size(), false);
    is_skip[1] = is_skip[4] = is_skip[6] = true;
    check_layout(wtype, name, ids, is_skip, g);
}

// the expert-parallel layout: one slot per row, rows sorted by expert, each expert padded to a multiple of 8 rows (padding rows keep the expert id), the tail -1; x per row
static void check_compact8(ggml_type wtype, const char * name, bool hot = false) {   // hot: expert 77 gets 1500 rows (many column tiles of one expert)
    K = 512; M = 512; E = 256; NU = 1; NT = hot ? 4096 : 2560; x_bcast = false;   // about 2100 rows in blocks, the rest is the -1 tail
    std::mt19937 g(7);
    std::vector<int32_t> ids((size_t) NT, -1);
    std::vector<bool> is_skip((size_t) NT, true);
    size_t pos = 0;
    for (int64_t e = 0; e < E && pos < (size_t) NT; ++e) {
        const size_t live = hot && e == 77 ? 1500 : e % 5 == 0 ? 0 : 1 + g() % 13;   // some empty experts, some with fewer than 8 rows, some with more than 8
        const size_t blk  = (live + 7) / 8 * 8;
        for (size_t i = 0; i < blk && pos < (size_t) NT; ++i, ++pos) { ids[pos] = (int32_t) e; is_skip[pos] = false; }
    }
    printf("  %s: %zu of %lld rows in blocks, %lld tail rows skipped\n", name, pos, (long long) NT, (long long) NT - (long long) pos);
    check_layout(wtype, name, ids, is_skip, g);
}


// ---- TEST_SKIP_BENCH=1: padded (legacy) vs compact layout on the device, Qwen4 shape (256 experts, D 2048, FF 512) -------------------------------------------------------
// real = R live rows (hot expert 50 %, the rest uniform), sorted by expert. legacy: buffer of N*R rows, the tail routed to expert 0 (zero rows, computed). compact8: the live rows
// padded to 8-row blocks per expert, the same N*R-row buffer, the tail -1. tight: the compact blocks in a buffer of exactly their size (what a static graph cannot do; the floor).
struct timed { double fwd_ms, fwdbwd_ms; };

static timed time_layout(ggml_type wtype, int64_t k, int64_t m, int64_t rows, const std::vector<int32_t> & ids, int iters) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_t gpu = g_gpu ? ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr) : nullptr;
    if (g_gpu && !gpu) { fprintf(stderr, "no GPU device\n"); exit(2); }
    ggml_backend_t be = gpu ? gpu : cpu;
    ggml_backend_t bes[2] = { be, cpu };
    ggml_context * cs = ggml_init({ ggml_tensor_overhead() * 8, nullptr, true });
    ggml_tensor * W = ggml_new_tensor_3d(cs, wtype, k, m, E);
    ggml_tensor * X = ggml_new_tensor_3d(cs, GGML_TYPE_F32, k, 1, rows);
    ggml_tensor * R = ggml_new_tensor_3d(cs, GGML_TYPE_F32, m, 1, rows);
    if (wtype == GGML_TYPE_F32) { ggml_set_param(W); }
    ggml_set_param(X);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(cs, be);
    {   // weights in chunks of one expert so the host copy stays small
        std::mt19937 g(1);
        const size_t per = (size_t) (k * m);
        const size_t nb  = ggml_nbytes(W) / (size_t) E;
        for (int64_t e = 0; e < E; ++e) {
            const auto row = rnd(per, g);
            if (wtype == GGML_TYPE_F32) { ggml_backend_tensor_set(W, row.data(), (size_t) e * nb, nb); }
            else { std::vector<char> q(nb); ggml_get_type_traits(wtype)->from_float_ref(row.data(), q.data(), (int64_t) per); ggml_backend_tensor_set(W, q.data(), (size_t) e * nb, nb); }
        }
        std::mt19937 g2(2);
        auto x = rnd((size_t) (k * rows), g2), r = rnd((size_t) (m * rows), g2);
        ggml_backend_tensor_set(X, x.data(), 0, ggml_nbytes(X)); ggml_backend_tensor_set(R, r.data(), 0, ggml_nbytes(R));
    }
    timed t{};
    for (int pass = 0; pass < 2; ++pass) {   // a fresh graph context per pass: the scheduler owns the input's buffer and frees it
        ggml_context * c = ggml_init({ ggml_tensor_overhead() * 256 + ggml_graph_overhead_custom(256, true), nullptr, true });
        ggml_tensor * I = ggml_new_tensor_2d(c, GGML_TYPE_I32, 1, rows);
        ggml_set_input(I);
        ggml_tensor * y = ggml_mul_mat_id(c, W, X, I);
        ggml_tensor * loss = ggml_sum(c, ggml_mul(c, y, R));
        ggml_set_loss(loss);
        ggml_cgraph * gf = ggml_new_graph_custom(c, 256, true);
        ggml_build_forward_expand(gf, loss);
        if (pass == 1) { ggml_build_backward_expand(c, gf, nullptr, GGML_TYPE_F32, nullptr); }
        ggml_backend_sched_t sched = ggml_backend_sched_new(bes, nullptr, gpu ? 2 : 1, 256, false, true);
        ggml_backend_sched_alloc_graph(sched, gf);
        ggml_graph_reset(gf);
        ggml_backend_tensor_set(I, ids.data(), 0, ids.size() * 4);
        for (int i = 0; i < 3; ++i) { ggml_backend_sched_graph_compute(sched, gf); }
        std::vector<double> ts;
        for (int i = 0; i < iters; ++i) {
            ggml_backend_sched_synchronize(sched);
            const auto t0 = std::chrono::steady_clock::now();
            ggml_backend_sched_graph_compute(sched, gf);
            ggml_backend_sched_synchronize(sched);
            ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(ts.begin(), ts.end());
        (pass == 0 ? t.fwd_ms : t.fwdbwd_ms) = ts[ts.size() / 2];
        ggml_backend_sched_free(sched);
        ggml_free(c);
    }
    ggml_backend_buffer_free(buf); ggml_free(cs); if (gpu) { ggml_backend_free(gpu); } ggml_backend_free(cpu);
    return t;
}

static int bench() {
    E = 256;
    const int64_t R = getenv("TEST_SKIP_BENCH_ROWS") ? atoll(getenv("TEST_SKIP_BENCH_ROWS")) : 32768;   // live rows on the rank (4 k tokens x top 8)
    const struct { ggml_type t; const char * n; } types[] = { { GGML_TYPE_Q4_K, "Q4_K" }, { GGML_TYPE_BF16, "BF16" }, { GGML_TYPE_F32, "F32" } };
    const struct { const char * n; int64_t k, m; } shapes[] = { { "gate/up D2048->FF512", 2048, 512 }, { "down FF512->D2048", 512, 2048 } };
    std::mt19937 g(11);
    std::vector<int64_t> cnt((size_t) E, 0);
    for (int64_t i = 0; i < R; ++i) { cnt[g() % 2 ? 77 : (size_t) (g() % E)]++; }
    int64_t live_blk = 0;
    for (auto c : cnt) { live_blk += (c + 7) / 8 * 8; }
    printf("live rows R=%lld, 8-row blocks cover %lld rows (%.2f %% padding)\n", (long long) R, (long long) live_blk, 100.0 * (live_blk - R) / live_blk);
    for (const auto & ty : types) {
        for (const auto & sh : shapes) {
            for (int N = 2; N <= 4; ++N) {
                const int64_t cap = N * R;
                std::vector<int32_t> legacy((size_t) cap, 0), compact((size_t) cap, -1), tight((size_t) live_blk);
                size_t pl = 0, pc = 0;
                for (int64_t e = 0; e < E; ++e) {
                    for (int64_t i = 0; i < cnt[(size_t) e]; ++i) { legacy[pl++] = (int32_t) e; }
                    for (int64_t i = 0; i < (cnt[(size_t) e] + 7) / 8 * 8; ++i) { compact[pc] = (int32_t) e; tight[pc] = (int32_t) e; ++pc; }
                }
                E = 256;
                const timed a = time_layout(ty.t, sh.k, sh.m, cap, legacy, 15);
                const timed b = time_layout(ty.t, sh.k, sh.m, cap, compact, 15);
                const timed c = time_layout(ty.t, sh.k, sh.m, live_blk, tight, 15);
                printf("%-5s %-22s N=%d (real %2.0f %% of %lld rows): fwd ms legacy %7.3f compact8 %7.3f tight %7.3f (x%.2f) | fwd+bwd ms legacy %7.3f compact8 %7.3f tight %7.3f (x%.2f)\n", ty.n, sh.n, N, 100.0 / N, (long long) cap,
                       a.fwd_ms, b.fwd_ms, c.fwd_ms, a.fwd_ms / b.fwd_ms, a.fwdbwd_ms, b.fwdbwd_ms, c.fwdbwd_ms, a.fwdbwd_ms / b.fwdbwd_ms);
                fflush(stdout);
            }
        }
    }
    return 0;
}

int main() {
    const char * be = getenv("TEST_SKIP_BACKEND");
    g_gpu = be && !strcmp(be, "gpu");
    printf("mul_mat_id with negative (skipped) expert ids, backend %s\n", g_gpu ? "gpu" : "cpu");
    if (getenv("TEST_SKIP_BENCH")) { return bench(); }
    if (!g_gpu) {
        check_type(GGML_TYPE_F32, "F32 experts (trainable: back_w + transposed mul_mat_id back-x)");
        check_type(GGML_TYPE_Q8_0, "Q8_0 experts (frozen: MUL_MAT_ID_BACK_X)");
    } else {
        // TEST_SKIP_ONLY=<type>[:<case>] runs one type (and one case: small, top8, compact8); a CUDA abort inside a case kills the process, so a driver loops over them
        const char * only = getenv("TEST_SKIP_ONLY");
        const std::string only_s = only ? only : "";
        const std::pair<ggml_type, const char *> types[] = { { GGML_TYPE_F32, "F32" }, { GGML_TYPE_F16, "F16" }, { GGML_TYPE_BF16, "BF16" }, { GGML_TYPE_Q8_0, "Q8_0" }, { GGML_TYPE_Q4_K, "Q4_K" } };
        for (const auto & t : types) {
            const std::string tn = t.second;
            if (!only_s.empty() && only_s.compare(0, tn.size(), tn) != 0) { continue; }
            const auto want = [&](const char * c) { return only_s.size() <= tn.size() + 1 || only_s.substr(tn.size() + 1) == c; };
            if (want("small") && t.first != GGML_TYPE_Q4_K) {   // Q4_K needs k % 256 == 0
                check_type(t.first, (std::string("small ") + tn).c_str()); }
            if (want("top8"))     { check_qwen4_topk(t.first, (std::string("qwen4 top8 ") + tn).c_str()); }
            if (want("single"))   { check_single(t.first, (std::string("qwen4 single token ") + tn).c_str()); }
            if (want("hot"))      { check_compact8(t.first, (std::string("qwen4 compact 8-row, hot expert ") + tn).c_str(), true); }
            if (want("compact8")) { check_compact8(t.first, (std::string("qwen4 compact 8-row ") + tn).c_str()); }
        }
    }
    printf(g_fail ? "FAILED\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
