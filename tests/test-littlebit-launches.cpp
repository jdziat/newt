// R2b: kernel launches per LittleBit decode op, and bit-identity of the fused mat-vec path against the three-kernel path.
//
// CUDA only (skips with code 77 elsewhere). The CUDA backend exposes a host-side launch counter for the mat-vec kernels
// ("ggml_backend_cuda_littlebit_launch_count"). One decode op (plain op at n <= 16, or an expert stack at fewer than 256 pairs) must
// cost at most 2 launches: phase 1 partials, then phase 2 with the slice sum folded in. GGML_CUDA_LITTLEBIT_FUSE=0 selects the old
// three-kernel path; the test run with that variable set is the RED half (it must FAIL the launch assertion), and in the default run the
// output of every shape must equal the FUSE=0 output bit for bit.
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

typedef int64_t (*count_fn)();

static int failures = 0;
static void check(bool ok, const char * what) {
    if (!ok) { printf("FAIL: %s\n", what); failures++; }
}

struct shape { int64_t d_out, d_in, r, n_exp, n_used, n_tok; };   // n_exp == 0: the plain op with n_tok columns

static std::vector<uint8_t> random_bytes(std::mt19937 & rng, size_t n, bool f16) {
    std::vector<uint8_t> b(n);
    for (size_t i = 0; i + 4 <= n; i += 4) { const uint32_t w = rng(); memcpy(&b[i], &w, 4); }
    if (f16) {   // finite, small F16: random mantissa, exponent in [-2, 2]
        uint16_t * p = (uint16_t *) b.data();
        for (size_t i = 0; i < n / 2; ++i) p[i] = (uint16_t) ((p[i] & 0x83FFu) | (uint16_t) ((13 + (p[i] >> 10) % 5) << 10));
    }
    return b;
}

// Runs the op once (after a warm-up), returns the output bytes; `launches` receives the launches of the second run.
static std::vector<uint8_t> run(ggml_backend_t be, count_fn count, const shape & s, int seed, int64_t * launches, bool with_res = false, bool fuse_res = true) {
    std::mt19937 rng(seed);
    const int64_t rb = (s.r + 7) / 8;
    const bool id = s.n_exp > 0;
    const int64_t E = id ? s.n_exp : 1;
    ggml_init_params ip = { 2 << 20, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    auto t3 = [&](ggml_type t, int64_t a, int64_t b) { return id ? ggml_new_tensor_3d(ctx, t, a, b, E) : ggml_new_tensor_2d(ctx, t, a, b); };
    auto t2 = [&](ggml_type t, int64_t a) { return id ? ggml_new_tensor_2d(ctx, t, a, E) : ggml_new_tensor_1d(ctx, t, a); };
    ggml_tensor * u = t3(GGML_TYPE_I8, rb, s.d_out), * v = t3(GGML_TYPE_I8, rb, s.d_in);
    ggml_tensor * h = t2(GGML_TYPE_F16, s.d_out), * g = t2(GGML_TYPE_F16, s.d_in), * l = t2(GGML_TYPE_F16, s.r);
    ggml_tensor * ur = with_res ? t3(GGML_TYPE_I8, rb, s.d_out) : nullptr;
    ggml_tensor * vr = with_res ? t3(GGML_TYPE_I8, rb, s.d_in)  : nullptr;
    ggml_tensor * hr = with_res ? t2(GGML_TYPE_F16, s.d_out)    : nullptr;
    ggml_tensor * gr = with_res ? t2(GGML_TYPE_F16, s.d_in)     : nullptr;
    ggml_tensor * lr = with_res ? t2(GGML_TYPE_F16, s.r)        : nullptr;
    ggml_tensor * x = id ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.d_in, 1, s.n_tok) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.d_in, s.n_tok);
    ggml_tensor * ids = id ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.n_used, s.n_tok) : nullptr;
    ggml_tensor * y = nullptr;
    if (with_res && fuse_res) {
        y = id ? ggml_littlebit_mul_mat_id_res(ctx, u, x, v, h, g, l, ids, ur, vr, hr, gr, lr)
               : ggml_littlebit_mul_mat_res(ctx, u, x, v, h, g, l, ur, vr, hr, gr, lr);
    } else if (with_res) {
        ggml_tensor * y0 = id ? ggml_littlebit_mul_mat_id(ctx, u, x, v, h, g, l, ids) : ggml_littlebit_mul_mat(ctx, u, x, v, h, g, l);
        ggml_tensor * y1 = id ? ggml_littlebit_mul_mat_id(ctx, ur, x, vr, hr, gr, lr, ids) : ggml_littlebit_mul_mat(ctx, ur, x, vr, hr, gr, lr);
        y = ggml_add(ctx, y0, y1);
    } else {
        y = id ? ggml_littlebit_mul_mat_id(ctx, u, x, v, h, g, l, ids) : ggml_littlebit_mul_mat(ctx, u, x, v, h, g, l);
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    for (ggml_tensor * t : {u, v, h, g, l, ur, vr, hr, gr, lr}) {
        if (!t) continue;
        auto b = random_bytes(rng, ggml_nbytes(t), t->type == GGML_TYPE_F16);
        ggml_backend_tensor_set(t, b.data(), 0, b.size());
    }
    std::vector<float> xv((size_t) ggml_nelements(x));
    for (auto & f : xv) f = (float) ((int) (rng() % 2001) - 1000) / 1000.0f;
    ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));
    if (id) {
        std::vector<int32_t> iv((size_t) (s.n_used * s.n_tok));
        for (auto & i : iv) i = (int32_t) (rng() % (uint32_t) s.n_exp);
        ggml_backend_tensor_set(ids, iv.data(), 0, iv.size() * sizeof(int32_t));
    }
    ggml_backend_graph_compute(be, gf);
    ggml_backend_synchronize(be);
    const int64_t c0 = count();
    ggml_backend_graph_compute(be, gf);
    ggml_backend_synchronize(be);
    *launches = count() - c0;
    std::vector<uint8_t> out(ggml_nbytes(y));
    ggml_backend_tensor_get(y, out.data(), 0, out.size());
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("CUDA0");
    if (!dev) { printf("SKIP: no CUDA0\n"); return 77; }
    printf("backend: %s\n", ggml_backend_dev_name(dev));   // the nightly runner proves the requested backend from this line
    count_fn count = (count_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_littlebit_launch_count");
    const char * dump = getenv("LB_TEST_DUMP");   // print an FNV hash of every output: compares two builds (no counter needed)
    if (!count && !dump) { printf("FAIL: the CUDA backend has no launch counter\n"); return 1; }
    if (!count) count = []() -> int64_t { return 0; };
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    const bool reference_run = getenv("GGML_CUDA_LITTLEBIT_FUSE") && strcmp(getenv("GGML_CUDA_LITTLEBIT_FUSE"), "0") == 0;

    // (1) launches per decode op: Granite attention linear, Granite expert stacks (top-8, one token), and a Qwen3-0.6B shape
    const shape decode[] = {
        {1024, 1024, 238, 0, 0, 1},   // granitemoe q / o at decode
        { 512, 1024, 153, 0, 0, 1},   // k / v
        {3072, 1024, 420, 0, 0, 1},   // Qwen3-0.6B ffn_up
        { 512, 1024, 153, 32, 8, 1},  // expert gate / up
        {1024,  512, 153, 32, 8, 1},  // expert down
        { 512, 2048, 391, 256, 8, 1}, // Qwen4-35B-A3B expert gate / up
    };
    for (const shape & s : decode) {
        int64_t n = 0, nr = 0;
        run(be, count, s, 1, &n);
        if (dump) continue;
        char msg[160];
        snprintf(msg, sizeof msg, "decode op d_out %lld d_in %lld r %lld experts %lld: %lld launches, at most 2 allowed",
                 (long long) s.d_out, (long long) s.d_in, (long long) s.r, (long long) s.n_exp, (long long) n);
        check(n <= 2, msg);
        // Track 1: fused primary + residual decode op must ALSO cost at most 2 launches and be bit-identical to unfused pri + res + add
        auto ref_res = run(be, count, s, 77, &n, true, false);
        auto got_res = run(be, count, s, 77, &nr, true, true);
        snprintf(msg, sizeof msg, "fused pri+res decode d_out %lld d_in %lld r %lld experts %lld: %lld launches (unfused %lld), at most 2 allowed",
                 (long long) s.d_out, (long long) s.d_in, (long long) s.r, (long long) s.n_exp, (long long) nr, (long long) n);
        check(nr <= 2, msg);
        snprintf(msg, sizeof msg, "fused pri+res decode bit-identical to pri + res + add: d_out %lld d_in %lld r %lld experts %lld",
                 (long long) s.d_out, (long long) s.d_in, (long long) s.r, (long long) s.n_exp);
        check(ref_res.size() == got_res.size() && memcmp(ref_res.data(), got_res.data(), ref_res.size()) == 0, msg);
    }

    // (2) bit-identity against the three-kernel path (skipped in the reference run, which would compare the path with itself)
    if (!reference_run || dump) {
        std::vector<shape> shapes;
        for (int64_t n : {1, 2, 3, 4, 7, 8, 9, 16}) {
            shapes.push_back({1024, 1024, 238, 0, 0, n});
            shapes.push_back({512, 1024, 153, 0, 0, n});
            shapes.push_back({257, 333, 77, 0, 0, n});    // odd sizes, rank not a multiple of 8
            shapes.push_back({4096, 4096, 819, 0, 0, n}); // many slices: the unfused fallback is in play
        }
        for (int64_t t : {1, 2, 5, 31}) {                  // up to 248 pairs, still below the tile threshold
            shapes.push_back({512, 1024, 153, 32, 8, t});
            shapes.push_back({1024, 512, 153, 32, 8, t});
            shapes.push_back({96, 200, 41, 6, 2, t});
        }
        // tile path (>= 256 pairs): the block-per-expert pair sort against the shared mm_ids_helper, and the padded-rank fragment skip
        for (int64_t t : {32, 33, 128, 512}) {
            shapes.push_back({512, 1024, 153, 32, 8, t});
            shapes.push_back({1024, 512, 153, 32, 8, t});
            shapes.push_back({96, 200, 41, 6, 2, t});     // few experts, many pairs per expert (> 256, several scan steps)
            shapes.push_back({128, 256, 64, 3, 3, t});    // every expert in every token, duplicates impossible; rank a multiple of 64
            shapes.push_back({128, 256, 1, 2, 8, t});     // rank 1, repeated experts within a token
        }
        // Track 1: Qwen4-35B-A3B E=256 small-m prefill (compact device-side tile schedule + multi-warp TM=16/32)
        shapes.push_back({512, 2048, 391, 256, 8, 64});
        shapes.push_back({512, 2048, 391, 256, 8, 512});
        int idx = 0;
        if (dump) {
            for (const shape & s : shapes) {
                int64_t l = 0;
                auto o = run(be, count, s, 100 + idx, &l);
                uint64_t hsh = 1469598103934665603ull;
                for (uint8_t b : o) { hsh = (hsh ^ b) * 1099511628211ull; }
                printf("%lld %lld %lld %lld %lld %016llx\n", (long long) s.d_out, (long long) s.d_in, (long long) s.r, (long long) s.n_exp, (long long) s.n_tok, (unsigned long long) hsh);
                ++idx;
            }
            return 0;
        }
        for (const shape & s : shapes) {
            int64_t la = 0, lb = 0;
            setenv("GGML_CUDA_LITTLEBIT_FUSE", "0", 1);
            setenv("GGML_CUDA_LITTLEBIT_SORT", "ref", 1);
            auto ref = run(be, count, s, 100 + idx, &la);
            unsetenv("GGML_CUDA_LITTLEBIT_FUSE");
            unsetenv("GGML_CUDA_LITTLEBIT_SORT");
            auto got = run(be, count, s, 100 + idx, &lb);
            char msg[160];
            snprintf(msg, sizeof msg, "bit-identical to the three-kernel path: d_out %lld d_in %lld r %lld experts %lld tokens %lld (launches %lld vs %lld)",
                     (long long) s.d_out, (long long) s.d_in, (long long) s.r, (long long) s.n_exp, (long long) s.n_tok, (long long) lb, (long long) la);
            check(ref.size() == got.size() && memcmp(ref.data(), got.data(), ref.size()) == 0, msg);
            ++idx;
        }
        // Track 1: fused pri+res prefill bit-identical to unfused pri + res + add (plain cuBLAS + MoE compact tile path)
        const shape prefill_res[] = {
            {1024, 1024, 238, 0, 0, 128},
            { 512, 1024, 153, 32, 8, 128},
            { 512, 2048, 391, 256, 8, 512},
        };
        for (const shape & s : prefill_res) {
            int64_t la = 0, lb = 0;
            auto ref = run(be, count, s, 900 + idx, &la, true, false);
            auto got = run(be, count, s, 900 + idx, &lb, true, true);
            char msg[160];
            snprintf(msg, sizeof msg, "fused pri+res prefill bit-identical to unfused: d_out %lld d_in %lld r %lld experts %lld tokens %lld",
                     (long long) s.d_out, (long long) s.d_in, (long long) s.r, (long long) s.n_exp, (long long) s.n_tok);
            check(ref.size() == got.size() && memcmp(ref.data(), got.data(), ref.size()) == 0, msg);
            ++idx;
        }
    }
    ggml_backend_free(be);
    printf(failures ? "test-littlebit-launches: %d FAILED\n" : "test-littlebit-launches: ok\n", failures);
    return failures ? 1 : 0;
}
