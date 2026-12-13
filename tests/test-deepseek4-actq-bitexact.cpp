// DSV4_ACTQ on a device backend (Task 15 item 1; DSV4_ACTQ_BACKEND=CUDA0 for the CUDA kernel): the device kernel must be BIT-identical to the CPU kernel (the test-backend-ops nmse bound cannot see
// subnormals, NaN passthrough or a flipped rounding tie). Edge inputs: zeros, negative zero, subnormals, huge values (saturation), NaN / Inf passthrough,
// exact rounding ties, strided views (448 nope dims of a 512 row), the 128-dim indexer rows, the tiny model's block 4. Env DSV4_ACTQ_BACKEND (default Vulkan0):
// prints SKIP and exits 0 without a device backend.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static ggml_backend_t g_cpu, g_dev;

static std::vector<float> run(ggml_backend_t be, const std::vector<float> & in, int64_t ne0, int64_t rows, int64_t T, int64_t pad, int mode, int block, bool round, bool & unsupported) {
    ggml_init_params ip = { 16u * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0 + pad, rows, T);
    ggml_set_input(a);
    ggml_tensor * x = pad ? ggml_view_3d(ctx, a, ne0, rows, T, a->nb[1], a->nb[2], 0) : a;
    ggml_tensor * out = ggml_dsv4_actq(ctx, x, mode, block, round);
    ggml_set_output(out);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    unsupported = !ggml_backend_supports_op(be, out);
    std::vector<float> res;
    if (!unsupported) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        ggml_backend_tensor_set(a, in.data(), 0, in.size() * sizeof(float));
        ggml_backend_graph_compute(be, gf);
        res.resize(ggml_nelements(out));
        ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
    }
    ggml_free(ctx);
    return res;
}

static int g_fail = 0;

static void check(const char * name, int mode, int block, bool round, int64_t ne0, int64_t rows, int64_t T, int64_t pad, int flavor, uint32_t seed) {
    const int64_t n = (ne0 + pad) * rows * T;
    std::vector<float> in(n);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-20.0f, 20.0f);
    for (auto & v : in) { v = u(rng); }
    auto put = [&](int64_t i, float v) { in[(size_t) (i % n)] = v; };
    if (flavor == 1) {   // edge values scattered over the blocks
        const float edge[] = { 0.0f, -0.0f, 1e-30f, -1e-30f, 1e-42f, -1e-42f, 1e-38f, 3e38f, -3e38f, 448.0f, -449.0f, 1e-4f, 6.0f, 0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f,
                               std::nanf(""), INFINITY, -INFINITY, 1.0f, 2.0f, 4.0f, 8.0f, 16.0f, 464.0f, 0.1171875f };
        for (int64_t i = 0; i < n; ++i) {
            if (rng() % 3 == 0) { put(i, edge[rng() % (sizeof edge / sizeof edge[0])]); }
        }
        // whole blocks of one special kind
        for (int64_t i = 0; i < 4 * block && i < n; ++i) { put(i, 0.0f); }
        for (int64_t i = 4 * block; i < 8 * block && i < n; ++i) { put(i, 1e-42f * (float) (i % 7)); }
        for (int64_t i = 8 * block; i < 12 * block && i < n; ++i) { put(i, (i & 1 ? -1.0f : 1.0f) * 3e38f); }
    } else if (flavor == 2) {   // exact rounding ties of both formats: scale 1 via a block max of 448 / 6, values at the midpoints
        for (int64_t i = 0; i < n; ++i) {
            const int64_t j = i % block;
            if (j == 0)      { put(i, mode == GGML_DSV4_ACTQ_FP8_E4M3 ? 448.0f : 6.0f); }
            else             { put(i, ((rng() & 1) ? -1.0f : 1.0f) * (0.015625f * (float) (rng() % 8000))); }   // multiples of 2^-6
        }
    } else if (flavor == 3) {   // many scales: log-uniform magnitudes
        std::uniform_real_distribution<float> e(-30.0f, 30.0f);
        for (auto & v : in) { v = std::exp2(e(rng)) * ((rng() & 1) ? -1.0f : 1.0f); }
    }
    bool u1, u2;
    std::vector<float> ref = run(g_cpu, in, ne0, rows, T, pad, mode, block, round, u1);
    std::vector<float> dev = run(g_dev, in, ne0, rows, T, pad, mode, block, round, u2);
    if (u2) {
        printf("FAIL  %-44s device reports the op unsupported\n", name);
        g_fail++;
        return;
    }
    size_t bad = 0, first = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (memcmp(&ref[i], &dev[i], sizeof(float)) != 0) {
            if (!bad) { first = i; }
            bad++;
        }
    }
    if (bad) {
        printf("FAIL  %-44s %zu of %zu elements differ, first at %zu: cpu %.9g (%08x) dev %.9g (%08x), input %.9g\n", name, bad, ref.size(), first,
               ref[first], *(uint32_t *) &ref[first], dev[first], *(uint32_t *) &dev[first], in[first]);
        g_fail++;
    } else {
        printf("ok    %-44s %zu elements bit-identical\n", name, ref.size());
    }
}

int main() {
    const char * bn = getenv("DSV4_ACTQ_BACKEND");
    g_dev = ggml_backend_init_by_name(bn ? bn : "Vulkan0", nullptr);
    if (!g_dev) {
        printf("SKIP (no device backend %s)\n", bn ? bn : "Vulkan0");
        return 0;
    }
    g_cpu = ggml_backend_cpu_init();
    char name[128];
    const int F8 = GGML_DSV4_ACTQ_FP8_E4M3, F4 = GGML_DSV4_ACTQ_FP4_E2M1;
    int seed = 1;
    for (int flavor = 0; flavor <= 3; ++flavor) {
        for (int pad : {0, 64}) {
            snprintf(name, sizeof name, "fp8 b64 448 x3 x5 pad%d flavor%d", pad, flavor);
            check(name, F8, 64, true, 448, 3, 5, pad, flavor, seed++);
            snprintf(name, sizeof name, "fp4 b32 128 x8 x5 pad%d flavor%d", pad, flavor);
            check(name, F4, 32, true, 128, 8, 5, pad, flavor, seed++);
        }
        snprintf(name, sizeof name, "fp8 b64 512 x64 x1 flavor%d (kv)", flavor);
        check(name, F8, 64, true, 512, 64, 1, 0, flavor, seed++);
        snprintf(name, sizeof name, "fp8 b4 36 x1 x7 flavor%d (tiny)", flavor);
        check(name, F8, 4, true, 36, 1, 7, 0, flavor, seed++);
        snprintf(name, sizeof name, "fp8 b64 no round_scale flavor%d", flavor);
        check(name, F8, 64, false, 448, 3, 5, 0, flavor, seed++);
        snprintf(name, sizeof name, "fp8 b64 448 x1 x128 flavor%d", flavor);
        check(name, F8, 64, true, 448, 1, 128, 64, flavor, seed++);
        snprintf(name, sizeof name, "fp4 b32 128 x64 x128 flavor%d", flavor);
        check(name, F4, 32, true, 128, 64, 128, 0, flavor, seed++);
    }
    printf("%s (%d failing cases)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
