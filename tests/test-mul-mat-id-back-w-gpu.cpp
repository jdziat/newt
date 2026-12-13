// GGML_OP_MUL_MAT_ID_BACK_W on every GPU backend that advertises it, against the CPU backend:
//   * result matches the CPU op (NMSE) for F32/F16/BF16 b and F32/BF16 grad, broadcast and not, uneven routing
//     (one expert takes most tokens, one expert takes none, an expert repeats inside one token),
//   * unrouted experts are exactly zero,
//   * repeated runs on the GPU are bit-identical (no float atomics),
//   * MIDBW_BENCH=1 prints GPU vs CPU times at MoE training shapes.
// Prints SKIP and exits 0 when no GPU backend supports the op.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <random>
#include <vector>

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); g_fail++; } } while (0)

struct problem {
    ggml_type tb, tg;
    int64_t k, m, n_exp, n_used, n_tok;
    bool bcast;
    int skew; // 0 uniform, 1: expert 0 takes ~half of all slots, 2: every slot goes to expert 1, 3: only experts 0 and n_exp - 2 (all others empty)
};

struct inputs {
    std::vector<char>    b, g;
    std::vector<int32_t> ids;
};

static void fill_typed(std::vector<char> & out, ggml_type t, int64_t n, std::mt19937 & rng) {
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (auto & x : v) { x = d(rng); }
    out.resize(ggml_row_size(t, n));
    if (t == GGML_TYPE_F32) {
        memcpy(out.data(), v.data(), out.size());
    } else {
        ggml_get_type_traits(t)->from_float_ref(v.data(), out.data(), n);
    }
}

static inputs make_inputs(const problem & p, std::mt19937 & rng) {
    inputs in;
    fill_typed(in.b, p.tb, p.k*(p.bcast ? 1 : p.n_used)*p.n_tok, rng);
    fill_typed(in.g, p.tg, p.m*p.n_used*p.n_tok, rng);
    in.ids.resize(p.n_used*p.n_tok);
    std::uniform_int_distribution<int> pick(0, (int) p.n_exp - 2); // last expert never routed
    std::uniform_int_distribution<int> coin(0, 1);
    for (int64_t t = 0; t < p.n_tok; ++t) {
        for (int64_t s = 0; s < p.n_used; ++s) {
            int id = (p.skew == 1 && coin(rng)) ? 0 : pick(rng);
            if (p.skew == 2) { id = 1; }
            if (p.skew == 3) { id = coin(rng) ? 0 : (int) p.n_exp - 2; }
            in.ids[t*p.n_used + s] = id;
        }
    }
    if (p.n_tok > 1 && p.skew < 2) { // token 1 repeats one expert in every slot
        for (int64_t s = 0; s < p.n_used; ++s) { in.ids[p.n_used + s] = 1; }
    }
    return in;
}

// runs the op `reps` times on `backend`; returns the last result, `ms` = mean time per run (graph compute only)
static std::vector<float> run(ggml_backend_t backend, const problem & p, const inputs & in, int reps, double * ms) {
    ggml_init_params ip = { ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * b  = ggml_new_tensor_3d(ctx, p.tb, p.k, p.bcast ? 1 : p.n_used, p.n_tok);
    ggml_tensor * g  = ggml_new_tensor_3d(ctx, p.tg, p.m, p.n_used, p.n_tok);
    ggml_tensor * id = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, p.n_used, p.n_tok);
    ggml_tensor * o  = ggml_mul_mat_id_back_w(ctx, b, g, id, p.n_exp);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, o);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(b, in.b.data(), 0, in.b.size());
    ggml_backend_tensor_set(g, in.g.data(), 0, in.g.size());
    ggml_backend_tensor_set(id, in.ids.data(), 0, in.ids.size()*sizeof(int32_t));

    ggml_backend_graph_compute(backend, gf); // warm-up
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) { ggml_backend_graph_compute(backend, gf); }
    ggml_backend_synchronize(backend);
    const auto t1 = std::chrono::steady_clock::now();
    if (ms) { *ms = std::chrono::duration<double, std::milli>(t1 - t0).count()/reps; }

    std::vector<float> out(ggml_nelements(o));
    ggml_backend_tensor_get(o, out.data(), 0, ggml_nbytes(o));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

static bool supports(ggml_backend_t backend, const problem & p) {
    ggml_init_params ip = { ggml_tensor_overhead()*16, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * b  = ggml_new_tensor_3d(ctx, p.tb, p.k, p.bcast ? 1 : p.n_used, p.n_tok);
    ggml_tensor * g  = ggml_new_tensor_3d(ctx, p.tg, p.m, p.n_used, p.n_tok);
    ggml_tensor * id = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, p.n_used, p.n_tok);
    ggml_tensor * o  = ggml_mul_mat_id_back_w(ctx, b, g, id, p.n_exp);
    const bool ok = ggml_backend_supports_op(backend, o);
    ggml_free(ctx);
    return ok;
}

static void check(ggml_backend_t gpu, ggml_backend_t cpu, const problem & p, std::mt19937 & rng) {
    char desc[160];
    snprintf(desc, sizeof(desc), "b=%s g=%s k=%lld m=%lld E=%lld used=%lld tok=%lld bcast=%d skew=%d", ggml_type_name(p.tb), ggml_type_name(p.tg),
        (long long) p.k, (long long) p.m, (long long) p.n_exp, (long long) p.n_used, (long long) p.n_tok, (int) p.bcast, p.skew);
    if (!supports(gpu, p)) {
        printf("  not advertised: %s\n", desc);
        CHECK(false, "GPU backend does not advertise a tested combination: %s", desc);
        return;
    }
    const inputs in = make_inputs(p, rng);
    const std::vector<float> ref = run(cpu, p, in, 1, nullptr);
    const std::vector<float> a   = run(gpu, p, in, 1, nullptr);
    const std::vector<float> b2  = run(gpu, p, in, 3, nullptr);

    double num = 0, den = 0;
    for (size_t i = 0; i < ref.size(); ++i) { const double d = (double) a[i] - ref[i]; num += d*d; den += (double) ref[i]*ref[i]; }
    const double nmse = den > 0 ? num/den : num;
    CHECK(nmse < 1e-9, "%s: nmse %.3e vs CPU", desc, nmse);
    CHECK(memcmp(a.data(), b2.data(), a.size()*sizeof(float)) == 0, "%s: repeated GPU runs differ", desc);

    // the last expert is never routed: exactly zero
    const size_t per = (size_t) (p.k*p.m);
    for (size_t i = 0; i < per; ++i) {
        if (a[(size_t) (p.n_exp - 1)*per + i] != 0.0f) { CHECK(false, "%s: unrouted expert not exactly zero at %zu", desc, i); break; }
    }
    printf("  %-90s nmse %.2e\n", desc, nmse);
}

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_t gpu = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU) {   // IGPU: Vulkan on a unified-memory APU (Strix Halo)
            gpu = ggml_backend_dev_init(dev, nullptr);
            break;
        }
    }
    if (!gpu) {
        printf("SKIP (no GPU backend)\n");
        return 0;
    }
    printf("GPU backend: %s\n", ggml_backend_name(gpu));

    std::mt19937 rng(1234);
    const ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 };
    const ggml_type gtypes[] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 };
    for (ggml_type tb : types) {
        for (ggml_type tg : gtypes) {
            for (bool bc : { false, true }) {
                // odd sizes (not tile multiples) and a skewed routing, then a tile-aligned bigger one
                check(gpu, cpu, { tb, tg, 70, 37, 9, 4, 50, bc, 1 }, rng);
                check(gpu, cpu, { tb, tg, 128, 64, 16, 2, 40, bc, 0 }, rng);
            }
        }
    }
    check(gpu, cpu, { GGML_TYPE_F32, GGML_TYPE_F32, 7, 5, 4, 4, 3, true, 0 }, rng);
    check(gpu, cpu, { GGML_TYPE_F32, GGML_TYPE_F32, 33, 65, 3, 1, 1, false, 0 }, rng); // single token, single slot
    check(gpu, cpu, { GGML_TYPE_F32, GGML_TYPE_F32, 96, 80, 3, 8, 700, false, 1 }, rng); // many pairs per expert (> one scan chunk)
    check(gpu, cpu, { GGML_TYPE_F32, GGML_TYPE_F32, 70, 37, 9, 4, 50, false, 2 }, rng);  // every pair on one expert, the others empty
    check(gpu, cpu, { GGML_TYPE_F16, GGML_TYPE_F16, 70, 37, 40, 4, 50, false, 3 }, rng); // two experts used, 38 empty ones in between
    check(gpu, cpu, { GGML_TYPE_F32, GGML_TYPE_F32, 1, 1, 2, 1, 1, false, 0 }, rng);     // 1 x 1 output, one pair
    check(gpu, cpu, { GGML_TYPE_F32, GGML_TYPE_F32, 64, 64, 300, 2, 40, false, 0 }, rng); // more experts than one 256-thread scan
    // dst of 168 MB and 146 MB: above maxStorageBufferRange on devices with a 128 MB limit (llvmpipe), so the experts are bound chunk by chunk;
    // the second has a slab that is not a multiple of the 16 byte offset alignment (the chunk is rounded to whole aligned slabs)
    check(gpu, cpu, { GGML_TYPE_F32, GGML_TYPE_F32, 1024, 512, 80, 2, 12, false, 0 }, rng);
    check(gpu, cpu, { GGML_TYPE_BF16, GGML_TYPE_F16, 1023, 511, 70, 2, 12, false, 3 }, rng);

    if (const char * bench = getenv("MIDBW_BENCH"); bench && atoi(bench)) {
        printf("\nbench (ms per op, CPU threads = default):\n");
        const problem shapes[] = {
            // Granite-like (32 experts, top-8, hidden 1024, expert ff 512) and DS4-like (256 experts, top-8, hidden 4096, ff 2048) at the training token counts
            { GGML_TYPE_F32,  GGML_TYPE_F32,  1024,  512,  32, 8,  256, false, 0 },
            { GGML_TYPE_F32,  GGML_TYPE_F32,  1024,  512,  32, 8, 2048, false, 0 },
            { GGML_TYPE_F32,  GGML_TYPE_F32,   512, 1024,  32, 8, 2048, false, 0 },
            { GGML_TYPE_F32,  GGML_TYPE_F32,  4096, 2048, 256, 8,  256, false, 0 },
            { GGML_TYPE_F32,  GGML_TYPE_F32,  4096, 2048, 256, 8, 2048, false, 0 },
            { GGML_TYPE_F32,  GGML_TYPE_F32,  2048, 4096, 256, 8, 2048, false, 1 },
            { GGML_TYPE_F32,  GGML_TYPE_F32,  2048, 1536,  64, 8,  512, false, 0 },
            { GGML_TYPE_F32,  GGML_TYPE_F32,  2048, 1536,  64, 8, 4096, false, 0 },
            { GGML_TYPE_F32,  GGML_TYPE_F32,  4096, 2048, 256, 8,  512, false, 0 },
            { GGML_TYPE_F32,  GGML_TYPE_F32,  4096, 2048, 256, 8, 4096, false, 0 },
            { GGML_TYPE_BF16, GGML_TYPE_BF16, 4096, 2048, 256, 8, 4096, false, 0 },
        };
        // MIDBW_SHAPE="k,m,E,top,tokens[;k,m,E,top,tokens...]": time these F32 shapes alone instead of the list
        std::vector<problem> picked;
        if (const char * sh = getenv("MIDBW_SHAPE")) {
            long long sk, sm, se, su, st;
            for (const char * c = sh; c && *c; c = strchr(c, ';') ? strchr(c, ';') + 1 : nullptr) {
                if (sscanf(c, "%lld,%lld,%lld,%lld,%lld", &sk, &sm, &se, &su, &st) == 5) {
                    picked.push_back({ GGML_TYPE_F32, GGML_TYPE_F32, sk, sm, se, su, st, false, 0 });
                }
            }
        }
        for (const problem & p : !picked.empty() ? picked : std::vector<problem>(std::begin(shapes), std::end(shapes))) {
            const inputs in = make_inputs(p, rng);
            double t_gpu = 0, t_cpu = 0;
            const std::vector<float> a = run(gpu, p, in, 5, &t_gpu);
            const std::vector<float> r = run(cpu, p, in, 1, &t_cpu);
            double num = 0, den = 0;
            for (size_t i = 0; i < r.size(); ++i) { const double d = (double) a[i] - r[i]; num += d*d; den += (double) r[i]*r[i]; }
            printf("  b=%-4s g=%-4s k=%lld m=%lld E=%lld top%lld tok=%lld: GPU %.3f ms, CPU %.1f ms, x%.0f, nmse %.1e\n",
                ggml_type_name(p.tb), ggml_type_name(p.tg), (long long) p.k, (long long) p.m, (long long) p.n_exp,
                (long long) p.n_used, (long long) p.n_tok, t_gpu, t_cpu, t_cpu/t_gpu, den > 0 ? num/den : num);
        }
    }

    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    if (g_fail) {
        fprintf(stderr, "%d failure(s)\n", g_fail);
        return 1;
    }
    printf("OK\n");
    return 0;
}
