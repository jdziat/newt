// Task 26A: the batched DeepSeek-V4 indexer score (ggml_dsv4_idx_score_batched) on a device backend (env VK_TEST_BACKEND, default "Vulkan0").
//
// The contract of the op: every element equals what ggml_dsv4_idx_score computes for that sequence alone. On the device this is checked BIT FOR BIT (the batched dispatch runs the
// same kernel on the same tiles, the sequence only selects the key slab and the token rows), for 1 .. 32 sequences with ragged key lengths (mask tails of -inf: key tiles that no
// token sees are skipped by the matrix-unit kernel), slots that are a shuffled subset of a wider slab (not adjacent, not in order), odd and even tokens per sequence (a token pair
// of the matrix-unit kernel must not straddle two sequences), head counts that are not a tile multiple, and the scalar (LLAMA_VK_IDX_SCORE_F32=1) and matrix-unit kernels
// (run the binary twice). It also checks the batched result against the CPU kernel (F16-operand tolerance for the matrix-unit kernel).
// SKIP (exit 0) without a device backend or when the device refuses the op. Exit 1 on any failure.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct cfg {
    int64_t dh, n_vis, nh, Tq, B, n_slot;
};

struct data {
    std::vector<float>   slab, q, w, mask;   // slab [dh, cap, n_slot], q [dh, nh, Tq, B], w [nh, Tq, B], mask [n_vis, Tq, B]
    std::vector<int32_t> slots;
    int64_t              cap = 0;
};

static data make_data(const cfg & c, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    data d;
    d.cap = c.n_vis + 3;   // a slab wider than the visible rows (the entry array has a scratch column per slot)
    d.slab.resize((size_t) c.dh * d.cap * c.n_slot);
    d.q.resize((size_t) c.dh * c.nh * c.Tq * c.B);
    d.w.resize((size_t) c.nh * c.Tq * c.B);
    for (auto * v : { &d.slab, &d.q, &d.w }) {
        for (auto & x : *v) x = u(rng);
    }
    d.mask.resize((size_t) c.n_vis * c.Tq * c.B);
    static const int64_t pct[] = { 100, 3, 61, 100, 17, 87, 1, 45, 0, 72 };   // percent of the entries sequence b sees: 0 = nothing, 1 / 3 = a fraction of one 128-key tile
    for (int64_t b = 0; b < c.B; ++b) {
        const int64_t len = c.n_vis * pct[(b * 7 + (int64_t) (seed % 5)) % 10] / 100;
        for (int64_t t = 0; t < c.Tq; ++t) {
            const int64_t vis = std::max<int64_t>(0, len - 2 * (c.Tq - 1 - t));
            for (int64_t s = 0; s < c.n_vis; ++s) {
                d.mask[((size_t) b * c.Tq + t) * c.n_vis + s] = s < vis ? 0.0f : -INFINITY;
            }
        }
    }
    std::vector<int32_t> perm(c.n_slot);
    for (int64_t i = 0; i < c.n_slot; ++i) perm[i] = (int32_t) i;
    std::shuffle(perm.begin(), perm.end(), rng);
    d.slots.assign(perm.begin(), perm.begin() + c.B);
    return d;
}

// batched = true: ONE op over all sequences; false: one ggml_dsv4_idx_score per sequence (the reference), results concatenated in [n_vis, Tq, B] order
static bool run(ggml_backend_t be, const cfg & c, const data & d, bool batched, std::vector<float> & out) {
    ggml_init_params ip = { 64u * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * slab = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.dh, d.cap, c.n_slot);
    ggml_tensor * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.dh, c.nh, c.Tq, c.B);
    ggml_tensor * w    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.nh, c.Tq, c.B);
    ggml_tensor * m    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.n_vis, c.Tq, c.B);
    ggml_tensor * sl   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, c.B);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 1024, false);
    std::vector<ggml_tensor *> outs;
    if (batched) {
        ggml_tensor * K = ggml_view_3d(ctx, slab, c.dh, c.n_vis, c.n_slot, slab->nb[1], slab->nb[2], 0);
        outs.push_back(ggml_dsv4_idx_score_batched(ctx, K, q, w, m, sl));
    } else {
        for (int64_t b = 0; b < c.B; ++b) {
            ggml_tensor * K  = ggml_view_2d(ctx, slab, c.dh, c.n_vis, slab->nb[1], (size_t) d.slots[b] * slab->nb[2]);
            ggml_tensor * qb = ggml_view_3d(ctx, q, c.dh, c.nh, c.Tq, q->nb[1], q->nb[2], (size_t) b * q->nb[3]);
            ggml_tensor * wb = ggml_view_2d(ctx, w, c.nh, c.Tq, w->nb[1], (size_t) b * w->nb[2]);
            ggml_tensor * mb = ggml_view_2d(ctx, m, c.n_vis, c.Tq, m->nb[1], (size_t) b * m->nb[2]);
            outs.push_back(ggml_dsv4_idx_score(ctx, K, qb, wb, mb));
        }
    }
    for (auto * o : outs) {
        ggml_set_output(o);
        ggml_build_forward_expand(gf, o);
        if (!ggml_backend_supports_op(be, o)) {
            ggml_free(ctx);
            return false;
        }
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) {
        ggml_free(ctx);
        return false;
    }
    ggml_backend_tensor_set(slab, d.slab.data(), 0, d.slab.size() * sizeof(float));
    ggml_backend_tensor_set(q, d.q.data(), 0, d.q.size() * sizeof(float));
    ggml_backend_tensor_set(w, d.w.data(), 0, d.w.size() * sizeof(float));
    ggml_backend_tensor_set(m, d.mask.data(), 0, d.mask.size() * sizeof(float));
    ggml_backend_tensor_set(sl, d.slots.data(), 0, d.slots.size() * sizeof(int32_t));
    const bool ok = ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS;
    out.clear();
    if (ok) {
        for (auto * o : outs) {
            std::vector<float> part(ggml_nelements(o));
            ggml_backend_tensor_get(o, part.data(), 0, part.size() * sizeof(float));
            out.insert(out.end(), part.begin(), part.end());
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

// nmse over the positions where the reference is finite; -inf must be -inf on both sides
static bool close(const std::vector<float> & a, const std::vector<float> & ref, double tol, double * err) {
    double e = 0, r = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isinf(ref[i]) || std::isinf(a[i])) {
            if (!(std::isinf(ref[i]) && std::isinf(a[i]) && std::signbit(ref[i]) == std::signbit(a[i]))) {
                *err = INFINITY;
                return false;
            }
            continue;
        }
        const double dd = (double) a[i] - ref[i];
        e += dd * dd;
        r += (double) ref[i] * ref[i];
    }
    *err = r > 0 ? e / r : e;
    return *err <= tol;
}

int main() {
    const char * bn = getenv("VK_TEST_BACKEND");
    ggml_backend_t dev = ggml_backend_init_by_name(bn && *bn ? bn : "Vulkan0", nullptr);
    if (!dev) {
        printf("SKIP (no device backend %s)\n", bn && *bn ? bn : "Vulkan0");
        return 0;
    }
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 3);
    const bool f32_kernel = getenv("LLAMA_VK_IDX_SCORE_F32") != nullptr;
    const double tol = f32_kernel ? 1e-10 : 2e-6;   // the matrix-unit kernel rounds its operands to F16

    std::vector<cfg> cfgs;
    for (int64_t B : { 1, 2, 3, 4, 5, 8, 12, 16, 20, 32 }) cfgs.push_back({ 128, 1024, 64, 1, B, B + 3 });   // decode rows, 1..32 sequences
    cfgs.push_back({ 128, 600, 64, 3, 4, 6 });     // odd Tq: a token pair of the matrix-unit kernel would straddle two sequences if the flattened rows were paired
    cfgs.push_back({ 128, 520, 64, 5, 3, 3 });
    cfgs.push_back({ 128, 2048, 64, 8, 2, 4 });
    cfgs.push_back({ 128, 300, 24, 7, 6, 8 });     // 24 heads: not a tile multiple
    cfgs.push_back({ 128, 128, 64, 2, 7, 9 });     // exactly one key tile
    cfgs.push_back({ 128, 129, 64, 1, 5, 5 });     // one key beyond a tile
    cfgs.push_back({ 32, 16, 4, 3, 5, 7 });        // tiny model: dh 32 (a multiple of 16: matrix-unit kernel), 4 heads
    cfgs.push_back({ 16, 4, 4, 1, 2, 2 });
    cfgs.push_back({ 24, 70, 8, 2, 3, 4 });        // dh 24: scalar kernel (not a multiple of 16), unaligned rows
    cfgs.push_back({ 128, 8192, 64, 1, 12, 16 });  // 10-20 devices at a 30k context
    cfgs.push_back({ 128, 8192, 64, 4, 2, 3 });

    int fails = 0, cases = 0, unsupported = 0;
    for (size_t ci = 0; ci < cfgs.size(); ++ci) {
        const cfg & c = cfgs[ci];
        const data d = make_data(c, 1234 + (unsigned) ci);
        std::vector<float> yb, yr, yc;
        const bool okb = run(dev, c, d, true, yb);
        const bool okr = run(dev, c, d, false, yr);
        if (!okb || !okr) {
            printf("UNSUPPORTED dh %lld n_vis %lld nh %lld Tq %lld B %lld (batched %d, per-sequence %d)\n", (long long) c.dh, (long long) c.n_vis, (long long) c.nh, (long long) c.Tq, (long long) c.B, okb, okr);
            ++unsupported;
            ++fails;   // the point of the test: the op must run on the device
            continue;
        }
        ++cases;
        const bool bit = yb.size() == yr.size() && memcmp(yb.data(), yr.data(), yb.size() * sizeof(float)) == 0;
        size_t first = 0;
        while (!bit && first < yb.size() && memcmp(&yb[first], &yr[first], sizeof(float)) == 0) ++first;
        double e = 1.0;
        const bool okc = run(cpu, c, d, true, yc);
        const bool near = okc && close(yb, yc, tol, &e);
        const bool pass = bit && near;
        if (!pass) ++fails;
        printf("%s dh %3lld n_vis %5lld nh %2lld Tq %lld B %2lld slots/slab %2lld  bit-equal-to-per-sequence %s  nmse-vs-cpu %.2e (tol %.0e)", pass ? "ok  " : "FAIL", (long long) c.dh, (long long) c.n_vis,
               (long long) c.nh, (long long) c.Tq, (long long) c.B, (long long) c.n_slot, bit ? "yes" : "NO ", e, tol);
        if (!bit) {
            printf("  first differing element %zu (sequence %zu)", first, first / ((size_t) c.n_vis * c.Tq));
        }
        printf("\n");
    }
    printf("%d cases, %d failures (%d unsupported)\n", cases, fails, unsupported);
    ggml_backend_free(dev);
    ggml_backend_free(cpu);
    return fails ? 1 : 0;
}
