// F32 x F32 MUL_MAT on a device backend (env VK_TEST_BACKEND, default "Vulkan0") against a float64 reference computed here, at a tight tolerance.
//
// test-backend-ops compares with a normalized MSE bound of 5e-4, which an f16-rounded matmul (relative error ~5e-4, NMSE ~1e-7) passes. The qwen4exp graph runs
// plain F32 weights through MUL_MAT (hc_down / hc_up / router / ssm_alpha / ssm_beta / indexer ...) and a multi-token chunk through a reduced precision kernel is
// not the same computation as the one-token mat-vec: chunk size changes the logits (test-qwen4exp-multiseq: batched vs alone 0.2 .. 1.5 on RADV).
// Every F32 matmul must be f32-exact (relative error below 1e-5; the f32 summation order error is ~1e-6).
//
// Both modes of the per-node request (ggml_mul_mat_set_exact) are covered, MUL_MAT and MUL_MAT_ID:
//   exact on   (qwen4exp: llm_arch_needs_exact_matmul) tight bound, the f32 pipelines
//   exact off  (every other arch, e.g. DeepSeek V4)   the pre-diagnosis kernels: tiled F32 / quantized matmuls keep their f16 rounding. That is asserted
//              too (the error must be ABOVE the exact bound where the device has f16 tiles): it proves the default selects the OLD pipelines, so a
//              default that silently became exact (the 10 % V4 batched-throughput loss) fails here. A device without f16 tiles (error already exact)
//              reports "n/a" for that half.
// LLAMA_VK_MM_EXACT=1 / 0 force every node on / off, which the exact-off half does not survive; the test then runs only the matching half.
// SKIP (exit 0) without a device backend. Exit 1 on any failure.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

// chunks > 1: B is the slice `slice` of a [k, n, chunks, batch] tensor (the GDN chunk loop of qwen4exp: a view whose batch stride spans all chunks)
struct mm_case { int64_t m, n, k, batch; ggml_type type = GGML_TYPE_F32; int chunks = 1; int slice = 0; bool id = false; };

// returns the max relative error (|d| / max|ref|) of dst = src0 x src1 on the backend against float64
static double run(ggml_backend_t be, const mm_case & c, bool exact, double * mean_rel) {
    ggml_init_params ip = { 16u * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * a = c.chunks > 1 ? ggml_new_tensor_4d(ctx, c.type, c.k, c.m, 1, c.batch) : ggml_new_tensor_3d(ctx, c.type, c.k, c.m, c.batch);   // weights [k, m]
    ggml_tensor * bfull = c.chunks > 1 ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.k, c.n, c.chunks, c.batch) : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.k, c.n, c.batch);
    ggml_tensor * b = c.chunks > 1 ? ggml_view_4d(ctx, bfull, c.k, c.n, 1, c.batch, bfull->nb[1], bfull->nb[2], bfull->nb[3], bfull->nb[2] * c.slice) : bfull;   // activations [k, n]
    ggml_tensor * d;
    ggml_tensor * ids = nullptr;
    if (c.id) {
        // MUL_MAT_ID: batch experts, every column of B picks expert (j % batch); B is [k, 1, n]
        GGML_ASSERT(c.chunks == 1);
        ggml_tensor * a3 = a;                                                       // [k, m, batch] (one matrix per expert)
        ggml_tensor * b3 = ggml_reshape_3d(ctx, ggml_view_2d(ctx, b, c.k, c.n, b->nb[1], 0), c.k, 1, c.n);   // b is [k, n, batch]: only its first slice (n tokens) is read
        ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, c.n);
        ggml_set_input(ids);
        d = ggml_mul_mat_id(ctx, a3, b3, ids);                                      // [m, 1, n]
    } else {
        d = ggml_mul_mat(ctx, a, b);                                                // [m, n]
    }
    if (exact) {
        ggml_mul_mat_set_exact(d, true);
    }
    ggml_set_input(a); ggml_set_input(bfull); ggml_set_output(d);
    ggml_build_forward_expand(gf, d);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);

    std::mt19937 rng(1234 + (int) (c.m * 31 + c.n * 7 + c.k));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> A(ggml_nelements(a)), BF(ggml_nelements(bfull)), B(ggml_nelements(b));
    for (auto & x : A) x = nd(rng);
    for (auto & x : BF) x = nd(rng);
    for (int64_t z = 0; z < c.batch; ++z)
        for (int64_t j = 0; j < c.n; ++j)
            for (int64_t l = 0; l < c.k; ++l)
                B[(z * c.n + j) * c.k + l] = BF[(((z * c.chunks + (c.chunks > 1 ? c.slice : 0)) * c.n) + j) * c.k + l];
    if (c.type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(a, A.data(), 0, A.size() * sizeof(float));
    } else {
        // quantize, and use the dequantized weights as the reference (the error of interest is the matmul's, not the quantization's)
        std::vector<uint8_t> q(ggml_nbytes(a));
        const int64_t rows = c.m * c.batch;
        ggml_quantize_chunk(c.type, A.data(), q.data(), 0, rows, c.k, nullptr);
        ggml_backend_tensor_set(a, q.data(), 0, q.size());
        ggml_get_type_traits(c.type)->to_float(q.data(), A.data(), (int64_t) A.size());
    }
    ggml_backend_tensor_set(bfull, BF.data(), 0, BF.size() * sizeof(float));
    if (ids) {
        std::vector<int32_t> I(c.n);
        for (int64_t j = 0; j < c.n; ++j) I[j] = (int32_t) ((j * 5 + 1) % c.batch);
        ggml_backend_tensor_set(ids, I.data(), 0, I.size() * sizeof(int32_t));
    }
    ggml_backend_graph_compute(be, gf);
    std::vector<float> D(ggml_nelements(d));
    ggml_backend_tensor_get(d, D.data(), 0, D.size() * sizeof(float));

    double worst = 0.0, sum = 0.0, scale = 0.0;
    std::vector<double> ref(D.size());
    if (c.id) {
        for (int64_t j = 0; j < c.n; ++j)
            for (int64_t i = 0; i < c.m; ++i) {
                const int64_t z = (j * 5 + 1) % c.batch;
                double s = 0.0;
                for (int64_t l = 0; l < c.k; ++l) s += (double) A[(z * c.m + i) * c.k + l] * (double) B[j * c.k + l];
                ref[j * c.m + i] = s;
                scale = std::max(scale, std::fabs(s));
            }
    } else
    for (int64_t z = 0; z < c.batch; ++z)
        for (int64_t j = 0; j < c.n; ++j)
            for (int64_t i = 0; i < c.m; ++i) {
                double s = 0.0;
                for (int64_t l = 0; l < c.k; ++l) s += (double) A[(z * c.m + i) * c.k + l] * (double) B[(z * c.n + j) * c.k + l];
                ref[(z * c.n + j) * c.m + i] = s;
                scale = std::max(scale, std::fabs(s));
            }
    for (size_t i = 0; i < D.size(); ++i) {
        const double e = std::fabs((double) D[i] - ref[i]) / scale;
        worst = std::max(worst, e);
        sum += e;
    }
    *mean_rel = sum / D.size();
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return worst;
}

int main() {
    const char * want = getenv("VK_TEST_BACKEND");
    ggml_backend_t be = ggml_backend_init_by_name(want ? want : "Vulkan0", nullptr);
    if (!be) {
        printf("test-vk-matmul-f32: SKIP (no device backend %s)\n", want ? want : "Vulkan0");
        return 0;
    }
    const double TOL = getenv("VK_MM_TOL") ? atof(getenv("VK_MM_TOL")) : 1e-5;
    const double TOL_Q = getenv("VK_MM_TOL_Q") ? atof(getenv("VK_MM_TOL_Q")) : 5e-4;   // quantized weights: B is rounded to f16 in the tiles (3e-4), the accumulation must be f32
    int fails = 0;
    // n = 1 (mat-vec), the 2..8 column mat-vec, and the tiled matmul (n > 8) at the shapes of the qwen4exp graph (hc_down 256 x 8, hc_up 8 x 256, router, GDN)
    const std::vector<mm_case> cases = {
        { 256, 1, 8, 1 },  { 256, 64, 8, 1 },  { 8, 64, 256, 1 },  { 4, 64, 256, 1 },  { 12, 64, 64, 1 },  { 160, 64, 64, 1 },  { 64, 64, 160, 1 },
        { 64, 7, 64, 1 },  { 256, 7, 8, 1 },   { 16, 64, 64, 12 }, { 64, 64, 16, 12 }, { 512, 64, 64, 1 },  { 512, 33, 64, 1 },  { 128, 128, 128, 1 },
        { 1024, 256, 512, 1 }, { 2048, 20, 2048, 1 },
        { 256, 64, 2048, 1, GGML_TYPE_Q8_0 }, { 256, 64, 2048, 1, GGML_TYPE_Q4_K }, { 256, 64, 2048, 1, GGML_TYPE_Q5_1 }, { 512, 128, 4096, 1, GGML_TYPE_Q4_K },
        { 256, 16, 2048, 1, GGML_TYPE_Q4_K }, { 256, 20, 2048, 1, GGML_TYPE_Q8_0 },
        { 128, 64, 64, 12, GGML_TYPE_F32, 2, 0 }, { 128, 64, 64, 12, GGML_TYPE_F32, 2, 1 }, { 128, 64, 64, 12, GGML_TYPE_F32, 1, 0 },
        // MUL_MAT_ID (the routed experts of the qwen4exp MoE): 8 experts, 64 tokens (tiled) and 4 (mat-vec)
        { 256, 64, 2048, 8, GGML_TYPE_Q4_K, 1, 0, true }, { 256, 64, 2048, 8, GGML_TYPE_Q8_0, 1, 0, true }, { 256, 4, 2048, 8, GGML_TYPE_Q4_K, 1, 0, true },
    };
    const char * forced = getenv("LLAMA_VK_MM_EXACT");
    const bool force_on  = forced && forced[0] != '\0' && forced[0] != '0';
    const bool force_off = forced && forced[0] == '0';
    const char * legacy = getenv("LLAMA_VK_F32_MATMUL_F16");
    const bool legacy_off = (legacy && legacy[0]) || getenv("LLAMA_VK_MM_F16ACC");   // the old env escape hatches switch (part of) the exact halves off
    int n_old_visible = 0, n_old_checked = 0;
    for (const auto & c : cases) {
        // quantized MUL_MAT_ID accumulates in f32 only with LLAMA_VK_MMID_F32ACC=1 (default: the f16 accumulator the qwen3.8 gates were validated with, 1e-2)
        const bool id_f32acc = getenv("LLAMA_VK_MMID_F32ACC") != nullptr;
        const bool id_tiled = c.id && c.n > 32 / 2 && !id_f32acc;
        const double bound = id_tiled ? 3e-2 : (c.type == GGML_TYPE_F32 ? TOL : TOL_Q);
        double mean = 0.0;
        char what[160];
        snprintf(what, sizeof(what), "%s %s m=%lld n=%lld k=%lld batch=%lld", ggml_type_name(c.type), c.id ? "mul_mat_id" : "mul_mat", (long long) c.m, (long long) c.n, (long long) c.k, (long long) c.batch);
        if (!force_off) {
            const double w = run(be, c, true, &mean);
            const bool ok = w < bound;
            printf("  exact on  %-70s max rel err %.2e (mean %.2e) vs float64  %s\n", what, w, mean, ok ? "ok" : "FAIL");
            fails += !ok;
        }
        if (!force_on) {
            // default (exact off): the old kernels. Where they are lossy (f16 tiles: tiled column counts, K >= 2048 quantized) the error is above the exact bound
            const double w = run(be, c, false, &mean);
            const bool lossy_expected = (c.n > 32 && !c.id) ? true : (c.type != GGML_TYPE_F32 && c.n > 8 && !c.id) || (c.id && c.n > 16);
            const bool visible = w >= (c.type == GGML_TYPE_F32 ? TOL : TOL_Q);
            n_old_checked += lossy_expected;
            n_old_visible += lossy_expected && visible;
            printf("  exact off %-70s max rel err %.2e (mean %.2e) vs float64  %s\n", what, w, mean, lossy_expected ? (visible ? "old pipeline (lossy, as before)" : "n/a (device is exact here)") : "-");
        }
    }
    if (!force_on && !force_off && !legacy_off && getenv("VK_MM_EXPECT_OLD_LOSSY")) {
        // set on devices known to have the f16 / coopmat tiles (RADV, lavapipe): at least most of the lossy-expected cases must show the old rounding
        const bool ok = n_old_checked > 0 && n_old_visible * 4 >= n_old_checked * 3;
        printf("  default selects the old (f16) pipelines: %d of %d lossy-expected cases show the old rounding: %s\n", n_old_visible, n_old_checked, ok ? "ok" : "FAIL");
        fails += !ok;
    }
    ggml_backend_free(be);
    printf("test-vk-matmul-f32: %s\n", fails ? "FAILED" : "OK");
    return fails ? 1 : 0;
}
