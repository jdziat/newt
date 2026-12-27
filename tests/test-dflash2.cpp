// DFlash2 (selector) op-level bite tests — port of upstream b10f9ca58.
//
// Bites the graph builders in src/llama-dflash.cpp against independent
// naive C++ references (no ggml shape work — plain index loops), plus the CPU
// greedy lattice walk against hand-computed expectations. A mis-ported view /
// reshape / stride in the conv or selector fails loudly here.

#include "../src/llama-dflash-internal.h"
#include "llama-dflash.h"

#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <set>
#include <vector>

static int g_fails = 0;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: ", __func__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        g_fails++; \
    } \
} while (0)

// deterministic LCG so failures reproduce
static uint32_t g_rng = 0x1234567u;
static float frand() {
    g_rng = g_rng * 1664525u + 1013904223u;
    return (float)(g_rng >> 8) / (float)(1u << 24) * 2.0f - 1.0f; // [-1, 1)
}

// ---------------------------------------------------------------------------
// naive reference: causal depthwise dynamic conv
//   out[c][t] = sum_tap w(c,tap,t) * x[c][t-tap]   (zero for t-tap < 0)
//   w(c,tap,t) = base[c + n_embd*tap + n_embd*kernel*side]
//              + dyn[g + n_groups*tap + n_groups*kernel*side + (2*kernel*n_groups)*t]
//   with g = c / group_size
// ---------------------------------------------------------------------------
static void conv_reference(
        const float * x, const float * dyn, const float * base,
        int side, int n_embd, int n_tokens, int kernel, int group_size,
        float * out) {
    const int n_groups = n_embd / group_size;
    for (int t = 0; t < n_tokens; t++) {
        for (int c = 0; c < n_embd; c++) {
            const int g = c / group_size;
            float acc = 0.0f;
            for (int tap = 0; tap < kernel; tap++) {
                if (t - tap < 0) continue;
                const float w = base[c + n_embd*tap + n_embd*kernel*side]
                              + dyn[g + n_groups*tap + n_groups*kernel*side + (size_t)(2*kernel*n_groups)*t];
                acc += w * x[c + (size_t)n_embd*(t - tap)];
            }
            out[c + (size_t)n_embd*t] = acc;
        }
    }
}

static void test_conv(int side, bool identity) {
    const int n_embd = 32, n_tokens = 8, kernel = 4, group_size = 8;
    const int n_groups = n_embd / group_size;
    const int dyn_dim = 2 * kernel * n_groups;

    ggml_init_params ip = { /*mem_size*/ 256u*1024*1024, nullptr, /*no_alloc*/ false };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * hidden  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_tensor * dynamic = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dyn_dim, n_tokens);
    ggml_tensor * base    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, kernel, 2);
    ggml_set_input(hidden);
    ggml_set_input(dynamic);
    ggml_set_input(base);

    ggml_tensor * out = llama_dflash2_build_conv(ctx, hidden, dynamic, base, side, kernel, group_size);
    ggml_set_output(out);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 1024, false);
    ggml_build_forward_expand(gf, out);

    std::vector<float> x((size_t)n_embd * n_tokens);
    std::vector<float> dyn((size_t)dyn_dim * n_tokens);
    std::vector<float> bas((size_t)n_embd * kernel * 2);
    for (auto & v : x) v = frand();
    if (identity) {
        // base tap 0 = 1 on this side, everything else 0 -> conv is a no-op
        std::fill(dyn.begin(), dyn.end(), 0.0f);
        std::fill(bas.begin(), bas.end(), 0.0f);
        for (int c = 0; c < n_embd; c++) {
            bas[c + n_embd*kernel*side] = 1.0f;
        }
    } else {
        for (auto & v : dyn) v = frand();
        for (auto & v : bas) v = frand();
    }

    memcpy(hidden->data,  x.data(),   x.size()   * sizeof(float));
    memcpy(dynamic->data, dyn.data(), dyn.size() * sizeof(float));
    memcpy(base->data,    bas.data(), bas.size() * sizeof(float));

    ggml_graph_compute_with_ctx(ctx, gf, 2);

    std::vector<float> ref((size_t)n_embd * n_tokens);
    conv_reference(x.data(), dyn.data(), bas.data(), side, n_embd, n_tokens, kernel, group_size, ref.data());

    const float * got = (const float *) out->data;
    float max_diff = 0.0f;
    for (size_t i = 0; i < ref.size(); i++) {
        max_diff = std::max(max_diff, std::fabs(got[i] - ref[i]));
    }
    if (identity) {
        for (size_t i = 0; i < x.size(); i++) {
            CHECK(got[i] == x[i], "identity conv changed element %zu: %f vs %f", i, got[i], x[i]);
            if (got[i] != x[i]) break;
        }
    }
    CHECK(max_diff <= 1e-5f, "conv side=%d identity=%d max diff %g", side, identity, max_diff);
    printf("conv side=%d identity=%d: max diff %.3g  %s\n", side, identity, max_diff,
           max_diff <= 1e-5f ? "OK" : "FAIL");

    ggml_free(ctx);
}

// ---------------------------------------------------------------------------
// selector lattice vs naive reference
// ---------------------------------------------------------------------------
static void test_selector() {
    const int n_vocab = 64, n_embd_row = 64, n_embd_gate = 48, rank = 8, top_k = 4, block = 6;
    const int row_used = top_k + top_k * top_k;
    const int anchor_tok = 17;

    ggml_init_params ip = { 512u*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_vocab, block);
    ggml_tensor * hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd_gate, block);
    ggml_tensor * tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, block);
    ggml_tensor * prev_cb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, n_vocab);
    ggml_tensor * next_cb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, n_vocab);
    ggml_tensor * hid_prj = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd_gate, rank);
    for (ggml_tensor * t : { logits, hidden, prev_cb, next_cb, hid_prj }) ggml_set_input(t);
    ggml_set_input(tokens);

    ggml_tensor * lattice = llama_dflash2_build_selector(
            ctx, logits, hidden, tokens, prev_cb, next_cb, hid_prj, n_embd_row, top_k);
    ggml_set_output(lattice);
    CHECK(lattice->ne[0] == n_embd_row && lattice->ne[1] == block,
          "lattice shape [%lld, %lld]", (long long)lattice->ne[0], (long long)lattice->ne[1]);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 2048, false);
    ggml_build_forward_expand(gf, lattice);

    std::vector<float> v_logits((size_t)n_vocab * block);
    std::vector<float> v_hidden((size_t)n_embd_gate * block);
    std::vector<float> v_prev((size_t)rank * n_vocab);
    std::vector<float> v_next((size_t)rank * n_vocab);
    std::vector<float> v_hid((size_t)n_embd_gate * rank);
    for (auto & v : v_logits) v = frand() * 4.0f;
    for (auto & v : v_hidden) v = frand();
    for (auto & v : v_prev)   v = frand();
    for (auto & v : v_next)   v = frand();
    for (auto & v : v_hid)    v = frand();
    std::vector<int32_t> v_tokens(block, 0);
    v_tokens[0] = anchor_tok;

    memcpy(logits->data,  v_logits.data(), v_logits.size()*sizeof(float));
    memcpy(hidden->data,  v_hidden.data(), v_hidden.size()*sizeof(float));
    memcpy(prev_cb->data, v_prev.data(),   v_prev.size()*sizeof(float));
    memcpy(next_cb->data, v_next.data(),   v_next.size()*sizeof(float));
    memcpy(hid_prj->data, v_hid.data(),    v_hid.size()*sizeof(float));
    memcpy(tokens->data,  v_tokens.data(), v_tokens.size()*sizeof(int32_t));

    ggml_graph_compute_with_ctx(ctx, gf, 2);

    const float * lat = (const float *) lattice->data;

    // row 0 must be zeros
    for (int c = 0; c < n_embd_row; c++) {
        CHECK(lat[c] == 0.0f, "lattice row 0 not zero at %d: %f", c, lat[c]);
        if (lat[c] != 0.0f) break;
    }

    // reference gate: gate[r][p] = sum_c hid_prj[c, r] * hidden[c, p]
    std::vector<float> gate((size_t)rank * block);
    for (int p = 0; p < block; p++) {
        for (int r = 0; r < rank; r++) {
            float acc = 0.0f;
            for (int c = 0; c < n_embd_gate; c++) {
                acc += v_hid[c + (size_t)n_embd_gate*r] * v_hidden[c + (size_t)n_embd_gate*p];
            }
            gate[r + (size_t)rank*p] = acc;
        }
    }

    // per position: candidate ids must be the true top-k set; scores must match
    std::vector<std::vector<int>> ids(block);
    float max_diff = 0.0f;
    for (int p = 1; p < block; p++) {
        const float * row = lat + (size_t)p * n_embd_row;

        ids[p].resize(top_k);
        std::set<int> got_set;
        for (int k = 0; k < top_k; k++) {
            ids[p][k] = (int) row[k];
            got_set.insert(ids[p][k]);
        }
        // true top-k by value
        std::vector<int> order(n_vocab);
        for (int v = 0; v < n_vocab; v++) order[v] = v;
        std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
            [&](int a, int b) { return v_logits[a + (size_t)n_vocab*p] > v_logits[b + (size_t)n_vocab*p]; });
        std::set<int> ref_set(order.begin(), order.begin() + top_k);
        CHECK(got_set == ref_set, "pos %d candidate set mismatch", p);

        for (int prev_slot = 0; prev_slot < top_k; prev_slot++) {
            const int prev_id = (p == 1) ? anchor_tok : ids[p-1][prev_slot];
            for (int next_slot = 0; next_slot < top_k; next_slot++) {
                const int next_id = ids[p][next_slot];
                float acc = 0.0f;
                for (int r = 0; r < rank; r++) {
                    acc += v_next[r + (size_t)rank*next_id]
                         * v_prev[r + (size_t)rank*prev_id]
                         * gate[r + (size_t)rank*p];
                }
                acc += v_logits[next_id + (size_t)n_vocab*p];
                const float got = row[top_k + prev_slot*top_k + next_slot];
                max_diff = std::max(max_diff, std::fabs(got - acc));
            }
        }
        // pad region zeros
        for (int c = row_used; c < n_embd_row; c++) {
            CHECK(row[c] == 0.0f, "pos %d pad not zero at %d: %f", p, c, row[c]);
            if (row[c] != 0.0f) break;
        }
    }
    CHECK(max_diff <= 1e-4f, "selector score max diff %g", max_diff);
    printf("selector: score max diff %.3g  %s\n", max_diff, max_diff <= 1e-4f ? "OK" : "FAIL");

    ggml_free(ctx);
}

// ---------------------------------------------------------------------------
// greedy lattice walk: hand-built lattice, hand-computed expectations
// ---------------------------------------------------------------------------
static void test_walk() {
    const int top_k = 2, block = 4, n_embd_row = 8;
    // row layout: [id0, id1, s(prev0,next0), s(prev0,next1), s(prev1,next0), s(prev1,next1), pad, pad]
    std::vector<float> lat((size_t)n_embd_row * block, 0.0f);
    auto row = [&](int i) { return lat.data() + (size_t)i * n_embd_row; };

    // pos 1: ids {10, 11}; from prev slot 0: scores [1, 3] -> slot 1 (token 11), margin 2
    row(1)[0] = 10.0f; row(1)[1] = 11.0f;
    row(1)[2] = 1.0f;  row(1)[3] = 3.0f;   // prev slot 0
    row(1)[4] = -9.0f; row(1)[5] = -9.0f;  // prev slot 1 (unused at pos 1 start)

    // pos 2: ids {20, 21}; from prev slot 1: scores [5, 1] -> slot 0 (token 20)
    row(2)[0] = 20.0f; row(2)[1] = 21.0f;
    row(2)[2] = -9.0f; row(2)[3] = -9.0f;  // prev slot 0 (not taken)
    row(2)[4] = 5.0f;  row(2)[5] = 1.0f;   // prev slot 1

    // pos 3: ids {30, 31}; from prev slot 0: scores [0.10, 0.20] -> slot 1, near-tie
    row(3)[0] = 30.0f; row(3)[1] = 31.0f;
    row(3)[2] = 0.10f; row(3)[3] = 0.20f;  // prev slot 0
    row(3)[4] = -9.0f; row(3)[5] = -9.0f;

    int32_t out[8];

    // p_min = 0: full walk 11 -> 20 -> 31
    int n = llama_dflash2_walk_lattice(lat.data(), n_embd_row, top_k, block, 0.0f, 0, out);
    CHECK(n == 3, "p_min=0 walk length %d != 3", n);
    CHECK(n == 3 && out[0] == 11 && out[1] == 20 && out[2] == 31,
          "p_min=0 walk tokens [%d, %d, %d]", out[0], n > 1 ? out[1] : -1, n > 2 ? out[2] : -1);

    // p_min = 0.9: pos 1/2 confident (margins 2 and 4 -> softmax ~0.88/0.98)...
    // margin 2 -> 1/(1+e^-2) = 0.881 < 0.9 -> stops at pos 1 BEFORE pushing
    n = llama_dflash2_walk_lattice(lat.data(), n_embd_row, top_k, block, 0.9f, 0, out);
    CHECK(n == 0, "p_min=0.9 walk length %d != 0", n);

    // p_min = 0.6: pos1 0.881 ok, pos2 0.982 ok, pos3 near-tie 0.525 < 0.6 -> 2 tokens
    n = llama_dflash2_walk_lattice(lat.data(), n_embd_row, top_k, block, 0.6f, 0, out);
    CHECK(n == 2, "p_min=0.6 walk length %d != 2", n);
    CHECK(n == 2 && out[0] == 11 && out[1] == 20, "p_min=0.6 walk tokens");

    // n_min = 3 with the p_min=0.6 stop -> cleared to 0
    n = llama_dflash2_walk_lattice(lat.data(), n_embd_row, top_k, block, 0.6f, 3, out);
    CHECK(n == 0, "n_min=3 walk not cleared: %d", n);

    printf("walk: OK\n");
}

// ---------------------------------------------------------------------------
// EAGLE-4 low-rank candidate vocabulary head vs naive reference
// ---------------------------------------------------------------------------
static void test_lowrank_lm_head(int top_k) {
    const int n_embd = 32, rank = 8, n_vocab = 64, n_tokens = 5;

    ggml_init_params ip = { 256u*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * hidden   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_tensor * lm_down  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, rank);
    ggml_tensor * lm_up    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, n_vocab);
    ggml_tensor * full_lm  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_vocab);
    for (ggml_tensor * t : { hidden, lm_down, lm_up, full_lm }) ggml_set_input(t);

    ggml_tensor * out = llama_dflash_build_lowrank_logits(
            ctx, hidden, lm_down, lm_up, full_lm, top_k);
    ggml_set_output(out);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 1024, false);
    ggml_build_forward_expand(gf, out);

    std::vector<float> vh((size_t)n_embd * n_tokens);
    std::vector<float> vd((size_t)n_embd * rank);
    std::vector<float> vu((size_t)rank * n_vocab);
    std::vector<float> vf((size_t)n_embd * n_vocab);
    for (auto & v : vh) v = frand();
    for (auto & v : vd) v = frand();
    for (auto & v : vu) v = frand();
    for (auto & v : vf) v = frand();

    memcpy(hidden->data,  vh.data(), vh.size() * sizeof(float));
    memcpy(lm_down->data, vd.data(), vd.size() * sizeof(float));
    memcpy(lm_up->data,   vu.data(), vu.size() * sizeof(float));
    memcpy(full_lm->data, vf.data(), vf.size() * sizeof(float));

    ggml_graph_compute_with_ctx(ctx, gf, 2);

    const float * got = (const float *) out->data;
    float max_diff = 0.0f;
    for (int t = 0; t < n_tokens; ++t) {
        std::vector<float> low(rank, 0.0f);
        for (int r = 0; r < rank; ++r) {
            for (int c = 0; c < n_embd; ++c) {
                low[r] += vd[c + (size_t)r * n_embd] * vh[c + (size_t)t * n_embd];
            }
        }
        std::vector<float> approx(n_vocab, 0.0f);
        for (int v = 0; v < n_vocab; ++v) {
            for (int r = 0; r < rank; ++r) {
                approx[v] += vu[r + (size_t)v * rank] * low[r];
            }
        }
        if (top_k <= 0) {
            for (int v = 0; v < n_vocab; ++v) {
                max_diff = std::max(max_diff, std::fabs(got[v + (size_t)t * n_vocab] - approx[v]));
            }
        } else {
            std::vector<int> order(n_vocab);
            for (int v = 0; v < n_vocab; ++v) order[v] = v;
            std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                    [&](int a, int b) { return approx[a] > approx[b]; });
            std::set<int> keep(order.begin(), order.begin() + top_k);

            int finite_cnt = 0;
            for (int v = 0; v < n_vocab; ++v) {
                const float gval = got[v + (size_t)t * n_vocab];
                if (keep.count(v)) {
                    float exact = 0.0f;
                    for (int c = 0; c < n_embd; ++c) {
                        exact += vf[c + (size_t)v * n_embd] * vh[c + (size_t)t * n_embd];
                    }
                    max_diff = std::max(max_diff, std::fabs(gval - exact));
                    finite_cnt++;
                } else {
                    CHECK(std::isinf(gval) && gval < 0.0f,
                          "non-shortlisted vocab %d at tok %d expected -inf, got %f", v, t, gval);
                }
            }
            CHECK(finite_cnt == top_k, "expected %d finite shortlisted logits, got %d", top_k, finite_cnt);
        }
    }
    CHECK(max_diff <= 1e-4f, "lowrank_lm_head top_k=%d max diff %g", top_k, max_diff);
    printf("lowrank_lm_head top_k=%d: max diff %.3g  %s\n", top_k, max_diff,
           max_diff <= 1e-4f ? "OK" : "FAIL");

    ggml_free(ctx);
}

// ---------------------------------------------------------------------------
// DFLARE per-layer target-feature mix vs naive reference
// ---------------------------------------------------------------------------
static void test_dflare_mix() {
    const int n_embd = 32, n_target = 5, n_tokens = 6;
    const float eps = 1e-5f;

    ggml_init_params ip = { 256u*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * feats    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd * n_target, n_tokens);
    ggml_tensor * ctx_mix  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_target);
    ggml_tensor * ctx_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_embd);
    for (ggml_tensor * t : { feats, ctx_mix, ctx_norm }) ggml_set_input(t);

    ggml_tensor * out = llama_dflash_build_dflare_mix(ctx, feats, ctx_mix, ctx_norm, eps);
    ggml_set_output(out);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 1024, false);
    ggml_build_forward_expand(gf, out);

    std::vector<float> vf((size_t)n_embd * n_target * n_tokens);
    std::vector<float> vm(n_target);
    std::vector<float> vn(n_embd);
    for (auto & v : vf) v = frand();
    for (auto & v : vm) v = frand();
    for (auto & v : vn) v = 0.5f + std::fabs(frand());

    memcpy(feats->data,    vf.data(), vf.size() * sizeof(float));
    memcpy(ctx_mix->data,  vm.data(), vm.size() * sizeof(float));
    memcpy(ctx_norm->data, vn.data(), vn.size() * sizeof(float));

    ggml_graph_compute_with_ctx(ctx, gf, 2);

    const float * got = (const float *) out->data;
    float max_diff = 0.0f;
    for (int t = 0; t < n_tokens; ++t) {
        std::vector<float> mix_row(n_embd, 0.0f);
        float sum_sq = 0.0f;
        for (int c = 0; c < n_embd; ++c) {
            float acc = 0.0f;
            for (int l = 0; l < n_target; ++l) {
                acc += vm[l] * vf[c + (size_t)l * n_embd + (size_t)t * n_embd * n_target];
            }
            mix_row[c] = acc;
            sum_sq += acc * acc;
        }
        const float inv_rms = 1.0f / std::sqrt(sum_sq / (float)n_embd + eps);
        for (int c = 0; c < n_embd; ++c) {
            const float ref = mix_row[c] * inv_rms * vn[c];
            max_diff = std::max(max_diff, std::fabs(got[c + (size_t)t * n_embd] - ref));
        }
    }
    CHECK(max_diff <= 1e-5f, "dflare_mix max diff %g", max_diff);
    printf("dflare_mix: max diff %.3g  %s\n", max_diff, max_diff <= 1e-5f ? "OK" : "FAIL");

    ggml_free(ctx);
}

int main() {
    test_conv(0, /*identity*/ true);
    test_conv(1, /*identity*/ true);
    test_conv(0, /*identity*/ false);
    test_conv(1, /*identity*/ false);
    test_selector();
    test_walk();
    test_lowrank_lm_head(0);
    test_lowrank_lm_head(12);
    test_dflare_mix();

    if (g_fails) {
        fprintf(stderr, "%d FAILURES\n", g_fails);
        return 1;
    }
    printf("ALL OK\n");
    return 0;
}
