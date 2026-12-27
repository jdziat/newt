// GGML_OP_MUL_MAT_ID_BACK_X (the src1 gradient of ggml_mul_mat_id against a frozen quantized expert stack), CPU backend.
//
//   1. the raw op against an explicit double-precision loop over the DEQUANTISED experts (shares no code with the kernel):
//      MXFP4 / Q8_0 / Q4_K / Q6_K, F32/F16/BF16 grad, src1 broadcast over the used experts, an expert with no tokens,
//      repeated experts inside one token, 1 vs 7 threads bit-identical
//   2. the graph from ggml_build_backward_expand: the new path against the old materialising path (NMSE bound NMSE_MAX)
//   3. memory: at DS4-like shapes the backward graph of the new path allocates no F32 / transposed copy of the expert stack
//      (ggml allocator sizes, nothing is computed) while the old path does
//   4. a tiny MoE with quantized frozen experts and LoRA on top, gradient check through ggml_build_backward_expand (dA, dB, dx)
//
// TEST_MMID_BACKX_MUTATE=1..3 break the kernel's reference on purpose, see main(); the test must then fail.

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

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); g_fail++; } } while (0)

static const double NMSE_MAX = 1e-10; // new path vs old path (both F32 accumulations of the same dequantised values)
static ggml_backend_t g_cpu;
static int g_mutate = 0;

static std::vector<float> rnd(size_t n, std::mt19937 & g, float sc = 1.0f) {
    std::uniform_real_distribution<float> d(-sc, sc);
    std::vector<float> v(n);
    for (auto & x : v) { x = d(g); }
    return v;
}

static void set_typed(ggml_tensor * t, const std::vector<float> & v) {
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    } else {
        std::vector<char> buf(ggml_nbytes(t));
        ggml_get_type_traits(t->type)->from_float_ref(v.data(), buf.data(), (int64_t) v.size());
        ggml_backend_tensor_set(t, buf.data(), 0, buf.size());
    }
}

static std::vector<float> get_f32(const ggml_tensor * t) {
    const int64_t n = ggml_nelements(t);
    std::vector<float> out(n);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
    } else {
        std::vector<char> buf(ggml_nbytes(t));
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
        ggml_get_type_traits(t->type)->to_float(buf.data(), out.data(), n);
    }
    return out;
}

static double nmse(const std::vector<float> & a, const std::vector<double> & ref) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) { num += (a[i] - ref[i])*(a[i] - ref[i]); den += ref[i]*ref[i]; }
    return den > 0 ? num/den : num;
}
static double nmse(const std::vector<float> & a, const std::vector<float> & ref) {
    return nmse(a, std::vector<double>(ref.begin(), ref.end()));
}

struct routing {
    int64_t n_used, n_tok, n_exp;
    std::vector<int32_t> ids; // [n_used, n_tok]
};

// last expert never selected; token 1 uses the same expert in every slot; the rest repeat across tokens
static routing make_routing(int64_t n_used, int64_t n_tok, int64_t n_exp, std::mt19937 & g) {
    routing r{n_used, n_tok, n_exp, std::vector<int32_t>(n_used*n_tok)};
    std::uniform_int_distribution<int> pick(0, (int) n_exp - 2);
    for (auto & x : r.ids) { x = pick(g); }
    for (int64_t s = 0; s < n_used && n_tok > 1; ++s) { r.ids[1*n_used + s] = 0; }
    return r;
}

// double-precision reference: dst[i, r, t] = sum_{s: s % n_b_used == r} sum_j grad[j, s, t] * W[ids[s,t]][j, i]
static std::vector<double> ref_back_x(const routing & r, int64_t k, int64_t m, int64_t n_b_used,
                                      const std::vector<float> & w_deq, const std::vector<float> & grad) {
    std::vector<double> d(k*n_b_used*r.n_tok, 0.0);
    for (int64_t t = 0; t < r.n_tok; ++t) {
        for (int64_t s = 0; s < r.n_used; ++s) {
            const int64_t e = r.ids[t*r.n_used + s];
            for (int64_t j = 0; j < m; ++j) {
                const double gj = grad[(t*r.n_used + s)*m + j];
                for (int64_t i = 0; i < k; ++i) {
                    d[(t*n_b_used + s % n_b_used)*k + i] += gj * (double) w_deq[(e*m + j)*k + i];
                }
            }
        }
    }
    if (g_mutate == 1) { // forgets the broadcast sum: keeps only slot r of each group
        std::fill(d.begin(), d.end(), 0.0);
        for (int64_t t = 0; t < r.n_tok; ++t) for (int64_t s = 0; s < n_b_used; ++s) {
            const int64_t e = r.ids[t*r.n_used + s];
            for (int64_t j = 0; j < m; ++j) for (int64_t i = 0; i < k; ++i) {
                d[(t*n_b_used + s)*k + i] += (double) grad[(t*r.n_used + s)*m + j] * (double) w_deq[(e*m + j)*k + i];
            }
        }
    }
    return d;
}

struct op_run { std::vector<float> out; };

static std::vector<float> run_op(ggml_type tw, ggml_type tg, int64_t k, int64_t m, int64_t n_b_used, const routing & r,
        const std::vector<float> & w, const std::vector<float> & grad, int threads, std::vector<float> * w_deq) {
    ggml_init_params ip = { 256*1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * W  = ggml_new_tensor_3d(ctx, tw, k, m, r.n_exp);
    ggml_tensor * G  = ggml_new_tensor_3d(ctx, tg, m, r.n_used, r.n_tok);
    ggml_tensor * I  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, r.n_used, r.n_tok);
    ggml_tensor * O  = ggml_mul_mat_id_back_x(ctx, W, G, I, n_b_used);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, O);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, g_cpu);
    set_typed(W, w);
    set_typed(G, grad);
    ggml_backend_tensor_set(I, r.ids.data(), 0, ggml_nbytes(I));
    ggml_backend_cpu_set_n_threads(g_cpu, threads);
    CHECK(ggml_backend_supports_op(g_cpu, O), "cpu supports_op");
    CHECK(ggml_backend_graph_compute(g_cpu, gf) == GGML_STATUS_SUCCESS, "compute");
    if (w_deq) { *w_deq = get_f32(W); }
    std::vector<float> out = get_f32(O);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

static void test_op(ggml_type tw, ggml_type tg, int64_t n_b_used, std::mt19937 & g) {
    const int64_t k = 256, m = 40, n_exp = 6, n_used = 4, n_tok = 9;
    routing r = make_routing(n_used, n_tok, n_exp, g);
    const auto w    = rnd(k*m*n_exp, g);
    const auto grad = rnd(m*n_used*n_tok, g);
    std::vector<float> w_deq;
    const auto out1 = run_op(tw, tg, k, m, n_b_used, r, w, grad, 1, &w_deq);
    const auto out7 = run_op(tw, tg, k, m, n_b_used, r, w, grad, 7, nullptr);

    // the reference sees the grad rounded to its storage type
    std::vector<float> grad_r = grad;
    if (tg != GGML_TYPE_F32) {
        std::vector<char> tmp(ggml_row_size(tg, grad.size()));
        ggml_get_type_traits(tg)->from_float_ref(grad.data(), tmp.data(), (int64_t) grad.size());
        ggml_get_type_traits(tg)->to_float(tmp.data(), grad_r.data(), (int64_t) grad.size());
    }
    const auto ref = ref_back_x(r, k, m, n_b_used, w_deq, grad_r);
    const double e = nmse(out1, ref);
    CHECK(e < 1e-11, "type %s grad %s n_b_used %lld: nmse %.3e", ggml_type_name(tw), ggml_type_name(tg), (long long) n_b_used, e);
    CHECK(memcmp(out1.data(), out7.data(), out1.size()*sizeof(float)) == 0, "type %s: 1 vs 7 threads differ", ggml_type_name(tw));
    printf("  op %-6s grad %-4s n_b_used %lld: nmse %.2e, 1 vs 7 threads %s\n", ggml_type_name(tw), ggml_type_name(tg),
        (long long) n_b_used, e, memcmp(out1.data(), out7.data(), out1.size()*sizeof(float)) == 0 ? "identical" : "DIFFER");
}

// ---------------------------------------------------------------------------------------------------------------------
// graph through ggml_build_backward_expand: new op vs the old path

struct moe_graph {
    ggml_context * ctx = nullptr;
    ggml_cgraph * gb = nullptr;
    ggml_tensor *W, *X, *I, *loss, *dX;
    ggml_backend_buffer_t buf = nullptr;
};

// loss = sum(mul_mat_id(W, X, ids) * C): X is the only trainable leaf
static void build_moe(moe_graph & mg, ggml_type tw, int64_t k, int64_t m, int64_t n_exp, int64_t n_used, int64_t n_tok,
        int64_t n_b_used, bool alloc, bool force_old) {
    ggml_init_params ip = { 64*1024*1024, nullptr, true };
    mg.ctx = ggml_init(ip);
    mg.W = ggml_new_tensor_3d(mg.ctx, tw, k, m, n_exp);
    ggml_set_name(mg.W, "W");
    mg.X = ggml_new_tensor_3d(mg.ctx, GGML_TYPE_F32, k, n_b_used, n_tok);
    ggml_set_name(mg.X, "X");
    ggml_set_param(mg.X);
    mg.I = ggml_new_tensor_2d(mg.ctx, GGML_TYPE_I32, n_used, n_tok);
    ggml_set_name(mg.I, "ids");
    ggml_tensor * C = ggml_new_tensor_3d(mg.ctx, GGML_TYPE_F32, m, n_used, n_tok);
    ggml_set_name(C, "C");
    ggml_tensor * y = ggml_mul_mat_id(mg.ctx, mg.W, mg.X, mg.I);
    mg.loss = ggml_sum(mg.ctx, ggml_mul(mg.ctx, y, C));
    ggml_set_name(mg.loss, "loss");
    ggml_set_loss(mg.loss);
    mg.gb = ggml_new_graph_custom(mg.ctx, 4096, true);
    ggml_build_forward_expand(mg.gb, mg.loss);
    // the old path is the materialising backward (rollback switch)
    if (force_old) { setenv("GGML_NO_MMID_BACK_X", "1", 1); } else { unsetenv("GGML_NO_MMID_BACK_X"); }
    ggml_build_backward_expand(mg.ctx, mg.gb, nullptr, GGML_TYPE_F32, nullptr);
    mg.dX = ggml_graph_get_grad(mg.gb, mg.X);
    if (alloc) {
        mg.buf = ggml_backend_alloc_ctx_tensors(mg.ctx, g_cpu);
    }
}

static int count_op(ggml_cgraph * gb, ggml_op op) {
    int n = 0;
    for (int i = 0; i < ggml_graph_n_nodes(gb); ++i) { n += ggml_graph_node(gb, i)->op == op; }
    return n;
}

static void test_graph_vs_old(ggml_type tw, int64_t n_b_used, std::mt19937 & g) {
    const int64_t k = 256, m = 48, n_exp = 6, n_used = 4, n_tok = 11;
    routing r = make_routing(n_used, n_tok, n_exp, g);
    const auto w = rnd(k*m*n_exp, g);
    const auto x = rnd(k*n_b_used*n_tok, g);
    const auto c = rnd(m*n_used*n_tok, g);
    std::vector<float> res[2];
    for (int old = 0; old < 2; ++old) {
        moe_graph mg;
        build_moe(mg, tw, k, m, n_exp, n_used, n_tok, n_b_used, true, old == 1);
        CHECK(count_op(mg.gb, GGML_OP_MUL_MAT_ID_BACK_X) == (old ? 0 : 1), "old=%d: BACK_X node count %d", old, count_op(mg.gb, GGML_OP_MUL_MAT_ID_BACK_X));
        set_typed(mg.W, w);
        set_typed(mg.X, x);
        ggml_backend_tensor_set(mg.I, r.ids.data(), 0, ggml_nbytes(mg.I));
        ggml_backend_tensor_set(ggml_get_tensor(mg.ctx, "C"), c.data(), 0, c.size()*sizeof(float));
        ggml_graph_reset(mg.gb);
        ggml_backend_cpu_set_n_threads(g_cpu, 4);
        CHECK(ggml_backend_graph_compute(g_cpu, mg.gb) == GGML_STATUS_SUCCESS, "compute");
        res[old] = get_f32(mg.dX);
        ggml_backend_buffer_free(mg.buf);
        ggml_free(mg.ctx);
    }
    const double e = nmse(res[0], res[1]);
    CHECK(e < NMSE_MAX, "graph %s n_b_used %lld: new vs old nmse %.3e (bound %.0e)", ggml_type_name(tw), (long long) n_b_used, e, NMSE_MAX);
    printf("  graph %-6s n_b_used %lld: new vs old nmse %.2e (bound %.0e)\n", ggml_type_name(tw), (long long) n_b_used, e, NMSE_MAX);
}

// ---------------------------------------------------------------------------------------------------------------------
// memory: V4-like shapes, graph allocation only

static size_t backward_compute_size(ggml_type tw, bool force_old, int64_t k, int64_t m, int64_t n_exp, int64_t n_used, int64_t n_tok) {
    moe_graph mg;
    build_moe(mg, tw, k, m, n_exp, n_used, n_tok, n_used, false, force_old);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    ggml_gallocr_reserve(ga, mg.gb);
    const size_t total = ggml_gallocr_get_buffer_size(ga, 0);
    // leaves (W, X, ids, C, gradient accumulators) are allocated by the same gallocr: subtract them to get the intermediates
    size_t leaves = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(mg.ctx); t; t = ggml_get_next_tensor(mg.ctx, t)) {
        if (t->op == GGML_OP_NONE && !t->view_src) { leaves += GGML_PAD(ggml_nbytes(t), 64); }
    }
    ggml_gallocr_free(ga);
    ggml_free(mg.ctx);
    return total > leaves ? total - leaves : 0;
}

static void test_memory() {
    // 4096 x 768 x 256 experts, top-8, 512 tokens (DS4 V4 Flash routed-expert shapes)
    const int64_t k = 4096, m = 768, n_exp = 256, n_used = 8, n_tok = 512;
    const size_t stack_f32 = (size_t) k*m*n_exp*sizeof(float);
    for (ggml_type tw : { GGML_TYPE_MXFP4, GGML_TYPE_Q8_0 }) {
        const size_t sz_new = backward_compute_size(tw, false, k, m, n_exp, n_used, n_tok);
        const size_t sz_old = backward_compute_size(tw, true,  k, m, n_exp, n_used, n_tok);
        printf("  memory %-6s: backward graph intermediates new %.1f MiB, old %.1f MiB (one F32 expert stack = %.0f MiB)\n",
            ggml_type_name(tw), sz_new/1048576.0, sz_old/1048576.0, stack_f32/1048576.0);
        CHECK(sz_new < stack_f32/16, "%s: new path compute buffer %.1f MiB is not far below one F32 stack (%.0f MiB)", ggml_type_name(tw), sz_new/1048576.0, stack_f32/1048576.0);
        CHECK(sz_old > stack_f32, "%s: old path should materialise at least one F32 stack (%.1f MiB)", ggml_type_name(tw), sz_old/1048576.0);
        CHECK(sz_old > 16*sz_new, "%s: old/new ratio %.1f", ggml_type_name(tw), (double) sz_old/(double) (sz_new ? sz_new : 1));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// tiny MoE, frozen quantized experts, LoRA (A, B) on the expert up-projection and on the input: gradients through
// ggml_build_backward_expand against a double-precision finite-free reference (analytic)
//   h   = x + (B_in @ (A_in @ x))               (LoRA on the activations feeding the experts)
//   y   = mul_mat_id(W, h, ids)                 (frozen quantized experts)
//   out = y * C ; loss = sum(out)
// dL/dh[:, s, t] = sum over slots W_e^T C[:, s, t], dL/dx = dL/dh + A^T B^T dL/dh, dB = dh x (A x)^T, dA = (B^T dh) x^T

static void test_lora_moe(ggml_type tw, std::mt19937 & g) {
    unsetenv("GGML_NO_MMID_BACK_X");   // the new path, whatever an earlier test left behind
    const int64_t k = 256, m = 32, n_exp = 5, n_used = 3, n_tok = 7, r_lora = 4;
    routing r = make_routing(n_used, n_tok, n_exp, g);
    const auto w  = rnd(k*m*n_exp, g);
    const auto x  = rnd(k*n_tok, g);
    const auto c  = rnd(m*n_used*n_tok, g);
    const auto A  = rnd(k*r_lora, g, 0.2f);
    const auto B  = rnd(r_lora*k, g, 0.2f);

    ggml_init_params ip = { 64*1024*1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * W  = ggml_new_tensor_3d(ctx, tw, k, m, n_exp);
    ggml_tensor * X  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n_tok);
    ggml_tensor * tA = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, r_lora);
    ggml_tensor * tB = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, r_lora, k);
    ggml_tensor * I  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * C  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, m, n_used, n_tok);
    ggml_set_param(tA);
    ggml_set_param(tB);
    ggml_set_param(X);
    ggml_tensor * h  = ggml_add(ctx, X, ggml_mul_mat(ctx, tB, ggml_mul_mat(ctx, tA, X)));      // [k, n_tok]
    ggml_tensor * h3 = ggml_reshape_3d(ctx, h, k, 1, n_tok);                                   // broadcast over the used experts
    ggml_tensor * y  = ggml_mul_mat_id(ctx, W, h3, I);
    ggml_tensor * loss = ggml_sum(ctx, ggml_mul(ctx, y, C));
    ggml_set_loss(loss);
    ggml_cgraph * gb = ggml_new_graph_custom(ctx, 4096, true);
    ggml_build_forward_expand(gb, loss);
    ggml_build_backward_expand(ctx, gb, nullptr, GGML_TYPE_F32, nullptr);
    CHECK(count_op(gb, GGML_OP_MUL_MAT_ID_BACK_X) == 1, "BACK_X nodes %d", count_op(gb, GGML_OP_MUL_MAT_ID_BACK_X));
    CHECK(count_op(gb, GGML_OP_MUL_MAT_ID_BACK_W) == 0, "BACK_W built for a frozen stack");
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, g_cpu);
    set_typed(W, w); set_typed(X, x); set_typed(tA, A); set_typed(tB, B);
    ggml_backend_tensor_set(I, r.ids.data(), 0, ggml_nbytes(I));
    ggml_backend_tensor_set(C, c.data(), 0, c.size()*sizeof(float));
    ggml_graph_reset(gb);
    ggml_backend_cpu_set_n_threads(g_cpu, 3);
    CHECK(ggml_backend_graph_compute(g_cpu, gb) == GGML_STATUS_SUCCESS, "compute");

    std::vector<float> w_deq = get_f32(W);
    // reference in double
    std::vector<double> dh(k*n_tok, 0.0);
    for (int64_t t = 0; t < n_tok; ++t) for (int64_t s = 0; s < n_used; ++s) {
        const int64_t e = r.ids[t*n_used + s];
        for (int64_t j = 0; j < m; ++j) for (int64_t i = 0; i < k; ++i) {
            dh[t*k + i] += (double) c[(t*n_used + s)*m + j] * (double) w_deq[(e*m + j)*k + i];
        }
    }
    // A [k, r] (ggml: ne0 = k): (A @ x)[q] = sum_i A[q*k + i] x[i]; B [r, k]: (B @ u)[i] = sum_q B[i*r + q] u[q]
    std::vector<double> ax(r_lora*n_tok, 0.0), btdh(r_lora*n_tok, 0.0), dA(k*r_lora, 0.0), dB(r_lora*k, 0.0), dx(k*n_tok, 0.0);
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t q = 0; q < r_lora; ++q) {
            for (int64_t i = 0; i < k; ++i) { ax[t*r_lora + q] += (double) A[q*k + i]*x[t*k + i]; btdh[t*r_lora + q] += (double) B[i*r_lora + q]*dh[t*k + i]; }
        }
        for (int64_t i = 0; i < k; ++i) {
            for (int64_t q = 0; q < r_lora; ++q) {
                dB[i*r_lora + q] += dh[t*k + i]*ax[t*r_lora + q];
                dA[q*k + i]      += btdh[t*r_lora + q]*x[t*k + i];
                dx[t*k + i]      += (double) A[q*k + i]*btdh[t*r_lora + q];
            }
            dx[t*k + i] += dh[t*k + i];
        }
    }
    const double eA = nmse(get_f32(ggml_graph_get_grad(gb, tA)), dA);
    const double eB = nmse(get_f32(ggml_graph_get_grad(gb, tB)), dB);
    const double eX = nmse(get_f32(ggml_graph_get_grad(gb, X)), dx);
    CHECK(eA < 1e-10 && eB < 1e-10 && eX < 1e-10, "%s lora moe: nmse dA %.2e dB %.2e dx %.2e", ggml_type_name(tw), eA, eB, eX);
    printf("  lora moe %-6s: nmse dA %.2e dB %.2e dx %.2e\n", ggml_type_name(tw), eA, eB, eX);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}


// ---------------------------------------------------------------------------------------------------------------------
// every other backend that advertises the op: against the CPU result (bound GPU_NMSE_MAX, F32 accumulation order differs)
// and two runs bit-identical (determinism, the kernels use no atomics)

static const double GPU_NMSE_MAX = 1e-9;

static std::vector<float> run_op_on(ggml_backend_t be, ggml_type tw, ggml_type tg, int64_t k, int64_t m, int64_t n_b_used, const routing & r,
        const std::vector<float> & w, const std::vector<float> & grad, bool * supported) {
    ggml_init_params ip = { 256*1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * W  = ggml_new_tensor_3d(ctx, tw, k, m, r.n_exp);
    ggml_tensor * G  = ggml_new_tensor_3d(ctx, tg, m, r.n_used, r.n_tok);
    ggml_tensor * I  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, r.n_used, r.n_tok);
    ggml_tensor * O  = ggml_mul_mat_id_back_x(ctx, W, G, I, n_b_used);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, O);
    *supported = ggml_backend_supports_op(be, O);
    std::vector<float> out;
    if (*supported) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        set_typed(W, w);
        set_typed(G, grad);
        ggml_backend_tensor_set(I, r.ids.data(), 0, ggml_nbytes(I));
        CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute on %s", ggml_backend_name(be));
        out = get_f32(O);
        ggml_backend_buffer_free(buf);
    }
    ggml_free(ctx);
    return out;
}

static void test_devices(std::mt19937 & g) {
    for (size_t d = 0; d < ggml_backend_dev_count(); ++d) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(d);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) { continue; }
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        if (!be) { continue; }
        int n_run = 0;
        double worst = 0;
        for (ggml_type tw : { GGML_TYPE_MXFP4, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
            for (int64_t n_b_used : { 4, 2, 1 }) {
                for (ggml_type tg : { GGML_TYPE_F32, GGML_TYPE_BF16 }) {
                    const int64_t k = 512, m = 40, n_exp = 6, n_used = 4, n_tok = 150;
                    routing r = make_routing(n_used, n_tok, n_exp, g);
                    const auto w = rnd(k*m*n_exp, g);
                    const auto grad = rnd(m*n_used*n_tok, g);
                    bool sup = false;
                    const auto a = run_op_on(be, tw, tg, k, m, n_b_used, r, w, grad, &sup);
                    if (!sup) { continue; }
                    bool sup2 = false;
                    const auto b = run_op_on(be, tw, tg, k, m, n_b_used, r, w, grad, &sup2);
                    const auto c = run_op(tw, tg, k, m, n_b_used, r, w, grad, 4, nullptr);
                    const double e = nmse(a, c);
                    worst = std::max(worst, e);
                    CHECK(e < GPU_NMSE_MAX, "%s %s grad %s n_b_used %lld: nmse vs CPU %.3e", ggml_backend_name(be), ggml_type_name(tw), ggml_type_name(tg), (long long) n_b_used, e);
                    CHECK(memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0, "%s %s: two runs differ", ggml_backend_name(be), ggml_type_name(tw));
                    ++n_run;
                }
            }
        }
        printf("  %s: %d cases, worst nmse vs CPU %.2e (bound %.0e), repeated runs bit-identical %s\n", ggml_backend_name(be), n_run, worst, GPU_NMSE_MAX, g_fail ? "(see failures)" : "yes");
        CHECK(n_run > 0, "%s advertises no case", ggml_backend_name(be));
        ggml_backend_free(be);
    }
}

int main() {
    const char * mu = getenv("TEST_MMID_BACKX_MUTATE");
    g_mutate = mu ? atoi(mu) : 0;
    ggml_backend_load_all();
    g_cpu = ggml_backend_cpu_init();
    std::mt19937 g(1234);

    printf("raw op vs double reference\n");
    for (ggml_type tw : { GGML_TYPE_MXFP4, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        test_op(tw, GGML_TYPE_F32, 4, g);
        test_op(tw, GGML_TYPE_F32, 2, g);
        test_op(tw, GGML_TYPE_F32, 1, g);
    }
    test_op(GGML_TYPE_MXFP4, GGML_TYPE_BF16, 1, g);
    test_op(GGML_TYPE_Q8_0, GGML_TYPE_F16, 2, g);

    printf("backward graph, new path vs old path\n");
    for (ggml_type tw : { GGML_TYPE_MXFP4, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        test_graph_vs_old(tw, 4, g);
        test_graph_vs_old(tw, 1, g);
    }

    printf("memory at V4-like shapes\n");
    test_memory();

    printf("tiny MoE, frozen quantized experts + LoRA\n");
    for (ggml_type tw : { GGML_TYPE_MXFP4, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        test_lora_moe(tw, g);
    }

    printf("other backends\n");
    test_devices(g);

    ggml_backend_free(g_cpu);
    if (g_fail) {
        fprintf(stderr, "%d FAILED\n", g_fail);
        return 1;
    }
    printf("OK\n");
    return 0;
}
