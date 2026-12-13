// Micro-benchmark for GGML_OP_LITTLEBIT_MUL_MAT against an F16 dense mul_mat of the same effective shape.
//
//   bench-littlebit <backend e.g. CUDA0|CPU> <lb|f16|lbid> <d_out> <d_in> <r> <n> <copies> <distinct 0|1> <reps> [threads]
//
// lbid times the expert-stack op (GGML_OP_LITTLEBIT_MUL_MAT_ID): n is the token count, LB_BENCH_EXPERTS (default 32) experts,
// LB_BENCH_USED (default 8) slots per token, ids spread over distinct experts round-robin with a per-token shift; the reported
// time is per op, so a decode step of a Granite layer is three of these at n = 1. GB/s and "weights" count the factors of the
// LB_BENCH_USED experts one token streams (n_used per token), not the whole stack that is allocated; for n > 1 it is a lower bound.
//
// One graph holds `copies` independent ops (own output each). distinct = 1 gives every op its own weights,
// so the working set exceeds the L2 cache (cold, DRAM-bound); distinct = 0 shares one set of weights (warm,
// L2-resident). Time is wall clock for the whole graph divided by `copies`. Weights hold random bytes.
// GB/s counts the weight bytes plus the activation and output bytes of one op.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

typedef void (*set_threads_t)(ggml_backend_t, int);

static void fill_random(ggml_tensor * t, std::mt19937 & rng) {
    std::vector<uint8_t> buf(ggml_nbytes(t));
    for (size_t i = 0; i + 4 <= buf.size(); i += 4) {
        const uint32_t w = rng();
        memcpy(&buf[i], &w, 4);
    }
    if (t->type == GGML_TYPE_F16) {   // keep F16 finite and small: random mantissa, exponent in [-2, 2]
        uint16_t * p = (uint16_t *) buf.data();
        for (size_t i = 0; i < buf.size() / 2; ++i) {
            p[i] = (uint16_t) ((p[i] & 0x83FFu) | (uint16_t) ((13 + (p[i] >> 10) % 5) << 10));
        }
    } else if (t->type == GGML_TYPE_F32) {
        float * p = (float *) buf.data();
        for (size_t i = 0; i < buf.size() / 4; ++i) {
            p[i] = (float) ((int) (rng() % 2001) - 1000) / 1000.0f;
        }
    }
    ggml_backend_tensor_set(t, buf.data(), 0, buf.size());
}

int main(int argc, char ** argv) {
    if (argc < 10) {
        fprintf(stderr, "usage: %s backend lb|f16 d_out d_in r n copies distinct reps [threads]\n", argv[0]);
        return 2;
    }
    ggml_backend_load_all();
    const std::string bname = argv[1];
    const std::string mode = argv[2];
    const bool is_res_fused   = (mode == "lbres" || mode == "lbidres");
    const bool is_res_unfused = (mode == "lbres_unfused" || mode == "lbidres_unfused");
    const bool is_res         = is_res_fused || is_res_unfused;
    const bool is_id = (mode == "lbid" || mode == "lbidres" || mode == "lbidres_unfused");
    const bool is_lb = (mode == "lb" || mode == "lbres" || mode == "lbres_unfused" || is_id);
    const int64_t n_exp = getenv("LB_BENCH_EXPERTS") ? atoll(getenv("LB_BENCH_EXPERTS")) : 32;
    const int64_t n_used = getenv("LB_BENCH_USED") ? atoll(getenv("LB_BENCH_USED")) : 8;
    const int64_t d_out = atoll(argv[3]), d_in = atoll(argv[4]), r = atoll(argv[5]), n = atoll(argv[6]);
    const int copies = atoi(argv[7]);
    const bool distinct = atoi(argv[8]) != 0;
    const int reps = atoi(argv[9]);
    const int64_t rb = (r + 7) / 8;
    // LB_BENCH_ACT_BITS = 8 | 6 | 4 times the integer-activation path (R1); default 16 = the float path
    const int act_bits = getenv("LB_BENCH_ACT_BITS") ? atoi(getenv("LB_BENCH_ACT_BITS")) : 16;

    ggml_backend_dev_t dev = ggml_backend_dev_by_name(bname.c_str());
    if (!dev) { fprintf(stderr, "no backend %s\n", bname.c_str()); return 2; }
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    if (argc > 10) {
        auto fn = (set_threads_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_set_n_threads");
        if (fn) fn(be, atoi(argv[10]));
    }

    const int nsets = distinct ? copies : 1;
    const size_t nt = (size_t) (copies * 8 + nsets * 12 + 32);
    ggml_init_params ip = { ggml_tensor_overhead() * nt + ggml_graph_overhead_custom(copies * 16 + 64, false) + 4096, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, copies * 16 + 64, false);

    struct W { ggml_tensor *u, *v, *h, *g, *l, *ur, *vr, *hr, *gr, *lr, *w; };
    std::vector<W> ws(nsets);
    for (auto & w : ws) {
        w = {};
        if (is_lb) {
            if (is_id) {
                w.u = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, rb, d_out, n_exp);
                w.v = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, rb, d_in, n_exp);
                w.h = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d_out, n_exp);
                w.g = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d_in, n_exp);
                w.l = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, r, n_exp);
                if (is_res) {
                    w.ur = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, rb, d_out, n_exp);
                    w.vr = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, rb, d_in, n_exp);
                    w.hr = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d_out, n_exp);
                    w.gr = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d_in, n_exp);
                    w.lr = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, r, n_exp);
                }
            } else {
                w.u = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, rb, d_out);
                w.v = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, rb, d_in);
                w.h = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, d_out);
                w.g = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, d_in);
                w.l = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, r);
                if (is_res) {
                    w.ur = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, rb, d_out);
                    w.vr = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, rb, d_in);
                    w.hr = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, d_out);
                    w.gr = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, d_in);
                    w.lr = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, r);
                }
            }
        } else {
            w.w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d_in, d_out);
        }
    }
    ggml_tensor * x = is_id ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_in, 1, n) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, n);
    ggml_tensor * ids = is_id ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n) : nullptr;
    for (int c = 0; c < copies; ++c) {
        const W & w = ws[distinct ? c : 0];
        ggml_tensor * y = nullptr;
        if (is_res_fused) {
            y = is_id ? ggml_littlebit_mul_mat_id_res(ctx, w.u, x, w.v, w.h, w.g, w.l, ids, w.ur, w.vr, w.hr, w.gr, w.lr)
                      : ggml_littlebit_mul_mat_res(ctx, w.u, x, w.v, w.h, w.g, w.l, w.ur, w.vr, w.hr, w.gr, w.lr);
        } else if (is_res_unfused) {
            ggml_tensor * y0 = is_id ? ggml_littlebit_mul_mat_id(ctx, w.u, x, w.v, w.h, w.g, w.l, ids)
                                     : ggml_littlebit_mul_mat(ctx, w.u, x, w.v, w.h, w.g, w.l);
            ggml_tensor * y1 = is_id ? ggml_littlebit_mul_mat_id(ctx, w.ur, x, w.vr, w.hr, w.gr, w.lr, ids)
                                     : ggml_littlebit_mul_mat(ctx, w.ur, x, w.vr, w.hr, w.gr, w.lr);
            y = ggml_add(ctx, y0, y1);
        } else {
            y = is_id ? ggml_littlebit_mul_mat_id(ctx, w.u, x, w.v, w.h, w.g, w.l, ids)
              : is_lb ? ggml_littlebit_mul_mat(ctx, w.u, x, w.v, w.h, w.g, w.l) : ggml_mul_mat(ctx, w.w, x);
        }
        if (is_lb && !is_res && act_bits < 16) ggml_littlebit_set_act_bits(y, act_bits);
        ggml_build_forward_expand(gf, y);
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) { fprintf(stderr, "alloc failed\n"); return 3; }
    std::mt19937 rng(1234);
    fill_random(x, rng);
    if (is_id) {
        std::vector<int32_t> iv((size_t) (n_used * n));
        for (int64_t t = 0; t < n; ++t) {
            for (int64_t s = 0; s < n_used; ++s) iv[(size_t) (t * n_used + s)] = (int32_t) ((s * 3 + t * 5) % n_exp);
        }
        ggml_backend_tensor_set(ids, iv.data(), 0, iv.size() * sizeof(int32_t));
    }
    for (auto & w : ws) {
        for (ggml_tensor * t : {w.u, w.v, w.h, w.g, w.l, w.ur, w.vr, w.hr, w.gr, w.lr, w.w}) {
            if (t) fill_random(t, rng);
        }
    }

    ggml_backend_graph_compute(be, gf);
    ggml_backend_synchronize(be);
    // Determinism: the first op's output must be bit-identical on every repetition.
    ggml_tensor * out0 = ggml_graph_node(gf, 0);
    std::vector<uint8_t> first(ggml_nbytes(out0)), again(ggml_nbytes(out0));
    ggml_backend_tensor_get(out0, first.data(), 0, first.size());
    bool deterministic = true;
    double best = 1e30, sum = 0;
    for (int i = 0; i < reps; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(be, gf);
        ggml_backend_synchronize(be);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / copies;
        best = std::min(best, ms);
        sum += ms;
        ggml_backend_tensor_get(out0, again.data(), 0, again.size());
        deterministic = deterministic && memcmp(first.data(), again.data(), first.size()) == 0;
    }
    const double path_mult = is_res ? 2.0 : 1.0;
    const double wbytes = path_mult * (is_id ? (double) n_used * (rb * d_out + rb * d_in + 2 * (d_out + d_in + r)) : is_lb ? (double) (rb * d_out + rb * d_in + 2 * (d_out + d_in + r)) : (double) d_in * d_out * 2);
    const double abytes = (double) (d_in + d_out) * n * 4;
    if (act_bits < 16) printf("act_bits=%d ", act_bits);
    printf("%s %s d_out=%lld d_in=%lld r=%lld n=%lld %s: mean %.4f ms, best %.4f ms, %.1f GB/s (best), weights %.3f MB, bit-identical across reps: %s\n",
           bname.c_str(), argv[2], (long long) d_out, (long long) d_in, (long long) r, (long long) n, distinct ? "cold" : "warm",
           sum / reps, best, (wbytes + abytes) / (best * 1e-3) / 1e9, wbytes / 1e6, deterministic ? "yes" : "NO");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(be);
    return 0;
}
