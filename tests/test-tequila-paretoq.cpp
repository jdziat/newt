// Native C++ verification of Tequila (ICLR 2026) Trapping-Free Ternary Quantization,
// TQ1_58 5-trit/byte codec, Ternary Dual-SVID, ParetoQ Multi-Bit Unified QAT,
// Hybrid Per-Layer Precision Policy Solver, and GGML autodiff finite-difference parity.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include "../src/llama-tequila.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        g_fail++; \
    } \
} while (0)

// Run a ggml forward graph and read back a single output tensor.
static std::vector<float> run_fwd_only(
        ggml_backend_t be,
        ggml_context * ctx,
        ggml_tensor * out,
        const std::vector<std::pair<ggml_tensor *, std::vector<float>>> & inputs) {
    for (const auto & kv : inputs) {
        ggml_set_input(kv.first);
    }
    ggml_set_output(out);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 2048, false);
    ggml_build_forward_expand(gf, out);

    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    std::vector<ggml_backend_t> bks = { be };
    if (!ggml_backend_is_cpu(be)) bks.push_back(cpu);
    ggml_backend_sched_t sched = ggml_backend_sched_new(bks.data(), nullptr, (int) bks.size(), 2048, false, false);
    bool ok = ggml_backend_sched_alloc_graph(sched, gf);
    CHECK(ok, "run_fwd_only: sched_alloc_graph failed");
    std::vector<float> res((size_t) ggml_nelements(out), 0.0f);
    if (ok) {
        for (const auto & kv : inputs) {
            ggml_backend_tensor_set(kv.first, kv.second.data(), 0, kv.second.size() * sizeof(float));
        }
        ggml_status st = ggml_backend_sched_graph_compute(sched, gf);
        CHECK(st == GGML_STATUS_SUCCESS, "run_fwd_only: graph_compute failed");
        ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
    }
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    return res;
}

// Run forward + backward graph for one or more parameter tensors and return scalar loss + gradients.
static void run_fwd_bwd_multi(
        ggml_backend_t be,
        ggml_context * ctx,
        const std::vector<ggml_tensor *> & params,
        ggml_tensor * loss,
        const std::vector<std::pair<ggml_tensor *, std::vector<float>>> & inputs,
        float & loss_val,
        std::vector<std::vector<float>> & grads_out) {
    for (ggml_tensor * p : params) {
        ggml_set_param(p);
    }
    for (const auto & kv : inputs) {
        ggml_set_input(kv.first);
    }
    ggml_set_loss(loss);
    ggml_set_output(loss);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, true);
    ggml_build_forward_expand(gf, loss);
    ggml_cgraph * gb = ggml_graph_dup(ctx, gf, /*force_grads=*/false);
    ggml_build_backward_expand(ctx, gb, nullptr, GGML_TYPE_F32, nullptr);

    ggml_tensor * lg = ggml_graph_get_grad(gb, loss);
    if (lg) ggml_set_input(lg);

    std::vector<ggml_tensor *> grad_tensors(params.size(), nullptr);
    for (size_t i = 0; i < params.size(); ++i) {
        grad_tensors[i] = ggml_graph_get_grad(gb, params[i]);
        CHECK(grad_tensors[i] != nullptr, "grad tensor is null for param %zu (%s)", i, params[i]->name);
        if (grad_tensors[i]) ggml_set_output(grad_tensors[i]);
    }

    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    std::vector<ggml_backend_t> bks = { be };
    if (!ggml_backend_is_cpu(be)) bks.push_back(cpu);
    ggml_backend_sched_t sched = ggml_backend_sched_new(bks.data(), nullptr, (int) bks.size(), 8192, false, true);
    bool ok = ggml_backend_sched_alloc_graph(sched, gb);
    CHECK(ok, "run_fwd_bwd_multi: sched_alloc_graph failed");
    grads_out.resize(params.size());
    if (ok) {
        ggml_graph_reset(gb);
        for (const auto & kv : inputs) {
            ggml_backend_tensor_set(kv.first, kv.second.data(), 0, kv.second.size() * sizeof(float));
        }
        float one = 1.0f;
        if (lg) ggml_backend_tensor_set(lg, &one, 0, sizeof(float));
        ggml_status st = ggml_backend_sched_graph_compute(sched, gb);
        CHECK(st == GGML_STATUS_SUCCESS, "run_fwd_bwd_multi: graph_compute failed");
        ggml_backend_tensor_get(loss, &loss_val, 0, sizeof(float));
        for (size_t i = 0; i < params.size(); ++i) {
            if (grad_tensors[i]) {
                grads_out[i].resize((size_t) ggml_nelements(params[i]));
                ggml_backend_tensor_get(grad_tensors[i], grads_out[i].data(), 0, grads_out[i].size() * sizeof(float));
            }
        }
    }
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
}

static ggml_context * make_graph_ctx() {
    const size_t mem = 8192 * ggml_tensor_overhead()
                     + 2 * ggml_graph_overhead_custom(4096, true)
                     + 65536;
    return ggml_init({ mem, nullptr, true });
}

// =================================================================================================
// [1] Packed 5-trit/byte TQ1_58 codec: exhaustive 3^5 = 243 bijection + arbitrary lengths + matvec
// =================================================================================================
static void test_tq158_pack_unpack() {
    printf("[1] TQ1_58 5-trit/byte pack/unpack (all 3^5=243 combos + arbitrary lengths)\n");

    // 1a. Exhaustive bijection over all 243 combinations of 5 trits in {-1, 0, +1}
    std::vector<int> seen_bytes(243, 0);
    for (int t0 = -1; t0 <= 1; ++t0)
    for (int t1 = -1; t1 <= 1; ++t1)
    for (int t2 = -1; t2 <= 1; ++t2)
    for (int t3 = -1; t3 <= 1; ++t3)
    for (int t4 = -1; t4 <= 1; ++t4) {
        const int8_t in[5] = { (int8_t) t0, (int8_t) t1, (int8_t) t2, (int8_t) t3, (int8_t) t4 };
        const std::vector<uint8_t> packed = llama_tequila_pack_trits(in, 5);
        CHECK(packed.size() == 1, "expected 1 byte for 5 trits, got %zu", packed.size());
        CHECK(packed[0] < 243u, "packed byte %u >= 243", (unsigned) packed[0]);
        if (packed[0] < 243u) seen_bytes[packed[0]]++;
        const std::vector<int8_t> out = llama_tequila_unpack_trits(packed.data(), packed.size(), 5);
        CHECK(out.size() == 5, "unpacked size != 5");
        for (int k = 0; k < 5; ++k) {
            CHECK(out[(size_t) k] == in[k], "mismatch at k=%d: got %d expected %d", k, (int) out[(size_t) k], (int) in[k]);
        }
    }
    for (int b = 0; b < 243; ++b) {
        CHECK(seen_bytes[b] == 1, "byte %d seen %d times (expected 1)", b, seen_bytes[b]);
    }

    // 1b. Arbitrary lengths including non-multiples of 5
    std::mt19937 rng(1234);
    std::uniform_int_distribution<int> td(-1, 1);
    const size_t lengths[] = { 0, 1, 2, 3, 4, 5, 6, 7, 13, 64, 100, 1003 };
    for (size_t n : lengths) {
        std::vector<int8_t> trits(n);
        for (size_t i = 0; i < n; ++i) trits[i] = (int8_t) td(rng);
        const std::vector<uint8_t> packed = llama_tequila_pack_trits(trits.data(), n);
        CHECK(packed.size() == (n + 4u) / 5u, "len=%zu packed bytes %zu != %zu", n, packed.size(), (n + 4u) / 5u);
        if (n > 0 && n % 5 == 0) {
            const double bpw = 8.0 * (double) packed.size() / (double) n;
            CHECK(std::fabs(bpw - 1.6) < 1e-12, "expected exact 1.60 bpw, got %.6f", bpw);
        }
        const std::vector<int8_t> unpacked = llama_tequila_unpack_trits(packed.data(), packed.size(), n);
        CHECK(unpacked == trits, "lossless round-trip failed for n=%zu", n);
    }

    // 1c. Corrupt byte >= 243 must throw
    bool threw = false;
    try {
        const uint8_t bad[1] = { 243u };
        (void) llama_tequila_unpack_trits(bad, 1, 5);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    CHECK(threw, "unpack_trits did not throw on corrupt byte 243");
    printf("  243/243 bijection + 12 arbitrary lengths + 1.60 bpw exact OK\n");
}

// =================================================================================================
// [2] ParetoQ Multi-Bit Unified Quantizer: monotonic MSE across 1 -> 1.58 -> 2 -> 3 -> 4 bits
// =================================================================================================
static void test_paretoq_monotonic_mse(ggml_backend_t be, const char * bname) {
    printf("[2] ParetoQ monotonic MSE (1/1.58/2/3/4-bit) & ggml forward/backward (%s)\n", bname);
    const int64_t d_out = 32, d_in = 64, n_tok = 8;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> W((size_t) (d_out * d_in));
    std::vector<float> X((size_t) (d_in * n_tok));
    for (float & v : W) v = nd(rng);
    for (float & v : X) v = nd(rng);

    const llama_paretoq_mode modes[5] = {
        PARETOQ_1BIT, PARETOQ_1_58BIT, PARETOQ_2BIT, PARETOQ_3BIT, PARETOQ_4BIT
    };
    double mses[5] = { 0.0 };
    for (int m = 0; m < 5; ++m) {
        const auto res = llama_paretoq_quantize_host(W.data(), d_out, d_in, modes[m], false, 2);
        mses[m] = res.mse;

        // Verify ggml graph forward matches host quantized matmul & backward produces finite gradients
        ggml_context * ctx = make_graph_ctx();
        ggml_tensor * tw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, d_out); ggml_set_name(tw, "w");
        ggml_tensor * ta = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, d_out);    ggml_set_name(ta, "alpha");
        ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, n_tok); ggml_set_input(tx);
        llama_paretoq_cfg cfg;
        cfg.mode = modes[m];
        cfg.asymmetric = false;
        cfg.tequila_lambda = 0.0f; // pure quantization parity check
        cfg.use_ste = true;
        cfg.exact_f32 = true;
        ggml_tensor * ty = llama_paretoq_linear(ctx, tw, ta, tx, cfg);
        const auto y_ggml = run_fwd_only(be, ctx, ty, { { tw, W }, { ta, res.scales }, { tx, X } });
        ggml_free(ctx);

        double max_diff = 0.0;
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t r = 0; r < d_out; ++r) {
                double ref = 0.0;
                for (int64_t c = 0; c < d_in; ++c) {
                    ref += (double) res.w_hat[(size_t) (r * d_in + c)] * (double) X[(size_t) (t * d_in + c)];
                }
                max_diff = std::max(max_diff, std::fabs((double) y_ggml[(size_t) (t * d_out + r)] - ref));
            }
        }
        CHECK(max_diff < 2e-3, "[%s] ParetoQ %s ggml forward mismatch: max_diff=%.4g",
              bname, llama_paretoq_mode_name(modes[m]), max_diff);

        // Verify backward w.r.t. BOTH w and learnable alpha
        ggml_context * bctx = make_graph_ctx();
        ggml_tensor * bw = ggml_new_tensor_2d(bctx, GGML_TYPE_F32, d_in, d_out); ggml_set_name(bw, "w");
        ggml_tensor * ba = ggml_new_tensor_2d(bctx, GGML_TYPE_F32, 1, d_out);    ggml_set_name(ba, "alpha");
        ggml_tensor * bx = ggml_new_tensor_2d(bctx, GGML_TYPE_F32, d_in, n_tok); ggml_set_input(bx);
        ggml_tensor * by = llama_paretoq_linear(bctx, bw, ba, bx, cfg);
        ggml_tensor * loss = ggml_scale(bctx, ggml_sum(bctx, ggml_sqr(bctx, by)), 1.0f / (float) ggml_nelements(by));
        float lv = 0.0f;
        std::vector<std::vector<float>> grads;
        run_fwd_bwd_multi(be, bctx, { bw, ba }, loss, { { bw, W }, { ba, res.scales }, { bx, X } }, lv, grads);
        ggml_free(bctx);
        double gn_w = 0.0, gn_a = 0.0;
        for (float v : grads[0]) { CHECK(std::isfinite(v), "non-finite grad w"); gn_w += (double) v * (double) v; }
        for (float v : grads[1]) { CHECK(std::isfinite(v), "non-finite grad alpha"); gn_a += (double) v * (double) v; }
        CHECK(gn_w > 1e-8, "[%s] ParetoQ %s zero grad w", bname, llama_paretoq_mode_name(modes[m]));
        CHECK(gn_a > 1e-8, "[%s] ParetoQ %s zero grad alpha", bname, llama_paretoq_mode_name(modes[m]));
    }
    for (int m = 0; m < 4; ++m) {
        CHECK(mses[m] > mses[m + 1], "ParetoQ MSE not strictly decreasing: %s (%.5f) <= %s (%.5f)",
              llama_paretoq_mode_name(modes[m]), mses[m],
              llama_paretoq_mode_name(modes[m + 1]), mses[m + 1]);
    }

    // Asymmetric 2/3/4-bit on shifted weights W + 1.5
    std::vector<float> W_shift(W.size());
    for (size_t i = 0; i < W.size(); ++i) W_shift[i] = W[i] + 1.5f;
    const auto a2 = llama_paretoq_quantize_host(W_shift.data(), d_out, d_in, PARETOQ_2BIT, true, 2);
    const auto a3 = llama_paretoq_quantize_host(W_shift.data(), d_out, d_in, PARETOQ_3BIT, true, 2);
    const auto a4 = llama_paretoq_quantize_host(W_shift.data(), d_out, d_in, PARETOQ_4BIT, true, 2);
    const auto s2 = llama_paretoq_quantize_host(W_shift.data(), d_out, d_in, PARETOQ_2BIT, false, 2);
    CHECK(a2.mse > a3.mse && a3.mse > a4.mse, "Asymmetric ParetoQ MSE not monotonic: %.5f, %.5f, %.5f", a2.mse, a3.mse, a4.mse);
    CHECK(a2.mse < s2.mse, "Asymmetric 2-bit (%.5f) should beat symmetric 2-bit (%.5f) on shifted weights", a2.mse, s2.mse);

    printf("  [%s] MSEs: 1b=%.4f > 1.58b=%.4f > 2b=%.4f > 3b=%.4f > 4b=%.4f (asym2=%.4f < sym2=%.4f) OK\n",
           bname, mses[0], mses[1], mses[2], mses[3], mses[4], a2.mse, s2.mse);
}

// =================================================================================================
// [3] Hybrid Per-Layer Precision Policy Solver (exact byte budget + sensitive edge layers)
// =================================================================================================
static void test_hybrid_layer_plan() {
    printf("[3] Hybrid Per-Layer Precision Policy Solver (exact byte budget + edge layers)\n");

    // 3a. 16-layer model with sensitive edge layers [0, 1, 14, 15]
    const size_t L = 16;
    std::vector<double> sens(L, 1.0), params(L, 1.0e8);
    for (size_t i = 0; i < L; ++i) {
        if (i < 2 || i >= L - 2) sens[i] = 10.0;
        else sens[i] = 1.0 + 0.01 * (double) i;
    }
    llama_hybrid_plan_opts opts;
    opts.target_avg_bpw = 2.0;
    const auto plan = llama_paretoq_hybrid_plan(sens, params, opts);

    CHECK(plan.achieved_bytes <= plan.budget_bytes + 1e-6,
          "budget exceeded: achieved=%.2f > budget=%.2f", plan.achieved_bytes, plan.budget_bytes);
    CHECK(plan.achieved_bytes >= plan.budget_bytes * 0.95,
          "under-utilized budget: achieved=%.2f vs budget=%.2f", plan.achieved_bytes, plan.budget_bytes);
    CHECK(plan.achieved_avg_bpw <= 2.0 + 1e-6, "achieved_avg_bpw %.4f > 2.0", plan.achieved_avg_bpw);

    for (size_t e : { (size_t) 0, (size_t) 1, L - 2, L - 1 }) {
        CHECK(plan.tier_ids[e] == HYBRID_TIER_Q4K_NVFP4,
              "edge layer %zu assigned to %s instead of q4_k_nvfp4", e, plan.tier_names[e].c_str());
    }
    for (size_t i = 2; i < L - 2; ++i) {
        CHECK(plan.layer_bpw[i] < plan.layer_bpw[0],
              "middle layer %zu bpw %.2f not < edge layer bpw %.2f", i, plan.layer_bpw[i], plan.layer_bpw[0]);
    }

    // 3b. Target total GB (Model C 96B-param heterogeneous 32-layer MoE under 24.0 GB exact budget)
    const size_t L2 = 32;
    std::vector<double> sens2(L2), params2(L2);
    for (size_t i = 0; i < L2; ++i) {
        const bool is_edge = (i < 2 || i >= L2 - 2);
        sens2[i]   = is_edge ? 12.0 : (1.0 + 0.05 * (double) (i % 5));
        params2[i] = is_edge ? 2.5e9 : 3.0e9;
    }
    llama_hybrid_plan_opts opts2;
    opts2.target_total_gb = 24.0;
    const auto plan2 = llama_paretoq_hybrid_plan(sens2, params2, opts2);
    CHECK(plan2.achieved_gb <= 24.0 + 1e-6, "Model C GB exceeded: %.4f > 24.0", plan2.achieved_gb);
    CHECK(plan2.achieved_gb >= 23.0, "Model C GB under-utilized: %.4f / 24.0", plan2.achieved_gb);
    for (size_t e : { (size_t) 0, (size_t) 1, L2 - 2, L2 - 1 }) {
        CHECK(plan2.tier_ids[e] == HYBRID_TIER_Q4K_NVFP4,
              "Model C edge layer %zu got %s instead of q4_k_nvfp4", e, plan2.tier_names[e].c_str());
    }

    // 3c. Infeasible budget throws
    bool threw = false;
    try {
        llama_hybrid_plan_opts bad;
        bad.target_avg_bpw = 0.5;
        (void) llama_paretoq_hybrid_plan(sens, params, bad);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    CHECK(threw, "hybrid planner did not throw on infeasible budget 0.5 bpw");

    printf("  16L avg_bpw=%.4f/2.0000 (edge=q4_k_nvfp4), 32L ModelC=%.3f/24.000 GB OK\n",
           plan.achieved_avg_bpw, plan2.achieved_gb);
}

// =================================================================================================
// [4] Tequila Deadzone Escape vs Standard Ternary Stagnation + Dynamic Bias Export + Dual-SVID
// =================================================================================================
static void test_tequila_deadzone_escape(ggml_backend_t be, const char * bname) {
    printf("[4] Tequila deadzone escape vs standard ternary stagnation + Dual-SVID (%s)\n", bname);

    const int64_t d_in = 16, d_out = 8, n_tok = 32;
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> W_star((size_t) (d_out * d_in));
    std::vector<float> W_init((size_t) (d_out * d_in));
    for (int64_t r = 0; r < d_out; ++r) {
        for (int64_t c = 0; c < d_in; ++c) {
            const float s = (nd(rng) >= 0.0f) ? 1.0f : -1.0f;
            W_star[(size_t) (r * d_in + c)] = s;
            if (c < 4) {
                // 25% active anchors so AbsMean alpha ~ 0.515, delta ~ 0.2575
                W_init[(size_t) (r * d_in + c)] = 2.0f * s;
            } else {
                // 75% deeply trapped inside deadzone |w| = 0.02 << delta
                W_init[(size_t) (r * d_in + c)] = ((c % 2 == 0) ? 0.02f : -0.02f);
            }
        }
    }

    std::vector<float> X((size_t) (d_in * n_tok));
    for (float & v : X) v = nd(rng);
    std::vector<float> Y_tgt((size_t) (d_out * n_tok), 0.0f);
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t r = 0; r < d_out; ++r) {
            double acc = 0.0;
            for (int64_t c = 0; c < d_in; ++c) {
                acc += (double) W_star[(size_t) (r * d_in + c)] * (double) X[(size_t) (t * d_in + c)];
            }
            Y_tgt[(size_t) (t * d_out + r)] = (float) acc;
        }
    }

    auto train_run = [&](float lambda, bool bias_mode, int steps, float lr, std::vector<float> & w_final, double & dz_final) -> float {
        w_final = W_init;
        float last_loss = 0.0f;
        for (int st = 0; st < steps; ++st) {
            ggml_context * ctx = make_graph_ctx();
            ggml_tensor * tw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, d_out);  ggml_set_name(tw, "w");
            ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, n_tok);  ggml_set_input(tx);
            ggml_tensor * ty = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, n_tok); ggml_set_input(ty);

            llama_tequila_cfg cfg;
            cfg.lambda          = lambda;
            cfg.eps             = 1e-6f;
            cfg.per_row_scale   = true;
            cfg.bias_mode       = bias_mode;
            cfg.use_ste         = true;
            cfg.ste_in_deadzone = false;
            cfg.exact_f32       = true;

            ggml_tensor * pred = llama_tequila_ternary_linear(ctx, tw, tx, lambda, 1e-6f, &cfg);
            ggml_tensor * loss = llama_lb_mse(ctx, pred, ty);

            std::vector<std::vector<float>> grads;
            run_fwd_bwd_multi(be, ctx, { tw }, loss, { { tw, w_final }, { tx, X }, { ty, Y_tgt } }, last_loss, grads);
            ggml_free(ctx);

            for (size_t i = 0; i < w_final.size(); ++i) {
                w_final[i] -= lr * grads[0][i];
            }
        }
        const auto exp = llama_tequila_export_ternary(w_final.data(), d_out, d_in, lambda, 1e-6f, true);
        dz_final = exp.deadzone_frac;
        return last_loss;
    };

    std::vector<float> w_std, w_teq;
    double dz_std = 1.0, dz_teq = 1.0;
    const float loss_std = train_run(0.0f, false, 100, 0.15f, w_std, dz_std);
    const float loss_teq = train_run(0.5f, false, 100, 0.15f, w_teq, dz_teq);

    CHECK(dz_std >= 0.65, "[%s] expected standard ternary deadzone stagnation >= 0.65, got %.3f", bname, dz_std);
    CHECK(dz_teq < 0.35 && dz_teq < 0.55 * dz_std,
          "[%s] expected Tequila deadzone escape (< 0.35 and < 55%% of std %.3f), got %.3f", bname, dz_std, dz_teq);
    CHECK(loss_teq < loss_std * 0.35f, "[%s] expected Tequila loss (%.4f) << standard ternary loss (%.4f)",
          bname, loss_teq, loss_std);

    // 4b. Verify bias_mode forward matches exported TQ1_58 matvec with folded b_dead_row
    const float lam_bias = 0.25f;
    const auto exp_bias = llama_tequila_export_ternary(W_init.data(), d_out, d_in, lam_bias, 1e-6f, true);
    {
        ggml_context * ctx = make_graph_ctx();
        ggml_tensor * tw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, d_out); ggml_set_input(tw);
        ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, n_tok); ggml_set_input(tx);
        llama_tequila_cfg cfg;
        cfg.lambda = lam_bias; cfg.bias_mode = true; cfg.exact_f32 = true;
        ggml_tensor * pred = llama_tequila_ternary_linear(ctx, tw, tx, lam_bias, 1e-6f, &cfg);
        const auto y_graph = run_fwd_only(be, ctx, pred, { { tw, W_init }, { tx, X } });
        ggml_free(ctx);

        double max_diff = 0.0;
        std::vector<float> y_col((size_t) d_out);
        for (int64_t t = 0; t < n_tok; ++t) {
            llama_tequila_tq158_matvec(exp_bias, X.data() + t * d_in, y_col.data(), /*include_dead_bias=*/true);
            for (int64_t r = 0; r < d_out; ++r) {
                max_diff = std::max(max_diff, std::fabs((double) y_graph[(size_t) (t * d_out + r)] - (double) y_col[(size_t) r]));
            }
        }
        CHECK(max_diff < 1e-4, "[%s] TQ1_58 folded bias_mode mismatch: max_diff=%.4g", bname, max_diff);
    }

    // 4c. Ternary Dual-SVID factorized mode forward + backward
    {
        const int64_t r_rank = 4;
        std::vector<float> vu((size_t) (d_out * r_rank)), vv((size_t) (d_in * r_rank));
        std::vector<float> vh((size_t) d_out, 1.0f), vg((size_t) d_in, 1.0f), vl((size_t) r_rank, 1.0f);
        for (float & v : vu) v = nd(rng) * 0.5f;
        for (float & v : vv) v = nd(rng) * 0.5f;

        ggml_context * ctx = make_graph_ctx();
        llama_lb_path p;
        p.u = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, r_rank, d_out); ggml_set_name(p.u, "u");
        p.v = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, r_rank, d_in);  ggml_set_name(p.v, "v");
        p.h = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d_out);         ggml_set_name(p.h, "h");
        p.g = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d_in);          ggml_set_name(p.g, "g");
        p.l = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, r_rank);        ggml_set_name(p.l, "l");
        ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, n_tok);  ggml_set_input(tx);
        ggml_tensor * ty = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, n_tok); ggml_set_input(ty);

        llama_tequila_cfg tcfg;
        tcfg.lambda = 0.1f;
        tcfg.exact_f32 = true;
        ggml_tensor * pred = llama_tequila_dual_svid_linear(ctx, { p }, tx, tcfg);
        ggml_tensor * loss = llama_lb_mse(ctx, pred, ty);

        float lv = 0.0f;
        std::vector<std::vector<float>> grads;
        run_fwd_bwd_multi(be, ctx, { p.u, p.v, p.h, p.g, p.l }, loss,
                          { { p.u, vu }, { p.v, vv }, { p.h, vh }, { p.g, vg }, { p.l, vl }, { tx, X }, { ty, Y_tgt } },
                          lv, grads);
        ggml_free(ctx);

        CHECK(std::isfinite(lv) && lv > 0.0f, "[%s] Dual-SVID invalid loss %.4g", bname, lv);
        for (size_t pi = 0; pi < 5; ++pi) {
            double gn = 0.0;
            for (float v : grads[pi]) { CHECK(std::isfinite(v), "non-finite Dual-SVID grad"); gn += (double) v * (double) v; }
            CHECK(gn > 1e-10, "[%s] Dual-SVID param %zu has zero grad", bname, pi);
        }
    }

    printf("  [%s] std: loss=%.3f dz=%.2f -> tequila: loss=%.3f dz=%.2f (+ TQ1_58 bias export + Dual-SVID) OK\n",
           bname, loss_std, dz_std, loss_teq, dz_teq);
}

// =================================================================================================
// [5] GGML Graph Forward + Backward Finite-Difference Gradient Check
// =================================================================================================
static void test_ggml_finite_diff_grad_check(ggml_backend_t be, const char * bname) {
    printf("[5] GGML graph forward + backward finite-difference gradient check (%s)\n", bname);

    const int64_t d_in = 6, d_out = 4, n_tok = 5;
    // Carefully chosen interior weights well away from 0 and +-0.5*alpha so thresholds never flip under +-h
    // Row AbsMean alpha ~ (1.2 + 0.9 + 1.1 + 0.12 + 0.15 + 0.10) / 6 = 0.595 -> delta ~ 0.298
    const std::vector<float> W0 = {
         1.20f, -0.95f,  1.10f,  0.12f, -0.15f,  0.08f,
        -1.05f,  1.30f, -0.85f, -0.11f,  0.14f, -0.09f,
         0.92f,  1.15f, -1.25f,  0.13f, -0.10f,  0.12f,
        -1.18f, -0.88f,  1.02f, -0.14f,  0.09f, -0.11f,
    };
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> X((size_t) (d_in * n_tok)), Y_tgt((size_t) (d_out * n_tok));
    for (float & v : X) v = nd(rng);
    for (float & v : Y_tgt) v = nd(rng);

    auto eval_tequila = [&](const std::vector<float> & W, const llama_tequila_cfg & cfg,
                            float & loss_out, std::vector<float> * grad_out) {
        ggml_context * ctx = make_graph_ctx();
        ggml_tensor * tw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, d_out);  ggml_set_name(tw, "w");
        ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, n_tok);  ggml_set_input(tx);
        ggml_tensor * ty = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, n_tok); ggml_set_input(ty);
        ggml_tensor * pred = llama_tequila_ternary_linear(ctx, tw, tx, cfg.lambda, cfg.eps, &cfg);
        ggml_tensor * loss = llama_lb_mse(ctx, pred, ty);
        if (grad_out) {
            std::vector<std::vector<float>> grads;
            run_fwd_bwd_multi(be, ctx, { tw }, loss, { { tw, W }, { tx, X }, { ty, Y_tgt } }, loss_out, grads);
            *grad_out = grads[0];
        } else {
            const auto lv = run_fwd_only(be, ctx, loss, { { tw, W }, { tx, X }, { ty, Y_tgt } });
            loss_out = lv[0];
        }
        ggml_free(ctx);
    };

    const float h = 1e-3f;

    // 5a. Matrix reactivation mode (use_ste=false): exact finite-difference parity on ALL weights
    {
        llama_tequila_cfg cfg;
        cfg.lambda = 0.25f; cfg.bias_mode = false; cfg.use_ste = false; cfg.exact_f32 = true;
        float l0 = 0.0f; std::vector<float> g_auto;
        eval_tequila(W0, cfg, l0, &g_auto);
        double max_err = 0.0;
        for (size_t i = 0; i < W0.size(); ++i) {
            std::vector<float> wp = W0, wm = W0;
            wp[i] += h; wm[i] -= h;
            float lp = 0.0f, lm = 0.0f;
            eval_tequila(wp, cfg, lp, nullptr);
            eval_tequila(wm, cfg, lm, nullptr);
            const double fd = ((double) lp - (double) lm) / (2.0 * (double) h);
            max_err = std::max(max_err, std::fabs((double) g_auto[i] - fd));
        }
        CHECK(max_err < 5e-3, "[%s] Tequila matrix-mode FD grad check failed: max_err=%.4g", bname, max_err);
    }

    // 5b. Dynamic bias mode (use_ste=false): exact finite-difference parity on ALL weights
    {
        llama_tequila_cfg cfg;
        cfg.lambda = 0.25f; cfg.bias_mode = true; cfg.use_ste = false; cfg.exact_f32 = true;
        float l0 = 0.0f; std::vector<float> g_auto;
        eval_tequila(W0, cfg, l0, &g_auto);
        double max_err = 0.0;
        for (size_t i = 0; i < W0.size(); ++i) {
            std::vector<float> wp = W0, wm = W0;
            wp[i] += h; wm[i] -= h;
            float lp = 0.0f, lm = 0.0f;
            eval_tequila(wp, cfg, lp, nullptr);
            eval_tequila(wm, cfg, lm, nullptr);
            const double fd = ((double) lp - (double) lm) / (2.0 * (double) h);
            max_err = std::max(max_err, std::fabs((double) g_auto[i] - fd));
        }
        CHECK(max_err < 5e-3, "[%s] Tequila bias-mode FD grad check failed: max_err=%.4g", bname, max_err);
    }

    // 5c. STE mode: verify forward matches use_ste=false bit-for-bit, deadzone grads match FD,
    //     and active weight (grad_ste - grad_no_ste) matches exact analytical dL/dy @ x^T!
    {
        llama_tequila_cfg cfg_no_ste, cfg_ste;
        cfg_no_ste.lambda = 0.25f; cfg_no_ste.bias_mode = false; cfg_no_ste.use_ste = false; cfg_no_ste.exact_f32 = true;
        cfg_ste = cfg_no_ste; cfg_ste.use_ste = true; cfg_ste.ste_in_deadzone = false;

        float l_no = 0.0f, l_ste = 0.0f;
        std::vector<float> g_no, g_ste;
        eval_tequila(W0, cfg_no_ste, l_no, &g_no);
        eval_tequila(W0, cfg_ste, l_ste, &g_ste);
        CHECK(std::fabs(l_ste - l_no) < 1e-6f, "[%s] STE altered forward loss: %.6g vs %.6g", bname, l_ste, l_no);

        // Compute forward pred for exact dL/dy @ x^T
        ggml_context * ctx = make_graph_ctx();
        ggml_tensor * tw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, d_out); ggml_set_input(tw);
        ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, n_tok); ggml_set_input(tx);
        ggml_tensor * pred = llama_tequila_ternary_linear(ctx, tw, tx, cfg_ste.lambda, cfg_ste.eps, &cfg_ste);
        const auto y_pred = run_fwd_only(be, ctx, pred, { { tw, W0 }, { tx, X } });
        ggml_free(ctx);

        const double scale_mse = 2.0 / (double) (d_out * n_tok);
        double max_ste_err = 0.0, max_dz_err = 0.0;
        for (int64_t r = 0; r < d_out; ++r) {
            for (int64_t c = 0; c < d_in; ++c) {
                const size_t idx = (size_t) (r * d_in + c);
                const bool is_active = (c < 3); // cols 0..2 are active, cols 3..5 are deadzone
                double g_direct = 0.0;
                for (int64_t t = 0; t < n_tok; ++t) {
                    const double dy = scale_mse * ((double) y_pred[(size_t) (t * d_out + r)] - (double) Y_tgt[(size_t) (t * d_out + r)]);
                    g_direct += dy * (double) X[(size_t) (t * d_in + c)];
                }
                const double diff = (double) g_ste[idx] - (double) g_no[idx];
                if (is_active) {
                    max_ste_err = std::max(max_ste_err, std::fabs(diff - g_direct));
                } else {
                    max_dz_err = std::max(max_dz_err, std::fabs(diff));
                }
            }
        }
        CHECK(max_ste_err < 5e-4, "[%s] Active STE delta mismatch: %.4g", bname, max_ste_err);
        CHECK(max_dz_err  < 1e-6, "[%s] Deadzone STE delta non-zero: %.4g", bname, max_dz_err);
    }

    // 5d. ParetoQ 2-bit learnable per-row alpha finite-difference gradient check
    {
        const std::vector<float> A0 = { 0.72f, 0.81f, 0.68f, 0.77f };
        auto eval_pq = [&](const std::vector<float> & A, float & loss_out, std::vector<float> * grad_a) {
            ggml_context * ctx = make_graph_ctx();
            ggml_tensor * tw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, d_out);  ggml_set_input(tw);
            ggml_tensor * ta = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, d_out);     ggml_set_name(ta, "alpha");
            ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, n_tok);  ggml_set_input(tx);
            ggml_tensor * ty = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, n_tok); ggml_set_input(ty);
            llama_paretoq_cfg cfg;
            cfg.mode = PARETOQ_2BIT; cfg.asymmetric = false; cfg.use_ste = false; cfg.exact_f32 = true;
            ggml_tensor * pred = llama_paretoq_linear(ctx, tw, ta, tx, cfg);
            ggml_tensor * loss = llama_lb_mse(ctx, pred, ty);
            if (grad_a) {
                std::vector<std::vector<float>> grads;
                run_fwd_bwd_multi(be, ctx, { ta }, loss, { { tw, W0 }, { ta, A }, { tx, X }, { ty, Y_tgt } }, loss_out, grads);
                *grad_a = grads[0];
            } else {
                const auto lv = run_fwd_only(be, ctx, loss, { { tw, W0 }, { ta, A }, { tx, X }, { ty, Y_tgt } });
                loss_out = lv[0];
            }
            ggml_free(ctx);
        };
        float l0 = 0.0f; std::vector<float> ga;
        eval_pq(A0, l0, &ga);
        double max_err = 0.0;
        for (size_t r = 0; r < A0.size(); ++r) {
            std::vector<float> ap = A0, am = A0;
            ap[r] += h; am[r] -= h;
            float lp = 0.0f, lm = 0.0f;
            eval_pq(ap, lp, nullptr);
            eval_pq(am, lm, nullptr);
            const double fd = ((double) lp - (double) lm) / (2.0 * (double) h);
            max_err = std::max(max_err, std::fabs((double) ga[r] - fd));
        }
        CHECK(max_err < 5e-3, "[%s] ParetoQ alpha FD grad check failed: max_err=%.4g", bname, max_err);
    }

    printf("  [%s] Tequila matrix FD + bias FD + STE exact delta + ParetoQ alpha FD OK\n", bname);
}

int main() {
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 0);
    ggml_backend_load_all();

    // Pure-host algorithmic tests
    test_tq158_pack_unpack();
    test_hybrid_layer_plan();

    // Backend tests: CPU + any GPU present (or selected by LB_TEST_BACKEND)
    std::vector<std::pair<ggml_backend_t, std::string>> bes = {
        { ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr), "CPU" }
    };
    const char * env_dev = getenv("LB_TEST_BACKEND");
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU &&
            (!env_dev || strcmp(env_dev, ggml_backend_dev_name(d)) == 0)) {
            if (ggml_backend_t b = ggml_backend_dev_init(d, nullptr)) {
                bes.push_back({ b, ggml_backend_dev_name(d) });
            }
        }
    }

    for (auto & kv : bes) {
        test_paretoq_monotonic_mse(kv.first, kv.second.c_str());
        test_tequila_deadzone_escape(kv.first, kv.second.c_str());
        test_ggml_finite_diff_grad_check(kv.first, kv.second.c_str());
    }

    for (auto & kv : bes) {
        ggml_backend_free(kv.first);
    }

    if (g_fail) {
        printf("test-tequila-paretoq: %d FAILED\n", g_fail);
        return 1;
    }
    printf("test-tequila-paretoq: ALL OK\n");
    return 0;
}
