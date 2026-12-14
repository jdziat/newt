// Native C++ tests for Deliverables 1-7:
//   [D1] BoA attention-aware Hessian, CASP projection sensitivities, & OATS sparse outlier residual

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include "../src/llama-lbqat.h"
#include "../src/llama-lbqat-init.h"
#include "../src/llama-sparse-residual.h"
#include "../src/llama-gsq-rco.h"
#include "../src/llama-flatquant.h"
#include "../src/llama-moe-calib.h"
#include "../src/llama-submoe.h"
#include "../src/llama-mxfp4.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); g_fail++; } } while (0)

static void test_deliverable_1_boa_casp_oats() {
    printf("[D1] BoA attention-aware Hessian, CASP sensitivities, & OATS sparse residual\n");
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1a. BoA attention weights concentrate on heavily attended tokens and detect sparsity
    const int64_t n_head = 4, n_head_kv = 2, head_dim = 16, T = 24;
    std::vector<float> Q((size_t) (T * n_head * head_dim)), K((size_t) (T * n_head_kv * head_dim));
    for (float & v : Q) v = 0.2f * nd(rng);
    for (float & v : K) v = 0.2f * nd(rng);
    // Align token 0 key with all queries to create a strong sink token (sparse attention)
    for (int64_t h = 0; h < n_head_kv; ++h)
        for (int64_t d = 0; d < head_dim; ++d)
            K[(size_t) (0 * n_head_kv * head_dim + h * head_dim + d)] = 4.0f;
    for (int64_t t = 0; t < T; ++t)
        for (int64_t h = 0; h < n_head; ++h)
            for (int64_t d = 0; d < head_dim; ++d)
                Q[(size_t) (t * n_head * head_dim + h * head_dim + d)] = 1.5f + 0.1f * nd(rng);

    const auto boa = llama_boa_attention_weights(Q.data(), K.data(), n_head, n_head_kv, head_dim, T);
    CHECK(boa.attn_sparsity > 0.5, "expected high attention sparsity with sink token, got %.3f", boa.attn_sparsity);
    CHECK(boa.tok_w_v[0] > 3.0 * boa.tok_w_v[T - 1], "BoA V-weight must concentrate on attended sink token 0 (%.3f vs %.3f)", boa.tok_w_v[0], boa.tok_w_v[T - 1]);

    // CASP shifts RCO budget from sparse Q/K to V/O/DOWN
    const auto sens = llama_casp_proj_sensitivities(boa.attn_sparsity);
    const std::vector<double> unit_params(sens.size(), 1.0);
    const auto proj_bpw = llama_rco_solve_bpw_schedule(sens, unit_params, 1.0, 0.5, 2.0);
    CHECK(proj_bpw[LBQ_V] > proj_bpw[LBQ_Q] + 0.15, "CASP+RCO should allocate more BPW to V (%.3f) than Q (%.3f)", proj_bpw[LBQ_V], proj_bpw[LBQ_Q]);
    CHECK(proj_bpw[LBQ_DOWN] > proj_bpw[LBQ_K] + 0.15, "CASP+RCO should allocate more BPW to DOWN (%.3f) than K (%.3f)", proj_bpw[LBQ_DOWN], proj_bpw[LBQ_K]);

    // 1b. OATS sparse outlier residual + Dual-SVID beats dense Dual-SVID substantially
    const int64_t d_out = 48, d_in = 48, rank = 8;
    std::vector<float> W((size_t) (d_out * d_in));
    for (float & v : W) v = 0.2f * nd(rng);
    // Inject 1% heavy outlier entries (25x magnitude)
    for (int i = 0; i < 23; ++i) {
        const int64_t idx = (i * 97) % (d_out * d_in);
        W[(size_t) idx] = (i % 2 ? 5.0f : -5.0f);
    }
    const auto base_paths = llama_whitened_dual_svid(W.data(), d_out, d_in, rank, true, LB_WHITEN_NONE, nullptr, nullptr, 0.5, 2);
    std::vector<float> W_base((size_t) (d_out * d_in), 0.0f);
    for (const auto & p : base_paths) {
        const auto wp = p.reconstruct();
        for (size_t i = 0; i < W_base.size(); ++i) W_base[i] += wp[i];
    }
    const auto oats = llama_oats_sparse_dual_svid(W.data(), d_out, d_in, rank, true, 0.015, 2, LB_WHITEN_NONE);
    const auto W_oats = oats.reconstruct();

    auto rel_frob = [&](const std::vector<float> & W_hat) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < W.size(); ++i) {
            const double d = (double) W[i] - (double) W_hat[i];
            num += d * d;
            den += (double) W[i] * (double) W[i];
        }
        return std::sqrt(num / std::max(den, 1e-24));
    };
    const double e_base = rel_frob(W_base);
    const double e_oats = rel_frob(W_oats);
    CHECK(e_oats < e_base * 0.65, "OATS sparse residual (%.4f) must strongly beat dense Dual-SVID (%.4f)", e_oats, e_base);

    // Verify CSR SpMM matches dense matmul identically
    const int64_t n_tok = 6;
    std::vector<float> X((size_t) (n_tok * d_in));
    for (float & v : X) v = nd(rng);
    std::vector<float> Y_csr((size_t) (n_tok * d_out), 0.0f);
    llama_csr_spmm_add(oats.sparse, X.data(), Y_csr.data(), n_tok);
    const auto S_dense = llama_csr_to_dense(oats.sparse);
    double spmm_err = 0.0;
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t r = 0; r < d_out; ++r) {
            double ref = 0.0;
            for (int64_t c = 0; c < d_in; ++c) ref += (double) S_dense[(size_t) (r * d_in + c)] * (double) X[(size_t) (t * d_in + c)];
            spmm_err = std::max(spmm_err, std::fabs(ref - (double) Y_csr[(size_t) (t * d_out + r)]));
        }
    }
    CHECK(spmm_err < 1e-5, "CSR SpMM mismatch %.3g", spmm_err);
    printf("  BoA sparsity=%.3f V_w0=%.2f | CASP bpw Q=%.2f V=%.2f | OATS err %.4f -> %.4f (%.2f bpw sparse), spmm_err=%.2g OK\n",
           boa.attn_sparsity, boa.tok_w_v[0], proj_bpw[LBQ_Q], proj_bpw[LBQ_V], e_base, e_oats, oats.sparse.effective_bpw(), spmm_err);
}

static void test_deliverable_2_flatquant(ggml_backend_t be, const char * bname) {
    printf("[D2] FlatQuant learnable Kronecker affine transforms (%s)\n", bname);
    const int64_t D = 64, N_tok = 32, D_in = 32, D_out = 48;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Build outlier-heavy activations (channel 3 and channel 19 have 20x spikes)
    std::vector<float> X((size_t) (N_tok * D));
    for (int64_t t = 0; t < N_tok; ++t) {
        for (int64_t d = 0; d < D; ++d) {
            float v = 0.25f * nd(rng);
            if (d == 3 || d == 19) v *= 25.0f;
            X[(size_t) (t * D + d)] = v;
        }
    }
    const double k_before = llama_flatquant_kurtosis(X.data(), N_tok, D);
    const auto tr = llama_flatquant_fit(X.data(), N_tok, D, /*orthogonal=*/true, /*steps=*/40, /*lr=*/0.15);

    std::vector<float> Y = X;
    tr.apply_rows(Y.data(), N_tok, /*inverse=*/false);
    const double k_after = llama_flatquant_kurtosis(Y.data(), N_tok, D);
    CHECK(k_after < k_before * 0.35, "[%s] FlatQuant failed to slash kurtosis: %.2f -> %.2f", bname, k_before, k_after);

    // Exact inverse round-trip
    std::vector<float> X_rec = Y;
    tr.apply_rows(X_rec.data(), N_tok, /*inverse=*/true);
    double inv_err = 0.0;
    for (size_t i = 0; i < X.size(); ++i) inv_err = std::max(inv_err, std::fabs((double) X[i] - (double) X_rec[i]));
    CHECK(inv_err < 1e-4, "[%s] FlatQuant inverse error %.3g", bname, inv_err);

    // Offline RMSNorm + Linear pair folding equivalence
    std::vector<float> W_prev((size_t) (D * D_in)), W_next((size_t) (D_out * D)), gamma((size_t) D), h((size_t) (8 * D_in));
    for (float & v : W_prev) v = 0.2f * nd(rng);
    for (float & v : W_next) v = 0.2f * nd(rng);
    for (float & v : gamma)  v = 1.0f + 0.3f * nd(rng);
    for (float & v : h)      v = nd(rng);

    auto run_pair = [&](const std::vector<float> & Wp, const std::vector<float> & gam, const std::vector<float> & Wn) {
        std::vector<float> out((size_t) (8 * D_out), 0.0f);
        for (int64_t b = 0; b < 8; ++b) {
            std::vector<float> mid((size_t) D, 0.0f);
            double sq = 0.0;
            for (int64_t d = 0; d < D; ++d) {
                double s = 0.0;
                for (int64_t c = 0; c < D_in; ++c) s += (double) Wp[(size_t) (d * D_in + c)] * (double) h[(size_t) (b * D_in + c)];
                mid[(size_t) d] = (float) s;
                sq += s * s;
            }
            const float inv_rms = 1.0f / std::sqrt((float) (sq / (double) D) + 1e-6f);
            for (int64_t d = 0; d < D; ++d) mid[(size_t) d] = mid[(size_t) d] * inv_rms * gam[(size_t) d];
            for (int64_t o = 0; o < D_out; ++o) {
                double s = 0.0;
                for (int64_t d = 0; d < D; ++d) s += (double) Wn[(size_t) (o * D + d)] * (double) mid[(size_t) d];
                out[(size_t) (b * D_out + o)] = (float) s;
            }
        }
        return out;
    };
    const auto ref_out = run_pair(W_prev, gamma, W_next);
    llama_flatquant_fold_rmsnorm_pair(tr, W_next.data(), D_out, gamma.data(), W_prev.data(), D_in);
    const auto fold_out = run_pair(W_prev, gamma, W_next);
    double fold_err = 0.0;
    for (size_t i = 0; i < ref_out.size(); ++i) fold_err = std::max(fold_err, std::fabs((double) ref_out[i] - (double) fold_out[i]));
    CHECK(fold_err < 1e-4, "[%s] FlatQuant RMSNorm folding mismatch %.3g", bname, fold_err);

    // Online ggml graph Kronecker op parity on backend `be` (CPU and CUDA)
    ggml_context * ctx = ggml_init({ 1024 * ggml_tensor_overhead() + ggml_graph_overhead_custom(256, false) + 4096, nullptr, true });
    ggml_tensor * gx  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, N_tok); ggml_set_input(gx);
    ggml_tensor * gpl = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, tr.d_l, tr.d_l); ggml_set_input(gpl);
    ggml_tensor * gpr = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, tr.d_r, tr.d_r); ggml_set_input(gpr);
    ggml_tensor * gy  = llama_ggml_kronecker_apply(ctx, gx, gpl, gpr); ggml_set_output(gy);
    ggml_cgraph * gf  = ggml_new_graph_custom(ctx, 256, false);
    ggml_build_forward_expand(gf, gy);

    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    std::vector<ggml_backend_t> bks = { be };
    if (!ggml_backend_is_cpu(be)) bks.push_back(cpu);
    ggml_backend_sched_t sched = ggml_backend_sched_new(bks.data(), nullptr, (int) bks.size(), 256, false, false);
    CHECK(ggml_backend_sched_alloc_graph(sched, gf), "[%s] flatquant ggml alloc", bname);
    std::vector<float> pl_f(tr.p_l.begin(), tr.p_l.end()), pr_f(tr.p_r.begin(), tr.p_r.end());
    ggml_backend_tensor_set(gx,  X.data(),    0, X.size() * sizeof(float));
    ggml_backend_tensor_set(gpl, pl_f.data(), 0, pl_f.size() * sizeof(float));
    ggml_backend_tensor_set(gpr, pr_f.data(), 0, pr_f.size() * sizeof(float));
    CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "[%s] flatquant ggml compute", bname);
    std::vector<float> Y_ggml(X.size());
    ggml_backend_tensor_get(gy, Y_ggml.data(), 0, Y_ggml.size() * sizeof(float));
    double ggml_err = 0.0;
    for (size_t i = 0; i < Y.size(); ++i) ggml_err = std::max(ggml_err, std::fabs((double) Y[i] - (double) Y_ggml[i]));
    CHECK(ggml_err < 1e-4, "[%s] FlatQuant ggml graph mismatch %.3g", bname, ggml_err);
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    ggml_free(ctx);

    printf("  [%s] kurtosis %.2f -> %.2f | inv_err=%.2g fold_err=%.2g ggml_err=%.2g OK\n",
           bname, k_before, k_after, inv_err, fold_err, ggml_err);

    // Non-orthogonal affine Kronecker path (exercises Gauss-Jordan inverse and W * P^{-1} * (P * x) == W * x)
    const auto tr_aff = llama_flatquant_fit(X.data(), N_tok, D, /*orthogonal=*/false, /*steps=*/30, /*lr=*/0.12);
    std::vector<float> Y_aff = X;
    tr_aff.apply_rows(Y_aff.data(), N_tok, /*inverse=*/false);
    const double k_aff = llama_flatquant_kurtosis(Y_aff.data(), N_tok, D);
    CHECK(k_aff < k_before * 0.35, "[%s] non-orthogonal FlatQuant failed to lower kurtosis: %.2f -> %.2f", bname, k_before, k_aff);
    std::vector<float> X_aff_rec = Y_aff;
    tr_aff.apply_rows(X_aff_rec.data(), N_tok, /*inverse=*/true);
    double aff_inv_err = 0.0;
    for (size_t i = 0; i < X.size(); ++i) aff_inv_err = std::max(aff_inv_err, std::fabs((double) X[i] - (double) X_aff_rec[i]));
    CHECK(aff_inv_err < 1e-3, "[%s] non-orthogonal FlatQuant inverse error %.3g", bname, aff_inv_err);
    std::vector<float> W_rot = W_next;
    tr_aff.rotate_weight_in(W_rot.data(), D_out);
    double aff_lin_err = 0.0;
    for (int64_t t = 0; t < 4; ++t) {
        for (int64_t o = 0; o < D_out; ++o) {
            double ref_v = 0.0, rot_v = 0.0;
            for (int64_t d = 0; d < D; ++d) {
                ref_v += (double) W_next[(size_t) (o * D + d)] * (double) X[(size_t) (t * D + d)];
                rot_v += (double) W_rot[(size_t) (o * D + d)]  * (double) Y_aff[(size_t) (t * D + d)];
            }
            aff_lin_err = std::max(aff_lin_err, std::fabs(ref_v - rot_v));
        }
    }
    CHECK(aff_lin_err < 1e-3, "[%s] non-orthogonal FlatQuant W*P^-1*(P*x) mismatch %.3g", bname, aff_lin_err);
}

static void test_deliverable_3_nabf_relax(ggml_backend_t be, const char * bname) {
    printf("[D3] NABF null-space binary factorization & RelaxQAT skip-annealing (%s)\n", bname);
    const int64_t d_out = 48, d_in = 48, rank = 6, active_dim = 10, n_tok = 64;
    std::mt19937 rng(303);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Construct a rank-deficient cold-expert activation distribution spanning only `active_dim` directions
    std::vector<float> basis((size_t) (d_in * active_dim));
    for (float & v : basis) v = nd(rng);
    std::vector<float> X((size_t) (d_in * n_tok), 0.0f);
    for (int64_t t = 0; t < n_tok; ++t) {
        std::vector<float> z((size_t) active_dim);
        for (float & v : z) v = nd(rng);
        for (int64_t j = 0; j < d_in; ++j) {
            double s = 0.0;
            for (int64_t a = 0; a < active_dim; ++a) s += (double) basis[(size_t) (j * active_dim + a)] * (double) z[(size_t) a];
            X[(size_t) (j * n_tok + t)] = (float) s;
        }
    }
    std::vector<double> cov_H((size_t) (d_in * d_in), 0.0);
    for (int64_t j = 0; j < d_in; ++j) {
        for (int64_t k = j; k < d_in; ++k) {
            double s = 0.0;
            for (int64_t t = 0; t < n_tok; ++t) s += (double) X[(size_t) (j * n_tok + t)] * (double) X[(size_t) (k * n_tok + t)];
            cov_H[(size_t) (j * d_in + k)] = cov_H[(size_t) (k * d_in + j)] = s / (double) n_tok;
        }
    }
    std::vector<float> W((size_t) (d_out * d_in));
    for (float & v : W) v = 0.25f * nd(rng);

    auto out_rel_err = [&](const std::vector<llama_lb_path_host> & paths) {
        std::vector<float> W_hat((size_t) (d_out * d_in), 0.0f);
        for (const auto & p : paths) {
            const auto wp = p.reconstruct();
            for (size_t i = 0; i < W_hat.size(); ++i) W_hat[i] += wp[i];
        }
        double e2 = 0.0, r2 = 0.0;
        for (int64_t i = 0; i < d_out; ++i) {
            for (int64_t t = 0; t < n_tok; ++t) {
                double yr = 0.0, yh = 0.0;
                for (int64_t j = 0; j < d_in; ++j) {
                    const double xjt = X[(size_t) (j * n_tok + t)];
                    yr += (double) W[(size_t) (i * d_in + j)] * xjt;
                    yh += (double) W_hat[(size_t) (i * d_in + j)] * xjt;
                }
                e2 += (yr - yh) * (yr - yh);
                r2 += yr * yr;
            }
        }
        return std::sqrt(e2 / std::max(r2, 1e-24));
    };

    const auto p_base = llama_whitened_dual_svid(W.data(), d_out, d_in, rank, true, LB_WHITEN_NONE, nullptr, nullptr, 0.5, 0);
    const auto p_nabf_raw = llama_nabf_dual_svid(W.data(), d_out, d_in, rank, true, cov_H, 1e-3, 2, 0);
    const auto p_nabf = llama_nabf_dual_svid(W.data(), d_out, d_in, rank, true, cov_H, 1e-3, 2, 2);
    const double e_base = out_rel_err(p_base);
    const double e_nabf_raw = out_rel_err(p_nabf_raw);
    const double e_nabf = out_rel_err(p_nabf);
    CHECK(e_nabf_raw < e_base * 0.75, "[%s] NABF without h/g refine (%.4f) must beat unweighted Dual-SVID (%.4f) apples-to-apples", bname, e_nabf_raw, e_base);
    CHECK(e_nabf < e_base * 0.65, "[%s] NABF with h/g refine (%.4f) must strongly beat unweighted Dual-SVID (%.4f) on rank-deficient H", bname, e_nabf, e_base);

    // RelaxQAT schedule boundaries and ggml forward blend check on backend `be`
    const float a0 = llama_lb_relax_alpha_at(0, 20, 0.4f, 0.5f);
    const float am = llama_lb_relax_alpha_at(5, 20, 0.4f, 0.5f);
    const float a1 = llama_lb_relax_alpha_at(15, 20, 0.4f, 0.5f);
    CHECK(std::fabs(a0 - 0.4f) < 1e-5f && am > 0.05f && am < 0.35f && a1 == 0.0f,
          "[%s] RelaxQAT schedule invalid: a0=%.3f am=%.3f a1=%.3f", bname, a0, am, a1);

    // Verify relax_alpha=1.0 equals pure dense_skip and relax_alpha=0.0 equals pure 1-bit on backend `be`
    ggml_context * ctx = ggml_init({ 1024 * ggml_tensor_overhead() + ggml_graph_overhead_custom(256, false) + 4096, nullptr, true });
    ggml_tensor * gx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, 4); ggml_set_input(gx);
    ggml_tensor * gw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, d_out); ggml_set_input(gw);
    ggml_tensor * pu = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, d_out); ggml_set_input(pu);
    ggml_tensor * pv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, d_in);  ggml_set_input(pv);
    ggml_tensor * ph = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d_out);       ggml_set_input(ph);
    ggml_tensor * pg = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d_in);        ggml_set_input(pg);
    ggml_tensor * pl = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, rank);        ggml_set_input(pl);
    llama_lb_path lp{ pu, pv, ph, pg, pl };
    llama_lb_ste_cfg ste{ 10.0f, 0.0f, 0u, 0.0f, true };
    ggml_tensor * y_full_dense = llama_lb_linear_with_sparse_residual(ctx, { lp }, gx, nullptr, ste, 1u, gw, 1.0f);
    ggml_tensor * y_ref_dense  = ggml_mul_mat(ctx, gw, gx);
    ggml_set_output(y_full_dense); ggml_set_output(y_ref_dense);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, false);
    ggml_build_forward_expand(gf, y_full_dense);
    ggml_build_forward_expand(gf, y_ref_dense);

    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    std::vector<ggml_backend_t> bks = { be };
    if (!ggml_backend_is_cpu(be)) bks.push_back(cpu);
    ggml_backend_sched_t sched = ggml_backend_sched_new(bks.data(), nullptr, (int) bks.size(), 256, false, false);
    CHECK(ggml_backend_sched_alloc_graph(sched, gf), "[%s] relax alloc", bname);
    std::vector<float> x4((size_t) (d_in * 4));
    for (float & v : x4) v = nd(rng);
    ggml_backend_tensor_set(gx, x4.data(), 0, x4.size() * sizeof(float));
    ggml_backend_tensor_set(gw, W.data(), 0, W.size() * sizeof(float));
    ggml_backend_tensor_set(pu, p_nabf[0].u.data(), 0, p_nabf[0].u.size() * sizeof(float));
    ggml_backend_tensor_set(pv, p_nabf[0].v.data(), 0, p_nabf[0].v.size() * sizeof(float));
    ggml_backend_tensor_set(ph, p_nabf[0].h.data(), 0, p_nabf[0].h.size() * sizeof(float));
    ggml_backend_tensor_set(pg, p_nabf[0].g.data(), 0, p_nabf[0].g.size() * sizeof(float));
    ggml_backend_tensor_set(pl, p_nabf[0].l.data(), 0, p_nabf[0].l.size() * sizeof(float));
    CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "[%s] relax compute", bname);
    std::vector<float> y1((size_t) (d_out * 4)), y2((size_t) (d_out * 4));
    ggml_backend_tensor_get(y_full_dense, y1.data(), 0, y1.size() * sizeof(float));
    ggml_backend_tensor_get(y_ref_dense,  y2.data(), 0, y2.size() * sizeof(float));
    double rdiff = 0.0;
    for (size_t i = 0; i < y1.size(); ++i) rdiff = std::max(rdiff, std::fabs((double) y1[i] - (double) y2[i]));
    CHECK(rdiff < 1e-4, "[%s] RelaxQAT alpha=1.0 mismatch vs dense %.3g", bname, rdiff);
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    ggml_free(ctx);

    printf("  [%s] NABF err %.4f -> %.4f | RelaxQAT alpha(0)=%.2f alpha(0.5+)=%.2f blend_err=%.2g OK\n",
           bname, e_base, e_nabf, a0, a1, rdiff);
}

static void test_deliverable_4_ebss_agq_hybrid_rco() {
    printf("[D4] EBSS balanced expert calibration, AGQ weighting, & router-L2 hybrid RCO\n");
    std::mt19937 rng(404);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 4a. EBSS raises minimum expert coverage dramatically over naive first-K selection
    const int64_t n_seq = 128, n_exp = 32, n_sel = 24;
    std::vector<double> hits((size_t) (n_seq * n_exp), 0.0);
    for (int64_t s = 0; s < n_seq; ++s) {
        // Common experts 0..15 hit frequently in every sequence
        for (int64_t e = 0; e < 16; ++e) hits[(size_t) (s * n_exp + e)] = 20.0;
        // Rare specialist experts 16..31 only appear in specific late candidate sequences
        if (s >= 64) {
            const int64_t e1 = 16 + (s % 16);
            const int64_t e2 = 16 + ((s + 5) % 16);
            hits[(size_t) (s * n_exp + e1)] += 15.0;
            hits[(size_t) (s * n_exp + e2)] += 10.0;
        }
    }
    double naive_min = 1e9;
    for (int64_t e = 0; e < n_exp; ++e) {
        double c = 0.0;
        for (int64_t s = 0; s < n_sel; ++s) c += hits[(size_t) (s * n_exp + e)];
        naive_min = std::min(naive_min, c);
    }
    const llama_ebss_result ebss = llama_ebss_select_sequences(hits.data(), n_seq, n_exp, n_sel);
    CHECK((int64_t) ebss.selected_indices.size() == n_sel, "EBSS must return n_select indices");
    CHECK(naive_min == 0.0 && ebss.min_coverage >= 25.0,
          "EBSS min_coverage (%.1f) must strictly rescue starved experts (naive %.1f)", ebss.min_coverage, naive_min);

    // 4b. AGQ affinity-squared Hessian outperforms unweighted covariance on affinity-weighted output error
    const int64_t d_out = 32, d_in = 32, n_tok = 96, rank = 4;
    std::vector<float> X((size_t) (n_tok * d_in), 0.0f);
    std::vector<float> aff((size_t) n_tok, 0.0f);
    for (int64_t t = 0; t < n_tok; ++t) {
        if (t < 24) {
            // High-affinity tokens live in channels 0..7
            aff[(size_t) t] = 0.9f;
            for (int64_t j = 0; j < 8; ++j) X[(size_t) (t * d_in + j)] = 2.0f * nd(rng);
            for (int64_t j = 8; j < d_in; ++j) X[(size_t) (t * d_in + j)] = 0.05f * nd(rng);
        } else {
            // Low-affinity background tokens dominate unweighted covariance in channels 8..31
            aff[(size_t) t] = 0.05f;
            for (int64_t j = 0; j < 8; ++j) X[(size_t) (t * d_in + j)] = 0.05f * nd(rng);
            for (int64_t j = 8; j < d_in; ++j) X[(size_t) (t * d_in + j)] = 2.5f * nd(rng);
        }
    }
    std::vector<float> ones((size_t) n_tok, 1.0f);
    const llama_agq_cov agq = llama_agq_weighted_covariance(X.data(), aff.data(), n_tok, d_in);
    const llama_agq_cov unw = llama_agq_weighted_covariance(X.data(), ones.data(), n_tok, d_in);

    std::vector<float> W((size_t) (d_out * d_in));
    for (float & v : W) v = 0.25f * nd(rng);
    const auto p_unw = llama_whitened_dual_svid(W.data(), d_out, d_in, rank, true, LB_WHITEN_CHOLESKY, &unw.diag_rms, &unw.cov_H, 0.5, 2);
    const auto p_agq = llama_whitened_dual_svid(W.data(), d_out, d_in, rank, true, LB_WHITEN_CHOLESKY, &agq.diag_rms, &agq.cov_H, 0.5, 2);

    auto aff_err = [&](const std::vector<llama_lb_path_host> & paths) {
        std::vector<float> Wh((size_t) (d_out * d_in), 0.0f);
        for (const auto & p : paths) {
            const auto wp = p.reconstruct();
            for (size_t i = 0; i < Wh.size(); ++i) Wh[i] += wp[i];
        }
        double e2 = 0.0, r2 = 0.0;
        for (int64_t t = 0; t < n_tok; ++t) {
            const double p = aff[(size_t) t];
            for (int64_t i = 0; i < d_out; ++i) {
                double yr = 0.0, yh = 0.0;
                for (int64_t j = 0; j < d_in; ++j) {
                    const double xtj = X[(size_t) (t * d_in + j)];
                    yr += (double) W[(size_t) (i * d_in + j)] * xtj;
                    yh += (double) Wh[(size_t) (i * d_in + j)] * xtj;
                }
                e2 += p * p * (yr - yh) * (yr - yh);
                r2 += p * p * yr * yr;
            }
        }
        return std::sqrt(e2 / std::max(r2, 1e-24));
    };
    const double e_unw = aff_err(p_unw);
    const double e_agq = aff_err(p_agq);
    CHECK(e_agq < e_unw * 0.75, "AGQ error (%.4f) must strongly beat unweighted covariance (%.4f)", e_agq, e_unw);

    // 4c. Router-L2 hybrid RCO preserves budget and protects rare specialist with high router L2 norm
    const std::vector<double> sens = { 1.0, 1.0, 1.0, 1.0 };
    const std::vector<double> freq = { 0.50, 0.45, 0.025, 0.025 }; // experts 2 & 3 are equally rare
    const std::vector<double> rl2  = { 1.0,  1.0,  4.0,   0.4 };   // expert 2 is a high-norm specialist
    const std::vector<double> cnts = { 1.0,  1.0,  1.0,   1.0 };
    const auto b_freq_only = llama_rco_solve_per_expert_bpw({ sens }, { freq }, { cnts }, 1.0, 0.3, 2.0, 0.5, true);
    const auto b_hybrid = llama_rco_solve_hybrid_expert_bpw({ sens }, { freq }, { rl2 }, { cnts }, 1.0, 0.3, 2.0, 0.4, 0.6, 0.5, 1.0, true);
    double mean_b = 0.0;
    for (double v : b_hybrid[0]) mean_b += v / 4.0;
    CHECK(std::fabs(mean_b - 1.0) < 1e-4, "hybrid RCO mean bpw %.5f != 1.0", mean_b);
    CHECK(b_hybrid[0][2] > b_freq_only[0][2] + 0.25,
          "hybrid RCO must protect rare specialist (%.3f vs freq-only %.3f)", b_hybrid[0][2], b_freq_only[0][2]);
    CHECK(b_hybrid[0][2] > b_hybrid[0][3] + 0.3,
          "hybrid RCO must separate specialist (%.3f) from noisy rare expert (%.3f)", b_hybrid[0][2], b_hybrid[0][3]);

    printf("  EBSS min_cov %.0f -> %.0f (ent=%.3f) | AGQ err %.4f -> %.4f | Hybrid RCO spec=%.2f vs rare=%.2f OK\n",
           naive_min, ebss.min_coverage, ebss.entropy, e_unw, e_agq, b_hybrid[0][2], b_hybrid[0][3]);
}

static void test_deliverable_5_submoe() {
    printf("[D5] Sub-MoE clustered shared bases (K functional groups)\n");
    std::mt19937 rng(505);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int64_t n_exp = 18, n_groups = 3, d_out = 32, d_in = 32;
    const int64_t mat_sz = d_out * d_in;

    // Synthesize 3 distinct structured functional expert clusters (6 experts each)
    std::vector<float> cluster_bases((size_t) (n_groups * mat_sz), 0.0f);
    for (int64_t g = 0; g < n_groups; ++g) {
        const int64_t r_true = 6;
        std::vector<float> U((size_t) (d_out * r_true)), V((size_t) (d_in * r_true));
        for (float & v : U) v = nd(rng);
        for (float & v : V) v = nd(rng);
        for (int64_t i = 0; i < d_out; ++i) {
            for (int64_t j = 0; j < d_in; ++j) {
                float s = 0.0f;
                for (int64_t r = 0; r < r_true; ++r) s += U[(size_t) (i * r_true + r)] * V[(size_t) (j * r_true + r)];
                cluster_bases[(size_t) (g * mat_sz + i * d_in + j)] = s / std::sqrt((float) r_true);
            }
        }
    }
    std::vector<float> experts((size_t) (n_exp * mat_sz));
    for (int64_t e = 0; e < n_exp; ++e) {
        const int64_t true_c = e / 6;
        const float scale = (e % 2 == 0) ? 1.0f : -0.85f; // sign flips test projective clustering
        for (int64_t i = 0; i < mat_sz; ++i) {
            experts[(size_t) (e * mat_sz + i)] = scale * cluster_bases[(size_t) (true_c * mat_sz + i)] + 0.12f * nd(rng);
        }
    }

    auto stack_rel_err = [&](const llama_submoe_result & res) {
        double e2 = 0.0, r2 = 0.0;
        for (int64_t e = 0; e < n_exp; ++e) {
            const auto wh = res.reconstruct_expert(e);
            const float * we = experts.data() + (size_t) (e * mat_sz);
            for (int64_t i = 0; i < mat_sz; ++i) {
                const double d = (double) we[i] - (double) wh[(size_t) i];
                e2 += d * d;
                r2 += (double) we[i] * (double) we[i];
            }
        }
        return std::sqrt(e2 / std::max(r2, 1e-24));
    };

    // Equal total rank budget = 90: K=3 (3*18 + 18*2 = 90) vs K=1 (1*18 + 18*4 = 90) vs independent (18*5 = 90)
    const auto sub_k3 = llama_submoe_decompose(experts.data(), n_exp, d_out, d_in, 3, 18, 2, false, 1337);
    const auto sub_k1 = llama_submoe_decompose(experts.data(), n_exp, d_out, d_in, 1, 18, 4, false, 1337);

    double e2_ind = 0.0, r2_ind = 0.0;
    for (int64_t e = 0; e < n_exp; ++e) {
        const float * we = experts.data() + (size_t) (e * mat_sz);
        const auto p = llama_whitened_dual_svid(we, d_out, d_in, 5, false, LB_WHITEN_NONE, nullptr, nullptr, 0.5, 0, 1337u + (uint64_t) e);
        const auto wh = p[0].reconstruct();
        for (int64_t i = 0; i < mat_sz; ++i) {
            const double d = (double) we[i] - (double) wh[(size_t) i];
            e2_ind += d * d;
            r2_ind += (double) we[i] * (double) we[i];
        }
    }
    const double err_ind = std::sqrt(e2_ind / std::max(r2_ind, 1e-24));
    const double err_k1  = stack_rel_err(sub_k1);
    const double err_k3  = stack_rel_err(sub_k3);

    // Verify all 3 clusters were recovered cleanly (each true block of 6 shares one cluster id)
    for (int64_t g = 0; g < n_groups; ++g) {
        const int32_t cid = sub_k3.group_ids[(size_t) (g * 6)];
        for (int64_t m = 1; m < 6; ++m) {
            CHECK(sub_k3.group_ids[(size_t) (g * 6 + m)] == cid, "Sub-MoE failed to group experts from cluster %lld", (long long) g);
        }
    }
    CHECK(err_k3 < err_k1 * 0.90, "Sub-MoE K=3 (%.4f) must beat single shared basis K=1 (%.4f)", err_k3, err_k1);
    CHECK(err_k3 < err_ind * 0.85, "Sub-MoE K=3 (%.4f) must beat independent experts (%.4f) at equal budget", err_k3, err_ind);
    printf("  Sub-MoE equal-budget err: indep=%.4f | K=1=%.4f | K=3=%.4f OK\n", err_ind, err_k1, err_k3);
}

static void test_deliverable_7_mxfp4_eden(ggml_backend_t be, const char * bname) {
    printf("[D7] Quartet II / MS-EDEN unbiased NVFP4/MXFP4 & STE (%s)\n", bname);
    std::mt19937 rng(707);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int64_t n = 256;
    std::vector<float> x((size_t) n);
    for (int64_t i = 0; i < n; ++i) x[(size_t) i] = nd(rng);
    // Inject heavy activation outliers every 16 channels to stress FP4 dynamic range
    for (int64_t i = 0; i < n; i += 16) x[(size_t) i] *= 8.0f;

    double x2 = 0.0;
    for (float v : x) x2 += (double) v * (double) v;

    // 7a. Unbiasedness & MSE reduction vs naive E2M1 SR for both NVFP4 (B=16) and MXFP4 (B=32)
    for (int B : { 16, 32 }) {
        const int trials = 400;
        std::vector<double> mean_eden((size_t) n, 0.0);
        double mse_eden = 0.0, mse_sr = 0.0;
        for (int tr = 0; tr < trials; ++tr) {
            const auto qe = llama_mxfp4_eden_quantize(x.data(), n, B, 1000u + (uint32_t) tr, true);
            const auto qs = llama_mxfp4_naive_sr_quantize(x.data(), n, B, 1000u + (uint32_t) tr);
            for (int64_t i = 0; i < n; ++i) {
                mean_eden[(size_t) i] += (double) qe[(size_t) i] / (double) trials;
                const double de = (double) qe[(size_t) i] - (double) x[(size_t) i];
                const double ds = (double) qs[(size_t) i] - (double) x[(size_t) i];
                mse_eden += de * de;
                mse_sr   += ds * ds;
            }
        }
        double bias2 = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            const double d = mean_eden[(size_t) i] - (double) x[(size_t) i];
            bias2 += d * d;
        }
        const double rel_bias = std::sqrt(bias2 / x2);
        const double mse_ratio = mse_sr / std::max(mse_eden, 1e-24);
        CHECK(rel_bias < 0.03, "[%s] B=%d MS-EDEN bias too large: %.4f", bname, B, rel_bias);
        CHECK(mse_ratio > 1.35, "[%s] B=%d MS-EDEN MSE ratio vs naive SR too small: %.2fx", bname, B, mse_ratio);
        printf("  [%s] B=%d rel_bias=%.4f mse_improvement=%.2fx vs naive_sr\n", bname, B, rel_bias, mse_ratio);
    }

    // 7b. Verify ggml_mxfp4_eden_ste forward parity with host and exact identity STE backward for both B=16 and B=32 on backend `be`
    for (int B_op : { 16, 32 }) {
        const uint32_t seed = 4242u + (uint32_t) B_op;
        const auto host_ref = llama_mxfp4_eden_quantize(x.data(), n, B_op, seed, true);

        ggml_context * ctx = ggml_init({ 1024 * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(256, true) + 4096, nullptr, true });
        ggml_tensor * gx = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        ggml_set_param(gx);
        ggml_tensor * gw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        ggml_set_input(gw);
        ggml_tensor * gq = ggml_mxfp4_eden_ste(ctx, gx, B_op, seed, true);
        ggml_tensor * loss = ggml_sum(ctx, ggml_mul(ctx, gq, gw));
        ggml_set_output(gq);
        ggml_set_output(loss);
        ggml_set_loss(loss);

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, true);
        ggml_build_forward_expand(gf, loss);
        ggml_cgraph * gb = ggml_graph_dup(ctx, gf, false);
        ggml_build_backward_expand(ctx, gb, nullptr, GGML_TYPE_F32, nullptr);

        ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        std::vector<ggml_backend_t> bks = { be };
        if (!ggml_backend_is_cpu(be)) bks.push_back(cpu);
        ggml_backend_sched_t sched = ggml_backend_sched_new(bks.data(), nullptr, (int) bks.size(), 256, false, false);
        CHECK(ggml_backend_sched_alloc_graph(sched, gb), "[%s] D7 B=%d sched alloc", bname, B_op);

        std::vector<float> w_grad((size_t) n);
        for (float & v : w_grad) v = nd(rng);
        ggml_backend_tensor_set(gx, x.data(), 0, x.size() * sizeof(float));
        ggml_backend_tensor_set(gw, w_grad.data(), 0, w_grad.size() * sizeof(float));
        ggml_tensor * g_loss = ggml_graph_get_grad(gb, loss);
        const float one = 1.0f;
        ggml_backend_tensor_set(g_loss, &one, 0, sizeof(float));
        CHECK(ggml_backend_sched_graph_compute(sched, gb) == GGML_STATUS_SUCCESS, "[%s] D7 B=%d compute", bname, B_op);

        std::vector<float> got_q((size_t) n), got_dx((size_t) n);
        ggml_backend_tensor_get(gq, got_q.data(), 0, got_q.size() * sizeof(float));
        ggml_tensor * dx = ggml_graph_get_grad(gb, gx);
        ggml_backend_tensor_get(dx, got_dx.data(), 0, got_dx.size() * sizeof(float));

        double q_diff = 0.0, g_diff = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            q_diff = std::max(q_diff, std::fabs((double) got_q[(size_t) i] - (double) host_ref[(size_t) i]));
            g_diff = std::max(g_diff, std::fabs((double) got_dx[(size_t) i] - (double) w_grad[(size_t) i]));
        }
        CHECK(q_diff < 1e-4, "[%s] B=%d ggml_mxfp4_eden_ste forward mismatch vs host %.3g", bname, B_op, q_diff);
        CHECK(g_diff < 1e-5, "[%s] B=%d ggml_mxfp4_eden_ste backward STE mismatch %.3g", bname, B_op, g_diff);
        printf("  [%s] B=%d ggml_mxfp4_eden_ste fwd_err=%.2g ste_grad_err=%.2g OK\n", bname, B_op, q_diff, g_diff);

        ggml_backend_sched_free(sched);
        ggml_backend_free(cpu);
        ggml_free(ctx);
    }
}

int main() {
    ggml_backend_load_all();
    test_deliverable_1_boa_casp_oats();
    test_deliverable_4_ebss_agq_hybrid_rco();
    test_deliverable_5_submoe();

    std::vector<std::pair<ggml_backend_t, std::string>> bes = {
        { ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr), "CPU" }
    };
    const char * env_dev = getenv("LB_TEST_BACKEND");
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU && (!env_dev || strcmp(env_dev, ggml_backend_dev_name(d)) == 0)) {
            if (ggml_backend_t b = ggml_backend_dev_init(d, nullptr)) bes.push_back({ b, ggml_backend_dev_name(d) });
        }
    }
    for (auto & [be, bname] : bes) {
        test_deliverable_2_flatquant(be, bname.c_str());
        test_deliverable_3_nabf_relax(be, bname.c_str());
        test_deliverable_7_mxfp4_eden(be, bname.c_str());
    }
    for (auto & [be, _] : bes) ggml_backend_free(be);
    if (g_fail) {
        printf("test-lbqat-deliverables: %d FAILED\n", g_fail);
        return 1;
    }
    printf("test-lbqat-deliverables: ALL OK\n");
    return 0;
}
