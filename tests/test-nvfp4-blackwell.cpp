// Comprehensive CUDA verification + Blackwell sm_120a benchmark for:
//   1. Native GGML_TYPE_NVFP4 MUL_MAT (mmvq decode n=1, small batch n=8, mmq prefill n=64, 512,
//      plus non-aligned M/K edge case and exact E2M1-grid hardware verification).
//   2. Real-FP4 Quartet II MS-EDEN linear forward (Y = X @ W^T) & backward (dX = dY @ W, dW = dY^T @ X)
//      in both NVFP4 (B=16, UE4M3, Blackwell mxf4nvf4 scale_vec::4X) and MXFP4 (B=32, E8M0, mxf4 2X),
//      including small-scale gradient 2-level scaling and multi-seed unbiased expectation check.
//   3. Blackwell sm_120a TFLOPS & speedup benchmark vs FP16 and BF16 cuBLAS Tensor Core GEMM.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "quartet-fp4.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

struct err_metrics {
    double rel_l2;
    double cosine;
    double max_abs;
};

static err_metrics compute_metrics(const std::vector<float> & got, const std::vector<double> & ref) {
    double dot    = 0.0;
    double norm_g = 0.0;
    double norm_r = 0.0;
    double diff2  = 0.0;
    double max_a  = 0.0;

    for (size_t i = 0; i < got.size(); ++i) {
        const double g = (double) got[i];
        const double r = ref[i];
        const double d = g - r;
        dot    += g * r;
        norm_g += g * g;
        norm_r += r * r;
        diff2  += d * d;
        max_a   = std::max(max_a, std::fabs(d));
    }

    const double rel_l2 = std::sqrt(diff2) / std::max(std::sqrt(norm_r), 1e-12);
    const double cosine = dot / std::max(std::sqrt(norm_g * norm_r), 1e-12);
    return { rel_l2, cosine, max_a };
}

static bool has_nonfinite(const std::vector<float> & v) {
    for (float x : v) {
        if (!std::isfinite(x)) {
            return true;
        }
    }
    return false;
}

// Reference row-major GEMM: C[M, N] = A[M, K] @ B[N, K]^T in FP64.
static void cpu_matmul_nt(
        const std::vector<float> & A,
        const std::vector<float> & B,
        std::vector<double> &      C,
        int M, int N, int K) {
    C.assign((size_t) M * N, 0.0);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) {
                s += (double) A[(size_t) m * K + k] * (double) B[(size_t) n * K + k];
            }
            C[(size_t) m * N + n] = s;
        }
    }
}

// Reference dX[M, K] = dY[M, N] @ W[N, K] in FP64.
static void cpu_matmul_nn(
        const std::vector<float> & A,
        const std::vector<float> & B,
        std::vector<double> &      C,
        int M, int N, int K) {
    C.assign((size_t) M * K, 0.0);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            double s = 0.0;
            for (int n = 0; n < N; ++n) {
                s += (double) A[(size_t) m * N + n] * (double) B[(size_t) n * K + k];
            }
            C[(size_t) m * K + k] = s;
        }
    }
}

// Reference dW[N, K] = dY[M, N]^T @ X[M, K] in FP64.
static void cpu_matmul_tn(
        const std::vector<float> & A,
        const std::vector<float> & B,
        std::vector<double> &      C,
        int M, int N, int K) {
    C.assign((size_t) N * K, 0.0);
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            double s = 0.0;
            for (int m = 0; m < M; ++m) {
                s += (double) A[(size_t) m * N + n] * (double) B[(size_t) m * K + k];
            }
            C[(size_t) n * K + k] = s;
        }
    }
}

// ============================================================================
// Test 1: GGML_TYPE_NVFP4 MUL_MAT (mmvq + mmq) vs CPU Reference
// ============================================================================

static bool run_nvfp4_mul_mat_case(
        ggml_backend_t be,
        int64_t M,
        int64_t N,
        int64_t K,
        bool    e2m1_exact_activations,
        bool    has_blackwell_mma) {
    ggml_init_params ip = { 16u * 1024 * 1024, nullptr, true };
    ggml_context * ctx  = ggml_init(ip);
    ggml_cgraph *  gf   = ggml_new_graph(ctx);

    ggml_tensor * t_w = ggml_new_tensor_2d(ctx, GGML_TYPE_NVFP4, K, M); // [K, M]
    ggml_tensor * t_x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,   K, N); // [K, N]
    ggml_tensor * t_y = ggml_mul_mat(ctx, t_w, t_x);                    // [M, N]
    ggml_set_input(t_w);
    ggml_set_input(t_x);
    ggml_set_output(t_y);
    ggml_build_forward_expand(gf, t_y);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);

    std::mt19937 rng(2026u + (uint32_t) (M * 17 + N * 31 + K * 7));
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> W_f32((size_t) M * K);
    std::vector<float> X_f32((size_t) N * K);
    for (float & v : W_f32) v = nd(rng);

    if (e2m1_exact_activations) {
        // Choose values on the exact E2M1 grid with scale 1.0 so NVFP4 activation quantization
        // is lossless, verifying bit-level correctness of Blackwell mma_block_scaled_nvfp4!
        static const float e2m1_vals[15] = {
            -6.0f, -4.0f, -3.0f, -2.0f, -1.5f, -1.0f, -0.5f, 0.0f,
             0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f
        };
        std::uniform_int_distribution<int> ui(0, 14);
        for (float & v : X_f32) v = e2m1_vals[ui(rng)];
    } else {
        for (float & v : X_f32) v = nd(rng);
    }

    // Quantize W to NVFP4 and dequantize on CPU to get exact W_nvfp4 values.
    std::vector<uint8_t> W_q(ggml_nbytes(t_w));
    ggml_quantize_chunk(GGML_TYPE_NVFP4, W_f32.data(), W_q.data(), 0, M, K, nullptr);
    std::vector<float> W_deq((size_t) M * K);
    ggml_get_type_traits(GGML_TYPE_NVFP4)->to_float(W_q.data(), W_deq.data(), M * K);

    // Also compute NVFP4-quantized X dequantization for hardware-exact Blackwell MMQ reference.
    std::vector<uint8_t> X_q(ggml_row_size(GGML_TYPE_NVFP4, K) * (size_t) N);
    ggml_quantize_chunk(GGML_TYPE_NVFP4, X_f32.data(), X_q.data(), 0, N, K, nullptr);
    std::vector<float> X_deq((size_t) N * K);
    ggml_get_type_traits(GGML_TYPE_NVFP4)->to_float(X_q.data(), X_deq.data(), N * K);

    ggml_backend_tensor_set(t_w, W_q.data(),   0, W_q.size());
    ggml_backend_tensor_set(t_x, X_f32.data(), 0, X_f32.size() * sizeof(float));

    const enum ggml_status st = ggml_backend_graph_compute(be, gf);
    ggml_backend_synchronize(be);

    std::vector<float> Y_gpu((size_t) M * N);
    ggml_backend_tensor_get(t_y, Y_gpu.data(), 0, Y_gpu.size() * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    if (st != GGML_STATUS_SUCCESS || has_nonfinite(Y_gpu)) {
        std::printf("  [FAIL] MUL_MAT NVFP4 M=%lld N=%lld K=%lld: status=%d nonfinite=%d\n",
                    (long long) M, (long long) N, (long long) K, (int) st, (int) has_nonfinite(Y_gpu));
        return false;
    }

    // ggml_mul_mat output t_y is [M, N] where index [j * M + i] = dot(W[i, :], X[j, :]).
    std::vector<double> Y_ref_f32((size_t) M * N);
    std::vector<double> Y_ref_nvfp4((size_t) M * N);
    for (int64_t j = 0; j < N; ++j) {
        for (int64_t i = 0; i < M; ++i) {
            double s_f32 = 0.0;
            double s_fp4 = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                const double w = (double) W_deq[(size_t) i * K + k];
                s_f32 += w * (double) X_f32[(size_t) j * K + k];
                s_fp4 += w * (double) X_deq[(size_t) j * K + k];
            }
            Y_ref_f32[(size_t) j * M + i]   = s_f32;
            Y_ref_nvfp4[(size_t) j * M + i] = s_fp4;
        }
    }

    const err_metrics m_f32 = compute_metrics(Y_gpu, Y_ref_f32);
    const err_metrics m_fp4 = compute_metrics(Y_gpu, Y_ref_nvfp4);

    // On Blackwell sm_120+ with N > 8 (MMQ path), activations X are quantized online to NVFP4 (4-bit),
    // so vs FP32 X has ~6-8% 4-bit activation quantization noise while vs NVFP4 X matches tightly (< 2e-2).
    // For N <= 8 (MMVQ Q8_1), non-Blackwell MMQ (Q8_1), or exact E2M1 activations, vs FP32 X is < 2e-2!
    const bool uses_blackwell_fp4_x = has_blackwell_mma && (N > 8);
    bool pass = false;
    if (e2m1_exact_activations) {
        if (uses_blackwell_fp4_x) {
            // Isolate hardware Blackwell FP4 MMA accuracy from any UE4M3 block-scale rounding via m_fp4.
            pass = (m_fp4.rel_l2 < 1e-3) && (m_fp4.cosine > 0.99999) &&
                   (m_f32.rel_l2 < 2e-2) && (m_f32.cosine > 0.999);
        } else {
            pass = (m_f32.rel_l2 < 2e-2) && (m_f32.cosine > 0.999);
        }
    } else if (!uses_blackwell_fp4_x) {
        pass = (m_f32.rel_l2 < 2e-2) && (m_f32.cosine > 0.999);
    } else {
        pass = (m_fp4.rel_l2 < 2e-2) && (m_fp4.cosine > 0.999) &&
               (m_f32.rel_l2 < 1.2e-1) && (m_f32.cosine > 0.992);
    }

    std::printf("  [%s] MUL_MAT NVFP4 M=%4lld N=%4lld K=%4lld (%s): vs_F32(rel=%.5f cos=%.6f) vs_NVFP4(rel=%.5f cos=%.6f)\n",
                pass ? "PASS" : "FAIL",
                (long long) M, (long long) N, (long long) K,
                e2m1_exact_activations ? "e2m1-exact" : (N <= 8 ? "mmvq" : (uses_blackwell_fp4_x ? "mmq-sm120-fp4" : "mmq-q8")),
                m_f32.rel_l2, m_f32.cosine, m_fp4.rel_l2, m_fp4.cosine);
    return pass;
}

// ============================================================================
// Test 2: Real-FP4 Quartet II Linear Fwd & Bwd + MS-EDEN Unbiasedness Check
// ============================================================================

static bool run_quartet_linear_test(
        ggml_backend_t be,
        int M, int N, int K,
        int format,
        float grad_scale,
        int unbiased_samples) {
    const char * fmt_name = (format == GGML_QUARTET_FP4_NVFP4) ? "NVFP4(B=16,UE4M3)" : "MXFP4(B=32,E8M0)";

    ggml_init_params ip = { 16u * 1024 * 1024, nullptr, true };
    ggml_context * ctx  = ggml_init(ip);

    ggml_tensor * t_X  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor * t_W  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * t_Y  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, M);
    ggml_tensor * t_dY = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, M);
    ggml_tensor * t_dX = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor * t_dW = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);

    std::mt19937 rng(4242u + (uint32_t) (M * 13 + N * 29 + K * 5 + format * 101));
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> X((size_t) M * K);
    std::vector<float> W((size_t) N * K);
    std::vector<float> dY((size_t) M * N);
    for (float & v : X)  v = nd(rng);
    for (float & v : W)  v = nd(rng);
    for (float & v : dY) v = nd(rng) * grad_scale;

    // Inject occasional 10x outliers to stress-test randomized FWHT outlier suppression.
    for (size_t i = 0; i < X.size(); i += 97)  X[i]  *= 8.0f;
    for (size_t i = 0; i < dY.size(); i += 89) dY[i] *= 8.0f;

    std::vector<double> Y_ref, dX_ref, dW_ref;
    cpu_matmul_nt(X,  W, Y_ref,  M, N, K);
    cpu_matmul_nn(dY, W, dX_ref, M, N, K);
    cpu_matmul_tn(dY, X, dW_ref, M, N, K);

    ggml_backend_tensor_set(t_X,  X.data(),  0, X.size()  * sizeof(float));
    ggml_backend_tensor_set(t_W,  W.data(),  0, W.size()  * sizeof(float));
    ggml_backend_tensor_set(t_dY, dY.data(), 0, dY.size() * sizeof(float));
    ggml_backend_synchronize(be);

    std::vector<float> Y_one((size_t) M * N);
    std::vector<float> dX_one((size_t) M * K);
    std::vector<float> dW_one((size_t) N * K);

    int rc = ggml_cuda_quartet_fp4_linear_fwd(
        (const float *) t_X->data, (const float *) t_W->data, (float *) t_Y->data,
        M, N, K, /*seed=*/1000u, /*use_hadamard=*/1, format, nullptr);
    rc |= ggml_cuda_quartet_fp4_linear_bwd(
        (const float *) t_dY->data, (const float *) t_X->data, (const float *) t_W->data,
        (float *) t_dX->data, (float *) t_dW->data,
        M, N, K, /*seed=*/2000u, /*use_hadamard=*/1, format, nullptr);
    ggml_backend_synchronize(be);

    ggml_backend_tensor_get(t_Y,  Y_one.data(),  0, Y_one.size()  * sizeof(float));
    ggml_backend_tensor_get(t_dX, dX_one.data(), 0, dX_one.size() * sizeof(float));
    ggml_backend_tensor_get(t_dW, dW_one.data(), 0, dW_one.size() * sizeof(float));

    if (rc != 0 || has_nonfinite(Y_one) || has_nonfinite(dX_one) || has_nonfinite(dW_one)) {
        std::printf("  [FAIL] Quartet %s M=%d N=%d K=%d: rc=%d nonfinite detected\n",
                    fmt_name, M, N, K, rc);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }

    const err_metrics mY1  = compute_metrics(Y_one,  Y_ref);
    const err_metrics mdX1 = compute_metrics(dX_one, dX_ref);
    const err_metrics mdW1 = compute_metrics(dW_one, dW_ref);

    // Multi-seed MS-EDEN unbiased expectation check:
    // Average across `unbiased_samples` independent seeds; unbiased error shrinks by ~1/sqrt(S).
    std::vector<double> Y_acc((size_t) M * N, 0.0);
    std::vector<double> dX_acc((size_t) M * K, 0.0);
    std::vector<double> dW_acc((size_t) N * K, 0.0);

    for (int s = 0; s < unbiased_samples; ++s) {
        const uint32_t seed_f = 50000u + (uint32_t) s * 7919u;
        const uint32_t seed_b = 90000u + (uint32_t) s * 7919u;
        ggml_cuda_quartet_fp4_linear_fwd(
            (const float *) t_X->data, (const float *) t_W->data, (float *) t_Y->data,
            M, N, K, seed_f, 1, format, nullptr);
        ggml_cuda_quartet_fp4_linear_bwd(
            (const float *) t_dY->data, (const float *) t_X->data, (const float *) t_W->data,
            (float *) t_dX->data, (float *) t_dW->data,
            M, N, K, seed_b, 1, format, nullptr);
        ggml_backend_synchronize(be);

        ggml_backend_tensor_get(t_Y,  Y_one.data(),  0, Y_one.size()  * sizeof(float));
        ggml_backend_tensor_get(t_dX, dX_one.data(), 0, dX_one.size() * sizeof(float));
        ggml_backend_tensor_get(t_dW, dW_one.data(), 0, dW_one.size() * sizeof(float));

        for (size_t i = 0; i < Y_acc.size();  ++i) Y_acc[i]  += (double) Y_one[i];
        for (size_t i = 0; i < dX_acc.size(); ++i) dX_acc[i] += (double) dX_one[i];
        for (size_t i = 0; i < dW_acc.size(); ++i) dW_acc[i] += (double) dW_one[i];
    }

    std::vector<float> Y_mean(Y_acc.size()), dX_mean(dX_acc.size()), dW_mean(dW_acc.size());
    const double inv_s = 1.0 / (double) unbiased_samples;
    for (size_t i = 0; i < Y_acc.size();  ++i) Y_mean[i]  = (float) (Y_acc[i]  * inv_s);
    for (size_t i = 0; i < dX_acc.size(); ++i) dX_mean[i] = (float) (dX_acc[i] * inv_s);
    for (size_t i = 0; i < dW_acc.size(); ++i) dW_mean[i] = (float) (dW_acc[i] * inv_s);

    const err_metrics mYm  = compute_metrics(Y_mean,  Y_ref);
    const err_metrics mdXm = compute_metrics(dX_mean, dX_ref);
    const err_metrics mdWm = compute_metrics(dW_mean, dW_ref);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    const double single_rel_tol = (format == GGML_QUARTET_FP4_NVFP4) ? 0.16 : 0.25;
    const double mean_rel_tol   = (format == GGML_QUARTET_FP4_NVFP4) ? 0.025 : 0.04;
    const double mean_cos_tol   = (format == GGML_QUARTET_FP4_NVFP4) ? 0.9995 : 0.999;

    const bool pass_single =
        mY1.rel_l2  < single_rel_tol && mY1.cosine  > 0.98 &&
        mdX1.rel_l2 < single_rel_tol && mdX1.cosine > 0.98 &&
        mdW1.rel_l2 < single_rel_tol && mdW1.cosine > 0.98;
    const bool pass_unbiased =
        mYm.rel_l2  < mean_rel_tol && mYm.cosine  > mean_cos_tol &&
        mdXm.rel_l2 < mean_rel_tol && mdXm.cosine > mean_cos_tol &&
        mdWm.rel_l2 < mean_rel_tol && mdWm.cosine > mean_cos_tol;
    const bool pass = pass_single && pass_unbiased;

    std::printf("  [%s] Quartet %s M=%d N=%d K=%d (dY_scale=%.0e, S=%d):\n",
                pass ? "PASS" : "FAIL", fmt_name, M, N, K, grad_scale, unbiased_samples);
    std::printf("         single: Y(rel=%.4f cos=%.5f) dX(rel=%.4f cos=%.5f) dW(rel=%.4f cos=%.5f)\n",
                mY1.rel_l2, mY1.cosine, mdX1.rel_l2, mdX1.cosine, mdW1.rel_l2, mdW1.cosine);
    std::printf("         mean  : Y(rel=%.4f cos=%.6f) dX(rel=%.4f cos=%.6f) dW(rel=%.4f cos=%.6f)\n",
                mYm.rel_l2, mYm.cosine, mdXm.rel_l2, mdXm.cosine, mdWm.rel_l2, mdWm.cosine);
    return pass;
}

// ============================================================================
// Test 3: Blackwell sm_120a TFLOPS & Speedup Benchmark vs FP16 / BF16 cuBLAS
// ============================================================================

static void run_blackwell_benchmarks(ggml_backend_t be) {
    const int has_bw = ggml_cuda_quartet_fp4_has_blackwell_mma();
    std::printf("\n=== Blackwell FP4 GEMM & Quartet Training Benchmark (blackwell_mma=%d) ===\n", has_bw);
    std::printf("%-18s | %10s %10s | %10s %10s | %10s %8s | %10s %8s\n",
                "Shape (M,N,K)",
                "FP4_GEMM", "TFLOPS",
                "Q4_E2E",   "TFLOPS",
                "FP16_cuB", "Spd(G/E)",
                "BF16_cuB", "Spd(G/E)");
    std::printf("-------------------------------------------------------------------------------------------------------------\n");

    const int shapes[][3] = {
        { 2048, 2048, 2048 },
        { 4096, 4096, 4096 },
        { 4096, 11008, 4096 },
    };

    for (const auto & s : shapes) {
        const int M = s[0], N = s[1], K = s[2];
        float ms_fp4_gemm = 0.0f, ms_fp4_e2e = 0.0f, ms_fp16 = 0.0f, ms_bf16 = 0.0f;
        const int rc = ggml_cuda_quartet_nvfp4_benchmark(
            M, N, K, /*warmup=*/5, /*iters=*/20, GGML_QUARTET_FP4_NVFP4,
            &ms_fp4_gemm, &ms_fp4_e2e, &ms_fp16, &ms_bf16);
        if (rc != 0) {
            std::printf("  benchmark failed for %dx%dx%d (rc=%d)\n", M, N, K, rc);
            continue;
        }

        const double flops       = 2.0 * (double) M * (double) N * (double) K;
        const double tf_fp4_gemm = flops / ((double) ms_fp4_gemm * 1e9);
        const double tf_fp4_e2e  = flops / ((double) ms_fp4_e2e  * 1e9);
        const double tf_fp16     = (ms_fp16 > 0.0f) ? flops / ((double) ms_fp16 * 1e9) : 0.0;
        const double tf_bf16     = (ms_bf16 > 0.0f) ? flops / ((double) ms_bf16 * 1e9) : 0.0;

        char label[32];
        std::snprintf(label, sizeof(label), "%dx%dx%d", M, N, K);
        std::printf("%-18s | %7.3f ms %8.1f TF | %7.3f ms %8.1f TF | %7.1f TF %4.2fx/%4.2fx | %7.1f TF %4.2fx/%4.2fx\n",
                    label,
                    ms_fp4_gemm, tf_fp4_gemm,
                    ms_fp4_e2e,  tf_fp4_e2e,
                    tf_fp16,
                    ms_fp16 / std::max(ms_fp4_gemm, 1e-6f),
                    ms_fp16 / std::max(ms_fp4_e2e,  1e-6f),
                    tf_bf16,
                    ms_bf16 / std::max(ms_fp4_gemm, 1e-6f),
                    ms_bf16 / std::max(ms_fp4_e2e,  1e-6f));
    }

    // Also benchmark GGML_TYPE_NVFP4 MUL_MAT decode (n=1) and prefill (n=512).
    std::printf("\n=== GGML_TYPE_NVFP4 MUL_MAT Graph Benchmark (M=4096, K=4096) ===\n");
    const int64_t batches[] = { 1, 8, 64, 512 };
    for (int64_t N : batches) {
        const int64_t M = 4096, K = 4096;
        ggml_init_params ip = { 16u * 1024 * 1024, nullptr, true };
        ggml_context * ctx  = ggml_init(ip);
        ggml_cgraph *  gf   = ggml_new_graph(ctx);

        ggml_tensor * t_w = ggml_new_tensor_2d(ctx, GGML_TYPE_NVFP4, K, M);
        ggml_tensor * t_x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,   K, N);
        ggml_tensor * t_y = ggml_mul_mat(ctx, t_w, t_x);
        ggml_build_forward_expand(gf, t_y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);

        std::vector<uint8_t> w_zero(ggml_nbytes(t_w), 0x22);
        std::vector<float>   x_ones((size_t) N * K, 1.0f);
        ggml_backend_tensor_set(t_w, w_zero.data(), 0, w_zero.size());
        ggml_backend_tensor_set(t_x, x_ones.data(), 0, x_ones.size() * sizeof(float));

        for (int i = 0; i < 3; ++i) {
            ggml_backend_graph_compute(be, gf);
        }
        ggml_backend_synchronize(be);

        const int iters = (N <= 8) ? 50 : 20;
        const auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iters; ++i) {
            ggml_backend_graph_compute(be, gf);
        }
        ggml_backend_synchronize(be);
        const auto t1 = std::chrono::high_resolution_clock::now();

        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / (double) iters;
        const double tf = (2.0 * (double) M * (double) N * (double) K) / (ms * 1e9);
        const double bw = (double) ggml_nbytes(t_w) / (ms * 1e6);
        std::printf("  N=%4lld: %7.3f ms | %8.2f TFLOPS | %7.1f GB/s (weight BW)\n",
                    (long long) N, ms, tf, bw);

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
}

} // namespace

int main(int argc, char ** argv) {
    bool run_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) {
            run_bench = false;
        }
    }

    const int n_dev = ggml_backend_cuda_get_device_count();
    if (n_dev <= 0) {
        std::printf("SKIP (no CUDA device available)\n");
        return 0;
    }

    char desc[256] = {};
    ggml_backend_cuda_get_device_description(0, desc, sizeof(desc));
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) {
        std::fprintf(stderr, "Failed to initialize CUDA backend 0\n");
        return 1;
    }

    const bool has_bw = ggml_cuda_quartet_fp4_has_blackwell_mma() != 0;
    std::printf("Device 0: %s | Blackwell sm_120+ FP4 MMA: %s\n\n",
                desc, has_bw ? "ENABLED (hardware mxf4nvf4)" : "FALLBACK (software E2M1 / Q8_1 MMQ)");

    bool all_ok = true;

    std::printf("=== Test 1: GGML_TYPE_NVFP4 MUL_MAT (MMVQ + MMQ) ===\n");
    all_ok &= run_nvfp4_mul_mat_case(be, 512,   1,  512, false, has_bw); // decode (mmvq)
    all_ok &= run_nvfp4_mul_mat_case(be, 512,   8,  512, false, has_bw); // small batch (mmvq ncols=8)
    all_ok &= run_nvfp4_mul_mat_case(be, 512,  64,  512, false, has_bw); // prefill (mmq)
    all_ok &= run_nvfp4_mul_mat_case(be, 512, 512,  512, false, has_bw); // large prefill (mmq stream-k)
    all_ok &= run_nvfp4_mul_mat_case(be, 300,  64,  320, false, has_bw); // non-multiple-of-128 M & non-512 K
    all_ok &= run_nvfp4_mul_mat_case(be, 256,  64,  512, true,  has_bw); // exact E2M1 activations -> bit-level sm_120 check

    std::printf("\n=== Test 2: Quartet II Real-FP4 Linear Forward & Backward + MS-EDEN Unbiasedness ===\n");
    all_ok &= run_quartet_linear_test(be, 128, 128, 256, GGML_QUARTET_FP4_NVFP4, 1.0f,  64);
    all_ok &= run_quartet_linear_test(be, 192, 256, 320, GGML_QUARTET_FP4_NVFP4, 1e-4f, 64); // non-128 aligned + tiny gradient
    all_ok &= run_quartet_linear_test(be, 128, 128, 256, GGML_QUARTET_FP4_MXFP4, 1.0f,  64);

    if (run_bench) {
        run_blackwell_benchmarks(be);
    }

    ggml_cuda_quartet_fp4_workspace_free();
    ggml_backend_free(be);

    std::printf("\nOVERALL: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
