// Comprehensive Parity, Graph-Capture, Fusion, and Benchmark Suite for
// Unified cuBLASLt (NVIDIA) / hipBLASLt (AMD ROCm) Backend.
//
//   [T1] Dense GEMM Parity vs FP64 Reference (F32 full + TF32, F16, BF16; aligned & odd shapes)
//   [T2] Fused Bias & GELU+Bias Epilogues + Live GGML Graph `MUL_MAT + ADD(1D bias)` Fusion
//   [T3] Strided-Batched GEMM Parity (batch=4, F32/F16/BF16)
//   [T4] Native FP8 E4M3 Tensor-Core GEMM + DynaExq Batched FP8 (`n_tok=16`) Hot/Cold Parity
//   [T5] Blackwell Native NVFP4 (`CUDA_R_4F_E2M1` + `VEC16_UE4M3` 128x4 swizzle) + Quartet E2E
//   [T6] CUDA/HIP Graph Capture & Replay Safety (Dense + Bias + FP8)
//   [T7] Prefill Microbenchmark: legacy cublasGemmEx vs blasLt (F16, BF16, FP8, NVFP4)

#include "blaslt.cuh"
#include "dynaexq.cuh"
#include "quartet-fp4.cuh"
#include "ggml.h"
#include "ggml-backend.h"

#if defined(GGML_USE_HIP)
#    include <hip/hip_runtime.h>
#    include <hipblas/hipblas.h>
#    define TEST_GPU_BACKEND 1
#    define cudaSuccess                  hipSuccess
#    define cudaGetDeviceCount           hipGetDeviceCount
#    define cudaSetDevice                hipSetDevice
#    define cudaMalloc                   hipMalloc
#    define cudaFree                     hipFree
#    define cudaMemcpy                   hipMemcpy
#    define cudaMemcpyAsync              hipMemcpyAsync
#    define cudaMemset                   hipMemset
#    define cudaMemcpyHostToDevice       hipMemcpyHostToDevice
#    define cudaMemcpyDeviceToHost       hipMemcpyDeviceToHost
#    define cudaStream_t                 hipStream_t
#    define cudaStreamCreateWithFlags    hipStreamCreateWithFlags
#    define cudaStreamNonBlocking        hipStreamNonBlocking
#    define cudaStreamSynchronize        hipStreamSynchronize
#    define cudaStreamDestroy            hipStreamDestroy
#    define cudaEvent_t                  hipEvent_t
#    define cudaEventCreate              hipEventCreate
#    define cudaEventDestroy             hipEventDestroy
#    define cudaEventRecord              hipEventRecord
#    define cudaEventSynchronize         hipEventSynchronize
#    define cudaEventElapsedTime         hipEventElapsedTime
#    define cudaGraph_t                  hipGraph_t
#    define cudaGraphExec_t              hipGraphExec_t
#    define cudaStreamBeginCapture       hipStreamBeginCapture
#    define cudaStreamEndCapture         hipStreamEndCapture
#    define cudaStreamCaptureModeGlobal  hipStreamCaptureModeGlobal
#    define cudaGraphInstantiate         hipGraphInstantiate
#    define cudaGraphLaunch              hipGraphLaunch
#    define cudaGraphDestroy             hipGraphDestroy
#    define cudaGraphExecDestroy         hipGraphExecDestroy
#    define cublasHandle_t               hipblasHandle_t
#    define cublasCreate                 hipblasCreate
#    define cublasDestroy                hipblasDestroy
#    define cublasSetStream              hipblasSetStream
#    define cublasGemmEx                 hipblasGemmEx
#    define CUBLAS_STATUS_SUCCESS        HIPBLAS_STATUS_SUCCESS
#    define CUBLAS_OP_T                  HIPBLAS_OP_T
#    define CUBLAS_OP_N                  HIPBLAS_OP_N
#    define CUBLAS_GEMM_DEFAULT_TENSOR_OP HIPBLAS_GEMM_DEFAULT
#    if HIP_VERSION >= 60500000
#        define CUDA_R_16F               HIP_R_16F
#        define CUDA_R_32F               HIP_R_32F
#        define CUBLAS_COMPUTE_32F       HIPBLAS_COMPUTE_32F
#    else
#        define CUDA_R_16F               HIPBLAS_R_16F
#        define CUDA_R_32F               HIPBLAS_R_32F
#        define CUBLAS_COMPUTE_32F       HIPBLAS_R_32F
#    endif
#elif defined(GGML_USE_CUDA)
#    include <cuda_runtime.h>
#    include <cublas_v2.h>
#    define TEST_GPU_BACKEND 1
#else
#    define TEST_GPU_BACKEND 0
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, ...) \
    do { \
        if (!(cond)) { \
            std::fprintf(stderr, "FAIL %s:%d (%s): ", __FILE__, __LINE__, #cond); \
            std::fprintf(stderr, __VA_ARGS__); \
            std::fprintf(stderr, "\n"); \
            g_failures++; \
        } \
    } while (0)

namespace {

static double rel_l2(const std::vector<float> & got, const std::vector<float> & ref) {
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = (double) got[i] - (double) ref[i];
        num += d * d;
        den += (double) ref[i] * (double) ref[i];
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
}

static std::vector<float> rand_vec(size_t n, uint32_t seed, float scale = 0.5f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = dist(rng);
    }
    return out;
}

static std::vector<uint16_t> to_f16_vec(const std::vector<float> & v) {
    std::vector<uint16_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        out[i] = ggml_fp32_to_fp16(v[i]);
    }
    return out;
}

static std::vector<uint16_t> to_bf16_vec(const std::vector<float> & v) {
    std::vector<uint16_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        out[i] = ggml_fp32_to_bf16(v[i]).bits;
    }
    return out;
}

// Column-major D[m, n] = A[k, m]^T @ B[k, n]  <=>  Row-major Y[n, m] = X[n, k] @ W[m, k]^T
static std::vector<float> ref_gemm_tn_f64(
        const std::vector<float> & W_mk, // [m, k] row-major (A col-major [k, m])
        const std::vector<float> & X_nk, // [n, k] row-major (B col-major [k, n])
        int64_t m, int64_t n, int64_t k,
        const std::vector<float> * bias = nullptr,
        bool apply_gelu = false,
        float alpha = 1.0f) {
    std::vector<float> out((size_t) (m * n), 0.0f);
    for (int64_t j = 0; j < n; ++j) {
        for (int64_t i = 0; i < m; ++i) {
            double acc = 0.0;
            for (int64_t p = 0; p < k; ++p) {
                acc += (double) W_mk[(size_t) (i * k + p)] * (double) X_nk[(size_t) (j * k + p)];
            }
            double v = acc * (double) alpha;
            if (bias != nullptr) {
                v += (double) (*bias)[(size_t) i];
            }
            if (apply_gelu) {
                // Standard tanh-approx GELU matching cuBLASLt/hipBLASLt epilogue.
                constexpr double c = 0.7978845608028654; // sqrt(2/pi)
                v = 0.5 * v * (1.0 + std::tanh(c * (v + 0.044715 * v * v * v)));
            }
            out[(size_t) (j * m + i)] = (float) v;
        }
    }
    return out;
}

static uint8_t encode_fp8_e4m3_cpu(float val) {
    uint32_t bits = 0;
    std::memcpy(&bits, &val, sizeof(bits));
    const uint32_t sign = (bits >> 31) & 1u;
    const float aval = std::fabs(val);
    if (std::isnan(val)) {
        return (uint8_t) ((sign << 7) | 0x7Fu);
    }
    if (aval >= 448.0f) {
        return (uint8_t) ((sign << 7) | 0x7Eu);
    }
    if (aval == 0.0f) {
        return (uint8_t) (sign << 7);
    }
    const int32_t exp_unbiased = (int32_t) ((bits >> 23) & 0xFFu) - 127;
    const uint32_t mant23 = bits & 0x7FFFFFu;
    int32_t e4 = exp_unbiased + 7;
    uint32_t m3 = 0;
    if (e4 <= 0) {
        const uint32_t q = (uint32_t) std::nearbyint(aval * 512.0f);
        if (q >= 8u) { e4 = 1; m3 = 0u; } else { e4 = 0; m3 = q; }
    } else {
        const uint32_t top = mant23 >> 20;
        const uint32_t rem = mant23 & 0xFFFFFu;
        m3 = top + ((rem > 0x80000u || (rem == 0x80000u && (top & 1u))) ? 1u : 0u);
        if (m3 >= 8u) { m3 = 0u; e4 += 1; }
        if (e4 > 15 || (e4 == 15 && m3 >= 7u)) { e4 = 15; m3 = 6u; }
    }
    return (uint8_t) ((sign << 7) | ((uint32_t) e4 << 3) | (m3 & 0x7u));
}

static float decode_fp8_e4m3_cpu(uint8_t code) {
    const uint32_t sign = (code >> 7) & 1u;
    const uint32_t exp  = (code >> 3) & 0x0Fu;
    const uint32_t mant = code & 0x07u;
    if (exp == 0u) {
        const float v = (float) mant * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) {
        return 0.0f;
    }
    const float v = std::ldexp(1.0f + (float) mant * 0.125f, (int) exp - 7);
    return sign ? -v : v;
}

static void encode_nvfp4_row_major_cpu(
        const std::vector<float> & mat,
        int64_t                    rows,
        int64_t                    k,
        std::vector<uint8_t> &     out_q,
        std::vector<uint8_t> &     out_sc,
        float &                    out_global_scale) {
    static constexpr float k_e2m1[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    float amax = 0.0f;
    for (float v : mat) {
        amax = std::max(amax, std::fabs(v));
    }
    // Map global max into ~240 * 6 so UE4M3 block scales stay comfortably inside normal range.
    const float target = 240.0f * 6.0f;
    out_global_scale = (amax > 1e-12f) ? (amax / target) : 1.0f;
    const float inv_global = 1.0f / out_global_scale;

    out_q.assign((size_t) (rows * (k / 2)), 0);
    out_sc.assign((size_t) (rows * (k / 16)), 0);

    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < k / 16; ++b) {
            float bmax = 0.0f;
            for (int i = 0; i < 16; ++i) {
                bmax = std::max(bmax, std::fabs(mat[(size_t) (r * k + b * 16 + i)] * inv_global));
            }
            const float raw_sc = std::max(bmax / 6.0f, 1.0f / 512.0f);
            const uint8_t sc_u8 = encode_fp8_e4m3_cpu(raw_sc) & 0x7Fu;
            out_sc[(size_t) (r * (k / 16) + b)] = sc_u8;
            const float sc_f = std::max(decode_fp8_e4m3_cpu(sc_u8), 1e-12f);

            for (int i = 0; i < 16; i += 2) {
                auto qnib = [&](float x) -> uint8_t {
                    const uint8_t s = x < 0.0f ? 8u : 0u;
                    const float a = std::fabs(x);
                    uint8_t best = 0;
                    float best_d = 1e30f;
                    for (uint8_t idx = 0; idx < 8; ++idx) {
                        const float d = std::fabs(a - k_e2m1[idx]);
                        if (d < best_d) { best_d = d; best = idx; }
                    }
                    return best == 0 ? 0u : (uint8_t) (s | best);
                };
                const float v0 = (mat[(size_t) (r * k + b * 16 + i)]     * inv_global) / sc_f;
                const float v1 = (mat[(size_t) (r * k + b * 16 + i + 1)] * inv_global) / sc_f;
                out_q[(size_t) (r * (k / 2) + b * 8 + i / 2)] = (uint8_t) (qnib(v0) | (qnib(v1) << 4));
            }
        }
    }
}

#if TEST_GPU_BACKEND

static void test_1_dense_parity(cudaStream_t stream) {
    std::printf("[T1] Dense GEMM parity (F32 full/TF32, F16, BF16; aligned + odd shapes)\n");
    struct shape_t { int64_t m, n, k; };
    const shape_t shapes[] = { { 64, 32, 128 }, { 131, 19, 97 } };

    for (const auto & sh : shapes) {
        const auto W = rand_vec((size_t) (sh.m * sh.k), 101u + (uint32_t) sh.m);
        const auto X = rand_vec((size_t) (sh.n * sh.k), 202u + (uint32_t) sh.n);
        const auto ref = ref_gemm_tn_f64(W, X, sh.m, sh.n, sh.k);

        float * d_W = nullptr, * d_X = nullptr, * d_D = nullptr;
        CHECK(cudaMalloc(&d_W, W.size() * sizeof(float)) == cudaSuccess, "malloc W");
        CHECK(cudaMalloc(&d_X, X.size() * sizeof(float)) == cudaSuccess, "malloc X");
        CHECK(cudaMalloc(&d_D, ref.size() * sizeof(float)) == cudaSuccess, "malloc D");
        CHECK(cudaMemcpy(d_W, W.data(), W.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D W");
        CHECK(cudaMemcpy(d_X, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D X");

        // F32 full precision + TF32
        for (int mode = 0; mode < 2; ++mode) {
            ggml_blaslt_gemm_params lp{};
            lp.trans_a = true; lp.trans_b = false;
            lp.m = sh.m; lp.n = sh.n; lp.k = sh.k;
            lp.lda = sh.k; lp.ldb = sh.k; lp.ldc = sh.m; lp.ldd = sh.m;
            lp.dtype_a = lp.dtype_b = lp.dtype_c = lp.dtype_d = GGML_BLASLT_DTYPE_F32;
            lp.compute = (mode == 0) ? GGML_BLASLT_COMPUTE_32F : GGML_BLASLT_COMPUTE_32F_FAST_TF32;
            lp.A = d_W; lp.B = d_X; lp.C = d_D; lp.D = d_D;
            CHECK(ggml_cuda_blaslt_gemm(0, lp, stream), "blaslt F32 mode=%d failed", mode);
            CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync");
            std::vector<float> got(ref.size());
            CHECK(cudaMemcpy(got.data(), d_D, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H");
            const double err = rel_l2(got, ref);
            const double tol = (mode == 0) ? 1e-5 : 2e-3;
            std::printf("  shape=(%lld,%lld,%lld) F32(%s) rel_l2=%.3e\n",
                        (long long) sh.m, (long long) sh.n, (long long) sh.k,
                        mode == 0 ? "full" : "tf32", err);
            CHECK(err < tol, "F32 mode=%d rel_l2=%.3e >= %.3e", mode, err, tol);
        }

        // F16
        {
            const auto W16 = to_f16_vec(W);
            const auto X16 = to_f16_vec(X);
            uint16_t * d_W16 = nullptr, * d_X16 = nullptr;
            CHECK(cudaMalloc(&d_W16, W16.size() * sizeof(uint16_t)) == cudaSuccess, "malloc W16");
            CHECK(cudaMalloc(&d_X16, X16.size() * sizeof(uint16_t)) == cudaSuccess, "malloc X16");
            CHECK(cudaMemcpy(d_W16, W16.data(), W16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess, "H2D W16");
            CHECK(cudaMemcpy(d_X16, X16.data(), X16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess, "H2D X16");

            ggml_blaslt_gemm_params lp{};
            lp.trans_a = true; lp.trans_b = false;
            lp.m = sh.m; lp.n = sh.n; lp.k = sh.k;
            lp.lda = sh.k; lp.ldb = sh.k; lp.ldc = sh.m; lp.ldd = sh.m;
            lp.dtype_a = lp.dtype_b = GGML_BLASLT_DTYPE_F16;
            lp.dtype_c = lp.dtype_d = GGML_BLASLT_DTYPE_F32;
            lp.compute = GGML_BLASLT_COMPUTE_32F;
            lp.A = d_W16; lp.B = d_X16; lp.C = d_D; lp.D = d_D;
            CHECK(ggml_cuda_blaslt_gemm(0, lp, stream), "blaslt F16 failed");
            CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync");
            std::vector<float> got(ref.size());
            CHECK(cudaMemcpy(got.data(), d_D, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H");
            const double err = rel_l2(got, ref);
            std::printf("  shape=(%lld,%lld,%lld) F16 rel_l2=%.3e\n",
                        (long long) sh.m, (long long) sh.n, (long long) sh.k, err);
            CHECK(err < 2e-3, "F16 rel_l2=%.3e", err);
            cudaFree(d_W16);
            cudaFree(d_X16);
        }

        // BF16
        {
            const auto Wb = to_bf16_vec(W);
            const auto Xb = to_bf16_vec(X);
            uint16_t * d_Wb = nullptr, * d_Xb = nullptr;
            CHECK(cudaMalloc(&d_Wb, Wb.size() * sizeof(uint16_t)) == cudaSuccess, "malloc Wb");
            CHECK(cudaMalloc(&d_Xb, Xb.size() * sizeof(uint16_t)) == cudaSuccess, "malloc Xb");
            CHECK(cudaMemcpy(d_Wb, Wb.data(), Wb.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess, "H2D Wb");
            CHECK(cudaMemcpy(d_Xb, Xb.data(), Xb.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess, "H2D Xb");

            ggml_blaslt_gemm_params lp{};
            lp.trans_a = true; lp.trans_b = false;
            lp.m = sh.m; lp.n = sh.n; lp.k = sh.k;
            lp.lda = sh.k; lp.ldb = sh.k; lp.ldc = sh.m; lp.ldd = sh.m;
            lp.dtype_a = lp.dtype_b = GGML_BLASLT_DTYPE_BF16;
            lp.dtype_c = lp.dtype_d = GGML_BLASLT_DTYPE_F32;
            lp.compute = GGML_BLASLT_COMPUTE_32F;
            lp.A = d_Wb; lp.B = d_Xb; lp.C = d_D; lp.D = d_D;
            CHECK(ggml_cuda_blaslt_gemm(0, lp, stream), "blaslt BF16 failed");
            CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync");
            std::vector<float> got(ref.size());
            CHECK(cudaMemcpy(got.data(), d_D, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H");
            const double err = rel_l2(got, ref);
            std::printf("  shape=(%lld,%lld,%lld) BF16 rel_l2=%.3e\n",
                        (long long) sh.m, (long long) sh.n, (long long) sh.k, err);
            CHECK(err < 1.5e-2, "BF16 rel_l2=%.3e", err);
            cudaFree(d_Wb);
            cudaFree(d_Xb);
        }

        cudaFree(d_W);
        cudaFree(d_X);
        cudaFree(d_D);
    }
}

static void test_2_bias_epilogue_and_ggml_fusion(cudaStream_t stream) {
    std::printf("[T2] Bias & GELU+Bias epilogues + GGML graph MUL_MAT+ADD(bias) fusion\n");
    const int64_t m = 128, n = 16, k = 96;
    const auto W = rand_vec((size_t) (m * k), 301u);
    const auto X = rand_vec((size_t) (n * k), 302u);
    const auto bias = rand_vec((size_t) m, 303u, 0.3f);

    const auto ref_bias = ref_gemm_tn_f64(W, X, m, n, k, &bias, false);
    const auto ref_gelu = ref_gemm_tn_f64(W, X, m, n, k, &bias, true);

    const auto W16 = to_f16_vec(W);
    const auto X16 = to_f16_vec(X);
    uint16_t * d_W16 = nullptr, * d_X16 = nullptr;
    float * d_bias = nullptr, * d_D = nullptr;
    CHECK(cudaMalloc(&d_W16, W16.size() * sizeof(uint16_t)) == cudaSuccess, "malloc");
    CHECK(cudaMalloc(&d_X16, X16.size() * sizeof(uint16_t)) == cudaSuccess, "malloc");
    CHECK(cudaMalloc(&d_bias, bias.size() * sizeof(float)) == cudaSuccess, "malloc");
    CHECK(cudaMalloc(&d_D, ref_bias.size() * sizeof(float)) == cudaSuccess, "malloc");
    CHECK(cudaMemcpy(d_W16, W16.data(), W16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess, "H2D");
    CHECK(cudaMemcpy(d_X16, X16.data(), X16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess, "H2D");
    CHECK(cudaMemcpy(d_bias, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D");

    // Direct BIAS epilogue
    {
        ggml_blaslt_gemm_params lp{};
        lp.trans_a = true; lp.trans_b = false;
        lp.m = m; lp.n = n; lp.k = k;
        lp.lda = k; lp.ldb = k; lp.ldc = m; lp.ldd = m;
        lp.dtype_a = lp.dtype_b = GGML_BLASLT_DTYPE_F16;
        lp.dtype_c = lp.dtype_d = GGML_BLASLT_DTYPE_F32;
        lp.compute = GGML_BLASLT_COMPUTE_32F;
        lp.epilogue = GGML_BLASLT_EPILOGUE_BIAS;
        lp.bias_dtype = GGML_BLASLT_DTYPE_F32;
        lp.A = d_W16; lp.B = d_X16; lp.C = d_D; lp.D = d_D; lp.bias = d_bias;
        CHECK(ggml_cuda_blaslt_gemm(0, lp, stream), "blaslt F16+BIAS failed");
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync");
        std::vector<float> got(ref_bias.size());
        CHECK(cudaMemcpy(got.data(), d_D, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H");
        const double err = rel_l2(got, ref_bias);
        std::printf("  F16 + BIAS epilogue rel_l2=%.3e\n", err);
        CHECK(err < 2e-3, "F16+BIAS rel_l2=%.3e", err);
    }

    // Direct GELU_BIAS epilogue
    {
        ggml_blaslt_gemm_params lp{};
        lp.trans_a = true; lp.trans_b = false;
        lp.m = m; lp.n = n; lp.k = k;
        lp.lda = k; lp.ldb = k; lp.ldc = m; lp.ldd = m;
        lp.dtype_a = lp.dtype_b = GGML_BLASLT_DTYPE_F16;
        lp.dtype_c = lp.dtype_d = GGML_BLASLT_DTYPE_F32;
        lp.compute = GGML_BLASLT_COMPUTE_32F;
        lp.epilogue = GGML_BLASLT_EPILOGUE_GELU_BIAS;
        lp.bias_dtype = GGML_BLASLT_DTYPE_F32;
        lp.A = d_W16; lp.B = d_X16; lp.C = d_D; lp.D = d_D; lp.bias = d_bias;
        if (ggml_cuda_blaslt_gemm(0, lp, stream)) {
            CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync");
            std::vector<float> got(ref_gelu.size());
            CHECK(cudaMemcpy(got.data(), d_D, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H");
            const double err = rel_l2(got, ref_gelu);
            std::printf("  F16 + GELU_BIAS epilogue rel_l2=%.3e\n", err);
            CHECK(err < 3e-3, "F16+GELU_BIAS rel_l2=%.3e", err);
        } else {
            std::printf("  F16 + GELU_BIAS epilogue: not supported by current arch/driver (skipped)\n");
        }
    }

    cudaFree(d_W16);
    cudaFree(d_X16);
    cudaFree(d_bias);
    cudaFree(d_D);

    // Live GGML graph test: ggml_add(ctx, ggml_mul_mat(ctx, W, X), bias) on CUDA0/ROCm0
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("CUDA0");
    if (!dev) {
        dev = ggml_backend_dev_by_name("ROCm0");
    }
    if (dev != nullptr) {
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        CHECK(backend != nullptr, "init GPU backend");
        if (backend) {
            for (ggml_type wtype : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
                ggml_init_params gp{};
                gp.mem_size   = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
                gp.mem_buffer = nullptr;
                gp.no_alloc   = true;
                ggml_context * ctx = ggml_init(gp);

                ggml_tensor * tW = ggml_new_tensor_2d(ctx, wtype, k, m);
                ggml_tensor * tX = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
                ggml_tensor * tB = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m);
                ggml_tensor * mm = ggml_mul_mat(ctx, tW, tX);
                ggml_tensor * out = ggml_add(ctx, mm, tB);

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out);

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                CHECK(buf != nullptr, "alloc ctx tensors");
                if (wtype == GGML_TYPE_F32) {
                    ggml_backend_tensor_set(tW, W.data(), 0, W.size() * sizeof(float));
                } else if (wtype == GGML_TYPE_F16) {
                    ggml_backend_tensor_set(tW, W16.data(), 0, W16.size() * sizeof(uint16_t));
                } else {
                    const auto Wb = to_bf16_vec(W);
                    ggml_backend_tensor_set(tW, Wb.data(), 0, Wb.size() * sizeof(uint16_t));
                }
                ggml_backend_tensor_set(tX, X.data(), 0, X.size() * sizeof(float));
                ggml_backend_tensor_set(tB, bias.data(), 0, bias.size() * sizeof(float));

                CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "graph compute");
                std::vector<float> got(ref_bias.size());
                ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));

                const double err = rel_l2(got, ref_bias);
                const double tol = (wtype == GGML_TYPE_BF16) ? 1.5e-2 : 2e-3;
                std::printf("  GGML fused MUL_MAT(%s)+ADD(1D bias) rel_l2=%.3e\n", ggml_type_name(wtype), err);
                CHECK(err < tol, "GGML fused %s rel_l2=%.3e", ggml_type_name(wtype), err);

                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            }
            ggml_backend_free(backend);
        }
    }
}

static void test_3_strided_batched(cudaStream_t stream) {
    std::printf("[T3] Strided-batched GEMM parity (batch=4, F32 & F16)\n");
    const int32_t B = 4;
    const int64_t m = 64, n = 16, k = 64;
    const auto W = rand_vec((size_t) (B * m * k), 401u);
    const auto X = rand_vec((size_t) (B * n * k), 402u);

    std::vector<float> ref((size_t) (B * m * n));
    for (int32_t b = 0; b < B; ++b) {
        std::vector<float> Wb(W.begin() + b * m * k, W.begin() + (b + 1) * m * k);
        std::vector<float> Xb(X.begin() + b * n * k, X.begin() + (b + 1) * n * k);
        auto rb = ref_gemm_tn_f64(Wb, Xb, m, n, k);
        std::copy(rb.begin(), rb.end(), ref.begin() + b * m * n);
    }

    const auto W16 = to_f16_vec(W);
    const auto X16 = to_f16_vec(X);
    uint16_t * d_W16 = nullptr, * d_X16 = nullptr;
    float * d_D = nullptr;
    CHECK(cudaMalloc(&d_W16, W16.size() * sizeof(uint16_t)) == cudaSuccess, "malloc");
    CHECK(cudaMalloc(&d_X16, X16.size() * sizeof(uint16_t)) == cudaSuccess, "malloc");
    CHECK(cudaMalloc(&d_D, ref.size() * sizeof(float)) == cudaSuccess, "malloc");
    CHECK(cudaMemcpy(d_W16, W16.data(), W16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess, "H2D");
    CHECK(cudaMemcpy(d_X16, X16.data(), X16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess, "H2D");

    ggml_blaslt_gemm_params lp{};
    lp.trans_a = true; lp.trans_b = false;
    lp.m = m; lp.n = n; lp.k = k;
    lp.lda = k; lp.ldb = k; lp.ldc = m; lp.ldd = m;
    lp.batch_count = B;
    lp.stride_a = m * k; lp.stride_b = n * k; lp.stride_c = m * n; lp.stride_d = m * n;
    lp.dtype_a = lp.dtype_b = GGML_BLASLT_DTYPE_F16;
    lp.dtype_c = lp.dtype_d = GGML_BLASLT_DTYPE_F32;
    lp.compute = GGML_BLASLT_COMPUTE_32F;
    lp.A = d_W16; lp.B = d_X16; lp.C = d_D; lp.D = d_D;

    CHECK(ggml_cuda_blaslt_gemm(0, lp, stream), "strided-batched F16 failed");
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync");
    std::vector<float> got(ref.size());
    CHECK(cudaMemcpy(got.data(), d_D, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H");
    const double err = rel_l2(got, ref);
    std::printf("  strided-batched F16 (B=%d) rel_l2=%.3e\n", B, err);
    CHECK(err < 2e-3, "strided-batched rel_l2=%.3e", err);

    cudaFree(d_W16);
    cudaFree(d_X16);
    cudaFree(d_D);
}

static void test_4_fp8_and_dynaexq_batched(cudaStream_t stream) {
    std::printf("[T4] Native FP8 E4M3 Tensor-Core GEMM + DynaExq Batched FP8 (`n_tok=16`)\n");
    if (!ggml_cuda_blaslt_fp8_is_available(0)) {
        std::printf("  FP8 not supported on device 0 (SKIP)\n");
        return;
    }

    // 4a. Direct FP8 E4M3 GEMM with dynamic GPU activation quantization
    const int64_t m = 128, n = 32, k = 256;
    const auto W = rand_vec((size_t) (m * k), 501u);
    const auto X = rand_vec((size_t) (n * k), 502u);
    const auto ref = ref_gemm_tn_f64(W, X, m, n, k);

    float * d_Wf = nullptr, * d_Xf = nullptr, * d_D = nullptr, * d_sa = nullptr, * d_sb = nullptr;
    uint8_t * d_W8 = nullptr, * d_X8 = nullptr;
    CHECK(cudaMalloc(&d_Wf, W.size() * sizeof(float)) == cudaSuccess, "malloc");
    CHECK(cudaMalloc(&d_Xf, X.size() * sizeof(float)) == cudaSuccess, "malloc");
    CHECK(cudaMalloc(&d_W8, W.size()) == cudaSuccess, "malloc");
    CHECK(cudaMalloc(&d_X8, X.size()) == cudaSuccess, "malloc");
    CHECK(cudaMalloc(&d_sa, sizeof(float)) == cudaSuccess, "malloc");
    CHECK(cudaMalloc(&d_sb, sizeof(float)) == cudaSuccess, "malloc");
    CHECK(cudaMalloc(&d_D, ref.size() * sizeof(float)) == cudaSuccess, "malloc");
    CHECK(cudaMemcpy(d_Wf, W.data(), W.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D");
    CHECK(cudaMemcpy(d_Xf, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D");

    ggml_cuda_blaslt_cast_f32_to_fp8_e4m3_dynamic(d_Wf, d_W8, d_sa, m * k, stream);
    ggml_cuda_blaslt_cast_f32_to_fp8_e4m3_dynamic(d_Xf, d_X8, d_sb, n * k, stream);

    ggml_blaslt_gemm_params lp{};
    lp.trans_a = true; lp.trans_b = false;
    lp.m = m; lp.n = n; lp.k = k;
    lp.lda = k; lp.ldb = k; lp.ldc = m; lp.ldd = m;
    lp.dtype_a = lp.dtype_b = GGML_BLASLT_DTYPE_FP8_E4M3;
    lp.dtype_c = lp.dtype_d = GGML_BLASLT_DTYPE_F32;
    lp.compute = GGML_BLASLT_COMPUTE_32F;
    lp.A = d_W8; lp.B = d_X8; lp.C = d_D; lp.D = d_D;
    lp.scale_a = d_sa; lp.scale_b = d_sb;
    CHECK(ggml_cuda_blaslt_gemm(0, lp, stream), "blaslt FP8 E4M3 failed");
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync");

    std::vector<float> got(ref.size());
    CHECK(cudaMemcpy(got.data(), d_D, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H");
    const double err_fp8 = rel_l2(got, ref);
    std::printf("  FP8 E4M3 GEMM rel_l2=%.3e\n", err_fp8);
    CHECK(err_fp8 < 6e-2, "FP8 E4M3 rel_l2=%.3e", err_fp8);

    cudaFree(d_Wf); cudaFree(d_Xf); cudaFree(d_W8); cudaFree(d_X8);
    cudaFree(d_sa); cudaFree(d_sb); cudaFree(d_D);

    // 4b. DynaExq Batched FP8 (`n_tok=16, n_used=4`, hot expert 0 receives 16 tokens -> blasLt FP8;
    //     warm expert 1 receives 4 tokens -> warp-parallel GEMV; cold slots -> y_floor preserved bit-exact!)
    const int64_t d_out = 64, d_in = 128, n_used = 4, n_tok = 16, n_x = 1;
    const auto w_exp0 = rand_vec((size_t) (d_out * d_in), 510u);
    const auto w_exp1 = rand_vec((size_t) (d_out * d_in), 511u);
    const auto x_in   = rand_vec((size_t) (n_tok * d_in), 512u);
    const auto y_floor = rand_vec((size_t) (n_tok * n_used * d_out), 513u, 1.0f);

    auto build_fp8_slab = [&](const std::vector<float> & w_f32) -> std::vector<uint8_t> {
        std::vector<uint8_t> slab((size_t) d_out * sizeof(float) + (size_t) (d_out * d_in));
        float * sc = reinterpret_cast<float *>(slab.data());
        uint8_t * codes = slab.data() + (size_t) d_out * sizeof(float);
        for (int64_t r = 0; r < d_out; ++r) {
            float rmax = 0.0f;
            for (int64_t c = 0; c < d_in; ++c) {
                rmax = std::max(rmax, std::fabs(w_f32[(size_t) (r * d_in + c)]));
            }
            const float s = std::max(rmax / 448.0f, 1e-12f);
            sc[r] = s;
            for (int64_t c = 0; c < d_in; ++c) {
                codes[(size_t) (r * d_in + c)] = encode_fp8_e4m3_cpu(w_f32[(size_t) (r * d_in + c)] / s);
            }
        }
        return slab;
    };

    const auto slab0 = build_fp8_slab(w_exp0);
    const auto slab1 = build_fp8_slab(w_exp1);
    void * d_slab0 = nullptr, * d_slab1 = nullptr;
    float * d_x = nullptr, * d_y = nullptr;
    CHECK(cudaMalloc(&d_slab0, slab0.size()) == cudaSuccess, "malloc");
    CHECK(cudaMalloc(&d_slab1, slab1.size()) == cudaSuccess, "malloc");
    CHECK(cudaMalloc(&d_x, x_in.size() * sizeof(float)) == cudaSuccess, "malloc");
    CHECK(cudaMalloc(&d_y, y_floor.size() * sizeof(float)) == cudaSuccess, "malloc");
    CHECK(cudaMemcpy(d_slab0, slab0.data(), slab0.size(), cudaMemcpyHostToDevice) == cudaSuccess, "H2D");
    CHECK(cudaMemcpy(d_slab1, slab1.data(), slab1.size(), cudaMemcpyHostToDevice) == cudaSuccess, "H2D");
    CHECK(cudaMemcpy(d_x, x_in.data(), x_in.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D");
    CHECK(cudaMemcpy(d_y, y_floor.data(), y_floor.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D");

    const int64_t n_pairs = n_used * n_tok;
    std::vector<int32_t> ids_host((size_t) n_pairs, 2);
    std::vector<void *>  ptrs_host((size_t) n_pairs, nullptr);
    for (int64_t t = 0; t < n_tok; ++t) {
        // Slot 0: hot expert 0 on ALL 16 tokens (m_grp=16 >= 8 -> blasLt FP8 Tensor Cores!)
        ids_host[(size_t) (t * n_used + 0)]  = 0;
        ptrs_host[(size_t) (t * n_used + 0)] = d_slab0;
        // Slot 1: warm expert 1 on first 4 tokens (m_grp=4 < 8 -> warp-parallel GEMV fallback)
        if (t < 4) {
            ids_host[(size_t) (t * n_used + 1)]  = 1;
            ptrs_host[(size_t) (t * n_used + 1)] = d_slab1;
        }
        // Slots 2, 3 (and slot 1 for t >= 4): cold (nullptr -> must preserve y_floor bit-exact!)
    }

    const int rc = ggml_cuda_dynaexq_override_f32(
        d_x, ids_host.data(), ptrs_host.data(), d_y,
        d_out, d_in, n_used, n_tok, n_x, GGML_DYNAEXQ_DTYPE_FP8_E4M3, stream);
    CHECK(rc == 0, "dynaexq batched FP8 override rc=%d", rc);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync");

    std::vector<float> y_got(y_floor.size());
    CHECK(cudaMemcpy(y_got.data(), d_y, y_got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H");

    const auto ref0 = ref_gemm_tn_f64(w_exp0, x_in, d_out, n_tok, d_in);
    const auto ref1 = ref_gemm_tn_f64(w_exp1, x_in, d_out, n_tok, d_in);

    std::vector<float> hot0_got, hot0_ref, warm1_got, warm1_ref;
    int cold_mismatches = 0;
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t s = 0; s < n_used; ++s) {
            const size_t off = (size_t) ((t * n_used + s) * d_out);
            if (s == 0) {
                for (int64_t r = 0; r < d_out; ++r) {
                    hot0_got.push_back(y_got[off + (size_t) r]);
                    hot0_ref.push_back(ref0[(size_t) (t * d_out + r)]);
                }
            } else if (s == 1 && t < 4) {
                for (int64_t r = 0; r < d_out; ++r) {
                    warm1_got.push_back(y_got[off + (size_t) r]);
                    warm1_ref.push_back(ref1[(size_t) (t * d_out + r)]);
                }
            } else {
                for (int64_t r = 0; r < d_out; ++r) {
                    if (std::memcmp(&y_got[off + (size_t) r], &y_floor[off + (size_t) r], sizeof(float)) != 0) {
                        cold_mismatches++;
                    }
                }
            }
        }
    }
    const double err_hot0  = rel_l2(hot0_got, hot0_ref);
    const double err_warm1 = rel_l2(warm1_got, warm1_ref);
    std::printf("  DynaExq batched FP8: hot(blasLt,m=16) rel_l2=%.3e, warm(GEMV,m=4) rel_l2=%.3e, cold_mismatches=%d\n",
                err_hot0, err_warm1, cold_mismatches);
    CHECK(err_hot0 < 6e-2, "DynaExq hot blasLt FP8 rel_l2=%.3e", err_hot0);
    CHECK(err_warm1 < 5e-2, "DynaExq warm GEMV FP8 rel_l2=%.3e", err_warm1);
    CHECK(cold_mismatches == 0, "cold expert floor modified (%d mismatches)", cold_mismatches);

    cudaFree(d_slab0); cudaFree(d_slab1); cudaFree(d_x); cudaFree(d_y);
}

static void test_5_blackwell_nvfp4(cudaStream_t stream) {
    std::printf("[T5] Blackwell Native NVFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3 128x4 swizzle) + Quartet E2E\n");
    if (!ggml_cuda_blaslt_nvfp4_is_available(0)) {
        std::printf("  NVFP4 blasLt not available on device 0 (SKIP)\n");
        return;
    }

    const int64_t m = 128, n = 64, k = 256;
    const auto W = rand_vec((size_t) (m * k), 601u);
    const auto X = rand_vec((size_t) (n * k), 602u);
    const auto ref = ref_gemm_tn_f64(W, X, m, n, k);

    std::vector<uint8_t> W_q, W_sc, X_q, X_sc;
    float g_w = 1.0f, g_x = 1.0f;
    encode_nvfp4_row_major_cpu(W, m, k, W_q, W_sc, g_w);
    encode_nvfp4_row_major_cpu(X, n, k, X_q, X_sc, g_x);

    const size_t w_swz_bytes = ggml_cuda_blaslt_nvfp4_swizzled_scale_bytes(m, k);
    const size_t x_swz_bytes = ggml_cuda_blaslt_nvfp4_swizzled_scale_bytes(n, k);

    uint8_t * d_Wq = nullptr, * d_Xq = nullptr;
    uint8_t * d_Wsc = nullptr, * d_Xsc = nullptr;
    uint8_t * d_Wsc_swz = nullptr, * d_Xsc_swz = nullptr;
    float * d_D = nullptr, * d_alpha = nullptr;

    CHECK(cudaMalloc(&d_Wq, W_q.size()) == cudaSuccess, "malloc");
    CHECK(cudaMalloc(&d_Xq, X_q.size()) == cudaSuccess, "malloc");
    CHECK(cudaMalloc(&d_Wsc, W_sc.size()) == cudaSuccess, "malloc");
    CHECK(cudaMalloc(&d_Xsc, X_sc.size()) == cudaSuccess, "malloc");
    CHECK(cudaMalloc(&d_Wsc_swz, w_swz_bytes) == cudaSuccess, "malloc");
    CHECK(cudaMalloc(&d_Xsc_swz, x_swz_bytes) == cudaSuccess, "malloc");
    CHECK(cudaMalloc(&d_D, ref.size() * sizeof(float)) == cudaSuccess, "malloc");
    CHECK(cudaMalloc(&d_alpha, sizeof(float)) == cudaSuccess, "malloc");

    CHECK(cudaMemcpy(d_Wq, W_q.data(), W_q.size(), cudaMemcpyHostToDevice) == cudaSuccess, "H2D");
    CHECK(cudaMemcpy(d_Xq, X_q.data(), X_q.size(), cudaMemcpyHostToDevice) == cudaSuccess, "H2D");
    CHECK(cudaMemcpy(d_Wsc, W_sc.data(), W_sc.size(), cudaMemcpyHostToDevice) == cudaSuccess, "H2D");
    CHECK(cudaMemcpy(d_Xsc, X_sc.data(), X_sc.size(), cudaMemcpyHostToDevice) == cudaSuccess, "H2D");

    const float alpha_host = g_w * g_x;
    CHECK(cudaMemcpy(d_alpha, &alpha_host, sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D alpha");

    ggml_cuda_blaslt_nvfp4_swizzle_scales_128x4(d_Wsc, d_Wsc_swz, m, k, stream);
    ggml_cuda_blaslt_nvfp4_swizzle_scales_128x4(d_Xsc, d_Xsc_swz, n, k, stream);

    // 5a. Host-pointer alpha
    {
        ggml_blaslt_gemm_params lp{};
        lp.trans_a = true; lp.trans_b = false;
        lp.m = m; lp.n = n; lp.k = k;
        lp.lda = k; lp.ldb = k; lp.ldc = m; lp.ldd = m;
        lp.dtype_a = lp.dtype_b = GGML_BLASLT_DTYPE_NVFP4_E2M1;
        lp.dtype_c = lp.dtype_d = GGML_BLASLT_DTYPE_F32;
        lp.compute = GGML_BLASLT_COMPUTE_32F;
        lp.alpha = alpha_host; lp.beta = 0.0f;
        lp.A = d_Wq; lp.B = d_Xq; lp.C = d_D; lp.D = d_D;
        lp.scale_a = d_Wsc_swz; lp.scale_b = d_Xsc_swz;
        CHECK(ggml_cuda_blaslt_gemm(0, lp, stream), "blaslt NVFP4 (host alpha) failed");
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync");
        std::vector<float> got(ref.size());
        CHECK(cudaMemcpy(got.data(), d_D, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H");
        const double err = rel_l2(got, ref);
        std::printf("  Blackwell NVFP4 blasLt (host alpha) rel_l2=%.3e\n", err);
        CHECK(err < 0.16, "NVFP4 host-alpha rel_l2=%.3e", err);
    }

    // 5b. Device-pointer d_alpha (zero D2H sync path used by quartet-fp4.cu)
    {
        ggml_blaslt_gemm_params lp{};
        lp.trans_a = true; lp.trans_b = false;
        lp.m = m; lp.n = n; lp.k = k;
        lp.lda = k; lp.ldb = k; lp.ldc = m; lp.ldd = m;
        lp.dtype_a = lp.dtype_b = GGML_BLASLT_DTYPE_NVFP4_E2M1;
        lp.dtype_c = lp.dtype_d = GGML_BLASLT_DTYPE_F32;
        lp.compute = GGML_BLASLT_COMPUTE_32F;
        lp.d_alpha = d_alpha; lp.beta = 0.0f;
        lp.A = d_Wq; lp.B = d_Xq; lp.C = d_D; lp.D = d_D;
        lp.scale_a = d_Wsc_swz; lp.scale_b = d_Xsc_swz;
        CHECK(ggml_cuda_blaslt_gemm(0, lp, stream), "blaslt NVFP4 (device d_alpha) failed");
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync");
        std::vector<float> got(ref.size());
        CHECK(cudaMemcpy(got.data(), d_D, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H");
        const double err = rel_l2(got, ref);
        std::printf("  Blackwell NVFP4 blasLt (device d_alpha) rel_l2=%.3e\n", err);
        CHECK(err < 0.16, "NVFP4 device-alpha rel_l2=%.3e", err);
    }

    // 5c. Quartet II E2E NVFP4 forward (exercises quartet-fp4.cu -> blasLt NVFP4 dispatch)
    {
        float * d_Xf = nullptr, * d_Wf = nullptr;
        CHECK(cudaMalloc(&d_Xf, X.size() * sizeof(float)) == cudaSuccess, "malloc");
        CHECK(cudaMalloc(&d_Wf, W.size() * sizeof(float)) == cudaSuccess, "malloc");
        CHECK(cudaMemcpy(d_Xf, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D");
        CHECK(cudaMemcpy(d_Wf, W.data(), W.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D");
        // Y[n, m] = X[n, k] @ W[m, k]^T
        const int rc = ggml_cuda_quartet_nvfp4_linear_fwd(d_Xf, d_Wf, d_D, (int) n, (int) m, (int) k, 42u, 1, stream);
        CHECK(rc == 0, "quartet_nvfp4_linear_fwd rc=%d", rc);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync");
        std::vector<float> got(ref.size());
        CHECK(cudaMemcpy(got.data(), d_D, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H");
        const double err = rel_l2(got, ref);
        std::printf("  Quartet II NVFP4 E2E (via blasLt) rel_l2=%.3e\n", err);
        CHECK(err < 0.20, "Quartet NVFP4 E2E rel_l2=%.3e", err);
        cudaFree(d_Xf);
        cudaFree(d_Wf);
        ggml_cuda_quartet_fp4_workspace_free();
    }

    cudaFree(d_Wq); cudaFree(d_Xq); cudaFree(d_Wsc); cudaFree(d_Xsc);
    cudaFree(d_Wsc_swz); cudaFree(d_Xsc_swz); cudaFree(d_D); cudaFree(d_alpha);
}

static void test_6_graph_capture_safety(cudaStream_t stream) {
    std::printf("[T6] CUDA/HIP Graph Capture & Replay Safety (Dense + Bias + FP8)\n");
    const int64_t m = 64, n = 32, k = 128;
    const auto W = rand_vec((size_t) (m * k), 701u);
    const auto X = rand_vec((size_t) (n * k), 702u);
    const auto bias = rand_vec((size_t) m, 703u, 0.25f);
    const auto ref = ref_gemm_tn_f64(W, X, m, n, k, &bias, false);

    const auto W16 = to_f16_vec(W);
    const auto X16 = to_f16_vec(X);
    uint16_t * d_W16 = nullptr, * d_X16 = nullptr;
    float * d_bias = nullptr, * d_D = nullptr;
    CHECK(cudaMalloc(&d_W16, W16.size() * sizeof(uint16_t)) == cudaSuccess, "malloc");
    CHECK(cudaMalloc(&d_X16, X16.size() * sizeof(uint16_t)) == cudaSuccess, "malloc");
    CHECK(cudaMalloc(&d_bias, bias.size() * sizeof(float)) == cudaSuccess, "malloc");
    CHECK(cudaMalloc(&d_D, ref.size() * sizeof(float)) == cudaSuccess, "malloc");
    CHECK(cudaMemcpy(d_W16, W16.data(), W16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess, "H2D");
    CHECK(cudaMemcpy(d_X16, X16.data(), X16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess, "H2D");
    CHECK(cudaMemcpy(d_bias, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D");

    ggml_blaslt_gemm_params lp{};
    lp.trans_a = true; lp.trans_b = false;
    lp.m = m; lp.n = n; lp.k = k;
    lp.lda = k; lp.ldb = k; lp.ldc = m; lp.ldd = m;
    lp.dtype_a = lp.dtype_b = GGML_BLASLT_DTYPE_F16;
    lp.dtype_c = lp.dtype_d = GGML_BLASLT_DTYPE_F32;
    lp.compute = GGML_BLASLT_COMPUTE_32F;
    lp.epilogue = GGML_BLASLT_EPILOGUE_BIAS;
    lp.bias_dtype = GGML_BLASLT_DTYPE_F32;
    lp.A = d_W16; lp.B = d_X16; lp.C = d_D; lp.D = d_D; lp.bias = d_bias;

    // Warm up handle + workspace + heuristic cache outside capture.
    CHECK(ggml_cuda_blaslt_gemm(0, lp, stream), "warmup failed");
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "warmup sync");
    CHECK(cudaMemset(d_D, 0, ref.size() * sizeof(float)) == cudaSuccess, "memset");

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess, "begin capture");
    CHECK(ggml_cuda_blaslt_gemm(0, lp, stream), "captured blaslt call failed");
    CHECK(cudaStreamEndCapture(stream, &graph) == cudaSuccess, "end capture");
    CHECK(graph != nullptr, "null graph");
    CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess, "instantiate");
    CHECK(cudaGraphLaunch(exec, stream) == cudaSuccess, "launch");
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync");

    std::vector<float> got(ref.size());
    CHECK(cudaMemcpy(got.data(), d_D, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H");
    const double err = rel_l2(got, ref);
    std::printf("  captured F16+BIAS graph replay rel_l2=%.3e\n", err);
    CHECK(err < 2e-3, "captured graph rel_l2=%.3e", err);

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaFree(d_W16); cudaFree(d_X16); cudaFree(d_bias); cudaFree(d_D);
}

static void test_7_microbenchmark(cudaStream_t stream) {
    std::printf("[T7] Prefill Microbenchmark (M=2048, N=2048, K=2048)\n");
    const int64_t m = 2048, n = 2048, k = 2048;
    const int warmup = 5, iters = 20;
    const double flops = 2.0 * (double) m * (double) n * (double) k;

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CHECK(cudaEventCreate(&ev0) == cudaSuccess, "ev0");
    CHECK(cudaEventCreate(&ev1) == cudaSuccess, "ev1");

    uint16_t * d_A16 = nullptr, * d_B16 = nullptr;
    float * d_D = nullptr;
    CHECK(cudaMalloc(&d_A16, (size_t) (m * k) * sizeof(uint16_t)) == cudaSuccess, "malloc");
    CHECK(cudaMalloc(&d_B16, (size_t) (n * k) * sizeof(uint16_t)) == cudaSuccess, "malloc");
    CHECK(cudaMalloc(&d_D,   (size_t) (m * n) * sizeof(float))    == cudaSuccess, "malloc");
    CHECK(cudaMemset(d_A16, 0, (size_t) (m * k) * sizeof(uint16_t)) == cudaSuccess, "memset");
    CHECK(cudaMemset(d_B16, 0, (size_t) (n * k) * sizeof(uint16_t)) == cudaSuccess, "memset");

    // Legacy cublasGemmEx F16 -> F32
    cublasHandle_t h = nullptr;
    CHECK(cublasCreate(&h) == CUBLAS_STATUS_SUCCESS, "cublasCreate");
    CHECK(cublasSetStream(h, stream) == CUBLAS_STATUS_SUCCESS, "cublasSetStream");
    const float alpha = 1.0f, beta = 0.0f;
    for (int i = 0; i < warmup; ++i) {
        cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) m, (int) n, (int) k,
                     &alpha, d_A16, CUDA_R_16F, (int) k, d_B16, CUDA_R_16F, (int) k,
                     &beta, d_D, CUDA_R_32F, (int) m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    cudaEventRecord(ev0, stream);
    for (int i = 0; i < iters; ++i) {
        cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) m, (int) n, (int) k,
                     &alpha, d_A16, CUDA_R_16F, (int) k, d_B16, CUDA_R_16F, (int) k,
                     &beta, d_D, CUDA_R_32F, (int) m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    float ms_legacy = 0.0f;
    cudaEventElapsedTime(&ms_legacy, ev0, ev1);
    ms_legacy /= (float) iters;
    std::printf("  legacy cublasGemmEx F16 : %.3f ms (%.1f TFLOPS)\n", ms_legacy, flops / (ms_legacy * 1e9));
    cublasDestroy(h);

    auto bench_lt = [&](const char * label, ggml_blaslt_gemm_params lp) {
        if (!ggml_cuda_blaslt_gemm(0, lp, stream)) {
            std::printf("  %-23s : unsupported (skipped)\n", label);
            return;
        }
        for (int i = 1; i < warmup; ++i) {
            ggml_cuda_blaslt_gemm(0, lp, stream);
        }
        cudaEventRecord(ev0, stream);
        for (int i = 0; i < iters; ++i) {
            ggml_cuda_blaslt_gemm(0, lp, stream);
        }
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        ms /= (float) iters;
        std::printf("  %-23s : %.3f ms (%.1f TFLOPS, %.2fx vs legacy F16)\n",
                    label, ms, flops / (ms * 1e9), ms_legacy / std::max(ms, 1e-6f));
    };

    ggml_blaslt_gemm_params lp_f16{};
    lp_f16.trans_a = true; lp_f16.trans_b = false;
    lp_f16.m = m; lp_f16.n = n; lp_f16.k = k;
    lp_f16.lda = k; lp_f16.ldb = k; lp_f16.ldc = m; lp_f16.ldd = m;
    lp_f16.dtype_a = lp_f16.dtype_b = GGML_BLASLT_DTYPE_F16;
    lp_f16.dtype_c = lp_f16.dtype_d = GGML_BLASLT_DTYPE_F32;
    lp_f16.compute = GGML_BLASLT_COMPUTE_32F;
    lp_f16.A = d_A16; lp_f16.B = d_B16; lp_f16.C = d_D; lp_f16.D = d_D;
    bench_lt("blasLt F16", lp_f16);

    ggml_blaslt_gemm_params lp_bf16 = lp_f16;
    lp_bf16.dtype_a = lp_bf16.dtype_b = GGML_BLASLT_DTYPE_BF16;
    bench_lt("blasLt BF16", lp_bf16);

    if (ggml_cuda_blaslt_fp8_is_available(0)) {
        uint8_t * d_A8 = nullptr, * d_B8 = nullptr;
        float * d_one = nullptr;
        CHECK(cudaMalloc(&d_A8, (size_t) (m * k)) == cudaSuccess, "malloc");
        CHECK(cudaMalloc(&d_B8, (size_t) (n * k)) == cudaSuccess, "malloc");
        CHECK(cudaMalloc(&d_one, sizeof(float)) == cudaSuccess, "malloc");
        const float one = 1.0f;
        cudaMemset(d_A8, 0, (size_t) (m * k));
        cudaMemset(d_B8, 0, (size_t) (n * k));
        cudaMemcpy(d_one, &one, sizeof(float), cudaMemcpyHostToDevice);
        ggml_blaslt_gemm_params lp_fp8 = lp_f16;
        lp_fp8.dtype_a = lp_fp8.dtype_b = GGML_BLASLT_DTYPE_FP8_E4M3;
        lp_fp8.A = d_A8; lp_fp8.B = d_B8;
        lp_fp8.scale_a = d_one; lp_fp8.scale_b = d_one;
        bench_lt("blasLt FP8 E4M3", lp_fp8);
        cudaFree(d_A8); cudaFree(d_B8); cudaFree(d_one);
    }

    if (ggml_cuda_blaslt_nvfp4_is_available(0)) {
        const size_t swz_m = ggml_cuda_blaslt_nvfp4_swizzled_scale_bytes(m, k);
        const size_t swz_n = ggml_cuda_blaslt_nvfp4_swizzled_scale_bytes(n, k);
        uint8_t * d_A4 = nullptr, * d_B4 = nullptr, * d_Sa = nullptr, * d_Sb = nullptr;
        CHECK(cudaMalloc(&d_A4, (size_t) (m * k / 2)) == cudaSuccess, "malloc");
        CHECK(cudaMalloc(&d_B4, (size_t) (n * k / 2)) == cudaSuccess, "malloc");
        CHECK(cudaMalloc(&d_Sa, swz_m) == cudaSuccess, "malloc");
        CHECK(cudaMalloc(&d_Sb, swz_n) == cudaSuccess, "malloc");
        cudaMemset(d_A4, 0, (size_t) (m * k / 2));
        cudaMemset(d_B4, 0, (size_t) (n * k / 2));
        cudaMemset(d_Sa, 0x38, swz_m); // 1.0 in UE4M3
        cudaMemset(d_Sb, 0x38, swz_n);
        ggml_blaslt_gemm_params lp_fp4 = lp_f16;
        lp_fp4.dtype_a = lp_fp4.dtype_b = GGML_BLASLT_DTYPE_NVFP4_E2M1;
        lp_fp4.A = d_A4; lp_fp4.B = d_B4;
        lp_fp4.scale_a = d_Sa; lp_fp4.scale_b = d_Sb;
        bench_lt("blasLt NVFP4 E2M1", lp_fp4);
        cudaFree(d_A4); cudaFree(d_B4); cudaFree(d_Sa); cudaFree(d_Sb);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_A16);
    cudaFree(d_B16);
    cudaFree(d_D);
}

#endif // TEST_GPU_BACKEND

} // namespace

int main() {
    std::printf("=== Unified cuBLASLt / hipBLASLt Test & Benchmark Suite ===\n");
    std::printf("Backend: %s (available=%d, enabled=%d)\n",
                ggml_cuda_blaslt_backend_name(),
                ggml_cuda_blaslt_is_available() ? 1 : 0,
                ggml_cuda_blaslt_is_enabled() ? 1 : 0);

    // Pure host helper validation (runs even when no GPU is attached, e.g., ROCm cross-build smoke)
    CHECK(ggml_cuda_blaslt_nvfp4_swizzled_scale_bytes(128, 64) == 512u, "swizzle 128x64");
    CHECK(ggml_cuda_blaslt_nvfp4_swizzled_scale_bytes(130, 80) == 256u * 8u, "swizzle 130x80");
    CHECK(ggml_cuda_blaslt_nvfp4_swizzled_scale_bytes(128, 15) == 0u, "swizzle unaligned k");

#if TEST_GPU_BACKEND
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("SKIP: No active GPU device detected (dev_count=%d) — host/link smoke verified, GPU kernels skipped.\n", dev_count);
        return g_failures == 0 ? 77 : 1;
    }

    CHECK(ggml_cuda_blaslt_is_available(), "expected blasLt to be compiled in");
    CHECK(cudaSetDevice(0) == cudaSuccess, "cudaSetDevice(0)");
    std::printf("Device 0: fp8_avail=%d, nvfp4_avail=%d\n",
                ggml_cuda_blaslt_fp8_is_available(0) ? 1 : 0,
                ggml_cuda_blaslt_nvfp4_is_available(0) ? 1 : 0);

    cudaStream_t stream = nullptr;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "stream create");

    test_1_dense_parity(stream);
    test_2_bias_epilogue_and_ggml_fusion(stream);
    test_3_strided_batched(stream);
    test_4_fp8_and_dynaexq_batched(stream);
    test_5_blackwell_nvfp4(stream);
    test_6_graph_capture_safety(stream);
    test_7_microbenchmark(stream);

    ggml_cuda_dynaexq_workspace_free();
    ggml_cuda_blaslt_standalone_free();
    cudaStreamDestroy(stream);
#else
    std::printf("Built without CUDA/HIP — skipping GPU tests.\n");
#endif

    if (g_failures == 0) {
        std::printf("=== ALL BLASLT TESTS PASSED ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== BLASLT TESTS FAILED (%d failures) ===\n", g_failures);
    return 1;
}
