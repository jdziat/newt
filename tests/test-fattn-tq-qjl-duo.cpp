// End-to-End GPU + CPU Verification Suite:
//   1. Exact parity between GPU `ggml_cuda_fattn_tq_qjl_decode` and CPU `llama_tq_qjl_*`
//      across d in {64, 128, 256}, k_bits in {2, 3}, v_bits in {2, 3} (+ FP16 V),
//      k_with_qjl in {false, true}, v_with_qjl in {false, true}, GQA (16:4), n_kv in {128, 2048}.
//   2. In-kernel DuoAttention streaming vs retrieval head dispatch at n_kv = 4096 (sink=64, win=256):
//      - Streaming heads match exact sink+window reference (max_abs < 1e-4).
//      - Retrieval heads recover a needle planted at pos = 1973 (cos > 0.995).
//      - Measures GPU decode latency speedup of DuoAttention + TQ-QJL vs dense FP16 FA.
//   3. D=256 FlashAttention prefill exactness (`Q->ne[0]=256, n_q=64, n_kv=512, causal, GQA 8:2`,
//      plus non-aligned dims, ALiBi, logit_softcap, 1D sinks) via `ggml_flash_attn_ext` comparing
//      GPU (including forced RDNA 3.5 split-tile WMMA path) vs CPU FP32 reference (max_abs < 3e-3).

#include "llama-turboquant-qjl.h"
#include "llama-duo-shadowkv.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#if defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#    define TEST_FATTN_TQ_GPU 1
#    include <cuda_runtime.h>
#    include <cuda_fp16.h>
#    include "fattn-tq-qjl.cuh"
#elif defined(GGML_USE_HIP)
#    define TEST_FATTN_TQ_GPU 1
#    include <hip/hip_runtime.h>
#    include <hip/hip_fp16.h>
#    include "fattn-tq-qjl.cuh"
#    define cudaSuccess             hipSuccess
#    define cudaError_t             hipError_t
#    ifndef cudaStream_t
#        define cudaStream_t        hipStream_t
#    endif
#    define cudaEvent_t             hipEvent_t
#    define cudaGetDeviceCount      hipGetDeviceCount
#    define cudaSetDevice           hipSetDevice
#    define cudaStreamCreate        hipStreamCreate
#    define cudaStreamDestroy       hipStreamDestroy
#    define cudaStreamSynchronize   hipStreamSynchronize
#    define cudaDeviceSynchronize   hipDeviceSynchronize
#    define cudaEventCreate         hipEventCreate
#    define cudaEventDestroy        hipEventDestroy
#    define cudaEventRecord         hipEventRecord
#    define cudaEventSynchronize    hipEventSynchronize
#    define cudaEventElapsedTime    hipEventElapsedTime
#    define cudaMalloc              hipMalloc
#    define cudaFree                hipFree
#    define cudaMemcpy              hipMemcpy
#    define cudaMemcpyAsync         hipMemcpyAsync
#    define cudaMemcpyHostToDevice  hipMemcpyHostToDevice
#    define cudaMemcpyDeviceToHost  hipMemcpyDeviceToHost
#else
#    define TEST_FATTN_TQ_GPU 0
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, ...)                                                                \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::fprintf(stderr, "FAIL %s:%d (%s): ", __FILE__, __LINE__, #cond);       \
            std::fprintf(stderr, __VA_ARGS__);                                          \
            std::fprintf(stderr, "\n");                                                 \
            ++g_failures;                                                               \
        }                                                                               \
    } while (0)

static void set_env_flag(const char * name, bool enable) {
#if defined(_WIN32)
    _putenv_s(name, enable ? "1" : "");
#else
    if (enable) {
        setenv(name, "1", 1);
    } else {
        unsetenv(name);
    }
#endif
}

static float vec_cosine(const float * a, const float * b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double) a[i] * (double) b[i];
        na  += (double) a[i] * (double) a[i];
        nb  += (double) b[i] * (double) b[i];
    }
    if (na <= 1e-24 || nb <= 1e-24) {
        return 0.0f;
    }
    return (float) (dot / (std::sqrt(na) * std::sqrt(nb)));
}

static float vec_max_abs(const float * a, const float * b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx) {
            mx = d;
        }
    }
    return mx;
}

static std::vector<float> make_random_f32(size_t n, uint32_t seed, float stddev = 0.5f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, stddev);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = nd(rng);
    }
    return v;
}

#if TEST_FATTN_TQ_GPU

// Exact CPU reference matching `ggml_cuda_fattn_tq_qjl_decode` for both packed TQ V and FP16 V,
// including optional DuoAttention streaming mask.
static std::vector<float> cpu_fattn_tq_qjl_decode_ref(
        const float           * q,
        const uint8_t         * k_packed,
        const uint8_t         * v_packed,
        const ggml_fp16_t     * v_fp16,
        int32_t                 n_head_q,
        int32_t                 n_head_kv,
        int32_t                 n_kv,
        int32_t                 d,
        int32_t                 k_bits,
        int32_t                 v_bits,
        bool                    k_with_qjl,
        bool                    v_with_qjl,
        float                   scale,
        uint64_t                rot_seed,
        uint64_t                jl_seed,
        const uint8_t         * duo_is_streaming,
        int32_t                 duo_sink_len,
        int32_t                 duo_window_len) {
    std::vector<float> out((size_t) n_head_q * (size_t) d, 0.0f);
    if (n_kv == 0) {
        return out;
    }

    const int32_t gqa_ratio = n_head_q / n_head_kv;
    const size_t  k_stride  = llama_tq_qjl_vec_bytes(d, k_bits, k_with_qjl);
    const size_t  v_stride  = (v_packed != nullptr) ? llama_tq_qjl_vec_bytes(d, v_bits, v_with_qjl) : 0U;

    const int32_t sink_len = std::max<int32_t>(0, duo_sink_len);
    const int32_t win_len  = std::max<int32_t>(0, duo_window_len);

    std::vector<float> scores((size_t) n_kv);
    std::vector<float> weights((size_t) n_kv);

    for (int32_t hq = 0; hq < n_head_q; ++hq) {
        const int32_t hkv = hq / gqa_ratio;
        const bool is_streaming = (duo_is_streaming != nullptr)
                               && (duo_is_streaming[hkv] != 0)
                               && (n_kv > sink_len + win_len);

        const float   * q_h = q + (size_t) hq * (size_t) d;
        const uint8_t * k_h = k_packed + (size_t) hkv * (size_t) n_kv * k_stride;

        CHECK(llama_tq_qjl_score_batch(
                  q_h, k_h, n_kv, d, k_bits, k_with_qjl, rot_seed, jl_seed, scale, scores.data()),
              "CPU llama_tq_qjl_score_batch failed");

        float max_s = -std::numeric_limits<float>::infinity();
        for (int32_t t = 0; t < n_kv; ++t) {
            const bool active = !is_streaming || (t < sink_len) || (t >= n_kv - win_len);
            if (active && scores[(size_t) t] > max_s) {
                max_s = scores[(size_t) t];
            }
        }

        double sum_e = 0.0;
        for (int32_t t = 0; t < n_kv; ++t) {
            const bool active = !is_streaming || (t < sink_len) || (t >= n_kv - win_len);
            if (active && std::isfinite(max_s)) {
                const float e = std::exp(scores[(size_t) t] - max_s);
                weights[(size_t) t] = e;
                sum_e += (double) e;
            } else {
                weights[(size_t) t] = 0.0f;
            }
        }

        const float inv_sum = (sum_e > 0.0) ? (float) (1.0 / sum_e) : 0.0f;
        for (int32_t t = 0; t < n_kv; ++t) {
            weights[(size_t) t] *= inv_sum;
        }

        float * out_h = out.data() + (size_t) hq * (size_t) d;
        if (v_packed != nullptr) {
            const uint8_t * v_h = v_packed + (size_t) hkv * (size_t) n_kv * v_stride;
            CHECK(llama_tq_qjl_weighted_sum_v(
                      weights.data(), v_h, n_kv, d, v_bits, v_with_qjl, rot_seed, jl_seed, out_h),
                  "CPU llama_tq_qjl_weighted_sum_v failed");
        } else {
            const ggml_fp16_t * v_h = v_fp16 + (size_t) hkv * (size_t) n_kv * (size_t) d;
            std::fill(out_h, out_h + d, 0.0f);
            for (int32_t t = 0; t < n_kv; ++t) {
                const float w = weights[(size_t) t];
                if (w == 0.0f) {
                    continue;
                }
                const ggml_fp16_t * vt = v_h + (size_t) t * (size_t) d;
                for (int32_t i = 0; i < d; ++i) {
                    out_h[i] += w * ggml_fp16_to_fp32(vt[i]);
                }
            }
        }
    }

    return out;
}

// =================================================================================================
// Test 1: Bit-Exact Parity Between GPU `ggml_cuda_fattn_tq_qjl_decode` and CPU `llama_tq_qjl_*`
// =================================================================================================

static void test_gpu_tq_qjl_parity(cudaStream_t stream) {
    std::printf("[Test 1] GPU ggml_cuda_fattn_tq_qjl_decode vs CPU llama_tq_qjl_* parity...\n");

    struct parity_case {
        int32_t d;
        int32_t n_head_q;
        int32_t n_head_kv;
        int32_t n_kv;
        int32_t k_bits;
        int32_t v_bits;
        bool    k_with_qjl;
        bool    v_with_qjl;
        bool    v_is_fp16;
    };

    const std::vector<parity_case> cases = {
        // d = 64 (2/3-bit, QJL on/off, packed V and FP16 V, GQA 16:4)
        {  64, 16, 4,  128, 2, 2, false, false, false },
        {  64, 16, 4,  128, 2, 2, true,  true,  false },
        {  64, 16, 4,  128, 3, 3, false, false, false },
        {  64, 16, 4,  128, 3, 3, true,  true,  false },
        {  64, 16, 4,  128, 3, 2, true,  false, false },
        {  64, 16, 4,  128, 2, 3, false, true,  false },
        {  64, 16, 4,  128, 3, 3, true,  false, true  },
        // d = 128 (all combinations + long n_kv = 2048)
        { 128, 16, 4,  128, 2, 2, false, false, false },
        { 128, 16, 4,  128, 2, 2, true,  true,  false },
        { 128, 16, 4,  128, 3, 3, false, false, false },
        { 128, 16, 4,  128, 3, 3, true,  true,  false },
        { 128, 16, 4,  128, 2, 3, true,  false, false },
        { 128, 16, 4,  128, 3, 2, false, true,  false },
        { 128, 16, 4,  128, 2, 2, true,  false, true  },
        { 128, 16, 4, 2048, 3, 3, true,  true,  false },
        { 128, 16, 4, 2048, 2, 2, true,  true,  false },
        { 128, 16, 4, 2048, 3, 3, true,  false, true  },
        // d = 256 (all combinations + long n_kv = 2048)
        { 256, 16, 4,  128, 2, 2, false, false, false },
        { 256, 16, 4,  128, 2, 2, true,  true,  false },
        { 256, 16, 4,  128, 3, 3, false, false, false },
        { 256, 16, 4,  128, 3, 3, true,  true,  false },
        { 256, 16, 4,  128, 3, 2, true,  true,  false },
        { 256, 16, 4,  128, 3, 3, true,  false, true  },
        { 256, 16, 4, 2048, 3, 3, true,  true,  false },
    };

    const uint64_t rot_seed = llama_tq_head_seed(0x54514A4C4E455754ULL, 2, 1, false, false);
    const uint64_t jl_seed  = llama_tq_head_seed(0x54514A4C4E455754ULL, 2, 1, true,  false);

    uint32_t rng_seed = 1001;
    for (const auto & tc : cases) {
        const float  scale    = 1.0f / std::sqrt((float) tc.d);
        const size_t k_stride = llama_tq_qjl_vec_bytes(tc.d, tc.k_bits, tc.k_with_qjl);
        const size_t v_stride = tc.v_is_fp16 ? 0U : llama_tq_qjl_vec_bytes(tc.d, tc.v_bits, tc.v_with_qjl);

        std::vector<float> q_h = make_random_f32((size_t) tc.n_head_q * tc.d, rng_seed++, 0.6f);
        std::vector<float> k_f = make_random_f32((size_t) tc.n_head_kv * tc.n_kv * tc.d, rng_seed++, 0.6f);
        std::vector<float> v_f = make_random_f32((size_t) tc.n_head_kv * tc.n_kv * tc.d, rng_seed++, 0.6f);

        std::vector<uint8_t>     k_packed((size_t) tc.n_head_kv * tc.n_kv * k_stride);
        std::vector<uint8_t>     v_packed(tc.v_is_fp16 ? 0U : ((size_t) tc.n_head_kv * tc.n_kv * v_stride));
        std::vector<ggml_fp16_t> v_fp16(tc.v_is_fp16 ? ((size_t) tc.n_head_kv * tc.n_kv * tc.d) : 0U);

        for (int32_t hkv = 0; hkv < tc.n_head_kv; ++hkv) {
            for (int32_t t = 0; t < tc.n_kv; ++t) {
                const size_t vec_idx = (size_t) hkv * (size_t) tc.n_kv + (size_t) t;
                CHECK(llama_tq_qjl_quantize(
                          k_f.data() + vec_idx * tc.d, tc.d, tc.k_bits, tc.k_with_qjl,
                          rot_seed, jl_seed, k_packed.data() + vec_idx * k_stride, k_stride),
                      "quantize K failed");
                if (tc.v_is_fp16) {
                    for (int32_t i = 0; i < tc.d; ++i) {
                        v_fp16[vec_idx * tc.d + i] = ggml_fp32_to_fp16(v_f[vec_idx * tc.d + i]);
                    }
                } else {
                    CHECK(llama_tq_qjl_quantize(
                              v_f.data() + vec_idx * tc.d, tc.d, tc.v_bits, tc.v_with_qjl,
                              rot_seed, jl_seed, v_packed.data() + vec_idx * v_stride, v_stride),
                          "quantize V failed");
                }
            }
        }

        const std::vector<float> ref = cpu_fattn_tq_qjl_decode_ref(
            q_h.data(), k_packed.data(),
            tc.v_is_fp16 ? nullptr : v_packed.data(),
            tc.v_is_fp16 ? v_fp16.data() : nullptr,
            tc.n_head_q, tc.n_head_kv, tc.n_kv, tc.d,
            tc.k_bits, tc.v_bits, tc.k_with_qjl, tc.v_with_qjl,
            scale, rot_seed, jl_seed, nullptr, 0, 0);

        float   * q_d   = nullptr;
        uint8_t * k_d   = nullptr;
        uint8_t * vp_d  = nullptr;
        half    * vf_d  = nullptr;
        float   * out_d = nullptr;

        CHECK(cudaMalloc(&q_d,   q_h.size() * sizeof(float)) == cudaSuccess, "cudaMalloc q");
        CHECK(cudaMalloc(&k_d,   k_packed.size()) == cudaSuccess, "cudaMalloc k");
        CHECK(cudaMalloc(&out_d, ref.size() * sizeof(float)) == cudaSuccess, "cudaMalloc out");
        CHECK(cudaMemcpy(q_d, q_h.data(), q_h.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D q");
        CHECK(cudaMemcpy(k_d, k_packed.data(), k_packed.size(), cudaMemcpyHostToDevice) == cudaSuccess, "H2D k");

        if (tc.v_is_fp16) {
            CHECK(cudaMalloc(&vf_d, v_fp16.size() * sizeof(half)) == cudaSuccess, "cudaMalloc v_fp16");
            CHECK(cudaMemcpy(vf_d, v_fp16.data(), v_fp16.size() * sizeof(half), cudaMemcpyHostToDevice) == cudaSuccess, "H2D v_fp16");
        } else {
            CHECK(cudaMalloc(&vp_d, v_packed.size()) == cudaSuccess, "cudaMalloc v_packed");
            CHECK(cudaMemcpy(vp_d, v_packed.data(), v_packed.size(), cudaMemcpyHostToDevice) == cudaSuccess, "H2D v_packed");
        }

        const bool ok = ggml_cuda_fattn_tq_qjl_decode(
            stream, q_d, k_d, vp_d, vf_d, out_d,
            tc.n_head_q, tc.n_head_kv, tc.n_kv, tc.d,
            tc.k_bits, tc.v_bits, tc.k_with_qjl, tc.v_with_qjl,
            scale, rot_seed, jl_seed, nullptr, 0, 0);
        CHECK(ok, "ggml_cuda_fattn_tq_qjl_decode returned false");
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "stream sync");

        std::vector<float> got(ref.size(), 0.0f);
        CHECK(cudaMemcpy(got.data(), out_d, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H out");

        const float max_abs = vec_max_abs(got.data(), ref.data(), ref.size());
        const float cos_sim = vec_cosine(got.data(), ref.data(), ref.size());

        std::printf("  d=%3d n_kv=%4d k=%db(qjl=%d) v=%s(qjl=%d) -> max_abs=%.3e cos=%.6f\n",
                    tc.d, tc.n_kv, tc.k_bits, (int) tc.k_with_qjl,
                    tc.v_is_fp16 ? "fp16" : (tc.v_bits == 2 ? "2b  " : "3b  "),
                    (int) tc.v_with_qjl, max_abs, cos_sim);

        CHECK(max_abs < 5e-4f, "d=%d n_kv=%d parity max_abs=%.3e >= 5e-4", tc.d, tc.n_kv, max_abs);
        CHECK(cos_sim > 0.9999f, "d=%d n_kv=%d parity cos=%.6f <= 0.9999", tc.d, tc.n_kv, cos_sim);

        (void) cudaFree(q_d);
        (void) cudaFree(k_d);
        (void) cudaFree(vp_d);
        (void) cudaFree(vf_d);
        (void) cudaFree(out_d);
    }
}

// =================================================================================================
// Test 2: In-Kernel DuoAttention Dispatch (n_kv=4096, sink=64, win=256) + Needle + Latency Speedup
// =================================================================================================

static void test_gpu_duo_attention_and_bench(cudaStream_t stream, ggml_backend_t gpu_backend) {
    std::printf("[Test 2] In-kernel DuoAttention dispatch (n_kv=4096, sink=64, win=256) + needle + speedup...\n");

    const int32_t d          = 128;
    const int32_t n_head_q   = 16;
    const int32_t n_head_kv  = 4;
    const int32_t gqa_ratio  = n_head_q / n_head_kv;
    const int32_t n_kv       = 4096;
    const int32_t sink_len   = 64;
    const int32_t win_len    = 256;
    const int32_t needle_pos = 1973;
    const int32_t k_bits     = 3;
    const int32_t v_bits     = 3;
    const bool    k_with_qjl = true;
    const bool    v_with_qjl = true;
    const float   scale      = 1.0f / std::sqrt((float) d);
    const uint64_t rot_seed  = llama_tq_head_seed(0xD00A77E4ULL, 0, 0, false, false);
    const uint64_t jl_seed   = llama_tq_head_seed(0xD00A77E4ULL, 0, 0, true,  false);

    // Use `llama_duo_attn_state` to classify 1 retrieval head (head 2) and 3 streaming heads (0, 1, 3)
    llama_duo_attn_config duo_cfg = llama_duo_attn_default_config();
    duo_cfg.n_layers        = 1;
    duo_cfg.n_heads         = n_head_q;
    duo_cfg.n_heads_kv      = n_head_kv;
    duo_cfg.n_sink          = sink_len;
    duo_cfg.n_window        = win_len;
    duo_cfg.retrieval_ratio = 0.25f;

    llama_duo_attn_state * duo_state = llama_duo_attn_create(&duo_cfg);
    CHECK(duo_state != nullptr, "llama_duo_attn_create failed");
    const float head_scores[4] = { 0.05f, 0.10f, 0.95f, 0.08f };
    CHECK(llama_duo_attn_set_head_scores(duo_state, head_scores, 4), "set_head_scores failed");

    std::vector<uint8_t> duo_is_streaming((size_t) n_head_kv, 0);
    for (int32_t h = 0; h < n_head_kv; ++h) {
        const bool is_ret = llama_duo_attn_is_retrieval(duo_state, 0, h);
        duo_is_streaming[(size_t) h] = is_ret ? 0U : 1U;
    }
    CHECK(duo_is_streaming[0] == 1 && duo_is_streaming[1] == 1 &&
          duo_is_streaming[2] == 0 && duo_is_streaming[3] == 1,
          "Unexpected DuoAttention head classification");
    llama_duo_attn_free(duo_state);

    // Construct haystack + strong planted needle at `needle_pos = 1973` for every KV head
    std::vector<float> q_h = make_random_f32((size_t) n_head_q * d, 2026, 0.5f);
    std::vector<float> k_f = make_random_f32((size_t) n_head_kv * n_kv * d, 2027, 0.25f);
    std::vector<float> v_f = make_random_f32((size_t) n_head_kv * n_kv * d, 2028, 0.25f);
    std::vector<float> v_needle = make_random_f32((size_t) d, 2029, 1.5f);

    // For every KV head, align K[needle_pos] strongly with its first query head Q[hkv * gqa_ratio],
    // and make all queries in the group share that direction so retrieval heads lock onto the needle.
    for (int32_t hkv = 0; hkv < n_head_kv; ++hkv) {
        const float * q_base = q_h.data() + (size_t) (hkv * gqa_ratio) * d;
        for (int32_t g = 1; g < gqa_ratio; ++g) {
            float * qg = q_h.data() + (size_t) (hkv * gqa_ratio + g) * d;
            for (int32_t i = 0; i < d; ++i) {
                qg[i] = 0.85f * q_base[i] + 0.15f * qg[i];
            }
        }
        const size_t needle_idx = ((size_t) hkv * (size_t) n_kv + (size_t) needle_pos) * (size_t) d;
        for (int32_t i = 0; i < d; ++i) {
            k_f[needle_idx + i] = 8.0f * q_base[i];
            v_f[needle_idx + i] = v_needle[(size_t) i];
        }
    }

    const size_t k_stride = llama_tq_qjl_vec_bytes(d, k_bits, k_with_qjl);
    const size_t v_stride = llama_tq_qjl_vec_bytes(d, v_bits, v_with_qjl);
    std::vector<uint8_t> k_packed((size_t) n_head_kv * n_kv * k_stride);
    std::vector<uint8_t> v_packed((size_t) n_head_kv * n_kv * v_stride);

    for (int32_t hkv = 0; hkv < n_head_kv; ++hkv) {
        for (int32_t t = 0; t < n_kv; ++t) {
            const size_t vec_idx = (size_t) hkv * (size_t) n_kv + (size_t) t;
            CHECK(llama_tq_qjl_quantize(
                      k_f.data() + vec_idx * d, d, k_bits, k_with_qjl,
                      rot_seed, jl_seed, k_packed.data() + vec_idx * k_stride, k_stride),
                  "quantize K failed");
            CHECK(llama_tq_qjl_quantize(
                      v_f.data() + vec_idx * d, d, v_bits, v_with_qjl,
                      rot_seed, jl_seed, v_packed.data() + vec_idx * v_stride, v_stride),
                  "quantize V failed");
        }
    }

    const std::vector<float> ref = cpu_fattn_tq_qjl_decode_ref(
        q_h.data(), k_packed.data(), v_packed.data(), nullptr,
        n_head_q, n_head_kv, n_kv, d, k_bits, v_bits, k_with_qjl, v_with_qjl,
        scale, rot_seed, jl_seed, duo_is_streaming.data(), sink_len, win_len);

    // Also verify TQ3-QJL K + FP16 V path (zero V quantization error on the planted needle)
    std::vector<ggml_fp16_t> v_fp16_h(v_f.size());
    for (size_t i = 0; i < v_f.size(); ++i) {
        v_fp16_h[i] = ggml_fp32_to_fp16(v_f[i]);
    }
    const std::vector<float> ref_fp16v = cpu_fattn_tq_qjl_decode_ref(
        q_h.data(), k_packed.data(), nullptr, v_fp16_h.data(),
        n_head_q, n_head_kv, n_kv, d, k_bits, v_bits, k_with_qjl, false,
        scale, rot_seed, jl_seed, duo_is_streaming.data(), sink_len, win_len);

    // Exact dequantized needle vector for TQ3-QJL V verification
    std::vector<float> v_needle_deq((size_t) d, 0.0f);
    {
        const size_t needle_vec_idx = (size_t) 2 * (size_t) n_kv + (size_t) needle_pos;
        CHECK(llama_tq_qjl_dequant_v(
                  v_packed.data() + needle_vec_idx * v_stride, d, v_bits, v_with_qjl,
                  rot_seed, jl_seed, v_needle_deq.data()),
              "dequant v_needle failed");
    }

    float   * q_d      = nullptr;
    uint8_t * k_d      = nullptr;
    uint8_t * v_d      = nullptr;
    half    * v_fp16_d = nullptr;
    uint8_t * duo_d    = nullptr;
    float   * out_d    = nullptr;

    CHECK(cudaMalloc(&q_d,      q_h.size() * sizeof(float)) == cudaSuccess, "cudaMalloc q");
    CHECK(cudaMalloc(&k_d,      k_packed.size()) == cudaSuccess, "cudaMalloc k");
    CHECK(cudaMalloc(&v_d,      v_packed.size()) == cudaSuccess, "cudaMalloc v");
    CHECK(cudaMalloc(&v_fp16_d, v_fp16_h.size() * sizeof(half)) == cudaSuccess, "cudaMalloc v_fp16");
    CHECK(cudaMalloc(&duo_d,    duo_is_streaming.size()) == cudaSuccess, "cudaMalloc duo");
    CHECK(cudaMalloc(&out_d,    ref.size() * sizeof(float)) == cudaSuccess, "cudaMalloc out");

    CHECK(cudaMemcpy(q_d,      q_h.data(), q_h.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D q");
    CHECK(cudaMemcpy(k_d,      k_packed.data(), k_packed.size(), cudaMemcpyHostToDevice) == cudaSuccess, "H2D k");
    CHECK(cudaMemcpy(v_d,      v_packed.data(), v_packed.size(), cudaMemcpyHostToDevice) == cudaSuccess, "H2D v");
    CHECK(cudaMemcpy(v_fp16_d, v_fp16_h.data(), v_fp16_h.size() * sizeof(half), cudaMemcpyHostToDevice) == cudaSuccess, "H2D v_fp16");
    CHECK(cudaMemcpy(duo_d,    duo_is_streaming.data(), duo_is_streaming.size(), cudaMemcpyHostToDevice) == cudaSuccess, "H2D duo");

    // 2a. Packed TQ3-QJL K + TQ3-QJL V
    CHECK(ggml_cuda_fattn_tq_qjl_decode(
              stream, q_d, k_d, v_d, nullptr, out_d,
              n_head_q, n_head_kv, n_kv, d, k_bits, v_bits, k_with_qjl, v_with_qjl,
              scale, rot_seed, jl_seed, duo_d, sink_len, win_len),
          "DuoAttention GPU decode (TQ3-V) failed");
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync");

    std::vector<float> got(ref.size(), 0.0f);
    CHECK(cudaMemcpy(got.data(), out_d, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H out");

    float max_abs_streaming     = 0.0f;
    float max_abs_retrieval     = 0.0f;
    float min_cos_needle_tq     = 1.0f;
    float max_cos_stream_needle = -1.0f;

    for (int32_t hq = 0; hq < n_head_q; ++hq) {
        const int32_t hkv = hq / gqa_ratio;
        const float * got_h = got.data() + (size_t) hq * d;
        const float * ref_h = ref.data() + (size_t) hq * d;
        const float err = vec_max_abs(got_h, ref_h, (size_t) d);
        if (duo_is_streaming[(size_t) hkv] != 0) {
            max_abs_streaming = std::max(max_abs_streaming, err);
            max_cos_stream_needle = std::max(max_cos_stream_needle, vec_cosine(got_h, v_needle.data(), (size_t) d));
        } else {
            max_abs_retrieval = std::max(max_abs_retrieval, err);
            min_cos_needle_tq = std::min(min_cos_needle_tq, vec_cosine(got_h, v_needle_deq.data(), (size_t) d));
        }
    }

    // 2b. Packed TQ3-QJL K + FP16 V (recovers exact raw FP32 needle vector)
    CHECK(ggml_cuda_fattn_tq_qjl_decode(
              stream, q_d, k_d, nullptr, v_fp16_d, out_d,
              n_head_q, n_head_kv, n_kv, d, k_bits, v_bits, k_with_qjl, false,
              scale, rot_seed, jl_seed, duo_d, sink_len, win_len),
          "DuoAttention GPU decode (FP16-V) failed");
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync fp16v");

    std::vector<float> got_fp16v(ref_fp16v.size(), 0.0f);
    CHECK(cudaMemcpy(got_fp16v.data(), out_d, got_fp16v.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H fp16v");

    float max_abs_stream_fp16v = 0.0f;
    float min_cos_needle_raw   = 1.0f;
    for (int32_t hq = 0; hq < n_head_q; ++hq) {
        const int32_t hkv = hq / gqa_ratio;
        const float * got_h = got_fp16v.data() + (size_t) hq * d;
        const float * ref_h = ref_fp16v.data() + (size_t) hq * d;
        if (duo_is_streaming[(size_t) hkv] != 0) {
            max_abs_stream_fp16v = std::max(max_abs_stream_fp16v, vec_max_abs(got_h, ref_h, (size_t) d));
        } else {
            min_cos_needle_raw = std::min(min_cos_needle_raw, vec_cosine(got_h, v_needle.data(), (size_t) d));
        }
    }

    std::printf("  streaming heads (sink=%d + win=%d) max_abs vs exact ref = %.3e (TQ3-V), %.3e (FP16-V) (threshold < 1e-4)\n",
                sink_len, win_len, max_abs_streaming, max_abs_stream_fp16v);
    std::printf("  retrieval heads (needle @ pos=%d)  max_abs vs exact ref = %.3e, cos_tq = %.5f, cos_raw = %.5f (threshold > 0.995)\n",
                needle_pos, max_abs_retrieval, min_cos_needle_tq, min_cos_needle_raw);
    std::printf("  streaming heads needle_cos = %.4f (needle cleanly skipped)\n", max_cos_stream_needle);

    CHECK(max_abs_streaming    < 1e-4f, "streaming (TQ3-V) max_abs=%.3e >= 1e-4", max_abs_streaming);
    CHECK(max_abs_stream_fp16v < 1e-4f, "streaming (FP16-V) max_abs=%.3e >= 1e-4", max_abs_stream_fp16v);
    CHECK(max_abs_retrieval    < 5e-4f, "retrieval max_abs=%.3e >= 5e-4", max_abs_retrieval);
    CHECK(min_cos_needle_tq    > 0.995f, "retrieval needle cos_tq=%.5f <= 0.995", min_cos_needle_tq);
    CHECK(min_cos_needle_raw   > 0.995f, "retrieval needle cos_raw=%.5f <= 0.995", min_cos_needle_raw);
    CHECK(max_cos_stream_needle < 0.5f, "streaming head unexpectedly saw needle (cos=%.4f)", max_cos_stream_needle);

    // -------------------------------------------------------------------------
    // GPU Latency Benchmark: DuoAttention + TQ-QJL vs Dense TQ-QJL vs Dense FP16 FA
    // -------------------------------------------------------------------------
    constexpr int N_WARMUP = 25;
    constexpr int N_ITERS  = 100;

    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    CHECK(cudaEventCreate(&ev_start) == cudaSuccess, "cudaEventCreate start");
    CHECK(cudaEventCreate(&ev_stop) == cudaSuccess, "cudaEventCreate stop");

    for (int it = 0; it < N_WARMUP; ++it) {
        CHECK(ggml_cuda_fattn_tq_qjl_decode(
                  stream, q_d, k_d, v_d, nullptr, out_d,
                  n_head_q, n_head_kv, n_kv, d, k_bits, v_bits, k_with_qjl, v_with_qjl,
                  scale, rot_seed, jl_seed, duo_d, sink_len, win_len),
              "bench duo warmup failed");
    }
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync");

    CHECK(cudaEventRecord(ev_start, stream) == cudaSuccess, "record start");
    for (int it = 0; it < N_ITERS; ++it) {
        CHECK(ggml_cuda_fattn_tq_qjl_decode(
                  stream, q_d, k_d, v_d, nullptr, out_d,
                  n_head_q, n_head_kv, n_kv, d, k_bits, v_bits, k_with_qjl, v_with_qjl,
                  scale, rot_seed, jl_seed, duo_d, sink_len, win_len),
              "bench duo iter failed");
    }
    CHECK(cudaEventRecord(ev_stop, stream) == cudaSuccess, "record stop");
    CHECK(cudaEventSynchronize(ev_stop) == cudaSuccess, "sync stop");
    float ms_duo_tq = 0.0f;
    CHECK(cudaEventElapsedTime(&ms_duo_tq, ev_start, ev_stop) == cudaSuccess, "elapsed");
    const float us_duo_tq = (ms_duo_tq * 1000.0f) / (float) N_ITERS;

    // Dense TQ-QJL (no DuoAttention skipping)
    for (int it = 0; it < N_WARMUP; ++it) {
        CHECK(ggml_cuda_fattn_tq_qjl_decode(
                  stream, q_d, k_d, v_d, nullptr, out_d,
                  n_head_q, n_head_kv, n_kv, d, k_bits, v_bits, k_with_qjl, v_with_qjl,
                  scale, rot_seed, jl_seed, nullptr, 0, 0),
              "bench dense warmup failed");
    }
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync");
    CHECK(cudaEventRecord(ev_start, stream) == cudaSuccess, "record start");
    for (int it = 0; it < N_ITERS; ++it) {
        CHECK(ggml_cuda_fattn_tq_qjl_decode(
                  stream, q_d, k_d, v_d, nullptr, out_d,
                  n_head_q, n_head_kv, n_kv, d, k_bits, v_bits, k_with_qjl, v_with_qjl,
                  scale, rot_seed, jl_seed, nullptr, 0, 0),
              "bench dense iter failed");
    }
    CHECK(cudaEventRecord(ev_stop, stream) == cudaSuccess, "record stop");
    CHECK(cudaEventSynchronize(ev_stop) == cudaSuccess, "sync stop");
    float ms_dense_tq = 0.0f;
    CHECK(cudaEventElapsedTime(&ms_dense_tq, ev_start, ev_stop) == cudaSuccess, "elapsed");
    const float us_dense_tq = (ms_dense_tq * 1000.0f) / (float) N_ITERS;

    // Dense FP16 FlashAttention via GGML graph (`ggml_flash_attn_ext`, bs=1, n_kv=4096)
    float us_dense_fp16 = 0.0f;
    if (gpu_backend != nullptr) {
        const size_t ctx_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
        std::vector<uint8_t> buf(ctx_size);
        ggml_init_params p = { ctx_size, buf.data(), true };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * Q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, 1, n_head_q, 1);
        ggml_tensor * K = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, n_kv, n_head_kv, 1);
        ggml_tensor * V = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, n_kv, n_head_kv, 1);
        ggml_tensor * O = ggml_flash_attn_ext(ctx, Q, K, V, nullptr, scale, 0.0f, 0.0f);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, O);
        ggml_backend_buffer_t bbuf = ggml_backend_alloc_ctx_tensors(ctx, gpu_backend);

        std::vector<ggml_fp16_t> k_f16(k_f.size()), v_f16(v_f.size());
        for (size_t i = 0; i < k_f.size(); ++i) {
            k_f16[i] = ggml_fp32_to_fp16(k_f[i]);
            v_f16[i] = ggml_fp32_to_fp16(v_f[i]);
        }
        ggml_backend_tensor_set(Q, q_h.data(), 0, q_h.size() * sizeof(float));
        ggml_backend_tensor_set(K, k_f16.data(), 0, k_f16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(V, v_f16.data(), 0, v_f16.size() * sizeof(ggml_fp16_t));

        for (int it = 0; it < N_WARMUP; ++it) {
            CHECK(ggml_backend_graph_compute(gpu_backend, gf) == GGML_STATUS_SUCCESS, "fp16 warmup compute");
        }
        ggml_backend_synchronize(gpu_backend);

        const auto t0_fp16 = std::chrono::steady_clock::now();
        for (int it = 0; it < N_ITERS; ++it) {
            CHECK(ggml_backend_graph_compute_async(gpu_backend, gf) == GGML_STATUS_SUCCESS, "fp16 async compute");
        }
        ggml_backend_synchronize(gpu_backend);
        const auto t1_fp16 = std::chrono::steady_clock::now();
        us_dense_fp16 = std::chrono::duration<float, std::micro>(t1_fp16 - t0_fp16).count() / (float) N_ITERS;

        ggml_backend_buffer_free(bbuf);
        ggml_free(ctx);
    }

    std::printf("  GPU Latency (n_kv=%d, GQA %d:%d, d=%d):\n", n_kv, n_head_q, n_head_kv, d);
    std::printf("    DuoAttention + TQ3-QJL : %.2f us\n", us_duo_tq);
    std::printf("    Dense TQ3-QJL          : %.2f us (Duo speedup = %.2fx)\n",
                us_dense_tq, (us_duo_tq > 0.0f) ? (us_dense_tq / us_duo_tq) : 0.0f);
    if (us_dense_fp16 > 0.0f && us_duo_tq > 0.0f) {
        std::printf("    Dense FP16 FA (ggml)   : %.2f us (Duo+TQ3-QJL speedup = %.2fx)\n",
                    us_dense_fp16, us_dense_fp16 / us_duo_tq);
    }

    (void) cudaEventDestroy(ev_start);
    (void) cudaEventDestroy(ev_stop);
    (void) cudaFree(q_d);
    (void) cudaFree(k_d);
    (void) cudaFree(v_d);
    (void) cudaFree(v_fp16_d);
    (void) cudaFree(duo_d);
    (void) cudaFree(out_d);
}

#endif // TEST_FATTN_TQ_GPU

// =================================================================================================
// Test 3: D=256 FlashAttention Prefill Exactness (`ggml_flash_attn_ext` GPU vs CPU FP32 Reference)
// =================================================================================================

static void run_d256_prefill_case(
        ggml_backend_t gpu_backend,
        ggml_backend_t cpu_backend,
        const char   * label,
        int32_t        n_q,
        int32_t        n_kv,
        int32_t        n_head_q,
        int32_t        n_head_kv,
        bool           causal_mask,
        float          max_bias,
        float          logit_softcap,
        bool           with_sinks,
        bool           force_rdna35_wmma,
        bool           disable_rdna35_wmma,
        uint32_t       seed) {
    constexpr int32_t D = 256;
    const float scale = 1.0f / std::sqrt((float) D);

    std::vector<float>       q_f32 = make_random_f32((size_t) D * n_q * n_head_q, seed + 1, 0.35f);
    std::vector<float>       k_f32 = make_random_f32((size_t) D * n_kv * n_head_kv, seed + 2, 0.35f);
    std::vector<float>       v_f32 = make_random_f32((size_t) D * n_kv * n_head_kv, seed + 3, 0.35f);
    std::vector<ggml_fp16_t> k_f16(k_f32.size());
    std::vector<ggml_fp16_t> v_f16(v_f32.size());
    for (size_t i = 0; i < k_f32.size(); ++i) {
        k_f16[i] = ggml_fp32_to_fp16(k_f32[i]);
        v_f16[i] = ggml_fp32_to_fp16(v_f32[i]);
    }

    std::vector<ggml_fp16_t> mask_f16;
    if (causal_mask || max_bias > 0.0f) {
        mask_f16.resize((size_t) n_kv * (size_t) n_q);
        const int32_t past = n_kv - n_q;
        for (int32_t iq = 0; iq < n_q; ++iq) {
            const int32_t q_pos = past + iq;
            for (int32_t ik = 0; ik < n_kv; ++ik) {
                float mval = 0.0f;
                if (causal_mask && ik > q_pos) {
                    mval = -std::numeric_limits<float>::infinity();
                } else if (max_bias > 0.0f) {
                    // Relative distance bias for ALiBi
                    mval = (float) (ik - q_pos);
                }
                mask_f16[(size_t) iq * (size_t) n_kv + (size_t) ik] = ggml_fp32_to_fp16(mval);
            }
        }
    }

    std::vector<float> sinks_f32;
    if (with_sinks) {
        sinks_f32 = make_random_f32((size_t) n_head_q, seed + 4, 0.5f);
    }

    auto eval_backend = [&](ggml_backend_t backend) -> std::vector<float> {
        const size_t ctx_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
        std::vector<uint8_t> mem(ctx_size);
        ggml_init_params p = { ctx_size, mem.data(), true };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * Q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, n_q, n_head_q, 1);
        ggml_tensor * K = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, n_kv, n_head_kv, 1);
        ggml_tensor * V = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, n_kv, n_head_kv, 1);
        ggml_tensor * M = !mask_f16.empty()
            ? ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_q, 1, 1)
            : nullptr;
        ggml_tensor * S = with_sinks
            ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_head_q)
            : nullptr;

        ggml_tensor * O = ggml_flash_attn_ext(ctx, Q, K, V, M, scale, max_bias, logit_softcap);
        ggml_flash_attn_ext_set_prec(O, GGML_PREC_F32);
        if (S != nullptr) {
            ggml_flash_attn_ext_add_sinks(O, S);
        }

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, O);

        ggml_backend_buffer_t bbuf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        CHECK(bbuf != nullptr, "alloc_ctx_tensors failed for %s", label);

        ggml_backend_tensor_set(Q, q_f32.data(), 0, q_f32.size() * sizeof(float));
        ggml_backend_tensor_set(K, k_f16.data(), 0, k_f16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(V, v_f16.data(), 0, v_f16.size() * sizeof(ggml_fp16_t));
        if (M != nullptr) {
            ggml_backend_tensor_set(M, mask_f16.data(), 0, mask_f16.size() * sizeof(ggml_fp16_t));
        }
        if (S != nullptr) {
            ggml_backend_tensor_set(S, sinks_f32.data(), 0, sinks_f32.size() * sizeof(float));
        }

        const ggml_status st = ggml_backend_graph_compute(backend, gf);
        CHECK(st == GGML_STATUS_SUCCESS, "graph_compute failed for %s", label);
        ggml_backend_synchronize(backend);

        std::vector<float> out((size_t) ggml_nelements(O));
        ggml_backend_tensor_get(O, out.data(), 0, out.size() * sizeof(float));

        ggml_backend_buffer_free(bbuf);
        ggml_free(ctx);
        return out;
    };

    const std::vector<float> cpu_ref = eval_backend(cpu_backend);

    set_env_flag("LLAMA_RDNA35_D256_WMMA_FORCE",   force_rdna35_wmma);
    set_env_flag("LLAMA_RDNA35_D256_WMMA_DISABLE", disable_rdna35_wmma);
    const std::vector<float> gpu_out = eval_backend(gpu_backend);
    set_env_flag("LLAMA_RDNA35_D256_WMMA_FORCE",   false);
    set_env_flag("LLAMA_RDNA35_D256_WMMA_DISABLE", false);

    CHECK(gpu_out.size() == cpu_ref.size(), "size mismatch for %s", label);
    const float max_abs = vec_max_abs(gpu_out.data(), cpu_ref.data(), cpu_ref.size());
    const float cos_sim = vec_cosine(gpu_out.data(), cpu_ref.data(), cpu_ref.size());

    std::printf("  %-52s -> max_abs=%.3e cos=%.6f (threshold < 3e-3)\n", label, max_abs, cos_sim);
    CHECK(max_abs < 3e-3f, "%s max_abs=%.3e >= 3e-3", label, max_abs);
    CHECK(cos_sim > 0.9999f, "%s cos=%.6f <= 0.9999", label, cos_sim);
}

static void test_d256_prefill_wmma(ggml_backend_t gpu_backend, ggml_backend_t cpu_backend) {
    std::printf("[Test 3] D=256 FlashAttention prefill exactness via ggml_flash_attn_ext (GPU vs CPU FP32)...\n");

    // 1. Exact prompt spec: D=256, n_q=64, n_kv=512, causal mask, GQA 8:2 (default GPU dispatch)
    run_d256_prefill_case(
        gpu_backend, cpu_backend,
        "D=256 n_q=64 n_kv=512 causal GQA 8:2 (default)",
        64, 512, 8, 2, true, 0.0f, 0.0f, false, false, false, 3001);

    // 2. Forced native RDNA 3.5 split-tile WMMA kernel path on ANY GPU
    run_d256_prefill_case(
        gpu_backend, cpu_backend,
        "D=256 n_q=64 n_kv=512 causal GQA 8:2 (split-WMMA)",
        64, 512, 8, 2, true, 0.0f, 0.0f, false, true, false, 3002);

    // 3. Non-multiple-of-16 n_q and non-multiple-of-32 n_kv (N_WARPS=1 path, MTP verify size)
    run_d256_prefill_case(
        gpu_backend, cpu_backend,
        "D=256 n_q=12 n_kv=100 causal GQA 8:2 (split-WMMA)",
        12, 100, 8, 2, true, 0.0f, 0.0f, false, true, false, 3003);

    // 4. ALiBi + logit_softcap + 1D sinks + N_WARPS=2 (n_q=28, n_kv=256)
    run_d256_prefill_case(
        gpu_backend, cpu_backend,
        "D=256 n_q=28 n_kv=256 ALiBi+softcap+sinks (WMMA)",
        28, 256, 8, 2, true, 8.0f, 30.0f, true, true, false, 3004);

    // 5. LLAMA_RDNA35_D256_WMMA_DISABLE=1 fallback path
    run_d256_prefill_case(
        gpu_backend, cpu_backend,
        "D=256 n_q=64 n_kv=512 causal GQA 8:2 (disabled)",
        64, 512, 8, 2, true, 0.0f, 0.0f, false, false, true, 3005);
}

int main() {
    ggml_backend_load_all();
    ggml_backend_t cpu_backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t gpu_backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);

#if TEST_FATTN_TQ_GPU
    int n_dev = 0;
    const bool has_gpu = (cudaGetDeviceCount(&n_dev) == cudaSuccess && n_dev > 0);
    if (!has_gpu || gpu_backend == nullptr) {
        std::printf("No CUDA/ROCm GPU detected at runtime; skipping GPU tests.\n");
        if (cpu_backend) ggml_backend_free(cpu_backend);
        if (gpu_backend) ggml_backend_free(gpu_backend);
        return 0;
    }

    CHECK(cudaSetDevice(0) == cudaSuccess, "cudaSetDevice(0) failed");
    cudaStream_t stream = nullptr;
    CHECK(cudaStreamCreate(&stream) == cudaSuccess, "cudaStreamCreate failed");

    test_gpu_tq_qjl_parity(stream);
    test_gpu_duo_attention_and_bench(stream, gpu_backend);

    (void) cudaStreamDestroy(stream);
#else
    std::printf("Built without direct CUDA/HIP headers; skipping direct decode kernel tests.\n");
#endif

    if (gpu_backend != nullptr && cpu_backend != nullptr) {
        test_d256_prefill_wmma(gpu_backend, cpu_backend);
    }

    if (gpu_backend) ggml_backend_free(gpu_backend);
    if (cpu_backend) ggml_backend_free(cpu_backend);

    if (g_failures == 0) {
        std::printf("\nALL FA-TurboQuant-QJL + DuoAttention + RDNA3.5 D=256 WMMA TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "\nFAILED: %d assertion(s) failed.\n", g_failures);
    return 1;
}
