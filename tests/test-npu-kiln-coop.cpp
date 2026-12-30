// Unit and parity tests for Wave 2 Track 3:
//   - Bare-metal ggml-npu-kiln backend (kiln_npu / kiln_ir AIE2P, zero XRT)
//   - Cooperative iGPU + XDNA2 NPU engine (DMA-BUF bridge, LPDDR5X arbiter,
//     async draft step queue, prefill projection offload, SLKP + DC-Box scoring)
//   - Honest hardware vs CPU fallback telemetry accounting

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-npu.h"
#include "llama-npu-coop.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg));         \
            return 1;                                                                      \
        }                                                                                  \
    } while (0)

namespace {

static uint32_t xorshift32(uint32_t * state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static float rand_uniform(uint32_t * state, float lo, float hi) {
    const float u = static_cast<float>(xorshift32(state) & 0x00ffffffu) / static_cast<float>(0x01000000u);
    return lo + u * (hi - lo);
}

static uint16_t f32_to_bf16(float f) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

static float bf16_to_f32(uint16_t h) {
    const uint32_t bits = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static float ref_silu(float x) {
    return x / (1.0f + std::exp(-x));
}

static float ref_gelu(float x) {
    return 0.5f * x * (1.0f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
}

static void ref_rmsnorm(int64_t M, int64_t D, const float * x, const float * w, float eps, float * y) {
    for (int64_t m = 0; m < M; ++m) {
        double ss = 0.0;
        for (int64_t d = 0; d < D; ++d) {
            const double v = x[m * D + d];
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(D) + static_cast<double>(eps));
        for (int64_t d = 0; d < D; ++d) {
            const double wt = w ? static_cast<double>(w[d]) : 1.0;
            y[m * D + d] = static_cast<float>(static_cast<double>(x[m * D + d]) * inv * wt);
        }
    }
}

static void ref_gemm_f32(
        int64_t M, int64_t N, int64_t K,
        const float * x, const float * w, const float * bias, float * y) {
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            double acc = bias ? static_cast<double>(bias[n]) : 0.0;
            for (int64_t k = 0; k < K; ++k) {
                acc += static_cast<double>(x[m * K + k]) * static_cast<double>(w[n * K + k]);
            }
            y[m * N + n] = static_cast<float>(acc);
        }
    }
}

static float bf16_round(float f) {
    return bf16_to_f32(f32_to_bf16(f));
}

static void ref_rmsnorm_bf16(int64_t M, int64_t D, const float * x, const float * w, float eps, float * y) {
    for (int64_t m = 0; m < M; ++m) {
        double ss = 0.0;
        for (int64_t d = 0; d < D; ++d) {
            const double v = x[m * D + d];
            ss += v * v;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(D) + static_cast<double>(eps)));
        for (int64_t d = 0; d < D; ++d) {
            const float wt = w ? w[d] : 1.0f;
            const float a  = bf16_round(x[m * D + d]);
            const float b  = bf16_round(wt * inv);
            y[m * D + d]   = bf16_round(a * b);
        }
    }
}

static void ref_gemm_bf16(
        int64_t M, int64_t N, int64_t K,
        const float * x, const float * w, const float * bias, float * y) {
    constexpr int64_t K_TILE = 256;
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            float accum = 0.0f;
            for (int64_t k0 = 0; k0 < K; k0 += K_TILE) {
                const int64_t k_end = std::min<int64_t>(K, k0 + K_TILE);
                float tile_sum = 0.0f;
                for (int64_t k = k0; k < k_end; ++k) {
                    tile_sum += bf16_round(x[m * K + k]) * bf16_round(w[n * K + k]);
                }
                accum += bf16_round(tile_sum);
            }
            y[m * N + n] = accum + (bias ? bias[n] : 0.0f);
        }
    }
}

static void ref_dcbox_bf16(
        int64_t n_boxes, int64_t D,
        const float * q, const float * k_min, const float * k_max, float * scores) {
    const int64_t K2 = D * 2;
    std::vector<float> q_split(static_cast<size_t>(K2));
    for (int64_t d = 0; d < D; ++d) {
        q_split[static_cast<size_t>(d)]     = q[d] > 0.0f ? q[d] : 0.0f;
        q_split[static_cast<size_t>(D + d)] = q[d] < 0.0f ? q[d] : 0.0f;
    }
    std::vector<float> box_mat(static_cast<size_t>(n_boxes * K2));
    for (int64_t b = 0; b < n_boxes; ++b) {
        std::memcpy(box_mat.data() + static_cast<size_t>(b * K2),     k_max + b * D, static_cast<size_t>(D) * sizeof(float));
        std::memcpy(box_mat.data() + static_cast<size_t>(b * K2 + D), k_min + b * D, static_cast<size_t>(D) * sizeof(float));
    }
    ref_gemm_bf16(1, n_boxes, K2, q_split.data(), box_mat.data(), nullptr, scores);
}

static float max_abs_diff(const float * a, const float * b, size_t n) {
    float md = 0.0f;
    for (size_t i = 0u; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > md) {
            md = d;
        }
    }
    return md;
}

static float cosine_similarity(const float * a, const float * b, size_t n) {
    double dot = 0.0;
    double na  = 0.0;
    double nb  = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na  += va * va;
        nb  += vb * vb;
    }
    if (na == 0.0 && nb == 0.0) {
        return 1.0f;
    }
    if (na == 0.0 || nb == 0.0) {
        return 0.0f;
    }
    return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)));
}

static int test_probe_and_aie2p_compiler(void) {
    struct ggml_npu_kiln_device_info info = {};
    const bool online = ggml_backend_npu_kiln_probe(nullptr, &info);
    CHECK(online == info.npu_online, "probe return matches info.npu_online");
    CHECK(info.sram_tile_bytes == 65536ULL, "AIE2P tile DM is 64 KiB");
    if (!online) {
        CHECK(!info.npu_present || info.array_cols == 0u, "offline host reports zero array geometry");
        CHECK(info.peak_tops == 0u, "offline host must not fabricate peak TOPS");
    } else {
        CHECK(info.npu_present, "online NPU must be present");
        CHECK(info.array_cols > 0u && info.array_rows > 0u, "online NPU has non-zero geometry");
        CHECK(info.device_path[0] != '\0', "online NPU has device path");
    }

    // Verify cached registry device count matches probe consistently across repeated calls.
    ggml_backend_reg_t reg = ggml_backend_npu_reg();
    CHECK(reg != nullptr, "ggml_backend_npu_reg returned valid registry");
    const size_t expected_devs = online ? 1u : 0u;
    for (int i = 0; i < 64; ++i) {
        CHECK(ggml_backend_reg_dev_count(reg) == expected_devs, "cached reg_dev_count matches probe");
    }

    // Stateless telemetry probe via llama_npu_coop_get_telemetry(NULL, ...)
    struct llama_npu_telemetry st = {};
    llama_npu_coop_get_telemetry(nullptr, &st);
    CHECK(st.npu_online == online, "stateless telemetry matches probe online state");
    CHECK(st.npu_hw_dispatches == 0u, "stateless probe reports 0 hw dispatches");
    CHECK(st.cpu_fallback_dispatches == 0u, "stateless probe reports 0 fallback dispatches");
    CHECK(st.utilization_pct == 0.0, "stateless probe reports 0.0 utilization");
    CHECK(std::strcmp(st.active_workload, "idle") == 0, "stateless probe reports idle");

#if defined(TEST_HAVE_KILN_NPU) && TEST_HAVE_KILN_NPU
    // Verify zero-XRT in-process AIE2P PDI + CDO + instruction stream compilation via kiln_ir!
    size_t pdi_sz = 0u, insts_sz = 0u;
    int rc = ggml_backend_npu_kiln_compile_matvec_pdi(256u, 64u, 4u, &pdi_sz, &insts_sz);
    CHECK(rc == 0, "AIE2P 4-col matvec_bf16 PDI compilation succeeded");
    CHECK(pdi_sz > 256u, "compiled 4-col PDI is non-empty");
    CHECK(insts_sz >= 16u && (insts_sz % 4u) == 0u, "compiled 4-col insts.bin is 4-byte aligned");

    size_t pdi_sz8 = 0u, insts_sz8 = 0u;
    rc = ggml_backend_npu_kiln_compile_matvec_pdi(512u, 128u, 8u, &pdi_sz8, &insts_sz8);
    CHECK(rc == 0, "AIE2P 8-col matvec_bf16 PDI compilation succeeded");
    CHECK(pdi_sz8 > 256u && insts_sz8 >= 16u, "compiled 8-col PDI & insts non-empty");

    // Regression: (256, 256, 8) previously returned -22 (EINVAL) because depth=2 required
    // rows % (8*32*2) == 0 instead of falling back cleanly to depth=1 (256 % (8*32) == 0).
    size_t pdi_256 = 0u, insts_256 = 0u;
    rc = ggml_backend_npu_kiln_compile_matvec_pdi(256u, 256u, 8u, &pdi_256, &insts_256);
    CHECK(rc == 0, "AIE2P (256, 256, 8) matvec PDI compilation succeeded (not -EINVAL)");
    CHECK(pdi_256 > 256u && insts_256 >= 16u && (insts_256 % 4u) == 0u,
          "compiled (256, 256, 8) PDI & insts valid and non-empty");

    // Standard LLM shapes across 1/2/4/8 columns, including K > 256 bank-tiled shapes
    // (512x2048, 512x512, 2048x2048, SLKP 128x512) and depth=1/depth=2 transitions.
    struct matvec_shape_case {
        uint32_t rows;
        uint32_t cols;
        uint32_t npu_cols;
    };
    const matvec_shape_case valid_shapes[] = {
        {   32u,   32u, 1u },
        {   64u,  256u, 2u },
        {  128u,  256u, 4u },
        {  128u,  512u, 8u }, // SLKP Q-proj (clamps active cols to 4, k_tile=256)
        {  256u,   32u, 8u },
        {  256u,   64u, 8u },
        {  256u,   96u, 8u },
        {  256u,  128u, 8u },
        {  256u,  160u, 8u },
        {  256u,  192u, 8u },
        {  256u,  224u, 8u },
        {  256u,  256u, 1u },
        {  256u,  256u, 2u },
        {  256u,  256u, 4u },
        {  256u,  256u, 8u }, // depth=1 on 8 cols
        {  512u,  256u, 8u }, // depth=2 on 8 cols, full 16 KiB bank tile
        {  768u,  256u, 8u }, // odd tile count (3 chunks/col -> depth=1) on 8 cols
        {  512u,  512u, 8u }, // gemm_64x512x512_bf16 tile PDI
        {  512u, 2048u, 8u }, // gemm_1x512x2048_bf16 tile PDI
        { 2048u, 2048u, 8u }, // large LLM projection tile PDI
        { 4096u, 2048u, 8u }, // max N-tile projection PDI
    };
    for (const auto & sc : valid_shapes) {
        size_t spdi = 0u, sinst = 0u;
        const int src = ggml_backend_npu_kiln_compile_matvec_pdi(
                sc.rows, sc.cols, sc.npu_cols, &spdi, &sinst);
        if (src != 0) {
            std::fprintf(stderr, "FAIL: compile_matvec_pdi(%u, %u, %u) returned %d\n",
                         sc.rows, sc.cols, sc.npu_cols, src);
            return 1;
        }
        CHECK(spdi > 256u && sinst >= 16u && (sinst % 4u) == 0u,
              "tiled LLM matvec PDI & insts valid and non-empty");
    }

    // Reject invalid shapes cleanly and verify output sizes reset to 0 on every error path.
    struct {
        uint32_t rows;
        uint32_t cols;
        uint32_t npu_cols;
        const char * label;
    } invalid_cases[] = {
        {  17u,  64u, 4u, "invalid non-multiple-of-32 rows rejected" },
        { 256u,  17u, 8u, "invalid non-multiple-of-32 cols rejected" },
        { 256u, 256u, 3u, "invalid column count (3) rejected" },
        {   0u, 256u, 8u, "zero rows rejected" },
    };
    for (const auto & ic : invalid_cases) {
        size_t bad_pdi = 1u, bad_insts = 1u;
        CHECK(ggml_backend_npu_kiln_compile_matvec_pdi(ic.rows, ic.cols, ic.npu_cols, &bad_pdi, &bad_insts) == -EINVAL,
              ic.label);
        CHECK(bad_pdi == 0u && bad_insts == 0u, "failed compilation resets output sizes to 0");
    }
    std::printf("[PASS] kiln_npu probe (online=%d) + AIE2P compiler (4-col PDI=%zu B / insts=%zu B, 8-col 256x256 PDI=%zu B / insts=%zu B, 8-col 512x128 PDI=%zu B / insts=%zu B)\n",
                online ? 1 : 0, pdi_sz, insts_sz, pdi_256, insts_256, pdi_sz8, insts_sz8);
#else
    std::printf("[PASS] kiln_npu probe (online=%d, kiln offline build)\n", online ? 1 : 0);
#endif
    return 0;
}

static int test_ggml_backend_graph_compute(void) {
    ggml_backend_t be = ggml_backend_npu_kiln_init(nullptr);
    CHECK(be != nullptr, "ggml_backend_npu_kiln_init returned valid handle");
    CHECK(ggml_backend_npu_kiln_is_kiln(be), "ggml_backend_npu_kiln_is_kiln true");

    const int64_t M = 4, K = 64, N = 32;
    struct ggml_init_params params = { 2u * 1024u * 1024u, nullptr, false };
    struct ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr, "ggml_init succeeded");

    struct ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    struct ggml_tensor * x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    struct ggml_tensor * bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
    struct ggml_tensor * xn   = ggml_rms_norm(ctx, x, 1e-5f);
    struct ggml_tensor * mm   = ggml_mul_mat(ctx, w, xn);
    struct ggml_tensor * out  = ggml_add(ctx, mm, bias);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    uint32_t rng = 0x13579bdfu;
    std::vector<float> w_host(static_cast<size_t>(N * K));
    std::vector<float> x_host(static_cast<size_t>(M * K));
    std::vector<float> b_host(static_cast<size_t>(N));
    for (float & v : w_host) v = rand_uniform(&rng, -0.5f, 0.5f);
    for (float & v : x_host) v = rand_uniform(&rng, -1.0f, 1.0f);
    for (float & v : b_host) v = rand_uniform(&rng, -0.25f, 0.25f);

    std::memcpy(w->data,    w_host.data(), w_host.size() * sizeof(float));
    std::memcpy(x->data,    x_host.data(), x_host.size() * sizeof(float));
    std::memcpy(bias->data, b_host.data(), b_host.size() * sizeof(float));

    const enum ggml_status st = ggml_backend_graph_compute(be, gf);
    CHECK(st == GGML_STATUS_SUCCESS, "ggml_backend_graph_compute succeeded");

    struct ggml_npu_kiln_device_info info = {};
    struct ggml_npu_kiln_stats stats = {};
    CHECK(ggml_backend_npu_kiln_get_info(be, &info), "get_info succeeded");
    CHECK(ggml_backend_npu_kiln_get_stats(be, &stats), "get_stats succeeded");

    std::vector<float> ref_xn(static_cast<size_t>(M * K));
    std::vector<float> ref_out(static_cast<size_t>(M * N));
    ref_rmsnorm(M, K, x_host.data(), nullptr, 1e-5f, ref_xn.data());
    ref_gemm_f32(M, N, K, ref_xn.data(), w_host.data(), b_host.data(), ref_out.data());

    const float * got_out = static_cast<const float *>(out->data);
    const float err = max_abs_diff(got_out, ref_out.data(), ref_out.size());
    const float cos_f32 = cosine_similarity(got_out, ref_out.data(), ref_out.size());

    if (!info.npu_online) {
        CHECK(err < 1e-3f, "ggml graph compute FP32 fallback parity < 1e-3");
        CHECK(stats.npu_hw_dispatches == 0u, "offline backend must report 0 hw dispatches");
        CHECK(stats.cpu_fallback_dispatches >= 2u, "offline backend accounts rmsnorm + mul_mat fallbacks");
    } else {
        std::vector<float> ref_xn_bf16(static_cast<size_t>(M * K));
        std::vector<float> ref_out_bf16(static_cast<size_t>(M * N));
        ref_rmsnorm_bf16(M, K, x_host.data(), nullptr, 1e-5f, ref_xn_bf16.data());
        ref_gemm_bf16(M, N, K, ref_xn_bf16.data(), w_host.data(), b_host.data(), ref_out_bf16.data());
        const float err_bf16 = max_abs_diff(got_out, ref_out_bf16.data(), ref_out_bf16.size());
        const float cos_bf16 = cosine_similarity(got_out, ref_out_bf16.data(), ref_out_bf16.size());
        CHECK(err_bf16 < 2e-2f && cos_bf16 > 0.999f, "ggml graph compute BF16 HW parity vs BF16 ref");
        CHECK(err < 0.12f && cos_f32 > 0.998f, "ggml graph compute BF16 HW parity vs FP32 ref");
        CHECK(stats.npu_hw_dispatches > 0u, "online backend records real hw dispatches");
    }

    ggml_free(ctx);
    ggml_backend_free(be);
    std::printf("[PASS] ggml-npu-kiln graph compute (max_err=%.6g, cos=%.6f, hw=%llu, fallback=%llu)\n",
                err, cos_f32,
                static_cast<unsigned long long>(stats.npu_hw_dispatches),
                static_cast<unsigned long long>(stats.cpu_fallback_dispatches));
    return 0;
}

static int test_dmabuf_bridge_and_arbiter(void) {
    struct llama_npu_coop_config cfg = llama_npu_coop_default_config();
    cfg.sram_budget_bytes = 4ULL * 1024ULL * 1024ULL; // 4 MiB AIE2P L2 SRAM budget
    cfg.max_queue_depth   = 8u;

    struct llama_npu_coop_engine * engine = llama_npu_coop_create(&cfg);
    CHECK(engine != nullptr, "coop engine created");
    CHECK(llama_npu_coop_get_sram_budget(engine) == cfg.sram_budget_bytes, "SRAM budget configured");

    // 1. DMA-BUF view allocation + honest zero_copy reporting
    struct llama_npu_telemetry t0 = {};
    llama_npu_coop_get_telemetry(engine, &t0);

    struct llama_dmabuf_view view = {};
    CHECK(llama_npu_coop_dmabuf_alloc(engine, 16384u, &view) == LLAMA_NPU_COOP_OK,
          "dmabuf_alloc succeeded");
    CHECK(view.host_ptr != nullptr && view.size_bytes == 16384u, "dmabuf view mapped");
    CHECK(view.zero_copy_active == t0.zero_copy_dmabuf, "zero_copy_active matches telemetry honestly");
    if (!t0.npu_online) {
        CHECK(!view.zero_copy_active, "non-Strix host reports zero_copy_active=false");
        CHECK(view.dmabuf_fd == -1 && view.gpu_va == 0u && view.npu_va == 0u,
              "host fallback zeroes device addresses and fd");
    } else if (view.zero_copy_active) {
        CHECK(view.gpu_va != 0u && view.npu_va != 0u, "zero-copy active has valid GPU and NPU VAs");
    }
    std::memset(view.host_ptr, 0x5a, view.size_bytes);
    CHECK(static_cast<const uint8_t *>(view.host_ptr)[16383] == 0x5a, "dmabuf view read/write works");
    llama_npu_coop_dmabuf_free(engine, &view);
    CHECK(view.host_ptr == nullptr && view.dmabuf_fd == -1, "dmabuf_free cleared view");

    // Reject invalid / oversized DMA-BUF requests cleanly.
    CHECK(llama_npu_coop_dmabuf_alloc(engine, 0u, &view) == -EINVAL, "zero size rejected");
    CHECK(llama_npu_coop_dmabuf_alloc(engine, cfg.max_dmabuf_bytes + 1u, &view) == -EOVERFLOW,
          "oversized dmabuf rejected");
    CHECK(llama_npu_coop_dmabuf_import_fd(engine, -1, 4096u, &view) == -EINVAL,
          "negative fd import rejected");

    // 2. LPDDR5X bandwidth-aware arbiter checks
    llama_npu_coop_set_igpu_phase(engine, LLAMA_IGPU_PHASE_DECODE_BW_BOUND);
    CHECK(llama_npu_coop_get_igpu_phase(engine) == LLAMA_IGPU_PHASE_DECODE_BW_BOUND,
          "phase set to DECODE_BW_BOUND");

    bool fits_sram = false;
    // Small SRAM-resident draft / SLKP working set (512 KiB <= 4 MiB) -> ALLOWED even during decode!
    CHECK(llama_npu_coop_arbiter_check(
              engine, 512ULL * 1024ULL, LLAMA_NPU_WORKLOAD_DRAFT_STEP, &fits_sram)
          == LLAMA_NPU_ARBITER_ALLOW_SRAM,
          "SRAM-resident draft allowed during decode");
    CHECK(fits_sram, "fits_sram true for 512 KiB");

    CHECK(llama_npu_coop_arbiter_check(
              engine, 1ULL * 1024ULL * 1024ULL, LLAMA_NPU_WORKLOAD_SLKP_DCBOX, &fits_sram)
          == LLAMA_NPU_ARBITER_ALLOW_SRAM,
          "SRAM-resident SLKP+DC-Box allowed during decode");
    CHECK(fits_sram, "fits_sram true for 1 MiB");

    // Large DRAM-bound prefill working set (8 MiB > 4 MiB) -> DEFERRED during decode!
    CHECK(llama_npu_coop_arbiter_check(
              engine, 8ULL * 1024ULL * 1024ULL, LLAMA_NPU_WORKLOAD_PREFILL_PROJ, &fits_sram)
          == LLAMA_NPU_ARBITER_DEFER,
          "DRAM-bound prefill deferred during decode");
    CHECK(!fits_sram, "fits_sram false for 8 MiB");

    // Actual large prefill projection call during DECODE_BW_BOUND must defer & increment counter!
    const int64_t pM = 32, pK = 1024, pN = 1280; // W = 1280*1024*4 = 5.24 MiB > 4 MiB SRAM budget
    std::vector<float> big_x(static_cast<size_t>(pM * pK), 0.01f);
    std::vector<float> big_w(static_cast<size_t>(pN * pK), 0.02f);
    std::vector<float> big_y(static_cast<size_t>(pM * pN), 0.0f);

    struct llama_npu_prefill_proj_params pp = {};
    pp.M       = pM;
    pp.K       = pK;
    pp.N       = pN;
    pp.x_in    = big_x.data();
    pp.x_dtype = GGML_NPU_KILN_ACT_FP32;
    pp.w_data  = big_w.data();
    pp.w_dtype = GGML_NPU_KILN_W_FP32;
    pp.y_out   = big_y.data();

    bool used_hw = true;
    int rc = llama_npu_coop_prefill_proj(engine, &pp, &used_hw);
    CHECK(rc == LLAMA_NPU_COOP_DEFERRED, "DRAM-bound prefill_proj deferred during iGPU decode");
    CHECK(!used_hw, "deferred prefill did not dispatch");

    struct llama_npu_telemetry t1 = {};
    llama_npu_coop_get_telemetry(engine, &t1);
    CHECK(t1.arbiter_deferrals == 1u, "arbiter_deferrals incremented to 1");

    // Switch to COMPUTE_OR_IDLE -> same DRAM-bound prefill is now ALLOWED and succeeds!
    llama_npu_coop_set_igpu_phase(engine, LLAMA_IGPU_PHASE_COMPUTE_OR_IDLE);
    CHECK(llama_npu_coop_arbiter_check(
              engine, 8ULL * 1024ULL * 1024ULL, LLAMA_NPU_WORKLOAD_PREFILL_PROJ, &fits_sram)
          == LLAMA_NPU_ARBITER_ALLOW_DRAM,
          "DRAM-bound prefill allowed during COMPUTE_OR_IDLE");

    rc = llama_npu_coop_prefill_proj(engine, &pp, &used_hw);
    CHECK(rc == LLAMA_NPU_COOP_OK, "DRAM-bound prefill_proj executed during COMPUTE_OR_IDLE");
    const float expected_val = static_cast<float>(pK) * 0.01f * 0.02f;
    if (!used_hw) {
        CHECK(std::fabs(big_y[0] - expected_val) < 1e-3f, "large prefill_proj FP32 fallback matches");
    } else {
        // Native AIE2P BF16 path tiles K in chunks of 256 with BF16-rounded inputs/tile outputs.
        const float a_bf16 = bf16_round(0.01f);
        const float w_bf16 = bf16_round(0.02f);
        float expected_bf16 = 0.0f;
        for (int64_t k0 = 0; k0 < pK; k0 += 256) {
            const int64_t kr = std::min<int64_t>(256, pK - k0);
            expected_bf16 += bf16_round(static_cast<float>(kr) * a_bf16 * w_bf16);
        }
        CHECK(std::fabs(big_y[0] - expected_bf16) < 2e-2f, "large prefill_proj matches BF16 reference");
        CHECK(std::fabs(big_y[0] - expected_val) < 0.12f, "large prefill_proj matches FP32 reference within BF16 tolerance");
    }

    llama_npu_coop_destroy(engine);
    std::printf("[PASS] DMA-BUF bridge & LPDDR5X bandwidth arbiter (deferrals=1 during decode, allowed on idle)\n");
    return 0;
}

static int test_cooperative_workloads_parity(void) {
    struct llama_npu_coop_config cfg = llama_npu_coop_default_config();
    cfg.sram_budget_bytes = 4ULL * 1024ULL * 1024ULL;
    cfg.max_queue_depth   = 16u;

    struct llama_npu_coop_engine * engine = llama_npu_coop_create(&cfg);
    CHECK(engine != nullptr, "coop engine created");

    // Keep iGPU in DECODE_BW_BOUND to verify SRAM-resident draft & SLKP execute concurrently!
    llama_npu_coop_set_igpu_phase(engine, LLAMA_IGPU_PHASE_DECODE_BW_BOUND);

    uint32_t rng = 0x2468ace0u;

    // ------------------------------------------------------------------------
    // Workload 1: Async draft step parity across FP32, BF16, INT8, INT4 weights
    // ------------------------------------------------------------------------
    const int64_t dM = 4, dK = 64, dN = 48;
    std::vector<float> x(static_cast<size_t>(dM * dK));
    std::vector<float> norm_w(static_cast<size_t>(dK));
    std::vector<float> bias(static_cast<size_t>(dN));
    for (float & v : x)      v = rand_uniform(&rng, -1.5f, 1.5f);
    for (float & v : norm_w) v = rand_uniform(&rng, 0.5f, 1.5f);
    for (float & v : bias)   v = rand_uniform(&rng, -0.3f, 0.3f);

    std::vector<float> x_norm(static_cast<size_t>(dM * dK));
    ref_rmsnorm(dM, dK, x.data(), norm_w.data(), 1e-5f, x_norm.data());

    // 1a. INT8 per-row quantized weights + RMSNorm + bias + SiLU
    std::vector<int8_t> w_i8(static_cast<size_t>(dN * dK));
    std::vector<float>  s_i8(static_cast<size_t>(dN));
    std::vector<float>  w_i8_deq(static_cast<size_t>(dN * dK));
    for (int64_t n = 0; n < dN; ++n) {
        s_i8[static_cast<size_t>(n)] = rand_uniform(&rng, 0.005f, 0.02f);
        for (int64_t k = 0; k < dK; ++k) {
            const int8_t q = static_cast<int8_t>((static_cast<int>(xorshift32(&rng) % 255u)) - 127);
            w_i8[static_cast<size_t>(n * dK + k)]     = q;
            w_i8_deq[static_cast<size_t>(n * dK + k)] = static_cast<float>(q) * s_i8[static_cast<size_t>(n)];
        }
    }

    std::vector<float> y_i8(static_cast<size_t>(dM * dN), 0.0f);
    std::vector<float> ref_i8(static_cast<size_t>(dM * dN), 0.0f);
    ref_gemm_f32(dM, dN, dK, x_norm.data(), w_i8_deq.data(), bias.data(), ref_i8.data());
    for (float & v : ref_i8) v = ref_silu(v);

    struct llama_npu_draft_step_params dp_i8 = {};
    dp_i8.M           = dM;
    dp_i8.K           = dK;
    dp_i8.N           = dN;
    dp_i8.x_in        = x.data();
    dp_i8.norm_weight = norm_w.data();
    dp_i8.rms_eps     = 1e-5f;
    dp_i8.w_data      = w_i8.data();
    dp_i8.w_dtype     = GGML_NPU_KILN_W_INT8;
    dp_i8.w_scales    = s_i8.data();
    dp_i8.bias        = bias.data();
    dp_i8.activation  = LLAMA_NPU_ACT_SILU;
    dp_i8.y_out       = y_i8.data();

    // 1b. INT4 packed signed weights + GELU (submitted concurrently with 1a!)
    const int64_t row_bytes_i4 = (dK + 1) / 2;
    std::vector<uint8_t> w_i4(static_cast<size_t>(dN * row_bytes_i4), 0u);
    std::vector<float>   s_i4(static_cast<size_t>(dN));
    std::vector<float>   w_i4_deq(static_cast<size_t>(dN * dK));
    for (int64_t n = 0; n < dN; ++n) {
        s_i4[static_cast<size_t>(n)] = rand_uniform(&rng, 0.02f, 0.08f);
        for (int64_t k = 0; k < dK; ++k) {
            const int8_t q = static_cast<int8_t>((static_cast<int>(xorshift32(&rng) % 15u)) - 7); // [-7, 7]
            const uint8_t nib = static_cast<uint8_t>(q & 0x0f);
            uint8_t & byte = w_i4[static_cast<size_t>(n * row_bytes_i4 + (k >> 1))];
            if ((k & 1) == 0) byte = static_cast<uint8_t>((byte & 0xf0u) | nib);
            else              byte = static_cast<uint8_t>((byte & 0x0fu) | (nib << 4));
            w_i4_deq[static_cast<size_t>(n * dK + k)] = static_cast<float>(q) * s_i4[static_cast<size_t>(n)];
        }
    }

    std::vector<float> y_i4(static_cast<size_t>(dM * dN), 0.0f);
    std::vector<float> ref_i4(static_cast<size_t>(dM * dN), 0.0f);
    ref_gemm_f32(dM, dN, dK, x.data(), w_i4_deq.data(), bias.data(), ref_i4.data());
    for (float & v : ref_i4) v = ref_gelu(v);

    struct llama_npu_draft_step_params dp_i4 = {};
    dp_i4.M           = dM;
    dp_i4.K           = dK;
    dp_i4.N           = dN;
    dp_i4.x_in        = x.data();
    dp_i4.norm_weight = nullptr;
    dp_i4.w_data      = w_i4.data();
    dp_i4.w_dtype     = GGML_NPU_KILN_W_INT4;
    dp_i4.w_scales    = s_i4.data();
    dp_i4.bias        = bias.data();
    dp_i4.activation  = LLAMA_NPU_ACT_GELU;
    dp_i4.y_out       = y_i4.data();

    struct llama_npu_coop_future * f_i8 = nullptr;
    struct llama_npu_coop_future * f_i4 = nullptr;
    CHECK(llama_npu_coop_draft_step(engine, &dp_i8, &f_i8) == LLAMA_NPU_COOP_OK,
          "async INT8 draft_step enqueued during decode");
    CHECK(llama_npu_coop_draft_step(engine, &dp_i4, &f_i4) == LLAMA_NPU_COOP_OK,
          "async INT4 draft_step enqueued during decode");

    bool hw_i8 = false, hw_i4 = false;
    CHECK(llama_npu_coop_future_wait(f_i8, 5000u, &hw_i8) == LLAMA_NPU_COOP_OK,
          "INT8 draft future completed");
    CHECK(llama_npu_coop_future_wait(f_i4, 5000u, &hw_i4) == LLAMA_NPU_COOP_OK,
          "INT4 draft future completed");
    CHECK(llama_npu_coop_future_is_ready(f_i8) && llama_npu_coop_future_is_ready(f_i4),
          "completed futures report ready");
    llama_npu_coop_future_free(f_i8);
    llama_npu_coop_future_free(f_i4);

    const float err_i8 = max_abs_diff(y_i8.data(), ref_i8.data(), ref_i8.size());
    const float err_i4 = max_abs_diff(y_i4.data(), ref_i4.data(), ref_i4.size());
    const float cos_i8 = cosine_similarity(y_i8.data(), ref_i8.data(), ref_i8.size());
    const float cos_i4 = cosine_similarity(y_i4.data(), ref_i4.data(), ref_i4.size());
    if (!hw_i8) {
        CHECK(err_i8 < 1e-3f, "INT8 draft_step FP32 fallback parity < 1e-3");
    } else {
        std::vector<float> x_norm_bf16(static_cast<size_t>(dM * dK));
        std::vector<float> ref_i8_bf16(static_cast<size_t>(dM * dN));
        ref_rmsnorm_bf16(dM, dK, x.data(), norm_w.data(), 1e-5f, x_norm_bf16.data());
        ref_gemm_bf16(dM, dN, dK, x_norm_bf16.data(), w_i8_deq.data(), bias.data(), ref_i8_bf16.data());
        for (float & v : ref_i8_bf16) v = ref_silu(v);
        CHECK(max_abs_diff(y_i8.data(), ref_i8_bf16.data(), ref_i8_bf16.size()) < 2e-2f &&
              cosine_similarity(y_i8.data(), ref_i8_bf16.data(), ref_i8_bf16.size()) > 0.999f,
              "INT8 draft_step BF16 HW parity vs BF16 ref");
        CHECK(err_i8 < 0.12f && cos_i8 > 0.998f, "INT8 draft_step BF16 HW parity vs FP32 ref");
    }
    if (!hw_i4) {
        CHECK(err_i4 < 1e-3f, "INT4 draft_step FP32 fallback parity < 1e-3");
    } else {
        std::vector<float> ref_i4_bf16(static_cast<size_t>(dM * dN));
        ref_gemm_bf16(dM, dN, dK, x.data(), w_i4_deq.data(), bias.data(), ref_i4_bf16.data());
        for (float & v : ref_i4_bf16) v = ref_gelu(v);
        CHECK(max_abs_diff(y_i4.data(), ref_i4_bf16.data(), ref_i4_bf16.size()) < 2e-2f &&
              cosine_similarity(y_i4.data(), ref_i4_bf16.data(), ref_i4_bf16.size()) > 0.999f,
              "INT4 draft_step BF16 HW parity vs BF16 ref");
        CHECK(err_i4 < 0.12f && cos_i4 > 0.998f, "INT4 draft_step BF16 HW parity vs FP32 ref");
    }

    // ------------------------------------------------------------------------
    // Workload 2: Gemma-4 / dense prefill projection with BF16 activations & weights
    // ------------------------------------------------------------------------
    llama_npu_coop_set_igpu_phase(engine, LLAMA_IGPU_PHASE_COMPUTE_OR_IDLE);
    const int64_t pM = 16, pK = 64, pN = 64;
    std::vector<uint16_t> px_bf16(static_cast<size_t>(pM * pK));
    std::vector<uint16_t> pw_bf16(static_cast<size_t>(pN * pK));
    std::vector<float>    px_f32(static_cast<size_t>(pM * pK));
    std::vector<float>    pw_f32(static_cast<size_t>(pN * pK));
    std::vector<float>    pbias(static_cast<size_t>(pN));
    for (size_t i = 0u; i < px_bf16.size(); ++i) {
        px_bf16[i] = f32_to_bf16(rand_uniform(&rng, -1.0f, 1.0f));
        px_f32[i]  = bf16_to_f32(px_bf16[i]);
    }
    for (size_t i = 0u; i < pw_bf16.size(); ++i) {
        pw_bf16[i] = f32_to_bf16(rand_uniform(&rng, -0.5f, 0.5f));
        pw_f32[i]  = bf16_to_f32(pw_bf16[i]);
    }
    for (float & v : pbias) v = rand_uniform(&rng, -0.2f, 0.2f);

    std::vector<float> py_out(static_cast<size_t>(pM * pN), 0.0f);
    std::vector<float> py_ref(static_cast<size_t>(pM * pN), 0.0f);
    ref_gemm_f32(pM, pN, pK, px_f32.data(), pw_f32.data(), pbias.data(), py_ref.data());

    struct llama_npu_prefill_proj_params pp = {};
    pp.M       = pM;
    pp.K       = pK;
    pp.N       = pN;
    pp.x_in    = px_bf16.data();
    pp.x_dtype = GGML_NPU_KILN_ACT_BF16;
    pp.w_data  = pw_bf16.data();
    pp.w_dtype = GGML_NPU_KILN_W_BF16;
    pp.bias    = pbias.data();
    pp.y_out   = py_out.data();

    bool hw_prefill = false;
    CHECK(llama_npu_coop_prefill_proj(engine, &pp, &hw_prefill) == LLAMA_NPU_COOP_OK,
          "BF16 prefill_proj succeeded");
    const float err_prefill = max_abs_diff(py_out.data(), py_ref.data(), py_ref.size());
    const float cos_prefill = cosine_similarity(py_out.data(), py_ref.data(), py_ref.size());
    if (!hw_prefill) {
        CHECK(err_prefill < 1e-3f, "BF16 prefill_proj FP32 fallback parity < 1e-3");
    } else {
        std::vector<float> py_ref_bf16(static_cast<size_t>(pM * pN));
        ref_gemm_bf16(pM, pN, pK, px_f32.data(), pw_f32.data(), pbias.data(), py_ref_bf16.data());
        CHECK(max_abs_diff(py_out.data(), py_ref_bf16.data(), py_ref_bf16.size()) < 2e-2f &&
              cosine_similarity(py_out.data(), py_ref_bf16.data(), py_ref_bf16.size()) > 0.999f,
              "BF16 prefill_proj BF16 HW parity vs BF16 ref");
        CHECK(err_prefill < 0.12f && cos_prefill > 0.998f, "BF16 prefill_proj BF16 HW parity vs FP32 ref");
    }

    // ------------------------------------------------------------------------
    // Workload 3: SLKP 3-layer lookahead query proj + DC-Box Super-Box scoring
    // ------------------------------------------------------------------------
    // Switch back to DECODE_BW_BOUND -> SLKP+DC-Box is SRAM-resident so it MUST run concurrently!
    llama_npu_coop_set_igpu_phase(engine, LLAMA_IGPU_PHASE_DECODE_BW_BOUND);

    const int32_t n_lookahead = 3;
    const int64_t sK = 64, sD = 32, n_boxes = 64;
    const int32_t top_k = 8;

    std::vector<float> hidden(static_cast<size_t>(sK));
    for (float & v : hidden) v = rand_uniform(&rng, -1.0f, 1.0f);

    std::vector<std::vector<float>> slkp_norm(static_cast<size_t>(n_lookahead), std::vector<float>(static_cast<size_t>(sK)));
    std::vector<std::vector<float>> slkp_wq(static_cast<size_t>(n_lookahead), std::vector<float>(static_cast<size_t>(sD * sK)));
    std::vector<const float *> norm_ptrs(static_cast<size_t>(n_lookahead));
    std::vector<const void *>  wq_ptrs(static_cast<size_t>(n_lookahead));

    for (int32_t l = 0; l < n_lookahead; ++l) {
        for (float & v : slkp_norm[static_cast<size_t>(l)]) v = rand_uniform(&rng, 0.7f, 1.3f);
        for (float & v : slkp_wq[static_cast<size_t>(l)])   v = rand_uniform(&rng, -0.4f, 0.4f);
        norm_ptrs[static_cast<size_t>(l)] = slkp_norm[static_cast<size_t>(l)].data();
        wq_ptrs[static_cast<size_t>(l)]   = slkp_wq[static_cast<size_t>(l)].data();
    }

    // Build 64 valid Level-2 DC-Box Super-Boxes [k_min, k_max] and sample interior keys k_inner
    std::vector<float> k_min(static_cast<size_t>(n_boxes * sD));
    std::vector<float> k_max(static_cast<size_t>(n_boxes * sD));
    std::vector<float> k_inner(static_cast<size_t>(n_boxes * sD));
    for (size_t i = 0u; i < k_min.size(); ++i) {
        const float lo = rand_uniform(&rng, -1.5f, 0.5f);
        const float hi = lo + rand_uniform(&rng, 0.05f, 1.0f);
        k_min[i]   = lo;
        k_max[i]   = hi;
        k_inner[i] = lo + rand_uniform(&rng, 0.0f, 1.0f) * (hi - lo);
    }

    std::vector<float>   q_out(static_cast<size_t>(n_lookahead * sD), 0.0f);
    std::vector<float>   scores_out(static_cast<size_t>(n_lookahead * n_boxes), 0.0f);
    std::vector<int32_t> topk_out(static_cast<size_t>(n_lookahead * top_k), -1);

    struct llama_npu_slkp_dcbox_params sp = {};
    sp.n_lookahead  = n_lookahead;
    sp.K            = sK;
    sp.D            = sD;
    sp.n_boxes      = n_boxes;
    sp.hidden_in    = hidden.data();
    sp.norm_weights = norm_ptrs.data();
    sp.rms_eps      = 1e-5f;
    sp.w_q_layers   = wq_ptrs.data();
    sp.w_dtype      = GGML_NPU_KILN_W_FP32;
    sp.k_min        = k_min.data();
    sp.k_max        = k_max.data();
    sp.q_out        = q_out.data();
    sp.scores_out   = scores_out.data();
    sp.top_k        = top_k;
    sp.topk_indices = topk_out.data();

    bool hw_slkp = false;
    CHECK(llama_npu_coop_slkp_dcbox(engine, &sp, &hw_slkp) == LLAMA_NPU_COOP_OK,
          "SLKP 3-layer + DC-Box scoring succeeded during decode");

    float max_q_err = 0.0f;
    float max_s_err = 0.0f;
    float min_q_cos = 1.0f;
    float min_s_cos = 1.0f;
    for (int32_t l = 0; l < n_lookahead; ++l) {
        std::vector<float> ref_h(static_cast<size_t>(sK));
        std::vector<float> ref_q(static_cast<size_t>(sD));
        ref_rmsnorm(1, sK, hidden.data(), slkp_norm[static_cast<size_t>(l)].data(), 1e-5f, ref_h.data());
        ref_gemm_f32(1, sD, sK, ref_h.data(), slkp_wq[static_cast<size_t>(l)].data(), nullptr, ref_q.data());

        const float * got_q = q_out.data() + static_cast<size_t>(l * sD);
        const float qe = max_abs_diff(got_q, ref_q.data(), static_cast<size_t>(sD));
        const float qc = cosine_similarity(got_q, ref_q.data(), static_cast<size_t>(sD));
        if (qe > max_q_err) max_q_err = qe;
        if (qc < min_q_cos) min_q_cos = qc;

        if (hw_slkp) {
            std::vector<float> ref_h_bf16(static_cast<size_t>(sK));
            std::vector<float> ref_q_bf16(static_cast<size_t>(sD));
            ref_rmsnorm_bf16(1, sK, hidden.data(), slkp_norm[static_cast<size_t>(l)].data(), 1e-5f, ref_h_bf16.data());
            ref_gemm_bf16(1, sD, sK, ref_h_bf16.data(), slkp_wq[static_cast<size_t>(l)].data(), nullptr, ref_q_bf16.data());
            CHECK(max_abs_diff(got_q, ref_q_bf16.data(), static_cast<size_t>(sD)) < 2e-2f &&
                  cosine_similarity(got_q, ref_q_bf16.data(), static_cast<size_t>(sD)) > 0.999f,
                  "SLKP lookahead Q-proj BF16 HW parity vs BF16 ref");
        }

        std::vector<float> ref_scores(static_cast<size_t>(n_boxes));
        const double bound_slack = hw_slkp ? 0.25 : 1e-3;
        for (int64_t b = 0; b < n_boxes; ++b) {
            double ub = 0.0;
            double inner_dot = 0.0;
            for (int64_t d = 0; d < sD; ++d) {
                const double qv = ref_q[static_cast<size_t>(d)];
                const double p0 = qv * k_min[static_cast<size_t>(b * sD + d)];
                const double p1 = qv * k_max[static_cast<size_t>(b * sD + d)];
                ub += (p0 > p1) ? p0 : p1;
                inner_dot += qv * k_inner[static_cast<size_t>(b * sD + d)];
            }
            ref_scores[static_cast<size_t>(b)] = static_cast<float>(ub);
            // Mathematical soundness check: DC-Box score >= any interior key dot product (zero false negatives!)
            const float got_score = scores_out[static_cast<size_t>(l * n_boxes + b)];
            CHECK(static_cast<double>(got_score) + bound_slack >= inner_dot,
                  "DC-Box upper bound must dominate all interior keys");
        }

        const float * got_scores = scores_out.data() + static_cast<size_t>(l * n_boxes);
        const float se = max_abs_diff(got_scores, ref_scores.data(), static_cast<size_t>(n_boxes));
        const float sc = cosine_similarity(got_scores, ref_scores.data(), static_cast<size_t>(n_boxes));
        if (se > max_s_err) max_s_err = se;
        if (sc < min_s_cos) min_s_cos = sc;

        if (hw_slkp) {
            std::vector<float> ref_scores_bf16(static_cast<size_t>(n_boxes));
            ref_dcbox_bf16(n_boxes, sD, got_q, k_min.data(), k_max.data(), ref_scores_bf16.data());
            CHECK(max_abs_diff(got_scores, ref_scores_bf16.data(), static_cast<size_t>(n_boxes)) < 2e-2f &&
                  cosine_similarity(got_scores, ref_scores_bf16.data(), static_cast<size_t>(n_boxes)) > 0.999f,
                  "DC-Box Super-Box BF16 HW parity vs BF16 ref");
        }

        // Verify top-k ordering is monotonically non-increasing and matches reference top-1
        std::vector<int32_t> ref_order(static_cast<size_t>(n_boxes));
        std::iota(ref_order.begin(), ref_order.end(), 0);
        std::partial_sort(ref_order.begin(), ref_order.begin() + top_k, ref_order.end(),
                          [&ref_scores](int32_t a, int32_t b) {
                              return ref_scores[static_cast<size_t>(a)] > ref_scores[static_cast<size_t>(b)];
                          });
        for (int32_t k = 0; k < top_k; ++k) {
            const int32_t idx = topk_out[static_cast<size_t>(l * top_k + k)];
            CHECK(idx >= 0 && idx < n_boxes, "top-k index in range");
            if (k > 0) {
                const int32_t prev = topk_out[static_cast<size_t>(l * top_k + k - 1)];
                CHECK(scores_out[static_cast<size_t>(l * n_boxes + prev)] >=
                      scores_out[static_cast<size_t>(l * n_boxes + idx)],
                      "top-k indices sorted descending");
            }
        }
        const int32_t got_top1 = topk_out[static_cast<size_t>(l * top_k)];
        if (!hw_slkp) {
            CHECK(got_top1 == ref_order[0], "top-1 DC-Box matches reference");
        } else {
            CHECK(ref_scores[static_cast<size_t>(got_top1)] + 0.25f >= ref_scores[static_cast<size_t>(ref_order[0])],
                  "BF16 HW top-1 DC-Box score within BF16 tolerance of FP32 top-1");
        }
    }
    if (!hw_slkp) {
        CHECK(max_q_err < 1e-3f, "SLKP lookahead Q-proj FP32 fallback parity < 1e-3");
        CHECK(max_s_err < 1e-3f, "DC-Box Super-Box score FP32 fallback parity < 1e-3");
    } else {
        CHECK(max_q_err < 0.12f && min_q_cos > 0.998f, "SLKP lookahead Q-proj BF16 HW parity vs FP32 ref");
        CHECK(max_s_err < 0.25f && min_s_cos > 0.998f, "DC-Box Super-Box score BF16 HW parity vs FP32 ref");
    }

    // Verify honest telemetry accounting after all 3 workloads
    struct llama_npu_telemetry tel = {};
    llama_npu_coop_get_telemetry(engine, &tel);
    if (!tel.npu_online) {
        CHECK(tel.npu_hw_dispatches == 0u, "offline host keeps npu_hw_dispatches == 0");
        CHECK(tel.cpu_fallback_dispatches >= 10u, "offline host accurately counts all CPU fallbacks");
        CHECK(tel.utilization_pct == 0.0, "offline utilization_pct == 0.0");
    } else {
        CHECK(tel.npu_hw_dispatches > 0u, "online host counts real HW dispatches");
    }

    llama_npu_coop_destroy(engine);
    std::printf("[PASS] cooperative workloads parity (draft_i8=%.2e, draft_i4=%.2e, prefill_bf16=%.2e, slkp_q=%.2e, dcbox=%.2e, hw=%llu, fb=%llu)\n",
                err_i8, err_i4, err_prefill, max_q_err, max_s_err,
                static_cast<unsigned long long>(tel.npu_hw_dispatches),
                static_cast<unsigned long long>(tel.cpu_fallback_dispatches));
    return 0;
}

static int test_async_queue_and_clean_shutdown(void) {
    struct llama_npu_coop_config cfg = llama_npu_coop_default_config();
    cfg.max_queue_depth = 8u;

    struct llama_npu_coop_engine * engine = llama_npu_coop_create(&cfg);
    CHECK(engine != nullptr, "coop engine created");

    const int64_t M = 2, K = 32, N = 32;
    constexpr int N_JOBS = 12;
    std::vector<std::vector<float>> xs(N_JOBS, std::vector<float>(static_cast<size_t>(M * K)));
    std::vector<std::vector<float>> ys(N_JOBS, std::vector<float>(static_cast<size_t>(M * N), 0.0f));
    std::vector<float> w(static_cast<size_t>(N * K));

    uint32_t rng = 0xfeedfaceu;
    for (float & v : w) v = rand_uniform(&rng, -0.5f, 0.5f);
    for (int j = 0; j < N_JOBS; ++j) {
        for (float & v : xs[static_cast<size_t>(j)]) v = rand_uniform(&rng, -1.0f, 1.0f);
    }

    std::vector<struct llama_npu_coop_future *> futures;
    futures.reserve(N_JOBS);

    for (int j = 0; j < N_JOBS; ++j) {
        struct llama_npu_draft_step_params dp = {};
        dp.M       = M;
        dp.K       = K;
        dp.N       = N;
        dp.x_in    = xs[static_cast<size_t>(j)].data();
        dp.w_data  = w.data();
        dp.w_dtype = GGML_NPU_KILN_W_FP32;
        dp.y_out   = ys[static_cast<size_t>(j)].data();

        struct llama_npu_coop_future * f = nullptr;
        int rc = llama_npu_coop_draft_step(engine, &dp, &f);
        // Bounded queue may return QUEUE_FULL if worker hasn't drained yet; drain oldest and retry.
        while (rc == LLAMA_NPU_COOP_QUEUE_FULL && !futures.empty()) {
            CHECK(llama_npu_coop_future_wait(futures.front(), 5000u, nullptr) == LLAMA_NPU_COOP_OK,
                  "drain oldest future");
            llama_npu_coop_future_free(futures.front());
            futures.erase(futures.begin());
            rc = llama_npu_coop_draft_step(engine, &dp, &f);
        }
        CHECK(rc == LLAMA_NPU_COOP_OK && f != nullptr, "draft_step enqueued");
        futures.push_back(f);
    }

    for (struct llama_npu_coop_future * f : futures) {
        CHECK(llama_npu_coop_future_wait(f, 5000u, nullptr) == LLAMA_NPU_COOP_OK,
              "queued draft future completed");
        llama_npu_coop_future_free(f);
    }

    struct llama_npu_telemetry async_tel = {};
    llama_npu_coop_get_telemetry(engine, &async_tel);

    for (int j = 0; j < N_JOBS; ++j) {
        std::vector<float> ref(static_cast<size_t>(M * N));
        ref_gemm_f32(M, N, K, xs[static_cast<size_t>(j)].data(), w.data(), nullptr, ref.data());
        const float err = max_abs_diff(ys[static_cast<size_t>(j)].data(), ref.data(), ref.size());
        const float cos_f32 = cosine_similarity(ys[static_cast<size_t>(j)].data(), ref.data(), ref.size());
        if (!async_tel.npu_online) {
            CHECK(err < 1e-3f, "async draft job FP32 fallback output matches reference");
        } else {
            std::vector<float> ref_bf16(static_cast<size_t>(M * N));
            ref_gemm_bf16(M, N, K, xs[static_cast<size_t>(j)].data(), w.data(), nullptr, ref_bf16.data());
            CHECK(max_abs_diff(ys[static_cast<size_t>(j)].data(), ref_bf16.data(), ref_bf16.size()) < 2e-2f &&
                  cosine_similarity(ys[static_cast<size_t>(j)].data(), ref_bf16.data(), ref_bf16.size()) > 0.999f,
                  "async draft job BF16 HW output matches BF16 reference");
            CHECK(err < 0.12f && cos_f32 > 0.998f,
                  "async draft job BF16 HW output matches FP32 reference");
        }
    }

    llama_npu_coop_destroy(engine);

    // Rapid create/destroy stress test to verify clean worker thread join (zero leaks/deadlocks).
    for (int iter = 0; iter < 5; ++iter) {
        struct llama_npu_coop_engine * tmp = llama_npu_coop_create(&cfg);
        CHECK(tmp != nullptr, "rapid create succeeded");
        llama_npu_coop_destroy(tmp);
    }

    std::printf("[PASS] async bounded draft queue (%d jobs) + clean shutdown (0 thread leaks)\n", N_JOBS);
    return 0;
}

static float rel_l2_err(const float * got, const float * ref, size_t n) {
    double err_sq = 0.0;
    double ref_sq = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        const double r = static_cast<double>(ref[i]);
        err_sq += d * d;
        ref_sq += r * r;
    }
    return ref_sq > 0.0 ? static_cast<float>(std::sqrt(err_sq / ref_sq)) : static_cast<float>(std::sqrt(err_sq));
}

static int test_tiled_gemm_llm_shapes_and_dtypes(void) {
    ggml_backend_t be = ggml_backend_npu_kiln_init(nullptr);
    CHECK(be != nullptr, "ggml_backend_npu_kiln_init succeeded");

    struct ggml_npu_kiln_device_info info = {};
    CHECK(ggml_backend_npu_kiln_get_info(be, &info), "get_info succeeded");

    uint32_t rng = 0x9e3779b9u;

    // 1. Tiled LLM decode projection: (M=1, N=512, K=2048) across BF16, INT8, INT4 weights
    {
        const int64_t M = 1, N = 512, K = 2048;
        std::vector<uint16_t> x_bf16(static_cast<size_t>(M * K));
        std::vector<float>    x_f32(static_cast<size_t>(M * K));
        std::vector<float>    bias(static_cast<size_t>(N));
        for (size_t i = 0u; i < x_bf16.size(); ++i) {
            x_bf16[i] = f32_to_bf16(rand_uniform(&rng, -0.5f, 0.5f));
            x_f32[i]  = bf16_to_f32(x_bf16[i]);
        }
        for (float & v : bias) v = rand_uniform(&rng, -0.1f, 0.1f);

        // 1a. BF16 x BF16 (exact gemm_1x512x2048_bf16 shape)
        std::vector<uint16_t> w_bf16(static_cast<size_t>(N * K));
        std::vector<float>    w_bf16_f32(static_cast<size_t>(N * K));
        for (size_t i = 0u; i < w_bf16.size(); ++i) {
            w_bf16[i]     = f32_to_bf16(rand_uniform(&rng, -0.2f, 0.2f));
            w_bf16_f32[i] = bf16_to_f32(w_bf16[i]);
        }
        std::vector<float> y_bf16(static_cast<size_t>(M * N), 0.0f);
        std::vector<float> ref_bf16_f32(static_cast<size_t>(M * N), 0.0f);
        ref_gemm_f32(M, N, K, x_f32.data(), w_bf16_f32.data(), bias.data(), ref_bf16_f32.data());

        bool used_hw_bf16 = false;
        int rc = ggml_backend_npu_kiln_gemm(
                be, M, N, K,
                x_bf16.data(), GGML_NPU_KILN_ACT_BF16,
                w_bf16.data(), GGML_NPU_KILN_W_BF16,
                nullptr, bias.data(), y_bf16.data(), &used_hw_bf16);
        CHECK(rc == 0, "tiled (1, 512, 2048) BF16 GEMM succeeded");
        if (info.npu_online) {
            CHECK(used_hw_bf16, "online NPU must execute tiled (1, 512, 2048) BF16 GEMM on HW");
            std::vector<float> ref_hw(static_cast<size_t>(M * N));
            ref_gemm_bf16(M, N, K, x_f32.data(), w_bf16_f32.data(), bias.data(), ref_hw.data());
            CHECK(max_abs_diff(y_bf16.data(), ref_hw.data(), ref_hw.size()) < 2e-2f &&
                  cosine_similarity(y_bf16.data(), ref_hw.data(), ref_hw.size()) > 0.999f,
                  "tiled (1, 512, 2048) BF16 HW parity vs BF16 ref");
            CHECK(rel_l2_err(y_bf16.data(), ref_bf16_f32.data(), ref_bf16_f32.size()) < 1e-2f,
                  "tiled (1, 512, 2048) BF16 HW parity vs FP32 ref");
        } else {
            CHECK(rel_l2_err(y_bf16.data(), ref_bf16_f32.data(), ref_bf16_f32.size()) < 1e-3f &&
                  max_abs_diff(y_bf16.data(), ref_bf16_f32.data(), ref_bf16_f32.size()) < 1e-3f,
                  "tiled (1, 512, 2048) BF16 GEMM parity < 1e-3");
        }

        // 1b. INT8 weights (bits=8) with per-row scales
        std::vector<int8_t> w_i8(static_cast<size_t>(N * K));
        std::vector<float>  s_i8(static_cast<size_t>(N));
        std::vector<float>  w_i8_deq(static_cast<size_t>(N * K));
        for (int64_t n = 0; n < N; ++n) {
            s_i8[static_cast<size_t>(n)] = rand_uniform(&rng, 0.001f, 0.004f);
            for (int64_t k = 0; k < K; ++k) {
                const int8_t q = static_cast<int8_t>((static_cast<int>(xorshift32(&rng) % 255u)) - 127);
                w_i8[static_cast<size_t>(n * K + k)]     = q;
                w_i8_deq[static_cast<size_t>(n * K + k)] = static_cast<float>(q) * s_i8[static_cast<size_t>(n)];
            }
        }
        std::vector<float> y_i8(static_cast<size_t>(M * N), 0.0f);
        std::vector<float> ref_i8(static_cast<size_t>(M * N), 0.0f);
        ref_gemm_f32(M, N, K, x_f32.data(), w_i8_deq.data(), bias.data(), ref_i8.data());

        bool used_hw_i8 = false;
        rc = ggml_backend_npu_kiln_gemm(
                be, M, N, K,
                x_f32.data(), GGML_NPU_KILN_ACT_FP32,
                w_i8.data(), GGML_NPU_KILN_W_INT8,
                s_i8.data(), bias.data(), y_i8.data(), &used_hw_i8);
        CHECK(rc == 0, "tiled (1, 512, 2048) INT8 GEMM succeeded");
        if (info.npu_online) {
            CHECK(used_hw_i8, "online NPU must execute tiled (1, 512, 2048) INT8 GEMM on HW");
            std::vector<float> ref_hw(static_cast<size_t>(M * N));
            ref_gemm_bf16(M, N, K, x_f32.data(), w_i8_deq.data(), bias.data(), ref_hw.data());
            CHECK(max_abs_diff(y_i8.data(), ref_hw.data(), ref_hw.size()) < 2e-2f &&
                  cosine_similarity(y_i8.data(), ref_hw.data(), ref_hw.size()) > 0.999f,
                  "tiled (1, 512, 2048) INT8 HW parity vs BF16 ref");
        } else {
            CHECK(rel_l2_err(y_i8.data(), ref_i8.data(), ref_i8.size()) < 1e-3f &&
                  max_abs_diff(y_i8.data(), ref_i8.data(), ref_i8.size()) < 1e-3f,
                  "tiled (1, 512, 2048) INT8 GEMM parity < 1e-3");
        }

        // 1c. INT4 packed weights (bits=4) with per-row scales
        const int64_t row_bytes_i4 = (K + 1) / 2;
        std::vector<uint8_t> w_i4(static_cast<size_t>(N * row_bytes_i4), 0u);
        std::vector<float>   s_i4(static_cast<size_t>(N));
        std::vector<float>   w_i4_deq(static_cast<size_t>(N * K));
        for (int64_t n = 0; n < N; ++n) {
            s_i4[static_cast<size_t>(n)] = rand_uniform(&rng, 0.01f, 0.03f);
            for (int64_t k = 0; k < K; ++k) {
                const int8_t q = static_cast<int8_t>((static_cast<int>(xorshift32(&rng) % 15u)) - 7);
                const uint8_t nib = static_cast<uint8_t>(q & 0x0f);
                uint8_t & byte = w_i4[static_cast<size_t>(n * row_bytes_i4 + (k >> 1))];
                if ((k & 1) == 0) byte = static_cast<uint8_t>((byte & 0xf0u) | nib);
                else              byte = static_cast<uint8_t>((byte & 0x0fu) | (nib << 4));
                w_i4_deq[static_cast<size_t>(n * K + k)] = static_cast<float>(q) * s_i4[static_cast<size_t>(n)];
            }
        }
        std::vector<float> y_i4(static_cast<size_t>(M * N), 0.0f);
        std::vector<float> ref_i4(static_cast<size_t>(M * N), 0.0f);
        ref_gemm_f32(M, N, K, x_f32.data(), w_i4_deq.data(), bias.data(), ref_i4.data());

        bool used_hw_i4 = false;
        rc = ggml_backend_npu_kiln_gemm(
                be, M, N, K,
                x_f32.data(), GGML_NPU_KILN_ACT_FP32,
                w_i4.data(), GGML_NPU_KILN_W_INT4,
                s_i4.data(), bias.data(), y_i4.data(), &used_hw_i4);
        CHECK(rc == 0, "tiled (1, 512, 2048) INT4 GEMM succeeded");
        if (info.npu_online) {
            CHECK(used_hw_i4, "online NPU must execute tiled (1, 512, 2048) INT4 GEMM on HW");
            std::vector<float> ref_hw(static_cast<size_t>(M * N));
            ref_gemm_bf16(M, N, K, x_f32.data(), w_i4_deq.data(), bias.data(), ref_hw.data());
            CHECK(max_abs_diff(y_i4.data(), ref_hw.data(), ref_hw.size()) < 2e-2f &&
                  cosine_similarity(y_i4.data(), ref_hw.data(), ref_hw.size()) > 0.999f,
                  "tiled (1, 512, 2048) INT4 HW parity vs BF16 ref");
        } else {
            CHECK(rel_l2_err(y_i4.data(), ref_i4.data(), ref_i4.size()) < 1e-3f &&
                  max_abs_diff(y_i4.data(), ref_i4.data(), ref_i4.size()) < 1e-3f,
                  "tiled (1, 512, 2048) INT4 GEMM parity < 1e-3");
        }
    }

    // 2. Tiled prefill projection: (M=64, N=512, K=512) BF16 (exact gemm_64x512x512_bf16 shape)
    //    Verify batched M=64 AIE2P Shim-DMA transaction dispatch drops ioctl submissions
    //    sharply (2 batched submits across 2 K-tiles vs 128 unbatched per-row submits!).
    {
        const int64_t M = 64, N = 512, K = 512;
        std::vector<uint16_t> x_bf16(static_cast<size_t>(M * K));
        std::vector<uint16_t> w_bf16(static_cast<size_t>(N * K));
        std::vector<float>    x_f32(static_cast<size_t>(M * K));
        std::vector<float>    w_f32(static_cast<size_t>(N * K));
        for (size_t i = 0u; i < x_bf16.size(); ++i) {
            x_bf16[i] = f32_to_bf16(rand_uniform(&rng, -0.5f, 0.5f));
            x_f32[i]  = bf16_to_f32(x_bf16[i]);
        }
        for (size_t i = 0u; i < w_bf16.size(); ++i) {
            w_bf16[i] = f32_to_bf16(rand_uniform(&rng, -0.25f, 0.25f));
            w_f32[i]  = bf16_to_f32(w_bf16[i]);
        }
        std::vector<float> y_out(static_cast<size_t>(M * N), 0.0f);
        std::vector<float> y_ref(static_cast<size_t>(M * N), 0.0f);
        ref_gemm_f32(M, N, K, x_f32.data(), w_f32.data(), nullptr, y_ref.data());

        struct ggml_npu_kiln_stats st_before = {};
        struct ggml_npu_kiln_stats st_after  = {};
        CHECK(ggml_backend_npu_kiln_get_stats(be, &st_before), "get_stats before 64x512x512");

        bool used_hw = false;
        int rc = ggml_backend_npu_kiln_gemm(
                be, M, N, K,
                x_bf16.data(), GGML_NPU_KILN_ACT_BF16,
                w_bf16.data(), GGML_NPU_KILN_W_BF16,
                nullptr, nullptr, y_out.data(), &used_hw);
        CHECK(rc == 0, "tiled (64, 512, 512) BF16 GEMM succeeded");

        CHECK(ggml_backend_npu_kiln_get_stats(be, &st_after), "get_stats after 64x512x512");
        const uint64_t delta_hw   = st_after.npu_hw_dispatches - st_before.npu_hw_dispatches;
        const uint64_t delta_gemm = st_after.hw_gemm_dispatches - st_before.hw_gemm_dispatches;

        if (info.npu_online) {
            CHECK(used_hw, "online NPU must execute tiled (64, 512, 512) BF16 GEMM on HW");
            CHECK(delta_hw > 0u && delta_hw <= 4u && delta_gemm <= 4u,
                  "batched M=64 GEMM must collapse 128 per-row ioctls into <= 4 batched submits (expected 2)");
            std::vector<float> ref_hw(static_cast<size_t>(M * N));
            ref_gemm_bf16(M, N, K, x_f32.data(), w_f32.data(), nullptr, ref_hw.data());
            const float hw_err = max_abs_diff(y_out.data(), ref_hw.data(), ref_hw.size());
            const float hw_cos = cosine_similarity(y_out.data(), ref_hw.data(), ref_hw.size());
            CHECK(hw_err < 2e-2f && hw_cos > 0.999f,
                  "tiled (64, 512, 512) BF16 HW parity vs BF16 ref");
            std::printf("  batched 64x512x512 BF16 HW: submits=%llu (down from 128, %.1fx fewer ioctls), max_err=%.4e, cos=%.6f\n",
                        static_cast<unsigned long long>(delta_hw),
                        128.0 / static_cast<double>(delta_hw),
                        hw_err, hw_cos);
        } else {
            CHECK(delta_hw == 0u && delta_gemm == 0u, "offline host reports 0 HW dispatches");
            CHECK(rel_l2_err(y_out.data(), y_ref.data(), y_ref.size()) < 1e-3f &&
                  max_abs_diff(y_out.data(), y_ref.data(), y_ref.size()) < 1e-3f,
                  "tiled (64, 512, 512) BF16 GEMM parity < 1e-3");
        }
    }

    // 2b. Multi-batch boundary shape: (M=70, N=256, K=256) BF16 (exercises 64 + 6 tail batch split)
    {
        const int64_t M = 70, N = 256, K = 256;
        std::vector<uint16_t> x_bf16(static_cast<size_t>(M * K));
        std::vector<uint16_t> w_bf16(static_cast<size_t>(N * K));
        std::vector<float>    x_f32(static_cast<size_t>(M * K));
        std::vector<float>    w_f32(static_cast<size_t>(N * K));
        for (size_t i = 0u; i < x_bf16.size(); ++i) {
            x_bf16[i] = f32_to_bf16(rand_uniform(&rng, -0.5f, 0.5f));
            x_f32[i]  = bf16_to_f32(x_bf16[i]);
        }
        for (size_t i = 0u; i < w_bf16.size(); ++i) {
            w_bf16[i] = f32_to_bf16(rand_uniform(&rng, -0.25f, 0.25f));
            w_f32[i]  = bf16_to_f32(w_bf16[i]);
        }
        std::vector<float> y_out(static_cast<size_t>(M * N), 0.0f);
        std::vector<float> y_ref(static_cast<size_t>(M * N), 0.0f);
        ref_gemm_f32(M, N, K, x_f32.data(), w_f32.data(), nullptr, y_ref.data());

        struct ggml_npu_kiln_stats st_before = {};
        struct ggml_npu_kiln_stats st_after  = {};
        CHECK(ggml_backend_npu_kiln_get_stats(be, &st_before), "get_stats before 70x256x256");

        bool used_hw = false;
        int rc = ggml_backend_npu_kiln_gemm(
                be, M, N, K,
                x_bf16.data(), GGML_NPU_KILN_ACT_BF16,
                w_bf16.data(), GGML_NPU_KILN_W_BF16,
                nullptr, nullptr, y_out.data(), &used_hw);
        CHECK(rc == 0, "multi-batch (70, 256, 256) BF16 GEMM succeeded");
        CHECK(ggml_backend_npu_kiln_get_stats(be, &st_after), "get_stats after 70x256x256");
        if (info.npu_online) {
            const uint64_t delta_hw = st_after.npu_hw_dispatches - st_before.npu_hw_dispatches;
            CHECK(used_hw && delta_hw == 2u, "M=70 with batch_limit=64 must execute in exactly 2 batched submits");
            std::vector<float> ref_hw(static_cast<size_t>(M * N));
            ref_gemm_bf16(M, N, K, x_f32.data(), w_f32.data(), nullptr, ref_hw.data());
            CHECK(max_abs_diff(y_out.data(), ref_hw.data(), ref_hw.size()) < 2e-2f &&
                  cosine_similarity(y_out.data(), ref_hw.data(), ref_hw.size()) > 0.999f,
                  "multi-batch (70, 256, 256) BF16 HW parity vs BF16 ref");
        } else {
            CHECK(rel_l2_err(y_out.data(), y_ref.data(), y_ref.size()) < 1e-3f &&
                  max_abs_diff(y_out.data(), y_ref.data(), y_ref.size()) < 1e-3f,
                  "multi-batch (70, 256, 256) BF16 GEMM parity < 1e-3");
        }
    }

    // 3. Non-multiple-of-tile remainder shape: (M=3, N=300, K=520) INT8 (K = 256 + 256 + 8)
    {
        const int64_t M = 3, N = 300, K = 520;
        std::vector<float>  x_f32(static_cast<size_t>(M * K));
        std::vector<int8_t> w_i8(static_cast<size_t>(N * K));
        std::vector<float>  s_i8(static_cast<size_t>(N));
        std::vector<float>  w_deq(static_cast<size_t>(N * K));
        for (float & v : x_f32) v = rand_uniform(&rng, -0.5f, 0.5f);
        for (int64_t n = 0; n < N; ++n) {
            s_i8[static_cast<size_t>(n)] = rand_uniform(&rng, 0.002f, 0.008f);
            for (int64_t k = 0; k < K; ++k) {
                const int8_t q = static_cast<int8_t>((static_cast<int>(xorshift32(&rng) % 255u)) - 127);
                w_i8[static_cast<size_t>(n * K + k)]  = q;
                w_deq[static_cast<size_t>(n * K + k)] = static_cast<float>(q) * s_i8[static_cast<size_t>(n)];
            }
        }
        std::vector<float> y_out(static_cast<size_t>(M * N), 0.0f);
        std::vector<float> y_ref(static_cast<size_t>(M * N), 0.0f);
        ref_gemm_f32(M, N, K, x_f32.data(), w_deq.data(), nullptr, y_ref.data());

        bool used_hw = false;
        int rc = ggml_backend_npu_kiln_gemm(
                be, M, N, K,
                x_f32.data(), GGML_NPU_KILN_ACT_FP32,
                w_i8.data(), GGML_NPU_KILN_W_INT8,
                s_i8.data(), nullptr, y_out.data(), &used_hw);
        CHECK(rc == 0, "tiled tail-remainder (3, 300, 520) INT8 GEMM succeeded");
        if (info.npu_online) {
            CHECK(used_hw, "online NPU must execute tail-remainder (3, 300, 520) INT8 GEMM on HW");
            std::vector<float> ref_hw(static_cast<size_t>(M * N));
            ref_gemm_bf16(M, N, K, x_f32.data(), w_deq.data(), nullptr, ref_hw.data());
            CHECK(max_abs_diff(y_out.data(), ref_hw.data(), ref_hw.size()) < 2e-2f &&
                  cosine_similarity(y_out.data(), ref_hw.data(), ref_hw.size()) > 0.999f,
                  "tail-remainder (3, 300, 520) INT8 HW parity vs BF16 ref");
        } else {
            CHECK(rel_l2_err(y_out.data(), y_ref.data(), y_ref.size()) < 1e-3f &&
                  max_abs_diff(y_out.data(), y_ref.data(), y_ref.size()) < 1e-3f,
                  "tail-remainder (3, 300, 520) INT8 GEMM parity < 1e-3");
        }
    }

    struct ggml_npu_kiln_stats stats = {};
    CHECK(ggml_backend_npu_kiln_get_stats(be, &stats), "get_stats succeeded");
    CHECK(stats.hw_errors == 0u, "zero hardware errors across all tiled GEMM shapes");

    ggml_backend_free(be);
    std::printf("[PASS] tiled LLM GEMM shapes & dtypes (1x512x2048 BF16/INT8/INT4, 64x512x512 BF16, 3x300x520 INT8; hw=%llu, fb=%llu, err=%llu)\n",
                static_cast<unsigned long long>(stats.npu_hw_dispatches),
                static_cast<unsigned long long>(stats.cpu_fallback_dispatches),
                static_cast<unsigned long long>(stats.hw_errors));
    return 0;
}

} // namespace

int main(void) {
    if (test_probe_and_aie2p_compiler() != 0)         return 1;
    if (test_ggml_backend_graph_compute() != 0)       return 1;
    if (test_tiled_gemm_llm_shapes_and_dtypes() != 0) return 1;
    if (test_dmabuf_bridge_and_arbiter() != 0)        return 1;
    if (test_cooperative_workloads_parity() != 0)     return 1;
    if (test_async_queue_and_clean_shutdown() != 0)   return 1;

    std::printf("ALL test-npu-kiln-coop TESTS PASSED\n");
    return 0;
}
