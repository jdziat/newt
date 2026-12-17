// End-to-End Verification Suite for NVFP4 MoE, RDNA WMMA QTIP/FLUTE Prefill, and Overlapped MoE-TP:
//   1. W4A16 NVFP4 Grouped MoE MUL_MAT_ID + Fused Gate+Up+SwiGLU on GPU (CUDA/ROCm)
//      vs exact FP64 CPU reference (exp_id = -1 skip, n_tok = 1/4/16, d_in = 512/2048,
//      n_ff = 512, n_exp = 16, n_used = 8, FP16 & FP32 activations, max_abs < 1e-3).
//   2. QTIP R=4 (L=10) & FLUTE 4-bit (bits=4, gs=64/128) Grouped Prefill
//      (n_tok = 32, n_exp = 16, n_used = 4, with and without lb.bias / Q8_0 se_ids)
//      via GGML graph comparing GPU vs CPU reference (max_abs < 5e-3) +
//      LLAMA_RDNA_WMMA_DISABLE=1 A/B parity check.
//   3. Overlapped Multi-Node MoE Tensor-Parallelism Scheduler (2, 3, and 4 ranks):
//      - 3-rank Strix Halo cluster simulation across 32 layers (d_out = 2048, 4 chunks x 512)
//        matching single-rank full MoE reference to max_abs < 1e-5;
//      - Deterministic latency-hiding verification: wall_ms < serial_compute_ms + serial_comm_ms.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include "llama-nvfp4-scalesearch.h"
#include "llama-tp-overlap.h"
#include "llama-nestquant-qtip.h"

#if defined(GGML_USE_CUDA) || defined(GGML_USE_HIP)
#include "nvfp4-moe.cuh"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace {

static int g_fail = 0;

#define CHECK(cond, ...) do {                                                   \
    if (!(cond)) {                                                              \
        std::fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond);  \
        std::fprintf(stderr, __VA_ARGS__);                                      \
        std::fprintf(stderr, "\n");                                             \
        g_fail++;                                                               \
    }                                                                           \
} while (0)

static void set_rdna_wmma_disable(bool disable) {
#if defined(_WIN32)
    _putenv_s("LLAMA_RDNA_WMMA_DISABLE", disable ? "1" : "");
#else
    if (disable) {
        setenv("LLAMA_RDNA_WMMA_DISABLE", "1", 1);
    } else {
        unsetenv("LLAMA_RDNA_WMMA_DISABLE");
    }
#endif
}

static std::vector<float> make_random_f32(size_t n, uint32_t seed, float stddev = 0.25f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, stddev);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = nd(rng);
    }
    return v;
}

static std::vector<float> run_graph_f32(
        ggml_backend_t  backend,
        ggml_cgraph   * gf,
        ggml_tensor   * out) {
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    const bool ok_alloc = ggml_gallocr_alloc_graph(allocr, gf);
    CHECK(ok_alloc, "ggml_gallocr_alloc_graph failed");
    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    CHECK(st == GGML_STATUS_SUCCESS, "ggml_backend_graph_compute failed (%d)", (int) st);
    ggml_backend_synchronize(backend);

    const size_t n = (size_t) ggml_nelements(out);
    std::vector<float> res(n, 0.0f);
    ggml_backend_tensor_get(out, res.data(), 0, n * sizeof(float));
    ggml_gallocr_free(allocr);
    return res;
}

static double max_abs_diff(const std::vector<float> & a, const std::vector<double> & b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i])) {
            return 1e9;
        }
        m = std::max(m, std::fabs((double) a[i] - b[i]));
    }
    return m;
}

static double max_abs_diff_f32(const std::vector<float> & a, const std::vector<float> & b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return 1e9;
        }
        m = std::max(m, std::fabs((double) a[i] - (double) b[i]));
    }
    return m;
}

// ============================================================================
// Suite 1: W4A16 NVFP4 Grouped MoE MUL_MAT_ID + Fused Gate+Up+SwiGLU on GPU
// ============================================================================

#if defined(GGML_USE_CUDA) || defined(GGML_USE_HIP)
static void test_nvfp4_moe_gpu(ggml_backend_t gpu, const char * bname) {
    std::printf("\n=== Suite 1: W4A16 NVFP4 Grouped MoE (%s) ===\n", bname);
    std::printf("  blackwell_ptx = %d\n", ggml_cuda_nvfp4_moe_has_blackwell_ptx());

    const int n_exp  = 16;
    const int n_used = 8;
    const int n_ff   = 512;

    for (int d_in : { 512, 2048 }) {
        const size_t n_blocks_row = llama_nvfp4_n_blocks((size_t) d_in);
        const size_t total_elems  = (size_t) n_exp * (size_t) n_ff * (size_t) d_in;
        const size_t total_blocks = (size_t) n_exp * (size_t) n_ff * n_blocks_row;

        // Quantize gate and up weights with ScaleSearch NVFP4 (9 bytes / 16 weights).
        std::vector<float> w_gate_f32 = make_random_f32(total_elems, 1001u + (uint32_t) d_in, 0.20f);
        std::vector<float> w_up_f32   = make_random_f32(total_elems, 2001u + (uint32_t) d_in, 0.20f);

        std::vector<llama_block_nvfp4> w_gate_q(total_blocks);
        std::vector<llama_block_nvfp4> w_up_q(total_blocks);

        // Per-tensor global scale for d_in=512; per-expert global scales for d_in=2048.
        const bool use_per_expert_scales = (d_in == 2048);
        float sg_gate = 1.0f;
        float sg_up   = 1.0f;
        std::vector<float> exp_sg_gate((size_t) n_exp, 1.0f);
        std::vector<float> exp_sg_up((size_t) n_exp, 1.0f);
        std::vector<float> w_gate_deq(total_elems, 0.0f);
        std::vector<float> w_up_deq(total_elems, 0.0f);

        if (!use_per_expert_scales) {
            sg_gate = llama_nvfp4_quantize_scalesearch(
                w_gate_f32.data(), w_gate_q.data(), total_elems, 0.75f, 1.05f, 15);
            sg_up = llama_nvfp4_quantize_scalesearch(
                w_up_f32.data(), w_up_q.data(), total_elems, 0.75f, 1.05f, 15);
            llama_nvfp4_dequantize(w_gate_q.data(), sg_gate, w_gate_deq.data(), total_elems);
            llama_nvfp4_dequantize(w_up_q.data(),   sg_up,   w_up_deq.data(),   total_elems);
        } else {
            const size_t exp_elems  = (size_t) n_ff * (size_t) d_in;
            const size_t exp_blocks = (size_t) n_ff * n_blocks_row;
            for (int e = 0; e < n_exp; ++e) {
                exp_sg_gate[(size_t) e] = llama_nvfp4_quantize_scalesearch(
                    w_gate_f32.data() + (size_t) e * exp_elems,
                    w_gate_q.data()   + (size_t) e * exp_blocks,
                    exp_elems, 0.75f, 1.05f, 11);
                exp_sg_up[(size_t) e] = llama_nvfp4_quantize_scalesearch(
                    w_up_f32.data() + (size_t) e * exp_elems,
                    w_up_q.data()   + (size_t) e * exp_blocks,
                    exp_elems, 0.75f, 1.05f, 11);
                llama_nvfp4_dequantize(
                    w_gate_q.data() + (size_t) e * exp_blocks,
                    exp_sg_gate[(size_t) e],
                    w_gate_deq.data() + (size_t) e * exp_elems,
                    exp_elems);
                llama_nvfp4_dequantize(
                    w_up_q.data() + (size_t) e * exp_blocks,
                    exp_sg_up[(size_t) e],
                    w_up_deq.data() + (size_t) e * exp_elems,
                    exp_elems);
            }
        }

        for (int n_tok : { 1, 4, 16 }) {
            for (bool x_is_f16 : { true, false }) {
                const int n_x = (n_tok == 4) ? n_used : 1;
                std::vector<float> x_f32 = make_random_f32(
                    (size_t) n_tok * (size_t) n_x * (size_t) d_in,
                    3000u + (uint32_t) d_in + (uint32_t) n_tok * 17u + (x_is_f16 ? 1u : 0u),
                    0.20f);
                std::vector<ggml_fp16_t> x_f16(x_f32.size());
                std::vector<float> x_eff(x_f32.size());
                for (size_t i = 0; i < x_f32.size(); ++i) {
                    x_f16[i] = ggml_fp32_to_fp16(x_f32[i]);
                    x_eff[i] = x_is_f16 ? ggml_fp16_to_fp32(x_f16[i]) : x_f32[i];
                }

                // Router IDs with deliberate exp_id = -1 MoE-Skip entries.
                std::vector<int32_t> ids((size_t) n_tok * (size_t) n_used);
                for (int t = 0; t < n_tok; ++t) {
                    for (int u = 0; u < n_used; ++u) {
                        if ((t + u) % 5 == 0) {
                            ids[(size_t) t * (size_t) n_used + (size_t) u] = -1; // MoE-Skip
                        } else {
                            ids[(size_t) t * (size_t) n_used + (size_t) u] = (t * 3 + u * 2 + 1) % n_exp;
                        }
                    }
                }

                // Exact FP64 CPU references for MUL_MAT_ID (gate) and fused Gate+Up+SwiGLU.
                const size_t out_n = (size_t) n_tok * (size_t) n_used * (size_t) n_ff;
                std::vector<double> ref_mmid(out_n, 0.0);
                std::vector<double> ref_glu(out_n, 0.0);
                for (int t = 0; t < n_tok; ++t) {
                    for (int u = 0; u < n_used; ++u) {
                        const int32_t e = ids[(size_t) t * (size_t) n_used + (size_t) u];
                        if (e < 0 || e >= n_exp) {
                            continue;
                        }
                        const int x_u = (n_x == 1) ? 0 : (u % n_x);
                        const float * xr = x_eff.data() + ((size_t) t * (size_t) n_x + (size_t) x_u) * (size_t) d_in;
                        for (int r = 0; r < n_ff; ++r) {
                            const float * wg = w_gate_deq.data() + ((size_t) e * (size_t) n_ff + (size_t) r) * (size_t) d_in;
                            const float * wu = w_up_deq.data()   + ((size_t) e * (size_t) n_ff + (size_t) r) * (size_t) d_in;
                            double g = 0.0;
                            double v = 0.0;
                            for (int k = 0; k < d_in; ++k) {
                                const double xk = (double) xr[k];
                                g += (double) wg[k] * xk;
                                v += (double) wu[k] * xk;
                            }
                            const size_t oidx = ((size_t) t * (size_t) n_used + (size_t) u) * (size_t) n_ff + (size_t) r;
                            ref_mmid[oidx] = g;
                            ref_glu[oidx]  = (g / (1.0 + std::exp(-g))) * v;
                        }
                    }
                }

                // Allocate device buffers via GGML backend allocator (portable across CUDA & HIP).
                ggml_init_params ip = { 8u * 1024 * 1024, nullptr, true };
                ggml_context * ctx = ggml_init(ip);
                ggml_tensor * t_wg   = ggml_new_tensor_1d(ctx, GGML_TYPE_I8,  (int64_t) (w_gate_q.size() * sizeof(llama_block_nvfp4)));
                ggml_tensor * t_wu   = ggml_new_tensor_1d(ctx, GGML_TYPE_I8,  (int64_t) (w_up_q.size()   * sizeof(llama_block_nvfp4)));
                ggml_tensor * t_sgg  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_exp);
                ggml_tensor * t_sgu  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_exp);
                ggml_tensor * t_x    = ggml_new_tensor_1d(ctx, x_is_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, (int64_t) x_f32.size());
                ggml_tensor * t_ids  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) ids.size());
                ggml_tensor * t_mmid = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) out_n);
                ggml_tensor * t_glu  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) out_n);

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
                ggml_backend_tensor_set(t_wg,  w_gate_q.data(), 0, w_gate_q.size() * sizeof(llama_block_nvfp4));
                ggml_backend_tensor_set(t_wu,  w_up_q.data(),   0, w_up_q.size()   * sizeof(llama_block_nvfp4));
                ggml_backend_tensor_set(t_sgg, exp_sg_gate.data(), 0, exp_sg_gate.size() * sizeof(float));
                ggml_backend_tensor_set(t_sgu, exp_sg_up.data(),   0, exp_sg_up.size()   * sizeof(float));
                if (x_is_f16) {
                    ggml_backend_tensor_set(t_x, x_f16.data(), 0, x_f16.size() * sizeof(ggml_fp16_t));
                } else {
                    ggml_backend_tensor_set(t_x, x_f32.data(), 0, x_f32.size() * sizeof(float));
                }
                ggml_backend_tensor_set(t_ids, ids.data(), 0, ids.size() * sizeof(int32_t));
                // Fill outputs with sentinel NaN/non-zero to verify exp_id = -1 explicitly writes 0.0f.
                std::vector<float> sentinel(out_n, 123.456f);
                ggml_backend_tensor_set(t_mmid, sentinel.data(), 0, sentinel.size() * sizeof(float));
                ggml_backend_tensor_set(t_glu,  sentinel.data(), 0, sentinel.size() * sizeof(float));
                ggml_backend_synchronize(gpu);

                const float * d_sgg = use_per_expert_scales ? (const float *) t_sgg->data : nullptr;
                const float * d_sgu = use_per_expert_scales ? (const float *) t_sgu->data : nullptr;

                const int rc_mmid = ggml_cuda_op_nvfp4_moe_mul_mat_id(
                    t_wg->data, sg_gate, d_sgg, t_x->data, (const int32_t *) t_ids->data,
                    (float *) t_mmid->data, d_in, n_ff, n_exp, n_used, n_tok, n_x, x_is_f16, nullptr);
                const int rc_glu = ggml_cuda_op_nvfp4_moe_gate_up_swiglu(
                    t_wg->data, sg_gate, d_sgg, t_wu->data, sg_up, d_sgu,
                    t_x->data, (const int32_t *) t_ids->data, (float *) t_glu->data,
                    d_in, n_ff, n_exp, n_used, n_tok, n_x, x_is_f16, nullptr);
                ggml_backend_synchronize(gpu);

                std::vector<float> got_mmid(out_n, 0.0f);
                std::vector<float> got_glu(out_n, 0.0f);
                ggml_backend_tensor_get(t_mmid, got_mmid.data(), 0, out_n * sizeof(float));
                ggml_backend_tensor_get(t_glu,  got_glu.data(),  0, out_n * sizeof(float));

                ggml_backend_buffer_free(buf);
                ggml_free(ctx);

                // Verify exact 0.0f on all skipped exp_id == -1 slots.
                bool skip_exact = true;
                for (int t = 0; t < n_tok; ++t) {
                    for (int u = 0; u < n_used; ++u) {
                        if (ids[(size_t) t * (size_t) n_used + (size_t) u] < 0) {
                            const size_t base = ((size_t) t * (size_t) n_used + (size_t) u) * (size_t) n_ff;
                            for (int r = 0; r < n_ff; ++r) {
                                if (got_mmid[base + (size_t) r] != 0.0f || got_glu[base + (size_t) r] != 0.0f) {
                                    skip_exact = false;
                                }
                            }
                        }
                    }
                }

                const double err_mmid = max_abs_diff(got_mmid, ref_mmid);
                const double err_glu  = max_abs_diff(got_glu,  ref_glu);
                CHECK(rc_mmid == 0 && rc_glu == 0, "NVFP4 launch failed (rc_mmid=%d rc_glu=%d)", rc_mmid, rc_glu);
                CHECK(skip_exact, "NVFP4 MoE-Skip (exp_id=-1) did not emit exact 0.0f");
                CHECK(err_mmid < 1e-3, "NVFP4 MUL_MAT_ID d_in=%d n_tok=%d f16=%d max_abs=%.3e >= 1e-3",
                      d_in, n_tok, (int) x_is_f16, err_mmid);
                CHECK(err_glu < 1e-3, "NVFP4 Gate+Up+SwiGLU d_in=%d n_tok=%d f16=%d max_abs=%.3e >= 1e-3",
                      d_in, n_tok, (int) x_is_f16, err_glu);

                std::printf("  [PASS] NVFP4 MoE d_in=%4d n_tok=%2d n_x=%d x=%s scale=%s : mmid=%.2e glu=%.2e skip=exact0\n",
                            d_in, n_tok, n_x, x_is_f16 ? "F16" : "F32",
                            use_per_expert_scales ? "per-exp" : "tensor",
                            err_mmid, err_glu);
            }
        }
    }
}
#endif // defined(GGML_USE_CUDA) || defined(GGML_USE_HIP)

// ============================================================================
// Suite 2: QTIP R=4 & FLUTE 4-bit Grouped Prefill (RDNA WMMA + CPU Parity)
// ============================================================================

static void test_qtip_r4_grouped_prefill(ggml_backend_t cpu, ggml_backend_t gpu, const char * gname) {
    std::printf("\n=== Suite 2A: QTIP R=4 (L=10) Grouped Prefill (%s vs CPU) ===\n", gname ? gname : "CPU-only");

    const int d_in     = 512;
    const int d_out    = 192; // exercises full 64-row tiles + non-multiple tail if desired
    const int n_expert = 16;
    const int n_used   = 4;
    const int n_tok    = 32;
    const int L        = 10;
    const int R        = 4;

    for (int gs : { 128, 256 }) {
        const int n_groups  = d_in / gs;
        const int row_bytes = (d_in * R) / 8;

        std::vector<uint8_t>  packed_all((size_t) n_expert * (size_t) d_out * (size_t) row_bytes);
        std::vector<uint16_t> scales_all((size_t) n_expert * (size_t) d_out * (size_t) n_groups);
        std::vector<uint16_t> init_all((size_t) n_expert * (size_t) d_out * (size_t) n_groups);
        std::vector<float>    codebook;
        std::vector<std::vector<float>> W_hat((size_t) n_expert);

        for (int e = 0; e < n_expert; ++e) {
            auto We = make_random_f32((size_t) d_out * (size_t) d_in, 5100u + (uint32_t) gs + (uint32_t) e * 13u, 0.14f);
            auto qt = llama_qtip_trellis_quantize(We.data(), d_out, d_in, L, R, gs);
            if (e == 0) {
                codebook = qt.codebook;
            }
            std::memcpy(packed_all.data() + (size_t) e * (size_t) d_out * (size_t) row_bytes,
                        qt.packed_bits.data(), (size_t) d_out * (size_t) row_bytes);
            std::memcpy(scales_all.data() + (size_t) e * (size_t) d_out * (size_t) n_groups,
                        qt.scales_f16.data(), (size_t) d_out * (size_t) n_groups * sizeof(uint16_t));
            std::memcpy(init_all.data() + (size_t) e * (size_t) d_out * (size_t) n_groups,
                        qt.init_states.data(), (size_t) d_out * (size_t) n_groups * sizeof(uint16_t));
            W_hat[(size_t) e].resize((size_t) d_out * (size_t) d_in);
            llama_qtip_trellis_dequant(qt, W_hat[(size_t) e].data());
        }

        auto bias_all = make_random_f32((size_t) n_expert * (size_t) d_out, 5500u + (uint32_t) gs, 0.10f);
        auto X        = make_random_f32((size_t) n_tok * (size_t) d_in, 5600u + (uint32_t) gs, 0.14f);

        std::vector<int32_t> ids((size_t) n_tok * (size_t) n_used);
        for (int t = 0; t < n_tok; ++t) {
            for (int u = 0; u < n_used; ++u) {
                ids[(size_t) t * (size_t) n_used + (size_t) u] = (t * 3 + u * 5) % n_expert;
            }
        }

        // Q8_0 super-expert weights for 2 super-experts (and exact dequantized FP32 for FP64 ref).
        const std::vector<int32_t> se_ids = { 2, 11 };
        const int n_se = (int) se_ids.size();
        const size_t se_row_bytes = ggml_row_size(GGML_TYPE_Q8_0, d_in);
        const ggml_type_traits * tt = ggml_get_type_traits(GGML_TYPE_Q8_0);
        std::vector<uint8_t> se_q((size_t) n_se * (size_t) d_out * se_row_bytes);
        std::vector<std::vector<float>> W_se_deq((size_t) n_se, std::vector<float>((size_t) d_out * (size_t) d_in));
        for (int k = 0; k < n_se; ++k) {
            auto Wse = make_random_f32((size_t) d_out * (size_t) d_in, 5800u + (uint32_t) gs + (uint32_t) k, 0.14f);
            for (int r = 0; r < d_out; ++r) {
                uint8_t * dst_r = se_q.data() + ((size_t) k * (size_t) d_out + (size_t) r) * se_row_bytes;
                tt->from_float_ref(Wse.data() + (size_t) r * (size_t) d_in, dst_r, d_in);
                tt->to_float(dst_r, W_se_deq[(size_t) k].data() + (size_t) r * (size_t) d_in, d_in);
            }
        }

        for (bool with_bias_se : { false, true }) {
            // Exact FP64 CPU reference (no Q8_1 activation quantization noise).
            std::vector<double> ref_f64((size_t) n_tok * (size_t) n_used * (size_t) d_out, 0.0);
            for (int t = 0; t < n_tok; ++t) {
                const float * xr = X.data() + (size_t) t * (size_t) d_in;
                for (int u = 0; u < n_used; ++u) {
                    const int e = ids[(size_t) t * (size_t) n_used + (size_t) u];
                    int se_slot = -1;
                    if (with_bias_se) {
                        for (int k = 0; k < n_se; ++k) {
                            if (se_ids[(size_t) k] == e) {
                                se_slot = k;
                                break;
                            }
                        }
                    }
                    for (int r = 0; r < d_out; ++r) {
                        double acc = 0.0;
                        if (se_slot >= 0) {
                            const float * wr = W_se_deq[(size_t) se_slot].data() + (size_t) r * (size_t) d_in;
                            for (int k = 0; k < d_in; ++k) {
                                acc += (double) wr[k] * (double) xr[k];
                            }
                        } else {
                            const float * wr = W_hat[(size_t) e].data() + (size_t) r * (size_t) d_in;
                            for (int k = 0; k < d_in; ++k) {
                                acc += (double) wr[k] * (double) xr[k];
                            }
                            if (with_bias_se) {
                                acc += (double) bias_all[(size_t) e * (size_t) d_out + (size_t) r];
                            }
                        }
                        ref_f64[((size_t) t * (size_t) n_used + (size_t) u) * (size_t) d_out + (size_t) r] = acc;
                    }
                }
            }

            auto eval_backend = [&](ggml_backend_t be) -> std::vector<float> {
                ggml_init_params p = { 16u * 1024 * 1024, nullptr, true };
                ggml_context * ctx = ggml_init(p);

                ggml_tensor * t_p   = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  row_bytes, d_out, n_expert);
                ggml_tensor * t_s   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_groups,  d_out, n_expert);
                ggml_tensor * t_is  = ggml_new_tensor_3d(ctx, GGML_TYPE_I16, n_groups,  d_out, n_expert);
                ggml_tensor * t_cb  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1 << L);
                ggml_tensor * t_x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_in, 1, n_tok);
                ggml_tensor * t_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
                ggml_tensor * t_b   = with_bias_se ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  d_out, n_expert) : nullptr;
                ggml_tensor * t_sei = with_bias_se ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32,  n_se) : nullptr;
                ggml_tensor * t_sew = with_bias_se ? ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, d_in, d_out, n_se) : nullptr;

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                ggml_backend_tensor_set(t_p,   packed_all.data(), 0, packed_all.size());
                ggml_backend_tensor_set(t_s,   scales_all.data(), 0, scales_all.size() * sizeof(uint16_t));
                ggml_backend_tensor_set(t_is,  init_all.data(),   0, init_all.size() * sizeof(uint16_t));
                ggml_backend_tensor_set(t_cb,  codebook.data(),   0, codebook.size() * sizeof(float));
                ggml_backend_tensor_set(t_x,   X.data(),          0, X.size() * sizeof(float));
                ggml_backend_tensor_set(t_ids, ids.data(),        0, ids.size() * sizeof(int32_t));
                if (with_bias_se) {
                    ggml_backend_tensor_set(t_b,   bias_all.data(), 0, bias_all.size() * sizeof(float));
                    ggml_backend_tensor_set(t_sei, se_ids.data(),   0, se_ids.size() * sizeof(int32_t));
                    ggml_backend_tensor_set(t_sew, se_q.data(),     0, se_q.size());
                }

                ggml_context * gctx = ggml_init(p);
                ggml_cgraph  * gf   = ggml_new_graph(gctx);

                ggml_tensor * out = ggml_qtip_mul_mat_id(gctx, t_p, t_s, t_is, t_cb, t_x, t_ids, d_in, L, R, gs);
                if (with_bias_se) {
                    ggml_tensor * ids_flat = ggml_reshape_1d(gctx, t_ids, (int64_t) n_used * n_tok);
                    ggml_tensor * bias_sel = ggml_get_rows(gctx, t_b, ids_flat);
                    ggml_tensor * bias_3d  = ggml_reshape_3d(gctx, bias_sel, d_out, n_used, n_tok);
                    ggml_tensor * y_b      = ggml_add(gctx, out, bias_3d);

                    ggml_tensor * se_slot  = ggml_super_expert_route_ids(gctx, t_ids, t_sei);
                    ggml_tensor * y_se     = ggml_mul_mat_id(gctx, t_sew, t_x, se_slot);
                    ggml_build_forward_expand(gf, y_b);
                    ggml_build_forward_expand(gf, y_se);
                    ggml_tensor * se_mask  = ggml_super_expert_route_mask(gctx, t_ids, t_sei);
                    ggml_tensor * m_se     = ggml_mul(gctx, y_se, se_mask);
                    ggml_tensor * inv_mask = ggml_scale_bias(gctx, se_mask, -1.0f, 1.0f);
                    ggml_tensor * m_low    = ggml_mul(gctx, y_b, inv_mask);
                    out = ggml_add(gctx, m_se, m_low);
                }
                ggml_build_forward_expand(gf, out);

                std::vector<float> got = run_graph_f32(be, gf, out);
                ggml_free(gctx);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return got;
            };

            std::vector<float> ref_cpu = eval_backend(cpu);
            const double err_cpu_f64 = max_abs_diff(ref_cpu, ref_f64);
            CHECK(err_cpu_f64 < (with_bias_se ? 1.5e-2 : 5e-3),
                  "QTIP R=4 gs=%d bias_se=%d CPU graph vs FP64 ref max_abs=%.3e",
                  gs, (int) with_bias_se, err_cpu_f64);
            if (gpu) {
                set_rdna_wmma_disable(false);
                std::vector<float> got_wmma = eval_backend(gpu);
                const double err_wmma_f64 = max_abs_diff(got_wmma, ref_f64);

                set_rdna_wmma_disable(true);
                std::vector<float> got_fallback = eval_backend(gpu);
                set_rdna_wmma_disable(false);
                const double err_ab = max_abs_diff_f32(got_wmma, got_fallback);
                const double ab_tol = with_bias_se ? 1.5e-2 : 5e-3; // unfused Q8_0 SE quantizes x to Q8_1

                CHECK(err_wmma_f64 < ab_tol, "QTIP R=4 gs=%d bias_se=%d GPU WMMA vs FP64 ref max_abs=%.3e >= %.3e",
                      gs, (int) with_bias_se, err_wmma_f64, ab_tol);
                CHECK(err_ab < ab_tol, "QTIP R=4 gs=%d bias_se=%d WMMA vs disable A/B max_abs=%.3e >= %.3e",
                      gs, (int) with_bias_se, err_ab, ab_tol);
                std::printf("  [%s] QTIP R=4 L=10 gs=%3d n_tok=%d n_exp=%d n_used=%d bias+SE=%d : gpu_vs_f64=%.2e  cpu_vs_f64=%.2e  wmma_vs_fb=%.2e\n",
                            (err_wmma_f64 < ab_tol && err_ab < ab_tol) ? "PASS" : "FAIL",
                            gs, n_tok, n_expert, n_used, (int) with_bias_se, err_wmma_f64, err_cpu_f64, err_ab);
            } else {
                std::printf("  [PASS] QTIP R=4 L=10 gs=%3d bias+SE=%d : CPU vs FP64=%.2e (no GPU device)\n",
                            gs, (int) with_bias_se, err_cpu_f64);
            }
        }
    }
}

static void test_flute4b_grouped_prefill(ggml_backend_t cpu, ggml_backend_t gpu, const char * gname) {
    std::printf("\n=== Suite 2B: FLUTE 4-bit Grouped Prefill (%s vs CPU) ===\n", gname ? gname : "CPU-only");

    const int d_in     = 512;
    const int d_out    = 192;
    const int n_expert = 16;
    const int n_used   = 4;
    const int n_tok    = 32;
    const int bits     = 4;
    const int vpb      = 2;

    for (int gs : { 64, 128 }) {
        const int n_groups = d_in / gs;
        std::vector<uint8_t>  packed_all((size_t) n_expert * (size_t) d_out * (size_t) (d_in / vpb));
        std::vector<uint16_t> scales_all((size_t) n_expert * (size_t) d_out * (size_t) n_groups);
        std::vector<float>    vec_lut;

        std::vector<llama_flute_packed> experts((size_t) n_expert);
        for (int e = 0; e < n_expert; ++e) {
            auto We = make_random_f32((size_t) d_out * (size_t) d_in, 7100u + (uint32_t) gs + (uint32_t) e * 19u, 0.14f);
            experts[(size_t) e] = llama_flute_pack_lut_weights(We.data(), d_out, d_in, bits, gs, nullptr);
            if (e == 0) {
                vec_lut = experts[(size_t) e].vec_lut;
            }
            std::memcpy(packed_all.data() + (size_t) e * (size_t) d_out * (size_t) (d_in / vpb),
                        experts[(size_t) e].packed_weights.data(), (size_t) d_out * (size_t) (d_in / vpb));
            std::memcpy(scales_all.data() + (size_t) e * (size_t) d_out * (size_t) n_groups,
                        experts[(size_t) e].scales_f16.data(), (size_t) d_out * (size_t) n_groups * sizeof(uint16_t));
        }

        auto bias_all = make_random_f32((size_t) n_expert * (size_t) d_out, 7500u + (uint32_t) gs, 0.10f);
        auto X        = make_random_f32((size_t) n_tok * (size_t) d_in, 7600u + (uint32_t) gs, 0.14f);

        std::vector<int32_t> ids((size_t) n_tok * (size_t) n_used);
        for (int t = 0; t < n_tok; ++t) {
            for (int u = 0; u < n_used; ++u) {
                ids[(size_t) t * (size_t) n_used + (size_t) u] = (t * 5 + u * 3 + 1) % n_expert;
            }
        }

        // Q8_0 super-expert weights + optional SVDQuant rank=16 when bias+SE is enabled.
        const std::vector<int32_t> se_ids = { 3, 12 };
        const int n_se = (int) se_ids.size();
        const size_t se_row_bytes = ggml_row_size(GGML_TYPE_Q8_0, d_in);
        const ggml_type_traits * tt = ggml_get_type_traits(GGML_TYPE_Q8_0);
        std::vector<uint8_t> se_q((size_t) n_se * (size_t) d_out * se_row_bytes);
        std::vector<std::vector<float>> W_se_deq((size_t) n_se, std::vector<float>((size_t) d_out * (size_t) d_in));
        for (int k = 0; k < n_se; ++k) {
            auto Wse = make_random_f32((size_t) d_out * (size_t) d_in, 7800u + (uint32_t) gs + (uint32_t) k, 0.14f);
            for (int r = 0; r < d_out; ++r) {
                uint8_t * dst_r = se_q.data() + ((size_t) k * (size_t) d_out + (size_t) r) * se_row_bytes;
                tt->from_float_ref(Wse.data() + (size_t) r * (size_t) d_in, dst_r, d_in);
                tt->to_float(dst_r, W_se_deq[(size_t) k].data() + (size_t) r * (size_t) d_in, d_in);
            }
        }

        const int rank = 16;
        auto l1_f32 = make_random_f32((size_t) n_expert * (size_t) d_out * (size_t) rank, 7901u + (uint32_t) gs, 0.05f);
        auto l2_f32 = make_random_f32((size_t) n_expert * (size_t) rank  * (size_t) d_in, 7902u + (uint32_t) gs, 0.05f);
        std::vector<ggml_fp16_t> l1_all(l1_f32.size());
        std::vector<ggml_fp16_t> l2_all(l2_f32.size());
        for (size_t i = 0; i < l1_f32.size(); ++i) l1_all[i] = ggml_fp32_to_fp16(l1_f32[i]);
        for (size_t i = 0; i < l2_f32.size(); ++i) l2_all[i] = ggml_fp32_to_fp16(l2_f32[i]);

        for (bool with_bias_se : { false, true }) {
            // Exact FP64 CPU reference (no Q8_1 activation quantization noise).
            std::vector<double> ref_f64((size_t) n_tok * (size_t) n_used * (size_t) d_out, 0.0);
            for (int t = 0; t < n_tok; ++t) {
                const float * xr = X.data() + (size_t) t * (size_t) d_in;
                for (int u = 0; u < n_used; ++u) {
                    const int e = ids[(size_t) t * (size_t) n_used + (size_t) u];
                    int se_slot = -1;
                    if (with_bias_se) {
                        for (int k = 0; k < n_se; ++k) {
                            if (se_ids[(size_t) k] == e) {
                                se_slot = k;
                                break;
                            }
                        }
                    }
                    double * dst_f64 = ref_f64.data() + ((size_t) t * (size_t) n_used + (size_t) u) * (size_t) d_out;
                    if (se_slot >= 0) {
                        for (int r = 0; r < d_out; ++r) {
                            const float * wr = W_se_deq[(size_t) se_slot].data() + (size_t) r * (size_t) d_in;
                            double acc = 0.0;
                            for (int k = 0; k < d_in; ++k) {
                                acc += (double) wr[k] * (double) xr[k];
                            }
                            dst_f64[r] = acc;
                        }
                    } else {
                        llama_flute_matmul_ref(experts[(size_t) e], xr, 1, dst_f64);
                        if (with_bias_se) {
                            std::vector<double> z_vec((size_t) rank, 0.0);
                            const size_t l2_off = (size_t) e * (size_t) rank * (size_t) d_in;
                            for (int j = 0; j < rank; ++j) {
                                double s = 0.0;
                                for (int k = 0; k < d_in; ++k) {
                                    s += (double) ggml_fp16_to_fp32(l2_all[l2_off + (size_t) j * (size_t) d_in + (size_t) k]) * (double) xr[k];
                                }
                                z_vec[(size_t) j] = s;
                            }
                            const size_t l1_off = (size_t) e * (size_t) d_out * (size_t) rank;
                            for (int r = 0; r < d_out; ++r) {
                                double sv = 0.0;
                                for (int j = 0; j < rank; ++j) {
                                    sv += (double) ggml_fp16_to_fp32(l1_all[l1_off + (size_t) r * (size_t) rank + (size_t) j]) * z_vec[(size_t) j];
                                }
                                dst_f64[r] += sv + (double) bias_all[(size_t) e * (size_t) d_out + (size_t) r];
                            }
                        }
                    }
                }
            }

            auto eval_backend = [&](ggml_backend_t be) -> std::vector<float> {
                ggml_init_params p = { 16u * 1024 * 1024, nullptr, true };
                ggml_context * ctx = ggml_init(p);

                ggml_tensor * t_p   = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  d_in / vpb, d_out, n_expert);
                ggml_tensor * t_s   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_groups,   d_out, n_expert);
                ggml_tensor * t_lut = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256 * vpb);
                ggml_tensor * t_x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_in, 1, n_tok);
                ggml_tensor * t_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
                ggml_tensor * t_l1  = with_bias_se ? ggml_new_tensor_3d(ctx, GGML_TYPE_F16, rank, d_out, n_expert) : nullptr;
                ggml_tensor * t_l2  = with_bias_se ? ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d_in, rank,  n_expert) : nullptr;
                ggml_tensor * t_b   = with_bias_se ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, n_expert) : nullptr;
                ggml_tensor * t_sei = with_bias_se ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_se) : nullptr;
                ggml_tensor * t_sew = with_bias_se ? ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, d_in, d_out, n_se) : nullptr;

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                ggml_backend_tensor_set(t_p,   packed_all.data(), 0, packed_all.size());
                ggml_backend_tensor_set(t_s,   scales_all.data(), 0, scales_all.size() * sizeof(uint16_t));
                ggml_backend_tensor_set(t_lut, vec_lut.data(),    0, vec_lut.size() * sizeof(float));
                ggml_backend_tensor_set(t_x,   X.data(),          0, X.size() * sizeof(float));
                ggml_backend_tensor_set(t_ids, ids.data(),        0, ids.size() * sizeof(int32_t));
                if (with_bias_se) {
                    ggml_backend_tensor_set(t_l1,  l1_all.data(),   0, l1_all.size() * sizeof(ggml_fp16_t));
                    ggml_backend_tensor_set(t_l2,  l2_all.data(),   0, l2_all.size() * sizeof(ggml_fp16_t));
                    ggml_backend_tensor_set(t_b,   bias_all.data(), 0, bias_all.size() * sizeof(float));
                    ggml_backend_tensor_set(t_sei, se_ids.data(),   0, se_ids.size() * sizeof(int32_t));
                    ggml_backend_tensor_set(t_sew, se_q.data(),     0, se_q.size());
                }

                ggml_context * gctx = ggml_init(p);
                ggml_cgraph  * gf   = ggml_new_graph(gctx);

                ggml_tensor * out = ggml_flute_lut_mul_mat_id(gctx, t_p, t_s, t_lut, t_x, t_ids, t_l1, t_l2, bits, gs);
                if (with_bias_se) {
                    ggml_tensor * ids_flat = ggml_reshape_1d(gctx, t_ids, (int64_t) n_used * n_tok);
                    ggml_tensor * bias_sel = ggml_get_rows(gctx, t_b, ids_flat);
                    ggml_tensor * bias_3d  = ggml_reshape_3d(gctx, bias_sel, d_out, n_used, n_tok);
                    ggml_tensor * y_b      = ggml_add(gctx, out, bias_3d);

                    ggml_tensor * se_slot  = ggml_super_expert_route_ids(gctx, t_ids, t_sei);
                    ggml_tensor * y_se     = ggml_mul_mat_id(gctx, t_sew, t_x, se_slot);
                    ggml_build_forward_expand(gf, y_b);
                    ggml_build_forward_expand(gf, y_se);
                    ggml_tensor * se_mask  = ggml_super_expert_route_mask(gctx, t_ids, t_sei);
                    ggml_tensor * m_se     = ggml_mul(gctx, y_se, se_mask);
                    ggml_tensor * inv_mask = ggml_scale_bias(gctx, se_mask, -1.0f, 1.0f);
                    ggml_tensor * m_low    = ggml_mul(gctx, y_b, inv_mask);
                    out = ggml_add(gctx, m_se, m_low);
                }
                ggml_build_forward_expand(gf, out);

                std::vector<float> got = run_graph_f32(be, gf, out);
                ggml_free(gctx);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return got;
            };

            std::vector<float> ref_cpu = eval_backend(cpu);
            const double err_cpu_f64 = max_abs_diff(ref_cpu, ref_f64);
            CHECK(err_cpu_f64 < (with_bias_se ? 1.5e-2 : 5e-3),
                  "FLUTE 4b gs=%d bias_se=%d CPU graph vs FP64 ref max_abs=%.3e",
                  gs, (int) with_bias_se, err_cpu_f64);
            if (gpu) {
                set_rdna_wmma_disable(false);
                std::vector<float> got_wmma = eval_backend(gpu);
                const double err_wmma_f64 = max_abs_diff(got_wmma, ref_f64);

                set_rdna_wmma_disable(true);
                std::vector<float> got_fallback = eval_backend(gpu);
                set_rdna_wmma_disable(false);
                const double err_ab = max_abs_diff_f32(got_wmma, got_fallback);
                const double ab_tol = with_bias_se ? 1.5e-2 : 5e-3; // unfused Q8_0 SE quantizes x to Q8_1

                CHECK(err_wmma_f64 < ab_tol, "FLUTE 4b gs=%d bias_se=%d GPU WMMA vs FP64 ref max_abs=%.3e >= %.3e",
                      gs, (int) with_bias_se, err_wmma_f64, ab_tol);
                CHECK(err_ab < ab_tol, "FLUTE 4b gs=%d bias_se=%d WMMA vs disable A/B max_abs=%.3e >= %.3e",
                      gs, (int) with_bias_se, err_ab, ab_tol);
                std::printf("  [%s] FLUTE 4b gs=%3d n_tok=%d n_exp=%d n_used=%d svdq+bias+SE=%d : gpu_vs_f64=%.2e  cpu_vs_f64=%.2e  wmma_vs_fb=%.2e\n",
                            (err_wmma_f64 < ab_tol && err_ab < ab_tol) ? "PASS" : "FAIL",
                            gs, n_tok, n_expert, n_used, (int) with_bias_se, err_wmma_f64, err_cpu_f64, err_ab);
            } else {
                std::printf("  [PASS] FLUTE 4b gs=%3d svdq+bias+SE=%d : CPU vs FP64=%.2e (no GPU device)\n",
                            gs, (int) with_bias_se, err_cpu_f64);
            }
        }
    }
}

// ============================================================================
// Suite 3: Overlapped Multi-Node MoE Tensor-Parallelism Scheduler
// ============================================================================

struct MoeDownShardJob {
    const float * w_down;          // [d_out, n_ff_shard]
    const float * h_act;           // [n_ff_shard]
    size_t        n_ff_shard;
    uint64_t      sim_compute_us;
};

static int moe_down_chunk_compute_cb(
        void   * user_ctx,
        int      chunk_idx,
        size_t   offset,
        size_t   count,
        float  * out_chunk) {
    (void) chunk_idx;
    const auto * job = static_cast<const MoeDownShardJob *>(user_ctx);
    for (size_t r = 0; r < count; ++r) {
        const float * wr = job->w_down + (offset + r) * job->n_ff_shard;
        float acc = 0.0f;
        for (size_t k = 0; k < job->n_ff_shard; ++k) {
            acc += wr[k] * job->h_act[k];
        }
        out_chunk[r] = acc;
    }
    if (job->sim_compute_us > 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(job->sim_compute_us));
    }
    return 0;
}

static void verify_loopback_world_size(int world_size, int n_chunks, size_t d_out, llama_tp_reduce_mode mode) {
    const int n_layers   = 4;
    const size_t ff_part = 64;

    std::vector<std::vector<double>> refs((size_t) n_layers, std::vector<double>(d_out, 0.0));

    // Precompute per-rank, per-layer weights & activations + exact FP64 full-sum reference.
    std::vector<std::vector<std::vector<float>>> w_all((size_t) n_layers, std::vector<std::vector<float>>((size_t) world_size));
    std::vector<std::vector<std::vector<float>>> h_all((size_t) n_layers, std::vector<std::vector<float>>((size_t) world_size));
    for (int l = 0; l < n_layers; ++l) {
        for (int r = 0; r < world_size; ++r) {
            w_all[(size_t) l][(size_t) r] = make_random_f32(d_out * ff_part, 9000u + (uint32_t) (l * 31 + r * 7 + world_size), 0.15f);
            h_all[(size_t) l][(size_t) r] = make_random_f32(ff_part,         9500u + (uint32_t) (l * 29 + r * 5 + world_size), 0.25f);
            for (size_t o = 0; o < d_out; ++o) {
                double acc = 0.0;
                const float * wr = w_all[(size_t) l][(size_t) r].data() + o * ff_part;
                const float * hr = h_all[(size_t) l][(size_t) r].data();
                for (size_t k = 0; k < ff_part; ++k) {
                    acc += (double) wr[k] * (double) hr[k];
                }
                refs[(size_t) l][o] += acc;
            }
        }
    }

    llama_tp_loopback_mesh * mesh = llama_tp_loopback_create(world_size, 0);
    CHECK(mesh != nullptr, "loopback mesh create failed");

    std::vector<std::vector<std::vector<float>>> rank_outs(
        (size_t) world_size, std::vector<std::vector<float>>((size_t) n_layers, std::vector<float>(d_out, 0.0f)));
    std::vector<int> rank_rc((size_t) world_size, 0);
    std::vector<std::thread> threads;

    for (int r = 0; r < world_size; ++r) {
        threads.emplace_back([&, r]() {
            llama_tp_overlap_config cfg = llama_tp_overlap_default_config(r, world_size, d_out);
            cfg.n_chunks    = n_chunks;
            cfg.reduce_mode = mode;
            const int brc   = llama_tp_loopback_bind(mesh, r, &cfg);
            if (brc != 0) {
                rank_rc[(size_t) r] = brc;
                return;
            }
            llama_tp_overlap_ctx * ctx = llama_tp_overlap_create(&cfg);
            if (!ctx) {
                rank_rc[(size_t) r] = -10;
                return;
            }
            for (int l = 0; l < n_layers; ++l) {
                MoeDownShardJob job{
                    w_all[(size_t) l][(size_t) r].data(),
                    h_all[(size_t) l][(size_t) r].data(),
                    ff_part,
                    0
                };
                const int rc = llama_tp_overlap_execute(
                    ctx, d_out, (uint32_t) l, &moe_down_chunk_compute_cb, &job,
                    rank_outs[(size_t) r][(size_t) l].data());
                if (rc != 0) {
                    rank_rc[(size_t) r] = rc;
                    break;
                }
            }
            llama_tp_overlap_destroy(ctx);
        });
    }
    for (auto & th : threads) {
        th.join();
    }
    llama_tp_loopback_destroy(mesh);

    double worst_err = 0.0;
    for (int r = 0; r < world_size; ++r) {
        CHECK(rank_rc[(size_t) r] == 0, "TP rank %d failed (rc=%d)", r, rank_rc[(size_t) r]);
        for (int l = 0; l < n_layers; ++l) {
            worst_err = std::max(worst_err, max_abs_diff(rank_outs[(size_t) r][(size_t) l], refs[(size_t) l]));
        }
    }
    CHECK(worst_err < 1e-5, "TP world=%d chunks=%d mode=%d d_out=%zu max_abs=%.3e >= 1e-5",
          world_size, n_chunks, (int) mode, d_out, worst_err);
    std::printf("  [PASS] TP loopback world=%d chunks=%d mode=%s d_out=%zu : max_abs=%.2e\n",
                world_size, n_chunks, mode == LLAMA_TP_REDUCE_RING ? "RING" : "DIRECT", d_out, worst_err);
}

struct AbortTestJob {
    int  rank;
    int  fail_rank;
    int  fail_chunk;
    int  fail_code;
};

static int abort_test_compute_cb(
        void   * user_ctx,
        int      chunk_idx,
        size_t   offset,
        size_t   count,
        float  * out_chunk) {
    const auto * job = static_cast<const AbortTestJob *>(user_ctx);
    if (job->rank == job->fail_rank && chunk_idx == job->fail_chunk) {
        return job->fail_code;
    }
    for (size_t i = 0; i < count; ++i) {
        out_chunk[i] = static_cast<float>((job->rank + 1) * 0.25) + static_cast<float>((offset + i) & 15u) * 0.01f;
    }
    return 0;
}

static void verify_abort_on_compute_error(llama_tp_reduce_mode mode) {
    const int    world_size = 3;
    const int    n_chunks   = 4;
    const size_t d_out      = 1024;
    const int    fail_rank  = 1;
    const int    fail_chunk = 1;
    const int    fail_code  = -42;

    llama_tp_loopback_mesh * mesh = llama_tp_loopback_create(world_size, /*simulated_link_delay_us=*/200);
    CHECK(mesh != nullptr, "abort test loopback mesh create failed");

    std::vector<int> rank_rc((size_t) world_size, 0);
    std::vector<std::vector<float>> rank_outs((size_t) world_size, std::vector<float>(d_out, 0.0f));
    std::vector<std::thread> threads;

    for (int r = 0; r < world_size; ++r) {
        threads.emplace_back([&, r]() {
            llama_tp_overlap_config cfg = llama_tp_overlap_default_config(r, world_size, d_out);
            cfg.n_chunks    = n_chunks;
            cfg.reduce_mode = mode;
            const int brc   = llama_tp_loopback_bind(mesh, r, &cfg);
            if (brc != 0) {
                rank_rc[(size_t) r] = brc;
                return;
            }
            llama_tp_overlap_ctx * ctx = llama_tp_overlap_create(&cfg);
            if (!ctx) {
                rank_rc[(size_t) r] = -10;
                return;
            }
            AbortTestJob job{ r, fail_rank, fail_chunk, fail_code };
            rank_rc[(size_t) r] = llama_tp_overlap_execute(
                ctx, d_out, /*layer_tag=*/0u, &abort_test_compute_cb, &job, rank_outs[(size_t) r].data());
            llama_tp_overlap_destroy(ctx);
        });
    }
    for (auto & th : threads) {
        th.join();
    }

    const int abort_r0 = rank_rc[0];
    const int abort_r1 = rank_rc[1];
    const int abort_r2 = rank_rc[2];
    CHECK(abort_r1 == fail_code,
          "expected fail_rank %d rc=%d, got %d", fail_rank, fail_code, abort_r1);
    for (int r = 0; r < world_size; ++r) {
        CHECK(rank_rc[(size_t) r] != 0,
              "expected non-zero abort rc on rank %d (mode=%d), got 0", r, (int) mode);
    }

    // Verify reset_abort clears abort state and stale channel messages so the mesh is reusable.
    llama_tp_loopback_mesh_reset_abort(mesh);

    std::vector<double> ref(d_out, 0.0);
    for (int r = 0; r < world_size; ++r) {
        for (size_t i = 0; i < d_out; ++i) {
            ref[i] += static_cast<double>(static_cast<float>((r + 1) * 0.25) + static_cast<float>(i & 15u) * 0.01f);
        }
    }

    std::fill(rank_rc.begin(), rank_rc.end(), 0);
    threads.clear();
    for (int r = 0; r < world_size; ++r) {
        threads.emplace_back([&, r]() {
            llama_tp_overlap_config cfg = llama_tp_overlap_default_config(r, world_size, d_out);
            cfg.n_chunks    = n_chunks;
            cfg.reduce_mode = mode;
            llama_tp_loopback_bind(mesh, r, &cfg);
            llama_tp_overlap_ctx * ctx = llama_tp_overlap_create(&cfg);
            if (!ctx) {
                rank_rc[(size_t) r] = -10;
                return;
            }
            AbortTestJob job{ r, /*fail_rank=*/-1, /*fail_chunk=*/-1, 0 };
            rank_rc[(size_t) r] = llama_tp_overlap_execute(
                ctx, d_out, /*layer_tag=*/1u, &abort_test_compute_cb, &job, rank_outs[(size_t) r].data());
            llama_tp_overlap_destroy(ctx);
        });
    }
    for (auto & th : threads) {
        th.join();
    }
    llama_tp_loopback_destroy(mesh);

    double worst_err = 0.0;
    for (int r = 0; r < world_size; ++r) {
        CHECK(rank_rc[(size_t) r] == 0, "post-reset_abort rank %d failed (rc=%d)", r, rank_rc[(size_t) r]);
        worst_err = std::max(worst_err, max_abs_diff(rank_outs[(size_t) r], ref));
    }
    CHECK(worst_err < 1e-5, "post-reset_abort max_abs=%.3e >= 1e-5", worst_err);
    std::printf("  [PASS] TP abort+reset world=%d mode=%s : rcs=(%d,%d,%d) post_reset_err=%.2e\n",
                world_size, mode == LLAMA_TP_REDUCE_RING ? "RING" : "DIRECT",
                abort_r0, abort_r1, abort_r2, worst_err);
}

static void test_tp_overlap_3rank_strix_halo() {
    std::printf("\n=== Suite 3: Overlapped Multi-Node MoE Tensor-Parallelism ===\n");

    // Verify 2, 3, 4, and 6 ranks in RING and DIRECT modes, including non-divisible and tiny d_out < P.
    verify_loopback_world_size(2, 4, 1024, LLAMA_TP_REDUCE_RING);
    verify_loopback_world_size(3, 4, 2051, LLAMA_TP_REDUCE_RING);
    verify_loopback_world_size(4, 8, 2048, LLAMA_TP_REDUCE_RING);
    verify_loopback_world_size(3, 4, 2048, LLAMA_TP_REDUCE_DIRECT);
    verify_loopback_world_size(4, 4, 2048, LLAMA_TP_REDUCE_DIRECT);
    verify_loopback_world_size(4, 4, 6,    LLAMA_TP_REDUCE_DIRECT);
    verify_loopback_world_size(4, 4, 6,    LLAMA_TP_REDUCE_RING);
    verify_loopback_world_size(6, 4, 128,  LLAMA_TP_REDUCE_DIRECT);

    // Verify clean cross-rank abort & zero-hang destroy on compute_fn failure (RING and DIRECT).
    verify_abort_on_compute_error(LLAMA_TP_REDUCE_RING);
    verify_abort_on_compute_error(LLAMA_TP_REDUCE_DIRECT);

    // 3-rank Strix Halo cluster simulation: 32 MoE layers, d_out = 2048, 4 chunks x 512 floats.
    const int    world_size = 3;
    const int    n_layers   = 32;
    const int    n_chunks   = 4;
    const size_t d_out      = 2048;
    const size_t ff_total   = 192; // 64 per Strix Halo rank (3 x 64 = 192)
    const size_t ff_shard   = ff_total / (size_t) world_size;

    // Build 32 layers of sharded MoE Down weights + activations + exact single-rank FP64 reference.
    std::vector<std::vector<std::vector<float>>> w_layers((size_t) n_layers, std::vector<std::vector<float>>((size_t) world_size));
    std::vector<std::vector<std::vector<float>>> h_layers((size_t) n_layers, std::vector<std::vector<float>>((size_t) world_size));
    std::vector<std::vector<double>> ref_layers((size_t) n_layers, std::vector<double>(d_out, 0.0));

    for (int l = 0; l < n_layers; ++l) {
        for (int r = 0; r < world_size; ++r) {
            w_layers[(size_t) l][(size_t) r] = make_random_f32(d_out * ff_shard, 12000u + (uint32_t) (l * 17 + r * 3), 0.12f);
            h_layers[(size_t) l][(size_t) r] = make_random_f32(ff_shard,         13000u + (uint32_t) (l * 19 + r * 5), 0.20f);
            for (size_t o = 0; o < d_out; ++o) {
                double acc = 0.0;
                const float * wr = w_layers[(size_t) l][(size_t) r].data() + o * ff_shard;
                const float * hr = h_layers[(size_t) l][(size_t) r].data();
                for (size_t k = 0; k < ff_shard; ++k) {
                    acc += (double) wr[k] * (double) hr[k];
                }
                ref_layers[(size_t) l][o] += acc;
            }
        }
    }

    auto run_32layers = [&](bool disable_overlap, uint64_t sim_comp_us, uint64_t sim_link_us,
                            double & out_max_err, llama_tp_overlap_stats & out_r0_stats) {
        llama_tp_loopback_mesh * mesh = llama_tp_loopback_create(world_size, sim_link_us);
        CHECK(mesh != nullptr, "3-rank loopback mesh create failed");

        std::vector<std::vector<std::vector<float>>> outs(
            (size_t) world_size, std::vector<std::vector<float>>((size_t) n_layers, std::vector<float>(d_out, 0.0f)));
        std::vector<llama_tp_overlap_stats> stats((size_t) world_size);
        std::vector<int> rcs((size_t) world_size, 0);
        std::vector<std::thread> workers;

        for (int r = 0; r < world_size; ++r) {
            workers.emplace_back([&, r]() {
                llama_tp_overlap_config cfg = llama_tp_overlap_default_config(r, world_size, d_out);
                cfg.n_chunks        = n_chunks;
                cfg.reduce_mode     = LLAMA_TP_REDUCE_RING;
                cfg.disable_overlap = disable_overlap;
                llama_tp_loopback_bind(mesh, r, &cfg);

                llama_tp_overlap_ctx * ctx = llama_tp_overlap_create(&cfg);
                if (!ctx) {
                    rcs[(size_t) r] = -1;
                    return;
                }
                for (int l = 0; l < n_layers; ++l) {
                    MoeDownShardJob job{
                        w_layers[(size_t) l][(size_t) r].data(),
                        h_layers[(size_t) l][(size_t) r].data(),
                        ff_shard,
                        sim_comp_us
                    };
                    const int rc = llama_tp_overlap_execute(
                        ctx, d_out, (uint32_t) l, &moe_down_chunk_compute_cb, &job,
                        outs[(size_t) r][(size_t) l].data());
                    if (rc != 0) {
                        rcs[(size_t) r] = rc;
                        break;
                    }
                }
                llama_tp_overlap_get_stats(ctx, &stats[(size_t) r]);
                llama_tp_overlap_destroy(ctx);
            });
        }
        for (auto & th : workers) {
            th.join();
        }
        llama_tp_loopback_destroy(mesh);

        out_max_err = 0.0;
        for (int r = 0; r < world_size; ++r) {
            CHECK(rcs[(size_t) r] == 0, "3-rank 32L rank %d failed (%d)", r, rcs[(size_t) r]);
            for (int l = 0; l < n_layers; ++l) {
                out_max_err = std::max(out_max_err, max_abs_diff(outs[(size_t) r][(size_t) l], ref_layers[(size_t) l]));
            }
        }
        out_r0_stats = stats[0];
    };

    // Simulate realistic Strix Halo chunk compute (500 us/chunk) + USB4v2/RDMA hop delay (200 us/hop).
    double err_overlap = 0.0;
    double err_serial  = 0.0;
    llama_tp_overlap_stats st_overlap{};
    llama_tp_overlap_stats st_serial{};

    run_32layers(/*disable_overlap=*/false, /*sim_comp_us=*/500, /*sim_link_us=*/200, err_overlap, st_overlap);
    run_32layers(/*disable_overlap=*/true,  /*sim_comp_us=*/500, /*sim_link_us=*/200, err_serial,  st_serial);

    CHECK(err_overlap < 1e-5, "3-rank 32-layer overlapped max_abs=%.3e >= 1e-5", err_overlap);
    CHECK(err_serial  < 1e-5, "3-rank 32-layer serial max_abs=%.3e >= 1e-5", err_serial);
    CHECK(st_overlap.n_calls == (uint64_t) n_layers, "unexpected n_calls=%llu", (unsigned long long) st_overlap.n_calls);
    CHECK(st_overlap.wall_ms < st_serial.compute_ms + st_serial.comm_ms,
          "overlapped wall_ms (%.2f) did not beat serial compute+comm (%.2f + %.2f = %.2f)",
          st_overlap.wall_ms, st_serial.compute_ms, st_serial.comm_ms,
          st_serial.compute_ms + st_serial.comm_ms);
    CHECK(st_overlap.wall_ms < st_serial.wall_ms,
          "overlapped wall_ms (%.2f) did not beat serial wall_ms (%.2f)",
          st_overlap.wall_ms, st_serial.wall_ms);
    CHECK(st_overlap.overlapped_ms > 0.0, "expected positive overlapped_ms, got %.3f", st_overlap.overlapped_ms);
    CHECK(st_overlap.effective_bw_gbps > 0.0, "expected positive effective_bw_gbps, got %.6f", st_overlap.effective_bw_gbps);

    std::printf("  [PASS] 3-rank Strix Halo 32L (d_out=%zu, 4x512 chunks):\n", d_out);
    std::printf("         overlapped: max_abs=%.2e  wall=%.2fms  compute=%.2fms  comm=%.2fms  hidden=%.2fms  eff_bw=%.4f GB/s\n",
                err_overlap, st_overlap.wall_ms, st_overlap.compute_ms, st_overlap.comm_ms,
                st_overlap.overlapped_ms, st_overlap.effective_bw_gbps);
    std::printf("         serial    : max_abs=%.2e  wall=%.2fms  compute=%.2fms  comm=%.2fms  speedup=%.2fx\n",
                err_serial, st_serial.wall_ms, st_serial.compute_ms, st_serial.comm_ms,
                st_serial.wall_ms / std::max(st_overlap.wall_ms, 1e-6));
}

} // namespace

int main() {
    ggml_backend_load_all();

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 4);

    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_name("CUDA0");
    if (!gpu_dev) {
        gpu_dev = ggml_backend_dev_by_name("ROCm0");
    }
    ggml_backend_t gpu = nullptr;
    const char * gname = nullptr;
    if (gpu_dev) {
        gname = ggml_backend_dev_name(gpu_dev);
        gpu   = ggml_backend_dev_init(gpu_dev, nullptr);
        CHECK(gpu != nullptr, "failed to initialize GPU backend %s", gname);
    }

#if defined(GGML_USE_CUDA) || defined(GGML_USE_HIP)
    if (gpu) {
        test_nvfp4_moe_gpu(gpu, gname);
    } else {
        std::printf("\n=== Suite 1: W4A16 NVFP4 Grouped MoE [SKIP: no CUDA0/ROCm0 device found] ===\n");
    }
#else
    std::printf("\n=== Suite 1: W4A16 NVFP4 Grouped MoE [SKIP: built without GGML_USE_CUDA/GGML_USE_HIP] ===\n");
#endif

    test_qtip_r4_grouped_prefill(cpu, gpu, gname);
    test_flute4b_grouped_prefill(cpu, gpu, gname);
    test_tp_overlap_3rank_strix_halo();

    if (gpu) {
        ggml_backend_free(gpu);
    }
    ggml_backend_free(cpu);

    if (g_fail > 0) {
        std::fprintf(stderr, "\ntest-nvfp4-moe-tp-overlap: FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("\ntest-nvfp4-moe-tp-overlap: ALL OK\n");
    return 0;
}
