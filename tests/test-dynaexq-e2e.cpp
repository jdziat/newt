// End-to-End Integration Tests for DynaExq Donor GGUF Loader, Model-Level Registry,
// and CPU + CUDA Hot-Expert Post-Floor Override Kernels.
//
//   [T1] Donor GGUF (F16 + Q8_0) Streaming Load + Super-Expert Pinning + CPU FP8 E4M3 Override:
//        - Writes a real temporary donor GGUF on disk (`blk.0.ffn_down_exps.weight` F16,
//          `blk.1.ffn_down_exps.weight` Q8_0) via `gguf_init_empty` + `gguf_add_tensor` +
//          `gguf_write_to_file`.
//        - Loads it via `llama_dynaexq_model_runtime::load_hp_gguf`, pins Super Experts,
//          promotes hot experts, leaves cold experts uncached, and runs CPU override over a
//          noisy 1-bit floor `y_floor`.
//        - Verifies cold experts preserve `y_floor` bit-exact, hot & Super Experts match dense
//          FP64 reference (< 1e-2 rel L2) with > 5x lower MSE than 1-bit floor, and
//          `aggregate_stats()` reports accurate telemetry.
//   [T2] Multi-Projection Fair Budget Partitioning (`gate`/`up`/`down`), `register_f32_expert_stack`,
//        GGML Tensor Binding + Out-of-Place/In-Place CPU Override, F16 Accuracy, & Eviction Churn.
//   [T3] Live CUDA Kernel End-to-End (`ggml_cuda_dynaexq_override_f32`) for FP8 E4M3 & F16,
//        covering inline fast path (<= 64 pairs), staged device-pointer path (> 64 pairs),
//        broadcasted `n_x = 1` vs `n_x = n_used`, cold bit-exactness, and CPU/GPU parity.

#include "llama-dynaexq.h"
#include "llama-dynaexq-gguf.h"
#include "ggml.h"
#include "gguf.h"

#if defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#    define TEST_DYNAEXQ_CUDA 1
#    include <cuda_runtime.h>
#    include "dynaexq.cuh"
#elif defined(GGML_USE_HIP)
#    define TEST_DYNAEXQ_CUDA 1
#    include <hip/hip_runtime.h>
#    include "dynaexq.cuh"
#    define cudaSuccess             hipSuccess
#    define cudaGetDeviceCount      hipGetDeviceCount
#    define cudaStreamCreate        hipStreamCreate
#    define cudaStreamDestroy       hipStreamDestroy
#    define cudaStreamSynchronize   hipStreamSynchronize
#    define cudaSetDevice           hipSetDevice
#    define cudaMalloc              hipMalloc
#    define cudaFree                hipFree
#    define cudaMemcpyAsync         hipMemcpyAsync
#    define cudaMemcpyHostToDevice  hipMemcpyHostToDevice
#    define cudaMemcpyDeviceToHost  hipMemcpyDeviceToHost
#else
#    define TEST_DYNAEXQ_CUDA 0
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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

struct temp_file_guard {
    std::string path;
    ~temp_file_guard() {
        if (!path.empty()) {
            std::remove(path.c_str());
        }
    }
};

// Generate heavy-tailed synthetic expert weights [n_expert, d_out, d_in] where 1-bit floor
// suffers substantial error while FP8 E4M3 / F16 preserve high accuracy.
std::vector<float> make_synthetic_experts(int32_t n_expert, int32_t d_out, int32_t d_in, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 0.35f);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    const size_t total = (size_t) n_expert * (size_t) d_out * (size_t) d_in;
    std::vector<float> w(total);
    for (size_t i = 0; i < total; ++i) {
        float v = norm(rng);
        // Inject occasional larger salient weights (typical of MoE FFN matrices).
        if (u01(rng) < 0.05f) {
            v *= 3.5f;
        }
        w[i] = v;
    }
    return w;
}

std::vector<float> make_synthetic_x(int32_t d_in, int32_t n_x, int32_t n_tok, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::vector<float> x((size_t) d_in * (size_t) n_x * (size_t) n_tok);
    for (float & v : x) {
        v = norm(rng);
    }
    return x;
}

// Reference 1-bit floor matvec matching `llama_dynaexq_pack_floor_1bit`.
void eval_floor_1bit_single(
        const void  * floor_payload,
        const float * x,
        float       * y_out,
        int32_t       d_out,
        int32_t       d_in) {
    const float   * scales    = (const float *) floor_payload;
    const uint8_t * packed    = (const uint8_t *) (scales + d_out);
    const size_t    row_bytes = (size_t) ((d_in + 7) / 8);
    for (int32_t o = 0; o < d_out; ++o) {
        const uint8_t * row = packed + (size_t) o * row_bytes;
        float acc = 0.0f;
        for (int32_t i = 0; i < d_in; ++i) {
            const bool pos = (row[i >> 3] & (uint8_t) (1u << (i & 7))) != 0u;
            acc += pos ? x[i] : -x[i];
        }
        y_out[o] = scales[o] * acc;
    }
}

// Reference dense FP64 matvec for a single expert.
void eval_dense_fp64_single(
        const float * w_expert,
        const float * x,
        double      * y_out,
        int32_t       d_out,
        int32_t       d_in) {
    for (int32_t o = 0; o < d_out; ++o) {
        const float * row = w_expert + (size_t) o * (size_t) d_in;
        double acc = 0.0;
        for (int32_t i = 0; i < d_in; ++i) {
            acc += (double) row[i] * (double) x[i];
        }
        y_out[o] = acc;
    }
}

// Build noisy 1-bit floor output `y_floor [d_out, n_used, n_tok]` and FP64 reference `y_ref`.
void compute_floor_and_ref(
        const std::vector<float>   & w_stack,
        int32_t                      n_expert,
        int32_t                      d_out,
        int32_t                      d_in,
        const std::vector<float>   & x,
        const std::vector<int32_t> & ids,
        int32_t                      n_used,
        int32_t                      n_tok,
        int32_t                      n_x,
        std::vector<float>         & out_y_floor,
        std::vector<double>        & out_y_ref) {
    const size_t floor_bytes = llama_dynaexq_floor_1bit_bytes(d_out, d_in);
    std::vector<uint8_t> floor_all((size_t) n_expert * floor_bytes);
    const size_t exp_elems = (size_t) d_out * (size_t) d_in;
    for (int32_t e = 0; e < n_expert; ++e) {
        const size_t n = llama_dynaexq_pack_floor_1bit(
            w_stack.data() + (size_t) e * exp_elems,
            d_out, d_in,
            floor_all.data() + (size_t) e * floor_bytes,
            floor_bytes);
        CHECK(n == floor_bytes, "pack_floor_1bit failed");
    }

    out_y_floor.assign((size_t) d_out * (size_t) n_used * (size_t) n_tok, 0.0f);
    out_y_ref.assign((size_t) d_out * (size_t) n_used * (size_t) n_tok, 0.0);

    for (int32_t t = 0; t < n_tok; ++t) {
        for (int32_t s = 0; s < n_used; ++s) {
            const int32_t e     = ids[(size_t) (t * n_used + s)];
            const int32_t ix1   = s % n_x;
            const float * x_col = x.data() + (size_t) (t * n_x + ix1) * (size_t) d_in;
            float       * yf    = out_y_floor.data() + (size_t) (t * n_used + s) * (size_t) d_out;
            double      * yr    = out_y_ref.data()   + (size_t) (t * n_used + s) * (size_t) d_out;
            eval_floor_1bit_single(floor_all.data() + (size_t) e * floor_bytes, x_col, yf, d_out, d_in);
            eval_dense_fp64_single(w_stack.data() + (size_t) e * exp_elems, x_col, yr, d_out, d_in);
        }
    }
}

double vec_mse(const float * a, const double * ref, int32_t n) {
    double s = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        const double d = (double) a[i] - ref[i];
        s += d * d;
    }
    return s / (double) n;
}

double vec_rel_l2(const float * a, const double * ref, int32_t n) {
    double num = 0.0;
    double den = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        const double d = (double) a[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-18));
}

double vec_rel_l2_f32(const float * a, const float * b, int32_t n) {
    double num = 0.0;
    double den = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) b[i] * (double) b[i];
    }
    return std::sqrt(num / std::max(den, 1e-18));
}

// Create a real temporary donor GGUF file holding:
//   - `blk.0.ffn_down_exps.weight` (GGML_TYPE_F16, [d_in, d_out, n_expert])
//   - `blk.1.ffn_down_exps.weight` (GGML_TYPE_Q8_0, [d_in, d_out, n_expert])
bool write_donor_gguf(
        const std::string        & path,
        const std::vector<float> & w_layer0,
        const std::vector<float> & w_layer1,
        int32_t                    n_expert,
        int32_t                    d_out,
        int32_t                    d_in) {
    const ggml_type_traits * tr_f16 = ggml_get_type_traits(GGML_TYPE_F16);
    const ggml_type_traits * tr_q8  = ggml_get_type_traits(GGML_TYPE_Q8_0);
    if (!tr_f16 || !tr_f16->from_float_ref || !tr_q8 || !tr_q8->from_float_ref) {
        return false;
    }

    const size_t row_f16  = ggml_row_size(GGML_TYPE_F16, d_in);
    const size_t row_q8   = ggml_row_size(GGML_TYPE_Q8_0, d_in);
    const size_t sz_l0    = (size_t) n_expert * (size_t) d_out * row_f16;
    const size_t sz_l1    = (size_t) n_expert * (size_t) d_out * row_q8;
    const size_t mem_size = sz_l0 + sz_l1 + 64u * 1024u;

    ggml_init_params ip{};
    ip.mem_size   = mem_size;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = false;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        return false;
    }

    gguf_context * g = gguf_init_empty();
    if (!g) {
        ggml_free(ctx);
        return false;
    }
    gguf_set_val_str(g, "general.architecture", "dynaexq-test-moe");

    ggml_tensor * t0 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d_in, d_out, n_expert);
    ggml_set_name(t0, "blk.0.ffn_down_exps.weight");
    for (int32_t e = 0; e < n_expert; ++e) {
        for (int32_t o = 0; o < d_out; ++o) {
            const float * src = w_layer0.data() + ((size_t) e * (size_t) d_out + (size_t) o) * (size_t) d_in;
            uint8_t     * dst = (uint8_t *) t0->data + ((size_t) e * (size_t) d_out + (size_t) o) * row_f16;
            tr_f16->from_float_ref(src, dst, d_in);
        }
    }
    gguf_add_tensor(g, t0);

    ggml_tensor * t1 = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, d_in, d_out, n_expert);
    ggml_set_name(t1, "blk.1.ffn_down_exps.weight");
    for (int32_t e = 0; e < n_expert; ++e) {
        for (int32_t o = 0; o < d_out; ++o) {
            const float * src = w_layer1.data() + ((size_t) e * (size_t) d_out + (size_t) o) * (size_t) d_in;
            uint8_t     * dst = (uint8_t *) t1->data + ((size_t) e * (size_t) d_out + (size_t) o) * row_q8;
            tr_q8->from_float_ref(src, dst, d_in);
        }
    }
    gguf_add_tensor(g, t1);

    const bool ok = gguf_write_to_file(g, path.c_str(), /*only_meta=*/ false);
    gguf_free(g);
    ggml_free(ctx);
    return ok;
}

// =================================================================================================
// [T1] Donor GGUF Streaming Load (F16 + Q8_0) + Super-Expert Pinning + CPU FP8 E4M3 Override
// =================================================================================================

void test_1_donor_gguf_and_cpu_override(
        const std::string        & gguf_path,
        const std::vector<float> & w_l0,
        const std::vector<float> & w_l1,
        int32_t                    n_expert,
        int32_t                    d_out,
        int32_t                    d_in) {
    std::printf("[T1] Donor GGUF (F16 + Q8_0) load + Super-Expert pinning + CPU FP8 E4M3 override...\n");

    const size_t fp8_bytes = llama_dynaexq_fp8_expert_bytes(d_out, d_in);
    const int32_t target_slots = 6; // 3 pinned SEs + 2 promoted hot experts + 1 spare (< 32 total)

    llama_dynaexq_model_config cfg;
    cfg.vram_budget_gb = (double) ((size_t) target_slots * fp8_bytes) / (1024.0 * 1024.0 * 1024.0);
    cfg.hp_dtype       = LLAMA_DYNAEXQ_DTYPE_FP8_E4M3;
    cfg.hp_gguf_path   = gguf_path;
    cfg.promote_top_k  = 0;
    cfg.ewma_alpha     = 0.1f;
    cfg.device_id      = -1; // CPU mode for deterministic T1

    llama_dynaexq_model_runtime rt(cfg);

    const int32_t se_l0[2] = { 0, 1 };
    const int32_t se_l1[1] = { 2 };
    CHECK(rt.attach_projection(0, "ffn_down_exps", d_out, d_in, n_expert, se_l0, 2), "attach layer 0");
    CHECK(rt.attach_projection(1, "down",          d_out, d_in, n_expert, se_l1, 1), "attach layer 1");

    CHECK(rt.load_hp_gguf(gguf_path), "load_hp_gguf failed");
    rt.drain_promotions();

    CHECK(rt.n_pools() == 1, "expected 1 shared pool, got %zu", rt.n_pools());
    CHECK(rt.n_projections() == 2, "expected 2 projections, got %zu", rt.n_projections());
    CHECK(rt.n_loaded_experts() == (int64_t) (2 * n_expert), "expected %d loaded experts, got %lld",
          2 * n_expert, (long long) rt.n_loaded_experts());

    llama_dynaexq_projection_binding b0{}, b1{};
    CHECK(rt.get_binding(0, "ffn_down_exps", &b0), "get_binding layer 0");
    CHECK(rt.get_binding(1, "ffn_down_exps", &b1), "get_binding layer 1");
    CHECK(b0.mgr != nullptr && b0.mgr == b1.mgr, "layers 0 and 1 should share one down pool manager");
    CHECK(llama_dynaexq_slot_capacity(b0.mgr) == target_slots,
          "expected %d slots, got %d", target_slots, llama_dynaexq_slot_capacity(b0.mgr));

    // Promote expert 5 (layer 0) and expert 7 (layer 1) asynchronously, leave experts 10..15 cold.
    const int32_t hot_l0[1] = { 5 };
    const int32_t hot_l1[1] = { 7 };
    llama_dynaexq_record_routing(b0.mgr, b0.local_layer, hot_l0, 1);
    llama_dynaexq_record_routing(b1.mgr, b1.local_layer, hot_l1, 1);
    rt.drain_promotions();

    // Reset lookup counters so we check exact hit/fallback counts from the override pass.
    rt.reset_stats();

    // Layer 0 (F16 donor -> FP8 E4M3): routed mix of SEs (0, 1), hot (5), and cold (10, 11, 12, 13, 14)
    constexpr int32_t n_used = 4;
    constexpr int32_t n_tok  = 2;
    constexpr int32_t n_x    = 4;
    const std::vector<int32_t> ids_l0 = {
        0, 5, 10, 11, // token 0: SE 0 (hot), hot 5 (hot), cold 10, cold 11
        1, 12, 13, 14 // token 1: SE 1 (hot), cold 12, cold 13, cold 14
    };
    const std::vector<float> x = make_synthetic_x(d_in, n_x, n_tok, 1337u);

    std::vector<float>  y_floor_l0;
    std::vector<double> y_ref_l0;
    compute_floor_and_ref(w_l0, n_expert, d_out, d_in, x, ids_l0, n_used, n_tok, n_x, y_floor_l0, y_ref_l0);

    std::vector<float> y_out_l0 = y_floor_l0;
    const int32_t replaced_l0 = llama_dynaexq_apply_override_cpu(
        b0.mgr, b0.local_layer, x.data(), ids_l0.data(), y_out_l0.data(),
        d_out, d_in, n_used, n_tok, n_x, /*record_routing=*/ false);
    CHECK(replaced_l0 == 3, "layer 0 expected 3 hot replacements (SE 0, hot 5, SE 1), got %d", replaced_l0);

    for (int32_t pair = 0; pair < n_used * n_tok; ++pair) {
        const int32_t e = ids_l0[(size_t) pair];
        const bool expect_hot = (e == 0 || e == 1 || e == 5);
        const float  * yf = y_floor_l0.data() + (size_t) pair * (size_t) d_out;
        const float  * yo = y_out_l0.data()   + (size_t) pair * (size_t) d_out;
        const double * yr = y_ref_l0.data()   + (size_t) pair * (size_t) d_out;

        if (!expect_hot) {
            CHECK(std::memcmp(yf, yo, (size_t) d_out * sizeof(float)) == 0,
                  "layer 0 cold expert %d must preserve y_floor bit-exact", e);
        } else {
            const double rel   = vec_rel_l2(yo, yr, d_out);
            const double mse_f = vec_mse(yf, yr, d_out);
            const double mse_h = vec_mse(yo, yr, d_out);
            CHECK(rel < 5e-2, "layer 0 hot expert %d rel_l2=%.6f >= 5e-2", e, rel);
            CHECK(mse_f > mse_h * 5.0,
                  "layer 0 hot expert %d MSE improvement %.2fx <= 5x (floor=%.6f hot=%.6f)",
                  e, mse_f / std::max(mse_h, 1e-18), mse_f, mse_h);
        }
    }

    // Layer 1 (Q8_0 donor -> FP8 E4M3): test SE 2 + hot 7 + cold 10, 11 with broadcasted n_x = 1!
    const std::vector<int32_t> ids_l1 = { 2, 7, 10, 11 };
    const std::vector<float>   x_bcast = make_synthetic_x(d_in, 1, 1, 2026u);
    std::vector<float>  y_floor_l1;
    std::vector<double> y_ref_l1;
    compute_floor_and_ref(w_l1, n_expert, d_out, d_in, x_bcast, ids_l1, 4, 1, 1, y_floor_l1, y_ref_l1);

    std::vector<float> y_out_l1 = y_floor_l1;
    const int32_t replaced_l1 = llama_dynaexq_apply_override_cpu(
        b1.mgr, b1.local_layer, x_bcast.data(), ids_l1.data(), y_out_l1.data(),
        d_out, d_in, 4, 1, 1, /*record_routing=*/ false);
    CHECK(replaced_l1 == 2, "layer 1 expected 2 hot replacements (SE 2, hot 7), got %d", replaced_l1);

    for (int32_t s = 0; s < 4; ++s) {
        const int32_t e = ids_l1[(size_t) s];
        const bool expect_hot = (e == 2 || e == 7);
        const float  * yf = y_floor_l1.data() + (size_t) s * (size_t) d_out;
        const float  * yo = y_out_l1.data()   + (size_t) s * (size_t) d_out;
        const double * yr = y_ref_l1.data()   + (size_t) s * (size_t) d_out;
        if (!expect_hot) {
            CHECK(std::memcmp(yf, yo, (size_t) d_out * sizeof(float)) == 0,
                  "layer 1 cold expert %d must preserve y_floor bit-exact", e);
        } else {
            const double rel   = vec_rel_l2(yo, yr, d_out);
            const double mse_f = vec_mse(yf, yr, d_out);
            const double mse_h = vec_mse(yo, yr, d_out);
            CHECK(rel < 5e-2, "layer 1 (Q8_0->FP8) hot expert %d rel_l2=%.6f >= 5e-2", e, rel);
            CHECK(mse_f > mse_h * 5.0,
                  "layer 1 hot expert %d MSE improvement %.2fx <= 5x",
                  e, mse_f / std::max(mse_h, 1e-18));
        }
    }

    // Verify aggregate_stats() telemetry.
    const llama_dynaexq_stats st = rt.aggregate_stats();
    CHECK(st.total_lookups == 12, "expected 12 total_lookups, got %llu", (unsigned long long) st.total_lookups);
    CHECK(st.hot_hits == 5, "expected 5 hot_hits, got %llu", (unsigned long long) st.hot_hits);
    CHECK(st.floor_fallbacks == 7, "expected 7 floor_fallbacks, got %llu", (unsigned long long) st.floor_fallbacks);
    CHECK(std::fabs(st.hit_rate - (5.0 / 12.0)) < 1e-9, "unexpected hit_rate=%.6f", st.hit_rate);
    CHECK(st.pinned_super_experts == 3, "expected 3 pinned SEs, got %llu", (unsigned long long) st.pinned_super_experts);
    CHECK(st.promotions_completed == 5, "expected 5 promotions_completed, got %llu",
          (unsigned long long) st.promotions_completed);
    CHECK(st.bytes_used == 5u * fp8_bytes, "expected bytes_used=%zu, got %zu", 5u * fp8_bytes, st.bytes_used);
    CHECK(st.bytes_budget >= (size_t) target_slots * fp8_bytes - fp8_bytes &&
          st.bytes_budget <= (size_t) target_slots * fp8_bytes + fp8_bytes,
          "unexpected bytes_budget=%zu", st.bytes_budget);

    std::printf("  [T1] PASS (hits=%llu/%llu hit_rate=%.3f pinned=%llu promos=%llu)\n",
                (unsigned long long) st.hot_hits,
                (unsigned long long) st.total_lookups,
                st.hit_rate,
                (unsigned long long) st.pinned_super_experts,
                (unsigned long long) st.promotions_completed);
}

// =================================================================================================
// [T2] Multi-Projection Partitioning, register_f32_expert_stack, F16 GGML CPU Op, & Eviction Churn
// =================================================================================================

void test_2_multiproj_f16_ggml_cpu_and_eviction() {
    std::printf("[T2] Multi-projection partitioning, F16 GGML CPU override, & eviction churn...\n");

    constexpr int32_t n_expert = 12;
    constexpr int32_t d_in     = 64;
    constexpr int32_t d_out    = 32;
    const size_t f16_bytes     = llama_dynaexq_f16_expert_bytes(d_out, d_in);

    // Budget for 12 total slots split fairly across 3 equal-footprint projections => 4 slots each.
    llama_dynaexq_model_config cfg;
    cfg.vram_budget_gb = (double) (12u * f16_bytes) / (1024.0 * 1024.0 * 1024.0);
    cfg.hp_dtype       = LLAMA_DYNAEXQ_DTYPE_F16;
    cfg.ewma_alpha     = 0.25f;
    cfg.device_id      = -1;

    llama_dynaexq_model_runtime rt(cfg);
    const int32_t se_down[2] = { 0, 3 };
    CHECK(rt.attach_projection(0, "gate", d_out, d_in, n_expert, nullptr, 0), "attach gate");
    CHECK(rt.attach_projection(0, "up",   d_out, d_in, n_expert, nullptr, 0), "attach up");
    CHECK(rt.attach_projection(0, "down", d_out, d_in, n_expert, se_down, 2), "attach down");
    CHECK(rt.finalize(), "finalize multi-proj");
    CHECK(rt.n_pools() == 3, "expected 3 pools, got %zu", rt.n_pools());

    const std::vector<float> w_down = make_synthetic_experts(n_expert, d_out, d_in, 4242u);
    CHECK(rt.register_f32_expert_stack(0, "ffn_down_exps", w_down.data(), n_expert, d_out, d_in),
          "register_f32_expert_stack");
    rt.drain_promotions();

    // Test tensor-pointer binding + ggml_tensor CPU override (both out-of-place and in-place).
    ggml_init_params ip{};
    ip.mem_size   = 4u * 1024u * 1024u;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = false;
    ggml_context * gctx = ggml_init(ip);
    CHECK(gctx != nullptr, "ggml_init");

    ggml_tensor * dummy_w = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, d_in, d_out, n_expert);
    CHECK(rt.bind_weight_tensor(0, "down", dummy_w), "bind_weight_tensor");

    llama_dynaexq_projection_binding bd{};
    CHECK(rt.get_binding_by_tensor(dummy_w, &bd), "get_binding_by_tensor");
    CHECK(llama_dynaexq_slot_capacity(bd.mgr) >= 4, "expected >=4 slots for down pool, got %d",
          llama_dynaexq_slot_capacity(bd.mgr));

    constexpr int32_t n_used = 4;
    constexpr int32_t n_tok  = 2;
    const std::vector<int32_t> ids_vec = { 0, 3, 8, 9,  3, 10, 0, 11 };
    const std::vector<float>   x_vec   = make_synthetic_x(d_in, n_used, n_tok, 777u);
    std::vector<float>  y_floor;
    std::vector<double> y_ref;
    compute_floor_and_ref(w_down, n_expert, d_out, d_in, x_vec, ids_vec, n_used, n_tok, n_used, y_floor, y_ref);

    ggml_tensor * t_yf  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, d_out, n_used, n_tok);
    ggml_tensor * t_dst = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, d_out, n_used, n_tok);
    ggml_tensor * t_x   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, d_in,  n_used, n_tok);
    ggml_tensor * t_ids = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, n_used, n_tok);
    std::memcpy(t_yf->data,  y_floor.data(), y_floor.size() * sizeof(float));
    std::memcpy(t_x->data,   x_vec.data(),   x_vec.size() * sizeof(float));
    std::memcpy(t_ids->data, ids_vec.data(), ids_vec.size() * sizeof(int32_t));
    CHECK(rt.fill_op_params(bd, /*record_routing=*/ false, t_dst->op_params, sizeof(t_dst->op_params)),
          "fill_op_params");

    const int32_t rep = llama_dynaexq_override_ggml_cpu(t_dst, t_yf, t_x, t_ids);
    CHECK(rep == 4, "expected 4 SE hits across 2 tokens, got %d", rep);

    const float * dst_f = (const float *) t_dst->data;
    for (int32_t pair = 0; pair < n_used * n_tok; ++pair) {
        const int32_t e = ids_vec[(size_t) pair];
        const bool is_se = (e == 0 || e == 3);
        const float  * yf = y_floor.data() + (size_t) pair * (size_t) d_out;
        const float  * yo = dst_f          + (size_t) pair * (size_t) d_out;
        const double * yr = y_ref.data()   + (size_t) pair * (size_t) d_out;
        if (!is_se) {
            CHECK(std::memcmp(yf, yo, (size_t) d_out * sizeof(float)) == 0,
                  "F16 out-of-place cold expert %d did not preserve y_floor bit-exact", e);
        } else {
            const double rel   = vec_rel_l2(yo, yr, d_out);
            const double mse_f = vec_mse(yf, yr, d_out);
            const double mse_h = vec_mse(yo, yr, d_out);
            CHECK(rel < 1e-3, "F16 SE %d rel_l2=%.6f >= 1e-3", e, rel);
            CHECK(mse_f > mse_h * 50.0, "F16 SE %d MSE improvement %.2fx <= 50x", e, mse_f / std::max(mse_h, 1e-18));
        }
    }

    // Drive LRU/EWMA eviction churn over non-SE experts (4..11) and verify pinned SEs (0, 3) survive!
    for (int32_t wave = 0; wave < 4; ++wave) {
        const int32_t e1 = 4 + (wave * 2) % 8;
        const int32_t e2 = 4 + (wave * 2 + 1) % 8;
        const int32_t pair_ids[2] = { e1, e2 };
        for (int rep_i = 0; rep_i < 12; ++rep_i) {
            llama_dynaexq_record_routing(bd.mgr, bd.local_layer, pair_ids, 2);
        }
        rt.drain_promotions();
    }

    uint8_t se_res[2] = { 0, 0 };
    const int32_t se_hits = llama_dynaexq_probe_resident_slots(bd.mgr, bd.local_layer, se_down, 2, se_res);
    CHECK(se_hits == 2 && se_res[0] == 1 && se_res[1] == 1,
          "pinned Super Experts evicted under churn! hits=%d", se_hits);

    const llama_dynaexq_stats st = rt.aggregate_stats();
    CHECK(st.evictions > 0, "expected evictions > 0 under churn, got %llu", (unsigned long long) st.evictions);
    CHECK(st.pinned_super_experts == 2, "expected 2 pinned SEs, got %llu",
          (unsigned long long) st.pinned_super_experts);

    ggml_free(gctx);
    std::printf("  [T2] PASS (pools=%zu evictions=%llu pinned=%llu)\n",
                rt.n_pools(), (unsigned long long) st.evictions, (unsigned long long) st.pinned_super_experts);
}

// =================================================================================================
// [T3] Live CUDA Kernel End-to-End Test (`ggml_cuda_dynaexq_override_f32`)
// =================================================================================================

#if TEST_DYNAEXQ_CUDA
void run_cuda_override_case(
        const std::string        & gguf_path,
        const std::vector<float> & w_l0,
        int32_t                    n_expert,
        int32_t                    d_out,
        int32_t                    d_in,
        llama_dynaexq_dtype   hp_dtype,
        int32_t                    n_used,
        int32_t                    n_tok,
        int32_t                    n_x,
        const char               * label) {
    const size_t exp_bytes = (hp_dtype == LLAMA_DYNAEXQ_DTYPE_FP8_E4M3)
        ? llama_dynaexq_fp8_expert_bytes(d_out, d_in)
        : llama_dynaexq_f16_expert_bytes(d_out, d_in);
    const int32_t target_slots = 6;

    llama_dynaexq_model_config cfg;
    cfg.vram_budget_gb = (double) ((size_t) target_slots * exp_bytes) / (1024.0 * 1024.0 * 1024.0);
    cfg.hp_dtype       = hp_dtype;
    cfg.hp_gguf_path   = gguf_path;
    cfg.ewma_alpha     = 0.1f;
    cfg.device_id      = 0;

    llama_dynaexq_model_runtime rt(cfg);
    const int32_t se_l0[2] = { 0, 1 };
    const int32_t se_l1[1] = { 2 };
    CHECK(rt.attach_projection(0, "ffn_down_exps", d_out, d_in, n_expert, se_l0, 2), "%s: attach l0", label);
    CHECK(rt.attach_projection(1, "ffn_down_exps", d_out, d_in, n_expert, se_l1, 1), "%s: attach l1", label);
    CHECK(rt.load_hp_gguf(gguf_path), "%s: load_hp_gguf", label);
    rt.drain_promotions();
    CHECK(rt.is_cuda(), "%s: expected CUDA-backed runtime", label);

    llama_dynaexq_projection_binding b0{};
    CHECK(rt.get_binding(0, "ffn_down_exps", &b0), "%s: get_binding", label);

    // Promote expert 5 on layer 0 via async H2D DMA; leave experts 10..15 cold.
    const int32_t hot_id[1] = { 5 };
    llama_dynaexq_record_routing(b0.mgr, b0.local_layer, hot_id, 1);
    rt.drain_promotions();
    rt.reset_stats();

    const int32_t n_pairs = n_used * n_tok;
    std::vector<int32_t> ids((size_t) n_pairs);
    for (int32_t t = 0; t < n_tok; ++t) {
        ids[(size_t) (t * n_used + 0)] = (t % 2 == 0) ? 0 : 1; // pinned SE
        ids[(size_t) (t * n_used + 1)] = 5;                    // promoted hot expert
        ids[(size_t) (t * n_used + 2)] = 10 + (t % 3);         // cold
        ids[(size_t) (t * n_used + 3)] = 13 + (t % 3);         // cold
    }

    const std::vector<float> x_host = make_synthetic_x(d_in, n_x, n_tok, 9001u + (uint32_t) n_tok);
    std::vector<float>  y_floor_host;
    std::vector<double> y_ref_host;
    compute_floor_and_ref(w_l0, n_expert, d_out, d_in, x_host, ids, n_used, n_tok, n_x, y_floor_host, y_ref_host);

    // CPU reference override (reads GPU slots cleanly via copy_slot_to_host for parity check).
    std::vector<float> y_cpu = y_floor_host;
    const int32_t cpu_rep = llama_dynaexq_apply_override_cpu(
        b0.mgr, b0.local_layer, x_host.data(), ids.data(), y_cpu.data(),
        d_out, d_in, n_used, n_tok, n_x, /*record_routing=*/ false);
    CHECK(cpu_rep == 2 * n_tok, "%s: CPU override expected %d hits, got %d", label, 2 * n_tok, cpu_rep);

    // Acquire refcounted GPU VRAM slot pointers.
    std::vector<void *>  slot_ptrs((size_t) n_pairs, nullptr);
    std::vector<int32_t> slot_handles((size_t) n_pairs, -1);
    const int32_t gpu_hits = llama_dynaexq_acquire_resident_slots(
        b0.mgr, b0.local_layer, ids.data(), n_pairs, slot_ptrs.data(), slot_handles.data());
    CHECK(gpu_hits == 2 * n_tok, "%s: expected %d GPU hot hits, got %d", label, 2 * n_tok, gpu_hits);

    // Upload x and y_floor to GPU and run `ggml_cuda_dynaexq_override_f32`.
    cudaSetDevice(0);
    cudaStream_t stream = nullptr;
    CHECK(cudaStreamCreate(&stream) == cudaSuccess, "%s: cudaStreamCreate", label);

    float * d_x = nullptr;
    float * d_y = nullptr;
    const size_t x_bytes = x_host.size() * sizeof(float);
    const size_t y_bytes = y_floor_host.size() * sizeof(float);
    CHECK(cudaMalloc(&d_x, x_bytes) == cudaSuccess, "%s: cudaMalloc d_x", label);
    CHECK(cudaMalloc(&d_y, y_bytes) == cudaSuccess, "%s: cudaMalloc d_y", label);
    CHECK(cudaMemcpyAsync(d_x, x_host.data(), x_bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess, "%s: H2D x", label);
    CHECK(cudaMemcpyAsync(d_y, y_floor_host.data(), y_bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess, "%s: H2D y", label);

    const int rc = ggml_cuda_dynaexq_override_f32(
        d_x,
        ids.data(),
        slot_ptrs.data(),
        d_y,
        d_out, d_in, n_used, n_tok, n_x,
        (int) hp_dtype,
        stream);
    CHECK(rc == 0, "%s: ggml_cuda_dynaexq_override_f32 failed rc=%d", label, rc);

    std::vector<float> y_gpu(y_floor_host.size(), 0.0f);
    CHECK(cudaMemcpyAsync(y_gpu.data(), d_y, y_bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess, "%s: D2H y", label);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "%s: stream sync", label);

    // Release refcounted slot handles AFTER GPU stream sync!
    llama_dynaexq_release_slots(b0.mgr, slot_handles.data(), n_pairs);

    cudaFree(d_x);
    cudaFree(d_y);
    cudaStreamDestroy(stream);

    // FP8 E4M3FN has 3 mantissa bits (~2.5-3.5% RMS noise for W8A32 decode GEMV, and ~3.5-5.5%
    // for batched prefill W8A8 FP8 Tensor-Core dispatch via blasLt when n_tok >= 8).
    const bool fp8_batched_tc = (hp_dtype == LLAMA_DYNAEXQ_DTYPE_FP8_E4M3 && n_tok >= 8);
    const double tol_ref = (hp_dtype == LLAMA_DYNAEXQ_DTYPE_FP8_E4M3)
        ? (fp8_batched_tc ? 7e-2 : 5e-2)
        : 1e-3;
    const double tol_cpu = fp8_batched_tc ? 5e-2 : 1e-4;
    for (int32_t pair = 0; pair < n_pairs; ++pair) {
        const int32_t e = ids[(size_t) pair];
        const bool is_hot = (e == 0 || e == 1 || e == 5);
        const float  * yf = y_floor_host.data() + (size_t) pair * (size_t) d_out;
        const float  * yg = y_gpu.data()        + (size_t) pair * (size_t) d_out;
        const float  * yc = y_cpu.data()        + (size_t) pair * (size_t) d_out;
        const double * yr = y_ref_host.data()   + (size_t) pair * (size_t) d_out;

        if (!is_hot) {
            CHECK(std::memcmp(yf, yg, (size_t) d_out * sizeof(float)) == 0,
                  "%s: cold expert %d (pair %d) must keep y_floor bit-exact on GPU", label, e, pair);
        } else {
            const double rel_ref = vec_rel_l2(yg, yr, d_out);
            const double rel_cpu = vec_rel_l2_f32(yg, yc, d_out);
            const double mse_f   = vec_mse(yf, yr, d_out);
            const double mse_g   = vec_mse(yg, yr, d_out);
            CHECK(rel_ref < tol_ref, "%s: hot expert %d rel_l2 vs FP64 = %.6f >= %.4f", label, e, rel_ref, tol_ref);
            CHECK(rel_cpu < tol_cpu, "%s: hot expert %d GPU vs CPU rel_l2 = %.6f >= %.4f", label, e, rel_cpu, tol_cpu);
            CHECK(mse_f > mse_g * 5.0, "%s: hot expert %d MSE improvement %.2fx <= 5x",
                  label, e, mse_f / std::max(mse_g, 1e-18));
        }
    }

    const llama_dynaexq_stats st = rt.aggregate_stats();
    CHECK(st.pinned_super_experts == 3, "%s: expected 3 pinned SEs, got %llu",
          label, (unsigned long long) st.pinned_super_experts);
    CHECK(st.hot_hits >= (uint64_t) (2 * n_tok), "%s: expected hot_hits >= %d, got %llu",
          label, 2 * n_tok, (unsigned long long) st.hot_hits);

    std::printf("  [T3/%s] PASS (n_pairs=%d hits=%d/%d)\n", label, n_pairs, gpu_hits, n_pairs);
}

void test_3_cuda_override_e2e(
        const std::string        & gguf_path,
        const std::vector<float> & w_l0,
        int32_t                    n_expert,
        int32_t                    d_out,
        int32_t                    d_in) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("[T3] SKIP (no live CUDA device detected)\n");
        return;
    }
    std::printf("[T3] Live CUDA hot-expert override kernel E2E (FP8 E4M3 + F16, inline + staged)...\n");

    // Inline fast path (<= 64 pairs), n_x == n_used (down projection)
    run_cuda_override_case(gguf_path, w_l0, n_expert, d_out, d_in,
                           LLAMA_DYNAEXQ_DTYPE_FP8_E4M3, 4, 2, 4, "FP8-inline-down");
    // Inline fast path, broadcasted n_x == 1 (gate/up projection)
    run_cuda_override_case(gguf_path, w_l0, n_expert, d_out, d_in,
                           LLAMA_DYNAEXQ_DTYPE_FP8_E4M3, 4, 2, 1, "FP8-inline-bcast");
    // Staged device-pointer path (> 64 pairs: 4 * 20 = 80 pairs)
    run_cuda_override_case(gguf_path, w_l0, n_expert, d_out, d_in,
                           LLAMA_DYNAEXQ_DTYPE_FP8_E4M3, 4, 20, 4, "FP8-staged-80");
    // F16 inline + staged
    run_cuda_override_case(gguf_path, w_l0, n_expert, d_out, d_in,
                           LLAMA_DYNAEXQ_DTYPE_F16, 4, 2, 4, "F16-inline");
    run_cuda_override_case(gguf_path, w_l0, n_expert, d_out, d_in,
                           LLAMA_DYNAEXQ_DTYPE_F16, 4, 20, 1, "F16-staged-bcast");

    ggml_cuda_dynaexq_workspace_free();
}
#endif

} // namespace

int main() {
    std::printf("=== DynaExq End-to-End GGUF + CPU/CUDA Override Test Suite ===\n");

    constexpr int32_t n_expert = 16;
    constexpr int32_t d_out    = 64;
    constexpr int32_t d_in     = 128; // divisible by QK8_0 (32) and 4

    const std::vector<float> w_l0 = make_synthetic_experts(n_expert, d_out, d_in, 1001u);
    const std::vector<float> w_l1 = make_synthetic_experts(n_expert, d_out, d_in, 2002u);

    const auto stamp = (long long) std::chrono::steady_clock::now().time_since_epoch().count();
    const auto tmp_path = std::filesystem::temp_directory_path() /
                          ("test-dynaexq-e2e-donor-" + std::to_string(stamp) + ".gguf");
    temp_file_guard tmp_gguf{ tmp_path.string() };
    CHECK(write_donor_gguf(tmp_gguf.path, w_l0, w_l1, n_expert, d_out, d_in),
          "failed to write temporary donor GGUF at %s", tmp_gguf.path.c_str());

    if (g_failures == 0) {
        test_1_donor_gguf_and_cpu_override(tmp_gguf.path, w_l0, w_l1, n_expert, d_out, d_in);
        test_2_multiproj_f16_ggml_cpu_and_eviction();
#if TEST_DYNAEXQ_CUDA
        test_3_cuda_override_e2e(tmp_gguf.path, w_l0, n_expert, d_out, d_in);
#else
        std::printf("[T3] SKIP (built without GGML_USE_CUDA)\n");
#endif
    }

    if (g_failures == 0) {
        std::printf("=== ALL DYNAEXQ E2E TESTS PASSED ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== DYNAEXQ E2E TESTS FAILED (%d failures) ===\n", g_failures);
    return 1;
}
