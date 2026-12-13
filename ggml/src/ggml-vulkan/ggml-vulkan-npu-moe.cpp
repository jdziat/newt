// NPU-assisted MoE expert execution for Vulkan hybrid GPU+NPU inference.
// Splits MoE expert FFN matmuls between GPU (Vulkan) and NPU (XRT),
// running concurrently for throughput improvement on AMD Strix Halo UMA.

#include "ggml-vulkan-npu-moe.h"

#ifdef GGML_VK_NPU_HYBRID

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef __x86_64__
#include <immintrin.h>
#endif

#include "ggml.h"

#ifdef NPU_TILE_GEN_HAS_XRT
#include "npu_tile_gen/codegen/xclbin_builder.hpp"
#include "npu_tile_gen/xclbin/xrt_runner.hpp"
#endif

#define NPU_MOE_LOG(fmt, ...) fprintf(stderr, "NPU-MoE: " fmt "\n", ##__VA_ARGS__)

// ---------------------------------------------------------------------------
// SIMD-optimized quantization helpers
// ---------------------------------------------------------------------------

static float compute_absmax(const float * data, int64_t n) {
#ifdef __AVX2__
    __m256 vmax = _mm256_setzero_ps();
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(data + i);
        v = _mm256_andnot_ps(sign_mask, v);  // fabs
        vmax = _mm256_max_ps(vmax, v);
    }
    // Horizontal max of 8 lanes
    __m128 hi = _mm256_extractf128_ps(vmax, 1);
    __m128 lo = _mm256_castps256_ps128(vmax);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_shuffle_ps(m, m, _MM_SHUFFLE(1,0,3,2)));
    m = _mm_max_ps(m, _mm_shuffle_ps(m, m, _MM_SHUFFLE(0,1,0,1)));
    float amax = _mm_cvtss_f32(m);
    // Scalar tail
    for (; i < n; i++) {
        float v = std::abs(data[i]);
        if (v > amax) amax = v;
    }
    return amax;
#else
    float amax = 0.0f;
    for (int64_t i = 0; i < n; i++) {
        float v = std::abs(data[i]);
        if (v > amax) amax = v;
    }
    return amax;
#endif
}

// Quantize float array to int8 with per-tensor scaling.
// inv_scale = 127.0f / absmax. Output clamped to [-127, 127].
static void quantize_f32_to_i8(const float * src, int8_t * dst, int64_t n, float inv_scale) {
#ifdef __AVX2__
    const __m256 v_scale = _mm256_set1_ps(inv_scale);
    const __m256 v_min = _mm256_set1_ps(-127.0f);
    const __m256 v_max = _mm256_set1_ps(127.0f);
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        // Process 32 floats -> 32 int8s per iteration
        __m256 f0 = _mm256_mul_ps(_mm256_loadu_ps(src + i +  0), v_scale);
        __m256 f1 = _mm256_mul_ps(_mm256_loadu_ps(src + i +  8), v_scale);
        __m256 f2 = _mm256_mul_ps(_mm256_loadu_ps(src + i + 16), v_scale);
        __m256 f3 = _mm256_mul_ps(_mm256_loadu_ps(src + i + 24), v_scale);

        // Clamp to [-127, 127]
        f0 = _mm256_min_ps(_mm256_max_ps(f0, v_min), v_max);
        f1 = _mm256_min_ps(_mm256_max_ps(f1, v_min), v_max);
        f2 = _mm256_min_ps(_mm256_max_ps(f2, v_min), v_max);
        f3 = _mm256_min_ps(_mm256_max_ps(f3, v_min), v_max);

        // Convert to int32 (rounds to nearest by default in AVX)
        __m256i i0 = _mm256_cvtps_epi32(f0);
        __m256i i1 = _mm256_cvtps_epi32(f1);
        __m256i i2 = _mm256_cvtps_epi32(f2);
        __m256i i3 = _mm256_cvtps_epi32(f3);

        // Pack int32 -> int16 -> int8 (with saturation)
        __m256i packed01 = _mm256_packs_epi32(i0, i1);  // 16-bit
        __m256i packed23 = _mm256_packs_epi32(i2, i3);
        __m256i packed = _mm256_packs_epi16(packed01, packed23);  // 8-bit

        // AVX2 packs interleaves lanes: fix with permute
        packed = _mm256_permutevar8x32_epi32(packed,
            _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));

        _mm256_storeu_si256((__m256i*)(dst + i), packed);
    }
    // Scalar tail
    for (; i < n; i++) {
        float v = src[i] * inv_scale;
        v = std::max(-127.0f, std::min(127.0f, v));
        dst[i] = (int8_t)lrintf(v);
    }
#else
    for (int64_t i = 0; i < n; i++) {
        float v = src[i] * inv_scale;
        v = std::max(-127.0f, std::min(127.0f, v));
        dst[i] = (int8_t)lrintf(v);
    }
#endif
}

// Pad M to a valid 8-column NPU dimension.
// Minimum: m * n_aie_rows = 64 * 4 = 256 (one round per column).
// Must be multiple of 256 for 8-column mode.
static int64_t pad_m_for_npu(int64_t M) {
    constexpr int64_t min_m = 256;  // 64 tiles × 4 rows
    if (M <= min_m) return min_m;
    return ((M + min_m - 1) / min_m) * min_m;
}

// Pad N to a valid 8-column NPU dimension (multiple of 512).
static int64_t pad_n_for_npu(int64_t N) {
    return ((N + 511) / 512) * 512;
}

// Check if expert dimensions (K, N) can feasibly run on NPU.
// Requirements for 8-col: K >= 2048 and K divisible by 64.
// N can be padded to nearest 512 multiple.
static bool npu_dims_feasible(int64_t K, int64_t N) {
    if (K < 2048 || K % 64 != 0) return false;
    int64_t N_padded = pad_n_for_npu(N);
    // Check that padded N is not too wasteful (< 2x original)
    if (N_padded > 2 * N) return false;
    // Must have embedded ELF for this K/N combination
    // Supported: N_padded=1024 with K=2048 (exact) or K>=4096 (patchable)
    //            N_padded=4096 with K>=4096 (patchable)
    if (N_padded == 1024 && K >= 2048) return true;
    if (N_padded == 4096 && K >= 4096) return true;
    return false;
}

static std::string make_dim_key(int64_t M, int64_t K, int64_t N, int n_cols) {
    return std::to_string(M) + "x" + std::to_string(K) + "x" + std::to_string(N) +
           "_" + std::to_string(n_cols) + "c";
}

// ---------------------------------------------------------------------------
// Internal types
// ---------------------------------------------------------------------------

struct npu_moe_expert_cache {
    std::vector<int8_t> weights_i8;  // [N, K] row-major (N rows of K elements)
    float scale;
    int64_t K, N;
};

struct npu_moe_xclbin_entry {
    std::string path;
    std::vector<uint32_t> npu_instructions;
    int64_t padded_M, K, N;
};

struct npu_moe_context {
    float npu_fraction = 0.0f;
    bool calibrated = false;
    uint32_t min_npu_batch = 32;  // minimum total tokens for NPU to be worth it

    // INT8 weight cache: expert_id -> cached INT8 weights
    std::unordered_map<uint32_t, npu_moe_expert_cache> weight_cache;

    // XCLBIN cache: "MxKxN" -> XCLBIN entry (NPU instructions, dims)
    std::unordered_map<std::string, npu_moe_xclbin_entry> xclbin_cache;
    std::string cache_dir;

#ifdef NPU_TILE_GEN_HAS_XRT
    // Pool-based runner management: "MxKxN" -> pool of N runners.
    // Each pool shares the same XCLBIN but each runner has its own hw_context,
    // enabling concurrent expert execution on the NPU.
    struct pool_entry {
        std::unique_ptr<npu_tile_gen::xclbin::XrtRunnerPool> pool;
        std::string xclbin_path;
    };
    std::unordered_map<std::string, pool_entry> pool_cache;
    int device_id = 0;
    int n_concurrent = 2;  // env: NPU_MOE_CONCURRENT (default 2, max 4)

    // Per-worker buffers (avoids sharing during concurrent dispatch).
    // Index = AcquiredRunner::index from pool.
    struct worker_buffers {
        std::vector<int8_t>  work_a_i8;
        std::vector<float>   work_f32;
        std::vector<uint8_t> work_output;
    };
    std::vector<worker_buffers> per_worker_bufs;
#endif

    std::mutex init_mutex;  // Protects pool creation ONLY (not held during compute)
};

struct npu_moe_async_handle {
    std::thread worker;
};

// ---------------------------------------------------------------------------
// XCLBIN management
// ---------------------------------------------------------------------------

#ifdef NPU_TILE_GEN_HAS_XRT

// Build XCLBIN for given padded dimensions if not already cached.
// Returns the XCLBIN path and caches NPU instructions.
// Thread-safe: takes init_mutex internally.
static std::string ensure_xclbin_built(npu_moe_context * ctx, int64_t padded_m, int64_t K, int64_t N) {
    // Use 4-col when concurrent >= 2 to enable spatial sharing on the 8-column NPU.
    // Two 4-col contexts can run simultaneously (cols 0-3 + cols 4-7) without switching.
    int n_cols = (ctx->n_concurrent >= 2) ? 4 : 8;
    std::string key = make_dim_key(padded_m, K, N, n_cols);
    std::string xclbin_path = ctx->cache_dir + "/moe_" + key + ".xclbin";

    // Fast path: already have instructions cached
    if (ctx->xclbin_cache.count(key) && std::filesystem::exists(xclbin_path)) {
        return xclbin_path;
    }

    // Build XCLBIN (may already exist on disk from previous session)
    bool xclbin_on_disk = std::filesystem::exists(xclbin_path);

    if (!xclbin_on_disk || ctx->xclbin_cache.find(key) == ctx->xclbin_cache.end()) {
        NPU_MOE_LOG("%s XCLBIN for %s...", xclbin_on_disk ? "rebuilding" : "building", key.c_str());

        npu_tile_gen::codegen::XclbinBuilder builder;
        npu_tile_gen::codegen::XclbinBuildConfig build_config;
        build_config.M = static_cast<int>(padded_m);
        build_config.K = static_cast<int>(K);
        build_config.N = static_cast<int>(N);
        build_config.m = 64;
        build_config.k = 64;
        build_config.n = 64;
        build_config.n_aie_cols = n_cols;

        auto result = builder.build(build_config);
        if (!result) {
            NPU_MOE_LOG("XCLBIN build failed for %s: %s", key.c_str(), result.error().c_str());
            return "";
        }

        if (!xclbin_on_disk) {
            std::ofstream out(xclbin_path, std::ios::binary);
            if (!out) {
                NPU_MOE_LOG("failed to write XCLBIN to %s", xclbin_path.c_str());
                return "";
            }
            out.write(reinterpret_cast<const char*>(result->xclbin.data()), result->xclbin.size());
            NPU_MOE_LOG("built XCLBIN %s (%zu bytes)", key.c_str(), result->xclbin.size());
        }

        npu_moe_xclbin_entry entry;
        entry.path = xclbin_path;
        entry.npu_instructions = std::move(result->npu_instructions);
        entry.padded_M = padded_m;
        entry.K = K;
        entry.N = N;
        ctx->xclbin_cache[key] = std::move(entry);
    }

    return xclbin_path;
}

// Ensure runner pool exists for given padded dimensions.
// Creates pool_size runners, each with its own hw_context.
// Thread-safe: takes init_mutex internally when creating new pools.
static bool ensure_pool_loaded(npu_moe_context * ctx, int64_t padded_m, int64_t K, int64_t N) {
    int n_cols = (ctx->n_concurrent >= 2) ? 4 : 8;
    std::string key = make_dim_key(padded_m, K, N, n_cols);

    // Fast path: pool already exists
    if (ctx->pool_cache.count(key)) return true;

    std::lock_guard<std::mutex> lock(ctx->init_mutex);
    if (ctx->pool_cache.count(key)) return true;  // double-check after lock

    // Build XCLBIN
    std::string xclbin_path = ensure_xclbin_built(ctx, padded_m, K, N);
    if (xclbin_path.empty()) return false;

    // Create runner pool
    auto pool = std::make_unique<npu_tile_gen::xclbin::XrtRunnerPool>();
    npu_tile_gen::xclbin::XrtRunnerPool::PoolConfig pc;
    pc.pool_size = ctx->n_concurrent;
    pc.device_id = ctx->device_id;

    auto init_r = pool->init(pc, xclbin_path);
    if (!init_r) {
        NPU_MOE_LOG("pool init failed for %s: %s", key.c_str(), init_r.error().message.c_str());
        return false;
    }

    npu_moe_context::pool_entry pe;
    pe.pool = std::move(pool);
    pe.xclbin_path = xclbin_path;
    ctx->pool_cache[key] = std::move(pe);

    // Ensure per-worker buffers exist
    if (ctx->per_worker_bufs.size() < static_cast<size_t>(ctx->n_concurrent)) {
        ctx->per_worker_bufs.resize(ctx->n_concurrent);
    }

    NPU_MOE_LOG("created pool for %s (%d runners, total pools: %zu)",
                key.c_str(), ctx->n_concurrent, ctx->pool_cache.size());
    return true;
}

#endif // NPU_TILE_GEN_HAS_XRT

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

npu_moe_context * npu_moe_init() {
    if (!getenv("GGML_VK_NPU_HYBRID")) {
        return nullptr;
    }

#ifdef NPU_TILE_GEN_HAS_XRT
    if (!npu_tile_gen::xclbin::is_xrt_available()) {
        NPU_MOE_LOG("XRT hardware not available");
        return nullptr;
    }

    auto * ctx = new npu_moe_context();

    // Cache directory for generated XCLBINs
    const char * cache_env = getenv("NPU_MOE_CACHE_DIR");
    ctx->cache_dir = cache_env ? cache_env : "/tmp/npu-moe-cache";
    std::filesystem::create_directories(ctx->cache_dir);

    // Read concurrent runner count from environment
    const char * concurrent_env = getenv("NPU_MOE_CONCURRENT");
    if (concurrent_env) {
        int n = atoi(concurrent_env);
        if (n >= 1 && n <= 4) {
            ctx->n_concurrent = n;
        }
    }

    // Pools are created lazily per dimension in ensure_pool_loaded.
    NPU_MOE_LOG("initialized (GGML_VK_NPU_HYBRID=1, concurrent=%d)", ctx->n_concurrent);
    return ctx;
#else
    NPU_MOE_LOG("compiled without XRT support (NPU_TILE_GEN_HAS_XRT not defined)");
    return nullptr;
#endif
}

void npu_moe_free(npu_moe_context * ctx) {
    delete ctx;
}

bool npu_moe_enabled(const npu_moe_context * ctx) {
    return ctx != nullptr && ctx->calibrated && ctx->npu_fraction > 0.05f;
}

float npu_moe_calibrate(npu_moe_context * ctx, int64_t K, int64_t N) {
    if (!ctx) return 0.0f;

#ifdef NPU_TILE_GEN_HAS_XRT
    if (ctx->calibrated) return ctx->npu_fraction;

    // Calibration may already run concurrently. ensure_pool_loaded() takes
    // init_mutex itself (and re-checks the cache under it), so do not hold the
    // mutex here: locking it here and again inside ensure_pool_loaded would
    // self-deadlock on the non-recursive std::mutex.
    {
        std::lock_guard<std::mutex> lock(ctx->init_mutex);
        if (ctx->calibrated) return ctx->npu_fraction;  // double-check after lock
    }

    const int64_t padded_m = pad_m_for_npu(256);  // typical expert batch size
    const int64_t N_padded = pad_n_for_npu(N);

    NPU_MOE_LOG("calibrating for expert dims K=%ld N=%ld (N_padded=%ld, M=%ld padded, concurrent=%d)...",
                (long)K, (long)N, (long)N_padded, (long)padded_m, ctx->n_concurrent);

    // Build XCLBIN and create runner pool
    if (!ensure_pool_loaded(ctx, padded_m, K, N_padded)) {
        NPU_MOE_LOG("calibration failed (pool creation error), disabling NPU");
        ctx->npu_fraction = 0.0f;
        ctx->calibrated = true;
        return 0.0f;
    }

    // Prepare benchmark buffers
    const size_t a_bytes = padded_m * K;
    const size_t b_bytes = K * N_padded;
    const size_t c_bytes = padded_m * N_padded * sizeof(int32_t);

    std::vector<int8_t>  bench_a(a_bytes, 1);
    std::vector<int8_t>  bench_b(b_bytes, 1);
    std::vector<uint8_t> bench_c(c_bytes, 0);

    int n_cols = (ctx->n_concurrent >= 2) ? 4 : 8;
    std::string key = make_dim_key(padded_m, K, N_padded, n_cols);
    auto & xclbin_entry = ctx->xclbin_cache[key];
    auto & pe = ctx->pool_cache[key];

    npu_tile_gen::xclbin::RunConfig rc;
    rc.instructions = xclbin_entry.npu_instructions;
    rc.input2_arg = 4;
    rc.output_arg = 5;
    rc.max_buffer_arg = 7;
    rc.timeout_ms = 30000;

    auto a_span = std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(bench_a.data()), a_bytes);
    auto b_span = std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(bench_b.data()), b_bytes);
    auto c_span = std::span<uint8_t>(bench_c.data(), c_bytes);

    // Acquire a runner for calibration
    auto acq = pe.pool->acquire();

    // Warmup (3 iterations)
    for (int i = 0; i < 3; i++) {
        auto r = acq.runner->run(a_span, b_span, c_span, rc);
        if (!r) {
            NPU_MOE_LOG("calibration warmup failed: %s", r.error().message.c_str());
            pe.pool->release(acq.index);
            ctx->npu_fraction = 0.0f;
            ctx->calibrated = true;
            return 0.0f;
        }
    }

    // Timed (5 iterations)
    const int n_timed = 5;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < n_timed; i++) {
        acq.runner->run(a_span, b_span, c_span, rc);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    pe.pool->release(acq.index);

    double npu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / n_timed;
    double npu_gops = (2.0 * padded_m * K * N) / (npu_ms * 1e6);

    // For n_concurrent >= 2 we build 4-col XCLBINs (half the columns).
    // Calibrated npu_gops is measured on a single 4-col runner.
    // In-process concurrent scaling is limited (~0.53× per runner due to
    // hw_context serialization). Use conservative factor of 1.0 for now.
    // Multi-process dispatch could achieve 1.55× but requires IPC.
    double effective_npu_gops = npu_gops;

    // Estimate GPU throughput
    double gpu_gops = 15000.0;  // 15 TOPS default
    const char * gpu_env = getenv("NPU_MOE_GPU_GOPS");
    if (gpu_env) {
        gpu_gops = atof(gpu_env);
    }

    ctx->npu_fraction = static_cast<float>(effective_npu_gops / (effective_npu_gops + gpu_gops));

    // Validate range
    if (ctx->npu_fraction < 0.05f) {
        NPU_MOE_LOG("NPU too slow (%.1f GOPS single, %.1f effective, fraction=%.3f), disabling",
                    npu_gops, effective_npu_gops, ctx->npu_fraction);
        ctx->npu_fraction = 0.0f;
    } else if (ctx->npu_fraction > 0.50f) {
        ctx->npu_fraction = 0.50f;  // Cap at 50%
    }

    ctx->calibrated = true;
    NPU_MOE_LOG("calibrated: NPU=%.1f GOPS (single), %.1f GOPS (effective, %dx concurrent), "
                "GPU=%.1f GOPS (est), fraction=%.2f",
                npu_gops, effective_npu_gops, ctx->n_concurrent, gpu_gops, ctx->npu_fraction);

    return ctx->npu_fraction;
#else
    (void)K; (void)N;
    return 0.0f;
#endif
}

bool npu_moe_expert_cached(const npu_moe_context * ctx, uint32_t expert_id) {
    if (!ctx) return false;
    return ctx->weight_cache.contains(expert_id);
}

bool npu_moe_dims_feasible(int64_t K, int64_t N) {
    return npu_dims_feasible(K, N);
}

void npu_moe_cache_expert_weights(npu_moe_context * ctx,
    uint32_t expert_id, const void * weight_data, int64_t K, int64_t N,
    int ggml_type) {

    if (!ctx) return;
    if (ctx->weight_cache.contains(expert_id)) return;  // already cached

    const enum ggml_type type = static_cast<enum ggml_type>(ggml_type);
    const auto * type_traits = ggml_get_type_traits(type);

    // Check feasibility
    if (!npu_dims_feasible(K, N)) {
        NPU_MOE_LOG("expert %u dims K=%ld N=%ld not feasible for NPU, skipping",
                     expert_id, (long)K, (long)N);
        return;
    }

    int64_t N_padded = pad_n_for_npu(N);

    // Dequantize to F32
    std::vector<float> f32(N * K);

    if (type == GGML_TYPE_F32) {
        memcpy(f32.data(), weight_data, N * K * sizeof(float));
    } else {
        ggml_to_float_t to_float = type_traits->to_float;
        if (!to_float) {
            NPU_MOE_LOG("unsupported type %d for expert %u (no to_float)", ggml_type, expert_id);
            return;
        }
        // Row stride for quantized types
        int64_t row_bytes = ggml_row_size(type, K);
        for (int64_t row = 0; row < N; row++) {
            const void * src = (const char *)weight_data + row * row_bytes;
            to_float(src, f32.data() + row * K, K);
        }
    }

    // Quantize F32 -> INT8 (per-tensor absmax scaling), with N-padding
    npu_moe_expert_cache entry;
    entry.K = K;
    entry.N = N;         // Store actual N for output extraction
    entry.weights_i8.resize(N_padded * K, 0);  // Zero-init for padding

    float absmax = compute_absmax(f32.data(), N * K);
    entry.scale = absmax / 127.0f;

    if (entry.scale > 0.0f) {
        float inv_scale = 1.0f / entry.scale;
        quantize_f32_to_i8(f32.data(), entry.weights_i8.data(), N * K, inv_scale);
        // Rows N..N_padded-1 are already zero from resize
    }

    ctx->weight_cache[expert_id] = std::move(entry);

    // Log periodically, not every expert
    size_t cached_count = ctx->weight_cache.size();
    if (cached_count == 1 || cached_count % 32 == 0) {
        NPU_MOE_LOG("cached %zu experts (K=%ld N=%ld padded %ld)",
                    cached_count, (long)K, (long)N, (long)N_padded);
    }
}

npu_moe_partition npu_moe_partition_experts(npu_moe_context * ctx,
    const uint32_t * expert_offsets, uint32_t n_experts,
    uint32_t total_tokens) {

    npu_moe_partition result;

    // Collect all active experts
    for (uint32_t i = 0; i < n_experts; i++) {
        uint32_t count = expert_offsets[i + 1] - expert_offsets[i];
        if (count > 0) {
            result.gpu_experts.push_back(i);
        }
    }

    // If NPU disabled or batch too small, all go to GPU
    if (!ctx || !npu_moe_enabled(ctx) || total_tokens < ctx->min_npu_batch) {
        return result;
    }

    // Sort active experts by token count (descending) for greedy bin-pack
    struct expert_info {
        uint32_t id;
        uint32_t tokens;
    };
    std::vector<expert_info> active;
    active.reserve(result.gpu_experts.size());
    for (uint32_t id : result.gpu_experts) {
        uint32_t count = expert_offsets[id + 1] - expert_offsets[id];
        active.push_back({id, count});
    }
    std::sort(active.begin(), active.end(),
              [](const expert_info& a, const expert_info& b) { return a.tokens > b.tokens; });

    // Greedy assignment: fill NPU until we reach target fraction
    uint32_t npu_target = static_cast<uint32_t>(total_tokens * ctx->npu_fraction);
    uint32_t npu_total = 0;

    result.gpu_experts.clear();
    result.npu_experts.clear();

    for (const auto& e : active) {
        if (npu_total < npu_target) {
            result.npu_experts.push_back(e.id);
            npu_total += e.tokens;
        } else {
            result.gpu_experts.push_back(e.id);
        }
    }

    return result;
}

npu_moe_async_handle * npu_moe_launch_experts(npu_moe_context * ctx,
    const std::vector<uint32_t> & npu_experts,
    const uint32_t * expert_offsets,
    const float * src1_host,
    int64_t src1_row_stride,
    const uint32_t * sorted_token_ids,
    int64_t K, int64_t N_out,
    float * sorted_output) {

    if (!ctx || npu_experts.empty()) return nullptr;

#ifdef NPU_TILE_GEN_HAS_XRT
    auto * handle = new npu_moe_async_handle();

    // Copy data we need (expert_offsets and sorted_token_ids are stack/caller-owned)
    std::vector<uint32_t> experts_copy = npu_experts;
    std::vector<uint32_t> offsets_copy;
    uint32_t max_end = 0;
    {
        uint32_t max_id = 0;
        for (uint32_t id : npu_experts) {
            if (id > max_id) max_id = id;
        }
        offsets_copy.assign(expert_offsets, expert_offsets + max_id + 2);
        max_end = offsets_copy[max_id + 1];
    }
    // Copy sorted_token_ids for the range we need
    std::vector<uint32_t> token_ids_copy(sorted_token_ids, sorted_token_ids + max_end);

    // NPU expert execution lambda — dispatches experts concurrently via runner pool
    auto npu_work = [ctx, experts_copy, offsets_copy, token_ids_copy,
                     src1_host, src1_row_stride, K, N_out, sorted_output]() {

        static int dispatch_count = 0;
        static double total_quant_ms = 0, total_run_ms = 0, total_dequant_ms = 0;

        int64_t N_padded = pad_n_for_npu(N_out);

        // Find max M across experts to determine pool key
        int64_t max_padded_m = 0;
        for (uint32_t expert_id : experts_copy) {
            uint32_t start_off = offsets_copy[expert_id];
            uint32_t end_off   = offsets_copy[expert_id + 1];
            uint32_t M = end_off - start_off;
            if (M == 0) continue;
            int64_t pm = pad_m_for_npu(M);
            if (pm > max_padded_m) max_padded_m = pm;
        }
        if (max_padded_m == 0) return;

        // Ensure pool exists for these dimensions
        if (!ensure_pool_loaded(ctx, max_padded_m, K, N_padded)) {
            NPU_MOE_LOG("pool unavailable for %ldx%ldx%ld, zeroing output",
                        (long)max_padded_m, (long)K, (long)N_padded);
            for (uint32_t expert_id : experts_copy) {
                uint32_t s = offsets_copy[expert_id];
                uint32_t e = offsets_copy[expert_id + 1];
                if (e > s) memset(sorted_output + (size_t)s * N_out, 0, (size_t)(e - s) * N_out * sizeof(float));
            }
            return;
        }

        int n_cols = (ctx->n_concurrent >= 2) ? 4 : 8;
        std::string dim_key = make_dim_key(max_padded_m, K, N_padded, n_cols);
        auto & pe = ctx->pool_cache[dim_key];
        auto & xclbin_entry = ctx->xclbin_cache[dim_key];

        // Expert worker function — each thread acquires its own runner + buffers
        auto run_expert = [&](uint32_t expert_id) {
            uint32_t start_off = offsets_copy[expert_id];
            uint32_t end_off   = offsets_copy[expert_id + 1];
            uint32_t M = end_off - start_off;
            if (M == 0) return;

            // Look up cached INT8 weights
            auto wit = ctx->weight_cache.find(expert_id);
            if (wit == ctx->weight_cache.end()) {
                NPU_MOE_LOG("expert %u weights not cached, skipping", expert_id);
                memset(sorted_output + (size_t)start_off * N_out, 0, (size_t)M * N_out * sizeof(float));
                return;
            }
            const npu_moe_expert_cache & cached = wit->second;

            // Acquire runner from pool (blocks if all busy)
            auto acq = pe.pool->acquire();
            auto & bufs = ctx->per_worker_bufs[acq.index];

            int64_t padded_m = pad_m_for_npu(M);

            // Gather activations directly from src1 (unsorted) using sorted_token_ids
            auto t_quant0 = std::chrono::high_resolution_clock::now();
            int64_t act_count = (int64_t)M * K;
            size_t a_elems = padded_m * K;
            bufs.work_f32.resize(act_count);
            for (uint32_t t = 0; t < M; t++) {
                uint32_t enc = token_ids_copy[start_off + t];
                uint32_t row = enc >> 16;  // token index in src1
                memcpy(bufs.work_f32.data() + (size_t)t * K,
                       src1_host + (size_t)row * src1_row_stride,
                       K * sizeof(float));
            }
            bufs.work_a_i8.resize(a_elems);

            float scale_a = compute_absmax(bufs.work_f32.data(), act_count) / 127.0f;
            float output_scale = scale_a * cached.scale;

            if (scale_a > 0.0f) {
                float inv_scale = 1.0f / scale_a;
                quantize_f32_to_i8(bufs.work_f32.data(), bufs.work_a_i8.data(), act_count, inv_scale);
                if (padded_m > (int64_t)M) {
                    memset(bufs.work_a_i8.data() + (size_t)M * K, 0,
                           (size_t)(padded_m - M) * K);
                }
            } else {
                memset(bufs.work_a_i8.data(), 0, a_elems);
            }
            auto t_quant1 = std::chrono::high_resolution_clock::now();
            total_quant_ms += std::chrono::duration<double, std::milli>(t_quant1 - t_quant0).count();

            // Run NPU matmul
            size_t a_bytes = a_elems;
            size_t b_bytes = (size_t)K * N_padded;
            size_t c_bytes = (size_t)padded_m * N_padded * sizeof(int32_t);
            bufs.work_output.resize(c_bytes);

            npu_tile_gen::xclbin::RunConfig rc;
            rc.instructions = xclbin_entry.npu_instructions;
            rc.input2_arg = 4;
            rc.output_arg = 5;
            rc.max_buffer_arg = 7;
            rc.timeout_ms = 30000;

            auto t_run0 = std::chrono::high_resolution_clock::now();
            auto run_result = acq.runner->run(
                std::span<const uint8_t>(
                    reinterpret_cast<const uint8_t*>(bufs.work_a_i8.data()), a_bytes),
                std::span<const uint8_t>(
                    reinterpret_cast<const uint8_t*>(cached.weights_i8.data()), b_bytes),
                std::span<uint8_t>(bufs.work_output.data(), c_bytes),
                rc);
            auto t_run1 = std::chrono::high_resolution_clock::now();
            total_run_ms += std::chrono::duration<double, std::milli>(t_run1 - t_run0).count();

            pe.pool->release(acq.index);

            if (!run_result) {
                NPU_MOE_LOG("expert %u matmul failed: %s",
                            expert_id, run_result.error().message.c_str());
                memset(sorted_output + (size_t)start_off * N_out, 0,
                       (size_t)M * N_out * sizeof(float));
                return;
            }

            // Dequantize INT32 -> F32, extract only N_out columns (skip padded)
            auto t_deq0 = std::chrono::high_resolution_clock::now();
            const int32_t * c_int32 = reinterpret_cast<const int32_t*>(bufs.work_output.data());
            float * out_ptr = sorted_output + (size_t)start_off * N_out;
            for (uint32_t row = 0; row < M; row++) {
                for (int64_t col = 0; col < N_out; col++) {
                    out_ptr[row * N_out + col] =
                        static_cast<float>(c_int32[row * N_padded + col]) * output_scale;
                }
            }
            auto t_deq1 = std::chrono::high_resolution_clock::now();
            total_dequant_ms += std::chrono::duration<double, std::milli>(t_deq1 - t_deq0).count();

            dispatch_count++;
            if (dispatch_count % 96 == 0) {
                NPU_MOE_LOG("timing (%d dispatches): quant=%.1f run=%.1f dequant=%.1f ms total",
                    dispatch_count, total_quant_ms, total_run_ms, total_dequant_ms);
            }
        };

        // Launch expert workers concurrently
        if (experts_copy.size() == 1 || ctx->n_concurrent <= 1) {
            // Single expert or single runner: run sequentially (no thread overhead)
            for (uint32_t expert_id : experts_copy) {
                run_expert(expert_id);
            }
        } else {
            // Multiple experts + multiple runners: dispatch concurrently
            std::vector<std::thread> workers;
            workers.reserve(experts_copy.size());
            for (uint32_t expert_id : experts_copy) {
                uint32_t s = offsets_copy[expert_id];
                uint32_t e = offsets_copy[expert_id + 1];
                if (e > s) {
                    workers.emplace_back(run_expert, expert_id);
                }
            }
            for (auto & t : workers) t.join();
        }
    };

    static bool sync_mode = getenv("NPU_MOE_SYNC") != nullptr;
    if (sync_mode) {
        // Synchronous: run on calling thread (no concurrency with GPU)
        npu_work();
    } else {
        // Async: run in background thread (concurrent with GPU command recording)
        handle->worker = std::thread(std::move(npu_work));
    }

    return handle;
#else
    (void)npu_experts; (void)expert_offsets;
    (void)src1_host; (void)src1_row_stride; (void)sorted_token_ids;
    (void)K; (void)N_out; (void)sorted_output;
    return nullptr;
#endif
}

void npu_moe_wait(npu_moe_async_handle * handle) {
    if (!handle) return;
    if (handle->worker.joinable()) {
        handle->worker.join();
    }
    delete handle;
}

#else // !GGML_VK_NPU_HYBRID — stubs

npu_moe_context * npu_moe_init() { return nullptr; }
void npu_moe_free(npu_moe_context *) {}
bool npu_moe_enabled(const npu_moe_context *) { return false; }
float npu_moe_calibrate(npu_moe_context *, int64_t, int64_t) { return 0.0f; }
bool npu_moe_expert_cached(const npu_moe_context *, uint32_t) { return false; }
bool npu_moe_dims_feasible(int64_t, int64_t) { return false; }
void npu_moe_cache_expert_weights(npu_moe_context *, uint32_t, const void *, int64_t, int64_t, int) {}
npu_moe_partition npu_moe_partition_experts(npu_moe_context *, const uint32_t *, uint32_t, uint32_t) { return {}; }
npu_moe_async_handle * npu_moe_launch_experts(npu_moe_context *,
    const std::vector<uint32_t> &, const uint32_t *, const float *, int64_t, const uint32_t *, int64_t, int64_t, float *) { return nullptr; }
void npu_moe_wait(npu_moe_async_handle *) {}

#endif // GGML_VK_NPU_HYBRID
