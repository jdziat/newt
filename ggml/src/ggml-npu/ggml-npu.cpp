#include "ggml-impl.h"
#include "ggml-npu.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <npu_tile_gen/xclbin/xrt_runner.hpp>
#include <npu_tile_gen/codegen/xclbin_builder.hpp>
#include <npu_tile_gen/codegen/kernel/whole_array_executor.hpp>

// ============================================================================
// XCLBIN configuration cache
// ============================================================================

struct npu_xclbin_config {
    std::vector<uint32_t> npu_instructions;
    std::string           xclbin_path;
    int64_t               M, K, N;  // Exact dimensions this XCLBIN handles
    std::unique_ptr<npu_tile_gen::xclbin::XrtRunner> runner;   // Primary runner
    std::unique_ptr<npu_tile_gen::xclbin::XrtRunner> runner2;  // Second runner for multi-context parallel exec
    const void *          last_weight_ptr  = nullptr;  // Track weight tensor loaded in runner's BO
    const void *          last_weight_ptr2 = nullptr;  // Track weight tensor loaded in runner2's BO
};

// Key for dimension lookup: "MxKxN"
static std::string make_dim_key(int64_t M, int64_t K, int64_t N) {
    return std::to_string(M) + "x" + std::to_string(K) + "x" + std::to_string(N);
}

// ============================================================================
// Cached quantized weights
// ============================================================================

struct npu_cached_weights {
    std::vector<int8_t> data;   // INT8 quantized weights
    float               scale;  // Per-tensor scale factor
    int64_t             N, K;   // Dimensions for validation
};

// ============================================================================
// Backend context
// ============================================================================

struct ggml_backend_npu_context {
    // Cache of loaded XCLBIN configurations indexed by dimension key
    // Each config has its own XrtRunner to avoid reload/context exhaustion
    std::unordered_map<std::string, npu_xclbin_config> xclbin_cache;

    // Currently active XCLBIN key
    std::string current_xclbin_key;

    // Set of available XCLBINs on disk (scanned once at init)
    std::unordered_map<std::string, std::string> available_xclbins;  // dim_key -> xclbin_path
    bool xclbins_scanned = false;

    // Cache directory
    std::string cache_dir;
    bool cache_dir_set = false;

    // Work buffers (resized as needed)
    std::vector<float>   work_src0_f32;
    std::vector<int8_t>  work_a_int8;
    std::vector<uint8_t> output_buf;

    // BF16 work buffers (for BF16 native path)
    std::vector<uint16_t> work_a_bf16;    // BF16 activations
    std::vector<uint16_t> work_b_bf16;    // BF16 weights (cached)
    std::vector<uint16_t> work_c_bf16;    // BF16 output
    const void *          work_b_bf16_key = nullptr;  // tensor currently in work_b_bf16

    // Multi-context work buffers (for parallel batch execution via runner2)
    std::vector<int8_t>  work_a_int8_2;
    std::vector<uint8_t> output_buf_2;

    // Cached quantized weights - keyed by tensor data pointer
    // Weights are static during inference, so we quantize once and reuse
    std::unordered_map<const void*, npu_cached_weights> weight_cache;
};

// ============================================================================
// Quantization helpers
// ============================================================================

static float compute_absmax(const float * data, size_t n) {
    float absmax = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float v = std::fabs(data[i]);
        if (v > absmax) { absmax = v; }
    }
    return absmax;
}

// ============================================================================
// Activation function helpers (for fused matmul+bias+activation)
// ============================================================================

static inline float npu_gelu_f32(float x) {
    // tanh approximation matching GGML CPU backend
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}

static inline float npu_silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

// Fused activation type codes used in graph_compute fusion detection
enum npu_fused_activation {
    NPU_ACT_NONE       = 0,
    NPU_ACT_GELU       = 1,
    NPU_ACT_SILU       = 2,
    NPU_ACT_GELU_QUICK = 3,
    NPU_ACT_RELU       = 4,
};

// ============================================================================
// BF16 conversion helpers
// ============================================================================

// BF16 (bfloat16) = upper 16 bits of IEEE 754 float32
static inline uint16_t float_to_bf16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

static inline float bf16_to_float(uint16_t bf16) {
    uint32_t bits = static_cast<uint32_t>(bf16) << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

// ============================================================================
// XCLBIN discovery and loading
// ============================================================================

static void ensure_cache_dir(ggml_backend_npu_context * ctx) {
    if (ctx->cache_dir_set) {
        return;
    }

    const char * env_cache = getenv("LLAMA_NPU_CACHE_DIR");
    if (env_cache && env_cache[0]) {
        ctx->cache_dir = env_cache;
    } else {
        const char * home = getenv("HOME");
        ctx->cache_dir = std::string(home ? home : "/tmp") + "/.cache/llama/npu";
    }
    ctx->cache_dir_set = true;
}

// Scan cache directory for available XCLBINs
static void scan_available_xclbins(ggml_backend_npu_context * ctx) {
    if (ctx->xclbins_scanned) {
        return;
    }

    namespace fs = std::filesystem;
    std::string search_dir = ctx->cache_dir + "/mlir-aie";

    if (!fs::exists(search_dir)) {
        ctx->xclbins_scanned = true;
        return;
    }

    for (const auto & entry : fs::directory_iterator(search_dir)) {
        const std::string name = entry.path().filename().string();
        // Format: i8_i32_MxKxN_mxkxn_Cc.xclbin
        if (name.starts_with("i8_i32_") && name.ends_with(".xclbin")) {
            // Extract MxKxN from filename
            size_t start = 7;  // After "i8_i32_"
            size_t end = name.find('_', start);
            if (end != std::string::npos) {
                std::string dim_key = name.substr(start, end - start);
                ctx->available_xclbins[dim_key] = entry.path().string();
            }
        }
    }

    ctx->xclbins_scanned = true;
    GGML_LOG_INFO("NPU: found %zu XCLBINs in cache\n", ctx->available_xclbins.size());
}

// Get tile size from environment variable (32 or 64, default 64)
// GGML_NPU_TILE_SIZE=64 (default) — required by all available NativeMatmulKernel ELFs
// GGML_NPU_TILE_SIZE=32 — currently no embedded ELFs, reserved for future use
static int get_npu_tile_size() {
    static int tile_size = -1;
    if (tile_size < 0) {
        const char * env = getenv("GGML_NPU_TILE_SIZE");
        if (env && env[0]) {
            tile_size = std::atoi(env);
            if (tile_size != 32 && tile_size != 64) {
                GGML_LOG_WARN("NPU: invalid GGML_NPU_TILE_SIZE=%d, using 64\n", tile_size);
                tile_size = 64;
            }
        } else {
            tile_size = 64;  // Default: matches available NativeMatmulKernel ELFs
        }
        GGML_LOG_INFO("NPU: using %dx%dx%d tiles\n", tile_size, tile_size, tile_size);
    }
    return tile_size;
}

// Supported M values for XCLBINs depend on tile size
// With tile_size and 4 rows per column, M must be divisible by tile_size*4
// Extended to 4096 for higher-resolution DiT inference (768x768, 1024x1024)
static constexpr int64_t NPU_M_VALUES_32[] = {128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096};
static constexpr int64_t NPU_M_VALUES_64[] = {256, 512, 768, 1024, 1536, 2048, 3072, 4096};

// Get the padded M value for a given actual M
// Returns 0 if no suitable XCLBIN size exists
static int64_t get_padded_m(int64_t actual_m) {
    int tile = get_npu_tile_size();
    if (tile == 64) {
        for (int64_t m : NPU_M_VALUES_64) {
            if (actual_m <= m) return m;
        }
    } else {
        for (int64_t m : NPU_M_VALUES_32) {
            if (actual_m <= m) return m;
        }
    }
    return 0;  // M too large
}

// Check if XCLBIN exists for given dimensions (with M padding)
static bool has_exact_xclbin(ggml_backend_npu_context * ctx, int64_t M, int64_t K, int64_t N) {
    if (!ctx->xclbins_scanned) {
        scan_available_xclbins(ctx);
    }
    int64_t padded_m = get_padded_m(M);
    if (padded_m == 0) return false;
    std::string key = make_dim_key(padded_m, K, N);
    return ctx->available_xclbins.count(key) > 0;
}

// BF16 ELF directory: set GGML_NPU_BF16_ELF_DIR to enable BF16 matmul
// Requires pre-compiled MLIR-AIE BF16 kernel ELFs
static std::string get_bf16_elf_dir() {
    const char * env = getenv("GGML_NPU_BF16_ELF_DIR");
    if (env && env[0]) {
        return std::string(env);
    }
    return "";
}

static bool is_bf16_available() {
    static int available = -1;
    if (available < 0) {
        std::string dir = get_bf16_elf_dir();
        available = (!dir.empty() && std::filesystem::exists(dir)) ? 1 : 0;
        if (available) {
            GGML_LOG_INFO("NPU: BF16 matmul enabled (ELF dir: %s)\n", dir.c_str());
        }
    }
    return available == 1;
}

// Multi-context mode: LLAMA_NPU_MULTI=1 enables dual XrtRunners
// for parallel execution of CFG cond/uncond batches
static bool is_multi_context_enabled() {
    static int enabled = -1;
    if (enabled < 0) {
        enabled = (getenv("LLAMA_NPU_MULTI") != nullptr) ? 1 : 0;
        if (enabled) {
            GGML_LOG_INFO("NPU: multi-context mode enabled (dual runners for parallel batch execution)\n");
        }
    }
    return enabled == 1;
}

// Mutex for thread-safe XCLBIN generation
static std::mutex xclbin_gen_mutex;

// Generate XCLBIN on demand using npu_tile_gen
static bool generate_xclbin_on_demand(ggml_backend_npu_context * ctx, int64_t padded_m, int64_t K, int64_t N) {
    std::lock_guard<std::mutex> lock(xclbin_gen_mutex);

    std::string key = make_dim_key(padded_m, K, N);

    // Double-check after acquiring lock
    if (ctx->available_xclbins.count(key) > 0) {
        return true;  // Another thread generated it
    }

    GGML_LOG_INFO("NPU: generating XCLBIN for %s on demand...\n", key.c_str());

    int tile = get_npu_tile_size();

    npu_tile_gen::codegen::XclbinBuilder builder;
    npu_tile_gen::codegen::XclbinBuildConfig build_config;
    build_config.M = static_cast<int>(padded_m);
    build_config.K = static_cast<int>(K);
    build_config.N = static_cast<int>(N);
    build_config.m = tile;
    build_config.k = tile;
    build_config.n = tile;
    build_config.n_aie_cols = 8;  // Use 8-column configuration

    auto result = builder.build(build_config);
    if (!result) {
        GGML_LOG_ERROR("NPU: XCLBIN generation failed for %s: %s\n", key.c_str(), result.error().c_str());
        return false;
    }

    // Save XCLBIN and instructions to cache directory
    namespace fs = std::filesystem;
    std::string cache_subdir = ctx->cache_dir + "/mlir-aie";
    fs::create_directories(cache_subdir);

    std::string tile_str = std::to_string(tile) + "x" + std::to_string(tile) + "x" + std::to_string(tile);
    std::string xclbin_name = "i8_i32_" + key + "_" + tile_str + "_8c.xclbin";
    std::string insts_name = "i8_i32_" + key + "_" + tile_str + "_8c.insts.bin";
    std::string xclbin_path = cache_subdir + "/" + xclbin_name;
    std::string insts_path = cache_subdir + "/" + insts_name;

    // Write XCLBIN
    std::ofstream xclbin_out(xclbin_path, std::ios::binary);
    if (!xclbin_out) {
        GGML_LOG_ERROR("NPU: failed to write XCLBIN to %s\n", xclbin_path.c_str());
        return false;
    }
    xclbin_out.write(reinterpret_cast<const char*>(result->xclbin.data()), result->xclbin.size());
    xclbin_out.close();

    // Write instructions
    std::ofstream insts_out(insts_path, std::ios::binary);
    if (!insts_out) {
        GGML_LOG_ERROR("NPU: failed to write instructions to %s\n", insts_path.c_str());
        return false;
    }
    insts_out.write(reinterpret_cast<const char*>(result->npu_instructions.data()),
                    result->npu_instructions.size() * sizeof(uint32_t));
    insts_out.close();

    // Add to available XCLBINs
    ctx->available_xclbins[key] = xclbin_path;

    GGML_LOG_INFO("NPU: generated XCLBIN %s (%zu bytes)\n", key.c_str(), result->xclbin.size());
    return true;
}

// Generate BF16 XCLBIN using WholeArrayExecutor (requires GGML_NPU_BF16_ELF_DIR)
static bool generate_bf16_xclbin_on_demand(ggml_backend_npu_context * ctx, int64_t padded_m, int64_t K, int64_t N) {
    std::lock_guard<std::mutex> lock(xclbin_gen_mutex);

    std::string key = "bf16_" + make_dim_key(padded_m, K, N);

    if (ctx->available_xclbins.count(key) > 0) {
        return true;
    }

    std::string elf_dir = get_bf16_elf_dir();
    if (elf_dir.empty()) {
        GGML_LOG_ERROR("NPU: BF16 ELF directory not set (GGML_NPU_BF16_ELF_DIR)\n");
        return false;
    }

    GGML_LOG_INFO("NPU: generating BF16 XCLBIN for %s on demand...\n", key.c_str());

    auto config = npu_tile_gen::codegen::WholeArrayConfig::make_bf16_bfp16(
        static_cast<int>(padded_m), static_cast<int>(K), static_cast<int>(N), 8);
    config.elf_dir = elf_dir;

    npu_tile_gen::codegen::WholeArrayExecutor executor;
    auto result = executor.build(config);
    if (!result) {
        GGML_LOG_ERROR("NPU: BF16 XCLBIN generation failed for %s: %s\n",
                      key.c_str(), result.error().message.c_str());
        return false;
    }

    namespace fs = std::filesystem;
    std::string cache_subdir = ctx->cache_dir + "/mlir-aie";
    fs::create_directories(cache_subdir);

    std::string xclbin_name = key + "_64x64x64_8c.xclbin";
    std::string insts_name  = key + "_64x64x64_8c.insts.bin";
    std::string xclbin_path = cache_subdir + "/" + xclbin_name;
    std::string insts_path  = cache_subdir + "/" + insts_name;

    std::ofstream xclbin_out(xclbin_path, std::ios::binary);
    if (!xclbin_out) {
        GGML_LOG_ERROR("NPU: failed to write BF16 XCLBIN to %s\n", xclbin_path.c_str());
        return false;
    }
    xclbin_out.write(reinterpret_cast<const char*>(result->xclbin.data()), result->xclbin.size());
    xclbin_out.close();

    std::ofstream insts_out(insts_path, std::ios::binary);
    if (!insts_out) {
        GGML_LOG_ERROR("NPU: failed to write BF16 instructions to %s\n", insts_path.c_str());
        return false;
    }
    insts_out.write(reinterpret_cast<const char*>(result->npu_instructions.data()),
                    result->npu_instructions.size() * sizeof(uint32_t));
    insts_out.close();

    ctx->available_xclbins[key] = xclbin_path;
    GGML_LOG_INFO("NPU: generated BF16 XCLBIN %s (%zu bytes)\n", key.c_str(), result->xclbin.size());
    return true;
}

// Get or create XCLBIN config with dedicated runner for specific dimensions
// M is the actual M dimension, which will be padded to match available XCLBINs
static npu_xclbin_config * get_xclbin_config(ggml_backend_npu_context * ctx, int64_t M, int64_t K, int64_t N) {
    int64_t padded_m = get_padded_m(M);
    if (padded_m == 0) {
        return nullptr;
    }
    std::string key = make_dim_key(padded_m, K, N);

    // Already cached in memory?
    auto cache_it = ctx->xclbin_cache.find(key);
    if (cache_it != ctx->xclbin_cache.end()) {
        ctx->current_xclbin_key = key;
        return &cache_it->second;
    }

    // Scan disk for available XCLBINs
    if (!ctx->xclbins_scanned) {
        scan_available_xclbins(ctx);
    }

    // Check if XCLBIN exists on disk
    auto avail_it = ctx->available_xclbins.find(key);
    if (avail_it == ctx->available_xclbins.end()) {
        // Generate XCLBIN on demand
        if (!generate_xclbin_on_demand(ctx, padded_m, K, N)) {
            return nullptr;
        }
        avail_it = ctx->available_xclbins.find(key);
        if (avail_it == ctx->available_xclbins.end()) {
            GGML_LOG_ERROR("NPU: XCLBIN generation succeeded but not found in cache\n");
            return nullptr;
        }
    }

    const std::string & xclbin_path = avail_it->second;

    // Derive instructions path from XCLBIN path
    std::string stem = xclbin_path.substr(0, xclbin_path.size() - 7);  // Remove ".xclbin"
    std::string insts_path = stem + ".insts.bin";

    namespace fs = std::filesystem;
    if (!fs::exists(insts_path)) {
        GGML_LOG_ERROR("NPU: instructions file not found: %s\n", insts_path.c_str());
        return nullptr;
    }

    // Load instructions
    std::ifstream insts_file(insts_path, std::ios::binary | std::ios::ate);
    if (!insts_file) {
        GGML_LOG_ERROR("NPU: failed to open instructions file: %s\n", insts_path.c_str());
        return nullptr;
    }

    size_t file_size = insts_file.tellg();
    insts_file.seekg(0);

    if (file_size % 4 != 0) {
        GGML_LOG_ERROR("NPU: instructions file size not multiple of 4\n");
        return nullptr;
    }

    npu_xclbin_config config;
    config.npu_instructions.resize(file_size / 4);
    insts_file.read(reinterpret_cast<char *>(config.npu_instructions.data()), file_size);
    config.xclbin_path = xclbin_path;
    config.M = M;
    config.K = K;
    config.N = N;

    // Create dedicated runner for this XCLBIN
    config.runner = std::make_unique<npu_tile_gen::xclbin::XrtRunner>();

    auto init_result = config.runner->init(0);
    if (!init_result) {
        GGML_LOG_ERROR("NPU: runner init failed for %s: %s\n",
                      key.c_str(), init_result.error().message.c_str());
        return nullptr;
    }

    auto load_result = config.runner->load_xclbin(xclbin_path);
    if (!load_result) {
        GGML_LOG_ERROR("NPU: XCLBIN load failed for %s: %s\n",
                      key.c_str(), load_result.error().message.c_str());
        return nullptr;
    }

    GGML_LOG_INFO("NPU: loaded XCLBIN %s\n", key.c_str());

    // Create second runner for multi-context parallel execution
    if (is_multi_context_enabled()) {
        config.runner2 = std::make_unique<npu_tile_gen::xclbin::XrtRunner>();
        auto init2 = config.runner2->init(0);
        if (init2) {
            auto load2 = config.runner2->load_xclbin(xclbin_path);
            if (load2) {
                GGML_LOG_INFO("NPU: loaded second runner for %s (multi-context)\n", key.c_str());
            } else {
                GGML_LOG_WARN("NPU: second runner XCLBIN load failed, single-context fallback\n");
                config.runner2.reset();
            }
        } else {
            GGML_LOG_WARN("NPU: second runner init failed, single-context fallback\n");
            config.runner2.reset();
        }
    }

    // Cache the config
    ctx->xclbin_cache[key] = std::move(config);
    ctx->current_xclbin_key = key;

    return &ctx->xclbin_cache[key];
}

// Get or create BF16 XCLBIN config with dedicated runner for specific dimensions
static npu_xclbin_config * get_bf16_xclbin_config(ggml_backend_npu_context * ctx, int64_t M, int64_t K, int64_t N) {
    int64_t padded_m = get_padded_m(M);
    if (padded_m == 0) {
        return nullptr;
    }
    std::string key = "bf16_" + make_dim_key(padded_m, K, N);

    // Already cached in memory?
    auto cache_it = ctx->xclbin_cache.find(key);
    if (cache_it != ctx->xclbin_cache.end()) {
        ctx->current_xclbin_key = key;
        return &cache_it->second;
    }

    // Scan disk for available XCLBINs
    if (!ctx->xclbins_scanned) {
        scan_available_xclbins(ctx);
    }

    // Check if XCLBIN exists on disk
    auto avail_it = ctx->available_xclbins.find(key);
    if (avail_it == ctx->available_xclbins.end()) {
        // Generate BF16 XCLBIN on demand
        if (!generate_bf16_xclbin_on_demand(ctx, padded_m, K, N)) {
            return nullptr;
        }
        avail_it = ctx->available_xclbins.find(key);
        if (avail_it == ctx->available_xclbins.end()) {
            GGML_LOG_ERROR("NPU: BF16 XCLBIN generation succeeded but not found in cache\n");
            return nullptr;
        }
    }

    const std::string & xclbin_path = avail_it->second;

    // Derive instructions path from XCLBIN path
    std::string stem = xclbin_path.substr(0, xclbin_path.size() - 7);  // Remove ".xclbin"
    std::string insts_path = stem + ".insts.bin";

    namespace fs = std::filesystem;
    if (!fs::exists(insts_path)) {
        GGML_LOG_ERROR("NPU: BF16 instructions file not found: %s\n", insts_path.c_str());
        return nullptr;
    }

    // Load instructions
    std::ifstream insts_file(insts_path, std::ios::binary | std::ios::ate);
    if (!insts_file) {
        GGML_LOG_ERROR("NPU: failed to open BF16 instructions file: %s\n", insts_path.c_str());
        return nullptr;
    }

    size_t file_size = insts_file.tellg();
    insts_file.seekg(0);

    if (file_size % 4 != 0) {
        GGML_LOG_ERROR("NPU: BF16 instructions file size not multiple of 4\n");
        return nullptr;
    }

    npu_xclbin_config config;
    config.npu_instructions.resize(file_size / 4);
    insts_file.read(reinterpret_cast<char *>(config.npu_instructions.data()), file_size);
    config.xclbin_path = xclbin_path;
    config.M = M;
    config.K = K;
    config.N = N;

    // Create dedicated runner for this XCLBIN
    config.runner = std::make_unique<npu_tile_gen::xclbin::XrtRunner>();

    auto init_result = config.runner->init(0);
    if (!init_result) {
        GGML_LOG_ERROR("NPU: BF16 runner init failed for %s: %s\n",
                      key.c_str(), init_result.error().message.c_str());
        return nullptr;
    }

    auto load_result = config.runner->load_xclbin(xclbin_path);
    if (!load_result) {
        GGML_LOG_ERROR("NPU: BF16 XCLBIN load failed for %s: %s\n",
                      key.c_str(), load_result.error().message.c_str());
        return nullptr;
    }

    GGML_LOG_INFO("NPU: loaded BF16 XCLBIN %s\n", key.c_str());

    // Cache the config
    ctx->xclbin_cache[key] = std::move(config);
    ctx->current_xclbin_key = key;

    return &ctx->xclbin_cache[key];
}

// ============================================================================
// CPU fallback for small M values where NPU padding overhead is too high
// ============================================================================

static void ggml_backend_npu_mul_mat_cpu_fallback(struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0]; // weights  [N, K]
    const struct ggml_tensor * src1 = dst->src[1]; // activations [M, K]

    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t M = src1->ne[1];

    const int64_t nb01 = src0->nb[1];
    const int64_t nb11 = src1->nb[1];
    const int64_t nb1  = dst->nb[1];
    const int64_t nb12 = src1->nb[2];
    const int64_t nb13 = src1->nb[3];
    const int64_t nb2  = dst->nb[2];
    const int64_t nb3  = dst->nb[3];

    // Get F32 view of weights (handle quantized weights)
    const enum ggml_type type = src0->type;
    std::vector<float> weight_f32_buf;
    const float * weight_f32;

    if (type == GGML_TYPE_F32) {
        weight_f32 = (const float *)src0->data;
    } else {
        // Dequantize to temporary F32 buffer
        weight_f32_buf.resize(N * K);
        const auto * type_traits = ggml_get_type_traits(type);
        ggml_to_float_t const to_float = type_traits->to_float;
        GGML_ASSERT(to_float != nullptr);

        for (int64_t i = 0; i < N; i++) {
            const void * row = (const char *)src0->data + i * nb01;
            to_float(row, weight_f32_buf.data() + i * K, K);
        }
        weight_f32 = weight_f32_buf.data();
    }

    // Simple CPU matrix multiply: C[m,n] = sum_k A[m,k] * B[n,k]
    // where A = activations [M, K, batch...], B = weights [N, K], C = output [M, N, batch...].
    // MUL_MAT broadcasts src0 across src1's batch dimensions, so iterate all
    // of them rather than only the first batch.
    for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < src1->ne[2]; i2++) {
            const float * act_f32 = (const float *)((const char *)src1->data + i3 * nb13 + i2 * nb12);
            float * out_f32 = (float *)((char *)dst->data + i3 * nb3 + i2 * nb2);

            for (int64_t m = 0; m < M; m++) {
                const float * a_row = (const float *)((const char *)act_f32 + m * nb11);
                float * c_row = (float *)((char *)out_f32 + m * nb1);

                for (int64_t n = 0; n < N; n++) {
                    const float * b_row = weight_f32 + n * K;
                    float sum = 0.0f;
                    for (int64_t k = 0; k < K; k++) {
                        sum += a_row[k] * b_row[k];
                    }
                    c_row[n] = sum;
                }
            }
        }
    }
}

// CPU fallback for ADD ops that weren't fused with MUL_MAT
// Handles all batch dimensions and uses stride-based offsets
static void ggml_backend_npu_add_cpu_fallback(struct ggml_tensor * dst) {
    const struct ggml_tensor * s0 = dst->src[0];
    const struct ggml_tensor * s1 = dst->src[1];

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < dst->ne[2]; i2++) {
            for (int64_t i1 = 0; i1 < dst->ne[1]; i1++) {
                const float * p0 = (const float *)((const char *)s0->data
                    + i3 * s0->nb[3] + i2 * s0->nb[2] + i1 * s0->nb[1]);
                // Broadcast s1: use min(idx, ne-1) for each dim
                const int64_t i3_s1 = (s1->ne[3] == 1) ? 0 : i3;
                const int64_t i2_s1 = (s1->ne[2] == 1) ? 0 : i2;
                const int64_t i1_s1 = (s1->ne[1] == 1) ? 0 : i1;
                const float * p1 = (const float *)((const char *)s1->data
                    + i3_s1 * s1->nb[3] + i2_s1 * s1->nb[2] + i1_s1 * s1->nb[1]);
                float * pd = (float *)((char *)dst->data
                    + i3 * dst->nb[3] + i2 * dst->nb[2] + i1 * dst->nb[1]);

                for (int64_t i0 = 0; i0 < dst->ne[0]; i0++) {
                    pd[i0] = p0[i0] + p1[i0];
                }
            }
        }
    }
}

// CPU fallback for UNARY ops that weren't fused with MUL_MAT
// Handles all batch dimensions and uses stride-based offsets
static void ggml_backend_npu_unary_cpu_fallback(struct ggml_tensor * dst) {
    const struct ggml_tensor * s0 = dst->src[0];
    enum ggml_unary_op uop = ggml_get_unary_op(dst);

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < dst->ne[2]; i2++) {
            for (int64_t i1 = 0; i1 < dst->ne[1]; i1++) {
                const float * ps = (const float *)((const char *)s0->data
                    + i3 * s0->nb[3] + i2 * s0->nb[2] + i1 * s0->nb[1]);
                float * pd = (float *)((char *)dst->data
                    + i3 * dst->nb[3] + i2 * dst->nb[2] + i1 * dst->nb[1]);

                for (int64_t i0 = 0; i0 < dst->ne[0]; i0++) {
                    float val = ps[i0];
                    switch (uop) {
                        case GGML_UNARY_OP_GELU:       val = npu_gelu_f32(val); break;
                        case GGML_UNARY_OP_SILU:       val = npu_silu_f32(val); break;
                        case GGML_UNARY_OP_GELU_QUICK: val *= 1.0f / (1.0f + expf(-1.702f * val)); break;
                        case GGML_UNARY_OP_RELU:       val = val > 0.0f ? val : 0.0f; break;
                        default: break;
                    }
                    pd[i0] = val;
                }
            }
        }
    }
}

// Default threshold below which NPU padding overhead is too high
// Can be overridden with GGML_NPU_MIN_M environment variable
static constexpr int64_t NPU_DEFAULT_MIN_M = 64;

static int64_t get_npu_min_m_threshold() {
    static int64_t threshold = -1;
    if (threshold < 0) {
        const char * env = getenv("GGML_NPU_MIN_M");
        if (env && env[0]) {
            threshold = std::atoll(env);
            if (threshold < 1) {
                threshold = 1;
            }
        } else {
            threshold = NPU_DEFAULT_MIN_M;
        }
    }
    return threshold;
}

#define NPU_MIN_M_THRESHOLD get_npu_min_m_threshold()

// BF16 MUL_MAT implementation
// Handles BF16 weights natively: F32 activations → BF16 → NPU BF16×BF16→BF16 → F32 output
// ============================================================================

static void ggml_backend_npu_mul_mat_bf16(ggml_backend_npu_context * ctx, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0]; // weights  [N, K]
    const struct ggml_tensor * src1 = dst->src[1]; // activations [M, K]

    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(src1));
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    const int64_t K  = src0->ne[0];
    const int64_t N  = src0->ne[1];
    const int64_t M  = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];

    const int64_t nb01 = src0->nb[1];
    const int64_t nb12 = src1->nb[2];
    const int64_t nb13 = src1->nb[3];
    const int64_t nb2  = dst->nb[2];
    const int64_t nb3  = dst->nb[3];

    const int64_t padded_m = get_padded_m(M);
    GGML_ASSERT(padded_m > 0);

    ensure_cache_dir(ctx);

    npu_xclbin_config * config = get_bf16_xclbin_config(ctx, M, K, N);
    if (!config) {
        // BF16 XCLBIN generation failed - fall back to CPU
        static bool logged = false;
        if (!logged) {
            GGML_LOG_WARN("NPU: BF16 XCLBIN failed, using CPU fallback\n");
            logged = true;
        }
        ggml_backend_npu_mul_mat_cpu_fallback(dst);
        return;
    }

    const void * weight_key = src0->data;
    const bool weights_changed = (config->last_weight_ptr != weight_key);

    npu_tile_gen::xclbin::RunConfig run_config;
    run_config.kernel_name = "MLIR_AIE";
    run_config.instructions = config->npu_instructions;
    run_config.input_arg = 3;
    run_config.input2_arg = 4;
    run_config.input2_persistent = !weights_changed;
    run_config.output_arg = 5;

    const size_t a_elems = padded_m * K;
    const size_t b_elems = N * K;
    const size_t c_elems = padded_m * N;

    const size_t a_bytes = a_elems * sizeof(uint16_t);
    const size_t b_bytes = b_elems * sizeof(uint16_t);
    const size_t c_bytes = c_elems * sizeof(uint16_t);

    // Resize BF16 work buffers
    ctx->work_a_bf16.resize(a_elems);
    ctx->work_c_bf16.resize(c_elems);

    // Convert weights to BF16 if needed.  The work buffer is shared by every
    // XCLBIN config, so it must be refilled whenever the tensor it holds is
    // not this tensor — a per-config persistence flag alone cannot tell us
    // whether the shared scratch matches.
    if (weights_changed || ctx->work_b_bf16_key != weight_key) {
        ctx->work_b_bf16.resize(b_elems);
        const enum ggml_type type = src0->type;

        if (type == GGML_TYPE_BF16) {
            // Weights are already BF16 — direct copy
            memcpy(ctx->work_b_bf16.data(), src0->data, b_elems * sizeof(uint16_t));
        } else if (type == GGML_TYPE_F32) {
            // Convert F32 weights to BF16
            const float * w = (const float *)src0->data;
            for (size_t i = 0; i < b_elems; i++) {
                ctx->work_b_bf16[i] = float_to_bf16(w[i]);
            }
        } else {
            // Dequantize to F32, then convert to BF16
            ctx->work_src0_f32.resize(b_elems);
            const auto * type_traits = ggml_get_type_traits(type);
            ggml_to_float_t const to_float = type_traits->to_float;
            GGML_ASSERT(to_float != nullptr);

            for (int64_t i = 0; i < N; i++) {
                const void * row = (const char *)src0->data + i * nb01;
                to_float(row, ctx->work_src0_f32.data() + i * K, K);
            }
            for (size_t i = 0; i < b_elems; i++) {
                ctx->work_b_bf16[i] = float_to_bf16(ctx->work_src0_f32[i]);
            }
        }
        ctx->work_b_bf16_key = weight_key;
    }

    // Process each batch
    for (int64_t i13 = 0; i13 < ne13; i13++) {
        for (int64_t i12 = 0; i12 < ne12; i12++) {
            const float * y = (const float *)((const char *)src1->data + i12 * nb12 + i13 * nb13);
            float * d = (float *)((char *)dst->data + i12 * nb2 + i13 * nb3);

            // Convert F32 activations to BF16 [padded_m, K]
            for (int64_t i = 0; i < M * K; i++) {
                ctx->work_a_bf16[i] = float_to_bf16(y[i]);
            }
            // Zero-pad remaining rows
            if (padded_m > M) {
                memset(ctx->work_a_bf16.data() + M * K, 0, (padded_m - M) * K * sizeof(uint16_t));
            }

            // Run BF16×BF16→BF16 on NPU
            auto run_result = config->runner->run(
                std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(ctx->work_a_bf16.data()), a_bytes),
                std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(ctx->work_b_bf16.data()), b_bytes),
                std::span<uint8_t>(reinterpret_cast<uint8_t *>(ctx->work_c_bf16.data()), c_bytes),
                run_config);

            if (!run_result) {
                GGML_ABORT("NPU: BF16 run failed: %s", run_result.error().message.c_str());
            }

            // Convert BF16 output to F32 — only first M rows are valid
            for (int64_t row = 0; row < M; row++) {
                for (int64_t col = 0; col < N; col++) {
                    d[row * N + col] = bf16_to_float(ctx->work_c_bf16[row * N + col]);
                }
            }

            if (weights_changed) {
                config->last_weight_ptr = weight_key;
            }
        }
    }
}

// INT8 MUL_MAT implementation with exact dimensions
// ============================================================================

// Returns true when the NPU path ran with fusion applied, false when it fell
// back to a plain CPU matmul and the caller must apply bias/activation nodes.
static bool ggml_backend_npu_mul_mat(ggml_backend_npu_context * ctx, struct ggml_tensor * dst,
                                     const float * bias_f32 = nullptr,
                                     int fused_activation = NPU_ACT_NONE,
                                     struct ggml_tensor * final_dst = nullptr) {
    if (!final_dst) final_dst = dst;

    const struct ggml_tensor * src0 = dst->src[0]; // weights  [ne01, ne00] = [N, K]
    const struct ggml_tensor * src1 = dst->src[1]; // activations [ne11, ne10] = [M, K]

    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(src1));
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    const int64_t ne00 = src0->ne[0]; // K
    const int64_t ne01 = src0->ne[1]; // N

    const int64_t ne11 = src1->ne[1]; // M
    const int64_t ne12 = src1->ne[2]; // batch dim 0
    const int64_t ne13 = src1->ne[3]; // batch dim 1

    const int64_t nb01 = src0->nb[1];

    const int64_t nb12 = src1->nb[2];
    const int64_t nb13 = src1->nb[3];

    const int64_t nb2  = final_dst->nb[2];
    const int64_t nb3  = final_dst->nb[3];

    const int64_t K = ne00;
    const int64_t N = ne01;
    const int64_t M = ne11;

    GGML_ASSERT(src1->ne[0] == K);

    // Note: Small M operations are rejected in supports_op and handled by GPU/CPU via scheduler

    // Get padded M for XCLBIN (M=1 pads to 128, etc.)
    const int64_t padded_m = get_padded_m(M);
    GGML_ASSERT(padded_m > 0);

    // Ensure cache directory is set
    ensure_cache_dir(ctx);

    // Get or create XCLBIN config with dedicated runner (uses padded_m)
    // This may trigger on-demand XCLBIN generation
    npu_xclbin_config * config = get_xclbin_config(ctx, M, K, N);
    if (!config) {
        // XCLBIN generation failed - fall back to CPU
        static bool logged_gen_fallback = false;
        if (!logged_gen_fallback) {
            GGML_LOG_WARN("NPU: XCLBIN generation failed, using CPU fallback\n");
            logged_gen_fallback = true;
        }
        ggml_backend_npu_mul_mat_cpu_fallback(dst);
        return false;
    }

    // --- Step 0: Check if weights changed since last run with this runner ---
    // Each runner caches input2 (weight) BO. Only re-upload if weights changed.
    const void * weight_key = src0->data;
    const bool weights_changed = (config->last_weight_ptr != weight_key);

    // Prepare RunConfig
    npu_tile_gen::xclbin::RunConfig run_config;
    run_config.kernel_name = "MLIR_AIE";
    run_config.instructions = config->npu_instructions;
    run_config.input_arg = 3;   // A matrix
    run_config.input2_arg = 4;  // B matrix
    run_config.input2_persistent = !weights_changed;  // Skip upload if same weights
    run_config.output_arg = 5;  // C matrix

    // Buffer sizes use padded_m for A and C matrices
    const size_t a_bytes = padded_m * K * sizeof(int8_t);
    const size_t b_bytes = N * K * sizeof(int8_t);
    const size_t c_bytes = padded_m * N * sizeof(int32_t);

    // Resize work buffers if needed (use padded sizes)
    ctx->work_a_int8.resize(padded_m * K);
    ctx->output_buf.resize(c_bytes);

    // --- Step 1: Get or create cached quantized weights ---
    // Weights (src0) are static during inference - quantize once and cache
    const enum ggml_type type = src0->type;

    auto cache_it = ctx->weight_cache.find(weight_key);
    if (cache_it == ctx->weight_cache.end()) {
        // First time seeing this weight tensor - quantize and cache
        npu_cached_weights cached;
        cached.N = N;
        cached.K = K;
        cached.data.resize(N * K);

        // Get F32 view of weights (dequantize if needed)
        const float * weight_f32;
        if (type == GGML_TYPE_F32) {
            weight_f32 = (const float *)src0->data;
        } else {
            // Dequantize to temporary F32 buffer
            ctx->work_src0_f32.resize(N * K);
            const auto * type_traits = ggml_get_type_traits(type);
            ggml_to_float_t const to_float = type_traits->to_float;
            GGML_ASSERT(to_float != nullptr);

            for (int64_t i01 = 0; i01 < ne01; i01++) {
                const void * row = (const char *)src0->data + i01 * nb01;
                to_float(row, ctx->work_src0_f32.data() + i01 * ne00, ne00);
            }
            weight_f32 = ctx->work_src0_f32.data();
        }

        // Compute per-tensor scale and quantize to INT8
        cached.scale = compute_absmax(weight_f32, N * K) / 127.0f;
        if (cached.scale > 0.0f) {
            float inv_scale = 1.0f / cached.scale;
            for (int64_t i = 0; i < N * K; i++) {
                float v = weight_f32[i] * inv_scale;
                v = std::max(-127.0f, std::min(127.0f, std::round(v)));
                cached.data[i] = static_cast<int8_t>(v);
            }
        } else {
            memset(cached.data.data(), 0, N * K);
        }

        cache_it = ctx->weight_cache.emplace(weight_key, std::move(cached)).first;
    }

    const npu_cached_weights & cached_weights = cache_it->second;
    GGML_ASSERT(cached_weights.N == N && cached_weights.K == K);

    // --- Step 2: Process each batch ---
    // Lambda for processing a single batch element on a given runner/buffers
    auto process_batch = [&](const float * y, float * d,
                             npu_tile_gen::xclbin::XrtRunner * runner,
                             std::vector<int8_t> & work_a,
                             std::vector<uint8_t> & out_buf,
                             npu_tile_gen::xclbin::RunConfig & rc) {
        // Compute activation scale
        float scale_a = compute_absmax(y, M * K) / 127.0f;
        float output_scale = scale_a * cached_weights.scale;

        // Quantize activations [padded_m, K] with zero padding
        if (scale_a > 0.0f) {
            float inv_scale_a = 1.0f / scale_a;
            for (int64_t i = 0; i < M * K; i++) {
                float v = y[i] * inv_scale_a;
                v = std::max(-127.0f, std::min(127.0f, std::round(v)));
                work_a[i] = static_cast<int8_t>(v);
            }
            if (padded_m > M) {
                memset(work_a.data() + M * K, 0, (padded_m - M) * K);
            }
        } else {
            memset(work_a.data(), 0, padded_m * K);
        }

        // Run on NPU
        auto run_result = runner->run(
            std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(work_a.data()), a_bytes),
            std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(cached_weights.data.data()), b_bytes),
            std::span<uint8_t>(out_buf.data(), c_bytes),
            rc);

        if (!run_result) {
            GGML_ABORT("NPU: run failed: %s", run_result.error().message.c_str());
        }

        // Dequantize output — only first M rows are valid
        // Fused bias + activation applied here for cache efficiency
        const int32_t * c_int32 = reinterpret_cast<const int32_t *>(out_buf.data());
        for (int64_t row = 0; row < M; row++) {
            for (int64_t col = 0; col < N; col++) {
                float val = static_cast<float>(c_int32[row * N + col]) * output_scale;
                if (bias_f32) {
                    val += bias_f32[col];
                }
                switch (fused_activation) {
                    case NPU_ACT_GELU:       val = npu_gelu_f32(val); break;
                    case NPU_ACT_SILU:       val = npu_silu_f32(val); break;
                    case NPU_ACT_GELU_QUICK: val *= 1.0f / (1.0f + expf(-1.702f * val)); break;
                    case NPU_ACT_RELU:       val = val > 0.0f ? val : 0.0f; break;
                    default: break;
                }
                d[row * N + col] = val;
            }
        }
    };

    const int64_t total_batches = ne12 * ne13;
    const bool use_parallel = (config->runner2 != nullptr && total_batches >= 2);

    if (use_parallel) {
        // Multi-context: process pairs of batches in parallel using runner + runner2
        ctx->work_a_int8_2.resize(padded_m * K);
        ctx->output_buf_2.resize(c_bytes);

        // Prepare separate run configs for each runner
        npu_tile_gen::xclbin::RunConfig rc2 = run_config;
        const bool weights_changed2 = (config->last_weight_ptr2 != weight_key);
        rc2.input2_persistent = !weights_changed2;

        for (int64_t batch = 0; batch < total_batches; batch += 2) {
            int64_t i12_a = batch % ne12, i13_a = batch / ne12;
            const float * y_a = (const float *)((const char *)src1->data + i12_a * nb12 + i13_a * nb13);
            float * d_a = (float *)((char *)final_dst->data + i12_a * nb2 + i13_a * nb3);

            if (batch + 1 < total_batches) {
                // Two batches available — run in parallel
                int64_t i12_b = (batch + 1) % ne12, i13_b = (batch + 1) / ne12;
                const float * y_b = (const float *)((const char *)src1->data + i12_b * nb12 + i13_b * nb13);
                float * d_b = (float *)((char *)final_dst->data + i12_b * nb2 + i13_b * nb3);

                std::thread t2([&]() {
                    process_batch(y_b, d_b, config->runner2.get(),
                                  ctx->work_a_int8_2, ctx->output_buf_2, rc2);
                });

                process_batch(y_a, d_a, config->runner.get(),
                              ctx->work_a_int8, ctx->output_buf, run_config);

                t2.join();

                // After first parallel run, mark weights as loaded in both runners
                if (weights_changed) {
                    config->last_weight_ptr = weight_key;
                    run_config.input2_persistent = true;
                }
                if (weights_changed2) {
                    config->last_weight_ptr2 = weight_key;
                    rc2.input2_persistent = true;
                }
            } else {
                // Odd batch out — run on runner1 only
                process_batch(y_a, d_a, config->runner.get(),
                              ctx->work_a_int8, ctx->output_buf, run_config);
                if (weights_changed) {
                    config->last_weight_ptr = weight_key;
                }
            }
        }
    } else {
        // Single-context: sequential batch processing
        for (int64_t i13 = 0; i13 < ne13; i13++) {
            for (int64_t i12 = 0; i12 < ne12; i12++) {
                const float * y = (const float *)((const char *)src1->data + i12 * nb12 + i13 * nb13);
                float * d = (float *)((char *)final_dst->data + i12 * nb2 + i13 * nb3);

                process_batch(y, d, config->runner.get(),
                              ctx->work_a_int8, ctx->output_buf, run_config);

                if (weights_changed) {
                    config->last_weight_ptr = weight_key;
                    run_config.input2_persistent = true;
                }
            }
        }
    }

    return true;
}

// ============================================================================
// Backend interface
// ============================================================================

static const char * ggml_backend_npu_get_name(ggml_backend_t backend) {
    return "NPU";
    GGML_UNUSED(backend);
}

static void ggml_backend_npu_free(ggml_backend_t backend) {
    ggml_backend_npu_context * ctx = (ggml_backend_npu_context *)backend->context;
    delete ctx;
    delete backend;
}

static enum ggml_status ggml_backend_npu_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    static bool first_call = true;
    if (first_call) {
        GGML_LOG_INFO("NPU: graph_compute first call with %d nodes\n", cgraph->n_nodes);
        first_call = false;
    }
    ggml_backend_npu_context * ctx = (ggml_backend_npu_context *)backend->context;

    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];

        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        switch (node->op) {
            case GGML_OP_MUL_MAT:
            {
                // Detect fused chain: MUL_MAT [→ ADD(bias)] [→ UNARY(GELU|SILU)]
                struct ggml_tensor * bias_node = nullptr;
                struct ggml_tensor * act_node = nullptr;
                int fused_act = NPU_ACT_NONE;

                // Peek ahead for ADD (bias)
                if (i + 1 < cgraph->n_nodes) {
                    struct ggml_tensor * next = cgraph->nodes[i + 1];
                    if ((next->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                        next->op == GGML_OP_ADD && next->src[0] == node) {
                        bias_node = next;
                    }
                }

                // Peek ahead for UNARY (activation)
                int act_idx = bias_node ? i + 2 : i + 1;
                if (act_idx < cgraph->n_nodes) {
                    struct ggml_tensor * next = cgraph->nodes[act_idx];
                    struct ggml_tensor * expected_src = bias_node ? bias_node : node;
                    if ((next->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                        next->op == GGML_OP_UNARY && next->src[0] == expected_src) {
                        enum ggml_unary_op uop = ggml_get_unary_op(next);
                        switch (uop) {
                            case GGML_UNARY_OP_GELU:       fused_act = NPU_ACT_GELU; act_node = next; break;
                            case GGML_UNARY_OP_SILU:       fused_act = NPU_ACT_SILU; act_node = next; break;
                            case GGML_UNARY_OP_GELU_QUICK: fused_act = NPU_ACT_GELU_QUICK; act_node = next; break;
                            case GGML_UNARY_OP_RELU:       fused_act = NPU_ACT_RELU; act_node = next; break;
                            default: break;
                        }
                    }
                }

                // Determine final destination tensor and bias pointer
                struct ggml_tensor * final_dst = act_node ? act_node : (bias_node ? bias_node : node);
                const float * bias_ptr = nullptr;
                if (bias_node) {
                    GGML_ASSERT(bias_node->src[1]->type == GGML_TYPE_F32);
                    bias_ptr = (const float *)bias_node->src[1]->data;
                }

                if (bias_node || act_node) {
                    static bool logged_fusion = false;
                    if (!logged_fusion) {
                        GGML_LOG_INFO("NPU: fused MUL_MAT%s%s\n",
                            bias_node ? "+ADD" : "",
                            act_node ? (fused_act == NPU_ACT_GELU ? "+GELU" :
                                       fused_act == NPU_ACT_SILU ? "+SILU" :
                                       fused_act == NPU_ACT_RELU ? "+RELU" : "+ACT") : "");
                        logged_fusion = true;
                    }
                }

                // Route to BF16 or INT8 path. If the INT8 path fails to prepare
                // an XCLBIN, it falls back inside ggml_backend_npu_mul_mat to
                // the plain matmul and cannot apply bias/activation. Run those
                // separately so the fused nodes still receive their outputs.
                if (node->src[0]->type == GGML_TYPE_BF16 && is_bf16_available()) {
                    ggml_backend_npu_mul_mat_bf16(ctx, node);
                    // BF16 fusion not yet implemented — run bias/act separately
                    if (bias_node) { ggml_backend_npu_add_cpu_fallback(bias_node); }
                    if (act_node)  { ggml_backend_npu_unary_cpu_fallback(act_node); }
                } else {
                    if (!ggml_backend_npu_mul_mat(ctx, node, bias_ptr, fused_act, final_dst)) {
                        if (bias_node) { ggml_backend_npu_add_cpu_fallback(bias_node); }
                        if (act_node)  { ggml_backend_npu_unary_cpu_fallback(act_node); }
                    }
                }

                // Skip fused nodes
                if (bias_node) { i++; }
                if (act_node)  { i++; }
                break;
            }

            case GGML_OP_ADD:
                // Should have been consumed by MUL_MAT fusion above.
                // If we reach here, it wasn't preceded by a fused MUL_MAT — CPU fallback.
                ggml_backend_npu_add_cpu_fallback(node);
                break;

            case GGML_OP_UNARY:
                // Should have been consumed by MUL_MAT fusion above.
                ggml_backend_npu_unary_cpu_fallback(node);
                break;

            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
                break;

            default:
                GGML_ABORT("%s: unsupported op %s\n", __func__, ggml_op_desc(node));
        }
    }

    return GGML_STATUS_SUCCESS;

    GGML_UNUSED(backend);
}

static struct ggml_backend_i npu_backend_i = {
    /* .get_name                = */ ggml_backend_npu_get_name,
    /* .free                    = */ ggml_backend_npu_free,
    /* .set_tensor_async        = */ NULL,
    /* .get_tensor_async        = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ NULL,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_npu_graph_compute,
    /* .graph_optimize          = */ NULL,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
};

// ============================================================================
// Device interface
// ============================================================================

static const char * ggml_backend_npu_device_get_name(ggml_backend_dev_t dev) {
    GGML_LOG_INFO("NPU: get_name called\n");
    return "NPU";
    GGML_UNUSED(dev);
}

static const char * ggml_backend_npu_device_get_description(ggml_backend_dev_t dev) {
    return "AMD XDNA NPU (MLIR-AIE)";
    GGML_UNUSED(dev);
}

static void ggml_backend_npu_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    *free  = 0;
    *total = 0;
    GGML_UNUSED(dev);
}

static enum ggml_backend_dev_type ggml_backend_npu_device_get_type(ggml_backend_dev_t dev) {
    GGML_LOG_INFO("NPU: get_type called, returning ACCEL\n");
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
    GGML_UNUSED(dev);
}

static void ggml_backend_npu_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    props->name        = ggml_backend_npu_device_get_name(dev);
    props->description = ggml_backend_npu_device_get_description(dev);
    props->type        = ggml_backend_npu_device_get_type(dev);
    ggml_backend_npu_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ true,
        /* .buffer_from_host_ptr  = */ true,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
    };
}

static ggml_backend_t ggml_backend_npu_device_init(ggml_backend_dev_t dev, const char * params) {
    GGML_LOG_INFO("NPU: device_init called\n");
    ggml_backend_npu_context * ctx = new ggml_backend_npu_context();

    ggml_backend_t backend = new ggml_backend {
        /* .guid      = */ NULL,
        /* .interface = */ npu_backend_i,
        /* .device    = */ dev,
        /* .context   = */ ctx,
    };

    return backend;
    GGML_UNUSED(params);
}

static ggml_backend_buffer_type_t ggml_backend_npu_device_get_buffer_type(ggml_backend_dev_t dev) {
    return ggml_backend_cpu_buffer_type();
    GGML_UNUSED(dev);
}

static ggml_backend_buffer_t ggml_backend_npu_device_buffer_from_host_ptr(ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    return ggml_backend_cpu_buffer_from_ptr(ptr, size);
    GGML_UNUSED(dev);
    GGML_UNUSED(max_tensor_size);
}

static bool ggml_backend_npu_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    static bool first_call = true;
    if (first_call) {
        GGML_LOG_INFO("NPU: supports_op first call\n");
        first_call = false;
    }

    // Allow disabling NPU via environment variable
    static bool disable_checked = false;
    static bool npu_disabled = false;
    if (!disable_checked) {
        npu_disabled = (getenv("GGML_NPU_DISABLE") != nullptr);
        disable_checked = true;
    }
    if (npu_disabled) {
        return false;
    }

    // Check if NPU is enabled (opt-in for exact dimension mode)
    static bool enable_checked = false;
    static bool npu_enabled = false;
    if (!enable_checked) {
        npu_enabled = (getenv("GGML_NPU_ENABLE") != nullptr);
        enable_checked = true;
        if (npu_enabled) {
            GGML_LOG_INFO("NPU: GGML_NPU_ENABLE is set, NPU offload active\n");
        }
    }
    if (!npu_enabled) {
        return false;
    }

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;

        case GGML_OP_MUL_MAT:
        {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];

            const int64_t M = src1->ne[1];

            // Both inputs must be contiguous
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                return false;
            }

            // Activations (src1) must be F32
            if (src1->type != GGML_TYPE_F32) {
                return false;
            }

            // Weights (src0): accept BF16 natively (if BF16 ELFs available),
            // F32, or any type dequantizable to F32 (for INT8 path)
            if (src0->type == GGML_TYPE_BF16) {
                if (!is_bf16_available()) {
                    // BF16 weights but no BF16 ELFs — can still dequantize to F32 for INT8 path
                    if (ggml_get_type_traits(src0->type)->to_float == NULL) {
                        return false;
                    }
                }
            } else if (src0->type != GGML_TYPE_F32) {
                if (ggml_get_type_traits(src0->type)->to_float == NULL) {
                    return false;
                }
            }

            // Check if M can be padded to a supported size
            int64_t padded_m = get_padded_m(M);
            if (padded_m == 0) {
                // M too large for available XCLBINs - let scheduler try other backends
                return false;
            }

            // Only accept if M is large enough for NPU to be efficient
            // For small M, let scheduler fall back to GPU or CPU
            if (M < NPU_MIN_M_THRESHOLD) {
                return false;
            }

            // Accept operation - XCLBINs will be generated on demand if needed
            static bool first_accept = true;
            if (first_accept) {
                GGML_LOG_INFO("NPU: accepting MUL_MAT (M>=%ld, XCLBINs on demand)\n", NPU_MIN_M_THRESHOLD);
                first_accept = false;
            }
            return true;
        }

        case GGML_OP_ADD:
        {
            // Accept ADD when it's a broadcast bias following a MUL_MAT we can handle
            const struct ggml_tensor * src0 = op->src[0];  // matmul result
            const struct ggml_tensor * src1 = op->src[1];  // bias vector

            if (src0->op != GGML_OP_MUL_MAT) {
                return false;
            }

            // Verify the matmul meets NPU requirements
            const struct ggml_tensor * matmul_src1 = src0->src[1];
            int64_t M = matmul_src1->ne[1];
            if (M < NPU_MIN_M_THRESHOLD || get_padded_m(M) == 0) {
                return false;
            }

            // Bias must be F32, contiguous, and broadcastable (N elements)
            if (src1->type != GGML_TYPE_F32) {
                return false;
            }
            if (!ggml_is_contiguous(src1)) {
                return false;
            }
            if (ggml_nelements(src1) != src0->ne[0]) {
                return false;
            }

            return true;
        }

        case GGML_OP_UNARY:
        {
            enum ggml_unary_op uop = ggml_get_unary_op(op);
            if (uop != GGML_UNARY_OP_GELU && uop != GGML_UNARY_OP_SILU &&
                uop != GGML_UNARY_OP_GELU_QUICK && uop != GGML_UNARY_OP_RELU) {
                return false;
            }

            // Accept when following MUL_MAT or ADD(MUL_MAT, bias)
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * matmul = nullptr;
            if (src0->op == GGML_OP_MUL_MAT) {
                matmul = src0;
            } else if (src0->op == GGML_OP_ADD && src0->src[0]->op == GGML_OP_MUL_MAT) {
                matmul = src0->src[0];
            }
            if (!matmul) {
                return false;
            }

            int64_t M = matmul->src[1]->ne[1];
            if (M < NPU_MIN_M_THRESHOLD || get_padded_m(M) == 0) {
                return false;
            }
            return true;
        }

        default:
            return false;
    }
    GGML_UNUSED(dev);
}

static bool ggml_backend_npu_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    bool result = ggml_backend_buft_is_host(buft);
    static bool first_call = true;
    if (first_call) {
        const char * name = buft ? ggml_backend_buft_name(buft) : "null";
        GGML_LOG_INFO("NPU: supports_buft first call, buft=%s, result=%d\n", name, result);
        first_call = false;
    }
    GGML_UNUSED(dev);
    return result;
}

// Returns true if NPU wants to actively offload this operation from CPU
static bool ggml_backend_npu_device_offload_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    // Only offload if NPU is enabled
    static bool enable_checked = false;
    static bool npu_enabled = false;
    if (!enable_checked) {
        npu_enabled = (getenv("GGML_NPU_ENABLE") != nullptr);
        enable_checked = true;
    }
    if (!npu_enabled) {
        return false;
    }

    switch (op->op) {
        case GGML_OP_MUL_MAT:
        {
            const struct ggml_tensor * src1 = op->src[1];
            const int64_t M = src1->ne[1];
            if (M < NPU_MIN_M_THRESHOLD) {
                return false;
            }
            return true;
        }

        case GGML_OP_ADD:
        {
            // Offload ADD when it follows a NPU-compatible MUL_MAT (bias fusion)
            const struct ggml_tensor * src0 = op->src[0];
            if (src0->op != GGML_OP_MUL_MAT) {
                return false;
            }
            int64_t M = src0->src[1]->ne[1];
            return M >= NPU_MIN_M_THRESHOLD && get_padded_m(M) > 0;
        }

        case GGML_OP_UNARY:
        {
            // Offload UNARY when it follows MUL_MAT or ADD(MUL_MAT, bias) (activation fusion)
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * matmul = nullptr;
            if (src0->op == GGML_OP_MUL_MAT) {
                matmul = src0;
            } else if (src0->op == GGML_OP_ADD && src0->src[0]->op == GGML_OP_MUL_MAT) {
                matmul = src0->src[0];
            }
            if (!matmul) {
                return false;
            }
            int64_t M = matmul->src[1]->ne[1];
            return M >= NPU_MIN_M_THRESHOLD && get_padded_m(M) > 0;
        }

        default:
            return false;
    }
    GGML_UNUSED(dev);
}

static const struct ggml_backend_device_i ggml_backend_npu_device_i = {
    /* .get_name             = */ ggml_backend_npu_device_get_name,
    /* .get_description      = */ ggml_backend_npu_device_get_description,
    /* .get_memory           = */ ggml_backend_npu_device_get_memory,
    /* .get_type             = */ ggml_backend_npu_device_get_type,
    /* .get_props            = */ ggml_backend_npu_device_get_props,
    /* .init_backend         = */ ggml_backend_npu_device_init,
    /* .get_buffer_type      = */ ggml_backend_npu_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ ggml_backend_npu_device_buffer_from_host_ptr,
    /* .supports_op          = */ ggml_backend_npu_device_supports_op,
    /* .supports_buft        = */ ggml_backend_npu_device_supports_buft,
    /* .offload_op           = */ ggml_backend_npu_device_offload_op,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

// ============================================================================
// Registry interface
// ============================================================================

static const char * ggml_backend_npu_reg_get_name(ggml_backend_reg_t reg) {
    return "NPU";
    GGML_UNUSED(reg);
}

static size_t ggml_backend_npu_reg_get_device_count(ggml_backend_reg_t reg) {
    GGML_LOG_INFO("NPU: get_device_count called, returning 1\n");
    return 1;
    GGML_UNUSED(reg);
}

static ggml_backend_dev_t ggml_backend_npu_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    static ggml_backend_device npu_device = {
        /* .iface   = */ ggml_backend_npu_device_i,
        /* .reg     = */ reg,
        /* .context = */ nullptr,
    };
    return &npu_device;
    GGML_UNUSED(index);
}

static const struct ggml_backend_reg_i ggml_backend_npu_reg_i = {
    /* .get_name         = */ ggml_backend_npu_reg_get_name,
    /* .get_device_count = */ ggml_backend_npu_reg_get_device_count,
    /* .get_device       = */ ggml_backend_npu_reg_get_device,
    /* .get_proc_address = */ NULL,
};

ggml_backend_reg_t ggml_backend_npu_reg(void) {
    GGML_LOG_INFO("NPU: AMD XDNA NPU backend registered\n");
    static ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_npu_reg_i,
        /* .context     = */ nullptr,
    };
    return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_npu_reg)
