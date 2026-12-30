// Bare-metal AMD XDNA2 (AIE2P) GGML backend built directly on vendor/kiln's
// kiln_npu (/dev/accel/accel*) and kiln_ir AIE2P compiler (zero XRT/Vitis/ONNX).

#include "ggml-impl.h"
#include "ggml-npu.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(GGML_NPU_KILN_HAS_KILN) && GGML_NPU_KILN_HAS_KILN
#include <kiln/ir.h>
#include <kiln/npu.h>
#include <kiln/npu_pdi.h>
#endif

namespace {

constexpr uint64_t KILN_AIE2P_TILE_DM_BYTES     = 64ULL * 1024ULL;  // 64 KiB per compute tile
constexpr uint64_t KILN_AIE2P_TILE_BANK_BYTES   = 16ULL * 1024ULL;  // 16 KiB per compute tile bank (4 banks)
constexpr uint64_t KILN_AIE2P_MEMTILE_SRAM_BYTES = 512ULL * 1024ULL; // 512 KiB per memtile
constexpr size_t   KILN_PDI_CACHE_MAX_ENTRIES   = 64u;
constexpr uint32_t KILN_NPU_WAIT_TIMEOUT_MS     = 10000u;
constexpr size_t   KILN_MAX_MATRIX_ELEMS        = 1ULL << 30; // 1B elements guardrail
constexpr uint32_t KILN_AIE2P_MAX_TILE_RAM      = 63u * 1024u;
// Each matvec weight tile buffer holds 32 * K_tile BF16 values = 64 * K_tile bytes.
// AIE2P compute-tile buffer allocation places each FIFO buffer inside a single
// 16 KiB bank (0x4000 B) for zero bank conflicts: 64 * K_tile <= 16384 => K_tile <= 256.
constexpr uint32_t KILN_AIE2P_MATVEC_MAX_K_TILE = 256u;
constexpr uint32_t KILN_AIE2P_MATVEC_MAX_N_TILE = 4096u;
constexpr uint32_t KILN_ERT_CMD_STATE_COMPLETE  = 4u;
// Batch up to 64 M rows into a single concatenated XAie 0.1 Shim-DMA transaction
// stream (capped at 256 KiB per DEVICE inst BO) so ONE DRM_IOCTL_AMDXDNA_EXEC_CMD
// submission + ONE syncobj wait executes all rows back-to-back on the AIE2P array.
constexpr uint32_t KILN_AIE2P_MAX_BATCH_ROWS       = 64u;
constexpr size_t   KILN_AIE2P_MAX_BATCH_INST_BYTES = 512ULL * 1024ULL;
constexpr size_t   KILN_AIE2P_MAX_SCRATCH_BO_BYTES = 64ULL * 1024ULL * 1024ULL;

static inline bool safe_mul_size(size_t a, size_t b, size_t * out) {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    *out = a * b;
    return true;
}

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        // NaN or Inf
        if ((bits & 0x007fffffu) != 0u) {
            return static_cast<uint16_t>((bits >> 16) | 0x0040u);
        }
        return static_cast<uint16_t>(bits >> 16);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    const uint32_t rounding_bias = 0x7fffu + lsb;
    bits += rounding_bias;
    return static_cast<uint16_t>(bits >> 16);
}

static inline float bf16_to_f32(uint16_t h) {
    const uint32_t bits = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline int8_t sign_extend_i4(uint8_t nibble) {
    const uint8_t v = nibble & 0x0fu;
    return (v & 0x08u) ? static_cast<int8_t>(static_cast<int>(v) - 16)
                       : static_cast<int8_t>(v);
}

static uint64_t compute_array_sram_bytes(uint16_t cols, uint16_t rows) {
    if (cols == 0u || rows == 0u) {
        return 0u;
    }
    // AIE2P layout: row 0 = shim, row 1 = memtile (512 KiB/col), rows 2..rows-1 = compute tiles (64 KiB each).
    const uint64_t compute_rows = (rows > 2u) ? static_cast<uint64_t>(rows - 2u) : 0ULL;
    const uint64_t mem_rows     = (rows > 1u) ? 1ULL : 0ULL;
    return static_cast<uint64_t>(cols) *
           (compute_rows * KILN_AIE2P_TILE_DM_BYTES + mem_rows * KILN_AIE2P_MEMTILE_SRAM_BYTES);
}

static inline uint32_t round_up_u32(uint32_t v, uint32_t align) {
    if (align == 0u) {
        return v;
    }
    const uint32_t rem = v % align;
    return rem == 0u ? v : (v + (align - rem));
}

static uint32_t choose_npu_columns(uint16_t array_cols, uint32_t rows) {
    const uint32_t max_cols = array_cols >= 8u ? 8u
                            : array_cols >= 4u ? 4u
                            : array_cols >= 2u ? 2u
                            : 1u;
    if (rows >= 256u && max_cols >= 8u) return 8u;
    if (rows >= 128u && max_cols >= 4u) return 4u;
    if (rows >= 64u  && max_cols >= 2u) return 2u;
    return 1u;
}

static uint32_t choose_matvec_fifo_depth(uint32_t rows, uint32_t cols_k, uint32_t npu_cols) {
    if (npu_cols == 0u || cols_k == 0u || cols_k > KILN_AIE2P_MATVEC_MAX_K_TILE) {
        return 0u;
    }
    const uint64_t w_buf_bytes = 32ULL * cols_k * 2ULL;
    const uint64_t x_buf_bytes = static_cast<uint64_t>(cols_k) * 2ULL;
    const uint64_t y_buf_bytes = 32ULL * 2ULL;
    if (w_buf_bytes > KILN_AIE2P_TILE_BANK_BYTES || x_buf_bytes > KILN_AIE2P_TILE_BANK_BYTES) {
        return 0u;
    }
    // Prefer double-buffered FIFO depth=2 when row count divides npu_cols*32*2
    // and total tile DM stays within 63 KiB. Fall back cleanly to depth=1 when
    // each column handles an odd number of 32-row chunks (e.g., 256 rows across 8 cols).
    const uint64_t ram_d2 = w_buf_bytes * 2ULL + x_buf_bytes + y_buf_bytes * 2ULL;
    if (ram_d2 <= KILN_AIE2P_MAX_TILE_RAM && (rows % (npu_cols * 32u * 2u)) == 0u) {
        return 2u;
    }
    const uint64_t ram_d1 = w_buf_bytes + x_buf_bytes + y_buf_bytes;
    if (ram_d1 <= KILN_AIE2P_MAX_TILE_RAM && (rows % (npu_cols * 32u)) == 0u) {
        return 1u;
    }
    return 0u;
}

static uint32_t max_matvec_k_tile(void) {
    // Bank-aligned compute-tile limit: 32 * K_tile * 2 B <= 16 KiB => K_tile <= 256.
    // With K_tile = 256, depth=2 uses two 16 KiB W buffers (banks 1 & 2),
    // a 512 B X buffer (bank 3), and two 64 B Y buffers (bank 0/3) with zero bank conflicts.
    return KILN_AIE2P_MATVEC_MAX_K_TILE;
}

#if defined(GGML_NPU_KILN_HAS_KILN) && GGML_NPU_KILN_HAS_KILN
static void extract_weight_row_slice_bf16(
        const void *                    w_data,
        enum ggml_npu_kiln_weight_dtype w_dtype,
        const float *                   w_scales,
        int64_t                         row,
        int64_t                         K,
        int64_t                         k0,
        int64_t                         k_rem,
        uint16_t *                      dst_bf16) {
    switch (w_dtype) {
        case GGML_NPU_KILN_W_FP32: {
            const float * src = static_cast<const float *>(w_data) + row * K + k0;
            for (int64_t kk = 0; kk < k_rem; ++kk) {
                dst_bf16[kk] = f32_to_bf16_rne(src[kk]);
            }
            break;
        }
        case GGML_NPU_KILN_W_BF16: {
            const uint16_t * src = static_cast<const uint16_t *>(w_data) + row * K + k0;
            std::memcpy(dst_bf16, src, static_cast<size_t>(k_rem) * sizeof(uint16_t));
            break;
        }
        case GGML_NPU_KILN_W_INT8: {
            const int8_t * src   = static_cast<const int8_t *>(w_data) + row * K + k0;
            const float    scale = w_scales ? w_scales[row] : 1.0f;
            for (int64_t kk = 0; kk < k_rem; ++kk) {
                dst_bf16[kk] = f32_to_bf16_rne(static_cast<float>(src[kk]) * scale);
            }
            break;
        }
        case GGML_NPU_KILN_W_INT4: {
            const int64_t   row_bytes = (K + 1) / 2;
            const uint8_t * src       = static_cast<const uint8_t *>(w_data) + row * row_bytes;
            const float     scale     = w_scales ? w_scales[row] : 1.0f;
            for (int64_t kk = 0; kk < k_rem; ++kk) {
                const int64_t k      = k0 + kk;
                const uint8_t packed = src[k >> 1];
                const int8_t  q      = (k & 1) ? sign_extend_i4(packed >> 4)
                                               : sign_extend_i4(packed & 0x0fu);
                dst_bf16[kk] = f32_to_bf16_rne(static_cast<float>(q) * scale);
            }
            break;
        }
    }
}

static void extract_act_matrix_bf16(
        const void *                 x_data,
        enum ggml_npu_kiln_act_dtype x_dtype,
        int64_t                      M,
        int64_t                      K,
        uint16_t *                   dst_bf16) {
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(K);
    if (x_dtype == GGML_NPU_KILN_ACT_BF16) {
        std::memcpy(dst_bf16, x_data, total * sizeof(uint16_t));
    } else {
        const float * src = static_cast<const float *>(x_data);
        for (size_t i = 0u; i < total; ++i) {
            dst_bf16[i] = f32_to_bf16_rne(src[i]);
        }
    }
}
#endif // GGML_NPU_KILN_HAS_KILN

static void extract_weight_row_f32(
        const void *                    w_data,
        enum ggml_npu_kiln_weight_dtype w_dtype,
        const float *                   w_scales,
        int64_t                         row,
        int64_t                         K,
        float *                         dst_f32) {
    switch (w_dtype) {
        case GGML_NPU_KILN_W_FP32: {
            const float * src = static_cast<const float *>(w_data) + row * K;
            std::memcpy(dst_f32, src, static_cast<size_t>(K) * sizeof(float));
            break;
        }
        case GGML_NPU_KILN_W_BF16: {
            const uint16_t * src = static_cast<const uint16_t *>(w_data) + row * K;
            for (int64_t k = 0; k < K; ++k) {
                dst_f32[k] = bf16_to_f32(src[k]);
            }
            break;
        }
        case GGML_NPU_KILN_W_INT8: {
            const int8_t * src   = static_cast<const int8_t *>(w_data) + row * K;
            const float    scale = w_scales ? w_scales[row] : 1.0f;
            for (int64_t k = 0; k < K; ++k) {
                dst_f32[k] = static_cast<float>(src[k]) * scale;
            }
            break;
        }
        case GGML_NPU_KILN_W_INT4: {
            const int64_t   row_bytes = (K + 1) / 2;
            const uint8_t * src       = static_cast<const uint8_t *>(w_data) + row * row_bytes;
            const float     scale     = w_scales ? w_scales[row] : 1.0f;
            for (int64_t k = 0; k < K; ++k) {
                const uint8_t packed = src[k >> 1];
                const int8_t  q      = (k & 1) ? sign_extend_i4(packed >> 4)
                                               : sign_extend_i4(packed & 0x0fu);
                dst_f32[k] = static_cast<float>(q) * scale;
            }
            break;
        }
    }
}

static void extract_act_row_f32(
        const void *                 x_data,
        enum ggml_npu_kiln_act_dtype x_dtype,
        int64_t                      row,
        int64_t                      K,
        float *                      dst_f32) {
    if (x_dtype == GGML_NPU_KILN_ACT_FP32) {
        const float * src = static_cast<const float *>(x_data) + row * K;
        std::memcpy(dst_f32, src, static_cast<size_t>(K) * sizeof(float));
    } else {
        const uint16_t * src = static_cast<const uint16_t *>(x_data) + row * K;
        for (int64_t k = 0; k < K; ++k) {
            dst_f32[k] = bf16_to_f32(src[k]);
        }
    }
}

// ============================================================================
// Cached compiled AIE2P hardware program (PDI + insts + configured HW context)
// ============================================================================

#if defined(GGML_NPU_KILN_HAS_KILN) && GGML_NPU_KILN_HAS_KILN

struct npu_kiln_program {
    kiln_npu *            npu            = nullptr;
    uint32_t              hwctx          = 0u;
    uint32_t              columns        = 1u;
    kiln_npu_buffer *     pdi_bo         = nullptr;
    kiln_npu_buffer *     inst_bo        = nullptr;
    kiln_npu_buffer *     batch_inst_bo  = nullptr;
    size_t                batch_inst_cap = 0u;
    kiln_npu_buffer *     cmd_bo         = nullptr;
    std::vector<uint32_t> inst_template;

    // Cache of last resolved batched/single transaction stream to avoid redundant
    // DDR patching and inst_bo syncs when reusing scratch BOs across K-tiles/calls.
    size_t   cached_batch_m      = 0u;
    size_t   cached_words        = 0u;
    uint64_t cached_addrs[3]     = { 0u, 0u, 0u };
    uint64_t cached_strides[3]   = { 0u, 0u, 0u };

    npu_kiln_program() = default;
    ~npu_kiln_program() { destroy(); }

    npu_kiln_program(const npu_kiln_program &) = delete;
    npu_kiln_program & operator=(const npu_kiln_program &) = delete;

    void destroy() {
        if (npu && hwctx != 0u) {
            (void) kiln_npu_context_destroy(npu, hwctx);
            hwctx = 0u;
        }
        if (cmd_bo)        { kiln_npu_buffer_destroy(cmd_bo);        cmd_bo        = nullptr; }
        if (batch_inst_bo) { kiln_npu_buffer_destroy(batch_inst_bo); batch_inst_bo = nullptr; }
        if (inst_bo)       { kiln_npu_buffer_destroy(inst_bo);       inst_bo       = nullptr; }
        if (pdi_bo)        { kiln_npu_buffer_destroy(pdi_bo);        pdi_bo        = nullptr; }
        batch_inst_cap = 0u;
        cached_batch_m = 0u;
        cached_words   = 0u;
        npu = nullptr;
    }
};

static int validate_compiled_pdi(const struct kiln_ir_aie2p_output * out_bin) {
    if (!out_bin || !out_bin->pdi || !out_bin->insts ||
        out_bin->pdi_size == 0u || out_bin->insts_size < 16u ||
        (out_bin->insts_size & 3u) != 0u) {
        return -EINVAL;
    }
    struct kiln_npu_pdi_partition part = {};
    int rc = kiln_npu_pdi_decode(out_bin->pdi, out_bin->pdi_size, &part);
    if (rc != 0 || !part.body || part.size < 20u) {
        return rc != 0 ? rc : -EINVAL;
    }
    size_t offset = 0u;
    size_t op_count = 0u;
    for (;;) {
        struct kiln_npu_cdo_op op = {};
        rc = kiln_npu_cdo_decode(part.body, part.size, offset, &op);
        if (rc == 1) {
            break;
        }
        if (rc != 0 || op.next_offset <= offset) {
            return rc != 0 ? rc : -EINVAL;
        }
        op_count++;
        offset = op.next_offset;
    }
    return op_count > 0u ? 0 : -EINVAL;
}

static int compile_aie2p_matvec_ir(
        uint32_t rows,
        uint32_t cols,
        uint32_t npu_cols,
        struct kiln_ir_aie2p_output * out_bin) {
    if (!out_bin || rows < 32u || cols < 32u || (rows % 32u) != 0u || (cols % 32u) != 0u) {
        return -EINVAL;
    }
    if (npu_cols != 1u && npu_cols != 2u && npu_cols != 4u && npu_cols != 8u) {
        return -EINVAL;
    }
    if (cols > KILN_AIE2P_MATVEC_MAX_K_TILE) {
        return -EINVAL;
    }
    const uint32_t depth = choose_matvec_fifo_depth(rows, cols, npu_cols);
    if (depth == 0u) {
        return -EINVAL;
    }
    const uint64_t w_elems64 = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
    const uint64_t w_tile64  = 32ULL * static_cast<uint64_t>(cols);
    if (w_elems64 > std::numeric_limits<uint32_t>::max() ||
        w_tile64  > std::numeric_limits<uint32_t>::max()) {
        return -EOVERFLOW;
    }

    kiln_ir_module * mod = kiln_ir_module_create();
    if (!mod) {
        return -ENOMEM;
    }
    kiln_ir_kernel * k = kiln_ir_kernel_create(mod, "npu_matvec_bf16", 1u, 1u, 1u);
    if (!k) {
        kiln_ir_module_destroy(mod);
        return -ENOMEM;
    }
    int rc = kiln_ir_kernel_set_npu_columns(k, npu_cols);
    if (rc != 0) {
        kiln_ir_module_destroy(mod);
        return rc;
    }

    const kiln_ir_val pw = kiln_ir_add_param(k, "w", KILN_IR_PTR_GLOBAL, KILN_IR_BF16, 1);
    const kiln_ir_val px = kiln_ir_add_param(k, "x", KILN_IR_PTR_GLOBAL, KILN_IR_BF16, 1);
    const kiln_ir_val py = kiln_ir_add_param(k, "y", KILN_IR_PTR_GLOBAL, KILN_IR_BF16, 0);

    rc = kiln_ir_param_set_shape(k, pw, static_cast<uint32_t>(w_elems64),
                                 static_cast<uint32_t>(w_tile64), depth);
    if (rc == 0) {
        rc = kiln_ir_param_set_shape(k, px, cols, cols, 1u);
    }
    if (rc == 0) {
        rc = kiln_ir_param_set_shape(k, py, rows, 32u, depth);
    }
    if (rc == 0) {
        rc = kiln_ir_npu_matvec_bf16(k, pw, px, py, rows, cols);
    }
    struct kiln_ir_diag diag = {};
    if (rc == 0) {
        rc = kiln_ir_compile_aie2p(mod, out_bin, &diag);
        if (rc != 0) {
            GGML_LOG_WARN("NPU_KILN: compile_aie2p_matvec_ir(%ux%u, cols=%u, depth=%u) failed (rc=%d): %s\n",
                          rows, cols, npu_cols, depth, rc,
                          diag.message[0] ? diag.message : "unknown");
        }
    }
    kiln_ir_module_destroy(mod);
    return rc;
}

static int compile_aie2p_vecmul_bf16_ir(
        uint32_t n_elems,
        uint32_t tile_elems,
        uint32_t npu_cols,
        struct kiln_ir_aie2p_output * out_bin) {
    if (!out_bin || n_elems == 0u || tile_elems == 0u || (tile_elems % 32u) != 0u) {
        return -EINVAL;
    }
    if (npu_cols != 1u && npu_cols != 2u && npu_cols != 4u && npu_cols != 8u) {
        return -EINVAL;
    }
    if ((n_elems % (npu_cols * tile_elems)) != 0u) {
        return -EINVAL;
    }

    kiln_ir_module * mod = kiln_ir_module_create();
    if (!mod) {
        return -ENOMEM;
    }
    kiln_ir_kernel * k = kiln_ir_kernel_create(mod, "npu_vecmul_bf16", 1u, 1u, 1u);
    if (!k) {
        kiln_ir_module_destroy(mod);
        return -ENOMEM;
    }
    int rc = kiln_ir_kernel_set_npu_columns(k, npu_cols);
    if (rc != 0) {
        kiln_ir_module_destroy(mod);
        return rc;
    }

    const kiln_ir_val pa = kiln_ir_add_param(k, "a", KILN_IR_PTR_GLOBAL, KILN_IR_BF16, 1);
    const kiln_ir_val pb = kiln_ir_add_param(k, "b", KILN_IR_PTR_GLOBAL, KILN_IR_BF16, 1);
    const kiln_ir_val pc = kiln_ir_add_param(k, "c", KILN_IR_PTR_GLOBAL, KILN_IR_BF16, 0);

    const uint32_t depth = (tile_elems * 2u * 3u * 2u <= KILN_AIE2P_MAX_TILE_RAM) ? 2u : 1u;
    rc = kiln_ir_param_set_shape(k, pa, n_elems, tile_elems, depth);
    if (rc == 0) rc = kiln_ir_param_set_shape(k, pb, n_elems, tile_elems, depth);
    if (rc == 0) rc = kiln_ir_param_set_shape(k, pc, n_elems, tile_elems, depth);
    if (rc == 0) {
        const kiln_ir_val idx = kiln_ir_builtin(k, KILN_IR_BUILTIN_LANE_ID_X);
        const kiln_ir_val va  = kiln_ir_load_global(k, pa, idx);
        const kiln_ir_val vb  = kiln_ir_load_global(k, pb, idx);
        const kiln_ir_val prod = kiln_ir_binary(k, KILN_IR_OP_MUL, va, vb);
        rc = kiln_ir_store_global(k, pc, idx, prod);
    }

    struct kiln_ir_diag diag = {};
    if (rc == 0) {
        rc = kiln_ir_compile_aie2p(mod, out_bin, &diag);
    }
    kiln_ir_module_destroy(mod);
    return rc;
}

#endif // GGML_NPU_KILN_HAS_KILN

// ============================================================================
// Backend context (strictly per-instance synchronized, zero unsync globals)
// ============================================================================

struct ggml_backend_npu_kiln_context {
    std::mutex mu;

    struct ggml_npu_kiln_device_info info  = {};
    struct ggml_npu_kiln_stats       stats = {};

#if defined(GGML_NPU_KILN_HAS_KILN) && GGML_NPU_KILN_HAS_KILN
    kiln_npu * npu = nullptr;
    std::unordered_map<std::string, std::unique_ptr<npu_kiln_program>> prog_cache;
    std::deque<std::string> prog_lru;
    // Reusable high-water SHMEM scratch BOs (w/a, x/b, y/c) to eliminate per-call
    // DRM CREATE_BO + mmap + munmap + GEM_CLOSE overhead and enable inst_bo caching.
    kiln_npu_buffer * scratch_bo[3]  = { nullptr, nullptr, nullptr };
    size_t            scratch_cap[3] = { 0u, 0u, 0u };
#endif

    ~ggml_backend_npu_kiln_context() {
#if defined(GGML_NPU_KILN_HAS_KILN) && GGML_NPU_KILN_HAS_KILN
        std::lock_guard<std::mutex> lock(mu);
        prog_cache.clear();
        prog_lru.clear();
        for (size_t i = 0; i < 3u; ++i) {
            if (scratch_bo[i]) {
                kiln_npu_buffer_destroy(scratch_bo[i]);
                scratch_bo[i]  = nullptr;
                scratch_cap[i] = 0u;
            }
        }
        if (npu) {
            kiln_npu_close(npu);
            npu = nullptr;
        }
#endif
    }
};

#if defined(GGML_NPU_KILN_HAS_KILN) && GGML_NPU_KILN_HAS_KILN

static npu_kiln_program * get_or_load_program_locked(
        ggml_backend_npu_kiln_context * ctx,
        const std::string &             key,
        const struct kiln_ir_aie2p_output * (*compile_fn)(void *, int *),
        void *                          compile_arg) {
    auto it = ctx->prog_cache.find(key);
    if (it != ctx->prog_cache.end()) {
        ctx->stats.pdi_cache_hits++;
        return it->second.get();
    }

    int compile_rc = 0;
    const struct kiln_ir_aie2p_output * compiled = compile_fn(compile_arg, &compile_rc);
    if (compile_rc != 0 || !compiled || !compiled->pdi || !compiled->insts ||
        compiled->pdi_size == 0u || compiled->insts_size == 0u ||
        (compiled->insts_size & 3u) != 0u) {
        return nullptr;
    }
    ctx->stats.pdi_compilations++;

    // Enforce bounded PDI cache capacity.
    while (ctx->prog_cache.size() >= KILN_PDI_CACHE_MAX_ENTRIES && !ctx->prog_lru.empty()) {
        const std::string evict_key = ctx->prog_lru.front();
        ctx->prog_lru.pop_front();
        ctx->prog_cache.erase(evict_key);
    }

    auto prog = std::make_unique<npu_kiln_program>();
    prog->npu     = ctx->npu;
    prog->columns = compiled->columns ? compiled->columns : 1u;

    const size_t n_words = compiled->insts_size / sizeof(uint32_t);
    prog->inst_template.resize(n_words);
    std::memcpy(prog->inst_template.data(), compiled->insts, compiled->insts_size);

    int rc = kiln_npu_buffer_create(ctx->npu, compiled->pdi_size,
                                    KILN_NPU_BUFFER_DEVICE, &prog->pdi_bo);
    if (rc != 0) {
        ctx->stats.hw_errors++;
        return nullptr;
    }
    std::memcpy(kiln_npu_buffer_map(prog->pdi_bo), compiled->pdi, compiled->pdi_size);

    rc = kiln_npu_buffer_create(ctx->npu, compiled->insts_size,
                                KILN_NPU_BUFFER_DEVICE, &prog->inst_bo);
    if (rc != 0) {
        ctx->stats.hw_errors++;
        return nullptr;
    }

    rc = kiln_npu_buffer_create(ctx->npu, 4096u, KILN_NPU_BUFFER_COMMAND, &prog->cmd_bo);
    if (rc != 0) {
        ctx->stats.hw_errors++;
        return nullptr;
    }

    rc = kiln_npu_context_create(ctx->npu, prog->columns, 0u, &prog->hwctx);
    if (rc != 0) {
        ctx->stats.hw_errors++;
        return nullptr;
    }

    struct kiln_npu_cu cu = { prog->pdi_bo, 0u };
    rc = kiln_npu_context_configure(ctx->npu, prog->hwctx, &cu, 1u);
    if (rc != 0) {
        ctx->stats.hw_errors++;
        return nullptr;
    }

    npu_kiln_program * raw = prog.get();
    ctx->prog_cache.emplace(key, std::move(prog));
    ctx->prog_lru.push_back(key);
    return raw;
}

static int ensure_scratch_bo_locked(
        ggml_backend_npu_kiln_context * ctx,
        size_t                          slot,
        size_t                          min_bytes,
        kiln_npu_buffer **              out_bo,
        bool *                          out_owned_temp) {
    if (!ctx || !ctx->npu || slot >= 3u || !out_bo || !out_owned_temp || min_bytes == 0u) {
        return -EINVAL;
    }
    *out_bo         = nullptr;
    *out_owned_temp = false;

    const size_t aligned = (min_bytes + 4095u) & ~static_cast<size_t>(4095u);
    if (aligned == 0u || aligned < min_bytes) {
        return -EOVERFLOW;
    }

    if (aligned > KILN_AIE2P_MAX_SCRATCH_BO_BYTES) {
        kiln_npu_buffer * tmp = nullptr;
        const int rc = kiln_npu_buffer_create(ctx->npu, aligned, KILN_NPU_BUFFER_SHMEM, &tmp);
        if (rc != 0) {
            return rc;
        }
        *out_bo         = tmp;
        *out_owned_temp = true;
        return 0;
    }

    if (!ctx->scratch_bo[slot] || ctx->scratch_cap[slot] < aligned) {
        if (ctx->scratch_bo[slot]) {
            kiln_npu_buffer_destroy(ctx->scratch_bo[slot]);
            ctx->scratch_bo[slot]  = nullptr;
            ctx->scratch_cap[slot] = 0u;
        }
        kiln_npu_buffer * fresh = nullptr;
        const int rc = kiln_npu_buffer_create(ctx->npu, aligned, KILN_NPU_BUFFER_SHMEM, &fresh);
        if (rc != 0) {
            return rc;
        }
        ctx->scratch_bo[slot]  = fresh;
        ctx->scratch_cap[slot] = aligned;
    }
    *out_bo = ctx->scratch_bo[slot];
    return 0;
}

// Stitch `batch_m` resolved single-row XAie legacy 0.1 transaction streams into
// one contiguous multi-row transaction stream. Each row advances its buffer DDR
// addresses by `b * row_strides[i]` and ends with OP_TCT output sync before the
// next row reprograms Shim DMA BDs, matching the AIE2P core's `.Lvector`/`.Lchunk`
// infinite loop with zero host round-trips between rows.
static int build_batched_txn_stream(
        const std::vector<uint32_t> & inst_template,
        const uint64_t                base_addrs[3],
        const uint64_t                row_strides[3],
        size_t                        batch_m,
        std::vector<uint32_t> &       out_words) {
    if (inst_template.size() < 4u || batch_m == 0u) {
        return -EINVAL;
    }

    std::vector<uint32_t> row_buf(inst_template.size());
    out_words.clear();
    out_words.reserve(inst_template.size() * batch_m);

    uint64_t total_ops = 0u;
    for (size_t b = 0u; b < batch_m; ++b) {
        uint64_t row_addrs[3] = { 0u, 0u, 0u };
        for (size_t i = 0u; i < 3u; ++i) {
            const uint64_t off = static_cast<uint64_t>(b) * row_strides[i];
            if (UINT64_MAX - base_addrs[i] < off) {
                return -ERANGE;
            }
            row_addrs[i] = base_addrs[i] + off;
        }

        std::memcpy(row_buf.data(), inst_template.data(), inst_template.size() * sizeof(uint32_t));
        size_t row_words = inst_template.size();
        const int rc = kiln_npu_transaction_resolve_ddr_patches(
                row_buf.data(), &row_words, row_addrs, 3u, UINT64_C(0x80000000));
        if (rc != 0) {
            return rc;
        }
        if (row_words < 4u || (row_buf[0] & 0xffffu) != 0x0100u) {
            return -EINVAL;
        }

        if (b == 0u) {
            out_words.insert(out_words.end(), row_buf.begin(), row_buf.begin() + 4);
        }
        out_words.insert(out_words.end(), row_buf.begin() + 4, row_buf.begin() + static_cast<ptrdiff_t>(row_words));
        total_ops += static_cast<uint64_t>(row_buf[2]);
        if (total_ops > std::numeric_limits<uint32_t>::max()) {
            return -EOVERFLOW;
        }
    }

    const uint64_t total_bytes = static_cast<uint64_t>(out_words.size()) * sizeof(uint32_t);
    if (total_bytes > std::numeric_limits<uint32_t>::max()) {
        return -EOVERFLOW;
    }
    out_words[2] = static_cast<uint32_t>(total_ops);
    out_words[3] = static_cast<uint32_t>(total_bytes);
    return 0;
}

static size_t compute_max_batch_rows(const npu_kiln_program * prog, int64_t total_rows) {
    if (!prog || total_rows <= 1) {
        return 1u;
    }
    const size_t tpl_bytes = std::max<size_t>(64u, prog->inst_template.size() * sizeof(uint32_t));
    size_t by_bytes = KILN_AIE2P_MAX_BATCH_INST_BYTES / tpl_bytes;
    if (by_bytes < 1u) {
        by_bytes = 1u;
    }
    const size_t cap = std::min<size_t>(KILN_AIE2P_MAX_BATCH_ROWS, by_bytes);
    return std::min<size_t>(static_cast<size_t>(total_rows), cap);
}

static int execute_program_3buf_batched_locked(
        ggml_backend_npu_kiln_context * ctx,
        npu_kiln_program *              prog,
        kiln_npu_buffer *               b0,
        kiln_npu_buffer *               b1,
        kiln_npu_buffer *               b2,
        const size_t                    active_bytes[3],
        const uint64_t                  row_strides[3],
        size_t                          batch_m,
        bool                            sync_b0) {
    if (!ctx || !prog || !b0 || !b1 || !b2 || batch_m == 0u) {
        return -EINVAL;
    }
    kiln_npu_buffer * bufs[3] = { b0, b1, b2 };
    uint64_t addrs[3] = { 0u, 0u, 0u };

    for (size_t i = 0; i < 3u; ++i) {
        addrs[i] = kiln_npu_buffer_device_address(bufs[i]);
        if (addrs[i] == 0u || addrs[i] == std::numeric_limits<uint64_t>::max()) {
            return -EINVAL;
        }
        const size_t bo_sz   = kiln_npu_buffer_size(bufs[i]);
        const size_t sync_sz = (active_bytes && active_bytes[i] > 0u)
                             ? std::min(active_bytes[i], bo_sz)
                             : bo_sz;
        if (i == 0u && !sync_b0) {
            continue;
        }
        int src = kiln_npu_buffer_sync(bufs[i], 0, 0u, sync_sz);
        if (src != 0) {
            return src;
        }
    }

    const bool cache_hit =
        (prog->cached_batch_m == batch_m) &&
        (prog->cached_words >= 4u) &&
        (prog->cached_addrs[0] == addrs[0]) &&
        (prog->cached_addrs[1] == addrs[1]) &&
        (prog->cached_addrs[2] == addrs[2]) &&
        (prog->cached_strides[0] == row_strides[0]) &&
        (prog->cached_strides[1] == row_strides[1]) &&
        (prog->cached_strides[2] == row_strides[2]) &&
        ((batch_m == 1u && prog->inst_bo != nullptr) ||
         (batch_m > 1u && prog->batch_inst_bo != nullptr));

    kiln_npu_buffer * active_inst_bo = (batch_m == 1u) ? prog->inst_bo : prog->batch_inst_bo;
    size_t words = prog->cached_words;

    if (!cache_hit) {
        std::vector<uint32_t> batched_words;
        int rc = build_batched_txn_stream(prog->inst_template, addrs, row_strides, batch_m, batched_words);
        if (rc != 0) {
            return rc;
        }
        words = batched_words.size();
        const size_t needed_bytes = words * sizeof(uint32_t);

        if (batch_m > 1u) {
            const size_t alloc_bytes = (needed_bytes + 4095u) & ~static_cast<size_t>(4095u);
            if (!prog->batch_inst_bo || prog->batch_inst_cap < alloc_bytes) {
                if (prog->batch_inst_bo) {
                    kiln_npu_buffer_destroy(prog->batch_inst_bo);
                    prog->batch_inst_bo  = nullptr;
                    prog->batch_inst_cap = 0u;
                }
                rc = kiln_npu_buffer_create(ctx->npu, alloc_bytes, KILN_NPU_BUFFER_DEVICE, &prog->batch_inst_bo);
                if (rc != 0) {
                    ctx->stats.hw_errors++;
                    return rc;
                }
                prog->batch_inst_cap = alloc_bytes;
            }
            active_inst_bo = prog->batch_inst_bo;
        } else {
            active_inst_bo = prog->inst_bo;
        }

        uint32_t * inst_dst = static_cast<uint32_t *>(kiln_npu_buffer_map(active_inst_bo));
        std::memcpy(inst_dst, batched_words.data(), needed_bytes);
        rc = kiln_npu_buffer_sync(active_inst_bo, 0, 0u, needed_bytes);
        if (rc != 0) {
            return rc;
        }

        prog->cached_batch_m = batch_m;
        prog->cached_words   = words;
        for (size_t i = 0u; i < 3u; ++i) {
            prog->cached_addrs[i]   = addrs[i];
            prog->cached_strides[i] = row_strides[i];
        }
    }

    uint32_t handles[4] = {
        kiln_npu_buffer_handle(active_inst_bo),
        kiln_npu_buffer_handle(b0),
        kiln_npu_buffer_handle(b1),
        kiln_npu_buffer_handle(b2),
    };

    const uint64_t inst_addr = kiln_npu_buffer_device_address(active_inst_bo);
    uint32_t reg_args[11] = {
        3u,
        0u,
        static_cast<uint32_t>(inst_addr),
        static_cast<uint32_t>(inst_addr >> 32),
        static_cast<uint32_t>(words),
        static_cast<uint32_t>(addrs[0]), static_cast<uint32_t>(addrs[0] >> 32),
        static_cast<uint32_t>(addrs[1]), static_cast<uint32_t>(addrs[1] >> 32),
        static_cast<uint32_t>(addrs[2]), static_cast<uint32_t>(addrs[2] >> 32),
    };

    int rc = kiln_npu_command_build_npu(prog->cmd_bo, active_inst_bo, 0u, reg_args, 11u);
    if (rc != 0) {
        return rc;
    }

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t seq = 0u;
    rc = kiln_npu_submit(ctx->npu, prog->hwctx, kiln_npu_buffer_handle(prog->cmd_bo),
                         handles, 4u, &seq);
    if (rc != 0) {
        ctx->stats.hw_errors++;
        return rc;
    }

    rc = kiln_npu_wait(ctx->npu, prog->hwctx, seq, KILN_NPU_WAIT_TIMEOUT_MS);
    if (rc != 0) {
        ctx->stats.hw_errors++;
        return rc;
    }

    uint32_t state = 0u;
    rc = kiln_npu_command_state(prog->cmd_bo, &state);
    if (rc != 0 || state != KILN_ERT_CMD_STATE_COMPLETE) {
        ctx->stats.hw_errors++;
        return rc != 0 ? rc : -EIO;
    }

    const size_t b2_bo_sz   = kiln_npu_buffer_size(b2);
    const size_t b2_sync_sz = (active_bytes && active_bytes[2] > 0u)
                            ? std::min(active_bytes[2], b2_bo_sz)
                            : b2_bo_sz;
    rc = kiln_npu_buffer_sync(b2, 1, 0u, b2_sync_sz);
    if (rc != 0) {
        ctx->stats.hw_errors++;
        return rc;
    }

    const auto t1 = std::chrono::steady_clock::now();
    const uint64_t elapsed_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    ctx->stats.total_hw_exec_ns += elapsed_ns;
    ctx->stats.npu_hw_dispatches++;
    return 0;
}

struct matvec_compile_req {
    uint32_t rows;
    uint32_t cols;
    uint32_t npu_cols;
    struct kiln_ir_aie2p_output out;
};

static const struct kiln_ir_aie2p_output * matvec_compile_trampoline(void * arg, int * rc_out) {
    auto * req = static_cast<matvec_compile_req *>(arg);
    *rc_out = compile_aie2p_matvec_ir(req->rows, req->cols, req->npu_cols, &req->out);
    return (*rc_out == 0) ? &req->out : nullptr;
}

struct vecmul_compile_req {
    uint32_t n_elems;
    uint32_t tile_elems;
    uint32_t npu_cols;
    struct kiln_ir_aie2p_output out;
};

static const struct kiln_ir_aie2p_output * vecmul_compile_trampoline(void * arg, int * rc_out) {
    auto * req = static_cast<vecmul_compile_req *>(arg);
    *rc_out = compile_aie2p_vecmul_bf16_ir(req->n_elems, req->tile_elems, req->npu_cols, &req->out);
    return (*rc_out == 0) ? &req->out : nullptr;
}

// Attempt real bare-metal AIE2P execution of tiled GEMM on /dev/accel/accel*.
// Returns 0 only if EVERY tile executed and completed with ERT_CMD_STATE_COMPLETE.
static int try_hw_gemm_locked(
        ggml_backend_npu_kiln_context * ctx,
        int64_t                         M,
        int64_t                         N,
        int64_t                         K,
        const void *                    x_data,
        enum ggml_npu_kiln_act_dtype    x_dtype,
        const void *                    w_data,
        enum ggml_npu_kiln_weight_dtype w_dtype,
        const float *                   w_scales,
        const float *                   bias,
        float *                         y_out) {
    if (!ctx->npu || !ctx->info.npu_online) {
        return -ENODEV;
    }

    // Tile K to <= 256 so each 32*K_tile BF16 weight tile fits strictly inside a single
    // 16 KiB AIE2P compute-tile SRAM bank (zero bank conflicts, double-buffered when N allows).
    const uint32_t k_max   = max_matvec_k_tile();
    const uint32_t k_chunk = (K <= static_cast<int64_t>(k_max))
                           ? round_up_u32(static_cast<uint32_t>(K), 32u)
                           : k_max;
    const int64_t  n_max   = static_cast<int64_t>(KILN_AIE2P_MATVEC_MAX_N_TILE);

    std::vector<float>    accum(static_cast<size_t>(M) * static_cast<size_t>(N), 0.0f);
    std::vector<uint16_t> act_bf16(static_cast<size_t>(M) * static_cast<size_t>(K));
    std::vector<uint16_t> row_bf16(static_cast<size_t>(k_chunk));

    // Convert activations once up front rather than repeating per (n0, k0) tile.
    extract_act_matrix_bf16(x_data, x_dtype, M, K, act_bf16.data());

    kiln_npu_buffer * tmp_bo[3] = { nullptr, nullptr, nullptr };
    auto release_temp_bos = [&]() {
        for (size_t i = 0; i < 3u; ++i) {
            if (tmp_bo[i]) {
                kiln_npu_buffer_destroy(tmp_bo[i]);
                tmp_bo[i] = nullptr;
            }
        }
    };

    for (int64_t n0 = 0; n0 < N; n0 += n_max) {
        const int64_t  n_rem     = std::min<int64_t>(N - n0, n_max);
        const uint32_t tile_cols = choose_npu_columns(ctx->info.array_cols, static_cast<uint32_t>(n_rem));
        const uint32_t n_align   = tile_cols * 32u;
        const uint32_t n_pad     = round_up_u32(static_cast<uint32_t>(n_rem), n_align);

        for (int64_t k0 = 0; k0 < K; k0 += static_cast<int64_t>(k_chunk)) {
            const int64_t  k_rem = std::min<int64_t>(K - k0, static_cast<int64_t>(k_chunk));
            const uint32_t k_pad = round_up_u32(static_cast<uint32_t>(k_rem), 32u);
            const uint32_t depth = choose_matvec_fifo_depth(n_pad, k_pad, tile_cols);

            const std::string key = "mv_" + std::to_string(n_pad) + "x" +
                                    std::to_string(k_pad) + "_c" + std::to_string(tile_cols) +
                                    "_d" + std::to_string(depth);

            matvec_compile_req req = {};
            req.rows     = n_pad;
            req.cols     = k_pad;
            req.npu_cols = tile_cols;

            npu_kiln_program * prog = get_or_load_program_locked(ctx, key, matvec_compile_trampoline, &req);
            kiln_ir_aie2p_output_free(&req.out);
            if (!prog) {
                release_temp_bos();
                return -EIO;
            }

            const size_t batch_limit = compute_max_batch_rows(prog, M);
            const size_t w_bytes     = static_cast<size_t>(n_pad) * static_cast<size_t>(k_pad) * sizeof(uint16_t);
            const size_t x_row_bytes = static_cast<size_t>(k_pad) * sizeof(uint16_t);
            const size_t y_row_bytes = static_cast<size_t>(n_pad) * sizeof(uint16_t);
            const size_t x_bo_bytes  = batch_limit * x_row_bytes;
            const size_t y_bo_bytes  = batch_limit * y_row_bytes;

            release_temp_bos();
            kiln_npu_buffer * w_bo = nullptr;
            kiln_npu_buffer * x_bo = nullptr;
            kiln_npu_buffer * y_bo = nullptr;
            bool own_w = false, own_x = false, own_y = false;
            int rc = ensure_scratch_bo_locked(ctx, 0u, w_bytes, &w_bo, &own_w);
            if (rc == 0) rc = ensure_scratch_bo_locked(ctx, 1u, x_bo_bytes, &x_bo, &own_x);
            if (rc == 0) rc = ensure_scratch_bo_locked(ctx, 2u, y_bo_bytes, &y_bo, &own_y);
            if (own_w) tmp_bo[0] = w_bo;
            if (own_x) tmp_bo[1] = x_bo;
            if (own_y) tmp_bo[2] = y_bo;
            if (rc != 0) {
                release_temp_bos();
                return rc;
            }

            // Pack only the [k0, k0 + k_rem) weight slice into 32-row interleaved column-major BF16 layout.
            uint16_t * w_map = static_cast<uint16_t *>(kiln_npu_buffer_map(w_bo));
            std::memset(w_map, 0, w_bytes);
            for (int64_t r = 0; r < n_rem; ++r) {
                extract_weight_row_slice_bf16(
                        w_data, w_dtype, w_scales, n0 + r, K, k0, k_rem, row_bf16.data());
                const uint32_t chunk_idx = static_cast<uint32_t>(r) / 32u;
                const uint32_t r_local   = static_cast<uint32_t>(r) % 32u;
                for (int64_t kk = 0; kk < k_rem; ++kk) {
                    const size_t dst_idx = (static_cast<size_t>(chunk_idx) * k_pad + static_cast<size_t>(kk)) * 32u + r_local;
                    w_map[dst_idx] = row_bf16[static_cast<size_t>(kk)];
                }
            }

            uint16_t * x_map = static_cast<uint16_t *>(kiln_npu_buffer_map(x_bo));
            const uint16_t * y_map = static_cast<const uint16_t *>(kiln_npu_buffer_map(y_bo));

            // Execute up to `batch_limit` M rows per single amdxdna EXEC_CMD submission
            // by packing contiguous activation rows in `x_bo` and stitching their resolved
            // XAie 0.1 Shim-DMA sequences into one batched instruction stream.
            const uint64_t row_strides[3] = { 0u, static_cast<uint64_t>(x_row_bytes), static_cast<uint64_t>(y_row_bytes) };
            for (int64_t m0 = 0; m0 < M; m0 += static_cast<int64_t>(batch_limit)) {
                const size_t batch_m = static_cast<size_t>(
                        std::min<int64_t>(M - m0, static_cast<int64_t>(batch_limit)));

                for (size_t b = 0u; b < batch_m; ++b) {
                    const int64_t m = m0 + static_cast<int64_t>(b);
                    const uint16_t * x_slice = act_bf16.data() + static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k0);
                    uint16_t * x_dst = x_map + b * static_cast<size_t>(k_pad);
                    std::memcpy(x_dst, x_slice, static_cast<size_t>(k_rem) * sizeof(uint16_t));
                    if (static_cast<size_t>(k_pad) > static_cast<size_t>(k_rem)) {
                        std::memset(x_dst + k_rem, 0, (static_cast<size_t>(k_pad) - static_cast<size_t>(k_rem)) * sizeof(uint16_t));
                    }
                }

                const size_t active_bytes[3] = { w_bytes, batch_m * x_row_bytes, batch_m * y_row_bytes };
                rc = execute_program_3buf_batched_locked(
                        ctx, prog, w_bo, x_bo, y_bo, active_bytes, row_strides, batch_m, /*sync_b0=*/ (m0 == 0));
                if (rc != 0) {
                    release_temp_bos();
                    return rc;
                }
                ctx->stats.hw_gemm_dispatches++;

                for (size_t b = 0u; b < batch_m; ++b) {
                    const int64_t m = m0 + static_cast<int64_t>(b);
                    const uint16_t * y_row = y_map + b * static_cast<size_t>(n_pad);
                    float * acc_row = accum.data() + static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n0);
                    for (int64_t r = 0; r < n_rem; ++r) {
                        acc_row[r] += bf16_to_f32(y_row[r]);
                    }
                }
            }
        }
    }
    release_temp_bos();

    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            const float b = bias ? bias[n] : 0.0f;
            y_out[m * N + n] = accum[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] + b;
        }
    }
    return 0;
}

static int try_hw_rmsnorm_locked(
        ggml_backend_npu_kiln_context * ctx,
        int64_t                         M,
        int64_t                         D,
        const float *                   x_in,
        const float *                   weight,
        float                           eps,
        float *                         y_out) {
    if (!ctx->npu || !ctx->info.npu_online) {
        return -ENODEV;
    }
    if (D > 65536) {
        return -ENOTSUP;
    }
    const uint32_t npu_cols   = choose_npu_columns(ctx->info.array_cols, static_cast<uint32_t>(D));
    const uint32_t tile_elems = 32u;
    const uint32_t d_align    = npu_cols * tile_elems;
    const uint32_t d_pad      = round_up_u32(static_cast<uint32_t>(D), d_align);

    const std::string key = "vmul_" + std::to_string(d_pad) + "_c" + std::to_string(npu_cols);
    vecmul_compile_req req = {};
    req.n_elems    = d_pad;
    req.tile_elems = tile_elems;
    req.npu_cols   = npu_cols;

    npu_kiln_program * prog = get_or_load_program_locked(ctx, key, vecmul_compile_trampoline, &req);
    kiln_ir_aie2p_output_free(&req.out);
    if (!prog) {
        return -EIO;
    }

    const size_t batch_limit = compute_max_batch_rows(prog, M);
    const size_t vec_bytes   = static_cast<size_t>(d_pad) * sizeof(uint16_t);
    const size_t bo_bytes    = batch_limit * vec_bytes;

    kiln_npu_buffer * a_bo = nullptr;
    kiln_npu_buffer * b_bo = nullptr;
    kiln_npu_buffer * c_bo = nullptr;
    bool own_a = false, own_b = false, own_c = false;
    int rc = ensure_scratch_bo_locked(ctx, 0u, bo_bytes, &a_bo, &own_a);
    if (rc == 0) rc = ensure_scratch_bo_locked(ctx, 1u, bo_bytes, &b_bo, &own_b);
    if (rc == 0) rc = ensure_scratch_bo_locked(ctx, 2u, bo_bytes, &c_bo, &own_c);
    auto release_temp = [&]() {
        if (own_c && c_bo) { kiln_npu_buffer_destroy(c_bo); c_bo = nullptr; }
        if (own_b && b_bo) { kiln_npu_buffer_destroy(b_bo); b_bo = nullptr; }
        if (own_a && a_bo) { kiln_npu_buffer_destroy(a_bo); a_bo = nullptr; }
    };
    if (rc != 0) {
        release_temp();
        return rc;
    }

    uint16_t * a_map       = static_cast<uint16_t *>(kiln_npu_buffer_map(a_bo));
    uint16_t * b_map       = static_cast<uint16_t *>(kiln_npu_buffer_map(b_bo));
    const uint16_t * c_map = static_cast<const uint16_t *>(kiln_npu_buffer_map(c_bo));

    const uint64_t row_strides[3] = {
        static_cast<uint64_t>(vec_bytes),
        static_cast<uint64_t>(vec_bytes),
        static_cast<uint64_t>(vec_bytes),
    };

    for (int64_t m0 = 0; m0 < M; m0 += static_cast<int64_t>(batch_limit)) {
        const size_t batch_m = static_cast<size_t>(
                std::min<int64_t>(M - m0, static_cast<int64_t>(batch_limit)));
        const size_t batch_bytes = batch_m * vec_bytes;

        std::memset(a_map, 0, batch_bytes);
        std::memset(b_map, 0, batch_bytes);
        for (size_t b = 0u; b < batch_m; ++b) {
            const int64_t m = m0 + static_cast<int64_t>(b);
            const float * x_row = x_in + m * D;
            double sum_sq = 0.0;
            for (int64_t d = 0; d < D; ++d) {
                sum_sq += static_cast<double>(x_row[d]) * static_cast<double>(x_row[d]);
            }
            const float inv_rms = static_cast<float>(
                    1.0 / std::sqrt(sum_sq / static_cast<double>(D) + static_cast<double>(eps)));

            uint16_t * a_dst = a_map + b * static_cast<size_t>(d_pad);
            uint16_t * b_dst = b_map + b * static_cast<size_t>(d_pad);
            for (int64_t d = 0; d < D; ++d) {
                a_dst[d] = f32_to_bf16_rne(x_row[d]);
                const float w = weight ? weight[d] : 1.0f;
                b_dst[d] = f32_to_bf16_rne(w * inv_rms);
            }
        }

        const size_t active_bytes[3] = { batch_bytes, batch_bytes, batch_bytes };
        rc = execute_program_3buf_batched_locked(
                ctx, prog, a_bo, b_bo, c_bo, active_bytes, row_strides, batch_m, /*sync_b0=*/ true);
        if (rc != 0) {
            release_temp();
            return rc;
        }
        ctx->stats.hw_rmsnorm_dispatches++;

        for (size_t b = 0u; b < batch_m; ++b) {
            const int64_t m = m0 + static_cast<int64_t>(b);
            const uint16_t * c_src = c_map + b * static_cast<size_t>(d_pad);
            float * y_row = y_out + m * D;
            for (int64_t d = 0; d < D; ++d) {
                y_row[d] = bf16_to_f32(c_src[d]);
            }
        }
    }

    release_temp();
    return 0;
}

#endif // GGML_NPU_KILN_HAS_KILN

// ============================================================================
// Exact tiled CPU fallback implementations (honestly accounted)
// ============================================================================

static void cpu_fallback_gemm(
        int64_t                         M,
        int64_t                         N,
        int64_t                         K,
        const void *                    x_data,
        enum ggml_npu_kiln_act_dtype    x_dtype,
        const void *                    w_data,
        enum ggml_npu_kiln_weight_dtype w_dtype,
        const float *                   w_scales,
        const float *                   bias,
        float *                         y_out) {
    std::vector<float> act_f32(static_cast<size_t>(M) * static_cast<size_t>(K));
    for (int64_t m = 0; m < M; ++m) {
        extract_act_row_f32(x_data, x_dtype, m, K, act_f32.data() + static_cast<size_t>(m) * static_cast<size_t>(K));
    }

    std::vector<float> w_row(static_cast<size_t>(K));
    for (int64_t n = 0; n < N; ++n) {
        extract_weight_row_f32(w_data, w_dtype, w_scales, n, K, w_row.data());
        const float b = bias ? bias[n] : 0.0f;
        for (int64_t m = 0; m < M; ++m) {
            const float * a_row = act_f32.data() + static_cast<size_t>(m) * static_cast<size_t>(K);
            double acc = static_cast<double>(b);
            for (int64_t k = 0; k < K; ++k) {
                acc += static_cast<double>(a_row[k]) * static_cast<double>(w_row[static_cast<size_t>(k)]);
            }
            y_out[m * N + n] = static_cast<float>(acc);
        }
    }
}

static void cpu_fallback_rmsnorm(
        int64_t       M,
        int64_t       D,
        const float * x_in,
        const float * weight,
        float         eps,
        float *       y_out) {
    for (int64_t m = 0; m < M; ++m) {
        const float * x_row = x_in + m * D;
        float *       y_row = y_out + m * D;
        double sum_sq = 0.0;
        for (int64_t d = 0; d < D; ++d) {
            sum_sq += static_cast<double>(x_row[d]) * static_cast<double>(x_row[d]);
        }
        const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(D) + static_cast<double>(eps));
        for (int64_t d = 0; d < D; ++d) {
            const double w = weight ? static_cast<double>(weight[d]) : 1.0;
            y_row[d] = static_cast<float>(static_cast<double>(x_row[d]) * inv_rms * w);
        }
    }
}

static void cpu_fallback_dcbox_score(
        int64_t       n_boxes,
        int64_t       D,
        const float * query,
        const float * k_min,
        const float * k_max,
        float *       scores_out) {
    for (int64_t b = 0; b < n_boxes; ++b) {
        const float * b_min = k_min + b * D;
        const float * b_max = k_max + b * D;
        double acc = 0.0;
        for (int64_t d = 0; d < D; ++d) {
            const double q   = static_cast<double>(query[d]);
            const double plo = q * static_cast<double>(b_min[d]);
            const double phi = q * static_cast<double>(b_max[d]);
            acc += (plo > phi) ? plo : phi;
        }
        scores_out[b] = static_cast<float>(acc);
    }
}

// ============================================================================
// GGML Backend Buffer Type / Buffer / Device / Registry wiring
// ============================================================================

static ggml_guid_t ggml_backend_npu_kiln_guid(void) {
    static ggml_guid guid = {
        0x4b, 0x49, 0x4c, 0x4e, 0x58, 0x44, 0x4e, 0x41,
        0x32, 0x41, 0x49, 0x45, 0x32, 0x50, 0x00, 0x01
    };
    return &guid;
}

static const char * npu_kiln_buft_get_name(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return "NPU_KILN";
}

static void npu_kiln_buf_free(ggml_backend_buffer_t buffer) {
    if (buffer && buffer->context) {
        std::free(buffer->context);
        buffer->context = nullptr;
    }
}

static void * npu_kiln_buf_get_base(ggml_backend_buffer_t buffer) {
    return buffer ? buffer->context : nullptr;
}

static void npu_kiln_buf_set_tensor(
        ggml_backend_buffer_t buffer, struct ggml_tensor * tensor,
        const void * data, size_t offset, size_t size) {
    GGML_UNUSED(buffer);
    std::memcpy(static_cast<char *>(tensor->data) + offset, data, size);
}

static void npu_kiln_buf_get_tensor(
        ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor,
        void * data, size_t offset, size_t size) {
    GGML_UNUSED(buffer);
    std::memcpy(data, static_cast<const char *>(tensor->data) + offset, size);
}

static bool npu_kiln_buf_cpy_tensor(
        ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_UNUSED(buffer);
    if (ggml_backend_buffer_is_host(src->buffer)) {
        std::memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;
}

static void npu_kiln_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    if (buffer && buffer->context && buffer->size > 0u) {
        std::memset(buffer->context, value, buffer->size);
    }
}

static const struct ggml_backend_buffer_i npu_kiln_buf_i = {
    /* .free_buffer   = */ npu_kiln_buf_free,
    /* .get_base      = */ npu_kiln_buf_get_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ nullptr,
    /* .set_tensor    = */ npu_kiln_buf_set_tensor,
    /* .get_tensor    = */ npu_kiln_buf_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ npu_kiln_buf_cpy_tensor,
    /* .clear         = */ npu_kiln_buf_clear,
    /* .reset         = */ nullptr,
    /* .set_tensor_n  = */ nullptr,
    /* .get_tensor_n  = */ nullptr,
    /* .cpy_tensor_n  = */ nullptr,
};

static const struct ggml_backend_buffer_i npu_kiln_buf_from_ptr_i = {
    /* .free_buffer   = */ nullptr,
    /* .get_base      = */ npu_kiln_buf_get_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ nullptr,
    /* .set_tensor    = */ npu_kiln_buf_set_tensor,
    /* .get_tensor    = */ npu_kiln_buf_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ npu_kiln_buf_cpy_tensor,
    /* .clear         = */ npu_kiln_buf_clear,
    /* .reset         = */ nullptr,
    /* .set_tensor_n  = */ nullptr,
    /* .get_tensor_n  = */ nullptr,
    /* .cpy_tensor_n  = */ nullptr,
};

static ggml_backend_buffer_t npu_kiln_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    const size_t alloc_size = size > 0u ? ((size + 63u) & ~static_cast<size_t>(63u)) : 64u;
    void * data = nullptr;
    if (posix_memalign(&data, 64u, alloc_size) != 0 || !data) {
        return nullptr;
    }
    return ggml_backend_buffer_init(buft, npu_kiln_buf_i, data, size);
}

static size_t npu_kiln_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return 64u;
}

static bool npu_kiln_buft_is_host(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return true;
}

static const struct ggml_backend_buffer_type_i npu_kiln_buft_i = {
    /* .get_name         = */ npu_kiln_buft_get_name,
    /* .alloc_buffer     = */ npu_kiln_buft_alloc_buffer,
    /* .alloc_buffer_n   = */ nullptr,
    /* .get_alignment    = */ npu_kiln_buft_get_alignment,
    /* .get_max_size     = */ nullptr,
    /* .get_alloc_size   = */ nullptr,
    /* .get_alloc_size_n = */ nullptr,
    /* .is_host          = */ npu_kiln_buft_is_host,
};

static ggml_backend_buffer_type_t npu_kiln_get_default_buft(void) {
    static struct ggml_backend_buffer_type buft = {
        /* .iface   = */ npu_kiln_buft_i,
        /* .device  = */ nullptr,
        /* .context = */ nullptr,
    };
    return &buft;
}

static const char * npu_kiln_backend_get_name(ggml_backend_t backend) {
    GGML_UNUSED(backend);
    return "NPU_KILN";
}

static void npu_kiln_backend_free(ggml_backend_t backend) {
    if (!backend) {
        return;
    }
    auto * ctx = static_cast<ggml_backend_npu_kiln_context *>(backend->context);
    delete ctx;
    delete backend;
}

static enum ggml_status npu_kiln_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    if (!backend || !cgraph) {
        return GGML_STATUS_FAILED;
    }

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        struct ggml_tensor * node = cgraph->nodes[i];
        switch (node->op) {
            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
                break;

            case GGML_OP_MUL_MAT: {
                const struct ggml_tensor * src0 = node->src[0]; // weights [K, N]
                const struct ggml_tensor * src1 = node->src[1]; // activations [K, M]
                if (!src0 || !src1 || src1->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32) {
                    return GGML_STATUS_FAILED;
                }
                const int64_t K = src0->ne[0];
                const int64_t N = src0->ne[1];
                const int64_t M = src1->ne[1];

                std::vector<float> deq_w;
                const void * w_ptr = src0->data;
                enum ggml_npu_kiln_weight_dtype w_dtype = GGML_NPU_KILN_W_FP32;
                if (src0->type == GGML_TYPE_BF16) {
                    w_dtype = GGML_NPU_KILN_W_BF16;
                } else if (src0->type != GGML_TYPE_F32) {
                    const auto * traits = ggml_get_type_traits(src0->type);
                    if (!traits || !traits->to_float) {
                        return GGML_STATUS_FAILED;
                    }
                    size_t nk = 0u;
                    if (!safe_mul_size(static_cast<size_t>(N), static_cast<size_t>(K), &nk)) {
                        return GGML_STATUS_FAILED;
                    }
                    deq_w.resize(nk);
                    for (int64_t r = 0; r < N; ++r) {
                        const void * row = static_cast<const char *>(src0->data) + r * src0->nb[1];
                        traits->to_float(row, deq_w.data() + static_cast<size_t>(r) * static_cast<size_t>(K), K);
                    }
                    w_ptr = deq_w.data();
                }

                for (int64_t i3 = 0; i3 < src1->ne[3]; ++i3) {
                    for (int64_t i2 = 0; i2 < src1->ne[2]; ++i2) {
                        const float * x_ptr = reinterpret_cast<const float *>(
                                static_cast<const char *>(src1->data) + i3 * src1->nb[3] + i2 * src1->nb[2]);
                        float * y_ptr = reinterpret_cast<float *>(
                                static_cast<char *>(node->data) + i3 * node->nb[3] + i2 * node->nb[2]);
                        const int rc = ggml_backend_npu_kiln_gemm(
                                backend, M, N, K,
                                x_ptr, GGML_NPU_KILN_ACT_FP32,
                                w_ptr, w_dtype,
                                nullptr, nullptr, y_ptr, nullptr);
                        if (rc != 0) {
                            return GGML_STATUS_FAILED;
                        }
                    }
                }
                break;
            }

            case GGML_OP_RMS_NORM: {
                const struct ggml_tensor * src0 = node->src[0];
                if (!src0 || src0->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32) {
                    return GGML_STATUS_FAILED;
                }
                float eps = 1e-5f;
                std::memcpy(&eps, node->op_params, sizeof(float));
                const int64_t D = src0->ne[0];
                const int64_t M = ggml_nrows(src0);
                const int rc = ggml_backend_npu_kiln_rmsnorm(
                        backend, M, D,
                        static_cast<const float *>(src0->data),
                        nullptr, eps,
                        static_cast<float *>(node->data),
                        nullptr);
                if (rc != 0) {
                    return GGML_STATUS_FAILED;
                }
                break;
            }

            case GGML_OP_ADD:
            case GGML_OP_MUL: {
                const struct ggml_tensor * s0 = node->src[0];
                const struct ggml_tensor * s1 = node->src[1];
                if (!s0 || !s1 || s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32) {
                    return GGML_STATUS_FAILED;
                }
                const bool is_mul = (node->op == GGML_OP_MUL);
                for (int64_t i3 = 0; i3 < node->ne[3]; ++i3) {
                    for (int64_t i2 = 0; i2 < node->ne[2]; ++i2) {
                        for (int64_t i1 = 0; i1 < node->ne[1]; ++i1) {
                            const float * p0 = reinterpret_cast<const float *>(
                                    static_cast<const char *>(s0->data) + i3 * s0->nb[3] + i2 * s0->nb[2] + i1 * s0->nb[1]);
                            const int64_t j3 = (s1->ne[3] == 1) ? 0 : i3;
                            const int64_t j2 = (s1->ne[2] == 1) ? 0 : i2;
                            const int64_t j1 = (s1->ne[1] == 1) ? 0 : i1;
                            const float * p1 = reinterpret_cast<const float *>(
                                    static_cast<const char *>(s1->data) + j3 * s1->nb[3] + j2 * s1->nb[2] + j1 * s1->nb[1]);
                            float * pd = reinterpret_cast<float *>(
                                    static_cast<char *>(node->data) + i3 * node->nb[3] + i2 * node->nb[2] + i1 * node->nb[1]);
                            for (int64_t i0 = 0; i0 < node->ne[0]; ++i0) {
                                const int64_t j0 = (s1->ne[0] == 1) ? 0 : i0;
                                pd[i0] = is_mul ? (p0[i0] * p1[j0]) : (p0[i0] + p1[j0]);
                            }
                        }
                    }
                }
                break;
            }

            default:
                return GGML_STATUS_FAILED;
        }
    }

    return GGML_STATUS_SUCCESS;
}

static const struct ggml_backend_i npu_kiln_backend_i = {
    /* .get_name            = */ npu_kiln_backend_get_name,
    /* .free                = */ npu_kiln_backend_free,
    /* .set_tensor_async    = */ nullptr,
    /* .get_tensor_async    = */ nullptr,
    /* .set_tensor_2d_async = */ nullptr,
    /* .get_tensor_2d_async = */ nullptr,
    /* .cpy_tensor_async    = */ nullptr,
    /* .synchronize         = */ nullptr,
    /* .graph_plan_create   = */ nullptr,
    /* .graph_plan_free     = */ nullptr,
    /* .graph_plan_update   = */ nullptr,
    /* .graph_plan_compute  = */ nullptr,
    /* .graph_compute       = */ npu_kiln_graph_compute,
    /* .event_record        = */ nullptr,
    /* .event_wait          = */ nullptr,
    /* .graph_optimize      = */ nullptr,
};

static const char * npu_kiln_dev_get_name(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return "NPU_KILN";
}

static const char * npu_kiln_dev_get_description(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return "AMD XDNA2 NPU (bare-metal kiln_npu)";
}

// Thread-safe cached default-device probe to avoid per-node /dev/accel open/ioctl/close
// storms during GGML graph placement passes (offload_op, get_memory, get_device_count).
// Direct callers of ggml_backend_npu_kiln_probe() continue to perform a live probe.
static const struct ggml_npu_kiln_device_info & get_cached_default_probe_info(void) {
    static std::once_flag once;
    static struct ggml_npu_kiln_device_info cached = {};
    std::call_once(once, []() {
        (void) ggml_backend_npu_kiln_probe(nullptr, &cached);
    });
    return cached;
}

static void npu_kiln_dev_get_memory(ggml_backend_dev_t dev, size_t * free_mem, size_t * total_mem) {
    GGML_UNUSED(dev);
    const struct ggml_npu_kiln_device_info & info = get_cached_default_probe_info();
    if (free_mem)  *free_mem  = static_cast<size_t>(info.sram_total_bytes);
    if (total_mem) *total_mem = static_cast<size_t>(info.sram_total_bytes);
}

static enum ggml_backend_dev_type npu_kiln_dev_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

static void npu_kiln_dev_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = npu_kiln_dev_get_name(dev);
    props->description = npu_kiln_dev_get_description(dev);
    props->type        = npu_kiln_dev_get_type(dev);
    npu_kiln_dev_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps.async                 = false;
    props->caps.host_buffer           = true;
    props->caps.buffer_from_host_ptr  = true;
    props->caps.events                = false;
}

static ggml_backend_t npu_kiln_dev_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(dev);
    return ggml_backend_npu_kiln_init(params && params[0] ? params : nullptr);
}

static ggml_backend_buffer_type_t npu_kiln_dev_get_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return npu_kiln_get_default_buft();
}

static ggml_backend_buffer_t npu_kiln_dev_buf_from_host_ptr(
        ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_UNUSED(dev);
    GGML_UNUSED(max_tensor_size);
    return ggml_backend_buffer_init(npu_kiln_get_default_buft(), npu_kiln_buf_from_ptr_i, ptr, size);
}

static bool npu_kiln_dev_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    GGML_UNUSED(dev);
    if (!op) {
        return false;
    }
    const char * env_disable = std::getenv("GGML_NPU_DISABLE");
    if (env_disable && env_disable[0] != '\0' && std::strcmp(env_disable, "0") != 0) {
        return false;
    }
    const char * env_enable = std::getenv("GGML_NPU_ENABLE");
    if (!env_enable || env_enable[0] == '\0' || std::strcmp(env_enable, "0") == 0) {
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
            return op->src[0] && op->src[1] &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op->src[1]);
        case GGML_OP_RMS_NORM:
            return op->src[0] && op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_ADD:
        case GGML_OP_MUL:
            return op->src[0] && op->src[1] &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32;
        default:
            return false;
    }
}

static bool npu_kiln_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(dev);
    return buft && ggml_backend_buft_is_host(buft);
}

static bool npu_kiln_dev_offload_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    if (!npu_kiln_dev_supports_op(dev, op)) {
        return false;
    }
    const struct ggml_npu_kiln_device_info & info = get_cached_default_probe_info();
    if (!info.npu_online) {
        return false;
    }
    return op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_RMS_NORM;
}

static const struct ggml_backend_device_i npu_kiln_device_i = {
    /* .get_name             = */ npu_kiln_dev_get_name,
    /* .get_description      = */ npu_kiln_dev_get_description,
    /* .get_memory           = */ npu_kiln_dev_get_memory,
    /* .get_type             = */ npu_kiln_dev_get_type,
    /* .get_props            = */ npu_kiln_dev_get_props,
    /* .init_backend         = */ npu_kiln_dev_init_backend,
    /* .get_buffer_type      = */ npu_kiln_dev_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ npu_kiln_dev_buf_from_host_ptr,
    /* .supports_op          = */ npu_kiln_dev_supports_op,
    /* .supports_buft        = */ npu_kiln_dev_supports_buft,
    /* .offload_op           = */ npu_kiln_dev_offload_op,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

static const char * npu_kiln_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return "NPU_KILN";
}

static size_t npu_kiln_reg_get_device_count(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    const struct ggml_npu_kiln_device_info & info = get_cached_default_probe_info();
    return info.npu_online ? 1u : 0u;
}

static ggml_backend_reg_t npu_kiln_get_reg(void);

static ggml_backend_dev_t npu_kiln_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_UNUSED(reg);
    GGML_UNUSED(index);
    static struct ggml_backend_device dev = {
        /* .iface   = */ npu_kiln_device_i,
        /* .reg     = */ npu_kiln_get_reg(),
        /* .context = */ nullptr,
    };
    return &dev;
}

static const struct ggml_backend_reg_i npu_kiln_reg_i = {
    /* .get_name         = */ npu_kiln_reg_get_name,
    /* .get_device_count = */ npu_kiln_reg_get_device_count,
    /* .get_device       = */ npu_kiln_reg_get_device,
    /* .get_proc_address = */ nullptr,
};

static ggml_backend_reg_t npu_kiln_get_reg(void) {
    static struct ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ npu_kiln_reg_i,
        /* .context     = */ nullptr,
    };
    return &reg;
}

} // namespace

// ============================================================================
// Public C API
// ============================================================================

bool ggml_backend_npu_kiln_probe(
        const char * device_path,
        struct ggml_npu_kiln_device_info * out_info) {
    struct ggml_npu_kiln_device_info local = {};
    local.sram_tile_bytes = KILN_AIE2P_TILE_DM_BYTES;

#if defined(GGML_NPU_KILN_HAS_KILN) && GGML_NPU_KILN_HAS_KILN
    kiln_npu * npu = nullptr;
    const int open_rc = kiln_npu_open(&npu, (device_path && device_path[0]) ? device_path : nullptr);
    if (open_rc == 0 && npu != nullptr) {
        local.npu_present = true;
        struct kiln_npu_info kinfo = {};
        if (kiln_npu_info(npu, &kinfo) == 0 && kinfo.aie_cols > 0u && kinfo.aie_rows > 0u) {
            local.npu_online       = true;
            std::snprintf(local.device_path, sizeof(local.device_path), "%s", kinfo.node);
            std::snprintf(local.pci_slot, sizeof(local.pci_slot), "%s", kinfo.pci_slot);
            local.pci_device       = kinfo.pci_device;
            local.array_cols       = kinfo.aie_cols;
            local.array_rows       = kinfo.aie_rows;
            local.aie_major        = kinfo.aie_major;
            local.aie_minor        = kinfo.aie_minor;
            local.clock_max_mhz    = kinfo.clock_max_mhz;
            local.peak_tops        = kinfo.tops_max;
            local.sram_total_bytes = compute_array_sram_bytes(kinfo.aie_cols, kinfo.aie_rows);
        }
        kiln_npu_close(npu);
    }
#else
    GGML_UNUSED(device_path);
#endif

    if (out_info) {
        *out_info = local;
    }
    return local.npu_online;
}

ggml_backend_t ggml_backend_npu_kiln_init(const char * device_path) {
    auto * ctx = new (std::nothrow) ggml_backend_npu_kiln_context();
    if (!ctx) {
        return nullptr;
    }

    ctx->info.sram_tile_bytes = KILN_AIE2P_TILE_DM_BYTES;

#if defined(GGML_NPU_KILN_HAS_KILN) && GGML_NPU_KILN_HAS_KILN
    const char * node = (device_path && device_path[0]) ? device_path : nullptr;
    if (kiln_npu_open(&ctx->npu, node) == 0 && ctx->npu != nullptr) {
        ctx->info.npu_present = true;
        struct kiln_npu_info kinfo = {};
        if (kiln_npu_info(ctx->npu, &kinfo) == 0 && kinfo.aie_cols > 0u && kinfo.aie_rows > 0u) {
            ctx->info.npu_online       = true;
            std::snprintf(ctx->info.device_path, sizeof(ctx->info.device_path), "%s", kinfo.node);
            std::snprintf(ctx->info.pci_slot, sizeof(ctx->info.pci_slot), "%s", kinfo.pci_slot);
            ctx->info.pci_device       = kinfo.pci_device;
            ctx->info.array_cols       = kinfo.aie_cols;
            ctx->info.array_rows       = kinfo.aie_rows;
            ctx->info.aie_major        = kinfo.aie_major;
            ctx->info.aie_minor        = kinfo.aie_minor;
            ctx->info.clock_max_mhz    = kinfo.clock_max_mhz;
            ctx->info.peak_tops        = kinfo.tops_max;
            ctx->info.sram_total_bytes = compute_array_sram_bytes(kinfo.aie_cols, kinfo.aie_rows);
            GGML_LOG_INFO("NPU_KILN: opened %s (%ux%u AIE2P, %llu TOPS max, %llu KiB SRAM)\n",
                          ctx->info.device_path,
                          static_cast<unsigned>(ctx->info.array_cols),
                          static_cast<unsigned>(ctx->info.array_rows),
                          static_cast<unsigned long long>(ctx->info.peak_tops),
                          static_cast<unsigned long long>(ctx->info.sram_total_bytes / 1024ULL));
        } else {
            kiln_npu_close(ctx->npu);
            ctx->npu = nullptr;
        }
    }
#else
    GGML_UNUSED(device_path);
#endif

    auto * backend = new (std::nothrow) ggml_backend {
        /* .guid    = */ ggml_backend_npu_kiln_guid(),
        /* .iface   = */ npu_kiln_backend_i,
        /* .device  = */ npu_kiln_reg_get_device(npu_kiln_get_reg(), 0u),
        /* .context = */ ctx,
    };
    if (!backend) {
        delete ctx;
        return nullptr;
    }
    return backend;
}

bool ggml_backend_npu_kiln_is_kiln(ggml_backend_t backend) {
    return backend != nullptr && ggml_guid_matches(backend->guid, ggml_backend_npu_kiln_guid());
}

bool ggml_backend_npu_kiln_get_info(
        ggml_backend_t backend,
        struct ggml_npu_kiln_device_info * out_info) {
    if (!ggml_backend_npu_kiln_is_kiln(backend) || !out_info) {
        return false;
    }
    auto * ctx = static_cast<ggml_backend_npu_kiln_context *>(backend->context);
    std::lock_guard<std::mutex> lock(ctx->mu);
    *out_info = ctx->info;
    return true;
}

bool ggml_backend_npu_kiln_get_stats(
        ggml_backend_t backend,
        struct ggml_npu_kiln_stats * out_stats) {
    if (!ggml_backend_npu_kiln_is_kiln(backend) || !out_stats) {
        return false;
    }
    auto * ctx = static_cast<ggml_backend_npu_kiln_context *>(backend->context);
    std::lock_guard<std::mutex> lock(ctx->mu);
    *out_stats = ctx->stats;
    return true;
}

int ggml_backend_npu_kiln_compile_matvec_pdi(
        uint32_t rows,
        uint32_t cols,
        uint32_t npu_cols,
        size_t * out_pdi_bytes,
        size_t * out_insts_bytes) {
    if (out_pdi_bytes)   *out_pdi_bytes   = 0u;
    if (out_insts_bytes) *out_insts_bytes = 0u;

#if defined(GGML_NPU_KILN_HAS_KILN) && GGML_NPU_KILN_HAS_KILN
    if (rows < 32u || cols < 32u || (rows % 32u) != 0u || (cols % 32u) != 0u) {
        return -EINVAL;
    }
    if (npu_cols != 1u && npu_cols != 2u && npu_cols != 4u && npu_cols != 8u) {
        return -EINVAL;
    }

    // Clamp columns down to the largest power-of-2 <= npu_cols that evenly
    // divides rows/32 so small-N projections (e.g. 128x512 on an 8-col array)
    // compile cleanly to the exact active column subset.
    uint32_t eff_cols = npu_cols;
    while (eff_cols > 1u && (rows % (eff_cols * 32u)) != 0u) {
        eff_cols >>= 1;
    }

    // Select bank-fitting AIE2P tile dimensions matching try_hw_gemm_locked():
    //   k_tile <= 256 (32 * k_tile * 2 B <= 16 KiB single-bank limit)
    //   n_tile <= 4096 aligned to eff_cols * 32
    const uint32_t k_tile  = std::min<uint32_t>(cols, KILN_AIE2P_MATVEC_MAX_K_TILE);
    const uint32_t n_align = eff_cols * 32u;
    uint32_t       n_tile  = std::min<uint32_t>(rows, KILN_AIE2P_MATVEC_MAX_N_TILE);
    n_tile = std::max<uint32_t>((n_tile / n_align) * n_align, n_align);

    struct kiln_ir_aie2p_output out = {};
    int rc = compile_aie2p_matvec_ir(n_tile, k_tile, eff_cols, &out);
    if (rc != 0) {
        return rc;
    }
    rc = validate_compiled_pdi(&out);
    if (rc != 0) {
        kiln_ir_aie2p_output_free(&out);
        return rc;
    }

    // Verify the compiled XAie 0.1 transaction stream cleanly stitches into a
    // batched M=64 multi-row transaction stream (zero patch or header errors).
    {
        const size_t n_words = out.insts_size / sizeof(uint32_t);
        std::vector<uint32_t> tpl(n_words);
        std::memcpy(tpl.data(), out.insts, out.insts_size);
        const uint64_t dummy_addrs[3] = {
            UINT64_C(0x10000000),
            UINT64_C(0x20000000),
            UINT64_C(0x30000000),
        };
        const uint64_t dummy_strides[3] = {
            0u,
            static_cast<uint64_t>(k_tile) * sizeof(uint16_t),
            static_cast<uint64_t>(n_tile) * sizeof(uint16_t),
        };
        std::vector<uint32_t> batched_1;
        std::vector<uint32_t> batched_64;
        rc = build_batched_txn_stream(tpl, dummy_addrs, dummy_strides, 1u, batched_1);
        if (rc == 0) {
            rc = build_batched_txn_stream(tpl, dummy_addrs, dummy_strides, KILN_AIE2P_MAX_BATCH_ROWS, batched_64);
        }
        if (rc == 0) {
            const uint64_t expected_ops = static_cast<uint64_t>(batched_1[2]) * KILN_AIE2P_MAX_BATCH_ROWS;
            const size_t   expected_words = 4u + (batched_1.size() - 4u) * KILN_AIE2P_MAX_BATCH_ROWS;
            if (batched_64.size() != expected_words ||
                batched_64[2] != static_cast<uint32_t>(expected_ops) ||
                batched_64[3] != static_cast<uint32_t>(expected_words * sizeof(uint32_t)) ||
                batched_64[3] > KILN_AIE2P_MAX_BATCH_INST_BYTES) {
                rc = -EINVAL;
            }
        }
        if (rc != 0) {
            kiln_ir_aie2p_output_free(&out);
            return rc;
        }
    }

    if (out_pdi_bytes)   *out_pdi_bytes   = out.pdi_size;
    if (out_insts_bytes) *out_insts_bytes = out.insts_size;
    kiln_ir_aie2p_output_free(&out);
    return 0;
#else
    GGML_UNUSED(rows);
    GGML_UNUSED(cols);
    GGML_UNUSED(npu_cols);
    return -ENOTSUP;
#endif
}

int ggml_backend_npu_kiln_gemm(
        ggml_backend_t                  backend,
        int64_t                         M,
        int64_t                         N,
        int64_t                         K,
        const void *                    x_data,
        enum ggml_npu_kiln_act_dtype    x_dtype,
        const void *                    w_data,
        enum ggml_npu_kiln_weight_dtype w_dtype,
        const float *                   w_scales,
        const float *                   bias,
        float *                         y_out,
        bool *                          out_used_hw) {
    if (out_used_hw) {
        *out_used_hw = false;
    }
    if (!ggml_backend_npu_kiln_is_kiln(backend) || !x_data || !w_data || !y_out) {
        return -EINVAL;
    }
    if (M <= 0 || N <= 0 || K <= 0) {
        return -EINVAL;
    }
    size_t mk = 0u, nk = 0u, mn = 0u;
    if (!safe_mul_size(static_cast<size_t>(M), static_cast<size_t>(K), &mk) ||
        !safe_mul_size(static_cast<size_t>(N), static_cast<size_t>(K), &nk) ||
        !safe_mul_size(static_cast<size_t>(M), static_cast<size_t>(N), &mn) ||
        mk > KILN_MAX_MATRIX_ELEMS || nk > KILN_MAX_MATRIX_ELEMS || mn > KILN_MAX_MATRIX_ELEMS) {
        return -EOVERFLOW;
    }

    auto * ctx = static_cast<ggml_backend_npu_kiln_context *>(backend->context);
    std::lock_guard<std::mutex> lock(ctx->mu);

#if defined(GGML_NPU_KILN_HAS_KILN) && GGML_NPU_KILN_HAS_KILN
    if (ctx->npu && ctx->info.npu_online) {
        if (try_hw_gemm_locked(ctx, M, N, K, x_data, x_dtype, w_data, w_dtype,
                               w_scales, bias, y_out) == 0) {
            if (out_used_hw) {
                *out_used_hw = true;
            }
            return 0;
        }
    }
#endif

    cpu_fallback_gemm(M, N, K, x_data, x_dtype, w_data, w_dtype, w_scales, bias, y_out);
    ctx->stats.cpu_fallback_dispatches++;
    return 0;
}

int ggml_backend_npu_kiln_rmsnorm(
        ggml_backend_t backend,
        int64_t        M,
        int64_t        D,
        const float *  x_in,
        const float *  weight,
        float          eps,
        float *        y_out,
        bool *         out_used_hw) {
    if (out_used_hw) {
        *out_used_hw = false;
    }
    if (!ggml_backend_npu_kiln_is_kiln(backend) || !x_in || !y_out || M <= 0 || D <= 0) {
        return -EINVAL;
    }
    size_t md = 0u;
    if (!safe_mul_size(static_cast<size_t>(M), static_cast<size_t>(D), &md) || md > KILN_MAX_MATRIX_ELEMS) {
        return -EOVERFLOW;
    }

    auto * ctx = static_cast<ggml_backend_npu_kiln_context *>(backend->context);
    std::lock_guard<std::mutex> lock(ctx->mu);

#if defined(GGML_NPU_KILN_HAS_KILN) && GGML_NPU_KILN_HAS_KILN
    if (ctx->npu && ctx->info.npu_online) {
        if (try_hw_rmsnorm_locked(ctx, M, D, x_in, weight, eps, y_out) == 0) {
            if (out_used_hw) {
                *out_used_hw = true;
            }
            return 0;
        }
    }
#endif

    cpu_fallback_rmsnorm(M, D, x_in, weight, eps, y_out);
    ctx->stats.cpu_fallback_dispatches++;
    return 0;
}

int ggml_backend_npu_kiln_dcbox_score(
        ggml_backend_t backend,
        int64_t        n_boxes,
        int64_t        D,
        const float *  query,
        const float *  k_min,
        const float *  k_max,
        float *        scores_out,
        bool *         out_used_hw) {
    if (out_used_hw) {
        *out_used_hw = false;
    }
    if (!ggml_backend_npu_kiln_is_kiln(backend) || !query || !k_min || !k_max || !scores_out) {
        return -EINVAL;
    }
    if (n_boxes <= 0 || D <= 0) {
        return -EINVAL;
    }
    size_t bd = 0u, bd2 = 0u;
    if (!safe_mul_size(static_cast<size_t>(n_boxes), static_cast<size_t>(D), &bd) ||
        !safe_mul_size(bd, 2u, &bd2) || bd2 > KILN_MAX_MATRIX_ELEMS) {
        return -EOVERFLOW;
    }

    auto * ctx = static_cast<ggml_backend_npu_kiln_context *>(backend->context);
    std::lock_guard<std::mutex> lock(ctx->mu);

#if defined(GGML_NPU_KILN_HAS_KILN) && GGML_NPU_KILN_HAS_KILN
    if (ctx->npu && ctx->info.npu_online) {
        // Exact algebraic reduction:
        //   sum_d max(q[d]*k_min[b,d], q[d]*k_max[b,d])
        // = sum_d (max(q[d], 0)*k_max[b,d] + min(q[d], 0)*k_min[b,d])
        // = [k_max[b], k_min[b]] . [q_pos, q_neg]
        const int64_t K2 = D * 2;
        std::vector<float> q_split(static_cast<size_t>(K2));
        for (int64_t d = 0; d < D; ++d) {
            q_split[static_cast<size_t>(d)]     = query[d] > 0.0f ? query[d] : 0.0f;
            q_split[static_cast<size_t>(D + d)] = query[d] < 0.0f ? query[d] : 0.0f;
        }
        std::vector<float> box_mat(bd2);
        for (int64_t b = 0; b < n_boxes; ++b) {
            float * dst_row = box_mat.data() + static_cast<size_t>(b) * static_cast<size_t>(K2);
            std::memcpy(dst_row,     k_max + b * D, static_cast<size_t>(D) * sizeof(float));
            std::memcpy(dst_row + D, k_min + b * D, static_cast<size_t>(D) * sizeof(float));
        }

        if (try_hw_gemm_locked(ctx, 1, n_boxes, K2,
                               q_split.data(), GGML_NPU_KILN_ACT_FP32,
                               box_mat.data(), GGML_NPU_KILN_W_FP32,
                               nullptr, nullptr, scores_out) == 0) {
            ctx->stats.hw_dcbox_dispatches++;
            if (out_used_hw) {
                *out_used_hw = true;
            }
            return 0;
        }
    }
#endif

    cpu_fallback_dcbox_score(n_boxes, D, query, k_min, k_max, scores_out);
    ctx->stats.cpu_fallback_dispatches++;
    return 0;
}

#ifndef GGML_NPU_KILN_NO_BACKEND_ALIAS

ggml_backend_t ggml_backend_npu_init(void) {
    return ggml_backend_npu_kiln_init(nullptr);
}

bool ggml_backend_is_npu(ggml_backend_t backend) {
    return ggml_backend_npu_kiln_is_kiln(backend);
}

ggml_backend_reg_t ggml_backend_npu_reg(void) {
    return npu_kiln_get_reg();
}

#ifdef GGML_BACKEND_DL
GGML_BACKEND_DL_IMPL(ggml_backend_npu_reg)
#endif

#endif // GGML_NPU_KILN_NO_BACKEND_ALIAS
