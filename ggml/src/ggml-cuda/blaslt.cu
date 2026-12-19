#include "blaslt.cuh"
#include "common.cuh"
#include "common-context.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

// ============================================================================
// Portable GPU Kernels (FP32 -> FP8 E4M3 dynamic quant, per-row scale, NVFP4 128x4 swizzle)
// ============================================================================

namespace {

// Pure IEEE-754 FP32 -> FP8 E4M3 (1 sign, 4 exp bias 7, 3 mantissa, max finite 448.0, no inf, 0x7F/0xFF NaN).
static __device__ __forceinline__ uint8_t blaslt_f32_to_fp8_e4m3_ieee(float val) {
    uint32_t bits = __float_as_uint(val);
    const uint32_t sign = (bits >> 31) & 1u;
    const float aval = fabsf(val);

    if (isnan(val)) {
        return (uint8_t) ((sign << 7) | 0x7Fu);
    }
    if (aval >= 448.0f) {
        return (uint8_t) ((sign << 7) | 0x7Eu);
    }
    if (aval == 0.0f) {
        return (uint8_t) (sign << 7);
    }

    const int32_t exp_unbiased = (int32_t) ((bits >> 23) & 0xFFu) - 127;
    const uint32_t mant23      = bits & 0x7FFFFFu;

    int32_t e4 = exp_unbiased + 7;
    uint32_t m3 = 0u;

    if (e4 <= 0) {
        // Subnormal E4M3: value = (m3 / 8) * 2^-6 = m3 * 2^-9.
        const float scaled = aval * 512.0f; // 2^9
        uint32_t q = (uint32_t) __float2int_rn(scaled);
        if (q >= 8u) {
            e4 = 1;
            m3 = 0u;
        } else {
            e4 = 0;
            m3 = q;
        }
    } else {
        // Round-to-nearest-even from 23-bit mantissa to 3-bit mantissa.
        const uint32_t top  = mant23 >> 20;
        const uint32_t rem  = mant23 & 0xFFFFFu;
        const uint32_t half = 0x80000u;
        m3 = top + ((rem > half || (rem == half && (top & 1u))) ? 1u : 0u);
        if (m3 >= 8u) {
            m3 = 0u;
            e4 += 1;
        }
        if (e4 > 15 || (e4 == 15 && m3 >= 7u)) {
            e4 = 15;
            m3 = 6u; // 448.0
        }
    }

    return (uint8_t) ((sign << 7) | ((uint32_t) e4 << 3) | (m3 & 0x7u));
}

static __device__ __forceinline__ void blaslt_atomic_max_f32_nonneg(float * addr, float val) {
    unsigned int * addr_u = reinterpret_cast<unsigned int *>(addr);
    const unsigned int v_u = __float_as_uint(val);
    atomicMax(addr_u, v_u); // Valid for non-negative finite floats (monotone IEEE-754 order)
}

static __global__ void k_blaslt_reduce_amax_f32(
        const float * __restrict__ src,
        int64_t                    n,
        float * __restrict__       d_amax) {
    __shared__ float smem[256];
    float local_max = 0.0f;
    const int64_t tid    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = tid; i < n; i += stride) {
        const float v = fabsf(src[i]);
        if (isfinite(v) && v > local_max) {
            local_max = v;
        }
    }
    smem[threadIdx.x] = local_max;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x + s]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0 && smem[0] > 0.0f) {
        blaslt_atomic_max_f32_nonneg(d_amax, smem[0]);
    }
}

static __global__ void k_blaslt_amax_to_fp8_scale(float * __restrict__ d_scale) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const float amax = *d_scale;
        const float sc   = amax / 448.0f;
        *d_scale         = (sc > 1e-12f && isfinite(sc)) ? sc : 1.0f;
    }
}

static __global__ void k_blaslt_cast_f32_to_fp8_e4m3(
        const float * __restrict__ src,
        uint8_t * __restrict__     dst,
        const float * __restrict__ d_scale,
        int64_t                    n) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const float inv_scale = 1.0f / (*d_scale);
    dst[idx] = blaslt_f32_to_fp8_e4m3_ieee(src[idx] * inv_scale);
}

static __global__ void k_blaslt_scale_rows_f32(
        float * __restrict__       d_mat,
        const float * __restrict__ row_scales,
        int64_t                    m,
        int64_t                    n,
        int64_t                    ldd) {
    const int64_t row = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t col = (int64_t) blockIdx.y;
    if (row < m && col < n) {
        d_mat[col * ldd + row] *= row_scales[row];
    }
}

// Swizzle row-major UE4M3 block-16 scales [rows, k/16] into Blackwell 128x4 layout:
//   rows_pad = ceil(rows / 128) * 128
//   cols_pad = ceil((k/16) / 4) * 4
//   offset(r, c) = ((r/128) * (cols_pad/4) + (c/4)) * 512 + (r%32) * 16 + ((r%128)/32) * 4 + (c%4)
static __global__ void k_blaslt_nvfp4_swizzle_128x4(
        const uint8_t * __restrict__ src,
        uint8_t * __restrict__       dst,
        int64_t                      rows,
        int64_t                      cols,
        int64_t                      rows_pad,
        int64_t                      cols_pad) {
    const int64_t idx   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = rows_pad * cols_pad;
    if (idx >= total) {
        return;
    }
    const int64_t r = idx / cols_pad;
    const int64_t c = idx % cols_pad;

    const int64_t rt      = r >> 7;        // r / 128
    const int64_t ct      = c >> 2;        // c / 4
    const int64_t r_tile  = r & 127;       // r % 128
    const int64_t r_group = r_tile >> 5;   // (r % 128) / 32 (0..3)
    const int64_t r_lane  = r_tile & 31;   // r % 32 (0..31)
    const int64_t c_in    = c & 3;         // c % 4 (0..3)
    const int64_t n_ct    = cols_pad >> 2; // cols_pad / 4

    const int64_t dst_off = ((rt * n_ct + ct) << 9) + (r_lane << 4) + (r_group << 2) + c_in;
    dst[dst_off] = (r < rows && c < cols) ? src[r * cols + c] : (uint8_t) 0;
}

// ============================================================================
// Unified cuBLASLt / hipBLASLt Execution Engine & Bounded Heuristic Cache
// ============================================================================

#if defined(GGML_USE_BLASLT)

#if defined(GGML_USE_HIPBLASLT)
using blaslt_desc_t      = hipblasLtMatmulDesc_t;
using blaslt_layout_t    = hipblasLtMatrixLayout_t;
using blaslt_pref_t      = hipblasLtMatmulPreference_t;
using blaslt_algo_t      = hipblasLtMatmulAlgo_t;
using blaslt_heuristic_t = hipblasLtMatmulHeuristicResult_t;
using blaslt_status_t    = hipblasStatus_t;
using blaslt_datatype_t  = hipDataType;
using blaslt_compute_t   = hipblasComputeType_t;
using blaslt_op_t        = hipblasOperation_t;
using blaslt_epilogue_t  = hipblasLtEpilogue_t;
using blaslt_ptr_mode_t  = hipblasLtPointerMode_t;

static constexpr blaslt_status_t   BLASLT_OK               = HIPBLAS_STATUS_SUCCESS;
static constexpr blaslt_op_t       BLASLT_OP_N             = HIPBLAS_OP_N;
static constexpr blaslt_op_t       BLASLT_OP_T             = HIPBLAS_OP_T;
static constexpr blaslt_ptr_mode_t BLASLT_PTR_MODE_DEVICE  = HIPBLASLT_POINTER_MODE_DEVICE;
#else
using blaslt_desc_t      = cublasLtMatmulDesc_t;
using blaslt_layout_t    = cublasLtMatrixLayout_t;
using blaslt_pref_t      = cublasLtMatmulPreference_t;
using blaslt_algo_t      = cublasLtMatmulAlgo_t;
using blaslt_heuristic_t = cublasLtMatmulHeuristicResult_t;
using blaslt_status_t    = cublasStatus_t;
using blaslt_datatype_t  = cudaDataType_t;
using blaslt_compute_t   = cublasComputeType_t;
using blaslt_op_t        = cublasOperation_t;
using blaslt_epilogue_t  = cublasLtEpilogue_t;
using blaslt_ptr_mode_t  = cublasLtPointerMode_t;

static constexpr blaslt_status_t   BLASLT_OK               = CUBLAS_STATUS_SUCCESS;
static constexpr blaslt_op_t       BLASLT_OP_N             = CUBLAS_OP_N;
static constexpr blaslt_op_t       BLASLT_OP_T             = CUBLAS_OP_T;
static constexpr blaslt_ptr_mode_t BLASLT_PTR_MODE_DEVICE  = CUBLASLT_POINTER_MODE_DEVICE;
#endif

static bool blaslt_map_dtype(ggml_blaslt_dtype dt, blaslt_datatype_t & out) {
#if defined(GGML_USE_HIPBLASLT)
    switch (dt) {
        case GGML_BLASLT_DTYPE_F32:           out = HIP_R_32F;          return true;
        case GGML_BLASLT_DTYPE_F16:           out = HIP_R_16F;          return true;
        case GGML_BLASLT_DTYPE_BF16:          out = HIP_R_16BF;         return true;
        case GGML_BLASLT_DTYPE_FP8_E4M3:      out = HIP_R_8F_E4M3;      return true;
        case GGML_BLASLT_DTYPE_FP8_E4M3_FNUZ: out = HIP_R_8F_E4M3_FNUZ; return true;
        case GGML_BLASLT_DTYPE_NVFP4_E2M1:    return false;
    }
#else
    switch (dt) {
        case GGML_BLASLT_DTYPE_F32:           out = CUDA_R_32F;  return true;
        case GGML_BLASLT_DTYPE_F16:           out = CUDA_R_16F;  return true;
        case GGML_BLASLT_DTYPE_BF16:          out = CUDA_R_16BF; return true;
#if CUDART_VERSION >= 11080
        case GGML_BLASLT_DTYPE_FP8_E4M3:      out = CUDA_R_8F_E4M3; return true;
#endif
#if CUDART_VERSION >= 12080
        case GGML_BLASLT_DTYPE_NVFP4_E2M1:    out = CUDA_R_4F_E2M1; return true;
#endif
        default: return false;
    }
#endif
    return false;
}

static bool blaslt_map_compute(ggml_blaslt_compute c, blaslt_compute_t & out, blaslt_datatype_t & scale_dt) {
#if defined(GGML_USE_HIPBLASLT)
    switch (c) {
        case GGML_BLASLT_COMPUTE_32F:
        case GGML_BLASLT_COMPUTE_32F_FAST_TF32:
            out      = HIPBLAS_COMPUTE_32F;
            scale_dt = HIP_R_32F;
            return true;
        case GGML_BLASLT_COMPUTE_16F:
            out      = HIPBLAS_COMPUTE_16F;
            scale_dt = HIP_R_16F;
            return true;
    }
#else
    switch (c) {
        case GGML_BLASLT_COMPUTE_32F:
            out      = CUBLAS_COMPUTE_32F;
            scale_dt = CUDA_R_32F;
            return true;
        case GGML_BLASLT_COMPUTE_32F_FAST_TF32:
            out      = CUBLAS_COMPUTE_32F_FAST_TF32;
            scale_dt = CUDA_R_32F;
            return true;
        case GGML_BLASLT_COMPUTE_16F:
            out      = CUBLAS_COMPUTE_16F;
            scale_dt = CUDA_R_16F;
            return true;
    }
#endif
    return false;
}

static blaslt_epilogue_t blaslt_map_epilogue(ggml_blaslt_epilogue e) {
#if defined(GGML_USE_HIPBLASLT)
    switch (e) {
        case GGML_BLASLT_EPILOGUE_DEFAULT:   return HIPBLASLT_EPILOGUE_DEFAULT;
        case GGML_BLASLT_EPILOGUE_BIAS:      return HIPBLASLT_EPILOGUE_BIAS;
        case GGML_BLASLT_EPILOGUE_GELU:      return HIPBLASLT_EPILOGUE_GELU;
        case GGML_BLASLT_EPILOGUE_GELU_BIAS: return HIPBLASLT_EPILOGUE_GELU_BIAS;
    }
    return HIPBLASLT_EPILOGUE_DEFAULT;
#else
    switch (e) {
        case GGML_BLASLT_EPILOGUE_DEFAULT:   return CUBLASLT_EPILOGUE_DEFAULT;
        case GGML_BLASLT_EPILOGUE_BIAS:      return CUBLASLT_EPILOGUE_BIAS;
        case GGML_BLASLT_EPILOGUE_GELU:      return CUBLASLT_EPILOGUE_GELU;
        case GGML_BLASLT_EPILOGUE_GELU_BIAS: return CUBLASLT_EPILOGUE_GELU_BIAS;
    }
    return CUBLASLT_EPILOGUE_DEFAULT;
#endif
}

struct blaslt_desc_guard {
    blaslt_desc_t h = nullptr;
    ~blaslt_desc_guard() {
        if (h != nullptr) {
#if defined(GGML_USE_HIPBLASLT)
            (void) hipblasLtMatmulDescDestroy(h);
#else
            (void) cublasLtMatmulDescDestroy(h);
#endif
        }
    }
};

struct blaslt_layout_guard {
    blaslt_layout_t h = nullptr;
    ~blaslt_layout_guard() {
        if (h != nullptr) {
#if defined(GGML_USE_HIPBLASLT)
            (void) hipblasLtMatrixLayoutDestroy(h);
#else
            (void) cublasLtMatrixLayoutDestroy(h);
#endif
        }
    }
};

struct blaslt_pref_guard {
    blaslt_pref_t h = nullptr;
    ~blaslt_pref_guard() {
        if (h != nullptr) {
#if defined(GGML_USE_HIPBLASLT)
            (void) hipblasLtMatmulPreferenceDestroy(h);
#else
            (void) cublasLtMatmulPreferenceDestroy(h);
#endif
        }
    }
};

struct blaslt_cache_key {
    int32_t dev;
    int32_t op_a;
    int32_t op_b;
    int32_t dtype_a;
    int32_t dtype_b;
    int32_t dtype_c;
    int32_t dtype_d;
    int32_t compute;
    int32_t epilogue;
    int32_t bias_dtype;
    int32_t scale_mode; // 0=none, 1=fp8_scalar, 2=nvfp4_vec16
    int32_t ptr_mode;   // 0=host, 1=device
    int64_t m;
    int64_t n;
    int64_t k;
    int64_t lda;
    int64_t ldb;
    int64_t ldc;
    int64_t ldd;
    int32_t batch_count;
    int64_t stride_a;
    int64_t stride_b;
    int64_t stride_c;
    int64_t stride_d;

    bool operator==(const blaslt_cache_key & o) const {
        return std::memcmp(this, &o, sizeof(*this)) == 0;
    }
};

struct blaslt_cache_hash {
    size_t operator()(const blaslt_cache_key & k) const {
        const uint64_t * p = reinterpret_cast<const uint64_t *>(&k);
        const size_t n_u64 = sizeof(k) / sizeof(uint64_t);
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0; i < n_u64; ++i) {
            h ^= p[i];
            h *= 1099511628211ULL;
        }
        return (size_t) h;
    }
};

struct blaslt_cache_entry {
    bool          found          = false;
    blaslt_algo_t algo           = {};
    size_t        workspace_size = 0;
};

static constexpr size_t BLASLT_MAX_CACHE_ENTRIES = 2048;

static std::mutex g_blaslt_cache_mutex;
static std::unordered_map<blaslt_cache_key, blaslt_cache_entry, blaslt_cache_hash> g_blaslt_cache;

// Standalone per-device handles + 32 MiB workspaces + constant device 0.0f for device-pointer beta.
struct blaslt_standalone_dev {
    ggml_blaslt_handle_t handle    = nullptr;
    void *               workspace = nullptr;
    float *              d_zero    = nullptr;
};

static std::mutex g_standalone_mutex;
static std::array<blaslt_standalone_dev, GGML_CUDA_MAX_DEVICES> g_standalone_devs{};

static bool blaslt_get_standalone(
        int                    device,
        ggml_blaslt_handle_t & out_handle,
        void *&                out_ws,
        size_t &               out_ws_bytes,
        float *&               out_d_zero) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_standalone_mutex);
    auto & sd = g_standalone_devs[(size_t) device];
    if (sd.handle == nullptr || sd.workspace == nullptr || sd.d_zero == nullptr) {
        ggml_cuda_no_capture_guard guard;
        if (sd.handle == nullptr) {
            ggml_cuda_set_device(device);
#if defined(GGML_USE_HIPBLASLT)
            if (hipblasLtCreate(&sd.handle) != HIPBLAS_STATUS_SUCCESS) {
                sd.handle = nullptr;
                return false;
            }
#else
            if (cublasLtCreate(&sd.handle) != CUBLAS_STATUS_SUCCESS) {
                sd.handle = nullptr;
                return false;
            }
#endif
        }
        if (sd.workspace == nullptr) {
            ggml_cuda_set_device(device);
            if (cudaMalloc(&sd.workspace, ggml_backend_cuda_context::CUBLAS_WORKSPACE_SIZE) != cudaSuccess) {
                sd.workspace = nullptr;
                return false;
            }
        }
        if (sd.d_zero == nullptr) {
            ggml_cuda_set_device(device);
            if (cudaMalloc(&sd.d_zero, sizeof(float)) != cudaSuccess) {
                sd.d_zero = nullptr;
                return false;
            }
            cudaStream_t s = nullptr;
            if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess) {
                (void) cudaMemsetAsync(sd.d_zero, 0, sizeof(float), s);
                (void) cudaStreamSynchronize(s);
                (void) cudaStreamDestroy(s);
            } else {
                (void) cudaMemset(sd.d_zero, 0, sizeof(float));
            }
        }
    }
    out_handle   = sd.handle;
    out_ws       = sd.workspace;
    out_ws_bytes = ggml_backend_cuda_context::CUBLAS_WORKSPACE_SIZE;
    out_d_zero   = sd.d_zero;
    return true;
}

static bool blaslt_set_layout_batch(
        blaslt_layout_t layout,
        int32_t         batch_count,
        int64_t         stride) {
    if (batch_count <= 1) {
        return true;
    }
#if defined(GGML_USE_HIPBLASLT)
    if (hipblasLtMatrixLayoutSetAttribute(
            layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count)) != HIPBLAS_STATUS_SUCCESS) {
        return false;
    }
    if (hipblasLtMatrixLayoutSetAttribute(
            layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)) != HIPBLAS_STATUS_SUCCESS) {
        return false;
    }
#else
    if (cublasLtMatrixLayoutSetAttribute(
            layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count)) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    if (cublasLtMatrixLayoutSetAttribute(
            layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
#endif
    return true;
}

static bool blaslt_exec_impl(
        ggml_blaslt_handle_t            handle,
        void *                          workspace,
        size_t                          workspace_bytes,
        const float *                   d_zero_fallback,
        int                             device,
        const ggml_blaslt_gemm_params & p,
        cudaStream_t                    stream) {
    if (handle == nullptr || p.A == nullptr || p.B == nullptr || p.D == nullptr) {
        return false;
    }
    if (p.m <= 0 || p.n <= 0 || p.k <= 0 || p.batch_count <= 0) {
        return false;
    }

    const bool is_nvfp4 = (p.dtype_a == GGML_BLASLT_DTYPE_NVFP4_E2M1 || p.dtype_b == GGML_BLASLT_DTYPE_NVFP4_E2M1);
    const bool is_fp8   = (p.dtype_a == GGML_BLASLT_DTYPE_FP8_E4M3 || p.dtype_a == GGML_BLASLT_DTYPE_FP8_E4M3_FNUZ ||
                           p.dtype_b == GGML_BLASLT_DTYPE_FP8_E4M3 || p.dtype_b == GGML_BLASLT_DTYPE_FP8_E4M3_FNUZ);

    if (is_nvfp4) {
#if defined(GGML_USE_CUBLASLT) && CUDART_VERSION >= 12080
        if (!p.trans_a || p.trans_b || p.scale_a == nullptr || p.scale_b == nullptr) {
            return false;
        }
        if ((p.k % 32) != 0) {
            return false;
        }
#else
        return false;
#endif
    }

    blaslt_datatype_t dt_a, dt_b, dt_c, dt_d, dt_scale;
    blaslt_compute_t  comp;
    if (!blaslt_map_dtype(p.dtype_a, dt_a) ||
        !blaslt_map_dtype(p.dtype_b, dt_b) ||
        !blaslt_map_dtype(p.dtype_c, dt_c) ||
        !blaslt_map_dtype(p.dtype_d, dt_d) ||
        !blaslt_map_compute(p.compute, comp, dt_scale)) {
        return false;
    }

    const bool has_bias = (p.epilogue == GGML_BLASLT_EPILOGUE_BIAS || p.epilogue == GGML_BLASLT_EPILOGUE_GELU_BIAS);
    if (has_bias && p.bias == nullptr) {
        return false;
    }
    blaslt_datatype_t dt_bias = dt_d;
    if (has_bias && !blaslt_map_dtype(p.bias_dtype, dt_bias)) {
        return false;
    }

    const bool use_device_ptr_mode = (p.d_alpha != nullptr);
    if (use_device_ptr_mode && p.compute == GGML_BLASLT_COMPUTE_16F) {
        return false; // device pointer alpha is FP32 only
    }
    if (use_device_ptr_mode && p.d_beta == nullptr && (p.beta != 0.0f || d_zero_fallback == nullptr)) {
        return false;
    }

    const int64_t rows_a = p.trans_a ? p.k : p.m;
    const int64_t cols_a = p.trans_a ? p.m : p.k;
    const int64_t rows_b = p.trans_b ? p.n : p.k;
    const int64_t cols_b = p.trans_b ? p.k : p.n;
    const int64_t lda    = p.lda > 0 ? p.lda : rows_a;
    const int64_t ldb    = p.ldb > 0 ? p.ldb : rows_b;
    const int64_t ldc    = p.ldc > 0 ? p.ldc : p.m;
    const int64_t ldd    = p.ldd > 0 ? p.ldd : p.m;

    blaslt_desc_guard desc;
    blaslt_layout_guard lay_a, lay_b, lay_c, lay_d;

#if defined(GGML_USE_HIPBLASLT)
    if (hipblasLtMatmulDescCreate(&desc.h, comp, dt_scale) != BLASLT_OK) {
        return false;
    }
    const blaslt_op_t op_a = p.trans_a ? BLASLT_OP_T : BLASLT_OP_N;
    const blaslt_op_t op_b = p.trans_b ? BLASLT_OP_T : BLASLT_OP_N;
    if (hipblasLtMatmulDescSetAttribute(desc.h, HIPBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)) != BLASLT_OK ||
        hipblasLtMatmulDescSetAttribute(desc.h, HIPBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)) != BLASLT_OK) {
        return false;
    }
    if (p.epilogue != GGML_BLASLT_EPILOGUE_DEFAULT) {
        const blaslt_epilogue_t epi = blaslt_map_epilogue(p.epilogue);
        if (hipblasLtMatmulDescSetAttribute(desc.h, HIPBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)) != BLASLT_OK) {
            return false;
        }
    }
    if (has_bias) {
        const void * bias_ptr = p.bias;
        if (hipblasLtMatmulDescSetAttribute(desc.h, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr)) != BLASLT_OK ||
            hipblasLtMatmulDescSetAttribute(desc.h, HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &dt_bias, sizeof(dt_bias)) != BLASLT_OK) {
            return false;
        }
    }
    if (use_device_ptr_mode) {
        const blaslt_ptr_mode_t pm = BLASLT_PTR_MODE_DEVICE;
        if (hipblasLtMatmulDescSetAttribute(desc.h, HIPBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm)) != BLASLT_OK) {
            return false;
        }
    }
    if (is_fp8) {
        if (p.scale_a != nullptr &&
            hipblasLtMatmulDescSetAttribute(desc.h, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &p.scale_a, sizeof(p.scale_a)) != BLASLT_OK) {
            return false;
        }
        if (p.scale_b != nullptr &&
            hipblasLtMatmulDescSetAttribute(desc.h, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &p.scale_b, sizeof(p.scale_b)) != BLASLT_OK) {
            return false;
        }
    }

    if (hipblasLtMatrixLayoutCreate(&lay_a.h, dt_a, (uint64_t) rows_a, (uint64_t) cols_a, lda) != BLASLT_OK ||
        hipblasLtMatrixLayoutCreate(&lay_b.h, dt_b, (uint64_t) rows_b, (uint64_t) cols_b, ldb) != BLASLT_OK ||
        hipblasLtMatrixLayoutCreate(&lay_c.h, dt_c, (uint64_t) p.m,    (uint64_t) p.n,    ldc) != BLASLT_OK ||
        hipblasLtMatrixLayoutCreate(&lay_d.h, dt_d, (uint64_t) p.m,    (uint64_t) p.n,    ldd) != BLASLT_OK) {
        return false;
    }
#else
    if (cublasLtMatmulDescCreate(&desc.h, comp, dt_scale) != BLASLT_OK) {
        return false;
    }
    const blaslt_op_t op_a = p.trans_a ? BLASLT_OP_T : BLASLT_OP_N;
    const blaslt_op_t op_b = p.trans_b ? BLASLT_OP_T : BLASLT_OP_N;
    if (cublasLtMatmulDescSetAttribute(desc.h, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)) != BLASLT_OK ||
        cublasLtMatmulDescSetAttribute(desc.h, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)) != BLASLT_OK) {
        return false;
    }
    if (p.epilogue != GGML_BLASLT_EPILOGUE_DEFAULT) {
        const blaslt_epilogue_t epi = blaslt_map_epilogue(p.epilogue);
        if (cublasLtMatmulDescSetAttribute(desc.h, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)) != BLASLT_OK) {
            return false;
        }
    }
    if (has_bias) {
        const void * bias_ptr = p.bias;
        if (cublasLtMatmulDescSetAttribute(desc.h, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr)) != BLASLT_OK ||
            cublasLtMatmulDescSetAttribute(desc.h, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &dt_bias, sizeof(dt_bias)) != BLASLT_OK) {
            return false;
        }
    }
    if (use_device_ptr_mode) {
        const blaslt_ptr_mode_t pm = BLASLT_PTR_MODE_DEVICE;
        if (cublasLtMatmulDescSetAttribute(desc.h, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm)) != BLASLT_OK) {
            return false;
        }
    }
    if (is_nvfp4) {
#if CUDART_VERSION >= 12080
        const int32_t scale_mode = (int32_t) CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        if (cublasLtMatmulDescSetAttribute(desc.h, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode)) != BLASLT_OK ||
            cublasLtMatmulDescSetAttribute(desc.h, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode)) != BLASLT_OK ||
            cublasLtMatmulDescSetAttribute(desc.h, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &p.scale_a, sizeof(p.scale_a)) != BLASLT_OK ||
            cublasLtMatmulDescSetAttribute(desc.h, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &p.scale_b, sizeof(p.scale_b)) != BLASLT_OK) {
            return false;
        }
#endif
    } else if (is_fp8) {
#if CUDART_VERSION >= 11080
        if (p.scale_a != nullptr &&
            cublasLtMatmulDescSetAttribute(desc.h, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &p.scale_a, sizeof(p.scale_a)) != BLASLT_OK) {
            return false;
        }
        if (p.scale_b != nullptr &&
            cublasLtMatmulDescSetAttribute(desc.h, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &p.scale_b, sizeof(p.scale_b)) != BLASLT_OK) {
            return false;
        }
#endif
    }

    if (cublasLtMatrixLayoutCreate(&lay_a.h, dt_a, (uint64_t) rows_a, (uint64_t) cols_a, lda) != BLASLT_OK ||
        cublasLtMatrixLayoutCreate(&lay_b.h, dt_b, (uint64_t) rows_b, (uint64_t) cols_b, ldb) != BLASLT_OK ||
        cublasLtMatrixLayoutCreate(&lay_c.h, dt_c, (uint64_t) p.m,    (uint64_t) p.n,    ldc) != BLASLT_OK ||
        cublasLtMatrixLayoutCreate(&lay_d.h, dt_d, (uint64_t) p.m,    (uint64_t) p.n,    ldd) != BLASLT_OK) {
        return false;
    }
#endif

    if (p.batch_count > 1) {
        if (!blaslt_set_layout_batch(lay_a.h, p.batch_count, p.stride_a) ||
            !blaslt_set_layout_batch(lay_b.h, p.batch_count, p.stride_b) ||
            !blaslt_set_layout_batch(lay_c.h, p.batch_count, p.stride_c) ||
            !blaslt_set_layout_batch(lay_d.h, p.batch_count, p.stride_d)) {
            return false;
        }
    }

    blaslt_cache_key key{};
    std::memset(&key, 0, sizeof(key));
    key.dev         = device;
    key.op_a        = p.trans_a ? 1 : 0;
    key.op_b        = p.trans_b ? 1 : 0;
    key.dtype_a     = (int32_t) p.dtype_a;
    key.dtype_b     = (int32_t) p.dtype_b;
    key.dtype_c     = (int32_t) p.dtype_c;
    key.dtype_d     = (int32_t) p.dtype_d;
    key.compute     = (int32_t) p.compute;
    key.epilogue    = (int32_t) p.epilogue;
    key.bias_dtype  = has_bias ? (int32_t) p.bias_dtype : -1;
    key.scale_mode  = is_nvfp4 ? 2 : (is_fp8 ? 1 : 0);
    key.ptr_mode    = use_device_ptr_mode ? 1 : 0;
    key.m           = p.m;
    key.n           = p.n;
    key.k           = p.k;
    key.lda         = lda;
    key.ldb         = ldb;
    key.ldc         = ldc;
    key.ldd         = ldd;
    key.batch_count = p.batch_count;
    key.stride_a    = p.batch_count > 1 ? p.stride_a : 0;
    key.stride_b    = p.batch_count > 1 ? p.stride_b : 0;
    key.stride_c    = p.batch_count > 1 ? p.stride_c : 0;
    key.stride_d    = p.batch_count > 1 ? p.stride_d : 0;

    blaslt_cache_entry cached{};
    bool hit = false;
    {
        std::lock_guard<std::mutex> lock(g_blaslt_cache_mutex);
        auto it = g_blaslt_cache.find(key);
        if (it != g_blaslt_cache.end()) {
            cached = it->second;
            hit    = true;
        }
    }

    if (!hit) {
        blaslt_pref_guard pref;
        const size_t max_ws = workspace != nullptr ? workspace_bytes : 0;
        int returned_results = 0;
        blaslt_heuristic_t heuristic{};

#if defined(GGML_USE_HIPBLASLT)
        if (hipblasLtMatmulPreferenceCreate(&pref.h) != BLASLT_OK) {
            return false;
        }
        (void) hipblasLtMatmulPreferenceSetAttribute(
            pref.h, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));
        const blaslt_status_t hst = hipblasLtMatmulAlgoGetHeuristic(
            handle, desc.h, lay_a.h, lay_b.h, lay_c.h, lay_d.h, pref.h, 1, &heuristic, &returned_results);
#else
        if (cublasLtMatmulPreferenceCreate(&pref.h) != BLASLT_OK) {
            return false;
        }
        (void) cublasLtMatmulPreferenceSetAttribute(
            pref.h, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));
        const blaslt_status_t hst = cublasLtMatmulAlgoGetHeuristic(
            handle, desc.h, lay_a.h, lay_b.h, lay_c.h, lay_d.h, pref.h, 1, &heuristic, &returned_results);
#endif
        if (hst == BLASLT_OK && returned_results > 0 && heuristic.state == BLASLT_OK &&
            heuristic.workspaceSize <= max_ws) {
            cached.found          = true;
            cached.algo           = heuristic.algo;
            cached.workspace_size = heuristic.workspaceSize;
        } else {
            cached.found          = false;
            cached.workspace_size = 0;
        }

        std::lock_guard<std::mutex> lock(g_blaslt_cache_mutex);
        if (g_blaslt_cache.size() >= BLASLT_MAX_CACHE_ENTRIES) {
            g_blaslt_cache.clear();
        }
        g_blaslt_cache[key] = cached;
    }

    if (!cached.found) {
        return false;
    }

    const void * C_ptr = (p.C != nullptr) ? p.C : p.D;

    const half  alpha_f16 = __float2half(p.alpha);
    const half  beta_f16  = __float2half(p.beta);
    const float alpha_f32 = p.alpha;
    const float beta_f32  = p.beta;

    const void * alpha_ptr = nullptr;
    const void * beta_ptr  = nullptr;
    if (use_device_ptr_mode) {
        alpha_ptr = p.d_alpha;
        beta_ptr  = (p.d_beta != nullptr) ? p.d_beta : d_zero_fallback;
    } else if (p.compute == GGML_BLASLT_COMPUTE_16F) {
        alpha_ptr = &alpha_f16;
        beta_ptr  = &beta_f16;
    } else {
        alpha_ptr = &alpha_f32;
        beta_ptr  = &beta_f32;
    }

#if defined(GGML_USE_HIPBLASLT)
    const blaslt_status_t st = hipblasLtMatmul(
        handle,
        desc.h,
        alpha_ptr,
        p.A, lay_a.h,
        p.B, lay_b.h,
        beta_ptr,
        C_ptr, lay_c.h,
        p.D,   lay_d.h,
        &cached.algo,
        workspace,
        workspace != nullptr ? workspace_bytes : 0,
        stream);
#else
    const blaslt_status_t st = cublasLtMatmul(
        handle,
        desc.h,
        alpha_ptr,
        p.A, lay_a.h,
        p.B, lay_b.h,
        beta_ptr,
        C_ptr, lay_c.h,
        p.D,   lay_d.h,
        &cached.algo,
        workspace,
        workspace != nullptr ? workspace_bytes : 0,
        stream);
#endif

    return st == BLASLT_OK;
}

#endif // defined(GGML_USE_BLASLT)

} // namespace

// ============================================================================
// Public API
// ============================================================================

bool ggml_cuda_blaslt_is_available(void) {
#if defined(GGML_USE_BLASLT)
    return true;
#else
    return false;
#endif
}

bool ggml_cuda_blaslt_is_enabled(void) {
    if (!ggml_cuda_blaslt_is_available()) {
        return false;
    }
    static const bool disabled = []() {
        const char * env = std::getenv("LLAMA_DISABLE_BLASLT");
        return env != nullptr && env[0] != '\0' && env[0] != '0';
    }();
    return !disabled;
}

bool ggml_cuda_blaslt_fp8_is_available(int device) {
#if defined(GGML_USE_BLASLT)
    if (device < 0 || device >= ggml_cuda_info().device_count) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
#if defined(GGML_USE_HIPBLASLT)
    // CDNA3 (gfx942: FNUZ) and RDNA4 / CDNA4 (gfx12xx / gfx950: IEEE E4M3) support native FP8.
    return GGML_CUDA_CC_IS_CDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc);
#else
    // NVIDIA Ada (sm_89), Hopper (sm_90), Blackwell (sm_100/120) with CUDA >= 11.8.
#if CUDART_VERSION >= 11080
    return cc >= GGML_CUDA_CC_ADA_LOVELACE;
#else
    GGML_UNUSED(cc);
    return false;
#endif
#endif
#else
    GGML_UNUSED(device);
    return false;
#endif
}

bool ggml_cuda_blaslt_nvfp4_is_available(int device) {
#if defined(GGML_USE_CUBLASLT) && CUDART_VERSION >= 12080
    if (device < 0 || device >= ggml_cuda_info().device_count) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (cc < GGML_CUDA_CC_BLACKWELL) {
        return false;
    }
    // Consumer/Workstation Blackwell (sm_120+) NVFP4 cuBLASLt kernels require cuBLASLt >= 12.8.4.
    const size_t ver = cublasLtGetVersion();
    if (cc >= 1200) {
        return ver >= 120804u;
    }
    return ver >= 120800u;
#else
    GGML_UNUSED(device);
    return false;
#endif
}

const char * ggml_cuda_blaslt_backend_name(void) {
#if defined(GGML_USE_HIPBLASLT)
    return "hipBLASLt";
#elif defined(GGML_USE_CUBLASLT)
    return "cuBLASLt";
#else
    return "disabled";
#endif
}

bool ggml_cuda_blaslt_gemm_ctx(
        ggml_backend_cuda_context &     ctx,
        int                             device,
        const ggml_blaslt_gemm_params & p,
        void *                          stream) {
#if defined(GGML_USE_BLASLT)
    if (!ggml_cuda_blaslt_is_enabled()) {
        return false;
    }
    ggml_blaslt_handle_t handle = ctx.blaslt_handle(device);
    void *               ws     = ctx.blaslt_workspace(device);
    return blaslt_exec_impl(
        handle,
        ws,
        ggml_backend_cuda_context::CUBLAS_WORKSPACE_SIZE,
        ctx.blaslt_d_zero(device),
        device,
        p,
        reinterpret_cast<cudaStream_t>(stream));
#else
    GGML_UNUSED_VARS(ctx, device, p, stream);
    return false;
#endif
}

bool ggml_cuda_blaslt_gemm(
        int                             device,
        const ggml_blaslt_gemm_params & p,
        void *                          stream) {
#if defined(GGML_USE_BLASLT)
    if (!ggml_cuda_blaslt_is_enabled()) {
        return false;
    }
    ggml_blaslt_handle_t handle   = nullptr;
    void *               ws       = nullptr;
    size_t               ws_bytes = 0;
    float *              d_zero   = nullptr;
    if (!blaslt_get_standalone(device, handle, ws, ws_bytes, d_zero)) {
        return false;
    }
    return blaslt_exec_impl(handle, ws, ws_bytes, d_zero, device, p, reinterpret_cast<cudaStream_t>(stream));
#else
    GGML_UNUSED_VARS(device, p, stream);
    return false;
#endif
}

void ggml_cuda_blaslt_cast_f32_to_fp8_e4m3_dynamic(
        const float * src_f32,
        uint8_t *     dst_fp8,
        float *       d_scale_out,
        int64_t       n_elems,
        void *        stream) {
    if (!src_f32 || !dst_fp8 || !d_scale_out || n_elems <= 0) {
        return;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    CUDA_CHECK(cudaMemsetAsync(d_scale_out, 0, sizeof(float), cu_stream));
    const int blk_red = (int) std::min<int64_t>((n_elems + 255) / 256, 256);
    k_blaslt_reduce_amax_f32<<<blk_red, 256, 0, cu_stream>>>(src_f32, n_elems, d_scale_out);
    k_blaslt_amax_to_fp8_scale<<<1, 1, 0, cu_stream>>>(d_scale_out);
    const int blk_cast = (int) ((n_elems + 255) / 256);
    k_blaslt_cast_f32_to_fp8_e4m3<<<blk_cast, 256, 0, cu_stream>>>(src_f32, dst_fp8, d_scale_out, n_elems);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_blaslt_scale_rows_f32(
        float *       d_mat,
        const float * row_scales,
        int64_t       m,
        int64_t       n,
        int64_t       ldd,
        void *        stream) {
    if (!d_mat || !row_scales || m <= 0 || n <= 0) {
        return;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const dim3 block(256, 1, 1);
    const dim3 grid((unsigned int) ((m + 255) / 256), (unsigned int) n, 1);
    k_blaslt_scale_rows_f32<<<grid, block, 0, cu_stream>>>(d_mat, row_scales, m, n, ldd);
    CUDA_CHECK(cudaGetLastError());
}

size_t ggml_cuda_blaslt_nvfp4_swizzled_scale_bytes(int64_t rows, int64_t k) {
    if (rows <= 0 || k <= 0 || (k % 16) != 0) {
        return 0;
    }
    const int64_t cols     = k / 16;
    const int64_t rows_pad = ((rows + 127) / 128) * 128;
    const int64_t cols_pad = ((cols + 3) / 4) * 4;
    return (size_t) (rows_pad * cols_pad);
}

void ggml_cuda_blaslt_nvfp4_swizzle_scales_128x4(
        const uint8_t * src_row_major,
        uint8_t *       dst_swizzled,
        int64_t         rows,
        int64_t         k,
        void *          stream) {
    if (!src_row_major || !dst_swizzled || rows <= 0 || k <= 0 || (k % 16) != 0) {
        return;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const int64_t cols     = k / 16;
    const int64_t rows_pad = ((rows + 127) / 128) * 128;
    const int64_t cols_pad = ((cols + 3) / 4) * 4;
    const int64_t total    = rows_pad * cols_pad;
    const int blocks       = (int) ((total + 255) / 256);
    k_blaslt_nvfp4_swizzle_128x4<<<blocks, 256, 0, cu_stream>>>(
        src_row_major, dst_swizzled, rows, cols, rows_pad, cols_pad);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_blaslt_cache_clear(void) {
#if defined(GGML_USE_BLASLT)
    std::lock_guard<std::mutex> lock(g_blaslt_cache_mutex);
    g_blaslt_cache.clear();
#endif
}

void ggml_cuda_blaslt_standalone_free(void) {
#if defined(GGML_USE_BLASLT)
    ggml_cuda_blaslt_cache_clear();
    std::lock_guard<std::mutex> lock(g_standalone_mutex);
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
        auto & sd = g_standalone_devs[(size_t) d];
        if (sd.handle != nullptr || sd.workspace != nullptr || sd.d_zero != nullptr) {
            ggml_cuda_set_device(d);
            (void) cudaDeviceSynchronize();
            if (sd.handle != nullptr) {
#if defined(GGML_USE_HIPBLASLT)
                (void) hipblasLtDestroy(sd.handle);
#else
                (void) cublasLtDestroy(sd.handle);
#endif
                sd.handle = nullptr;
            }
            if (sd.workspace != nullptr) {
                (void) cudaFree(sd.workspace);
                sd.workspace = nullptr;
            }
            if (sd.d_zero != nullptr) {
                (void) cudaFree(sd.d_zero);
                sd.d_zero = nullptr;
            }
        }
    }
#endif
}
