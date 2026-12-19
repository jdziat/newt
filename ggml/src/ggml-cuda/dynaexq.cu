#include "dynaexq.cuh"
#include "common-reduce.cuh"
#include "blaslt.cuh"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <new>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

static_assert(
    sizeof(ggml_dynaexq_override_params) <= GGML_MAX_OP_PARAMS,
    "ggml_dynaexq_override_params must fit in ggml_tensor::op_params (64 bytes)");

namespace {

// =================================================================================================
// Global Optional Hook Registry & Per-(Device, Stream) Staging Buffers
// =================================================================================================

static std::atomic<const ggml_dynaexq_op_hooks *> g_dynaexq_hooks{ nullptr };

struct dynaexq_stream_buf {
    void ** dev_ptrs          = nullptr;
    size_t  capacity          = 0; // number of `void *` entries allocated
    void *  fp8_scratch       = nullptr;
    size_t  fp8_scratch_bytes = 0;
    float * fp8_one           = nullptr;
};

static std::mutex                                               g_dynaexq_ws_mtx;
static std::map<std::pair<int, cudaStream_t>, dynaexq_stream_buf> g_dynaexq_ws_map;

static void ** dynaexq_get_stream_ptr_buf(int dev, cudaStream_t stream, size_t n_ptrs) {
    std::lock_guard<std::mutex> lock(g_dynaexq_ws_mtx);
    dynaexq_stream_buf & ws = g_dynaexq_ws_map[{ dev, stream }];
    if (n_ptrs > ws.capacity) {
        if (ws.dev_ptrs != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaFree(ws.dev_ptrs));
            ws.dev_ptrs = nullptr;
            ws.capacity = 0;
        }
        const size_t alloc_count = std::max<size_t>(n_ptrs, 256u);
        void * raw = nullptr;
        if (cudaMalloc(&raw, alloc_count * sizeof(void *)) != cudaSuccess) {
            return nullptr;
        }
        ws.dev_ptrs = (void **) raw;
        ws.capacity = alloc_count;
    }
    return ws.dev_ptrs;
}

static bool dynaexq_get_fp8_scratch(
        int           dev,
        cudaStream_t  stream,
        size_t        needed_bytes,
        void *&       out_scratch,
        const float *& out_one) {
    std::lock_guard<std::mutex> lock(g_dynaexq_ws_mtx);
    dynaexq_stream_buf & ws = g_dynaexq_ws_map[{ dev, stream }];
    if (needed_bytes > ws.fp8_scratch_bytes) {
        if (ws.fp8_scratch != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaFree(ws.fp8_scratch));
            ws.fp8_scratch       = nullptr;
            ws.fp8_scratch_bytes = 0;
        }
        const size_t alloc_bytes = std::max<size_t>(needed_bytes, (size_t) (256u * 1024u));
        if (cudaMalloc(&ws.fp8_scratch, alloc_bytes) != cudaSuccess) {
            ws.fp8_scratch       = nullptr;
            ws.fp8_scratch_bytes = 0;
            return false;
        }
        ws.fp8_scratch_bytes = alloc_bytes;
    }
    if (ws.fp8_one == nullptr) {
        if (cudaMalloc(&ws.fp8_one, sizeof(float)) != cudaSuccess) {
            ws.fp8_one = nullptr;
            return false;
        }
        const float one_val = 1.0f;
        if (cudaMemcpyAsync(ws.fp8_one, &one_val, sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            (void) cudaFree(ws.fp8_one);
            ws.fp8_one = nullptr;
            return false;
        }
    }
    out_scratch = ws.fp8_scratch;
    out_one     = ws.fp8_one;
    return true;
}

static __global__ void k_dynaexq_gather_x_f32(
        const char * __restrict__    x,
        const int32_t * __restrict__ pair_indices,
        float * __restrict__         x_packed,
        int64_t                      m_grp,
        int64_t                      d_in,
        int64_t                      n_used,
        int64_t                      n_x,
        size_t                       x_nb1,
        size_t                       x_nb2) {
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t row = (int64_t) blockIdx.y;
    if (row >= m_grp || col >= d_in) {
        return;
    }
    const int64_t pair = (int64_t) pair_indices[row];
    const int64_t s    = pair % n_used;
    const int64_t t    = pair / n_used;
    const int64_t ix1  = s % n_x;
    const float * x_col = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t * x_nb2);
    x_packed[row * d_in + col] = x_col[col];
}

static __global__ void k_dynaexq_scale_scatter_y_f32(
        const float * __restrict__   y_packed,
        const float * __restrict__   row_scales,
        const int32_t * __restrict__ pair_indices,
        char * __restrict__          y_dst,
        int64_t                      m_grp,
        int64_t                      d_out,
        int64_t                      n_used,
        size_t                       y_nb1,
        size_t                       y_nb2) {
    const int64_t r   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t row = (int64_t) blockIdx.y;
    if (row >= m_grp || r >= d_out) {
        return;
    }
    const int64_t pair = (int64_t) pair_indices[row];
    const int64_t s    = pair % n_used;
    const int64_t t    = pair / n_used;
    float * dst_col = (float *) (y_dst + (size_t) s * y_nb1 + (size_t) t * y_nb2);
    dst_col[r] = y_packed[row * d_out + r] * row_scales[r];
}

// =================================================================================================
// Inline Constant-Memory Slot Pointer Table (Zero H2D Copy for Decode & Small Batches)
// =================================================================================================

static constexpr int DYNAEXQ_BLOCK_SIZE       = 256;
static constexpr int DYNAEXQ_NWARPS           = DYNAEXQ_BLOCK_SIZE / WARP_SIZE;
static constexpr int DYNAEXQ_INLINE_MAX_PAIRS = 64;

struct dynaexq_inline_ptrs {
    const void * ptrs[DYNAEXQ_INLINE_MAX_PAIRS];
};

// =================================================================================================
// Exact OCP FP8 E4M3FN Device Decoder (Bit-Identical to CPU `llama-dynaexq.cpp`)
//   1 sign, 4 exponent (bias 7), 3 mantissa; 0x7F/0xFF = NaN, no Inf, max magnitude = 448.0f.
// =================================================================================================

static __device__ __forceinline__ float dynaexq_decode_fp8_e4m3(const uint8_t code) {
    const uint32_t sign = (uint32_t) (code >> 7);
    const uint32_t exp  = (uint32_t) ((code >> 3) & 0x0Fu);
    const uint32_t mant = (uint32_t) (code & 0x07u);
    if (exp == 0u) {
        const float v = (float) mant * 0.001953125f; // 2^-9
        return sign ? -v : v;
    }
    if (exp == 0x0Fu && mant == 0x07u) {
        return __uint_as_float(0x7FC00000u);
    }
    const uint32_t bits = (sign << 31) | ((exp + 120u) << 23) | (mant << 20);
    return __uint_as_float(bits);
}

// Hardware-accelerated FP8 E4M3FN x2 -> FP32 x2 conversion on Ada/Hopper/Blackwell (sm_89+/sm_120a)
// via PTX cvt.rn.f16x2.e4m3x2 (bit-identical to OCP E4M3FN software decoder, since every finite
// E4M3FN value is exact in IEEE-754 FP16). Clean software fallback on older CUDA arches and HIP.
static __device__ __forceinline__ float2 dynaexq_decode_fp8x2_e4m3(const uint16_t codes2) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(codes2));
    half2 h2;
    memcpy(&h2, &h2_bits, sizeof(h2));
    return __half22float2(h2);
#else
    return make_float2(
        dynaexq_decode_fp8_e4m3((uint8_t) (codes2 & 0xFFu)),
        dynaexq_decode_fp8_e4m3((uint8_t) (codes2 >> 8u)));
#endif
}

static __device__ __forceinline__ float dynaexq_dot_fp8x4_f32(const uint32_t w4_bits, const float4 xv) {
    const float2 w01 = dynaexq_decode_fp8x2_e4m3((uint16_t) (w4_bits & 0xFFFFu));
    const float2 w23 = dynaexq_decode_fp8x2_e4m3((uint16_t) (w4_bits >> 16u));
    return fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, w23.y * xv.w)));
}

// =================================================================================================
// Warp-Parallel FP8 E4M3 Hot-Expert Override Kernel
// =================================================================================================

template <bool USE_INLINE_PTRS>
static __global__ void k_dynaexq_override_fp8_f32(
        const char * __restrict__ x,
        char       * __restrict__ y_dst,
        const void * const * __restrict__ dev_slot_ptrs,
        const dynaexq_inline_ptrs         inline_ptrs,
        const int64_t d_out,
        const int64_t d_in,
        const int64_t n_used,
        const int64_t n_tok,
        const int64_t n_x,
        const size_t  x_nb1,
        const size_t  x_nb2,
        const size_t  y_nb1,
        const size_t  y_nb2) {
    const int     warp_id     = threadIdx.x / WARP_SIZE;
    const int     lane_id     = threadIdx.x % WARP_SIZE;
    const int64_t wid         = (int64_t) blockIdx.x * DYNAEXQ_NWARPS + warp_id;
    const int64_t total_warps = d_out * n_used * n_tok;
    if (wid >= total_warps) {
        return;
    }

    const int64_t pair     = wid / d_out;
    const void *  slot_ptr = USE_INLINE_PTRS ? inline_ptrs.ptrs[pair] : dev_slot_ptrs[pair];
    if (slot_ptr == nullptr) {
        return; // Cold/in-flight expert: preserve y_floor untouched.
    }

    const int64_t r   = wid - pair * d_out;
    const int64_t s   = pair % n_used;
    const int64_t t   = pair / n_used;
    const int64_t ix1 = s % n_x;

    const float   * scales = (const float *) slot_ptr;
    const uint8_t * codes  = (const uint8_t *) (scales + d_out);
    const uint8_t * w_row  = codes + (size_t) r * (size_t) d_in;
    const float   * x_col  = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t * x_nb2);

    float acc = 0.0f;
    if (((d_in & 15) == 0) &&
        (((uintptr_t) w_row & 15u) == 0u) &&
        (((uintptr_t) x_col & 15u) == 0u)) {
        const int64_t  d_in16 = d_in >> 4;
        const uint4  * w16    = (const uint4  *) w_row;
        const float4 * x4     = (const float4 *) x_col;
        for (int64_t i16 = lane_id; i16 < d_in16; i16 += WARP_SIZE) {
            const uint4  wv = w16[i16];
            const int64_t xbase = i16 << 2;
            acc += dynaexq_dot_fp8x4_f32(wv.x, x4[xbase + 0]);
            acc += dynaexq_dot_fp8x4_f32(wv.y, x4[xbase + 1]);
            acc += dynaexq_dot_fp8x4_f32(wv.z, x4[xbase + 2]);
            acc += dynaexq_dot_fp8x4_f32(wv.w, x4[xbase + 3]);
        }
    } else if (((d_in & 3) == 0) &&
               (((uintptr_t) w_row & 3u) == 0u) &&
               (((uintptr_t) x_col & 15u) == 0u)) {
        const int64_t    d_in4 = d_in >> 2;
        const uint32_t * w4    = (const uint32_t *) w_row;
        const float4   * x4    = (const float4   *) x_col;
        for (int64_t i4 = lane_id; i4 < d_in4; i4 += WARP_SIZE) {
            acc += dynaexq_dot_fp8x4_f32(w4[i4], x4[i4]);
        }
    } else {
        for (int64_t i = lane_id; i < d_in; i += WARP_SIZE) {
            acc += dynaexq_decode_fp8_e4m3(w_row[i]) * x_col[i];
        }
    }

    acc = warp_reduce_sum(acc);

    if (lane_id == 0) {
        ((float *) (y_dst + (size_t) s * y_nb1 + (size_t) t * y_nb2))[r] = scales[r] * acc;
    }
}

// =================================================================================================
// Warp-Parallel FP16 Hot-Expert Override Kernel
// =================================================================================================

template <bool USE_INLINE_PTRS>
static __global__ void k_dynaexq_override_f16_f32(
        const char * __restrict__ x,
        char       * __restrict__ y_dst,
        const void * const * __restrict__ dev_slot_ptrs,
        const dynaexq_inline_ptrs         inline_ptrs,
        const int64_t d_out,
        const int64_t d_in,
        const int64_t n_used,
        const int64_t n_tok,
        const int64_t n_x,
        const size_t  x_nb1,
        const size_t  x_nb2,
        const size_t  y_nb1,
        const size_t  y_nb2) {
    const int     warp_id     = threadIdx.x / WARP_SIZE;
    const int     lane_id     = threadIdx.x % WARP_SIZE;
    const int64_t wid         = (int64_t) blockIdx.x * DYNAEXQ_NWARPS + warp_id;
    const int64_t total_warps = d_out * n_used * n_tok;
    if (wid >= total_warps) {
        return;
    }

    const int64_t pair     = wid / d_out;
    const void *  slot_ptr = USE_INLINE_PTRS ? inline_ptrs.ptrs[pair] : dev_slot_ptrs[pair];
    if (slot_ptr == nullptr) {
        return; // Cold/in-flight expert: preserve y_floor untouched.
    }

    const int64_t r   = wid - pair * d_out;
    const int64_t s   = pair % n_used;
    const int64_t t   = pair / n_used;
    const int64_t ix1 = s % n_x;

    const half  * w_row = (const half *) slot_ptr + (size_t) r * (size_t) d_in;
    const float * x_col = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t * x_nb2);

    float acc = 0.0f;
    if (((d_in & 1) == 0) &&
        (((uintptr_t) w_row & 3u) == 0u) &&
        (((uintptr_t) x_col & 7u) == 0u)) {
        const int64_t  d_in2 = d_in >> 1;
        const half2  * w2    = (const half2 *) w_row;
        const float2 * x2    = (const float2 *) x_col;
        for (int64_t i2 = lane_id; i2 < d_in2; i2 += WARP_SIZE) {
            const float2 wf = __half22float2(w2[i2]);
            const float2 xv = x2[i2];
            acc += wf.x * xv.x + wf.y * xv.y;
        }
    } else {
        for (int64_t i = lane_id; i < d_in; i += WARP_SIZE) {
            acc += __half2float(w_row[i]) * x_col[i];
        }
    }

    acc = warp_reduce_sum(acc);

    if (lane_id == 0) {
        ((float *) (y_dst + (size_t) s * y_nb1 + (size_t) t * y_nb2))[r] = acc;
    }
}

// =================================================================================================
// Strided 3D F32 Copy Kernel (Fallback When Out-of-Place y_floor or dst Is Non-Contiguous)
// =================================================================================================

static __global__ void k_dynaexq_copy_3d_f32(
        const char * __restrict__ src,
        char       * __restrict__ dst,
        const int64_t d_out,
        const int64_t n_used,
        const int64_t n_tok,
        const size_t  src_nb1,
        const size_t  src_nb2,
        const size_t  dst_nb1,
        const size_t  dst_nb2) {
    const int64_t idx   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = d_out * n_used * n_tok;
    if (idx >= total) {
        return;
    }
    const int64_t pair = idx / d_out;
    const int64_t r    = idx - pair * d_out;
    const int64_t s    = pair % n_used;
    const int64_t t    = pair / n_used;

    const float v = ((const float *) (src + (size_t) s * src_nb1 + (size_t) t * src_nb2))[r];
    ((float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2))[r] = v;
}

// =================================================================================================
// Async Refcount Release Callback (`cudaLaunchHostFunc`)
// =================================================================================================

struct dynaexq_release_payload {
    void                  * mgr        = nullptr;
    ggml_dynaexq_release_fn release_fn = nullptr;
    std::vector<int32_t>    handles;
};

#if defined(CUDART_CB)
static void CUDART_CB dynaexq_release_host_cb(void * user_data) {
#else
static void dynaexq_release_host_cb(void * user_data) {
#endif
    auto * payload = static_cast<dynaexq_release_payload *>(user_data);
    if (!payload) {
        return;
    }
    if (payload->release_fn && payload->mgr && !payload->handles.empty()) {
        payload->release_fn(
            payload->mgr,
            payload->handles.data(),
            (int32_t) payload->handles.size());
    }
    delete payload;
}

} // namespace

// =================================================================================================
// Public C / Exported CUDA Entry Points
// =================================================================================================

extern "C" {

GGML_BACKEND_API void ggml_cuda_dynaexq_register_hooks(const struct ggml_dynaexq_op_hooks * hooks) {
    g_dynaexq_hooks.store(hooks, std::memory_order_release);
}

GGML_BACKEND_API void ggml_cuda_dynaexq_workspace_free(void) {
    std::lock_guard<std::mutex> lock(g_dynaexq_ws_mtx);
    int orig_dev = 0;
    const bool has_orig = (cudaGetDevice(&orig_dev) == cudaSuccess);
    std::set<int> synced_devs;
    for (auto & kv : g_dynaexq_ws_map) {
        const bool has_any = kv.second.dev_ptrs != nullptr ||
                             kv.second.fp8_scratch != nullptr ||
                             kv.second.fp8_one != nullptr;
        if (has_any) {
            const int dev = kv.first.first;
            (void) cudaSetDevice(dev);
            if (synced_devs.insert(dev).second) {
                (void) cudaDeviceSynchronize();
            }
            if (kv.second.dev_ptrs != nullptr) {
                (void) cudaFree(kv.second.dev_ptrs);
                kv.second.dev_ptrs = nullptr;
                kv.second.capacity = 0;
            }
            if (kv.second.fp8_scratch != nullptr) {
                (void) cudaFree(kv.second.fp8_scratch);
                kv.second.fp8_scratch       = nullptr;
                kv.second.fp8_scratch_bytes = 0;
            }
            if (kv.second.fp8_one != nullptr) {
                (void) cudaFree(kv.second.fp8_one);
                kv.second.fp8_one = nullptr;
            }
        }
    }
    g_dynaexq_ws_map.clear();
    if (has_orig) {
        (void) cudaSetDevice(orig_dev);
    }
}

GGML_BACKEND_API int ggml_cuda_dynaexq_override_strided_f32(
        const float   * x,
        const int32_t * ids_host,
        void * const  * slot_ptrs_host,
        float         * y_dst,
        int64_t         d_out,
        int64_t         d_in,
        int64_t         n_used,
        int64_t         n_tok,
        int64_t         n_x,
        size_t          x_nb1,
        size_t          x_nb2,
        size_t          y_nb1,
        size_t          y_nb2,
        int             hp_dtype,
        cudaStream_t    stream) {
    if (!x || !slot_ptrs_host || !y_dst ||
        d_out <= 0 || d_in <= 0 || n_used <= 0 || n_tok <= 0 || n_x <= 0 ||
        (n_used % n_x) != 0) {
        return -1;
    }
    if (hp_dtype != GGML_DYNAEXQ_DTYPE_FP8_E4M3 && hp_dtype != GGML_DYNAEXQ_DTYPE_F16) {
        return -1;
    }

    const int64_t n_pairs = n_used * n_tok;
    if (n_pairs <= 0) {
        return 0;
    }

    // Count hot entries; if zero, skip kernel launch completely (y_floor stays intact).
    int64_t hot_count = 0;
    for (int64_t i = 0; i < n_pairs; ++i) {
        const bool valid_id = (ids_host == nullptr) || (ids_host[i] >= 0);
        if (valid_id && slot_ptrs_host[i] != nullptr) {
            hot_count++;
        }
    }
    if (hot_count == 0) {
        return 0;
    }

    // Batched FP8 Tensor-Core fast path via unified cuBLASLt / hipBLASLt:
    // For prefill / speculative tree verification (n_tok >= 8), group tokens hitting the same
    // resident FP8 E4M3 hot expert and run native FP8 Tensor-Core GEMM when a group has >= 8
    // tokens and aligned dimensions. Any remaining hot pairs (< 8 tokens/expert) fall through
    // to the warp-parallel GEMV kernel below.
    std::vector<void *> remaining_ptrs;
    void * const * active_ptrs = slot_ptrs_host;
    int64_t remaining_hot = hot_count;

    static constexpr int64_t DYNAEXQ_BLASLT_MIN_GROUP = 8;
    int cur_dev = 0;
    const bool dev_ok = (cudaGetDevice(&cur_dev) == cudaSuccess);
#if defined(GGML_USE_HIP)
    // DynaExq slabs store OCP IEEE FP8 E4M3; skip CDNA3 FNUZ to preserve exact bit semantics.
    const bool e4m3_hw_ok = dev_ok && ggml_cuda_blaslt_fp8_is_available(cur_dev) &&
                            !GGML_CUDA_CC_IS_CDNA3(ggml_cuda_info().devices[cur_dev].cc);
#else
    const bool e4m3_hw_ok = dev_ok && ggml_cuda_blaslt_fp8_is_available(cur_dev);
#endif

    if (hp_dtype == GGML_DYNAEXQ_DTYPE_FP8_E4M3 &&
        n_tok >= DYNAEXQ_BLASLT_MIN_GROUP &&
        (d_in % 16) == 0 && (d_out % 16) == 0 &&
        ggml_cuda_blaslt_is_enabled() && e4m3_hw_ok) {
        std::unordered_map<void *, std::vector<int32_t>> groups;
        for (int64_t i = 0; i < n_pairs; ++i) {
            const bool valid_id = (ids_host == nullptr) || (ids_host[i] >= 0);
            if (valid_id && slot_ptrs_host[i] != nullptr) {
                groups[slot_ptrs_host[i]].push_back((int32_t) i);
            }
        }

        auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };

        for (const auto & kv : groups) {
            void * const slot_ptr = kv.first;
            const auto & pairs    = kv.second;
            const int64_t m_grp   = (int64_t) pairs.size();
            if (m_grp < DYNAEXQ_BLASLT_MIN_GROUP) {
                continue;
            }
            const float *   row_scales = (const float *) slot_ptr;
            const uint8_t * w_codes    = (const uint8_t *) (row_scales + d_out);
            if ((((uintptr_t) w_codes) & 15u) != 0u) {
                continue;
            }

            const size_t sz_idx   = align256((size_t) m_grp * sizeof(int32_t));
            const size_t sz_xf32  = align256((size_t) m_grp * (size_t) d_in * sizeof(float));
            const size_t sz_xfp8  = align256((size_t) m_grp * (size_t) d_in * sizeof(uint8_t));
            const size_t sz_yf32  = align256((size_t) m_grp * (size_t) d_out * sizeof(float));
            const size_t sz_sc    = align256(sizeof(float));
            const size_t tot_need = sz_idx + sz_xf32 + sz_xfp8 + sz_yf32 + sz_sc;

            void *        scratch = nullptr;
            const float * d_one   = nullptr;
            if (!dynaexq_get_fp8_scratch(cur_dev, stream, tot_need, scratch, d_one)) {
                continue;
            }

            char *    base      = (char *) scratch;
            int32_t * d_pairs   = (int32_t *) base;
            float *   d_x_f32   = (float *)   (base + sz_idx);
            uint8_t * d_x_fp8   = (uint8_t *) (base + sz_idx + sz_xf32);
            float *   d_y_f32   = (float *)   (base + sz_idx + sz_xf32 + sz_xfp8);
            float *   d_scale_x = (float *)   (base + sz_idx + sz_xf32 + sz_xfp8 + sz_yf32);

            if (cudaMemcpyAsync(d_pairs, pairs.data(), (size_t) m_grp * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                continue;
            }

            {
                const dim3 blk(256, 1, 1);
                const dim3 grd((unsigned int) ((d_in + 255) / 256), (unsigned int) m_grp, 1);
                k_dynaexq_gather_x_f32<<<grd, blk, 0, stream>>>(
                    (const char *) x, d_pairs, d_x_f32, m_grp, d_in, n_used, n_x, x_nb1, x_nb2);
            }

            ggml_cuda_blaslt_cast_f32_to_fp8_e4m3_dynamic(
                d_x_f32, d_x_fp8, d_scale_x, m_grp * d_in, stream);

            ggml_blaslt_gemm_params lp{};
            lp.trans_a = true;
            lp.trans_b = false;
            lp.m       = d_out;
            lp.n       = m_grp;
            lp.k       = d_in;
            lp.lda     = d_in;
            lp.ldb     = d_in;
            lp.ldc     = d_out;
            lp.ldd     = d_out;
            lp.dtype_a = GGML_BLASLT_DTYPE_FP8_E4M3;
            lp.dtype_b = GGML_BLASLT_DTYPE_FP8_E4M3;
            lp.dtype_c = GGML_BLASLT_DTYPE_F32;
            lp.dtype_d = GGML_BLASLT_DTYPE_F32;
            lp.compute = GGML_BLASLT_COMPUTE_32F;
            lp.alpha   = 1.0f;
            lp.beta    = 0.0f;
            lp.A       = w_codes;
            lp.B       = d_x_fp8;
            lp.C       = d_y_f32;
            lp.D       = d_y_f32;
            lp.scale_a = d_one;
            lp.scale_b = d_scale_x;

            if (!ggml_cuda_blaslt_gemm(cur_dev, lp, stream)) {
                continue;
            }

            {
                const dim3 blk(256, 1, 1);
                const dim3 grd((unsigned int) ((d_out + 255) / 256), (unsigned int) m_grp, 1);
                k_dynaexq_scale_scatter_y_f32<<<grd, blk, 0, stream>>>(
                    d_y_f32, row_scales, d_pairs, (char *) y_dst, m_grp, d_out, n_used, y_nb1, y_nb2);
            }

            if (remaining_ptrs.empty()) {
                remaining_ptrs.assign(slot_ptrs_host, slot_ptrs_host + n_pairs);
                active_ptrs = remaining_ptrs.data();
            }
            for (int32_t p_idx : pairs) {
                remaining_ptrs[(size_t) p_idx] = nullptr;
            }
            remaining_hot -= m_grp;
        }
    }

    if (remaining_hot <= 0) {
        const cudaError_t launch_err = cudaGetLastError();
        return (launch_err == cudaSuccess) ? 0 : (int) launch_err;
    }

    const int64_t total_warps = d_out * n_pairs;
    const int64_t grid_x      = (total_warps + DYNAEXQ_NWARPS - 1) / DYNAEXQ_NWARPS;
    if (grid_x <= 0) {
        return 0;
    }

    if (n_pairs <= DYNAEXQ_INLINE_MAX_PAIRS) {
        dynaexq_inline_ptrs inl{};
        for (int64_t i = 0; i < n_pairs; ++i) {
            const bool valid_id = (ids_host == nullptr) || (ids_host[i] >= 0);
            inl.ptrs[i] = valid_id ? active_ptrs[i] : nullptr;
        }
        if (hp_dtype == GGML_DYNAEXQ_DTYPE_FP8_E4M3) {
            k_dynaexq_override_fp8_f32<true><<<(unsigned int) grid_x, DYNAEXQ_BLOCK_SIZE, 0, stream>>>(
                (const char *) x,
                (char *) y_dst,
                nullptr,
                inl,
                d_out, d_in, n_used, n_tok, n_x,
                x_nb1, x_nb2, y_nb1, y_nb2);
        } else {
            k_dynaexq_override_f16_f32<true><<<(unsigned int) grid_x, DYNAEXQ_BLOCK_SIZE, 0, stream>>>(
                (const char *) x,
                (char *) y_dst,
                nullptr,
                inl,
                d_out, d_in, n_used, n_tok, n_x,
                x_nb1, x_nb2, y_nb1, y_nb2);
        }
    } else {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            return -1;
        }
        void ** dev_ptrs = dynaexq_get_stream_ptr_buf(dev, stream, (size_t) n_pairs);
        if (!dev_ptrs) {
            return -1;
        }

        // Stage into pageable host vector so CUDA guarantees the source copy completes
        // before returning even if caller frees `slot_ptrs_host` immediately.
        std::vector<const void *> staged((size_t) n_pairs, nullptr);
        for (int64_t i = 0; i < n_pairs; ++i) {
            const bool valid_id = (ids_host == nullptr) || (ids_host[i] >= 0);
            staged[(size_t) i] = valid_id ? active_ptrs[i] : nullptr;
        }
        const cudaError_t cp_err = cudaMemcpyAsync(
            dev_ptrs,
            staged.data(),
            (size_t) n_pairs * sizeof(void *),
            cudaMemcpyHostToDevice,
            stream);
        if (cp_err != cudaSuccess) {
            return (int) cp_err;
        }

        const dynaexq_inline_ptrs empty_inl{};
        if (hp_dtype == GGML_DYNAEXQ_DTYPE_FP8_E4M3) {
            k_dynaexq_override_fp8_f32<false><<<(unsigned int) grid_x, DYNAEXQ_BLOCK_SIZE, 0, stream>>>(
                (const char *) x,
                (char *) y_dst,
                (const void * const *) dev_ptrs,
                empty_inl,
                d_out, d_in, n_used, n_tok, n_x,
                x_nb1, x_nb2, y_nb1, y_nb2);
        } else {
            k_dynaexq_override_f16_f32<false><<<(unsigned int) grid_x, DYNAEXQ_BLOCK_SIZE, 0, stream>>>(
                (const char *) x,
                (char *) y_dst,
                (const void * const *) dev_ptrs,
                empty_inl,
                d_out, d_in, n_used, n_tok, n_x,
                x_nb1, x_nb2, y_nb1, y_nb2);
        }
    }

    const cudaError_t launch_err = cudaGetLastError();
    return (launch_err == cudaSuccess) ? 0 : (int) launch_err;
}

GGML_BACKEND_API int ggml_cuda_dynaexq_override_f32(
        const float   * x,
        const int32_t * ids_host,
        void * const  * slot_ptrs_host,
        float         * y_dst,
        int64_t         d_out,
        int64_t         d_in,
        int64_t         n_used,
        int64_t         n_tok,
        int64_t         n_x,
        int             hp_dtype,
        cudaStream_t    stream) {
    if (d_out <= 0 || d_in <= 0 || n_used <= 0 || n_tok <= 0 || n_x <= 0) {
        return -1;
    }
    const size_t x_nb1 = (size_t) d_in * sizeof(float);
    const size_t x_nb2 = (size_t) n_x * x_nb1;
    const size_t y_nb1 = (size_t) d_out * sizeof(float);
    const size_t y_nb2 = (size_t) n_used * y_nb1;
    return ggml_cuda_dynaexq_override_strided_f32(
        x, ids_host, slot_ptrs_host, y_dst,
        d_out, d_in, n_used, n_tok, n_x,
        x_nb1, x_nb2, y_nb1, y_nb2,
        hp_dtype, stream);
}

} // extern "C"

// =================================================================================================
// GGML CUDA Backend Op Integration (`ggml-cuda.cu`)
// =================================================================================================

bool ggml_cuda_dynaexq_override_supported(const ggml_tensor * op) {
    if (!op || !op->src[0] || !op->src[1] || !op->src[2]) {
        return false;
    }
    const ggml_tensor * y_floor = op->src[0];
    const ggml_tensor * x       = op->src[1];
    const ggml_tensor * ids     = op->src[2];

    if (op->type != GGML_TYPE_F32 || y_floor->type != GGML_TYPE_F32 ||
        x->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }
    if (op->nb[0] != sizeof(float) || y_floor->nb[0] != sizeof(float) ||
        x->nb[0] != sizeof(float) || ids->nb[0] != sizeof(int32_t)) {
        return false;
    }
    if (op->ne[2] > 1 && ids->nb[1] < (size_t) op->ne[1] * sizeof(int32_t)) {
        return false;
    }
    if (op->ne[3] != 1 || y_floor->ne[3] != 1 || x->ne[3] != 1 ||
        ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }
    if (op->ne[0] <= 0 || op->ne[1] <= 0 || op->ne[2] <= 0 ||
        x->ne[0] <= 0 || x->ne[1] <= 0) {
        return false;
    }
    if (y_floor->ne[0] != op->ne[0] || y_floor->ne[1] != op->ne[1] || y_floor->ne[2] != op->ne[2] ||
        x->ne[2] != op->ne[2] ||
        ids->ne[0] != op->ne[1] || ids->ne[1] != op->ne[2] ||
        (op->ne[1] % x->ne[1]) != 0) {
        return false;
    }

    ggml_dynaexq_override_params params{};
    std::memcpy(&params, op->op_params, sizeof(params));
    if (params.hp_dtype != GGML_DYNAEXQ_DTYPE_FP8_E4M3 &&
        params.hp_dtype != GGML_DYNAEXQ_DTYPE_F16) {
        return false;
    }
    return true;
}

void ggml_cuda_dynaexq_override_ggml_op(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_dynaexq_override_supported(dst));

    const ggml_tensor * y_floor = dst->src[0];
    const ggml_tensor * x       = dst->src[1];
    const ggml_tensor * ids     = dst->src[2];
    cudaStream_t        stream  = ctx.stream();

    const int64_t d_out  = dst->ne[0];
    const int64_t n_used = dst->ne[1];
    const int64_t n_tok  = dst->ne[2];
    const int64_t d_in   = x->ne[0];
    const int64_t n_x    = x->ne[1];

    // Step 1: Preserve y_floor when running out-of-place (zero-copy when dst aliases y_floor).
    if (dst->data != y_floor->data) {
        if (ggml_is_contiguous(y_floor) && ggml_is_contiguous(dst)) {
            CUDA_CHECK(cudaMemcpyAsync(
                dst->data, y_floor->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, stream));
        } else {
            const int64_t total = d_out * n_used * n_tok;
            const int64_t grid  = (total + DYNAEXQ_BLOCK_SIZE - 1) / DYNAEXQ_BLOCK_SIZE;
            k_dynaexq_copy_3d_f32<<<(unsigned int) grid, DYNAEXQ_BLOCK_SIZE, 0, stream>>>(
                (const char *) y_floor->data,
                (char *) dst->data,
                d_out, n_used, n_tok,
                y_floor->nb[1], y_floor->nb[2],
                dst->nb[1], dst->nb[2]);
            CUDA_CHECK(cudaGetLastError());
        }
    }

    ggml_dynaexq_override_params params{};
    std::memcpy(&params, dst->op_params, sizeof(params));
    if (params.mgr == nullptr) {
        return;
    }

    const ggml_dynaexq_op_hooks * hooks = params.hooks
        ? params.hooks
        : g_dynaexq_hooks.load(std::memory_order_acquire);
    if (!hooks || !hooks->acquire_slots || !hooks->release_slots) {
        return;
    }

#if defined(GGML_USE_HIP)
    // Defensive guard: never perform host D2H sync / callbacks inside HIP graph capture.
    hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &cap_status) == hipSuccess &&
        cap_status != hipStreamCaptureStatusNone) {
        return;
    }
#elif !defined(GGML_USE_MUSA)
    // Defensive guard: never perform host D2H sync / callbacks inside CUDA graph capture.
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return;
    }
#endif

    const int64_t n_pairs = n_used * n_tok;
    if (n_pairs <= 0 || n_pairs > (int64_t) INT32_MAX) {
        return;
    }

    // Step 2: Copy tiny `ids` [n_used, n_tok] (typically 32 bytes for top-8 decode) D2H.
    std::vector<int32_t> ids_host((size_t) n_pairs, -1);
    if (n_tok == 1 || ggml_is_contiguous(ids)) {
        CUDA_CHECK(cudaMemcpyAsync(
            ids_host.data(),
            ids->data,
            (size_t) n_pairs * sizeof(int32_t),
            cudaMemcpyDeviceToHost,
            stream));
    } else {
        CUDA_CHECK(cudaMemcpy2DAsync(
            ids_host.data(),
            (size_t) n_used * sizeof(int32_t),
            ids->data,
            ids->nb[1],
            (size_t) n_used * sizeof(int32_t),
            (size_t) n_tok,
            cudaMemcpyDeviceToHost,
            stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Step 3: Lock-free refcounted borrow of RESIDENT hot VRAM slots + async routing update.
    std::vector<void *>  slot_ptrs_host((size_t) n_pairs, nullptr);
    std::vector<int32_t> slot_handles_host((size_t) n_pairs, -1);

    const int32_t hot_hits = hooks->acquire_slots(
        params.mgr,
        params.layer,
        ids_host.data(),
        (int32_t) n_pairs,
        slot_ptrs_host.data(),
        slot_handles_host.data());

    if (params.record_routing && hooks->record_routing) {
        for (int64_t t = 0; t < n_tok; ++t) {
            hooks->record_routing(
                params.mgr,
                params.layer,
                ids_host.data() + t * n_used,
                (int32_t) n_used);
        }
    }

    if (hot_hits <= 0) {
        return; // Zero hot hits: keep y_floor intact with zero kernel launch overhead.
    }

    // Step 4: Launch warp-parallel FP8 E4M3 / F16 hot-expert override kernel on `stream`.
    const int launch_rc = ggml_cuda_dynaexq_override_strided_f32(
        (const float *) x->data,
        ids_host.data(),
        slot_ptrs_host.data(),
        (float *) dst->data,
        d_out, d_in, n_used, n_tok, n_x,
        x->nb[1], x->nb[2],
        dst->nb[1], dst->nb[2],
        params.hp_dtype,
        stream);

    // Step 5: Release refcounted slot handles strictly AFTER the GPU kernel completes!
    // Using `cudaLaunchHostFunc` keeps inference 100% async and guarantees zero UAF even
    // under aggressive background eviction.
    auto * payload = new (std::nothrow) dynaexq_release_payload();
    if (payload && launch_rc == 0) {
        payload->mgr        = params.mgr;
        payload->release_fn = hooks->release_slots;
        payload->handles.reserve((size_t) hot_hits);
        for (int64_t i = 0; i < n_pairs; ++i) {
            if (slot_handles_host[(size_t) i] >= 0) {
                payload->handles.push_back(slot_handles_host[(size_t) i]);
            }
        }
        const cudaError_t cb_err = cudaLaunchHostFunc(stream, dynaexq_release_host_cb, payload);
        if (cb_err != cudaSuccess) {
            // Safe fallback: wait for kernel completion before releasing slot refcounts.
            (void) cudaStreamSynchronize(stream);
            dynaexq_release_host_cb(payload);
        }
    } else {
        delete payload;
        (void) cudaStreamSynchronize(stream);
        hooks->release_slots(params.mgr, slot_handles_host.data(), (int32_t) n_pairs);
    }
}
