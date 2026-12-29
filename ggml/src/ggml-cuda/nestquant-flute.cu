#include "nestquant-flute.cuh"
#include "mma.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "blaslt.cuh"
#include "common.cuh"
#include "common-context.cuh"
#include "common-math.cuh"
#include "common-float.cuh"
#include "common-arch.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <type_traits>
#include <vector>

namespace {

// ============================================================================
// Per-Device Cached Workspace for Tiny SVDQuant Intermediate Z [N, rank]
// (Never materializes full [M, K] low-rank matrix!)
// ============================================================================

struct NqfWorkspace {
    void * ptr   = nullptr;
    size_t bytes = 0;
};

static std::mutex                                      g_nqf_ws_mutex;
static std::map<std::pair<int, cudaStream_t>, NqfWorkspace> g_nqf_ws_map;

static void * nqf_get_workspace(int dev, cudaStream_t stream, size_t needed) {
    std::lock_guard<std::mutex> lock(g_nqf_ws_mutex);
    NqfWorkspace & ws = g_nqf_ws_map[{ dev, stream }];
    if (needed > ws.bytes) {
        if (ws.ptr != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaFree(ws.ptr));
            ws.ptr   = nullptr;
            ws.bytes = 0;
        }
        const size_t alloc_bytes = std::max<size_t>(needed, 65536u);
        CUDA_CHECK(cudaMalloc(&ws.ptr, alloc_bytes));
        ws.bytes = alloc_bytes;
    }
    return ws.ptr;
}

static void nqf_release_stream_workspace(int dev, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(g_nqf_ws_mutex);
    auto it = g_nqf_ws_map.find({ dev, stream });
    if (it != g_nqf_ws_map.end()) {
        if (it->second.ptr != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaFree(it->second.ptr));
        }
        g_nqf_ws_map.erase(it);
    }
}

// ============================================================================
// Exact Integer Conway-Sloane E8 Voronoi Decoder (Device, Bit-Identical to CPU)
// ============================================================================

static __device__ __forceinline__ int nqf_floor_div_pos(int a, int d) {
    const int q = a / d;
    const int r = a % d;
    return q - (r < 0 ? 1 : 0);
}

template <int Q>
static __device__ __forceinline__ int nqf_d8_closest_int_scaled(
        const int y_num[8],
        int       f_out[8]) {
    constexpr int D = 2 * Q;
    int err[8];
    int sum_f = 0;

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int fi = nqf_floor_div_pos(y_num[i] + Q, D);
        f_out[i] = fi;
        err[i]   = y_num[i] - D * fi;
        sum_f   += fi;
    }

    if ((sum_f % 2) != 0) {
        int best_k   = 0;
        int best_abs = -1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int ae = err[i] < 0 ? -err[i] : err[i];
            if (ae > best_abs) {
                best_abs = ae;
                best_k   = i;
            }
        }
        f_out[best_k] += (err[best_k] >= 0 ? 1 : -1);
    }

    int dist2 = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = y_num[i] - D * f_out[i];
        dist2 += e * e;
    }
    return dist2;
}

template <int Q>
static __device__ __forceinline__ void nqf_e8_voronoi_decode_int(
        const int u[8],
        float4 &  w0,
        float4 &  w1) {
    const int h = u[7];
    int y_2q[8];
    y_2q[0] = 4 * u[0] - 2 * u[1] + h;
    y_2q[1] = 2 * u[1] - 2 * u[2] + h;
    y_2q[2] = 2 * u[2] - 2 * u[3] + h;
    y_2q[3] = 2 * u[3] - 2 * u[4] + h;
    y_2q[4] = 2 * u[4] - 2 * u[5] + h;
    y_2q[5] = 2 * u[5] - 2 * u[6] + h;
    y_2q[6] = 2 * u[6]            + h;
    y_2q[7] =                       h;

    int f0[8];
    const int d0 = nqf_d8_closest_int_scaled<Q>(y_2q, f0);

    int y_half[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        y_half[i] = y_2q[i] - Q;
    }
    int g1[8];
    const int d1 = nqf_d8_closest_int_scaled<Q>(y_half, g1);

    float p[8];
    if (d0 <= d1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            p[i] = 0.5f * (float) (y_2q[i] - Q * (2 * f0[i]));
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            p[i] = 0.5f * (float) (y_2q[i] - Q * (2 * g1[i] + 1));
        }
    }

    w0 = make_float4(p[0], p[1], p[2], p[3]);
    w1 = make_float4(p[4], p[5], p[6], p[7]);
}

static __device__ __forceinline__ void nqf_e8_q4_voronoi_decode(
        uint16_t code,
        float4 & w0,
        float4 & w1) {
    int u[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        u[i] = (int) ((code >> (2 * i)) & 3u);
    }
    nqf_e8_voronoi_decode_int<4>(u, w0, w1);
}

static __device__ __forceinline__ void nqf_e8_q3_voronoi_decode(
        uint16_t code,
        float4 & w0,
        float4 & w1) {
    int u[8];
    uint16_t v = code;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        u[i] = (int) (v % 3u);
        v    = (uint16_t) (v / 3u);
    }
    nqf_e8_voronoi_decode_int<3>(u, w0, w1);
}

static __device__ __forceinline__ void nqf_e8_q2_voronoi_decode(
        uint8_t  code,
        float4 & w0,
        float4 & w1) {
    int u[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        u[i] = (int) ((code >> i) & 1u);
    }
    nqf_e8_voronoi_decode_int<2>(u, w0, w1);
}

// ============================================================================
// SVDQuant Stage-1 Projection Kernel: Z[N, rank] = X[N, K] @ L2[rank, K]^T
// ============================================================================

static __global__ void nqf_svdquant_proj_l2_kernel(
        const float *    __restrict__ X,
        const uint16_t * __restrict__ L2_f16,
        float *          __restrict__ Z,
        int                           K,
        int                           rank) {
    constexpr int BLOCK_THREADS = 256;
    constexpr int N_WARPS       = BLOCK_THREADS / WARP_SIZE;

    __shared__ float smem[N_WARPS];

    const int n       = (int) blockIdx.x;
    const int r       = (int) blockIdx.y;
    const int tid     = (int) threadIdx.x;
    const int lane    = tid & (WARP_SIZE - 1);
    const int warp_id = tid / WARP_SIZE;

    const float * x_row  = X + (int64_t) n * (int64_t) K;
    const half *  l2_row = reinterpret_cast<const half *>(L2_f16) + (int64_t) r * (int64_t) K;

    float sum = 0.0f;
    if ((K & 1) == 0) {
        const int      k2   = K >> 1;
        const float2 * x2   = reinterpret_cast<const float2 *>(x_row);
        const half2 *  l2h2 = reinterpret_cast<const half2 *>(l2_row);
        for (int i = tid; i < k2; i += BLOCK_THREADS) {
            const float2 xv = x2[i];
            const float2 lv = __half22float2(l2h2[i]);
            sum = fmaf(xv.x, lv.x, fmaf(xv.y, lv.y, sum));
        }
    } else {
        for (int k = tid; k < K; k += BLOCK_THREADS) {
            sum = fmaf(x_row[k], __half2float(l2_row[k]), sum);
        }
    }

    sum = warp_reduce_sum<WARP_SIZE>(sum);
    if (lane == 0) {
        smem[warp_id] = sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane < N_WARPS) ? smem[lane] : 0.0f;
        val = warp_reduce_sum<WARP_SIZE>(val);
        if (lane == 0) {
            Z[(int64_t) n * (int64_t) rank + r] = val;
        }
    }
}

// ============================================================================
// Kernel 1: FLUTE SRAM-LUT mpGEMM (2-bit: 4-way float4 LUT, 4-bit: 2-way float2 LUT)
// With Optional Fused SVDQuant FP16 Low-Rank Outlier Epilogue
static __global__ void nqf_svdquant_add_l1_kernel(
        const float *    __restrict__ Z,
        const uint16_t * __restrict__ L1_f16,
        float *          __restrict__ Y,
        int                           M,
        int                           rank) {
    const int m = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int n = (int) blockIdx.y;
    if (m >= M) {
        return;
    }
    const float * z_row  = Z + (int64_t) n * (int64_t) rank;
    const half  * l1_row = reinterpret_cast<const half *>(L1_f16) + (int64_t) m * (int64_t) rank;
    float sum = 0.0f;
    for (int r = 0; r < rank; ++r) {
        sum = fmaf(z_row[r], __half2float(l1_row[r]), sum);
    }
    Y[(int64_t) n * (int64_t) M + m] += sum;
}

#if !defined(GGML_USE_HIP)
#    define NQF_SET_SHMEM_OPTIN(kernel, dev_id, nbytes, smpb_limit)                                                   \
        do {                                                                                                          \
            if ((nbytes) > (smpb_limit)) {                                                                            \
                static size_t nqf_shmem_max_[GGML_CUDA_MAX_DEVICES] = { 0 };                                          \
                if ((nbytes) > nqf_shmem_max_[(dev_id)]) {                                                            \
                    CUDA_CHECK(cudaFuncSetAttribute((kernel), cudaFuncAttributeMaxDynamicSharedMemorySize,            \
                                                    (int) (nbytes)));                                                 \
                    nqf_shmem_max_[(dev_id)] = (nbytes);                                                              \
                }                                                                                                     \
            }                                                                                                         \
        } while (0)
#else
#    define NQF_SET_SHMEM_OPTIN(kernel, dev_id, nbytes, smpb_limit) \
        do {                                                        \
            GGML_UNUSED(dev_id);                                    \
            GGML_UNUSED(nbytes);                                    \
            GGML_UNUSED(smpb_limit);                                \
        } while (0)
#endif

// ============================================================================

template <int BN>
static __global__ void nqf_flute_2bit_gemm_kernel(
        const float *    __restrict__ X,
        const uint8_t *  __restrict__ W_packed,
        const uint16_t * __restrict__ W_scales_f16,
        const float *    __restrict__ vec_lut,
        const float *    __restrict__ Z,
        const uint16_t * __restrict__ L1_f16,
        float *          __restrict__ Y,
        int                           M,
        int                           N,
        int                           K,
        int                           group_size,
        int                           rank) {
    constexpr int WARPS_PER_BLOCK = 4;
    __shared__ float4 s_lut[256]; // 4 KB pre-expanded 4-weight vector LUT in SRAM

    const float4 * lut4 = reinterpret_cast<const float4 *>(vec_lut);
    for (int i = (int) threadIdx.x; i < 256; i += (int) blockDim.x) {
        s_lut[i] = lut4[i];
    }
    __syncthreads();

    const int  warp_id = (int) threadIdx.x / WARP_SIZE;
    const int  lane    = (int) threadIdx.x & (WARP_SIZE - 1);
    const int  m       = (int) blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int  n_base  = (int) blockIdx.y * BN;
    const bool valid_m = (m < M);

    float acc[BN];
#pragma unroll
    for (int bi = 0; bi < BN; ++bi) {
        acc[bi] = 0.0f;
    }

    if (valid_m) {
        const int k_bytes   = K >> 2;
        const int grp_bytes = group_size >> 2;
        const int n_groups  = K / group_size;

        const float4 *  X4    = reinterpret_cast<const float4 *>(X);
        const uint8_t * w_row = W_packed + (int64_t) m * (int64_t) k_bytes;
        const half *    s_row = reinterpret_cast<const half *>(W_scales_f16) + (int64_t) m * (int64_t) n_groups;

        if (grp_bytes == WARP_SIZE) {
            // Fast path for group_size == 128 (32 bytes = 1 byte per lane per group, zero division)
            for (int g = 0; g < n_groups; ++g) {
                const float   sc   = __half2float(s_row[g]);
                const int     b    = g * WARP_SIZE + lane;
                const uint8_t code = w_row[b];
                const float4  wv   = s_lut[code];

#pragma unroll
                for (int bi = 0; bi < BN; ++bi) {
                    const int n = n_base + bi;
                    if (n < N) {
                        const float4 xv = X4[(int64_t) n * (int64_t) k_bytes + b];
                        const float  d4 = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, xv.w * wv.w)));
                        acc[bi] = fmaf(sc, d4, acc[bi]);
                    }
                }
            }
        } else {
            for (int b = lane; b < k_bytes; b += WARP_SIZE) {
                const float   sc   = __half2float(s_row[b / grp_bytes]);
                const uint8_t code = w_row[b];
                const float4  wv   = s_lut[code];

#pragma unroll
                for (int bi = 0; bi < BN; ++bi) {
                    const int n = n_base + bi;
                    if (n < N) {
                        const float4 xv = X4[(int64_t) n * (int64_t) k_bytes + b];
                        const float  d4 = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, xv.w * wv.w)));
                        acc[bi] = fmaf(sc, d4, acc[bi]);
                    }
                }
            }
        }

        // Fused SVDQuant FP16 low-rank outlier epilogue: acc[bi] += sum_r Z[n, r] * L1[m, r]
        if (Z != nullptr && L1_f16 != nullptr && rank > 0) {
            const half * l1_row = reinterpret_cast<const half *>(L1_f16) + (int64_t) m * (int64_t) rank;
            for (int r = lane; r < rank; r += WARP_SIZE) {
                const float l1v = __half2float(l1_row[r]);
#pragma unroll
                for (int bi = 0; bi < BN; ++bi) {
                    const int n = n_base + bi;
                    if (n < N) {
                        acc[bi] = fmaf(Z[(int64_t) n * (int64_t) rank + r], l1v, acc[bi]);
                    }
                }
            }
        }
    }

    // Unconditional full-mask warp reduction across all lanes (zero warp divergence)
#pragma unroll
    for (int bi = 0; bi < BN; ++bi) {
        const float sum = warp_reduce_sum<WARP_SIZE>(acc[bi]);
        const int   n   = n_base + bi;
        if (valid_m && lane == 0 && n < N) {
            Y[(int64_t) n * (int64_t) M + m] = sum;
        }
    }
}

template <int BN>
static __global__ void nqf_flute_4bit_gemm_kernel(
        const float *    __restrict__ X,
        const uint8_t *  __restrict__ W_packed,
        const uint16_t * __restrict__ W_scales_f16,
        const float *    __restrict__ vec_lut,
        const float *    __restrict__ Z,
        const uint16_t * __restrict__ L1_f16,
        float *          __restrict__ Y,
        int                           M,
        int                           N,
        int                           K,
        int                           group_size,
        int                           rank) {
    constexpr int WARPS_PER_BLOCK = 4;
    __shared__ float2 s_lut[256]; // 2 KB pre-expanded 2-weight vector LUT in SRAM

    const float2 * lut2 = reinterpret_cast<const float2 *>(vec_lut);
    for (int i = (int) threadIdx.x; i < 256; i += (int) blockDim.x) {
        s_lut[i] = lut2[i];
    }
    __syncthreads();

    const int  warp_id = (int) threadIdx.x / WARP_SIZE;
    const int  lane    = (int) threadIdx.x & (WARP_SIZE - 1);
    const int  m       = (int) blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int  n_base  = (int) blockIdx.y * BN;
    const bool valid_m = (m < M);

    float acc[BN];
#pragma unroll
    for (int bi = 0; bi < BN; ++bi) {
        acc[bi] = 0.0f;
    }

    if (valid_m) {
        const int k_bytes   = K >> 1;
        const int grp_bytes = group_size >> 1;
        const int n_groups  = K / group_size;

        const float2 *  X2    = reinterpret_cast<const float2 *>(X);
        const uint8_t * w_row = W_packed + (int64_t) m * (int64_t) k_bytes;
        const half *    s_row = reinterpret_cast<const half *>(W_scales_f16) + (int64_t) m * (int64_t) n_groups;

        for (int b = lane; b < k_bytes; b += WARP_SIZE) {
            const float   sc   = __half2float(s_row[b / grp_bytes]);
            const uint8_t code = w_row[b];
            const float2  wv   = s_lut[code];

#pragma unroll
            for (int bi = 0; bi < BN; ++bi) {
                const int n = n_base + bi;
                if (n < N) {
                    const float2 xv = X2[(int64_t) n * (int64_t) k_bytes + b];
                    const float  d2 = fmaf(xv.x, wv.x, xv.y * wv.y);
                    acc[bi] = fmaf(sc, d2, acc[bi]);
                }
            }
        }

        if (Z != nullptr && L1_f16 != nullptr && rank > 0) {
            const half * l1_row = reinterpret_cast<const half *>(L1_f16) + (int64_t) m * (int64_t) rank;
            for (int r = lane; r < rank; r += WARP_SIZE) {
                const float l1v = __half2float(l1_row[r]);
#pragma unroll
                for (int bi = 0; bi < BN; ++bi) {
                    const int n = n_base + bi;
                    if (n < N) {
                        acc[bi] = fmaf(Z[(int64_t) n * (int64_t) rank + r], l1v, acc[bi]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int bi = 0; bi < BN; ++bi) {
        const float sum = warp_reduce_sum<WARP_SIZE>(acc[bi]);
        const int   n   = n_base + bi;
        if (valid_m && lane == 0 && n < N) {
            Y[(int64_t) n * (int64_t) M + m] = sum;
        }
    }
}

template <int BN>
static __global__ void nqf_flute_6bit_gemm_kernel(
        const float *    __restrict__ X,
        const uint8_t *  __restrict__ W_packed,
        const uint16_t * __restrict__ W_scales_f16,
        const float *    __restrict__ vec_lut,
        const float *    __restrict__ Z,
        const uint16_t * __restrict__ L1_f16,
        float *          __restrict__ Y,
        int                           M,
        int                           N,
        int                           K,
        int                           group_size,
        int                           rank) {
    constexpr int WARPS_PER_BLOCK = 4;
    __shared__ float s_lut[64]; // 256 B scalar LUT in SRAM

    for (int i = (int) threadIdx.x; i < 64; i += (int) blockDim.x) {
        s_lut[i] = vec_lut[i];
    }
    __syncthreads();

    const int  warp_id = (int) threadIdx.x / WARP_SIZE;
    const int  lane    = (int) threadIdx.x & (WARP_SIZE - 1);
    const int  m       = (int) blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int  n_base  = (int) blockIdx.y * BN;
    const bool valid_m = (m < M);

    float acc[BN];
#pragma unroll
    for (int bi = 0; bi < BN; ++bi) {
        acc[bi] = 0.0f;
    }

    if (valid_m) {
        const int k_quads   = K >> 2;
        const int grp_quads = group_size >> 2;
        const int k_bytes   = k_quads * 3;
        const int n_groups  = K / group_size;

        const float4 *  X4    = reinterpret_cast<const float4 *>(X);
        const uint8_t * w_row = W_packed + (int64_t) m * (int64_t) k_bytes;
        const half *    s_row = reinterpret_cast<const half *>(W_scales_f16) + (int64_t) m * (int64_t) n_groups;

        for (int q = lane; q < k_quads; q += WARP_SIZE) {
            const float    sc = __half2float(s_row[q / grp_quads]);
            const int      b0 = q * 3;
            const uint32_t u  = (uint32_t) w_row[b0] | ((uint32_t) w_row[b0 + 1] << 8) | ((uint32_t) w_row[b0 + 2] << 16);
            const float    w0 = s_lut[ u        & 63u];
            const float    w1 = s_lut[(u >>  6) & 63u];
            const float    w2 = s_lut[(u >> 12) & 63u];
            const float    w3 = s_lut[(u >> 18) & 63u];

#pragma unroll
            for (int bi = 0; bi < BN; ++bi) {
                const int n = n_base + bi;
                if (n < N) {
                    const float4 xv = X4[(int64_t) n * (int64_t) k_quads + q];
                    const float  d4 = fmaf(xv.x, w0, fmaf(xv.y, w1, fmaf(xv.z, w2, xv.w * w3)));
                    acc[bi] = fmaf(sc, d4, acc[bi]);
                }
            }
        }

        if (Z != nullptr && L1_f16 != nullptr && rank > 0) {
            const half * l1_row = reinterpret_cast<const half *>(L1_f16) + (int64_t) m * (int64_t) rank;
            for (int r = lane; r < rank; r += WARP_SIZE) {
                const float l1v = __half2float(l1_row[r]);
#pragma unroll
                for (int bi = 0; bi < BN; ++bi) {
                    const int n = n_base + bi;
                    if (n < N) {
                        acc[bi] = fmaf(Z[(int64_t) n * (int64_t) rank + r], l1v, acc[bi]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int bi = 0; bi < BN; ++bi) {
        const float sum = warp_reduce_sum<WARP_SIZE>(acc[bi]);
        const int   n   = n_base + bi;
        if (valid_m && lane == 0 && n < N) {
            Y[(int64_t) n * (int64_t) M + m] = sum;
        }
    }
}

template <int BN>
static __global__ void nqf_flute_8bit_gemm_kernel(
        const float *    __restrict__ X,
        const uint8_t *  __restrict__ W_packed,
        const uint16_t * __restrict__ W_scales_f16,
        const float *    __restrict__ vec_lut,
        const float *    __restrict__ Z,
        const uint16_t * __restrict__ L1_f16,
        float *          __restrict__ Y,
        int                           M,
        int                           N,
        int                           K,
        int                           group_size,
        int                           rank) {
    constexpr int WARPS_PER_BLOCK = 4;
    __shared__ float s_lut[256]; // 1 KB scalar LUT in SRAM

    for (int i = (int) threadIdx.x; i < 256; i += (int) blockDim.x) {
        s_lut[i] = vec_lut[i];
    }
    __syncthreads();

    const int  warp_id = (int) threadIdx.x / WARP_SIZE;
    const int  lane    = (int) threadIdx.x & (WARP_SIZE - 1);
    const int  m       = (int) blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int  n_base  = (int) blockIdx.y * BN;
    const bool valid_m = (m < M);

    float acc[BN];
#pragma unroll
    for (int bi = 0; bi < BN; ++bi) {
        acc[bi] = 0.0f;
    }

    if (valid_m) {
        const int k_quads   = K >> 2;
        const int grp_quads = group_size >> 2;
        const int n_groups  = K / group_size;

        const float4 *  X4    = reinterpret_cast<const float4 *>(X);
        const uint8_t * w_row = W_packed + (int64_t) m * (int64_t) K;
        const half *    s_row = reinterpret_cast<const half *>(W_scales_f16) + (int64_t) m * (int64_t) n_groups;

        for (int q = lane; q < k_quads; q += WARP_SIZE) {
            const float   sc = __half2float(s_row[q / grp_quads]);
            const int     b0 = q << 2;
            const float   w0 = s_lut[w_row[b0 + 0]];
            const float   w1 = s_lut[w_row[b0 + 1]];
            const float   w2 = s_lut[w_row[b0 + 2]];
            const float   w3 = s_lut[w_row[b0 + 3]];

#pragma unroll
            for (int bi = 0; bi < BN; ++bi) {
                const int n = n_base + bi;
                if (n < N) {
                    const float4 xv = X4[(int64_t) n * (int64_t) k_quads + q];
                    const float  d4 = fmaf(xv.x, w0, fmaf(xv.y, w1, fmaf(xv.z, w2, xv.w * w3)));
                    acc[bi] = fmaf(sc, d4, acc[bi]);
                }
            }
        }

        if (Z != nullptr && L1_f16 != nullptr && rank > 0) {
            const half * l1_row = reinterpret_cast<const half *>(L1_f16) + (int64_t) m * (int64_t) rank;
            for (int r = lane; r < rank; r += WARP_SIZE) {
                const float l1v = __half2float(l1_row[r]);
#pragma unroll
                for (int bi = 0; bi < BN; ++bi) {
                    const int n = n_base + bi;
                    if (n < N) {
                        acc[bi] = fmaf(Z[(int64_t) n * (int64_t) rank + r], l1v, acc[bi]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int bi = 0; bi < BN; ++bi) {
        const float sum = warp_reduce_sum<WARP_SIZE>(acc[bi]);
        const int   n   = n_base + bi;
        if (valid_m && lane == 0 && n < N) {
            Y[(int64_t) n * (int64_t) M + m] = sum;
        }
    }
}

// ============================================================================
// Kernel 2: NestQuant 8D Gosset E8 Packed Lattice GEMV/GEMM
//   - q == 2 (1.0 bpw): 256-entry [256, 8] E8/2E8 coset table in __shared__ SRAM
//   - q == 4 (2.0 bpw): exact in-register Conway-Sloane integer Voronoi decode
// ============================================================================

template <int BN>
static __global__ void nqf_e8_q2_gemm_kernel(
        const float *    __restrict__ X,
        const uint8_t *  __restrict__ W_codes,
        const uint16_t * __restrict__ W_scales_f16,
        const float *    __restrict__ e8_q2_lut,
        const float *    __restrict__ Z,
        const uint16_t * __restrict__ L1_f16,
        float *          __restrict__ Y,
        int                           M,
        int                           N,
        int                           K,
        int                           group_size,
        int                           rank) {
    constexpr int WARPS_PER_BLOCK = 4;
    __shared__ float4 s_e8_lut[256][2]; // 8 KB exact E8/2E8 Voronoi codeword table in SRAM

    if (e8_q2_lut != nullptr) {
        const float4 * lut4 = reinterpret_cast<const float4 *>(e8_q2_lut);
        for (int i = (int) threadIdx.x; i < 512; i += (int) blockDim.x) {
            s_e8_lut[i >> 1][i & 1] = lut4[i];
        }
    } else {
        for (int c = (int) threadIdx.x; c < 256; c += (int) blockDim.x) {
            float4 w0, w1;
            nqf_e8_q2_voronoi_decode((uint8_t) c, w0, w1);
            s_e8_lut[c][0] = w0;
            s_e8_lut[c][1] = w1;
        }
    }
    __syncthreads();

    const int  warp_id = (int) threadIdx.x / WARP_SIZE;
    const int  lane    = (int) threadIdx.x & (WARP_SIZE - 1);
    const int  m       = (int) blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int  n_base  = (int) blockIdx.y * BN;
    const bool valid_m = (m < M);

    float acc[BN];
#pragma unroll
    for (int bi = 0; bi < BN; ++bi) {
        acc[bi] = 0.0f;
    }

    if (valid_m) {
        const int n_blocks8 = K >> 3;
        const int grp_blks8 = group_size >> 3;
        const int n_groups  = K / group_size;
        const int k_float4  = K >> 2;

        const float4 *  X4    = reinterpret_cast<const float4 *>(X);
        const uint8_t * w_row = W_codes + (int64_t) m * (int64_t) n_blocks8;
        const half *    s_row = reinterpret_cast<const half *>(W_scales_f16) + (int64_t) m * (int64_t) n_groups;

        for (int blk = lane; blk < n_blocks8; blk += WARP_SIZE) {
            const float   sc   = __half2float(s_row[blk / grp_blks8]);
            const uint8_t code = w_row[blk];
            const float4  w0   = s_e8_lut[code][0];
            const float4  w1   = s_e8_lut[code][1];

#pragma unroll
            for (int bi = 0; bi < BN; ++bi) {
                const int n = n_base + bi;
                if (n < N) {
                    const int64_t base4 = (int64_t) n * (int64_t) k_float4 + ((int64_t) blk << 1);
                    const float4  x0    = X4[base4 + 0];
                    const float4  x1    = X4[base4 + 1];
                    const float   d0    = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, fmaf(x0.z, w0.z, x0.w * w0.w)));
                    const float   d1    = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, fmaf(x1.z, w1.z, x1.w * w1.w)));
                    acc[bi] = fmaf(sc, d0 + d1, acc[bi]);
                }
            }
        }

        if (Z != nullptr && L1_f16 != nullptr && rank > 0) {
            const half * l1_row = reinterpret_cast<const half *>(L1_f16) + (int64_t) m * (int64_t) rank;
            for (int r = lane; r < rank; r += WARP_SIZE) {
                const float l1v = __half2float(l1_row[r]);
#pragma unroll
                for (int bi = 0; bi < BN; ++bi) {
                    const int n = n_base + bi;
                    if (n < N) {
                        acc[bi] = fmaf(Z[(int64_t) n * (int64_t) rank + r], l1v, acc[bi]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int bi = 0; bi < BN; ++bi) {
        const float sum = warp_reduce_sum<WARP_SIZE>(acc[bi]);
        const int   n   = n_base + bi;
        if (valid_m && lane == 0 && n < N) {
            Y[(int64_t) n * (int64_t) M + m] = sum;
        }
    }
}

template <int BN, int Q>
static __global__ void nqf_e8_q34_gemm_kernel(
        const float *    __restrict__ X,
        const uint16_t * __restrict__ W_codes,
        const uint16_t * __restrict__ W_scales_f16,
        const float *    __restrict__ Z,
        const uint16_t * __restrict__ L1_f16,
        float *          __restrict__ Y,
        int                           M,
        int                           N,
        int                           K,
        int                           group_size,
        int                           rank) {
    constexpr int WARPS_PER_BLOCK = 4;

    const int  warp_id = (int) threadIdx.x / WARP_SIZE;
    const int  lane    = (int) threadIdx.x & (WARP_SIZE - 1);
    const int  m       = (int) blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int  n_base  = (int) blockIdx.y * BN;
    const bool valid_m = (m < M);

    float acc[BN];
#pragma unroll
    for (int bi = 0; bi < BN; ++bi) {
        acc[bi] = 0.0f;
    }

    if (valid_m) {
        const int n_blocks8 = K >> 3;
        const int grp_blks8 = group_size >> 3;
        const int n_groups  = K / group_size;
        const int k_float4  = K >> 2;

        const float4 *   X4    = reinterpret_cast<const float4 *>(X);
        const uint16_t * w_row = W_codes + (int64_t) m * (int64_t) n_blocks8;
        const half *     s_row = reinterpret_cast<const half *>(W_scales_f16) + (int64_t) m * (int64_t) n_groups;

        for (int blk = lane; blk < n_blocks8; blk += WARP_SIZE) {
            const float    sc   = __half2float(s_row[blk / grp_blks8]);
            const uint16_t code = w_row[blk];
            float4 w0, w1;
            if constexpr (Q == 3) {
                nqf_e8_q3_voronoi_decode(code, w0, w1);
            } else {
                nqf_e8_q4_voronoi_decode(code, w0, w1);
            }

#pragma unroll
            for (int bi = 0; bi < BN; ++bi) {
                const int n = n_base + bi;
                if (n < N) {
                    const int64_t base4 = (int64_t) n * (int64_t) k_float4 + ((int64_t) blk << 1);
                    const float4  x0    = X4[base4 + 0];
                    const float4  x1    = X4[base4 + 1];
                    const float   d0    = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, fmaf(x0.z, w0.z, x0.w * w0.w)));
                    const float   d1    = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, fmaf(x1.z, w1.z, x1.w * w1.w)));
                    acc[bi] = fmaf(sc, d0 + d1, acc[bi]);
                }
            }
        }

        if (Z != nullptr && L1_f16 != nullptr && rank > 0) {
            const half * l1_row = reinterpret_cast<const half *>(L1_f16) + (int64_t) m * (int64_t) rank;
            for (int r = lane; r < rank; r += WARP_SIZE) {
                const float l1v = __half2float(l1_row[r]);
#pragma unroll
                for (int bi = 0; bi < BN; ++bi) {
                    const int n = n_base + bi;
                    if (n < N) {
                        acc[bi] = fmaf(Z[(int64_t) n * (int64_t) rank + r], l1v, acc[bi]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int bi = 0; bi < BN; ++bi) {
        const float sum = warp_reduce_sum<WARP_SIZE>(acc[bi]);
        const int   n   = n_base + bi;
        if (valid_m && lane == 0 && n < N) {
            Y[(int64_t) n * (int64_t) M + m] = sum;
        }
    }
}

// ============================================================================
// 3D MoE (_ID) Kernels + QTIP Trellis 2D/3D Kernels for GGML CUDA Ops
// ============================================================================

static float * nqf_alloc_z_buf(
        int                           dev,
        cudaStream_t                  stream,
        ggml_cuda_pool_alloc<float> & pool_alloc,
        size_t                        n_floats) {
    const size_t n_bytes = n_floats * sizeof(float);
    // Use persistent per-stream workspace (min 64 KiB, never reallocates once <= 64 KiB)
    // so decode/verify batches incur zero pool allocations and stay HIP-graph capture safe.
    if (n_bytes <= 65536u) {
        return reinterpret_cast<float *>(nqf_get_workspace(dev, stream, n_bytes));
    }
    return pool_alloc.alloc(n_floats);
}

static __global__ void nqf_svdquant_proj_l2_id_kernel(
        const char *    __restrict__ x,
        const char *    __restrict__ l2,
        const char *    __restrict__ ids,
        float *         __restrict__ Z,
        int64_t                      d_in,
        int64_t                      n_used,
        int64_t                      n_x,
        int64_t                      n_expert,
        int32_t                      rank,
        size_t                       x_nb1,
        size_t                       x_nb2,
        size_t                       l2_nb1,
        size_t                       l2_nb2,
        size_t                       ids_nb0,
        size_t                       ids_nb1,
        const int32_t * __restrict__ se_ids = nullptr,
        int32_t                      n_se   = 0) {
    constexpr int BLOCK_THREADS = 128;
    constexpr int N_WARPS       = BLOCK_THREADS / WARP_SIZE;

    __shared__ float smem[N_WARPS];

    const int64_t pair    = (int64_t) blockIdx.x;
    const int32_t r       = (int32_t) blockIdx.y;
    const int     tid     = (int) threadIdx.x;
    const int     lane    = tid & (WARP_SIZE - 1);
    const int     warp_id = tid / WARP_SIZE;

    const int64_t s = pair % n_used;
    const int64_t t = pair / n_used;
    const int32_t e = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
    if (e < 0 || e >= n_expert) {
        if (tid == 0) {
            Z[pair * (int64_t) rank + r] = 0.0f;
        }
        return;
    }
    if (se_ids != nullptr) {
        for (int32_t k = 0; k < n_se; ++k) {
            if (se_ids[k] == e) {
                return;
            }
        }
    }

    const int64_t ix1    = s % n_x;
    const float * x_col  = (const float *) (x  + (size_t) ix1 * x_nb1  + (size_t) t * x_nb2);
    const half *  l2_row = (const half *)  (l2 + (size_t) r   * l2_nb1 + (size_t) e * l2_nb2);

    float sum = 0.0f;
    if ((d_in & 3) == 0 && (((uintptr_t) x_col) & 15) == 0 && (((uintptr_t) l2_row) & 7) == 0) {
        const float4 * x4  = (const float4 *) x_col;
        const uint2 *  l24 = (const uint2 *)  l2_row;
        const int64_t  n4  = d_in >> 2;
        for (int64_t k = tid; k < n4; k += BLOCK_THREADS) {
            const float4 xv = x4[k];
            const uint2  lv = l24[k];
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&lv.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&lv.y));
            sum = fmaf(xv.x, f0.x, fmaf(xv.y, f0.y, fmaf(xv.z, f1.x, fmaf(xv.w, f1.y, sum))));
        }
    } else {
        for (int64_t k = tid; k < d_in; k += BLOCK_THREADS) {
            sum = fmaf(x_col[k], __half2float(l2_row[k]), sum);
        }
    }

    sum = warp_reduce_sum<WARP_SIZE>(sum);
    if (lane == 0) {
        smem[warp_id] = sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane < N_WARPS) ? smem[lane] : 0.0f;
        val = warp_reduce_sum<WARP_SIZE>(val);
        if (lane == 0) {
            Z[pair * (int64_t) rank + r] = val;
        }
    }
}

// Single-launch dual L2 projection for fused Gate+Up SVDQuant decode:
// doubles CU utilization at T=1 and removes 40 launches/token.
static __global__ void nqf_svdquant_proj_l2_dual_id_kernel(
        const char *    __restrict__ x,
        const char *    __restrict__ up_l2,
        const char *    __restrict__ gt_l2,
        const char *    __restrict__ ids,
        float *         __restrict__ Z_up,
        float *         __restrict__ Z_gt,
        int64_t                      d_in,
        int64_t                      n_used,
        int64_t                      n_x,
        int64_t                      n_expert,
        int32_t                      up_rank,
        int32_t                      gt_rank,
        size_t                       x_nb1,
        size_t                       x_nb2,
        size_t                       up_l2_nb1,
        size_t                       up_l2_nb2,
        size_t                       gt_l2_nb1,
        size_t                       gt_l2_nb2,
        size_t                       ids_nb0,
        size_t                       ids_nb1,
        const int32_t * __restrict__ up_se_ids,
        int32_t                      up_n_se,
        const int32_t * __restrict__ gt_se_ids,
        int32_t                      gt_n_se) {
    constexpr int BLOCK_THREADS = 128;
    constexpr int N_WARPS       = BLOCK_THREADS / WARP_SIZE;

    __shared__ float smem[N_WARPS];

    const int64_t pair    = (int64_t) blockIdx.x;
    const int32_t r_all   = (int32_t) blockIdx.y;
    const bool    is_gt   = (r_all >= up_rank);
    const int32_t r       = is_gt ? (r_all - up_rank) : r_all;
    const int32_t rank    = is_gt ? gt_rank : up_rank;
    float *       Z_out   = is_gt ? Z_gt : Z_up;
    const char *  l2_base = is_gt ? gt_l2 : up_l2;
    const size_t  l2_nb1  = is_gt ? gt_l2_nb1 : up_l2_nb1;
    const size_t  l2_nb2  = is_gt ? gt_l2_nb2 : up_l2_nb2;
    const int32_t * se_p  = is_gt ? gt_se_ids : up_se_ids;
    const int32_t   n_se  = is_gt ? gt_n_se : up_n_se;

    const int tid     = (int) threadIdx.x;
    const int lane    = tid & (WARP_SIZE - 1);
    const int warp_id = tid / WARP_SIZE;

    const int64_t s = pair % n_used;
    const int64_t t = pair / n_used;
    const int32_t e = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
    if (e < 0 || e >= n_expert) {
        if (tid == 0) {
            Z_out[pair * (int64_t) rank + r] = 0.0f;
        }
        return;
    }
    if (se_p != nullptr) {
        for (int32_t k = 0; k < n_se; ++k) {
            if (se_p[k] == e) {
                return;
            }
        }
    }

    const int64_t ix1    = s % n_x;
    const float * x_col  = (const float *) (x       + (size_t) ix1 * x_nb1  + (size_t) t * x_nb2);
    const half *  l2_row = (const half *)  (l2_base + (size_t) r   * l2_nb1 + (size_t) e * l2_nb2);

    float sum = 0.0f;
    if ((d_in & 3) == 0 && (((uintptr_t) x_col) & 15) == 0 && (((uintptr_t) l2_row) & 7) == 0) {
        const float4 * x4  = (const float4 *) x_col;
        const uint2 *  l24 = (const uint2 *)  l2_row;
        const int64_t  n4  = d_in >> 2;
        for (int64_t k = tid; k < n4; k += BLOCK_THREADS) {
            const float4 xv = x4[k];
            const uint2  lv = l24[k];
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&lv.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&lv.y));
            sum = fmaf(xv.x, f0.x, fmaf(xv.y, f0.y, fmaf(xv.z, f1.x, fmaf(xv.w, f1.y, sum))));
        }
    } else {
        for (int64_t k = tid; k < d_in; k += BLOCK_THREADS) {
            sum = fmaf(x_col[k], __half2float(l2_row[k]), sum);
        }
    }

    sum = warp_reduce_sum<WARP_SIZE>(sum);
    if (lane == 0) {
        smem[warp_id] = sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane < N_WARPS) ? smem[lane] : 0.0f;
        val = warp_reduce_sum<WARP_SIZE>(val);
        if (lane == 0) {
            Z_out[pair * (int64_t) rank + r] = val;
        }
    }
}

// Tile-parallel grouped L2 projection for prefill (processes at most 64 tokens per block
// using the WMMA tile worklist so hot super-experts parallelize across all CUs, while loading
// l2_row once into LDS per 64-token tile).
static __global__ void nqf_svdquant_proj_l2_grouped_id_kernel(
        const char *    __restrict__ x,
        const char *    __restrict__ l2,
        float *         __restrict__ Z,
        int64_t                      d_in,
        int64_t                      n_used,
        int64_t                      n_x,
        int32_t                      rank,
        size_t                       x_nb1,
        size_t                       x_nb2,
        size_t                       l2_nb1,
        size_t                       l2_nb2,
        const int32_t * __restrict__ tile_e,
        const int32_t * __restrict__ tile_base,
        const int32_t * __restrict__ tile_mt,
        const int32_t * __restrict__ tile_count,
        const int32_t * __restrict__ d_sorted_s,
        const int32_t * __restrict__ d_sorted_t,
        const int32_t * __restrict__ se_ids,
        int32_t                      n_se) {
    constexpr int BLOCK_THREADS = 128;
    constexpr int N_WARPS       = BLOCK_THREADS / WARP_SIZE;

    const int32_t tile_id = (int32_t) blockIdx.x;
    if (tile_id >= *tile_count) {
        return;
    }
    const int32_t e       = tile_e[tile_id];
    const int32_t p_start = tile_base[tile_id];
    const int32_t p_end   = p_start + tile_mt[tile_id];
    const int32_t r       = (int32_t) blockIdx.y;
    const int     tid     = (int) threadIdx.x;
    const int     lane    = tid & (WARP_SIZE - 1);
    const int     warp_id = tid / WARP_SIZE;

    if (p_start >= p_end) {
        return;
    }
    if (se_ids != nullptr) {
        for (int32_t k = 0; k < n_se; ++k) {
            if (se_ids[k] == e) {
                return;
            }
        }
    }

    extern __shared__ char smem_raw[];
    float * s_red = (float *) smem_raw;                    // 4 * N_WARPS floats
    half *  s_l2  = (half *)  (s_red + 4 * N_WARPS);       // d_in halfs (4-8 KiB)

    const half * l2_row = (const half *) (l2 + (size_t) r * l2_nb1 + (size_t) e * l2_nb2);
    if ((d_in & 3) == 0 && (((uintptr_t) l2_row) & 7) == 0) {
        const uint2 * src4 = (const uint2 *) l2_row;
        uint2 *       dst4 = (uint2 *)       s_l2;
        const int64_t n4   = d_in >> 2;
        for (int64_t k = tid; k < n4; k += BLOCK_THREADS) {
            dst4[k] = src4[k];
        }
    } else {
        for (int64_t k = tid; k < d_in; k += BLOCK_THREADS) {
            s_l2[k] = l2_row[k];
        }
    }
    __syncthreads();

    const bool vec4_ok = ((d_in & 3) == 0) &&
                         ((((uintptr_t) x) & 15) == 0) &&
                         ((x_nb1 & 15) == 0) && ((x_nb2 & 15) == 0);
    const uint2 * s_l24 = (const uint2 *) s_l2;
    const int64_t n4    = d_in >> 2;

    for (int32_t p0 = p_start; p0 < p_end; p0 += 4) {
        const int32_t cnt = (p0 + 4 <= p_end) ? 4 : (p_end - p0);
        const float * xp[4];
        int64_t       pair_idx[4];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < cnt) {
                const int64_t s   = (int64_t) d_sorted_s[p0 + m];
                const int64_t t   = (int64_t) d_sorted_t[p0 + m];
                const int64_t ix1 = s % n_x;
                xp[m]       = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t * x_nb2);
                pair_idx[m] = t * n_used + s;
            } else {
                xp[m]       = xp[0];
                pair_idx[m] = 0;
            }
        }

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (vec4_ok) {
            const float4 * x4_0 = (const float4 *) xp[0];
            const float4 * x4_1 = (const float4 *) xp[1];
            const float4 * x4_2 = (const float4 *) xp[2];
            const float4 * x4_3 = (const float4 *) xp[3];
            for (int64_t k = tid; k < n4; k += BLOCK_THREADS) {
                const uint2  lv = s_l24[k];
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&lv.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&lv.y));
                const float4 v0 = x4_0[k];
                acc0 = fmaf(v0.x, f0.x, fmaf(v0.y, f0.y, fmaf(v0.z, f1.x, fmaf(v0.w, f1.y, acc0))));
                if (cnt > 1) {
                    const float4 v1 = x4_1[k];
                    acc1 = fmaf(v1.x, f0.x, fmaf(v1.y, f0.y, fmaf(v1.z, f1.x, fmaf(v1.w, f1.y, acc1))));
                }
                if (cnt > 2) {
                    const float4 v2 = x4_2[k];
                    acc2 = fmaf(v2.x, f0.x, fmaf(v2.y, f0.y, fmaf(v2.z, f1.x, fmaf(v2.w, f1.y, acc2))));
                }
                if (cnt > 3) {
                    const float4 v3 = x4_3[k];
                    acc3 = fmaf(v3.x, f0.x, fmaf(v3.y, f0.y, fmaf(v3.z, f1.x, fmaf(v3.w, f1.y, acc3))));
                }
            }
        } else {
            for (int64_t k = tid; k < d_in; k += BLOCK_THREADS) {
                const float lv = __half2float(s_l2[k]);
                acc0 = fmaf(xp[0][k], lv, acc0);
                if (cnt > 1) acc1 = fmaf(xp[1][k], lv, acc1);
                if (cnt > 2) acc2 = fmaf(xp[2][k], lv, acc2);
                if (cnt > 3) acc3 = fmaf(xp[3][k], lv, acc3);
            }
        }

        acc0 = warp_reduce_sum<WARP_SIZE>(acc0);
        if (cnt > 1) acc1 = warp_reduce_sum<WARP_SIZE>(acc1);
        if (cnt > 2) acc2 = warp_reduce_sum<WARP_SIZE>(acc2);
        if (cnt > 3) acc3 = warp_reduce_sum<WARP_SIZE>(acc3);
        if (lane == 0) {
            s_red[0 * N_WARPS + warp_id] = acc0;
            if (cnt > 1) s_red[1 * N_WARPS + warp_id] = acc1;
            if (cnt > 2) s_red[2 * N_WARPS + warp_id] = acc2;
            if (cnt > 3) s_red[3 * N_WARPS + warp_id] = acc3;
        }
        __syncthreads();

        if (warp_id == 0 && lane < cnt) {
            float total = 0.0f;
            #pragma unroll
            for (int w = 0; w < N_WARPS; ++w) {
                total += s_red[lane * N_WARPS + w];
            }
            Z[pair_idx[lane] * (int64_t) rank + r] = total;
        }
        __syncthreads();
    }
}

template <int Q>
static __global__ void nqf_e8_id_kernel(
        const char *  __restrict__ codes,
        const char *  __restrict__ scales,
        const char *  __restrict__ x,
        const char *  __restrict__ ids,
        const float * __restrict__ Z,
        const char *  __restrict__ l1,
        char *        __restrict__ dst,
        int64_t                    d_in,
        int64_t                    d_out,
        int64_t                    n_used,
        int64_t                    n_tok,
        int64_t                    n_x,
        int64_t                    n_expert,
        int32_t                    group_size,
        int32_t                    rank,
        size_t                     c_nb1,
        size_t                     c_nb2,
        size_t                     s_nb1,
        size_t                     s_nb2,
        size_t                     x_nb1,
        size_t                     x_nb2,
        size_t                     ids_nb0,
        size_t                     ids_nb1,
        size_t                     l1_nb1,
        size_t                     l1_nb2,
        size_t                     dst_nb1,
        size_t                     dst_nb2) {
    constexpr int WARPS_PER_BLOCK = 4;
    __shared__ float4 s_e8_lut[256][2];

    if constexpr (Q == 2) {
        for (int c = (int) threadIdx.x; c < 256; c += (int) blockDim.x) {
            float4 w0, w1;
            nqf_e8_q2_voronoi_decode((uint8_t) c, w0, w1);
            s_e8_lut[c][0] = w0;
            s_e8_lut[c][1] = w1;
        }
        __syncthreads();
    }

    const int     warp_id     = (int) threadIdx.x / WARP_SIZE;
    const int     lane        = (int) threadIdx.x & (WARP_SIZE - 1);
    const int64_t wid         = (int64_t) blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int64_t total_warps = d_out * n_used * n_tok;
    if (wid >= total_warps) {
        return;
    }

    const int64_t pair = wid / d_out;
    const int64_t r    = wid - pair * d_out;
    const int64_t s    = pair % n_used;
    const int64_t t    = pair / n_used;
    const int32_t e    = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
    if (e < 0 || e >= n_expert) {
        if (lane == 0) {
            ((float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2))[r] = 0.0f;
        }
        return;
    }

    const int64_t ix1       = s % n_x;
    const float * x_col     = (const float *) (x      + (size_t) ix1 * x_nb1 + (size_t) t * x_nb2);
    const half *  s_row     = (const half *)  (scales + (size_t) r   * s_nb1 + (size_t) e * s_nb2);
    const char *  c_row_ptr = codes + (size_t) r * c_nb1 + (size_t) e * c_nb2;

    const int64_t n_blocks8 = d_in >> 3;
    const int64_t grp_blks8 = group_size >> 3;

    float acc = 0.0f;
    for (int64_t blk = lane; blk < n_blocks8; blk += WARP_SIZE) {
        const float sc = __half2float(s_row[blk / grp_blks8]);
        float4 w0, w1;
        if constexpr (Q == 2) {
            const uint8_t code = ((const uint8_t *) c_row_ptr)[blk];
            w0 = s_e8_lut[code][0];
            w1 = s_e8_lut[code][1];
        } else if constexpr (Q == 3) {
            const uint16_t code = ((const uint16_t *) c_row_ptr)[blk];
            nqf_e8_q3_voronoi_decode(code, w0, w1);
        } else {
            const uint16_t code = ((const uint16_t *) c_row_ptr)[blk];
            nqf_e8_q4_voronoi_decode(code, w0, w1);
        }
        const float * x8 = x_col + (blk << 3);
        const float d0 = fmaf(x8[0], w0.x, fmaf(x8[1], w0.y, fmaf(x8[2], w0.z, x8[3] * w0.w)));
        const float d1 = fmaf(x8[4], w1.x, fmaf(x8[5], w1.y, fmaf(x8[6], w1.z, x8[7] * w1.w)));
        acc = fmaf(sc, d0 + d1, acc);
    }

    if (Z != nullptr && l1 != nullptr && rank > 0) {
        const half * l1_row = (const half *) (l1 + (size_t) r * l1_nb1 + (size_t) e * l1_nb2);
        const float * z_row = Z + pair * (int64_t) rank;
        for (int32_t j = lane; j < rank; j += WARP_SIZE) {
            acc = fmaf(z_row[j], __half2float(l1_row[j]), acc);
        }
    }

    acc = warp_reduce_sum<WARP_SIZE>(acc);
    if (lane == 0) {
        ((float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2))[r] = acc;
    }
}

constexpr __host__ __device__ int nqf_flute_lut_floats(int bits) {
    return (bits == 2) ? 1024 : (bits == 4) ? 512 : (bits == 6) ? 64 : (bits == 8) ? 256 : 0;
}

constexpr __host__ __device__ int nqf_flute_chunk_vals(int bits) {
    return (bits == 2) ? 16 : (bits == 4) ? 8 : (bits == 6) ? 16 : (bits == 8) ? 4 : 0;
}

template <int BITS>
static __device__ __forceinline__ float nqf_flute_dot_chunk(
        const uint32_t * __restrict__ p_u32,
        const float    * __restrict__ s_lut_f,
        const float4   * __restrict__ x4,
        int64_t                       c_idx) {
    if constexpr (BITS == 2) {
        const uint32_t word   = p_u32[c_idx];
        const float4 * s_lut4 = (const float4 *) s_lut_f;
        const float4   xv0    = x4[c_idx * 4 + 0];
        const float4   xv1    = x4[c_idx * 4 + 1];
        const float4   xv2    = x4[c_idx * 4 + 2];
        const float4   xv3    = x4[c_idx * 4 + 3];
        const float4   a0     = s_lut4[ word        & 0xFFu];
        const float4   a1     = s_lut4[(word >>  8) & 0xFFu];
        const float4   a2     = s_lut4[(word >> 16) & 0xFFu];
        const float4   a3     = s_lut4[(word >> 24) & 0xFFu];
        return fmaf(xv0.x, a0.x, fmaf(xv0.y, a0.y, fmaf(xv0.z, a0.z, xv0.w * a0.w))) +
               fmaf(xv1.x, a1.x, fmaf(xv1.y, a1.y, fmaf(xv1.z, a1.z, xv1.w * a1.w))) +
               fmaf(xv2.x, a2.x, fmaf(xv2.y, a2.y, fmaf(xv2.z, a2.z, xv2.w * a2.w))) +
               fmaf(xv3.x, a3.x, fmaf(xv3.y, a3.y, fmaf(xv3.z, a3.z, xv3.w * a3.w)));
    } else if constexpr (BITS == 4) {
        const uint32_t word   = p_u32[c_idx];
        const float2 * s_lut2 = (const float2 *) s_lut_f;
        const float4   xv0    = x4[c_idx * 2 + 0];
        const float4   xv1    = x4[c_idx * 2 + 1];
        const float2   a0     = s_lut2[ word        & 0xFFu];
        const float2   a1     = s_lut2[(word >>  8) & 0xFFu];
        const float2   a2     = s_lut2[(word >> 16) & 0xFFu];
        const float2   a3     = s_lut2[(word >> 24) & 0xFFu];
        return fmaf(xv0.x, a0.x, fmaf(xv0.y, a0.y,
               fmaf(xv0.z, a1.x, fmaf(xv0.w, a1.y,
               fmaf(xv1.x, a2.x, fmaf(xv1.y, a2.y,
               fmaf(xv1.z, a3.x,      xv1.w * a3.y)))))));
    } else if constexpr (BITS == 6) {
        const int64_t  wb  = c_idx * 3;
        const uint32_t w0  = p_u32[wb + 0];
        const uint32_t w1  = p_u32[wb + 1];
        const uint32_t w2  = p_u32[wb + 2];
        const float4   xv0 = x4[c_idx * 4 + 0];
        const float4   xv1 = x4[c_idx * 4 + 1];
        const float4   xv2 = x4[c_idx * 4 + 2];
        const float4   xv3 = x4[c_idx * 4 + 3];
        return fmaf(xv0.x, s_lut_f[ w0        & 63u],
               fmaf(xv0.y, s_lut_f[(w0 >>  6) & 63u],
               fmaf(xv0.z, s_lut_f[(w0 >> 12) & 63u], xv0.w * s_lut_f[(w0 >> 18) & 63u]))) +
               fmaf(xv1.x, s_lut_f[(w0 >> 24) & 63u],
               fmaf(xv1.y, s_lut_f[((w0 >> 30) | (w1 << 2)) & 63u],
               fmaf(xv1.z, s_lut_f[(w1 >>  4) & 63u], xv1.w * s_lut_f[(w1 >> 10) & 63u]))) +
               fmaf(xv2.x, s_lut_f[(w1 >> 16) & 63u],
               fmaf(xv2.y, s_lut_f[(w1 >> 22) & 63u],
               fmaf(xv2.z, s_lut_f[((w1 >> 28) | (w2 << 4)) & 63u], xv2.w * s_lut_f[(w2 >> 2) & 63u]))) +
               fmaf(xv3.x, s_lut_f[(w2 >>  8) & 63u],
               fmaf(xv3.y, s_lut_f[(w2 >> 14) & 63u],
               fmaf(xv3.z, s_lut_f[(w2 >> 20) & 63u], xv3.w * s_lut_f[(w2 >> 26) & 63u])));
    } else {
        const uint32_t word = p_u32[c_idx];
        const float4   xv   = x4[c_idx];
        return fmaf(xv.x, s_lut_f[ word        & 0xFFu],
               fmaf(xv.y, s_lut_f[(word >>  8) & 0xFFu],
               fmaf(xv.z, s_lut_f[(word >> 16) & 0xFFu],
                    xv.w * s_lut_f[(word >> 24) & 0xFFu])));
    }
}

template <int BITS>
static __global__ void nqf_flute_id_kernel(
        const char *  __restrict__ packed,
        const char *  __restrict__ scales,
        const float * __restrict__ vec_lut,
        const char *  __restrict__ x,
        const char *  __restrict__ ids,
        const float * __restrict__ Z,
        const char *  __restrict__ l1,
        char *        __restrict__ dst,
        int64_t                    d_in,
        int64_t                    d_out,
        int64_t                    n_used,
        int64_t                    n_tok,
        int64_t                    n_x,
        int64_t                    n_expert,
        int32_t                    group_size,
        int32_t                    rank,
        size_t                     p_nb1,
        size_t                     p_nb2,
        size_t                     s_nb1,
        size_t                     s_nb2,
        size_t                     x_nb1,
        size_t                     x_nb2,
        size_t                     ids_nb0,
        size_t                     ids_nb1,
        size_t                     l1_nb1,
        size_t                     l1_nb2,
        size_t                     dst_nb1,
        size_t                     dst_nb2) {
    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int LUT_FLOATS      = nqf_flute_lut_floats(BITS);
    __shared__ float s_lut[LUT_FLOATS];

    for (int i = (int) threadIdx.x; i < LUT_FLOATS; i += (int) blockDim.x) {
        s_lut[i] = vec_lut[i];
    }
    __syncthreads();

    const int     warp_id     = (int) threadIdx.x / WARP_SIZE;
    const int     lane        = (int) threadIdx.x & (WARP_SIZE - 1);
    const int64_t wid         = (int64_t) blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int64_t total_warps = d_out * n_used * n_tok;
    if (wid >= total_warps) {
        return;
    }

    const int64_t pair = wid / d_out;
    const int64_t r    = wid - pair * d_out;
    const int64_t s    = pair % n_used;
    const int64_t t    = pair / n_used;
    const int32_t e    = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
    if (e < 0 || e >= n_expert) {
        if (lane == 0) {
            ((float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2))[r] = 0.0f;
        }
        return;
    }

    const int64_t ix1       = s % n_x;
    const float *   x_col   = (const float *)   (x      + (size_t) ix1 * x_nb1 + (size_t) t * x_nb2);
    const uint8_t * w_row   = (const uint8_t *) (packed + (size_t) r   * p_nb1 + (size_t) e * p_nb2);
    const half *    s_row   = (const half *)    (scales + (size_t) r   * s_nb1 + (size_t) e * s_nb2);

    float acc = 0.0f;
    if constexpr (BITS == 2 || BITS == 4) {
        constexpr int VALS_PER_BYTE = 8 / BITS;
        const int64_t k_bytes   = d_in / VALS_PER_BYTE;
        const int64_t grp_bytes = group_size / VALS_PER_BYTE;
        for (int64_t b = lane; b < k_bytes; b += WARP_SIZE) {
            const float   sc   = __half2float(s_row[b / grp_bytes]);
            const uint8_t code = w_row[b];
            const float * lv   = s_lut + (int) code * VALS_PER_BYTE;
            const float * xv   = x_col + b * VALS_PER_BYTE;
            if constexpr (BITS == 2) {
                const float d4 = fmaf(xv[0], lv[0], fmaf(xv[1], lv[1], fmaf(xv[2], lv[2], xv[3] * lv[3])));
                acc = fmaf(sc, d4, acc);
            } else {
                const float d2 = fmaf(xv[0], lv[0], xv[1] * lv[1]);
                acc = fmaf(sc, d2, acc);
            }
        }
    } else if constexpr (BITS == 6) {
        const int64_t k_quads   = d_in >> 2;
        const int64_t grp_quads = group_size >> 2;
        for (int64_t q = lane; q < k_quads; q += WARP_SIZE) {
            const float    sc = __half2float(s_row[q / grp_quads]);
            const int64_t  b0 = q * 3;
            const uint32_t u  = (uint32_t) w_row[b0] | ((uint32_t) w_row[b0 + 1] << 8) | ((uint32_t) w_row[b0 + 2] << 16);
            const float *  xv = x_col + (q << 2);
            const float    d4 = fmaf(xv[0], s_lut[ u        & 63u],
                                fmaf(xv[1], s_lut[(u >>  6) & 63u],
                                fmaf(xv[2], s_lut[(u >> 12) & 63u],
                                     xv[3] * s_lut[(u >> 18) & 63u])));
            acc = fmaf(sc, d4, acc);
        }
    } else {
        for (int64_t k = lane; k < d_in; k += WARP_SIZE) {
            const float sc = __half2float(s_row[k / group_size]);
            acc = fmaf(sc, x_col[k] * s_lut[w_row[k]], acc);
        }
    }

    if (Z != nullptr && l1 != nullptr && rank > 0) {
        const half *  l1_row = (const half *) (l1 + (size_t) r * l1_nb1 + (size_t) e * l1_nb2);
        const float * z_row  = Z + pair * (int64_t) rank;
        for (int32_t j = lane; j < rank; j += WARP_SIZE) {
            acc = fmaf(z_row[j], __half2float(l1_row[j]), acc);
        }
    }

    acc = warp_reduce_sum<WARP_SIZE>(acc);
    if (lane == 0) {
        ((float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2))[r] = acc;
    }
}

static __device__ __forceinline__ uint32_t nqf_qtip_read_symbol(
        const uint8_t * p_row,
        int64_t         sym_idx,
        int32_t         R) {
    const int64_t bit_pos = sym_idx * (int64_t) R;
    const int64_t byte_i  = bit_pos >> 3;
    const int32_t bit_off = (int32_t) (bit_pos & 7);
    uint32_t word = (uint32_t) p_row[byte_i];
    if (bit_off + R > 8) {
        word |= ((uint32_t) p_row[byte_i + 1]) << 8;
    }
    return (word >> bit_off) & ((1u << (unsigned) R) - 1u);
}

static __global__ void nqf_qtip_mul_mat_kernel(
        const char *  __restrict__ packed_bits,
        const char *  __restrict__ scales,
        const char *  __restrict__ init_states,
        const float * __restrict__ codebook,
        const char *  __restrict__ x,
        char *        __restrict__ dst,
        int64_t                    d_in,
        int64_t                    d_out,
        int64_t                    n_tok,
        int32_t                    L,
        int32_t                    R,
        int32_t                    group_size,
        size_t                     p_nb1,
        size_t                     s_nb1,
        size_t                     is_nb1,
        size_t                     x_nb1,
        size_t                     dst_nb1) {
    constexpr int WARPS_PER_BLOCK = 4;
    extern __shared__ float s_cb[];

    const int cb_size = 1 << L;
    for (int i = (int) threadIdx.x; i < cb_size; i += (int) blockDim.x) {
        s_cb[i] = codebook[i];
    }
    __syncthreads();

    const int     warp_id     = (int) threadIdx.x / WARP_SIZE;
    const int     lane        = (int) threadIdx.x & (WARP_SIZE - 1);
    const int64_t wid         = (int64_t) blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int64_t total_warps = d_out * n_tok;
    if (wid >= total_warps) {
        return;
    }

    const int64_t tok = wid / d_out;
    const int64_t r   = wid - tok * d_out;

    const uint8_t *  p_row = (const uint8_t *)  (packed_bits + (size_t) r   * p_nb1);
    const half *     s_row = (const half *)     (scales      + (size_t) r   * s_nb1);
    const uint16_t * i_row = (const uint16_t *) (init_states + (size_t) r   * is_nb1);
    const float *    x_col = (const float *)    (x           + (size_t) tok * x_nb1);

    const int64_t  n_groups   = d_in / group_size;
    const uint32_t state_mask = (uint32_t) (cb_size - 1);

    float acc = 0.0f;
    for (int64_t g = lane; g < n_groups; g += WARP_SIZE) {
        const float   sc     = __half2float(s_row[g]);
        uint32_t      st     = ((uint32_t) i_row[g]) & state_mask;
        const int64_t base_k = g * (int64_t) group_size;
        float gsum = 0.0f;
        for (int64_t tk = 0; tk < group_size; ++tk) {
            const uint32_t sym = nqf_qtip_read_symbol(p_row, base_k + tk, R);
            st   = ((st << (unsigned) R) | sym) & state_mask;
            gsum = fmaf(x_col[base_k + tk], s_cb[st], gsum);
        }
        acc = fmaf(sc, gsum, acc);
    }

    acc = warp_reduce_sum<WARP_SIZE>(acc);
    if (lane == 0) {
        ((float *) (dst + (size_t) tok * dst_nb1))[r] = acc;
    }
}

static __global__ void nqf_qtip_mul_mat_id_kernel(
        const char *  __restrict__ packed_bits,
        const char *  __restrict__ scales,
        const char *  __restrict__ init_states,
        const float * __restrict__ codebook,
        const char *  __restrict__ x,
        const char *  __restrict__ ids,
        char *        __restrict__ dst,
        int64_t                    d_in,
        int64_t                    d_out,
        int64_t                    n_used,
        int64_t                    n_tok,
        int64_t                    n_x,
        int64_t                    n_expert,
        int32_t                    L,
        int32_t                    R,
        int32_t                    group_size,
        size_t                     p_nb1,
        size_t                     p_nb2,
        size_t                     s_nb1,
        size_t                     s_nb2,
        size_t                     is_nb1,
        size_t                     is_nb2,
        size_t                     x_nb1,
        size_t                     x_nb2,
        size_t                     ids_nb0,
        size_t                     ids_nb1,
        size_t                     dst_nb1,
        size_t                     dst_nb2) {
    constexpr int WARPS_PER_BLOCK = 4;
    extern __shared__ float s_cb[];

    const int cb_size = 1 << L;
    for (int i = (int) threadIdx.x; i < cb_size; i += (int) blockDim.x) {
        s_cb[i] = codebook[i];
    }
    __syncthreads();

    const int     warp_id     = (int) threadIdx.x / WARP_SIZE;
    const int     lane        = (int) threadIdx.x & (WARP_SIZE - 1);
    const int64_t wid         = (int64_t) blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int64_t total_warps = d_out * n_used * n_tok;
    if (wid >= total_warps) {
        return;
    }

    const int64_t pair = wid / d_out;
    const int64_t r    = wid - pair * d_out;
    const int64_t s    = pair % n_used;
    const int64_t t    = pair / n_used;
    const int32_t e    = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
    if (e < 0 || e >= n_expert) {
        if (lane == 0) {
            ((float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2))[r] = 0.0f;
        }
        return;
    }

    const int64_t    ix1   = s % n_x;
    const uint8_t *  p_row = (const uint8_t *)  (packed_bits + (size_t) r   * p_nb1  + (size_t) e * p_nb2);
    const half *     s_row = (const half *)     (scales      + (size_t) r   * s_nb1  + (size_t) e * s_nb2);
    const uint16_t * i_row = (const uint16_t *) (init_states + (size_t) r   * is_nb1 + (size_t) e * is_nb2);
    const float *    x_col = (const float *)    (x           + (size_t) ix1 * x_nb1  + (size_t) t * x_nb2);

    const int64_t  n_groups   = d_in / group_size;
    const uint32_t state_mask = (uint32_t) (cb_size - 1);

    float acc = 0.0f;
    for (int64_t g = lane; g < n_groups; g += WARP_SIZE) {
        const float   sc     = __half2float(s_row[g]);
        uint32_t      st     = ((uint32_t) i_row[g]) & state_mask;
        const int64_t base_k = g * (int64_t) group_size;
        float gsum = 0.0f;
        for (int64_t tk = 0; tk < group_size; ++tk) {
            const uint32_t sym = nqf_qtip_read_symbol(p_row, base_k + tk, R);
            st   = ((st << (unsigned) R) | sym) & state_mask;
            gsum = fmaf(x_col[base_k + tk], s_cb[st], gsum);
        }
        acc = fmaf(sc, gsum, acc);
    }

    acc = warp_reduce_sum<WARP_SIZE>(acc);
    if (lane == 0) {
        ((float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2))[r] = acc;
    }
}

template <int SUB_WARP>
static __global__ void nqf_qtip_mul_mat_r2_kernel(
        const char *  __restrict__ packed_bits,
        const char *  __restrict__ scales,
        const char *  __restrict__ init_states,
        const float * __restrict__ codebook,
        const char *  __restrict__ x,
        char *        __restrict__ dst,
        int64_t                    d_in,
        int64_t                    d_out,
        int32_t                    L,
        int32_t                    group_size,
        size_t                     p_nb1,
        size_t                     s_nb1,
        size_t                     is_nb1,
        size_t                     x_nb1,
        size_t                     dst_nb1) {
    constexpr int BLOCK_THREADS  = 128;
    constexpr int ROWS_PER_BLOCK = BLOCK_THREADS / SUB_WARP;
    extern __shared__ float smem[];

    const int     cb_size = 1 << L;
    float *       s_cb    = smem;
    float *       s_x     = smem + cb_size;

    const int64_t tok     = (int64_t) blockIdx.y;
    const float * x_col   = (const float *) (x + (size_t) tok * x_nb1);

    for (int i = (int) threadIdx.x; i < cb_size; i += BLOCK_THREADS) {
        s_cb[i] = codebook[i];
    }
    for (int64_t i = (int64_t) threadIdx.x; i < d_in; i += BLOCK_THREADS) {
        s_x[i] = x_col[i];
    }
    __syncthreads();

    const int     sub_id   = (int) threadIdx.x / SUB_WARP;
    const int     sub_lane = (int) threadIdx.x & (SUB_WARP - 1);
    const int64_t r        = (int64_t) blockIdx.x * ROWS_PER_BLOCK + sub_id;
    if (r >= d_out) {
        return;
    }

    const uint32_t * p_u32 = (const uint32_t *) (packed_bits + (size_t) r * p_nb1);
    const half *     s_row = (const half *)     (scales      + (size_t) r * s_nb1);
    const uint16_t * i_row = (const uint16_t *) (init_states + (size_t) r * is_nb1);

    const int64_t  n_groups        = d_in / group_size;
    const int32_t  words_per_group = group_size >> 4;
    const uint32_t state_mask      = (uint32_t) (cb_size - 1);

    float acc = 0.0f;
    for (int64_t g = sub_lane; g < n_groups; g += SUB_WARP) {
        const float      sc   = __half2float(s_row[g]);
        uint32_t         st   = ((uint32_t) i_row[g]) & state_mask;
        const uint32_t * pg   = p_u32 + g * (int64_t) words_per_group;
        const float4 *   x4   = (const float4 *) (s_x + g * (int64_t) group_size);
        float            gsum = 0.0f;
        for (int32_t w = 0; w < words_per_group; ++w) {
            uint32_t word = pg[w];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4   xv  = x4[w * 4 + q];
                const uint32_t st0 = ((st  << 2) | (word & 3u)) & state_mask; word >>= 2;
                const uint32_t st1 = ((st0 << 2) | (word & 3u)) & state_mask; word >>= 2;
                const uint32_t st2 = ((st1 << 2) | (word & 3u)) & state_mask; word >>= 2;
                const uint32_t st3 = ((st2 << 2) | (word & 3u)) & state_mask; word >>= 2;
                st = st3;
                const float w0 = s_cb[st0];
                const float w1 = s_cb[st1];
                const float w2 = s_cb[st2];
                const float w3 = s_cb[st3];
                gsum = fmaf(xv.x, w0, gsum);
                gsum = fmaf(xv.y, w1, gsum);
                gsum = fmaf(xv.z, w2, gsum);
                gsum = fmaf(xv.w, w3, gsum);
            }
        }
        acc = fmaf(sc, gsum, acc);
    }

    acc = warp_reduce_sum<SUB_WARP>(acc);
    if (sub_lane == 0) {
        ((float *) (dst + (size_t) tok * dst_nb1))[r] = acc;
    }
}

// Extract the exact trellis state after processing all 16 2-bit symbols of `prev` (valid for any L <= 12, R == 2).
// Symbols in `prev` are packed LSB-first: sym_k = (prev >> (2 * k)) & 3 for k = 0..15, so the final
// trellis state holds symbols 10..15 in MSB-to-LSB order, masked by `state_mask = (1u << L) - 1`.
static __device__ __forceinline__ uint32_t nqf_qtip_r2_state_from_prev_word(uint32_t prev, uint32_t state_mask) {
    uint32_t st = (prev >> 20) & 3u;
    st = (st << 2) | ((prev >> 22) & 3u);
    st = (st << 2) | ((prev >> 24) & 3u);
    st = (st << 2) | ((prev >> 26) & 3u);
    st = (st << 2) | ((prev >> 28) & 3u);
    st = (st << 2) | ((prev >> 30) & 3u);
    return st & state_mask;
}

// Extract the exact trellis state after processing all 8 4-bit symbols of `prev` (valid for any L <= 12, R == 4).
// Symbols in `prev` are packed LSB-first: sym_k = (prev >> (4 * k)) & 0xFu for k = 0..7, so the final
// trellis state holds symbols 5..7 (12 bits) in MSB-to-LSB order, masked by `state_mask = (1u << L) - 1`.
static __device__ __forceinline__ uint32_t nqf_qtip_r4_state_from_prev_word(uint32_t prev, uint32_t state_mask) {
    uint32_t st = (prev >> 20) & 0xFu;
    st = (st << 4) | ((prev >> 24) & 0xFu);
    st = (st << 4) | ((prev >> 28) & 0xFu);
    return st & state_mask;
}

template <int SUB_WARP>
static __global__ void nqf_qtip_mul_mat_r4_kernel(
        const char *  __restrict__ packed_bits,
        const char *  __restrict__ scales,
        const char *  __restrict__ init_states,
        const float * __restrict__ codebook,
        const char *  __restrict__ x,
        char *        __restrict__ dst,
        int64_t                    d_in,
        int64_t                    d_out,
        int32_t                    L,
        int32_t                    group_size,
        int32_t                    slices_shift,
        size_t                     p_nb1,
        size_t                     s_nb1,
        size_t                     is_nb1,
        size_t                     x_nb1,
        size_t                     dst_nb1) {
    constexpr int BLOCK_THREADS  = 128;
    constexpr int ROWS_PER_BLOCK = BLOCK_THREADS / SUB_WARP;
    extern __shared__ float smem[];

    const int     cb_size = 1 << L;
    float *       s_cb    = smem;
    float *       s_x     = smem + cb_size;

    const int64_t tok     = (int64_t) blockIdx.y;
    const float * x_col   = (const float *) (x + (size_t) tok * x_nb1);

    if ((((uintptr_t) codebook) & 15) == 0 && (cb_size & 3) == 0) {
        const float4 * cb4 = (const float4 *) codebook;
        float4 *       sc4 = (float4 *) s_cb;
        for (int i = (int) threadIdx.x; i < (cb_size >> 2); i += BLOCK_THREADS) {
            sc4[i] = cb4[i];
        }
    } else {
        for (int i = (int) threadIdx.x; i < cb_size; i += BLOCK_THREADS) {
            s_cb[i] = codebook[i];
        }
    }
    if ((((uintptr_t) x_col) & 15) == 0 && (d_in & 3) == 0) {
        const float4 * x4_in = (const float4 *) x_col;
        float4 *       sx4   = (float4 *) s_x;
        for (int64_t i = (int64_t) threadIdx.x; i < (d_in >> 2); i += BLOCK_THREADS) {
            sx4[i] = x4_in[i];
        }
    } else {
        for (int64_t i = (int64_t) threadIdx.x; i < d_in; i += BLOCK_THREADS) {
            s_x[i] = x_col[i];
        }
    }
    __syncthreads();

    const int     sub_id   = (int) threadIdx.x / SUB_WARP;
    const int     sub_lane = (int) threadIdx.x & (SUB_WARP - 1);
    const int64_t r        = (int64_t) blockIdx.x * ROWS_PER_BLOCK + sub_id;
    if (r >= d_out) {
        return;
    }

    const uint32_t * p_u32 = (const uint32_t *) (packed_bits + (size_t) r * p_nb1);
    const half *     s_row = (const half *)     (scales      + (size_t) r * s_nb1);
    const uint16_t * i_row = (const uint16_t *) (init_states + (size_t) r * is_nb1);

    const int64_t  n_groups        = d_in / group_size;
    const int32_t  words_per_group = group_size >> 3;
    const int32_t  slices_mask     = (1 << slices_shift) - 1;
    const int32_t  slice_words     = words_per_group >> slices_shift;
    const int64_t  n_slices        = n_groups << slices_shift;
    const uint32_t state_mask      = (uint32_t) (cb_size - 1);

    float acc = 0.0f;
    for (int64_t sl = sub_lane; sl < n_slices; sl += SUB_WARP) {
        const int64_t    g    = sl >> slices_shift;
        const int32_t    w0   = (int32_t) (sl & (int64_t) slices_mask) * slice_words;
        const float      sc   = __half2float(s_row[g]);
        const uint32_t * pg   = p_u32 + g * (int64_t) words_per_group;
        uint32_t         st   = (w0 == 0)
            ? (((uint32_t) i_row[g]) & state_mask)
            : nqf_qtip_r4_state_from_prev_word(pg[w0 - 1], state_mask);
        const uint32_t * ps   = pg + w0;
        const float4 *   x4   = (const float4 *) (s_x + g * (int64_t) group_size + (int64_t) w0 * 8);
        float            gsum = 0.0f;
        for (int32_t w = 0; w < slice_words; ++w) {
            uint32_t word = ps[w];
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                const float4   xv  = x4[w * 2 + q];
                const uint32_t st0 = ((st  << 4) | (word & 0xFu)) & state_mask; word >>= 4;
                const uint32_t st1 = ((st0 << 4) | (word & 0xFu)) & state_mask; word >>= 4;
                const uint32_t st2 = ((st1 << 4) | (word & 0xFu)) & state_mask; word >>= 4;
                const uint32_t st3 = ((st2 << 4) | (word & 0xFu)) & state_mask; word >>= 4;
                st = st3;
                gsum = fmaf(xv.x, s_cb[st0], gsum);
                gsum = fmaf(xv.y, s_cb[st1], gsum);
                gsum = fmaf(xv.z, s_cb[st2], gsum);
                gsum = fmaf(xv.w, s_cb[st3], gsum);
            }
        }
        acc = fmaf(sc, gsum, acc);
    }

    acc = warp_reduce_sum<SUB_WARP>(acc);
    if (sub_lane == 0) {
        ((float *) (dst + (size_t) tok * dst_nb1))[r] = acc;
    }
}

static __device__ __forceinline__ uint32_t nqf_qtip_r6_state_from_prev_w2(
        uint32_t prev_w2,
        uint32_t state_mask) {
    uint32_t st = (prev_w2 >> 20) & 0x3Fu;
    st = (st << 6) | ((prev_w2 >> 26) & 0x3Fu);
    return st & state_mask;
}

static __device__ __forceinline__ uint32_t nqf_qtip_r8_state_from_prev_word(
        uint32_t prev,
        uint32_t state_mask) {
    uint32_t st = (prev >> 16) & 0xFFu;
    st = (st << 8) | ((prev >> 24) & 0xFFu);
    return st & state_mask;
}

static __device__ __forceinline__ float nqf_qtip_r6_dot_chunk(
        const uint32_t * __restrict__ pg3,
        const float4   * __restrict__ x4,
        const float    * __restrict__ s_cb,
        uint32_t                    & st,
        uint32_t                      state_mask) {
    const uint32_t w0 = pg3[0];
    const uint32_t w1 = pg3[1];
    const uint32_t w2 = pg3[2];
    const float4   xv0 = x4[0];
    const float4   xv1 = x4[1];
    const float4   xv2 = x4[2];
    const float4   xv3 = x4[3];
    float acc = 0.0f;
    st = ((st << 6) | ( w0        & 63u)) & state_mask; acc = fmaf(xv0.x, s_cb[st], acc);
    st = ((st << 6) | ((w0 >>  6) & 63u)) & state_mask; acc = fmaf(xv0.y, s_cb[st], acc);
    st = ((st << 6) | ((w0 >> 12) & 63u)) & state_mask; acc = fmaf(xv0.z, s_cb[st], acc);
    st = ((st << 6) | ((w0 >> 18) & 63u)) & state_mask; acc = fmaf(xv0.w, s_cb[st], acc);
    st = ((st << 6) | ((w0 >> 24) & 63u)) & state_mask; acc = fmaf(xv1.x, s_cb[st], acc);
    st = ((st << 6) | (((w0 >> 30) | (w1 << 2)) & 63u)) & state_mask; acc = fmaf(xv1.y, s_cb[st], acc);
    st = ((st << 6) | ((w1 >>  4) & 63u)) & state_mask; acc = fmaf(xv1.z, s_cb[st], acc);
    st = ((st << 6) | ((w1 >> 10) & 63u)) & state_mask; acc = fmaf(xv1.w, s_cb[st], acc);
    st = ((st << 6) | ((w1 >> 16) & 63u)) & state_mask; acc = fmaf(xv2.x, s_cb[st], acc);
    st = ((st << 6) | ((w1 >> 22) & 63u)) & state_mask; acc = fmaf(xv2.y, s_cb[st], acc);
    st = ((st << 6) | (((w1 >> 28) | (w2 << 4)) & 63u)) & state_mask; acc = fmaf(xv2.z, s_cb[st], acc);
    st = ((st << 6) | ((w2 >>  2) & 63u)) & state_mask; acc = fmaf(xv2.w, s_cb[st], acc);
    st = ((st << 6) | ((w2 >>  8) & 63u)) & state_mask; acc = fmaf(xv3.x, s_cb[st], acc);
    st = ((st << 6) | ((w2 >> 14) & 63u)) & state_mask; acc = fmaf(xv3.y, s_cb[st], acc);
    st = ((st << 6) | ((w2 >> 20) & 63u)) & state_mask; acc = fmaf(xv3.z, s_cb[st], acc);
    st = ((st << 6) | ((w2 >> 26) & 63u)) & state_mask; acc = fmaf(xv3.w, s_cb[st], acc);
    return acc;
}

static __device__ __forceinline__ float nqf_qtip_r8_dot_word(
        uint32_t                      word,
        const float4                & xv,
        const float    * __restrict__ s_cb,
        uint32_t                    & st,
        uint32_t                      state_mask) {
    const uint32_t st0 = ((st  << 8) | ( word        & 0xFFu)) & state_mask;
    const uint32_t st1 = ((st0 << 8) | ((word >>  8) & 0xFFu)) & state_mask;
    const uint32_t st2 = ((st1 << 8) | ((word >> 16) & 0xFFu)) & state_mask;
    const uint32_t st3 = ((st2 << 8) | ((word >> 24) & 0xFFu)) & state_mask;
    st = st3;
    return fmaf(xv.x, s_cb[st0], fmaf(xv.y, s_cb[st1], fmaf(xv.z, s_cb[st2], xv.w * s_cb[st3])));
}

template <int R_VAL, int SUB_WARP>
static __global__ void nqf_qtip_mul_mat_r68_kernel(
        const char *  __restrict__ packed_bits,
        const char *  __restrict__ scales,
        const char *  __restrict__ init_states,
        const float * __restrict__ codebook,
        const char *  __restrict__ x,
        char *        __restrict__ dst,
        int64_t                    d_in,
        int64_t                    d_out,
        int32_t                    L,
        int32_t                    group_size,
        int32_t                    slices_shift,
        size_t                     p_nb1,
        size_t                     s_nb1,
        size_t                     is_nb1,
        size_t                     x_nb1,
        size_t                     dst_nb1) {
    constexpr int BLOCK_THREADS  = 128;
    constexpr int ROWS_PER_BLOCK = BLOCK_THREADS / SUB_WARP;
    extern __shared__ float smem[];

    const int     cb_size = 1 << L;
    float *       s_cb    = smem;
    float *       s_x     = smem + cb_size;

    const int64_t tok     = (int64_t) blockIdx.y;
    const float * x_col   = (const float *) (x + (size_t) tok * x_nb1);

    if ((((uintptr_t) codebook) & 15) == 0 && (cb_size & 3) == 0) {
        const float4 * cb4 = (const float4 *) codebook;
        float4 *       sc4 = (float4 *) s_cb;
        for (int i = (int) threadIdx.x; i < (cb_size >> 2); i += BLOCK_THREADS) {
            sc4[i] = cb4[i];
        }
    } else {
        for (int i = (int) threadIdx.x; i < cb_size; i += BLOCK_THREADS) {
            s_cb[i] = codebook[i];
        }
    }
    if ((((uintptr_t) x_col) & 15) == 0 && (d_in & 3) == 0) {
        const float4 * x4_in = (const float4 *) x_col;
        float4 *       sx4   = (float4 *) s_x;
        for (int64_t i = (int64_t) threadIdx.x; i < (d_in >> 2); i += BLOCK_THREADS) {
            sx4[i] = x4_in[i];
        }
    } else {
        for (int64_t i = (int64_t) threadIdx.x; i < d_in; i += BLOCK_THREADS) {
            s_x[i] = x_col[i];
        }
    }
    __syncthreads();

    const int     sub_id   = (int) threadIdx.x / SUB_WARP;
    const int     sub_lane = (int) threadIdx.x & (SUB_WARP - 1);
    const int64_t r        = (int64_t) blockIdx.x * ROWS_PER_BLOCK + sub_id;
    if (r >= d_out) {
        return;
    }

    const uint32_t * p_u32 = (const uint32_t *) (packed_bits + (size_t) r * p_nb1);
    const half *     s_row = (const half *)     (scales      + (size_t) r * s_nb1);
    const uint16_t * i_row = (const uint16_t *) (init_states + (size_t) r * is_nb1);

    constexpr int  CHUNK_SHIFT      = (R_VAL == 6) ? 4 : 2;
    constexpr int  WORDS_PER_CHUNK  = (R_VAL == 6) ? 3 : 1;
    const int64_t  n_groups         = d_in / group_size;
    const int32_t  chunks_per_group = group_size >> CHUNK_SHIFT;
    const int32_t  slices_mask      = (1 << slices_shift) - 1;
    const int32_t  slice_chunks     = chunks_per_group >> slices_shift;
    const int64_t  n_slices         = n_groups << slices_shift;
    const uint32_t state_mask       = (uint32_t) (cb_size - 1);

    float acc = 0.0f;
    for (int64_t sl = sub_lane; sl < n_slices; sl += SUB_WARP) {
        const int64_t    g  = sl >> slices_shift;
        const int32_t    c0 = (int32_t) (sl & (int64_t) slices_mask) * slice_chunks;
        const float      sc = __half2float(s_row[g]);
        const uint32_t * pg = p_u32 + g * (int64_t) chunks_per_group * WORDS_PER_CHUNK;
        uint32_t         st = (c0 == 0)
            ? (((uint32_t) i_row[g]) & state_mask)
            : ((R_VAL == 6)
                ? nqf_qtip_r6_state_from_prev_w2(pg[(c0 - 1) * 3 + 2], state_mask)
                : nqf_qtip_r8_state_from_prev_word(pg[c0 - 1], state_mask));
        const uint32_t * ps = pg + (int64_t) c0 * WORDS_PER_CHUNK;
        const float4 *   x4 = (const float4 *) (s_x + g * (int64_t) group_size + ((int64_t) c0 << CHUNK_SHIFT));
        float            gsum = 0.0f;
        for (int32_t c = 0; c < slice_chunks; ++c) {
            if constexpr (R_VAL == 6) {
                gsum += nqf_qtip_r6_dot_chunk(ps + c * 3, x4 + c * 4, s_cb, st, state_mask);
            } else {
                gsum += nqf_qtip_r8_dot_word(ps[c], x4[c], s_cb, st, state_mask);
            }
        }
        acc = fmaf(sc, gsum, acc);
    }

    acc = warp_reduce_sum<SUB_WARP>(acc);
    if (sub_lane == 0) {
        ((float *) (dst + (size_t) tok * dst_nb1))[r] = acc;
    }
}

// ============================================================================
// Batched / GEMM Prefill Helpers for QTIP (2D dense + 3D MoE)
// ============================================================================

// Convert strided F32 X [d_in, n_tok] -> contiguous FP16 X_f16 [d_in, n_tok].
static __global__ void nqf_f32_to_f16_2d_kernel(
        const char * __restrict__ x,
        half       * __restrict__ x_f16,
        int64_t                   d_in,
        int64_t                   n_tok,
        size_t                    x_nb1) {
    const int64_t t = (int64_t) blockIdx.y;
    if (t >= n_tok) {
        return;
    }
    const float * src = (const float *) (x + (size_t) t * x_nb1);
    half        * dst = x_f16 + t * d_in;
    if ((d_in & 3) == 0 && ((((uintptr_t) src) & 15) == 0) && ((((uintptr_t) dst) & 7) == 0)) {
        const float4 * s4 = (const float4 *) src;
        uint2        * d4 = (uint2 *) dst;
        const int64_t  n4 = d_in >> 2;
        for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x) {
            const float4 v  = s4[i];
            const half2  h0 = __floats2half2_rn(v.x, v.y);
            const half2  h1 = __floats2half2_rn(v.z, v.w);
            uint2 bits;
            memcpy(&bits.x, &h0, sizeof(uint32_t));
            memcpy(&bits.y, &h1, sizeof(uint32_t));
            d4[i] = bits;
        }
    } else {
        for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < d_in; i += (int64_t) gridDim.x * blockDim.x) {
            dst[i] = __float2half(src[i]);
        }
    }
}

// Gather strided 3D F32 X [d_in, n_x, n_tok] in expert-grouped pair order -> contiguous FP16 [d_in, n_pairs].
static __global__ void nqf_qtip_gather_x_f16_kernel(
        const char    * __restrict__ x,
        half          * __restrict__ x_sorted_f16,
        int64_t                      d_in,
        int64_t                      n_x,
        int64_t                      n_pairs,
        size_t                       x_nb1,
        size_t                       x_nb2,
        const int32_t * __restrict__ sorted_s,
        const int32_t * __restrict__ sorted_t) {
    const int64_t p = (int64_t) blockIdx.y;
    if (p >= n_pairs) {
        return;
    }
    const int32_t s   = sorted_s[p];
    const int32_t t   = sorted_t[p];
    const int64_t ix1 = (n_x == 1) ? 0 : ((int64_t) s % n_x);
    const float * src = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t * x_nb2);
    half        * dst = x_sorted_f16 + p * d_in;
    if ((d_in & 3) == 0 && ((((uintptr_t) src) & 15) == 0) && ((((uintptr_t) dst) & 7) == 0)) {
        const float4 * s4 = (const float4 *) src;
        uint2        * d4 = (uint2 *) dst;
        const int64_t  n4 = d_in >> 2;
        for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x) {
            const float4 v  = s4[i];
            const half2  h0 = __floats2half2_rn(v.x, v.y);
            const half2  h1 = __floats2half2_rn(v.z, v.w);
            uint2 bits;
            memcpy(&bits.x, &h0, sizeof(uint32_t));
            memcpy(&bits.y, &h1, sizeof(uint32_t));
            d4[i] = bits;
        }
    } else {
        for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < d_in; i += (int64_t) gridDim.x * blockDim.x) {
            dst[i] = __float2half(src[i]);
        }
    }
}

// Scatter grouped F32 Y_sorted [d_out, n_pairs] -> dst [d_out, n_used, n_tok] with optional
// fused bias, fused CSR sparse outliers, and invalid-expert zeroing.
static __global__ void nqf_qtip_scatter_y_f32_kernel(
        const float   * __restrict__ y_sorted,
        const char    * __restrict__ x,
        const char    * __restrict__ ids,
        char          * __restrict__ dst,
        int64_t                      d_out,
        int64_t                      n_x,
        int64_t                      n_valid_pairs,
        size_t                       x_nb1,
        size_t                       x_nb2,
        size_t                       ids_nb0,
        size_t                       ids_nb1,
        size_t                       dst_nb1,
        size_t                       dst_nb2,
        const int32_t * __restrict__ sorted_s,
        const int32_t * __restrict__ sorted_t,
        const int32_t * __restrict__ invalid_count,
        const int32_t * __restrict__ invalid_s,
        const int32_t * __restrict__ invalid_t,
        const int32_t * __restrict__ csr_row_ptr,
        const int32_t * __restrict__ csr_col_idx,
        const char    * __restrict__ csr_val,
        bool                         csr_val_f16,
        const char    * __restrict__ bias,
        size_t                       bias_nb1) {
    const int64_t p = (int64_t) blockIdx.y;
    const int64_t r = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (p == 0 && r < d_out) {
        const int32_t n_inv = *invalid_count;
        for (int32_t i = 0; i < n_inv; ++i) {
            float * dst_inv = (float *) (dst + (size_t) invalid_s[i] * dst_nb1 + (size_t) invalid_t[i] * dst_nb2);
            dst_inv[r] = 0.0f;
        }
    }
    if (p >= n_valid_pairs || r >= d_out) {
        return;
    }
    const int32_t s = sorted_s[p];
    const int32_t t = sorted_t[p];
    float v = y_sorted[p * d_out + r];
    if (bias != nullptr || csr_row_ptr != nullptr) {
        const int32_t e = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
        if (csr_row_ptr != nullptr) {
            const int64_t ix1   = (n_x == 1) ? 0 : ((int64_t) s % n_x);
            const float * x_col = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t * x_nb2);
            const int64_t gr    = (int64_t) e * d_out + r;
            const int32_t p0    = csr_row_ptr[gr];
            const int32_t p1    = csr_row_ptr[gr + 1];
            for (int32_t q = p0; q < p1; ++q) {
                const int32_t c  = csr_col_idx[q];
                const float   cv = csr_val_f16
                    ? __half2float(((const half *) csr_val)[q])
                    : ((const float *) csr_val)[q];
                v = fmaf(cv, x_col[c], v);
            }
        }
        if (bias != nullptr) {
            const float * bias_e = (const float *) (bias + (size_t) e * bias_nb1);
            v += bias_e[r];
        }
    }
    float * dst_p = (float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2);
    dst_p[r] = v;
}

// Fast coalesced R == 2 QTIP dequantizer -> FP16 [d_in, d_out] (or chunk of active experts [d_in, d_out, n_active]).
// Decodes every 32-bit word (16 weights) independently in parallel across K using nqf_qtip_r2_state_from_prev_word
// and writes 16-byte coalesced uint4 (8 half) stores.
static __global__ void nqf_qtip_dequant_r2_f16_kernel(
        const char    * __restrict__ packed_bits,
        const char    * __restrict__ scales,
        const char    * __restrict__ init_states,
        const float   * __restrict__ codebook,
        half          * __restrict__ dst_f16,
        int64_t                      d_in,
        int64_t                      d_out,
        int32_t                      L,
        int32_t                      group_size,
        size_t                       p_nb1,
        size_t                       p_nb2,
        size_t                       s_nb1,
        size_t                       s_nb2,
        size_t                       is_nb1,
        size_t                       is_nb2,
        const int32_t * __restrict__ active_experts) {
    constexpr int BLOCK_THREADS  = 128;
    constexpr int ROWS_PER_BLOCK = 4;

    extern __shared__ float s_cb[];
    const int cb_size = 1 << L;
    const int tid     = (int) threadIdx.x;
    if ((((uintptr_t) codebook) & 15) == 0 && (cb_size & 3) == 0) {
        const float4 * cb4 = (const float4 *) codebook;
        float4 *       sc4 = (float4 *) s_cb;
        for (int i = tid; i < (cb_size >> 2); i += BLOCK_THREADS) {
            sc4[i] = cb4[i];
        }
    } else {
        for (int i = tid; i < cb_size; i += BLOCK_THREADS) {
            s_cb[i] = codebook[i];
        }
    }
    __syncthreads();

    const int32_t  ci              = (int32_t) blockIdx.y;
    const int32_t  e               = (active_experts != nullptr) ? active_experts[ci] : 0;
    const uint32_t state_mask      = (uint32_t) (cb_size - 1);
    const int32_t  words_per_group = group_size >> 4;
    const int64_t  words_per_row   = d_in >> 4;

    const char * p_exp = packed_bits + (size_t) e * p_nb2;
    const char * s_exp = scales      + (size_t) e * s_nb2;
    const char * i_exp = init_states + (size_t) e * is_nb2;
    half       * d_exp = dst_f16     + (int64_t) ci * d_out * d_in;

    const int64_t r_base = (int64_t) blockIdx.x * ROWS_PER_BLOCK;
    #pragma unroll
    for (int ri = 0; ri < ROWS_PER_BLOCK; ++ri) {
        const int64_t r = r_base + ri;
        if (r >= d_out) {
            break;
        }
        const uint32_t * p_u32 = (const uint32_t *) (p_exp + (size_t) r * p_nb1);
        const half     * s_row = (const half     *) (s_exp + (size_t) r * s_nb1);
        const uint16_t * i_row = (const uint16_t *) (i_exp + (size_t) r * is_nb1);
        half           * d_row = d_exp + r * d_in;

        for (int64_t w_idx = (int64_t) tid; w_idx < words_per_row; w_idx += BLOCK_THREADS) {
            const int64_t  g      = w_idx / words_per_group;
            const int32_t  w_in_g = (int32_t) (w_idx - g * words_per_group);
            const float    sc     = __half2float(s_row[g]);
            uint32_t       st     = (w_in_g == 0)
                ? (((uint32_t) i_row[g]) & state_mask)
                : nqf_qtip_r2_state_from_prev_word(p_u32[w_idx - 1], state_mask);
            uint32_t word = p_u32[w_idx];
            half2    h2[8];
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const uint32_t st0 = ((st  << 2) | (word & 3u)) & state_mask; word >>= 2;
                const uint32_t st1 = ((st0 << 2) | (word & 3u)) & state_mask; word >>= 2;
                st = st1;
                h2[p] = __floats2half2_rn(sc * s_cb[st0], sc * s_cb[st1]);
            }
            uint4 v0, v1;
            memcpy(&v0, &h2[0], sizeof(v0));
            memcpy(&v1, &h2[4], sizeof(v1));
            uint4 * dst4 = (uint4 *) (d_row + w_idx * 16);
            dst4[0] = v0;
            dst4[1] = v1;
        }
    }
}

// Fast coalesced R == 4 QTIP dequantizer -> FP16 [d_in, d_out] (or chunk of active experts [d_in, d_out, n_active]).
// Decodes every 32-bit word (8 weights) independently in parallel across K using nqf_qtip_r4_state_from_prev_word
// and writes 16-byte coalesced uint4 (8 half) stores.
static __global__ void nqf_qtip_dequant_r4_f16_kernel(
        const char    * __restrict__ packed_bits,
        const char    * __restrict__ scales,
        const char    * __restrict__ init_states,
        const float   * __restrict__ codebook,
        half          * __restrict__ dst_f16,
        int64_t                      d_in,
        int64_t                      d_out,
        int32_t                      L,
        int32_t                      group_size,
        size_t                       p_nb1,
        size_t                       p_nb2,
        size_t                       s_nb1,
        size_t                       s_nb2,
        size_t                       is_nb1,
        size_t                       is_nb2,
        const int32_t * __restrict__ active_experts) {
    constexpr int BLOCK_THREADS  = 128;
    constexpr int ROWS_PER_BLOCK = 4;

    extern __shared__ float s_cb[];
    const int cb_size = 1 << L;
    const int tid     = (int) threadIdx.x;
    if ((((uintptr_t) codebook) & 15) == 0 && (cb_size & 3) == 0) {
        const float4 * cb4 = (const float4 *) codebook;
        float4 *       sc4 = (float4 *) s_cb;
        for (int i = tid; i < (cb_size >> 2); i += BLOCK_THREADS) {
            sc4[i] = cb4[i];
        }
    } else {
        for (int i = tid; i < cb_size; i += BLOCK_THREADS) {
            s_cb[i] = codebook[i];
        }
    }
    __syncthreads();

    const int32_t  ci              = (int32_t) blockIdx.y;
    const int32_t  e               = (active_experts != nullptr) ? active_experts[ci] : 0;
    const uint32_t state_mask      = (uint32_t) (cb_size - 1);
    const int32_t  words_per_group = group_size >> 3;
    const int64_t  words_per_row   = d_in >> 3;

    const char * p_exp = packed_bits + (size_t) e * p_nb2;
    const char * s_exp = scales      + (size_t) e * s_nb2;
    const char * i_exp = init_states + (size_t) e * is_nb2;
    half       * d_exp = dst_f16     + (int64_t) ci * d_out * d_in;

    const int64_t r_base = (int64_t) blockIdx.x * ROWS_PER_BLOCK;
    #pragma unroll
    for (int ri = 0; ri < ROWS_PER_BLOCK; ++ri) {
        const int64_t r = r_base + ri;
        if (r >= d_out) {
            break;
        }
        const uint32_t * p_u32 = (const uint32_t *) (p_exp + (size_t) r * p_nb1);
        const half     * s_row = (const half     *) (s_exp + (size_t) r * s_nb1);
        const uint16_t * i_row = (const uint16_t *) (i_exp + (size_t) r * is_nb1);
        half           * d_row = d_exp + r * d_in;

        for (int64_t w_idx = (int64_t) tid; w_idx < words_per_row; w_idx += BLOCK_THREADS) {
            const int64_t  g      = w_idx / words_per_group;
            const int32_t  w_in_g = (int32_t) (w_idx - g * words_per_group);
            const float    sc     = __half2float(s_row[g]);
            uint32_t       st     = (w_in_g == 0)
                ? (((uint32_t) i_row[g]) & state_mask)
                : nqf_qtip_r4_state_from_prev_word(p_u32[w_idx - 1], state_mask);
            uint32_t word = p_u32[w_idx];
            half2    h2[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t st0 = ((st  << 4) | (word & 0xFu)) & state_mask; word >>= 4;
                const uint32_t st1 = ((st0 << 4) | (word & 0xFu)) & state_mask; word >>= 4;
                st = st1;
                h2[p] = __floats2half2_rn(sc * s_cb[st0], sc * s_cb[st1]);
            }
            uint4 v0;
            memcpy(&v0, &h2[0], sizeof(v0));
            *((uint4 *) (d_row + w_idx * 8)) = v0;
        }
    }
}

// Fast coalesced R == 6 and R == 8 QTIP dequantizer -> FP16 [d_in, d_out] (or chunk of active experts).
template <int R_VAL>
static __global__ void nqf_qtip_dequant_r68_f16_kernel(
        const char    * __restrict__ packed_bits,
        const char    * __restrict__ scales,
        const char    * __restrict__ init_states,
        const float   * __restrict__ codebook,
        half          * __restrict__ dst_f16,
        int64_t                      d_in,
        int64_t                      d_out,
        int32_t                      L,
        int32_t                      group_size,
        size_t                       p_nb1,
        size_t                       p_nb2,
        size_t                       s_nb1,
        size_t                       s_nb2,
        size_t                       is_nb1,
        size_t                       is_nb2,
        const int32_t * __restrict__ active_experts) {
    constexpr int BLOCK_THREADS  = 128;
    constexpr int ROWS_PER_BLOCK = 4;

    extern __shared__ float s_cb[];
    const int cb_size = 1 << L;
    const int tid     = (int) threadIdx.x;
    if ((((uintptr_t) codebook) & 15) == 0 && (cb_size & 3) == 0) {
        const float4 * cb4 = (const float4 *) codebook;
        float4 *       sc4 = (float4 *) s_cb;
        for (int i = tid; i < (cb_size >> 2); i += BLOCK_THREADS) {
            sc4[i] = cb4[i];
        }
    } else {
        for (int i = tid; i < cb_size; i += BLOCK_THREADS) {
            s_cb[i] = codebook[i];
        }
    }
    __syncthreads();

    constexpr int  CHUNK_SHIFT      = (R_VAL == 6) ? 4 : 2;
    const int32_t  ci               = (int32_t) blockIdx.y;
    const int32_t  e                = (active_experts != nullptr) ? active_experts[ci] : 0;
    const uint32_t state_mask       = (uint32_t) (cb_size - 1);
    const int32_t  chunks_per_group = group_size >> CHUNK_SHIFT;
    const int64_t  chunks_per_row   = d_in >> CHUNK_SHIFT;

    const char * p_exp = packed_bits + (size_t) e * p_nb2;
    const char * s_exp = scales      + (size_t) e * s_nb2;
    const char * i_exp = init_states + (size_t) e * is_nb2;
    half       * d_exp = dst_f16     + (int64_t) ci * d_out * d_in;

    const int64_t r_base = (int64_t) blockIdx.x * ROWS_PER_BLOCK;
    #pragma unroll
    for (int ri = 0; ri < ROWS_PER_BLOCK; ++ri) {
        const int64_t r = r_base + ri;
        if (r >= d_out) {
            break;
        }
        const uint32_t * p_u32 = (const uint32_t *) (p_exp + (size_t) r * p_nb1);
        const half     * s_row = (const half     *) (s_exp + (size_t) r * s_nb1);
        const uint16_t * i_row = (const uint16_t *) (i_exp + (size_t) r * is_nb1);
        half           * d_row = d_exp + r * d_in;

        for (int64_t c_idx = (int64_t) tid; c_idx < chunks_per_row; c_idx += BLOCK_THREADS) {
            const int64_t  g      = c_idx / chunks_per_group;
            const int32_t  c_in_g = (int32_t) (c_idx - g * chunks_per_group);
            const float    sc     = __half2float(s_row[g]);
            if constexpr (R_VAL == 6) {
                uint32_t st = (c_in_g == 0)
                    ? (((uint32_t) i_row[g]) & state_mask)
                    : nqf_qtip_r6_state_from_prev_w2(p_u32[(c_idx - 1) * 3 + 2], state_mask);
                const uint32_t w0 = p_u32[c_idx * 3 + 0];
                const uint32_t w1 = p_u32[c_idx * 3 + 1];
                const uint32_t w2 = p_u32[c_idx * 3 + 2];
                auto step2 = [&](uint32_t sym0, uint32_t sym1) -> half2 {
                    const uint32_t st0 = ((st  << 6) | sym0) & state_mask;
                    const uint32_t st1 = ((st0 << 6) | sym1) & state_mask;
                    st = st1;
                    return __floats2half2_rn(sc * s_cb[st0], sc * s_cb[st1]);
                };
                half2 h2[8];
                h2[0] = step2( w0        & 63u, (w0 >>  6) & 63u);
                h2[1] = step2((w0 >> 12) & 63u, (w0 >> 18) & 63u);
                h2[2] = step2((w0 >> 24) & 63u, ((w0 >> 30) | (w1 << 2)) & 63u);
                h2[3] = step2((w1 >>  4) & 63u, (w1 >> 10) & 63u);
                h2[4] = step2((w1 >> 16) & 63u, (w1 >> 22) & 63u);
                h2[5] = step2(((w1 >> 28) | (w2 << 4)) & 63u, (w2 >> 2) & 63u);
                h2[6] = step2((w2 >>  8) & 63u, (w2 >> 14) & 63u);
                h2[7] = step2((w2 >> 20) & 63u, (w2 >> 26) & 63u);
                uint4 v0, v1;
                memcpy(&v0, &h2[0], sizeof(v0));
                memcpy(&v1, &h2[4], sizeof(v1));
                uint4 * dst4 = (uint4 *) (d_row + c_idx * 16);
                dst4[0] = v0;
                dst4[1] = v1;
            } else {
                uint32_t st = (c_in_g == 0)
                    ? (((uint32_t) i_row[g]) & state_mask)
                    : nqf_qtip_r8_state_from_prev_word(p_u32[c_idx - 1], state_mask);
                const uint32_t word = p_u32[c_idx];
                const uint32_t st0  = ((st  << 8) | ( word        & 0xFFu)) & state_mask;
                const uint32_t st1  = ((st0 << 8) | ((word >>  8) & 0xFFu)) & state_mask;
                const uint32_t st2  = ((st1 << 8) | ((word >> 16) & 0xFFu)) & state_mask;
                const uint32_t st3  = ((st2 << 8) | ((word >> 24) & 0xFFu)) & state_mask;
                half2 h2[2];
                h2[0] = __floats2half2_rn(sc * s_cb[st0], sc * s_cb[st1]);
                h2[1] = __floats2half2_rn(sc * s_cb[st2], sc * s_cb[st3]);
                uint2 v0;
                memcpy(&v0, &h2[0], sizeof(v0));
                *((uint2 *) (d_row + c_idx * 4)) = v0;
            }
        }
    }
}

// Fast coalesced FLUTE dequantizer -> FP16 [d_in, d_out, n_active] using shared vec_lut.
// Loads coalesced 32-bit words (2b: 1w=16, 4b: 1w=8, 6b: 3w=16, 8b: 1w=4 weights) and writes vectorized FP16 stores.
template <int BITS>
static __global__ void nqf_flute_dequant_f16_kernel(
        const char    * __restrict__ packed,
        const char    * __restrict__ scales,
        const float   * __restrict__ vec_lut,
        half          * __restrict__ dst_f16,
        int64_t                      d_in,
        int64_t                      d_out,
        int32_t                      group_size,
        size_t                       p_nb1,
        size_t                       p_nb2,
        size_t                       s_nb1,
        size_t                       s_nb2,
        const int32_t * __restrict__ active_experts) {
    constexpr int BLOCK_THREADS  = 128;
    constexpr int ROWS_PER_BLOCK = 4;
    constexpr int LUT_FLOATS     = nqf_flute_lut_floats(BITS);
    constexpr int CHUNK_VALS     = nqf_flute_chunk_vals(BITS);

    __shared__ float4 s_lut_vec[LUT_FLOATS / 4];
    float * s_lut_raw = (float *) s_lut_vec;
    const int tid = (int) threadIdx.x;
    if ((((uintptr_t) vec_lut) & 15) == 0) {
        const float4 * lut4 = (const float4 *) vec_lut;
        for (int i = tid; i < (LUT_FLOATS >> 2); i += BLOCK_THREADS) {
            s_lut_vec[i] = lut4[i];
        }
    } else {
        for (int i = tid; i < LUT_FLOATS; i += BLOCK_THREADS) {
            s_lut_raw[i] = vec_lut[i];
        }
    }
    __syncthreads();

    const int32_t ci = (int32_t) blockIdx.y;
    const int32_t e  = (active_experts != nullptr) ? active_experts[ci] : 0;

    const int32_t chunks_per_group = group_size / CHUNK_VALS;
    const int64_t chunks_per_row   = d_in / CHUNK_VALS;

    const char * p_exp = packed  + (size_t) e * p_nb2;
    const char * s_exp = scales  + (size_t) e * s_nb2;
    half       * d_exp = dst_f16 + (int64_t) ci * d_out * d_in;

    const int64_t r_base = (int64_t) blockIdx.x * ROWS_PER_BLOCK;
    #pragma unroll
    for (int ri = 0; ri < ROWS_PER_BLOCK; ++ri) {
        const int64_t r = r_base + ri;
        if (r >= d_out) {
            break;
        }
        const uint32_t * p_u32 = (const uint32_t *) (p_exp + (size_t) r * p_nb1);
        const half     * s_row = (const half     *) (s_exp + (size_t) r * s_nb1);
        half           * d_row = d_exp + r * d_in;

        for (int64_t c_idx = (int64_t) tid; c_idx < chunks_per_row; c_idx += BLOCK_THREADS) {
            const int64_t g  = c_idx / chunks_per_group;
            const float   sc = __half2float(s_row[g]);
            if constexpr (BITS == 4) {
                const uint32_t word = p_u32[c_idx];
                const float2 * s_lut2 = (const float2 *) s_lut_raw;
                const float2   f0 = s_lut2[ word        & 0xFFu];
                const float2   f1 = s_lut2[(word >>  8) & 0xFFu];
                const float2   f2 = s_lut2[(word >> 16) & 0xFFu];
                const float2   f3 = s_lut2[(word >> 24) & 0xFFu];
                half2 h2[4];
                h2[0] = __floats2half2_rn(sc * f0.x, sc * f0.y);
                h2[1] = __floats2half2_rn(sc * f1.x, sc * f1.y);
                h2[2] = __floats2half2_rn(sc * f2.x, sc * f2.y);
                h2[3] = __floats2half2_rn(sc * f3.x, sc * f3.y);
                uint4 v0;
                memcpy(&v0, &h2[0], sizeof(v0));
                *((uint4 *) (d_row + c_idx * 8)) = v0;
            } else if constexpr (BITS == 2) {
                const uint32_t word = p_u32[c_idx];
                const float4 * s_lut4 = (const float4 *) s_lut_raw;
                const float4   f0 = s_lut4[ word        & 0xFFu];
                const float4   f1 = s_lut4[(word >>  8) & 0xFFu];
                const float4   f2 = s_lut4[(word >> 16) & 0xFFu];
                const float4   f3 = s_lut4[(word >> 24) & 0xFFu];
                half2 h2[8];
                h2[0] = __floats2half2_rn(sc * f0.x, sc * f0.y);
                h2[1] = __floats2half2_rn(sc * f0.z, sc * f0.w);
                h2[2] = __floats2half2_rn(sc * f1.x, sc * f1.y);
                h2[3] = __floats2half2_rn(sc * f1.z, sc * f1.w);
                h2[4] = __floats2half2_rn(sc * f2.x, sc * f2.y);
                h2[5] = __floats2half2_rn(sc * f2.z, sc * f2.w);
                h2[6] = __floats2half2_rn(sc * f3.x, sc * f3.y);
                h2[7] = __floats2half2_rn(sc * f3.z, sc * f3.w);
                uint4 v0, v1;
                memcpy(&v0, &h2[0], sizeof(v0));
                memcpy(&v1, &h2[4], sizeof(v1));
                uint4 * dst4 = (uint4 *) (d_row + c_idx * 16);
                dst4[0] = v0;
                dst4[1] = v1;
            } else if constexpr (BITS == 6) {
                const int64_t  wb = c_idx * 3;
                const uint32_t w0 = p_u32[wb + 0];
                const uint32_t w1 = p_u32[wb + 1];
                const uint32_t w2 = p_u32[wb + 2];
                half2 h2[8];
                h2[0] = __floats2half2_rn(sc * s_lut_raw[ w0        & 63u], sc * s_lut_raw[(w0 >>  6) & 63u]);
                h2[1] = __floats2half2_rn(sc * s_lut_raw[(w0 >> 12) & 63u], sc * s_lut_raw[(w0 >> 18) & 63u]);
                h2[2] = __floats2half2_rn(sc * s_lut_raw[(w0 >> 24) & 63u], sc * s_lut_raw[((w0 >> 30) | (w1 << 2)) & 63u]);
                h2[3] = __floats2half2_rn(sc * s_lut_raw[(w1 >>  4) & 63u], sc * s_lut_raw[(w1 >> 10) & 63u]);
                h2[4] = __floats2half2_rn(sc * s_lut_raw[(w1 >> 16) & 63u], sc * s_lut_raw[(w1 >> 22) & 63u]);
                h2[5] = __floats2half2_rn(sc * s_lut_raw[((w1 >> 28) | (w2 << 4)) & 63u], sc * s_lut_raw[(w2 >> 2) & 63u]);
                h2[6] = __floats2half2_rn(sc * s_lut_raw[(w2 >>  8) & 63u], sc * s_lut_raw[(w2 >> 14) & 63u]);
                h2[7] = __floats2half2_rn(sc * s_lut_raw[(w2 >> 20) & 63u], sc * s_lut_raw[(w2 >> 26) & 63u]);
                uint4 v0, v1;
                memcpy(&v0, &h2[0], sizeof(v0));
                memcpy(&v1, &h2[4], sizeof(v1));
                uint4 * dst4 = (uint4 *) (d_row + c_idx * 16);
                dst4[0] = v0;
                dst4[1] = v1;
            } else {
                const uint32_t word = p_u32[c_idx];
                half2 h2[2];
                h2[0] = __floats2half2_rn(sc * s_lut_raw[ word        & 0xFFu], sc * s_lut_raw[(word >>  8) & 0xFFu]);
                h2[1] = __floats2half2_rn(sc * s_lut_raw[(word >> 16) & 0xFFu], sc * s_lut_raw[(word >> 24) & 0xFFu]);
                uint2 v0;
                memcpy(&v0, &h2[0], sizeof(v0));
                *((uint2 *) (d_row + c_idx * 4)) = v0;
            }
        }
    }
}

// Scatter grouped F32 Y_sorted [d_out, n_pairs] -> dst [d_out, n_used, n_tok] with optional
// fused SVDQuant L1 @ Z, fused CSR sparse outliers, fused bias, and invalid-expert zeroing.
static __global__ void nqf_flute_scatter_y_f32_kernel(
        const float   * __restrict__ y_sorted,
        const char    * __restrict__ x,
        const char    * __restrict__ ids,
        const float   * __restrict__ Z,
        const char    * __restrict__ l1,
        char          * __restrict__ dst,
        int64_t                      d_out,
        int64_t                      n_used,
        int64_t                      n_x,
        int64_t                      n_valid_pairs,
        int32_t                      rank,
        size_t                       x_nb1,
        size_t                       x_nb2,
        size_t                       ids_nb0,
        size_t                       ids_nb1,
        size_t                       l1_nb1,
        size_t                       l1_nb2,
        size_t                       dst_nb1,
        size_t                       dst_nb2,
        const int32_t * __restrict__ sorted_s,
        const int32_t * __restrict__ sorted_t,
        const int32_t * __restrict__ invalid_count,
        const int32_t * __restrict__ invalid_s,
        const int32_t * __restrict__ invalid_t,
        const int32_t * __restrict__ csr_row_ptr,
        const int32_t * __restrict__ csr_col_idx,
        const char    * __restrict__ csr_val,
        bool                         csr_val_f16,
        const char    * __restrict__ bias,
        size_t                       bias_nb1,
        const char    * __restrict__ add_ext,
        size_t                       add_ext_nb1,
        size_t                       add_ext_nb2) {
    const int64_t p = (int64_t) blockIdx.y;
    const int64_t r = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (p == 0 && r < d_out) {
        const int32_t n_inv = *invalid_count;
        for (int32_t i = 0; i < n_inv; ++i) {
            const int32_t is_i = invalid_s[i];
            const int32_t it_i = invalid_t[i];
            float * dst_inv = (float *) (dst + (size_t) is_i * dst_nb1 + (size_t) it_i * dst_nb2);
            const float ae  = add_ext ? ((const float *) (add_ext + (size_t) is_i * add_ext_nb1 + (size_t) it_i * add_ext_nb2))[r] : 0.0f;
            dst_inv[r] = ae;
        }
    }
    if (p >= n_valid_pairs || r >= d_out) {
        return;
    }
    const int32_t s = sorted_s[p];
    const int32_t t = sorted_t[p];
    float v = y_sorted[p * d_out + r];
    const bool has_svdq = (Z != nullptr && l1 != nullptr && rank > 0);
    if (has_svdq || bias != nullptr || csr_row_ptr != nullptr) {
        const int32_t e = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
        if (has_svdq) {
            const int64_t orig_pair = (int64_t) t * n_used + (int64_t) s;
            const float * z_row     = Z + orig_pair * (int64_t) rank;
            const half  * l1_row    = (const half *) (l1 + (size_t) r * l1_nb1 + (size_t) e * l1_nb2);
            for (int32_t j = 0; j < rank; ++j) {
                v = fmaf(z_row[j], __half2float(l1_row[j]), v);
            }
        }
        if (csr_row_ptr != nullptr) {
            const int64_t ix1   = (n_x == 1) ? 0 : ((int64_t) s % n_x);
            const float * x_col = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t * x_nb2);
            const int64_t gr    = (int64_t) e * d_out + r;
            const int32_t p0    = csr_row_ptr[gr];
            const int32_t p1    = csr_row_ptr[gr + 1];
            for (int32_t q = p0; q < p1; ++q) {
                const int32_t c  = csr_col_idx[q];
                const float   cv = csr_val_f16
                    ? __half2float(((const half *) csr_val)[q])
                    : ((const float *) csr_val)[q];
                v = fmaf(cv, x_col[c], v);
            }
        }
        if (bias != nullptr) {
            const float * bias_e = (const float *) (bias + (size_t) e * bias_nb1);
            v += bias_e[r];
        }
    }
    if (add_ext != nullptr) {
        v += ((const float *) (add_ext + (size_t) s * add_ext_nb1 + (size_t) t * add_ext_nb2))[r];
    }
    float * dst_p = (float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2);
    dst_p[r] = v;
}

// General R in 1..4, L <= 12 QTIP 2D dequantizer -> FP16 [d_in, d_out] (1 thread per (row, group)).
static __global__ void nqf_qtip_dequant_general_f16_kernel(
        const char  * __restrict__ packed_bits,
        const char  * __restrict__ scales,
        const char  * __restrict__ init_states,
        const float * __restrict__ codebook,
        half        * __restrict__ dst_f16,
        int64_t                    d_in,
        int64_t                    d_out,
        int32_t                    L,
        int32_t                    R,
        int32_t                    group_size,
        size_t                     p_nb1,
        size_t                     s_nb1,
        size_t                     is_nb1) {
    extern __shared__ float s_cb[];
    const int cb_size = 1 << L;
    for (int i = (int) threadIdx.x; i < cb_size; i += (int) blockDim.x) {
        s_cb[i] = codebook[i];
    }
    __syncthreads();

    const int64_t n_groups = d_in / group_size;
    const int64_t idx      = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= d_out * n_groups) {
        return;
    }
    const int64_t  r          = idx / n_groups;
    const int64_t  g          = idx - r * n_groups;
    const uint32_t state_mask = (uint32_t) (cb_size - 1);
    const uint32_t sym_mask   = (1u << R) - 1u;

    const uint8_t  * p_row = (const uint8_t  *) (packed_bits + (size_t) r * p_nb1);
    const half     * s_row = (const half     *) (scales      + (size_t) r * s_nb1);
    const uint16_t * i_row = (const uint16_t *) (init_states + (size_t) r * is_nb1);
    half           * d_grp = dst_f16 + r * d_in + g * (int64_t) group_size;

    const float sc = __half2float(s_row[g]);
    uint32_t    st = ((uint32_t) i_row[g]) & state_mask;
    const int64_t base_k = g * (int64_t) group_size;
    for (int32_t j = 0; j < group_size; ++j) {
        const int64_t  bit_pos = (base_k + j) * (int64_t) R;
        const int64_t  byte_i  = bit_pos >> 3;
        const int32_t  bit_off = (int32_t) (bit_pos & 7);
        uint32_t raw = (uint32_t) p_row[byte_i];
        if (bit_off + R > 8) {
            raw |= ((uint32_t) p_row[byte_i + 1]) << 8;
        }
        const uint32_t sym = (raw >> bit_off) & sym_mask;
        st = ((st << R) | sym) & state_mask;
        d_grp[j] = __float2half(sc * s_cb[st]);
    }
}

static void nqf_gemm_f16_f32(
        ggml_backend_cuda_context & ctx,
        cudaStream_t                stream,
        const half *                w_f16,
        const half *                x_f16,
        float *                     y_f32,
        int64_t                     m,
        int64_t                     n,
        int64_t                     k,
        int64_t                     ldc) {
    bool blaslt_ok = false;
    if (ggml_cuda_blaslt_is_enabled()) {
        ggml_blaslt_gemm_params lp{};
        lp.trans_a = true;
        lp.trans_b = false;
        lp.m       = m;
        lp.n       = n;
        lp.k       = k;
        lp.lda     = k;
        lp.ldb     = k;
        lp.ldc     = ldc;
        lp.ldd     = ldc;
        lp.dtype_a = GGML_BLASLT_DTYPE_F16;
        lp.dtype_b = GGML_BLASLT_DTYPE_F16;
        lp.dtype_c = GGML_BLASLT_DTYPE_F32;
        lp.dtype_d = GGML_BLASLT_DTYPE_F32;
        lp.compute = GGML_BLASLT_COMPUTE_32F;
        lp.alpha   = 1.0f;
        lp.beta    = 0.0f;
        lp.A       = w_f16;
        lp.B       = x_f16;
        lp.C       = y_f32;
        lp.D       = y_f32;
        blaslt_ok = ggml_cuda_blaslt_gemm_ctx(ctx, ctx.device, lp, stream);
    }
    if (!blaslt_ok) {
        const float alpha = 1.0f;
        const float beta  = 0.0f;
        CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), stream));
        CUBLAS_CHECK(cublasGemmEx(
            ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
            (int) m, (int) n, (int) k,
            &alpha, w_f16, CUDA_R_16F, (int) k,
                    x_f16, CUDA_R_16F, (int) k,
            &beta,  y_f32, CUDA_R_32F, (int) ldc,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
}

static __global__ void nqf_qtip_group_pairs_kernel(
        const char * __restrict__ ids,
        int64_t                   n_used,
        int64_t                   n_tok,
        int64_t                   n_expert,
        size_t                    ids_nb0,
        size_t                    ids_nb1,
        int32_t    * __restrict__ offsets,
        int32_t    * __restrict__ cursor,
        int32_t    * __restrict__ invalid_count,
        int32_t    * __restrict__ sorted_s,
        int32_t    * __restrict__ sorted_t,
        int32_t    * __restrict__ invalid_s,
        int32_t    * __restrict__ invalid_t,
        int32_t    * __restrict__ tile_e     = nullptr,
        int32_t    * __restrict__ tile_base  = nullptr,
        int32_t    * __restrict__ tile_mt    = nullptr,
        int32_t    * __restrict__ tile_count = nullptr) {
    const int64_t n_pairs = n_used * n_tok;
    for (int64_t e = (int64_t) threadIdx.x; e <= n_expert; e += blockDim.x) {
        offsets[e] = 0;
    }
    if (threadIdx.x == 0) {
        *invalid_count = 0;
    }
    __syncthreads();

    for (int64_t p = (int64_t) threadIdx.x; p < n_pairs; p += blockDim.x) {
        const int32_t t   = (int32_t) (p / n_used);
        const int32_t s   = (int32_t) (p - (int64_t) t * n_used);
        const int32_t eid = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
        if (eid >= 0 && eid < (int32_t) n_expert) {
            atomicAdd(&offsets[eid + 1], 1);
        } else {
            const int32_t idx = atomicAdd(invalid_count, 1);
            invalid_s[idx] = s;
            invalid_t[idx] = t;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int32_t acc     = 0;
        int32_t n_tiles = 0;
        offsets[0] = 0;
        for (int64_t e = 0; e < n_expert; ++e) {
            const int32_t cnt   = offsets[e + 1];
            const int32_t start = acc;
            acc += cnt;
            offsets[e + 1] = acc;
            if (tile_e != nullptr && cnt > 0) {
                for (int32_t b = 0; b < cnt; b += 64) {
                    tile_e[n_tiles]    = (int32_t) e;
                    tile_base[n_tiles] = start + b;
                    tile_mt[n_tiles]   = (cnt - b < 64) ? (cnt - b) : 64;
                    ++n_tiles;
                }
            }
        }
        if (tile_count != nullptr) {
            *tile_count = n_tiles;
        }
    }
    __syncthreads();

    for (int64_t e = (int64_t) threadIdx.x; e < n_expert; e += blockDim.x) {
        cursor[e] = offsets[e];
    }
    __syncthreads();

    for (int64_t p = (int64_t) threadIdx.x; p < n_pairs; p += blockDim.x) {
        const int32_t t   = (int32_t) (p / n_used);
        const int32_t s   = (int32_t) (p - (int64_t) t * n_used);
        const int32_t eid = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
        if (eid >= 0 && eid < (int32_t) n_expert) {
            const int32_t pos = atomicAdd(&cursor[eid], 1);
            sorted_s[pos] = s;
            sorted_t[pos] = t;
        }
    }
}

// ============================================================================
// Zero-sync GPU-grouped FLUTE-4b Tensor-Core MMA MoE prefill path (NVIDIA sm_75+):
//   Eliminates per-MoE cudaStreamSynchronize, host active_e H2D copies, 32 MB VRAM
//   dequant roundtrips, and up to 16 sequential cuBLASLt launches per MoE op.
// ============================================================================
struct nqf_flute_mma_tile_desc {
    int32_t expert_id;
    int32_t row_offset;
    int32_t tok_offset;
    int32_t tok_count;
};

static __global__ void nqf_flute_group_pairs_and_tiles_kernel(
        const char * __restrict__ ids,
        int64_t                   n_used,
        int64_t                   n_tok,
        int64_t                   n_expert,
        size_t                    ids_nb0,
        size_t                    ids_nb1,
        int32_t                   d_out,
        int32_t                   tile_m,
        int32_t                   tile_n,
        int32_t    * __restrict__ offsets,
        int32_t    * __restrict__ cursor,
        int32_t    * __restrict__ tile_offsets,
        int32_t    * __restrict__ d_n_tiles,
        int32_t    * __restrict__ invalid_count,
        int32_t    * __restrict__ sorted_s,
        int32_t    * __restrict__ sorted_t,
        int32_t    * __restrict__ invalid_s,
        int32_t    * __restrict__ invalid_t,
        nqf_flute_mma_tile_desc * __restrict__ tiles) {
    const int64_t n_pairs = n_used * n_tok;
    for (int64_t e = (int64_t) threadIdx.x; e <= n_expert; e += blockDim.x) {
        offsets[e] = 0;
    }
    if (threadIdx.x == 0) {
        *invalid_count = 0;
    }
    __syncthreads();

    for (int64_t p = (int64_t) threadIdx.x; p < n_pairs; p += blockDim.x) {
        const int32_t t   = (int32_t) (p / n_used);
        const int32_t s   = (int32_t) (p - (int64_t) t * n_used);
        const int32_t eid = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
        if (eid >= 0 && eid < (int32_t) n_expert) {
            atomicAdd(&offsets[eid + 1], 1);
        } else {
            const int32_t idx = atomicAdd(invalid_count, 1);
            invalid_s[idx] = s;
            invalid_t[idx] = t;
        }
    }
    __syncthreads();

    const int32_t n_m = (d_out + tile_m - 1) / tile_m;
    if (threadIdx.x == 0) {
        int32_t tok_acc  = 0;
        int32_t tile_acc = 0;
        offsets[0]      = 0;
        tile_offsets[0] = 0;
        for (int64_t e = 0; e < n_expert; ++e) {
            const int32_t cnt = offsets[e + 1];
            tok_acc += cnt;
            offsets[e + 1] = tok_acc;
            if (cnt > 0) {
                tile_acc += ((cnt + tile_n - 1) / tile_n) * n_m;
            }
            tile_offsets[e + 1] = tile_acc;
        }
        *d_n_tiles = tile_acc;
    }
    __syncthreads();

    for (int64_t e = (int64_t) threadIdx.x; e < n_expert; e += blockDim.x) {
        const int32_t p0  = offsets[e];
        const int32_t p1  = offsets[e + 1];
        const int32_t cnt = p1 - p0;
        cursor[e] = p0;
        if (cnt > 0) {
            int32_t t_idx = tile_offsets[e];
            for (int32_t tn = 0; tn < cnt; tn += tile_n) {
                const int32_t tc = (cnt - tn < tile_n) ? (cnt - tn) : tile_n;
                for (int32_t tm = 0; tm < d_out; tm += tile_m) {
                    tiles[t_idx++] = { (int32_t) e, tm, p0 + tn, tc };
                }
            }
        }
    }
    __syncthreads();

    for (int64_t p = (int64_t) threadIdx.x; p < n_pairs; p += blockDim.x) {
        const int32_t t   = (int32_t) (p / n_used);
        const int32_t s   = (int32_t) (p - (int64_t) t * n_used);
        const int32_t eid = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
        if (eid >= 0 && eid < (int32_t) n_expert) {
            const int32_t pos = atomicAdd(&cursor[eid], 1);
            sorted_s[pos] = s;
            sorted_t[pos] = t;
        }
    }
}

static __global__ void nqf_flute_gather_x_f16_gpu_kernel(
        const char    * __restrict__ x,
        half          * __restrict__ x_sorted_f16,
        int64_t                      d_in,
        int64_t                      n_x,
        int64_t                      n_expert,
        size_t                       x_nb1,
        size_t                       x_nb2,
        const int32_t * __restrict__ offsets,
        const int32_t * __restrict__ sorted_s,
        const int32_t * __restrict__ sorted_t) {
    const int64_t p = (int64_t) blockIdx.y;
    if (p >= (int64_t) offsets[n_expert]) {
        return;
    }
    const int32_t s   = sorted_s[p];
    const int32_t t   = sorted_t[p];
    const int64_t ix1 = (n_x == 1) ? 0 : ((int64_t) s % n_x);
    const float * src = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t * x_nb2);
    half        * dst = x_sorted_f16 + p * d_in;
    if ((d_in & 3) == 0 && ((((uintptr_t) src) & 15) == 0) && ((((uintptr_t) dst) & 7) == 0)) {
        const float4 * s4 = (const float4 *) src;
        uint2        * d4 = (uint2 *) dst;
        const int64_t  n4 = d_in >> 2;
        for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x) {
            const float4 v  = s4[i];
            const half2  h0 = __floats2half2_rn(v.x, v.y);
            const half2  h1 = __floats2half2_rn(v.z, v.w);
            uint2 bits;
            memcpy(&bits.x, &h0, sizeof(uint32_t));
            memcpy(&bits.y, &h1, sizeof(uint32_t));
            d4[i] = bits;
        }
    } else {
        for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < d_in; i += (int64_t) gridDim.x * blockDim.x) {
            dst[i] = __float2half(src[i]);
        }
    }
}

static __global__ void nqf_flute_scatter_y_f32_gpu_kernel(
        const float   * __restrict__ y_sorted,
        const char    * __restrict__ x,
        const char    * __restrict__ ids,
        const float   * __restrict__ Z,
        const char    * __restrict__ l1,
        char          * __restrict__ dst,
        int64_t                      d_out,
        int64_t                      n_used,
        int64_t                      n_x,
        int64_t                      n_expert,
        int32_t                      rank,
        size_t                       x_nb1,
        size_t                       x_nb2,
        size_t                       ids_nb0,
        size_t                       ids_nb1,
        size_t                       l1_nb1,
        size_t                       l1_nb2,
        size_t                       dst_nb1,
        size_t                       dst_nb2,
        const int32_t * __restrict__ offsets,
        const int32_t * __restrict__ sorted_s,
        const int32_t * __restrict__ sorted_t,
        const int32_t * __restrict__ invalid_count,
        const int32_t * __restrict__ invalid_s,
        const int32_t * __restrict__ invalid_t,
        const int32_t * __restrict__ csr_row_ptr,
        const int32_t * __restrict__ csr_col_idx,
        const char    * __restrict__ csr_val,
        bool                         csr_val_f16,
        const char    * __restrict__ bias,
        size_t                       bias_nb1,
        const char    * __restrict__ add_ext,
        size_t                       add_ext_nb1,
        size_t                       add_ext_nb2) {
    const int64_t p = (int64_t) blockIdx.y;
    const int64_t r = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (p == 0 && r < d_out) {
        const int32_t n_inv = *invalid_count;
        for (int32_t i = 0; i < n_inv; ++i) {
            const int32_t is_i = invalid_s[i];
            const int32_t it_i = invalid_t[i];
            float * dst_inv = (float *) (dst + (size_t) is_i * dst_nb1 + (size_t) it_i * dst_nb2);
            const float ae  = add_ext ? ((const float *) (add_ext + (size_t) is_i * add_ext_nb1 + (size_t) it_i * add_ext_nb2))[r] : 0.0f;
            dst_inv[r] = ae;
        }
    }
    const int64_t n_valid_pairs = (int64_t) offsets[n_expert];
    if (p >= n_valid_pairs || r >= d_out) {
        return;
    }
    const int32_t s = sorted_s[p];
    const int32_t t = sorted_t[p];
    float v = y_sorted[p * d_out + r];
    const bool has_svdq = (Z != nullptr && l1 != nullptr && rank > 0);
    if (has_svdq || bias != nullptr || csr_row_ptr != nullptr) {
        const int32_t e = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
        if (has_svdq) {
            const int64_t orig_pair = (int64_t) t * n_used + (int64_t) s;
            const float * z_row     = Z + orig_pair * (int64_t) rank;
            const half  * l1_row    = (const half *) (l1 + (size_t) r * l1_nb1 + (size_t) e * l1_nb2);
            for (int32_t j = 0; j < rank; ++j) {
                v = fmaf(z_row[j], __half2float(l1_row[j]), v);
            }
        }
        if (csr_row_ptr != nullptr) {
            const int64_t ix1   = (n_x == 1) ? 0 : ((int64_t) s % n_x);
            const float * x_col = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t * x_nb2);
            const int64_t gr    = (int64_t) e * d_out + r;
            const int32_t p0    = csr_row_ptr[gr];
            const int32_t p1    = csr_row_ptr[gr + 1];
            for (int32_t q = p0; q < p1; ++q) {
                const int32_t c  = csr_col_idx[q];
                const float   cv = csr_val_f16
                    ? __half2float(((const half *) csr_val)[q])
                    : ((const float *) csr_val)[q];
                v = fmaf(cv, x_col[c], v);
            }
        }
        if (bias != nullptr) {
            const float * bias_e = (const float *) (bias + (size_t) e * bias_nb1);
            v += bias_e[r];
        }
    }
    if (add_ext != nullptr) {
        v += ((const float *) (add_ext + (size_t) s * add_ext_nb1 + (size_t) t * add_ext_nb2))[r];
    }
    float * dst_p = (float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2);
    dst_p[r] = v;
}

// Grouped FLUTE-4b Tensor-Core MMA kernel (TILE_M=128, TILE_N=32, TILE_K=128, 16 warps).
// Dequantizes 4-bit FLUTE weights on the fly through 2 KB SMEM float2 LUT directly into
// 34 KB w_smem (zero VRAM roundtrip, exact bit parity with nqf_flute_dequant_f16_kernel<4>).
// Total SMEM = 45,568 B (< 48 KB default -> 2 CTAs/SM on Blackwell).
static __global__ __launch_bounds__(512, 1) void nqf_flute4b_mma_grouped_kernel(
        const char    * __restrict__ packed,
        const char    * __restrict__ scales,
        const float   * __restrict__ vec_lut,
        const half    * __restrict__ x_sorted_f16,
        float         * __restrict__ y_sorted_f32,
        const nqf_flute_mma_tile_desc * __restrict__ tiles,
        const int32_t * __restrict__ d_n_tiles,
        int64_t                      d_in,
        int64_t                      d_out,
        int32_t                      gs_shift,
        size_t                       p_nb1,
        size_t                       p_nb2,
        size_t                       s_nb1,
        size_t                       s_nb2) {
#if !defined(TURING_MMA_AVAILABLE)
    (void) packed; (void) scales; (void) vec_lut; (void) x_sorted_f16; (void) y_sorted_f32;
    (void) tiles; (void) d_n_tiles; (void) d_in; (void) d_out; (void) gs_shift;
    (void) p_nb1; (void) p_nb2; (void) s_nb1; (void) s_nb2;
#else
    if ((int) blockIdx.x >= *d_n_tiles) {
        return;
    }
    const nqf_flute_mma_tile_desc desc = tiles[blockIdx.x];

    constexpr int TILE_M   = 128;
    constexpr int TILE_N   = 32;
    constexpr int TILE_K   = 128;
    constexpr int S_STRIDE = TILE_K + 8; // 136 halfs -> conflict-free ldmatrix

    __shared__ __align__(16) float2 s_lut2[256];            //  2,048 B
    __shared__ __align__(16) half   w_smem[TILE_M * S_STRIDE]; // 34,816 B
    __shared__ __align__(16) half   a_smem[TILE_N * S_STRIDE]; //  8,704 B

    const int lane    = (int) threadIdx.x;
    const int warp_id = (int) threadIdx.y; // 0..15
    const int tid     = warp_id * 32 + lane;
    const int warp_m  = warp_id & 7;       // 8 M-warps x 16 rows = 128 rows
    const int warp_n  = warp_id >> 3;      // 2 N-warps x 16 toks = 32 toks
    const bool has_hi = desc.tok_count > 16;

    // Load 256 x float2 FLUTE-4b LUT into SMEM once.
    if ((((uintptr_t) vec_lut) & 15u) == 0u) {
        if (tid < 128) {
            ((float4 *) s_lut2)[tid] = ((const float4 *) vec_lut)[tid];
        }
    } else {
        ((float *) s_lut2)[tid] = vec_lut[tid];
    }
    __syncthreads();

    const int n_blocks_k = (int) (d_in >> 7); // d_in / 128
    const char * p_exp   = packed + (size_t) desc.expert_id * p_nb2;
    const char * s_exp   = scales + (size_t) desc.expert_id * s_nb2;

    // Weight load: 512 threads = 4 threads/row x 128 rows (4 uint32 = 32 weights/thread).
    const int  w_load_row = tid >> 2; // 0..127
    const int  w_load_j   = tid & 3;  // 0..3
    const int  w_abs_row  = desc.row_offset + w_load_row;
    const bool w_valid    = w_abs_row < (int) d_out;
    const uint32_t * p_row = w_valid ? (const uint32_t *) (p_exp + (size_t) w_abs_row * p_nb1) : nullptr;
    const half     * s_row = w_valid ? (const half     *) (s_exp + (size_t) w_abs_row * s_nb1) : nullptr;
    const bool p_u4_ok     = w_valid && ((((uintptr_t) p_row) & 15u) == 0u);

    // Activation load: 512 threads = 16 threads/tok x 32 toks (8 halfs = 16B/thread).
    const int  a_load_tok = tid >> 4;        // 0..31
    const int  a_load_k   = (tid & 15) * 8;  // 0, 8, ..., 120
    const bool a_valid    = a_load_tok < desc.tok_count;
    const half * a_base   = a_valid
        ? (x_sorted_f16 + (int64_t) (desc.tok_offset + a_load_tok) * d_in + a_load_k)
        : nullptr;

    const half2 h2_zero = __float2half2_rn(0.0f);

    using namespace ggml_cuda_mma;
    tile<16, 8, float> D[2];

    for (int kb = 0; kb < n_blocks_k; ++kb) {
        if (w_valid) {
            const int   g_idx = ((kb << 7) + (w_load_j << 5)) >> gs_shift;
            const float sc    = __half2float(s_row[g_idx]);
            const uint32_t * pw = p_row + (kb << 4) + (w_load_j << 2);
            uint32_t words[4];
            if (p_u4_ok) {
                const uint4 qv = *(const uint4 *) pw;
                words[0] = qv.x; words[1] = qv.y; words[2] = qv.z; words[3] = qv.w;
            } else {
                words[0] = pw[0]; words[1] = pw[1]; words[2] = pw[2]; words[3] = pw[3];
            }
            half2 * dst_h2 = (half2 *) &w_smem[w_load_row * S_STRIDE + (w_load_j << 5)];
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const uint32_t w  = words[wi];
                const float2   f0 = s_lut2[ w        & 0xFFu];
                const float2   f1 = s_lut2[(w >>  8) & 0xFFu];
                const float2   f2 = s_lut2[(w >> 16) & 0xFFu];
                const float2   f3 = s_lut2[(w >> 24) & 0xFFu];
                dst_h2[wi * 4 + 0] = __floats2half2_rn(sc * f0.x, sc * f0.y);
                dst_h2[wi * 4 + 1] = __floats2half2_rn(sc * f1.x, sc * f1.y);
                dst_h2[wi * 4 + 2] = __floats2half2_rn(sc * f2.x, sc * f2.y);
                dst_h2[wi * 4 + 3] = __floats2half2_rn(sc * f3.x, sc * f3.y);
            }
        } else {
            half2 * dst_h2 = (half2 *) &w_smem[w_load_row * S_STRIDE + (w_load_j << 5)];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                dst_h2[i] = h2_zero;
            }
        }

        if (a_valid) {
            *(uint4 *) &a_smem[a_load_tok * S_STRIDE + a_load_k] = *(const uint4 *) (a_base + (kb << 7));
        } else if (a_load_tok < 16 || has_hi) {
            half2 * dst_a = (half2 *) &a_smem[a_load_tok * S_STRIDE + a_load_k];
            dst_a[0] = h2_zero; dst_a[1] = h2_zero; dst_a[2] = h2_zero; dst_a[3] = h2_zero;
        }

        __syncthreads();

        if (warp_n == 0 || has_hi) {
            #pragma unroll
            for (int k_half = 0; k_half < 8; ++k_half) {
                tile<16, 8, half2> A_tile;
                load_ldmatrix(A_tile, (const half2 *) &w_smem[(warp_m * 16) * S_STRIDE + k_half * 16], S_STRIDE / 2);
                #pragma unroll
                for (int ns = 0; ns < 2; ++ns) {
                    tile<8, 8, half2> B_tile;
                    load_ldmatrix(B_tile, (const half2 *) &a_smem[(warp_n * 16 + ns * 8) * S_STRIDE + k_half * 16], S_STRIDE / 2);
                    mma(D[ns], A_tile, B_tile);
                }
            }
        }

        __syncthreads();
    }

    if (warp_n == 0 || has_hi) {
        #pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            #pragma unroll
            for (int l = 0; l < D[ns].ne; ++l) {
                const int out_row   = desc.row_offset + warp_m * 16 + D[ns].get_i(l);
                const int local_tok = warp_n * 16 + ns * 8 + D[ns].get_j(l);
                if (out_row < (int) d_out && local_tok < desc.tok_count) {
                    y_sorted_f32[(int64_t) (desc.tok_offset + local_tok) * d_out + out_row] = D[ns].x[l];
                }
            }
        }
    }
#endif
}

template <int SUB_WARP, int ROWS_PER_SUBWARP = 2>
static __global__ void nqf_qtip_mul_mat_id_r2_kernel(
        const char *  __restrict__ packed_bits,
        const char *  __restrict__ scales,
        const char *  __restrict__ init_states,
        const float * __restrict__ codebook,
        const char *  __restrict__ x,
        const char *  __restrict__ ids,
        char *        __restrict__ dst,
        int64_t                    d_in,
        int64_t                    d_out,
        int64_t                    n_used,
        int64_t                    n_x,
        int64_t                    n_expert,
        int32_t                    L,
        int32_t                    group_size,
        int32_t                    slices_shift,
        size_t                     p_nb1,
        size_t                     p_nb2,
        size_t                     s_nb1,
        size_t                     s_nb2,
        size_t                     is_nb1,
        size_t                     is_nb2,
        size_t                     x_nb1,
        size_t                     x_nb2,
        size_t                     ids_nb0,
        size_t                     ids_nb1,
        size_t                     dst_nb1,
        size_t                     dst_nb2,
        const int32_t * __restrict__ csr_row_ptr,
        const int32_t * __restrict__ csr_col_idx,
        const char    * __restrict__ csr_val,
        bool                         csr_val_f16,
        const char    * __restrict__ bias,
        size_t                       bias_nb1) {
    constexpr int BLOCK_THREADS  = 128;
    constexpr int SUBWARPS_PER_B = BLOCK_THREADS / SUB_WARP;
    constexpr int ROWS_PER_BLOCK = SUBWARPS_PER_B * ROWS_PER_SUBWARP;

    const int64_t pair     = (int64_t) blockIdx.y;
    const int64_t s        = pair % n_used;
    const int64_t t        = pair / n_used;
    const int32_t e        = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
    const int     sub_id   = (int) threadIdx.x / SUB_WARP;
    const int     sub_lane = (int) threadIdx.x & (SUB_WARP - 1);
    const int64_t r_base   = (int64_t) blockIdx.x * ROWS_PER_BLOCK + sub_id;

    if (e < 0 || e >= n_expert) {
        if (sub_lane == 0) {
            float * dst_p = (float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2);
            #pragma unroll
            for (int ri = 0; ri < ROWS_PER_SUBWARP; ++ri) {
                const int64_t r = r_base + (int64_t) ri * SUBWARPS_PER_B;
                if (r < d_out) {
                    dst_p[r] = 0.0f;
                }
            }
        }
        return;
    }

    extern __shared__ float smem[];
    const int     cb_size = 1 << L;
    float *       s_cb    = smem;
    float *       s_x     = smem + cb_size;

    const int64_t ix1     = s % n_x;
    const float * x_col   = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t * x_nb2);

    if ((((uintptr_t) codebook) & 15) == 0 && (cb_size & 3) == 0) {
        const float4 * cb4 = (const float4 *) codebook;
        float4 *       sc4 = (float4 *) s_cb;
        for (int i = (int) threadIdx.x; i < (cb_size >> 2); i += BLOCK_THREADS) {
            sc4[i] = cb4[i];
        }
    } else {
        for (int i = (int) threadIdx.x; i < cb_size; i += BLOCK_THREADS) {
            s_cb[i] = codebook[i];
        }
    }
    if ((((uintptr_t) x_col) & 15) == 0 && (d_in & 3) == 0) {
        const float4 * x4_in = (const float4 *) x_col;
        float4 *       sx4   = (float4 *) s_x;
        for (int64_t i = (int64_t) threadIdx.x; i < (d_in >> 2); i += BLOCK_THREADS) {
            sx4[i] = x4_in[i];
        }
    } else {
        for (int64_t i = (int64_t) threadIdx.x; i < d_in; i += BLOCK_THREADS) {
            s_x[i] = x_col[i];
        }
    }
    __syncthreads();

    const int64_t  n_groups        = d_in / group_size;
    const int32_t  words_per_group = group_size >> 4;
    const int32_t  slices_mask     = (1 << slices_shift) - 1;
    const int32_t  slice_words     = words_per_group >> slices_shift;
    const int64_t  n_slices        = n_groups << slices_shift;
    const uint32_t state_mask      = (uint32_t) (cb_size - 1);
    const char *   p_exp           = packed_bits + (size_t) e * p_nb2;
    const char *   s_exp           = scales      + (size_t) e * s_nb2;
    const char *   i_exp           = init_states + (size_t) e * is_nb2;
    const float *  bias_e          = (bias != nullptr) ? (const float *) (bias + (size_t) e * bias_nb1) : nullptr;
    float *        dst_p           = (float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2);

    if constexpr (ROWS_PER_SUBWARP == 2) {
        const int64_t r0 = r_base;
        const int64_t r1 = r_base + SUBWARPS_PER_B;
        if (r1 < d_out) {
            const uint32_t * p_u32_0 = (const uint32_t *) (p_exp + (size_t) r0 * p_nb1);
            const half     * s_row_0 = (const half     *) (s_exp + (size_t) r0 * s_nb1);
            const uint16_t * i_row_0 = (const uint16_t *) (i_exp + (size_t) r0 * is_nb1);

            const uint32_t * p_u32_1 = (const uint32_t *) (p_exp + (size_t) r1 * p_nb1);
            const half     * s_row_1 = (const half     *) (s_exp + (size_t) r1 * s_nb1);
            const uint16_t * i_row_1 = (const uint16_t *) (i_exp + (size_t) r1 * is_nb1);

            float acc0 = 0.0f;
            float acc1 = 0.0f;

            for (int64_t sl = sub_lane; sl < n_slices; sl += SUB_WARP) {
                const int64_t    g    = sl >> slices_shift;
                const int32_t    w0   = (int32_t) (sl & (int64_t) slices_mask) * slice_words;
                const float      sc0  = __half2float(s_row_0[g]);
                const float      sc1  = __half2float(s_row_1[g]);
                const uint32_t * pg0  = p_u32_0 + g * (int64_t) words_per_group;
                const uint32_t * pg1  = p_u32_1 + g * (int64_t) words_per_group;
                uint32_t         st_a = (w0 == 0)
                    ? (((uint32_t) i_row_0[g]) & state_mask)
                    : nqf_qtip_r2_state_from_prev_word(pg0[w0 - 1], state_mask);
                uint32_t         st_b = (w0 == 0)
                    ? (((uint32_t) i_row_1[g]) & state_mask)
                    : nqf_qtip_r2_state_from_prev_word(pg1[w0 - 1], state_mask);
                const uint32_t * ps0  = pg0 + w0;
                const uint32_t * ps1  = pg1 + w0;
                const float4 *   x4   = (const float4 *) (s_x + g * (int64_t) group_size + (int64_t) w0 * 16);
                float gsum0 = 0.0f;
                float gsum1 = 0.0f;

                if ((slice_words & 3) == 0 && ((((uintptr_t) ps0) & 15) == 0) && ((((uintptr_t) ps1) & 15) == 0)) {
                    const uint4 * pg4_0 = (const uint4 *) ps0;
                    const uint4 * pg4_1 = (const uint4 *) ps1;
                    const int32_t n4    = slice_words >> 2;
                    for (int32_t v = 0; v < n4; ++v) {
                        const uint4    wv0   = pg4_0[v];
                        const uint4    wv1   = pg4_1[v];
                        const uint32_t wa[4] = { wv0.x, wv0.y, wv0.z, wv0.w };
                        const uint32_t wb[4] = { wv1.x, wv1.y, wv1.z, wv1.w };
                        #pragma unroll
                        for (int wi = 0; wi < 4; ++wi) {
                            uint32_t word_a = wa[wi];
                            uint32_t word_b = wb[wi];
                            const int32_t xbase = (v * 4 + wi) * 4;
                            #pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const float4   xv    = x4[xbase + q];
                                const uint32_t sa0   = ((st_a << 2) | (word_a & 3u)) & state_mask; word_a >>= 2;
                                const uint32_t sb0   = ((st_b << 2) | (word_b & 3u)) & state_mask; word_b >>= 2;
                                const uint32_t sa1   = ((sa0  << 2) | (word_a & 3u)) & state_mask; word_a >>= 2;
                                const uint32_t sb1   = ((sb0  << 2) | (word_b & 3u)) & state_mask; word_b >>= 2;
                                const uint32_t sa2   = ((sa1  << 2) | (word_a & 3u)) & state_mask; word_a >>= 2;
                                const uint32_t sb2   = ((sb1  << 2) | (word_b & 3u)) & state_mask; word_b >>= 2;
                                const uint32_t sa3   = ((sa2  << 2) | (word_a & 3u)) & state_mask; word_a >>= 2;
                                const uint32_t sb3   = ((sb2  << 2) | (word_b & 3u)) & state_mask; word_b >>= 2;
                                st_a = sa3;
                                st_b = sb3;
                                const float wa0 = s_cb[sa0], wb0 = s_cb[sb0];
                                const float wa1 = s_cb[sa1], wb1 = s_cb[sb1];
                                const float wa2 = s_cb[sa2], wb2 = s_cb[sb2];
                                const float wa3 = s_cb[sa3], wb3 = s_cb[sb3];
                                gsum0 = fmaf(xv.x, wa0, gsum0); gsum1 = fmaf(xv.x, wb0, gsum1);
                                gsum0 = fmaf(xv.y, wa1, gsum0); gsum1 = fmaf(xv.y, wb1, gsum1);
                                gsum0 = fmaf(xv.z, wa2, gsum0); gsum1 = fmaf(xv.z, wb2, gsum1);
                                gsum0 = fmaf(xv.w, wa3, gsum0); gsum1 = fmaf(xv.w, wb3, gsum1);
                            }
                        }
                    }
                } else if ((slice_words & 1) == 0 && ((((uintptr_t) ps0) & 7) == 0) && ((((uintptr_t) ps1) & 7) == 0)) {
                    const uint2 * pg2_0 = (const uint2 *) ps0;
                    const uint2 * pg2_1 = (const uint2 *) ps1;
                    const int32_t n2    = slice_words >> 1;
                    for (int32_t v = 0; v < n2; ++v) {
                        const uint2    wv0   = pg2_0[v];
                        const uint2    wv1   = pg2_1[v];
                        const uint32_t wa[2] = { wv0.x, wv0.y };
                        const uint32_t wb[2] = { wv1.x, wv1.y };
                        #pragma unroll
                        for (int wi = 0; wi < 2; ++wi) {
                            uint32_t word_a = wa[wi];
                            uint32_t word_b = wb[wi];
                            const int32_t xbase = (v * 2 + wi) * 4;
                            #pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const float4   xv    = x4[xbase + q];
                                const uint32_t sa0   = ((st_a << 2) | (word_a & 3u)) & state_mask; word_a >>= 2;
                                const uint32_t sb0   = ((st_b << 2) | (word_b & 3u)) & state_mask; word_b >>= 2;
                                const uint32_t sa1   = ((sa0  << 2) | (word_a & 3u)) & state_mask; word_a >>= 2;
                                const uint32_t sb1   = ((sb0  << 2) | (word_b & 3u)) & state_mask; word_b >>= 2;
                                const uint32_t sa2   = ((sa1  << 2) | (word_a & 3u)) & state_mask; word_a >>= 2;
                                const uint32_t sb2   = ((sb1  << 2) | (word_b & 3u)) & state_mask; word_b >>= 2;
                                const uint32_t sa3   = ((sa2  << 2) | (word_a & 3u)) & state_mask; word_a >>= 2;
                                const uint32_t sb3   = ((sb2  << 2) | (word_b & 3u)) & state_mask; word_b >>= 2;
                                st_a = sa3;
                                st_b = sb3;
                                const float wa0 = s_cb[sa0], wb0 = s_cb[sb0];
                                const float wa1 = s_cb[sa1], wb1 = s_cb[sb1];
                                const float wa2 = s_cb[sa2], wb2 = s_cb[sb2];
                                const float wa3 = s_cb[sa3], wb3 = s_cb[sb3];
                                gsum0 = fmaf(xv.x, wa0, gsum0); gsum1 = fmaf(xv.x, wb0, gsum1);
                                gsum0 = fmaf(xv.y, wa1, gsum0); gsum1 = fmaf(xv.y, wb1, gsum1);
                                gsum0 = fmaf(xv.z, wa2, gsum0); gsum1 = fmaf(xv.z, wb2, gsum1);
                                gsum0 = fmaf(xv.w, wa3, gsum0); gsum1 = fmaf(xv.w, wb3, gsum1);
                            }
                        }
                    }
                } else {
                    for (int32_t w = 0; w < slice_words; ++w) {
                        uint32_t word_a = ps0[w];
                        uint32_t word_b = ps1[w];
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float4   xv    = x4[w * 4 + q];
                            const uint32_t sa0   = ((st_a << 2) | (word_a & 3u)) & state_mask; word_a >>= 2;
                            const uint32_t sb0   = ((st_b << 2) | (word_b & 3u)) & state_mask; word_b >>= 2;
                            const uint32_t sa1   = ((sa0  << 2) | (word_a & 3u)) & state_mask; word_a >>= 2;
                            const uint32_t sb1   = ((sb0  << 2) | (word_b & 3u)) & state_mask; word_b >>= 2;
                            const uint32_t sa2   = ((sa1  << 2) | (word_a & 3u)) & state_mask; word_a >>= 2;
                            const uint32_t sb2   = ((sb1  << 2) | (word_b & 3u)) & state_mask; word_b >>= 2;
                            const uint32_t sa3   = ((sa2  << 2) | (word_a & 3u)) & state_mask; word_a >>= 2;
                            const uint32_t sb3   = ((sb2  << 2) | (word_b & 3u)) & state_mask; word_b >>= 2;
                            st_a = sa3;
                            st_b = sb3;
                            const float wa0 = s_cb[sa0], wb0 = s_cb[sb0];
                            const float wa1 = s_cb[sa1], wb1 = s_cb[sb1];
                            const float wa2 = s_cb[sa2], wb2 = s_cb[sb2];
                            const float wa3 = s_cb[sa3], wb3 = s_cb[sb3];
                            gsum0 = fmaf(xv.x, wa0, gsum0); gsum1 = fmaf(xv.x, wb0, gsum1);
                            gsum0 = fmaf(xv.y, wa1, gsum0); gsum1 = fmaf(xv.y, wb1, gsum1);
                            gsum0 = fmaf(xv.z, wa2, gsum0); gsum1 = fmaf(xv.z, wb2, gsum1);
                            gsum0 = fmaf(xv.w, wa3, gsum0); gsum1 = fmaf(xv.w, wb3, gsum1);
                        }
                    }
                }
                acc0 = fmaf(sc0, gsum0, acc0);
                acc1 = fmaf(sc1, gsum1, acc1);
            }

            if (csr_row_ptr != nullptr) {
                const int64_t gr0 = (int64_t) e * d_out + r0;
                const int32_t p0a = csr_row_ptr[gr0];
                const int32_t p1a = csr_row_ptr[gr0 + 1];
                for (int32_t p = p0a + sub_lane; p < p1a; p += SUB_WARP) {
                    const int32_t c = csr_col_idx[p];
                    const float   v = csr_val_f16
                        ? __half2float(((const half *) csr_val)[p])
                        : ((const float *) csr_val)[p];
                    acc0 = fmaf(v, s_x[c], acc0);
                }
                const int64_t gr1 = (int64_t) e * d_out + r1;
                const int32_t p0b = csr_row_ptr[gr1];
                const int32_t p1b = csr_row_ptr[gr1 + 1];
                for (int32_t p = p0b + sub_lane; p < p1b; p += SUB_WARP) {
                    const int32_t c = csr_col_idx[p];
                    const float   v = csr_val_f16
                        ? __half2float(((const half *) csr_val)[p])
                        : ((const float *) csr_val)[p];
                    acc1 = fmaf(v, s_x[c], acc1);
                }
            }

            acc0 = warp_reduce_sum<SUB_WARP>(acc0);
            acc1 = warp_reduce_sum<SUB_WARP>(acc1);
            if (sub_lane == 0) {
                if (bias_e != nullptr) {
                    acc0 += bias_e[r0];
                    acc1 += bias_e[r1];
                }
                dst_p[r0] = acc0;
                dst_p[r1] = acc1;
            }
            return;
        }
    }

    #pragma unroll
    for (int ri = 0; ri < ROWS_PER_SUBWARP; ++ri) {
        const int64_t r = r_base + (int64_t) ri * SUBWARPS_PER_B;
        if (r >= d_out) {
            break;
        }

        const uint32_t * p_u32 = (const uint32_t *) (p_exp + (size_t) r * p_nb1);
        const half *     s_row = (const half *)     (s_exp + (size_t) r * s_nb1);
        const uint16_t * i_row = (const uint16_t *) (i_exp + (size_t) r * is_nb1);

        float acc = 0.0f;
        for (int64_t sl = sub_lane; sl < n_slices; sl += SUB_WARP) {
            const int64_t    g    = sl >> slices_shift;
            const int32_t    w0   = (int32_t) (sl & (int64_t) slices_mask) * slice_words;
            const float      sc   = __half2float(s_row[g]);
            const uint32_t * pg   = p_u32 + g * (int64_t) words_per_group;
            uint32_t         st   = (w0 == 0)
                ? (((uint32_t) i_row[g]) & state_mask)
                : nqf_qtip_r2_state_from_prev_word(pg[w0 - 1], state_mask);
            const uint32_t * ps   = pg + w0;
            const float4 *   x4   = (const float4 *) (s_x + g * (int64_t) group_size + (int64_t) w0 * 16);
            float            gsum = 0.0f;
            if ((slice_words & 3) == 0 && ((((uintptr_t) ps) & 15) == 0)) {
                const uint4 * pg4 = (const uint4 *) ps;
                const int32_t n4  = slice_words >> 2;
                for (int32_t v = 0; v < n4; ++v) {
                    const uint4    wv   = pg4[v];
                    const uint32_t w[4] = { wv.x, wv.y, wv.z, wv.w };
                    #pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        uint32_t word = w[wi];
                        const int32_t xbase = (v * 4 + wi) * 4;
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float4   xv  = x4[xbase + q];
                            const uint32_t st0 = ((st  << 2) | (word & 3u)) & state_mask; word >>= 2;
                            const uint32_t st1 = ((st0 << 2) | (word & 3u)) & state_mask; word >>= 2;
                            const uint32_t st2 = ((st1 << 2) | (word & 3u)) & state_mask; word >>= 2;
                            const uint32_t st3 = ((st2 << 2) | (word & 3u)) & state_mask; word >>= 2;
                            st = st3;
                            const float w0v = s_cb[st0];
                            const float w1v = s_cb[st1];
                            const float w2v = s_cb[st2];
                            const float w3v = s_cb[st3];
                            gsum = fmaf(xv.x, w0v, gsum);
                            gsum = fmaf(xv.y, w1v, gsum);
                            gsum = fmaf(xv.z, w2v, gsum);
                            gsum = fmaf(xv.w, w3v, gsum);
                        }
                    }
                }
            } else if ((slice_words & 1) == 0 && ((((uintptr_t) ps) & 7) == 0)) {
                const uint2 * pg2 = (const uint2 *) ps;
                const int32_t n2  = slice_words >> 1;
                for (int32_t v = 0; v < n2; ++v) {
                    const uint2    wv   = pg2[v];
                    const uint32_t w[2] = { wv.x, wv.y };
                    #pragma unroll
                    for (int wi = 0; wi < 2; ++wi) {
                        uint32_t word = w[wi];
                        const int32_t xbase = (v * 2 + wi) * 4;
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float4   xv  = x4[xbase + q];
                            const uint32_t st0 = ((st  << 2) | (word & 3u)) & state_mask; word >>= 2;
                            const uint32_t st1 = ((st0 << 2) | (word & 3u)) & state_mask; word >>= 2;
                            const uint32_t st2 = ((st1 << 2) | (word & 3u)) & state_mask; word >>= 2;
                            const uint32_t st3 = ((st2 << 2) | (word & 3u)) & state_mask; word >>= 2;
                            st = st3;
                            const float w0v = s_cb[st0];
                            const float w1v = s_cb[st1];
                            const float w2v = s_cb[st2];
                            const float w3v = s_cb[st3];
                            gsum = fmaf(xv.x, w0v, gsum);
                            gsum = fmaf(xv.y, w1v, gsum);
                            gsum = fmaf(xv.z, w2v, gsum);
                            gsum = fmaf(xv.w, w3v, gsum);
                        }
                    }
                }
            } else {
                for (int32_t w = 0; w < slice_words; ++w) {
                    uint32_t word = ps[w];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float4   xv  = x4[w * 4 + q];
                        const uint32_t st0 = ((st  << 2) | (word & 3u)) & state_mask; word >>= 2;
                        const uint32_t st1 = ((st0 << 2) | (word & 3u)) & state_mask; word >>= 2;
                        const uint32_t st2 = ((st1 << 2) | (word & 3u)) & state_mask; word >>= 2;
                        const uint32_t st3 = ((st2 << 2) | (word & 3u)) & state_mask; word >>= 2;
                        st = st3;
                        const float w0v = s_cb[st0];
                        const float w1v = s_cb[st1];
                        const float w2v = s_cb[st2];
                        const float w3v = s_cb[st3];
                        gsum = fmaf(xv.x, w0v, gsum);
                        gsum = fmaf(xv.y, w1v, gsum);
                        gsum = fmaf(xv.z, w2v, gsum);
                        gsum = fmaf(xv.w, w3v, gsum);
                    }
                }
            }
            acc = fmaf(sc, gsum, acc);
        }

        if (csr_row_ptr != nullptr) {
            const int64_t gr = (int64_t) e * d_out + r;
            const int32_t p0 = csr_row_ptr[gr];
            const int32_t p1 = csr_row_ptr[gr + 1];
            for (int32_t p = p0 + sub_lane; p < p1; p += SUB_WARP) {
                const int32_t c = csr_col_idx[p];
                const float   v = csr_val_f16
                    ? __half2float(((const half *) csr_val)[p])
                    : ((const float *) csr_val)[p];
                acc = fmaf(v, s_x[c], acc);
            }
        }

        acc = warp_reduce_sum<SUB_WARP>(acc);
        if (sub_lane == 0) {
            if (bias_e != nullptr) {
                acc += bias_e[r];
            }
            dst_p[r] = acc;
        }
    }
}

static __device__ __forceinline__ void nqf_get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

enum NqfSeKind {
    NQF_SE_NONE = 0,
    NQF_SE_Q4_K = 1,
    NQF_SE_Q8_0 = 2,
};

static __device__ __forceinline__ float nqf_q8_0_vec4_dot(const int8_t * qs_ptr, const float4 & xv) {
    uint32_t qw;
    memcpy(&qw, qs_ptr, sizeof(qw));
    const float f0 = (float) (int8_t) ( qw        & 0xFFu);
    const float f1 = (float) (int8_t) ((qw >>  8) & 0xFFu);
    const float f2 = (float) (int8_t) ((qw >> 16) & 0xFFu);
    const float f3 = (float) (int8_t) ((qw >> 24) & 0xFFu);
    return fmaf(f3, xv.w, fmaf(f2, xv.z, fmaf(f1, xv.y, f0 * xv.x)));
}

// Inline Q8_0 super-expert 2-row lockstep dot product for K_TOK tokens (1..4).
// Uses 8 consecutive lanes per block_q8_0 (b = b0 + (sub_lane >> 3), j = sub_lane & 7) for
// 100% coalesced weight & activation cache-line access with zero inner j-loop VGPR pressure.
template <int SUB_WARP, int K_TOK>
static __device__ __forceinline__ void nqf_se_q8_0_row2_k(
        const char   * __restrict__ se_exp,
        size_t                      se_nb1,
        const float4 * const (&x4_ptrs)[4],
        char         * __restrict__ dst,
        size_t                      dst_nb1,
        size_t                      dst_nb2,
        const int32_t  (&tile_s)[4],
        const int32_t  (&tile_t)[4],
        int64_t                     d_in,
        int64_t                     d_out,
        int64_t                     r0,
        int                         sub_lane) {
    static_assert((SUB_WARP & 7) == 0, "SUB_WARP must be a multiple of 8");
    constexpr int B_STEP = SUB_WARP >> 3;
    const int n_blk  = (int) (d_in / QK8_0);
    const int b_lane = sub_lane >> 3;
    const int j      = sub_lane & 7;
    if (r0 + 1 < d_out) {
        const block_q8_0 * b0 = (const block_q8_0 *) (se_exp + (size_t) (r0 + 0) * se_nb1);
        const block_q8_0 * b1 = (const block_q8_0 *) (se_exp + (size_t) (r0 + 1) * se_nb1);
        float sum0[K_TOK], sum1[K_TOK];
        #pragma unroll
        for (int k = 0; k < K_TOK; ++k) {
            sum0[k] = 0.0f; sum1[k] = 0.0f;
        }
        for (int b = b_lane; b < n_blk; b += B_STEP) {
            const int x_idx = b * 8 + j;
            float4 xv[K_TOK];
            #pragma unroll
            for (int k = 0; k < K_TOK; ++k) {
                xv[k] = x4_ptrs[k][x_idx];
            }
            {
                const block_q8_0 & blk0 = b0[b];
                const float d0 = __half2float(blk0.d);
                uint32_t qw;
                memcpy(&qw, blk0.qs + j * 4, sizeof(qw));
                const float f0 = (float) (int8_t) ( qw        & 0xFFu);
                const float f1 = (float) (int8_t) ((qw >>  8) & 0xFFu);
                const float f2 = (float) (int8_t) ((qw >> 16) & 0xFFu);
                const float f3 = (float) (int8_t) ((qw >> 24) & 0xFFu);
                #pragma unroll
                for (int k = 0; k < K_TOK; ++k) {
                    const float dot = fmaf(f3, xv[k].w, fmaf(f2, xv[k].z, fmaf(f1, xv[k].y, f0 * xv[k].x)));
                    sum0[k] = fmaf(d0, dot, sum0[k]);
                }
            }
            {
                const block_q8_0 & blk1 = b1[b];
                const float d1 = __half2float(blk1.d);
                uint32_t qw;
                memcpy(&qw, blk1.qs + j * 4, sizeof(qw));
                const float f0 = (float) (int8_t) ( qw        & 0xFFu);
                const float f1 = (float) (int8_t) ((qw >>  8) & 0xFFu);
                const float f2 = (float) (int8_t) ((qw >> 16) & 0xFFu);
                const float f3 = (float) (int8_t) ((qw >> 24) & 0xFFu);
                #pragma unroll
                for (int k = 0; k < K_TOK; ++k) {
                    const float dot = fmaf(f3, xv[k].w, fmaf(f2, xv[k].z, fmaf(f1, xv[k].y, f0 * xv[k].x)));
                    sum1[k] = fmaf(d1, dot, sum1[k]);
                }
            }
        }
        #pragma unroll
        for (int k = 0; k < K_TOK; ++k) {
            const float v0 = warp_reduce_sum<SUB_WARP>(sum0[k]);
            const float v1 = warp_reduce_sum<SUB_WARP>(sum1[k]);
            if (sub_lane == 0) {
                float * dst_p = (float *) (dst + (size_t) tile_s[k] * dst_nb1 + (size_t) tile_t[k] * dst_nb2);
                dst_p[r0 + 0] = v0;
                dst_p[r0 + 1] = v1;
            }
        }
    } else if (r0 < d_out) {
        const block_q8_0 * br = (const block_q8_0 *) (se_exp + (size_t) r0 * se_nb1);
        float sum[K_TOK];
        #pragma unroll
        for (int k = 0; k < K_TOK; ++k) {
            sum[k] = 0.0f;
        }
        for (int b = b_lane; b < n_blk; b += B_STEP) {
            const block_q8_0 & blk = br[b];
            const float d = __half2float(blk.d);
            uint32_t qw;
            memcpy(&qw, blk.qs + j * 4, sizeof(qw));
            const float f0 = (float) (int8_t) ( qw        & 0xFFu);
            const float f1 = (float) (int8_t) ((qw >>  8) & 0xFFu);
            const float f2 = (float) (int8_t) ((qw >> 16) & 0xFFu);
            const float f3 = (float) (int8_t) ((qw >> 24) & 0xFFu);
            const int x_idx = b * 8 + j;
            #pragma unroll
            for (int k = 0; k < K_TOK; ++k) {
                const float4 xv = x4_ptrs[k][x_idx];
                const float dot = fmaf(f3, xv.w, fmaf(f2, xv.z, fmaf(f1, xv.y, f0 * xv.x)));
                sum[k] = fmaf(d, dot, sum[k]);
            }
        }
        #pragma unroll
        for (int k = 0; k < K_TOK; ++k) {
            const float v = warp_reduce_sum<SUB_WARP>(sum[k]);
            if (sub_lane == 0) {
                ((float *) (dst + (size_t) tile_s[k] * dst_nb1 + (size_t) tile_t[k] * dst_nb2))[r0] = v;
            }
        }
    }
}

template <int SUB_WARP, int K_TOK>
static __device__ __forceinline__ void nqf_se_q4_k_row2_k(
        const char   * __restrict__ se_exp,
        size_t                      se_nb1,
        const float4 * const (&x4_ptrs)[4],
        char         * __restrict__ dst,
        size_t                      dst_nb1,
        size_t                      dst_nb2,
        const int32_t  (&tile_s)[4],
        const int32_t  (&tile_t)[4],
        int64_t                     d_in,
        int64_t                     d_out,
        int64_t                     r0,
        int                         sub_lane) {
    const int n_blk = (int) (d_in / QK_K);
    const int n_w   = n_blk * 32;
    if (r0 + 1 < d_out) {
        const block_q4_K * b0 = (const block_q4_K *) (se_exp + (size_t) (r0 + 0) * se_nb1);
        const block_q4_K * b1 = (const block_q4_K *) (se_exp + (size_t) (r0 + 1) * se_nb1);
        float sum0[K_TOK], sum1[K_TOK];
        #pragma unroll
        for (int k = 0; k < K_TOK; ++k) {
            sum0[k] = 0.0f; sum1[k] = 0.0f;
        }
        for (int w = sub_lane; w < n_w; w += SUB_WARP) {
            const int b  = w >> 5;
            const int wb = w & 31;
            const int il = wb >> 3;
            const int ir = wb & 7;
            const int xlo_idx = b * 64 + il * 16 + ir;
            const int xhi_idx = xlo_idx + 8;

            auto accum_q4k_row = [&](const block_q4_K & blk, float (&s)[K_TOK]) {
                const float dall = __half2float(__low2half(blk.dm));
                const float dmin = __half2float(__high2half(blk.dm));
                uint8_t sc0, m0, sc1, m1;
                nqf_get_scale_min_k4(2 * il + 0, blk.scales, sc0, m0);
                nqf_get_scale_min_k4(2 * il + 1, blk.scales, sc1, m1);
                const float ds0 = dall * (float) sc0, dm0 = -dmin * (float) m0;
                const float ds1 = dall * (float) sc1, dm1 = -dmin * (float) m1;
                const uint32_t qw = ((const uint32_t *) (blk.qs + 32 * il))[ir];
                const float q00 = (float) ( qw        & 0xFu), q01 = (float) ((qw >>  8) & 0xFu),
                            q02 = (float) ((qw >> 16) & 0xFu), q03 = (float) ((qw >> 24) & 0xFu);
                const float q10 = (float) ((qw >>  4) & 0xFu), q11 = (float) ((qw >> 12) & 0xFu),
                            q12 = (float) ((qw >> 20) & 0xFu), q13 = (float) ((qw >> 28) & 0xFu);
                #pragma unroll
                for (int k = 0; k < K_TOK; ++k) {
                    const float4 xlo = x4_ptrs[k][xlo_idx];
                    const float4 xhi = x4_ptrs[k][xhi_idx];
                    const float sxlo = (xlo.x + xlo.y) + (xlo.z + xlo.w);
                    const float sxhi = (xhi.x + xhi.y) + (xhi.z + xhi.w);
                    const float qlo  = fmaf(q03, xlo.w, fmaf(q02, xlo.z, fmaf(q01, xlo.y, q00 * xlo.x)));
                    const float qhi  = fmaf(q13, xhi.w, fmaf(q12, xhi.z, fmaf(q11, xhi.y, q10 * xhi.x)));
                    s[k] += fmaf(ds0, qlo, dm0 * sxlo) + fmaf(ds1, qhi, dm1 * sxhi);
                }
            };
            accum_q4k_row(b0[b], sum0);
            accum_q4k_row(b1[b], sum1);
        }
        #pragma unroll
        for (int k = 0; k < K_TOK; ++k) {
            const float v0 = warp_reduce_sum<SUB_WARP>(sum0[k]);
            const float v1 = warp_reduce_sum<SUB_WARP>(sum1[k]);
            if (sub_lane == 0) {
                float * dst_p = (float *) (dst + (size_t) tile_s[k] * dst_nb1 + (size_t) tile_t[k] * dst_nb2);
                dst_p[r0 + 0] = v0;
                dst_p[r0 + 1] = v1;
            }
        }
    } else if (r0 < d_out) {
        const block_q4_K * br = (const block_q4_K *) (se_exp + (size_t) r0 * se_nb1);
        float sum[K_TOK];
        #pragma unroll
        for (int k = 0; k < K_TOK; ++k) {
            sum[k] = 0.0f;
        }
        for (int w = sub_lane; w < n_w; w += SUB_WARP) {
            const int b  = w >> 5;
            const int wb = w & 31;
            const int il = wb >> 3;
            const int ir = wb & 7;
            const int xlo_idx = b * 64 + il * 16 + ir;
            const int xhi_idx = xlo_idx + 8;
            const block_q4_K & blk = br[b];
            const float dall = __half2float(__low2half(blk.dm));
            const float dmin = __half2float(__high2half(blk.dm));
            uint8_t sc0, m0, sc1, m1;
            nqf_get_scale_min_k4(2 * il + 0, blk.scales, sc0, m0);
            nqf_get_scale_min_k4(2 * il + 1, blk.scales, sc1, m1);
            const float ds0 = dall * (float) sc0, dm0 = -dmin * (float) m0;
            const float ds1 = dall * (float) sc1, dm1 = -dmin * (float) m1;
            const uint32_t qw = ((const uint32_t *) (blk.qs + 32 * il))[ir];
            const float q00 = (float) ( qw        & 0xFu), q01 = (float) ((qw >>  8) & 0xFu),
                        q02 = (float) ((qw >> 16) & 0xFu), q03 = (float) ((qw >> 24) & 0xFu);
            const float q10 = (float) ((qw >>  4) & 0xFu), q11 = (float) ((qw >> 12) & 0xFu),
                        q12 = (float) ((qw >> 20) & 0xFu), q13 = (float) ((qw >> 28) & 0xFu);
            #pragma unroll
            for (int k = 0; k < K_TOK; ++k) {
                const float4 xlo = x4_ptrs[k][xlo_idx];
                const float4 xhi = x4_ptrs[k][xhi_idx];
                const float sxlo = (xlo.x + xlo.y) + (xlo.z + xlo.w);
                const float sxhi = (xhi.x + xhi.y) + (xhi.z + xhi.w);
                const float qlo  = fmaf(q03, xlo.w, fmaf(q02, xlo.z, fmaf(q01, xlo.y, q00 * xlo.x)));
                const float qhi  = fmaf(q13, xhi.w, fmaf(q12, xhi.z, fmaf(q11, xhi.y, q10 * xhi.x)));
                sum[k] += fmaf(ds0, qlo, dm0 * sxlo) + fmaf(ds1, qhi, dm1 * sxhi);
            }
        }
        #pragma unroll
        for (int k = 0; k < K_TOK; ++k) {
            const float v = warp_reduce_sum<SUB_WARP>(sum[k]);
            if (sub_lane == 0) {
                ((float *) (dst + (size_t) tile_s[k] * dst_nb1 + (size_t) tile_t[k] * dst_nb2))[r0] = v;
            }
        }
    }
}

template <int SUB_WARP>
static __device__ __forceinline__ void nqf_se_q8_0_row4_1(
        const char   * __restrict__ se_exp,
        size_t                      se_nb1,
        const float4 * __restrict__ x4_col,
        float        * __restrict__ dst_p,
        int64_t                     d_in,
        int64_t                     d_out,
        int64_t                     r0,
        int                         sub_lane) {
    static_assert((SUB_WARP & 7) == 0, "SUB_WARP must be a multiple of 8");
    constexpr int B_STEP = SUB_WARP >> 3;
    const int n_blk  = (int) (d_in / QK8_0);
    const int b_lane = sub_lane >> 3;
    const int j      = sub_lane & 7;
    if (r0 + 3 < d_out) {
        const block_q8_0 * b0 = (const block_q8_0 *) (se_exp + (size_t) (r0 + 0) * se_nb1);
        const block_q8_0 * b1 = (const block_q8_0 *) (se_exp + (size_t) (r0 + 1) * se_nb1);
        const block_q8_0 * b2 = (const block_q8_0 *) (se_exp + (size_t) (r0 + 2) * se_nb1);
        const block_q8_0 * b3 = (const block_q8_0 *) (se_exp + (size_t) (r0 + 3) * se_nb1);
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
        for (int b = b_lane; b < n_blk; b += B_STEP) {
            const float4 xv = x4_col[b * 8 + j];
            const block_q8_0 & blk0 = b0[b];
            const block_q8_0 & blk1 = b1[b];
            const block_q8_0 & blk2 = b2[b];
            const block_q8_0 & blk3 = b3[b];
            sum0 = fmaf(__half2float(blk0.d), nqf_q8_0_vec4_dot(blk0.qs + j * 4, xv), sum0);
            sum1 = fmaf(__half2float(blk1.d), nqf_q8_0_vec4_dot(blk1.qs + j * 4, xv), sum1);
            sum2 = fmaf(__half2float(blk2.d), nqf_q8_0_vec4_dot(blk2.qs + j * 4, xv), sum2);
            sum3 = fmaf(__half2float(blk3.d), nqf_q8_0_vec4_dot(blk3.qs + j * 4, xv), sum3);
        }
        sum0 = warp_reduce_sum<SUB_WARP>(sum0);
        sum1 = warp_reduce_sum<SUB_WARP>(sum1);
        sum2 = warp_reduce_sum<SUB_WARP>(sum2);
        sum3 = warp_reduce_sum<SUB_WARP>(sum3);
        if (sub_lane == 0) {
            dst_p[r0 + 0] = sum0;
            dst_p[r0 + 1] = sum1;
            dst_p[r0 + 2] = sum2;
            dst_p[r0 + 3] = sum3;
        }
    } else {
        for (int64_t r = r0; r < r0 + 4 && r < d_out; ++r) {
            const block_q8_0 * br = (const block_q8_0 *) (se_exp + (size_t) r * se_nb1);
            float sum = 0.0f;
            for (int b = b_lane; b < n_blk; b += B_STEP) {
                const block_q8_0 & blk = br[b];
                sum = fmaf(__half2float(blk.d), nqf_q8_0_vec4_dot(blk.qs + j * 4, x4_col[b * 8 + j]), sum);
            }
            sum = warp_reduce_sum<SUB_WARP>(sum);
            if (sub_lane == 0) {
                dst_p[r] = sum;
            }
        }
    }
}

template <int SUB_WARP>
static __device__ __forceinline__ void nqf_se_q4_k_row4_1(
        const char   * __restrict__ se_exp,
        size_t                      se_nb1,
        const float4 * __restrict__ x4_col,
        float        * __restrict__ dst_p,
        int64_t                     d_in,
        int64_t                     d_out,
        int64_t                     r0,
        int                         sub_lane) {
    const int n_blk = (int) (d_in / QK_K);
    const int n_w   = n_blk * 32;
    if (r0 + 3 < d_out) {
        const block_q4_K * b0 = (const block_q4_K *) (se_exp + (size_t) (r0 + 0) * se_nb1);
        const block_q4_K * b1 = (const block_q4_K *) (se_exp + (size_t) (r0 + 1) * se_nb1);
        const block_q4_K * b2 = (const block_q4_K *) (se_exp + (size_t) (r0 + 2) * se_nb1);
        const block_q4_K * b3 = (const block_q4_K *) (se_exp + (size_t) (r0 + 3) * se_nb1);
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
        for (int w = sub_lane; w < n_w; w += SUB_WARP) {
            const int b  = w >> 5;
            const int wb = w & 31;
            const int il = wb >> 3;
            const int ir = wb & 7;
            const float4 xlo = x4_col[b * 64 + il * 16 + ir];
            const float4 xhi = x4_col[b * 64 + il * 16 + 8 + ir];
            const float sxlo = (xlo.x + xlo.y) + (xlo.z + xlo.w);
            const float sxhi = (xhi.x + xhi.y) + (xhi.z + xhi.w);
            auto dot_q4k_row = [&](const block_q4_K & blk) -> float {
                const float dall = __half2float(__low2half(blk.dm));
                const float dmin = __half2float(__high2half(blk.dm));
                uint8_t sc0, m0, sc1, m1;
                nqf_get_scale_min_k4(2 * il + 0, blk.scales, sc0, m0);
                nqf_get_scale_min_k4(2 * il + 1, blk.scales, sc1, m1);
                const uint32_t qw = ((const uint32_t *) (blk.qs + 32 * il))[ir];
                const float qlo =
                    fmaf((float) ((qw >> 24) & 0xFu), xlo.w,
                    fmaf((float) ((qw >> 16) & 0xFu), xlo.z,
                    fmaf((float) ((qw >>  8) & 0xFu), xlo.y,
                         (float) ( qw        & 0xFu) * xlo.x)));
                const float qhi =
                    fmaf((float) ((qw >> 28) & 0xFu), xhi.w,
                    fmaf((float) ((qw >> 20) & 0xFu), xhi.z,
                    fmaf((float) ((qw >> 12) & 0xFu), xhi.y,
                         (float) ((qw >>  4) & 0xFu) * xhi.x)));
                return fmaf(dall * (float) sc0, qlo, -dmin * (float) m0 * sxlo) +
                       fmaf(dall * (float) sc1, qhi, -dmin * (float) m1 * sxhi);
            };
            sum0 += dot_q4k_row(b0[b]);
            sum1 += dot_q4k_row(b1[b]);
            sum2 += dot_q4k_row(b2[b]);
            sum3 += dot_q4k_row(b3[b]);
        }
        sum0 = warp_reduce_sum<SUB_WARP>(sum0);
        sum1 = warp_reduce_sum<SUB_WARP>(sum1);
        sum2 = warp_reduce_sum<SUB_WARP>(sum2);
        sum3 = warp_reduce_sum<SUB_WARP>(sum3);
        if (sub_lane == 0) {
            dst_p[r0 + 0] = sum0;
            dst_p[r0 + 1] = sum1;
            dst_p[r0 + 2] = sum2;
            dst_p[r0 + 3] = sum3;
        }
    } else {
        for (int64_t r = r0; r < r0 + 4 && r < d_out; ++r) {
            const block_q4_K * br = (const block_q4_K *) (se_exp + (size_t) r * se_nb1);
            float sum = 0.0f;
            for (int w = sub_lane; w < n_w; w += SUB_WARP) {
                const int b  = w >> 5;
                const int wb = w & 31;
                const int il = wb >> 3;
                const int ir = wb & 7;
                const float4 xlo = x4_col[b * 64 + il * 16 + ir];
                const float4 xhi = x4_col[b * 64 + il * 16 + 8 + ir];
                const float sxlo = (xlo.x + xlo.y) + (xlo.z + xlo.w);
                const float sxhi = (xhi.x + xhi.y) + (xhi.z + xhi.w);
                const block_q4_K & blk = br[b];
                const float dall = __half2float(__low2half(blk.dm));
                const float dmin = __half2float(__high2half(blk.dm));
                uint8_t sc0, m0, sc1, m1;
                nqf_get_scale_min_k4(2 * il + 0, blk.scales, sc0, m0);
                nqf_get_scale_min_k4(2 * il + 1, blk.scales, sc1, m1);
                const uint32_t qw = ((const uint32_t *) (blk.qs + 32 * il))[ir];
                const float qlo =
                    fmaf((float) ((qw >> 24) & 0xFu), xlo.w,
                    fmaf((float) ((qw >> 16) & 0xFu), xlo.z,
                    fmaf((float) ((qw >>  8) & 0xFu), xlo.y,
                         (float) ( qw        & 0xFu) * xlo.x)));
                const float qhi =
                    fmaf((float) ((qw >> 28) & 0xFu), xhi.w,
                    fmaf((float) ((qw >> 20) & 0xFu), xhi.z,
                    fmaf((float) ((qw >> 12) & 0xFu), xhi.y,
                         (float) ((qw >>  4) & 0xFu) * xhi.x)));
                sum += fmaf(dall * (float) sc0, qlo, -dmin * (float) m0 * sxlo) +
                       fmaf(dall * (float) sc1, qhi, -dmin * (float) m1 * sxhi);
            }
            sum = warp_reduce_sum<SUB_WARP>(sum);
            if (sub_lane == 0) {
                dst_p[r] = sum;
            }
        }
    }
}

// Specialized L == 10, R == 2 ungrouped 4-row lockstep kernel for n_slices == SUB_WARP
// and slice_words in {2, 4} (covers all Qwen4Exp and ZAYA1.5 QTIP2B projections).
// Eliminates uncoalesced prev-word global loads via warp shuffle, broadcasts group scales via
// warp shuffle, reads L1-cached x_col directly (saving 8 KiB LDS + 48+ VGPRs for higher occupancy),
// and compiles only the active SE_KIND bypass path (NONE / Q4_K / Q8_0) for minimal VGPR pressure.
template <int SUB_WARP, int SLICE_WORDS, int ROW4_ITERS, int SE_KIND>
static __global__ void nqf_qtip_mul_mat_id_r2_row4_l10_kernel(
        const char *  __restrict__ packed_bits,
        const char *  __restrict__ scales,
        const char *  __restrict__ init_states,
        const float * __restrict__ codebook,
        const char *  __restrict__ x,
        const char *  __restrict__ ids,
        char *        __restrict__ dst,
        int64_t                    d_in,
        int64_t                    d_out,
        int64_t                    n_used,
        int64_t                    n_x,
        int64_t                    n_expert,
        int32_t                    group_size,
        int32_t                    slices_shift,
        size_t                     p_nb1,
        size_t                     p_nb2,
        size_t                     s_nb1,
        size_t                     s_nb2,
        size_t                     is_nb1,
        size_t                     is_nb2,
        size_t                     x_nb1,
        size_t                     x_nb2,
        size_t                     ids_nb0,
        size_t                     ids_nb1,
        size_t                     dst_nb1,
        size_t                     dst_nb2,
        const int32_t * __restrict__ csr_row_ptr,
        const int32_t * __restrict__ csr_col_idx,
        const char    * __restrict__ csr_val,
        bool                         csr_val_f16,
        const char    * __restrict__ bias,
        size_t                       bias_nb1,
        const int32_t * __restrict__ se_ids,
        int32_t                      n_se,
        const char    * __restrict__ se_weights,
        size_t                       se_nb1,
        size_t                       se_nb2) {
    static_assert(SLICE_WORDS == 2 || SLICE_WORDS == 4, "SLICE_WORDS must be 2 or 4");
    constexpr int BLOCK_THREADS    = 128;
    constexpr int SUBWARPS_PER_B   = BLOCK_THREADS / SUB_WARP;
    constexpr int ROWS_PER_SUBWARP = 4 * ROW4_ITERS;
    constexpr int ROWS_PER_BLOCK   = SUBWARPS_PER_B * ROWS_PER_SUBWARP;

    const int64_t pair     = (int64_t) blockIdx.y;
    const int64_t s        = pair % n_used;
    const int64_t t        = pair / n_used;
    const int     tid      = (int) threadIdx.x;
    const int     sub_id   = tid / SUB_WARP;
    const int     sub_lane = tid & (SUB_WARP - 1);
    const int64_t r_start  = (int64_t) blockIdx.x * ROWS_PER_BLOCK + (int64_t) sub_id * ROWS_PER_SUBWARP;

    GGML_CUDA_PDL_WAIT();

    const int32_t e        = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);

    if (e < 0 || e >= n_expert) {
        if (sub_lane == 0) {
            float * dst_p = (float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2);
            #pragma unroll
            for (int ri = 0; ri < ROWS_PER_SUBWARP; ++ri) {
                const int64_t r = r_start + ri;
                if (r < d_out) {
                    dst_p[r] = 0.0f;
                }
            }
        }
        GGML_CUDA_PDL_TRIGGER();
        return;
    }

    const int64_t ix1   = s % n_x;
    const float * x_col = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t * x_nb2);
    float *       dst_p = (float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2);

    if constexpr (SE_KIND != NQF_SE_NONE) {
        int se_slot = -1;
        for (int k = 0; k < n_se; ++k) {
            if (se_ids[k] == e) {
                se_slot = k;
                break;
            }
        }
        if (se_slot >= 0) {
            const char   * se_exp = se_weights + (size_t) se_slot * se_nb2;
            const float4 * x4_col = (const float4 *) x_col;
            #pragma unroll
            for (int it = 0; it < ROW4_ITERS; ++it) {
                const int64_t r0 = r_start + it * 4;
                if (r0 >= d_out) {
                    break;
                }
                if constexpr (SE_KIND == NQF_SE_Q8_0) {
                    nqf_se_q8_0_row4_1<SUB_WARP>(se_exp, se_nb1, x4_col, dst_p, d_in, d_out, r0, sub_lane);
                } else {
                    nqf_se_q4_k_row4_1<SUB_WARP>(se_exp, se_nb1, x4_col, dst_p, d_in, d_out, r0, sub_lane);
                }
            }
            GGML_CUDA_PDL_TRIGGER();
            return;
        }
    } else {
        GGML_UNUSED_VARS(se_ids, n_se, se_weights, se_nb1, se_nb2);
    }

    extern __shared__ float smem[];
    float * s_cb = smem;          // 1024 floats = 4 KiB (no s_x needed: x_col stays L1-cached)

    if ((((uintptr_t) codebook) & 15) == 0) {
        const float4 * cb4 = (const float4 *) codebook;
        float4 *       sc4 = (float4 *) s_cb;
        for (int i = tid; i < 256; i += BLOCK_THREADS) {
            sc4[i] = cb4[i];
        }
    } else {
        for (int i = tid; i < 1024; i += BLOCK_THREADS) {
            s_cb[i] = codebook[i];
        }
    }
    __syncthreads();

    const int32_t slices_mask = (1 << slices_shift) - 1;
    const int64_t g           = (int64_t) (sub_lane >> slices_shift);
    const int32_t slice_in_g  = sub_lane & slices_mask;
    const int     warp_lane   = tid & (WARP_SIZE - 1);
    const int     grp_leader  = warp_lane & ~slices_mask;
    const ggml_cuda_thread_mask_t sub_mask   = (SUB_WARP < WARP_SIZE)
        ? (((1u << SUB_WARP) - 1u) << (warp_lane & ~(SUB_WARP - 1)))
        : 0xFFFFFFFFu;
    const float4 * x4         = (const float4 *) (x_col + (int64_t) sub_lane * (SLICE_WORDS * 16));

    const char *  p_exp  = packed_bits + (size_t) e * p_nb2;
    const char *  s_exp  = scales      + (size_t) e * s_nb2;
    const char *  i_exp  = init_states + (size_t) e * is_nb2;
    const float * bias_e = (bias != nullptr) ? (const float *) (bias + (size_t) e * bias_nb1) : nullptr;

    #pragma unroll
    for (int it = 0; it < ROW4_ITERS; ++it) {
        const int64_t r0 = r_start + it * 4;
        if (r0 >= d_out) {
            break;
        }
        if (r0 + 3 < d_out) {
            const int64_t r1 = r0 + 1;
            const int64_t r2 = r0 + 2;
            const int64_t r3 = r0 + 3;

            const float sc0 = __shfl_sync(sub_mask, (slice_in_g == 0) ? __half2float(((const half *) (s_exp + (size_t) r0 * s_nb1))[g]) : 0.0f, grp_leader);
            const float sc1 = __shfl_sync(sub_mask, (slice_in_g == 0) ? __half2float(((const half *) (s_exp + (size_t) r1 * s_nb1))[g]) : 0.0f, grp_leader);
            const float sc2 = __shfl_sync(sub_mask, (slice_in_g == 0) ? __half2float(((const half *) (s_exp + (size_t) r2 * s_nb1))[g]) : 0.0f, grp_leader);
            const float sc3 = __shfl_sync(sub_mask, (slice_in_g == 0) ? __half2float(((const half *) (s_exp + (size_t) r3 * s_nb1))[g]) : 0.0f, grp_leader);

            uint32_t wa[SLICE_WORDS], wb[SLICE_WORDS], wc[SLICE_WORDS], wd[SLICE_WORDS];
            uint32_t prev_a, prev_b, prev_c, prev_d;
            if constexpr (SLICE_WORDS == 4) {
                const uint4 wv0 = ((const uint4 *) (p_exp + (size_t) r0 * p_nb1))[sub_lane];
                const uint4 wv1 = ((const uint4 *) (p_exp + (size_t) r1 * p_nb1))[sub_lane];
                const uint4 wv2 = ((const uint4 *) (p_exp + (size_t) r2 * p_nb1))[sub_lane];
                const uint4 wv3 = ((const uint4 *) (p_exp + (size_t) r3 * p_nb1))[sub_lane];
                wa[0] = wv0.x; wa[1] = wv0.y; wa[2] = wv0.z; wa[3] = wv0.w;
                wb[0] = wv1.x; wb[1] = wv1.y; wb[2] = wv1.z; wb[3] = wv1.w;
                wc[0] = wv2.x; wc[1] = wv2.y; wc[2] = wv2.z; wc[3] = wv2.w;
                wd[0] = wv3.x; wd[1] = wv3.y; wd[2] = wv3.z; wd[3] = wv3.w;
                prev_a = __shfl_up_sync(sub_mask, wv0.w, 1);
                prev_b = __shfl_up_sync(sub_mask, wv1.w, 1);
                prev_c = __shfl_up_sync(sub_mask, wv2.w, 1);
                prev_d = __shfl_up_sync(sub_mask, wv3.w, 1);
            } else {
                const uint2 wv0 = ((const uint2 *) (p_exp + (size_t) r0 * p_nb1))[sub_lane];
                const uint2 wv1 = ((const uint2 *) (p_exp + (size_t) r1 * p_nb1))[sub_lane];
                const uint2 wv2 = ((const uint2 *) (p_exp + (size_t) r2 * p_nb1))[sub_lane];
                const uint2 wv3 = ((const uint2 *) (p_exp + (size_t) r3 * p_nb1))[sub_lane];
                wa[0] = wv0.x; wa[1] = wv0.y;
                wb[0] = wv1.x; wb[1] = wv1.y;
                wc[0] = wv2.x; wc[1] = wv2.y;
                wd[0] = wv3.x; wd[1] = wv3.y;
                prev_a = __shfl_up_sync(sub_mask, wv0.y, 1);
                prev_b = __shfl_up_sync(sub_mask, wv1.y, 1);
                prev_c = __shfl_up_sync(sub_mask, wv2.y, 1);
                prev_d = __shfl_up_sync(sub_mask, wv3.y, 1);
            }

            uint32_t st_a = (slice_in_g == 0)
                ? (((uint32_t) ((const uint16_t *) (i_exp + (size_t) r0 * is_nb1))[g]) & 1023u)
                : nqf_qtip_r2_state_from_prev_word(prev_a, 1023u);
            uint32_t st_b = (slice_in_g == 0)
                ? (((uint32_t) ((const uint16_t *) (i_exp + (size_t) r1 * is_nb1))[g]) & 1023u)
                : nqf_qtip_r2_state_from_prev_word(prev_b, 1023u);
            uint32_t st_c = (slice_in_g == 0)
                ? (((uint32_t) ((const uint16_t *) (i_exp + (size_t) r2 * is_nb1))[g]) & 1023u)
                : nqf_qtip_r2_state_from_prev_word(prev_c, 1023u);
            uint32_t st_d = (slice_in_g == 0)
                ? (((uint32_t) ((const uint16_t *) (i_exp + (size_t) r3 * is_nb1))[g]) & 1023u)
                : nqf_qtip_r2_state_from_prev_word(prev_d, 1023u);

            float gsum0 = 0.0f, gsum1 = 0.0f, gsum2 = 0.0f, gsum3 = 0.0f;
            #pragma unroll
            for (int wi = 0; wi < SLICE_WORDS; ++wi) {
                uint32_t w_a = wa[wi];
                uint32_t w_b = wb[wi];
                uint32_t w_c = wc[wi];
                uint32_t w_d = wd[wi];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 xv = x4[wi * 4 + q];

                    const uint32_t sa0 = ((st_a << 2) | (w_a & 3u)) & 1023u; w_a >>= 2;
                    const uint32_t sb0 = ((st_b << 2) | (w_b & 3u)) & 1023u; w_b >>= 2;
                    const uint32_t sc0s = ((st_c << 2) | (w_c & 3u)) & 1023u; w_c >>= 2;
                    const uint32_t sd0 = ((st_d << 2) | (w_d & 3u)) & 1023u; w_d >>= 2;
                    gsum0 = fmaf(xv.x, s_cb[sa0],  gsum0);
                    gsum1 = fmaf(xv.x, s_cb[sb0],  gsum1);
                    gsum2 = fmaf(xv.x, s_cb[sc0s], gsum2);
                    gsum3 = fmaf(xv.x, s_cb[sd0],  gsum3);

                    const uint32_t sa1 = ((sa0  << 2) | (w_a & 3u)) & 1023u; w_a >>= 2;
                    const uint32_t sb1 = ((sb0  << 2) | (w_b & 3u)) & 1023u; w_b >>= 2;
                    const uint32_t sc1s = ((sc0s << 2) | (w_c & 3u)) & 1023u; w_c >>= 2;
                    const uint32_t sd1 = ((sd0  << 2) | (w_d & 3u)) & 1023u; w_d >>= 2;
                    gsum0 = fmaf(xv.y, s_cb[sa1],  gsum0);
                    gsum1 = fmaf(xv.y, s_cb[sb1],  gsum1);
                    gsum2 = fmaf(xv.y, s_cb[sc1s], gsum2);
                    gsum3 = fmaf(xv.y, s_cb[sd1],  gsum3);

                    const uint32_t sa2 = ((sa1  << 2) | (w_a & 3u)) & 1023u; w_a >>= 2;
                    const uint32_t sb2 = ((sb1  << 2) | (w_b & 3u)) & 1023u; w_b >>= 2;
                    const uint32_t sc2s = ((sc1s << 2) | (w_c & 3u)) & 1023u; w_c >>= 2;
                    const uint32_t sd2 = ((sd1  << 2) | (w_d & 3u)) & 1023u; w_d >>= 2;
                    gsum0 = fmaf(xv.z, s_cb[sa2],  gsum0);
                    gsum1 = fmaf(xv.z, s_cb[sb2],  gsum1);
                    gsum2 = fmaf(xv.z, s_cb[sc2s], gsum2);
                    gsum3 = fmaf(xv.z, s_cb[sd2],  gsum3);

                    const uint32_t sa3 = ((sa2  << 2) | (w_a & 3u)) & 1023u; w_a >>= 2;
                    const uint32_t sb3 = ((sb2  << 2) | (w_b & 3u)) & 1023u; w_b >>= 2;
                    const uint32_t sc3s = ((sc2s << 2) | (w_c & 3u)) & 1023u; w_c >>= 2;
                    const uint32_t sd3 = ((sd2  << 2) | (w_d & 3u)) & 1023u; w_d >>= 2;
                    st_a = sa3; st_b = sb3; st_c = sc3s; st_d = sd3;
                    gsum0 = fmaf(xv.w, s_cb[sa3],  gsum0);
                    gsum1 = fmaf(xv.w, s_cb[sb3],  gsum1);
                    gsum2 = fmaf(xv.w, s_cb[sc3s], gsum2);
                    gsum3 = fmaf(xv.w, s_cb[sd3],  gsum3);
                }
            }

            float acc0 = sc0 * gsum0;
            float acc1 = sc1 * gsum1;
            float acc2 = sc2 * gsum2;
            float acc3 = sc3 * gsum3;

            if (csr_row_ptr != nullptr) {
                const int64_t rs[4] = { r0, r1, r2, r3 };
                float * accs[4] = { &acc0, &acc1, &acc2, &acc3 };
                #pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const int64_t gr = (int64_t) e * d_out + rs[ri];
                    const int32_t p0 = csr_row_ptr[gr];
                    const int32_t p1 = csr_row_ptr[gr + 1];
                    for (int32_t p = p0 + sub_lane; p < p1; p += SUB_WARP) {
                        const int32_t c = csr_col_idx[p];
                        const float   v = csr_val_f16
                            ? __half2float(((const half *) csr_val)[p])
                            : ((const float *) csr_val)[p];
                        *accs[ri] = fmaf(v, x_col[c], *accs[ri]);
                    }
                }
            }

            acc0 = warp_reduce_sum<SUB_WARP>(acc0);
            acc1 = warp_reduce_sum<SUB_WARP>(acc1);
            acc2 = warp_reduce_sum<SUB_WARP>(acc2);
            acc3 = warp_reduce_sum<SUB_WARP>(acc3);
            if (sub_lane == 0) {
                if (bias_e != nullptr) {
                    acc0 += bias_e[r0];
                    acc1 += bias_e[r1];
                    acc2 += bias_e[r2];
                    acc3 += bias_e[r3];
                }
                dst_p[r0] = acc0;
                dst_p[r1] = acc1;
                dst_p[r2] = acc2;
                dst_p[r3] = acc3;
            }
        } else {
            for (int64_t r = r0; r < r0 + 4 && r < d_out; ++r) {
                const float sc = __shfl_sync(sub_mask, (slice_in_g == 0) ? __half2float(((const half *) (s_exp + (size_t) r * s_nb1))[g]) : 0.0f, grp_leader);
                uint32_t wa[SLICE_WORDS];
                uint32_t prev_a;
                if constexpr (SLICE_WORDS == 4) {
                    const uint4 wv = ((const uint4 *) (p_exp + (size_t) r * p_nb1))[sub_lane];
                    wa[0] = wv.x; wa[1] = wv.y; wa[2] = wv.z; wa[3] = wv.w;
                    prev_a = __shfl_up_sync(sub_mask, wv.w, 1);
                } else {
                    const uint2 wv = ((const uint2 *) (p_exp + (size_t) r * p_nb1))[sub_lane];
                    wa[0] = wv.x; wa[1] = wv.y;
                    prev_a = __shfl_up_sync(sub_mask, wv.y, 1);
                }
                uint32_t st = (slice_in_g == 0)
                    ? (((uint32_t) ((const uint16_t *) (i_exp + (size_t) r * is_nb1))[g]) & 1023u)
                    : nqf_qtip_r2_state_from_prev_word(prev_a, 1023u);
                float gsum = 0.0f;
                #pragma unroll
                for (int wi = 0; wi < SLICE_WORDS; ++wi) {
                    uint32_t word = wa[wi];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float4 xv = x4[wi * 4 + q];
                        const uint32_t s0 = ((st << 2) | (word & 3u)) & 1023u; word >>= 2;
                        const uint32_t s1 = ((s0 << 2) | (word & 3u)) & 1023u; word >>= 2;
                        const uint32_t s2 = ((s1 << 2) | (word & 3u)) & 1023u; word >>= 2;
                        const uint32_t s3 = ((s2 << 2) | (word & 3u)) & 1023u; word >>= 2;
                        st = s3;
                        gsum = fmaf(xv.x, s_cb[s0], gsum);
                        gsum = fmaf(xv.y, s_cb[s1], gsum);
                        gsum = fmaf(xv.z, s_cb[s2], gsum);
                        gsum = fmaf(xv.w, s_cb[s3], gsum);
                    }
                }
                float acc = sc * gsum;
                if (csr_row_ptr != nullptr) {
                    const int64_t gr = (int64_t) e * d_out + r;
                    const int32_t p0 = csr_row_ptr[gr];
                    const int32_t p1 = csr_row_ptr[gr + 1];
                    for (int32_t p = p0 + sub_lane; p < p1; p += SUB_WARP) {
                        const int32_t c = csr_col_idx[p];
                        const float   v = csr_val_f16
                            ? __half2float(((const half *) csr_val)[p])
                            : ((const float *) csr_val)[p];
                        acc = fmaf(v, x_col[c], acc);
                    }
                }
                acc = warp_reduce_sum<SUB_WARP>(acc);
                if (sub_lane == 0) {
                    if (bias_e != nullptr) {
                        acc += bias_e[r];
                    }
                    dst_p[r] = acc;
                }
            }
        }
    }
    GGML_CUDA_PDL_TRIGGER();
}

template <int SUB_WARP, int SE_KIND>
static __device__ __forceinline__ void nqf_se_row2_val(
        const char   * __restrict__ se_exp,
        size_t                      se_nb1,
        const float4 * __restrict__ x4_col,
        int64_t                     d_in,
        int64_t                     d_out,
        int64_t                     r0,
        int                         sub_lane,
        float                     & out0,
        float                     & out1) {
    out0 = 0.0f;
    out1 = 0.0f;
    const bool has1 = (r0 + 1 < d_out);
    if constexpr (SE_KIND == NQF_SE_Q8_0) {
        constexpr int B_STEP = SUB_WARP >> 3;
        const int n_blk  = (int) (d_in / QK8_0);
        const int b_lane = sub_lane >> 3;
        const int j      = sub_lane & 7;
        const block_q8_0 * b0 = (const block_q8_0 *) (se_exp + (size_t) r0 * se_nb1);
        const block_q8_0 * b1 = has1 ? (const block_q8_0 *) (se_exp + (size_t) (r0 + 1) * se_nb1) : b0;
        float s0 = 0.0f, s1 = 0.0f;
        for (int b = b_lane; b < n_blk; b += B_STEP) {
            const float4 xv = x4_col[b * 8 + j];
            const block_q8_0 & blk0 = b0[b];
            s0 = fmaf(__half2float(blk0.d), nqf_q8_0_vec4_dot(blk0.qs + j * 4, xv), s0);
            if (has1) {
                const block_q8_0 & blk1 = b1[b];
                s1 = fmaf(__half2float(blk1.d), nqf_q8_0_vec4_dot(blk1.qs + j * 4, xv), s1);
            }
        }
        out0 = warp_reduce_sum<SUB_WARP>(s0);
        out1 = has1 ? warp_reduce_sum<SUB_WARP>(s1) : 0.0f;
    } else if constexpr (SE_KIND == NQF_SE_Q4_K) {
        const int n_blk = (int) (d_in / QK_K);
        const int n_w   = n_blk * 32;
        const block_q4_K * b0 = (const block_q4_K *) (se_exp + (size_t) r0 * se_nb1);
        const block_q4_K * b1 = has1 ? (const block_q4_K *) (se_exp + (size_t) (r0 + 1) * se_nb1) : b0;
        float s0 = 0.0f, s1 = 0.0f;
        for (int w = sub_lane; w < n_w; w += SUB_WARP) {
            const int b  = w >> 5;
            const int wb = w & 31;
            const int il = wb >> 3;
            const int ir = wb & 7;
            const float4 xlo = x4_col[b * 64 + il * 16 + ir];
            const float4 xhi = x4_col[b * 64 + il * 16 + 8 + ir];
            const float sxlo = (xlo.x + xlo.y) + (xlo.z + xlo.w);
            const float sxhi = (xhi.x + xhi.y) + (xhi.z + xhi.w);
            auto dot_q4k = [&](const block_q4_K & blk) -> float {
                const float dall = __half2float(__low2half(blk.dm));
                const float dmin = __half2float(__high2half(blk.dm));
                uint8_t sc0, m0, sc1, m1;
                nqf_get_scale_min_k4(2 * il + 0, blk.scales, sc0, m0);
                nqf_get_scale_min_k4(2 * il + 1, blk.scales, sc1, m1);
                const uint32_t qw = ((const uint32_t *) (blk.qs + 32 * il))[ir];
                const float qlo =
                    fmaf((float) ((qw >> 24) & 0xFu), xlo.w,
                    fmaf((float) ((qw >> 16) & 0xFu), xlo.z,
                    fmaf((float) ((qw >>  8) & 0xFu), xlo.y,
                         (float) ( qw        & 0xFu) * xlo.x)));
                const float qhi =
                    fmaf((float) ((qw >> 28) & 0xFu), xhi.w,
                    fmaf((float) ((qw >> 20) & 0xFu), xhi.z,
                    fmaf((float) ((qw >> 12) & 0xFu), xhi.y,
                         (float) ((qw >>  4) & 0xFu) * xhi.x)));
                return fmaf(dall * (float) sc0, qlo, -dmin * (float) m0 * sxlo) +
                       fmaf(dall * (float) sc1, qhi, -dmin * (float) m1 * sxhi);
            };
            s0 += dot_q4k(b0[b]);
            if (has1) {
                s1 += dot_q4k(b1[b]);
            }
        }
        out0 = warp_reduce_sum<SUB_WARP>(s0);
        out1 = has1 ? warp_reduce_sum<SUB_WARP>(s1) : 0.0f;
    } else {
        GGML_UNUSED_VARS(se_exp, se_nb1, x4_col, d_in, d_out, r0, sub_lane);
    }
}

template <int SUB_WARP, int SLICE_WORDS>
static __device__ __forceinline__ void nqf_qtip_r2_l10_row2_val(
        const char    * __restrict__ p_exp,
        size_t                       p_nb1,
        const char    * __restrict__ s_exp,
        size_t                       s_nb1,
        const char    * __restrict__ i_exp,
        size_t                       is_nb1,
        const float   * __restrict__ s_cb,
        const float   * __restrict__ x_col,
        const float4  * __restrict__ x4,
        const int32_t * __restrict__ csr_row_ptr,
        const int32_t * __restrict__ csr_col_idx,
        const char    * __restrict__ csr_val,
        bool                         csr_val_f16,
        const float   * __restrict__ bias_e,
        int64_t                      e,
        int64_t                      d_out,
        int64_t                      r0,
        int64_t                      g,
        int32_t                      slice_in_g,
        int                          grp_leader,
        int                          sub_lane,
        float                      & out0,
        float                      & out1) {
    const bool    has1 = (r0 + 1 < d_out);
    const int64_t r1   = has1 ? (r0 + 1) : r0;
    const int     warp_lane = ((int) threadIdx.x) & (WARP_SIZE - 1);
    const ggml_cuda_thread_mask_t sub_mask = (SUB_WARP < WARP_SIZE)
        ? (((1u << SUB_WARP) - 1u) << (warp_lane & ~(SUB_WARP - 1)))
        : 0xFFFFFFFFu;

    const float sc0 = __shfl_sync(sub_mask, (slice_in_g == 0) ? __half2float(((const half *) (s_exp + (size_t) r0 * s_nb1))[g]) : 0.0f, grp_leader);
    const float sc1 = __shfl_sync(sub_mask, (slice_in_g == 0) ? __half2float(((const half *) (s_exp + (size_t) r1 * s_nb1))[g]) : 0.0f, grp_leader);

    uint32_t wa[SLICE_WORDS], wb[SLICE_WORDS];
    uint32_t prev_a, prev_b;
    if constexpr (SLICE_WORDS == 4) {
        const uint4 wv0 = ((const uint4 *) (p_exp + (size_t) r0 * p_nb1))[sub_lane];
        const uint4 wv1 = ((const uint4 *) (p_exp + (size_t) r1 * p_nb1))[sub_lane];
        wa[0] = wv0.x; wa[1] = wv0.y; wa[2] = wv0.z; wa[3] = wv0.w;
        wb[0] = wv1.x; wb[1] = wv1.y; wb[2] = wv1.z; wb[3] = wv1.w;
        prev_a = __shfl_up_sync(sub_mask, wv0.w, 1);
        prev_b = __shfl_up_sync(sub_mask, wv1.w, 1);
    } else {
        const uint2 wv0 = ((const uint2 *) (p_exp + (size_t) r0 * p_nb1))[sub_lane];
        const uint2 wv1 = ((const uint2 *) (p_exp + (size_t) r1 * p_nb1))[sub_lane];
        wa[0] = wv0.x; wa[1] = wv0.y;
        wb[0] = wv1.x; wb[1] = wv1.y;
        prev_a = __shfl_up_sync(sub_mask, wv0.y, 1);
        prev_b = __shfl_up_sync(sub_mask, wv1.y, 1);
    }

    uint32_t st_a = (slice_in_g == 0)
        ? (((uint32_t) ((const uint16_t *) (i_exp + (size_t) r0 * is_nb1))[g]) & 1023u)
        : nqf_qtip_r2_state_from_prev_word(prev_a, 1023u);
    uint32_t st_b = (slice_in_g == 0)
        ? (((uint32_t) ((const uint16_t *) (i_exp + (size_t) r1 * is_nb1))[g]) & 1023u)
        : nqf_qtip_r2_state_from_prev_word(prev_b, 1023u);

    float gsum0 = 0.0f, gsum1 = 0.0f;
    #pragma unroll
    for (int wi = 0; wi < SLICE_WORDS; ++wi) {
        uint32_t w_a = wa[wi];
        uint32_t w_b = wb[wi];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 xv = x4[wi * 4 + q];

            const uint32_t sa0 = ((st_a << 2) | (w_a & 3u)) & 1023u; w_a >>= 2;
            const uint32_t sb0 = ((st_b << 2) | (w_b & 3u)) & 1023u; w_b >>= 2;
            gsum0 = fmaf(xv.x, s_cb[sa0], gsum0);
            gsum1 = fmaf(xv.x, s_cb[sb0], gsum1);

            const uint32_t sa1 = ((sa0  << 2) | (w_a & 3u)) & 1023u; w_a >>= 2;
            const uint32_t sb1 = ((sb0  << 2) | (w_b & 3u)) & 1023u; w_b >>= 2;
            gsum0 = fmaf(xv.y, s_cb[sa1], gsum0);
            gsum1 = fmaf(xv.y, s_cb[sb1], gsum1);

            const uint32_t sa2 = ((sa1  << 2) | (w_a & 3u)) & 1023u; w_a >>= 2;
            const uint32_t sb2 = ((sb1  << 2) | (w_b & 3u)) & 1023u; w_b >>= 2;
            gsum0 = fmaf(xv.z, s_cb[sa2], gsum0);
            gsum1 = fmaf(xv.z, s_cb[sb2], gsum1);

            const uint32_t sa3 = ((sa2  << 2) | (w_a & 3u)) & 1023u; w_a >>= 2;
            const uint32_t sb3 = ((sb2  << 2) | (w_b & 3u)) & 1023u; w_b >>= 2;
            st_a = sa3; st_b = sb3;
            gsum0 = fmaf(xv.w, s_cb[sa3], gsum0);
            gsum1 = fmaf(xv.w, s_cb[sb3], gsum1);
        }
    }

    float acc0 = sc0 * gsum0;
    float acc1 = sc1 * gsum1;

    if (csr_row_ptr != nullptr) {
        {
            const int64_t gr = (int64_t) e * d_out + r0;
            const int32_t p0 = csr_row_ptr[gr];
            const int32_t p1 = csr_row_ptr[gr + 1];
            for (int32_t p = p0 + sub_lane; p < p1; p += SUB_WARP) {
                const int32_t c = csr_col_idx[p];
                const float   v = csr_val_f16
                    ? __half2float(((const half *) csr_val)[p])
                    : ((const float *) csr_val)[p];
                acc0 = fmaf(v, x_col[c], acc0);
            }
        }
        if (has1) {
            const int64_t gr = (int64_t) e * d_out + r1;
            const int32_t p0 = csr_row_ptr[gr];
            const int32_t p1 = csr_row_ptr[gr + 1];
            for (int32_t p = p0 + sub_lane; p < p1; p += SUB_WARP) {
                const int32_t c = csr_col_idx[p];
                const float   v = csr_val_f16
                    ? __half2float(((const half *) csr_val)[p])
                    : ((const float *) csr_val)[p];
                acc1 = fmaf(v, x_col[c], acc1);
            }
        }
    }

    acc0 = warp_reduce_sum<SUB_WARP>(acc0);
    acc1 = has1 ? warp_reduce_sum<SUB_WARP>(acc1) : 0.0f;
    if (sub_lane == 0 && bias_e != nullptr) {
        acc0 += bias_e[r0];
        if (has1) {
            acc1 += bias_e[r1];
        }
    }
    out0 = acc0;
    out1 = acc1;
}

static __device__ __forceinline__ int nqf_get_int_b2(const void * p, int i32) {
    const uint16_t * p16 = (const uint16_t *) p;
    return ((int) p16[2 * i32 + 0]) | (((int) p16[2 * i32 + 1]) << 16);
}

static __device__ __forceinline__ int nqf_pack_i8x4(float a, float b, float c, float d, float id) {
    const int q0 = __float2int_rn(a * id) & 0xFF;
    const int q1 = __float2int_rn(b * id) & 0xFF;
    const int q2 = __float2int_rn(c * id) & 0xFF;
    const int q3 = __float2int_rn(d * id) & 0xFF;
    return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
}

template <int BLOCK_THREADS>
static __device__ __forceinline__ void nqf_quantize_x_q8_0_lds(
        const float4 * __restrict__ x4_col,
        int          * __restrict__ s_xq,
        float        * __restrict__ s_xd,
        int                         n_blk,
        int                         tid) {
    const int grp = tid >> 2;
    const int sub = tid & 3;
    const ggml_cuda_thread_mask_t q_mask = (ggml_cuda_thread_mask_t) (0xFu << ((tid & (WARP_SIZE - 1)) & ~3));
    for (int b = grp; b < n_blk; b += (BLOCK_THREADS >> 2)) {
        const int idx0 = b * 8 + sub * 2;
        const float4 xv0 = x4_col[idx0 + 0];
        const float4 xv1 = x4_col[idx0 + 1];
        float amax = fmaxf(fmaxf(fabsf(xv0.x), fabsf(xv0.y)), fmaxf(fabsf(xv0.z), fabsf(xv0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(xv1.x), fabsf(xv1.y)), fmaxf(fabsf(xv1.z), fabsf(xv1.w))));
        amax = fmaxf(amax, __shfl_xor_sync(q_mask, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(q_mask, amax, 2));
        const float d  = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        s_xq[idx0 + 0] = nqf_pack_i8x4(xv0.x, xv0.y, xv0.z, xv0.w, id);
        s_xq[idx0 + 1] = nqf_pack_i8x4(xv1.x, xv1.y, xv1.z, xv1.w, id);
        if (sub == 0) {
            s_xd[b] = d;
        }
    }
    __syncthreads();
}

// Fused MoE QTIP(up) + QTIP(gate) + SwiGLU(gate, up) kernel (L==10, R==2, ungrouped small-batch).
// 2 output rows per subwarp looped (#pragma unroll 1) -> 256 blocks (4 blocks/CU), half the
// codebook LDS loads, DP4A Q8_0 SE fast path, and zero VGPR spill.
template <int SUB_WARP, int SLICE_WORDS, int SE_KIND>
static __global__ void nqf_qtip_mul_mat_id_r2_gate_up_swiglu_l10_kernel(
        const char *  __restrict__ up_packed,
        const char *  __restrict__ up_scales,
        const char *  __restrict__ up_init,
        const float * __restrict__ up_cb,
        size_t                     up_p_nb1,  size_t up_p_nb2,
        size_t                     up_s_nb1,  size_t up_s_nb2,
        size_t                     up_is_nb1, size_t up_is_nb2,
        const int32_t * __restrict__ up_csr_rp,
        const int32_t * __restrict__ up_csr_ci,
        const char    * __restrict__ up_csr_val,
        bool                         up_csr_f16,
        const char    * __restrict__ up_bias, size_t up_bias_nb1,
        const int32_t * __restrict__ up_se_ids, int32_t up_n_se,
        const char    * __restrict__ up_se_w, size_t up_se_nb1, size_t up_se_nb2,
        const char *  __restrict__ gt_packed,
        const char *  __restrict__ gt_scales,
        const char *  __restrict__ gt_init,
        const float * __restrict__ gt_cb,
        size_t                     gt_p_nb1,  size_t gt_p_nb2,
        size_t                     gt_s_nb1,  size_t gt_s_nb2,
        size_t                     gt_is_nb1, size_t gt_is_nb2,
        const int32_t * __restrict__ gt_csr_rp,
        const int32_t * __restrict__ gt_csr_ci,
        const char    * __restrict__ gt_csr_val,
        bool                         gt_csr_f16,
        const char    * __restrict__ gt_bias, size_t gt_bias_nb1,
        const int32_t * __restrict__ gt_se_ids, int32_t gt_n_se,
        const char    * __restrict__ gt_se_w, size_t gt_se_nb1, size_t gt_se_nb2,
        const char *  __restrict__ x,
        const char *  __restrict__ ids,
        char *        __restrict__ dst,
        int64_t                    d_in,
        int64_t                    d_out,
        int64_t                    n_used,
        int64_t                    n_x,
        int64_t                    n_expert,
        int32_t                    slices_shift,
        size_t                     x_nb1,   size_t x_nb2,
        size_t                     ids_nb0, size_t ids_nb1,
        size_t                     dst_nb1, size_t dst_nb2,
        const char *  __restrict__ up_add,  size_t up_add_nb1, size_t up_add_nb2,
        const char *  __restrict__ gt_add,  size_t gt_add_nb1, size_t gt_add_nb2) {
    constexpr int BLOCK_THREADS    = 128;
    constexpr int SUBWARPS_PER_B   = BLOCK_THREADS / SUB_WARP;
    constexpr int ROWS_PER_SUBWARP = 2;
    constexpr int ROWS_PER_BLOCK   = SUBWARPS_PER_B * ROWS_PER_SUBWARP;

    const int64_t pair     = (int64_t) blockIdx.y;
    const int64_t s        = pair % n_used;
    const int64_t t        = pair / n_used;
    const int32_t e        = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
    const int     tid      = (int) threadIdx.x;
    const int     sub_id   = tid / SUB_WARP;
    const int     sub_lane = tid & (SUB_WARP - 1);
    const int64_t r_base   = (int64_t) blockIdx.x * ROWS_PER_BLOCK + (int64_t) sub_id * ROWS_PER_SUBWARP;
    float *       dst_p    = (float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2);

    if (e < 0 || e >= n_expert) {
        if (sub_lane == 0) {
            if (r_base < d_out) {
                const float ua = up_add ? ((const float *) (up_add + (size_t) s * up_add_nb1 + (size_t) t * up_add_nb2))[r_base] : 0.0f;
                const float ga = gt_add ? ((const float *) (gt_add + (size_t) s * gt_add_nb1 + (size_t) t * gt_add_nb2))[r_base] : 0.0f;
                dst_p[r_base] = (up_add || gt_add) ? ((ga / (1.0f + expf(-ga))) * ua) : 0.0f;
            }
            if (r_base + 1 < d_out) {
                const float ua = up_add ? ((const float *) (up_add + (size_t) s * up_add_nb1 + (size_t) t * up_add_nb2))[r_base + 1] : 0.0f;
                const float ga = gt_add ? ((const float *) (gt_add + (size_t) s * gt_add_nb1 + (size_t) t * gt_add_nb2))[r_base + 1] : 0.0f;
                dst_p[r_base + 1] = (up_add || gt_add) ? ((ga / (1.0f + expf(-ga))) * ua) : 0.0f;
            }
        }
        return;
    }

    const int64_t  ix1    = s % n_x;
    const float *  x_col  = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t * x_nb2);
    const float4 * x4_col = (const float4 *) x_col;
    extern __shared__ float smem[];

    int se_slot_up = -1;
    int se_slot_gt = -1;
    if constexpr (SE_KIND != NQF_SE_NONE) {
        for (int k = 0; k < up_n_se; ++k) {
            if (up_se_ids[k] == e) {
                se_slot_up = k;
                break;
            }
        }
        for (int k = 0; k < gt_n_se; ++k) {
            if (gt_se_ids[k] == e) {
                se_slot_gt = k;
                break;
            }
        }
        if constexpr (SE_KIND == NQF_SE_Q8_0) {
            if (se_slot_up >= 0 && se_slot_gt >= 0 && d_in <= 4096) {
                const int n_blk = (int) (d_in / QK8_0);
                int   * s_xq = (int *) smem;
                float * s_xd = (float *) (s_xq + (d_in >> 2));
                nqf_quantize_x_q8_0_lds<BLOCK_THREADS>(x4_col, s_xq, s_xd, n_blk, tid);
                if (r_base >= d_out) {
                    return;
                }
                constexpr int B_STEP = SUB_WARP >> 3;
                const int b_lane = sub_lane >> 3;
                const int j      = sub_lane & 7;
                const char * ue = up_se_w + (size_t) se_slot_up * up_se_nb2;
                const char * ge = gt_se_w + (size_t) se_slot_gt * gt_se_nb2;
                #pragma unroll 1
                for (int ri = 0; ri < 2; ++ri) {
                    const int64_t r = r_base + ri;
                    if (r >= d_out) break;
                    const block_q8_0 * ub = (const block_q8_0 *) (ue + (size_t) r * up_se_nb1);
                    const block_q8_0 * gb = (const block_q8_0 *) (ge + (size_t) r * gt_se_nb1);
                    float u0 = 0.0f, g0 = 0.0f;
                    for (int b = b_lane; b < n_blk; b += B_STEP) {
                        const int   xq4 = s_xq[b * 8 + j];
                        const float xd  = s_xd[b];
                        const block_q8_0 & bk_u = ub[b];
                        const block_q8_0 & bk_g = gb[b];
                        u0 = fmaf(__half2float(bk_u.d) * xd, (float) ggml_cuda_dp4a(nqf_get_int_b2(bk_u.qs, j), xq4, 0), u0);
                        g0 = fmaf(__half2float(bk_g.d) * xd, (float) ggml_cuda_dp4a(nqf_get_int_b2(bk_g.qs, j), xq4, 0), g0);
                    }
                    u0 = warp_reduce_sum<SUB_WARP>(u0);
                    g0 = warp_reduce_sum<SUB_WARP>(g0);
                    if (sub_lane == 0) {
                        dst_p[r] = (g0 / (1.0f + expf(-g0))) * u0;
                    }
                }
                return;
            }
        }
        if (se_slot_up >= 0 && se_slot_gt >= 0) {
            if (r_base >= d_out) {
                return;
            }
            float u0, u1, g0, g1;
            nqf_se_row2_val<SUB_WARP, SE_KIND>(up_se_w + (size_t) se_slot_up * up_se_nb2, up_se_nb1, x4_col, d_in, d_out, r_base, sub_lane, u0, u1);
            nqf_se_row2_val<SUB_WARP, SE_KIND>(gt_se_w + (size_t) se_slot_gt * gt_se_nb2, gt_se_nb1, x4_col, d_in, d_out, r_base, sub_lane, g0, g1);
            if (sub_lane == 0) {
                dst_p[r_base] = (g0 / (1.0f + expf(-g0))) * u0;
                if (r_base + 1 < d_out) {
                    dst_p[r_base + 1] = (g1 / (1.0f + expf(-g1))) * u1;
                }
            }
            return;
        }
    } else {
        GGML_UNUSED_VARS(up_se_ids, up_n_se, up_se_w, up_se_nb1, up_se_nb2,
                         gt_se_ids, gt_n_se, gt_se_w, gt_se_nb1, gt_se_nb2, x4_col);
    }

    float * s_cb_up = smem;
    float * s_cb_gt = smem + 1024;

    if (se_slot_up < 0) {
        if ((((uintptr_t) up_cb) & 15) == 0) {
            const float4 * cb4 = (const float4 *) up_cb;
            float4 *       sc4 = (float4 *) s_cb_up;
            for (int i = tid; i < 256; i += BLOCK_THREADS) {
                sc4[i] = cb4[i];
            }
        } else {
            for (int i = tid; i < 1024; i += BLOCK_THREADS) {
                s_cb_up[i] = up_cb[i];
            }
        }
    }
    if (se_slot_gt < 0) {
        if ((((uintptr_t) gt_cb) & 15) == 0) {
            const float4 * cb4 = (const float4 *) gt_cb;
            float4 *       sc4 = (float4 *) s_cb_gt;
            for (int i = tid; i < 256; i += BLOCK_THREADS) {
                sc4[i] = cb4[i];
            }
        } else {
            for (int i = tid; i < 1024; i += BLOCK_THREADS) {
                s_cb_gt[i] = gt_cb[i];
            }
        }
    }
    __syncthreads();

    if (r_base >= d_out) {
        return;
    }

    const int32_t slices_mask = (1 << slices_shift) - 1;
    const int64_t g           = (int64_t) (sub_lane >> slices_shift);
    const int32_t slice_in_g  = sub_lane & slices_mask;
    const int     warp_lane   = tid & (WARP_SIZE - 1);
    const int     grp_leader  = warp_lane & ~slices_mask;
    const ggml_cuda_thread_mask_t sub_mask   = (SUB_WARP < WARP_SIZE)
        ? (((1u << SUB_WARP) - 1u) << (warp_lane & ~(SUB_WARP - 1)))
        : 0xFFFFFFFFu;
    const float4 * x4         = (const float4 *) (x_col + (int64_t) sub_lane * (SLICE_WORDS * 16));

    if (se_slot_up < 0 && se_slot_gt < 0) {
        const char * up_p_e = up_packed + (size_t) e * up_p_nb2;
        const char * up_s_e = up_scales + (size_t) e * up_s_nb2;
        const char * up_i_e = up_init   + (size_t) e * up_is_nb2;
        const char * gt_p_e = gt_packed + (size_t) e * gt_p_nb2;
        const char * gt_s_e = gt_scales + (size_t) e * gt_s_nb2;
        const char * gt_i_e = gt_init   + (size_t) e * gt_is_nb2;

        #pragma unroll 1
        for (int ri = 0; ri < 2; ++ri) {
            const int64_t r0 = r_base + ri;
            if (r0 >= d_out) break;

            const float sc_u = __shfl_sync(sub_mask, (slice_in_g == 0) ? __half2float(((const half *) (up_s_e + (size_t) r0 * up_s_nb1))[g]) : 0.0f, grp_leader);
            const float sc_g = __shfl_sync(sub_mask, (slice_in_g == 0) ? __half2float(((const half *) (gt_s_e + (size_t) r0 * gt_s_nb1))[g]) : 0.0f, grp_leader);

            uint32_t wu[SLICE_WORDS], wg[SLICE_WORDS];
            uint32_t prev_u, prev_g;
            if constexpr (SLICE_WORDS == 4) {
                const uint4 vu = ((const uint4 *) (up_p_e + (size_t) r0 * up_p_nb1))[sub_lane];
                const uint4 vg = ((const uint4 *) (gt_p_e + (size_t) r0 * gt_p_nb1))[sub_lane];
                wu[0] = vu.x; wu[1] = vu.y; wu[2] = vu.z; wu[3] = vu.w;
                wg[0] = vg.x; wg[1] = vg.y; wg[2] = vg.z; wg[3] = vg.w;
                prev_u = __shfl_up_sync(sub_mask, vu.w, 1);
                prev_g = __shfl_up_sync(sub_mask, vg.w, 1);
            } else {
                const uint2 vu = ((const uint2 *) (up_p_e + (size_t) r0 * up_p_nb1))[sub_lane];
                const uint2 vg = ((const uint2 *) (gt_p_e + (size_t) r0 * gt_p_nb1))[sub_lane];
                wu[0] = vu.x; wu[1] = vu.y;
                wg[0] = vg.x; wg[1] = vg.y;
                prev_u = __shfl_up_sync(sub_mask, vu.y, 1);
                prev_g = __shfl_up_sync(sub_mask, vg.y, 1);
            }

            uint32_t st_u = (slice_in_g == 0)
                ? (((uint32_t) ((const uint16_t *) (up_i_e + (size_t) r0 * up_is_nb1))[g]) & 1023u)
                : nqf_qtip_r2_state_from_prev_word(prev_u, 1023u);
            uint32_t st_g = (slice_in_g == 0)
                ? (((uint32_t) ((const uint16_t *) (gt_i_e + (size_t) r0 * gt_is_nb1))[g]) & 1023u)
                : nqf_qtip_r2_state_from_prev_word(prev_g, 1023u);

            float su = 0.0f, sg = 0.0f;
            #pragma unroll 1
            for (int wi = 0; wi < SLICE_WORDS; ++wi) {
                uint32_t au = wu[wi];
                uint32_t ag = wg[wi];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 xv = x4[wi * 4 + q];

                    const uint32_t u_0 = ((st_u << 2) | (au & 3u)) & 1023u; au >>= 2;
                    const uint32_t g_0 = ((st_g << 2) | (ag & 3u)) & 1023u; ag >>= 2;
                    su = fmaf(xv.x, s_cb_up[u_0], su);
                    sg = fmaf(xv.x, s_cb_gt[g_0], sg);

                    const uint32_t u_1 = ((u_0  << 2) | (au & 3u)) & 1023u; au >>= 2;
                    const uint32_t g_1 = ((g_0  << 2) | (ag & 3u)) & 1023u; ag >>= 2;
                    su = fmaf(xv.y, s_cb_up[u_1], su);
                    sg = fmaf(xv.y, s_cb_gt[g_1], sg);

                    const uint32_t u_2 = ((u_1  << 2) | (au & 3u)) & 1023u; au >>= 2;
                    const uint32_t g_2 = ((g_1  << 2) | (ag & 3u)) & 1023u; ag >>= 2;
                    su = fmaf(xv.z, s_cb_up[u_2], su);
                    sg = fmaf(xv.z, s_cb_gt[g_2], sg);

                    const uint32_t u_3 = ((u_2  << 2) | (au & 3u)) & 1023u; au >>= 2;
                    const uint32_t g_3 = ((g_2  << 2) | (ag & 3u)) & 1023u; ag >>= 2;
                    st_u = u_3; st_g = g_3;
                    su = fmaf(xv.w, s_cb_up[u_3], su);
                    sg = fmaf(xv.w, s_cb_gt[g_3], sg);
                }
            }

            float u0 = sc_u * su;
            float g0 = sc_g * sg;

            const int64_t gr = (int64_t) e * d_out + r0;
            if (up_csr_rp != nullptr) {
                for (int32_t p = up_csr_rp[gr] + sub_lane; p < up_csr_rp[gr + 1]; p += SUB_WARP) {
                    const float v = up_csr_f16 ? __half2float(((const half *) up_csr_val)[p]) : ((const float *) up_csr_val)[p];
                    u0 = fmaf(v, x_col[up_csr_ci[p]], u0);
                }
            }
            if (gt_csr_rp != nullptr) {
                for (int32_t p = gt_csr_rp[gr] + sub_lane; p < gt_csr_rp[gr + 1]; p += SUB_WARP) {
                    const float v = gt_csr_f16 ? __half2float(((const half *) gt_csr_val)[p]) : ((const float *) gt_csr_val)[p];
                    g0 = fmaf(v, x_col[gt_csr_ci[p]], g0);
                }
            }

            u0 = warp_reduce_sum<SUB_WARP>(u0);
            g0 = warp_reduce_sum<SUB_WARP>(g0);
            if (sub_lane == 0) {
                if (up_bias != nullptr) {
                    u0 += ((const float *) (up_bias + (size_t) e * up_bias_nb1))[r0];
                }
                if (up_add != nullptr) {
                    u0 += ((const float *) (up_add + (size_t) s * up_add_nb1 + (size_t) t * up_add_nb2))[r0];
                }
                if (gt_bias != nullptr) {
                    g0 += ((const float *) (gt_bias + (size_t) e * gt_bias_nb1))[r0];
                }
                if (gt_add != nullptr) {
                    g0 += ((const float *) (gt_add + (size_t) s * gt_add_nb1 + (size_t) t * gt_add_nb2))[r0];
                }
                dst_p[r0] = (g0 / (1.0f + expf(-g0))) * u0;
            }
        }
        return;
    }

    // Rare mixed path (one of up/gate is SE, the other is QTIP)
    float u0 = 0.0f, u1 = 0.0f, g0 = 0.0f, g1 = 0.0f;
    if (se_slot_up >= 0) {
        nqf_se_row2_val<SUB_WARP, SE_KIND>(up_se_w + (size_t) se_slot_up * up_se_nb2, up_se_nb1, x4_col, d_in, d_out, r_base, sub_lane, u0, u1);
    } else {
        const float * up_b_e = (up_bias != nullptr) ? (const float *) (up_bias + (size_t) e * up_bias_nb1) : nullptr;
        nqf_qtip_r2_l10_row2_val<SUB_WARP, SLICE_WORDS>(
            up_packed + (size_t) e * up_p_nb2, up_p_nb1,
            up_scales + (size_t) e * up_s_nb2, up_s_nb1,
            up_init   + (size_t) e * up_is_nb2, up_is_nb1,
            s_cb_up, x_col, x4, up_csr_rp, up_csr_ci, up_csr_val, up_csr_f16, up_b_e,
            e, d_out, r_base, g, slice_in_g, grp_leader, sub_lane, u0, u1);
    }
    if (se_slot_gt >= 0) {
        nqf_se_row2_val<SUB_WARP, SE_KIND>(gt_se_w + (size_t) se_slot_gt * gt_se_nb2, gt_se_nb1, x4_col, d_in, d_out, r_base, sub_lane, g0, g1);
    } else {
        const float * gt_b_e = (gt_bias != nullptr) ? (const float *) (gt_bias + (size_t) e * gt_bias_nb1) : nullptr;
        nqf_qtip_r2_l10_row2_val<SUB_WARP, SLICE_WORDS>(
            gt_packed + (size_t) e * gt_p_nb2, gt_p_nb1,
            gt_scales + (size_t) e * gt_s_nb2, gt_s_nb1,
            gt_init   + (size_t) e * gt_is_nb2, gt_is_nb1,
            s_cb_gt, x_col, x4, gt_csr_rp, gt_csr_ci, gt_csr_val, gt_csr_f16, gt_b_e,
            e, d_out, r_base, g, slice_in_g, grp_leader, sub_lane, g0, g1);
    }
    if (sub_lane == 0) {
        if (se_slot_up < 0 && up_add != nullptr) {
            const float * ua = (const float *) (up_add + (size_t) s * up_add_nb1 + (size_t) t * up_add_nb2);
            u0 += ua[r_base];
            if (r_base + 1 < d_out) u1 += ua[r_base + 1];
        }
        if (se_slot_gt < 0 && gt_add != nullptr) {
            const float * ga = (const float *) (gt_add + (size_t) s * gt_add_nb1 + (size_t) t * gt_add_nb2);
            g0 += ga[r_base];
            if (r_base + 1 < d_out) g1 += ga[r_base + 1];
        }
        dst_p[r_base] = (g0 / (1.0f + expf(-g0))) * u0;
        if (r_base + 1 < d_out) {
            dst_p[r_base + 1] = (g1 / (1.0f + expf(-g1))) * u1;
        }
    }
}

// Fused MoE QTIP(down, n_used=1) * weights + affine_res_blend:
//   out[t, r] = (down[t, r] * weights[t] + hb[r]) * hs[r] + (res[t, r] + rb[r]) * rs[r]
// Early-exits without touching expert weights when weights[t] == 0.0f (skip-expert token).
// 2 rows/subwarp -> 256 blocks for d_out=2048 = 4 blocks/CU on RDNA4.
template <int SUB_WARP, int SLICE_WORDS, int SE_KIND>
static __global__ void nqf_qtip_mul_mat_id_r2_down_w_res_l10_kernel(
        const char *  __restrict__ packed_bits,
        const char *  __restrict__ scales,
        const char *  __restrict__ init_states,
        const float * __restrict__ codebook,
        const char *  __restrict__ x,
        const char *  __restrict__ ids,
        const char *  __restrict__ weights,
        const float * __restrict__ hb, bool hb_vec,
        const float * __restrict__ hs, bool hs_vec,
        const char *  __restrict__ res,
        const float * __restrict__ rb, bool rb_vec,
        const float * __restrict__ rs, bool rs_vec,
        char *        __restrict__ dst,
        int64_t                    d_in,
        int64_t                    d_out,
        int64_t                    n_expert,
        int32_t                    slices_shift,
        size_t                     p_nb1,   size_t p_nb2,
        size_t                     s_nb1,   size_t s_nb2,
        size_t                     is_nb1,  size_t is_nb2,
        size_t                     x_nb2,
        size_t                     ids_nb1,
        size_t                     w_nb2,
        size_t                     res_nb1,
        size_t                     dst_nb1,
        const int32_t * __restrict__ csr_row_ptr,
        const int32_t * __restrict__ csr_col_idx,
        const char    * __restrict__ csr_val,
        bool                         csr_val_f16,
        const char    * __restrict__ bias,
        size_t                       bias_nb1,
        const int32_t * __restrict__ se_ids,
        int32_t                      n_se,
        const char    * __restrict__ se_weights,
        size_t                       se_nb1,
        size_t                       se_nb2) {
    constexpr int BLOCK_THREADS    = 128;
    constexpr int SUBWARPS_PER_B   = BLOCK_THREADS / SUB_WARP;
    constexpr int ROWS_PER_SUBWARP = 2;
    constexpr int ROWS_PER_BLOCK   = SUBWARPS_PER_B * ROWS_PER_SUBWARP;

    const int64_t t        = (int64_t) blockIdx.y;
    const int     tid      = (int) threadIdx.x;
    const int     sub_id   = tid / SUB_WARP;
    const int     sub_lane = tid & (SUB_WARP - 1);
    const int64_t r0       = (int64_t) blockIdx.x * ROWS_PER_BLOCK + (int64_t) sub_id * ROWS_PER_SUBWARP;
    const bool    has0     = (r0 < d_out);
    const bool    has1     = (r0 + 1 < d_out);
    const int64_t r1       = has1 ? (r0 + 1) : r0;
    const float * res_p = (const float *) (res + (size_t) t * res_nb1);
    float *       dst_p = (float *)       (dst + (size_t) t * dst_nb1);
    const float   w_tok = *(const float *) (weights + (size_t) t * w_nb2);
    const int32_t e     = *(const int32_t *) (ids + (size_t) t * ids_nb1);

    auto write_blended = [&](float h0, float h1) {
        if (!has0) return;
        const float hb0 = hb ? (hb_vec ? hb[r0] : hb[0]) : 0.0f;
        const float hs0 = hs_vec ? hs[r0] : hs[0];
        const float rb0 = rb_vec ? rb[r0] : rb[0];
        const float rs0 = rs_vec ? rs[r0] : rs[0];
        dst_p[r0] = fmaf(h0 + hb0, hs0, (res_p[r0] + rb0) * rs0);
        if (has1) {
            const float hb1 = hb ? (hb_vec ? hb[r1] : hb[0]) : 0.0f;
            const float hs1 = hs_vec ? hs[r1] : hs[0];
            const float rb1 = rb_vec ? rb[r1] : rb[0];
            const float rs1 = rs_vec ? rs[r1] : rs[0];
            dst_p[r1] = fmaf(h1 + hb1, hs1, (res_p[r1] + rb1) * rs1);
        }
    };

    // Skip-expert or invalid expert: zero expert weight traffic!
    if (w_tok == 0.0f || e < 0 || e >= n_expert) {
        if (sub_lane == 0) {
            write_blended(0.0f, 0.0f);
        }
        return;
    }

    const float *  x_col  = (const float *) (x + (size_t) t * x_nb2);
    const float4 * x4_col = (const float4 *) x_col;
    extern __shared__ float smem[];

    if constexpr (SE_KIND != NQF_SE_NONE) {
        int se_slot = -1;
        for (int k = 0; k < n_se; ++k) {
            if (se_ids[k] == e) {
                se_slot = k;
                break;
            }
        }
        if (se_slot >= 0) {
            if constexpr (SE_KIND == NQF_SE_Q8_0) {
                if (d_in <= 4096) {
                    const int n_blk = (int) (d_in / QK8_0);
                    int   * s_xq = (int *) smem;
                    float * s_xd = (float *) (s_xq + (d_in >> 2));
                    nqf_quantize_x_q8_0_lds<BLOCK_THREADS>(x4_col, s_xq, s_xd, n_blk, tid);
                    if (!has0) {
                        return;
                    }
                    constexpr int B_STEP = SUB_WARP >> 3;
                    const int b_lane = sub_lane >> 3;
                    const int j      = sub_lane & 7;
                    const char * se_e = se_weights + (size_t) se_slot * se_nb2;
                    const block_q8_0 * b0 = (const block_q8_0 *) (se_e + (size_t) r0 * se_nb1);
                    const block_q8_0 * b1 = has1 ? (const block_q8_0 *) (se_e + (size_t) r1 * se_nb1) : b0;
                    float acc0 = 0.0f, acc1 = 0.0f;
                    for (int b = b_lane; b < n_blk; b += B_STEP) {
                        const int   xq4 = s_xq[b * 8 + j];
                        const float xd  = s_xd[b];
                        const block_q8_0 & bk0 = b0[b];
                        acc0 = fmaf(__half2float(bk0.d) * xd, (float) ggml_cuda_dp4a(nqf_get_int_b2(bk0.qs, j), xq4, 0), acc0);
                        if (has1) {
                            const block_q8_0 & bk1 = b1[b];
                            acc1 = fmaf(__half2float(bk1.d) * xd, (float) ggml_cuda_dp4a(nqf_get_int_b2(bk1.qs, j), xq4, 0), acc1);
                        }
                    }
                    acc0 = warp_reduce_sum<SUB_WARP>(acc0);
                    if (has1) acc1 = warp_reduce_sum<SUB_WARP>(acc1);
                    if (sub_lane == 0) {
                        write_blended(acc0 * w_tok, acc1 * w_tok);
                    }
                    return;
                }
            }
            if (!has0) {
                return;
            }
            float acc0, acc1;
            nqf_se_row2_val<SUB_WARP, SE_KIND>(
                se_weights + (size_t) se_slot * se_nb2, se_nb1,
                x4_col, d_in, d_out, r0, sub_lane, acc0, acc1);
            if (sub_lane == 0) {
                write_blended(acc0 * w_tok, acc1 * w_tok);
            }
            return;
        }
    } else {
        GGML_UNUSED_VARS(se_ids, n_se, se_weights, se_nb1, se_nb2, x4_col);
    }

    float * s_cb = smem;
    if ((((uintptr_t) codebook) & 15) == 0) {
        const float4 * cb4 = (const float4 *) codebook;
        float4 *       sc4 = (float4 *) s_cb;
        for (int i = tid; i < 256; i += BLOCK_THREADS) {
            sc4[i] = cb4[i];
        }
    } else {
        for (int i = tid; i < 1024; i += BLOCK_THREADS) {
            s_cb[i] = codebook[i];
        }
    }
    __syncthreads();
    if (!has0) {
        return;
    }

    const int32_t slices_mask = (1 << slices_shift) - 1;
    const int64_t g           = (int64_t) (sub_lane >> slices_shift);
    const int32_t slice_in_g  = sub_lane & slices_mask;
    const int     warp_lane   = tid & (WARP_SIZE - 1);
    const int     grp_leader  = warp_lane & ~slices_mask;
    const float4 * x4         = (const float4 *) (x_col + (int64_t) sub_lane * (SLICE_WORDS * 16));
    const float *  bias_e     = (bias != nullptr) ? (const float *) (bias + (size_t) e * bias_nb1) : nullptr;

    float acc0, acc1;
    nqf_qtip_r2_l10_row2_val<SUB_WARP, SLICE_WORDS>(
        packed_bits + (size_t) e * p_nb2, p_nb1,
        scales      + (size_t) e * s_nb2, s_nb1,
        init_states + (size_t) e * is_nb2, is_nb1,
        s_cb, x_col, x4, csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_e,
        e, d_out, r0, g, slice_in_g, grp_leader, sub_lane, acc0, acc1);
    if (sub_lane == 0) {
        write_blended(acc0 * w_tok, acc1 * w_tok);
    }
}

// ============================================================================
// QTIP R == 4 Coalesced MoE Decode + 2-Launch Fusion Kernels (L <= 12)
// ============================================================================

template <int SUB_WARP, int SE_KIND, bool USE_SX>
static __global__ void nqf_qtip_mul_mat_id_r4_kernel(
        const char *  __restrict__ packed_bits,
        const char *  __restrict__ scales,
        const char *  __restrict__ init_states,
        const float * __restrict__ codebook,
        const char *  __restrict__ x,
        const char *  __restrict__ ids,
        char *        __restrict__ dst,
        int64_t                    d_in,
        int64_t                    d_out,
        int64_t                    n_used,
        int64_t                    n_x,
        int64_t                    n_expert,
        int32_t                    L,
        int32_t                    group_size,
        int32_t                    slices_shift,
        size_t                     p_nb1,
        size_t                     p_nb2,
        size_t                     s_nb1,
        size_t                     s_nb2,
        size_t                     is_nb1,
        size_t                     is_nb2,
        size_t                     x_nb1,
        size_t                     x_nb2,
        size_t                     ids_nb0,
        size_t                     ids_nb1,
        size_t                     dst_nb1,
        size_t                     dst_nb2,
        const int32_t * __restrict__ csr_row_ptr,
        const int32_t * __restrict__ csr_col_idx,
        const char    * __restrict__ csr_val,
        bool                         csr_val_f16,
        const char    * __restrict__ bias,
        size_t                       bias_nb1,
        const int32_t * __restrict__ se_ids,
        int32_t                      n_se,
        const char    * __restrict__ se_weights,
        size_t                       se_nb1,
        size_t                       se_nb2) {
    constexpr int BLOCK_THREADS    = 128;
    constexpr int SUBWARPS_PER_B   = BLOCK_THREADS / SUB_WARP;
    constexpr int ROWS_PER_SUBWARP = 2;
    constexpr int ROWS_PER_BLOCK   = SUBWARPS_PER_B * ROWS_PER_SUBWARP;

    const int64_t pair     = (int64_t) blockIdx.y;
    const int64_t s        = pair % n_used;
    const int64_t t        = pair / n_used;
    const int32_t e        = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
    const int     tid      = (int) threadIdx.x;
    const int     sub_id   = tid / SUB_WARP;
    const int     sub_lane = tid & (SUB_WARP - 1);
    const int64_t r0       = (int64_t) blockIdx.x * ROWS_PER_BLOCK + (int64_t) sub_id * ROWS_PER_SUBWARP;
    const bool    has0     = (r0 < d_out);
    const bool    has1     = (r0 + 1 < d_out);
    const int64_t r1       = has1 ? (r0 + 1) : r0;
    float *       dst_p    = (float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2);

    if (e < 0 || e >= n_expert) {
        if (sub_lane == 0) {
            if (has0) dst_p[r0] = 0.0f;
            if (has1) dst_p[r1] = 0.0f;
        }
        return;
    }

    const int64_t  ix1    = s % n_x;
    const float *  x_col  = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t * x_nb2);
    const float4 * x4_col = (const float4 *) x_col;
    extern __shared__ float smem[];

    if constexpr (SE_KIND != NQF_SE_NONE) {
        int se_slot = -1;
        for (int k = 0; k < n_se; ++k) {
            if (se_ids[k] == e) {
                se_slot = k;
                break;
            }
        }
        if (se_slot >= 0) {
            if constexpr (SE_KIND == NQF_SE_Q8_0) {
                if (d_in <= 4096) {
                    const int n_blk = (int) (d_in / QK8_0);
                    int   * s_xq = (int *) smem;
                    float * s_xd = (float *) (s_xq + (d_in >> 2));
                    nqf_quantize_x_q8_0_lds<BLOCK_THREADS>(x4_col, s_xq, s_xd, n_blk, tid);
                    if (!has0) {
                        return;
                    }
                    constexpr int B_STEP = SUB_WARP >> 3;
                    const int b_lane = sub_lane >> 3;
                    const int j      = sub_lane & 7;
                    const char * se_e = se_weights + (size_t) se_slot * se_nb2;
                    const block_q8_0 * b0 = (const block_q8_0 *) (se_e + (size_t) r0 * se_nb1);
                    const block_q8_0 * b1 = (const block_q8_0 *) (se_e + (size_t) r1 * se_nb1);
                    float acc0 = 0.0f, acc1 = 0.0f;
                    for (int b = b_lane; b < n_blk; b += B_STEP) {
                        const int   xq4 = s_xq[b * 8 + j];
                        const float xd  = s_xd[b];
                        const block_q8_0 & bk0 = b0[b];
                        acc0 = fmaf(__half2float(bk0.d) * xd, (float) ggml_cuda_dp4a(nqf_get_int_b2(bk0.qs, j), xq4, 0), acc0);
                        if (has1) {
                            const block_q8_0 & bk1 = b1[b];
                            acc1 = fmaf(__half2float(bk1.d) * xd, (float) ggml_cuda_dp4a(nqf_get_int_b2(bk1.qs, j), xq4, 0), acc1);
                        }
                    }
                    acc0 = warp_reduce_sum<SUB_WARP>(acc0);
                    if (has1) acc1 = warp_reduce_sum<SUB_WARP>(acc1);
                    if (sub_lane == 0) {
                        dst_p[r0] = acc0;
                        if (has1) dst_p[r1] = acc1;
                    }
                    return;
                }
            }
            if (!has0) {
                return;
            }
            float y0, y1;
            nqf_se_row2_val<SUB_WARP, SE_KIND>(
                se_weights + (size_t) se_slot * se_nb2, se_nb1,
                x4_col, d_in, d_out, r0, sub_lane, y0, y1);
            if (sub_lane == 0) {
                dst_p[r0] = y0;
                if (has1) dst_p[r1] = y1;
            }
            return;
        }
    } else {
        GGML_UNUSED_VARS(se_ids, n_se, se_weights, se_nb1, se_nb2, x4_col);
    }

    const int cb_size = 1 << L;
    float *   s_cb    = smem;
    float *   s_x     = smem + cb_size;

    if ((((uintptr_t) codebook) & 15) == 0 && (cb_size & 3) == 0) {
        const float4 * cb4 = (const float4 *) codebook;
        float4 *       sc4 = (float4 *) s_cb;
        for (int i = tid; i < (cb_size >> 2); i += BLOCK_THREADS) {
            sc4[i] = cb4[i];
        }
    } else {
        for (int i = tid; i < cb_size; i += BLOCK_THREADS) {
            s_cb[i] = codebook[i];
        }
    }
    if constexpr (USE_SX) {
        if ((((uintptr_t) x_col) & 15) == 0 && (d_in & 3) == 0) {
            const float4 * x4_in = (const float4 *) x_col;
            float4 *       sx4   = (float4 *) s_x;
            for (int64_t i = (int64_t) tid; i < (d_in >> 2); i += BLOCK_THREADS) {
                sx4[i] = x4_in[i];
            }
        } else {
            for (int64_t i = (int64_t) tid; i < d_in; i += BLOCK_THREADS) {
                s_x[i] = x_col[i];
            }
        }
    }
    __syncthreads();

    if (!has0) {
        return;
    }

    const float *  x_src           = USE_SX ? s_x : x_col;
    const int64_t  n_groups        = d_in / group_size;
    const int32_t  words_per_group = group_size >> 3;
    const int32_t  slices_mask     = (1 << slices_shift) - 1;
    const int32_t  slice_words     = words_per_group >> slices_shift;
    const int64_t  n_slices        = n_groups << slices_shift;
    const uint32_t state_mask      = (uint32_t) (cb_size - 1);
    const char *   p_exp           = packed_bits + (size_t) e * p_nb2;
    const char *   s_exp           = scales      + (size_t) e * s_nb2;
    const char *   i_exp           = init_states + (size_t) e * is_nb2;
    const float *  bias_e          = (bias != nullptr) ? (const float *) (bias + (size_t) e * bias_nb1) : nullptr;

    const uint32_t * p_u32_0 = (const uint32_t *) (p_exp + (size_t) r0 * p_nb1);
    const half     * s_row_0 = (const half     *) (s_exp + (size_t) r0 * s_nb1);
    const uint16_t * i_row_0 = (const uint16_t *) (i_exp + (size_t) r0 * is_nb1);

    const uint32_t * p_u32_1 = (const uint32_t *) (p_exp + (size_t) r1 * p_nb1);
    const half     * s_row_1 = (const half     *) (s_exp + (size_t) r1 * s_nb1);
    const uint16_t * i_row_1 = (const uint16_t *) (i_exp + (size_t) r1 * is_nb1);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int64_t sl = sub_lane; sl < n_slices; sl += SUB_WARP) {
        const int64_t    g   = sl >> slices_shift;
        const int32_t    w0  = (int32_t) (sl & (int64_t) slices_mask) * slice_words;
        const float      sc0 = __half2float(s_row_0[g]);
        const float      sc1 = __half2float(s_row_1[g]);
        const uint32_t * pg0 = p_u32_0 + g * (int64_t) words_per_group;
        const uint32_t * pg1 = p_u32_1 + g * (int64_t) words_per_group;
        uint32_t         st_a = (w0 == 0)
            ? (((uint32_t) i_row_0[g]) & state_mask)
            : nqf_qtip_r4_state_from_prev_word(pg0[w0 - 1], state_mask);
        uint32_t         st_b = (w0 == 0)
            ? (((uint32_t) i_row_1[g]) & state_mask)
            : nqf_qtip_r4_state_from_prev_word(pg1[w0 - 1], state_mask);
        const uint32_t * ps0 = pg0 + w0;
        const uint32_t * ps1 = pg1 + w0;
        const float4 *   x4  = (const float4 *) (x_src + g * (int64_t) group_size + (int64_t) w0 * 8);
        float gsum0 = 0.0f;
        float gsum1 = 0.0f;

        if ((slice_words & 3) == 0 && ((((uintptr_t) ps0) & 15) == 0) && ((((uintptr_t) ps1) & 15) == 0)) {
            const uint4 * pg4_0 = (const uint4 *) ps0;
            const uint4 * pg4_1 = (const uint4 *) ps1;
            const int32_t n4    = slice_words >> 2;
            for (int32_t v = 0; v < n4; ++v) {
                const uint4    wv0   = pg4_0[v];
                const uint4    wv1   = pg4_1[v];
                const uint32_t wa[4] = { wv0.x, wv0.y, wv0.z, wv0.w };
                const uint32_t wb[4] = { wv1.x, wv1.y, wv1.z, wv1.w };
                #pragma unroll 1
                for (int wi = 0; wi < 4; ++wi) {
                    uint32_t word_a = wa[wi];
                    uint32_t word_b = wb[wi];
                    const int32_t xbase = (v * 4 + wi) * 2;
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        const float4   xv  = x4[xbase + q];
                        const uint32_t sa0 = ((st_a << 4) | (word_a & 0xFu)) & state_mask; word_a >>= 4;
                        const uint32_t sb0 = ((st_b << 4) | (word_b & 0xFu)) & state_mask; word_b >>= 4;
                        gsum0 = fmaf(xv.x, s_cb[sa0], gsum0); gsum1 = fmaf(xv.x, s_cb[sb0], gsum1);

                        const uint32_t sa1 = ((sa0  << 4) | (word_a & 0xFu)) & state_mask; word_a >>= 4;
                        const uint32_t sb1 = ((sb0  << 4) | (word_b & 0xFu)) & state_mask; word_b >>= 4;
                        gsum0 = fmaf(xv.y, s_cb[sa1], gsum0); gsum1 = fmaf(xv.y, s_cb[sb1], gsum1);

                        const uint32_t sa2 = ((sa1  << 4) | (word_a & 0xFu)) & state_mask; word_a >>= 4;
                        const uint32_t sb2 = ((sb1  << 4) | (word_b & 0xFu)) & state_mask; word_b >>= 4;
                        gsum0 = fmaf(xv.z, s_cb[sa2], gsum0); gsum1 = fmaf(xv.z, s_cb[sb2], gsum1);

                        const uint32_t sa3 = ((sa2  << 4) | (word_a & 0xFu)) & state_mask; word_a >>= 4;
                        const uint32_t sb3 = ((sb2  << 4) | (word_b & 0xFu)) & state_mask; word_b >>= 4;
                        st_a = sa3; st_b = sb3;
                        gsum0 = fmaf(xv.w, s_cb[sa3], gsum0); gsum1 = fmaf(xv.w, s_cb[sb3], gsum1);
                    }
                }
            }
        } else if ((slice_words & 1) == 0 && ((((uintptr_t) ps0) & 7) == 0) && ((((uintptr_t) ps1) & 7) == 0)) {
            const uint2 * pg2_0 = (const uint2 *) ps0;
            const uint2 * pg2_1 = (const uint2 *) ps1;
            const int32_t n2    = slice_words >> 1;
            for (int32_t v = 0; v < n2; ++v) {
                const uint2    wv0   = pg2_0[v];
                const uint2    wv1   = pg2_1[v];
                const uint32_t wa[2] = { wv0.x, wv0.y };
                const uint32_t wb[2] = { wv1.x, wv1.y };
                #pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    uint32_t word_a = wa[wi];
                    uint32_t word_b = wb[wi];
                    const int32_t xbase = (v * 2 + wi) * 2;
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        const float4   xv  = x4[xbase + q];
                        const uint32_t sa0 = ((st_a << 4) | (word_a & 0xFu)) & state_mask; word_a >>= 4;
                        const uint32_t sb0 = ((st_b << 4) | (word_b & 0xFu)) & state_mask; word_b >>= 4;
                        gsum0 = fmaf(xv.x, s_cb[sa0], gsum0); gsum1 = fmaf(xv.x, s_cb[sb0], gsum1);

                        const uint32_t sa1 = ((sa0  << 4) | (word_a & 0xFu)) & state_mask; word_a >>= 4;
                        const uint32_t sb1 = ((sb0  << 4) | (word_b & 0xFu)) & state_mask; word_b >>= 4;
                        gsum0 = fmaf(xv.y, s_cb[sa1], gsum0); gsum1 = fmaf(xv.y, s_cb[sb1], gsum1);

                        const uint32_t sa2 = ((sa1  << 4) | (word_a & 0xFu)) & state_mask; word_a >>= 4;
                        const uint32_t sb2 = ((sb1  << 4) | (word_b & 0xFu)) & state_mask; word_b >>= 4;
                        gsum0 = fmaf(xv.z, s_cb[sa2], gsum0); gsum1 = fmaf(xv.z, s_cb[sb2], gsum1);

                        const uint32_t sa3 = ((sa2  << 4) | (word_a & 0xFu)) & state_mask; word_a >>= 4;
                        const uint32_t sb3 = ((sb2  << 4) | (word_b & 0xFu)) & state_mask; word_b >>= 4;
                        st_a = sa3; st_b = sb3;
                        gsum0 = fmaf(xv.w, s_cb[sa3], gsum0); gsum1 = fmaf(xv.w, s_cb[sb3], gsum1);
                    }
                }
            }
        } else {
            for (int32_t w = 0; w < slice_words; ++w) {
                uint32_t word_a = ps0[w];
                uint32_t word_b = ps1[w];
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const float4   xv  = x4[w * 2 + q];
                    const uint32_t sa0 = ((st_a << 4) | (word_a & 0xFu)) & state_mask; word_a >>= 4;
                    const uint32_t sb0 = ((st_b << 4) | (word_b & 0xFu)) & state_mask; word_b >>= 4;
                    gsum0 = fmaf(xv.x, s_cb[sa0], gsum0); gsum1 = fmaf(xv.x, s_cb[sb0], gsum1);

                    const uint32_t sa1 = ((sa0  << 4) | (word_a & 0xFu)) & state_mask; word_a >>= 4;
                    const uint32_t sb1 = ((sb0  << 4) | (word_b & 0xFu)) & state_mask; word_b >>= 4;
                    gsum0 = fmaf(xv.y, s_cb[sa1], gsum0); gsum1 = fmaf(xv.y, s_cb[sb1], gsum1);

                    const uint32_t sa2 = ((sa1  << 4) | (word_a & 0xFu)) & state_mask; word_a >>= 4;
                    const uint32_t sb2 = ((sb1  << 4) | (word_b & 0xFu)) & state_mask; word_b >>= 4;
                    gsum0 = fmaf(xv.z, s_cb[sa2], gsum0); gsum1 = fmaf(xv.z, s_cb[sb2], gsum1);

                    const uint32_t sa3 = ((sa2  << 4) | (word_a & 0xFu)) & state_mask; word_a >>= 4;
                    const uint32_t sb3 = ((sb2  << 4) | (word_b & 0xFu)) & state_mask; word_b >>= 4;
                    st_a = sa3; st_b = sb3;
                    gsum0 = fmaf(xv.w, s_cb[sa3], gsum0); gsum1 = fmaf(xv.w, s_cb[sb3], gsum1);
                }
            }
        }
        acc0 = fmaf(sc0, gsum0, acc0);
        acc1 = fmaf(sc1, gsum1, acc1);
    }

    if (csr_row_ptr != nullptr) {
        {
            const int64_t gr = (int64_t) e * d_out + r0;
            const int32_t p0 = csr_row_ptr[gr];
            const int32_t p1 = csr_row_ptr[gr + 1];
            for (int32_t p = p0 + sub_lane; p < p1; p += SUB_WARP) {
                const int32_t c = csr_col_idx[p];
                const float   v = csr_val_f16
                    ? __half2float(((const half *) csr_val)[p])
                    : ((const float *) csr_val)[p];
                acc0 = fmaf(v, x_src[c], acc0);
            }
        }
        if (has1) {
            const int64_t gr = (int64_t) e * d_out + r1;
            const int32_t p0 = csr_row_ptr[gr];
            const int32_t p1 = csr_row_ptr[gr + 1];
            for (int32_t p = p0 + sub_lane; p < p1; p += SUB_WARP) {
                const int32_t c = csr_col_idx[p];
                const float   v = csr_val_f16
                    ? __half2float(((const half *) csr_val)[p])
                    : ((const float *) csr_val)[p];
                acc1 = fmaf(v, x_src[c], acc1);
            }
        }
    }

    acc0 = warp_reduce_sum<SUB_WARP>(acc0);
    if (has1) {
        acc1 = warp_reduce_sum<SUB_WARP>(acc1);
    }
    if (sub_lane == 0) {
        if (bias_e != nullptr) {
            acc0 += bias_e[r0];
            if (has1) acc1 += bias_e[r1];
        }
        dst_p[r0] = acc0;
        if (has1) dst_p[r1] = acc1;
    }
}

static __device__ __forceinline__ void nqf_sync_subwarp(ggml_cuda_thread_mask_t mask) {
#if defined(GGML_USE_HIP)
    GGML_UNUSED(mask);
    __builtin_amdgcn_wave_barrier();
#else
    __syncwarp(mask);
#endif
}

template <int SUB_WARP, int SLICE_WORDS>
static __device__ __forceinline__ void nqf_qtip_r4_l10_row2_val(
        const char    * __restrict__ p_exp,
        size_t                       p_nb1,
        const char    * __restrict__ s_exp,
        size_t                       s_nb1,
        const char    * __restrict__ i_exp,
        size_t                       is_nb1,
        const float   * __restrict__ s_cb,
        const float   * __restrict__ x_col,
        const float4  * __restrict__ x4,
        const int32_t * __restrict__ csr_row_ptr,
        const int32_t * __restrict__ csr_col_idx,
        const char    * __restrict__ csr_val,
        bool                         csr_val_f16,
        const float   * __restrict__ bias_e,
        int64_t                      e,
        int64_t                      d_out,
        int64_t                      r0,
        int64_t                      g,
        int32_t                      slice_in_g,
        int                          grp_leader,
        int                          sub_lane,
        uint4         * __restrict__ s_row_sub,
        float                      & out0,
        float                      & out1) {
    static_assert(SLICE_WORDS == 4 || SLICE_WORDS == 8, "SLICE_WORDS must be 4 or 8");
    const bool     has1      = (r0 + 1 < d_out);
    const int64_t  r1        = has1 ? (r0 + 1) : r0;
    const int      warp_lane = ((int) threadIdx.x) & (WARP_SIZE - 1);
    const ggml_cuda_thread_mask_t sub_mask  = (SUB_WARP < WARP_SIZE)
        ? (((1u << SUB_WARP) - 1u) << (warp_lane & ~(SUB_WARP - 1)))
        : 0xFFFFFFFFu;

    const float sc0 = __shfl_sync(sub_mask, (slice_in_g == 0) ? __half2float(((const half *) (s_exp + (size_t) r0 * s_nb1))[g]) : 0.0f, grp_leader, SUB_WARP);
    const float sc1 = __shfl_sync(sub_mask, (slice_in_g == 0) ? __half2float(((const half *) (s_exp + (size_t) r1 * s_nb1))[g]) : 0.0f, grp_leader, SUB_WARP);

    uint32_t wa[SLICE_WORDS], wb[SLICE_WORDS];
    uint32_t prev_a, prev_b;
    if constexpr (SLICE_WORDS == 8) {
        const uint4 * p4_0 = (const uint4 *) (p_exp + (size_t) r0 * p_nb1);
        const uint4 * p4_1 = (const uint4 *) (p_exp + (size_t) r1 * p_nb1);
        // 100% coalesced 512B burst loads transposed through per-subwarp LDS (zero workgroup barrier).
        s_row_sub[sub_lane]            = p4_0[sub_lane];
        s_row_sub[sub_lane + SUB_WARP] = p4_0[sub_lane + SUB_WARP];
        nqf_sync_subwarp(sub_mask);
        const uint4 v0a = s_row_sub[sub_lane * 2 + 0];
        const uint4 v1a = s_row_sub[sub_lane * 2 + 1];
        nqf_sync_subwarp(sub_mask);
        s_row_sub[sub_lane]            = p4_1[sub_lane];
        s_row_sub[sub_lane + SUB_WARP] = p4_1[sub_lane + SUB_WARP];
        nqf_sync_subwarp(sub_mask);
        const uint4 v0b = s_row_sub[sub_lane * 2 + 0];
        const uint4 v1b = s_row_sub[sub_lane * 2 + 1];
        wa[0] = v0a.x; wa[1] = v0a.y; wa[2] = v0a.z; wa[3] = v0a.w;
        wa[4] = v1a.x; wa[5] = v1a.y; wa[6] = v1a.z; wa[7] = v1a.w;
        wb[0] = v0b.x; wb[1] = v0b.y; wb[2] = v0b.z; wb[3] = v0b.w;
        wb[4] = v1b.x; wb[5] = v1b.y; wb[6] = v1b.z; wb[7] = v1b.w;
        prev_a = __shfl_up_sync(sub_mask, v1a.w, 1, SUB_WARP);
        prev_b = __shfl_up_sync(sub_mask, v1b.w, 1, SUB_WARP);
    } else {
        GGML_UNUSED(s_row_sub);
        const uint4 v0a = ((const uint4 *) (p_exp + (size_t) r0 * p_nb1))[sub_lane];
        const uint4 v0b = ((const uint4 *) (p_exp + (size_t) r1 * p_nb1))[sub_lane];
        wa[0] = v0a.x; wa[1] = v0a.y; wa[2] = v0a.z; wa[3] = v0a.w;
        wb[0] = v0b.x; wb[1] = v0b.y; wb[2] = v0b.z; wb[3] = v0b.w;
        prev_a = __shfl_up_sync(sub_mask, v0a.w, 1, SUB_WARP);
        prev_b = __shfl_up_sync(sub_mask, v0b.w, 1, SUB_WARP);
    }

    uint32_t st_a = (slice_in_g == 0)
        ? (((uint32_t) ((const uint16_t *) (i_exp + (size_t) r0 * is_nb1))[g]) & 1023u)
        : nqf_qtip_r4_state_from_prev_word(prev_a, 1023u);
    uint32_t st_b = (slice_in_g == 0)
        ? (((uint32_t) ((const uint16_t *) (i_exp + (size_t) r1 * is_nb1))[g]) & 1023u)
        : nqf_qtip_r4_state_from_prev_word(prev_b, 1023u);

    float gsum0 = 0.0f, gsum1 = 0.0f;
    #pragma unroll 1
    for (int wi = 0; wi < SLICE_WORDS; ++wi) {
        uint32_t w_a = wa[wi];
        uint32_t w_b = wb[wi];
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            const float4 xv = x4[wi * 2 + q];

            const uint32_t sa0 = ((st_a << 4) | (w_a & 0xFu)) & 1023u; w_a >>= 4;
            const uint32_t sb0 = ((st_b << 4) | (w_b & 0xFu)) & 1023u; w_b >>= 4;
            gsum0 = fmaf(xv.x, s_cb[sa0], gsum0);
            gsum1 = fmaf(xv.x, s_cb[sb0], gsum1);

            const uint32_t sa1 = ((sa0  << 4) | (w_a & 0xFu)) & 1023u; w_a >>= 4;
            const uint32_t sb1 = ((sb0  << 4) | (w_b & 0xFu)) & 1023u; w_b >>= 4;
            gsum0 = fmaf(xv.y, s_cb[sa1], gsum0);
            gsum1 = fmaf(xv.y, s_cb[sb1], gsum1);

            const uint32_t sa2 = ((sa1  << 4) | (w_a & 0xFu)) & 1023u; w_a >>= 4;
            const uint32_t sb2 = ((sb1  << 4) | (w_b & 0xFu)) & 1023u; w_b >>= 4;
            gsum0 = fmaf(xv.z, s_cb[sa2], gsum0);
            gsum1 = fmaf(xv.z, s_cb[sb2], gsum1);

            const uint32_t sa3 = ((sa2  << 4) | (w_a & 0xFu)) & 1023u; w_a >>= 4;
            const uint32_t sb3 = ((sb2  << 4) | (w_b & 0xFu)) & 1023u; w_b >>= 4;
            st_a = sa3; st_b = sb3;
            gsum0 = fmaf(xv.w, s_cb[sa3], gsum0);
            gsum1 = fmaf(xv.w, s_cb[sb3], gsum1);
        }
    }

    float acc0 = sc0 * gsum0;
    float acc1 = sc1 * gsum1;

    if (csr_row_ptr != nullptr) {
        {
            const int64_t gr = (int64_t) e * d_out + r0;
            const int32_t p0 = csr_row_ptr[gr];
            const int32_t p1 = csr_row_ptr[gr + 1];
            for (int32_t p = p0 + sub_lane; p < p1; p += SUB_WARP) {
                const int32_t c = csr_col_idx[p];
                const float   v = csr_val_f16
                    ? __half2float(((const half *) csr_val)[p])
                    : ((const float *) csr_val)[p];
                acc0 = fmaf(v, x_col[c], acc0);
            }
        }
        if (has1) {
            const int64_t gr = (int64_t) e * d_out + r1;
            const int32_t p0 = csr_row_ptr[gr];
            const int32_t p1 = csr_row_ptr[gr + 1];
            for (int32_t p = p0 + sub_lane; p < p1; p += SUB_WARP) {
                const int32_t c = csr_col_idx[p];
                const float   v = csr_val_f16
                    ? __half2float(((const half *) csr_val)[p])
                    : ((const float *) csr_val)[p];
                acc1 = fmaf(v, x_col[c], acc1);
            }
        }
    }

    acc0 = warp_reduce_sum<SUB_WARP>(acc0);
    acc1 = has1 ? warp_reduce_sum<SUB_WARP>(acc1) : 0.0f;
    if (sub_lane == 0 && bias_e != nullptr) {
        acc0 += bias_e[r0];
        if (has1) {
            acc1 += bias_e[r1];
        }
    }
    out0 = acc0;
    out1 = acc1;
}

// Fused MoE QTIP(up) + QTIP(gate) + SwiGLU(gate, up) kernel (L==10, R==4, ungrouped small-batch).
template <int SUB_WARP, int SLICE_WORDS, int SE_KIND>
static __global__ void nqf_qtip_mul_mat_id_r4_gate_up_swiglu_l10_kernel(
        const char *  __restrict__ up_packed,
        const char *  __restrict__ up_scales,
        const char *  __restrict__ up_init,
        const float * __restrict__ up_cb,
        size_t                     up_p_nb1,  size_t up_p_nb2,
        size_t                     up_s_nb1,  size_t up_s_nb2,
        size_t                     up_is_nb1, size_t up_is_nb2,
        const int32_t * __restrict__ up_csr_rp,
        const int32_t * __restrict__ up_csr_ci,
        const char    * __restrict__ up_csr_val,
        bool                         up_csr_f16,
        const char    * __restrict__ up_bias, size_t up_bias_nb1,
        const int32_t * __restrict__ up_se_ids, int32_t up_n_se,
        const char    * __restrict__ up_se_w, size_t up_se_nb1, size_t up_se_nb2,
        const char *  __restrict__ gt_packed,
        const char *  __restrict__ gt_scales,
        const char *  __restrict__ gt_init,
        const float * __restrict__ gt_cb,
        size_t                     gt_p_nb1,  size_t gt_p_nb2,
        size_t                     gt_s_nb1,  size_t gt_s_nb2,
        size_t                     gt_is_nb1, size_t gt_is_nb2,
        const int32_t * __restrict__ gt_csr_rp,
        const int32_t * __restrict__ gt_csr_ci,
        const char    * __restrict__ gt_csr_val,
        bool                         gt_csr_f16,
        const char    * __restrict__ gt_bias, size_t gt_bias_nb1,
        const int32_t * __restrict__ gt_se_ids, int32_t gt_n_se,
        const char    * __restrict__ gt_se_w, size_t gt_se_nb1, size_t gt_se_nb2,
        const char *  __restrict__ x,
        const char *  __restrict__ ids,
        char *        __restrict__ dst,
        int64_t                    d_in,
        int64_t                    d_out,
        int64_t                    n_used,
        int64_t                    n_x,
        int64_t                    n_expert,
        int32_t                    slices_shift,
        size_t                     x_nb1,   size_t x_nb2,
        size_t                     ids_nb0, size_t ids_nb1,
        size_t                     dst_nb1, size_t dst_nb2,
        const char *  __restrict__ up_add,  size_t up_add_nb1, size_t up_add_nb2,
        const char *  __restrict__ gt_add,  size_t gt_add_nb1, size_t gt_add_nb2) {
    static_assert(SLICE_WORDS == 4 || SLICE_WORDS == 8, "SLICE_WORDS must be 4 or 8");
    constexpr int BLOCK_THREADS    = 128;
    constexpr int SUBWARPS_PER_B   = BLOCK_THREADS / SUB_WARP;
    constexpr int ROWS_PER_SUBWARP = 2;
    constexpr int ROWS_PER_BLOCK   = SUBWARPS_PER_B * ROWS_PER_SUBWARP;

    const int64_t pair     = (int64_t) blockIdx.y;
    const int64_t s        = pair % n_used;
    const int64_t t        = pair / n_used;
    const int32_t e        = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
    const int     tid      = (int) threadIdx.x;
    const int     sub_id   = tid / SUB_WARP;
    const int     sub_lane = tid & (SUB_WARP - 1);
    const int64_t r_base   = (int64_t) blockIdx.x * ROWS_PER_BLOCK + (int64_t) sub_id * ROWS_PER_SUBWARP;
    float *       dst_p    = (float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2);

    if (e < 0 || e >= n_expert) {
        if (sub_lane == 0) {
            if (r_base < d_out) {
                const float ua = up_add ? ((const float *) (up_add + (size_t) s * up_add_nb1 + (size_t) t * up_add_nb2))[r_base] : 0.0f;
                const float ga = gt_add ? ((const float *) (gt_add + (size_t) s * gt_add_nb1 + (size_t) t * gt_add_nb2))[r_base] : 0.0f;
                dst_p[r_base] = (up_add || gt_add) ? ((ga / (1.0f + expf(-ga))) * ua) : 0.0f;
            }
            if (r_base + 1 < d_out) {
                const float ua = up_add ? ((const float *) (up_add + (size_t) s * up_add_nb1 + (size_t) t * up_add_nb2))[r_base + 1] : 0.0f;
                const float ga = gt_add ? ((const float *) (gt_add + (size_t) s * gt_add_nb1 + (size_t) t * gt_add_nb2))[r_base + 1] : 0.0f;
                dst_p[r_base + 1] = (up_add || gt_add) ? ((ga / (1.0f + expf(-ga))) * ua) : 0.0f;
            }
        }
        return;
    }

    const int64_t  ix1    = s % n_x;
    const float *  x_col  = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t * x_nb2);
    const float4 * x4_col = (const float4 *) x_col;
    extern __shared__ float smem[];

    int se_slot_up = -1;
    int se_slot_gt = -1;
    if constexpr (SE_KIND != NQF_SE_NONE) {
        for (int k = 0; k < up_n_se; ++k) {
            if (up_se_ids[k] == e) {
                se_slot_up = k;
                break;
            }
        }
        for (int k = 0; k < gt_n_se; ++k) {
            if (gt_se_ids[k] == e) {
                se_slot_gt = k;
                break;
            }
        }
        if constexpr (SE_KIND == NQF_SE_Q8_0) {
            if (se_slot_up >= 0 && se_slot_gt >= 0 && d_in <= 4096) {
                const int n_blk = (int) (d_in / QK8_0);
                int   * s_xq = (int *) smem;
                float * s_xd = (float *) (s_xq + (d_in >> 2));
                nqf_quantize_x_q8_0_lds<BLOCK_THREADS>(x4_col, s_xq, s_xd, n_blk, tid);
                if (r_base >= d_out) {
                    return;
                }
                constexpr int B_STEP = SUB_WARP >> 3;
                const int b_lane = sub_lane >> 3;
                const int j      = sub_lane & 7;
                const char * ue = up_se_w + (size_t) se_slot_up * up_se_nb2;
                const char * ge = gt_se_w + (size_t) se_slot_gt * gt_se_nb2;
                #pragma unroll 1
                for (int ri = 0; ri < 2; ++ri) {
                    const int64_t r = r_base + ri;
                    if (r >= d_out) break;
                    const block_q8_0 * ub = (const block_q8_0 *) (ue + (size_t) r * up_se_nb1);
                    const block_q8_0 * gb = (const block_q8_0 *) (ge + (size_t) r * gt_se_nb1);
                    float u0 = 0.0f, g0 = 0.0f;
                    for (int b = b_lane; b < n_blk; b += B_STEP) {
                        const int   xq4 = s_xq[b * 8 + j];
                        const float xd  = s_xd[b];
                        const block_q8_0 & bk_u = ub[b];
                        const block_q8_0 & bk_g = gb[b];
                        u0 = fmaf(__half2float(bk_u.d) * xd, (float) ggml_cuda_dp4a(nqf_get_int_b2(bk_u.qs, j), xq4, 0), u0);
                        g0 = fmaf(__half2float(bk_g.d) * xd, (float) ggml_cuda_dp4a(nqf_get_int_b2(bk_g.qs, j), xq4, 0), g0);
                    }
                    u0 = warp_reduce_sum<SUB_WARP>(u0);
                    g0 = warp_reduce_sum<SUB_WARP>(g0);
                    if (sub_lane == 0) {
                        dst_p[r] = (g0 / (1.0f + expf(-g0))) * u0;
                    }
                }
                return;
            }
        }
        if (se_slot_up >= 0 && se_slot_gt >= 0) {
            if (r_base >= d_out) {
                return;
            }
            float u0, u1, g0, g1;
            nqf_se_row2_val<SUB_WARP, SE_KIND>(up_se_w + (size_t) se_slot_up * up_se_nb2, up_se_nb1, x4_col, d_in, d_out, r_base, sub_lane, u0, u1);
            nqf_se_row2_val<SUB_WARP, SE_KIND>(gt_se_w + (size_t) se_slot_gt * gt_se_nb2, gt_se_nb1, x4_col, d_in, d_out, r_base, sub_lane, g0, g1);
            if (sub_lane == 0) {
                dst_p[r_base] = (g0 / (1.0f + expf(-g0))) * u0;
                if (r_base + 1 < d_out) {
                    dst_p[r_base + 1] = (g1 / (1.0f + expf(-g1))) * u1;
                }
            }
            return;
        }
    } else {
        GGML_UNUSED_VARS(up_se_ids, up_n_se, up_se_w, up_se_nb1, up_se_nb2,
                         gt_se_ids, gt_n_se, gt_se_w, gt_se_nb1, gt_se_nb2, x4_col);
    }

    float * s_cb_up = smem;
    float * s_cb_gt = smem + 1024;

    if (se_slot_up < 0) {
        if ((((uintptr_t) up_cb) & 15) == 0) {
            const float4 * cb4 = (const float4 *) up_cb;
            float4 *       sc4 = (float4 *) s_cb_up;
            for (int i = tid; i < 256; i += BLOCK_THREADS) {
                sc4[i] = cb4[i];
            }
        } else {
            for (int i = tid; i < 1024; i += BLOCK_THREADS) {
                s_cb_up[i] = up_cb[i];
            }
        }
    }
    if (se_slot_gt < 0) {
        if ((((uintptr_t) gt_cb) & 15) == 0) {
            const float4 * cb4 = (const float4 *) gt_cb;
            float4 *       sc4 = (float4 *) s_cb_gt;
            for (int i = tid; i < 256; i += BLOCK_THREADS) {
                sc4[i] = cb4[i];
            }
        } else {
            for (int i = tid; i < 1024; i += BLOCK_THREADS) {
                s_cb_gt[i] = gt_cb[i];
            }
        }
    }
    __syncthreads();

    if (r_base >= d_out) {
        return;
    }

    const int32_t  slices_mask = (1 << slices_shift) - 1;
    const int64_t  g           = (int64_t) (sub_lane >> slices_shift);
    const int32_t  slice_in_g  = sub_lane & slices_mask;
    const int      warp_lane   = tid & (WARP_SIZE - 1);
    const int      grp_leader  = sub_lane & ~slices_mask;
    const ggml_cuda_thread_mask_t sub_mask    = (SUB_WARP < WARP_SIZE)
        ? (((1u << SUB_WARP) - 1u) << (warp_lane & ~(SUB_WARP - 1)))
        : 0xFFFFFFFFu;
    const float4 * x4          = (const float4 *) (x_col + (int64_t) sub_lane * (SLICE_WORDS * 8));

    if (se_slot_up < 0 && se_slot_gt < 0) {
        const char * up_p_e = up_packed + (size_t) e * up_p_nb2;
        const char * up_s_e = up_scales + (size_t) e * up_s_nb2;
        const char * up_i_e = up_init   + (size_t) e * up_is_nb2;
        const char * gt_p_e = gt_packed + (size_t) e * gt_p_nb2;
        const char * gt_s_e = gt_scales + (size_t) e * gt_s_nb2;
        const char * gt_i_e = gt_init   + (size_t) e * gt_is_nb2;

        #pragma unroll 1
        for (int ri = 0; ri < 2; ++ri) {
            const int64_t r0 = r_base + ri;
            if (r0 >= d_out) break;

            const float sc_u = __shfl_sync(sub_mask, (slice_in_g == 0) ? __half2float(((const half *) (up_s_e + (size_t) r0 * up_s_nb1))[g]) : 0.0f, grp_leader, SUB_WARP);
            const float sc_g = __shfl_sync(sub_mask, (slice_in_g == 0) ? __half2float(((const half *) (gt_s_e + (size_t) r0 * gt_s_nb1))[g]) : 0.0f, grp_leader, SUB_WARP);

            uint4 * s_row_sub = (SLICE_WORDS == 8)
                ? (((uint4 *) (smem + 2048)) + sub_id * (SUB_WARP * 2))
                : nullptr;
            uint32_t wu[SLICE_WORDS], wg[SLICE_WORDS];
            uint32_t prev_u, prev_g;
            if constexpr (SLICE_WORDS == 8) {
                const uint4 * pu4 = (const uint4 *) (up_p_e + (size_t) r0 * up_p_nb1);
                const uint4 * pg4 = (const uint4 *) (gt_p_e + (size_t) r0 * gt_p_nb1);
                s_row_sub[sub_lane]            = pu4[sub_lane];
                s_row_sub[sub_lane + SUB_WARP] = pu4[sub_lane + SUB_WARP];
                nqf_sync_subwarp(sub_mask);
                const uint4 vu0 = s_row_sub[sub_lane * 2 + 0];
                const uint4 vu1 = s_row_sub[sub_lane * 2 + 1];
                nqf_sync_subwarp(sub_mask);
                s_row_sub[sub_lane]            = pg4[sub_lane];
                s_row_sub[sub_lane + SUB_WARP] = pg4[sub_lane + SUB_WARP];
                nqf_sync_subwarp(sub_mask);
                const uint4 vg0 = s_row_sub[sub_lane * 2 + 0];
                const uint4 vg1 = s_row_sub[sub_lane * 2 + 1];
                wu[0] = vu0.x; wu[1] = vu0.y; wu[2] = vu0.z; wu[3] = vu0.w;
                wu[4] = vu1.x; wu[5] = vu1.y; wu[6] = vu1.z; wu[7] = vu1.w;
                wg[0] = vg0.x; wg[1] = vg0.y; wg[2] = vg0.z; wg[3] = vg0.w;
                wg[4] = vg1.x; wg[5] = vg1.y; wg[6] = vg1.z; wg[7] = vg1.w;
                prev_u = __shfl_up_sync(sub_mask, vu1.w, 1, SUB_WARP);
                prev_g = __shfl_up_sync(sub_mask, vg1.w, 1, SUB_WARP);
            } else {
                GGML_UNUSED(s_row_sub);
                const uint4 vu = ((const uint4 *) (up_p_e + (size_t) r0 * up_p_nb1))[sub_lane];
                const uint4 vg = ((const uint4 *) (gt_p_e + (size_t) r0 * gt_p_nb1))[sub_lane];
                wu[0] = vu.x; wu[1] = vu.y; wu[2] = vu.z; wu[3] = vu.w;
                wg[0] = vg.x; wg[1] = vg.y; wg[2] = vg.z; wg[3] = vg.w;
                prev_u = __shfl_up_sync(sub_mask, vu.w, 1, SUB_WARP);
                prev_g = __shfl_up_sync(sub_mask, vg.w, 1, SUB_WARP);
            }

            uint32_t st_u = (slice_in_g == 0)
                ? (((uint32_t) ((const uint16_t *) (up_i_e + (size_t) r0 * up_is_nb1))[g]) & 1023u)
                : nqf_qtip_r4_state_from_prev_word(prev_u, 1023u);
            uint32_t st_g = (slice_in_g == 0)
                ? (((uint32_t) ((const uint16_t *) (gt_i_e + (size_t) r0 * gt_is_nb1))[g]) & 1023u)
                : nqf_qtip_r4_state_from_prev_word(prev_g, 1023u);

            float su = 0.0f, sg = 0.0f;
            #pragma unroll 1
            for (int wi = 0; wi < SLICE_WORDS; ++wi) {
                uint32_t au = wu[wi];
                uint32_t ag = wg[wi];
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const float4 xv = x4[wi * 2 + q];

                    const uint32_t u_0 = ((st_u << 4) | (au & 0xFu)) & 1023u; au >>= 4;
                    const uint32_t g_0 = ((st_g << 4) | (ag & 0xFu)) & 1023u; ag >>= 4;
                    su = fmaf(xv.x, s_cb_up[u_0], su);
                    sg = fmaf(xv.x, s_cb_gt[g_0], sg);

                    const uint32_t u_1 = ((u_0  << 4) | (au & 0xFu)) & 1023u; au >>= 4;
                    const uint32_t g_1 = ((g_0  << 4) | (ag & 0xFu)) & 1023u; ag >>= 4;
                    su = fmaf(xv.y, s_cb_up[u_1], su);
                    sg = fmaf(xv.y, s_cb_gt[g_1], sg);

                    const uint32_t u_2 = ((u_1  << 4) | (au & 0xFu)) & 1023u; au >>= 4;
                    const uint32_t g_2 = ((g_1  << 4) | (ag & 0xFu)) & 1023u; ag >>= 4;
                    su = fmaf(xv.z, s_cb_up[u_2], su);
                    sg = fmaf(xv.z, s_cb_gt[g_2], sg);

                    const uint32_t u_3 = ((u_2  << 4) | (au & 0xFu)) & 1023u; au >>= 4;
                    const uint32_t g_3 = ((g_2  << 4) | (ag & 0xFu)) & 1023u; ag >>= 4;
                    st_u = u_3; st_g = g_3;
                    su = fmaf(xv.w, s_cb_up[u_3], su);
                    sg = fmaf(xv.w, s_cb_gt[g_3], sg);
                }
            }

            float u0 = sc_u * su;
            float g0 = sc_g * sg;

            const int64_t gr = (int64_t) e * d_out + r0;
            if (up_csr_rp != nullptr) {
                for (int32_t p = up_csr_rp[gr] + sub_lane; p < up_csr_rp[gr + 1]; p += SUB_WARP) {
                    const float v = up_csr_f16 ? __half2float(((const half *) up_csr_val)[p]) : ((const float *) up_csr_val)[p];
                    u0 = fmaf(v, x_col[up_csr_ci[p]], u0);
                }
            }
            if (gt_csr_rp != nullptr) {
                for (int32_t p = gt_csr_rp[gr] + sub_lane; p < gt_csr_rp[gr + 1]; p += SUB_WARP) {
                    const float v = gt_csr_f16 ? __half2float(((const half *) gt_csr_val)[p]) : ((const float *) gt_csr_val)[p];
                    g0 = fmaf(v, x_col[gt_csr_ci[p]], g0);
                }
            }

            u0 = warp_reduce_sum<SUB_WARP>(u0);
            g0 = warp_reduce_sum<SUB_WARP>(g0);
            if (sub_lane == 0) {
                if (up_bias != nullptr) {
                    u0 += ((const float *) (up_bias + (size_t) e * up_bias_nb1))[r0];
                }
                if (up_add != nullptr) {
                    u0 += ((const float *) (up_add + (size_t) s * up_add_nb1 + (size_t) t * up_add_nb2))[r0];
                }
                if (gt_bias != nullptr) {
                    g0 += ((const float *) (gt_bias + (size_t) e * gt_bias_nb1))[r0];
                }
                if (gt_add != nullptr) {
                    g0 += ((const float *) (gt_add + (size_t) s * gt_add_nb1 + (size_t) t * gt_add_nb2))[r0];
                }
                dst_p[r0] = (g0 / (1.0f + __expf(-g0))) * u0;
            }
        }
        return;
    }

    // Mixed path (one of up/gate is SE, the other is QTIP R==4)
    uint4 * s_row_sub = (SLICE_WORDS == 8)
        ? (((uint4 *) (smem + 2048)) + sub_id * (SUB_WARP * 2))
        : nullptr;
    float u0 = 0.0f, u1 = 0.0f, g0 = 0.0f, g1 = 0.0f;
    if (se_slot_up >= 0) {
        nqf_se_row2_val<SUB_WARP, SE_KIND>(up_se_w + (size_t) se_slot_up * up_se_nb2, up_se_nb1, x4_col, d_in, d_out, r_base, sub_lane, u0, u1);
    } else {
        const float * up_b_e = (up_bias != nullptr) ? (const float *) (up_bias + (size_t) e * up_bias_nb1) : nullptr;
        nqf_qtip_r4_l10_row2_val<SUB_WARP, SLICE_WORDS>(
            up_packed + (size_t) e * up_p_nb2, up_p_nb1,
            up_scales + (size_t) e * up_s_nb2, up_s_nb1,
            up_init   + (size_t) e * up_is_nb2, up_is_nb1,
            s_cb_up, x_col, x4, up_csr_rp, up_csr_ci, up_csr_val, up_csr_f16, up_b_e,
            e, d_out, r_base, g, slice_in_g, grp_leader, sub_lane, s_row_sub, u0, u1);
    }
    if (se_slot_gt >= 0) {
        nqf_se_row2_val<SUB_WARP, SE_KIND>(gt_se_w + (size_t) se_slot_gt * gt_se_nb2, gt_se_nb1, x4_col, d_in, d_out, r_base, sub_lane, g0, g1);
    } else {
        const float * gt_b_e = (gt_bias != nullptr) ? (const float *) (gt_bias + (size_t) e * gt_bias_nb1) : nullptr;
        nqf_qtip_r4_l10_row2_val<SUB_WARP, SLICE_WORDS>(
            gt_packed + (size_t) e * gt_p_nb2, gt_p_nb1,
            gt_scales + (size_t) e * gt_s_nb2, gt_s_nb1,
            gt_init   + (size_t) e * gt_is_nb2, gt_is_nb1,
            s_cb_gt, x_col, x4, gt_csr_rp, gt_csr_ci, gt_csr_val, gt_csr_f16, gt_b_e,
            e, d_out, r_base, g, slice_in_g, grp_leader, sub_lane, s_row_sub, g0, g1);
    }
    if (sub_lane == 0) {
        if (se_slot_up < 0 && up_add != nullptr) {
            const float * ua = (const float *) (up_add + (size_t) s * up_add_nb1 + (size_t) t * up_add_nb2);
            u0 += ua[r_base];
            if (r_base + 1 < d_out) u1 += ua[r_base + 1];
        }
        if (se_slot_gt < 0 && gt_add != nullptr) {
            const float * ga = (const float *) (gt_add + (size_t) s * gt_add_nb1 + (size_t) t * gt_add_nb2);
            g0 += ga[r_base];
            if (r_base + 1 < d_out) g1 += ga[r_base + 1];
        }
        dst_p[r_base] = (g0 / (1.0f + __expf(-g0))) * u0;
        if (r_base + 1 < d_out) {
            dst_p[r_base + 1] = (g1 / (1.0f + __expf(-g1))) * u1;
        }
    }
}

// Fused MoE QTIP(down, n_used=1, L==10, R==4) * weights + affine_res_blend.
template <int SUB_WARP, int SLICE_WORDS, int SE_KIND>
static __global__ void nqf_qtip_mul_mat_id_r4_down_w_res_l10_kernel(
        const char *  __restrict__ packed_bits,
        const char *  __restrict__ scales,
        const char *  __restrict__ init_states,
        const float * __restrict__ codebook,
        const char *  __restrict__ x,
        const char *  __restrict__ ids,
        const char *  __restrict__ weights,
        const float * __restrict__ hb, bool hb_vec,
        const float * __restrict__ hs, bool hs_vec,
        const char *  __restrict__ res,
        const float * __restrict__ rb, bool rb_vec,
        const float * __restrict__ rs, bool rs_vec,
        char *        __restrict__ dst,
        int64_t                    d_in,
        int64_t                    d_out,
        int64_t                    n_expert,
        int32_t                    slices_shift,
        size_t                     p_nb1,   size_t p_nb2,
        size_t                     s_nb1,   size_t s_nb2,
        size_t                     is_nb1,  size_t is_nb2,
        size_t                     x_nb2,
        size_t                     ids_nb1,
        size_t                     w_nb2,
        size_t                     res_nb1,
        size_t                     dst_nb1,
        const int32_t * __restrict__ csr_row_ptr,
        const int32_t * __restrict__ csr_col_idx,
        const char    * __restrict__ csr_val,
        bool                         csr_val_f16,
        const char    * __restrict__ bias,
        size_t                       bias_nb1,
        const int32_t * __restrict__ se_ids,
        int32_t                      n_se,
        const char    * __restrict__ se_weights,
        size_t                       se_nb1,
        size_t                       se_nb2) {
    static_assert(SLICE_WORDS == 4 || SLICE_WORDS == 8, "SLICE_WORDS must be 4 or 8");
    constexpr int BLOCK_THREADS    = 128;
    constexpr int SUBWARPS_PER_B   = BLOCK_THREADS / SUB_WARP;
    constexpr int ROWS_PER_SUBWARP = 2;
    constexpr int ROWS_PER_BLOCK   = SUBWARPS_PER_B * ROWS_PER_SUBWARP;

    const int64_t t        = (int64_t) blockIdx.y;
    const int     tid      = (int) threadIdx.x;
    const int     sub_id   = tid / SUB_WARP;
    const int     sub_lane = tid & (SUB_WARP - 1);
    const int64_t r0       = (int64_t) blockIdx.x * ROWS_PER_BLOCK + (int64_t) sub_id * ROWS_PER_SUBWARP;
    const bool    has0     = (r0 < d_out);
    const bool    has1     = (r0 + 1 < d_out);
    const int64_t r1       = has1 ? (r0 + 1) : r0;
    const float * res_p    = (const float *) (res + (size_t) t * res_nb1);
    float *       dst_p    = (float *)       (dst + (size_t) t * dst_nb1);
    const float   w_tok    = *(const float *) (weights + (size_t) t * w_nb2);
    const int32_t e        = *(const int32_t *) (ids + (size_t) t * ids_nb1);

    auto write_blended = [&](float h0, float h1) {
        if (!has0) return;
        const float hb0 = hb ? (hb_vec ? hb[r0] : hb[0]) : 0.0f;
        const float hs0 = hs_vec ? hs[r0] : hs[0];
        const float rb0 = rb_vec ? rb[r0] : rb[0];
        const float rs0 = rs_vec ? rs[r0] : rs[0];
        dst_p[r0] = fmaf(h0 + hb0, hs0, (res_p[r0] + rb0) * rs0);
        if (has1) {
            const float hb1 = hb ? (hb_vec ? hb[r1] : hb[0]) : 0.0f;
            const float hs1 = hs_vec ? hs[r1] : hs[0];
            const float rb1 = rb_vec ? rb[r1] : rb[0];
            const float rs1 = rs_vec ? rs[r1] : rs[0];
            dst_p[r1] = fmaf(h1 + hb1, hs1, (res_p[r1] + rb1) * rs1);
        }
    };

    if (w_tok == 0.0f || e < 0 || e >= n_expert) {
        if (sub_lane == 0) {
            write_blended(0.0f, 0.0f);
        }
        return;
    }

    const float *  x_col  = (const float *) (x + (size_t) t * x_nb2);
    const float4 * x4_col = (const float4 *) x_col;
    extern __shared__ float smem[];

    if constexpr (SE_KIND != NQF_SE_NONE) {
        int se_slot = -1;
        for (int k = 0; k < n_se; ++k) {
            if (se_ids[k] == e) {
                se_slot = k;
                break;
            }
        }
        if (se_slot >= 0) {
            if constexpr (SE_KIND == NQF_SE_Q8_0) {
                if (d_in <= 4096) {
                    const int n_blk = (int) (d_in / QK8_0);
                    int   * s_xq = (int *) smem;
                    float * s_xd = (float *) (s_xq + (d_in >> 2));
                    nqf_quantize_x_q8_0_lds<BLOCK_THREADS>(x4_col, s_xq, s_xd, n_blk, tid);
                    if (!has0) {
                        return;
                    }
                    constexpr int B_STEP = SUB_WARP >> 3;
                    const int b_lane = sub_lane >> 3;
                    const int j      = sub_lane & 7;
                    const char * se_e = se_weights + (size_t) se_slot * se_nb2;
                    const block_q8_0 * b0 = (const block_q8_0 *) (se_e + (size_t) r0 * se_nb1);
                    const block_q8_0 * b1 = has1 ? (const block_q8_0 *) (se_e + (size_t) r1 * se_nb1) : b0;
                    float acc0 = 0.0f, acc1 = 0.0f;
                    for (int b = b_lane; b < n_blk; b += B_STEP) {
                        const int   xq4 = s_xq[b * 8 + j];
                        const float xd  = s_xd[b];
                        const block_q8_0 & bk0 = b0[b];
                        acc0 = fmaf(__half2float(bk0.d) * xd, (float) ggml_cuda_dp4a(nqf_get_int_b2(bk0.qs, j), xq4, 0), acc0);
                        if (has1) {
                            const block_q8_0 & bk1 = b1[b];
                            acc1 = fmaf(__half2float(bk1.d) * xd, (float) ggml_cuda_dp4a(nqf_get_int_b2(bk1.qs, j), xq4, 0), acc1);
                        }
                    }
                    acc0 = warp_reduce_sum<SUB_WARP>(acc0);
                    if (has1) acc1 = warp_reduce_sum<SUB_WARP>(acc1);
                    if (sub_lane == 0) {
                        write_blended(acc0 * w_tok, acc1 * w_tok);
                    }
                    return;
                }
            }
            if (!has0) {
                return;
            }
            float acc0, acc1;
            nqf_se_row2_val<SUB_WARP, SE_KIND>(
                se_weights + (size_t) se_slot * se_nb2, se_nb1,
                x4_col, d_in, d_out, r0, sub_lane, acc0, acc1);
            if (sub_lane == 0) {
                write_blended(acc0 * w_tok, acc1 * w_tok);
            }
            return;
        }
    } else {
        GGML_UNUSED_VARS(se_ids, n_se, se_weights, se_nb1, se_nb2, x4_col);
    }

    float * s_cb = smem;
    if ((((uintptr_t) codebook) & 15) == 0) {
        const float4 * cb4 = (const float4 *) codebook;
        float4 *       sc4 = (float4 *) s_cb;
        for (int i = tid; i < 256; i += BLOCK_THREADS) {
            sc4[i] = cb4[i];
        }
    } else {
        for (int i = tid; i < 1024; i += BLOCK_THREADS) {
            s_cb[i] = codebook[i];
        }
    }
    __syncthreads();
    if (!has0) {
        return;
    }

    const int32_t  slices_mask = (1 << slices_shift) - 1;
    const int64_t  g           = (int64_t) (sub_lane >> slices_shift);
    const int32_t  slice_in_g  = sub_lane & slices_mask;
    const int      grp_leader  = sub_lane & ~slices_mask;
    const float4 * x4          = (const float4 *) (x_col + (int64_t) sub_lane * (SLICE_WORDS * 8));
    const float *  bias_e      = (bias != nullptr) ? (const float *) (bias + (size_t) e * bias_nb1) : nullptr;

    uint4 * s_row_sub = (SLICE_WORDS == 8)
        ? (((uint4 *) (smem + 1024)) + sub_id * (SUB_WARP * 2))
        : nullptr;
    float acc0, acc1;
    nqf_qtip_r4_l10_row2_val<SUB_WARP, SLICE_WORDS>(
        packed_bits + (size_t) e * p_nb2, p_nb1,
        scales      + (size_t) e * s_nb2, s_nb1,
        init_states + (size_t) e * is_nb2, is_nb1,
        s_cb, x_col, x4, csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_e,
        e, d_out, r0, g, slice_in_g, grp_leader, sub_lane, s_row_sub, acc0, acc1);
    if (sub_lane == 0) {
        write_blended(acc0 * w_tok, acc1 * w_tok);
    }
}

// Fast QTIP R == 6 and R == 8 MoE decode kernel (2 rows/sub-warp, fused CSR + bias + SE bypass).
template <int R_VAL, int SUB_WARP, int SE_KIND, bool USE_SX>
static __global__ void nqf_qtip_mul_mat_id_r68_kernel(
        const char *  __restrict__ packed_bits,
        const char *  __restrict__ scales,
        const char *  __restrict__ init_states,
        const float * __restrict__ codebook,
        const char *  __restrict__ x,
        const char *  __restrict__ ids,
        char *        __restrict__ dst,
        int64_t                    d_in,
        int64_t                    d_out,
        int64_t                    n_used,
        int64_t                    n_x,
        int64_t                    n_expert,
        int32_t                    L,
        int32_t                    group_size,
        int32_t                    slices_shift,
        size_t                     p_nb1,
        size_t                     p_nb2,
        size_t                     s_nb1,
        size_t                     s_nb2,
        size_t                     is_nb1,
        size_t                     is_nb2,
        size_t                     x_nb1,
        size_t                     x_nb2,
        size_t                     ids_nb0,
        size_t                     ids_nb1,
        size_t                     dst_nb1,
        size_t                     dst_nb2,
        const int32_t * __restrict__ csr_row_ptr,
        const int32_t * __restrict__ csr_col_idx,
        const char    * __restrict__ csr_val,
        bool                         csr_val_f16,
        const char    * __restrict__ bias,
        size_t                       bias_nb1,
        const int32_t * __restrict__ se_ids,
        int32_t                      n_se,
        const char    * __restrict__ se_weights,
        size_t                       se_nb1,
        size_t                       se_nb2) {
    constexpr int BLOCK_THREADS    = 128;
    constexpr int SUBWARPS_PER_B   = BLOCK_THREADS / SUB_WARP;
    constexpr int ROWS_PER_SUBWARP = 2;
    constexpr int ROWS_PER_BLOCK   = SUBWARPS_PER_B * ROWS_PER_SUBWARP;

    const int64_t pair     = (int64_t) blockIdx.y;
    const int64_t s        = pair % n_used;
    const int64_t t        = pair / n_used;
    const int32_t e        = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
    const int     tid      = (int) threadIdx.x;
    const int     sub_id   = tid / SUB_WARP;
    const int     sub_lane = tid & (SUB_WARP - 1);
    const int64_t r0       = (int64_t) blockIdx.x * ROWS_PER_BLOCK + (int64_t) sub_id * ROWS_PER_SUBWARP;
    const bool    has0     = (r0 < d_out);
    const bool    has1     = (r0 + 1 < d_out);
    const int64_t r1       = has1 ? (r0 + 1) : r0;
    float *       dst_p    = (float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2);

    if (e < 0 || e >= n_expert) {
        if (sub_lane == 0) {
            if (has0) dst_p[r0] = 0.0f;
            if (has1) dst_p[r1] = 0.0f;
        }
        return;
    }

    const int64_t  ix1    = s % n_x;
    const float *  x_col  = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t * x_nb2);
    const float4 * x4_col = (const float4 *) x_col;
    extern __shared__ float smem[];

    if constexpr (SE_KIND != NQF_SE_NONE) {
        int se_slot = -1;
        for (int k = 0; k < n_se; ++k) {
            if (se_ids[k] == e) {
                se_slot = k;
                break;
            }
        }
        if (se_slot >= 0) {
            if constexpr (SE_KIND == NQF_SE_Q8_0) {
                if (d_in <= 4096) {
                    const int n_blk = (int) (d_in / QK8_0);
                    int   * s_xq = (int *) smem;
                    float * s_xd = (float *) (s_xq + (d_in >> 2));
                    nqf_quantize_x_q8_0_lds<BLOCK_THREADS>(x4_col, s_xq, s_xd, n_blk, tid);
                    if (!has0) {
                        return;
                    }
                    constexpr int B_STEP = SUB_WARP >> 3;
                    const int b_lane = sub_lane >> 3;
                    const int j      = sub_lane & 7;
                    const char * se_e = se_weights + (size_t) se_slot * se_nb2;
                    const block_q8_0 * b0 = (const block_q8_0 *) (se_e + (size_t) r0 * se_nb1);
                    const block_q8_0 * b1 = (const block_q8_0 *) (se_e + (size_t) r1 * se_nb1);
                    float acc0 = 0.0f, acc1 = 0.0f;
                    for (int b = b_lane; b < n_blk; b += B_STEP) {
                        const int   xq4 = s_xq[b * 8 + j];
                        const float xd  = s_xd[b];
                        const block_q8_0 & bk0 = b0[b];
                        acc0 = fmaf(__half2float(bk0.d) * xd, (float) ggml_cuda_dp4a(nqf_get_int_b2(bk0.qs, j), xq4, 0), acc0);
                        if (has1) {
                            const block_q8_0 & bk1 = b1[b];
                            acc1 = fmaf(__half2float(bk1.d) * xd, (float) ggml_cuda_dp4a(nqf_get_int_b2(bk1.qs, j), xq4, 0), acc1);
                        }
                    }
                    acc0 = warp_reduce_sum<SUB_WARP>(acc0);
                    if (has1) acc1 = warp_reduce_sum<SUB_WARP>(acc1);
                    if (sub_lane == 0) {
                        dst_p[r0] = acc0;
                        if (has1) dst_p[r1] = acc1;
                    }
                    return;
                }
            }
            if (!has0) {
                return;
            }
            float y0, y1;
            nqf_se_row2_val<SUB_WARP, SE_KIND>(
                se_weights + (size_t) se_slot * se_nb2, se_nb1,
                x4_col, d_in, d_out, r0, sub_lane, y0, y1);
            if (sub_lane == 0) {
                dst_p[r0] = y0;
                if (has1) dst_p[r1] = y1;
            }
            return;
        }
    } else {
        GGML_UNUSED_VARS(se_ids, n_se, se_weights, se_nb1, se_nb2, x4_col);
    }

    const int cb_size = 1 << L;
    float *   s_cb    = smem;
    float *   s_x     = smem + cb_size;

    if ((((uintptr_t) codebook) & 15) == 0 && (cb_size & 3) == 0) {
        const float4 * cb4 = (const float4 *) codebook;
        float4 *       sc4 = (float4 *) s_cb;
        for (int i = tid; i < (cb_size >> 2); i += BLOCK_THREADS) {
            sc4[i] = cb4[i];
        }
    } else {
        for (int i = tid; i < cb_size; i += BLOCK_THREADS) {
            s_cb[i] = codebook[i];
        }
    }
    if constexpr (USE_SX) {
        if ((((uintptr_t) x_col) & 15) == 0 && (d_in & 3) == 0) {
            const float4 * x4_in = (const float4 *) x_col;
            float4 *       sx4   = (float4 *) s_x;
            for (int64_t i = (int64_t) tid; i < (d_in >> 2); i += BLOCK_THREADS) {
                sx4[i] = x4_in[i];
            }
        } else {
            for (int64_t i = (int64_t) tid; i < d_in; i += BLOCK_THREADS) {
                s_x[i] = x_col[i];
            }
        }
    }
    __syncthreads();

    if (!has0) {
        return;
    }

    const float *    x_src   = USE_SX ? s_x : x_col;
    const char *     p_exp   = packed_bits + (size_t) e * p_nb2;
    const char *     s_exp   = scales      + (size_t) e * s_nb2;
    const char *     i_exp   = init_states + (size_t) e * is_nb2;
    const uint32_t * p_u32_0 = (const uint32_t *) (p_exp + (size_t) r0 * p_nb1);
    const uint32_t * p_u32_1 = (const uint32_t *) (p_exp + (size_t) r1 * p_nb1);
    const half *     s_row_0 = (const half *)     (s_exp + (size_t) r0 * s_nb1);
    const half *     s_row_1 = (const half *)     (s_exp + (size_t) r1 * s_nb1);
    const uint16_t * i_row_0 = (const uint16_t *) (i_exp + (size_t) r0 * is_nb1);
    const uint16_t * i_row_1 = (const uint16_t *) (i_exp + (size_t) r1 * is_nb1);
    const float *    bias_e  = (bias != nullptr) ? (const float *) (bias + (size_t) e * bias_nb1) : nullptr;

    constexpr int  CHUNK_SHIFT      = (R_VAL == 6) ? 4 : 2;
    constexpr int  WORDS_PER_CHUNK  = (R_VAL == 6) ? 3 : 1;
    const int64_t  n_groups         = d_in / group_size;
    const int32_t  chunks_per_group = group_size >> CHUNK_SHIFT;
    const int32_t  slices_mask      = (1 << slices_shift) - 1;
    const int32_t  slice_chunks     = chunks_per_group >> slices_shift;
    const int64_t  n_slices         = n_groups << slices_shift;
    const uint32_t state_mask       = (uint32_t) (cb_size - 1);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int64_t sl = sub_lane; sl < n_slices; sl += SUB_WARP) {
        const int64_t    g   = sl >> slices_shift;
        const int32_t    c0  = (int32_t) (sl & (int64_t) slices_mask) * slice_chunks;
        const float      sc0 = __half2float(s_row_0[g]);
        const float      sc1 = __half2float(s_row_1[g]);
        const uint32_t * pg0 = p_u32_0 + g * (int64_t) chunks_per_group * WORDS_PER_CHUNK;
        const uint32_t * pg1 = p_u32_1 + g * (int64_t) chunks_per_group * WORDS_PER_CHUNK;
        uint32_t         st0 = (c0 == 0)
            ? (((uint32_t) i_row_0[g]) & state_mask)
            : ((R_VAL == 6)
                ? nqf_qtip_r6_state_from_prev_w2(pg0[(c0 - 1) * 3 + 2], state_mask)
                : nqf_qtip_r8_state_from_prev_word(pg0[c0 - 1], state_mask));
        uint32_t         st1 = (c0 == 0)
            ? (((uint32_t) i_row_1[g]) & state_mask)
            : ((R_VAL == 6)
                ? nqf_qtip_r6_state_from_prev_w2(pg1[(c0 - 1) * 3 + 2], state_mask)
                : nqf_qtip_r8_state_from_prev_word(pg1[c0 - 1], state_mask));
        const uint32_t * ps0 = pg0 + (int64_t) c0 * WORDS_PER_CHUNK;
        const uint32_t * ps1 = pg1 + (int64_t) c0 * WORDS_PER_CHUNK;
        const float4 *   x4  = (const float4 *) (x_src + g * (int64_t) group_size + ((int64_t) c0 << CHUNK_SHIFT));
        float gsum0 = 0.0f, gsum1 = 0.0f;
        for (int32_t c = 0; c < slice_chunks; ++c) {
            if constexpr (R_VAL == 6) {
                gsum0 += nqf_qtip_r6_dot_chunk(ps0 + c * 3, x4 + c * 4, s_cb, st0, state_mask);
                if (has1) {
                    gsum1 += nqf_qtip_r6_dot_chunk(ps1 + c * 3, x4 + c * 4, s_cb, st1, state_mask);
                }
            } else {
                const float4 xv = x4[c];
                gsum0 += nqf_qtip_r8_dot_word(ps0[c], xv, s_cb, st0, state_mask);
                if (has1) {
                    gsum1 += nqf_qtip_r8_dot_word(ps1[c], xv, s_cb, st1, state_mask);
                }
            }
        }
        acc0 = fmaf(sc0, gsum0, acc0);
        if (has1) {
            acc1 = fmaf(sc1, gsum1, acc1);
        }
    }

    if (csr_row_ptr != nullptr) {
        {
            const int64_t gr = (int64_t) e * d_out + r0;
            const int32_t p0 = csr_row_ptr[gr];
            const int32_t p1 = csr_row_ptr[gr + 1];
            for (int32_t p = p0 + sub_lane; p < p1; p += SUB_WARP) {
                const float v = csr_val_f16
                    ? __half2float(((const half *) csr_val)[p])
                    : ((const float *) csr_val)[p];
                acc0 = fmaf(v, x_src[csr_col_idx[p]], acc0);
            }
        }
        if (has1) {
            const int64_t gr = (int64_t) e * d_out + r1;
            const int32_t p0 = csr_row_ptr[gr];
            const int32_t p1 = csr_row_ptr[gr + 1];
            for (int32_t p = p0 + sub_lane; p < p1; p += SUB_WARP) {
                const float v = csr_val_f16
                    ? __half2float(((const half *) csr_val)[p])
                    : ((const float *) csr_val)[p];
                acc1 = fmaf(v, x_src[csr_col_idx[p]], acc1);
            }
        }
    }

    acc0 = warp_reduce_sum<SUB_WARP>(acc0);
    if (has1) {
        acc1 = warp_reduce_sum<SUB_WARP>(acc1);
    }
    if (sub_lane == 0) {
        if (bias_e != nullptr) {
            acc0 += bias_e[r0];
            if (has1) acc1 += bias_e[r1];
        }
        dst_p[r0] = acc0;
        if (has1) dst_p[r1] = acc1;
    }
}

// ============================================================================
// FLUTE Coalesced MoE Decode Kernel (with SVDQ + CSR + Bias + SE Bypass)
// ============================================================================

template <int BITS, int SE_KIND, bool USE_SX, bool DOWN_W_RES = false>
static __global__ void nqf_flute_id_fast_kernel(
        const char *  __restrict__ packed,
        const char *  __restrict__ scales,
        const float * __restrict__ vec_lut,
        const char *  __restrict__ x,
        const char *  __restrict__ ids,
        const float * __restrict__ Z,
        const char *  __restrict__ l1,
        char *        __restrict__ dst,
        int64_t                    d_in,
        int64_t                    d_out,
        int64_t                    n_used,
        int64_t                    n_x,
        int64_t                    n_expert,
        int32_t                    group_size,
        int32_t                    wpg_shift,
        int32_t                    rank,
        size_t                     p_nb1,
        size_t                     p_nb2,
        size_t                     s_nb1,
        size_t                     s_nb2,
        size_t                     x_nb1,
        size_t                     x_nb2,
        size_t                     ids_nb0,
        size_t                     ids_nb1,
        size_t                     l1_nb1,
        size_t                     l1_nb2,
        size_t                     dst_nb1,
        size_t                     dst_nb2,
        const int32_t * __restrict__ csr_row_ptr,
        const int32_t * __restrict__ csr_col_idx,
        const char    * __restrict__ csr_val,
        bool                         csr_val_f16,
        const char    * __restrict__ bias,
        size_t                       bias_nb1,
        const int32_t * __restrict__ se_ids,
        int32_t                      n_se,
        const char    * __restrict__ se_weights,
        size_t                       se_nb1,
        size_t                       se_nb2,
        const char    * __restrict__ add_ext,
        size_t                       add_ext_nb1,
        size_t                       add_ext_nb2,
        const float   * __restrict__ weights = nullptr,
        const float   * __restrict__ hb      = nullptr,
        const float   * __restrict__ hs      = nullptr,
        const char    * __restrict__ res     = nullptr,
        size_t                       res_nb1 = 0,
        const float   * __restrict__ rb      = nullptr,
        const float   * __restrict__ rs      = nullptr,
        int64_t                      hb_len  = 0,
        int64_t                      hs_len  = 0,
        int64_t                      rb_len  = 0,
        int64_t                      rs_len  = 0) {
    constexpr int BLOCK_THREADS    = 128;
    constexpr int SUB_WARP         = WARP_SIZE;
    constexpr int SUBWARPS_PER_B   = BLOCK_THREADS / SUB_WARP;
    constexpr int ROWS_PER_SUBWARP = 2;
    constexpr int ROWS_PER_BLOCK   = SUBWARPS_PER_B * ROWS_PER_SUBWARP;
    constexpr int VALS_PER_WORD    = nqf_flute_chunk_vals(BITS);
    constexpr int LUT_FLOATS       = nqf_flute_lut_floats(BITS);

    const int64_t pair     = (int64_t) blockIdx.y;
    const int64_t s        = pair % n_used;
    const int64_t t        = pair / n_used;
    const int32_t e        = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
    const int     tid      = (int) threadIdx.x;
    const int     sub_id   = tid / SUB_WARP;
    const int     sub_lane = tid & (SUB_WARP - 1);
    const int64_t r0       = (int64_t) blockIdx.x * ROWS_PER_BLOCK + (int64_t) sub_id * ROWS_PER_SUBWARP;
    const bool    has0     = (r0 < d_out);
    const bool    has1     = (r0 + 1 < d_out);
    const int64_t r1       = has1 ? (r0 + 1) : r0;
    float *       dst_p    = (float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2);

    auto write_out = [&](int64_t r, float v) {
        if constexpr (DOWN_W_RES) {
            const float * res_col = (const float *) (res + (size_t) t * res_nb1);
            const float   h_val   = v * weights[t];
            const float   h_b     = hb[(hb_len > 1) ? r : 0];
            const float   h_s     = hs[(hs_len > 1) ? r : 0];
            const float   r_b     = rb[(rb_len > 1) ? r : 0];
            const float   r_s     = rs[(rs_len > 1) ? r : 0];
            dst_p[r] = fmaf(h_val + h_b, h_s, (res_col[r] + r_b) * r_s);
        } else {
            GGML_UNUSED_VARS(weights, hb, hs, res, res_nb1, rb, rs, hb_len, hs_len, rb_len, rs_len);
            dst_p[r] = v;
        }
    };

    if (e < 0 || e >= n_expert) {
        if (sub_lane == 0) {
            const float * ae = add_ext ? (const float *) (add_ext + (size_t) s * add_ext_nb1 + (size_t) t * add_ext_nb2) : nullptr;
            if (has0) write_out(r0, ae ? ae[r0] : 0.0f);
            if (has1) write_out(r1, ae ? ae[r1] : 0.0f);
        }
        return;
    }

    const int64_t  ix1    = s % n_x;
    const float *  x_col  = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t * x_nb2);
    const float4 * x4_col = (const float4 *) x_col;
    extern __shared__ float smem[];

    if constexpr (SE_KIND != NQF_SE_NONE) {
        int se_slot = -1;
        for (int k = 0; k < n_se; ++k) {
            if (se_ids[k] == e) {
                se_slot = k;
                break;
            }
        }
        if (se_slot >= 0) {
            if constexpr (SE_KIND == NQF_SE_Q8_0) {
                if (d_in <= 4096) {
                    const int n_blk = (int) (d_in / QK8_0);
                    int   * s_xq = (int *) smem;
                    float * s_xd = (float *) (s_xq + (d_in >> 2));
                    nqf_quantize_x_q8_0_lds<BLOCK_THREADS>(x4_col, s_xq, s_xd, n_blk, tid);
                    if (!has0) {
                        return;
                    }
                    constexpr int B_STEP = SUB_WARP >> 3;
                    const int b_lane = sub_lane >> 3;
                    const int j      = sub_lane & 7;
                    const char * se_e = se_weights + (size_t) se_slot * se_nb2;
                    const block_q8_0 * b0 = (const block_q8_0 *) (se_e + (size_t) r0 * se_nb1);
                    const block_q8_0 * b1 = (const block_q8_0 *) (se_e + (size_t) r1 * se_nb1);
                    float acc0 = 0.0f, acc1 = 0.0f;
                    for (int b = b_lane; b < n_blk; b += B_STEP) {
                        const int   xq4 = s_xq[b * 8 + j];
                        const float xd  = s_xd[b];
                        const block_q8_0 & bk0 = b0[b];
                        acc0 = fmaf(__half2float(bk0.d) * xd, (float) ggml_cuda_dp4a(nqf_get_int_b2(bk0.qs, j), xq4, 0), acc0);
                        if (has1) {
                            const block_q8_0 & bk1 = b1[b];
                            acc1 = fmaf(__half2float(bk1.d) * xd, (float) ggml_cuda_dp4a(nqf_get_int_b2(bk1.qs, j), xq4, 0), acc1);
                        }
                    }
                    acc0 = warp_reduce_sum<SUB_WARP>(acc0);
                    if (has1) acc1 = warp_reduce_sum<SUB_WARP>(acc1);
                    if (sub_lane == 0) {
                        write_out(r0, acc0);
                        if (has1) write_out(r1, acc1);
                    }
                    return;
                }
            }
            if (!has0) {
                return;
            }
            float y0, y1;
            nqf_se_row2_val<SUB_WARP, SE_KIND>(
                se_weights + (size_t) se_slot * se_nb2, se_nb1,
                x4_col, d_in, d_out, r0, sub_lane, y0, y1);
            if (sub_lane == 0) {
                write_out(r0, y0);
                if (has1) write_out(r1, y1);
            }
            return;
        }
    } else {
        GGML_UNUSED_VARS(se_ids, n_se, se_weights, se_nb1, se_nb2, x4_col);
    }

    float * s_lut_f = smem;
    float * s_x     = smem + LUT_FLOATS;

    if ((((uintptr_t) vec_lut) & 15) == 0) {
        const float4 * lut4 = (const float4 *) vec_lut;
        float4 *       sl4  = (float4 *) s_lut_f;
        for (int i = tid; i < (LUT_FLOATS >> 2); i += BLOCK_THREADS) {
            sl4[i] = lut4[i];
        }
    } else {
        for (int i = tid; i < LUT_FLOATS; i += BLOCK_THREADS) {
            s_lut_f[i] = vec_lut[i];
        }
    }
    if constexpr (USE_SX) {
        if ((((uintptr_t) x_col) & 15) == 0 && (d_in & 3) == 0) {
            const float4 * x4_in = (const float4 *) x_col;
            float4 *       sx4   = (float4 *) s_x;
            for (int64_t i = (int64_t) tid; i < (d_in >> 2); i += BLOCK_THREADS) {
                sx4[i] = x4_in[i];
            }
        } else {
            for (int64_t i = (int64_t) tid; i < d_in; i += BLOCK_THREADS) {
                s_x[i] = x_col[i];
            }
        }
    }
    __syncthreads();

    if (!has0) {
        return;
    }

    const float *    x_src   = USE_SX ? s_x : x_col;
    const float4 *   x4      = (const float4 *) x_src;
    const char *     p_exp   = packed + (size_t) e * p_nb2;
    const char *     s_exp   = scales + (size_t) e * s_nb2;
    const uint32_t * p_u32_0 = (const uint32_t *) (p_exp + (size_t) r0 * p_nb1);
    const uint32_t * p_u32_1 = (const uint32_t *) (p_exp + (size_t) r1 * p_nb1);
    const half *     s_row_0 = (const half *)     (s_exp + (size_t) r0 * s_nb1);
    const half *     s_row_1 = (const half *)     (s_exp + (size_t) r1 * s_nb1);
    const float *    bias_e  = (bias != nullptr) ? (const float *) (bias + (size_t) e * bias_nb1) : nullptr;

    const int64_t n_groups        = d_in / group_size;
    const int32_t words_per_group = group_size / VALS_PER_WORD;
    const int64_t total_words     = d_in / VALS_PER_WORD;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    auto accum_word_pair = [&](int64_t w_idx, float sc0, float sc1) {
        acc0 = fmaf(sc0, nqf_flute_dot_chunk<BITS>(p_u32_0, s_lut_f, x4, w_idx), acc0);
        acc1 = fmaf(sc1, nqf_flute_dot_chunk<BITS>(p_u32_1, s_lut_f, x4, w_idx), acc1);
    };

    if (wpg_shift >= 0) {
        // 64-bit uint2 fast path for 4-bit FLUTE when each uint2 (16 weights) stays inside one scale group:
        // doubles memory request width and halves scale loads + loop overhead.
        if constexpr (BITS == 4) {
            if (wpg_shift >= 1 && (total_words & 1) == 0 &&
                (((uintptr_t) p_u32_0) & 7) == 0 && (((uintptr_t) p_u32_1) & 7) == 0) {
                const uint2 *  p_u2_0   = (const uint2 *)  p_u32_0;
                const uint2 *  p_u2_1   = (const uint2 *)  p_u32_1;
                const float2 * s_lut2   = (const float2 *) s_lut_f;
                const int64_t  n_u2     = total_words >> 1;
                const int32_t  u2_shift = wpg_shift - 1;
                for (int64_t ui = sub_lane; ui < n_u2; ui += SUB_WARP) {
                    const int64_t g   = ui >> u2_shift;
                    const float   sc0 = __half2float(s_row_0[g]);
                    const float   sc1 = __half2float(s_row_1[g]);
                    const uint2   q0  = p_u2_0[ui];
                    const uint2   q1  = p_u2_1[ui];

                    auto dot_u1 = [&](uint32_t w, const float4 & xv0, const float4 & xv1) -> float {
                        const float2 a0 = s_lut2[ w        & 0xFFu];
                        const float2 a1 = s_lut2[(w >>  8) & 0xFFu];
                        const float2 a2 = s_lut2[(w >> 16) & 0xFFu];
                        const float2 a3 = s_lut2[(w >> 24) & 0xFFu];
                        return fmaf(xv0.x, a0.x, fmaf(xv0.y, a0.y,
                               fmaf(xv0.z, a1.x, fmaf(xv0.w, a1.y,
                               fmaf(xv1.x, a2.x, fmaf(xv1.y, a2.y,
                               fmaf(xv1.z, a3.x,      xv1.w * a3.y)))))));
                    };
                    float d0, d1;
                    {
                        const float4 xa = x4[ui * 4 + 0];
                        const float4 xb = x4[ui * 4 + 1];
                        d0 = dot_u1(q0.x, xa, xb);
                        d1 = dot_u1(q1.x, xa, xb);
                    }
                    {
                        const float4 xc = x4[ui * 4 + 2];
                        const float4 xd = x4[ui * 4 + 3];
                        d0 += dot_u1(q0.y, xc, xd);
                        d1 += dot_u1(q1.y, xc, xd);
                    }
                    acc0 = fmaf(sc0, d0, acc0);
                    acc1 = fmaf(sc1, d1, acc1);
                }
            } else {
                for (int64_t w_idx = sub_lane; w_idx < total_words; w_idx += SUB_WARP) {
                    const int64_t g   = w_idx >> wpg_shift;
                    const float   sc0 = __half2float(s_row_0[g]);
                    const float   sc1 = __half2float(s_row_1[g]);
                    accum_word_pair(w_idx, sc0, sc1);
                }
            }
        } else {
            // Power-of-2 words_per_group: 100% lane utilization, 100% coalesced uint32 loads, zero division.
            for (int64_t w_idx = sub_lane; w_idx < total_words; w_idx += SUB_WARP) {
                const int64_t g   = w_idx >> wpg_shift;
                const float   sc0 = __half2float(s_row_0[g]);
                const float   sc1 = __half2float(s_row_1[g]);
                accum_word_pair(w_idx, sc0, sc1);
            }
        }
    } else {
        // General words_per_group: outer group loop avoids 64-bit integer division.
        for (int64_t g = 0; g < n_groups; ++g) {
            const float   sc0    = __half2float(s_row_0[g]);
            const float   sc1    = __half2float(s_row_1[g]);
            const int64_t w_base = g * (int64_t) words_per_group;
            for (int32_t w = sub_lane; w < words_per_group; w += SUB_WARP) {
                accum_word_pair(w_base + w, sc0, sc1);
            }
        }
    }

    if (Z != nullptr && l1 != nullptr && rank > 0) {
        const float * z_row   = Z + pair * (int64_t) rank;
        const half  * l1_row0 = (const half *) (l1 + (size_t) r0 * l1_nb1 + (size_t) e * l1_nb2);
        const half  * l1_row1 = (const half *) (l1 + (size_t) r1 * l1_nb1 + (size_t) e * l1_nb2);
        for (int32_t j = sub_lane; j < rank; j += SUB_WARP) {
            const float zv = z_row[j];
            acc0 = fmaf(zv, __half2float(l1_row0[j]), acc0);
            if (has1) {
                acc1 = fmaf(zv, __half2float(l1_row1[j]), acc1);
            }
        }
    }

    if (csr_row_ptr != nullptr) {
        {
            const int64_t gr = (int64_t) e * d_out + r0;
            const int32_t p0 = csr_row_ptr[gr];
            const int32_t p1 = csr_row_ptr[gr + 1];
            for (int32_t p = p0 + sub_lane; p < p1; p += SUB_WARP) {
                const int32_t c = csr_col_idx[p];
                const float   v = csr_val_f16
                    ? __half2float(((const half *) csr_val)[p])
                    : ((const float *) csr_val)[p];
                acc0 = fmaf(v, x_src[c], acc0);
            }
        }
        if (has1) {
            const int64_t gr = (int64_t) e * d_out + r1;
            const int32_t p0 = csr_row_ptr[gr];
            const int32_t p1 = csr_row_ptr[gr + 1];
            for (int32_t p = p0 + sub_lane; p < p1; p += SUB_WARP) {
                const int32_t c = csr_col_idx[p];
                const float   v = csr_val_f16
                    ? __half2float(((const half *) csr_val)[p])
                    : ((const float *) csr_val)[p];
                acc1 = fmaf(v, x_src[c], acc1);
            }
        }
    }

    acc0 = warp_reduce_sum<SUB_WARP>(acc0);
    if (has1) {
        acc1 = warp_reduce_sum<SUB_WARP>(acc1);
    }
    if (sub_lane == 0) {
        if (bias_e != nullptr) {
            acc0 += bias_e[r0];
            if (has1) acc1 += bias_e[r1];
        }
        if (add_ext != nullptr) {
            const float * ae = (const float *) (add_ext + (size_t) s * add_ext_nb1 + (size_t) t * add_ext_nb2);
            acc0 += ae[r0];
            if (has1) acc1 += ae[r1];
        }
        write_out(r0, acc0);
        if (has1) write_out(r1, acc1);
    }
}

// Fused FLUTE MoE Gate + Up + SwiGLU Decode Kernel (loads x into shared memory ONCE for both projections;
// supports optional SVDQ + CSR + Bias + SE Bypass).
template <int BITS, int SE_KIND, bool USE_SX>
static __global__ void nqf_flute_id_gate_up_swiglu_kernel(
        const char  * __restrict__ up_packed,
        const char  * __restrict__ up_scales,
        const float * __restrict__ up_lut,
        const float * __restrict__ up_Z,
        const char  * __restrict__ up_l1,
        size_t                     up_p_nb1,
        size_t                     up_p_nb2,
        size_t                     up_s_nb1,
        size_t                     up_s_nb2,
        size_t                     up_l1_nb1,
        size_t                     up_l1_nb2,
        const int32_t * __restrict__ up_csr_rp,
        const int32_t * __restrict__ up_csr_ci,
        const char    * __restrict__ up_csr_val,
        bool                         up_csr_f16,
        const char    * __restrict__ up_bias,
        size_t                       up_bias_nb1,
        const int32_t * __restrict__ up_se_ids,
        int32_t                      up_n_se,
        const char    * __restrict__ up_se_w,
        size_t                       up_se_nb1,
        size_t                       up_se_nb2,
        const char  * __restrict__ gt_packed,
        const char  * __restrict__ gt_scales,
        const float * __restrict__ gt_lut,
        const float * __restrict__ gt_Z,
        const char  * __restrict__ gt_l1,
        size_t                     gt_p_nb1,
        size_t                     gt_p_nb2,
        size_t                     gt_s_nb1,
        size_t                     gt_s_nb2,
        size_t                     gt_l1_nb1,
        size_t                     gt_l1_nb2,
        const int32_t * __restrict__ gt_csr_rp,
        const int32_t * __restrict__ gt_csr_ci,
        const char    * __restrict__ gt_csr_val,
        bool                         gt_csr_f16,
        const char    * __restrict__ gt_bias,
        size_t                       gt_bias_nb1,
        const int32_t * __restrict__ gt_se_ids,
        int32_t                      gt_n_se,
        const char    * __restrict__ gt_se_w,
        size_t                       gt_se_nb1,
        size_t                       gt_se_nb2,
        const char  * __restrict__ x,
        const char  * __restrict__ ids,
        char        * __restrict__ dst,
        int64_t                    d_in,
        int64_t                    d_out,
        int64_t                    n_used,
        int64_t                    n_x,
        int64_t                    n_expert,
        int32_t                    group_size,
        int32_t                    wpg_shift,
        int32_t                    up_rank,
        int32_t                    gt_rank,
        size_t                     x_nb1,
        size_t                     x_nb2,
        size_t                     ids_nb0,
        size_t                     ids_nb1,
        size_t                     dst_nb1,
        size_t                     dst_nb2,
        const char  * __restrict__ up_add,
        size_t                     up_add_nb1,
        size_t                     up_add_nb2,
        const char  * __restrict__ gt_add,
        size_t                     gt_add_nb1,
        size_t                     gt_add_nb2) {
    constexpr int BLOCK_THREADS    = 128;
    constexpr int SUB_WARP         = WARP_SIZE;
    constexpr int SUBWARPS_PER_B   = BLOCK_THREADS / SUB_WARP;
    constexpr int ROWS_PER_SUBWARP = 2;
    constexpr int ROWS_PER_BLOCK   = SUBWARPS_PER_B * ROWS_PER_SUBWARP;
    constexpr int VALS_PER_WORD    = nqf_flute_chunk_vals(BITS);
    constexpr int LUT_FLOATS       = nqf_flute_lut_floats(BITS);

    const int64_t pair     = (int64_t) blockIdx.y;
    const int64_t s        = pair % n_used;
    const int64_t t        = pair / n_used;
    const int32_t e        = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
    const int     tid      = (int) threadIdx.x;
    const int     sub_id   = tid / SUB_WARP;
    const int     sub_lane = tid & (SUB_WARP - 1);
    const int64_t r0       = (int64_t) blockIdx.x * ROWS_PER_BLOCK + (int64_t) sub_id * ROWS_PER_SUBWARP;
    const bool    has0     = (r0 < d_out);
    const bool    has1     = (r0 + 1 < d_out);
    const int64_t r1       = has1 ? (r0 + 1) : r0;
    float *       dst_p    = (float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2);

    if (e < 0 || e >= n_expert) {
        if (sub_lane == 0) {
            const float * ua = up_add ? (const float *) (up_add + (size_t) s * up_add_nb1 + (size_t) t * up_add_nb2) : nullptr;
            const float * ga = gt_add ? (const float *) (gt_add + (size_t) s * gt_add_nb1 + (size_t) t * gt_add_nb2) : nullptr;
            if (has0) {
                const float u = ua ? ua[r0] : 0.0f;
                const float g = ga ? ga[r0] : 0.0f;
                dst_p[r0] = (ua || ga) ? ((g / (1.0f + __expf(-g))) * u) : 0.0f;
            }
            if (has1) {
                const float u = ua ? ua[r1] : 0.0f;
                const float g = ga ? ga[r1] : 0.0f;
                dst_p[r1] = (ua || ga) ? ((g / (1.0f + __expf(-g))) * u) : 0.0f;
            }
        }
        return;
    }

    const int64_t  ix1    = s % n_x;
    const float *  x_col  = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t * x_nb2);
    const float4 * x4_col = (const float4 *) x_col;
    extern __shared__ float smem[];

    int up_se_slot = -1;
    int gt_se_slot = -1;
    if constexpr (SE_KIND != NQF_SE_NONE) {
        for (int k = 0; k < up_n_se; ++k) {
            if (up_se_ids[k] == e) {
                up_se_slot = k;
                break;
            }
        }
        for (int k = 0; k < gt_n_se; ++k) {
            if (gt_se_ids[k] == e) {
                gt_se_slot = k;
                break;
            }
        }
        if (up_se_slot >= 0 && gt_se_slot >= 0) {
            if constexpr (SE_KIND == NQF_SE_Q8_0) {
                if (d_in <= 4096) {
                    const int n_blk = (int) (d_in / QK8_0);
                    int   * s_xq = (int *) smem;
                    float * s_xd = (float *) (s_xq + (d_in >> 2));
                    nqf_quantize_x_q8_0_lds<BLOCK_THREADS>(x4_col, s_xq, s_xd, n_blk, tid);
                    if (!has0) return;
                    constexpr int B_STEP = SUB_WARP >> 3;
                    const int b_lane = sub_lane >> 3;
                    const int j      = sub_lane & 7;
                    const char * ue = up_se_w + (size_t) up_se_slot * up_se_nb2;
                    const char * ge = gt_se_w + (size_t) gt_se_slot * gt_se_nb2;
                    const block_q8_0 * ub0 = (const block_q8_0 *) (ue + (size_t) r0 * up_se_nb1);
                    const block_q8_0 * ub1 = (const block_q8_0 *) (ue + (size_t) r1 * up_se_nb1);
                    const block_q8_0 * gb0 = (const block_q8_0 *) (ge + (size_t) r0 * gt_se_nb1);
                    const block_q8_0 * gb1 = (const block_q8_0 *) (ge + (size_t) r1 * gt_se_nb1);
                    float u0 = 0.0f, u1 = 0.0f, g0 = 0.0f, g1 = 0.0f;
                    for (int b = b_lane; b < n_blk; b += B_STEP) {
                        const int   xq4 = s_xq[b * 8 + j];
                        const float xd  = s_xd[b];
                        u0 = fmaf(__half2float(ub0[b].d) * xd, (float) ggml_cuda_dp4a(nqf_get_int_b2(ub0[b].qs, j), xq4, 0), u0);
                        g0 = fmaf(__half2float(gb0[b].d) * xd, (float) ggml_cuda_dp4a(nqf_get_int_b2(gb0[b].qs, j), xq4, 0), g0);
                        if (has1) {
                            u1 = fmaf(__half2float(ub1[b].d) * xd, (float) ggml_cuda_dp4a(nqf_get_int_b2(ub1[b].qs, j), xq4, 0), u1);
                            g1 = fmaf(__half2float(gb1[b].d) * xd, (float) ggml_cuda_dp4a(nqf_get_int_b2(gb1[b].qs, j), xq4, 0), g1);
                        }
                    }
                    u0 = warp_reduce_sum<SUB_WARP>(u0);
                    g0 = warp_reduce_sum<SUB_WARP>(g0);
                    if (has1) {
                        u1 = warp_reduce_sum<SUB_WARP>(u1);
                        g1 = warp_reduce_sum<SUB_WARP>(g1);
                    }
                    if (sub_lane == 0) {
                        dst_p[r0] = (g0 / (1.0f + __expf(-g0))) * u0;
                        if (has1) dst_p[r1] = (g1 / (1.0f + __expf(-g1))) * u1;
                    }
                    return;
                }
            }
            if (!has0) return;
            float u0, u1, g0, g1;
            nqf_se_row2_val<SUB_WARP, SE_KIND>(up_se_w + (size_t) up_se_slot * up_se_nb2, up_se_nb1, x4_col, d_in, d_out, r0, sub_lane, u0, u1);
            nqf_se_row2_val<SUB_WARP, SE_KIND>(gt_se_w + (size_t) gt_se_slot * gt_se_nb2, gt_se_nb1, x4_col, d_in, d_out, r0, sub_lane, g0, g1);
            if (sub_lane == 0) {
                dst_p[r0] = (g0 / (1.0f + __expf(-g0))) * u0;
                if (has1) dst_p[r1] = (g1 / (1.0f + __expf(-g1))) * u1;
            }
            return;
        }
    } else {
        GGML_UNUSED_VARS(up_se_ids, up_n_se, up_se_w, up_se_nb1, up_se_nb2, gt_se_ids, gt_n_se, gt_se_w, gt_se_nb1, gt_se_nb2, x4_col);
    }

    float * s_lut_up = smem;
    float * s_lut_gt = smem + LUT_FLOATS;
    float * s_x      = smem + 2 * LUT_FLOATS;

    auto load_lut = [&](const float * src_lut, float * dst_lut) {
        if ((((uintptr_t) src_lut) & 15) == 0) {
            const float4 * l4 = (const float4 *) src_lut;
            float4 *       s4 = (float4 *) dst_lut;
            for (int i = tid; i < (LUT_FLOATS >> 2); i += BLOCK_THREADS) {
                s4[i] = l4[i];
            }
        } else {
            for (int i = tid; i < LUT_FLOATS; i += BLOCK_THREADS) {
                dst_lut[i] = src_lut[i];
            }
        }
    };
    load_lut(up_lut, s_lut_up);
    load_lut(gt_lut, s_lut_gt);
    if constexpr (USE_SX) {
        if ((((uintptr_t) x_col) & 15) == 0 && (d_in & 3) == 0) {
            const float4 * x4_in = (const float4 *) x_col;
            float4 *       sx4   = (float4 *) s_x;
            for (int64_t i = (int64_t) tid; i < (d_in >> 2); i += BLOCK_THREADS) {
                sx4[i] = x4_in[i];
            }
        } else {
            for (int64_t i = (int64_t) tid; i < d_in; i += BLOCK_THREADS) {
                s_x[i] = x_col[i];
            }
        }
    }
    __syncthreads();

    if (!has0) {
        return;
    }

    const float  * x_src = USE_SX ? s_x : x_col;
    const float4 * x4    = (const float4 *) x_src;

    const int64_t n_groups        = d_in / group_size;
    const int32_t words_per_group = group_size / VALS_PER_WORD;
    const int64_t total_words     = d_in / VALS_PER_WORD;

    const char * up_p_e = up_packed + (size_t) e * up_p_nb2;
    const char * up_s_e = up_scales + (size_t) e * up_s_nb2;
    const uint32_t * up_w0 = (const uint32_t *) (up_p_e + (size_t) r0 * up_p_nb1);
    const uint32_t * up_w1 = (const uint32_t *) (up_p_e + (size_t) r1 * up_p_nb1);
    const half     * up_sc0 = (const half *)    (up_s_e + (size_t) r0 * up_s_nb1);
    const half     * up_sc1 = (const half *)    (up_s_e + (size_t) r1 * up_s_nb1);

    const char * gt_p_e = gt_packed + (size_t) e * gt_p_nb2;
    const char * gt_s_e = gt_scales + (size_t) e * gt_s_nb2;
    const uint32_t * gt_w0 = (const uint32_t *) (gt_p_e + (size_t) r0 * gt_p_nb1);
    const uint32_t * gt_w1 = (const uint32_t *) (gt_p_e + (size_t) r1 * gt_p_nb1);
    const half     * gt_sc0 = (const half *)    (gt_s_e + (size_t) r0 * gt_s_nb1);
    const half     * gt_sc1 = (const half *)    (gt_s_e + (size_t) r1 * gt_s_nb1);

    float acc_u0 = 0.0f, acc_u1 = 0.0f;
    float acc_g0 = 0.0f, acc_g1 = 0.0f;

    auto accum_both = [&](int64_t w_idx, float us0, float us1, float gs0, float gs1) {
        acc_u0 = fmaf(us0, nqf_flute_dot_chunk<BITS>(up_w0, s_lut_up, x4, w_idx), acc_u0);
        acc_u1 = fmaf(us1, nqf_flute_dot_chunk<BITS>(up_w1, s_lut_up, x4, w_idx), acc_u1);
        acc_g0 = fmaf(gs0, nqf_flute_dot_chunk<BITS>(gt_w0, s_lut_gt, x4, w_idx), acc_g0);
        acc_g1 = fmaf(gs1, nqf_flute_dot_chunk<BITS>(gt_w1, s_lut_gt, x4, w_idx), acc_g1);
    };

    if (wpg_shift >= 0) {
        if constexpr (BITS == 4) {
            if (wpg_shift >= 1 && (total_words & 1) == 0 &&
                (((uintptr_t) up_w0) & 7) == 0 && (((uintptr_t) up_w1) & 7) == 0 &&
                (((uintptr_t) gt_w0) & 7) == 0 && (((uintptr_t) gt_w1) & 7) == 0) {
                const uint2 *  up_u2_0  = (const uint2 *)  up_w0;
                const uint2 *  up_u2_1  = (const uint2 *)  up_w1;
                const uint2 *  gt_u2_0  = (const uint2 *)  gt_w0;
                const uint2 *  gt_u2_1  = (const uint2 *)  gt_w1;
                const float2 * lu2      = (const float2 *) s_lut_up;
                const float2 * lg2      = (const float2 *) s_lut_gt;
                const int64_t  n_u2     = total_words >> 1;
                const int32_t  u2_shift = wpg_shift - 1;
                for (int64_t ui = sub_lane; ui < n_u2; ui += SUB_WARP) {
                    const int64_t g  = ui >> u2_shift;
                    const uint2   u0 = up_u2_0[ui];
                    const uint2   u1 = up_u2_1[ui];
                    const uint2   g0 = gt_u2_0[ui];
                    const uint2   g1 = gt_u2_1[ui];

                    auto dot_u1 = [&](uint32_t w, const float2 * lut2, const float4 & xv0, const float4 & xv1) -> float {
                        const float2 a0 = lut2[ w        & 0xFFu];
                        const float2 a1 = lut2[(w >>  8) & 0xFFu];
                        const float2 a2 = lut2[(w >> 16) & 0xFFu];
                        const float2 a3 = lut2[(w >> 24) & 0xFFu];
                        return fmaf(xv0.x, a0.x, fmaf(xv0.y, a0.y,
                               fmaf(xv0.z, a1.x, fmaf(xv0.w, a1.y,
                               fmaf(xv1.x, a2.x, fmaf(xv1.y, a2.y,
                               fmaf(xv1.z, a3.x,      xv1.w * a3.y)))))));
                    };
                    float du0, du1, dg0, dg1;
                    {
                        const float4 xa = x4[ui * 4 + 0];
                        const float4 xb = x4[ui * 4 + 1];
                        du0 = dot_u1(u0.x, lu2, xa, xb);
                        du1 = dot_u1(u1.x, lu2, xa, xb);
                        dg0 = dot_u1(g0.x, lg2, xa, xb);
                        dg1 = dot_u1(g1.x, lg2, xa, xb);
                    }
                    {
                        const float4 xc = x4[ui * 4 + 2];
                        const float4 xd = x4[ui * 4 + 3];
                        du0 += dot_u1(u0.y, lu2, xc, xd);
                        du1 += dot_u1(u1.y, lu2, xc, xd);
                        dg0 += dot_u1(g0.y, lg2, xc, xd);
                        dg1 += dot_u1(g1.y, lg2, xc, xd);
                    }
                    acc_u0 = fmaf(__half2float(up_sc0[g]), du0, acc_u0);
                    acc_u1 = fmaf(__half2float(up_sc1[g]), du1, acc_u1);
                    acc_g0 = fmaf(__half2float(gt_sc0[g]), dg0, acc_g0);
                    acc_g1 = fmaf(__half2float(gt_sc1[g]), dg1, acc_g1);
                }
            } else {
                for (int64_t w_idx = sub_lane; w_idx < total_words; w_idx += SUB_WARP) {
                    const int64_t g = w_idx >> wpg_shift;
                    accum_both(w_idx,
                               __half2float(up_sc0[g]), __half2float(up_sc1[g]),
                               __half2float(gt_sc0[g]), __half2float(gt_sc1[g]));
                }
            }
        } else {
            for (int64_t w_idx = sub_lane; w_idx < total_words; w_idx += SUB_WARP) {
                const int64_t g = w_idx >> wpg_shift;
                accum_both(w_idx,
                           __half2float(up_sc0[g]), __half2float(up_sc1[g]),
                           __half2float(gt_sc0[g]), __half2float(gt_sc1[g]));
            }
        }
    } else {
        for (int64_t g = 0; g < n_groups; ++g) {
            const float   us0    = __half2float(up_sc0[g]);
            const float   us1    = __half2float(up_sc1[g]);
            const float   gs0    = __half2float(gt_sc0[g]);
            const float   gs1    = __half2float(gt_sc1[g]);
            const int64_t w_base = g * (int64_t) words_per_group;
            for (int32_t w = sub_lane; w < words_per_group; w += SUB_WARP) {
                accum_both(w_base + w, us0, us1, gs0, gs1);
            }
        }
    }

    auto add_svdq_csr = [&](const float * Z_p, const char * l1_p, int32_t rnk, size_t l1_nb1, size_t l1_nb2,
                            const int32_t * rp, const int32_t * ci, const char * cv, bool cf16,
                            float & a0, float & a1) {
        if (Z_p != nullptr && l1_p != nullptr && rnk > 0) {
            const float * zr  = Z_p + pair * (int64_t) rnk;
            const half  * lr0 = (const half *) (l1_p + (size_t) r0 * l1_nb1 + (size_t) e * l1_nb2);
            const half  * lr1 = (const half *) (l1_p + (size_t) r1 * l1_nb1 + (size_t) e * l1_nb2);
            for (int32_t j = sub_lane; j < rnk; j += SUB_WARP) {
                const float zv = zr[j];
                a0 = fmaf(zv, __half2float(lr0[j]), a0);
                if (has1) a1 = fmaf(zv, __half2float(lr1[j]), a1);
            }
        }
        if (rp != nullptr) {
            {
                const int64_t gr = (int64_t) e * d_out + r0;
                const int32_t p0 = rp[gr], p1 = rp[gr + 1];
                for (int32_t p = p0 + sub_lane; p < p1; p += SUB_WARP) {
                    const float v = cf16 ? __half2float(((const half *) cv)[p]) : ((const float *) cv)[p];
                    a0 = fmaf(v, x_src[ci[p]], a0);
                }
            }
            if (has1) {
                const int64_t gr = (int64_t) e * d_out + r1;
                const int32_t p0 = rp[gr], p1 = rp[gr + 1];
                for (int32_t p = p0 + sub_lane; p < p1; p += SUB_WARP) {
                    const float v = cf16 ? __half2float(((const half *) cv)[p]) : ((const float *) cv)[p];
                    a1 = fmaf(v, x_src[ci[p]], a1);
                }
            }
        }
    };
    add_svdq_csr(up_Z, up_l1, up_rank, up_l1_nb1, up_l1_nb2, up_csr_rp, up_csr_ci, up_csr_val, up_csr_f16, acc_u0, acc_u1);
    add_svdq_csr(gt_Z, gt_l1, gt_rank, gt_l1_nb1, gt_l1_nb2, gt_csr_rp, gt_csr_ci, gt_csr_val, gt_csr_f16, acc_g0, acc_g1);

    acc_u0 = warp_reduce_sum<SUB_WARP>(acc_u0);
    acc_g0 = warp_reduce_sum<SUB_WARP>(acc_g0);
    if (has1) {
        acc_u1 = warp_reduce_sum<SUB_WARP>(acc_u1);
        acc_g1 = warp_reduce_sum<SUB_WARP>(acc_g1);
    }

    if constexpr (SE_KIND != NQF_SE_NONE) {
        if (up_se_slot >= 0) {
            nqf_se_row2_val<SUB_WARP, SE_KIND>(up_se_w + (size_t) up_se_slot * up_se_nb2, up_se_nb1, x4_col, d_in, d_out, r0, sub_lane, acc_u0, acc_u1);
        }
        if (gt_se_slot >= 0) {
            nqf_se_row2_val<SUB_WARP, SE_KIND>(gt_se_w + (size_t) gt_se_slot * gt_se_nb2, gt_se_nb1, x4_col, d_in, d_out, r0, sub_lane, acc_g0, acc_g1);
        }
    }

    if (sub_lane == 0) {
        if (up_se_slot < 0) {
            if (up_bias != nullptr) {
                const float * ub = (const float *) (up_bias + (size_t) e * up_bias_nb1);
                acc_u0 += ub[r0];
                if (has1) acc_u1 += ub[r1];
            }
            if (up_add != nullptr) {
                const float * ua = (const float *) (up_add + (size_t) s * up_add_nb1 + (size_t) t * up_add_nb2);
                acc_u0 += ua[r0];
                if (has1) acc_u1 += ua[r1];
            }
        }
        if (gt_se_slot < 0) {
            if (gt_bias != nullptr) {
                const float * gb = (const float *) (gt_bias + (size_t) e * gt_bias_nb1);
                acc_g0 += gb[r0];
                if (has1) acc_g1 += gb[r1];
            }
            if (gt_add != nullptr) {
                const float * ga = (const float *) (gt_add + (size_t) s * gt_add_nb1 + (size_t) t * gt_add_nb2);
                acc_g0 += ga[r0];
                if (has1) acc_g1 += ga[r1];
            }
        }
        dst_p[r0] = (acc_g0 / (1.0f + __expf(-acc_g0))) * acc_u0;
        if (has1) {
            dst_p[r1] = (acc_g1 / (1.0f + __expf(-acc_g1))) * acc_u1;
        }
    }
}

// Zero-spill 2-row lockstep L==10 R==2 QTIP inner loop for grouped multi-token tiles (K_TOK in 1..4).
// Weight words (wa, wb), initial states (st_a, st_b), and scales (sc0, sc1) are preloaded ONCE per
// active expert and reused across all 4-token tiles without re-reading GDDR6 weights or spilling VGPRs.
template <int SUB_WARP, int SLICE_WORDS, int K_TOK>
static __device__ __forceinline__ void nqf_qtip_r2_grouped_row2_l10_tile(
        const uint32_t (&wa)[SLICE_WORDS],
        const uint32_t (&wb)[SLICE_WORDS],
        uint32_t                       st_a,
        uint32_t                       st_b,
        float                          sc0,
        float                          sc1,
        const float    * __restrict__  s_cb,
        const float    * const (&x_ptrs)[4],
        const float4   * const (&x4_sl)[4],
        const int32_t  * __restrict__  csr_row_ptr,
        const int32_t  * __restrict__  csr_col_idx,
        const char     * __restrict__  csr_val,
        bool                           csr_val_f16,
        const float    * __restrict__  bias_e,
        int64_t                        e,
        int64_t                        d_out,
        int64_t                        r0,
        int                            sub_lane,
        char           * __restrict__  dst,
        size_t                         dst_nb1,
        size_t                         dst_nb2,
        const int32_t  (&tile_s)[4],
        const int32_t  (&tile_t)[4]) {
    float gsum0[K_TOK], gsum1[K_TOK];
    #pragma unroll
    for (int k = 0; k < K_TOK; ++k) {
        gsum0[k] = 0.0f; gsum1[k] = 0.0f;
    }

    #pragma unroll 1
    for (int wi = 0; wi < SLICE_WORDS; ++wi) {
        uint32_t w_a = wa[wi];
        uint32_t w_b = wb[wi];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int x4_i = wi * 4 + q;
            float4 xv[K_TOK];
            #pragma unroll
            for (int k = 0; k < K_TOK; ++k) {
                xv[k] = x4_sl[k][x4_i];
            }
            {
                const uint32_t s0 = ((st_a << 2) | (w_a & 3u)) & 1023u; w_a >>= 2;
                const uint32_t s1 = ((s0   << 2) | (w_a & 3u)) & 1023u; w_a >>= 2;
                const uint32_t s2 = ((s1   << 2) | (w_a & 3u)) & 1023u; w_a >>= 2;
                const uint32_t s3 = ((s2   << 2) | (w_a & 3u)) & 1023u; w_a >>= 2;
                st_a = s3;
                const float v0 = s_cb[s0], v1 = s_cb[s1], v2 = s_cb[s2], v3 = s_cb[s3];
                #pragma unroll
                for (int k = 0; k < K_TOK; ++k) {
                    gsum0[k] = fmaf(xv[k].w, v3, fmaf(xv[k].z, v2, fmaf(xv[k].y, v1, fmaf(xv[k].x, v0, gsum0[k]))));
                }
            }
            {
                const uint32_t s0 = ((st_b << 2) | (w_b & 3u)) & 1023u; w_b >>= 2;
                const uint32_t s1 = ((s0   << 2) | (w_b & 3u)) & 1023u; w_b >>= 2;
                const uint32_t s2 = ((s1   << 2) | (w_b & 3u)) & 1023u; w_b >>= 2;
                const uint32_t s3 = ((s2   << 2) | (w_b & 3u)) & 1023u; w_b >>= 2;
                st_b = s3;
                const float v0 = s_cb[s0], v1 = s_cb[s1], v2 = s_cb[s2], v3 = s_cb[s3];
                #pragma unroll
                for (int k = 0; k < K_TOK; ++k) {
                    gsum1[k] = fmaf(xv[k].w, v3, fmaf(xv[k].z, v2, fmaf(xv[k].y, v1, fmaf(xv[k].x, v0, gsum1[k]))));
                }
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < K_TOK; ++k) {
        gsum0[k] *= sc0;
        gsum1[k] *= sc1;
    }

    if (csr_row_ptr != nullptr) {
        const int64_t gr0 = e * d_out + r0;
        const int32_t p0a = csr_row_ptr[gr0];
        const int32_t p1a = csr_row_ptr[gr0 + 1];
        for (int32_t p = p0a + sub_lane; p < p1a; p += SUB_WARP) {
            const int32_t c = csr_col_idx[p];
            const float   v = csr_val_f16
                ? __half2float(((const half *) csr_val)[p])
                : ((const float *) csr_val)[p];
            #pragma unroll
            for (int k = 0; k < K_TOK; ++k) {
                gsum0[k] = fmaf(v, x_ptrs[k][c], gsum0[k]);
            }
        }
        const int64_t gr1 = gr0 + 1;
        const int32_t p0b = csr_row_ptr[gr1];
        const int32_t p1b = csr_row_ptr[gr1 + 1];
        for (int32_t p = p0b + sub_lane; p < p1b; p += SUB_WARP) {
            const int32_t c = csr_col_idx[p];
            const float   v = csr_val_f16
                ? __half2float(((const half *) csr_val)[p])
                : ((const float *) csr_val)[p];
            #pragma unroll
            for (int k = 0; k < K_TOK; ++k) {
                gsum1[k] = fmaf(v, x_ptrs[k][c], gsum1[k]);
            }
        }
    }

    const float b0 = (sub_lane == 0 && bias_e != nullptr) ? bias_e[r0 + 0] : 0.0f;
    const float b1 = (sub_lane == 0 && bias_e != nullptr) ? bias_e[r0 + 1] : 0.0f;

    #pragma unroll
    for (int k = 0; k < K_TOK; ++k) {
        const float v0 = warp_reduce_sum<SUB_WARP>(gsum0[k]);
        const float v1 = warp_reduce_sum<SUB_WARP>(gsum1[k]);
        if (sub_lane == 0) {
            float * dst_p = (float *) (dst + (size_t) tile_s[k] * dst_nb1 + (size_t) tile_t[k] * dst_nb2);
            dst_p[r0 + 0] = v0 + b0;
            dst_p[r0 + 1] = v1 + b1;
        }
    }
}

// Fast zero-spill grouped L==10 R==2 2-row lockstep kernel for small/medium multi-token batches
// (e.g. ZAYA1.5 Single-Forward bs=15..23, MTP verify): warp-shuffled prev-word & scales, single
// weight load per active expert across all tiles, K_TOK in 1..4 tiling, and specialized SE_KIND.
template <int SUB_WARP, int SLICE_WORDS, int SE_KIND>
static __global__ void nqf_qtip_mul_mat_id_r2_grouped_row2_l10_kernel(
        const char *    __restrict__ packed_bits,
        const char *    __restrict__ scales,
        const char *    __restrict__ init_states,
        const float *   __restrict__ codebook,
        const char *    __restrict__ x,
        char *          __restrict__ dst,
        int64_t                      d_in,
        int64_t                      d_out,
        int64_t                      n_x,
        int32_t                      slices_shift,
        size_t                       p_nb1,
        size_t                       p_nb2,
        size_t                       s_nb1,
        size_t                       s_nb2,
        size_t                       is_nb1,
        size_t                       is_nb2,
        size_t                       x_nb1,
        size_t                       x_nb2,
        size_t                       dst_nb1,
        size_t                       dst_nb2,
        const int32_t * __restrict__ offsets,
        const int32_t * __restrict__ sorted_s,
        const int32_t * __restrict__ sorted_t,
        const int32_t * __restrict__ invalid_count,
        const int32_t * __restrict__ invalid_s,
        const int32_t * __restrict__ invalid_t,
        const int32_t * __restrict__ csr_row_ptr,
        const int32_t * __restrict__ csr_col_idx,
        const char    * __restrict__ csr_val,
        bool                         csr_val_f16,
        const char    * __restrict__ bias,
        size_t                       bias_nb1,
        const int32_t * __restrict__ se_ids,
        int32_t                      n_se,
        const char    * __restrict__ se_weights,
        size_t                       se_nb1,
        size_t                       se_nb2) {
    static_assert(SLICE_WORDS == 2 || SLICE_WORDS == 4, "SLICE_WORDS must be 2 or 4");
    constexpr int BLOCK_THREADS  = 128;
    constexpr int SUBWARPS_PER_B = BLOCK_THREADS / SUB_WARP;
    constexpr int ROWS_PER_BLOCK = SUBWARPS_PER_B * 2;

    const int32_t e        = (int32_t) blockIdx.y;
    const int     tid      = (int) threadIdx.x;
    const int     sub_id   = tid / SUB_WARP;
    const int     sub_lane = tid & (SUB_WARP - 1);
    const int64_t r0       = (int64_t) blockIdx.x * ROWS_PER_BLOCK + (int64_t) sub_id * 2;

    if (e == 0 && sub_lane == 0) {
        const int32_t n_inv = *invalid_count;
        for (int32_t i = 0; i < n_inv; ++i) {
            float * dst_p = (float *) (dst + (size_t) invalid_s[i] * dst_nb1 + (size_t) invalid_t[i] * dst_nb2);
            if (r0 + 0 < d_out) { dst_p[r0 + 0] = 0.0f; }
            if (r0 + 1 < d_out) { dst_p[r0 + 1] = 0.0f; }
        }
    }

    const int32_t p_start = offsets[e];
    const int32_t p_end   = offsets[e + 1];
    if (p_start >= p_end || r0 >= d_out) {
        return;
    }

    if constexpr (SE_KIND != NQF_SE_NONE) {
        int se_slot = -1;
        for (int k = 0; k < n_se; ++k) {
            if (se_ids[k] == e) {
                se_slot = k;
                break;
            }
        }
        if (se_slot >= 0) {
            const char * se_exp = se_weights + (size_t) se_slot * se_nb2;
            for (int32_t base = p_start; base < p_end; base += 4) {
                const int32_t mt = (p_end - base < 4) ? (p_end - base) : 4;
                int32_t        tile_s[4]  = { 0, 0, 0, 0 };
                int32_t        tile_t[4]  = { 0, 0, 0, 0 };
                const float4 * x4_ptrs[4] = { nullptr, nullptr, nullptr, nullptr };
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (k < mt) {
                        const int32_t sk  = sorted_s[base + k];
                        const int32_t tk  = sorted_t[base + k];
                        const int64_t ix1 = (n_x == 1) ? 0 : ((int64_t) sk % n_x);
                        tile_s[k]  = sk;
                        tile_t[k]  = tk;
                        x4_ptrs[k] = (const float4 *) (x + (size_t) ix1 * x_nb1 + (size_t) tk * x_nb2);
                    }
                }
                if constexpr (SE_KIND == NQF_SE_Q8_0) {
                    switch (mt) {
                        case 1: nqf_se_q8_0_row2_k<SUB_WARP, 1>(se_exp, se_nb1, x4_ptrs, dst, dst_nb1, dst_nb2, tile_s, tile_t, d_in, d_out, r0, sub_lane); break;
                        case 2: nqf_se_q8_0_row2_k<SUB_WARP, 2>(se_exp, se_nb1, x4_ptrs, dst, dst_nb1, dst_nb2, tile_s, tile_t, d_in, d_out, r0, sub_lane); break;
                        case 3: nqf_se_q8_0_row2_k<SUB_WARP, 3>(se_exp, se_nb1, x4_ptrs, dst, dst_nb1, dst_nb2, tile_s, tile_t, d_in, d_out, r0, sub_lane); break;
                        default: nqf_se_q8_0_row2_k<SUB_WARP, 4>(se_exp, se_nb1, x4_ptrs, dst, dst_nb1, dst_nb2, tile_s, tile_t, d_in, d_out, r0, sub_lane); break;
                    }
                } else {
                    switch (mt) {
                        case 1: nqf_se_q4_k_row2_k<SUB_WARP, 1>(se_exp, se_nb1, x4_ptrs, dst, dst_nb1, dst_nb2, tile_s, tile_t, d_in, d_out, r0, sub_lane); break;
                        case 2: nqf_se_q4_k_row2_k<SUB_WARP, 2>(se_exp, se_nb1, x4_ptrs, dst, dst_nb1, dst_nb2, tile_s, tile_t, d_in, d_out, r0, sub_lane); break;
                        case 3: nqf_se_q4_k_row2_k<SUB_WARP, 3>(se_exp, se_nb1, x4_ptrs, dst, dst_nb1, dst_nb2, tile_s, tile_t, d_in, d_out, r0, sub_lane); break;
                        default: nqf_se_q4_k_row2_k<SUB_WARP, 4>(se_exp, se_nb1, x4_ptrs, dst, dst_nb1, dst_nb2, tile_s, tile_t, d_in, d_out, r0, sub_lane); break;
                    }
                }
            }
            return;
        }
    } else {
        GGML_UNUSED_VARS(se_ids, n_se, se_weights, se_nb1, se_nb2);
    }

    extern __shared__ float s_cb[];
    if ((((uintptr_t) codebook) & 15) == 0) {
        const float4 * cb4 = (const float4 *) codebook;
        float4 *       sc4 = (float4 *) s_cb;
        for (int i = tid; i < 256; i += BLOCK_THREADS) {
            sc4[i] = cb4[i];
        }
    } else {
        for (int i = tid; i < 1024; i += BLOCK_THREADS) {
            s_cb[i] = codebook[i];
        }
    }
    __syncthreads();

    const int32_t slices_mask = (1 << slices_shift) - 1;
    const int64_t g           = (int64_t) (sub_lane >> slices_shift);
    const int32_t slice_in_g  = sub_lane & slices_mask;
    const int     warp_lane   = tid & (WARP_SIZE - 1);
    const int     grp_leader  = warp_lane & ~slices_mask;
    const ggml_cuda_thread_mask_t sub_mask   = (SUB_WARP < WARP_SIZE)
        ? (((1u << SUB_WARP) - 1u) << (warp_lane & ~(SUB_WARP - 1)))
        : 0xFFFFFFFFu;
    const int64_t x_sl_off    = (int64_t) sub_lane * (SLICE_WORDS * 16);

    const char *  p_exp  = packed_bits + (size_t) e * p_nb2;
    const char *  s_exp  = scales      + (size_t) e * s_nb2;
    const char *  i_exp  = init_states + (size_t) e * is_nb2;
    const float * bias_e = (bias != nullptr) ? (const float *) (bias + (size_t) e * bias_nb1) : nullptr;

    if (r0 + 1 < d_out) {
        const int64_t r1 = r0 + 1;
        const float sc0 = __shfl_sync(sub_mask, (slice_in_g == 0) ? __half2float(((const half *) (s_exp + (size_t) r0 * s_nb1))[g]) : 0.0f, grp_leader);
        const float sc1 = __shfl_sync(sub_mask, (slice_in_g == 0) ? __half2float(((const half *) (s_exp + (size_t) r1 * s_nb1))[g]) : 0.0f, grp_leader);

        uint32_t wa[SLICE_WORDS], wb[SLICE_WORDS];
        uint32_t prev_a, prev_b;
        if constexpr (SLICE_WORDS == 4) {
            const uint4 wv0 = ((const uint4 *) (p_exp + (size_t) r0 * p_nb1))[sub_lane];
            const uint4 wv1 = ((const uint4 *) (p_exp + (size_t) r1 * p_nb1))[sub_lane];
            wa[0] = wv0.x; wa[1] = wv0.y; wa[2] = wv0.z; wa[3] = wv0.w;
            wb[0] = wv1.x; wb[1] = wv1.y; wb[2] = wv1.z; wb[3] = wv1.w;
            prev_a = __shfl_up_sync(sub_mask, wv0.w, 1);
            prev_b = __shfl_up_sync(sub_mask, wv1.w, 1);
        } else {
            const uint2 wv0 = ((const uint2 *) (p_exp + (size_t) r0 * p_nb1))[sub_lane];
            const uint2 wv1 = ((const uint2 *) (p_exp + (size_t) r1 * p_nb1))[sub_lane];
            wa[0] = wv0.x; wa[1] = wv0.y;
            wb[0] = wv1.x; wb[1] = wv1.y;
            prev_a = __shfl_up_sync(sub_mask, wv0.y, 1);
            prev_b = __shfl_up_sync(sub_mask, wv1.y, 1);
        }

        const uint32_t st_a0 = (slice_in_g == 0)
            ? (((uint32_t) ((const uint16_t *) (i_exp + (size_t) r0 * is_nb1))[g]) & 1023u)
            : nqf_qtip_r2_state_from_prev_word(prev_a, 1023u);
        const uint32_t st_b0 = (slice_in_g == 0)
            ? (((uint32_t) ((const uint16_t *) (i_exp + (size_t) r1 * is_nb1))[g]) & 1023u)
            : nqf_qtip_r2_state_from_prev_word(prev_b, 1023u);

        for (int32_t base = p_start; base < p_end; base += 4) {
            const int32_t mt = (p_end - base < 4) ? (p_end - base) : 4;
            int32_t        tile_s[4] = { 0, 0, 0, 0 };
            int32_t        tile_t[4] = { 0, 0, 0, 0 };
            const float  * x_ptrs[4] = { nullptr, nullptr, nullptr, nullptr };
            const float4 * x4_sl[4]  = { nullptr, nullptr, nullptr, nullptr };
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k < mt) {
                    const int32_t sk  = sorted_s[base + k];
                    const int32_t tk  = sorted_t[base + k];
                    const int64_t ix1 = (n_x == 1) ? 0 : ((int64_t) sk % n_x);
                    const float * xp  = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) tk * x_nb2);
                    tile_s[k] = sk;
                    tile_t[k] = tk;
                    x_ptrs[k] = xp;
                    x4_sl[k]  = (const float4 *) (xp + x_sl_off);
                }
            }
            switch (mt) {
                case 1:
                    nqf_qtip_r2_grouped_row2_l10_tile<SUB_WARP, SLICE_WORDS, 1>(
                        wa, wb, st_a0, st_b0, sc0, sc1, s_cb,
                        x_ptrs, x4_sl, csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_e,
                        e, d_out, r0, sub_lane, dst, dst_nb1, dst_nb2, tile_s, tile_t);
                    break;
                case 2:
                    nqf_qtip_r2_grouped_row2_l10_tile<SUB_WARP, SLICE_WORDS, 2>(
                        wa, wb, st_a0, st_b0, sc0, sc1, s_cb,
                        x_ptrs, x4_sl, csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_e,
                        e, d_out, r0, sub_lane, dst, dst_nb1, dst_nb2, tile_s, tile_t);
                    break;
                case 3:
                    nqf_qtip_r2_grouped_row2_l10_tile<SUB_WARP, SLICE_WORDS, 3>(
                        wa, wb, st_a0, st_b0, sc0, sc1, s_cb,
                        x_ptrs, x4_sl, csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_e,
                        e, d_out, r0, sub_lane, dst, dst_nb1, dst_nb2, tile_s, tile_t);
                    break;
                default:
                    nqf_qtip_r2_grouped_row2_l10_tile<SUB_WARP, SLICE_WORDS, 4>(
                        wa, wb, st_a0, st_b0, sc0, sc1, s_cb,
                        x_ptrs, x4_sl, csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_e,
                        e, d_out, r0, sub_lane, dst, dst_nb1, dst_nb2, tile_s, tile_t);
                    break;
            }
        }
    } else {
        const float sc = __shfl_sync(sub_mask, (slice_in_g == 0) ? __half2float(((const half *) (s_exp + (size_t) r0 * s_nb1))[g]) : 0.0f, grp_leader);
        uint32_t wa[SLICE_WORDS];
        uint32_t prev_a;
        if constexpr (SLICE_WORDS == 4) {
            const uint4 wv = ((const uint4 *) (p_exp + (size_t) r0 * p_nb1))[sub_lane];
            wa[0] = wv.x; wa[1] = wv.y; wa[2] = wv.z; wa[3] = wv.w;
            prev_a = __shfl_up_sync(sub_mask, wv.w, 1);
        } else {
            const uint2 wv = ((const uint2 *) (p_exp + (size_t) r0 * p_nb1))[sub_lane];
            wa[0] = wv.x; wa[1] = wv.y;
            prev_a = __shfl_up_sync(sub_mask, wv.y, 1);
        }
        const uint32_t st0 = (slice_in_g == 0)
            ? (((uint32_t) ((const uint16_t *) (i_exp + (size_t) r0 * is_nb1))[g]) & 1023u)
            : nqf_qtip_r2_state_from_prev_word(prev_a, 1023u);
        const float b_val = (sub_lane == 0 && bias_e != nullptr) ? bias_e[r0] : 0.0f;

        for (int32_t p = p_start; p < p_end; ++p) {
            const int32_t sk  = sorted_s[p];
            const int32_t tk  = sorted_t[p];
            const int64_t ix1 = (n_x == 1) ? 0 : ((int64_t) sk % n_x);
            const float * xp  = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) tk * x_nb2);
            const float4 * x4 = (const float4 *) (xp + x_sl_off);
            uint32_t st = st0;
            float gsum = 0.0f;
            #pragma unroll 1
            for (int wi = 0; wi < SLICE_WORDS; ++wi) {
                uint32_t word = wa[wi];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 xv = x4[wi * 4 + q];
                    const uint32_t s0 = ((st << 2) | (word & 3u)) & 1023u; word >>= 2;
                    const uint32_t s1 = ((s0 << 2) | (word & 3u)) & 1023u; word >>= 2;
                    const uint32_t s2 = ((s1 << 2) | (word & 3u)) & 1023u; word >>= 2;
                    const uint32_t s3 = ((s2 << 2) | (word & 3u)) & 1023u; word >>= 2;
                    st = s3;
                    gsum = fmaf(xv.w, s_cb[s3], fmaf(xv.z, s_cb[s2], fmaf(xv.y, s_cb[s1], fmaf(xv.x, s_cb[s0], gsum))));
                }
            }
            float acc = sc * gsum;
            if (csr_row_ptr != nullptr) {
                const int64_t gr = e * d_out + r0;
                const int32_t p0 = csr_row_ptr[gr];
                const int32_t p1 = csr_row_ptr[gr + 1];
                for (int32_t ci = p0 + sub_lane; ci < p1; ci += SUB_WARP) {
                    const int32_t c = csr_col_idx[ci];
                    const float   v = csr_val_f16
                        ? __half2float(((const half *) csr_val)[ci])
                        : ((const float *) csr_val)[ci];
                    acc = fmaf(v, xp[c], acc);
                }
            }
            acc = warp_reduce_sum<SUB_WARP>(acc);
            if (sub_lane == 0) {
                ((float *) (dst + (size_t) sk * dst_nb1 + (size_t) tk * dst_nb2))[r0] = acc + b_val;
            }
        }
    }
}

#if defined(GGML_USE_HIP)
// RDNA3/3.5 (gfx1100/gfx1151) + RDNA4 (gfx1200/gfx1201) FP16-WMMA QTIP R2 grouped kernel
// (L == 10, R == 2, group_size in {64,128,192,256}).
// 4 warps (128 threads) cooperatively load 64 output rows per group with coalesced uint4 transactions,
// dequantize 64x64 pre-scaled FP16 weight tiles in parallel across K (2 threads/row) into LDS,
// and execute wave32 FP16 WMMA across up to 64 tokens per pass with zero host sync.
template <int SE_KIND>
static __global__ void nqf_qtip_mul_mat_id_r2_wmma_gfx12_kernel(
        const char *    __restrict__ packed_bits,
        const char *    __restrict__ scales,
        const char *    __restrict__ init_states,
        const float *   __restrict__ codebook,
        const char *    __restrict__ x,
        char *          __restrict__ dst,
        int64_t                      d_in,
        int64_t                      d_out,
        int64_t                      n_x,
        int32_t                      group_size,
        size_t                       p_nb1,
        size_t                       p_nb2,
        size_t                       s_nb1,
        size_t                       s_nb2,
        size_t                       is_nb1,
        size_t                       is_nb2,
        size_t                       x_nb1,
        size_t                       x_nb2,
        size_t                       dst_nb1,
        size_t                       dst_nb2,
        const int32_t * __restrict__ offsets,
        const int32_t * __restrict__ sorted_s,
        const int32_t * __restrict__ sorted_t,
        const int32_t * __restrict__ invalid_count,
        const int32_t * __restrict__ invalid_s,
        const int32_t * __restrict__ invalid_t,
        const int32_t * __restrict__ csr_row_ptr,
        const int32_t * __restrict__ csr_col_idx,
        const char    * __restrict__ csr_val,
        bool                         csr_val_f16,
        const char    * __restrict__ bias,
        size_t                       bias_nb1,
        const int32_t * __restrict__ se_ids,
        int32_t                      n_se,
        const char    * __restrict__ se_weights,
        size_t                       se_nb1,
        size_t                       se_nb2) {
#if defined(RDNA4) || defined(RDNA3)
#if defined(RDNA4)
    using half_frag_t = __attribute__((ext_vector_type(8))) _Float16;
#else
    using half_frag_t = __attribute__((ext_vector_type(16))) _Float16;
#endif
    using floatx8_t   = __attribute__((ext_vector_type(8))) float;

    constexpr int BLOCK_THREADS = 128; // 4 warps -> 64 output rows per block (16 rows/warp)
    const int32_t e       = (int32_t) blockIdx.y;
    const int     tid     = (int) threadIdx.x;
    const int     warp_id = tid >> 5;
    const int     lane    = tid & 31;
    const int64_t m_block = (int64_t) blockIdx.x * 64;
    const int64_t m_warp  = m_block + (int64_t) warp_id * 16;

    if (e == 0) {
        const int32_t n_inv = *invalid_count;
        if (n_inv > 0 && tid < 64) {
            const int64_t r = m_block + tid;
            if (r < d_out) {
                for (int32_t i = 0; i < n_inv; ++i) {
                    float * dst_p = (float *) (dst + (size_t) invalid_s[i] * dst_nb1 + (size_t) invalid_t[i] * dst_nb2);
                    dst_p[r] = 0.0f;
                }
            }
        }
    }

    const int32_t p_start = offsets[e];
    const int32_t p_end   = offsets[e + 1];
    if (p_start >= p_end) {
        return;
    }

    alignas(16) __shared__ float    s_cb[1024];       // 4 KiB
    alignas(16) __shared__ uint32_t s_packed[64][16]; // 4 KiB (up to group_size=256)
    alignas(16) __shared__ half     s_W[64][72];      // 9 KiB (64x64 tile, stride 72 halfs = 144B)
    __shared__ uint16_t             s_init[64];
    __shared__ float                s_sc[64];

    const int     n_local = lane & 15;
    const int     half_id = lane >> 4;
    const int     r_deq   = tid >> 1; // 0..63
    const int     half_k  = tid & 1;  // 0..1 (32 weights per thread)

    auto load_a_frag = [&](int ks) -> half_frag_t {
        half_frag_t a;
#if defined(RDNA4)
        const uint4 a_u4 = *(const uint4 *) &s_W[warp_id * 16 + n_local][ks + half_id * 8];
        memcpy(&a, &a_u4, sizeof(a));
#else
        const uint4 a_u4_0 = *(const uint4 *) &s_W[warp_id * 16 + n_local][ks + 0];
        const uint4 a_u4_1 = *(const uint4 *) &s_W[warp_id * 16 + n_local][ks + 8];
        uint4 pair_u4[2] = { a_u4_0, a_u4_1 };
        memcpy(&a, pair_u4, sizeof(a));
#endif
        return a;
    };

    auto load_b_frag = [&](const float * xp, int64_t k_off) -> half_frag_t {
#if defined(RDNA4)
        if (xp == nullptr) {
            return { 0, 0, 0, 0, 0, 0, 0, 0 };
        }
        const float4 x0 = ((const float4 *) (xp + k_off))[0];
        const float4 x1 = ((const float4 *) (xp + k_off))[1];
        return { (_Float16) x0.x, (_Float16) x0.y, (_Float16) x0.z, (_Float16) x0.w,
                 (_Float16) x1.x, (_Float16) x1.y, (_Float16) x1.z, (_Float16) x1.w };
#else
        if (xp == nullptr) {
            return { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
        }
        const float4 x0 = ((const float4 *) (xp + k_off))[0];
        const float4 x1 = ((const float4 *) (xp + k_off))[1];
        const float4 x2 = ((const float4 *) (xp + k_off))[2];
        const float4 x3 = ((const float4 *) (xp + k_off))[3];
        return { (_Float16) x0.x, (_Float16) x0.y, (_Float16) x0.z, (_Float16) x0.w,
                 (_Float16) x1.x, (_Float16) x1.y, (_Float16) x1.z, (_Float16) x1.w,
                 (_Float16) x2.x, (_Float16) x2.y, (_Float16) x2.z, (_Float16) x2.w,
                 (_Float16) x3.x, (_Float16) x3.y, (_Float16) x3.z, (_Float16) x3.w };
#endif
    };

    auto run_wmma = [&](const half_frag_t & a, const half_frag_t & b, floatx8_t acc) -> floatx8_t {
#if defined(RDNA4)
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc);
#else
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
#endif
    };

    auto row_for_lane = [&](int l) -> int64_t {
#if defined(RDNA4)
        return m_warp + (int64_t) half_id * 8 + l;
#else
        return m_warp + (int64_t) (l * 2 + half_id);
#endif
    };

    // Inline RDNA3/4 WMMA Q8_0 super-expert bypass: reads se_weights ONCE for up to 64 tokens per pass!
    if constexpr (SE_KIND == NQF_SE_Q8_0) {
        int se_slot = -1;
        for (int k = 0; k < n_se; ++k) {
            if (se_ids[k] == e) {
                se_slot = k;
                break;
            }
        }
        if (se_slot >= 0) {
            const char * se_exp = se_weights + (size_t) se_slot * se_nb2;
            const int64_t r_deq_glob = m_block + r_deq;
            const block_q8_0 * se_row = (r_deq_glob < d_out)
                ? (const block_q8_0 *) (se_exp + (size_t) r_deq_glob * se_nb1)
                : nullptr;

            for (int32_t base = p_start; base < p_end; base += 64) {
                const int32_t mt     = (p_end - base < 64) ? (p_end - base) : 64;
                const bool    has_n1 = (mt > 16);
                const bool    has_n2 = (mt > 32);
                const bool    has_n3 = (mt > 48);

                int32_t       s_tok[4] = { 0, 0, 0, 0 };
                int32_t       t_tok[4] = { 0, 0, 0, 0 };
                const float * x_ptr[4] = { nullptr, nullptr, nullptr, nullptr };
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int32_t idx = ni * 16 + n_local;
                    if (idx < mt) {
                        s_tok[ni] = sorted_s[base + idx];
                        t_tok[ni] = sorted_t[base + idx];
                        const int64_t ix1 = (n_x == 1) ? 0 : ((int64_t) s_tok[ni] % n_x);
                        x_ptr[ni] = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t_tok[ni] * x_nb2);
                    }
                }

                floatx8_t acc0 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
                floatx8_t acc1 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
                floatx8_t acc2 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
                floatx8_t acc3 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };

                for (int64_t kb = 0; kb < d_in; kb += 64) {
                    uint4 * dst_w4 = (uint4 *) &s_W[r_deq][half_k * 32];
                    if (se_row != nullptr) {
                        const block_q8_0 & blk = se_row[(kb >> 5) + half_k];
                        const float d = __half2float(blk.d);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            uint32_t qw0, qw1;
                            memcpy(&qw0, blk.qs + j * 8 + 0, sizeof(qw0));
                            memcpy(&qw1, blk.qs + j * 8 + 4, sizeof(qw1));
                            half2 h2[4];
                            h2[0] = __floats2half2_rn(d * (float) (int8_t) ( qw0        & 0xFFu), d * (float) (int8_t) ((qw0 >>  8) & 0xFFu));
                            h2[1] = __floats2half2_rn(d * (float) (int8_t) ((qw0 >> 16) & 0xFFu), d * (float) (int8_t) ((qw0 >> 24) & 0xFFu));
                            h2[2] = __floats2half2_rn(d * (float) (int8_t) ( qw1        & 0xFFu), d * (float) (int8_t) ((qw1 >>  8) & 0xFFu));
                            h2[3] = __floats2half2_rn(d * (float) (int8_t) ((qw1 >> 16) & 0xFFu), d * (float) (int8_t) ((qw1 >> 24) & 0xFFu));
                            uint4 v;
                            memcpy(&v, h2, sizeof(v));
                            dst_w4[j] = v;
                        }
                    } else {
                        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                        dst_w4[0] = z; dst_w4[1] = z; dst_w4[2] = z; dst_w4[3] = z;
                    }
                    __syncthreads();

#if defined(RDNA4)
                    const int64_t g_kbase = kb + (int64_t) half_id * 8;
#else
                    const int64_t g_kbase = kb;
#endif
                    #pragma unroll
                    for (int ks = 0; ks < 64; ks += 16) {
                        const half_frag_t a = load_a_frag(ks);
                        const int64_t k_off = g_kbase + ks;
                        acc0 = run_wmma(a, load_b_frag(x_ptr[0], k_off), acc0);
                        if (has_n1) { acc1 = run_wmma(a, load_b_frag(x_ptr[1], k_off), acc1); }
                        if (has_n2) { acc2 = run_wmma(a, load_b_frag(x_ptr[2], k_off), acc2); }
                        if (has_n3) { acc3 = run_wmma(a, load_b_frag(x_ptr[3], k_off), acc3); }
                    }
                    __syncthreads();
                }

                auto store_se = [&](int ni, const floatx8_t & res) {
                    if (x_ptr[ni] == nullptr) {
                        return;
                    }
                    float * dst_p = (float *) (dst + (size_t) s_tok[ni] * dst_nb1 + (size_t) t_tok[ni] * dst_nb2);
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        const int64_t r = row_for_lane(l);
                        if (r < d_out) {
                            dst_p[r] = res[l];
                        }
                    }
                };
                store_se(0, acc0);
                if (has_n1) { store_se(1, acc1); }
                if (has_n2) { store_se(2, acc2); }
                if (has_n3) { store_se(3, acc3); }
            }
            return;
        }
    } else {
        GGML_UNUSED_VARS(se_ids, n_se, se_weights, se_nb1, se_nb2);
    }

    if ((((uintptr_t) codebook) & 15) == 0) {
        const float4 * cb4 = (const float4 *) codebook;
        float4 *       sc4 = (float4 *) s_cb;
        for (int i = tid; i < 256; i += BLOCK_THREADS) {
            sc4[i] = cb4[i];
        }
    } else {
        for (int i = tid; i < 1024; i += BLOCK_THREADS) {
            s_cb[i] = codebook[i];
        }
    }
    __syncthreads();

    const int64_t  n_groups        = d_in / group_size;
    const int32_t  words_per_group = group_size >> 4;
    const int32_t  n_vec4          = words_per_group >> 2; // 1 (gs=64), 2 (gs=128), 3 (gs=192), 4 (gs=256)
    const int32_t  total_vec4      = 64 * n_vec4;
    const char *   p_exp           = packed_bits + (size_t) e * p_nb2;
    const char *   s_exp           = scales      + (size_t) e * s_nb2;
    const char *   i_exp           = init_states + (size_t) e * is_nb2;
    const float *  bias_e          = (bias != nullptr) ? (const float *) (bias + (size_t) e * bias_nb1) : nullptr;

    for (int32_t base = p_start; base < p_end; base += 64) {
        const int32_t mt     = (p_end - base < 64) ? (p_end - base) : 64;
        const bool    has_n1 = (mt > 16);
        const bool    has_n2 = (mt > 32);
        const bool    has_n3 = (mt > 48);

        int32_t       s_tok[4] = { 0, 0, 0, 0 };
        int32_t       t_tok[4] = { 0, 0, 0, 0 };
        const float * x_ptr[4] = { nullptr, nullptr, nullptr, nullptr };
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int32_t idx = ni * 16 + n_local;
            if (idx < mt) {
                s_tok[ni] = sorted_s[base + idx];
                t_tok[ni] = sorted_t[base + idx];
                const int64_t ix1 = (n_x == 1) ? 0 : ((int64_t) s_tok[ni] % n_x);
                x_ptr[ni] = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t_tok[ni] * x_nb2);
            }
        }

        floatx8_t acc0 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        floatx8_t acc1 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        floatx8_t acc2 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        floatx8_t acc3 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };

        for (int64_t g = 0; g < n_groups; ++g) {
            // Coalesced uint4 load of 64 rows x words_per_group into s_packed.
            const size_t g_byte_off = (size_t) g * (size_t) words_per_group * sizeof(uint32_t);
            for (int idx = tid; idx < total_vec4; idx += BLOCK_THREADS) {
                const int     r_loc  = idx / n_vec4;
                const int     v4     = idx - r_loc * n_vec4;
                const int64_t r_glob = m_block + r_loc;
                if (r_glob < d_out) {
                    const uint4 * src4 = (const uint4 *) (p_exp + (size_t) r_glob * p_nb1 + g_byte_off);
                    ((uint4 *) s_packed[r_loc])[v4] = src4[v4];
                } else {
                    ((uint4 *) s_packed[r_loc])[v4] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < 64) {
                const int64_t r_glob = m_block + tid;
                if (r_glob < d_out) {
                    s_init[tid] = ((const uint16_t *) (i_exp + (size_t) r_glob * is_nb1))[g];
                    s_sc[tid]   = __half2float(((const half *) (s_exp + (size_t) r_glob * s_nb1))[g]);
                } else {
                    s_init[tid] = 0u;
                    s_sc[tid]   = 0.0f;
                }
            }
            __syncthreads();

            const float sc_deq = s_sc[r_deq];
            for (int32_t w_base = 0; w_base < words_per_group; w_base += 4) {
                // Cooperative K-parallel dequant of 64 rows x 64 weights (2 words per thread).
                const int32_t w_off = w_base + half_k * 2;
                uint32_t st = (w_off == 0)
                    ? (((uint32_t) s_init[r_deq]) & 1023u)
                    : nqf_qtip_r2_state_from_prev_word(s_packed[r_deq][w_off - 1], 1023u);

                #pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    uint32_t word = s_packed[r_deq][w_off + wi];
                    half2    h2[8];
                    #pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const uint32_t st0 = ((st  << 2) | (word & 3u)) & 1023u; word >>= 2;
                        const uint32_t st1 = ((st0 << 2) | (word & 3u)) & 1023u; word >>= 2;
                        st = st1;
                        h2[p] = __floats2half2_rn(sc_deq * s_cb[st0], sc_deq * s_cb[st1]);
                    }
                    uint4 v0, v1;
                    memcpy(&v0, &h2[0], sizeof(v0));
                    memcpy(&v1, &h2[4], sizeof(v1));
                    uint4 * dst_w4 = (uint4 *) &s_W[r_deq][half_k * 32 + wi * 16];
                    dst_w4[0] = v0;
                    dst_w4[1] = v1;
                }
                __syncthreads();

#if defined(RDNA4)
                const int64_t g_kbase = g * (int64_t) group_size + (int64_t) w_base * 16 + (int64_t) half_id * 8;
#else
                const int64_t g_kbase = g * (int64_t) group_size + (int64_t) w_base * 16;
#endif
                #pragma unroll
                for (int ks = 0; ks < 64; ks += 16) {
                    const half_frag_t a = load_a_frag(ks);
                    const int64_t k_off = g_kbase + ks;
                    acc0 = run_wmma(a, load_b_frag(x_ptr[0], k_off), acc0);
                    if (has_n1) { acc1 = run_wmma(a, load_b_frag(x_ptr[1], k_off), acc1); }
                    if (has_n2) { acc2 = run_wmma(a, load_b_frag(x_ptr[2], k_off), acc2); }
                    if (has_n3) { acc3 = run_wmma(a, load_b_frag(x_ptr[3], k_off), acc3); }
                }
                __syncthreads();
            }
        }

        auto store_tile = [&](int ni, const floatx8_t & res) {
            const float * xp = x_ptr[ni];
            if (xp == nullptr) {
                return;
            }
            float * dst_p = (float *) (dst + (size_t) s_tok[ni] * dst_nb1 + (size_t) t_tok[ni] * dst_nb2);
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int64_t r = row_for_lane(l);
                if (r < d_out) {
                    float v = res[l];
                    if (csr_row_ptr != nullptr) {
                        const int64_t gr = (int64_t) e * d_out + r;
                        const int32_t p0 = csr_row_ptr[gr];
                        const int32_t p1 = csr_row_ptr[gr + 1];
                        for (int32_t p = p0; p < p1; ++p) {
                            const int32_t c  = csr_col_idx[p];
                            const float   cv = csr_val_f16
                                ? __half2float(((const half *) csr_val)[p])
                                : ((const float *) csr_val)[p];
                            v = fmaf(cv, xp[c], v);
                        }
                    }
                    if (bias_e != nullptr) {
                        v += bias_e[r];
                    }
                    dst_p[r] = v;
                }
            }
        };

        store_tile(0, acc0);
        if (has_n1) { store_tile(1, acc1); }
        if (has_n2) { store_tile(2, acc2); }
        if (has_n3) { store_tile(3, acc3); }
    }
#else
    GGML_UNUSED_VARS(packed_bits, scales, init_states, codebook, x, dst,
                     d_in, d_out, n_x, group_size, p_nb1, p_nb2, s_nb1, s_nb2, is_nb1, is_nb2,
                     x_nb1, x_nb2, dst_nb1, dst_nb2, offsets, sorted_s, sorted_t,
                     invalid_count, invalid_s, invalid_t, csr_row_ptr, csr_col_idx, csr_val,
                     csr_val_f16, bias, bias_nb1, se_ids, n_se, se_weights, se_nb1, se_nb2);
    NO_DEVICE_CODE;
#endif
}

// RDNA3/3.5 (gfx1100/gfx1151) + RDNA4 (gfx1200/gfx1201) FP16-WMMA QTIP R4 grouped prefill kernel
// (L == 10, R == 4, group_size in {64, 128, 192, 256}, d_in % 64 == 0).
// Targets ZAYA1.5 v9.5 QTIP 4b & Qwen4 QTIP 4b with zero host sync and zero VRAM dequantization.
template <int SE_KIND>
static __global__ void nqf_qtip_mul_mat_id_r4_wmma_rdna_kernel(
        const char *    __restrict__ packed_bits,
        const char *    __restrict__ scales,
        const char *    __restrict__ init_states,
        const float *   __restrict__ codebook,
        const char *    __restrict__ x,
        char *          __restrict__ dst,
        int64_t                      d_in,
        int64_t                      d_out,
        int64_t                      n_x,
        int32_t                      group_size,
        size_t                       p_nb1,
        size_t                       p_nb2,
        size_t                       s_nb1,
        size_t                       s_nb2,
        size_t                       is_nb1,
        size_t                       is_nb2,
        size_t                       x_nb1,
        size_t                       x_nb2,
        size_t                       dst_nb1,
        size_t                       dst_nb2,
        const int32_t * __restrict__ tile_e,
        const int32_t * __restrict__ tile_base,
        const int32_t * __restrict__ tile_mt,
        const int32_t * __restrict__ tile_count,
        const int32_t * __restrict__ sorted_s,
        const int32_t * __restrict__ sorted_t,
        const int32_t * __restrict__ invalid_count,
        const int32_t * __restrict__ invalid_s,
        const int32_t * __restrict__ invalid_t,
        const int32_t * __restrict__ csr_row_ptr,
        const int32_t * __restrict__ csr_col_idx,
        const char    * __restrict__ csr_val,
        bool                         csr_val_f16,
        const char    * __restrict__ bias,
        size_t                       bias_nb1,
        const int32_t * __restrict__ se_ids,
        int32_t                      n_se,
        const char    * __restrict__ se_weights,
        size_t                       se_nb1,
        size_t                       se_nb2) {
#if defined(RDNA4) || defined(RDNA3)
#if defined(RDNA4)
    using half_frag_t = __attribute__((ext_vector_type(8))) _Float16;
#else
    using half_frag_t = __attribute__((ext_vector_type(16))) _Float16;
#endif
    using floatx8_t   = __attribute__((ext_vector_type(8))) float;

    constexpr int BLOCK_THREADS = 128; // 4 wave32 warps -> 64 output rows per block (16 rows/warp)
    const int32_t tile_id = (int32_t) blockIdx.y;
    const int     tid     = (int) threadIdx.x;
    const int     warp_id = tid >> 5;
    const int     lane    = tid & 31;
    const int64_t m_block = (int64_t) blockIdx.x * 64;
    const int64_t m_warp  = m_block + (int64_t) warp_id * 16;

    if (tile_id == 0) {
        const int32_t n_inv = *invalid_count;
        if (n_inv > 0 && tid < 64) {
            const int64_t r = m_block + tid;
            if (r < d_out) {
                for (int32_t i = 0; i < n_inv; ++i) {
                    float * dst_p = (float *) (dst + (size_t) invalid_s[i] * dst_nb1 + (size_t) invalid_t[i] * dst_nb2);
                    dst_p[r] = 0.0f;
                }
            }
        }
    }

    if (tile_id >= *tile_count) {
        return;
    }

    const int32_t e    = tile_e[tile_id];
    const int32_t base = tile_base[tile_id];
    const int32_t mt   = tile_mt[tile_id];
    const bool    has_n1 = (mt > 16);
    const bool    has_n2 = (mt > 32);
    const bool    has_n3 = (mt > 48);

    alignas(16) __shared__ float         s_cb[1024];       // 4 KiB (L == 10 codebook)
    alignas(16) __shared__ uint32_t      s_packed[64][32]; // 8 KiB (up to group_size=256 at R=4 -> 32 words/row)
    alignas(16) __shared__ half          s_W[64][72];      // 9 KiB (64x64 FP16 tile, stride 72 halfs = 144B)
    alignas(16) __shared__ half          s_X[64][72];      // 9 KiB (64x64 FP16 activation tile, loaded once by all 4 warps)
    __shared__ uint16_t                  s_init[64];
    __shared__ float                     s_sc[64];
    __shared__ const float *             s_xp[64];

    if (tid < 64) {
        if (tid < mt) {
            const int32_t s_i = sorted_s[base + tid];
            const int32_t t_i = sorted_t[base + tid];
            const int64_t ix1 = (n_x == 1) ? 0 : ((int64_t) s_i % n_x);
            s_xp[tid] = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t_i * x_nb2);
        } else {
            s_xp[tid] = nullptr;
        }
    }

    const int n_local = lane & 15;
    const int half_id = lane >> 4;
    const int r_deq   = tid >> 1; // 0..63
    const int half_k  = tid & 1;  // 0..1 (32 weights = 4 uint32 words per thread)

    int32_t       s_tok[4] = { 0, 0, 0, 0 };
    int32_t       t_tok[4] = { 0, 0, 0, 0 };
    const float * x_ptr[4] = { nullptr, nullptr, nullptr, nullptr };
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int32_t idx = ni * 16 + n_local;
        if (idx < mt) {
            s_tok[ni] = sorted_s[base + idx];
            t_tok[ni] = sorted_t[base + idx];
            const int64_t ix1 = (n_x == 1) ? 0 : ((int64_t) s_tok[ni] % n_x);
            x_ptr[ni] = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t_tok[ni] * x_nb2);
        }
    }

    auto load_a_frag = [&](int ks) -> half_frag_t {
        half_frag_t a;
#if defined(RDNA4)
        const uint4 a_u4 = *(const uint4 *) &s_W[warp_id * 16 + n_local][ks + half_id * 8];
        memcpy(&a, &a_u4, sizeof(a));
#else
        const uint4 a_u4_0 = *(const uint4 *) &s_W[warp_id * 16 + n_local][ks + 0];
        const uint4 a_u4_1 = *(const uint4 *) &s_W[warp_id * 16 + n_local][ks + 8];
        uint4 pair_u4[2] = { a_u4_0, a_u4_1 };
        memcpy(&a, pair_u4, sizeof(a));
#endif
        return a;
    };

    auto load_b_frag = [&](int ni, int ks) -> half_frag_t {
        half_frag_t b;
#if defined(RDNA4)
        const uint4 b_u4 = *(const uint4 *) &s_X[ni * 16 + n_local][ks + half_id * 8];
        memcpy(&b, &b_u4, sizeof(b));
#else
        const uint4 b_u4_0 = *(const uint4 *) &s_X[ni * 16 + n_local][ks + 0];
        const uint4 b_u4_1 = *(const uint4 *) &s_X[ni * 16 + n_local][ks + 8];
        uint4 pair_u4[2] = { b_u4_0, b_u4_1 };
        memcpy(&b, pair_u4, sizeof(b));
#endif
        return b;
    };

    auto stage_x_tile = [&](const float * my_xp, int64_t k_tile_base) {
        uint4 * dst_x4 = (uint4 *) &s_X[r_deq][half_k * 32];
        if (my_xp != nullptr) {
            const float4 * src_x4 = (const float4 *) (my_xp + k_tile_base + (int64_t) half_k * 32);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 f0 = src_x4[j * 2 + 0];
                const float4 f1 = src_x4[j * 2 + 1];
                half2 h2[4];
                h2[0] = __floats2half2_rn(f0.x, f0.y);
                h2[1] = __floats2half2_rn(f0.z, f0.w);
                h2[2] = __floats2half2_rn(f1.x, f1.y);
                h2[3] = __floats2half2_rn(f1.z, f1.w);
                uint4 v;
                memcpy(&v, h2, sizeof(v));
                dst_x4[j] = v;
            }
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            dst_x4[0] = z; dst_x4[1] = z; dst_x4[2] = z; dst_x4[3] = z;
        }
    };

    auto run_wmma = [&](const half_frag_t & a, const half_frag_t & b, floatx8_t acc) -> floatx8_t {
#if defined(RDNA4)
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc);
#else
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
#endif
    };

    auto row_for_lane = [&](int l) -> int64_t {
#if defined(RDNA4)
        return m_warp + (int64_t) half_id * 8 + l;
#else
        return m_warp + (int64_t) (l * 2 + half_id);
#endif
    };

    // Inline RDNA3/3.5/4 WMMA Q8_0 super-expert bypass.
    if constexpr (SE_KIND == NQF_SE_Q8_0) {
        int se_slot = -1;
        for (int k = 0; k < n_se; ++k) {
            if (se_ids[k] == e) {
                se_slot = k;
                break;
            }
        }
        if (se_slot >= 0) {
            __syncthreads();
            const float *      my_xp      = s_xp[r_deq];
            const char *       se_exp     = se_weights + (size_t) se_slot * se_nb2;
            const int64_t      r_deq_glob = m_block + r_deq;
            const block_q8_0 * se_row     = (r_deq_glob < d_out)
                ? (const block_q8_0 *) (se_exp + (size_t) r_deq_glob * se_nb1)
                : nullptr;

            floatx8_t acc0 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
            floatx8_t acc1 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
            floatx8_t acc2 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
            floatx8_t acc3 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };

            for (int64_t kb = 0; kb < d_in; kb += 64) {
                uint4 * dst_w4 = (uint4 *) &s_W[r_deq][half_k * 32];
                if (se_row != nullptr) {
                    const block_q8_0 & blk = se_row[(kb >> 5) + half_k];
                    const float d = __half2float(blk.d);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint32_t qw0, qw1;
                        memcpy(&qw0, blk.qs + j * 8 + 0, sizeof(qw0));
                        memcpy(&qw1, blk.qs + j * 8 + 4, sizeof(qw1));
                        half2 h2[4];
                        h2[0] = __floats2half2_rn(d * (float) (int8_t) ( qw0        & 0xFFu), d * (float) (int8_t) ((qw0 >>  8) & 0xFFu));
                        h2[1] = __floats2half2_rn(d * (float) (int8_t) ((qw0 >> 16) & 0xFFu), d * (float) (int8_t) ((qw0 >> 24) & 0xFFu));
                        h2[2] = __floats2half2_rn(d * (float) (int8_t) ( qw1        & 0xFFu), d * (float) (int8_t) ((qw1 >>  8) & 0xFFu));
                        h2[3] = __floats2half2_rn(d * (float) (int8_t) ((qw1 >> 16) & 0xFFu), d * (float) (int8_t) ((qw1 >> 24) & 0xFFu));
                        uint4 v;
                        memcpy(&v, h2, sizeof(v));
                        dst_w4[j] = v;
                    }
                } else {
                    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                    dst_w4[0] = z; dst_w4[1] = z; dst_w4[2] = z; dst_w4[3] = z;
                }
                stage_x_tile(my_xp, kb);
                __syncthreads();

                #pragma unroll
                for (int ks = 0; ks < 64; ks += 16) {
                    const half_frag_t a = load_a_frag(ks);
                    acc0 = run_wmma(a, load_b_frag(0, ks), acc0);
                    if (has_n1) { acc1 = run_wmma(a, load_b_frag(1, ks), acc1); }
                    if (has_n2) { acc2 = run_wmma(a, load_b_frag(2, ks), acc2); }
                    if (has_n3) { acc3 = run_wmma(a, load_b_frag(3, ks), acc3); }
                }
                __syncthreads();
            }

            auto store_se = [&](int ni, const floatx8_t & res) {
                if (x_ptr[ni] == nullptr) {
                    return;
                }
                float * dst_p = (float *) (dst + (size_t) s_tok[ni] * dst_nb1 + (size_t) t_tok[ni] * dst_nb2);
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int64_t r = row_for_lane(l);
                    if (r < d_out) {
                        dst_p[r] = res[l];
                    }
                }
            };
            store_se(0, acc0);
            if (has_n1) { store_se(1, acc1); }
            if (has_n2) { store_se(2, acc2); }
            if (has_n3) { store_se(3, acc3); }
            return;
        }
    } else {
        GGML_UNUSED_VARS(se_ids, n_se, se_weights, se_nb1, se_nb2);
    }

    if ((((uintptr_t) codebook) & 15) == 0) {
        const float4 * cb4 = (const float4 *) codebook;
        float4 *       sc4 = (float4 *) s_cb;
        for (int i = tid; i < 256; i += BLOCK_THREADS) {
            sc4[i] = cb4[i];
        }
    } else {
        for (int i = tid; i < 1024; i += BLOCK_THREADS) {
            s_cb[i] = codebook[i];
        }
    }
    __syncthreads();

    const float *  my_xp           = s_xp[r_deq];
    const int64_t  n_groups        = d_in / group_size;
    const int32_t  words_per_group = group_size >> 3;      // R=4 -> 8 weights/uint32 (8..32 words/group)
    const int32_t  n_vec4          = words_per_group >> 2; // 2 (gs=64), 4 (gs=128), 6 (gs=192), 8 (gs=256)
    const int32_t  total_vec4      = 64 * n_vec4;
    const char *   p_exp           = packed_bits + (size_t) e * p_nb2;
    const char *   s_exp           = scales      + (size_t) e * s_nb2;
    const char *   i_exp           = init_states + (size_t) e * is_nb2;
    const float *  bias_e          = (bias != nullptr) ? (const float *) (bias + (size_t) e * bias_nb1) : nullptr;

    floatx8_t acc0 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    floatx8_t acc1 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    floatx8_t acc2 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    floatx8_t acc3 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };

    for (int64_t g = 0; g < n_groups; ++g) {
        const size_t g_byte_off = (size_t) g * (size_t) words_per_group * sizeof(uint32_t);
        for (int idx = tid; idx < total_vec4; idx += BLOCK_THREADS) {
            const int     r_loc  = idx / n_vec4;
            const int     v4     = idx - r_loc * n_vec4;
            const int64_t r_glob = m_block + r_loc;
            if (r_glob < d_out) {
                const uint4 * src4 = (const uint4 *) (p_exp + (size_t) r_glob * p_nb1 + g_byte_off);
                ((uint4 *) s_packed[r_loc])[v4] = src4[v4];
            } else {
                ((uint4 *) s_packed[r_loc])[v4] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 64) {
            const int64_t r_glob = m_block + tid;
            if (r_glob < d_out) {
                s_init[tid] = ((const uint16_t *) (i_exp + (size_t) r_glob * is_nb1))[g];
                s_sc[tid]   = __half2float(((const half *) (s_exp + (size_t) r_glob * s_nb1))[g]);
            } else {
                s_init[tid] = 0u;
                s_sc[tid]   = 0.0f;
            }
        }
        __syncthreads();

        const float sc_deq = s_sc[r_deq];
        for (int32_t w_base = 0; w_base < words_per_group; w_base += 8) {
            // Cooperative K-parallel dequant of 64 rows x 64 weights (4 uint32 words = 32 weights per thread).
            const int32_t w_off = w_base + half_k * 4;
            uint32_t st = (w_off == 0)
                ? (((uint32_t) s_init[r_deq]) & 1023u)
                : nqf_qtip_r4_state_from_prev_word(s_packed[r_deq][w_off - 1], 1023u);
            uint4 * dst_w4 = (uint4 *) &s_W[r_deq][half_k * 32];

            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                uint32_t word = s_packed[r_deq][w_off + wi];
                half2    h2[4];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint32_t st0 = ((st  << 4) | (word & 0xFu)) & 1023u; word >>= 4;
                    const uint32_t st1 = ((st0 << 4) | (word & 0xFu)) & 1023u; word >>= 4;
                    st = st1;
                    h2[p] = __floats2half2_rn(sc_deq * s_cb[st0], sc_deq * s_cb[st1]);
                }
                uint4 v0;
                memcpy(&v0, &h2[0], sizeof(v0));
                dst_w4[wi] = v0;
            }
            stage_x_tile(my_xp, g * (int64_t) group_size + (int64_t) w_base * 8);
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const half_frag_t a = load_a_frag(ks);
                acc0 = run_wmma(a, load_b_frag(0, ks), acc0);
                if (has_n1) { acc1 = run_wmma(a, load_b_frag(1, ks), acc1); }
                if (has_n2) { acc2 = run_wmma(a, load_b_frag(2, ks), acc2); }
                if (has_n3) { acc3 = run_wmma(a, load_b_frag(3, ks), acc3); }
            }
            __syncthreads();
        }
    }

    float * dst_p[4] = {
        x_ptr[0] ? (float *) (dst + (size_t) s_tok[0] * dst_nb1 + (size_t) t_tok[0] * dst_nb2) : nullptr,
        x_ptr[1] ? (float *) (dst + (size_t) s_tok[1] * dst_nb1 + (size_t) t_tok[1] * dst_nb2) : nullptr,
        x_ptr[2] ? (float *) (dst + (size_t) s_tok[2] * dst_nb1 + (size_t) t_tok[2] * dst_nb2) : nullptr,
        x_ptr[3] ? (float *) (dst + (size_t) s_tok[3] * dst_nb1 + (size_t) t_tok[3] * dst_nb2) : nullptr,
    };
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        const int64_t r = row_for_lane(l);
        if (r >= d_out) {
            continue;
        }
        float v0 = acc0[l];
        float v1 = acc1[l];
        float v2 = acc2[l];
        float v3 = acc3[l];
        if (csr_row_ptr != nullptr) {
            const int64_t gr = (int64_t) e * d_out + r;
            const int32_t p0 = csr_row_ptr[gr];
            const int32_t p1 = csr_row_ptr[gr + 1];
            for (int32_t p = p0; p < p1; ++p) {
                const int32_t c  = csr_col_idx[p];
                const float   cv = csr_val_f16
                    ? __half2float(((const half *) csr_val)[p])
                    : ((const float *) csr_val)[p];
                if (x_ptr[0]) v0 = fmaf(cv, x_ptr[0][c], v0);
                if (x_ptr[1]) v1 = fmaf(cv, x_ptr[1][c], v1);
                if (x_ptr[2]) v2 = fmaf(cv, x_ptr[2][c], v2);
                if (x_ptr[3]) v3 = fmaf(cv, x_ptr[3][c], v3);
            }
        }
        if (bias_e != nullptr) {
            const float bv = bias_e[r];
            v0 += bv; v1 += bv; v2 += bv; v3 += bv;
        }
        if (dst_p[0]) dst_p[0][r] = v0;
        if (dst_p[1]) dst_p[1][r] = v1;
        if (dst_p[2]) dst_p[2][r] = v2;
        if (dst_p[3]) dst_p[3][r] = v3;
    }
#else
    GGML_UNUSED_VARS(packed_bits, scales, init_states, codebook, x, dst,
                     d_in, d_out, n_x, group_size, p_nb1, p_nb2, s_nb1, s_nb2, is_nb1, is_nb2,
                     x_nb1, x_nb2, dst_nb1, dst_nb2, tile_e, tile_base, tile_mt, tile_count,
                     sorted_s, sorted_t, invalid_count, invalid_s, invalid_t,
                     csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias, bias_nb1,
                     se_ids, n_se, se_weights, se_nb1, se_nb2);
    NO_DEVICE_CODE;
#endif
}

// RDNA3/3.5 (gfx1100/gfx1151) + RDNA4 (gfx1200/gfx1201) FP16-WMMA FLUTE 4-bit grouped prefill kernel
// (bits == 4, group_size in {64, 128}, d_in % 64 == 0).
// Supports fused SVDQuant L1 @ Z, CSR sparse outliers, bias, and inline Q8_0 super-expert bypass
// with zero host sync and zero VRAM dequantization.
template <int SE_KIND>
static __global__ void nqf_flute4b_mul_mat_id_wmma_rdna_kernel(
        const char *    __restrict__ packed,
        const char *    __restrict__ scales,
        const float *   __restrict__ vec_lut,
        const char *    __restrict__ x,
        const float *   __restrict__ Z,
        const char *    __restrict__ l1,
        char *          __restrict__ dst,
        int64_t                      d_in,
        int64_t                      d_out,
        int64_t                      n_used,
        int64_t                      n_x,
        int32_t                      group_size,
        int32_t                      rank,
        size_t                       p_nb1,
        size_t                       p_nb2,
        size_t                       s_nb1,
        size_t                       s_nb2,
        size_t                       x_nb1,
        size_t                       x_nb2,
        size_t                       l1_nb1,
        size_t                       l1_nb2,
        size_t                       dst_nb1,
        size_t                       dst_nb2,
        const int32_t * __restrict__ tile_e,
        const int32_t * __restrict__ tile_base,
        const int32_t * __restrict__ tile_mt,
        const int32_t * __restrict__ tile_count,
        const int32_t * __restrict__ sorted_s,
        const int32_t * __restrict__ sorted_t,
        const int32_t * __restrict__ invalid_count,
        const int32_t * __restrict__ invalid_s,
        const int32_t * __restrict__ invalid_t,
        const int32_t * __restrict__ csr_row_ptr,
        const int32_t * __restrict__ csr_col_idx,
        const char    * __restrict__ csr_val,
        bool                         csr_val_f16,
        const char    * __restrict__ bias,
        size_t                       bias_nb1,
        const int32_t * __restrict__ se_ids,
        int32_t                      n_se,
        const char    * __restrict__ se_weights,
        size_t                       se_nb1,
        size_t                       se_nb2,
        const char    * __restrict__ add_ext,
        size_t                       add_ext_nb1,
        size_t                       add_ext_nb2) {
#if defined(RDNA4) || defined(RDNA3)
#if defined(RDNA4)
    using half_frag_t = __attribute__((ext_vector_type(8))) _Float16;
#else
    using half_frag_t = __attribute__((ext_vector_type(16))) _Float16;
#endif
    using floatx8_t   = __attribute__((ext_vector_type(8))) float;

    constexpr int BLOCK_THREADS = 128; // 4 wave32 warps -> 64 output rows per block (16 rows/warp)
    const int32_t tile_id = (int32_t) blockIdx.y;
    const int     tid     = (int) threadIdx.x;
    const int     warp_id = tid >> 5;
    const int     lane    = tid & 31;
    const int64_t m_block = (int64_t) blockIdx.x * 64;
    const int64_t m_warp  = m_block + (int64_t) warp_id * 16;

    if (tile_id == 0) {
        const int32_t n_inv = *invalid_count;
        if (n_inv > 0 && tid < 64) {
            const int64_t r = m_block + tid;
            if (r < d_out) {
                for (int32_t i = 0; i < n_inv; ++i) {
                    const int32_t is_i = invalid_s[i];
                    const int32_t it_i = invalid_t[i];
                    float * dst_p = (float *) (dst + (size_t) is_i * dst_nb1 + (size_t) it_i * dst_nb2);
                    const float ae = add_ext
                        ? ((const float *) (add_ext + (size_t) is_i * add_ext_nb1 + (size_t) it_i * add_ext_nb2))[r]
                        : 0.0f;
                    dst_p[r] = ae;
                }
            }
        }
    }

    if (tile_id >= *tile_count) {
        return;
    }

    const int32_t e    = tile_e[tile_id];
    const int32_t base = tile_base[tile_id];
    const int32_t mt   = tile_mt[tile_id];
    const bool    has_n1 = (mt > 16);
    const bool    has_n2 = (mt > 32);
    const bool    has_n3 = (mt > 48);

    alignas(16) __shared__ __half2       s_lut_h2[256];    // 1 KiB (256 byte-codes -> 2 FP16 weights each)
    alignas(16) __shared__ uint32_t      s_packed[64][16]; // 4 KiB (up to group_size=128 at 4-bit -> 16 words/row)
    alignas(16) __shared__ half          s_W[64][72];      // 9 KiB (64x64 FP16 tile, stride 72 halfs = 144B)
    alignas(16) __shared__ half          s_X[64][72];      // 9 KiB (64x64 FP16 activation tile, loaded once by all 4 warps)
    __shared__ half                      s_sc[64];
    __shared__ const float *             s_xp[64];

    if (tid < 64) {
        if (tid < mt) {
            const int32_t s_i = sorted_s[base + tid];
            const int32_t t_i = sorted_t[base + tid];
            const int64_t ix1 = (n_x == 1) ? 0 : ((int64_t) s_i % n_x);
            s_xp[tid] = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t_i * x_nb2);
        } else {
            s_xp[tid] = nullptr;
        }
    }

    const int n_local = lane & 15;
    const int half_id = lane >> 4;
    const int r_deq   = tid >> 1; // 0..63
    const int half_k  = tid & 1;  // 0..1 (32 weights = 4 uint32 words per thread)

    int32_t       s_tok[4] = { 0, 0, 0, 0 };
    int32_t       t_tok[4] = { 0, 0, 0, 0 };
    const float * x_ptr[4] = { nullptr, nullptr, nullptr, nullptr };
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int32_t idx = ni * 16 + n_local;
        if (idx < mt) {
            s_tok[ni] = sorted_s[base + idx];
            t_tok[ni] = sorted_t[base + idx];
            const int64_t ix1 = (n_x == 1) ? 0 : ((int64_t) s_tok[ni] % n_x);
            x_ptr[ni] = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t_tok[ni] * x_nb2);
        }
    }

    auto load_a_frag = [&](int ks) -> half_frag_t {
        half_frag_t a;
#if defined(RDNA4)
        const uint4 a_u4 = *(const uint4 *) &s_W[warp_id * 16 + n_local][ks + half_id * 8];
        memcpy(&a, &a_u4, sizeof(a));
#else
        const uint4 a_u4_0 = *(const uint4 *) &s_W[warp_id * 16 + n_local][ks + 0];
        const uint4 a_u4_1 = *(const uint4 *) &s_W[warp_id * 16 + n_local][ks + 8];
        uint4 pair_u4[2] = { a_u4_0, a_u4_1 };
        memcpy(&a, pair_u4, sizeof(a));
#endif
        return a;
    };

    auto load_b_frag = [&](int ni, int ks) -> half_frag_t {
        half_frag_t b;
#if defined(RDNA4)
        const uint4 b_u4 = *(const uint4 *) &s_X[ni * 16 + n_local][ks + half_id * 8];
        memcpy(&b, &b_u4, sizeof(b));
#else
        const uint4 b_u4_0 = *(const uint4 *) &s_X[ni * 16 + n_local][ks + 0];
        const uint4 b_u4_1 = *(const uint4 *) &s_X[ni * 16 + n_local][ks + 8];
        uint4 pair_u4[2] = { b_u4_0, b_u4_1 };
        memcpy(&b, pair_u4, sizeof(b));
#endif
        return b;
    };

    auto stage_x_tile = [&](const float * my_xp, int64_t k_tile_base) {
        uint4 * dst_x4 = (uint4 *) &s_X[r_deq][half_k * 32];
        if (my_xp != nullptr) {
            const float4 * src_x4 = (const float4 *) (my_xp + k_tile_base + (int64_t) half_k * 32);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 f0 = src_x4[j * 2 + 0];
                const float4 f1 = src_x4[j * 2 + 1];
                half2 h2[4];
                h2[0] = __floats2half2_rn(f0.x, f0.y);
                h2[1] = __floats2half2_rn(f0.z, f0.w);
                h2[2] = __floats2half2_rn(f1.x, f1.y);
                h2[3] = __floats2half2_rn(f1.z, f1.w);
                uint4 v;
                memcpy(&v, h2, sizeof(v));
                dst_x4[j] = v;
            }
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            dst_x4[0] = z; dst_x4[1] = z; dst_x4[2] = z; dst_x4[3] = z;
        }
    };

    auto run_wmma = [&](const half_frag_t & a, const half_frag_t & b, floatx8_t acc) -> floatx8_t {
#if defined(RDNA4)
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc);
#else
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
#endif
    };

    auto row_for_lane = [&](int l) -> int64_t {
#if defined(RDNA4)
        return m_warp + (int64_t) half_id * 8 + l;
#else
        return m_warp + (int64_t) (l * 2 + half_id);
#endif
    };

    // Inline RDNA3/3.5/4 WMMA Q8_0 super-expert bypass.
    if constexpr (SE_KIND == NQF_SE_Q8_0) {
        int se_slot = -1;
        for (int k = 0; k < n_se; ++k) {
            if (se_ids[k] == e) {
                se_slot = k;
                break;
            }
        }
        if (se_slot >= 0) {
            __syncthreads();
            const float *      my_xp      = s_xp[r_deq];
            const char *       se_exp     = se_weights + (size_t) se_slot * se_nb2;
            const int64_t      r_deq_glob = m_block + r_deq;
            const block_q8_0 * se_row     = (r_deq_glob < d_out)
                ? (const block_q8_0 *) (se_exp + (size_t) r_deq_glob * se_nb1)
                : nullptr;

            floatx8_t acc0 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
            floatx8_t acc1 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
            floatx8_t acc2 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
            floatx8_t acc3 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };

            for (int64_t kb = 0; kb < d_in; kb += 64) {
                uint4 * dst_w4 = (uint4 *) &s_W[r_deq][half_k * 32];
                if (se_row != nullptr) {
                    const block_q8_0 & blk = se_row[(kb >> 5) + half_k];
                    const float d = __half2float(blk.d);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint32_t qw0, qw1;
                        memcpy(&qw0, blk.qs + j * 8 + 0, sizeof(qw0));
                        memcpy(&qw1, blk.qs + j * 8 + 4, sizeof(qw1));
                        half2 h2[4];
                        h2[0] = __floats2half2_rn(d * (float) (int8_t) ( qw0        & 0xFFu), d * (float) (int8_t) ((qw0 >>  8) & 0xFFu));
                        h2[1] = __floats2half2_rn(d * (float) (int8_t) ((qw0 >> 16) & 0xFFu), d * (float) (int8_t) ((qw0 >> 24) & 0xFFu));
                        h2[2] = __floats2half2_rn(d * (float) (int8_t) ( qw1        & 0xFFu), d * (float) (int8_t) ((qw1 >>  8) & 0xFFu));
                        h2[3] = __floats2half2_rn(d * (float) (int8_t) ((qw1 >> 16) & 0xFFu), d * (float) (int8_t) ((qw1 >> 24) & 0xFFu));
                        uint4 v;
                        memcpy(&v, h2, sizeof(v));
                        dst_w4[j] = v;
                    }
                } else {
                    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                    dst_w4[0] = z; dst_w4[1] = z; dst_w4[2] = z; dst_w4[3] = z;
                }
                stage_x_tile(my_xp, kb);
                __syncthreads();

                #pragma unroll
                for (int ks = 0; ks < 64; ks += 16) {
                    const half_frag_t a = load_a_frag(ks);
                    acc0 = run_wmma(a, load_b_frag(0, ks), acc0);
                    if (has_n1) { acc1 = run_wmma(a, load_b_frag(1, ks), acc1); }
                    if (has_n2) { acc2 = run_wmma(a, load_b_frag(2, ks), acc2); }
                    if (has_n3) { acc3 = run_wmma(a, load_b_frag(3, ks), acc3); }
                }
                __syncthreads();
            }

            auto store_se = [&](int ni, const floatx8_t & res) {
                if (x_ptr[ni] == nullptr) {
                    return;
                }
                float * dst_p = (float *) (dst + (size_t) s_tok[ni] * dst_nb1 + (size_t) t_tok[ni] * dst_nb2);
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int64_t r = row_for_lane(l);
                    if (r < d_out) {
                        dst_p[r] = res[l];
                    }
                }
            };
            store_se(0, acc0);
            if (has_n1) { store_se(1, acc1); }
            if (has_n2) { store_se(2, acc2); }
            if (has_n3) { store_se(3, acc3); }
            return;
        }
    } else {
        GGML_UNUSED_VARS(se_ids, n_se, se_weights, se_nb1, se_nb2);
    }

    for (int i = tid; i < 256; i += BLOCK_THREADS) {
        s_lut_h2[i] = __floats2half2_rn(vec_lut[i * 2 + 0], vec_lut[i * 2 + 1]);
    }
    __syncthreads();

    const float *  my_xp           = s_xp[r_deq];
    const int64_t  n_groups        = d_in / group_size;
    const int32_t  words_per_group = group_size >> 3;      // 4-bit -> 8 weights/uint32 (8 for gs=64, 16 for gs=128)
    const int32_t  n_vec4          = words_per_group >> 2; // 2 (gs=64) or 4 (gs=128)
    const int32_t  total_vec4      = 64 * n_vec4;
    const char *   p_exp           = packed + (size_t) e * p_nb2;
    const char *   s_exp           = scales + (size_t) e * s_nb2;
    const float *  bias_e          = (bias != nullptr) ? (const float *) (bias + (size_t) e * bias_nb1) : nullptr;
    const bool     has_svdq        = (Z != nullptr && l1 != nullptr && rank > 0);

    floatx8_t acc0 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    floatx8_t acc1 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    floatx8_t acc2 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    floatx8_t acc3 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };

    for (int64_t g = 0; g < n_groups; ++g) {
        const size_t g_byte_off = (size_t) g * (size_t) words_per_group * sizeof(uint32_t);
        for (int idx = tid; idx < total_vec4; idx += BLOCK_THREADS) {
            const int     r_loc  = idx / n_vec4;
            const int     v4     = idx - r_loc * n_vec4;
            const int64_t r_glob = m_block + r_loc;
            if (r_glob < d_out) {
                const uint4 * src4 = (const uint4 *) (p_exp + (size_t) r_glob * p_nb1 + g_byte_off);
                ((uint4 *) s_packed[r_loc])[v4] = src4[v4];
            } else {
                ((uint4 *) s_packed[r_loc])[v4] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 64) {
            const int64_t r_glob = m_block + tid;
            if (r_glob < d_out) {
                s_sc[tid] = ((const half *) (s_exp + (size_t) r_glob * s_nb1))[g];
            } else {
                s_sc[tid] = __float2half(0.0f);
            }
        }
        __syncthreads();

        const __half2 sc_h2 = __half2half2(s_sc[r_deq]);
        for (int32_t w_base = 0; w_base < words_per_group; w_base += 8) {
            // Cooperative K-parallel FLUTE 4-bit LUT dequant using packed FP16 __hmul2.
            const int32_t w_off = w_base + half_k * 4;
            uint4 * dst_w4 = (uint4 *) &s_W[r_deq][half_k * 32];

            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const uint32_t word = s_packed[r_deq][w_off + wi];
                __half2 h2[4];
                h2[0] = __hmul2(sc_h2, s_lut_h2[ word        & 0xFFu]);
                h2[1] = __hmul2(sc_h2, s_lut_h2[(word >>  8) & 0xFFu]);
                h2[2] = __hmul2(sc_h2, s_lut_h2[(word >> 16) & 0xFFu]);
                h2[3] = __hmul2(sc_h2, s_lut_h2[(word >> 24) & 0xFFu]);
                uint4 v0;
                memcpy(&v0, &h2[0], sizeof(v0));
                dst_w4[wi] = v0;
            }
            stage_x_tile(my_xp, g * (int64_t) group_size + (int64_t) w_base * 8);
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const half_frag_t a = load_a_frag(ks);
                acc0 = run_wmma(a, load_b_frag(0, ks), acc0);
                if (has_n1) { acc1 = run_wmma(a, load_b_frag(1, ks), acc1); }
                if (has_n2) { acc2 = run_wmma(a, load_b_frag(2, ks), acc2); }
                if (has_n3) { acc3 = run_wmma(a, load_b_frag(3, ks), acc3); }
            }
            __syncthreads();
        }
    }

    float * dst_p[4] = {
        x_ptr[0] ? (float *) (dst + (size_t) s_tok[0] * dst_nb1 + (size_t) t_tok[0] * dst_nb2) : nullptr,
        x_ptr[1] ? (float *) (dst + (size_t) s_tok[1] * dst_nb1 + (size_t) t_tok[1] * dst_nb2) : nullptr,
        x_ptr[2] ? (float *) (dst + (size_t) s_tok[2] * dst_nb1 + (size_t) t_tok[2] * dst_nb2) : nullptr,
        x_ptr[3] ? (float *) (dst + (size_t) s_tok[3] * dst_nb1 + (size_t) t_tok[3] * dst_nb2) : nullptr,
    };
    const float * ae_p[4] = {
        (add_ext && x_ptr[0]) ? (const float *) (add_ext + (size_t) s_tok[0] * add_ext_nb1 + (size_t) t_tok[0] * add_ext_nb2) : nullptr,
        (add_ext && x_ptr[1]) ? (const float *) (add_ext + (size_t) s_tok[1] * add_ext_nb1 + (size_t) t_tok[1] * add_ext_nb2) : nullptr,
        (add_ext && x_ptr[2]) ? (const float *) (add_ext + (size_t) s_tok[2] * add_ext_nb1 + (size_t) t_tok[2] * add_ext_nb2) : nullptr,
        (add_ext && x_ptr[3]) ? (const float *) (add_ext + (size_t) s_tok[3] * add_ext_nb1 + (size_t) t_tok[3] * add_ext_nb2) : nullptr,
    };
    const float * z_row[4] = {
        (has_svdq && x_ptr[0]) ? (Z + ((int64_t) t_tok[0] * n_used + (int64_t) s_tok[0]) * (int64_t) rank) : nullptr,
        (has_svdq && x_ptr[1]) ? (Z + ((int64_t) t_tok[1] * n_used + (int64_t) s_tok[1]) * (int64_t) rank) : nullptr,
        (has_svdq && x_ptr[2]) ? (Z + ((int64_t) t_tok[2] * n_used + (int64_t) s_tok[2]) * (int64_t) rank) : nullptr,
        (has_svdq && x_ptr[3]) ? (Z + ((int64_t) t_tok[3] * n_used + (int64_t) s_tok[3]) * (int64_t) rank) : nullptr,
    };

    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        const int64_t r = row_for_lane(l);
        if (r >= d_out) {
            continue;
        }
        float v0 = acc0[l];
        float v1 = acc1[l];
        float v2 = acc2[l];
        float v3 = acc3[l];
        // Hoist l1, CSR, and bias loads ONCE per row across all 4 token columns (4x fewer global reads).
        if (has_svdq) {
            const half * l1_row = (const half *) (l1 + (size_t) r * l1_nb1 + (size_t) e * l1_nb2);
            if ((rank & 3) == 0 && (((uintptr_t) l1_row) & 7) == 0) {
                const uint2 * l1_u2 = (const uint2 *) l1_row;
                for (int32_t j = 0; j < rank; j += 4) {
                    const uint2  lv = l1_u2[j >> 2];
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&lv.x));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&lv.y));
                    if (z_row[0]) v0 = fmaf(z_row[0][j+0], f0.x, fmaf(z_row[0][j+1], f0.y, fmaf(z_row[0][j+2], f1.x, fmaf(z_row[0][j+3], f1.y, v0))));
                    if (z_row[1]) v1 = fmaf(z_row[1][j+0], f0.x, fmaf(z_row[1][j+1], f0.y, fmaf(z_row[1][j+2], f1.x, fmaf(z_row[1][j+3], f1.y, v1))));
                    if (z_row[2]) v2 = fmaf(z_row[2][j+0], f0.x, fmaf(z_row[2][j+1], f0.y, fmaf(z_row[2][j+2], f1.x, fmaf(z_row[2][j+3], f1.y, v2))));
                    if (z_row[3]) v3 = fmaf(z_row[3][j+0], f0.x, fmaf(z_row[3][j+1], f0.y, fmaf(z_row[3][j+2], f1.x, fmaf(z_row[3][j+3], f1.y, v3))));
                }
            } else {
                for (int32_t j = 0; j < rank; ++j) {
                    const float lv = __half2float(l1_row[j]);
                    if (z_row[0]) v0 = fmaf(z_row[0][j], lv, v0);
                    if (z_row[1]) v1 = fmaf(z_row[1][j], lv, v1);
                    if (z_row[2]) v2 = fmaf(z_row[2][j], lv, v2);
                    if (z_row[3]) v3 = fmaf(z_row[3][j], lv, v3);
                }
            }
        }
        if (csr_row_ptr != nullptr) {
            const int64_t gr = (int64_t) e * d_out + r;
            const int32_t p0 = csr_row_ptr[gr];
            const int32_t p1 = csr_row_ptr[gr + 1];
            for (int32_t p = p0; p < p1; ++p) {
                const int32_t c  = csr_col_idx[p];
                const float   cv = csr_val_f16
                    ? __half2float(((const half *) csr_val)[p])
                    : ((const float *) csr_val)[p];
                if (x_ptr[0]) v0 = fmaf(cv, x_ptr[0][c], v0);
                if (x_ptr[1]) v1 = fmaf(cv, x_ptr[1][c], v1);
                if (x_ptr[2]) v2 = fmaf(cv, x_ptr[2][c], v2);
                if (x_ptr[3]) v3 = fmaf(cv, x_ptr[3][c], v3);
            }
        }
        if (bias_e != nullptr) {
            const float bv = bias_e[r];
            v0 += bv; v1 += bv; v2 += bv; v3 += bv;
        }
        if (dst_p[0]) dst_p[0][r] = ae_p[0] ? (v0 + ae_p[0][r]) : v0;
        if (dst_p[1]) dst_p[1][r] = ae_p[1] ? (v1 + ae_p[1][r]) : v1;
        if (dst_p[2]) dst_p[2][r] = ae_p[2] ? (v2 + ae_p[2][r]) : v2;
        if (dst_p[3]) dst_p[3][r] = ae_p[3] ? (v3 + ae_p[3][r]) : v3;
    }
#else
    GGML_UNUSED_VARS(packed, scales, vec_lut, x, Z, l1, dst,
                     d_in, d_out, n_used, n_x, group_size, rank,
                     p_nb1, p_nb2, s_nb1, s_nb2, x_nb1, x_nb2, l1_nb1, l1_nb2,
                     dst_nb1, dst_nb2, tile_e, tile_base, tile_mt, tile_count,
                     sorted_s, sorted_t, invalid_count, invalid_s, invalid_t,
                     csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias, bias_nb1,
                     se_ids, n_se, se_weights, se_nb1, se_nb2,
                     add_ext, add_ext_nb1, add_ext_nb2);
    NO_DEVICE_CODE;
#endif
}

static inline bool nqf_rdna_wmma_disabled() {
    const char * env = std::getenv("LLAMA_RDNA_WMMA_DISABLE");
    return env != nullptr && env[0] != '\0' &&
           std::strcmp(env, "0") != 0 &&
           std::strcmp(env, "false") != 0 &&
           std::strcmp(env, "off") != 0;
}
#endif // defined(GGML_USE_HIP)

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Ampere/Ada/Hopper/Blackwell (sm_80..sm_120a) zero-sync, zero-VRAM-dequant grouped QTIP2B MoE MMA kernel.
// Uses warp-level mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 directly on bank-conflict-free
// 64x64 shared FP16 weight tiles decoded on-the-fly from FLUTE codebook LUT, processing up to 32 tokens/pass
// with zero host synchronization and full CUDA-graph compatibility.
template <int SE_KIND>
static __global__ void nqf_qtip_mul_mat_id_r2_mma_cuda_kernel(
        const char *    __restrict__ packed_bits,
        const char *    __restrict__ scales,
        const char *    __restrict__ init_states,
        const float *   __restrict__ codebook,
        const char *    __restrict__ x,
        char *          __restrict__ dst,
        int64_t                      d_in,
        int64_t                      d_out,
        int64_t                      n_x,
        int32_t                      group_size,
        size_t                       p_nb1,
        size_t                       p_nb2,
        size_t                       s_nb1,
        size_t                       s_nb2,
        size_t                       is_nb1,
        size_t                       is_nb2,
        size_t                       x_nb1,
        size_t                       x_nb2,
        size_t                       dst_nb1,
        size_t                       dst_nb2,
        const int32_t * __restrict__ offsets,
        const int32_t * __restrict__ sorted_s,
        const int32_t * __restrict__ sorted_t,
        const int32_t * __restrict__ invalid_count,
        const int32_t * __restrict__ invalid_s,
        const int32_t * __restrict__ invalid_t,
        const int32_t * __restrict__ csr_row_ptr,
        const int32_t * __restrict__ csr_col_idx,
        const char    * __restrict__ csr_val,
        bool                         csr_val_f16,
        const char    * __restrict__ bias,
        size_t                       bias_nb1,
        const int32_t * __restrict__ se_ids,
        int32_t                      n_se,
        const char    * __restrict__ se_weights,
        size_t                       se_nb1,
        size_t                       se_nb2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int BLOCK_THREADS = 128; // 4 warps -> 64 output rows per block (16 rows/warp)
    const int32_t e       = (int32_t) blockIdx.y;
    const int     tid     = (int) threadIdx.x;
    const int     warp_id = tid >> 5;
    const int     lane    = tid & 31;
    const int     groupID = lane >> 2; // 0..7
    const int     tid_grp = lane & 3;  // 0..3
    const int64_t m_block = (int64_t) blockIdx.x * 64;
    const int64_t m_warp  = m_block + (int64_t) warp_id * 16;

    if (e == 0) {
        const int32_t n_inv = *invalid_count;
        if (n_inv > 0 && tid < 64) {
            const int64_t r = m_block + tid;
            if (r < d_out) {
                for (int32_t i = 0; i < n_inv; ++i) {
                    float * dst_p = (float *) (dst + (size_t) invalid_s[i] * dst_nb1 + (size_t) invalid_t[i] * dst_nb2);
                    dst_p[r] = 0.0f;
                }
            }
        }
    }

    const int32_t p_start = offsets[e];
    const int32_t p_end   = offsets[e + 1];
    if (p_start >= p_end) {
        return;
    }

    alignas(16) __shared__ float    s_cb[1024];       // 4 KiB
    alignas(16) __shared__ uint32_t s_packed[64][16]; // 4 KiB (up to group_size=256)
    alignas(16) __shared__ half     s_W[64][72];      // 9 KiB (64x64 tile, stride 72 halfs = 144B)
    __shared__ uint16_t             s_init[64];
    __shared__ float                s_sc[64];
    __shared__ int32_t              s_tok_sm[32];
    __shared__ int32_t              t_tok_sm[32];
    __shared__ const float *        x_ptr_sm[32];

    const int r_deq  = tid >> 1; // 0..63
    const int half_k = tid & 1;  // 0..1 (32 weights per thread)

    auto mma_m16n8k16 = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                            const float * xp, int64_t k_off,
                            float & d0, float & d1, float & d2, float & d3) {
        uint32_t b0 = 0u, b1 = 0u;
        if (xp != nullptr) {
            const float2 xlo = *(const float2 *) (xp + k_off);
            const float2 xhi = *(const float2 *) (xp + k_off + 8);
            const half2  bh0 = __float22half2_rn(xlo);
            const half2  bh1 = __float22half2_rn(xhi);
            memcpy(&b0, &bh0, sizeof(uint32_t));
            memcpy(&b1, &bh1, sizeof(uint32_t));
        }
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    };

    // Inline CUDA MMA Q8_0 super-expert bypass: reads se_weights ONCE for up to 32 tokens per pass!
    if constexpr (SE_KIND == NQF_SE_Q8_0) {
        int se_slot = -1;
        for (int k = 0; k < n_se; ++k) {
            if (se_ids[k] == e) {
                se_slot = k;
                break;
            }
        }
        if (se_slot >= 0) {
            const char * se_exp = se_weights + (size_t) se_slot * se_nb2;
            const int64_t r_deq_glob = m_block + r_deq;
            const block_q8_0 * se_row = (r_deq_glob < d_out)
                ? (const block_q8_0 *) (se_exp + (size_t) r_deq_glob * se_nb1)
                : nullptr;

            for (int32_t base = p_start; base < p_end; base += 32) {
                const int32_t mt     = (p_end - base < 32) ? (p_end - base) : 32;
                const bool    has_n1 = (mt > 8);
                const bool    has_n2 = (mt > 16);
                const bool    has_n3 = (mt > 24);

                if (tid < 32) {
                    if (tid < mt) {
                        const int32_t sv  = sorted_s[base + tid];
                        const int32_t tv  = sorted_t[base + tid];
                        const int64_t ix1 = (n_x == 1) ? 0 : ((int64_t) sv % n_x);
                        s_tok_sm[tid] = sv;
                        t_tok_sm[tid] = tv;
                        x_ptr_sm[tid] = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) tv * x_nb2);
                    } else {
                        s_tok_sm[tid] = 0;
                        t_tok_sm[tid] = 0;
                        x_ptr_sm[tid] = nullptr;
                    }
                }
                __syncthreads();

                float acc[4][4] = {
                    { 0.f, 0.f, 0.f, 0.f },
                    { 0.f, 0.f, 0.f, 0.f },
                    { 0.f, 0.f, 0.f, 0.f },
                    { 0.f, 0.f, 0.f, 0.f }
                };

                for (int64_t kb = 0; kb < d_in; kb += 64) {
                    uint4 * dst_w4 = (uint4 *) &s_W[r_deq][half_k * 32];
                    if (se_row != nullptr) {
                        const block_q8_0 & blk = se_row[(kb >> 5) + half_k];
                        const float d = __half2float(blk.d);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            uint32_t qw0, qw1;
                            memcpy(&qw0, blk.qs + j * 8 + 0, sizeof(qw0));
                            memcpy(&qw1, blk.qs + j * 8 + 4, sizeof(qw1));
                            half2 h2[4];
                            h2[0] = __floats2half2_rn(d * (float) (int8_t) ( qw0        & 0xFFu), d * (float) (int8_t) ((qw0 >>  8) & 0xFFu));
                            h2[1] = __floats2half2_rn(d * (float) (int8_t) ((qw0 >> 16) & 0xFFu), d * (float) (int8_t) ((qw0 >> 24) & 0xFFu));
                            h2[2] = __floats2half2_rn(d * (float) (int8_t) ( qw1        & 0xFFu), d * (float) (int8_t) ((qw1 >>  8) & 0xFFu));
                            h2[3] = __floats2half2_rn(d * (float) (int8_t) ((qw1 >> 16) & 0xFFu), d * (float) (int8_t) ((qw1 >> 24) & 0xFFu));
                            uint4 v;
                            memcpy(&v, h2, sizeof(v));
                            dst_w4[j] = v;
                        }
                    } else {
                        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                        dst_w4[0] = z; dst_w4[1] = z; dst_w4[2] = z; dst_w4[3] = z;
                    }
                    __syncthreads();

                    const int r_lo = warp_id * 16 + groupID;
                    const int r_hi = r_lo + 8;
                    #pragma unroll
                    for (int ks = 0; ks < 64; ks += 16) {
                        uint32_t a0, a1, a2, a3;
                        const int k_lo = ks + tid_grp * 2;
                        memcpy(&a0, &s_W[r_lo][k_lo],     sizeof(uint32_t));
                        memcpy(&a1, &s_W[r_hi][k_lo],     sizeof(uint32_t));
                        memcpy(&a2, &s_W[r_lo][k_lo + 8], sizeof(uint32_t));
                        memcpy(&a3, &s_W[r_hi][k_lo + 8], sizeof(uint32_t));
                        const int64_t k_off = kb + ks + tid_grp * 2;
                        mma_m16n8k16(a0, a1, a2, a3, x_ptr_sm[ 0 + groupID], k_off, acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
                        if (has_n1) { mma_m16n8k16(a0, a1, a2, a3, x_ptr_sm[ 8 + groupID], k_off, acc[1][0], acc[1][1], acc[1][2], acc[1][3]); }
                        if (has_n2) { mma_m16n8k16(a0, a1, a2, a3, x_ptr_sm[16 + groupID], k_off, acc[2][0], acc[2][1], acc[2][2], acc[2][3]); }
                        if (has_n3) { mma_m16n8k16(a0, a1, a2, a3, x_ptr_sm[24 + groupID], k_off, acc[3][0], acc[3][1], acc[3][2], acc[3][3]); }
                    }
                    __syncthreads();
                }

                auto store_se = [&](int ni) {
                    const int64_t r0 = m_warp + groupID;
                    const int64_t r1 = r0 + 8;
                    #pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int tok_i = ni * 8 + tid_grp * 2 + c;
                        if (x_ptr_sm[tok_i] == nullptr) {
                            continue;
                        }
                        float * dst_p = (float *) (dst + (size_t) s_tok_sm[tok_i] * dst_nb1 + (size_t) t_tok_sm[tok_i] * dst_nb2);
                        if (r0 < d_out) { dst_p[r0] = acc[ni][c]; }
                        if (r1 < d_out) { dst_p[r1] = acc[ni][c + 2]; }
                    }
                };
                store_se(0);
                if (has_n1) { store_se(1); }
                if (has_n2) { store_se(2); }
                if (has_n3) { store_se(3); }
                __syncthreads();
            }
            return;
        }
    } else {
        GGML_UNUSED_VARS(se_ids, n_se, se_weights, se_nb1, se_nb2);
    }

    if ((((uintptr_t) codebook) & 15) == 0) {
        const float4 * cb4 = (const float4 *) codebook;
        float4 *       sc4 = (float4 *) s_cb;
        for (int i = tid; i < 256; i += BLOCK_THREADS) {
            sc4[i] = cb4[i];
        }
    } else {
        for (int i = tid; i < 1024; i += BLOCK_THREADS) {
            s_cb[i] = codebook[i];
        }
    }
    __syncthreads();

    const int64_t  n_groups        = d_in / group_size;
    const int32_t  words_per_group = group_size >> 4;
    const int32_t  n_vec4          = words_per_group >> 2;
    const int32_t  total_vec4      = 64 * n_vec4;
    const char *   p_exp           = packed_bits + (size_t) e * p_nb2;
    const char *   s_exp           = scales      + (size_t) e * s_nb2;
    const char *   i_exp           = init_states + (size_t) e * is_nb2;
    const float *  bias_e          = (bias != nullptr) ? (const float *) (bias + (size_t) e * bias_nb1) : nullptr;

    for (int32_t base = p_start; base < p_end; base += 32) {
        const int32_t mt     = (p_end - base < 32) ? (p_end - base) : 32;
        const bool    has_n1 = (mt > 8);
        const bool    has_n2 = (mt > 16);
        const bool    has_n3 = (mt > 24);

        if (tid < 32) {
            if (tid < mt) {
                const int32_t sv  = sorted_s[base + tid];
                const int32_t tv  = sorted_t[base + tid];
                const int64_t ix1 = (n_x == 1) ? 0 : ((int64_t) sv % n_x);
                s_tok_sm[tid] = sv;
                t_tok_sm[tid] = tv;
                x_ptr_sm[tid] = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) tv * x_nb2);
            } else {
                s_tok_sm[tid] = 0;
                t_tok_sm[tid] = 0;
                x_ptr_sm[tid] = nullptr;
            }
        }
        __syncthreads();

        float acc[4][4] = {
            { 0.f, 0.f, 0.f, 0.f },
            { 0.f, 0.f, 0.f, 0.f },
            { 0.f, 0.f, 0.f, 0.f },
            { 0.f, 0.f, 0.f, 0.f }
        };

        for (int64_t g = 0; g < n_groups; ++g) {
            const size_t g_byte_off = (size_t) g * (size_t) words_per_group * sizeof(uint32_t);
            for (int idx = tid; idx < total_vec4; idx += BLOCK_THREADS) {
                const int     r_loc  = idx / n_vec4;
                const int     v4     = idx - r_loc * n_vec4;
                const int64_t r_glob = m_block + r_loc;
                if (r_glob < d_out) {
                    const uint4 * src4 = (const uint4 *) (p_exp + (size_t) r_glob * p_nb1 + g_byte_off);
                    ((uint4 *) s_packed[r_loc])[v4] = src4[v4];
                } else {
                    ((uint4 *) s_packed[r_loc])[v4] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < 64) {
                const int64_t r_glob = m_block + tid;
                if (r_glob < d_out) {
                    s_init[tid] = ((const uint16_t *) (i_exp + (size_t) r_glob * is_nb1))[g];
                    s_sc[tid]   = __half2float(((const half *) (s_exp + (size_t) r_glob * s_nb1))[g]);
                } else {
                    s_init[tid] = 0u;
                    s_sc[tid]   = 0.0f;
                }
            }
            __syncthreads();

            const float sc_deq = s_sc[r_deq];
            for (int32_t w_base = 0; w_base < words_per_group; w_base += 4) {
                const int32_t w_off = w_base + half_k * 2;
                uint32_t st = (w_off == 0)
                    ? (((uint32_t) s_init[r_deq]) & 1023u)
                    : nqf_qtip_r2_state_from_prev_word(s_packed[r_deq][w_off - 1], 1023u);

                #pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    uint32_t word = s_packed[r_deq][w_off + wi];
                    half2    h2[8];
                    #pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const uint32_t st0 = ((st  << 2) | (word & 3u)) & 1023u; word >>= 2;
                        const uint32_t st1 = ((st0 << 2) | (word & 3u)) & 1023u; word >>= 2;
                        st = st1;
                        h2[p] = __floats2half2_rn(sc_deq * s_cb[st0], sc_deq * s_cb[st1]);
                    }
                    uint4 v0, v1;
                    memcpy(&v0, &h2[0], sizeof(v0));
                    memcpy(&v1, &h2[4], sizeof(v1));
                    uint4 * dst_w4 = (uint4 *) &s_W[r_deq][half_k * 32 + wi * 16];
                    dst_w4[0] = v0;
                    dst_w4[1] = v1;
                }
                __syncthreads();

                const int64_t g_kbase = g * (int64_t) group_size + (int64_t) w_base * 16;
                const int     r_lo    = warp_id * 16 + groupID;
                const int     r_hi    = r_lo + 8;
                #pragma unroll
                for (int ks = 0; ks < 64; ks += 16) {
                    uint32_t a0, a1, a2, a3;
                    const int k_lo = ks + tid_grp * 2;
                    memcpy(&a0, &s_W[r_lo][k_lo],     sizeof(uint32_t));
                    memcpy(&a1, &s_W[r_hi][k_lo],     sizeof(uint32_t));
                    memcpy(&a2, &s_W[r_lo][k_lo + 8], sizeof(uint32_t));
                    memcpy(&a3, &s_W[r_hi][k_lo + 8], sizeof(uint32_t));
                    const int64_t k_off = g_kbase + ks + tid_grp * 2;
                    mma_m16n8k16(a0, a1, a2, a3, x_ptr_sm[ 0 + groupID], k_off, acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
                    if (has_n1) { mma_m16n8k16(a0, a1, a2, a3, x_ptr_sm[ 8 + groupID], k_off, acc[1][0], acc[1][1], acc[1][2], acc[1][3]); }
                    if (has_n2) { mma_m16n8k16(a0, a1, a2, a3, x_ptr_sm[16 + groupID], k_off, acc[2][0], acc[2][1], acc[2][2], acc[2][3]); }
                    if (has_n3) { mma_m16n8k16(a0, a1, a2, a3, x_ptr_sm[24 + groupID], k_off, acc[3][0], acc[3][1], acc[3][2], acc[3][3]); }
                }
                __syncthreads();
            }
        }

        auto write_elem = [&](int64_t r, const float * xp, float * dst_p, float v) {
            if (r >= d_out) {
                return;
            }
            if (csr_row_ptr != nullptr) {
                const int64_t gr = (int64_t) e * d_out + r;
                const int32_t p0 = csr_row_ptr[gr];
                const int32_t p1 = csr_row_ptr[gr + 1];
                for (int32_t p = p0; p < p1; ++p) {
                    const int32_t c  = csr_col_idx[p];
                    const float   cv = csr_val_f16
                        ? __half2float(((const half *) csr_val)[p])
                        : ((const float *) csr_val)[p];
                    v = fmaf(cv, xp[c], v);
                }
            }
            if (bias_e != nullptr) {
                v += bias_e[r];
            }
            dst_p[r] = v;
        };

        auto store_tile = [&](int ni) {
            const int64_t r0 = m_warp + groupID;
            const int64_t r1 = r0 + 8;
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int tok_i = ni * 8 + tid_grp * 2 + c;
                const float * xp = x_ptr_sm[tok_i];
                if (xp == nullptr) {
                    continue;
                }
                float * dst_p = (float *) (dst + (size_t) s_tok_sm[tok_i] * dst_nb1 + (size_t) t_tok_sm[tok_i] * dst_nb2);
                write_elem(r0, xp, dst_p, acc[ni][c]);
                write_elem(r1, xp, dst_p, acc[ni][c + 2]);
            }
        };

        store_tile(0);
        if (has_n1) { store_tile(1); }
        if (has_n2) { store_tile(2); }
        if (has_n3) { store_tile(3); }
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(packed_bits, scales, init_states, codebook, x, dst,
                     d_in, d_out, n_x, group_size, p_nb1, p_nb2, s_nb1, s_nb2, is_nb1, is_nb2,
                     x_nb1, x_nb2, dst_nb1, dst_nb2, offsets, sorted_s, sorted_t,
                     invalid_count, invalid_s, invalid_t, csr_row_ptr, csr_col_idx, csr_val,
                     csr_val_f16, bias, bias_nb1, se_ids, n_se, se_weights, se_nb1, se_nb2);
    NO_DEVICE_CODE;
#endif
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Register-resident QTIP R2 grouped inner loop specialized by exact active tile size K_TOK
// so gsum[] and acc[] never spill to local/scratch memory.
template <int SUB_WARP, int K_TOK>
static __device__ __forceinline__ void nqf_qtip_r2_grouped_accum_row(
        const uint32_t * __restrict__ p_u32,
        const half     * __restrict__ s_row,
        const uint16_t * __restrict__ i_row,
        const float    * __restrict__ s_cb,
        const float    * const (&x_ptrs)[8],
        int64_t                       n_groups,
        int32_t                       group_size,
        int32_t                       words_per_group,
        int32_t                       slices_shift,
        uint32_t                      state_mask,
        int                           sub_lane,
        const int32_t  * __restrict__ csr_row_ptr,
        const int32_t  * __restrict__ csr_col_idx,
        const char     * __restrict__ csr_val,
        bool                          csr_val_f16,
        int64_t                       e,
        int64_t                       d_out,
        int64_t                       r,
        float                         b_val,
        char           * __restrict__ dst,
        size_t                        dst_nb1,
        size_t                        dst_nb2,
        const int32_t  (&tile_s)[8],
        const int32_t  (&tile_t)[8]) {
    float acc[K_TOK];
    #pragma unroll
    for (int k = 0; k < K_TOK; ++k) {
        acc[k] = 0.0f;
    }

    const int32_t slices_mask = (1 << slices_shift) - 1;
    const int32_t slice_words = words_per_group >> slices_shift;
    const int64_t n_slices    = n_groups << slices_shift;

    for (int64_t sl = sub_lane; sl < n_slices; sl += SUB_WARP) {
        const int64_t    g    = sl >> slices_shift;
        const int32_t    w0   = (int32_t) (sl & (int64_t) slices_mask) * slice_words;
        const float      sc   = __half2float(s_row[g]);
        const uint32_t * pg   = p_u32 + g * (int64_t) words_per_group;
        uint32_t         st   = (w0 == 0)
            ? (((uint32_t) i_row[g]) & state_mask)
            : nqf_qtip_r2_state_from_prev_word(pg[w0 - 1], state_mask);
        const uint32_t * ps   = pg + w0;
        const int64_t    soff = g * (int64_t) group_size + (int64_t) w0 * 16;
        float gsum[K_TOK];
        #pragma unroll
        for (int k = 0; k < K_TOK; ++k) {
            gsum[k] = 0.0f;
        }
        if ((slice_words & 3) == 0 && ((((uintptr_t) ps) & 15) == 0)) {
            const uint4 * pg4 = (const uint4 *) ps;
            const int32_t n4  = slice_words >> 2;
            for (int32_t v = 0; v < n4; ++v) {
                const uint4    wv   = pg4[v];
                const uint32_t w[4] = { wv.x, wv.y, wv.z, wv.w };
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    uint32_t word = w[wi];
                    const int64_t xbase = (int64_t) (v * 4 + wi) * 4;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint32_t st0 = ((st  << 2) | (word & 3u)) & state_mask; word >>= 2;
                        const uint32_t st1 = ((st0 << 2) | (word & 3u)) & state_mask; word >>= 2;
                        const uint32_t st2 = ((st1 << 2) | (word & 3u)) & state_mask; word >>= 2;
                        const uint32_t st3 = ((st2 << 2) | (word & 3u)) & state_mask; word >>= 2;
                        st = st3;
                        const float w0v = s_cb[st0];
                        const float w1v = s_cb[st1];
                        const float w2v = s_cb[st2];
                        const float w3v = s_cb[st3];
                        const int64_t x4_idx = xbase + q;
                        #pragma unroll
                        for (int k = 0; k < K_TOK; ++k) {
                            const float4 xv = ((const float4 *) (x_ptrs[k] + soff))[x4_idx];
                            gsum[k] = fmaf(xv.x, w0v, gsum[k]);
                            gsum[k] = fmaf(xv.y, w1v, gsum[k]);
                            gsum[k] = fmaf(xv.z, w2v, gsum[k]);
                            gsum[k] = fmaf(xv.w, w3v, gsum[k]);
                        }
                    }
                }
            }
        } else if ((slice_words & 1) == 0 && ((((uintptr_t) ps) & 7) == 0)) {
            const uint2 * pg2 = (const uint2 *) ps;
            const int32_t n2  = slice_words >> 1;
            for (int32_t v = 0; v < n2; ++v) {
                const uint2    wv   = pg2[v];
                const uint32_t w[2] = { wv.x, wv.y };
                #pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    uint32_t word = w[wi];
                    const int64_t xbase = (int64_t) (v * 2 + wi) * 4;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint32_t st0 = ((st  << 2) | (word & 3u)) & state_mask; word >>= 2;
                        const uint32_t st1 = ((st0 << 2) | (word & 3u)) & state_mask; word >>= 2;
                        const uint32_t st2 = ((st1 << 2) | (word & 3u)) & state_mask; word >>= 2;
                        const uint32_t st3 = ((st2 << 2) | (word & 3u)) & state_mask; word >>= 2;
                        st = st3;
                        const float w0v = s_cb[st0];
                        const float w1v = s_cb[st1];
                        const float w2v = s_cb[st2];
                        const float w3v = s_cb[st3];
                        const int64_t x4_idx = xbase + q;
                        #pragma unroll
                        for (int k = 0; k < K_TOK; ++k) {
                            const float4 xv = ((const float4 *) (x_ptrs[k] + soff))[x4_idx];
                            gsum[k] = fmaf(xv.x, w0v, gsum[k]);
                            gsum[k] = fmaf(xv.y, w1v, gsum[k]);
                            gsum[k] = fmaf(xv.z, w2v, gsum[k]);
                            gsum[k] = fmaf(xv.w, w3v, gsum[k]);
                        }
                    }
                }
            }
        } else {
            for (int32_t w = 0; w < slice_words; ++w) {
                uint32_t word = ps[w];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t st0 = ((st  << 2) | (word & 3u)) & state_mask; word >>= 2;
                    const uint32_t st1 = ((st0 << 2) | (word & 3u)) & state_mask; word >>= 2;
                    const uint32_t st2 = ((st1 << 2) | (word & 3u)) & state_mask; word >>= 2;
                    const uint32_t st3 = ((st2 << 2) | (word & 3u)) & state_mask; word >>= 2;
                    st = st3;
                    const float w0v = s_cb[st0];
                    const float w1v = s_cb[st1];
                    const float w2v = s_cb[st2];
                    const float w3v = s_cb[st3];
                    const int64_t x4_idx = (int64_t) w * 4 + q;
                    #pragma unroll
                    for (int k = 0; k < K_TOK; ++k) {
                        const float4 xv = ((const float4 *) (x_ptrs[k] + soff))[x4_idx];
                        gsum[k] = fmaf(xv.x, w0v, gsum[k]);
                        gsum[k] = fmaf(xv.y, w1v, gsum[k]);
                        gsum[k] = fmaf(xv.z, w2v, gsum[k]);
                        gsum[k] = fmaf(xv.w, w3v, gsum[k]);
                    }
                }
            }
        }
        #pragma unroll
        for (int k = 0; k < K_TOK; ++k) {
            acc[k] = fmaf(sc, gsum[k], acc[k]);
        }
    }

    if (csr_row_ptr != nullptr) {
        const int64_t gr = e * d_out + r;
        const int32_t p0 = csr_row_ptr[gr];
        const int32_t p1 = csr_row_ptr[gr + 1];
        for (int32_t p = p0 + sub_lane; p < p1; p += SUB_WARP) {
            const int32_t c = csr_col_idx[p];
            const float   v = csr_val_f16
                ? __half2float(((const half *) csr_val)[p])
                : ((const float *) csr_val)[p];
            #pragma unroll
            for (int k = 0; k < K_TOK; ++k) {
                acc[k] = fmaf(v, x_ptrs[k][c], acc[k]);
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < K_TOK; ++k) {
        const float v = warp_reduce_sum<SUB_WARP>(acc[k]);
        if (sub_lane == 0) {
            ((float *) (dst + (size_t) tile_s[k] * dst_nb1 + (size_t) tile_t[k] * dst_nb2))[r] = v + b_val;
        }
    }
}

// 2-row lockstep variant of nqf_qtip_r2_grouped_accum_row: shares x_ptrs[k] loads across two output rows
// and doubles instruction-level parallelism on the R=2 trellis + LDS codebook lookup chain.
template <int SUB_WARP, int K_TOK>
static __device__ __forceinline__ void nqf_qtip_r2_grouped_accum_row2(
        const uint32_t * __restrict__ p_u32_0,
        const half     * __restrict__ s_row_0,
        const uint16_t * __restrict__ i_row_0,
        const uint32_t * __restrict__ p_u32_1,
        const half     * __restrict__ s_row_1,
        const uint16_t * __restrict__ i_row_1,
        const float    * __restrict__ s_cb,
        const float    * const (&x_ptrs)[8],
        int64_t                       n_groups,
        int32_t                       group_size,
        int32_t                       words_per_group,
        int32_t                       slices_shift,
        uint32_t                      state_mask,
        int                           sub_lane,
        const int32_t  * __restrict__ csr_row_ptr,
        const int32_t  * __restrict__ csr_col_idx,
        const char     * __restrict__ csr_val,
        bool                          csr_val_f16,
        int64_t                       e,
        int64_t                       d_out,
        int64_t                       r0,
        int64_t                       r1,
        float                         b_val0,
        float                         b_val1,
        char           * __restrict__ dst,
        size_t                        dst_nb1,
        size_t                        dst_nb2,
        const int32_t  (&tile_s)[8],
        const int32_t  (&tile_t)[8]) {
    float acc0[K_TOK];
    float acc1[K_TOK];
    #pragma unroll
    for (int k = 0; k < K_TOK; ++k) {
        acc0[k] = 0.0f;
        acc1[k] = 0.0f;
    }

    const int32_t slices_mask = (1 << slices_shift) - 1;
    const int32_t slice_words = words_per_group >> slices_shift;
    const int64_t n_slices    = n_groups << slices_shift;

    for (int64_t sl = sub_lane; sl < n_slices; sl += SUB_WARP) {
        const int64_t    g    = sl >> slices_shift;
        const int32_t    w0   = (int32_t) (sl & (int64_t) slices_mask) * slice_words;
        const float      sc0  = __half2float(s_row_0[g]);
        const float      sc1  = __half2float(s_row_1[g]);
        const uint32_t * pg0  = p_u32_0 + g * (int64_t) words_per_group;
        const uint32_t * pg1  = p_u32_1 + g * (int64_t) words_per_group;
        uint32_t         st_a = (w0 == 0)
            ? (((uint32_t) i_row_0[g]) & state_mask)
            : nqf_qtip_r2_state_from_prev_word(pg0[w0 - 1], state_mask);
        uint32_t         st_b = (w0 == 0)
            ? (((uint32_t) i_row_1[g]) & state_mask)
            : nqf_qtip_r2_state_from_prev_word(pg1[w0 - 1], state_mask);
        const uint32_t * ps0  = pg0 + w0;
        const uint32_t * ps1  = pg1 + w0;
        const int64_t    soff = g * (int64_t) group_size + (int64_t) w0 * 16;
        float gsum0[K_TOK];
        float gsum1[K_TOK];
        #pragma unroll
        for (int k = 0; k < K_TOK; ++k) {
            gsum0[k] = 0.0f;
            gsum1[k] = 0.0f;
        }
        if ((slice_words & 3) == 0 && ((((uintptr_t) ps0) & 15) == 0) && ((((uintptr_t) ps1) & 15) == 0)) {
            const uint4 * pg4_0 = (const uint4 *) ps0;
            const uint4 * pg4_1 = (const uint4 *) ps1;
            const int32_t n4    = slice_words >> 2;
            for (int32_t v = 0; v < n4; ++v) {
                const uint4    wv0   = pg4_0[v];
                const uint4    wv1   = pg4_1[v];
                const uint32_t wa[4] = { wv0.x, wv0.y, wv0.z, wv0.w };
                const uint32_t wb[4] = { wv1.x, wv1.y, wv1.z, wv1.w };
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    uint32_t word_a = wa[wi];
                    uint32_t word_b = wb[wi];
                    const int64_t xbase = (int64_t) (v * 4 + wi) * 4;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint32_t sa0 = ((st_a << 2) | (word_a & 3u)) & state_mask; word_a >>= 2;
                        const uint32_t sb0 = ((st_b << 2) | (word_b & 3u)) & state_mask; word_b >>= 2;
                        const uint32_t sa1 = ((sa0  << 2) | (word_a & 3u)) & state_mask; word_a >>= 2;
                        const uint32_t sb1 = ((sb0  << 2) | (word_b & 3u)) & state_mask; word_b >>= 2;
                        const uint32_t sa2 = ((sa1  << 2) | (word_a & 3u)) & state_mask; word_a >>= 2;
                        const uint32_t sb2 = ((sb1  << 2) | (word_b & 3u)) & state_mask; word_b >>= 2;
                        const uint32_t sa3 = ((sa2  << 2) | (word_a & 3u)) & state_mask; word_a >>= 2;
                        const uint32_t sb3 = ((sb2  << 2) | (word_b & 3u)) & state_mask; word_b >>= 2;
                        st_a = sa3;
                        st_b = sb3;
                        const float wa0 = s_cb[sa0], wb0 = s_cb[sb0];
                        const float wa1 = s_cb[sa1], wb1 = s_cb[sb1];
                        const float wa2 = s_cb[sa2], wb2 = s_cb[sb2];
                        const float wa3 = s_cb[sa3], wb3 = s_cb[sb3];
                        const int64_t x4_idx = xbase + q;
                        #pragma unroll
                        for (int k = 0; k < K_TOK; ++k) {
                            const float4 xv = ((const float4 *) (x_ptrs[k] + soff))[x4_idx];
                            gsum0[k] = fmaf(xv.x, wa0, gsum0[k]); gsum1[k] = fmaf(xv.x, wb0, gsum1[k]);
                            gsum0[k] = fmaf(xv.y, wa1, gsum0[k]); gsum1[k] = fmaf(xv.y, wb1, gsum1[k]);
                            gsum0[k] = fmaf(xv.z, wa2, gsum0[k]); gsum1[k] = fmaf(xv.z, wb2, gsum1[k]);
                            gsum0[k] = fmaf(xv.w, wa3, gsum0[k]); gsum1[k] = fmaf(xv.w, wb3, gsum1[k]);
                        }
                    }
                }
            }
        } else if ((slice_words & 1) == 0 && ((((uintptr_t) ps0) & 7) == 0) && ((((uintptr_t) ps1) & 7) == 0)) {
            const uint2 * pg2_0 = (const uint2 *) ps0;
            const uint2 * pg2_1 = (const uint2 *) ps1;
            const int32_t n2    = slice_words >> 1;
            for (int32_t v = 0; v < n2; ++v) {
                const uint2    wv0   = pg2_0[v];
                const uint2    wv1   = pg2_1[v];
                const uint32_t wa[2] = { wv0.x, wv0.y };
                const uint32_t wb[2] = { wv1.x, wv1.y };
                #pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    uint32_t word_a = wa[wi];
                    uint32_t word_b = wb[wi];
                    const int64_t xbase = (int64_t) (v * 2 + wi) * 4;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint32_t sa0 = ((st_a << 2) | (word_a & 3u)) & state_mask; word_a >>= 2;
                        const uint32_t sb0 = ((st_b << 2) | (word_b & 3u)) & state_mask; word_b >>= 2;
                        const uint32_t sa1 = ((sa0  << 2) | (word_a & 3u)) & state_mask; word_a >>= 2;
                        const uint32_t sb1 = ((sb0  << 2) | (word_b & 3u)) & state_mask; word_b >>= 2;
                        const uint32_t sa2 = ((sa1  << 2) | (word_a & 3u)) & state_mask; word_a >>= 2;
                        const uint32_t sb2 = ((sb1  << 2) | (word_b & 3u)) & state_mask; word_b >>= 2;
                        const uint32_t sa3 = ((sa2  << 2) | (word_a & 3u)) & state_mask; word_a >>= 2;
                        const uint32_t sb3 = ((sb2  << 2) | (word_b & 3u)) & state_mask; word_b >>= 2;
                        st_a = sa3;
                        st_b = sb3;
                        const float wa0 = s_cb[sa0], wb0 = s_cb[sb0];
                        const float wa1 = s_cb[sa1], wb1 = s_cb[sb1];
                        const float wa2 = s_cb[sa2], wb2 = s_cb[sb2];
                        const float wa3 = s_cb[sa3], wb3 = s_cb[sb3];
                        const int64_t x4_idx = xbase + q;
                        #pragma unroll
                        for (int k = 0; k < K_TOK; ++k) {
                            const float4 xv = ((const float4 *) (x_ptrs[k] + soff))[x4_idx];
                            gsum0[k] = fmaf(xv.x, wa0, gsum0[k]); gsum1[k] = fmaf(xv.x, wb0, gsum1[k]);
                            gsum0[k] = fmaf(xv.y, wa1, gsum0[k]); gsum1[k] = fmaf(xv.y, wb1, gsum1[k]);
                            gsum0[k] = fmaf(xv.z, wa2, gsum0[k]); gsum1[k] = fmaf(xv.z, wb2, gsum1[k]);
                            gsum0[k] = fmaf(xv.w, wa3, gsum0[k]); gsum1[k] = fmaf(xv.w, wb3, gsum1[k]);
                        }
                    }
                }
            }
        } else {
            for (int32_t w = 0; w < slice_words; ++w) {
                uint32_t word_a = ps0[w];
                uint32_t word_b = ps1[w];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t sa0 = ((st_a << 2) | (word_a & 3u)) & state_mask; word_a >>= 2;
                    const uint32_t sb0 = ((st_b << 2) | (word_b & 3u)) & state_mask; word_b >>= 2;
                    const uint32_t sa1 = ((sa0  << 2) | (word_a & 3u)) & state_mask; word_a >>= 2;
                    const uint32_t sb1 = ((sb0  << 2) | (word_b & 3u)) & state_mask; word_b >>= 2;
                    const uint32_t sa2 = ((sa1  << 2) | (word_a & 3u)) & state_mask; word_a >>= 2;
                    const uint32_t sb2 = ((sb1  << 2) | (word_b & 3u)) & state_mask; word_b >>= 2;
                    const uint32_t sa3 = ((sa2  << 2) | (word_a & 3u)) & state_mask; word_a >>= 2;
                    const uint32_t sb3 = ((sb2  << 2) | (word_b & 3u)) & state_mask; word_b >>= 2;
                    st_a = sa3;
                    st_b = sb3;
                    const float wa0 = s_cb[sa0], wb0 = s_cb[sb0];
                    const float wa1 = s_cb[sa1], wb1 = s_cb[sb1];
                    const float wa2 = s_cb[sa2], wb2 = s_cb[sb2];
                    const float wa3 = s_cb[sa3], wb3 = s_cb[sb3];
                    const int64_t x4_idx = (int64_t) w * 4 + q;
                    #pragma unroll
                    for (int k = 0; k < K_TOK; ++k) {
                        const float4 xv = ((const float4 *) (x_ptrs[k] + soff))[x4_idx];
                        gsum0[k] = fmaf(xv.x, wa0, gsum0[k]); gsum1[k] = fmaf(xv.x, wb0, gsum1[k]);
                        gsum0[k] = fmaf(xv.y, wa1, gsum0[k]); gsum1[k] = fmaf(xv.y, wb1, gsum1[k]);
                        gsum0[k] = fmaf(xv.z, wa2, gsum0[k]); gsum1[k] = fmaf(xv.z, wb2, gsum1[k]);
                        gsum0[k] = fmaf(xv.w, wa3, gsum0[k]); gsum1[k] = fmaf(xv.w, wb3, gsum1[k]);
                    }
                }
            }
        }
        #pragma unroll
        for (int k = 0; k < K_TOK; ++k) {
            acc0[k] = fmaf(sc0, gsum0[k], acc0[k]);
            acc1[k] = fmaf(sc1, gsum1[k], acc1[k]);
        }
    }

    if (csr_row_ptr != nullptr) {
        const int64_t gr0 = e * d_out + r0;
        const int32_t p0a = csr_row_ptr[gr0];
        const int32_t p1a = csr_row_ptr[gr0 + 1];
        for (int32_t p = p0a + sub_lane; p < p1a; p += SUB_WARP) {
            const int32_t c = csr_col_idx[p];
            const float   v = csr_val_f16
                ? __half2float(((const half *) csr_val)[p])
                : ((const float *) csr_val)[p];
            #pragma unroll
            for (int k = 0; k < K_TOK; ++k) {
                acc0[k] = fmaf(v, x_ptrs[k][c], acc0[k]);
            }
        }
        const int64_t gr1 = e * d_out + r1;
        const int32_t p0b = csr_row_ptr[gr1];
        const int32_t p1b = csr_row_ptr[gr1 + 1];
        for (int32_t p = p0b + sub_lane; p < p1b; p += SUB_WARP) {
            const int32_t c = csr_col_idx[p];
            const float   v = csr_val_f16
                ? __half2float(((const half *) csr_val)[p])
                : ((const float *) csr_val)[p];
            #pragma unroll
            for (int k = 0; k < K_TOK; ++k) {
                acc1[k] = fmaf(v, x_ptrs[k][c], acc1[k]);
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < K_TOK; ++k) {
        const float v0 = warp_reduce_sum<SUB_WARP>(acc0[k]);
        const float v1 = warp_reduce_sum<SUB_WARP>(acc1[k]);
        if (sub_lane == 0) {
            float * dst_p = (float *) (dst + (size_t) tile_s[k] * dst_nb1 + (size_t) tile_t[k] * dst_nb2);
            dst_p[r0] = v0 + b_val0;
            dst_p[r1] = v1 + b_val1;
        }
    }
}

template <int SUB_WARP, int TM = 8, int ROWS_PER_SUBWARP = 2>
static __global__ void nqf_qtip_mul_mat_id_r2_grouped_kernel(
        const char *    __restrict__ packed_bits,
        const char *    __restrict__ scales,
        const char *    __restrict__ init_states,
        const float *   __restrict__ codebook,
        const char *    __restrict__ x,
        char *          __restrict__ dst,
        int64_t                      d_in,
        int64_t                      d_out,
        int64_t                      n_x,
        int32_t                      L,
        int32_t                      group_size,
        int32_t                      slices_shift,
        size_t                       p_nb1,
        size_t                       p_nb2,
        size_t                       s_nb1,
        size_t                       s_nb2,
        size_t                       is_nb1,
        size_t                       is_nb2,
        size_t                       x_nb1,
        size_t                       x_nb2,
        size_t                       dst_nb1,
        size_t                       dst_nb2,
        const int32_t * __restrict__ offsets,
        const int32_t * __restrict__ sorted_s,
        const int32_t * __restrict__ sorted_t,
        const int32_t * __restrict__ invalid_count,
        const int32_t * __restrict__ invalid_s,
        const int32_t * __restrict__ invalid_t,
        const int32_t * __restrict__ csr_row_ptr,
        const int32_t * __restrict__ csr_col_idx,
        const char    * __restrict__ csr_val,
        bool                         csr_val_f16,
        const char    * __restrict__ bias,
        size_t                       bias_nb1) {
    static_assert(TM == 8, "nqf_qtip_mul_mat_id_r2_grouped_kernel expects TM == 8");
    constexpr int BLOCK_THREADS  = 128;
    constexpr int SUBWARPS_PER_B = BLOCK_THREADS / SUB_WARP;
    constexpr int ROWS_PER_BLOCK = SUBWARPS_PER_B * ROWS_PER_SUBWARP;

    const int32_t e        = (int32_t) blockIdx.y;
    const int     sub_id   = (int) threadIdx.x / SUB_WARP;
    const int     sub_lane = (int) threadIdx.x & (SUB_WARP - 1);
    const int64_t r_base   = (int64_t) blockIdx.x * ROWS_PER_BLOCK + sub_id;

    // Zero any out-of-range expert entries on expert-0 blocks to match ungrouped semantics.
    if (e == 0 && sub_lane == 0) {
        const int32_t n_inv = *invalid_count;
        for (int32_t i = 0; i < n_inv; ++i) {
            float * dst_p = (float *) (dst + (size_t) invalid_s[i] * dst_nb1 + (size_t) invalid_t[i] * dst_nb2);
            #pragma unroll
            for (int ri = 0; ri < ROWS_PER_SUBWARP; ++ri) {
                const int64_t r = r_base + (int64_t) ri * SUBWARPS_PER_B;
                if (r < d_out) {
                    dst_p[r] = 0.0f;
                }
            }
        }
    }

    const int32_t p_start = offsets[e];
    const int32_t p_end   = offsets[e + 1];
    if (p_start >= p_end) {
        return;
    }

    extern __shared__ float s_cb[];
    const int cb_size = 1 << L;

    if ((((uintptr_t) codebook) & 15) == 0 && (cb_size & 3) == 0) {
        const float4 * cb4 = (const float4 *) codebook;
        float4 *       sc4 = (float4 *) s_cb;
        for (int i = (int) threadIdx.x; i < (cb_size >> 2); i += BLOCK_THREADS) {
            sc4[i] = cb4[i];
        }
    } else {
        for (int i = (int) threadIdx.x; i < cb_size; i += BLOCK_THREADS) {
            s_cb[i] = codebook[i];
        }
    }
    __syncthreads();

    const int64_t  n_groups        = d_in / group_size;
    const int32_t  words_per_group = group_size >> 4;
    const uint32_t state_mask      = (uint32_t) (cb_size - 1);
    const char *   p_exp           = packed_bits + (size_t) e * p_nb2;
    const char *   s_exp           = scales      + (size_t) e * s_nb2;
    const char *   i_exp           = init_states + (size_t) e * is_nb2;
    const float *  bias_e          = (bias != nullptr) ? (const float *) (bias + (size_t) e * bias_nb1) : nullptr;

    for (int32_t base = p_start; base < p_end; base += TM) {
        const int32_t mt = (p_end - base < TM) ? (p_end - base) : TM;

        int32_t       tile_s[TM];
        int32_t       tile_t[TM];
        const float * x_ptrs[TM];
        #pragma unroll
        for (int32_t k = 0; k < TM; ++k) {
            if (k < mt) {
                const int32_t sk  = sorted_s[base + k];
                const int32_t tk  = sorted_t[base + k];
                const int64_t ix1 = (n_x == 1) ? 0 : ((int64_t) sk % n_x);
                tile_s[k] = sk;
                tile_t[k] = tk;
                x_ptrs[k] = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) tk * x_nb2);
            } else {
                tile_s[k] = 0;
                tile_t[k] = 0;
                x_ptrs[k] = nullptr;
            }
        }

        if constexpr (ROWS_PER_SUBWARP == 2) {
            const int64_t r0 = r_base;
            const int64_t r1 = r_base + SUBWARPS_PER_B;
            if (r1 < d_out) {
                const uint32_t * p_u32_0 = (const uint32_t *) (p_exp + (size_t) r0 * p_nb1);
                const half *     s_row_0 = (const half *)     (s_exp + (size_t) r0 * s_nb1);
                const uint16_t * i_row_0 = (const uint16_t *) (i_exp + (size_t) r0 * is_nb1);
                const uint32_t * p_u32_1 = (const uint32_t *) (p_exp + (size_t) r1 * p_nb1);
                const half *     s_row_1 = (const half *)     (s_exp + (size_t) r1 * s_nb1);
                const uint16_t * i_row_1 = (const uint16_t *) (i_exp + (size_t) r1 * is_nb1);
                const float      b_val0  = (sub_lane == 0 && bias_e != nullptr) ? bias_e[r0] : 0.0f;
                const float      b_val1  = (sub_lane == 0 && bias_e != nullptr) ? bias_e[r1] : 0.0f;

                switch (mt) {
                    case 1:
                        nqf_qtip_r2_grouped_accum_row2<SUB_WARP, 1>(
                            p_u32_0, s_row_0, i_row_0, p_u32_1, s_row_1, i_row_1, s_cb, x_ptrs,
                            n_groups, group_size, words_per_group, slices_shift, state_mask, sub_lane,
                            csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, e, d_out, r0, r1, b_val0, b_val1, dst, dst_nb1, dst_nb2, tile_s, tile_t);
                        break;
                    case 2:
                        nqf_qtip_r2_grouped_accum_row2<SUB_WARP, 2>(
                            p_u32_0, s_row_0, i_row_0, p_u32_1, s_row_1, i_row_1, s_cb, x_ptrs,
                            n_groups, group_size, words_per_group, slices_shift, state_mask, sub_lane,
                            csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, e, d_out, r0, r1, b_val0, b_val1, dst, dst_nb1, dst_nb2, tile_s, tile_t);
                        break;
                    case 3:
                        nqf_qtip_r2_grouped_accum_row2<SUB_WARP, 3>(
                            p_u32_0, s_row_0, i_row_0, p_u32_1, s_row_1, i_row_1, s_cb, x_ptrs,
                            n_groups, group_size, words_per_group, slices_shift, state_mask, sub_lane,
                            csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, e, d_out, r0, r1, b_val0, b_val1, dst, dst_nb1, dst_nb2, tile_s, tile_t);
                        break;
                    case 4:
                        nqf_qtip_r2_grouped_accum_row2<SUB_WARP, 4>(
                            p_u32_0, s_row_0, i_row_0, p_u32_1, s_row_1, i_row_1, s_cb, x_ptrs,
                            n_groups, group_size, words_per_group, slices_shift, state_mask, sub_lane,
                            csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, e, d_out, r0, r1, b_val0, b_val1, dst, dst_nb1, dst_nb2, tile_s, tile_t);
                        break;
                    case 5:
                        nqf_qtip_r2_grouped_accum_row2<SUB_WARP, 5>(
                            p_u32_0, s_row_0, i_row_0, p_u32_1, s_row_1, i_row_1, s_cb, x_ptrs,
                            n_groups, group_size, words_per_group, slices_shift, state_mask, sub_lane,
                            csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, e, d_out, r0, r1, b_val0, b_val1, dst, dst_nb1, dst_nb2, tile_s, tile_t);
                        break;
                    case 6:
                        nqf_qtip_r2_grouped_accum_row2<SUB_WARP, 6>(
                            p_u32_0, s_row_0, i_row_0, p_u32_1, s_row_1, i_row_1, s_cb, x_ptrs,
                            n_groups, group_size, words_per_group, slices_shift, state_mask, sub_lane,
                            csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, e, d_out, r0, r1, b_val0, b_val1, dst, dst_nb1, dst_nb2, tile_s, tile_t);
                        break;
                    case 7:
                        nqf_qtip_r2_grouped_accum_row2<SUB_WARP, 7>(
                            p_u32_0, s_row_0, i_row_0, p_u32_1, s_row_1, i_row_1, s_cb, x_ptrs,
                            n_groups, group_size, words_per_group, slices_shift, state_mask, sub_lane,
                            csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, e, d_out, r0, r1, b_val0, b_val1, dst, dst_nb1, dst_nb2, tile_s, tile_t);
                        break;
                    default:
                        nqf_qtip_r2_grouped_accum_row2<SUB_WARP, 8>(
                            p_u32_0, s_row_0, i_row_0, p_u32_1, s_row_1, i_row_1, s_cb, x_ptrs,
                            n_groups, group_size, words_per_group, slices_shift, state_mask, sub_lane,
                            csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, e, d_out, r0, r1, b_val0, b_val1, dst, dst_nb1, dst_nb2, tile_s, tile_t);
                        break;
                }
                continue;
            }
        }

        #pragma unroll
        for (int ri = 0; ri < ROWS_PER_SUBWARP; ++ri) {
            const int64_t r = r_base + (int64_t) ri * SUBWARPS_PER_B;
            if (r >= d_out) {
                break;
            }
            const uint32_t * p_u32 = (const uint32_t *) (p_exp + (size_t) r * p_nb1);
            const half *     s_row = (const half *)     (s_exp + (size_t) r * s_nb1);
            const uint16_t * i_row = (const uint16_t *) (i_exp + (size_t) r * is_nb1);
            const float      b_val = (sub_lane == 0 && bias_e != nullptr) ? bias_e[r] : 0.0f;

            switch (mt) {
                case 1:
                    nqf_qtip_r2_grouped_accum_row<SUB_WARP, 1>(
                        p_u32, s_row, i_row, s_cb, x_ptrs, n_groups, group_size, words_per_group, slices_shift, state_mask, sub_lane,
                        csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, e, d_out, r, b_val, dst, dst_nb1, dst_nb2, tile_s, tile_t);
                    break;
                case 2:
                    nqf_qtip_r2_grouped_accum_row<SUB_WARP, 2>(
                        p_u32, s_row, i_row, s_cb, x_ptrs, n_groups, group_size, words_per_group, slices_shift, state_mask, sub_lane,
                        csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, e, d_out, r, b_val, dst, dst_nb1, dst_nb2, tile_s, tile_t);
                    break;
                case 3:
                    nqf_qtip_r2_grouped_accum_row<SUB_WARP, 3>(
                        p_u32, s_row, i_row, s_cb, x_ptrs, n_groups, group_size, words_per_group, slices_shift, state_mask, sub_lane,
                        csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, e, d_out, r, b_val, dst, dst_nb1, dst_nb2, tile_s, tile_t);
                    break;
                case 4:
                    nqf_qtip_r2_grouped_accum_row<SUB_WARP, 4>(
                        p_u32, s_row, i_row, s_cb, x_ptrs, n_groups, group_size, words_per_group, slices_shift, state_mask, sub_lane,
                        csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, e, d_out, r, b_val, dst, dst_nb1, dst_nb2, tile_s, tile_t);
                    break;
                case 5:
                    nqf_qtip_r2_grouped_accum_row<SUB_WARP, 5>(
                        p_u32, s_row, i_row, s_cb, x_ptrs, n_groups, group_size, words_per_group, slices_shift, state_mask, sub_lane,
                        csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, e, d_out, r, b_val, dst, dst_nb1, dst_nb2, tile_s, tile_t);
                    break;
                case 6:
                    nqf_qtip_r2_grouped_accum_row<SUB_WARP, 6>(
                        p_u32, s_row, i_row, s_cb, x_ptrs, n_groups, group_size, words_per_group, slices_shift, state_mask, sub_lane,
                        csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, e, d_out, r, b_val, dst, dst_nb1, dst_nb2, tile_s, tile_t);
                    break;
                case 7:
                    nqf_qtip_r2_grouped_accum_row<SUB_WARP, 7>(
                        p_u32, s_row, i_row, s_cb, x_ptrs, n_groups, group_size, words_per_group, slices_shift, state_mask, sub_lane,
                        csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, e, d_out, r, b_val, dst, dst_nb1, dst_nb2, tile_s, tile_t);
                    break;
                default:
                    nqf_qtip_r2_grouped_accum_row<SUB_WARP, 8>(
                        p_u32, s_row, i_row, s_cb, x_ptrs, n_groups, group_size, words_per_group, slices_shift, state_mask, sub_lane,
                        csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, e, d_out, r, b_val, dst, dst_nb1, dst_nb2, tile_s, tile_t);
                    break;
            }
        }
    }
}

static __global__ void nqf_bench_init_f32_kernel(float * ptr, int64_t n) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        const uint32_t h = (uint32_t) ((idx * 2654435761ULL) ^ (idx >> 7));
        ptr[idx] = ((float) (h & 0xFFFFu) * (1.0f / 32768.0f)) - 1.0f;
    }
}

static __global__ void nqf_bench_init_f16_kernel(uint16_t * ptr, int64_t n, float scale) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        const uint32_t h = (uint32_t) ((idx * 2246822519ULL) ^ (idx >> 5));
        const float    v = (((float) (h & 0xFFFFu) * (1.0f / 32768.0f)) - 1.0f) * scale;
        const half     hv = __float2half(v);
        uint16_t       u16 = 0;
        memcpy(&u16, &hv, sizeof(u16));
        ptr[idx] = u16;
    }
}

static __global__ void nqf_bench_init_u8_kernel(uint8_t * ptr, int64_t n) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        ptr[idx] = (uint8_t) ((idx * 131u + 17u) & 0xFFu);
    }
}

static __global__ void nqf_bench_init_u16_kernel(uint16_t * ptr, int64_t n) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        ptr[idx] = (uint16_t) ((idx * 40503u + 12345u) & 0xFFFFu);
    }
}

static float * nqf_prepare_svdquant_z(
        const float *    X,
        const uint16_t * L1_f16,
        const uint16_t * L2_f16,
        int              N,
        int              K,
        int              rank,
        cudaStream_t     stream) {
    if (L1_f16 == nullptr || L2_f16 == nullptr || rank <= 0) {
        return nullptr;
    }
    const int    dev      = ggml_cuda_get_device();
    const size_t z_bytes  = (size_t) N * (size_t) rank * sizeof(float);
    float *      d_Z      = reinterpret_cast<float *>(nqf_get_workspace(dev, stream, z_bytes));
    const dim3   grid_z((unsigned) N, (unsigned) rank);
    const dim3   block_z(256u);
    nqf_svdquant_proj_l2_kernel<<<grid_z, block_z, 0, stream>>>(X, L2_f16, d_Z, K, rank);
    return d_Z;
}

} // namespace

extern "C" {

GGML_BACKEND_API void ggml_cuda_nestquant_flute_workspace_free(void) {
    std::lock_guard<std::mutex> lock(g_nqf_ws_mutex);
    int orig_dev = 0;
    const bool has_orig = (cudaGetDevice(&orig_dev) == cudaSuccess);
    std::set<int> synced_devs;
    for (auto & kv : g_nqf_ws_map) {
        if (kv.second.ptr != nullptr) {
            const int dev = kv.first.first;
            cudaSetDevice(dev);
            if (synced_devs.insert(dev).second) {
                cudaDeviceSynchronize();
            }
            cudaFree(kv.second.ptr);
            kv.second.ptr   = nullptr;
            kv.second.bytes = 0;
        }
    }
    g_nqf_ws_map.clear();
    if (has_orig) {
        cudaSetDevice(orig_dev);
    }
}

GGML_BACKEND_API int ggml_cuda_flute_lut_gemm_f32(
        const float *    X,
        const uint8_t *  W_packed,
        const uint16_t * W_scales_f16,
        const float *    vec_lut,
        const uint16_t * L1_f16,
        const uint16_t * L2_f16,
        float *          Y,
        int              M,
        int              N,
        int              K,
        int              bits,
        int              group_size,
        int              rank,
        void *           stream_ptr) {
    if (!X || !W_packed || !W_scales_f16 || !vec_lut || !Y) {
        return -1;
    }
    if (M <= 0 || N <= 0 || K <= 0 || group_size <= 0 || (group_size % 4) != 0 || (K % group_size) != 0) {
        return -2;
    }
    if (bits != 2 && bits != 4 && bits != 6 && bits != 8) {
        return -3;
    }
    if (rank < 0) {
        return -4;
    }

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    float * d_Z = nqf_prepare_svdquant_z(X, L1_f16, L2_f16, N, K, rank, stream);
    const int eff_rank = (d_Z != nullptr) ? rank : 0;

    constexpr int WARPS_PER_BLOCK = 4;
    const dim3    block(WARPS_PER_BLOCK * WARP_SIZE);

    if (bits == 2) {
        if (N == 1) {
            const dim3 grid((unsigned) ((M + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK), 1u);
            nqf_flute_2bit_gemm_kernel<1><<<grid, block, 0, stream>>>(
                X, W_packed, W_scales_f16, vec_lut, d_Z, L1_f16, Y, M, N, K, group_size, eff_rank);
        } else {
            constexpr int BN = 4;
            const dim3 grid((unsigned) ((M + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK),
                            (unsigned) ((N + BN - 1) / BN));
            nqf_flute_2bit_gemm_kernel<BN><<<grid, block, 0, stream>>>(
                X, W_packed, W_scales_f16, vec_lut, d_Z, L1_f16, Y, M, N, K, group_size, eff_rank);
        }
    } else if (bits == 4) {
        if (N == 1) {
            const dim3 grid((unsigned) ((M + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK), 1u);
            nqf_flute_4bit_gemm_kernel<1><<<grid, block, 0, stream>>>(
                X, W_packed, W_scales_f16, vec_lut, d_Z, L1_f16, Y, M, N, K, group_size, eff_rank);
        } else {
            constexpr int BN = 4;
            const dim3 grid((unsigned) ((M + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK),
                            (unsigned) ((N + BN - 1) / BN));
            nqf_flute_4bit_gemm_kernel<BN><<<grid, block, 0, stream>>>(
                X, W_packed, W_scales_f16, vec_lut, d_Z, L1_f16, Y, M, N, K, group_size, eff_rank);
        }
    } else if (bits == 6) {
        if (N == 1) {
            const dim3 grid((unsigned) ((M + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK), 1u);
            nqf_flute_6bit_gemm_kernel<1><<<grid, block, 0, stream>>>(
                X, W_packed, W_scales_f16, vec_lut, d_Z, L1_f16, Y, M, N, K, group_size, eff_rank);
        } else {
            constexpr int BN = 4;
            const dim3 grid((unsigned) ((M + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK),
                            (unsigned) ((N + BN - 1) / BN));
            nqf_flute_6bit_gemm_kernel<BN><<<grid, block, 0, stream>>>(
                X, W_packed, W_scales_f16, vec_lut, d_Z, L1_f16, Y, M, N, K, group_size, eff_rank);
        }
    } else {
        if (N == 1) {
            const dim3 grid((unsigned) ((M + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK), 1u);
            nqf_flute_8bit_gemm_kernel<1><<<grid, block, 0, stream>>>(
                X, W_packed, W_scales_f16, vec_lut, d_Z, L1_f16, Y, M, N, K, group_size, eff_rank);
        } else {
            constexpr int BN = 4;
            const dim3 grid((unsigned) ((M + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK),
                            (unsigned) ((N + BN - 1) / BN));
            nqf_flute_8bit_gemm_kernel<BN><<<grid, block, 0, stream>>>(
                X, W_packed, W_scales_f16, vec_lut, d_Z, L1_f16, Y, M, N, K, group_size, eff_rank);
        }
    }

    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int) err;
}

GGML_BACKEND_API int ggml_cuda_nestquant_e8_gemm_f32(
        const float *    X,
        const void *     W_e8_codes,
        const uint16_t * W_scales_f16,
        const float *    e8_q2_lut,
        const uint16_t * L1_f16,
        const uint16_t * L2_f16,
        float *          Y,
        int              M,
        int              N,
        int              K,
        int              q,
        int              group_size,
        int              rank,
        void *           stream_ptr) {
    if (!X || !W_e8_codes || !W_scales_f16 || !Y) {
        return -1;
    }
    if (M <= 0 || N <= 0 || K <= 0 || group_size <= 0 || (group_size % 8) != 0 || (K % group_size) != 0) {
        return -2;
    }
    if (q != 2 && q != 3 && q != 4) {
        return -3;
    }
    if (rank < 0) {
        return -4;
    }

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    float * d_Z = nqf_prepare_svdquant_z(X, L1_f16, L2_f16, N, K, rank, stream);
    const int eff_rank = (d_Z != nullptr) ? rank : 0;

    constexpr int WARPS_PER_BLOCK = 4;
    const dim3    block(WARPS_PER_BLOCK * WARP_SIZE);

    if (q == 2) {
        const uint8_t * codes_u8 = reinterpret_cast<const uint8_t *>(W_e8_codes);
        if (N == 1) {
            const dim3 grid((unsigned) ((M + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK), 1u);
            nqf_e8_q2_gemm_kernel<1><<<grid, block, 0, stream>>>(
                X, codes_u8, W_scales_f16, e8_q2_lut, d_Z, L1_f16, Y, M, N, K, group_size, eff_rank);
        } else {
            constexpr int BN = 4;
            const dim3 grid((unsigned) ((M + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK),
                            (unsigned) ((N + BN - 1) / BN));
            nqf_e8_q2_gemm_kernel<BN><<<grid, block, 0, stream>>>(
                X, codes_u8, W_scales_f16, e8_q2_lut, d_Z, L1_f16, Y, M, N, K, group_size, eff_rank);
        }
    } else if (q == 3) {
        const uint16_t * codes_u16 = reinterpret_cast<const uint16_t *>(W_e8_codes);
        if (N == 1) {
            const dim3 grid((unsigned) ((M + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK), 1u);
            nqf_e8_q34_gemm_kernel<1, 3><<<grid, block, 0, stream>>>(
                X, codes_u16, W_scales_f16, d_Z, L1_f16, Y, M, N, K, group_size, eff_rank);
        } else {
            constexpr int BN = 4;
            const dim3 grid((unsigned) ((M + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK),
                            (unsigned) ((N + BN - 1) / BN));
            nqf_e8_q34_gemm_kernel<BN, 3><<<grid, block, 0, stream>>>(
                X, codes_u16, W_scales_f16, d_Z, L1_f16, Y, M, N, K, group_size, eff_rank);
        }
    } else {
        const uint16_t * codes_u16 = reinterpret_cast<const uint16_t *>(W_e8_codes);
        if (N == 1) {
            const dim3 grid((unsigned) ((M + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK), 1u);
            nqf_e8_q34_gemm_kernel<1, 4><<<grid, block, 0, stream>>>(
                X, codes_u16, W_scales_f16, d_Z, L1_f16, Y, M, N, K, group_size, eff_rank);
        } else {
            constexpr int BN = 4;
            const dim3 grid((unsigned) ((M + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK),
                            (unsigned) ((N + BN - 1) / BN));
            nqf_e8_q34_gemm_kernel<BN, 4><<<grid, block, 0, stream>>>(
                X, codes_u16, W_scales_f16, d_Z, L1_f16, Y, M, N, K, group_size, eff_rank);
        }
    }

    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int) err;
}

GGML_BACKEND_API int ggml_cuda_nestquant_flute_benchmark(
        int     M,
        int     N,
        int     K,
        int     group_size,
        int     rank,
        int     warmup,
        int     iters,
        float * out_ms_flute_2b,
        float * out_ms_flute_2b_svdq,
        float * out_ms_e8_q2,
        float * out_ms_e8_q4) {
    if (M <= 0 || N <= 0 || K <= 0 || group_size <= 0 || (group_size % 8) != 0 || (K % group_size) != 0 || iters <= 0) {
        return -1;
    }

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_start, 0));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_stop, 0));

    const int64_t n_X       = (int64_t) N * K;
    const int64_t n_Y       = (int64_t) N * M;
    const int64_t n_flute2b = (int64_t) M * (K / 4);
    const int64_t n_e8_blk  = (int64_t) M * (K / 8);
    const int64_t n_scales  = (int64_t) M * (K / group_size);
    const int64_t n_L1      = (int64_t) M * std::max(rank, 1);
    const int64_t n_L2      = (int64_t) std::max(rank, 1) * K;

    float *    d_X       = nullptr;
    float *    d_Y       = nullptr;
    float *    d_lut4    = nullptr;
    uint8_t *  d_w_flute = nullptr;
    uint8_t *  d_w_e8_q2 = nullptr;
    uint16_t * d_w_e8_q4 = nullptr;
    uint16_t * d_scales  = nullptr;
    uint16_t * d_L1      = nullptr;
    uint16_t * d_L2      = nullptr;

    CUDA_CHECK(cudaMalloc(&d_X,       (size_t) n_X       * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y,       (size_t) n_Y       * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lut4,    256u * 4u          * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w_flute, (size_t) n_flute2b * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_w_e8_q2, (size_t) n_e8_blk  * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_w_e8_q4, (size_t) n_e8_blk  * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_scales,  (size_t) n_scales  * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_L1,      (size_t) n_L1      * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_L2,      (size_t) n_L2      * sizeof(uint16_t)));

    nqf_bench_init_f32_kernel<<<(int) ((n_X + 255) / 256), 256, 0, stream>>>(d_X, n_X);
    nqf_bench_init_f32_kernel<<<4, 256, 0, stream>>>(d_lut4, 256 * 4);
    nqf_bench_init_u8_kernel<<<(int) ((n_flute2b + 255) / 256), 256, 0, stream>>>(d_w_flute, n_flute2b);
    nqf_bench_init_u8_kernel<<<(int) ((n_e8_blk + 255) / 256), 256, 0, stream>>>(d_w_e8_q2, n_e8_blk);
    nqf_bench_init_u16_kernel<<<(int) ((n_e8_blk + 255) / 256), 256, 0, stream>>>(d_w_e8_q4, n_e8_blk);
    nqf_bench_init_f16_kernel<<<(int) ((n_scales + 255) / 256), 256, 0, stream>>>(d_scales, n_scales, 0.1f);
    nqf_bench_init_f16_kernel<<<(int) ((n_L1 + 255) / 256), 256, 0, stream>>>(d_L1, n_L1, 0.05f);
    nqf_bench_init_f16_kernel<<<(int) ((n_L2 + 255) / 256), 256, 0, stream>>>(d_L2, n_L2, 0.05f);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto time_fn = [&](auto && fn) -> float {
        for (int i = 0; i < warmup; ++i) {
            fn();
        }
        CUDA_CHECK(cudaEventRecord(ev_start, stream));
        for (int i = 0; i < iters; ++i) {
            fn();
        }
        CUDA_CHECK(cudaEventRecord(ev_stop, stream));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        return ms / (float) iters;
    };

    if (out_ms_flute_2b != nullptr) {
        *out_ms_flute_2b = time_fn([&]() {
            ggml_cuda_flute_lut_gemm_f32(
                d_X, d_w_flute, d_scales, d_lut4, nullptr, nullptr, d_Y,
                M, N, K, /*bits=*/2, group_size, /*rank=*/0, stream);
        });
    }

    if (out_ms_flute_2b_svdq != nullptr) {
        *out_ms_flute_2b_svdq = time_fn([&]() {
            ggml_cuda_flute_lut_gemm_f32(
                d_X, d_w_flute, d_scales, d_lut4,
                rank > 0 ? d_L1 : nullptr, rank > 0 ? d_L2 : nullptr, d_Y,
                M, N, K, /*bits=*/2, group_size, rank, stream);
        });
    }

    if (out_ms_e8_q2 != nullptr) {
        *out_ms_e8_q2 = time_fn([&]() {
            ggml_cuda_nestquant_e8_gemm_f32(
                d_X, d_w_e8_q2, d_scales, nullptr, nullptr, nullptr, d_Y,
                M, N, K, /*q=*/2, group_size, /*rank=*/0, stream);
        });
    }

    if (out_ms_e8_q4 != nullptr) {
        *out_ms_e8_q4 = time_fn([&]() {
            ggml_cuda_nestquant_e8_gemm_f32(
                d_X, d_w_e8_q4, d_scales, nullptr, nullptr, nullptr, d_Y,
                M, N, K, /*q=*/4, group_size, /*rank=*/0, stream);
        });
    }

    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    nqf_release_stream_workspace(dev, stream);
    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_Y));
    CUDA_CHECK(cudaFree(d_lut4));
    CUDA_CHECK(cudaFree(d_w_flute));
    CUDA_CHECK(cudaFree(d_w_e8_q2));
    CUDA_CHECK(cudaFree(d_w_e8_q4));
    CUDA_CHECK(cudaFree(d_scales));
    CUDA_CHECK(cudaFree(d_L1));
    CUDA_CHECK(cudaFree(d_L2));
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}

} // extern "C"

// ============================================================================
// GGML CUDA Backend Op Dispatch & Support Gates
// ============================================================================

bool ggml_cuda_nestquant_e8_mul_mat_supported(const ggml_tensor * op) {
    int32_t params[4] = { 0, 0, 0, 0 };
    memcpy(params, op->op_params, sizeof(params));
    const int32_t q = params[0], group_size = params[1], rank = params[2], hadamard_dim = params[3];
    const ggml_tensor * codes  = op->src[0];
    const ggml_tensor * scales = op->src[1];
    const ggml_tensor * x      = op->src[2];
    const ggml_tensor * l1     = op->src[3];
    const ggml_tensor * l2     = op->src[4];
    if (!(codes && scales && x &&
          (q == 2 || q == 3 || q == 4) &&
          group_size > 0 && (group_size % 8) == 0 &&
          rank >= 0 && rank <= 65535 && (hadamard_dim == 0 || hadamard_dim == 8 || hadamard_dim == 16) &&
          op->type == GGML_TYPE_F32 && op->ne[0] > 0 && op->ne[0] <= INT32_MAX &&
          op->ne[1] >= 0 && op->ne[1] <= INT32_MAX && op->ne[2] == 1 && op->ne[3] == 1 &&
          ggml_is_contiguous(op) &&
          x->type == GGML_TYPE_F32 && x->ne[0] > 0 && x->ne[0] <= INT32_MAX &&
          (x->ne[0] % group_size) == 0 && x->ne[1] == op->ne[1] && x->ne[2] == 1 && x->ne[3] == 1 &&
          ggml_is_contiguous(x) &&
          codes->type == (q == 2 ? GGML_TYPE_I8 : GGML_TYPE_I16) &&
          codes->ne[0] == x->ne[0] / 8 && codes->ne[1] == op->ne[0] && codes->ne[2] == 1 && codes->ne[3] == 1 &&
          ggml_is_contiguous(codes) &&
          scales->type == GGML_TYPE_F16 &&
          scales->ne[0] == x->ne[0] / group_size && scales->ne[1] == op->ne[0] && scales->ne[2] == 1 && scales->ne[3] == 1 &&
          ggml_is_contiguous(scales))) {
        return false;
    }
    if (rank == 0) {
        return l1 == nullptr && l2 == nullptr;
    }
    return l1 != nullptr && l2 != nullptr &&
           l1->type == GGML_TYPE_F16 && l2->type == GGML_TYPE_F16 &&
           l1->ne[0] == rank && l1->ne[1] == op->ne[0] && l1->ne[2] == 1 && l1->ne[3] == 1 &&
           l2->ne[0] == x->ne[0] && l2->ne[1] == rank && l2->ne[2] == 1 && l2->ne[3] == 1 &&
           ggml_is_contiguous(l1) && ggml_is_contiguous(l2);
}

void ggml_cuda_op_nestquant_e8_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_nestquant_e8_mul_mat_supported(dst));
    const ggml_tensor * codes  = dst->src[0];
    const ggml_tensor * scales = dst->src[1];
    const ggml_tensor * x      = dst->src[2];
    const ggml_tensor * l1     = dst->src[3];
    const ggml_tensor * l2     = dst->src[4];

    int32_t params[4] = { 0, 0, 0, 0 };
    memcpy(params, dst->op_params, sizeof(params));
    const int32_t q          = params[0];
    const int32_t group_size = params[1];
    const int32_t rank       = params[2];

    const int M = (int) dst->ne[0];
    const int N = (int) dst->ne[1];
    const int K = (int) x->ne[0];
    if (N <= 0 || M <= 0) {
        return;
    }

    const int rc = ggml_cuda_nestquant_e8_gemm_f32(
        (const float *)    x->data,
        codes->data,
        (const uint16_t *) scales->data,
        nullptr,
        l1 ? (const uint16_t *) l1->data : nullptr,
        l2 ? (const uint16_t *) l2->data : nullptr,
        (float *)          dst->data,
        M, N, K, q, group_size, rank,
        (void *) ctx.stream());
    GGML_ASSERT(rc == 0);
}

bool ggml_cuda_nestquant_e8_mul_mat_id_supported(const ggml_tensor * op) {
    int32_t params[4] = { 0, 0, 0, 0 };
    memcpy(params, op->op_params, sizeof(params));
    const int32_t q = params[0], group_size = params[1], rank = params[2], hadamard_dim = params[3];
    const ggml_tensor * codes  = op->src[0];
    const ggml_tensor * scales = op->src[1];
    const ggml_tensor * x      = op->src[2];
    const ggml_tensor * ids    = op->src[3];
    const ggml_tensor * l1     = op->src[4];
    const ggml_tensor * l2     = op->src[5];
    if (!(codes && scales && x && ids &&
          (q == 2 || q == 3 || q == 4) &&
          group_size > 0 && (group_size % 8) == 0 &&
          rank >= 0 && rank <= 65535 &&
          (hadamard_dim == 0 || hadamard_dim == 8 || hadamard_dim == 16) &&
          op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float) &&
          op->ne[0] > 0 && op->ne[3] == 1 &&
          x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) &&
          x->ne[0] > 0 && (x->ne[0] % group_size) == 0 &&
          x->ne[1] > 0 && x->ne[2] == op->ne[2] && x->ne[3] == 1 &&
          ids->type == GGML_TYPE_I32 && ids->ne[0] == op->ne[1] && ids->ne[1] == op->ne[2] &&
          ids->ne[2] == 1 && ids->ne[3] == 1 && ids->ne[0] % x->ne[1] == 0 &&
          codes->type == (q == 2 ? GGML_TYPE_I8 : GGML_TYPE_I16) &&
          codes->ne[0] == x->ne[0] / 8 && codes->ne[1] == op->ne[0] && codes->ne[2] > 0 && codes->ne[3] == 1 &&
          scales->type == GGML_TYPE_F16 &&
          scales->ne[0] == x->ne[0] / group_size && scales->ne[1] == op->ne[0] && scales->ne[2] == codes->ne[2] && scales->ne[3] == 1 &&
          ggml_is_contiguous_rows(codes) && ggml_is_contiguous_rows(scales))) {
        return false;
    }
    if (rank == 0) {
        return l1 == nullptr && l2 == nullptr;
    }
    return l1 != nullptr && l2 != nullptr &&
           l1->type == GGML_TYPE_F16 && l2->type == GGML_TYPE_F16 &&
           l1->ne[0] == rank && l1->ne[1] == op->ne[0] && l1->ne[2] == codes->ne[2] && l1->ne[3] == 1 &&
           l2->ne[0] == x->ne[0] && l2->ne[1] == rank && l2->ne[2] == codes->ne[2] && l2->ne[3] == 1 &&
           ggml_is_contiguous_rows(l1) && ggml_is_contiguous_rows(l2);
}

void ggml_cuda_op_nestquant_e8_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_nestquant_e8_mul_mat_id_supported(dst));
    const ggml_tensor * codes  = dst->src[0];
    const ggml_tensor * scales = dst->src[1];
    const ggml_tensor * x      = dst->src[2];
    const ggml_tensor * ids    = dst->src[3];
    const ggml_tensor * l1     = dst->src[4];
    const ggml_tensor * l2     = dst->src[5];

    int32_t params[4] = { 0, 0, 0, 0 };
    memcpy(params, dst->op_params, sizeof(params));
    const int32_t q          = params[0];
    const int32_t group_size = params[1];
    const int32_t rank       = params[2];

    const int64_t d_in        = x->ne[0];
    const int64_t d_out       = dst->ne[0];
    const int64_t n_used      = dst->ne[1];
    const int64_t n_tok       = dst->ne[2];
    const int64_t n_x         = x->ne[1];
    const int64_t n_expert    = codes->ne[2];
    const int64_t total_pairs = n_used * n_tok;
    const int64_t total_warps = d_out * total_pairs;
    if (total_warps <= 0) {
        return;
    }

    cudaStream_t stream = ctx.stream();
    float * d_Z = nullptr;
    if (rank > 0 && l1 != nullptr && l2 != nullptr) {
        const size_t z_bytes = (size_t) total_pairs * (size_t) rank * sizeof(float);
        d_Z = reinterpret_cast<float *>(nqf_get_workspace(ctx.device, stream, z_bytes));
        const dim3 grid_z((unsigned) total_pairs, (unsigned) rank);
        nqf_svdquant_proj_l2_id_kernel<<<grid_z, 128u, 0, stream>>>(
            (const char *) x->data, (const char *) l2->data, (const char *) ids->data, d_Z,
            d_in, n_used, n_x, n_expert, rank,
            x->nb[1], x->nb[2], l2->nb[1], l2->nb[2], ids->nb[0], ids->nb[1]);
    }

    constexpr int WARPS_PER_BLOCK = 4;
    const dim3    block(WARPS_PER_BLOCK * WARP_SIZE);
    const dim3    grid((unsigned) ((total_warps + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK));

    if (q == 2) {
        nqf_e8_id_kernel<2><<<grid, block, 0, stream>>>(
            (const char *) codes->data, (const char *) scales->data, (const char *) x->data, (const char *) ids->data,
            d_Z, l1 ? (const char *) l1->data : nullptr, (char *) dst->data,
            d_in, d_out, n_used, n_tok, n_x, n_expert, group_size, rank,
            codes->nb[1], codes->nb[2], scales->nb[1], scales->nb[2],
            x->nb[1], x->nb[2], ids->nb[0], ids->nb[1],
            l1 ? l1->nb[1] : 0, l1 ? l1->nb[2] : 0, dst->nb[1], dst->nb[2]);
    } else if (q == 3) {
        nqf_e8_id_kernel<3><<<grid, block, 0, stream>>>(
            (const char *) codes->data, (const char *) scales->data, (const char *) x->data, (const char *) ids->data,
            d_Z, l1 ? (const char *) l1->data : nullptr, (char *) dst->data,
            d_in, d_out, n_used, n_tok, n_x, n_expert, group_size, rank,
            codes->nb[1], codes->nb[2], scales->nb[1], scales->nb[2],
            x->nb[1], x->nb[2], ids->nb[0], ids->nb[1],
            l1 ? l1->nb[1] : 0, l1 ? l1->nb[2] : 0, dst->nb[1], dst->nb[2]);
    } else {
        nqf_e8_id_kernel<4><<<grid, block, 0, stream>>>(
            (const char *) codes->data, (const char *) scales->data, (const char *) x->data, (const char *) ids->data,
            d_Z, l1 ? (const char *) l1->data : nullptr, (char *) dst->data,
            d_in, d_out, n_used, n_tok, n_x, n_expert, group_size, rank,
            codes->nb[1], codes->nb[2], scales->nb[1], scales->nb[2],
            x->nb[1], x->nb[2], ids->nb[0], ids->nb[1],
            l1 ? l1->nb[1] : 0, l1 ? l1->nb[2] : 0, dst->nb[1], dst->nb[2]);
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_flute_lut_mul_mat_supported(const ggml_tensor * op) {
    int32_t params[3] = { 0, 0, 0 };
    memcpy(params, op->op_params, sizeof(params));
    const int32_t bits = params[0], group_size = params[1], rank = params[2];
    const ggml_tensor * packed  = op->src[0];
    const ggml_tensor * scales  = op->src[1];
    const ggml_tensor * vec_lut = op->src[2];
    const ggml_tensor * x       = op->src[3];
    const ggml_tensor * l1      = op->src[4];
    const ggml_tensor * l2      = op->src[5];
    const int64_t lut_elems = nqf_flute_lut_floats(bits);
    if (!(packed && scales && vec_lut && x && lut_elems > 0 &&
          group_size > 0 && (group_size % 4) == 0 && rank >= 0 && rank <= 65535 &&
          op->type == GGML_TYPE_F32 && op->ne[0] > 0 && op->ne[0] <= INT32_MAX &&
          op->ne[1] >= 0 && op->ne[1] <= INT32_MAX && op->ne[2] == 1 && op->ne[3] == 1 &&
          ggml_is_contiguous(op) &&
          x->type == GGML_TYPE_F32 && x->ne[0] > 0 && x->ne[0] <= INT32_MAX &&
          (x->ne[0] % group_size) == 0 && x->ne[1] == op->ne[1] && x->ne[2] == 1 && x->ne[3] == 1 &&
          ggml_is_contiguous(x) &&
          packed->type == GGML_TYPE_I8 &&
          packed->ne[0] == (x->ne[0] * bits) / 8 && packed->ne[1] == op->ne[0] && packed->ne[2] == 1 && packed->ne[3] == 1 &&
          ggml_is_contiguous(packed) &&
          scales->type == GGML_TYPE_F16 &&
          scales->ne[0] == x->ne[0] / group_size && scales->ne[1] == op->ne[0] && scales->ne[2] == 1 && scales->ne[3] == 1 &&
          ggml_is_contiguous(scales) &&
          vec_lut->type == GGML_TYPE_F32 && vec_lut->ne[0] == lut_elems &&
          vec_lut->ne[1] == 1 && vec_lut->ne[2] == 1 && vec_lut->ne[3] == 1 &&
          ggml_is_contiguous(vec_lut))) {
        return false;
    }
    if (rank == 0) {
        return l1 == nullptr && l2 == nullptr;
    }
    return l1 != nullptr && l2 != nullptr &&
           l1->type == GGML_TYPE_F16 && l2->type == GGML_TYPE_F16 &&
           l1->ne[0] == rank && l1->ne[1] == op->ne[0] && l1->ne[2] == 1 && l1->ne[3] == 1 &&
           l2->ne[0] == x->ne[0] && l2->ne[1] == rank && l2->ne[2] == 1 && l2->ne[3] == 1 &&
           ggml_is_contiguous(l1) && ggml_is_contiguous(l2);
}

void ggml_cuda_op_flute_lut_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_flute_lut_mul_mat_supported(dst));
    const ggml_tensor * packed  = dst->src[0];
    const ggml_tensor * scales  = dst->src[1];
    const ggml_tensor * vec_lut = dst->src[2];
    const ggml_tensor * x       = dst->src[3];
    const ggml_tensor * l1      = dst->src[4];
    const ggml_tensor * l2      = dst->src[5];

    int32_t params[3] = { 0, 0, 0 };
    memcpy(params, dst->op_params, sizeof(params));
    const int32_t bits       = params[0];
    const int32_t group_size = params[1];
    const int32_t rank       = params[2];

    const int M = (int) dst->ne[0];
    const int N = (int) dst->ne[1];
    const int K = (int) x->ne[0];
    if (N <= 0 || M <= 0) {
        return;
    }

    // batched prefill/verify: dequantize W to FP16 and run Tensor-Core GEMM, then add SVDQ low-rank term
    const int  dev_cc       = ggml_cuda_info().devices[ctx.device].cc;
    const int  chunk_vals   = nqf_flute_chunk_vals(bits);
    const bool deq_align_ok = (chunk_vals > 0) &&
                              ((K % chunk_vals) == 0) && ((group_size % chunk_vals) == 0) &&
                              ((packed->nb[1] & 3) == 0) && ((((uintptr_t) packed->data) & 3) == 0);
    const bool can_gemm_2d  = (N >= 4) && (N <= 65535) && !ctx.in_graph_capture &&
                              fast_fp16_hardware_available(dev_cc) && deq_align_ok &&
                              (dst->nb[1] == (size_t) M * sizeof(float)) &&
                              ((size_t) M * (size_t) K * sizeof(half) <= (256ULL << 20));
    if (can_gemm_2d) {
        cudaStream_t stream = ctx.stream();
        ggml_cuda_pool_alloc<half> w_f16(ctx.pool(), (size_t) M * (size_t) K);
        ggml_cuda_pool_alloc<half> x_f16(ctx.pool(), (size_t) N * (size_t) K);

        const dim3 grid_deq((unsigned) ((M + 3) / 4), 1u);
        if (bits == 4) {
            nqf_flute_dequant_f16_kernel<4><<<grid_deq, 128u, 0, stream>>>(
                (const char *) packed->data, (const char *) scales->data, (const float *) vec_lut->data,
                w_f16.get(), K, M, group_size,
                packed->nb[1], 0, scales->nb[1], 0, nullptr);
        } else if (bits == 2) {
            nqf_flute_dequant_f16_kernel<2><<<grid_deq, 128u, 0, stream>>>(
                (const char *) packed->data, (const char *) scales->data, (const float *) vec_lut->data,
                w_f16.get(), K, M, group_size,
                packed->nb[1], 0, scales->nb[1], 0, nullptr);
        } else if (bits == 6) {
            nqf_flute_dequant_f16_kernel<6><<<grid_deq, 128u, 0, stream>>>(
                (const char *) packed->data, (const char *) scales->data, (const float *) vec_lut->data,
                w_f16.get(), K, M, group_size,
                packed->nb[1], 0, scales->nb[1], 0, nullptr);
        } else {
            nqf_flute_dequant_f16_kernel<8><<<grid_deq, 128u, 0, stream>>>(
                (const char *) packed->data, (const char *) scales->data, (const float *) vec_lut->data,
                w_f16.get(), K, M, group_size,
                packed->nb[1], 0, scales->nb[1], 0, nullptr);
        }

        const int64_t x_items = ((K & 3) == 0) ? (K >> 2) : K;
        const dim3    grid_x((unsigned) std::min<int64_t>((x_items + 255) / 256, 65535), (unsigned) N);
        nqf_f32_to_f16_2d_kernel<<<grid_x, 256u, 0, stream>>>(
            (const char *) x->data, x_f16.get(), K, N, x->nb[1]);

        nqf_gemm_f16_f32(ctx, stream, w_f16.get(), x_f16.get(), (float *) dst->data,
                         M, N, K, M);

        if (rank > 0 && l1 != nullptr && l2 != nullptr) {
            float * d_Z = nqf_prepare_svdquant_z(
                (const float *) x->data, (const uint16_t *) l1->data, (const uint16_t *) l2->data,
                N, K, rank, stream);
            if (d_Z != nullptr) {
                const dim3 grid_l1((unsigned) ((M + 255) / 256), (unsigned) N);
                nqf_svdquant_add_l1_kernel<<<grid_l1, 256u, 0, stream>>>(
                    d_Z, (const uint16_t *) l1->data, (float *) dst->data, M, rank);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int rc = ggml_cuda_flute_lut_gemm_f32(
        (const float *)    x->data,
        (const uint8_t *)  packed->data,
        (const uint16_t *) scales->data,
        (const float *)    vec_lut->data,
        l1 ? (const uint16_t *) l1->data : nullptr,
        l2 ? (const uint16_t *) l2->data : nullptr,
        (float *)          dst->data,
        M, N, K, bits, group_size, rank,
        (void *) ctx.stream());
    GGML_ASSERT(rc == 0);
}

bool ggml_cuda_flute_lut_mul_mat_id_supported(const ggml_tensor * op) {
    int32_t params[3] = { 0, 0, 0 };
    memcpy(params, op->op_params, sizeof(params));
    const int32_t bits = params[0], group_size = params[1], rank = params[2];
    const ggml_tensor * packed  = op->src[0];
    const ggml_tensor * scales  = op->src[1];
    const ggml_tensor * vec_lut = op->src[2];
    const ggml_tensor * x       = op->src[3];
    const ggml_tensor * ids     = op->src[4];
    const ggml_tensor * l1      = op->src[5];
    const ggml_tensor * l2      = op->src[6];
    const int64_t lut_elems = nqf_flute_lut_floats(bits);
    if (!(packed && scales && vec_lut && x && ids && lut_elems > 0 &&
          group_size > 0 && (group_size % 4) == 0 && rank >= 0 && rank <= 65535 &&
          op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float) &&
          op->ne[0] > 0 && op->ne[3] == 1 &&
          x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) &&
          x->ne[0] > 0 && (x->ne[0] % group_size) == 0 &&
          x->ne[1] > 0 && x->ne[2] == op->ne[2] && x->ne[3] == 1 &&
          ids->type == GGML_TYPE_I32 && ids->ne[0] == op->ne[1] && ids->ne[1] == op->ne[2] &&
          ids->ne[2] == 1 && ids->ne[3] == 1 && ids->ne[0] % x->ne[1] == 0 &&
          packed->type == GGML_TYPE_I8 &&
          packed->ne[0] == (x->ne[0] * bits) / 8 && packed->ne[1] == op->ne[0] && packed->ne[2] > 0 && packed->ne[3] == 1 &&
          scales->type == GGML_TYPE_F16 &&
          scales->ne[0] == x->ne[0] / group_size && scales->ne[1] == op->ne[0] && scales->ne[2] == packed->ne[2] && scales->ne[3] == 1 &&
          vec_lut->type == GGML_TYPE_F32 && vec_lut->ne[0] == lut_elems &&
          vec_lut->ne[1] == 1 && vec_lut->ne[2] == 1 && vec_lut->ne[3] == 1 &&
          ggml_is_contiguous_rows(packed) && ggml_is_contiguous_rows(scales) && ggml_is_contiguous(vec_lut))) {
        return false;
    }
    if (rank == 0) {
        return l1 == nullptr && l2 == nullptr;
    }
    return l1 != nullptr && l2 != nullptr &&
           l1->type == GGML_TYPE_F16 && l2->type == GGML_TYPE_F16 &&
           l1->ne[0] == rank && l1->ne[1] == op->ne[0] && l1->ne[2] == packed->ne[2] && l1->ne[3] == 1 &&
           l2->ne[0] == x->ne[0] && l2->ne[1] == rank && l2->ne[2] == packed->ne[2] && l2->ne[3] == 1 &&
           ggml_is_contiguous_rows(l1) && ggml_is_contiguous_rows(l2);
}

static bool nqf_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) {
        return false;
    }
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t a1 = a0 + ggml_nbytes(a);
    const uintptr_t b0 = (uintptr_t) b->data;
    const uintptr_t b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

bool ggml_cuda_op_flute_lut_mul_mat_id_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * flute_node,
        const ggml_tensor         * csr_node,
        const ggml_tensor         * bias_src,
        ggml_tensor               * dst,
        const ggml_tensor         * se_ids,
        const ggml_tensor         * se_weights,
        const ggml_tensor         * add_ext) {
    if (!flute_node || !dst || !ggml_cuda_flute_lut_mul_mat_id_supported(flute_node)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float) ||
        dst->ne[0] != flute_node->ne[0] || dst->ne[1] != flute_node->ne[1] ||
        dst->ne[2] != flute_node->ne[2] || dst->ne[3] != 1) {
        return false;
    }
    const char * add_ext_ptr = nullptr;
    size_t       add_ext_nb1 = 0, add_ext_nb2 = 0;
    if (add_ext) {
        if (add_ext->type != GGML_TYPE_F32 || add_ext->nb[0] != sizeof(float) ||
            add_ext->ne[0] != dst->ne[0] || add_ext->ne[1] != dst->ne[1] ||
            add_ext->ne[2] != dst->ne[2] || add_ext->ne[3] != 1 ||
            nqf_tensors_overlap(dst, add_ext)) {
            return false;
        }
        add_ext_ptr = (const char *) add_ext->data;
        add_ext_nb1 = add_ext->nb[1];
        add_ext_nb2 = add_ext->nb[2];
    }

    const ggml_tensor * packed  = flute_node->src[0];
    const ggml_tensor * scales  = flute_node->src[1];
    const ggml_tensor * vec_lut = flute_node->src[2];
    const ggml_tensor * x       = flute_node->src[3];
    const ggml_tensor * ids     = flute_node->src[4];
    const ggml_tensor * l1      = flute_node->src[5];
    const ggml_tensor * l2      = flute_node->src[6];

    if (nqf_tensors_overlap(dst, packed) || nqf_tensors_overlap(dst, scales) ||
        nqf_tensors_overlap(dst, vec_lut) || nqf_tensors_overlap(dst, x) ||
        nqf_tensors_overlap(dst, ids) ||
        (l1 != nullptr && nqf_tensors_overlap(dst, l1)) ||
        (l2 != nullptr && nqf_tensors_overlap(dst, l2))) {
        return false;
    }

    int32_t params[3] = { 0, 0, 0 };
    memcpy(params, flute_node->op_params, sizeof(params));
    const int32_t bits       = params[0];
    const int32_t group_size = params[1];
    const int32_t rank       = params[2];

    const int64_t d_in     = x->ne[0];
    const int64_t d_out    = dst->ne[0];
    const int64_t n_used   = dst->ne[1];
    const int64_t n_tok    = dst->ne[2];
    const int64_t n_x      = x->ne[1];
    const int64_t n_expert = packed->ne[2];
    const int64_t n_pairs  = n_used * n_tok;

    if (d_out * n_pairs <= 0) {
        return true;
    }

    const int32_t vals_per_word = nqf_flute_chunk_vals(bits);
    if (vals_per_word == 0 ||
        (d_in % vals_per_word) != 0 || (group_size % vals_per_word) != 0 ||
        (packed->nb[1] & 3) != 0 || (packed->nb[2] & 3) != 0 ||
        ((((uintptr_t) packed->data) & 3) != 0) ||
        n_pairs > 65535) {
        return false;
    }

    const int32_t * csr_row_ptr = nullptr;
    const int32_t * csr_col_idx = nullptr;
    const char    * csr_val     = nullptr;
    bool            csr_val_f16 = false;
    if (csr_node != nullptr) {
        if (csr_node->op != GGML_OP_SPARSE_CSR_MUL_MAT_ID ||
            csr_node->type != GGML_TYPE_F32 || csr_node->nb[0] != sizeof(float) ||
            csr_node->ne[0] != d_out || csr_node->ne[1] != n_used || csr_node->ne[2] != n_tok || csr_node->ne[3] != 1 ||
            csr_node->src[0]->type != GGML_TYPE_I32 || csr_node->src[1]->type != GGML_TYPE_I32 ||
            (csr_node->src[2]->type != GGML_TYPE_F16 && csr_node->src[2]->type != GGML_TYPE_F32) ||
            csr_node->src[3] != x || csr_node->src[4] != ids ||
            csr_node->src[0]->ne[0] != n_expert * d_out + 1 ||
            csr_node->src[1]->ne[0] != csr_node->src[2]->ne[0] ||
            !ggml_is_contiguous(csr_node->src[0]) || !ggml_is_contiguous(csr_node->src[1]) ||
            !ggml_is_contiguous(csr_node->src[2]) ||
            nqf_tensors_overlap(dst, csr_node->src[0]) ||
            nqf_tensors_overlap(dst, csr_node->src[1]) ||
            nqf_tensors_overlap(dst, csr_node->src[2])) {
            return false;
        }
        csr_row_ptr = (const int32_t *) csr_node->src[0]->data;
        csr_col_idx = (const int32_t *) csr_node->src[1]->data;
        csr_val     = (const char    *) csr_node->src[2]->data;
        csr_val_f16 = (csr_node->src[2]->type == GGML_TYPE_F16);
    }

    const char * bias_ptr = nullptr;
    size_t       bias_nb1 = 0;
    if (bias_src != nullptr) {
        if (bias_src->type != GGML_TYPE_F32 || bias_src->nb[0] != sizeof(float) ||
            bias_src->ne[0] != d_out || bias_src->ne[1] != n_expert ||
            bias_src->ne[2] != 1 || bias_src->ne[3] != 1 ||
            nqf_tensors_overlap(dst, bias_src)) {
            return false;
        }
        bias_ptr = (const char *) bias_src->data;
        bias_nb1 = bias_src->nb[1];
    }

    const int32_t * se_ids_ptr     = nullptr;
    int32_t         n_se           = 0;
    const char    * se_weights_ptr = nullptr;
    size_t          se_nb1         = 0;
    size_t          se_nb2         = 0;
    bool            se_is_q8_0     = false;
    if (se_ids != nullptr || se_weights != nullptr) {
        if (!se_ids || !se_weights ||
            se_ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(se_ids) ||
            se_ids->ne[1] != 1 || se_ids->ne[2] != 1 || se_ids->ne[3] != 1 ||
            se_ids->ne[0] <= 0 || se_ids->ne[0] > 16 ||
            (se_weights->type != GGML_TYPE_Q4_K && se_weights->type != GGML_TYPE_Q8_0) ||
            se_weights->ne[0] != d_in || se_weights->ne[1] != d_out ||
            se_weights->ne[2] != se_ids->ne[0] || se_weights->ne[3] != 1 ||
            (se_weights->type == GGML_TYPE_Q4_K && (d_in % QK_K)  != 0) ||
            (se_weights->type == GGML_TYPE_Q8_0 && (d_in % QK8_0) != 0) ||
            nqf_tensors_overlap(dst, se_ids) ||
            nqf_tensors_overlap(dst, se_weights)) {
            return false;
        }
        se_ids_ptr     = (const int32_t *) se_ids->data;
        n_se           = (int32_t) se_ids->ne[0];
        se_weights_ptr = (const char *) se_weights->data;
        se_nb1         = se_weights->nb[1];
        se_nb2         = se_weights->nb[2];
        se_is_q8_0     = (se_weights->type == GGML_TYPE_Q8_0);
    }

    const int    dev_cc       = ggml_cuda_info().devices[ctx.device].cc;
    const size_t smpb         = ggml_cuda_info().devices[ctx.device].smpb;
    const bool   x_vec4_ok    = ((((uintptr_t) x->data) & 15) == 0) &&
                                ((x->nb[1] & 15) == 0) && ((x->nb[2] & 15) == 0);
#if defined(GGML_USE_HIP)
    const bool   has_amd_wmma_flute  = (GGML_CUDA_CC_IS_RDNA4(dev_cc) || GGML_CUDA_CC_IS_RDNA3(dev_cc)) &&
                                       (ggml_cuda_info().devices[ctx.device].warp_size == 32);
    const bool   p_vec4_ok_flute     = ((((uintptr_t) packed->data) & 15) == 0) &&
                                       ((packed->nb[1] & 15) == 0) && ((packed->nb[2] & 15) == 0);
    const int64_t max_tiles_flute    = std::max<int64_t>(1, std::min<int64_t>(n_pairs, n_expert + (n_pairs / 64)));
    const bool    wmma_flute_shape_ok = !nqf_rdna_wmma_disabled() && has_amd_wmma_flute &&
                                       (bits == 4) && (n_tok >= 16) && (n_expert <= 65535) && (max_tiles_flute <= 65535) &&
                                       (group_size == 64 || group_size == 128) &&
                                       ((d_in & 63) == 0) && ((d_in % group_size) == 0) &&
                                       p_vec4_ok_flute && x_vec4_ok;
    const bool   wmma_flute_se_ok    = (se_weights_ptr == nullptr) || se_is_q8_0;
    const bool   use_wmma_flute      = wmma_flute_shape_ok && wmma_flute_se_ok;
#else
    const bool   use_wmma_flute      = false;
#endif
#if !defined(GGML_USE_HIP)
    const bool   use_mma_flute       = turing_mma_available(dev_cc) &&
                                       (bits == 4) && (n_tok >= 8) && (n_expert <= 65535) &&
                                       (n_pairs > 0) && (n_pairs <= 65535) &&
                                       (group_size >= 32) && ((group_size & (group_size - 1)) == 0) &&
                                       ((d_in & 127) == 0) && ((d_in % group_size) == 0) &&
                                       (se_weights_ptr == nullptr);
#else
    const bool   use_mma_flute       = false;
#endif
    const int64_t flute_gemm_min_mt  = use_wmma_flute ? 32 : 2;
    const bool    use_moe_gemm       = !use_mma_flute && (n_tok >= 8) && !ctx.in_graph_capture &&
                                       fast_fp16_hardware_available(dev_cc) &&
                                       (n_pairs >= n_expert * flute_gemm_min_mt) && (n_expert <= 65535) &&
                                       !(use_wmma_flute && se_weights_ptr != nullptr);
    if ((use_moe_gemm || (n_tok >= 8 && turing_mma_available(dev_cc) && bits == 4 && (n_pairs >= n_expert * 2))) &&
        se_weights_ptr != nullptr) {
        // Let large-batch GEMM prefill with SE fall back to separate FLUTE MMA/GEMM + MMQ/cuBLAS SE + blend.
        return false;
    }

    const size_t lut_bytes   = (size_t) nqf_flute_lut_floats(bits) * sizeof(float);
    // For 4-bit FLUTE with large d_in (>2048, e.g. down_proj d_in=4096), skip staging 16 KiB s_x in LDS
    // when x is 16-byte aligned: keeps LDS at 2 KiB for maximum wave occupancy and streams x from L1/L2.
    const bool   prefer_nosx = (bits == 4 && d_in > 2048 && x_vec4_ok);
    const bool   use_sx      = !prefer_nosx && ((lut_bytes + (size_t) d_in * sizeof(float)) <= smpb);
    const size_t se_q8_shmem = (se_weights_ptr != nullptr && se_is_q8_0 && d_in <= 4096)
        ? ((size_t) (d_in >> 2) * sizeof(int) + (size_t) (d_in / QK8_0) * sizeof(float))
        : 0;
    const size_t shmem_dec   = std::max<size_t>(lut_bytes + (use_sx ? (size_t) d_in * sizeof(float) : 0), se_q8_shmem);
    if (!use_moe_gemm && !use_wmma_flute && !use_mma_flute &&
        ((!use_sx && !x_vec4_ok) || (se_weights_ptr != nullptr && !x_vec4_ok) || shmem_dec > smpb)) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<float> z_alloc(ctx.pool());
    float * d_Z = nullptr;
    const bool has_svdq = (rank > 0 && l1 != nullptr && l2 != nullptr);

#if defined(GGML_USE_HIP)
    if (use_wmma_flute && !use_moe_gemm) {
        const size_t n_ints = (size_t) (2 * n_expert + 3) + (size_t) (4 * n_pairs) + (size_t) (3 * max_tiles_flute);
        ggml_cuda_pool_alloc<int32_t> ws_alloc(ctx.pool(), n_ints);
        int32_t *    ws              = ws_alloc.get();
        int32_t *    d_offsets       = ws;
        int32_t *    d_cursor        = d_offsets + (n_expert + 1);
        int32_t *    d_invalid_count = d_cursor  + n_expert;
        int32_t *    d_tile_count    = d_invalid_count + 1;
        int32_t *    d_sorted_s      = d_tile_count + 1;
        int32_t *    d_sorted_t      = d_sorted_s + n_pairs;
        int32_t *    d_invalid_s     = d_sorted_t + n_pairs;
        int32_t *    d_invalid_t     = d_invalid_s + n_pairs;
        int32_t *    d_tile_e        = d_invalid_t + n_pairs;
        int32_t *    d_tile_base     = d_tile_e + max_tiles_flute;
        int32_t *    d_tile_mt       = d_tile_base + max_tiles_flute;

        nqf_qtip_group_pairs_kernel<<<1, 256, 0, stream>>>(
            (const char *) ids->data, n_used, n_tok, n_expert,
            ids->nb[0], ids->nb[1],
            d_offsets, d_cursor, d_invalid_count,
            d_sorted_s, d_sorted_t, d_invalid_s, d_invalid_t,
            d_tile_e, d_tile_base, d_tile_mt, d_tile_count);

        if (has_svdq) {
            d_Z = nqf_alloc_z_buf(ctx.device, stream, z_alloc, (size_t) n_pairs * (size_t) rank);
            const size_t grp_l2_shmem = 4u * (128u / WARP_SIZE) * sizeof(float) + (size_t) d_in * sizeof(half);
            if (n_pairs >= n_expert * 2 && grp_l2_shmem <= smpb) {
                const dim3 grid_z((unsigned) max_tiles_flute, (unsigned) rank);
                nqf_svdquant_proj_l2_grouped_id_kernel<<<grid_z, 128u, grp_l2_shmem, stream>>>(
                    (const char *) x->data, (const char *) l2->data, d_Z,
                    d_in, n_used, n_x, rank,
                    x->nb[1], x->nb[2], l2->nb[1], l2->nb[2],
                    d_tile_e, d_tile_base, d_tile_mt, d_tile_count,
                    d_sorted_s, d_sorted_t, se_ids_ptr, n_se);
            } else {
                const dim3 grid_z((unsigned) n_pairs, (unsigned) rank);
                nqf_svdquant_proj_l2_id_kernel<<<grid_z, 128u, 0, stream>>>(
                    (const char *) x->data, (const char *) l2->data, (const char *) ids->data, d_Z,
                    d_in, n_used, n_x, n_expert, rank,
                    x->nb[1], x->nb[2], l2->nb[1], l2->nb[2], ids->nb[0], ids->nb[1],
                    se_ids_ptr, n_se);
            }
        }

        const dim3 grid((unsigned) ((d_out + 63) / 64), (unsigned) max_tiles_flute);
        if (se_weights_ptr != nullptr && se_is_q8_0) {
            nqf_flute4b_mul_mat_id_wmma_rdna_kernel<NQF_SE_Q8_0><<<grid, 128, 0, stream>>>(
                (const char *) packed->data, (const char *) scales->data, (const float *) vec_lut->data,
                (const char *) x->data, d_Z, l1 ? (const char *) l1->data : nullptr, (char *) dst->data,
                d_in, d_out, n_used, n_x, group_size, rank,
                packed->nb[1], packed->nb[2], scales->nb[1], scales->nb[2],
                x->nb[1], x->nb[2], l1 ? l1->nb[1] : 0, l1 ? l1->nb[2] : 0, dst->nb[1], dst->nb[2],
                d_tile_e, d_tile_base, d_tile_mt, d_tile_count,
                d_sorted_s, d_sorted_t, d_invalid_count, d_invalid_s, d_invalid_t,
                csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_ptr, bias_nb1,
                se_ids_ptr, n_se, se_weights_ptr, se_nb1, se_nb2,
                add_ext_ptr, add_ext_nb1, add_ext_nb2);
        } else {
            nqf_flute4b_mul_mat_id_wmma_rdna_kernel<NQF_SE_NONE><<<grid, 128, 0, stream>>>(
                (const char *) packed->data, (const char *) scales->data, (const float *) vec_lut->data,
                (const char *) x->data, d_Z, l1 ? (const char *) l1->data : nullptr, (char *) dst->data,
                d_in, d_out, n_used, n_x, group_size, rank,
                packed->nb[1], packed->nb[2], scales->nb[1], scales->nb[2],
                x->nb[1], x->nb[2], l1 ? l1->nb[1] : 0, l1 ? l1->nb[2] : 0, dst->nb[1], dst->nb[2],
                d_tile_e, d_tile_base, d_tile_mt, d_tile_count,
                d_sorted_s, d_sorted_t, d_invalid_count, d_invalid_s, d_invalid_t,
                csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_ptr, bias_nb1,
                nullptr, 0, nullptr, 0, 0,
                add_ext_ptr, add_ext_nb1, add_ext_nb2);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
#endif

    if (has_svdq) {
        d_Z = nqf_alloc_z_buf(ctx.device, stream, z_alloc, (size_t) n_pairs * (size_t) rank);
        const dim3 grid_z((unsigned) n_pairs, (unsigned) rank);
        nqf_svdquant_proj_l2_id_kernel<<<grid_z, 128u, 0, stream>>>(
            (const char *) x->data, (const char *) l2->data, (const char *) ids->data, d_Z,
            d_in, n_used, n_x, n_expert, rank,
            x->nb[1], x->nb[2], l2->nb[1], l2->nb[2], ids->nb[0], ids->nb[1],
            se_ids_ptr, n_se);
    }

#if !defined(GGML_USE_HIP)
    if (use_mma_flute) {
        constexpr int64_t tile_m = 128;
        constexpr int64_t tile_n = 32;
        const int64_t n_m         = (d_out + tile_m - 1) / tile_m;
        const int64_t k_max       = std::min<int64_t>(n_expert, n_pairs);
        const int64_t max_n_tiles = (k_max + (n_pairs - k_max) / tile_n) * n_m;

        int32_t gs_shift = 0;
        while ((1 << gs_shift) < group_size) {
            ++gs_shift;
        }

        const size_t n_ws_ints = (size_t) (3 * n_expert + 4) + (size_t) (4 * n_pairs);
        ggml_cuda_pool_alloc<int32_t> ws_alloc(ctx.pool(), n_ws_ints);
        int32_t * ws              = ws_alloc.get();
        int32_t * d_offsets       = ws;
        int32_t * d_cursor        = d_offsets + (n_expert + 1);
        int32_t * d_tile_offsets  = d_cursor  + n_expert;
        int32_t * d_n_tiles       = d_tile_offsets + (n_expert + 1);
        int32_t * d_invalid_count = d_n_tiles + 1;
        int32_t * d_sorted_s      = d_invalid_count + 1;
        int32_t * d_sorted_t      = d_sorted_s + n_pairs;
        int32_t * d_invalid_s     = d_sorted_t + n_pairs;
        int32_t * d_invalid_t     = d_invalid_s + n_pairs;

        ggml_cuda_pool_alloc<nqf_flute_mma_tile_desc> tiles_dev(ctx.pool(), (size_t) std::max<int64_t>(1, max_n_tiles));
        ggml_cuda_pool_alloc<half>  x_sorted_f16(ctx.pool(), (size_t) n_pairs * (size_t) d_in);
        ggml_cuda_pool_alloc<float> y_sorted_f32(ctx.pool(), (size_t) n_pairs * (size_t) d_out);

        nqf_flute_group_pairs_and_tiles_kernel<<<1, 256, 0, stream>>>(
            (const char *) ids->data, n_used, n_tok, n_expert,
            ids->nb[0], ids->nb[1], (int32_t) d_out, (int32_t) tile_m, (int32_t) tile_n,
            d_offsets, d_cursor, d_tile_offsets, d_n_tiles, d_invalid_count,
            d_sorted_s, d_sorted_t, d_invalid_s, d_invalid_t, tiles_dev.get());

        const int64_t x_items = ((d_in & 3) == 0) ? (d_in >> 2) : d_in;
        const dim3    grid_gx((unsigned) std::min<int64_t>((x_items + 255) / 256, 65535), (unsigned) n_pairs);
        nqf_flute_gather_x_f16_gpu_kernel<<<grid_gx, 256u, 0, stream>>>(
            (const char *) x->data, x_sorted_f16.get(), d_in, n_x, n_expert,
            x->nb[1], x->nb[2], d_offsets, d_sorted_s, d_sorted_t);

        nqf_flute4b_mma_grouped_kernel<<<(unsigned) max_n_tiles, dim3(32, 16), 0, stream>>>(
            (const char *) packed->data, (const char *) scales->data, (const float *) vec_lut->data,
            x_sorted_f16.get(), y_sorted_f32.get(), tiles_dev.get(), d_n_tiles,
            d_in, d_out, gs_shift,
            packed->nb[1], packed->nb[2], scales->nb[1], scales->nb[2]);

        const dim3 grid_sc((unsigned) ((d_out + 255) / 256), (unsigned) n_pairs);
        nqf_flute_scatter_y_f32_gpu_kernel<<<grid_sc, 256u, 0, stream>>>(
            y_sorted_f32.get(), (const char *) x->data, (const char *) ids->data,
            d_Z, l1 ? (const char *) l1->data : nullptr, (char *) dst->data,
            d_out, n_used, n_x, n_expert, rank,
            x->nb[1], x->nb[2], ids->nb[0], ids->nb[1],
            l1 ? l1->nb[1] : 0, l1 ? l1->nb[2] : 0, dst->nb[1], dst->nb[2],
            d_offsets, d_sorted_s, d_sorted_t, d_invalid_count, d_invalid_s, d_invalid_t,
            csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_ptr, bias_nb1,
            add_ext_ptr, add_ext_nb1, add_ext_nb2);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
#endif

    if (use_moe_gemm) {
        const size_t n_ints = (size_t) (2 * n_expert + 2) + (size_t) (4 * n_pairs);
        ggml_cuda_pool_alloc<int32_t> ws_alloc(ctx.pool(), n_ints);
        int32_t *    ws              = ws_alloc.get();
        int32_t *    d_offsets       = ws;
        int32_t *    d_cursor        = d_offsets + (n_expert + 1);
        int32_t *    d_invalid_count = d_cursor  + n_expert;
        int32_t *    d_sorted_s      = d_invalid_count + 1;
        int32_t *    d_sorted_t      = d_sorted_s + n_pairs;
        int32_t *    d_invalid_s     = d_sorted_t + n_pairs;
        int32_t *    d_invalid_t     = d_invalid_s + n_pairs;

        nqf_qtip_group_pairs_kernel<<<1, 256, 0, stream>>>(
            (const char *) ids->data, n_used, n_tok, n_expert,
            ids->nb[0], ids->nb[1],
            d_offsets, d_cursor, d_invalid_count,
            d_sorted_s, d_sorted_t, d_invalid_s, d_invalid_t);

        std::vector<int32_t> h_offsets((size_t) n_expert + 1);
        CUDA_CHECK(cudaMemcpyAsync(h_offsets.data(), d_offsets, ((size_t) n_expert + 1) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const int64_t n_valid_pairs = (int64_t) h_offsets[(size_t) n_expert];
        ggml_cuda_pool_alloc<half>  x_sorted_f16(ctx.pool(), (size_t) std::max<int64_t>(1, n_valid_pairs) * (size_t) d_in);
        ggml_cuda_pool_alloc<float> y_sorted_f32(ctx.pool(), (size_t) std::max<int64_t>(1, n_valid_pairs) * (size_t) d_out);

        if (n_valid_pairs > 0) {
            const int64_t x_items = ((d_in & 3) == 0) ? (d_in >> 2) : d_in;
            const dim3    grid_gx((unsigned) std::min<int64_t>((x_items + 255) / 256, 65535), (unsigned) n_valid_pairs);
            nqf_qtip_gather_x_f16_kernel<<<grid_gx, 256u, 0, stream>>>(
                (const char *) x->data, x_sorted_f16.get(), d_in, n_x, n_valid_pairs,
                x->nb[1], x->nb[2], d_sorted_s, d_sorted_t);

            std::vector<int32_t> active_e;
            active_e.reserve((size_t) n_expert);
            for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
                if (h_offsets[(size_t) e + 1] > h_offsets[(size_t) e]) {
                    active_e.push_back(e);
                }
            }

            const size_t w_exp_elems = (size_t) d_out * (size_t) d_in;
            const size_t w_exp_bytes = w_exp_elems * sizeof(half);
            const size_t max_chunk   = std::max<size_t>(1, (32ULL << 20) / std::max<size_t>(1, w_exp_bytes));
            const size_t chunk_cap   = std::min<size_t>(max_chunk, active_e.size());
            ggml_cuda_pool_alloc<half> w_chunk_f16(ctx.pool(), chunk_cap * w_exp_elems);

            int32_t * d_active_e = d_cursor;
            CUDA_CHECK(cudaMemcpyAsync(d_active_e, active_e.data(), active_e.size() * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));

            for (size_t base_i = 0; base_i < active_e.size(); base_i += chunk_cap) {
                const size_t cur_chunk = std::min<size_t>(chunk_cap, active_e.size() - base_i);
                const dim3   grid_deq((unsigned) ((d_out + 3) / 4), (unsigned) cur_chunk);
                if (bits == 4) {
                    nqf_flute_dequant_f16_kernel<4><<<grid_deq, 128u, 0, stream>>>(
                        (const char *) packed->data, (const char *) scales->data, (const float *) vec_lut->data,
                        w_chunk_f16.get(), d_in, d_out, group_size,
                        packed->nb[1], packed->nb[2], scales->nb[1], scales->nb[2],
                        d_active_e + base_i);
                } else if (bits == 2) {
                    nqf_flute_dequant_f16_kernel<2><<<grid_deq, 128u, 0, stream>>>(
                        (const char *) packed->data, (const char *) scales->data, (const float *) vec_lut->data,
                        w_chunk_f16.get(), d_in, d_out, group_size,
                        packed->nb[1], packed->nb[2], scales->nb[1], scales->nb[2],
                        d_active_e + base_i);
                } else if (bits == 6) {
                    nqf_flute_dequant_f16_kernel<6><<<grid_deq, 128u, 0, stream>>>(
                        (const char *) packed->data, (const char *) scales->data, (const float *) vec_lut->data,
                        w_chunk_f16.get(), d_in, d_out, group_size,
                        packed->nb[1], packed->nb[2], scales->nb[1], scales->nb[2],
                        d_active_e + base_i);
                } else {
                    nqf_flute_dequant_f16_kernel<8><<<grid_deq, 128u, 0, stream>>>(
                        (const char *) packed->data, (const char *) scales->data, (const float *) vec_lut->data,
                        w_chunk_f16.get(), d_in, d_out, group_size,
                        packed->nb[1], packed->nb[2], scales->nb[1], scales->nb[2],
                        d_active_e + base_i);
                }

                for (size_t ci = 0; ci < cur_chunk; ++ci) {
                    const int32_t e       = active_e[base_i + ci];
                    const int64_t p_start = (int64_t) h_offsets[(size_t) e];
                    const int64_t mt      = (int64_t) h_offsets[(size_t) e + 1] - p_start;
                    nqf_gemm_f16_f32(
                        ctx, stream,
                        w_chunk_f16.get() + ci * w_exp_elems,
                        x_sorted_f16.get() + p_start * d_in,
                        y_sorted_f32.get() + p_start * d_out,
                        d_out, mt, d_in, d_out);
                }
            }
        }

        const dim3 grid_sc((unsigned) ((d_out + 255) / 256), (unsigned) std::max<int64_t>(1, n_valid_pairs));
        nqf_flute_scatter_y_f32_kernel<<<grid_sc, 256u, 0, stream>>>(
            y_sorted_f32.get(), (const char *) x->data, (const char *) ids->data,
            d_Z, l1 ? (const char *) l1->data : nullptr, (char *) dst->data,
            d_out, n_used, n_x, n_valid_pairs, rank,
            x->nb[1], x->nb[2], ids->nb[0], ids->nb[1],
            l1 ? l1->nb[1] : 0, l1 ? l1->nb[2] : 0, dst->nb[1], dst->nb[2],
            d_sorted_s, d_sorted_t, d_invalid_count, d_invalid_s, d_invalid_t,
            csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_ptr, bias_nb1,
            add_ext_ptr, add_ext_nb1, add_ext_nb2);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    const int32_t words_per_group = group_size / vals_per_word;
    int32_t       wpg_shift       = -1;
    if (words_per_group > 0 && (words_per_group & (words_per_group - 1)) == 0) {
        wpg_shift = 0;
        while ((1 << wpg_shift) < words_per_group) {
            ++wpg_shift;
        }
    }

    constexpr int BLOCK_THREADS  = 128;
    constexpr int ROWS_PER_BLOCK = (BLOCK_THREADS / WARP_SIZE) * 2;
    const dim3    grid((unsigned) ((d_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) n_pairs);
    const int     se_kind = (se_weights_ptr == nullptr) ? NQF_SE_NONE : (se_is_q8_0 ? NQF_SE_Q8_0 : NQF_SE_Q4_K);

    auto launch_dec = [&](auto bits_tag, auto se_tag, auto sx_tag) {
        constexpr int  BITS    = decltype(bits_tag)::value;
        constexpr int  SE_KIND = decltype(se_tag)::value;
        constexpr bool USE_SX  = decltype(sx_tag)::value;
        nqf_flute_id_fast_kernel<BITS, SE_KIND, USE_SX><<<grid, BLOCK_THREADS, shmem_dec, stream>>>(
            (const char *) packed->data, (const char *) scales->data, (const float *) vec_lut->data,
            (const char *) x->data, (const char *) ids->data,
            d_Z, l1 ? (const char *) l1->data : nullptr, (char *) dst->data,
            d_in, d_out, n_used, n_x, n_expert, group_size, wpg_shift, rank,
            packed->nb[1], packed->nb[2], scales->nb[1], scales->nb[2],
            x->nb[1], x->nb[2], ids->nb[0], ids->nb[1],
            l1 ? l1->nb[1] : 0, l1 ? l1->nb[2] : 0, dst->nb[1], dst->nb[2],
            csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_ptr, bias_nb1,
            se_ids_ptr, n_se, se_weights_ptr, se_nb1, se_nb2,
            add_ext_ptr, add_ext_nb1, add_ext_nb2);
    };
    auto dispatch_sx = [&](auto bits_tag, auto se_tag) {
        if (use_sx) {
            launch_dec(bits_tag, se_tag, std::integral_constant<bool, true>{});
        } else {
            launch_dec(bits_tag, se_tag, std::integral_constant<bool, false>{});
        }
    };
    auto dispatch_se = [&](auto bits_tag) {
        if (se_kind == NQF_SE_NONE) {
            dispatch_sx(bits_tag, std::integral_constant<int, NQF_SE_NONE>{});
        } else if (se_kind == NQF_SE_Q8_0) {
            dispatch_sx(bits_tag, std::integral_constant<int, NQF_SE_Q8_0>{});
        } else {
            dispatch_sx(bits_tag, std::integral_constant<int, NQF_SE_Q4_K>{});
        }
    };
    if (bits == 4) {
        dispatch_se(std::integral_constant<int, 4>{});
    } else if (bits == 2) {
        dispatch_se(std::integral_constant<int, 2>{});
    } else if (bits == 6) {
        dispatch_se(std::integral_constant<int, 6>{});
    } else {
        dispatch_se(std::integral_constant<int, 8>{});
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_op_flute_lut_mul_mat_id_down_w_res(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * flute_node,
        const ggml_tensor         * csr_node,
        const ggml_tensor         * bias_src,
        const ggml_tensor         * se_ids,
        const ggml_tensor         * se_weights,
        const ggml_tensor         * weights,
        const ggml_tensor         * hb,
        const ggml_tensor         * hs,
        const ggml_tensor         * res,
        const ggml_tensor         * rb,
        const ggml_tensor         * rs,
        ggml_tensor               * dst,
        const ggml_tensor         * add_ext) {
    if (!flute_node || !weights || !hb || !hs || !res || !rb || !rs || !dst ||
        !ggml_cuda_flute_lut_mul_mat_id_supported(flute_node)) {
        return false;
    }
    const ggml_tensor * packed  = flute_node->src[0];
    const ggml_tensor * scales  = flute_node->src[1];
    const ggml_tensor * vec_lut = flute_node->src[2];
    const ggml_tensor * x       = flute_node->src[3];
    const ggml_tensor * ids     = flute_node->src[4];
    const ggml_tensor * l1      = flute_node->src[5];
    const ggml_tensor * l2      = flute_node->src[6];

    int32_t op_p[3] = { 0, 0, 0 };
    memcpy(op_p, flute_node->op_params, sizeof(op_p));
    const int32_t bits       = op_p[0];
    const int32_t group_size = op_p[1];
    const int32_t rank       = op_p[2];
    const int32_t vals_per_word = nqf_flute_chunk_vals(bits);
    if (vals_per_word == 0 || group_size <= 0) {
        return false;
    }

    const int64_t d_in          = x->ne[0];
    const int64_t d_out         = flute_node->ne[0];
    const int64_t n_used        = flute_node->ne[1];
    const int64_t n_tok         = flute_node->ne[2];
    const int64_t n_x           = x->ne[1];
    const int64_t n_expert      = packed->ne[2];

    // Only use fast decode kernel for n_used == 1 and small decode/verify batches (n_tok <= 8);
    // larger prefill batches fall back to WMMA/GEMM + affine_res_blend.
    if (n_used != 1 || n_tok <= 0 || n_tok > 8 ||
        (d_in % vals_per_word) != 0 || (group_size % vals_per_word) != 0 || (d_in % group_size) != 0) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        dst->ne[0] != d_out || dst->ne[1] != n_tok || dst->ne[2] != 1 || dst->ne[3] != 1 ||
        weights->type != GGML_TYPE_F32 || !ggml_is_contiguous(weights) || ggml_nelements(weights) != n_tok ||
        res->type != GGML_TYPE_F32 || !ggml_is_contiguous(res) || !ggml_are_same_shape(res, dst) ||
        hb->type != GGML_TYPE_F32 || !ggml_is_contiguous(hb) || (hb->ne[0] != d_out && hb->ne[0] != 1) ||
        hs->type != GGML_TYPE_F32 || !ggml_is_contiguous(hs) || (hs->ne[0] != d_out && hs->ne[0] != 1) ||
        rb->type != GGML_TYPE_F32 || !ggml_is_contiguous(rb) || (rb->ne[0] != d_out && rb->ne[0] != 1) ||
        rs->type != GGML_TYPE_F32 || !ggml_is_contiguous(rs) || (rs->ne[0] != d_out && rs->ne[0] != 1) ||
        nqf_tensors_overlap(dst, x) || nqf_tensors_overlap(dst, ids) ||
        nqf_tensors_overlap(dst, weights) || nqf_tensors_overlap(dst, hb) ||
        nqf_tensors_overlap(dst, hs) || nqf_tensors_overlap(dst, rb) || nqf_tensors_overlap(dst, rs) ||
        (dst->data != res->data && nqf_tensors_overlap(dst, res))) {
        return false;
    }
    if ((((uintptr_t) packed->data) & 3) != 0 || (packed->nb[1] & 3) != 0 || (packed->nb[2] & 3) != 0) {
        return false;
    }

    const int32_t * csr_row_ptr = nullptr;
    const int32_t * csr_col_idx = nullptr;
    const char    * csr_val     = nullptr;
    bool            csr_val_f16 = false;
    if (csr_node != nullptr) {
        if (csr_node->op != GGML_OP_SPARSE_CSR_MUL_MAT_ID ||
            csr_node->src[3] != x || csr_node->src[4] != ids ||
            csr_node->ne[0] != d_out || csr_node->ne[1] != n_used || csr_node->ne[2] != n_tok ||
            csr_node->src[0]->type != GGML_TYPE_I32 || csr_node->src[1]->type != GGML_TYPE_I32 ||
            (csr_node->src[2]->type != GGML_TYPE_F16 && csr_node->src[2]->type != GGML_TYPE_F32) ||
            !ggml_is_contiguous(csr_node->src[0]) || !ggml_is_contiguous(csr_node->src[1]) || !ggml_is_contiguous(csr_node->src[2]) ||
            csr_node->src[0]->ne[0] != n_expert * d_out + 1) {
            return false;
        }
        csr_row_ptr = (const int32_t *) csr_node->src[0]->data;
        csr_col_idx = (const int32_t *) csr_node->src[1]->data;
        csr_val     = (const char *)    csr_node->src[2]->data;
        csr_val_f16 = (csr_node->src[2]->type == GGML_TYPE_F16);
    }

    const char * bias_ptr = nullptr;
    size_t       bias_nb1 = 0;
    if (bias_src != nullptr) {
        if (bias_src->type != GGML_TYPE_F32 || bias_src->nb[0] != sizeof(float) ||
            bias_src->ne[0] != d_out || bias_src->ne[1] != n_expert ||
            bias_src->ne[2] != 1 || bias_src->ne[3] != 1 ||
            nqf_tensors_overlap(dst, bias_src)) {
            return false;
        }
        bias_ptr = (const char *) bias_src->data;
        bias_nb1 = bias_src->nb[1];
    }

    const char * add_ext_ptr = nullptr;
    size_t       add_ext_nb1 = 0;
    size_t       add_ext_nb2 = 0;
    if (add_ext != nullptr) {
        if (add_ext->type != GGML_TYPE_F32 || add_ext->nb[0] != sizeof(float) ||
            add_ext->ne[0] != d_out || add_ext->ne[1] != n_used || add_ext->ne[2] != n_tok ||
            nqf_tensors_overlap(dst, add_ext)) {
            return false;
        }
        add_ext_ptr = (const char *) add_ext->data;
        add_ext_nb1 = add_ext->nb[1];
        add_ext_nb2 = add_ext->nb[2];
    }

    const int32_t * se_ids_ptr     = nullptr;
    int32_t         n_se           = 0;
    const char    * se_weights_ptr = nullptr;
    size_t          se_nb1         = 0;
    size_t          se_nb2         = 0;
    bool            se_is_q8_0     = false;
    if (se_ids != nullptr || se_weights != nullptr) {
        if (!se_ids || !se_weights ||
            se_ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(se_ids) ||
            se_ids->ne[1] != 1 || se_ids->ne[2] != 1 || se_ids->ne[3] != 1 ||
            se_ids->ne[0] <= 0 || se_ids->ne[0] > 16 ||
            (se_weights->type != GGML_TYPE_Q4_K && se_weights->type != GGML_TYPE_Q8_0) ||
            se_weights->ne[0] != d_in || se_weights->ne[1] != d_out ||
            se_weights->ne[2] != se_ids->ne[0] || se_weights->ne[3] != 1 ||
            (se_weights->type == GGML_TYPE_Q4_K && (d_in % QK_K)  != 0) ||
            (se_weights->type == GGML_TYPE_Q8_0 && (d_in % QK8_0) != 0) ||
            nqf_tensors_overlap(dst, se_ids) || nqf_tensors_overlap(dst, se_weights)) {
            return false;
        }
        se_ids_ptr     = (const int32_t *) se_ids->data;
        n_se           = (int32_t) se_ids->ne[0];
        se_weights_ptr = (const char *) se_weights->data;
        se_nb1         = se_weights->nb[1];
        se_nb2         = se_weights->nb[2];
        se_is_q8_0     = (se_weights->type == GGML_TYPE_Q8_0);
    }

    const size_t smpb        = ggml_cuda_info().devices[ctx.device].smpb;
    const bool   x_vec4_ok   = ((((uintptr_t) x->data) & 15) == 0) &&
                               ((x->nb[1] & 15) == 0) && ((x->nb[2] & 15) == 0);
    const size_t lut_bytes   = (size_t) nqf_flute_lut_floats(bits) * sizeof(float);
    const bool   prefer_nosx = (bits == 4 && d_in > 2048 && x_vec4_ok);
    const bool   use_sx      = !prefer_nosx && ((lut_bytes + (size_t) d_in * sizeof(float)) <= smpb);
    const size_t se_q8_shmem = (se_weights_ptr != nullptr && se_is_q8_0 && d_in <= 4096)
        ? ((size_t) (d_in >> 2) * sizeof(int) + (size_t) (d_in / QK8_0) * sizeof(float))
        : 0;
    const size_t shmem_dec   = std::max<size_t>(lut_bytes + (use_sx ? (size_t) d_in * sizeof(float) : 0), se_q8_shmem);
    if ((!use_sx && !x_vec4_ok) || (se_weights_ptr != nullptr && !x_vec4_ok) || shmem_dec > smpb) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<float> z_alloc(ctx.pool());
    float * d_Z = nullptr;
    if (rank > 0 && l1 != nullptr && l2 != nullptr) {
        d_Z = nqf_alloc_z_buf(ctx.device, stream, z_alloc, (size_t) n_tok * (size_t) rank);
        const dim3 grid_z((unsigned) n_tok, (unsigned) rank);
        nqf_svdquant_proj_l2_id_kernel<<<grid_z, 128u, 0, stream>>>(
            (const char *) x->data, (const char *) l2->data, (const char *) ids->data, d_Z,
            d_in, n_used, n_x, n_expert, rank,
            x->nb[1], x->nb[2], l2->nb[1], l2->nb[2], ids->nb[0], ids->nb[1],
            se_ids_ptr, n_se);
    }

    const int32_t words_per_group = group_size / vals_per_word;
    int32_t       wpg_shift       = -1;
    if (words_per_group > 0 && (words_per_group & (words_per_group - 1)) == 0) {
        wpg_shift = 0;
        while ((1 << wpg_shift) < words_per_group) {
            ++wpg_shift;
        }
    }

    constexpr int BLOCK_THREADS  = 128;
    constexpr int ROWS_PER_BLOCK = (BLOCK_THREADS / WARP_SIZE) * 2;
    const dim3    grid((unsigned) ((d_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) n_tok);
    const int     se_kind = (se_weights_ptr == nullptr) ? NQF_SE_NONE : (se_is_q8_0 ? NQF_SE_Q8_0 : NQF_SE_Q4_K);

    auto launch_dec = [&](auto bits_tag, auto se_tag, auto sx_tag) {
        constexpr int  BITS    = decltype(bits_tag)::value;
        constexpr int  SE_KIND = decltype(se_tag)::value;
        constexpr bool USE_SX  = decltype(sx_tag)::value;
        nqf_flute_id_fast_kernel<BITS, SE_KIND, USE_SX, true><<<grid, BLOCK_THREADS, shmem_dec, stream>>>(
            (const char *) packed->data, (const char *) scales->data, (const float *) vec_lut->data,
            (const char *) x->data, (const char *) ids->data,
            d_Z, l1 ? (const char *) l1->data : nullptr, (char *) dst->data,
            d_in, d_out, n_used, n_x, n_expert, group_size, wpg_shift, rank,
            packed->nb[1], packed->nb[2], scales->nb[1], scales->nb[2],
            x->nb[1], x->nb[2], ids->nb[0], ids->nb[1],
            l1 ? l1->nb[1] : 0, l1 ? l1->nb[2] : 0, 0, dst->nb[1],
            csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_ptr, bias_nb1,
            se_ids_ptr, n_se, se_weights_ptr, se_nb1, se_nb2,
            add_ext_ptr, add_ext_nb1, add_ext_nb2,
            (const float *) weights->data,
            (const float *) hb->data,
            (const float *) hs->data,
            (const char  *) res->data,
            res->nb[1],
            (const float *) rb->data,
            (const float *) rs->data,
            hb->ne[0], hs->ne[0], rb->ne[0], rs->ne[0]);
    };
    auto dispatch_sx = [&](auto bits_tag, auto se_tag) {
        if (use_sx) {
            launch_dec(bits_tag, se_tag, std::integral_constant<bool, true>{});
        } else {
            launch_dec(bits_tag, se_tag, std::integral_constant<bool, false>{});
        }
    };
    auto dispatch_se = [&](auto bits_tag) {
        if (se_kind == NQF_SE_NONE) {
            dispatch_sx(bits_tag, std::integral_constant<int, NQF_SE_NONE>{});
        } else if (se_kind == NQF_SE_Q8_0) {
            dispatch_sx(bits_tag, std::integral_constant<int, NQF_SE_Q8_0>{});
        } else {
            dispatch_sx(bits_tag, std::integral_constant<int, NQF_SE_Q4_K>{});
        }
    };
    if (bits == 4) {
        dispatch_se(std::integral_constant<int, 4>{});
    } else if (bits == 2) {
        dispatch_se(std::integral_constant<int, 2>{});
    } else if (bits == 6) {
        dispatch_se(std::integral_constant<int, 6>{});
    } else {
        dispatch_se(std::integral_constant<int, 8>{});
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_op_flute_lut_mul_mat_id_gate_up_swiglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * up_flute,
        const ggml_tensor         * up_csr,
        const ggml_tensor         * up_bias,
        const ggml_tensor         * up_se_ids,
        const ggml_tensor         * up_se_weights,
        const ggml_tensor         * gate_flute,
        const ggml_tensor         * gate_csr,
        const ggml_tensor         * gate_bias,
        const ggml_tensor         * gate_se_ids,
        const ggml_tensor         * gate_se_weights,
        ggml_tensor               * dst,
        const ggml_tensor         * up_add_ext,
        const ggml_tensor         * gate_add_ext) {
    if (!up_flute || !gate_flute || !dst ||
        !ggml_cuda_flute_lut_mul_mat_id_supported(up_flute) ||
        !ggml_cuda_flute_lut_mul_mat_id_supported(gate_flute)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float) ||
        dst->ne[0] != up_flute->ne[0] || dst->ne[1] != up_flute->ne[1] ||
        dst->ne[2] != up_flute->ne[2] || dst->ne[3] != 1 ||
        gate_flute->ne[0] != up_flute->ne[0] || gate_flute->ne[1] != up_flute->ne[1] ||
        gate_flute->ne[2] != up_flute->ne[2] || gate_flute->ne[3] != 1) {
        return false;
    }
    auto check_add = [&](const ggml_tensor * a, const char *& ptr, size_t & nb1, size_t & nb2) -> bool {
        ptr = nullptr; nb1 = 0; nb2 = 0;
        if (!a) return true;
        if (a->type != GGML_TYPE_F32 || a->nb[0] != sizeof(float) ||
            a->ne[0] != dst->ne[0] || a->ne[1] != dst->ne[1] ||
            a->ne[2] != dst->ne[2] || a->ne[3] != 1 ||
            nqf_tensors_overlap(dst, a)) {
            return false;
        }
        ptr = (const char *) a->data;
        nb1 = a->nb[1];
        nb2 = a->nb[2];
        return true;
    };
    const char * up_add_ptr = nullptr, * gt_add_ptr = nullptr;
    size_t       up_add_nb1 = 0, up_add_nb2 = 0, gt_add_nb1 = 0, gt_add_nb2 = 0;
    if (!check_add(up_add_ext, up_add_ptr, up_add_nb1, up_add_nb2) ||
        !check_add(gate_add_ext, gt_add_ptr, gt_add_nb1, gt_add_nb2)) {
        return false;
    }

    const ggml_tensor * up_p   = up_flute->src[0];
    const ggml_tensor * up_s   = up_flute->src[1];
    const ggml_tensor * up_lut = up_flute->src[2];
    const ggml_tensor * x      = up_flute->src[3];
    const ggml_tensor * ids    = up_flute->src[4];
    const ggml_tensor * up_l1  = up_flute->src[5];
    const ggml_tensor * up_l2  = up_flute->src[6];

    const ggml_tensor * gt_p   = gate_flute->src[0];
    const ggml_tensor * gt_s   = gate_flute->src[1];
    const ggml_tensor * gt_lut = gate_flute->src[2];
    const ggml_tensor * gt_l1  = gate_flute->src[5];
    const ggml_tensor * gt_l2  = gate_flute->src[6];
    if (gate_flute->src[3] != x || gate_flute->src[4] != ids) {
        return false;
    }
    if (nqf_tensors_overlap(dst, up_p) || nqf_tensors_overlap(dst, up_s) || nqf_tensors_overlap(dst, up_lut) ||
        nqf_tensors_overlap(dst, gt_p) || nqf_tensors_overlap(dst, gt_s) || nqf_tensors_overlap(dst, gt_lut) ||
        nqf_tensors_overlap(dst, x) || nqf_tensors_overlap(dst, ids) ||
        (up_l1 && nqf_tensors_overlap(dst, up_l1)) || (up_l2 && nqf_tensors_overlap(dst, up_l2)) ||
        (gt_l1 && nqf_tensors_overlap(dst, gt_l1)) || (gt_l2 && nqf_tensors_overlap(dst, gt_l2))) {
        return false;
    }

    int32_t up_params[3] = { 0, 0, 0 };
    int32_t gt_params[3] = { 0, 0, 0 };
    memcpy(up_params, up_flute->op_params, sizeof(up_params));
    memcpy(gt_params, gate_flute->op_params, sizeof(gt_params));
    if (up_params[0] != gt_params[0] || up_params[1] != gt_params[1]) {
        return false;
    }
    const int32_t bits       = up_params[0];
    const int32_t group_size = up_params[1];
    const int32_t up_rank    = up_params[2];
    const int32_t gt_rank    = gt_params[2];

    const int64_t d_in     = x->ne[0];
    const int64_t d_out    = dst->ne[0];
    const int64_t n_used   = dst->ne[1];
    const int64_t n_tok    = dst->ne[2];
    const int64_t n_x      = x->ne[1];
    const int64_t n_expert = up_p->ne[2];
    const int64_t n_pairs  = n_used * n_tok;
    if (gt_p->ne[2] != n_expert || d_out * n_pairs <= 0 || n_pairs > 65535) {
        return false;
    }

    // Large-batch prefill prefers FP16 dequant + BLAS GEMM per projection.
    const int  dev_cc       = ggml_cuda_info().devices[ctx.device].cc;
    const bool use_moe_gemm = (n_tok >= 8) && !ctx.in_graph_capture &&
                              fast_fp16_hardware_available(dev_cc) &&
                              (n_pairs >= n_expert * 2) && (n_expert <= 65535);
    if (use_moe_gemm) {
        return false;
    }

    const int32_t vals_per_word = nqf_flute_chunk_vals(bits);
    if (vals_per_word == 0 ||
        (d_in % vals_per_word) != 0 || (group_size % vals_per_word) != 0 ||
        (up_p->nb[1] & 3) != 0 || (up_p->nb[2] & 3) != 0 || ((((uintptr_t) up_p->data) & 3) != 0) ||
        (gt_p->nb[1] & 3) != 0 || (gt_p->nb[2] & 3) != 0 || ((((uintptr_t) gt_p->data) & 3) != 0)) {
        return false;
    }

    auto extract_csr = [&](const ggml_tensor * csr,
                           const int32_t *& rp, const int32_t *& ci, const char *& val, bool & f16) -> bool {
        rp = nullptr; ci = nullptr; val = nullptr; f16 = false;
        if (!csr) return true;
        if (csr->op != GGML_OP_SPARSE_CSR_MUL_MAT_ID ||
            csr->type != GGML_TYPE_F32 || csr->nb[0] != sizeof(float) ||
            csr->ne[0] != d_out || csr->ne[1] != n_used || csr->ne[2] != n_tok || csr->ne[3] != 1 ||
            csr->src[0]->type != GGML_TYPE_I32 || csr->src[1]->type != GGML_TYPE_I32 ||
            (csr->src[2]->type != GGML_TYPE_F16 && csr->src[2]->type != GGML_TYPE_F32) ||
            csr->src[3] != x || csr->src[4] != ids ||
            csr->src[0]->ne[0] != n_expert * d_out + 1 ||
            csr->src[1]->ne[0] != csr->src[2]->ne[0] ||
            !ggml_is_contiguous(csr->src[0]) || !ggml_is_contiguous(csr->src[1]) || !ggml_is_contiguous(csr->src[2]) ||
            nqf_tensors_overlap(dst, csr->src[0]) || nqf_tensors_overlap(dst, csr->src[1]) || nqf_tensors_overlap(dst, csr->src[2])) {
            return false;
        }
        rp  = (const int32_t *) csr->src[0]->data;
        ci  = (const int32_t *) csr->src[1]->data;
        val = (const char *)    csr->src[2]->data;
        f16 = (csr->src[2]->type == GGML_TYPE_F16);
        return true;
    };
    const int32_t * up_csr_rp, * up_csr_ci, * gt_csr_rp, * gt_csr_ci;
    const char    * up_csr_val, * gt_csr_val;
    bool            up_csr_f16, gt_csr_f16;
    if (!extract_csr(up_csr, up_csr_rp, up_csr_ci, up_csr_val, up_csr_f16) ||
        !extract_csr(gate_csr, gt_csr_rp, gt_csr_ci, gt_csr_val, gt_csr_f16)) {
        return false;
    }

    auto extract_bias = [&](const ggml_tensor * b, const char *& ptr, size_t & nb1) -> bool {
        ptr = nullptr; nb1 = 0;
        if (!b) return true;
        if (b->type != GGML_TYPE_F32 || b->nb[0] != sizeof(float) ||
            b->ne[0] != d_out || b->ne[1] != n_expert || b->ne[2] != 1 || b->ne[3] != 1 ||
            nqf_tensors_overlap(dst, b)) {
            return false;
        }
        ptr = (const char *) b->data;
        nb1 = b->nb[1];
        return true;
    };
    const char * up_b_ptr, * gt_b_ptr;
    size_t       up_b_nb1, gt_b_nb1;
    if (!extract_bias(up_bias, up_b_ptr, up_b_nb1) || !extract_bias(gate_bias, gt_b_ptr, gt_b_nb1)) {
        return false;
    }

    auto extract_se = [&](const ggml_tensor * ids_t, const ggml_tensor * w_t,
                          const int32_t *& ids_p, int32_t & n_se, const char *& w_p,
                          size_t & nb1, size_t & nb2, int & kind) -> bool {
        ids_p = nullptr; n_se = 0; w_p = nullptr; nb1 = 0; nb2 = 0; kind = NQF_SE_NONE;
        if (!ids_t && !w_t) return true;
        if (!ids_t || !w_t ||
            ids_t->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids_t) ||
            ids_t->ne[1] != 1 || ids_t->ne[2] != 1 || ids_t->ne[3] != 1 ||
            ids_t->ne[0] <= 0 || ids_t->ne[0] > 16 ||
            (w_t->type != GGML_TYPE_Q4_K && w_t->type != GGML_TYPE_Q8_0) ||
            w_t->ne[0] != d_in || w_t->ne[1] != d_out || w_t->ne[2] != ids_t->ne[0] || w_t->ne[3] != 1 ||
            (w_t->type == GGML_TYPE_Q4_K && (d_in % QK_K) != 0) ||
            (w_t->type == GGML_TYPE_Q8_0 && (d_in % QK8_0) != 0) ||
            nqf_tensors_overlap(dst, ids_t) || nqf_tensors_overlap(dst, w_t)) {
            return false;
        }
        ids_p = (const int32_t *) ids_t->data;
        n_se  = (int32_t) ids_t->ne[0];
        w_p   = (const char *) w_t->data;
        nb1   = w_t->nb[1];
        nb2   = w_t->nb[2];
        kind  = (w_t->type == GGML_TYPE_Q8_0) ? NQF_SE_Q8_0 : NQF_SE_Q4_K;
        return true;
    };
    const int32_t * up_se_ids_p, * gt_se_ids_p;
    int32_t         up_n_se, gt_n_se;
    const char    * up_se_w_p, * gt_se_w_p;
    size_t          up_se_nb1, up_se_nb2, gt_se_nb1, gt_se_nb2;
    int             up_se_kind, gt_se_kind;
    if (!extract_se(up_se_ids, up_se_weights, up_se_ids_p, up_n_se, up_se_w_p, up_se_nb1, up_se_nb2, up_se_kind) ||
        !extract_se(gate_se_ids, gate_se_weights, gt_se_ids_p, gt_n_se, gt_se_w_p, gt_se_nb1, gt_se_nb2, gt_se_kind)) {
        return false;
    }
    if (up_se_kind != NQF_SE_NONE && gt_se_kind != NQF_SE_NONE && up_se_kind != gt_se_kind) {
        return false;
    }
    const int se_kind = (up_se_kind != NQF_SE_NONE) ? up_se_kind : gt_se_kind;

    const size_t smpb        = ggml_cuda_info().devices[ctx.device].smpb;
    const size_t lut2_bytes  = 2u * (size_t) nqf_flute_lut_floats(bits) * sizeof(float);
    const bool   use_sx      = (lut2_bytes + (size_t) d_in * sizeof(float)) <= smpb;
    const bool   x_vec4_ok   = ((((uintptr_t) x->data) & 15) == 0) &&
                               ((x->nb[1] & 15) == 0) && ((x->nb[2] & 15) == 0);
    const size_t se_q8_shmem = (se_kind == NQF_SE_Q8_0 && d_in <= 4096)
        ? ((size_t) (d_in >> 2) * sizeof(int) + (size_t) (d_in / QK8_0) * sizeof(float))
        : 0;
    const size_t shmem_dec   = std::max<size_t>(lut2_bytes + (use_sx ? (size_t) d_in * sizeof(float) : 0), se_q8_shmem);
    if ((!use_sx && !x_vec4_ok) || (se_kind != NQF_SE_NONE && !x_vec4_ok) || shmem_dec > smpb) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<float> z_alloc(ctx.pool());
    float * d_Z_up = nullptr;
    float * d_Z_gt = nullptr;
    const bool has_up_svdq = (up_rank > 0 && up_l1 != nullptr && up_l2 != nullptr);
    const bool has_gt_svdq = (gt_rank > 0 && gt_l1 != nullptr && gt_l2 != nullptr);
    if (has_up_svdq && has_gt_svdq) {
        const size_t up_elems = (size_t) n_pairs * (size_t) up_rank;
        const size_t gt_elems = (size_t) n_pairs * (size_t) gt_rank;
        float * d_Z_both = nqf_alloc_z_buf(ctx.device, stream, z_alloc, up_elems + gt_elems);
        d_Z_up = d_Z_both;
        d_Z_gt = d_Z_both + up_elems;
        const dim3 grid_z((unsigned) n_pairs, (unsigned) (up_rank + gt_rank));
        nqf_svdquant_proj_l2_dual_id_kernel<<<grid_z, 128u, 0, stream>>>(
            (const char *) x->data, (const char *) up_l2->data, (const char *) gt_l2->data,
            (const char *) ids->data, d_Z_up, d_Z_gt,
            d_in, n_used, n_x, n_expert, up_rank, gt_rank,
            x->nb[1], x->nb[2], up_l2->nb[1], up_l2->nb[2], gt_l2->nb[1], gt_l2->nb[2],
            ids->nb[0], ids->nb[1], up_se_ids_p, up_n_se, gt_se_ids_p, gt_n_se);
    } else if (has_up_svdq) {
        d_Z_up = nqf_alloc_z_buf(ctx.device, stream, z_alloc, (size_t) n_pairs * (size_t) up_rank);
        const dim3 grid_z((unsigned) n_pairs, (unsigned) up_rank);
        nqf_svdquant_proj_l2_id_kernel<<<grid_z, 128u, 0, stream>>>(
            (const char *) x->data, (const char *) up_l2->data, (const char *) ids->data, d_Z_up,
            d_in, n_used, n_x, n_expert, up_rank,
            x->nb[1], x->nb[2], up_l2->nb[1], up_l2->nb[2], ids->nb[0], ids->nb[1],
            up_se_ids_p, up_n_se);
    } else if (has_gt_svdq) {
        d_Z_gt = nqf_alloc_z_buf(ctx.device, stream, z_alloc, (size_t) n_pairs * (size_t) gt_rank);
        const dim3 grid_z((unsigned) n_pairs, (unsigned) gt_rank);
        nqf_svdquant_proj_l2_id_kernel<<<grid_z, 128u, 0, stream>>>(
            (const char *) x->data, (const char *) gt_l2->data, (const char *) ids->data, d_Z_gt,
            d_in, n_used, n_x, n_expert, gt_rank,
            x->nb[1], x->nb[2], gt_l2->nb[1], gt_l2->nb[2], ids->nb[0], ids->nb[1],
            gt_se_ids_p, gt_n_se);
    }

    const int32_t words_per_group = group_size / vals_per_word;
    int32_t       wpg_shift       = -1;
    if (words_per_group > 0 && (words_per_group & (words_per_group - 1)) == 0) {
        wpg_shift = 0;
        while ((1 << wpg_shift) < words_per_group) {
            ++wpg_shift;
        }
    }

    constexpr int BLOCK_THREADS  = 128;
    constexpr int ROWS_PER_BLOCK = (BLOCK_THREADS / WARP_SIZE) * 2;
    const dim3    grid((unsigned) ((d_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) n_pairs);

    auto launch_gu = [&](auto bits_tag, auto se_tag, auto sx_tag) {
        constexpr int  BITS    = decltype(bits_tag)::value;
        constexpr int  SE_KIND = decltype(se_tag)::value;
        constexpr bool USE_SX  = decltype(sx_tag)::value;
        nqf_flute_id_gate_up_swiglu_kernel<BITS, SE_KIND, USE_SX><<<grid, BLOCK_THREADS, shmem_dec, stream>>>(
            (const char *) up_p->data, (const char *) up_s->data, (const float *) up_lut->data,
            d_Z_up, up_l1 ? (const char *) up_l1->data : nullptr,
            up_p->nb[1], up_p->nb[2], up_s->nb[1], up_s->nb[2],
            up_l1 ? up_l1->nb[1] : 0, up_l1 ? up_l1->nb[2] : 0,
            up_csr_rp, up_csr_ci, up_csr_val, up_csr_f16, up_b_ptr, up_b_nb1,
            up_se_ids_p, up_n_se, up_se_w_p, up_se_nb1, up_se_nb2,
            (const char *) gt_p->data, (const char *) gt_s->data, (const float *) gt_lut->data,
            d_Z_gt, gt_l1 ? (const char *) gt_l1->data : nullptr,
            gt_p->nb[1], gt_p->nb[2], gt_s->nb[1], gt_s->nb[2],
            gt_l1 ? gt_l1->nb[1] : 0, gt_l1 ? gt_l1->nb[2] : 0,
            gt_csr_rp, gt_csr_ci, gt_csr_val, gt_csr_f16, gt_b_ptr, gt_b_nb1,
            gt_se_ids_p, gt_n_se, gt_se_w_p, gt_se_nb1, gt_se_nb2,
            (const char *) x->data, (const char *) ids->data, (char *) dst->data,
            d_in, d_out, n_used, n_x, n_expert, group_size, wpg_shift, up_rank, gt_rank,
            x->nb[1], x->nb[2], ids->nb[0], ids->nb[1], dst->nb[1], dst->nb[2],
            up_add_ptr, up_add_nb1, up_add_nb2, gt_add_ptr, gt_add_nb1, gt_add_nb2);
    };
    auto dispatch_sx = [&](auto bits_tag, auto se_tag) {
        if (use_sx) launch_gu(bits_tag, se_tag, std::integral_constant<bool, true>{});
        else        launch_gu(bits_tag, se_tag, std::integral_constant<bool, false>{});
    };
    auto dispatch_se = [&](auto bits_tag) {
        if (se_kind == NQF_SE_NONE)      dispatch_sx(bits_tag, std::integral_constant<int, NQF_SE_NONE>{});
        else if (se_kind == NQF_SE_Q8_0) dispatch_sx(bits_tag, std::integral_constant<int, NQF_SE_Q8_0>{});
        else                             dispatch_sx(bits_tag, std::integral_constant<int, NQF_SE_Q4_K>{});
    };
    if (bits == 4)      dispatch_se(std::integral_constant<int, 4>{});
    else if (bits == 2) dispatch_se(std::integral_constant<int, 2>{});
    else if (bits == 6) dispatch_se(std::integral_constant<int, 6>{});
    else                dispatch_se(std::integral_constant<int, 8>{});
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void ggml_cuda_op_flute_lut_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_flute_lut_mul_mat_id_supported(dst));
    if (ggml_cuda_op_flute_lut_mul_mat_id_fused(ctx, dst, nullptr, nullptr, dst)) {
        return;
    }

    const ggml_tensor * packed  = dst->src[0];
    const ggml_tensor * scales  = dst->src[1];
    const ggml_tensor * vec_lut = dst->src[2];
    const ggml_tensor * x       = dst->src[3];
    const ggml_tensor * ids     = dst->src[4];
    const ggml_tensor * l1      = dst->src[5];
    const ggml_tensor * l2      = dst->src[6];

    int32_t params[3] = { 0, 0, 0 };
    memcpy(params, dst->op_params, sizeof(params));
    const int32_t bits       = params[0];
    const int32_t group_size = params[1];
    const int32_t rank       = params[2];

    const int64_t d_in        = x->ne[0];
    const int64_t d_out       = dst->ne[0];
    const int64_t n_used      = dst->ne[1];
    const int64_t n_tok       = dst->ne[2];
    const int64_t n_x         = x->ne[1];
    const int64_t n_expert    = packed->ne[2];
    const int64_t total_pairs = n_used * n_tok;
    const int64_t total_warps = d_out * total_pairs;
    if (total_warps <= 0) {
        return;
    }

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<float> z_alloc(ctx.pool());
    float * d_Z = nullptr;
    if (rank > 0 && l1 != nullptr && l2 != nullptr) {
        d_Z = nqf_alloc_z_buf(ctx.device, stream, z_alloc, (size_t) total_pairs * (size_t) rank);
        const dim3 grid_z((unsigned) total_pairs, (unsigned) rank);
        nqf_svdquant_proj_l2_id_kernel<<<grid_z, 128u, 0, stream>>>(
            (const char *) x->data, (const char *) l2->data, (const char *) ids->data, d_Z,
            d_in, n_used, n_x, n_expert, rank,
            x->nb[1], x->nb[2], l2->nb[1], l2->nb[2], ids->nb[0], ids->nb[1]);
    }

    constexpr int WARPS_PER_BLOCK = 4;
    const dim3    block(WARPS_PER_BLOCK * WARP_SIZE);
    const dim3    grid((unsigned) ((total_warps + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK));

    if (bits == 2) {
        nqf_flute_id_kernel<2><<<grid, block, 0, stream>>>(
            (const char *) packed->data, (const char *) scales->data, (const float *) vec_lut->data,
            (const char *) x->data, (const char *) ids->data,
            d_Z, l1 ? (const char *) l1->data : nullptr, (char *) dst->data,
            d_in, d_out, n_used, n_tok, n_x, n_expert, group_size, rank,
            packed->nb[1], packed->nb[2], scales->nb[1], scales->nb[2],
            x->nb[1], x->nb[2], ids->nb[0], ids->nb[1],
            l1 ? l1->nb[1] : 0, l1 ? l1->nb[2] : 0, dst->nb[1], dst->nb[2]);
    } else if (bits == 4) {
        nqf_flute_id_kernel<4><<<grid, block, 0, stream>>>(
            (const char *) packed->data, (const char *) scales->data, (const float *) vec_lut->data,
            (const char *) x->data, (const char *) ids->data,
            d_Z, l1 ? (const char *) l1->data : nullptr, (char *) dst->data,
            d_in, d_out, n_used, n_tok, n_x, n_expert, group_size, rank,
            packed->nb[1], packed->nb[2], scales->nb[1], scales->nb[2],
            x->nb[1], x->nb[2], ids->nb[0], ids->nb[1],
            l1 ? l1->nb[1] : 0, l1 ? l1->nb[2] : 0, dst->nb[1], dst->nb[2]);
    } else if (bits == 6) {
        nqf_flute_id_kernel<6><<<grid, block, 0, stream>>>(
            (const char *) packed->data, (const char *) scales->data, (const float *) vec_lut->data,
            (const char *) x->data, (const char *) ids->data,
            d_Z, l1 ? (const char *) l1->data : nullptr, (char *) dst->data,
            d_in, d_out, n_used, n_tok, n_x, n_expert, group_size, rank,
            packed->nb[1], packed->nb[2], scales->nb[1], scales->nb[2],
            x->nb[1], x->nb[2], ids->nb[0], ids->nb[1],
            l1 ? l1->nb[1] : 0, l1 ? l1->nb[2] : 0, dst->nb[1], dst->nb[2]);
    } else {
        nqf_flute_id_kernel<8><<<grid, block, 0, stream>>>(
            (const char *) packed->data, (const char *) scales->data, (const float *) vec_lut->data,
            (const char *) x->data, (const char *) ids->data,
            d_Z, l1 ? (const char *) l1->data : nullptr, (char *) dst->data,
            d_in, d_out, n_used, n_tok, n_x, n_expert, group_size, rank,
            packed->nb[1], packed->nb[2], scales->nb[1], scales->nb[2],
            x->nb[1], x->nb[2], ids->nb[0], ids->nb[1],
            l1 ? l1->nb[1] : 0, l1 ? l1->nb[2] : 0, dst->nb[1], dst->nb[2]);
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_qtip_mul_mat_supported(const ggml_tensor * op) {
    int32_t params[4] = { 0, 0, 0, 0 };
    memcpy(params, op->op_params, sizeof(params));
    const int32_t d_in = params[0], L = params[1], R = params[2], group_size = params[3];
    const ggml_tensor * packed_bits = op->src[0];
    const ggml_tensor * scales      = op->src[1];
    const ggml_tensor * init_states = op->src[2];
    const ggml_tensor * codebook    = op->src[3];
    const ggml_tensor * x           = op->src[4];
    if (!(packed_bits && scales && init_states && codebook && x &&
          d_in > 0 && R >= 1 && R <= 8 && L >= R && L <= 12 &&
          group_size > 0 && (d_in % group_size) == 0)) {
        return false;
    }
    const int64_t row_bytes = ((int64_t) d_in * R + 7) / 8;
    const int64_t n_groups  = (int64_t) d_in / group_size;
    const int64_t cb_size   = (int64_t) 1 << L;
    const size_t  shmem     = (size_t) cb_size * sizeof(float);
    if (shmem > ggml_cuda_info().devices[ggml_cuda_get_device()].smpb) {
        return false;
    }
    return op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float) &&
           op->ne[0] > 0 && op->ne[2] == 1 && op->ne[3] == 1 &&
           packed_bits->type == GGML_TYPE_I8 && packed_bits->ne[0] == row_bytes && packed_bits->ne[1] == op->ne[0] && packed_bits->ne[2] == 1 && packed_bits->ne[3] == 1 &&
           scales->type == GGML_TYPE_F16 && scales->ne[0] == n_groups && scales->ne[1] == op->ne[0] && scales->ne[2] == 1 && scales->ne[3] == 1 &&
           init_states->type == GGML_TYPE_I16 && init_states->ne[0] == n_groups && init_states->ne[1] == op->ne[0] && init_states->ne[2] == 1 && init_states->ne[3] == 1 &&
           codebook->type == GGML_TYPE_F32 && codebook->ne[0] == cb_size && codebook->ne[1] == 1 && codebook->ne[2] == 1 && codebook->ne[3] == 1 &&
           x->type == GGML_TYPE_F32 && x->ne[0] == d_in && x->ne[1] == op->ne[1] && x->ne[2] == 1 && x->ne[3] == 1 && x->nb[0] == sizeof(float) &&
           ggml_is_contiguous_rows(packed_bits) && ggml_is_contiguous_rows(scales) && ggml_is_contiguous_rows(init_states) && ggml_is_contiguous(codebook);
}

void ggml_cuda_op_qtip_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_qtip_mul_mat_supported(dst));
    const ggml_tensor * packed_bits = dst->src[0];
    const ggml_tensor * scales      = dst->src[1];
    const ggml_tensor * init_states = dst->src[2];
    const ggml_tensor * codebook    = dst->src[3];
    const ggml_tensor * x           = dst->src[4];

    int32_t params[4] = { 0, 0, 0, 0 };
    memcpy(params, dst->op_params, sizeof(params));
    const int32_t d_in       = params[0];
    const int32_t L          = params[1];
    const int32_t R          = params[2];
    const int32_t group_size = params[3];

    const int64_t d_out       = dst->ne[0];
    const int64_t n_tok       = dst->ne[1];
    const int64_t total_warps = d_out * n_tok;
    if (total_warps <= 0) {
        return;
    }

    const int64_t n_groups    = d_in / group_size;
    const size_t  shmem_cb    = ((size_t) 1u << (unsigned) L) * sizeof(float);
    const size_t  shmem_r2    = shmem_cb + (size_t) d_in * sizeof(float);
    const int     dev_cc      = ggml_cuda_info().devices[ctx.device].cc;

    // Batched / GEMM prefill path for 2D QTIP: dequantize W -> FP16 once and run Tensor Core GEMM
    // via hipBLASLt/cuBLASLt (or cublasGemmEx fallback). Works across all CUDA & ROCm GPUs.
    const bool can_gemm_2d = (n_tok >= 8) && (n_tok <= 65535) && !ctx.in_graph_capture &&
                             fast_fp16_hardware_available(dev_cc) &&
                             (dst->nb[1] == (size_t) d_out * sizeof(float)) &&
                             ((size_t) d_out * (size_t) d_in * sizeof(half) <= (256ULL << 20));
    if (can_gemm_2d) {
        cudaStream_t stream = ctx.stream();
        ggml_cuda_pool_alloc<half> w_f16(ctx.pool(), (size_t) d_out * (size_t) d_in);
        ggml_cuda_pool_alloc<half> x_f16(ctx.pool(), (size_t) n_tok * (size_t) d_in);

        const bool deq_r2_ok = (R == 2) && ((group_size & 15) == 0) && ((d_in & 15) == 0) &&
                               ((packed_bits->nb[1] & 3) == 0) && ((((uintptr_t) packed_bits->data) & 3) == 0);
        const bool deq_r4_ok = (R == 4) && (L <= 12) && ((group_size & 7) == 0) && ((d_in & 7) == 0) &&
                               ((packed_bits->nb[1] & 3) == 0) && ((((uintptr_t) packed_bits->data) & 3) == 0);
        const bool deq_r6_ok = (R == 6) && (L <= 12) && ((group_size & 15) == 0) && ((d_in & 15) == 0) &&
                               ((packed_bits->nb[1] & 3) == 0) && ((((uintptr_t) packed_bits->data) & 3) == 0);
        const bool deq_r8_ok = (R == 8) && (L <= 12) && ((group_size & 3) == 0) && ((d_in & 3) == 0) &&
                               ((packed_bits->nb[1] & 3) == 0) && ((((uintptr_t) packed_bits->data) & 3) == 0);
        if (deq_r2_ok) {
            const dim3 grid_deq((unsigned) ((d_out + 3) / 4), 1u);
            nqf_qtip_dequant_r2_f16_kernel<<<grid_deq, 128u, shmem_cb, stream>>>(
                (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                (const float *) codebook->data, w_f16.get(),
                d_in, d_out, L, group_size,
                packed_bits->nb[1], 0, scales->nb[1], 0, init_states->nb[1], 0, nullptr);
        } else if (deq_r4_ok) {
            const dim3 grid_deq((unsigned) ((d_out + 3) / 4), 1u);
            nqf_qtip_dequant_r4_f16_kernel<<<grid_deq, 128u, shmem_cb, stream>>>(
                (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                (const float *) codebook->data, w_f16.get(),
                d_in, d_out, L, group_size,
                packed_bits->nb[1], 0, scales->nb[1], 0, init_states->nb[1], 0, nullptr);
        } else if (deq_r6_ok) {
            const dim3 grid_deq((unsigned) ((d_out + 3) / 4), 1u);
            nqf_qtip_dequant_r68_f16_kernel<6><<<grid_deq, 128u, shmem_cb, stream>>>(
                (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                (const float *) codebook->data, w_f16.get(),
                d_in, d_out, L, group_size,
                packed_bits->nb[1], 0, scales->nb[1], 0, init_states->nb[1], 0, nullptr);
        } else if (deq_r8_ok) {
            const dim3 grid_deq((unsigned) ((d_out + 3) / 4), 1u);
            nqf_qtip_dequant_r68_f16_kernel<8><<<grid_deq, 128u, shmem_cb, stream>>>(
                (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                (const float *) codebook->data, w_f16.get(),
                d_in, d_out, L, group_size,
                packed_bits->nb[1], 0, scales->nb[1], 0, init_states->nb[1], 0, nullptr);
        } else {
            const int64_t total_g = d_out * n_groups;
            const dim3    grid_deq((unsigned) ((total_g + 255) / 256));
            nqf_qtip_dequant_general_f16_kernel<<<grid_deq, 256u, shmem_cb, stream>>>(
                (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                (const float *) codebook->data, w_f16.get(),
                d_in, d_out, L, R, group_size,
                packed_bits->nb[1], scales->nb[1], init_states->nb[1]);
        }

        const int64_t x_items = ((d_in & 3) == 0) ? (d_in >> 2) : d_in;
        const dim3    grid_x((unsigned) std::min<int64_t>((x_items + 255) / 256, 65535), (unsigned) n_tok);
        nqf_f32_to_f16_2d_kernel<<<grid_x, 256u, 0, stream>>>(
            (const char *) x->data, x_f16.get(), d_in, n_tok, x->nb[1]);

        nqf_gemm_f16_f32(ctx, stream, w_f16.get(), x_f16.get(), (float *) dst->data,
                         d_out, n_tok, d_in, d_out);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int     dev_id      = ctx.device;
    const size_t  smpb        = ggml_cuda_info().devices[dev_id].smpb;
    const size_t  smpbo       = ggml_cuda_info().devices[dev_id].smpbo;
    const bool    can_r2      = (R == 2) && ((group_size & 15) == 0) && ((d_in & 15) == 0) &&
                                ((packed_bits->nb[1] & 3) == 0) &&
                                ((((uintptr_t) packed_bits->data) & 3) == 0) &&
                                (n_tok <= 65535) &&
                                (shmem_r2 <= smpbo);

    if (can_r2) {
        constexpr int BLOCK_THREADS = 128;
        if (n_groups <= 16) {
            constexpr int SUB_WARP       = 16;
            constexpr int ROWS_PER_BLOCK = BLOCK_THREADS / SUB_WARP;
            const dim3    grid((unsigned) ((d_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) n_tok);
            NQF_SET_SHMEM_OPTIN(nqf_qtip_mul_mat_r2_kernel<SUB_WARP>, dev_id, shmem_r2, smpb);
            nqf_qtip_mul_mat_r2_kernel<SUB_WARP><<<grid, BLOCK_THREADS, shmem_r2, ctx.stream()>>>(
                (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                (const float *) codebook->data, (const char *) x->data, (char *) dst->data,
                d_in, d_out, L, group_size,
                packed_bits->nb[1], scales->nb[1], init_states->nb[1], x->nb[1], dst->nb[1]);
        } else {
            constexpr int SUB_WARP       = WARP_SIZE;
            constexpr int ROWS_PER_BLOCK = BLOCK_THREADS / SUB_WARP;
            const dim3    grid((unsigned) ((d_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) n_tok);
            NQF_SET_SHMEM_OPTIN(nqf_qtip_mul_mat_r2_kernel<SUB_WARP>, dev_id, shmem_r2, smpb);
            nqf_qtip_mul_mat_r2_kernel<SUB_WARP><<<grid, BLOCK_THREADS, shmem_r2, ctx.stream()>>>(
                (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                (const float *) codebook->data, (const char *) x->data, (char *) dst->data,
                d_in, d_out, L, group_size,
                packed_bits->nb[1], scales->nb[1], init_states->nb[1], x->nb[1], dst->nb[1]);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const bool    can_r4      = (R == 4) && (L <= 12) && ((group_size & 7) == 0) && ((d_in & 7) == 0) &&
                                ((packed_bits->nb[1] & 3) == 0) &&
                                ((((uintptr_t) packed_bits->data) & 3) == 0) &&
                                (n_tok <= 65535) &&
                                (shmem_r2 <= smpbo);

    if (can_r4) {
        constexpr int BLOCK_THREADS   = 128;
        const int32_t words_per_group = group_size >> 3;
        const int64_t total_words     = (int64_t) d_in >> 3;
        const bool    use_sw32        = (n_groups > 16) || ((total_words >= 64) && ((words_per_group & 1) == 0));
        const int     sub_warp        = use_sw32 ? WARP_SIZE : 16;
        int32_t       slices_shift    = 0;
        if (n_groups < sub_warp) {
            while ((n_groups << (slices_shift + 1)) <= sub_warp &&
                   (words_per_group % (1 << (slices_shift + 1))) == 0) {
                ++slices_shift;
            }
        }
        if (!use_sw32) {
            constexpr int SUB_WARP       = 16;
            constexpr int ROWS_PER_BLOCK = BLOCK_THREADS / SUB_WARP;
            const dim3    grid((unsigned) ((d_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) n_tok);
            NQF_SET_SHMEM_OPTIN(nqf_qtip_mul_mat_r4_kernel<SUB_WARP>, dev_id, shmem_r2, smpb);
            nqf_qtip_mul_mat_r4_kernel<SUB_WARP><<<grid, BLOCK_THREADS, shmem_r2, ctx.stream()>>>(
                (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                (const float *) codebook->data, (const char *) x->data, (char *) dst->data,
                d_in, d_out, L, group_size, slices_shift,
                packed_bits->nb[1], scales->nb[1], init_states->nb[1], x->nb[1], dst->nb[1]);
        } else {
            constexpr int SUB_WARP       = WARP_SIZE;
            constexpr int ROWS_PER_BLOCK = BLOCK_THREADS / SUB_WARP;
            const dim3    grid((unsigned) ((d_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) n_tok);
            NQF_SET_SHMEM_OPTIN(nqf_qtip_mul_mat_r4_kernel<SUB_WARP>, dev_id, shmem_r2, smpb);
            nqf_qtip_mul_mat_r4_kernel<SUB_WARP><<<grid, BLOCK_THREADS, shmem_r2, ctx.stream()>>>(
                (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                (const float *) codebook->data, (const char *) x->data, (char *) dst->data,
                d_in, d_out, L, group_size, slices_shift,
                packed_bits->nb[1], scales->nb[1], init_states->nb[1], x->nb[1], dst->nb[1]);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const bool    can_r6      = (R == 6) && (L <= 12) && ((group_size & 15) == 0) && ((d_in & 15) == 0) &&
                                ((packed_bits->nb[1] & 3) == 0) &&
                                ((((uintptr_t) packed_bits->data) & 3) == 0) &&
                                (n_tok <= 65535) &&
                                (shmem_r2 <= smpbo);
    const bool    can_r8      = (R == 8) && (L <= 12) && ((group_size & 3) == 0) && ((d_in & 3) == 0) &&
                                ((packed_bits->nb[1] & 3) == 0) &&
                                ((((uintptr_t) packed_bits->data) & 3) == 0) &&
                                (n_tok <= 65535) &&
                                (shmem_r2 <= smpbo);

    if (can_r6 || can_r8) {
        constexpr int BLOCK_THREADS    = 128;
        const int     chunk_shift      = can_r6 ? 4 : 2;
        const int32_t chunks_per_group = group_size >> chunk_shift;
        const int64_t total_chunks     = (int64_t) d_in >> chunk_shift;
        const bool    use_sw32         = (n_groups > 16) || ((total_chunks >= 64) && ((chunks_per_group & 1) == 0));
        const int     sub_warp         = use_sw32 ? WARP_SIZE : 16;
        int32_t       slices_shift     = 0;
        if (n_groups < sub_warp) {
            while ((n_groups << (slices_shift + 1)) <= sub_warp &&
                   (chunks_per_group % (1 << (slices_shift + 1))) == 0) {
                ++slices_shift;
            }
        }
        auto launch_r68 = [&](auto r_tag, auto sw_tag) {
            constexpr int R_VAL          = decltype(r_tag)::value;
            constexpr int SUB_WARP       = decltype(sw_tag)::value;
            constexpr int ROWS_PER_BLOCK = BLOCK_THREADS / SUB_WARP;
            const dim3    grid((unsigned) ((d_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) n_tok);
            NQF_SET_SHMEM_OPTIN((nqf_qtip_mul_mat_r68_kernel<R_VAL, SUB_WARP>), dev_id, shmem_r2, smpb);
            nqf_qtip_mul_mat_r68_kernel<R_VAL, SUB_WARP><<<grid, BLOCK_THREADS, shmem_r2, ctx.stream()>>>(
                (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                (const float *) codebook->data, (const char *) x->data, (char *) dst->data,
                d_in, d_out, L, group_size, slices_shift,
                packed_bits->nb[1], scales->nb[1], init_states->nb[1], x->nb[1], dst->nb[1]);
        };
        if (can_r6) {
            if (!use_sw32) launch_r68(std::integral_constant<int, 6>{}, std::integral_constant<int, 16>{});
            else           launch_r68(std::integral_constant<int, 6>{}, std::integral_constant<int, WARP_SIZE>{});
        } else {
            if (!use_sw32) launch_r68(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{});
            else           launch_r68(std::integral_constant<int, 8>{}, std::integral_constant<int, WARP_SIZE>{});
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    constexpr int WARPS_PER_BLOCK = 4;
    const dim3    block(WARPS_PER_BLOCK * WARP_SIZE);
    const dim3    grid((unsigned) ((total_warps + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK));
    const size_t  shmem = shmem_cb;

    nqf_qtip_mul_mat_kernel<<<grid, block, shmem, ctx.stream()>>>(
        (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
        (const float *) codebook->data, (const char *) x->data, (char *) dst->data,
        d_in, d_out, n_tok, L, R, group_size,
        packed_bits->nb[1], scales->nb[1], init_states->nb[1], x->nb[1], dst->nb[1]);
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_qtip_mul_mat_id_supported(const ggml_tensor * op) {
    int32_t params[4] = { 0, 0, 0, 0 };
    memcpy(params, op->op_params, sizeof(params));
    const int32_t d_in = params[0], L = params[1], R = params[2], group_size = params[3];
    const ggml_tensor * packed_bits = op->src[0];
    const ggml_tensor * scales      = op->src[1];
    const ggml_tensor * init_states = op->src[2];
    const ggml_tensor * codebook    = op->src[3];
    const ggml_tensor * x           = op->src[4];
    const ggml_tensor * ids         = op->src[5];
    if (!(packed_bits && scales && init_states && codebook && x && ids &&
          d_in > 0 && R >= 1 && R <= 8 && L >= R && L <= 12 &&
          group_size > 0 && (d_in % group_size) == 0)) {
        return false;
    }
    const int64_t row_bytes = ((int64_t) d_in * R + 7) / 8;
    const int64_t n_groups  = (int64_t) d_in / group_size;
    const int64_t cb_size   = (int64_t) 1 << L;
    const size_t  shmem     = (size_t) cb_size * sizeof(float);
    if (shmem > ggml_cuda_info().devices[ggml_cuda_get_device()].smpb) {
        return false;
    }
    return op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float) &&
           op->ne[0] > 0 && op->ne[3] == 1 &&
           packed_bits->type == GGML_TYPE_I8 && packed_bits->ne[0] == row_bytes && packed_bits->ne[1] == op->ne[0] && packed_bits->ne[2] > 0 && packed_bits->ne[3] == 1 &&
           scales->type == GGML_TYPE_F16 && scales->ne[0] == n_groups && scales->ne[1] == op->ne[0] && scales->ne[2] == packed_bits->ne[2] && scales->ne[3] == 1 &&
           init_states->type == GGML_TYPE_I16 && init_states->ne[0] == n_groups && init_states->ne[1] == op->ne[0] && init_states->ne[2] == packed_bits->ne[2] && init_states->ne[3] == 1 &&
           codebook->type == GGML_TYPE_F32 && codebook->ne[0] == cb_size && codebook->ne[1] == 1 && codebook->ne[2] == 1 && codebook->ne[3] == 1 &&
           x->type == GGML_TYPE_F32 && x->ne[0] == d_in && x->ne[1] > 0 && x->ne[2] == op->ne[2] && x->ne[3] == 1 && x->nb[0] == sizeof(float) &&
           ids->type == GGML_TYPE_I32 && ids->ne[0] == op->ne[1] && ids->ne[1] == op->ne[2] && ids->ne[2] == 1 && ids->ne[3] == 1 && ids->ne[0] % x->ne[1] == 0 &&
           ggml_is_contiguous_rows(packed_bits) && ggml_is_contiguous_rows(scales) && ggml_is_contiguous_rows(init_states) && ggml_is_contiguous(codebook);
}

bool ggml_cuda_op_qtip_mul_mat_id_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * qtip_node,
        const ggml_tensor         * csr_node,
        const ggml_tensor         * bias_src,
        ggml_tensor               * dst,
        const ggml_tensor         * se_ids,
        const ggml_tensor         * se_weights) {
    if (!qtip_node || !dst || !ggml_cuda_qtip_mul_mat_id_supported(qtip_node)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float) ||
        dst->ne[0] != qtip_node->ne[0] || dst->ne[1] != qtip_node->ne[1] ||
        dst->ne[2] != qtip_node->ne[2] || dst->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * packed_bits = qtip_node->src[0];
    const ggml_tensor * scales      = qtip_node->src[1];
    const ggml_tensor * init_states = qtip_node->src[2];
    const ggml_tensor * codebook    = qtip_node->src[3];
    const ggml_tensor * x           = qtip_node->src[4];
    const ggml_tensor * ids         = qtip_node->src[5];
    if (nqf_tensors_overlap(dst, x) || nqf_tensors_overlap(dst, ids)) {
        return false;
    }

    int32_t params[4] = { 0, 0, 0, 0 };
    memcpy(params, qtip_node->op_params, sizeof(params));
    const int32_t d_in       = params[0];
    const int32_t L          = params[1];
    const int32_t R          = params[2];
    const int32_t group_size = params[3];

    const int64_t d_out    = dst->ne[0];
    const int64_t n_used   = dst->ne[1];
    const int64_t n_tok    = dst->ne[2];
    const int64_t n_x      = x->ne[1];
    const int64_t n_expert = packed_bits->ne[2];
    const int64_t n_groups = d_in / group_size;
    const int64_t n_pairs  = n_used * n_tok;

    if (d_out * n_pairs <= 0) {
        return true;
    }

    const size_t smpb     = ggml_cuda_info().devices[ctx.device].smpb;
    const size_t smpbo    = ggml_cuda_info().devices[ctx.device].smpbo;
    const size_t shmem_cb = ((size_t) 1u << (unsigned) L) * sizeof(float);
    const size_t shmem_r2 = shmem_cb + (size_t) d_in * sizeof(float);
    const bool   can_r2   = (R == 2) && ((group_size & 15) == 0) && ((d_in & 15) == 0) &&
                            ((packed_bits->nb[1] & 3) == 0) && ((packed_bits->nb[2] & 3) == 0) &&
                            ((((uintptr_t) packed_bits->data) & 3) == 0) &&
                            (n_pairs <= 65535) &&
                            (shmem_r2 <= smpbo);
    const bool   can_r4   = (R == 4) && (L <= 12) && ((group_size & 7) == 0) && ((d_in & 7) == 0) &&
                            ((packed_bits->nb[1] & 3) == 0) && ((packed_bits->nb[2] & 3) == 0) &&
                            ((((uintptr_t) packed_bits->data) & 3) == 0) &&
                            (n_pairs <= 65535) &&
                            (shmem_cb <= smpb);
    const bool   can_r6   = (R == 6) && (L <= 12) && ((group_size & 15) == 0) && ((d_in & 15) == 0) &&
                            ((packed_bits->nb[1] & 3) == 0) && ((packed_bits->nb[2] & 3) == 0) &&
                            ((((uintptr_t) packed_bits->data) & 3) == 0) &&
                            (n_pairs <= 65535) &&
                            (shmem_cb <= smpb);
    const bool   can_r8   = (R == 8) && (L <= 12) && ((group_size & 3) == 0) && ((d_in & 3) == 0) &&
                            ((packed_bits->nb[1] & 3) == 0) && ((packed_bits->nb[2] & 3) == 0) &&
                            ((((uintptr_t) packed_bits->data) & 3) == 0) &&
                            (n_pairs <= 65535) &&
                            (shmem_cb <= smpb);
    if (!can_r2 && !can_r4 && !can_r6 && !can_r8) {
        return false;
    }

    const int32_t * csr_row_ptr = nullptr;
    const int32_t * csr_col_idx = nullptr;
    const char    * csr_val     = nullptr;
    bool            csr_val_f16 = false;
    if (csr_node != nullptr) {
        if (csr_node->op != GGML_OP_SPARSE_CSR_MUL_MAT_ID ||
            csr_node->type != GGML_TYPE_F32 || csr_node->nb[0] != sizeof(float) ||
            csr_node->ne[0] != d_out || csr_node->ne[1] != n_used || csr_node->ne[2] != n_tok || csr_node->ne[3] != 1 ||
            csr_node->src[0]->type != GGML_TYPE_I32 || csr_node->src[1]->type != GGML_TYPE_I32 ||
            (csr_node->src[2]->type != GGML_TYPE_F16 && csr_node->src[2]->type != GGML_TYPE_F32) ||
            csr_node->src[3] != x || csr_node->src[4] != ids ||
            csr_node->src[0]->ne[0] != n_expert * d_out + 1 ||
            csr_node->src[1]->ne[0] != csr_node->src[2]->ne[0] ||
            !ggml_is_contiguous(csr_node->src[0]) || !ggml_is_contiguous(csr_node->src[1]) ||
            !ggml_is_contiguous(csr_node->src[2])) {
            return false;
        }
        csr_row_ptr = (const int32_t *) csr_node->src[0]->data;
        csr_col_idx = (const int32_t *) csr_node->src[1]->data;
        csr_val     = (const char    *) csr_node->src[2]->data;
        csr_val_f16 = (csr_node->src[2]->type == GGML_TYPE_F16);
    }

    const char * bias_ptr = nullptr;
    size_t       bias_nb1 = 0;
    if (bias_src != nullptr) {
        if (bias_src->type != GGML_TYPE_F32 || bias_src->nb[0] != sizeof(float) ||
            bias_src->ne[0] != d_out || bias_src->ne[1] != n_expert ||
            bias_src->ne[2] != 1 || bias_src->ne[3] != 1) {
            return false;
        }
        bias_ptr = (const char *) bias_src->data;
        bias_nb1 = bias_src->nb[1];
    }

    const int32_t * se_ids_ptr     = nullptr;
    int32_t         n_se           = 0;
    const char    * se_weights_ptr = nullptr;
    size_t          se_nb1         = 0;
    size_t          se_nb2         = 0;
    bool            se_is_q8_0     = false;
    if (se_ids != nullptr || se_weights != nullptr) {
        if (!se_ids || !se_weights ||
            se_ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(se_ids) ||
            se_ids->ne[1] != 1 || se_ids->ne[2] != 1 || se_ids->ne[3] != 1 ||
            se_ids->ne[0] <= 0 || se_ids->ne[0] > 16 ||
            (se_weights->type != GGML_TYPE_Q4_K && se_weights->type != GGML_TYPE_Q8_0) ||
            se_weights->ne[0] != d_in || se_weights->ne[1] != d_out ||
            se_weights->ne[2] != se_ids->ne[0] || se_weights->ne[3] != 1 ||
            (se_weights->type == GGML_TYPE_Q4_K && (d_in % QK_K)  != 0) ||
            (se_weights->type == GGML_TYPE_Q8_0 && (d_in % QK8_0) != 0)) {
            return false;
        }
        se_ids_ptr     = (const int32_t *) se_ids->data;
        n_se           = (int32_t) se_ids->ne[0];
        se_weights_ptr = (const char *) se_weights->data;
        se_nb1         = se_weights->nb[1];
        se_nb2         = se_weights->nb[2];
        se_is_q8_0     = (se_weights->type == GGML_TYPE_Q8_0);
    }

    if (can_r6 || can_r8) {
        const int dev_cc = ggml_cuda_info().devices[ctx.device].cc;
        const bool use_moe_gemm_r68 = (n_tok >= 8) && !ctx.in_graph_capture &&
                                      fast_fp16_hardware_available(dev_cc) &&
                                      (n_pairs >= n_expert * 2) &&
                                      (n_expert <= 65535);
        if (use_moe_gemm_r68) {
            if (se_weights_ptr != nullptr) {
                return false;
            }
            cudaStream_t stream = ctx.stream();
            const size_t n_ints = (size_t) (2 * n_expert + 2) + (size_t) (4 * n_pairs);
            ggml_cuda_pool_alloc<int32_t> ws_alloc(ctx.pool(), n_ints);
            int32_t *    ws              = ws_alloc.get();
            int32_t *    d_offsets       = ws;
            int32_t *    d_cursor        = d_offsets + (n_expert + 1);
            int32_t *    d_invalid_count = d_cursor  + n_expert;
            int32_t *    d_sorted_s      = d_invalid_count + 1;
            int32_t *    d_sorted_t      = d_sorted_s + n_pairs;
            int32_t *    d_invalid_s     = d_sorted_t + n_pairs;
            int32_t *    d_invalid_t     = d_invalid_s + n_pairs;

            nqf_qtip_group_pairs_kernel<<<1, 256, 0, stream>>>(
                (const char *) ids->data, n_used, n_tok, n_expert,
                ids->nb[0], ids->nb[1],
                d_offsets, d_cursor, d_invalid_count,
                d_sorted_s, d_sorted_t, d_invalid_s, d_invalid_t);

            std::vector<int32_t> h_offsets((size_t) n_expert + 1);
            CUDA_CHECK(cudaMemcpyAsync(h_offsets.data(), d_offsets, ((size_t) n_expert + 1) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            const int64_t n_valid_pairs = (int64_t) h_offsets[(size_t) n_expert];
            ggml_cuda_pool_alloc<half>  x_sorted_f16(ctx.pool(), (size_t) std::max<int64_t>(1, n_valid_pairs) * (size_t) d_in);
            ggml_cuda_pool_alloc<float> y_sorted_f32(ctx.pool(), (size_t) std::max<int64_t>(1, n_valid_pairs) * (size_t) d_out);

            if (n_valid_pairs > 0) {
                const int64_t x_items = ((d_in & 3) == 0) ? (d_in >> 2) : d_in;
                const dim3    grid_gx((unsigned) std::min<int64_t>((x_items + 255) / 256, 65535), (unsigned) n_valid_pairs);
                nqf_qtip_gather_x_f16_kernel<<<grid_gx, 256u, 0, stream>>>(
                    (const char *) x->data, x_sorted_f16.get(), d_in, n_x, n_valid_pairs,
                    x->nb[1], x->nb[2], d_sorted_s, d_sorted_t);

                std::vector<int32_t> active_e;
                active_e.reserve((size_t) n_expert);
                for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
                    if (h_offsets[(size_t) e + 1] > h_offsets[(size_t) e]) {
                        active_e.push_back(e);
                    }
                }

                const size_t w_exp_elems = (size_t) d_out * (size_t) d_in;
                const size_t w_exp_bytes = w_exp_elems * sizeof(half);
                const size_t max_chunk   = std::max<size_t>(1, (32ULL << 20) / std::max<size_t>(1, w_exp_bytes));
                const size_t chunk_cap   = std::min<size_t>(max_chunk, active_e.size());
                ggml_cuda_pool_alloc<half> w_chunk_f16(ctx.pool(), chunk_cap * w_exp_elems);

                int32_t * d_active_e = d_cursor;
                CUDA_CHECK(cudaMemcpyAsync(d_active_e, active_e.data(), active_e.size() * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream));

                for (size_t base_i = 0; base_i < active_e.size(); base_i += chunk_cap) {
                    const size_t cur_chunk = std::min<size_t>(chunk_cap, active_e.size() - base_i);
                    const dim3   grid_deq((unsigned) ((d_out + 3) / 4), (unsigned) cur_chunk);
                    if (can_r6) {
                        nqf_qtip_dequant_r68_f16_kernel<6><<<grid_deq, 128u, shmem_cb, stream>>>(
                            (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                            (const float *) codebook->data, w_chunk_f16.get(),
                            d_in, d_out, L, group_size,
                            packed_bits->nb[1], packed_bits->nb[2], scales->nb[1], scales->nb[2],
                            init_states->nb[1], init_states->nb[2], d_active_e + base_i);
                    } else {
                        nqf_qtip_dequant_r68_f16_kernel<8><<<grid_deq, 128u, shmem_cb, stream>>>(
                            (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                            (const float *) codebook->data, w_chunk_f16.get(),
                            d_in, d_out, L, group_size,
                            packed_bits->nb[1], packed_bits->nb[2], scales->nb[1], scales->nb[2],
                            init_states->nb[1], init_states->nb[2], d_active_e + base_i);
                    }

                    for (size_t ci = 0; ci < cur_chunk; ++ci) {
                        const int32_t e       = active_e[base_i + ci];
                        const int64_t p_start = (int64_t) h_offsets[(size_t) e];
                        const int64_t mt      = (int64_t) h_offsets[(size_t) e + 1] - p_start;
                        nqf_gemm_f16_f32(
                            ctx, stream,
                            w_chunk_f16.get() + ci * w_exp_elems,
                            x_sorted_f16.get() + p_start * d_in,
                            y_sorted_f32.get() + p_start * d_out,
                            d_out, mt, d_in, d_out);
                    }
                }
            }

            const dim3 grid_sc((unsigned) ((d_out + 255) / 256), (unsigned) std::max<int64_t>(1, n_valid_pairs));
            nqf_qtip_scatter_y_f32_kernel<<<grid_sc, 256u, 0, stream>>>(
                y_sorted_f32.get(), (const char *) x->data, (const char *) ids->data, (char *) dst->data,
                d_out, n_x, n_valid_pairs,
                x->nb[1], x->nb[2], ids->nb[0], ids->nb[1], dst->nb[1], dst->nb[2],
                d_sorted_s, d_sorted_t, d_invalid_count, d_invalid_s, d_invalid_t,
                csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_ptr, bias_nb1);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }

        const bool   use_sx      = (shmem_cb + (size_t) d_in * sizeof(float)) <= smpb;
        const bool   x_vec4_ok   = ((((uintptr_t) x->data) & 15) == 0) &&
                                   ((x->nb[1] & 15) == 0) && ((x->nb[2] & 15) == 0);
        const size_t se_q8_shmem = (se_weights_ptr != nullptr && se_is_q8_0 && d_in <= 4096)
            ? ((size_t) (d_in >> 2) * sizeof(int) + (size_t) (d_in / QK8_0) * sizeof(float))
            : 0;
        const size_t shmem_r68   = std::max<size_t>(shmem_cb + (use_sx ? (size_t) d_in * sizeof(float) : 0), se_q8_shmem);
        if ((!use_sx && !x_vec4_ok) || (se_weights_ptr != nullptr && !x_vec4_ok) || shmem_r68 > smpb) {
            return false;
        }

        constexpr int BLOCK_THREADS    = 128;
        const int     chunk_shift      = can_r6 ? 4 : 2;
        const int32_t chunks_per_group = group_size >> chunk_shift;
        const int64_t total_chunks     = (int64_t) d_in >> chunk_shift;
        const bool    use_sw32         = (n_groups > 16) || ((total_chunks >= 64) && ((chunks_per_group & 1) == 0));
        const int     sub_warp         = use_sw32 ? WARP_SIZE : 16;

        int32_t slices_shift = 0;
        if (n_groups < sub_warp) {
            while ((n_groups << (slices_shift + 1)) <= sub_warp &&
                   (chunks_per_group % (1 << (slices_shift + 1))) == 0) {
                ++slices_shift;
            }
        }

        const int se_kind = (se_weights_ptr == nullptr) ? NQF_SE_NONE : (se_is_q8_0 ? NQF_SE_Q8_0 : NQF_SE_Q4_K);
        auto launch_r68 = [&](auto r_tag, auto sw_tag, auto se_tag, auto sx_tag) {
            constexpr int  R_VAL          = decltype(r_tag)::value;
            constexpr int  SUB_WARP       = decltype(sw_tag)::value;
            constexpr int  SE_KIND        = decltype(se_tag)::value;
            constexpr bool USE_SX         = decltype(sx_tag)::value;
            constexpr int  ROWS_PER_BLOCK = (BLOCK_THREADS / SUB_WARP) * 2;
            const dim3     grid((unsigned) ((d_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) n_pairs);
            nqf_qtip_mul_mat_id_r68_kernel<R_VAL, SUB_WARP, SE_KIND, USE_SX><<<grid, BLOCK_THREADS, shmem_r68, ctx.stream()>>>(
                (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                (const float *) codebook->data, (const char *) x->data, (const char *) ids->data, (char *) dst->data,
                d_in, d_out, n_used, n_x, n_expert, L, group_size, slices_shift,
                packed_bits->nb[1], packed_bits->nb[2], scales->nb[1], scales->nb[2],
                init_states->nb[1], init_states->nb[2], x->nb[1], x->nb[2],
                ids->nb[0], ids->nb[1], dst->nb[1], dst->nb[2],
                csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_ptr, bias_nb1,
                se_ids_ptr, n_se, se_weights_ptr, se_nb1, se_nb2);
        };
        auto dispatch_sx = [&](auto r_tag, auto sw_tag, auto se_tag) {
            if (use_sx) launch_r68(r_tag, sw_tag, se_tag, std::integral_constant<bool, true>{});
            else        launch_r68(r_tag, sw_tag, se_tag, std::integral_constant<bool, false>{});
        };
        auto dispatch_se = [&](auto r_tag, auto sw_tag) {
            if      (se_kind == NQF_SE_NONE) dispatch_sx(r_tag, sw_tag, std::integral_constant<int, NQF_SE_NONE>{});
            else if (se_kind == NQF_SE_Q8_0) dispatch_sx(r_tag, sw_tag, std::integral_constant<int, NQF_SE_Q8_0>{});
            else                             dispatch_sx(r_tag, sw_tag, std::integral_constant<int, NQF_SE_Q4_K>{});
        };
        auto dispatch_sw = [&](auto r_tag) {
            if (!use_sw32) dispatch_se(r_tag, std::integral_constant<int, 16>{});
            else           dispatch_se(r_tag, std::integral_constant<int, WARP_SIZE>{});
        };
        if (can_r6) dispatch_sw(std::integral_constant<int, 6>{});
        else        dispatch_sw(std::integral_constant<int, 8>{});
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    if (can_r4) {
        const int dev_cc = ggml_cuda_info().devices[ctx.device].cc;
        static const int64_t gemm_min_mt_env_r4 = []() -> int64_t {
            const char * env = std::getenv("GGML_QTIP_GEMM_MIN_MT");
            return env ? std::max<int64_t>(1, std::atoll(env)) : -1;
        }();
#if defined(GGML_USE_HIP)
        const bool has_amd_wmma_r4  = (GGML_CUDA_CC_IS_RDNA4(dev_cc) || GGML_CUDA_CC_IS_RDNA3(dev_cc)) &&
                                      (ggml_cuda_info().devices[ctx.device].warp_size == 32);
        const bool p_vec4_ok_r4     = ((((uintptr_t) packed_bits->data) & 15) == 0) &&
                                      ((packed_bits->nb[1] & 15) == 0) && ((packed_bits->nb[2] & 15) == 0);
        const bool x_vec4_ok_wmma   = ((((uintptr_t) x->data) & 15) == 0) &&
                                      ((x->nb[1] & 15) == 0) && ((x->nb[2] & 15) == 0);
        const int64_t max_tiles_r4    = std::max<int64_t>(1, std::min<int64_t>(n_pairs, n_expert + (n_pairs / 64)));
        const bool wmma_r4_shape_ok = !nqf_rdna_wmma_disabled() && has_amd_wmma_r4 && L == 10 &&
                                      (n_tok >= 16) && (n_expert <= 65535) && (max_tiles_r4 <= 65535) &&
                                      group_size >= 64 && group_size <= 256 && (group_size & 63) == 0 &&
                                      (d_in & 63) == 0 && (d_in % group_size) == 0 &&
                                      p_vec4_ok_r4 && x_vec4_ok_wmma;
        const bool wmma_r4_se_ok    = (se_weights_ptr == nullptr) || se_is_q8_0;
        const bool use_wmma_r4      = wmma_r4_shape_ok && wmma_r4_se_ok;
#else
        const bool use_wmma_r4      = false;
#endif
        const int64_t gemm_min_mt_r4  = (gemm_min_mt_env_r4 > 0) ? gemm_min_mt_env_r4 : (use_wmma_r4 ? 32 : 2);
        const bool    use_moe_gemm_r4 = (n_tok >= 8) && !ctx.in_graph_capture &&
                                        fast_fp16_hardware_available(dev_cc) &&
                                        (n_pairs >= n_expert * gemm_min_mt_r4) &&
                                        (n_expert <= 65535) &&
                                        !(use_wmma_r4 && se_weights_ptr != nullptr);
#if defined(GGML_USE_HIP)
        if (use_wmma_r4 && !use_moe_gemm_r4) {
            cudaStream_t stream = ctx.stream();
            const size_t n_ints = (size_t) (2 * n_expert + 3) + (size_t) (4 * n_pairs) + (size_t) (3 * max_tiles_r4);
            ggml_cuda_pool_alloc<int32_t> ws_alloc(ctx.pool(), n_ints);
            int32_t *    ws              = ws_alloc.get();
            int32_t *    d_offsets       = ws;
            int32_t *    d_cursor        = d_offsets + (n_expert + 1);
            int32_t *    d_invalid_count = d_cursor  + n_expert;
            int32_t *    d_tile_count    = d_invalid_count + 1;
            int32_t *    d_sorted_s      = d_tile_count + 1;
            int32_t *    d_sorted_t      = d_sorted_s + n_pairs;
            int32_t *    d_invalid_s     = d_sorted_t + n_pairs;
            int32_t *    d_invalid_t     = d_invalid_s + n_pairs;
            int32_t *    d_tile_e        = d_invalid_t + n_pairs;
            int32_t *    d_tile_base     = d_tile_e + max_tiles_r4;
            int32_t *    d_tile_mt       = d_tile_base + max_tiles_r4;

            nqf_qtip_group_pairs_kernel<<<1, 256, 0, stream>>>(
                (const char *) ids->data, n_used, n_tok, n_expert,
                ids->nb[0], ids->nb[1],
                d_offsets, d_cursor, d_invalid_count,
                d_sorted_s, d_sorted_t, d_invalid_s, d_invalid_t,
                d_tile_e, d_tile_base, d_tile_mt, d_tile_count);

            const dim3 grid((unsigned) ((d_out + 63) / 64), (unsigned) max_tiles_r4);
            if (se_weights_ptr != nullptr && se_is_q8_0) {
                nqf_qtip_mul_mat_id_r4_wmma_rdna_kernel<NQF_SE_Q8_0><<<grid, 128, 0, stream>>>(
                    (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                    (const float *) codebook->data, (const char *) x->data, (char *) dst->data,
                    d_in, d_out, n_x, group_size,
                    packed_bits->nb[1], packed_bits->nb[2], scales->nb[1], scales->nb[2],
                    init_states->nb[1], init_states->nb[2], x->nb[1], x->nb[2],
                    dst->nb[1], dst->nb[2],
                    d_tile_e, d_tile_base, d_tile_mt, d_tile_count,
                    d_sorted_s, d_sorted_t, d_invalid_count, d_invalid_s, d_invalid_t,
                    csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_ptr, bias_nb1,
                    se_ids_ptr, n_se, se_weights_ptr, se_nb1, se_nb2);
            } else {
                nqf_qtip_mul_mat_id_r4_wmma_rdna_kernel<NQF_SE_NONE><<<grid, 128, 0, stream>>>(
                    (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                    (const float *) codebook->data, (const char *) x->data, (char *) dst->data,
                    d_in, d_out, n_x, group_size,
                    packed_bits->nb[1], packed_bits->nb[2], scales->nb[1], scales->nb[2],
                    init_states->nb[1], init_states->nb[2], x->nb[1], x->nb[2],
                    dst->nb[1], dst->nb[2],
                    d_tile_e, d_tile_base, d_tile_mt, d_tile_count,
                    d_sorted_s, d_sorted_t, d_invalid_count, d_invalid_s, d_invalid_t,
                    csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_ptr, bias_nb1,
                    nullptr, 0, nullptr, 0, 0);
            }
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
#endif
        if (use_moe_gemm_r4) {
            if (se_weights_ptr != nullptr) {
                // Let large-batch R==4 GEMM prefill with SE fall back to separate GEMM + MMQ/cuBLAS SE + blend.
                return false;
            }
            cudaStream_t stream = ctx.stream();
            const size_t n_ints = (size_t) (2 * n_expert + 2) + (size_t) (4 * n_pairs);
            ggml_cuda_pool_alloc<int32_t> ws_alloc(ctx.pool(), n_ints);
            int32_t *    ws              = ws_alloc.get();
            int32_t *    d_offsets       = ws;
            int32_t *    d_cursor        = d_offsets + (n_expert + 1);
            int32_t *    d_invalid_count = d_cursor  + n_expert;
            int32_t *    d_sorted_s      = d_invalid_count + 1;
            int32_t *    d_sorted_t      = d_sorted_s + n_pairs;
            int32_t *    d_invalid_s     = d_sorted_t + n_pairs;
            int32_t *    d_invalid_t     = d_invalid_s + n_pairs;

            nqf_qtip_group_pairs_kernel<<<1, 256, 0, stream>>>(
                (const char *) ids->data, n_used, n_tok, n_expert,
                ids->nb[0], ids->nb[1],
                d_offsets, d_cursor, d_invalid_count,
                d_sorted_s, d_sorted_t, d_invalid_s, d_invalid_t);

            std::vector<int32_t> h_offsets((size_t) n_expert + 1);
            CUDA_CHECK(cudaMemcpyAsync(h_offsets.data(), d_offsets, ((size_t) n_expert + 1) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            const int64_t n_valid_pairs = (int64_t) h_offsets[(size_t) n_expert];
            ggml_cuda_pool_alloc<half>  x_sorted_f16(ctx.pool(), (size_t) std::max<int64_t>(1, n_valid_pairs) * (size_t) d_in);
            ggml_cuda_pool_alloc<float> y_sorted_f32(ctx.pool(), (size_t) std::max<int64_t>(1, n_valid_pairs) * (size_t) d_out);

            if (n_valid_pairs > 0) {
                const int64_t x_items = ((d_in & 3) == 0) ? (d_in >> 2) : d_in;
                const dim3    grid_gx((unsigned) std::min<int64_t>((x_items + 255) / 256, 65535), (unsigned) n_valid_pairs);
                nqf_qtip_gather_x_f16_kernel<<<grid_gx, 256u, 0, stream>>>(
                    (const char *) x->data, x_sorted_f16.get(), d_in, n_x, n_valid_pairs,
                    x->nb[1], x->nb[2], d_sorted_s, d_sorted_t);

                std::vector<int32_t> active_e;
                active_e.reserve((size_t) n_expert);
                for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
                    if (h_offsets[(size_t) e + 1] > h_offsets[(size_t) e]) {
                        active_e.push_back(e);
                    }
                }

                const size_t w_exp_elems = (size_t) d_out * (size_t) d_in;
                const size_t w_exp_bytes = w_exp_elems * sizeof(half);
                const size_t max_chunk   = std::max<size_t>(1, (32ULL << 20) / std::max<size_t>(1, w_exp_bytes));
                const size_t chunk_cap   = std::min<size_t>(max_chunk, active_e.size());
                ggml_cuda_pool_alloc<half> w_chunk_f16(ctx.pool(), chunk_cap * w_exp_elems);

                int32_t * d_active_e = d_cursor;
                CUDA_CHECK(cudaMemcpyAsync(d_active_e, active_e.data(), active_e.size() * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream));

                for (size_t base_i = 0; base_i < active_e.size(); base_i += chunk_cap) {
                    const size_t cur_chunk = std::min<size_t>(chunk_cap, active_e.size() - base_i);
                    const dim3   grid_deq((unsigned) ((d_out + 3) / 4), (unsigned) cur_chunk);
                    nqf_qtip_dequant_r4_f16_kernel<<<grid_deq, 128u, shmem_cb, stream>>>(
                        (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                        (const float *) codebook->data, w_chunk_f16.get(),
                        d_in, d_out, L, group_size,
                        packed_bits->nb[1], packed_bits->nb[2], scales->nb[1], scales->nb[2],
                        init_states->nb[1], init_states->nb[2], d_active_e + base_i);

                    for (size_t ci = 0; ci < cur_chunk; ++ci) {
                        const int32_t e       = active_e[base_i + ci];
                        const int64_t p_start = (int64_t) h_offsets[(size_t) e];
                        const int64_t mt      = (int64_t) h_offsets[(size_t) e + 1] - p_start;
                        nqf_gemm_f16_f32(
                            ctx, stream,
                            w_chunk_f16.get() + ci * w_exp_elems,
                            x_sorted_f16.get() + p_start * d_in,
                            y_sorted_f32.get() + p_start * d_out,
                            d_out, mt, d_in, d_out);
                    }
                }
            }

            const dim3 grid_sc((unsigned) ((d_out + 255) / 256), (unsigned) std::max<int64_t>(1, n_valid_pairs));
            nqf_qtip_scatter_y_f32_kernel<<<grid_sc, 256u, 0, stream>>>(
                y_sorted_f32.get(), (const char *) x->data, (const char *) ids->data, (char *) dst->data,
                d_out, n_x, n_valid_pairs,
                x->nb[1], x->nb[2], ids->nb[0], ids->nb[1], dst->nb[1], dst->nb[2],
                d_sorted_s, d_sorted_t, d_invalid_count, d_invalid_s, d_invalid_t,
                csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_ptr, bias_nb1);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }

        const bool   use_sx      = (shmem_cb + (size_t) d_in * sizeof(float)) <= smpb;
        const bool   x_vec4_ok   = ((((uintptr_t) x->data) & 15) == 0) &&
                                   ((x->nb[1] & 15) == 0) && ((x->nb[2] & 15) == 0);
        const size_t se_q8_shmem = (se_weights_ptr != nullptr && se_is_q8_0 && d_in <= 4096)
            ? ((size_t) (d_in >> 2) * sizeof(int) + (size_t) (d_in / QK8_0) * sizeof(float))
            : 0;
        const size_t shmem_r4    = std::max<size_t>(shmem_cb + (use_sx ? (size_t) d_in * sizeof(float) : 0), se_q8_shmem);
        if ((!use_sx && !x_vec4_ok) || (se_weights_ptr != nullptr && !x_vec4_ok) || shmem_r4 > smpb) {
            return false;
        }

        constexpr int BLOCK_THREADS    = 128;
        const int32_t words_per_group  = group_size >> 3;
        const int64_t total_words      = (int64_t) d_in >> 3;
        const bool    use_sw32         = (n_groups > 16) || ((total_words >= 64) && ((words_per_group & 1) == 0));
        const int     sub_warp         = use_sw32 ? WARP_SIZE : 16;

        int32_t slices_shift = 0;
        if (n_groups < sub_warp) {
            while ((n_groups << (slices_shift + 1)) <= sub_warp &&
                   (words_per_group % (1 << (slices_shift + 1))) == 0) {
                ++slices_shift;
            }
        }

        const int se_kind = (se_weights_ptr == nullptr) ? NQF_SE_NONE : (se_is_q8_0 ? NQF_SE_Q8_0 : NQF_SE_Q4_K);
        auto launch_r4 = [&](auto sw_tag, auto se_tag, auto sx_tag) {
            constexpr int  SUB_WARP       = decltype(sw_tag)::value;
            constexpr int  SE_KIND        = decltype(se_tag)::value;
            constexpr bool USE_SX         = decltype(sx_tag)::value;
            constexpr int  ROWS_PER_BLOCK = (BLOCK_THREADS / SUB_WARP) * 2;
            const dim3     grid((unsigned) ((d_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) n_pairs);
            nqf_qtip_mul_mat_id_r4_kernel<SUB_WARP, SE_KIND, USE_SX><<<grid, BLOCK_THREADS, shmem_r4, ctx.stream()>>>(
                (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                (const float *) codebook->data, (const char *) x->data, (const char *) ids->data, (char *) dst->data,
                d_in, d_out, n_used, n_x, n_expert, L, group_size, slices_shift,
                packed_bits->nb[1], packed_bits->nb[2], scales->nb[1], scales->nb[2],
                init_states->nb[1], init_states->nb[2], x->nb[1], x->nb[2],
                ids->nb[0], ids->nb[1], dst->nb[1], dst->nb[2],
                csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_ptr, bias_nb1,
                se_ids_ptr, n_se, se_weights_ptr, se_nb1, se_nb2);
        };
        auto dispatch_sx = [&](auto sw_tag, auto se_tag) {
            if (use_sx) {
                launch_r4(sw_tag, se_tag, std::integral_constant<bool, true>{});
            } else {
                launch_r4(sw_tag, se_tag, std::integral_constant<bool, false>{});
            }
        };
        auto dispatch_se = [&](auto sw_tag) {
            if (se_kind == NQF_SE_NONE) {
                dispatch_sx(sw_tag, std::integral_constant<int, NQF_SE_NONE>{});
            } else if (se_kind == NQF_SE_Q8_0) {
                dispatch_sx(sw_tag, std::integral_constant<int, NQF_SE_Q8_0>{});
            } else {
                dispatch_sx(sw_tag, std::integral_constant<int, NQF_SE_Q4_K>{});
            }
        };
        if (!use_sw32) {
            dispatch_se(std::integral_constant<int, 16>{});
        } else {
            dispatch_se(std::integral_constant<int, WARP_SIZE>{});
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    constexpr int BLOCK_THREADS    = 128;
    constexpr int ROWS_PER_SUBWARP = 2;
    const int32_t words_per_group  = group_size >> 4;
    const int64_t total_words      = (int64_t) d_in >> 4;
    const bool    use_sw32         = (n_groups > 16) || ((L <= 12) && (total_words >= 128) && ((words_per_group & 1) == 0));
    const int     sub_warp         = use_sw32 ? WARP_SIZE : 16;

    // Sub-group word slicing eliminates idle lanes when n_groups < sub_warp (e.g., group_size=256 on d_in=512/2048).
    int32_t slices_shift = 0;
    if (L <= 12 && n_groups < sub_warp) {
        while ((n_groups << (slices_shift + 1)) <= sub_warp &&
               (words_per_group % (1 << (slices_shift + 1))) == 0) {
            ++slices_shift;
        }
    }

    const int32_t slice_words = words_per_group >> slices_shift;
    const int64_t n_slices    = n_groups << slices_shift;
    const bool    p_align_ok  = (slice_words == 4)
        ? (((((uintptr_t) packed_bits->data) & 15) == 0) && ((packed_bits->nb[1] & 15) == 0) && ((packed_bits->nb[2] & 15) == 0))
        : (((((uintptr_t) packed_bits->data) & 7) == 0) && ((packed_bits->nb[1] & 7) == 0) && ((packed_bits->nb[2] & 7) == 0));
    const bool    x_vec4_ok   = ((((uintptr_t) x->data) & 15) == 0) &&
                                ((x->nb[1] & 15) == 0) && ((x->nb[2] & 15) == 0);
    const bool    row4_l10_ok = (L == 10 && n_slices == sub_warp && (slice_words == 2 || slice_words == 4) && p_align_ok && x_vec4_ok);

    // Grouping by expert only pays off when multiple tokens collide on the same experts
    // (avg pairs/expert >= 2, i.e., n_pairs >= 2 * n_expert). Below that threshold (bs=1 decode,
    // bs=2..5 MTP verify on 192E MoE, and bs<=24 ZAYA Single-Forward on 16E top-1 MoE), the
    // ungrouped row4_l10 / fused MoE kernels skip pair-sorting, avoid empty expert blocks,
    // and need zero scratch pool allocation (CUDA/HIP-graph-safe without warm-up passes).
    const bool use_grouped = (n_tok >= 2) && (n_pairs >= n_expert * 2) && (n_expert <= 65535) && x_vec4_ok;

    if (use_grouped) {
        const int dev_cc = ggml_cuda_info().devices[ctx.device].cc;
        static const int64_t gemm_min_mt_env = []() -> int64_t {
            const char * env = std::getenv("GGML_QTIP_GEMM_MIN_MT");
            return env ? std::max<int64_t>(1, std::atoll(env)) : -1;
        }();
#if defined(GGML_USE_HIP)
        const bool has_amd_wmma = GGML_CUDA_CC_IS_RDNA4(dev_cc) || GGML_CUDA_CC_IS_RDNA3(dev_cc);
#else
        const bool has_amd_wmma = false;
#endif
        const bool p_vec4_ok = ((((uintptr_t) packed_bits->data) & 15) == 0) &&
                               ((packed_bits->nb[1] & 15) == 0) && ((packed_bits->nb[2] & 15) == 0);
#if defined(GGML_USE_HIP)
        static const int64_t wmma_min_mt_env = []() -> int64_t {
            const char * env = std::getenv("GGML_QTIP_WMMA_MIN_MT");
            return env ? std::max<int64_t>(1, std::atoll(env)) : 4;
        }();
        const bool wmma_shape_ok = !nqf_rdna_wmma_disabled() && has_amd_wmma && L == 10 &&
                                   n_pairs >= n_expert * wmma_min_mt_env &&
                                   group_size >= 64 && group_size <= 256 && (group_size & 63) == 0 &&
                                   (d_in & 63) == 0 && p_vec4_ok;
        const bool wmma_se_ok     = (se_weights_ptr == nullptr) || se_is_q8_0;
        const bool use_wmma       = wmma_shape_ok && wmma_se_ok;
        const bool cuda_mma_shape_ok = false;
        const bool use_cuda_mma      = false;
#elif !defined(GGML_USE_MUSA)
        static const int64_t cuda_mma_min_mt_env = []() -> int64_t {
            const char * env = std::getenv("GGML_QTIP_CUDA_MMA_MIN_MT");
            return env ? std::max<int64_t>(1, std::atoll(env)) : 4;
        }();
        static const int64_t cuda_mma_max_tok_env = []() -> int64_t {
            const char * env = std::getenv("GGML_QTIP_CUDA_MMA_MAX_TOK");
            return env ? std::max<int64_t>(1, std::atoll(env)) : 64;
        }();
        const bool cuda_mma_shape_ok = ampere_mma_available(dev_cc) && L == 10 &&
                                       n_tok <= cuda_mma_max_tok_env &&
                                       n_pairs >= n_expert * cuda_mma_min_mt_env &&
                                       group_size >= 64 && group_size <= 256 && (group_size & 63) == 0 &&
                                       (d_in & 63) == 0 && p_vec4_ok;
        const bool cuda_mma_se_ok = (se_weights_ptr == nullptr) || se_is_q8_0;
        const bool use_cuda_mma   = cuda_mma_shape_ok && cuda_mma_se_ok;
        const bool wmma_shape_ok  = false;
        const bool use_wmma       = false;
#else
        const bool wmma_shape_ok     = false;
        const bool use_wmma          = false;
        const bool cuda_mma_shape_ok = false;
        const bool use_cuda_mma      = false;
#endif
        const int64_t gemm_min_mt  = (gemm_min_mt_env > 0) ? gemm_min_mt_env : ((has_amd_wmma || use_cuda_mma) ? 32 : 4);
        const bool    use_moe_gemm = !use_cuda_mma && (n_tok >= 8) && !ctx.in_graph_capture &&
                                     fast_fp16_hardware_available(dev_cc) &&
                                     (n_pairs >= n_expert * gemm_min_mt);
        if (se_weights_ptr != nullptr &&
            (use_moe_gemm || (wmma_shape_ok && !use_wmma) || (cuda_mma_shape_ok && !use_cuda_mma) ||
             (!use_wmma && !use_cuda_mma && !row4_l10_ok))) {
            // Let large-batch GEMM / non-Q8_0 WMMA/MMA prefill (e.g. Q4_K SE) fall back to separate WMMA/MMA + MMQ SE.
            return false;
        }

        cudaStream_t stream = ctx.stream();
        const size_t n_ints = (size_t) (2 * n_expert + 2) + (size_t) (4 * n_pairs);
        ggml_cuda_pool_alloc<int32_t> ws_alloc(ctx.pool(), n_ints);
        int32_t *    ws              = ws_alloc.get();
        int32_t *    d_offsets       = ws;
        int32_t *    d_cursor        = d_offsets + (n_expert + 1);
        int32_t *    d_invalid_count = d_cursor  + n_expert;
        int32_t *    d_sorted_s      = d_invalid_count + 1;
        int32_t *    d_sorted_t      = d_sorted_s + n_pairs;
        int32_t *    d_invalid_s     = d_sorted_t + n_pairs;
        int32_t *    d_invalid_t     = d_invalid_s + n_pairs;

        nqf_qtip_group_pairs_kernel<<<1, 256, 0, stream>>>(
            (const char *) ids->data, n_used, n_tok, n_expert,
            ids->nb[0], ids->nb[1],
            d_offsets, d_cursor, d_invalid_count,
            d_sorted_s, d_sorted_t, d_invalid_s, d_invalid_t);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (use_cuda_mma) {
            const dim3 grid((unsigned) ((d_out + 63) / 64), (unsigned) n_expert);
            if (se_weights_ptr != nullptr && se_is_q8_0) {
                nqf_qtip_mul_mat_id_r2_mma_cuda_kernel<NQF_SE_Q8_0><<<grid, 128, 0, stream>>>(
                    (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                    (const float *) codebook->data, (const char *) x->data, (char *) dst->data,
                    d_in, d_out, n_x, group_size,
                    packed_bits->nb[1], packed_bits->nb[2], scales->nb[1], scales->nb[2],
                    init_states->nb[1], init_states->nb[2], x->nb[1], x->nb[2],
                    dst->nb[1], dst->nb[2],
                    d_offsets, d_sorted_s, d_sorted_t, d_invalid_count, d_invalid_s, d_invalid_t,
                    csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_ptr, bias_nb1,
                    se_ids_ptr, n_se, se_weights_ptr, se_nb1, se_nb2);
            } else {
                nqf_qtip_mul_mat_id_r2_mma_cuda_kernel<NQF_SE_NONE><<<grid, 128, 0, stream>>>(
                    (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                    (const float *) codebook->data, (const char *) x->data, (char *) dst->data,
                    d_in, d_out, n_x, group_size,
                    packed_bits->nb[1], packed_bits->nb[2], scales->nb[1], scales->nb[2],
                    init_states->nb[1], init_states->nb[2], x->nb[1], x->nb[2],
                    dst->nb[1], dst->nb[2],
                    d_offsets, d_sorted_s, d_sorted_t, d_invalid_count, d_invalid_s, d_invalid_t,
                    csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_ptr, bias_nb1,
                    nullptr, 0, nullptr, 0, 0);
            }
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
#endif

        if (use_moe_gemm) {
            std::vector<int32_t> h_offsets((size_t) n_expert + 1);
            CUDA_CHECK(cudaMemcpyAsync(h_offsets.data(), d_offsets, ((size_t) n_expert + 1) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            const int64_t n_valid_pairs = (int64_t) h_offsets[(size_t) n_expert];
            ggml_cuda_pool_alloc<half>  x_sorted_f16(ctx.pool(), (size_t) std::max<int64_t>(1, n_valid_pairs) * (size_t) d_in);
            ggml_cuda_pool_alloc<float> y_sorted_f32(ctx.pool(), (size_t) std::max<int64_t>(1, n_valid_pairs) * (size_t) d_out);

            if (n_valid_pairs > 0) {
                const int64_t x_items = ((d_in & 3) == 0) ? (d_in >> 2) : d_in;
                const dim3    grid_gx((unsigned) std::min<int64_t>((x_items + 255) / 256, 65535), (unsigned) n_valid_pairs);
                nqf_qtip_gather_x_f16_kernel<<<grid_gx, 256u, 0, stream>>>(
                    (const char *) x->data, x_sorted_f16.get(), d_in, n_x, n_valid_pairs,
                    x->nb[1], x->nb[2], d_sorted_s, d_sorted_t);

                std::vector<int32_t> active_e;
                active_e.reserve((size_t) n_expert);
                for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
                    if (h_offsets[(size_t) e + 1] > h_offsets[(size_t) e]) {
                        active_e.push_back(e);
                    }
                }

                const size_t  w_exp_elems = (size_t) d_out * (size_t) d_in;
                const size_t  w_exp_bytes = w_exp_elems * sizeof(half);
                const size_t  max_chunk   = std::max<size_t>(1, (32ULL << 20) / std::max<size_t>(1, w_exp_bytes));
                const size_t  chunk_cap   = std::min<size_t>(max_chunk, active_e.size());
                ggml_cuda_pool_alloc<half> w_chunk_f16(ctx.pool(), chunk_cap * w_exp_elems);

                // Reuse d_cursor (size n_expert) to hold active expert indices on device.
                int32_t * d_active_e = d_cursor;
                CUDA_CHECK(cudaMemcpyAsync(d_active_e, active_e.data(), active_e.size() * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream));

                for (size_t base_i = 0; base_i < active_e.size(); base_i += chunk_cap) {
                    const size_t cur_chunk = std::min<size_t>(chunk_cap, active_e.size() - base_i);
                    const dim3   grid_deq((unsigned) ((d_out + 3) / 4), (unsigned) cur_chunk);
                    nqf_qtip_dequant_r2_f16_kernel<<<grid_deq, 128u, shmem_cb, stream>>>(
                        (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                        (const float *) codebook->data, w_chunk_f16.get(),
                        d_in, d_out, L, group_size,
                        packed_bits->nb[1], packed_bits->nb[2], scales->nb[1], scales->nb[2],
                        init_states->nb[1], init_states->nb[2], d_active_e + base_i);

                    for (size_t ci = 0; ci < cur_chunk; ++ci) {
                        const int32_t e       = active_e[base_i + ci];
                        const int64_t p_start = (int64_t) h_offsets[(size_t) e];
                        const int64_t mt      = (int64_t) h_offsets[(size_t) e + 1] - p_start;
                        nqf_gemm_f16_f32(
                            ctx, stream,
                            w_chunk_f16.get() + ci * w_exp_elems,
                            x_sorted_f16.get() + p_start * d_in,
                            y_sorted_f32.get() + p_start * d_out,
                            d_out, mt, d_in, d_out);
                    }
                }
            }

            const dim3 grid_sc((unsigned) ((d_out + 255) / 256), (unsigned) std::max<int64_t>(1, n_valid_pairs));
            nqf_qtip_scatter_y_f32_kernel<<<grid_sc, 256u, 0, stream>>>(
                y_sorted_f32.get(), (const char *) x->data, (const char *) ids->data, (char *) dst->data,
                d_out, n_x, n_valid_pairs,
                x->nb[1], x->nb[2], ids->nb[0], ids->nb[1], dst->nb[1], dst->nb[2],
                d_sorted_s, d_sorted_t, d_invalid_count, d_invalid_s, d_invalid_t,
                csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_ptr, bias_nb1);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }

#if defined(GGML_USE_HIP)
        if (use_wmma) {
            const dim3 grid((unsigned) ((d_out + 63) / 64), (unsigned) n_expert);
            if (se_weights_ptr != nullptr && se_is_q8_0) {
                nqf_qtip_mul_mat_id_r2_wmma_gfx12_kernel<NQF_SE_Q8_0><<<grid, 128, 0, stream>>>(
                    (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                    (const float *) codebook->data, (const char *) x->data, (char *) dst->data,
                    d_in, d_out, n_x, group_size,
                    packed_bits->nb[1], packed_bits->nb[2], scales->nb[1], scales->nb[2],
                    init_states->nb[1], init_states->nb[2], x->nb[1], x->nb[2],
                    dst->nb[1], dst->nb[2],
                    d_offsets, d_sorted_s, d_sorted_t, d_invalid_count, d_invalid_s, d_invalid_t,
                    csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_ptr, bias_nb1,
                    se_ids_ptr, n_se, se_weights_ptr, se_nb1, se_nb2);
            } else {
                nqf_qtip_mul_mat_id_r2_wmma_gfx12_kernel<NQF_SE_NONE><<<grid, 128, 0, stream>>>(
                    (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                    (const float *) codebook->data, (const char *) x->data, (char *) dst->data,
                    d_in, d_out, n_x, group_size,
                    packed_bits->nb[1], packed_bits->nb[2], scales->nb[1], scales->nb[2],
                    init_states->nb[1], init_states->nb[2], x->nb[1], x->nb[2],
                    dst->nb[1], dst->nb[2],
                    d_offsets, d_sorted_s, d_sorted_t, d_invalid_count, d_invalid_s, d_invalid_t,
                    csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_ptr, bias_nb1,
                    nullptr, 0, nullptr, 0, 0);
            }
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
#endif

        if (row4_l10_ok) {
            const int se_kind = (se_weights_ptr == nullptr) ? NQF_SE_NONE : (se_is_q8_0 ? NQF_SE_Q8_0 : NQF_SE_Q4_K);
            auto launch_grouped = [&](auto sw_tag, auto slice_tag, auto se_tag) {
                constexpr int SUB_WARP       = decltype(sw_tag)::value;
                constexpr int SLICE_WORDS    = decltype(slice_tag)::value;
                constexpr int SE_KIND        = decltype(se_tag)::value;
                constexpr int ROWS_PER_BLOCK = (BLOCK_THREADS / SUB_WARP) * 2;
                const dim3    grid((unsigned) ((d_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) n_expert);
                nqf_qtip_mul_mat_id_r2_grouped_row2_l10_kernel<SUB_WARP, SLICE_WORDS, SE_KIND><<<grid, BLOCK_THREADS, shmem_cb, stream>>>(
                    (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                    (const float *) codebook->data, (const char *) x->data, (char *) dst->data,
                    d_in, d_out, n_x, slices_shift,
                    packed_bits->nb[1], packed_bits->nb[2], scales->nb[1], scales->nb[2],
                    init_states->nb[1], init_states->nb[2], x->nb[1], x->nb[2],
                    dst->nb[1], dst->nb[2],
                    d_offsets, d_sorted_s, d_sorted_t, d_invalid_count, d_invalid_s, d_invalid_t,
                    csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_ptr, bias_nb1,
                    se_ids_ptr, n_se, se_weights_ptr, se_nb1, se_nb2);
            };
            auto dispatch_se = [&](auto sw_tag, auto slice_tag) {
                if (se_kind == NQF_SE_NONE) {
                    launch_grouped(sw_tag, slice_tag, std::integral_constant<int, NQF_SE_NONE>{});
                } else if (se_kind == NQF_SE_Q8_0) {
                    launch_grouped(sw_tag, slice_tag, std::integral_constant<int, NQF_SE_Q8_0>{});
                } else {
                    launch_grouped(sw_tag, slice_tag, std::integral_constant<int, NQF_SE_Q4_K>{});
                }
            };
            if (!use_sw32) {
                if (slice_words == 2) {
                    dispatch_se(std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{});
                } else {
                    dispatch_se(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{});
                }
            } else {
                if (slice_words == 2) {
                    dispatch_se(std::integral_constant<int, WARP_SIZE>{}, std::integral_constant<int, 2>{});
                } else {
                    dispatch_se(std::integral_constant<int, WARP_SIZE>{}, std::integral_constant<int, 4>{});
                }
            }
            CUDA_CHECK(cudaGetLastError());
            return true;
        }

        if (!use_sw32) {
            constexpr int SUB_WARP       = 16;
            constexpr int ROWS_PER_BLOCK = (BLOCK_THREADS / SUB_WARP) * ROWS_PER_SUBWARP;
            const dim3    grid((unsigned) ((d_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) n_expert);
            nqf_qtip_mul_mat_id_r2_grouped_kernel<SUB_WARP, 8, ROWS_PER_SUBWARP><<<grid, BLOCK_THREADS, shmem_cb, stream>>>(
                (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                (const float *) codebook->data, (const char *) x->data, (char *) dst->data,
                d_in, d_out, n_x, L, group_size, slices_shift,
                packed_bits->nb[1], packed_bits->nb[2], scales->nb[1], scales->nb[2],
                init_states->nb[1], init_states->nb[2], x->nb[1], x->nb[2],
                dst->nb[1], dst->nb[2],
                d_offsets, d_sorted_s, d_sorted_t, d_invalid_count, d_invalid_s, d_invalid_t,
                csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_ptr, bias_nb1);
        } else {
            constexpr int SUB_WARP       = WARP_SIZE;
            constexpr int ROWS_PER_BLOCK = (BLOCK_THREADS / SUB_WARP) * ROWS_PER_SUBWARP;
            const dim3    grid((unsigned) ((d_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) n_expert);
            nqf_qtip_mul_mat_id_r2_grouped_kernel<SUB_WARP, 8, ROWS_PER_SUBWARP><<<grid, BLOCK_THREADS, shmem_cb, stream>>>(
                (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                (const float *) codebook->data, (const char *) x->data, (char *) dst->data,
                d_in, d_out, n_x, L, group_size, slices_shift,
                packed_bits->nb[1], packed_bits->nb[2], scales->nb[1], scales->nb[2],
                init_states->nb[1], init_states->nb[2], x->nb[1], x->nb[2],
                dst->nb[1], dst->nb[2],
                d_offsets, d_sorted_s, d_sorted_t, d_invalid_count, d_invalid_s, d_invalid_t,
                csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_ptr, bias_nb1);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    if (row4_l10_ok) {
        const int se_kind = (se_weights_ptr == nullptr) ? NQF_SE_NONE : (se_is_q8_0 ? NQF_SE_Q8_0 : NQF_SE_Q4_K);
        auto launch_row4 = [&](auto sw_tag, auto slice_tag, auto se_tag) {
            constexpr int SUB_WARP       = decltype(sw_tag)::value;
            constexpr int SLICE_WORDS    = decltype(slice_tag)::value;
            constexpr int SE_KIND        = decltype(se_tag)::value;
            constexpr int ROW4_ITERS     = 1;
            constexpr int ROWS_PER_BLOCK = (BLOCK_THREADS / SUB_WARP) * 4 * ROW4_ITERS;
            const dim3    grid((unsigned) ((d_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) n_pairs);
            ggml_cuda_launch_kernel_pdl(
                grid, dim3(BLOCK_THREADS), shmem_cb, ctx.stream(),
                nqf_qtip_mul_mat_id_r2_row4_l10_kernel<SUB_WARP, SLICE_WORDS, ROW4_ITERS, SE_KIND>,
                (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                (const float *) codebook->data, (const char *) x->data, (const char *) ids->data, (char *) dst->data,
                d_in, d_out, n_used, n_x, n_expert, group_size, slices_shift,
                packed_bits->nb[1], packed_bits->nb[2], scales->nb[1], scales->nb[2],
                init_states->nb[1], init_states->nb[2], x->nb[1], x->nb[2],
                ids->nb[0], ids->nb[1], dst->nb[1], dst->nb[2],
                csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_ptr, bias_nb1,
                se_ids_ptr, n_se, se_weights_ptr, se_nb1, se_nb2);
        };
        auto dispatch_se = [&](auto sw_tag, auto slice_tag) {
            if (se_kind == NQF_SE_NONE) {
                launch_row4(sw_tag, slice_tag, std::integral_constant<int, NQF_SE_NONE>{});
            } else if (se_kind == NQF_SE_Q8_0) {
                launch_row4(sw_tag, slice_tag, std::integral_constant<int, NQF_SE_Q8_0>{});
            } else {
                launch_row4(sw_tag, slice_tag, std::integral_constant<int, NQF_SE_Q4_K>{});
            }
        };
        if (!use_sw32) {
            if (slice_words == 2) {
                dispatch_se(std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{});
            } else {
                dispatch_se(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{});
            }
        } else {
            if (slice_words == 2) {
                dispatch_se(std::integral_constant<int, WARP_SIZE>{}, std::integral_constant<int, 2>{});
            } else {
                dispatch_se(std::integral_constant<int, WARP_SIZE>{}, std::integral_constant<int, 4>{});
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    if (se_weights_ptr != nullptr) {
        return false;
    }

    if (!use_sw32) {
        constexpr int SUB_WARP       = 16;
        constexpr int ROWS_PER_BLOCK = (BLOCK_THREADS / SUB_WARP) * ROWS_PER_SUBWARP;
        const dim3    grid((unsigned) ((d_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) n_pairs);
        NQF_SET_SHMEM_OPTIN((nqf_qtip_mul_mat_id_r2_kernel<SUB_WARP, ROWS_PER_SUBWARP>), ctx.device, shmem_r2, smpb);
        nqf_qtip_mul_mat_id_r2_kernel<SUB_WARP, ROWS_PER_SUBWARP><<<grid, BLOCK_THREADS, shmem_r2, ctx.stream()>>>(
            (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
            (const float *) codebook->data, (const char *) x->data, (const char *) ids->data, (char *) dst->data,
            d_in, d_out, n_used, n_x, n_expert, L, group_size, slices_shift,
            packed_bits->nb[1], packed_bits->nb[2], scales->nb[1], scales->nb[2],
            init_states->nb[1], init_states->nb[2], x->nb[1], x->nb[2],
            ids->nb[0], ids->nb[1], dst->nb[1], dst->nb[2],
            csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_ptr, bias_nb1);
    } else {
        constexpr int SUB_WARP       = WARP_SIZE;
        constexpr int ROWS_PER_BLOCK = (BLOCK_THREADS / SUB_WARP) * ROWS_PER_SUBWARP;
        const dim3    grid((unsigned) ((d_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) n_pairs);
        NQF_SET_SHMEM_OPTIN((nqf_qtip_mul_mat_id_r2_kernel<SUB_WARP, ROWS_PER_SUBWARP>), ctx.device, shmem_r2, smpb);
        nqf_qtip_mul_mat_id_r2_kernel<SUB_WARP, ROWS_PER_SUBWARP><<<grid, BLOCK_THREADS, shmem_r2, ctx.stream()>>>(
            (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
            (const float *) codebook->data, (const char *) x->data, (const char *) ids->data, (char *) dst->data,
            d_in, d_out, n_used, n_x, n_expert, L, group_size, slices_shift,
            packed_bits->nb[1], packed_bits->nb[2], scales->nb[1], scales->nb[2],
            init_states->nb[1], init_states->nb[2], x->nb[1], x->nb[2],
            ids->nb[0], ids->nb[1], dst->nb[1], dst->nb[2],
            csr_row_ptr, csr_col_idx, csr_val, csr_val_f16, bias_ptr, bias_nb1);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_op_qtip_mul_mat_id_gate_up_swiglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * up_qtip,
        const ggml_tensor         * up_csr,
        const ggml_tensor         * up_bias,
        const ggml_tensor         * up_se_ids,
        const ggml_tensor         * up_se_weights,
        const ggml_tensor         * gate_qtip,
        const ggml_tensor         * gate_csr,
        const ggml_tensor         * gate_bias,
        const ggml_tensor         * gate_se_ids,
        const ggml_tensor         * gate_se_weights,
        ggml_tensor               * dst,
        const ggml_tensor         * up_add_ext,
        const ggml_tensor         * gate_add_ext) {
    if (!up_qtip || !gate_qtip || !dst ||
        !ggml_cuda_qtip_mul_mat_id_supported(up_qtip) ||
        !ggml_cuda_qtip_mul_mat_id_supported(gate_qtip)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float) ||
        dst->ne[0] != up_qtip->ne[0] || dst->ne[1] != up_qtip->ne[1] ||
        dst->ne[2] != up_qtip->ne[2] || dst->ne[3] != 1 ||
        gate_qtip->ne[0] != up_qtip->ne[0] || gate_qtip->ne[1] != up_qtip->ne[1] ||
        gate_qtip->ne[2] != up_qtip->ne[2] || gate_qtip->ne[3] != 1) {
        return false;
    }
    auto check_add = [&](const ggml_tensor * a, const char *& ptr, size_t & nb1, size_t & nb2) -> bool {
        ptr = nullptr; nb1 = 0; nb2 = 0;
        if (!a) return true;
        if (a->type != GGML_TYPE_F32 || a->nb[0] != sizeof(float) ||
            a->ne[0] != dst->ne[0] || a->ne[1] != dst->ne[1] ||
            a->ne[2] != dst->ne[2] || a->ne[3] != 1 ||
            nqf_tensors_overlap(dst, a)) {
            return false;
        }
        ptr = (const char *) a->data;
        nb1 = a->nb[1];
        nb2 = a->nb[2];
        return true;
    };
    const char * up_add_ptr = nullptr, * gt_add_ptr = nullptr;
    size_t       up_add_nb1 = 0, up_add_nb2 = 0, gt_add_nb1 = 0, gt_add_nb2 = 0;
    if (!check_add(up_add_ext, up_add_ptr, up_add_nb1, up_add_nb2) ||
        !check_add(gate_add_ext, gt_add_ptr, gt_add_nb1, gt_add_nb2)) {
        return false;
    }
    const ggml_tensor * up_p   = up_qtip->src[0];
    const ggml_tensor * up_s   = up_qtip->src[1];
    const ggml_tensor * up_i   = up_qtip->src[2];
    const ggml_tensor * up_cb  = up_qtip->src[3];
    const ggml_tensor * x      = up_qtip->src[4];
    const ggml_tensor * ids    = up_qtip->src[5];

    const ggml_tensor * gt_p   = gate_qtip->src[0];
    const ggml_tensor * gt_s   = gate_qtip->src[1];
    const ggml_tensor * gt_i   = gate_qtip->src[2];
    const ggml_tensor * gt_cb  = gate_qtip->src[3];
    if (gate_qtip->src[4] != x || gate_qtip->src[5] != ids) {
        return false;
    }
    if (nqf_tensors_overlap(dst, x) || nqf_tensors_overlap(dst, ids)) {
        return false;
    }

    int32_t up_params[4] = { 0, 0, 0, 0 };
    int32_t gt_params[4] = { 0, 0, 0, 0 };
    memcpy(up_params, up_qtip->op_params, sizeof(up_params));
    memcpy(gt_params, gate_qtip->op_params, sizeof(gt_params));
    if (up_params[0] != gt_params[0] || up_params[1] != gt_params[1] ||
        up_params[2] != gt_params[2] || up_params[3] != gt_params[3]) {
        return false;
    }
    const int32_t d_in       = up_params[0];
    const int32_t L          = up_params[1];
    const int32_t R          = up_params[2];
    const int32_t group_size = up_params[3];

    const int64_t d_out    = dst->ne[0];
    const int64_t n_used   = dst->ne[1];
    const int64_t n_tok    = dst->ne[2];
    const int64_t n_x      = x->ne[1];
    const int64_t n_expert = up_p->ne[2];
    const int64_t n_pairs  = n_used * n_tok;
    if (gt_p->ne[2] != n_expert || d_out * n_pairs <= 0) {
        return false;
    }

    // Only fuse ungrouped small-batch regime; larger batches use WMMA/grouped GEMM per projection.
    const bool use_grouped = (n_tok >= 2) && (n_pairs >= n_expert * 2) && (n_expert <= 65535);
    const bool is_r4       = (R == 4);
    if (use_grouped || L != 10 || (R != 2 && R != 4) || n_pairs > 65535 ||
        (!is_r4 && ((group_size & 15) != 0 || (d_in & 15) != 0)) ||
        ( is_r4 && ((group_size &  7) != 0 || (d_in &  7) != 0))) {
        return false;
    }

    const int64_t n_groups        = d_in / group_size;
    const int32_t words_per_group = is_r4 ? (group_size >> 3) : (group_size >> 4);
    const int64_t total_words     = is_r4 ? ((int64_t) d_in >> 3) : ((int64_t) d_in >> 4);
    const bool    use_sw32        = (n_groups > 16) || ((total_words >= (is_r4 ? 64 : 128)) && ((words_per_group & 1) == 0));
    const int     sub_warp        = use_sw32 ? WARP_SIZE : 16;

    int32_t slices_shift = 0;
    if (n_groups < sub_warp) {
        while ((n_groups << (slices_shift + 1)) <= sub_warp &&
               (words_per_group % (1 << (slices_shift + 1))) == 0) {
            ++slices_shift;
        }
    }
    const int32_t slice_words = words_per_group >> slices_shift;
    const int64_t n_slices    = n_groups << slices_shift;
    const bool    sw_valid    = is_r4 ? (slice_words == 4 || slice_words == 8)
                                      : (slice_words == 2 || slice_words == 4);
    if (n_slices != sub_warp || !sw_valid) {
        return false;
    }

    const size_t shmem_2cb_base = 2u * 1024u * sizeof(float);
    const size_t shmem_2cb_r4   = shmem_2cb_base + ((is_r4 && slice_words == 8) ? (128u * 2u * sizeof(uint4)) : 0u);
    const size_t shmem_2cb      = is_r4 ? shmem_2cb_r4 : shmem_2cb_base;
    if (shmem_2cb > ggml_cuda_info().devices[ggml_cuda_get_device()].smpb) {
        return false;
    }

    auto p_align = [&](const ggml_tensor * p) -> bool {
        const uintptr_t mask = (is_r4 || slice_words == 4) ? 15u : 7u;
        return ((((uintptr_t) p->data) & mask) == 0) && ((p->nb[1] & mask) == 0) && ((p->nb[2] & mask) == 0);
    };
    const bool x_vec4_ok = ((((uintptr_t) x->data) & 15) == 0) && ((x->nb[1] & 15) == 0) && ((x->nb[2] & 15) == 0);
    if (!p_align(up_p) || !p_align(gt_p) || !x_vec4_ok) {
        return false;
    }

    auto extract_csr = [&](const ggml_tensor * csr,
                           const int32_t *& rp, const int32_t *& ci, const char *& val, bool & f16) -> bool {
        rp = nullptr; ci = nullptr; val = nullptr; f16 = false;
        if (!csr) return true;
        if (csr->op != GGML_OP_SPARSE_CSR_MUL_MAT_ID ||
            csr->type != GGML_TYPE_F32 || csr->nb[0] != sizeof(float) ||
            csr->ne[0] != d_out || csr->ne[1] != n_used || csr->ne[2] != n_tok || csr->ne[3] != 1 ||
            csr->src[0]->type != GGML_TYPE_I32 || csr->src[1]->type != GGML_TYPE_I32 ||
            (csr->src[2]->type != GGML_TYPE_F16 && csr->src[2]->type != GGML_TYPE_F32) ||
            csr->src[3] != x || csr->src[4] != ids ||
            csr->src[0]->ne[0] != n_expert * d_out + 1 ||
            csr->src[1]->ne[0] != csr->src[2]->ne[0] ||
            !ggml_is_contiguous(csr->src[0]) || !ggml_is_contiguous(csr->src[1]) || !ggml_is_contiguous(csr->src[2])) {
            return false;
        }
        rp  = (const int32_t *) csr->src[0]->data;
        ci  = (const int32_t *) csr->src[1]->data;
        val = (const char *)    csr->src[2]->data;
        f16 = (csr->src[2]->type == GGML_TYPE_F16);
        return true;
    };
    const int32_t * up_csr_rp, * up_csr_ci, * gt_csr_rp, * gt_csr_ci;
    const char    * up_csr_val, * gt_csr_val;
    bool            up_csr_f16, gt_csr_f16;
    if (!extract_csr(up_csr, up_csr_rp, up_csr_ci, up_csr_val, up_csr_f16) ||
        !extract_csr(gate_csr, gt_csr_rp, gt_csr_ci, gt_csr_val, gt_csr_f16)) {
        return false;
    }

    auto extract_bias = [&](const ggml_tensor * b, const char *& ptr, size_t & nb1) -> bool {
        ptr = nullptr; nb1 = 0;
        if (!b) return true;
        if (b->type != GGML_TYPE_F32 || b->nb[0] != sizeof(float) ||
            b->ne[0] != d_out || b->ne[1] != n_expert || b->ne[2] != 1 || b->ne[3] != 1) {
            return false;
        }
        ptr = (const char *) b->data;
        nb1 = b->nb[1];
        return true;
    };
    const char * up_b_ptr, * gt_b_ptr;
    size_t       up_b_nb1, gt_b_nb1;
    if (!extract_bias(up_bias, up_b_ptr, up_b_nb1) || !extract_bias(gate_bias, gt_b_ptr, gt_b_nb1)) {
        return false;
    }

    auto extract_se = [&](const ggml_tensor * ids_t, const ggml_tensor * w_t,
                          const int32_t *& ids_p, int32_t & n_se, const char *& w_p,
                          size_t & nb1, size_t & nb2, int & kind) -> bool {
        ids_p = nullptr; n_se = 0; w_p = nullptr; nb1 = 0; nb2 = 0; kind = NQF_SE_NONE;
        if (!ids_t && !w_t) return true;
        if (!ids_t || !w_t ||
            ids_t->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids_t) ||
            ids_t->ne[1] != 1 || ids_t->ne[2] != 1 || ids_t->ne[3] != 1 ||
            ids_t->ne[0] <= 0 || ids_t->ne[0] > 16 ||
            (w_t->type != GGML_TYPE_Q4_K && w_t->type != GGML_TYPE_Q8_0) ||
            w_t->ne[0] != d_in || w_t->ne[1] != d_out || w_t->ne[2] != ids_t->ne[0] || w_t->ne[3] != 1 ||
            (w_t->type == GGML_TYPE_Q4_K && (d_in % QK_K) != 0) ||
            (w_t->type == GGML_TYPE_Q8_0 && (d_in % QK8_0) != 0)) {
            return false;
        }
        ids_p = (const int32_t *) ids_t->data;
        n_se  = (int32_t) ids_t->ne[0];
        w_p   = (const char *) w_t->data;
        nb1   = w_t->nb[1];
        nb2   = w_t->nb[2];
        kind  = (w_t->type == GGML_TYPE_Q8_0) ? NQF_SE_Q8_0 : NQF_SE_Q4_K;
        return true;
    };
    const int32_t * up_se_ids_p, * gt_se_ids_p;
    int32_t         up_n_se, gt_n_se;
    const char    * up_se_w_p, * gt_se_w_p;
    size_t          up_se_nb1, up_se_nb2, gt_se_nb1, gt_se_nb2;
    int             up_se_kind, gt_se_kind;
    if (!extract_se(up_se_ids, up_se_weights, up_se_ids_p, up_n_se, up_se_w_p, up_se_nb1, up_se_nb2, up_se_kind) ||
        !extract_se(gate_se_ids, gate_se_weights, gt_se_ids_p, gt_n_se, gt_se_w_p, gt_se_nb1, gt_se_nb2, gt_se_kind)) {
        return false;
    }
    if (up_se_kind != NQF_SE_NONE && gt_se_kind != NQF_SE_NONE && up_se_kind != gt_se_kind) {
        return false;
    }
    const int se_kind = (up_se_kind != NQF_SE_NONE) ? up_se_kind : gt_se_kind;

    constexpr int BLOCK_THREADS = 128;
    if (is_r4) {
        auto launch_r4 = [&](auto sw_tag, auto slice_tag, auto se_tag) {
            constexpr int SUB_WARP       = decltype(sw_tag)::value;
            constexpr int SLICE_WORDS    = decltype(slice_tag)::value;
            constexpr int SE_KIND        = decltype(se_tag)::value;
            constexpr int ROWS_PER_BLOCK = (BLOCK_THREADS / SUB_WARP) * 2;
            const dim3    grid((unsigned) ((d_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) n_pairs);
            nqf_qtip_mul_mat_id_r4_gate_up_swiglu_l10_kernel<SUB_WARP, SLICE_WORDS, SE_KIND><<<grid, BLOCK_THREADS, shmem_2cb, ctx.stream()>>>(
                (const char *) up_p->data, (const char *) up_s->data, (const char *) up_i->data, (const float *) up_cb->data,
                up_p->nb[1], up_p->nb[2], up_s->nb[1], up_s->nb[2], up_i->nb[1], up_i->nb[2],
                up_csr_rp, up_csr_ci, up_csr_val, up_csr_f16, up_b_ptr, up_b_nb1,
                up_se_ids_p, up_n_se, up_se_w_p, up_se_nb1, up_se_nb2,
                (const char *) gt_p->data, (const char *) gt_s->data, (const char *) gt_i->data, (const float *) gt_cb->data,
                gt_p->nb[1], gt_p->nb[2], gt_s->nb[1], gt_s->nb[2], gt_i->nb[1], gt_i->nb[2],
                gt_csr_rp, gt_csr_ci, gt_csr_val, gt_csr_f16, gt_b_ptr, gt_b_nb1,
                gt_se_ids_p, gt_n_se, gt_se_w_p, gt_se_nb1, gt_se_nb2,
                (const char *) x->data, (const char *) ids->data, (char *) dst->data,
                d_in, d_out, n_used, n_x, n_expert, slices_shift,
                x->nb[1], x->nb[2], ids->nb[0], ids->nb[1], dst->nb[1], dst->nb[2],
                up_add_ptr, up_add_nb1, up_add_nb2, gt_add_ptr, gt_add_nb1, gt_add_nb2);
        };
        auto dispatch_se_r4 = [&](auto sw_tag, auto slice_tag) {
            if (se_kind == NQF_SE_NONE) {
                launch_r4(sw_tag, slice_tag, std::integral_constant<int, NQF_SE_NONE>{});
            } else if (se_kind == NQF_SE_Q8_0) {
                launch_r4(sw_tag, slice_tag, std::integral_constant<int, NQF_SE_Q8_0>{});
            } else {
                launch_r4(sw_tag, slice_tag, std::integral_constant<int, NQF_SE_Q4_K>{});
            }
        };
        if (!use_sw32) {
            if (slice_words == 4) {
                dispatch_se_r4(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{});
            } else {
                dispatch_se_r4(std::integral_constant<int, 16>{}, std::integral_constant<int, 8>{});
            }
        } else {
            if (slice_words == 4) {
                dispatch_se_r4(std::integral_constant<int, WARP_SIZE>{}, std::integral_constant<int, 4>{});
            } else {
                dispatch_se_r4(std::integral_constant<int, WARP_SIZE>{}, std::integral_constant<int, 8>{});
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    auto launch = [&](auto sw_tag, auto slice_tag, auto se_tag) {
        constexpr int SUB_WARP       = decltype(sw_tag)::value;
        constexpr int SLICE_WORDS    = decltype(slice_tag)::value;
        constexpr int SE_KIND        = decltype(se_tag)::value;
        constexpr int ROWS_PER_BLOCK = (BLOCK_THREADS / SUB_WARP) * 2;
        const dim3    grid((unsigned) ((d_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) n_pairs);
        nqf_qtip_mul_mat_id_r2_gate_up_swiglu_l10_kernel<SUB_WARP, SLICE_WORDS, SE_KIND><<<grid, BLOCK_THREADS, shmem_2cb, ctx.stream()>>>(
            (const char *) up_p->data, (const char *) up_s->data, (const char *) up_i->data, (const float *) up_cb->data,
            up_p->nb[1], up_p->nb[2], up_s->nb[1], up_s->nb[2], up_i->nb[1], up_i->nb[2],
            up_csr_rp, up_csr_ci, up_csr_val, up_csr_f16, up_b_ptr, up_b_nb1,
            up_se_ids_p, up_n_se, up_se_w_p, up_se_nb1, up_se_nb2,
            (const char *) gt_p->data, (const char *) gt_s->data, (const char *) gt_i->data, (const float *) gt_cb->data,
            gt_p->nb[1], gt_p->nb[2], gt_s->nb[1], gt_s->nb[2], gt_i->nb[1], gt_i->nb[2],
            gt_csr_rp, gt_csr_ci, gt_csr_val, gt_csr_f16, gt_b_ptr, gt_b_nb1,
            gt_se_ids_p, gt_n_se, gt_se_w_p, gt_se_nb1, gt_se_nb2,
            (const char *) x->data, (const char *) ids->data, (char *) dst->data,
            d_in, d_out, n_used, n_x, n_expert, slices_shift,
            x->nb[1], x->nb[2], ids->nb[0], ids->nb[1], dst->nb[1], dst->nb[2],
            up_add_ptr, up_add_nb1, up_add_nb2, gt_add_ptr, gt_add_nb1, gt_add_nb2);
    };
    auto dispatch_se = [&](auto sw_tag, auto slice_tag) {
        if (se_kind == NQF_SE_NONE) {
            launch(sw_tag, slice_tag, std::integral_constant<int, NQF_SE_NONE>{});
        } else if (se_kind == NQF_SE_Q8_0) {
            launch(sw_tag, slice_tag, std::integral_constant<int, NQF_SE_Q8_0>{});
        } else {
            launch(sw_tag, slice_tag, std::integral_constant<int, NQF_SE_Q4_K>{});
        }
    };
    if (!use_sw32) {
        if (slice_words == 2) {
            dispatch_se(std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{});
        } else {
            dispatch_se(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{});
        }
    } else {
        if (slice_words == 2) {
            dispatch_se(std::integral_constant<int, WARP_SIZE>{}, std::integral_constant<int, 2>{});
        } else {
            dispatch_se(std::integral_constant<int, WARP_SIZE>{}, std::integral_constant<int, 4>{});
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_op_qtip_mul_mat_id_down_w_res(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * qtip_node,
        const ggml_tensor         * csr_node,
        const ggml_tensor         * bias_src,
        const ggml_tensor         * se_ids,
        const ggml_tensor         * se_weights,
        const ggml_tensor         * weights,
        const ggml_tensor         * hb,
        const ggml_tensor         * hs,
        const ggml_tensor         * res,
        const ggml_tensor         * rb,
        const ggml_tensor         * rs,
        ggml_tensor               * dst) {
    if (!qtip_node || !weights || !hs || !res || !rb || !rs || !dst ||
        !ggml_cuda_qtip_mul_mat_id_supported(qtip_node)) {
        return false;
    }
    const int64_t d_out  = qtip_node->ne[0];
    const int64_t n_used = qtip_node->ne[1];
    const int64_t n_tok  = qtip_node->ne[2];
    if (n_used != 1 || n_tok <= 0 || n_tok > 65535 ||
        dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float) ||
        dst->ne[0] != d_out || dst->ne[1] != n_tok || dst->ne[2] != 1 || dst->ne[3] != 1 ||
        res->type != GGML_TYPE_F32 || res->nb[0] != sizeof(float) ||
        res->ne[0] != d_out || res->ne[1] != n_tok || res->ne[2] != 1 || res->ne[3] != 1 ||
        weights->type != GGML_TYPE_F32 || weights->ne[0] != 1 || weights->ne[1] != 1 || weights->ne[2] != n_tok) {
        return false;
    }
    const ggml_tensor * packed_bits = qtip_node->src[0];
    const ggml_tensor * scales      = qtip_node->src[1];
    const ggml_tensor * init_states = qtip_node->src[2];
    const ggml_tensor * codebook    = qtip_node->src[3];
    const ggml_tensor * x           = qtip_node->src[4];
    const ggml_tensor * ids         = qtip_node->src[5];
    if (nqf_tensors_overlap(dst, x) || nqf_tensors_overlap(dst, ids) ||
        nqf_tensors_overlap(dst, weights) ||
        (dst->data != res->data && nqf_tensors_overlap(dst, res))) {
        return false;
    }

    int32_t params[4] = { 0, 0, 0, 0 };
    memcpy(params, qtip_node->op_params, sizeof(params));
    const int32_t d_in       = params[0];
    const int32_t L          = params[1];
    const int32_t R          = params[2];
    const int32_t group_size = params[3];
    const int64_t n_expert   = packed_bits->ne[2];

    const bool use_grouped = (n_tok >= 2) && (n_tok >= n_expert * 2) && (n_expert <= 65535);
    const bool is_r4       = (R == 4);
    if (use_grouped || L != 10 || (R != 2 && R != 4) ||
        (!is_r4 && ((group_size & 15) != 0 || (d_in & 15) != 0)) ||
        ( is_r4 && ((group_size &  7) != 0 || (d_in &  7) != 0))) {
        return false;
    }
    const size_t shmem_cb = 1024u * sizeof(float);
    if (shmem_cb > ggml_cuda_info().devices[ggml_cuda_get_device()].smpb) {
        return false;
    }

    const int64_t n_groups        = d_in / group_size;
    const int32_t words_per_group = is_r4 ? (group_size >> 3) : (group_size >> 4);
    const int64_t total_words     = is_r4 ? ((int64_t) d_in >> 3) : ((int64_t) d_in >> 4);
    const bool    use_sw32        = (n_groups > 16) || ((total_words >= (is_r4 ? 64 : 128)) && ((words_per_group & 1) == 0));
    const int     sub_warp        = use_sw32 ? WARP_SIZE : 16;

    int32_t slices_shift = 0;
    if (n_groups < sub_warp) {
        while ((n_groups << (slices_shift + 1)) <= sub_warp &&
               (words_per_group % (1 << (slices_shift + 1))) == 0) {
            ++slices_shift;
        }
    }
    const int32_t   slice_words = words_per_group >> slices_shift;
    const int64_t   n_slices    = n_groups << slices_shift;
    const bool      sw_valid    = is_r4 ? (slice_words == 4 || slice_words == 8)
                                        : (slice_words == 2 || slice_words == 4);
    const uintptr_t p_mask      = (is_r4 || slice_words == 4) ? 15u : 7u;
    const bool      p_align_ok  = ((((uintptr_t) packed_bits->data) & p_mask) == 0) &&
                                  ((packed_bits->nb[1] & p_mask) == 0) && ((packed_bits->nb[2] & p_mask) == 0);
    const bool      x_vec4_ok   = ((((uintptr_t) x->data) & 15) == 0) && ((x->nb[2] & 15) == 0);
    if (n_slices != sub_warp || !sw_valid || !p_align_ok || !x_vec4_ok) {
        return false;
    }

    const int32_t * csr_rp = nullptr;
    const int32_t * csr_ci = nullptr;
    const char    * csr_v  = nullptr;
    bool            csr_f16 = false;
    if (csr_node != nullptr) {
        if (csr_node->op != GGML_OP_SPARSE_CSR_MUL_MAT_ID ||
            csr_node->type != GGML_TYPE_F32 || csr_node->nb[0] != sizeof(float) ||
            csr_node->ne[0] != d_out || csr_node->ne[1] != 1 || csr_node->ne[2] != n_tok || csr_node->ne[3] != 1 ||
            csr_node->src[0]->type != GGML_TYPE_I32 || csr_node->src[1]->type != GGML_TYPE_I32 ||
            (csr_node->src[2]->type != GGML_TYPE_F16 && csr_node->src[2]->type != GGML_TYPE_F32) ||
            csr_node->src[3] != x || csr_node->src[4] != ids ||
            csr_node->src[0]->ne[0] != n_expert * d_out + 1 ||
            csr_node->src[1]->ne[0] != csr_node->src[2]->ne[0] ||
            !ggml_is_contiguous(csr_node->src[0]) || !ggml_is_contiguous(csr_node->src[1]) ||
            !ggml_is_contiguous(csr_node->src[2])) {
            return false;
        }
        csr_rp  = (const int32_t *) csr_node->src[0]->data;
        csr_ci  = (const int32_t *) csr_node->src[1]->data;
        csr_v   = (const char *)    csr_node->src[2]->data;
        csr_f16 = (csr_node->src[2]->type == GGML_TYPE_F16);
    }

    const char * bias_ptr = nullptr;
    size_t       bias_nb1 = 0;
    if (bias_src != nullptr) {
        if (bias_src->type != GGML_TYPE_F32 || bias_src->nb[0] != sizeof(float) ||
            bias_src->ne[0] != d_out || bias_src->ne[1] != n_expert || bias_src->ne[2] != 1 || bias_src->ne[3] != 1) {
            return false;
        }
        bias_ptr = (const char *) bias_src->data;
        bias_nb1 = bias_src->nb[1];
    }

    const int32_t * se_ids_ptr = nullptr;
    int32_t         n_se       = 0;
    const char    * se_w_ptr   = nullptr;
    size_t          se_nb1     = 0;
    size_t          se_nb2     = 0;
    int             se_kind    = NQF_SE_NONE;
    if (se_ids != nullptr || se_weights != nullptr) {
        if (!se_ids || !se_weights ||
            se_ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(se_ids) ||
            se_ids->ne[1] != 1 || se_ids->ne[2] != 1 || se_ids->ne[3] != 1 ||
            se_ids->ne[0] <= 0 || se_ids->ne[0] > 16 ||
            (se_weights->type != GGML_TYPE_Q4_K && se_weights->type != GGML_TYPE_Q8_0) ||
            se_weights->ne[0] != d_in || se_weights->ne[1] != d_out ||
            se_weights->ne[2] != se_ids->ne[0] || se_weights->ne[3] != 1 ||
            (se_weights->type == GGML_TYPE_Q4_K && (d_in % QK_K) != 0) ||
            (se_weights->type == GGML_TYPE_Q8_0 && (d_in % QK8_0) != 0)) {
            return false;
        }
        se_ids_ptr = (const int32_t *) se_ids->data;
        n_se       = (int32_t) se_ids->ne[0];
        se_w_ptr   = (const char *) se_weights->data;
        se_nb1     = se_weights->nb[1];
        se_nb2     = se_weights->nb[2];
        se_kind    = (se_weights->type == GGML_TYPE_Q8_0) ? NQF_SE_Q8_0 : NQF_SE_Q4_K;
    }

    const size_t se_q8_shmem_dn = (se_kind == NQF_SE_Q8_0 && d_in <= 4096)
        ? ((size_t) (d_in >> 2) * sizeof(int) + (size_t) (d_in / QK8_0) * sizeof(float))
        : 0u;
    const size_t shmem_cb_r4    = 1024u * sizeof(float) + ((is_r4 && slice_words == 8) ? (128u * 2u * sizeof(uint4)) : 0u);
    const size_t shmem_cb_launch = std::max<size_t>(is_r4 ? shmem_cb_r4 : shmem_cb, se_q8_shmem_dn);
    if (shmem_cb_launch > ggml_cuda_info().devices[ggml_cuda_get_device()].smpb) {
        return false;
    }

    constexpr int BLOCK_THREADS = 128;
    const bool hb_vec = (hb != nullptr && hb->ne[0] > 1);
    const bool hs_vec = (hs->ne[0] > 1);
    const bool rb_vec = (rb->ne[0] > 1);
    const bool rs_vec = (rs->ne[0] > 1);
    if (is_r4) {
        auto launch_r4 = [&](auto sw_tag, auto slice_tag, auto se_tag) {
            constexpr int SUB_WARP       = decltype(sw_tag)::value;
            constexpr int SLICE_WORDS    = decltype(slice_tag)::value;
            constexpr int SE_KIND        = decltype(se_tag)::value;
            constexpr int ROWS_PER_BLOCK = (BLOCK_THREADS / SUB_WARP) * 2;
            const dim3    grid((unsigned) ((d_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) n_tok);
            nqf_qtip_mul_mat_id_r4_down_w_res_l10_kernel<SUB_WARP, SLICE_WORDS, SE_KIND><<<grid, BLOCK_THREADS, shmem_cb_launch, ctx.stream()>>>(
                (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                (const float *) codebook->data, (const char *) x->data, (const char *) ids->data,
                (const char *) weights->data,
                hb ? (const float *) hb->data : nullptr, hb_vec,
                (const float *) hs->data, hs_vec,
                (const char *) res->data,
                (const float *) rb->data, rb_vec,
                (const float *) rs->data, rs_vec,
                (char *) dst->data,
                d_in, d_out, n_expert, slices_shift,
                packed_bits->nb[1], packed_bits->nb[2], scales->nb[1], scales->nb[2],
                init_states->nb[1], init_states->nb[2], x->nb[2], ids->nb[1],
                weights->nb[2], res->nb[1], dst->nb[1],
                csr_rp, csr_ci, csr_v, csr_f16, bias_ptr, bias_nb1,
                se_ids_ptr, n_se, se_w_ptr, se_nb1, se_nb2);
        };
        auto dispatch_se_r4 = [&](auto sw_tag, auto slice_tag) {
            if (se_kind == NQF_SE_NONE) {
                launch_r4(sw_tag, slice_tag, std::integral_constant<int, NQF_SE_NONE>{});
            } else if (se_kind == NQF_SE_Q8_0) {
                launch_r4(sw_tag, slice_tag, std::integral_constant<int, NQF_SE_Q8_0>{});
            } else {
                launch_r4(sw_tag, slice_tag, std::integral_constant<int, NQF_SE_Q4_K>{});
            }
        };
        if (!use_sw32) {
            if (slice_words == 4) {
                dispatch_se_r4(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{});
            } else {
                dispatch_se_r4(std::integral_constant<int, 16>{}, std::integral_constant<int, 8>{});
            }
        } else {
            if (slice_words == 4) {
                dispatch_se_r4(std::integral_constant<int, WARP_SIZE>{}, std::integral_constant<int, 4>{});
            } else {
                dispatch_se_r4(std::integral_constant<int, WARP_SIZE>{}, std::integral_constant<int, 8>{});
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    auto launch = [&](auto sw_tag, auto slice_tag, auto se_tag) {
        constexpr int SUB_WARP       = decltype(sw_tag)::value;
        constexpr int SLICE_WORDS    = decltype(slice_tag)::value;
        constexpr int SE_KIND        = decltype(se_tag)::value;
        constexpr int ROWS_PER_BLOCK = (BLOCK_THREADS / SUB_WARP) * 2;
        const dim3    grid((unsigned) ((d_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) n_tok);
        nqf_qtip_mul_mat_id_r2_down_w_res_l10_kernel<SUB_WARP, SLICE_WORDS, SE_KIND><<<grid, BLOCK_THREADS, shmem_cb, ctx.stream()>>>(
            (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
            (const float *) codebook->data, (const char *) x->data, (const char *) ids->data,
            (const char *) weights->data,
            hb ? (const float *) hb->data : nullptr, hb_vec,
            (const float *) hs->data, hs_vec,
            (const char *) res->data,
            (const float *) rb->data, rb_vec,
            (const float *) rs->data, rs_vec,
            (char *) dst->data,
            d_in, d_out, n_expert, slices_shift,
            packed_bits->nb[1], packed_bits->nb[2], scales->nb[1], scales->nb[2],
            init_states->nb[1], init_states->nb[2], x->nb[2], ids->nb[1],
            weights->nb[2], res->nb[1], dst->nb[1],
            csr_rp, csr_ci, csr_v, csr_f16, bias_ptr, bias_nb1,
            se_ids_ptr, n_se, se_w_ptr, se_nb1, se_nb2);
    };
    auto dispatch_se = [&](auto sw_tag, auto slice_tag) {
        if (se_kind == NQF_SE_NONE) {
            launch(sw_tag, slice_tag, std::integral_constant<int, NQF_SE_NONE>{});
        } else if (se_kind == NQF_SE_Q8_0) {
            launch(sw_tag, slice_tag, std::integral_constant<int, NQF_SE_Q8_0>{});
        } else {
            launch(sw_tag, slice_tag, std::integral_constant<int, NQF_SE_Q4_K>{});
        }
    };
    if (!use_sw32) {
        if (slice_words == 2) {
            dispatch_se(std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{});
        } else {
            dispatch_se(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{});
        }
    } else {
        if (slice_words == 2) {
            dispatch_se(std::integral_constant<int, WARP_SIZE>{}, std::integral_constant<int, 2>{});
        } else {
            dispatch_se(std::integral_constant<int, WARP_SIZE>{}, std::integral_constant<int, 4>{});
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void ggml_cuda_op_qtip_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_qtip_mul_mat_id_supported(dst));
    if (ggml_cuda_op_qtip_mul_mat_id_fused(ctx, dst, nullptr, nullptr, dst)) {
        return;
    }

    const ggml_tensor * packed_bits = dst->src[0];
    const ggml_tensor * scales      = dst->src[1];
    const ggml_tensor * init_states = dst->src[2];
    const ggml_tensor * codebook    = dst->src[3];
    const ggml_tensor * x           = dst->src[4];
    const ggml_tensor * ids         = dst->src[5];

    int32_t params[4] = { 0, 0, 0, 0 };
    memcpy(params, dst->op_params, sizeof(params));
    const int32_t d_in       = params[0];
    const int32_t L          = params[1];
    const int32_t R          = params[2];
    const int32_t group_size = params[3];

    const int64_t d_out       = dst->ne[0];
    const int64_t n_used      = dst->ne[1];
    const int64_t n_tok       = dst->ne[2];
    const int64_t n_x         = x->ne[1];
    const int64_t n_expert    = packed_bits->ne[2];
    const int64_t total_warps = d_out * n_used * n_tok;
    if (total_warps <= 0) {
        return;
    }

    constexpr int WARPS_PER_BLOCK = 4;
    const dim3    block(WARPS_PER_BLOCK * WARP_SIZE);
    const dim3    grid((unsigned) ((total_warps + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK));
    const size_t  shmem = ((size_t) 1u << (unsigned) L) * sizeof(float);

    nqf_qtip_mul_mat_id_kernel<<<grid, block, shmem, ctx.stream()>>>(
        (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
        (const float *) codebook->data, (const char *) x->data, (const char *) ids->data, (char *) dst->data,
        d_in, d_out, n_used, n_tok, n_x, n_expert, L, R, group_size,
        packed_bits->nb[1], packed_bits->nb[2], scales->nb[1], scales->nb[2],
        init_states->nb[1], init_states->nb[2], x->nb[1], x->nb[2],
        ids->nb[0], ids->nb[1], dst->nb[1], dst->nb[2]);
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// GGML_OP_TUCKER_CONTRACT:
//   Mode 0: Direct core contraction z_core[o, s, t] = sc[e] * sum_k ue[k, e] * dot(core[:, o, k], z_in[:, xs, t])
//           Supports F16, F32, and Q8_0 cores; optional u_e (nullptr -> direct core[:,:,e]); optional scale.
//   Mode 1: Prefill mode-3/4 reduction z_core[o, s, t] = sc[e] * sum_k ue[k, e] * all_c[o + k*r_out, xs, t]
//           Eliminates global transpose + ggml_cont + tiny-K batched GEMM.
// ============================================================================

static __device__ __forceinline__ float tucker_read_f32_or_f16(const char * base, bool is_f16, int64_t idx) {
    return is_f16 ? __half2float(((const half *) base)[idx]) : ((const float *) base)[idx];
}

template <int CORE_KIND, bool USE_SMEM_Z, bool USE_SMEM_UE>
static __global__ void nqf_tucker_core_direct_kernel(
        const char * __restrict__ core,
        const char * __restrict__ z_in,
        const char * __restrict__ ids,
        const char * __restrict__ u_e,
        const char * __restrict__ scale,
        char       * __restrict__ dst,
        int64_t                   r_in,
        int64_t                   r_out,
        int64_t                   r_e,
        int64_t                   n_expert,
        int64_t                   n_used,
        int64_t                   n_x,
        int64_t                   pair0,
        size_t                    core_nb1,
        size_t                    core_nb2,
        size_t                    z_nb1,
        size_t                    z_nb2,
        size_t                    ids_nb0,
        size_t                    ids_nb1,
        size_t                    ue_nb1,
        bool                      ue_f16,
        bool                      scale_f16,
        size_t                    dst_nb1,
        size_t                    dst_nb2) {
    // CORE_KIND: 0 = F16, 1 = F32, 2 = Q8_0
    constexpr int ROWS_PER_BLK = 4;
    const int64_t pair  = pair0 + (int64_t) blockIdx.y;
    const int64_t s     = pair % n_used;
    const int64_t t     = pair / n_used;
    const int     lane  = (int) threadIdx.x;
    const int     warp  = (int) threadIdx.y;
    const int     tid   = warp * WARP_SIZE + lane;
    const int     nth   = ROWS_PER_BLK * WARP_SIZE;
    const int64_t o     = (int64_t) blockIdx.x * ROWS_PER_BLK + warp;

    const int32_t e     = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
    float *       dst_p = (float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2);

    if (e < 0 || e >= n_expert) {
        if (lane == 0 && o < r_out) {
            dst_p[o] = 0.0f;
        }
        return;
    }
    const float sc = scale ? tucker_read_f32_or_f16(scale, scale_f16, e) : 1.0f;
    if (sc == 0.0f) {
        if (lane == 0 && o < r_out) {
            dst_p[o] = 0.0f;
        }
        return;
    }

    const int64_t xs    = (n_x == 1) ? 0 : s;
    const float * z_col = (const float *) (z_in + (size_t) xs * z_nb1 + (size_t) t * z_nb2);
    const char  * ue_e  = u_e ? (u_e + (size_t) e * ue_nb1) : nullptr;

    extern __shared__ float smem[];
    float * s_z  = smem;
    float * s_ue = USE_SMEM_Z ? (smem + r_in) : smem;

    if constexpr (USE_SMEM_Z) {
        for (int64_t i = tid; i < r_in; i += nth) {
            s_z[i] = z_col[i];
        }
    }
    if constexpr (USE_SMEM_UE) {
        if (ue_e != nullptr) {
            for (int64_t k = tid; k < r_e; k += nth) {
                s_ue[k] = tucker_read_f32_or_f16(ue_e, ue_f16, k);
            }
        }
    }
    if constexpr (USE_SMEM_Z || USE_SMEM_UE) {
        __syncthreads();
    }

    if (o >= r_out) {
        return;
    }

    const float * z_src = USE_SMEM_Z ? s_z : z_col;

    auto dot_slice = [&](int64_t k_slice) -> float {
        const char * row_p = core + (size_t) o * core_nb1 + (size_t) k_slice * core_nb2;
        float acc = 0.0f;
        if constexpr (CORE_KIND == 0) {
            // F16: vectorized half2 loads when r_in is even and aligned
            if ((r_in & 1) == 0 && ((((uintptr_t) row_p) & 3) == 0)) {
                const half2 * w2 = (const half2 *) row_p;
                const int64_t n2 = r_in >> 1;
                for (int64_t i = lane; i < n2; i += WARP_SIZE) {
                    const float2 wf = __half22float2(w2[i]);
                    acc = fmaf(wf.x, z_src[2 * i], fmaf(wf.y, z_src[2 * i + 1], acc));
                }
            } else {
                const half * w = (const half *) row_p;
                for (int64_t i = lane; i < r_in; i += WARP_SIZE) {
                    acc = fmaf(__half2float(w[i]), z_src[i], acc);
                }
            }
        } else if constexpr (CORE_KIND == 1) {
            const float * w = (const float *) row_p;
            for (int64_t i = lane; i < r_in; i += WARP_SIZE) {
                acc = fmaf(w[i], z_src[i], acc);
            }
        } else {
            // Q8_0: 32-element blocks
            const block_q8_0 * blks = (const block_q8_0 *) row_p;
            const int64_t nb = r_in / QK8_0;
            for (int64_t b = lane; b < nb; b += WARP_SIZE) {
                const float d = __half2float(blks[b].d);
                const int8_t * qs = blks[b].qs;
                const float * zb = z_src + b * QK8_0;
                float bacc = 0.0f;
                #pragma unroll
                for (int j = 0; j < QK8_0; ++j) {
                    bacc = fmaf((float) qs[j], zb[j], bacc);
                }
                acc = fmaf(d, bacc, acc);
            }
        }
        return acc;
    };

    float sum = 0.0f;
    if (ue_e == nullptr) {
        sum = dot_slice(e);
    } else {
        for (int64_t k = 0; k < r_e; ++k) {
            const float uk = USE_SMEM_UE ? s_ue[k] : tucker_read_f32_or_f16(ue_e, ue_f16, k);
            if (uk != 0.0f) {
                sum = fmaf(uk, dot_slice(k), sum);
            }
        }
    }

    sum = warp_reduce_sum<WARP_SIZE>(sum);
    if (lane == 0) {
        dst_p[o] = sum * sc;
    }
}

template <bool USE_SMEM_UE>
static __global__ void nqf_tucker_mode3_reduce_kernel(
        const char * __restrict__ all_c,
        const char * __restrict__ u_e,
        const char * __restrict__ ids,
        const char * __restrict__ scale,
        char       * __restrict__ dst,
        int64_t                   r_out,
        int64_t                   r_e,
        int64_t                   n_expert,
        int64_t                   n_used,
        int64_t                   n_x,
        int64_t                   pair0,
        size_t                    c_nb1,
        size_t                    c_nb2,
        size_t                    ue_nb1,
        bool                      ue_f16,
        size_t                    ids_nb0,
        size_t                    ids_nb1,
        bool                      scale_f16,
        size_t                    dst_nb1,
        size_t                    dst_nb2) {
    const int64_t pair  = pair0 + (int64_t) blockIdx.y;
    const int64_t s     = pair % n_used;
    const int64_t t     = pair / n_used;
    const int64_t o     = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t e     = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
    float *       dst_p = (float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2);

    if (e < 0 || e >= n_expert) {
        if (o < r_out) {
            dst_p[o] = 0.0f;
        }
        return;
    }
    const float sc = scale ? tucker_read_f32_or_f16(scale, scale_f16, e) : 1.0f;
    if (sc == 0.0f) {
        if (o < r_out) {
            dst_p[o] = 0.0f;
        }
        return;
    }

    const char * ue_e = u_e + (size_t) e * ue_nb1;
    extern __shared__ float s_ue[];
    if constexpr (USE_SMEM_UE) {
        for (int64_t k = threadIdx.x; k < r_e; k += blockDim.x) {
            s_ue[k] = tucker_read_f32_or_f16(ue_e, ue_f16, k);
        }
        __syncthreads();
    }

    if (o >= r_out) {
        return;
    }

    const int64_t xs    = (n_x == 1) ? 0 : s;
    const float * c_col = (const float *) (all_c + (size_t) xs * c_nb1 + (size_t) t * c_nb2);
    float acc = 0.0f;
    for (int64_t k = 0; k < r_e; ++k) {
        const float uk = USE_SMEM_UE ? s_ue[k] : tucker_read_f32_or_f16(ue_e, ue_f16, k);
        acc = fmaf(uk, c_col[o + k * r_out], acc);
    }
    dst_p[o] = acc * sc;
}

bool ggml_cuda_tucker_contract_supported(const ggml_tensor * op) {
    if (!op || op->op != GGML_OP_TUCKER_CONTRACT || op->type != GGML_TYPE_F32 || op->nb[0] != sizeof(float) || op->ne[3] != 1) {
        return false;
    }
    int32_t op_p[2] = { 0, 0 };
    memcpy(op_p, op->op_params, sizeof(op_p));
    const int32_t mode = op_p[0];
    if (mode == 0) {
        const ggml_tensor * core  = op->src[0];
        const ggml_tensor * z_in  = op->src[1];
        const ggml_tensor * ids   = op->src[2];
        const ggml_tensor * u_e   = op->src[3];
        const ggml_tensor * scale = op->src[4];
        if (!core || !z_in || !ids) return false;
        if (core->type != GGML_TYPE_F16 && core->type != GGML_TYPE_F32 && core->type != GGML_TYPE_Q8_0) return false;
        if (core->type == GGML_TYPE_Q8_0 && (core->ne[0] % QK8_0) != 0) return false;
        if (!ggml_is_contiguous_rows(core)) return false;
        if (z_in->type != GGML_TYPE_F32 || z_in->nb[0] != sizeof(float) || z_in->ne[0] != core->ne[0] ||
            (z_in->ne[1] != 1 && z_in->ne[1] != op->ne[1]) || z_in->ne[2] != op->ne[2]) return false;
        if (ids->type != GGML_TYPE_I32 || ids->ne[0] != op->ne[1] || ids->ne[1] != op->ne[2]) return false;
        if (u_e && ((u_e->type != GGML_TYPE_F32 && u_e->type != GGML_TYPE_F16) || !ggml_is_contiguous_rows(u_e) || u_e->ne[0] != core->ne[2])) return false;
        if (scale && ((scale->type != GGML_TYPE_F32 && scale->type != GGML_TYPE_F16) || !ggml_is_contiguous(scale))) return false;
        return op->ne[0] == core->ne[1];
    } else if (mode == 1) {
        const ggml_tensor * all_c = op->src[0];
        const ggml_tensor * u_e   = op->src[1];
        const ggml_tensor * ids   = op->src[2];
        const ggml_tensor * scale = op->src[3];
        if (!all_c || !u_e || !ids) return false;
        if (all_c->type != GGML_TYPE_F32 || all_c->nb[0] != sizeof(float) ||
            (all_c->ne[1] != 1 && all_c->ne[1] != op->ne[1]) || all_c->ne[2] != op->ne[2]) return false;
        if ((u_e->type != GGML_TYPE_F32 && u_e->type != GGML_TYPE_F16) || !ggml_is_contiguous_rows(u_e)) return false;
        if (ids->type != GGML_TYPE_I32 || ids->ne[0] != op->ne[1] || ids->ne[1] != op->ne[2]) return false;
        if (scale && ((scale->type != GGML_TYPE_F32 && scale->type != GGML_TYPE_F16) || !ggml_is_contiguous(scale))) return false;
        return all_c->ne[0] == op->ne[0] * u_e->ne[0];
    }
    return false;
}

void ggml_cuda_op_tucker_contract(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_tucker_contract_supported(dst));
    int32_t op_p[2] = { 0, 0 };
    memcpy(op_p, dst->op_params, sizeof(op_p));
    const int32_t mode    = op_p[0];
    const int64_t r_out   = dst->ne[0];
    const int64_t n_used  = dst->ne[1];
    const int64_t n_tok   = dst->ne[2];
    const int64_t n_pairs = n_used * n_tok;
    if (r_out <= 0 || n_pairs <= 0) {
        return;
    }
    const size_t smpb = ggml_cuda_info().devices[ctx.device].smpb;
    cudaStream_t stream = ctx.stream();

    if (mode == 0) {
        const ggml_tensor * core  = dst->src[0];
        const ggml_tensor * z_in  = dst->src[1];
        const ggml_tensor * ids   = dst->src[2];
        const ggml_tensor * u_e   = dst->src[3];
        const ggml_tensor * scale = dst->src[4];
        const int64_t r_in     = core->ne[0];
        const int64_t r_e      = core->ne[2];
        const int64_t n_expert = u_e ? u_e->ne[1] : r_e;
        const int64_t n_x      = z_in->ne[1];
        const bool    ue_f16   = u_e && u_e->type == GGML_TYPE_F16;
        const bool    sc_f16   = scale && scale->type == GGML_TYPE_F16;

        const bool use_smem_z  = ((size_t) r_in * sizeof(float) <= 16384 && (size_t) r_in * sizeof(float) <= smpb);
        const bool use_smem_ue = (u_e != nullptr) &&
            (((use_smem_z ? (size_t) r_in : 0u) + (size_t) r_e) * sizeof(float) <= smpb) && (r_e <= 512);
        const size_t shmem = ((use_smem_z ? (size_t) r_in : 0u) + (use_smem_ue ? (size_t) r_e : 0u)) * sizeof(float);

        constexpr int ROWS_PER_BLK = 4;
        const dim3 block(WARP_SIZE, ROWS_PER_BLK);

        auto launch = [&](auto kind_tag, auto sz_tag, auto sue_tag) {
            constexpr int  CK  = decltype(kind_tag)::value;
            constexpr bool SZ  = decltype(sz_tag)::value;
            constexpr bool SUE = decltype(sue_tag)::value;
            for (int64_t pair0 = 0; pair0 < n_pairs; pair0 += 65535) {
                const int64_t chunk = std::min<int64_t>(65535, n_pairs - pair0);
                const dim3 grid((unsigned) ((r_out + ROWS_PER_BLK - 1) / ROWS_PER_BLK), (unsigned) chunk);
                nqf_tucker_core_direct_kernel<CK, SZ, SUE><<<grid, block, shmem, stream>>>(
                    (const char *) core->data, (const char *) z_in->data, (const char *) ids->data,
                    u_e ? (const char *) u_e->data : nullptr,
                    scale ? (const char *) scale->data : nullptr,
                    (char *) dst->data,
                    r_in, r_out, r_e, n_expert, n_used, n_x, pair0,
                    core->nb[1], core->nb[2], z_in->nb[1], z_in->nb[2],
                    ids->nb[0], ids->nb[1], u_e ? u_e->nb[1] : 0, ue_f16, sc_f16,
                    dst->nb[1], dst->nb[2]);
            }
        };
        auto dispatch_sue = [&](auto kind_tag, auto sz_tag) {
            if (use_smem_ue) launch(kind_tag, sz_tag, std::integral_constant<bool, true>{});
            else             launch(kind_tag, sz_tag, std::integral_constant<bool, false>{});
        };
        auto dispatch_sz = [&](auto kind_tag) {
            if (use_smem_z) dispatch_sue(kind_tag, std::integral_constant<bool, true>{});
            else            dispatch_sue(kind_tag, std::integral_constant<bool, false>{});
        };
        if (core->type == GGML_TYPE_F16) {
            dispatch_sz(std::integral_constant<int, 0>{});
        } else if (core->type == GGML_TYPE_F32) {
            dispatch_sz(std::integral_constant<int, 1>{});
        } else {
            dispatch_sz(std::integral_constant<int, 2>{});
        }
    } else {
        const ggml_tensor * all_c = dst->src[0];
        const ggml_tensor * u_e   = dst->src[1];
        const ggml_tensor * ids   = dst->src[2];
        const ggml_tensor * scale = dst->src[3];
        const int64_t r_e      = u_e->ne[0];
        const int64_t n_expert = u_e->ne[1];
        const int64_t n_x      = all_c->ne[1];
        const bool    ue_f16   = u_e->type == GGML_TYPE_F16;
        const bool    sc_f16   = scale && scale->type == GGML_TYPE_F16;

        const bool   use_smem_ue = ((size_t) r_e * sizeof(float) <= smpb) && (r_e <= 512);
        const size_t shmem       = use_smem_ue ? (size_t) r_e * sizeof(float) : 0;
        for (int64_t pair0 = 0; pair0 < n_pairs; pair0 += 65535) {
            const int64_t chunk = std::min<int64_t>(65535, n_pairs - pair0);
            const dim3 grid((unsigned) ((r_out + 255) / 256), (unsigned) chunk);
            if (use_smem_ue) {
                nqf_tucker_mode3_reduce_kernel<true><<<grid, 256u, shmem, stream>>>(
                    (const char *) all_c->data, (const char *) u_e->data, (const char *) ids->data,
                    scale ? (const char *) scale->data : nullptr, (char *) dst->data,
                    r_out, r_e, n_expert, n_used, n_x, pair0,
                    all_c->nb[1], all_c->nb[2], u_e->nb[1], ue_f16,
                    ids->nb[0], ids->nb[1], sc_f16, dst->nb[1], dst->nb[2]);
            } else {
                nqf_tucker_mode3_reduce_kernel<false><<<grid, 256u, 0, stream>>>(
                    (const char *) all_c->data, (const char *) u_e->data, (const char *) ids->data,
                    scale ? (const char *) scale->data : nullptr, (char *) dst->data,
                    r_out, r_e, n_expert, n_used, n_x, pair0,
                    all_c->nb[1], all_c->nb[2], u_e->nb[1], ue_f16,
                    ids->nb[0], ids->nb[1], sc_f16, dst->nb[1], dst->nb[2]);
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());
}
