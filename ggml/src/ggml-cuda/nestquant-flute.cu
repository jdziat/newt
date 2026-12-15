#include "nestquant-flute.cuh"
#include "common.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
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

static __global__ void nqf_svdquant_proj_l2_id_kernel(
        const char * __restrict__ x,
        const char * __restrict__ l2,
        const char * __restrict__ ids,
        float *      __restrict__ Z,
        int64_t                   d_in,
        int64_t                   n_used,
        int64_t                   n_x,
        int64_t                   n_expert,
        int32_t                   rank,
        size_t                    x_nb1,
        size_t                    x_nb2,
        size_t                    l2_nb1,
        size_t                    l2_nb2,
        size_t                    ids_nb0,
        size_t                    ids_nb1) {
    constexpr int BLOCK_THREADS = 256;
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

    const int64_t ix1    = s % n_x;
    const float * x_col  = (const float *) (x  + (size_t) ix1 * x_nb1  + (size_t) t * x_nb2);
    const half *  l2_row = (const half *)  (l2 + (size_t) r   * l2_nb1 + (size_t) e * l2_nb2);

    float sum = 0.0f;
    for (int64_t k = tid; k < d_in; k += BLOCK_THREADS) {
        sum = fmaf(x_col[k], __half2float(l2_row[k]), sum);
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
    constexpr int VALS_PER_BYTE   = 8 / BITS;
    __shared__ float s_lut[256 * VALS_PER_BYTE];

    for (int i = (int) threadIdx.x; i < 256 * VALS_PER_BYTE; i += (int) blockDim.x) {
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

    const int64_t k_bytes   = d_in / VALS_PER_BYTE;
    const int64_t grp_bytes = group_size / VALS_PER_BYTE;

    float acc = 0.0f;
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
        int32_t    * __restrict__ invalid_t) {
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
        int32_t acc = 0;
        offsets[0] = 0;
        for (int64_t e = 0; e < n_expert; ++e) {
            acc += offsets[e + 1];
            offsets[e + 1] = acc;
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
    if (bits != 2 && bits != 4) {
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
    } else {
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
        nqf_svdquant_proj_l2_id_kernel<<<grid_z, 256u, 0, stream>>>(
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
    const int64_t vals_per_byte = (bits == 2) ? 4 : ((bits == 4) ? 2 : 0);
    if (!(packed && scales && vec_lut && x && vals_per_byte > 0 &&
          group_size > 0 && (group_size % 4) == 0 && rank >= 0 && rank <= 65535 &&
          op->type == GGML_TYPE_F32 && op->ne[0] > 0 && op->ne[0] <= INT32_MAX &&
          op->ne[1] >= 0 && op->ne[1] <= INT32_MAX && op->ne[2] == 1 && op->ne[3] == 1 &&
          ggml_is_contiguous(op) &&
          x->type == GGML_TYPE_F32 && x->ne[0] > 0 && x->ne[0] <= INT32_MAX &&
          (x->ne[0] % group_size) == 0 && x->ne[1] == op->ne[1] && x->ne[2] == 1 && x->ne[3] == 1 &&
          ggml_is_contiguous(x) &&
          packed->type == GGML_TYPE_I8 &&
          packed->ne[0] == x->ne[0] / vals_per_byte && packed->ne[1] == op->ne[0] && packed->ne[2] == 1 && packed->ne[3] == 1 &&
          ggml_is_contiguous(packed) &&
          scales->type == GGML_TYPE_F16 &&
          scales->ne[0] == x->ne[0] / group_size && scales->ne[1] == op->ne[0] && scales->ne[2] == 1 && scales->ne[3] == 1 &&
          ggml_is_contiguous(scales) &&
          vec_lut->type == GGML_TYPE_F32 && vec_lut->ne[0] == 256 * vals_per_byte &&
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
    const int64_t vals_per_byte = (bits == 2) ? 4 : ((bits == 4) ? 2 : 0);
    if (!(packed && scales && vec_lut && x && ids && vals_per_byte > 0 &&
          group_size > 0 && (group_size % 4) == 0 && rank >= 0 && rank <= 65535 &&
          op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float) &&
          op->ne[0] > 0 && op->ne[3] == 1 &&
          x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) &&
          x->ne[0] > 0 && (x->ne[0] % group_size) == 0 &&
          x->ne[1] > 0 && x->ne[2] == op->ne[2] && x->ne[3] == 1 &&
          ids->type == GGML_TYPE_I32 && ids->ne[0] == op->ne[1] && ids->ne[1] == op->ne[2] &&
          ids->ne[2] == 1 && ids->ne[3] == 1 && ids->ne[0] % x->ne[1] == 0 &&
          packed->type == GGML_TYPE_I8 &&
          packed->ne[0] == x->ne[0] / vals_per_byte && packed->ne[1] == op->ne[0] && packed->ne[2] > 0 && packed->ne[3] == 1 &&
          scales->type == GGML_TYPE_F16 &&
          scales->ne[0] == x->ne[0] / group_size && scales->ne[1] == op->ne[0] && scales->ne[2] == packed->ne[2] && scales->ne[3] == 1 &&
          vec_lut->type == GGML_TYPE_F32 && vec_lut->ne[0] == 256 * vals_per_byte &&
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

void ggml_cuda_op_flute_lut_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_flute_lut_mul_mat_id_supported(dst));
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
    float * d_Z = nullptr;
    if (rank > 0 && l1 != nullptr && l2 != nullptr) {
        const size_t z_bytes = (size_t) total_pairs * (size_t) rank * sizeof(float);
        d_Z = reinterpret_cast<float *>(nqf_get_workspace(ctx.device, stream, z_bytes));
        const dim3 grid_z((unsigned) total_pairs, (unsigned) rank);
        nqf_svdquant_proj_l2_id_kernel<<<grid_z, 256u, 0, stream>>>(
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
    } else {
        nqf_flute_id_kernel<4><<<grid, block, 0, stream>>>(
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
          d_in > 0 && R >= 1 && R <= 4 && L >= R && L <= 12 &&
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
    const bool    can_r2      = (R == 2) && ((group_size & 15) == 0) && ((d_in & 15) == 0) &&
                                ((packed_bits->nb[1] & 3) == 0) &&
                                ((((uintptr_t) packed_bits->data) & 3) == 0) &&
                                (n_tok <= 65535) &&
                                (shmem_r2 <= ggml_cuda_info().devices[ggml_cuda_get_device()].smpb);

    if (can_r2) {
        constexpr int BLOCK_THREADS = 128;
        if (n_groups <= 16) {
            constexpr int SUB_WARP       = 16;
            constexpr int ROWS_PER_BLOCK = BLOCK_THREADS / SUB_WARP;
            const dim3    grid((unsigned) ((d_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) n_tok);
            nqf_qtip_mul_mat_r2_kernel<SUB_WARP><<<grid, BLOCK_THREADS, shmem_r2, ctx.stream()>>>(
                (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                (const float *) codebook->data, (const char *) x->data, (char *) dst->data,
                d_in, d_out, L, group_size,
                packed_bits->nb[1], scales->nb[1], init_states->nb[1], x->nb[1], dst->nb[1]);
        } else {
            constexpr int SUB_WARP       = WARP_SIZE;
            constexpr int ROWS_PER_BLOCK = BLOCK_THREADS / SUB_WARP;
            const dim3    grid((unsigned) ((d_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) n_tok);
            nqf_qtip_mul_mat_r2_kernel<SUB_WARP><<<grid, BLOCK_THREADS, shmem_r2, ctx.stream()>>>(
                (const char *) packed_bits->data, (const char *) scales->data, (const char *) init_states->data,
                (const float *) codebook->data, (const char *) x->data, (char *) dst->data,
                d_in, d_out, L, group_size,
                packed_bits->nb[1], scales->nb[1], init_states->nb[1], x->nb[1], dst->nb[1]);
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
          d_in > 0 && R >= 1 && R <= 4 && L >= R && L <= 12 &&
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
        ggml_tensor               * dst) {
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

    const size_t shmem_cb = ((size_t) 1u << (unsigned) L) * sizeof(float);
    const size_t shmem_r2 = shmem_cb + (size_t) d_in * sizeof(float);
    const bool   can_r2   = (R == 2) && ((group_size & 15) == 0) && ((d_in & 15) == 0) &&
                            ((packed_bits->nb[1] & 3) == 0) && ((packed_bits->nb[2] & 3) == 0) &&
                            ((((uintptr_t) packed_bits->data) & 3) == 0) &&
                            (n_pairs <= 65535) &&
                            (shmem_r2 <= ggml_cuda_info().devices[ggml_cuda_get_device()].smpb);
    if (!can_r2) {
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

    const bool x_vec4_ok   = ((((uintptr_t) x->data) & 15) == 0) &&
                             ((x->nb[1] & 15) == 0) && ((x->nb[2] & 15) == 0);
    // Grouping by expert only reuses weights when multiple tokens are present (n_tok >= 2);
    // at n_tok == 1 all top-k experts are distinct, so ungrouped avoids scanning empty experts
    // and keeps x resident in shared memory.
    const bool use_grouped = (n_tok >= 2) && (n_expert <= 65535) && x_vec4_ok;

    if (use_grouped) {
        cudaStream_t stream = ctx.stream();
        const size_t n_ints = (size_t) (2 * n_expert + 2) + (size_t) (4 * n_pairs);
        int32_t *    ws     = reinterpret_cast<int32_t *>(nqf_get_workspace(ctx.device, stream, n_ints * sizeof(int32_t)));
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

    if (!use_sw32) {
        constexpr int SUB_WARP       = 16;
        constexpr int ROWS_PER_BLOCK = (BLOCK_THREADS / SUB_WARP) * ROWS_PER_SUBWARP;
        const dim3    grid((unsigned) ((d_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) n_pairs);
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
