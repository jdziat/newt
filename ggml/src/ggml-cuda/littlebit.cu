#include "littlebit.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-float.cuh"
#include "common-arch.cuh"
#include "mmid.cuh"

#include <atomic>
#include <mutex>
#include <unordered_map>

// GGML_OP_LITTLEBIT_MUL_MAT on CUDA (docs/littlebit/format.md).
//
//   a[b][j] = l[j] * sum_i s(V[i][j]) * g[i] * x[b][i]        (latent activations, F32)
//   y[b][k] = h[k] * sum_j s(U[k][j]) * a[b][j]
//
// Two execution paths, picked by batch size (env GGML_CUDA_LITTLEBIT = mv | gemm overrides):
//
//  * mat-vec (n <= LB_MV_MAX_N): fused bit-unpack. The packed sign factors are streamed once per
//    batch tile of up to 8 columns and expanded to +-1 in registers; no dense weights, no F16
//    copies. Three kernels: phase 1 partials (split over d_in), a fixed-order reduction that
//    applies l, and phase 2 (rows of U against the latent vector in shared memory, h applied at
//    the end). No atomics anywhere, so the result is bit-deterministic.
//
//  * tile (larger n): tensor-core GEMM that reads the PACKED sign bits straight from global memory into shared-memory
//    tiles, expands them to exact +-1 F16 there and never materialises F16 weights (lb_tile_gemm below). x * g is formed while
//    staging the activation tile and l / h are epilogues of the two GEMMs.
//
//  * mat-mat (larger n, default for the plain op while its scratch is small, see LB_TILE_PLAIN_SCRATCH; GGML_CUDA_LITTLEBIT=gemm): unpack the sign bits to exact +-1 F16 matrices in a scratch buffer and
//    run two cuBLAS tensor-core GEMMs (F16 in, F32 accumulate): (x*g) V, then (a*l) U^T, with h
//    applied in an epilogue. The +-1 weights are exact in F16; only x*g and a*l are rounded to F16
//    (values above 65504 would overflow, which none of the tested ranges approach).
//
// act bits < 16 (W1A8 / A6 / A4): the integer path at the end of this file's entry points (lb_int_act), plain op only.
//
// The residual path is a second call summed with GGML_OP_ADD by the graph, not handled here.

static constexpr size_t LB_TILE_PLAIN_SCRATCH = (size_t) 256 << 20;   // plain op: F16-unpack scratch above which the tile path is the default
static constexpr int LB_MV_MAX_N   = 16;    // mat-vec below, GEMM above: measured crossover is n = 16 to 24 (docs/littlebit/format.md)
static constexpr int LB_P1_JT      = 32;    // phase 1: rank bytes per block
static constexpr int LB_P1_IL      = 8;     // phase 1: row lanes per block
static constexpr int LB_P2_ROWS    = 32;    // phase 2: output rows per block
static constexpr int LB_P2_SEGS    = 16;    // phase 2: rank-byte segments per row (reduced in shared memory)

static std::atomic<int64_t> lb_launch_count{0};
int64_t ggml_cuda_littlebit_launch_count() { return lb_launch_count.load(); }

struct lb_params {
    const uint8_t * u;       // [d_out][rb] packed
    const uint8_t * v;       // [d_in][rb] packed
    const half    * h;       // [d_out]
    const half    * g;       // [d_in]
    const half    * l;       // [r]
    const float   * x;       // [n][d_in], row stride x_stride floats
    float         * y;       // [n][d_out]
    int64_t d_out, d_in, r, rb, n;
    int64_t u_stride, v_stride;   // bytes per row
    int64_t x_stride;             // floats per batch column
    int64_t y_stride;             // floats per batch column
    // Expert stack (GGML_OP_LITTLEBIT_MUL_MAT_ID, mat-vec path with one column per (slot, token) pair, NB = 1): column c uses the
    // factors of expert ids[c] (c is the global pair index, slot-major inside a token), and its activation lives at
    // x + (c / n_used) * x_tok_stride + ((c % n_used) % n_x) * x_stride. ids == nullptr: the plain op, every column the same factors.
    const int32_t * ids;
    int64_t ids_stride;                      // int32 elements between two tokens' id lists (ids may be a view with a larger row stride)
    int64_t n_used, n_x, x_tok_stride;
    int64_t u_es, v_es, h_es, g_es, l_es;   // bytes (u, v) or elements (h, g, l) between two experts' slices
    int64_t c0;                              // first global column of this launch (chunking over the grid limit)
    int64_t n_exp;                           // experts in the stack (0 for the plain op)
    // Optional fused residual path (GGML_OP_LITTLEBIT_MUL_MAT[_ID] with src[6..10] or src[7..11] non-null):
    bool            has_res;
    bool            weights_cacheable;
    const uint8_t * u_r;
    const uint8_t * v_r;
    const half    * h_r;
    const half    * g_r;
    const half    * l_r;
    int64_t r_r, rb_r;
    int64_t u_r_stride, v_r_stride;
    int64_t u_r_es, v_r_es, h_r_es, g_r_es, l_r_es;
};

static inline lb_params lb_res_params(const lb_params & p) {
    lb_params q = p;
    q.u = p.u_r; q.v = p.v_r; q.h = p.h_r; q.g = p.g_r; q.l = p.l_r;
    q.r = p.r_r; q.rb = p.rb_r;
    q.u_stride = p.u_r_stride; q.v_stride = p.v_r_stride;
    q.u_es = p.u_r_es; q.v_es = p.v_r_es;
    q.h_es = p.h_r_es; q.g_es = p.g_r_es; q.l_es = p.l_r_es;
    q.has_res = false;
    q.u_r = nullptr; q.v_r = nullptr; q.h_r = nullptr; q.g_r = nullptr; q.l_r = nullptr;
    return q;
}

// Column c's factors and activation. For the plain op these are the params' own pointers.
struct lb_col {
    const uint8_t * u;
    const uint8_t * v;
    const half    * h;
    const half    * g;
    const half    * l;
    const float   * x;
};

static __device__ __forceinline__ float lb_signed(const float v, const uint32_t bit) {
    return __int_as_float(__float_as_int(v) ^ ((int) (((~bit) & 1u) << 31)));
}

static __device__ __forceinline__ lb_col lb_column(const lb_params & p, const int64_t c) {
    lb_col q;
    if (p.ids == nullptr) {
        q.u = p.u; q.v = p.v; q.h = p.h; q.g = p.g; q.l = p.l;
        q.x = p.x + c * p.x_stride;
    } else {
        const int64_t gc = p.c0 + c;
        const int64_t e  = p.ids[(gc / p.n_used) * p.ids_stride + gc % p.n_used];
        q.u = p.u + e * p.u_es; q.v = p.v + e * p.v_es;
        q.h = p.h + e * p.h_es; q.g = p.g + e * p.g_es; q.l = p.l + e * p.l_es;
        q.x = p.x + (gc / p.n_used) * p.x_tok_stride + ((gc % p.n_used) % p.n_x) * p.x_stride;
    }
    return q;
}

static __device__ __forceinline__ lb_col lb_column_res(const lb_params & p, const int64_t c) {
    lb_col q;
    if (p.ids == nullptr) {
        q.u = p.u_r; q.v = p.v_r; q.h = p.h_r; q.g = p.g_r; q.l = p.l_r;
        q.x = p.x + c * p.x_stride;
    } else {
        const int64_t gc = p.c0 + c;
        const int64_t e  = p.ids[(gc / p.n_used) * p.ids_stride + gc % p.n_used];
        q.u = p.u_r + e * p.u_r_es; q.v = p.v_r + e * p.v_r_es;
        q.h = p.h_r + e * p.h_r_es; q.g = p.g_r + e * p.g_r_es; q.l = p.l_r + e * p.l_r_es;
        q.x = p.x + (gc / p.n_used) * p.x_tok_stride + ((gc % p.n_used) % p.n_x) * p.x_stride;
    }
    return q;
}

// ---------------------------------------------------------------- mat-vec path

// Phase 1 partials: block (jb tile of 32 rank bytes x 8 row lanes, d_in slice, batch tile).
// Each thread owns one rank byte (8 ranks) and every 8th row of the slice; the 8 row lanes are
// summed in shared memory in a fixed order.
template <int NB>
static __global__ void lb_p1_partial(const lb_params p, float * __restrict__ part, const int slice_len, const int nslices) {
    extern __shared__ float xg[];   // [NB][slice_len], then red[LB_P1_IL][LB_P1_JT][8]
    float * red = xg + ((NB * slice_len + 3) & ~3);   // 16-byte aligned for the float4 stores

    const int     s  = blockIdx.y;
    const int64_t b0 = (int64_t) blockIdx.z * NB;
    const int64_t i0 = (int64_t) s * slice_len;
    const int     ni = (int) min((int64_t) slice_len, p.d_in - i0);
    const int     tid = threadIdx.y * LB_P1_JT + threadIdx.x;

    // expert stacks run with NB = 1, so the whole block belongs to column b0 and one expert
    const lb_col col0 = lb_column(p, b0);

    for (int t = tid; t < NB * slice_len; t += LB_P1_JT * LB_P1_IL) {
        const int c  = t / slice_len;
        const int ii = t % slice_len;
        float val = 0.0f;
        if (ii < ni && b0 + c < p.n) {
            const lb_col qc = p.ids ? col0 : lb_column(p, b0 + c);
            val = qc.x[i0 + ii] * __half2float(qc.g[i0 + ii]);
        }
        xg[t] = val;
    }
    __syncthreads();

    const int64_t jb = (int64_t) blockIdx.x * LB_P1_JT + threadIdx.x;

    float acc[NB][8];
#pragma unroll
    for (int c = 0; c < NB; ++c) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            acc[c][k] = 0.0f;
        }
    }

    if (jb < p.rb) {
        const uint8_t * vp = col0.v + i0 * p.v_stride + jb;
#pragma unroll 4
        for (int ii = threadIdx.y; ii < ni; ii += LB_P1_IL) {
            const uint32_t byte = vp[(int64_t) ii * p.v_stride];
#pragma unroll
            for (int c = 0; c < NB; ++c) {
                const float t = xg[c * slice_len + ii];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    acc[c][k] += lb_signed(t, byte >> k);
                }
            }
        }
    }

    const int64_t pstride = p.rb * 8;
#pragma unroll
    for (int c = 0; c < NB; ++c) {
        float4 * r4 = reinterpret_cast<float4 *>(red + (threadIdx.y * LB_P1_JT + threadIdx.x) * 8);
        r4[0] = make_float4(acc[c][0], acc[c][1], acc[c][2], acc[c][3]);
        r4[1] = make_float4(acc[c][4], acc[c][5], acc[c][6], acc[c][7]);
        __syncthreads();
        // 256 threads: thread tid sums the 8 row lanes of (byte tid / 8, bit tid % 8)
        const int tx2 = tid / 8;
        const int k2  = tid % 8;
        const int64_t jb2 = (int64_t) blockIdx.x * LB_P1_JT + tx2;
        if (jb2 < p.rb && b0 + c < p.n) {
            float sum = 0.0f;
#pragma unroll
            for (int ly = 0; ly < LB_P1_IL; ++ly) {   // fixed order
                sum += red[(ly * LB_P1_JT + tx2) * 8 + k2];
            }
            part[((int64_t) s * p.n + b0 + c) * pstride + jb2 * 8 + k2] = sum;
        }
        __syncthreads();
    }
}

// Fixed-order sum over slices, apply l, zero the padding ranks.
static __global__ void lb_p1_reduce(const lb_params p, const float * __restrict__ part, float * __restrict__ a, const int nslices) {
    const int64_t pstride = p.rb * 8;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= p.n * pstride) {
        return;
    }
    const int64_t j = idx % pstride;
    float sum = 0.0f;
    for (int s = 0; s < nslices; ++s) {
        sum += part[(int64_t) s * p.n * pstride + idx];
    }
    const half * lc = p.ids ? lb_column(p, idx / pstride).l : p.l;
    a[idx] = j < p.r ? sum * __half2float(lc[j]) : 0.0f;
}

// Phase 2: block = 32 rows x 8 rank-byte segments, NB batch columns, latent vector in shared memory.
// FUSE: `a` is not read; the block forms its latent vector itself from the phase-1 partials (`part`, nslices of them), with the same
// fixed-order slice sum, l scale and zeroed padding as lb_p1_reduce, so the result is bit-identical to the two-kernel path. It saves
// one launch and the a round trip; every block repeats the sum (nslices * NB * pstride loads), which is why lb_mv_run fuses only
// when that is small.
template <int NB, bool FUSE, bool ACCUM = false>
static __global__ void lb_p2(const lb_params p, const float * __restrict__ a, const float * __restrict__ part, const int nslices) {
    extern __shared__ float sm[];
    const int64_t pstride = p.rb * 8;
    float * sa  = sm;                              // [NB][pstride]
    float * red = sm + (size_t) NB * pstride;      // [LB_P2_SEGS][LB_P2_ROWS][NB]

    const int64_t b0 = (int64_t) blockIdx.y * NB;
    const lb_col col0 = lb_column(p, b0);   // NB = 1 for expert stacks
    for (int t = threadIdx.x; t < NB * (int) pstride; t += blockDim.x) {
        const int c = t / (int) pstride;
        if (FUSE) {
            float v = 0.0f;
            if (b0 + c < p.n) {
                const int64_t idx = (b0 + c) * pstride + (t % (int) pstride);
                const int64_t j   = t % (int) pstride;
                float sum = 0.0f;
                // the adds stay in slice order (bit-identical to lb_p1_reduce); the unroll lets the loads run ahead of the add chain
#pragma unroll 16
                for (int sl = 0; sl < nslices; ++sl) {
                    sum += part[(int64_t) sl * p.n * pstride + idx];
                }
                const half * lc = p.ids ? lb_column(p, b0 + c).l : p.l;
                v = j < p.r ? sum * __half2float(lc[j]) : 0.0f;
            }
            sa[t] = v;
        } else {
            sa[t] = (b0 + c < p.n) ? a[(b0 + c) * pstride + (t % (int) pstride)] : 0.0f;
        }
    }
    __syncthreads();

    const int row = threadIdx.x % LB_P2_ROWS;
    const int seg = threadIdx.x / LB_P2_ROWS;
    const int64_t k = (int64_t) blockIdx.x * LB_P2_ROWS + row;

    float acc[NB];
#pragma unroll
    for (int c = 0; c < NB; ++c) {
        acc[c] = 0.0f;
    }

    if (k < p.d_out) {
        const int64_t chunk = (p.rb + LB_P2_SEGS - 1) / LB_P2_SEGS;
        const int64_t j0 = seg * chunk;
        const int64_t j1 = min(p.rb, j0 + chunk);
        const uint8_t * up = col0.u + k * p.u_stride;
        for (int64_t jb = j0; jb < j1; ++jb) {
            const uint32_t byte = up[jb];
#pragma unroll
            for (int c = 0; c < NB; ++c) {
                const float4 a0 = *reinterpret_cast<const float4 *>(sa + c * pstride + jb * 8);
                const float4 a1 = *reinterpret_cast<const float4 *>(sa + c * pstride + jb * 8 + 4);
                acc[c] += lb_signed(a0.x, byte >> 0);
                acc[c] += lb_signed(a0.y, byte >> 1);
                acc[c] += lb_signed(a0.z, byte >> 2);
                acc[c] += lb_signed(a0.w, byte >> 3);
                acc[c] += lb_signed(a1.x, byte >> 4);
                acc[c] += lb_signed(a1.y, byte >> 5);
                acc[c] += lb_signed(a1.z, byte >> 6);
                acc[c] += lb_signed(a1.w, byte >> 7);
            }
        }
    }

#pragma unroll
    for (int c = 0; c < NB; ++c) {
        red[(seg * LB_P2_ROWS + row) * NB + c] = acc[c];
    }
    __syncthreads();

    if (seg == 0 && k < p.d_out) {
        const float hk = __half2float(col0.h[k]);
#pragma unroll
        for (int c = 0; c < NB; ++c) {
            if (b0 + c < p.n) {
                float sum = 0.0f;
                for (int sg = 0; sg < LB_P2_SEGS; ++sg) {   // fixed order
                    sum += red[(sg * LB_P2_ROWS + row) * NB + c];
                }
                if (ACCUM) {
                    p.y[(b0 + c) * p.y_stride + k] = __fadd_rn(p.y[(b0 + c) * p.y_stride + k], __fmul_rn(sum, hk));
                } else {
                    p.y[(b0 + c) * p.y_stride + k] = __fmul_rn(sum, hk);
                }
            }
        }
    }
}

// Fused primary + residual mat-vec (r == r_r): shares the x load, launches, and y write (no ggml_add).
// Bit-identical to running lb_p1_partial + lb_p2 for primary and residual separately and summing.
template <int NB>
static __global__ void lb_p1_partial_res(const lb_params p, float * __restrict__ part, const int slice_len, const int nslices) {
    extern __shared__ float sm[];
    const int xg_words = (NB * slice_len + 3) & ~3;
    float * xg0 = sm;
    float * xg1 = sm + xg_words;
    float * red = sm + 2 * xg_words;

    const int     s   = blockIdx.y;
    const int64_t b0  = (int64_t) blockIdx.z * NB;
    const int64_t i0  = (int64_t) s * slice_len;
    const int     ni  = (int) min((int64_t) slice_len, p.d_in - i0);
    const int     tid = threadIdx.y * LB_P1_JT + threadIdx.x;

    const lb_col col0 = lb_column(p, b0);
    const lb_col col1 = lb_column_res(p, b0);

    for (int t = tid; t < NB * slice_len; t += LB_P1_JT * LB_P1_IL) {
        const int c  = t / slice_len;
        const int ii = t % slice_len;
        float v0 = 0.0f, v1 = 0.0f;
        if (ii < ni && b0 + c < p.n) {
            const lb_col q0 = p.ids ? col0 : lb_column(p, b0 + c);
            const lb_col q1 = p.ids ? col1 : lb_column_res(p, b0 + c);
            const float xv = q0.x[i0 + ii];
            v0 = xv * __half2float(q0.g[i0 + ii]);
            v1 = xv * __half2float(q1.g[i0 + ii]);
        }
        xg0[t] = v0;
        xg1[t] = v1;
    }
    __syncthreads();

    const int64_t jb = (int64_t) blockIdx.x * LB_P1_JT + threadIdx.x;
    const int64_t pstride = p.rb * 8;
    const int64_t path_stride = (int64_t) nslices * p.n * pstride;

#pragma unroll
    for (int path = 0; path < 2; ++path) {
        const float * xg = path == 0 ? xg0 : xg1;
        const uint8_t * vbase = path == 0 ? col0.v : col1.v;
        const int64_t vstr = path == 0 ? p.v_stride : p.v_r_stride;
        float acc[NB][8];
#pragma unroll
        for (int c = 0; c < NB; ++c) {
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[c][k] = 0.0f;
        }
        if (jb < p.rb) {
            const uint8_t * vp = vbase + i0 * vstr + jb;
#pragma unroll 4
            for (int ii = threadIdx.y; ii < ni; ii += LB_P1_IL) {
                const uint32_t byte = vp[(int64_t) ii * vstr];
#pragma unroll
                for (int c = 0; c < NB; ++c) {
                    const float t = xg[c * slice_len + ii];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        acc[c][k] += ((byte >> k) & 1u) ? t : -t;
                    }
                }
            }
        }
#pragma unroll
        for (int c = 0; c < NB; ++c) {
            float4 * r4 = reinterpret_cast<float4 *>(red + (threadIdx.y * LB_P1_JT + threadIdx.x) * 8);
            r4[0] = make_float4(acc[c][0], acc[c][1], acc[c][2], acc[c][3]);
            r4[1] = make_float4(acc[c][4], acc[c][5], acc[c][6], acc[c][7]);
            __syncthreads();
            const int tx2 = tid / 8;
            const int k2  = tid % 8;
            const int64_t jb2 = (int64_t) blockIdx.x * LB_P1_JT + tx2;
            if (jb2 < p.rb && b0 + c < p.n) {
                float sum = 0.0f;
#pragma unroll
                for (int ly = 0; ly < LB_P1_IL; ++ly) {
                    sum += red[(ly * LB_P1_JT + tx2) * 8 + k2];
                }
                part[(int64_t) path * path_stride + ((int64_t) s * p.n + b0 + c) * pstride + jb2 * 8 + k2] = sum;
            }
            __syncthreads();
        }
    }
}

static __global__ void lb_p1_reduce_res(const lb_params p, const float * __restrict__ part, float * __restrict__ a, const int nslices) {
    const int64_t pstride = p.rb * 8;
    const int64_t one_a = p.n * pstride;
    const int64_t path_stride = (int64_t) nslices * one_a;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= one_a) {
        return;
    }
    const int64_t b = idx / pstride;
    const int64_t j = idx % pstride;
    const half * lc0 = p.ids ? lb_column(p, b).l     : p.l;
    const half * lc1 = p.ids ? lb_column_res(p, b).l : p.l_r;
    float s0 = 0.0f, s1 = 0.0f;
    for (int s = 0; s < nslices; ++s) {
        s0 += part[(int64_t) s * one_a + idx];
        s1 += part[path_stride + (int64_t) s * one_a + idx];
    }
    a[idx]         = j < p.r ? s0 * __half2float(lc0[j]) : 0.0f;
    a[one_a + idx] = j < p.r ? s1 * __half2float(lc1[j]) : 0.0f;
}

template <int NB, bool FUSE>
static __global__ void lb_p2_res(const lb_params p, const float * __restrict__ a, const float * __restrict__ part, const int nslices) {
    extern __shared__ float sm[];
    const int64_t pstride = p.rb * 8;
    const int64_t sa_one  = (int64_t) NB * pstride;
    float * sa0 = sm;
    float * sa1 = sm + sa_one;
    float * red = sm + 2 * sa_one;

    const int64_t b0 = (int64_t) blockIdx.y * NB;
    const lb_col col0 = lb_column(p, b0);
    const lb_col col1 = lb_column_res(p, b0);
    const int64_t one_a = p.n * pstride;
    const int64_t path_stride = (int64_t) nslices * one_a;

    for (int t = threadIdx.x; t < NB * (int) pstride; t += blockDim.x) {
        const int c = t / (int) pstride;
        const int64_t j = t % (int) pstride;
        if (FUSE) {
            float v0 = 0.0f, v1 = 0.0f;
            if (b0 + c < p.n) {
                const int64_t idx = (b0 + c) * pstride + j;
                float s0 = 0.0f, s1 = 0.0f;
#pragma unroll 16
                for (int sl = 0; sl < nslices; ++sl) {
                    s0 += part[(int64_t) sl * one_a + idx];
                    s1 += part[path_stride + (int64_t) sl * one_a + idx];
                }
                const half * lc0 = p.ids ? lb_column(p, b0 + c).l     : p.l;
                const half * lc1 = p.ids ? lb_column_res(p, b0 + c).l : p.l_r;
                v0 = j < p.r ? s0 * __half2float(lc0[j]) : 0.0f;
                v1 = j < p.r ? s1 * __half2float(lc1[j]) : 0.0f;
            }
            sa0[t] = v0;
            sa1[t] = v1;
        } else {
            const int64_t idx = (b0 + c) * pstride + j;
            sa0[t] = (b0 + c < p.n) ? a[idx]         : 0.0f;
            sa1[t] = (b0 + c < p.n) ? a[one_a + idx] : 0.0f;
        }
    }
    __syncthreads();

    const int row = threadIdx.x % LB_P2_ROWS;
    const int seg = threadIdx.x / LB_P2_ROWS;
    const int64_t k = (int64_t) blockIdx.x * LB_P2_ROWS + row;
    const int64_t chunk = (p.rb + LB_P2_SEGS - 1) / LB_P2_SEGS;
    const int64_t j0 = seg * chunk;
    const int64_t j1 = min(p.rb, j0 + chunk);

    float y_acc[NB];
#pragma unroll
    for (int c = 0; c < NB; ++c) y_acc[c] = 0.0f;

#pragma unroll
    for (int path = 0; path < 2; ++path) {
        const float * sa = path == 0 ? sa0 : sa1;
        const uint8_t * ubase = path == 0 ? col0.u : col1.u;
        const int64_t ustr = path == 0 ? p.u_stride : p.u_r_stride;
        float acc[NB];
#pragma unroll
        for (int c = 0; c < NB; ++c) acc[c] = 0.0f;
        if (k < p.d_out) {
            const uint8_t * up = ubase + k * ustr;
            for (int64_t jb = j0; jb < j1; ++jb) {
                const uint32_t byte = up[jb];
#pragma unroll
                for (int c = 0; c < NB; ++c) {
                    const float4 a0 = *reinterpret_cast<const float4 *>(sa + c * pstride + jb * 8);
                    const float4 a1 = *reinterpret_cast<const float4 *>(sa + c * pstride + jb * 8 + 4);
                    acc[c] += ((byte >> 0) & 1u) ? a0.x : -a0.x;
                    acc[c] += ((byte >> 1) & 1u) ? a0.y : -a0.y;
                    acc[c] += ((byte >> 2) & 1u) ? a0.z : -a0.z;
                    acc[c] += ((byte >> 3) & 1u) ? a0.w : -a0.w;
                    acc[c] += ((byte >> 4) & 1u) ? a1.x : -a1.x;
                    acc[c] += ((byte >> 5) & 1u) ? a1.y : -a1.y;
                    acc[c] += ((byte >> 6) & 1u) ? a1.z : -a1.z;
                    acc[c] += ((byte >> 7) & 1u) ? a1.w : -a1.w;
                }
            }
        }
#pragma unroll
        for (int c = 0; c < NB; ++c) {
            red[(seg * LB_P2_ROWS + row) * NB + c] = acc[c];
        }
        __syncthreads();
        if (seg == 0 && k < p.d_out) {
            const float hk = __half2float((path == 0 ? col0.h : col1.h)[k]);
#pragma unroll
            for (int c = 0; c < NB; ++c) {
                if (b0 + c < p.n) {
                    float sum = 0.0f;
                    for (int sg = 0; sg < LB_P2_SEGS; ++sg) {
                        sum += red[(sg * LB_P2_ROWS + row) * NB + c];
                    }
                    const float prod = __fmul_rn(sum, hk);
                    y_acc[c] = (path == 0) ? prod : __fadd_rn(y_acc[c], prod);
                }
            }
        }
        __syncthreads();
    }

    if (seg == 0 && k < p.d_out) {
#pragma unroll
        for (int c = 0; c < NB; ++c) {
            if (b0 + c < p.n) {
                p.y[(b0 + c) * p.y_stride + k] = y_acc[c];
            }
        }
    }
}

static int lb_sm_count() {
    static int counts[GGML_CUDA_MAX_DEVICES] = {0};
    const int id = ggml_cuda_get_device();
    if (counts[id] == 0) {
        CUDA_CHECK(cudaDeviceGetAttribute(&counts[id], cudaDevAttrMultiProcessorCount, id));
    }
    return counts[id];
}

// Bytes available for the x*g tile of phase 1: at most 32 KB, and always leaving room for the row-lane
// reduction scratch and its alignment padding within the device's shared memory limit.
static size_t lb_p1_tile_bytes() {
    const size_t smpbo   = ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo;
    const size_t scratch = sizeof(float) * (size_t) LB_P1_IL * LB_P1_JT * 8 + 16;
    return std::min<size_t>(32768, smpbo > scratch ? smpbo - scratch : 0);
}

// GGML_CUDA_LITTLEBIT_FUSE=0 runs the three-kernel mat-vec path (the reference of the bit-identity test).
static bool lb_fuse_enabled() {
    const char * m = getenv("GGML_CUDA_LITTLEBIT_FUSE");
    return m == nullptr || strcmp(m, "0") != 0;
}
// Slice-sum loads per phase-2 block above which the separate reduce kernel is cheaper than fusing it (measured, RTX PRO 6000).
static constexpr int64_t LB_FUSE_MAX_LOADS = 8192;
// Phase 1 splits d_in over up to one block per SM. For a small V (a few tens of KB: every Granite and Qwen3-0.6B linear and expert) that is
// far more slices than the weights need: 128 partial vectors are written, summed and re-read for 30 KB of signs. Cap the slices at one per
// 4 KB of V, at least 16 (measured sweep, n = 1: 16 slices 0.0044 ms vs 128 slices 0.0061 plain 1024 x 1024; expert op 0.0065 vs 0.0082).
// Large V keeps its full split (4096 x 4096 r 819 is unchanged). A smaller slice count changes the fixed-order sum, so decode results of
// small shapes differ from before in the last float bits (the op tests' tolerances cover it); fused and unfused agree bit for bit.
static int lb_max_slices(const lb_params & p) {
    return (int) std::max<int64_t>(16, p.d_in * p.rb / 4096);
}

// Persistent single-kernel fused LittleBit decode for n_tok == 1 (d_in <= 8192, rank <= 64):
// Computes Phase 1 (latent vector s_z[0..rank-1] via shared-memory fixed-order reduction),
// synchronizes once, and immediately executes Phase 2 persistently across all d_out rows in ONE launch,
// eliminating 2 kernel launches and the intermediate VRAM round-trip.
template <bool ACCUM>
static __global__ void __launch_bounds__(256) k_littlebit_fused_decode_f32(const lb_params p) {
    constexpr int BLOCK_THREADS = 256;
    constexpr int P1_IL         = 32; // 32 row lanes x 8 rank bytes = 256 threads
    constexpr int MAX_RANK      = 64;

    __shared__ float s_red[P1_IL][MAX_RANK]; // 8 KiB
    alignas(16) __shared__ float s_z[MAX_RANK];

    const int tid = (int) threadIdx.x;
    const int il  = tid >> 3; // 0..31
    const int jb  = tid & 7;  // 0..7

    GGML_CUDA_PDL_WAIT();

    // Phase 1: accumulate s(V[i][j]) * g[i] * x[i] over d_in in 32-row stripes
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    if (jb < p.rb) {
        const uint8_t * vp = p.v + jb;
        for (int64_t i = il; i < p.d_in; i += P1_IL) {
            const float    xg   = p.x[i] * __half2float(p.g[i]);
            const uint32_t byte = vp[i * p.v_stride];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k] += lb_signed(xg, byte >> k);
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        s_red[il][jb * 8 + k] = acc[k];
    }
    __syncthreads();

    if (tid < MAX_RANK) {
        float sum = 0.0f;
        #pragma unroll
        for (int ly = 0; ly < P1_IL; ++ly) {
            sum += s_red[ly][tid];
        }
        s_z[tid] = (tid < p.r) ? (sum * __half2float(p.l[tid])) : 0.0f;
    }
    __syncthreads();

    // Phase 2: persistent stride over output rows k = 0..d_out-1
    const int64_t stride_k = (int64_t) gridDim.x * BLOCK_THREADS;
    for (int64_t k = (int64_t) blockIdx.x * BLOCK_THREADS + tid; k < p.d_out; k += stride_k) {
        const uint8_t * up  = p.u + k * p.u_stride;
        float           sum = 0.0f;
        for (int64_t b = 0; b < p.rb; ++b) {
            const uint32_t byte = up[b];
            const float4   a0   = *reinterpret_cast<const float4 *>(s_z + b * 8);
            const float4   a1   = *reinterpret_cast<const float4 *>(s_z + b * 8 + 4);
            sum += lb_signed(a0.x, byte >> 0);
            sum += lb_signed(a0.y, byte >> 1);
            sum += lb_signed(a0.z, byte >> 2);
            sum += lb_signed(a0.w, byte >> 3);
            sum += lb_signed(a1.x, byte >> 4);
            sum += lb_signed(a1.y, byte >> 5);
            sum += lb_signed(a1.z, byte >> 6);
            sum += lb_signed(a1.w, byte >> 7);
        }
        const float out = sum * __half2float(p.h[k]);
        if constexpr (ACCUM) {
            p.y[k] += out;
        } else {
            p.y[k] = out;
        }
    }
    GGML_CUDA_PDL_TRIGGER();
}

template <int NB, bool ACCUM = false>
static void lb_mv_run(ggml_backend_cuda_context & ctx, const lb_params & p, int nslices_target) {
    cudaStream_t stream = ctx.stream();
    if constexpr (NB == 1) {
        if (p.ids == nullptr && p.n == 1 && p.d_in <= 8192 && p.r <= 64 && lb_fuse_enabled()) {
            const unsigned n_blocks = (unsigned) std::max<int64_t>(
                1, std::min<int64_t>((int64_t) lb_sm_count() * 2, (p.d_out + 255) / 256));
            ggml_cuda_launch_kernel_pdl(
                dim3(n_blocks), dim3(256u), 0, stream,
                k_littlebit_fused_decode_f32<ACCUM>, p);
            CUDA_CHECK(cudaGetLastError());
            lb_launch_count++;
            return;
        }
    }
    const int coltiles = (int) ((p.n + NB - 1) / NB);
    const int nblk_x   = (int) ((p.rb + LB_P1_JT - 1) / LB_P1_JT);
    int nslices = std::max(1, nslices_target / std::max(1, nblk_x * coltiles));
    nslices = (int) std::min<int64_t>(nslices, std::max<int64_t>(1, p.d_in / 8));
    nslices = std::min(nslices, lb_max_slices(p));   // the x*g tile budget below may raise it again: shared memory wins over the cap
    const int64_t max_slice = (int64_t) lb_p1_tile_bytes() / (int64_t) (sizeof(float) * NB);   // x*g tile budget
    nslices = (int) std::max<int64_t>(nslices, (p.d_in + max_slice - 1) / max_slice);
    const int slice_len = (int) ((p.d_in + nslices - 1) / nslices);
    nslices = (int) ((p.d_in + slice_len - 1) / slice_len);

    const int64_t pstride = p.rb * 8;
    ggml_cuda_pool_alloc<float> part(ctx.pool(ggml_cuda_get_device()), (size_t) nslices * p.n * pstride);

    const size_t smem1 = sizeof(float) * ((((size_t) NB * slice_len + 3) & ~(size_t) 3) + (size_t) LB_P1_IL * LB_P1_JT * 8);
    const size_t smpbo = ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo;
    GGML_ASSERT(smem1 <= smpbo);
    if (smem1 > 48 * 1024) {
        CUDA_SET_SHARED_MEMORY_LIMIT(lb_p1_partial<NB>, smpbo);
    }
    lb_p1_partial<NB><<<dim3(nblk_x, nslices, coltiles), dim3(LB_P1_JT, LB_P1_IL), smem1, stream>>>(p, part.get(), slice_len, nslices);
    CUDA_CHECK(cudaGetLastError());
    lb_launch_count++;

    // Two launches instead of three when the slice sum is cheap enough to repeat in every phase-2 block (see lb_p2).
    const bool fuse = lb_fuse_enabled() && (int64_t) nslices * NB * pstride <= LB_FUSE_MAX_LOADS;
    ggml_cuda_pool_alloc<float> a(ctx.pool(ggml_cuda_get_device()));
    if (!fuse) {
        a.alloc((size_t) p.n * pstride);
        const int64_t total = p.n * pstride;
        lb_p1_reduce<<<(int) ((total + 255) / 256), 256, 0, stream>>>(p, part.get(), a.get(), nslices);
        CUDA_CHECK(cudaGetLastError());
        lb_launch_count++;
    }

    const size_t smem2 = sizeof(float) * ((size_t) NB * pstride + (size_t) LB_P2_SEGS * LB_P2_ROWS * NB);
    GGML_ASSERT(smem2 <= smpbo);
    const dim3 grid2((unsigned) ((p.d_out + LB_P2_ROWS - 1) / LB_P2_ROWS), coltiles);
    if (fuse) {
        if (smem2 > 48 * 1024) {
            CUDA_SET_SHARED_MEMORY_LIMIT((lb_p2<NB, true, ACCUM>), smpbo);
        }
        lb_p2<NB, true, ACCUM><<<grid2, LB_P2_ROWS * LB_P2_SEGS, smem2, stream>>>(p, nullptr, part.get(), nslices);
    } else {
        if (smem2 > 48 * 1024) {
            CUDA_SET_SHARED_MEMORY_LIMIT((lb_p2<NB, false, ACCUM>), smpbo);
        }
        lb_p2<NB, false, ACCUM><<<grid2, LB_P2_ROWS * LB_P2_SEGS, smem2, stream>>>(p, a.get(), nullptr, 0);
    }
    CUDA_CHECK(cudaGetLastError());
    lb_launch_count++;
}

template <int NB>
static void lb_mv_run_res(ggml_backend_cuda_context & ctx, const lb_params & p, int nslices_target) {
    cudaStream_t stream = ctx.stream();
    const int coltiles = (int) ((p.n + NB - 1) / NB);
    const int nblk_x   = (int) ((p.rb + LB_P1_JT - 1) / LB_P1_JT);
    int nslices = std::max(1, nslices_target / std::max(1, nblk_x * coltiles));
    nslices = (int) std::min<int64_t>(nslices, std::max<int64_t>(1, p.d_in / 8));
    nslices = std::min(nslices, lb_max_slices(p));
    const int64_t max_slice = std::max<int64_t>(1, (int64_t) lb_p1_tile_bytes() / (int64_t) (sizeof(float) * 2 * NB) - 3);
    nslices = (int) std::max<int64_t>(nslices, (p.d_in + max_slice - 1) / max_slice);
    const int slice_len = (int) ((p.d_in + nslices - 1) / nslices);
    nslices = (int) ((p.d_in + slice_len - 1) / slice_len);

    const int64_t pstride = p.rb * 8;
    ggml_cuda_pool_alloc<float> part(ctx.pool(ggml_cuda_get_device()), (size_t) 2 * nslices * p.n * pstride);

    const size_t xg_words = ((size_t) NB * slice_len + 3) & ~(size_t) 3;
    const size_t smem1 = sizeof(float) * (2 * xg_words + (size_t) LB_P1_IL * LB_P1_JT * 8);
    const size_t smpbo = ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo;
    GGML_ASSERT(smem1 <= smpbo);
    if (smem1 > 48 * 1024) {
        CUDA_SET_SHARED_MEMORY_LIMIT(lb_p1_partial_res<NB>, smpbo);
    }
    lb_p1_partial_res<NB><<<dim3(nblk_x, nslices, coltiles), dim3(LB_P1_JT, LB_P1_IL), smem1, stream>>>(p, part.get(), slice_len, nslices);
    CUDA_CHECK(cudaGetLastError());
    lb_launch_count++;

    const bool fuse = lb_fuse_enabled() && (int64_t) 2 * nslices * NB * pstride <= LB_FUSE_MAX_LOADS * 2;
    ggml_cuda_pool_alloc<float> a(ctx.pool(ggml_cuda_get_device()));
    if (!fuse) {
        a.alloc((size_t) 2 * p.n * pstride);
        const int64_t total = p.n * pstride;
        lb_p1_reduce_res<<<(int) ((total + 255) / 256), 256, 0, stream>>>(p, part.get(), a.get(), nslices);
        CUDA_CHECK(cudaGetLastError());
        lb_launch_count++;
    }

    const size_t smem2 = sizeof(float) * ((size_t) 2 * NB * pstride + (size_t) LB_P2_SEGS * LB_P2_ROWS * NB);
    GGML_ASSERT(smem2 <= smpbo);
    const dim3 grid2((unsigned) ((p.d_out + LB_P2_ROWS - 1) / LB_P2_ROWS), coltiles);
    if (fuse) {
        if (smem2 > 48 * 1024) {
            CUDA_SET_SHARED_MEMORY_LIMIT((lb_p2_res<NB, true>), smpbo);
        }
        lb_p2_res<NB, true><<<grid2, LB_P2_ROWS * LB_P2_SEGS, smem2, stream>>>(p, nullptr, part.get(), nslices);
    } else {
        if (smem2 > 48 * 1024) {
            CUDA_SET_SHARED_MEMORY_LIMIT((lb_p2_res<NB, false>), smpbo);
        }
        lb_p2_res<NB, false><<<grid2, LB_P2_ROWS * LB_P2_SEGS, smem2, stream>>>(p, a.get(), nullptr, 0);
    }
    CUDA_CHECK(cudaGetLastError());
    lb_launch_count++;
}

// Smallest batch tile in {1, 2, 4, 8} covering n columns, shrunk until the latent vector fits in shared memory.
static int lb_pick_nb(const lb_params & p) {
    const size_t smpbo = ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo;
    int nb = p.n >= 8 ? 8 : p.n >= 4 ? 4 : p.n >= 2 ? 2 : 1;
    while (nb > 1 && sizeof(float) * ((size_t) nb * p.rb * 8 + (size_t) LB_P2_SEGS * LB_P2_ROWS * nb) > smpbo) {
        nb /= 2;
    }
    return nb;
}

static bool lb_can_fuse_res_mv(const lb_params & p, int nb) {
    if (!p.has_res || p.r != p.r_r) {
        return false;
    }
    const size_t smpbo = ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo;
    const size_t smem2 = sizeof(float) * ((size_t) 2 * nb * p.rb * 8 + (size_t) LB_P2_SEGS * LB_P2_ROWS * nb);
    return smem2 <= smpbo && lb_p1_tile_bytes() >= sizeof(float) * 2 * (size_t) nb * 8;
}

template <bool ACCUM = false>
static void lb_mat_vec_single(ggml_backend_cuda_context & ctx, const lb_params & p) {
    const int target = lb_sm_count();
    switch (lb_pick_nb(p)) {
        case 8: lb_mv_run<8, ACCUM>(ctx, p, target); break;
        case 4: lb_mv_run<4, ACCUM>(ctx, p, target); break;
        case 2: lb_mv_run<2, ACCUM>(ctx, p, target); break;
        default: lb_mv_run<1, ACCUM>(ctx, p, target); break;
    }
}

// ---------------------------------------------------------------- drop-in OCP MXINT8/6/4 K-sliced G=32 popcount decode path
//
// Activated via GGML_CUDA_LITTLEBIT_MXINT=8 (or 1 -> 8, 6, 4, or moe/auto -> 8 for MoE LITTLEBIT_MUL_MAT_ID only).
// Uses OCP microscaling group size G=32 symmetric integer quantization (MXINT8: lossless PPL 1.5265 vs 1.5272 on
// Qwen4-35B-A3B without retraining, zero GGUF changes). Repacks U [E][d_out][rb] -> uint32_t [E][d_out][nw_r] and
// transposes V [E][d_in][rb] -> uint32_t [E][r][nw_in] lazily once per cacheable weight tensor (outside CUDA graph
// capture, with VRAM headroom check and buffer-free invalidation), then runs 2 kernel launches total for fused
// primary + residual decode at full SM occupancy (keeping Phase 2 latent vector in exact FP32 SMEM).

struct lb_w32_key {
    const uint8_t * u;
    const uint8_t * v;
    int64_t d_out, d_in, r, n_exp;
    bool operator==(const lb_w32_key & o) const {
        return u == o.u && v == o.v && d_out == o.d_out && d_in == o.d_in && r == o.r && n_exp == o.n_exp;
    }
};

struct lb_w32_key_hash {
    size_t operator()(const lb_w32_key & k) const {
        size_t h = std::hash<const void *>{}(k.u) ^ (std::hash<const void *>{}(k.v) << 1);
        h ^= std::hash<int64_t>{}(k.d_out) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int64_t>{}(k.d_in)  + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int64_t>{}(k.r)     + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int64_t>{}(k.n_exp) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct lb_w32_entry {
    uint32_t * u_w32 = nullptr;   // [E][d_out][nw_r]
    uint32_t * v_w32 = nullptr;   // [E][r][nw_in]
    int64_t u_es_w32 = 0;         // uint32 elements per expert
    int64_t v_es_w32 = 0;
    int nw_r  = 0;
    int nw_in = 0;
    bool failed = false;          // true if VRAM headroom insufficient
};

static std::mutex lb_w32_mu;
static std::unordered_map<lb_w32_key, lb_w32_entry, lb_w32_key_hash> lb_w32_caches[GGML_CUDA_MAX_DEVICES];

void ggml_cuda_littlebit_invalidate_buffer(int device, const void * base, size_t size) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || base == nullptr || size == 0) {
        return;
    }
    const uintptr_t lo = reinterpret_cast<uintptr_t>(base);
    const uintptr_t hi = lo + size;
    std::lock_guard<std::mutex> lock(lb_w32_mu);
    auto & cache = lb_w32_caches[device];
    if (cache.empty()) {
        return;
    }
    for (auto it = cache.begin(); it != cache.end(); ) {
        const uintptr_t pu = reinterpret_cast<uintptr_t>(it->first.u);
        const uintptr_t pv = reinterpret_cast<uintptr_t>(it->first.v);
        if ((pu >= lo && pu < hi) || (pv >= lo && pv < hi)) {
            if (it->second.u_w32) { cudaFree(it->second.u_w32); }
            if (it->second.v_w32) { cudaFree(it->second.v_w32); }
            it = cache.erase(it);
        } else {
            ++it;
        }
    }
}

static __global__ void lb_repack_u_w32_kernel(
        const uint8_t * __restrict__ u, const int64_t u_stride, const int64_t u_es,
        uint32_t * __restrict__ u_w32, const int64_t n_exp, const int64_t d_out, const int64_t r, const int64_t rb, const int nw_r) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = n_exp * d_out * nw_r;
    if (idx >= total) return;
    const int w = (int) (idx % nw_r);
    const int64_t rem = idx / nw_r;
    const int64_t k = rem % d_out;
    const int64_t e = rem / d_out;
    const uint8_t * row = u + e * u_es + k * u_stride;
    uint32_t word = 0u;
    const int b0 = w * 4;
#pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        if (b0 + bi < rb) {
            word |= ((uint32_t) row[b0 + bi]) << (bi * 8);
        }
    }
    const int bit_start = w * 32;
    if (bit_start + 32 > r) {
        const int valid = (int) (r - bit_start);
        if (valid <= 0) {
            word = 0u;
        } else if (valid < 32) {
            word &= (1u << valid) - 1u;
        }
    }
    u_w32[idx] = word;
}

static __global__ void lb_repack_v_w32_t_kernel(
        const uint8_t * __restrict__ v, const int64_t v_stride, const int64_t v_es,
        uint32_t * __restrict__ v_w32, const int64_t n_exp, const int64_t d_in, const int64_t r, const int nw_in) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = n_exp * r * nw_in;
    if (idx >= total) return;
    const int w = (int) (idx % nw_in);
    const int64_t rem = idx / nw_in;
    const int64_t j = rem % r;
    const int64_t e = rem / r;
    const uint8_t * ve = v + e * v_es;
    const int64_t jb = j >> 3;
    const uint32_t jmask = 1u << (j & 7);
    const int64_t i0 = (int64_t) w * 32;
    const int len = (int) min((int64_t) 32, d_in - i0);
    uint32_t word = 0u;
    for (int ii = 0; ii < len; ++ii) {
        if (ve[(i0 + ii) * v_stride + jb] & jmask) {
            word |= (1u << ii);
        }
    }
    v_w32[idx] = word;
}

static const lb_w32_entry * lb_w32_get_or_build(
        int device, const uint8_t * u, int64_t u_stride, int64_t u_es,
        const uint8_t * v, int64_t v_stride, int64_t v_es,
        int64_t d_out, int64_t d_in, int64_t r, int64_t rb, int64_t n_exp, cudaStream_t stream) {
    const int64_t E = n_exp > 0 ? n_exp : 1;
    lb_w32_key key{u, v, d_out, d_in, r, E};
    std::lock_guard<std::mutex> lock(lb_w32_mu);
    auto & cache = lb_w32_caches[device];
    auto it = cache.find(key);
    if (it != cache.end()) {
        return it->second.failed ? nullptr : &it->second;
    }

    lb_w32_entry ent{};
    ent.nw_r  = (int) ((r + 31) / 32);
    ent.nw_in = (int) ((d_in + 31) / 32);
    ent.u_es_w32 = d_out * ent.nw_r;
    ent.v_es_w32 = r * ent.nw_in;
    const size_t u_bytes = sizeof(uint32_t) * (size_t) E * (size_t) ent.u_es_w32;
    const size_t v_bytes = sizeof(uint32_t) * (size_t) E * (size_t) ent.v_es_w32;
    const size_t headroom = (size_t) 512 << 20;

    // Perform one-time allocation and weight repack OUTSIDE any active CUDA stream capture
    // so the repack kernels are never baked into a captured CUDA graph.
    cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
    const bool exchanged = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);

    static cudaStream_t repack_streams[GGML_CUDA_MAX_DEVICES] = {nullptr};
    if (repack_streams[device] == nullptr) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&repack_streams[device], cudaStreamNonBlocking));
    }
    cudaStream_t rstream = repack_streams[device];

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b <= u_bytes + v_bytes + headroom) {
        if (exchanged) { cudaThreadExchangeStreamCaptureMode(&prev_mode); }
        ent.failed = true;
        cache.emplace(key, ent);
        return nullptr;
    }
    if (cudaMalloc(&ent.u_w32, u_bytes) != cudaSuccess || cudaMalloc(&ent.v_w32, v_bytes) != cudaSuccess) {
        if (ent.u_w32) { cudaFree(ent.u_w32); ent.u_w32 = nullptr; }
        if (ent.v_w32) { cudaFree(ent.v_w32); ent.v_w32 = nullptr; }
        cudaGetLastError();
        if (exchanged) { cudaThreadExchangeStreamCaptureMode(&prev_mode); }
        ent.failed = true;
        cache.emplace(key, ent);
        return nullptr;
    }

    const int64_t nu = E * d_out * ent.nw_r;
    const int64_t nv = E * r * ent.nw_in;
    lb_repack_u_w32_kernel<<<(unsigned) ((nu + 255) / 256), 256, 0, rstream>>>(
            u, u_stride, n_exp > 0 ? u_es : 0, ent.u_w32, E, d_out, r, rb, ent.nw_r);
    lb_repack_v_w32_t_kernel<<<(unsigned) ((nv + 255) / 256), 256, 0, rstream>>>(
            v, v_stride, n_exp > 0 ? v_es : 0, ent.v_w32, E, d_in, r, ent.nw_in);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(rstream));
    if (exchanged) { cudaThreadExchangeStreamCaptureMode(&prev_mode); }
    GGML_UNUSED(stream);

    auto res = cache.emplace(key, ent);
    return &res.first->second;
}

static __device__ __forceinline__ float lb_mx_warp_max_f32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, v, o));
    return v;
}

static __device__ __forceinline__ int32_t lb_mx_warp_sum_i32(int32_t v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, v, o);
    return v;
}

struct lb_mx_ptrs {
    const uint32_t * u_w32;
    const uint32_t * v_w32;
    int64_t u_es_w32;
    int64_t v_es_w32;
};

template <int P, int NPATHS>
static __global__ void __launch_bounds__(256) lb_mxint_p1_kslice(
        const lb_params p, const lb_mx_ptrs m0, const lb_mx_ptrs m1,
        float * __restrict__ part, const int nw_in, const int nslices) {
    // OCP MXINT microscaling: G=32 (1 FP32 scale per 32-element uint32_t word), 4 words (128 elems) per K-slice block.
    constexpr int G    = 128;
    constexpr int GW   = 4;
    constexpr int QMAX = (1 << (P - 1)) - 1;
    __shared__ uint32_t planes[NPATHS][GW][P];
    __shared__ float    sc_s[NPATHS][GW];
    __shared__ int32_t  sq_s[NPATHS][GW];

    const int sl   = blockIdx.y;
    const int64_t b = blockIdx.z;
    const int64_t i0 = (int64_t) sl * G;
    const int w0   = sl * GW;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    int64_t e = 0;
    const float * xb = nullptr;
    if (p.ids == nullptr) {
        xb = p.x + b * p.x_stride;
    } else {
        const int64_t gc = p.c0 + b;
        e  = p.ids[(gc / p.n_used) * p.ids_stride + gc % p.n_used];
        xb = p.x + (gc / p.n_used) * p.x_tok_stride + ((gc % p.n_used) % p.n_x) * p.x_stride;
    }

    // 8 warps = up to 2 paths x 4 words (1 warp per 32-element MXINT group in parallel!)
    if (wid < NPATHS * GW) {
        const int path = wid / GW;
        const int w    = wid % GW;
        const half * gp = (path == 0) ? (p.g + e * p.g_es) : (p.g_r + e * p.g_r_es);
        const int64_t i = i0 + w * 32 + lane;
        const float v = (i < p.d_in) ? (xb[i] * __half2float(gp[i])) : 0.0f;
        const float amax = lb_mx_warp_max_f32(fabsf(v));
        const float sc = amax > 0.0f ? (amax / (float) QMAX) : 1.0f;
        const float inv_sc = 1.0f / sc;
        int8_t qi = 0;
        if (i < p.d_in) {
            float qf = rintf(v * inv_sc);
            qf = fminf(fmaxf(qf, (float) -QMAX), (float) QMAX);
            qi = (int8_t) (int) qf;
        }
        const uint32_t qb = (uint32_t) (uint8_t) qi;
#pragma unroll
        for (int bp = 0; bp < P; ++bp) {
            const uint32_t mask = __ballot_sync(GGML_CUDA_FULL_THREAD_MASK, (i < p.d_in) && (((qb >> bp) & 1u) != 0));
            if (lane == 0) planes[path][w][bp] = mask;
        }
        const int32_t sq = lb_mx_warp_sum_i32((int32_t) qi);
        if (lane == 0) {
            sc_s[path][w] = sc;
            sq_s[path][w] = sq;
        }
    }
    __syncthreads();

    const int64_t j = (int64_t) blockIdx.x * 256 + tid;
    if (j >= p.r) return;

#pragma unroll
    for (int path = 0; path < NPATHS; ++path) {
        const uint32_t * vbase = (path == 0) ? (m0.v_w32 + e * m0.v_es_w32) : (m1.v_w32 + e * m1.v_es_w32);
        const uint32_t * vw = vbase + j * nw_in + w0;
        float acc = 0.0f;
#pragma unroll
        for (int w = 0; w < GW; ++w) {
            if (w0 + w < nw_in) {
                const uint32_t wb = vw[w];
                int32_t sum_bq = 0;
#pragma unroll
                for (int bp = 0; bp < P; ++bp) {
                    const int32_t c = __popc(wb & planes[path][w][bp]);
                    sum_bq += (bp == P - 1) ? -(c << (P - 1)) : (c << bp);
                }
                const int32_t dot = 2 * sum_bq - sq_s[path][w];
                acc += (float) dot * sc_s[path][w];
            }
        }
        part[(((int64_t) path * nslices + sl) * p.n + b) * p.r + j] = acc;
    }
}

template <int P, int NPATHS>
static __global__ void __launch_bounds__(256) lb_mxint_p2_fused(
        const lb_params p, const lb_mx_ptrs m0, const lb_mx_ptrs m1,
        const float * __restrict__ part, const int nw_r, const int nslices) {
    // Phase 2 keeps latent vector a[path][j] in exact FP32 in SMEM so Dual-SVID's exponentially decaying
    // singular values l[0] >> l[r-1] suffer ZERO quantization error, while reading 32-bit packed U_w32.
    const int r_pad = nw_r * 32;
    extern __shared__ float smem_f[];
    float * sa = smem_f;   // [NPATHS][r_pad]

    const int64_t b = blockIdx.y;
    const int tid   = threadIdx.x;

    int64_t e = 0;
    if (p.ids != nullptr) {
        const int64_t gc = p.c0 + b;
        e = p.ids[(gc / p.n_used) * p.ids_stride + gc % p.n_used];
    }

    for (int t = tid; t < NPATHS * r_pad; t += 256) {
        const int path = t / r_pad;
        const int j    = t % r_pad;
        float v = 0.0f;
        if (j < p.r) {
            float s = 0.0f;
            for (int sl = 0; sl < nslices; ++sl) {
                s += part[(((int64_t) path * nslices + sl) * p.n + b) * p.r + j];
            }
            const half * lp = (path == 0) ? (p.l + e * p.l_es) : (p.l_r + e * p.l_r_es);
            v = s * __half2float(lp[j]);
        }
        sa[t] = v;
    }
    __syncthreads();

    constexpr int ROWS_PER_BLK = 64;
    constexpr int TP_ROW = 256 / ROWS_PER_BLK;   // 4 threads per output row
    const int row_loc = tid / TP_ROW;
    const int sub     = tid % TP_ROW;
    const int64_t k   = (int64_t) blockIdx.x * ROWS_PER_BLK + row_loc;
    if (k >= p.d_out) return;

    float y_sum = 0.0f;
#pragma unroll
    for (int path = 0; path < NPATHS; ++path) {
        const uint32_t * ubase = (path == 0) ? (m0.u_w32 + e * m0.u_es_w32) : (m1.u_w32 + e * m1.u_es_w32);
        const uint32_t * urow  = ubase + k * nw_r;
        const float * sap      = sa + path * r_pad;
        float acc = 0.0f;
        for (int w = sub; w < nw_r; w += TP_ROW) {
            const uint32_t wb = urow[w];
            const float * aw  = sap + w * 32;
#pragma unroll
            for (int bit = 0; bit < 32; ++bit) {
                const float av = aw[bit];
                acc += ((wb >> bit) & 1u) ? av : -av;
            }
        }
        acc += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, acc, 1);
        acc += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, acc, 2);
        if (sub == 0) {
            const half * hp = (path == 0) ? (p.h + e * p.h_es) : (p.h_r + e * p.h_r_es);
            y_sum += acc * __half2float(hp[k]);
        }
    }
    if (sub == 0) {
        p.y[b * p.y_stride + k] = y_sum;
    }
}

static int lb_mxint_bits(bool is_moe) {
    const char * m = getenv("GGML_CUDA_LITTLEBIT_MXINT");
    if (m == nullptr || m[0] == '\0' || strcmp(m, "0") == 0) {
        return 0;
    }
    if (strcmp(m, "moe") == 0 || strcmp(m, "auto") == 0) return is_moe ? 8 : 0;
    if (strcmp(m, "1") == 0 || strcmp(m, "8") == 0) return 8;
    if (strcmp(m, "6") == 0) return 6;
    if (strcmp(m, "4") == 0) return 4;
    return 0;
}

static bool lb_mxint_try_run(ggml_backend_cuda_context & ctx, const lb_params & p) {
    const int bits = lb_mxint_bits(p.ids != nullptr);
    if (bits == 0) return false;
    if (!p.weights_cacheable) return false;
    if (p.r < 8) return false;
    if (p.has_res && p.r != p.r_r) return false;

    const int id = ggml_cuda_get_device();
    cudaStream_t stream = ctx.stream();
    const int npaths = p.has_res ? 2 : 1;
    const int nw_r = (int) ((p.r + 31) / 32);
    const size_t sm2 = sizeof(float) * (size_t) npaths * (size_t) nw_r * 32;
    if (sm2 > ggml_cuda_info().devices[id].smpbo) {
        return false;
    }

    const lb_w32_entry * e0 = lb_w32_get_or_build(
            id, p.u, p.u_stride, p.u_es, p.v, p.v_stride, p.v_es, p.d_out, p.d_in, p.r, p.rb, p.n_exp, stream);
    if (e0 == nullptr) return false;

    const lb_w32_entry * e1 = e0;
    if (p.has_res) {
        e1 = lb_w32_get_or_build(
                id, p.u_r, p.u_r_stride, p.u_r_es, p.v_r, p.v_r_stride, p.v_r_es, p.d_out, p.d_in, p.r_r, p.rb_r, p.n_exp, stream);
        if (e1 == nullptr) return false;
    }

    const int nslices = (int) ((p.d_in + 127) / 128);
    ggml_cuda_pool_alloc<float> part(ctx.pool(id), (size_t) npaths * (size_t) nslices * (size_t) p.n * (size_t) p.r);
    const lb_mx_ptrs m0{e0->u_w32, e0->v_w32, e0->u_es_w32, e0->v_es_w32};
    const lb_mx_ptrs m1{e1->u_w32, e1->v_w32, e1->u_es_w32, e1->v_es_w32};
    const dim3 g1((unsigned) ((p.r + 255) / 256), (unsigned) nslices, (unsigned) p.n);
    const dim3 g2((unsigned) ((p.d_out + 63) / 64), (unsigned) p.n);

    auto launch = [&](auto p_tag, auto np_tag) {
        constexpr int PP = decltype(p_tag)::value;
        constexpr int NP = decltype(np_tag)::value;
        lb_mxint_p1_kslice<PP, NP><<<g1, 256, 0, stream>>>(p, m0, m1, part.get(), e0->nw_in, nslices);
        lb_mxint_p2_fused<PP, NP><<<g2, 256, sm2, stream>>>(p, m0, m1, part.get(), e0->nw_r, nslices);
    };
    if (npaths == 2) {
        if (bits == 8)      launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{});
        else if (bits == 6) launch(std::integral_constant<int, 6>{}, std::integral_constant<int, 2>{});
        else                launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    } else {
        if (bits == 8)      launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{});
        else if (bits == 6) launch(std::integral_constant<int, 6>{}, std::integral_constant<int, 1>{});
        else                launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
    }
    lb_launch_count.fetch_add(2, std::memory_order_relaxed);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static void lb_mat_vec(ggml_backend_cuda_context & ctx, const lb_params & p) {
    if (lb_mxint_try_run(ctx, p)) {
        return;
    }
    if (p.has_res) {
        const int target = lb_sm_count();
        int nb = p.n >= 8 ? 8 : p.n >= 4 ? 4 : p.n >= 2 ? 2 : 1;
        while (nb > 1 && !lb_can_fuse_res_mv(p, nb)) {
            nb /= 2;
        }
        if (lb_can_fuse_res_mv(p, nb)) {
            switch (nb) {
                case 8: lb_mv_run_res<8>(ctx, p, target); return;
                case 4: lb_mv_run_res<4>(ctx, p, target); return;
                case 2: lb_mv_run_res<2>(ctx, p, target); return;
                default: lb_mv_run_res<1>(ctx, p, target); return;
            }
        }
        lb_mat_vec_single<false>(ctx, p);
        lb_mat_vec_single<true>(ctx, lb_res_params(p));
        return;
    }
    lb_mat_vec_single<false>(ctx, p);
}

// ---------------------------------------------------------------- tile path (packed bits -> shared memory -> tensor cores)

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define LB_HAVE_TILE 1
#include <mma.h>

static constexpr int LB_T_TN = 64;   // output columns per block (4 fragments of 16 per warp)
static constexpr int LB_T_TK = 64;   // K step: eight packed bytes of sign bits per weight row
// threads per block: one warp per 16 rows of the block's row tile (TM = 64 or 128)

static int64_t lb_up(const int64_t v, const int64_t m) { return (v + m - 1) / m * m; }

// Expand 8 sign bits (bit k = sign of entry k, 1 = +1) to eight +-1 F16 values, one 16-byte store.
static __device__ __forceinline__ void lb_expand8(half * dst, const uint32_t byte) {
    uint32_t o[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        // +1.0h = 0x3C00, -1.0h = 0xBC00
        const uint32_t lo = ((byte >> (2 * k)) & 1u) ? 0x3C00u : 0xBC00u;
        const uint32_t hi = ((byte >> (2 * k + 1)) & 1u) ? 0x3C00u : 0xBC00u;
        o[k] = lo | (hi << 16);
    }
    *reinterpret_cast<uint4 *>(dst) = make_uint4(o[0], o[1], o[2], o[3]);
}

// Build a compact device-side list of live (expert, row_tile) blocks from expert bounds[0..n_exp].
// Eliminates dead-CTA grid explosion (e.g. 98.4% dead blocks on Qwen4 E=256 pp512) with zero host readback (CUDA-graph safe).
static __global__ void __launch_bounds__(256) lb_build_tile_schedule(
        const int32_t * __restrict__ bounds, const int n_exp, const int tm,
        int32_t * __restrict__ tile_e, int32_t * __restrict__ tile_r0, int32_t * __restrict__ n_live_tiles) {
    __shared__ int32_t wsum[8];
    __shared__ int32_t carry;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    if (tid == 0) {
        carry = 0;
    }
    __syncthreads();

    for (int e0 = 0; e0 < n_exp; e0 += 256) {
        const int e = e0 + tid;
        int32_t nt = 0;
        if (e < n_exp) {
            const int32_t m = bounds[e + 1] - bounds[e];
            nt = m > 0 ? (m + tm - 1) / tm : 0;
        }
        int32_t incl = nt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int32_t t = __shfl_up_sync(GGML_CUDA_FULL_THREAD_MASK, incl, o);
            if (lane >= o) {
                incl += t;
            }
        }
        if (lane == 31) {
            wsum[wid] = incl;
        }
        __syncthreads();
        int32_t before = 0;
        for (int w = 0; w < wid; ++w) {
            before += wsum[w];
        }
        const int32_t off = carry + before + incl - nt;
        for (int32_t t = 0; t < nt; ++t) {
            tile_e[off + t]  = e;
            tile_r0[off + t] = t * tm;
        }
        __syncthreads();
        if (tid == 255) {
            carry += before + incl;
        }
        __syncthreads();
    }
    if (tid == 0) {
        *n_live_tiles = carry;
    }
}

// One block (always 128 threads = 4 warps) computes a TM x 64 tile of
//   PHASE 1: a16[s][j] = F16(l_e[j] * sum_i F16(x[pair s][i] * g_e[i]) * V_e[i][j])    (rows s, N = rank, K = d_in)
//   PHASE 2: y[pair s][k] = h_e[k] * sum_j a16[s][j] * U_e[k][j]                         (rows s, N = d_out, K = rank)
// Multi-warp partition across (TM, TN=64):
//   TM=16 -> 1x4 warps (each warp 16x16, FRAGS=1)
//   TM=32 -> 2x2 warps (each warp 16x32, FRAGS=2)
//   TM=64 -> 4x1 warps (each warp 16x64, FRAGS=4)
// When tile_e != nullptr (MoE), blockIdx.x indexes the compact live tile schedule (tile_e, tile_r0); otherwise plain op (e = 0).
template <int PHASE, int TM, bool ACCUM = false>
static __global__ void __launch_bounds__(128) lb_tile_gemm(const lb_params p, const int32_t * __restrict__ bounds,
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ tile_e, const int32_t * __restrict__ tile_r0,
        const int32_t * __restrict__ n_live_tiles, half * __restrict__ a16, const int64_t lda16,
        float * __restrict__ part, const int ksplit, const int64_t kslice, const int64_t n_rows) {
    using namespace nvcuda;
    constexpr int ASTR    = LB_T_TK + 8;                              // A tile row stride (halves)
    constexpr int BSTR    = PHASE == 1 ? LB_T_TN + 8 : LB_T_TK + 8;   // B tile row stride (halves)
    constexpr int LB_T_NT = 128;                                      // always 4 warps/block for full SM occupancy at TM=16/32/64
    constexpr int A_PER   = TM * LB_T_TK / 4 / LB_T_NT;               // 2 (TM=16), 4 (TM=32), 8 (TM=64)
    constexpr int WM      = TM / 16;                                  // warps along M: 1, 2, 4
    constexpr int WN      = 4 / WM;                                   // warps along N: 4, 2, 1
    constexpr int FRAGS   = (LB_T_TN / WN) / 16;                      // 16x16 N-fragments per warp: 1, 2, 4
    __shared__ __align__(16) half As[TM * ASTR];
    __shared__ __align__(16) half Bs[PHASE == 1 ? LB_T_TK * BSTR : LB_T_TN * BSTR];
    __shared__ __align__(16) float stage[4][16 * 16];

    int64_t e = 0;
    int64_t row_tile = 0;
    const int ks = ksplit > 1 ? (int) blockIdx.z : 0;   // phase 1 only: this block's slice of K
    if (tile_e != nullptr) {
        const int t = (int) blockIdx.x;
        if (t >= *n_live_tiles) {
            return;   // whole block, before any barrier
        }
        e        = tile_e[t];
        row_tile = tile_r0[t];
    } else {
        e        = 0;
        row_tile = (int64_t) blockIdx.x * TM;
    }
    const int64_t s0 = bounds ? bounds[e] : 0;
    const int64_t m  = bounds ? bounds[e + 1] - s0 : p.n;
    if (row_tile >= m) {
        return;   // whole block, before any barrier
    }
    const int64_t n_base = (int64_t) blockIdx.y * LB_T_TN;
    const int tid  = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int wm   = warp / WN;
    const int wn   = warp % WN;
    const int r_off = wm * 16;
    const int c_off = wn * (LB_T_TN / WN);

    const int64_t Kfull = PHASE == 1 ? p.d_in : p.r;
    const int64_t kbeg  = ksplit > 1 ? (int64_t) ks * kslice : 0;
    const int64_t K     = ksplit > 1 ? min(Kfull, kbeg + kslice) : Kfull;
    if (kbeg >= K) {
        // empty slice: contribute zeros so the reduction reads defined memory
        if (PHASE == 1 && part != nullptr) {
            for (int t = tid; t < TM * LB_T_TN; t += LB_T_NT) {
                const int64_t row = row_tile + t / LB_T_TN;
                if (row < m) part[((int64_t) ks * n_rows + s0 + row) * lda16 + n_base + t % LB_T_TN] = 0.0f;
            }
        }
        return;
    }

    const uint8_t * wbits = PHASE == 1 ? p.v + e * p.v_es : p.u + e * p.u_es;
    const int64_t   wrows = PHASE == 1 ? p.d_in : p.d_out;   // rows of the packed matrix
    const half *    gsc   = p.g + e * p.g_es;

    // A staging: thread handles group q = tid + t * LB_T_NT of 4 consecutive K entries of row q / (TK/4)
    const int a_col = (tid % (LB_T_TK / 4)) * 4;
    const float * a_x[A_PER];     // phase 1: activation row pointer (nullptr: row past the end)
    const half *  a_h[A_PER];     // phase 2: a16 row pointer
#pragma unroll
    for (int t = 0; t < A_PER; ++t) {
        const int64_t srow = row_tile + (tid + t * LB_T_NT) / (LB_T_TK / 4);
        a_x[t] = nullptr; a_h[t] = nullptr;
        if (srow < m) {
            const int64_t pair = s0 + srow;
            if (PHASE == 1) {
                const int64_t pr = ids_dst ? ids_dst[pair] : pair;
                a_x[t] = p.ids ? p.x + (pr / p.n_used) * p.x_tok_stride + ((pr % p.n_used) % p.n_x) * p.x_stride
                               : p.x + pr * p.x_stride;
            } else {
                a_h[t] = a16 + pair * lda16;
            }
        }
    }
    // B staging: PHASE 1: 64 K rows x 8 bytes (jb = byte of the rank axis); PHASE 2: 64 weight rows x 8 bytes (K bytes)
    // 512 bytes per step over 128 threads: four per thread
    float4 ra[A_PER];
    uint2  rah[A_PER];
    constexpr int B_PER = 512 / LB_T_NT;
    uint32_t rb_[B_PER];

    auto fetch = [&](const int64_t k0) {
#pragma unroll
        for (int t = 0; t < A_PER; ++t) {
            if (PHASE == 1) {
                float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
                if (a_x[t] != nullptr && k0 + a_col < K) {
                    const int64_t i = k0 + a_col;
                    if (i + 3 < K && (((uintptr_t) (a_x[t] + i)) & 15) == 0) {
                        xv = *reinterpret_cast<const float4 *>(a_x[t] + i);
                    } else {
                        xv.x = a_x[t][i];
                        xv.y = i + 1 < K ? a_x[t][i + 1] : 0.f;
                        xv.z = i + 2 < K ? a_x[t][i + 2] : 0.f;
                        xv.w = i + 3 < K ? a_x[t][i + 3] : 0.f;
                    }
                    const half * gp = gsc + i;
                    xv.x *= __half2float(gp[0]);
                    if (i + 1 < K) xv.y *= __half2float(gp[1]);
                    if (i + 2 < K) xv.z *= __half2float(gp[2]);
                    if (i + 3 < K) xv.w *= __half2float(gp[3]);
                }
                ra[t] = xv;
            } else {
                uint2 hv = make_uint2(0, 0);
                if (a_h[t] != nullptr && k0 + a_col < lda16) {   // a16 is zero past r and lda16 is a multiple of 64
                    hv = *reinterpret_cast<const uint2 *>(a_h[t] + k0 + a_col);
                }
                rah[t] = hv;
            }
        }
#pragma unroll
        for (int t = 0; t < B_PER; ++t) {
            const int q = tid + t * LB_T_NT;     // 0..511
            const int row = q / 8, jb = q % 8;   // weight row within the step (PHASE 2) / K row (PHASE 1)
            uint32_t byte = 0x100u;              // bit 8 set: out of range, expands to zeros
            if (PHASE == 1) {
                const int64_t i = k0 + row, jbyte = n_base / 8 + jb;
                if (i < wrows && jbyte < p.rb) byte = wbits[i * p.v_stride + jbyte];
            } else {
                const int64_t k = n_base + row, jbyte = k0 / 8 + jb;
                if (k < wrows && jbyte < p.rb) byte = wbits[k * p.u_stride + jbyte];
            }
            rb_[t] = byte;
        }
    };
    auto commit = [&]() {
#pragma unroll
        for (int t = 0; t < A_PER; ++t) {
            const int row = (tid + t * LB_T_NT) / (LB_T_TK / 4);
            half * dst = &As[row * ASTR + a_col];
            if (PHASE == 1) {
                const __half2 lo = __floats2half2_rn(ra[t].x, ra[t].y);
                const __half2 hi = __floats2half2_rn(ra[t].z, ra[t].w);
                *reinterpret_cast<uint2 *>(dst) = make_uint2(*reinterpret_cast<const uint32_t *>(&lo), *reinterpret_cast<const uint32_t *>(&hi));
            } else {
                *reinterpret_cast<uint2 *>(dst) = rah[t];
            }
        }
#pragma unroll
        for (int t = 0; t < B_PER; ++t) {
            const int q = tid + t * LB_T_NT;
            const int row = q / 8, jb = q % 8;
            half * dst = &Bs[row * BSTR + jb * 8];
            if (rb_[t] & 0x100u) {
                *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
            } else {
                lb_expand8(dst, rb_[t]);
            }
        }
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[FRAGS];
#pragma unroll
    for (int c = 0; c < FRAGS; ++c) {
        wmma::fill_fragment(acc[c], 0.0f);
    }

    fetch(kbeg);
    for (int64_t k0 = kbeg; k0 < K; k0 += LB_T_TK) {
        commit();
        __syncthreads();
        if (k0 + LB_T_TK < K) {
            fetch(k0 + LB_T_TK);   // in flight while the tensor cores work on this step
        }
#pragma unroll
        for (int kk = 0; kk < LB_T_TK; kk += 16) {
            if (PHASE == 2 && k0 + kk >= p.r) {
                break;
            }
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, &As[r_off * ASTR + kk], ASTR);
#pragma unroll
            for (int c = 0; c < FRAGS; ++c) {
                const int col_loc = c_off + c * 16;
                if (PHASE == 1 && n_base + col_loc >= p.r) {
                    continue;
                }
                if (PHASE == 1) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
                    wmma::load_matrix_sync(fb, &Bs[kk * BSTR + col_loc], BSTR);
                    wmma::mma_sync(acc[c], fa, fb, acc[c]);
                } else {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fb, &Bs[col_loc * BSTR + kk], BSTR);
                    wmma::mma_sync(acc[c], fa, fb, acc[c]);
                }
            }
        }
        __syncthreads();
    }

    const int64_t r0 = row_tile + r_off;
#pragma unroll
    for (int c = 0; c < FRAGS; ++c) {
        const int64_t n0 = n_base + c_off + c * 16;
        wmma::store_matrix_sync(stage[warp], acc[c], 16, wmma::mem_row_major);
        __syncwarp();
        for (int t = lane; t < 256; t += 32) {
            const int64_t row = r0 + t / 16;
            const int64_t n   = n0 + t % 16;
            if (row >= m) {
                continue;
            }
            const float v = stage[warp][t];
            if (PHASE == 1 && part != nullptr) {
                part[((int64_t) ks * n_rows + s0 + row) * lda16 + n] = v;
            } else if (PHASE == 1) {
                if (n < lda16) {
                    a16[(s0 + row) * lda16 + n] = __float2half(n < p.r ? v * __half2float(p.l[e * p.l_es + n]) : 0.0f);
                }
            } else if (n < p.d_out) {
                const int64_t pair = s0 + row;
                const int64_t dst_idx = (ids_dst ? (int64_t) ids_dst[pair] * p.y_stride : pair * p.y_stride) + n;
                const float out_v = __fmul_rn(v, __half2float(p.h[e * p.h_es + n]));
                if (ACCUM) {
                    p.y[dst_idx] = __fadd_rn(p.y[dst_idx], out_v);
                } else {
                    p.y[dst_idx] = out_v;
                }
            }
        }
        __syncwarp();
    }
}

// Fixed-order sum of the K slices of phase 1, l applied, F16 (bit-deterministic, no atomics).
template <int TM>
static __global__ void __launch_bounds__(128) lb_tile_p1_reduce(const lb_params p, const int32_t * __restrict__ bounds,
        const int32_t * __restrict__ tile_e, const int32_t * __restrict__ tile_r0, const int32_t * __restrict__ n_live_tiles,
        const float * __restrict__ part, half * __restrict__ a16, const int64_t lda16, const int ksplit, const int64_t n_rows) {
    int64_t e = 0;
    int64_t row_tile = 0;
    if (tile_e != nullptr) {
        const int t = (int) blockIdx.x;
        if (t >= *n_live_tiles) {
            return;
        }
        e        = tile_e[t];
        row_tile = tile_r0[t];
    } else {
        e        = 0;
        row_tile = (int64_t) blockIdx.x * TM;
    }
    const int64_t s0 = bounds ? bounds[e] : 0;
    const int64_t m  = bounds ? bounds[e + 1] - s0 : p.n;
    if (row_tile >= m) {
        return;
    }
    const int64_t n_base = (int64_t) blockIdx.y * LB_T_TN;
    for (int t = threadIdx.x; t < TM * LB_T_TN; t += 128) {
        const int64_t row = row_tile + t / LB_T_TN;
        const int64_t n   = n_base + t % LB_T_TN;
        if (row >= m) {
            continue;
        }
        float sum = 0.0f;
        for (int k = 0; k < ksplit; ++k) {
            sum += part[((int64_t) k * n_rows + s0 + row) * lda16 + n];
        }
        a16[(s0 + row) * lda16 + n] = __float2half(n < p.r ? sum * __half2float(p.l[e * p.l_es + n]) : 0.0f);
    }
}

static int lb_pick_tile_tm(const int64_t n_rows, const int n_groups, const bool has_bounds) {
    if (const char * ov = getenv("GGML_CUDA_LITTLEBIT_TM"); ov != nullptr && ov[0] != '\0') {
        const int v = atoi(ov);
        if (v == 16 || v == 32 || v == 64) {
            return v;
        }
    }
    if (has_bounds) {
        const int64_t avg_m = n_rows / std::max(1, n_groups);
        if (avg_m <= 24) return 16;   // e.g. Qwen4 E=256 pp512 (avg 16 rows/expert)
        if (avg_m <= 96) return 32;   // e.g. Qwen4 E=256 pp2048 (avg 64 rows/expert)
        return 64;                    // e.g. Granite E=32 pp512/pp2048 (avg 128..512 rows/expert)
    }
    if (n_rows <= 24) return 16;
    if (n_rows <= 48) return 32;
    return 64;
}

// Both phases for one factor path using the compact schedule (MoE) or plain grid (n_groups = 1).
template <int TM, bool ACCUM = false>
static void lb_tile_run_tm(ggml_backend_cuda_context & ctx, const lb_params & p, const int32_t * bounds, const int32_t * ids_dst,
        const int32_t * tile_e, const int32_t * tile_r0, const int32_t * n_live_tiles, const int64_t grid_x,
        const int64_t n_rows, const int n_groups) {
    cudaStream_t stream = ctx.stream();
    const int id = ggml_cuda_get_device();
    const int64_t lda16 = lb_up(p.r, LB_T_TN);
    ggml_cuda_pool_alloc<half> a16(ctx.pool(id), (size_t) n_rows * lda16);
    const int64_t nt1 = lda16 / LB_T_TN;
    const int64_t ksteps = (p.d_in + LB_T_TK - 1) / LB_T_TK;
    const int64_t live = bounds ? std::max<int64_t>(1, grid_x * nt1) : grid_x * nt1;
    const int64_t want = 2 * (int64_t) lb_sm_count();
    int ksplit = 1;
    while (ksplit < 8 && live * ksplit < want && ksteps / (ksplit * 2) >= 8) {
        ksplit *= 2;
    }
    const int64_t kslice = ((ksteps + ksplit - 1) / ksplit) * LB_T_TK;
    ggml_cuda_pool_alloc<float> part(ctx.pool(id));
    if (ksplit > 1) {
        part.alloc((size_t) ksplit * n_rows * lda16);
    }
    const dim3 grid1((unsigned) grid_x, (unsigned) nt1, (unsigned) ksplit);
    lb_tile_gemm<1, TM, false><<<grid1, 128, 0, stream>>>(p, bounds, ids_dst, tile_e, tile_r0, n_live_tiles,
            a16.get(), lda16, ksplit > 1 ? part.get() : nullptr, ksplit, kslice, n_rows);
    CUDA_CHECK(cudaGetLastError());
    if (ksplit > 1) {
        lb_tile_p1_reduce<TM><<<dim3((unsigned) grid_x, (unsigned) nt1, 1), 128, 0, stream>>>(
                p, bounds, tile_e, tile_r0, n_live_tiles, part.get(), a16.get(), lda16, ksplit, n_rows);
        CUDA_CHECK(cudaGetLastError());
    }
    lb_tile_gemm<2, TM, ACCUM><<<dim3((unsigned) grid_x, (unsigned) ((p.d_out + LB_T_TN - 1) / LB_T_TN), 1), 128, 0, stream>>>(
            p, bounds, ids_dst, tile_e, tile_r0, n_live_tiles, a16.get(), lda16, nullptr, 1, 0, n_rows);
    CUDA_CHECK(cudaGetLastError());
}

static void lb_tile_run(ggml_backend_cuda_context & ctx, const lb_params & p, const int32_t * bounds, const int32_t * ids_dst,
        const int64_t n_rows, const int n_groups) {
    cudaStream_t stream = ctx.stream();
    const int id = ggml_cuda_get_device();
    const int tm = lb_pick_tile_tm(n_rows, n_groups, bounds != nullptr);

    ggml_cuda_pool_alloc<int32_t> tile_e(ctx.pool(id));
    ggml_cuda_pool_alloc<int32_t> tile_r0(ctx.pool(id));
    ggml_cuda_pool_alloc<int32_t> n_live_tiles(ctx.pool(id));
    int64_t grid_x = (n_rows + tm - 1) / tm;
    if (bounds != nullptr) {
        // Tight CUDA-graph-safe upper bound on live tiles across n_groups experts: <= min(n_rows, floor(n_rows/TM) + n_groups)
        grid_x = std::max<int64_t>(1, std::min<int64_t>(n_rows, n_rows / tm + n_groups));
        tile_e.alloc((size_t) grid_x);
        tile_r0.alloc((size_t) grid_x);
        n_live_tiles.alloc(1);
        lb_build_tile_schedule<<<1, 256, 0, stream>>>(bounds, n_groups, tm, tile_e.get(), tile_r0.get(), n_live_tiles.get());
        CUDA_CHECK(cudaGetLastError());
    }

    auto dispatch = [&](const lb_params & pp, bool accum) {
        if (accum) {
            if (tm == 16)      lb_tile_run_tm<16, true>(ctx, pp, bounds, ids_dst, tile_e.get(), tile_r0.get(), n_live_tiles.get(), grid_x, n_rows, n_groups);
            else if (tm == 32) lb_tile_run_tm<32, true>(ctx, pp, bounds, ids_dst, tile_e.get(), tile_r0.get(), n_live_tiles.get(), grid_x, n_rows, n_groups);
            else               lb_tile_run_tm<64, true>(ctx, pp, bounds, ids_dst, tile_e.get(), tile_r0.get(), n_live_tiles.get(), grid_x, n_rows, n_groups);
        } else {
            if (tm == 16)      lb_tile_run_tm<16, false>(ctx, pp, bounds, ids_dst, tile_e.get(), tile_r0.get(), n_live_tiles.get(), grid_x, n_rows, n_groups);
            else if (tm == 32) lb_tile_run_tm<32, false>(ctx, pp, bounds, ids_dst, tile_e.get(), tile_r0.get(), n_live_tiles.get(), grid_x, n_rows, n_groups);
            else               lb_tile_run_tm<64, false>(ctx, pp, bounds, ids_dst, tile_e.get(), tile_r0.get(), n_live_tiles.get(), grid_x, n_rows, n_groups);
        }
    };

    dispatch(p, false);
    if (p.has_res) {
        // Reuse the same sorted pair list + compact tile schedule for the residual path, accumulating directly into p.y (no ggml_add).
        dispatch(lb_res_params(p), true);
    }
}

// ---------------------------------------------------------------- prepacked Binary Tensor Core (sm_80+ m16n8k256.b1.and.popc) prefill path
//
// Activated via GGML_CUDA_LITTLEBIT_BMMA = 1 | all | auto | 8 | 6 | 4 | moe | moe8 | moe6 | moe4 | dense (default 0 / off).
// Uses per-K=256 (G=256) MXINT-P symmetric quantization packed into P bit-planes via __ballot_sync (lb_bmma_quant_pack_g256),
// followed by native 1-bit Tensor Core GEMM (mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc) reading the cached
// uint32_t weights from lb_w32_get_or_build directly without any F16 weight unpacking. Supports both dense prefill (n >= 32)
// and grouped MoE prefill (via lb_ids_sort + lb_build_tile_schedule), single-path and fused primary + residual.
#define LB_HAVE_BMMA 1

static constexpr int64_t LB_BMMA_MIN_N         = 32;
static constexpr int64_t LB_BMMA_MOE_MIN_PAIRS = 128;

static int lb_bmma_bits(const bool is_moe) {
    const char * m = getenv("GGML_CUDA_LITTLEBIT_BMMA");
    if (m == nullptr || m[0] == '\0' || strcmp(m, "0") == 0 || strcmp(m, "off") == 0) {
        return 0;
    }
    if (strcmp(m, "1") == 0 || strcmp(m, "all") == 0 || strcmp(m, "auto") == 0 || strcmp(m, "8") == 0) {
        return 8;
    }
    if (strcmp(m, "6") == 0) return 6;
    if (strcmp(m, "4") == 0) return 4;
    if (strcmp(m, "moe") == 0 || strcmp(m, "moe8") == 0) return is_moe ? 8 : 0;
    if (strcmp(m, "moe6") == 0) return is_moe ? 6 : 0;
    if (strcmp(m, "moe4") == 0) return is_moe ? 4 : 0;
    if (strcmp(m, "dense") == 0 || strcmp(m, "dense8") == 0) return !is_moe ? 8 : 0;
    if (strcmp(m, "dense6") == 0) return !is_moe ? 6 : 0;
    if (strcmp(m, "dense4") == 0) return !is_moe ? 4 : 0;
    return 0;
}

static __device__ __forceinline__ void lb_bmma_m16n8k256_and_popc(
        int32_t d[4], const uint32_t a[4], const uint32_t b[2]) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    GGML_UNUSED_VARS(d, a, b);
    NO_DEVICE_CODE;
#endif
}

// Prepack activations into per-G=256 MXINT-P bit-planes, scales, and integer sums:
//   q_planes[gk_idx][m][bp][w] (uint32_t, w in 0..7)
//   q_scale[gk_idx][m]         (float)
//   q_sumq[gk_idx][m]          (int32_t)
// PHASE == 1: reads x * g (dense or sorted MoE rows via ids_dst), K = p.d_in.
// PHASE == 2: reads FP32 latent a_in[M_total][r], K = p.r.
// Trailing bits past K are masked to zero so odd K / odd ranks (e.g. r=153, 391, 488, 819) are exact.
template <int PHASE, int P>
static __global__ void __launch_bounds__(128) lb_bmma_quant_pack_g256(
        const lb_params p,
        const float   * __restrict__ a_in,
        const int32_t * __restrict__ ids_dst,
        uint32_t      * __restrict__ q_planes,
        float         * __restrict__ q_scale,
        int32_t       * __restrict__ q_sumq,
        const int64_t M_total) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BK   = 256;
    constexpr int BW   = 8;
    constexpr int QMAX = (1 << (P - 1)) - 1;

    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int64_t m = (int64_t) blockIdx.x * 4 + warp;
    if (m >= M_total) {
        return;
    }

    const int gk_idx = (int) blockIdx.y;
    const int64_t K  = (PHASE == 1) ? p.d_in : p.r;
    const int64_t k0 = (int64_t) gk_idx * BK;

    const float * xrow = nullptr;
    const half  * gsc  = nullptr;
    if (PHASE == 1) {
        if (ids_dst != nullptr) {
            const int32_t pair = ids_dst[m];
            const int64_t tok  = (int64_t) (pair / p.n_used);
            const int64_t slot = (int64_t) (pair % p.n_used);
            const int64_t e    = (int64_t) p.ids[tok * p.ids_stride + slot];
            xrow = p.x + tok * p.x_tok_stride + (slot % p.n_x) * p.x_stride;
            gsc  = p.g + e * p.g_es;
        } else {
            xrow = p.x + m * p.x_stride;
            gsc  = p.g;
        }
    } else {
        xrow = a_in + m * p.r;
    }

    float vals[BW];
    float amax = 0.0f;
#pragma unroll
    for (int w = 0; w < BW; ++w) {
        const int64_t gk = k0 + w * 32 + lane;
        float v = 0.0f;
        if (gk < K) {
            v = xrow[gk];
            if (PHASE == 1) {
                v *= __half2float(gsc[gk]);
            }
        }
        vals[w] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    amax = lb_mx_warp_max_f32(amax);
    const float sc     = amax > 0.0f ? (amax / (float) QMAX) : 1.0f;
    const float inv_sc = sc > 0.0f ? (1.0f / sc) : 0.0f;
    int32_t lsum = 0;

    uint32_t * dst_p = q_planes + (((int64_t) gk_idx * M_total + m) * P) * BW;
#pragma unroll
    for (int w = 0; w < BW; ++w) {
        const int64_t gk = k0 + w * 32 + lane;
        int8_t qi = 0;
        if (gk < K) {
            float qf = rintf(vals[w] * inv_sc);
            qf = fminf(fmaxf(qf, (float) -QMAX), (float) QMAX);
            qi = (int8_t) (int) qf;
            lsum += (int32_t) qi;
        }
        const uint32_t qb = (uint32_t) (uint8_t) qi;
#pragma unroll
        for (int bp = 0; bp < P; ++bp) {
            const uint32_t mask = __ballot_sync(GGML_CUDA_FULL_THREAD_MASK, (gk < K) && (((qb >> bp) & 1u) != 0));
            if (lane == 0) {
                dst_p[bp * BW + w] = mask;
            }
        }
    }
    const int32_t sq = lb_mx_warp_sum_i32(lsum);
    if (lane == 0) {
        q_scale[(int64_t) gk_idx * M_total + m] = sc;
        q_sumq[(int64_t) gk_idx * M_total + m]  = sq;
    }
#else
    GGML_UNUSED_VARS(p, a_in, ids_dst, q_planes, q_scale, q_sumq, M_total);
    NO_DEVICE_CODE;
#endif
}

// Prepacked Binary Tensor Core GEMM (m16n8k256.b1.and.popc) for both dense and grouped MoE prefill:
//   PHASE == 1: out = a_out[pair][j] = l_e[j] * sum_i V_e[i][j] * (g_e[i] * x[pair][i])
//   PHASE == 2: out = p.y[dst_row][k] (= or +=) h_e[k] * sum_j U_e[k][j] * a[pair][j]
template <int PHASE, int BM, int BN, int P, bool ACCUM = false>
static __global__ void __launch_bounds__(128) lb_bmma_gemm_prepacked(
        const lb_params p,
        const uint32_t * __restrict__ w_w32,
        const int64_t                 w_es_w32,
        const uint32_t * __restrict__ q_planes,
        const float    * __restrict__ q_scale,
        const int32_t  * __restrict__ q_sumq,
        const int32_t  * __restrict__ bounds,
        const int32_t  * __restrict__ ids_dst,
        const int32_t  * __restrict__ tile_e,
        const int32_t  * __restrict__ tile_r0,
        const int32_t  * __restrict__ n_live_tiles,
        float          * __restrict__ a_out,
        const int64_t M_total, const int nw, const int ng_k) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BW     = 8;
    constexpr int WM     = BM / 16;          // 1 (BM=16), 2 (BM=32), 4 (BM=64)
    constexpr int WN     = 4 / WM;           // 4, 2, 1
    constexpr int NTILES = (BN / WN) / 8;    // m16n8 tiles per warp: 2, 4, 8, or 16

    __shared__ __align__(16) uint32_t As[BM][P][BW];
    __shared__ __align__(16) uint32_t Bs[BN][BW];

    int64_t e        = 0;
    int64_t row_tile = 0;
    if (tile_e != nullptr) {
        const int t = (int) blockIdx.x;
        if (t >= *n_live_tiles) {
            return;   // whole CTA exits before any barrier
        }
        e        = tile_e[t];
        row_tile = tile_r0[t];
    } else {
        e        = 0;
        row_tile = (int64_t) blockIdx.x * BM;
    }
    const int64_t s0 = bounds ? (int64_t) bounds[e] : 0;
    const int64_t m  = bounds ? (int64_t) bounds[e + 1] - s0 : M_total;
    if (row_tile >= m) {
        return;   // whole CTA exits before any barrier
    }

    const int64_t N        = (PHASE == 1) ? p.r : p.d_out;
    const int64_t n0       = (int64_t) blockIdx.y * BN;
    const uint32_t * we    = w_w32 + e * w_es_w32;
    const half * out_scale = (PHASE == 1) ? (p.l + e * p.l_es) : (p.h + e * p.h_es);

    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int th      = lane & 3;
    const int wm      = warp / WN;
    const int wn      = warp % WN;
    const int warp_m0 = wm * 16;
    const int warp_n0 = wn * (BN / WN);

    float acc_f[NTILES][4];
#pragma unroll
    for (int t = 0; t < NTILES; ++t) {
        acc_f[t][0] = acc_f[t][1] = acc_f[t][2] = acc_f[t][3] = 0.0f;
    }

    for (int gk_idx = 0; gk_idx < ng_k; ++gk_idx) {
        const int w0 = gk_idx * BW;

        // 1. Load packed 1-bit weights Bs[BN][8] directly from cached w_w32 (zero unpacking, pad tail words with 0)
        for (int idx = tid; idx < BN * (BW / 2); idx += 128) {
            const int bn     = idx >> 2;
            const int w2     = (idx & 3) * 2;
            const int64_t gn = n0 + bn;
            const uint32_t v0 = (gn < N && w0 + w2     < nw) ? we[gn * nw + w0 + w2]     : 0u;
            const uint32_t v1 = (gn < N && w0 + w2 + 1 < nw) ? we[gn * nw + w0 + w2 + 1] : 0u;
            Bs[bn][w2]     = v0;
            Bs[bn][w2 + 1] = v1;
        }

        // 2. Coalesced uint4 load of prepacked activation bit-planes As[BM][P][8]
        const uint32_t * qp_g = q_planes + (int64_t) gk_idx * M_total * P * BW;
        constexpr int total_u4 = BM * P * 2;
        for (int idx = tid; idx < total_u4; idx += 128) {
            const int bm        = idx / (P * 2);
            const int rem       = idx % (P * 2);
            const int bp        = rem >> 1;
            const int half_w    = (rem & 1) * 4;
            const int64_t r_loc = row_tile + bm;
            if (r_loc < m) {
                const int64_t gm = s0 + r_loc;
                const uint4 v = *reinterpret_cast<const uint4 *>(qp_g + ((int64_t) gm * P + bp) * BW + half_w);
                *reinterpret_cast<uint4 *>(&As[bm][bp][half_w]) = v;
            } else {
                *reinterpret_cast<uint4 *>(&As[bm][bp][half_w]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 3. Fire P x NTILES native 1-bit m16n8k256.b1.and.popc Tensor Core instructions
        int32_t sum_bq[NTILES][4];
#pragma unroll
        for (int t = 0; t < NTILES; ++t) {
            sum_bq[t][0] = sum_bq[t][1] = sum_bq[t][2] = sum_bq[t][3] = 0;
        }

        uint32_t fb[NTILES][2];
#pragma unroll
        for (int t = 0; t < NTILES; ++t) {
            const int bn = warp_n0 + t * 8 + grp;
            fb[t][0] = Bs[bn][th];
            fb[t][1] = Bs[bn][4 + th];
        }

#pragma unroll
        for (int bp = 0; bp < P; ++bp) {
            uint32_t fa[4];
            fa[0] = As[warp_m0 + grp][bp][th];
            fa[1] = As[warp_m0 + grp + 8][bp][th];
            fa[2] = As[warp_m0 + grp][bp][4 + th];
            fa[3] = As[warp_m0 + grp + 8][bp][4 + th];
#pragma unroll
            for (int t = 0; t < NTILES; ++t) {
                int32_t d[4] = {0, 0, 0, 0};
                lb_bmma_m16n8k256_and_popc(d, fa, fb[t]);
                if (bp == P - 1) {
                    sum_bq[t][0] -= (d[0] << (P - 1));
                    sum_bq[t][1] -= (d[1] << (P - 1));
                    sum_bq[t][2] -= (d[2] << (P - 1));
                    sum_bq[t][3] -= (d[3] << (P - 1));
                } else {
                    sum_bq[t][0] += (d[0] << bp);
                    sum_bq[t][1] += (d[1] << bp);
                    sum_bq[t][2] += (d[2] << bp);
                    sum_bq[t][3] += (d[3] << bp);
                }
            }
        }

        // 4. Recombine per-group G=256 integer result with group scale into FP32 accumulators
        const int64_t r_loc0 = row_tile + warp_m0 + grp;
        const int64_t r_loc1 = r_loc0 + 8;
        const int64_t gm0    = s0 + r_loc0;
        const int64_t gm1    = s0 + r_loc1;
        const float   sc0 = (r_loc0 < m) ? q_scale[(int64_t) gk_idx * M_total + gm0] : 0.0f;
        const float   sc1 = (r_loc1 < m) ? q_scale[(int64_t) gk_idx * M_total + gm1] : 0.0f;
        const int32_t sq0 = (r_loc0 < m) ? q_sumq[(int64_t) gk_idx * M_total + gm0]  : 0;
        const int32_t sq1 = (r_loc1 < m) ? q_sumq[(int64_t) gk_idx * M_total + gm1]  : 0;
#pragma unroll
        for (int t = 0; t < NTILES; ++t) {
            acc_f[t][0] += (float) (2 * sum_bq[t][0] - sq0) * sc0;
            acc_f[t][1] += (float) (2 * sum_bq[t][1] - sq0) * sc0;
            acc_f[t][2] += (float) (2 * sum_bq[t][2] - sq1) * sc1;
            acc_f[t][3] += (float) (2 * sum_bq[t][3] - sq1) * sc1;
        }
        __syncthreads();
    }

    // Epilogue: apply l (PHASE 1) -> FP32 latent a_out, or h (PHASE 2) -> p.y (write or accumulate)
#pragma unroll
    for (int t = 0; t < NTILES; ++t) {
        const int64_t col0   = n0 + warp_n0 + t * 8 + th * 2;
        const int64_t col1   = col0 + 1;
        const int64_t r_loc0 = row_tile + warp_m0 + grp;
        const int64_t r_loc1 = r_loc0 + 8;
        if (r_loc0 < m) {
            const int64_t pair0 = s0 + r_loc0;
            if (PHASE == 1) {
                if (col0 < N) a_out[pair0 * N + col0] = acc_f[t][0] * __half2float(out_scale[col0]);
                if (col1 < N) a_out[pair0 * N + col1] = acc_f[t][1] * __half2float(out_scale[col1]);
            } else {
                const int64_t dst_row0 = ids_dst ? (int64_t) ids_dst[pair0] : pair0;
                if (col0 < N) {
                    const float v = __fmul_rn(acc_f[t][0], __half2float(out_scale[col0]));
                    p.y[dst_row0 * p.y_stride + col0] = ACCUM ? __fadd_rn(p.y[dst_row0 * p.y_stride + col0], v) : v;
                }
                if (col1 < N) {
                    const float v = __fmul_rn(acc_f[t][1], __half2float(out_scale[col1]));
                    p.y[dst_row0 * p.y_stride + col1] = ACCUM ? __fadd_rn(p.y[dst_row0 * p.y_stride + col1], v) : v;
                }
            }
        }
        if (r_loc1 < m) {
            const int64_t pair1 = s0 + r_loc1;
            if (PHASE == 1) {
                if (col0 < N) a_out[pair1 * N + col0] = acc_f[t][2] * __half2float(out_scale[col0]);
                if (col1 < N) a_out[pair1 * N + col1] = acc_f[t][3] * __half2float(out_scale[col1]);
            } else {
                const int64_t dst_row1 = ids_dst ? (int64_t) ids_dst[pair1] : pair1;
                if (col0 < N) {
                    const float v = __fmul_rn(acc_f[t][2], __half2float(out_scale[col0]));
                    p.y[dst_row1 * p.y_stride + col0] = ACCUM ? __fadd_rn(p.y[dst_row1 * p.y_stride + col0], v) : v;
                }
                if (col1 < N) {
                    const float v = __fmul_rn(acc_f[t][3], __half2float(out_scale[col1]));
                    p.y[dst_row1 * p.y_stride + col1] = ACCUM ? __fadd_rn(p.y[dst_row1 * p.y_stride + col1], v) : v;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(p, w_w32, w_es_w32, q_planes, q_scale, q_sumq, bounds, ids_dst, tile_e, tile_r0, n_live_tiles, a_out, M_total, nw, ng_k);
    NO_DEVICE_CODE;
#endif
}

template <int PHASE, int P, bool ACCUM>
static void lb_bmma_launch_gemm(
        cudaStream_t stream, const lb_params & p,
        const uint32_t * w_w32, const int64_t w_es_w32,
        const uint32_t * q_planes, const float * q_scale, const int32_t * q_sumq,
        const int32_t * bounds, const int32_t * ids_dst,
        const int32_t * tile_e, const int32_t * tile_r0, const int32_t * n_live_tiles,
        float * a_out, const int64_t grid_x, const int64_t M_total, const int64_t N,
        const int nw, const int ng_k, const int bm, const int bn) {
    const dim3 grid((unsigned) grid_x, (unsigned) ((N + bn - 1) / bn));
    if (bm == 16) {
        lb_bmma_gemm_prepacked<PHASE, 16, 64, P, ACCUM><<<grid, 128, 0, stream>>>(
                p, w_w32, w_es_w32, q_planes, q_scale, q_sumq, bounds, ids_dst, tile_e, tile_r0, n_live_tiles, a_out, M_total, nw, ng_k);
    } else if (bm == 32) {
        if (bn == 64) {
            lb_bmma_gemm_prepacked<PHASE, 32, 64, P, ACCUM><<<grid, 128, 0, stream>>>(
                    p, w_w32, w_es_w32, q_planes, q_scale, q_sumq, bounds, ids_dst, tile_e, tile_r0, n_live_tiles, a_out, M_total, nw, ng_k);
        } else {
            lb_bmma_gemm_prepacked<PHASE, 32, 128, P, ACCUM><<<grid, 128, 0, stream>>>(
                    p, w_w32, w_es_w32, q_planes, q_scale, q_sumq, bounds, ids_dst, tile_e, tile_r0, n_live_tiles, a_out, M_total, nw, ng_k);
        }
    } else {
        if (bn == 64) {
            lb_bmma_gemm_prepacked<PHASE, 64, 64, P, ACCUM><<<grid, 128, 0, stream>>>(
                    p, w_w32, w_es_w32, q_planes, q_scale, q_sumq, bounds, ids_dst, tile_e, tile_r0, n_live_tiles, a_out, M_total, nw, ng_k);
        } else {
            lb_bmma_gemm_prepacked<PHASE, 64, 128, P, ACCUM><<<grid, 128, 0, stream>>>(
                    p, w_w32, w_es_w32, q_planes, q_scale, q_sumq, bounds, ids_dst, tile_e, tile_r0, n_live_tiles, a_out, M_total, nw, ng_k);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int P, bool ACCUM>
static void lb_bmma_run_path(
        ggml_backend_cuda_context & ctx, const lb_params & p, const lb_w32_entry * ent,
        const int32_t * bounds, const int32_t * ids_dst,
        const int32_t * tile_e, const int32_t * tile_r0, const int32_t * n_live_tiles,
        const int64_t grid_x_moe, const int bm_moe, const int64_t n_rows) {
    cudaStream_t stream = ctx.stream();
    const int id        = ggml_cuda_get_device();
    const int ng_in     = (int) ((p.d_in + 255) / 256);
    const int ng_r      = (int) ((p.r + 255) / 256);
    const int ng_max    = std::max(ng_in, ng_r);

    ggml_cuda_pool_alloc<uint32_t> q_planes(ctx.pool(id), (size_t) ng_max * (size_t) n_rows * (size_t) P * 8);
    ggml_cuda_pool_alloc<float>    q_scale(ctx.pool(id),  (size_t) ng_max * (size_t) n_rows);
    ggml_cuda_pool_alloc<int32_t>  q_sumq(ctx.pool(id),   (size_t) ng_max * (size_t) n_rows);
    ggml_cuda_pool_alloc<float>    a_out(ctx.pool(id),    (size_t) n_rows * (size_t) p.r);

    const bool is_moe = (bounds != nullptr);
    const int bm1 = is_moe ? bm_moe : (n_rows <= 24 ? 16 : (n_rows <= 64 || p.r <= 1024 ? 32 : 64));
    const int bn1 = (bm1 == 16 || p.r <= 512) ? 64 : 128;
    const int bm2 = is_moe ? bm_moe : (n_rows <= 24 ? 16 : (n_rows <= 64 || p.d_out <= 1024 ? 32 : 64));
    const int bn2 = (bm2 == 16 || p.d_out <= 512) ? 64 : 128;
    const int64_t gx1 = is_moe ? grid_x_moe : (n_rows + bm1 - 1) / bm1;
    const int64_t gx2 = is_moe ? grid_x_moe : (n_rows + bm2 - 1) / bm2;

    // Phase 1: prepack (x * g) into G=256 bit-planes, then BMMA against v_w32 -> FP32 latent a_out
    const dim3 gq1((unsigned) ((n_rows + 3) / 4), (unsigned) ng_in);
    lb_bmma_quant_pack_g256<1, P><<<gq1, 128, 0, stream>>>(
            p, nullptr, ids_dst, q_planes.get(), q_scale.get(), q_sumq.get(), n_rows);
    CUDA_CHECK(cudaGetLastError());
    lb_launch_count++;
    lb_bmma_launch_gemm<1, P, false>(
            stream, p, ent->v_w32, ent->v_es_w32,
            q_planes.get(), q_scale.get(), q_sumq.get(),
            bounds, ids_dst, tile_e, tile_r0, n_live_tiles,
            a_out.get(), gx1, n_rows, p.r, ent->nw_in, ng_in, bm1, bn1);
    lb_launch_count++;

    // Phase 2: prepack latent a_out into G=256 bit-planes, then BMMA against u_w32 -> y (write or accumulate)
    const dim3 gq2((unsigned) ((n_rows + 3) / 4), (unsigned) ng_r);
    lb_bmma_quant_pack_g256<2, P><<<gq2, 128, 0, stream>>>(
            p, a_out.get(), ids_dst, q_planes.get(), q_scale.get(), q_sumq.get(), n_rows);
    CUDA_CHECK(cudaGetLastError());
    lb_launch_count++;
    lb_bmma_launch_gemm<2, P, ACCUM>(
            stream, p, ent->u_w32, ent->u_es_w32,
            q_planes.get(), q_scale.get(), q_sumq.get(),
            bounds, ids_dst, tile_e, tile_r0, n_live_tiles,
            nullptr, gx2, n_rows, p.d_out, ent->nw_r, ng_r, bm2, bn2);
    lb_launch_count++;
}

static bool lb_bmma_get_weights(
        const int id, const lb_params & p, cudaStream_t stream,
        const lb_w32_entry * & e0, const lb_w32_entry * & e1) {
    e0 = nullptr;
    e1 = nullptr;
    if (!p.weights_cacheable || p.r <= 0 || p.d_in <= 0 || p.d_out <= 0) {
        return false;
    }
    if (!ampere_mma_available(ggml_cuda_info().devices[id].cc)) {
        return false;
    }
    e0 = lb_w32_get_or_build(
            id, p.u, p.u_stride, p.u_es, p.v, p.v_stride, p.v_es, p.d_out, p.d_in, p.r, p.rb, p.n_exp, stream);
    if (e0 == nullptr) {
        return false;
    }
    if (p.has_res) {
        if (p.r_r <= 0) {
            return false;
        }
        e1 = lb_w32_get_or_build(
                id, p.u_r, p.u_r_stride, p.u_r_es, p.v_r, p.v_r_stride, p.v_r_es, p.d_out, p.d_in, p.r_r, p.rb_r, p.n_exp, stream);
        if (e1 == nullptr) {
            return false;
        }
    }
    return true;
}

static bool lb_bmma_run(
        ggml_backend_cuda_context & ctx, const lb_params & p, const int bits,
        const lb_w32_entry * e0, const lb_w32_entry * e1,
        const int32_t * bounds, const int32_t * ids_dst,
        const int64_t n_rows, const int n_groups) {
    if (n_rows <= 0 || e0 == nullptr || (p.has_res && e1 == nullptr)) {
        return false;
    }
    const int id = ggml_cuda_get_device();
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<int32_t> tile_e(ctx.pool(id));
    ggml_cuda_pool_alloc<int32_t> tile_r0(ctx.pool(id));
    ggml_cuda_pool_alloc<int32_t> n_live_tiles(ctx.pool(id));
    int bm_moe = 32;
    int64_t grid_x_moe = 0;
    if (bounds != nullptr) {
        bm_moe = lb_pick_tile_tm(n_rows, n_groups, true);
        grid_x_moe = std::max<int64_t>(1, std::min<int64_t>(n_rows, n_rows / bm_moe + n_groups));
        tile_e.alloc((size_t) grid_x_moe);
        tile_r0.alloc((size_t) grid_x_moe);
        n_live_tiles.alloc(1);
        lb_build_tile_schedule<<<1, 256, 0, stream>>>(bounds, n_groups, bm_moe, tile_e.get(), tile_r0.get(), n_live_tiles.get());
        CUDA_CHECK(cudaGetLastError());
        lb_launch_count++;
    }

    auto dispatch = [&](const lb_params & pp, const lb_w32_entry * ent, bool accum) {
        if (accum) {
            if (bits == 8)      lb_bmma_run_path<8, true>(ctx, pp, ent, bounds, ids_dst, tile_e.get(), tile_r0.get(), n_live_tiles.get(), grid_x_moe, bm_moe, n_rows);
            else if (bits == 6) lb_bmma_run_path<6, true>(ctx, pp, ent, bounds, ids_dst, tile_e.get(), tile_r0.get(), n_live_tiles.get(), grid_x_moe, bm_moe, n_rows);
            else                lb_bmma_run_path<4, true>(ctx, pp, ent, bounds, ids_dst, tile_e.get(), tile_r0.get(), n_live_tiles.get(), grid_x_moe, bm_moe, n_rows);
        } else {
            if (bits == 8)      lb_bmma_run_path<8, false>(ctx, pp, ent, bounds, ids_dst, tile_e.get(), tile_r0.get(), n_live_tiles.get(), grid_x_moe, bm_moe, n_rows);
            else if (bits == 6) lb_bmma_run_path<6, false>(ctx, pp, ent, bounds, ids_dst, tile_e.get(), tile_r0.get(), n_live_tiles.get(), grid_x_moe, bm_moe, n_rows);
            else                lb_bmma_run_path<4, false>(ctx, pp, ent, bounds, ids_dst, tile_e.get(), tile_r0.get(), n_live_tiles.get(), grid_x_moe, bm_moe, n_rows);
        }
    };

    dispatch(p, e0, false);
    if (p.has_res) {
        dispatch(lb_res_params(p), e1, true);
    }
    return true;
}

static bool lb_bmma_try_run_dense(ggml_backend_cuda_context & ctx, const lb_params & p) {
    const int bits = lb_bmma_bits(false);
    if (bits == 0 || p.n < LB_BMMA_MIN_N) {
        return false;
    }
    const lb_w32_entry * e0 = nullptr;
    const lb_w32_entry * e1 = nullptr;
    if (!lb_bmma_get_weights(ggml_cuda_get_device(), p, ctx.stream(), e0, e1)) {
        return false;
    }
    return lb_bmma_run(ctx, p, bits, e0, e1, nullptr, nullptr, p.n, 1);
}
#else
#define LB_HAVE_TILE 0
#define LB_HAVE_BMMA 0
#endif

// ---------------------------------------------------------------- mat-mat path

// out[row][j] = +-1 (F16) for j < r, 0 for the padding up to ld.
static __global__ void lb_unpack_f16(const uint8_t * __restrict__ bits, const int64_t stride, half * __restrict__ out,
        const int64_t rows, const int64_t r, const int64_t ld) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * ld) {
        return;
    }
    const int64_t row = idx / ld;
    const int64_t j   = idx % ld;
    float val = 0.0f;
    if (j < r) {
        val = ((bits[row * stride + (j >> 3)] >> (j & 7)) & 1u) ? 1.0f : -1.0f;
    }
    out[idx] = __float2half(val);
}

static __global__ void lb_scale_x_f16(const float * __restrict__ x, const int64_t x_stride, const half * __restrict__ g,
        half * __restrict__ out, const int64_t n, const int64_t d_in) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * d_in) {
        return;
    }
    const int64_t b = idx / d_in;
    const int64_t i = idx % d_in;
    out[idx] = __float2half(x[b * x_stride + i] * __half2float(g[i]));
}

// a16[b][j] = F16(a32[b][j] * l[j]) for j < r, 0 in the padding.
static __global__ void lb_scale_a_f16(const float * __restrict__ a32, const half * __restrict__ l, half * __restrict__ out,
        const int64_t n, const int64_t r, const int64_t ld) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * ld) {
        return;
    }
    const int64_t j = idx % ld;
    out[idx] = __float2half(j < r ? a32[idx] * __half2float(l[j]) : 0.0f);
}

static __global__ void lb_scale_rows(float * __restrict__ y, const int64_t y_stride, const half * __restrict__ h,
        const int64_t n, const int64_t d_out) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * d_out) {
        return;
    }
    const int64_t b = idx / d_out;
    const int64_t k = idx % d_out;
    y[b * y_stride + k] *= __half2float(h[k]);
}

static __global__ void lb_scale_rows_add(float * __restrict__ y, const int64_t y_stride, const float * __restrict__ y_add,
        const half * __restrict__ h, const int64_t n, const int64_t d_out) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * d_out) {
        return;
    }
    const int64_t b = idx / d_out;
    const int64_t k = idx % d_out;
    y[b * y_stride + k] = __fadd_rn(y[b * y_stride + k], __fmul_rn(y_add[idx], __half2float(h[k])));
}

static void lb_mat_mat_single(ggml_backend_cuda_context & ctx, const lb_params & p, const bool accum) {
    cudaStream_t stream = ctx.stream();
    const int id = ggml_cuda_get_device();
    const int64_t rp = (p.r + 7) / 8 * 8;   // GEMM K, padded with exact zeros

    ggml_cuda_pool_alloc<half>  vs(ctx.pool(id), (size_t) p.d_in * rp);
    ggml_cuda_pool_alloc<half>  us(ctx.pool(id), (size_t) p.d_out * rp);
    ggml_cuda_pool_alloc<half>  xg(ctx.pool(id), (size_t) p.n * p.d_in);
    ggml_cuda_pool_alloc<float> a32(ctx.pool(id), (size_t) p.n * rp);
    ggml_cuda_pool_alloc<half>  a16(ctx.pool(id), (size_t) p.n * rp);
    ggml_cuda_pool_alloc<float> y_tmp(ctx.pool(id));
    if (accum) {
        y_tmp.alloc((size_t) p.n * p.d_out);
    }

    auto blocks = [](int64_t total) { return (unsigned) ((total + 255) / 256); };
    lb_unpack_f16<<<blocks(p.d_in * rp), 256, 0, stream>>>(p.v, p.v_stride, vs.get(), p.d_in, p.r, rp);
    lb_unpack_f16<<<blocks(p.d_out * rp), 256, 0, stream>>>(p.u, p.u_stride, us.get(), p.d_out, p.r, rp);
    lb_scale_x_f16<<<blocks(p.n * p.d_in), 256, 0, stream>>>(p.x, p.x_stride, p.g, xg.get(), p.n, p.d_in);
    CUDA_CHECK(cudaGetLastError());

    const float alpha = 1.0f;
    const float beta  = 0.0f;
    CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(id), stream));

    // row-major A32[n][rp] = Xg[n][d_in] * Vs[d_in][rp]  ==  column-major A32^T = Vs^T * Xg^T
    CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(id), CUBLAS_OP_N, CUBLAS_OP_N,
            (int) rp, (int) p.n, (int) p.d_in,
            &alpha, vs.get(), CUDA_R_16F, (int) rp,
                    xg.get(), CUDA_R_16F, (int) p.d_in,
            &beta,  a32.get(), CUDA_R_32F, (int) rp,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    lb_scale_a_f16<<<blocks(p.n * rp), 256, 0, stream>>>(a32.get(), p.l, a16.get(), p.n, p.r, rp);
    CUDA_CHECK(cudaGetLastError());

    // row-major Y[n][d_out] = A16[n][rp] * Us[d_out][rp]^T  ==  column-major Y^T = Us * A16^T
    CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(id), CUBLAS_OP_T, CUBLAS_OP_N,
            (int) p.d_out, (int) p.n, (int) rp,
            &alpha, us.get(), CUDA_R_16F, (int) rp,
                    a16.get(), CUDA_R_16F, (int) rp,
            &beta,  accum ? y_tmp.get() : p.y, CUDA_R_32F, (int) (accum ? p.d_out : p.y_stride),
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    if (accum) {
        lb_scale_rows_add<<<blocks(p.n * p.d_out), 256, 0, stream>>>(p.y, p.y_stride, y_tmp.get(), p.h, p.n, p.d_out);
    } else {
        lb_scale_rows<<<blocks(p.n * p.d_out), 256, 0, stream>>>(p.y, p.y_stride, p.h, p.n, p.d_out);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void lb_mat_mat(ggml_backend_cuda_context & ctx, const lb_params & p) {
    lb_mat_mat_single(ctx, p, false);
    if (p.has_res) {
        lb_mat_mat_single(ctx, lb_res_params(p), true);
    }
}

// ---------------------------------------------------------------- integer-activation path (act bits < 16, R1b)
//
// The plain op with littlebit.act_bits in {8, 6, 4}: the same arithmetic as the CPU integer kernel (ggml_compute_forward_littlebit_mul_mat),
// step for step. Activations are int8 codes on the per-token absmax grid (A6 and A4 use the int8 container with their own qmax), the two
// sign GEMMs accumulate +-code in int32 (exact, so any summation order gives the same integer; atomics and warp reductions are safe), and
// the rescale is ((float) acc * s) * scale with explicit IEEE intrinsics (the build uses -use_fast_math, which would otherwise change the
// division and may fuse the multiplications). Result: bit-identical to the CPU kernel, which test-littlebit checks with ==.
//   1. lb_q_input  : block per token, t = x * g, s_t = amax / qmax, codes qt
//   2. lb_q_p1     : acc1[b][j] = sum_i V[i][j] * qt[b][i]     (int32 atomics over d_in slices)
//   3. lb_q_latent : a = ((acc1 * s_t) * l), s_a, codes qa     (block per token)
//   4. lb_q_p2     : y[b][k] = ((sum_j U[k][j] * qa[b][j]) * s_a) * h[k]   (warp per row, int32 warp reduction)
// Overflow: every int32 sum has at most max(d_in, 8 * rb) terms of magnitude <= qmax; the supports_op check requires the bound < 2^31.

static constexpr int LB_Q1_NB    = 4;     // phase 1: batch columns per block
static constexpr int LB_Q1_SLICE = 512;   // phase 1: d_in rows per block
static constexpr int LB_Q2_NB    = 8;     // phase 2: batch columns per warp
static constexpr int LB_Q2_ROWS  = 4;     // phase 2: rows (warps) per block

static __device__ __forceinline__ float lb_q_block_max(float v) {
    __shared__ float red[32];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, v, o));
    }
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) {
        red[wid] = v;
    }
    __syncthreads();
    v = lane < (int) (blockDim.x >> 5) ? red[lane] : 0.0f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, v, o));
    }
    __syncthreads();   // red is reused by the next call
    return v;
}

static __device__ __forceinline__ float lb_q_scale(float amax, int qmax) {
    return amax > 0.0f ? __fdiv_rn(amax, (float) qmax) : 1.0f;
}

static __device__ __forceinline__ int8_t lb_q_code(float v, float s, int qmax) {
    const float q = rintf(__fdiv_rn(v, s));   // half to even
    return (int8_t) (int) fminf(fmaxf(q, (float) -qmax), (float) qmax);
}

static __global__ void lb_q_input(const lb_params p, const int qmax, int8_t * __restrict__ qt, float * __restrict__ s_t) {
    const int64_t b = blockIdx.x;
    const float * xb = p.x + b * p.x_stride;
    float amax = 0.0f;
    for (int64_t i = threadIdx.x; i < p.d_in; i += blockDim.x) {
        amax = fmaxf(amax, fabsf(__fmul_rn(xb[i], __half2float(p.g[i]))));
    }
    amax = lb_q_block_max(amax);
    const float s = lb_q_scale(amax, qmax);
    for (int64_t i = threadIdx.x; i < p.d_in; i += blockDim.x) {
        qt[b * p.d_in + i] = lb_q_code(__fmul_rn(xb[i], __half2float(p.g[i])), s, qmax);
    }
    if (threadIdx.x == 0) {
        s_t[b] = s;
    }
}

// grid (batch tiles, d_in slices, rank-byte tiles of 32), block (32, 8): thread = (rank byte, row lane)
static __global__ void lb_q_p1(const lb_params p, const int8_t * __restrict__ qt, int32_t * __restrict__ acc_out, const int64_t a_stride) {
    __shared__ int8_t qs[LB_Q1_NB * LB_Q1_SLICE];
    const int64_t b0 = (int64_t) blockIdx.x * LB_Q1_NB;
    const int64_t i0 = (int64_t) blockIdx.y * LB_Q1_SLICE;
    const int     ni = (int) min((int64_t) LB_Q1_SLICE, p.d_in - i0);
    const int     tid = threadIdx.y * 32 + threadIdx.x;
    for (int t = tid; t < LB_Q1_NB * LB_Q1_SLICE; t += 256) {
        const int c = t / LB_Q1_SLICE, ii = t % LB_Q1_SLICE;
        qs[t] = (ii < ni && b0 + c < p.n) ? qt[(b0 + c) * p.d_in + i0 + ii] : (int8_t) 0;
    }
    __syncthreads();
    const int64_t jb = (int64_t) blockIdx.z * 32 + threadIdx.x;
    if (jb >= p.rb) {
        return;
    }
    int32_t acc[LB_Q1_NB][8] = {};
    const uint8_t * vp = p.v + i0 * p.v_stride + jb;
    for (int ii = threadIdx.y; ii < ni; ii += 8) {
        const uint32_t byte = vp[(int64_t) ii * p.v_stride];
#pragma unroll
        for (int c = 0; c < LB_Q1_NB; ++c) {
            const int32_t q = qs[c * LB_Q1_SLICE + ii];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[c][k] += ((byte >> k) & 1u) ? q : -q;
            }
        }
    }
#pragma unroll
    for (int c = 0; c < LB_Q1_NB; ++c) {
        if (b0 + c < p.n) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                atomicAdd(&acc_out[(b0 + c) * a_stride + jb * 8 + k], acc[c][k]);
            }
        }
    }
}

static __global__ void lb_q_latent(const lb_params p, const int qmax, const int32_t * __restrict__ acc, const float * __restrict__ s_t,
        int8_t * __restrict__ qa, float * __restrict__ s_a, const int64_t a_stride) {
    const int64_t b = blockIdx.x;
    const float st = s_t[b];
    auto latent = [&](int64_t j) { return __fmul_rn(__fmul_rn((float) acc[b * a_stride + j], st), __half2float(p.l[j])); };
    float amax = 0.0f;
    for (int64_t j = threadIdx.x; j < p.r; j += blockDim.x) {
        amax = fmaxf(amax, fabsf(latent(j)));
    }
    amax = lb_q_block_max(amax);
    const float s = lb_q_scale(amax, qmax);
    for (int64_t j = threadIdx.x; j < a_stride; j += blockDim.x) {
        qa[b * a_stride + j] = j < p.r ? lb_q_code(latent(j), s, qmax) : (int8_t) 0;   // padding slots stay code 0
    }
    if (threadIdx.x == 0) {
        s_a[b] = s;
    }
}

// grid (batch tiles of 8, row tiles of 4), block (32, 4): warp = one output row, lanes over rank bytes
static __global__ void lb_q_p2(const lb_params p, const int8_t * __restrict__ qa, const float * __restrict__ s_a, const int64_t a_stride) {
    const int64_t k  = (int64_t) blockIdx.y * LB_Q2_ROWS + threadIdx.y;
    const int64_t b0 = (int64_t) blockIdx.x * LB_Q2_NB;
    if (k >= p.d_out) {
        return;   // whole warps only: no block-level sync below
    }
    const uint8_t * urow = p.u + k * p.u_stride;
    int32_t acc[LB_Q2_NB] = {};
    for (int64_t jb = threadIdx.x; jb < p.rb; jb += 32) {
        const uint32_t byte = urow[jb];
#pragma unroll
        for (int c = 0; c < LB_Q2_NB; ++c) {
            if (b0 + c < p.n) {
                const uint64_t w = *(const uint64_t *) (qa + (b0 + c) * a_stride + jb * 8);   // a_stride is a multiple of 8, the pool is 256-aligned
#pragma unroll
                for (int bit = 0; bit < 8; ++bit) {
                    const int32_t q = (int8_t) ((w >> (8 * bit)) & 0xffu);
                    acc[c] += ((byte >> bit) & 1u) ? q : -q;
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < LB_Q2_NB; ++c) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc[c] += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, acc[c], o);
        }
    }
    if (threadIdx.x == 0) {
        const float hk = __half2float(p.h[k]);
#pragma unroll
        for (int c = 0; c < LB_Q2_NB; ++c) {
            if (b0 + c < p.n) {
                p.y[(b0 + c) * p.y_stride + k] = __fmul_rn(__fmul_rn((float) acc[c], s_a[b0 + c]), hk);
            }
        }
    }
}

static void lb_int_act(ggml_backend_cuda_context & ctx, const lb_params & p, const int act_bits) {
    const int qmax = (1 << (act_bits - 1)) - 1;
    const int id = ggml_cuda_get_device();
    cudaStream_t stream = ctx.stream();
    const int64_t a_stride = p.rb * 8;
    ggml_cuda_pool_alloc<int8_t>  qt(ctx.pool(id), (size_t) p.n * p.d_in);
    ggml_cuda_pool_alloc<float>   s_t(ctx.pool(id), (size_t) p.n);
    ggml_cuda_pool_alloc<int32_t> acc(ctx.pool(id), (size_t) p.n * a_stride);
    ggml_cuda_pool_alloc<int8_t>  qa(ctx.pool(id), (size_t) p.n * a_stride);
    ggml_cuda_pool_alloc<float>   s_a(ctx.pool(id), (size_t) p.n);

    lb_q_input<<<(unsigned) p.n, 256, 0, stream>>>(p, qmax, qt.get(), s_t.get());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemsetAsync(acc.get(), 0, sizeof(int32_t) * (size_t) p.n * a_stride, stream));
    const dim3 g1((unsigned) ((p.n + LB_Q1_NB - 1) / LB_Q1_NB), (unsigned) ((p.d_in + LB_Q1_SLICE - 1) / LB_Q1_SLICE), (unsigned) ((p.rb + 31) / 32));
    lb_q_p1<<<g1, dim3(32, 8), 0, stream>>>(p, qt.get(), acc.get(), a_stride);
    CUDA_CHECK(cudaGetLastError());
    lb_q_latent<<<(unsigned) p.n, 256, 0, stream>>>(p, qmax, acc.get(), s_t.get(), qa.get(), s_a.get(), a_stride);
    CUDA_CHECK(cudaGetLastError());
    const dim3 g2((unsigned) ((p.n + LB_Q2_NB - 1) / LB_Q2_NB), (unsigned) ((p.d_out + LB_Q2_ROWS - 1) / LB_Q2_ROWS));
    lb_q_p2<<<g2, dim3(32, LB_Q2_ROWS), 0, stream>>>(p, qa.get(), s_a.get(), a_stride);
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------- entry points

bool ggml_cuda_littlebit_mul_mat_supported(const ggml_tensor * op) {
    const int act_bits = ggml_littlebit_get_act_bits(op);
    if (act_bits != 16 && act_bits != 8 && act_bits != 6 && act_bits != 4) {
        return false;
    }
    const ggml_tensor * u = op->src[0];
    const ggml_tensor * x = op->src[1];
    const ggml_tensor * v = op->src[2];
    const ggml_tensor * h = op->src[3];
    const ggml_tensor * g = op->src[4];
    const ggml_tensor * l = op->src[5];
    if (!(u->type == GGML_TYPE_I8 && x->type == GGML_TYPE_F32 && v->type == GGML_TYPE_I8 &&
          h->type == GGML_TYPE_F16 && g->type == GGML_TYPE_F16 && l->type == GGML_TYPE_F16 &&
          op->type == GGML_TYPE_F32)) {
        return false;
    }
    const int64_t r  = l->ne[0];
    const int64_t rb = (r + 7) / 8;
    if (u->ne[0] != rb || v->ne[0] != rb || u->ne[1] != h->ne[0] || v->ne[1] != g->ne[0] || x->ne[0] != g->ne[0]) {
        return false;
    }
    if (x->ne[2] != 1 || x->ne[3] != 1 || x->nb[0] != sizeof(float) || x->nb[1] % sizeof(float) != 0) {
        return false;
    }
    if (!ggml_is_contiguous(op) || !ggml_is_contiguous_rows(u) || !ggml_is_contiguous_rows(v) ||
        !ggml_is_contiguous(h) || !ggml_is_contiguous(g) || !ggml_is_contiguous(l)) {
        return false;
    }
    int64_t rb_max = rb;
    if (op->src[6] != nullptr) {
        if (act_bits != 16) {
            return false;
        }
        const ggml_tensor * ur = op->src[6], * vr = op->src[7], * hr = op->src[8], * gr = op->src[9], * lr = op->src[10];
        if (!vr || !hr || !gr || !lr) {
            return false;
        }
        if (!(ur->type == GGML_TYPE_I8 && vr->type == GGML_TYPE_I8 &&
              hr->type == GGML_TYPE_F16 && gr->type == GGML_TYPE_F16 && lr->type == GGML_TYPE_F16)) {
            return false;
        }
        const int64_t rr = lr->ne[0], rbr = (rr + 7) / 8;
        if (ur->ne[0] != rbr || vr->ne[0] != rbr || ur->ne[1] != u->ne[1] || vr->ne[1] != v->ne[1] ||
            hr->ne[0] != h->ne[0] || gr->ne[0] != g->ne[0]) {
            return false;
        }
        if (!ggml_is_contiguous_rows(ur) || !ggml_is_contiguous_rows(vr) ||
            !ggml_is_contiguous(hr) || !ggml_is_contiguous(gr) || !ggml_is_contiguous(lr)) {
            return false;
        }
        if (rbr > rb_max) rb_max = rbr;
    }
    if (act_bits < 16) {
        // integer path (R1b): no shared-memory plan, but the int32 accumulators must provably not overflow and the grids must fit the launch limits
        return ggml_littlebit_act_overflow_ok(u->ne[0], v->ne[1], act_bits) && x->ne[1] <= (1 << 22) && u->ne[1] <= (1 << 22) && v->ne[1] <= INT32_MAX / 8;
    }
    // Mat-vec needs one batch column's latent vector (+ reduction scratch) in shared memory.
    const size_t smpbo = ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo;
    const size_t need1 = sizeof(float) * ((size_t) rb_max * 8 + (size_t) LB_P2_SEGS * LB_P2_ROWS);
    // Phase 1 needs at least one x*g row per batch column (8 columns) next to its reduction scratch.
    return need1 <= smpbo && lb_p1_tile_bytes() >= sizeof(float) * 8 && x->ne[1] <= INT32_MAX / 8 && u->ne[1] <= INT32_MAX / 8 && v->ne[1] <= INT32_MAX / 8;
}

void ggml_cuda_op_littlebit_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * u = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    GGML_ASSERT(ggml_cuda_littlebit_mul_mat_supported(dst));

    lb_params p{};
    p.u = (const uint8_t *) u->data;
    p.v = (const uint8_t *) v->data;
    p.h = (const half *) dst->src[3]->data;
    p.g = (const half *) dst->src[4]->data;
    p.l = (const half *) dst->src[5]->data;
    p.x = (const float *) x->data;
    p.y = (float *) dst->data;
    p.d_out = u->ne[1];
    p.d_in  = v->ne[1];
    p.r     = dst->src[5]->ne[0];
    p.rb    = u->ne[0];
    p.n     = x->ne[1];
    p.u_stride = u->nb[1];
    p.v_stride = v->nb[1];
    p.x_stride = x->nb[1] / sizeof(float);
    p.y_stride = dst->nb[1] / sizeof(float);
    p.ids = nullptr;
    p.ids_stride = p.n_used = p.n_x = p.x_tok_stride = 0;
    p.u_es = p.v_es = p.h_es = p.g_es = p.l_es = 0;
    p.c0 = 0;
    p.n_exp = 0;
    p.has_res = dst->src[6] != nullptr;
    auto is_persistent_buf = [](const ggml_tensor * t) {
        return t != nullptr && t->buffer != nullptr &&
               ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE;
    };
    p.weights_cacheable = is_persistent_buf(u) && is_persistent_buf(v);
    if (p.has_res) {
        const ggml_tensor * ur = dst->src[6], * vr = dst->src[7];
        p.weights_cacheable = p.weights_cacheable && is_persistent_buf(ur) && is_persistent_buf(vr);
        p.u_r = (const uint8_t *) ur->data;
        p.v_r = (const uint8_t *) vr->data;
        p.h_r = (const half *) dst->src[8]->data;
        p.g_r = (const half *) dst->src[9]->data;
        p.l_r = (const half *) dst->src[10]->data;
        p.r_r = dst->src[10]->ne[0];
        p.rb_r = ur->ne[0];
        p.u_r_stride = ur->nb[1];
        p.v_r_stride = vr->nb[1];
    }

    if (const int act_bits = ggml_littlebit_get_act_bits(dst); act_bits < 16) {
        lb_int_act(ctx, p, act_bits);   // W1Ax: integer path, no fallback to the CPU (GGML_CUDA_LITTLEBIT does not apply)
        return;
    }

    // GGML_CUDA_LITTLEBIT = mv | tile | gemm forces a path (gemm: the old unpack-to-F16 + cuBLAS path, kept as a reference).
    const char * mode = getenv("GGML_CUDA_LITTLEBIT");
    if (mode != nullptr && mode[0] != '\0' && strcmp(mode, "auto") != 0 && strcmp(mode, "mv") != 0 && strcmp(mode, "tile") != 0 && strcmp(mode, "gemm") != 0) {
        GGML_ABORT("GGML_CUDA_LITTLEBIT must be auto, mv, tile or gemm");
    }
    bool use_mm = p.n > LB_MV_MAX_N;
    const bool mode_auto = (mode == nullptr || mode[0] == '\0' || strcmp(mode, "auto") == 0);
#if LB_HAVE_BMMA
    if (mode_auto && lb_bmma_try_run_dense(ctx, p)) {
        return;
    }
#endif
    GGML_UNUSED(mode_auto);
    // The cuBLAS path unpacks both sign matrices to F16 per call: (d_in + d_out) * rank * 2 bytes of scratch. It is faster than the tile
    // kernel on the shapes measured (granitemoe attention, 1.1x; 4096 x 4096, 2x), so it stays the default while that scratch is small;
    // above LB_TILE_PLAIN_SCRATCH the tile kernel (no F16 weights) takes over. GGML_CUDA_LITTLEBIT=tile | gemm forces either.
    const bool big_scratch = sizeof(half) * (size_t) (p.d_in + p.d_out) * (size_t) ((p.r + 7) / 8 * 8) > LB_TILE_PLAIN_SCRATCH;
    if (mode != nullptr && strcmp(mode, "mv") == 0) {
        use_mm = false;
    } else if (mode != nullptr && (strcmp(mode, "gemm") == 0 || strcmp(mode, "tile") == 0)) {
        use_mm = true;
    }
    if (use_mm) {
#if LB_HAVE_TILE
        const bool force_gemm = mode != nullptr && strcmp(mode, "gemm") == 0;
        const bool force_tile = mode != nullptr && strcmp(mode, "tile") == 0;
        if (force_tile || (!force_gemm && big_scratch)) {
            lb_tile_run(ctx, p, nullptr, nullptr, p.n, 1);
            return;
        }
#endif
        lb_mat_mat(ctx, p);
    } else {
        lb_mat_vec(ctx, p);
    }
    GGML_UNUSED(big_scratch);
}

// ---------------------------------------------------------------- expert stacks (GGML_OP_LITTLEBIT_MUL_MAT_ID)

// Below the grouped threshold: one column per (slot, token) pair, each with its own expert's factors, on the fused mat-vec kernels
// (NB = 1): the packed signs are read straight from the expert slice, no dense or F16 copies. Every pair streams its expert once;
// the stacks are small enough to stay in L2. Pairs are launched in chunks so the grid's z dimension (the column tile) stays below its limit.
static constexpr int64_t LB_ID_CHUNK = 16384;

// Prefill: the (token, slot) pairs are sorted by expert (the mm_ids_helper of MUL_MAT_ID: a compact, expert-ordered pair list and
// per-expert bounds, kept on the device), then two grouped tensor-core GEMMs run every expert on its own block of rows:
//   A = (x * g_e) V_e,   Y = (A * l_e) U_e^T,   dst[pair] = h_e * Y
// Grid (row tile, column tile, expert): a tile past its expert's row count exits at once, so empty experts and ragged counts cost
// nothing and need no padding, and nothing is read back to the host (the op stays CUDA-graph safe). All experts' sign factors are
// unpacked once to exact +-1 F16, the x*g gather is one kernel, and the l scale + F16 rounding (GEMM 1) and the h scale + scatter to
// the pair's destination row (GEMM 2) are epilogues of the GEMMs. The F16 intermediates x*g and a*l are the only roundings.
// (A first version ran one cuBLAS GEMM per expert from host-side counts: 3x slower than the mat-vec path, launch bound.)
// Fewer pairs than LB_ID_GROUP_MIN_PAIRS stay on the mat-vec kernels (decode, MTP drafts), where streaming each pair's expert beats
// the extra gather / unpack passes. GGML_CUDA_LITTLEBIT_ID = mv | group overrides the choice.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define LB_HAVE_GROUPED 1
#include <mma.h>

static constexpr int64_t LB_ID_GROUP_MIN_PAIRS = 1536;   // unpack-to-F16 path: measured crossover on granitemoe (top-8): between 128 and 256 tokens
static constexpr int64_t LB_ID_TILE_MIN_PAIRS  = 256;    // tile path: crossover with the mat-vec kernels at 32 tokens (top-8): equal at 32, 1.7x faster at 128
static constexpr size_t  LB_ID_GROUP_MAX_BYTES = (size_t) 2 << 30;   // scratch budget; above it the mat-vec path runs
static constexpr int     LB_G_TM = 64;   // rows per block (4 warps x 16)
static constexpr int     LB_G_TN = 64;   // columns per block (4 fragments of 16 per warp)

static int64_t lb_up16(const int64_t v) { return (v + 15) / 16 * 16; }

static size_t lb_id_group_bytes(const lb_params & p, const int64_t n_pairs) {
    const int64_t rp = lb_up16(p.r), din = lb_up16(p.d_in), dout = lb_up16(p.d_out);
    return sizeof(half) * ((size_t) p.n_exp * (din + dout) * rp + (size_t) (n_pairs + 16) * (din + rp)) +
           sizeof(int32_t) * ((size_t) n_pairs * 2 + p.n_exp + 1);
}

static bool lb_id_tile_mode() {
    const char * mode = getenv("GGML_CUDA_LITTLEBIT_ID");
    return mode == nullptr || strcmp(mode, "group") != 0;   // tile is the default grouped path; group = the old unpack-to-F16 one
}

static bool lb_id_use_grouped(const lb_params & p, const int64_t n_pairs) {
    const char * mode = getenv("GGML_CUDA_LITTLEBIT_ID");
    if (mode != nullptr && strcmp(mode, "mv") == 0) {
        return false;
    }
    if (mode != nullptr && mode[0] != '\0' && strcmp(mode, "auto") != 0 && strcmp(mode, "group") != 0 && strcmp(mode, "tile") != 0) {
        GGML_ABORT("GGML_CUDA_LITTLEBIT_ID must be auto, mv, tile or group");
    }
    const bool forced = mode != nullptr && (strcmp(mode, "group") == 0 || strcmp(mode, "tile") == 0);
    if (!forced && n_pairs < (lb_id_tile_mode() ? LB_ID_TILE_MIN_PAIRS : LB_ID_GROUP_MIN_PAIRS)) {
        return false;
    }
    if (lb_id_tile_mode()) {
        return n_pairs < INT32_MAX / 8;
    }
    return n_pairs < INT32_MAX / 8 && lb_id_group_bytes(p, n_pairs) <= LB_ID_GROUP_MAX_BYTES;
}


// Pair sort for the tile path: the same output as ggml_cuda_launch_mm_ids_helper (ids_dst = it * n_used + iex for the pairs of every
// expert in ascending (token, slot) order, expert_bounds = prefix counts), with a whole block (256 threads) per expert instead of
// one warp: the shared helper walks every pair serially in a warp per expert (32 warps for the whole device), which was 41 % of the
// expert op at 4096 pairs. GGML_CUDA_LITTLEBIT_SORT=ref runs the shared helper (the reference of the bit-identity test).
static constexpr int LB_SORT_THREADS = 256;

static __global__ void __launch_bounds__(LB_SORT_THREADS) lb_ids_sort(const int32_t * __restrict__ ids, const int64_t ids_stride, const int n_used,
        const int n_pairs, int32_t * __restrict__ ids_dst, int32_t * __restrict__ bounds) {
    __shared__ int wsum[LB_SORT_THREADS / 32];
    __shared__ int carry;
    const int expert = blockIdx.x;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;

    // pass 1: pairs routed to a lower expert = this expert's offset
    int below = 0;
    for (int q = threadIdx.x; q < n_pairs; q += LB_SORT_THREADS) {
        below += ids[(q / n_used) * ids_stride + q % n_used] < expert;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        below += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, below, o);
    }
    if (lane == 0) {
        wsum[wid] = below;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int t = 0;
        for (int w = 0; w < LB_SORT_THREADS / 32; ++w) {
            t += wsum[w];
        }
        carry = 0;
        bounds[expert] = t;
        wsum[0] = t;   // read back below, after the barrier
    }
    __syncthreads();
    const int offset = wsum[0];
    __syncthreads();

    // pass 2: write this expert's pairs, LB_SORT_THREADS at a time, positions from a block-wide inclusive scan of the match flags
    int mine = 0;
    for (int q0 = 0; q0 < n_pairs; q0 += LB_SORT_THREADS) {
        const int q = q0 + threadIdx.x;
        int match = 0, it = 0, iex = 0;
        if (q < n_pairs) {
            it = q / n_used;
            iex = q - it * n_used;
            match = ids[it * ids_stride + iex] == expert;
        }
        int incl = match;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int t = __shfl_up_sync(GGML_CUDA_FULL_THREAD_MASK, incl, o);
            if (lane >= o) {
                incl += t;
            }
        }
        if (lane == 31) {
            wsum[wid] = incl;
        }
        __syncthreads();
        int before = 0;
        for (int w = 0; w < wid; ++w) {
            before += wsum[w];
        }
        if (match) {
            ids_dst[offset + mine + before + incl - 1] = q;   // it * n_used + iex == q
        }
        __syncthreads();
        if (threadIdx.x == LB_SORT_THREADS - 1) {
            carry = before + incl;   // the block total of this step
        }
        __syncthreads();
        mine += carry;
        __syncthreads();
    }
    if (expert == (int) gridDim.x - 1 && threadIdx.x == 0) {
        bounds[gridDim.x] = offset + mine;
    }
}

static bool lb_sort_reference() {
    const char * m = getenv("GGML_CUDA_LITTLEBIT_SORT");
    return m != nullptr && strcmp(m, "ref") == 0;
}

static void lb_launch_ids_sort(const lb_params & p, const int64_t n_pairs, int32_t * ids_src1, int32_t * ids_dst, int32_t * bounds, cudaStream_t stream) {
    if (lb_sort_reference()) {
        ggml_cuda_launch_mm_ids_helper(p.ids, ids_src1, ids_dst, bounds, (int) p.n_exp, (int) (n_pairs / p.n_used), (int) p.n_used,
                (int) p.n_x, (int) p.ids_stride, (int) p.n_x, stream);
    } else {
        lb_ids_sort<<<(unsigned) p.n_exp, LB_SORT_THREADS, 0, stream>>>(p.ids, p.ids_stride, (int) p.n_used, (int) n_pairs, ids_dst, bounds);
    }
    CUDA_CHECK(cudaGetLastError());
}

// out[e][row][j] = +-1 (F16) for row < rows and j < r, else 0; rows_pad rows and ld columns per expert. The packed source is dense:
// expert e's row i is row e * rows + i of the stack.
static __global__ void lb_unpack_pad_f16(const uint8_t * __restrict__ bits, const int64_t stride, half * __restrict__ out,
        const int64_t n_exp, const int64_t rows, const int64_t rows_pad, const int64_t r, const int64_t ld) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_exp * rows_pad * ld) {
        return;
    }
    const int64_t j   = idx % ld;
    const int64_t row = (idx / ld) % rows_pad;
    const int64_t e   = idx / (ld * rows_pad);
    float val = 0.0f;
    if (row < rows && j < r) {
        val = ((bits[(e * rows + row) * stride + (j >> 3)] >> (j & 7)) & 1u) ? 1.0f : -1.0f;
    }
    out[idx] = __float2half(val);
}

// The expert of a pair, pair = token * n_used + slot.
static __device__ __forceinline__ int64_t lb_pair_expert(const lb_params & p, const int32_t pair) {
    return p.ids[(int64_t) (pair / p.n_used) * p.ids_stride + pair % p.n_used];
}

// xg[s][i] = F16(x[pair of row s][i] * g_e[i]) for i < d_in, 0 up to ld. Pair (token t, slot k) reads activation column k % n_x of
// token t, the same as lb_column (n_x = 1: shared by the slots, gate / up; n_x = n_used: one per slot, down).
static __global__ void lb_id_gather_xg(const lb_params p, const int32_t * __restrict__ ids_dst, half * __restrict__ xg,
        const int64_t n_pairs, const int64_t ld) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pairs * ld) {
        return;
    }
    const int64_t s = idx / ld;
    const int64_t i = idx % ld;
    float v = 0.0f;
    if (i < p.d_in) {
        const int32_t pair = ids_dst[s];
        const int64_t e    = lb_pair_expert(p, pair);
        v = p.x[(int64_t) (pair / p.n_used) * p.x_tok_stride + (int64_t) ((pair % p.n_used) % p.n_x) * p.x_stride + i] *
            __half2float(p.g[e * p.g_es + i]);
    }
    xg[idx] = __float2half(v);
}

// PHASE 1: a16[s][j] = F16(l_e[j] * sum_i xg[s][i] V_e[i][j])      (K = d_in padded, N = rank padded, B row-major)
// PHASE 2: dst[pair of s][k] = h_e[k] * sum_j a16[s][j] U_e[k][j]   (K = rank padded, N = d_out padded, B column-major)
template <int PHASE, bool ACCUM = false>
static __global__ void __launch_bounds__(128) lb_grouped_gemm(const lb_params p, const int32_t * __restrict__ bounds,
        const int32_t * __restrict__ ids_dst, const half * __restrict__ A, const int64_t lda, const half * __restrict__ B,
        const int64_t b_expert_stride, const int64_t ldb, const int64_t K, const int64_t n_cols, half * __restrict__ a16_out) {
    using namespace nvcuda;
    __shared__ float stage[4][16 * 16];

    const int64_t e  = blockIdx.z;
    const int64_t s0 = bounds[e];
    const int64_t m  = bounds[e + 1] - s0;
    const int64_t row_tile = (int64_t) blockIdx.x * LB_G_TM;
    if (row_tile >= m) {
        return;
    }
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int64_t r0 = row_tile + warp * 16;   // first row (within the expert) of this warp
    if (r0 >= m) {
        return;   // whole warp: no later block-wide barrier
    }
    const int64_t n_base = (int64_t) blockIdx.y * LB_G_TN;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        wmma::fill_fragment(acc[c], 0.0f);
    }

    const half * a_ptr = A + (s0 + r0) * lda;
    const half * b_ptr = B + e * b_expert_stride;
    for (int64_t k = 0; k < K; k += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
        wmma::load_matrix_sync(fa, a_ptr + k, (unsigned) lda);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int64_t n0 = n_base + c * 16;
            if (n0 >= n_cols) {
                continue;
            }
            if (PHASE == 1) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
                wmma::load_matrix_sync(fb, b_ptr + k * ldb + n0, (unsigned) ldb);
                wmma::mma_sync(acc[c], fa, fb, acc[c]);
            } else {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, b_ptr + n0 * ldb + k, (unsigned) ldb);
                wmma::mma_sync(acc[c], fa, fb, acc[c]);
            }
        }
    }

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int64_t n0 = n_base + c * 16;
        if (n0 >= n_cols) {
            continue;
        }
        wmma::store_matrix_sync(stage[warp], acc[c], 16, wmma::mem_row_major);
        __syncwarp();
        for (int t = lane; t < 256; t += 32) {
            const int64_t row = r0 + t / 16;
            const int64_t n   = n0 + t % 16;
            if (row >= m) {
                continue;
            }
            const float v = stage[warp][t];
            if (PHASE == 1) {
                a16_out[(s0 + row) * ldb + n] = __float2half(n < p.r ? v * __half2float(p.l[e * p.l_es + n]) : 0.0f);
            } else if (n < p.d_out) {
                const float out_v = __fmul_rn(v, __half2float(p.h[e * p.h_es + n]));
                if (ACCUM) {
                    p.y[(int64_t) ids_dst[s0 + row] * p.d_out + n] = __fadd_rn(p.y[(int64_t) ids_dst[s0 + row] * p.d_out + n], out_v);
                } else {
                    p.y[(int64_t) ids_dst[s0 + row] * p.d_out + n] = out_v;
                }
            }
        }
        __syncwarp();
    }
}

static void lb_mat_mat_id(ggml_backend_cuda_context & ctx, const lb_params & p, const int64_t n_pairs) {
    cudaStream_t stream = ctx.stream();
    const int id = ggml_cuda_get_device();
#if LB_HAVE_TILE
    if (lb_id_tile_mode()) {
        ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(id), (size_t) n_pairs);
        ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(id), (size_t) n_pairs);
        ggml_cuda_pool_alloc<int32_t> bounds(ctx.pool(id), (size_t) p.n_exp + 1);
        lb_launch_ids_sort(p, n_pairs, ids_src1.get(), ids_dst.get(), bounds.get(), stream);
        lb_tile_run(ctx, p, bounds.get(), ids_dst.get(), n_pairs, (int) p.n_exp);
        return;
    }
#endif
    const int64_t n_tok = n_pairs / p.n_used;

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(id), (size_t) n_pairs);   // unused: the gather addresses x from the pair index
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(id), (size_t) n_pairs);
    ggml_cuda_pool_alloc<int32_t> bounds(ctx.pool(id), (size_t) p.n_exp + 1);
    ggml_cuda_launch_mm_ids_helper(p.ids, ids_src1.get(), ids_dst.get(), bounds.get(), (int) p.n_exp, (int) n_tok, (int) p.n_used,
            (int) p.n_x, (int) p.ids_stride, (int) p.n_x, stream);
    CUDA_CHECK(cudaGetLastError());

    auto run_group_path = [&](const lb_params & gp, bool accum) {
        const int64_t rp = lb_up16(gp.r), din = lb_up16(gp.d_in), dout = lb_up16(gp.d_out);
        ggml_cuda_pool_alloc<half> vs(ctx.pool(id), (size_t) gp.n_exp * din * rp);
        ggml_cuda_pool_alloc<half> us(ctx.pool(id), (size_t) gp.n_exp * dout * rp);
        ggml_cuda_pool_alloc<half> xg(ctx.pool(id), (size_t) (n_pairs + 16) * din);
        ggml_cuda_pool_alloc<half> a16(ctx.pool(id), (size_t) (n_pairs + 16) * rp);

        auto blocks = [](int64_t total) { return (unsigned) ((total + 255) / 256); };
        lb_unpack_pad_f16<<<blocks(gp.n_exp * din * rp), 256, 0, stream>>>(gp.v, gp.v_stride, vs.get(), gp.n_exp, gp.d_in, din, gp.r, rp);
        lb_unpack_pad_f16<<<blocks(gp.n_exp * dout * rp), 256, 0, stream>>>(gp.u, gp.u_stride, us.get(), gp.n_exp, gp.d_out, dout, gp.r, rp);
        lb_id_gather_xg<<<blocks(n_pairs * din), 256, 0, stream>>>(gp, ids_dst.get(), xg.get(), n_pairs, din);
        CUDA_CHECK(cudaGetLastError());

        const unsigned row_tiles = (unsigned) ((n_pairs + LB_G_TM - 1) / LB_G_TM);
        lb_grouped_gemm<1, false><<<dim3(row_tiles, (unsigned) ((rp + LB_G_TN - 1) / LB_G_TN), (unsigned) gp.n_exp), 128, 0, stream>>>(
                gp, bounds.get(), ids_dst.get(), xg.get(), din, vs.get(), din * rp, rp, din, rp, a16.get());
        CUDA_CHECK(cudaGetLastError());
        if (accum) {
            lb_grouped_gemm<2, true><<<dim3(row_tiles, (unsigned) ((dout + LB_G_TN - 1) / LB_G_TN), (unsigned) gp.n_exp), 128, 0, stream>>>(
                    gp, bounds.get(), ids_dst.get(), a16.get(), rp, us.get(), dout * rp, rp, rp, dout, nullptr);
        } else {
            lb_grouped_gemm<2, false><<<dim3(row_tiles, (unsigned) ((dout + LB_G_TN - 1) / LB_G_TN), (unsigned) gp.n_exp), 128, 0, stream>>>(
                    gp, bounds.get(), ids_dst.get(), a16.get(), rp, us.get(), dout * rp, rp, rp, dout, nullptr);
        }
        CUDA_CHECK(cudaGetLastError());
    };
    run_group_path(p, false);
    if (p.has_res) {
        run_group_path(lb_res_params(p), true);
    }
}

#if LB_HAVE_BMMA
static bool lb_bmma_should_run_moe(const lb_params & p, const int64_t n_pairs) {
    if (lb_bmma_bits(true) == 0) {
        return false;
    }
    const char * id_mode = getenv("GGML_CUDA_LITTLEBIT_ID");
    if (id_mode != nullptr && id_mode[0] != '\0' && strcmp(id_mode, "auto") != 0) {
        return false;
    }
    if (n_pairs <= 0 || n_pairs >= INT32_MAX / 8) {
        return false;
    }
    return (n_pairs >= LB_BMMA_MOE_MIN_PAIRS) || (p.n_exp > 0 && n_pairs >= 16 * p.n_exp);
}

static bool lb_bmma_try_run_moe(ggml_backend_cuda_context & ctx, const lb_params & p, const int64_t n_pairs) {
    const int bits = lb_bmma_bits(true);
    if (bits == 0) {
        return false;
    }
    const int id = ggml_cuda_get_device();
    cudaStream_t stream = ctx.stream();
    const lb_w32_entry * e0 = nullptr;
    const lb_w32_entry * e1 = nullptr;
    if (!lb_bmma_get_weights(id, p, stream, e0, e1)) {
        return false;
    }
    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(id), (size_t) n_pairs);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(id), (size_t) n_pairs);
    ggml_cuda_pool_alloc<int32_t> bounds(ctx.pool(id), (size_t) p.n_exp + 1);
    lb_launch_ids_sort(p, n_pairs, ids_src1.get(), ids_dst.get(), bounds.get(), stream);
    return lb_bmma_run(ctx, p, bits, e0, e1, bounds.get(), ids_dst.get(), n_pairs, (int) p.n_exp);
}
#endif
#else
#define LB_HAVE_GROUPED 0
static bool lb_id_use_grouped(const lb_params &, const int64_t) { return false; }
static void lb_mat_mat_id(ggml_backend_cuda_context &, const lb_params &, const int64_t) { GGML_ABORT("grouped LittleBit path needs WMMA"); }
#endif

bool ggml_cuda_littlebit_mul_mat_id_supported(const ggml_tensor * op) {
    const ggml_tensor * u   = op->src[0];
    const ggml_tensor * x   = op->src[1];
    const ggml_tensor * v   = op->src[2];
    const ggml_tensor * h   = op->src[3];
    const ggml_tensor * g   = op->src[4];
    const ggml_tensor * l   = op->src[5];
    const ggml_tensor * ids = op->src[6];
    if (ids == nullptr) {
        return false;
    }
    if (!(u->type == GGML_TYPE_I8 && x->type == GGML_TYPE_F32 && v->type == GGML_TYPE_I8 &&
          h->type == GGML_TYPE_F16 && g->type == GGML_TYPE_F16 && l->type == GGML_TYPE_F16 &&
          ids->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F32)) {
        return false;
    }
    const int64_t r  = l->ne[0];
    const int64_t rb = (r + 7) / 8;
    const int64_t E  = u->ne[2];
    if (u->ne[0] != rb || v->ne[0] != rb || u->ne[1] != h->ne[0] || v->ne[1] != g->ne[0] || x->ne[0] != g->ne[0] ||
        v->ne[2] != E || h->ne[1] != E || g->ne[1] != E || l->ne[1] != E || u->ne[3] != 1 || v->ne[3] != 1) {
        return false;
    }
    if (x->ne[3] != 1 || x->ne[1] < 1 || ids->ne[0] % x->ne[1] != 0 || ids->ne[1] != x->ne[2] ||
        x->nb[0] != sizeof(float) || x->nb[1] % sizeof(float) != 0 || x->nb[2] % sizeof(float) != 0) {
        return false;
    }
    if (ids->nb[0] != sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) != 0 || ids->ne[2] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(op) || !ggml_is_contiguous_rows(u) || !ggml_is_contiguous_rows(v) ||
        !ggml_is_contiguous(h) || !ggml_is_contiguous(g) || !ggml_is_contiguous(l)) {
        return false;
    }
    if (u->nb[2] != u->nb[1] * u->ne[1] || v->nb[2] != v->nb[1] * v->ne[1]) {
        return false;   // expert slices must be dense
    }
    int64_t rb_max = rb;
    if (op->src[7] != nullptr) {
        const ggml_tensor * ur = op->src[7], * vr = op->src[8], * hr = op->src[9], * gr = op->src[10], * lr = op->src[11];
        if (!vr || !hr || !gr || !lr) {
            return false;
        }
        if (!(ur->type == GGML_TYPE_I8 && vr->type == GGML_TYPE_I8 &&
              hr->type == GGML_TYPE_F16 && gr->type == GGML_TYPE_F16 && lr->type == GGML_TYPE_F16)) {
            return false;
        }
        const int64_t rr = lr->ne[0], rbr = (rr + 7) / 8;
        if (ur->ne[0] != rbr || vr->ne[0] != rbr || ur->ne[1] != u->ne[1] || vr->ne[1] != v->ne[1] ||
            ur->ne[2] != E || vr->ne[2] != E || hr->ne[0] != h->ne[0] || gr->ne[0] != g->ne[0] ||
            hr->ne[1] != E || gr->ne[1] != E || lr->ne[1] != E || ur->ne[3] != 1 || vr->ne[3] != 1) {
            return false;
        }
        if (!ggml_is_contiguous_rows(ur) || !ggml_is_contiguous_rows(vr) ||
            !ggml_is_contiguous(hr) || !ggml_is_contiguous(gr) || !ggml_is_contiguous(lr)) {
            return false;
        }
        if (ur->nb[2] != ur->nb[1] * ur->ne[1] || vr->nb[2] != vr->nb[1] * vr->ne[1]) {
            return false;
        }
        if (rbr > rb_max) rb_max = rbr;
    }
    const size_t smpbo = ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo;
    const size_t need1 = sizeof(float) * ((size_t) rb_max * 8 + (size_t) LB_P2_SEGS * LB_P2_ROWS);
    return need1 <= smpbo && lb_p1_tile_bytes() >= sizeof(float) * 8 && u->ne[1] <= INT32_MAX / 8 && v->ne[1] <= INT32_MAX / 8;
}

void ggml_cuda_op_littlebit_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * u   = dst->src[0];
    const ggml_tensor * x   = dst->src[1];
    const ggml_tensor * v   = dst->src[2];
    const ggml_tensor * ids = dst->src[6];
    GGML_ASSERT(ggml_cuda_littlebit_mul_mat_id_supported(dst));

    lb_params p{};
    p.u = (const uint8_t *) u->data;
    p.v = (const uint8_t *) v->data;
    p.h = (const half *) dst->src[3]->data;
    p.g = (const half *) dst->src[4]->data;
    p.l = (const half *) dst->src[5]->data;
    p.x = (const float *) x->data;
    p.d_out = u->ne[1];
    p.d_in  = v->ne[1];
    p.r     = dst->src[5]->ne[0];
    p.rb    = u->ne[0];
    p.u_stride = u->nb[1];
    p.v_stride = v->nb[1];
    p.x_stride = x->nb[1] / sizeof(float);
    p.y_stride = p.d_out;   // dst [d_out, n_used, n_tokens] is contiguous: pair c starts at c * d_out
    p.ids        = (const int32_t *) ids->data;
    p.ids_stride = ids->nb[1] / sizeof(int32_t);
    p.n_used     = ids->ne[0];
    p.n_x        = x->ne[1];
    p.x_tok_stride = x->nb[2] / sizeof(float);
    p.u_es = u->nb[2];
    p.v_es = v->nb[2];
    p.h_es = dst->src[3]->nb[1] / sizeof(half);
    p.g_es = dst->src[4]->nb[1] / sizeof(half);
    p.l_es = dst->src[5]->nb[1] / sizeof(half);
    p.n_exp = u->ne[2];
    p.has_res = dst->src[7] != nullptr;
    auto is_persistent_buf = [](const ggml_tensor * t) {
        return t != nullptr && t->buffer != nullptr &&
               ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE;
    };
    p.weights_cacheable = is_persistent_buf(u) && is_persistent_buf(v);
    if (p.has_res) {
        const ggml_tensor * ur = dst->src[7], * vr = dst->src[8];
        p.weights_cacheable = p.weights_cacheable && is_persistent_buf(ur) && is_persistent_buf(vr);
        p.u_r = (const uint8_t *) ur->data;
        p.v_r = (const uint8_t *) vr->data;
        p.h_r = (const half *) dst->src[9]->data;
        p.g_r = (const half *) dst->src[10]->data;
        p.l_r = (const half *) dst->src[11]->data;
        p.r_r = dst->src[11]->ne[0];
        p.rb_r = ur->ne[0];
        p.u_r_stride = ur->nb[1];
        p.v_r_stride = vr->nb[1];
        p.u_r_es = ur->nb[2];
        p.v_r_es = vr->nb[2];
        p.h_r_es = dst->src[9]->nb[1] / sizeof(half);
        p.g_r_es = dst->src[10]->nb[1] / sizeof(half);
        p.l_r_es = dst->src[11]->nb[1] / sizeof(half);
    }

    const int64_t n_pairs = ids->ne[0] * ids->ne[1];
#if LB_HAVE_BMMA && LB_HAVE_GROUPED
    if (lb_bmma_should_run_moe(p, n_pairs)) {
        p.y = (float *) dst->data;
        p.n = n_pairs;
        if (lb_bmma_try_run_moe(ctx, p, n_pairs)) {
            return;
        }
    }
#endif
    if (lb_id_use_grouped(p, n_pairs)) {
        p.y = (float *) dst->data;
        p.n = n_pairs;
        lb_mat_mat_id(ctx, p, n_pairs);
        return;
    }
    const bool fuse_res = lb_can_fuse_res_mv(p, 1);
    for (int64_t c0 = 0; c0 < n_pairs; c0 += LB_ID_CHUNK) {
        p.c0 = c0;
        p.n  = std::min(LB_ID_CHUNK, n_pairs - c0);
        p.y  = (float *) dst->data + c0 * p.d_out;
        if (lb_mxint_try_run(ctx, p)) {
            continue;
        }
        if (fuse_res) {
            lb_mv_run_res<1>(ctx, p, lb_sm_count());
        } else {
            lb_mv_run<1, false>(ctx, p, lb_sm_count());
            if (p.has_res) {
                lb_mv_run<1, true>(ctx, lb_res_params(p), lb_sm_count());
            }
        }
    }
}

static __global__ void k_littlebit_unpack_f32(
        const uint8_t * __restrict__ src,
        float         * __restrict__ dst,
        const int64_t r,
        const int64_t rb,
        const int64_t nrows,
        const int64_t src_nb1,
        const int64_t dst_nb1_f) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = r * nrows;
    if (idx >= total) return;
    const int64_t row = idx / r;
    const int64_t col = idx - row * r;
    const uint8_t byte = src[row * src_nb1 + (col >> 3)];
    dst[row * dst_nb1_f + col] = ((byte >> (col & 7)) & 1u) ? 1.0f : -1.0f;
}

void ggml_cuda_op_littlebit_unpack(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_I8 && dst->type == GGML_TYPE_F32);
    const int64_t r     = dst->ne[0];
    const int64_t nrows = dst->ne[1];
    const int64_t rb    = src0->ne[0];
    const int64_t total = r * nrows;
    if (total <= 0) return;
    const int block = 256;
    const int grid  = (int) ((total + block - 1) / block);
    k_littlebit_unpack_f32<<<grid, block, 0, ctx.stream()>>>(
        (const uint8_t *) src0->data, (float *) dst->data,
        r, rb, nrows, (int64_t) src0->nb[1], (int64_t) (dst->nb[1] / sizeof(float)));
}
