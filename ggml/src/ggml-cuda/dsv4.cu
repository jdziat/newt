#include "dsv4.cuh"

#include <cmath>
#include <cstring>

// ---------------------------------------------------------------------------------------------------------------------------------------
// GGML_OP_DSV4_ACTQ
//
// Reference: ggml_compute_forward_dsv4_actq. Per block of `block` values along ne0:
//   amax = max(max finite |x|, floor), s = pow2_ceil(amax * inv_max) (fp8 without round_scale: the plain product),
//   y = round_even_in_format(clamp(x / s, -max_val, max_val)) * s, non-finite x copied through.
//
// The CUDA build uses -use_fast_math, which flushes float subnormals to zero (inputs and results of float arithmetic). The CPU kernel
// keeps them, and a subnormal input in a block whose fp4 scale is 2^-126 rounds to a nonzero code there. So every step that can see a
// subnormal is done on the bits or in double (exact here: powers of two and values with at most 4 significant bits):
//   - amax: the magnitudes are compared as integers (same order as the floats for non-negative finite values)
//   - x / s with a power-of-two s: the magnitude is rebuilt as a double from its bits and scaled by 2^-k
//   - the format rounding runs on that double (step and thresholds are powers of two / exact)
//   - q * s with a power-of-two s: built in double and turned into float bits by hand (normal, subnormal or overflow to inf)
// fp8 without round_scale (s not a power of two): __fdiv_rn / __fmul_rn on floats. A subnormal x there gives |x / s| < 2^-100, which
// rounds to a signed zero either way, and q * s >= 2^-9 * 1e-4 / 448 is normal.

static __device__ __forceinline__ double dsv4_pow2_f64(int k) {   // 2^k, k in the normal double range
    return __longlong_as_double((long long) (k + 1023) << 52);
}

// finite non-negative float bits -> the exact double
static __device__ __forceinline__ double dsv4_f32_bits_to_f64(uint32_t b) {
    const uint32_t e = b >> 23;
    const uint32_t m = b & 0x7fffffu;
    if (e == 0) {
        return (double) m * 0x1p-149;
    }
    return (double) (m | 0x800000u) * dsv4_pow2_f64((int) e - 150);
}

// non-negative double that is either >= 2^128 (-> +inf) or exactly representable as a float (normal or subnormal) -> float bits
static __device__ __forceinline__ uint32_t dsv4_f64_to_f32_bits_exact(double r) {
    if (r == 0.0) {
        return 0u;
    }
    if (r >= 0x1p128) {
        return 0x7f800000u;
    }
    if (r >= 0x1p-126) {
        const unsigned long long bits = (unsigned long long) __double_as_longlong(r);
        const int e = (int) (bits >> 52) - 1023;
        return ((uint32_t) (e + 127) << 23) | (uint32_t) ((bits >> 29) & 0x7fffffu);
    }
    return (uint32_t) (r * 0x1p149);   // subnormal: an integer multiple of 2^-149
}

// e4m3fn value nearest to c (0 <= c <= 448, round to nearest even, subnormal step 2^-9), on the exact double
static __device__ __forceinline__ double dsv4_e4m3_round_f64(double c) {
    if (c == 0.0) {
        return 0.0;
    }
    const int e  = (int) (((unsigned long long) __double_as_longlong(c) >> 52) & 0x7ff) - 1023;   // floor(log2 c), c is a normal double
    const int es = max(e - 3, -9);
    return rint(c * dsv4_pow2_f64(-es)) * dsv4_pow2_f64(es);
}

// e2m1 value nearest to c (0 <= c <= 6): codes 0, .5, 1, 1.5, 2, 3, 4, 6, a tie to the even code
static __device__ __forceinline__ double dsv4_e2m1_round_f64(double c) {
    const int code = (c > 0.25) + (c >= 0.75) + (c > 1.25) + (c >= 1.75) + (c > 2.5) + (c >= 3.5) + (c > 5.0);
    const double val[8] = { 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
    return val[code];
}

// fast_round_scale: 2^ceil(log2 x) from the float bits, x a normal float
static __device__ __forceinline__ uint32_t dsv4_pow2_ceil_bits(uint32_t bits) {
    const int k = (int) ((bits >> 23) & 0xffu) - 127 + ((bits & 0x7fffffu) != 0u ? 1 : 0);
    return (uint32_t) (k + 127) << 23;
}

struct dsv4_actq_params {
    const char * src;
    float      * dst;
    int64_t      ne0, ne1, ne2, nrows;
    size_t       nb1, nb2, nb3;
    int          block;
    bool         fp8, pow2;
    float        max_val, inv_max;
    uint32_t     floor_bits;
};

// one thread per (row, block)
static __global__ void dsv4_actq_kernel(const dsv4_actq_params p) {
    const int64_t nblk = p.ne0 / p.block;
    const int64_t id   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= p.nrows * nblk) {
        return;
    }
    const int64_t r  = id / nblk;
    const int64_t b0 = (id % nblk) * p.block;
    const int64_t i1 = r % p.ne1, i2 = (r / p.ne1) % p.ne2, i3 = r / (p.ne1 * p.ne2);
    const uint32_t * x = (const uint32_t *) (p.src + i1 * p.nb1 + i2 * p.nb2 + i3 * p.nb3) + b0;
    uint32_t       * y = (uint32_t *) (p.dst + r * p.ne0 + b0);

    uint32_t amax = 0u;
    for (int j = 0; j < p.block; ++j) {
        const uint32_t ab = x[j] & 0x7fffffffu;
        if (ab < 0x7f800000u && ab > amax) {
            amax = ab;
        }
    }
    amax = max(amax, p.floor_bits);
    const uint32_t prod = __float_as_uint(__fmul_rn(__uint_as_float(amax), p.inv_max));   // amax >= floor is a normal float, so is the product
    const uint32_t sb   = p.pow2 ? dsv4_pow2_ceil_bits(prod) : prod;
    const float    s    = __uint_as_float(sb);
    const int      k    = (int) ((sb >> 23) & 0xffu) - 127;

    for (int j = 0; j < p.block; ++j) {
        const uint32_t xb = x[j];
        const uint32_t ab = xb & 0x7fffffffu;
        if (ab >= 0x7f800000u) {
            y[j] = xb;
            continue;
        }
        double c;
        if (p.pow2) {
            c = dsv4_f32_bits_to_f64(ab) * dsv4_pow2_f64(-k);
        } else {
            c = (double) __fdiv_rn(__uint_as_float(ab), s);
        }
        c = fmin(c, (double) p.max_val);
        const double q = p.fp8 ? dsv4_e4m3_round_f64(c) : dsv4_e2m1_round_f64(c);
        uint32_t qb;
        if (p.pow2) {
            qb = dsv4_f64_to_f32_bits_exact(q * dsv4_pow2_f64(k));
        } else {
            qb = __float_as_uint(__fmul_rn((float) q, s));   // q has <= 4 significant bits: the conversion is exact
        }
        y[j] = qb | (xb & 0x80000000u);
    }
}

bool ggml_cuda_dsv4_actq_supported(const ggml_tensor * op) {
    const ggml_tensor * a = op->src[0];
    const int block = ggml_get_op_params_i32(op, 1);
    return a->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && a->nb[0] == sizeof(float) && ggml_is_contiguous(op) &&
           a->nb[1] % sizeof(float) == 0 && a->nb[2] % sizeof(float) == 0 && a->nb[3] % sizeof(float) == 0 &&
           block > 0 && a->ne[0] % block == 0;
}

void ggml_cuda_op_dsv4_actq(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * a = dst->src[0];
    GGML_ASSERT(ggml_cuda_dsv4_actq_supported(dst));

    const int  mode  = ggml_get_op_params_i32(dst, 0);
    const int  block = ggml_get_op_params_i32(dst, 1);
    const bool round = ggml_get_op_params_i32(dst, 2) != 0;
    const bool fp8   = mode == GGML_DSV4_ACTQ_FP8_E4M3;

    // the same constants as the CPU kernel, computed on the host
    const float floor_a = fp8 ? 1e-4f : 6.0f * 0x1p-126f;
    dsv4_actq_params p;
    p.src     = (const char *) a->data;
    p.dst     = (float *) dst->data;
    p.ne0     = a->ne[0];
    p.ne1     = a->ne[1];
    p.ne2     = a->ne[2];
    p.nrows   = ggml_nrows(a);
    p.nb1     = a->nb[1];
    p.nb2     = a->nb[2];
    p.nb3     = a->nb[3];
    p.block   = block;
    p.fp8     = fp8;
    p.pow2    = round || !fp8;
    p.max_val = fp8 ? 448.0f : 6.0f;
    p.inv_max = fp8 ? (float) (1.0 / 448.0) : (float) (1.0 / 6.0);
    memcpy(&p.floor_bits, &floor_a, sizeof(float));

    const int64_t n = p.nrows * (p.ne0 / block);
    if (n == 0) {
        return;
    }
    const int threads = 128;
    dsv4_actq_kernel<<<(unsigned) ((n + threads - 1) / threads), threads, 0, ctx.stream()>>>(p);
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// GGML_OP_DSV4_MOE_WSUM: dst[e, t] = ((x[e,0,t] * w[0,t]) + x[e,1,t] * w[1,t]) + ..., every product rounded before the add (no fma), as the CPU.

static __global__ void dsv4_moe_wsum_kernel(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ dst,
                                            const int64_t ne, const int64_t n_used, const int64_t T) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= ne * T) {
        return;
    }
    const int64_t t = id / ne, e = id % ne;
    const float * xt = x + t * ne * n_used;
    const float * wt = w + t * n_used;
    float acc = __fmul_rn(xt[e], wt[0]);
    for (int64_t i = 1; i < n_used; ++i) {
        acc = __fadd_rn(acc, __fmul_rn(xt[i * ne + e], wt[i]));
    }
    dst[id] = acc;
}

bool ggml_cuda_dsv4_moe_wsum_supported(const ggml_tensor * op) {
    return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op);
}

void ggml_cuda_op_dsv4_moe_wsum(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * w = dst->src[1];
    GGML_ASSERT(ggml_cuda_dsv4_moe_wsum_supported(dst));
    const int64_t ne = x->ne[0], n_used = x->ne[1], T = x->ne[2];
    const int64_t n = ne * T;
    if (n == 0) {
        return;
    }
    const int threads = 256;
    dsv4_moe_wsum_kernel<<<(unsigned) ((n + threads - 1) / threads), threads, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) w->data, (float *) dst->data, ne, n_used, T);
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// GGML_OP_DSV4_IDX_SCORE: dst[s, t] = mask[s, t] + sum_h relu(dot(q[:, h, t], k[:, s])) * w[h, t]
// batched form: src[4] = slots I32 [B], query row t of the flattened [Tq * B] rows reads the key slab slots[t / Tq] (k->nb[2] apart).
//
// One block per (token, tile of 64 keys), 256 threads as 16 key groups x 16 head groups, each thread a 4 x 4 (key, head) register tile;
// K and Q are staged through shared memory in chunks of 16 dims. The head sum is reduced over the 16 head groups in shared memory.

#define DSV4_IDX_TK 64
#define DSV4_IDX_TH 64
#define DSV4_IDX_DC 16

static __global__ void __launch_bounds__(256) dsv4_idx_score_kernel(
        const char * __restrict__ k, const float * __restrict__ q, const float * __restrict__ w, const float * __restrict__ mask,
        const int32_t * __restrict__ slots, float * __restrict__ dst,
        const int64_t dh, const int64_t n_vis, const int64_t nh, const int64_t Tq, const size_t knb1, const size_t knb2) {
    __shared__ float ks[DSV4_IDX_DC][DSV4_IDX_TK];
    __shared__ float qs[DSV4_IDX_DC][DSV4_IDX_TH];
    __shared__ float ws[DSV4_IDX_TH];
    __shared__ float red[16][DSV4_IDX_TK];

    const int64_t t   = blockIdx.x;
    const int64_t s0  = (int64_t) blockIdx.y * DSV4_IDX_TK;
    const int     tid = threadIdx.x;
    const int     tx  = tid % 16;   // keys tx, tx + 16, tx + 32, tx + 48
    const int     ty  = tid / 16;   // heads ty, ty + 16, ty + 32, ty + 48 of the head tile

    const char * kb = k;
    if (slots) {
        kb += (size_t) slots[t / Tq] * knb2;
    }
    const float * qt = q + t * nh * dh;
    const float * wt = w + t * nh;

    float total = 0.0f;   // threads tid < 64: key s0 + tid
    for (int64_t h0 = 0; h0 < nh; h0 += DSV4_IDX_TH) {
        float acc[4][4] = {};
        for (int64_t d0 = 0; d0 < dh; d0 += DSV4_IDX_DC) {
            for (int e = tid; e < DSV4_IDX_TK * DSV4_IDX_DC; e += 256) {
                const int     r = e / DSV4_IDX_DC, d = e % DSV4_IDX_DC;
                const int64_t s = s0 + r, h = h0 + r;
                ks[d][r] = (s < n_vis && d0 + d < dh) ? ((const float *) (kb + s * knb1))[d0 + d] : 0.0f;
                qs[d][r] = (h < nh    && d0 + d < dh) ? qt[h * dh + d0 + d] : 0.0f;
            }
            __syncthreads();
#pragma unroll
            for (int d = 0; d < DSV4_IDX_DC; ++d) {
                float kv[4], qv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    kv[i] = ks[d][tx + 16 * i];
                    qv[i] = qs[d][ty + 16 * i];
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc[i][j] += kv[i] * qv[j];
                    }
                }
            }
            __syncthreads();
        }
        if (tid < DSV4_IDX_TH) {
            ws[tid] = h0 + tid < nh ? wt[h0 + tid] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float part = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                part += fmaxf(acc[i][j], 0.0f) * ws[ty + 16 * j];   // padded heads have w = 0 and acc = 0
            }
            red[ty][tx + 16 * i] = part;
        }
        __syncthreads();
        if (tid < DSV4_IDX_TK) {
            float sum = 0.0f;
            for (int g = 0; g < 16; ++g) {
                sum += red[g][tid];
            }
            total += sum;
        }
        __syncthreads();
    }
    if (tid < DSV4_IDX_TK && s0 + tid < n_vis) {
        const int64_t o = t * n_vis + s0 + tid;
        dst[o] = total + mask[o];
    }
}

bool ggml_cuda_dsv4_idx_score_supported(const ggml_tensor * op) {
    const ggml_tensor * k  = op->src[0];
    const ggml_tensor * q  = op->src[1];
    const ggml_tensor * sl = op->src[4];
    if (sl != nullptr) {
        if (sl->type != GGML_TYPE_I32 || !ggml_is_contiguous(sl) || ggml_nelements(sl) != q->ne[3] || k->nb[2] % sizeof(float) != 0) {
            return false;
        }
    } else if (q->ne[3] != 1) {
        return false;
    }
    const int64_t T = q->ne[2] * q->ne[3];
    return k->type == GGML_TYPE_F32 && q->type == GGML_TYPE_F32 && op->src[2]->type == GGML_TYPE_F32 && op->src[3]->type == GGML_TYPE_F32 &&
           op->type == GGML_TYPE_F32 && k->nb[0] == sizeof(float) && k->nb[1] % sizeof(float) == 0 && ggml_is_contiguous(q) &&
           ggml_is_contiguous(op->src[2]) && ggml_is_contiguous(op->src[3]) && ggml_is_contiguous(op) &&
           T <= INT_MAX && (k->ne[1] + DSV4_IDX_TK - 1) / DSV4_IDX_TK <= 65535;
}

void ggml_cuda_op_dsv4_idx_score(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * k  = dst->src[0];
    const ggml_tensor * q  = dst->src[1];
    const ggml_tensor * w  = dst->src[2];
    const ggml_tensor * m  = dst->src[3];
    const ggml_tensor * sl = dst->src[4];
    GGML_ASSERT(ggml_cuda_dsv4_idx_score_supported(dst));
    const int64_t dh = k->ne[0], n_vis = k->ne[1], nh = q->ne[1], Tq = q->ne[2], T = Tq * q->ne[3];
    if (T == 0 || n_vis == 0) {
        return;
    }
    const dim3 grid((unsigned) T, (unsigned) ((n_vis + DSV4_IDX_TK - 1) / DSV4_IDX_TK), 1);
    dsv4_idx_score_kernel<<<grid, 256, 0, ctx.stream()>>>(
        (const char *) k->data, (const float *) q->data, (const float *) w->data, (const float *) m->data,
        sl ? (const int32_t *) sl->data : nullptr, (float *) dst->data, dh, n_vis, nh, Tq, k->nb[1], k->nb[2]);
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// GGML_OP_DSV4_TOPK: the first k columns of the descending argsort with the lowest-index tie-break (-0.0 == +0.0), one block per row.
//
// Every element gets a unique 64-bit key, (descending value order) << idx_bits | index, so "value desc, then index asc" is the ascending
// key order. A radix select (8 bits per pass, from the top) finds the k-th smallest key; the k keys <= it are gathered into shared memory
// and bitonic-sorted. Exact: no float arithmetic.

#define DSV4_TOPK_MAX   2048
#define DSV4_TOPK_BLOCK 512

static __device__ __forceinline__ uint64_t dsv4_topk_key(uint32_t f, int64_t i, int idx_bits) {
    if (f == 0x80000000u) {
        f = 0u;   // -0.0 == +0.0
    }
    const uint32_t asc = (f & 0x80000000u) ? ~f : (f | 0x80000000u);   // ascending in the float value
    return ((uint64_t) ~asc << idx_bits) | (uint64_t) i;
}

static __global__ void __launch_bounds__(DSV4_TOPK_BLOCK) dsv4_topk_kernel(
        const char * __restrict__ src, int32_t * __restrict__ dst, const int64_t n, const int k, const size_t nb1, const int idx_bits) {
    __shared__ unsigned int       hist[256];
    __shared__ unsigned long long sel[DSV4_TOPK_MAX];
    __shared__ unsigned long long prefix_sh;
    __shared__ unsigned int       rem_sh;
    __shared__ unsigned int       cnt;

    const int64_t   r   = blockIdx.x;
    const int       tid = threadIdx.x;
    const uint32_t * x  = (const uint32_t *) (src + r * nb1);

    const int total_bits = 32 + idx_bits;
    unsigned long long prefix = 0ull, pmask = 0ull;
    if (tid == 0) {
        rem_sh = (unsigned) k;   // rank of the wanted key among the keys under the prefix, 1-based
    }
    for (int shift = ((total_bits + 7) / 8) * 8 - 8; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += blockDim.x) {
            hist[i] = 0u;
        }
        __syncthreads();
        for (int64_t i = tid; i < n; i += blockDim.x) {
            const uint64_t key = dsv4_topk_key(x[i], i, idx_bits);
            if ((key & pmask) == prefix) {
                atomicAdd(&hist[(key >> shift) & 0xff], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            unsigned int rem = rem_sh, cum = 0u;
            int d = 0;
            for (; d < 255; ++d) {
                if (cum + hist[d] >= rem) {
                    break;
                }
                cum += hist[d];
            }
            rem_sh    = rem - cum;
            prefix_sh = prefix | ((unsigned long long) d << shift);
        }
        __syncthreads();
        prefix = prefix_sh;
        pmask |= 0xffull << shift;
        __syncthreads();
    }
    const unsigned long long kth = prefix;   // the k-th smallest key (keys are unique)

    int P = 1;
    while (P < k) {
        P <<= 1;
    }
    if (tid == 0) {
        cnt = 0u;
    }
    for (int i = tid; i < P; i += blockDim.x) {
        sel[i] = ~0ull;
    }
    __syncthreads();
    for (int64_t i = tid; i < n; i += blockDim.x) {
        const uint64_t key = dsv4_topk_key(x[i], i, idx_bits);
        if (key <= kth) {
            sel[atomicAdd(&cnt, 1u)] = key;   // exactly k keys
        }
    }
    __syncthreads();
    // bitonic sort, ascending
    for (int size = 2; size <= P; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < P; i += blockDim.x) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool asc = (i & size) == 0;
                    const unsigned long long a = sel[i], b = sel[j];
                    if ((a > b) == asc) {
                        sel[i] = b;
                        sel[j] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    const unsigned long long imask = (1ull << idx_bits) - 1ull;
    for (int i = tid; i < k; i += blockDim.x) {
        dst[r * k + i] = (int32_t) (sel[i] & imask);
    }
}

bool ggml_cuda_dsv4_topk_supported(const ggml_tensor * op) {
    const ggml_tensor * a = op->src[0];
    return a->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 && a->nb[0] == sizeof(float) && a->nb[1] % sizeof(float) == 0 &&
           ggml_is_contiguous(op) && op->ne[0] <= DSV4_TOPK_MAX && a->ne[0] <= INT32_MAX && a->ne[1] <= INT_MAX;
}

void ggml_cuda_op_dsv4_topk(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * a = dst->src[0];
    GGML_ASSERT(ggml_cuda_dsv4_topk_supported(dst));
    const int64_t n = a->ne[0], rows = a->ne[1];
    const int     k = (int) dst->ne[0];
    if (rows == 0) {
        return;
    }
    int idx_bits = 1;
    while (((int64_t) 1 << idx_bits) < n) {
        ++idx_bits;
    }
    dsv4_topk_kernel<<<(unsigned) rows, DSV4_TOPK_BLOCK, 0, ctx.stream()>>>((const char *) a->data, (int32_t *) dst->data, n, k, a->nb[1], idx_bits);
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// GGML_OP_MHC_PRE / GGML_OP_MHC_POST (reference: ggml_compute_forward_mhc_pre / _post)

#define MHC_MAX_HC 8
#define MHC_MAX_M  ((2 + MHC_MAX_HC) * MHC_MAX_HC)

struct mhc_pre_params {
    const float * x;      // [n_embd, hc, n_tokens], contiguous
    const char  * z;      // [M, n_tokens, n_part], nb0 = 4
    const float * base;   // [M]
    const float * scale;  // [3]
    float       * dst;    // u [n_embd, n_tokens] then w [M, n_tokens]
    int64_t n_embd, n_tokens, hc, n_part;
    size_t  znb1, znb2;
    float   rms_eps, hc_eps;
    int     iters;
};

// one block per token
static __global__ void __launch_bounds__(256) mhc_pre_kernel(const mhc_pre_params p) {
    __shared__ float zsum[MHC_MAX_M];
    __shared__ float wsh[MHC_MAX_M];
    __shared__ float red[256 / WARP_SIZE];
    __shared__ float inv_sh;

    const int64_t t   = blockIdx.x;
    const int     tid = threadIdx.x;
    const int64_t hc  = p.hc, M = (2 + hc) * hc, K = hc * p.n_embd;
    const float * xt  = p.x + t * K;

    if (tid < M) {
        float acc = *(const float *) (p.z + t * p.znb1 + tid * sizeof(float));
        for (int64_t q = 1; q < p.n_part; ++q) {
            acc += *(const float *) (p.z + q * p.znb2 + t * p.znb1 + tid * sizeof(float));
        }
        zsum[tid] = acc;
    }

    float ss = 0.0f;
    for (int64_t i = tid; i < K; i += blockDim.x) {
        ss += xt[i] * xt[i];
    }
    ss = warp_reduce_sum(ss);
    if (tid % WARP_SIZE == 0) {
        red[tid / WARP_SIZE] = ss;
    }
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < (int) (blockDim.x / WARP_SIZE); ++i) {
            s += red[i];
        }
        const float inv = 1.0f / sqrtf(s / (float) K + p.rms_eps);
        inv_sh = inv;

        const float * b  = p.base;
        const float * sc = p.scale;
        float * pre  = wsh;
        float * post = wsh + hc;
        float * C    = wsh + 2 * hc;
        for (int64_t n = 0; n < hc; ++n) {
            pre[n]  = 1.0f / (1.0f + expf(-((zsum[n]      * inv) * sc[0] + b[n])))      + p.hc_eps;
            post[n] = 2.0f / (1.0f + expf(-((zsum[hc + n] * inv) * sc[1] + b[hc + n])));
        }
        for (int64_t i = 0; i < hc; ++i) {
            float * row = C + i * hc;
            float mx = -INFINITY;
            for (int64_t j = 0; j < hc; ++j) {
                row[j] = (zsum[2 * hc + i * hc + j] * inv) * sc[2] + b[2 * hc + i * hc + j];
                mx = fmaxf(mx, row[j]);
            }
            float sum = 0.0f;
            for (int64_t j = 0; j < hc; ++j) {
                row[j] = expf(row[j] - mx);
                sum += row[j];
            }
            for (int64_t j = 0; j < hc; ++j) {
                row[j] = row[j] / sum + p.hc_eps;
            }
        }
        for (int it = 0; it < p.iters; ++it) {
            if (it > 0) {
                for (int64_t i = 0; i < hc; ++i) {   // row normalisation
                    float sum = 0.0f;
                    for (int64_t j = 0; j < hc; ++j) sum += C[i * hc + j];
                    for (int64_t j = 0; j < hc; ++j) C[i * hc + j] /= (sum + p.hc_eps);
                }
            }
            for (int64_t j = 0; j < hc; ++j) {       // column normalisation
                float sum = 0.0f;
                for (int64_t i = 0; i < hc; ++i) sum += C[i * hc + j];
                for (int64_t i = 0; i < hc; ++i) C[i * hc + j] /= (sum + p.hc_eps);
            }
        }
    }
    __syncthreads();

    float * wt = p.dst + p.n_embd * p.n_tokens + t * M;
    if (tid < M) {
        wt[tid] = wsh[tid];
    }
    float * ut = p.dst + t * p.n_embd;
    for (int64_t e = tid; e < p.n_embd; e += blockDim.x) {
        float acc = 0.0f;
        for (int64_t n = 0; n < hc; ++n) {
            acc += wsh[n] * xt[n * p.n_embd + e];
        }
        ut[e] = acc;
    }
}

// dst[e, j, t] = post[j, t] * a[e, t] + sum_i C[i, j, t] * x[e, i, t], one thread per element
static __global__ void mhc_post_kernel(const float * __restrict__ x, const char * __restrict__ a, const float * __restrict__ w, float * __restrict__ dst,
                                       const int64_t n_embd, const int64_t hc, const int64_t n_tokens, const size_t anb1) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n_embd * hc * n_tokens) {
        return;
    }
    const int64_t e = id % n_embd, j = (id / n_embd) % hc, t = id / (n_embd * hc);
    const int64_t M  = (2 + hc) * hc;
    const float * wt = w + n_embd * n_tokens + t * M;
    const float * C  = wt + 2 * hc;
    const float * xt = x + t * hc * n_embd;
    float acc = wt[hc + j] * ((const float *) (a + t * anb1))[e];
    for (int64_t i = 0; i < hc; ++i) {
        acc += C[i * hc + j] * xt[i * n_embd + e];
    }
    dst[id] = acc;
}

bool ggml_cuda_mhc_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    if (x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[1] > MHC_MAX_HC || !ggml_is_contiguous(op)) {
        return false;
    }
    if (op->op == GGML_OP_MHC_PRE) {
        return op->src[1]->nb[0] == sizeof(float) && op->src[1]->nb[1] % sizeof(float) == 0 && op->src[1]->nb[2] % sizeof(float) == 0 &&
               ggml_is_contiguous(op->src[2]) && ggml_is_contiguous(op->src[3]) && x->ne[2] <= INT_MAX;
    }
    return op->src[1]->nb[0] == sizeof(float) && op->src[1]->nb[1] % sizeof(float) == 0 && ggml_is_contiguous(op->src[2]);
}

void ggml_cuda_op_mhc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * z = dst->src[1];
    GGML_ASSERT(ggml_cuda_mhc_supported(dst));
    mhc_pre_params p;
    p.x        = (const float *) x->data;
    p.z        = (const char *) z->data;
    p.base     = (const float *) dst->src[2]->data;
    p.scale    = (const float *) dst->src[3]->data;
    p.dst      = (float *) dst->data;
    p.n_embd   = x->ne[0];
    p.hc       = x->ne[1];
    p.n_tokens = x->ne[2];
    p.n_part   = z->ne[2];
    p.znb1     = z->nb[1];
    p.znb2     = z->nb[2];
    p.rms_eps  = ggml_get_op_params_f32(dst, 0);
    p.hc_eps   = ggml_get_op_params_f32(dst, 1);
    p.iters    = ggml_get_op_params_i32(dst, 2);
    if (p.n_tokens == 0) {
        return;
    }
    mhc_pre_kernel<<<(unsigned) p.n_tokens, 256, 0, ctx.stream()>>>(p);
}

void ggml_cuda_op_mhc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * a = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    GGML_ASSERT(ggml_cuda_mhc_supported(dst));
    const int64_t n = ggml_nelements(dst);
    if (n == 0) {
        return;
    }
    const int threads = 256;
    mhc_post_kernel<<<(unsigned) ((n + threads - 1) / threads), threads, 0, ctx.stream()>>>(
        (const float *) x->data, (const char *) a->data, (const float *) w->data, (float *) dst->data, x->ne[0], x->ne[1], x->ne[2], a->nb[1]);
}
