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

static __global__ void dsv4_moe_wsum_vec4_kernel(const float4 * __restrict__ x4, const float * __restrict__ w, float4 * __restrict__ dst4,
                                                 const int64_t ne4, const int64_t n_used, const int64_t T) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= ne4 * T) {
        return;
    }
    const int64_t t = id / ne4, e4 = id % ne4;
    const float4 * xt = x4 + t * ne4 * n_used;
    const float  * wt = w + t * n_used;
    const float    w0 = wt[0];
    const float4   v0 = xt[e4];
    float a0 = __fmul_rn(v0.x, w0);
    float a1 = __fmul_rn(v0.y, w0);
    float a2 = __fmul_rn(v0.z, w0);
    float a3 = __fmul_rn(v0.w, w0);
    for (int64_t i = 1; i < n_used; ++i) {
        const float  wi = wt[i];
        const float4 vi = xt[i * ne4 + e4];
        a0 = __fadd_rn(a0, __fmul_rn(vi.x, wi));
        a1 = __fadd_rn(a1, __fmul_rn(vi.y, wi));
        a2 = __fadd_rn(a2, __fmul_rn(vi.z, wi));
        a3 = __fadd_rn(a3, __fmul_rn(vi.w, wi));
    }
    dst4[id] = make_float4(a0, a1, a2, a3);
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
    if ((ne & 3) == 0 && (((uintptr_t) x->data | (uintptr_t) dst->data) & 15) == 0) {
        const int64_t ne4 = ne >> 2;
        const int64_t n4  = ne4 * T;
        dsv4_moe_wsum_vec4_kernel<<<(unsigned) ((n4 + threads - 1) / threads), threads, 0, ctx.stream()>>>(
            (const float4 *) x->data, (const float *) w->data, (float4 *) dst->data, ne4, n_used, T);
    } else {
        dsv4_moe_wsum_kernel<<<(unsigned) ((n + threads - 1) / threads), threads, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) w->data, (float *) dst->data, ne, n_used, T);
    }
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

static __global__ void k_q4x_hc_combine_vec4(
        const float4 * __restrict__ R,
        const float4 * __restrict__ y,
        const float  * __restrict__ inject,
        float4       * __restrict__ dst,
        const int64_t n4,
        const int64_t hc,
        const int64_t nt,
        const float   s1_scale,
        const float   s2_scale) {
    const int64_t id    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = n4 * hc * nt;
    if (id >= total) {
        return;
    }
    const int64_t e4  = id % n4;
    const int64_t ct  = id / n4;
    const int64_t t   = ct / hc;
    const float   w   = s2_scale / (1.0f + expf(-(inject[ct] * s1_scale)));
    const float4  rv  = R[id];
    const float4  yv  = y[t * n4 + e4];
    dst[id] = make_float4(
        fmaf(w, yv.x, rv.x),
        fmaf(w, yv.y, rv.y),
        fmaf(w, yv.z, rv.z),
        fmaf(w, yv.w, rv.w));
}

bool ggml_cuda_op_q4x_hc_combine(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * R,
        const ggml_tensor         * y,
        const ggml_tensor         * inject,
        const float                 s1_scale,
        const float                 s2_scale,
        ggml_tensor               * dst) {
    if (!R || !y || !inject || !dst) {
        return false;
    }
    if (R->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32 ||
        inject->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(R) || !ggml_is_contiguous(y) ||
        !ggml_is_contiguous(inject) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t n_embd = dst->ne[0];
    const int64_t hc     = dst->ne[1];
    const int64_t nt     = dst->ne[2];
    if (dst->ne[3] != 1 || R->ne[0] != n_embd || R->ne[1] != hc || R->ne[2] != nt || R->ne[3] != 1 ||
        y->ne[0] != n_embd || y->ne[1] != 1 || y->ne[2] != nt || y->ne[3] != 1 ||
        inject->ne[0] != hc || inject->ne[1] != nt || inject->ne[2] != 1 || inject->ne[3] != 1) {
        return false;
    }
    if ((n_embd & 3) != 0 ||
        ((((uintptr_t) R->data) & 15) != 0) ||
        ((((uintptr_t) y->data) & 15) != 0) ||
        ((((uintptr_t) dst->data) & 15) != 0)) {
        return false;
    }
    const int64_t n4    = n_embd >> 2;
    const int64_t total = n4 * hc * nt;
    if (total <= 0) {
        return true;
    }
    constexpr int threads = 256;
    k_q4x_hc_combine_vec4<<<(unsigned) ((total + threads - 1) / threads), threads, 0, ctx.stream()>>>(
        (const float4 *) R->data, (const float4 *) y->data, (const float *) inject->data,
        (float4 *) dst->data, n4, hc, nt, s1_scale, s2_scale);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static __global__ void k_q4x_hc_gate_mean_vec4(
        const float4 * __restrict__ xn,
        const float4 * __restrict__ up,
        const float  * __restrict__ w,
        float4       * __restrict__ dst,
        const int64_t n4,
        const int64_t hc,
        const int64_t nt) {
    const int64_t id    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = n4 * nt;
    if (id >= total) {
        return;
    }
    const int64_t e4 = id % n4;
    const int64_t t  = id / n4;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int64_t c = 0; c < hc; ++c) {
        const float   wc  = w[t * hc + c];
        const int64_t idx = (t * hc + c) * n4 + e4;
        const float4  xv  = xn[idx];
        const float4  uv  = up[idx];
        const float   g0  = 1.0f / (1.0f + expf(-uv.x));
        const float   g1  = 1.0f / (1.0f + expf(-uv.y));
        const float   g2  = 1.0f / (1.0f + expf(-uv.z));
        const float   g3  = 1.0f / (1.0f + expf(-uv.w));
        acc.x = fmaf(wc, xv.x * g0, acc.x);
        acc.y = fmaf(wc, xv.y * g1, acc.y);
        acc.z = fmaf(wc, xv.z * g2, acc.z);
        acc.w = fmaf(wc, xv.w * g3, acc.w);
    }
    dst[id] = acc;
}

bool ggml_cuda_op_q4x_hc_gate_mean(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * xn,
        const ggml_tensor         * up,
        const ggml_tensor         * w,
        ggml_tensor               * dst) {
    if (!xn || !up || !w || !dst) {
        return false;
    }
    if (xn->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 ||
        w->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(xn) || !ggml_is_contiguous(up) ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t n_embd = dst->ne[0];
    const int64_t nt     = dst->ne[1];
    const int64_t hc     = w->ne[1];
    if (dst->ne[2] != 1 || dst->ne[3] != 1 ||
        w->ne[0] != 1 || w->ne[2] != nt || w->ne[3] != 1 ||
        xn->ne[0] != n_embd * hc || xn->ne[1] != nt || xn->ne[2] != 1 || xn->ne[3] != 1 ||
        up->ne[0] != n_embd * hc || up->ne[1] != nt || up->ne[2] != 1 || up->ne[3] != 1) {
        return false;
    }
    if ((n_embd & 3) != 0 ||
        ((((uintptr_t) xn->data) & 15) != 0) ||
        ((((uintptr_t) up->data) & 15) != 0) ||
        ((((uintptr_t) dst->data) & 15) != 0)) {
        return false;
    }
    const int64_t n4    = n_embd >> 2;
    const int64_t total = n4 * nt;
    if (total <= 0) {
        return true;
    }
    constexpr int threads = 256;
    k_q4x_hc_gate_mean_vec4<<<(unsigned) ((total + threads - 1) / threads), threads, 0, ctx.stream()>>>(
        (const float4 *) xn->data, (const float4 *) up->data, (const float *) w->data,
        (float4 *) dst->data, n4, hc, nt);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

template <int NCOLS_DST>
static __global__ void k_q4x_hc_down_silu_inject_bf16(
        const uint4  * __restrict__ w_down8,
        const uint4  * __restrict__ w_inj8,
        const float4 * __restrict__ xn4,
        float        * __restrict__ lo,
        float        * __restrict__ inj,
        const int    ncols8,
        const int    n_down,
        const int    n_inj,
        const float  scale) {
    constexpr int warp_size     = ggml_cuda_get_physical_warp_size();
    constexpr int block_threads = 256;
    constexpr int nwarps        = block_threads / warp_size;

    const int row    = blockIdx.x;
    const bool is_inj = row >= n_down;
    const uint4 * w8 = is_inj
        ? (w_inj8  + (int64_t) (row - n_down) * ncols8)
        : (w_down8 + (int64_t) row * ncols8);

    const int stride_x4 = ncols8 * 2;
    float sum[NCOLS_DST];
    #pragma unroll
    for (int j = 0; j < NCOLS_DST; ++j) {
        sum[j] = 0.0f;
    }

    for (int col8 = threadIdx.x; col8 < ncols8; col8 += block_threads) {
        const uint4 w  = w8[col8];
        const float w0 = __uint_as_float(w.x << 16);
        const float w1 = __uint_as_float(w.x & 0xFFFF0000u);
        const float w2 = __uint_as_float(w.y << 16);
        const float w3 = __uint_as_float(w.y & 0xFFFF0000u);
        const float w4 = __uint_as_float(w.z << 16);
        const float w5 = __uint_as_float(w.z & 0xFFFF0000u);
        const float w6 = __uint_as_float(w.w << 16);
        const float w7 = __uint_as_float(w.w & 0xFFFF0000u);
        #pragma unroll
        for (int j = 0; j < NCOLS_DST; ++j) {
            const float4 y0 = xn4[(int64_t) j * stride_x4 + col8 * 2 + 0];
            const float4 y1 = xn4[(int64_t) j * stride_x4 + col8 * 2 + 1];
            sum[j] = fmaf(w0, y0.x, sum[j]);
            sum[j] = fmaf(w1, y0.y, sum[j]);
            sum[j] = fmaf(w2, y0.z, sum[j]);
            sum[j] = fmaf(w3, y0.w, sum[j]);
            sum[j] = fmaf(w4, y1.x, sum[j]);
            sum[j] = fmaf(w5, y1.y, sum[j]);
            sum[j] = fmaf(w6, y1.z, sum[j]);
            sum[j] = fmaf(w7, y1.w, sum[j]);
        }
    }

    __shared__ float smem[nwarps][NCOLS_DST];
    const int warp_id = threadIdx.x / warp_size;
    const int lane    = threadIdx.x & (warp_size - 1);

    #pragma unroll
    for (int j = 0; j < NCOLS_DST; ++j) {
        sum[j] = warp_reduce_sum<warp_size>(sum[j]);
        if (lane == 0) {
            smem[warp_id][j] = sum[j];
        }
    }
    __syncthreads();

    if (warp_id == 0 && lane < NCOLS_DST) {
        float v = 0.0f;
        #pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            v += smem[w][lane];
        }
        if (is_inj) {
            inj[(int64_t) lane * n_inj + (row - n_down)] = v;
        } else {
            v *= scale;
            lo[(int64_t) lane * n_down + row] = v / (1.0f + expf(-v));
        }
    }
}

bool ggml_cuda_op_q4x_hc_down_silu_inject_bf16(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * w_down,
        const ggml_tensor         * xn,
        const float                 scale,
        ggml_tensor               * lo_dst,
        const ggml_tensor         * w_inject,
        ggml_tensor               * inj_dst) {
    if (!w_down || !xn || !lo_dst) {
        return false;
    }
    if (w_down->type != GGML_TYPE_BF16 || xn->type != GGML_TYPE_F32 || lo_dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(w_down) || !ggml_is_contiguous(xn) || !ggml_is_contiguous(lo_dst)) {
        return false;
    }
    if (w_down->ne[2] != 1 || w_down->ne[3] != 1 || xn->ne[2] != 1 || xn->ne[3] != 1 ||
        lo_dst->ne[2] != 1 || lo_dst->ne[3] != 1) {
        return false;
    }
    const int64_t K      = w_down->ne[0];
    const int64_t n_down = w_down->ne[1];
    const int64_t nt     = xn->ne[1];
    if (xn->ne[0] != K || lo_dst->ne[0] != n_down || lo_dst->ne[1] != nt ||
        nt < 1 || nt > 8 || (K & 7) != 0 || n_down <= 0) {
        return false;
    }
    if ((((uintptr_t) w_down->data) & 15) != 0 || (((uintptr_t) xn->data) & 15) != 0) {
        return false;
    }
    int64_t n_inj = 0;
    const uint4 * w_inj8 = nullptr;
    float * inj_ptr = nullptr;
    if (w_inject || inj_dst) {
        if (!w_inject || !inj_dst ||
            w_inject->type != GGML_TYPE_BF16 || inj_dst->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(w_inject) || !ggml_is_contiguous(inj_dst) ||
            w_inject->ne[0] != K || w_inject->ne[2] != 1 || w_inject->ne[3] != 1 ||
            inj_dst->ne[0] != w_inject->ne[1] || inj_dst->ne[1] != nt ||
            inj_dst->ne[2] != 1 || inj_dst->ne[3] != 1 ||
            (((uintptr_t) w_inject->data) & 15) != 0) {
            return false;
        }
        n_inj   = w_inject->ne[1];
        w_inj8  = (const uint4 *) w_inject->data;
        inj_ptr = (float *) inj_dst->data;
    }

    const int ncols8 = (int) (K >> 3);
    const unsigned grid = (unsigned) (n_down + n_inj);
    auto launch = [&](auto tag) {
        constexpr int NC = decltype(tag)::value;
        k_q4x_hc_down_silu_inject_bf16<NC><<<grid, 256, 0, ctx.stream()>>>(
            (const uint4 *) w_down->data, w_inj8, (const float4 *) xn->data,
            (float *) lo_dst->data, inj_ptr, ncols8, (int) n_down, (int) n_inj, scale);
    };
    switch (nt) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default: return false;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

template <int NCOLS_DST>
static __global__ void k_q4x_hc_up_gate_mean_bf16(
        const uint4  * __restrict__ w_up8,
        const float4 * __restrict__ lo4,
        const float  * __restrict__ xn,
        const float  * __restrict__ w_mean,
        float        * __restrict__ dst,
        const int    ncols8,
        const int    n_embd,
        const int    hc) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    // One block per output element e, one warp per stream c (0..hc-1):
    // maximizes parallelism (n_embd blocks x hc warps), keeps 1 load per warp when K <= warp_size*8,
    // and reduces across the hc streams in tiny shared memory without DRAM round-trips.
    const int e    = blockIdx.x;
    const int c    = threadIdx.x / warp_size;
    const int lane = threadIdx.x & (warp_size - 1);
    if (e >= n_embd || c >= hc) {
        return;
    }

    const int stride_lo4 = ncols8 * 2;
    const uint4 * row_w  = w_up8 + (int64_t) (c * n_embd + e) * ncols8;

    float dot[NCOLS_DST];
    #pragma unroll
    for (int j = 0; j < NCOLS_DST; ++j) {
        dot[j] = 0.0f;
    }

    for (int col8 = lane; col8 < ncols8; col8 += warp_size) {
        const uint4 w  = row_w[col8];
        const float w0 = __uint_as_float(w.x << 16);
        const float w1 = __uint_as_float(w.x & 0xFFFF0000u);
        const float w2 = __uint_as_float(w.y << 16);
        const float w3 = __uint_as_float(w.y & 0xFFFF0000u);
        const float w4 = __uint_as_float(w.z << 16);
        const float w5 = __uint_as_float(w.z & 0xFFFF0000u);
        const float w6 = __uint_as_float(w.w << 16);
        const float w7 = __uint_as_float(w.w & 0xFFFF0000u);
        #pragma unroll
        for (int j = 0; j < NCOLS_DST; ++j) {
            const float4 y0 = lo4[(int64_t) j * stride_lo4 + col8 * 2 + 0];
            const float4 y1 = lo4[(int64_t) j * stride_lo4 + col8 * 2 + 1];
            dot[j] = fmaf(w0, y0.x, dot[j]);
            dot[j] = fmaf(w1, y0.y, dot[j]);
            dot[j] = fmaf(w2, y0.z, dot[j]);
            dot[j] = fmaf(w3, y0.w, dot[j]);
            dot[j] = fmaf(w4, y1.x, dot[j]);
            dot[j] = fmaf(w5, y1.y, dot[j]);
            dot[j] = fmaf(w6, y1.z, dot[j]);
            dot[j] = fmaf(w7, y1.w, dot[j]);
        }
    }

    __shared__ float smem[8][NCOLS_DST];

    #pragma unroll
    for (int j = 0; j < NCOLS_DST; ++j) {
        dot[j] = warp_reduce_sum<warp_size>(dot[j]);
        if (lane == 0) {
            const float g  = 1.0f / (1.0f + expf(-dot[j]));
            const float wc = w_mean[(int64_t) j * hc + c];
            const float xv = xn[((int64_t) j * hc + c) * n_embd + e];
            smem[c][j] = wc * (xv * g);
        }
    }
    __syncthreads();

    if (c == 0 && lane < NCOLS_DST) {
        float acc = 0.0f;
        for (int s = 0; s < hc; ++s) {
            acc += smem[s][lane];
        }
        dst[(int64_t) lane * n_embd + e] = acc;
    }
}

bool ggml_cuda_op_q4x_hc_up_gate_mean_bf16(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * w_up,
        const ggml_tensor         * lo,
        const ggml_tensor         * xn,
        const ggml_tensor         * w_mean,
        ggml_tensor               * dst) {
    if (!w_up || !lo || !xn || !w_mean || !dst) {
        return false;
    }
    if (w_up->type != GGML_TYPE_BF16 || lo->type != GGML_TYPE_F32 ||
        xn->type != GGML_TYPE_F32 || w_mean->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(w_up) || !ggml_is_contiguous(lo) ||
        !ggml_is_contiguous(xn) || !ggml_is_contiguous(w_mean) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t K      = w_up->ne[0];
    const int64_t n_embd = dst->ne[0];
    const int64_t nt     = dst->ne[1];
    const int64_t hc     = w_mean->ne[1];
    if (w_up->ne[1] != n_embd * hc || w_up->ne[2] != 1 || w_up->ne[3] != 1 ||
        lo->ne[0] != K || lo->ne[1] != nt || lo->ne[2] != 1 || lo->ne[3] != 1 ||
        xn->ne[0] != n_embd * hc || xn->ne[1] != nt || xn->ne[2] != 1 || xn->ne[3] != 1 ||
        w_mean->ne[0] != 1 || w_mean->ne[2] != nt || w_mean->ne[3] != 1 ||
        dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (nt < 1 || nt > 8 || hc < 1 || hc > 8 || (K & 7) != 0 || n_embd <= 0) {
        return false;
    }
    if ((((uintptr_t) w_up->data) & 15) != 0 || (((uintptr_t) lo->data) & 15) != 0) {
        return false;
    }

    const int ncols8    = (int) (K >> 3);
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const unsigned grid  = (unsigned) n_embd;
    const unsigned block = (unsigned) (hc * warp_size);

    auto launch = [&](auto tag) {
        constexpr int NC = decltype(tag)::value;
        k_q4x_hc_up_gate_mean_bf16<NC><<<grid, block, 0, ctx.stream()>>>(
            (const uint4 *) w_up->data, (const float4 *) lo->data,
            (const float *) xn->data, (const float *) w_mean->data,
            (float *) dst->data, ncols8, (int) n_embd, (int) hc);
    };
    switch (nt) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default: return false;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static __global__ void k_scale_silu_vec4(
        const float4 * __restrict__ x,
        float4       * __restrict__ dst,
        const int64_t n4,
        const float   scale) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n4) {
        return;
    }
    const float4 xv = x[id];
    const float  v0 = xv.x * scale;
    const float  v1 = xv.y * scale;
    const float  v2 = xv.z * scale;
    const float  v3 = xv.w * scale;
    dst[id] = make_float4(
        v0 / (1.0f + expf(-v0)),
        v1 / (1.0f + expf(-v1)),
        v2 / (1.0f + expf(-v2)),
        v3 / (1.0f + expf(-v3)));
}

bool ggml_cuda_op_scale_silu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * x,
        const float                 scale,
        ggml_tensor               * dst) {
    if (!x || !dst || x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t ne = ggml_nelements(dst);
    if (ne != ggml_nelements(x) || (ne & 3) != 0 ||
        ((((uintptr_t) x->data) & 15) != 0) || ((((uintptr_t) dst->data) & 15) != 0)) {
        return false;
    }
    const int64_t n4 = ne >> 2;
    if (n4 <= 0) {
        return true;
    }
    constexpr int threads = 256;
    k_scale_silu_vec4<<<(unsigned) ((n4 + threads - 1) / threads), threads, 0, ctx.stream()>>>(
        (const float4 *) x->data, (float4 *) dst->data, n4, scale);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static __global__ void k_add_softplus_mul_f32(
        const float * __restrict__ a,
        const float * __restrict__ b,
        const float * __restrict__ c,
        float       * __restrict__ dst,
        const int64_t n,
        const int64_t nb,
        const int64_t nc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float x = a[i] + b[i % nb];
    const float sp = (x > 20.0f) ? x : log1pf(expf(x));
    dst[i] = sp * c[i % nc];
}

bool ggml_cuda_op_add_softplus_mul(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * a,
        const ggml_tensor         * b,
        const ggml_tensor         * c,
        ggml_tensor               * dst) {
    if (!a || !b || !c || !dst) {
        return false;
    }
    if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
        c->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(a) || !ggml_is_contiguous(b) ||
        !ggml_is_contiguous(c) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (!ggml_are_same_shape(a, dst)) {
        return false;
    }
    const int64_t nb = ggml_nelements(b);
    const int64_t nc = ggml_nelements(c);
    const int64_t n  = ggml_nelements(dst);
    if ((b->ne[0] != a->ne[0] && b->ne[0] != 1) || b->ne[1] != 1 || b->ne[2] != 1 || b->ne[3] != 1 ||
        (c->ne[0] != a->ne[0] && c->ne[0] != 1) || c->ne[1] != 1 || c->ne[2] != 1 || c->ne[3] != 1) {
        return false;
    }
    if (n <= 0) {
        return true;
    }
    constexpr int threads = 256;
    k_add_softplus_mul_f32<<<(unsigned) ((n + threads - 1) / threads), threads, 0, ctx.stream()>>>(
        (const float *) a->data, (const float *) b->data, (const float *) c->data,
        (float *) dst->data, n, nb, nc);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static __global__ void k_rms_norm_mul_sigmoid_vec4(
        const float4 * __restrict__ x4,
        const float4 * __restrict__ w4,
        const float4 * __restrict__ z4,
        float4       * __restrict__ dst4,
        const int    ncols4,
        const int    nrows,
        const float  eps,
        const float  inv_ncols) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int row  = blockIdx.x;
    const int lane = threadIdx.x;
    if (row >= nrows) {
        return;
    }
    const float4 * xr = x4 + (int64_t) row * ncols4;
    const float4 * zr = z4 + (int64_t) row * ncols4;
    float4       * dr = dst4 + (int64_t) row * ncols4;

    float sum_sq = 0.0f;
    for (int i = lane; i < ncols4; i += warp_size) {
        const float4 v = xr[i];
        sum_sq = fmaf(v.x, v.x, sum_sq);
        sum_sq = fmaf(v.y, v.y, sum_sq);
        sum_sq = fmaf(v.z, v.z, sum_sq);
        sum_sq = fmaf(v.w, v.w, sum_sq);
    }
    sum_sq = warp_reduce_sum<warp_size>(sum_sq);
    const float scale = rsqrtf(sum_sq * inv_ncols + eps);

    for (int i = lane; i < ncols4; i += warp_size) {
        const float4 xv = xr[i];
        const float4 wv = w4[i];
        const float4 zv = zr[i];
        dr[i] = make_float4(
            (xv.x * scale * wv.x) / (1.0f + expf(-zv.x)),
            (xv.y * scale * wv.y) / (1.0f + expf(-zv.y)),
            (xv.z * scale * wv.z) / (1.0f + expf(-zv.z)),
            (xv.w * scale * wv.w) / (1.0f + expf(-zv.w)));
    }
}

bool ggml_cuda_op_rms_norm_mul_sigmoid(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * x,
        const float                 eps,
        const ggml_tensor         * w,
        const ggml_tensor         * z,
        ggml_tensor               * dst) {
    if (!x || !w || !z || !dst) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
        z->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(w) ||
        !ggml_is_contiguous(z) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (!ggml_are_same_shape(x, z) || !ggml_are_same_shape(x, dst)) {
        return false;
    }
    const int64_t ncols = x->ne[0];
    const int64_t nrows = ggml_nrows(x);
    if (w->ne[0] != ncols || w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1 ||
        ncols <= 0 || ncols > 256 || (ncols & 3) != 0 || nrows <= 0 || nrows > 65535) {
        return false;
    }
    if ((((uintptr_t) x->data) & 15) != 0 || (((uintptr_t) w->data) & 15) != 0 ||
        (((uintptr_t) z->data) & 15) != 0 || (((uintptr_t) dst->data) & 15) != 0) {
        return false;
    }
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    k_rms_norm_mul_sigmoid_vec4<<<(unsigned) nrows, (unsigned) warp_size, 0, ctx.stream()>>>(
        (const float4 *) x->data, (const float4 *) w->data,
        (const float4 *) z->data, (float4 *) dst->data,
        (int) (ncols >> 2), (int) nrows, eps, 1.0f / (float) ncols);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static __global__ void k_q4x_moe_shexp_add_vec4(
        const float4 * __restrict__ moe4,
        const float4 * __restrict__ shexp4,
        const float  * __restrict__ sgate_raw,
        float4       * __restrict__ dst4,
        const int64_t n4,
        const int64_t nt) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n4 * nt) {
        return;
    }
    const int64_t t = id / n4;
    const float g = 1.0f / (1.0f + expf(-sgate_raw[t]));
    const float4 mv = moe4[id];
    const float4 sv = shexp4[id];
    dst4[id] = make_float4(
        fmaf(sv.x, g, mv.x),
        fmaf(sv.y, g, mv.y),
        fmaf(sv.z, g, mv.z),
        fmaf(sv.w, g, mv.w));
}

bool ggml_cuda_op_q4x_moe_shexp_add(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * moe,
        const ggml_tensor         * shexp,
        const ggml_tensor         * sgate_raw,
        ggml_tensor               * dst) {
    if (!moe || !shexp || !sgate_raw || !dst) {
        return false;
    }
    if (moe->type != GGML_TYPE_F32 || shexp->type != GGML_TYPE_F32 ||
        sgate_raw->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(moe) || !ggml_is_contiguous(shexp) ||
        !ggml_is_contiguous(sgate_raw) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (!ggml_are_same_shape(moe, shexp) || !ggml_are_same_shape(moe, dst)) {
        return false;
    }
    const int64_t n_embd = dst->ne[0];
    const int64_t nt     = dst->ne[1];
    if (dst->ne[2] != 1 || dst->ne[3] != 1 ||
        sgate_raw->ne[0] != 1 || sgate_raw->ne[1] != nt || sgate_raw->ne[2] != 1 || sgate_raw->ne[3] != 1 ||
        (n_embd & 3) != 0 || n_embd <= 0 || nt <= 0) {
        return false;
    }
    if ((((uintptr_t) moe->data) & 15) != 0 || (((uintptr_t) shexp->data) & 15) != 0 ||
        (((uintptr_t) dst->data) & 15) != 0) {
        return false;
    }
    const int64_t n4    = n_embd >> 2;
    const int64_t total = n4 * nt;
    constexpr int threads = 256;
    k_q4x_moe_shexp_add_vec4<<<(unsigned) ((total + threads - 1) / threads), threads, 0, ctx.stream()>>>(
        (const float4 *) moe->data, (const float4 *) shexp->data, (const float *) sgate_raw->data,
        (float4 *) dst->data, n4, nt);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// GGML_OP_KDA_STEP: single-pass register-resident KDA / GDN autoregressive step.
// Supports both GLM-5.3 KDA (per-element decay gk[S_k, H, 1, B], optional gated decay)
// and Qwen4 / Qwen3.5 GDN (per-head scalar decay gk[1, H, 1, B], optional l2_clamp).

struct kda_step_params {
    const float * s;
    const char  * q;
    const char  * k;
    const char  * v;
    const char  * gk;
    const char  * beta;
    const float * dt;
    const float * a;
    float       * dst;
    size_t        q_nb1, q_nb2, q_nb3;
    size_t        k_nb1, k_nb2, k_nb3;
    size_t        v_nb1, v_nb2, v_nb3;
    size_t        gk_nb1, gk_nb2, gk_nb3;
    size_t        beta_nb0, beta_nb2, beta_nb3;
    int64_t       S_v, S_k, H, H_k, T, B;
    float         eps, scale, lower_bound;
    bool          gated, scalar_g, l2_clamp;
};

static __global__ void __launch_bounds__(128) kda_step_f32_s128_kernel(const kda_step_params p) {
    constexpr int S = 128;
    const int tx  = threadIdx.x; // 0..31 (coalesced row)
    const int ty  = threadIdx.y; // 0..3  (column tile of 32)
    const int tid = ty * 32 + tx;
    const int h   = (int) (blockIdx.x >> 2);
    const int blk = (int) (blockIdx.x & 3u);
    const int b   = (int) blockIdx.y;
    if (h >= p.H || b >= p.B) {
        return;
    }
    const int row = blk * 32 + tx;
    const int hk  = h % (int) p.H_k;
    const int c0  = ty * 32;

    __shared__ float sh_q[S];
    __shared__ float sh_k[S];
    __shared__ float sh_e[S];
    __shared__ float sh_red[4][32];

    // Load initial state tile once into registers across all T tokens (eliminates T-1 DRAM state reloads).
    const float * sp = p.s + (int64_t) (b * p.H + h) * (S * S) + row;
    float s_reg[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        s_reg[i] = sp[(c0 + i) * S];
    }

    const int64_t s_base_offset = (int64_t) S * p.H * p.T * p.B;

    for (int64_t t = 0; t < p.T; ++t) {
        const float * qp = (const float *) (p.q + hk * p.q_nb1 + t * p.q_nb2 + b * p.q_nb3);
        const float * kp = (const float *) (p.k + hk * p.k_nb1 + t * p.k_nb2 + b * p.k_nb3);
        const float * vp = (const float *) (p.v + h  * p.v_nb1 + t * p.v_nb2 + b * p.v_nb3);
        const float * gp = (const float *) (p.gk + h * p.gk_nb1 + t * p.gk_nb2 + b * p.gk_nb3);

        const float q_raw = qp[tid];
        const float k_raw = kp[tid];

        float e_scalar = 1.0f;
        if (p.scalar_g) {
            e_scalar = __expf(gp[0]);
        } else {
            const float g = gp[tid];
            sh_e[tid] = p.gated
                ? __expf(p.lower_bound / (1.0f + __expf(p.a[h] * (g + p.dt[h * S + tid]))))
                : __expf(g);
        }

        // Parallel warp-shuffle reduction for qq and kk
        float qq_w = warp_reduce_sum(q_raw * q_raw);
        float kk_w = warp_reduce_sum(k_raw * k_raw);
        if (tx == 0) {
            sh_red[ty][0] = qq_w;
            sh_red[ty][1] = kk_w;
        }
        __syncthreads();

        const float qq = sh_red[0][0] + sh_red[1][0] + sh_red[2][0] + sh_red[3][0];
        const float kk = sh_red[0][1] + sh_red[1][1] + sh_red[2][1] + sh_red[3][1];
        const float q_den = p.l2_clamp ? fmaxf(sqrtf(qq), p.eps) : sqrtf(qq + p.eps);
        const float k_den = p.l2_clamp ? fmaxf(sqrtf(kk), p.eps) : sqrtf(kk + p.eps);
        sh_q[tid] = q_raw * (p.scale / q_den);
        sh_k[tid] = k_raw * (1.0f / k_den);
        __syncthreads();

        const float beta_raw = *(const float *) (p.beta + h * p.beta_nb0 + t * p.beta_nb2 + b * p.beta_nb3);
        const float beta     = 1.0f / (1.0f + __expf(-beta_raw));

        float kstate_part = 0.0f;
        if (p.scalar_g) {
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                const int c = c0 + i;
                const float sv = s_reg[i] * e_scalar;
                s_reg[i] = sv;
                kstate_part = fmaf(sv, sh_k[c], kstate_part);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                const int c = c0 + i;
                const float sv = s_reg[i] * sh_e[c];
                s_reg[i] = sv;
                kstate_part = fmaf(sv, sh_k[c], kstate_part);
            }
        }
        sh_red[ty][tx] = kstate_part;
        __syncthreads();

        const float kstate = sh_red[0][tx] + sh_red[1][tx] + sh_red[2][tx] + sh_red[3][tx];
        const float coef   = beta * (vp[row] - kstate);

        float * o_out = p.dst + (int64_t) ((b * p.T + t) * p.H + h) * S;
        float * s_out = p.dst + s_base_offset + (int64_t) ((b * p.T + t) * p.H + h) * (S * S) + row;
        float out_part = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const int c = c0 + i;
            const float ns = fmaf(coef, sh_k[c], s_reg[i]);
            s_reg[i] = ns;
            s_out[c * S] = ns;
            out_part = fmaf(ns, sh_q[c], out_part);
        }
        __syncthreads();
        sh_red[ty][tx] = out_part;
        __syncthreads();

        if (ty == 0) {
            o_out[row] = sh_red[0][tx] + sh_red[1][tx] + sh_red[2][tx] + sh_red[3][tx];
        }
        if (t + 1 < p.T) {
            __syncthreads();
        }
    }
}

static __global__ void __launch_bounds__(128) kda_step_f32_gen_kernel(const kda_step_params p) {
    const int tid = threadIdx.x;
    const int h   = (int) blockIdx.x;
    const int b   = (int) blockIdx.y;
    if (h >= p.H || b >= p.B) {
        return;
    }
    const int hk = h % (int) p.H_k;

    __shared__ float sh_q[256];
    __shared__ float sh_k[256];
    __shared__ float sh_e[256];
    __shared__ float sh_red[4][2];

    const float * sp_cur = p.s + (int64_t) (b * p.H + h) * p.S_v * p.S_k;
    const int64_t s_base_offset = p.S_v * p.H * p.T * p.B;

    for (int64_t t = 0; t < p.T; ++t) {
        const float * qp = (const float *) (p.q + hk * p.q_nb1 + t * p.q_nb2 + b * p.q_nb3);
        const float * kp = (const float *) (p.k + hk * p.k_nb1 + t * p.k_nb2 + b * p.k_nb3);
        const float * vp = (const float *) (p.v + h  * p.v_nb1 + t * p.v_nb2 + b * p.v_nb3);
        const float * gp = (const float *) (p.gk + h * p.gk_nb1 + t * p.gk_nb2 + b * p.gk_nb3);

        float qq_t = 0.0f, kk_t = 0.0f;
        const float e_scalar = p.scalar_g ? __expf(gp[0]) : 0.0f;
        for (int i = tid; i < (int) p.S_k; i += 128) {
            const float qv = qp[i];
            const float kv = kp[i];
            sh_q[i] = qv;
            sh_k[i] = kv;
            qq_t += qv * qv;
            kk_t += kv * kv;
            if (p.scalar_g) {
                sh_e[i] = e_scalar;
            } else {
                const float g = gp[i];
                sh_e[i] = p.gated
                    ? __expf(p.lower_bound / (1.0f + __expf(p.a[h] * (g + p.dt[h * p.S_k + i]))))
                    : __expf(g);
            }
        }
        qq_t = warp_reduce_sum(qq_t);
        kk_t = warp_reduce_sum(kk_t);
        if ((tid & 31) == 0) {
            sh_red[tid >> 5][0] = qq_t;
            sh_red[tid >> 5][1] = kk_t;
        }
        __syncthreads();
        const float qq = sh_red[0][0] + sh_red[1][0] + sh_red[2][0] + sh_red[3][0];
        const float kk = sh_red[0][1] + sh_red[1][1] + sh_red[2][1] + sh_red[3][1];
        const float qs = p.scale / (p.l2_clamp ? fmaxf(sqrtf(qq), p.eps) : sqrtf(qq + p.eps));
        const float ks = 1.0f    / (p.l2_clamp ? fmaxf(sqrtf(kk), p.eps) : sqrtf(kk + p.eps));
        for (int i = tid; i < (int) p.S_k; i += 128) {
            sh_q[i] *= qs;
            sh_k[i] *= ks;
        }
        __syncthreads();

        const float beta_raw = *(const float *) (p.beta + h * p.beta_nb0 + t * p.beta_nb2 + b * p.beta_nb3);
        const float beta     = 1.0f / (1.0f + __expf(-beta_raw));
        float * o_out = p.dst + (int64_t) ((b * p.T + t) * p.H + h) * p.S_v;
        float * s_out = p.dst + s_base_offset + (int64_t) ((b * p.T + t) * p.H + h) * p.S_v * p.S_k;

        for (int r = tid; r < (int) p.S_v; r += 128) {
            float kstate = 0.0f;
            for (int c = 0; c < (int) p.S_k; ++c) {
                kstate = fmaf(sp_cur[r + c * p.S_v] * sh_e[c], sh_k[c], kstate);
            }
            const float coef = beta * (vp[r] - kstate);
            float acc = 0.0f;
            for (int c = 0; c < (int) p.S_k; ++c) {
                const float ns = fmaf(coef, sh_k[c], sp_cur[r + c * p.S_v] * sh_e[c]);
                s_out[r + c * p.S_v] = ns;
                acc = fmaf(ns, sh_q[c], acc);
            }
            o_out[r] = acc;
        }
        sp_cur = s_out;
        if (t + 1 < p.T) {
            __syncthreads();
        }
    }
}

bool ggml_cuda_kda_step_supported(const ggml_tensor * op) {
    const ggml_tensor * s = op->src[0];
    return s && s->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
           s->ne[0] > 0 && s->ne[0] <= 256 && s->ne[1] > 0 && s->ne[1] <= 256 &&
           s->ne[2] <= 16383 && s->ne[3] <= 65535;
}

void ggml_cuda_op_kda_step(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_kda_step_supported(dst));
    const ggml_tensor * s    = dst->src[0];
    const ggml_tensor * q    = dst->src[1];
    const ggml_tensor * k    = dst->src[2];
    const ggml_tensor * v    = dst->src[3];
    const ggml_tensor * gk   = dst->src[4];
    const ggml_tensor * beta = dst->src[5];

    kda_step_params p{};
    p.s           = (const float *) s->data;
    p.q           = (const char *) q->data;
    p.k           = (const char *) k->data;
    p.v           = (const char *) v->data;
    p.gk          = (const char *) gk->data;
    p.beta        = (const char *) beta->data;
    p.dst         = (float *) dst->data;
    p.q_nb1       = q->nb[1];    p.q_nb2    = q->nb[2];    p.q_nb3    = q->nb[3];
    p.k_nb1       = k->nb[1];    p.k_nb2    = k->nb[2];    p.k_nb3    = k->nb[3];
    p.v_nb1       = v->nb[1];    p.v_nb2    = v->nb[2];    p.v_nb3    = v->nb[3];
    p.gk_nb1      = gk->nb[1];   p.gk_nb2   = gk->nb[2];   p.gk_nb3   = gk->nb[3];
    p.beta_nb0    = beta->nb[0]; p.beta_nb2 = beta->nb[2]; p.beta_nb3 = beta->nb[3];
    p.S_v         = s->ne[0];
    p.S_k         = s->ne[1];
    p.H           = s->ne[2];
    p.H_k         = q->ne[1];
    p.T           = q->ne[2];
    p.B           = s->ne[3];
    p.eps         = ggml_get_op_params_f32(dst, 0);
    p.scale       = ggml_get_op_params_f32(dst, 1);
    p.lower_bound = ggml_get_op_params_f32(dst, 2);
    p.gated       = ggml_get_op_params_f32(dst, 3) != 0.0f;
    p.scalar_g    = gk->ne[0] == 1;
    p.l2_clamp    = (ggml_get_op_params_i32(dst, 4) & 1) != 0;
    p.dt          = p.gated ? (const float *) dst->src[6]->data : nullptr;
    p.a           = p.gated ? (const float *) dst->src[7]->data : nullptr;

    if (p.H == 0 || p.B == 0 || p.T == 0) {
        return;
    }
    if (p.S_v == 128 && p.S_k == 128) {
        dim3 grid((unsigned) (p.H * 4), (unsigned) p.B, 1);
        dim3 block(32, 4, 1);
        kda_step_f32_s128_kernel<<<grid, block, 0, ctx.stream()>>>(p);
    } else {
        dim3 grid((unsigned) p.H, (unsigned) p.B, 1);
        kda_step_f32_gen_kernel<<<grid, 128, 0, ctx.stream()>>>(p);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// GGML_OP_KDA_CONV: fused causal conv1d + SiLU + conv-state update + optional speculative snapshots.

struct kda_conv_params {
    const float * st;
    const float * xs[3];
    const float * ws[3];
    float       * dst;
    int64_t       d_conv, d_inner, n_t, n_seqs, n_snap;
};

static __global__ void __launch_bounds__(128) kda_conv_f32_kernel(const kda_conv_params p) {
    const int64_t item = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t s    = (int64_t) blockIdx.y;
    if (item >= 3 * p.d_inner || s >= p.n_seqs) {
        return;
    }
    const int64_t qkv    = item / p.d_inner;
    const int64_t ch     = item % p.d_inner;
    const int64_t n_tok  = p.n_t * p.n_seqs;
    const int64_t hist   = p.d_conv - 1;
    const int64_t cs     = hist * p.d_inner;
    const int64_t n_r    = 3 * cs;

    const float * x      = p.xs[qkv];
    const float * w      = p.ws[qkv] + ch * p.d_conv;
    const float * sbase  = p.st + s * n_r + qkv * cs + ch * hist;
    float * y_base       = p.dst + qkv * p.d_inner * n_tok;
    float * snew_base    = p.dst + 3 * p.d_inner * n_tok + s * n_r + qkv * cs + ch * hist;
    float * snap_base    = p.dst + 3 * p.d_inner * n_tok + n_r * p.n_seqs + qkv * cs + ch * hist;

    if (p.d_conv <= 8) {
        float wr[8];
        float win[8];
        for (int64_t i = 0; i < p.d_conv; ++i) {
            wr[i] = w[i];
        }
        for (int64_t i = 0; i < hist; ++i) {
            win[i] = sbase[i];
        }
        for (int64_t t = 0; t < p.n_t; ++t) {
            const float cur = x[ch + (s * p.n_t + t) * p.d_inner];
            win[hist] = cur;
            float sum = 0.0f;
            for (int64_t i = 0; i < p.d_conv; ++i) {
                sum = fmaf(wr[i], win[i], sum);
            }
            y_base[ch + (s * p.n_t + t) * p.d_inner] = sum / (1.0f + __expf(-sum));
            for (int64_t i = 0; i < hist; ++i) {
                win[i] = win[i + 1];
            }
            if (t < p.n_snap) {
                for (int64_t i = 0; i < hist; ++i) {
                    snap_base[t * n_r + i] = win[i];
                }
            }
        }
        for (int64_t i = 0; i < hist; ++i) {
            snew_base[i] = win[i];
        }
    } else {
        auto col = [&](int64_t j) -> float {
            return j < hist ? sbase[j] : x[ch + (s * p.n_t + (j - hist)) * p.d_inner];
        };
        for (int64_t t = 0; t < p.n_t; ++t) {
            float sum = 0.0f;
            for (int64_t i = 0; i < p.d_conv; ++i) {
                sum = fmaf(w[i], col(t + i), sum);
            }
            y_base[ch + (s * p.n_t + t) * p.d_inner] = sum / (1.0f + __expf(-sum));
        }
        for (int64_t i = 0; i < hist; ++i) {
            snew_base[i] = col(p.n_t + i);
        }
        const int64_t n_snap_clamped = p.n_snap < p.n_t ? p.n_snap : p.n_t;
        for (int64_t t = 0; t < n_snap_clamped; ++t) {
            for (int64_t i = 0; i < hist; ++i) {
                snap_base[t * n_r + i] = col(t + 1 + i);
            }
        }
    }
}

bool ggml_cuda_kda_conv_supported(const ggml_tensor * op) {
    return op->src[0] && op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
           op->src[0]->ne[1] <= 65535;
}

void ggml_cuda_op_kda_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_kda_conv_supported(dst));
    kda_conv_params p{};
    p.st      = (const float *) dst->src[0]->data;
    p.xs[0]   = (const float *) dst->src[1]->data;
    p.xs[1]   = (const float *) dst->src[2]->data;
    p.xs[2]   = (const float *) dst->src[3]->data;
    p.ws[0]   = (const float *) dst->src[4]->data;
    p.ws[1]   = (const float *) dst->src[5]->data;
    p.ws[2]   = (const float *) dst->src[6]->data;
    p.dst     = (float *) dst->data;
    p.d_conv  = dst->src[4]->ne[0];
    p.d_inner = dst->src[4]->ne[1];
    p.n_seqs  = dst->src[0]->ne[1];
    p.n_t     = dst->src[1]->ne[1] / p.n_seqs;
    p.n_snap  = ggml_get_op_params_i32(dst, 0);
    if (p.d_inner == 0 || p.n_seqs == 0) {
        return;
    }
    dim3 grid((unsigned) ((3 * p.d_inner + 127) / 128), (unsigned) p.n_seqs, 1);
    kda_conv_f32_kernel<<<grid, 128, 0, ctx.stream()>>>(p);
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// GGML_OP_DSA_IDX_REDUCE: out[p, t] = sum_h w[h, t] * relu(scale * s[p, h, t])

static __global__ void __launch_bounds__(256) dsa_idx_reduce_f32_kernel(
        const float * __restrict__ s, const float * __restrict__ w, float * __restrict__ dst,
        const int64_t n_pool, const int64_t n_head, const float scale) {
    __shared__ float sh_w[256];
    const int64_t p = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t t = (int64_t) blockIdx.y;
    const float * wt = w + t * n_head;
    if (n_head <= 256) {
        if (threadIdx.x < (unsigned) n_head) {
            sh_w[threadIdx.x] = wt[threadIdx.x];
        }
        __syncthreads();
    }
    if (p >= n_pool) {
        return;
    }
    const float * st = s + t * n_head * n_pool + p;
    float acc = 0.0f;
    if (n_head <= 256) {
        for (int64_t h = 0; h < n_head; ++h) {
            acc = fmaf(sh_w[h], fmaxf(st[h * n_pool] * scale, 0.0f), acc);
        }
    } else {
        for (int64_t h = 0; h < n_head; ++h) {
            acc = fmaf(wt[h], fmaxf(st[h * n_pool] * scale, 0.0f), acc);
        }
    }
    dst[t * n_pool + p] = acc;
}

bool ggml_cuda_dsa_idx_reduce_supported(const ggml_tensor * op) {
    const ggml_tensor * s = op->src[0];
    const ggml_tensor * w = op->src[1];
    return s && w && s->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(s) && ggml_is_contiguous(w) && ggml_is_contiguous(op) &&
           s->ne[3] == 1 && w->ne[2] == 1 && w->ne[3] == 1 &&
           w->ne[0] == s->ne[1] && w->ne[1] == s->ne[2] && s->ne[2] <= 65535;
}

void ggml_cuda_op_dsa_idx_reduce(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_dsa_idx_reduce_supported(dst));
    const ggml_tensor * s = dst->src[0];
    const ggml_tensor * w = dst->src[1];
    const int64_t n_pool = s->ne[0], n_head = s->ne[1], n_tok = s->ne[2];
    if (n_pool == 0 || n_tok == 0) {
        return;
    }
    const float scale = ggml_get_op_params_f32(dst, 0);
    dim3 grid((unsigned) ((n_pool + 255) / 256), (unsigned) n_tok, 1);
    dsa_idx_reduce_f32_kernel<<<grid, 256, 0, ctx.stream()>>>(
        (const float *) s->data, (const float *) w->data, (float *) dst->data, n_pool, n_head, scale);
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// GGML_OP_DSA_ATTN: fused FlashAttention-style sparse latent attention (GLM-5.3 DSA prefill).
// 1 block of 256 threads (8 warps) per (query t, head group of <= 8 heads), CH = 32 slots per chunk.
// Phase 1: each of the 8 warps scores 4 candidate latent rows using warp-shuffle dot products (zero sh_part).
// Phase 2: 8 warps (1 warp per head) run 32-lane warp-parallel online softmax (max, exp, sum, rescale).
// Phase 3: 256 threads (128 latent float4 x 2 row parities) accumulate weighted latent values.

struct dsa_attn_params {
    const char * qa;
    const char * ckv;
    const char * idx;
    char       * dst;
    int64_t      lora, n_head, n_tok, width, n_cells;
    size_t       qa_nb1, qa_nb2, ck_nb1, ix_nb1, d_nb1, d_nb2;
    float        scale;
};

template <bool CKV_F16>
static __device__ __forceinline__ float4 dsa_load_ckv4(const char * __restrict__ ckv, size_t ck_nb1, int cell, int v) {
    if constexpr (CKV_F16) {
        const half2 * hp = (const half2 *) (ckv + (size_t) cell * ck_nb1) + v * 2;
        const float2 a = __half22float2(hp[0]);
        const float2 b = __half22float2(hp[1]);
        return make_float4(a.x, a.y, b.x, b.y);
    } else {
        return ((const float4 *) (ckv + (size_t) cell * ck_nb1))[v];
    }
}

template <bool CKV_F16>
static __global__ void __launch_bounds__(256) dsa_attn_kernel(const dsa_attn_params p) {
    constexpr int HG      = 8;
    constexpr int CH      = 32;
    constexpr int NV4_MAX = 128;
    constexpr float NEG_INF = -3.0e38f;
    constexpr float NEG_LIM = -1.0e38f;

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int grp    = (int) blockIdx.x;
    const int t      = (int) blockIdx.y;
    const int hbase  = grp * HG;
    const int hcount = min(HG, (int) p.n_head - hbase);
    const int nv4    = (int) (p.lora >> 2);
    if (hcount <= 0 || t >= p.n_tok) {
        return;
    }

    __shared__ float4 sh_q[HG][NV4_MAX];
    __shared__ float  sh_sc[CH][HG];
    __shared__ int    sh_cell[CH];
    __shared__ float  sh_alpha[HG];
    __shared__ float  sh_l[HG];
    __shared__ float  sh_m[HG];
    __shared__ int    sh_any;

    for (int i = tid; i < HG * NV4_MAX; i += 256) {
        const int h = i / NV4_MAX;
        const int v = i % NV4_MAX;
        if (h < hcount && v < nv4) {
            const float4 * qp = (const float4 *) (p.qa + (size_t) (hbase + h) * p.qa_nb1 + (size_t) t * p.qa_nb2);
            sh_q[h][v] = qp[v];
        } else {
            sh_q[h][v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    if (tid < HG) {
        sh_m[tid] = NEG_INF;
        sh_l[tid] = 0.0f;
    }
    __syncthreads();

    const int v3  = tid & (NV4_MAX - 1);
    const int par = tid >> 7;
    float4 acc[HG];
#pragma unroll
    for (int h = 0; h < HG; ++h) {
        acc[h] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const int32_t * ix_row = (const int32_t *) (p.idx + (size_t) t * p.ix_nb1);

    for (int64_t s0 = 0; s0 < p.width; s0 += CH) {
        if (tid == 0) {
            sh_any = 0;
        }
        __syncthreads();
        if (tid < CH) {
            int c = -1;
            if (s0 + tid < p.width) {
                c = ix_row[s0 + tid];
            }
            if (c < 0 || c >= (int) p.n_cells) {
                c = -1;
            } else {
                sh_any = 1;
            }
            sh_cell[tid] = c;
        }
        __syncthreads();
        if (sh_any == 0) {
            continue;
        }

        // Phase 1: each of the 8 warps scores 4 rows (warp*4 .. warp*4 + 3)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int s = warp * 4 + r;
            const int c = sh_cell[s];
            if (c < 0) {
                if (lane < HG) {
                    sh_sc[s][lane] = NEG_INF;
                }
                continue;
            }
            float dot_h[HG];
#pragma unroll
            for (int h = 0; h < HG; ++h) {
                dot_h[h] = 0.0f;
            }
            for (int v = lane; v < nv4; v += 32) {
                const float4 rw = dsa_load_ckv4<CKV_F16>(p.ckv, p.ck_nb1, c, v);
#pragma unroll
                for (int h = 0; h < HG; ++h) {
                    const float4 qv = sh_q[h][v];
                    dot_h[h] = fmaf(rw.x, qv.x, fmaf(rw.y, qv.y, fmaf(rw.z, qv.z, fmaf(rw.w, qv.w, dot_h[h]))));
                }
            }
#pragma unroll
            for (int h = 0; h < HG; ++h) {
                const float sum = warp_reduce_sum(dot_h[h]);
                if (lane == 0) {
                    sh_sc[s][h] = sum * p.scale;
                }
            }
        }
        __syncthreads();

        // Phase 2: 1 warp per head (warp = head 0..7, lane = slot 0..31)
        {
            const int h = warp;
            const float sc = sh_sc[lane][h];
            const float mx = warp_reduce_max(sc);
            const float old_m = sh_m[h];
            const float new_m = fmaxf(old_m, mx);
            const float alpha = (new_m < NEG_LIM) ? 1.0f : __expf(old_m - new_m);
            const float prob  = (sc < NEG_LIM)    ? 0.0f : __expf(sc - new_m);
            const float lsum  = warp_reduce_sum(prob);
            sh_sc[lane][h] = prob;
            if (lane == 0) {
                sh_m[h]     = new_m;
                sh_alpha[h] = alpha;
                sh_l[h]     = fmaf(sh_l[h], alpha, lsum);
            }
        }
        __syncthreads();

        // Phase 3: value accumulation (128 latent float4 x 2 row parities)
        if (v3 < nv4) {
#pragma unroll
            for (int h = 0; h < HG; ++h) {
                const float a = sh_alpha[h];
                acc[h].x *= a;
                acc[h].y *= a;
                acc[h].z *= a;
                acc[h].w *= a;
            }
            for (int sb = 0; sb < CH; sb += 8) {
                float4 rw[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int cs = sh_cell[sb + par + 2 * u];
                    rw[u] = cs >= 0 ? dsa_load_ckv4<CKV_F16>(p.ckv, p.ck_nb1, cs, v3) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int s = sb + par + 2 * u;
#pragma unroll
                    for (int h = 0; h < HG; ++h) {
                        const float pr = sh_sc[s][h];
                        acc[h].x = fmaf(pr, rw[u].x, acc[h].x);
                        acc[h].y = fmaf(pr, rw[u].y, acc[h].y);
                        acc[h].z = fmaf(pr, rw[u].z, acc[h].z);
                        acc[h].w = fmaf(pr, rw[u].w, acc[h].w);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Combine the two row parities through sh_q and normalise
    if (par == 1 && v3 < nv4) {
#pragma unroll
        for (int h = 0; h < HG; ++h) {
            sh_q[h][v3] = acc[h];
        }
    }
    __syncthreads();
    if (par == 0 && v3 < nv4) {
#pragma unroll
        for (int h = 0; h < HG; ++h) {
            if (h < hcount) {
                const float l = sh_l[h];
                const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
                const float4 b = sh_q[h][v3];
                const float4 o = make_float4(
                    (acc[h].x + b.x) * inv_l,
                    (acc[h].y + b.y) * inv_l,
                    (acc[h].z + b.z) * inv_l,
                    (acc[h].w + b.w) * inv_l);
                float4 * dp = (float4 *) (p.dst + (size_t) (hbase + h) * p.d_nb1 + (size_t) t * p.d_nb2);
                dp[v3] = o;
            }
        }
    }
}

bool ggml_cuda_dsa_attn_supported(const ggml_tensor * op) {
    const ggml_tensor * qa  = op->src[0];
    const ggml_tensor * ckv = op->src[1];
    const ggml_tensor * idx = op->src[2];
    if (!(qa && ckv && idx)) {
        return false;
    }
    if (op->type != GGML_TYPE_F32 || qa->type != GGML_TYPE_F32 || idx->type != GGML_TYPE_I32 ||
        (ckv->type != GGML_TYPE_F32 && ckv->type != GGML_TYPE_F16)) {
        return false;
    }
    const size_t ck_align = ckv->type == GGML_TYPE_F16 ? 8 : 16;
    return qa->ne[0] > 0 && qa->ne[0] <= 512 && (qa->ne[0] % 4 == 0) &&
           qa->nb[0] == sizeof(float) && qa->nb[1] % 16 == 0 && qa->nb[2] % 16 == 0 &&
           ckv->nb[0] == ggml_type_size(ckv->type) && ckv->nb[1] % ck_align == 0 &&
           idx->nb[0] == sizeof(int32_t) && idx->nb[1] % sizeof(int32_t) == 0 &&
           op->nb[0] == sizeof(float) && op->nb[1] % 16 == 0 && op->nb[2] % 16 == 0 &&
           qa->ne[2] <= 65535 && ckv->ne[1] <= INT_MAX;
}

void ggml_cuda_op_dsa_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_dsa_attn_supported(dst));
    const ggml_tensor * qa  = dst->src[0];
    const ggml_tensor * ckv = dst->src[1];
    const ggml_tensor * idx = dst->src[2];
    dsa_attn_params p{};
    p.qa      = (const char *) qa->data;
    p.ckv     = (const char *) ckv->data;
    p.idx     = (const char *) idx->data;
    p.dst     = (char *) dst->data;
    p.lora    = qa->ne[0];
    p.n_head  = qa->ne[1];
    p.n_tok   = qa->ne[2];
    p.width   = idx->ne[0];
    p.n_cells = ckv->ne[1];
    p.qa_nb1  = qa->nb[1];
    p.qa_nb2  = qa->nb[2];
    p.ck_nb1  = ckv->nb[1];
    p.ix_nb1  = idx->nb[1];
    p.d_nb1   = dst->nb[1];
    p.d_nb2   = dst->nb[2];
    p.scale   = ggml_get_op_params_f32(dst, 0);
    if (p.n_head == 0 || p.n_tok == 0) {
        return;
    }
    dim3 grid((unsigned) ((p.n_head + 7) / 8), (unsigned) p.n_tok, 1);
    if (ckv->type == GGML_TYPE_F16) {
        dsa_attn_kernel<true><<<grid, 256, 0, ctx.stream()>>>(p);
    } else {
        dsa_attn_kernel<false><<<grid, 256, 0, ctx.stream()>>>(p);
    }
}
