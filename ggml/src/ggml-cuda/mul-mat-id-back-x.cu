#include "mul-mat-id-back-x.cuh"
#include "common-float.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "mmid.cuh"

// dst[:, r, t] = sum over slots s of token t with s % n_b_used == r of  sum_j grad[j, s, t] * W[ids[s, t]][j, :]
//
// W is the frozen quantized expert stack [k, m, n_experts]. It is never converted as a whole: a block dequantises a
// [16 rows x 64 columns] tile of one expert into shared memory, straight from the quantized blocks, and multiplies it
// with the grad columns of the (token, slot) pairs routed to that expert.
//
//   1. count / offsets / fill   build, per expert, the ascending list of its pairs p = t*n_used + s (no atomics),
//   2. gemm                     one block per (k tile, pair tile, expert); pair p's F32 column is written to pair_out,
//   3. reduce (broadcast only)  dst[:, r, t] = sum over s = r, r + n_b_used, ... in ascending s.
//
// Every output element is accumulated by one thread in ascending row order (j) with F32 FMAs and, for the broadcast, in
// ascending slot order, so the result is bit-identical across runs. No host synchronisation (CUDA-graph capturable).
// When n_b_used == n_used the pair layout equals the dst layout and the gemm writes dst directly (no temporary).
// A negative id is a skipped pair (the expert-parallel sort-and-compact layout): no gradient, its dst column is exactly zero. Precondition otherwise: every id is in [0, n_experts).

#define MMIDBX_THREADS 256
#define MMIDBX_TILE    64   // output tile edge (k columns and pairs)
#define MMIDBX_CHUNK   16   // rows of W reduced per shared-memory stage

template <typename T> static __device__ __forceinline__ float mmidbx_to_f32(const T v);
template <> __device__ __forceinline__ float mmidbx_to_f32<float>(const float v)             { return v; }
template <> __device__ __forceinline__ float mmidbx_to_f32<half>(const half v)               { return __half2float(v); }
template <> __device__ __forceinline__ float mmidbx_to_f32<nv_bfloat16>(const nv_bfloat16 v) { return __bfloat162float(v); }

// one element of a quantized row: row points at the row's first block, c is the column in [0, k)
template <ggml_type T> static __device__ __forceinline__ float mmidbx_deq(const char * row, const int64_t c);

template <> __device__ __forceinline__ float mmidbx_deq<GGML_TYPE_Q8_0>(const char * row, const int64_t c) {
    const block_q8_0 * b = (const block_q8_0 *) row + c / QK8_0;
    return (float) b->d * (float) b->qs[c % QK8_0];
}

template <> __device__ __forceinline__ float mmidbx_deq<GGML_TYPE_MXFP4>(const char * row, const int64_t c) {
    const block_mxfp4 * b = (const block_mxfp4 *) row + c / QK_MXFP4;
    const int o = c % QK_MXFP4;
    const uint8_t q = b->qs[o % 16];
    return ggml_cuda_e8m0_to_fp32(b->e) * kvalues_mxfp4[o < 16 ? (q & 0xf) : (q >> 4)] * 0.5f;
}

static __device__ __forceinline__ void mmidbx_scale_min_k4(const int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63; m = q[j + 4] & 63;
    } else {
        d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
    }
}

template <> __device__ __forceinline__ float mmidbx_deq<GGML_TYPE_Q2_K>(const char * row, const int64_t c) {
    const block_q2_K * b = (const block_q2_K *) row + c / QK_K;
    const int e     = c % QK_K;
    const int n     = e >> 7;
    const int r     = e & 127;
    const int j     = r >> 5;
    const int l     = r & 31;
    const uint8_t sc = b->scales[e >> 4];
    const float dall = __low2half(b->dm);
    const float dmin = __high2half(b->dm);
    const int q = (b->qs[32 * n + l] >> (2 * j)) & 3;
    return dall * (sc & 0xF) * q - dmin * (sc >> 4);
}

template <> __device__ __forceinline__ float mmidbx_deq<GGML_TYPE_Q3_K>(const char * row, const int64_t c) {
    const block_q3_K * b = (const block_q3_K *) row + c / QK_K;
    const int e     = c % QK_K;
    const int n     = e >> 7;
    const int r     = e & 127;
    const int j     = r >> 5;
    const int l     = r & 31;
    const int is    = e >> 4;
    const int lo4   = (b->scales[is & 7] >> ((is & 8) ? 4 : 0)) & 0xF;
    const int hi2   = (b->scales[8 + (is & 3)] >> ((is >> 2) * 2)) & 3;
    const int sc    = (lo4 | (hi2 << 4)) - 32;
    const int ql    = (b->qs[32 * n + l] >> (2 * j)) & 3;
    const int hm    = (b->hmask[l] >> (e >> 5)) & 1;
    const int q     = ql - (hm ? 0 : 4);
    return (float) b->d * sc * q;
}

template <> __device__ __forceinline__ float mmidbx_deq<GGML_TYPE_Q4_K>(const char * row, const int64_t c) {
    const block_q4_K * b = (const block_q4_K *) row + c / QK_K;
    const int e  = c % QK_K;
    const int il = e / 64;            // 64 values share one pair of (scale, min) per 32
    const int o  = e % 64;
    uint8_t sc, mn;
    mmidbx_scale_min_k4(2*il + (o >= 32), b->scales, sc, mn);
    const float dall = __low2half(b->dm);
    const float dmin = __high2half(b->dm);
    const uint8_t q = b->qs[32*il + (o % 32)];
    return dall * sc * (o < 32 ? (q & 0xF) : (q >> 4)) - dmin * mn;
}

template <> __device__ __forceinline__ float mmidbx_deq<GGML_TYPE_Q6_K>(const char * row, const int64_t c) {
    const block_q6_K * b = (const block_q6_K *) row + c / QK_K;
    const int e    = c % QK_K;
    const int ip   = e / 128;
    const int r    = e % 128;
    const int quad = r / 32;
    const int il   = r % 32;
    const uint8_t ql = b->ql[64*ip + il + 32*(quad & 1)];
    const uint8_t qh = b->qh[32*ip + il];
    const int q = (int8_t) (((quad >> 1) ? (ql >> 4) : (ql & 0xF)) | (((qh >> (2*quad)) & 3) << 4)) - 32;
    return (float) b->d * b->scales[8*ip + il/16 + 2*quad] * q;
}

static __device__ __forceinline__ int32_t mmidbx_load_id(const char * ids, const int64_t nb0, const int64_t nb1,
        const int64_t p, const int64_t n_used) {
    return *(const int32_t *) (ids + (p % n_used)*nb0 + (p / n_used)*nb1);
}

static __global__ void mmidbx_count(const char * ids, int32_t * counts, const int64_t nb0, const int64_t nb1,
        const int64_t n_pairs, const int64_t n_used) {
    const int e = blockIdx.x;
    int n = 0;
    for (int64_t p = threadIdx.x; p < n_pairs; p += blockDim.x) {
        n += (mmidbx_load_id(ids, nb0, nb1, p, n_used) == e);
    }
    __shared__ int red[MMIDBX_THREADS];
    red[threadIdx.x] = n;
    __syncthreads();
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            red[threadIdx.x] += red[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        counts[e] = red[0];
    }
}

static __global__ void mmidbx_offsets(const int32_t * counts, int32_t * offsets, const int32_t n_experts) {
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int e = 0; e < n_experts; ++e) {
            offsets[e] = acc;
            acc += counts[e];
        }
        offsets[n_experts] = acc;
    }
}

static __global__ void mmidbx_fill(const char * ids, const int32_t * offsets, int32_t * list, const int64_t nb0, const int64_t nb1,
        const int64_t n_pairs, const int64_t n_used) {
    const int e = blockIdx.x;
    __shared__ int scan[MMIDBX_THREADS];
    int base = offsets[e];
    for (int64_t p0 = 0; p0 < n_pairs; p0 += blockDim.x) {
        const int64_t p = p0 + threadIdx.x;
        const int flag = p < n_pairs && mmidbx_load_id(ids, nb0, nb1, p, n_used) == e;
        scan[threadIdx.x] = flag;
        __syncthreads();
        for (int off = 1; off < blockDim.x; off <<= 1) {
            const int add = threadIdx.x >= off ? scan[threadIdx.x - off] : 0;
            __syncthreads();
            scan[threadIdx.x] += add;
            __syncthreads();
        }
        if (flag) {
            list[base + scan[threadIdx.x] - 1] = (int32_t) p;
        }
        base += scan[blockDim.x - 1];
        __syncthreads();
    }
}

template <ggml_type TW, typename TG>
static __global__ void __launch_bounds__(MMIDBX_THREADS) mmidbx_gemm(
        const char * __restrict__ w, const char * __restrict__ g, const int32_t * __restrict__ offsets,
        const int32_t * __restrict__ list, float * __restrict__ pair_out,
        const int64_t k, const int64_t m, const int64_t n_used,
        const int64_t nb_w1, const int64_t nb_w2, const int64_t nb_g1, const int64_t nb_g2) {
    const int e  = blockIdx.z;
    const int begin = offsets[e];
    const int end   = offsets[e + 1];
    const int p0 = begin + blockIdx.y*MMIDBX_TILE;
    if (p0 >= end) {
        return;
    }
    const int np = min(MMIDBX_TILE, end - p0);
    const int k0 = blockIdx.x*MMIDBX_TILE;
    const int tx = threadIdx.x % 16;   // k columns tx + 16*r
    const int ty = threadIdx.x / 16;   // pairs   ty + 16*cc

    __shared__ float Ws[MMIDBX_CHUNK][MMIDBX_TILE];  // [row j][k column]
    __shared__ float Gs[MMIDBX_CHUNK][MMIDBX_TILE];  // [row j][pair]
    __shared__ int   pl[MMIDBX_TILE];

    if (threadIdx.x < MMIDBX_TILE) {
        pl[threadIdx.x] = threadIdx.x < np ? list[p0 + threadIdx.x] : -1;
    }
    __syncthreads();

    float acc[4][4] = {};   // [pair][k column]
    const char * wexp = w + (int64_t) e*nb_w2;

    for (int64_t j0 = 0; j0 < m; j0 += MMIDBX_CHUNK) {
        const int nj = (int) min((int64_t) MMIDBX_CHUNK, m - j0);
        // W tile: row j0 + i, columns k0 .. k0 + 63, dequantised from the quantized blocks
        for (int q = threadIdx.x; q < MMIDBX_CHUNK*MMIDBX_TILE; q += MMIDBX_THREADS) {
            const int i = q / MMIDBX_TILE;
            const int c = q % MMIDBX_TILE;
            float v = 0.0f;
            if (i < nj && k0 + c < k) {
                v = mmidbx_deq<TW>(wexp + (j0 + i)*nb_w1, k0 + c);
            }
            Ws[i][c] = v;
        }
        // grad tile: rows j0 .. j0 + 15 of the grad column of each pair (consecutive threads read consecutive rows)
        for (int q = threadIdx.x; q < MMIDBX_CHUNK*MMIDBX_TILE; q += MMIDBX_THREADS) {
            const int c = q / MMIDBX_CHUNK;
            const int i = q % MMIDBX_CHUNK;
            float v = 0.0f;
            if (i < nj && pl[c] >= 0) {
                const int64_t p = pl[c];
                v = mmidbx_to_f32(((const TG *) (g + (p % n_used)*nb_g1 + (p / n_used)*nb_g2))[j0 + i]);
            }
            Gs[i][c] = v;
        }
        __syncthreads();
        for (int i = 0; i < nj; ++i) {
            float wv[4], gv[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) { wv[r] = Ws[i][tx + 16*r]; }
#pragma unroll
            for (int cc = 0; cc < 4; ++cc) { gv[cc] = Gs[i][ty + 16*cc]; }
#pragma unroll
            for (int cc = 0; cc < 4; ++cc) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    acc[cc][r] = fmaf(wv[r], gv[cc], acc[cc][r]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
        const int c = ty + 16*cc;
        if (c >= np) {
            continue;
        }
        const int64_t p = pl[c];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int64_t kk = k0 + tx + 16*r;
            if (kk < k) {
                pair_out[p*k + kk] = acc[cc][r];
            }
        }
    }
}

// dst[kk, r, t] = sum over s = r, r + n_b_used, ... < n_used of pair_out[(t*n_used + s)*k + kk]
static __global__ void mmidbx_reduce(const float * __restrict__ pair_out, float * __restrict__ dst,
        const int64_t k, const int64_t n_used, const int64_t n_b_used, const int64_t n_tok) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= k*n_b_used*n_tok) {
        return;
    }
    const int64_t kk = i % k;
    const int64_t r  = (i / k) % n_b_used;
    const int64_t t  = i / (k*n_b_used);
    float acc = 0.0f;
    for (int64_t s = r; s < n_used; s += n_b_used) {
        acc += pair_out[(t*n_used + s)*k + kk];
    }
    dst[i] = acc;
}

template <ggml_type TW, typename TG>
static void mmidbx_launch(const ggml_tensor * w, const ggml_tensor * grad, const int32_t * offsets, const int32_t * list,
        float * pair_out, const int64_t n_pairs, cudaStream_t stream) {
    const int64_t k = w->ne[0], m = w->ne[1], n_exp = w->ne[2];
    const dim3 grid((k + MMIDBX_TILE - 1)/MMIDBX_TILE, (n_pairs + MMIDBX_TILE - 1)/MMIDBX_TILE, n_exp);
    mmidbx_gemm<TW, TG><<<grid, MMIDBX_THREADS, 0, stream>>>(
        (const char *) w->data, (const char *) grad->data, offsets, list, pair_out,
        k, m, grad->ne[1], w->nb[1], w->nb[2], grad->nb[1], grad->nb[2]);
}

template <ggml_type TW>
static void mmidbx_launch_g(const ggml_tensor * w, const ggml_tensor * grad, const int32_t * offsets, const int32_t * list,
        float * pair_out, const int64_t n_pairs, cudaStream_t stream) {
    switch (grad->type) {
        case GGML_TYPE_F32:  mmidbx_launch<TW, float>(w, grad, offsets, list, pair_out, n_pairs, stream); break;
        case GGML_TYPE_F16:  mmidbx_launch<TW, half>(w, grad, offsets, list, pair_out, n_pairs, stream); break;
        case GGML_TYPE_BF16: mmidbx_launch<TW, nv_bfloat16>(w, grad, offsets, list, pair_out, n_pairs, stream); break;
        default: GGML_ABORT("unsupported grad type");
    }
}

bool ggml_cuda_mul_mat_id_back_x_supported(const ggml_tensor * dst) {
    const ggml_tensor * w    = dst->src[0];
    const ggml_tensor * grad = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    return dst->type == GGML_TYPE_F32 && ggml_mul_mat_id_back_x_supported_type(w->type) && ids->type == GGML_TYPE_I32
        && (grad->type == GGML_TYPE_F32 || grad->type == GGML_TYPE_F16 || grad->type == GGML_TYPE_BF16)
        && w->ne[3] == 1 && w->nb[0] == ggml_type_size(w->type) && w->ne[0] % ggml_blck_size(w->type) == 0
        && grad->nb[0] == ggml_type_size(grad->type) && ggml_is_contiguous(dst) && w->ne[2] <= 65535;
}

void ggml_cuda_mul_mat_id_back_x(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w    = dst->src[0]; // [k, m, n_experts] quantized
    const ggml_tensor * grad = dst->src[1]; // [m, n_used, n_tokens]
    const ggml_tensor * ids  = dst->src[2]; // [n_used, n_tokens]

    GGML_ASSERT(ggml_cuda_mul_mat_id_back_x_supported(dst));

    const int64_t k        = w->ne[0];
    const int64_t n_exp    = w->ne[2];
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tok    = ids->ne[1];
    const int64_t n_b_used = dst->ne[1];
    const int64_t n_pairs  = n_used*n_tok;
    GGML_ASSERT(n_pairs < (1ll << 31) && n_used % n_b_used == 0);

    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<int32_t> counts(ctx.pool(), n_exp);
    ggml_cuda_pool_alloc<int32_t> offsets(ctx.pool(), n_exp + 1);
    ggml_cuda_pool_alloc<int32_t> list(ctx.pool(), n_pairs);
    // with a broadcast the per-pair columns need a temporary (activation sized: [k, n_pairs]); otherwise they are dst itself
    ggml_cuda_pool_alloc<float> tmp(ctx.pool());
    float * pair_out = (float *) dst->data;
    if (n_b_used != n_used) {
        tmp.alloc(k*n_pairs);
        pair_out = tmp.ptr;
    }

    mmidbx_count<<<n_exp, MMIDBX_THREADS, 0, stream>>>((const char *) ids->data, counts.ptr, ids->nb[0], ids->nb[1],
        n_pairs, n_used);
    mmidbx_offsets<<<1, 32, 0, stream>>>(counts.ptr, offsets.ptr, (int32_t) n_exp);
    mmidbx_fill<<<n_exp, MMIDBX_THREADS, 0, stream>>>((const char *) ids->data, offsets.ptr, list.ptr, ids->nb[0], ids->nb[1],
        n_pairs, n_used);

    // a negative id is a skipped pair: no gemm column is written for it, so its column of pair_out (hence of dst) is zeroed here
    ggml_cuda_mmid_zero_skipped((const char *) ids->data, ids->nb[0], ids->nb[1], n_used, n_pairs,
        (char *) pair_out, k*sizeof(float), n_used*k*sizeof(float), k, stream);

    switch (w->type) {
        case GGML_TYPE_Q8_0:  mmidbx_launch_g<GGML_TYPE_Q8_0>(w, grad, offsets.ptr, list.ptr, pair_out, n_pairs, stream); break;
        case GGML_TYPE_MXFP4: mmidbx_launch_g<GGML_TYPE_MXFP4>(w, grad, offsets.ptr, list.ptr, pair_out, n_pairs, stream); break;
        case GGML_TYPE_Q2_K:  mmidbx_launch_g<GGML_TYPE_Q2_K>(w, grad, offsets.ptr, list.ptr, pair_out, n_pairs, stream); break;
        case GGML_TYPE_Q3_K:  mmidbx_launch_g<GGML_TYPE_Q3_K>(w, grad, offsets.ptr, list.ptr, pair_out, n_pairs, stream); break;
        case GGML_TYPE_Q4_K:  mmidbx_launch_g<GGML_TYPE_Q4_K>(w, grad, offsets.ptr, list.ptr, pair_out, n_pairs, stream); break;
        case GGML_TYPE_Q6_K:  mmidbx_launch_g<GGML_TYPE_Q6_K>(w, grad, offsets.ptr, list.ptr, pair_out, n_pairs, stream); break;
        default: GGML_ABORT("unsupported expert type");
    }
    if (n_b_used != n_used) {
        const int64_t n = k*n_b_used*n_tok;
        mmidbx_reduce<<<(n + 255)/256, 256, 0, stream>>>(pair_out, (float *) dst->data, k, n_used, n_b_used, n_tok);
    }
    CUDA_CHECK(cudaGetLastError());
}
