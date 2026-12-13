#include "mul-mat-id-back-w.cuh"

// dst[:, j, e] = sum over (t, s) with ids[s, t] == e of grad[j, s, t] * b[:, s % ne_b1, t]
//
// Expert-sorted segmented reduction without atomics:
//   1. count kernel      one block per expert counts its (token, slot) pairs,
//   2. offsets kernel    one block turns the counts into segment offsets,
//   3. fill kernel       one block per expert writes its pair indices p = t*n_used + s in ascending order,
//   4. gemm kernel       one block per (k tile, m tile, expert) reduces over that expert's list in order.
// Every output element is owned by one thread and summed in ascending (t, s) order with F32 FMAs, so the result
// is bit-identical across runs and does not depend on scheduling. Unrouted experts have an empty list and
// are written as zeros. No host synchronisation, so the op is CUDA-graph capturable.

#define MMIDBW_THREADS 256
#define MMIDBW_CHUNK   16   // pairs reduced per shared-memory stage

template <typename T> static __device__ __forceinline__ float mmidbw_to_f32(const T v);
template <> __device__ __forceinline__ float mmidbw_to_f32<float>(const float v)            { return v; }
template <> __device__ __forceinline__ float mmidbw_to_f32<half>(const half v)              { return __half2float(v); }
template <> __device__ __forceinline__ float mmidbw_to_f32<nv_bfloat16>(const nv_bfloat16 v) { return __bfloat162float(v); }

static __device__ __forceinline__ int32_t mmidbw_load_id(const char * ids, const int64_t nb0, const int64_t nb1,
        const int64_t p, const int64_t n_used) {
    return *(const int32_t *) (ids + (p % n_used)*nb0 + (p / n_used)*nb1);
}

static __global__ void mmidbw_count(const char * ids, int32_t * counts, const int64_t nb0, const int64_t nb1,
        const int64_t n_pairs, const int64_t n_used) {
    const int e = blockIdx.x;
    int n = 0;
    for (int64_t p = threadIdx.x; p < n_pairs; p += blockDim.x) {
        n += (mmidbw_load_id(ids, nb0, nb1, p, n_used) == e);
    }
    __shared__ int red[MMIDBW_THREADS];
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

// counts[0..n_experts) -> offsets[0..n_experts], single thread (n_experts is small)
static __global__ void mmidbw_offsets(const int32_t * counts, int32_t * offsets, const int32_t n_experts) {
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int e = 0; e < n_experts; ++e) {
            offsets[e] = acc;
            acc += counts[e];
        }
        offsets[n_experts] = acc;
    }
}

static __global__ void mmidbw_fill(const char * ids, const int32_t * offsets, int32_t * list, const int64_t nb0, const int64_t nb1,
        const int64_t n_pairs, const int64_t n_used) {
    const int e = blockIdx.x;
    __shared__ int scan[MMIDBW_THREADS];
    int base = offsets[e];
    for (int64_t p0 = 0; p0 < n_pairs; p0 += blockDim.x) {
        const int64_t p = p0 + threadIdx.x;
        const int flag = p < n_pairs && mmidbw_load_id(ids, nb0, nb1, p, n_used) == e;
        // inclusive Hillis-Steele scan of the flags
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

// Output tile TK x TM of one expert per block; every thread owns an (TK/16) x (TM/16) register tile made of 4-wide groups (RK/4 groups along k, RM/4 along m),
// so the inner loop reads each operand with float4 shared-memory loads and issues RK*RM FMAs per (RK + RM)/4 loads. The pair offsets of a chunk are
// resolved once per chunk (one 64-bit offset per pair and operand) instead of once per element, and the next chunk's global loads are issued before the FMAs of the
// current one (register prefetch, two shared-memory stages). The reduction order per output element is unchanged: ascending pair index, one FMA each.
template <typename TB, typename TG, int TK, int TM>
static __global__ void __launch_bounds__(MMIDBW_THREADS) mmidbw_gemm(
        const char * __restrict__ b, const char * __restrict__ g, const int32_t * __restrict__ offsets,
        const int32_t * __restrict__ list, float * __restrict__ dst,
        const int64_t k, const int64_t m, const int64_t n_used, const int64_t n_b_used,
        const int64_t nb_b1, const int64_t nb_b2, const int64_t nb_g1, const int64_t nb_g2) {
    constexpr int RK = TK/16;
    constexpr int RM = TM/16;
    constexpr int NB = (MMIDBW_CHUNK*TK)/MMIDBW_THREADS;   // operand elements each thread loads per chunk
    constexpr int NG = (MMIDBW_CHUNK*TM)/MMIDBW_THREADS;
    static_assert(NB >= 1 && NG >= 1, "chunk too small for the thread count");

    const int e  = blockIdx.z;
    const int k0 = blockIdx.x*TK;
    const int m0 = blockIdx.y*TM;
    const int tx = threadIdx.x % 16;
    const int ty = threadIdx.x / 16;

    __shared__ __align__(16) float Bs[2][MMIDBW_CHUNK][TK];
    __shared__ __align__(16) float Gs[2][MMIDBW_CHUNK][TM];
    __shared__ int64_t boff[2][MMIDBW_CHUNK];   // byte offset of the b row / grad row of each pair of the chunk, -1 past the end
    __shared__ int64_t goff[2][MMIDBW_CHUNK];

    float acc[RM][RK] = {};

    const int begin = offsets[e];
    const int end   = offsets[e + 1];

    float pb[NB], pg[NG];   // prefetched operand elements

    // resolve the pair offsets of chunk starting at c0 into stage st (threads 0 .. CHUNK-1)
    auto resolve = [&](int c0, int st) {
        if (threadIdx.x < MMIDBW_CHUNK) {
            const int i = threadIdx.x;
            int64_t bo = -1, go = -1;
            if (c0 + i < end) {
                const int64_t p = list[c0 + i];
                const int64_t t = p / n_used;
                const int64_t s = p % n_used;
                bo = (s % n_b_used)*nb_b1 + t*nb_b2;
                go = s*nb_g1 + t*nb_g2;
            }
            boff[st][i] = bo;
            goff[st][i] = go;
        }
    };
    // global -> registers for the chunk of stage st
    auto fetch = [&](int st) {
#pragma unroll
        for (int n = 0; n < NB; ++n) {
            const int q = threadIdx.x + n*MMIDBW_THREADS;
            const int i = q / TK, c = q % TK;
            const int64_t o = boff[st][i];
            pb[n] = (o >= 0 && k0 + c < k) ? mmidbw_to_f32(((const TB *) (b + o))[k0 + c]) : 0.0f;
        }
#pragma unroll
        for (int n = 0; n < NG; ++n) {
            const int q = threadIdx.x + n*MMIDBW_THREADS;
            const int i = q / TM, c = q % TM;
            const int64_t o = goff[st][i];
            pg[n] = (o >= 0 && m0 + c < m) ? mmidbw_to_f32(((const TG *) (g + o))[m0 + c]) : 0.0f;
        }
    };
    // registers -> shared memory stage st
    auto stash = [&](int st) {
#pragma unroll
        for (int n = 0; n < NB; ++n) {
            const int q = threadIdx.x + n*MMIDBW_THREADS;
            Bs[st][q / TK][q % TK] = pb[n];
        }
#pragma unroll
        for (int n = 0; n < NG; ++n) {
            const int q = threadIdx.x + n*MMIDBW_THREADS;
            Gs[st][q / TM][q % TM] = pg[n];
        }
    };

    int st = 0;
    if (begin < end) {
        resolve(begin, 0);
        __syncthreads();
        fetch(0);
        stash(0);
        __syncthreads();
    }
    for (int c0 = begin; c0 < end; c0 += MMIDBW_CHUNK) {
        const int nc  = min(MMIDBW_CHUNK, end - c0);
        const int nxt = c0 + MMIDBW_CHUNK;
        const bool more = nxt < end;
        if (more) {
            resolve(nxt, st ^ 1);   // the stage read two chunks ago is free: its readers passed the barrier at the end of the previous iteration
            __syncthreads();
            fetch(st ^ 1);          // loads in flight while the FMAs below run
        }
        for (int i = 0; i < nc; ++i) {
            float bv[RK], gv[RM];
#pragma unroll
            for (int q = 0; q < RK/4; ++q) {
                const float4 v = *(const float4 *) &Bs[st][i][q*64 + tx*4];
                bv[4*q] = v.x; bv[4*q + 1] = v.y; bv[4*q + 2] = v.z; bv[4*q + 3] = v.w;
            }
#pragma unroll
            for (int q = 0; q < RM/4; ++q) {
                const float4 v = *(const float4 *) &Gs[st][i][q*64 + ty*4];
                gv[4*q] = v.x; gv[4*q + 1] = v.y; gv[4*q + 2] = v.z; gv[4*q + 3] = v.w;
            }
#pragma unroll
            for (int cc = 0; cc < RM; ++cc) {
#pragma unroll
                for (int r = 0; r < RK; ++r) {
                    acc[cc][r] = fmaf(bv[r], gv[cc], acc[cc][r]);
                }
            }
        }
        if (more) {
            stash(st ^ 1);
        }
        __syncthreads();
        st ^= 1;
    }

    const bool vec_ok = (k % 4) == 0;
#pragma unroll
    for (int cc = 0; cc < RM; ++cc) {
        const int64_t j = m0 + (cc/4)*64 + ty*4 + (cc%4);
        if (j >= m) {
            continue;
        }
        float * row = dst + (int64_t) e*k*m + j*k;
#pragma unroll
        for (int q = 0; q < RK/4; ++q) {
            const int64_t kk = k0 + q*64 + tx*4;
            if (vec_ok && kk + 3 < k) {
                *(float4 *) (row + kk) = make_float4(acc[cc][4*q], acc[cc][4*q + 1], acc[cc][4*q + 2], acc[cc][4*q + 3]);
            } else {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if (kk + r < k) {
                        row[kk + r] = acc[cc][4*q + r];
                    }
                }
            }
        }
    }
}

// 128 x 128 tiles need enough rows and columns to be worth their register footprint; narrow outputs use the 64 x 64 tile
template <typename TB, typename TG>
static void mmidbw_launch(const ggml_tensor * b, const ggml_tensor * grad, const int32_t * offsets, const int32_t * list,
        ggml_tensor * dst, cudaStream_t stream) {
    const int64_t k = b->ne[0], m = grad->ne[0], n_exp = dst->ne[2];
    GGML_ASSERT(n_exp <= 65535);
    const bool big = k >= 96 && m >= 96 && getenv("GGML_CUDA_MMIDBW_SMALL_TILE") == nullptr;
    const dim3 grid((k + (big ? 128 : 64) - 1)/(big ? 128 : 64), (m + (big ? 128 : 64) - 1)/(big ? 128 : 64), n_exp);
    if (big) {
        mmidbw_gemm<TB, TG, 128, 128><<<grid, MMIDBW_THREADS, 0, stream>>>(
            (const char *) b->data, (const char *) grad->data, offsets, list, (float *) dst->data,
            k, m, grad->ne[1], b->ne[1], b->nb[1], b->nb[2], grad->nb[1], grad->nb[2]);
    } else {
        mmidbw_gemm<TB, TG, 64, 64><<<grid, MMIDBW_THREADS, 0, stream>>>(
            (const char *) b->data, (const char *) grad->data, offsets, list, (float *) dst->data,
            k, m, grad->ne[1], b->ne[1], b->nb[1], b->nb[2], grad->nb[1], grad->nb[2]);
    }
}

template <typename TB>
static void mmidbw_launch_g(const ggml_tensor * b, const ggml_tensor * grad, const int32_t * offsets, const int32_t * list,
        ggml_tensor * dst, cudaStream_t stream) {
    switch (grad->type) {
        case GGML_TYPE_F32:  mmidbw_launch<TB, float>(b, grad, offsets, list, dst, stream); break;
        case GGML_TYPE_F16:  mmidbw_launch<TB, half>(b, grad, offsets, list, dst, stream); break;
        case GGML_TYPE_BF16: mmidbw_launch<TB, nv_bfloat16>(b, grad, offsets, list, dst, stream); break;
        default: GGML_ABORT("unsupported grad type");
    }
}

static bool mmidbw_type_ok(ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16;
}

bool ggml_cuda_mul_mat_id_back_w_supported(const ggml_tensor * dst) {
    const ggml_tensor * b    = dst->src[0];
    const ggml_tensor * grad = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    return dst->type == GGML_TYPE_F32 && mmidbw_type_ok(b->type) && mmidbw_type_ok(grad->type) && ids->type == GGML_TYPE_I32
        && b->nb[0] == ggml_type_size(b->type) && grad->nb[0] == ggml_type_size(grad->type)
        && ggml_is_contiguous(dst) && dst->ne[2] <= 65535;
}

void ggml_cuda_mul_mat_id_back_w(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * b    = dst->src[0]; // [k, n_b_used, n_tokens]
    const ggml_tensor * grad = dst->src[1]; // [m, n_used, n_tokens]
    const ggml_tensor * ids  = dst->src[2]; // [n_used, n_tokens]

    GGML_ASSERT(ggml_cuda_mul_mat_id_back_w_supported(dst));

    const int64_t n_exp   = dst->ne[2];
    const int64_t n_used  = ids->ne[0];
    const int64_t n_pairs = n_used*ids->ne[1];
    GGML_ASSERT(n_pairs < (1ll << 31));

    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<int32_t> counts(ctx.pool(), n_exp);
    ggml_cuda_pool_alloc<int32_t> offsets(ctx.pool(), n_exp + 1);
    ggml_cuda_pool_alloc<int32_t> list(ctx.pool(), n_pairs);

    mmidbw_count<<<n_exp, MMIDBW_THREADS, 0, stream>>>((const char *) ids->data, counts.ptr, ids->nb[0], ids->nb[1],
        n_pairs, n_used);
    mmidbw_offsets<<<1, 32, 0, stream>>>(counts.ptr, offsets.ptr, (int32_t) n_exp);
    mmidbw_fill<<<n_exp, MMIDBW_THREADS, 0, stream>>>((const char *) ids->data, offsets.ptr, list.ptr, ids->nb[0], ids->nb[1],
        n_pairs, n_used);

    switch (b->type) {
        case GGML_TYPE_F32:  mmidbw_launch_g<float>(b, grad, offsets.ptr, list.ptr, dst, stream); break;
        case GGML_TYPE_F16:  mmidbw_launch_g<half>(b, grad, offsets.ptr, list.ptr, dst, stream); break;
        case GGML_TYPE_BF16: mmidbw_launch_g<nv_bfloat16>(b, grad, offsets.ptr, list.ptr, dst, stream); break;
        default: GGML_ABORT("unsupported b type");
    }
    CUDA_CHECK(cudaGetLastError());
}
