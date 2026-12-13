#include "sketch-topk.cuh"

// Fused sketch top-K kernel.
//
// Computes per-position scores on-the-fly:
//     score(p) = dot(sk[:, p, h_kv, s], sq[:, t, h, s]) + mask[p, t, 0, s]
// and selects the top-K positions per (token, head, stream) work item via
// two-pass radix selection — never materializing the full [n_kv, n_tokens, n_head]
// score tensor. This is what makes 5M-context retrieval attention feasible:
// the materialized intermediate would otherwise be O(320 GB) at n_kv=5M.
//
// One block per (token, head, stream). Block size 256.
//
// Shared memory layout:
//   s_sq[d_sketch]    — query sketch projection for this work item
//   s_count[bsz]      — per-thread count for radix reduction
//   s_select_bits, s_remaining_k — radix selection state
//   s_threshold       — final K-th-largest value (sortable form)
//   s_out_pos, s_ties_kept — output bookkeeping for tie handling
//
// Memory in shared mem: d_sketch * 4 + bsz * 4 + a few scalars. For d_sketch=8
// and bsz=256, that's ~1 KB. Tiny — leaves the 64 KB shmem free for other
// concurrent blocks if any.

// Order-preserving float→uint32 mapping for radix (matches top-k.cu).
static __device__ __forceinline__ unsigned int float_to_sortable(float f) {
    unsigned int u = __float_as_uint(f);
    unsigned int mask = (u >> 31) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

static __device__ __forceinline__ float sortable_to_float(unsigned int u) {
    unsigned int mask = (u >> 31) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(u ^ mask);
}

// Read mask element at byte offset, supporting F16 / F32. Returns 0 when no
// mask was provided (HAS_MASK template flag is false).
template<bool HAS_MASK, bool MASK_IS_F16>
static __device__ __forceinline__ float load_mask(const char * mask_base, int64_t byte_off) {
    if (!HAS_MASK) return 0.0f;
    if (MASK_IS_F16) {
        return __half2float(*reinterpret_cast<const half *>(mask_base + byte_off));
    }
    return *reinterpret_cast<const float *>(mask_base + byte_off);
}

template <int D_SKETCH_T, int BLOCK_SIZE, bool HAS_MASK, bool MASK_IS_F16>
static __global__ void sketch_topk_kernel(
        const float   * __restrict__ sk,
        const float   * __restrict__ sq,
        const char    * __restrict__ mask,   // byte-addressed, may be nullptr if !HAS_MASK
        int32_t       * __restrict__ dst,
        const int64_t d_sketch,
        const int64_t n_kv,
        const int64_t n_tokens,
        const int64_t n_head,
        const int64_t n_head_kv,
        const int64_t n_stream,
        const int     k_top,
        // Element strides for sk (F32)
        const int64_t ssk1, const int64_t ssk2, const int64_t ssk3,
        // Element strides for sq (F32)
        const int64_t ssq1, const int64_t ssq2, const int64_t ssq3,
        // Byte strides for mask (F16/F32)
        const int64_t mb0, const int64_t mb1, const int64_t mb3,
        // Element strides for dst (I32)
        const int64_t sd1, const int64_t sd2, const int64_t sd3) {

    const int64_t Dk = (D_SKETCH_T > 0) ? (int64_t)D_SKETCH_T : d_sketch;
    const int tid = threadIdx.x;

    // Decompose block id → (token, head, stream)
    const int64_t n_tok_head = n_tokens * n_head;
    const int64_t block_id   = blockIdx.x;
    const int64_t is  = block_id / n_tok_head;
    const int64_t rem = block_id - is * n_tok_head;
    const int64_t ih  = rem / n_tokens;
    const int64_t it  = rem - ih * n_tokens;
    const int64_t ih_kv = ih * n_head_kv / n_head;

    // Base pointers for this work item
    const float   * sq_base = sq + it * ssq1 + ih * ssq2 + is * ssq3;
    const float   * sk_base = sk + 0           + ih_kv * ssk2 + is * ssk3;  // sk[:, *, h_kv, s], iterate p along ssk1
    int32_t       * out     = dst + it * sd1 + ih * sd2 + is * sd3;
    const char    * m_base  = HAS_MASK ? (mask + it * mb1 + is * mb3) : nullptr;

    // Shared memory
    extern __shared__ char smem_raw[];
    float * s_sq    = (float *) smem_raw;
    int   * s_count = (int   *)(s_sq + Dk);    // BLOCK_SIZE ints

    __shared__ unsigned int s_select_bits;
    __shared__ int          s_remaining_k;
    __shared__ float        s_threshold;
    __shared__ int          s_out_pos;
    __shared__ int          s_ties_kept;
    __shared__ int          s_total_gt;

    // Phase 0: load sq into shared memory
    for (int64_t d = tid; d < Dk; d += BLOCK_SIZE) {
        s_sq[d] = sq_base[d];
    }
    if (tid == 0) {
        s_select_bits = 0u;
        s_remaining_k = k_top;
    }
    __syncthreads();

    // Helper: compute score for position p (closure-style via lambda)
    // dot(sk[:, p, h_kv, s], s_sq) + mask[p, t, 0, s].
    // Uses element strides; inner contraction is contiguous along d_sketch.
    auto score_at = [&] __device__ (int64_t p) -> float {
        const float * pk = sk_base + p * ssk1;
        float acc = 0.0f;
        if (D_SKETCH_T > 0) {
            #pragma unroll
            for (int d = 0; d < D_SKETCH_T; ++d) acc += pk[d] * s_sq[d];
        } else {
            for (int64_t d = 0; d < Dk; ++d) acc += pk[d] * s_sq[d];
        }
        if (HAS_MASK) {
            acc += load_mask<true, MASK_IS_F16>(m_base, p * mb0);
        }
        return acc;
    };

    // Phase 1: 32-pass radix selection over on-the-fly scores.
    for (int bit = 31; bit >= 0; --bit) {
        const unsigned int bit_mask  = 1u << bit;
        const unsigned int prev_mask = 0xFFFFFFFFu << (bit + 1);

        int count = 0;
        for (int64_t p = tid; p < n_kv; p += BLOCK_SIZE) {
            const float score = score_at(p);
            const unsigned int su = float_to_sortable(score);
            if ((su & prev_mask) == (s_select_bits & prev_mask) && (su & bit_mask)) {
                ++count;
            }
        }
        s_count[tid] = count;
        __syncthreads();

        for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
            if (tid < s) s_count[tid] += s_count[tid + s];
            __syncthreads();
        }
        const int total_with_bit = s_count[0];

        if (tid == 0) {
            if (total_with_bit >= s_remaining_k) {
                s_select_bits |= bit_mask;
            } else {
                s_remaining_k -= total_with_bit;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        s_threshold = sortable_to_float(s_select_bits);
        s_out_pos   = 0;
        s_ties_kept = 0;
        s_total_gt  = 0;
    }
    __syncthreads();

    // Phase 2a: count strictly-greater
    int n_gt = 0;
    for (int64_t p = tid; p < n_kv; p += BLOCK_SIZE) {
        const float score = score_at(p);
        if (score > s_threshold) ++n_gt;
    }
    s_count[tid] = n_gt;
    __syncthreads();
    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (tid < s) s_count[tid] += s_count[tid + s];
        __syncthreads();
    }
    if (tid == 0) s_total_gt = s_count[0];
    __syncthreads();

    const int total_gt      = s_total_gt;
    const int ties_to_keep  = k_top - total_gt;

    // Phase 2b: emit indices for strictly-greater positions
    for (int64_t p = tid; p < n_kv; p += BLOCK_SIZE) {
        const float score = score_at(p);
        if (score > s_threshold) {
            const int pos = atomicAdd(&s_out_pos, 1);
            if (pos < k_top) out[pos] = (int32_t) p;
        }
    }
    __syncthreads();

    // Phase 2c: emit ties at threshold up to ties_to_keep
    if (ties_to_keep > 0) {
        for (int64_t p = tid; p < n_kv; p += BLOCK_SIZE) {
            const float score = score_at(p);
            if (score == s_threshold) {
                const int my_slot = atomicAdd(&s_ties_kept, 1);
                if (my_slot < ties_to_keep) {
                    const int pos = atomicAdd(&s_out_pos, 1);
                    if (pos < k_top) out[pos] = (int32_t) p;
                }
            }
        }
        __syncthreads();
    }

    __syncthreads();
    // Phase 2d: pad remaining slots with -1 sentinel (only triggers when
    // n_kv < k_top, e.g. during graph reservation with empty cache).
    for (int p = s_out_pos + tid; p < k_top; p += BLOCK_SIZE) {
        out[p] = -1;
    }
}

void ggml_cuda_op_sketch_topk(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * sk   = dst->src[0];
    const ggml_tensor * sq   = dst->src[1];
    const ggml_tensor * mask = dst->src[2];   // optional

    GGML_ASSERT(sk->type == GGML_TYPE_F32);
    GGML_ASSERT(sq->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);

    const float   * sk_d  = (const float *) sk->data;
    const float   * sq_d  = (const float *) sq->data;
    int32_t       * dst_d = (int32_t *)     dst->data;

    const char * mask_d      = mask ? (const char *) mask->data : nullptr;
    const bool   has_mask    = (mask_d != nullptr);
    const bool   mask_is_f16 = has_mask && (mask->type == GGML_TYPE_F16);

    const int64_t d_sketch  = sk->ne[0];
    const int64_t n_kv      = sk->ne[1];
    const int64_t n_head_kv = sk->ne[2];
    const int64_t n_tokens  = sq->ne[1];
    const int64_t n_head    = sq->ne[2];
    const int64_t n_stream  = sq->ne[3];
    const int     k_top     = (int) dst->ne[0];

    // Element strides
    const int64_t ssk1 = sk->nb[1] / sizeof(float),  ssk2 = sk->nb[2] / sizeof(float),  ssk3 = sk->nb[3] / sizeof(float);
    const int64_t ssq1 = sq->nb[1] / sizeof(float),  ssq2 = sq->nb[2] / sizeof(float),  ssq3 = sq->nb[3] / sizeof(float);
    const int64_t sd1  = dst->nb[1] / sizeof(int32_t), sd2 = dst->nb[2] / sizeof(int32_t), sd3 = dst->nb[3] / sizeof(int32_t);
    const int64_t mb0  = has_mask ? (int64_t) mask->nb[0] : 0;
    const int64_t mb1  = has_mask ? (int64_t) mask->nb[1] : 0;
    const int64_t mb3  = has_mask ? (int64_t) mask->nb[3] : 0;

    constexpr int BSZ = 256;
    const int64_t total_blocks = n_tokens * n_head * n_stream;

    // Shared memory: s_sq[d_sketch] + s_count[BSZ]
    const size_t shmem = (d_sketch + BSZ) * sizeof(float);
    const size_t max_shmem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;
    GGML_ASSERT(shmem <= max_shmem && "sketch_topk: shared memory request exceeds device limit");

    cudaStream_t stream = ctx.stream();

    // Compile-time specialization for the common d_sketch=8 case (Gemma4),
    // generic otherwise. With d_sketch as a template constant, the inner
    // dot-product loop unrolls completely.
    #define LAUNCH(D_T, HAS_M, M_F16)                                                         \
        sketch_topk_kernel<D_T, BSZ, HAS_M, M_F16><<<total_blocks, BSZ, shmem, stream>>>(     \
            sk_d, sq_d, mask_d, dst_d,                                                        \
            d_sketch, n_kv, n_tokens, n_head, n_head_kv, n_stream, k_top,                     \
            ssk1, ssk2, ssk3, ssq1, ssq2, ssq3, mb0, mb1, mb3, sd1, sd2, sd3)

    const int d_t = (d_sketch == 8 ? 8 : 0);
    if (d_t == 8) {
        if (has_mask) {
            if (mask_is_f16) { LAUNCH(8, true,  true ); }
            else             { LAUNCH(8, true,  false); }
        } else {
            LAUNCH(8, false, false);
        }
    } else {
        if (has_mask) {
            if (mask_is_f16) { LAUNCH(0, true,  true ); }
            else             { LAUNCH(0, true,  false); }
        } else {
            LAUNCH(0, false, false);
        }
    }

    #undef LAUNCH
}
