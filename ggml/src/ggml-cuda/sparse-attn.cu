#include "sparse-attn.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"

// ---------------------------------------------------------------------------
// KV element access policies. Each KV_T provides:
//   - row_dot(pk, s_q, Dk): dot product of one K row with the in-shmem Q
//   - row_at(pv, d):        single element at logical index d of one V row
//   - row_stride_unit:      sizeof(KV_T) — used to convert byte→element strides
// For float/half the row is element-addressed; for block_q4_0 the row is a
// sequence of 18-byte blocks of 32 quantized elements.
// ---------------------------------------------------------------------------

template <typename KV_T>
struct kv_ops;

template <>
struct kv_ops<float> {
    static __device__ __forceinline__ float row_dot(
            const float * __restrict__ pk, const float * __restrict__ s_q, int64_t Dk) {
        float dot = 0.0f;
        for (int64_t d = 0; d < Dk; d += 4) {
            dot += s_q[d + 0] * pk[d + 0]
                 + s_q[d + 1] * pk[d + 1]
                 + s_q[d + 2] * pk[d + 2]
                 + s_q[d + 3] * pk[d + 3];
        }
        return dot;
    }

    static __device__ __forceinline__ float row_at(
            const float * __restrict__ pv, int64_t d) {
        return pv[d];
    }
};

template <>
struct kv_ops<half> {
    static __device__ __forceinline__ float row_dot(
            const half * __restrict__ pk, const float * __restrict__ s_q, int64_t Dk) {
        float dot = 0.0f;
        for (int64_t d = 0; d < Dk; d += 4) {
            dot += s_q[d + 0] * __half2float(pk[d + 0])
                 + s_q[d + 1] * __half2float(pk[d + 1])
                 + s_q[d + 2] * __half2float(pk[d + 2])
                 + s_q[d + 3] * __half2float(pk[d + 3]);
        }
        return dot;
    }

    static __device__ __forceinline__ float row_at(
            const half * __restrict__ pv, int64_t d) {
        return __half2float(pv[d]);
    }
};

template <>
struct kv_ops<block_q4_0> {
    // K row is `Dk / QK4_0` blocks. For each block dequantize 16 nibble pairs
    // and accumulate against s_q. Q4_0: q ∈ [0,15], dequant = (q - 8) * scale,
    // with element layout [lo_0, lo_1, ..., lo_15, hi_0, hi_1, ..., hi_15].
    static __device__ __forceinline__ float row_dot(
            const block_q4_0 * __restrict__ pk, const float * __restrict__ s_q, int64_t Dk) {
        float dot = 0.0f;
        const int64_t nb = Dk / QK4_0;
        for (int64_t b = 0; b < nb; ++b) {
            const float scale = __half2float(pk[b].d);
            const float * sq_blk = s_q + b * QK4_0;
            float partial = 0.0f;
            #pragma unroll
            for (int iqs = 0; iqs < QK4_0 / 2; ++iqs) {
                const int vui = pk[b].qs[iqs];
                const float v_lo = (float)((vui & 0xF) - 8);
                const float v_hi = (float)((vui >> 4)  - 8);
                partial += sq_blk[iqs]      * v_lo;
                partial += sq_blk[iqs + 16] * v_hi;
            }
            dot += partial * scale;
        }
        return dot;
    }

    // Single element extract: block d/32, position d%32 (lo if <16, else hi).
    static __device__ __forceinline__ float row_at(
            const block_q4_0 * __restrict__ pv, int64_t d) {
        const int64_t b     = d / QK4_0;
        const int     local = (int)(d % QK4_0);
        const int     iqs   = local & 0x0F;             // 0..15
        const bool    hi    = (local & 0x10) != 0;       // local >= 16
        const int     vui   = pv[b].qs[iqs];
        const int     q     = hi ? (vui >> 4) : (vui & 0xF);
        return ((float)(q - 8)) * __half2float(pv[b].d);
    }
};

// Mask loader — reads a single mask element at byte offset, handling F16/F32.
// When MASK_TYPE_IS_F16 is true at compile time the slow F32 path is dropped.
template<bool MASK_IS_F16>
static __device__ __forceinline__ float mask_read(const char * base, int64_t byte_off) {
    if (MASK_IS_F16) {
        return __half2float(*reinterpret_cast<const half *>(base + byte_off));
    }
    return *reinterpret_cast<const float *>(base + byte_off);
}

// Sparse gather attention kernel.
//
// One thread block per (token, head, stream) work item.
// Phases: (0) load Q + indices, (1) gather dot products + optional mask,
//         (2) softmax, (3) weighted V sum.
//
// Template params:
//   KV_T:    element type for K/V (float, half, or block_q4_0)
//   D_k_T/top_K_T > 0 for compile-time specialization, 0 for generic.
//   HAS_MASK: whether to apply the causal/additive mask in Phase 1.
//   MASK_IS_F16: mask element type (only read when HAS_MASK is true).
template <typename KV_T, int D_k_T, int top_K_T, int block_size, bool HAS_MASK, bool MASK_IS_F16>
static __global__ void sparse_attn_kernel(
        const float    * __restrict__ Q,
        const KV_T     * __restrict__ K,
        const KV_T     * __restrict__ V,
        const int32_t  * __restrict__ indices,
        const char     * __restrict__ mask,         // optional, byte-addressed
        float          * __restrict__ dst,
        const int64_t D_k,
        const int64_t D_v,
        const int64_t top_K,
        const int64_t n_tokens,
        const int64_t n_head,
        const int64_t n_head_kv,
        const int64_t n_stream,
        const int64_t n_kv,
        // Element strides for Q (F32)
        const int64_t sq1, const int64_t sq2, const int64_t sq3,
        // Element strides for K (in units of KV_T — for q4_0 this means in blocks)
        const int64_t sk1, const int64_t sk2, const int64_t sk3,
        // Element strides for V (in units of KV_T)
        const int64_t sv1, const int64_t sv2, const int64_t sv3,
        // Element strides for indices (I32)
        const int64_t si1, const int64_t si2, const int64_t si3,
        // Byte strides for mask (F16 or F32); mask is [n_kv, n_tokens, 1, n_stream]
        const int64_t mb0, const int64_t mb1, const int64_t mb3,
        // Element strides for dst (F32)
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const float scale) {

    const int64_t Dk = (D_k_T > 0) ? (int64_t)D_k_T : D_k;
    const int64_t Dv = (D_k_T > 0) ? (int64_t)D_k_T : D_v;  // D_k == D_v == 512 in specialized path
    const int64_t tK = (top_K_T > 0) ? (int64_t)top_K_T : top_K;
    const int tid = threadIdx.x;

    // Decompose block index → (token, head, stream)
    const int64_t n_tok_head = n_tokens * n_head;
    const int64_t block_id   = blockIdx.x;
    const int64_t is  = block_id / n_tok_head;
    const int64_t rem = block_id - is * n_tok_head;
    const int64_t ih  = rem / n_tokens;
    const int64_t it  = rem - ih * n_tokens;
    const int64_t ih_kv = ih * n_head_kv / n_head;  // GQA mapping

    // Dynamic shared memory layout:
    //   s_q[Dk] | s_scores[tK] | s_idx[tK] | s_reduce[WARP_SIZE]
    extern __shared__ char smem[];
    float   * s_q      = (float *)   smem;
    float   * s_scores = s_q + Dk;
    int32_t * s_idx    = (int32_t *)(s_scores + tK);
    float   * s_reduce = (float *)  (s_idx + tK);

    // Base pointers (K/V advance by KV_T-stride, Q/idx/dst by elements)
    const float   * q_base   = Q       + it * sq1 + ih    * sq2 + is * sq3;
    const int32_t * idx_base = indices  + it * si1 + ih    * si2 + is * si3;
    float         * out_base = dst      + it * sd1 + ih    * sd2 + is * sd3;
    const char    * m_base   = HAS_MASK ? (mask + it * mb1 + is * mb3) : nullptr;

    // ---- Phase 0: Load Q and indices into shared memory ----
    for (int64_t d = tid; d < Dk; d += block_size) {
        s_q[d] = q_base[d];
    }
    for (int64_t j = tid; j < tK; j += block_size) {
        s_idx[j] = idx_base[j];
    }
    __syncthreads();

    // ---- Phase 1: Gather dot products + optional mask ----
    for (int64_t j = tid; j < tK; j += block_size) {
        const int32_t idx = s_idx[j];
        if (idx < 0 || idx >= n_kv) {
            s_scores[j] = -INFINITY;
            continue;
        }
        const KV_T * pk = K + idx * sk1 + ih_kv * sk2 + is * sk3;
        float dot = kv_ops<KV_T>::row_dot(pk, s_q, Dk);
        float score = dot * scale;
        if (HAS_MASK) {
            score += mask_read<MASK_IS_F16>(m_base, idx * mb0);
        }
        s_scores[j] = score;
    }
    __syncthreads();

    // ---- Phase 2: Softmax over tK scores ----
    // 2a: block-wide max
    float local_max = -INFINITY;
    for (int64_t j = tid; j < tK; j += block_size) {
        local_max = fmaxf(local_max, s_scores[j]);
    }
    local_max = block_reduce<block_reduce_method::MAX, block_size>(local_max, s_reduce);

    // 2b: exp and sum
    float local_sum = 0.0f;
    for (int64_t j = tid; j < tK; j += block_size) {
        const float val = (s_scores[j] == -INFINITY) ? 0.0f : expf(s_scores[j] - local_max);
        s_scores[j] = val;
        local_sum += val;
    }
    local_sum = block_reduce<block_reduce_method::SUM, block_size>(local_sum, s_reduce);

    // 2c: normalize
    const float inv_sum = (local_sum > 0.0f) ? (1.0f / local_sum) : 0.0f;
    for (int64_t j = tid; j < tK; j += block_size) {
        s_scores[j] *= inv_sum;
    }
    __syncthreads();

    // ---- Phase 3: Weighted V sum ----
    for (int64_t d = tid; d < Dv; d += block_size) {
        float acc = 0.0f;
        for (int64_t j = 0; j < tK; ++j) {
            const float w = s_scores[j];
            if (w == 0.0f) {
                continue;
            }
            const int32_t idx = s_idx[j];
            const KV_T * pv = V + idx * sv1 + ih_kv * sv2 + is * sv3;
            acc += w * kv_ops<KV_T>::row_at(pv, d);
        }
        out_base[d] = acc;
    }
}

// ---------------------------------------------------------------------------
// Tiled (online-softmax / Flash-Attention style) variant of the gather kernel.
//
// Why: the whole-K-in-shmem kernel above caches s_scores[top_K] + s_idx[top_K],
// which caps top_K at ~7920 on gfx1100 (D_k=512, smpb=64KiB). At 5M context
// that's only 0.15% retrieval — too sparse. This variant streams K in tiles of
// TILE entries, keeping running (m, l, V_acc) statistics, so memory is
// O(D_k + TILE + D_v) ≈ 6 KiB and top_K is unbounded.
//
// Algorithm (per (token, head, stream) thread block):
//   m, l = -inf, 0          (running softmax max + denominator)
//   acc[Dv] = 0              (running output accumulator, in shmem)
//   for tile in 0..top_K step TILE:
//     score[t] = dot(Q, K[idx[tile+t]]) * scale + mask
//     m_new    = max(m, max(score))
//     P[t]     = exp(score[t] - m_new)
//     rescale  = exp(m - m_new)
//     l        = l*rescale + sum(P)
//     acc[d]   = acc[d]*rescale + sum_t P[t] * V[idx[tile+t], d]
//     m        = m_new
//   out[d]    = acc[d] / l
//
// Notes
//   - acc lives in shmem (one float per Dv) so any Dv is supported.
//   - scores tile (TILE floats) + indices tile (TILE int32) + s_q (Dk floats)
//     + reduce scratch (WARP_SIZE floats) + acc (Dv floats) ≈ 6 KiB for D_k=Dv=512.
template <typename KV_T, int TILE, int block_size, bool HAS_MASK, bool MASK_IS_F16>
static __global__ void sparse_attn_tiled_kernel(
        const float    * __restrict__ Q,
        const KV_T     * __restrict__ K,
        const KV_T     * __restrict__ V,
        const int32_t  * __restrict__ indices,
        const char     * __restrict__ mask,
        float          * __restrict__ dst,
        const int64_t D_k,
        const int64_t D_v,
        const int64_t top_K,
        const int64_t n_tokens,
        const int64_t n_head,
        const int64_t n_head_kv,
        const int64_t n_stream,
        const int64_t n_kv,
        const int64_t sq1, const int64_t sq2, const int64_t sq3,
        const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t sv1, const int64_t sv2, const int64_t sv3,
        const int64_t si1, const int64_t si2, const int64_t si3,
        const int64_t mb0, const int64_t mb1, const int64_t mb3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const float scale) {

    const int tid = threadIdx.x;

    // Decompose block index → (token, head, stream)
    const int64_t n_tok_head = n_tokens * n_head;
    const int64_t block_id   = blockIdx.x;
    const int64_t is  = block_id / n_tok_head;
    const int64_t rem = block_id - is * n_tok_head;
    const int64_t ih  = rem / n_tokens;
    const int64_t it  = rem - ih * n_tokens;
    const int64_t ih_kv = ih * n_head_kv / n_head;

    // Shared memory layout:
    //   s_q[D_k] | s_scores[TILE] | s_idx[TILE] | s_reduce[WARP_SIZE] | s_acc[D_v]
    extern __shared__ char smem[];
    float   * s_q      = (float *)   smem;
    float   * s_scores = s_q + D_k;
    int32_t * s_idx    = (int32_t *)(s_scores + TILE);
    float   * s_reduce = (float *)  (s_idx + TILE);
    float   * s_acc    = s_reduce + WARP_SIZE;

    const float   * q_base   = Q       + it * sq1 + ih    * sq2 + is * sq3;
    const int32_t * idx_base = indices  + it * si1 + ih    * si2 + is * si3;
    float         * out_base = dst      + it * sd1 + ih    * sd2 + is * sd3;
    const char    * m_base   = HAS_MASK ? (mask + it * mb1 + is * mb3) : nullptr;

    // Phase 0: load Q, zero acc.
    for (int64_t d = tid; d < D_k; d += block_size) s_q[d]   = q_base[d];
    for (int64_t d = tid; d < D_v; d += block_size) s_acc[d] = 0.0f;

    // Per-block running stats. Use shmem scalars so all threads see the same value.
    __shared__ float m_shared, l_shared;
    if (tid == 0) { m_shared = -INFINITY; l_shared = 0.0f; }
    __syncthreads();

    // Tile loop.
    for (int64_t t0 = 0; t0 < top_K; t0 += TILE) {
        const int64_t tile_actual = min((int64_t)TILE, top_K - t0);

        // Phase 1: load tile of indices; compute tile scores into s_scores.
        for (int64_t j = tid; j < TILE; j += block_size) {
            if (j < tile_actual) {
                const int32_t idx = idx_base[t0 + j];
                s_idx[j] = idx;
                if (idx < 0 || idx >= n_kv) {
                    s_scores[j] = -INFINITY;
                } else {
                    const KV_T * pk = K + idx * sk1 + ih_kv * sk2 + is * sk3;
                    float dot = kv_ops<KV_T>::row_dot(pk, s_q, D_k);
                    float score = dot * scale;
                    if (HAS_MASK) {
                        score += mask_read<MASK_IS_F16>(m_base, idx * mb0);
                    }
                    s_scores[j] = score;
                }
            } else {
                // Pad: marks unused tile slot — won't contribute to max or sum.
                s_idx[j]    = -1;
                s_scores[j] = -INFINITY;
            }
        }
        __syncthreads();

        // Phase 2a: tile max
        float tmax = -INFINITY;
        for (int j = tid; j < TILE; j += block_size) {
            tmax = fmaxf(tmax, s_scores[j]);
        }
        tmax = block_reduce<block_reduce_method::MAX, block_size>(tmax, s_reduce);

        // Decide new running max + rescale factor for prior contributions.
        float m_old = m_shared;
        float m_new = fmaxf(m_old, tmax);
        // exp(m_old - m_new) — well-defined: 1 if m_old==m_new (tile didn't bump max),
        // 0 if m_old==-INF (no prior contribution to rescale).
        float rescale;
        if (m_old == -INFINITY) {
            rescale = 0.0f;
        } else {
            rescale = expf(m_old - m_new);
        }

        // Phase 2b: convert s_scores to P = exp(s - m_new) in place; tile sum.
        float tsum = 0.0f;
        for (int j = tid; j < TILE; j += block_size) {
            float s = s_scores[j];
            float p = (s == -INFINITY) ? 0.0f : expf(s - m_new);
            s_scores[j] = p;
            tsum += p;
        }
        tsum = block_reduce<block_reduce_method::SUM, block_size>(tsum, s_reduce);

        // Phase 3: rescale acc[d] and add P @ V[tile] for thread's assigned d's.
        for (int64_t d = tid; d < D_v; d += block_size) {
            float a = s_acc[d] * rescale;
            for (int j = 0; j < TILE; ++j) {
                const float w = s_scores[j];
                if (w == 0.0f) continue;
                const int32_t idx = s_idx[j];
                if (idx < 0) continue;
                const KV_T * pv = V + idx * sv1 + ih_kv * sv2 + is * sv3;
                a += w * kv_ops<KV_T>::row_at(pv, d);
            }
            s_acc[d] = a;
        }

        // Update running stats. Single-thread write to keep them coherent.
        if (tid == 0) {
            l_shared = l_shared * rescale + tsum;
            m_shared = m_new;
        }
        __syncthreads();
    }

    // Phase 4: normalize and write.
    const float inv_l = (l_shared > 0.0f) ? (1.0f / l_shared) : 0.0f;
    for (int64_t d = tid; d < D_v; d += block_size) {
        out_base[d] = s_acc[d] * inv_l;
    }
}

// Dispatch helper — launches the kernel with the right KV type and specialization.
template <typename KV_T>
static void launch_sparse_attn(
        const float   * Q_d,
        const KV_T    * K_d,
        const KV_T    * V_d,
        const int32_t * idx_d,
        const char    * mask_d,        // nullptr if no mask
        bool            mask_is_f16,
        float         * dst_d,
        const ggml_tensor * q,
        const ggml_tensor * k,
        const ggml_tensor * v,
        const ggml_tensor * indices,
        const ggml_tensor * mask,       // may be nullptr
        const ggml_tensor * dst,
        cudaStream_t stream,
        float scale) {

    const int64_t D_k       = q->ne[0];
    const int64_t D_v       = v->ne[0];
    const int64_t top_K     = indices->ne[0];
    const int64_t n_tokens  = q->ne[1];
    const int64_t n_head    = q->ne[2];
    const int64_t n_head_kv = k->ne[2];
    const int64_t n_stream  = q->ne[3];
    const int64_t n_kv      = k->ne[1];

    // Convert byte strides to element strides. For block_q4_0, sizeof(KV_T)==18
    // so sk1 ends up as (D_k/QK4_0) — i.e. blocks-per-row, which is what the
    // kernel expects when advancing by an n_kv index.
    const int64_t sq1 = q->nb[1] / sizeof(float),  sq2 = q->nb[2] / sizeof(float),  sq3 = q->nb[3] / sizeof(float);
    const int64_t sk1 = k->nb[1] / sizeof(KV_T),   sk2 = k->nb[2] / sizeof(KV_T),   sk3 = k->nb[3] / sizeof(KV_T);
    const int64_t sv1 = v->nb[1] / sizeof(KV_T),   sv2 = v->nb[2] / sizeof(KV_T),   sv3 = v->nb[3] / sizeof(KV_T);
    const int64_t si1 = indices->nb[1] / sizeof(int32_t), si2 = indices->nb[2] / sizeof(int32_t), si3 = indices->nb[3] / sizeof(int32_t);
    const int64_t sd1 = dst->nb[1] / sizeof(float), sd2 = dst->nb[2] / sizeof(float), sd3 = dst->nb[3] / sizeof(float);

    // Mask byte strides (only valid when mask != nullptr)
    const int64_t mb0 = mask ? (int64_t) mask->nb[0] : 0;
    const int64_t mb1 = mask ? (int64_t) mask->nb[1] : 0;
    const int64_t mb3 = mask ? (int64_t) mask->nb[3] : 0;

    const int64_t total_blocks = n_tokens * n_head * n_stream;

    constexpr int bsz = 256;

    const size_t max_shmem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;
    const bool has_mask = (mask_d != nullptr);

    // Decide kernel: the in-shmem-K kernel is faster when it fits, but caps top_K.
    // Tiled kernel handles arbitrarily large top_K with O(D_k + TILE + D_v) shmem.
    const size_t shmem_inline = (D_k + top_K + top_K + WARP_SIZE) * sizeof(float);
    const bool use_tiled = shmem_inline > max_shmem;

    if (!use_tiled) {
        // -------- Inline-K kernel path (existing fast path) --------
        const size_t shmem = shmem_inline;

        // Four specialization paths: (specialized D_k/top_K) x (mask/no-mask)
        #define LAUNCH(DK_T, KT, HAS_M, M_F16)                                                    \
            sparse_attn_kernel<KV_T, DK_T, KT, bsz, HAS_M, M_F16>                                 \
                <<<total_blocks, bsz, shmem, stream>>>(                                           \
                    Q_d, K_d, V_d, idx_d, mask_d, dst_d,                                          \
                    D_k, D_v, top_K, n_tokens, n_head, n_head_kv, n_stream, n_kv,                 \
                    sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2, sv3, si1, si2, si3,                   \
                    mb0, mb1, mb3, sd1, sd2, sd3, scale)

        const bool specialized = (D_k == 512 && D_v == 512 && top_K == 256);
        if (specialized) {
            if (has_mask) {
                if (mask_is_f16) { LAUNCH(512, 256, true,  true ); }
                else             { LAUNCH(512, 256, true,  false); }
            } else {
                LAUNCH(512, 256, false, false);
            }
        } else {
            if (has_mask) {
                if (mask_is_f16) { LAUNCH(0, 0, true,  true ); }
                else             { LAUNCH(0, 0, true,  false); }
            } else {
                LAUNCH(0, 0, false, false);
            }
        }

        #undef LAUNCH
        return;
    }

    // -------- Tiled (online softmax) kernel path --------
    constexpr int TILE = 256;
    const size_t shmem_tiled = (D_k + TILE + TILE + WARP_SIZE + D_v) * sizeof(float);
    GGML_ASSERT(shmem_tiled <= max_shmem &&
        "sparse_attn tiled: D_k + D_v too large for shared memory");

    #define LAUNCH_T(HAS_M, M_F16)                                                             \
        sparse_attn_tiled_kernel<KV_T, TILE, bsz, HAS_M, M_F16>                                \
            <<<total_blocks, bsz, shmem_tiled, stream>>>(                                      \
                Q_d, K_d, V_d, idx_d, mask_d, dst_d,                                           \
                D_k, D_v, top_K, n_tokens, n_head, n_head_kv, n_stream, n_kv,                  \
                sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2, sv3, si1, si2, si3,                    \
                mb0, mb1, mb3, sd1, sd2, sd3, scale)

    if (has_mask) {
        if (mask_is_f16) { LAUNCH_T(true,  true ); }
        else             { LAUNCH_T(true,  false); }
    } else {
        LAUNCH_T(false, false);
    }
    #undef LAUNCH_T
}

void ggml_cuda_op_sparse_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q       = dst->src[0];
    const ggml_tensor * k       = dst->src[1];
    const ggml_tensor * v       = dst->src[2];
    const ggml_tensor * indices = dst->src[3];
    const ggml_tensor * mask    = dst->src[4];   // optional

    GGML_ASSERT(q->type       == GGML_TYPE_F32);
    GGML_ASSERT(k->type       == v->type);  // K and V must have the same type
    GGML_ASSERT(indices->type == GGML_TYPE_I32);
    GGML_ASSERT(dst->type     == GGML_TYPE_F32);

    const float   * Q_d   = (const float *)   q->data;
    const int32_t * idx_d = (const int32_t *) indices->data;
    float         * dst_d = (float *)         dst->data;

    const char * mask_d      = mask ? (const char *) mask->data : nullptr;
    const bool   mask_is_f16 = mask && (mask->type == GGML_TYPE_F16);

    cudaStream_t stream = ctx.stream();

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params, sizeof(float));

    if (k->type == GGML_TYPE_F16) {
        launch_sparse_attn<half>(
            Q_d, (const half *) k->data, (const half *) v->data,
            idx_d, mask_d, mask_is_f16, dst_d, q, k, v, indices, mask, dst, stream, scale);
    } else if (k->type == GGML_TYPE_Q4_0) {
        // Q4_0 KV path — D_k and D_v must be QK4_0-aligned (32). For Gemma-4
        // E4B both are 512, so this fires for the 5M context budget.
        GGML_ASSERT(q->ne[0] % QK4_0 == 0 && "sparse_attn Q4_0: D_k must be a multiple of 32");
        GGML_ASSERT(v->ne[0] % QK4_0 == 0 && "sparse_attn Q4_0: D_v must be a multiple of 32");
        launch_sparse_attn<block_q4_0>(
            Q_d, (const block_q4_0 *) k->data, (const block_q4_0 *) v->data,
            idx_d, mask_d, mask_is_f16, dst_d, q, k, v, indices, mask, dst, stream, scale);
    } else {
        GGML_ASSERT(k->type == GGML_TYPE_F32);
        launch_sparse_attn<float>(
            Q_d, (const float *) k->data, (const float *) v->data,
            idx_d, mask_d, mask_is_f16, dst_d, q, k, v, indices, mask, dst, stream, scale);
    }
}
