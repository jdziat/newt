#pragma once

#include "common.cuh"
#include "common-context.cuh"
#if !defined(GGML_USE_HIP)
#include <cublas_v2.h>
#endif
#include <cmath>

// Softmax forward and backward kernels for the cuBLAS-based attention backward path.
// These are naive one-thread-per-row implementations for correctness.
// S and P use column-major layout: element [i,j] is at offset [i + j*N].

// --- Softmax Forward ---
// Computes P = softmax(S + mask*slope) row-wise in F32.
// S is column-major N x M (cuBLAS output layout).
// mask may be NULL; when present, mask row i is at (mask + i * mask_nb1/sizeof(float)),
//   accessed with byte offset mask_nb1.
// logit_softcap: when > 0, applies s = softcap * tanh(s / softcap) before softmax.
// slope: ALiBi per-head slope. Set to 1.0f when ALiBi is disabled.
static __global__ void fattn_back_softmax_fwd(
        float * __restrict__ P,
        const float * __restrict__ S,
        const float * __restrict__ mask,
        const int N, const int M,
        const int64_t mask_nb1,
        const float logit_softcap,
        const float slope) {

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) {
        return;
    }

    // Pass 1: find row maximum
    float row_max = -INFINITY;
    for (int j = 0; j < M; ++j) {
        float s = S[i + j * N];

        if (logit_softcap > 0.0f) {
            s = logit_softcap * tanhf(s / logit_softcap);
        }

        if (mask) {
            const float * mask_row = (const float *)((const char *)mask + (int64_t)i * mask_nb1);
            s += mask_row[j] * slope;
        }

        row_max = fmaxf(row_max, s);
    }

    // Pass 2: compute exp and accumulate sum
    float sum = 0.0f;
    for (int j = 0; j < M; ++j) {
        float s = S[i + j * N];

        if (logit_softcap > 0.0f) {
            s = logit_softcap * tanhf(s / logit_softcap);
        }

        if (mask) {
            const float * mask_row = (const float *)((const char *)mask + (int64_t)i * mask_nb1);
            s += mask_row[j] * slope;
        }

        float val = expf(s - row_max);
        P[i + j * N] = val;
        sum += val;
    }

    // Pass 3: normalize
    const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int j = 0; j < M; ++j) {
        P[i + j * N] *= inv_sum;
    }
}

// --- Softmax Backward ---
// Computes dS = scale * P * (gradP - Di) where Di = sum_j(P[i,j] * gradP[i,j]).
// The scale factor is needed because S = scale * Q^T @ K, so the chain rule
// for dLoss/d(Q^T@K) requires multiplying by scale.
// When logit_softcap > 0, multiplies by the chain rule factor: (1 - tanh^2(S[i,j] / softcap)).
// NOTE: The existing FA scalar/MMA backward paths do NOT apply the softcap chain rule —
// they only do dS = P * (gradP - Di) * scale. The cuBLAS path is mathematically more correct
// when softcap is used, but this means results may differ slightly for softcap models.
// All matrices are column-major N x M.
static __global__ void fattn_back_softmax_bwd(
        float * __restrict__ dS,
        const float * __restrict__ P,
        const float * __restrict__ gradP,
        const float * __restrict__ S,
        const int N, const int M,
        const float scale,
        const float logit_softcap) {

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) {
        return;
    }

    // Step 1: compute Di = sum_j(P[i,j] * gradP[i,j])
    float Di = 0.0f;
    for (int j = 0; j < M; ++j) {
        Di += P[i + j * N] * gradP[i + j * N];
    }

    // Step 2: dS[i,j] = P[i,j] * (gradP[i,j] - Di)
    // Step 3: if logit_softcap > 0, multiply by chain rule factor
    for (int j = 0; j < M; ++j) {
        const int idx = i + j * N;
        float ds = P[idx] * (gradP[idx] - Di);

        if (logit_softcap > 0.0f) {
            const float t = tanhf(S[idx] / logit_softcap);
            ds *= (1.0f - t * t);
        }

        dS[idx] = ds * scale;
    }
}

// --- F16 -> F32 Conversion ---
// Converts a [D, M] half-precision matrix to float.
// src is void* because ggml tensor data arrives as void*; internally cast to half.
// src element [d, m] is at: (const half*)((const char*)src + m * src_nb1) + d
// dst element [d, m] is at: dst[d + m * dst_stride]
// One thread per element, linear grid: blocks = ceil(D * M / 256).
static __global__ void fattn_back_f16_to_f32(
        float * __restrict__ dst,
        const void * __restrict__ src,
        const int D, const int M,
        const int64_t src_nb1,    // byte stride between columns in src
        const int dst_stride) {   // element stride between columns in dst (typically = D)
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = idx / D;
    const int row = idx % D;
    if (col >= M) return;

    const half * src_col = (const half *)((const char *)src + (int64_t)col * src_nb1);
    dst[row + col * dst_stride] = __half2float(src_col[row]);
}

// --- ALiBi Slope (device) ---
// Computes the per-head ALiBi slope, matching the formula in fattn-back.cu (lines 142-151).
// For the cuBLAS path, this slope multiplies the mask values before adding to S,
// exactly as the FA kernel does: mask_val *= slope when max_bias > 0.
// Returns 1.0f when ALiBi is disabled (max_bias <= 0).
static __device__ __forceinline__ float fattn_back_alibi_slope(
        const float max_bias, const int h, const int n_heads) {
    if (max_bias <= 0.0f) return 1.0f;

    const uint32_t n_head_log2 = 1u << (uint32_t) floorf(log2f((float) n_heads));
    const float m0 = powf(2.0f, -(max_bias) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    if (h < (int)n_head_log2) {
        return powf(m0, h + 1);
    }
    return powf(m1, 2 * (h - (int)n_head_log2) + 1);
}

// --- ALiBi Slope (host) ---
// Host-side version of the ALiBi slope computation for use in cuBLAS dispatch.
static inline float fattn_back_alibi_slope_host(
        const float max_bias, const int h, const int n_heads) {
    if (max_bias <= 0.0f) return 1.0f;

    const uint32_t n_head_log2 = 1u << (uint32_t) floorf(log2f((float) n_heads));
    const float m0 = powf(2.0f, -(max_bias) / (float)n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / (float)n_head_log2);

    if (h < (int)n_head_log2) {
        return powf(m0, (float)(h + 1));
    }
    return powf(m1, (float)(2 * (h - (int)n_head_log2) + 1));
}

// =============================================================================
// cuBLAS-based attention backward
// =============================================================================
//
// Replaces the two-pass FA backward with explicit cuBLAS SGEMM calls.
// This path trades SRAM tiling for cuBLAS matmul throughput, which can be
// faster for small-to-medium sequence lengths (N, M <= ~1024) where the
// FA tile loop has poor occupancy.
//
// Algorithm per (batch, kv_head, query_head):
//   Step 1: S  = scale * Q^T @ K          (N x M)
//   Step 2: P  = softmax(S + mask*slope)   (N x M)
//   Step 3: gP = dO^T @ V                  (N x M)
//   Step 4: dS = softmax_bwd(P, gP, S)     (N x M)
//   Step 5: dQ = K @ dS^T                  (D x N)
//   Step 6: dK += Q @ dS                   (D x M, accumulated over GQA group)
//   Step 7: dV += dO @ P                   (D x M, accumulated over GQA group)
//
// GQA: query heads [kh*R .. (kh+1)*R-1] share KV head kh, where R = n_heads/n_heads_kv.
//   dK and dV are accumulated with beta=0 for the first query head and beta=1 for the rest.
//
// Tensor layouts (column-major):
//   Q:     [D, N, n_heads, batch]        F32
//   K:     [D, M, n_heads_kv, batch]     F16 or F32
//   V:     [D, M, n_heads_kv, batch]     F16 or F32
//   dO:    [D, n_heads, N, batch]        F32 (heads in ne[1], NOT ne[2]!)
//   mask:  [M, N, m_ne2, m_ne3]          F32 (broadcasts via modulo)
//   grad_q: [D, N, n_heads, batch]       F32 (already zeroed)
//   grad_k: [D, M, n_heads_kv, batch]    F32 (already zeroed)
//   grad_v: [D, M, n_heads_kv, batch]    F32 (already zeroed)

static void fattn_back_cublas(
        ggml_backend_cuda_context & ctx,
        const float * Q_data,
        const void  * K_data,
        const void  * V_data,
        const float * dO_data,
        const float * mask_data,
        float * grad_q, float * grad_k, float * grad_v,
        const int D, const int N, const int M,
        const int n_heads, const int n_heads_kv, const int batch,
        const int64_t q_nb1, const int64_t q_nb2, const int64_t q_nb3,
        const int64_t k_nb1, const int64_t k_nb2, const int64_t k_nb3,
        const int64_t v_nb1, const int64_t v_nb2, const int64_t v_nb3,
        const int64_t d_nb1, const int64_t d_nb2, const int64_t d_nb3,
        const int64_t m_nb1, const int64_t m_nb2, const int64_t m_nb3,
        const int64_t m_ne2, const int64_t m_ne3,
        const int64_t nbgq2, const int64_t nbgq3,
        const int64_t nbgk2, const int64_t nbgk3,
        const int64_t nbgv2, const int64_t nbgv3,
        const float scale, const float max_bias, const float logit_softcap,
        const bool kv_f16) {

    cudaStream_t stream = ctx.stream();
    cublasHandle_t handle = ctx.cublas_handle();
    CUBLAS_CHECK(cublasSetStream(handle, stream));

    const int gqa_ratio = n_heads / n_heads_kv;

    // dO layout: [D, n_heads, N, batch], so stride between heads = d_nb1 bytes,
    // and the leading dimension (for cuBLAS) between consecutive N positions = d_nb2 bytes.
    // lda for dO in elements: d_nb2 / sizeof(float) = D * n_heads
    const int dO_lda = (int)(d_nb2 / sizeof(float));

    // Allocate per-head reusable scratch buffers from the CUDA pool.
    const int64_t NM = (int64_t)N * M;
    ggml_cuda_pool_alloc<float> S_alloc(ctx.pool(), NM);
    ggml_cuda_pool_alloc<float> P_alloc(ctx.pool(), NM);
    ggml_cuda_pool_alloc<float> gradP_alloc(ctx.pool(), NM);
    ggml_cuda_pool_alloc<float> dS_alloc(ctx.pool(), NM);

    float * S_buf    = S_alloc.get();
    float * P_buf    = P_alloc.get();
    float * gradP_buf = gradP_alloc.get();
    float * dS_buf   = dS_alloc.get();

    // F16 KV conversion buffers (only allocated when needed).
    ggml_cuda_pool_alloc<float> K_f32_alloc(ctx.pool());
    ggml_cuda_pool_alloc<float> V_f32_alloc(ctx.pool());
    if (kv_f16) {
        K_f32_alloc.alloc((int64_t)D * M);
        V_f32_alloc.alloc((int64_t)D * M);
    }

    // Softmax kernel launch config: one thread per query position.
    const int softmax_threads = 256;
    const int softmax_blocks  = (N + softmax_threads - 1) / softmax_threads;

    // F16->F32 conversion kernel launch config.
    const int cvt_threads = 256;
    const int cvt_blocks  = ((D * M) + cvt_threads - 1) / cvt_threads;

    const float one  = 1.0f;
    const float zero = 0.0f;

    for (int ib = 0; ib < batch; ++ib) {
        for (int kh = 0; kh < n_heads_kv; ++kh) {

            // --- Convert K and V from F16 to F32 for this KV head (if needed) ---
            const float * K_f32;
            const float * V_f32;

            if (kv_f16) {
                // K: byte offset = kh * k_nb2 + ib * k_nb3
                const void * K_src = (const char *)K_data + kh * k_nb2 + ib * k_nb3;
                fattn_back_f16_to_f32<<<cvt_blocks, cvt_threads, 0, stream>>>(
                    K_f32_alloc.get(), K_src, D, M, k_nb1, D);
                CUDA_CHECK(cudaGetLastError());

                // V: byte offset = kh * v_nb2 + ib * v_nb3
                const void * V_src = (const char *)V_data + kh * v_nb2 + ib * v_nb3;
                fattn_back_f16_to_f32<<<cvt_blocks, cvt_threads, 0, stream>>>(
                    V_f32_alloc.get(), V_src, D, M, v_nb1, D);
                CUDA_CHECK(cudaGetLastError());

                K_f32 = K_f32_alloc.get();
                V_f32 = V_f32_alloc.get();
            } else {
                // F32: compute pointer directly with byte arithmetic.
                K_f32 = (const float *)((const char *)K_data + kh * k_nb2 + ib * k_nb3);
                V_f32 = (const float *)((const char *)V_data + kh * v_nb2 + ib * v_nb3);
            }

            // --- Loop over query heads in this GQA group ---
            for (int gi = 0; gi < gqa_ratio; ++gi) {
                const int ih = kh * gqa_ratio + gi;  // absolute query head index

                // Q pointer for head ih: Q_data + ih * q_nb2 + ib * q_nb3 (byte offsets)
                const float * Q_h = (const float *)((const char *)Q_data + ih * q_nb2 + ib * q_nb3);

                // dO pointer for head ih: dO_data + ih * d_nb1 + ib * d_nb3 (byte offsets)
                // dO layout is [D, n_heads, N, batch], so head stride is d_nb1.
                const float * dO_h = (const float *)((const char *)dO_data + ih * d_nb1 + ib * d_nb3);

                // Mask pointer: broadcast via modulo on ne[2] and ne[3].
                const float * mask_h = nullptr;
                if (mask_data) {
                    const int im2 = ih % (int)m_ne2;
                    const int im3 = ib % (int)m_ne3;
                    mask_h = (const float *)((const char *)mask_data + im2 * m_nb2 + im3 * m_nb3);
                }

                // ALiBi slope for this head.
                const float slope = fattn_back_alibi_slope_host(max_bias, ih, n_heads);

                // GQA accumulation: first head in group uses beta=0, rest use beta=1.
                const float beta_kv = (gi == 0) ? 0.0f : 1.0f;

                // Output gradient pointers (byte offsets via nbg*2, nbg*3).
                float * dQ_h  = (float *)((char *)grad_q + ih * nbgq2 + ib * nbgq3);
                float * dK_kh = (float *)((char *)grad_k + kh * nbgk2 + ib * nbgk3);
                float * dV_kh = (float *)((char *)grad_v + kh * nbgv2 + ib * nbgv3);

                // =============================================================
                // Step 1: S = scale * Q_h^T @ K_kh    [N x M]
                //
                // cuBLAS column-major: C = alpha * op(A) * op(B) + beta * C
                // We want S[i,j] = scale * sum_d(Q_h[d,i] * K[d,j])
                //   = scale * Q_h^T @ K
                // cublasSgemm(T, N, N, M, D, &scale, Q_h, D, K_f32, D, &zero, S, N)
                //   op(A) = Q_h^T: m=N, k=D, lda=D
                //   op(B) = K:     k=D, n=M, ldb=D
                //   C:             m=N, n=M, ldc=N
                // =============================================================
                CUBLAS_CHECK(cublasSgemm(handle,
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    N, M, D,
                    &scale,
                    Q_h, D,
                    K_f32, D,
                    &zero,
                    S_buf, N));

                // =============================================================
                // Step 2: P = softmax(S + mask * slope)
                // =============================================================
                fattn_back_softmax_fwd<<<softmax_blocks, softmax_threads, 0, stream>>>(
                    P_buf, S_buf, mask_h, N, M, m_nb1, logit_softcap, slope);
                CUDA_CHECK(cudaGetLastError());

                // =============================================================
                // Step 3: gradP = dO_h^T @ V_kh    [N x M]
                //
                // gradP[i,j] = sum_d(dO_h[d,i] * V[d,j])
                //   = dO_h^T @ V
                // cublasSgemm(T, N, N, M, D, &one, dO_h, dO_lda, V_f32, D, &zero, gradP, N)
                //   op(A) = dO_h^T: m=N, k=D, lda=dO_lda (= D*n_heads, due to interleaved layout)
                //   op(B) = V:      k=D, n=M, ldb=D
                //   C:              m=N, n=M, ldc=N
                // =============================================================
                CUBLAS_CHECK(cublasSgemm(handle,
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    N, M, D,
                    &one,
                    dO_h, dO_lda,
                    V_f32, D,
                    &zero,
                    gradP_buf, N));

                // =============================================================
                // Step 4: dS = softmax_bwd(P, gradP, S)
                // =============================================================
                fattn_back_softmax_bwd<<<softmax_blocks, softmax_threads, 0, stream>>>(
                    dS_buf, P_buf, gradP_buf, S_buf, N, M, scale, logit_softcap);
                CUDA_CHECK(cudaGetLastError());

                // =============================================================
                // Step 5: dQ_h = K @ dS^T    [D x N]
                //
                // dQ[d,i] = sum_j(K[d,j] * dS[i,j])  = K @ dS^T
                // cublasSgemm(N, T, D, N, M, &one, K_f32, D, dS, N, &zero, dQ_h, D)
                //   op(A) = K:     m=D, k=M, lda=D
                //   op(B) = dS^T:  k=M, n=N, ldb=N (original dS is N x M col-major, transposed => M x N)
                //   C:             m=D, n=N, ldc=D
                //
                // Note: dQ is written independently per query head (no accumulation), so beta=0.
                // The output tensor was already zeroed by the caller.
                // =============================================================
                CUBLAS_CHECK(cublasSgemm(handle,
                    CUBLAS_OP_N, CUBLAS_OP_T,
                    D, N, M,
                    &one,
                    K_f32, D,
                    dS_buf, N,
                    &zero,
                    dQ_h, D));

                // =============================================================
                // Step 6: dK_kh += Q_h @ dS    [D x M]
                //
                // dK[d,j] += sum_i(Q_h[d,i] * dS[i,j])  = Q_h @ dS
                // cublasSgemm(N, N, D, M, N, &one, Q_h, D, dS, N, &beta_kv, dK_kh, D)
                //   op(A) = Q_h:   m=D, k=N, lda=D
                //   op(B) = dS:    k=N, n=M, ldb=N
                //   C:             m=D, n=M, ldc=D
                //
                // beta_kv = 0 for first head in GQA group, 1 for subsequent heads.
                // =============================================================
                CUBLAS_CHECK(cublasSgemm(handle,
                    CUBLAS_OP_N, CUBLAS_OP_N,
                    D, M, N,
                    &one,
                    Q_h, D,
                    dS_buf, N,
                    &beta_kv,
                    dK_kh, D));

                // =============================================================
                // Step 7: dV_kh += dO_h @ P    [D x M]
                //
                // dV[d,j] += sum_i(dO_h[d,i] * P[i,j])  = dO_h @ P
                // cublasSgemm(N, N, D, M, N, &one, dO_h, dO_lda, P, N, &beta_kv, dV_kh, D)
                //   op(A) = dO_h:  m=D, k=N, lda=dO_lda
                //   op(B) = P:     k=N, n=M, ldb=N
                //   C:             m=D, n=M, ldc=D
                // =============================================================
                CUBLAS_CHECK(cublasSgemm(handle,
                    CUBLAS_OP_N, CUBLAS_OP_N,
                    D, M, N,
                    &one,
                    dO_h, dO_lda,
                    P_buf, N,
                    &beta_kv,
                    dV_kh, D));

            } // for gi (GQA query heads)
        } // for kh (KV heads)
    } // for ib (batch)
}

// =============================================================================
// Packing-aware per-sequence cuBLAS backward
// =============================================================================
//
// For packed training with block-diagonal attention masks, the full N×M attention
// matrix is mostly masked out. Instead of computing the full matrix, this path
// extracts per-sequence boundaries from kv_bounds and dispatches small per-sequence
// cuBLAS calls, reducing compute from O(N²) to O(Σ(si²)).

struct seq_range {
    int q_start, q_len, kv_start, kv_len;
};

// Extract contiguous sequence regions from kv_bounds for a single batch element.
// kv_bounds format: kv_bounds[qt * 2 + 0] = kv_min, kv_bounds[qt * 2 + 1] = kv_max.
// A new sequence starts when kv_min changes. Empty tiles (kv_min == kv_max) are skipped.
// Returns the number of sequences found.
static int extract_seq_ranges(
        seq_range * ranges,
        const int * kv_bounds_host,  // points to this batch element's bounds
        const int   n_q_tiles,
        const int   Br,
        const int   N,
        const int   max_seqs) {
    int n_seqs = 0;
    int prev_kv_min = -1;

    for (int qt = 0; qt < n_q_tiles && n_seqs < max_seqs; qt++) {
        const int kv_min = kv_bounds_host[qt * 2 + 0];
        const int kv_max = kv_bounds_host[qt * 2 + 1];

        if (kv_min == kv_max) continue;  // empty tile (padding)

        if (kv_min != prev_kv_min) {
            // New sequence starts
            if (n_seqs > 0) {
                // Finalize previous sequence q_len
                ranges[n_seqs - 1].q_len = qt * Br - ranges[n_seqs - 1].q_start;
            }
            ranges[n_seqs].q_start  = qt * Br;
            ranges[n_seqs].kv_start = kv_min;
            ranges[n_seqs].kv_len   = kv_max - kv_min;
            n_seqs++;
            prev_kv_min = kv_min;
        } else {
            // Extend current sequence's kv_len if needed
            const int new_kv_len = kv_max - kv_min;
            if (new_kv_len > ranges[n_seqs - 1].kv_len) {
                ranges[n_seqs - 1].kv_len = new_kv_len;
            }
        }
    }

    // Finalize last sequence
    if (n_seqs > 0) {
        const int last_q_end = std::min(N, n_q_tiles * Br);
        ranges[n_seqs - 1].q_len = last_q_end - ranges[n_seqs - 1].q_start;
    }

    return n_seqs;
}

// Packing-aware cuBLAS backward: dispatches per-sequence cuBLAS calls.
// Same algorithm as fattn_back_cublas() but operates on ql×kl sub-matrices
// instead of the full N×M matrix.
static void fattn_back_cublas_packed(
        ggml_backend_cuda_context & ctx,
        const float * Q_data,
        const void  * K_data,
        const void  * V_data,
        const float * dO_data,
        const float * mask_data,
        float * grad_q, float * grad_k, float * grad_v,
        const int D, const int N, const int M,
        const int n_heads, const int n_heads_kv, const int batch,
        const int64_t q_nb1, const int64_t q_nb2, const int64_t q_nb3,
        const int64_t k_nb1, const int64_t k_nb2, const int64_t k_nb3,
        const int64_t v_nb1, const int64_t v_nb2, const int64_t v_nb3,
        const int64_t d_nb1, const int64_t d_nb2, const int64_t d_nb3,
        const int64_t m_nb1, const int64_t m_nb2, const int64_t m_nb3,
        const int64_t m_ne2, const int64_t m_ne3,
        const int64_t nbgq2, const int64_t nbgq3,
        const int64_t nbgk2, const int64_t nbgk3,
        const int64_t nbgv2, const int64_t nbgv3,
        const float scale, const float max_bias, const float logit_softcap,
        const bool kv_f16,
        const int * kv_bounds_dev,
        const int   n_q_tiles,
        const int   Br) {

    cudaStream_t stream = ctx.stream();
    cublasHandle_t handle = ctx.cublas_handle();
    CUBLAS_CHECK(cublasSetStream(handle, stream));

    const int gqa_ratio = n_heads / n_heads_kv;
    const int dO_lda = (int)(d_nb2 / sizeof(float));  // D * n_heads

    // Copy kv_bounds from device to host (small: batch * n_q_tiles * 2 ints).
    const int kv_bounds_count = batch * n_q_tiles * 2;
    std::vector<int> kv_bounds_host(kv_bounds_count);
    CUDA_CHECK(cudaMemcpyAsync(kv_bounds_host.data(), kv_bounds_dev,
        kv_bounds_count * sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Extract sequence ranges for all batch elements, find max dimensions.
    constexpr int MAX_SEQS_PER_BATCH = 256;
    std::vector<seq_range> all_ranges(batch * MAX_SEQS_PER_BATCH);
    std::vector<int> n_seqs_per_batch(batch);
    int64_t max_seq_NM = 0;
    int     max_kl     = 0;

    for (int ib = 0; ib < batch; ib++) {
        const int * bounds = kv_bounds_host.data() + ib * n_q_tiles * 2;
        seq_range * ranges = all_ranges.data() + ib * MAX_SEQS_PER_BATCH;
        const int n_seqs = extract_seq_ranges(ranges, bounds, n_q_tiles, Br, N, MAX_SEQS_PER_BATCH);
        n_seqs_per_batch[ib] = n_seqs;

        for (int s = 0; s < n_seqs; s++) {
            const int64_t seq_nm = (int64_t)ranges[s].q_len * ranges[s].kv_len;
            if (seq_nm > max_seq_NM) max_seq_NM = seq_nm;
            if (ranges[s].kv_len > max_kl) max_kl = ranges[s].kv_len;
        }
    }

    if (max_seq_NM == 0) {
        return;  // no valid sequences (all padding)
    }

    // Allocate scratch buffers sized to max per-sequence dimensions.
    ggml_cuda_pool_alloc<float> S_alloc(ctx.pool(), max_seq_NM);
    ggml_cuda_pool_alloc<float> P_alloc(ctx.pool(), max_seq_NM);
    ggml_cuda_pool_alloc<float> gradP_alloc(ctx.pool(), max_seq_NM);
    ggml_cuda_pool_alloc<float> dS_alloc(ctx.pool(), max_seq_NM);

    float * S_buf     = S_alloc.get();
    float * P_buf     = P_alloc.get();
    float * gradP_buf = gradP_alloc.get();
    float * dS_buf    = dS_alloc.get();

    // F16 KV conversion buffers sized to max per-sequence KV length.
    ggml_cuda_pool_alloc<float> K_f32_alloc(ctx.pool());
    ggml_cuda_pool_alloc<float> V_f32_alloc(ctx.pool());
    if (kv_f16) {
        K_f32_alloc.alloc((int64_t)D * max_kl);
        V_f32_alloc.alloc((int64_t)D * max_kl);
    }

    const float one  = 1.0f;
    const float zero = 0.0f;

    const int softmax_threads = 256;

    for (int ib = 0; ib < batch; ib++) {
        const int n_seqs = n_seqs_per_batch[ib];
        const seq_range * ranges = all_ranges.data() + ib * MAX_SEQS_PER_BATCH;

        for (int kh = 0; kh < n_heads_kv; kh++) {

            for (int si = 0; si < n_seqs; si++) {
                const int qs = ranges[si].q_start;
                const int ql = ranges[si].q_len;
                const int ks = ranges[si].kv_start;
                const int kl = ranges[si].kv_len;

                if (ql <= 0 || kl <= 0) continue;

                // --- Convert K and V for this sequence's KV range (F16 only) ---
                const float * K_f32;
                const float * V_f32;

                if (kv_f16) {
                    // K source: byte offset to (kh, ib) head, then offset by ks columns.
                    // K is [D, M, n_heads_kv, batch], element [d, m, kh, ib] at:
                    //   (char*)K_data + kh * k_nb2 + ib * k_nb3, column m at + m * k_nb1
                    const void * K_src = (const char *)K_data + kh * k_nb2 + ib * k_nb3
                                         + (int64_t)ks * k_nb1;
                    const int cvt_threads_k = 256;
                    const int cvt_blocks_k  = ((D * kl) + cvt_threads_k - 1) / cvt_threads_k;
                    fattn_back_f16_to_f32<<<cvt_blocks_k, cvt_threads_k, 0, stream>>>(
                        K_f32_alloc.get(), K_src, D, kl, k_nb1, D);
                    CUDA_CHECK(cudaGetLastError());

                    const void * V_src = (const char *)V_data + kh * v_nb2 + ib * v_nb3
                                         + (int64_t)ks * v_nb1;
                    const int cvt_blocks_v  = ((D * kl) + cvt_threads_k - 1) / cvt_threads_k;
                    fattn_back_f16_to_f32<<<cvt_blocks_v, cvt_threads_k, 0, stream>>>(
                        V_f32_alloc.get(), V_src, D, kl, v_nb1, D);
                    CUDA_CHECK(cudaGetLastError());

                    K_f32 = K_f32_alloc.get();
                    V_f32 = V_f32_alloc.get();
                } else {
                    // F32: pointer to (kh, ib) head + ks columns offset.
                    K_f32 = (const float *)((const char *)K_data + kh * k_nb2 + ib * k_nb3)
                            + ks * D;
                    V_f32 = (const float *)((const char *)V_data + kh * v_nb2 + ib * v_nb3)
                            + ks * D;
                }

                // --- Loop over query heads in this GQA group ---
                for (int gi = 0; gi < gqa_ratio; gi++) {
                    const int ih = kh * gqa_ratio + gi;

                    // Q: [D, N, n_heads, batch]. Offset to (ih, ib) head, then qs positions.
                    const float * Q_h = (const float *)((const char *)Q_data + ih * q_nb2 + ib * q_nb3)
                                        + qs * D;

                    // dO: [D, n_heads, N, batch]. Head stride = d_nb1, N stride = d_nb2.
                    // Offset to (ih, ib) head, then qs positions along dim 2 (N).
                    const float * dO_h = (const float *)((const char *)dO_data + ih * d_nb1 + ib * d_nb3)
                                         + qs * dO_lda;

                    // Mask: offset by qs rows and ks columns.
                    // mask_h row i is at (mask_h + i * mask_nb1_elems), column j at [j].
                    // For sequence: mask_seq points to row qs, column ks.
                    const float * mask_seq = nullptr;
                    if (mask_data) {
                        const int im2 = ih % (int)m_ne2;
                        const int im3 = ib % (int)m_ne3;
                        const float * mask_h = (const float *)((const char *)mask_data
                                               + im2 * m_nb2 + im3 * m_nb3);
                        // Offset: row qs (byte stride m_nb1) + column ks (element offset).
                        mask_seq = (const float *)((const char *)mask_h + (int64_t)qs * m_nb1) + ks;
                    }

                    const float slope = fattn_back_alibi_slope_host(max_bias, ih, n_heads);
                    const float beta_kv = (gi == 0) ? 0.0f : 1.0f;

                    // Gradient pointers offset to (head, batch) + sequence position.
                    float * dQ_h  = (float *)((char *)grad_q + ih * nbgq2 + ib * nbgq3) + qs * D;
                    float * dK_kh = (float *)((char *)grad_k + kh * nbgk2 + ib * nbgk3) + ks * D;
                    float * dV_kh = (float *)((char *)grad_v + kh * nbgv2 + ib * nbgv3) + ks * D;

                    // Softmax launch config for this sequence.
                    const int sm_blocks = (ql + softmax_threads - 1) / softmax_threads;

                    // Step 1: S = scale * Q_h^T @ K    [ql x kl]
                    // op(A) = Q_h^T: m=ql, k=D, lda=D
                    // op(B) = K:     k=D, n=kl, ldb=D
                    // C:             m=ql, n=kl, ldc=ql
                    CUBLAS_CHECK(cublasSgemm(handle,
                        CUBLAS_OP_T, CUBLAS_OP_N,
                        ql, kl, D,
                        &scale,
                        Q_h, D,
                        K_f32, D,
                        &zero,
                        S_buf, ql));

                    // Step 2: P = softmax(S + mask * slope)
                    // The softmax kernel reads mask row i as:
                    //   (float*)((char*)mask + i * mask_nb1) then [j] for j=0..kl-1.
                    // With mask_seq, row 0 maps to original row qs, column 0 maps to original column ks.
                    fattn_back_softmax_fwd<<<sm_blocks, softmax_threads, 0, stream>>>(
                        P_buf, S_buf, mask_seq, ql, kl, m_nb1, logit_softcap, slope);
                    CUDA_CHECK(cudaGetLastError());

                    // Step 3: gradP = dO_h^T @ V    [ql x kl]
                    // op(A) = dO_h^T: m=ql, k=D, lda=dO_lda
                    // op(B) = V:      k=D, n=kl, ldb=D
                    // C:              m=ql, n=kl, ldc=ql
                    CUBLAS_CHECK(cublasSgemm(handle,
                        CUBLAS_OP_T, CUBLAS_OP_N,
                        ql, kl, D,
                        &one,
                        dO_h, dO_lda,
                        V_f32, D,
                        &zero,
                        gradP_buf, ql));

                    // Step 4: dS = softmax_bwd(P, gradP, S)
                    fattn_back_softmax_bwd<<<sm_blocks, softmax_threads, 0, stream>>>(
                        dS_buf, P_buf, gradP_buf, S_buf, ql, kl, scale, logit_softcap);
                    CUDA_CHECK(cudaGetLastError());

                    // Step 5: dQ = K @ dS^T    [D x ql]
                    // op(A) = K:     m=D, k=kl, lda=D
                    // op(B) = dS^T:  k=kl, n=ql, ldb=ql (dS is ql x kl col-major)
                    // C:             m=D, n=ql, ldc=D
                    CUBLAS_CHECK(cublasSgemm(handle,
                        CUBLAS_OP_N, CUBLAS_OP_T,
                        D, ql, kl,
                        &one,
                        K_f32, D,
                        dS_buf, ql,
                        &zero,
                        dQ_h, D));

                    // Step 6: dK += Q @ dS    [D x kl]
                    // op(A) = Q:  m=D, k=ql, lda=D
                    // op(B) = dS: k=ql, n=kl, ldb=ql
                    // C:          m=D, n=kl, ldc=D
                    //
                    // GQA accumulation: beta_kv=0 for first head, 1 for rest.
                    // BUT for packed sequences, dK/dV are at offset ks*D into the
                    // gradient buffer which was zeroed by the caller. The first GQA head
                    // (gi==0) of the FIRST sequence touching this KV range writes with
                    // beta=0. Subsequent GQA heads (gi>0) accumulate with beta=1.
                    // Since sequences have non-overlapping KV ranges in block-diagonal
                    // packing, each KV position is written by exactly one sequence,
                    // so beta_kv based on gi alone is correct.
                    CUBLAS_CHECK(cublasSgemm(handle,
                        CUBLAS_OP_N, CUBLAS_OP_N,
                        D, kl, ql,
                        &one,
                        Q_h, D,
                        dS_buf, ql,
                        &beta_kv,
                        dK_kh, D));

                    // Step 7: dV += dO @ P    [D x kl]
                    // op(A) = dO: m=D, k=ql, lda=dO_lda
                    // op(B) = P:  k=ql, n=kl, ldb=ql
                    // C:          m=D, n=kl, ldc=D
                    CUBLAS_CHECK(cublasSgemm(handle,
                        CUBLAS_OP_N, CUBLAS_OP_N,
                        D, kl, ql,
                        &one,
                        dO_h, dO_lda,
                        P_buf, ql,
                        &beta_kv,
                        dV_kh, D));

                } // for gi (GQA query heads)
            } // for si (sequences)
        } // for kh (KV heads)
    } // for ib (batch)
}
