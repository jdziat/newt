#pragma once

#include "common.cuh"
#include "mma.cuh"
#include "fattn-swizzle.cuh"

// Compiler barrier to prevent optimizing away register initialization.
// NVIDIA PTX uses "+f" constraint; HIP/AMD has no equivalent, use memory clobber.
#if defined(GGML_USE_HIP)
#define GGML_CLOBBER_F32(x) asm volatile("" ::: "memory")
#else
#define GGML_CLOBBER_F32(x) asm volatile("" : "+f"(x))
#endif

// MMA-accelerated flash attention backward kernel (Turing+ / SM >= 75).
//
// Uses tensor core MMA for all matmuls:
//   S = Q @ K^T,  dP = dO @ V^T,  dQ = dS @ K,  dK = dS^T @ Q,  dV = P^T @ dO
//
// Single-pass fused kernel:
//   Phase A: iterate KV tiles to compute online softmax stats (max, sum) and Di = rowsum(P*dP)
//   Phase B: iterate KV tiles again with correct global softmax for P, dS, dQ, dK, dV
//            dK and dV are accumulated via atomicAdd (no temp buffers needed)
//
// Tile sizes: Br=64 (Q), Bc=64 (KV). Block = 256 threads = 8 warps.
// Warp decomposition: 2 warps per 16-row group, each warp handles 2 column-tiles of [16,16].

using namespace ggml_cuda_mma;

// Tile type aliases
using T_A_back = tile<16, 8, half2>;       // row-major MMA input A
using T_B_back = tile<16, 8, half2>;       // col-major MMA input B
using T_C_back = tile<16, 16, float>;      // F32 accumulator output (16x16)

// Layout constants
template<int D>
struct fattn_back_mma_layout {
    static constexpr int stride_h2 = D/2 + 4;  // half2 stride with padding (bank conflict avoidance)
    static constexpr int Br = 64;
    static constexpr int Bc = 64;
    static constexpr int nwarps = 8;
    static constexpr int block_size = nwarps * WARP_SIZE;
    static constexpr int D2 = D / 2;

    // Shared memory for Pass 1 (two-phase)
    // tile_Q + tile_dO + tile_K + tile_V + S_smem + max_buf + sum_buf + Di_buf + red_buf
    static constexpr size_t tile_Q_bytes  = Br * stride_h2 * sizeof(half2);
    static constexpr size_t tile_dO_bytes = Br * stride_h2 * sizeof(half2);
    static constexpr size_t tile_K_bytes  = Bc * stride_h2 * sizeof(half2);
    static constexpr size_t tile_V_bytes  = Bc * stride_h2 * sizeof(half2);
    static constexpr size_t S_smem_bytes  = Br * Bc * sizeof(float);
    static constexpr size_t stats_bytes   = (3 * Br + nwarps) * sizeof(float); // max, sum, Di, red
    static constexpr size_t pass1_shmem   = tile_Q_bytes + tile_dO_bytes + tile_K_bytes + tile_V_bytes + S_smem_bytes + stats_bytes;

    // Swizzled dS/P tile stride (half2 units) for fused dK/dV MMA in Phase B
    static constexpr int dSP_stride_h2 = Bc/2 + 4;
};

// Helper to read an MMA accumulator element through inline asm, preventing nvcc from
// reordering or optimizing the register read (Blackwell SM 12.0 codegen workaround).
static __device__ __forceinline__ float mma_reg_read(float v) {
#if defined(GGML_USE_HIP)
    return v;
#else
    float r;
    asm volatile("mov.f32 %0, %1;" : "=f"(r) : "f"(v));
    return r;
#endif
}

// =============================================================================
// Helper: Load K/V tile from global memory to shared memory
// =============================================================================
template<int D, int BLOCK_SIZE_T>
static __device__ __forceinline__ void fattn_back_load_kv_tile(
        half2 * tile_K, half2 * tile_V,
        const void * K, const void * V,
        const int kv_start, const int kv_count,
        const int ik2, const int ib, const bool kv_f16,
        const int64_t nbk1, const int64_t nbk2, const int64_t nbk3,
        const int64_t nbv1, const int64_t nbv2, const int64_t nbv3,
        const int tid) {
    constexpr int stride_h2 = fattn_back_mma_layout<D>::stride_h2;
    constexpr int Bc = fattn_back_mma_layout<D>::Bc;
    constexpr int D2 = fattn_back_mma_layout<D>::D2;

    if (kv_f16) {
        for (int idx = tid; idx < kv_count * D2; idx += BLOCK_SIZE_T) {
            const int r = idx / D2, c = idx % D2;
            tile_K[swizzle_h2(r * stride_h2 + c)] = ((const half2 *)((const char *)K + (kv_start + r) * nbk1 + ik2 * nbk2 + ib * nbk3))[c];
        }
        for (int idx = tid; idx < kv_count * D2; idx += BLOCK_SIZE_T) {
            const int r = idx / D2, c = idx % D2;
            tile_V[swizzle_h2(r * stride_h2 + c)] = ((const half2 *)((const char *)V + (kv_start + r) * nbv1 + ik2 * nbv2 + ib * nbv3))[c];
        }
    } else {
        for (int idx = tid; idx < kv_count * D2; idx += BLOCK_SIZE_T) {
            const int r = idx / D2, c = idx % D2;
            const float * k_row = (const float *)((const char *)K + (kv_start + r) * nbk1 + ik2 * nbk2 + ib * nbk3);
            tile_K[swizzle_h2(r * stride_h2 + c)] = make_half2(k_row[c * 2], k_row[c * 2 + 1]);
        }
        for (int idx = tid; idx < kv_count * D2; idx += BLOCK_SIZE_T) {
            const int r = idx / D2, c = idx % D2;
            const float * v_row = (const float *)((const char *)V + (kv_start + r) * nbv1 + ik2 * nbv2 + ib * nbv3);
            tile_V[swizzle_h2(r * stride_h2 + c)] = make_half2(v_row[c * 2], v_row[c * 2 + 1]);
        }
    }
    // Zero-pad K and V (swizzled)
    for (int idx = tid; idx < (Bc - kv_count) * D2; idx += BLOCK_SIZE_T) {
        tile_K[swizzle_h2((kv_count + idx / D2) * stride_h2 + idx % D2)] = make_half2(0.0f, 0.0f);
        tile_V[swizzle_h2((kv_count + idx / D2) * stride_h2 + idx % D2)] = make_half2(0.0f, 0.0f);
    }
}

// =============================================================================
// Helper: Load K tile only (skip V) — used in Phase A when Di is precomputed from O
// =============================================================================
template<int D, int BLOCK_SIZE_T>
static __device__ __forceinline__ void fattn_back_load_k_tile(
        half2 * tile_K,
        const void * K,
        const int kv_start, const int kv_count,
        const int ik2, const int ib, const bool kv_f16,
        const int64_t nbk1, const int64_t nbk2, const int64_t nbk3,
        const int tid) {
    constexpr int stride_h2 = fattn_back_mma_layout<D>::stride_h2;
    constexpr int Bc = fattn_back_mma_layout<D>::Bc;
    constexpr int D2 = fattn_back_mma_layout<D>::D2;

    if (kv_f16) {
        for (int idx = tid; idx < kv_count * D2; idx += BLOCK_SIZE_T) {
            const int r = idx / D2, c = idx % D2;
            tile_K[swizzle_h2(r * stride_h2 + c)] = ((const half2 *)((const char *)K + (kv_start + r) * nbk1 + ik2 * nbk2 + ib * nbk3))[c];
        }
    } else {
        for (int idx = tid; idx < kv_count * D2; idx += BLOCK_SIZE_T) {
            const int r = idx / D2, c = idx % D2;
            const float * k_row = (const float *)((const char *)K + (kv_start + r) * nbk1 + ik2 * nbk2 + ib * nbk3);
            tile_K[swizzle_h2(r * stride_h2 + c)] = make_half2(k_row[c * 2], k_row[c * 2 + 1]);
        }
    }
    // Zero-pad K (swizzled)
    for (int idx = tid; idx < (Bc - kv_count) * D2; idx += BLOCK_SIZE_T) {
        tile_K[swizzle_h2((kv_count + idx / D2) * stride_h2 + idx % D2)] = make_half2(0.0f, 0.0f);
    }
}

// =============================================================================
// Helper: Compute S = Q @ K^T via MMA and store to S_smem with scale + softcap
// Also sets padding positions to -INFINITY and applies mask
// =============================================================================
template<int D, int BLOCK_SIZE_T, bool use_fp8 = false>
static __device__ __forceinline__ void fattn_back_compute_S(
        float * S_smem, const half2 * tile_Q, const half2 * tile_K,
        const float * mask, const int q_start, const int q_count,
        const int kv_start, const int kv_count,
        const int iq2, const int ib,
        const int64_t mask_nb1, const int64_t mask_nb2, const int64_t mask_nb3,
        const int64_t mask_ne2, const int64_t mask_ne3,
        const float scale, const float max_bias, const float slope,
        const float logit_softcap,
        const int row_off, const int col_off, const int tid) {
    constexpr int stride_h2 = fattn_back_mma_layout<D>::stride_h2;
    constexpr int Br = fattn_back_mma_layout<D>::Br;
    constexpr int Bc = fattn_back_mma_layout<D>::Bc;
    constexpr int D2 = fattn_back_mma_layout<D>::D2;

    // S = Q @ K^T via MMA
    T_C_back S_C[2];
    #pragma unroll
    for (int ct = 0; ct < 2; ++ct) {
        #pragma unroll
        for (int l = 0; l < T_C_back::ne; ++l) {
            S_C[ct].x[l] = 0.0f;
            GGML_CLOBBER_F32(S_C[ct].x[l]);
        }
    }

    if constexpr (use_fp8) {
#ifdef FP8_MMA_AVAILABLE
        // FP8 E4M3 path: K step = 16 half2 = 32 FP8 (m16n8k32), swizzled reads
        constexpr int FP8_K_H2 = 16;
        constexpr int FP8_ALIGNED = (D2 / FP8_K_H2) * FP8_K_H2;

        #pragma unroll
        for (int k = 0; k < FP8_ALIGNED; k += FP8_K_H2) {
            tile<16, 8, int> Q_A;
            load_fp8_A_from_h2_swizzled(Q_A, tile_Q, row_off, k, stride_h2);
            #pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
                tile<8, 8, int> K_B0, K_B1;
                load_fp8_B_from_h2_swizzled(K_B0, tile_K, col_off + ct*16 + 0, k, stride_h2);
                load_fp8_B_from_h2_swizzled(K_B1, tile_K, col_off + ct*16 + 8, k, stride_h2);
                mma_fp8(S_C[ct], Q_A, K_B0, K_B1);
            }
        }

        // F16 tail for D not divisible by 32
        #pragma unroll
        for (int k = FP8_ALIGNED; k < D2; k += T_A_back::J) {
            T_A_back Q_A;
            load_ldmatrix_swizzled(Q_A, tile_Q, row_off, k, stride_h2);
            #pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
                T_B_back K_B;
                load_ldmatrix_swizzled(K_B, tile_K, col_off + ct * 16, k, stride_h2);
                mma(S_C[ct], Q_A, K_B);
            }
        }
#endif // FP8_MMA_AVAILABLE
    } else {
        #pragma unroll
        for (int k = 0; k < D2; k += T_A_back::J) {
            T_A_back Q_A;
            load_ldmatrix_swizzled(Q_A, tile_Q, row_off, k, stride_h2);
            #pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
                T_B_back K_B;
                load_ldmatrix_swizzled(K_B, tile_K, col_off + ct * 16, k, stride_h2);
                mma(S_C[ct], Q_A, K_B);
            }
        }
    }

    // Store to S_smem: read via mma_reg_read, apply scale + softcap, store to local float, write to shmem
    #pragma unroll
    for (int ct = 0; ct < 2; ++ct) {
        #pragma unroll
        for (int l = 0; l < T_C_back::ne; ++l) {
            float val = mma_reg_read(S_C[ct].x[l]) * scale;
            if (logit_softcap != 0.0f) {
                val = logit_softcap * tanhf(val / logit_softcap);
            }
            const int i = row_off + T_C_back::get_i(l);
            const int j = col_off + ct * 16 + T_C_back::get_j(l);
            S_smem[i * Bc + j] = val;
        }
    }
    __syncthreads();

    // Set padding positions to -INFINITY and apply mask + ALiBi
    for (int idx = tid; idx < Br * Bc; idx += BLOCK_SIZE_T) {
        const int qi = idx / Bc;
        const int ki = idx % Bc;
        if (qi >= q_count || ki >= kv_count) {
            S_smem[idx] = -INFINITY;
        } else if (mask) {
            const int im2 = iq2 % (int)mask_ne2;
            const int im3 = ib  % (int)mask_ne3;
            const float * mask_row = (const float *)((const char *)mask +
                (q_start + qi) * mask_nb1 + im2 * mask_nb2 + im3 * mask_nb3);
            float mv = mask_row[kv_start + ki];
            if (max_bias > 0.0f) mv *= slope;
            S_smem[idx] += mv;
        }
    }
    __syncthreads();
}

// =============================================================================
// Helper: Compute dP = dO @ V^T via MMA (result stays in registers)
// =============================================================================
template<int D, bool use_fp8 = false>
static __device__ __forceinline__ void fattn_back_compute_dP(
        T_C_back dP_C[2],
        const half2 * tile_dO, const half2 * tile_V,
        const int row_off, const int col_off) {
    constexpr int stride_h2 = fattn_back_mma_layout<D>::stride_h2;
    constexpr int D2 = fattn_back_mma_layout<D>::D2;

    #pragma unroll
    for (int ct = 0; ct < 2; ++ct) {
        #pragma unroll
        for (int l = 0; l < T_C_back::ne; ++l) {
            dP_C[ct].x[l] = 0.0f;
            GGML_CLOBBER_F32(dP_C[ct].x[l]);
        }
    }

    if constexpr (use_fp8) {
#ifdef FP8_MMA_AVAILABLE
        // FP8 E4M3 path: K step = 16 half2 = 32 FP8 (m16n8k32)
        constexpr int FP8_K_H2 = 16;
        constexpr int FP8_ALIGNED = (D2 / FP8_K_H2) * FP8_K_H2;

        #pragma unroll
        for (int k = 0; k < FP8_ALIGNED; k += FP8_K_H2) {
            tile<16, 8, int> dO_A;
            load_fp8_A_from_h2_swizzled(dO_A, tile_dO, row_off, k, stride_h2);
            #pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
                tile<8, 8, int> V_B0, V_B1;
                load_fp8_B_from_h2_swizzled(V_B0, tile_V, col_off + ct*16 + 0, k, stride_h2);
                load_fp8_B_from_h2_swizzled(V_B1, tile_V, col_off + ct*16 + 8, k, stride_h2);
                mma_fp8(dP_C[ct], dO_A, V_B0, V_B1);
            }
        }

        // F16 tail for D not divisible by 32
        #pragma unroll
        for (int k = FP8_ALIGNED; k < D2; k += T_A_back::J) {
            T_A_back dO_A;
            load_ldmatrix_swizzled(dO_A, tile_dO, row_off, k, stride_h2);
            #pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
                T_B_back V_B;
                load_ldmatrix_swizzled(V_B, tile_V, col_off + ct * 16, k, stride_h2);
                mma(dP_C[ct], dO_A, V_B);
            }
        }
#endif // FP8_MMA_AVAILABLE
    } else {
        #pragma unroll
        for (int k = 0; k < D2; k += T_A_back::J) {
            T_A_back dO_A;
            load_ldmatrix_swizzled(dO_A, tile_dO, row_off, k, stride_h2);
            #pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
                T_B_back V_B;
                load_ldmatrix_swizzled(V_B, tile_V, col_off + ct * 16, k, stride_h2);
                mma(dP_C[ct], dO_A, V_B);
            }
        }
    }
}


// =============================================================================
// Pass 1: Q-parallel MMA kernel (two-phase)
// Grid: ceil(N/Br) * n_heads * batch
// Each block handles Br=64 query positions.
//   Phase A: iterate KV tiles → online softmax stats (max, sum) + Di accumulation
//   Phase B: iterate KV tiles → correct P, dS, dQ, store dS/P to temp
// =============================================================================
template<int D, int BLOCK_SIZE_T, bool use_fp8 = false>
static __global__ void flash_attn_back_mma_pass1_kernel(
        const float * __restrict__ Q,
        const float * __restrict__ dO,
        const void  * __restrict__ K,
        const void  * __restrict__ V,
        const float * __restrict__ mask,
        float * __restrict__ grad_q,
        float * __restrict__ grad_k,
        float * __restrict__ grad_v,
        const int N, const int M,
        const int n_heads, const int n_heads_kv,
        const bool kv_f16,
        const int64_t nbq1, const int64_t nbq2, const int64_t nbq3,
        const int64_t nbk1, const int64_t nbk2, const int64_t nbk3,
        const int64_t nbv1, const int64_t nbv2, const int64_t nbv3,
        const int64_t nbd1, const int64_t nbd2, const int64_t nbd3,
        const int64_t mask_nb1, const int64_t mask_nb2, const int64_t mask_nb3,
        const int64_t mask_ne2, const int64_t mask_ne3,
        const int64_t nbgq1, const int64_t nbgq2, const int64_t nbgq3,
        const int64_t nbgk1, const int64_t nbgk2, const int64_t nbgk3,
        const int64_t nbgv2, const int64_t nbgv3,
        const float scale, const float max_bias, const float logit_softcap,
        const int * __restrict__ kv_bounds,
        const float * __restrict__ fwd_output,
        const int64_t O_nb1, const int64_t O_nb2, const int64_t O_nb3,
        const float * __restrict__ lse_data,
        const int * __restrict__ dO_amax_bits) {
#if !defined(TURING_MMA_AVAILABLE)
    GGML_UNUSED(Q); GGML_UNUSED(dO); GGML_UNUSED(K); GGML_UNUSED(V); GGML_UNUSED(mask);
    GGML_UNUSED(grad_q); GGML_UNUSED(grad_k); GGML_UNUSED(grad_v);
    GGML_UNUSED(N); GGML_UNUSED(M); GGML_UNUSED(n_heads); GGML_UNUSED(n_heads_kv); GGML_UNUSED(kv_f16);
    GGML_UNUSED(nbq1); GGML_UNUSED(nbq2); GGML_UNUSED(nbq3);
    GGML_UNUSED(nbk1); GGML_UNUSED(nbk2); GGML_UNUSED(nbk3);
    GGML_UNUSED(nbv1); GGML_UNUSED(nbv2); GGML_UNUSED(nbv3);
    GGML_UNUSED(nbd1); GGML_UNUSED(nbd2); GGML_UNUSED(nbd3);
    GGML_UNUSED(mask_nb1); GGML_UNUSED(mask_nb2); GGML_UNUSED(mask_nb3);
    GGML_UNUSED(mask_ne2); GGML_UNUSED(mask_ne3);
    GGML_UNUSED(nbgq1); GGML_UNUSED(nbgq2); GGML_UNUSED(nbgq3);
    GGML_UNUSED(nbgk1); GGML_UNUSED(nbgk2); GGML_UNUSED(nbgk3);
    GGML_UNUSED(nbgv2); GGML_UNUSED(nbgv3);
    GGML_UNUSED(scale); GGML_UNUSED(max_bias); GGML_UNUSED(logit_softcap);
    GGML_UNUSED(kv_bounds);
    GGML_UNUSED(fwd_output); GGML_UNUSED(O_nb1); GGML_UNUSED(O_nb2); GGML_UNUSED(O_nb3);
    GGML_UNUSED(lse_data); GGML_UNUSED(dO_amax_bits);
    NO_DEVICE_CODE;
    return;
#else
    using layout = fattn_back_mma_layout<D>;
    constexpr int Br = layout::Br;
    constexpr int Bc = layout::Bc;
    constexpr int stride_h2 = layout::stride_h2;
    constexpr int D2 = layout::D2;

    const int n_q_tiles = (N + Br - 1) / Br;

    // Block -> (batch, head, q_tile) mapping
    const int linear_idx = blockIdx.x;
    const int ib     = linear_idx / (n_q_tiles * n_heads);
    const int rem    = linear_idx % (n_q_tiles * n_heads);
    const int iq2    = rem / n_q_tiles;
    const int q_tile = rem % n_q_tiles;
    const int q_start = q_tile * Br;
    const int q_end   = min(q_start + Br, N);
    const int q_count = q_end - q_start;

    const int ik2 = iq2 / (n_heads / n_heads_kv);
    const int tid = threadIdx.y * WARP_SIZE + threadIdx.x;

    // dO is fed to the F16 tensor cores. Training gradients are routinely 1e-4..1e-7, which is subnormal or zero in
    // F16, so dO is multiplied by a power of two gs (max|dO| * gs in [0.5, 1)). Everything that is linear in dO
    // (dP, dS, and through them dQ/dK; dV) then carries a factor gs that is removed again on the way out (inv_gs).
    // Di must carry the same factor so that dP - Di stays consistent.
    float gs = 1.0f;
    {
        const float amax = __int_as_float(*dO_amax_bits);
        if (amax > 0.0f && isfinite(amax)) {
            int e;
            frexpf(amax, &e);
            gs = ldexpf(1.0f, -e);
        }
    }
    const float inv_gs = 1.0f / gs;

    // Load KV bounds for this Q-tile for block-diagonal tile-skipping
    int kv_lo = 0, kv_hi = M;
    if (kv_bounds) {
        kv_lo = kv_bounds[ib * n_q_tiles * 2 + q_tile * 2 + 0];
        kv_hi = kv_bounds[ib * n_q_tiles * 2 + q_tile * 2 + 1];
    }

    // Shared memory layout
    extern __shared__ char smem_raw[];
    half2 * tile_Q  = (half2 *)(smem_raw);
    half2 * tile_dO = tile_Q  + Br * stride_h2;
    half2 * tile_K  = tile_dO + Br * stride_h2;
    half2 * tile_V  = tile_K  + Bc * stride_h2;
    float * S_smem  = (float *)(tile_V + Bc * stride_h2);
    float * max_buf = S_smem + Br * Bc;          // [Br] running row max
    float * sum_buf = max_buf + Br;               // [Br] running row sum (then inv_sum)
    float * Di_buf  = sum_buf + Br;               // [Br] running Di (unnormalized, then final)
    float * red_buf = Di_buf + Br;                // [nwarps] reduction scratch

    GGML_UNUSED(red_buf);

    // Warp decomposition
    const int row_off = (threadIdx.y / 2) * 16;
    const int col_off = (threadIdx.y % 2) * 32;

    // Load Q[Br, D] -> tile_Q (F32 -> F16, swizzled)
    for (int idx = tid; idx < q_count * D2; idx += BLOCK_SIZE_T) {
        const int r = idx / D2, c = idx % D2;
        const float * q_row = (const float *)((const char *)Q +
            (q_start + r) * nbq1 + iq2 * nbq2 + ib * nbq3);
        tile_Q[swizzle_h2(r * stride_h2 + c)] = make_half2(q_row[c * 2], q_row[c * 2 + 1]);
    }
    for (int idx = tid; idx < (Br - q_count) * D2; idx += BLOCK_SIZE_T) {
        tile_Q[swizzle_h2((q_count + idx / D2) * stride_h2 + idx % D2)] = make_half2(0.0f, 0.0f);
    }

    // Load dO[Br, D] -> tile_dO (F32 -> F16, swizzled)
    for (int idx = tid; idx < q_count * D2; idx += BLOCK_SIZE_T) {
        const int r = idx / D2, c = idx % D2;
        const float * do_row = (const float *)((const char *)dO +
            iq2 * nbd1 + (q_start + r) * nbd2 + ib * nbd3);
        tile_dO[swizzle_h2(r * stride_h2 + c)] = make_half2(do_row[c * 2] * gs, do_row[c * 2 + 1] * gs);
    }
    for (int idx = tid; idx < (Br - q_count) * D2; idx += BLOCK_SIZE_T) {
        tile_dO[swizzle_h2((q_count + idx / D2) * stride_h2 + idx % D2)] = make_half2(0.0f, 0.0f);
    }

    // ALiBi slope
    float slope = 1.0f;
    if (max_bias > 0.0f) {
        const uint32_t n_head_log2 = 1u << (uint32_t) floorf(log2f((float) n_heads));
        const float m0 = powf(2.0f, -max_bias / (float) n_head_log2);
        const float m1 = powf(2.0f, -max_bias / 2.0f / (float) n_head_log2);
        const uint32_t h = (uint32_t) iq2;
        slope = (h < n_head_log2)
            ? powf(m0, (float)(h + 1))
            : powf(m1, (float)(2 * (h - n_head_log2) + 1));
    }

    // Initialize softmax stats
    for (int qi = tid; qi < Br; qi += BLOCK_SIZE_T) {
        max_buf[qi] = -INFINITY;
        sum_buf[qi] = 0.0f;
        Di_buf[qi]  = 0.0f;
    }

    // When forward output O is available, precompute Di = rowsum(dO * O) directly.
    // This eliminates the dP MMA, V tile load, and Di row-reduction from Phase A.
    const bool have_fwd_output = (fwd_output != nullptr);
    const bool have_lse = (lse_data != nullptr);
    const bool skip_phase_a = have_fwd_output && have_lse;
    if (have_fwd_output) {
        for (int qi = tid; qi < q_count; qi += BLOCK_SIZE_T) {
            const float * o_row = (const float *)((const char *)fwd_output +
                iq2 * O_nb1 + (q_start + qi) * O_nb2 + ib * O_nb3);
            const float * do_row = (const float *)((const char *)dO +
                iq2 * nbd1 + (q_start + qi) * nbd2 + ib * nbd3);
            float di = 0.0f;
            for (int dd = 0; dd < D; ++dd) {
                di += do_row[dd] * o_row[dd];
            }
            Di_buf[qi] = di * gs;
        }
    }

    __syncthreads();

    // When LSE is available from the forward pass, load it into max_buf
    // and skip Phase A entirely. P = exp(S - LSE) replaces exp(S - max) * inv_sum.
    if (skip_phase_a) {
        for (int qi = tid; qi < Br; qi += BLOCK_SIZE_T) {
            if (qi < q_count) {
                // LSE index: (batch * N + position) * n_heads + head
                const int lse_idx = (ib * N + (q_start + qi)) * n_heads + iq2;
                max_buf[qi] = lse_data[lse_idx];
            } else {
                max_buf[qi] = -INFINITY;
            }
        }
        __syncthreads();
    }

    // =========================================================================
    // Phase A: Iterate KV tiles to compute online softmax stats (+ Di if no O)
    // =========================================================================
    if (!skip_phase_a)
    for (int kv_start = kv_lo; kv_start < kv_hi; kv_start += Bc) {
        const int kv_end   = min(kv_start + Bc, M);
        const int kv_count = kv_end - kv_start;

        // Load K tile (always needed for S computation).
        // Load V tile only when Di must be computed via dP MMA (no forward output).
        if (have_fwd_output) {
            fattn_back_load_k_tile<D, BLOCK_SIZE_T>(
                tile_K, K, kv_start, kv_count, ik2, ib, kv_f16,
                nbk1, nbk2, nbk3, tid);
        } else {
            fattn_back_load_kv_tile<D, BLOCK_SIZE_T>(
                tile_K, tile_V, K, V, kv_start, kv_count, ik2, ib, kv_f16,
                nbk1, nbk2, nbk3, nbv1, nbv2, nbv3, tid);
        }
        __syncthreads();

        // Compute S = Q @ K^T with scale + softcap + mask → S_smem
        fattn_back_compute_S<D, BLOCK_SIZE_T, use_fp8>(
            S_smem, tile_Q, tile_K, mask, q_start, q_count, kv_start, kv_count,
            iq2, ib, mask_nb1, mask_nb2, mask_nb3, mask_ne2, mask_ne3,
            scale, max_bias, slope, logit_softcap, row_off, col_off, tid);
        // S_smem now has scaled+masked S values, padding positions are -INFINITY

        // Update running max and sum per Q row (online softmax)
        for (int qi = tid; qi < Br; qi += BLOCK_SIZE_T) {
            float tile_max = -INFINITY;
            for (int ki = 0; ki < Bc; ++ki) {
                tile_max = fmaxf(tile_max, S_smem[qi * Bc + ki]);
            }

            const float old_max = max_buf[qi];
            const float new_max = fmaxf(old_max, tile_max);
            // A row that is fully masked (or is tile padding) so far has new_max == -inf; exp(-inf - -inf) is NaN
            // and would poison the row's softmax stats, so such a row keeps sum 0.
            const bool  row_live   = new_max != -INFINITY;
            const float correction = row_live ? expf(old_max - new_max) : 1.0f;

            float tile_sum = 0.0f;
            if (row_live) {
                for (int ki = 0; ki < Bc; ++ki) {
                    tile_sum += expf(S_smem[qi * Bc + ki] - new_max);
                }
            }

            sum_buf[qi] = sum_buf[qi] * correction + tile_sum;
            if (!have_fwd_output) {
                Di_buf[qi] = Di_buf[qi] * correction;  // rescale previous Di contributions
            }
            max_buf[qi] = new_max;
        }
        __syncthreads();

        // When no forward output: compute dP = dO @ V^T, accumulate Di
        if (!have_fwd_output) {
            T_C_back dP_C[2];
            fattn_back_compute_dP<D, use_fp8>(dP_C, tile_dO, tile_V, row_off, col_off);

            // Write exp(S - max) * dP to S_smem for Di row-reduction
            #pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
                #pragma unroll
                for (int l = 0; l < T_C_back::ne; ++l) {
                    const int i = row_off + T_C_back::get_i(l);
                    const int j = col_off + ct * 16 + T_C_back::get_j(l);
                    const float s_val = S_smem[i * Bc + j];
                    const float p_unnorm = s_val == -INFINITY ? 0.0f : expf(s_val - max_buf[i]);
                    S_smem[i * Bc + j] = p_unnorm * mma_reg_read(dP_C[ct].x[l]);
                }
            }
            __syncthreads();

            // Row-reduce to accumulate Di
            for (int qi = tid; qi < Br; qi += BLOCK_SIZE_T) {
                float di_tile = 0.0f;
                for (int ki = 0; ki < Bc; ++ki) {
                    di_tile += S_smem[qi * Bc + ki];
                }
                Di_buf[qi] += di_tile;
            }
            __syncthreads();
        }
    } // end Phase A KV loop

    // Finalize: store inv_sum in sum_buf. Di normalization only needed for legacy path.
    if (!skip_phase_a) {
        for (int qi = tid; qi < Br; qi += BLOCK_SIZE_T) {
            const float inv_sum = (sum_buf[qi] > 0.0f) ? (1.0f / sum_buf[qi]) : 0.0f;
            if (!have_fwd_output) {
                Di_buf[qi] *= inv_sum;
            }
            sum_buf[qi]  = inv_sum;  // reuse sum_buf as inv_sum for Phase B
        }
        __syncthreads();
    }

    // =========================================================================
    // Phase B: Iterate KV tiles with correct softmax → P, dS, dQ + fused dK/dV
    // =========================================================================
    constexpr int dQ_tiles = D / 16;
    T_C_back dQ_acc[dQ_tiles];
    #pragma unroll
    for (int t = 0; t < dQ_tiles; ++t) {
        #pragma unroll
        for (int l = 0; l < T_C_back::ne; ++l) {
            dQ_acc[t].x[l] = 0.0f;
            GGML_CLOBBER_F32(dQ_acc[t].x[l]);
        }
    }

    for (int kv_start = kv_lo; kv_start < kv_hi; kv_start += Bc) {
        const int kv_end   = min(kv_start + Bc, M);
        const int kv_count = kv_end - kv_start;

        // Reload K and V tiles
        fattn_back_load_kv_tile<D, BLOCK_SIZE_T>(
            tile_K, tile_V, K, V, kv_start, kv_count, ik2, ib, kv_f16,
            nbk1, nbk2, nbk3, nbv1, nbv2, nbv3, tid);
        __syncthreads();

        // Recompute S = Q @ K^T with scale + softcap + mask → S_smem
        fattn_back_compute_S<D, BLOCK_SIZE_T, use_fp8>(
            S_smem, tile_Q, tile_K, mask, q_start, q_count, kv_start, kv_count,
            iq2, ib, mask_nb1, mask_nb2, mask_nb3, mask_ne2, mask_ne3,
            scale, max_bias, slope, logit_softcap, row_off, col_off, tid);

        // Compute correct P using softmax stats
        for (int idx = tid; idx < Br * Bc; idx += BLOCK_SIZE_T) {
            const int qi = idx / Bc;
            const float s_val = S_smem[idx];
            if (s_val == -INFINITY) {
                // masked / padded position: P = 0 exactly (exp(-inf - -inf) would be NaN for padded or fully
                // masked rows, and NaN * 0 in the dK/dV MMAs would poison every KV row of the tile)
                S_smem[idx] = 0.0f;
            } else if (skip_phase_a) {
                // P = exp(S - LSE) — direct from forward's LSE stored in max_buf
                S_smem[idx] = expf(s_val - max_buf[qi]);
            } else {
                // P = exp(S - max) * inv_sum — from Phase A's online softmax stats
                S_smem[idx] = expf(s_val - max_buf[qi]) * sum_buf[qi];
            }
        }
        __syncthreads();
        // S_smem now contains correct P values

        // Reload P into register tiles
        T_C_back P_C[2];
        #pragma unroll
        for (int ct = 0; ct < 2; ++ct) {
            #pragma unroll
            for (int l = 0; l < T_C_back::ne; ++l) {
                const int i = row_off + T_C_back::get_i(l);
                const int j = col_off + ct * 16 + T_C_back::get_j(l);
                P_C[ct].x[l] = S_smem[i * Bc + j];
            }
        }

        // The dS tile written below reuses S_smem with a different (half, stride 72) layout, so its rows overlap the
        // float P elements other warps are still loading into P_C; every warp must finish reading P first.
        __syncthreads();

        // Compute dP = dO @ V^T (recompute)
        T_C_back dP_C[2];
        fattn_back_compute_dP<D, use_fp8>(dP_C, tile_dO, tile_V, row_off, col_off);

        // dS = P * (dP - Di) * scale
        T_C_back dS_C[2];
        #pragma unroll
        for (int ct = 0; ct < 2; ++ct) {
            #pragma unroll
            for (int l = 0; l < T_C_back::ne; ++l) {
                const int i = row_off + T_C_back::get_i(l);
                dS_C[ct].x[l] = P_C[ct].x[l] * (mma_reg_read(dP_C[ct].x[l]) - Di_buf[i]) * scale;
            }
        }

        // dQ += dS @ K via MMA
        // Write dS to S_smem as half for MMA loading (non-swizzled layout for load_ldmatrix)
        constexpr int dS_stride_h2 = Bc / 2 + 4;
        half2 * dS_h2 = (half2 *)S_smem;

        #pragma unroll
        for (int ct = 0; ct < 2; ++ct) {
            #pragma unroll
            for (int l = 0; l < T_C_back::ne; ++l) {
                const int i = row_off + T_C_back::get_i(l);
                const int j = col_off + ct * 16 + T_C_back::get_j(l);
                ((half *)dS_h2)[i * (dS_stride_h2 * 2) + j] = __float2half(dS_C[ct].x[l]);
            }
        }
        __syncthreads();

        // dQ[my_16_rows, D] += dS[my_16_rows, Bc] @ K[Bc, D]
        // Note: B = K uses transposed load (ldmatrix_trans). FP8 transposed loads have
        // severe shared memory bank conflicts (4-way) that negate the 2x MMA speedup,
        // so this matmul always uses F16 MMA regardless of use_fp8.
        #pragma unroll
        for (int d = 0; d < D2; d += T_B_back::J) {
            T_C_back dQ_local;
            #pragma unroll
            for (int l = 0; l < T_C_back::ne; ++l) {
                dQ_local.x[l] = 0.0f;
                GGML_CLOBBER_F32(dQ_local.x[l]);
            }

            #pragma unroll
            for (int bc = 0; bc < Bc / 2; bc += T_A_back::J) {
                T_A_back dS_A;
                load_ldmatrix(dS_A, dS_h2 + row_off * dS_stride_h2 + bc, dS_stride_h2);

                T_B_back K_B;
                load_ldmatrix_trans_swizzled(K_B, tile_K, bc * 2, d, stride_h2);

                mma(dQ_local, dS_A, K_B);
            }

            const int d_tile = d / T_B_back::J;
            #pragma unroll
            for (int l = 0; l < T_C_back::ne; ++l) {
                dQ_acc[d_tile].x[l] += mma_reg_read(dQ_local.x[l]) * inv_gs;
            }
        }

        // ---- Fused dK: re-store dS with swizzle, then MMA dS^T @ Q → atomicAdd ----
        __syncthreads();

        {
            constexpr int dSP_stride_h2 = layout::dSP_stride_h2;
            half * dS_sw = (half *)S_smem;

            #pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
                #pragma unroll
                for (int l = 0; l < T_C_back::ne; ++l) {
                    const int qi = row_off + T_C_back::get_i(l);
                    const int ki = col_off + ct * 16 + T_C_back::get_j(l);
                    dS_sw[swizzle_h2(qi * dSP_stride_h2 + ki / 2) * 2 + (ki % 2)]
                        = __float2half(dS_C[ct].x[l]);
                }
            }
        }
        __syncthreads();

        // dK[ki, di] += dS^T[ki, qi] @ Q[qi, di]  via atomicAdd
        {
            constexpr int dSP_stride_h2 = layout::dSP_stride_h2;

            #pragma unroll
            for (int d = 0; d < D2; d += T_B_back::J) {
                T_C_back dK_local;
                #pragma unroll
                for (int l = 0; l < T_C_back::ne; ++l) dK_local.x[l] = 0.0f;

                #pragma unroll
                for (int q_step = 0; q_step < Br; q_step += 16) {
                    T_A_back dSt_A;
                    load_ldmatrix_trans_swizzled(dSt_A, (half2 *)S_smem, q_step, row_off / 2, dSP_stride_h2);

                    T_B_back Q_B;
                    load_ldmatrix_trans_swizzled(Q_B, tile_Q, q_step, d, stride_h2);

                    mma(dK_local, dSt_A, Q_B);
                }

                if (threadIdx.y % 2 == 0) {
                    #pragma unroll
                    for (int l = 0; l < T_C_back::ne; ++l) {
                        const int ki = row_off + T_C_back::get_i(l);
                        const int di = (d / T_B_back::J) * 16 + T_C_back::get_j(l);
                        if (ki < kv_count && di < D) {
                            float * gk = (float *)((char *)grad_k +
                                (kv_start + ki) * nbgk1 + ik2 * nbgk2 + ib * nbgk3);
                            atomicAdd(&gk[di], mma_reg_read(dK_local.x[l]) * inv_gs);
                        }
                    }
                }
            }
        }

        // ---- Fused dV: store P with swizzle, then MMA P^T @ dO → atomicAdd ----
        __syncthreads();

        {
            constexpr int dSP_stride_h2 = layout::dSP_stride_h2;
            half * P_sw = (half *)S_smem;

            #pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
                #pragma unroll
                for (int l = 0; l < T_C_back::ne; ++l) {
                    const int qi = row_off + T_C_back::get_i(l);
                    const int ki = col_off + ct * 16 + T_C_back::get_j(l);
                    P_sw[swizzle_h2(qi * dSP_stride_h2 + ki / 2) * 2 + (ki % 2)]
                        = __float2half(P_C[ct].x[l]);
                }
            }
        }
        __syncthreads();

        // dV[ki, di] += P^T[ki, qi] @ dO[qi, di]  via atomicAdd
        {
            constexpr int dSP_stride_h2 = layout::dSP_stride_h2;

            #pragma unroll
            for (int d = 0; d < D2; d += T_B_back::J) {
                T_C_back dV_local;
                #pragma unroll
                for (int l = 0; l < T_C_back::ne; ++l) dV_local.x[l] = 0.0f;

                #pragma unroll
                for (int q_step = 0; q_step < Br; q_step += 16) {
                    T_A_back Pt_A;
                    load_ldmatrix_trans_swizzled(Pt_A, (half2 *)S_smem, q_step, row_off / 2, dSP_stride_h2);

                    T_B_back dO_B;
                    load_ldmatrix_trans_swizzled(dO_B, tile_dO, q_step, d, stride_h2);

                    mma(dV_local, Pt_A, dO_B);
                }

                if (threadIdx.y % 2 == 0) {
                    #pragma unroll
                    for (int l = 0; l < T_C_back::ne; ++l) {
                        const int ki = row_off + T_C_back::get_i(l);
                        const int di = (d / T_B_back::J) * 16 + T_C_back::get_j(l);
                        if (ki < kv_count && di < D) {
                            float * gv = (float *)((char *)grad_v +
                                (kv_start + ki) * D * (int64_t)sizeof(float) + ik2 * nbgv2 + ib * nbgv3);
                            atomicAdd(&gv[di], mma_reg_read(dV_local.x[l]) * inv_gs);
                        }
                    }
                }
            }
        }

        __syncthreads();
    } // end Phase B KV loop

    // Write dQ to global memory
    if (threadIdx.y % 2 == 0) {
        #pragma unroll
        for (int d_tile = 0; d_tile < dQ_tiles; ++d_tile) {
            #pragma unroll
            for (int l = 0; l < T_C_back::ne; ++l) {
                const int qi = row_off + T_C_back::get_i(l);
                const int di = d_tile * 16 + T_C_back::get_j(l);
                if (qi < q_count && di < D) {
                    float * gq = (float *)((char *)grad_q +
                        (q_start + qi) * nbgq1 + iq2 * nbgq2 + ib * nbgq3);
                    gq[di] += mma_reg_read(dQ_acc[d_tile].x[l]);
                }
            }
        }
    }
#endif // TURING_MMA_AVAILABLE
}


// end of fattn-back-mma.cuh
