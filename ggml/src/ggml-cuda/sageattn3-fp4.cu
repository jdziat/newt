// ============================================================================
// SageAttention3 Microscaling FP4 + Light Forcing / Sparse VideoGen2
// 3D Block-Sparse Masked Attention Kernel (Blackwell sm_120 / DGX Spark sm_121)
// ============================================================================

#include "sageattn3-fp4.cuh"
#include "common.cuh"

#if defined(BLACKWELL_MMA_AVAILABLE) && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
#include <cuda_fp4.h>
#endif

#include <cmath>
#include <cfloat>
#include <cstdint>

namespace {

static constexpr int SAGE3_BLOCK_Q  = 16;
static constexpr int SAGE3_BLOCK_KV = 16;
static constexpr int SAGE3_MAX_D    = 256;

// Unsigned FP8 E4M3FN (bias=7) decode matching NVFP4 micro-scale convention.
__device__ __forceinline__ float sage3_ue4m3_to_f32(uint8_t u) {
    if (u == 0 || u == 0x7Fu) {
        return 0.0f;
    }
    const int exp = (u >> 3) & 0x0F;
    const int man = u & 0x07;
    if (exp == 0) {
        return ldexpf((float) man, -9);
    }
    return ldexpf(1.0f + (float) man * 0.125f, exp - 7);
}

// Unsigned FP8 E4M3FN encode from positive FP32 scale in [0, 448].
__device__ __forceinline__ uint8_t sage3_f32_to_ue4m3(float x) {
    if (!(x > 0.0f)) {
        return 0u;
    }
    if (x >= 448.0f) {
        return 0x7Eu;
    }
    uint32_t bits = __float_as_uint(x);
    int fp32_exp = (int) ((bits >> 23) & 0xFFu) - 127;
    int fp32_man = (int) ((bits >> 20) & 0x07u);
    int ue_exp   = fp32_exp + 7;
    if (ue_exp <= 0) {
        int sub = (int) (x * 512.0f + 0.5f);
        if (sub < 0) sub = 0;
        if (sub > 7) sub = 7;
        return (uint8_t) sub;
    }
    int round_bit = (int) ((bits >> 19) & 1u);
    int man = fp32_man + round_bit;
    int exp = ue_exp;
    if (man > 7) {
        man = 0;
        exp += 1;
    }
    if (exp >= 15) {
        return 0x7Eu;
    }
    return (uint8_t) ((exp << 3) | man);
}

// Quantize one FP32 value scaled by inv_scale into 4-bit E2M1 nibble.
// E2M1 magnitudes: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}, bit 3 = sign.
__device__ __forceinline__ uint8_t sage3_f32_to_e2m1(float v) {
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    uint8_t code;
    if      (a < 0.25f) code = 0u;
    else if (a < 0.75f) code = 1u;
    else if (a < 1.25f) code = 2u;
    else if (a < 1.75f) code = 3u;
    else if (a < 2.50f) code = 4u;
    else if (a < 3.50f) code = 5u;
    else if (a < 5.00f) code = 6u;
    else                code = 7u;
    return sign | code;
}

// Dequantize one E2M1 nibble to FP32.
// Uses official <cuda_fp4.h> __nv_cvt_fp4x2_to_halfraw2 on Blackwell sm_120a+ (matching
// nvfp4-moe.cu) and a branchless 32-bit register LUT (`0xC8643210u`) fallback otherwise.
__device__ __forceinline__ float sage3_e2m1_to_f32(uint8_t code) {
#if defined(BLACKWELL_MMA_AVAILABLE) && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    const __half2_raw h2_raw = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t) (code & 0x0Fu), __NV_E2M1);
    const half2 h2(h2_raw);
    return __low2float(h2);
#else
    constexpr uint32_t kMag2Lut = 0xC8643210u;
    const uint32_t nib   = (uint32_t) (code & 0x0Fu);
    const uint32_t mag2  = (kMag2Lut >> ((nib & 7u) << 2)) & 0xFu;
    const uint32_t fbits = __float_as_uint((float) mag2 * 0.5f) ^ ((nib & 8u) << 28);
    return __uint_as_float(fbits);
#endif
}

// Quantize a 16-element vector into microscaled FP4 (per-16 E4M3FN + E2M1)
// and return the dequantized dot product of two 16-element chunks (Q, K).
__device__ __forceinline__ float sage3_dot16_fp4(
        const float * q16,
        const float * k16) {
    float qmax = 0.0f;
    float kmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        qmax = fmaxf(qmax, fabsf(q16[i]));
        kmax = fmaxf(kmax, fabsf(k16[i]));
    }
    const uint8_t qs_u8 = sage3_f32_to_ue4m3(qmax / 6.0f);
    const uint8_t ks_u8 = sage3_f32_to_ue4m3(kmax / 6.0f);
    const float qs = sage3_ue4m3_to_f32(qs_u8);
    const float ks = sage3_ue4m3_to_f32(ks_u8);
    if (qs == 0.0f || ks == 0.0f) {
        return 0.0f;
    }
    const float qinv = 1.0f / qs;
    const float kinv = 1.0f / ks;

    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint8_t qn = sage3_f32_to_e2m1(q16[i] * qinv);
        const uint8_t kn = sage3_f32_to_e2m1(k16[i] * kinv);
        acc += sage3_e2m1_to_f32(qn) * sage3_e2m1_to_f32(kn);
    }
    return acc * (qs * ks);
}

// Fused SageAttention3 microscaled FP4 + Light Forcing 3D block-sparse +
// inline additive attention mask kernel.
// Grid:  (n_q_blocks, n_heads, batch)
// Block: (SAGE3_BLOCK_Q) - one thread per query token in the Q block.
__global__ void kernel_sageattn3_fp4_sparse(
        const float   * __restrict__ Q,
        const float   * __restrict__ K,
        const float   * __restrict__ V,
        const float   * __restrict__ attn_mask,
        const uint8_t * __restrict__ block_mask,
        float         * __restrict__ O,
        int seq_q,
        int seq_kv,
        int head_dim,
        int block_q,
        int block_kv,
        int n_kv_blocks,
        int n_guard_tokens,
        float scale) {
    const int qb = (int) blockIdx.x;
    const int h  = (int) blockIdx.y;
    const int b  = (int) blockIdx.z;
    const int tid = (int) threadIdx.x;

    const int qi = qb * block_q + tid;
    if (qi >= seq_q || tid >= block_q) {
        return;
    }

    const int64_t bh_q  = ((int64_t) b * (int64_t) gridDim.y + (int64_t) h) * (int64_t) seq_q;
    const int64_t bh_kv = ((int64_t) b * (int64_t) gridDim.y + (int64_t) h) * (int64_t) seq_kv;

    const float * q_row = Q + (bh_q + (int64_t) qi) * (int64_t) head_dim;
    float * o_row       = O + (bh_q + (int64_t) qi) * (int64_t) head_dim;

    // Cache query row in registers
    float q_reg[SAGE3_MAX_D];
    float acc[SAGE3_MAX_D];
    for (int d = 0; d < head_dim; ++d) {
        q_reg[d] = q_row[d];
        acc[d]   = 0.0f;
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    const int n_d16 = head_dim / 16;

    for (int kb = 0; kb < n_kv_blocks; ++kb) {
        const int k_start = kb * block_kv;
        const int k_end   = min(k_start + block_kv, seq_kv);

        // Guard-frame invariant: leading guard/conditioning tokens are ALWAYS active.
        const bool is_guard_blk = (k_start < n_guard_tokens);
        if (!is_guard_blk && block_mask != nullptr) {
            if (block_mask[(int64_t) qb * (int64_t) n_kv_blocks + (int64_t) kb] == 0u) {
                continue;
            }
        }

        for (int ki = k_start; ki < k_end; ++ki) {
            // Native inline guard-frame / conditioning mask (zero silent fallback).
            float mask_val = 0.0f;
            if (attn_mask != nullptr) {
                mask_val = attn_mask[(int64_t) qi * (int64_t) seq_kv + (int64_t) ki];
                if (!isfinite(mask_val) || mask_val <= -1.0e8f) {
                    continue;
                }
            }

            const float * k_row = K + (bh_kv + (int64_t) ki) * (int64_t) head_dim;
            const float * v_row = V + (bh_kv + (int64_t) ki) * (int64_t) head_dim;

            float dot = 0.0f;
            for (int blk = 0; blk < n_d16; ++blk) {
                dot += sage3_dot16_fp4(q_reg + blk * 16, k_row + blk * 16);
            }
            for (int d = n_d16 * 16; d < head_dim; ++d) {
                dot += q_reg[d] * k_row[d];
            }

            const float s = dot * scale + mask_val;
            const float m_new = fmaxf(m_i, s);
            const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
            const float p     = expf(s - m_new);

            for (int d = 0; d < head_dim; ++d) {
                acc[d] = acc[d] * alpha + p * v_row[d];
            }
            l_i = l_i * alpha + p;
            m_i = m_new;
        }
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (int d = 0; d < head_dim; ++d) {
        o_row[d] = acc[d] * inv_l;
    }
}

} // namespace

extern "C" {

int ggml_cuda_sageattn3_has_blackwell_fp4(void) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return 0;
    }
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        return 0;
    }
    // Blackwell consumer/workstation (sm_120) and DGX Spark (sm_121)
    return (prop.major > 12 || (prop.major == 12 && prop.minor >= 0)) ? 1 : 0;
}

int ggml_cuda_sageattn3_fp4_sparse(const ggml_sageattn3_fp4_params * params) {
    if (!params || !params->q || !params->k || !params->v || !params->out) {
        return -1;
    }
    if (params->batch <= 0 || params->n_heads <= 0 ||
        params->seq_q <= 0 || params->seq_kv <= 0 ||
        params->head_dim <= 0 || params->head_dim > SAGE3_MAX_D) {
        return -2;
    }

    const int block_q  = (params->block_q  > 0 && params->block_q  <= 64) ? params->block_q  : SAGE3_BLOCK_Q;
    const int block_kv = (params->block_kv > 0 && params->block_kv <= 64) ? params->block_kv : SAGE3_BLOCK_KV;
    const int n_q_blocks  = (params->seq_q  + block_q  - 1) / block_q;
    const int n_kv_blocks = (params->seq_kv + block_kv - 1) / block_kv;

    const dim3 grid((unsigned int) n_q_blocks,
                    (unsigned int) params->n_heads,
                    (unsigned int) params->batch);
    const dim3 block((unsigned int) block_q, 1u, 1u);

    cudaStream_t stream = (cudaStream_t) params->stream;
    kernel_sageattn3_fp4_sparse<<<grid, block, 0, stream>>>(
        params->q,
        params->k,
        params->v,
        params->attn_mask,
        params->block_mask,
        params->out,
        params->seq_q,
        params->seq_kv,
        params->head_dim,
        block_q,
        block_kv,
        n_kv_blocks,
        params->n_guard_tokens,
        params->scale);

    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

int ggml_cuda_sageattn3_fp4_sparse_host(const ggml_sageattn3_fp4_params * host_params);

int ggml_cuda_sageattn3_fp4_sparse_host(const ggml_sageattn3_fp4_params * host_params) {
    if (!host_params || !host_params->q || !host_params->k || !host_params->v || !host_params->out) {
        return -1;
    }
    if (host_params->batch <= 0 || host_params->n_heads <= 0 ||
        host_params->seq_q <= 0 || host_params->seq_kv <= 0 ||
        host_params->head_dim <= 0 || host_params->head_dim > SAGE3_MAX_D) {
        return -2;
    }

    const int bq   = (host_params->block_q  > 0 && host_params->block_q  <= 64) ? host_params->block_q  : SAGE3_BLOCK_Q;
    const int bk   = (host_params->block_kv > 0 && host_params->block_kv <= 64) ? host_params->block_kv : SAGE3_BLOCK_KV;
    const int n_qb = (host_params->seq_q  + bq - 1) / bq;
    const int n_kb = (host_params->seq_kv + bk - 1) / bk;

    const size_t q_bytes  = (size_t) host_params->batch * (size_t) host_params->n_heads * (size_t) host_params->seq_q  * (size_t) host_params->head_dim * sizeof(float);
    const size_t kv_bytes = (size_t) host_params->batch * (size_t) host_params->n_heads * (size_t) host_params->seq_kv * (size_t) host_params->head_dim * sizeof(float);
    const size_t am_bytes = host_params->attn_mask  ? ((size_t) host_params->seq_q * (size_t) host_params->seq_kv * sizeof(float)) : 0;
    const size_t bm_bytes = host_params->block_mask ? ((size_t) n_qb * (size_t) n_kb * sizeof(uint8_t)) : 0;

    float   * d_q  = nullptr;
    float   * d_k  = nullptr;
    float   * d_v  = nullptr;
    float   * d_o  = nullptr;
    float   * d_am = nullptr;
    uint8_t * d_bm = nullptr;
    int rc = -4;

    bool alloc_ok =
        cudaMalloc((void **) &d_q, q_bytes) == cudaSuccess &&
        cudaMalloc((void **) &d_k, kv_bytes) == cudaSuccess &&
        cudaMalloc((void **) &d_v, kv_bytes) == cudaSuccess &&
        cudaMalloc((void **) &d_o, q_bytes) == cudaSuccess &&
        (!am_bytes || cudaMalloc((void **) &d_am, am_bytes) == cudaSuccess) &&
        (!bm_bytes || cudaMalloc((void **) &d_bm, bm_bytes) == cudaSuccess);

    if (alloc_ok) {
        bool cpy_ok =
            cudaMemcpy(d_q, host_params->q, q_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(d_k, host_params->k, kv_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(d_v, host_params->v, kv_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
            (!am_bytes || cudaMemcpy(d_am, host_params->attn_mask, am_bytes, cudaMemcpyHostToDevice) == cudaSuccess) &&
            (!bm_bytes || cudaMemcpy(d_bm, host_params->block_mask, bm_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
        if (cpy_ok) {
            ggml_sageattn3_fp4_params dev_params = *host_params;
            dev_params.q          = d_q;
            dev_params.k          = d_k;
            dev_params.v          = d_v;
            dev_params.attn_mask  = d_am;
            dev_params.block_mask = d_bm;
            dev_params.out        = d_o;
            dev_params.block_q    = bq;
            dev_params.block_kv   = bk;
            dev_params.stream     = nullptr;
            if (ggml_cuda_sageattn3_fp4_sparse(&dev_params) == 0 &&
                cudaDeviceSynchronize() == cudaSuccess &&
                cudaMemcpy(host_params->out, d_o, q_bytes, cudaMemcpyDeviceToHost) == cudaSuccess) {
                rc = 0;
            }
        }
    }

    if (d_bm) { cudaFree(d_bm); }
    if (d_am) { cudaFree(d_am); }
    if (d_o)  { cudaFree(d_o);  }
    if (d_v)  { cudaFree(d_v);  }
    if (d_k)  { cudaFree(d_k);  }
    if (d_q)  { cudaFree(d_q);  }
    return rc;
}

} // extern "C"
