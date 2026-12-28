#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-float.cuh"
#include "common-math.cuh"
#include "convert.cuh"
#include "dequantize.cuh"

#include <cstdint>

#define CUDA_Q8_0_NE_ALIGN 2048

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static __global__ void dequantize_block(const void * __restrict__ vx, dst_t * __restrict__ y,
        const int64_t ne00, const int64_t ne01,
        const int64_t ne0203, const uint3 ne02,
        const int64_t s01, const int64_t s02, const int64_t s03) {
    const int64_t i00 = 2 * (int64_t(blockDim.x)*blockIdx.x + threadIdx.x);

    if (i00 >= ne00) {
        return;
    }

    for (int64_t i01 = blockIdx.y; i01 < ne01; i01 += gridDim.y) {
        for (int64_t i0203 = blockIdx.z; i0203 < ne0203; i0203 += gridDim.z) {
            const uint2 dm = fast_div_modulo((uint32_t)i0203, ne02);
            const int64_t i02 = dm.y;
            const int64_t i03 = dm.x;

            const int64_t ibx0 = i03*s03 + i02*s02 + i01*s01;

            const int64_t ib = ibx0 + i00/qk; // block index
            const int64_t iqs = (i00%qk)/qr; // quant index
            const int64_t iybs = i00 - i00%qk; // y block start index
            const int64_t y_offset = qr == 1 ? 1 : qk/2;

            // dequantize
            float2 v;
            dequantize_kernel(vx, ib, iqs, v);

            const int64_t iy0 = (i0203*ne01 + i01)*ne00 + iybs + iqs;
            y[iy0 + 0]        = ggml_cuda_cast<dst_t>(v.x);
            y[iy0 + y_offset] = ggml_cuda_cast<dst_t>(v.y);
        }
    }
}

// has_rows: rows of k elements, block (x, y) converts part y of row rows[x] (row 0 for x == n_rows, nothing for negative entries)
template <bool need_check, bool has_rows>
static __global__ void dequantize_block_q8_0_f16(const void * __restrict__ vx, half * __restrict__ y, const int64_t k,
        const int32_t * __restrict__ rows, const int64_t n_rows) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL
    constexpr int nint = CUDA_Q8_0_NE_ALIGN/sizeof(int) + WARP_SIZE;

    const int64_t i01   = has_rows && blockIdx.x < n_rows ? rows[blockIdx.x] : 0;
    const int64_t ipart = has_rows ? blockIdx.y : blockIdx.x;

    if (i01 < 0) {
        return; // padding
    }

    const int64_t   i0 = CUDA_Q8_0_NE_ALIGN*ipart;
    const int * x0 = ((const int *) vx) + i01*(k/QK8_0)*sizeof(block_q8_0)/sizeof(int) + ipart * nint;
    half2 * y2 = (half2 *) (y + i01*k + i0);

    __shared__ int vals[nint];

#pragma unroll
    for (int ix0 = 0; ix0 < nint; ix0 += WARP_SIZE) {
        if (need_check && i0*sizeof(block_q8_0)/QK8_0 + sizeof(int)*(ix0 + threadIdx.x) >= k*sizeof(block_q8_0)/QK8_0) {
            break;
        }

        const int ix = ix0 + threadIdx.x;
        vals[ix] = x0[ix];
    }

    __syncthreads();

#pragma unroll
    for (int iy = 0; iy < CUDA_Q8_0_NE_ALIGN; iy += 2*WARP_SIZE) {
        if (need_check && i0 + iy + 2*threadIdx.x >= k) {
            return;
        }

        const half * b0 = ((const half  *) vals) + (sizeof(block_q8_0)/sizeof(half)) * ((iy + 2*threadIdx.x)/QK8_0);
        const half    d = *b0;
        struct alignas(2) i8x2 { int8_t x, y; };
        i8x2 qs;
        ggml_cuda_memcpy_1<2>(&qs, (const int8_t *) (b0 + 1) + 2*(threadIdx.x % (QK8_0/2)));

        y2[iy/2 + threadIdx.x] = __hmul2(make_half2(qs.x, qs.y), __half2half2(d));
    }
#else
    GGML_UNUSED_VARS(vx, y, k, rows, n_rows);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL
}

template<typename dst_t>
static __global__ void dequantize_block_q4_0(const void * __restrict__ vx, dst_t * __restrict__ yy, int nb32) {

    const int64_t i = blockIdx.x;

    // assume 32 threads
    const int64_t tid = threadIdx.x;
    const int64_t il  = tid/8;
    const int64_t ir  = tid%8;
    const int64_t ib = 8*i + ir;
    if (ib >= nb32) {
        return;
    }

    dst_t * y = yy + 256*i + 32*ir + 4*il;

    const block_q4_0 * x = (const block_q4_0 *)vx + ib;
    const float d = __half2float(x->d);
    const float dm = -8*d;

    const uint8_t * q = x->qs + 4*il;

    for (int l = 0; l < 4; ++l) {
        y[l+ 0] = ggml_cuda_cast<dst_t>(d * (q[l] & 0xF) + dm);
        y[l+16] = ggml_cuda_cast<dst_t>(d * (q[l] >>  4) + dm);
    }
}

template<typename dst_t>
static __global__ void dequantize_block_q4_1(const void * __restrict__ vx, dst_t * __restrict__ yy, int nb32) {

    const int64_t i = blockIdx.x;

    // assume 32 threads
    const int64_t tid = threadIdx.x;
    const int64_t il  = tid/8;
    const int64_t ir  = tid%8;
    const int64_t ib = 8*i + ir;
    if (ib >= nb32) {
        return;
    }

    dst_t * y = yy + 256*i + 32*ir + 4*il;

    const block_q4_1 * x = (const block_q4_1 *)vx + ib;
    const float2 d = __half22float2(x->dm);

    const uint8_t * q = x->qs + 4*il;

    for (int l = 0; l < 4; ++l) {
        y[l+ 0] = ggml_cuda_cast<dst_t>(d.x * (q[l] & 0xF) + d.y);
        y[l+16] = ggml_cuda_cast<dst_t>(d.x * (q[l] >>  4) + d.y);
    }
}

//================================== k-quants

template<typename dst_t>
static __global__ void dequantize_block_q2_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q2_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q3_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q3_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q4_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q4_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q5_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q5_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q6_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q6_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq2_xxs(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq2_xxs(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq2_xs(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq2_xs(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq2_s(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq2_s(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq3_xxs(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq3_xxs(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq3_s(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq3_s(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq1_s(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq1_s(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq1_m(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq1_m(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq4_nl(const void * __restrict__ vx, dst_t * __restrict__ yy, int nb32) {
    const int64_t i = blockIdx.x;

    const int64_t ib = 8*i + threadIdx.x%8;
    if (ib >= nb32) {
        return;
    }

    dequantize_iq4_nl(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq4_xs(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq4_xs(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_mxfp4(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_mxfp4(vx, i, yy + i*QK_K, threadIdx.x);
}

// TQ3_0: Uniform 3-bit quantization. val = (idx - 4) * d.
template<typename dst_t>
static __global__ void dequantize_block_tq3_0(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i   = blockIdx.x;
    const block_tq3_0 * x = (const block_tq3_0 *) vx + i;

    const float d = __half2float(x->d);
    const int tid = threadIdx.x;  // 0..31, each thread handles 1 element

    if (tid < QK_TQ3_0) {
        const uint8_t lo = (x->qs[tid/4] >> (2*(tid%4))) & 0x3;
        const uint8_t hi = (x->qh[tid/8] >> (tid%8)) & 0x1;
        const int idx = (int)(lo | (hi << 2));
        float val = ((float)idx - 3.5f) * d;

        // PolarQuant: if pad contains L2 norm, apply inverse FWHT + denormalize
        ggml_half r_fp16;
        memcpy(&r_fp16, x->pad, sizeof(ggml_half));
        const float r = __half2float(r_fp16);
        if (r != 0.0f) {
            // Inverse FWHT via warp shuffles (self-inverse: apply forward FWHT again)
            #pragma unroll
            for (int s = 1; s < 32; s <<= 1) {
                const float other = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, val, s);
                val = (tid & s) ? (other - val) : (val + other);
            }
            val *= (1.0f / 5.656854249f) * r; // 1/sqrt(32) * r
        }

        yy[i*QK_TQ3_0 + tid] = (dst_t)val;
    }
}

template<typename dst_t>
static void dequantize_row_tq3_0_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_TQ3_0;
    dequantize_block_tq3_0<<<nb, 32, 0, stream>>>(vx, y);
}

// TQ4_0: Symmetric signed 4-bit dequant. val = (nibble - 8) * d.
template<typename dst_t>
static __global__ void dequantize_block_tq4_0(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;
    const block_tq4_0 * x = (const block_tq4_0 *) vx + i;
    const int tid = threadIdx.x;  // 0..31

    const float d = __half2float(x->d);
    if (tid < 16) {
        yy[i*QK_TQ4_0 + tid]      = (dst_t)(((x->qs[tid] & 0x0F) - 8) * d);
        yy[i*QK_TQ4_0 + tid + 16] = (dst_t)(((x->qs[tid] >>  4)  - 8) * d);
    }
}

template<typename dst_t>
static void dequantize_row_tq4_0_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_TQ4_0;
    dequantize_block_tq4_0<<<nb, 32, 0, stream>>>(vx, y);
}

// PQ5_0: PolarQuant 5-bit dequant — INT8 values stored directly, just scale.
// Activation is FWHT-rotated in the graph. Output = qs[tid] * d * r.
template<typename dst_t>
static __global__ void dequantize_block_pq5_0(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;
    const block_pq5_0 * x = (const block_pq5_0 *) vx + i;
    const int tid = threadIdx.x; // 0..127

    if (tid < QK_PQ5_0) {
        const float dr = __half2float(x->d) * __half2float(x->r);
        yy[i * QK_PQ5_0 + tid] = (dst_t)((float)x->qs[tid] * dr);
    }
}

template<typename dst_t>
static void dequantize_row_pq5_0_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = (int)(k / QK_PQ5_0);
    dequantize_block_pq5_0<<<nb, 128, 0, stream>>>(vx, y);
}

// PQ3_0: PolarQuant 3-bit dequant with inverse FWHT (optimized).
// Warp shuffles for stages 1-16, only 2 shared memory stages (32, 64).
// 3 __syncthreads total (vs 7 for full shared memory).
template<typename dst_t>
static __global__ void dequantize_block_pq3_0(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    __shared__ float smem[QK_PQ3_0];
    const int64_t i = blockIdx.x;
    const block_pq3_0 * x = (const block_pq3_0 *) vx + i;
    const int tid = threadIdx.x;
    const int lane = tid % 32;

    // Unpack + dequant
    const float d = __half2float(x->d);
    const uint8_t lo = (x->qs[tid / 4] >> (2 * (tid % 4))) & 0x3;
    const uint8_t hi = (x->qh[tid / 8] >> (tid % 8)) & 0x1;
    float val = ((float)(lo | (hi << 2)) - 3.5f) * d;

    // Warp-level FWHT stages (s=1..16) — NO syncthreads
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float other = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, val, s);
        val = (lane & s) ? (other - val) : (val + other);
    }

    // Cross-warp stages via shared memory
    smem[tid] = val;
    __syncthreads();
    if (tid < 64) {
        const int ie = (tid / 32) * 64 + (tid % 32);
        const float a = smem[ie], b = smem[ie + 32];
        smem[ie] = a + b; smem[ie + 32] = a - b;
    }
    __syncthreads();
    if (tid < 64) {
        const int ie = (tid / 64) * 128 + (tid % 64);
        const float a = smem[ie], b = smem[ie + 64];
        smem[ie] = a + b; smem[ie + 64] = a - b;
    }
    __syncthreads();

    const float r = __half2float(x->r);
    yy[i * QK_PQ3_0 + tid] = (dst_t)(smem[tid] * (1.0f / 11.313708499f) * r);
}

// Process 4 PQ3_0 blocks per CUDA block (512 threads) to reduce launch overhead
template<typename dst_t>
static __global__ void dequantize_block_pq3_0_multi(const void * __restrict__ vx, dst_t * __restrict__ yy, const int nb) {
    __shared__ float smem[512]; // 4 blocks × 128 floats
    const int bid = blockIdx.x * 4 + threadIdx.x / 128; // which PQ3_0 block
    const int tid = threadIdx.x % 128;
    const int lane = tid % 32;
    const int smem_base = (threadIdx.x / 128) * 128;

    if (bid >= nb) return;

    const block_pq3_0 * x = (const block_pq3_0 *) vx + bid;
    const float d = __half2float(x->d);
    const uint8_t lo = (x->qs[tid / 4] >> (2 * (tid % 4))) & 0x3;
    const uint8_t hi = (x->qh[tid / 8] >> (tid % 8)) & 0x1;
    float val = ((float)(lo | (hi << 2)) - 3.5f) * d;

    // Warp-level FWHT (s=1..16)
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float other = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, val, s);
        val = (lane & s) ? (other - val) : (val + other);
    }

    // Cross-warp stages via shared memory
    smem[smem_base + tid] = val;
    __syncthreads();
    if (tid < 64) {
        const int ie = smem_base + (tid / 32) * 64 + (tid % 32);
        const float a = smem[ie], b = smem[ie + 32];
        smem[ie] = a + b; smem[ie + 32] = a - b;
    }
    __syncthreads();
    if (tid < 64) {
        const int ie = smem_base + (tid / 64) * 128 + (tid % 64);
        const float a = smem[ie], b = smem[ie + 64];
        smem[ie] = a + b; smem[ie + 64] = a - b;
    }
    __syncthreads();

    const float r = __half2float(x->r);
    yy[bid * QK_PQ3_0 + tid] = (dst_t)(smem[smem_base + tid] * (1.0f / 11.313708499f) * r);
}

template<typename dst_t>
static void dequantize_row_pq3_0_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = (int)(k / QK_PQ3_0);
    const int grid = (nb + 3) / 4;
    dequantize_block_pq3_0_multi<<<grid, 512, 0, stream>>>(vx, y, nb);
}

// PQ4_0: PolarQuant 4-bit dequant with inverse FWHT.
// QK=32 sub-blocks, 4 sub-blocks per 128-element FWHT group.
// Combined scale dr=d*r stored per block. IFWHT on centered integers, then scale by dr.
// Math: IFWHT((idx-8)*d)*r = d*r*IFWHT(idx-8) = dr*IFWHT(idx-8).
// Each CUDA block (128 threads) processes one 128-element group (= 4 sub-blocks).
template<typename dst_t>
static __global__ void dequantize_block_pq4_0_multi(const void * __restrict__ vx, dst_t * __restrict__ yy, const int ngroups) {
    __shared__ float smem[128];
    const int gid = blockIdx.x; // which 128-element FWHT group
    const int tid = threadIdx.x; // 0..127: element within group
    const int lane = tid % 32;

    if (gid >= ngroups) return;

    // 4 sub-blocks per group: sub-block = tid/32, element within sub-block = tid%32
    const int sub_idx = tid / QK_PQ4_0;  // 0..3
    const int elem    = tid % QK_PQ4_0;  // 0..31

    const block_pq4_0 * blk = (const block_pq4_0 *) vx + gid * 4 + sub_idx;

    // Unpack nibble as centered integer (no d scaling — dr applied after IFWHT)
    const uint8_t qs_byte = blk->qs[elem / 2];
    float val = (elem & 1) ? (float)((int)(qs_byte >> 4) - 8) : (float)((int)(qs_byte & 0x0F) - 8);

    // Warp-level FWHT (s=1..16) — each warp does 32-point butterfly on its sub-block
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float other = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, val, s);
        val = (lane & s) ? (other - val) : (val + other);
    }

    // Cross-warp stages via shared memory for 128-point FWHT
    smem[tid] = val;
    __syncthreads();
    if (tid < 64) {
        const int ie = (tid / 32) * 64 + (tid % 32);
        const float a = smem[ie], b = smem[ie + 32];
        smem[ie] = a + b; smem[ie + 32] = a - b;
    }
    __syncthreads();
    if (tid < 64) {
        const int ie = (tid / 64) * 128 + (tid % 64);
        const float a = smem[ie], b = smem[ie + 64];
        smem[ie] = a + b; smem[ie + 64] = a - b;
    }
    __syncthreads();

    // Scale by dr * (1/sqrt(128))  [dr read from first sub-block in group]
    const float dr = __half2float(((const block_pq4_0 *) vx + gid * 4)->dr);
    yy[gid * 128 + tid] = (dst_t)(smem[tid] * (1.0f / 11.313708499f) * dr);
}

template<typename dst_t>
static void dequantize_row_pq4_0_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int ngroups = (int)(k / 128); // 128 elements per FWHT group
    dequantize_block_pq4_0_multi<<<ngroups, 128, 0, stream>>>(vx, y, ngroups);
}

// PQ4_0 rotated-domain dequant: NO IFWHT. Just (idx-8)*dr → dst_t.
// Used for the fast GEMM path where activation is FWHT-rotated instead.
// 256 threads per block, grid-stride loop. Each thread handles 2 elements (one byte).
template<typename dst_t>
static __global__ void dequantize_block_pq4_0_rotated(const void * __restrict__ vx, dst_t * __restrict__ yy, const int nb) {
    const block_pq4_0 * x = (const block_pq4_0 *) vx;
    // Grid-stride: each thread processes multiple bytes across sub-blocks
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < nb * (QK_PQ4_0/2); idx += gridDim.x * blockDim.x) {
        const int block_id = idx / (QK_PQ4_0/2);  // which sub-block
        const int byte_id  = idx % (QK_PQ4_0/2);  // which byte within sub-block
        const float dr = __half2float(x[block_id].dr);
        const uint8_t byte = x[block_id].qs[byte_id];
        yy[block_id*QK_PQ4_0 + 2*byte_id + 0] = (dst_t)(((int)(byte & 0x0F) - 8) * dr);
        yy[block_id*QK_PQ4_0 + 2*byte_id + 1] = (dst_t)(((int)(byte >>   4) - 8) * dr);
    }
}

// Non-template wrapper for BF16 rotated dequant (callable from ggml-cuda.cu)
void dequantize_row_pq4_0_rotated_bf16_cuda(const void * vx, nv_bfloat16 * y, int64_t k, cudaStream_t stream) {
    const int nb = (int)(k / QK_PQ4_0);
    const int total_bytes = nb * (QK_PQ4_0/2);
    const int threads = 256;
    const int blocks = std::min((total_bytes + threads - 1) / threads, 4096);
    dequantize_block_pq4_0_rotated<nv_bfloat16><<<blocks, threads, 0, stream>>>(vx, y, nb);
}

// PQ4_0 → spatial-domain in-place conversion kernel.
// Converts rotated-domain PQ4_0 blocks to spatial-domain (TQ4_0-equivalent) blocks on the GPU.
// Processes 4 consecutive PQ4_0 sub-blocks (one 128-element FWHT group) per CUDA block.
// 128 threads per CUDA block, one per element in the group.
// After conversion, the blocks are binary-compatible with TQ4_0: d field + spatial-domain nibbles.
static __global__ void convert_pq4_0_to_spatial(void * __restrict__ vx, const int ngroups) {
    __shared__ float smem[128];
    const int gid = blockIdx.x; // which 128-element FWHT group
    const int tid = threadIdx.x; // 0..127: element within group
    const int lane = tid % 32;

    if (gid >= ngroups) return;

    // 4 sub-blocks per group: sub-block = tid/32, element within sub-block = tid%32
    const int sub_idx = tid / QK_PQ4_0;  // 0..3
    const int elem    = tid % QK_PQ4_0;  // 0..31

    block_pq4_0 * blk = (block_pq4_0 *) vx + gid * 4 + sub_idx;

    // Read dr from first sub-block in group (all 4 share the same dr)
    const float dr = __half2float(((const block_pq4_0 *) vx + gid * 4)->dr);

    // Unpack nibble as centered integer (no d scaling — dr applied after IFWHT)
    const uint8_t qs_byte = blk->qs[elem / 2];
    float val = (elem & 1) ? (float)((int)(qs_byte >> 4) - 8) : (float)((int)(qs_byte & 0x0F) - 8);

    // Warp-level FWHT (s=1..16) — each warp does 32-point butterfly on its sub-block
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float other = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, val, s);
        val = (lane & s) ? (other - val) : (val + other);
    }

    // Cross-warp stages via shared memory for 128-point FWHT
    smem[tid] = val;
    __syncthreads();
    if (tid < 64) {
        const int ie = (tid / 32) * 64 + (tid % 32);
        const float a = smem[ie], b = smem[ie + 32];
        smem[ie] = a + b; smem[ie + 32] = a - b;
    }
    __syncthreads();
    if (tid < 64) {
        const int ie = (tid / 64) * 128 + (tid % 64);
        const float a = smem[ie], b = smem[ie + 64];
        smem[ie] = a + b; smem[ie + 64] = a - b;
    }
    __syncthreads();

    // Scale by dr * (1/sqrt(128)) to get spatial-domain float values
    const float spatial_val = smem[tid] * (1.0f / 11.313708499f) * dr;

    // Find absmax within each 32-element sub-block via warp reduction
    float amax = fabsf(spatial_val);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, amax, mask));
    }

    // Compute new per-sub-block scale: d_new = absmax / 7.5
    // (TQ4_0 maps [-8,7]*d → absmax ≈ 8*d, so d = absmax/7.5 gives symmetric range)
    const float d_new = amax / 7.5f;
    const float d_inv = (d_new > 0.0f) ? (1.0f / d_new) : 0.0f;

    // Requantize to 4-bit: idx = round(val/d_new + 8), clamp [0,15]
    int idx = __float2int_rn(spatial_val * d_inv + 8.0f);
    idx = max(0, min(15, idx));

    // Pack nibbles: byte j = elem 2j | (elem 2j+1 << 4)
    // Even elements write low nibble, odd elements write high nibble
    const int partner_idx = idx;
    const int partner = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, partner_idx, 1);

    if ((elem & 1) == 0) {
        // Even element: low nibble = mine, high nibble = partner (odd element)
        blk->qs[elem / 2] = (uint8_t)(partner_idx | (partner << 4));
    }

    // Write new scale (only lane 0 of each warp writes, since all 32 threads share the same d_new)
    if (elem == 0) {
        blk->dr = __float2half(d_new);
    }
}

void ggml_cuda_convert_pq4_0_to_spatial(void * data, int64_t n_elements, cudaStream_t stream) {
    const int ngroups = (int)(n_elements / 128);
    if (ngroups <= 0) return;
    convert_pq4_0_to_spatial<<<ngroups, 128, 0, stream>>>(data, ngroups);
}

// PQ4_1: PolarQuant 4-bit dequant with inverse FWHT.
// QK=128, one block per 128-element FWHT group. Combined scale dr=d*r stored per block.
// Nibble packing: first-half/second-half — qs[j] = elem[j] | (elem[j+64] << 4) for j=0..63.
// Each CUDA block (128 threads) processes one 128-element group (= 1 PQ4_1 block).
template<typename dst_t>
static __global__ void dequantize_block_pq4_1_multi(const void * __restrict__ vx, dst_t * __restrict__ yy, const int nblocks) {
    __shared__ float smem[128];
    const int bid = blockIdx.x; // which PQ4_1 block (= which 128-element FWHT group)
    const int tid = threadIdx.x; // 0..127: element within group
    const int lane = tid % 32;

    if (bid >= nblocks) return;

    const block_pq4_1 * blk = (const block_pq4_1 *) vx + bid;

    // Unpack nibble as centered integer using first-half/second-half packing:
    // Elements 0-63: low nibbles of qs[0..63]
    // Elements 64-127: high nibbles of qs[0..63]
    const int byte_idx = tid % 64;              // qs byte index: 0..63
    const int shift = (tid / 64) * 4;           // 0 for first half, 4 for second half
    const int nibble_val = (blk->qs[byte_idx] >> shift) & 0xF;
    float val = (float)(nibble_val - 8);

    // Warp-level FWHT (s=1..16) — each warp does 32-point butterfly on its sub-block
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float other = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, val, s);
        val = (lane & s) ? (other - val) : (val + other);
    }

    // Cross-warp stages via shared memory for 128-point FWHT
    smem[tid] = val;
    __syncthreads();
    if (tid < 64) {
        const int ie = (tid / 32) * 64 + (tid % 32);
        const float a = smem[ie], b = smem[ie + 32];
        smem[ie] = a + b; smem[ie + 32] = a - b;
    }
    __syncthreads();
    if (tid < 64) {
        const int ie = (tid / 64) * 128 + (tid % 64);
        const float a = smem[ie], b = smem[ie + 64];
        smem[ie] = a + b; smem[ie + 64] = a - b;
    }
    __syncthreads();

    // Scale by dr * (1/sqrt(128))
    const float dr = __half2float(blk->dr);
    yy[bid * QK_PQ4_1 + tid] = (dst_t)(smem[tid] * (1.0f / 11.313708499f) * dr);
}

template<typename dst_t>
static void dequantize_row_pq4_1_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nblocks = (int)(k / QK_PQ4_1); // 128 elements per block
    dequantize_block_pq4_1_multi<<<nblocks, 128, 0, stream>>>(vx, y, nblocks);
}

// PQ4_1 rotated-domain dequant: NO IFWHT. Just (nibble-8)*dr → dst_t.
// Used for the fast GEMM path where activation is FWHT-rotated instead.
// 256 threads per block, grid-stride loop. Each thread handles 2 elements (one byte).
template<typename dst_t>
static __global__ void dequantize_block_pq4_1_rotated(const void * __restrict__ vx, dst_t * __restrict__ yy, const int nb) {
    const block_pq4_1 * x = (const block_pq4_1 *) vx;
    // Grid-stride: each thread processes one byte (2 elements: low nibble + high nibble)
    // Total bytes = nb * 64 (64 nibble bytes per block)
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < nb * (QK_PQ4_1/2); idx += gridDim.x * blockDim.x) {
        const int block_id = idx / (QK_PQ4_1/2);  // which block
        const int byte_id  = idx % (QK_PQ4_1/2);  // which byte within block (0..63)
        const float dr = __half2float(x[block_id].dr);
        const uint8_t byte_val = x[block_id].qs[byte_id];
        // First-half/second-half packing:
        // Low nibble = element byte_id (0..63), high nibble = element byte_id+64 (64..127)
        yy[block_id*QK_PQ4_1 + byte_id]      = (dst_t)(((int)(byte_val & 0x0F) - 8) * dr);
        yy[block_id*QK_PQ4_1 + byte_id + 64] = (dst_t)(((int)(byte_val >>   4) - 8) * dr);
    }
}

// Non-template wrapper for BF16 rotated dequant (callable from ggml-cuda.cu)
void dequantize_row_pq4_1_rotated_bf16_cuda(const void * vx, nv_bfloat16 * y, int64_t k, cudaStream_t stream) {
    const int nb = (int)(k / QK_PQ4_1);
    const int total_bytes = nb * (QK_PQ4_1/2);
    const int threads = 256;
    const int blocks = std::min((total_bytes + threads - 1) / threads, 4096);
    dequantize_block_pq4_1_rotated<nv_bfloat16><<<blocks, threads, 0, stream>>>(vx, y, nb);
}

__constant__ uint8_t c_pq4_2_mag_lut_convert[16][8] = {
    { 1,  1,  2,  3,  4,  5,  6,   8 },
    { 1,  3,  6,  8, 11, 14, 18,  23 },
    { 2,  5,  8, 12, 16, 21, 26,  35 },
    { 2,  7, 11, 16, 21, 27, 35,  47 },
    { 3,  8, 13, 19, 25, 32, 41,  54 },
    { 3,  9, 15, 22, 29, 37, 47,  62 },
    { 3, 10, 16, 23, 30, 39, 50,  66 },
    { 3, 10, 17, 24, 32, 41, 53,  70 },
    { 4, 11, 18, 26, 34, 43, 56,  74 },
    { 4, 11, 19, 27, 36, 46, 59,  78 },
    { 4, 12, 21, 30, 39, 50, 65,  85 },
    { 5, 14, 23, 32, 43, 55, 71,  93 },
    { 5, 15, 24, 35, 46, 59, 76, 101 },
    { 5, 16, 26, 38, 50, 64, 82, 109 },
    { 6, 17, 28, 40, 53, 68, 88, 116 },
    { 6, 18, 30, 43, 57, 73, 94, 124 },
};

// PQ4_2 dequant with inverse Rademacher-Hadamard transform (D * H_128):
// 4 warps/block = 4 x 128-element halves per block, zero shared memory.
template<typename dst_t>
static __global__ void dequantize_block_pq4_2_multi(const void * __restrict__ vx, dst_t * __restrict__ yy, const int n_halves) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int ih      = (int)blockIdx.x * 4 + warp_id;
    if (ih >= n_halves) return;

    const int sb     = ih >> 1;
    const int half_b = ih & 1;
    const int s      = lane >> 2;
    const int sub_q  = lane & 3;

    const block_pq4_2 * blk = (const block_pq4_2 *)vx + sb;
    const uint32_t sc_idx   = (blk->sc[half_b] >> (4 * s)) & 0xFu;
    const uint8_t * qp      = blk->qs + 64 * half_b + 8 * s + (sub_q & 1) * 4;
    const int shift         = (sub_q & 2) ? 4 : 0;

    auto decode_nib = [&](const uint8_t b) -> float {
        const uint32_t q = (b >> shift) & 0xFu;
        const float mag  = (float)c_pq4_2_mag_lut_convert[sc_idx][q & 7u];
        return (q & 8u) ? -mag : mag;
    };

    float v0 = decode_nib(qp[0]);
    float v1 = decode_nib(qp[1]);
    float v2 = decode_nib(qp[2]);
    float v3 = decode_nib(qp[3]);

    {
        const float a0 = v0, b0 = v1, a1 = v2, b1 = v3;
        v0 = a0 + b0; v1 = a0 - b0;
        v2 = a1 + b1; v3 = a1 - b1;
    }
    {
        const float a0 = v0, b0 = v2, a1 = v1, b1 = v3;
        v0 = a0 + b0; v2 = a0 - b0;
        v1 = a1 + b1; v3 = a1 - b1;
    }
    #pragma unroll
    for (int st = 4; st < 128; st <<= 1) {
        const int delta = st >> 2;
        const float p0 = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, v0, delta);
        const float p1 = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, v1, delta);
        const float p2 = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, v2, delta);
        const float p3 = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, v3, delta);
        if ((lane & delta) == 0) {
            v0 += p0; v1 += p1; v2 += p2; v3 += p3;
        } else {
            v0 = p0 - v0; v1 = p1 - v1; v2 = p2 - v2; v3 = p3 - v3;
        }
    }

    const float scale = blk->d[half_b] * 0.08838834764831845f;
    auto xor_sgn = [&](const float v, const uint32_t mask) -> float {
        return __uint_as_float(__float_as_uint(v) ^ (((mask >> lane) & 1u) << 31));
    };

    dst_t * dst_p = yy + (int64_t)ih * QK_PQ4_2_ROT + (lane << 2);
    dst_p[0] = (dst_t)xor_sgn(v0 * scale, PQ4_2_SGN_CONTIG_0);
    dst_p[1] = (dst_t)xor_sgn(v1 * scale, PQ4_2_SGN_CONTIG_1);
    dst_p[2] = (dst_t)xor_sgn(v2 * scale, PQ4_2_SGN_CONTIG_2);
    dst_p[3] = (dst_t)xor_sgn(v3 * scale, PQ4_2_SGN_CONTIG_3);
}

template<typename dst_t>
static void dequantize_row_pq4_2_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int n_halves = (int)(k / QK_PQ4_2_ROT);
    dequantize_block_pq4_2_multi<<<(n_halves + 3) / 4, 128, 0, stream>>>(vx, y, n_halves);
}

// NF4 lookup table (same as bitsandbytes QLoRA)
__device__ static const float nf4_table_cuda[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
    0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
};

template<typename dst_t>
static __global__ void dequantize_block_nf4(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i   = blockIdx.x;
    const block_nf4 * x = (const block_nf4 *) vx + i;

    const float d = __half2float(x->d);
    const int tid = threadIdx.x;  // 0..31, each thread handles 2 elements

    if (tid < QK_NF4/2) {
        const uint8_t byte = x->qs[tid];
        yy[i*QK_NF4 + 2*tid + 0] = (dst_t)(nf4_table_cuda[byte & 0x0F] * d);
        yy[i*QK_NF4 + 2*tid + 1] = (dst_t)(nf4_table_cuda[byte >> 4]   * d);
    }
}

template<typename dst_t>
static void dequantize_row_nf4_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_NF4;
    dequantize_block_nf4<<<nb, 32, 0, stream>>>(vx, y);
}

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block_cuda(const void * vx, dst_t * y,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t s01, const int64_t s02, const int64_t s03, cudaStream_t stream) {
    const int64_t ne0203 = ne02*ne03;
    const uint3 ne02_fdv = init_fastdiv_values(ne02);
    const dim3 num_blocks((ne00 + 2*CUDA_DEQUANTIZE_BLOCK_SIZE - 1) / (2*CUDA_DEQUANTIZE_BLOCK_SIZE), (int)std::min(ne01, (int64_t)65535), (int)std::min(ne0203, (int64_t)65535));
    dequantize_block<qk, qr, dequantize_kernel><<<num_blocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>
        (vx, y, ne00, ne01, ne0203, ne02_fdv, s01, s02, s03);
}

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block_cont_cuda(const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t k, cudaStream_t stream) {
    dequantize_block_cuda<qk, qr, dequantize_kernel, dst_t>(vx, y, k, 1, 1, 1, k/qk, k/qk, k/qk, stream);
}

static void dequantize_block_q8_0_f16_cuda(const void * __restrict__ vx, half * __restrict__ y, const int64_t k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_Q8_0_NE_ALIGN - 1) / CUDA_Q8_0_NE_ALIGN;
    if (k % CUDA_Q8_0_NE_ALIGN == 0) {
        const bool need_check = false;
        dequantize_block_q8_0_f16<need_check, false><<<num_blocks, WARP_SIZE, 0, stream>>>(vx, y, k, nullptr, 0);
    } else {
        const bool need_check = true;
        dequantize_block_q8_0_f16<need_check, false><<<num_blocks, WARP_SIZE, 0, stream>>>(vx, y, k, nullptr, 0);
    }
}

// for ne01 contiguous rows of ne00 elements, converts only the rows in rows[0..n_rows) and row 0
static void dequantize_block_q8_0_f16_rows_cuda(const void * vx, half * y, const int64_t ne00, const int64_t ne01,
        const int32_t * rows, const int64_t n_rows, cudaStream_t stream) {
    const int64_t nparts     = (ne00 + CUDA_Q8_0_NE_ALIGN - 1) / CUDA_Q8_0_NE_ALIGN;
    const int64_t nparts_all = (ne00*ne01 + CUDA_Q8_0_NE_ALIGN - 1) / CUDA_Q8_0_NE_ALIGN;
    // convert all of the data if that needs fewer blocks (not elements), so this never launches more blocks than the full conversion
    // the kernel reads int so a row has to start at a multiple of sizeof(int)
    if ((n_rows + 1)*nparts >= nparts_all || nparts > 65535 || (ne00/QK8_0*sizeof(block_q8_0)) % sizeof(int) != 0) {
        dequantize_block_q8_0_f16_cuda(vx, y, ne00*ne01, stream);
        return;
    }
    const dim3 num_blocks(n_rows + 1, nparts, 1);
    if (ne00 % CUDA_Q8_0_NE_ALIGN == 0) {
        const bool need_check = false;
        dequantize_block_q8_0_f16<need_check, true><<<num_blocks, WARP_SIZE, 0, stream>>>(vx, y, ne00, rows, n_rows);
    } else {
        const bool need_check = true;
        dequantize_block_q8_0_f16<need_check, true><<<num_blocks, WARP_SIZE, 0, stream>>>(vx, y, ne00, rows, n_rows);
    }
}

template<typename dst_t>
static void dequantize_row_q2_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q2_K<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q3_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q3_K<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q4_0_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb32 = k / 32;
    const int nb = (k + 255) / 256;
    dequantize_block_q4_0<<<nb, 32, 0, stream>>>(vx, y, nb32);
}

template<typename dst_t>
static void dequantize_row_q4_1_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb32 = k / 32;
    const int nb = (k + 255) / 256;
    dequantize_block_q4_1<<<nb, 32, 0, stream>>>(vx, y, nb32);
}

template<typename dst_t>
static void dequantize_row_q4_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q4_K<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q5_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q5_K<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q6_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q6_K<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq2_xxs_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq2_xxs<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq2_xs_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq2_xs<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq2_s_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq2_s<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq3_xxs_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq3_xxs<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq3_s_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq3_s<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq1_s_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq1_s<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq4_nl_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb32 = k / QK4_NL;
    const int nb = (k + QK_K - 1) / QK_K;
    dequantize_block_iq4_nl<<<nb, 32, 0, stream>>>(vx, y, nb32);
}

template<typename dst_t>
static void dequantize_row_iq1_m_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq1_m<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq4_xs_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = (k + QK_K - 1) / QK_K;
    dequantize_block_iq4_xs<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_mxfp4_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = (k + QK_K - 1) / QK_K;
    dequantize_block_mxfp4<<<nb, 32, 0, stream>>>(vx, y);
}

template <typename dst_t>
static __global__ void dequantize_block_nvfp4(
        const void * __restrict__ vx,
        dst_t * __restrict__ yy,
        const int64_t ne) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.y + threadIdx.y;
    const int     tid = threadIdx.x;

    const int64_t base = i * QK_NVFP4;
    if (base >= ne) {
        return;
    }

    const block_nvfp4 * x = (const block_nvfp4 *) vx;
    const block_nvfp4 & xb = x[i];

    const int sub = tid / (QK_NVFP4_SUB / 2);
    const int j = tid % (QK_NVFP4_SUB / 2);

    const float d = ggml_cuda_ue4m3_to_fp32(xb.d[sub]);
    const uint8_t q = xb.qs[sub * (QK_NVFP4_SUB / 2) + j];

    const int64_t y0 = base + sub * QK_NVFP4_SUB + j;
    const int64_t y1 = y0 + QK_NVFP4_SUB / 2;

    yy[y0] = ggml_cuda_cast<dst_t>(d * kvalues_mxfp4[q & 0x0F]);
    yy[y1] = ggml_cuda_cast<dst_t>(d * kvalues_mxfp4[q >> 4]);
}

template <typename dst_t>
static void dequantize_row_nvfp4_cuda(
        const void * vx,
        dst_t * y,
        const int64_t k,
        cudaStream_t stream) {
    GGML_ASSERT(k % QK_NVFP4 == 0);
    const int nb = k / QK_NVFP4;
    dequantize_block_nvfp4<<<(nb + 7)/8, dim3(32, 8), 0, stream>>>(vx, y, k);
}
template <typename src_t, typename dst_t>
static __global__ void convert_unary(
        const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t ne00, const int64_t ne01,
        const int64_t ne0203, const uint3 ne02,
        const int64_t s01, const int64_t s02, const int64_t s03) {
    const int64_t i00 = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (i00 >= ne00) {
        return;
    }

    const src_t * x = (const src_t *) vx;

    for (int64_t i01 = blockIdx.y; i01 < ne01; i01 += gridDim.y) {
        for (int64_t i0203 = blockIdx.z; i0203 < ne0203; i0203 += gridDim.z) {
            const uint2 dm = fast_div_modulo((uint32_t)i0203, ne02);
            const int64_t i02 = dm.y;
            const int64_t i03 = dm.x;

            const int64_t ix = i03*s03 + i02*s02 + i01*s01 + i00;
            const int64_t iy = (i0203*ne01 + i01)*ne00 + i00;
            y[iy] = ggml_cuda_cast<dst_t>(x[ix]);
        }
    }
}

template <typename T> struct alignas(sizeof(T)*4) cvt_vec4 { T v[4]; };

// four elements per thread, so a warp moves 512B (RDNA) / 1k (CDNA) per load
template <typename src_t, typename dst_t>
static __global__ void convert_unary_cont_vec4(
        const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t k4) {
    const int64_t i = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k4) {
        return;
    }

    const cvt_vec4<src_t> xv = ((const cvt_vec4<src_t> *) vx)[i];

    cvt_vec4<dst_t> yv;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        yv.v[j] = ggml_cuda_cast<dst_t>(xv.v[j]);
    }

    ((cvt_vec4<dst_t> *) y)[i] = yv;
}

template <typename src_t, typename dst_t>
static void convert_unary_cuda(const void * vx, dst_t * y,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t s01, const int64_t s02, const int64_t s03, cudaStream_t stream) {
    const int64_t ne0203 = ne02*ne03;
    const uint3 ne02_fdv = init_fastdiv_values(ne02);
    const dim3 num_blocks((ne00 + CUDA_DEQUANTIZE_BLOCK_SIZE - 1) / CUDA_DEQUANTIZE_BLOCK_SIZE, (int)std::min(ne01, (int64_t)65535), (int)std::min(ne0203, (int64_t)65535));
    convert_unary<src_t><<<num_blocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>
        (vx, y, ne00, ne01, ne0203, ne02_fdv, s01, s02, s03);
}

template <typename src_t, typename dst_t>
static void convert_unary_cont_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    if (k % 4 == 0 &&
        (uintptr_t) vx % alignof(cvt_vec4<src_t>) == 0 &&
        (uintptr_t) y  % alignof(cvt_vec4<dst_t>) == 0) {
        const int64_t k4 = k/4;
        const int64_t num_blocks = (k4 + CUDA_DEQUANTIZE_BLOCK_SIZE - 1) / CUDA_DEQUANTIZE_BLOCK_SIZE;
        convert_unary_cont_vec4<src_t, dst_t><<<num_blocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>(vx, y, k4);
        return;
    }

    convert_unary_cuda<src_t>(vx, y, k, 1, 1, 1, k, k, k, stream);
}

to_bf16_cuda_t ggml_get_to_bf16_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
            return dequantize_block_cont_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cont_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_TQ1_0:
            return dequantize_block_cont_cuda<QK_K, QR_TQ1_0, dequantize_tq1_0>;
        case GGML_TYPE_TQ2_0:
            return dequantize_block_cont_cuda<QK_K, QR_TQ2_0, dequantize_tq2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_row_q4_0_cuda;
        case GGML_TYPE_Q4_1:
            return dequantize_row_q4_1_cuda;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cont_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cont_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cont_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_Q2_K:
            return dequantize_row_q2_K_cuda;
        case GGML_TYPE_Q3_K:
            return dequantize_row_q3_K_cuda;
        case GGML_TYPE_Q4_K:
            return dequantize_row_q4_K_cuda;
        case GGML_TYPE_Q5_K:
            return dequantize_row_q5_K_cuda;
        case GGML_TYPE_Q6_K:
            return dequantize_row_q6_K_cuda;
        case GGML_TYPE_IQ2_XXS:
            return dequantize_row_iq2_xxs_cuda;
        case GGML_TYPE_IQ2_XS:
            return dequantize_row_iq2_xs_cuda;
        case GGML_TYPE_IQ2_S:
            return dequantize_row_iq2_s_cuda;
        case GGML_TYPE_IQ3_XXS:
            return dequantize_row_iq3_xxs_cuda;
        case GGML_TYPE_IQ1_S:
            return dequantize_row_iq1_s_cuda;
        case GGML_TYPE_IQ1_M:
            return dequantize_row_iq1_m_cuda;
        case GGML_TYPE_IQ4_NL:
            return dequantize_row_iq4_nl_cuda;
        case GGML_TYPE_IQ4_XS:
            return dequantize_row_iq4_xs_cuda;
        case GGML_TYPE_IQ3_S:
            return dequantize_row_iq3_s_cuda;
        case GGML_TYPE_MXFP4:
            return dequantize_row_mxfp4_cuda;
        case GGML_TYPE_NVFP4:
            return dequantize_row_nvfp4_cuda;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cont_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_F32:
            return convert_unary_cont_cuda<float>;
        case GGML_TYPE_F16:
            return convert_unary_cont_cuda<half>;
        case GGML_TYPE_NF4:
            return dequantize_row_nf4_cuda;
        case GGML_TYPE_TQ3_0:
            return dequantize_row_tq3_0_cuda;
        case GGML_TYPE_TQ4_0:
            return dequantize_row_tq4_0_cuda;
        case GGML_TYPE_PQ5_0:
            return dequantize_row_pq5_0_cuda;
        case GGML_TYPE_PQ3_0:
            return dequantize_row_pq3_0_cuda;
        case GGML_TYPE_PQ4_0:
            return dequantize_row_pq4_0_cuda;
        case GGML_TYPE_PQ4_1:
            return dequantize_row_pq4_1_cuda;
        case GGML_TYPE_PQ4_2:
            return dequantize_row_pq4_2_cuda;
        default:
            return nullptr;
    }
}

to_fp16_cuda_t ggml_get_to_fp16_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
            return dequantize_block_cont_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cont_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_TQ1_0:
            return dequantize_block_cont_cuda<QK_K, QR_TQ1_0, dequantize_tq1_0>;
        case GGML_TYPE_TQ2_0:
            return dequantize_block_cont_cuda<QK_K, QR_TQ2_0, dequantize_tq2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_row_q4_0_cuda;
        case GGML_TYPE_Q4_1:
            return dequantize_row_q4_1_cuda;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cont_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cont_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            if (fp16_available(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
                return dequantize_block_q8_0_f16_cuda;
            }
            return dequantize_block_cont_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_Q2_K:
            return dequantize_row_q2_K_cuda;
        case GGML_TYPE_Q3_K:
            return dequantize_row_q3_K_cuda;
        case GGML_TYPE_Q4_K:
            return dequantize_row_q4_K_cuda;
        case GGML_TYPE_Q5_K:
            return dequantize_row_q5_K_cuda;
        case GGML_TYPE_Q6_K:
            return dequantize_row_q6_K_cuda;
        case GGML_TYPE_IQ2_XXS:
            return dequantize_row_iq2_xxs_cuda;
        case GGML_TYPE_IQ2_XS:
            return dequantize_row_iq2_xs_cuda;
        case GGML_TYPE_IQ2_S:
            return dequantize_row_iq2_s_cuda;
        case GGML_TYPE_IQ3_XXS:
            return dequantize_row_iq3_xxs_cuda;
        case GGML_TYPE_IQ1_S:
            return dequantize_row_iq1_s_cuda;
        case GGML_TYPE_IQ1_M:
            return dequantize_row_iq1_m_cuda;
        case GGML_TYPE_IQ4_NL:
            return dequantize_row_iq4_nl_cuda;
        case GGML_TYPE_IQ4_XS:
            return dequantize_row_iq4_xs_cuda;
        case GGML_TYPE_IQ3_S:
            return dequantize_row_iq3_s_cuda;
        case GGML_TYPE_MXFP4:
            return dequantize_row_mxfp4_cuda;
        case GGML_TYPE_NVFP4:
            return dequantize_row_nvfp4_cuda;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cont_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_NF4:
            return dequantize_row_nf4_cuda;
        case GGML_TYPE_TQ3_0:
            return dequantize_row_tq3_0_cuda;
        case GGML_TYPE_TQ4_0:
            return dequantize_row_tq4_0_cuda;
        case GGML_TYPE_PQ5_0:
            return dequantize_row_pq5_0_cuda;
        case GGML_TYPE_PQ3_0:
            return dequantize_row_pq3_0_cuda;
        case GGML_TYPE_PQ4_0:
            return dequantize_row_pq4_0_cuda;
        case GGML_TYPE_PQ4_1:
            return dequantize_row_pq4_1_cuda;
        case GGML_TYPE_PQ4_2:
            return dequantize_row_pq4_2_cuda;
        case GGML_TYPE_F32:
            return convert_unary_cont_cuda<float>;
        case GGML_TYPE_BF16:
            return convert_unary_cont_cuda<nv_bfloat16>;
        default:
            return nullptr;
    }
}

to_fp32_cuda_t ggml_get_to_fp32_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
            return dequantize_block_cont_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cont_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_TQ1_0:
            return dequantize_block_cont_cuda<QK_K, QR_TQ1_0, dequantize_tq1_0>;
        case GGML_TYPE_TQ2_0:
            return dequantize_block_cont_cuda<QK_K, QR_TQ2_0, dequantize_tq2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_row_q4_0_cuda;
        case GGML_TYPE_Q4_1:
            return dequantize_row_q4_1_cuda;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cont_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cont_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cont_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_Q2_K:
            return dequantize_row_q2_K_cuda;
        case GGML_TYPE_Q3_K:
            return dequantize_row_q3_K_cuda;
        case GGML_TYPE_Q4_K:
            return dequantize_row_q4_K_cuda;
        case GGML_TYPE_Q5_K:
            return dequantize_row_q5_K_cuda;
        case GGML_TYPE_Q6_K:
            return dequantize_row_q6_K_cuda;
        case GGML_TYPE_IQ2_XXS:
            return dequantize_row_iq2_xxs_cuda;
        case GGML_TYPE_IQ2_XS:
            return dequantize_row_iq2_xs_cuda;
        case GGML_TYPE_IQ2_S:
            return dequantize_row_iq2_s_cuda;
        case GGML_TYPE_IQ3_XXS:
            return dequantize_row_iq3_xxs_cuda;
        case GGML_TYPE_IQ1_S:
            return dequantize_row_iq1_s_cuda;
        case GGML_TYPE_IQ1_M:
            return dequantize_row_iq1_m_cuda;
        case GGML_TYPE_IQ4_NL:
            return dequantize_row_iq4_nl_cuda;
        case GGML_TYPE_IQ4_XS:
            return dequantize_row_iq4_xs_cuda;
        case GGML_TYPE_IQ3_S:
            return dequantize_row_iq3_s_cuda;
        case GGML_TYPE_MXFP4:
            return dequantize_row_mxfp4_cuda;
        case GGML_TYPE_NVFP4:
            return dequantize_row_nvfp4_cuda;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cont_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_NF4:
            return dequantize_row_nf4_cuda;
        case GGML_TYPE_TQ3_0:
            return dequantize_row_tq3_0_cuda;
        case GGML_TYPE_TQ4_0:
            return dequantize_row_tq4_0_cuda;
        case GGML_TYPE_PQ5_0:
            return dequantize_row_pq5_0_cuda;
        case GGML_TYPE_PQ3_0:
            return dequantize_row_pq3_0_cuda;
        case GGML_TYPE_PQ4_0:
            return dequantize_row_pq4_0_cuda;
        case GGML_TYPE_PQ4_1:
            return dequantize_row_pq4_1_cuda;
        case GGML_TYPE_PQ4_2:
            return dequantize_row_pq4_2_cuda;
        case GGML_TYPE_F16:
            return convert_unary_cont_cuda<half>;
        case GGML_TYPE_BF16:
            return convert_unary_cont_cuda<nv_bfloat16>;
        default:
            return nullptr;
    }
}

to_fp16_rows_cuda_t ggml_get_to_fp16_rows_cuda(ggml_type type) {
    if (type == GGML_TYPE_Q8_0 && fp16_available(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
        return dequantize_block_q8_0_f16_rows_cuda;
    }
    return nullptr;
}

to_fp16_nc_cuda_t ggml_get_to_fp16_nc_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            return convert_unary_cuda<float>;
        case GGML_TYPE_Q1_0:
            return dequantize_block_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_TQ1_0:
            return dequantize_block_cuda<QK_K, QR_TQ1_0, dequantize_tq1_0>;
        case GGML_TYPE_TQ2_0:
            return dequantize_block_cuda<QK_K, QR_TQ2_0, dequantize_tq2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_block_cuda<QK4_0, QR4_0, dequantize_q4_0>;
        case GGML_TYPE_Q4_1:
            return dequantize_block_cuda<QK4_1, QR4_1, dequantize_q4_1>;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_BF16:
            return convert_unary_cuda<nv_bfloat16>;
        default:
            return nullptr;
    }
}

to_bf16_nc_cuda_t ggml_get_to_bf16_nc_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            return convert_unary_cuda<float, nv_bfloat16>;
        case GGML_TYPE_Q1_0:
            return dequantize_block_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_TQ1_0:
            return dequantize_block_cuda<QK_K, QR_TQ1_0, dequantize_tq1_0>;
        case GGML_TYPE_TQ2_0:
            return dequantize_block_cuda<QK_K, QR_TQ2_0, dequantize_tq2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_block_cuda<QK4_0, QR4_0, dequantize_q4_0>;
        case GGML_TYPE_Q4_1:
            return dequantize_block_cuda<QK4_1, QR4_1, dequantize_q4_1>;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_F16:
            return convert_unary_cuda<half, nv_bfloat16>;
        default:
            return nullptr;
    }
}

to_fp32_nc_cuda_t ggml_get_to_fp32_nc_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F16:
            return convert_unary_cuda<half, float>;
        case GGML_TYPE_Q1_0:
            return dequantize_block_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_TQ1_0:
            return dequantize_block_cuda<QK_K, QR_TQ1_0, dequantize_tq1_0>;
        case GGML_TYPE_TQ2_0:
            return dequantize_block_cuda<QK_K, QR_TQ2_0, dequantize_tq2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_block_cuda<QK4_0, QR4_0, dequantize_q4_0>;
        case GGML_TYPE_Q4_1:
            return dequantize_block_cuda<QK4_1, QR4_1, dequantize_q4_1>;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_BF16:
            return convert_unary_cuda<nv_bfloat16, float>;
        default:
            return nullptr;
    }
}
