#include "quantize.cuh"
#include "fwht.cuh"
#include <cstdint>

// HIP (AMD): wavefronts are lockstep, __syncwarp() is not needed
#if defined(GGML_USE_HIP)
#define GGML_CUDA_SYNCWARP() do {} while(0)
#else
#define GGML_CUDA_SYNCWARP() __syncwarp()
#endif

__launch_bounds__(CUDA_QUANTIZE_BLOCK_SIZE, 1)
static __global__ void quantize_q8_1(
        const float * __restrict__ x, void * __restrict__ vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const uint32_t ne1, const uint3 ne2) {
    const int64_t i0 = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i3 = fastdiv(blockIdx.z, ne2);
    const int64_t i2 = blockIdx.z - i3*ne2.z;
    const int64_t i1 = blockIdx.y;

    const int64_t & i00 = i0;
    const int64_t & i01 = i1;
    const int64_t & i02 = i2;
    const int64_t & i03 = i3;

    const int64_t i_cont = ((i3*ne2.z + i2) * ne1 + i1) * ne0 + i0;

    block_q8_1 * y = (block_q8_1 *) vy;

    const int64_t ib  = i_cont / QK8_1; // block index
    const int64_t iqs = i_cont % QK8_1; // quant index

    const float xi = i0 < ne00 ? x[i03*s03 + i02*s02 + i01*s01 + i00] : 0.0f;
    float amax = fabsf(xi);
    float sum = xi;

    amax = warp_reduce_max<QK8_1>(amax);
    sum  = warp_reduce_sum<QK8_1>(sum);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    y[ib].qs[iqs] = q;

    if (iqs > 0) {
        return;
    }

    y[ib].ds = make_half2(d, sum);
}

// Vectorized float4 -> char4 Q8_1 quantization: 8 threads per 32-element block_q8_1 (4x fewer threads,
// 128-bit coalesced float4 loads, 32-bit char4 stores, 3-step warp shuffle instead of 5-step).
__launch_bounds__(CUDA_QUANTIZE_BLOCK_SIZE, 1)
static __global__ void quantize_q8_1_vec4(
        const float * __restrict__ x, void * __restrict__ vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const uint32_t ne1, const uint3 ne2) {
    const int64_t i0 = ((int64_t) blockDim.x * blockIdx.x + threadIdx.x) * 4;
    if (i0 >= ne0) {
        return;
    }

    const int64_t i3 = fastdiv(blockIdx.z, ne2);
    const int64_t i2 = blockIdx.z - i3 * ne2.z;
    const int64_t i1 = blockIdx.y;

    const int64_t i_cont = ((i3 * ne2.z + i2) * ne1 + i1) * ne0 + i0;

    block_q8_1 * y   = (block_q8_1 *) vy;
    const int64_t ib = i_cont / QK8_1;
    const int     iq = (int) ((i_cont % QK8_1) >> 2); // 0..7

    const float4 * x4 = (const float4 *) x;
    const float4 xi = i0 < ne00
        ? x4[(i3 * s03 + i2 * s02 + i1 * s01 + i0) >> 2]
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
    float sum  = (xi.x + xi.y) + (xi.z + xi.w);

#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
        sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset, WARP_SIZE);
    }

    const float d     = amax * (1.0f / 127.0f);
    const float d_inv = amax == 0.0f ? 0.0f : (127.0f / amax);
    char4 q;
    q.x = (int8_t) roundf(xi.x * d_inv);
    q.y = (int8_t) roundf(xi.y * d_inv);
    q.z = (int8_t) roundf(xi.z * d_inv);
    q.w = (int8_t) roundf(xi.w * d_inv);

    ((char4 *) y[ib].qs)[iq] = q;
    if (iq == 0) {
        y[ib].ds = make_half2(d, sum);
    }
}

__device__ __forceinline__ uint8_t compute_e8m0_scale(float amax) {
    if (!(amax > 0.0f)) {
        return 0;
    }

    // FP4 E2M1: max exponent (unbiased) is 2.
    constexpr int FP4_E2M1_EMAX = 2;

    const float e = log2f(amax);

    // "even" -> round-to-nearest integer, ties-to-even
    const int e_int = __float2int_rn(e);

    const int shared_exp = e_int - FP4_E2M1_EMAX;

    int biased = shared_exp + 127;

    biased = max(biased, 0);
    biased = min(biased, 254);

    return static_cast<uint8_t>(biased);
}

// quantize values in the format mxfp4 is stored which is interleaved nibbles
// i.e. a block a0-a31 is represented as a0a16,a1a17 ...a15a31
static __global__ void quantize_mmq_mxfp4(const float * __restrict__ x,
                                          const int32_t * __restrict__ ids,
                                          void * __restrict__ vy,
                                          const int64_t ne00,
                                          const int64_t s01,
                                          const int64_t s02,
                                          const int64_t s03,
                                          const int64_t ne0,
                                          const int     ne1,
                                          const int     ne2) {
    constexpr int vals_per_scale = 32;
    constexpr int vals_per_warp  = 2 * vals_per_scale;  // Each warp processes 2 blocks of 32 = 64 values

    const int warp_id = threadIdx.y;
    const int lane_id_32 = threadIdx.x;

    const int nwarps = blockDim.y;

    const int64_t warp_start_offset = (blockIdx.y * nwarps + warp_id) * vals_per_warp;

    if (warp_start_offset >= ne0) {
        return;
    }

    const int64_t i1 = blockIdx.x;
    const int64_t i2 = blockIdx.z % ne2;
    const int64_t i3 = blockIdx.z / ne2;

    const int64_t i01 = ids ? ids[i1] : i1;
    const int64_t i02 = i2;
    const int64_t i03 = i3;

    block_fp4_mmq * y = (block_fp4_mmq *) vy;

    const int64_t block_fp4_mmq_size = 8 * QK_MXFP4;  // 256 values
    const int64_t ib0                = blockIdx.z * ((int64_t) ne1 * (ne0 / block_fp4_mmq_size));
    const int64_t ib = ib0 + (warp_start_offset / block_fp4_mmq_size) * ne1 + blockIdx.x;
    const int64_t quad_idx_in_block  = (warp_start_offset % block_fp4_mmq_size) / vals_per_warp;

    const int group_id = lane_id_32 / 4;
    const int lane_in_group = lane_id_32 % 4;
    const int base = group_id * 2;
    char2 * yqs2 = (char2 *) y[ib].qs;

    const int64_t base_pos = i03 * s03 + i02 * s02 + i01 * s01;

    uint8_t scales[2];

#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int64_t i0 = warp_start_offset + b * vals_per_scale + lane_id_32;
        const float xi = (i0 < ne00) ? x[base_pos + i0] : 0.0f;

        float amax = fabsf(xi);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, mask, WARP_SIZE));
        }

        const uint8_t e = compute_e8m0_scale(amax);
        scales[b] = e;
        const float inv_s = (amax == 0.0f) ? 0.0f : __frcp_rn(ggml_cuda_e8m0_to_fp32(e));

#if CUDART_VERSION >= 12080
        const float scaled_val = xi * inv_s;

        const float val0 = __shfl_sync(0xFFFFFFFF, scaled_val, base, WARP_SIZE);
        const float val1 = __shfl_sync(0xFFFFFFFF, scaled_val, base + 16, WARP_SIZE);
        const float val2 = __shfl_sync(0xFFFFFFFF, scaled_val, base + 1, WARP_SIZE);
        const float val3 = __shfl_sync(0xFFFFFFFF, scaled_val, base + 17, WARP_SIZE);

        if (lane_in_group == 0) {
            __nv_fp4x4_e2m1 fp4_packed(make_float4(val0, val1, val2, val3));

            yqs2[quad_idx_in_block * 16 + b * 8 + group_id] = *(char2 *) &fp4_packed;
        }
#else
        // Fallback: manual FP4 conversion using LUT
        const uint8_t q_val = ggml_cuda_float_to_fp4_e2m1(xi, inv_s);

        const uint8_t q_lo_0 = __shfl_sync(0xFFFFFFFF, q_val, base,      WARP_SIZE);
        const uint8_t q_lo_1 = __shfl_sync(0xFFFFFFFF, q_val, base + 1,  WARP_SIZE);
        const uint8_t q_hi_0 = __shfl_sync(0xFFFFFFFF, q_val, base + 16, WARP_SIZE);
        const uint8_t q_hi_1 = __shfl_sync(0xFFFFFFFF, q_val, base + 17, WARP_SIZE);

        if (lane_in_group == 0) {
            char2 q;
            q.x = (q_hi_0 << 4) | q_lo_0;
            q.y = (q_hi_1 << 4) | q_lo_1;
            yqs2[quad_idx_in_block * 16 + b * 8 + group_id] = q;
        }
#endif // CUDART_VERSION >= 12080
    }

    if (lane_id_32 == 0) {
        // Store 2 scales packed into 1 uint32
        y[ib].d4[quad_idx_in_block] = (scales[1] << 8) | scales[0];
    }
}

template <mmq_q8_1_ds_layout ds_layout>
static __global__ void quantize_mmq_q8_1(
        const float * __restrict__ x, const int32_t * __restrict__ ids, void * __restrict__ vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int ne1, const int ne2) {

    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;

    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i1 = blockIdx.x;
    const int64_t i2 = blockIdx.z % ne2;
    const int64_t i3 = blockIdx.z / ne2;

    const int64_t i00 = i0;
    const int64_t i01 = ids ? ids[i1] : i1;
    const int64_t i02 = i2;
    const int64_t i03 = i3;

    const float4 * x4 = (const float4 *) x;

    block_q8_1_mmq * y = (block_q8_1_mmq *) vy;

    const int64_t ib0 = blockIdx.z*((int64_t)gridDim.x*gridDim.y*blockDim.x/QK8_1); // first block of channel
    const int64_t ib  = ib0 + (i0 / (4*QK8_1))*ne1 + blockIdx.x;                    // block index in channel
    const int64_t iqs = i0 % (4*QK8_1);                                             // quant index in block

    // Load 4 floats per thread and calculate max. abs. value between them:
    const float4 xi = i0 < ne00 ? x4[(i03*s03 + i02*s02 + i01*s01 + i00)/4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));

    // Exchange max. abs. value between vals_per_scale/4 threads.
#pragma unroll
    for (int offset = vals_per_scale/8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    }

    float sum;
    if (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        sum = xi.x + xi.y + xi.z + xi.w;

        // Calculate sums across vals_per_sum/4 threads.
#pragma unroll
        for (int offset = vals_per_sum/8; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset, WARP_SIZE);
        }
    }

    const float d_inv = 127.0f / amax;
    char4 q;
    q.x = roundf(xi.x*d_inv);
    q.y = roundf(xi.y*d_inv);
    q.z = roundf(xi.z*d_inv);
    q.w = roundf(xi.w*d_inv);

    // Write back 4 int8 values as a single 32 bit value for better memroy bandwidth:
    char4 * yqs4 = (char4 *) y[ib].qs;
    yqs4[iqs/4] = q;

    if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        if (iqs % 16 != 0 || iqs >= 96) {
            return;
        }

        y[ib].d2s6[2 + iqs/16] = sum;

        if (iqs % 64 != 0) {
            return;
        }

        const float d = 1.0f / d_inv;

        y[ib].d2s6[iqs/64] = d;

        return;
    }

    if (iqs % 32 != 0) {
        return;
    }

    const float d = 1.0f / d_inv;

    if (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
        y[ib].ds4[iqs/32] = make_half2(d, sum);
    } else {
        y[ib].d4[iqs/32]  = d;
    }
}

// Permute activations to even-then-odd order within each 32-element group.
// Maps [a0,a1,a2,...,a31] → [a0,a2,a4,...,a30, a1,a3,a5,...,a31].
// This compensates for PQ4_0's consecutive-pair nibble packing (qs[j] = elem[2j] | elem[2j+1]<<4)
// so that the TQ4_0 mmvq kernel produces correct dp4a pairings.
// One thread per 32-element group, grid-stride.
static __global__ void permute_even_odd_32_kernel(float * __restrict__ x, const int64_t n) {
    for (int64_t base = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 32;
         base < n;
         base += (int64_t)gridDim.x * blockDim.x * 32) {
        float tmp[32];
        #pragma unroll
        for (int i = 0; i < 32; i++) {
            tmp[i] = x[base + i];
        }
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            x[base + i]      = tmp[2*i];      // even: 0,2,4,...,30
            x[base + 16 + i] = tmp[2*i + 1];  // odd:  1,3,5,...,31
        }
    }
}

// FWHT kernel: in-place Walsh-Hadamard Transform per 128-element block.
// One thread per block, serial butterfly. Used for two-pass FWHT + Q8_1.
static __global__ void fwht_128_inplace(float * x, const int64_t n) {
    const int64_t blk = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk * 128 >= n) return;
    float * p = x + blk * 128;
    for (int s = 1; s < 128; s <<= 1) {
        for (int i = 0; i < 128; i += 2*s) {
            for (int j = 0; j < s; j++) {
                const float a = p[i+j], b = p[i+j+s];
                p[i+j] = a + b; p[i+j+s] = a - b;
            }
        }
    }
    constexpr float norm = 0.08838834764831845f; // 1/sqrt(128)
    for (int j = 0; j < 128; j++) p[j] *= norm;
}

// FWHT kernel: in-place Walsh-Hadamard Transform per 32-element block.
// One thread per block, serial butterfly (fast enough for activation rotation).
static __global__ void fwht_32_inplace(float * x, const int64_t n) {
    const int64_t blk = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk * 32 >= n) return;
    float * p = x + blk * 32;
    for (int s = 1; s < 32; s <<= 1) {
        for (int i = 0; i < 32; i += 2*s) {
            for (int j = 0; j < s; j++) {
                const float a = p[i+j], b = p[i+j+s];
                p[i+j] = a + b; p[i+j+s] = a - b;
            }
        }
    }
    for (int j = 0; j < 32; j++) p[j] *= 0.17677669529663689f; // 1/sqrt(32)
}

// Fused FWHT(128) + Q8_1 quantize for mmvq path.
// Each warp (32 threads × 4 elements) processes one 128-element FWHT block via shared memory.
// After FWHT, each group of 8 threads quantizes one 32-element Q8_1 block.
// Grid: (ne0 / (nwarps*128), ne1, ne2*ne3), block: (CUDA_QUANTIZE_BLOCK_SIZE)
__launch_bounds__(CUDA_QUANTIZE_BLOCK_SIZE, 1)
static __global__ void quantize_q8_1_fwht(
        const float * __restrict__ x, void * __restrict__ vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const uint3 ne2_fastdiv) {

    constexpr int nwarps = CUDA_QUANTIZE_BLOCK_SIZE / WARP_SIZE;

    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane    = threadIdx.x % WARP_SIZE;

    // Each warp handles 128 elements (4 per thread)
    const int64_t i0 = ((int64_t)blockIdx.x * nwarps + warp_id) * 128 + lane * 4;
    if (i0 >= ne0) return;

    const int64_t i3 = fastdiv(blockIdx.z, ne2_fastdiv);
    const int64_t i2 = blockIdx.z - i3 * ne2_fastdiv.z;
    const int64_t i1 = blockIdx.y;

    // Phase 1: Coalesced float4 load
    const int64_t src_off = i3*s03 + i2*s02 + i1*s01;
    float v0, v1, v2, v3;
    if (i0 + 3 < ne00 && s01 == ne00) {
        // Contiguous + in bounds: fast float4 load
        const float4 * x4 = (const float4 *)x;
        const float4 xi = x4[(src_off + i0) / 4];
        v0 = xi.x; v1 = xi.y; v2 = xi.z; v3 = xi.w;
    } else {
        v0 = (i0 + 0 < ne00) ? x[src_off + i0 + 0] : 0.0f;
        v1 = (i0 + 1 < ne00) ? x[src_off + i0 + 1] : 0.0f;
        v2 = (i0 + 2 < ne00) ? x[src_off + i0 + 2] : 0.0f;
        v3 = (i0 + 3 < ne00) ? x[src_off + i0 + 3] : 0.0f;
    }

    // Phase 2: 128-element FWHT in registers + warp shuffles (zero shared memory).
    // s=1: pairs (4t, 4t+1) and (4t+2, 4t+3) — register-only
    {
        const float a0 = v0, b0 = v1, a1 = v2, b1 = v3;
        v0 = a0 + b0; v1 = a0 - b0;
        v2 = a1 + b1; v3 = a1 - b1;
    }
    // s=2: pairs (4t, 4t+2) and (4t+1, 4t+3) — register-only
    {
        const float a0 = v0, b0 = v2, a1 = v1, b1 = v3;
        v0 = a0 + b0; v2 = a0 - b0;
        v1 = a1 + b1; v3 = a1 - b1;
    }
    // s=4,8,16,32,64: warp shuffle
    #pragma unroll
    for (int s = 4; s < 128; s <<= 1) {
        const int delta = s >> 2;
        const float p0 = __shfl_xor_sync(0xFFFFFFFF, v0, delta);
        const float p1 = __shfl_xor_sync(0xFFFFFFFF, v1, delta);
        const float p2 = __shfl_xor_sync(0xFFFFFFFF, v2, delta);
        const float p3 = __shfl_xor_sync(0xFFFFFFFF, v3, delta);
        if ((lane & delta) == 0) {
            v0 += p0; v1 += p1; v2 += p2; v3 += p3;
        } else {
            v0 = p0 - v0; v1 = p1 - v1; v2 = p2 - v2; v3 = p3 - v3;
        }
    }

    // Phase 3: FWHT normalization (1/sqrt(128))
    constexpr float fwht_norm = 0.08838834764831845f;
    v0 *= fwht_norm; v1 *= fwht_norm; v2 *= fwht_norm; v3 *= fwht_norm;

    // Phase 4: Q8_1 quantization (8 threads per 32-element block)
    block_q8_1 * y = (block_q8_1 *)vy;
    const int64_t i_cont = ((i3*ne2_fastdiv.z + i2) * ne1 + i1) * ne0 + i0;
    const int64_t ib  = i_cont / QK8_1;
    const int     iqs = (int)(i_cont % QK8_1);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    float sum  = v0 + v1 + v2 + v3;

    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset));
        sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset);
    }

    const float d = amax / 127.0f, id = d ? 1.0f/d : 0.0f;
    y[ib].qs[iqs + 0] = (int8_t)rintf(v0 * id);
    y[ib].qs[iqs + 1] = (int8_t)rintf(v1 * id);
    y[ib].qs[iqs + 2] = (int8_t)rintf(v2 * id);
    y[ib].qs[iqs + 3] = (int8_t)rintf(v3 * id);
    if (iqs == 0) y[ib].ds = make_half2(d, d * sum);
}

// PolarQuant: FWHT-rotate activations before standard Q8_1 quantize (mmvq path).
// PQ4_0 mmq path hits needs_fwht_mmq_fused first and returns early — no double-FWHT.
static bool needs_fwht_quantize(ggml_type t) {
    return t == GGML_TYPE_PQ3_0 || t == GGML_TYPE_PQ4_0 || t == GGML_TYPE_PQ4_1;
}

// Returns true if we can use the fused FWHT+Q8_1 mmq kernel (128-element FWHT, D4 layout)
static bool needs_fwht_mmq_fused(ggml_type t) {
    return t == GGML_TYPE_PQ4_0 || t == GGML_TYPE_PQ4_1;
}

// Fused 128-element FWHT + Q8_1 quantization for mmq path (D4 layout only).
// Uses coalesced float4 loads (matching standard kernel) + shared memory FWHT.
// Each warp (32 threads × 4 elements) processes one 128-element FWHT block.
// Grid/indexing identical to quantize_mmq_q8_1<D4> — only FWHT is added between load and quantize.
__launch_bounds__(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1)
static __global__ void quantize_mmq_q8_1_fwht_128(
        const float * __restrict__ x, const int32_t * __restrict__ ids, void * __restrict__ vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int ne1, const int ne2) {

    const int lane = threadIdx.x % WARP_SIZE;

    // Same grid mapping as standard quantize_mmq_q8_1 kernel
    const int64_t i0 = ((int64_t)blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= ne0) return;

    const int64_t i1 = ids ? ids[blockIdx.x] : (int64_t)blockIdx.x;
    const int64_t i2 = blockIdx.z % ne2;
    const int64_t i3 = blockIdx.z / ne2;

    // Phase 1: Coalesced float4 load (identical to standard kernel)
    const float4 * x4 = (const float4 *) x;
    const float4 xi = i0 < ne00
        ? x4[(i3*s03 + i2*s02 + i1*s01 + i0) / 4]
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // Phase 2-3: 128-element FWHT butterfly in registers + warp shuffles.
    // Each thread holds 4 elements at indices [4*lane .. 4*lane+3].
    // s=1,2: pairs within each thread's 4 elements (register-only).
    // s=4..64: cross-thread pairs via __shfl_xor (delta = s/4).
    // Zero shared memory, zero sync barriers.
    float v0 = xi.x, v1 = xi.y, v2 = xi.z, v3 = xi.w;

    // s=1: pairs (4t, 4t+1) and (4t+2, 4t+3)
    {
        const float a0 = v0, b0 = v1, a1 = v2, b1 = v3;
        v0 = a0 + b0; v1 = a0 - b0;
        v2 = a1 + b1; v3 = a1 - b1;
    }
    // s=2: pairs (4t, 4t+2) and (4t+1, 4t+3)
    {
        const float a0 = v0, b0 = v2, a1 = v1, b1 = v3;
        v0 = a0 + b0; v2 = a0 - b0;
        v1 = a1 + b1; v3 = a1 - b1;
    }
    // s=4,8,16,32,64: warp shuffle
    #pragma unroll
    for (int s = 4; s < 128; s <<= 1) {
        const int delta = s >> 2;
        const float p0 = __shfl_xor_sync(0xFFFFFFFF, v0, delta);
        const float p1 = __shfl_xor_sync(0xFFFFFFFF, v1, delta);
        const float p2 = __shfl_xor_sync(0xFFFFFFFF, v2, delta);
        const float p3 = __shfl_xor_sync(0xFFFFFFFF, v3, delta);
        if ((lane & delta) == 0) {
            v0 += p0; v1 += p1; v2 += p2; v3 += p3;
        } else {
            v0 = p0 - v0; v1 = p1 - v1; v2 = p2 - v2; v3 = p3 - v3;
        }
    }

    // Phase 4: FWHT normalization (1/sqrt(128))
    constexpr float fwht_norm = 0.08838834764831845f;
    v0 *= fwht_norm; v1 *= fwht_norm; v2 *= fwht_norm; v3 *= fwht_norm;

    // Phase 5: Q8_1 D4 quantization (identical to standard kernel)
    block_q8_1_mmq * y = (block_q8_1_mmq *) vy;
    const int64_t ib0 = blockIdx.z * ((int64_t)gridDim.x * gridDim.y * blockDim.x / QK8_1);
    const int64_t ib  = ib0 + (i0 / (4*QK8_1)) * ne1 + blockIdx.x;
    const int64_t iqs = i0 % (4*QK8_1);

    float amax = fabsf(v0);
    amax = fmaxf(amax, fabsf(v1));
    amax = fmaxf(amax, fabsf(v2));
    amax = fmaxf(amax, fabsf(v3));

    // Reduce amax over 8 threads (32 elements per D4 scale)
    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    }

    const float d_inv = 127.0f / amax;
    char4 q;
    q.x = roundf(v0 * d_inv);
    q.y = roundf(v1 * d_inv);
    q.z = roundf(v2 * d_inv);
    q.w = roundf(v3 * d_inv);

    // Write 4 int8 values as single 32-bit store
    char4 * yqs4 = (char4 *) y[ib].qs;
    yqs4[iqs/4] = q;

    if (iqs % 32 != 0) return;
    y[ib].d4[iqs/32] = 1.0f / d_inv;
}

// File-scope globals for FWHT buffer (set by mmq dispatch, used by quantize callback)
static float * s_fwht_buf = nullptr;
static size_t  s_fwht_size = 0;

void set_fwht_buffer(float * buf, size_t size) {
    s_fwht_buf = buf;
    s_fwht_size = size;
}

void quantize_row_q8_1_cuda(
        const float * x, const int32_t * ids, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(!ids);
    GGML_ASSERT(ne0 % QK8_1 == 0);

    const uint3 ne2_fastdiv = init_fastdiv_values(ne2);

    if (needs_fwht_quantize(type_src0)) {
        // Fused FWHT(128) + Q8_1 quantize using warp-shuffle kernel.
        // Each warp handles one 128-element FWHT block → 4 Q8_1 output blocks.
        constexpr int64_t elems_per_block = (CUDA_QUANTIZE_BLOCK_SIZE / WARP_SIZE) * 128;
        const dim3 num_blocks((ne0 + elems_per_block - 1) / elems_per_block,
                              ne1, ne2*ne3);
        const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
        quantize_q8_1_fwht<<<num_blocks, block_size, 0, stream>>>(
            x, vy, ne00, s01, s02, s03, ne0, ne1, ne2_fastdiv);
    } else if (ne00 % 4 == 0 && ne0 % QK8_1 == 0 && s01 % 4 == 0 && s02 % 4 == 0 && s03 % 4 == 0 &&
               (((uintptr_t) x & 15u) == 0u)) {
        const int64_t n4 = ne0 >> 2;
        const int64_t block_num_x = (n4 + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
        const dim3 num_blocks(block_num_x, ne1, ne2*ne3);
        const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
        quantize_q8_1_vec4<<<num_blocks, block_size, 0, stream>>>(x, vy, ne00, s01, s02, s03, ne0, ne1, ne2_fastdiv);
    } else {
        const int64_t block_num_x = (ne0 + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
        const dim3 num_blocks(block_num_x, ne1, ne2*ne3);
        const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
        quantize_q8_1<<<num_blocks, block_size, 0, stream>>>(x, vy, ne00, s01, s02, s03, ne0, ne1, ne2_fastdiv);
    }
}

void quantize_mmq_q8_1_cuda(
        const float * x, const int32_t * ids, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(ne00 % 4 == 0);
    GGML_ASSERT(ne0 % (4*QK8_1) == 0);

    // PQ4_0: fused FWHT+Q8_1 with caching.
    // Within one forward pass, Q/K/V share activations and gate/up share activations.
    // Cache on (x, ne0, ne1) — NOT ids pointer, which changes per pool allocation
    // even when content is identical (MoE gate/up share routing within a layer).
    // Safe for CUDA graph: capture sees miss→kernel+copy, hit→copy. On replay the
    // kernel re-quantizes fresh data and copies to cache; subsequent copies propagate it.
    if (needs_fwht_mmq_fused(type_src0)) {
        static void *          s_mmq_cache     = nullptr;
        static const float *   s_mmq_last_x    = nullptr;
        static bool            s_mmq_last_has_ids = false;
        static int64_t         s_mmq_last_ne0  = 0;
        static int64_t         s_mmq_last_ne1  = 0;

        // Output size: (ne0/128) super-blocks × ne1 rows × ne2*ne3 slices × sizeof(block_q8_1_mmq)
        const int64_t n_blocks = (ne0 / (4*QK8_1)) * ne1 * ne2 * ne3;
        const size_t q8_bytes = n_blocks * sizeof(block_q8_1_mmq);

        // Allocate persistent cache once (before CUDA graph capture).
        constexpr size_t CACHE_SIZE = 512 * 1024; // 512KB covers any TG batch
        if (s_mmq_cache == nullptr) {
            CUDA_CHECK(cudaMalloc(&s_mmq_cache, CACHE_SIZE));
        }

        const bool has_ids = (ids != nullptr);
        const bool cacheable = (q8_bytes <= CACHE_SIZE);
        const bool cache_hit = cacheable &&
            x == s_mmq_last_x && has_ids == s_mmq_last_has_ids &&
            ne0 == s_mmq_last_ne0 && ne1 == s_mmq_last_ne1;

        if (cache_hit) {
            cudaMemcpyAsync(vy, s_mmq_cache, q8_bytes, cudaMemcpyDeviceToDevice, stream);
        } else {
            const int64_t block_num_y = (ne0 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
            const dim3 num_blocks(ne1, block_num_y, ne2*ne3);
            const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
            quantize_mmq_q8_1_fwht_128<<<num_blocks, block_size, 0, stream>>>(
                x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2);

            if (cacheable) {
                cudaMemcpyAsync(s_mmq_cache, vy, q8_bytes, cudaMemcpyDeviceToDevice, stream);
                s_mmq_last_x       = x;
                s_mmq_last_has_ids = has_ids;
                s_mmq_last_ne0     = ne0;
                s_mmq_last_ne1     = ne1;
            }
        }
        return;
    }

    // Mutable copies of stride params (may be overridden for FWHT buffer)
    int64_t cur_ne00 = ne00;
    int64_t cur_s01 = s01;
    int64_t cur_s02 = s02;
    int64_t cur_s03 = s03;

    // PolarQuant: FWHT-rotate activation before Q8_1 quantization (fallback for PQ3_0 or ids path)
    if (needs_fwht_quantize(type_src0)) {
        GGML_ASSERT(s_fwht_buf != nullptr);
        const int64_t n_rows = ne1 * ne2 * ne3;
        const size_t needed = (size_t)(ne0 * n_rows) * sizeof(float);
        if (s_fwht_buf != nullptr && needed <= s_fwht_size) {
            // Copy activation to contiguous FWHT buffer
            if (s01 == ne00 && ne0 == ne00) {
                // Contiguous: single bulk copy
                cudaMemcpyAsync(s_fwht_buf, x, needed, cudaMemcpyDeviceToDevice, stream);
            } else {
                // Non-contiguous or padded: copy row by row
                for (int64_t row = 0; row < n_rows; row++) {
                    const int64_t i1 = row % ne1;
                    const int64_t i2 = (row / ne1) % ne2;
                    const int64_t i3 = row / (ne1 * ne2);
                    cudaMemcpyAsync(s_fwht_buf + row * ne0,
                                    x + i3*s03 + i2*s02 + i1*s01,
                                    ne00 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
                    if (ne0 > ne00) {
                        cudaMemsetAsync(s_fwht_buf + row * ne0 + ne00, 0,
                                        (ne0 - ne00) * sizeof(float), stream);
                    }
                }
            }

            // Apply GPU FWHT in-place (128-element blocks)
            ggml_cuda_fwht_raw(s_fwht_buf, ne0 * n_rows, 128, stream);

            x = s_fwht_buf;
            cur_ne00 = ne0;
            cur_s01 = ne0;
            cur_s02 = ne0 * ne1;
            cur_s03 = ne0 * ne1 * ne2;
        }
    }

    // ne1 tends to assume the highest values, therefore use it as the "x" dimension of the CUDA grid:
    const int64_t block_num_y = (ne0 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(ne1, block_num_y, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    switch (mmq_get_q8_1_ds_layout(type_src0)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            if (needs_fwht_mmq_fused(type_src0) && cur_s01 == cur_ne00) {
                // Fused FWHT+Q8_1: coalesced loads + shared-memory FWHT + D4 quantize in one kernel.
                // Eliminates separate memcpy + FWHT kernel + quantize (3 launches → 1).
                quantize_mmq_q8_1_fwht_128
                    <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, cur_ne00, cur_s01, cur_s02, cur_s03, ne0, ne1, ne2);
            } else {
                quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4>
                    <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, cur_ne00, cur_s01, cur_s02, cur_s03, ne0, ne1, ne2);
            }
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4>
                <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, cur_ne00, cur_s01, cur_s02, cur_s03, ne0, ne1, ne2);
            break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D2S6>
                <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, cur_ne00, cur_s01, cur_s02, cur_s03, ne0, ne1, ne2);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

void quantize_mmq_mxfp4_cuda(const float *                    x,
                             const int32_t *                  ids,
                             void *                           vy,
                             [[maybe_unused]] const ggml_type type_src0,
                             const int64_t                    ne00,
                             const int64_t                    s01,
                             const int64_t                    s02,
                             const int64_t                    s03,
                             const int64_t                    ne0,
                             const int64_t                    ne1,
                             const int64_t                    ne2,
                             const int64_t                    ne3,
                             cudaStream_t                     stream) {
    GGML_ASSERT(ne0 % (2 * QK_MXFP4) == 0);

    constexpr int nwarps = 8;
    constexpr int vals_per_warp  = 2 * QK_MXFP4;
    constexpr int vals_per_block = nwarps * vals_per_warp;

    const int64_t block_num_y = (ne0 + vals_per_block - 1) / vals_per_block;
    const dim3    num_blocks(ne1, block_num_y, ne2 * ne3);
    const dim3    block_size(WARP_SIZE, nwarps, 1);

    quantize_mmq_mxfp4<<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2);
}
