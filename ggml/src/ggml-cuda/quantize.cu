#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-float.cuh"
#include "common-math.cuh"
#include "quantize.cuh"
#include "fwht.cuh"
#include "convert.cuh"
#include <cstdint>

// HIP char4 can contain unsigned plain char. Q8_1 codes must be signed.
struct alignas(4) mmq_i8x4 { int8_t x, y, z, w; };
static_assert(sizeof(mmq_i8x4) == 4);

// 4 consecutive values of x as float4, x + 4*i is aligned to 4 values
template <typename src_t>
static __device__ __forceinline__ float4 quantize_load4(const src_t * x, const int64_t i) {
    if constexpr (std::is_same_v<src_t, nv_bfloat16>) {
        __align__(8) nv_bfloat162 v[2];
        ggml_cuda_memcpy_1<sizeof(v)>(v, x + 4*i);
        const float2 lo = ggml_cuda_cast<float2>(v[0]);
        const float2 hi = ggml_cuda_cast<float2>(v[1]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        return ((const float4 *) x)[i];
    }
}

// 2 consecutive values of x as float2, x is aligned to 2 values
template <typename src_t>
static __device__ __forceinline__ float2 quantize_load2(const src_t * x) {
    if constexpr (std::is_same_v<src_t, nv_bfloat16>) {
        __align__(4) nv_bfloat162 v;
        ggml_cuda_memcpy_1<sizeof(v)>(&v, x);
        return ggml_cuda_cast<float2>(v);
    } else {
        return *(const float2 *) x;
    }
}

#if defined(BLACKWELL_MMA_AVAILABLE)
// this maps to 256-bit loads in PTX on supported devices,
// and otherwise falls back to 2 128-bit loads
struct __builtin_align__(32) float8 {
    float x; float y; float z; float w;
    float p; float q; float r; float s;
};

// 8 consecutive values of x as float8, x is aligned to 8 values
// for float it returns a reference like a direct load, a copy changes the register allocation of the kernels
template <typename src_t>
static __device__ __forceinline__ decltype(auto) quantize_load8(const src_t * x) {
    if constexpr (std::is_same_v<src_t, nv_bfloat16>) {
        __align__(16) nv_bfloat162 v[4];
        ggml_cuda_memcpy_1<sizeof(v)>(v, x);
        const float2 a = ggml_cuda_cast<float2>(v[0]);
        const float2 b = ggml_cuda_cast<float2>(v[1]);
        const float2 c = ggml_cuda_cast<float2>(v[2]);
        const float2 d = ggml_cuda_cast<float2>(v[3]);
        return float8{a.x, a.y, b.x, b.y, c.x, c.y, d.x, d.y};
    } else {
        return reinterpret_cast<const float8 *>(x)[0];
    }
}

#if CUDART_VERSION >= 12080
// The squared errors of the 16 values (times inv_col_scale) for each of the n scales. The n sums do not depend on each other, so they run in parallel.
template <int n>
static __device__ __forceinline__ void nvfp4_native_scale_error(
        const float vals[QK_NVFP4_SUB], const float inv_col_scale, const float (&inv_scale)[n], const float (&scale)[n], float (&err)[n]) {
#pragma unroll
    for (int c = 0; c < n; ++c) {
        err[c] = 0.0f;
    }

#pragma unroll
    for (int k = 0; k < QK_NVFP4_SUB; k += 4) {
        const float v0 = vals[k + 0] * inv_col_scale;
        const float v1 = vals[k + 1] * inv_col_scale;
        const float v2 = vals[k + 2] * inv_col_scale;
        const float v3 = vals[k + 3] * inv_col_scale;

#pragma unroll
        for (int c = 0; c < n; ++c) {
            const float scale_dequant = 2.0f * scale[c];

            const __nv_fp4x4_e2m1 q(make_float4(v0 * inv_scale[c], v1 * inv_scale[c], v2 * inv_scale[c], v3 * inv_scale[c]));
            const __nv_fp4x4_storage_t q_storage = q.__x;
            const __nv_fp4x2_storage_t q_lo = static_cast<__nv_fp4x2_storage_t>(q_storage);
            const __nv_fp4x2_storage_t q_hi = static_cast<__nv_fp4x2_storage_t>(q_storage >> 8U);

            const __half2_raw hraw2_lo = __nv_cvt_fp4x2_to_halfraw2(q_lo, __NV_E2M1);
            const __half2_raw hraw2_hi = __nv_cvt_fp4x2_to_halfraw2(q_hi, __NV_E2M1);
            const __half2 h2_lo = static_cast<__half2>(hraw2_lo);
            const __half2 h2_hi = static_cast<__half2>(hraw2_hi);
            const float2 dq_lo = __half22float2(h2_lo);
            const float2 dq_hi = __half22float2(h2_hi);

            const float err0 = fabsf(v0) - fabsf(dq_lo.x) * scale_dequant;
            const float err1 = fabsf(v1) - fabsf(dq_lo.y) * scale_dequant;
            const float err2 = fabsf(v2) - fabsf(dq_hi.x) * scale_dequant;
            const float err3 = fabsf(v3) - fabsf(dq_hi.y) * scale_dequant;

            err[c] = fmaf(err0, err0, err[c]);
            err[c] = fmaf(err1, err1, err[c]);
            err[c] = fmaf(err2, err2, err[c]);
            err[c] = fmaf(err3, err3, err[c]);
        }
    }
}
#endif // CUDART_VERSION >= 12080
#endif // defined(BLACKWELL_MMA_AVAILABLE)

template <typename src_t>
__launch_bounds__(CUDA_QUANTIZE_BLOCK_SIZE, 1)
static __global__ void quantize_q8_1(
        const src_t * x_ptr, void * vy_ptr,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const uint32_t ne1, const uint3 ne2) {
    ggml_cuda_pdl_lc();
    const src_t * GGML_CUDA_RESTRICT x  = x_ptr;
    void        * GGML_CUDA_RESTRICT vy = vy_ptr;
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

    ggml_cuda_pdl_sync();
    const float xi = i0 < ne00 ? ggml_cuda_cast<float>(x[i03*s03 + i02*s02 + i01*s01 + i00]) : 0.0f;
    float amax = fabsf(xi);

    amax = warp_reduce_max<QK8_1>(amax);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    const int sum = warp_reduce_sum<QK8_1, true>((int) q);

    y[ib].qs[iqs] = q;

    if (iqs > 0) {
        return;
    }

    y[ib].ds = make_half2(d, d * sum);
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
        amax = fmaxf(amax, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, amax, offset, WARP_SIZE));
        sum += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum, offset, WARP_SIZE);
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

#if defined(BLACKWELL_MMA_AVAILABLE)
// Quantizes 16 values divided by col_scale to E2M1 with the UE4M3 scale of the lowest squared error of 5 candidates, returns the scale code.
// q0 and q1 get the 8 bytes of block_nvfp4: byte i holds the values i and i + 8 in its low and high nibble.
static __device__ __forceinline__ uint8_t quantize_nvfp4_subblock(
        const float (&vals)[QK_NVFP4_SUB], const float col_scale, uint32_t & q0, uint32_t & q1) {
    const float inv_col_scale = col_scale > 0.0f ? 1.0f / col_scale : 0.0f;
    q0 = 0;
    q1 = 0;

    float amax_sub = 0.0f;
#pragma unroll
    for (int k = 0; k < QK_NVFP4_SUB; ++k) {
        amax_sub = fmaxf(amax_sub, fabsf(vals[k] * inv_col_scale));
    }

    static constexpr int test_offsets[5] = { 0, -1, 1, -2, 2 };
    const int first_fp8_code = (int) ggml_cuda_fp32_to_ue4m3(amax_sub / 6.0f);

    uint8_t fp8_code = (uint8_t) first_fp8_code;
    float subblock_scale = ggml_cuda_ue4m3_to_fp32(fp8_code);
#if CUDART_VERSION >= 12080
    // the errors of all candidates at once, then compared in order; codes out of range are skipped
    bool  valid[5];
    float test_scale[5];
    float test_inv_scale[5];
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        const int test_code = first_fp8_code + test_offsets[i];
        valid[i]          = i == 0 || (test_code >= 0 && test_code <= 0x7e);
        test_scale[i]     = ggml_cuda_ue4m3_to_fp32((uint8_t) (valid[i] ? test_code : first_fp8_code));
        test_inv_scale[i] = test_scale[i] > 0.0f ? 0.5f / test_scale[i] : 0.0f;
    }
    float err[5];
    nvfp4_native_scale_error(vals, inv_col_scale, test_inv_scale, test_scale, err);

    float best_err = err[0];
#pragma unroll
    for (int i = 1; i < 5; ++i) {
        if (valid[i] && err[i] < best_err) {
            best_err       = err[i];
            fp8_code       = (uint8_t) (first_fp8_code + test_offsets[i]);
            subblock_scale = test_scale[i];
        }
    }
#else
    float inv_scale_err = subblock_scale > 0.0f ? 0.5f / subblock_scale : 0.0f;
    float best_err = 0.0f;
#pragma unroll
    for (int k = 0; k < QK_NVFP4_SUB; ++k) {
        const float v = vals[k] * inv_col_scale;
        const uint8_t q = ggml_cuda_float_to_fp4_e2m1(v, inv_scale_err);
        const float err_diff = fabsf(v) - fabsf(kvalues_fp4[q & 0x7]) * subblock_scale;
        best_err = fmaf(err_diff, err_diff, best_err);
    }

#pragma unroll
    for (int i = 1; i < 5; ++i) {
        const int test_code = first_fp8_code + test_offsets[i];
        if (test_code < 0 || test_code > 0x7e) {
            continue;
        }

        const float test_scale = ggml_cuda_ue4m3_to_fp32((uint8_t) test_code);
        const float test_inv_scale = test_scale > 0.0f ? 0.5f / test_scale : 0.0f;
        float cur_err = 0.0f;
#pragma unroll
        for (int k = 0; k < QK_NVFP4_SUB; ++k) {
            const float v = vals[k] * inv_col_scale;
            const uint8_t q = ggml_cuda_float_to_fp4_e2m1(v, test_inv_scale);
            const float err_diff = fabsf(v) - fabsf(kvalues_fp4[q & 0x7]) * test_scale;
            cur_err = fmaf(err_diff, err_diff, cur_err);
        }

        if (cur_err < best_err) {
            best_err = cur_err;
            fp8_code = (uint8_t) test_code;
            subblock_scale = test_scale;
        }
    }
#endif // CUDART_VERSION >= 12080
#if CUDART_VERSION >= 12080
    const float inv_scale = subblock_scale > 0.0f ? 0.5f / subblock_scale : 0.0f;
    const float s = inv_col_scale * inv_scale;

    __nv_fp4x4_e2m1 q0_lo(make_float4(vals[0] * s, vals[8]  * s, vals[1] * s, vals[9]  * s));
    __nv_fp4x4_e2m1 q0_hi(make_float4(vals[2] * s, vals[10] * s, vals[3] * s, vals[11] * s));
    __nv_fp4x4_e2m1 q1_lo(make_float4(vals[4] * s, vals[12] * s, vals[5] * s, vals[13] * s));
    __nv_fp4x4_e2m1 q1_hi(make_float4(vals[6] * s, vals[14] * s, vals[7] * s, vals[15] * s));

    const char2 q0_lo_c = *reinterpret_cast<char2 *>(&q0_lo);
    const char2 q0_hi_c = *reinterpret_cast<char2 *>(&q0_hi);
    const char2 q1_lo_c = *reinterpret_cast<char2 *>(&q1_lo);
    const char2 q1_hi_c = *reinterpret_cast<char2 *>(&q1_hi);

    q0 = uint32_t(uint8_t(q0_lo_c.x)) | (uint32_t(uint8_t(q0_lo_c.y)) <<  8) |
        (uint32_t(uint8_t(q0_hi_c.x)) << 16) | (uint32_t(uint8_t(q0_hi_c.y)) << 24);
    q1 = uint32_t(uint8_t(q1_lo_c.x)) | (uint32_t(uint8_t(q1_lo_c.y)) <<  8) |
        (uint32_t(uint8_t(q1_hi_c.x)) << 16) | (uint32_t(uint8_t(q1_hi_c.y)) << 24);
#else
    const float inv_scale = subblock_scale > 0.0f ? 0.5f / subblock_scale : 0.0f;
#pragma unroll
    for (int k = 0; k < QK_NVFP4_SUB / 4; ++k) {
        q0 |= uint32_t(ggml_cuda_float_to_fp4_e2m1(vals[k + 0] * inv_col_scale, inv_scale)) << (8 * k);
        q0 |= uint32_t(ggml_cuda_float_to_fp4_e2m1(vals[k + 8] * inv_col_scale, inv_scale)) << (8 * k + 4);
        q1 |= uint32_t(ggml_cuda_float_to_fp4_e2m1(vals[k + 4] * inv_col_scale, inv_scale)) << (8 * k);
        q1 |= uint32_t(ggml_cuda_float_to_fp4_e2m1(vals[k + 12] * inv_col_scale, inv_scale)) << (8 * k + 4);
    }
#endif // CUDART_VERSION >= 12080

    return fp8_code;
}
#endif // defined(BLACKWELL_MMA_AVAILABLE)

// scatter: grid over tokens, quantize once, write to all the token's compact rows
template <typename src_t, bool scatter, bool use_aligned_float8>
static __global__ void quantize_mmq_nvfp4(
        const src_t * __restrict__ x, const int32_t * __restrict__ ids, void * __restrict__ vy, float * __restrict__ scale,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int n_expert_used) {
#if defined(BLACKWELL_MMA_AVAILABLE)

    int64_t base_idx;
    if constexpr (scatter) {
        base_idx = (int64_t) blockIdx.x * s02; // one physical row per token
    } else {
        const int64_t i2  = blockIdx.y % ne2;
        const int64_t i3  = blockIdx.y / ne2;
        const int64_t i01 = ids ? ids[blockIdx.x] : blockIdx.x;
        base_idx = i3 * s03 + i2 * s02 + i01 * s01;
    }
    const src_t * __restrict__  x_row = x + base_idx;

    float amax = 0.0f;
    if constexpr (use_aligned_float8) {
        for (int64_t i0 = 8 * threadIdx.x; i0 < ne00; i0 += 8 * blockDim.x) {
            const float8 v = quantize_load8(x_row + i0);
            amax = fmaxf(amax, fabsf(v.x));
            amax = fmaxf(amax, fabsf(v.y));
            amax = fmaxf(amax, fabsf(v.z));
            amax = fmaxf(amax, fabsf(v.w));
            amax = fmaxf(amax, fabsf(v.p));
            amax = fmaxf(amax, fabsf(v.q));
            amax = fmaxf(amax, fabsf(v.r));
            amax = fmaxf(amax, fabsf(v.s));
        }
    } else {
        for (int64_t i0 = threadIdx.x; i0 < ne00; i0 += blockDim.x) {
            amax = fmaxf(amax, fabsf(ggml_cuda_cast<float>(x_row[i0])));
        }
    }

    amax = warp_reduce_max<WARP_SIZE>(amax);

    __shared__ float warp_amax[CUDA_QUANTIZE_BLOCK_SIZE_MMQ / WARP_SIZE];
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;

    if (lane == 0) {
        warp_amax[warp] = amax;
    }
    __syncthreads();

    if (warp == 0) {
        amax = threadIdx.x < int(CUDA_QUANTIZE_BLOCK_SIZE_MMQ / WARP_SIZE) ? warp_amax[lane] : 0.0f;
        amax = warp_reduce_max<WARP_SIZE>(amax);
        if (lane == 0) {
            warp_amax[0] = amax / (6.0f * 448.0f);
            if constexpr (scatter) {
#pragma unroll
                for (int slot = 0; slot < n_expert_used; ++slot) {
                    const int64_t i = ids[(int64_t) blockIdx.x * n_expert_used + slot];
                    scale[i] = warp_amax[0];
                }
            } else {
                scale[blockIdx.y * ne1 + blockIdx.x] = warp_amax[0];
            }
        }
    }
    __syncthreads();

    block_fp4_mmq * y = (block_fp4_mmq *) vy;
    const int64_t n_subblocks = (ne0 + QK_NVFP4_SUB - 1) / QK_NVFP4_SUB;

    for (int64_t isb = threadIdx.x; isb < n_subblocks; isb += blockDim.x) {
        const int64_t i0_base = isb * QK_NVFP4_SUB;
        const int64_t k_block = i0_base / QK_FP4_MMQ;
        const int sub = (i0_base % QK_FP4_MMQ) / QK_NVFP4_SUB;

        const float row_scale = warp_amax[0];

        float vals[QK_NVFP4_SUB];
        if constexpr (use_aligned_float8) {
            const src_t * x_base = x_row + i0_base;
            const float8 v0 = i0_base +  7 < ne00 ? quantize_load8(x_base)     : float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const float8 v1 = i0_base + 15 < ne00 ? quantize_load8(x_base + 8) : float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            vals[0] = v0.x; vals[1] = v0.y; vals[2] = v0.z; vals[3] = v0.w;
            vals[4] = v0.p; vals[5] = v0.q; vals[6] = v0.r; vals[7] = v0.s;
            vals[8] = v1.x; vals[9] = v1.y; vals[10] = v1.z; vals[11] = v1.w;
            vals[12] = v1.p; vals[13] = v1.q; vals[14] = v1.r; vals[15] = v1.s;
        } else {
#pragma unroll
            for (int k = 0; k < QK_NVFP4_SUB; ++k) {
                const int64_t i00 = i0_base + k;
                vals[k] = i00 < ne00 ? ggml_cuda_cast<float>(x_row[i00]) : 0.0f;
            }
        }

        uint32_t q0;
        uint32_t q1;
        const uint8_t fp8_code = quantize_nvfp4_subblock(vals, row_scale, q0, q1);

        if constexpr (scatter) {
#pragma unroll
            for (int slot = 0; slot < n_expert_used; ++slot) {
                const int64_t i = ids[(int64_t) blockIdx.x * n_expert_used + slot];
                block_fp4_mmq * yb = y + (k_block * ne1 + i);
                uint32_t * yqs = reinterpret_cast<uint32_t *>(yb->qs);
                yqs[2 * sub + 0] = q0;
                yqs[2 * sub + 1] = q1;
                reinterpret_cast<uint8_t *>(yb->d4)[sub] = fp8_code;
            }
        } else {
            const int64_t blocks_per_col = (ne0 + QK_FP4_MMQ - 1) / QK_FP4_MMQ;
            block_fp4_mmq * yb = y + (blockIdx.y * (blocks_per_col * ne1) + k_block * ne1 + blockIdx.x);
            uint32_t * yqs = reinterpret_cast<uint32_t *>(yb->qs);
            yqs[2 * sub + 0] = q0;
            yqs[2 * sub + 1] = q1;
            reinterpret_cast<uint8_t *>(yb->d4)[sub] = fp8_code;
        }
    }
#else
    GGML_UNUSED_VARS(x, ids, vy, scale, ne00, s01, s02, s03, ne0, ne1, ne2, n_expert_used);
    NO_DEVICE_CODE; // This is for Blackwell NVFP4 activations only.
#endif // defined(BLACKWELL_MMA_AVAILABLE)

}

// quantize values in the format mxfp4 is stored which is interleaved nibbles
// i.e. a block a0-a31 is represented as a0a16,a1a17 ...a15a31
// scatter: grid over tokens, quantize once, write to all the token's compact rows
template <typename src_t, bool scatter>
static __global__ void quantize_mmq_mxfp4(const src_t * __restrict__ x,
                                          const int32_t * __restrict__ ids,
                                          void * __restrict__ vy,
                                          const int64_t ne00,
                                          const int64_t s01,
                                          const int64_t s02,
                                          const int64_t s03,
                                          const int64_t ne0,
                                          const int     ne1,
                                          const int     ne2,
                                          const int     n_expert_used) {
    constexpr int vals_per_scale = 32;
    constexpr int vals_per_warp  = 2 * vals_per_scale;  // Each warp processes 2 blocks of 32 = 64 values

    const int warp_id = threadIdx.y;
    const int lane_id_32 = threadIdx.x;

    const int nwarps = blockDim.y;

    const int64_t warp_start_offset = (blockIdx.y * nwarps + warp_id) * vals_per_warp;

    if (warp_start_offset >= ne0) {
        return;
    }

    const int64_t block_fp4_mmq_size = QK_FP4_MMQ;
    const int64_t k_block            = warp_start_offset / block_fp4_mmq_size;
    const int64_t quad_idx_in_block  = (warp_start_offset % block_fp4_mmq_size) / vals_per_warp;

    const int group_id = lane_id_32 / 4;
    const int lane_in_group = lane_id_32 % 4;
    const int base = group_id * 2;

    ggml_cuda_pdl_sync();
    int64_t base_pos;
    if constexpr (scatter) {
        base_pos = (int64_t) blockIdx.x * s02; // one physical row per token
    } else {
        const int64_t i2  = blockIdx.z % ne2;
        const int64_t i3  = blockIdx.z / ne2;
        const int64_t i01 = ids ? ids[blockIdx.x] : blockIdx.x;
        base_pos = i3 * s03 + i2 * s02 + i01 * s01;
    }

    uint8_t scales[2];
    char2   packed[2];

#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int64_t i0 = warp_start_offset + b * vals_per_scale + lane_id_32;
        const float xi = (i0 < ne00) ? ggml_cuda_cast<float>(x[base_pos + i0]) : 0.0f;

        float amax = fabsf(xi);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, mask, WARP_SIZE));
        }

        const uint8_t e = compute_e8m0_scale(amax);
        scales[b] = e;
        const float inv_s = (amax == 0.0f) ? 0.0f : __frcp_rn(ggml_cuda_e8m0_to_fp32(e));

#if CUDART_VERSION >= 12080
        const float scaled_val = xi * inv_s;

        const float val0 = ggml_cuda_shfl(scaled_val, base, WARP_SIZE);
        const float val1 = ggml_cuda_shfl(scaled_val, base + 16, WARP_SIZE);
        const float val2 = ggml_cuda_shfl(scaled_val, base + 1, WARP_SIZE);
        const float val3 = ggml_cuda_shfl(scaled_val, base + 17, WARP_SIZE);

        __nv_fp4x4_e2m1 fp4_packed(make_float4(val0, val1, val2, val3));
        packed[b] = *(char2 *) &fp4_packed;
#else
        // Fallback: manual FP4 conversion using LUT
        const uint8_t q_val = ggml_cuda_float_to_fp4_e2m1(xi, inv_s);

        const uint8_t q_lo_0 = ggml_cuda_shfl(q_val, base,      WARP_SIZE);
        const uint8_t q_lo_1 = ggml_cuda_shfl(q_val, base + 1,  WARP_SIZE);
        const uint8_t q_hi_0 = ggml_cuda_shfl(q_val, base + 16, WARP_SIZE);
        const uint8_t q_hi_1 = ggml_cuda_shfl(q_val, base + 17, WARP_SIZE);

        char2 q;
        q.x = (q_hi_0 << 4) | q_lo_0;
        q.y = (q_hi_1 << 4) | q_lo_1;
        packed[b] = q;
#endif // CUDART_VERSION >= 12080
    }

    block_fp4_mmq * y = (block_fp4_mmq *) vy;
    if constexpr (scatter) {
#pragma unroll
        for (int slot = 0; slot < n_expert_used; ++slot) {
            const int64_t i = ids[(int64_t) blockIdx.x * n_expert_used + slot];
            block_fp4_mmq * yb = y + (k_block * ne1 + i);
            char2 * yqs2 = (char2 *) yb->qs;
            if (lane_in_group == 0) {
                yqs2[quad_idx_in_block * 16 + 0 * 8 + group_id] = packed[0];
                yqs2[quad_idx_in_block * 16 + 1 * 8 + group_id] = packed[1];
            }
            if (lane_id_32 == 0) {
                yb->d4[quad_idx_in_block] = (scales[1] << 8) | scales[0];
            }
        }
    } else {
        const int64_t ib0 = blockIdx.z * ((int64_t) ne1 * (ne0 / block_fp4_mmq_size));
        block_fp4_mmq * yb = y + (ib0 + k_block * ne1 + blockIdx.x);
        char2 * yqs2 = (char2 *) yb->qs;
        if (lane_in_group == 0) {
            yqs2[quad_idx_in_block * 16 + 0 * 8 + group_id] = packed[0];
            yqs2[quad_idx_in_block * 16 + 1 * 8 + group_id] = packed[1];
        }
        if (lane_id_32 == 0) {
            yb->d4[quad_idx_in_block] = (scales[1] << 8) | scales[0];
        }
    }
    GGML_UNUSED(n_expert_used);
}

// scatter: grid over tokens, quantize once, write to all the token's compact rows
template <typename src_t, mmq_q8_1_ds_layout ds_layout, bool scatter>
static __global__ void quantize_mmq_q8_1(
        const src_t * __restrict__ x, const int32_t * __restrict__ ids, void * __restrict__ vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int ne1, const int ne2, const int n_expert_used) {

    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;

    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i00 = i0;
    ggml_cuda_pdl_sync();

    int64_t base_idx;
    if constexpr (scatter) {
        base_idx = (int64_t) blockIdx.x * s02; // one physical row per token
    } else {
        const int64_t i2  = blockIdx.z % ne2;
        const int64_t i3  = blockIdx.z / ne2;
        const int64_t i01 = ids ? ids[blockIdx.x] : blockIdx.x;
        base_idx = i3*s03 + i2*s02 + i01*s01;
    }

    block_q8_1_mmq * y = (block_q8_1_mmq *) vy;

    const int64_t k_block = i0 / QK8_1_MMQ; // column block in the channel
    const int64_t iqs     = i0 % QK8_1_MMQ; // quant index in block

    // Load 4 floats per thread and calculate max. abs. value between them:
    const float4 xi = i0 < ne00 ? quantize_load4(x, (base_idx + i00)/4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));

    // Exchange max. abs. value between vals_per_scale/4 threads.
#pragma unroll
    for (int offset = vals_per_scale/8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, offset, WARP_SIZE));
    }

    const float d_inv = 127.0f / amax;
    mmq_i8x4 q;
    q.x = roundf(xi.x*d_inv);
    q.y = roundf(xi.y*d_inv);
    q.z = roundf(xi.z*d_inv);
    q.w = roundf(xi.w*d_inv);
    const float d = 1.0f / d_inv;

    float sum = 0.0f;
    if (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        int sum_q = int(q.x) + int(q.y) + int(q.z) + int(q.w);

        // Calculate sums across vals_per_sum/4 threads.
#pragma unroll
        for (int offset = vals_per_sum/8; offset > 0; offset >>= 1) {
            sum_q += ggml_cuda_shfl_xor(sum_q, offset, WARP_SIZE);
        }

        sum = d * float(sum_q);
    }

    // write the block once (normal) or to each of the token's compact rows (scatter)
    const int nwrite = scatter ? n_expert_used : 1;
#pragma unroll
    for (int slot = 0; slot < nwrite; ++slot) {
        int64_t ib;
        if constexpr (scatter) {
            const int64_t i = ids[(int64_t) blockIdx.x * n_expert_used + slot];
            ib = k_block*ne1 + i;
        } else {
            const int64_t ib0 = blockIdx.z*((int64_t)gridDim.x*gridDim.y*blockDim.x/QK8_1); // first block of channel
            ib = ib0 + k_block*ne1 + blockIdx.x;
        }

        // Write back 4 int8 values as a single 32 bit value for better memory bandwidth:
        ggml_cuda_memcpy_1<4>(y[ib].qs + iqs, &q);

        if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
            if (iqs % 16 == 0 && iqs < 96) {
                y[ib].d2s6[2 + iqs/16] = sum;
                if (iqs % 64 == 0) {
                    y[ib].d2s6[iqs/64] = d;
                }
            }
        } else if (iqs % 32 == 0) {
            if (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
                y[ib].ds4[iqs/32] = make_half2(d, sum);
            } else {
                y[ib].d4[iqs/32]  = d;
            }
        }
    }
    GGML_UNUSED(n_expert_used);
}

// calls launch with x as const float * or const nv_bfloat16 *, the src1 types that the quantize kernels read
template <typename F>
static void quantize_launch_typed(const void * x, const ggml_type type_src1, const F & launch) {
    if (type_src1 == GGML_TYPE_BF16) {
        launch((const nv_bfloat16 *) x);
    } else {
        GGML_ASSERT(type_src1 == GGML_TYPE_F32);
        launch((const float *) x);
    }
}

// Permute activations to even-then-odd order within each 32-element group.
// Maps [a0,a1,a2,...,a31] -> [a0,a2,a4,...,a30, a1,a3,a5,...,a31].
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
// Each warp (32 threads x 4 elements) processes one 128-element FWHT block via warp shuffles.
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
    // s=1: pairs (4t, 4t+1) and (4t+2, 4t+3) - register-only
    {
        const float a0 = v0, b0 = v1, a1 = v2, b1 = v3;
        v0 = a0 + b0; v1 = a0 - b0;
        v2 = a1 + b1; v3 = a1 - b1;
    }
    // s=2: pairs (4t, 4t+2) and (4t+1, 4t+3) - register-only
    {
        const float a0 = v0, b0 = v2, a1 = v1, b1 = v3;
        v0 = a0 + b0; v2 = a0 - b0;
        v1 = a1 + b1; v3 = a1 - b1;
    }
    // s=4,8,16,32,64: warp shuffle
    #pragma unroll
    for (int s = 4; s < 128; s <<= 1) {
        const int delta = s >> 2;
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
        amax = fmaxf(amax, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, amax, offset));
        sum += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum, offset);
    }

    const float d = amax / 127.0f, id = d ? 1.0f/d : 0.0f;
    y[ib].qs[iqs + 0] = (int8_t)rintf(v0 * id);
    y[ib].qs[iqs + 1] = (int8_t)rintf(v1 * id);
    y[ib].qs[iqs + 2] = (int8_t)rintf(v2 * id);
    y[ib].qs[iqs + 3] = (int8_t)rintf(v3 * id);
    if (iqs == 0) y[ib].ds = make_half2(d, d * sum);
}

// PolarQuant: FWHT-rotate activations before standard Q8_1 quantize (mmvq path).
// PQ4_0 mmq path hits needs_fwht_mmq_fused first and returns early - no double-FWHT.
static bool needs_fwht_quantize(ggml_type t) {
    return t == GGML_TYPE_PQ3_0 || t == GGML_TYPE_PQ4_0 || t == GGML_TYPE_PQ4_1;
}

// Returns true if we can use the fused FWHT+Q8_1 mmq kernel (128-element FWHT, D4 layout)
static bool needs_fwht_mmq_fused(ggml_type t) {
    return t == GGML_TYPE_PQ4_0 || t == GGML_TYPE_PQ4_1;
}

// Fused 128-element FWHT + Q8_1 quantization for mmq path (D4 layout only).
// Uses coalesced float4 loads (matching standard kernel) + warp-shuffle FWHT.
// Each warp (32 threads x 4 elements) processes one 128-element FWHT block.
// Grid/indexing identical to quantize_mmq_q8_1<D4> - only FWHT is added between load and quantize.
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
        amax = fmaxf(amax, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, amax, offset, WARP_SIZE));
    }

    const float d_inv = 127.0f / amax;
    mmq_i8x4 q;
    q.x = roundf(v0 * d_inv);
    q.y = roundf(v1 * d_inv);
    q.z = roundf(v2 * d_inv);
    q.w = roundf(v3 * d_inv);

    // Write 4 int8 values as single 32-bit store
    mmq_i8x4 * yqs4 = (mmq_i8x4 *) y[ib].qs;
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
    GGML_ASSERT(ne0 % QK8_1 == 0);
    GGML_UNUSED(ids);

    const uint3 ne2_fastdiv = init_fastdiv_values(ne2);

    if (needs_fwht_quantize(type_src0)) {
        // Fused FWHT(128) + Q8_1 quantize using warp-shuffle kernel.
        // Each warp handles one 128-element FWHT block -> 4 Q8_1 output blocks.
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
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, block_size, 0, stream);
        ggml_cuda_kernel_launch(quantize_q8_1<float>, launch_params, x, vy, ne00, s01, s02, s03, ne0, ne1, ne2_fastdiv);
    }
}

template <typename src_t>
static void quantize_row_q8_1_cuda(
        const src_t * x, void * vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(ne0 % QK8_1 == 0);

    const uint3 ne2_fastdiv = init_fastdiv_values(ne2);

    const int64_t block_num_x = (ne0 + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
    const dim3 num_blocks(block_num_x, ne1, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, block_size, 0, stream);
    ggml_cuda_kernel_launch(quantize_q8_1<src_t>, launch_params, x, vy, ne00, s01, s02, s03, ne0, ne1, ne2_fastdiv);
}

void quantize_row_q8_1_cuda(
        const void * x, const ggml_type type_src1, void * vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        quantize_row_q8_1_cuda(x_t, vy, ne00, s01, s02, s03, ne0, ne1, ne2, ne3, stream);
    });
}

template <typename src_t>
static void quantize_mmq_q8_1_cuda(
        const src_t * x, const int32_t * ids, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(ne00 % 4 == 0);
    GGML_ASSERT(ne0 % QK8_1_MMQ == 0);

    // PQ4_0: fused FWHT+Q8_1 with caching.
    // Within one forward pass, Q/K/V share activations and gate/up share activations.
    // Cache on (x, ne0, ne1) - NOT ids pointer, which changes per pool allocation
    // even when content is identical (MoE gate/up share routing within a layer).
    // Safe for CUDA graph: capture sees miss->kernel+copy, hit->copy. On replay the
    // kernel re-quantizes fresh data and copies to cache; subsequent copies propagate it.
    if constexpr (std::is_same_v<src_t, float>) {
        if (needs_fwht_mmq_fused(type_src0)) {
            static void *          s_mmq_cache     = nullptr;
            static const float *   s_mmq_last_x    = nullptr;
            static bool            s_mmq_last_has_ids = false;
            static int64_t         s_mmq_last_ne0  = 0;
            static int64_t         s_mmq_last_ne1  = 0;

            // Output size: (ne0/128) super-blocks x ne1 rows x ne2*ne3 slices x sizeof(block_q8_1_mmq)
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
    }

    // Mutable copies of stride params (may be overridden for FWHT buffer)
    int64_t cur_ne00 = ne00;
    int64_t cur_s01 = s01;
    int64_t cur_s02 = s02;
    int64_t cur_s03 = s03;

    // PolarQuant: FWHT-rotate activation before Q8_1 quantization (fallback for PQ3_0 or ids path)
    if constexpr (std::is_same_v<src_t, float>) {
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
    }

    // ne1 tends to assume the highest values, therefore use it as the "x" dimension of the CUDA grid:
    const int64_t block_num_y = (ne0 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(ne1, block_num_y, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    switch (mmq_get_q8_1_ds_layout(type_src0)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            quantize_mmq_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_D4, false>
                <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, cur_ne00, cur_s01, cur_s02, cur_s03, ne0, ne1, ne2, /*n_expert_used=*/0);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            quantize_mmq_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_DS4, false>
                <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, cur_ne00, cur_s01, cur_s02, cur_s03, ne0, ne1, ne2, /*n_expert_used=*/0);
            break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6:
            quantize_mmq_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_D2S6, false>
                <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, cur_ne00, cur_s01, cur_s02, cur_s03, ne0, ne1, ne2, /*n_expert_used=*/0);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void quantize_mmq_q8_1_cuda(
        const void * x, const ggml_type type_src1, const int32_t * ids, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        quantize_mmq_q8_1_cuda(x_t, ids, vy, type_src0, ne00, s01, s02, s03, ne0, ne1, ne2, ne3, stream);
    });
}

// Stores the 4 values xi of a thread, values [iu, iu + 4) of column g in a unit of 256 values, in the column group yg of the unit, see quantize.cuh for the layouts.
template <mmq_q8_1_ds_layout ds_layout, bool wmma>
static __device__ __forceinline__ void quantize_mmq_few_store(const float4 xi, int4 * yg, const int iu, const int g) {
    // the 32 values of a sub-block are held by 8 threads
    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
    amax = warp_reduce_max<8>(amax);

    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    mmq_i8x4 q;
    q.x = roundf(xi.x*d_inv);
    q.y = roundf(xi.y*d_inv);
    q.z = roundf(xi.z*d_inv);
    q.w = roundf(xi.w*d_inv);
    const float d = amax == 0.0f ? 0.0f : 1.0f / d_inv;

    [[maybe_unused]] float sum = 0.0f;
    if constexpr (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        sum = d*warp_reduce_sum<8, true>(q.x + q.y + q.z + q.w);
    }

    const int s = iu / QK8_1; // sub-block
    const int k = iu % QK8_1; // first value in sub-block

    if constexpr (wmma) {
        ggml_cuda_memcpy_1<4>((int *) yg + (s*MMQ_FEW_WMMA_NCOLS + g)*8 + k/4, &q);
        if (k == 0) {
            int * ds = (int *) (yg + 8*MMQ_FEW_WMMA_NCOLS*2) + (s*2 + g % 2)*8 + g/2;
            if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
                *(float *) ds = d;
            } else {
                *(half2 *) ds = make_half2(d, sum);
            }
        }
        return;
    }

    ggml_cuda_memcpy_1<4>((int *) (yg + (s/2)*WARP_SIZE + 4*g + (k % 16)/4) + 2*(s % 2) + k/16, &q);
    if (k == 0) {
        int4 * ds = yg + 4*WARP_SIZE + 4*(g/2) + s/2;
        if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
            ((float *) ds)[2*(s % 2) + g % 2] = d;
        } else {
            ((half2 *) ds)[2*(s % 2) + g % 2] = make_half2(d, sum);
        }
    }
}

// Each thread quantizes 4 values of one column, see quantize.cuh for the layouts.
// nvfp4_order: the 4 values of a thread are 2m, 2m + 8, 2m + 1, 2m + 9 of 16 values, the values of 2 bytes of block_nvfp4.
template <typename src_t, mmq_q8_1_ds_layout ds_layout, bool wmma, bool nvfp4_order>
static __global__ void quantize_mmq_few_q8_1(
        const src_t * x_ptr, void * vy_ptr, const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int ne1, const int ne2) {
    ggml_cuda_pdl_lc();
    const src_t * GGML_CUDA_RESTRICT x  = x_ptr;
    int4        * GGML_CUDA_RESTRICT vy = (int4 *) vy_ptr;
    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;

    if (i0 >= ne00) {
        return;
    }
    ggml_cuda_pdl_sync();

    const int64_t i2 = blockIdx.z % ne2;
    const int64_t i3 = blockIdx.z / ne2;
    static_assert(!(wmma && nvfp4_order), "the WMMA layout has no nvfp4 order");
    float4 xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if ((int) blockIdx.x < ne1) {
        const src_t * xc = x + i3*s03 + i2*s02 + blockIdx.x*s01;
        if constexpr (nvfp4_order) {
            const int64_t i16 = i0 - i0 % 16 + 2*((i0 % 16)/4);
            const float2  lo  = quantize_load2(xc + i16);
            const float2  hi  = quantize_load2(xc + i16 + 8);
            xi = make_float4(lo.x, hi.x, lo.y, hi.y);
        } else {
            xi = quantize_load4(xc + i0, 0);
        }
    }

    if constexpr (wmma) {
        const int m = blockIdx.x % MMQ_FEW_WMMA_NCOLS; // column in group
        int4 * yg = vy + ((blockIdx.z*(ne00/QK_K) + i0/QK_K)*(gridDim.x/MMQ_FEW_WMMA_NCOLS) + blockIdx.x/MMQ_FEW_WMMA_NCOLS)*MMQ_FEW_WMMA_Q8_1_INT4;
        quantize_mmq_few_store<ds_layout, true>(xi, yg, i0 % QK_K, m);
        return;
    }

    const int g = blockIdx.x % MMQ_FEW_NCOLS; // column in group
    int4 * yg = vy + ((blockIdx.z*(ne00/QK_K) + i0/QK_K)*(gridDim.x/MMQ_FEW_NCOLS) + blockIdx.x/MMQ_FEW_NCOLS)*MMQ_FEW_Q8_1_INT4;
    quantize_mmq_few_store<ds_layout, false>(xi, yg, i0 % QK_K, g);
}

// MUL_MAT_ID: block x is the (token, slot) entry, ids are as in mm_ids_helper. Each block finds the pair of its entry in shared memory, block (0, 0) also writes all pairs.
// A skipped slot has no pair, its dst row is zeroed here.
// Entry rank r = number of earlier tokens with the same expert, pair = first pair of the expert + r/MMQ_FEW_NCOLS, column = r % MMQ_FEW_NCOLS.
template <typename src_t, mmq_q8_1_ds_layout ds_layout, ggml_type type_dst>
static __global__ void quantize_mmq_few_id_q8_1(
        const src_t * x_ptr, const int32_t * ids, void * vy_ptr, int * pairs, const int64_t ne00, const int64_t s11, const int64_t s12,
        const int ne11, const int n_experts, const int n_expert_used, const int64_t si1, const int npairs_max,
        ggml_cuda_float_type_t<type_dst> * dst, const int nrows_dst, const int64_t stride_channel_dst, const int64_t stride_col_dst) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    // per expert: bit t set if token t uses it and the index of its first pair; then the total number of pairs
    extern __shared__ unsigned int data_mmq_few_id[];
    unsigned int * tokens = data_mmq_few_id;
    int          * pair0  = (int *) (tokens + n_experts);
    int          & npairs = pair0[n_experts];

    ggml_cuda_pdl_lc();
    const src_t * GGML_CUDA_RESTRICT x  = x_ptr;
    int4        * GGML_CUDA_RESTRICT vy = (int4 *) vy_ptr;
    ggml_cuda_pdl_sync();

    const int nentries = gridDim.x;
    auto expert_of = [&](const int i) {
        const int e = ids[(i / n_expert_used)*si1 + i % n_expert_used];
        return e >= 0 && e < n_experts ? e : -1; // other ids skip the slot
    };

    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
        tokens[e] = 0;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < nentries; i += blockDim.x) {
        const int e = expert_of(i);
        if (e >= 0) {
            atomicOr(&tokens[e], 1u << (i / n_expert_used));
        }
    }
    __syncthreads();
    if (threadIdx.x < WARP_SIZE) {
        const int per_lane = (n_experts + WARP_SIZE - 1) / WARP_SIZE;
        const int e0       = min(int(threadIdx.x)*per_lane, n_experts);
        const int e1       = min(e0 + per_lane, n_experts);
        int n = 0;
        for (int e = e0; e < e1; ++e) {
            n += (__popc(tokens[e]) + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
        }
        int p = warp_prefix_inclusive_sum<int>(n) - n;
        for (int e = e0; e < e1; ++e) {
            pair0[e] = p;
            p += (__popc(tokens[e]) + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
        }
        if (threadIdx.x == WARP_SIZE - 1) {
            npairs = p;
        }
    }
    __syncthreads();

    auto rank = [&](const int i, const int e) {
        return __popc(tokens[e] & ((1u << (i / n_expert_used)) - 1u));
    };

    if (blockIdx.x == 0 && blockIdx.y == 0) {
        for (int i = threadIdx.x; i < nentries; i += blockDim.x) {
            const int e = expert_of(i);
            if (e < 0) {
                continue;
            }
            const int r = rank(i, e);
            int * pair = pairs + (pair0[e] + r/MMQ_FEW_NCOLS)*MMQ_FEW_PAIR_INTS;
            pair[2 + r % MMQ_FEW_NCOLS] = i;
            if (r % MMQ_FEW_NCOLS == 0) {
                pair[0] = e;
                pair[1] = min(__popc(tokens[e]) - r, MMQ_FEW_NCOLS);
            }
        }
        for (int p = npairs + threadIdx.x; p < npairs_max; p += blockDim.x) {
            pairs[p*MMQ_FEW_PAIR_INTS + 1] = 0;
        }
    }

    const int     e  = expert_of(blockIdx.x);
    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;
    const int     it = blockIdx.x / n_expert_used;
    const int     is = blockIdx.x % n_expert_used;
    if (e < 0 && blockIdx.y == 0) {
        dst_t * dst_row = dst + it*stride_col_dst + is*stride_channel_dst;
        for (int i = threadIdx.x; i < nrows_dst; i += blockDim.x) {
            dst_row[i] = ggml_cuda_cast<dst_t>(0.0f);
        }
    }
    if (e < 0 || i0 >= ne00) {
        return;
    }
    const float4 xi = quantize_load4(x + it*s12 + (is % ne11)*s11 + i0, 0);

    const int r = rank(blockIdx.x, e);
    int4 * yg = vy + (int64_t(pair0[e] + r/MMQ_FEW_NCOLS)*(ne00/QK_K) + i0/QK_K)*MMQ_FEW_Q8_1_INT4;
    quantize_mmq_few_store<ds_layout, false>(xi, yg, i0 % QK_K, r % MMQ_FEW_NCOLS);
}

// MUL_MAT_ID with the layout of quantize_mmq_few_id_q8_1, but the rank r of an entry is the number of earlier entries with the same expert, so repeated ids in a token are allowed.
// Each block counts the entries per expert in a hash table in shared memory, its size does not depend on n_experts. Block (x, 0) writes the pair data of entry x.
template <typename src_t, mmq_q8_1_ds_layout ds_layout, ggml_type type_dst>
static __global__ void quantize_mmq_few_id_q8_1_hash(
        const src_t * x_ptr, const int32_t * ids, void * vy_ptr, int * pairs, const int64_t ne00, const int64_t s11, const int64_t s12,
        const int ne11, const int n_experts, const uint3 n_expert_used, const int64_t si1, const int npairs_max, const int table_bits,
        ggml_cuda_float_type_t<type_dst> * dst, const int nrows_dst, const int64_t stride_channel_dst, const int64_t stride_col_dst) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;
    constexpr int nwarps = CUDA_QUANTIZE_BLOCK_SIZE_MMQ / WARP_SIZE;
    constexpr int nload  = 2;
    extern __shared__ unsigned int table[]; // (expert + 1) << MMQ_FEW_ID_KEY_SHIFT | number of entries, 0 for an empty slot
    __shared__ int2 partial[nwarps];

    ggml_cuda_pdl_lc();
    const src_t * GGML_CUDA_RESTRICT x  = x_ptr;
    int4        * GGML_CUDA_RESTRICT vy = (int4 *) vy_ptr;
    ggml_cuda_pdl_sync();

    const int nentries = gridDim.x;
    auto expert_of = [&](const int i) {
        const uint2 ts = fast_div_modulo(i, n_expert_used); // token, slot
        const int   e  = ids[ts.x*si1 + ts.y];
        return e >= 0 && e < n_experts ? e : -1; // other ids skip the slot
    };

    const int     e  = expert_of(blockIdx.x);
    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;
    const uint2   ts = fast_div_modulo(blockIdx.x, n_expert_used);
    const int     it = ts.x;
    const int     is = ts.y;
    const float4  xi = e >= 0 && i0 < ne00 ? quantize_load4(x + it*s12 + (is % ne11)*s11 + i0, 0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // the experts of the first entries are loaded before the table is cleared
    int ej[nload];
#pragma unroll
    for (int k = 0; k < nload; ++k) {
        const int j = k*blockDim.x + threadIdx.x;
        ej[k] = j < nentries ? expert_of(j) : -1;
    }

    const int table_size = 1 << table_bits;
    for (int s = threadIdx.x; s < table_size; s += blockDim.x) {
        table[s] = 0;
    }
    __syncthreads();

    int rank_count = 0; // entries of expert e: earlier ones in the low 16 bits, all in the high 16 bits
    auto insert = [&](const int j, const int ex) {
        if (ex < 0) {
            return;
        }
        rank_count += ex == e ? (1 << 16) + (j < (int) blockIdx.x) : 0;

        const unsigned int key = unsigned(ex + 1) << MMQ_FEW_ID_KEY_SHIFT;
        unsigned int s = (unsigned(ex)*2654435761u) >> (32 - table_bits); // multiplicative hash, then linear probing
        while (true) {
            const unsigned int old = atomicCAS(&table[s], 0u, key | 1u);
            if (old == 0u) {
                break;
            }
            if ((old & ~MMQ_FEW_ID_COUNT_MASK) == key) {
                atomicAdd(&table[s], 1u);
                break;
            }
            s = (s + 1) & (table_size - 1);
        }
    };
#pragma unroll
    for (int k = 0; k < nload; ++k) {
        insert(k*blockDim.x + threadIdx.x, ej[k]);
    }
    for (int j = nload*blockDim.x + threadIdx.x; j < nentries; j += blockDim.x) {
        insert(j, expert_of(j));
    }
    __syncthreads();

    int below_all = 0; // pairs of the experts below e in the low 16 bits, all pairs in the high 16 bits
    for (int s = threadIdx.x; s < table_size; s += blockDim.x) {
        const unsigned int v = table[s];
        if (v != 0u) {
            const int np = ((v & MMQ_FEW_ID_COUNT_MASK) + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
            below_all += (np << 16) + (int(v >> MMQ_FEW_ID_KEY_SHIFT) - 1 < e ? np : 0);
        }
    }
    int2 sums = make_int2(warp_reduce_sum(below_all), warp_reduce_sum(rank_count));
    if (threadIdx.x % WARP_SIZE == 0) {
        partial[threadIdx.x / WARP_SIZE] = sums;
    }
    __syncthreads();
    sums = partial[0];
#pragma unroll
    for (int w = 1; w < nwarps; ++w) {
        sums.x += partial[w].x;
        sums.y += partial[w].y;
    }
    const int below    = sums.x & 0xFFFF;
    const int npairs   = sums.x >> 16;
    const int r        = sums.y & 0xFFFF;
    const int count    = sums.y >> 16;
    const int pair_idx = below + r/MMQ_FEW_NCOLS;

    if (blockIdx.y == 0 && threadIdx.x == 0) {
        if (e >= 0) {
            int * pair = pairs + pair_idx*MMQ_FEW_PAIR_INTS;
            pair[2 + r % MMQ_FEW_NCOLS] = blockIdx.x;
            if (r % MMQ_FEW_NCOLS == 0) {
                pair[0] = e;
                pair[1] = min(count - r, MMQ_FEW_NCOLS);
            }
        }
        // npairs_max <= nentries, so the unused pairs are covered
        if (npairs + (int) blockIdx.x < npairs_max) {
            pairs[(npairs + blockIdx.x)*MMQ_FEW_PAIR_INTS + 1] = 0;
        }
    }

    if (e < 0 && blockIdx.y == 0) {
        dst_t * dst_row = dst + it*stride_col_dst + is*stride_channel_dst;
        for (int i = threadIdx.x; i < nrows_dst; i += blockDim.x) {
            dst_row[i] = ggml_cuda_cast<dst_t>(0.0f);
        }
    }
    if (e < 0 || i0 >= ne00) {
        return;
    }
    int4 * yg = vy + (int64_t(pair_idx)*(ne00/QK_K) + i0/QK_K)*MMQ_FEW_Q8_1_INT4;
    quantize_mmq_few_store<ds_layout, false>(xi, yg, i0 % QK_K, r % MMQ_FEW_NCOLS);
}

template <bool wmma, typename src_t>
static void quantize_mmq_few_q8_1_launch(
        const src_t * x, void * vy, const mmq_q8_1_ds_layout ds_layout, const bool nvfp4_order, const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(ne00 % QK_K == 0);
    GGML_ASSERT(!nvfp4_order || (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4 && !wmma));

    const int64_t block_num_y = (ne00 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(GGML_PAD(ne1, wmma ? MMQ_FEW_WMMA_NCOLS : MMQ_FEW_NCOLS), block_num_y, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, block_size, 0, stream);
    if constexpr (!wmma) {
        if (nvfp4_order) {
            ggml_cuda_kernel_launch(quantize_mmq_few_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_D4, false, true>, launch_params,
                x, vy, ne00, s01, s02, s03, (int) ne1, (int) ne2);
            return;
        }
    }
    switch (ds_layout) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            ggml_cuda_kernel_launch(quantize_mmq_few_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_D4, wmma, false>, launch_params,
                x, vy, ne00, s01, s02, s03, (int) ne1, (int) ne2);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            ggml_cuda_kernel_launch(quantize_mmq_few_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_DS4, wmma, false>, launch_params,
                x, vy, ne00, s01, s02, s03, (int) ne1, (int) ne2);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// Each thread quantizes one sub-block of 16 values like quantize_mmq_nvfp4, columns beyond ne1 are zero.
// A CUDA block takes a chunk of the sub-blocks of one column, so each CUDA block first reads the whole column for the column scale.
template <typename src_t>
static __global__ void quantize_mmq_few_nvfp4(
        const src_t * x_ptr, void * vy_ptr, float * y_scale_ptr, const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int ne1, const int ne2) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    ggml_cuda_pdl_lc();
    const src_t * GGML_CUDA_RESTRICT x       = x_ptr;
    int         * GGML_CUDA_RESTRICT vy      = (int *) vy_ptr;
    float       * GGML_CUDA_RESTRICT y_scale = y_scale_ptr;

    const int     col = blockIdx.x;
    const int64_t i2  = blockIdx.z % ne2;
    const int64_t i3  = blockIdx.z / ne2;
    const src_t * x_row = x + i3*s03 + i2*s02 + int64_t(col)*s01;

    ggml_cuda_pdl_sync();

    float amax = 0.0f;
    if (col < ne1) {
        for (int64_t i0 = 4*threadIdx.x; i0 < ne00; i0 += 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ) {
            const float4 v = quantize_load4(x_row + i0, 0);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
    __shared__ float amax_warp[CUDA_QUANTIZE_BLOCK_SIZE_MMQ/WARP_SIZE];
    amax = block_reduce<block_reduce_method::MAX, CUDA_QUANTIZE_BLOCK_SIZE_MMQ>(amax, amax_warp);

    const float col_scale = amax / (6.0f * 448.0f);
    if (blockIdx.y == 0 && threadIdx.x == 0) {
        y_scale[blockIdx.z*gridDim.x + col] = col_scale;
    }

    const int64_t isb = int64_t(blockIdx.y)*CUDA_QUANTIZE_BLOCK_SIZE_MMQ + threadIdx.x;
    if (isb >= ne00/QK_NVFP4_SUB) {
        return;
    }

    float vals[QK_NVFP4_SUB] = {0.0f};
    if (col < ne1) {
#pragma unroll
        for (int k = 0; k < QK_NVFP4_SUB; k += 4) {
            const float4 v = quantize_load4(x_row + isb*QK_NVFP4_SUB + k, 0);
            vals[k + 0] = v.x;
            vals[k + 1] = v.y;
            vals[k + 2] = v.z;
            vals[k + 3] = v.w;
        }
    }

    uint32_t q[2];
    const uint8_t code = quantize_nvfp4_subblock(vals, col_scale, q[0], q[1]);

    const int64_t kb  = isb / (QK_NVFP4/QK_NVFP4_SUB); // block of 64 values
    const int     sub = isb % (QK_NVFP4/QK_NVFP4_SUB);
    const int     ib  = kb % (QK_K/QK_NVFP4);           // block in the unit of 256 values
    const int     g   = col % MMQ_FEW_NCOLS;
    int * yg = vy + 4*(((blockIdx.z*(ne00/QK_K) + kb/(QK_K/QK_NVFP4))*(gridDim.x/MMQ_FEW_NCOLS) + col/MMQ_FEW_NCOLS)*MMQ_FEW_FP4_INT4);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int i = 2*sub + h; // int of the block
        yg[4*((ib/2)*WARP_SIZE + 4*g + i % 4) + 2*(ib % 2) + i/4] = q[h];
    }
    ((uint8_t *) (yg + 4*(2*WARP_SIZE + g) + ib))[sub] = code;
#else
    GGML_UNUSED_VARS(x_ptr, vy_ptr, y_scale_ptr, ne00, s01, s02, s03, ne1, ne2);
    NO_DEVICE_CODE;
#endif // defined(BLACKWELL_MMA_AVAILABLE)
}

void quantize_mmq_few_nvfp4_cuda(
        const void * x, const ggml_type type_src1, void * vy, float * y_scale, const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(ne00 % QK_K == 0);

    const int64_t nsub = ne00 / QK_NVFP4_SUB;
    const dim3 num_blocks(GGML_PAD(ne1, MMQ_FEW_NCOLS), (nsub + CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / CUDA_QUANTIZE_BLOCK_SIZE_MMQ, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, block_size, 0, stream);
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        using src_t = std::remove_cv_t<std::remove_pointer_t<decltype(x_t)>>;
        ggml_cuda_kernel_launch(quantize_mmq_few_nvfp4<src_t>, launch_params, x_t, vy, y_scale, ne00, s01, s02, s03, (int) ne1, (int) ne2);
    });
}

// A warp converts one unit of 256 values of one column, each thread 8 values. Columns beyond ne1 are zero.
// The scale is a power of 2, so the FP16 values are the src1 values rounded to 11 bits, without overflow.
template <typename src_t>
static __global__ void quantize_mmq_few_f16(
        const src_t * x_ptr, void * vy_ptr, const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int ne1, const int ne2) {
    ggml_cuda_pdl_lc();
    const src_t * GGML_CUDA_RESTRICT x  = x_ptr;
    int4        * GGML_CUDA_RESTRICT vy = (int4 *) vy_ptr;
    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*8;

    if (i0 >= ne00) { // ne00 % QK_K == 0, so all threads of a warp return
        return;
    }
    ggml_cuda_pdl_sync();

    const int64_t i2 = blockIdx.z % ne2;
    const int64_t i3 = blockIdx.z / ne2;
    float4 lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if ((int) blockIdx.x < ne1) {
        const src_t * xc = x + i3*s03 + i2*s02 + blockIdx.x*s01;
        lo = quantize_load4(xc + i0, 0);
        hi = quantize_load4(xc + i0, 1);
    }

    float amax = fmaxf(fmaxf(fmaxf(fabsf(lo.x), fabsf(lo.y)), fmaxf(fabsf(lo.z), fabsf(lo.w))),
                       fmaxf(fmaxf(fabsf(hi.x), fabsf(hi.y)), fmaxf(fabsf(hi.z), fabsf(hi.w))));
    amax = warp_reduce_max<WARP_SIZE>(amax);

    // amax/d in [2^14, 2^15) for amax in [2^-110, 2^128), e is the exponent of amax
    const int   e     = min(max((__float_as_int(amax) >> 23) - 127, -110), 127);
    const float d_inv = amax > 0.0f ? __int_as_float((127 + 14 - e) << 23) : 0.0f;
    const float d     = amax > 0.0f ? __int_as_float((127 - 14 + e) << 23) : 0.0f;

    __align__(16) half2 h[4];
    h[0] = __floats2half2_rn(lo.x*d_inv, lo.y*d_inv);
    h[1] = __floats2half2_rn(lo.z*d_inv, lo.w*d_inv);
    h[2] = __floats2half2_rn(hi.x*d_inv, hi.y*d_inv);
    h[3] = __floats2half2_rn(hi.z*d_inv, hi.w*d_inv);

    const int g  = blockIdx.x % MMQ_FEW_NCOLS; // column in group
    const int iv = threadIdx.x % WARP_SIZE;    // the values [8iv, 8iv + 8) of the unit
    const int b  = iv / 8;                     // block of 64 values
    const int t  = (iv % 8) / 2;
    const int q  = iv % 2;
    int4 * yg = vy + ((blockIdx.z*(ne00/QK_K) + i0/QK_K)*(gridDim.x/MMQ_FEW_NCOLS) + blockIdx.x/MMQ_FEW_NCOLS)*MMQ_FEW_F16_INT4;
    yg[(2*b + q)*WARP_SIZE + 4*g + t] = *(const int4 *) h;
    if (iv == 0) {
        ((float *) (yg + 8*WARP_SIZE))[g] = d;
    }
}

void quantize_mmq_few_f16_cuda(
        const void * x, const ggml_type type_src1, void * vy, const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(ne00 % QK_K == 0);

    const int64_t block_num_y = (ne00 + 8*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (8*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(GGML_PAD(ne1, MMQ_FEW_NCOLS), block_num_y, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, block_size, 0, stream);
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        using src_t = std::remove_cv_t<std::remove_pointer_t<decltype(x_t)>>;
        ggml_cuda_kernel_launch(quantize_mmq_few_f16<src_t>, launch_params, x_t, vy, ne00, s01, s02, s03, (int) ne1, (int) ne2);
    });
}

void quantize_mmq_few_q8_1_cuda(
        const void * x, const ggml_type type_src1, void * vy, const mmq_q8_1_ds_layout ds_layout, const bool nvfp4_order, const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        quantize_mmq_few_q8_1_launch<false>(x_t, vy, ds_layout, nvfp4_order, ne00, s01, s02, s03, ne1, ne2, ne3, stream);
    });
}

void quantize_mmq_few_wmma_q8_1_cuda(
        const void * x, const ggml_type type_src1, void * vy, const mmq_q8_1_ds_layout ds_layout, const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        quantize_mmq_few_q8_1_launch<true>(x_t, vy, ds_layout, /*nvfp4_order =*/ false, ne00, s01, s02, s03, ne1, ne2, ne3, stream);
    });
}

template <ggml_type type_dst, typename src_t>
static void quantize_mmq_few_id_q8_1_cuda(
        const src_t * x, const int32_t * ids, void * vy, int * pairs, const mmq_q8_1_ds_layout ds_layout, const int64_t ne00, const int64_t s11, const int64_t s12,
        const int64_t ne11, const int64_t n_experts, const int64_t n_expert_used, const int64_t n_tokens, const int64_t si1, const int64_t npairs_max,
        ggml_cuda_float_type_t<type_dst> * dst, const int64_t nrows_dst, const int64_t stride_channel_dst, const int64_t stride_col_dst, cudaStream_t stream) {
    GGML_ASSERT(ne00 % QK_K == 0);

    const int64_t nentries    = n_tokens*n_expert_used;
    const int64_t block_num_y = (ne00 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(nentries, block_num_y, 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);

    if (quantize_mmq_few_id_use_hash(n_experts, n_expert_used, n_tokens)) {
        // at least 2 hash table slots per entry
        int table_bits = 1;
        while ((int64_t(1) << table_bits) < 2*nentries) {
            ++table_bits;
        }
        const size_t nbytes_shared    = (size_t(1) << table_bits)*sizeof(unsigned int);
        GGML_ASSERT(nbytes_shared + sizeof(int2)*(CUDA_QUANTIZE_BLOCK_SIZE_MMQ/WARP_SIZE) <= ggml_cuda_info().devices[ggml_cuda_get_device()].smpb);
        const uint3  n_expert_used_fd = init_fastdiv_values(n_expert_used);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, block_size, nbytes_shared, stream);
        switch (ds_layout) {
            case MMQ_Q8_1_DS_LAYOUT_D4:
                ggml_cuda_kernel_launch(quantize_mmq_few_id_q8_1_hash<src_t, MMQ_Q8_1_DS_LAYOUT_D4, type_dst>, launch_params,
                    x, ids, vy, pairs, ne00, s11, s12, (int) ne11, (int) n_experts, n_expert_used_fd, si1, (int) npairs_max, table_bits,
                    dst, (int) nrows_dst, stride_channel_dst, stride_col_dst);
                break;
            case MMQ_Q8_1_DS_LAYOUT_DS4:
                ggml_cuda_kernel_launch(quantize_mmq_few_id_q8_1_hash<src_t, MMQ_Q8_1_DS_LAYOUT_DS4, type_dst>, launch_params,
                    x, ids, vy, pairs, ne00, s11, s12, (int) ne11, (int) n_experts, n_expert_used_fd, si1, (int) npairs_max, table_bits,
                    dst, (int) nrows_dst, stride_channel_dst, stride_col_dst);
                break;
            default:
                GGML_ABORT("fatal error");
        }
        return;
    }

    GGML_ASSERT(n_tokens <= 32); // one bit per token
    const size_t nbytes_shared = (2*n_experts + 1)*sizeof(int);
    GGML_ASSERT(nbytes_shared <= ggml_cuda_info().devices[ggml_cuda_get_device()].smpb);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, block_size, nbytes_shared, stream);
    switch (ds_layout) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            ggml_cuda_kernel_launch(quantize_mmq_few_id_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_D4, type_dst>, launch_params,
                x, ids, vy, pairs, ne00, s11, s12, (int) ne11, (int) n_experts, (int) n_expert_used, si1, (int) npairs_max,
                dst, (int) nrows_dst, stride_channel_dst, stride_col_dst);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            ggml_cuda_kernel_launch(quantize_mmq_few_id_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_DS4, type_dst>, launch_params,
                x, ids, vy, pairs, ne00, s11, s12, (int) ne11, (int) n_experts, (int) n_expert_used, si1, (int) npairs_max,
                dst, (int) nrows_dst, stride_channel_dst, stride_col_dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void quantize_mmq_few_id_q8_1_cuda(
        const void * x, const ggml_type type_src1, const int32_t * ids, void * vy, int * pairs, const mmq_q8_1_ds_layout ds_layout, const int64_t ne00, const int64_t s11, const int64_t s12,
        const int64_t ne11, const int64_t n_experts, const int64_t n_expert_used, const int64_t n_tokens, const int64_t si1, const int64_t npairs_max,
        void * dst, const int64_t nrows_dst, const int64_t stride_channel_dst, const int64_t stride_col_dst, const ggml_type type_dst, cudaStream_t stream) {
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        switch (type_dst) {
            case GGML_TYPE_F32:
                quantize_mmq_few_id_q8_1_cuda<GGML_TYPE_F32>(x_t, ids, vy, pairs, ds_layout, ne00, s11, s12, ne11, n_experts, n_expert_used, n_tokens,
                    si1, npairs_max, (float *) dst, nrows_dst, stride_channel_dst, stride_col_dst, stream);
                break;
            case GGML_TYPE_BF16:
                quantize_mmq_few_id_q8_1_cuda<GGML_TYPE_BF16>(x_t, ids, vy, pairs, ds_layout, ne00, s11, s12, ne11, n_experts, n_expert_used, n_tokens,
                    si1, npairs_max, (nv_bfloat16 *) dst, nrows_dst, stride_channel_dst, stride_col_dst, stream);
                break;
            default:
                GGML_ABORT("fatal error");
        }
    });
}

// scatter=true reuses the quant kernel: grid over tokens, ids = inverse map (token slot -> compact row)
template <typename src_t>
static void quantize_scatter_mmq_q8_1_cuda(
        const src_t * x, const int32_t * ids_src1_inv, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t stride_token, const int64_t ne0,
        const int64_t n_tokens, const int64_t nrows_dst, const int n_expert_used, cudaStream_t stream) {
    GGML_ASSERT(ne00 % 4 == 0);
    GGML_ASSERT(ne0 % QK8_1_MMQ == 0);

    const int64_t block_num_y = (ne0 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(n_tokens, block_num_y, 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    switch (mmq_get_q8_1_ds_layout(type_src0)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            quantize_mmq_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_D4, true><<<num_blocks, block_size, 0, stream>>>(
                x, ids_src1_inv, vy, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/(int) nrows_dst, /*ne2=*/1, n_expert_used);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            quantize_mmq_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_DS4, true><<<num_blocks, block_size, 0, stream>>>(
                x, ids_src1_inv, vy, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/(int) nrows_dst, /*ne2=*/1, n_expert_used);
            break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6:
            quantize_mmq_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_D2S6, true><<<num_blocks, block_size, 0, stream>>>(
                x, ids_src1_inv, vy, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/(int) nrows_dst, /*ne2=*/1, n_expert_used);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void quantize_scatter_mmq_q8_1_cuda(
        const void * x, const ggml_type type_src1, const int32_t * ids_src1_inv, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t stride_token, const int64_t ne0,
        const int64_t n_tokens, const int64_t nrows_dst, const int n_expert_used, cudaStream_t stream) {
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        quantize_scatter_mmq_q8_1_cuda(x_t, ids_src1_inv, vy, type_src0, ne00, stride_token, ne0, n_tokens, nrows_dst, n_expert_used, stream);
    });
}

// scatter=true reuses the quant kernels: grid over tokens, ids = inverse map (token slot -> compact row)
template <typename src_t>
static void quantize_scatter_mmq_fp4_cuda(
        const src_t * x, const int32_t * ids_src1_inv, void * vy, float * scale, const ggml_type type_src0, const bool use_aligned_float8,
        const int64_t ne00, const int64_t stride_token, const int64_t ne0,
        const int64_t n_tokens, const int64_t nrows_dst, const int n_expert_used, cudaStream_t stream) {
    GGML_ASSERT(ne0 > 0);
    if (type_src0 == GGML_TYPE_NVFP4) {
        GGML_ASSERT(scale);
        GGML_ASSERT(ne00 % QK_NVFP4 == 0);
        const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
        const dim3 num_blocks(n_tokens, 1, 1);
        if (use_aligned_float8) {
            quantize_mmq_nvfp4<src_t, true, true><<<num_blocks, block_size, 0, stream>>>(
                x, ids_src1_inv, vy, scale, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/nrows_dst, /*ne2=*/1, n_expert_used);
        } else {
            quantize_mmq_nvfp4<src_t, true, false><<<num_blocks, block_size, 0, stream>>>(
                x, ids_src1_inv, vy, scale, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/nrows_dst, /*ne2=*/1, n_expert_used);
        }
    } else {
        GGML_ASSERT(type_src0 == GGML_TYPE_MXFP4);
        constexpr int nwarps = 8;
        constexpr int vals_per_block = nwarps * 2 * QK_MXFP4;
        const int64_t block_num_y = (ne0 + vals_per_block - 1) / vals_per_block;
        const dim3 block_size(WARP_SIZE, nwarps, 1);
        const dim3 num_blocks(n_tokens, block_num_y, 1);
        quantize_mmq_mxfp4<src_t, true><<<num_blocks, block_size, 0, stream>>>(
            x, ids_src1_inv, vy, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/(int) nrows_dst, /*ne2=*/1, n_expert_used);
    }
}

void quantize_scatter_mmq_fp4_cuda(
        const void * x, const ggml_type type_src1, const int32_t * ids_src1_inv, void * vy, float * scale, const ggml_type type_src0,
        const bool use_aligned_float8, const int64_t ne00, const int64_t stride_token, const int64_t ne0,
        const int64_t n_tokens, const int64_t nrows_dst, const int n_expert_used, cudaStream_t stream) {
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        quantize_scatter_mmq_fp4_cuda(x_t, ids_src1_inv, vy, scale, type_src0, use_aligned_float8, ne00, stride_token, ne0,
            n_tokens, nrows_dst, n_expert_used, stream);
    });
}

template <typename src_t>
static void quantize_mmq_fp4_cuda(
        const src_t * x, const int32_t * ids, void * vy, float * scale, const ggml_type type_src0, const bool use_aligned_float8,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(type_src0 == GGML_TYPE_MXFP4 || type_src0 == GGML_TYPE_NVFP4);
    GGML_ASSERT(ne0 > 0);

    if (type_src0 == GGML_TYPE_NVFP4) {
        GGML_ASSERT(scale);
        GGML_ASSERT(ne00 % QK_NVFP4 == 0);
        const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
        const dim3 num_blocks(ne1, ne2 * ne3, 1);
        if (use_aligned_float8) {
            quantize_mmq_nvfp4<src_t, false, true><<<num_blocks, block_size, 0, stream>>>(
                x, ids, vy, scale, ne00, s01, s02, s03, ne0, ne1, ne2, /*n_expert_used=*/0);
        } else {
            quantize_mmq_nvfp4<src_t, false, false><<<num_blocks, block_size, 0, stream>>>(
                x, ids, vy, scale, ne00, s01, s02, s03, ne0, ne1, ne2, /*n_expert_used=*/0);
        }
    } else {
        GGML_ASSERT(ne0 % (2 * QK_MXFP4) == 0);

        constexpr int nwarps = 8;
        constexpr int vals_per_warp  = 2 * QK_MXFP4;
        constexpr int vals_per_block = nwarps * vals_per_warp;

        const int64_t block_num_y = (ne0 + vals_per_block - 1) / vals_per_block;
        const dim3    num_blocks(ne1, block_num_y, ne2 * ne3);
        const dim3    block_size(WARP_SIZE, nwarps, 1);

        quantize_mmq_mxfp4<src_t, false><<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2, /*n_expert_used=*/0);
    }
}

void quantize_mmq_fp4_cuda(
        const void * x, const ggml_type type_src1, const int32_t * ids, void * vy, float * scale, const ggml_type type_src0,
        const bool use_aligned_float8, const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        quantize_mmq_fp4_cuda(x_t, ids, vy, scale, type_src0, use_aligned_float8, ne00, s01, s02, s03, ne0, ne1, ne2, ne3, stream);
    });
}
