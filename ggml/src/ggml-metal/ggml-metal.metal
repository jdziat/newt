#define GGML_COMMON_DECL_METAL
#define GGML_COMMON_IMPL_METAL
#if defined(GGML_METAL_EMBED_LIBRARY)
__embed_ggml-common.h__
#else
#include "ggml-common.h"
#endif
#include "ggml-metal-impl.h"

#include <metal_stdlib>

#ifdef GGML_METAL_HAS_TENSOR
#include <metal_tensor>

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

using namespace metal;

#define MAX(x, y) ((x) > (y) ? (x) : (y))
#define MIN(x, y) ((x) < (y) ? (x) : (y))
#define SWAP(x, y) { auto tmp = (x); (x) = (y); (y) = tmp; }

#define PAD2(x, n) (((x) + (n) - 1) & ~((n) - 1))

#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)

#define N_SIMDWIDTH 32 // assuming SIMD group size is 32

// ref: https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf
//
// cmd:
//   .../usr/bin/metal -dM -E -c                             ggml/src/ggml-metal/ggml-metal.metal
//   .../usr/bin/metal -dM -E -c -target air64-apple-ios14.0 ggml/src/ggml-metal/ggml-metal.metal
//
#if __METAL_VERSION__ < 310 && defined(GGML_METAL_HAS_BF16)
#undef GGML_METAL_HAS_BF16
#endif

#if defined(GGML_METAL_HAS_BF16)
typedef matrix<bfloat, 4, 4> bfloat4x4;
typedef matrix<bfloat, 2, 4> bfloat2x4;
#endif

constexpr constant static float kvalues_iq4nl_f[16] = {
    -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f, 1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f
};

constexpr constant static float kvalues_mxfp4_f[16] = {
    0, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
};

static inline int best_index_int8(int n, constant float * val, float x) {
    if (x <= val[0]) return 0;
    if (x >= val[n-1]) return n-1;
    int ml = 0, mu = n-1;
    while (mu-ml > 1) {
        int mav = (ml+mu)/2;
        if (x < val[mav]) mu = mav; else ml = mav;
    }
    return x - val[mu-1] < val[mu] - x ? mu-1 : mu;
}

static inline float e8m0_to_fp32(uint8_t x) {
    uint32_t bits;

    if (x == 0) {
        bits = 0x00400000;
    } else {
        bits = (uint32_t) x << 23;
    }

    return as_type<float>(bits);
}

static inline float dot(float x, float y) {
    return x*y;
}

static inline float sum(float x) {
    return x;
}

static inline float sum(float4 x) {
    return x[0] + x[1] + x[2] + x[3];
}

// NOTE: this is not dequantizing - we are simply fitting the template
template <typename type4x4>
void dequantize_f32(device const float4x4 * src, short il, thread type4x4 & reg) {
    reg = (type4x4)(*src);
}

template <typename type4>
void dequantize_f32_t4(device const float4 * src, short il, thread type4 & reg) {
    reg = (type4)(*src);
}

template <typename type4x4>
void dequantize_f16(device const half4x4 * src, short il, thread type4x4 & reg) {
    reg = (type4x4)(*src);
}

template <typename type4>
void dequantize_f16_t4(device const half4 * src, short il, thread type4 & reg) {
    reg = (type4)(*(src));
}

#if defined(GGML_METAL_HAS_BF16)
template <typename type4x4>
void dequantize_bf16(device const bfloat4x4 * src, short il, thread type4x4 & reg) {
    reg = (type4x4)(*src);
}

template <typename type4>
void dequantize_bf16_t4(device const bfloat4 * src, short il, thread type4 & reg) {
    reg = (type4)(*(src));
}
#endif

template <typename type4x4>
void dequantize_q4_0(device const block_q4_0 * xb, short il, thread type4x4 & reg) {
    device const uint16_t * qs = ((device const uint16_t *)xb + 1);
    const float d1 = il ? (xb->d / 16.h) : xb->d;
    const float d2 = d1 / 256.f;
    const float md = -8.h * xb->d;
    const ushort mask0 = il ? 0x00F0 : 0x000F;
    const ushort mask1 = mask0 << 8;

    float4x4 reg_f;

    for (int i = 0; i < 8; i++) {
        reg_f[i/2][2*(i%2) + 0] = d1 * (qs[i] & mask0) + md;
        reg_f[i/2][2*(i%2) + 1] = d2 * (qs[i] & mask1) + md;
    }

    reg = (type4x4) reg_f;
}

template <typename type4>
void dequantize_q4_0_t4(device const block_q4_0 * xb, short il, thread type4 & reg) {
    device const uint16_t * qs = ((device const uint16_t *)xb + 1);
    const float d1 = (il/4) ? (xb->d / 16.h) : xb->d;
    const float d2 = d1 / 256.f;
    const float md = -8.h * xb->d;
    const ushort mask0 = (il/4) ? 0x00F0 : 0x000F;
    const ushort mask1 = mask0 << 8;

    for (int i = 0; i < 2; i++) {
        reg[2*i + 0] = d1 * (qs[2*(il%4) + i] & mask0) + md;
        reg[2*i + 1] = d2 * (qs[2*(il%4) + i] & mask1) + md;
    }
}

void quantize_q4_0(device const float * src, device block_q4_0 & dst) {
#pragma METAL fp math_mode(safe)
    float amax = 0.0f; // absolute max
    float max  = 0.0f;

    for (int j = 0; j < QK4_0; j++) {
        const float v = src[j];
        if (amax < fabs(v)) {
            amax = fabs(v);
            max  = v;
        }
    }

    const float d = max / -8;
    const float id = d ? 1.0f/d : 0.0f;

    dst.d = d;

    for (int j = 0; j < QK4_0/2; ++j) {
        const float x0 = src[0       + j]*id;
        const float x1 = src[QK4_0/2 + j]*id;

        const uint8_t xi0 = MIN(15, (int8_t)(x0 + 8.5f));
        const uint8_t xi1 = MIN(15, (int8_t)(x1 + 8.5f));

        dst.qs[j]  = xi0;
        dst.qs[j] |= xi1 << 4;
    }
}

void quantize_q4_1(device const float * src, device block_q4_1 & dst) {
#pragma METAL fp math_mode(safe)
    float min = FLT_MAX;
    float max = -FLT_MAX;

    for (int j = 0; j < QK4_1; j++) {
        const float v = src[j];
        if (min > v) min = v;
        if (max < v) max = v;
    }

    const float d = (max - min) / ((1 << 4) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    dst.d = d;
    dst.m = min;

    for (int j = 0; j < QK4_1/2; ++j) {
        const float x0 = (src[0       + j] - min)*id;
        const float x1 = (src[QK4_1/2 + j] - min)*id;

        const uint8_t xi0 = MIN(15, (int8_t)(x0 + 0.5f));
        const uint8_t xi1 = MIN(15, (int8_t)(x1 + 0.5f));

        dst.qs[j]  = xi0;
        dst.qs[j] |= xi1 << 4;
    }
}

void quantize_q5_0(device const float * src, device block_q5_0 & dst) {
#pragma METAL fp math_mode(safe)
    float amax = 0.0f; // absolute max
    float max  = 0.0f;

    for (int j = 0; j < QK5_0; j++) {
        const float v = src[j];
        if (amax < fabs(v)) {
            amax = fabs(v);
            max  = v;
        }
    }

    const float d = max / -16;
    const float id = d ? 1.0f/d : 0.0f;

    dst.d = d;

    uint32_t qh = 0;
    for (int j = 0; j < QK5_0/2; ++j) {
        const float x0 = src[0       + j]*id;
        const float x1 = src[QK5_0/2 + j]*id;

        const uint8_t xi0 = MIN(31, (int8_t)(x0 + 16.5f));
        const uint8_t xi1 = MIN(31, (int8_t)(x1 + 16.5f));

        dst.qs[j] = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_0/2);
    }

    thread const uint8_t * qh8 = (thread const uint8_t *)&qh;

    for (int j = 0; j < 4; ++j) {
        dst.qh[j] = qh8[j];
    }
}

void quantize_q5_1(device const float * src, device block_q5_1 & dst) {
#pragma METAL fp math_mode(safe)
    float max = src[0];
    float min = src[0];

    for (int j = 1; j < QK5_1; j++) {
        const float v = src[j];
        min = v < min ? v : min;
        max = v > max ? v : max;
    }

    const float d = (max - min) / 31;
    const float id = d ? 1.0f/d : 0.0f;

    dst.d = d;
    dst.m = min;

    uint32_t qh = 0;
    for (int j = 0; j < QK5_1/2; ++j) {
        const float x0 = (src[0       + j] - min)*id;
        const float x1 = (src[QK5_1/2 + j] - min)*id;

        const uint8_t xi0 = (uint8_t)(x0 + 0.5f);
        const uint8_t xi1 = (uint8_t)(x1 + 0.5f);

        dst.qs[j] = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_1/2);
    }

    thread const uint8_t * qh8 = (thread const uint8_t *)&qh;

    for (int j = 0; j < 4; ++j) {
        dst.qh[j] = qh8[j];
    }
}

void quantize_q8_0(device const float * src, device block_q8_0 & dst) {
#pragma METAL fp math_mode(safe)
    float amax = 0.0f; // absolute max

    for (int j = 0; j < QK8_0; j++) {
        const float v = src[j];
        amax = MAX(amax, fabs(v));
    }

    const float d = amax / ((1 << 7) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    dst.d = d;

    for (int j = 0; j < QK8_0; ++j) {
        const float x0 = src[j]*id;

        dst.qs[j] = round(x0);
    }
}

void quantize_iq4_nl(device const float * src, device block_iq4_nl & dst) {
#pragma METAL fp math_mode(safe)
    float amax = 0.0f; // absolute max
    float max  = 0.0f;

    for (int j = 0; j < QK4_NL; j++) {
        const float v = src[j];
        if (amax < fabs(v)) {
            amax = fabs(v);
            max  = v;
        }
    }

    const float d = max / kvalues_iq4nl_f[0];
    const float id = d ? 1.0f/d : 0.0f;

    float sumqx = 0, sumq2 = 0;
    for (int j = 0; j < QK4_NL/2; ++j) {
        const float x0 = src[0        + j]*id;
        const float x1 = src[QK4_NL/2 + j]*id;

        const uint8_t xi0 = best_index_int8(16, kvalues_iq4nl_f, x0);
        const uint8_t xi1 = best_index_int8(16, kvalues_iq4nl_f, x1);

        dst.qs[j] = xi0 | (xi1 << 4);

        const float v0 = kvalues_iq4nl_f[xi0];
        const float v1 = kvalues_iq4nl_f[xi1];
        const float w0 = src[0        + j]*src[0        + j];
        const float w1 = src[QK4_NL/2 + j]*src[QK4_NL/2 + j];
        sumqx += w0*v0*src[j] + w1*v1*src[QK4_NL/2 + j];
        sumq2 += w0*v0*v0 + w1*v1*v1;

    }

    dst.d = sumq2 > 0 ? sumqx/sumq2 : d;
}

template <typename type4x4>
void dequantize_q4_1(device const block_q4_1 * xb, short il, thread type4x4 & reg) {
    device const uint16_t * qs = ((device const uint16_t *)xb + 2);
    const float d1 = il ? (xb->d / 16.h) : xb->d;
    const float d2 = d1 / 256.f;
    const float  m = xb->m;
    const ushort mask0 = il ? 0x00F0 : 0x000F;
    const ushort mask1 = mask0 << 8;

    float4x4 reg_f;

    for (int i = 0; i < 8; i++) {
        reg_f[i/2][2*(i%2) + 0] = ((qs[i] & mask0) * d1) + m;
        reg_f[i/2][2*(i%2) + 1] = ((qs[i] & mask1) * d2) + m;
    }

    reg = (type4x4) reg_f;
}

template <typename type4>
void dequantize_q4_1_t4(device const block_q4_1 * xb, short il, thread type4 & reg) {
    device const uint16_t * qs = ((device const uint16_t *)xb + 2);
    const float d1 = (il/4) ? (xb->d / 16.h) : xb->d;
    const float d2 = d1 / 256.f;
    const float  m = xb->m;
    const ushort mask0 = (il/4) ? 0x00F0 : 0x000F;
    const ushort mask1 = mask0 << 8;

    for (int i = 0; i < 2; i++) {
        reg[2*i + 0] = d1 * (qs[2*(il%4) + i] & mask0) + m;
        reg[2*i + 1] = d2 * (qs[2*(il%4) + i] & mask1) + m;
    }
}

template <typename type4x4>
void dequantize_q5_0(device const block_q5_0 * xb, short il, thread type4x4 & reg) {
    device const uint16_t * qs = ((device const uint16_t *)xb + 3);
    const float d = xb->d;
    const float md = -16.h * xb->d;
    const ushort mask = il ? 0x00F0 : 0x000F;

    const uint32_t qh = *((device const uint32_t *)xb->qh);

    const int x_mv = il ? 4 : 0;

    const int gh_mv = il ? 12 : 0;
    const int gh_bk = il ?  0 : 4;

    float4x4 reg_f;

    for (int i = 0; i < 8; i++) {
        // extract the 5-th bits for x0 and x1
        const uint8_t xh_0 = ((qh >> (gh_mv + 2*i  )) << gh_bk) & 0x10;
        const uint8_t xh_1 = ((qh >> (gh_mv + 2*i+1)) << gh_bk) & 0x10;

        // combine the 4-bits from qs with the 5th bit
        const int32_t x0 = ((((qs[i]     ) & mask) >> x_mv) | xh_0);
        const int32_t x1 = ((((qs[i] >> 8) & mask) >> x_mv) | xh_1);

        reg_f[i/2][2*(i%2) + 0] = d * x0 + md;
        reg_f[i/2][2*(i%2) + 1] = d * x1 + md;
    }

    reg = (type4x4) reg_f;
}

template <typename type4>
void dequantize_q5_0_t4(device const block_q5_0 * xb, short il, thread type4 & reg) {
    device const uint16_t * qs = ((device const uint16_t *)xb + 3);
    const float d = xb->d;
    const float md = -16.h * xb->d;
    const ushort mask = (il/4) ? 0x00F0 : 0x000F;

    const uint32_t qh = *((device const uint32_t *)xb->qh);

    const int x_mv = (il/4) ? 4 : 0;

    const int gh_mv = (il/4) ? 12 : 0;
    const int gh_bk = (il/4) ?  0 : 4;

    for (int ii = 0; ii < 2; ii++) {
        int i = 2*(il%4) + ii;

        // extract the 5-th bits for x0 and x1
        const uint8_t xh_0 = ((qh >> (gh_mv + 2*i  )) << gh_bk) & 0x10;
        const uint8_t xh_1 = ((qh >> (gh_mv + 2*i+1)) << gh_bk) & 0x10;

        // combine the 4-bits from qs with the 5th bit
        const int32_t x0 = ((((qs[i]     ) & mask) >> x_mv) | xh_0);
        const int32_t x1 = ((((qs[i] >> 8) & mask) >> x_mv) | xh_1);

        reg[2*ii + 0] = d * x0 + md;
        reg[2*ii + 1] = d * x1 + md;
    }
}

template <typename type4x4>
void dequantize_q5_1(device const block_q5_1 * xb, short il, thread type4x4 & reg) {
    device const uint16_t * qs = ((device const uint16_t *)xb + 4);
    const float d = xb->d;
    const float m = xb->m;
    const ushort mask = il ? 0x00F0 : 0x000F;

    const uint32_t qh = *((device const uint32_t *)xb->qh);

    const int x_mv = il ? 4 : 0;

    const int gh_mv = il ? 12 : 0;
    const int gh_bk = il ?  0 : 4;

    float4x4 reg_f;

    for (int i = 0; i < 8; i++) {
        // extract the 5-th bits for x0 and x1
        const uint8_t xh_0 = ((qh >> (gh_mv + 2*i  )) << gh_bk) & 0x10;
        const uint8_t xh_1 = ((qh >> (gh_mv + 2*i+1)) << gh_bk) & 0x10;

        // combine the 4-bits from qs with the 5th bit
        const int32_t x0 = ((((qs[i]     ) & mask) >> x_mv) | xh_0);
        const int32_t x1 = ((((qs[i] >> 8) & mask) >> x_mv) | xh_1);

        reg_f[i/2][2*(i%2) + 0] = d * x0 + m;
        reg_f[i/2][2*(i%2) + 1] = d * x1 + m;
    }

    reg = (type4x4) reg_f;
}

template <typename type4>
void dequantize_q5_1_t4(device const block_q5_1 * xb, short il, thread type4 & reg) {
    device const uint16_t * qs = ((device const uint16_t *)xb + 4);
    const float d = xb->d;
    const float m = xb->m;
    const ushort mask = (il/4) ? 0x00F0 : 0x000F;

    const uint32_t qh = *((device const uint32_t *)xb->qh);

    const int x_mv = (il/4) ? 4 : 0;

    const int gh_mv = (il/4) ? 12 : 0;
    const int gh_bk = (il/4) ?  0 : 4;

    for (int ii = 0; ii < 2; ii++) {
        int i = 2*(il%4) + ii;

        // extract the 5-th bits for x0 and x1
        const uint8_t xh_0 = ((qh >> (gh_mv + 2*i  )) << gh_bk) & 0x10;
        const uint8_t xh_1 = ((qh >> (gh_mv + 2*i+1)) << gh_bk) & 0x10;

        // combine the 4-bits from qs with the 5th bit
        const int32_t x0 = ((((qs[i]     ) & mask) >> x_mv) | xh_0);
        const int32_t x1 = ((((qs[i] >> 8) & mask) >> x_mv) | xh_1);

        reg[2*ii + 0] = d * x0 + m;
        reg[2*ii + 1] = d * x1 + m;
    }
}

template <typename type4x4>
void dequantize_q8_0(device const block_q8_0 *xb, short il, thread type4x4 & reg) {
    device const int8_t * qs = ((device const int8_t *)xb->qs);
    const float d = xb->d;

    float4x4 reg_f;

    for (int i = 0; i < 16; i++) {
        reg_f[i/4][i%4] = (qs[i + 16*il] * d);
    }

    reg = (type4x4) reg_f;
}

template <typename type4>
void dequantize_q8_0_t4(device const block_q8_0 *xb, short il, thread type4 & reg) {
    device const int8_t * qs = ((device const int8_t *)xb->qs);
    const float d = xb->d;

    for (int i = 0; i < 4; i++) {
        reg[i] = (qs[4*(il%4) + i + 16*(il/4)] * d);
    }
}

template <typename type4x4>
void dequantize_mxfp4(device const block_mxfp4 * xb, short il, thread type4x4 & reg) {
    device const uint8_t * q2 = (device const uint8_t *)xb->qs;

    const float d = e8m0_to_fp32(xb->e);
    const uint8_t shr = il >= 1 ? 4 : 0;

    for (int i = 0; i < 4; ++i) {
        reg[i][0] = d * kvalues_mxfp4_f[(q2[4*i + 0] >> shr) & 0x0F];
        reg[i][1] = d * kvalues_mxfp4_f[(q2[4*i + 1] >> shr) & 0x0F];
        reg[i][2] = d * kvalues_mxfp4_f[(q2[4*i + 2] >> shr) & 0x0F];
        reg[i][3] = d * kvalues_mxfp4_f[(q2[4*i + 3] >> shr) & 0x0F];
    }
}

template <typename type4>
void dequantize_mxfp4_t4(device const block_mxfp4 * xb, short il, thread type4 & reg) {
    device const uint8_t * q2 = (device const uint8_t *)xb->qs;

    const float d = e8m0_to_fp32(xb->e);
    const short il4 = il%4;

    const uint8_t shr = il >= 4 ? 4 : 0;

    reg[0] = d * kvalues_mxfp4_f[(q2[4*il4 + 0] >> shr) & 0x0F];
    reg[1] = d * kvalues_mxfp4_f[(q2[4*il4 + 1] >> shr) & 0x0F];
    reg[2] = d * kvalues_mxfp4_f[(q2[4*il4 + 2] >> shr) & 0x0F];
    reg[3] = d * kvalues_mxfp4_f[(q2[4*il4 + 3] >> shr) & 0x0F];
}

template <typename type4x4>
void dequantize_q2_K(device const block_q2_K *xb, short il, thread type4x4 & reg) {
    const float d = xb->d;
    const float min = xb->dmin;
    device const uint8_t * q = (device const uint8_t *)xb->qs;
    float dl, ml;
    uint8_t sc = xb->scales[il];

    q = q + 32*(il/8) + 16*(il&1);
    il = (il/2)%4;

    half  coef = il>1 ? (il>2 ? 1/64.h : 1/16.h) : (il>0 ? 1/4.h : 1.h);
    uchar mask = il>1 ? (il>2 ? 192    : 48)     : (il>0 ? 12    : 3);
    dl = d * (sc & 0xF) * coef, ml = min * (sc >> 4);
    for (int i = 0; i < 16; ++i) {
        reg[i/4][i%4] = dl * (q[i] & mask) - ml;
    }
}

template <typename type4x4>
void dequantize_q3_K(device const block_q3_K *xb, short il, thread type4x4 & reg) {
    const half d_all = xb->d;
    device const uint8_t * q = (device const uint8_t *)xb->qs;
    device const uint8_t * h = (device const uint8_t *)xb->hmask;
    device const int8_t * scales = (device const int8_t *)xb->scales;

    q = q + 32 * (il/8) + 16 * (il&1);
    h = h + 16 * (il&1);
    uint8_t m = 1 << (il/2);
    uint16_t kmask1 = (il/4)>1 ? ((il/4)>2 ? 192 : 48) : \
                                 ((il/4)>0 ? 12  : 3);
    uint16_t kmask2 = il/8 ? 0xF0 : 0x0F;
    uint16_t scale_2 = scales[il%8], scale_1 = scales[8 + il%4];
    int16_t  dl_int = (il/4)&1 ? (scale_2&kmask2) | ((scale_1&kmask1) << 2)
                               : (scale_2&kmask2) | ((scale_1&kmask1) << 4);
    float dl = il<8 ? d_all * (dl_int - 32.f) : d_all * (dl_int / 16.f - 32.f);
    const float ml = 4.f * dl;

    il = (il/2) & 3;
    const half    coef = il>1 ? (il>2 ? 1/64.h : 1/16.h) : (il>0 ? 1/4.h : 1.h);
    const uint8_t mask = il>1 ? (il>2 ? 192    : 48)     : (il>0 ? 12    : 3);
    dl *= coef;

    for (int i = 0; i < 16; ++i) {
        reg[i/4][i%4] = dl * (q[i] & mask) - (h[i] & m ? 0 : ml);
    }
}

static inline uchar2 get_scale_min_k4_just2(int j, int k, device const uchar * q) {
    return j < 4 ? uchar2{uchar(q[j+0+k] & 63), uchar(q[j+4+k] & 63)}
                 : uchar2{uchar((q[j+4+k] & 0xF) | ((q[j-4+k] & 0xc0) >> 2)), uchar((q[j+4+k] >> 4) | ((q[j-0+k] & 0xc0) >> 2))};
}

template <typename type4x4>
void dequantize_q4_K(device const block_q4_K * xb, short il, thread type4x4 & reg) {
    device const uchar * q = xb->qs;

    short is = (il/4) * 2;
    q = q + (il/4) * 32 + 16 * (il&1);
    il = il & 3;
    const uchar2 sc = get_scale_min_k4_just2(is, il/2, xb->scales);
    const float dl = (float) xb->d * sc[0];
    const float ml = (float) xb->dmin * sc[1];

    device const uchar4 * q4 = (device const uchar4 *) q;
    if (il < 2) {
        FOR_UNROLL (int c = 0; c < 4; ++c) {
            const uchar4 v = q4[c] & 0x0F;
            const float4 f = dl * float4(v) - ml;
            reg[c][0] = f[0]; reg[c][1] = f[1]; reg[c][2] = f[2]; reg[c][3] = f[3];
        }
    } else {
        FOR_UNROLL (int c = 0; c < 4; ++c) {
            const uchar4 v = q4[c] >> 4;
            const float4 f = dl * float4(v) - ml;
            reg[c][0] = f[0]; reg[c][1] = f[1]; reg[c][2] = f[2]; reg[c][3] = f[3];
        }
    }
}

template <typename type4x4>
void dequantize_q5_K(device const block_q5_K *xb, short il, thread type4x4 & reg) {
    device const uint8_t * q  = xb->qs;
    device const uint8_t * qh = xb->qh;

    short is = (il/4) * 2;
    q  = q + 32 * (il/4) + 16 * (il&1);
    qh = qh + 16 * (il&1);
    uint8_t ul = 1 << (il/2);
    il = il & 3;
    const uchar2 sc = get_scale_min_k4_just2(is, il/2, xb->scales);
    const float d = il < 2 ? xb->d : xb->d / 16.f;
    const float min = xb->dmin;
    const float dl = d * sc[0];
    const float ml = min * sc[1];

    const ushort mask  = il<2 ? 0x0F : 0xF0;
    const float qh_val = il<2 ? 16.f : 256.f;
    for (int i = 0; i < 16; ++i) {
        reg[i/4][i%4] = dl * ((q[i] & mask) + (qh[i] & ul ? qh_val : 0)) - ml;
    }
}

template <typename type4x4>
void dequantize_q6_K(device const block_q6_K *xb, short il, thread type4x4 & reg) {
    const half d_all = xb->d;
    device const uint16_t * ql = (device const uint16_t *)xb->ql;
    device const uint16_t * qh = (device const uint16_t *)xb->qh;
    device const int8_t * scales = (device const int8_t *)xb->scales;

    ql = ql + 32*(il/8) + 16*((il/2)&1) + 8*(il&1);
    qh = qh + 16*(il/8) + 8*(il&1);
    float sc = scales[(il%2) + 2 * ((il/2))];
    il = (il/2) & 3;

    const uint32_t kmask1 = il>1 ? (il>2 ? 0xC0C0C0C0 : 0x30303030) : (il>0 ? 0x0C0C0C0C : 0x03030303);
    const uint32_t kmask2 = il>1 ? 0xF0F0F0F0                       : 0x0F0F0F0F;
    const float ml = d_all * sc * 32.f;
    const float dl0 = d_all * sc;
    const float dl1 = dl0 / 256.f;
    const float dl2 = dl0 / (256.f * 256.f);
    const float dl3 = dl0 / (256.f * 256.f * 256.f);
    const uint8_t shr_h = il>2 ? 2 : 0;
    const uint8_t shl_h = il>1 ? 0 : (il>0 ? 2 : 4);
    const uint8_t shr_l = il>1 ? 4 : 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t  low = (ql[2*i] | (uint32_t)(ql[2*i+1] << 16)) & kmask2;
        const uint32_t high = (qh[2*i] | (uint32_t)(qh[2*i+1] << 16)) & kmask1;
        const uint32_t q = ((high << shl_h) >> shr_h) | (low >> shr_l);
        reg[i][0] = dl0 *  ((half)(q & 0xFF))       - ml;
        reg[i][1] = dl1 * ((float)(q & 0xFF00))     - ml;
        reg[i][2] = dl2 * ((float)(q & 0xFF0000))   - ml;
        reg[i][3] = dl3 * ((float)(q & 0xFF000000)) - ml;
    }
}

template <typename type4x4>
void dequantize_iq2_xxs(device const block_iq2_xxs * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    // each block of 32 needs 2 uint32_t's for the quants & scale, so 4 uint16_t's.
    device const uint16_t * q2 = xb->qs + 4*ib32;
    const uint32_t aux32_g = q2[0] | (q2[1] << 16);
    const uint32_t aux32_s = q2[2] | (q2[3] << 16);
    thread const uint8_t * aux8 = (thread const uint8_t *)&aux32_g;
    const float dl = d * (0.5f + (aux32_s >> 28)) * 0.25f;
    constant uint8_t * grid = (constant uint8_t *)(iq2xxs_grid + aux8[2*il+0]);
    uint8_t signs = ksigns_iq2xs[(aux32_s >> 14*il) & 127];
    for (int i = 0; i < 8; ++i) {
        reg[i/4][i%4] = dl * grid[i] * (signs & kmask_iq2xs[i] ? -1.f : 1.f);
    }
    grid = (constant uint8_t *)(iq2xxs_grid + aux8[2*il+1]);
    signs = ksigns_iq2xs[(aux32_s >> (14*il+7)) & 127];
    for (int i = 0; i < 8; ++i) {
        reg[2+i/4][i%4] = dl * grid[i] * (signs & kmask_iq2xs[i] ? -1.f : 1.f);
    }
}

template <typename type4x4>
void dequantize_iq2_xs(device const block_iq2_xs * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    device const uint16_t * q2 = xb->qs + 4*ib32;
    const float dl = d * (0.5f + ((xb->scales[ib32] >> 4*il) & 0xf)) * 0.25f;
    constant uint8_t * grid = (constant uint8_t *)(iq2xs_grid + (q2[2*il+0] & 511));
    uint8_t signs = ksigns_iq2xs[q2[2*il+0] >> 9];
    for (int i = 0; i < 8; ++i) {
        reg[i/4][i%4] = dl * grid[i] * (signs & kmask_iq2xs[i] ? -1.f : 1.f);
    }
    grid = (constant uint8_t *)(iq2xs_grid + (q2[2*il+1] & 511));
    signs = ksigns_iq2xs[q2[2*il+1] >> 9];
    for (int i = 0; i < 8; ++i) {
        reg[2+i/4][i%4] = dl * grid[i] * (signs & kmask_iq2xs[i] ? -1.f : 1.f);
    }
}

template <typename type4x4>
void dequantize_iq3_xxs(device const block_iq3_xxs * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    device const uint8_t * q3 = xb->qs + 8*ib32;
    device const uint16_t * gas = (device const uint16_t *)(xb->qs + QK_K/4) + 2*ib32;
    const uint32_t aux32 = gas[0] | (gas[1] << 16);
    const float dl = d * (0.5f + (aux32 >> 28)) * 0.5f;
    constant uint8_t * grid1 = (constant uint8_t *)(iq3xxs_grid + q3[4*il+0]);
    constant uint8_t * grid2 = (constant uint8_t *)(iq3xxs_grid + q3[4*il+1]);
    uint8_t signs = ksigns_iq2xs[(aux32 >> 14*il) & 127];
    for (int i = 0; i < 4; ++i) {
        reg[0][i] = dl * grid1[i] * (signs & kmask_iq2xs[i+0] ? -1.f : 1.f);
        reg[1][i] = dl * grid2[i] * (signs & kmask_iq2xs[i+4] ? -1.f : 1.f);
    }
    grid1 = (constant uint8_t *)(iq3xxs_grid + q3[4*il+2]);
    grid2 = (constant uint8_t *)(iq3xxs_grid + q3[4*il+3]);
    signs = ksigns_iq2xs[(aux32 >> (14*il+7)) & 127];
    for (int i = 0; i < 4; ++i) {
        reg[2][i] = dl * grid1[i] * (signs & kmask_iq2xs[i+0] ? -1.f : 1.f);
        reg[3][i] = dl * grid2[i] * (signs & kmask_iq2xs[i+4] ? -1.f : 1.f);
    }
}

template <typename type4x4>
void dequantize_iq3_s(device const block_iq3_s * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    device const uint8_t * qs = xb->qs + 8*ib32;
    device const uint8_t * signs = xb->signs + 4*ib32 + 2*il;
    const uint8_t qh = xb->qh[ib32] >> 4*il;
    const float dl = d * (1 + 2*((xb->scales[ib32/2] >> 4*(ib32%2)) & 0xf));
    constant uint8_t * grid1 = (constant uint8_t *)(iq3s_grid + (qs[4*il+0] | ((qh << 8) & 256)));
    constant uint8_t * grid2 = (constant uint8_t *)(iq3s_grid + (qs[4*il+1] | ((qh << 7) & 256)));
    for (int i = 0; i < 4; ++i) {
        reg[0][i] = dl * grid1[i] * select(1, -1, signs[0] & kmask_iq2xs[i+0]);
        reg[1][i] = dl * grid2[i] * select(1, -1, signs[0] & kmask_iq2xs[i+4]);
    }
    grid1 = (constant uint8_t *)(iq3s_grid + (qs[4*il+2] | ((qh << 6) & 256)));
    grid2 = (constant uint8_t *)(iq3s_grid + (qs[4*il+3] | ((qh << 5) & 256)));
    for (int i = 0; i < 4; ++i) {
        reg[2][i] = dl * grid1[i] * select(1, -1, signs[1] & kmask_iq2xs[i+0]);
        reg[3][i] = dl * grid2[i] * select(1, -1, signs[1] & kmask_iq2xs[i+4]);
    }
}

template <typename type4x4>
void dequantize_iq2_s(device const block_iq2_s * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    device const uint8_t * qs = xb->qs + 4*ib32 + 2*il;
    device const uint8_t * signs = qs + QK_K/8;
    const uint8_t qh = xb->qh[ib32] >> 4*il;
    const float dl = d * (0.5f + ((xb->scales[ib32] >> 4*il) & 0xf)) * 0.25f;
    constant uint8_t * grid1 = (constant uint8_t *)(iq2s_grid + (qs[0] | ((qh << 8) & 0x300)));
    constant uint8_t * grid2 = (constant uint8_t *)(iq2s_grid + (qs[1] | ((qh << 6) & 0x300)));
    for (int i = 0; i < 8; ++i) {
        reg[i/4+0][i%4] = dl * grid1[i] * select(1, -1, signs[0] & kmask_iq2xs[i]);
        reg[i/4+2][i%4] = dl * grid2[i] * select(1, -1, signs[1] & kmask_iq2xs[i]);
    }
}

template <typename type4x4>
void dequantize_iq1_s(device const block_iq1_s * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const int ib32 = il/2;
    il = il%2;
    const float d = xb->d;
    device const uint8_t  * qs = xb->qs + 4*ib32 + 2*il;
    device const uint16_t * qh = xb->qh;
    const float dl = d * (2*((qh[ib32] >> 12) & 7) + 1);
    const float ml = dl * (qh[ib32] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA);
    const uint16_t h = qh[ib32] >> 6*il;
    constant uint8_t * grid1 = (constant uint8_t *)(iq1s_grid_gpu + (qs[0] | ((h << 8) & 0x700)));
    constant uint8_t * grid2 = (constant uint8_t *)(iq1s_grid_gpu + (qs[1] | ((h << 5) & 0x700)));
    for (int i = 0; i < 4; ++i) {
        reg[0][i] = dl * (grid1[i] & 0xf) + ml;
        reg[1][i] = dl * (grid1[i] >>  4) + ml;
        reg[2][i] = dl * (grid2[i] & 0xf) + ml;
        reg[3][i] = dl * (grid2[i] >>  4) + ml;
    }
}

template <typename type4x4>
void dequantize_iq1_m(device const block_iq1_m * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const int ib32 = il/2;
    il = il%2;
    device const uint16_t * sc = (device const uint16_t *)xb->scales;

    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const float d = scale.f16;

    device const uint8_t * qs = xb->qs + 4*ib32 + 2*il;
    device const uint8_t * qh = xb->qh + 2*ib32 + il;

    const float dl  = d * (2*((sc[ib32/2] >> (6*(ib32%2)+3*il)) & 7) + 1);
    const float ml1 = dl * (qh[0] & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);
    const float ml2 = dl * (qh[0] & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);
    constant uint8_t * grid1 = (constant uint8_t *)(iq1s_grid_gpu + (qs[0] | ((qh[0] << 8) & 0x700)));
    constant uint8_t * grid2 = (constant uint8_t *)(iq1s_grid_gpu + (qs[1] | ((qh[0] << 4) & 0x700)));
    for (int i = 0; i < 4; ++i) {
        reg[0][i] = dl * (grid1[i] & 0xf) + ml1;
        reg[1][i] = dl * (grid1[i] >>  4) + ml1;
        reg[2][i] = dl * (grid2[i] & 0xf) + ml2;
        reg[3][i] = dl * (grid2[i] >>  4) + ml2;
    }
}

template <typename type4x4>
void dequantize_iq4_nl(device const block_iq4_nl * xb, short il, thread type4x4 & reg) {
    device const uint16_t * q4 = (device const uint16_t *)xb->qs;
    const float d = xb->d;
    uint32_t aux32;
    thread const uint8_t * q8 = (thread const uint8_t *)&aux32;
    for (int i = 0; i < 4; ++i) {
        aux32 = ((q4[2*i] | (q4[2*i+1] << 16)) >> 4*il) & 0x0f0f0f0f;
        reg[i][0] = d * kvalues_iq4nl_f[q8[0]];
        reg[i][1] = d * kvalues_iq4nl_f[q8[1]];
        reg[i][2] = d * kvalues_iq4nl_f[q8[2]];
        reg[i][3] = d * kvalues_iq4nl_f[q8[3]];
    }
}

template <typename type4>
void dequantize_iq4_nl_t4(device const block_iq4_nl * xb, short il, thread type4 & reg) {
    device const uint16_t * q4 = (device const uint16_t *)xb->qs;
    const float d = xb->d;
    uint32_t aux32;
    thread const uint8_t * q8 = (thread const uint8_t *)&aux32;
    aux32 = ((q4[2*(il%4)] | (q4[2*(il%4)+1] << 16)) >> 4*(il/4)) & 0x0f0f0f0f;
    reg[0] = d * kvalues_iq4nl_f[q8[0]];
    reg[1] = d * kvalues_iq4nl_f[q8[1]];
    reg[2] = d * kvalues_iq4nl_f[q8[2]];
    reg[3] = d * kvalues_iq4nl_f[q8[3]];
}

template <typename type4x4>
void dequantize_iq4_xs(device const block_iq4_xs * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    device const uint32_t * q4 = (device const uint32_t *)xb->qs + 4*ib32;
    const int ls = ((xb->scales_l[ib32/2] >> 4*(ib32%2)) & 0xf) | (((xb->scales_h >> 2*ib32) & 3) << 4);
    const float d = (float)xb->d * (ls - 32);
    uint32_t aux32;
    thread const uint8_t * q8 = (thread const uint8_t *)&aux32;
    for (int i = 0; i < 4; ++i) {
        aux32 = (q4[i] >> 4*il) & 0x0f0f0f0f;
        reg[i][0] = d * kvalues_iq4nl_f[q8[0]];
        reg[i][1] = d * kvalues_iq4nl_f[q8[1]];
        reg[i][2] = d * kvalues_iq4nl_f[q8[2]];
        reg[i][3] = d * kvalues_iq4nl_f[q8[3]];
    }
}

enum ggml_sort_order {
    GGML_SORT_ORDER_ASC,
    GGML_SORT_ORDER_DESC,
};

constant float GELU_COEF_A     = 0.044715f;
constant float GELU_QUICK_COEF = -1.702f;
constant float SQRT_2_OVER_PI  = 0.79788456080286535587989211986876f;
constant float SQRT_2_INV      = 0.70710678118654752440084436210484f;

// based on Abramowitz and Stegun formula 7.1.26 or similar Hastings' approximation
// ref: https://www.johndcook.com/blog/python_erf/
constant float p_erf  = 0.3275911f;
constant float a1_erf = 0.254829592f;
constant float a2_erf = -0.284496736f;
constant float a3_erf = 1.421413741f;
constant float a4_erf = -1.453152027f;
constant float a5_erf = 1.061405429f;

template<typename T>
inline T erf_approx(T x) {
    T sign_x = sign(x);
    x = fabs(x);
    T t = 1.0f / (1.0f + p_erf * x);
    T y = 1.0f - (((((a5_erf * t + a4_erf) * t) + a3_erf) * t + a2_erf) * t + a1_erf) * t * exp(-x * x);
    return sign_x * y;
}

template<typename T> T elu_approx(T x);

template<> inline float elu_approx<float>(float x) {
    return (x > 0.f) ? x : (exp(x) - 1);
}

template<> inline float4 elu_approx<float4>(float4 x) {
    float4 res;

    res[0] = (x[0] > 0.0f) ? x[0] : (exp(x[0]) - 1.0f);
    res[1] = (x[1] > 0.0f) ? x[1] : (exp(x[1]) - 1.0f);
    res[2] = (x[2] > 0.0f) ? x[2] : (exp(x[2]) - 1.0f);
    res[3] = (x[3] > 0.0f) ? x[3] : (exp(x[3]) - 1.0f);

    return res;
}

constant short FC_unary_op [[function_constant(FC_UNARY + 0)]];
constant bool  FC_unary_cnt[[function_constant(FC_UNARY + 1)]];

template <typename T0, typename T, typename TC>
kernel void kernel_unary_impl(
        constant ggml_metal_kargs_unary & args,
        device const char * src0,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
#define FC_OP  FC_unary_op
#define FC_CNT FC_unary_cnt

    device const T0 * src0_ptr;
    device       T  * dst_ptr;

    int i0;

    if (FC_CNT) {
        i0 = tgpig.x;

        src0_ptr = (device const T0 *) (src0);
        dst_ptr  = (device       T  *) (dst);
    } else {
        const int i03 = tgpig.z;
        const int i02 = tgpig.y;
        const int k0  = tgpig.x/args.ne01;
        const int i01 = tgpig.x - k0*args.ne01;

        i0 = k0*ntg.x + tpitg.x;

        src0_ptr = (device const T0 *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
        dst_ptr  = (device       T  *) (dst  + i03*args.nb3  + i02*args.nb2  + i01*args.nb1 );
    }

    {
        //threadgroup_barrier(mem_flags::mem_none);

        if (!FC_CNT) {
            if (i0 >= args.ne0) {
                return;
            }
        }

        const TC x = (TC) src0_ptr[i0];

        if (FC_OP == OP_UNARY_NUM_SCALE) {
            dst_ptr[i0] = (T) (args.scale * x + args.bias);
        }

        if (FC_OP == OP_UNARY_NUM_FILL) {
            dst_ptr[i0] = (T) args.val;
        }

        if (FC_OP == OP_UNARY_NUM_CLAMP) {
            dst_ptr[i0] = (T) clamp(x, args.min, args.max);
        }

        if (FC_OP == OP_UNARY_NUM_SQR) {
            dst_ptr[i0] = (T) (x * x);
        }

        if (FC_OP == OP_UNARY_NUM_SQRT) {
            dst_ptr[i0] = (T) sqrt(x);
        }

        if (FC_OP == OP_UNARY_NUM_SIN) {
            dst_ptr[i0] = (T) sin(x);
        }

        if (FC_OP == OP_UNARY_NUM_COS) {
            dst_ptr[i0] = (T) cos(x);
        }

        if (FC_OP == OP_UNARY_NUM_LOG) {
            dst_ptr[i0] = (T) log(x);
        }

        if (FC_OP == OP_UNARY_NUM_LEAKY_RELU) {
            dst_ptr[i0] = (T) (TC(x > 0)*x + TC(x <= 0)*(x * args.slope));
        }

        if (FC_OP == OP_UNARY_NUM_TANH) {
            dst_ptr[i0] = (T) precise::tanh(x);
        }

        if (FC_OP == OP_UNARY_NUM_RELU) {
            dst_ptr[i0] = (T) fmax(0, x);
        }

        if (FC_OP == OP_UNARY_NUM_SIGMOID) {
            dst_ptr[i0] = (T) (1 / (1 + exp(-x)));
        }

        if (FC_OP == OP_UNARY_NUM_GELU) {
            dst_ptr[i0] = (T) (0.5*x*(1 + precise::tanh(SQRT_2_OVER_PI*x*(1 + GELU_COEF_A*x*x))));
        }

        if (FC_OP == OP_UNARY_NUM_GELU_ERF) {
            dst_ptr[i0] = (T) (0.5*x*(1 + erf_approx(SQRT_2_INV*x)));
        }

        if (FC_OP == OP_UNARY_NUM_GELU_QUICK) {
            dst_ptr[i0] = (T) (x * (1/(1 + exp(GELU_QUICK_COEF*x))));
        }

        if (FC_OP == OP_UNARY_NUM_SILU) {
            dst_ptr[i0] = (T) (x / (1 + exp(-x)));
        }

        if (FC_OP == OP_UNARY_NUM_ELU) {
            dst_ptr[i0] = (T) elu_approx(x);
        }

        if (FC_OP == OP_UNARY_NUM_NEG) {
            dst_ptr[i0] = (T) -x;
        }

        if (FC_OP == OP_UNARY_NUM_ABS) {
            dst_ptr[i0] = (T) fabs(x);
        }

        if (FC_OP == OP_UNARY_NUM_SGN) {
            dst_ptr[i0] = T(x > 0) - T(x < 0);
        }

        if (FC_OP == OP_UNARY_NUM_STEP) {
            dst_ptr[i0] = T(x > 0);
        }

        if (FC_OP == OP_UNARY_NUM_HARDSWISH) {
            dst_ptr[i0] = (T) (x * fmax(0, fmin(1, x/6 + 0.5)));
        }

        if (FC_OP == OP_UNARY_NUM_HARDSIGMOID) {
            dst_ptr[i0] = (T) fmax(0, fmin(1, x/6 + 0.5));
        }

        if (FC_OP == OP_UNARY_NUM_EXP) {
            dst_ptr[i0] = (T) exp(x);
        }

        if (FC_OP == OP_UNARY_NUM_SOFTPLUS) {
            dst_ptr[i0] = (T) select(log(1 + exp(x)), x, x > 20);
        }

        if (FC_OP == OP_UNARY_NUM_EXPM1) {
            // TODO: precise implementation
            dst_ptr[i0] = (T) (exp(x) - 1);
        }
    }

#undef FC_OP
#undef FC_CNT
}

typedef decltype(kernel_unary_impl<float, float, float>) kernel_unary_t;

template [[host_name("kernel_unary_f32_f32")]]   kernel kernel_unary_t kernel_unary_impl<float,  float,  float>;
template [[host_name("kernel_unary_f32_f32_4")]] kernel kernel_unary_t kernel_unary_impl<float4, float4, float4>;
template [[host_name("kernel_unary_f16_f16")]]   kernel kernel_unary_t kernel_unary_impl<half,   half,   float>;
template [[host_name("kernel_unary_f16_f16_4")]] kernel kernel_unary_t kernel_unary_impl<half4,  half4,  float4>;

// OP: 0 - add, 1 - sub, 2 - mul, 3 - div
constant short FC_bin_op [[function_constant(FC_BIN + 0)]];
constant short FC_bin_f  [[function_constant(FC_BIN + 1)]];
constant bool  FC_bin_rb [[function_constant(FC_BIN + 2)]];

template <typename T0, typename T1, typename T>
kernel void kernel_bin_fuse_impl(
        constant ggml_metal_kargs_bin & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
#define FC_OP FC_bin_op
#define FC_F  FC_bin_f
#define FC_RB FC_bin_rb

    if (FC_RB) {
        // row broadcast
        const uint i0 = tgpig.x;
        const uint i1 = i0%args.ne10;

        device const T0 * src0_row = (device const T0 *) (src0);
        device       T  * dst_row  = (device       T  *) (dst);

        if (FC_F == 1) {
            device const T1 * src1_row = (device const T1 *) (src1 + args.o1[0]);

            if (FC_OP == 0) {
                dst_row[i0] = src0_row[i0] + src1_row[i1];
            }

            if (FC_OP == 1) {
                dst_row[i0] = src0_row[i0] - src1_row[i1];
            }

            if (FC_OP == 2) {
                dst_row[i0] = src0_row[i0] * src1_row[i1];
            }

            if (FC_OP == 3) {
                dst_row[i0] = src0_row[i0] / src1_row[i1];
            }
        } else {
            T0 res = src0_row[i0];

            if (FC_OP == 0) {
                FOR_UNROLL (short j = 0; j < FC_F; ++j) {
                    res += ((device const T1 *) (src1 + args.o1[j]))[i1];
                }
            }

            if (FC_OP == 1) {
                FOR_UNROLL (short j = 0; j < FC_F; ++j) {
                    res -= ((device const T1 *) (src1 + args.o1[j]))[i1];
                }
            }

            if (FC_OP == 2) {
                FOR_UNROLL (short j = 0; j < FC_F; ++j) {
                    res *= ((device const T1 *) (src1 + args.o1[j]))[i1];
                }
            }

            if (FC_OP == 3) {
                FOR_UNROLL (short j = 0; j < FC_F; ++j) {
                    res /= ((device const T1 *) (src1 + args.o1[j]))[i1];
                }
            }

            dst_row[i0] = res;
        }
    } else {
        const int i03 = tgpig.z;
        const int i02 = tgpig.y;
        const int i01 = tgpig.x;

        if (i01 >= args.ne01) {
            return;
        }

        const int i13 = i03%args.ne13;
        const int i12 = i02%args.ne12;
        const int i11 = i01%args.ne11;

        device const T0 * src0_ptr = (device const T0 *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01 + args.offs);
        device       T  * dst_ptr  = (device       T  *) (dst  + i03*args.nb3  + i02*args.nb2  + i01*args.nb1  + args.offs);

        if (FC_F == 1) {
            device const T1 * src1_ptr = (device const T1 *) (src1 + args.o1[0] + i13*args.nb13 + i12*args.nb12 + i11*args.nb11);

            for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
                const int i10 = i0%args.ne10;

                if (FC_OP == 0) {
                    dst_ptr[i0] = src0_ptr[i0] + src1_ptr[i10];
                }

                if (FC_OP == 1) {
                    dst_ptr[i0] = src0_ptr[i0] - src1_ptr[i10];
                }

                if (FC_OP == 2) {
                    dst_ptr[i0] = src0_ptr[i0] * src1_ptr[i10];
                }

                if (FC_OP == 3) {
                    dst_ptr[i0] = src0_ptr[i0] / src1_ptr[i10];
                }
            }
        } else {
            device const T1 * src1_ptr[8];
            FOR_UNROLL (short j = 0; j < FC_F; ++j) {
                src1_ptr[j] = (device const T1 *) (src1 + args.o1[j] + i13*args.nb13 + i12*args.nb12 + i11*args.nb11);
            }

            for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
                const int i10 = i0%args.ne10;

                T res = src0_ptr[i0];

                if (FC_OP == 0) {
                    FOR_UNROLL (short j = 0; j < FC_F; ++j) {
                        res += src1_ptr[j][i10];
                    }
                }

                if (FC_OP == 1) {
                    FOR_UNROLL (short j = 0; j < FC_F; ++j) {
                        res -= src1_ptr[j][i10];
                    }
                }

                if (FC_OP == 2) {
                    FOR_UNROLL (short j = 0; j < FC_F; ++j) {
                        res *= src1_ptr[j][i10];
                    }
                }

                if (FC_OP == 3) {
                    FOR_UNROLL (short j = 0; j < FC_F; ++j) {
                        res /= src1_ptr[j][i10];
                    }
                }

                dst_ptr[i0] = res;
            }
        }
    }

#undef FC_OP
#undef FC_F
#undef FC_RB
}

typedef decltype(kernel_bin_fuse_impl<float, float, float>) kernel_bin_fuse_t;

template [[host_name("kernel_bin_fuse_f32_f32_f32")]]   kernel kernel_bin_fuse_t kernel_bin_fuse_impl<float,  float,  float>;
template [[host_name("kernel_bin_fuse_f32_f32_f32_4")]] kernel kernel_bin_fuse_t kernel_bin_fuse_impl<float4, float4, float4>;

kernel void kernel_add_id(
        constant ggml_metal_kargs_add_id & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i1 = tgpig.x;
    const int i2 = tgpig.y;

    const int i11 = *((device const int32_t *) (src2 + i1*sizeof(int32_t) + i2*args.nb21));

    const size_t nb1 = args.ne0 * sizeof(float);
    const size_t nb2 = args.ne1 * nb1;

    device       float * dst_row  = (device       float *)((device char *)dst  +  i1*nb1       + i2*nb2);
    device const float * src0_row = (device const float *)((device char *)src0 +  i1*args.nb01 + i2*args.nb02);
    device const float * src1_row = (device const float *)((device char *)src1 + i11*args.nb11);

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        dst_row[i0] = src0_row[i0] + src1_row[i0];
    }
}

template<typename T>
kernel void kernel_repeat(
        constant ggml_metal_kargs_repeat & args,
        device const char * src0,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i3 = tgpig.z;
    const int i2 = tgpig.y;
    const int i1 = tgpig.x;

    const int i03 = i3%args.ne03;
    const int i02 = i2%args.ne02;
    const int i01 = i1%args.ne01;

    device const char * src0_ptr = src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01;
    device       char * dst_ptr  = dst  +  i3*args.nb3  +  i2*args.nb2  +  i1*args.nb1;

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        const int i00 = i0%args.ne00;
        *((device T *)(dst_ptr + i0*args.nb0)) = *((device T *)(src0_ptr + i00*args.nb00));
    }
}

typedef decltype(kernel_repeat<float>) kernel_repeat_t;

template [[host_name("kernel_repeat_f32")]] kernel kernel_repeat_t kernel_repeat<float>;
template [[host_name("kernel_repeat_f16")]] kernel kernel_repeat_t kernel_repeat<half>;
template [[host_name("kernel_repeat_i32")]] kernel kernel_repeat_t kernel_repeat<int>;
template [[host_name("kernel_repeat_i16")]] kernel kernel_repeat_t kernel_repeat<short>;

kernel void kernel_reglu_f32(
        constant ggml_metal_kargs_glu & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint tgpig[[threadgroup_position_in_grid]],
        uint tpitg[[thread_position_in_threadgroup]],
        uint   ntg[[threads_per_threadgroup]]) {
    device const float * src0_row = (device const float *) ((device const char *) src0 + tgpig*args.nb01) + args.i00;
    device const float * src1_row = (device const float *) ((device const char *) src1 + tgpig*args.nb11) + args.i10;
    device       float * dst_row  = (device       float *) ((device       char *) dst  + tgpig*args.nb1);

    for (int i0 = tpitg; i0 < args.ne0; i0 += ntg) {
        const float x0 = src0_row[i0];
        const float x1 = src1_row[i0];

        dst_row[i0] = x0*x1*(x0 > 0.0f);
    }
}

kernel void kernel_geglu_f32(
        constant ggml_metal_kargs_glu & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint tgpig[[threadgroup_position_in_grid]],
        uint tpitg[[thread_position_in_threadgroup]],
        uint   ntg[[threads_per_threadgroup]]) {
    device const float * src0_row = (device const float *) ((device const char *) src0 + tgpig*args.nb01) + args.i00;
    device const float * src1_row = (device const float *) ((device const char *) src1 + tgpig*args.nb11) + args.i10;
    device       float * dst_row  = (device       float *) ((device       char *) dst  + tgpig*args.nb1);

    for (int i0 = tpitg; i0 < args.ne0; i0 += ntg) {
        const float x0 = src0_row[i0];
        const float x1 = src1_row[i0];

        const float gelu = 0.5f*x0*(1.0f + precise::tanh(SQRT_2_OVER_PI*x0*(1.0f + GELU_COEF_A*x0*x0)));

        dst_row[i0] = gelu*x1;
    }
}

kernel void kernel_swiglu_f32(
        constant ggml_metal_kargs_glu & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint tgpig[[threadgroup_position_in_grid]],
        uint tpitg[[thread_position_in_threadgroup]],
        uint   ntg[[threads_per_threadgroup]]) {
    device const float * src0_row = (device const float *) ((device const char *) src0 + tgpig*args.nb01) + args.i00;
    device const float * src1_row = (device const float *) ((device const char *) src1 + tgpig*args.nb11) + args.i10;
    device       float * dst_row  = (device       float *) ((device       char *) dst  + tgpig*args.nb1);

    for (int i0 = tpitg; i0 < args.ne0; i0 += ntg) {
        const float x0 = src0_row[i0];
        const float x1 = src1_row[i0];

        const float silu = x0 / (1.0f + exp(-x0));

        dst_row[i0] = silu*x1;
    }
}

kernel void kernel_swiglu_oai_f32(
        constant ggml_metal_kargs_glu & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint tgpig[[threadgroup_position_in_grid]],
        uint tpitg[[thread_position_in_threadgroup]],
        uint   ntg[[threads_per_threadgroup]]) {
    device const float * src0_row = (device const float *) ((device const char *) src0 + tgpig*args.nb01) + args.i00;
    device const float * src1_row = (device const float *) ((device const char *) src1 + tgpig*args.nb11) + args.i10;
    device       float * dst_row  = (device       float *) ((device       char *) dst  + tgpig*args.nb1);

    for (int i0 = tpitg; i0 < args.ne0; i0 += ntg) {
        float x0 = src0_row[i0];
        float x1 = src1_row[i0];

        x0 = min(x0, args.limit);
        x1 = max(min(x1, args.limit), -args.limit);

        float out_glu = x0 / (1.0f + exp(-x0 * args.alpha));
        out_glu = out_glu * (1.0f + x1);

        dst_row[i0] = out_glu;
    }
}

kernel void kernel_swiglu_limit_f32(
        constant ggml_metal_kargs_glu & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint tgpig[[threadgroup_position_in_grid]],
        uint tpitg[[thread_position_in_threadgroup]],
        uint   ntg[[threads_per_threadgroup]]) {
    device const float * src0_row = (device const float *) ((device const char *) src0 + tgpig*args.nb01) + args.i00;
    device const float * src1_row = (device const float *) ((device const char *) src1 + tgpig*args.nb11) + args.i10;
    device       float * dst_row  = (device       float *) ((device       char *) dst  + tgpig*args.nb1);

    for (int i0 = tpitg; i0 < args.ne0; i0 += ntg) {
        float x0 = min(src0_row[i0], args.limit);
        float x1 = clamp(src1_row[i0], -args.limit, args.limit);
        dst_row[i0] = (x0 / (1.0f + exp(-x0))) * x1;
    }
}

kernel void kernel_geglu_erf_f32(
        constant ggml_metal_kargs_glu & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint tgpig[[threadgroup_position_in_grid]],
        uint tpitg[[thread_position_in_threadgroup]],
        uint   ntg[[threads_per_threadgroup]]) {
    device const float * src0_row = (device const float *) ((device const char *) src0 + tgpig*args.nb01) + args.i00;
    device const float * src1_row = (device const float *) ((device const char *) src1 + tgpig*args.nb11) + args.i10;
    device       float * dst_row  = (device       float *) ((device       char *) dst  + tgpig*args.nb1);

    for (int i0 = tpitg; i0 < args.ne0; i0 += ntg) {
        const float x0 = src0_row[i0];
        const float x1 = src1_row[i0];

        const float gelu_erf = 0.5f*x0*(1.0f+erf_approx<float>(x0*SQRT_2_INV));

        dst_row[i0] = gelu_erf*x1;
    }
}

kernel void kernel_geglu_quick_f32(
        constant ggml_metal_kargs_glu & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint tgpig[[threadgroup_position_in_grid]],
        uint tpitg[[thread_position_in_threadgroup]],
        uint   ntg[[threads_per_threadgroup]]) {
    device const float * src0_row = (device const float *) ((device const char *) src0 + tgpig*args.nb01) + args.i00;
    device const float * src1_row = (device const float *) ((device const char *) src1 + tgpig*args.nb11) + args.i10;
    device       float * dst_row  = (device       float *) ((device       char *) dst  + tgpig*args.nb1);

    for (int i0 = tpitg; i0 < args.ne0; i0 += ntg) {
        const float x0 = src0_row[i0];
        const float x1 = src1_row[i0];

        const float gelu_quick = x0*(1.0f/(1.0f+exp(GELU_QUICK_COEF*x0)));

        dst_row[i0] = gelu_quick*x1;
    }
}

kernel void kernel_op_sum_f32(
        constant ggml_metal_kargs_sum & args,
        device const float * src0,
        device       float * dst,
        threadgroup  float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {

    if (args.np == 0) {
        return;
    }

    // TODO: become function constant
    const uint nsg = (ntg.x + 31) / 32;

    float sumf = 0;

    for (uint64_t i0 = tpitg.x; i0 < args.np; i0 += ntg.x) {
        sumf += src0[i0];
    }

    sumf = simd_sum(sumf);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0;

    if (sgitg == 0) {
        float v = 0;

        if (tpitg.x < nsg) {
            v = shmem_f32[tpitg.x];
        }

        total = simd_sum(v);

        if (tpitg.x == 0) {
            dst[0] = total;
        }
    }
}

constant short FC_sum_rows_op [[function_constant(FC_SUM_ROWS + 0)]];

template <typename T0, typename T>
kernel void kernel_sum_rows_impl(
        constant ggml_metal_kargs_sum_rows & args,
        device const char * src0,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
#define FC_OP  FC_sum_rows_op

    const int i3 = tgpig.z;
    const int i2 = tgpig.y;
    const int i1 = tgpig.x;

    threadgroup T0 * shmem_t = (threadgroup T0 *) shmem;

    if (sgitg == 0) {
        shmem_t[tiisg] = 0.0f;
    }

    device const T0 * src_row = (device const T0 *) (src0 + i1*args.nb01 + i2*args.nb02 + i3*args.nb03);
    device       T  * dst_row = (device       T  *) (dst  + i1*args.nb1  + i2*args.nb2  + i3*args.nb3);

    T0 sumf = T0(0.0f);

    for (int64_t i0 = tpitg.x; i0 < args.ne00; i0 += ntg.x) {
        sumf += src_row[i0];
    }

    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_t[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_t[tiisg];
    sumf = simd_sum(sumf);

    if (tpitg.x == 0) {
        if (FC_OP == OP_SUM_ROWS_NUM_MEAN) {
            if (is_same<float4, T0>::value) {
                dst_row[0] = sum(sumf) / (4*args.ne00);
            } else {
                dst_row[0] = sum(sumf) / args.ne00;
            }
        } else {
            dst_row[0] = sum(sumf);
        }
    }

#undef FC_OP
}

typedef decltype(kernel_sum_rows_impl<float, float>) kernel_sum_rows_t;

template [[host_name("kernel_sum_rows_f32_f32")]]   kernel kernel_sum_rows_t kernel_sum_rows_impl<float,  float>;
template [[host_name("kernel_sum_rows_f32_f32_4")]] kernel kernel_sum_rows_t kernel_sum_rows_impl<float4, float>;

template<typename T>
kernel void kernel_cumsum_blk(
        constant ggml_metal_kargs_cumsum_blk & args,
        device const char * src0,
        device       char * tmp,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int ib = tgpig[0]/args.ne01;

    const int i00 = ib*ntg.x;
    const int i01 = tgpig[0]%args.ne01;
    const int i02 = tgpig[1];
    const int i03 = tgpig[2];

    device const float * src0_row = (device const float *) (src0 +
            args.nb01*i01 +
            args.nb02*i02 +
            args.nb03*i03);

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    float v = 0.0f;

    if (i00 + tpitg.x < args.ne00) {
        v = src0_row[i00 + tpitg.x];
    }

    float s = simd_prefix_inclusive_sum(v);

    if (tiisg == N_SIMDWIDTH - 1) {
        shmem_f32[sgitg] = s;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        shmem_f32[tiisg] = simd_prefix_exclusive_sum(shmem_f32[tiisg]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    s += shmem_f32[sgitg];

    device float * dst_row = (device float *) dst +
        args.ne00*i01 +
        args.ne00*args.ne01*i02 +
        args.ne00*args.ne01*args.ne02*i03;

    if (i00 + tpitg.x < args.ne00) {
        dst_row[i00 + tpitg.x] = s;
    }

    if (args.outb && tpitg.x == ntg.x - 1) {
        device float * tmp_row = (device float *) tmp +
            args.net0*i01 +
            args.net0*args.net1*i02 +
            args.net0*args.net1*args.net2*i03;

        tmp_row[ib] = s;
    }
}

typedef decltype(kernel_cumsum_blk<float>) kernel_cumsum_blk_t;

template [[host_name("kernel_cumsum_blk_f32")]] kernel kernel_cumsum_blk_t kernel_cumsum_blk<float>;

template<typename T>
kernel void kernel_cumsum_add(
        constant ggml_metal_kargs_cumsum_add & args,
        device const char * tmp,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int ib = tgpig[0]/args.ne01;

    if (ib == 0) {
        return;
    }

    const int i00 = ib*ntg.x;
    const int i01 = tgpig[0]%args.ne01;
    const int i02 = tgpig[1];
    const int i03 = tgpig[2];

    device const float * tmp_row = (device const float *) (tmp +
            args.nbt1*i01 +
            args.nbt2*i02 +
            args.nbt3*i03);

    device float * dst_row = (device float *) dst +
        args.ne00*i01 +
        args.ne00*args.ne01*i02 +
        args.ne00*args.ne01*args.ne02*i03;

    if (i00 + tpitg.x < args.ne00) {
        dst_row[i00 + tpitg.x] += tmp_row[ib - 1];
    }
}

typedef decltype(kernel_cumsum_add<float>) kernel_cumsum_add_t;

template [[host_name("kernel_cumsum_add_f32")]] kernel kernel_cumsum_add_t kernel_cumsum_add<float>;


template<uint32_t ttype>
bool _ggml_vec_tri_cmp(const int i, const int r);

template<>
bool _ggml_vec_tri_cmp</* GGML_TRI_TYPE_LOWER */ 3>(const int i, const int r) {
    return i < r;
}

template<>
bool _ggml_vec_tri_cmp</* GGML_TRI_TYPE_LOWER_DIAG */ 2>(const int i, const int r) {
    return i <= r;
}

template<>
bool _ggml_vec_tri_cmp</* GGML_TRI_TYPE_UPPER */ 1>(const int i, const int r) {
    return i > r;
}

template<>
bool _ggml_vec_tri_cmp</* GGML_TRI_TYPE_UPPER_DIAG */ 0>(const int i, const int r) {
    return i >= r;
}

template<typename T, int ttype>
kernel void kernel_tri(
        constant ggml_metal_kargs_tri & args,
        device const char * src0,
        device const char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i3 = tgpig.z;
    const int i2 = tgpig.y;
    const int i1 = tgpig.x;

    if (i3 >= args.ne03 || i2 >= args.ne02 || i1 >= args.ne01) {
        return;
    }

    device const T * src_row = (device const T *) ((device const char *) src0 + i1*args.nb01 + i2*args.nb02 + i3*args.nb03);
    device       T * dst_row = (device       T *) ((device       char *) dst  + i1*args.nb1  + i2*args.nb2  + i3*args.nb3);

    // Each thread is a single element of the row if ne00 < max threads per
    // threadgroup, so this will loop once for each index that this thread is
    // responsible for
    for (int64_t i0 = tpitg.x; i0 < args.ne00; i0 += ntg.x) {
        // Use the comparison as a mask for branchless
        dst_row[i0] = static_cast<T>(_ggml_vec_tri_cmp<ttype>(i0, i1)) * src_row[i0];
    }
}

typedef decltype(kernel_tri<float, 0>) kernel_tri_t;

template [[host_name("kernel_tri_f32_0")]] kernel kernel_tri_t kernel_tri<float, 0>;
template [[host_name("kernel_tri_f32_1")]] kernel kernel_tri_t kernel_tri<float, 1>;
template [[host_name("kernel_tri_f32_2")]] kernel kernel_tri_t kernel_tri<float, 2>;
template [[host_name("kernel_tri_f32_3")]] kernel kernel_tri_t kernel_tri<float, 3>;
template [[host_name("kernel_tri_f16_0")]] kernel kernel_tri_t kernel_tri<half, 0>;
template [[host_name("kernel_tri_f16_1")]] kernel kernel_tri_t kernel_tri<half, 1>;
template [[host_name("kernel_tri_f16_2")]] kernel kernel_tri_t kernel_tri<half, 2>;
template [[host_name("kernel_tri_f16_3")]] kernel kernel_tri_t kernel_tri<half, 3>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_tri_bf16_0")]] kernel kernel_tri_t kernel_tri<bfloat, 0>;
template [[host_name("kernel_tri_bf16_1")]] kernel kernel_tri_t kernel_tri<bfloat, 1>;
template [[host_name("kernel_tri_bf16_2")]] kernel kernel_tri_t kernel_tri<bfloat, 2>;
template [[host_name("kernel_tri_bf16_3")]] kernel kernel_tri_t kernel_tri<bfloat, 3>;
#endif

template<typename T>
kernel void kernel_soft_max(
        constant ggml_metal_kargs_soft_max & args,
        device const  char * src0,
        device const  char * src1,
        device const  char * src2,
        device        char * dst,
        threadgroup  float * buf [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint  sgitg[[simdgroup_index_in_threadgroup]],
        uint  tiisg[[thread_index_in_simdgroup]],
        uint3  tptg[[threads_per_threadgroup]]) {
    const int32_t i03 = tgpig.z;
    const int32_t i02 = tgpig.y;
    const int32_t i01 = tgpig.x;

    const int32_t i13 = i03%args.ne13;
    const int32_t i12 = i02%args.ne12;
    const int32_t i11 = i01;

    device const float * psrc0 =                (device const float *) (src0 + i01*args.nb01 + i02*args.nb02 + i03*args.nb03);
    device const     T * pmask = src1 != src0 ? (device const T *    ) (src1 + i11*args.nb11 + i12*args.nb12 + i13*args.nb13) : nullptr;
    device const float * psrc2 = src2 != src0 ? (device const float *) (src2)                                                 : nullptr;
    device       float * pdst  =                (device       float *) (dst  + i01*args.nb1  + i02*args.nb2  + i03*args.nb3);

    float slope = 1.0f;

    // ALiBi
    if (args.max_bias > 0.0f) {
        const int32_t h = i02;

        const float base = h < args.n_head_log2 ? args.m0 : args.m1;
        const int   exp  = h < args.n_head_log2 ? h + 1 : 2*(h - args.n_head_log2) + 1;

        slope = pow(base, exp);
    }

    // parallel max
    float lmax = psrc2 ? psrc2[i02] : -INFINITY;

    for (int i00 = tpitg.x; i00 < args.ne00; i00 += tptg.x) {
        lmax = MAX(lmax, psrc0[i00]*args.scale + (pmask ? slope*pmask[i00] : 0.0f));
    }

    // find the max value in the block
    float max_val = simd_max(lmax);
    if (tptg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            buf[tiisg] = -INFINITY;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            buf[sgitg] = max_val;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        max_val = buf[tiisg];
        max_val = simd_max(max_val);
    }

    // parallel sum
    float lsum = 0.0f;
    for (int i00 = tpitg.x; i00 < args.ne00; i00 += tptg.x) {
        const float exp_psrc0 = exp((psrc0[i00]*args.scale + (pmask ? slope*pmask[i00] : 0.0f)) - max_val);
        lsum += exp_psrc0;
        pdst[i00] = exp_psrc0;
    }

    // This barrier fixes a failing test
    // ref: https://github.com/ggml-org/ggml/pull/621#discussion_r1425156335
    threadgroup_barrier(mem_flags::mem_none);

    float sum = simd_sum(lsum);

    if (tptg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            buf[tiisg] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            buf[sgitg] = sum;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        sum = buf[tiisg];
        sum = simd_sum(sum);
    }

    if (psrc2) {
        sum += exp(psrc2[i02] - max_val);
    }

    const float inv_sum = 1.0f/sum;

    for (int i00 = tpitg.x; i00 < args.ne00; i00 += tptg.x) {
        pdst[i00] *= inv_sum;
    }
}

template<typename T>
kernel void kernel_soft_max_4(
        constant ggml_metal_kargs_soft_max & args,
        device const  char * src0,
        device const  char * src1,
        device const  char * src2,
        device        char * dst,
        threadgroup  float * buf [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint  sgitg[[simdgroup_index_in_threadgroup]],
        uint  tiisg[[thread_index_in_simdgroup]],
        uint3  tptg[[threads_per_threadgroup]]) {
    const int32_t i03 = tgpig.z;
    const int32_t i02 = tgpig.y;
    const int32_t i01 = tgpig.x;

    const int32_t i13 = i03%args.ne13;
    const int32_t i12 = i02%args.ne12;
    const int32_t i11 = i01;

    device const float4 * psrc4 =                (device const float4 *) (src0 + i01*args.nb01 + i02*args.nb02 + i03*args.nb03);
    device const      T * pmask = src1 != src0 ? (device const T *     ) (src1 + i11*args.nb11 + i12*args.nb12 + i13*args.nb13) : nullptr;
    device const float *  psrc2 = src2 != src0 ? (device const float * ) (src2)                                                 : nullptr;
    device       float4 * pdst4 =                (device       float4 *) (dst  + i01*args.nb1  + i02*args.nb2  + i03*args.nb3);

    float slope = 1.0f;

    if (args.max_bias > 0.0f) {
        const int32_t h = i02;

        const float base = h < args.n_head_log2 ? args.m0 : args.m1;
        const int   exp  = h < args.n_head_log2 ? h + 1 : 2*(h - args.n_head_log2) + 1;

        slope = pow(base, exp);
    }

    // parallel max
    float4 lmax4 = psrc2 ? psrc2[i02] : -INFINITY;

    for (int i00 = tpitg.x; i00 < args.ne00/4; i00 += tptg.x) {
        lmax4 = fmax(lmax4, psrc4[i00]*args.scale + (float4)((pmask ? slope*pmask[i00] : 0.0f)));
    }

    const float lmax = MAX(MAX(lmax4[0], lmax4[1]), MAX(lmax4[2], lmax4[3]));

    float max_val = simd_max(lmax);
    if (tptg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            buf[tiisg] = -INFINITY;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            buf[sgitg] = max_val;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        max_val = buf[tiisg];
        max_val = simd_max(max_val);
    }

    // parallel sum
    float4 lsum4 = 0.0f;
    for (int i00 = tpitg.x; i00 < args.ne00/4; i00 += tptg.x) {
        const float4 exp_psrc4 = exp((psrc4[i00]*args.scale + (float4)((pmask ? slope*pmask[i00] : 0.0f))) - max_val);
        lsum4 += exp_psrc4;
        pdst4[i00] = exp_psrc4;
    }

    const float lsum = lsum4[0] + lsum4[1] + lsum4[2] + lsum4[3];

    // This barrier fixes a failing test
    // ref: https://github.com/ggml-org/ggml/pull/621#discussion_r1425156335
    threadgroup_barrier(mem_flags::mem_none);

    float sum = simd_sum(lsum);

    if (tptg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            buf[tiisg] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            buf[sgitg] = sum;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        sum = buf[tiisg];
        sum = simd_sum(sum);
    }

    if (psrc2) {
        sum += exp(psrc2[i02] - max_val);
    }

    const float inv_sum = 1.0f/sum;

    for (int i00 = tpitg.x; i00 < args.ne00/4; i00 += tptg.x) {
        pdst4[i00] *= inv_sum;
    }
}

typedef decltype(kernel_soft_max<float>)    kernel_soft_max_t;
typedef decltype(kernel_soft_max_4<float4>) kernel_soft_max_4_t;

template [[host_name("kernel_soft_max_f16")]]   kernel kernel_soft_max_t   kernel_soft_max<half>;
template [[host_name("kernel_soft_max_f32")]]   kernel kernel_soft_max_t   kernel_soft_max<float>;
template [[host_name("kernel_soft_max_f16_4")]] kernel kernel_soft_max_4_t kernel_soft_max_4<half4>;
template [[host_name("kernel_soft_max_f32_4")]] kernel kernel_soft_max_4_t kernel_soft_max_4<float4>;

// ref: ggml.c:ggml_compute_forward_ssm_conv_f32
kernel void kernel_ssm_conv_f32_f32(
        constant ggml_metal_kargs_ssm_conv & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    const int64_t ir = tgpig.x;
    const int64_t i2 = tgpig.y;
    const int64_t i3 = tgpig.z;

    const int64_t nc  = args.ne10;
  //const int64_t ncs = args.ne00;
  //const int64_t nr  = args.ne01;
  //const int64_t n_t = args.ne1;
  //const int64_t n_s = args.ne2;

    device const float * s = (device const float *) ((device const char *) src0 + ir*args.nb01 + i2*args.nb00 + i3*args.nb02);
    device const float * c = (device const float *) ((device const char *) src1 + ir*args.nb11);
    device       float * x = (device       float *) ((device       char *) dst  + ir*args.nb0  + i2*args.nb1  + i3*args.nb2);

    float sumf = 0.0f;

    for (int64_t i0 = 0; i0 < nc; ++i0) {
        sumf += s[i0] * c[i0];
    }

    x[0] = args.apply_silu != 0 ? (sumf / (1.0f + exp(-sumf))) : sumf;
}

kernel void kernel_ssm_conv_f32_f32_4(
        constant ggml_metal_kargs_ssm_conv & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    const int64_t ir = tgpig.x;
    const int64_t i2 = tgpig.y;
    const int64_t i3 = tgpig.z;

    const int64_t nc  = args.ne10;
  //const int64_t ncs = args.ne00;
  //const int64_t nr  = args.ne01;
  //const int64_t n_t = args.ne1;
  //const int64_t n_s = args.ne2;

    device const float4 * s = (device const float4 *) ((device const char *) src0 + ir*args.nb01 + i2*args.nb00 + i3*args.nb02);
    device const float4 * c = (device const float4 *) ((device const char *) src1 + ir*args.nb11);
    device       float  * x = (device       float  *) ((device       char *) dst  + ir*args.nb0  + i2*args.nb1  + i3*args.nb2);

    float sumf = 0.0f;

    for (int64_t i0 = 0; i0 < nc/4; ++i0) {
        sumf += dot(s[i0], c[i0]);
    }

    x[0] = args.apply_silu != 0 ? (sumf / (1.0f + exp(-sumf))) : sumf;
}

constant short FC_ssm_conv_bs   [[function_constant(FC_SSM_CONV + 0)]];

// Batched version: each threadgroup processes multiple tokens for better efficiency
// Thread layout: each thread handles one token, threadgroup covers BATCH_SIZE tokens
kernel void kernel_ssm_conv_f32_f32_batched(
        constant ggml_metal_kargs_ssm_conv & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    // tgpig.x = row index (ir)
    // tgpig.y = batch of tokens (i2_base / BATCH_SIZE)
    // tgpig.z = sequence index (i3)
    // tpitg.x = thread within batch (0..BATCH_SIZE-1)
    const short BATCH_SIZE = FC_ssm_conv_bs;

    const int64_t ir      = tgpig.x;
    const int64_t i2_base = tgpig.y * BATCH_SIZE;
    const int64_t i3      = tgpig.z;
    const int64_t i2_off  = tpitg.x;
    const int64_t i2      = i2_base + i2_off;

    const int64_t nc  = args.ne10;  // conv kernel size (typically 4)
    const int64_t n_t = args.ne1;   // number of tokens

    // Bounds check for partial batches at the end
    if (i2 >= n_t) {
        return;
    }

    // Load conv weights (shared across all tokens for this row)
    device const float * c = (device const float *) ((device const char *) src1 + ir*args.nb11);

    // Load source for this specific token
    device const float * s = (device const float *) ((device const char *) src0 + ir*args.nb01 + i2*args.nb00 + i3*args.nb02);

    // Output location for this token
    device float * x = (device float *) ((device char *) dst + ir*args.nb0 + i2*args.nb1 + i3*args.nb2);

    float sumf = 0.0f;
    for (int64_t i0 = 0; i0 < nc; ++i0) {
        sumf += s[i0] * c[i0];
    }

    x[0] = args.apply_silu != 0 ? (sumf / (1.0f + exp(-sumf))) : sumf;
}

kernel void kernel_ssm_conv_f32_f32_batched_4(
        constant ggml_metal_kargs_ssm_conv & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    // tgpig.x = row index (ir)
    // tgpig.y = batch of tokens (i2_base / BATCH_SIZE)
    // tgpig.z = sequence index (i3)
    // tpitg.x = thread within batch (0..BATCH_SIZE-1)
    const short BATCH_SIZE = FC_ssm_conv_bs;

    const int64_t ir      = tgpig.x;
    const int64_t i2_base = tgpig.y * BATCH_SIZE;
    const int64_t i3      = tgpig.z;
    const int64_t i2_off  = tpitg.x;
    const int64_t i2      = i2_base + i2_off;

    const int64_t nc  = args.ne10;  // conv kernel size (typically 4)
    const int64_t n_t = args.ne1;   // number of tokens

    // Bounds check for partial batches at the end
    if (i2 >= n_t) {
        return;
    }

    // Load conv weights (shared across all tokens for this row)
    device const float4 * c = (device const float4 *) ((device const char *) src1 + ir*args.nb11);

    // Load source for this specific token
    device const float4 * s = (device const float4 *) ((device const char *) src0 + ir*args.nb01 + i2*args.nb00 + i3*args.nb02);

    // Output location for this token
    device float * x = (device float *) ((device char *) dst + ir*args.nb0 + i2*args.nb1 + i3*args.nb2);

    float sumf = 0.0f;
    for (int64_t i0 = 0; i0 < nc/4; ++i0) {
        sumf += dot(s[i0], c[i0]);
    }

    x[0] = args.apply_silu != 0 ? (sumf / (1.0f + exp(-sumf))) : sumf;
}

// ref: ggml.c:ggml_compute_forward_ssm_scan_f32, Mamba-2 part
// Optimized version: reduces redundant memory loads by having one thread load shared values
kernel void kernel_ssm_scan_f32(
        constant ggml_metal_kargs_ssm_scan & args,
        device const void * src0,
        device const void * src1,
        device const void * src2,
        device const void * src3,
        device const void * src4,
        device const void * src5,
        device const void * src6,
        device      float * dst,
        threadgroup float * shared [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgptg[[simdgroups_per_threadgroup]],
        uint3    tgpg[[threadgroups_per_grid]]) {
    constexpr short NW = N_SIMDWIDTH;

    // Shared memory layout:
    // [0..sgptg*NW-1]: partial sums for reduction (existing)
    // [sgptg*NW..sgptg*NW+sgptg-1]: pre-computed x_dt values for each token in batch
    // [sgptg*NW+sgptg..sgptg*NW+2*sgptg-1]: pre-computed dA values for each token in batch
    threadgroup float * shared_sums = shared;
    threadgroup float * shared_x_dt = shared + sgptg * NW;
    threadgroup float * shared_dA   = shared + sgptg * NW + sgptg;

    shared_sums[tpitg.x] = 0.0f;

    const int32_t i0 = tpitg.x;
    const int32_t i1 = tgpig.x;
    const int32_t ir = tgpig.y; // current head
    const int32_t i3 = tgpig.z; // current seq

    const int32_t nc  = args.d_state;
    const int32_t nr  = args.d_inner;
    const int32_t nh  = args.n_head;
    const int32_t ng  = args.n_group;
    const int32_t n_t = args.n_seq_tokens;

    const int32_t s_off = args.s_off;

    device const int32_t * ids = (device const int32_t *) src6;

    device const float * s0_buff = (device const float *) ((device const char *) src0 + ir*args.nb02 + ids[i3]*args.nb03);
    device       float * s_buff  = (device       float *) ((device       char *) dst  + ir*args.nb02 +      i3*args.nb03 + s_off);

    const int32_t i = i0 + i1*nc;
    const int32_t g = ir / (nh / ng); // repeat_interleave

    float s0 = s0_buff[i];
    float s  = 0.0f;

    device const float * A = (device const float *) ((device const char *) src3 + ir*args.nb31); // {ne30, nh}

    const float A0 = A[i0%args.ne30];

    device const float * x  = (device const float *)((device const char *) src1 + i1*args.nb10  + ir*args.nb11 + i3*args.nb13); // {dim, nh, nt, ns}
    device const float * dt = (device const float *)((device const char *) src2 + ir*args.nb20  + i3*args.nb22);                // {nh, nt, ns}
    device const float * B  = (device const float *)((device const char *) src4 +  g*args.nb41  + i3*args.nb43);                // {d_state, ng, nt, ns}
    device const float * C  = (device const float *)((device const char *) src5 +  g*args.nb51  + i3*args.nb53);                // {d_state, ng, nt, ns}

    device float * y = dst + (i1 + ir*(nr) + i3*(n_t*nh*nr)); // {dim, nh, nt, ns}

    for (int i2 = 0; i2 < n_t; i2 += sgptg) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pre-compute x_dt and dA for this batch of tokens
        // Only first sgptg threads do the loads and expensive math
        if (i0 < sgptg && i2 + i0 < n_t) {
            // ns12 and ns21 are element strides (nb12/nb10, nb21/nb20)
            device const float * x_t  = x  + i0 * args.ns12;
            device const float * dt_t = dt + i0 * args.ns21;

            const float dt0  = dt_t[0];
            const float dtsp = dt0 <= 20.0f ? log(1.0f + exp(dt0)) : dt0;
            shared_x_dt[i0] = x_t[0] * dtsp;
            shared_dA[i0]   = dtsp;  // Store dtsp, compute exp(dtsp * A0) per-thread since A0 varies
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int t = 0; t < sgptg && i2 + t < n_t; t++) {
            const float x_dt = shared_x_dt[t];
            const float dA   = exp(shared_dA[t] * A0);

            s = (s0 * dA) + (B[i0] * x_dt);

            const float sumf = simd_sum(s * C[i0]);

            if (tiisg == 0) {
                shared_sums[t*NW + sgitg] = sumf;
            }

            // recurse
            s0 = s;

            B  += args.ns42;
            C  += args.ns52;
        }

        // Advance pointers for next batch
        x  += sgptg * args.ns12;
        dt += sgptg * args.ns21;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float sumf = simd_sum(shared_sums[sgitg*NW + tiisg]);

        if (tiisg == 0 && i2 + sgitg < n_t) {
            y[sgitg*nh*nr] = sumf;
        }

        y += sgptg*nh*nr;
    }

    s_buff[i] = s;
}

kernel void kernel_rwkv_wkv6_f32(
    device const float * k,
    device const float * v,
    device const float * r,
    device const float * tf,
    device const float * td,
    device const float * state_in,
    device       float * dst,
    constant    uint & B,
    constant    uint & T,
    constant    uint & C,
    constant    uint & H,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]])  {

    const uint head_size = 64; // TODO: support head_size = 128
    const uint batch_id = tgpig.x / H;
    const uint head_id = tgpig.x % H;
    const uint tid = tpitg.x;

    if (batch_id >= B || head_id >= H) {
        return;
    }

    const uint state_size = C * head_size;
    const uint n_seq_tokens = T / B;

    threadgroup float _k[head_size];
    threadgroup float _r[head_size];
    threadgroup float _tf[head_size];
    threadgroup float _td[head_size];

    float state[head_size];

    for (uint i = 0; i < head_size; i++) {
        state[i] = state_in[batch_id * state_size + head_id * head_size * head_size
                          + i * head_size + tid];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    _tf[tid] = tf[head_id * head_size + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint start_t = batch_id * n_seq_tokens * C + head_id * head_size + tid;
    const uint end_t = (batch_id + 1) * n_seq_tokens * C + head_id * head_size + tid;

    for (uint t = start_t; t < end_t; t += C) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _k[tid] = k[t];
        _r[tid] = r[t];
        _td[tid] = td[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float v_val = v[t];
        float y = 0.0;

        for (uint j = 0; j < head_size; j += 4) {
            float4 k_vec = float4(_k[j], _k[j+1], _k[j+2], _k[j+3]);
            float4 r_vec = float4(_r[j], _r[j+1], _r[j+2], _r[j+3]);
            float4 tf_vec = float4(_tf[j], _tf[j+1], _tf[j+2], _tf[j+3]);
            float4 td_vec = float4(_td[j], _td[j+1], _td[j+2], _td[j+3]);
            float4 s_vec = float4(state[j], state[j+1], state[j+2], state[j+3]);

            float4 kv = k_vec * v_val;

            float4 temp = tf_vec * kv + s_vec;
            y += dot(r_vec, temp);

            s_vec = s_vec * td_vec + kv;
            state[j]   = s_vec[0];
            state[j+1] = s_vec[1];
            state[j+2] = s_vec[2];
            state[j+3] = s_vec[3];
        }

        dst[t] = y;
    }

    for (uint i = 0; i < head_size; i++) {
        dst[T * C + batch_id * state_size + head_id * head_size * head_size
            + i * head_size + tid] = state[i];
    }
}

kernel void kernel_rwkv_wkv7_f32(
    device const float * r,
    device const float * w,
    device const float * k,
    device const float * v,
    device const float * a,
    device const float * b,
    device const float * state_in,
    device       float * dst,
    constant    uint & B,
    constant    uint & T,
    constant    uint & C,
    constant    uint & H,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]])  {

    const uint head_size = 64; // TODO: support head_size = 128
    const uint batch_id = tgpig.x / H;
    const uint head_id = tgpig.x % H;
    const uint tid = tpitg.x;

    if (batch_id >= B || head_id >= H) {
        return;
    }

    const uint state_size = C * head_size;
    const uint n_seq_tokens = T / B;

    threadgroup float _r[head_size];
    threadgroup float _w[head_size];
    threadgroup float _k[head_size];
    threadgroup float _a[head_size];
    threadgroup float _b[head_size];

    float state[head_size];

    for (uint i = 0; i < head_size; i++) {
        state[i] = state_in[batch_id * state_size + head_id * head_size * head_size
                          + tid * head_size + i];
    }

    const uint start_t = batch_id * n_seq_tokens * C + head_id * head_size + tid;
    const uint end_t = (batch_id + 1) * n_seq_tokens * C + head_id * head_size + tid;

    for (uint t = start_t; t < end_t; t += C) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _r[tid] = r[t];
        _w[tid] = w[t];
        _k[tid] = k[t];
        _a[tid] = a[t];
        _b[tid] = b[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float v_val = v[t];
        float y = 0.0, sa = 0.0;

        float4 sa_vec(0.0);

        for (uint j = 0; j < head_size; j += 4) {
            float4 a_vec = float4(_a[j], _a[j+1], _a[j+2], _a[j+3]);
            float4 s_vec = float4(state[j], state[j+1], state[j+2], state[j+3]);
            sa_vec += a_vec * s_vec;
        }
        sa = sa_vec[0] + sa_vec[1] + sa_vec[2] + sa_vec[3];

        for (uint j = 0; j < head_size; j += 4) {
            float4 r_vec = float4(_r[j], _r[j+1], _r[j+2], _r[j+3]);
            float4 w_vec = float4(_w[j], _w[j+1], _w[j+2], _w[j+3]);
            float4 k_vec = float4(_k[j], _k[j+1], _k[j+2], _k[j+3]);
            float4 b_vec = float4(_b[j], _b[j+1], _b[j+2], _b[j+3]);
            float4 s_vec = float4(state[j], state[j+1], state[j+2], state[j+3]);

            float4 kv = k_vec * v_val;

            s_vec = s_vec * w_vec + kv + sa * b_vec;
            y += dot(s_vec, r_vec);

            state[j]   = s_vec[0];
            state[j+1] = s_vec[1];
            state[j+2] = s_vec[2];
            state[j+3] = s_vec[3];
        }

        dst[t] = y;
    }

    for (uint i = 0; i < head_size; i++) {
        dst[T * C + batch_id * state_size + head_id * head_size * head_size
            + tid * head_size + i] = state[i];
    }
}

constant short FC_solve_tri_nsg [[function_constant(FC_SOLVE_TRI + 0)]];
constant short FC_solve_tri_n   [[function_constant(FC_SOLVE_TRI + 1)]];
constant short FC_solve_tri_k   [[function_constant(FC_SOLVE_TRI + 2)]];

kernel void kernel_solve_tri_f32(
        constant ggml_metal_kargs_solve_tri & args,
        device   const char * src0,
        device   const char * src1,
        device         char * dst,
        threadgroup    char * shmem [[threadgroup(0)]],
        ushort3 tgpig[[threadgroup_position_in_grid]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;

    const short NSG = FC_solve_tri_nsg;
    const short N   = FC_solve_tri_n;
    const short K   = FC_solve_tri_k;
    const short NP  = PAD2(N, NW);

    const int32_t i03 = tgpig.z;
    const int32_t i02 = tgpig.y;
    const int32_t i01 = tgpig.x*NSG + sgitg;

    threadgroup float * sh0 = (threadgroup float *) shmem;

    device const float * src0_ptr = (device const float *)(src0 + i02 * args.nb02 + i03 * args.nb03) + sgitg*N;
    device const float * src1_ptr = (device const float *)(src1 + i02 * args.nb12 + i03 * args.nb13) + i01;
    device       float * dst_ptr  = (device       float *)(dst  + i02 * args.nb2  + i03 * args.nb3)  + i01;

    for (short rr = 0; rr < N; rr += NSG) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            threadgroup float * sh0_cur = sh0 + sgitg*NP;

            for (short t = 0; t*NW < N; ++t) {
                const short idx = t*NW + tiisg;
                sh0_cur[idx] = src0_ptr[idx];
            }

            src0_ptr += NSG*N;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (i01 >= args.ne10) {
            continue;
        }

        for (short ir = 0; ir < NSG && rr + ir < N; ++ir) {
            const short r = rr + ir;

            threadgroup float * sh0_cur = sh0 + ir*NP;

            float sum = 0.0f;

            for (short t = 0; t*NW < r; ++t) {
                const short idx = t*NW + tiisg;
                sum += sh0_cur[idx] * dst_ptr[idx*K] * (idx < r);
            }

            sum = simd_sum(sum);

            if (tiisg == 0) {
                const float diag = sh0_cur[r];

                dst_ptr[r*K] = (src1_ptr[r*K] - sum) / diag;
            }
        }
    }
}

kernel void kernel_argmax_f32(
        constant ggml_metal_kargs_argmax & args,
        device   const char * src0,
        device         char * dst,
        threadgroup    char * shmem [[threadgroup(0)]],
        uint  tgpig[[threadgroup_position_in_grid]],
        uint  tpitg[[thread_position_in_threadgroup]],
        uint  sgitg[[simdgroup_index_in_threadgroup]],
        uint  tiisg[[thread_index_in_simdgroup]],
        uint    ntg[[threads_per_threadgroup]]) {
    device const float * x_row = (device const float *) ((device const char *) src0 + tgpig * args.nb01);

    float   lmax = -INFINITY;
    int32_t larg = -1;

    for (int i00 = tpitg; i00 < args.ne00; i00 += ntg) {
        if (x_row[i00] > lmax) {
            lmax = x_row[i00];
            larg = i00;
        }
    }

    // find the argmax value in the block
    float max_val = simd_max(lmax);
    int32_t arg_val = simd_max(select(-1, larg, lmax == max_val));

    device int32_t * dst_i32 = (device int32_t *) dst;

    threadgroup   float * shared_maxval = (threadgroup   float *) shmem;
    threadgroup int32_t * shared_argmax = (threadgroup int32_t *) shmem + N_SIMDWIDTH;

    if (ntg > N_SIMDWIDTH) {
        if (sgitg == 0) {
            shared_maxval[tiisg] = -INFINITY;
            shared_argmax[tiisg] = -1;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            shared_maxval[sgitg] = max_val;
            shared_argmax[sgitg] = arg_val;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        max_val = shared_maxval[tiisg];
        arg_val = shared_argmax[tiisg];

        float max_val_reduced   = simd_max(max_val);
        int32_t arg_val_reduced = simd_max(select(-1, arg_val, max_val == max_val_reduced));

        dst_i32[tgpig] = arg_val_reduced;

        return;
    }

    dst_i32[tgpig] = arg_val;
}

// F == 1 : norm (no fuse)
// F == 2 : norm + mul
// F == 3 : norm + mul + add
template <typename T, short F>
kernel void kernel_norm_fuse_impl(
        constant ggml_metal_kargs_norm & args,
        device const char * src0,
        device const char * src1_0,
        device const char * src1_1,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;

    device const T * x = (device const T *) (src0 + i03*args.nbf3[0] + i02*args.nbf2[0] + i01*args.nbf1[0]);

    device const T * f0 = (device const T *) (src1_0 + (i03%args.nef3[1])*args.nbf3[1] + (i02%args.nef2[1])*args.nbf2[1] + (i01%args.nef1[1])*args.nbf1[1]);
    device const T * f1 = (device const T *) (src1_1 + (i03%args.nef3[2])*args.nbf3[2] + (i02%args.nef2[2])*args.nbf2[2] + (i01%args.nef1[2])*args.nbf1[2]);

    T sumft(0.0f);

    float sumf = 0.0f;

    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        sumft += x[i00];
    }
    sumf = dot(sumft, T(1.0f));
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean = sumf/args.ne00;

    device T * y = (device T *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);

    sumf = 0.0f;
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        y[i00] = x[i00] - mean;
        sumf += dot(y[i00], y[i00]);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float variance = sumf/args.ne00;

    const float scale = 1.0f/sqrt(variance + args.eps);
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        if (F == 1) {
            y[i00] = (y[i00]*scale);
        }
        if (F == 2) {
            y[i00] = (y[i00]*scale)*f0[i00];
        }
        if (F == 3) {
            y[i00] = (y[i00]*scale)*f0[i00] + f1[i00];
        }
    }
}

typedef decltype(kernel_norm_fuse_impl<float4, 1>) kernel_norm_fuse_t;

template [[host_name("kernel_norm_f32")]]         kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float, 1>;
template [[host_name("kernel_norm_mul_f32")]]     kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float, 2>;
template [[host_name("kernel_norm_mul_add_f32")]] kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float, 3>;

template [[host_name("kernel_norm_f32_4")]]         kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float4, 1>;
template [[host_name("kernel_norm_mul_f32_4")]]     kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float4, 2>;
template [[host_name("kernel_norm_mul_add_f32_4")]] kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float4, 3>;

// F == 1 : rms_norm (no fuse)
// F == 2 : rms_norm + mul
// F == 3 : rms_norm + mul + add
// F == 4 : rms_norm + mul(f0) + mul(sigmoid(f1))
template <typename T, short F>
kernel void kernel_rms_norm_fuse_impl(
        constant ggml_metal_kargs_norm & args,
        device const char * src0,
        device const char * src1_0,
        device const char * src1_1,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;

    device const T * x = (device const T *) (src0 + i03*args.nbf3[0] + i02*args.nbf2[0] + i01*args.nbf1[0]);

    device const T * f0 = (device const T *) (src1_0 + (i03%args.nef3[1])*args.nbf3[1] + (i02%args.nef2[1])*args.nbf2[1] + (i01%args.nef1[1])*args.nbf1[1]);
    device const T * f1 = (device const T *) (src1_1 + (i03%args.nef3[2])*args.nbf3[2] + (i02%args.nef2[2])*args.nbf2[2] + (i01%args.nef1[2])*args.nbf1[2]);

    float sumf = 0.0f;

    // parallel sum
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        sumf += dot(x[i00], x[i00]);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean  = sumf/args.ne00;
    const float scale = 1.0f/sqrt(mean + args.eps);

    device T * y = (device T *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        if (F == 1) {
            y[i00] = (x[i00]*scale);
        }
        if (F == 2) {
            y[i00] = (x[i00]*scale)*f0[i00];
        }
        if (F == 3) {
            y[i00] = (x[i00]*scale)*f0[i00] + f1[i00];
        }
        if (F == 4) {
            y[i00] = ((x[i00]*scale)*f0[i00]) / (1.0f + exp(-f1[i00]));
        }
    }
}

typedef decltype(kernel_rms_norm_fuse_impl<float4, 1>) kernel_rms_norm_fuse_t;

template [[host_name("kernel_rms_norm_f32")]]             kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float, 1>;
template [[host_name("kernel_rms_norm_mul_f32")]]         kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float, 2>;
template [[host_name("kernel_rms_norm_mul_add_f32")]]     kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float, 3>;
template [[host_name("kernel_rms_norm_mul_sigmoid_f32")]] kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float, 4>;

template [[host_name("kernel_rms_norm_f32_4")]]             kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 1>;
template [[host_name("kernel_rms_norm_mul_f32_4")]]         kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 2>;
template [[host_name("kernel_rms_norm_mul_add_f32_4")]]     kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 3>;
template [[host_name("kernel_rms_norm_mul_sigmoid_f32_4")]] kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 4>;

#ifdef GGML_METAL_HAS_TENSOR
// Fused RMS_NORM + MUL with direct 128-row-padded F16 side-output for Metal 4 NAX GEMM
template<bool WRITE_F32>
kernel void kernel_rms_norm_mul_f32_4_f16_impl(
        constant ggml_metal_kargs_norm & args,
        device const char * src0,
        device const char * src1_0,
        device       char * dst,
        device       char * dst_f16,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i01 = (int) tgpig.x;
    device half4 * y_f16 = (device half4 *)((device half *) dst_f16 + (uint64_t) i01 * (uint64_t) args.ne00);

    if (i01 >= args.nef1[0]) {
        for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
            y_f16[i00] = half4(0);
        }
        return;
    }

    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    device const float4 * x  = (device const float4 *) (src0   + (uint64_t) i01 * args.nbf1[0]);
    device const float4 * f0 = (device const float4 *) (src1_0 + (uint64_t)(i01 % args.nef1[1]) * args.nbf1[1]);

    float sumf = 0.0f;
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        sumf += dot(x[i00], x[i00]);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float scale = 1.0f / sqrt(sumf / args.ne00 + args.eps);

    device float4 * y = (device float4 *) (dst + (uint64_t) i01 * args.nb1);
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        const float4 val = (x[i00] * scale) * f0[i00];
        if constexpr (WRITE_F32) {
            y[i00] = val;
        }
        y_f16[i00] = half4(val);
    }
}

typedef decltype(kernel_rms_norm_mul_f32_4_f16_impl<true>) kernel_rms_norm_mul_f32_4_f16_t;
template [[host_name("kernel_rms_norm_mul_f32_4_f16")]]      kernel kernel_rms_norm_mul_f32_4_f16_t kernel_rms_norm_mul_f32_4_f16_impl<true>;
template [[host_name("kernel_rms_norm_mul_f32_4_f16_only")]] kernel kernel_rms_norm_mul_f32_4_f16_t kernel_rms_norm_mul_f32_4_f16_impl<false>;
#endif

template <typename T0, typename T>
kernel void kernel_l2_norm_impl(
        constant ggml_metal_kargs_l2_norm & args,
        device const char * src0,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i03 = tgpig.z;
    const int i02 = tgpig.y;
    const int i01 = tgpig.x;

    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    device const T0 * x = (device const T0 *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device       T  * y = (device       T  *) (dst  + i03*args.nb3  + i02*args.nb2  + i01*args.nb1);

    float sumf = 0.0f;

    // parallel sum
    for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
        sumf += dot(x[i00], x[i00]);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float scale = 1.0f/sqrt(max(sumf, args.eps));

    for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
        y[i00] = x[i00] * scale;
    }
}

typedef decltype(kernel_l2_norm_impl<float, float>) kernel_l2_norm_t;

template [[host_name("kernel_l2_norm_f32_f32")]]   kernel kernel_l2_norm_t kernel_l2_norm_impl<float,  float>;
template [[host_name("kernel_l2_norm_f32_f32_4")]] kernel kernel_l2_norm_t kernel_l2_norm_impl<float4, float4>;

kernel void kernel_group_norm_f32(
        constant ggml_metal_kargs_group_norm & args,
        device const float * src0,
        device       float * dst,
        threadgroup float  * buf [[threadgroup(0)]],
        uint tgpig[[threadgroup_position_in_grid]],
        uint tpitg[[thread_position_in_threadgroup]],
        uint sgitg[[simdgroup_index_in_threadgroup]],
        uint tiisg[[thread_index_in_simdgroup]],
        uint   ntg[[threads_per_threadgroup]]) {
    const int64_t ne = args.ne00*args.ne01*args.ne02;
    const int64_t gs = args.ne00*args.ne01*((args.ne02 + args.ngrp - 1) / args.ngrp);

    int start = tgpig * gs;
    int end   = start + gs;

    start += tpitg;

    if (end >= ne) {
        end = ne;
    }

    float tmp = 0.0f; // partial sum for thread in warp

    for (int j = start; j < end; j += ntg) {
        tmp += src0[j];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    tmp = simd_sum(tmp);
    if (ntg > N_SIMDWIDTH) {
        if (sgitg == 0) {
            buf[tiisg] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            buf[sgitg] = tmp;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        tmp = buf[tiisg];
        tmp = simd_sum(tmp);
    }

    const float mean = tmp / gs;
    tmp = 0.0f;

    for (int j = start; j < end; j += ntg) {
        float xi = src0[j] - mean;
        dst[j] = xi;
        tmp += xi * xi;
    }

    tmp = simd_sum(tmp);
    if (ntg > N_SIMDWIDTH) {
        if (sgitg == 0) {
            buf[tiisg] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            buf[sgitg] = tmp;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        tmp = buf[tiisg];
        tmp = simd_sum(tmp);
    }

    const float variance = tmp / gs;
    const float scale = 1.0f/sqrt(variance + args.eps);
    for (int j = start; j < end; j += ntg) {
        dst[j] *= scale;
    }
}

// function for calculate inner product between half a q4_0 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q4 quants begin (0 or QK4_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q4_0 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 1 + il/2);

    for (int i = 0; i < 8; i += 2) {
        acc[0] += yl[i + 0] * (qs[i / 2] & 0x000F);
        acc[1] += yl[i + 1] * (qs[i / 2] & 0x0F00);
        acc[2] += yl[i + 8] * (qs[i / 2] & 0x00F0);
        acc[3] += yl[i + 9] * (qs[i / 2] & 0xF000);
    }

    return d * (sumy * -8.f + acc[0] + acc[1] + acc[2] + acc[3]);
}

// function for calculate inner product between half a q4_1 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q4 quants begin (0 or QK4_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q4_1 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;
    float m = qb_curr->m;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 2 + il/2);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * (qs[i / 2] & 0x000F);
        acc[1] += yl[i + 1] * (qs[i / 2] & 0x0F00);
        acc[2] += yl[i + 8] * (qs[i / 2] & 0x00F0);
        acc[3] += yl[i + 9] * (qs[i / 2] & 0xF000);
    }

    return d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * m;
}

// function for calculate inner product between half a q5_0 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q5 quants begin (0 or QK5_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q5_0 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs =  ((device const uint16_t *)qb_curr + 3 + il/2);
           const uint32_t   qh = *((device const uint32_t *)qb_curr->qh);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * ((qs[i / 2] & 0x000F) | ((qh >> (i+0+il        ) << 4 ) & 0x00010));
        acc[1] += yl[i + 1] * ((qs[i / 2] & 0x0F00) | ((qh >> (i+1+il        ) << 12) & 0x01000));
        acc[2] += yl[i + 8] * ((qs[i / 2] & 0x00F0) | ((qh >> (i+0+il+QK5_0/2) << 8 ) & 0x00100));
        acc[3] += yl[i + 9] * ((qs[i / 2] & 0xF000) | ((qh >> (i+1+il+QK5_0/2) << 16) & 0x10000));
    }

    return d * (sumy * -16.f + acc[0] + acc[1] + acc[2] + acc[3]);
}

// function for calculate inner product between half a q5_1 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q5 quants begin (0 or QK5_1/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q5_1 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;
    float m = qb_curr->m;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs =  ((device const uint16_t *)qb_curr + 4 + il/2);
           const uint32_t   qh = *((device const uint32_t *)qb_curr->qh);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * ((qs[i / 2] & 0x000F) | ((qh >> (i+0+il        ) << 4 ) & 0x00010));
        acc[1] += yl[i + 1] * ((qs[i / 2] & 0x0F00) | ((qh >> (i+1+il        ) << 12) & 0x01000));
        acc[2] += yl[i + 8] * ((qs[i / 2] & 0x00F0) | ((qh >> (i+0+il+QK5_0/2) << 8 ) & 0x00100));
        acc[3] += yl[i + 9] * ((qs[i / 2] & 0xF000) | ((qh >> (i+1+il+QK5_0/2) << 16) & 0x10000));
    }

    return d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * m;
}

template<short NR0>
static inline void helper_mv_reduce_and_write(
        device float * dst_f32,
        float sumf[NR0],
        const int r0,
        const int ne01,
        ushort tiisg,
        ushort sgitg,
        threadgroup char * shmem) {
    constexpr short NW = N_SIMDWIDTH;

    threadgroup float * shmem_f32[NR0];

    for (short row = 0; row < NR0; ++row) {
        shmem_f32[row] = (threadgroup float *) shmem + NW*row;

        if (sgitg == 0) {
            shmem_f32[row][tiisg] = 0.0f;
        }

        sumf[row] = simd_sum(sumf[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            shmem_f32[row][sgitg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0 && r0 + row < ne01; ++row) {
        float tot = simd_sum(shmem_f32[row][tiisg]);

        if (tiisg == 0 && sgitg == 0) {
            dst_f32[r0 + row] = tot;
        }
    }
}

constant short FC_mul_mv_nsg   [[function_constant(FC_MUL_MV + 0)]];
constant short FC_mul_mv_nxpsg [[function_constant(FC_MUL_MV + 1)]];

template<typename block_q_type, short NR0, typename args_t>
void mul_vec_q_n_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 16;

    const int nb = args.ne00/QK4_0;

    const int r0 = (tgpig.x*NSG + sgitg)*NR0;
  //const int r0 =  tgpig.x*NR0;
    const int r1 =  tgpig.y;
    const int im =  tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q_type * x = (device const block_q_type *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q_type * ax[NR0];
    FOR_UNROLL (int row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const block_q_type *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = {0.f};

    const short ix = (tiisg/(NW/NQ));
    const short il = (tiisg%(NW/NQ))*8;

    //const int ib0 = sgitg*NQ + ix;
    const int ib0 = ix;

    float yl[16]; // src1 vector cache

    //device const float * yb = y + ix*QK4_0 + il;
    device const float * yb = y + ib0*QK4_0 + il;

    // each thread in a SIMD group deals with half a block.
    //for (int ib = ib0; ib < nb; ib += NSG*NQ) {
    for (int ib = ib0; ib < nb; ib += NQ) {
        float sumy[2] = { 0.f, 0.f };

        FOR_UNROLL (short i = 0; i < 8; i += 2) {
            sumy[0]  += yb[i +  0] + yb[i +  1];
            yl[i + 0] = yb[i +  0];
            yl[i + 1] = yb[i +  1]/256.f;

            sumy[1]  += yb[i + 16] + yb[i + 17];
            yl[i + 8] = yb[i + 16]/16.f;
            yl[i + 9] = yb[i + 17]/4096.f;
        }

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy[0] + sumy[1], yl, il);
        }

        yb += QK4_0 * 16;
        //yb += NSG*NQ*QK4_0;
    }

    device float * dst_f32 = (device float *) dst + im*args.ne0*args.ne1 + r1*args.ne0;

    //helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);

    for (int row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && r0 + row < args.ne01) {
            dst_f32[r0 + row] = tot;
        }
    }
}

kernel void kernel_mul_mv_q4_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q4_0, N_R0_Q4_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q4_1_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
     mul_vec_q_n_f32_impl<block_q4_1, N_R0_Q4_1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q5_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q5_0, N_R0_Q5_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q5_1_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q5_1, N_R0_Q5_1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<short NR0, typename args_t>
void kernel_mul_mv_q8_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q8_0 * x = (device const block_q8_0 *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    // each thread in a SIMD group deals with NQ quants at a time
    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NSG*NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

[[host_name("kernel_mul_mv_q8_0_f32")]]
kernel void kernel_mul_mv_q8_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// mat-vec kernel processing in chunks of float4
// chpb - chunks per quantization block
template<short r1ptg, typename q_t, short chpb, void (*deq_t4)(device const q_t *, short, thread float4 &) >
void kernel_mul_mv_ext_q4_f32_impl(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;

    const short chpt = 4; // chunks per thread

  //const short nxpsg = (32);
    const short nypsg = (32/nxpsg);

    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;

    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;

    const int i12 = i1m%args.ne12;
    const int i13 = i1m/args.ne12;

    const uint64_t offset0 = i01*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const q_t * xq = (i01 < args.ne01) ? (device const q_t *) (src0 + offset0) + tx/chpb : (device const q_t *) src0;

    device const float4 * y4[r1ptg];

    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4[ir1] = (i11 + ir1 < args.ne11) ? (device const float4 *) (src1 + offset1 + ir1*args.nb11) + tx : (device const float4 *) src1;
    }

    float sumf[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };

    short cch = tx%chpb; // current chunk index

    for (int ich = tx; 4*ich < args.ne00; ich += chpt*nxpsg) {
        float4 lx[chpt];

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
            deq_t4(xq, cch, lx[ch]);

            cch += nxpsg;
            if (cch >= chpb) {
                xq  += cch/chpb;
                cch %= chpb;
            }
        }

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
#pragma unroll(r1ptg)
            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                sumf[ir1] += dot(lx[ch], y4[ir1][ch*nxpsg]);
            }
        }

#pragma unroll(r1ptg)
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            y4[ir1] += chpt*nxpsg;
        }
    }

    // reduce only the threads in each row
    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 16);
        }
        if (nxpsg >= 16) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  8);
        }
        if (nxpsg >= 8) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  4);
        }
        if (nxpsg >= 4) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  2);
        }
        if (nxpsg >= 2) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  1);
        }

        //sumf[ir1] = simd_sum(sumf[ir1]);
    }

    if (tx == 0) {
        for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
            device float * dst_f32 = (device float *) dst + (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;

            if (i01 < args.ne01) {
                dst_f32[i01] = sumf[ir1];
            }
        }
    }
}

// mat-vec kernel processing in chunks of float4x4
template<short r1ptg, typename q_t, short chpb, void (*deq_t4x4)(device const q_t *, short, thread float4x4 &) >
void kernel_mul_mv_ext_q4x4_f32_impl(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;

    const short chpt = 1;

  //const short nxpsg = (32);
    const short nypsg = (32/nxpsg);

    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;

    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;

    const int i12 = i1m%args.ne12;
    const int i13 = i1m/args.ne12;

    const uint64_t offset0 = i01*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const q_t * xq = (i01 < args.ne01) ? (device const q_t *) (src0 + offset0) + tx/chpb : (device const q_t *) src0;

    device const float4x4 * y4x4[r1ptg];

    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4x4[ir1] = (i11 + ir1 < args.ne11) ? (device const float4x4 *) (src1 + offset1 + ir1*args.nb11) + tx : (device const float4x4 *) src1;
    }

    float sumf[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };

    short cch = tx%chpb;

    for (int ich = tx; 16*ich < args.ne00; ich += chpt*nxpsg) {
        float4x4 lx[chpt];

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
            deq_t4x4(xq, cch, lx[ch]);

            cch += nxpsg;
            if (cch >= chpb) {
                xq  += cch/chpb;
                cch %= chpb;
            }
        }

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
#pragma unroll(r1ptg)
            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                sumf[ir1] +=
                    dot(lx[ch][0], y4x4[ir1][ch*nxpsg][0]) +
                    dot(lx[ch][1], y4x4[ir1][ch*nxpsg][1]) +
                    dot(lx[ch][2], y4x4[ir1][ch*nxpsg][2]) +
                    dot(lx[ch][3], y4x4[ir1][ch*nxpsg][3]);

            }
        }

#pragma unroll(r1ptg)
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            y4x4[ir1] += chpt*nxpsg;
        }
    }

    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 16);
        }
        if (nxpsg >= 16) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  8);
        }
        if (nxpsg >= 8) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  4);
        }
        if (nxpsg >= 4) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  2);
        }
        if (nxpsg >= 2) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  1);
        }

        //sumf[ir1] = simd_sum(sumf[ir1]);
    }

    if (tx == 0) {
        for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
            device float * dst_f32 = (device float *) dst + (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;

            if (i01 < args.ne01) {
                dst_f32[i01] = sumf[ir1];
            }
        }
    }
}

// dispatchers needed for compile-time nxpsg
// epb - elements per quantization block
template<short r1ptg, typename q_t, short epb, void (*deq_t4)(device const q_t *, short, thread float4 &)>
kernel void kernel_mul_mv_ext_q4_f32_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q4_f32_impl<r1ptg, q_t, epb/4, deq_t4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

template<short r1ptg, typename q_t, short epb, void (*deq_t4x4)(device const q_t *, short, thread float4x4 &)>
kernel void kernel_mul_mv_ext_q4x4_f32_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q4x4_f32_impl<r1ptg, q_t, epb/16, deq_t4x4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_ext_q4_f32_disp  <2, block_q8_0, 32,  dequantize_q8_0_t4>) mul_mv_ext_q4_f32_t;
typedef decltype(kernel_mul_mv_ext_q4x4_f32_disp<2, block_q4_K, 256, dequantize_q4_K>)    mul_mv_ext_q4x4_f32_t;

template [[host_name("kernel_mul_mv_ext_f32_f32_r1_2")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_3")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_4")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_5")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, float4,       4,  dequantize_f32_t4>;

template [[host_name("kernel_mul_mv_ext_f16_f32_r1_2")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_3")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_4")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_5")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, half4,        4,  dequantize_f16_t4>;

template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q4_0,   32, dequantize_q4_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q4_1,   32, dequantize_q4_1_t4>;

template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q5_0,   32, dequantize_q5_0_t4>;

template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q5_1,   32, dequantize_q5_1_t4>;

template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q8_0,   32, dequantize_q8_0_t4>;

template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_2")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_3")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_4")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_5")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_mxfp4,  32, dequantize_mxfp4_t4>;

template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_2")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_3")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_4")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_5")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_iq4_nl, 32, dequantize_iq4_nl_t4>;

template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q4_K, 256, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q4_K, 256, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q4_K, 256, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q4_K, 256, dequantize_q4_K>;

template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q5_K, 256, dequantize_q5_K>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q5_K, 256, dequantize_q5_K>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q5_K, 256, dequantize_q5_K>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q5_K, 256, dequantize_q5_K>;

template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q6_K, 256, dequantize_q6_K>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q6_K, 256, dequantize_q6_K>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q6_K, 256, dequantize_q6_K>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q6_K, 256, dequantize_q6_K>;

template<typename T0, typename T1, short NR0, typename args_t>
void kernel_mul_mv_t_t_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB = 32;
    constexpr short NF = 8;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const T0 * x = (device const T0 *) (src0 + offset0);
    device const T1 * y = (device const T1 *) (src1 + offset1);

    // pointers to src0 rows
    device const T0 * ax [NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const T0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    T1 yl[NF];

    device const T1 * yb = y + (ib0*NB + il*NF);

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T0 * xb = ax[row] + (ib*NB + il*NF);

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF; ++i) {
                sumq += xb[i] * yl[i];
            }

            sumf[row] += sumq;
        }

        yb += NSG*NF*NW;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
      //case 1: kernel_mul_mv_t_t_impl<T0, T1, 1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_impl<T0, T1, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 3: kernel_mul_mv_t_t_impl<T0, T1, 3, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 4: kernel_mul_mv_t_t_impl<T0, T1, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    }
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_disp<T0, T1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t<half, half>) mul_mv_t_t;

template [[host_name("kernel_mul_mv_f32_f32")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<float, float>;
template [[host_name("kernel_mul_mv_f16_f32")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<half,  float>;
template [[host_name("kernel_mul_mv_f16_f16")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<half,  half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32")]]  kernel mul_mv_t_t kernel_mul_mv_t_t<bfloat, float>;
template [[host_name("kernel_mul_mv_bf16_bf16")]] kernel mul_mv_t_t kernel_mul_mv_t_t<bfloat, bfloat>;
#endif

template<typename T0, typename T04, typename T1, typename T14, short NR0, typename args_t>
void kernel_mul_mv_t_t_4_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const T1  * y  = (device const T1  *) (src1 + offset1);
    device const T14 * y4 = (device const T14 *) (src1 + offset1);

    // pointers to src0 rows
    device const T0  * ax [NR0];
    device const T04 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax [row] = (device const T0  *) ((device char *) src0 + offset0);
        ax4[row] = (device const T04 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    T14 yl4[NF4];

    device const T14 * yb4 = y4 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T04 * xb4 = ax4[row] + (ib*NB + il*NF)/4;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                sumq += dot(float4(xb4[i]), float4(yl4[i]));
            }

            sumf[row] += sumq;
        }

        yb4 += NSG*NF*NW/4;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

template<typename T0, typename T04, typename T1, typename T14, typename args_t>
void kernel_mul_mv_t_t_4_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
        case 1: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 3: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 3, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 4: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    };
}

template<typename T0, typename T04, typename T1, typename T14>
kernel void kernel_mul_mv_t_t_4(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_4_disp<T0, T04, T1, T14, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t_4<half, half4, half, half4>) mul_mv_t_t_4;

template [[host_name("kernel_mul_mv_f32_f32_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<float, float4, float, float4>;
template [[host_name("kernel_mul_mv_f16_f32_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<half,  half4,  float, float4>;
template [[host_name("kernel_mul_mv_f16_f16_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<half,  half4,  half,  half4>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32_4")]]  kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<bfloat, bfloat4, float,  float4>;
template [[host_name("kernel_mul_mv_bf16_bf16_4")]] kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<bfloat, bfloat4, bfloat, bfloat4>;
#endif

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_short_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg) {
    const int r0 = tgpig.x*32 + tiisg;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    if (r0 >= args.ne01) {
        return;
    }

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset0 = r0*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

    device const T0 * x = (device const T0 *) (src0 + offset0);

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1;

    const uint64_t offset1 = r1*args.nb11 + (i12   )*args.nb12 + (i13   )*args.nb13;

    device const T1 * y = (device const T1 *) (src1 + offset1);

    float res = 0.0f;

    for (int i = 0; i < args.ne00; ++i) {
        res += (float) x[i] * (float) y[i];
    }

    dst_f32[(uint64_t)r1*args.ne0 + r0] = res;
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t_short(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    kernel_mul_mv_t_t_short_impl<T0, T1, constant ggml_metal_kargs_mul_mv &>(
        args,
        src0,
        src1,
        dst,
        tgpig,
        tiisg);
}

typedef decltype(kernel_mul_mv_t_t_short<half, half>) mul_mv_t_t_short_t;

template [[host_name("kernel_mul_mv_f32_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<float, float>;
template [[host_name("kernel_mul_mv_f16_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<half,  float>;
template [[host_name("kernel_mul_mv_f16_f16_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<half,  half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<bfloat, float>;
template [[host_name("kernel_mul_mv_bf16_bf16_short")]] kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<bfloat, bfloat>;
#endif

constant bool FC_rope_is_imrope [[function_constant(FC_ROPE + 0)]];

static float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

// YaRN algorithm based on LlamaYaRNScaledRotaryEmbedding.py from https://github.com/jquesnelle/yarn
// MIT licensed. Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng.
static void rope_yarn(
    float theta_extrap, float freq_scale, float corr_dims[2], int i0, float ext_factor, float mscale,
    thread float * cos_theta, thread float * sin_theta) {
    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims[0], corr_dims[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale *= 1.0f + 0.1f * log(1.0f / freq_scale);
    }
    *cos_theta = cos(theta) * mscale;
    *sin_theta = sin(theta) * mscale;
}

// Apparently solving `n_rot = 2pi * x * base^((2 * max_pos_emb) / n_dims)` for x, we get
// `corr_fac(n_rot) = n_dims * log(max_pos_emb / (n_rot * 2pi)) / (2 * log(base))`
static float rope_yarn_corr_factor(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return n_dims * log(n_ctx_orig / (n_rot * 2 * M_PI_F)) / (2 * log(base));
}

static void rope_yarn_corr_dims(
    int n_dims, int n_ctx_orig, float freq_base, float beta_fast, float beta_slow, float dims[2]
) {
    // start and end correction dims
    dims[0] = max(0.0f,         floor(rope_yarn_corr_factor(n_dims, n_ctx_orig, beta_fast, freq_base)));
    dims[1] = min(n_dims - 1.0f, ceil(rope_yarn_corr_factor(n_dims, n_ctx_orig, beta_slow, freq_base)));
}

template<typename T>
kernel void kernel_rope_norm(
        constant ggml_metal_kargs_rope & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 tptg [[threads_per_threadgroup]],
        uint3   tgpig[[threadgroup_position_in_grid]]) {
    const int i3 = tgpig[2];
    const int i2 = tgpig[1];
    const int i1 = tgpig[0];

    float corr_dims[2];
    rope_yarn_corr_dims(args.n_dims, args.n_ctx_orig, args.freq_base, args.beta_fast, args.beta_slow, corr_dims);

    device const int32_t * pos = (device const int32_t *) src1;

    const float theta_base = (float) pos[i2];
    const float inv_ndims = -1.f/args.n_dims;

    float cos_theta;
    float sin_theta;

    for (int i0 = 2*tiitg; i0 < args.ne0; i0 += 2*tptg.x) {
        if (i0 < args.n_dims) {
            const int ic = i0/2;

            const float theta = theta_base * pow(args.freq_base, inv_ndims*i0);

            const float freq_factor = args.src2 ? ((device const float *) src2)[ic] : 1.0f;

            rope_yarn(theta/freq_factor, args.freq_scale, corr_dims, i0, args.ext_factor, args.attn_factor, &cos_theta, &sin_theta);

            device const T * const src = (device T *)(src0 + i3*args.nb03 + i2*args.nb02 + i1*args.nb01 + i0*args.nb00);
            device       T * dst_data  = (device T *)( dst + i3*args.nb3  + i2*args.nb2  + i1*args.nb1  + i0*args.nb0);

            const float x0 = src[0];
            const float x1 = src[1];

            dst_data[0] = x0*cos_theta - x1*sin_theta;
            dst_data[1] = x0*sin_theta + x1*cos_theta;
        } else {
            device const T * const src = (device T *)(src0 + i3*args.nb03 + i2*args.nb02 + i1*args.nb01 + i0*args.nb00);
            device       T * dst_data  = (device T *)( dst + i3*args.nb3  + i2*args.nb2  + i1*args.nb1  + i0*args.nb0);

            dst_data[0] = src[0];
            dst_data[1] = src[1];
        }
    }
}

template<typename T>
kernel void kernel_rope_neox(
        constant ggml_metal_kargs_rope & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 tptg [[threads_per_threadgroup]],
        uint3   tgpig[[threadgroup_position_in_grid]]) {
    const int i3 = tgpig[2];
    const int i2 = tgpig[1];
    const int i1 = tgpig[0];

    float corr_dims[2];
    rope_yarn_corr_dims(args.n_dims, args.n_ctx_orig, args.freq_base, args.beta_fast, args.beta_slow, corr_dims);

    device const int32_t * pos = (device const int32_t *) src1;

    const float theta_base = (float) pos[i2];
    const float inv_ndims = -1.f/args.n_dims;

    float cos_theta;
    float sin_theta;

    for (int i0 = 2*tiitg; i0 < args.ne0; i0 += 2*tptg.x) {
        if (i0 < args.n_dims) {
            const int ic = i0/2;

            const float theta = theta_base * pow(args.freq_base, inv_ndims*i0);

            const float freq_factor = args.src2 ? ((device const float *) src2)[ic] : 1.0f;

            rope_yarn(theta/freq_factor, args.freq_scale, corr_dims, i0, args.ext_factor, args.attn_factor, &cos_theta, &sin_theta);

            device const T * const src = (device T *)(src0 + i3*args.nb03 + i2*args.nb02 + i1*args.nb01 + ic*args.nb00);
            device       T * dst_data  = (device T *)( dst + i3*args.nb3  + i2*args.nb2  + i1*args.nb1  + ic*args.nb0);

            const float x0 = src[0];
            const float x1 = src[args.n_dims/2];

            dst_data[0]             = x0*cos_theta - x1*sin_theta;
            dst_data[args.n_dims/2] = x0*sin_theta + x1*cos_theta;
        } else {
            device const T * const src = (device T *)(src0 + i3*args.nb03 + i2*args.nb02 + i1*args.nb01 + i0*args.nb00);
            device       T * dst_data  = (device T *)( dst + i3*args.nb3  + i2*args.nb2  + i1*args.nb1  + i0*args.nb0);

            dst_data[0] = src[0];
            dst_data[1] = src[1];
        }
    }
}

template<typename T>
kernel void kernel_rope_multi(
        constant ggml_metal_kargs_rope & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 tptg [[threads_per_threadgroup]],
        uint3   tgpig[[threadgroup_position_in_grid]]) {
    const int i3 = tgpig[2];
    const int i2 = tgpig[1];
    const int i1 = tgpig[0];

    float corr_dims[2];
    rope_yarn_corr_dims(args.n_dims, args.n_ctx_orig, args.freq_base, args.beta_fast, args.beta_slow, corr_dims);

    device const int32_t * pos = (device const int32_t *) src1;

    const float inv_ndims = -1.f/args.n_dims;

    float cos_theta;
    float sin_theta;

    for (int i0 = 2*tiitg; i0 < args.ne0; i0 += 2*tptg.x) {
        if (i0 < args.n_dims) {
            const int ic = i0/2;

            // mrope theta calculations
            // note: the rest is the same as kernel_rope_neox
            const int sect_dims = args.sect_0 + args.sect_1 + args.sect_2 + args.sect_3;
            const int sec_w01   = args.sect_0 + args.sect_1;               // end of section 1
            const int sec_w012  = args.sect_0 + args.sect_1 + args.sect_2; // end of section 2
            const int sector    = ic % sect_dims;

            float theta_base;
            if (FC_rope_is_imrope) {
                if (sector % 3 == 1 && sector < 3 * args.sect_1) { // h
                    theta_base = (float) pos[i2 + args.ne02 * 1];
                } else if (sector % 3 == 2 && sector < 3 * args.sect_2) { // w
                    theta_base = (float) pos[i2 + args.ne02 * 2];
                } else if (sector % 3 == 0 && sector < 3 * args.sect_0) { // t
                    theta_base = (float) pos[i2 + args.ne02 * 0];
                } else { // e
                    theta_base = (float) pos[i2 + args.ne02 * 3];
                }
            } else {
                if (sector < args.sect_0) {
                    theta_base = (float) pos[i2];
                } else if (sector < sec_w01) {
                    theta_base = (float) pos[i2 + args.ne02 * 1];
                } else if (sector < sec_w012) {
                    theta_base = (float) pos[i2 + args.ne02 * 2];
                } else {
                    theta_base = (float) pos[i2 + args.ne02 * 3];
                }
            }
            // end of mrope

            const float theta = theta_base * pow(args.freq_base, inv_ndims*i0);

            const float freq_factor = args.src2 ? ((device const float *) src2)[ic] : 1.0f;

            rope_yarn(theta/freq_factor, args.freq_scale, corr_dims, i0, args.ext_factor, args.attn_factor, &cos_theta, &sin_theta);

            device const T * const src = (device T *)(src0 + i3*args.nb03 + i2*args.nb02 + i1*args.nb01 + ic*args.nb00);
            device       T * dst_data  = (device T *)( dst + i3*args.nb3  + i2*args.nb2  + i1*args.nb1  + ic*args.nb0);

            const float x0 = src[0];
            const float x1 = src[args.n_dims/2];

            dst_data[0]             = x0*cos_theta - x1*sin_theta;
            dst_data[args.n_dims/2] = x0*sin_theta + x1*cos_theta;
        } else {
            device const T * const src = (device T *)(src0 + i3*args.nb03 + i2*args.nb02 + i1*args.nb01 + i0*args.nb00);
            device       T * dst_data  = (device T *)( dst + i3*args.nb3  + i2*args.nb2  + i1*args.nb1  + i0*args.nb0);

            dst_data[0] = src[0];
            dst_data[1] = src[1];
        }
    }
}

template<typename T>
kernel void kernel_rope_vision(
        constant ggml_metal_kargs_rope & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 tptg [[threads_per_threadgroup]],
        uint3   tgpig[[threadgroup_position_in_grid]]) {
    const int i3 = tgpig[2];
    const int i2 = tgpig[1];
    const int i1 = tgpig[0];

    float corr_dims[2];
    rope_yarn_corr_dims(args.n_dims, args.n_ctx_orig, args.freq_base, args.beta_fast, args.beta_slow, corr_dims);

    device const int32_t * pos = (device const int32_t *) src1;

    const float inv_ndims = -1.f/args.n_dims;

    float cos_theta;
    float sin_theta;

    for (int i0 = 2*tiitg; i0 < args.ne0; i0 += 2*tptg.x) {
        if (i0 < 2*args.n_dims) { // different from kernel_rope_multi
            const int ic = i0/2;

            // mrope theta calculations (only support 2 dimensions)
            const int sect_dims = args.sect_0 + args.sect_1;
            const int sector    = ic % sect_dims;

            float p;
            float theta_base;
            if (sector < args.sect_1) {
                p = (float) sector;
                theta_base = (float) pos[i2];
            } else {
                p = (float) sector - args.sect_0;
                theta_base = (float) pos[i2 + args.ne02];
            }

            const float theta = theta_base * pow(args.freq_base, 2.0f * inv_ndims * p);
            // end of mrope

            const float freq_factor = args.src2 ? ((device const float *) src2)[ic] : 1.0f;

            rope_yarn(theta/freq_factor, args.freq_scale, corr_dims, i0, args.ext_factor, args.attn_factor, &cos_theta, &sin_theta);

            device const T * const src = (device T *)(src0 + i3*args.nb03 + i2*args.nb02 + i1*args.nb01 + ic*args.nb00);
            device       T * dst_data  = (device T *)( dst + i3*args.nb3  + i2*args.nb2  + i1*args.nb1  + ic*args.nb0);

            const float x0 = src[0];
            const float x1 = src[args.n_dims]; // different from kernel_rope_multi

            dst_data[0]           = x0*cos_theta - x1*sin_theta;
            dst_data[args.n_dims] = x0*sin_theta + x1*cos_theta; // different from kernel_rope_multi
        } else {
            device const T * const src = (device T *)(src0 + i3*args.nb03 + i2*args.nb02 + i1*args.nb01 + i0*args.nb00);
            device       T * dst_data  = (device T *)( dst + i3*args.nb3  + i2*args.nb2  + i1*args.nb1  + i0*args.nb0);

            dst_data[0] = src[0];
            dst_data[1] = src[1];
        }
    }
}

typedef decltype(kernel_rope_norm<float>) kernel_rope_norm_t;
typedef decltype(kernel_rope_neox<float>) kernel_rope_neox_t;
typedef decltype(kernel_rope_multi<float>) kernel_rope_multi_t;
typedef decltype(kernel_rope_vision<float>) kernel_rope_vision_t;

template [[host_name("kernel_rope_norm_f32")]] kernel kernel_rope_norm_t kernel_rope_norm<float>;
template [[host_name("kernel_rope_norm_f16")]] kernel kernel_rope_norm_t kernel_rope_norm<half>;

template [[host_name("kernel_rope_neox_f32")]] kernel kernel_rope_neox_t kernel_rope_neox<float>;
template [[host_name("kernel_rope_neox_f16")]] kernel kernel_rope_neox_t kernel_rope_neox<half>;

template [[host_name("kernel_rope_multi_f32")]] kernel kernel_rope_multi_t kernel_rope_multi<float>;
template [[host_name("kernel_rope_multi_f16")]] kernel kernel_rope_multi_t kernel_rope_multi<half>;

template [[host_name("kernel_rope_vision_f32")]] kernel kernel_rope_vision_t kernel_rope_vision<float>;

// Fused 4-op attention prep kernel:
//   ROPE(Q) + ROPE(K) -> SET_ROWS(cache_k, f16) + SET_ROWS(V -> cache_v, f16)
// Eliminates 3 dispatches and 2 full GPU memory barriers per transformer layer.
kernel void kernel_rope_qk_set_kv_f32_f16(
        constant ggml_metal_kargs_rope_kv & args,
        device const char * q_in,
        device       char * q_out,
        device const char * k_in,
        device       char * k_cache,
        device const char * v_in,
        device       char * v_cache,
        device const char * pos_buf,
        device const char * idx_k_buf,
        device const char * idx_v_buf,
        ushort  tiitg [[thread_index_in_threadgroup]],
        ushort3 tptg  [[threads_per_threadgroup]],
        uint3   tgpig [[threadgroup_position_in_grid]]) {
    const int g   = (int) tgpig.x;
    const int tok = (int) tgpig.y;

    const int n_q  = args.n_head_q;
    const int n_kv = args.n_head_kv;

    if (g < n_q + n_kv) {
        float corr_dims[2];
        rope_yarn_corr_dims(args.n_dims, args.n_ctx_orig, args.freq_base, args.beta_fast, args.beta_slow, corr_dims);

        const float theta_base = (float) ((device const int32_t *) pos_buf)[tok];
        const float inv_ndims  = -1.0f / args.n_dims;

        if (g < n_q) {
            device const float * src = (device const float *)(q_in  + (uint64_t)tok * args.nb_q_in2  + (uint64_t)g * args.nb_q_in1);
            device       float * dst = (device       float *)(q_out + (uint64_t)tok * args.nb_q_out2 + (uint64_t)g * args.nb_q_out1);

            for (int i0 = 2 * tiitg; i0 < args.d_head; i0 += 2 * tptg.x) {
                if (i0 < args.n_dims) {
                    float cos_theta;
                    float sin_theta;
                    const float theta = theta_base * pow(args.freq_base, inv_ndims * i0);
                    rope_yarn(theta, args.freq_scale, corr_dims, i0, args.ext_factor, args.attn_factor, &cos_theta, &sin_theta);

                    if (args.mode == 0) {
                        const float x0 = src[i0];
                        const float x1 = src[i0 + 1];
                        dst[i0]     = x0 * cos_theta - x1 * sin_theta;
                        dst[i0 + 1] = x0 * sin_theta + x1 * cos_theta;
                    } else {
                        const int ic = i0 / 2;
                        const float x0 = src[ic];
                        const float x1 = src[ic + args.n_dims / 2];
                        dst[ic]                   = x0 * cos_theta - x1 * sin_theta;
                        dst[ic + args.n_dims / 2] = x0 * sin_theta + x1 * cos_theta;
                    }
                } else {
                    dst[i0]     = src[i0];
                    dst[i0 + 1] = src[i0 + 1];
                }
            }
        } else {
            const int h = g - n_q;
            const int64_t row_idx = args.idx_i64
                ? ((device const int64_t *)(idx_k_buf + (uint64_t)tok * args.nb_idx_k0))[0]
                : (int64_t)((device const int32_t *)(idx_k_buf + (uint64_t)tok * args.nb_idx_k0))[0];

            device const float * src = (device const float *)(k_in + (uint64_t)tok * args.nb_k_in2 + (uint64_t)h * args.nb_k_in1);
            device       half  * dst = (device       half  *)(k_cache + (uint64_t)row_idx * args.nb_kc1) + h * args.d_head;

            for (int i0 = 2 * tiitg; i0 < args.d_head; i0 += 2 * tptg.x) {
                if (i0 < args.n_dims) {
                    float cos_theta;
                    float sin_theta;
                    const float theta = theta_base * pow(args.freq_base, inv_ndims * i0);
                    rope_yarn(theta, args.freq_scale, corr_dims, i0, args.ext_factor, args.attn_factor, &cos_theta, &sin_theta);

                    if (args.mode == 0) {
                        const float x0 = src[i0];
                        const float x1 = src[i0 + 1];
                        dst[i0]     = (half)(x0 * cos_theta - x1 * sin_theta);
                        dst[i0 + 1] = (half)(x0 * sin_theta + x1 * cos_theta);
                    } else {
                        const int ic = i0 / 2;
                        const float x0 = src[ic];
                        const float x1 = src[ic + args.n_dims / 2];
                        dst[ic]                   = (half)(x0 * cos_theta - x1 * sin_theta);
                        dst[ic + args.n_dims / 2] = (half)(x0 * sin_theta + x1 * cos_theta);
                    }
                } else {
                    dst[i0]     = (half) src[i0];
                    dst[i0 + 1] = (half) src[i0 + 1];
                }
            }
        }
    } else if (g < n_q + 2 * n_kv) {
        const int h = g - (n_q + n_kv);
        const int64_t row_idx = args.idx_i64
            ? ((device const int64_t *)(idx_v_buf + (uint64_t)tok * args.nb_idx_v0))[0]
            : (int64_t)((device const int32_t *)(idx_v_buf + (uint64_t)tok * args.nb_idx_v0))[0];

        device const float * src = (device const float *)(v_in    + (uint64_t)tok * args.nb_v_in1) + h * args.d_head;
        device       half  * dst = (device       half  *)(v_cache + (uint64_t)row_idx * args.nb_vc1) + h * args.d_head;

        for (int i0 = 2 * tiitg; i0 < args.d_head; i0 += 2 * tptg.x) {
            dst[i0]     = (half) src[i0];
            dst[i0 + 1] = (half) src[i0 + 1];
        }
    }
}
template [[host_name("kernel_rope_vision_f16")]] kernel kernel_rope_vision_t kernel_rope_vision<half>;

typedef void (im2col_t)(
        constant ggml_metal_kargs_im2col & args,
        device const float * x,
        device        char * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3  tgpg[[threadgroups_per_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]);

template <typename T>
kernel void kernel_im2col(
        constant ggml_metal_kargs_im2col & args,
        device const float * x,
        device        char * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3  tgpg[[threadgroups_per_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
//    const int64_t IC = tgpg[0];
    const int64_t OH = tgpg[1];
    const int64_t OW = tgpg[2];

    const int64_t KH = ntg[1];
    const int64_t KW = ntg[2];

          int64_t in  = tpitg[0];
    const int64_t ikh = tpitg[1];
    const int64_t ikw = tpitg[2];

    const int64_t iic = tgpig[0];
    const int64_t ioh = tgpig[1];
    const int64_t iow = tgpig[2];

    const int64_t iiw = iow*args.s0 + ikw*args.d0 - args.p0;
    const int64_t iih = ioh*args.s1 + ikh*args.d1 - args.p1;

    int64_t offset_dst = (in*OH*OW + ioh*OW + iow)*args.CHW + (iic*(KH*KW) + ikh*KW + ikw);

    device T * pdst = (device T *) (dst);

    if (iih < 0 || iih >= args.IH || iiw < 0 || iiw >= args.IW) {
        while (in < args.N) {
            pdst[offset_dst] = 0.0f;
            offset_dst += ntg[0]*args.CHW*OH*OW;

            in += ntg[0];
        }
    } else {
        int64_t offset_src = in*args.ofs0 + iic*args.ofs1 + iih*args.IW + iiw;

        while (in < args.N) {
            pdst[offset_dst] = x[offset_src];

            offset_dst += ntg[0]*args.CHW*OH*OW;
            offset_src += ntg[0]*args.ofs0;

            in += ntg[0];
        }
    }
}

template [[host_name("kernel_im2col_f32")]] kernel im2col_t kernel_im2col<float>;
template [[host_name("kernel_im2col_f16")]] kernel im2col_t kernel_im2col<half>;

// TODO: obolete -- remove
//typedef void (im2col_ext_t)(
//        constant ggml_metal_kargs_im2col & args,
//        device const float * x,
//        device        char * dst,
//        uint3 tgpig[[threadgroup_position_in_grid]],
//        uint3  tgpg[[threadgroups_per_grid]],
//        uint3 tpitg[[thread_position_in_threadgroup]],
//        uint3   ntg[[threads_per_threadgroup]]);
//
//template <typename T>
//kernel void kernel_im2col_ext(
//        constant ggml_metal_kargs_im2col & args,
//        device const float * x,
//        device        char * dst,
//        uint3 tgpig[[threadgroup_position_in_grid]],
//        uint3  tgpg[[threadgroups_per_grid]],      // tgpg[0] = D x IC x KH x KW, CHW = IC x KH x KW
//        uint3 tpitg[[thread_position_in_threadgroup]],
//        uint3   ntg[[threads_per_threadgroup]]) {  // [M, 1, 1]
//    const int64_t KHW = (int64_t)args.KHW;
//
//    const int64_t d   = tgpig[0] / args.CHW;
//    const int64_t chw = tgpig[0] % args.CHW;
//    const int64_t tgpig_0 = chw / KHW;  // 0 ~ (IC - 1)
//    const int64_t HW = tgpig[0] % KHW;
//
//    const int64_t tpitg_0 = (d * ntg[0]) + tpitg[0];
//    if (tpitg_0 >= args.N) {
//        return;
//    }
//
//    const int64_t tpitg_1 = HW / args.KW;
//    const int64_t tpitg_2 = HW % args.KW;
//
//    const int64_t iiw = tgpig[2] * args.s0 + tpitg_2 * args.d0 - args.p0;
//    const int64_t iih = tgpig[1] * args.s1 + tpitg_1 * args.d1 - args.p1;
//
//    const int64_t offset_dst =
//        (tpitg_0 * tgpg[1] * tgpg[2] + tgpig[1] * tgpg[2] + tgpig[2]) * args.CHW +
//        (tgpig_0 * KHW + tpitg_1 * args.KW + tpitg_2);
//
//    device T * pdst = (device T *) (dst);
//
//    if (iih < 0 || iih >= args.IH || iiw < 0 || iiw >= args.IW) {
//        pdst[offset_dst] = 0.0f;
//    } else {
//        const int64_t offset_src = tpitg_0 * args.ofs0 + tgpig_0 * args.ofs1;
//        pdst[offset_dst] = x[offset_src + iih * args.IW + iiw];
//    }
//}
//
//template [[host_name("kernel_im2col_ext_f32")]] kernel im2col_ext_t kernel_im2col_ext<float>;
//template [[host_name("kernel_im2col_ext_f16")]] kernel im2col_ext_t kernel_im2col_ext<half>;

template <typename TK>
kernel void kernel_conv_2d(
        constant ggml_metal_kargs_conv_2d & args,
        device const char * weights,
        device const char * src,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        uint3    tgpg[[threadgroups_per_grid]],
        uint3   tpitg[[thread_position_in_threadgroup]],
        uint3     ntg[[threads_per_threadgroup]]) {

    const uint threads_per_tg = ntg.x * ntg.y * ntg.z;
    const uint tg_index = (tgpig.z * tgpg.y + tgpig.y) * tgpg.x + tgpig.x;
    const uint local_thread = tpitg.z * (ntg.x * ntg.y) + tpitg.y * ntg.x + tpitg.x;
    const uint thread_index = tg_index * threads_per_tg + local_thread;
    const uint64_t total_threads = (uint64_t) threads_per_tg * tgpg.x * tgpg.y * tgpg.z;
    const uint64_t total_outputs = (uint64_t) args.N * args.OC * args.OH * args.OW;

    for (uint64_t index = thread_index; index < total_outputs; index += total_threads) {
        uint64_t tmp = index;

        const int32_t ow = tmp % args.OW; tmp /= args.OW;
        const int32_t oh = tmp % args.OH; tmp /= args.OH;
        const int32_t oc = tmp % args.OC; tmp /= args.OC;
        const int32_t  n = tmp;

        float acc = 0.0f;

        const int32_t base_x = ow*args.s0 - args.p0;
        const int32_t base_y = oh*args.s1 - args.p1;

        int32_t ky_start = 0;
        if (base_y < 0) {
            ky_start = (-base_y + args.d1 - 1)/args.d1;
        }
        int32_t ky_end = args.KH;
        const int32_t y_max = args.IH - 1 - base_y;
        if (y_max < 0) {
            ky_end = ky_start;
        } else if (base_y + (args.KH - 1)*args.d1 >= args.IH) {
            ky_end = min(ky_end, y_max/args.d1 + 1);
        }

        int32_t kx_start = 0;
        if (base_x < 0) {
            kx_start = (-base_x + args.d0 - 1)/args.d0;
        }
        int32_t kx_end = args.KW;
        const int32_t x_max = args.IW - 1 - base_x;
        if (x_max < 0) {
            kx_end = kx_start;
        } else if (base_x + (args.KW - 1)*args.d0 >= args.IW) {
            kx_end = min(kx_end, x_max/args.d0 + 1);
        }

        if (ky_start < ky_end && kx_start < kx_end) {
            const uint64_t src_base_n = (uint64_t) n  * args.nb13;
            const uint64_t w_base_oc  = (uint64_t) oc * args.nb03;

            for (int32_t ic = 0; ic < args.IC; ++ic) {
                const uint64_t src_base_nc = src_base_n + (uint64_t) ic * args.nb12;
                const uint64_t w_base_ocic = w_base_oc  + (uint64_t) ic * args.nb02;

                for (int32_t ky = ky_start; ky < ky_end; ++ky) {
                    const int32_t iy = base_y + ky*args.d1;
                    const uint64_t src_base_row = src_base_nc + (uint64_t) iy * args.nb11;
                    const uint64_t w_base_row   = w_base_ocic + (uint64_t) ky * args.nb01;

                    for (int32_t kx = kx_start; kx < kx_end; ++kx) {
                        const int32_t ix = base_x + kx*args.d0;
                        const uint64_t src_offs = src_base_row + (uint64_t) ix * args.nb10;
                        const uint64_t w_offs   = w_base_row   + (uint64_t) kx * args.nb00;

                        const float x = *(device const float *)(src + src_offs);
                        const float w = (float) (*(device const TK *)(weights + w_offs));

                        acc += x * w;
                    }
                }
            }
        }

        const uint64_t dst_offs =
            (uint64_t) n  * args.nb3 +
            (uint64_t) oc * args.nb2 +
            (uint64_t) oh * args.nb1 +
            (uint64_t) ow * args.nb0;

        *(device float *)(dst + dst_offs) = acc;
    }
}

template [[host_name("kernel_conv_2d_f32_f32")]]
kernel void kernel_conv_2d<float>(
        constant ggml_metal_kargs_conv_2d & args,
        device const char * weights,
        device const char * src,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        uint3    tgpg[[threadgroups_per_grid]],
        uint3   tpitg[[thread_position_in_threadgroup]],
        uint3     ntg[[threads_per_threadgroup]]);

template [[host_name("kernel_conv_2d_f16_f32")]]
kernel void kernel_conv_2d<half>(
        constant ggml_metal_kargs_conv_2d & args,
        device const char * weights,
        device const char * src,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        uint3    tgpg[[threadgroups_per_grid]],
        uint3   tpitg[[thread_position_in_threadgroup]],
        uint3     ntg[[threads_per_threadgroup]]);

typedef void (conv_transpose_1d_t)(
        constant ggml_metal_kargs_conv_transpose_1d & args,
        device const float * src0,
        device const float * src1,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        uint3    tgpg[[threadgroups_per_grid]]);

template <typename T>
kernel void kernel_conv_transpose_1d(
        constant ggml_metal_kargs_conv_transpose_1d & args,
        device const     T * src0,
        device const float * src1,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        uint3   tgpg[[threadgroups_per_grid]]) {

    float v = 0.0f;

    for (int64_t c = 0; c < args.IC; c++) {
        const int32_t kernel_offset = c * tgpg[1] * args.K + args.K * tgpig[1];
        const int32_t input_offset = c * args.IL;

        for (int64_t i = 0; i < args.IL; i++) {
            if (tgpig[0] >= i * args.s0 && tgpig[0] < i * args.s0 + args.K) {
                v += src0[kernel_offset + tgpig[0] - i * args.s0] * src1[input_offset + i];
            }
        }
    }

    device float * dst_ptr = (device float *) (dst + tgpig[0] * args.nb0 + tgpig[1] * args.nb1);

    dst_ptr[0] = v;
}

template [[host_name("kernel_conv_transpose_1d_f32_f32")]]
kernel void kernel_conv_transpose_1d<float>(
    constant ggml_metal_kargs_conv_transpose_1d & args,
    device const float * src0,
    device const float * src1,
    device        char * dst,
    uint3   tgpig[[threadgroup_position_in_grid]],
    uint3    tgpg[[threadgroups_per_grid]]);

template [[host_name("kernel_conv_transpose_1d_f16_f32")]]
kernel void kernel_conv_transpose_1d<half>(
    constant ggml_metal_kargs_conv_transpose_1d & args,
    device const half  * src0,
    device const float * src1,
    device        char * dst,
    uint3   tgpig[[threadgroup_position_in_grid]],
    uint3    tgpg[[threadgroups_per_grid]]);


typedef void (conv_transpose_2d_t)(
        constant ggml_metal_kargs_conv_transpose_2d & args,
        device const float * src0,
        device const float * src1,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        uint3    tgpg[[threadgroups_per_grid]]);

template <typename T>
kernel void kernel_conv_transpose_2d(
        constant ggml_metal_kargs_conv_transpose_2d & args,
        device const T * src0,
        device const float * src1,
        device        char * dst,
        threadgroup float * shared_sum [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        uint3   tpitg[[thread_position_in_threadgroup]],
        uint3     ntg[[threads_per_threadgroup]]) {

    const int64_t out_x = tgpig[0];
    const int64_t out_y = tgpig[1];
    const int64_t out_c = tgpig[2];

    const int64_t kw = tpitg[0];
    const int64_t kh = tpitg[1];

    float v = 0.0f;

    for (int64_t in_c = 0; in_c < args.IC; in_c++) {
        int64_t in_y = out_y - kh;

        if (in_y < 0 || in_y % args.s0) continue;

        in_y /= args.s0;

        if (in_y >= args.IH) continue;

        int64_t in_x = out_x - kw;

        if (in_x < 0 || in_x % args.s0) continue;

        in_x /= args.s0;

        if (in_x >= args.IW) continue;

        const int64_t input_idx = (args.IW * args.IH) * in_c + (args.IW) * in_y + in_x;
        const int64_t kernel_idx = (args.KH * args.KW * args.OC) * in_c + (args.KH * args.KW) * out_c + (args.KW) * kh + kw;

        v += (float)src0[kernel_idx] * src1[input_idx];
    }

    const uint tid = tpitg.y * ntg.x + tpitg.x;
    shared_sum[tid] = v;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float total = 0.0f;
        const uint num_threads = ntg.x * ntg.y;
        for (uint i = 0; i < num_threads; i++) {
            total += shared_sum[i];
        }

        device float * dst_ptr = (device float *) (dst + out_x*args.nb0 + out_y * args.nb1 + out_c*args.nb2);
        dst_ptr[0] = total;
    }
}

template [[host_name("kernel_conv_transpose_2d_f32_f32")]]
kernel void kernel_conv_transpose_2d<float>(
    constant ggml_metal_kargs_conv_transpose_2d & args,
    device const float * src0,
    device const float * src1,
    device        char * dst,
    threadgroup float * shared_sum [[threadgroup(0)]],
    uint3   tgpig[[threadgroup_position_in_grid]],
    uint3   tpitg[[thread_position_in_threadgroup]],
    uint3     ntg[[threads_per_threadgroup]]);

template [[host_name("kernel_conv_transpose_2d_f16_f32")]]
kernel void kernel_conv_transpose_2d<half>(
    constant ggml_metal_kargs_conv_transpose_2d & args,
    device const half  * src0,
    device const float * src1,
    device        char * dst,
    threadgroup float * shared_sum [[threadgroup(0)]],
    uint3   tgpig[[threadgroup_position_in_grid]],
    uint3   tpitg[[thread_position_in_threadgroup]],
    uint3     ntg[[threads_per_threadgroup]]);

kernel void kernel_upscale_f32(
    constant ggml_metal_kargs_upscale & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    const int64_t i3 = tgpig.z;
    const int64_t i2 = tgpig.y;
    const int64_t i1 = tgpig.x;

    const int64_t i03 = i3/args.sf3;
    const int64_t i02 = i2/args.sf2;
    const int64_t i01 = i1/args.sf1;

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        const int64_t i00 = i0/args.sf0;

        device const float * src0_ptr = (device const float *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01 + i00*args.nb00);
        device       float * dst_ptr  = (device       float *) (dst  +  i3*args.nb3  +  i2*args.nb2  +  i1*args.nb1  +  i0*args.nb0);

        dst_ptr[0] = src0_ptr[0];
    }
}

kernel void kernel_pad_f32(
    constant ggml_metal_kargs_pad & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    const int64_t i3 = tgpig.z;
    const int64_t i2 = tgpig.y;
    const int64_t i1 = tgpig.x;

    const int64_t i03 = i3;
    const int64_t i02 = i2;
    const int64_t i01 = i1;

    device const float * src0_ptr = (device const float *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device       float * dst_ptr  = (device       float *) (dst  +  i3*args.nb3  +  i2*args.nb2  +  i1*args.nb1);

    if (i1 < args.ne01 && i2 < args.ne02 && i3 < args.ne03) {
        for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
            if (i0 < args.ne00) {
                dst_ptr[i0] = src0_ptr[i0];
            } else {
                dst_ptr[i0] = 0.0f;
            }
        }

        return;
    }

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        dst_ptr[i0] = 0.0f;
    }
}

kernel void kernel_pad_reflect_1d_f32(
    constant   ggml_metal_kargs_pad_reflect_1d & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3  tgpg[[threadgroups_per_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    const int64_t i3 = tgpig.z;
    const int64_t i2 = tgpig.y;
    const int64_t i1 = tgpig.x;

    const int64_t i03 = i3;
    const int64_t i02 = i2;
    const int64_t i01 = i1;

    device const float * src0_ptr = (device const float *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device       float * dst_ptr  = (device       float *) (dst  +  i3*args.nb3  +  i2*args.nb2  +  i1*args.nb1);

    if (i1 < args.ne01 && i2 < args.ne02 && i3 < args.ne03) {
        for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
            if (i0 < args.p0) {
                dst_ptr[i0] = src0_ptr[args.p0 - i0];
            } else if (i0 < args.ne0 - args.p1) {
                dst_ptr[i0] = src0_ptr[i0 - args.p0];
            } else {
                dst_ptr[i0] = src0_ptr[(args.ne0 - args.p1 - args.p0) - (args.p1 + 1 - (args.ne0 - i0)) - 1];
            }
        }
    }
}

kernel void kernel_arange_f32(
    constant   ggml_metal_kargs_arange & args,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    device float * dst_ptr = (device float *) dst;

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        dst_ptr[i0] = args.start + args.step * i0;
    }
}

kernel void kernel_timestep_embedding_f32(
    constant  ggml_metal_kargs_timestep_embedding & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    int i = tgpig.x;
    device float * embed_data = (device float *)(dst + i*args.nb1);

    int half_ = args.dim / 2;
    for (int j = tpitg.x; j < half_; j += ntg.x) {
        float timestep = ((device float *)src0)[i];
        float freq = (float)exp(-log((float)args.max_period) * j / half_);
        float arg = timestep * freq;
        embed_data[j        ] = cos(arg);
        embed_data[j + half_] = sin(arg);
    }

    if (args.dim % 2 != 0 && tpitg.x == 0) {
        embed_data[2 * half_] = 0.f;
    }
}

// bitonic sort implementation following the CUDA kernels as reference
typedef void (argsort_t)(
        constant   ggml_metal_kargs_argsort & args,
        device   const char * src0,
        device      int32_t * dst,
        threadgroup int32_t * shmem_i32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]);

template<ggml_sort_order order>
kernel void kernel_argsort_f32_i32(
        constant   ggml_metal_kargs_argsort & args,
        device   const char * src0,
        device      int32_t * dst,
        threadgroup int32_t * shmem_i32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    // bitonic sort
    const int col = tpitg[0];
    const int ib  = tgpig[0] / args.ne01;

    const int i00 = ib*ntg.x;
    const int i01 = tgpig[0] % args.ne01;
    const int i02 = tgpig[1];
    const int i03 = tgpig[2];

    device const float * src0_row = (device const float *) (src0 + args.nb01*i01 + args.nb02*i02 + args.nb03*i03);

    // initialize indices
    shmem_i32[col] = i00 + col;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 2; k <= ntg.x; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            int ixj = col ^ j;
            if (ixj > col) {
                if ((col & k) == 0) {
                    if (shmem_i32[col] >= args.ne00 ||
                       (shmem_i32[ixj] <  args.ne00 && (order == GGML_SORT_ORDER_ASC ?
                            src0_row[shmem_i32[col]] > src0_row[shmem_i32[ixj]] :
                            src0_row[shmem_i32[col]] < src0_row[shmem_i32[ixj]]))
                    ) {
                        SWAP(shmem_i32[col], shmem_i32[ixj]);
                    }
                } else {
                    if (shmem_i32[ixj] >= args.ne00 ||
                       (shmem_i32[col] <  args.ne00 && (order == GGML_SORT_ORDER_ASC ?
                            src0_row[shmem_i32[col]] < src0_row[shmem_i32[ixj]] :
                            src0_row[shmem_i32[col]] > src0_row[shmem_i32[ixj]]))
                    ) {
                        SWAP(shmem_i32[col], shmem_i32[ixj]);
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const int64_t i0 = ib*args.top_k;

    // copy the result to dst without the padding
    if (i0 + col < args.ne0 && col < args.top_k) {
        dst += i0 + args.ne0*i01 + args.ne0*args.ne1*i02 + args.ne0*args.ne1*args.ne2*i03;

        dst[col] = shmem_i32[col];
    }
}

template [[host_name("kernel_argsort_f32_i32_asc")]]  kernel argsort_t kernel_argsort_f32_i32<GGML_SORT_ORDER_ASC>;
template [[host_name("kernel_argsort_f32_i32_desc")]] kernel argsort_t kernel_argsort_f32_i32<GGML_SORT_ORDER_DESC>;

typedef void (argsort_merge_t)(
        constant   ggml_metal_kargs_argsort_merge & args,
        device const char    * src0,
        device const int32_t * tmp,
        device       int32_t * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]);

template<ggml_sort_order order>
kernel void kernel_argsort_merge_f32_i32(
        constant   ggml_metal_kargs_argsort_merge & args,
        device const char    * src0,
        device const int32_t * tmp,
        device       int32_t * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {

    const int im  = tgpig[0] / args.ne01;
    const int i01 = tgpig[0] % args.ne01;
    const int i02 = tgpig[1];
    const int i03 = tgpig[2];

    const int start = im * (2 * args.len);

    const int len0 = MIN(args.len, MAX(0, args.ne0 - (int)(start)));
    const int len1 = MIN(args.len, MAX(0, args.ne0 - (int)(start + args.len)));

    const int total = len0 + len1;

    device const int32_t * tmp0 = tmp + start
        + i01*args.ne0
        + i02*args.ne0*args.ne01
        + i03*args.ne0*args.ne01*args.ne02;

    device const int32_t * tmp1 = tmp0 + args.len;

    dst += start
        + i01*args.top_k
        + i02*args.top_k*args.ne01
        + i03*args.top_k*args.ne01*args.ne02;

    device const float * src0_row = (device const float *)(src0
        + args.nb01*i01
        + args.nb02*i02
        + args.nb03*i03);

    if (total == 0) {
        return;
    }

    const int chunk = (total + ntg.x - 1) / ntg.x;

    const int k0 = tpitg.x * chunk;
    const int k1 = MIN(MIN(k0 + chunk, total), args.top_k);

    if (k0 >= args.top_k) {
        return;
    }

    if (k0 >= total) {
        return;
    }

    int low  = k0 > len1 ? k0 - len1 : 0;
    int high = MIN(k0, len0);

    // binary-search partition (i, j) such that i + j = k
    while (low < high) {
        const int mid = (low + high) >> 1;

        const int32_t idx0 = tmp0[mid];
        const int32_t idx1 = tmp1[k0 - mid - 1];

        const float val0 = src0_row[idx0];
        const float val1 = src0_row[idx1];

        bool take_left;
        if (order == GGML_SORT_ORDER_ASC) {
            take_left = (val0 <= val1);
        } else {
            take_left = (val0 >= val1);
        }

        if (take_left) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }

    int i = low;
    int j = k0 - i;

    // keep the merge fronts into registers
    int32_t idx0 = 0;
    float   val0 = 0.0f;
    if (i < len0) {
        idx0 = tmp0[i];
        val0 = src0_row[idx0];
    }

    int32_t idx1 = 0;
    float   val1 = 0.0f;
    if (j < len1) {
        idx1 = tmp1[j];
        val1 = src0_row[idx1];
    }

    for (int k = k0; k < k1; ++k) {
        int32_t out_idx;

        if (i >= len0) {
            while (k < k1) {
                dst[k++] = tmp1[j++];
            }
            break;
        } else if (j >= len1) {
            while (k < k1) {
                dst[k++] = tmp0[i++];
            }
            break;
        } else {
            bool take_left;

            if (order == GGML_SORT_ORDER_ASC) {
                take_left = (val0 <= val1);
            } else {
                take_left = (val0 >= val1);
            }

            if (take_left) {
                out_idx = idx0;
                ++i;
                if (i < len0) {
                    idx0 = tmp0[i];
                    val0 = src0_row[idx0];
                }
            } else {
                out_idx = idx1;
                ++j;
                if (j < len1) {
                    idx1 = tmp1[j];
                    val1 = src0_row[idx1];
                }
            }
        }

        dst[k] = out_idx;
    }
}

template [[host_name("kernel_argsort_merge_f32_i32_asc")]]  kernel argsort_merge_t kernel_argsort_merge_f32_i32<GGML_SORT_ORDER_ASC>;
template [[host_name("kernel_argsort_merge_f32_i32_desc")]] kernel argsort_merge_t kernel_argsort_merge_f32_i32<GGML_SORT_ORDER_DESC>;

constant bool FC_flash_attn_ext_pad_has_mask [[function_constant(FC_FLASH_ATTN_EXT_PAD + 0)]];

constant int32_t FC_flash_attn_ext_pad_ncpsg [[function_constant(FC_FLASH_ATTN_EXT_PAD + 25)]];

// pad the last chunk of C elements of k and v into a an extra pad buffer
kernel void kernel_flash_attn_ext_pad(
        constant ggml_metal_kargs_flash_attn_ext_pad & args,
        device const char * k,
        device const char * v,
        device const char * mask,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int32_t C = FC_flash_attn_ext_pad_ncpsg;

    device char * k_pad    = dst;
    device char * v_pad    = k_pad + args.nb11*C*args.ne_12_2*args.ne_12_3;
    device char * mask_pad = v_pad + args.nb21*C*args.ne_12_2*args.ne_12_3;

    const int32_t icp = args.ne11 % C;
    const int32_t ic0 = args.ne11 - icp;

    const int32_t i1 = tgpig[0];
    const int32_t i2 = tgpig[1];
    const int32_t i3 = tgpig[2];

    if (i2 < args.ne_12_2 && i3 < args.ne_12_3) {
        device const char * k_src = k + args.nb11*(ic0 + i1) + args.nb12*i2 + args.nb13*i3;
        device const char * v_src = v + args.nb21*(ic0 + i1) + args.nb22*i2 + args.nb23*i3;

        device char * k_dst = k_pad + args.nb11*i1 + args.nb11*C*i2 + args.nb11*C*args.ne_12_2*i3;
        device char * v_dst = v_pad + args.nb21*i1 + args.nb21*C*i2 + args.nb21*C*args.ne_12_2*i3;

        if (i1 >= icp) {
            // here it is not important the exact value that will be used as we rely on masking out the scores in the attention
            for (uint64_t i = tiitg; i < args.nb11; i += ntg.x) {
                k_dst[i] = 0;
            }
            for (uint64_t i = tiitg; i < args.nb21; i += ntg.x) {
                v_dst[i] = 0;
            }
        } else {
            for (uint64_t i = tiitg; i < args.nb11; i += ntg.x) {
                k_dst[i] = k_src[i];
            }
            for (uint64_t i = tiitg; i < args.nb21; i += ntg.x) {
                v_dst[i] = v_src[i];
            }
        }
    }

    if (FC_flash_attn_ext_pad_has_mask) {
        if (i2 < args.ne32 && i3 < args.ne33) {
            for (int ib = i1; ib < args.ne31; ib += C) {
                device const half * mask_src = (device const half *)(mask      + args.nb31*ib + args.nb32*i2 + args.nb33*i3) + ic0;
                device       half * mask_dst = (device       half *)(mask_pad) + C*ib + C*args.ne31*i2 + C*args.ne31*args.ne32*i3;

                for (int i = tiitg; i < C; i += ntg.x) {
                    if (i >= icp) {
                        mask_dst[i] = -MAXHALF;
                    } else {
                        mask_dst[i] = mask_src[i];
                    }
                }
            }
        }
    }
}

constant int32_t FC_flash_attn_ext_blk_nqptg [[function_constant(FC_FLASH_ATTN_EXT_BLK + 24)]];
constant int32_t FC_flash_attn_ext_blk_ncpsg [[function_constant(FC_FLASH_ATTN_EXT_BLK + 25)]];

// scan the blocks of the mask that are not masked
// 0 -     masked (i.e. full of -INF, skip)
// 1 - not masked (i.e. at least one element of the mask is not -INF)
// 2 - all zero
kernel void kernel_flash_attn_ext_blk(
        constant ggml_metal_kargs_flash_attn_ext_blk & args,
        device const char * mask,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    // block size C x Q
    const int32_t Q = FC_flash_attn_ext_blk_nqptg;
    const int32_t C = FC_flash_attn_ext_blk_ncpsg;

    constexpr short NW  = N_SIMDWIDTH;

    const int32_t i3 = tgpig[2]/args.ne32;
    const int32_t i2 = tgpig[2]%args.ne32;
    const int32_t i1 = tgpig[1];
    const int32_t i0 = tgpig[0];

    char res = (i0*C + C > args.ne30 || i1*Q + Q > args.ne31) ? 1 : 0;

    device const half * mask_src = (device const half *) (mask + (i1*Q)*args.nb31 + i2*args.nb32 + i3*args.nb33) + i0*C + tiisg;

    // detailed check of the elements of the block
    if ((C > NW || Q > 1) && res == 0) {
        half mmin =  MAXHALF;
        half mmax = -MAXHALF;

        FOR_UNROLL (short j = 0; j < Q; ++j) {
            FOR_UNROLL (short ii = 0; ii < C/NW; ++ii) {
                mmin = min(mmin, mask_src[ii*NW]);
                mmax = max(mmax, mask_src[ii*NW]);
            }

            mask_src += args.nb31/2;
        }

        mmin = simd_min(mmin);
        mmax = simd_max(mmax);

        if (mmax > -MAXHALF) {
            if (mmin == 0.0 && mmax == 0.0) {
                res = 2;
            } else {
                res = 1;
            }
        }
    }

    const int32_t nblk1 = ((args.ne01 + Q - 1)/Q);
    const int32_t nblk0 = ((args.ne30 + C - 1)/C);

    if (tiisg == 0) {
        dst[((i3*args.ne32 + i2)*nblk1 + i1)*nblk0 + i0] = res;
    }
}

constant bool FC_flash_attn_ext_has_mask  [[function_constant(FC_FLASH_ATTN_EXT + 0)]];
constant bool FC_flash_attn_ext_has_sinks [[function_constant(FC_FLASH_ATTN_EXT + 1)]];
constant bool FC_flash_attn_ext_has_bias  [[function_constant(FC_FLASH_ATTN_EXT + 2)]];
constant bool FC_flash_attn_ext_has_scap  [[function_constant(FC_FLASH_ATTN_EXT + 3)]];
constant bool FC_flash_attn_ext_has_kvpad [[function_constant(FC_FLASH_ATTN_EXT + 4)]];
constant bool FC_flash_attn_ext_write_f16 [[function_constant(FC_FLASH_ATTN_EXT + 5)]];

constant bool FC_flash_attn_ext_bc_mask [[function_constant(FC_FLASH_ATTN_EXT + 10)]];

//constant float FC_flash_attn_ext_scale         [[function_constant(FC_FLASH_ATTN_EXT + 10)]];
//constant float FC_flash_attn_ext_max_bias      [[function_constant(FC_FLASH_ATTN_EXT + 11)]];
//constant float FC_flash_attn_ext_logit_softcap [[function_constant(FC_FLASH_ATTN_EXT + 12)]];

constant int32_t FC_flash_attn_ext_ns10 [[function_constant(FC_FLASH_ATTN_EXT + 20)]];
constant int32_t FC_flash_attn_ext_ns20 [[function_constant(FC_FLASH_ATTN_EXT + 21)]];
constant int32_t FC_flash_attn_ext_nsg  [[function_constant(FC_FLASH_ATTN_EXT + 22)]];

// ref: https://arxiv.org/pdf/2307.08691.pdf
template<
    typename q_t,     // query types in shared memory
    typename q4_t,
    typename q8x8_t,
    typename k_t,     // key types in shared memory
    typename k4x4_t,
    typename k8x8_t,
    typename v_t,     // value types in shared memory
    typename v4x4_t,
    typename v8x8_t,
    typename qk_t,    // Q*K types
    typename qk8x8_t,
    typename s_t,     // soft-max types
    typename s2_t,
    typename s8x8_t,
    typename o_t,     // attention accumulation types
    typename o4_t,
    typename o8x8_t,
    typename kd4x4_t, // key type in device memory
    short nl_k,
    void (*deq_k)(device const kd4x4_t *, short, thread k4x4_t &),
    typename vd4x4_t, // value type in device memory
    short nl_v,
    void (*deq_v)(device const vd4x4_t *, short, thread v4x4_t &),
    short DK,         // K head size
    short DV,         // V head size
    short Q,          // queries per threadgroup
    short C,          // cache items per threadgroup
    short NSG>        // number of simd groups
void kernel_flash_attn_ext_impl(
        constant ggml_metal_kargs_flash_attn_ext & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * pad,
        device const char * blk,
        device       char * dst,
        threadgroup  half * shmem_f16,
        uint3   tgpig,
        ushort  tiisg,
        ushort  sgitg) {
    const ushort iq3 = tgpig[2];
    const ushort iq2 = tgpig[1];
    const ushort iq1 = tgpig[0]*Q;

#define NS10 (FC_flash_attn_ext_ns10)
#define NS20 (FC_flash_attn_ext_ns20)

    // note: I had some concerns that using this instead of the ugly macros above was affecting performance
    //       need to re-check carefully and if no regressions are observerd - remove the macros
    //       the concerns is that maybe using const variables requires extra registers? but not sure if the compiler
    //         is clever enough to avoid this. unfortunately, using constexpr is not possible with FC
    //const short NS10 = FC_flash_attn_ext_ns10;
    //const short NS20 = FC_flash_attn_ext_ns20;

    constexpr short KV   = 8;

    constexpr short DK4  = DK/4;
    constexpr short DK8  = DK/8;
    constexpr short DK16 = DK/16;
    constexpr short DV4  = DV/4;
  //constexpr short DV8  = DV/8;
    constexpr short DV16 = DV/16;

    constexpr short PV   = PAD2(DV, 64);
    constexpr short PV4  = PV/4;
    constexpr short PV8  = PV/8;
  //constexpr short PV16 = PV/16;

    constexpr short NW  = N_SIMDWIDTH;
    constexpr short NQ  = Q/NSG;
    constexpr short SH  = 2*C; // shared memory per simdgroup (s_t == float)

    constexpr short TS = 2*SH;
    constexpr short T  = DK + 2*PV; // shared memory size per query in (half)

    threadgroup q_t  * sq  = (threadgroup q_t  *) (shmem_f16 + 0*T); // holds the query data
    threadgroup q4_t * sq4 = (threadgroup q4_t *) (shmem_f16 + 0*T); // same as above but in q4_t
    threadgroup o_t  * so  = (threadgroup o_t  *) (shmem_f16 + 0*T + Q*DK); // the result for all queries in 8x8 matrices (the O matrix from the paper)
    threadgroup o4_t * so4 = (threadgroup o4_t *) (shmem_f16 + 0*T + Q*DK);
    threadgroup s_t  * ss  = (threadgroup s_t  *) (shmem_f16 + Q*T); // scratch buffer for attention, mask and diagonal matrix
    threadgroup s2_t * ss2 = (threadgroup s2_t *) (shmem_f16 + Q*T); // same as above but in s2_t

    threadgroup k_t    * sk    = (threadgroup k_t    *) (shmem_f16 + sgitg*(4*16*KV) + Q*T + Q*TS); // scratch buffer to load K in shared memory
    threadgroup k4x4_t * sk4x4 = (threadgroup k4x4_t *) (shmem_f16 + sgitg*(4*16*KV) + Q*T + Q*TS); // same as above but in k4x4_t

    threadgroup v_t    * sv    = (threadgroup v_t    *) (shmem_f16 + sgitg*(4*16*KV) + Q*T + Q*TS); // scratch buffer to load V in shared memory
    threadgroup v4x4_t * sv4x4 = (threadgroup v4x4_t *) (shmem_f16 + sgitg*(4*16*KV) + Q*T + Q*TS); // same as above but in v4x4_t

    // mask storage in shared mem
    threadgroup half2 * sm2 = (threadgroup half2 *) (shmem_f16 + Q*T + 2*C);

    // per-query mask pointers
    device const half2 * pm2[NQ];

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;

        pm2[jj] = (device const half2 *) ((device const char *) mask + (iq1 + j)*args.nb31 + (iq2%args.ne32)*args.nb32 + (iq3%args.ne33)*args.nb33);
    }

    {
        const int32_t nblk1 = ((args.ne01 + Q - 1)/Q);
        const int32_t nblk0 = ((args.ne11 + C - 1)/C);

        blk += (((iq3%args.ne33)*args.ne32 + (iq2%args.ne32))*nblk1 + iq1/Q)*nblk0;
    }

    {
        q += iq1*args.nb01 + iq2*args.nb02 + iq3*args.nb03;

        const short ikv2 = iq2/(args.ne02/args.ne_12_2);
        const short ikv3 = iq3/(args.ne03/args.ne_12_3);

        k += ikv2*args.nb12 + ikv3*args.nb13;
        v += ikv2*args.nb22 + ikv3*args.nb23;
    }

    // load heads from Q to shared memory
    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;

        device const float4 * q4 = (device const float4 *) ((device const char *) q + j*args.nb01);

        for (short i = tiisg; i < DK4; i += NW) {
            if (iq1 + j < args.ne01) {
                sq4[j*DK4 + i] = (q4_t) q4[i];
            } else {
                sq4[j*DK4 + i] = 0;
            }
        }
    }

    // zero out
    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;

        for (short i = tiisg; i < DV4; i += NW) {
            so4[j*PV4 + i] = 0;
        }

        for (short i = tiisg; i < SH; i += NW) {
            ss[j*SH + i] = 0.0f;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    float S[NQ] = { [0 ... NQ-1] = 0.0f };

    {
        float M[NQ] = { [0 ... NQ-1] = -FLT_MAX/2 };

        float slope = 1.0f;

        // ALiBi
        if (FC_flash_attn_ext_has_bias) {
            const short h = iq2;

            const float base = h < args.n_head_log2 ? args.m0 : args.m1;
            const short exph = h < args.n_head_log2 ? h + 1 : 2*(h - args.n_head_log2) + 1;

            slope = pow(base, exph);
        }

        // loop over the KV cache
        // each simdgroup handles blocks of Q rows and C columns
        for (int ic0 = 0; ; ++ic0) {
            int ic = ic0*C;
            if (ic >= args.ne11) {
                break;
            }

            // the last partial chunk uses the pad buffer as source
            if (FC_flash_attn_ext_has_kvpad && ic + C > args.ne11) {
                k    = pad;
                v    = k + args.nb11*C*args.ne_12_2*args.ne_12_3;
                mask = v + args.nb21*C*args.ne_12_2*args.ne_12_3;

                const short ikv2 = iq2/(args.ne02/args.ne_12_2);
                const short ikv3 = iq3/(args.ne03/args.ne_12_3);

                k += (ikv2 + ikv3*args.ne_12_2)*args.nb11*C;
                v += (ikv2 + ikv3*args.ne_12_2)*args.nb21*C;

                if (!FC_flash_attn_ext_has_mask) {
                    threadgroup half * sm = (threadgroup half *) (sm2);

                    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
                        const short j = jj*NSG + sgitg;

                        for (short i = tiisg; i < C; i += NW) {
                            if (ic + i >= args.ne11) {
                                sm[2*j*SH + i] = -MAXHALF;
                            }
                        }
                    }
                } else {
                    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
                        const short j = jj*NSG + sgitg;

                        pm2[jj] = (device const half2 *) ((device const half *) mask +
                                (iq1 + j)*C +
                                (iq2%args.ne32)*(C*args.ne31) +
                                (iq3%args.ne33)*(C*args.ne31*args.ne32));
                    }
                }

                ic = 0;
            }

            char blk_cur = 1;

            // read the mask into shared mem
            if (FC_flash_attn_ext_has_mask) {
                blk_cur = blk[ic0];

                if (blk_cur == 0) {
                    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
                        pm2[jj] += NW;
                    }

                    continue;
                }

                if (blk_cur == 1) {
                    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
                        const short j = jj*NSG + sgitg;

                        if (FC_flash_attn_ext_bc_mask) {
                            sm2[j*SH + tiisg] = (iq1 + j) < args.ne31 ? pm2[jj][tiisg] : half2(-MAXHALF, -MAXHALF);
                        } else {
                            sm2[j*SH + tiisg] = pm2[jj][tiisg];
                        }

                        pm2[jj] += NW;
                    }
                } else if (blk_cur == 2) {
                    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
                        pm2[jj] += NW;
                    }
                }

#if 0
                // note: old -INF block optimization - obsoleted by pre-computing non-masked blocks

                threadgroup_barrier(mem_flags::mem_threadgroup);

                // used to detect blocks full of -INF
                // skip only when the entire threadgroup is masked
                half2 smax2(-MAXHALF/2, -MAXHALF/2);

                FOR_UNROLL (short j = 0; j < Q; ++j) {
                    smax2 = max(smax2, sm2[j*SH + tiisg]);
                }

                smax2 = simd_max(smax2);

                if (max(smax2[0], smax2[1]) <= -MAXHALF/2) {
                    // this barrier is important
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    continue;
                }
#endif
            }

            // Q*K^T
            // this is compile-time check, so it does not have runtime overhead
            if (is_same<kd4x4_t, k4x4_t>::value) {
                // we can read directly from global memory
                device      const k_t * pk = (device const k_t *) (k + ic*args.nb11);
                threadgroup const q_t * pq = sq;
                threadgroup       s_t * ps = ss;

                pk += sgitg*(8*NS10);
                ps += sgitg*(8*1);

                static_assert((C/8) % NSG == 0, "");

                constexpr short NC = (C/8)/NSG;

                FOR_UNROLL (short cc = 0; cc < NC; ++cc) {
                    qk8x8_t mqk = make_filled_simdgroup_matrix<qk_t, 8>((qk_t) 0.0f);

                    if (DK % 16 != 0) {
                        k8x8_t mk;
                        q8x8_t mq;

                        FOR_UNROLL (short i = 0; i < DK8; ++i) {
                            simdgroup_barrier(mem_flags::mem_none);

                            simdgroup_load(mk, pk + 8*i, NS10, 0, true);
                            simdgroup_load(mq, pq + 8*i, DK);

                            simdgroup_barrier(mem_flags::mem_none);

                            simdgroup_multiply_accumulate(mqk, mq, mk, mqk);
                        }
                    } else {
                        k8x8_t mk[2];
                        q8x8_t mq[2];

                        // note: too much unroll can tank the performance for large heads
                        #pragma unroll (MIN(DK8/2, 4*NSG))
                        for (short i = 0; i < DK8/2; ++i) {
                            simdgroup_barrier(mem_flags::mem_none);

                            simdgroup_load(mq[0], pq + 0*8 + 16*i, DK);
                            simdgroup_load(mq[1], pq + 1*8 + 16*i, DK);

                            simdgroup_load(mk[0], pk + 0*8 + 16*i, NS10, 0, true);
                            simdgroup_load(mk[1], pk + 1*8 + 16*i, NS10, 0, true);

                            simdgroup_barrier(mem_flags::mem_none);

                            simdgroup_multiply_accumulate(mqk, mq[0], mk[0], mqk);
                            simdgroup_multiply_accumulate(mqk, mq[1], mk[1], mqk);
                        }
                    }

                    simdgroup_store(mqk, ps, SH, 0, false);

                    pk += 8*(NSG*NS10);
                    ps += 8*(NSG);
                }
            } else {
                // TODO: this is the quantized K cache branch - not optimized yet
                for (short ccc = 0; ccc < (C/8)/NSG; ++ccc) {
                    const short cc = ccc*NSG + sgitg;

                    const short tx = tiisg%4;
                    const short ty = tiisg/4;

                    qk8x8_t mqk = make_filled_simdgroup_matrix<qk_t, 8>((qk_t) 0.0f);

                    for (short ii = 0; ii < DK16; ii += 4) {
                        device const kd4x4_t * pk4x4 = (device const kd4x4_t *) (k + ((ic + 8*cc + ty)*args.nb11));

                        if (DK16%4 == 0) {
                            // the head is evenly divisible by 4*16 = 64, so no need for bound checks
                            {
                                k4x4_t tmp;
                                deq_k(pk4x4 + (ii + tx)/nl_k, (ii + tx)%nl_k, tmp);
                                sk4x4[4*ty + tx] = tmp;
                            }

                            simdgroup_barrier(mem_flags::mem_threadgroup);

                            FOR_UNROLL (short k = 0; k < 4; ++k) {
                                k8x8_t mk;
                                q8x8_t mq;

                                simdgroup_load(mk, sk + 16*k + 0*8, 4*16, 0, true); // transpose
                                simdgroup_load(mq, sq + (2*(ii + k) + 0)*8, DK);
                                simdgroup_multiply_accumulate(mqk, mq, mk, mqk);

                                simdgroup_load(mk, sk + 16*k + 1*8, 4*16, 0, true); // transpose
                                simdgroup_load(mq, sq + (2*(ii + k) + 1)*8, DK);
                                simdgroup_multiply_accumulate(mqk, mq, mk, mqk);
                            }
                        } else {
                            if (ii + tx < DK16) {
                                k4x4_t tmp;
                                deq_k(pk4x4 + (ii + tx)/nl_k, (ii + tx)%nl_k, tmp);
                                sk4x4[4*ty + tx] = tmp;
                            }

                            simdgroup_barrier(mem_flags::mem_threadgroup);

                            for (short k = 0; k < 4 && ii + k < DK16; ++k) {
                                k8x8_t mk;
                                q8x8_t mq;

                                simdgroup_load(mk, sk + 16*k + 0*8, 4*16, 0, true); // transpose
                                simdgroup_load(mq, sq + (2*(ii + k) + 0)*8, DK);
                                simdgroup_multiply_accumulate(mqk, mq, mk, mqk);

                                simdgroup_load(mk, sk + 16*k + 1*8, 4*16, 0, true); // transpose
                                simdgroup_load(mq, sq + (2*(ii + k) + 1)*8, DK);
                                simdgroup_multiply_accumulate(mqk, mq, mk, mqk);
                            }
                        }
                    }

                    simdgroup_store(mqk, ss + 8*cc, SH, 0, false);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            // online softmax
            FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
                const short j = jj*NSG + sgitg;

                const float m = M[jj];

                // scale and apply the logitcap / mask
                float2 s2 = ss2[j*SH/2 + tiisg]*args.scale;

                if (FC_flash_attn_ext_has_scap) {
                    s2 = args.logit_softcap*precise::tanh(s2);
                }

                // mqk = mqk + slope*mask
                if (blk_cur != 2) {
                    if (FC_flash_attn_ext_has_bias) {
                        s2 += s2_t(sm2[j*SH + tiisg])*slope;
                    } else {
                        s2 += s2_t(sm2[j*SH + tiisg]);
                    }
                }

                M[jj] = simd_max(max(M[jj], max(s2[0], s2[1])));

                const float  ms  = exp(m  - M[jj]);
                const float2 vs2 = exp(s2 - M[jj]);

                S[jj] = S[jj]*ms + simd_sum(vs2[0] + vs2[1]);

                // the P matrix from the paper (Q rows, C columns)
                ss2[j*SH/2 + tiisg] = vs2;

                if (DV4 % NW == 0) {
                    FOR_UNROLL (short ii = 0; ii < DV4/NW; ++ii) {
                        const short i = ii*NW + tiisg;

                        so4[j*PV4 + i] *= ms;
                    }
                } else {
                    for (short i = tiisg; i < DV4; i += NW) {
                        so4[j*PV4 + i] *= ms;
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            // O = O + (Q*K^T)*V
            {
                // we can read directly from global memory
                if (is_same<vd4x4_t, v4x4_t>::value) {
                    static_assert(PV8 % NSG == 0, "");

                    constexpr short NO = PV8/NSG;

                    o8x8_t lo[NO];

                    {
                        auto sot = so + 8*sgitg;

                        FOR_UNROLL (short ii = 0; ii < NO; ++ii) {
                            simdgroup_load(lo[ii], sot, PV, 0, false);

                            sot += 8*NSG;
                        }
                    }

                    {
                        device const v_t * pv = (device const v_t *) (v + ic*args.nb21);

                        pv += 8*sgitg;

                        if (DV <= 64) {
                            FOR_UNROLL (short cc = 0; cc < C/8; ++cc) {
                                s8x8_t vs;
                                simdgroup_load(vs, ss + 8*cc, SH, 0, false);

                                FOR_UNROLL (short ii = 0; ii < NO/2; ++ii) {
                                    v8x8_t mv[2];

                                    simdgroup_load(mv[0], pv + 0*NSG + 16*ii*NSG, NS20, 0, false);
                                    simdgroup_load(mv[1], pv + 8*NSG + 16*ii*NSG, NS20, 0, false);

                                    simdgroup_multiply_accumulate(lo[2*ii + 0], vs, mv[0], lo[2*ii + 0]);
                                    simdgroup_multiply_accumulate(lo[2*ii + 1], vs, mv[1], lo[2*ii + 1]);
                                }

                                pv  += 8*NS20;
                            }
                        } else {
                            constexpr short NC = (C/8)/2;

                            FOR_UNROLL (short cc = 0; cc < NC; ++cc) {
                                s8x8_t vs[2];

                                simdgroup_load(vs[0], ss + 16*cc + 0, SH, 0, false);
                                simdgroup_load(vs[1], ss + 16*cc + 8, SH, 0, false);

                                FOR_UNROLL (short ii = 0; ii < NO/2; ++ii) {
                                    v8x8_t mv[4];

                                    simdgroup_load(mv[0], pv + 0*NSG + 16*ii*NSG + 0*8*NS20, NS20, 0, false);
                                    simdgroup_load(mv[1], pv + 8*NSG + 16*ii*NSG + 0*8*NS20, NS20, 0, false);
                                    simdgroup_load(mv[2], pv + 0*NSG + 16*ii*NSG + 1*8*NS20, NS20, 0, false);
                                    simdgroup_load(mv[3], pv + 8*NSG + 16*ii*NSG + 1*8*NS20, NS20, 0, false);

                                    simdgroup_multiply_accumulate(lo[2*ii + 0], vs[0], mv[0], lo[2*ii + 0]);
                                    simdgroup_multiply_accumulate(lo[2*ii + 1], vs[0], mv[1], lo[2*ii + 1]);
                                    simdgroup_multiply_accumulate(lo[2*ii + 0], vs[1], mv[2], lo[2*ii + 0]);
                                    simdgroup_multiply_accumulate(lo[2*ii + 1], vs[1], mv[3], lo[2*ii + 1]);
                                }

                                pv  += 2*8*NS20;
                            }
                        }
                    }

                    {
                        auto sot = so + 8*sgitg;

                        FOR_UNROLL (short ii = 0; ii < NO; ++ii) {
                            simdgroup_store(lo[ii], sot, PV, 0, false);

                            sot += 8*NSG;
                        }
                    }
                } else {
                    // TODO: this is the quantized V cache branch - not optimized yet

                    const short tx = tiisg%4;
                    const short ty = tiisg/4;

                    for (short cc = 0; cc < C/8; ++cc) {
                        s8x8_t vs;
                        simdgroup_load(vs, ss + 8*cc, SH, 0, false);

                        for (short ii = 4*sgitg; ii < DV16; ii += 4*NSG) {
                            device const vd4x4_t * pv4x4 = (device const vd4x4_t *) (v + ((ic + 8*cc + ty)*args.nb21));

                            if (DV16%4 == 0) {
                                // no need for bound checks
                                {
                                    v4x4_t tmp;
                                    deq_v(pv4x4 + (ii + tx)/nl_v, (ii + tx)%nl_v, tmp);
                                    sv4x4[4*ty + tx] = tmp;
                                }

                                simdgroup_barrier(mem_flags::mem_threadgroup);

                                FOR_UNROLL (short k = 0; k < 4; ++k) {
                                    v8x8_t mv[2];
                                    o8x8_t lo[2];

                                    simdgroup_load(mv[0], sv + 16*k + 0*8, 4*16, 0, false);
                                    simdgroup_load(mv[1], sv + 16*k + 1*8, 4*16, 0, false);
                                    simdgroup_load(lo[0], so + 8*(2*(ii + k) + 0), PV, 0, false);
                                    simdgroup_load(lo[1], so + 8*(2*(ii + k) + 1), PV, 0, false);

                                    simdgroup_multiply_accumulate(lo[0], vs, mv[0], lo[0]);
                                    simdgroup_multiply_accumulate(lo[1], vs, mv[1], lo[1]);

                                    simdgroup_store(lo[0], so + 8*(2*(ii + k) + 0), PV, 0, false);
                                    simdgroup_store(lo[1], so + 8*(2*(ii + k) + 1), PV, 0, false);
                                }
                            } else {
                                if (ii + tx < DV16) {
                                    v4x4_t tmp;
                                    deq_v(pv4x4 + (ii + tx)/nl_v, (ii + tx)%nl_v, tmp);
                                    sv4x4[4*ty + tx] = tmp;
                                }

                                simdgroup_barrier(mem_flags::mem_threadgroup);

                                for (short k = 0; k < 4 && ii + k < DV16; ++k) {
                                    v8x8_t mv[2];
                                    o8x8_t lo[2];

                                    simdgroup_load(mv[0], sv + 16*k + 0*8, 4*16, 0, false);
                                    simdgroup_load(mv[1], sv + 16*k + 1*8, 4*16, 0, false);
                                    simdgroup_load(lo[0], so + 8*(2*(ii + k) + 0), PV, 0, false);
                                    simdgroup_load(lo[1], so + 8*(2*(ii + k) + 1), PV, 0, false);

                                    simdgroup_multiply_accumulate(lo[0], vs, mv[0], lo[0]);
                                    simdgroup_multiply_accumulate(lo[1], vs, mv[1], lo[1]);

                                    simdgroup_store(lo[0], so + 8*(2*(ii + k) + 0), PV, 0, false);
                                    simdgroup_store(lo[1], so + 8*(2*(ii + k) + 1), PV, 0, false);
                                }
                            }
                        }
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (FC_flash_attn_ext_has_sinks) {
            FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
                const short j = jj*NSG + sgitg;

                const float m = M[jj];
                const float s = (tiisg == 0 && (iq1 + j) < args.ne01)
                    ? ((device const float *) sinks)[(uint64_t)(iq1 + j) * args.sinks_stride + iq2]
                    : -FLT_MAX/2;

                M[jj] = simd_max(max(M[jj], s));

                const float ms = exp(m - M[jj]);
                const float vs = exp(s - M[jj]);

                S[jj] = S[jj]*ms + simd_sum(vs);

                for (short i = tiisg; i < DV4; i += NW) {
                    so4[j*PV4 + i] *= ms;
                }
            }
        }
    }

    // store to global memory
    for (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;
        if (iq1 + j >= args.ne01) {
            break;
        }

        device float4 * dst4 = (device float4 *) dst + ((uint64_t)iq3*args.ne2*args.ne1 + iq2 + (uint64_t)(iq1 + j)*args.ne1)*DV4;

        const float scale = S[jj] == 0.0 ? 0.0f : 1.0f/S[jj];

        if (DV4 % NW == 0) {
            FOR_UNROLL (short ii = 0; ii < DV4/NW; ++ii) {
                const short i = ii*NW + tiisg;

                dst4[i] = (float4) so4[j*PV4 + i]*scale;
            }
        } else {
            for (short i = tiisg; i < DV4; i += NW) {
                dst4[i] = (float4) so4[j*PV4 + i]*scale;
            }
        }
    }

#undef NS10
#undef NS20
}

#ifdef GGML_METAL_HAS_TENSOR
// Metal 4 NAX FlashAttention (F16 KV cache, Q=16, C=64, NSG=4)
template<int DK, int DV>
kernel void kernel_flash_attn_ext_tensor_f16(
        constant ggml_metal_kargs_flash_attn_ext & args,
        device const char * q,
        device       char * k,
        device       char * v,
        device const char * mask,
        device const char * sinks,
        device       char * pad,
        device const char * blk,
        device       char * dst,
        device       char * dst_f16,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    constexpr short Q   = 16;
    constexpr short C   = 64;
    constexpr short NSG = 4;
    constexpr short NQ  = Q / NSG; // 4
    constexpr short NW  = N_SIMDWIDTH; // 32
    constexpr short DK4 = DK / 4;
    constexpr short DV4 = DV / 4;

    const int NS10 = FC_flash_attn_ext_ns10;
    const int NS20 = FC_flash_attn_ext_ns20;

    threadgroup half  * sq = (threadgroup half  *) shmem;
    threadgroup float * ss = (threadgroup float *) (shmem + Q * DK * sizeof(half));
    threadgroup half  * sp = (threadgroup half  *) ((threadgroup char *) ss + Q * C * sizeof(float));
    threadgroup float * so = (threadgroup float *) ((threadgroup char *) sp + Q * C * sizeof(half));

    threadgroup half4  * sq4 = (threadgroup half4  *) sq;
    threadgroup float2 * ss2 = (threadgroup float2 *) ss;
    threadgroup half2  * sp2 = (threadgroup half2  *) sp;
    threadgroup float4 * so4 = (threadgroup float4 *) so;

    const int iq1 = tgpig[0] * Q;
    const int iq2 = tgpig[1];
    const int iq3 = tgpig[2];

    device const half2 * pm2[NQ];
    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short j = jj * NSG + sgitg;
        pm2[jj] = (device const half2 *) ((device const char *) mask + (uint64_t)(iq1 + j) * args.nb31 + (uint64_t)(iq2 % args.ne32) * args.nb32 + (uint64_t)(iq3 % args.ne33) * args.nb33);
    }

    {
        const int32_t nblk1 = (args.ne01 + Q - 1) / Q;
        const int32_t nblk0 = (args.ne11 + C - 1) / C;
        blk += (((iq3 % args.ne33) * args.ne32 + (iq2 % args.ne32)) * nblk1 + iq1 / Q) * nblk0;
    }

    {
        q += (uint64_t) iq1 * args.nb01 + (uint64_t) iq2 * args.nb02 + (uint64_t) iq3 * args.nb03;
        const short ikv2 = iq2 / (args.ne02 / args.ne_12_2);
        const short ikv3 = iq3 / (args.ne03 / args.ne_12_3);
        k += (uint64_t) ikv2 * args.nb12 + (uint64_t) ikv3 * args.nb13;
        v += (uint64_t) ikv2 * args.nb22 + (uint64_t) ikv3 * args.nb23;
    }

    // Load Q into shared memory as half
    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short j = jj * NSG + sgitg;
        device const float4 * q4 = (device const float4 *) ((device const char *) q + (uint64_t) j * args.nb01);
        for (short i = tiisg; i < DK4; i += NW) {
            sq4[j * DK4 + i] = (iq1 + j < args.ne01) ? half4(q4[i]) : half4(0);
        }
    }

    // Zero O
    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short j = jj * NSG + sgitg;
        for (short i = tiisg; i < DV4; i += NW) {
            so4[j * DV4 + i] = float4(0.0f);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(sq, dextents<int32_t, 2>(DK, Q));
    auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(ss, dextents<int32_t, 2>(C,  Q));
    auto tP = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(sp, dextents<int32_t, 2>(C,  Q));
    auto tO = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(so, dextents<int32_t, 2>(DV, Q));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(Q, C, DK, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<4>> mm_qk;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(Q, DV, C, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm_pv;

    float S[NQ] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float M[NQ] = { -FLT_MAX/2, -FLT_MAX/2, -FLT_MAX/2, -FLT_MAX/2 };

    float slope = 1.0f;
    if (FC_flash_attn_ext_has_bias) {
        const short h = iq2;
        const float base = h < args.n_head_log2 ? args.m0 : args.m1;
        const short exph = h < args.n_head_log2 ? h + 1 : 2 * (h - args.n_head_log2) + 1;
        slope = pow(base, exph);
    }

    for (int ic0 = 0; ; ++ic0) {
        const int ic_orig = ic0 * C;
        if (ic_orig >= args.ne11) {
            break;
        }
        int ic = ic_orig;

        if (FC_flash_attn_ext_has_kvpad && ic_orig + C > args.ne11) {
            k    = pad;
            v    = k + args.nb11 * C * args.ne_12_2 * args.ne_12_3;
            mask = v + args.nb21 * C * args.ne_12_2 * args.ne_12_3;

            const short ikv2 = iq2 / (args.ne02 / args.ne_12_2);
            const short ikv3 = iq3 / (args.ne03 / args.ne_12_3);

            k += (uint64_t)(ikv2 + ikv3 * args.ne_12_2) * args.nb11 * C;
            v += (uint64_t)(ikv2 + ikv3 * args.ne_12_2) * args.nb21 * C;

            if (FC_flash_attn_ext_has_mask) {
                FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
                    const short j = jj * NSG + sgitg;
                    pm2[jj] = (device const half2 *) ((device const half *) mask +
                            (iq1 + j) * C +
                            (iq2 % args.ne32) * (C * args.ne31) +
                            (iq3 % args.ne33) * (C * args.ne31 * args.ne32));
                }
            }
            ic = 0;
        }

        char blk_cur = 1;
        if (FC_flash_attn_ext_has_mask) {
            blk_cur = blk[ic0];
            if (blk_cur == 0) {
                FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
                    pm2[jj] += NW;
                }
                continue;
            }
        }

        // Q * K^T via Metal 4 NAX
        {
            device half * pk = (device half *)(k + (uint64_t) ic * args.nb11);
            auto tK = tensor<device half, dextents<int32_t, 2>, tensor_inline>(pk, dextents<int32_t, 2>(NS10, C));
            auto sQ = tQ.slice(0, 0);
            auto sK = tK.slice(0, 0);
            auto sS = tS.slice(0, 0);
            mm_qk.run(sQ, sK, sS);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax + rescale O + write P (half)
        FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
            const short j = jj * NSG + sgitg;
            const float m = M[jj];

            float2 s2 = ss2[j * (C / 2) + tiisg] * args.scale;

            if (FC_flash_attn_ext_has_scap) {
                s2 = args.logit_softcap * precise::tanh(s2);
            }

            if (FC_flash_attn_ext_has_mask) {
                if (blk_cur != 2) {
                    const half2 mv = (FC_flash_attn_ext_bc_mask && (iq1 + j) >= args.ne31)
                        ? half2(-MAXHALF, -MAXHALF)
                        : pm2[jj][tiisg];
                    if (FC_flash_attn_ext_has_bias) {
                        s2 += float2(mv) * slope;
                    } else {
                        s2 += float2(mv);
                    }
                }
                pm2[jj] += NW;
            } else if (FC_flash_attn_ext_has_kvpad && ic_orig + C > args.ne11) {
                if (ic_orig + 2 * tiisg + 0 >= args.ne11) { s2[0] = -MAXHALF; }
                if (ic_orig + 2 * tiisg + 1 >= args.ne11) { s2[1] = -MAXHALF; }
            }

            M[jj] = simd_max(max(M[jj], max(s2[0], s2[1])));

            const float  ms  = exp(m  - M[jj]);
            const float2 vs2 = exp(s2 - M[jj]);

            S[jj] = S[jj] * ms + simd_sum(vs2[0] + vs2[1]);
            sp2[j * (C / 2) + tiisg] = half2(vs2);

            for (short i = tiisg; i < DV4; i += NW) {
                so4[j * DV4 + i] *= ms;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O += P * V via Metal 4 NAX
        {
            device half * pv = (device half *)(v + (uint64_t) ic * args.nb21);
            auto tV = tensor<device half, dextents<int32_t, 2>, tensor_inline>(pv, dextents<int32_t, 2>(NS20, C));
            auto sP = tP.slice(0, 0);
            auto sV = tV.slice(0, 0);
            auto sO = tO.slice(0, 0);
            mm_pv.run(sP, sV, sO);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (FC_flash_attn_ext_has_sinks) {
        FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
            const short j = jj * NSG + sgitg;
            const float m = M[jj];
            const float s = (tiisg == 0 && (iq1 + j) < args.ne01)
                ? ((device const float *) sinks)[(uint64_t)(iq1 + j) * args.sinks_stride + iq2]
                : -FLT_MAX/2;

            M[jj] = simd_max(max(M[jj], s));

            const float ms = exp(m - M[jj]);
            const float vs = exp(s - M[jj]);

            S[jj] = S[jj] * ms + simd_sum(vs);

            for (short i = tiisg; i < DV4; i += NW) {
                so4[j * DV4 + i] *= ms;
            }
        }
    }

    // Store O / S to dst (and optional direct F16 side-output for O_proj NAX GEMM)
    for (short jj = 0; jj < NQ; ++jj) {
        const short j = jj * NSG + sgitg;
        if (iq1 + j >= args.ne01) {
            break;
        }
        const uint64_t off4 = ((uint64_t) iq3 * args.ne2 * args.ne1 + iq2 + (uint64_t)(iq1 + j) * args.ne1) * DV4;
        device float4 * dst4 = (device float4 *) dst + off4;
        const float inv_s = S[jj] == 0.0f ? 0.0f : 1.0f / S[jj];
        for (short i = tiisg; i < DV4; i += NW) {
            const float4 out4 = so4[j * DV4 + i] * inv_s;
            dst4[i] = out4;
            if (FC_flash_attn_ext_write_f16) {
                ((device half4 *) dst_f16)[off4 + i] = half4(out4);
            }
        }
    }
}

typedef decltype(kernel_flash_attn_ext_tensor_f16<128, 128>) flash_attn_ext_tensor_t;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk64_dv64")]]   kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor_f16< 64,  64>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk80_dv80")]]   kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor_f16< 80,  80>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk96_dv96")]]   kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor_f16< 96,  96>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk112_dv112")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor_f16<112, 112>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk128_dv128")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor_f16<128, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk192_dv128")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor_f16<192, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk256_dv256")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor_f16<256, 256>;
#endif

template<
    typename q_t,     // query types in shared memory
    typename q4_t,
    typename q8x8_t,
    typename k_t,     // key types in shared memory
    typename k4x4_t,
    typename k8x8_t,
    typename v_t,     // value types in shared memory
    typename v4x4_t,
    typename v8x8_t,
    typename qk_t,    // Q*K types
    typename qk8x8_t,
    typename s_t,     // soft-max types
    typename s2_t,
    typename s8x8_t,
    typename o_t,     // attention accumulation types
    typename o4_t,
    typename o8x8_t,
    typename kd4x4_t, // key type in device memory
    short nl_k,
    void (*deq_k)(device const kd4x4_t *, short, thread k4x4_t &),
    typename vd4x4_t, // value type in device memory
    short nl_v,
    void (*deq_v)(device const vd4x4_t *, short, thread v4x4_t &),
    short DK,         // K head size
    short DV,         // V head size
    short Q  = OP_FLASH_ATTN_EXT_NQPTG, // queries per threadgroup
    short C  = OP_FLASH_ATTN_EXT_NCPSG> // cache items per threadgroup
kernel void kernel_flash_attn_ext(
        constant ggml_metal_kargs_flash_attn_ext & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * pad,
        device const char * blk,
        device       char * dst,
        threadgroup  half * shmem_f16 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
#define FWD_TMPL q_t, q4_t, q8x8_t, k_t, k4x4_t, k8x8_t, v_t, v4x4_t, v8x8_t, qk_t, qk8x8_t, s_t, s2_t, s8x8_t, o_t, o4_t, o8x8_t, kd4x4_t, nl_k, deq_k, vd4x4_t, nl_v, deq_v, DK, DV, Q, C
#define FWD_ARGS args, q, k, v, mask, sinks, pad, blk, dst, shmem_f16, tgpig, tiisg, sgitg
    switch (FC_flash_attn_ext_nsg) {
      // note: disabled cases to reduce library load time
      //case 1: kernel_flash_attn_ext_impl<FWD_TMPL, 1>(FWD_ARGS); break;
      //case 2: kernel_flash_attn_ext_impl<FWD_TMPL, 2>(FWD_ARGS); break;
        case 4: kernel_flash_attn_ext_impl<FWD_TMPL, 4>(FWD_ARGS); break;
        case 8: kernel_flash_attn_ext_impl<FWD_TMPL, 8>(FWD_ARGS); break;
    }
#undef FWD_TMPL
#undef FWD_ARGS
}

// TODO: this is quite ugly. in the future these types will be hardcoded in the kernel, but for now keep them as
//       template to be able to explore different combinations
//
#define FA_TYPES \
    half,   half4,     simdgroup_half8x8,  \
    half,   half4x4,   simdgroup_half8x8,  \
    half,   half4x4,   simdgroup_half8x8,  \
    float,             simdgroup_float8x8, \
    float,  float2,    simdgroup_float8x8, \
    float,  float4,    simdgroup_float8x8
    //half,   half4,     simdgroup_half8x8

#define FA_TYPES_BF \
    bfloat, bfloat4,   simdgroup_bfloat8x8, \
    bfloat, bfloat4x4, simdgroup_bfloat8x8, \
    bfloat, bfloat4x4, simdgroup_bfloat8x8, \
    float,             simdgroup_float8x8,  \
    float,  float2,    simdgroup_float8x8,  \
    half,   half4,     simdgroup_half8x8
    //float,  float4,    simdgroup_float8x8

#define FA_TYPES_F32 \
    half,   half4,     simdgroup_half8x8,  \
    float,  float4x4,  simdgroup_float8x8, \
    float,  float4x4,  simdgroup_float8x8, \
    float,             simdgroup_float8x8, \
    float,  float2,    simdgroup_float8x8, \
    float,  float4,    simdgroup_float8x8
    //half,   half4,     simdgroup_half8x8

typedef decltype(kernel_flash_attn_ext<FA_TYPES, half4x4, 1, dequantize_f16, half4x4, 1, dequantize_f16, 64, 64>) flash_attn_ext_t;

template [[host_name("kernel_flash_attn_ext_f32_dk32_dv32"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_F32, float4x4,   1, dequantize_f32,  float4x4,   1, dequantize_f32,  32,  32>;
template [[host_name("kernel_flash_attn_ext_f32_dk40_dv40"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_F32, float4x4,   1, dequantize_f32,  float4x4,   1, dequantize_f32,  40,  40>;
template [[host_name("kernel_flash_attn_ext_f32_dk48_dv48"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_F32, float4x4,   1, dequantize_f32,  float4x4,   1, dequantize_f32,  48,  48>;
template [[host_name("kernel_flash_attn_ext_f32_dk64_dv64"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_F32, float4x4,   1, dequantize_f32,  float4x4,   1, dequantize_f32,  64,  64>;
template [[host_name("kernel_flash_attn_ext_f32_dk72_dv72"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_F32, float4x4,   1, dequantize_f32,  float4x4,   1, dequantize_f32,  72,  72>;
template [[host_name("kernel_flash_attn_ext_f32_dk80_dv80"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_F32, float4x4,   1, dequantize_f32,  float4x4,   1, dequantize_f32,  80,  80>;
template [[host_name("kernel_flash_attn_ext_f32_dk96_dv96"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_F32, float4x4,   1, dequantize_f32,  float4x4,   1, dequantize_f32,  96,  96>;
template [[host_name("kernel_flash_attn_ext_f32_dk112_dv112")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_F32, float4x4,   1, dequantize_f32,  float4x4,   1, dequantize_f32,  112, 112>;
template [[host_name("kernel_flash_attn_ext_f32_dk128_dv128")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_F32, float4x4,   1, dequantize_f32,  float4x4,   1, dequantize_f32,  128, 128>;
template [[host_name("kernel_flash_attn_ext_f32_dk192_dv192")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_F32, float4x4,   1, dequantize_f32,  float4x4,   1, dequantize_f32,  192, 192>;
template [[host_name("kernel_flash_attn_ext_f32_dk192_dv128")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_F32, float4x4,   1, dequantize_f32,  float4x4,   1, dequantize_f32,  192, 128>;
template [[host_name("kernel_flash_attn_ext_f32_dk256_dv256")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_F32, float4x4,   1, dequantize_f32,  float4x4,   1, dequantize_f32,  256, 256>;
template [[host_name("kernel_flash_attn_ext_f32_dk576_dv512")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_F32, float4x4,   1, dequantize_f32,  float4x4,   1, dequantize_f32,  576, 512>;

template [[host_name("kernel_flash_attn_ext_f16_dk32_dv32"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  32,  32>;
template [[host_name("kernel_flash_attn_ext_f16_dk40_dv40"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  40,  40>;
template [[host_name("kernel_flash_attn_ext_f16_dk48_dv48"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  48,  48>;
template [[host_name("kernel_flash_attn_ext_f16_dk64_dv64"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  64,  64>;
template [[host_name("kernel_flash_attn_ext_f16_dk72_dv72"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  72,  72>;
template [[host_name("kernel_flash_attn_ext_f16_dk80_dv80"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  80,  80>;
template [[host_name("kernel_flash_attn_ext_f16_dk96_dv96"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  96,  96>;
template [[host_name("kernel_flash_attn_ext_f16_dk112_dv112")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  112, 112>;
template [[host_name("kernel_flash_attn_ext_f16_dk128_dv128")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  128, 128>;
template [[host_name("kernel_flash_attn_ext_f16_dk192_dv192")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  192, 192>;
template [[host_name("kernel_flash_attn_ext_f16_dk192_dv128")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  192, 128>;
template [[host_name("kernel_flash_attn_ext_f16_dk256_dv256")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  256, 256>;
template [[host_name("kernel_flash_attn_ext_f16_dk576_dv512")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  576, 512>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_flash_attn_ext_bf16_dk32_dv32"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 32,  32>;
template [[host_name("kernel_flash_attn_ext_bf16_dk40_dv40"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 40,  40>;
template [[host_name("kernel_flash_attn_ext_bf16_dk48_dv48"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 48,  48>;
template [[host_name("kernel_flash_attn_ext_bf16_dk64_dv64"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 64,  64>;
template [[host_name("kernel_flash_attn_ext_bf16_dk72_dv72"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 72,  72>;
template [[host_name("kernel_flash_attn_ext_bf16_dk80_dv80"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 80,  80>;
template [[host_name("kernel_flash_attn_ext_bf16_dk96_dv96"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 96,  96>;
template [[host_name("kernel_flash_attn_ext_bf16_dk112_dv112")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 112, 112>;
template [[host_name("kernel_flash_attn_ext_bf16_dk128_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 128, 128>;
template [[host_name("kernel_flash_attn_ext_bf16_dk192_dv192")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 192, 192>;
template [[host_name("kernel_flash_attn_ext_bf16_dk192_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 192, 128>;
template [[host_name("kernel_flash_attn_ext_bf16_dk256_dv256")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 256, 256>;
template [[host_name("kernel_flash_attn_ext_bf16_dk576_dv512")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 576, 512>;
#endif

template [[host_name("kernel_flash_attn_ext_q4_0_dk32_dv32"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q4_0, 2, dequantize_q4_0, block_q4_0, 2, dequantize_q4_0, 32,  32>;
template [[host_name("kernel_flash_attn_ext_q4_0_dk40_dv40"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q4_0, 2, dequantize_q4_0, block_q4_0, 2, dequantize_q4_0, 40,  40>;
template [[host_name("kernel_flash_attn_ext_q4_0_dk48_dv48"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q4_0, 2, dequantize_q4_0, block_q4_0, 2, dequantize_q4_0, 48,  48>;
template [[host_name("kernel_flash_attn_ext_q4_0_dk64_dv64"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q4_0, 2, dequantize_q4_0, block_q4_0, 2, dequantize_q4_0, 64,  64>;
template [[host_name("kernel_flash_attn_ext_q4_0_dk72_dv72"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q4_0, 2, dequantize_q4_0, block_q4_0, 2, dequantize_q4_0, 72,  72>;
template [[host_name("kernel_flash_attn_ext_q4_0_dk80_dv80"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q4_0, 2, dequantize_q4_0, block_q4_0, 2, dequantize_q4_0, 80,  80>;
template [[host_name("kernel_flash_attn_ext_q4_0_dk96_dv96"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q4_0, 2, dequantize_q4_0, block_q4_0, 2, dequantize_q4_0, 96,  96>;
template [[host_name("kernel_flash_attn_ext_q4_0_dk112_dv112")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q4_0, 2, dequantize_q4_0, block_q4_0, 2, dequantize_q4_0, 112, 112>;
template [[host_name("kernel_flash_attn_ext_q4_0_dk128_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q4_0, 2, dequantize_q4_0, block_q4_0, 2, dequantize_q4_0, 128, 128>;
template [[host_name("kernel_flash_attn_ext_q4_0_dk192_dv192")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q4_0, 2, dequantize_q4_0, block_q4_0, 2, dequantize_q4_0, 192, 192>;
template [[host_name("kernel_flash_attn_ext_q4_0_dk192_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q4_0, 2, dequantize_q4_0, block_q4_0, 2, dequantize_q4_0, 192, 128>;
template [[host_name("kernel_flash_attn_ext_q4_0_dk256_dv256")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q4_0, 2, dequantize_q4_0, block_q4_0, 2, dequantize_q4_0, 256, 256>;
template [[host_name("kernel_flash_attn_ext_q4_0_dk576_dv512")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q4_0, 2, dequantize_q4_0, block_q4_0, 2, dequantize_q4_0, 576, 512>;

template [[host_name("kernel_flash_attn_ext_q4_1_dk32_dv32"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q4_1, 2, dequantize_q4_1, block_q4_1, 2, dequantize_q4_1, 32,  32>;
template [[host_name("kernel_flash_attn_ext_q4_1_dk40_dv40"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q4_1, 2, dequantize_q4_1, block_q4_1, 2, dequantize_q4_1, 40,  40>;
template [[host_name("kernel_flash_attn_ext_q4_1_dk48_dv48"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q4_1, 2, dequantize_q4_1, block_q4_1, 2, dequantize_q4_1, 48,  48>;
template [[host_name("kernel_flash_attn_ext_q4_1_dk64_dv64"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q4_1, 2, dequantize_q4_1, block_q4_1, 2, dequantize_q4_1, 64,  64>;
template [[host_name("kernel_flash_attn_ext_q4_1_dk72_dv72"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q4_1, 2, dequantize_q4_1, block_q4_1, 2, dequantize_q4_1, 72,  72>;
template [[host_name("kernel_flash_attn_ext_q4_1_dk80_dv80"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q4_1, 2, dequantize_q4_1, block_q4_1, 2, dequantize_q4_1, 80,  80>;
template [[host_name("kernel_flash_attn_ext_q4_1_dk96_dv96"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q4_1, 2, dequantize_q4_1, block_q4_1, 2, dequantize_q4_1, 96,  96>;
template [[host_name("kernel_flash_attn_ext_q4_1_dk112_dv112")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q4_1, 2, dequantize_q4_1, block_q4_1, 2, dequantize_q4_1, 112, 112>;
template [[host_name("kernel_flash_attn_ext_q4_1_dk128_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q4_1, 2, dequantize_q4_1, block_q4_1, 2, dequantize_q4_1, 128, 128>;
template [[host_name("kernel_flash_attn_ext_q4_1_dk192_dv192")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q4_1, 2, dequantize_q4_1, block_q4_1, 2, dequantize_q4_1, 192, 192>;
template [[host_name("kernel_flash_attn_ext_q4_1_dk192_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q4_1, 2, dequantize_q4_1, block_q4_1, 2, dequantize_q4_1, 192, 128>;
template [[host_name("kernel_flash_attn_ext_q4_1_dk256_dv256")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q4_1, 2, dequantize_q4_1, block_q4_1, 2, dequantize_q4_1, 256, 256>;
template [[host_name("kernel_flash_attn_ext_q4_1_dk576_dv512")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q4_1, 2, dequantize_q4_1, block_q4_1, 2, dequantize_q4_1, 576, 512>;

template [[host_name("kernel_flash_attn_ext_q5_0_dk32_dv32"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q5_0, 2, dequantize_q5_0, block_q5_0, 2, dequantize_q5_0, 32,  32>;
template [[host_name("kernel_flash_attn_ext_q5_0_dk40_dv40"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q5_0, 2, dequantize_q5_0, block_q5_0, 2, dequantize_q5_0, 40,  40>;
template [[host_name("kernel_flash_attn_ext_q5_0_dk48_dv48"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q5_0, 2, dequantize_q5_0, block_q5_0, 2, dequantize_q5_0, 48,  48>;
template [[host_name("kernel_flash_attn_ext_q5_0_dk64_dv64"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q5_0, 2, dequantize_q5_0, block_q5_0, 2, dequantize_q5_0, 64,  64>;
template [[host_name("kernel_flash_attn_ext_q5_0_dk72_dv72"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q5_0, 2, dequantize_q5_0, block_q5_0, 2, dequantize_q5_0, 72,  72>;
template [[host_name("kernel_flash_attn_ext_q5_0_dk80_dv80"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q5_0, 2, dequantize_q5_0, block_q5_0, 2, dequantize_q5_0, 80,  80>;
template [[host_name("kernel_flash_attn_ext_q5_0_dk96_dv96"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q5_0, 2, dequantize_q5_0, block_q5_0, 2, dequantize_q5_0, 96,  96>;
template [[host_name("kernel_flash_attn_ext_q5_0_dk112_dv112")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q5_0, 2, dequantize_q5_0, block_q5_0, 2, dequantize_q5_0, 112, 112>;
template [[host_name("kernel_flash_attn_ext_q5_0_dk128_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q5_0, 2, dequantize_q5_0, block_q5_0, 2, dequantize_q5_0, 128, 128>;
template [[host_name("kernel_flash_attn_ext_q5_0_dk192_dv192")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q5_0, 2, dequantize_q5_0, block_q5_0, 2, dequantize_q5_0, 192, 192>;
template [[host_name("kernel_flash_attn_ext_q5_0_dk192_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q5_0, 2, dequantize_q5_0, block_q5_0, 2, dequantize_q5_0, 192, 128>;
template [[host_name("kernel_flash_attn_ext_q5_0_dk256_dv256")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q5_0, 2, dequantize_q5_0, block_q5_0, 2, dequantize_q5_0, 256, 256>;
template [[host_name("kernel_flash_attn_ext_q5_0_dk576_dv512")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q5_0, 2, dequantize_q5_0, block_q5_0, 2, dequantize_q5_0, 576, 512>;

template [[host_name("kernel_flash_attn_ext_q5_1_dk32_dv32"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q5_1, 2, dequantize_q5_1, block_q5_1, 2, dequantize_q5_1, 32,  32>;
template [[host_name("kernel_flash_attn_ext_q5_1_dk40_dv40"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q5_1, 2, dequantize_q5_1, block_q5_1, 2, dequantize_q5_1, 40,  40>;
template [[host_name("kernel_flash_attn_ext_q5_1_dk48_dv48"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q5_1, 2, dequantize_q5_1, block_q5_1, 2, dequantize_q5_1, 48,  48>;
template [[host_name("kernel_flash_attn_ext_q5_1_dk64_dv64"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q5_1, 2, dequantize_q5_1, block_q5_1, 2, dequantize_q5_1, 64,  64>;
template [[host_name("kernel_flash_attn_ext_q5_1_dk72_dv72"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q5_1, 2, dequantize_q5_1, block_q5_1, 2, dequantize_q5_1, 72,  72>;
template [[host_name("kernel_flash_attn_ext_q5_1_dk80_dv80"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q5_1, 2, dequantize_q5_1, block_q5_1, 2, dequantize_q5_1, 80,  80>;
template [[host_name("kernel_flash_attn_ext_q5_1_dk96_dv96"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q5_1, 2, dequantize_q5_1, block_q5_1, 2, dequantize_q5_1, 96,  96>;
template [[host_name("kernel_flash_attn_ext_q5_1_dk112_dv112")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q5_1, 2, dequantize_q5_1, block_q5_1, 2, dequantize_q5_1, 112, 112>;
template [[host_name("kernel_flash_attn_ext_q5_1_dk128_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q5_1, 2, dequantize_q5_1, block_q5_1, 2, dequantize_q5_1, 128, 128>;
template [[host_name("kernel_flash_attn_ext_q5_1_dk192_dv192")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q5_1, 2, dequantize_q5_1, block_q5_1, 2, dequantize_q5_1, 192, 192>;
template [[host_name("kernel_flash_attn_ext_q5_1_dk192_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q5_1, 2, dequantize_q5_1, block_q5_1, 2, dequantize_q5_1, 192, 128>;
template [[host_name("kernel_flash_attn_ext_q5_1_dk256_dv256")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q5_1, 2, dequantize_q5_1, block_q5_1, 2, dequantize_q5_1, 256, 256>;
template [[host_name("kernel_flash_attn_ext_q5_1_dk576_dv512")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q5_1, 2, dequantize_q5_1, block_q5_1, 2, dequantize_q5_1, 576, 512>;

template [[host_name("kernel_flash_attn_ext_q8_0_dk32_dv32"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q8_0, 2, dequantize_q8_0, block_q8_0, 2, dequantize_q8_0, 32,  32>;
template [[host_name("kernel_flash_attn_ext_q8_0_dk40_dv40"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q8_0, 2, dequantize_q8_0, block_q8_0, 2, dequantize_q8_0, 40,  40>;
template [[host_name("kernel_flash_attn_ext_q8_0_dk48_dv48"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q8_0, 2, dequantize_q8_0, block_q8_0, 2, dequantize_q8_0, 48,  48>;
template [[host_name("kernel_flash_attn_ext_q8_0_dk64_dv64"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q8_0, 2, dequantize_q8_0, block_q8_0, 2, dequantize_q8_0, 64,  64>;
template [[host_name("kernel_flash_attn_ext_q8_0_dk72_dv72"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q8_0, 2, dequantize_q8_0, block_q8_0, 2, dequantize_q8_0, 72,  72>;
template [[host_name("kernel_flash_attn_ext_q8_0_dk80_dv80"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q8_0, 2, dequantize_q8_0, block_q8_0, 2, dequantize_q8_0, 80,  80>;
template [[host_name("kernel_flash_attn_ext_q8_0_dk96_dv96"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q8_0, 2, dequantize_q8_0, block_q8_0, 2, dequantize_q8_0, 96,  96>;
template [[host_name("kernel_flash_attn_ext_q8_0_dk112_dv112")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q8_0, 2, dequantize_q8_0, block_q8_0, 2, dequantize_q8_0, 112, 112>;
template [[host_name("kernel_flash_attn_ext_q8_0_dk128_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q8_0, 2, dequantize_q8_0, block_q8_0, 2, dequantize_q8_0, 128, 128>;
template [[host_name("kernel_flash_attn_ext_q8_0_dk192_dv192")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q8_0, 2, dequantize_q8_0, block_q8_0, 2, dequantize_q8_0, 192, 192>;
template [[host_name("kernel_flash_attn_ext_q8_0_dk192_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q8_0, 2, dequantize_q8_0, block_q8_0, 2, dequantize_q8_0, 192, 128>;
template [[host_name("kernel_flash_attn_ext_q8_0_dk256_dv256")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q8_0, 2, dequantize_q8_0, block_q8_0, 2, dequantize_q8_0, 256, 256>;
template [[host_name("kernel_flash_attn_ext_q8_0_dk576_dv512")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q8_0, 2, dequantize_q8_0, block_q8_0, 2, dequantize_q8_0, 576, 512>;

#undef FA_TYPES
#undef FA_TYPES_BF
#undef FA_TYPES_F32

constant bool FC_flash_attn_ext_vec_has_mask  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 0)]];
constant bool FC_flash_attn_ext_vec_has_sinks [[function_constant(FC_FLASH_ATTN_EXT_VEC + 1)]];
constant bool FC_flash_attn_ext_vec_has_bias  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 2)]];
constant bool FC_flash_attn_ext_vec_has_scap  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 3)]];
constant bool FC_flash_attn_ext_vec_has_kvpad [[function_constant(FC_FLASH_ATTN_EXT_VEC + 4)]];

//constant float FC_flash_attn_ext_vec_scale         [[function_constant(FC_FLASH_ATTN_EXT_VEC + 10)]];
//constant float FC_flash_attn_ext_vec_max_bias      [[function_constant(FC_FLASH_ATTN_EXT_VEC + 11)]];
//constant float FC_flash_attn_ext_vec_logit_softcap [[function_constant(FC_FLASH_ATTN_EXT_VEC + 12)]];

constant int32_t FC_flash_attn_ext_vec_ns10 [[function_constant(FC_FLASH_ATTN_EXT_VEC + 20)]];
constant int32_t FC_flash_attn_ext_vec_ns20 [[function_constant(FC_FLASH_ATTN_EXT_VEC + 21)]];
constant int32_t FC_flash_attn_ext_vec_nsg  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 22)]];
constant int32_t FC_flash_attn_ext_vec_nwg  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 23)]];

template<
    typename q4_t,  // query types in shared memory
    typename k4_t,  // key types in shared memory
    typename v4_t,  // value types in shared memory
    typename qk_t,  // Q*K types
    typename s_t,   // soft-max types
    typename s4_t,
    typename o4_t,  // attention accumulation types
    typename kd4_t, // key type in device memory
    short nl_k,
    void (*deq_k_t4)(device const kd4_t *, short, thread k4_t &),
    typename vd4_t, // value type in device memory
    short nl_v,
    void (*deq_v_t4)(device const vd4_t *, short, thread v4_t &),
    short DK,       // K head size
    short DV,       // V head size
    short NE,       // head elements per thread
    short Q,        // queries per threadgroup
    short C,        // cache items per threadgroup
    short NSG>      // number of simd groups
void kernel_flash_attn_ext_vec_impl(
        constant ggml_metal_kargs_flash_attn_ext_vec & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * pad,
        device       char * dst,
        threadgroup  half * shmem_f16 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    static_assert(DK % 32 == 0, "DK must be divisible by 32");
    static_assert(DV % 32 == 0, "DV must be divisible by 32");

#define NWG  (FC_flash_attn_ext_vec_nwg)

#define NS10 (FC_flash_attn_ext_vec_ns10)
#define NS20 (FC_flash_attn_ext_vec_ns20)

    const short iwg = tgpig[2]%NWG;

    const ushort iq3 = tgpig[2]/NWG;
    const ushort iq2 = tgpig[1];
    const ushort iq1 = tgpig[0];

    constexpr short DK4 = DK/4;
    constexpr short DV4 = DV/4;

    constexpr short PK  = PAD2(DK, 128);
    constexpr short PK4 = PK/4;

    constexpr short PV  = PAD2(DV, 128);
    constexpr short PV4 = PV/4;

    constexpr short NW  = N_SIMDWIDTH;
    constexpr short NL  = NW/NE; // note: this can be adjusted to support different head sizes and simdgroup work loads
    constexpr short SH  = 4*C;   // shared memory per simdgroup

    static_assert(DK4 % NL == 0, "DK4 must be divisible by NL");
    static_assert(DV4 % NL == 0, "DV4 must be divisible by NL");

    const short T = PK + NSG*SH; // shared memory size per query in (half)

  //threadgroup q_t   * sq  = (threadgroup q_t   *) (shmem_f16 +                    0*PK); // holds the query data
    threadgroup q4_t  * sq4 = (threadgroup q4_t  *) (shmem_f16 +                    0*PK); // same as above but in q4_t
    threadgroup s_t   * ss  = (threadgroup s_t   *) (shmem_f16 +   sgitg*SH       + Q*PK); // scratch buffer for attention
    threadgroup s4_t  * ss4 = (threadgroup s4_t  *) (shmem_f16 +   sgitg*SH       + Q*PK); // same as above but in s4_t
    threadgroup half  * sm  = (threadgroup half  *) (shmem_f16 +   sgitg*SH + 2*C + Q*PK); // scratch buffer for mask
    threadgroup o4_t  * so4 = (threadgroup o4_t  *) (shmem_f16 + 2*sgitg*PV       + Q*T);  // scratch buffer for the results

    // store the result for all queries in shared memory (the O matrix from the paper)
    so4 += tiisg;

    {
        q += iq1*args.nb01 + iq2*args.nb02 + iq3*args.nb03;

        const short ikv2 = iq2/(args.ne02/args.ne_12_2);
        const short ikv3 = iq3/(args.ne03/args.ne_12_3);

        k += ikv2*args.nb12 + ikv3*args.nb13;
        v += ikv2*args.nb22 + ikv3*args.nb23;
    }

    // load heads from Q to shared memory
    device const float4 * q4 = (device const float4 *) ((device const char *) q);

    for (short i = tiisg; i < PK4; i += NW) {
        if (iq1 < args.ne01 && i < DK4) {
            sq4[i] = (q4_t) q4[i];
        } else {
            sq4[i] = (q4_t) 0.0f;
        }
    }

    // zero out so
    for (short i = 0; i < DV4/NL; ++i) {
        so4[i*NL] = (o4_t) 0.0f;
    }

    // zero out shared memory SH
    for (short i = tiisg; i < SH/4; i += NW) {
        ss4[i] = (s4_t) 0.0f;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        float S = 0.0f;
        float M = -FLT_MAX/2;

        // thread indices inside the simdgroup
        const short tx = tiisg%NL;
        const short ty = tiisg/NL;

        // pointer to the mask
        device const half * pm = (device const half *) (mask + iq1*args.nb31 + (iq2%args.ne32)*args.nb32 + (iq3%args.ne33)*args.nb33);

        float slope = 1.0f;

        // ALiBi
        if (FC_flash_attn_ext_vec_has_bias) {
            const short h = iq2;

            const float base = h < args.n_head_log2 ? args.m0 : args.m1;
            const short exph = h < args.n_head_log2 ? h + 1 : 2*(h - args.n_head_log2) + 1;

            slope = pow(base, exph);
        }

        // loop over the KV cache
        // each simdgroup handles blocks of Q rows and C columns
        for (int ic0 = iwg*NSG + sgitg; ; ic0 += NWG*NSG) {
            int ic = ic0*C;
            if (ic >= args.ne11) {
                break;
            }

            // the last partial chunk uses the pad buffer as source
            if (FC_flash_attn_ext_vec_has_kvpad && ic + C > args.ne11) {
                k    = pad;
                v    = k + args.nb11*C*args.ne_12_2*args.ne_12_3;
                mask = v + args.nb21*C*args.ne_12_2*args.ne_12_3;

                const short ikv2 = iq2/(args.ne02/args.ne_12_2);
                const short ikv3 = iq3/(args.ne03/args.ne_12_3);

                k += (ikv2 + ikv3*args.ne_12_2)*args.nb11*C;
                v += (ikv2 + ikv3*args.ne_12_2)*args.nb21*C;

                if (!FC_flash_attn_ext_vec_has_mask) {
                    if (ic + tiisg >= args.ne11) {
                        sm[tiisg] = -MAXHALF;
                    }
                } else {
                    pm = (device const half *) (mask) +
                        iq1*C +
                        (iq2%args.ne32)*(C*args.ne31) +
                        (iq3%args.ne33)*(C*args.ne31*args.ne32);
                }

                ic = 0;
            }

            if (FC_flash_attn_ext_vec_has_mask) {
                sm[tiisg] = pm[ic + tiisg];
            }

            // skip -INF blocks
            if (simd_max(sm[tiisg]) == -INFINITY) {
                continue;
            }

            // Q*K^T
            {
                device      const k4_t * pk4 = (device const k4_t *) (k + ic*args.nb11);
                threadgroup const q4_t * pq4 = sq4;

                pk4 += ty*NS10/4 + tx;
                pq4 += tx;

                qk_t mqk[C/NE] = { [ 0 ... C/NE - 1] = 0.0f };

                // each simdgroup processes 1 query and NE (NW/NL) cache elements
                FOR_UNROLL (short cc = 0; cc < C/NE; ++cc) {
                    if (is_same<kd4_t, k4_t>::value) {
                        FOR_UNROLL (short ii = 0; ii < DK4/NL; ++ii) {
                            mqk[cc] += dot((float4) pk4[cc*NE*NS10/4 +  ii*NL], (float4) pq4[ii*NL]);
                        }
                    } else {
                        device const kd4_t * pk = (device const kd4_t *) (k + ((ic + NE*cc + ty)*args.nb11));

                        k4_t mk;

                        FOR_UNROLL (short ii = 0; ii < DK4/NL; ++ii) {
                            const short i = ii*NL + tx;

                            deq_k_t4(pk + i/nl_k, i%nl_k, mk);

                            mqk[cc] += dot((float4) mk, (float4) sq4[i]);
                        }
                    }

                    if (NE == 1) {
                        mqk[cc] = simd_sum(mqk[cc]);
                    } else {
                        // simdgroup reduce (NE = 4)
                        // [ 0 ..  7] -> [ 0]
                        // [ 8 .. 15] -> [ 8]
                        // [16 .. 23] -> [16]
                        // [24 .. 31] -> [24]
                        if (NE <= 1) {
                            mqk[cc] += simd_shuffle_down(mqk[cc], 16);
                        }
                        if (NE <= 2) {
                            mqk[cc] += simd_shuffle_down(mqk[cc],  8);
                        }
                        if (NE <= 4) {
                            mqk[cc] += simd_shuffle_down(mqk[cc],  4);
                        }
                        if (NE <= 8) {
                            mqk[cc] += simd_shuffle_down(mqk[cc],  2);
                        }
                        if (NE <= 16) {
                            mqk[cc] += simd_shuffle_down(mqk[cc],  1);
                        }

                        // broadcast
                        mqk[cc] = simd_shuffle(mqk[cc], NL*ty);
                    }
                }

                if (FC_flash_attn_ext_vec_has_mask &&
                   !FC_flash_attn_ext_vec_has_scap &&
                   !FC_flash_attn_ext_vec_has_bias) {
                    ss[NE*tx + ty] = fma(mqk[tx], args.scale, (qk_t) sm[NE*tx + ty]);
                } else {
                    mqk[tx] *= args.scale;

                    if (FC_flash_attn_ext_vec_has_scap) {
                        mqk[tx] = args.logit_softcap*precise::tanh(mqk[tx]);
                    }

                    if (FC_flash_attn_ext_vec_has_bias) {
                        mqk[tx] += (qk_t) sm[NE*tx + ty]*slope;
                    } else {
                        mqk[tx] += (qk_t) sm[NE*tx + ty];
                    }

                    ss[NE*tx + ty] = mqk[tx];
                }
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);

            // online softmax
            {
                const float m = M;
                const float s = ss[tiisg];

                M = simd_max(max(M, s));

                const float ms = exp(m - M);
                const float vs = exp(s - M);

                S = S*ms + simd_sum(vs);

                // the P matrix from the paper (Q rows, C columns)
                ss[tiisg] = vs;

                // O = diag(ms)*O
                if ((DV4/NL % NW == 0) || ty == 0) {
                    FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                        so4[ii*NL] *= ms;
                    }
                }
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);

            // O = O + (Q*K^T)*V
            {
                o4_t lo[DV4/NL];
                FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                    lo[ii] = 0.0f;
                }

                if (is_same<vd4_t, v4_t>::value) {
                    device const v4_t * pv4 = (device const v4_t *) (v + ic*args.nb21);

                    pv4 += ty*NS20/4 + tx;

                    const auto sst = ss + ty;

                    FOR_UNROLL (short cc = 0; cc < C/NE; ++cc) {
                        FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                            lo[ii] += o4_t(float4(pv4[cc*NE*NS20/4 + ii*NL])*float4(sst[cc*NE]));
                        }
                    }
                } else {
                    FOR_UNROLL (short cc = 0; cc < C/NE; ++cc) {
                        device const vd4_t * pv4 = (device const vd4_t *) (v + ((ic + NE*cc + ty)*args.nb21));

                        FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                            const short i = ii*NL + tx;

                            v4_t mv;
                            deq_v_t4(pv4 + i/nl_v, i%nl_v, mv);

                            lo[ii] += o4_t(float4(mv)*float4(ss[NE*cc + ty]));
                        }
                    }
                }

                FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                    if (NE > 1) {
                        lo[ii][0] += simd_shuffle_down(lo[ii][0], 16);
                        lo[ii][1] += simd_shuffle_down(lo[ii][1], 16);
                        lo[ii][2] += simd_shuffle_down(lo[ii][2], 16);
                        lo[ii][3] += simd_shuffle_down(lo[ii][3], 16);
                    }

                    if (NE > 2) {
                        lo[ii][0] += simd_shuffle_down(lo[ii][0],  8);
                        lo[ii][1] += simd_shuffle_down(lo[ii][1],  8);
                        lo[ii][2] += simd_shuffle_down(lo[ii][2],  8);
                        lo[ii][3] += simd_shuffle_down(lo[ii][3],  8);
                    }

                    if (NE > 4) {
                        lo[ii][0] += simd_shuffle_down(lo[ii][0],  4);
                        lo[ii][1] += simd_shuffle_down(lo[ii][1],  4);
                        lo[ii][2] += simd_shuffle_down(lo[ii][2],  4);
                        lo[ii][3] += simd_shuffle_down(lo[ii][3],  4);
                    }

                    if (NE > 8) {
                        lo[ii][0] += simd_shuffle_down(lo[ii][0],  2);
                        lo[ii][1] += simd_shuffle_down(lo[ii][1],  2);
                        lo[ii][2] += simd_shuffle_down(lo[ii][2],  2);
                        lo[ii][3] += simd_shuffle_down(lo[ii][3],  2);
                    }

                    if (NE > 16) {
                        lo[ii][0] += simd_shuffle_down(lo[ii][0],  1);
                        lo[ii][1] += simd_shuffle_down(lo[ii][1],  1);
                        lo[ii][2] += simd_shuffle_down(lo[ii][2],  1);
                        lo[ii][3] += simd_shuffle_down(lo[ii][3],  1);
                    }
                }

                if ((DV4/NL % NW == 0) || ty == 0) {
                    FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                        so4[ii*NL] += lo[ii];
                    }
                }
            }
        }

        if (FC_flash_attn_ext_vec_has_sinks && sgitg == 0 && iwg == 0) {
            const float m = M;
            const float s = (tiisg == 0 && iq1 < args.ne01)
                ? ((device const float *) sinks)[(uint64_t)iq1 * args.sinks_stride + iq2]
                : -FLT_MAX/2;

            M = simd_max(max(M, s));

            const float ms = exp(m - M);
            const float vs = exp(s - M);

            S = S*ms + simd_sum(vs);

            if ((DV4/NL % NW == 0) || ty == 0) {
                FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                    so4[ii*NL] *= ms;
                }
            }
        }

        // these are needed for reducing the results from the simdgroups (reuse the ss buffer)
        if (tiisg == 0) {
            ss[0] = (s_t) S;
            ss[1] = (s_t) M;
        }
    }

    so4 -= tiisg;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // parallel reduce
    for (short r = NSG/2; r > 0; r >>= 1) {
        if (sgitg < r) {
            const float S0 = ss[           0];
            const float S1 = ss[r*(SH/2) + 0];

            const float M0 = ss[           1];
            const float M1 = ss[r*(SH/2) + 1];

            const float M = max(M0, M1);

            const float ms0 = exp(M0 - M);
            const float ms1 = exp(M1 - M);

            const float S = S0*ms0 + S1*ms1;

            if (tiisg == 0) {
                ss[0] = S;
                ss[1] = M;
            }

            // O_0 = diag(ms0)*O_0 + diag(ms1)*O_1
            for (short i = tiisg; i < DV4; i += NW) {
                so4[i] = so4[i]*ms0 + so4[i + r*PV4]*ms1;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // final rescale with 1/S and store to global memory
    if (sgitg == 0) {
        const int64_t nrows = args.ne3*args.ne2*args.ne1;
        const int64_t rid   = iq3*args.ne2*args.ne1 + iq2 + iq1*args.ne1;

        device float4 * dst4 = (device float4 *) dst;
        device float  * dst1 = (device float  *) dst + nrows*DV*NWG; // the S and M are stored after the results

        const float S = NWG == 1 ? (ss[0] == 0.0f ? 0.0f : 1.0f/ss[0]) : 1.0f;

        // interleave the workgroup data
        for (short i = tiisg; i < DV4; i += NW) {
            dst4[rid*DV4*NWG + NWG*i + iwg] = (float4) so4[i]*S;
        }

        // store S and M
        if (NWG > 1) {
            if (tiisg == 0) {
                dst1[rid*(2*NWG) + 2*iwg + 0] = ss[0];
                dst1[rid*(2*NWG) + 2*iwg + 1] = ss[1];
            }
        }
    }

#undef NWG
#undef NS10
#undef NS20
}

template<
    typename q4_t,  // query types in shared memory
    typename k4_t,  // key types in shared memory
    typename v4_t,  // value types in shared memory
    typename qk_t,  // Q*K types
    typename s_t,   // soft-max types
    typename s4_t,
    typename o4_t,  // attention accumulation types
    typename kd4_t, // key type in device memory
    short nl_k,
    void (*deq_k_t4)(device const kd4_t *, short, thread k4_t &),
    typename vd4_t, // value type in device memory
    short nl_v,
    void (*deq_v_t4)(device const vd4_t *, short, thread v4_t &),
    short DK,       // K head size
    short DV,       // V head size
    short NE = 4,   // head elements per thread
    short Q  = OP_FLASH_ATTN_EXT_VEC_NQPTG,  // queries per threadgroup
    short C  = OP_FLASH_ATTN_EXT_VEC_NCPSG>  // cache items per threadgroup
kernel void kernel_flash_attn_ext_vec(
        constant ggml_metal_kargs_flash_attn_ext_vec & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * pad,
        device       char * dst,
        threadgroup  half * shmem_f16 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
#define FWD_TMPL q4_t, k4_t, v4_t, qk_t, s_t, s4_t, o4_t, kd4_t, nl_k, deq_k_t4, vd4_t, nl_v, deq_v_t4, DK, DV, NE, Q, C
#define FWD_ARGS args, q, k, v, mask, sinks, pad, dst, shmem_f16, tgpig, tiisg, sgitg
    switch (FC_flash_attn_ext_vec_nsg) {
      // note: disabled cases to reduce library load time
        case 1:  kernel_flash_attn_ext_vec_impl<FWD_TMPL,  1>(FWD_ARGS); break;
        case 2:  kernel_flash_attn_ext_vec_impl<FWD_TMPL,  2>(FWD_ARGS); break;
        case 4:  kernel_flash_attn_ext_vec_impl<FWD_TMPL,  4>(FWD_ARGS); break;
      //case 8:  kernel_flash_attn_ext_vec_impl<FWD_TMPL,  8>(FWD_ARGS); break;
      //case 16: kernel_flash_attn_ext_vec_impl<FWD_TMPL, 16>(FWD_ARGS); break;
      //case 32: kernel_flash_attn_ext_vec_impl<FWD_TMPL, 32>(FWD_ARGS); break;
    }
#undef FWD_TMPL
#undef FWD_ARGS
}

// note: I think the s_t can be half instead of float, because the Q*K scaling is done before storing to shared mem
//       in the other (non-vec) kernel, we need s_t to also be float because we scale during the soft_max
//
#define FA_TYPES \
           half4,  \
           half4,  \
           half4,  \
    float,         \
    float, float4, \
           float4

#define FA_TYPES_F32 \
           half4,  \
           float4, \
           float4, \
    float,         \
    float, float4, \
           float4

typedef decltype(kernel_flash_attn_ext_vec<FA_TYPES, half4, 1, dequantize_f16_t4, half4, 1, dequantize_f16_t4, 128, 128, 4>) flash_attn_ext_vec_t;

template [[host_name("kernel_flash_attn_ext_vec_f32_dk32_dv32")]]    kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES_F32, float4,     1, dequantize_f32_t4,  float4,      1, dequantize_f32_t4,  32, 32, 4>;
template [[host_name("kernel_flash_attn_ext_vec_f16_dk32_dv32")]]    kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     half4,      1, dequantize_f16_t4,  half4,       1, dequantize_f16_t4,  32, 32, 4>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_flash_attn_ext_vec_bf16_dk32_dv32")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     bfloat4,    1, dequantize_bf16_t4, bfloat4,     1, dequantize_bf16_t4, 32, 32, 4>;
#endif
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk32_dv32")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 32, 32, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_1_dk32_dv32")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_1, 8, dequantize_q4_1_t4, block_q4_1,  8, dequantize_q4_1_t4, 32, 32, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q5_0_dk32_dv32")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q5_0, 8, dequantize_q5_0_t4, block_q5_0,  8, dequantize_q5_0_t4, 32, 32, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q5_1_dk32_dv32")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q5_1, 8, dequantize_q5_1_t4, block_q5_1,  8, dequantize_q5_1_t4, 32, 32, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk32_dv32")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 32, 32, 4>;

template [[host_name("kernel_flash_attn_ext_vec_f32_dk64_dv64")]]    kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES_F32, float4,     1, dequantize_f32_t4,  float4,      1, dequantize_f32_t4,  64, 64, 2>;
template [[host_name("kernel_flash_attn_ext_vec_f16_dk64_dv64")]]    kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     half4,      1, dequantize_f16_t4,  half4,       1, dequantize_f16_t4,  64, 64, 2>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_flash_attn_ext_vec_bf16_dk64_dv64")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     bfloat4,    1, dequantize_bf16_t4, bfloat4,     1, dequantize_bf16_t4, 64, 64, 2>;
#endif
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk64_dv64")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 64, 64, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_1_dk64_dv64")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_1, 8, dequantize_q4_1_t4, block_q4_1,  8, dequantize_q4_1_t4, 64, 64, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q5_0_dk64_dv64")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q5_0, 8, dequantize_q5_0_t4, block_q5_0,  8, dequantize_q5_0_t4, 64, 64, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q5_1_dk64_dv64")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q5_1, 8, dequantize_q5_1_t4, block_q5_1,  8, dequantize_q5_1_t4, 64, 64, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk64_dv64")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 64, 64, 2>;

template [[host_name("kernel_flash_attn_ext_vec_f32_dk96_dv96")]]    kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES_F32, float4,     1, dequantize_f32_t4,  float4,      1, dequantize_f32_t4,  96, 96, 4>;
template [[host_name("kernel_flash_attn_ext_vec_f16_dk96_dv96")]]    kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     half4,      1, dequantize_f16_t4,  half4,       1, dequantize_f16_t4,  96, 96, 4>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_flash_attn_ext_vec_bf16_dk96_dv96")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     bfloat4,    1, dequantize_bf16_t4, bfloat4,     1, dequantize_bf16_t4, 96, 96, 4>;
#endif
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk96_dv96")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 96, 96, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_1_dk96_dv96")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_1, 8, dequantize_q4_1_t4, block_q4_1,  8, dequantize_q4_1_t4, 96, 96, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q5_0_dk96_dv96")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q5_0, 8, dequantize_q5_0_t4, block_q5_0,  8, dequantize_q5_0_t4, 96, 96, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q5_1_dk96_dv96")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q5_1, 8, dequantize_q5_1_t4, block_q5_1,  8, dequantize_q5_1_t4, 96, 96, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk96_dv96")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 96, 96, 4>;

template [[host_name("kernel_flash_attn_ext_vec_f32_dk128_dv128")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES_F32, float4,     1, dequantize_f32_t4,  float4,      1, dequantize_f32_t4,  128, 128, 1>;
template [[host_name("kernel_flash_attn_ext_vec_f16_dk128_dv128")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     half4,      1, dequantize_f16_t4,  half4,       1, dequantize_f16_t4,  128, 128, 1>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_flash_attn_ext_vec_bf16_dk128_dv128")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     bfloat4,    1, dequantize_bf16_t4, bfloat4,     1, dequantize_bf16_t4, 128, 128, 1>;
#endif
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk128_dv128")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 128, 128, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q4_1_dk128_dv128")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_1, 8, dequantize_q4_1_t4, block_q4_1,  8, dequantize_q4_1_t4, 128, 128, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q5_0_dk128_dv128")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q5_0, 8, dequantize_q5_0_t4, block_q5_0,  8, dequantize_q5_0_t4, 128, 128, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q5_1_dk128_dv128")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q5_1, 8, dequantize_q5_1_t4, block_q5_1,  8, dequantize_q5_1_t4, 128, 128, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk128_dv128")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 128, 128, 1>;

template [[host_name("kernel_flash_attn_ext_vec_f32_dk192_dv192")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES_F32, float4,     1, dequantize_f32_t4,  float4,      1, dequantize_f32_t4,  192, 192, 2>;
template [[host_name("kernel_flash_attn_ext_vec_f16_dk192_dv192")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     half4,      1, dequantize_f16_t4,  half4,       1, dequantize_f16_t4,  192, 192, 2>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_flash_attn_ext_vec_bf16_dk192_dv192")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     bfloat4,    1, dequantize_bf16_t4, bfloat4,     1, dequantize_bf16_t4, 192, 192, 2>;
#endif
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk192_dv192")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 192, 192, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_1_dk192_dv192")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_1, 8, dequantize_q4_1_t4, block_q4_1,  8, dequantize_q4_1_t4, 192, 192, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q5_0_dk192_dv192")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q5_0, 8, dequantize_q5_0_t4, block_q5_0,  8, dequantize_q5_0_t4, 192, 192, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q5_1_dk192_dv192")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q5_1, 8, dequantize_q5_1_t4, block_q5_1,  8, dequantize_q5_1_t4, 192, 192, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk192_dv192")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 192, 192, 2>;

template [[host_name("kernel_flash_attn_ext_vec_f32_dk192_dv128")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES_F32, float4,     1, dequantize_f32_t4,  float4,      1, dequantize_f32_t4,  192, 128, 2>;
template [[host_name("kernel_flash_attn_ext_vec_f16_dk192_dv128")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     half4,      1, dequantize_f16_t4,  half4,       1, dequantize_f16_t4,  192, 128, 2>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_flash_attn_ext_vec_bf16_dk192_dv128")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     bfloat4,    1, dequantize_bf16_t4, bfloat4,     1, dequantize_bf16_t4, 192, 128, 2>;
#endif
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk192_dv128")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 192, 128, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_1_dk192_dv128")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_1, 8, dequantize_q4_1_t4, block_q4_1,  8, dequantize_q4_1_t4, 192, 128, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q5_0_dk192_dv128")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q5_0, 8, dequantize_q5_0_t4, block_q5_0,  8, dequantize_q5_0_t4, 192, 128, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q5_1_dk192_dv128")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q5_1, 8, dequantize_q5_1_t4, block_q5_1,  8, dequantize_q5_1_t4, 192, 128, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk192_dv128")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 192, 128, 2>;

template [[host_name("kernel_flash_attn_ext_vec_f32_dk256_dv256")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES_F32, float4,     1, dequantize_f32_t4,  float4,      1, dequantize_f32_t4,  256, 256, 1>;
template [[host_name("kernel_flash_attn_ext_vec_f16_dk256_dv256")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     half4,      1, dequantize_f16_t4,  half4,       1, dequantize_f16_t4,  256, 256, 1>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_flash_attn_ext_vec_bf16_dk256_dv256")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     bfloat4,    1, dequantize_bf16_t4, bfloat4,     1, dequantize_bf16_t4, 256, 256, 1>;
#endif
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk256_dv256")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 256, 256, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q4_1_dk256_dv256")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_1, 8, dequantize_q4_1_t4, block_q4_1,  8, dequantize_q4_1_t4, 256, 256, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q5_0_dk256_dv256")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q5_0, 8, dequantize_q5_0_t4, block_q5_0,  8, dequantize_q5_0_t4, 256, 256, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q5_1_dk256_dv256")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q5_1, 8, dequantize_q5_1_t4, block_q5_1,  8, dequantize_q5_1_t4, 256, 256, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk256_dv256")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 256, 256, 1>;

template [[host_name("kernel_flash_attn_ext_vec_f32_dk576_dv512")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES_F32, float4,     1, dequantize_f32_t4,  float4,      1, dequantize_f32_t4,  576, 512, 2>;
template [[host_name("kernel_flash_attn_ext_vec_f16_dk576_dv512")]]  kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     half4,      1, dequantize_f16_t4,  half4,       1, dequantize_f16_t4,  576, 512, 2>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_flash_attn_ext_vec_bf16_dk576_dv512")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     bfloat4,    1, dequantize_bf16_t4, bfloat4,     1, dequantize_bf16_t4, 576, 512, 2>;
#endif
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk576_dv512")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 576, 512, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_1_dk576_dv512")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_1, 8, dequantize_q4_1_t4, block_q4_1,  8, dequantize_q4_1_t4, 576, 512, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q5_0_dk576_dv512")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q5_0, 8, dequantize_q5_0_t4, block_q5_0,  8, dequantize_q5_0_t4, 576, 512, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q5_1_dk576_dv512")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q5_1, 8, dequantize_q5_1_t4, block_q5_1,  8, dequantize_q5_1_t4, 576, 512, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q8_0_dk576_dv512")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q8_0, 8, dequantize_q8_0_t4, block_q8_0,  8, dequantize_q8_0_t4, 576, 512, 2>;

#undef FA_TYPES
#undef FA_TYPES_F32

constant int32_t FC_flash_attn_ext_vec_reduce_DV  [[function_constant(FC_FLASH_ATTN_EXT_VEC_REDUCE + 0)]];
constant int32_t FC_flash_attn_ext_vec_reduce_NWG [[function_constant(FC_FLASH_ATTN_EXT_VEC_REDUCE + 1)]];

kernel void kernel_flash_attn_ext_vec_reduce(
        constant ggml_metal_kargs_flash_attn_ext_vec_reduce & args,
        device  const char * htmp,
        device        char * dst,
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
#define NWG (FC_flash_attn_ext_vec_reduce_NWG)
#define DV  (FC_flash_attn_ext_vec_reduce_DV)

    const uint64_t rid = tgpig;

    const short iwg = tiisg;

    device const float  * ss    = (device const float  *) htmp + (uint64_t)args.nrows*DV*NWG;

    float S = ss[rid*(2*NWG) + 2*iwg + 0];
    float M = ss[rid*(2*NWG) + 2*iwg + 1];

    const float m  = simd_max(M);
    const float ms = exp(M - m);

    S = simd_sum(S*ms);
    S = S == 0.0f ? 0.0f : 1.0f/S;

    const short DV4 = DV/4;

    device const float4 * htmp4 = (device const float4 *) htmp + rid*DV4*NWG;
    device       float4 * dst4  = (device       float4 *) dst  + rid*DV4;

    for (short i = sgitg; i < DV4; i += NWG) {
        const float4 v = simd_sum(htmp4[i*NWG + iwg]*ms);

        if (iwg == 0) {
            dst4[i] = v*S;
        }
    }

#undef NWG
#undef DV
}

template<typename T0, typename T1>
kernel void kernel_cpy_t_t(
        constant ggml_metal_kargs_cpy & args,
        device  const char * src0,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i03 = tgpig[2];
    const int i02 = tgpig[1];
    const int i01 = ntg[1] == 1 ? tgpig[0]%args.ne01 : tgpig[0]*ntg[1] + tiitg/ntg[0];
    const int iw0 = ntg[1] == 1 ? tgpig[0]/args.ne01 : 0;
    if (i01 >= args.ne01) {
        return;
    }

    const int64_t n = i03*args.ne02*args.ne01*args.ne00 + i02*args.ne01*args.ne00 + i01*args.ne00;

    const int64_t i3 = n/(args.ne2*args.ne1*args.ne0);
    const int64_t i2 = (n - i3*args.ne2*args.ne1*args.ne0)/(args.ne1*args.ne0);
    const int64_t i1 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0)/args.ne0;
    const int64_t i0 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0 - i1*args.ne0);

    device T1 * dst_data = (device T1 *) (dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1 + i0*args.nb0);

    for (int64_t i00 = iw0*ntg[0] + tiitg%ntg[0]; i00 < args.ne00; ) {
        device const T0 * src = (device T0 *)(src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01 + i00*args.nb00);
        dst_data[i00] = (T1) src[0];
        break;
    }
}

typedef decltype(kernel_cpy_t_t<float, float>) kernel_cpy_t;

kernel void kernel_cpy_f32_f32_flat4(
        constant int64_t & n4,
        device const float4 * src,
        device       float4 * dst,
        uint gid [[thread_position_in_grid]]) {
    const int64_t i = int64_t(gid);
    if (i < n4) {
        dst[i] = src[i];
    }
}

// Coalesced 32x32 shared-memory tiled F32 transpose for CONT(transpose/permute) when axis 1 or 2 is contiguous in src
// Grid: ((N0 + 31)/32, (NC + 31)/32, NA * NB), threadgroup: (32, 8, 1)
kernel void kernel_cpy_f32_transpose_tile(
        constant ggml_metal_kargs_transpose_tile & args,
        device const float * src,
        device       float * dst,
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint3 tid   [[thread_position_in_threadgroup]]) {
    threadgroup float tile[32][33];

    const uint z = tgpig.z;
    const uint a = z % uint(args.NA);
    const uint b = z / uint(args.NA);
    device const float * base_s = src + uint64_t(b) * args.sB + uint64_t(a) * args.sA;
    device       float * base_d = dst + uint64_t(b) * args.dB + uint64_t(a) * args.dA;

    const int tx = int(tid.x);
    const int ty = int(tid.y);
    const int ic_in = int(tgpig.y) * 32 + tx;
    const int i0_in_base = int(tgpig.x) * 32 + ty;
    if (ic_in < args.NC) {
        FOR_UNROLL (int k = 0; k < 32; k += 8) {
            const int i0 = i0_in_base + k;
            if (i0 < args.N0) {
                tile[ty + k][tx] = base_s[uint64_t(i0) * args.s0 + uint64_t(ic_in)];
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int i0_out = int(tgpig.x) * 32 + tx;
    const int ic_out_base = int(tgpig.y) * 32 + ty;
    if (i0_out < args.N0) {
        FOR_UNROLL (int k = 0; k < 32; k += 8) {
            const int ic = ic_out_base + k;
            if (ic < args.NC) {
                base_d[uint64_t(ic) * args.dC + uint64_t(i0_out)] = tile[tx][ty + k];
            }
        }
    }
}

template [[host_name("kernel_cpy_f32_f32")]]   kernel kernel_cpy_t kernel_cpy_t_t<float,   float>;
template [[host_name("kernel_cpy_f32_f16")]]   kernel kernel_cpy_t kernel_cpy_t_t<float,   half>;
template [[host_name("kernel_cpy_f32_i32")]]   kernel kernel_cpy_t kernel_cpy_t_t<float,   int32_t>;
template [[host_name("kernel_cpy_i32_f32")]]   kernel kernel_cpy_t kernel_cpy_t_t<int32_t, float>;
template [[host_name("kernel_cpy_i32_i32")]]   kernel kernel_cpy_t kernel_cpy_t_t<int32_t, int32_t>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_cpy_f32_bf16")]]  kernel kernel_cpy_t kernel_cpy_t_t<float,   bfloat>;
#endif
template [[host_name("kernel_cpy_f16_f32")]]   kernel kernel_cpy_t kernel_cpy_t_t<half,    float>;
template [[host_name("kernel_cpy_f16_f16")]]   kernel kernel_cpy_t kernel_cpy_t_t<half,    half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_cpy_bf16_f32")]]  kernel kernel_cpy_t kernel_cpy_t_t<bfloat,  float>;
template [[host_name("kernel_cpy_bf16_bf16")]] kernel kernel_cpy_t kernel_cpy_t_t<bfloat,  bfloat>;
#endif

template<short QK,
         typename block_q,
         void (*quantize_func)(device const float *, device block_q &)>
kernel void kernel_cpy_f32_q(
        constant ggml_metal_kargs_cpy & args,
        device const char * src0,
        device char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i03 = tgpig[2];
    const int i02 = tgpig[1];
    const int i01 = ntg[1] == 1 ? tgpig[0]%args.ne01 : tgpig[0]*ntg[1] + tiitg/ntg[0];
    const int iw0 = ntg[1] == 1 ? tgpig[0]/args.ne01 : 0;
    if (i01 >= args.ne01) {
        return;
    }

    const int64_t n = i03*args.ne02*args.ne01*args.ne00 + i02*args.ne01*args.ne00 + i01*args.ne00;

    const int64_t i3 = n / (args.ne2*args.ne1*args.ne0);
    const int64_t i2 = (n - i3*args.ne2*args.ne1*args.ne0) / (args.ne1*args.ne0);
    const int64_t i1 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0) / args.ne0;
    const int64_t i0 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0 - i1*args.ne0)/QK;

    device block_q * dst_data = (device block_q *)(dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1 + i0*args.nb0);

    for (int64_t i00 = iw0*ntg[0] + tiitg%ntg[0]; i00 < args.nk0; ) {
        device const float * src = (device const float *)(src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01 + (i00*QK)*args.nb00);

        quantize_func(src, dst_data[i00]);

        break;
    }
}

typedef decltype(kernel_cpy_f32_q<QK8_0,  block_q8_0,  quantize_q8_0>)  cpy_f_q_t;

template [[host_name("kernel_cpy_f32_q8_0")]]   kernel cpy_f_q_t kernel_cpy_f32_q<QK8_0,  block_q8_0,   quantize_q8_0>;
template [[host_name("kernel_cpy_f32_q4_0")]]   kernel cpy_f_q_t kernel_cpy_f32_q<QK4_0,  block_q4_0,   quantize_q4_0>;
template [[host_name("kernel_cpy_f32_q4_1")]]   kernel cpy_f_q_t kernel_cpy_f32_q<QK4_1,  block_q4_1,   quantize_q4_1>;
template [[host_name("kernel_cpy_f32_q5_0")]]   kernel cpy_f_q_t kernel_cpy_f32_q<QK5_0,  block_q5_0,   quantize_q5_0>;
template [[host_name("kernel_cpy_f32_q5_1")]]   kernel cpy_f_q_t kernel_cpy_f32_q<QK5_1,  block_q5_1,   quantize_q5_1>;
template [[host_name("kernel_cpy_f32_iq4_nl")]] kernel cpy_f_q_t kernel_cpy_f32_q<QK4_NL, block_iq4_nl, quantize_iq4_nl>;

template<typename T4x4, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread T4x4 &)>
kernel void kernel_cpy_q_f32(
        constant ggml_metal_kargs_cpy & args,
        device  const char * src0,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i03 = tgpig[2];
    const int i02 = tgpig[1];
    const int i01 = ntg[1] == 1 ? tgpig[0]%args.ne01 : tgpig[0]*ntg[1] + tiitg/ntg[0];
    const int iw0 = ntg[1] == 1 ? tgpig[0]/args.ne01 : 0;
    if (i01 >= args.ne01) {
        return;
    }

    const int64_t n = i03*args.ne02*args.ne01*args.ne00 + i02*args.ne01*args.ne00 + i01*args.ne00;

    const int64_t i3 = n/(args.ne2*args.ne1*args.ne0);
    const int64_t i2 = (n - i3*args.ne2*args.ne1*args.ne0)/(args.ne1*args.ne0);
    const int64_t i1 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0)/args.ne0;
    const int64_t i0 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0 - i1*args.ne0);

    device const block_q * src_data = (device const block_q *)(src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device       T4x4    * dst_data = (device       T4x4    *)(dst  +  i3*args.nb3  +  i2*args.nb2  +  i1*args.nb1 + i0*args.nb0);

    for (int64_t i00 = iw0*ntg[0] + tiitg%ntg[0]; i00 < args.nk0; ) {
        T4x4 temp;
        dequantize_func(src_data + i00/nl, i00%nl, temp);
        dst_data[i00] = temp;

        break;
    }
}

typedef decltype(kernel_cpy_q_f32<float4x4, block_q4_0, 2, dequantize_q4_0>) cpy_q_f_t;

template [[host_name("kernel_cpy_q4_0_f32")]] kernel cpy_q_f_t kernel_cpy_q_f32<float4x4, block_q4_0, 2, dequantize_q4_0>;
template [[host_name("kernel_cpy_q4_1_f32")]] kernel cpy_q_f_t kernel_cpy_q_f32<float4x4, block_q4_1, 2, dequantize_q4_1>;
template [[host_name("kernel_cpy_q5_0_f32")]] kernel cpy_q_f_t kernel_cpy_q_f32<float4x4, block_q5_0, 2, dequantize_q5_0>;
template [[host_name("kernel_cpy_q5_1_f32")]] kernel cpy_q_f_t kernel_cpy_q_f32<float4x4, block_q5_1, 2, dequantize_q5_1>;
template [[host_name("kernel_cpy_q8_0_f32")]] kernel cpy_q_f_t kernel_cpy_q_f32<float4x4, block_q8_0, 2, dequantize_q8_0>;

template [[host_name("kernel_cpy_q4_0_f16")]] kernel cpy_q_f_t kernel_cpy_q_f32<half4x4, block_q4_0, 2, dequantize_q4_0>;
template [[host_name("kernel_cpy_q4_1_f16")]] kernel cpy_q_f_t kernel_cpy_q_f32<half4x4, block_q4_1, 2, dequantize_q4_1>;
template [[host_name("kernel_cpy_q5_0_f16")]] kernel cpy_q_f_t kernel_cpy_q_f32<half4x4, block_q5_0, 2, dequantize_q5_0>;
template [[host_name("kernel_cpy_q5_1_f16")]] kernel cpy_q_f_t kernel_cpy_q_f32<half4x4, block_q5_1, 2, dequantize_q5_1>;
template [[host_name("kernel_cpy_q8_0_f16")]] kernel cpy_q_f_t kernel_cpy_q_f32<half4x4, block_q8_0, 2, dequantize_q8_0>;

kernel void kernel_concat(
    constant ggml_metal_kargs_concat & args,
    device  const char * src0,
    device  const char * src1,
    device        char * dst,
    uint3   tgpig[[threadgroup_position_in_grid]],
    ushort3 tpitg[[thread_position_in_threadgroup]],
    ushort3   ntg[[threads_per_threadgroup]]) {

    const int i3 = tgpig.z;
    const int i2 = tgpig.y;
    const int i1 = tgpig.x;

    int o[4] = {0, 0, 0, 0};
    o[args.dim] = args.dim == 0 ? args.ne00 : (args.dim == 1 ? args.ne01 : (args.dim == 2 ? args.ne02 : args.ne03));

    device const float * x;

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        if (i0 < args.ne00 && i1 < args.ne01 && i2 < args.ne02 && i3 < args.ne03) {
            x = (device const float *)(src0 + (i3       )*args.nb03 + (i2       )*args.nb02 + (i1       )*args.nb01 + (i0       )*args.nb00);
        } else {
            x = (device const float *)(src1 + (i3 - o[3])*args.nb13 + (i2 - o[2])*args.nb12 + (i1 - o[1])*args.nb11 + (i0 - o[0])*args.nb10);
        }

        device float * y = (device float *)(dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1 + i0*args.nb0);

        *y = *x;
    }
}

template<int nr0, typename args_t>
void kernel_mul_mv_q2_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q2_K * x = (device const block_q2_K *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    const short ix = tiisg/8;  // 0...3
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3
    const short is = (8*ir)/16;// 0 or 1

    device const float * y4 = y + ix * QK_K + 128 * iq + 8 * ir;

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+ 0] = y4[i+ 0]; sumy[0] += yl[i+ 0];
            yl[i+ 8] = y4[i+32]; sumy[1] += yl[i+ 8];
            yl[i+16] = y4[i+64]; sumy[2] += yl[i+16];
            yl[i+24] = y4[i+96]; sumy[3] += yl[i+24];
        }

        device const uint8_t  * sc = (device const uint8_t  *)x[ib].scales + 8*iq + is;
        device const uint16_t * qs = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
        device const half     * dh = &x[ib].d;

        for (short row = 0; row < nr0; row++) {
            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};
            for (int i = 0; i < 8; i += 2) {
                acc1[0] += yl[i+ 0] * (qs[i/2] & 0x0003);
                acc2[0] += yl[i+ 1] * (qs[i/2] & 0x0300);
                acc1[1] += yl[i+ 8] * (qs[i/2] & 0x000c);
                acc2[1] += yl[i+ 9] * (qs[i/2] & 0x0c00);
                acc1[2] += yl[i+16] * (qs[i/2] & 0x0030);
                acc2[2] += yl[i+17] * (qs[i/2] & 0x3000);
                acc1[3] += yl[i+24] * (qs[i/2] & 0x00c0);
                acc2[3] += yl[i+25] * (qs[i/2] & 0xc000);
            }
            float dall = dh[0];
            float dmin = dh[1] * 1.f/16.f;
            sumf[row] += dall * ((acc1[0] + 1.f/256.f * acc2[0]) * (sc[0] & 0xF) * 1.f/ 1.f +
                                 (acc1[1] + 1.f/256.f * acc2[1]) * (sc[2] & 0xF) * 1.f/ 4.f +
                                 (acc1[2] + 1.f/256.f * acc2[2]) * (sc[4] & 0xF) * 1.f/16.f +
                                 (acc1[3] + 1.f/256.f * acc2[3]) * (sc[6] & 0xF) * 1.f/64.f) -
                         dmin * (sumy[0] * (sc[0] & 0xF0) + sumy[1] * (sc[2] & 0xF0) + sumy[2] * (sc[4] & 0xF0) + sumy[3] * (sc[6] & 0xF0));

            qs += args.nb01/2;
            sc += args.nb01;
            dh += args.nb01/2;
        }

        y4 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_q2_K_f32")]]
kernel void kernel_mul_mv_q2_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q2_K_f32_impl<N_R0_Q2_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q3_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q3_K * x = (device const block_q3_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float yl[32];

    //const uint16_t kmask1 = 0x3030;
    //const uint16_t kmask2 = 0x0f0f;

    const short tid = tiisg/4;
    const short ix  = tiisg%4;
    const short ip  = tid/4;          // 0 or 1
    const short il  = 2*((tid%4)/2);  // 0 or 2
    const short ir  = tid%2;
    const short l0  = 8*ir;

    // One would think that the Metal compiler would figure out that ip and il can only have
    // 4 possible states, and optimize accordingly. Well, no. It needs help, and we do it
    // with these two tales.
    //
    // Possible masks for the high bit
    const ushort4 mm[4] = {{0x0001, 0x0100, 0x0002, 0x0200},  // ip = 0, il = 0
                           {0x0004, 0x0400, 0x0008, 0x0800},  // ip = 0, il = 2
                           {0x0010, 0x1000, 0x0020, 0x2000},  // ip = 1, il = 0
                           {0x0040, 0x4000, 0x0080, 0x8000}}; // ip = 1, il = 2

    // Possible masks for the low 2 bits
    const int4 qm[2] = {{0x0003, 0x0300, 0x000c, 0x0c00}, {0x0030, 0x3000, 0x00c0, 0xc000}};

    const ushort4 hm = mm[2*ip + il/2];

    const short shift = 2*il;

    const float v1 = il == 0 ? 4.f : 64.f;
    const float v2 = 4.f * v1;

    const uint16_t s_shift1 = 4*ip;
    const uint16_t s_shift2 = s_shift1 + il;

    const short q_offset = 32*ip + l0;
    const short y_offset = 128*ip + 32*il + l0;

    device const float * y1 = yy + ix*QK_K + y_offset;

    uint32_t scales32, aux32;
    thread uint16_t * scales16 = (thread uint16_t *)&scales32;
    thread const int8_t * scales = (thread const int8_t *)&scales32;

    float sumf1[nr0] = {0.f};
    float sumf2[nr0] = {0.f};

    for (int i = ix; i < nb; i += 4) {
        for (short l = 0; l < 8; ++l) {
            yl[l+ 0] = y1[l+ 0];
            yl[l+ 8] = y1[l+16];
            yl[l+16] = y1[l+32];
            yl[l+24] = y1[l+48];
        }

        device const uint16_t * q = (device const uint16_t *)(x[i].qs + q_offset);
        device const uint16_t * h = (device const uint16_t *)(x[i].hmask + l0);
        device const uint16_t * a = (device const uint16_t *)(x[i].scales);
        device const half * dh = &x[i].d;

        for (short row = 0; row < nr0; ++row) {
            const float d_all = (float)dh[0];

            scales16[0] = a[4];
            scales16[1] = a[5];
            aux32 = ((scales32 >> s_shift2) << 4) & 0x30303030;
            scales16[0] = a[il+0];
            scales16[1] = a[il+1];
            scales32 = ((scales32 >> s_shift1) & 0x0f0f0f0f) | aux32;

            float s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0;
            for (short l = 0; l < 8; l += 2) {
                const int32_t qs = q[l/2];
                s1 += yl[l+0] * (qs & qm[il/2][0]);
                s2 += yl[l+1] * (qs & qm[il/2][1]);
                s3 += ((h[l/2] & hm[0]) ? 0.f : yl[l+0]) + ((h[l/2] & hm[1]) ? 0.f : yl[l+1]);
                s4 += yl[l+16] * (qs & qm[il/2][2]);
                s5 += yl[l+17] * (qs & qm[il/2][3]);
                s6 += ((h[l/2] & hm[2]) ? 0.f : yl[l+16]) + ((h[l/2] & hm[3]) ? 0.f : yl[l+17]);
            }
            float d1 = d_all * (s1 + 1.f/256.f * s2 - s3*v1);
            float d2 = d_all * (s4 + 1.f/256.f * s5 - s6*v2);
            sumf1[row] += d1 * (scales[0] - 32);
            sumf2[row] += d2 * (scales[2] - 32);

            s1 = s2 = s3 = s4 = s5 = s6 = 0;
            for (short l = 0; l < 8; l += 2) {
                const int32_t qs = q[l/2+8];
                s1 += yl[l+8] * (qs & qm[il/2][0]);
                s2 += yl[l+9] * (qs & qm[il/2][1]);
                s3 += ((h[l/2+8] & hm[0]) ? 0.f : yl[l+8]) + ((h[l/2+8] & hm[1]) ? 0.f : yl[l+9]);
                s4 += yl[l+24] * (qs & qm[il/2][2]);
                s5 += yl[l+25] * (qs & qm[il/2][3]);
                s6 += ((h[l/2+8] & hm[2]) ? 0.f : yl[l+24]) + ((h[l/2+8] & hm[3]) ? 0.f : yl[l+25]);
            }
            d1 = d_all * (s1 + 1.f/256.f * s2 - s3*v1);
            d2 = d_all * (s4 + 1.f/256.f * s5 - s6*v2);
            sumf1[row] += d1 * (scales[1] - 32);
            sumf2[row] += d2 * (scales[3] - 32);

            q  += args.nb01/2;
            h  += args.nb01/2;
            a  += args.nb01/2;
            dh += args.nb01/2;
        }

        y1 += 4 * QK_K;
    }

    for (int row = 0; row < nr0; ++row) {
        const float sumf = (sumf1[row] + 0.25f * sumf2[row]) / (1 << shift);
        sumf1[row] = simd_sum(sumf);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    if (tiisg == 0) {
        for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
            dst_f32[first_row + row] = sumf1[row];
        }
    }
}

[[host_name("kernel_mul_mv_q3_K_f32")]]
kernel void kernel_mul_mv_q3_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q3_K_f32_impl<N_R0_Q3_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t, bool has_add>
void kernel_mul_mv_q4_K_f32_ex(
        args_t args,
        device const char  * src0,
        device const char  * src1,
        device       char  * dst,
        threadgroup  char  * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg,
        device const float * add_src) {
    const short NSG = has_add ? 2 : FC_mul_mv_nsg;

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short ix = tiisg/8;  // 0...3
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q4_K * x = (device const block_q4_K *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    float yl[16];
    float yh[16];

    float sumf[nr0]={0.f};

    device const float * y4 = y + ix * QK_K + 64 * iq + 8 * ir;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};

        for (short i = 0; i < 8; ++i) {
            yl[i+0] = y4[i+  0]; sumy[0] += yl[i+0];
            yl[i+8] = y4[i+ 32]; sumy[1] += yl[i+8];
            yh[i+0] = y4[i+128]; sumy[2] += yh[i+0];
            yh[i+8] = y4[i+160]; sumy[3] += yh[i+8];
        }

        device const uint16_t * sc = (device const uint16_t *)x[ib].scales + iq;
        device const uint16_t * q1 = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
        device const half     * dh = &x[ib].d;

        for (short row = 0; row < nr0; row++) {
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

            device const uint16_t * q2 = q1 + 32;

            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};

            FOR_UNROLL (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2*i + 0] * (q1[i] & 0x000F);
                acc1[1] += yl[2*i + 1] * (q1[i] & 0x0F00);
                acc1[2] += yl[2*i + 8] * (q1[i] & 0x00F0);
                acc1[3] += yl[2*i + 9] * (q1[i] & 0xF000);
                acc2[0] += yh[2*i + 0] * (q2[i] & 0x000F);
                acc2[1] += yh[2*i + 1] * (q2[i] & 0x0F00);
                acc2[2] += yh[2*i + 8] * (q2[i] & 0x00F0);
                acc2[3] += yh[2*i + 9] * (q2[i] & 0xF000);
            }

            sumf[row] += dh[0] * ((acc1[0] + 1.f/256.f * acc1[1]) * sc8[0] +
                                  (acc1[2] + 1.f/256.f * acc1[3]) * sc8[1] * 1.f/16.f +
                                  (acc2[0] + 1.f/256.f * acc2[1]) * sc8[4] +
                                  (acc2[2] + 1.f/256.f * acc2[3]) * sc8[5] * 1.f/16.f) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += args.nb01/2;
            sc += args.nb01/2;
            dh += args.nb01/2;
        }

        y4 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (int64_t)im*args.ne0*args.ne1 + (int64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = has_add ? (sum_all + add_src[first_row + row]) : sum_all;
        }
    }
}

template<int nr0, typename args_t>
void kernel_mul_mv_q4_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    kernel_mul_mv_q4_K_f32_ex<nr0, args_t, false>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg, nullptr);
}

[[host_name("kernel_mul_mv_q4_K_f32")]]
kernel void kernel_mul_mv_q4_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q4_K_f32_impl<N_R0_Q4_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q5_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q5_K * x = (device const block_q5_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float sumf[nr0]={0.f};

    float yl[16], yh[16];

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short tid = tiisg/4;
    const short ix  = tiisg%4;
    const short iq  = tid/4;
    const short ir  = tid%4;

    const short l0 = 8*ir;
    const short q_offset = 32*iq + l0;
    const short y_offset = 64*iq + l0;

    const uint8_t hm1 = 1u << (2*iq);
    const uint8_t hm2 = hm1 << 1;
    const uint8_t hm3 = hm1 << 4;
    const uint8_t hm4 = hm2 << 4;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    device const float * y1 = yy + ix*QK_K + y_offset;

    for (int i = ix; i < nb; i += 4) {
        device const uint8_t * q1 = x[i].qs + q_offset;
        device const uint8_t * qh = x[i].qh + l0;
        device const half * dh = &x[i].d;
        device const uint16_t * a = (device const uint16_t *)x[i].scales + iq;

        device const float * y2 = y1 + 128;
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short l = 0; l < 8; ++l) {
            yl[l+0] = y1[l+ 0]; sumy[0] += yl[l+0];
            yl[l+8] = y1[l+32]; sumy[1] += yl[l+8];
            yh[l+0] = y2[l+ 0]; sumy[2] += yh[l+0];
            yh[l+8] = y2[l+32]; sumy[3] += yh[l+8];
        }

        for (short row = 0; row < nr0; ++row) {
            device const uint8_t * q2 = q1 + 64;

            sc16[0] = a[0] & kmask1;
            sc16[1] = a[2] & kmask1;
            sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
            sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);

            float4 acc1 = {0.f};
            float4 acc2 = {0.f};
            FOR_UNROLL (short l = 0; l < 8; ++l) {
                uint8_t h = qh[l];
                acc1[0] += yl[l+0] * (q1[l] & 0x0F);
                acc1[1] += yl[l+8] * (q1[l] & 0xF0);
                acc1[2] += yh[l+0] * (q2[l] & 0x0F);
                acc1[3] += yh[l+8] * (q2[l] & 0xF0);
                acc2[0] += h & hm1 ? yl[l+0] : 0.f;
                acc2[1] += h & hm2 ? yl[l+8] : 0.f;
                acc2[2] += h & hm3 ? yh[l+0] : 0.f;
                acc2[3] += h & hm4 ? yh[l+8] : 0.f;
            }

            sumf[row] += dh[0] * (sc8[0] * (acc1[0]      + 16.f*acc2[0]) +
                                  sc8[1] * (acc1[1]/16.f + 16.f*acc2[1]) +
                                  sc8[4] * (acc1[2]      + 16.f*acc2[2]) +
                                  sc8[5] * (acc1[3]/16.f + 16.f*acc2[3])) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += args.nb01;
            qh += args.nb01;
            dh += args.nb01/2;
            a  += args.nb01/2;
        }

        y1 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_q5_K_f32")]]
kernel void kernel_mul_mv_q5_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q5_K_f32_impl<N_R0_Q5_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t, bool has_add>
void kernel_mul_mv_q6_K_f32_ex(
        args_t args,
        device const char  * src0,
        device const char  * src1,
        device       char  * dst,
        threadgroup  char  * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg,
        device const float * add_src) {
    const short NSG = has_add ? 2 : FC_mul_mv_nsg;

    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q6_K * x = (device const block_q6_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float sumf[nr0] = { 0.f };

    float yl[16];

    const short tid = tiisg/2;
    const short ix  = tiisg%2;
    const short ip  = tid/8;         // 0 or 1
    const short il  = tid%8;
    const short l0  = 4*il;
    const short is  = 8*ip + l0/16;

    const short y_offset   = 128*ip + l0;
    const short q_offset_l =  64*ip + l0;
    const short q_offset_h =  32*ip + l0;

    for (int i = ix; i < nb; i += 2) {
        device const uint8_t * q1 = x[i].ql + q_offset_l;
        device const uint8_t * q2 = q1 + 32;
        device const uint8_t * qh = x[i].qh + q_offset_h;
        device const int8_t  * sc = x[i].scales + is;
        device const half    * dh = &x[i].d;

        device const float * y = yy + i * QK_K + y_offset;

        for (short l = 0; l < 4; ++l) {
            yl[4*l + 0] = y[l +  0];
            yl[4*l + 1] = y[l + 32];
            yl[4*l + 2] = y[l + 64];
            yl[4*l + 3] = y[l + 96];
        }

        for (short row = 0; row < nr0; ++row) {
            float4 sums = {0.f, 0.f, 0.f, 0.f};

            FOR_UNROLL (short l = 0; l < 4; ++l) {
                sums[0] += yl[4*l + 0] * ((int8_t)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
                sums[1] += yl[4*l + 1] * ((int8_t)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
                sums[2] += yl[4*l + 2] * ((int8_t)((q1[l]  >> 4) | ((qh[l] & kmask3) << 0)) - 32);
                sums[3] += yl[4*l + 3] * ((int8_t)((q2[l]  >> 4) | ((qh[l] & kmask4) >> 2)) - 32);
            }

            sumf[row] += dh[0] * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]);

            q1 += args.nb01;
            q2 += args.nb01;
            qh += args.nb01;
            sc += args.nb01;
            dh += args.nb01/2;
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = has_add ? (sum_all + add_src[first_row + row]) : sum_all;
        }
    }
}

template<int nr0, typename args_t>
void kernel_mul_mv_q6_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    kernel_mul_mv_q6_K_f32_ex<nr0, args_t, false>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg, nullptr);
}

[[host_name("kernel_mul_mv_q6_K_f32")]]
kernel void kernel_mul_mv_q6_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_impl<N_R0_Q6_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

// ======================= "True" 2-bit

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_xxs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_xxs * x = (device const block_iq2_xxs *) (src0 + offset0);
    device const float         * y = (device const float         *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    const int nb32 = nb * (QK_K / 32);

    threadgroup uint64_t * svalues = (threadgroup uint64_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 256);
    {
        int nval = 4;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2xxs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) ssigns[pos+i] = ksigns_iq2xs[pos+i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int ix = tiisg;

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += 32) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_xxs * xr = x + ibl;
        device const uint16_t * q2 = xr->qs + 4 * ib;
        device const half * dh = &xr->d;

        for (short row = 0; row < nr0; row++) {
            const float db = dh[0];
            device const uint8_t * aux8 = (device const uint8_t *)q2;
            const uint32_t aux32 = q2[2] | (q2[3] << 16);
            const float d = db * (0.5f + (aux32 >> 28));

            float sum = 0;
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + aux8[l]);
                const uint8_t signs = ssigns[(aux32 >> 7*l) & 127];
                for (short j = 0; j < 8; ++j) {
                    sum += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            sumf[row] += d * sum;

            dh += args.nb01/2;
            q2 += args.nb01/2;
        }

        y4 += 32 * 32;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

[[host_name("kernel_mul_mv_iq2_xxs_f32")]]
kernel void kernel_mul_mv_iq2_xxs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_iq2_xxs_f32_impl<N_R0_IQ2_XXS, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_xs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_xs * x = (device const block_iq2_xs *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    const int nb32 = nb * (QK_K / 32);

    threadgroup uint64_t * svalues = (threadgroup uint64_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 512);
    {
        int nval = 8;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2xs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) ssigns[pos+i] = ksigns_iq2xs[pos+i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int ix = tiisg;

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += 32) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_xs * xr = x + ibl;
        device const uint16_t * q2 = xr->qs + 4 * ib;
        device const uint8_t  * sc = xr->scales + ib;
        device const half * dh = &xr->d;

        for (short row = 0; row < nr0; row++) {
            const float db = dh[0];
            const uint8_t ls1 = sc[0] & 0xf;
            const uint8_t ls2 = sc[0] >>  4;
            const float d1 = db * (0.5f + ls1);
            const float d2 = db * (0.5f + ls2);

            float sum1 = 0, sum2 = 0;
            for (short l = 0; l < 2; ++l) {
                const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + (q2[l] & 511));
                const uint8_t signs = ssigns[(q2[l] >> 9)];
                for (short j = 0; j < 8; ++j) {
                    sum1 += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            for (short l = 2; l < 4; ++l) {
                const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + (q2[l] & 511));
                const uint8_t signs = ssigns[(q2[l] >> 9)];
                for (short j = 0; j < 8; ++j) {
                    sum2 += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            sumf[row] += d1 * sum1 + d2 * sum2;

            dh += args.nb01/2;
            q2 += args.nb01/2;
            sc += args.nb01;
        }

        y4 += 32 * 32;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

[[host_name("kernel_mul_mv_iq2_xs_f32")]]
kernel void kernel_mul_mv_iq2_xs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_xs_f32_impl<N_R0_IQ2_XS, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq3_xxs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq3_xxs * x = (device const block_iq3_xxs *) (src0 + offset0);
    device const float         * y = (device const float         *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    const int nb32 = nb * (QK_K / 32);

    threadgroup uint32_t * svalues = (threadgroup uint32_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 256);
    {
        int nval = 4;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq3xxs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) ssigns[pos+i] = ksigns_iq2xs[pos+i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int ix = tiisg;

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += 32) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq3_xxs * xr = x + ibl;
        device const uint8_t  * q3 = xr->qs + 8 * ib;
        device const uint16_t * gas = (device const uint16_t *)(xr->qs + QK_K/4) + 2 * ib;
        device const half * dh = &xr->d;

        for (short row = 0; row < nr0; row++) {
            const float db = dh[0];
            const uint32_t aux32 = gas[0] | (gas[1] << 16);
            const float d = db * (0.5f + (aux32 >> 28));

            float2 sum = {0};
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(svalues + q3[2*l+0]);
                const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(svalues + q3[2*l+1]);
                const uint8_t signs = ssigns[(aux32 >> 7*l) & 127];
                for (short j = 0; j < 4; ++j) {
                    sum[0] += yl[8*l + j + 0] * grid1[j] * (signs & kmask_iq2xs[j+0] ? -1.f : 1.f);
                    sum[1] += yl[8*l + j + 4] * grid2[j] * (signs & kmask_iq2xs[j+4] ? -1.f : 1.f);
                }
            }
            sumf[row] += d * (sum[0] + sum[1]);

            dh  += args.nb01/2;
            q3  += args.nb01;
            gas += args.nb01/2;
        }

        y4 += 32 * 32;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.5f;
        }
    }
}

[[host_name("kernel_mul_mv_iq3_xxs_f32")]]
kernel void kernel_mul_mv_iq3_xxs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_xxs_f32_impl<N_R0_IQ3_XXS, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq3_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq3_s * x = (device const block_iq3_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    const int nb32 = nb * (QK_K / 32);

    threadgroup uint32_t * svalues = (threadgroup uint32_t *) shmem;
    {
        int nval = 8;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq3s_grid[pos + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int ix = tiisg;

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += 32) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq3_s * xr = x + ibl;
        device const uint8_t * qs = xr->qs + 8 * ib;
        device const uint8_t * qh = xr->qh + ib;
        device const uint8_t * sc = xr->scales + (ib/2);
        device const uint8_t * signs = xr->signs + 4 * ib;
        device const half * dh = &xr->d;

        for (short row = 0; row < nr0; row++) {
            const float db = dh[0];
            const float d = db * (1 + 2*((sc[0] >> 4*(ib%2)) & 0xf));

            float2 sum = {0};
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint32_t * table1 = qh[0] & kmask_iq2xs[2*l+0] ? svalues + 256 : svalues;
                const threadgroup uint32_t * table2 = qh[0] & kmask_iq2xs[2*l+1] ? svalues + 256 : svalues;
                const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(table1 + qs[2*l+0]);
                const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(table2 + qs[2*l+1]);
                for (short j = 0; j < 4; ++j) {
                    sum[0] += yl[8*l + j + 0] * grid1[j] * select(1, -1, signs[l] & kmask_iq2xs[j+0]);
                    sum[1] += yl[8*l + j + 4] * grid2[j] * select(1, -1, signs[l] & kmask_iq2xs[j+4]);
                }
            }
            sumf[row] += d * (sum[0] + sum[1]);

            dh    += args.nb01/2;
            qs    += args.nb01;
            qh    += args.nb01;
            sc    += args.nb01;
            signs += args.nb01;
        }

        y4 += 32 * 32;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_iq3_s_f32")]]
kernel void kernel_mul_mv_iq3_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_s_f32_impl<N_R0_IQ3_S, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_s * x = (device const block_iq2_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    const int nb32 = nb * (QK_K / 32);

    //threadgroup uint64_t * svalues = (threadgroup uint64_t *) shmem;
    //{
    //    int nval = 32;
    //    int pos  = (32*sgitg + tiisg)*nval;
    //    for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2s_grid[pos + i];
    //    threadgroup_barrier(mem_flags::mem_threadgroup);
    //}

    const short ix = tiisg;

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += 32) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_s * xr = x + ibl;
        device const uint8_t * qs = xr->qs + 4 * ib;
        device const uint8_t * qh = xr->qh + ib;
        device const uint8_t * sc = xr->scales + ib;
        device const uint8_t * signs = qs + QK_K/8;
        device const half * dh = &xr->d;

        for (short row = 0; row < nr0; row++) {
            const float db = dh[0];
            const float d1 = db * (0.5f + (sc[0] & 0xf));
            const float d2 = db * (0.5f + (sc[0] >>  4));

            float2 sum = {0};
            for (short l = 0; l < 2; ++l) {
                //const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(svalues + (qs[l+0] | ((qh[0] << (8-2*l)) & 0x300)));
                //const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(svalues + (qs[l+2] | ((qh[0] << (4-2*l)) & 0x300)));
                constant uint8_t * grid1 = (constant uint8_t *)(iq2s_grid + (qs[l+0] | ((qh[0] << (8-2*l)) & 0x300)));
                constant uint8_t * grid2 = (constant uint8_t *)(iq2s_grid + (qs[l+2] | ((qh[0] << (4-2*l)) & 0x300)));
                for (short j = 0; j < 8; ++j) {
                    sum[0] += yl[8*l + j +  0] * grid1[j] * select(1, -1, signs[l+0] & kmask_iq2xs[j]);
                    sum[1] += yl[8*l + j + 16] * grid2[j] * select(1, -1, signs[l+2] & kmask_iq2xs[j]);
                }
            }
            sumf[row] += d1 * sum[0] + d2 * sum[1];

            dh    += args.nb01/2;
            qs    += args.nb01;
            qh    += args.nb01;
            sc    += args.nb01;
            signs += args.nb01;
        }

        y4 += 32 * 32;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

[[host_name("kernel_mul_mv_iq2_s_f32")]]
kernel void kernel_mul_mv_iq2_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_s_f32_impl<N_R0_IQ2_S, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq1_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq1_s * x = (device const block_iq1_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    const int nb32 = nb * (QK_K / 32);

    const short ix = tiisg;

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += 32) {
        float sumy = 0;
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
            sumy += yl[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq1_s * xr = x + ibl;
        device const uint8_t  * qs = xr->qs + 4 * ib;
        device const uint16_t * qh = xr->qh + ib;
        device const half     * dh = &xr->d;

        for (short row = 0; row < nr0; row++) {
            constant uint8_t * grid1 = (constant uint8_t *)(iq1s_grid_gpu + (qs[0] | ((qh[0] << 8) & 0x700)));
            constant uint8_t * grid2 = (constant uint8_t *)(iq1s_grid_gpu + (qs[1] | ((qh[0] << 5) & 0x700)));
            constant uint8_t * grid3 = (constant uint8_t *)(iq1s_grid_gpu + (qs[2] | ((qh[0] << 2) & 0x700)));
            constant uint8_t * grid4 = (constant uint8_t *)(iq1s_grid_gpu + (qs[3] | ((qh[0] >> 1) & 0x700)));

            float sum = 0;
            for (short j = 0; j < 4; ++j) {
                sum += yl[j+ 0] * (grid1[j] & 0xf) + yl[j+ 4] * (grid1[j] >> 4)
                     + yl[j+ 8] * (grid2[j] & 0xf) + yl[j+12] * (grid2[j] >> 4)
                     + yl[j+16] * (grid3[j] & 0xf) + yl[j+20] * (grid3[j] >> 4)
                     + yl[j+24] * (grid4[j] & 0xf) + yl[j+28] * (grid4[j] >> 4);
            }
            sumf[row] += (float)dh[0] * (sum + sumy * (qh[0] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA)) * (2*((qh[0] >> 12) & 7) + 1);

            dh += args.nb01/2;
            qs += args.nb01;
            qh += args.nb01/2;
        }

        y4 += 32 * 32;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_iq1_s_f32")]]
kernel void kernel_mul_mv_iq1_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_s_f32_impl<N_R0_IQ1_S, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq1_m_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq1_m * x = (device const block_iq1_m *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    const int nb32 = nb * (QK_K / 32);

    const short ix = tiisg;

    device const float * y4 = y + 32 * ix;

    iq1m_scale_t scale;

    for (int ib32 = ix; ib32 < nb32; ib32 += 32) {
        float4 sumy = {0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+ 0] = y4[i+ 0]; sumy[0] += yl[i+ 0];
            yl[i+ 8] = y4[i+ 8]; sumy[1] += yl[i+ 8];
            yl[i+16] = y4[i+16]; sumy[2] += yl[i+16];
            yl[i+24] = y4[i+24]; sumy[3] += yl[i+24];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq1_m * xr = x + ibl;
        device const uint8_t  * qs = xr->qs + 4 * ib;
        device const uint8_t  * qh = xr->qh + 2 * ib;
        device const uint16_t * sc = (device const uint16_t *)xr->scales;

        for (short row = 0; row < nr0; row++) {
            scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);

            constant uint8_t * grid1 = (constant uint8_t *)(iq1s_grid_gpu + (qs[0] | ((qh[0] << 8) & 0x700)));
            constant uint8_t * grid2 = (constant uint8_t *)(iq1s_grid_gpu + (qs[1] | ((qh[0] << 4) & 0x700)));
            constant uint8_t * grid3 = (constant uint8_t *)(iq1s_grid_gpu + (qs[2] | ((qh[1] << 8) & 0x700)));
            constant uint8_t * grid4 = (constant uint8_t *)(iq1s_grid_gpu + (qs[3] | ((qh[1] << 4) & 0x700)));

            float2 sum = {0.f};
            for (short j = 0; j < 4; ++j) {
                sum[0] += yl[j+ 0] * (grid1[j] & 0xf) + yl[j+ 4] * (grid1[j] >> 4)
                        + yl[j+ 8] * (grid2[j] & 0xf) + yl[j+12] * (grid2[j] >> 4);
                sum[1] += yl[j+16] * (grid3[j] & 0xf) + yl[j+20] * (grid3[j] >> 4)
                        + yl[j+24] * (grid4[j] & 0xf) + yl[j+28] * (grid4[j] >> 4);
            }
            const float delta1 = sumy[0] * (qh[0] & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA) + sumy[1] * (qh[0] & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);
            const float delta2 = sumy[2] * (qh[1] & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA) + sumy[3] * (qh[1] & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);

            sumf[row] += (float)scale.f16 * ((sum[0] + delta1) * (2*((sc[ib/2] >> (6*(ib%2)+0)) & 7) + 1) +
                                             (sum[1] + delta2) * (2*((sc[ib/2] >> (6*(ib%2)+3)) & 7) + 1));

            sc += args.nb01/2;
            qs += args.nb01;
            qh += args.nb01;
        }

        y4 += 32 * 32;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_iq1_m_f32")]]
kernel void kernel_mul_mv_iq1_m_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_m_f32_impl<N_R0_IQ1_M, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int NR0, typename args_t>
void kernel_mul_mv_iq4_nl_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq4_nl * x = (device const block_iq4_nl *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    const int nb   = args.ne00/QK4_NL;
    const int ns01 = args.nb01/args.nb00;

    const short ix = tiisg/2;  // 0...15
    const short it = tiisg%2;  // 0 or 1

    shmem_f32[tiisg] = kvalues_iq4nl_f[tiisg%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK4_NL + it*8;

    uint32_t aux32[2];
    thread const uint8_t * q8 = (thread const uint8_t *)aux32;

    float4 qf1, qf2;

    // [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += 16) {
        device const float4 * y4 = (device const float4 *)yb;
        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        for (short row = 0; row < NR0; row++) {
            device const block_iq4_nl & xb = x[row*ns01 + ib];
            device const uint16_t * q4 = (device const uint16_t *)(xb.qs + 8*it);

            float4 acc1 = {0.f}, acc2 = {0.f};

            aux32[0] = q4[0] | (q4[1] << 16);
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[0] * qf1;
            acc2 += yl[1] * qf2;

            aux32[0] = q4[2] | (q4[3] << 16);
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[2] * qf1;
            acc2 += yl[3] * qf2;

            acc1 += acc2;

            sumf[row] += (float)xb.d * (acc1[0] + acc1[1] + acc1[2] + acc1[3]);
        }

        yb += 16 * QK4_NL;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_iq4_nl_f32")]]
kernel void kernel_mul_mv_iq4_nl_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_nl_f32_impl<N_R0_IQ4_NL, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int NR0, typename args_t>
void kernel_mul_mv_iq4_xs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq4_xs * x = (device const block_iq4_xs *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    const int nb   = args.ne00/QK_K;
    const int ns01 = args.nb01/args.nb00;

    const short ix = tiisg/16;  // 0 or 1
    const short it = tiisg%16;  // 0...15
    const short ib = it/2;
    const short il = it%2;

    shmem_f32[tiisg] = kvalues_iq4nl_f[tiisg%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix * QK_K + ib * 32 + il * 8;

    uint32_t aux32[2];
    thread const uint8_t * q8 = (thread const uint8_t *)aux32;

    float4 qf1, qf2;

    // [TAG_MUL_MV_WEIRD]
    for (int ibl = ix; ibl < nb && ibl < ns01; ibl += 2) {
        device const float4 * y4 = (device const float4 *)yb;
        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        for (short row = 0; row < NR0; ++row) {
            device const block_iq4_xs & xb = x[row*ns01 + ibl];
            device const uint32_t * q4 = (device const uint32_t *)(xb.qs + 16*ib + 8*il);

            float4 acc1 = {0.f}, acc2 = {0.f};

            aux32[0] = (q4[0]     ) & 0x0f0f0f0f;
            aux32[1] = (q4[0] >> 4) & 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[0] * qf1;
            acc2 += yl[1] * qf2;

            aux32[0] = (q4[1]     ) & 0x0f0f0f0f;
            aux32[1] = (q4[1] >> 4) & 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[2] * qf1;
            acc2 += yl[3] * qf2;

            acc1 += acc2;

            const int ls = (((xb.scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((xb.scales_h >> 2*ib) & 3) << 4)) - 32;
            sumf[row] += (float)xb.d * ls * (acc1[0] + acc1[1] + acc1[2] + acc1[3]);
        }

        yb += 2 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_iq4_xs_f32")]]
kernel void kernel_mul_mv_iq4_xs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_xs_f32_impl<N_R0_IQ4_XS, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int NR0, typename args_t>
void kernel_mul_mv_mxfp4_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_mxfp4 * x = (device const block_mxfp4 *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    const int nb   = args.ne00/QK_MXFP4;
    const int ns01 = args.nb01/args.nb00; // this can be larger than nb for permuted src0 tensors

    const short ix = tiisg/2;  // 0...15
    const short it = tiisg%2;  // 0 or 1

    shmem_f32[tiisg] = kvalues_mxfp4_f[tiisg%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK_MXFP4 + it*8;

    // note: just the check `ib < nb` is enough, but adding the redundant `&& ib < ns01` check makes the kernel a bit faster
    //       no idea why that is - needs some deeper investigation [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += 16) {
        device const float4 * y4 = (device const float4 *) yb;

        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const block_mxfp4 & xb = x[row*ns01 + ib];
            device const uint8_t     * q2 = (device const uint8_t *)(xb.qs + 8*it);

            float4 acc1 = yl[0]*float4(shmem_f32[q2[0] &  0x0F], shmem_f32[q2[1] &  0x0F], shmem_f32[q2[2] &  0x0F], shmem_f32[q2[3] &  0x0F]);
            float4 acc2 = yl[1]*float4(shmem_f32[q2[0] >> 4   ], shmem_f32[q2[1] >> 4   ], shmem_f32[q2[2] >> 4   ], shmem_f32[q2[3] >> 4   ]);
            float4 acc3 = yl[2]*float4(shmem_f32[q2[4] &  0x0F], shmem_f32[q2[5] &  0x0F], shmem_f32[q2[6] &  0x0F], shmem_f32[q2[7] &  0x0F]);
            float4 acc4 = yl[3]*float4(shmem_f32[q2[4] >> 4   ], shmem_f32[q2[5] >> 4   ], shmem_f32[q2[6] >> 4   ], shmem_f32[q2[7] >> 4   ]);

            acc1 = (acc1 + acc3) + (acc2 + acc4);

            sumf[row] += e8m0_to_fp32(xb.e) * ((acc1[0] + acc1[1]) + (acc1[2] + acc1[3]));
        }

        yb += 16 * QK_MXFP4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_mxfp4_f32")]]
kernel void kernel_mul_mv_mxfp4_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_mxfp4_f32_impl<N_R0_MXFP4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread float4x4 &)>
kernel void kernel_get_rows_q(
        constant ggml_metal_kargs_get_rows & args,
        device const void * src0,
        device const void * src1,
        device       void * dst,
        uint3               tgpig[[threadgroup_position_in_grid]],
        ushort              tiitg[[thread_index_in_threadgroup]],
        ushort3             ntg  [[threads_per_threadgroup]]) {
    const int32_t iw0 = tgpig.x/args.ne10;
    const int32_t i10 = tgpig.x%args.ne10;
    const int32_t i11 = tgpig.y;
    const int32_t i12 = tgpig.z;

    const int32_t r = ((const device int32_t *) ((const device char *) src1 + i12*args.nb12 + i11*args.nb11 + i10*args.nb10))[0];

    const int32_t i02 = i11;
    const int32_t i03 = i12;

    auto psrc = (device const block_q *) ((const device char *) src0 + i03*args.nb03 + i02*args.nb02 +   r*args.nb01);
    auto pdst = (device      float4x4 *) ((      device char *) dst  + i12*args.nb3  + i11*args.nb2  + i10*args.nb1);

    for (int ind = iw0*ntg.x + tiitg; ind < args.ne00t;) {
        float4x4 temp;
        dequantize_func(psrc + ind/nl, ind%nl, temp);
        pdst[ind] = temp;

        break;
    }
}

template<typename T0, typename T>
kernel void kernel_get_rows_f(
        constant ggml_metal_kargs_get_rows & args,
        device const void * src0,
        device const void * src1,
        device       void * dst,
        uint3               tgpig[[threadgroup_position_in_grid]],
        ushort              tiitg[[thread_index_in_threadgroup]],
        ushort3             ntg [[threads_per_threadgroup]]) {
    const int32_t iw0 = tgpig.x/args.ne10;
    const int32_t i10 = tgpig.x%args.ne10;
    const int32_t i11 = tgpig.y;
    const int32_t i12 = tgpig.z;

    const int32_t r = ((const device int32_t *) ((const device char *) src1 + i12*args.nb12 + i11*args.nb11 + i10*args.nb10))[0];

    const int32_t i02 = i11;
    const int32_t i03 = i12;

    auto psrc = (const device T0 *) ((const device char *) src0 + i03*args.nb03 + i02*args.nb02 +   r*args.nb01);
    auto pdst = (      device T  *) ((      device char *)  dst + i12*args.nb3  + i11*args.nb2  + i10*args.nb1);

    for (int ind = iw0*ntg.x + tiitg; ind < args.ne00t;) {
        pdst[ind] = psrc[ind];

        break;
    }
}

template<typename TI, typename block_q, void (*quantize_func)(device const float *, device block_q &)>
kernel void kernel_set_rows_q32(
        constant ggml_metal_kargs_set_rows & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        uint3                tgpig[[threadgroup_position_in_grid]],
        uint                 tiitg[[thread_index_in_threadgroup]],
        uint3                tptg [[threads_per_threadgroup]]) {
    const int32_t i03 = tgpig.z;
    const int32_t i02 = tgpig.y;

    const int32_t i12 = i03%args.ne12;
    const int32_t i11 = i02%args.ne11;

    const int32_t i01 = tgpig.x*tptg.y + tiitg/tptg.x;
    if (i01 >= args.ne01) {
        return;
    }

    const int32_t i10 = i01;
    const TI      i1  = ((const device TI *) ((const device char *) src1 + i10*args.nb10 + i11*args.nb11 + i12*args.nb12))[0];

          device block_q * dst_row = (      device block_q *) ((      device char *) dst  +  i1*args.nb1  + i02*args.nb2  + i03*args.nb3);
    const device float   * src_row = (const device float   *) ((const device char *) src0 + i01*args.nb01 + i02*args.nb02 + i03*args.nb03);

    for (int ind = tiitg%tptg.x; ind < args.nk0; ind += tptg.x) {
        quantize_func(src_row + 32*ind, dst_row[ind]);
    }
}

template<typename T, typename TI>
kernel void kernel_set_rows_f(
        constant ggml_metal_kargs_set_rows & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        uint3                tgpig[[threadgroup_position_in_grid]],
        uint                 tiitg[[thread_index_in_threadgroup]],
        uint3                tptg [[threads_per_threadgroup]]) {
    const int32_t i03 = tgpig.z;
    const int32_t i02 = tgpig.y;

    const int32_t i12 = i03%args.ne12;
    const int32_t i11 = i02%args.ne11;

    const int32_t i01 = tgpig.x*tptg.y + tiitg/tptg.x;
    if (i01 >= args.ne01) {
        return;
    }

    const int32_t i10 = i01;
    const TI      i1  = ((const device TI *) ((const device char *) src1 + i10*args.nb10 + i11*args.nb11 + i12*args.nb12))[0];

          device T     * dst_row = (      device T     *) ((      device char *) dst  +  i1*args.nb1  + i02*args.nb2  + i03*args.nb3);
    const device float * src_row = (const device float *) ((const device char *) src0 + i01*args.nb01 + i02*args.nb02 + i03*args.nb03);

    for (int ind = tiitg%tptg.x; ind < args.nk0; ind += tptg.x) {
        dst_row[ind] = (T) src_row[ind];
    }
}

kernel void kernel_diag_f32(
        constant ggml_metal_kargs_diag & args,
        device   const char * src0,
        device         char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;

    const int32_t i3 = tgpig.z;
    const int32_t i2 = tgpig.y;
    const int32_t i1 = tgpig.x;

    device const float * src0_ptr = (device const float *)(src0 +                i2*args.nb02 + i3*args.nb03);
    device       float * dst_ptr  = (device       float *)(dst  + i1*args.nb01 + i2*args.nb2  + i3*args.nb3);

    for (int i0 = tiitg; i0 < args.ne0; i0 += NW) {
        dst_ptr[i0] = i0 == i1 ? src0_ptr[i0] : 0.0f;
    }
}

constant bool    FC_mul_mm_bc_inp    [[function_constant(FC_MUL_MM + 0)]];
constant bool    FC_mul_mm_bc_out    [[function_constant(FC_MUL_MM + 1)]];
constant int32_t FC_mul_mm_epi_mode  [[function_constant(FC_MUL_MM + 2)]];
constant bool    FC_mul_mm_write_f32 [[function_constant(FC_MUL_MM + 3)]];
constant bool    FC_mul_mm_write_f16 [[function_constant(FC_MUL_MM + 4)]];

// each block_q contains 16*nl weights
template<typename S0, typename S0_4x4, typename S0_8x8, typename S1, typename S1_2x4, typename S1_8x8, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &), typename T0, typename T0_4x4, typename T1, typename T1_2x4>
kernel void kernel_mul_mm(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + 4096);

#ifdef GGML_METAL_HAS_TENSOR
    threadgroup float * sc = (threadgroup float *)(shmem);
#endif

    constexpr int NR0 = 64;
    constexpr int NR1 = 32;

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;

    const int im = tgpig.z;
    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;

    // if this block is of 64x32 shape or smaller
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;

    // a thread shouldn't load data outside of the matrix
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1; // 0 .. 63
    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1; // 0 .. 31

    const short il0 = (tiitg % NL0);

    short il = il0;

    const int i12 = im%args.ne12;
    const int i13 = im/args.ne12;

    const uint64_t offset0 = (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const short    offset1 = il0/nl;

    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;

    const short iy = 8*(tiitg % NL1);

    device const T1 * y = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*(r1 + lr1)
        + args.nb10*iy);

#ifndef GGML_METAL_HAS_TENSOR
    S0_8x8 ma[4];
    S1_8x8 mb[2];

    simdgroup_float8x8 mc[8];

    for (short i = 0; i < 8; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }
#else
    auto tA = tensor<threadgroup S0, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(NK, NR0));
    auto tB = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb, dextents<int32_t, 2>(NK, NR1));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NR1, NR0, NK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
#endif

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
#ifndef GGML_METAL_HAS_TENSOR
        // load data and store to threadgroup memory
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // no need for dequantization
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

              //const short lx = i%8;
              //const short ly = (tiitg/NL0)%8;
                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                *(sa + 64*ib + 8*ly + lx) = loop_k + 16*il + i < args.ne00 ? *((device T0 *) x + i) : 0;
            }
        } else {
            S0_4x4 temp_a;
            dequantize_func(x, il, temp_a);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

              //const short lx = i%8;
              //const short ly = (tiitg/NL0)%8;
                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                // NOTE: this is massively slower.. WTF?
                //sa[64*ib + 8*ly + lx] = temp_a[i/4][i%4];

                *(sa + 64*ib + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }

        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;

                const short lx = i;
                const short ly = (tiitg/NL1)%8;
              //const short lx = (tiitg/NL1)%8;
              //const short ly = i;

                const short ib = 4*sx + sy;

                *(sb + 64*ib + 8*ly + lx) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;

          //const short dx = sx;
          //const short dy = sy;

            const short ly = (tiitg/NL1)%8;

            const short ib = 4*sx + sy;

            *(threadgroup S1_2x4 *)(sb + 64*ib + 8*ly) = (S1_2x4)(*((device T1_2x4 *) y));
        }
#else
        // load data and store to threadgroup memory
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // no need for dequantization
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = i%8;
                const short ly = (tiitg/NL0)%8;
                //const short lx = (tiitg/NL0)%8;
                //const short ly = i%8;

                *(sa + NK*(8*sy + ly) + 8*sx + lx) = loop_k + 16*il + i < args.ne00 ? *((device T0 *) x + i) : 0;
            }
        } else {
            S0_4x4 temp_a;
            dequantize_func(x, il, temp_a);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            *(threadgroup S0_4x4 *)(sa + NK*(tiitg/NL0) + 16*il0) = temp_a;
        }

        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;

                const short lx = i;
                const short ly = (tiitg/NL1)%8;
                //const short lx = (tiitg/NL1)%8;
                //const short ly = i;

                *(sb + NK*(8*sy + ly) + 8*sx + lx) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;

            //const short lx = i;
            const short ly = (tiitg/NL1)%8;
            //const short lx = (tiitg/NL1)%8;
            //const short ly = i;

            *(threadgroup S1_2x4 *)(sb + NK*(8*sy + ly) + 8*sx) = (S1_2x4)(*((device T1_2x4 *) y));
        }
#endif

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;

        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

#ifndef GGML_METAL_HAS_TENSOR
        // load matrices from threadgroup memory and conduct outer products
        threadgroup const S0 * lsma = (sa + 4*64*(sgitg%2));
        threadgroup const S1 * lsmb = (sb + 2*64*(sgitg/2));

        FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 8; i++){
                simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            }

            lsma += 8*64;
            lsmb += 4*64;
        }
#else
        auto sA = tA.slice(0, 0);
        auto sB = tB.slice(0, 0);

        mm.run(sB, sA, cT);
#endif
    }

    if (!FC_mul_mm_bc_out || (r0 + NR0 <= args.ne0 && r1 + NR1 <= args.ne1)) {
        // if no bounds checks on the output are needed, we can directly write to device memory
#ifdef GGML_METAL_HAS_TENSOR
        device float * C = (device float *) dst +
            r0 + \
            r1 * args.ne0 + im*args.ne1*args.ne0;

        auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(args.ne0, NR1));
        cT.store(tC);
#else
        device float * C = (device float *) dst +
            (r0 + 32*(sgitg &  1)) + \
            (r1 + 16*(sgitg >> 1)) * args.ne0 + im*args.ne1*args.ne0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8*(i%4) + 8*args.ne0*(i/4), args.ne0, 0, false);
        }
#endif
    } else {
        // block is smaller than 64x32, we should avoid writing data outside of the matrix
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float * temp_str = ((threadgroup float *) shmem) + 32*(sgitg&1) + (16*(sgitg >> 1))*NR0;

#ifdef GGML_METAL_HAS_TENSOR
        auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(NR0, NR1));
        cT.store(tC);
#else
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
        }
#endif

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgitg == 0) {
            for (int j = tiitg; j < nr1; j += NR1) {
                device float  * D  = (device float  *) dst + r0 + (r1 + j)*args.ne0 + im*args.ne1*args.ne0;
                device float4 * D4 = (device float4 *) D;

                threadgroup float  * C  = temp_str + (j*NR0);
                threadgroup float4 * C4 = (threadgroup float4 *) C;

                int i = 0;
                for (; i < nr0/4; i++) {
                    *(D4 + i) = *(C4 + i);
                }

                i *= 4;
                for (; i < nr0; i++) {
                    *(D + i) = *(C + i);
                }
            }
        }
    }
}

#ifdef GGML_METAL_HAS_TENSOR
// Coalesced float4 -> half4 activation cast with row padding to ne01_pad (multiple of 128)
kernel void kernel_cast_f32_f16(
        constant ggml_metal_kargs_cast_f32_f16 & args,
        device const char * src,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    const int i1 = (int) tgpig.x;
    const int im = (int) tgpig.y;
    const int i2 = im % args.ne02;
    const int i3 = im / args.ne02;

    const int n4 = args.ne00 >> 2;
    device half4 * dst_row = (device half4 *)((device half *) dst + ((uint64_t) im * (uint64_t) args.ne01_pad + (uint64_t) i1) * (uint64_t) args.ne00);

    if (i1 < args.ne01) {
        device const float4 * src_row = (device const float4 *)(src + (uint64_t) i3 * args.nb03 + (uint64_t) i2 * args.nb02 + (uint64_t) i1 * args.nb01);
        for (int i = tiitg; i < n4; i += ntg.x) {
            dst_row[i] = half4(src_row[i]);
        }
    } else {
        for (int i = tiitg; i < n4; i += ntg.x) {
            dst_row[i] = half4(0);
        }
    }
}

// Fast 32-weight fused dequantizer for Metal 4 NAX BK=64 GEMM
// Specializes Q4_K, Q6_K, Q4_0 with native half4 FMA and falls back cleanly for all other formats.
template<typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread half4x4 &)>
inline void dequantize_32_nax(
        device const block_q * x,
        short il,
        thread half4x4 & ta0,
        thread half4x4 & ta1) {
    if constexpr (is_same_v<block_q, block_q4_K>) {
        const short is = (il >> 2) * 2;
        device const uchar * q = x->qs + (il >> 2) * 32;
        const uchar2 sc = get_scale_min_k4_just2(is, (il & 3) >> 1, x->scales);
        const half dl  = half(float(x->d) * float(sc[0]));
        const half nml = half(-float(x->dmin) * float(sc[1]));
        const uint4 w0 = *(device const uint4 *)(q);
        const uint4 w1 = *(device const uint4 *)(q + 16);
        if ((il & 2) == 0) {
            FOR_UNROLL (int c = 0; c < 4; ++c) {
                ta0[c] = fma(half4(as_type<uchar4>(w0[c]) & 0x0F), dl, nml);
                ta1[c] = fma(half4(as_type<uchar4>(w1[c]) & 0x0F), dl, nml);
            }
        } else {
            FOR_UNROLL (int c = 0; c < 4; ++c) {
                ta0[c] = fma(half4(as_type<uchar4>(w0[c]) >> 4), dl, nml);
                ta1[c] = fma(half4(as_type<uchar4>(w1[c]) >> 4), dl, nml);
            }
        }
    } else if constexpr (is_same_v<block_q, block_q6_K>) {
        const float d_all = float(x->d);
        device const uint16_t * ql = (device const uint16_t *) x->ql + 32 * (il / 8) + 16 * ((il / 2) & 1);
        device const uint16_t * qh = (device const uint16_t *) x->qh + 16 * (il / 8);
        const half dl0  = half(d_all * float(x->scales[il]));
        const half dl1  = half(d_all * float(x->scales[il + 1]));
        const half nml0 = dl0 * half(-32.0h);
        const half nml1 = dl1 * half(-32.0h);
        const short il2 = (il >> 1) & 3;
        const uint32_t kmask1 = il2 > 1 ? (il2 > 2 ? 0xC0C0C0C0 : 0x30303030) : (il2 > 0 ? 0x0C0C0C0C : 0x03030303);
        const uint32_t kmask2 = il2 > 1 ? 0xF0F0F0F0 : 0x0F0F0F0F;
        const uint8_t  shr_h  = il2 > 2 ? 2 : 0;
        const uint8_t  shl_h  = il2 > 1 ? 0 : (il2 > 0 ? 2 : 4);
        const uint8_t  shr_l  = il2 > 1 ? 4 : 0;
        FOR_UNROLL (int i = 0; i < 4; ++i) {
            const uint32_t l0 = (uint32_t(ql[2 * i])     | (uint32_t(ql[2 * i + 1])     << 16)) & kmask2;
            const uint32_t h0 = (uint32_t(qh[2 * i])     | (uint32_t(qh[2 * i + 1])     << 16)) & kmask1;
            const uint32_t q0 = ((h0 << shl_h) >> shr_h) | (l0 >> shr_l);
            ta0[i] = fma(half4(as_type<uchar4>(q0)), dl0, nml0);

            const uint32_t l1 = (uint32_t(ql[8 + 2 * i]) | (uint32_t(ql[8 + 2 * i + 1]) << 16)) & kmask2;
            const uint32_t h1 = (uint32_t(qh[8 + 2 * i]) | (uint32_t(qh[8 + 2 * i + 1]) << 16)) & kmask1;
            const uint32_t q1 = ((h1 << shl_h) >> shr_h) | (l1 >> shr_l);
            ta1[i] = fma(half4(as_type<uchar4>(q1)), dl1, nml1);
        }
    } else if constexpr (is_same_v<block_q, block_q4_0>) {
        const half d  = x->d;
        const half md = half(-8.0h) * d;
        device const uint16_t * qs = (device const uint16_t *) x + 1;
        FOR_UNROLL (int c = 0; c < 4; ++c) {
            const uint16_t u0 = qs[2 * c + 0];
            const uint16_t u1 = qs[2 * c + 1];
            const uchar4 v = uchar4(u0 & 0xFF, u0 >> 8, u1 & 0xFF, u1 >> 8);
            ta0[c] = fma(half4(v & 0x0F), d, md);
            ta1[c] = fma(half4(v >> 4),   d, md);
        }
    } else if constexpr (is_same_v<block_q4_1, block_q>) {
        const half d = x->d;
        const half m = x->m;
        device const uint32_t * qs = (device const uint32_t *) x->qs;
        FOR_UNROLL (int c = 0; c < 4; ++c) {
            const uchar4 v = as_type<uchar4>(qs[c]);
            ta0[c] = fma(half4(v & 0x0F), d, m);
            ta1[c] = fma(half4(v >> 4),   d, m);
        }
    } else if constexpr (is_same_v<block_q8_0, block_q>) {
        const half d = x->d;
        device const uint16_t * qs = (device const uint16_t *) x->qs;
        FOR_UNROLL (int c = 0; c < 4; ++c) {
            const char2 a0 = as_type<char2>(qs[2 * c + 0]);
            const char2 a1 = as_type<char2>(qs[2 * c + 1]);
            ta0[c] = half4(a0.x, a0.y, a1.x, a1.y) * d;
            const char2 b0 = as_type<char2>(qs[8 + 2 * c + 0]);
            const char2 b1 = as_type<char2>(qs[8 + 2 * c + 1]);
            ta1[c] = half4(b0.x, b0.y, b1.x, b1.y) * d;
        }
    } else if constexpr (is_same_v<block_q5_K, block_q>) {
        const short is = (il >> 2) * 2;
        device const uchar * q  = x->qs + (il >> 2) * 32;
        device const uchar * qh = x->qh;
        const uchar2 sc = get_scale_min_k4_just2(is, (il & 3) >> 1, x->scales);
        const half dl  = half(float(x->d) * float(sc[0]));
        const half nml = half(-float(x->dmin) * float(sc[1]));
        const uint8_t hshift = uint8_t(il >> 1);
        const uint4 w0 = *(device const uint4 *)(q);
        const uint4 w1 = *(device const uint4 *)(q + 16);
        const uint4 h0 = *(device const uint4 *)(qh);
        const uint4 h1 = *(device const uint4 *)(qh + 16);
        if ((il & 2) == 0) {
            FOR_UNROLL (int c = 0; c < 4; ++c) {
                const uchar4 hi0 = ((as_type<uchar4>(h0[c]) >> hshift) & 1) << 4;
                const uchar4 hi1 = ((as_type<uchar4>(h1[c]) >> hshift) & 1) << 4;
                ta0[c] = fma(half4((as_type<uchar4>(w0[c]) & 0x0F) | hi0), dl, nml);
                ta1[c] = fma(half4((as_type<uchar4>(w1[c]) & 0x0F) | hi1), dl, nml);
            }
        } else {
            FOR_UNROLL (int c = 0; c < 4; ++c) {
                const uchar4 hi0 = ((as_type<uchar4>(h0[c]) >> hshift) & 1) << 4;
                const uchar4 hi1 = ((as_type<uchar4>(h1[c]) >> hshift) & 1) << 4;
                ta0[c] = fma(half4((as_type<uchar4>(w0[c]) >> 4) | hi0), dl, nml);
                ta1[c] = fma(half4((as_type<uchar4>(w1[c]) >> 4) | hi1), dl, nml);
            }
        }
    } else if (nl == 1) {
        dequantize_func(x + 0, 0, ta0);
        dequantize_func(x + 1, 0, ta1);
    } else if (nl == 2) {
        dequantize_func(x, 0, ta0);
        dequantize_func(x, 1, ta1);
    } else {
        dequantize_func(x, il,     ta0);
        dequantize_func(x, il + 1, ta1);
    }
}

// Peak-throughput Metal 4 NAX GEMM (BM=64, BN=128, BK=64, NK_PAD=72 bank-padded, M-first L2 swizzle)
// Reads dequantized weights A via 9 KB bank-conflict-free threadgroup buffer and activations B directly from device half.
template<typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread half4x4 &)>
kernel void kernel_mul_mm_tensor_f16(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device       char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    constexpr int NR0    = 64;
    constexpr int NR1    = 128;
    constexpr int NK     = 64;
    constexpr int NK_PAD = 72; // +8 halfs eliminates threadgroup bank conflicts
    constexpr int SM     = 32; // NR0 / 2
    constexpr int SN     = 64; // NR1 / 2

    threadgroup half  * sa = (threadgroup half  *)(shmem);
    threadgroup float * sc = (threadgroup float *)(shmem);

    const int im = tgpig.z;
    const int r0 = tgpig.x * NR0;
    const int r1 = tgpig.y * NR1;

    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;

    const short row_a = tiitg >> 1; // 0 .. 63
    const short il0   = tiitg & 1;  // 0 or 1 (32 elems each = 64)
    const short lr0   = row_a < nr0 ? row_a : nr0 - 1;

    const int i12 = im % args.ne12;
    const int i13 = im / args.ne12;

    const uint64_t offset0 = (uint64_t)(i12 / args.r2) * args.nb02 + (uint64_t)(i13 / args.r3) * args.nb03;

    const short blk_off = (nl == 1) ? (2 * il0) : ((nl == 2) ? il0 : 0);
    short il = (nl <= 2) ? 0 : (2 * il0);

    device const block_q * x = (device const block_q *)(src0 + (uint64_t)(r0 + lr0) * args.nb01 + offset0) + blk_off;

    const short sg_m = sgitg & 1;
    const short sg_n = sgitg >> 1;

    device half * B_base = (device half *)(src1
        + (uint64_t) i13 * args.nb13
        + (uint64_t) i12 * args.nb12
        + (uint64_t)(r1 + sg_n * SN) * args.nb11);

    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa + sg_m * SM * NK_PAD, dextents<int32_t, 2>(NK_PAD, SM));
    auto tB = tensor<device      half, dextents<int32_t, 2>, tensor_inline>(B_base,                  dextents<int32_t, 2>(args.ne00, SN));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(SN, SM, NK, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm;

    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();

    threadgroup half4x4 * sa_dst = (threadgroup half4x4 *)(sa + NK_PAD * row_a + 32 * il0);

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        half4x4 ta0, ta1;
        dequantize_32_nax<block_q, nl, dequantize_func>(x, il, ta0, ta1);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        sa_dst[0] = ta0;
        sa_dst[1] = ta1;

        if (nl == 1) {
            x += 4;
        } else if (nl == 2) {
            x += 2;
        } else {
            il += 4;
            if (il >= nl) {
                il -= nl;
                x += 1;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA = tA.slice(0, 0);
        auto sB = tB.slice(loop_k, 0);
        mm.run(sB, sA, cT);
    }

    if (r0 + NR0 <= args.ne0 && r1 + NR1 <= args.ne1) {
        device float * Cp = (device float *) dst
            + (uint64_t) im * (uint64_t) args.ne1 * (uint64_t) args.ne0
            + (uint64_t)(r1 + sg_n * SN) * (uint64_t) args.ne0
            + (r0 + sg_m * SM);
        auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(Cp, dextents<int32_t, 2>(args.ne0, SN));
        cT.store(tC);
    } else {
        for (short s = 0; s < 4; ++s) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgitg == s) {
                const int sr0 = r0 + sg_m * SM;
                const int sr1 = r1 + sg_n * SN;
                const int snr0 = min(SM, args.ne0 - sr0);
                const int snr1 = min(SN, args.ne1 - sr1);
                if (snr0 > 0 && snr1 > 0) {
                    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(SM, SN));
                    cT.store(tC);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (int j = 0; j < snr1; ++j) {
                        device float * D = (device float *) dst
                            + (uint64_t) im * (uint64_t) args.ne1 * (uint64_t) args.ne0
                            + (uint64_t)(sr1 + j) * (uint64_t) args.ne0
                            + sr0;
                        if (tiisg < snr0) {
                            D[tiisg] = sc[j * SM + tiisg];
                        }
                    }
                }
            }
        }
    }
}

// Fused Metal 4 NAX GEMM + epilogue (0=ADD 1D bias, 1=ADD 2D residual, 2=SWIGLU gate*up, 3=SWIGLU up*gate)
// Uses BK=64, NK_PAD=72 bank-padded smem, M-first L2 swizzle, and zero-spill register epilogue.
template<typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread half4x4 &)>
kernel void kernel_mul_mm_tensor_f16_epi(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device       char * src1,
        device const char * aux,
        device       char * dst,
        device       char * dst_f16,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    constexpr int NR0    = 64;
    constexpr int NR1    = 128;
    constexpr int NK     = 64;
    constexpr int NK_PAD = 72;
    constexpr int SM     = 32;
    constexpr int SN     = 64;

    threadgroup half  * sa = (threadgroup half  *)(shmem);
    threadgroup float * sc = (threadgroup float *)(shmem);

    const int im = tgpig.z;
    const int r0 = tgpig.x * NR0;
    const int r1 = tgpig.y * NR1;

    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;

    const short row_a = tiitg >> 1;
    const short il0   = tiitg & 1;
    const short lr0   = row_a < nr0 ? row_a : nr0 - 1;

    const int i12 = im % args.ne12;
    const int i13 = im / args.ne12;

    const uint64_t offset0 = (uint64_t)(i12 / args.r2) * args.nb02 + (uint64_t)(i13 / args.r3) * args.nb03;

    const short blk_off = (nl == 1) ? (2 * il0) : ((nl == 2) ? il0 : 0);
    short il = (nl <= 2) ? 0 : (2 * il0);

    device const block_q * x = (device const block_q *)(src0 + (uint64_t)(r0 + lr0) * args.nb01 + offset0) + blk_off;

    const short sg_m = sgitg & 1;
    const short sg_n = sgitg >> 1;

    device half * B_base = (device half *)(src1
        + (uint64_t) i13 * args.nb13
        + (uint64_t) i12 * args.nb12
        + (uint64_t)(r1 + sg_n * SN) * args.nb11);

    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa + sg_m * SM * NK_PAD, dextents<int32_t, 2>(NK_PAD, SM));
    auto tB = tensor<device      half, dextents<int32_t, 2>, tensor_inline>(B_base,                  dextents<int32_t, 2>(args.ne00, SN));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(SN, SM, NK, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm;

    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();

    threadgroup half4x4 * sa_dst = (threadgroup half4x4 *)(sa + NK_PAD * row_a + 32 * il0);

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        half4x4 ta0, ta1;
        dequantize_32_nax<block_q, nl, dequantize_func>(x, il, ta0, ta1);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        sa_dst[0] = ta0;
        sa_dst[1] = ta1;

        if (nl == 1) {
            x += 4;
        } else if (nl == 2) {
            x += 2;
        } else {
            il += 4;
            if (il >= nl) {
                il -= nl;
                x += 1;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA = tA.slice(0, 0);
        auto sB = tB.slice(loop_k, 0);
        mm.run(sB, sA, cT);
    }

    if (r0 + NR0 <= args.ne0 && r1 + NR1 <= args.ne1) {
        const uint64_t tile_off = (uint64_t) im * (uint64_t) args.ne1 * (uint64_t) args.ne0
                                + (uint64_t)(r1 + sg_n * SN) * (uint64_t) args.ne0
                                + (r0 + sg_m * SM);
        const uint64_t f16_off  = (uint64_t)(r1 + sg_n * SN) * (uint64_t) args.ne0
                                + (r0 + sg_m * SM);

        if (FC_mul_mm_epi_mode == 0) {
            device const float * bp = (device const float *) aux + (r0 + sg_m * SM);
            device       half  * f16_p = (device half *) dst_f16 + f16_off;
            for (ushort i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto coord = cT.get_multidimensional_index(i);
                    cT[i] += bp[coord[0]];
                    if (FC_mul_mm_write_f16) {
                        const uint64_t o = (uint64_t) coord[1] * (uint64_t) args.ne0 + coord[0];
                        f16_p[o] = half(cT[i]);
                    }
                }
            }
            if (FC_mul_mm_write_f32) {
                auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
                    (device float *) dst + tile_off, dextents<int32_t, 2>(args.ne0, SN));
                cT.store(tC);
            }
        } else {
            device const float * aux_p = (device const float *) aux + tile_off;
            device       float * dst_p = (device       float *) dst + tile_off;
            device       half  * f16_p = (device       half  *) dst_f16 + f16_off;
            for (ushort i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto coord = cT.get_multidimensional_index(i);
                    const uint64_t o = (uint64_t) coord[1] * (uint64_t) args.ne0 + coord[0];
                    float v = cT[i];
                    if (FC_mul_mm_epi_mode == 1) {
                        v += aux_p[o];
                    } else if (FC_mul_mm_epi_mode == 2) {
                        v = (v / (1.0f + exp(-v))) * aux_p[o];
                    } else if (FC_mul_mm_epi_mode == 3) {
                        const float g = aux_p[o];
                        v = (g / (1.0f + exp(-g))) * v;
                    }
                    if (FC_mul_mm_write_f32) {
                        dst_p[o] = v;
                    }
                    if (FC_mul_mm_write_f16) {
                        f16_p[o] = half(v);
                    }
                }
            }
        }
    } else {
        for (short s = 0; s < 4; ++s) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgitg == s) {
                const int sr0  = r0 + sg_m * SM;
                const int sr1  = r1 + sg_n * SN;
                const int snr0 = min(SM, args.ne0 - sr0);
                const int snr1 = min(SN, args.ne1 - sr1);
                if (snr0 > 0) {
                    if (snr1 > 0) {
                        auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(SM, SN));
                        cT.store(tC);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        for (int j = 0; j < snr1; ++j) {
                            const uint64_t row_off = (uint64_t) im * (uint64_t) args.ne1 * (uint64_t) args.ne0
                                                   + (uint64_t)(sr1 + j) * (uint64_t) args.ne0
                                                   + sr0;
                            if (tiisg < snr0) {
                                float v = sc[j * SM + tiisg];
                                if (FC_mul_mm_epi_mode == 0) {
                                    v += ((device const float *) aux)[sr0 + tiisg];
                                } else if (FC_mul_mm_epi_mode == 1) {
                                    v += ((device const float *) aux)[row_off + tiisg];
                                } else if (FC_mul_mm_epi_mode == 2) {
                                    const float u = ((device const float *) aux)[row_off + tiisg];
                                    v = (v / (1.0f + exp(-v))) * u;
                                } else if (FC_mul_mm_epi_mode == 3) {
                                    const float g = ((device const float *) aux)[row_off + tiisg];
                                    v = (g / (1.0f + exp(-g))) * v;
                                }
                                if (FC_mul_mm_write_f32) {
                                    ((device float *) dst)[row_off + tiisg] = v;
                                }
                                if (FC_mul_mm_write_f16) {
                                    ((device half *) dst_f16)[(uint64_t)(sr1 + j) * (uint64_t) args.ne0 + sr0 + tiisg] = half(v);
                                }
                            }
                        }
                    }
                    if (FC_mul_mm_write_f16) {
                        const int j_start = max(0, snr1);
                        for (int j = j_start; j < SN; ++j) {
                            if (tiisg < snr0) {
                                ((device half *) dst_f16)[(uint64_t)(sr1 + j) * (uint64_t) args.ne0 + sr0 + tiisg] = half(0);
                            }
                        }
                    }
                }
            }
        }
    }
}

// High-throughput Metal 4 NAX GEMM (64x64x64 tile, 4 simdgroups, vectorized shmem loads/stores)
template<typename S0, typename S0_4x4, typename S0_8x8, typename S1, typename S1_2x4, typename S1_8x8, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &), typename T0, typename T0_4x4, typename T1, typename T1_2x4>
kernel void kernel_mul_mm_tensor(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    constexpr int NR0 = 64;
    constexpr int NR1 = 64;
    constexpr int NK  = 64;

    threadgroup S0    * sa = (threadgroup S0    *)(shmem);
    threadgroup S1    * sb = (threadgroup S1    *)(shmem + NR0 * NK * sizeof(S0));
    threadgroup float * sc = (threadgroup float *)(shmem);

    const int im = tgpig.z;
    const int r0 = tgpig.y * NR0;
    const int r1 = tgpig.x * NR1;

    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;

    const short row_t = tiitg >> 1; // 0 .. 63
    const short il0   = tiitg & 1;  // 0 or 1 (each thread loads 32 elements along K)

    const short lr0 = row_t < nr0 ? row_t : nr0 - 1;
    const short lr1 = row_t < nr1 ? row_t : nr1 - 1;

    const int i12 = im % args.ne12;
    const int i13 = im / args.ne12;

    const uint64_t offset0 = (i12 / args.r2) * args.nb02 + (i13 / args.r3) * args.nb03;

    // Initial block_q pointer and sub-block index il (in units of 16 weights)
    const short il_init = (nl == 1) ? 0 : ((nl == 2) ? 0 : (2 * il0));
    const short blk_off = (nl == 1) ? (2 * il0) : ((nl == 2) ? il0 : 0);
    short il = il_init;

    device const block_q * x = (device const block_q *)(src0 + args.nb01 * (r0 + lr0) + offset0) + blk_off;

    const short iy = 32 * il0;
    device const T1 * y = (device const T1 *)(src1
        + args.nb13 * i13
        + args.nb12 * i12
        + args.nb11 * (r1 + lr1)
        + args.nb10 * iy);

    auto tA = tensor<threadgroup S0, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(NK, NR0));
    auto tB = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb, dextents<int32_t, 2>(NK, NR1));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NR1, NR0, NK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();

    threadgroup S0_4x4 * sa_dst = (threadgroup S0_4x4 *)(sa + NK * row_t + 32 * il0);
    threadgroup S1_2x4 * sb_dst = (threadgroup S1_2x4 *)(sb + NK * row_t + 32 * il0);

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            device const T0 * x_t = (device const T0 *) x;
            threadgroup S0  * sa_s = sa + NK * row_t + 32 * il0;
            for (short i = 0; i < 32; ++i) {
                sa_s[i] = (loop_k + iy + i < args.ne00) ? (S0) x_t[i] : S0(0);
            }
        } else {
            S0_4x4 temp_a0;
            S0_4x4 temp_a1;
            if (!FC_mul_mm_bc_inp || loop_k + iy < args.ne00) {
                if constexpr (is_same_v<S0, half>) {
                    dequantize_32_nax<block_q, nl, dequantize_func>(x, il, temp_a0, temp_a1);
                } else if (nl == 1) {
                    dequantize_func(x + 0, 0, temp_a0);
                    dequantize_func(x + 1, 0, temp_a1);
                } else if (nl == 2) {
                    dequantize_func(x, 0, temp_a0);
                    dequantize_func(x, 1, temp_a1);
                } else {
                    dequantize_func(x, il,     temp_a0);
                    dequantize_func(x, il + 1, temp_a1);
                }
            } else {
                temp_a0 = S0_4x4(0);
                temp_a1 = S0_4x4(0);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            sa_dst[0] = temp_a0;
            sa_dst[1] = temp_a1;
        }

        if (FC_mul_mm_bc_inp) {
            threadgroup S1 * sb_s = sb + NK * row_t + 32 * il0;
            for (short i = 0; i < 32; ++i) {
                sb_s[i] = (loop_k + iy + i < args.ne00) ? (S1) y[i] : S1(0);
            }
        } else {
            device const T1_2x4 * y_src = (device const T1_2x4 *) y;
            sb_dst[0] = (S1_2x4)(y_src[0]);
            sb_dst[1] = (S1_2x4)(y_src[1]);
            sb_dst[2] = (S1_2x4)(y_src[2]);
            sb_dst[3] = (S1_2x4)(y_src[3]);
        }

        if (nl == 1) {
            x += 4;
        } else if (nl == 2) {
            x += 2;
        } else {
            il += 4;
            if (il >= nl) {
                il -= nl;
                x += 1;
            }
        }
        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA = tA.slice(0, 0);
        auto sB = tB.slice(0, 0);
        mm.run(sB, sA, cT);
    }

    if (!FC_mul_mm_bc_out || (r0 + NR0 <= args.ne0 && r1 + NR1 <= args.ne1)) {
        device float * C = (device float *) dst + r0 + r1 * args.ne0 + im * args.ne1 * args.ne0;
        auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(args.ne0, NR1));
        cT.store(tC);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(NR0, NR1));
        cT.store(tC);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int j = sgitg; j < nr1; j += 4) {
            device float      * D = (device float *) dst + r0 + (r1 + j) * args.ne0 + im * args.ne1 * args.ne0;
            threadgroup float * C = sc + j * NR0;
            for (int i = tiisg; i < nr0; i += 32) {
                D[i] = C[i];
            }
        }
    }
}
#endif

template<short ne20> // n_expert_used
kernel void kernel_mul_mm_id_map0(
        constant ggml_metal_kargs_mul_mm_id_map0 & args,
        device  const char * src2,
        device        char * htpe,
        device        char * hids,
        threadgroup   char * shmem [[threadgroup(0)]],
        ushort tpitg[[thread_position_in_threadgroup]],
        ushort   ntg[[threads_per_threadgroup]]) {
    const short ide = tpitg; // expert id

    uint32_t n_all = 0;

    device int32_t * ids_i32 = (device int32_t *) hids + ide*args.ne21;

    for (int i21 = 0; i21 < args.ne21; i21 += ntg) { // n_tokens
        if (i21 + tpitg < args.ne21) {
            device const int32_t * src2_i32 = (device const int32_t *) (src2 + (i21 + tpitg)*args.nb21);

            threadgroup uint16_t * sids = (threadgroup uint16_t *) shmem + tpitg*ne20;

            #pragma unroll(ne20)
            for (short i20 = 0; i20 < ne20; i20++) {
                const int32_t eid = src2_i32[i20];
                sids[i20] = (eid >= 0 && eid < args.ne02) ? (uint16_t) eid : (uint16_t) 0xFFFFu;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short t = 0; t < ntg; t++) {
            if (i21 + t >= args.ne21) {
                break;
            }

            threadgroup const uint16_t * sids = (threadgroup const uint16_t *) shmem + t*ne20;

            short sel = 0;
            #pragma unroll(ne20)
            for (short i20 = 0; i20 < ne20; i20++) {
                sel += (sids[i20] == ide)*(i20 + 1);
            }

            ids_i32[n_all] = (i21 + t)*ne20 + sel - 1;

            n_all += sel > 0;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device uint32_t * tpe_u32 = (device uint32_t *) (htpe);
    tpe_u32[ide] = n_all;
}

typedef decltype(kernel_mul_mm_id_map0<1>) kernel_mul_mm_id_map0_t;

template [[host_name("kernel_mul_mm_id_map0_ne20_1" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<1>;
template [[host_name("kernel_mul_mm_id_map0_ne20_2" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<2>;
template [[host_name("kernel_mul_mm_id_map0_ne20_3" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<3>;
template [[host_name("kernel_mul_mm_id_map0_ne20_4" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<4>;
template [[host_name("kernel_mul_mm_id_map0_ne20_5" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<5>;
template [[host_name("kernel_mul_mm_id_map0_ne20_6" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<6>;
template [[host_name("kernel_mul_mm_id_map0_ne20_7" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<7>;
template [[host_name("kernel_mul_mm_id_map0_ne20_8" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<8>;
template [[host_name("kernel_mul_mm_id_map0_ne20_10")]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<10>;
template [[host_name("kernel_mul_mm_id_map0_ne20_16")]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<16>;

template<typename S0, typename S0_4x4, typename S0_8x8, typename S1, typename S1_2x4, typename S1_8x8, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &), typename T0, typename T0_4x4, typename T1, typename T1_2x4>
kernel void kernel_mul_mm_id(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * src0,
        device const char * src1,
        device const char * htpe,
        device const char * hids,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + 4096);

#ifdef GGML_METAL_HAS_TENSOR
    threadgroup float * sc = (threadgroup float *)(shmem);
#endif

    constexpr int NR0 = 64;
    constexpr int NR1 = 32;

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;

    const int im = tgpig.z; // expert
    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;

    device const uint32_t * tpe_u32 = (device const uint32_t *) (htpe);
    device const int32_t  * ids_i32 = (device const int32_t  *) (hids);

    const int32_t neh1 = tpe_u32[im];

    if (r1 >= neh1) {
        return;
    }

    // if this block is of 64x32 shape or smaller
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (    neh1 - r1 < NR1) ? (    neh1 - r1) : NR1;

    // a thread shouldn't load data outside of the matrix
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1; // 0 .. 63
    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1; // 0 .. 31

    const short il0 = (tiitg % NL0);

    short il = il0;

    const int id = ids_i32[im*args.ne21 + r1 + lr1];

    const short i11 = (id % args.ne20) % args.ne11;
    const short i12 = (id / args.ne20);
    const short i13 = 0;

    const uint64_t offset0 = im*args.nb02 + i13*args.nb03;
    const short    offset1 = il0/nl;

    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;

    const short iy = 8*(tiitg % NL1);

    device const T1 * y = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*i11
        + args.nb10*iy);

#ifndef GGML_METAL_HAS_TENSOR
    S0_8x8 ma[4];
    S1_8x8 mb[2];

    simdgroup_float8x8 mc[8];

    for (short i = 0; i < 8; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }
#else
    auto tA = tensor<threadgroup S0, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(NK, NR0));
    auto tB = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb, dextents<int32_t, 2>(NK, NR1));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NR1, NR0, NK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
#endif

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
#ifndef GGML_METAL_HAS_TENSOR
        // load data and store to threadgroup memory
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // no need for dequantization
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

              //const short lx = i%8;
              //const short ly = (tiitg/NL0)%8;
                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                *(sa + 64*ib + 8*ly + lx) = loop_k + 16*il + i < args.ne00 ? *((device T0 *) x + i) : 0;
            }
        } else {
            S0_4x4 temp_a;
            dequantize_func(x, il, temp_a);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

              //const short lx = i%8;
              //const short ly = (tiitg/NL0)%8;
                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                // NOTE: this is massively slower.. WTF?
                //sa[64*ib + 8*ly + lx] = temp_a[i/4][i%4];

                *(sa + 64*ib + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }

        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;

                const short lx = i;
                const short ly = (tiitg/NL1)%8;
              //const short lx = (tiitg/NL1)%8;
              //const short ly = i;

                const short ib = 4*sx + sy;

                *(sb + 64*ib + 8*ly + lx) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;

          //const short dx = sx;
          //const short dy = sy;

            const short ly = (tiitg/NL1)%8;

            const short ib = 4*sx + sy;

            *(threadgroup S1_2x4 *)(sb + 64*ib + 8*ly) = (S1_2x4)(*((device T1_2x4 *) y));
        }
#else
        // load data and store to threadgroup memory
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // no need for dequantization
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = i%8;
                const short ly = (tiitg/NL0)%8;
                //const short lx = (tiitg/NL0)%8;
                //const short ly = i%8;

                *(sa + NK*(8*sy + ly) + 8*sx + lx) = loop_k + 16*il + i < args.ne00 ? *((device T0 *) x + i) : 0;
            }
        } else {
            S0_4x4 temp_a;
            dequantize_func(x, il, temp_a);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            *(threadgroup S0_4x4 *)(sa + NK*(tiitg/NL0) + 16*il0) = temp_a;
        }

        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;

                const short lx = i;
                const short ly = (tiitg/NL1)%8;
                //const short lx = (tiitg/NL1)%8;
                //const short ly = i;

                *(sb + NK*(8*sy + ly) + 8*sx + lx) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;

            //const short lx = i;
            const short ly = (tiitg/NL1)%8;
            //const short lx = (tiitg/NL1)%8;
            //const short ly = i;

            *(threadgroup S1_2x4 *)(sb + NK*(8*sy + ly) + 8*sx) = (S1_2x4)(*((device T1_2x4 *) y));
        }
#endif

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;

        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

#ifndef GGML_METAL_HAS_TENSOR
        // load matrices from threadgroup memory and conduct outer products
        threadgroup const S0 * lsma = (sa + 4*64*(sgitg%2));
        threadgroup const S1 * lsmb = (sb + 2*64*(sgitg/2));

        FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 8; i++){
                simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            }

            lsma += 8*64;
            lsmb += 4*64;
        }
#else
        auto sA = tA.slice(0, 0);
        auto sB = tB.slice(0, 0);

        mm.run(sB, sA, cT);
#endif
    }

    // block is smaller than 64x32, we should avoid writing data outside of the matrix
    threadgroup_barrier(mem_flags::mem_threadgroup);

#ifdef GGML_METAL_HAS_TENSOR
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(NR0, NR1));
    cT.store(tC);
#else
    threadgroup float * temp_str = ((threadgroup float *) shmem) + 32*(sgitg&1) + (16*(sgitg >> 1))*NR0;

    for (short i = 0; i < 8; i++) {
        simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
    }
#endif

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short j = sgitg; j < nr1; j += 4) {
        const int id = ids_i32[im*args.ne21 + r1 + j];

        const short ide = id % args.ne20;
        const short idt = id / args.ne20;

        device float  * D  = (device float  *) dst + r0 + ide*args.ne0 + idt*args.ne1*args.ne0;
        device float4 * D4 = (device float4 *) D;

        threadgroup float  * C  = (threadgroup float  *) shmem + j*NR0;
        threadgroup float4 * C4 = (threadgroup float4 *) C;

        int i = tiisg;
        for (; i < nr0/4; i += 32) {
            *(D4 + i) = *(C4 + i);
        }

        i = (4*(nr0/4)) + tiisg;
        for (; i < nr0; i += 32) {
            *(D + i) = *(C + i);
        }
    }
}

#ifdef GGML_METAL_HAS_TENSOR
template<typename S0, typename S0_4x4, typename S0_8x8, typename S1, typename S1_2x4, typename S1_8x8, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &), typename T0, typename T0_4x4, typename T1, typename T1_2x4>
kernel void kernel_mul_mm_id_tensor(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * src0,
        device const char * src1,
        device const char * htpe,
        device const char * hids,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    constexpr int NR0 = 64;
    constexpr int NR1 = 64;
    constexpr int NK  = 64;

    threadgroup S0    * sa = (threadgroup S0    *)(shmem);
    threadgroup S1    * sb = (threadgroup S1    *)(shmem + NR0 * NK * sizeof(S0));
    threadgroup float * sc = (threadgroup float *)(shmem);

    const int im = tgpig.z;
    const int r0 = tgpig.y * NR0;
    const int r1 = tgpig.x * NR1;

    device const uint32_t * tpe_u32 = (device const uint32_t *)(htpe);
    device const int32_t  * ids_i32 = (device const int32_t  *)(hids);

    const int32_t neh1 = tpe_u32[im];
    if (r1 >= neh1) {
        return;
    }

    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (    neh1 - r1 < NR1) ? (    neh1 - r1) : NR1;

    const short row_t = tiitg >> 1;
    const short il0   = tiitg & 1;

    const short lr0 = row_t < nr0 ? row_t : nr0 - 1;
    const short lr1 = row_t < nr1 ? row_t : nr1 - 1;

    const int id = ids_i32[im * args.ne21 + r1 + lr1];
    const short i11 = (id % args.ne20) % args.ne11;
    const short i12 = (id / args.ne20);

    const uint64_t offset0 = im * args.nb02;
    const short il_init = (nl == 1) ? 0 : ((nl == 2) ? 0 : (2 * il0));
    const short blk_off = (nl == 1) ? (2 * il0) : ((nl == 2) ? il0 : 0);
    short il = il_init;

    device const block_q * x = (device const block_q *)(src0 + args.nb01 * (r0 + lr0) + offset0) + blk_off;

    const short iy = 32 * il0;
    device const T1 * y = (device const T1 *)(src1
        + args.nb12 * i12
        + args.nb11 * i11
        + args.nb10 * iy);

    auto tA = tensor<threadgroup S0, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(NK, NR0));
    auto tB = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb, dextents<int32_t, 2>(NK, NR1));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NR1, NR0, NK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();

    threadgroup S0_4x4 * sa_dst = (threadgroup S0_4x4 *)(sa + NK * row_t + 32 * il0);
    threadgroup S1_2x4 * sb_dst = (threadgroup S1_2x4 *)(sb + NK * row_t + 32 * il0);

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            device const T0 * x_t = (device const T0 *) x;
            threadgroup S0  * sa_s = sa + NK * row_t + 32 * il0;
            for (short i = 0; i < 32; ++i) {
                sa_s[i] = (loop_k + iy + i < args.ne00) ? (S0) x_t[i] : S0(0);
            }
        } else {
            S0_4x4 temp_a0;
            S0_4x4 temp_a1;
            if (!FC_mul_mm_bc_inp || loop_k + iy < args.ne00) {
                if constexpr (is_same_v<S0, half>) {
                    dequantize_32_nax<block_q, nl, dequantize_func>(x, il, temp_a0, temp_a1);
                } else if (nl == 1) {
                    dequantize_func(x + 0, 0, temp_a0);
                    dequantize_func(x + 1, 0, temp_a1);
                } else if (nl == 2) {
                    dequantize_func(x, 0, temp_a0);
                    dequantize_func(x, 1, temp_a1);
                } else {
                    dequantize_func(x, il,     temp_a0);
                    dequantize_func(x, il + 1, temp_a1);
                }
            } else {
                temp_a0 = S0_4x4(0);
                temp_a1 = S0_4x4(0);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            sa_dst[0] = temp_a0;
            sa_dst[1] = temp_a1;
        }

        if (FC_mul_mm_bc_inp) {
            threadgroup S1 * sb_s = sb + NK * row_t + 32 * il0;
            for (short i = 0; i < 32; ++i) {
                sb_s[i] = (loop_k + iy + i < args.ne00) ? (S1) y[i] : S1(0);
            }
        } else {
            device const T1_2x4 * y_src = (device const T1_2x4 *) y;
            sb_dst[0] = (S1_2x4)(y_src[0]);
            sb_dst[1] = (S1_2x4)(y_src[1]);
            sb_dst[2] = (S1_2x4)(y_src[2]);
            sb_dst[3] = (S1_2x4)(y_src[3]);
        }

        if (nl == 1) {
            x += 4;
        } else if (nl == 2) {
            x += 2;
        } else {
            il += 4;
            if (il >= nl) {
                il -= nl;
                x += 1;
            }
        }
        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA = tA.slice(0, 0);
        auto sB = tB.slice(0, 0);
        mm.run(sB, sA, cT);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(NR0, NR1));
    cT.store(tC);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short j = sgitg; j < nr1; j += 4) {
        const int id_out = ids_i32[im * args.ne21 + r1 + j];
        const short ide = id_out % args.ne20;
        const short idt = id_out / args.ne20;

        device float      * D = (device float *) dst + r0 + ide * args.ne0 + idt * args.ne1 * args.ne0;
        threadgroup float * C = sc + j * NR0;
        for (int i = tiisg; i < nr0; i += 32) {
            D[i] = C[i];
        }
    }
}
#endif

#define QK_NL 16

//
// get rows
//

typedef decltype(kernel_get_rows_f<float, float>) get_rows_f_t;

template [[host_name("kernel_get_rows_f32")]]  kernel get_rows_f_t kernel_get_rows_f<float, float>;
template [[host_name("kernel_get_rows_f16")]]  kernel get_rows_f_t kernel_get_rows_f<half,  float>;
template [[host_name("kernel_get_rows_i32")]]  kernel get_rows_f_t kernel_get_rows_f<int32_t, int32_t>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_get_rows_bf16")]] kernel get_rows_f_t kernel_get_rows_f<bfloat, float>;
#endif

typedef decltype(kernel_get_rows_q<block_q4_0, 2, dequantize_q4_0>) get_rows_q_t;

template [[host_name("kernel_get_rows_q4_0")]]    kernel get_rows_q_t kernel_get_rows_q<block_q4_0,    2, dequantize_q4_0>;
template [[host_name("kernel_get_rows_q4_1")]]    kernel get_rows_q_t kernel_get_rows_q<block_q4_1,    2, dequantize_q4_1>;
template [[host_name("kernel_get_rows_q5_0")]]    kernel get_rows_q_t kernel_get_rows_q<block_q5_0,    2, dequantize_q5_0>;
template [[host_name("kernel_get_rows_q5_1")]]    kernel get_rows_q_t kernel_get_rows_q<block_q5_1,    2, dequantize_q5_1>;
template [[host_name("kernel_get_rows_q8_0")]]    kernel get_rows_q_t kernel_get_rows_q<block_q8_0,    2, dequantize_q8_0>;
template [[host_name("kernel_get_rows_mxfp4")]]   kernel get_rows_q_t kernel_get_rows_q<block_mxfp4,   2, dequantize_mxfp4>;
template [[host_name("kernel_get_rows_q2_K")]]    kernel get_rows_q_t kernel_get_rows_q<block_q2_K,    QK_NL, dequantize_q2_K>;
template [[host_name("kernel_get_rows_q3_K")]]    kernel get_rows_q_t kernel_get_rows_q<block_q3_K,    QK_NL, dequantize_q3_K>;
template [[host_name("kernel_get_rows_q4_K")]]    kernel get_rows_q_t kernel_get_rows_q<block_q4_K,    QK_NL, dequantize_q4_K>;
template [[host_name("kernel_get_rows_q5_K")]]    kernel get_rows_q_t kernel_get_rows_q<block_q5_K,    QK_NL, dequantize_q5_K>;
template [[host_name("kernel_get_rows_q6_K")]]    kernel get_rows_q_t kernel_get_rows_q<block_q6_K,    QK_NL, dequantize_q6_K>;
template [[host_name("kernel_get_rows_iq2_xxs")]] kernel get_rows_q_t kernel_get_rows_q<block_iq2_xxs, QK_NL, dequantize_iq2_xxs>;
template [[host_name("kernel_get_rows_iq2_xs")]]  kernel get_rows_q_t kernel_get_rows_q<block_iq2_xs,  QK_NL, dequantize_iq2_xs>;
template [[host_name("kernel_get_rows_iq3_xxs")]] kernel get_rows_q_t kernel_get_rows_q<block_iq3_xxs, QK_NL, dequantize_iq3_xxs>;
template [[host_name("kernel_get_rows_iq3_s")]]   kernel get_rows_q_t kernel_get_rows_q<block_iq3_s,   QK_NL, dequantize_iq3_s>;
template [[host_name("kernel_get_rows_iq2_s")]]   kernel get_rows_q_t kernel_get_rows_q<block_iq2_s,   QK_NL, dequantize_iq2_s>;
template [[host_name("kernel_get_rows_iq1_s")]]   kernel get_rows_q_t kernel_get_rows_q<block_iq1_s,   QK_NL, dequantize_iq1_s>;
template [[host_name("kernel_get_rows_iq1_m")]]   kernel get_rows_q_t kernel_get_rows_q<block_iq1_m,   QK_NL, dequantize_iq1_m>;
template [[host_name("kernel_get_rows_iq4_nl")]]  kernel get_rows_q_t kernel_get_rows_q<block_iq4_nl,  2,     dequantize_iq4_nl>;
template [[host_name("kernel_get_rows_iq4_xs")]]  kernel get_rows_q_t kernel_get_rows_q<block_iq4_xs,  QK_NL, dequantize_iq4_xs>;

//
// set rows
//

typedef decltype(kernel_set_rows_f<float, int64_t>) set_rows_f_t;

template [[host_name("kernel_set_rows_f32_i64")]]  kernel set_rows_f_t kernel_set_rows_f<float, int64_t>;
template [[host_name("kernel_set_rows_f32_i32")]]  kernel set_rows_f_t kernel_set_rows_f<float, int32_t>;
template [[host_name("kernel_set_rows_f16_i64")]]  kernel set_rows_f_t kernel_set_rows_f<half, int64_t>;
template [[host_name("kernel_set_rows_f16_i32")]]  kernel set_rows_f_t kernel_set_rows_f<half, int32_t>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_set_rows_bf16_i64")]] kernel set_rows_f_t kernel_set_rows_f<bfloat, int64_t>;
template [[host_name("kernel_set_rows_bf16_i32")]] kernel set_rows_f_t kernel_set_rows_f<bfloat, int32_t>;
#endif

typedef decltype(kernel_set_rows_q32<int64_t, block_q8_0, quantize_q8_0>) set_rows_q32_t;

template [[host_name("kernel_set_rows_q8_0_i64")]]   kernel set_rows_q32_t kernel_set_rows_q32<int64_t, block_q8_0,   quantize_q8_0>;
template [[host_name("kernel_set_rows_q8_0_i32")]]   kernel set_rows_q32_t kernel_set_rows_q32<int32_t, block_q8_0,   quantize_q8_0>;
template [[host_name("kernel_set_rows_q4_0_i64")]]   kernel set_rows_q32_t kernel_set_rows_q32<int64_t, block_q4_0,   quantize_q4_0>;
template [[host_name("kernel_set_rows_q4_0_i32")]]   kernel set_rows_q32_t kernel_set_rows_q32<int32_t, block_q4_0,   quantize_q4_0>;
template [[host_name("kernel_set_rows_q4_1_i64")]]   kernel set_rows_q32_t kernel_set_rows_q32<int64_t, block_q4_1,   quantize_q4_1>;
template [[host_name("kernel_set_rows_q4_1_i32")]]   kernel set_rows_q32_t kernel_set_rows_q32<int32_t, block_q4_1,   quantize_q4_1>;
template [[host_name("kernel_set_rows_q5_0_i64")]]   kernel set_rows_q32_t kernel_set_rows_q32<int64_t, block_q5_0,   quantize_q5_0>;
template [[host_name("kernel_set_rows_q5_0_i32")]]   kernel set_rows_q32_t kernel_set_rows_q32<int32_t, block_q5_0,   quantize_q5_0>;
template [[host_name("kernel_set_rows_q5_1_i64")]]   kernel set_rows_q32_t kernel_set_rows_q32<int64_t, block_q5_1,   quantize_q5_1>;
template [[host_name("kernel_set_rows_q5_1_i32")]]   kernel set_rows_q32_t kernel_set_rows_q32<int32_t, block_q5_1,   quantize_q5_1>;
template [[host_name("kernel_set_rows_iq4_nl_i64")]] kernel set_rows_q32_t kernel_set_rows_q32<int64_t, block_iq4_nl, quantize_iq4_nl>;
template [[host_name("kernel_set_rows_iq4_nl_i32")]] kernel set_rows_q32_t kernel_set_rows_q32<int32_t, block_iq4_nl, quantize_iq4_nl>;

//
// matrix-matrix multiplication
//

typedef decltype(kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, float4x4, 1, dequantize_f32, float, float4x4, float, float2x4>) mul_mm_t;

template [[host_name("kernel_mul_mm_f32_f32")]]     kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_f16_f32")]]     kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,     half,   half4x4,   float, float2x4>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_bf16_f32")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat4x4, simdgroup_bfloat8x8, bfloat, bfloat2x4, simdgroup_bfloat8x8, bfloat4x4,     1,     dequantize_bf16,    bfloat, bfloat4x4, float, float2x4>;
#endif
template [[host_name("kernel_mul_mm_q4_0_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q4_1_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_1,    2,     dequantize_q4_1,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q5_0_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_0,    2,     dequantize_q5_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q5_1_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_1,    2,     dequantize_q5_1,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q8_0_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_mxfp4_f32")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q2_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q3_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q3_K,    QK_NL, dequantize_q3_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q4_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q5_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q6_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq2_xxs_f32")]] kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq2_xs_f32")]]  kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq3_xxs_f32")]] kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq3_s_f32")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq2_s_f32")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq1_s_f32")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq1_m_f32")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq4_nl_f32")]]  kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_nl,  2,     dequantize_iq4_nl,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq4_xs_f32")]]  kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  float, float2x4>;

template [[host_name("kernel_mul_mm_f32_f16")]]     kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_f16_f16")]]     kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,     half,   half4x4,   half, half2x4>;
template [[host_name("kernel_mul_mm_q4_0_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q4_1_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_1,    2,     dequantize_q4_1,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q5_0_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_0,    2,     dequantize_q5_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q5_1_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_1,    2,     dequantize_q5_1,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q8_0_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_mxfp4_f16")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q2_K_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q3_K_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q3_K,    QK_NL, dequantize_q3_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q4_K_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q5_K_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q6_K_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq2_xxs_f16")]] kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq2_xs_f16")]]  kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq3_xxs_f16")]] kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq3_s_f16")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq2_s_f16")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq1_s_f16")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq1_m_f16")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq4_nl_f16")]]  kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_nl,  2,     dequantize_iq4_nl,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq4_xs_f16")]]  kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  half, half2x4>;

#ifdef GGML_METAL_HAS_TENSOR
typedef decltype(kernel_mul_mm_tensor<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, float4x4, 1, dequantize_f32, float, float4x4, float, float2x4>) mul_mm_tensor_t;

template [[host_name("kernel_mul_mm_tensor_f32_f32")]]     kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_f16_f32")]]     kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,     half,   half4x4,   float, float2x4>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_tensor_bf16_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<bfloat, bfloat4x4, simdgroup_bfloat8x8, bfloat, bfloat2x4, simdgroup_bfloat8x8, bfloat4x4,     1,     dequantize_bf16,    bfloat, bfloat4x4, float, float2x4>;
#endif
template [[host_name("kernel_mul_mm_tensor_q4_0_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_q4_1_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_1,    2,     dequantize_q4_1,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_q5_0_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_0,    2,     dequantize_q5_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_q5_1_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_1,    2,     dequantize_q5_1,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_q8_0_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_mxfp4_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_q2_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_q3_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q3_K,    QK_NL, dequantize_q3_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_q4_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_q5_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_q6_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_iq2_xxs_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_iq2_xs_f32")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_iq3_xxs_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_iq3_s_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_iq2_s_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_iq1_s_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_iq1_m_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_iq4_nl_f32")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_nl,  2,     dequantize_iq4_nl,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_iq4_xs_f32")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  float, float2x4>;

template [[host_name("kernel_mul_mm_tensor_f32_f16")]]     kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_f16_f16")]]     kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,     half,   half4x4,   half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_q4_0_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_q4_1_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_1,    2,     dequantize_q4_1,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_q5_0_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_0,    2,     dequantize_q5_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_q5_1_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_1,    2,     dequantize_q5_1,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_q8_0_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_mxfp4_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_q2_K_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_q3_K_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q3_K,    QK_NL, dequantize_q3_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_q4_K_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_q5_K_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_q6_K_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_iq2_xxs_f16")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_iq2_xs_f16")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_iq3_xxs_f16")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_iq3_s_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_iq2_s_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_iq1_s_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_iq1_m_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_iq4_nl_f16")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_nl,  2,     dequantize_iq4_nl,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_iq4_xs_f16")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  half, half2x4>;

typedef decltype(kernel_mul_mm_tensor_f16<float4x4, 1, dequantize_f32>) mul_mm_tensor_f16_t;

template [[host_name("kernel_mul_mm_nax_f16_f32")]]     kernel mul_mm_tensor_f16_t kernel_mul_mm_tensor_f16<float4x4,      1,     dequantize_f32>;
template [[host_name("kernel_mul_mm_nax_f16_f16")]]     kernel mul_mm_tensor_f16_t kernel_mul_mm_tensor_f16<half4x4,       1,     dequantize_f16>;
template [[host_name("kernel_mul_mm_nax_f16_q4_0")]]    kernel mul_mm_tensor_f16_t kernel_mul_mm_tensor_f16<block_q4_0,    2,     dequantize_q4_0>;
template [[host_name("kernel_mul_mm_nax_f16_q4_1")]]    kernel mul_mm_tensor_f16_t kernel_mul_mm_tensor_f16<block_q4_1,    2,     dequantize_q4_1>;
template [[host_name("kernel_mul_mm_nax_f16_q5_0")]]    kernel mul_mm_tensor_f16_t kernel_mul_mm_tensor_f16<block_q5_0,    2,     dequantize_q5_0>;
template [[host_name("kernel_mul_mm_nax_f16_q5_1")]]    kernel mul_mm_tensor_f16_t kernel_mul_mm_tensor_f16<block_q5_1,    2,     dequantize_q5_1>;
template [[host_name("kernel_mul_mm_nax_f16_q8_0")]]    kernel mul_mm_tensor_f16_t kernel_mul_mm_tensor_f16<block_q8_0,    2,     dequantize_q8_0>;
template [[host_name("kernel_mul_mm_nax_f16_mxfp4")]]   kernel mul_mm_tensor_f16_t kernel_mul_mm_tensor_f16<block_mxfp4,   2,     dequantize_mxfp4>;
template [[host_name("kernel_mul_mm_nax_f16_q2_K")]]    kernel mul_mm_tensor_f16_t kernel_mul_mm_tensor_f16<block_q2_K,    QK_NL, dequantize_q2_K>;
template [[host_name("kernel_mul_mm_nax_f16_q3_K")]]    kernel mul_mm_tensor_f16_t kernel_mul_mm_tensor_f16<block_q3_K,    QK_NL, dequantize_q3_K>;
template [[host_name("kernel_mul_mm_nax_f16_q4_K")]]    kernel mul_mm_tensor_f16_t kernel_mul_mm_tensor_f16<block_q4_K,    QK_NL, dequantize_q4_K>;
template [[host_name("kernel_mul_mm_nax_f16_q5_K")]]    kernel mul_mm_tensor_f16_t kernel_mul_mm_tensor_f16<block_q5_K,    QK_NL, dequantize_q5_K>;
template [[host_name("kernel_mul_mm_nax_f16_q6_K")]]    kernel mul_mm_tensor_f16_t kernel_mul_mm_tensor_f16<block_q6_K,    QK_NL, dequantize_q6_K>;
template [[host_name("kernel_mul_mm_nax_f16_iq2_xxs")]] kernel mul_mm_tensor_f16_t kernel_mul_mm_tensor_f16<block_iq2_xxs, QK_NL, dequantize_iq2_xxs>;
template [[host_name("kernel_mul_mm_nax_f16_iq2_xs")]]  kernel mul_mm_tensor_f16_t kernel_mul_mm_tensor_f16<block_iq2_xs,  QK_NL, dequantize_iq2_xs>;
template [[host_name("kernel_mul_mm_nax_f16_iq3_xxs")]] kernel mul_mm_tensor_f16_t kernel_mul_mm_tensor_f16<block_iq3_xxs, QK_NL, dequantize_iq3_xxs>;
template [[host_name("kernel_mul_mm_nax_f16_iq3_s")]]   kernel mul_mm_tensor_f16_t kernel_mul_mm_tensor_f16<block_iq3_s,   QK_NL, dequantize_iq3_s>;
template [[host_name("kernel_mul_mm_nax_f16_iq2_s")]]   kernel mul_mm_tensor_f16_t kernel_mul_mm_tensor_f16<block_iq2_s,   QK_NL, dequantize_iq2_s>;
template [[host_name("kernel_mul_mm_nax_f16_iq1_s")]]   kernel mul_mm_tensor_f16_t kernel_mul_mm_tensor_f16<block_iq1_s,   QK_NL, dequantize_iq1_s>;
template [[host_name("kernel_mul_mm_nax_f16_iq1_m")]]   kernel mul_mm_tensor_f16_t kernel_mul_mm_tensor_f16<block_iq1_m,   QK_NL, dequantize_iq1_m>;
template [[host_name("kernel_mul_mm_nax_f16_iq4_nl")]]  kernel mul_mm_tensor_f16_t kernel_mul_mm_tensor_f16<block_iq4_nl,  2,     dequantize_iq4_nl>;
template [[host_name("kernel_mul_mm_nax_f16_iq4_xs")]]  kernel mul_mm_tensor_f16_t kernel_mul_mm_tensor_f16<block_iq4_xs,  QK_NL, dequantize_iq4_xs>;

typedef decltype(kernel_mul_mm_tensor_f16_epi<float4x4, 1, dequantize_f32>) mul_mm_tensor_f16_epi_t;

template [[host_name("kernel_mul_mm_nax_f16_epi_f32")]]     kernel mul_mm_tensor_f16_epi_t kernel_mul_mm_tensor_f16_epi<float4x4,      1,     dequantize_f32>;
template [[host_name("kernel_mul_mm_nax_f16_epi_f16")]]     kernel mul_mm_tensor_f16_epi_t kernel_mul_mm_tensor_f16_epi<half4x4,       1,     dequantize_f16>;
template [[host_name("kernel_mul_mm_nax_f16_epi_q4_0")]]    kernel mul_mm_tensor_f16_epi_t kernel_mul_mm_tensor_f16_epi<block_q4_0,    2,     dequantize_q4_0>;
template [[host_name("kernel_mul_mm_nax_f16_epi_q4_1")]]    kernel mul_mm_tensor_f16_epi_t kernel_mul_mm_tensor_f16_epi<block_q4_1,    2,     dequantize_q4_1>;
template [[host_name("kernel_mul_mm_nax_f16_epi_q5_0")]]    kernel mul_mm_tensor_f16_epi_t kernel_mul_mm_tensor_f16_epi<block_q5_0,    2,     dequantize_q5_0>;
template [[host_name("kernel_mul_mm_nax_f16_epi_q5_1")]]    kernel mul_mm_tensor_f16_epi_t kernel_mul_mm_tensor_f16_epi<block_q5_1,    2,     dequantize_q5_1>;
template [[host_name("kernel_mul_mm_nax_f16_epi_q8_0")]]    kernel mul_mm_tensor_f16_epi_t kernel_mul_mm_tensor_f16_epi<block_q8_0,    2,     dequantize_q8_0>;
template [[host_name("kernel_mul_mm_nax_f16_epi_mxfp4")]]   kernel mul_mm_tensor_f16_epi_t kernel_mul_mm_tensor_f16_epi<block_mxfp4,   2,     dequantize_mxfp4>;
template [[host_name("kernel_mul_mm_nax_f16_epi_q2_K")]]    kernel mul_mm_tensor_f16_epi_t kernel_mul_mm_tensor_f16_epi<block_q2_K,    QK_NL, dequantize_q2_K>;
template [[host_name("kernel_mul_mm_nax_f16_epi_q3_K")]]    kernel mul_mm_tensor_f16_epi_t kernel_mul_mm_tensor_f16_epi<block_q3_K,    QK_NL, dequantize_q3_K>;
template [[host_name("kernel_mul_mm_nax_f16_epi_q4_K")]]    kernel mul_mm_tensor_f16_epi_t kernel_mul_mm_tensor_f16_epi<block_q4_K,    QK_NL, dequantize_q4_K>;
template [[host_name("kernel_mul_mm_nax_f16_epi_q5_K")]]    kernel mul_mm_tensor_f16_epi_t kernel_mul_mm_tensor_f16_epi<block_q5_K,    QK_NL, dequantize_q5_K>;
template [[host_name("kernel_mul_mm_nax_f16_epi_q6_K")]]    kernel mul_mm_tensor_f16_epi_t kernel_mul_mm_tensor_f16_epi<block_q6_K,    QK_NL, dequantize_q6_K>;
template [[host_name("kernel_mul_mm_nax_f16_epi_iq2_xxs")]] kernel mul_mm_tensor_f16_epi_t kernel_mul_mm_tensor_f16_epi<block_iq2_xxs, QK_NL, dequantize_iq2_xxs>;
template [[host_name("kernel_mul_mm_nax_f16_epi_iq2_xs")]]  kernel mul_mm_tensor_f16_epi_t kernel_mul_mm_tensor_f16_epi<block_iq2_xs,  QK_NL, dequantize_iq2_xs>;
template [[host_name("kernel_mul_mm_nax_f16_epi_iq3_xxs")]] kernel mul_mm_tensor_f16_epi_t kernel_mul_mm_tensor_f16_epi<block_iq3_xxs, QK_NL, dequantize_iq3_xxs>;
template [[host_name("kernel_mul_mm_nax_f16_epi_iq3_s")]]   kernel mul_mm_tensor_f16_epi_t kernel_mul_mm_tensor_f16_epi<block_iq3_s,   QK_NL, dequantize_iq3_s>;
template [[host_name("kernel_mul_mm_nax_f16_epi_iq2_s")]]   kernel mul_mm_tensor_f16_epi_t kernel_mul_mm_tensor_f16_epi<block_iq2_s,   QK_NL, dequantize_iq2_s>;
template [[host_name("kernel_mul_mm_nax_f16_epi_iq1_s")]]   kernel mul_mm_tensor_f16_epi_t kernel_mul_mm_tensor_f16_epi<block_iq1_s,   QK_NL, dequantize_iq1_s>;
template [[host_name("kernel_mul_mm_nax_f16_epi_iq1_m")]]   kernel mul_mm_tensor_f16_epi_t kernel_mul_mm_tensor_f16_epi<block_iq1_m,   QK_NL, dequantize_iq1_m>;
template [[host_name("kernel_mul_mm_nax_f16_epi_iq4_nl")]]  kernel mul_mm_tensor_f16_epi_t kernel_mul_mm_tensor_f16_epi<block_iq4_nl,  2,     dequantize_iq4_nl>;
template [[host_name("kernel_mul_mm_nax_f16_epi_iq4_xs")]]  kernel mul_mm_tensor_f16_epi_t kernel_mul_mm_tensor_f16_epi<block_iq4_xs,  QK_NL, dequantize_iq4_xs>;
#endif

//
// indirect matrix-matrix multiplication
//

typedef decltype(kernel_mul_mm_id<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, float4x4, 1, dequantize_f32, float, float4x4, float, float2x4>) mul_mm_id;

template [[host_name("kernel_mul_mm_id_f32_f32")]]     kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_f16_f32")]]     kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,     half,   half4x4,   float, float2x4>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_bf16_f32")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat4x4, simdgroup_bfloat8x8, bfloat, bfloat2x4, simdgroup_bfloat8x8, bfloat4x4,     1,     dequantize_bf16,    bfloat, bfloat4x4, float, float2x4>;
#endif
template [[host_name("kernel_mul_mm_id_q4_0_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q4_1_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_1,    2,     dequantize_q4_1,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q5_0_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_0,    2,     dequantize_q5_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q5_1_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_1,    2,     dequantize_q5_1,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q8_0_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_mxfp4_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q2_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q3_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q3_K,    QK_NL, dequantize_q3_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q4_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q5_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q6_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq2_xxs_f32")]] kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq2_xs_f32")]]  kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq3_xxs_f32")]] kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq3_s_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq2_s_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq1_s_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq1_m_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq4_nl_f32")]]  kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_nl,  2,     dequantize_iq4_nl,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq4_xs_f32")]]  kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  float, float2x4>;

template [[host_name("kernel_mul_mm_id_f32_f16")]]     kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_f16_f16")]]     kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,     half,   half4x4,   half, half2x4>;
template [[host_name("kernel_mul_mm_id_q4_0_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q4_1_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_1,    2,     dequantize_q4_1,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q5_0_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_0,    2,     dequantize_q5_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q5_1_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_1,    2,     dequantize_q5_1,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q8_0_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_mxfp4_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q2_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q3_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q3_K,    QK_NL, dequantize_q3_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q4_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q5_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q6_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq2_xxs_f16")]] kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq2_xs_f16")]]  kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq3_xxs_f16")]] kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq3_s_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq2_s_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq1_s_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq1_m_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq4_nl_f16")]]  kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_nl,  2,     dequantize_iq4_nl,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq4_xs_f16")]]  kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  half, half2x4>;

#ifdef GGML_METAL_HAS_TENSOR
typedef decltype(kernel_mul_mm_id_tensor<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, float4x4, 1, dequantize_f32, float, float4x4, float, float2x4>) mul_mm_id_tensor_t;

template [[host_name("kernel_mul_mm_id_tensor_f32_f32")]]     kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_tensor_f16_f32")]]     kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,     half,   half4x4,   float, float2x4>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_tensor_bf16_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<bfloat, bfloat4x4, simdgroup_bfloat8x8, bfloat, bfloat2x4, simdgroup_bfloat8x8, bfloat4x4,     1,     dequantize_bf16,    bfloat, bfloat4x4, float, float2x4>;
#endif
template [[host_name("kernel_mul_mm_id_tensor_q4_0_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_tensor_q4_1_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_1,    2,     dequantize_q4_1,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_tensor_q5_0_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_0,    2,     dequantize_q5_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_tensor_q5_1_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_1,    2,     dequantize_q5_1,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_tensor_q8_0_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_tensor_mxfp4_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_tensor_q2_K_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_tensor_q3_K_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q3_K,    QK_NL, dequantize_q3_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_tensor_q4_K_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_tensor_q5_K_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_tensor_q6_K_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xxs_f32")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xs_f32")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_xxs_f32")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_s_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_s_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_tensor_iq1_s_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_tensor_iq1_m_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_tensor_iq4_nl_f32")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_nl,  2,     dequantize_iq4_nl,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_tensor_iq4_xs_f32")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  float, float2x4>;

template [[host_name("kernel_mul_mm_id_tensor_f32_f16")]]     kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_tensor_f16_f16")]]     kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,     half,   half4x4,   half, half2x4>;
template [[host_name("kernel_mul_mm_id_tensor_q4_0_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_tensor_q4_1_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_1,    2,     dequantize_q4_1,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_tensor_q5_0_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_0,    2,     dequantize_q5_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_tensor_q5_1_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_1,    2,     dequantize_q5_1,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_tensor_q8_0_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_tensor_mxfp4_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_tensor_q2_K_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_tensor_q3_K_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q3_K,    QK_NL, dequantize_q3_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_tensor_q4_K_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_tensor_q5_K_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_tensor_q6_K_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xxs_f16")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xs_f16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_xxs_f16")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_s_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_s_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_tensor_iq1_s_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_tensor_iq1_m_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_tensor_iq4_nl_f16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_nl,  2,     dequantize_iq4_nl,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_tensor_iq4_xs_f16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  half, half2x4>;
#endif

//
// matrix-vector multiplication
//

typedef void (kernel_mul_mv_disp_t)(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg);

typedef void (kernel_mul_mv2_disp_t)(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg);

template<kernel_mul_mv_disp_t disp_fn>
void mmv_fn(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg) {
    disp_fn(args, src0, src1, dst, tgpig, tiisg);
}

template<kernel_mul_mv2_disp_t disp_fn>
void mmv_fn(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg) {
    disp_fn(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(mmv_fn<kernel_mul_mv_t_t_disp<half, half, ggml_metal_kargs_mul_mv>>) mul_mv_disp_fn_t;

template<mul_mv_disp_fn_t disp_fn>
kernel void kernel_mul_mv_id(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        uint3  ntg[[threads_per_threadgroup]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int iid1 = tgpig.z/args.nei0;
    const int idx  = tgpig.z%args.nei0;

    const int32_t i02 = ((device const int32_t *) (ids + iid1*args.nbi1))[idx];

    const int64_t i11 = idx % args.ne11;
    const int64_t i12 = iid1;

    const int64_t i1 = idx;
    const int64_t i2 = i12;

    device char * dst_cur = dst + (i1*args.ne0 + i2*args.ne1*args.ne0)*sizeof(float);

    // Super-Expert bypass passes negative expert IDs (-1) for skipped slots: zero output cleanly.
    if (i02 < 0 || i02 >= args.ne02) {
        if (tgpig.x == 0) {
            device float * dst_f = (device float *) dst_cur;
            const uint stride = ntg.x * ntg.y * ntg.z;
            for (int r = int(tiitg); r < args.ne0; r += int(stride)) {
                dst_f[r] = 0.0f;
            }
        }
        return;
    }

    tgpig.z = 0;

    device const char * src0_cur = src0s + i02*args.nb02;
    device const char * src1_cur = src1  + i11*args.nb11 + i12*args.nb12;

    ggml_metal_kargs_mul_mv args0 = {
        /*.ne00 =*/ args.ne00,
        /*.ne01 =*/ args.ne01,
        /*.ne02 =*/ 1, // args.ne02,
        /*.nb00 =*/ args.nb00,
        /*.nb01 =*/ args.nb01,
        /*.nb02 =*/ args.nb02,
        /*.nb03 =*/ args.nb02, // args.ne02 == 1
        /*.ne10 =*/ args.ne10,
        /*.ne11 =*/ 1, // args.ne11,
        /*.ne12 =*/ 1, // args.ne12,
        /*.nb10 =*/ args.nb10,
        /*.nb11 =*/ args.nb11,
        /*.nb12 =*/ args.nb12,
        /*.nb13 =*/ args.nb12, // ne12 == 1
        /*.ne0  =*/ args.ne0,
        /*.ne1  =*/ 1, // args.ne1,
        /*.nr0  =*/ args.nr0,
        /*.r2   =*/ 1,
        /*.r3   =*/ 1,
    };

    disp_fn(
        args0,
        /* src0 */ src0_cur,
        /* src1 */ src1_cur,
        /* dst  */ dst_cur,
        shmem,
        tgpig,
        tiitg,
        tiisg,
        sgitg);
}

typedef decltype(kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<float, float>>>) kernel_mul_mv_id_t;

typedef decltype(kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<float, float4, float, float4>>>) kernel_mul_mv_id_4_t;

template [[host_name("kernel_mul_mv_id_f32_f32")]]     kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<float, float>>>;
template [[host_name("kernel_mul_mv_id_f16_f32")]]     kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<half,  float>>>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_id_bf16_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<bfloat, float>>>;
#endif
template [[host_name("kernel_mul_mv_id_f32_f32_4")]]   kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<float, float4, float, float4>>>;
template [[host_name("kernel_mul_mv_id_f16_f32_4")]]   kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<half,  half4,  float, float4>>>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_id_bf16_f32_4")]]  kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<bfloat, bfloat4, float, float4>>>;
#endif

template [[host_name("kernel_mul_mv_id_q8_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0>>>;

template [[host_name("kernel_mul_mv_id_q4_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q4_0, N_R0_Q4_0>>>;
template [[host_name("kernel_mul_mv_id_q4_1_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q4_1, N_R0_Q4_1>>>;
template [[host_name("kernel_mul_mv_id_q5_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q5_0, N_R0_Q5_0>>>;
template [[host_name("kernel_mul_mv_id_q5_1_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q5_1, N_R0_Q5_1>>>;

template [[host_name("kernel_mul_mv_id_mxfp4_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_mxfp4_f32_impl<N_R0_MXFP4>>>;

template [[host_name("kernel_mul_mv_id_q2_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q2_K_f32_impl   <N_R0_Q2_K>>>;
template [[host_name("kernel_mul_mv_id_q3_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q3_K_f32_impl   <N_R0_Q3_K>>>;
template [[host_name("kernel_mul_mv_id_q4_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q4_K_f32_impl   <N_R0_Q4_K>>>;
template [[host_name("kernel_mul_mv_id_q5_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q5_K_f32_impl   <N_R0_Q5_K>>>;
template [[host_name("kernel_mul_mv_id_q6_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q6_K_f32_impl   <N_R0_Q6_K>>>;
template [[host_name("kernel_mul_mv_id_iq1_s_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq1_s_f32_impl  <N_R0_IQ1_S>>>;
template [[host_name("kernel_mul_mv_id_iq1_m_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq1_m_f32_impl  <N_R0_IQ1_M>>>;
template [[host_name("kernel_mul_mv_id_iq2_xxs_f32")]] kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_xxs_f32_impl<N_R0_IQ2_XXS>>>;
template [[host_name("kernel_mul_mv_id_iq2_xs_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_xs_f32_impl <N_R0_IQ2_XS>>>;
template [[host_name("kernel_mul_mv_id_iq3_xxs_f32")]] kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq3_xxs_f32_impl<N_R0_IQ3_XXS>>>;
template [[host_name("kernel_mul_mv_id_iq3_s_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq3_s_f32_impl  <N_R0_IQ3_S>>>;
template [[host_name("kernel_mul_mv_id_iq2_s_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_s_f32_impl  <N_R0_IQ2_S>>>;
template [[host_name("kernel_mul_mv_id_iq4_nl_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq4_nl_f32_impl <N_R0_IQ4_NL>>>;
template [[host_name("kernel_mul_mv_id_iq4_xs_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq4_xs_f32_impl <N_R0_IQ4_XS>>>;

kernel void kernel_pool_2d_max_f32(
        constant    ggml_metal_kargs_pool_2d & args,
        device  const float * src0,
        device        float * dst,
        uint        gid[[thread_position_in_grid]]) {

    if (gid >= args.np) {
        return;
    }

    const int idx = gid;
    const int I_HW = args.IH * args.IW;
    const int O_HW = args.OH * args.OW;
    const int nc = idx / O_HW;
    const int cur_oh = idx % O_HW / args.OW;
    const int cur_ow = idx % O_HW % args.OW;

    device const float * i_ptr = src0 + nc * I_HW;
    device       float * o_ptr = dst  + nc * O_HW;

    const int start_h = cur_oh * args.s1 - args.p1;
    const int bh = MAX(0,  start_h);
    const int eh = MIN(args.IH, start_h + args.k1);
    const int start_w = cur_ow * args.s0 - args.p0;
    const int bw = MAX(0,  start_w);
    const int ew = MIN(args.IW, start_w + args.k0);

    float res = -INFINITY;

    for (int i = bh; i < eh; i += 1) {
        for (int j = bw; j < ew; j += 1) {
            res = MAX(res, i_ptr[i * args.IW + j]);
        }
    }

    o_ptr[cur_oh * args.OW + cur_ow] = res;
}

kernel void kernel_pool_2d_avg_f32(
        constant    ggml_metal_kargs_pool_2d & args,
        device  const float * src0,
        device        float * dst,
        uint        gid[[thread_position_in_grid]]) {

    if (gid >= args.np) {
        return;
    }

    const int idx = gid;
    const int I_HW = args.IH * args.IW;
    const int O_HW = args.OH * args.OW;
    const int nc = idx / O_HW;
    const int cur_oh = idx % O_HW / args.OW;
    const int cur_ow = idx % O_HW % args.OW;

    device const float * i_ptr = src0 + nc * I_HW;
    device       float * o_ptr = dst  + nc * O_HW;

    const int start_h = cur_oh * args.s1 - args.p1;
    const int bh = MAX(0,  start_h);
    const int eh = MIN(args.IH, start_h + args.k1);
    const int start_w = cur_ow * args.s0 - args.p0;
    const int bw = MAX(0,  start_w);
    const int ew = MIN(args.IW, start_w + args.k0);
    // const float scale = 1. / ((eh - bh) * (ew - bw));
    const float scale = 1. / (args.k0 * args.k1);

    float res = 0;

    for (int i = bh; i < eh; i += 1) {
        for (int j = bw; j < ew; j += 1) {
            float cur = i_ptr[i * args.IW + j];
            res += cur * scale;
        }
    }

    o_ptr[cur_oh * args.OW + cur_ow] = res;
}


kernel void kernel_pool_1d_max_f32(
        constant        ggml_metal_kargs_pool_1d & args,
        device  const   float * src,
        device          float * dst,
        uint            gid [[thread_position_in_grid]]
) {

    if (gid >= args.np) {
        return;
    }

    const int ow  = (int)gid % args.OW;
    const int row = (int)gid / args.OW;

    const int base = ow * args.s0 - args.p0;

    float acc = -INFINITY;

    const int src_off = row * args.IW;
    const int dst_off = row * args.OW;

    for (int ki = 0; ki < args.k0; ++ki) {
        int j = base + ki;
        if (j < 0 || j >= args.IW){
            continue;
        }
        float v = src[src_off + j];
        acc = max(acc, v);
    }

    dst[dst_off + ow] = acc;
}

kernel void kernel_pool_1d_avg_f32(
        constant        ggml_metal_kargs_pool_1d & args,
        device  const   float * src,
        device          float * dst,
        uint            gid [[thread_position_in_grid]]
) {

    if (gid >= args.np) {
        return;
    }

    const int ow  = (int)gid % args.OW;
    const int row = (int)gid / args.OW;

    const int base = ow * args.s0 - args.p0;

    float acc = 0.0f;
    int   cnt = 0;

    const int src_off = row * args.IW;
    const int dst_off = row * args.OW;

    for (int ki = 0; ki < args.k0; ++ki) {
        const int j = base + ki;
        if (j < 0 || j >= args.IW) {
            continue;
        }
        acc += src[src_off + j];
        cnt += 1;
    }

    dst[dst_off + ow] = (cnt > 0) ? (acc / (float)cnt) : 0.0f;
}

kernel void kernel_opt_step_adamw_f32(
        constant    ggml_metal_kargs_opt_step_adamw & args,
        device       float * x,
        device const float * g,
        device       float * g_m,
        device       float * g_v,
        device const float * pars,
        uint        gid[[thread_position_in_grid]]) {

    if (gid >= args.np) {
        return;
    }

    const float alpha  = pars[0];
    const float beta1  = pars[1];
    const float beta2  = pars[2];
    const float eps    = pars[3];
    const float wd     = pars[4];
    const float beta1h = pars[5];
    const float beta2h = pars[6];

    const float gi = g[gid];
    const float gmi = g_m[gid] * beta1 +      gi * (1.0f - beta1);
    const float gvi = g_v[gid] * beta2 + gi * gi * (1.0f - beta2);

    g_m[gid] = gmi;
    g_v[gid] = gvi;

    const float mh =      gmi * beta1h;
    const float vh = sqrt(gvi * beta2h) + eps;

    x[gid] = x[gid] * (1.0f - alpha * wd) - alpha * mh / vh;
}

kernel void kernel_opt_step_sgd_f32(
        constant    ggml_metal_kargs_opt_step_sgd & args,
        device       float * x,
        device const float * g,
        device const float * pars,
        uint        gid[[thread_position_in_grid]]) {

    if (gid >= args.np) {
        return;
    }

    x[gid] = x[gid] * (1.0f - pars[0] * pars[1]) - pars[0] * g[gid];
}

template<typename T>
kernel void kernel_memset(
        constant ggml_metal_kargs_memset & args,
        device T * dst,
        uint tpig[[thread_position_in_grid]]) {
    dst[tpig] = args.val;
}

typedef decltype(kernel_memset<int64_t>) kernel_memset_t;

template [[host_name("kernel_memset_i64")]] kernel kernel_memset_t kernel_memset<int64_t>;

constant short FC_count_equal_nsg [[function_constant(FC_COUNT_EQUAL + 0)]];

template<typename T>
kernel void kernel_count_equal(
        constant ggml_metal_kargs_count_equal & args,
        device   const char * src0,
        device   const char * src1,
        device   atomic_int * dst,
        threadgroup int32_t * shmem_i32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const short NSG = FC_count_equal_nsg;

    const int i3 = tgpig.z;
    const int i2 = tgpig.y;
    const int i1 = tgpig.x;

    if (i3 >= args.ne03 || i2 >= args.ne02 || i1 >= args.ne01) {
        return;
    }

    int sum = 0;

    device const char * base0 = src0 + i1*args.nb01 + i2*args.nb02 + i3*args.nb03;
    device const char * base1 = src1 + i1*args.nb11 + i2*args.nb12 + i3*args.nb13;

    for (int64_t i0 = tpitg.x; i0 < args.ne00; i0 += ntg.x) {
        const T v0 = *(device const T *)(base0 + i0*args.nb00);
        const T v1 = *(device const T *)(base1 + i0*args.nb10);
        sum += (v0 == v1);
    }

    sum = simd_sum(sum);

    if (tiisg == 0) {
        shmem_i32[sgitg] = sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float v = 0.0f;
        if (tpitg.x < NSG) {
            v = shmem_i32[tpitg.x];
        }

        float total = simd_sum(v);
        if (tpitg.x == 0) {
            atomic_fetch_add_explicit(dst, (int32_t) total, memory_order_relaxed);
        }
    }
}

typedef decltype(kernel_count_equal<int32_t>) kernel_count_equal_t;

template [[host_name("kernel_count_equal_i32")]] kernel kernel_count_equal_t kernel_count_equal<int32_t>;

// ============================================================================
// Newt Custom Inference Ops (Metal Native Compute Kernels)
// ============================================================================

kernel void kernel_zero_f32(
        constant ggml_metal_kargs_zero_f32 & args,
        device float * dst,
        uint gid [[thread_position_in_grid]]) {
    if (int64_t(gid) < args.n) {
        dst[gid] = 0.0f;
    }
}

kernel void kernel_add_scaled_f32(
        constant ggml_metal_kargs_add_scaled & args,
        device const float * src0,
        device const float * src1,
        device       float * dst,
        uint gid [[thread_position_in_grid]]) {
    if (int64_t(gid) < args.n) {
        dst[gid] = src0[gid] + args.scale * src1[gid];
    }
}

kernel void kernel_littlebit_unpack(
        constant ggml_metal_kargs_littlebit_unpack & args,
        device const char * src0,
        device       char * dst,
        uint2 gid [[thread_position_in_grid]]) {
    const int j   = int(gid.x);
    const int row = int(gid.y);
    if (j >= args.r || row >= args.rows) {
        return;
    }
    const uchar b = ((device const uchar *)(src0 + uint64_t(row) * args.nb01))[j >> 3];
    const float val = ((b >> (j & 7)) & 1u) ? 1.0f : -1.0f;
    ((device float *)(dst + uint64_t(row) * args.nb1))[j] = val;
}

// LittleBit Phase 1 (v2: NSG=4 simdgroups/TG, vectorized float4/half4 x*g loads)
// Grid: ((rb + 3) / 4, n_pairs, 1), threadgroup: (32, 4, 1)
kernel void kernel_littlebit_p1(
        constant ggml_metal_kargs_littlebit_p1 & args,
        device const char  * v_buf,
        device const char  * g_buf,
        device const char  * l_buf,
        device const char  * x_buf,
        device const char  * ids_buf,
        device       float * a_buf,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int jb   = int(tgpig.x) * 4 + int(sgitg);
    const int pair = int(tgpig.y);
    if (jb >= args.rb || pair >= args.n_pairs) {
        return;
    }

    const int a_stride = args.rb * 8;
    int e = 0;
    device const float * x_col = nullptr;

    if (args.is_id != 0) {
        const int s = pair % args.n_used;
        const int t = pair / args.n_used;
        e = *(device const int32_t *)(ids_buf + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);
        if (e < 0 || e >= args.n_expert) {
            if (tiisg < 8) {
                a_buf[pair * a_stride + jb * 8 + int(tiisg)] = 0.0f;
            }
            return;
        }
        const int ix1 = s % args.n_x;
        x_col = (device const float *)(x_buf + uint64_t(ix1) * args.nb_x1 + uint64_t(t) * args.nb_x2);
    } else {
        x_col = (device const float *)(x_buf + uint64_t(pair) * args.nb_x1);
    }

    device const uchar * vb = (device const uchar *)(v_buf + uint64_t(e) * args.nb_v2) + jb;
    device const half  * ge = (device const half  *)(g_buf + uint64_t(e) * args.nb_g1);
    device const half  * le = (device const half  *)(l_buf + uint64_t(e) * args.nb_l1);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    for (int i = int(tiisg); i < args.d_in; i += 32) {
        const float tv = x_col[i] * float(ge[i]);
        const uint byte = uint(vb[uint64_t(i) * args.nb_v1]);
        acc0 += ((byte >> 0u) & 1u) ? tv : -tv;
        acc1 += ((byte >> 1u) & 1u) ? tv : -tv;
        acc2 += ((byte >> 2u) & 1u) ? tv : -tv;
        acc3 += ((byte >> 3u) & 1u) ? tv : -tv;
        acc4 += ((byte >> 4u) & 1u) ? tv : -tv;
        acc5 += ((byte >> 5u) & 1u) ? tv : -tv;
        acc6 += ((byte >> 6u) & 1u) ? tv : -tv;
        acc7 += ((byte >> 7u) & 1u) ? tv : -tv;
    }

    const float s0 = simd_sum(acc0);
    const float s1 = simd_sum(acc1);
    const float s2 = simd_sum(acc2);
    const float s3 = simd_sum(acc3);
    const float s4 = simd_sum(acc4);
    const float s5 = simd_sum(acc5);
    const float s6 = simd_sum(acc6);
    const float s7 = simd_sum(acc7);

    if (tiisg == 0) {
        const int base_j = jb * 8;
        device float * a_out = a_buf + pair * a_stride + base_j;
        const float vals[8] = { s0, s1, s2, s3, s4, s5, s6, s7 };
        for (int bit = 0; bit < 8; ++bit) {
            const int j = base_j + bit;
            a_out[bit] = (j < args.r) ? (vals[bit] * float(le[j])) : 0.0f;
        }
    }
}

// LittleBit Phase 2 (v2: NSG=4, NR0=4 -> 16 rows/TG, vectorized float4 loads of a_buf shared across 4 rows)
// Grid: ((d_out + 15) / 16, n_pairs, 1), threadgroup: (32, 4, 1)
kernel void kernel_littlebit_p2(
        constant ggml_metal_kargs_littlebit_p2 & args,
        device const char  * u_buf,
        device const char  * h_buf,
        device const float * a_buf,
        device const char  * ids_buf,
        device       char  * dst_buf,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int k0   = (int(tgpig.x) * 4 + int(sgitg)) * 4;
    const int pair = int(tgpig.y);
    if (k0 >= args.d_out || pair >= args.n_pairs) {
        return;
    }
    const int nr = min(4, args.d_out - k0);

    int e = 0;
    device float * dst_row = nullptr;
    if (args.is_id != 0) {
        const int s = pair % args.n_used;
        const int t = pair / args.n_used;
        dst_row = (device float *)(dst_buf + uint64_t(s) * args.nb_d1 + uint64_t(t) * args.nb_d2);
        e = *(device const int32_t *)(ids_buf + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);
        if (e < 0 || e >= args.n_expert) {
            if (tiisg == 0 && args.accum == 0) {
                for (int r = 0; r < nr; ++r) {
                    dst_row[k0 + r] = 0.0f;
                }
            }
            return;
        }
    } else {
        dst_row = (device float *)(dst_buf + uint64_t(pair) * args.nb_d1);
    }

    const int a_stride = args.rb * 8;
    device const uchar * u_base = (device const uchar *)(u_buf + uint64_t(e) * args.nb_u2 + uint64_t(k0) * args.nb_u1);
    device const float4 * ab4   = (device const float4 *)(a_buf + pair * a_stride);

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int jb = int(tiisg); jb < args.rb; jb += 32) {
        const float4 v0 = ab4[jb * 2 + 0];
        const float4 v1 = ab4[jb * 2 + 1];
        for (int r = 0; r < nr; ++r) {
            const uint byte = uint(u_base[uint64_t(r) * args.nb_u1 + uint64_t(jb)]);
            const float4 s0 = float4(
                ((byte >> 0u) & 1u) ? 1.0f : -1.0f,
                ((byte >> 1u) & 1u) ? 1.0f : -1.0f,
                ((byte >> 2u) & 1u) ? 1.0f : -1.0f,
                ((byte >> 3u) & 1u) ? 1.0f : -1.0f);
            const float4 s1 = float4(
                ((byte >> 4u) & 1u) ? 1.0f : -1.0f,
                ((byte >> 5u) & 1u) ? 1.0f : -1.0f,
                ((byte >> 6u) & 1u) ? 1.0f : -1.0f,
                ((byte >> 7u) & 1u) ? 1.0f : -1.0f);
            acc[r] += dot(v0, s0) + dot(v1, s1);
        }
    }

    device const half * he = (device const half *)(h_buf + uint64_t(e) * args.nb_h1);
    for (int r = 0; r < nr; ++r) {
        const float tot = simd_sum(acc[r]);
        if (tiisg == 0) {
            const float y = tot * float(he[k0 + r]);
            if (args.accum != 0) {
                dst_row[k0 + r] += y;
            } else {
                dst_row[k0 + r] = y;
            }
        }
    }
}

#ifdef GGML_METAL_HAS_TENSOR
// LittleBit Phase 1 Metal 4 NAX prefill (BM=64 rank cols, BN=64 tokens, BK=32, 4 independent execution_simdgroup)
// Grid: ((n_tok + 63)/64, (rb + 7)/8, 1), tg: (128, 1, 1), smem: 16384B
kernel void kernel_littlebit_p1_nax(
        constant ggml_metal_kargs_littlebit_p1 & args,
        device const char  * v_buf,
        device const char  * g_buf,
        device const char  * l_buf,
        device const char  * x_buf,
        device       float * a_buf,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int SM = 32;
    constexpr int SN = 32;

    threadgroup half  * sa = (threadgroup half  *)(shmem);
    threadgroup half  * sb = (threadgroup half  *)(shmem + BM * BK * sizeof(half));
    threadgroup float * sc = (threadgroup float *)(shmem);

    const int r0 = int(tgpig.y) * BM; // rank offset (multiple of 64 = 8 bytes of v)
    const int r1 = int(tgpig.x) * BN; // token offset
    const int nr0 = min(BM, args.r - r0);
    const int nr1 = min(BN, args.n_pairs - r1);
    if (nr0 <= 0 || nr1 <= 0) {
        return;
    }

    const short sg_m = sgitg & 1;
    const short sg_n = sgitg >> 1;

    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa + sg_m * SM * BK, dextents<int32_t, 2>(BK, SM));
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb + sg_n * SN * BK, dextents<int32_t, 2>(BK, SN));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(SN, SM, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();

    device const uchar * vb = (device const uchar *) v_buf;
    device const half  * ge = (device const half  *) g_buf;
    device const half  * le = (device const half  *) l_buf;

    // A load: 128 threads -> k_loc = tiitg & 31 (0..31), jb_pair = tiitg >> 5 (0..3 -> 2 bytes = 16 rank cols)
    const short k_loc   = tiitg & 31;
    const short jb_pair = tiitg >> 5;
    const int   jb0     = (r0 >> 3) + jb_pair * 2;
    const int   jb1     = jb0 + 1;

    // B load: 128 threads -> 4 threads per row (8 floats/thread -> half4 x 2), 2 passes for 64 rows
    const short ib0 = tiitg & 3;  // 0..3 -> k offset 8*ib0
    const short rb0 = tiitg >> 2; // 0..31
    const short lrb0 = min(int(rb0),      nr1 - 1);
    const short lrb1 = min(int(rb0 + 32), nr1 - 1);

    for (int k = 0; k < args.d_in; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Unpack V[k + k_loc, jb0..jb1] -> sa[(jb_pair*16 + bit)*BK + k_loc]
        {
            const uint b0 = (jb0 < args.rb) ? uint(vb[uint64_t(k + k_loc) * args.nb_v1 + uint64_t(jb0)]) : 0u;
            const uint b1 = (jb1 < args.rb) ? uint(vb[uint64_t(k + k_loc) * args.nb_v1 + uint64_t(jb1)]) : 0u;
            const int rm0 = jb_pair * 16;
            FOR_UNROLL (int bit = 0; bit < 8; ++bit) {
                sa[(rm0 + bit    ) * BK + k_loc] = (jb0 < args.rb) ? (((b0 >> uint(bit)) & 1u) ? half(1.0h) : half(-1.0h)) : half(0.0h);
                sa[(rm0 + 8 + bit) * BK + k_loc] = (jb1 < args.rb) ? (((b1 >> uint(bit)) & 1u) ? half(1.0h) : half(-1.0h)) : half(0.0h);
            }
        }

        // Load X * G -> sb
        {
            const int ki = k + 8 * ib0;
            const half4 g0 = *(device const half4 *)(ge + ki + 0);
            const half4 g1 = *(device const half4 *)(ge + ki + 4);
            device const float4 * x0 = (device const float4 *)(x_buf + uint64_t(r1 + lrb0) * args.nb_x1) + (ki >> 2);
            device const float4 * x1 = (device const float4 *)(x_buf + uint64_t(r1 + lrb1) * args.nb_x1) + (ki >> 2);
            threadgroup half4 * d0 = (threadgroup half4 *)(sb + rb0 * BK + 8 * ib0);
            threadgroup half4 * d1 = (threadgroup half4 *)(sb + (rb0 + 32) * BK + 8 * ib0);
            d0[0] = half4(x0[0]) * g0; d0[1] = half4(x0[1]) * g1;
            d1[0] = half4(x1[0]) * g0; d1[1] = half4(x1[1]) * g1;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(0, 0);
        auto sB = tB.slice(0, 0);
        mm.run(sB, sA, cT);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * sc_sg = sc + sgitg * (SM * SN);
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_sg, dextents<int32_t, 2>(SM, SN));
    cT.store(tC);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const int a_stride = args.rb * 8;
    const int sr0 = r0 + sg_m * SM;
    const int sr1 = r1 + sg_n * SN;
    const int snr0 = min(SM, a_stride - sr0);
    const int snr1 = min(SN, args.n_pairs - sr1);
    if (snr0 > 0 && snr1 > 0 && tiisg < snr0) {
        const int j = sr0 + int(tiisg);
        const float lv = (j < args.r) ? float(le[j]) : 0.0f;
        for (int t = 0; t < snr1; ++t) {
            a_buf[(sr1 + t) * a_stride + j] = sc_sg[t * SM + int(tiisg)] * lv;
        }
    }
}

// LittleBit Phase 2 Metal 4 NAX prefill (BM=64 d_out, BN=64 tokens, BK=32, 4 independent execution_simdgroup)
// Grid: ((n_tok + 63)/64, (d_out + 63)/64, 1), tg: (128, 1, 1), smem: 16384B
kernel void kernel_littlebit_p2_nax(
        constant ggml_metal_kargs_littlebit_p2 & args,
        device const char  * u_buf,
        device const char  * h_buf,
        device const float * a_buf,
        device       char  * dst_buf,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int SM = 32;
    constexpr int SN = 32;

    threadgroup half  * sa = (threadgroup half  *)(shmem);
    threadgroup half  * sb = (threadgroup half  *)(shmem + BM * BK * sizeof(half));
    threadgroup float * sc = (threadgroup float *)(shmem);

    const int r0 = int(tgpig.y) * BM;
    const int r1 = int(tgpig.x) * BN;
    const int nr0 = min(BM, args.d_out - r0);
    const int nr1 = min(BN, args.n_pairs - r1);
    if (nr0 <= 0 || nr1 <= 0) {
        return;
    }

    const short sg_m = sgitg & 1;
    const short sg_n = sgitg >> 1;

    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa + sg_m * SM * BK, dextents<int32_t, 2>(BK, SM));
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb + sg_n * SN * BK, dextents<int32_t, 2>(BK, SN));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(SN, SM, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();

    const int a_stride = args.rb * 8;
    const short row_a = tiitg >> 1; // 0..63
    const short half_k = tiitg & 1; // 0 or 1 (2 bytes = 16 bits)
    const int   lr0 = min(int(row_a), nr0 - 1);
    device const uchar * u_row = (device const uchar *)(u_buf + uint64_t(r0 + lr0) * args.nb_u1);

    const short ib0  = tiitg & 3;
    const short rb0  = tiitg >> 2;
    const short lrb0 = min(int(rb0),      nr1 - 1);
    const short lrb1 = min(int(rb0 + 32), nr1 - 1);

    for (int jb0 = 0; jb0 < args.rb; jb0 += 4) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Unpack 2 bytes of U -> 16 contiguous halfs in sa
        {
            const uint b0 = uint(u_row[jb0 + half_k * 2 + 0]);
            const uint b1 = uint(u_row[jb0 + half_k * 2 + 1]);
            threadgroup half4 * sa4 = (threadgroup half4 *)(sa + row_a * BK + half_k * 16);
            sa4[0] = half4(((b0>>0u)&1u)?1.0h:-1.0h, ((b0>>1u)&1u)?1.0h:-1.0h, ((b0>>2u)&1u)?1.0h:-1.0h, ((b0>>3u)&1u)?1.0h:-1.0h);
            sa4[1] = half4(((b0>>4u)&1u)?1.0h:-1.0h, ((b0>>5u)&1u)?1.0h:-1.0h, ((b0>>6u)&1u)?1.0h:-1.0h, ((b0>>7u)&1u)?1.0h:-1.0h);
            sa4[2] = half4(((b1>>0u)&1u)?1.0h:-1.0h, ((b1>>1u)&1u)?1.0h:-1.0h, ((b1>>2u)&1u)?1.0h:-1.0h, ((b1>>3u)&1u)?1.0h:-1.0h);
            sa4[3] = half4(((b1>>4u)&1u)?1.0h:-1.0h, ((b1>>5u)&1u)?1.0h:-1.0h, ((b1>>6u)&1u)?1.0h:-1.0h, ((b1>>7u)&1u)?1.0h:-1.0h);
        }

        // Load a_buf -> sb
        {
            const int ki = jb0 * 8 + 8 * ib0;
            device const float4 * a0 = (device const float4 *)(a_buf + (r1 + lrb0) * a_stride + ki);
            device const float4 * a1 = (device const float4 *)(a_buf + (r1 + lrb1) * a_stride + ki);
            threadgroup half4 * d0 = (threadgroup half4 *)(sb + rb0 * BK + 8 * ib0);
            threadgroup half4 * d1 = (threadgroup half4 *)(sb + (rb0 + 32) * BK + 8 * ib0);
            d0[0] = half4(a0[0]); d0[1] = half4(a0[1]);
            d1[0] = half4(a1[0]); d1[1] = half4(a1[1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(0, 0);
        auto sB = tB.slice(0, 0);
        mm.run(sB, sA, cT);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * sc_sg = sc + sgitg * (SM * SN);
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_sg, dextents<int32_t, 2>(SM, SN));
    cT.store(tC);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device const half * he = (device const half *) h_buf;
    const int sr0  = r0 + sg_m * SM;
    const int sr1  = r1 + sg_n * SN;
    const int snr0 = min(SM, args.d_out - sr0);
    const int snr1 = min(SN, args.n_pairs - sr1);
    if (snr0 > 0 && snr1 > 0 && tiisg < snr0) {
        const int k = sr0 + int(tiisg);
        const float hk = float(he[k]);
        for (int t = 0; t < snr1; ++t) {
            device float * dst_row = (device float *)(dst_buf + uint64_t(sr1 + t) * args.nb_d1);
            const float y = sc_sg[t * SM + int(tiisg)] * hk;
            if (args.accum != 0) {
                dst_row[k] += y;
            } else {
                dst_row[k] = y;
            }
        }
    }
}
#endif

// LittleBit integer-activation path (W1A8 / W1A6 / W1A4, exact int32 sums + IEEE round-to-even)
kernel void kernel_littlebit_int_q0(
        constant ggml_metal_kargs_littlebit_int & args,
        device const char  * x_buf,
        device const half  * g_buf,
        device       float * s_t_buf,
        device       char  * qt_buf,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const int b = int(tgpig.y);
    if (b >= args.n_tok) {
        return;
    }
    device const float * xb = (device const float *)(x_buf + uint64_t(b) * args.nb_x1);
    float amax = 0.0f;
    for (int i = int(tiisg); i < args.d_in; i += 32) {
        amax = max(amax, fabs(xb[i] * float(g_buf[i])));
    }
    amax = simd_max(amax);
    const float qmax_f = float(args.qmax);
    const float s = (amax > 0.0f) ? precise::divide(amax, qmax_f) : 1.0f;
    if (tiisg == 0) {
        s_t_buf[b] = s;
    }
    device char * qtb = qt_buf + b * args.d_in;
    for (int i = int(tiisg); i < args.d_in; i += 32) {
        const float tv = xb[i] * float(g_buf[i]);
        const float q  = clamp(rint(precise::divide(tv, s)), -qmax_f, qmax_f);
        qtb[i] = char(int(q));
    }
}

kernel void kernel_littlebit_int_p1(
        constant ggml_metal_kargs_littlebit_int & args,
        device const char  * v_buf,
        device const half  * l_buf,
        device const char  * qt_buf,
        device const float * s_t_buf,
        device       float * a_buf,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const int jb = int(tgpig.x);
    const int b  = int(tgpig.y);
    if (jb >= args.rb || b >= args.n_tok) {
        return;
    }
    device const uchar * vb  = (device const uchar *) v_buf;
    device const char  * qtb = qt_buf + b * args.d_in;

    int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    int32_t acc4 = 0, acc5 = 0, acc6 = 0, acc7 = 0;
    for (int i = int(tiisg); i < args.d_in; i += 32) {
        const int32_t q = int32_t(qtb[i]);
        const uint byte = uint(vb[uint64_t(i) * args.nb_v1 + uint64_t(jb)]);
        acc0 += ((byte >> 0u) & 1u) ? q : -q;
        acc1 += ((byte >> 1u) & 1u) ? q : -q;
        acc2 += ((byte >> 2u) & 1u) ? q : -q;
        acc3 += ((byte >> 3u) & 1u) ? q : -q;
        acc4 += ((byte >> 4u) & 1u) ? q : -q;
        acc5 += ((byte >> 5u) & 1u) ? q : -q;
        acc6 += ((byte >> 6u) & 1u) ? q : -q;
        acc7 += ((byte >> 7u) & 1u) ? q : -q;
    }

    const int32_t s0 = simd_sum(acc0);
    const int32_t s1 = simd_sum(acc1);
    const int32_t s2 = simd_sum(acc2);
    const int32_t s3 = simd_sum(acc3);
    const int32_t s4 = simd_sum(acc4);
    const int32_t s5 = simd_sum(acc5);
    const int32_t s6 = simd_sum(acc6);
    const int32_t s7 = simd_sum(acc7);

    if (tiisg == 0) {
        const int a_stride = args.rb * 8;
        const int base_j   = jb * 8;
        const float st     = s_t_buf[b];
        device float * a_out = a_buf + b * a_stride + base_j;
        const int32_t vals[8] = { s0, s1, s2, s3, s4, s5, s6, s7 };
        for (int bit = 0; bit < 8; ++bit) {
            const int j = base_j + bit;
            a_out[bit] = (j < args.r) ? ((float(vals[bit]) * st) * float(l_buf[j])) : 0.0f;
        }
    }
}

kernel void kernel_littlebit_int_q1(
        constant ggml_metal_kargs_littlebit_int & args,
        device const float * a_buf,
        device       float * s_a_buf,
        device       char  * qa_buf,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const int b = int(tgpig.y);
    if (b >= args.n_tok) {
        return;
    }
    const int a_stride = args.rb * 8;
    device const float * ab = a_buf + b * a_stride;
    float amax = 0.0f;
    for (int j = int(tiisg); j < args.r; j += 32) {
        amax = max(amax, fabs(ab[j]));
    }
    amax = simd_max(amax);
    const float qmax_f = float(args.qmax);
    const float s = (amax > 0.0f) ? precise::divide(amax, qmax_f) : 1.0f;
    if (tiisg == 0) {
        s_a_buf[b] = s;
    }
    device char * qab = qa_buf + b * a_stride;
    for (int j = int(tiisg); j < a_stride; j += 32) {
        if (j < args.r) {
            const float q = clamp(rint(precise::divide(ab[j], s)), -qmax_f, qmax_f);
            qab[j] = char(int(q));
        } else {
            qab[j] = 0;
        }
    }
}

kernel void kernel_littlebit_int_p2(
        constant ggml_metal_kargs_littlebit_int & args,
        device const char  * u_buf,
        device const half  * h_buf,
        device const char  * qa_buf,
        device const float * s_a_buf,
        device       char  * dst_buf,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const int k = int(tgpig.x);
    const int b = int(tgpig.y);
    if (k >= args.d_out || b >= args.n_tok) {
        return;
    }
    const int a_stride = args.rb * 8;
    device const uchar * urow = (device const uchar *)(u_buf + uint64_t(k) * args.nb_u1);
    device const char  * qab  = qa_buf + b * a_stride;

    int32_t acc = 0;
    for (int jb = int(tiisg); jb < args.rb; jb += 32) {
        const uint byte = uint(urow[jb]);
        const int  b8   = jb * 8;
        acc += ((byte >> 0u) & 1u) ? int32_t(qab[b8 + 0]) : -int32_t(qab[b8 + 0]);
        acc += ((byte >> 1u) & 1u) ? int32_t(qab[b8 + 1]) : -int32_t(qab[b8 + 1]);
        acc += ((byte >> 2u) & 1u) ? int32_t(qab[b8 + 2]) : -int32_t(qab[b8 + 2]);
        acc += ((byte >> 3u) & 1u) ? int32_t(qab[b8 + 3]) : -int32_t(qab[b8 + 3]);
        acc += ((byte >> 4u) & 1u) ? int32_t(qab[b8 + 4]) : -int32_t(qab[b8 + 4]);
        acc += ((byte >> 5u) & 1u) ? int32_t(qab[b8 + 5]) : -int32_t(qab[b8 + 5]);
        acc += ((byte >> 6u) & 1u) ? int32_t(qab[b8 + 6]) : -int32_t(qab[b8 + 6]);
        acc += ((byte >> 7u) & 1u) ? int32_t(qab[b8 + 7]) : -int32_t(qab[b8 + 7]);
    }
    const int32_t tot = simd_sum(acc);
    if (tiisg == 0) {
        device float * dst_row = (device float *)(dst_buf + uint64_t(b) * args.nb_d1);
        dst_row[k] = (float(tot) * s_a_buf[b]) * float(h_buf[k]);
    }
}

// Tequila 1.58-bit (TQ1_58) 5-trit/byte constant LUT (512B, bits [2m..2m+1] = trit_m + 1)
constant ushort k_tq158_lut[256] = {
    0x000u, 0x001u, 0x002u, 0x004u, 0x005u, 0x006u, 0x008u, 0x009u, 0x00au, 0x010u, 0x011u, 0x012u, 0x014u, 0x015u, 0x016u, 0x018u,
    0x019u, 0x01au, 0x020u, 0x021u, 0x022u, 0x024u, 0x025u, 0x026u, 0x028u, 0x029u, 0x02au, 0x040u, 0x041u, 0x042u, 0x044u, 0x045u,
    0x046u, 0x048u, 0x049u, 0x04au, 0x050u, 0x051u, 0x052u, 0x054u, 0x055u, 0x056u, 0x058u, 0x059u, 0x05au, 0x060u, 0x061u, 0x062u,
    0x064u, 0x065u, 0x066u, 0x068u, 0x069u, 0x06au, 0x080u, 0x081u, 0x082u, 0x084u, 0x085u, 0x086u, 0x088u, 0x089u, 0x08au, 0x090u,
    0x091u, 0x092u, 0x094u, 0x095u, 0x096u, 0x098u, 0x099u, 0x09au, 0x0a0u, 0x0a1u, 0x0a2u, 0x0a4u, 0x0a5u, 0x0a6u, 0x0a8u, 0x0a9u,
    0x0aau, 0x100u, 0x101u, 0x102u, 0x104u, 0x105u, 0x106u, 0x108u, 0x109u, 0x10au, 0x110u, 0x111u, 0x112u, 0x114u, 0x115u, 0x116u,
    0x118u, 0x119u, 0x11au, 0x120u, 0x121u, 0x122u, 0x124u, 0x125u, 0x126u, 0x128u, 0x129u, 0x12au, 0x140u, 0x141u, 0x142u, 0x144u,
    0x145u, 0x146u, 0x148u, 0x149u, 0x14au, 0x150u, 0x151u, 0x152u, 0x154u, 0x155u, 0x156u, 0x158u, 0x159u, 0x15au, 0x160u, 0x161u,
    0x162u, 0x164u, 0x165u, 0x166u, 0x168u, 0x169u, 0x16au, 0x180u, 0x181u, 0x182u, 0x184u, 0x185u, 0x186u, 0x188u, 0x189u, 0x18au,
    0x190u, 0x191u, 0x192u, 0x194u, 0x195u, 0x196u, 0x198u, 0x199u, 0x19au, 0x1a0u, 0x1a1u, 0x1a2u, 0x1a4u, 0x1a5u, 0x1a6u, 0x1a8u,
    0x1a9u, 0x1aau, 0x200u, 0x201u, 0x202u, 0x204u, 0x205u, 0x206u, 0x208u, 0x209u, 0x20au, 0x210u, 0x211u, 0x212u, 0x214u, 0x215u,
    0x216u, 0x218u, 0x219u, 0x21au, 0x220u, 0x221u, 0x222u, 0x224u, 0x225u, 0x226u, 0x228u, 0x229u, 0x22au, 0x240u, 0x241u, 0x242u,
    0x244u, 0x245u, 0x246u, 0x248u, 0x249u, 0x24au, 0x250u, 0x251u, 0x252u, 0x254u, 0x255u, 0x256u, 0x258u, 0x259u, 0x25au, 0x260u,
    0x261u, 0x262u, 0x264u, 0x265u, 0x266u, 0x268u, 0x269u, 0x26au, 0x280u, 0x281u, 0x282u, 0x284u, 0x285u, 0x286u, 0x288u, 0x289u,
    0x28au, 0x290u, 0x291u, 0x292u, 0x294u, 0x295u, 0x296u, 0x298u, 0x299u, 0x29au, 0x2a0u, 0x2a1u, 0x2a2u, 0x2a4u, 0x2a5u, 0x2a6u,
    0x2a8u, 0x2a9u, 0x2aau, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u,
};

constant char4 k_tq158_c0[256] = {
    char4(-1,-1,-1,-1), char4( 0,-1,-1,-1), char4( 1,-1,-1,-1), char4(-1, 0,-1,-1), char4( 0, 0,-1,-1), char4( 1, 0,-1,-1), char4(-1, 1,-1,-1), char4( 0, 1,-1,-1),
    char4( 1, 1,-1,-1), char4(-1,-1, 0,-1), char4( 0,-1, 0,-1), char4( 1,-1, 0,-1), char4(-1, 0, 0,-1), char4( 0, 0, 0,-1), char4( 1, 0, 0,-1), char4(-1, 1, 0,-1),
    char4( 0, 1, 0,-1), char4( 1, 1, 0,-1), char4(-1,-1, 1,-1), char4( 0,-1, 1,-1), char4( 1,-1, 1,-1), char4(-1, 0, 1,-1), char4( 0, 0, 1,-1), char4( 1, 0, 1,-1),
    char4(-1, 1, 1,-1), char4( 0, 1, 1,-1), char4( 1, 1, 1,-1), char4(-1,-1,-1, 0), char4( 0,-1,-1, 0), char4( 1,-1,-1, 0), char4(-1, 0,-1, 0), char4( 0, 0,-1, 0),
    char4( 1, 0,-1, 0), char4(-1, 1,-1, 0), char4( 0, 1,-1, 0), char4( 1, 1,-1, 0), char4(-1,-1, 0, 0), char4( 0,-1, 0, 0), char4( 1,-1, 0, 0), char4(-1, 0, 0, 0),
    char4( 0, 0, 0, 0), char4( 1, 0, 0, 0), char4(-1, 1, 0, 0), char4( 0, 1, 0, 0), char4( 1, 1, 0, 0), char4(-1,-1, 1, 0), char4( 0,-1, 1, 0), char4( 1,-1, 1, 0),
    char4(-1, 0, 1, 0), char4( 0, 0, 1, 0), char4( 1, 0, 1, 0), char4(-1, 1, 1, 0), char4( 0, 1, 1, 0), char4( 1, 1, 1, 0), char4(-1,-1,-1, 1), char4( 0,-1,-1, 1),
    char4( 1,-1,-1, 1), char4(-1, 0,-1, 1), char4( 0, 0,-1, 1), char4( 1, 0,-1, 1), char4(-1, 1,-1, 1), char4( 0, 1,-1, 1), char4( 1, 1,-1, 1), char4(-1,-1, 0, 1),
    char4( 0,-1, 0, 1), char4( 1,-1, 0, 1), char4(-1, 0, 0, 1), char4( 0, 0, 0, 1), char4( 1, 0, 0, 1), char4(-1, 1, 0, 1), char4( 0, 1, 0, 1), char4( 1, 1, 0, 1),
    char4(-1,-1, 1, 1), char4( 0,-1, 1, 1), char4( 1,-1, 1, 1), char4(-1, 0, 1, 1), char4( 0, 0, 1, 1), char4( 1, 0, 1, 1), char4(-1, 1, 1, 1), char4( 0, 1, 1, 1),
    char4( 1, 1, 1, 1), char4(-1,-1,-1,-1), char4( 0,-1,-1,-1), char4( 1,-1,-1,-1), char4(-1, 0,-1,-1), char4( 0, 0,-1,-1), char4( 1, 0,-1,-1), char4(-1, 1,-1,-1),
    char4( 0, 1,-1,-1), char4( 1, 1,-1,-1), char4(-1,-1, 0,-1), char4( 0,-1, 0,-1), char4( 1,-1, 0,-1), char4(-1, 0, 0,-1), char4( 0, 0, 0,-1), char4( 1, 0, 0,-1),
    char4(-1, 1, 0,-1), char4( 0, 1, 0,-1), char4( 1, 1, 0,-1), char4(-1,-1, 1,-1), char4( 0,-1, 1,-1), char4( 1,-1, 1,-1), char4(-1, 0, 1,-1), char4( 0, 0, 1,-1),
    char4( 1, 0, 1,-1), char4(-1, 1, 1,-1), char4( 0, 1, 1,-1), char4( 1, 1, 1,-1), char4(-1,-1,-1, 0), char4( 0,-1,-1, 0), char4( 1,-1,-1, 0), char4(-1, 0,-1, 0),
    char4( 0, 0,-1, 0), char4( 1, 0,-1, 0), char4(-1, 1,-1, 0), char4( 0, 1,-1, 0), char4( 1, 1,-1, 0), char4(-1,-1, 0, 0), char4( 0,-1, 0, 0), char4( 1,-1, 0, 0),
    char4(-1, 0, 0, 0), char4( 0, 0, 0, 0), char4( 1, 0, 0, 0), char4(-1, 1, 0, 0), char4( 0, 1, 0, 0), char4( 1, 1, 0, 0), char4(-1,-1, 1, 0), char4( 0,-1, 1, 0),
    char4( 1,-1, 1, 0), char4(-1, 0, 1, 0), char4( 0, 0, 1, 0), char4( 1, 0, 1, 0), char4(-1, 1, 1, 0), char4( 0, 1, 1, 0), char4( 1, 1, 1, 0), char4(-1,-1,-1, 1),
    char4( 0,-1,-1, 1), char4( 1,-1,-1, 1), char4(-1, 0,-1, 1), char4( 0, 0,-1, 1), char4( 1, 0,-1, 1), char4(-1, 1,-1, 1), char4( 0, 1,-1, 1), char4( 1, 1,-1, 1),
    char4(-1,-1, 0, 1), char4( 0,-1, 0, 1), char4( 1,-1, 0, 1), char4(-1, 0, 0, 1), char4( 0, 0, 0, 1), char4( 1, 0, 0, 1), char4(-1, 1, 0, 1), char4( 0, 1, 0, 1),
    char4( 1, 1, 0, 1), char4(-1,-1, 1, 1), char4( 0,-1, 1, 1), char4( 1,-1, 1, 1), char4(-1, 0, 1, 1), char4( 0, 0, 1, 1), char4( 1, 0, 1, 1), char4(-1, 1, 1, 1),
    char4( 0, 1, 1, 1), char4( 1, 1, 1, 1), char4(-1,-1,-1,-1), char4( 0,-1,-1,-1), char4( 1,-1,-1,-1), char4(-1, 0,-1,-1), char4( 0, 0,-1,-1), char4( 1, 0,-1,-1),
    char4(-1, 1,-1,-1), char4( 0, 1,-1,-1), char4( 1, 1,-1,-1), char4(-1,-1, 0,-1), char4( 0,-1, 0,-1), char4( 1,-1, 0,-1), char4(-1, 0, 0,-1), char4( 0, 0, 0,-1),
    char4( 1, 0, 0,-1), char4(-1, 1, 0,-1), char4( 0, 1, 0,-1), char4( 1, 1, 0,-1), char4(-1,-1, 1,-1), char4( 0,-1, 1,-1), char4( 1,-1, 1,-1), char4(-1, 0, 1,-1),
    char4( 0, 0, 1,-1), char4( 1, 0, 1,-1), char4(-1, 1, 1,-1), char4( 0, 1, 1,-1), char4( 1, 1, 1,-1), char4(-1,-1,-1, 0), char4( 0,-1,-1, 0), char4( 1,-1,-1, 0),
    char4(-1, 0,-1, 0), char4( 0, 0,-1, 0), char4( 1, 0,-1, 0), char4(-1, 1,-1, 0), char4( 0, 1,-1, 0), char4( 1, 1,-1, 0), char4(-1,-1, 0, 0), char4( 0,-1, 0, 0),
    char4( 1,-1, 0, 0), char4(-1, 0, 0, 0), char4( 0, 0, 0, 0), char4( 1, 0, 0, 0), char4(-1, 1, 0, 0), char4( 0, 1, 0, 0), char4( 1, 1, 0, 0), char4(-1,-1, 1, 0),
    char4( 0,-1, 1, 0), char4( 1,-1, 1, 0), char4(-1, 0, 1, 0), char4( 0, 0, 1, 0), char4( 1, 0, 1, 0), char4(-1, 1, 1, 0), char4( 0, 1, 1, 0), char4( 1, 1, 1, 0),
    char4(-1,-1,-1, 1), char4( 0,-1,-1, 1), char4( 1,-1,-1, 1), char4(-1, 0,-1, 1), char4( 0, 0,-1, 1), char4( 1, 0,-1, 1), char4(-1, 1,-1, 1), char4( 0, 1,-1, 1),
    char4( 1, 1,-1, 1), char4(-1,-1, 0, 1), char4( 0,-1, 0, 1), char4( 1,-1, 0, 1), char4(-1, 0, 0, 1), char4( 0, 0, 0, 1), char4( 1, 0, 0, 1), char4(-1, 1, 0, 1),
    char4( 0, 1, 0, 1), char4( 1, 1, 0, 1), char4(-1,-1, 1, 1), char4( 0,-1, 1, 1), char4( 1,-1, 1, 1), char4(-1, 0, 1, 1), char4( 0, 0, 1, 1), char4( 1, 0, 1, 1),
    char4(-1, 1, 1, 1), char4( 0, 1, 1, 1), char4( 1, 1, 1, 1), char4( 0, 0, 0, 0), char4( 0, 0, 0, 0), char4( 0, 0, 0, 0), char4( 0, 0, 0, 0), char4( 0, 0, 0, 0),
    char4( 0, 0, 0, 0), char4( 0, 0, 0, 0), char4( 0, 0, 0, 0), char4( 0, 0, 0, 0), char4( 0, 0, 0, 0), char4( 0, 0, 0, 0), char4( 0, 0, 0, 0), char4( 0, 0, 0, 0),
};
constant char k_tq158_c4[256] = {
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,
     1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,
     1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
};

static inline float tq158_dot5_lut(uchar b, float x0, float x1, float x2, float x3, float x4) {
    return dot(float4(k_tq158_c0[b]), float4(x0, x1, x2, x3)) + float(k_tq158_c4[b]) * x4;
}

// Tequila TQ1_58 decode/MoE (v3: NSG=4, NR0=8 -> 32 rows/TG, cooperative sh_x SRAM cache, fused lb.bias + inline SE4 bypass)
// Grid: ((d_out + 31) / 32, n_pairs, 1), threadgroup: (32, 4, 1)
kernel void kernel_tequila_mm(
        constant ggml_metal_kargs_tequila & args,
        device const char * packed_buf,
        device const char * scales_buf,
        device const char * x_buf,
        device const char * ids_buf,
        device const char * bias_buf,
        device       char * dst_buf,
        device const char * lb_bias_buf,
        device const char * se_ids_buf,
        device const char * se_w_buf,
        threadgroup  float * sh_x [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int pair = int(tgpig.y);
    if (pair >= args.n_pairs) {
        return;
    }
    const int r0 = (int(tgpig.x) * 4 + int(sgitg)) * 8;

    int e = 0;
    device const float * x_col   = nullptr;
    device       float * dst_row = nullptr;

    if (args.is_id != 0) {
        const int s = pair % args.n_used;
        const int t = pair / args.n_used;
        dst_row = (device float *)(dst_buf + uint64_t(s) * args.nb_d1 + uint64_t(t) * args.nb_d2);
        e = *(device const int32_t *)(ids_buf + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);
        if (e < 0 || e >= args.n_expert) {
            if (r0 < args.d_out && tiisg == 0) {
                const int nr = min(8, args.d_out - r0);
                for (int r = 0; r < nr; ++r) {
                    dst_row[r0 + r] = 0.0f;
                }
            }
            return;
        }
        const int ix1 = s % args.n_x;
        x_col = (device const float *)(x_buf + uint64_t(ix1) * args.nb_x1 + uint64_t(t) * args.nb_x2);
    } else {
        dst_row = (device float *)(dst_buf + uint64_t(pair) * args.nb_d1);
        x_col   = (device const float *)(x_buf + uint64_t(pair) * args.nb_x1);
    }

    // Cooperatively cache x_col into threadgroup SRAM (reused across all 32 rows in this TG).
    // All 128 threads reach the barrier uniformly before any r0 >= d_out early exit.
    if (args.use_shmem != 0) {
        const int tid = int(sgitg) * 32 + int(tiisg);
        if ((args.d_in & 3) == 0 && (uint64_t(x_col) & 15u) == 0u) {
            device const float4 * x4 = (device const float4 *) x_col;
            threadgroup  float4 * s4 = (threadgroup  float4 *) sh_x;
            const int n4 = args.d_in >> 2;
            for (int i = tid; i < n4; i += 128) {
                s4[i] = x4[i];
            }
        } else {
            for (int i = tid; i < args.d_in; i += 128) {
                sh_x[i] = x_col[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r0 >= args.d_out) {
        return;
    }
    const int nr = min(8, args.d_out - r0);

    // Inline Super-Expert dense bypass (replaces SUPER_EXPERT_ROUTE + MUL_MAT_ID + blend)
    int se_slot = -1;
    if (args.is_id != 0 && args.n_se > 0) {
        device const int32_t * se_ids = (device const int32_t *) se_ids_buf;
        for (int k = 0; k < args.n_se; ++k) {
            if (se_ids[k] == e) {
                se_slot = k;
                break;
            }
        }
    }

    if (se_slot >= 0) {
        device const char * se_base = se_w_buf + uint64_t(se_slot) * args.nb_se2 + uint64_t(r0) * args.nb_se1;
        float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

        if (args.se_type == 12) { // GGML_TYPE_Q4_K
            const int   nb = args.d_in / QK_K;
            const short ix = tiisg / 8;
            const short iq = (tiisg / 4) & 1;
            const short ir = tiisg & 3;
            const uint16_t kmask1 = 0x3f3f;
            const uint16_t kmask2 = 0x0f0f;
            const uint16_t kmask3 = 0xc0c0;
            float yl[16], yh[16];
            uint16_t sc16[4];
            thread const uint8_t * sc8 = (thread const uint8_t *) sc16;

            for (int ib = ix; ib < nb; ib += 4) {
                const int x_off = ib * QK_K + 64 * iq + 8 * ir;
                float4 sumy = { 0.0f, 0.0f, 0.0f, 0.0f };
                if (args.use_shmem != 0) {
                    FOR_UNROLL (short i = 0; i < 8; ++i) {
                        yl[i + 0] = sh_x[x_off + i +   0]; sumy[0] += yl[i + 0];
                        yl[i + 8] = sh_x[x_off + i +  32]; sumy[1] += yl[i + 8];
                        yh[i + 0] = sh_x[x_off + i + 128]; sumy[2] += yh[i + 0];
                        yh[i + 8] = sh_x[x_off + i + 160]; sumy[3] += yh[i + 8];
                    }
                } else {
                    device const float * y4 = x_col + x_off;
                    FOR_UNROLL (short i = 0; i < 8; ++i) {
                        yl[i + 0] = y4[i +   0]; sumy[0] += yl[i + 0];
                        yl[i + 8] = y4[i +  32]; sumy[1] += yl[i + 8];
                        yh[i + 0] = y4[i + 128]; sumy[2] += yh[i + 0];
                        yh[i + 8] = y4[i + 160]; sumy[3] += yh[i + 8];
                    }
                }
                for (int r = 0; r < nr; ++r) {
                    device const block_q4_K * blk = (device const block_q4_K *)(se_base + uint64_t(r) * args.nb_se1) + ib;
                    device const uint16_t * sc = (device const uint16_t *) blk->scales + iq;
                    device const uint16_t * q1 = (device const uint16_t *) blk->qs + 16 * iq + 4 * ir;
                    device const uint16_t * q2 = q1 + 32;
                    device const half     * dh = &blk->d;
                    sc16[0] = sc[0] & kmask1;
                    sc16[1] = sc[2] & kmask1;
                    sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
                    sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
                    float4 acc1 = { 0.0f, 0.0f, 0.0f, 0.0f };
                    float4 acc2 = { 0.0f, 0.0f, 0.0f, 0.0f };
                    FOR_UNROLL (short i = 0; i < 4; ++i) {
                        acc1[0] += yl[2*i + 0] * (q1[i] & 0x000F);
                        acc1[1] += yl[2*i + 1] * (q1[i] & 0x0F00);
                        acc1[2] += yl[2*i + 8] * (q1[i] & 0x00F0);
                        acc1[3] += yl[2*i + 9] * (q1[i] & 0xF000);
                        acc2[0] += yh[2*i + 0] * (q2[i] & 0x000F);
                        acc2[1] += yh[2*i + 1] * (q2[i] & 0x0F00);
                        acc2[2] += yh[2*i + 8] * (q2[i] & 0x00F0);
                        acc2[3] += yh[2*i + 9] * (q2[i] & 0xF000);
                    }
                    acc[r] += float(dh[0]) * ((acc1[0] + (1.0f/256.0f) * acc1[1]) * sc8[0] +
                                              (acc1[2] + (1.0f/256.0f) * acc1[3]) * sc8[1] * (1.0f/16.0f) +
                                              (acc2[0] + (1.0f/256.0f) * acc2[1]) * sc8[4] +
                                              (acc2[2] + (1.0f/256.0f) * acc2[3]) * sc8[5] * (1.0f/16.0f)) -
                              float(dh[1]) * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
                }
            }
        } else if (args.se_type == 8) { // GGML_TYPE_Q8_0
            const int nb = args.d_in / QK8_0;
            for (int ib = int(tiisg); ib < nb; ib += 32) {
                const int x_off = ib * QK8_0;
                for (int r = 0; r < nr; ++r) {
                    device const block_q8_0 * blk = (device const block_q8_0 *)(se_base + uint64_t(r) * args.nb_se1) + ib;
                    float s_blk = 0.0f;
                    if (args.use_shmem != 0) {
                        for (int q = 0; q < QK8_0; ++q) {
                            s_blk += float(blk->qs[q]) * sh_x[x_off + q];
                        }
                    } else {
                        for (int q = 0; q < QK8_0; ++q) {
                            s_blk += float(blk->qs[q]) * x_col[x_off + q];
                        }
                    }
                    acc[r] += float(blk->d) * s_blk;
                }
            }
        } else if (args.se_type == 1) { // GGML_TYPE_F16
            for (int i = int(tiisg); i < args.d_in; i += 32) {
                const float xv = (args.use_shmem != 0) ? sh_x[i] : x_col[i];
                for (int r = 0; r < nr; ++r) {
                    device const half * w = (device const half *)(se_base + uint64_t(r) * args.nb_se1);
                    acc[r] += float(w[i]) * xv;
                }
            }
        } else { // GGML_TYPE_F32
            for (int i = int(tiisg); i < args.d_in; i += 32) {
                const float xv = (args.use_shmem != 0) ? sh_x[i] : x_col[i];
                for (int r = 0; r < nr; ++r) {
                    device const float * w = (device const float *)(se_base + uint64_t(r) * args.nb_se1);
                    acc[r] += w[i] * xv;
                }
            }
        }

        for (int r = 0; r < nr; ++r) {
            const float dot_v = simd_sum(acc[r]);
            if (tiisg == 0) {
                dst_row[r0 + r] = dot_v;
            }
        }
        return;
    }

    device const uchar * p_base = (device const uchar *)(packed_buf + uint64_t(e) * args.nb_p2 + uint64_t(r0) * args.nb_p1);

    const int full_bytes = args.d_in / 5;
    const int rem        = args.d_in - full_bytes * 5;

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    if (args.use_shmem != 0) {
        if (nr == 8) {
            for (int b = int(tiisg); b < full_bytes; b += 32) {
                const int xb = b * 5;
                const float x0 = sh_x[xb + 0], x1 = sh_x[xb + 1], x2 = sh_x[xb + 2], x3 = sh_x[xb + 3], x4 = sh_x[xb + 4];
                FOR_UNROLL (int r = 0; r < 8; ++r) {
                    acc[r] += tq158_dot5_lut(p_base[uint64_t(r) * args.nb_p1 + uint64_t(b)], x0, x1, x2, x3, x4);
                }
            }
        } else {
            for (int b = int(tiisg); b < full_bytes; b += 32) {
                const int xb = b * 5;
                const float x0 = sh_x[xb + 0], x1 = sh_x[xb + 1], x2 = sh_x[xb + 2], x3 = sh_x[xb + 3], x4 = sh_x[xb + 4];
                for (int r = 0; r < nr; ++r) {
                    acc[r] += tq158_dot5_lut(p_base[uint64_t(r) * args.nb_p1 + uint64_t(b)], x0, x1, x2, x3, x4);
                }
            }
        }
        if (tiisg == 0 && rem > 0) {
            const int xb = full_bytes * 5;
            for (int r = 0; r < nr; ++r) {
                const uint w = uint(k_tq158_lut[p_base[uint64_t(r) * args.nb_p1 + uint64_t(full_bytes)]]);
                for (int m = 0; m < rem; ++m) {
                    acc[r] += float(int((w >> uint(2 * m)) & 3u) - 1) * sh_x[xb + m];
                }
            }
        }
    } else {
        for (int b = int(tiisg); b < full_bytes; b += 32) {
            device const float * xp = x_col + b * 5;
            const float x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3], x4 = xp[4];
            for (int r = 0; r < nr; ++r) {
                acc[r] += tq158_dot5_lut(p_base[uint64_t(r) * args.nb_p1 + uint64_t(b)], x0, x1, x2, x3, x4);
            }
        }
        if (tiisg == 0 && rem > 0) {
            device const float * xp = x_col + full_bytes * 5;
            for (int r = 0; r < nr; ++r) {
                const uint w = uint(k_tq158_lut[p_base[uint64_t(r) * args.nb_p1 + uint64_t(full_bytes)]]);
                for (int m = 0; m < rem; ++m) {
                    acc[r] += float(int((w >> uint(2 * m)) & 3u) - 1) * xp[m];
                }
            }
        }
    }

    device const char * s_base  = scales_buf  + uint64_t(e) * args.nb_s1;
    device const char * b_base  = bias_buf    + uint64_t(e) * args.nb_b1;
    device const char * lb_base = lb_bias_buf + uint64_t(e) * args.nb_lb1;
    for (int r = 0; r < nr; ++r) {
        const float dot_v = simd_sum(acc[r]);
        if (tiisg == 0) {
            const int ri = r0 + r;
            const int s_idx = (args.per_row_scale != 0) ? ri : 0;
            const float scale = (args.scale_is_f16 != 0)
                ? float(((device const half *) s_base)[s_idx])
                : ((device const float *) s_base)[s_idx];
            float bval = 0.0f;
            if (args.has_bias != 0) {
                bval = (args.bias_is_f16 != 0)
                    ? float(((device const half *) b_base)[ri])
                    : ((device const float *) b_base)[ri];
            }
            if (args.has_lb_bias != 0) {
                bval += (args.lb_bias_is_f16 != 0)
                    ? float(((device const half *) lb_base)[ri])
                    : ((device const float *) lb_base)[ri];
            }
            dst_row[ri] = scale * dot_v + bval;
        }
    }
}

// Helper: 4-row Super-Expert dense dot product (Q4_K / Q8_0 / F16 / F32) for a single activation vector
static inline void tq_se4_dot4(
        device const char  * se_base,
        uint64_t             nb_se1,
        int                  se_type,
        int                  d_in,
        int                  nr,
        bool                 use_shmem,
        threadgroup const float * sh_x,
        device      const float * x_col,
        ushort               tiisg,
        thread      float  * acc) {
    if (se_type == 12) { // GGML_TYPE_Q4_K
        const int   nb = d_in / QK_K;
        const short ix = tiisg / 8;
        const short iq = (tiisg / 4) & 1;
        const short ir = tiisg & 3;
        const uint16_t kmask1 = 0x3f3f;
        const uint16_t kmask2 = 0x0f0f;
        const uint16_t kmask3 = 0xc0c0;
        float yl[16], yh[16];
        uint16_t sc16[4];
        thread const uint8_t * sc8 = (thread const uint8_t *) sc16;

        for (int ib = ix; ib < nb; ib += 4) {
            const int x_off = ib * QK_K + 64 * iq + 8 * ir;
            float4 sumy = { 0.0f, 0.0f, 0.0f, 0.0f };
            if (use_shmem) {
                FOR_UNROLL (short i = 0; i < 8; ++i) {
                    yl[i + 0] = sh_x[x_off + i +   0]; sumy[0] += yl[i + 0];
                    yl[i + 8] = sh_x[x_off + i +  32]; sumy[1] += yl[i + 8];
                    yh[i + 0] = sh_x[x_off + i + 128]; sumy[2] += yh[i + 0];
                    yh[i + 8] = sh_x[x_off + i + 160]; sumy[3] += yh[i + 8];
                }
            } else {
                device const float * y4 = x_col + x_off;
                FOR_UNROLL (short i = 0; i < 8; ++i) {
                    yl[i + 0] = y4[i +   0]; sumy[0] += yl[i + 0];
                    yl[i + 8] = y4[i +  32]; sumy[1] += yl[i + 8];
                    yh[i + 0] = y4[i + 128]; sumy[2] += yh[i + 0];
                    yh[i + 8] = y4[i + 160]; sumy[3] += yh[i + 8];
                }
            }
            for (int r = 0; r < nr; ++r) {
                device const block_q4_K * blk = (device const block_q4_K *)(se_base + uint64_t(r) * nb_se1) + ib;
                device const uint16_t * sc = (device const uint16_t *) blk->scales + iq;
                device const uint16_t * q1 = (device const uint16_t *) blk->qs + 16 * iq + 4 * ir;
                device const uint16_t * q2 = q1 + 32;
                device const half     * dh = &blk->d;
                sc16[0] = sc[0] & kmask1;
                sc16[1] = sc[2] & kmask1;
                sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
                sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
                float4 acc1 = { 0.0f, 0.0f, 0.0f, 0.0f };
                float4 acc2 = { 0.0f, 0.0f, 0.0f, 0.0f };
                FOR_UNROLL (short i = 0; i < 4; ++i) {
                    acc1[0] += yl[2*i + 0] * (q1[i] & 0x000F);
                    acc1[1] += yl[2*i + 1] * (q1[i] & 0x0F00);
                    acc1[2] += yl[2*i + 8] * (q1[i] & 0x00F0);
                    acc1[3] += yl[2*i + 9] * (q1[i] & 0xF000);
                    acc2[0] += yh[2*i + 0] * (q2[i] & 0x000F);
                    acc2[1] += yh[2*i + 1] * (q2[i] & 0x0F00);
                    acc2[2] += yh[2*i + 8] * (q2[i] & 0x00F0);
                    acc2[3] += yh[2*i + 9] * (q2[i] & 0xF000);
                }
                acc[r] += float(dh[0]) * ((acc1[0] + (1.0f/256.0f) * acc1[1]) * sc8[0] +
                                          (acc1[2] + (1.0f/256.0f) * acc1[3]) * sc8[1] * (1.0f/16.0f) +
                                          (acc2[0] + (1.0f/256.0f) * acc2[1]) * sc8[4] +
                                          (acc2[2] + (1.0f/256.0f) * acc2[3]) * sc8[5] * (1.0f/16.0f)) -
                          float(dh[1]) * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
            }
        }
    } else if (se_type == 8) { // GGML_TYPE_Q8_0
        const int nb = d_in / QK8_0;
        for (int ib = int(tiisg); ib < nb; ib += 32) {
            const int x_off = ib * QK8_0;
            for (int r = 0; r < nr; ++r) {
                device const block_q8_0 * blk = (device const block_q8_0 *)(se_base + uint64_t(r) * nb_se1) + ib;
                float s_blk = 0.0f;
                if (use_shmem) {
                    for (int q = 0; q < QK8_0; ++q) {
                        s_blk += float(blk->qs[q]) * sh_x[x_off + q];
                    }
                } else {
                    for (int q = 0; q < QK8_0; ++q) {
                        s_blk += float(blk->qs[q]) * x_col[x_off + q];
                    }
                }
                acc[r] += float(blk->d) * s_blk;
            }
        }
    } else if (se_type == 1) { // GGML_TYPE_F16
        for (int i = int(tiisg); i < d_in; i += 32) {
            const float xv = use_shmem ? sh_x[i] : x_col[i];
            for (int r = 0; r < nr; ++r) {
                device const half * w = (device const half *)(se_base + uint64_t(r) * nb_se1);
                acc[r] += float(w[i]) * xv;
            }
        }
    } else { // GGML_TYPE_F32
        for (int i = int(tiisg); i < d_in; i += 32) {
            const float xv = use_shmem ? sh_x[i] : x_col[i];
            for (int r = 0; r < nr; ++r) {
                device const float * w = (device const float *)(se_base + uint64_t(r) * nb_se1);
                acc[r] += w[i] * xv;
            }
        }
    }
}

// Fused TEQUILA_MUL_MAT_ID(gate) + TEQUILA_MUL_MAT_ID(up) + SWIGLU for decode
// Eliminates 2nd activation load, intermediate gate/up DRAM traffic, and 2 GPU barriers per layer.
kernel void kernel_tequila_mm_id_swiglu(
        constant ggml_metal_kargs_tequila_swiglu & args,
        device const char * gp_buf,
        device const char * gs_buf,
        device const char * gb_buf,
        device const char * glb_buf,
        device const char * gse_buf,
        device const char * up_buf,
        device const char * us_buf,
        device const char * ub_buf,
        device const char * ulb_buf,
        device const char * use_buf,
        device const char * x_buf,
        device const char * ids_buf,
        device const char * se_ids_buf,
        device       char * dst_buf,
        threadgroup  float * sh_x [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int pair = int(tgpig.y);
    if (pair >= args.n_pairs) {
        return;
    }
    const int r0 = (int(tgpig.x) * 4 + int(sgitg)) * 4;
    const int s  = pair % args.n_used;
    const int t  = pair / args.n_used;

    device float * dst_row = (device float *)(dst_buf + uint64_t(s) * args.nb_d1 + uint64_t(t) * args.nb_d2);
    const int e = *(device const int32_t *)(ids_buf + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);
    if (e < 0 || e >= args.n_expert) {
        if (r0 < args.d_out && tiisg == 0) {
            const int nr = min(4, args.d_out - r0);
            for (int r = 0; r < nr; ++r) {
                dst_row[r0 + r] = 0.0f;
            }
        }
        return;
    }

    const int ix1 = s % args.n_x;
    device const float * x_col = (device const float *)(x_buf + uint64_t(ix1) * args.nb_x1 + uint64_t(t) * args.nb_x2);

    if (args.use_shmem != 0) {
        const int tid = int(sgitg) * 32 + int(tiisg);
        if ((args.d_in & 3) == 0 && (uint64_t(x_col) & 15u) == 0u) {
            device const float4 * x4 = (device const float4 *) x_col;
            threadgroup  float4 * s4 = (threadgroup  float4 *) sh_x;
            const int n4 = args.d_in >> 2;
            for (int i = tid; i < n4; i += 128) {
                s4[i] = x4[i];
            }
        } else {
            for (int i = tid; i < args.d_in; i += 128) {
                sh_x[i] = x_col[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r0 >= args.d_out) {
        return;
    }
    const int nr = min(4, args.d_out - r0);

    int se_slot = -1;
    if (args.n_se > 0) {
        device const int32_t * se_ids = (device const int32_t *) se_ids_buf;
        for (int k = 0; k < args.n_se; ++k) {
            if (se_ids[k] == e) {
                se_slot = k;
                break;
            }
        }
    }

    float g_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float u_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    if (se_slot >= 0) {
        device const char * gse_base = gse_buf + uint64_t(se_slot) * args.nb_gse2 + uint64_t(r0) * args.nb_gse1;
        device const char * use_base = use_buf + uint64_t(se_slot) * args.nb_use2 + uint64_t(r0) * args.nb_use1;
        tq_se4_dot4(gse_base, args.nb_gse1, args.g_se_type, args.d_in, nr, args.use_shmem != 0, sh_x, x_col, tiisg, g_acc);
        tq_se4_dot4(use_base, args.nb_use1, args.u_se_type, args.d_in, nr, args.use_shmem != 0, sh_x, x_col, tiisg, u_acc);
        for (int r = 0; r < nr; ++r) {
            const float gv = simd_sum(g_acc[r]);
            const float uv = simd_sum(u_acc[r]);
            if (tiisg == 0) {
                dst_row[r0 + r] = (gv / (1.0f + exp(-gv))) * uv;
            }
        }
        return;
    }

    device const uchar * gp_base = (device const uchar *)(gp_buf + uint64_t(e) * args.nb_gp2 + uint64_t(r0) * args.nb_gp1);
    device const uchar * up_base = (device const uchar *)(up_buf + uint64_t(e) * args.nb_up2 + uint64_t(r0) * args.nb_up1);

    const int full_bytes = args.d_in / 5;
    const int rem        = args.d_in - full_bytes * 5;

    if (args.use_shmem != 0) {
        if (nr == 4) {
            for (int b = int(tiisg); b < full_bytes; b += 32) {
                const int xb = b * 5;
                const float x0 = sh_x[xb + 0], x1 = sh_x[xb + 1], x2 = sh_x[xb + 2], x3 = sh_x[xb + 3], x4 = sh_x[xb + 4];
                FOR_UNROLL (int r = 0; r < 4; ++r) {
                    g_acc[r] += tq158_dot5_lut(gp_base[uint64_t(r) * args.nb_gp1 + uint64_t(b)], x0, x1, x2, x3, x4);
                    u_acc[r] += tq158_dot5_lut(up_base[uint64_t(r) * args.nb_up1 + uint64_t(b)], x0, x1, x2, x3, x4);
                }
            }
        } else {
            for (int b = int(tiisg); b < full_bytes; b += 32) {
                const int xb = b * 5;
                const float x0 = sh_x[xb + 0], x1 = sh_x[xb + 1], x2 = sh_x[xb + 2], x3 = sh_x[xb + 3], x4 = sh_x[xb + 4];
                for (int r = 0; r < nr; ++r) {
                    g_acc[r] += tq158_dot5_lut(gp_base[uint64_t(r) * args.nb_gp1 + uint64_t(b)], x0, x1, x2, x3, x4);
                    u_acc[r] += tq158_dot5_lut(up_base[uint64_t(r) * args.nb_up1 + uint64_t(b)], x0, x1, x2, x3, x4);
                }
            }
        }
        if (tiisg == 0 && rem > 0) {
            const int xb = full_bytes * 5;
            for (int r = 0; r < nr; ++r) {
                const uint wg = uint(k_tq158_lut[gp_base[uint64_t(r) * args.nb_gp1 + uint64_t(full_bytes)]]);
                const uint wu = uint(k_tq158_lut[up_base[uint64_t(r) * args.nb_up1 + uint64_t(full_bytes)]]);
                for (int m = 0; m < rem; ++m) {
                    const float xm = sh_x[xb + m];
                    g_acc[r] += float(int((wg >> uint(2 * m)) & 3u) - 1) * xm;
                    u_acc[r] += float(int((wu >> uint(2 * m)) & 3u) - 1) * xm;
                }
            }
        }
    } else {
        for (int b = int(tiisg); b < full_bytes; b += 32) {
            device const float * xp = x_col + b * 5;
            const float x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3], x4 = xp[4];
            for (int r = 0; r < nr; ++r) {
                g_acc[r] += tq158_dot5_lut(gp_base[uint64_t(r) * args.nb_gp1 + uint64_t(b)], x0, x1, x2, x3, x4);
                u_acc[r] += tq158_dot5_lut(up_base[uint64_t(r) * args.nb_up1 + uint64_t(b)], x0, x1, x2, x3, x4);
            }
        }
        if (tiisg == 0 && rem > 0) {
            device const float * xp = x_col + full_bytes * 5;
            for (int r = 0; r < nr; ++r) {
                const uint wg = uint(k_tq158_lut[gp_base[uint64_t(r) * args.nb_gp1 + uint64_t(full_bytes)]]);
                const uint wu = uint(k_tq158_lut[up_base[uint64_t(r) * args.nb_up1 + uint64_t(full_bytes)]]);
                for (int m = 0; m < rem; ++m) {
                    const float xm = xp[m];
                    g_acc[r] += float(int((wg >> uint(2 * m)) & 3u) - 1) * xm;
                    u_acc[r] += float(int((wu >> uint(2 * m)) & 3u) - 1) * xm;
                }
            }
        }
    }

    device const char * gs_base  = gs_buf  + uint64_t(e) * args.nb_gs1;
    device const char * gb_base  = gb_buf  + uint64_t(e) * args.nb_gb1;
    device const char * glb_base = glb_buf + uint64_t(e) * args.nb_glb1;
    device const char * us_base  = us_buf  + uint64_t(e) * args.nb_us1;
    device const char * ub_base  = ub_buf  + uint64_t(e) * args.nb_ub1;
    device const char * ulb_base = ulb_buf + uint64_t(e) * args.nb_ulb1;

    for (int r = 0; r < nr; ++r) {
        const float gd = simd_sum(g_acc[r]);
        const float ud = simd_sum(u_acc[r]);
        if (tiisg == 0) {
            const int ri = r0 + r;
            const int gs_i = (args.g_per_row != 0) ? ri : 0;
            const float gsc = (args.g_scale_f16 != 0) ? float(((device const half *) gs_base)[gs_i]) : ((device const float *) gs_base)[gs_i];
            float gb_v = 0.0f;
            if (args.g_has_bias != 0) {
                gb_v = (args.g_bias_f16 != 0) ? float(((device const half *) gb_base)[ri]) : ((device const float *) gb_base)[ri];
            }
            if (args.g_has_lb != 0) {
                gb_v += (args.g_lb_f16 != 0) ? float(((device const half *) glb_base)[ri]) : ((device const float *) glb_base)[ri];
            }
            const float gv = gsc * gd + gb_v;

            const int us_i = (args.u_per_row != 0) ? ri : 0;
            const float usc = (args.u_scale_f16 != 0) ? float(((device const half *) us_base)[us_i]) : ((device const float *) us_base)[us_i];
            float ub_v = 0.0f;
            if (args.u_has_bias != 0) {
                ub_v = (args.u_bias_f16 != 0) ? float(((device const half *) ub_base)[ri]) : ((device const float *) ub_base)[ri];
            }
            if (args.u_has_lb != 0) {
                ub_v += (args.u_lb_f16 != 0) ? float(((device const half *) ulb_base)[ri]) : ((device const float *) ulb_base)[ri];
            }
            const float uv = usc * ud + ub_v;
            dst_row[ri] = (gv / (1.0f + exp(-gv))) * uv;
        }
    }
}

#ifdef GGML_METAL_HAS_TENSOR
// Tequila TQ1_58 Metal 4 NAX prefill (BM=64, BN=64, BK=80 = 16 packed bytes/row, 4 independent execution_simdgroup)
// Handles arbitrary d_in via safe tail zero-padding. smem = 20480B (sa 10KB + sb 10KB; sc 16KB in epilogue).
kernel void kernel_tequila_mm_nax(
        constant ggml_metal_kargs_tequila & args,
        device const char * packed_buf,
        device const char * scales_buf,
        device const char * x_buf,
        device const char * bias_buf,
        device       char * dst_buf,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 80; // 16 bytes * 5 trits/byte
    constexpr int SM = 32;
    constexpr int SN = 32;

    threadgroup half  * sa = (threadgroup half  *)(shmem);
    threadgroup half  * sb = (threadgroup half  *)(shmem + BM * BK * sizeof(half));
    threadgroup float * sc = (threadgroup float *)(shmem);

    const int r0  = int(tgpig.y) * BM;
    const int r1  = int(tgpig.x) * BN;
    const int nr0 = min(BM, args.d_out - r0);
    const int nr1 = min(BN, args.n_pairs - r1);
    if (nr0 <= 0 || nr1 <= 0) {
        return;
    }

    const short sg_m = sgitg & 1;
    const short sg_n = sgitg >> 1;

    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa + sg_m * SM * BK, dextents<int32_t, 2>(BK, SM));
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb + sg_n * SN * BK, dextents<int32_t, 2>(BK, SN));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(SN, SM, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();

    const short row_t  = tiitg >> 1; // 0..63
    const short half_k = tiitg & 1;  // 0 or 1 (8 packed bytes = 40 trits each)
    const int   lr0    = min(int(row_t), nr0 - 1);
    const int   lr1    = min(int(row_t), nr1 - 1);

    device const uchar * p_row = (device const uchar *)(packed_buf + uint64_t(r0 + lr0) * args.nb_p1);
    device const float * x_row = (device const float *)(x_buf      + uint64_t(r1 + lr1) * args.nb_x1);

    for (int k = 0; k < args.d_in; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int byte_base = (k / 5) + half_k * 8;
        threadgroup half * sa_dst = sa + row_t * BK + half_k * 40;
        threadgroup half * sb_dst = sb + row_t * BK + half_k * 40;

        if (k + BK <= args.d_in) {
            FOR_UNROLL (int bi = 0; bi < 8; ++bi) {
                const uint w = uint(k_tq158_lut[p_row[byte_base + bi]]);
                sa_dst[bi * 5 + 0] = half(int((w >> 0u) & 3u) - 1);
                sa_dst[bi * 5 + 1] = half(int((w >> 2u) & 3u) - 1);
                sa_dst[bi * 5 + 2] = half(int((w >> 4u) & 3u) - 1);
                sa_dst[bi * 5 + 3] = half(int((w >> 6u) & 3u) - 1);
                sa_dst[bi * 5 + 4] = half(int((w >> 8u) & 3u) - 1);
            }
            device const float4 * x4 = (device const float4 *)(x_row + k + half_k * 40);
            threadgroup half4   * b4 = (threadgroup half4 *) sb_dst;
            FOR_UNROLL (int c = 0; c < 10; ++c) {
                b4[c] = half4(x4[c]);
            }
        } else {
            const int row_bytes = (args.d_in + 4) / 5;
            for (int bi = 0; bi < 8; ++bi) {
                const int bidx = byte_base + bi;
                const uint w = (bidx < row_bytes) ? uint(k_tq158_lut[p_row[bidx]]) : 0x155u;
                for (int m = 0; m < 5; ++m) {
                    const int col = k + half_k * 40 + bi * 5 + m;
                    sa_dst[bi * 5 + m] = (col < args.d_in) ? half(int((w >> uint(2 * m)) & 3u) - 1) : half(0.0h);
                    sb_dst[bi * 5 + m] = (col < args.d_in) ? half(x_row[col]) : half(0.0h);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(0, 0);
        auto sB = tB.slice(0, 0);
        mm.run(sB, sA, cT);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * sc_sg = sc + sgitg * (SM * SN);
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_sg, dextents<int32_t, 2>(SM, SN));
    cT.store(tC);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const int sr0  = r0 + sg_m * SM;
    const int sr1  = r1 + sg_n * SN;
    const int snr0 = min(SM, args.d_out - sr0);
    const int snr1 = min(SN, args.n_pairs - sr1);
    if (snr0 > 0 && snr1 > 0 && tiisg < snr0) {
        const int ri = sr0 + int(tiisg);
        const int s_idx = (args.per_row_scale != 0) ? ri : 0;
        const float scale = (args.scale_is_f16 != 0)
            ? float(((device const half *) scales_buf)[s_idx])
            : ((device const float *) scales_buf)[s_idx];
        float bval = 0.0f;
        if (args.has_bias != 0) {
            bval = (args.bias_is_f16 != 0)
                ? float(((device const half *) bias_buf)[ri])
                : ((device const float *) bias_buf)[ri];
        }
        for (int t = 0; t < snr1; ++t) {
            device float * dst_row = (device float *)(dst_buf + uint64_t(sr1 + t) * args.nb_d1);
            dst_row[ri] = scale * sc_sg[t * SM + int(tiisg)] + bval;
        }
    }
}
#endif

// Bounds-safe 1-window sign loader for BITCOS: reads at most 5 bytes into a uint64_t once per 32-bit bitmap word.
static inline uint64_t bitcos_load_sign_window(device const uchar * signs, uint nz_pos, uint cnt) {
    if (cnt == 0u) {
        return 0ull;
    }
    const uint b0 = nz_pos >> 3u;
    const uint b1 = (nz_pos + cnt - 1u) >> 3u;
    uint64_t raw = uint64_t(signs[b0]);
    if (b1 > b0)      { raw |= uint64_t(signs[b0 + 1u]) << 8u;  }
    if (b1 > b0 + 1u) { raw |= uint64_t(signs[b0 + 2u]) << 16u; }
    if (b1 > b0 + 2u) { raw |= uint64_t(signs[b0 + 3u]) << 24u; }
    if (b1 > b0 + 3u) { raw |= uint64_t(signs[b0 + 4u]) << 32u; }
    return raw >> (nz_pos & 7u);
}

// BITCOS zero-density ternary (~1.48 bpw) decode/MoE (v3: NSG=4 simdgroups/TG, fast 32-bit bitmap + 1-window sign loads)
// Grid: ((d_out + 3) / 4, n_pairs, 1), threadgroup: (32, 4, 1)
kernel void kernel_bitcos_mm(
        constant ggml_metal_kargs_bitcos & args,
        device const char * bitmap_buf,
        device const char * signs_buf,
        device const char * off_buf,
        device const char * scales_buf,
        device const char * x_buf,
        device const char * ids_buf,
        device const char * bias_buf,
        device       char * dst_buf,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int r    = int(tgpig.x) * 4 + int(sgitg);
    const int pair = int(tgpig.y);
    if (r >= args.d_out || pair >= args.n_pairs) {
        return;
    }

    int e = 0;
    device const float * x_col   = nullptr;
    device       float * dst_row = nullptr;

    if (args.is_id != 0) {
        const int s = pair % args.n_used;
        const int t = pair / args.n_used;
        dst_row = (device float *)(dst_buf + uint64_t(s) * args.nb_d1 + uint64_t(t) * args.nb_d2);
        e = *(device const int32_t *)(ids_buf + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);
        if (e < 0 || e >= args.n_expert) {
            if (tiisg == 0) {
                dst_row[r] = 0.0f;
            }
            return;
        }
        const int ix1 = s % args.n_x;
        x_col = (device const float *)(x_buf + uint64_t(ix1) * args.nb_x1 + uint64_t(t) * args.nb_x2);
    } else {
        dst_row = (device float *)(dst_buf + uint64_t(pair) * args.nb_d1);
        x_col   = (device const float *)(x_buf + uint64_t(pair) * args.nb_x1);
    }

    device const int32_t * off_data = (device const int32_t *) off_buf;
    const int row_idx = (args.is_id != 0) ? (e * args.d_out + r) : r;
    const uint s0 = uint(off_data[row_idx]);
    const uint s1 = uint(off_data[row_idx + 1]);

    float dot_v = 0.0f;
    if (s0 != s1) {
        device const uchar * bm_row = (device const uchar *)(bitmap_buf + uint64_t(e) * args.nb_bm2 + uint64_t(r) * args.nb_bm1);
        device const uchar * signs  = (device const uchar *) signs_buf;
        const int bm_bytes = (args.d_in + 7) / 8;
        const int n_words  = (args.d_in + 31) / 32;
        const bool aligned4 = ((uint64_t(bm_row) & 3u) == 0u) && ((args.d_in & 31) == 0);

        uint  base_nz = s0;
        float acc     = 0.0f;

        for (int w0 = 0; w0 < n_words; w0 += 32) {
            const int w = w0 + int(tiisg);
            uint mask = 0u;
            if (w < n_words) {
                if (aligned4) {
                    mask = ((device const uint *) bm_row)[w];
                } else {
                    const int b0    = w * 4;
                    const int rem_b = min(4, bm_bytes - b0);
                    for (int i = 0; i < rem_b; ++i) {
                        mask |= uint(bm_row[b0 + i]) << uint(8 * i);
                    }
                    const int rem_bits = args.d_in - w * 32;
                    if (rem_bits < 32) {
                        mask &= (rem_bits > 0) ? ((1u << uint(rem_bits)) - 1u) : 0u;
                    }
                }
            }
            const uint cnt      = popcount(mask);
            const uint lane_off = simd_prefix_exclusive_sum(cnt);
            const uint wave_tot = simd_sum(cnt);
            uint64_t s64        = bitcos_load_sign_window(signs, base_nz + lane_off, cnt);
            const int col0      = w * 32;
            while (mask != 0u) {
                const uint bit = ctz(mask);
                mask &= (mask - 1u);
                const float xv = x_col[col0 + int(bit)];
                acc += ((s64 & 1ull) != 0ull) ? xv : -xv;
                s64 >>= 1u;
            }
            base_nz += wave_tot;
        }
        dot_v = simd_sum(acc);
    }

    if (tiisg == 0) {
        const int s_idx = (args.per_row_scale != 0) ? r : 0;
        device const char * s_base = scales_buf + uint64_t(e) * args.nb_s1;
        const float scale = (args.scale_is_f16 != 0)
            ? float(((device const half *) s_base)[s_idx])
            : ((device const float *) s_base)[s_idx];
        float bval = 0.0f;
        if (args.has_bias != 0) {
            device const char * b_base = bias_buf + uint64_t(e) * args.nb_b1;
            bval = (args.bias_is_f16 != 0)
                ? float(((device const half *) b_base)[r])
                : ((device const float *) b_base)[r];
        }
        dst_row[r] = scale * dot_v + bval;
    }
}

// Fast 32-bit sign window loader for up to 32 nonzero BITCOS bits using at most 2 aligned uint32 loads
// (zero byte-by-byte branch cascade; safe bounds check on last valid word).
static inline uint bitcos_load_sign32(device const uchar * signs, uint nz_pos, uint cnt) {
    if (cnt == 0u) {
        return 0u;
    }
    if ((uint64_t(signs) & 3u) == 0u) {
        const uint w0_idx = nz_pos >> 5u;
        const uint w1_idx = (nz_pos + cnt - 1u) >> 5u;
        device const uint * s32 = (device const uint *) signs;
        const uint lo = s32[w0_idx];
        const uint hi = (w1_idx != w0_idx) ? s32[w1_idx] : 0u;
        const uint sh = nz_pos & 31u;
        return (sh == 0u) ? lo : ((lo >> sh) | (hi << (32u - sh)));
    }
    const uint b0 = nz_pos >> 3u;
    const uint b1 = (nz_pos + cnt - 1u) >> 3u;
    uint64_t raw = uint64_t(signs[b0]);
    if (b1 > b0)      { raw |= uint64_t(signs[b0 + 1u]) << 8u;  }
    if (b1 > b0 + 1u) { raw |= uint64_t(signs[b0 + 2u]) << 16u; }
    if (b1 > b0 + 2u) { raw |= uint64_t(signs[b0 + 3u]) << 24u; }
    if (b1 > b0 + 3u) { raw |= uint64_t(signs[b0 + 4u]) << 32u; }
    return uint(raw >> (nz_pos & 7u));
}

// Fast 32-bit sign window loader for 16-bit (<= 16 nonzero) BITCOS chunks — zero uint64_t emulation,
// exact bounds (never reads past last valid byte b1).
static inline uint bitcos_load_sign16(device const uchar * signs, uint nz_pos, uint cnt) {
    if (cnt == 0u) {
        return 0u;
    }
    if ((uint64_t(signs) & 3u) == 0u) {
        const uint w0_idx = nz_pos >> 5u;
        const uint w1_idx = (nz_pos + cnt - 1u) >> 5u;
        device const uint * s32 = (device const uint *) signs;
        const uint lo = s32[w0_idx];
        const uint hi = (w1_idx != w0_idx) ? s32[w1_idx] : 0u;
        const uint sh = nz_pos & 31u;
        return (sh == 0u) ? lo : ((lo >> sh) | (hi << (32u - sh)));
    }
    const uint b0 = nz_pos >> 3u;
    const uint b1 = (nz_pos + cnt - 1u) >> 3u;
    uint raw = uint(signs[b0]);
    if (b1 > b0)      { raw |= uint(signs[b0 + 1u]) << 8u;  }
    if (b1 > b0 + 1u) { raw |= uint(signs[b0 + 2u]) << 16u; }
    return raw >> (nz_pos & 7u);
}

// Inline F16 Super-Expert dot product for NROWS rows over 32-lane simdgroup from threadgroup float s_x.
template <int NROWS>
static inline void bitcos_se_dot_f16_rows(
        device const char       * se_exp,
        uint64_t                  nb_se1,
        threadgroup const float * s_x,
        int                       d_in,
        const thread int        (&rr)[NROWS],
        ushort                    tiisg,
        thread float            (&out_acc)[NROWS]) {
    const int n4 = d_in >> 2;
    threadgroup const float4 * sx4 = (threadgroup const float4 *) s_x;
    float4 acc4[NROWS];
    device const half4 * w4[NROWS];
    FOR_UNROLL (int k = 0; k < NROWS; ++k) {
        acc4[k] = float4(0.0f);
        w4[k]   = (device const half4 *)(se_exp + uint64_t(rr[k]) * nb_se1);
    }
    for (int i = int(tiisg); i < n4; i += 32) {
        const float4 xv = sx4[i];
        FOR_UNROLL (int k = 0; k < NROWS; ++k) {
            acc4[k] = fma(float4(w4[k][i]), xv, acc4[k]);
        }
    }
    FOR_UNROLL (int k = 0; k < NROWS; ++k) {
        const float s = (acc4[k].x + acc4[k].y) + (acc4[k].z + acc4[k].w);
        out_acc[k] = simd_sum(s);
    }
}

constant half4 k_bitcos_nib_lut[256] = {
    half4(0.0h,0.0h,0.0h,0.0h), half4(0.0h,0.0h,0.0h,0.0h), half4(0.0h,0.0h,0.0h,0.0h), half4(0.0h,0.0h,0.0h,0.0h),
    half4(0.0h,0.0h,0.0h,0.0h), half4(0.0h,0.0h,0.0h,0.0h), half4(0.0h,0.0h,0.0h,0.0h), half4(0.0h,0.0h,0.0h,0.0h),
    half4(0.0h,0.0h,0.0h,0.0h), half4(0.0h,0.0h,0.0h,0.0h), half4(0.0h,0.0h,0.0h,0.0h), half4(0.0h,0.0h,0.0h,0.0h),
    half4(0.0h,0.0h,0.0h,0.0h), half4(0.0h,0.0h,0.0h,0.0h), half4(0.0h,0.0h,0.0h,0.0h), half4(0.0h,0.0h,0.0h,0.0h),
    half4(-1.0h,0.0h,0.0h,0.0h), half4(1.0h,0.0h,0.0h,0.0h), half4(-1.0h,0.0h,0.0h,0.0h), half4(1.0h,0.0h,0.0h,0.0h),
    half4(-1.0h,0.0h,0.0h,0.0h), half4(1.0h,0.0h,0.0h,0.0h), half4(-1.0h,0.0h,0.0h,0.0h), half4(1.0h,0.0h,0.0h,0.0h),
    half4(-1.0h,0.0h,0.0h,0.0h), half4(1.0h,0.0h,0.0h,0.0h), half4(-1.0h,0.0h,0.0h,0.0h), half4(1.0h,0.0h,0.0h,0.0h),
    half4(-1.0h,0.0h,0.0h,0.0h), half4(1.0h,0.0h,0.0h,0.0h), half4(-1.0h,0.0h,0.0h,0.0h), half4(1.0h,0.0h,0.0h,0.0h),
    half4(0.0h,-1.0h,0.0h,0.0h), half4(0.0h,1.0h,0.0h,0.0h), half4(0.0h,-1.0h,0.0h,0.0h), half4(0.0h,1.0h,0.0h,0.0h),
    half4(0.0h,-1.0h,0.0h,0.0h), half4(0.0h,1.0h,0.0h,0.0h), half4(0.0h,-1.0h,0.0h,0.0h), half4(0.0h,1.0h,0.0h,0.0h),
    half4(0.0h,-1.0h,0.0h,0.0h), half4(0.0h,1.0h,0.0h,0.0h), half4(0.0h,-1.0h,0.0h,0.0h), half4(0.0h,1.0h,0.0h,0.0h),
    half4(0.0h,-1.0h,0.0h,0.0h), half4(0.0h,1.0h,0.0h,0.0h), half4(0.0h,-1.0h,0.0h,0.0h), half4(0.0h,1.0h,0.0h,0.0h),
    half4(-1.0h,-1.0h,0.0h,0.0h), half4(1.0h,-1.0h,0.0h,0.0h), half4(-1.0h,1.0h,0.0h,0.0h), half4(1.0h,1.0h,0.0h,0.0h),
    half4(-1.0h,-1.0h,0.0h,0.0h), half4(1.0h,-1.0h,0.0h,0.0h), half4(-1.0h,1.0h,0.0h,0.0h), half4(1.0h,1.0h,0.0h,0.0h),
    half4(-1.0h,-1.0h,0.0h,0.0h), half4(1.0h,-1.0h,0.0h,0.0h), half4(-1.0h,1.0h,0.0h,0.0h), half4(1.0h,1.0h,0.0h,0.0h),
    half4(-1.0h,-1.0h,0.0h,0.0h), half4(1.0h,-1.0h,0.0h,0.0h), half4(-1.0h,1.0h,0.0h,0.0h), half4(1.0h,1.0h,0.0h,0.0h),
    half4(0.0h,0.0h,-1.0h,0.0h), half4(0.0h,0.0h,1.0h,0.0h), half4(0.0h,0.0h,-1.0h,0.0h), half4(0.0h,0.0h,1.0h,0.0h),
    half4(0.0h,0.0h,-1.0h,0.0h), half4(0.0h,0.0h,1.0h,0.0h), half4(0.0h,0.0h,-1.0h,0.0h), half4(0.0h,0.0h,1.0h,0.0h),
    half4(0.0h,0.0h,-1.0h,0.0h), half4(0.0h,0.0h,1.0h,0.0h), half4(0.0h,0.0h,-1.0h,0.0h), half4(0.0h,0.0h,1.0h,0.0h),
    half4(0.0h,0.0h,-1.0h,0.0h), half4(0.0h,0.0h,1.0h,0.0h), half4(0.0h,0.0h,-1.0h,0.0h), half4(0.0h,0.0h,1.0h,0.0h),
    half4(-1.0h,0.0h,-1.0h,0.0h), half4(1.0h,0.0h,-1.0h,0.0h), half4(-1.0h,0.0h,1.0h,0.0h), half4(1.0h,0.0h,1.0h,0.0h),
    half4(-1.0h,0.0h,-1.0h,0.0h), half4(1.0h,0.0h,-1.0h,0.0h), half4(-1.0h,0.0h,1.0h,0.0h), half4(1.0h,0.0h,1.0h,0.0h),
    half4(-1.0h,0.0h,-1.0h,0.0h), half4(1.0h,0.0h,-1.0h,0.0h), half4(-1.0h,0.0h,1.0h,0.0h), half4(1.0h,0.0h,1.0h,0.0h),
    half4(-1.0h,0.0h,-1.0h,0.0h), half4(1.0h,0.0h,-1.0h,0.0h), half4(-1.0h,0.0h,1.0h,0.0h), half4(1.0h,0.0h,1.0h,0.0h),
    half4(0.0h,-1.0h,-1.0h,0.0h), half4(0.0h,1.0h,-1.0h,0.0h), half4(0.0h,-1.0h,1.0h,0.0h), half4(0.0h,1.0h,1.0h,0.0h),
    half4(0.0h,-1.0h,-1.0h,0.0h), half4(0.0h,1.0h,-1.0h,0.0h), half4(0.0h,-1.0h,1.0h,0.0h), half4(0.0h,1.0h,1.0h,0.0h),
    half4(0.0h,-1.0h,-1.0h,0.0h), half4(0.0h,1.0h,-1.0h,0.0h), half4(0.0h,-1.0h,1.0h,0.0h), half4(0.0h,1.0h,1.0h,0.0h),
    half4(0.0h,-1.0h,-1.0h,0.0h), half4(0.0h,1.0h,-1.0h,0.0h), half4(0.0h,-1.0h,1.0h,0.0h), half4(0.0h,1.0h,1.0h,0.0h),
    half4(-1.0h,-1.0h,-1.0h,0.0h), half4(1.0h,-1.0h,-1.0h,0.0h), half4(-1.0h,1.0h,-1.0h,0.0h), half4(1.0h,1.0h,-1.0h,0.0h),
    half4(-1.0h,-1.0h,1.0h,0.0h), half4(1.0h,-1.0h,1.0h,0.0h), half4(-1.0h,1.0h,1.0h,0.0h), half4(1.0h,1.0h,1.0h,0.0h),
    half4(-1.0h,-1.0h,-1.0h,0.0h), half4(1.0h,-1.0h,-1.0h,0.0h), half4(-1.0h,1.0h,-1.0h,0.0h), half4(1.0h,1.0h,-1.0h,0.0h),
    half4(-1.0h,-1.0h,1.0h,0.0h), half4(1.0h,-1.0h,1.0h,0.0h), half4(-1.0h,1.0h,1.0h,0.0h), half4(1.0h,1.0h,1.0h,0.0h),
    half4(0.0h,0.0h,0.0h,-1.0h), half4(0.0h,0.0h,0.0h,1.0h), half4(0.0h,0.0h,0.0h,-1.0h), half4(0.0h,0.0h,0.0h,1.0h),
    half4(0.0h,0.0h,0.0h,-1.0h), half4(0.0h,0.0h,0.0h,1.0h), half4(0.0h,0.0h,0.0h,-1.0h), half4(0.0h,0.0h,0.0h,1.0h),
    half4(0.0h,0.0h,0.0h,-1.0h), half4(0.0h,0.0h,0.0h,1.0h), half4(0.0h,0.0h,0.0h,-1.0h), half4(0.0h,0.0h,0.0h,1.0h),
    half4(0.0h,0.0h,0.0h,-1.0h), half4(0.0h,0.0h,0.0h,1.0h), half4(0.0h,0.0h,0.0h,-1.0h), half4(0.0h,0.0h,0.0h,1.0h),
    half4(-1.0h,0.0h,0.0h,-1.0h), half4(1.0h,0.0h,0.0h,-1.0h), half4(-1.0h,0.0h,0.0h,1.0h), half4(1.0h,0.0h,0.0h,1.0h),
    half4(-1.0h,0.0h,0.0h,-1.0h), half4(1.0h,0.0h,0.0h,-1.0h), half4(-1.0h,0.0h,0.0h,1.0h), half4(1.0h,0.0h,0.0h,1.0h),
    half4(-1.0h,0.0h,0.0h,-1.0h), half4(1.0h,0.0h,0.0h,-1.0h), half4(-1.0h,0.0h,0.0h,1.0h), half4(1.0h,0.0h,0.0h,1.0h),
    half4(-1.0h,0.0h,0.0h,-1.0h), half4(1.0h,0.0h,0.0h,-1.0h), half4(-1.0h,0.0h,0.0h,1.0h), half4(1.0h,0.0h,0.0h,1.0h),
    half4(0.0h,-1.0h,0.0h,-1.0h), half4(0.0h,1.0h,0.0h,-1.0h), half4(0.0h,-1.0h,0.0h,1.0h), half4(0.0h,1.0h,0.0h,1.0h),
    half4(0.0h,-1.0h,0.0h,-1.0h), half4(0.0h,1.0h,0.0h,-1.0h), half4(0.0h,-1.0h,0.0h,1.0h), half4(0.0h,1.0h,0.0h,1.0h),
    half4(0.0h,-1.0h,0.0h,-1.0h), half4(0.0h,1.0h,0.0h,-1.0h), half4(0.0h,-1.0h,0.0h,1.0h), half4(0.0h,1.0h,0.0h,1.0h),
    half4(0.0h,-1.0h,0.0h,-1.0h), half4(0.0h,1.0h,0.0h,-1.0h), half4(0.0h,-1.0h,0.0h,1.0h), half4(0.0h,1.0h,0.0h,1.0h),
    half4(-1.0h,-1.0h,0.0h,-1.0h), half4(1.0h,-1.0h,0.0h,-1.0h), half4(-1.0h,1.0h,0.0h,-1.0h), half4(1.0h,1.0h,0.0h,-1.0h),
    half4(-1.0h,-1.0h,0.0h,1.0h), half4(1.0h,-1.0h,0.0h,1.0h), half4(-1.0h,1.0h,0.0h,1.0h), half4(1.0h,1.0h,0.0h,1.0h),
    half4(-1.0h,-1.0h,0.0h,-1.0h), half4(1.0h,-1.0h,0.0h,-1.0h), half4(-1.0h,1.0h,0.0h,-1.0h), half4(1.0h,1.0h,0.0h,-1.0h),
    half4(-1.0h,-1.0h,0.0h,1.0h), half4(1.0h,-1.0h,0.0h,1.0h), half4(-1.0h,1.0h,0.0h,1.0h), half4(1.0h,1.0h,0.0h,1.0h),
    half4(0.0h,0.0h,-1.0h,-1.0h), half4(0.0h,0.0h,1.0h,-1.0h), half4(0.0h,0.0h,-1.0h,1.0h), half4(0.0h,0.0h,1.0h,1.0h),
    half4(0.0h,0.0h,-1.0h,-1.0h), half4(0.0h,0.0h,1.0h,-1.0h), half4(0.0h,0.0h,-1.0h,1.0h), half4(0.0h,0.0h,1.0h,1.0h),
    half4(0.0h,0.0h,-1.0h,-1.0h), half4(0.0h,0.0h,1.0h,-1.0h), half4(0.0h,0.0h,-1.0h,1.0h), half4(0.0h,0.0h,1.0h,1.0h),
    half4(0.0h,0.0h,-1.0h,-1.0h), half4(0.0h,0.0h,1.0h,-1.0h), half4(0.0h,0.0h,-1.0h,1.0h), half4(0.0h,0.0h,1.0h,1.0h),
    half4(-1.0h,0.0h,-1.0h,-1.0h), half4(1.0h,0.0h,-1.0h,-1.0h), half4(-1.0h,0.0h,1.0h,-1.0h), half4(1.0h,0.0h,1.0h,-1.0h),
    half4(-1.0h,0.0h,-1.0h,1.0h), half4(1.0h,0.0h,-1.0h,1.0h), half4(-1.0h,0.0h,1.0h,1.0h), half4(1.0h,0.0h,1.0h,1.0h),
    half4(-1.0h,0.0h,-1.0h,-1.0h), half4(1.0h,0.0h,-1.0h,-1.0h), half4(-1.0h,0.0h,1.0h,-1.0h), half4(1.0h,0.0h,1.0h,-1.0h),
    half4(-1.0h,0.0h,-1.0h,1.0h), half4(1.0h,0.0h,-1.0h,1.0h), half4(-1.0h,0.0h,1.0h,1.0h), half4(1.0h,0.0h,1.0h,1.0h),
    half4(0.0h,-1.0h,-1.0h,-1.0h), half4(0.0h,1.0h,-1.0h,-1.0h), half4(0.0h,-1.0h,1.0h,-1.0h), half4(0.0h,1.0h,1.0h,-1.0h),
    half4(0.0h,-1.0h,-1.0h,1.0h), half4(0.0h,1.0h,-1.0h,1.0h), half4(0.0h,-1.0h,1.0h,1.0h), half4(0.0h,1.0h,1.0h,1.0h),
    half4(0.0h,-1.0h,-1.0h,-1.0h), half4(0.0h,1.0h,-1.0h,-1.0h), half4(0.0h,-1.0h,1.0h,-1.0h), half4(0.0h,1.0h,1.0h,-1.0h),
    half4(0.0h,-1.0h,-1.0h,1.0h), half4(0.0h,1.0h,-1.0h,1.0h), half4(0.0h,-1.0h,1.0h,1.0h), half4(0.0h,1.0h,1.0h,1.0h),
    half4(-1.0h,-1.0h,-1.0h,-1.0h), half4(1.0h,-1.0h,-1.0h,-1.0h), half4(-1.0h,1.0h,-1.0h,-1.0h), half4(1.0h,1.0h,-1.0h,-1.0h),
    half4(-1.0h,-1.0h,1.0h,-1.0h), half4(1.0h,-1.0h,1.0h,-1.0h), half4(-1.0h,1.0h,1.0h,-1.0h), half4(1.0h,1.0h,1.0h,-1.0h),
    half4(-1.0h,-1.0h,-1.0h,1.0h), half4(1.0h,-1.0h,-1.0h,1.0h), half4(-1.0h,1.0h,-1.0h,1.0h), half4(1.0h,1.0h,-1.0h,1.0h),
    half4(-1.0h,-1.0h,1.0h,1.0h), half4(1.0h,-1.0h,1.0h,1.0h), half4(-1.0h,1.0h,1.0h,1.0h), half4(1.0h,1.0h,1.0h,1.0h),
};

// Parallel 4-nibble LUT 16-weight BITCOS accumulate into persistent float4 accumulator:
// breaks the 16-deep serial s16 >>= m chain into 4 independent constant-LUT half4 loads + 4 float4 FMAs!
static inline float4 bitcos_accum16_v4(
        uint mask16, uint s16,
        float4 xv0, float4 xv1, float4 xv2, float4 xv3,
        float4 acc4) {
    const uint m0 = (mask16      ) & 0xFu;
    const uint m1 = (mask16 >>  4) & 0xFu;
    const uint m2 = (mask16 >>  8) & 0xFu;
    const uint m3 = (mask16 >> 12) & 0xFu;
    const uint c0 = popcount(m0);
    const uint c1 = popcount(m1);
    const uint c2 = popcount(m2);
    acc4 = fma(float4(k_bitcos_nib_lut[(m0 << 4) | ( s16                 & 0xFu)]), xv0, acc4);
    acc4 = fma(float4(k_bitcos_nib_lut[(m1 << 4) | ((s16 >> c0)          & 0xFu)]), xv1, acc4);
    acc4 = fma(float4(k_bitcos_nib_lut[(m2 << 4) | ((s16 >> (c0 + c1))   & 0xFu)]), xv2, acc4);
    acc4 = fma(float4(k_bitcos_nib_lut[(m3 << 4) | ((s16 >> (c0+c1+c2))  & 0xFu)]), xv3, acc4);
    return acc4;
}

// BITCOS MoE decode: 4 rows/simdgroup x 4 simdgroups/TG = 16 rows/TG, threadgroup s_x reuse across all 16 rows,
// 16 weights (1 ushort bitmap) per lane with native 32-bit sign window (2x fewer simd reductions than uchar!),
// plus optional inline SpQR CSR + lb.bias + F16 Super-Expert bypass!
// Grid: ((d_out + 15) / 16, n_pairs, 1), threadgroup: (32, 4, 1)
kernel void kernel_bitcos_id_mv_row4(
        constant ggml_metal_kargs_bitcos & args,
        device const char    * bitmap_buf,
        device const char    * signs_buf,
        device const char    * off_buf,
        device const char    * scales_buf,
        device const char    * x_buf,
        device const char    * ids_buf,
        device const char    * bias_buf,
        device const int32_t * csr_row_ptr,
        device const int32_t * csr_col_idx,
        device const char    * csr_val_buf,
        device       char    * dst_buf,
        device const int32_t * se_ids,
        device const char    * se_weights,
        threadgroup  float   * s_x [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int pair   = int(tgpig.y);
    const int r_base = int(tgpig.x) * 16 + int(sgitg) * 4;
    if (pair >= args.n_pairs) {
        return;
    }

    const int s = pair % args.n_used;
    const int t = pair / args.n_used;
    device float * dst_row = (device float *)(dst_buf + uint64_t(s) * args.nb_d1 + uint64_t(t) * args.nb_d2);
    const int e = *(device const int32_t *)(ids_buf + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);
    if (e < 0 || e >= args.n_expert) {
        if (tiisg == 0 && r_base < args.d_out) {
            FOR_UNROLL (int k = 0; k < 4; ++k) {
                if (r_base + k < args.d_out) {
                    dst_row[r_base + k] = 0.0f;
                }
            }
        }
        return;
    }

    const int ix1 = s % args.n_x;
    device const float4 * x4  = (device const float4 *)(x_buf + uint64_t(ix1) * args.nb_x1 + uint64_t(t) * args.nb_x2);
    threadgroup  float4 * sx4 = (threadgroup  float4 *) s_x;
    const int n4 = args.d_in >> 2;
    for (int i = int(tiitg); i < n4; i += 128) {
        sx4[i] = x4[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (r_base >= args.d_out) {
        return;
    }

    int se_slot = -1;
    if (args.n_se > 0) {
        for (int k = 0; k < args.n_se; ++k) {
            if (se_ids[k] == e) {
                se_slot = k;
                break;
            }
        }
    }
    if (se_slot >= 0) {
        const int rr[4] = {
            r_base,
            min(r_base + 1, args.d_out - 1),
            min(r_base + 2, args.d_out - 1),
            min(r_base + 3, args.d_out - 1),
        };
        float se_acc[4];
        bitcos_se_dot_f16_rows<4>(
            se_weights + uint64_t(se_slot) * args.nb_se2, args.nb_se1,
            s_x, args.d_in, rr, tiisg, se_acc);
        if (tiisg == 0) {
            FOR_UNROLL (int k = 0; k < 4; ++k) {
                if (r_base + k < args.d_out) {
                    dst_row[r_base + k] = se_acc[k];
                }
            }
        }
        return;
    }

    device const int32_t * off_data = (device const int32_t *) off_buf;
    device const uchar   * signs    = (device const uchar   *) signs_buf;
    device const char    * bm_exp   = bitmap_buf + uint64_t(e) * args.nb_bm2;
    const int bm_u16s = args.d_in >> 4; // caller guarantees d_in % 32 == 0 and bm_aligned4

    uint   base_nz[4];
    bool   row_active[4];
    float4 acc4[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };
    device const ushort * bm_rows[4];

    FOR_UNROLL (int k = 0; k < 4; ++k) {
        const int rk = r_base + k;
        if (rk < args.d_out) {
            const int ridx = e * args.d_out + rk;
            const uint s0  = uint(off_data[ridx]);
            const uint s1  = uint(off_data[ridx + 1]);
            base_nz[k]    = s0;
            row_active[k] = (s0 != s1);
            bm_rows[k]    = (device const ushort *)(bm_exp + uint64_t(rk) * args.nb_bm1);
        } else {
            base_nz[k]    = 0u;
            row_active[k] = false;
            bm_rows[k]    = nullptr;
        }
    }

    for (int w0 = 0; w0 < bm_u16s; w0 += 32) {
        const int  w    = w0 + int(tiisg);
        const bool w_ok = (w < bm_u16s);
        const float4 xv0 = w_ok ? sx4[w * 4 + 0] : float4(0.0f);
        const float4 xv1 = w_ok ? sx4[w * 4 + 1] : float4(0.0f);
        const float4 xv2 = w_ok ? sx4[w * 4 + 2] : float4(0.0f);
        const float4 xv3 = w_ok ? sx4[w * 4 + 3] : float4(0.0f);

        FOR_UNROLL (int k = 0; k < 4; ++k) {
            if (!row_active[k]) {
                continue;
            }
            const uint mask16   = w_ok ? uint(bm_rows[k][w]) : 0u;
            const uint cnt      = popcount(mask16);
            const uint lane_off = simd_prefix_exclusive_sum(cnt);
            const uint wave_tot = simd_shuffle(lane_off + cnt, 31u);
            const uint s16      = bitcos_load_sign16(signs, base_nz[k] + lane_off, cnt);
            acc4[k] = bitcos_accum16_v4(mask16, s16, xv0, xv1, xv2, xv3, acc4[k]);
            base_nz[k] += wave_tot;
        }
    }

    device const char * s_base = scales_buf + uint64_t(e) * args.nb_s1;
    device const char * b_base = (args.has_bias != 0) ? (bias_buf + uint64_t(e) * args.nb_b1) : nullptr;

    FOR_UNROLL (int k = 0; k < 4; ++k) {
        const int rk = r_base + k;
        if (rk >= args.d_out) {
            continue;
        }
        const float dot_v = row_active[k] ? simd_sum((acc4[k].x + acc4[k].y) + (acc4[k].z + acc4[k].w)) : 0.0f;
        float csr_v = 0.0f;
        if (args.has_csr != 0) {
            const int ridx = e * args.d_out + rk;
            const int rp0  = csr_row_ptr[ridx];
            const int rp1  = csr_row_ptr[ridx + 1];
            float c_acc = 0.0f;
            for (int p = rp0 + int(tiisg); p < rp1; p += 32) {
                const float wv = (args.csr_val_f16 != 0)
                    ? float(((device const half *) csr_val_buf)[p])
                    : ((device const float *) csr_val_buf)[p];
                c_acc = fma(wv, s_x[csr_col_idx[p]], c_acc);
            }
            csr_v = simd_sum(c_acc);
        }
        if (tiisg == 0) {
            const int s_idx = (args.per_row_scale != 0) ? rk : 0;
            const float scale = (args.scale_is_f16 != 0)
                ? float(((device const half *) s_base)[s_idx])
                : ((device const float *) s_base)[s_idx];
            float bval = 0.0f;
            if (b_base != nullptr) {
                bval = (args.bias_is_f16 != 0)
                    ? float(((device const half *) b_base)[rk])
                    : ((device const float *) b_base)[rk];
            }
            dst_row[rk] = scale * dot_v + bval + csr_v;
        }
    }
}

// Helper: 2-row BITCOS + optional CSR + bias single-projection dot over 32-lane simdgroup from s_x.
static inline void bitcos_row2_single(
        device const char       * bitmap_buf, uint64_t nb_bm1, uint64_t nb_bm2,
        device const uchar      * signs,
        device const int32_t    * off_data,
        device const char       * scales_buf, uint64_t nb_s1, int scale_f16, int per_row_s,
        device const char       * bias_buf,   uint64_t nb_b1, int has_bias,  int bias_f16,
        int                       has_csr,    int csr_f16,
        device const int32_t    * csr_rp,
        device const int32_t    * csr_ci,
        device const char       * csr_val,
        threadgroup const float * s_x,
        int                       d_in,
        int                       d_out,
        int                       e,
        const thread int        (&rr)[2],
        ushort                    tiisg,
        thread float            (&out_v)[2]) {
    device const char * bm_exp = bitmap_buf + uint64_t(e) * nb_bm2;
    const int bm_u16s = d_in >> 4;
    threadgroup const float4 * sx4 = (threadgroup const float4 *) s_x;

    uint   base_nz[2];
    bool   active[2];
    float4 acc4[2] = { float4(0.0f), float4(0.0f) };
    device const ushort * bm_rows[2];
    FOR_UNROLL (int k = 0; k < 2; ++k) {
        const int ridx = e * d_out + rr[k];
        const uint s0  = uint(off_data[ridx]);
        const uint s1  = uint(off_data[ridx + 1]);
        base_nz[k] = s0;
        active[k]  = (s0 != s1);
        bm_rows[k] = (device const ushort *)(bm_exp + uint64_t(rr[k]) * nb_bm1);
    }

    for (int w0 = 0; w0 < bm_u16s; w0 += 32) {
        const int  w    = w0 + int(tiisg);
        const bool w_ok = (w < bm_u16s);
        const float4 xv0 = w_ok ? sx4[w * 4 + 0] : float4(0.0f);
        const float4 xv1 = w_ok ? sx4[w * 4 + 1] : float4(0.0f);
        const float4 xv2 = w_ok ? sx4[w * 4 + 2] : float4(0.0f);
        const float4 xv3 = w_ok ? sx4[w * 4 + 3] : float4(0.0f);
        FOR_UNROLL (int k = 0; k < 2; ++k) {
            if (!active[k]) { continue; }
            const uint mask16   = w_ok ? uint(bm_rows[k][w]) : 0u;
            const uint cnt      = popcount(mask16);
            const uint lane_off = simd_prefix_exclusive_sum(cnt);
            const uint wave_tot = simd_shuffle(lane_off + cnt, 31u);
            const uint s16      = bitcos_load_sign16(signs, base_nz[k] + lane_off, cnt);
            acc4[k] = bitcos_accum16_v4(mask16, s16, xv0, xv1, xv2, xv3, acc4[k]);
            base_nz[k] += wave_tot;
        }
    }

    device const char * s_base = scales_buf + uint64_t(e) * nb_s1;
    device const char * b_base = (has_bias != 0) ? (bias_buf + uint64_t(e) * nb_b1) : nullptr;
    FOR_UNROLL (int k = 0; k < 2; ++k) {
        const float dot_v = active[k] ? simd_sum((acc4[k].x + acc4[k].y) + (acc4[k].z + acc4[k].w)) : 0.0f;
        float csr_v = 0.0f;
        if (has_csr != 0) {
            const int ridx = e * d_out + rr[k];
            const int rp0  = csr_rp[ridx];
            const int rp1  = csr_rp[ridx + 1];
            float c_acc = 0.0f;
            for (int p = rp0 + int(tiisg); p < rp1; p += 32) {
                const float wv = (csr_f16 != 0)
                    ? float(((device const half *) csr_val)[p])
                    : ((device const float *) csr_val)[p];
                c_acc = fma(wv, s_x[csr_ci[p]], c_acc);
            }
            csr_v = simd_sum(c_acc);
        }
        const int s_idx = (per_row_s != 0) ? rr[k] : 0;
        const float scale = (scale_f16 != 0)
            ? float(((device const half *) s_base)[s_idx])
            : ((device const float *) s_base)[s_idx];
        float bval = 0.0f;
        if (b_base != nullptr) {
            bval = (bias_f16 != 0)
                ? float(((device const half *) b_base)[rr[k]])
                : ((device const float *) b_base)[rr[k]];
        }
        out_v[k] = scale * dot_v + bval + csr_v;
    }
}

// Fused Inkling2 BITCOS MoE Gate + Up + Softcapped SwiGLU (up to 29 ops -> 1 kernel!):
// Reads s_x ONCE across (up[r0], up[r1], gate[r0], gate[r1]) + inline SpQR CSR + bias + F16 SE bypass!
// Grid: ((d_out + 7) / 8, n_pairs, 1), threadgroup: (32, 4, 1)
kernel void kernel_bitcos_id_gate_up_swiglu_softcap(
        constant ggml_metal_kargs_bitcos_gate_up_softcap & args,
        device const char    * x_buf,
        device const char    * ids_buf,
        device       char    * dst_buf,
        device const char    * up_bm,
        device const char    * up_sgn,
        device const char    * up_off,
        device const char    * up_s,
        device const char    * up_b,
        device const int32_t * up_rp,
        device const int32_t * up_ci,
        device const char    * up_val,
        device const int32_t * up_sei,
        device const char    * up_sew,
        device const char    * gt_bm,
        device const char    * gt_sgn,
        device const char    * gt_off,
        device const char    * gt_s,
        device const char    * gt_b,
        device const int32_t * gt_rp,
        device const int32_t * gt_ci,
        device const char    * gt_val,
        device const int32_t * gt_sei,
        device const char    * gt_sew,
        threadgroup  float   * s_x [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int pair   = int(tgpig.y);
    const int r_base = int(tgpig.x) * 8 + int(sgitg) * 2;
    if (pair >= args.n_pairs) {
        return;
    }

    const int s = pair % args.n_used;
    const int t = pair / args.n_used;
    device float * dst_row = (device float *)(dst_buf + uint64_t(s) * args.nb_d1 + uint64_t(t) * args.nb_d2);
    const int e = *(device const int32_t *)(ids_buf + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);
    if (e < 0 || e >= args.n_expert) {
        if (tiisg == 0 && r_base < args.d_out) {
            dst_row[r_base] = 0.0f;
            if (r_base + 1 < args.d_out) { dst_row[r_base + 1] = 0.0f; }
        }
        return;
    }

    const int ix1 = s % args.n_x;
    device const float4 * x4  = (device const float4 *)(x_buf + uint64_t(ix1) * args.nb_x1 + uint64_t(t) * args.nb_x2);
    threadgroup  float4 * sx4 = (threadgroup  float4 *) s_x;
    const int n4 = args.d_in >> 2;
    for (int i = int(tiitg); i < n4; i += 128) {
        sx4[i] = x4[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (r_base >= args.d_out) {
        return;
    }

    int se_up = -1;
    if (args.up_n_se > 0) {
        for (int k = 0; k < args.up_n_se; ++k) {
            if (up_sei[k] == e) { se_up = k; break; }
        }
    }
    int se_gt = -1;
    if (args.gt_n_se > 0) {
        for (int k = 0; k < args.gt_n_se; ++k) {
            if (gt_sei[k] == e) { se_gt = k; break; }
        }
    }

    const int rr[2] = { r_base, min(r_base + 1, args.d_out - 1) };
    float u_v[2], g_v[2];

    if (se_up < 0 && se_gt < 0) {
        // Lockstep 4-row BITCOS decode: reads sx4 ONCE across (up[r0], up[r1], gate[r0], gate[r1])!
        device const int32_t * up_off_d = (device const int32_t *) up_off;
        device const int32_t * gt_off_d = (device const int32_t *) gt_off;
        device const uchar   * up_sg    = (device const uchar   *) up_sgn;
        device const uchar   * gt_sg    = (device const uchar   *) gt_sgn;
        device const char    * up_exp   = up_bm + uint64_t(e) * args.up_nb_bm2;
        device const char    * gt_exp   = gt_bm + uint64_t(e) * args.gt_nb_bm2;
        const int bm_u16s = args.d_in >> 4;

        uint   nz_u[2], nz_g[2];
        bool   act_u[2], act_g[2];
        float4 acc_u[2] = { float4(0.0f), float4(0.0f) };
        float4 acc_g[2] = { float4(0.0f), float4(0.0f) };
        device const ushort * bm_u[2];
        device const ushort * bm_g[2];

        FOR_UNROLL (int k = 0; k < 2; ++k) {
            const int ridx = e * args.d_out + rr[k];
            const uint us0 = uint(up_off_d[ridx]), us1 = uint(up_off_d[ridx + 1]);
            const uint gs0 = uint(gt_off_d[ridx]), gs1 = uint(gt_off_d[ridx + 1]);
            nz_u[k] = us0; act_u[k] = (us0 != us1);
            nz_g[k] = gs0; act_g[k] = (gs0 != gs1);
            bm_u[k] = (device const ushort *)(up_exp + uint64_t(rr[k]) * args.up_nb_bm1);
            bm_g[k] = (device const ushort *)(gt_exp + uint64_t(rr[k]) * args.gt_nb_bm1);
        }

        for (int w0 = 0; w0 < bm_u16s; w0 += 32) {
            const int  w    = w0 + int(tiisg);
            const bool w_ok = (w < bm_u16s);
            const float4 xv0 = w_ok ? sx4[w * 4 + 0] : float4(0.0f);
            const float4 xv1 = w_ok ? sx4[w * 4 + 1] : float4(0.0f);
            const float4 xv2 = w_ok ? sx4[w * 4 + 2] : float4(0.0f);
            const float4 xv3 = w_ok ? sx4[w * 4 + 3] : float4(0.0f);

            FOR_UNROLL (int k = 0; k < 2; ++k) {
                if (act_u[k]) {
                    const uint mask16   = w_ok ? uint(bm_u[k][w]) : 0u;
                    const uint cnt      = popcount(mask16);
                    const uint lane_off = simd_prefix_exclusive_sum(cnt);
                    const uint wave_tot = simd_shuffle(lane_off + cnt, 31u);
                    const uint s16      = bitcos_load_sign16(up_sg, nz_u[k] + lane_off, cnt);
                    acc_u[k] = bitcos_accum16_v4(mask16, s16, xv0, xv1, xv2, xv3, acc_u[k]);
                    nz_u[k] += wave_tot;
                }
                if (act_g[k]) {
                    const uint mask16   = w_ok ? uint(bm_g[k][w]) : 0u;
                    const uint cnt      = popcount(mask16);
                    const uint lane_off = simd_prefix_exclusive_sum(cnt);
                    const uint wave_tot = simd_shuffle(lane_off + cnt, 31u);
                    const uint s16      = bitcos_load_sign16(gt_sg, nz_g[k] + lane_off, cnt);
                    acc_g[k] = bitcos_accum16_v4(mask16, s16, xv0, xv1, xv2, xv3, acc_g[k]);
                    nz_g[k] += wave_tot;
                }
            }
        }

        device const char * up_sb = up_s + uint64_t(e) * args.up_nb_s1;
        device const char * gt_sb = gt_s + uint64_t(e) * args.gt_nb_s1;
        device const char * up_bb = (args.up_has_bias != 0) ? (up_b + uint64_t(e) * args.up_nb_b1) : nullptr;
        device const char * gt_bb = (args.gt_has_bias != 0) ? (gt_b + uint64_t(e) * args.gt_nb_b1) : nullptr;

        FOR_UNROLL (int k = 0; k < 2; ++k) {
            const float ud = act_u[k] ? simd_sum((acc_u[k].x + acc_u[k].y) + (acc_u[k].z + acc_u[k].w)) : 0.0f;
            const float gd = act_g[k] ? simd_sum((acc_g[k].x + acc_g[k].y) + (acc_g[k].z + acc_g[k].w)) : 0.0f;
            float ucsr = 0.0f, gcsr = 0.0f;
            if (args.up_has_csr != 0) {
                const int ridx = e * args.d_out + rr[k];
                const int rp0  = up_rp[ridx], rp1 = up_rp[ridx + 1];
                float ca = 0.0f;
                for (int p = rp0 + int(tiisg); p < rp1; p += 32) {
                    const float wv = (args.up_csr_f16 != 0) ? float(((device const half *) up_val)[p]) : ((device const float *) up_val)[p];
                    ca = fma(wv, s_x[up_ci[p]], ca);
                }
                ucsr = simd_sum(ca);
            }
            if (args.gt_has_csr != 0) {
                const int ridx = e * args.d_out + rr[k];
                const int rp0  = gt_rp[ridx], rp1 = gt_rp[ridx + 1];
                float ca = 0.0f;
                for (int p = rp0 + int(tiisg); p < rp1; p += 32) {
                    const float wv = (args.gt_csr_f16 != 0) ? float(((device const half *) gt_val)[p]) : ((device const float *) gt_val)[p];
                    ca = fma(wv, s_x[gt_ci[p]], ca);
                }
                gcsr = simd_sum(ca);
            }
            const int us_i = (args.up_per_row_s != 0) ? rr[k] : 0;
            const int gs_i = (args.gt_per_row_s != 0) ? rr[k] : 0;
            const float usc = (args.up_scale_f16 != 0) ? float(((device const half *) up_sb)[us_i]) : ((device const float *) up_sb)[us_i];
            const float gsc = (args.gt_scale_f16 != 0) ? float(((device const half *) gt_sb)[gs_i]) : ((device const float *) gt_sb)[gs_i];
            const float ubv = (up_bb != nullptr) ? ((args.up_bias_f16 != 0) ? float(((device const half *) up_bb)[rr[k]]) : ((device const float *) up_bb)[rr[k]]) : 0.0f;
            const float gbv = (gt_bb != nullptr) ? ((args.gt_bias_f16 != 0) ? float(((device const half *) gt_bb)[rr[k]]) : ((device const float *) gt_bb)[rr[k]]) : 0.0f;
            u_v[k] = usc * ud + ubv + ucsr;
            g_v[k] = gsc * gd + gbv + gcsr;
        }
    } else {
        if (se_up >= 0) {
            bitcos_se_dot_f16_rows<2>(up_sew + uint64_t(se_up) * args.up_nb_se2, args.up_nb_se1, s_x, args.d_in, rr, tiisg, u_v);
        } else {
            bitcos_row2_single(
                up_bm, args.up_nb_bm1, args.up_nb_bm2, (device const uchar *) up_sgn, (device const int32_t *) up_off,
                up_s, args.up_nb_s1, args.up_scale_f16, args.up_per_row_s,
                up_b, args.up_nb_b1, args.up_has_bias, args.up_bias_f16,
                args.up_has_csr, args.up_csr_f16, up_rp, up_ci, up_val,
                s_x, args.d_in, args.d_out, e, rr, tiisg, u_v);
        }
        if (se_gt >= 0) {
            bitcos_se_dot_f16_rows<2>(gt_sew + uint64_t(se_gt) * args.gt_nb_se2, args.gt_nb_se1, s_x, args.d_in, rr, tiisg, g_v);
        } else {
            bitcos_row2_single(
                gt_bm, args.gt_nb_bm1, args.gt_nb_bm2, (device const uchar *) gt_sgn, (device const int32_t *) gt_off,
                gt_s, args.gt_nb_s1, args.gt_scale_f16, args.gt_per_row_s,
                gt_b, args.gt_nb_b1, args.gt_has_bias, args.gt_bias_f16,
                args.gt_has_csr, args.gt_csr_f16, gt_rp, gt_ci, gt_val,
                s_x, args.d_in, args.d_out, e, rr, tiisg, g_v);
        }
    }

    if (tiisg == 0) {
        FOR_UNROLL (int k = 0; k < 2; ++k) {
            if (r_base + k < args.d_out) {
                const float g = g_v[k];
                const float u = u_v[k];
                const float g_sig = 1.0f / (1.0f + exp(-g));
                const float g_cap = args.g_cap * precise::tanh(g * args.inv_g_cap);
                const float u_cap = args.u_cap * precise::tanh(u * args.inv_u_cap);
                dst_row[r_base + k] = (g_cap * g_sig) * u_cap;
            }
        }
    }
}

#ifdef GGML_METAL_HAS_TENSOR
// BITCOS Metal 4 NAX MoE prefill (BM=128, BN=32, BK=32, 4x1 execution_simdgroup — single cT = ZERO register spill!):
// - All 4 simdgroups 100% active on 128 rows x 32 tokens, 16 KB shmem = 2 TGs/core!
// - Branchless 256-entry constant half4 nibble LUT + single aligned uint32 sign window load!
// - Hoisted SpQR CSR entries (2/row in registers) + Inline F16 Super-Expert bypass!
// Grid: ((d_out + 127) / 128, n_expert, 1), threadgroup: (128, 1, 1), shmem: 16384
kernel void kernel_bitcos_id_nax(
        constant ggml_metal_kargs_bitcos & args,
        device const char    * bitmap_buf,
        device const char    * signs_buf,
        device const char    * off_buf,
        device const char    * scales_buf,
        device const char    * x_buf,
        device const char    * ids_buf,
        device const char    * bias_buf,
        device const int32_t * csr_row_ptr,
        device const int32_t * csr_col_idx,
        device const char    * csr_val_buf,
        device       char    * dst_buf,
        device const int32_t * se_ids,
        device const char    * se_weights,
        threadgroup  char    * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BLOCK_THREADS = 128;
    constexpr int BM = 128;
    constexpr int BN = 32;
    constexpr int BK = 32;
    constexpr int SM = 32;
    constexpr int SN = 32;

    const int e   = int(tgpig.y);
    const int r0  = int(tgpig.x) * BM;
    const int nr0 = min(BM, args.d_out - r0);
    if (nr0 <= 0) {
        return;
    }

    threadgroup half  * sa = (threadgroup half  *)(shmem);
    threadgroup half  * sb = (threadgroup half  *)(shmem + BM * BK * sizeof(half));
    threadgroup float * sc = (threadgroup float *)(shmem);

    threadgroup int s_sg_cnt[4];
    threadgroup int s_sg_off[4];
    threadgroup int s_buf[192];
    threadgroup int s_buf_cnt;
    threadgroup int s_inv_cnt;
    threadgroup int s_inv[128];

    if (tiitg == 0) {
        s_buf_cnt = 0;
    }

    int se_slot = -1;
    if (args.n_se > 0) {
        for (int k = 0; k < args.n_se; ++k) {
            if (se_ids[k] == e) {
                se_slot = k;
                break;
            }
        }
    }

    device const int32_t * off_data = (device const int32_t *) off_buf;
    device const uchar   * signs    = (device const uchar   *) signs_buf;
    device const char    * bm_exp   = bitmap_buf + uint64_t(e) * args.nb_bm2;
    device const char    * s_base   = scales_buf + uint64_t(e) * args.nb_s1;
    device const char    * b_base   = (args.has_bias != 0) ? (bias_buf + uint64_t(e) * args.nb_b1) : nullptr;

    const int  lr0      = min(int(tiitg), nr0 - 1);
    const bool row_ok   = (int(tiitg) < nr0);
    const uint nz_start = (se_slot < 0) ? uint(off_data[e * args.d_out + r0 + lr0]) : 0u;
    const bool row_nz   = (se_slot < 0 && row_ok) ? (uint(off_data[e * args.d_out + r0 + lr0 + 1]) != nz_start) : false;
    device const uint  * bm_u32 = (device const uint  *)(bm_exp + uint64_t(r0 + lr0) * args.nb_bm1);
    device const half4 * se_row = (se_slot >= 0) ? (device const half4 *)(se_weights + uint64_t(se_slot) * args.nb_se2 + uint64_t(r0 + lr0) * args.nb_se1) : nullptr;

    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa + sgitg * SM * BK, dextents<int32_t, 2>(BK, SM));
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb, dextents<int32_t, 2>(BK, SN));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(SN, SM, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroup> mm0;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(SN, SM, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm;

    const short ib0 = tiitg & 3;
    const short rb0 = tiitg >> 2;
    const int n_words = args.d_in >> 5;

    for (int p0 = 0; p0 < args.n_pairs; p0 += BLOCK_THREADS) {
        const int p = p0 + int(tiitg);
        bool hit = false;
        bool inv = false;
        if (p < args.n_pairs) {
            const int s = p % args.n_used;
            const int t = p / args.n_used;
            const int32_t eid = *(device const int32_t *)(ids_buf + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);
            hit = (eid == e);
            inv = (e == 0) && (eid < 0 || eid >= args.n_expert);
        }

        const uint sg_rank = simd_prefix_exclusive_sum(uint(hit));
        const uint sg_tot  = simd_sum(uint(hit));
        if (tiisg == 0) {
            s_sg_cnt[sgitg] = int(sg_tot);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiitg == 0) {
            int acc = s_buf_cnt;
            for (int sg = 0; sg < 4; ++sg) {
                s_sg_off[sg] = acc;
                acc += s_sg_cnt[sg];
            }
            s_buf_cnt = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (hit) {
            s_buf[s_sg_off[sgitg] + int(sg_rank)] = p;
        }

        if (e == 0) {
            const uint isg_rank = simd_prefix_exclusive_sum(uint(inv));
            const uint isg_tot  = simd_sum(uint(inv));
            if (tiisg == 0) {
                s_sg_cnt[sgitg] = int(isg_tot);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tiitg == 0) {
                int acc = 0;
                for (int sg = 0; sg < 4; ++sg) {
                    s_sg_off[sg] = acc;
                    acc += s_sg_cnt[sg];
                }
                s_inv_cnt = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (inv) {
                s_inv[s_sg_off[sgitg] + int(isg_rank)] = p;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (s_inv_cnt > 0 && int(tiitg) < nr0) {
                for (int ik = 0; ik < s_inv_cnt; ++ik) {
                    const int ip = s_inv[ik];
                    const int s  = ip % args.n_used;
                    const int t  = ip / args.n_used;
                    device float * dst_p = (device float *)(dst_buf + uint64_t(s) * args.nb_d1 + uint64_t(t) * args.nb_d2);
                    dst_p[r0 + int(tiitg)] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool is_last = (p0 + BLOCK_THREADS >= args.n_pairs);
        const int  avail   = s_buf_cnt;
        if (avail == 0 || (!is_last && avail < BN)) {
            continue;
        }

        const int drain_end = is_last ? avail : (avail & ~(BN - 1));
        for (int off = 0; off < drain_end; off += BN) {
            const int n_chunk = min(BN, drain_end - off);
            const int p_b0    = s_buf[off + min(int(rb0), n_chunk - 1)];
            const int s_b0    = p_b0 % args.n_used;
            const int t_b0    = p_b0 / args.n_used;
            device const float4 * xp0 = (device const float4 *)(x_buf + uint64_t(s_b0 % args.n_x) * args.nb_x1 + uint64_t(t_b0) * args.nb_x2);

            auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
            uint nz_pos = nz_start;

            for (int w = 0; w < n_words; ++w) {
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // All 128 threads fill 128 rows of sa (32 halfs = 8 half4s/thread) using single aligned uint32 sign load + 256-entry LUT!
                {
                    threadgroup half4 * sa4 = (threadgroup half4 *)(sa + int(tiitg) * BK);
                    if (se_slot >= 0) {
                        const int base4 = w * 8;
                        FOR_UNROLL (int q = 0; q < 8; ++q) {
                            sa4[q] = se_row[base4 + q];
                        }
                    } else if (!row_nz) {
                        FOR_UNROLL (int q = 0; q < 8; ++q) {
                            sa4[q] = half4(0.0h);
                        }
                    } else {
                        const uint mask = bm_u32[w];
                        const uint tot  = popcount(mask);
                        uint s32        = bitcos_load_sign32(signs, nz_pos, tot);
                        nz_pos += tot;
                        const uint m0 = (mask      ) & 0xFu;
                        const uint m1 = (mask >>  4) & 0xFu;
                        const uint m2 = (mask >>  8) & 0xFu;
                        const uint m3 = (mask >> 12) & 0xFu;
                        const uint m4 = (mask >> 16) & 0xFu;
                        const uint m5 = (mask >> 20) & 0xFu;
                        const uint m6 = (mask >> 24) & 0xFu;
                        const uint m7 = (mask >> 28) & 0xFu;
                        sa4[0] = k_bitcos_nib_lut[(m0 << 4) | (s32 & 0xFu)]; s32 >>= popcount(m0);
                        sa4[1] = k_bitcos_nib_lut[(m1 << 4) | (s32 & 0xFu)]; s32 >>= popcount(m1);
                        sa4[2] = k_bitcos_nib_lut[(m2 << 4) | (s32 & 0xFu)]; s32 >>= popcount(m2);
                        sa4[3] = k_bitcos_nib_lut[(m3 << 4) | (s32 & 0xFu)]; s32 >>= popcount(m3);
                        sa4[4] = k_bitcos_nib_lut[(m4 << 4) | (s32 & 0xFu)]; s32 >>= popcount(m4);
                        sa4[5] = k_bitcos_nib_lut[(m5 << 4) | (s32 & 0xFu)]; s32 >>= popcount(m5);
                        sa4[6] = k_bitcos_nib_lut[(m6 << 4) | (s32 & 0xFu)]; s32 >>= popcount(m6);
                        sa4[7] = k_bitcos_nib_lut[(m7 << 4) | (s32 & 0xFu)];
                    }
                }

                {
                    const int ki4 = (w * 32 + 8 * ib0) >> 2;
                    threadgroup half4 * d0 = (threadgroup half4 *)(sb + rb0 * BK + 8 * ib0);
                    d0[0] = half4(xp0[ki4]); d0[1] = half4(xp0[ki4 + 1]);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
                {
                    auto sA = tA.slice(0, 0);
                    auto sB = tB.slice(0, 0);
                    if (w == 0) {
                        mm0.run(sB, sA, cT);
                    } else {
                        mm.run(sB, sA, cT);
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float * sc_sg = sc + sgitg * (SM * SN);
            {
                auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_sg, dextents<int32_t, 2>(SM, SN));
                cT.store(tC);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const int sr0  = r0 + int(sgitg) * SM;
            const int snr0 = min(SM, args.d_out - sr0);
            if (snr0 > 0 && int(tiisg) < snr0) {
                const int ri = sr0 + int(tiisg);
                if (se_slot >= 0) {
                    for (int tk = 0; tk < n_chunk; ++tk) {
                        const int mp = s_buf[off + tk];
                        const int ms = mp % args.n_used;
                        const int mt = mp / args.n_used;
                        device float * dst_row = (device float *)(dst_buf + uint64_t(ms) * args.nb_d1 + uint64_t(mt) * args.nb_d2);
                        dst_row[ri] = sc_sg[tk * SM + int(tiisg)];
                    }
                } else {
                    const int s_idx = (args.per_row_scale != 0) ? ri : 0;
                    const float scale = (args.scale_is_f16 != 0)
                        ? float(((device const half *) s_base)[s_idx])
                        : ((device const float *) s_base)[s_idx];
                    float bval = 0.0f;
                    if (b_base != nullptr) {
                        bval = (args.bias_is_f16 != 0)
                            ? float(((device const half *) b_base)[ri])
                            : ((device const float *) b_base)[ri];
                    }
                    const int rp0 = (args.has_csr != 0) ? csr_row_ptr[e * args.d_out + ri]     : 0;
                    const int rp1 = (args.has_csr != 0) ? csr_row_ptr[e * args.d_out + ri + 1] : 0;
                    const int n_csr = rp1 - rp0;
                    const int n_reg = min(n_csr, 2);
                    int   r_ci[2];
                    float r_wv[2];
                    for (int c = 0; c < n_reg; ++c) {
                        r_ci[c] = csr_col_idx[rp0 + c];
                        r_wv[c] = (args.csr_val_f16 != 0)
                            ? float(((device const half *) csr_val_buf)[rp0 + c])
                            : ((device const float *) csr_val_buf)[rp0 + c];
                    }
                    for (int tk = 0; tk < n_chunk; ++tk) {
                        const int mp = s_buf[off + tk];
                        const int ms = mp % args.n_used;
                        const int mt = mp / args.n_used;
                        float csr_v = 0.0f;
                        if (n_csr > 0) {
                            device const float * xp = (device const float *)(x_buf + uint64_t(ms % args.n_x) * args.nb_x1 + uint64_t(mt) * args.nb_x2);
                            for (int c = 0; c < n_reg; ++c) {
                                csr_v = fma(r_wv[c], xp[r_ci[c]], csr_v);
                            }
                            for (int cp = rp0 + n_reg; cp < rp1; ++cp) {
                                const float wv = (args.csr_val_f16 != 0)
                                    ? float(((device const half *) csr_val_buf)[cp])
                                    : ((device const float *) csr_val_buf)[cp];
                                csr_v = fma(wv, xp[csr_col_idx[cp]], csr_v);
                            }
                        }
                        device float * dst_row = (device float *)(dst_buf + uint64_t(ms) * args.nb_d1 + uint64_t(mt) * args.nb_d2);
                        dst_row[ri] = scale * sc_sg[tk * SM + int(tiisg)] + bval + csr_v;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const int rem = avail - drain_end;
        if (rem > 0 && int(tiitg) < rem) {
            s_buf[int(tiitg)] = s_buf[drain_end + int(tiitg)];
        }
        if (tiitg == 0) {
            s_buf_cnt = rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// BITCOS Metal 4 NAX prefill (BM=64, BN=64, BK=32, 4 independent execution_simdgroup)
// Threads 0..63 each own 1 row and advance nz_pos sequentially across 32-bit bitmap words while NAX computes 64 tokens!
kernel void kernel_bitcos_mm_nax(
        constant ggml_metal_kargs_bitcos & args,
        device const char * bitmap_buf,
        device const char * signs_buf,
        device const char * off_buf,
        device const char * scales_buf,
        device const char * x_buf,
        device const char * bias_buf,
        device       char * dst_buf,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int SM = 32;
    constexpr int SN = 32;

    threadgroup half  * sa = (threadgroup half  *)(shmem);
    threadgroup half  * sb = (threadgroup half  *)(shmem + BM * BK * sizeof(half));
    threadgroup float * sc = (threadgroup float *)(shmem);

    const int r0  = int(tgpig.y) * BM;
    const int r1  = int(tgpig.x) * BN;
    const int nr0 = min(BM, args.d_out - r0);
    const int nr1 = min(BN, args.n_pairs - r1);
    if (nr0 <= 0 || nr1 <= 0) {
        return;
    }

    const short sg_m = sgitg & 1;
    const short sg_n = sgitg >> 1;

    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa + sg_m * SM * BK, dextents<int32_t, 2>(BK, SM));
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb + sg_n * SN * BK, dextents<int32_t, 2>(BK, SN));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(SN, SM, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();

    device const int32_t * off_data = (device const int32_t *) off_buf;
    device const uchar   * signs    = (device const uchar   *) signs_buf;

    const int   row_a   = min(int(tiitg), nr0 - 1);
    const bool  row_ok  = (int(tiitg) < nr0);
    uint nz_pos         = (tiitg < 64) ? uint(off_data[r0 + row_a]) : 0u;
    const bool row_nz   = (tiitg < 64 && row_ok) ? (uint(off_data[r0 + row_a + 1]) != nz_pos) : false;
    device const uchar * bm_row = (tiitg < 64) ? (device const uchar *)(bitmap_buf + uint64_t(r0 + row_a) * args.nb_bm1) : nullptr;

    const short ib0  = tiitg & 3;
    const short rb0  = tiitg >> 2;
    const short lrb0 = min(int(rb0),      nr1 - 1);
    const short lrb1 = min(int(rb0 + 32), nr1 - 1);

    const int n_words = args.d_in / 32;
    for (int w = 0; w < n_words; ++w) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiitg < 64) {
            threadgroup half * sa_row = sa + int(tiitg) * BK;
            if (!row_nz) {
                threadgroup half4 * z4 = (threadgroup half4 *) sa_row;
                FOR_UNROLL (int c = 0; c < 8; ++c) { z4[c] = half4(0.0h); }
            } else {
                const int b0 = w * 4;
                uint mask = uint(bm_row[b0]) | (uint(bm_row[b0 + 1]) << 8u)
                          | (uint(bm_row[b0 + 2]) << 16u) | (uint(bm_row[b0 + 3]) << 24u);
                threadgroup half4 * z4 = (threadgroup half4 *) sa_row;
                FOR_UNROLL (int c = 0; c < 8; ++c) { z4[c] = half4(0.0h); }
                while (mask != 0u) {
                    const uint bit = ctz(mask);
                    mask &= (mask - 1u);
                    const uint sbit = (uint(signs[nz_pos >> 3u]) >> (nz_pos & 7u)) & 1u;
                    ++nz_pos;
                    sa_row[bit] = (sbit != 0u) ? half(1.0h) : half(-1.0h);
                }
            }
        }

        {
            const int ki = w * 32 + 8 * ib0;
            device const float4 * x0 = (device const float4 *)(x_buf + uint64_t(r1 + lrb0) * args.nb_x1) + (ki >> 2);
            device const float4 * x1 = (device const float4 *)(x_buf + uint64_t(r1 + lrb1) * args.nb_x1) + (ki >> 2);
            threadgroup half4 * d0 = (threadgroup half4 *)(sb + rb0 * BK + 8 * ib0);
            threadgroup half4 * d1 = (threadgroup half4 *)(sb + (rb0 + 32) * BK + 8 * ib0);
            d0[0] = half4(x0[0]); d0[1] = half4(x0[1]);
            d1[0] = half4(x1[0]); d1[1] = half4(x1[1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(0, 0);
        auto sB = tB.slice(0, 0);
        mm.run(sB, sA, cT);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * sc_sg = sc + sgitg * (SM * SN);
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_sg, dextents<int32_t, 2>(SM, SN));
    cT.store(tC);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const int sr0  = r0 + sg_m * SM;
    const int sr1  = r1 + sg_n * SN;
    const int snr0 = min(SM, args.d_out - sr0);
    const int snr1 = min(SN, args.n_pairs - sr1);
    if (snr0 > 0 && snr1 > 0 && tiisg < snr0) {
        const int ri = sr0 + int(tiisg);
        const int s_idx = (args.per_row_scale != 0) ? ri : 0;
        const float scale = (args.scale_is_f16 != 0)
            ? float(((device const half *) scales_buf)[s_idx])
            : ((device const float *) scales_buf)[s_idx];
        float bval = 0.0f;
        if (args.has_bias != 0) {
            bval = (args.bias_is_f16 != 0)
                ? float(((device const half *) bias_buf)[ri])
                : ((device const float *) bias_buf)[ri];
        }
        for (int t = 0; t < snr1; ++t) {
            device float * dst_row = (device float *)(dst_buf + uint64_t(sr1 + t) * args.nb_d1);
            dst_row[ri] = scale * sc_sg[t * SM + int(tiisg)] + bval;
        }
    }
}
#endif

// Sparse CSR FP16/F32 super-weight residual linear & MoE expert stack
// Grid: (d_out, n_pairs, 1), threadgroup: (32, 1, 1)
kernel void kernel_sparse_csr_mm(
        constant ggml_metal_kargs_sparse_csr & args,
        device const int32_t * row_ptr,
        device const int32_t * col_idx,
        device const char    * val_buf,
        device const char    * x_buf,
        device const char    * ids_buf,
        device       char    * dst_buf,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    const int r    = int(tgpig.x) * 256 + int(tiitg);
    const int pair = int(tgpig.y);
    if (r >= args.d_out || pair >= args.n_pairs) {
        return;
    }

    int e = 0;
    device const float * x_col   = nullptr;
    device       float * dst_row = nullptr;

    if (args.is_id != 0) {
        const int s = pair % args.n_used;
        const int t = pair / args.n_used;
        dst_row = (device float *)(dst_buf + uint64_t(s) * args.nb_d1 + uint64_t(t) * args.nb_d2);
        e = *(device const int32_t *)(ids_buf + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);
        if (e < 0 || e >= args.n_expert) {
            if (args.accum_dst == 0) {
                dst_row[r] = 0.0f;
            }
            return;
        }
        const int ix1 = s % args.n_x;
        x_col = (device const float *)(x_buf + uint64_t(ix1) * args.nb_x1 + uint64_t(t) * args.nb_x2);
    } else {
        dst_row = (device float *)(dst_buf + uint64_t(pair) * args.nb_d1);
        x_col   = (device const float *)(x_buf + uint64_t(pair) * args.nb_x1);
    }

    const int gr = (args.is_id != 0) ? (e * args.d_out + r) : r;
    const int p0 = row_ptr[gr];
    const int p1 = row_ptr[gr + 1];

    float acc = 0.0f;
    if (args.val_is_f16 != 0) {
        device const half * val_f16 = (device const half *) val_buf;
        for (int p = p0; p < p1; ++p) {
            acc = fma(float(val_f16[p]), x_col[col_idx[p]], acc);
        }
    } else {
        device const float * val_f32 = (device const float *) val_buf;
        for (int p = p0; p < p1; ++p) {
            acc = fma(val_f32[p], x_col[col_idx[p]], acc);
        }
    }

    if (args.accum_dst != 0) {
        if (p1 > p0) {
            dst_row[r] += acc;
        }
    } else {
        dst_row[r] = acc;
    }
}


// Super-Expert routing: maps routed expert ids to se_slot_ids (mode=0, I32) or se_mask (mode=1, F32)
kernel void kernel_super_expert_route(
        constant ggml_metal_kargs_super_expert_route & args,
        device const char    * ids_buf,
        device const int32_t * se_ids,
        device       char    * dst_buf,
        uint gid [[thread_position_in_grid]]) {
    const int total = args.n_used * args.n_tok;
    const int idx   = int(gid);
    if (idx >= total) {
        return;
    }
    const int s = idx % args.n_used;
    const int t = idx / args.n_used;
    const int32_t e = *(device const int32_t *)(ids_buf + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);

    int32_t match = -1;
    for (int k = 0; k < args.n_se; ++k) {
        if (se_ids[k] == e) {
            match = k;
            break;
        }
    }

    if (args.mode == 0) {
        *(device int32_t *)(dst_buf + uint64_t(s) * args.nb_d0 + uint64_t(t) * args.nb_d1) = match;
    } else {
        *(device float *)(dst_buf + uint64_t(s) * args.nb_d1 + uint64_t(t) * args.nb_d2) = (match >= 0) ? 1.0f : 0.0f;
    }
}

// Fused Super-Expert blend: replaces SUPER_EXPERT_ROUTE(mask) + MUL + SCALE(-1,1) + MUL + ADD
kernel void kernel_super_expert_blend_f32(
        constant ggml_metal_kargs_super_expert_blend & args,
        device const char    * ids_buf,
        device const int32_t * se_ids,
        device const char    * y_low_buf,
        device const char    * y_se_buf,
        device       char    * dst_buf,
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint3 tpitg [[thread_position_in_threadgroup]],
        uint3 ntptg [[threads_per_threadgroup]]) {
    const int pair = int(tgpig.y);
    if (pair >= args.n_pairs) {
        return;
    }
    const int s = pair % args.n_used;
    const int t = pair / args.n_used;
    const int32_t e = *(device const int32_t *)(ids_buf + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);

    bool hit = false;
    for (int k = 0; k < args.n_se; ++k) {
        if (se_ids[k] == e) {
            hit = true;
            break;
        }
    }

    device const float * src_row = hit
        ? (device const float *)(y_se_buf  + uint64_t(s) * args.nb_s1 + uint64_t(t) * args.nb_s2)
        : (device const float *)(y_low_buf + uint64_t(s) * args.nb_l1 + uint64_t(t) * args.nb_l2);
    device float * dst_row = (device float *)(dst_buf + uint64_t(s) * args.nb_d1 + uint64_t(t) * args.nb_d2);

    const int idx4 = (int(tgpig.x) * int(ntptg.x) + int(tpitg.x)) * 4;
    if (idx4 + 3 < args.d_out) {
        if (((uint64_t(src_row) & 15u) == 0u) && ((uint64_t(dst_row) & 15u) == 0u)) {
            *(device float4 *)(dst_row + idx4) = *(device const float4 *)(src_row + idx4);
        } else {
            dst_row[idx4 + 0] = src_row[idx4 + 0];
            dst_row[idx4 + 1] = src_row[idx4 + 1];
            dst_row[idx4 + 2] = src_row[idx4 + 2];
            dst_row[idx4 + 3] = src_row[idx4 + 3];
        }
    } else {
        for (int r = idx4; r < args.d_out; ++r) {
            dst_row[r] = src_row[r];
        }
    }
}

// Shared SVDQuant FP16 L2 projection pass: z[pair][j] = dot(l2[e, j], x[pair])
// Grid: (rank, n_pairs, 1), threadgroup: (32, 1, 1)
kernel void kernel_svdquant_l2(
        constant ggml_metal_kargs_svdquant_l2 & args,
        device const char  * l2_buf,
        device const char  * x_buf,
        device const char  * ids_buf,
        device       float * z_buf,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const int j    = int(tgpig.x);
    const int pair = int(tgpig.y);
    if (j >= args.rank || pair >= args.n_pairs) {
        return;
    }

    int e = 0;
    device const float * x_col = nullptr;
    if (args.is_id != 0) {
        const int s = pair % args.n_used;
        const int t = pair / args.n_used;
        e = *(device const int32_t *)(ids_buf + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);
        if (e < 0 || e >= args.n_expert) {
            if (tiisg == 0) {
                z_buf[pair * args.rank + j] = 0.0f;
            }
            return;
        }
        const int ix1 = s % args.n_x;
        x_col = (device const float *)(x_buf + uint64_t(ix1) * args.nb_x1 + uint64_t(t) * args.nb_x2);
    } else {
        x_col = (device const float *)(x_buf + uint64_t(pair) * args.nb_x1);
    }

    device const half * l2_row = (device const half *)(l2_buf + uint64_t(e) * args.nb_l22 + uint64_t(j) * args.nb_l21);
    float acc = 0.0f;
    for (int k = int(tiisg); k < args.d_in; k += 32) {
        acc += x_col[k] * float(l2_row[k]);
    }
    const float tot = simd_sum(acc);
    if (tiisg == 0) {
        z_buf[pair * args.rank + j] = tot;
    }
}

// NestQuant 8D Gosset E8 Nested Lattice (E8 / q*E8) Voronoi decode + optional fused SVDQuant L1 epilogue
static inline int nqf_mtl_floor_div_pos(int a, int d) {
    const int q = a / d;
    const int r = a - q * d;
    return q - (r < 0 ? 1 : 0);
}

static inline int nqf_mtl_d8_closest_int_scaled(
        const thread int y_num[8],
        int q,
        thread int f_out[8]) {
    const int D = 2 * q;
    int err[8];
    int sum_f = 0;
    for (int i = 0; i < 8; ++i) {
        const int fi = nqf_mtl_floor_div_pos(y_num[i] + q, D);
        f_out[i] = fi;
        err[i]   = y_num[i] - D * fi;
        sum_f   += fi;
    }
    if ((sum_f & 1) != 0) {
        int best_k   = 0;
        int best_abs = -1;
        for (int i = 0; i < 8; ++i) {
            const int ae = err[i] < 0 ? -err[i] : err[i];
            if (ae > best_abs) {
                best_abs = ae;
                best_k   = i;
            }
        }
        f_out[best_k] += (err[best_k] >= 0 ? 1 : -1);
    }
    int dist2 = 0;
    for (int i = 0; i < 8; ++i) {
        const int e = y_num[i] - D * f_out[i];
        dist2 += e * e;
    }
    return dist2;
}

static inline void nqf_mtl_e8_voronoi_decode(const thread uchar u[8], int q, thread float p[8]) {
    const int h = int(u[7]);
    int y_2q[8];
    y_2q[0] = 4 * int(u[0]) - 2 * int(u[1]) + h;
    y_2q[1] = 2 * int(u[1]) - 2 * int(u[2]) + h;
    y_2q[2] = 2 * int(u[2]) - 2 * int(u[3]) + h;
    y_2q[3] = 2 * int(u[3]) - 2 * int(u[4]) + h;
    y_2q[4] = 2 * int(u[4]) - 2 * int(u[5]) + h;
    y_2q[5] = 2 * int(u[5]) - 2 * int(u[6]) + h;
    y_2q[6] = 2 * int(u[6])                 + h;
    y_2q[7] =                                 h;

    int f0[8];
    const int d0 = nqf_mtl_d8_closest_int_scaled(y_2q, q, f0);

    int y_half[8];
    for (int i = 0; i < 8; ++i) {
        y_half[i] = y_2q[i] - q;
    }
    int g1[8];
    const int d1 = nqf_mtl_d8_closest_int_scaled(y_half, q, g1);

    if (d0 <= d1) {
        for (int i = 0; i < 8; ++i) {
            p[i] = 0.5f * float(y_2q[i] - q * (2 * f0[i]));
        }
    } else {
        for (int i = 0; i < 8; ++i) {
            p[i] = 0.5f * float(y_2q[i] - q * (2 * g1[i] + 1));
        }
    }
}

// Precomputed 8D Gosset E8 q=2 Voronoi LUT (1024B: 8 x 4-bit bias-4 nibbles = 2*p[i] + 4)
constant uint k_e8_q2_lut[256] = {
    0x44444444u, 0x44444440u, 0x44444426u, 0x44444422u, 0x44444264u, 0x44444224u, 0x44444246u, 0x44444242u,
    0x44442644u, 0x44442244u, 0x44442222u, 0x44442226u, 0x44442464u, 0x44442424u, 0x44442446u, 0x44442442u,
    0x44426444u, 0x44422444u, 0x44422422u, 0x44422426u, 0x44422224u, 0x44422264u, 0x44422242u, 0x44422246u,
    0x44424644u, 0x44424244u, 0x44424222u, 0x44424226u, 0x44424464u, 0x44424424u, 0x44424446u, 0x44424442u,
    0x44264444u, 0x44224444u, 0x44224422u, 0x44224426u, 0x44224224u, 0x44224264u, 0x44224242u, 0x44224246u,
    0x44222244u, 0x44222644u, 0x26444444u, 0x22444444u, 0x44222424u, 0x44222464u, 0x44222442u, 0x44222446u,
    0x44246444u, 0x44242444u, 0x44242422u, 0x44242426u, 0x44242224u, 0x44242264u, 0x44242242u, 0x44242246u,
    0x44244644u, 0x44244244u, 0x44244222u, 0x44244226u, 0x44244464u, 0x44244424u, 0x44244446u, 0x44244442u,
    0x42644444u, 0x42244444u, 0x42244422u, 0x42244426u, 0x42244224u, 0x42244264u, 0x42244242u, 0x42244246u,
    0x42242244u, 0x42242644u, 0x24464444u, 0x24424444u, 0x42242424u, 0x42242464u, 0x42242442u, 0x42242446u,
    0x42222444u, 0x42226444u, 0x24444644u, 0x24444244u, 0x24444446u, 0x24444442u, 0x24444464u, 0x24444424u,
    0x42224244u, 0x42224644u, 0x24446444u, 0x24442444u, 0x42224424u, 0x42224464u, 0x42224442u, 0x42224446u,
    0x42464444u, 0x42424444u, 0x42424422u, 0x42424426u, 0x42424224u, 0x42424264u, 0x42424242u, 0x42424246u,
    0x42422244u, 0x42422644u, 0x24644444u, 0x24244444u, 0x42422424u, 0x42422464u, 0x42422442u, 0x42422446u,
    0x42446444u, 0x42442444u, 0x42442422u, 0x42442426u, 0x42442224u, 0x42442264u, 0x42442242u, 0x42442246u,
    0x42444644u, 0x42444244u, 0x42444222u, 0x42444226u, 0x42444464u, 0x42444424u, 0x42444446u, 0x42444442u,
    0x55555555u, 0x55555551u, 0x55555537u, 0x55555533u, 0x55555331u, 0x55555335u, 0x55555357u, 0x55555353u,
    0x55553351u, 0x55553355u, 0x55553333u, 0x55553337u, 0x55553531u, 0x55553535u, 0x55553557u, 0x55553553u,
    0x55533551u, 0x55533555u, 0x55533533u, 0x55533537u, 0x55533335u, 0x55533331u, 0x55533353u, 0x55533357u,
    0x55535351u, 0x55535355u, 0x55535333u, 0x55535337u, 0x55535531u, 0x55535535u, 0x55535557u, 0x55535553u,
    0x55335551u, 0x55335555u, 0x55335533u, 0x55335537u, 0x55335335u, 0x55335331u, 0x55335353u, 0x55335357u,
    0x55333355u, 0x55333351u, 0x55333337u, 0x55333333u, 0x55333535u, 0x55333531u, 0x55333553u, 0x55333557u,
    0x55353551u, 0x55353555u, 0x55353533u, 0x55353537u, 0x55353335u, 0x55353331u, 0x55353353u, 0x55353357u,
    0x55355351u, 0x55355355u, 0x55355333u, 0x55355337u, 0x55355531u, 0x55355535u, 0x55355557u, 0x55355553u,
    0x53355551u, 0x53355555u, 0x53355533u, 0x53355537u, 0x53355335u, 0x53355331u, 0x53355353u, 0x53355357u,
    0x53353355u, 0x53353351u, 0x53353337u, 0x53353333u, 0x53353535u, 0x53353531u, 0x53353553u, 0x53353557u,
    0x53333555u, 0x53333551u, 0x53333537u, 0x53333533u, 0x53333331u, 0x53333335u, 0x53333357u, 0x53333353u,
    0x53335355u, 0x53335351u, 0x53335337u, 0x53335333u, 0x53335535u, 0x53335531u, 0x53335553u, 0x53335557u,
    0x53535551u, 0x53535555u, 0x53535533u, 0x53535537u, 0x53535335u, 0x53535331u, 0x53535353u, 0x53535357u,
    0x53533355u, 0x53533351u, 0x53533337u, 0x53533333u, 0x53533535u, 0x53533531u, 0x53533553u, 0x53533557u,
    0x53553551u, 0x53553555u, 0x53553533u, 0x53553537u, 0x53553335u, 0x53553331u, 0x53553353u, 0x53553357u,
    0x53555351u, 0x53555355u, 0x53555333u, 0x53555337u, 0x53555531u, 0x53555535u, 0x53555557u, 0x53555553u,
};

static inline float e8_q2_dot8_lut(uchar code, float4 x0, float4 x1) {
    const uint w = k_e8_q2_lut[code];
    const float4 p0 = float4(
        float(int((w >>  0u) & 0xFu) - 4),
        float(int((w >>  4u) & 0xFu) - 4),
        float(int((w >>  8u) & 0xFu) - 4),
        float(int((w >> 12u) & 0xFu) - 4));
    const float4 p1 = float4(
        float(int((w >> 16u) & 0xFu) - 4),
        float(int((w >> 20u) & 0xFu) - 4),
        float(int((w >> 24u) & 0xFu) - 4),
        float(int((w >> 28u) & 0xFu) - 4));
    return 0.5f * (dot(x0, p0) + dot(x1, p1));
}

// NestQuant E8 decode/MoE (v2: NSG=4, NR0=4 -> 16 rows/TG, constant LUT for q=2, float4 x loads)
// Grid: ((d_out + 15) / 16, n_pairs, 1), threadgroup: (32, 4, 1)
kernel void kernel_nestquant_e8_mm(
        constant ggml_metal_kargs_nestquant_e8 & args,
        device const char  * codes_buf,
        device const char  * scales_buf,
        device const char  * x_buf,
        device const char  * ids_buf,
        device const char  * l1_buf,
        device const float * z_buf,
        device       char  * dst_buf,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int r0   = (int(tgpig.x) * 4 + int(sgitg)) * 4;
    const int pair = int(tgpig.y);
    if (r0 >= args.d_out || pair >= args.n_pairs) {
        return;
    }
    const int nr = min(4, args.d_out - r0);

    int e = 0;
    device const float * x_col   = nullptr;
    device       float * dst_row = nullptr;

    if (args.is_id != 0) {
        const int s = pair % args.n_used;
        const int t = pair / args.n_used;
        dst_row = (device float *)(dst_buf + uint64_t(s) * args.nb_d1 + uint64_t(t) * args.nb_d2);
        e = *(device const int32_t *)(ids_buf + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);
        if (e < 0 || e >= args.n_expert) {
            if (tiisg == 0) {
                for (int r = 0; r < nr; ++r) {
                    dst_row[r0 + r] = 0.0f;
                }
            }
            return;
        }
        const int ix1 = s % args.n_x;
        x_col = (device const float *)(x_buf + uint64_t(ix1) * args.nb_x1 + uint64_t(t) * args.nb_x2);
    } else {
        dst_row = (device float *)(dst_buf + uint64_t(pair) * args.nb_d1);
        x_col   = (device const float *)(x_buf + uint64_t(pair) * args.nb_x1);
    }

    device const char * c_base = codes_buf  + uint64_t(e) * args.nb_c2 + uint64_t(r0) * args.nb_c1;
    device const char * s_base = scales_buf + uint64_t(e) * args.nb_s2 + uint64_t(r0) * args.nb_s1;

    const int n_blks8   = args.d_in / 8;
    const int grp_blks8 = args.group_size / 8;
    device const float4 * x4 = (device const float4 *) x_col;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (args.q == 2) {
        for (int blk = int(tiisg); blk < n_blks8; blk += 32) {
            const int g = blk / grp_blks8;
            const float4 xv0 = x4[blk * 2 + 0];
            const float4 xv1 = x4[blk * 2 + 1];
            for (int r = 0; r < nr; ++r) {
                const uchar code = ((device const uchar *)(c_base + uint64_t(r) * args.nb_c1))[blk];
                const float sc   = float(((device const half *)(s_base + uint64_t(r) * args.nb_s1))[g]);
                acc[r] += sc * e8_q2_dot8_lut(code, xv0, xv1);
            }
        }
    } else {
        for (int blk = int(tiisg); blk < n_blks8; blk += 32) {
            const int g = blk / grp_blks8;
            const float4 xv0 = x4[blk * 2 + 0];
            const float4 xv1 = x4[blk * 2 + 1];
            for (int r = 0; r < nr; ++r) {
                const float sc = float(((device const half *)(s_base + uint64_t(r) * args.nb_s1))[g]);
                device const char * c_row = c_base + uint64_t(r) * args.nb_c1;
                uchar u[8];
                if (args.q == 3) {
                    uint v = uint(((device const ushort *) c_row)[blk]);
                    for (int i = 0; i < 8; ++i) {
                        uint q3 = v / 3u;
                        u[i] = uchar(v - q3 * 3u);
                        v = q3;
                    }
                } else {
                    const uint code = uint(((device const ushort *) c_row)[blk]);
                    for (int i = 0; i < 8; ++i) {
                        u[i] = uchar((code >> uint(2 * i)) & 3u);
                    }
                }
                float p[8];
                nqf_mtl_e8_voronoi_decode(u, args.q, p);
                const float dot8 = xv0[0]*p[0] + xv0[1]*p[1] + xv0[2]*p[2] + xv0[3]*p[3]
                                 + xv1[0]*p[4] + xv1[1]*p[5] + xv1[2]*p[6] + xv1[3]*p[7];
                acc[r] += sc * dot8;
            }
        }
    }

    if (args.rank > 0) {
        device const char  * l1_base = l1_buf + uint64_t(e) * args.nb_l12 + uint64_t(r0) * args.nb_l11;
        device const float * z_pair  = z_buf + pair * args.rank;
        for (int j = int(tiisg); j < args.rank; j += 32) {
            const float zj = z_pair[j];
            for (int r = 0; r < nr; ++r) {
                acc[r] += zj * float(((device const half *)(l1_base + uint64_t(r) * args.nb_l11))[j]);
            }
        }
    }

    for (int r = 0; r < nr; ++r) {
        const float tot = simd_sum(acc[r]);
        if (tiisg == 0) {
            dst_row[r0 + r] = tot;
        }
    }
}

#ifdef GGML_METAL_HAS_TENSOR
// NestQuant E8 q=2 Metal 4 NAX prefill (BM=64, BN=64, BK=32 = 4 E8 blocks/row, 4 independent execution_simdgroup)
kernel void kernel_nestquant_e8_mm_nax(
        constant ggml_metal_kargs_nestquant_e8 & args,
        device const char  * codes_buf,
        device const char  * scales_buf,
        device const char  * x_buf,
        device const char  * l1_buf,
        device const float * z_buf,
        device       char  * dst_buf,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int SM = 32;
    constexpr int SN = 32;

    threadgroup half  * sa = (threadgroup half  *)(shmem);
    threadgroup half  * sb = (threadgroup half  *)(shmem + BM * BK * sizeof(half));
    threadgroup float * sc = (threadgroup float *)(shmem);

    const int r0  = int(tgpig.y) * BM;
    const int r1  = int(tgpig.x) * BN;
    const int nr0 = min(BM, args.d_out - r0);
    const int nr1 = min(BN, args.n_pairs - r1);
    if (nr0 <= 0 || nr1 <= 0) {
        return;
    }

    const short sg_m = sgitg & 1;
    const short sg_n = sgitg >> 1;

    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa + sg_m * SM * BK, dextents<int32_t, 2>(BK, SM));
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb + sg_n * SN * BK, dextents<int32_t, 2>(BK, SN));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(SN, SM, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();

    const short row_a  = tiitg >> 1; // 0..63
    const short half_k = tiitg & 1;  // 0 or 1 (2 E8 blocks = 16 weights)
    const int   lr0    = min(int(row_a), nr0 - 1);
    device const uchar * c_row = (device const uchar *)(codes_buf  + uint64_t(r0 + lr0) * args.nb_c1);
    device const half  * s_row = (device const half  *)(scales_buf + uint64_t(r0 + lr0) * args.nb_s1);

    const short ib0  = tiitg & 3;
    const short rb0  = tiitg >> 2;
    const short lrb0 = min(int(rb0),      nr1 - 1);
    const short lrb1 = min(int(rb0 + 32), nr1 - 1);

    const int grp_blks8 = args.group_size / 8;
    const int n_blks8   = args.d_in / 8;

    for (int blk0 = 0; blk0 < n_blks8; blk0 += 4) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Decode 2 E8 q=2 blocks -> 16 halfs in sa
        {
            const int b0 = blk0 + half_k * 2;
            const half sc0 = half(0.5h) * s_row[b0 / grp_blks8];
            const uint w0  = k_e8_q2_lut[c_row[b0 + 0]];
            const uint w1  = k_e8_q2_lut[c_row[b0 + 1]];
            threadgroup half4 * d4 = (threadgroup half4 *)(sa + row_a * BK + half_k * 16);
            d4[0] = sc0 * half4(half(int((w0>> 0u)&0xFu)-4), half(int((w0>> 4u)&0xFu)-4), half(int((w0>> 8u)&0xFu)-4), half(int((w0>>12u)&0xFu)-4));
            d4[1] = sc0 * half4(half(int((w0>>16u)&0xFu)-4), half(int((w0>>20u)&0xFu)-4), half(int((w0>>24u)&0xFu)-4), half(int((w0>>28u)&0xFu)-4));
            d4[2] = sc0 * half4(half(int((w1>> 0u)&0xFu)-4), half(int((w1>> 4u)&0xFu)-4), half(int((w1>> 8u)&0xFu)-4), half(int((w1>>12u)&0xFu)-4));
            d4[3] = sc0 * half4(half(int((w1>>16u)&0xFu)-4), half(int((w1>>20u)&0xFu)-4), half(int((w1>>24u)&0xFu)-4), half(int((w1>>28u)&0xFu)-4));
        }

        {
            const int ki = blk0 * 8 + 8 * ib0;
            device const float4 * x0 = (device const float4 *)(x_buf + uint64_t(r1 + lrb0) * args.nb_x1) + (ki >> 2);
            device const float4 * x1 = (device const float4 *)(x_buf + uint64_t(r1 + lrb1) * args.nb_x1) + (ki >> 2);
            threadgroup half4 * d0 = (threadgroup half4 *)(sb + rb0 * BK + 8 * ib0);
            threadgroup half4 * d1 = (threadgroup half4 *)(sb + (rb0 + 32) * BK + 8 * ib0);
            d0[0] = half4(x0[0]); d0[1] = half4(x0[1]);
            d1[0] = half4(x1[0]); d1[1] = half4(x1[1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(0, 0);
        auto sB = tB.slice(0, 0);
        mm.run(sB, sA, cT);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * sc_sg = sc + sgitg * (SM * SN);
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_sg, dextents<int32_t, 2>(SM, SN));
    cT.store(tC);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const int sr0  = r0 + sg_m * SM;
    const int sr1  = r1 + sg_n * SN;
    const int snr0 = min(SM, args.d_out - sr0);
    const int snr1 = min(SN, args.n_pairs - sr1);
    if (snr0 > 0 && snr1 > 0 && tiisg < snr0) {
        const int ri = sr0 + int(tiisg);
        device const half * l1_row = (args.rank > 0) ? (device const half *)(l1_buf + uint64_t(ri) * args.nb_l11) : nullptr;
        for (int t = 0; t < snr1; ++t) {
            float val = sc_sg[t * SM + int(tiisg)];
            if (args.rank > 0) {
                device const float * zp = z_buf + (sr1 + t) * args.rank;
                for (int j = 0; j < args.rank; ++j) {
                    val += zp[j] * float(l1_row[j]);
                }
            }
            device float * dst_row = (device float *)(dst_buf + uint64_t(sr1 + t) * args.nb_d1);
            dst_row[ri] = val;
        }
    }
}
#endif

// FLUTE pre-expanded LUT (2/4-bit) decode/MoE (v2: NSG=4, NR0=4 -> 16 rows/TG, threadgroup SRAM LUT, float4 x loads)
// Grid: ((d_out + 15) / 16, n_pairs, 1), threadgroup: (32, 4, 1), smem: 4096B
kernel void kernel_flute_lut_mm(
        constant ggml_metal_kargs_flute_lut & args,
        device const char  * packed_buf,
        device const char  * scales_buf,
        device const float * vec_lut,
        device const char  * x_buf,
        device const char  * ids_buf,
        device const char  * l1_buf,
        device const float * z_buf,
        device       char  * dst_buf,
        threadgroup  float * s_lut [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    // Cooperatively load LUT into threadgroup SRAM (1024 floats = 4 KB for 2-bit, 512 floats = 2 KB for 4-bit)
    const int lut_elems = (args.bits == 2) ? 1024 : 512;
    for (int i = int(tiitg); i < lut_elems; i += 128) {
        s_lut[i] = vec_lut[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int r0   = (int(tgpig.x) * 4 + int(sgitg)) * 4;
    const int pair = int(tgpig.y);
    if (r0 >= args.d_out || pair >= args.n_pairs) {
        return;
    }
    const int nr = min(4, args.d_out - r0);

    int e = 0;
    device const float * x_col   = nullptr;
    device       float * dst_row = nullptr;

    if (args.is_id != 0) {
        const int s = pair % args.n_used;
        const int t = pair / args.n_used;
        dst_row = (device float *)(dst_buf + uint64_t(s) * args.nb_d1 + uint64_t(t) * args.nb_d2);
        e = *(device const int32_t *)(ids_buf + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);
        if (e < 0 || e >= args.n_expert) {
            if (tiisg == 0) {
                for (int r = 0; r < nr; ++r) {
                    dst_row[r0 + r] = 0.0f;
                }
            }
            return;
        }
        const int ix1 = s % args.n_x;
        x_col = (device const float *)(x_buf + uint64_t(ix1) * args.nb_x1 + uint64_t(t) * args.nb_x2);
    } else {
        dst_row = (device float *)(dst_buf + uint64_t(pair) * args.nb_d1);
        x_col   = (device const float *)(x_buf + uint64_t(pair) * args.nb_x1);
    }

    device const char * w_base = packed_buf + uint64_t(e) * args.nb_p2 + uint64_t(r0) * args.nb_p1;
    device const char * s_base = scales_buf + uint64_t(e) * args.nb_s2 + uint64_t(r0) * args.nb_s1;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (args.bits == 2) {
        const int row_bytes = args.d_in / 4;
        const int grp_bytes = args.group_size / 4;
        device const float4 * x4 = (device const float4 *) x_col;
        threadgroup const float4 * lut4 = (threadgroup const float4 *) s_lut;
        for (int bi = int(tiisg); bi < row_bytes; bi += 32) {
            const int g = bi / grp_bytes;
            const float4 xv = x4[bi];
            for (int r = 0; r < nr; ++r) {
                const float sc = float(((device const half *)(s_base + uint64_t(r) * args.nb_s1))[g]);
                const uint code = uint(((device const uchar *)(w_base + uint64_t(r) * args.nb_p1))[bi]);
                acc[r] += sc * dot(xv, lut4[code]);
            }
        }
    } else {
        const int grp_bytes = args.group_size / 2;
        const int n_groups  = args.d_in / args.group_size;
        threadgroup const float2 * lut2 = (threadgroup const float2 *) s_lut;
        const bool fast_u32 = ((grp_bytes & 3) == 0) &&
                              ((uint64_t(w_base) & 3u) == 0u) && ((args.nb_p1 & 3u) == 0u) &&
                              ((uint64_t(x_col) & 15u) == 0u);
        if (fast_u32) {
            const int grp_words = grp_bytes >> 2;
            device const float4 * x4 = (device const float4 *) x_col;
            device const uint * p_rows[4];
            device const half * s_rows[4];
            FOR_UNROLL (int r = 0; r < 4; ++r) {
                const int rr = min(r, nr - 1);
                p_rows[r] = (device const uint *)(w_base + uint64_t(rr) * args.nb_p1);
                s_rows[r] = (device const half *)(s_base + uint64_t(rr) * args.nb_s1);
            }
            if (grp_words == 16) {
                // group_size == 128: process 2 groups per iteration across all 32 lanes (128B coalesced loads)
                const int g_off_lane = int(tiisg) >> 4;
                const int wi         = int(tiisg) & 15;
                for (int g0 = 0; g0 < n_groups; g0 += 2) {
                    const int g = g0 + g_off_lane;
                    if (g < n_groups) {
                        const int w_idx = g * 16 + wi;
                        const float4 x_lo = x4[w_idx * 2 + 0];
                        const float4 x_hi = x4[w_idx * 2 + 1];
                        FOR_UNROLL (int r = 0; r < 4; ++r) {
                            const float sc = float(s_rows[r][g]);
                            const uint  wd = p_rows[r][w_idx];
                            const float4 lv_lo = float4(lut2[ wd        & 0xFFu], lut2[(wd >>  8) & 0xFFu]);
                            const float4 lv_hi = float4(lut2[(wd >> 16) & 0xFFu], lut2[ wd >> 24         ]);
                            acc[r] = fma(sc, dot(x_lo, lv_lo) + dot(x_hi, lv_hi), acc[r]);
                        }
                    }
                }
            } else if (grp_words == 8) {
                // group_size == 64: process 4 groups per iteration across all 32 lanes (128B coalesced loads)
                const int g_off_lane = int(tiisg) >> 3;
                const int wi         = int(tiisg) & 7;
                for (int g0 = 0; g0 < n_groups; g0 += 4) {
                    const int g = g0 + g_off_lane;
                    if (g < n_groups) {
                        const int w_idx = g * 8 + wi;
                        const float4 x_lo = x4[w_idx * 2 + 0];
                        const float4 x_hi = x4[w_idx * 2 + 1];
                        FOR_UNROLL (int r = 0; r < 4; ++r) {
                            const float sc = float(s_rows[r][g]);
                            const uint  wd = p_rows[r][w_idx];
                            const float4 lv_lo = float4(lut2[ wd        & 0xFFu], lut2[(wd >>  8) & 0xFFu]);
                            const float4 lv_hi = float4(lut2[(wd >> 16) & 0xFFu], lut2[ wd >> 24         ]);
                            acc[r] = fma(sc, dot(x_lo, lv_lo) + dot(x_hi, lv_hi), acc[r]);
                        }
                    }
                }
            } else {
                for (int g = 0; g < n_groups; ++g) {
                    const int g_word_base = g * grp_words;
                    float gsum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                    for (int wi = int(tiisg); wi < grp_words; wi += 32) {
                        const int w_idx = g_word_base + wi;
                        const float4 x_lo = x4[w_idx * 2 + 0];
                        const float4 x_hi = x4[w_idx * 2 + 1];
                        FOR_UNROLL (int r = 0; r < 4; ++r) {
                            const uint wd = p_rows[r][w_idx];
                            const float4 lv_lo = float4(lut2[ wd        & 0xFFu], lut2[(wd >>  8) & 0xFFu]);
                            const float4 lv_hi = float4(lut2[(wd >> 16) & 0xFFu], lut2[ wd >> 24         ]);
                            gsum[r] += dot(x_lo, lv_lo) + dot(x_hi, lv_hi);
                        }
                    }
                    FOR_UNROLL (int r = 0; r < 4; ++r) {
                        acc[r] = fma(float(s_rows[r][g]), gsum[r], acc[r]);
                    }
                }
            }
        } else {
            device const float2 * x2 = (device const float2 *) x_col;
            for (int g = 0; g < n_groups; ++g) {
                const int g_byte_base = g * grp_bytes;
                float gsum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                for (int bi = int(tiisg); bi < grp_bytes; bi += 32) {
                    const int b = g_byte_base + bi;
                    const float2 xv = x2[b];
                    for (int r = 0; r < nr; ++r) {
                        const uint code = uint(((device const uchar *)(w_base + uint64_t(r) * args.nb_p1))[b]);
                        gsum[r] += dot(xv, lut2[code]);
                    }
                }
                for (int r = 0; r < nr; ++r) {
                    const float sc = float(((device const half *)(s_base + uint64_t(r) * args.nb_s1))[g]);
                    acc[r] = fma(sc, gsum[r], acc[r]);
                }
            }
        }
    }

    if (args.rank > 0) {
        device const char  * l1_base = l1_buf + uint64_t(e) * args.nb_l12 + uint64_t(r0) * args.nb_l11;
        device const float * z_pair  = z_buf + pair * args.rank;
        for (int j = int(tiisg); j < args.rank; j += 32) {
            const float zj = z_pair[j];
            for (int r = 0; r < nr; ++r) {
                acc[r] += zj * float(((device const half *)(l1_base + uint64_t(r) * args.nb_l11))[j]);
            }
        }
    }

    for (int r = 0; r < nr; ++r) {
        const float tot = simd_sum(acc[r]);
        if (tiisg == 0) {
            dst_row[r0 + r] = tot;
        }
    }
}

#ifdef GGML_METAL_HAS_TENSOR
// FLUTE 2/4-bit LUT Metal 4 NAX prefill (BM=64, BN=64, BK=32, SRAM LUT + 4 independent execution_simdgroup)
// smem = 20480B (sa/sb/sc in [0..16384), s_lut in [16384..20480))
kernel void kernel_flute_lut_mm_nax(
        constant ggml_metal_kargs_flute_lut & args,
        device const char  * packed_buf,
        device const char  * scales_buf,
        device const float * vec_lut,
        device const char  * x_buf,
        device const char  * l1_buf,
        device const float * z_buf,
        device       char  * dst_buf,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int SM = 32;
    constexpr int SN = 32;

    threadgroup half  * sa    = (threadgroup half  *)(shmem);
    threadgroup half  * sb    = (threadgroup half  *)(shmem + BM * BK * sizeof(half));
    threadgroup float * sc    = (threadgroup float *)(shmem);
    threadgroup float * s_lut = (threadgroup float *)(shmem + 16384);

    const int lut_elems = (args.bits == 2) ? 1024 : 512;
    for (int i = int(tiitg); i < lut_elems; i += 128) {
        s_lut[i] = vec_lut[i];
    }

    const int r0  = int(tgpig.y) * BM;
    const int r1  = int(tgpig.x) * BN;
    const int nr0 = min(BM, args.d_out - r0);
    const int nr1 = min(BN, args.n_pairs - r1);
    if (nr0 <= 0 || nr1 <= 0) {
        return;
    }

    const short sg_m = sgitg & 1;
    const short sg_n = sgitg >> 1;

    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa + sg_m * SM * BK, dextents<int32_t, 2>(BK, SM));
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb + sg_n * SN * BK, dextents<int32_t, 2>(BK, SN));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(SN, SM, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();

    const short row_a  = tiitg >> 1;
    const short half_k = tiitg & 1; // 16 weights per thread
    const int   lr0    = min(int(row_a), nr0 - 1);
    device const uchar * w_row = (device const uchar *)(packed_buf + uint64_t(r0 + lr0) * args.nb_p1);
    device const half  * s_row = (device const half  *)(scales_buf + uint64_t(r0 + lr0) * args.nb_s1);

    const short ib0  = tiitg & 3;
    const short rb0  = tiitg >> 2;
    const short lrb0 = min(int(rb0),      nr1 - 1);
    const short lrb1 = min(int(rb0 + 32), nr1 - 1);

    threadgroup const float4 * lut4 = (threadgroup const float4 *) s_lut;
    threadgroup const float2 * lut2 = (threadgroup const float2 *) s_lut;

    for (int k = 0; k < args.d_in; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const half sc_v = s_row[k / args.group_size];
            threadgroup half4 * d4 = (threadgroup half4 *)(sa + row_a * BK + half_k * 16);
            if (args.bits == 2) {
                const int b0 = (k >> 2) + half_k * 4;
                FOR_UNROLL (int c = 0; c < 4; ++c) {
                    d4[c] = sc_v * half4(lut4[w_row[b0 + c]]);
                }
            } else {
                const int b0 = (k >> 1) + half_k * 8;
                threadgroup half2 * d2 = (threadgroup half2 *) d4;
                FOR_UNROLL (int c = 0; c < 8; ++c) {
                    d2[c] = sc_v * half2(lut2[w_row[b0 + c]]);
                }
            }
        }

        {
            const int ki = k + 8 * ib0;
            device const float4 * x0 = (device const float4 *)(x_buf + uint64_t(r1 + lrb0) * args.nb_x1) + (ki >> 2);
            device const float4 * x1 = (device const float4 *)(x_buf + uint64_t(r1 + lrb1) * args.nb_x1) + (ki >> 2);
            threadgroup half4 * d0 = (threadgroup half4 *)(sb + rb0 * BK + 8 * ib0);
            threadgroup half4 * d1 = (threadgroup half4 *)(sb + (rb0 + 32) * BK + 8 * ib0);
            d0[0] = half4(x0[0]); d0[1] = half4(x0[1]);
            d1[0] = half4(x1[0]); d1[1] = half4(x1[1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(0, 0);
        auto sB = tB.slice(0, 0);
        mm.run(sB, sA, cT);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * sc_sg = sc + sgitg * (SM * SN);
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_sg, dextents<int32_t, 2>(SM, SN));
    cT.store(tC);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const int sr0  = r0 + sg_m * SM;
    const int sr1  = r1 + sg_n * SN;
    const int snr0 = min(SM, args.d_out - sr0);
    const int snr1 = min(SN, args.n_pairs - sr1);
    if (snr0 > 0 && snr1 > 0 && tiisg < snr0) {
        const int ri = sr0 + int(tiisg);
        device const half * l1_row = (args.rank > 0) ? (device const half *)(l1_buf + uint64_t(ri) * args.nb_l11) : nullptr;
        for (int t = 0; t < snr1; ++t) {
            float val = sc_sg[t * SM + int(tiisg)];
            if (args.rank > 0) {
                device const float * zp = z_buf + (sr1 + t) * args.rank;
                for (int j = 0; j < args.rank; ++j) {
                    val += zp[j] * float(l1_row[j]);
                }
            }
            device float * dst_row = (device float *)(dst_buf + uint64_t(sr1 + t) * args.nb_d1);
            dst_row[ri] = val;
        }
    }
}

static inline void flute_lut_nax_drain_tile(
        threadgroup const float * sc_sg,
        threadgroup const int   * s_buf_tile,
        int                       sr0,
        int                       snr0,
        int                       snr1,
        ushort                    tiisg,
        constant ggml_metal_kargs_flute_lut & args,
        device const char       * l1_exp,
        device const float      * z_buf,
        device       char       * dst_buf) {
    constexpr int SM = 32;
    if (snr0 <= 0 || snr1 <= 0 || int(tiisg) >= snr0) {
        return;
    }
    const int ri = sr0 + int(tiisg);
    device const half * l1_row = (args.rank > 0) ? (device const half *)(l1_exp + uint64_t(ri) * args.nb_l11) : nullptr;
    for (int t = 0; t < snr1; ++t) {
        const int pair = s_buf_tile[t];
        const int ps   = pair % args.n_used;
        const int pt   = pair / args.n_used;
        float val = sc_sg[t * SM + int(tiisg)];
        if (args.rank > 0) {
            device const float * zp = z_buf + pair * args.rank;
            for (int j = 0; j < args.rank; ++j) {
                val = fma(zp[j], float(l1_row[j]), val);
            }
        }
        device float * dst_row = (device float *)(dst_buf + uint64_t(ps) * args.nb_d1 + uint64_t(pt) * args.nb_d2);
        dst_row[ri] = val;
    }
}

// FLUTE 2/4-bit LUT MoE Metal 4 NAX tensor-core prefill kernel (BM=128, BN=64, BK=32).
// Compacts routed (slot, token) pairs per expert in parallel across 128 threads,
// skips cold experts with zero weight/LUT traffic, uses 4x1 half-NAX mode for small chunks (n_chunk <= 32)
// and 2x2 dual-tile mode for large chunks (n_chunk > 32), with fused SVDQuant L1 @ Z epilogue.
// smem = 18432B (sa/sb/sc in [0..16384), half s_lut in [16384..18432)) + 1320B static = 19752B <= 32 KiB.
kernel void kernel_flute_lut_id_nax(
        constant ggml_metal_kargs_flute_lut & args,
        device const char  * packed_buf,
        device const char  * scales_buf,
        device const float * vec_lut,
        device const char  * x_buf,
        device const char  * ids_buf,
        device const char  * l1_buf,
        device const float * z_buf,
        device       char  * dst_buf,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BLOCK_THREADS = 128;
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int SM = 32;
    constexpr int SN = 32;

    const int e   = int(tgpig.y);
    const int r0  = int(tgpig.x) * BM;
    const int nr0 = min(BM, args.d_out - r0);
    if (nr0 <= 0) {
        return;
    }

    threadgroup half  * sa    = (threadgroup half  *)(shmem);
    threadgroup half  * sb    = (threadgroup half  *)(shmem + BM * BK * sizeof(half));
    threadgroup float * sc    = (threadgroup float *)(shmem);
    threadgroup half  * s_lut = (threadgroup half  *)(shmem + 16384);

    threadgroup int s_sg_cnt[4];
    threadgroup int s_sg_off[4];
    threadgroup int s_buf[192];
    threadgroup int s_buf_cnt;
    threadgroup int s_inv_cnt;
    threadgroup int s_inv[128];

    if (tiitg == 0) {
        s_buf_cnt = 0;
    }
    bool lut_loaded = false;

    const int   lut_elems = (args.bits == 2) ? 1024 : 512;
    const short sg_m2     = sgitg & 1;
    const short sg_n2     = sgitg >> 1;

    device const char * p_exp  = packed_buf + uint64_t(e) * args.nb_p2;
    device const char * s_exp  = scales_buf + uint64_t(e) * args.nb_s2;
    device const char * l1_exp = (args.rank > 0) ? (l1_buf + uint64_t(e) * args.nb_l12) : nullptr;

    const int lr0 = min(int(tiitg), nr0 - 1);
    device const uchar * w_row = (device const uchar *)(p_exp + uint64_t(r0 + lr0) * args.nb_p1);
    device const half  * s_row = (device const half  *)(s_exp + uint64_t(r0 + lr0) * args.nb_s1);
    const bool p_u32_ok = ((uint64_t(w_row) & 3u) == 0u);

    threadgroup const half4 * lut4 = (threadgroup const half4 *) s_lut;
    threadgroup const half2 * lut2 = (threadgroup const half2 *) s_lut;

    // 4x1 mode (n_chunk <= 32): each simdgroup owns 32 rows x 32 tokens (zero idle simdgroups)
    auto tA_4x1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa + sgitg * SM * BK, dextents<int32_t, 2>(BK, SM));
    auto tB_4x1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb, dextents<int32_t, 2>(BK, SN));
    // 2x2 dual-tile mode (n_chunk > 32): each simdgroup owns 64 rows (2x32) x 32 tokens
    auto tA_2x2_0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa + (sg_m2 * 2 + 0) * SM * BK, dextents<int32_t, 2>(BK, SM));
    auto tA_2x2_1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa + (sg_m2 * 2 + 1) * SM * BK, dextents<int32_t, 2>(BK, SM));
    auto tB_2x2   = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb + sg_n2 * SN * BK, dextents<int32_t, 2>(BK, SN));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(SN, SM, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroup> mm0;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(SN, SM, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm;

    const short ib0 = tiitg & 3;
    const short rb0 = tiitg >> 2;

    for (int p0 = 0; p0 < args.n_pairs; p0 += BLOCK_THREADS) {
        const int p = p0 + int(tiitg);
        bool hit = false;
        bool inv = false;
        if (p < args.n_pairs) {
            const int s = p % args.n_used;
            const int t = p / args.n_used;
            const int32_t eid = *(device const int32_t *)(ids_buf + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);
            hit = (eid == e);
            inv = (e == 0) && (eid < 0 || eid >= args.n_expert);
        }

        const uint sg_rank = simd_prefix_exclusive_sum(uint(hit));
        const uint sg_tot  = simd_sum(uint(hit));
        if (tiisg == 0) {
            s_sg_cnt[sgitg] = int(sg_tot);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiitg == 0) {
            int acc = s_buf_cnt;
            for (int sg = 0; sg < 4; ++sg) {
                s_sg_off[sg] = acc;
                acc += s_sg_cnt[sg];
            }
            s_buf_cnt = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (hit) {
            s_buf[s_sg_off[sgitg] + int(sg_rank)] = p;
        }

        if (e == 0) {
            const uint isg_rank = simd_prefix_exclusive_sum(uint(inv));
            const uint isg_tot  = simd_sum(uint(inv));
            if (tiisg == 0) {
                s_sg_cnt[sgitg] = int(isg_tot);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tiitg == 0) {
                int acc = 0;
                for (int sg = 0; sg < 4; ++sg) {
                    s_sg_off[sg] = acc;
                    acc += s_sg_cnt[sg];
                }
                s_inv_cnt = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (inv) {
                s_inv[s_sg_off[sgitg] + int(isg_rank)] = p;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (s_inv_cnt > 0 && int(tiitg) < nr0) {
                for (int ik = 0; ik < s_inv_cnt; ++ik) {
                    const int ip = s_inv[ik];
                    const int s  = ip % args.n_used;
                    const int t  = ip / args.n_used;
                    device float * dst_p = (device float *)(dst_buf + uint64_t(s) * args.nb_d1 + uint64_t(t) * args.nb_d2);
                    dst_p[r0 + int(tiitg)] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool is_last = (p0 + BLOCK_THREADS >= args.n_pairs);
        const int  avail   = s_buf_cnt;
        if (avail == 0 || (!is_last && avail < BN)) {
            continue;
        }

        if (!lut_loaded) {
            for (int i = int(tiitg); i < lut_elems; i += BLOCK_THREADS) {
                s_lut[i] = half(vec_lut[i]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            lut_loaded = true;
        }

        const int drain_end = is_last ? avail : (avail & ~(BN - 1));
        for (int off = 0; off < drain_end; off += BN) {
            const int n_chunk = min(BN, drain_end - off);
            const bool dual_n = (n_chunk > 32);
            const int p_b0    = s_buf[off + min(int(rb0),      n_chunk - 1)];
            const int p_b1    = s_buf[off + min(int(rb0 + 32), n_chunk - 1)];
            const int s_b0    = p_b0 % args.n_used;
            const int t_b0    = p_b0 / args.n_used;
            const int s_b1    = p_b1 % args.n_used;
            const int t_b1    = p_b1 / args.n_used;
            device const float * xp0 = (device const float *)(x_buf + uint64_t(s_b0 % args.n_x) * args.nb_x1 + uint64_t(t_b0) * args.nb_x2);
            device const float * xp1 = (device const float *)(x_buf + uint64_t(s_b1 % args.n_x) * args.nb_x1 + uint64_t(t_b1) * args.nb_x2);

            auto cT0 = mm.template get_destination_cooperative_tensor<decltype(tB_4x1), decltype(tA_4x1), float>();
            auto cT1 = mm.template get_destination_cooperative_tensor<decltype(tB_2x2), decltype(tA_2x2_1), float>();

            for (int k = 0; k < args.d_in; k += BK) {
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // ALL 128 threads dequantize 128 rows x BK=32 weights in parallel into FP16 sa
                {
                    const half sc_v = s_row[k / args.group_size];
                    threadgroup half4 * sa4 = (threadgroup half4 *)(sa + int(tiitg) * BK);
                    if (args.bits == 2) {
                        if (p_u32_ok) {
                            device const uint * p32 = (device const uint *) w_row;
                            const uint w0 = p32[(k >> 4) + 0];
                            const uint w1 = p32[(k >> 4) + 1];
                            sa4[0] = sc_v * lut4[ w0        & 0xFFu];
                            sa4[1] = sc_v * lut4[(w0 >>  8) & 0xFFu];
                            sa4[2] = sc_v * lut4[(w0 >> 16) & 0xFFu];
                            sa4[3] = sc_v * lut4[ w0 >> 24         ];
                            sa4[4] = sc_v * lut4[ w1        & 0xFFu];
                            sa4[5] = sc_v * lut4[(w1 >>  8) & 0xFFu];
                            sa4[6] = sc_v * lut4[(w1 >> 16) & 0xFFu];
                            sa4[7] = sc_v * lut4[ w1 >> 24         ];
                        } else {
                            const int b0 = k >> 2;
                            FOR_UNROLL (int c = 0; c < 8; ++c) {
                                sa4[c] = sc_v * lut4[w_row[b0 + c]];
                            }
                        }
                    } else {
                        if (p_u32_ok) {
                            device const uint * p32 = (device const uint *) w_row;
                            const int w_base = k >> 3;
                            FOR_UNROLL (int wi = 0; wi < 4; ++wi) {
                                const uint word = p32[w_base + wi];
                                const half2 h0 = lut2[ word        & 0xFFu];
                                const half2 h1 = lut2[(word >>  8) & 0xFFu];
                                const half2 h2 = lut2[(word >> 16) & 0xFFu];
                                const half2 h3 = lut2[ word >> 24         ];
                                sa4[wi * 2 + 0] = sc_v * half4(h0, h1);
                                sa4[wi * 2 + 1] = sc_v * half4(h2, h3);
                            }
                        } else {
                            const int b0 = k >> 1;
                            threadgroup half2 * sa2 = (threadgroup half2 *) sa4;
                            FOR_UNROLL (int c = 0; c < 16; ++c) {
                                sa2[c] = sc_v * lut2[w_row[b0 + c]];
                            }
                        }
                    }
                }

                {
                    const int ki = k + 8 * ib0;
                    device const float4 * x0 = (device const float4 *)(xp0 + ki);
                    threadgroup half4 * d0 = (threadgroup half4 *)(sb + rb0 * BK + 8 * ib0);
                    d0[0] = half4(x0[0]); d0[1] = half4(x0[1]);
                    if (dual_n) {
                        device const float4 * x1 = (device const float4 *)(xp1 + ki);
                        threadgroup half4 * d1 = (threadgroup half4 *)(sb + (rb0 + 32) * BK + 8 * ib0);
                        d1[0] = half4(x1[0]); d1[1] = half4(x1[1]);
                    }
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (!dual_n) {
                    auto sA = tA_4x1.slice(0, 0);
                    auto sB = tB_4x1.slice(0, 0);
                    if (k == 0) {
                        mm0.run(sB, sA, cT0);
                    } else {
                        mm.run(sB, sA, cT0);
                    }
                } else {
                    auto sB  = tB_2x2.slice(0, 0);
                    auto sA0 = tA_2x2_0.slice(0, 0);
                    auto sA1 = tA_2x2_1.slice(0, 0);
                    if (k == 0) {
                        mm0.run(sB, sA0, cT0);
                        mm0.run(sB, sA1, cT1);
                    } else {
                        mm.run(sB, sA0, cT0);
                        mm.run(sB, sA1, cT1);
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float * sc_sg = sc + sgitg * (SM * SN);
            if (!dual_n) {
                {
                    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_sg, dextents<int32_t, 2>(SM, SN));
                    cT0.store(tC);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const int sr0 = r0 + int(sgitg) * SM;
                flute_lut_nax_drain_tile(
                    sc_sg, s_buf + off, sr0, min(SM, args.d_out - sr0), n_chunk,
                    tiisg, args, l1_exp, z_buf, dst_buf);
            } else {
                const int sr1  = int(sg_n2) * SN;
                const int snr1 = min(SN, n_chunk - sr1);
                {
                    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_sg, dextents<int32_t, 2>(SM, SN));
                    cT0.store(tC);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                {
                    const int sr0 = r0 + (int(sg_m2) * 2 + 0) * SM;
                    flute_lut_nax_drain_tile(
                        sc_sg, s_buf + off + sr1, sr0, min(SM, args.d_out - sr0), snr1,
                        tiisg, args, l1_exp, z_buf, dst_buf);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                {
                    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_sg, dextents<int32_t, 2>(SM, SN));
                    cT1.store(tC);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                {
                    const int sr0 = r0 + (int(sg_m2) * 2 + 1) * SM;
                    flute_lut_nax_drain_tile(
                        sc_sg, s_buf + off + sr1, sr0, min(SM, args.d_out - sr0), snr1,
                        tiisg, args, l1_exp, z_buf, dst_buf);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const int rem = avail - drain_end;
        if (tiitg == 0) {
            for (int k = 0; k < rem; ++k) {
                s_buf[k] = s_buf[drain_end + k];
            }
            s_buf_cnt = rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif

// QTIP bitshift trellis VQ decode/MoE (v2: NSG=4 simdgroups/TG, SRAM codebook cache when L <= 10)
// Grid: ((d_out + 3) / 4, n_pairs, 1), threadgroup: (32, 4, 1), smem: 4096B
kernel void kernel_qtip_mm(
        constant ggml_metal_kargs_qtip & args,
        device const char  * packed_buf,
        device const char  * scales_buf,
        device const char  * init_buf,
        device const float * codebook,
        device const char  * x_buf,
        device const char  * ids_buf,
        device       char  * dst_buf,
        threadgroup  float * s_cb [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const bool use_scb = (args.L <= 10);
    if (use_scb) {
        const int cb_len = 1 << args.L;
        for (int i = int(tiitg); i < cb_len; i += 128) {
            s_cb[i] = codebook[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int r    = int(tgpig.x) * 4 + int(sgitg);
    const int pair = int(tgpig.y);
    if (r >= args.d_out || pair >= args.n_pairs) {
        return;
    }

    int e = 0;
    device const float * x_col   = nullptr;
    device       float * dst_row = nullptr;

    if (args.is_id != 0) {
        const int s = pair % args.n_used;
        const int t = pair / args.n_used;
        dst_row = (device float *)(dst_buf + uint64_t(s) * args.nb_d1 + uint64_t(t) * args.nb_d2);
        e = *(device const int32_t *)(ids_buf + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);
        if (e < 0 || e >= args.n_expert) {
            if (tiisg == 0) {
                dst_row[r] = 0.0f;
            }
            return;
        }
        const int ix1 = s % args.n_x;
        x_col = (device const float *)(x_buf + uint64_t(ix1) * args.nb_x1 + uint64_t(t) * args.nb_x2);
    } else {
        dst_row = (device float *)(dst_buf + uint64_t(pair) * args.nb_d1);
        x_col   = (device const float *)(x_buf + uint64_t(pair) * args.nb_x1);
    }

    device const uchar  * p_row = (device const uchar  *)(packed_buf + uint64_t(e) * args.nb_p2  + uint64_t(r) * args.nb_p1);
    device const half   * s_row = (device const half   *)(scales_buf + uint64_t(e) * args.nb_s2  + uint64_t(r) * args.nb_s1);
    device const ushort * i_row = (device const ushort *)(init_buf   + uint64_t(e) * args.nb_st2 + uint64_t(r) * args.nb_st1);

    const int  n_groups   = args.d_in / args.group_size;
    const uint state_mask = (1u << uint(args.L)) - 1u;
    const uint sym_mask   = (1u << uint(args.R)) - 1u;

    float acc = 0.0f;
    for (int g = int(tiisg); g < n_groups; g += 32) {
        const float sc     = float(s_row[g]);
        uint        st     = uint(i_row[g]) & state_mask;
        const int   base_k = g * args.group_size;
        float       gsum   = 0.0f;
        for (int t = 0; t < args.group_size; ++t) {
            const int bit_pos = (base_k + t) * args.R;
            const int byte_i  = bit_pos >> 3;
            const int bit_off = bit_pos & 7;
            uint word = uint(p_row[byte_i]);
            if (bit_off + args.R > 8) {
                word |= uint(p_row[byte_i + 1]) << 8u;
            }
            const uint sym = (word >> uint(bit_off)) & sym_mask;
            st = ((st << uint(args.R)) | sym) & state_mask;
            gsum += x_col[base_k + t] * (use_scb ? s_cb[st] : codebook[st]);
        }
        acc += sc * gsum;
    }

    const float tot = simd_sum(acc);
    if (tiisg == 0) {
        dst_row[r] = tot;
    }
}

// Fast vectorized R=2 QTIP matvec/MoE decode kernel with sub-simdgroup partitioning (SUB = 2,4,8,16,32),
// SRAM codebook + activation caching, 128-bit uint4 weight loads, and optional fused lb.bias epilogue.
template <int SUB>
kernel void kernel_qtip_r2_mv(
        constant ggml_metal_kargs_qtip & args,
        device const char  * packed_buf,
        device const char  * scales_buf,
        device const char  * init_buf,
        device const float * codebook,
        device const char  * x_buf,
        device const char  * ids_buf,
        device const char  * bias_buf,
        device       char  * dst_buf,
        threadgroup  float * smem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    constexpr int BLOCK_THREADS  = 128;
    constexpr int SUBS_PER_TG    = BLOCK_THREADS / SUB;
    constexpr int ROWS_PER_SUB   = (SUB <= 4) ? 1 : 2;
    constexpr int ROWS_PER_TG    = SUBS_PER_TG * ROWS_PER_SUB;

    const int pair = int(tgpig.y);
    if (pair >= args.n_pairs) {
        return;
    }

    const int sub_id   = int(tiitg) / SUB;
    const int sub_lane = int(tiitg) & (SUB - 1);
    const int r_base   = int(tgpig.x) * ROWS_PER_TG + sub_id;

    int e = 0;
    device const float * x_col   = nullptr;
    device       float * dst_row = nullptr;
    if (args.is_id != 0) {
        const int s = pair % args.n_used;
        const int t = pair / args.n_used;
        dst_row = (device float *)(dst_buf + uint64_t(s) * args.nb_d1 + uint64_t(t) * args.nb_d2);
        e = *(device const int32_t *)(ids_buf + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);
        if (e < 0 || e >= args.n_expert) {
            if (sub_lane == 0) {
                FOR_UNROLL (int ri = 0; ri < ROWS_PER_SUB; ++ri) {
                    const int r = r_base + ri * SUBS_PER_TG;
                    if (r < args.d_out) {
                        dst_row[r] = 0.0f;
                    }
                }
            }
            return;
        }
        const int ix1 = s % args.n_x;
        x_col = (device const float *)(x_buf + uint64_t(ix1) * args.nb_x1 + uint64_t(t) * args.nb_x2);
    } else {
        dst_row = (device float *)(dst_buf + uint64_t(pair) * args.nb_d1);
        x_col   = (device const float *)(x_buf + uint64_t(pair) * args.nb_x1);
    }

    const int cb_size = 1 << args.L;
    threadgroup float * s_cb = smem;
    threadgroup float * s_x  = smem + cb_size;

    if (((uint64_t(codebook) & 15u) == 0u) && ((cb_size & 3) == 0)) {
        device const float4 * cb4 = (device const float4 *) codebook;
        threadgroup  float4 * sc4 = (threadgroup  float4 *) s_cb;
        for (int i = int(tiitg); i < (cb_size >> 2); i += BLOCK_THREADS) {
            sc4[i] = cb4[i];
        }
    } else {
        for (int i = int(tiitg); i < cb_size; i += BLOCK_THREADS) {
            s_cb[i] = codebook[i];
        }
    }
    if (((uint64_t(x_col) & 15u) == 0u) && ((args.d_in & 3) == 0)) {
        device const float4 * x4 = (device const float4 *) x_col;
        threadgroup  float4 * sx4 = (threadgroup float4 *) s_x;
        for (int i = int(tiitg); i < (args.d_in >> 2); i += BLOCK_THREADS) {
            sx4[i] = x4[i];
        }
    } else {
        for (int i = int(tiitg); i < args.d_in; i += BLOCK_THREADS) {
            s_x[i] = x_col[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int  n_groups        = args.d_in / args.group_size;
    const int  words_per_group = args.group_size >> 4;
    const uint state_mask      = uint(cb_size - 1);
    device const char * p_exp  = packed_buf + uint64_t(e) * args.nb_p2;
    device const char * s_exp  = scales_buf + uint64_t(e) * args.nb_s2;
    device const char * i_exp  = init_buf   + uint64_t(e) * args.nb_st2;
    device const float * bias_e = (args.has_bias != 0) ? (device const float *)(bias_buf + uint64_t(e) * args.nb_b1) : nullptr;

    FOR_UNROLL (int ri = 0; ri < ROWS_PER_SUB; ++ri) {
        const int r = r_base + ri * SUBS_PER_TG;
        if (r >= args.d_out) {
            break;
        }
        device const uint   * p_u32 = (device const uint   *)(p_exp + uint64_t(r) * args.nb_p1);
        device const half   * s_row = (device const half   *)(s_exp + uint64_t(r) * args.nb_s1);
        device const ushort * i_row = (device const ushort *)(i_exp + uint64_t(r) * args.nb_st1);

        float acc = 0.0f;
        for (int g = sub_lane; g < n_groups; g += SUB) {
            const float sc = float(s_row[g]);
            uint        st = uint(i_row[g]) & state_mask;
            device const uint    * pg = p_u32 + g * words_per_group;
            threadgroup const float4 * x4 = (threadgroup const float4 *)(s_x + g * args.group_size);
            float gsum = 0.0f;
            if (((words_per_group & 3) == 0) && ((uint64_t(pg) & 15u) == 0u)) {
                device const uint4 * pg4 = (device const uint4 *) pg;
                const int n4 = words_per_group >> 2;
                for (int v = 0; v < n4; ++v) {
                    const uint4 wv = pg4[v];
                    const uint ws[4] = { wv.x, wv.y, wv.z, wv.w };
                    FOR_UNROLL (int wi = 0; wi < 4; ++wi) {
                        uint word = ws[wi];
                        const int xb = (v * 4 + wi) * 4;
                        FOR_UNROLL (int q = 0; q < 4; ++q) {
                            const float4 xv = x4[xb + q];
                            const uint st0 = ((st  << 2) | (word & 3u)) & state_mask; word >>= 2;
                            const uint st1 = ((st0 << 2) | (word & 3u)) & state_mask; word >>= 2;
                            const uint st2 = ((st1 << 2) | (word & 3u)) & state_mask; word >>= 2;
                            const uint st3 = ((st2 << 2) | (word & 3u)) & state_mask; word >>= 2;
                            st = st3;
                            gsum = fma(xv.x, s_cb[st0], gsum);
                            gsum = fma(xv.y, s_cb[st1], gsum);
                            gsum = fma(xv.z, s_cb[st2], gsum);
                            gsum = fma(xv.w, s_cb[st3], gsum);
                        }
                    }
                }
            } else {
                for (int w = 0; w < words_per_group; ++w) {
                    uint word = pg[w];
                    FOR_UNROLL (int q = 0; q < 4; ++q) {
                        const float4 xv = x4[w * 4 + q];
                        const uint st0 = ((st  << 2) | (word & 3u)) & state_mask; word >>= 2;
                        const uint st1 = ((st0 << 2) | (word & 3u)) & state_mask; word >>= 2;
                        const uint st2 = ((st1 << 2) | (word & 3u)) & state_mask; word >>= 2;
                        const uint st3 = ((st2 << 2) | (word & 3u)) & state_mask; word >>= 2;
                        st = st3;
                        gsum = fma(xv.x, s_cb[st0], gsum);
                        gsum = fma(xv.y, s_cb[st1], gsum);
                        gsum = fma(xv.z, s_cb[st2], gsum);
                        gsum = fma(xv.w, s_cb[st3], gsum);
                    }
                }
            }
            acc = fma(sc, gsum, acc);
        }

        FOR_UNROLL (ushort off = SUB >> 1; off > 0; off >>= 1) {
            acc += simd_shuffle_xor(acc, off);
        }
        if (sub_lane == 0) {
            if (bias_e != nullptr) {
                acc += bias_e[r];
            }
            dst_row[r] = acc;
        }
    }
}

typedef decltype(kernel_qtip_r2_mv<2>) kernel_qtip_r2_mv_t;
template [[host_name("kernel_qtip_r2_mv_sw2")]]  kernel kernel_qtip_r2_mv_t kernel_qtip_r2_mv<2>;
template [[host_name("kernel_qtip_r2_mv_sw4")]]  kernel kernel_qtip_r2_mv_t kernel_qtip_r2_mv<4>;
template [[host_name("kernel_qtip_r2_mv_sw8")]]  kernel kernel_qtip_r2_mv_t kernel_qtip_r2_mv<8>;
template [[host_name("kernel_qtip_r2_mv_sw16")]] kernel kernel_qtip_r2_mv_t kernel_qtip_r2_mv<16>;
template [[host_name("kernel_qtip_r2_mv_sw32")]] kernel kernel_qtip_r2_mv_t kernel_qtip_r2_mv<32>;

// Helper: SUB-lane-parallel Super-Expert dot product across NROWS output rows,
// reading s_x from threadgroup memory ONCE across all NROWS rows.
// Supports Q4_K (12), Q8_0 (8), F16 (1), and F32 (2). 100% alignment-safe for MTL_SHADER_VALIDATION=1.
template <int SUB, int NROWS>
static inline void qtip_se_dot_rows(
        device const char       * se_exp,
        uint64_t                  nb_se1,
        int                       se_type,
        threadgroup const float * s_x,
        int                       d_in,
        const thread int        (&rr)[NROWS],
        int                       sub_lane,
        thread float            (&acc)[NROWS]) {
    FOR_UNROLL (int r = 0; r < NROWS; ++r) {
        acc[r] = 0.0f;
    }
    if (se_type == 12) { // GGML_TYPE_Q4_K (d_in % 256 == 0)
        const int n_chunks = (d_in / QK_K) * 4;
        for (int c = sub_lane; c < n_chunks; c += SUB) {
            const int ib = c >> 2;
            const int g  = c & 3;
            threadgroup const float * x_lo = s_x + c * 64;
            threadgroup const float * x_hi = x_lo + 32;
            float sum_lo = 0.0f, sum_hi = 0.0f;
            FOR_UNROLL (int q = 0; q < 32; ++q) {
                sum_lo += x_lo[q];
                sum_hi += x_hi[q];
            }
            FOR_UNROLL (int r = 0; r < NROWS; ++r) {
                device const block_q4_K * blk = (device const block_q4_K *)(se_exp + uint64_t(rr[r]) * nb_se1) + ib;
                const uchar2 sc0 = get_scale_min_k4_just2(2 * g, 0, blk->scales);
                const uchar2 sc1 = get_scale_min_k4_just2(2 * g, 1, blk->scales);
                const float dl0  = float(blk->d)    * float(sc0[0]);
                const float ml0  = float(blk->dmin) * float(sc0[1]);
                const float dl1  = float(blk->d)    * float(sc1[0]);
                const float ml1  = float(blk->dmin) * float(sc1[1]);
                device const uchar * qs = blk->qs + g * 32;
                float s_lo = 0.0f, s_hi = 0.0f;
                FOR_UNROLL (int q = 0; q < 32; ++q) {
                    const uchar b = qs[q];
                    s_lo = fma(float(b & 0x0Fu), x_lo[q], s_lo);
                    s_hi = fma(float(b >> 4),    x_hi[q], s_hi);
                }
                acc[r] = fma(dl0, s_lo, fma(-ml0, sum_lo, fma(dl1, s_hi, fma(-ml1, sum_hi, acc[r]))));
            }
        }
    } else if (se_type == 8) { // GGML_TYPE_Q8_0 (d_in % 32 == 0)
        const int nb = d_in / QK8_0;
        for (int ib = sub_lane; ib < nb; ib += SUB) {
            threadgroup const float4 * sx4 = (threadgroup const float4 *)(s_x + ib * 32);
            float4 xv[8];
            FOR_UNROLL (int q = 0; q < 8; ++q) {
                xv[q] = sx4[q];
            }
            FOR_UNROLL (int r = 0; r < NROWS; ++r) {
                device const block_q8_0 * blk = (device const block_q8_0 *)(se_exp + uint64_t(rr[r]) * nb_se1) + ib;
                device const int8_t * qs = blk->qs;
                float s_blk = 0.0f;
                FOR_UNROLL (int q = 0; q < 8; ++q) {
                    s_blk = fma(float(qs[q * 4 + 0]), xv[q].x,
                            fma(float(qs[q * 4 + 1]), xv[q].y,
                            fma(float(qs[q * 4 + 2]), xv[q].z,
                            fma(float(qs[q * 4 + 3]), xv[q].w, s_blk))));
                }
                acc[r] = fma(float(blk->d), s_blk, acc[r]);
            }
        }
    } else if (se_type == 1) { // GGML_TYPE_F16 (d_in % 4 == 0)
        threadgroup const float4 * sx4 = (threadgroup const float4 *) s_x;
        const int d4 = d_in >> 2;
        for (int i = sub_lane; i < d4; i += SUB) {
            const float4 xv = sx4[i];
            FOR_UNROLL (int r = 0; r < NROWS; ++r) {
                device const half * w = (device const half *)(se_exp + uint64_t(rr[r]) * nb_se1) + (i << 2);
                acc[r] = fma(float(w[0]), xv.x, fma(float(w[1]), xv.y, fma(float(w[2]), xv.z, fma(float(w[3]), xv.w, acc[r]))));
            }
        }
    } else if (se_type == 2) { // GGML_TYPE_F32 (d_in % 4 == 0)
        threadgroup const float4 * sx4 = (threadgroup const float4 *) s_x;
        const int d4 = d_in >> 2;
        for (int i = sub_lane; i < d4; i += SUB) {
            const float4 xv = sx4[i];
            FOR_UNROLL (int r = 0; r < NROWS; ++r) {
                device const float * w = (device const float *)(se_exp + uint64_t(rr[r]) * nb_se1) + (i << 2);
                acc[r] = fma(w[0], xv.x, fma(w[1], xv.y, fma(w[2], xv.z, fma(w[3], xv.w, acc[r]))));
            }
        }
    }
    FOR_UNROLL (ushort off = SUB >> 1; off > 0; off >>= 1) {
        FOR_UNROLL (int r = 0; r < NROWS; ++r) {
            acc[r] += simd_shuffle_xor(acc[r], off);
        }
    }
}

// 2-row lockstep L=10 R=2 decode kernel: low register pressure (~40 regs/thread -> max occupancy) +
// 2x TG count for better Apple GPU core balancing + hoisted 4-state extract_bits + float4 FMA ILP.
// Supports inline SpQR CSR + lb.bias + Q4_K/Q8_0/F16 Super-Expert bypass in a single dispatch.
template <int SUB, int BLOCK_THREADS = 128>
kernel void kernel_qtip_r2_mv_row4_l10(
        constant ggml_metal_kargs_qtip & args,
        device const char    * packed_buf,
        device const char    * scales_buf,
        device const char    * init_buf,
        device const float   * codebook,
        device const char    * x_buf,
        device const char    * ids_buf,
        device const char    * bias_buf,
        device       char    * dst_buf,
        device const int32_t * csr_rp,
        device const int32_t * csr_ci,
        device const char    * csr_val,
        device const int32_t * se_ids,
        device const char    * se_weights,
        threadgroup  float   * smem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    constexpr int SUBS_PER_TG   = BLOCK_THREADS / SUB;
    constexpr int ROWS_PER_TG   = SUBS_PER_TG * 2;

    const int pair = int(tgpig.y);
    if (pair >= args.n_pairs) {
        return;
    }

    const int sub_id   = int(tiitg) / SUB;
    const int sub_lane = int(tiitg) & (SUB - 1);
    const int r0       = int(tgpig.x) * ROWS_PER_TG + sub_id * 2;

    int e = 0;
    device const float * x_col   = nullptr;
    device       float * dst_row = nullptr;
    if (args.is_id != 0) {
        const int s = pair % args.n_used;
        const int t = pair / args.n_used;
        dst_row = (device float *)(dst_buf + uint64_t(s) * args.nb_d1 + uint64_t(t) * args.nb_d2);
        e = *(device const int32_t *)(ids_buf + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);
        if (e < 0 || e >= args.n_expert) {
            if (sub_lane == 0 && r0 < args.d_out) {
                dst_row[r0] = 0.0f;
                if (r0 + 1 < args.d_out) dst_row[r0 + 1] = 0.0f;
            }
            return;
        }
        const int ix1 = s % args.n_x;
        x_col = (device const float *)(x_buf + uint64_t(ix1) * args.nb_x1 + uint64_t(t) * args.nb_x2);
    } else {
        dst_row = (device float *)(dst_buf + uint64_t(pair) * args.nb_d1);
        x_col   = (device const float *)(x_buf + uint64_t(pair) * args.nb_x1);
    }

    int se_slot = -1;
    if (args.n_se > 0) {
        for (int k = 0; k < args.n_se; ++k) {
            if (se_ids[k] == e) {
                se_slot = k;
                break;
            }
        }
    }

    threadgroup float * s_x  = smem;
    device const float * s_cb = codebook;

    if (((uint64_t(x_col) & 15u) == 0u) && ((args.d_in & 3) == 0)) {
        device const float4 * x4  = (device const float4 *) x_col;
        threadgroup  float4 * sx4 = (threadgroup  float4 *) s_x;
        for (int i = int(tiitg); i < (args.d_in >> 2); i += BLOCK_THREADS) {
            sx4[i] = x4[i];
        }
    } else {
        for (int i = int(tiitg); i < args.d_in; i += BLOCK_THREADS) {
            s_x[i] = x_col[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (r0 >= args.d_out) {
        return;
    }

    const int rr0 = r0;
    const int rr1 = min(r0 + 1, args.d_out - 1);

    if (se_slot >= 0) {
        const int rr[2] = { rr0, rr1 };
        float se_acc[2];
        qtip_se_dot_rows<SUB, 2>(
            se_weights + uint64_t(se_slot) * args.nb_se2, args.nb_se1, args.se_type,
            s_x, args.d_in, rr, sub_lane, se_acc);
        if (sub_lane == 0) {
            dst_row[r0] = se_acc[0];
            if (r0 + 1 < args.d_out) dst_row[r0 + 1] = se_acc[1];
        }
        return;
    }

    const int n_groups        = args.d_in / args.group_size;
    const int words_per_group = args.group_size >> 4;
    device const char  * p_exp  = packed_buf + uint64_t(e) * args.nb_p2;
    device const char  * s_exp  = scales_buf + uint64_t(e) * args.nb_s2;
    device const char  * i_exp  = init_buf   + uint64_t(e) * args.nb_st2;
    device const float * bias_e = (args.has_bias != 0) ? (device const float *)(bias_buf + uint64_t(e) * args.nb_b1) : nullptr;

    device const uint   * p0 = (device const uint   *)(p_exp + uint64_t(rr0) * args.nb_p1);
    device const uint   * p1 = (device const uint   *)(p_exp + uint64_t(rr1) * args.nb_p1);
    device const half   * s0 = (device const half   *)(s_exp + uint64_t(rr0) * args.nb_s1);
    device const half   * s1 = (device const half   *)(s_exp + uint64_t(rr1) * args.nb_s1);
    device const ushort * i0 = (device const ushort *)(i_exp + uint64_t(rr0) * args.nb_st1);
    device const ushort * i1 = (device const ushort *)(i_exp + uint64_t(rr1) * args.nb_st1);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int g = sub_lane; g < n_groups; g += SUB) {
        const float sc0 = float(s0[g]);
        const float sc1 = float(s1[g]);
        uint st0 = uint(i0[g]) & 1023u;
        uint st1 = uint(i1[g]) & 1023u;
        const int g_off = g * words_per_group;
        threadgroup const float4 * x4 = (threadgroup const float4 *)(s_x + g * args.group_size);
        float4 gs0 = float4(0.0f);
        float4 gs1 = float4(0.0f);
        for (int w = 0; w < words_per_group; ++w) {
            const uint w0 = p0[g_off + w];
            const uint w1 = p1[g_off + w];
            FOR_UNROLL (int q = 0; q < 4; ++q) {
                const float4 xv = x4[w * 4 + q];
                const uint b0 = uint(q * 8);
                const uint s0a = ((st0 << 2) | extract_bits(w0, b0 + 0u, 2u)) & 1023u;
                const uint s0b = ((s0a << 2) | extract_bits(w0, b0 + 2u, 2u)) & 1023u;
                const uint s0c = ((s0b << 2) | extract_bits(w0, b0 + 4u, 2u)) & 1023u;
                const uint s0d = ((s0c << 2) | extract_bits(w0, b0 + 6u, 2u)) & 1023u;
                st0 = s0d;

                const uint s1a = ((st1 << 2) | extract_bits(w1, b0 + 0u, 2u)) & 1023u;
                const uint s1b = ((s1a << 2) | extract_bits(w1, b0 + 2u, 2u)) & 1023u;
                const uint s1c = ((s1b << 2) | extract_bits(w1, b0 + 4u, 2u)) & 1023u;
                const uint s1d = ((s1c << 2) | extract_bits(w1, b0 + 6u, 2u)) & 1023u;
                st1 = s1d;

                const float4 c0 = float4(s_cb[s0a], s_cb[s0b], s_cb[s0c], s_cb[s0d]);
                const float4 c1 = float4(s_cb[s1a], s_cb[s1b], s_cb[s1c], s_cb[s1d]);
                gs0 = fma(xv, c0, gs0);
                gs1 = fma(xv, c1, gs1);
            }
        }
        acc0 = fma(sc0, (gs0.x + gs0.y) + (gs0.z + gs0.w), acc0);
        acc1 = fma(sc1, (gs1.x + gs1.y) + (gs1.z + gs1.w), acc1);
    }

    if (args.has_csr != 0) {
        const int gr_base = (args.is_id != 0) ? (e * args.d_out) : 0;
        const int rrs[2]  = { rr0, rr1 };
        float csr_acc[2]  = { 0.0f, 0.0f };
        if (args.csr_val_f16 != 0) {
            device const half * vf16 = (device const half *) csr_val;
            FOR_UNROLL (int k = 0; k < 2; ++k) {
                const int rp0 = csr_rp[gr_base + rrs[k]];
                const int rp1 = csr_rp[gr_base + rrs[k] + 1];
                for (int p = rp0 + sub_lane; p < rp1; p += SUB) {
                    csr_acc[k] = fma(float(vf16[p]), s_x[csr_ci[p]], csr_acc[k]);
                }
            }
        } else {
            device const float * vf32 = (device const float *) csr_val;
            FOR_UNROLL (int k = 0; k < 2; ++k) {
                const int rp0 = csr_rp[gr_base + rrs[k]];
                const int rp1 = csr_rp[gr_base + rrs[k] + 1];
                for (int p = rp0 + sub_lane; p < rp1; p += SUB) {
                    csr_acc[k] = fma(vf32[p], s_x[csr_ci[p]], csr_acc[k]);
                }
            }
        }
        acc0 += csr_acc[0];
        acc1 += csr_acc[1];
    }

    FOR_UNROLL (ushort off = SUB >> 1; off > 0; off >>= 1) {
        acc0 += simd_shuffle_xor(acc0, off);
        acc1 += simd_shuffle_xor(acc1, off);
    }
    if (sub_lane == 0) {
        if (bias_e != nullptr) {
            acc0 += bias_e[rr0];
            acc1 += bias_e[rr1];
        }
        dst_row[r0] = acc0;
        if (r0 + 1 < args.d_out) dst_row[r0 + 1] = acc1;
    }
}

typedef decltype(kernel_qtip_r2_mv_row4_l10<2, 64>) kernel_qtip_r2_mv_row4_l10_t;
template [[host_name("kernel_qtip_r2_mv_row4_l10_sw2")]]  kernel kernel_qtip_r2_mv_row4_l10_t kernel_qtip_r2_mv_row4_l10<2, 64>;
template [[host_name("kernel_qtip_r2_mv_row4_l10_sw4")]]  kernel kernel_qtip_r2_mv_row4_l10_t kernel_qtip_r2_mv_row4_l10<4, 128>;
template [[host_name("kernel_qtip_r2_mv_row4_l10_sw8")]]  kernel kernel_qtip_r2_mv_row4_l10_t kernel_qtip_r2_mv_row4_l10<8, 128>;
template [[host_name("kernel_qtip_r2_mv_row4_l10_sw16")]] kernel kernel_qtip_r2_mv_row4_l10_t kernel_qtip_r2_mv_row4_l10<16, 128>;
template [[host_name("kernel_qtip_r2_mv_row4_l10_sw32")]] kernel kernel_qtip_r2_mv_row4_l10_t kernel_qtip_r2_mv_row4_l10<32, 128>;

// Helper: 1-row QTIP L=10 R=2 + optional CSR + reduction + optional bias for single projection inside Gate+Up+SwiGLU.
template <int SUB>
static inline float qtip_r2_row1_l10_single(
        device const char       * p_exp,  uint64_t nb_p1,
        device const char       * s_exp,  uint64_t nb_s1,
        device const char       * i_exp,  uint64_t nb_st1,
        device const float      * s_cb,
        threadgroup const float * s_x,
        int                       d_in,
        int                       d_out,
        int                       group_size,
        int                       e,
        int                       r,
        int                       sub_lane,
        int                       has_csr,
        int                       csr_f16,
        device const int32_t    * csr_rp,
        device const int32_t    * csr_ci,
        device const char       * csr_val,
        int                       has_bias,
        device const float      * bias_e) {
    const int n_groups        = d_in / group_size;
    const int words_per_group = group_size >> 4;
    device const uint   * p0 = (device const uint   *)(p_exp + uint64_t(r) * nb_p1);
    device const half   * s0 = (device const half   *)(s_exp + uint64_t(r) * nb_s1);
    device const ushort * i0 = (device const ushort *)(i_exp + uint64_t(r) * nb_st1);

    float acc0 = 0.0f;
    for (int g = sub_lane; g < n_groups; g += SUB) {
        const float sc0 = float(s0[g]);
        uint st0 = uint(i0[g]) & 1023u;
        const int g_off = g * words_per_group;
        threadgroup const float4 * x4 = (threadgroup const float4 *)(s_x + g * group_size);
        float4 gs0 = float4(0.0f);
        for (int w = 0; w < words_per_group; ++w) {
            const uint w0 = p0[g_off + w];
            FOR_UNROLL (int q = 0; q < 4; ++q) {
                const float4 xv = x4[w * 4 + q];
                const uint b0 = uint(q * 8);
                const uint s0a = ((st0 << 2) | extract_bits(w0, b0 + 0u, 2u)) & 1023u;
                const uint s0b = ((s0a << 2) | extract_bits(w0, b0 + 2u, 2u)) & 1023u;
                const uint s0c = ((s0b << 2) | extract_bits(w0, b0 + 4u, 2u)) & 1023u;
                const uint s0d = ((s0c << 2) | extract_bits(w0, b0 + 6u, 2u)) & 1023u;
                st0 = s0d;
                gs0 = fma(xv, float4(s_cb[s0a], s_cb[s0b], s_cb[s0c], s_cb[s0d]), gs0);
            }
        }
        acc0 = fma(sc0, (gs0.x + gs0.y) + (gs0.z + gs0.w), acc0);
    }

    if (has_csr != 0) {
        const int gr_base = e * d_out;
        float ca0 = 0.0f;
        const int p00 = csr_rp[gr_base + r], p01 = csr_rp[gr_base + r + 1];
        if (csr_f16 != 0) {
            device const half * vf16 = (device const half *) csr_val;
            for (int p = p00 + sub_lane; p < p01; p += SUB) { ca0 = fma(float(vf16[p]), s_x[csr_ci[p]], ca0); }
        } else {
            device const float * vf32 = (device const float *) csr_val;
            for (int p = p00 + sub_lane; p < p01; p += SUB) { ca0 = fma(vf32[p], s_x[csr_ci[p]], ca0); }
        }
        acc0 += ca0;
    }

    FOR_UNROLL (ushort off = SUB >> 1; off > 0; off >>= 1) {
        acc0 += simd_shuffle_xor(acc0, off);
    }
    if (sub_lane == 0 && has_bias != 0) {
        acc0 += bias_e[r];
    }
    return acc0;
}

// Fused QTIP R=2 L=10 MoE Gate + Up + SwiGLU kernel (supports optional CSR, lb.bias, and Q4_K/Q8_0/F16 SE bypass).
// Low-register 1 row/sub-warp lockstep (up[r] + gate[r] = 2 streams) with hoisted 4-state extract_bits + float4 FMA ILP.
template <int SUB>
kernel void kernel_qtip_r2_gate_up_swiglu(
        constant ggml_metal_kargs_qtip_gate_up & args,
        device const char    * x_buf,
        device const char    * ids_buf,
        device       char    * dst_buf,
        device const char    * up_packed,
        device const char    * up_scales,
        device const char    * up_init,
        device const float   * up_cb,
        device const char    * up_bias,
        device const int32_t * up_csr_rp,
        device const int32_t * up_csr_ci,
        device const char    * up_csr_val,
        device const int32_t * up_se_ids,
        device const char    * up_se_w,
        device const char    * gt_packed,
        device const char    * gt_scales,
        device const char    * gt_init,
        device const float   * gt_cb,
        device const char    * gt_bias,
        device const int32_t * gt_csr_rp,
        device const int32_t * gt_csr_ci,
        device const char    * gt_csr_val,
        device const int32_t * gt_se_ids,
        device const char    * gt_se_w,
        threadgroup  float   * smem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    constexpr int BLOCK_THREADS = 128;
    constexpr int SUBS_PER_TG   = BLOCK_THREADS / SUB;
    constexpr int ROWS_PER_TG   = SUBS_PER_TG;

    const int pair = int(tgpig.y);
    if (pair >= args.n_pairs) {
        return;
    }

    const int sub_id   = int(tiitg) / SUB;
    const int sub_lane = int(tiitg) & (SUB - 1);
    const int r0       = int(tgpig.x) * ROWS_PER_TG + sub_id;

    const int s = pair % args.n_used;
    const int t = pair / args.n_used;
    device float * dst_row = (device float *)(dst_buf + uint64_t(s) * args.nb_d1 + uint64_t(t) * args.nb_d2);
    const int e = *(device const int32_t *)(ids_buf + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);
    if (e < 0 || e >= args.n_expert) {
        if (sub_lane == 0 && r0 < args.d_out) {
            dst_row[r0] = 0.0f;
        }
        return;
    }

    const int ix1 = s % args.n_x;
    device const float * x_col = (device const float *)(x_buf + uint64_t(ix1) * args.nb_x1 + uint64_t(t) * args.nb_x2);

    int se_slot_up = -1;
    if (args.up_n_se > 0) {
        for (int k = 0; k < args.up_n_se; ++k) {
            if (up_se_ids[k] == e) { se_slot_up = k; break; }
        }
    }
    int se_slot_gt = -1;
    if (args.gt_n_se > 0) {
        for (int k = 0; k < args.gt_n_se; ++k) {
            if (gt_se_ids[k] == e) { se_slot_gt = k; break; }
        }
    }

    threadgroup float  * s_x     = smem;
    device const float * s_cb_up = up_cb;
    device const float * s_cb_gt = gt_cb;

    if (((uint64_t(x_col) & 15u) == 0u) && ((args.d_in & 3) == 0)) {
        device const float4 * x4  = (device const float4 *) x_col;
        threadgroup  float4 * sx4 = (threadgroup  float4 *) s_x;
        for (int i = int(tiitg); i < (args.d_in >> 2); i += BLOCK_THREADS) { sx4[i] = x4[i]; }
    } else {
        for (int i = int(tiitg); i < args.d_in; i += BLOCK_THREADS) { s_x[i] = x_col[i]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (r0 >= args.d_out) {
        return;
    }

    float u_val = 0.0f, g_val = 0.0f;

    if (se_slot_up < 0 && se_slot_gt < 0) {
        // Lockstep 2-stream QTIP decode: reads s_x ONCE across (up[r0], gate[r0]) with low register footprint.
        const int n_groups        = args.d_in / args.group_size;
        const int words_per_group = args.group_size >> 4;
        device const char  * up_p = up_packed + uint64_t(e) * args.up_nb_p2;
        device const char  * up_s = up_scales + uint64_t(e) * args.up_nb_s2;
        device const char  * up_i = up_init   + uint64_t(e) * args.up_nb_st2;
        device const char  * gt_p = gt_packed + uint64_t(e) * args.gt_nb_p2;
        device const char  * gt_s = gt_scales + uint64_t(e) * args.gt_nb_s2;
        device const char  * gt_i = gt_init   + uint64_t(e) * args.gt_nb_st2;

        device const uint   * up_p0 = (device const uint   *)(up_p + uint64_t(r0) * args.up_nb_p1);
        device const half   * up_s0 = (device const half   *)(up_s + uint64_t(r0) * args.up_nb_s1);
        device const ushort * up_i0 = (device const ushort *)(up_i + uint64_t(r0) * args.up_nb_st1);

        device const uint   * gt_p0 = (device const uint   *)(gt_p + uint64_t(r0) * args.gt_nb_p1);
        device const half   * gt_s0 = (device const half   *)(gt_s + uint64_t(r0) * args.gt_nb_s1);
        device const ushort * gt_i0 = (device const ushort *)(gt_i + uint64_t(r0) * args.gt_nb_st1);

        float au = 0.0f, ag = 0.0f;
        for (int g = sub_lane; g < n_groups; g += SUB) {
            const float scu = float(up_s0[g]);
            const float scg = float(gt_s0[g]);
            uint stu = uint(up_i0[g]) & 1023u;
            uint stg = uint(gt_i0[g]) & 1023u;
            const int g_off = g * words_per_group;
            threadgroup const float4 * x4 = (threadgroup const float4 *)(s_x + g * args.group_size);
            float4 gsu = float4(0.0f);
            float4 gsg = float4(0.0f);
            for (int w = 0; w < words_per_group; ++w) {
                const uint wu = up_p0[g_off + w];
                const uint wg = gt_p0[g_off + w];
                FOR_UNROLL (int q = 0; q < 4; ++q) {
                    const float4 xv = x4[w * 4 + q];
                    const uint b0 = uint(q * 8);
                    const uint sua = ((stu << 2) | extract_bits(wu, b0 + 0u, 2u)) & 1023u;
                    const uint sub = ((sua << 2) | extract_bits(wu, b0 + 2u, 2u)) & 1023u;
                    const uint suc = ((sub << 2) | extract_bits(wu, b0 + 4u, 2u)) & 1023u;
                    const uint sud = ((suc << 2) | extract_bits(wu, b0 + 6u, 2u)) & 1023u;
                    stu = sud;

                    const uint sga = ((stg << 2) | extract_bits(wg, b0 + 0u, 2u)) & 1023u;
                    const uint sgb = ((sga << 2) | extract_bits(wg, b0 + 2u, 2u)) & 1023u;
                    const uint sgc = ((sgb << 2) | extract_bits(wg, b0 + 4u, 2u)) & 1023u;
                    const uint sgd = ((sgc << 2) | extract_bits(wg, b0 + 6u, 2u)) & 1023u;
                    stg = sgd;

                    const float4 cu = float4(s_cb_up[sua], s_cb_up[sub], s_cb_up[suc], s_cb_up[sud]);
                    const float4 cg = float4(s_cb_gt[sga], s_cb_gt[sgb], s_cb_gt[sgc], s_cb_gt[sgd]);
                    gsu = fma(xv, cu, gsu);
                    gsg = fma(xv, cg, gsg);
                }
            }
            au = fma(scu, (gsu.x + gsu.y) + (gsu.z + gsu.w), au);
            ag = fma(scg, (gsg.x + gsg.y) + (gsg.z + gsg.w), ag);
        }

        const int gr_base = e * args.d_out;
        if (args.up_has_csr != 0) {
            float cu = 0.0f;
            const int p0 = up_csr_rp[gr_base + r0], p1 = up_csr_rp[gr_base + r0 + 1];
            if (args.up_csr_f16 != 0) {
                device const half * vf16 = (device const half *) up_csr_val;
                for (int p = p0 + sub_lane; p < p1; p += SUB) { cu = fma(float(vf16[p]), s_x[up_csr_ci[p]], cu); }
            } else {
                device const float * vf32 = (device const float *) up_csr_val;
                for (int p = p0 + sub_lane; p < p1; p += SUB) { cu = fma(vf32[p], s_x[up_csr_ci[p]], cu); }
            }
            au += cu;
        }
        if (args.gt_has_csr != 0) {
            float cg = 0.0f;
            const int p0 = gt_csr_rp[gr_base + r0], p1 = gt_csr_rp[gr_base + r0 + 1];
            if (args.gt_csr_f16 != 0) {
                device const half * vf16 = (device const half *) gt_csr_val;
                for (int p = p0 + sub_lane; p < p1; p += SUB) { cg = fma(float(vf16[p]), s_x[gt_csr_ci[p]], cg); }
            } else {
                device const float * vf32 = (device const float *) gt_csr_val;
                for (int p = p0 + sub_lane; p < p1; p += SUB) { cg = fma(vf32[p], s_x[gt_csr_ci[p]], cg); }
            }
            ag += cg;
        }

        FOR_UNROLL (ushort off = SUB >> 1; off > 0; off >>= 1) {
            au += simd_shuffle_xor(au, off);
            ag += simd_shuffle_xor(ag, off);
        }
        if (sub_lane == 0) {
            if (args.up_has_bias != 0) {
                device const float * ub = (device const float *)(up_bias + uint64_t(e) * args.up_nb_b1);
                au += ub[r0];
            }
            if (args.gt_has_bias != 0) {
                device const float * gb = (device const float *)(gt_bias + uint64_t(e) * args.gt_nb_b1);
                ag += gb[r0];
            }
        }
        u_val = au;
        g_val = ag;
    } else {
        const int rr1[1] = { r0 };
        float se_tmp[1];
        if (se_slot_up >= 0) {
            qtip_se_dot_rows<SUB, 1>(
                up_se_w + uint64_t(se_slot_up) * args.up_nb_se2, args.up_nb_se1, args.up_se_type,
                s_x, args.d_in, rr1, sub_lane, se_tmp);
            u_val = se_tmp[0];
        } else {
            device const float * ub = (args.up_has_bias != 0) ? (device const float *)(up_bias + uint64_t(e) * args.up_nb_b1) : nullptr;
            u_val = qtip_r2_row1_l10_single<SUB>(
                up_packed + uint64_t(e) * args.up_nb_p2, args.up_nb_p1,
                up_scales + uint64_t(e) * args.up_nb_s2, args.up_nb_s1,
                up_init   + uint64_t(e) * args.up_nb_st2, args.up_nb_st1,
                s_cb_up, s_x, args.d_in, args.d_out, args.group_size, e, r0, sub_lane,
                args.up_has_csr, args.up_csr_f16, up_csr_rp, up_csr_ci, up_csr_val,
                args.up_has_bias, ub);
        }
        if (se_slot_gt >= 0) {
            qtip_se_dot_rows<SUB, 1>(
                gt_se_w + uint64_t(se_slot_gt) * args.gt_nb_se2, args.gt_nb_se1, args.gt_se_type,
                s_x, args.d_in, rr1, sub_lane, se_tmp);
            g_val = se_tmp[0];
        } else {
            device const float * gb = (args.gt_has_bias != 0) ? (device const float *)(gt_bias + uint64_t(e) * args.gt_nb_b1) : nullptr;
            g_val = qtip_r2_row1_l10_single<SUB>(
                gt_packed + uint64_t(e) * args.gt_nb_p2, args.gt_nb_p1,
                gt_scales + uint64_t(e) * args.gt_nb_s2, args.gt_nb_s1,
                gt_init   + uint64_t(e) * args.gt_nb_st2, args.gt_nb_st1,
                s_cb_gt, s_x, args.d_in, args.d_out, args.group_size, e, r0, sub_lane,
                args.gt_has_csr, args.gt_csr_f16, gt_csr_rp, gt_csr_ci, gt_csr_val,
                args.gt_has_bias, gb);
        }
    }

    if (sub_lane == 0) {
        dst_row[r0] = (g_val / (1.0f + exp(-g_val))) * u_val;
    }
}

typedef decltype(kernel_qtip_r2_gate_up_swiglu<2>) kernel_qtip_r2_gate_up_swiglu_t;
template [[host_name("kernel_qtip_r2_gate_up_swiglu_sw2")]]  kernel kernel_qtip_r2_gate_up_swiglu_t kernel_qtip_r2_gate_up_swiglu<2>;
template [[host_name("kernel_qtip_r2_gate_up_swiglu_sw4")]]  kernel kernel_qtip_r2_gate_up_swiglu_t kernel_qtip_r2_gate_up_swiglu<4>;
template [[host_name("kernel_qtip_r2_gate_up_swiglu_sw8")]]  kernel kernel_qtip_r2_gate_up_swiglu_t kernel_qtip_r2_gate_up_swiglu<8>;
template [[host_name("kernel_qtip_r2_gate_up_swiglu_sw16")]] kernel kernel_qtip_r2_gate_up_swiglu_t kernel_qtip_r2_gate_up_swiglu<16>;
template [[host_name("kernel_qtip_r2_gate_up_swiglu_sw32")]] kernel kernel_qtip_r2_gate_up_swiglu_t kernel_qtip_r2_gate_up_swiglu<32>;

// QTIP R=4 helpers: each uint32_t holds 8 4-bit nibbles LSB-first.
// For any L <= 12, the trellis state entering word w > 0 within a group depends ONLY on the last 3 nibbles of word w - 1.
static inline uint qtip_r4_state_from_prev_word(uint prev, uint state_mask) {
    uint st = (prev >> 20u) & 0xFu;
    st = (st << 4u) | ((prev >> 24u) & 0xFu);
    st = (st << 4u) | ((prev >> 28u) & 0xFu);
    return st & state_mask;
}

static inline float4 qtip_r4_word_fma_tg(
        uint                      word,
        uint                      st,
        uint                      state_mask,
        threadgroup const float * s_cb,
        float4                    x_lo,
        float4                    x_hi,
        float4                    gs) {
    const uint s0 = ((st << 4u) | extract_bits(word,  0u, 4u)) & state_mask;
    const uint s1 = ((s0 << 4u) | extract_bits(word,  4u, 4u)) & state_mask;
    const uint s2 = ((s1 << 4u) | extract_bits(word,  8u, 4u)) & state_mask;
    const uint s3 = ((s2 << 4u) | extract_bits(word, 12u, 4u)) & state_mask;
    const uint s4 = ((s3 << 4u) | extract_bits(word, 16u, 4u)) & state_mask;
    const uint s5 = ((s4 << 4u) | extract_bits(word, 20u, 4u)) & state_mask;
    const uint s6 = ((s5 << 4u) | extract_bits(word, 24u, 4u)) & state_mask;
    const uint s7 = ((s6 << 4u) | extract_bits(word, 28u, 4u)) & state_mask;
    gs = fma(x_lo, float4(s_cb[s0], s_cb[s1], s_cb[s2], s_cb[s3]), gs);
    gs = fma(x_hi, float4(s_cb[s4], s_cb[s5], s_cb[s6], s_cb[s7]), gs);
    return gs;
}

static inline float4 qtip_r4_word_fma_dev(
        uint                 word,
        uint                 st,
        uint                 state_mask,
        device const float * s_cb,
        float4               x_lo,
        float4               x_hi,
        float4               gs) {
    const uint s0 = ((st << 4u) | extract_bits(word,  0u, 4u)) & state_mask;
    const uint s1 = ((s0 << 4u) | extract_bits(word,  4u, 4u)) & state_mask;
    const uint s2 = ((s1 << 4u) | extract_bits(word,  8u, 4u)) & state_mask;
    const uint s3 = ((s2 << 4u) | extract_bits(word, 12u, 4u)) & state_mask;
    const uint s4 = ((s3 << 4u) | extract_bits(word, 16u, 4u)) & state_mask;
    const uint s5 = ((s4 << 4u) | extract_bits(word, 20u, 4u)) & state_mask;
    const uint s6 = ((s5 << 4u) | extract_bits(word, 24u, 4u)) & state_mask;
    const uint s7 = ((s6 << 4u) | extract_bits(word, 28u, 4u)) & state_mask;
    gs = fma(x_lo, float4(s_cb[s0], s_cb[s1], s_cb[s2], s_cb[s3]), gs);
    gs = fma(x_hi, float4(s_cb[s4], s_cb[s5], s_cb[s6], s_cb[s7]), gs);
    return gs;
}

// 4-row lockstep L<=10 R=4 decode kernel with shared s_cb + s_x (<= 32 KiB), coalesced uint32 loads,
// sub-group word slicing (keeps all SUB lanes active even when n_groups=8, words_per_group=32),
// and inline SpQR CSR + lb.bias + Q4_K/Q8_0/F16/F32 Super-Expert bypass in a single dispatch.
template <int SUB, int BLOCK_THREADS = 128>
kernel void kernel_qtip_r4_mv_row4_l10(
        constant ggml_metal_kargs_qtip & args,
        device const char    * packed_buf,
        device const char    * scales_buf,
        device const char    * init_buf,
        device const float   * codebook,
        device const char    * x_buf,
        device const char    * ids_buf,
        device const char    * bias_buf,
        device       char    * dst_buf,
        device const int32_t * csr_rp,
        device const int32_t * csr_ci,
        device const char    * csr_val,
        device const int32_t * se_ids,
        device const char    * se_weights,
        threadgroup  float   * smem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    constexpr int SUBS_PER_TG = BLOCK_THREADS / SUB;
    constexpr int ROWS_PER_TG = SUBS_PER_TG * 4;

    const int pair = int(tgpig.y);
    if (pair >= args.n_pairs) {
        return;
    }

    const int sub_id   = int(tiitg) / SUB;
    const int sub_lane = int(tiitg) & (SUB - 1);
    const int r0       = int(tgpig.x) * ROWS_PER_TG + sub_id * 4;

    int e = 0;
    device const float * x_col   = nullptr;
    device       float * dst_row = nullptr;
    if (args.is_id != 0) {
        const int s = pair % args.n_used;
        const int t = pair / args.n_used;
        dst_row = (device float *)(dst_buf + uint64_t(s) * args.nb_d1 + uint64_t(t) * args.nb_d2);
        e = *(device const int32_t *)(ids_buf + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);
        if (e < 0 || e >= args.n_expert) {
            if (sub_lane == 0 && r0 < args.d_out) {
                dst_row[r0] = 0.0f;
                if (r0 + 1 < args.d_out) dst_row[r0 + 1] = 0.0f;
                if (r0 + 2 < args.d_out) dst_row[r0 + 2] = 0.0f;
                if (r0 + 3 < args.d_out) dst_row[r0 + 3] = 0.0f;
            }
            return;
        }
        const int ix1 = s % args.n_x;
        x_col = (device const float *)(x_buf + uint64_t(ix1) * args.nb_x1 + uint64_t(t) * args.nb_x2);
    } else {
        dst_row = (device float *)(dst_buf + uint64_t(pair) * args.nb_d1);
        x_col   = (device const float *)(x_buf + uint64_t(pair) * args.nb_x1);
    }

    int se_slot = -1;
    if (args.n_se > 0) {
        for (int k = 0; k < args.n_se; ++k) {
            if (se_ids[k] == e) {
                se_slot = k;
                break;
            }
        }
    }

    const int  cb_size    = 1 << args.L;
    const uint state_mask = uint(cb_size - 1);
    threadgroup float * s_cb = smem;
    threadgroup float * s_x  = smem + cb_size;

    if (se_slot < 0) {
        if (((uint64_t(codebook) & 15u) == 0u) && ((cb_size & 3) == 0)) {
            device const float4 * cb4 = (device const float4 *) codebook;
            threadgroup  float4 * sc4 = (threadgroup  float4 *) s_cb;
            for (int i = int(tiitg); i < (cb_size >> 2); i += BLOCK_THREADS) {
                sc4[i] = cb4[i];
            }
        } else {
            for (int i = int(tiitg); i < cb_size; i += BLOCK_THREADS) {
                s_cb[i] = codebook[i];
            }
        }
    }
    if (((uint64_t(x_col) & 15u) == 0u) && ((args.d_in & 3) == 0)) {
        device const float4 * x4  = (device const float4 *) x_col;
        threadgroup  float4 * sx4 = (threadgroup  float4 *) s_x;
        for (int i = int(tiitg); i < (args.d_in >> 2); i += BLOCK_THREADS) {
            sx4[i] = x4[i];
        }
    } else {
        for (int i = int(tiitg); i < args.d_in; i += BLOCK_THREADS) {
            s_x[i] = x_col[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (r0 >= args.d_out) {
        return;
    }

    const int rr0 = r0;
    const int rr1 = min(r0 + 1, args.d_out - 1);
    const int rr2 = min(r0 + 2, args.d_out - 1);
    const int rr3 = min(r0 + 3, args.d_out - 1);

    if (se_slot >= 0) {
        const int rr[4] = { rr0, rr1, rr2, rr3 };
        float se_acc[4];
        qtip_se_dot_rows<SUB, 4>(
            se_weights + uint64_t(se_slot) * args.nb_se2, args.nb_se1, args.se_type,
            s_x, args.d_in, rr, sub_lane, se_acc);
        if (sub_lane == 0) {
            dst_row[r0] = se_acc[0];
            if (r0 + 1 < args.d_out) dst_row[r0 + 1] = se_acc[1];
            if (r0 + 2 < args.d_out) dst_row[r0 + 2] = se_acc[2];
            if (r0 + 3 < args.d_out) dst_row[r0 + 3] = se_acc[3];
        }
        return;
    }

    const int n_groups        = args.d_in / args.group_size;
    const int words_per_group = args.group_size >> 3;
    device const char  * p_exp  = packed_buf + uint64_t(e) * args.nb_p2;
    device const char  * s_exp  = scales_buf + uint64_t(e) * args.nb_s2;
    device const char  * i_exp  = init_buf   + uint64_t(e) * args.nb_st2;
    device const float * bias_e = (args.has_bias != 0) ? (device const float *)(bias_buf + uint64_t(e) * args.nb_b1) : nullptr;

    device const uint   * p0 = (device const uint   *)(p_exp + uint64_t(rr0) * args.nb_p1);
    device const uint   * p1 = (device const uint   *)(p_exp + uint64_t(rr1) * args.nb_p1);
    device const uint   * p2 = (device const uint   *)(p_exp + uint64_t(rr2) * args.nb_p1);
    device const uint   * p3 = (device const uint   *)(p_exp + uint64_t(rr3) * args.nb_p1);
    device const half   * s0 = (device const half   *)(s_exp + uint64_t(rr0) * args.nb_s1);
    device const half   * s1 = (device const half   *)(s_exp + uint64_t(rr1) * args.nb_s1);
    device const half   * s2 = (device const half   *)(s_exp + uint64_t(rr2) * args.nb_s1);
    device const half   * s3 = (device const half   *)(s_exp + uint64_t(rr3) * args.nb_s1);
    device const ushort * i0 = (device const ushort *)(i_exp + uint64_t(rr0) * args.nb_st1);
    device const ushort * i1 = (device const ushort *)(i_exp + uint64_t(rr1) * args.nb_st1);
    device const ushort * i2 = (device const ushort *)(i_exp + uint64_t(rr2) * args.nb_st1);
    device const ushort * i3 = (device const ushort *)(i_exp + uint64_t(rr3) * args.nb_st1);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        const float sc0 = float(s0[g]);
        const float sc1 = float(s1[g]);
        const float sc2 = float(s2[g]);
        const float sc3 = float(s3[g]);
        const int g_off = g * words_per_group;
        threadgroup const float4 * x4 = (threadgroup const float4 *)(s_x + g * args.group_size);
        float4 gs0 = float4(0.0f);
        float4 gs1 = float4(0.0f);
        float4 gs2 = float4(0.0f);
        float4 gs3 = float4(0.0f);
        for (int base_w = 0; base_w < words_per_group; base_w += SUB) {
            const int  w      = base_w + sub_lane;
            const bool active = (w < words_per_group);
            const uint w0 = active ? p0[g_off + w] : 0u;
            const uint w1 = active ? p1[g_off + w] : 0u;
            const uint w2 = active ? p2[g_off + w] : 0u;
            const uint w3 = active ? p3[g_off + w] : 0u;
            const uint prev0 = simd_shuffle_up(w0, 1);
            const uint prev1 = simd_shuffle_up(w1, 1);
            const uint prev2 = simd_shuffle_up(w2, 1);
            const uint prev3 = simd_shuffle_up(w3, 1);
            if (active) {
                uint st0, st1, st2, st3;
                if (w == 0) {
                    st0 = uint(i0[g]) & state_mask;
                    st1 = uint(i1[g]) & state_mask;
                    st2 = uint(i2[g]) & state_mask;
                    st3 = uint(i3[g]) & state_mask;
                } else if (sub_lane > 0) {
                    st0 = qtip_r4_state_from_prev_word(prev0, state_mask);
                    st1 = qtip_r4_state_from_prev_word(prev1, state_mask);
                    st2 = qtip_r4_state_from_prev_word(prev2, state_mask);
                    st3 = qtip_r4_state_from_prev_word(prev3, state_mask);
                } else {
                    st0 = qtip_r4_state_from_prev_word(p0[g_off + w - 1], state_mask);
                    st1 = qtip_r4_state_from_prev_word(p1[g_off + w - 1], state_mask);
                    st2 = qtip_r4_state_from_prev_word(p2[g_off + w - 1], state_mask);
                    st3 = qtip_r4_state_from_prev_word(p3[g_off + w - 1], state_mask);
                }
                const float4 x_lo = x4[w * 2 + 0];
                const float4 x_hi = x4[w * 2 + 1];
                gs0 = qtip_r4_word_fma_tg(w0, st0, state_mask, s_cb, x_lo, x_hi, gs0);
                gs1 = qtip_r4_word_fma_tg(w1, st1, state_mask, s_cb, x_lo, x_hi, gs1);
                gs2 = qtip_r4_word_fma_tg(w2, st2, state_mask, s_cb, x_lo, x_hi, gs2);
                gs3 = qtip_r4_word_fma_tg(w3, st3, state_mask, s_cb, x_lo, x_hi, gs3);
            }
        }
        acc0 = fma(sc0, (gs0.x + gs0.y) + (gs0.z + gs0.w), acc0);
        acc1 = fma(sc1, (gs1.x + gs1.y) + (gs1.z + gs1.w), acc1);
        acc2 = fma(sc2, (gs2.x + gs2.y) + (gs2.z + gs2.w), acc2);
        acc3 = fma(sc3, (gs3.x + gs3.y) + (gs3.z + gs3.w), acc3);
    }

    if (args.has_csr != 0) {
        const int gr_base = (args.is_id != 0) ? (e * args.d_out) : 0;
        const int rrs[4]  = { rr0, rr1, rr2, rr3 };
        float csr_acc[4]  = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (args.csr_val_f16 != 0) {
            device const half * vf16 = (device const half *) csr_val;
            FOR_UNROLL (int k = 0; k < 4; ++k) {
                const int rp0 = csr_rp[gr_base + rrs[k]];
                const int rp1 = csr_rp[gr_base + rrs[k] + 1];
                for (int p = rp0 + sub_lane; p < rp1; p += SUB) {
                    csr_acc[k] = fma(float(vf16[p]), s_x[csr_ci[p]], csr_acc[k]);
                }
            }
        } else {
            device const float * vf32 = (device const float *) csr_val;
            FOR_UNROLL (int k = 0; k < 4; ++k) {
                const int rp0 = csr_rp[gr_base + rrs[k]];
                const int rp1 = csr_rp[gr_base + rrs[k] + 1];
                for (int p = rp0 + sub_lane; p < rp1; p += SUB) {
                    csr_acc[k] = fma(vf32[p], s_x[csr_ci[p]], csr_acc[k]);
                }
            }
        }
        acc0 += csr_acc[0];
        acc1 += csr_acc[1];
        acc2 += csr_acc[2];
        acc3 += csr_acc[3];
    }

    FOR_UNROLL (ushort off = SUB >> 1; off > 0; off >>= 1) {
        acc0 += simd_shuffle_xor(acc0, off);
        acc1 += simd_shuffle_xor(acc1, off);
        acc2 += simd_shuffle_xor(acc2, off);
        acc3 += simd_shuffle_xor(acc3, off);
    }
    if (sub_lane == 0) {
        if (bias_e != nullptr) {
            acc0 += bias_e[rr0];
            acc1 += bias_e[rr1];
            acc2 += bias_e[rr2];
            acc3 += bias_e[rr3];
        }
        dst_row[r0] = acc0;
        if (r0 + 1 < args.d_out) dst_row[r0 + 1] = acc1;
        if (r0 + 2 < args.d_out) dst_row[r0 + 2] = acc2;
        if (r0 + 3 < args.d_out) dst_row[r0 + 3] = acc3;
    }
}

typedef decltype(kernel_qtip_r4_mv_row4_l10<2, 64>) kernel_qtip_r4_mv_row4_l10_t;
template [[host_name("kernel_qtip_r4_mv_row4_l10_sw2")]]  kernel kernel_qtip_r4_mv_row4_l10_t kernel_qtip_r4_mv_row4_l10<2, 64>;
template [[host_name("kernel_qtip_r4_mv_row4_l10_sw4")]]  kernel kernel_qtip_r4_mv_row4_l10_t kernel_qtip_r4_mv_row4_l10<4, 128>;
template [[host_name("kernel_qtip_r4_mv_row4_l10_sw8")]]  kernel kernel_qtip_r4_mv_row4_l10_t kernel_qtip_r4_mv_row4_l10<8, 128>;
template [[host_name("kernel_qtip_r4_mv_row4_l10_sw16")]] kernel kernel_qtip_r4_mv_row4_l10_t kernel_qtip_r4_mv_row4_l10<16, 128>;
template [[host_name("kernel_qtip_r4_mv_row4_l10_sw32")]] kernel kernel_qtip_r4_mv_row4_l10_t kernel_qtip_r4_mv_row4_l10<32, 128>;

// Helper: 1-row QTIP L=10 R=4 + optional CSR + reduction + optional bias for single projection inside Gate+Up+SwiGLU.
template <int SUB>
static inline float qtip_r4_row1_l10_single(
        device const char       * p_exp,  uint64_t nb_p1,
        device const char       * s_exp,  uint64_t nb_s1,
        device const char       * i_exp,  uint64_t nb_st1,
        device const float      * s_cb,
        threadgroup const float * s_x,
        int                       d_in,
        int                       d_out,
        int                       group_size,
        int                       e,
        int                       r,
        int                       sub_lane,
        int                       has_csr,
        int                       csr_f16,
        device const int32_t    * csr_rp,
        device const int32_t    * csr_ci,
        device const char       * csr_val,
        int                       has_bias,
        device const float      * bias_e) {
    const int n_groups        = d_in / group_size;
    const int words_per_group = group_size >> 3;
    device const uint   * p0 = (device const uint   *)(p_exp + uint64_t(r) * nb_p1);
    device const half   * s0 = (device const half   *)(s_exp + uint64_t(r) * nb_s1);
    device const ushort * i0 = (device const ushort *)(i_exp + uint64_t(r) * nb_st1);

    float acc0 = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        const float sc0 = float(s0[g]);
        const int g_off = g * words_per_group;
        threadgroup const float4 * x4 = (threadgroup const float4 *)(s_x + g * group_size);
        float4 gs0 = float4(0.0f);
        for (int base_w = 0; base_w < words_per_group; base_w += SUB) {
            const int  w      = base_w + sub_lane;
            const bool active = (w < words_per_group);
            const uint w0     = active ? p0[g_off + w] : 0u;
            const uint prev0  = simd_shuffle_up(w0, 1);
            if (active) {
                uint st0;
                if (w == 0) {
                    st0 = uint(i0[g]) & 1023u;
                } else if (sub_lane > 0) {
                    st0 = qtip_r4_state_from_prev_word(prev0, 1023u);
                } else {
                    st0 = qtip_r4_state_from_prev_word(p0[g_off + w - 1], 1023u);
                }
                const float4 x_lo = x4[w * 2 + 0];
                const float4 x_hi = x4[w * 2 + 1];
                gs0 = qtip_r4_word_fma_dev(w0, st0, 1023u, s_cb, x_lo, x_hi, gs0);
            }
        }
        acc0 = fma(sc0, (gs0.x + gs0.y) + (gs0.z + gs0.w), acc0);
    }

    if (has_csr != 0) {
        const int gr_base = e * d_out;
        float ca0 = 0.0f;
        const int p00 = csr_rp[gr_base + r], p01 = csr_rp[gr_base + r + 1];
        if (csr_f16 != 0) {
            device const half * vf16 = (device const half *) csr_val;
            for (int p = p00 + sub_lane; p < p01; p += SUB) { ca0 = fma(float(vf16[p]), s_x[csr_ci[p]], ca0); }
        } else {
            device const float * vf32 = (device const float *) csr_val;
            for (int p = p00 + sub_lane; p < p01; p += SUB) { ca0 = fma(vf32[p], s_x[csr_ci[p]], ca0); }
        }
        acc0 += ca0;
    }

    FOR_UNROLL (ushort off = SUB >> 1; off > 0; off >>= 1) {
        acc0 += simd_shuffle_xor(acc0, off);
    }
    if (sub_lane == 0 && has_bias != 0) {
        acc0 += bias_e[r];
    }
    return acc0;
}

// Fused QTIP R=4 L=10 MoE Gate + Up + SwiGLU kernel (supports optional CSR, lb.bias, and Q4_K/Q8_0/F16/F32 SE bypass).
// Lockstep 2-stream (up[r0] + gate[r0]) with sub-group word slicing + coalesced uint32 loads.
template <int SUB>
kernel void kernel_qtip_r4_gate_up_swiglu(
        constant ggml_metal_kargs_qtip_gate_up & args,
        device const char    * x_buf,
        device const char    * ids_buf,
        device       char    * dst_buf,
        device const char    * up_packed,
        device const char    * up_scales,
        device const char    * up_init,
        device const float   * up_cb,
        device const char    * up_bias,
        device const int32_t * up_csr_rp,
        device const int32_t * up_csr_ci,
        device const char    * up_csr_val,
        device const int32_t * up_se_ids,
        device const char    * up_se_w,
        device const char    * gt_packed,
        device const char    * gt_scales,
        device const char    * gt_init,
        device const float   * gt_cb,
        device const char    * gt_bias,
        device const int32_t * gt_csr_rp,
        device const int32_t * gt_csr_ci,
        device const char    * gt_csr_val,
        device const int32_t * gt_se_ids,
        device const char    * gt_se_w,
        threadgroup  float   * smem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    constexpr int BLOCK_THREADS = 128;
    constexpr int SUBS_PER_TG   = BLOCK_THREADS / SUB;
    constexpr int ROWS_PER_TG   = SUBS_PER_TG;

    const int pair = int(tgpig.y);
    if (pair >= args.n_pairs) {
        return;
    }

    const int sub_id   = int(tiitg) / SUB;
    const int sub_lane = int(tiitg) & (SUB - 1);
    const int r0       = int(tgpig.x) * ROWS_PER_TG + sub_id;

    const int s = pair % args.n_used;
    const int t = pair / args.n_used;
    device float * dst_row = (device float *)(dst_buf + uint64_t(s) * args.nb_d1 + uint64_t(t) * args.nb_d2);
    const int e = *(device const int32_t *)(ids_buf + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);
    if (e < 0 || e >= args.n_expert) {
        if (sub_lane == 0 && r0 < args.d_out) {
            dst_row[r0] = 0.0f;
        }
        return;
    }

    const int ix1 = s % args.n_x;
    device const float * x_col = (device const float *)(x_buf + uint64_t(ix1) * args.nb_x1 + uint64_t(t) * args.nb_x2);

    int se_slot_up = -1;
    if (args.up_n_se > 0) {
        for (int k = 0; k < args.up_n_se; ++k) {
            if (up_se_ids[k] == e) { se_slot_up = k; break; }
        }
    }
    int se_slot_gt = -1;
    if (args.gt_n_se > 0) {
        for (int k = 0; k < args.gt_n_se; ++k) {
            if (gt_se_ids[k] == e) { se_slot_gt = k; break; }
        }
    }

    threadgroup float  * s_x     = smem;
    device const float * s_cb_up = up_cb;
    device const float * s_cb_gt = gt_cb;

    if (((uint64_t(x_col) & 15u) == 0u) && ((args.d_in & 3) == 0)) {
        device const float4 * x4  = (device const float4 *) x_col;
        threadgroup  float4 * sx4 = (threadgroup  float4 *) s_x;
        for (int i = int(tiitg); i < (args.d_in >> 2); i += BLOCK_THREADS) { sx4[i] = x4[i]; }
    } else {
        for (int i = int(tiitg); i < args.d_in; i += BLOCK_THREADS) { s_x[i] = x_col[i]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (r0 >= args.d_out) {
        return;
    }

    float u_val = 0.0f, g_val = 0.0f;

    if (se_slot_up < 0 && se_slot_gt < 0) {
        const int n_groups        = args.d_in / args.group_size;
        const int words_per_group = args.group_size >> 3;
        device const char  * up_p = up_packed + uint64_t(e) * args.up_nb_p2;
        device const char  * up_s = up_scales + uint64_t(e) * args.up_nb_s2;
        device const char  * up_i = up_init   + uint64_t(e) * args.up_nb_st2;
        device const char  * gt_p = gt_packed + uint64_t(e) * args.gt_nb_p2;
        device const char  * gt_s = gt_scales + uint64_t(e) * args.gt_nb_s2;
        device const char  * gt_i = gt_init   + uint64_t(e) * args.gt_nb_st2;

        device const uint   * up_p0 = (device const uint   *)(up_p + uint64_t(r0) * args.up_nb_p1);
        device const half   * up_s0 = (device const half   *)(up_s + uint64_t(r0) * args.up_nb_s1);
        device const ushort * up_i0 = (device const ushort *)(up_i + uint64_t(r0) * args.up_nb_st1);

        device const uint   * gt_p0 = (device const uint   *)(gt_p + uint64_t(r0) * args.gt_nb_p1);
        device const half   * gt_s0 = (device const half   *)(gt_s + uint64_t(r0) * args.gt_nb_s1);
        device const ushort * gt_i0 = (device const ushort *)(gt_i + uint64_t(r0) * args.gt_nb_st1);

        float au = 0.0f, ag = 0.0f;
        for (int g = 0; g < n_groups; ++g) {
            const float scu = float(up_s0[g]);
            const float scg = float(gt_s0[g]);
            const int g_off = g * words_per_group;
            threadgroup const float4 * x4 = (threadgroup const float4 *)(s_x + g * args.group_size);
            float4 gsu = float4(0.0f);
            float4 gsg = float4(0.0f);
            for (int base_w = 0; base_w < words_per_group; base_w += SUB) {
                const int  w      = base_w + sub_lane;
                const bool active = (w < words_per_group);
                const uint wu     = active ? up_p0[g_off + w] : 0u;
                const uint wg     = active ? gt_p0[g_off + w] : 0u;
                const uint prevu  = simd_shuffle_up(wu, 1);
                const uint prevg  = simd_shuffle_up(wg, 1);
                if (active) {
                    uint stu, stg;
                    if (w == 0) {
                        stu = uint(up_i0[g]) & 1023u;
                        stg = uint(gt_i0[g]) & 1023u;
                    } else if (sub_lane > 0) {
                        stu = qtip_r4_state_from_prev_word(prevu, 1023u);
                        stg = qtip_r4_state_from_prev_word(prevg, 1023u);
                    } else {
                        stu = qtip_r4_state_from_prev_word(up_p0[g_off + w - 1], 1023u);
                        stg = qtip_r4_state_from_prev_word(gt_p0[g_off + w - 1], 1023u);
                    }
                    const float4 x_lo = x4[w * 2 + 0];
                    const float4 x_hi = x4[w * 2 + 1];
                    gsu = qtip_r4_word_fma_dev(wu, stu, 1023u, s_cb_up, x_lo, x_hi, gsu);
                    gsg = qtip_r4_word_fma_dev(wg, stg, 1023u, s_cb_gt, x_lo, x_hi, gsg);
                }
            }
            au = fma(scu, (gsu.x + gsu.y) + (gsu.z + gsu.w), au);
            ag = fma(scg, (gsg.x + gsg.y) + (gsg.z + gsg.w), ag);
        }

        const int gr_base = e * args.d_out;
        if (args.up_has_csr != 0) {
            float cu = 0.0f;
            const int p0 = up_csr_rp[gr_base + r0], p1 = up_csr_rp[gr_base + r0 + 1];
            if (args.up_csr_f16 != 0) {
                device const half * vf16 = (device const half *) up_csr_val;
                for (int p = p0 + sub_lane; p < p1; p += SUB) { cu = fma(float(vf16[p]), s_x[up_csr_ci[p]], cu); }
            } else {
                device const float * vf32 = (device const float *) up_csr_val;
                for (int p = p0 + sub_lane; p < p1; p += SUB) { cu = fma(vf32[p], s_x[up_csr_ci[p]], cu); }
            }
            au += cu;
        }
        if (args.gt_has_csr != 0) {
            float cg = 0.0f;
            const int p0 = gt_csr_rp[gr_base + r0], p1 = gt_csr_rp[gr_base + r0 + 1];
            if (args.gt_csr_f16 != 0) {
                device const half * vf16 = (device const half *) gt_csr_val;
                for (int p = p0 + sub_lane; p < p1; p += SUB) { cg = fma(float(vf16[p]), s_x[gt_csr_ci[p]], cg); }
            } else {
                device const float * vf32 = (device const float *) gt_csr_val;
                for (int p = p0 + sub_lane; p < p1; p += SUB) { cg = fma(vf32[p], s_x[gt_csr_ci[p]], cg); }
            }
            ag += cg;
        }

        FOR_UNROLL (ushort off = SUB >> 1; off > 0; off >>= 1) {
            au += simd_shuffle_xor(au, off);
            ag += simd_shuffle_xor(ag, off);
        }
        if (sub_lane == 0) {
            if (args.up_has_bias != 0) {
                device const float * ub = (device const float *)(up_bias + uint64_t(e) * args.up_nb_b1);
                au += ub[r0];
            }
            if (args.gt_has_bias != 0) {
                device const float * gb = (device const float *)(gt_bias + uint64_t(e) * args.gt_nb_b1);
                ag += gb[r0];
            }
        }
        u_val = au;
        g_val = ag;
    } else {
        const int rr1[1] = { r0 };
        float se_tmp[1];
        if (se_slot_up >= 0) {
            qtip_se_dot_rows<SUB, 1>(
                up_se_w + uint64_t(se_slot_up) * args.up_nb_se2, args.up_nb_se1, args.up_se_type,
                s_x, args.d_in, rr1, sub_lane, se_tmp);
            u_val = se_tmp[0];
        } else {
            device const float * ub = (args.up_has_bias != 0) ? (device const float *)(up_bias + uint64_t(e) * args.up_nb_b1) : nullptr;
            u_val = qtip_r4_row1_l10_single<SUB>(
                up_packed + uint64_t(e) * args.up_nb_p2, args.up_nb_p1,
                up_scales + uint64_t(e) * args.up_nb_s2, args.up_nb_s1,
                up_init   + uint64_t(e) * args.up_nb_st2, args.up_nb_st1,
                s_cb_up, s_x, args.d_in, args.d_out, args.group_size, e, r0, sub_lane,
                args.up_has_csr, args.up_csr_f16, up_csr_rp, up_csr_ci, up_csr_val,
                args.up_has_bias, ub);
        }
        if (se_slot_gt >= 0) {
            qtip_se_dot_rows<SUB, 1>(
                gt_se_w + uint64_t(se_slot_gt) * args.gt_nb_se2, args.gt_nb_se1, args.gt_se_type,
                s_x, args.d_in, rr1, sub_lane, se_tmp);
            g_val = se_tmp[0];
        } else {
            device const float * gb = (args.gt_has_bias != 0) ? (device const float *)(gt_bias + uint64_t(e) * args.gt_nb_b1) : nullptr;
            g_val = qtip_r4_row1_l10_single<SUB>(
                gt_packed + uint64_t(e) * args.gt_nb_p2, args.gt_nb_p1,
                gt_scales + uint64_t(e) * args.gt_nb_s2, args.gt_nb_s1,
                gt_init   + uint64_t(e) * args.gt_nb_st2, args.gt_nb_st1,
                s_cb_gt, s_x, args.d_in, args.d_out, args.group_size, e, r0, sub_lane,
                args.gt_has_csr, args.gt_csr_f16, gt_csr_rp, gt_csr_ci, gt_csr_val,
                args.gt_has_bias, gb);
        }
    }

    if (sub_lane == 0) {
        dst_row[r0] = (g_val / (1.0f + exp(-g_val))) * u_val;
    }
}

typedef decltype(kernel_qtip_r4_gate_up_swiglu<2>) kernel_qtip_r4_gate_up_swiglu_t;
template [[host_name("kernel_qtip_r4_gate_up_swiglu_sw2")]]  kernel kernel_qtip_r4_gate_up_swiglu_t kernel_qtip_r4_gate_up_swiglu<2>;
template [[host_name("kernel_qtip_r4_gate_up_swiglu_sw4")]]  kernel kernel_qtip_r4_gate_up_swiglu_t kernel_qtip_r4_gate_up_swiglu<4>;
template [[host_name("kernel_qtip_r4_gate_up_swiglu_sw8")]]  kernel kernel_qtip_r4_gate_up_swiglu_t kernel_qtip_r4_gate_up_swiglu<8>;
template [[host_name("kernel_qtip_r4_gate_up_swiglu_sw16")]] kernel kernel_qtip_r4_gate_up_swiglu_t kernel_qtip_r4_gate_up_swiglu<16>;
template [[host_name("kernel_qtip_r4_gate_up_swiglu_sw32")]] kernel kernel_qtip_r4_gate_up_swiglu_t kernel_qtip_r4_gate_up_swiglu<32>;

// Helper: register-resident grouped QTIP R=2 accumulation across K_TOK routed tokens per expert.
template <int SUB, int K_TOK>
static inline void qtip_r2_grouped_accum_row(
        device const uint     * p_u32,
        device const half     * s_row,
        device const ushort   * i_row,
        threadgroup const float * s_cb,
        thread device const float * const (&x_ptrs)[4],
        int                     n_groups,
        int                     group_size,
        int                     words_per_group,
        uint                    state_mask,
        int                     sub_lane,
        float                   b_val,
        int                     r,
        device char           * dst_buf,
        int                     n_used,
        uint64_t                nb_d1,
        uint64_t                nb_d2,
        threadgroup const int * tile_pairs) {
    float acc[K_TOK];
    FOR_UNROLL (int k = 0; k < K_TOK; ++k) {
        acc[k] = 0.0f;
    }

    for (int g = sub_lane; g < n_groups; g += SUB) {
        const float sc   = float(s_row[g]);
        uint        st   = uint(i_row[g]) & state_mask;
        device const uint * pg = p_u32 + g * words_per_group;
        const int   goff = g * group_size;
        float gsum[K_TOK];
        FOR_UNROLL (int k = 0; k < K_TOK; ++k) {
            gsum[k] = 0.0f;
        }
        if (((words_per_group & 3) == 0) && ((uint64_t(pg) & 15u) == 0u)) {
            device const uint4 * pg4 = (device const uint4 *) pg;
            const int n4 = words_per_group >> 2;
            for (int v = 0; v < n4; ++v) {
                const uint4 wv = pg4[v];
                const uint ws[4] = { wv.x, wv.y, wv.z, wv.w };
                FOR_UNROLL (int wi = 0; wi < 4; ++wi) {
                    uint word = ws[wi];
                    const int xb = (v * 4 + wi) * 4;
                    FOR_UNROLL (int q = 0; q < 4; ++q) {
                        const uint st0 = ((st  << 2) | (word & 3u)) & state_mask; word >>= 2;
                        const uint st1 = ((st0 << 2) | (word & 3u)) & state_mask; word >>= 2;
                        const uint st2 = ((st1 << 2) | (word & 3u)) & state_mask; word >>= 2;
                        const uint st3 = ((st2 << 2) | (word & 3u)) & state_mask; word >>= 2;
                        st = st3;
                        const float w0 = s_cb[st0];
                        const float w1 = s_cb[st1];
                        const float w2 = s_cb[st2];
                        const float w3 = s_cb[st3];
                        const int x4_idx = xb + q;
                        FOR_UNROLL (int k = 0; k < K_TOK; ++k) {
                            const float4 xv = ((device const float4 *)(x_ptrs[k] + goff))[x4_idx];
                            gsum[k] = fma(xv.x, w0, gsum[k]);
                            gsum[k] = fma(xv.y, w1, gsum[k]);
                            gsum[k] = fma(xv.z, w2, gsum[k]);
                            gsum[k] = fma(xv.w, w3, gsum[k]);
                        }
                    }
                }
            }
        } else {
            for (int w = 0; w < words_per_group; ++w) {
                uint word = pg[w];
                FOR_UNROLL (int q = 0; q < 4; ++q) {
                    const uint st0 = ((st  << 2) | (word & 3u)) & state_mask; word >>= 2;
                    const uint st1 = ((st0 << 2) | (word & 3u)) & state_mask; word >>= 2;
                    const uint st2 = ((st1 << 2) | (word & 3u)) & state_mask; word >>= 2;
                    const uint st3 = ((st2 << 2) | (word & 3u)) & state_mask; word >>= 2;
                    st = st3;
                    const float w0 = s_cb[st0];
                    const float w1 = s_cb[st1];
                    const float w2 = s_cb[st2];
                    const float w3 = s_cb[st3];
                    const int x4_idx = w * 4 + q;
                    FOR_UNROLL (int k = 0; k < K_TOK; ++k) {
                        const float4 xv = ((device const float4 *)(x_ptrs[k] + goff))[x4_idx];
                        gsum[k] = fma(xv.x, w0, gsum[k]);
                        gsum[k] = fma(xv.y, w1, gsum[k]);
                        gsum[k] = fma(xv.z, w2, gsum[k]);
                        gsum[k] = fma(xv.w, w3, gsum[k]);
                    }
                }
            }
        }
        FOR_UNROLL (int k = 0; k < K_TOK; ++k) {
            acc[k] = fma(sc, gsum[k], acc[k]);
        }
    }

    FOR_UNROLL (int k = 0; k < K_TOK; ++k) {
        float v = acc[k];
        FOR_UNROLL (ushort off = SUB >> 1; off > 0; off >>= 1) {
            v += simd_shuffle_xor(v, off);
        }
        if (sub_lane == 0) {
            const int pair = tile_pairs[k];
            const int s    = pair % n_used;
            const int t    = pair / n_used;
            ((device float *)(dst_buf + uint64_t(s) * nb_d1 + uint64_t(t) * nb_d2))[r] = v + b_val;
        }
    }
}

// Expert-grouped multi-token QTIP R=2 MoE kernel for MTP verification & prefill on Metal.
// Uses cooperative 128-thread parallel ids scanning (zero serial scan bottleneck) and decodes
// each expert's weights ONCE across up to 8 routed tokens simultaneously.
template <int SUB>
kernel void kernel_qtip_r2_id_grouped(
        constant ggml_metal_kargs_qtip & args,
        device const char  * packed_buf,
        device const char  * scales_buf,
        device const char  * init_buf,
        device const float * codebook,
        device const char  * x_buf,
        device const char  * ids_buf,
        device const char  * bias_buf,
        device       char  * dst_buf,
        threadgroup  float * s_cb [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BLOCK_THREADS = 128;
    constexpr int SUBS_PER_TG   = BLOCK_THREADS / SUB;
    constexpr int ROWS_PER_SUB  = 1;
    constexpr int ROWS_PER_TG   = SUBS_PER_TG * ROWS_PER_SUB;

    const int e        = int(tgpig.y);
    const int sub_id   = int(tiitg) / SUB;
    const int sub_lane = int(tiitg) & (SUB - 1);
    const int r_base   = int(tgpig.x) * ROWS_PER_TG + sub_id;

    threadgroup int s_sg_cnt[4];
    threadgroup int s_sg_off[4];
    threadgroup int s_buf[136];
    threadgroup int s_buf_cnt;
    threadgroup int s_inv_cnt;
    threadgroup int s_inv[128];

    if (tiitg == 0) {
        s_buf_cnt = 0;
    }
    bool cb_loaded = false;

    const int  cb_size         = 1 << args.L;
    const int  n_groups        = args.d_in / args.group_size;
    const int  words_per_group = args.group_size >> 4;
    const uint state_mask      = uint(cb_size - 1);
    device const char * p_exp  = packed_buf + uint64_t(e) * args.nb_p2;
    device const char * s_exp  = scales_buf + uint64_t(e) * args.nb_s2;
    device const char * i_exp  = init_buf   + uint64_t(e) * args.nb_st2;
    device const float * bias_e = (args.has_bias != 0) ? (device const float *)(bias_buf + uint64_t(e) * args.nb_b1) : nullptr;

    for (int p0 = 0; p0 < args.n_pairs; p0 += BLOCK_THREADS) {
        const int p = p0 + int(tiitg);
        int32_t eid = -1;
        bool hit = false;
        bool inv = false;
        if (p < args.n_pairs) {
            const int s = p % args.n_used;
            const int t = p / args.n_used;
            eid = *(device const int32_t *)(ids_buf + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);
            hit = (eid == e);
            inv = (e == 0) && (eid < 0 || eid >= args.n_expert);
        }

        // Parallel compaction of matching pairs into s_buf[s_buf_cnt ..]
        const uint sg_rank = simd_prefix_exclusive_sum(uint(hit));
        const uint sg_tot  = simd_sum(uint(hit));
        if (tiisg == 0) {
            s_sg_cnt[sgitg] = int(sg_tot);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiitg == 0) {
            int acc = s_buf_cnt;
            for (int sg = 0; sg < 4; ++sg) {
                s_sg_off[sg] = acc;
                acc += s_sg_cnt[sg];
            }
            s_buf_cnt = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (hit) {
            s_buf[s_sg_off[sgitg] + int(sg_rank)] = p;
        }

        // Zero any out-of-range expert slots on expert-0 blocks in parallel
        if (e == 0) {
            const uint isg_rank = simd_prefix_exclusive_sum(uint(inv));
            const uint isg_tot  = simd_sum(uint(inv));
            if (tiisg == 0) {
                s_sg_cnt[sgitg] = int(isg_tot);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tiitg == 0) {
                int acc = 0;
                for (int sg = 0; sg < 4; ++sg) {
                    s_sg_off[sg] = acc;
                    acc += s_sg_cnt[sg];
                }
                s_inv_cnt = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (inv) {
                s_inv[s_sg_off[sgitg] + int(isg_rank)] = p;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sub_lane == 0 && s_inv_cnt > 0) {
                for (int ik = 0; ik < s_inv_cnt; ++ik) {
                    const int ip = s_inv[ik];
                    const int s  = ip % args.n_used;
                    const int t  = ip / args.n_used;
                    device float * dst_p = (device float *)(dst_buf + uint64_t(s) * args.nb_d1 + uint64_t(t) * args.nb_d2);
                    FOR_UNROLL (int ri = 0; ri < ROWS_PER_SUB; ++ri) {
                        const int r = r_base + ri * SUBS_PER_TG;
                        if (r < args.d_out) {
                            dst_p[r] = 0.0f;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool is_last = (p0 + BLOCK_THREADS >= args.n_pairs);
        const int  avail   = s_buf_cnt;
        if (avail == 0 || (!is_last && avail < 4)) {
            continue;
        }

        if (!cb_loaded) {
            if (((uint64_t(codebook) & 15u) == 0u) && ((cb_size & 3) == 0)) {
                device const float4 * cb4 = (device const float4 *) codebook;
                threadgroup  float4 * sc4 = (threadgroup  float4 *) s_cb;
                for (int i = int(tiitg); i < (cb_size >> 2); i += BLOCK_THREADS) {
                    sc4[i] = cb4[i];
                }
            } else {
                for (int i = int(tiitg); i < cb_size; i += BLOCK_THREADS) {
                    s_cb[i] = codebook[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cb_loaded = true;
        }

        const int drain_end = is_last ? avail : (avail & ~3);
        int off = 0;
        for (; off + 4 <= drain_end; off += 4) {
            device const float * x_ptrs[4];
            FOR_UNROLL (int k = 0; k < 4; ++k) {
                const int pair = s_buf[off + k];
                const int s    = pair % args.n_used;
                const int t    = pair / args.n_used;
                const int ix1  = s % args.n_x;
                x_ptrs[k] = (device const float *)(x_buf + uint64_t(ix1) * args.nb_x1 + uint64_t(t) * args.nb_x2);
            }
            const int r = r_base;
            if (r < args.d_out) {
                device const uint   * p_u32 = (device const uint   *)(p_exp + uint64_t(r) * args.nb_p1);
                device const half   * s_row = (device const half   *)(s_exp + uint64_t(r) * args.nb_s1);
                device const ushort * i_row = (device const ushort *)(i_exp + uint64_t(r) * args.nb_st1);
                const float b_val = (sub_lane == 0 && bias_e != nullptr) ? bias_e[r] : 0.0f;
                qtip_r2_grouped_accum_row<SUB, 4>(p_u32, s_row, i_row, s_cb, x_ptrs, n_groups, args.group_size, words_per_group, state_mask, sub_lane, b_val, r, dst_buf, args.n_used, args.nb_d1, args.nb_d2, s_buf + off);
            }
        }
        for (; off < drain_end; ++off) {
            const int pair = s_buf[off];
            const int s    = pair % args.n_used;
            const int t    = pair / args.n_used;
            const int ix1  = s % args.n_x;
            device const float * x_ptrs[4] = {
                (device const float *)(x_buf + uint64_t(ix1) * args.nb_x1 + uint64_t(t) * args.nb_x2),
                nullptr, nullptr, nullptr
            };
            const int r = r_base;
            if (r < args.d_out) {
                device const uint   * p_u32 = (device const uint   *)(p_exp + uint64_t(r) * args.nb_p1);
                device const half   * s_row = (device const half   *)(s_exp + uint64_t(r) * args.nb_s1);
                device const ushort * i_row = (device const ushort *)(i_exp + uint64_t(r) * args.nb_st1);
                const float b_val = (sub_lane == 0 && bias_e != nullptr) ? bias_e[r] : 0.0f;
                qtip_r2_grouped_accum_row<SUB, 1>(p_u32, s_row, i_row, s_cb, x_ptrs, n_groups, args.group_size, words_per_group, state_mask, sub_lane, b_val, r, dst_buf, args.n_used, args.nb_d1, args.nb_d2, s_buf + off);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int rem = avail - drain_end;
        if (tiitg == 0) {
            for (int k = 0; k < rem; ++k) {
                s_buf[k] = s_buf[drain_end + k];
            }
            s_buf_cnt = rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

typedef decltype(kernel_qtip_r2_id_grouped<2>) kernel_qtip_r2_id_grouped_t;
template [[host_name("kernel_qtip_r2_id_grouped_sw2")]]  kernel kernel_qtip_r2_id_grouped_t kernel_qtip_r2_id_grouped<2>;
template [[host_name("kernel_qtip_r2_id_grouped_sw4")]]  kernel kernel_qtip_r2_id_grouped_t kernel_qtip_r2_id_grouped<4>;
template [[host_name("kernel_qtip_r2_id_grouped_sw8")]]  kernel kernel_qtip_r2_id_grouped_t kernel_qtip_r2_id_grouped<8>;
template [[host_name("kernel_qtip_r2_id_grouped_sw16")]] kernel kernel_qtip_r2_id_grouped_t kernel_qtip_r2_id_grouped<16>;
template [[host_name("kernel_qtip_r2_id_grouped_sw32")]] kernel kernel_qtip_r2_id_grouped_t kernel_qtip_r2_id_grouped<32>;

#ifdef GGML_METAL_HAS_TENSOR
// QTIP Trellis VQ Metal 4 NAX prefill (BM=64, BN=64, BK=32, SRAM codebook + 4 independent execution_simdgroup)
// Threads 0..63 each own 1 row and advance trellis state across BK=32 steps while NAX multiplies 64 tokens!
kernel void kernel_qtip_mm_nax(
        constant ggml_metal_kargs_qtip & args,
        device const char  * packed_buf,
        device const char  * scales_buf,
        device const char  * init_buf,
        device const float * codebook,
        device const char  * x_buf,
        device       char  * dst_buf,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int SM = 32;
    constexpr int SN = 32;

    threadgroup half  * sa   = (threadgroup half  *)(shmem);
    threadgroup half  * sb   = (threadgroup half  *)(shmem + BM * BK * sizeof(half));
    threadgroup float * sc   = (threadgroup float *)(shmem);
    threadgroup float * s_cb = (threadgroup float *)(shmem + 16384);

    const int cb_len = 1 << args.L;
    for (int i = int(tiitg); i < cb_len; i += 128) {
        s_cb[i] = codebook[i];
    }

    const int r0  = int(tgpig.y) * BM;
    const int r1  = int(tgpig.x) * BN;
    const int nr0 = min(BM, args.d_out - r0);
    const int nr1 = min(BN, args.n_pairs - r1);
    if (nr0 <= 0 || nr1 <= 0) {
        return;
    }

    const short sg_m = sgitg & 1;
    const short sg_n = sgitg >> 1;

    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa + sg_m * SM * BK, dextents<int32_t, 2>(BK, SM));
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb + sg_n * SN * BK, dextents<int32_t, 2>(BK, SN));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(SN, SM, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();

    const int lr0 = min(int(tiitg), nr0 - 1);
    device const uchar  * p_row = (tiitg < 64) ? (device const uchar  *)(packed_buf + uint64_t(r0 + lr0) * args.nb_p1)  : nullptr;
    device const half   * s_row = (tiitg < 64) ? (device const half   *)(scales_buf + uint64_t(r0 + lr0) * args.nb_s1)  : nullptr;
    device const ushort * i_row = (tiitg < 64) ? (device const ushort *)(init_buf   + uint64_t(r0 + lr0) * args.nb_st1) : nullptr;

    const short ib0  = tiitg & 3;
    const short rb0  = tiitg >> 2;
    const short lrb0 = min(int(rb0),      nr1 - 1);
    const short lrb1 = min(int(rb0 + 32), nr1 - 1);

    const uint state_mask = (1u << uint(args.L)) - 1u;
    const uint sym_mask   = (1u << uint(args.R)) - 1u;
    uint st = 0u;
    half cur_sc = half(0.0h);

    for (int k = 0; k < args.d_in; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiitg < 64) {
            if ((k % args.group_size) == 0) {
                const int g = k / args.group_size;
                st     = uint(i_row[g]) & state_mask;
                cur_sc = s_row[g];
            }
            threadgroup half * sa_row = sa + int(tiitg) * BK;
            for (int t = 0; t < BK; ++t) {
                const int bit_pos = (k + t) * args.R;
                const int byte_i  = bit_pos >> 3;
                const int bit_off = bit_pos & 7;
                uint word = uint(p_row[byte_i]);
                if (bit_off + args.R > 8) {
                    word |= uint(p_row[byte_i + 1]) << 8u;
                }
                const uint sym = (word >> uint(bit_off)) & sym_mask;
                st = ((st << uint(args.R)) | sym) & state_mask;
                sa_row[t] = cur_sc * half(s_cb[st]);
            }
        }

        {
            const int ki = k + 8 * ib0;
            device const float4 * x0 = (device const float4 *)(x_buf + uint64_t(r1 + lrb0) * args.nb_x1) + (ki >> 2);
            device const float4 * x1 = (device const float4 *)(x_buf + uint64_t(r1 + lrb1) * args.nb_x1) + (ki >> 2);
            threadgroup half4 * d0 = (threadgroup half4 *)(sb + rb0 * BK + 8 * ib0);
            threadgroup half4 * d1 = (threadgroup half4 *)(sb + (rb0 + 32) * BK + 8 * ib0);
            d0[0] = half4(x0[0]); d0[1] = half4(x0[1]);
            d1[0] = half4(x1[0]); d1[1] = half4(x1[1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(0, 0);
        auto sB = tB.slice(0, 0);
        mm.run(sB, sA, cT);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * sc_sg = sc + sgitg * (SM * SN);
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_sg, dextents<int32_t, 2>(SM, SN));
    cT.store(tC);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const int sr0  = r0 + sg_m * SM;
    const int sr1  = r1 + sg_n * SN;
    const int snr0 = min(SM, args.d_out - sr0);
    const int snr1 = min(SN, args.n_pairs - sr1);
    if (snr0 > 0 && snr1 > 0 && tiisg < snr0) {
        const int ri = sr0 + int(tiisg);
        for (int t = 0; t < snr1; ++t) {
            device float * dst_row = (device float *)(dst_buf + uint64_t(sr1 + t) * args.nb_d1);
            dst_row[ri] = sc_sg[t * SM + int(tiisg)];
        }
    }
}

// QTIP R=2 MoE Metal 4 NAX tensor-core prefill kernel (BM=64, BN=64, BK=32).
// Compacts routed (slot, token) pairs per expert in parallel across 128 threads,
// decodes each active expert's weights ONCE per 64-token chunk via fast R=2 uint32 bit-shifts,
// and runs 4 independent execution_simdgroup NAX matmul2d tiles with fused optional lb.bias.
kernel void kernel_qtip_r2_id_nax(
        constant ggml_metal_kargs_qtip & args,
        device const char  * packed_buf,
        device const char  * scales_buf,
        device const char  * init_buf,
        device const float * codebook,
        device const char  * x_buf,
        device const char  * ids_buf,
        device const char  * bias_buf,
        device       char  * dst_buf,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BLOCK_THREADS = 128;
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int SM = 32;
    constexpr int SN = 32;

    const int e   = int(tgpig.y);
    const int r0  = int(tgpig.x) * BM;
    const int nr0 = min(BM, args.d_out - r0);
    if (nr0 <= 0) {
        return;
    }

    threadgroup half  * sa   = (threadgroup half  *)(shmem);
    threadgroup half  * sb   = (threadgroup half  *)(shmem + BM * BK * sizeof(half));
    threadgroup float * sc   = (threadgroup float *)(shmem);
    threadgroup half  * s_cb = (threadgroup half  *)(shmem + 16384);

    threadgroup int s_sg_cnt[4];
    threadgroup int s_sg_off[4];
    threadgroup int s_buf[192];
    threadgroup int s_buf_cnt;
    threadgroup int s_inv_cnt;
    threadgroup int s_inv[128];

    if (tiitg == 0) {
        s_buf_cnt = 0;
    }
    bool cb_loaded = false;

    const int  cb_size    = 1 << args.L;
    const uint state_mask = uint(cb_size - 1);
    const short sg_m2     = sgitg & 1;
    const short sg_n2     = sgitg >> 1;

    device const char  * p_exp  = packed_buf + uint64_t(e) * args.nb_p2;
    device const char  * s_exp  = scales_buf + uint64_t(e) * args.nb_s2;
    device const char  * i_exp  = init_buf   + uint64_t(e) * args.nb_st2;
    device const float * bias_e = (args.has_bias != 0) ? (device const float *)(bias_buf + uint64_t(e) * args.nb_b1) : nullptr;

    const int lr0 = min(int(tiitg), nr0 - 1);
    device const uint   * p_u32 = (device const uint   *)(p_exp + uint64_t(r0 + lr0) * args.nb_p1);
    device const half   * s_row = (device const half   *)(s_exp + uint64_t(r0 + lr0) * args.nb_s1);
    device const ushort * i_row = (device const ushort *)(i_exp + uint64_t(r0 + lr0) * args.nb_st1);

    // 4x1 mode (n_chunk <= 32): each simdgroup owns 32 rows x 32 tokens (zero idle simdgroups!)
    auto tA_4x1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa + sgitg * SM * BK, dextents<int32_t, 2>(BK, SM));
    auto tB_4x1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb, dextents<int32_t, 2>(BK, SN));
    // 2x2 dual-tile mode (n_chunk > 32): each simdgroup owns 64 rows (2x32) x 32 tokens, decoding sa ONCE per 64 tokens!
    auto tA_2x2_0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa + (sg_m2 * 2 + 0) * SM * BK, dextents<int32_t, 2>(BK, SM));
    auto tA_2x2_1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa + (sg_m2 * 2 + 1) * SM * BK, dextents<int32_t, 2>(BK, SM));
    auto tB_2x2   = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb + sg_n2 * SN * BK, dextents<int32_t, 2>(BK, SN));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(SN, SM, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroup> mm0;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(SN, SM, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm;

    const short ib0 = tiitg & 3;
    const short rb0 = tiitg >> 2;

    for (int p0 = 0; p0 < args.n_pairs; p0 += BLOCK_THREADS) {
        const int p = p0 + int(tiitg);
        bool hit = false;
        bool inv = false;
        if (p < args.n_pairs) {
            const int s = p % args.n_used;
            const int t = p / args.n_used;
            const int32_t eid = *(device const int32_t *)(ids_buf + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);
            hit = (eid == e);
            inv = (e == 0) && (eid < 0 || eid >= args.n_expert);
        }

        const uint sg_rank = simd_prefix_exclusive_sum(uint(hit));
        const uint sg_tot  = simd_sum(uint(hit));
        if (tiisg == 0) {
            s_sg_cnt[sgitg] = int(sg_tot);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiitg == 0) {
            int acc = s_buf_cnt;
            for (int sg = 0; sg < 4; ++sg) {
                s_sg_off[sg] = acc;
                acc += s_sg_cnt[sg];
            }
            s_buf_cnt = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (hit) {
            s_buf[s_sg_off[sgitg] + int(sg_rank)] = p;
        }

        if (e == 0) {
            const uint isg_rank = simd_prefix_exclusive_sum(uint(inv));
            const uint isg_tot  = simd_sum(uint(inv));
            if (tiisg == 0) {
                s_sg_cnt[sgitg] = int(isg_tot);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tiitg == 0) {
                int acc = 0;
                for (int sg = 0; sg < 4; ++sg) {
                    s_sg_off[sg] = acc;
                    acc += s_sg_cnt[sg];
                }
                s_inv_cnt = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (inv) {
                s_inv[s_sg_off[sgitg] + int(isg_rank)] = p;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (s_inv_cnt > 0 && int(tiitg) < nr0) {
                for (int ik = 0; ik < s_inv_cnt; ++ik) {
                    const int ip = s_inv[ik];
                    const int s  = ip % args.n_used;
                    const int t  = ip / args.n_used;
                    device float * dst_p = (device float *)(dst_buf + uint64_t(s) * args.nb_d1 + uint64_t(t) * args.nb_d2);
                    dst_p[r0 + int(tiitg)] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool is_last = (p0 + BLOCK_THREADS >= args.n_pairs);
        const int  avail   = s_buf_cnt;
        if (avail == 0 || (!is_last && avail < BN)) {
            continue;
        }

        if (!cb_loaded) {
            for (int i = int(tiitg); i < cb_size; i += BLOCK_THREADS) {
                s_cb[i] = half(codebook[i]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cb_loaded = true;
        }

        const int drain_end = is_last ? avail : (avail & ~(BN - 1));
        for (int off = 0; off < drain_end; off += BN) {
            const int n_chunk = min(BN, drain_end - off);
            const bool dual_n = (n_chunk > 32);
            const int p_b0    = s_buf[off + min(int(rb0),      n_chunk - 1)];
            const int p_b1    = s_buf[off + min(int(rb0 + 32), n_chunk - 1)];
            const int s_b0    = p_b0 % args.n_used;
            const int t_b0    = p_b0 / args.n_used;
            const int s_b1    = p_b1 % args.n_used;
            const int t_b1    = p_b1 / args.n_used;
            device const float * xp0 = (device const float *)(x_buf + uint64_t(s_b0 % args.n_x) * args.nb_x1 + uint64_t(t_b0) * args.nb_x2);
            device const float * xp1 = (device const float *)(x_buf + uint64_t(s_b1 % args.n_x) * args.nb_x1 + uint64_t(t_b1) * args.nb_x2);

            auto cT0 = mm.template get_destination_cooperative_tensor<decltype(tB_4x1), decltype(tA_4x1), float>();
            auto cT1 = mm.template get_destination_cooperative_tensor<decltype(tB_2x2), decltype(tA_2x2_1), float>();

            uint st     = 0u;
            half cur_sc = half(0.0h);

            for (int k = 0; k < args.d_in; k += BK) {
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // ALL 128 threads decode 128 rows in parallel using coalesced half4 stores!
                {
                    if ((k % args.group_size) == 0) {
                        const int g = k / args.group_size;
                        st     = uint(i_row[g]) & state_mask;
                        cur_sc = s_row[g];
                    }
                    const int w_base = k >> 4;
                    threadgroup half4 * sa4 = (threadgroup half4 *)(sa + int(tiitg) * BK);
                    uint word0 = p_u32[w_base + 0];
                    uint word1 = p_u32[w_base + 1];
                    FOR_UNROLL (int q = 0; q < 4; ++q) {
                        half4 v;
                        st = ((st << 2) | (word0 & 3u)) & state_mask; word0 >>= 2; v.x = cur_sc * s_cb[st];
                        st = ((st << 2) | (word0 & 3u)) & state_mask; word0 >>= 2; v.y = cur_sc * s_cb[st];
                        st = ((st << 2) | (word0 & 3u)) & state_mask; word0 >>= 2; v.z = cur_sc * s_cb[st];
                        st = ((st << 2) | (word0 & 3u)) & state_mask; word0 >>= 2; v.w = cur_sc * s_cb[st];
                        sa4[q] = v;
                    }
                    FOR_UNROLL (int q = 4; q < 8; ++q) {
                        half4 v;
                        st = ((st << 2) | (word1 & 3u)) & state_mask; word1 >>= 2; v.x = cur_sc * s_cb[st];
                        st = ((st << 2) | (word1 & 3u)) & state_mask; word1 >>= 2; v.y = cur_sc * s_cb[st];
                        st = ((st << 2) | (word1 & 3u)) & state_mask; word1 >>= 2; v.z = cur_sc * s_cb[st];
                        st = ((st << 2) | (word1 & 3u)) & state_mask; word1 >>= 2; v.w = cur_sc * s_cb[st];
                        sa4[q] = v;
                    }
                }

                {
                    const int ki = k + 8 * ib0;
                    device const float4 * x0 = (device const float4 *)(xp0 + ki);
                    threadgroup half4 * d0 = (threadgroup half4 *)(sb + rb0 * BK + 8 * ib0);
                    d0[0] = half4(x0[0]); d0[1] = half4(x0[1]);
                    if (dual_n) {
                        device const float4 * x1 = (device const float4 *)(xp1 + ki);
                        threadgroup half4 * d1 = (threadgroup half4 *)(sb + (rb0 + 32) * BK + 8 * ib0);
                        d1[0] = half4(x1[0]); d1[1] = half4(x1[1]);
                    }
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (!dual_n) {
                    auto sA = tA_4x1.slice(0, 0);
                    auto sB = tB_4x1.slice(0, 0);
                    if (k == 0) {
                        mm0.run(sB, sA, cT0);
                    } else {
                        mm.run(sB, sA, cT0);
                    }
                } else {
                    auto sB  = tB_2x2.slice(0, 0);
                    auto sA0 = tA_2x2_0.slice(0, 0);
                    auto sA1 = tA_2x2_1.slice(0, 0);
                    if (k == 0) {
                        mm0.run(sB, sA0, cT0);
                        mm0.run(sB, sA1, cT1);
                    } else {
                        mm.run(sB, sA0, cT0);
                        mm.run(sB, sA1, cT1);
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float * sc_sg = sc + sgitg * (SM * SN);
            if (!dual_n) {
                {
                    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_sg, dextents<int32_t, 2>(SM, SN));
                    cT0.store(tC);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                const int sr0  = r0 + int(sgitg) * SM;
                const int snr0 = min(SM, args.d_out - sr0);
                if (snr0 > 0 && int(tiisg) < snr0) {
                    const int   ri = sr0 + int(tiisg);
                    const float bv = (bias_e != nullptr) ? bias_e[ri] : 0.0f;
                    for (int t = 0; t < n_chunk; ++t) {
                        const int pair = s_buf[off + t];
                        const int ps   = pair % args.n_used;
                        const int pt   = pair / args.n_used;
                        device float * dst_row = (device float *)(dst_buf + uint64_t(ps) * args.nb_d1 + uint64_t(pt) * args.nb_d2);
                        dst_row[ri] = sc_sg[t * SM + int(tiisg)] + bv;
                    }
                }
            } else {
                const int sr1  = int(sg_n2) * SN;
                const int snr1 = min(SN, n_chunk - sr1);
                // Store & drain first vertical tile (rows sg_m2*64 + 0..31)
                {
                    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_sg, dextents<int32_t, 2>(SM, SN));
                    cT0.store(tC);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                {
                    const int sr0  = r0 + (int(sg_m2) * 2 + 0) * SM;
                    const int snr0 = min(SM, args.d_out - sr0);
                    if (snr0 > 0 && snr1 > 0 && int(tiisg) < snr0) {
                        const int   ri = sr0 + int(tiisg);
                        const float bv = (bias_e != nullptr) ? bias_e[ri] : 0.0f;
                        for (int t = 0; t < snr1; ++t) {
                            const int pair = s_buf[off + sr1 + t];
                            const int ps   = pair % args.n_used;
                            const int pt   = pair / args.n_used;
                            device float * dst_row = (device float *)(dst_buf + uint64_t(ps) * args.nb_d1 + uint64_t(pt) * args.nb_d2);
                            dst_row[ri] = sc_sg[t * SM + int(tiisg)] + bv;
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                // Store & drain second vertical tile (rows sg_m2*64 + 32..63) reusing sc_sg!
                {
                    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_sg, dextents<int32_t, 2>(SM, SN));
                    cT1.store(tC);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                {
                    const int sr0  = r0 + (int(sg_m2) * 2 + 1) * SM;
                    const int snr0 = min(SM, args.d_out - sr0);
                    if (snr0 > 0 && snr1 > 0 && int(tiisg) < snr0) {
                        const int   ri = sr0 + int(tiisg);
                        const float bv = (bias_e != nullptr) ? bias_e[ri] : 0.0f;
                        for (int t = 0; t < snr1; ++t) {
                            const int pair = s_buf[off + sr1 + t];
                            const int ps   = pair % args.n_used;
                            const int pt   = pair / args.n_used;
                            device float * dst_row = (device float *)(dst_buf + uint64_t(ps) * args.nb_d1 + uint64_t(pt) * args.nb_d2);
                            dst_row[ri] = sc_sg[t * SM + int(tiisg)] + bv;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const int rem = avail - drain_end;
        if (tiitg == 0) {
            for (int k = 0; k < rem; ++k) {
                s_buf[k] = s_buf[drain_end + k];
            }
            s_buf_cnt = rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline void qtip_r4_nax_drain_tile(
        threadgroup const float * sc_sg,
        threadgroup const int   * s_buf_tile,
        int                       sr0,
        int                       snr0,
        int                       snr1,
        ushort                    tiisg,
        int                       e,
        int                       se_slot,
        constant ggml_metal_kargs_qtip & args,
        device const float      * bias_e,
        device const int32_t    * csr_rp,
        device const int32_t    * csr_ci,
        device const char       * csr_val,
        device const char       * x_buf,
        device       char       * dst_buf) {
    constexpr int SM = 32;
    if (snr0 <= 0 || snr1 <= 0 || int(tiisg) >= snr0) {
        return;
    }
    const int   ri  = sr0 + int(tiisg);
    const float bv  = (se_slot < 0 && bias_e != nullptr) ? bias_e[ri] : 0.0f;
    const int   gr  = e * args.d_out + ri;
    const int   rp0 = (se_slot < 0 && args.has_csr != 0) ? csr_rp[gr]     : 0;
    const int   rp1 = (se_slot < 0 && args.has_csr != 0) ? csr_rp[gr + 1] : 0;
    for (int t = 0; t < snr1; ++t) {
        const int pair = s_buf_tile[t];
        const int ps   = pair % args.n_used;
        const int pt   = pair / args.n_used;
        float val = sc_sg[t * SM + int(tiisg)] + bv;
        if (rp0 < rp1) {
            device const float * xt = (device const float *)(x_buf + uint64_t(ps % args.n_x) * args.nb_x1 + uint64_t(pt) * args.nb_x2);
            if (args.csr_val_f16 != 0) {
                device const half * vf16 = (device const half *) csr_val;
                for (int p = rp0; p < rp1; ++p) {
                    val = fma(float(vf16[p]), xt[csr_ci[p]], val);
                }
            } else {
                device const float * vf32 = (device const float *) csr_val;
                for (int p = rp0; p < rp1; ++p) {
                    val = fma(vf32[p], xt[csr_ci[p]], val);
                }
            }
        }
        device float * dst_row = (device float *)(dst_buf + uint64_t(ps) * args.nb_d1 + uint64_t(pt) * args.nb_d2);
        dst_row[ri] = val;
    }
}

// QTIP R=4 MoE Metal 4 NAX tensor-core prefill kernel (BM=128, BN=64, BK=32).
// Compacts routed (slot, token) pairs per expert in parallel across 128 threads,
// skips cold experts, dequantizes R=4 (or Q8_0/Q4_K/F16/F32 Super-Expert bypass) directly into FP16 sa,
// multiplies via Metal 4 NAX execution_simdgroup matmul2d (4x1 half-NAX for n_chunk <= 32, 2x2 for n_chunk > 32),
// and applies fused SpQR CSR + lb.bias epilogue (skipped for Super-Experts).
// smem = 18432B (sa/sb/sc in [0..16384), half s_cb in [16384..18432)) + 1320B static = 19752B <= 32 KiB.
kernel void kernel_qtip_r4_id_nax(
        constant ggml_metal_kargs_qtip & args,
        device const char    * packed_buf,
        device const char    * scales_buf,
        device const char    * init_buf,
        device const float   * codebook,
        device const char    * x_buf,
        device const char    * ids_buf,
        device const char    * bias_buf,
        device       char    * dst_buf,
        device const int32_t * csr_rp,
        device const int32_t * csr_ci,
        device const char    * csr_val,
        device const int32_t * se_ids,
        device const char    * se_weights,
        threadgroup  char    * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BLOCK_THREADS = 128;
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int SM = 32;
    constexpr int SN = 32;

    const int e   = int(tgpig.y);
    const int r0  = int(tgpig.x) * BM;
    const int nr0 = min(BM, args.d_out - r0);
    if (nr0 <= 0) {
        return;
    }

    int se_slot = -1;
    if (args.n_se > 0) {
        for (int k = 0; k < args.n_se; ++k) {
            if (se_ids[k] == e) {
                se_slot = k;
                break;
            }
        }
    }

    threadgroup half  * sa   = (threadgroup half  *)(shmem);
    threadgroup half  * sb   = (threadgroup half  *)(shmem + BM * BK * sizeof(half));
    threadgroup float * sc   = (threadgroup float *)(shmem);
    threadgroup half  * s_cb = (threadgroup half  *)(shmem + 16384);

    threadgroup int s_sg_cnt[4];
    threadgroup int s_sg_off[4];
    threadgroup int s_buf[192];
    threadgroup int s_buf_cnt;
    threadgroup int s_inv_cnt;
    threadgroup int s_inv[128];

    if (tiitg == 0) {
        s_buf_cnt = 0;
    }
    bool cb_loaded = false;

    const int  cb_size    = 1 << args.L;
    const uint state_mask = uint(cb_size - 1);
    const short sg_m2     = sgitg & 1;
    const short sg_n2     = sgitg >> 1;

    device const char  * p_exp  = packed_buf + uint64_t(e) * args.nb_p2;
    device const char  * s_exp  = scales_buf + uint64_t(e) * args.nb_s2;
    device const char  * i_exp  = init_buf   + uint64_t(e) * args.nb_st2;
    device const float * bias_e = (args.has_bias != 0) ? (device const float *)(bias_buf + uint64_t(e) * args.nb_b1) : nullptr;

    const int lr0 = min(int(tiitg), nr0 - 1);
    device const uint   * p_u32  = (device const uint   *)(p_exp + uint64_t(r0 + lr0) * args.nb_p1);
    device const half   * s_row  = (device const half   *)(s_exp + uint64_t(r0 + lr0) * args.nb_s1);
    device const ushort * i_row  = (device const ushort *)(i_exp + uint64_t(r0 + lr0) * args.nb_st1);
    device const char   * se_row = (se_slot >= 0)
        ? (se_weights + uint64_t(se_slot) * args.nb_se2 + uint64_t(r0 + lr0) * args.nb_se1)
        : nullptr;

    // 4x1 mode (n_chunk <= 32): each simdgroup owns 32 rows x 32 tokens (zero idle simdgroups)
    auto tA_4x1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa + sgitg * SM * BK, dextents<int32_t, 2>(BK, SM));
    auto tB_4x1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb, dextents<int32_t, 2>(BK, SN));
    // 2x2 dual-tile mode (n_chunk > 32): each simdgroup owns 64 rows (2x32) x 32 tokens
    auto tA_2x2_0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa + (sg_m2 * 2 + 0) * SM * BK, dextents<int32_t, 2>(BK, SM));
    auto tA_2x2_1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa + (sg_m2 * 2 + 1) * SM * BK, dextents<int32_t, 2>(BK, SM));
    auto tB_2x2   = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb + sg_n2 * SN * BK, dextents<int32_t, 2>(BK, SN));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(SN, SM, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroup> mm0;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(SN, SM, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm;

    const short ib0 = tiitg & 3;
    const short rb0 = tiitg >> 2;

    for (int p0 = 0; p0 < args.n_pairs; p0 += BLOCK_THREADS) {
        const int p = p0 + int(tiitg);
        bool hit = false;
        bool inv = false;
        if (p < args.n_pairs) {
            const int s = p % args.n_used;
            const int t = p / args.n_used;
            const int32_t eid = *(device const int32_t *)(ids_buf + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);
            hit = (eid == e);
            inv = (e == 0) && (eid < 0 || eid >= args.n_expert);
        }

        const uint sg_rank = simd_prefix_exclusive_sum(uint(hit));
        const uint sg_tot  = simd_sum(uint(hit));
        if (tiisg == 0) {
            s_sg_cnt[sgitg] = int(sg_tot);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiitg == 0) {
            int acc = s_buf_cnt;
            for (int sg = 0; sg < 4; ++sg) {
                s_sg_off[sg] = acc;
                acc += s_sg_cnt[sg];
            }
            s_buf_cnt = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (hit) {
            s_buf[s_sg_off[sgitg] + int(sg_rank)] = p;
        }

        if (e == 0) {
            const uint isg_rank = simd_prefix_exclusive_sum(uint(inv));
            const uint isg_tot  = simd_sum(uint(inv));
            if (tiisg == 0) {
                s_sg_cnt[sgitg] = int(isg_tot);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tiitg == 0) {
                int acc = 0;
                for (int sg = 0; sg < 4; ++sg) {
                    s_sg_off[sg] = acc;
                    acc += s_sg_cnt[sg];
                }
                s_inv_cnt = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (inv) {
                s_inv[s_sg_off[sgitg] + int(isg_rank)] = p;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (s_inv_cnt > 0 && int(tiitg) < nr0) {
                for (int ik = 0; ik < s_inv_cnt; ++ik) {
                    const int ip = s_inv[ik];
                    const int s  = ip % args.n_used;
                    const int t  = ip / args.n_used;
                    device float * dst_p = (device float *)(dst_buf + uint64_t(s) * args.nb_d1 + uint64_t(t) * args.nb_d2);
                    dst_p[r0 + int(tiitg)] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool is_last = (p0 + BLOCK_THREADS >= args.n_pairs);
        const int  avail   = s_buf_cnt;
        if (avail == 0 || (!is_last && avail < BN)) {
            continue;
        }

        if (se_slot < 0 && !cb_loaded) {
            for (int i = int(tiitg); i < cb_size; i += BLOCK_THREADS) {
                s_cb[i] = half(codebook[i]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cb_loaded = true;
        }

        const int drain_end = is_last ? avail : (avail & ~(BN - 1));
        for (int off = 0; off < drain_end; off += BN) {
            const int n_chunk = min(BN, drain_end - off);
            const bool dual_n = (n_chunk > 32);
            const int p_b0    = s_buf[off + min(int(rb0),      n_chunk - 1)];
            const int p_b1    = s_buf[off + min(int(rb0 + 32), n_chunk - 1)];
            const int s_b0    = p_b0 % args.n_used;
            const int t_b0    = p_b0 / args.n_used;
            const int s_b1    = p_b1 % args.n_used;
            const int t_b1    = p_b1 / args.n_used;
            device const float * xp0 = (device const float *)(x_buf + uint64_t(s_b0 % args.n_x) * args.nb_x1 + uint64_t(t_b0) * args.nb_x2);
            device const float * xp1 = (device const float *)(x_buf + uint64_t(s_b1 % args.n_x) * args.nb_x1 + uint64_t(t_b1) * args.nb_x2);

            auto cT0 = mm.template get_destination_cooperative_tensor<decltype(tB_4x1), decltype(tA_4x1), float>();
            auto cT1 = mm.template get_destination_cooperative_tensor<decltype(tB_2x2), decltype(tA_2x2_1), float>();

            uint st     = 0u;
            half cur_sc = half(0.0h);

            for (int k = 0; k < args.d_in; k += BK) {
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // ALL 128 threads decode 128 rows x BK=32 into FP16 sa (either SE bypass or QTIP R=4)
                {
                    threadgroup half4 * sa4 = (threadgroup half4 *)(sa + int(tiitg) * BK);
                    if (se_slot >= 0) {
                        if (args.se_type == 8) { // GGML_TYPE_Q8_0 (1 block = 32 weights)
                            device const block_q8_0 * blk = (device const block_q8_0 *)(se_row) + (k >> 5);
                            const float d = float(blk->d);
                            device const int8_t * qs = blk->qs;
                            FOR_UNROLL (int q = 0; q < 8; ++q) {
                                sa4[q] = half4(d * float4(float(qs[q * 4 + 0]), float(qs[q * 4 + 1]),
                                                          float(qs[q * 4 + 2]), float(qs[q * 4 + 3])));
                            }
                        } else if (args.se_type == 12) { // GGML_TYPE_Q4_K
                            device const block_q4_K * blk = (device const block_q4_K *)(se_row) + (k >> 8);
                            const int g  = (k >> 6) & 3;
                            const int hi = (k >> 5) & 1;
                            const uchar2 sc_k = get_scale_min_k4_just2(2 * g, hi, blk->scales);
                            const float dl = float(blk->d)    * float(sc_k[0]);
                            const float ml = float(blk->dmin) * float(sc_k[1]);
                            device const uchar * qs = blk->qs + g * 32;
                            if (hi == 0) {
                                FOR_UNROLL (int q = 0; q < 8; ++q) {
                                    const float4 v = float4(float(qs[q * 4 + 0] & 0x0Fu), float(qs[q * 4 + 1] & 0x0Fu),
                                                            float(qs[q * 4 + 2] & 0x0Fu), float(qs[q * 4 + 3] & 0x0Fu));
                                    sa4[q] = half4(dl * v - ml);
                                }
                            } else {
                                FOR_UNROLL (int q = 0; q < 8; ++q) {
                                    const float4 v = float4(float(qs[q * 4 + 0] >> 4), float(qs[q * 4 + 1] >> 4),
                                                            float(qs[q * 4 + 2] >> 4), float(qs[q * 4 + 3] >> 4));
                                    sa4[q] = half4(dl * v - ml);
                                }
                            }
                        } else if (args.se_type == 1) { // GGML_TYPE_F16
                            device const half * w = (device const half *)(se_row) + k;
                            FOR_UNROLL (int q = 0; q < 8; ++q) {
                                sa4[q] = half4(w[q * 4 + 0], w[q * 4 + 1], w[q * 4 + 2], w[q * 4 + 3]);
                            }
                        } else { // GGML_TYPE_F32
                            device const float * w = (device const float *)(se_row) + k;
                            FOR_UNROLL (int q = 0; q < 8; ++q) {
                                sa4[q] = half4(half(w[q * 4 + 0]), half(w[q * 4 + 1]), half(w[q * 4 + 2]), half(w[q * 4 + 3]));
                            }
                        }
                    } else {
                        if ((k % args.group_size) == 0) {
                            const int g = k / args.group_size;
                            st     = uint(i_row[g]) & state_mask;
                            cur_sc = s_row[g];
                        }
                        const int w_base = k >> 3;
                        FOR_UNROLL (int wi = 0; wi < 4; ++wi) {
                            uint word = p_u32[w_base + wi];
                            half4 v0, v1;
                            st = ((st << 4u) | (word & 0xFu)) & state_mask; word >>= 4u; v0.x = cur_sc * s_cb[st];
                            st = ((st << 4u) | (word & 0xFu)) & state_mask; word >>= 4u; v0.y = cur_sc * s_cb[st];
                            st = ((st << 4u) | (word & 0xFu)) & state_mask; word >>= 4u; v0.z = cur_sc * s_cb[st];
                            st = ((st << 4u) | (word & 0xFu)) & state_mask; word >>= 4u; v0.w = cur_sc * s_cb[st];
                            st = ((st << 4u) | (word & 0xFu)) & state_mask; word >>= 4u; v1.x = cur_sc * s_cb[st];
                            st = ((st << 4u) | (word & 0xFu)) & state_mask; word >>= 4u; v1.y = cur_sc * s_cb[st];
                            st = ((st << 4u) | (word & 0xFu)) & state_mask; word >>= 4u; v1.z = cur_sc * s_cb[st];
                            st = ((st << 4u) | (word & 0xFu)) & state_mask;              v1.w = cur_sc * s_cb[st];
                            sa4[wi * 2 + 0] = v0;
                            sa4[wi * 2 + 1] = v1;
                        }
                    }
                }

                {
                    const int ki = k + 8 * ib0;
                    device const float4 * x0 = (device const float4 *)(xp0 + ki);
                    threadgroup half4 * d0 = (threadgroup half4 *)(sb + rb0 * BK + 8 * ib0);
                    d0[0] = half4(x0[0]); d0[1] = half4(x0[1]);
                    if (dual_n) {
                        device const float4 * x1 = (device const float4 *)(xp1 + ki);
                        threadgroup half4 * d1 = (threadgroup half4 *)(sb + (rb0 + 32) * BK + 8 * ib0);
                        d1[0] = half4(x1[0]); d1[1] = half4(x1[1]);
                    }
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (!dual_n) {
                    auto sA = tA_4x1.slice(0, 0);
                    auto sB = tB_4x1.slice(0, 0);
                    if (k == 0) {
                        mm0.run(sB, sA, cT0);
                    } else {
                        mm.run(sB, sA, cT0);
                    }
                } else {
                    auto sB  = tB_2x2.slice(0, 0);
                    auto sA0 = tA_2x2_0.slice(0, 0);
                    auto sA1 = tA_2x2_1.slice(0, 0);
                    if (k == 0) {
                        mm0.run(sB, sA0, cT0);
                        mm0.run(sB, sA1, cT1);
                    } else {
                        mm.run(sB, sA0, cT0);
                        mm.run(sB, sA1, cT1);
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float * sc_sg = sc + sgitg * (SM * SN);
            if (!dual_n) {
                {
                    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_sg, dextents<int32_t, 2>(SM, SN));
                    cT0.store(tC);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const int sr0 = r0 + int(sgitg) * SM;
                qtip_r4_nax_drain_tile(
                    sc_sg, s_buf + off, sr0, min(SM, args.d_out - sr0), n_chunk,
                    tiisg, e, se_slot, args, bias_e, csr_rp, csr_ci, csr_val, x_buf, dst_buf);
            } else {
                const int sr1  = int(sg_n2) * SN;
                const int snr1 = min(SN, n_chunk - sr1);
                {
                    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_sg, dextents<int32_t, 2>(SM, SN));
                    cT0.store(tC);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                {
                    const int sr0 = r0 + (int(sg_m2) * 2 + 0) * SM;
                    qtip_r4_nax_drain_tile(
                        sc_sg, s_buf + off + sr1, sr0, min(SM, args.d_out - sr0), snr1,
                        tiisg, e, se_slot, args, bias_e, csr_rp, csr_ci, csr_val, x_buf, dst_buf);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                {
                    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_sg, dextents<int32_t, 2>(SM, SN));
                    cT1.store(tC);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                {
                    const int sr0 = r0 + (int(sg_m2) * 2 + 1) * SM;
                    qtip_r4_nax_drain_tile(
                        sc_sg, s_buf + off + sr1, sr0, min(SM, args.d_out - sr0), snr1,
                        tiisg, e, se_slot, args, bias_e, csr_rp, csr_ci, csr_val, x_buf, dst_buf);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const int rem = avail - drain_end;
        if (tiitg == 0) {
            for (int k = 0; k < rem; ++k) {
                s_buf[k] = s_buf[drain_end + k];
            }
            s_buf_cnt = rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif

// Fused L2Clip: dst = x / clamp(sqrt(sum_rows(x^2)) * scale + bias, cmin, cmax)
// Eliminates 6-op SQR -> SUM_ROWS -> SQRT -> SCALE -> CLAMP -> DIV sequence (720 dispatches/tok on Inkling2!)
// Grid: ((nrows + 3) / 4, 1, 1), threadgroup: (32, 4, 1)
kernel void kernel_l2_clip_f32(
        constant ggml_metal_kargs_l2_clip & args,
        device const float * src,
        device       float * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int row = int(tgpig.x) * 4 + int(sgitg);
    if (row >= args.nrows) {
        return;
    }
    device const float * x = src + uint64_t(row) * uint64_t(args.ne0);
    device       float * y = dst + uint64_t(row) * uint64_t(args.ne0);
    float sum_sq = 0.0f;
    for (int i = int(tiisg); i < args.ne0; i += 32) {
        const float v = x[i];
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    const float denom = clamp(sqrt(sum_sq) * args.scale + args.bias, args.cmin, args.cmax);
    for (int i = int(tiisg); i < args.ne0; i += 32) {
        y[i] = x[i] / denom;
    }
}

// Fused Inkling2 MessageGate blend: dst = (h - fg * h) + mg * msg
// Grid: ((n + 255) / 256, 1, 1), threadgroup: (256, 1, 1)
kernel void kernel_msg_gate_blend_f32(
        constant int64_t   & n,
        device const float * h,
        device const float * fg,
        device const float * msg,
        device const float * mg,
        device       float * dst,
        uint gid [[thread_position_in_grid]]) {
    const int64_t i = int64_t(gid);
    if (i < n) {
        const float hv = h[i];
        dst[i] = (hv - fg[i] * hv) + mg[i] * msg[i];
    }
}

// Fused ADD + SCALE: dst = (a + b) * scale + bias
// Grid: ((n + 255) / 256, 1, 1), threadgroup: (256, 1, 1)
kernel void kernel_add_scale_f32(
        constant ggml_metal_kargs_add_scale & args,
        device const float * a,
        device const float * b,
        device       float * dst,
        uint gid [[thread_position_in_grid]]) {
    const int64_t i = int64_t(gid);
    if (i < args.n) {
        dst[i] = (a[i] + b[i]) * args.scale + args.bias;
    }
}

//
// GLM-5.3 mHC / DSA & DeepSeek-V4 custom ops
//

kernel void kernel_mhc_pre(
        constant ggml_metal_kargs_mhc_pre & args,
        device const float * x,
        device const char  * z,
        device const float * base,
        device const float * scale,
        device       float * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup float zsum[80];
    threadgroup float wsh[80];
    threadgroup float red[8];

    const int64_t t  = int64_t(tgpig.x);
    const int64_t hc = args.hc;
    if (hc <= 0 || hc > 8) {
        return;
    }
    const int64_t M  = (2 + hc) * hc;
    const int64_t K  = hc * args.n_embd;
    device const float * xt = x + t * K;

    if (int64_t(tid) < M) {
        float acc = *(device const float *)(z + uint64_t(t) * args.znb1 + uint64_t(tid) * sizeof(float));
        for (int64_t q = 1; q < args.n_part; ++q) {
            acc += *(device const float *)(z + uint64_t(q) * args.znb2 + uint64_t(t) * args.znb1 + uint64_t(tid) * sizeof(float));
        }
        zsum[tid] = acc;
    }

    float ss = 0.0f;
    for (int64_t i = int64_t(tid); i < K; i += 256) {
        const float v = xt[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (tiisg == 0) {
        red[sgitg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < 8; ++i) {
            s += red[i];
        }
        const float inv = 1.0f / sqrt(s / float(K) + args.rms_eps);

        threadgroup float * pre  = wsh;
        threadgroup float * post = wsh + hc;
        threadgroup float * C    = wsh + 2 * hc;
        const float s0 = scale[0];
        const float s1 = scale[1];
        const float s2 = scale[2];
        for (int64_t n = 0; n < hc; ++n) {
            pre[n]  = 1.0f / (1.0f + exp(-((zsum[n]      * inv) * s0 + base[n])))      + args.hc_eps;
            post[n] = 2.0f / (1.0f + exp(-((zsum[hc + n] * inv) * s1 + base[hc + n])));
        }
        for (int64_t i = 0; i < hc; ++i) {
            threadgroup float * row = C + i * hc;
            float mx = -INFINITY;
            for (int64_t j = 0; j < hc; ++j) {
                row[j] = (zsum[2 * hc + i * hc + j] * inv) * s2 + base[2 * hc + i * hc + j];
                mx = max(mx, row[j]);
            }
            float sum = 0.0f;
            for (int64_t j = 0; j < hc; ++j) {
                row[j] = exp(row[j] - mx);
                sum += row[j];
            }
            for (int64_t j = 0; j < hc; ++j) {
                row[j] = row[j] / sum + args.hc_eps;
            }
        }
        for (int it = 0; it < args.iters; ++it) {
            if (it > 0) {
                for (int64_t i = 0; i < hc; ++i) {
                    float sum = 0.0f;
                    for (int64_t j = 0; j < hc; ++j) sum += C[i * hc + j];
                    for (int64_t j = 0; j < hc; ++j) C[i * hc + j] /= (sum + args.hc_eps);
                }
            }
            for (int64_t j = 0; j < hc; ++j) {
                float sum = 0.0f;
                for (int64_t i = 0; i < hc; ++i) sum += C[i * hc + j];
                for (int64_t i = 0; i < hc; ++i) C[i * hc + j] /= (sum + args.hc_eps);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float * wt = dst + args.n_embd * args.n_tokens + t * M;
    if (int64_t(tid) < M) {
        wt[tid] = wsh[tid];
    }
    device float * ut = dst + t * args.n_embd;
    for (int64_t e = int64_t(tid); e < args.n_embd; e += 256) {
        float acc = 0.0f;
        for (int64_t n = 0; n < hc; ++n) {
            acc += wsh[n] * xt[n * args.n_embd + e];
        }
        ut[e] = acc;
    }
}

kernel void kernel_mhc_post(
        constant ggml_metal_kargs_mhc_post & args,
        device const float * x,
        device const char  * a,
        device const float * w,
        device       float * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]]) {
    const int64_t idx = int64_t(tgpig.x) * 256 + int64_t(tid);
    const int64_t t   = int64_t(tgpig.y);
    const int64_t n_embd = args.n_embd;
    const int64_t hc     = args.hc;
    if (idx >= n_embd * hc || t >= args.n_tokens) {
        return;
    }
    const int64_t e  = idx % n_embd;
    const int64_t j  = idx / n_embd;
    const int64_t M  = (2 + hc) * hc;
    device const float * wt = w + n_embd * args.n_tokens + t * M;
    device const float * C  = wt + 2 * hc;
    device const float * xt = x + t * hc * n_embd;
    device const float * at = (device const float *)(a + uint64_t(t) * args.anb1);
    float acc = wt[hc + j] * at[e];
    for (int64_t i = 0; i < hc; ++i) {
        acc += C[i * hc + j] * xt[i * n_embd + e];
    }
    dst[(t * hc + j) * n_embd + e] = acc;
}

kernel void kernel_dsa_idx_reduce(
        constant ggml_metal_kargs_dsa_idx_reduce & args,
        device const float * s,
        device const float * w,
        device       float * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]]) {
    const uint32_t p = tgpig.x * 256u + uint32_t(tid);
    const uint32_t t = tgpig.y;
    if (p >= args.n_pool || t >= args.n_tok) {
        return;
    }
    float acc = 0.0f;
    const uint64_t w_base = uint64_t(t) * args.n_head;
    const uint64_t s_t    = uint64_t(t) * args.n_head;
    for (uint32_t h = 0; h < args.n_head; ++h) {
        const float x = s[uint64_t(p) + uint64_t(args.n_pool) * (s_t + uint64_t(h))] * args.scale;
        acc += w[w_base + h] * max(x, 0.0f);
    }
    dst[uint64_t(t) * args.n_pool + uint64_t(p)] = acc;
}

kernel void kernel_kda_step_s128(
        constant ggml_metal_kargs_kda_step & args,
        device const char  * st,
        device const char  * qv,
        device const char  * kv,
        device const char  * vv,
        device const char  * gk,
        device const char  * bt,
        device const float * dtb,
        device const float * ah,
        device       float * dst,
        device       float * dst_state,
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint3 tpitg [[thread_position_in_threadgroup]]) {
    constexpr uint S = 128;
    const uint tx  = tpitg.x;
    const uint ty  = tpitg.y;
    const uint tid = ty * 32u + tx;
    const uint h   = tgpig.x >> 2;
    const uint blk = tgpig.x & 3u;
    const uint b   = tgpig.y;
    if (h >= args.n_head || b >= args.n_seq) {
        return;
    }
    const uint row = blk * 32u + tx;
    const uint hk  = h % args.n_head_k;
    const uint c0  = ty * 32u;

    threadgroup float sh_q[S];
    threadgroup float sh_k[S];
    threadgroup float sh_e[S];
    threadgroup float sh_red[4][32];

    // Load initial state tile once into F32 registers across all T tokens (supports F32 and F16 state).
    const uint64_t st_base = (uint64_t(b) * args.n_head + h) * (S * S) + row;
    float s_reg[32];
    if (args.s_is_f16 != 0u) {
        device const half * sp_h = (device const half *) st + st_base;
        for (uint i = 0u; i < 32u; ++i) {
            s_reg[i] = float(sp_h[(c0 + i) * S]);
        }
    } else {
        device const float * sp_f = (device const float *) st + st_base;
        for (uint i = 0u; i < 32u; ++i) {
            s_reg[i] = sp_f[(c0 + i) * S];
        }
    }

    const uint64_t s_base_offset = uint64_t(S) * args.n_head * args.n_tok * args.n_seq;

    for (uint t = 0u; t < args.n_tok; ++t) {
        device const float * qp = (device const float *) (qv + uint64_t(hk) * args.q_nb1  + uint64_t(t) * args.q_nb2  + uint64_t(b) * args.q_nb3);
        device const float * kp = (device const float *) (kv + uint64_t(hk) * args.k_nb1  + uint64_t(t) * args.k_nb2  + uint64_t(b) * args.k_nb3);
        device const float * vp = (device const float *) (vv + uint64_t(h)  * args.v_nb1  + uint64_t(t) * args.v_nb2  + uint64_t(b) * args.v_nb3);
        device const float * gp = (device const float *) (gk + uint64_t(h)  * args.gk_nb1 + uint64_t(t) * args.gk_nb2 + uint64_t(b) * args.gk_nb3);

        const float q_raw = qp[tid];
        const float k_raw = kp[tid];

        float e_scalar = 1.0f;
        if (args.scalar_g != 0u) {
            e_scalar = exp(gp[0]);
        } else {
            const float g = gp[tid];
            sh_e[tid] = args.gated != 0u
                ? exp(args.lower_bound / (1.0f + exp(ah[h] * (g + dtb[uint64_t(h) * S + tid]))))
                : exp(g);
        }

        const float qq_w = simd_sum(q_raw * q_raw);
        const float kk_w = simd_sum(k_raw * k_raw);
        if (tx == 0u) {
            sh_red[ty][0] = qq_w;
            sh_red[ty][1] = kk_w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float qq = sh_red[0][0] + sh_red[1][0] + sh_red[2][0] + sh_red[3][0];
        const float kk = sh_red[0][1] + sh_red[1][1] + sh_red[2][1] + sh_red[3][1];
        const bool  l2_clamp        = (args.l2_clamp & 1u) != 0u;
        const bool  last_state_only = (args.l2_clamp & 2u) != 0u;
        const float q_den = l2_clamp ? max(sqrt(qq), args.eps) : sqrt(qq + args.eps);
        const float k_den = l2_clamp ? max(sqrt(kk), args.eps) : sqrt(kk + args.eps);
        sh_q[tid] = q_raw * (args.scale / q_den);
        sh_k[tid] = k_raw * (1.0f / k_den);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float beta_raw = *(device const float *) (bt + uint64_t(h) * args.beta_nb0 + uint64_t(t) * args.beta_nb2 + uint64_t(b) * args.beta_nb3);
        const float beta     = 1.0f / (1.0f + exp(-beta_raw));

        float kstate_part = 0.0f;
        if (args.scalar_g != 0u) {
            for (uint i = 0u; i < 32u; ++i) {
                const uint c = c0 + i;
                const float sv = s_reg[i] * e_scalar;
                s_reg[i] = sv;
                kstate_part = fma(sv, sh_k[c], kstate_part);
            }
        } else {
            for (uint i = 0u; i < 32u; ++i) {
                const uint c = c0 + i;
                const float sv = s_reg[i] * sh_e[c];
                s_reg[i] = sv;
                kstate_part = fma(sv, sh_k[c], kstate_part);
            }
        }
        sh_red[ty][tx] = kstate_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float kstate = sh_red[0][tx] + sh_red[1][tx] + sh_red[2][tx] + sh_red[3][tx];
        const float coef   = beta * (vp[row] - kstate);

        const uint64_t bth     = (uint64_t(b) * args.n_tok + t) * args.n_head + h;
        const bool     write_s = !last_state_only || (t + 1u == args.n_tok);
        const bool     direct_s = (args.l2_clamp & 4u) != 0u;
        const uint64_t s_slot  = (last_state_only || direct_s) ? (uint64_t(b) * args.n_head + h) : bth;
        device float * o_out   = dst + bth * S;
        device float * s_out   = direct_s
            ? (dst_state + s_slot * (S * S) + row)
            : (dst + s_base_offset + s_slot * (S * S) + row);
        float out_part = 0.0f;
        for (uint i = 0u; i < 32u; ++i) {
            const uint c = c0 + i;
            const float ns = fma(coef, sh_k[c], s_reg[i]);
            s_reg[i] = ns;
            if (write_s) {
                s_out[c * S] = ns;
            }
            out_part = fma(ns, sh_q[c], out_part);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sh_red[ty][tx] = out_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ty == 0u) {
            o_out[row] = sh_red[0][tx] + sh_red[1][tx] + sh_red[2][tx] + sh_red[3][tx];
        }
        if (t + 1u < args.n_tok) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void kernel_kda_step_gen(
        constant ggml_metal_kargs_kda_step & args,
        device const char  * st,
        device const char  * qv,
        device const char  * kv,
        device const char  * vv,
        device const char  * gk,
        device const char  * bt,
        device const float * dtb,
        device const float * ah,
        device       float * dst,
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint3 tpitg [[thread_position_in_threadgroup]]) {
    const uint tid = tpitg.x;
    const uint h   = tgpig.x;
    const uint b   = tgpig.y;
    if (h >= args.n_head || b >= args.n_seq) {
        return;
    }
    const uint hk = h % args.n_head_k;

    threadgroup float sh_q[256];
    threadgroup float sh_k[256];
    threadgroup float sh_e[256];
    threadgroup float sh_red[4][2];

    const uint64_t st_base = (uint64_t(b) * args.n_head + h) * args.S_v * args.S_k;
    device const float * sp_cur_f = (device const float *) st + st_base;
    device const half  * sp_cur_h = (device const half  *) st + st_base;
    bool cur_is_f16 = (args.s_is_f16 != 0u);
    const uint64_t s_base_offset = uint64_t(args.S_v) * args.n_head * args.n_tok * args.n_seq;

    for (uint t = 0u; t < args.n_tok; ++t) {
        device const float * qp = (device const float *) (qv + uint64_t(hk) * args.q_nb1  + uint64_t(t) * args.q_nb2  + uint64_t(b) * args.q_nb3);
        device const float * kp = (device const float *) (kv + uint64_t(hk) * args.k_nb1  + uint64_t(t) * args.k_nb2  + uint64_t(b) * args.k_nb3);
        device const float * vp = (device const float *) (vv + uint64_t(h)  * args.v_nb1  + uint64_t(t) * args.v_nb2  + uint64_t(b) * args.v_nb3);
        device const float * gp = (device const float *) (gk + uint64_t(h)  * args.gk_nb1 + uint64_t(t) * args.gk_nb2 + uint64_t(b) * args.gk_nb3);

        float qq_t = 0.0f, kk_t = 0.0f;
        const float e_scalar = args.scalar_g != 0u ? exp(gp[0]) : 0.0f;
        for (uint i = tid; i < args.S_k; i += 128u) {
            const float qx = qp[i];
            const float kx = kp[i];
            sh_q[i] = qx;
            sh_k[i] = kx;
            qq_t += qx * qx;
            kk_t += kx * kx;
            if (args.scalar_g != 0u) {
                sh_e[i] = e_scalar;
            } else {
                const float g = gp[i];
                sh_e[i] = args.gated != 0u
                    ? exp(args.lower_bound / (1.0f + exp(ah[h] * (g + dtb[uint64_t(h) * args.S_k + i]))))
                    : exp(g);
            }
        }
        qq_t = simd_sum(qq_t);
        kk_t = simd_sum(kk_t);
        if ((tid & 31u) == 0u) {
            sh_red[tid >> 5][0] = qq_t;
            sh_red[tid >> 5][1] = kk_t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float qq = sh_red[0][0] + sh_red[1][0] + sh_red[2][0] + sh_red[3][0];
        const float kk = sh_red[0][1] + sh_red[1][1] + sh_red[2][1] + sh_red[3][1];
        const bool  l2_clamp        = (args.l2_clamp & 1u) != 0u;
        const bool  last_state_only = (args.l2_clamp & 2u) != 0u;
        const float qs = args.scale / (l2_clamp ? max(sqrt(qq), args.eps) : sqrt(qq + args.eps));
        const float ks = 1.0f       / (l2_clamp ? max(sqrt(kk), args.eps) : sqrt(kk + args.eps));
        for (uint i = tid; i < args.S_k; i += 128u) {
            sh_q[i] *= qs;
            sh_k[i] *= ks;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float beta_raw = *(device const float *) (bt + uint64_t(h) * args.beta_nb0 + uint64_t(t) * args.beta_nb2 + uint64_t(b) * args.beta_nb3);
        const float beta     = 1.0f / (1.0f + exp(-beta_raw));
        const uint64_t bth   = (uint64_t(b) * args.n_tok + t) * args.n_head + h;
        const uint64_t s_slot = last_state_only ? (uint64_t(b) * args.n_head + h) : bth;
        device float * o_out = dst + bth * args.S_v;
        device float * s_out = dst + s_base_offset + s_slot * args.S_v * args.S_k;

        for (uint r = tid; r < args.S_v; r += 128u) {
            float kstate = 0.0f;
            if (cur_is_f16) {
                for (uint c = 0u; c < args.S_k; ++c) {
                    kstate = fma(float(sp_cur_h[r + c * args.S_v]) * sh_e[c], sh_k[c], kstate);
                }
            } else {
                for (uint c = 0u; c < args.S_k; ++c) {
                    kstate = fma(sp_cur_f[r + c * args.S_v] * sh_e[c], sh_k[c], kstate);
                }
            }
            const float coef = beta * (vp[r] - kstate);
            float acc = 0.0f;
            if (cur_is_f16) {
                for (uint c = 0u; c < args.S_k; ++c) {
                    const float ns = fma(coef, sh_k[c], float(sp_cur_h[r + c * args.S_v]) * sh_e[c]);
                    s_out[r + c * args.S_v] = ns;
                    acc = fma(ns, sh_q[c], acc);
                }
            } else {
                for (uint c = 0u; c < args.S_k; ++c) {
                    const float ns = fma(coef, sh_k[c], sp_cur_f[r + c * args.S_v] * sh_e[c]);
                    s_out[r + c * args.S_v] = ns;
                    acc = fma(ns, sh_q[c], acc);
                }
            }
            o_out[r] = acc;
        }
        sp_cur_f = s_out;
        cur_is_f16 = false;
        if (t + 1u < args.n_tok) {
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
    }
}

kernel void kernel_kda_conv(
        constant ggml_metal_kargs_kda_conv & args,
        device const float * st,
        device const float * xq,
        device const float * xk,
        device const float * xv,
        device const float * wq,
        device const float * wk,
        device const float * wv,
        device       float * dst,
        device       float * dst_state,
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint3 tpitg [[thread_position_in_threadgroup]]) {
    const uint item = tgpig.x * 128u + tpitg.x;
    const uint s    = tgpig.y;
    if (item >= args.n_streams * args.d_inner || s >= args.n_seqs) {
        return;
    }
    const uint qkv   = item / args.d_inner;
    const uint ch    = item % args.d_inner;
    const uint n_tok = args.n_t * args.n_seqs;
    const uint hist  = args.d_conv - 1u;
    const uint cs    = hist * args.d_inner;
    const uint n_r   = args.n_streams * cs;

    device const float * x = (qkv == 0u) ? xq : ((qkv == 1u) ? xk : xv);
    device const float * w = ((qkv == 0u) ? wq : ((qkv == 1u) ? wk : wv)) + uint64_t(ch) * args.d_conv;
    device const float * sbase = st + uint64_t(s) * args.st_stride + uint64_t(qkv) * cs + uint64_t(ch) * hist;
    device float * y_base    = dst + uint64_t(qkv) * args.d_inner * n_tok;
    device float * snew_base = (args.direct_s != 0u)
        ? (dst_state + uint64_t(s) * args.s_dst_stride + uint64_t(qkv) * cs + uint64_t(ch) * hist)
        : (dst + uint64_t(args.n_streams) * args.d_inner * n_tok + uint64_t(s) * n_r + uint64_t(qkv) * cs + uint64_t(ch) * hist);
    device float * snap_base = dst + uint64_t(args.n_streams) * args.d_inner * n_tok + uint64_t(n_r) * args.n_seqs + uint64_t(qkv) * cs + uint64_t(ch) * hist;

    if (args.d_conv <= 8u) {
        float wr[8];
        float win[8];
        for (uint i = 0u; i < args.d_conv; ++i) {
            wr[i] = w[i];
        }
        for (uint i = 0u; i < hist; ++i) {
            win[i] = sbase[i];
        }
        for (uint t = 0u; t < args.n_t; ++t) {
            win[hist] = x[ch + (uint64_t(s) * args.n_t + t) * args.d_inner];
            float sum = 0.0f;
            for (uint i = 0u; i < args.d_conv; ++i) {
                sum = fma(wr[i], win[i], sum);
            }
            y_base[ch + (uint64_t(s) * args.n_t + t) * args.d_inner] = sum / (1.0f + exp(-sum));
            for (uint i = 0u; i < hist; ++i) {
                win[i] = win[i + 1u];
            }
            if (t < args.n_snap) {
                for (uint i = 0u; i < hist; ++i) {
                    snap_base[uint64_t(t) * n_r + i] = win[i];
                }
            }
        }
        for (uint i = 0u; i < hist; ++i) {
            snew_base[i] = win[i];
        }
    } else {
        for (uint t = 0u; t < args.n_t; ++t) {
            float sum = 0.0f;
            for (uint i = 0u; i < args.d_conv; ++i) {
                const uint j = t + i;
                const float c = j < hist ? sbase[j] : x[ch + (uint64_t(s) * args.n_t + (j - hist)) * args.d_inner];
                sum = fma(w[i], c, sum);
            }
            y_base[ch + (uint64_t(s) * args.n_t + t) * args.d_inner] = sum / (1.0f + exp(-sum));
        }
        for (uint i = 0u; i < hist; ++i) {
            const uint j = args.n_t + i;
            snew_base[i] = j < hist ? sbase[j] : x[ch + (uint64_t(s) * args.n_t + (j - hist)) * args.d_inner];
        }
        for (uint t = 0u; t < args.n_snap; ++t) {
            for (uint i = 0u; i < hist; ++i) {
                const uint j = t + 1u + i;
                snap_base[uint64_t(t) * n_r + i] = j < hist ? sbase[j] : x[ch + (uint64_t(s) * args.n_t + (j - hist)) * args.d_inner];
            }
        }
    }
}

template <bool IS_F16>
static inline float4 dsa_load_ck(device const char * ckv, uint64_t ck_nb1, uint32_t cell, uint32_t v) {
    if (IS_F16) {
        device const half4 * crow = (device const half4 *)(ckv + uint64_t(cell) * ck_nb1);
        return float4(crow[v]);
    } else {
        device const float4 * crow = (device const float4 *)(ckv + uint64_t(cell) * ck_nb1);
        return crow[v];
    }
}

template <bool IS_F16>
kernel void kernel_dsa_attn(
        constant ggml_metal_kargs_dsa_attn & args,
        device const char * qa,
        device const char * ckv,
        device const char * ix,
        device       char * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]]) {
    constexpr uint32_t HG      = 4;
    constexpr uint32_t RR      = 2;
    constexpr uint32_t CH      = 32 * RR;
    constexpr uint32_t NV4_MAX = 128;
    constexpr float    NEG_INF = -3.0e38f;
    constexpr float    NEG_LIM = -1.0e38f;

    threadgroup float4 sh_q[HG * NV4_MAX];    // 8192 B
    threadgroup float  sh_part[CH * HG * 8];  // 8192 B
    threadgroup float  sh_sc[CH * HG];        // 1024 B
    threadgroup int    sh_cell[CH];           //  256 B
    threadgroup float  sh_red[HG * 8];        //  128 B
    threadgroup float  sh_alpha[HG];
    threadgroup float  sh_mnew[HG];
    threadgroup uint   sh_any;

    const uint32_t grp = tgpig.x;
    const uint32_t t   = tgpig.y;
    const uint32_t hbase = grp * args.hg;
    if (hbase >= args.n_head || t >= args.n_tok) {
        return;
    }
    const uint32_t hcount = min(args.hg, args.n_head - hbase);
    const uint32_t nv4    = args.lora / 4u;

    for (uint32_t i = uint32_t(tid); i < HG * NV4_MAX; i += 256u) {
        const uint32_t h = i / NV4_MAX;
        const uint32_t v = i % NV4_MAX;
        if (h < hcount && v < nv4) {
            device const float4 * qrow = (device const float4 *)(qa + uint64_t(hbase + h) * args.qa_nb1 + uint64_t(t) * args.qa_nb2);
            sh_q[i] = qrow[v];
        } else {
            sh_q[i] = float4(0.0f);
        }
    }

    const uint32_t j1  = uint32_t(tid) & 7u;
    const uint32_t r1  = uint32_t(tid) >> 3u;
    const uint32_t v3  = uint32_t(tid) % NV4_MAX;
    const uint32_t par = uint32_t(tid) / NV4_MAX;

    float4 acc[HG];
    float  run_m[HG];
    float  lacc[HG];
    for (uint32_t h = 0; h < HG; ++h) {
        acc[h]   = float4(0.0f);
        run_m[h] = NEG_INF;
        lacc[h]  = 0.0f;
    }

    device const int32_t * ix_row = (device const int32_t *)(ix + uint64_t(t) * args.ix_nb1);

    for (uint32_t s0 = 0; s0 < args.width; s0 += CH) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            sh_any = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t s = uint32_t(tid); s < CH; s += 256u) {
            int32_t c = -1;
            if (s0 + s < args.width) {
                c = ix_row[s0 + s];
            }
            if (c < 0 || uint32_t(c) >= args.n_cells) {
                c = -1;
            } else {
                sh_any = 1u;
            }
            sh_cell[s] = c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sh_any == 0u) {
            continue;
        }

        // phase 1: scores
        {
            float   pa[RR][HG];
            int32_t cr[RR];
            for (uint32_t r = 0; r < RR; ++r) {
                cr[r] = sh_cell[r1 * RR + r];
                for (uint32_t h = 0; h < HG; ++h) {
                    pa[r][h] = 0.0f;
                }
            }
            for (uint32_t i = 0; i < NV4_MAX / 8u; ++i) {
                const uint32_t v = i * 8u + j1;
                if (v < nv4) {
                    float4 qv[HG];
                    for (uint32_t h = 0; h < HG; ++h) {
                        qv[h] = sh_q[h * NV4_MAX + v];
                    }
                    for (uint32_t r = 0; r < RR; ++r) {
                        if (cr[r] >= 0) {
                            const float4 rw = dsa_load_ck<IS_F16>(ckv, args.ck_nb1, uint32_t(cr[r]), v);
                            for (uint32_t h = 0; h < HG; ++h) {
                                pa[r][h] += dot(rw, qv[h]);
                            }
                        }
                    }
                }
            }
            for (uint32_t r = 0; r < RR; ++r) {
                for (uint32_t h = 0; h < HG; ++h) {
                    sh_part[((r1 * RR + r) * HG + h) * 8u + j1] = pa[r][h];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t e = uint32_t(tid); e < CH * HG; e += 256u) {
            const uint32_t s = e / HG;
            float sc = NEG_INF;
            if (sh_cell[s] >= 0) {
                float a = 0.0f;
                for (uint32_t j = 0; j < 8u; ++j) {
                    a += sh_part[e * 8u + j];
                }
                sc = a * args.scale;
            }
            sh_sc[e] = sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // phase 2: online softmax
        if (tid < HG * 8u) {
            const uint32_t h = uint32_t(tid) / 8u;
            const uint32_t l = uint32_t(tid) % 8u;
            float mx = NEG_INF;
            for (uint32_t s = l; s < CH; s += 8u) {
                mx = max(mx, sh_sc[s * HG + h]);
            }
            sh_red[tid] = mx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < HG) {
            float mx = NEG_INF;
            for (uint32_t l = 0; l < 8u; ++l) {
                mx = max(mx, sh_red[uint32_t(tid) * 8u + l]);
            }
            const float mn = max(run_m[tid], mx);
            sh_mnew[tid]  = mn;
            sh_alpha[tid] = (mn < NEG_LIM) ? 1.0f : exp(run_m[tid] - mn);
            run_m[tid]    = mn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t e = uint32_t(tid); e < CH * HG; e += 256u) {
            const float sc = sh_sc[e];
            sh_sc[e] = (sc < NEG_LIM) ? 0.0f : exp(sc - sh_mnew[e % HG]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // phase 3: weighted value accumulation
        if (v3 < nv4) {
            for (uint32_t h = 0; h < HG; ++h) {
                acc[h]  *= sh_alpha[h];
                lacc[h] *= sh_alpha[h];
            }
            for (uint32_t sb = 0; sb < CH; sb += 8u) {
                float4  rw[4];
                int32_t cs[4];
                for (uint32_t u = 0; u < 4u; ++u) {
                    cs[u] = sh_cell[sb + par + 2u * u];
                    rw[u] = cs[u] >= 0 ? dsa_load_ck<IS_F16>(ckv, args.ck_nb1, uint32_t(cs[u]), v3) : float4(0.0f);
                }
                for (uint32_t u = 0; u < 4u; ++u) {
                    const uint32_t s = sb + par + 2u * u;
                    for (uint32_t h = 0; h < HG; ++h) {
                        const float p = sh_sc[s * HG + h];
                        acc[h] += p * rw[u];
                        if (v3 == 0u) {
                            lacc[h] += p;
                        }
                    }
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (par == 1u && v3 < nv4) {
        for (uint32_t h = 0; h < HG; ++h) {
            sh_q[h * NV4_MAX + v3] = acc[h];
        }
    }
    if (v3 == 0u && par == 1u) {
        for (uint32_t h = 0; h < HG; ++h) {
            sh_part[h] = lacc[h];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (v3 == 0u && par == 0u) {
        for (uint32_t h = 0; h < HG; ++h) {
            sh_red[h] = lacc[h] + sh_part[h];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (par == 0u && v3 < nv4) {
        for (uint32_t h = 0; h < HG; ++h) {
            if (h < hcount) {
                const float  l = sh_red[h];
                const float4 o = l > 0.0f ? (acc[h] + sh_q[h * NV4_MAX + v3]) / l : float4(0.0f);
                device float4 * drow = (device float4 *)(dst + uint64_t(hbase + h) * args.d_nb1 + uint64_t(t) * args.d_nb2);
                drow[v3] = o;
            }
        }
    }
}

template [[host_name("kernel_dsa_attn_f32")]] kernel void kernel_dsa_attn<false>(
        constant ggml_metal_kargs_dsa_attn &, device const char *, device const char *, device const char *, device char *, uint3, ushort);
template [[host_name("kernel_dsa_attn_f16")]] kernel void kernel_dsa_attn<true>(
        constant ggml_metal_kargs_dsa_attn &, device const char *, device const char *, device const char *, device char *, uint3, ushort);

static inline float dsv4_e4m3_round_metal(float a) {
    if (a == 0.0f) {
        return 0.0f;
    }
    const int e  = int((as_type<uint>(a) >> 23) & 0xffu) - 127;
    const int es = max(e - 3, -9);
    const float inv_step = as_type<float>(uint(127 - es) << 23);
    const float step     = as_type<float>(uint(127 + es) << 23);
    return rint(a * inv_step) * step;
}

static inline float dsv4_e2m1_round_metal(float a) {
    const int code = int(a > 0.25f) + int(a >= 0.75f) + int(a > 1.25f) + int(a >= 1.75f) + int(a > 2.5f) + int(a >= 3.5f) + int(a > 5.0f);
    constexpr float val[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    return val[code];
}

static inline uint dsv4_pow2_ceil_bits_metal(uint bits) {
    const int k = int((bits >> 23) & 0xffu) - 127 + ((bits & 0x7fffffu) != 0u ? 1 : 0);
    return uint(k + 127) << 23;
}

kernel void kernel_dsv4_actq(
        constant ggml_metal_kargs_dsv4_actq & args,
        device const char * src,
        device       uint * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        uint3  ntg   [[threadgroups_per_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const int64_t nblk = args.ne0 / int64_t(args.block);
    const int64_t id   = (int64_t(tgpig.y) * int64_t(ntg.x) + int64_t(tgpig.x)) * 4 + int64_t(sgitg);
    if (id >= args.nrows * nblk) {
        return;
    }
    const int64_t r  = id / nblk;
    const int64_t b0 = (id % nblk) * int64_t(args.block);
    const int64_t i1 = r % args.ne1;
    const int64_t i2 = (r / args.ne1) % args.ne2;
    const int64_t i3 = r / (args.ne1 * args.ne2);
    device const uint * x = (device const uint *)(src + uint64_t(i1) * args.nb1 + uint64_t(i2) * args.nb2 + uint64_t(i3) * args.nb3) + b0;
    device       uint * y = dst + r * args.ne0 + b0;

    uint amax = 0u;
    for (int j = int(tiisg); j < args.block; j += 32) {
        const uint ab = x[j] & 0x7fffffffu;
        if (ab < 0x7f800000u && ab > amax) {
            amax = ab;
        }
    }
    amax = simd_max(amax);
    amax = max(amax, args.floor_bits);

    const uint  prod = as_type<uint>(as_type<float>(amax) * args.inv_max);
    const uint  sb   = args.pow2 ? dsv4_pow2_ceil_bits_metal(prod) : prod;
    const float s    = as_type<float>(sb);
    const int   k    = int((sb >> 23) & 0xffu) - 127;

    for (int j = int(tiisg); j < args.block; j += 32) {
        const uint xb = x[j];
        const uint ab = xb & 0x7fffffffu;
        if (ab >= 0x7f800000u) {
            y[j] = xb;
            continue;
        }
        float c;
        if (args.pow2) {
            if (ab == 0u) {
                c = 0.0f;
            } else {
                const uint e_bits = ab >> 23;
                const uint m_bits = ab & 0x7fffffu;
                int  exp_a;
                uint sig;
                if (e_bits != 0u) {
                    exp_a = int(e_bits) - 127;
                    sig   = m_bits;
                } else {
                    const int lz = int(clz(m_bits)) - 8;
                    exp_a = -126 - lz;
                    sig   = (m_bits << uint(lz)) & 0x7fffffu;
                }
                const int exp_c = exp_a - k;
                if (exp_c < -12) {
                    c = 0.0f;
                } else if (exp_c >= 9) {
                    c = args.max_val;
                } else {
                    c = as_type<float>((uint(exp_c + 127) << 23) | sig);
                }
            }
        } else {
            c = precise::divide(as_type<float>(ab), s);
        }
        c = min(c, args.max_val);
        const float q = args.fp8 ? dsv4_e4m3_round_metal(c) : dsv4_e2m1_round_metal(c);
        uint qb;
        if (args.pow2) {
            if (q == 0.0f) {
                qb = 0u;
            } else {
                const uint q_bits = as_type<uint>(q);
                const int  eq     = int((q_bits >> 23) & 0xffu) - 127;
                const uint mq     = q_bits & 0x7fffffu;
                const int  te     = eq + k;
                if (te >= 128) {
                    qb = 0x7f800000u;
                } else if (te >= -126) {
                    qb = (uint(te + 127) << 23) | mq;
                } else {
                    const int sh = -126 - te;
                    qb = (sh < 24) ? ((0x800000u | mq) >> uint(sh)) : 0u;
                }
            }
        } else {
            qb = as_type<uint>(q * s);
        }
        y[j] = qb | (xb & 0x80000000u);
    }
}

kernel void kernel_dsv4_moe_wsum(
        constant ggml_metal_kargs_dsv4_moe_wsum & args,
        device const float * x,
        device const float * w,
        device       float * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    const int64_t e = int64_t(tgpig.x) * 256 + int64_t(tid);
    const int64_t t = int64_t(tgpig.y);
    if (e >= args.ne || t >= args.n_tok) {
        return;
    }
    device const float * xt = x + t * args.ne * args.n_used;
    device const float * wt = w + t * args.n_used;
    float acc = xt[e] * wt[0];
    for (int64_t i = 1; i < args.n_used; ++i) {
        const float m = xt[i * args.ne + e] * wt[i];
        acc = acc + m;
    }
    dst[t * args.ne + e] = acc;
}

kernel void kernel_dsv4_idx_score(
        constant ggml_metal_kargs_dsv4_idx_score & args,
        device const char    * k,
        device const float   * q,
        device const float   * w,
        device const float   * mask,
        device const int32_t * slots,
        device       float   * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]]) {
    constexpr int TK = 64;
    constexpr int TH = 64;
    constexpr int DC = 16;

    threadgroup float ks[DC][TK];
    threadgroup float qs[DC][TH];
    threadgroup float ws[TH];
    threadgroup float red[16][TK];

    const int64_t t  = int64_t(tgpig.x);
    const int64_t s0 = int64_t(tgpig.y) * TK;
    const int     tx = int(tid) & 15;
    const int     ty = int(tid) >> 4;

    device const char * kb = k;
    if (args.has_slots != 0) {
        kb += uint64_t(slots[t / args.Tq]) * args.knb2;
    }
    device const float * qt = q + t * args.nh * args.dh;
    device const float * wt = w + t * args.nh;

    float total = 0.0f;
    for (int64_t h0 = 0; h0 < args.nh; h0 += TH) {
        float acc[4][4] = { { 0.0f } };
        for (int64_t d0 = 0; d0 < args.dh; d0 += DC) {
            for (int e = int(tid); e < TK * DC; e += 256) {
                const int     r = e / DC;
                const int     d = e % DC;
                const int64_t s = s0 + r;
                const int64_t h = h0 + r;
                ks[d][r] = (s < args.n_vis && d0 + d < args.dh) ? ((device const float *)(kb + uint64_t(s) * args.knb1))[d0 + d] : 0.0f;
                qs[d][r] = (h < args.nh    && d0 + d < args.dh) ? qt[h * args.dh + d0 + d] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int d = 0; d < DC; ++d) {
                float kv[4], qv[4];
                for (int i = 0; i < 4; ++i) {
                    kv[i] = ks[d][tx + 16 * i];
                    qv[i] = qs[d][ty + 16 * i];
                }
                for (int i = 0; i < 4; ++i) {
                    for (int j = 0; j < 4; ++j) {
                        acc[i][j] += kv[i] * qv[j];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid < TH) {
            ws[tid] = (h0 + int64_t(tid) < args.nh) ? wt[h0 + int64_t(tid)] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = 0; i < 4; ++i) {
            float part = 0.0f;
            for (int j = 0; j < 4; ++j) {
                part += max(acc[i][j], 0.0f) * ws[ty + 16 * j];
            }
            red[ty][tx + 16 * i] = part;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < TK) {
            float sum = 0.0f;
            for (int g = 0; g < 16; ++g) {
                sum += red[g][tid];
            }
            total += sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < TK && s0 + int64_t(tid) < args.n_vis) {
        const int64_t o = t * args.n_vis + s0 + int64_t(tid);
        dst[o] = total + mask[o];
    }
}

static inline uint64_t dsv4_topk_key_metal(uint32_t f, int64_t i, int idx_bits) {
    if (f == 0x80000000u) {
        f = 0u;
    }
    const uint32_t asc = (f & 0x80000000u) ? ~f : (f | 0x80000000u);
    return (uint64_t(~asc) << uint(idx_bits)) | uint64_t(i);
}

kernel void kernel_dsv4_topk(
        constant ggml_metal_kargs_dsv4_topk & args,
        device const char    * src,
        device       int32_t * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]]) {
    constexpr int TOPK_MAX = 2048;
    if (args.k <= 0 || args.k > TOPK_MAX) {
        return;
    }

    threadgroup atomic_uint hist[256];
    threadgroup uint64_t    sel[TOPK_MAX];
    threadgroup uint64_t    prefix_sh;
    threadgroup uint        rem_sh;
    threadgroup atomic_uint cnt;

    const int64_t r = int64_t(tgpig.x);
    device const uint32_t * x = (device const uint32_t *)(src + uint64_t(r) * args.nb1);

    const int total_bits = 32 + args.idx_bits;
    uint64_t prefix = 0ull, pmask = 0ull;
    if (tid == 0) {
        rem_sh = uint(args.k);
    }
    for (int shift = ((total_bits + 7) / 8) * 8 - 8; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int64_t i = int64_t(tid); i < args.n; i += 256) {
            const uint64_t key = dsv4_topk_key_metal(x[i], i, args.idx_bits);
            if ((key & pmask) == prefix) {
                atomic_fetch_add_explicit(&hist[(key >> uint(shift)) & 0xffu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            const uint rem = rem_sh;
            uint cum = 0u;
            int d = 0;
            for (; d < 255; ++d) {
                const uint h = atomic_load_explicit(&hist[d], memory_order_relaxed);
                if (cum + h >= rem) {
                    break;
                }
                cum += h;
            }
            rem_sh    = rem - cum;
            prefix_sh = prefix | (uint64_t(d) << uint(shift));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = prefix_sh;
        pmask |= 0xffull << uint(shift);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint64_t kth = prefix;

    int P = 1;
    while (P < args.k) {
        P <<= 1;
    }
    if (tid == 0) {
        atomic_store_explicit(&cnt, 0u, memory_order_relaxed);
    }
    for (int i = int(tid); i < P; i += 256) {
        sel[i] = ~0ull;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int64_t i = int64_t(tid); i < args.n; i += 256) {
        const uint64_t key = dsv4_topk_key_metal(x[i], i, args.idx_bits);
        if (key <= kth) {
            const uint pos = atomic_fetch_add_explicit(&cnt, 1u, memory_order_relaxed);
            sel[pos] = key;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int size = 2; size <= P; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = int(tid); i < P; i += 256) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool asc = (i & size) == 0;
                    const uint64_t a = sel[i], b = sel[j];
                    if ((a > b) == asc) {
                        sel[i] = b;
                        sel[j] = a;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const uint64_t imask = (1ull << uint(args.idx_bits)) - 1ull;
    for (int i = int(tid); i < args.k; i += 256) {
        dst[r * int64_t(args.k) + int64_t(i)] = int32_t(sel[i] & imask);
    }
}

//
// Fused decode (N=1) kernels: MUL_MV + ADD (bias or residual) and MUL_MV(gate+up) + SwiGLU
//

kernel void kernel_mul_mv_q4_K_f32_add(
        constant ggml_metal_kargs_mul_mv & args,
        device const char  * src0,
        device const char  * src1,
        device const float * add_src,
        device       char  * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q4_K_f32_ex<N_R0_Q4_K, constant ggml_metal_kargs_mul_mv &, true>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg, add_src);
}

kernel void kernel_mul_mv_q6_K_f32_add(
        constant ggml_metal_kargs_mul_mv & args,
        device const char  * src0,
        device const char  * src1,
        device const float * add_src,
        device       char  * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q6_K_f32_ex<N_R0_Q6_K, constant ggml_metal_kargs_mul_mv &, true>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg, add_src);
}

kernel void kernel_mul_mv_q6_K_f32_swiglu(
        constant ggml_metal_kargs_mul_mv & args,
        device const char  * w_gate,
        device const char  * w_up,
        device const char  * src1,
        device       float * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 4;
    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    const int nb  = args.ne00 / QK_K;
    const int row = int(tgpig.x) * NSG + int(sgitg);
    if (row >= args.ne0) {
        return;
    }

    const short tid = tiisg / 2;
    const short ix  = tiisg % 2;
    const short ip  = tid / 8;
    const short il  = tid % 8;
    const short l0  = 4 * il;
    const short is  = 8 * ip + l0 / 16;

    const short y_offset   = 128 * ip + l0;
    const short q_offset_l =  64 * ip + l0;
    const short q_offset_h =  32 * ip + l0;

    device const block_q6_K * xg = (device const block_q6_K *)(w_gate + uint64_t(row) * args.nb01);
    device const block_q6_K * xu = (device const block_q6_K *)(w_up   + uint64_t(row) * args.nb01);
    device const float      * yy = (device const float      *) src1;

    float yl[16];
    float g0 = 0.0f, u0 = 0.0f;

    for (int i = ix; i < nb; i += 2) {
        device const float * y = yy + i * QK_K + y_offset;
        FOR_UNROLL (short l = 0; l < 4; ++l) {
            yl[4 * l + 0] = y[l +  0];
            yl[4 * l + 1] = y[l + 32];
            yl[4 * l + 2] = y[l + 64];
            yl[4 * l + 3] = y[l + 96];
        }
        // gate
        {
            device const uint8_t * q1 = xg[i].ql + q_offset_l;
            device const uint8_t * q2 = q1 + 32;
            device const uint8_t * qh = xg[i].qh + q_offset_h;
            device const int8_t  * sc = xg[i].scales + is;
            float4 sums = { 0.0f, 0.0f, 0.0f, 0.0f };
            FOR_UNROLL (short l = 0; l < 4; ++l) {
                sums[0] += yl[4 * l + 0] * ((int8_t)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
                sums[1] += yl[4 * l + 1] * ((int8_t)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
                sums[2] += yl[4 * l + 2] * ((int8_t)((q1[l]  >> 4) | ((qh[l] & kmask3) << 0)) - 32);
                sums[3] += yl[4 * l + 3] * ((int8_t)((q2[l]  >> 4) | ((qh[l] & kmask4) >> 2)) - 32);
            }
            g0 += float(xg[i].d) * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]);
        }
        // up
        {
            device const uint8_t * q1 = xu[i].ql + q_offset_l;
            device const uint8_t * q2 = q1 + 32;
            device const uint8_t * qh = xu[i].qh + q_offset_h;
            device const int8_t  * sc = xu[i].scales + is;
            float4 sums = { 0.0f, 0.0f, 0.0f, 0.0f };
            FOR_UNROLL (short l = 0; l < 4; ++l) {
                sums[0] += yl[4 * l + 0] * ((int8_t)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
                sums[1] += yl[4 * l + 1] * ((int8_t)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
                sums[2] += yl[4 * l + 2] * ((int8_t)((q1[l]  >> 4) | ((qh[l] & kmask3) << 0)) - 32);
                sums[3] += yl[4 * l + 3] * ((int8_t)((q2[l]  >> 4) | ((qh[l] & kmask4) >> 2)) - 32);
            }
            u0 += float(xu[i].d) * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]);
        }
    }

    const float g_all = simd_sum(g0);
    const float u_all = simd_sum(u0);
    if (tiisg == 0) {
        dst[row] = (g_all / (1.0f + exp(-g_all))) * u_all;
    }
}

kernel void kernel_mul_mv_q4_K_f32_swiglu(
        constant ggml_metal_kargs_mul_mv & args,
        device const char  * w_gate,
        device const char  * w_up,
        device const char  * src1,
        device       float * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 4;
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short ix = tiisg/8;  // 0...3
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3

    const int nb = args.ne00/QK_K;
    const int row = int(tgpig.x) * NSG + int(sgitg);
    if (row >= args.ne0) {
        return;
    }

    device const block_q4_K * xg = (device const block_q4_K *)(w_gate + uint64_t(row) * args.nb01);
    device const block_q4_K * xu = (device const block_q4_K *)(w_up   + uint64_t(row) * args.nb01);
    device const float      * y4 = (device const float *) src1 + ix * QK_K + 64 * iq + 8 * ir;

    float yl[16], yh[16];
    float g0 = 0.f, u0 = 0.f;
    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *) sc16;

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+0] = y4[i+  0]; sumy[0] += yl[i+0];
            yl[i+8] = y4[i+ 32]; sumy[1] += yl[i+8];
            yh[i+0] = y4[i+128]; sumy[2] += yh[i+0];
            yh[i+8] = y4[i+160]; sumy[3] += yh[i+8];
        }
        // gate
        {
            device const uint16_t * sc = (device const uint16_t *)xg[ib].scales + iq;
            device const uint16_t * q1 = (device const uint16_t *)xg[ib].qs + 16 * iq + 4 * ir;
            device const half     * dh = &xg[ib].d;
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
            device const uint16_t * q2 = q1 + 32;
            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2*i + 0] * (q1[i] & 0x000F);
                acc1[1] += yl[2*i + 1] * (q1[i] & 0x0F00);
                acc1[2] += yl[2*i + 8] * (q1[i] & 0x00F0);
                acc1[3] += yl[2*i + 9] * (q1[i] & 0xF000);
                acc2[0] += yh[2*i + 0] * (q2[i] & 0x000F);
                acc2[1] += yh[2*i + 1] * (q2[i] & 0x0F00);
                acc2[2] += yh[2*i + 8] * (q2[i] & 0x00F0);
                acc2[3] += yh[2*i + 9] * (q2[i] & 0xF000);
            }
            g0 += dh[0] * ((acc1[0] + 1.f/256.f * acc1[1]) * sc8[0] +
                           (acc1[2] + 1.f/256.f * acc1[3]) * sc8[1] * 1.f/16.f +
                           (acc2[0] + 1.f/256.f * acc2[1]) * sc8[4] +
                           (acc2[2] + 1.f/256.f * acc2[3]) * sc8[5] * 1.f/16.f) -
                  dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
        }
        // up
        {
            device const uint16_t * sc = (device const uint16_t *)xu[ib].scales + iq;
            device const uint16_t * q1 = (device const uint16_t *)xu[ib].qs + 16 * iq + 4 * ir;
            device const half     * dh = &xu[ib].d;
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
            device const uint16_t * q2 = q1 + 32;
            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2*i + 0] * (q1[i] & 0x000F);
                acc1[1] += yl[2*i + 1] * (q1[i] & 0x0F00);
                acc1[2] += yl[2*i + 8] * (q1[i] & 0x00F0);
                acc1[3] += yl[2*i + 9] * (q1[i] & 0xF000);
                acc2[0] += yh[2*i + 0] * (q2[i] & 0x000F);
                acc2[1] += yh[2*i + 1] * (q2[i] & 0x0F00);
                acc2[2] += yh[2*i + 8] * (q2[i] & 0x00F0);
                acc2[3] += yh[2*i + 9] * (q2[i] & 0xF000);
            }
            u0 += dh[0] * ((acc1[0] + 1.f/256.f * acc1[1]) * sc8[0] +
                           (acc1[2] + 1.f/256.f * acc1[3]) * sc8[1] * 1.f/16.f +
                           (acc2[0] + 1.f/256.f * acc2[1]) * sc8[4] +
                           (acc2[2] + 1.f/256.f * acc2[3]) * sc8[5] * 1.f/16.f) -
                  dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
        }
        y4 += 4 * QK_K;
    }

    const float sg0 = simd_sum(g0);
    const float su0 = simd_sum(u0);
    if (tiisg == 0) {
        dst[row] = (sg0 / (1.0f + exp(-sg0))) * su0;
    }
}

kernel void kernel_mul_mv_q4_0_f32_add(
        constant ggml_metal_kargs_mul_mv & args,
        device const char  * src0,
        device const char  * src1,
        device const float * add_src,
        device       char  * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0 = N_R0_Q4_0;
    constexpr short NSG = 2;
    constexpr short NW  = N_SIMDWIDTH;
    constexpr short NQ  = 16;

    const int nb = args.ne00 / QK4_0;
    const int r0 = (int(tgpig.x) * NSG + int(sgitg)) * NR0;

    device const float * y = (device const float *) src1;
    device const block_q4_0 * ax[NR0];
    FOR_UNROLL (int row = 0; row < NR0; ++row) {
        const int rr = min(r0 + row, args.ne01 - 1);
        ax[row] = (device const block_q4_0 *)(src0 + uint64_t(rr) * args.nb01);
    }

    float sumf[NR0] = { 0.f };
    const short ix = tiisg / (NW / NQ);
    const short il = (tiisg % (NW / NQ)) * 8;
    float yl[16];
    device const float * yb = y + ix * QK4_0 + il;

    for (int ib = ix; ib < nb; ib += NQ) {
        float sumy0 = 0.f, sumy1 = 0.f;
        FOR_UNROLL (short i = 0; i < 8; i += 2) {
            sumy0    += yb[i +  0] + yb[i +  1];
            yl[i + 0] = yb[i +  0];
            yl[i + 1] = yb[i +  1] / 256.f;

            sumy1    += yb[i + 16] + yb[i + 17];
            yl[i + 8] = yb[i + 16] / 16.f;
            yl[i + 9] = yb[i + 17] / 4096.f;
        }
        const float sumy = sumy0 + sumy1;
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy, yl, il);
        }
        yb += QK4_0 * 16;
    }

    device float * dst_f32 = (device float *) dst;
    FOR_UNROLL (int row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0 && r0 + row < args.ne01) {
            dst_f32[r0 + row] = tot + add_src[r0 + row];
        }
    }
}

kernel void kernel_mul_mv_q4_0_f32_swiglu(
        constant ggml_metal_kargs_mul_mv & args,
        device const char  * w_gate,
        device const char  * w_up,
        device const char  * src1,
        device       float * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 4;
    constexpr short NW  = N_SIMDWIDTH;
    constexpr short NQ  = 16;

    const int nb  = args.ne00 / QK4_0;
    const int row = int(tgpig.x) * NSG + int(sgitg);
    if (row >= args.ne0) {
        return;
    }

    device const block_q4_0 * xg = (device const block_q4_0 *)(w_gate + uint64_t(row) * args.nb01);
    device const block_q4_0 * xu = (device const block_q4_0 *)(w_up   + uint64_t(row) * args.nb01);
    device const float      * y  = (device const float *) src1;

    const short ix = tiisg / (NW / NQ);
    const short il = (tiisg % (NW / NQ)) * 8;
    float yl[16];
    device const float * yb = y + ix * QK4_0 + il;

    float g0 = 0.f, u0 = 0.f;
    for (int ib = ix; ib < nb; ib += NQ) {
        float sumy0 = 0.f, sumy1 = 0.f;
        FOR_UNROLL (short i = 0; i < 8; i += 2) {
            sumy0    += yb[i +  0] + yb[i +  1];
            yl[i + 0] = yb[i +  0];
            yl[i + 1] = yb[i +  1] / 256.f;

            sumy1    += yb[i + 16] + yb[i + 17];
            yl[i + 8] = yb[i + 16] / 16.f;
            yl[i + 9] = yb[i + 17] / 4096.f;
        }
        const float sumy = sumy0 + sumy1;
        g0 += block_q_n_dot_y(xg + ib, sumy, yl, il);
        u0 += block_q_n_dot_y(xu + ib, sumy, yl, il);
        yb += QK4_0 * 16;
    }

    const float sg0 = simd_sum(g0);
    const float su0 = simd_sum(u0);
    if (tiisg == 0) {
        dst[row] = (sg0 / (1.0f + exp(-sg0))) * su0;
    }
}

// Fused SCALE(s0) + UNARY(SILU|SIGMOID) + optional SCALE(s1)
kernel void kernel_scale_unary_f32(
        constant ggml_metal_kargs_scale_unary & args,
        device const float * src,
        device       float * dst,
        uint gid [[thread_position_in_grid]]) {
    const int64_t i = int64_t(gid);
    if (i >= args.n) {
        return;
    }
    const float v   = src[i] * args.s0;
    const float sig = 1.0f / (1.0f + exp(-v));
    dst[i] = args.s1 * (args.kind == 0 ? (v * sig) : sig);
}

// Exact IEEE FP32 matrix-matrix multiply using hardware simdgroup_float8x8 (NR0=64, NR1=32, NK=16).
// Zero FP16 truncation — used for qwen4exp exact/GGML_PREC_F32 F32xF32 GDN chunked GEMMs.
kernel void kernel_mul_mm_f32_exact(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 64;
    constexpr int NR1 = 32;
    constexpr int NK  = 16;

    threadgroup float * sa = (threadgroup float *)(shmem);
    threadgroup float * sb = (threadgroup float *)(shmem + NR0 * NK * sizeof(float));

    const int im  = int(tgpig.z);
    const int r0  = int(tgpig.y) * NR0;
    const int r1  = int(tgpig.x) * NR1;
    const int i12 = im % args.ne12;
    const int i13 = im / args.ne12;

    const uint64_t off0 = uint64_t(i12 / args.r2) * args.nb02 + uint64_t(i13 / args.r3) * args.nb03;
    const uint64_t off1 = uint64_t(i12) * args.nb12 + uint64_t(i13) * args.nb13;

    simdgroup_float8x8 ma[4];
    simdgroup_float8x8 mb[2];
    simdgroup_float8x8 mc[8];
    FOR_UNROLL (short i = 0; i < 8; ++i) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    // 128 threads load sa[NK][NR0] (1024 floats = 8/thread) and sb[NR1][NK] (512 floats = 4/thread)
    const int a_row = int(tiitg) >> 1;        // 0..63
    const int a_k0  = (int(tiitg) & 1) << 3;  // 0 or 8
    const int b_row = int(tiitg) >> 2;        // 0..31
    const int b_k0  = (int(tiitg) & 3) << 2;  // 0, 4, 8, 12

    const int gr0 = r0 + a_row;
    const int gr1 = r1 + b_row;
    device const float * a_ptr = (gr0 < args.ne0) ? (device const float *)(src0 + off0 + uint64_t(gr0) * args.nb01) : nullptr;
    device const float * b_ptr = (gr1 < args.ne1) ? (device const float *)(src1 + off1 + uint64_t(gr1) * args.nb11) : nullptr;

    for (int k0 = 0; k0 < args.ne00; k0 += NK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (int j = 0; j < 8; ++j) {
            const int gk = k0 + a_k0 + j;
            sa[(a_k0 + j) * NR0 + a_row] = (a_ptr != nullptr && gk < args.ne00) ? a_ptr[gk] : 0.0f;
        }
        FOR_UNROLL (int j = 0; j < 4; ++j) {
            const int gk = k0 + b_k0 + j;
            sb[b_row * NK + b_k0 + j] = (b_ptr != nullptr && gk < args.ne00) ? b_ptr[gk] : 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int sg_r0 = 32 * int(sgitg & 1);
        const int sg_r1 = 16 * int(sgitg >> 1);
        FOR_UNROLL (int ik = 0; ik < NK / 8; ++ik) {
            FOR_UNROLL (int m = 0; m < 4; ++m) {
                simdgroup_load(ma[m], sa + (ik * 8) * NR0 + sg_r0 + m * 8, NR0, 0, false);
            }
            FOR_UNROLL (int n = 0; n < 2; ++n) {
                simdgroup_load(mb[n], sb + (sg_r1 + n * 8) * NK + ik * 8, NK, 0, false);
            }
            FOR_UNROLL (int i = 0; i < 8; ++i) {
                simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
            }
        }
    }

    device float * dst_base = (device float *) dst + uint64_t(im) * uint64_t(args.ne1) * uint64_t(args.ne0);
    if (r0 + NR0 <= args.ne0 && r1 + NR1 <= args.ne1) {
        device float * C = dst_base + (r0 + 32 * int(sgitg & 1)) + uint64_t(r1 + 16 * int(sgitg >> 1)) * uint64_t(args.ne0);
        FOR_UNROLL (int i = 0; i < 8; ++i) {
            simdgroup_store(mc[i], C + 8 * (i % 4) + uint64_t(8 * (i / 4)) * uint64_t(args.ne0), args.ne0, 0, false);
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float * sc = (threadgroup float *)(shmem);
        threadgroup float * ts = sc + 32 * int(sgitg & 1) + 16 * int(sgitg >> 1) * NR0;
        FOR_UNROLL (int i = 0; i < 8; ++i) {
            simdgroup_store(mc[i], ts + 8 * (i % 4) + 8 * (i / 4) * NR0, NR0, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int nr0 = min(NR0, args.ne0 - r0);
        const int nr1 = min(NR1, args.ne1 - r1);
        for (int idx = int(tiitg); idx < nr0 * nr1; idx += 128) {
            const int c0 = idx % nr0;
            const int c1 = idx / nr0;
            dst_base[uint64_t(r1 + c1) * uint64_t(args.ne0) + (r0 + c0)] = sc[c1 * NR0 + c0];
        }
    }
}

// Fused Qwen4Exp gated residual write (6 ops):
// dst[e, c, t] = R[e, c, t] + (s2 * sigmoid(s1 * inject[c, t])) * y[e, t]
kernel void kernel_q4x_hc_combine_f32(
        constant ggml_metal_kargs_q4x_hc_combine & args,
        device const float * R,
        device const float * y,
        device const float * inject,
        device       float * dst,
        uint3 gid [[thread_position_in_grid]]) {
    const int64_t i = int64_t(gid.x);
    const int64_t c = int64_t(gid.y);
    const int64_t t = int64_t(gid.z);
    if (i >= args.ne0 || c >= args.hc || t >= args.nt) {
        return;
    }
    const int64_t ct  = t * args.hc + c;
    const float   w   = args.s2_scale / (1.0f + exp(-(inject[ct] * args.s1_scale)));
    const int64_t idx = ct * args.ne0 + i;
    dst[idx] = fma(w, y[t * args.ne0 + i], R[idx]);
}

// Fused ZAYA affine residual blend (4 or 5 ops):
// dst[i, t] = ((has_hb ? h[i,t] + hb[i] : h[i,t]) * hs[i]) + ((r[i,t] + rb[i]) * rs[i])
kernel void kernel_affine_res_blend_f32(
        constant ggml_metal_kargs_affine_res_blend & args,
        device const float * h,
        device const float * hb,
        device const float * hs,
        device const float * r,
        device const float * rb,
        device const float * rs,
        device       float * dst,
        uint2 gid [[thread_position_in_grid]]) {
    const int64_t i = int64_t(gid.x);
    const int64_t t = int64_t(gid.y);
    if (i >= args.ne0 || t >= args.n_tok) {
        return;
    }
    const int64_t idx = t * args.ne0 + i;
    float hv = h[idx];
    if (args.has_hb != 0) {
        hv += hb[args.hb_bcast != 0 ? 0 : i];
    }
    const float hsv = hs[args.hs_bcast != 0 ? 0 : i];
    const float rv  = r[idx] + rb[args.rb_bcast != 0 ? 0 : i];
    const float rsv = rs[args.rs_bcast != 0 ? 0 : i];
    dst[idx] = fma(hv, hsv, rv * rsv);
}

// Fused REPEAT(y [ne0, 1, nt] -> [ne0, hc, nt]) + MUL(b, w [1, hc, nt]) + ADD(R [ne0, hc, nt], prod)
kernel void kernel_repeat_mul_add_f32(
        constant ggml_metal_kargs_hc_fused & args,
        device const float * y,
        device const float * w,
        device const float * R,
        device       float * dst,
        uint3 gid [[thread_position_in_grid]]) {
    const int64_t i = int64_t(gid.x);
    const int64_t c = int64_t(gid.y);
    const int64_t t = int64_t(gid.z);
    if (i >= args.ne0 || c >= args.hc || t >= args.nt) {
        return;
    }
    const int64_t idx = (t * args.hc + c) * args.ne0 + i;
    dst[idx] = fma(y[t * args.ne0 + i], w[t * args.hc + c], R[idx]);
}

// Fused SIGMOID(g [ne0*hc, nt]) + MUL(xn [ne0*hc, nt], gate) + DSV4_MOE_WSUM(gated, w [1, hc, nt])
kernel void kernel_sigmoid_mul_wsum_f32(
        constant ggml_metal_kargs_hc_fused & args,
        device const float * g,
        device const float * xn,
        device const float * w,
        device       float * dst,
        uint3 gid [[thread_position_in_grid]]) {
    const int64_t i = int64_t(gid.x);
    const int64_t t = int64_t(gid.y);
    if (i >= args.ne0 || t >= args.nt) {
        return;
    }
    float acc = 0.0f;
    for (int64_t c = 0; c < args.hc; ++c) {
        const int64_t off = (t * args.hc + c) * args.ne0 + i;
        const float gate  = 1.0f / (1.0f + exp(-g[off]));
        acc = fma(xn[off] * gate, w[t * args.hc + c], acc);
    }
    dst[t * args.ne0 + i] = acc;
}

// Fused MoE router: SOFT_MAX + ARGSORT(DESC) + GET_ROWS(top-k) + SUM_ROWS + CLAMP + DIV
// Grid: (n_tok, 1, 1), Threadgroup: (256, 1, 1). Supports any n_exp <= 512, k <= 32.
kernel void kernel_topk_moe_f32(
        constant ggml_metal_kargs_topk_moe & args,
        device const char * logits_buf,
        device       char * ids_buf,
        device       char * w_buf,
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int t = int(tgpig);
    if (t >= args.n_tok) {
        return;
    }
    const int n_exp = args.n_exp;
    const int k     = args.k;

    device const float * logits = (device const float *)(logits_buf + uint64_t(t) * args.logits_nb1);
    device     int32_t * ids_o  = (device     int32_t *)(ids_buf    + uint64_t(t) * args.ids_nb1);
    device       float * w_o    = (device       float *)(w_buf      + uint64_t(t) * args.w_nb1);

    threadgroup float   sh_p[512];
    threadgroup float   sh_sg[8];
    threadgroup int32_t sh_sgi[8];
    threadgroup int32_t sh_sel_id[32];
    threadgroup float   sh_sel_w[32];
    threadgroup float   sh_wsum;

    // 1. Softmax max
    float vmax = -INFINITY;
    for (int i = int(tid); i < n_exp; i += 256) {
        vmax = max(vmax, logits[i]);
    }
    vmax = simd_max(vmax);
    if (tiisg == 0) {
        sh_sg[sgitg] = vmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        float m = (tiisg < 8) ? sh_sg[tiisg] : -INFINITY;
        m = simd_max(m);
        if (tiisg == 0) {
            sh_sg[0] = m;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gmax = sh_sg[0];

    // 2. Exp + sum
    float vsum = 0.0f;
    for (int i = int(tid); i < n_exp; i += 256) {
        const float e = exp(logits[i] - gmax);
        sh_p[i] = e;
        vsum += e;
    }
    vsum = simd_sum(vsum);
    if (tiisg == 0) {
        sh_sg[sgitg] = vsum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        float s = (tiisg < 8) ? sh_sg[tiisg] : 0.0f;
        s = simd_sum(s);
        if (tiisg == 0) {
            sh_sg[0] = (s > 0.0f) ? (1.0f / s) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sum = sh_sg[0];
    for (int i = int(tid); i < n_exp; i += 256) {
        sh_p[i] *= inv_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Top-k selection (exact descending order, smaller index wins ties)
    if (tid == 0) {
        sh_wsum = 0.0f;
    }
    for (int sel = 0; sel < k; ++sel) {
        float   bv = -INFINITY;
        int32_t bi = n_exp;
        for (int i = int(tid); i < n_exp; i += 256) {
            const float v = sh_p[i];
            if (v > bv || (v == bv && i < bi)) {
                bv = v;
                bi = i;
            }
        }
        FOR_UNROLL (ushort off = 16; off > 0; off >>= 1) {
            const float   ov = simd_shuffle_xor(bv, off);
            const int32_t oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (tiisg == 0) {
            sh_sg[sgitg]  = bv;
            sh_sgi[sgitg] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float   best_v = sh_sg[0];
            int32_t best_i = sh_sgi[0];
            for (int g = 1; g < 8; ++g) {
                if (sh_sg[g] > best_v || (sh_sg[g] == best_v && sh_sgi[g] < best_i)) {
                    best_v = sh_sg[g];
                    best_i = sh_sgi[g];
                }
            }
            sh_sel_id[sel] = best_i;
            sh_sel_w[sel]  = best_v;
            sh_wsum       += best_v;
            if (best_i >= 0 && best_i < n_exp) {
                sh_p[best_i] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Write normalized top-k weights and indices
    if (int(tid) < k) {
        const float denom = clamp(sh_wsum, args.clamp_min, args.clamp_max);
        ids_o[tid] = sh_sel_id[tid];
        w_o[tid]   = sh_sel_w[tid] / denom;
    }
}

// Fused GDN gate: dst[i] = softplus(a[i] + b[i % nb]) * c[i % nc]
kernel void kernel_add_softplus_mul_f32(
        constant ggml_metal_kargs_add_softplus_mul & args,
        device const float * a,
        device const float * b,
        device const float * c,
        device       float * dst,
        uint gid [[thread_position_in_grid]]) {
    const int64_t i = int64_t(gid);
    if (i >= args.n) {
        return;
    }
    const float x  = a[i] + b[i % args.nb];
    const float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
    dst[i] = sp * c[i % args.nc];
}

// Fused MoE + gated shared expert add:
// dst[i, t] = moe[i, t] + shexp[i, t] * sigmoid(sgate_raw[t])
kernel void kernel_moe_shexp_add_f32(
        constant ggml_metal_kargs_moe_shexp_add & args,
        device const float * moe,
        device const float * shexp,
        device const float * sgate_raw,
        device       float * dst,
        uint2 gid [[thread_position_in_grid]]) {
    const int64_t i = int64_t(gid.x);
    const int64_t t = int64_t(gid.y);
    if (i >= args.ne0 || t >= args.nt) {
        return;
    }
    const float   g   = 1.0f / (1.0f + exp(-sgate_raw[t]));
    const int64_t idx = t * args.ne0 + i;
    dst[idx] = fma(shexp[idx], g, moe[idx]);
}

// Fused Qwen4Exp HC down + scale + SiLU (+ optional inject projection) for BF16/F16/Q8_0 weights.
// Grid: (n_down + n_inj, 1, 1), Threadgroup: (32, 4, 1) (128 threads = 4 simdgroups).
kernel void kernel_q4x_hc_down_silu_inject(
        constant ggml_metal_kargs_q4x_hc_down & args,
        device const char   * w_down,
        device const char   * w_inj,
        device const float4 * xn4,
        device       float  * lo,
        device       float  * inj,
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int row = int(tgpig);
    if (row >= args.n_down + args.n_inj) {
        return;
    }
    const bool is_inj = row >= args.n_down;
    const int  ncols4 = args.ncols4;
    const int  nt     = args.nt;
    const int  w_kind = is_inj ? args.inj_kind : args.down_kind;
    const int  r_idx  = is_inj ? (row - args.n_down) : row;

    float sum[8];
    for (int j = 0; j < nt; ++j) {
        sum[j] = 0.0f;
    }

    if (w_kind == 2) {
        const int n_blk = ncols4 / 8;
        device const block_q8_0 * wb = ((device const block_q8_0 *) (is_inj ? w_inj : w_down)) + uint64_t(r_idx) * uint64_t(n_blk);
        for (int b = int(tid); b < n_blk; b += 128) {
            const float d = float(wb[b].d);
            for (int j = 0; j < nt; ++j) {
                float acc = 0.0f;
                for (int i = 0; i < 8; ++i) {
                    const float4 xv = xn4[uint64_t(j) * uint64_t(ncols4) + uint64_t(b * 8 + i)];
                    const int o = i * 4;
                    acc += float(wb[b].qs[o + 0]) * xv.x
                         + float(wb[b].qs[o + 1]) * xv.y
                         + float(wb[b].qs[o + 2]) * xv.z
                         + float(wb[b].qs[o + 3]) * xv.w;
                }
                sum[j] = fma(d, acc, sum[j]);
            }
        }
    } else {
        device const char * w_row = (is_inj ? w_inj : w_down) + uint64_t(r_idx) * uint64_t(ncols4) * 8u;
        for (int col4 = int(tid); col4 < ncols4; col4 += 128) {
            float4 wf;
            if (w_kind == 1) {
                const ushort4 wb = ((device const ushort4 *) w_row)[col4];
                wf = float4(
                    as_type<float>(uint(wb.x) << 16),
                    as_type<float>(uint(wb.y) << 16),
                    as_type<float>(uint(wb.z) << 16),
                    as_type<float>(uint(wb.w) << 16));
            } else {
                wf = float4(((device const half4 *) w_row)[col4]);
            }
            for (int j = 0; j < nt; ++j) {
                const float4 xv = xn4[uint64_t(j) * uint64_t(ncols4) + uint64_t(col4)];
                sum[j] += dot(wf, xv);
            }
        }
    }

    threadgroup float smem[4][8];
    for (int j = 0; j < nt; ++j) {
        const float s = simd_sum(sum[j]);
        if (tiisg == 0) {
            smem[sgitg][j] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0 && int(tiisg) < nt) {
        const int j = int(tiisg);
        float v = smem[0][j] + smem[1][j] + smem[2][j] + smem[3][j];
        if (is_inj) {
            inj[uint64_t(j) * uint64_t(args.n_inj) + uint64_t(row - args.n_down)] = v;
        } else {
            v *= args.scale;
            lo[uint64_t(j) * uint64_t(args.n_down) + uint64_t(row)] = v / (1.0f + exp(-v));
        }
    }
}

// Fused Qwen4Exp HC up + sigmoid + mul(xn) + DSV4_MOE_WSUM for BF16/F16/Q8_0 weights.
// Grid: (n_embd, 1, 1), Threadgroup: (32, hc, 1) (1 simdgroup per stream c).
kernel void kernel_q4x_hc_up_gate_mean(
        constant ggml_metal_kargs_q4x_hc_up & args,
        device const char   * w_up,
        device const float4 * lo4,
        device const float  * xn,
        device const float  * w_mean,
        device       float  * dst,
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int e    = int(tgpig);
    const int c    = int(sgitg);
    const int lane = int(tiisg);
    if (e >= args.n_embd || c >= args.hc) {
        return;
    }

    const int ncols4  = args.ncols4;
    const int nt      = args.nt;
    const int row_idx = c * args.n_embd + e;

    float acc[8];
    for (int j = 0; j < nt; ++j) {
        acc[j] = 0.0f;
    }

    if (args.up_kind == 2) {
        const int n_blk  = ncols4 / 8;
        const int n_q8_8 = n_blk * 4;
        device const block_q8_0 * wb = ((device const block_q8_0 *) w_up) + uint64_t(row_idx) * uint64_t(n_blk);
        for (int q = lane; q < n_q8_8; q += 32) {
            const int b   = q >> 2;
            const int sub = q & 3;
            const float d = float(wb[b].d);
            const int   o = sub * 8;
            for (int j = 0; j < nt; ++j) {
                const float4 y0 = lo4[uint64_t(j) * uint64_t(ncols4) + uint64_t(b * 8 + sub * 2 + 0)];
                const float4 y1 = lo4[uint64_t(j) * uint64_t(ncols4) + uint64_t(b * 8 + sub * 2 + 1)];
                const float part =
                    float(wb[b].qs[o + 0]) * y0.x + float(wb[b].qs[o + 1]) * y0.y +
                    float(wb[b].qs[o + 2]) * y0.z + float(wb[b].qs[o + 3]) * y0.w +
                    float(wb[b].qs[o + 4]) * y1.x + float(wb[b].qs[o + 5]) * y1.y +
                    float(wb[b].qs[o + 6]) * y1.z + float(wb[b].qs[o + 7]) * y1.w;
                acc[j] = fma(d, part, acc[j]);
            }
        }
    } else {
        device const char * w_row = w_up + uint64_t(row_idx) * uint64_t(ncols4) * 8u;
        for (int col4 = lane; col4 < ncols4; col4 += 32) {
            float4 wf;
            if (args.up_kind == 1) {
                const ushort4 wb = ((device const ushort4 *) w_row)[col4];
                wf = float4(
                    as_type<float>(uint(wb.x) << 16),
                    as_type<float>(uint(wb.y) << 16),
                    as_type<float>(uint(wb.z) << 16),
                    as_type<float>(uint(wb.w) << 16));
            } else {
                wf = float4(((device const half4 *) w_row)[col4]);
            }
            for (int j = 0; j < nt; ++j) {
                const float4 yv = lo4[uint64_t(j) * uint64_t(ncols4) + uint64_t(col4)];
                acc[j] += dot(wf, yv);
            }
        }
    }

    threadgroup float smem[8][8];
    for (int j = 0; j < nt; ++j) {
        const float d = simd_sum(acc[j]);
        if (lane == 0) {
            const float g  = 1.0f / (1.0f + exp(-d));
            const float wc = w_mean[uint64_t(j) * uint64_t(args.hc) + uint64_t(c)];
            const float xv = xn[(uint64_t(j) * uint64_t(args.hc) + uint64_t(c)) * uint64_t(args.n_embd) + uint64_t(e)];
            smem[c][j] = wc * (xv * g);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (c == 0 && lane < nt) {
        float out = 0.0f;
        for (int s = 0; s < args.hc; ++s) {
            out += smem[s][lane];
        }
        dst[uint64_t(lane) * uint64_t(args.n_embd) + uint64_t(e)] = out;
    }
}

// ------------------------------------------------------------------------------------------------
// Fused ZAYA1.5 Decode Kernels (Metal 4 / Apple Silicon)
//   1. kernel_zaya_norm_qkv_{q8_0,f16}: RMSNorm + 4x Q/K/V_cur/V_del matvec in 1 kernel
//   2. kernel_zaya_wo_res_{q8_0,f16}:   Wo matvec + 5-op affine residual blend in 1 kernel
//   3. kernel_zaya_router_mlp_topk1_d{128,256,512}: 22-op Router MLP + Softmax + BalBias + TopK1 + Skip-Mask
//   4. kernel_zaya_cca_qk_norm_hd{64,128}: Fused Q/K residual avg + Conv add + RMSNorm + qk_temp
// ------------------------------------------------------------------------------------------------

template <bool IS_F16>
kernel void kernel_zaya_norm_qkv(
        constant ggml_metal_kargs_zaya_norm_qkv & args,
        device const float * x,
        device const float * norm_w,
        device const char  * wq,
        device const char  * wk,
        device const char  * wv_cur,
        device const char  * wv_del,
        device       float * out_q,
        device       float * out_k,
        device       float * out_vc,
        device       float * out_vd,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BLOCK_THREADS = 256;
    constexpr int N_SG          = 8;

    threadgroup float4 s_x4[1024]; // 16 KiB, 16-byte aligned (up to d_in = 4096)
    threadgroup float  s_red[N_SG];
    threadgroup float * s_x = (threadgroup float *) s_x4;

    const int tok     = int(tgpig.y);
    const int r       = int(tgpig.x) * N_SG + int(sgitg);
    const int total_r = args.n_q + args.n_k + args.n_vc + args.n_vd;
    const int d4      = args.d_in >> 2;

    device const float4 * x4  = (device const float4 *)(x + uint64_t(tok) * uint64_t(args.d_in));
    device const float4 * nw4 = (device const float4 *) norm_w;

    float ss = 0.0f;
    for (int k = int(tiitg); k < d4; k += BLOCK_THREADS) {
        const float4 xv = x4[k];
        ss = fma(xv.x, xv.x, fma(xv.y, xv.y, fma(xv.z, xv.z, fma(xv.w, xv.w, ss))));
    }
    ss = simd_sum(ss);
    if (tiisg == 0) {
        s_red[sgitg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        float sum = (int(tiisg) < N_SG) ? s_red[tiisg] : 0.0f;
        sum = simd_sum(sum);
        if (tiisg == 0) {
            s_red[0] = rsqrt(sum / float(args.d_in) + args.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = s_red[0];

    for (int k = int(tiitg); k < d4; k += BLOCK_THREADS) {
        s_x4[k] = x4[k] * inv_rms * nw4[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (r >= total_r) {
        return;
    }

    device const char * w_ptr = nullptr;
    device       float * dst_p = nullptr;
    if (r < args.n_q) {
        w_ptr = wq + uint64_t(r) * args.wq_nb1;
        dst_p = out_q + uint64_t(tok) * uint64_t(args.n_q) + uint64_t(r);
    } else if (r < args.n_q + args.n_k) {
        const int lr = r - args.n_q;
        w_ptr = wk + uint64_t(lr) * args.wk_nb1;
        dst_p = out_k + uint64_t(tok) * uint64_t(args.n_k) + uint64_t(lr);
    } else if (r < args.n_q + args.n_k + args.n_vc) {
        const int lr = r - args.n_q - args.n_k;
        w_ptr = wv_cur + uint64_t(lr) * args.wvc_nb1;
        dst_p = out_vc + uint64_t(tok) * uint64_t(args.n_vc) + uint64_t(lr);
    } else {
        const int lr = r - args.n_q - args.n_k - args.n_vc;
        w_ptr = wv_del + uint64_t(lr) * args.wvd_nb1;
        dst_p = out_vd + uint64_t(tok) * uint64_t(args.n_vd) + uint64_t(lr);
    }

    float acc = 0.0f;
    if constexpr (IS_F16) {
        device const half4 * w4 = (device const half4 *) w_ptr;
        for (int k = int(tiisg); k < d4; k += 32) {
            const float4 wv = float4(w4[k]);
            const float4 xv = s_x4[k];
            acc = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, acc))));
        }
    } else {
        device const block_q8_0 * w_row = (device const block_q8_0 *) w_ptr;
        const int n_blk  = args.d_in / QK8_0;
        const int b_lane = int(tiisg) >> 2;
        const int sub    = int(tiisg) & 3;
        const int q0     = sub * 8;
        for (int b = b_lane; b < n_blk; b += 8) {
            device const block_q8_0 * blk = w_row + b;
            threadgroup const float4 * sx = (threadgroup const float4 *)(s_x + b * 32 + q0);
            const float4 x0 = sx[0];
            const float4 x1 = sx[1];
            device const int8_t * qs = blk->qs + q0;
            float s = fma(float(qs[0]), x0.x, fma(float(qs[1]), x0.y, fma(float(qs[2]), x0.z, float(qs[3]) * x0.w)));
            s = fma(float(qs[4]), x1.x, fma(float(qs[5]), x1.y, fma(float(qs[6]), x1.z, fma(float(qs[7]), x1.w, s))));
            acc = fma(float(blk->d), s, acc);
        }
    }
    acc = simd_sum(acc);
    if (tiisg == 0) {
        *dst_p = acc;
    }
}

typedef decltype(kernel_zaya_norm_qkv<false>) kernel_zaya_norm_qkv_t;
template [[host_name("kernel_zaya_norm_qkv_q8_0")]] kernel kernel_zaya_norm_qkv_t kernel_zaya_norm_qkv<false>;
template [[host_name("kernel_zaya_norm_qkv_f16")]]  kernel kernel_zaya_norm_qkv_t kernel_zaya_norm_qkv<true>;

template <bool IS_F16>
kernel void kernel_zaya_wo_res(
        constant ggml_metal_kargs_zaya_wo_res & args,
        device const char  * wo,
        device const float * x,
        device const float * hb,
        device const float * hs,
        device const float * res,
        device const float * rb,
        device const float * rs,
        device       float * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BLOCK_THREADS = 128;
    constexpr int N_SG          = 4;

    threadgroup float4 s_x4[1024]; // 16 KiB, 16-byte aligned (up to d_in = 4096)
    threadgroup float * s_x = (threadgroup float *) s_x4;

    const int tok = int(tgpig.y);
    const int r0  = (int(tgpig.x) * N_SG + int(sgitg)) * 2;
    const int d4  = args.d_in >> 2;

    device const float4 * x4 = (device const float4 *)(x + uint64_t(tok) * uint64_t(args.d_in));
    for (int k = int(tiitg); k < d4; k += BLOCK_THREADS) {
        s_x4[k] = x4[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (r0 >= args.d_out) {
        return;
    }

    const bool has1 = (r0 + 1 < args.d_out);
    device const char * w0_ptr = wo + uint64_t(r0) * args.wo_nb1;
    device const char * w1_ptr = has1 ? (wo + uint64_t(r0 + 1) * args.wo_nb1) : w0_ptr;

    float acc0 = 0.0f, acc1 = 0.0f;
    if constexpr (IS_F16) {
        device const half4 * w0 = (device const half4 *) w0_ptr;
        device const half4 * w1 = (device const half4 *) w1_ptr;
        for (int k = int(tiisg); k < d4; k += 32) {
            const float4 xv  = s_x4[k];
            const float4 wv0 = float4(w0[k]);
            acc0 = fma(wv0.x, xv.x, fma(wv0.y, xv.y, fma(wv0.z, xv.z, fma(wv0.w, xv.w, acc0))));
            if (has1) {
                const float4 wv1 = float4(w1[k]);
                acc1 = fma(wv1.x, xv.x, fma(wv1.y, xv.y, fma(wv1.z, xv.z, fma(wv1.w, xv.w, acc1))));
            }
        }
    } else {
        device const block_q8_0 * w0 = (device const block_q8_0 *) w0_ptr;
        device const block_q8_0 * w1 = (device const block_q8_0 *) w1_ptr;
        const int n_blk  = args.d_in / QK8_0;
        const int b_lane = int(tiisg) >> 2;
        const int sub    = int(tiisg) & 3;
        const int q0     = sub * 8;
        for (int b = b_lane; b < n_blk; b += 8) {
            threadgroup const float4 * sx = (threadgroup const float4 *)(s_x + b * 32 + q0);
            const float4 x0 = sx[0];
            const float4 x1 = sx[1];
            device const block_q8_0 * b0 = w0 + b;
            device const int8_t * q_0 = b0->qs + q0;
            float s0 = fma(float(q_0[0]), x0.x, fma(float(q_0[1]), x0.y, fma(float(q_0[2]), x0.z, float(q_0[3]) * x0.w)));
            s0 = fma(float(q_0[4]), x1.x, fma(float(q_0[5]), x1.y, fma(float(q_0[6]), x1.z, fma(float(q_0[7]), x1.w, s0))));
            acc0 = fma(float(b0->d), s0, acc0);
            if (has1) {
                device const block_q8_0 * b1 = w1 + b;
                device const int8_t * q_1 = b1->qs + q0;
                float s1 = fma(float(q_1[0]), x0.x, fma(float(q_1[1]), x0.y, fma(float(q_1[2]), x0.z, float(q_1[3]) * x0.w)));
                s1 = fma(float(q_1[4]), x1.x, fma(float(q_1[5]), x1.y, fma(float(q_1[6]), x1.z, fma(float(q_1[7]), x1.w, s1))));
                acc1 = fma(float(b1->d), s1, acc1);
            }
        }
    }
    acc0 = simd_sum(acc0);
    if (has1) {
        acc1 = simd_sum(acc1);
    }
    if (tiisg == 0) {
        const uint64_t idx0 = uint64_t(tok) * uint64_t(args.d_out) + uint64_t(r0);
        const float hb0 = (args.has_hb != 0) ? (args.hb_vec != 0 ? hb[r0] : hb[0]) : 0.0f;
        const float hs0 = (args.hs_vec != 0) ? hs[r0] : hs[0];
        const float rb0 = (args.rb_vec != 0) ? rb[r0] : rb[0];
        const float rs0 = (args.rs_vec != 0) ? rs[r0] : rs[0];
        dst[idx0] = fma(acc0 + hb0, hs0, (res[idx0] + rb0) * rs0);
        if (has1) {
            const int r1 = r0 + 1;
            const uint64_t idx1 = idx0 + 1;
            const float hb1 = (args.has_hb != 0) ? (args.hb_vec != 0 ? hb[r1] : hb[0]) : 0.0f;
            const float hs1 = (args.hs_vec != 0) ? hs[r1] : hs[0];
            const float rb1 = (args.rb_vec != 0) ? rb[r1] : rb[0];
            const float rs1 = (args.rs_vec != 0) ? rs[r1] : rs[0];
            dst[idx1] = fma(acc1 + hb1, hs1, (res[idx1] + rb1) * rs1);
        }
    }
}

typedef decltype(kernel_zaya_wo_res<false>) kernel_zaya_wo_res_t;
template [[host_name("kernel_zaya_wo_res_q8_0")]] kernel kernel_zaya_wo_res_t kernel_zaya_wo_res<false>;
template [[host_name("kernel_zaya_wo_res_f16")]]  kernel kernel_zaya_wo_res_t kernel_zaya_wo_res<true>;

template <int D, int BLOCK_THREADS>
static inline void zaya_router_linear_gelu(
        threadgroup const float4 * s_in4,
        device      const float  * w,
        device      const float  * b,
        threadgroup       float  * s_out,
        int                        tid) {
    constexpr int SUB_WARP = 8;
    constexpr int N_SUB    = BLOCK_THREADS / SUB_WARP;
    constexpr int D4       = D >> 2;
    constexpr int K_ITERS  = D4 / SUB_WARP;
    const int sub_id   = tid / SUB_WARP;
    const int sub_lane = tid & (SUB_WARP - 1);

    float4 h_reg[K_ITERS];
    FOR_UNROLL (int ki = 0; ki < K_ITERS; ++ki) {
        h_reg[ki] = s_in4[ki * SUB_WARP + sub_lane];
    }

    for (int r = sub_id; r < D; r += N_SUB) {
        device const float4 * wr = (device const float4 *)(w + uint64_t(r) * uint64_t(D));
        float acc = 0.0f;
        FOR_UNROLL (int ki = 0; ki < K_ITERS; ++ki) {
            const float4 wv = wr[ki * SUB_WARP + sub_lane];
            const float4 hv = h_reg[ki];
            acc = fma(wv.x, hv.x, fma(wv.y, hv.y, fma(wv.z, hv.z, fma(wv.w, hv.w, acc))));
        }
        acc += simd_shuffle_xor(acc, ushort(4));
        acc += simd_shuffle_xor(acc, ushort(2));
        acc += simd_shuffle_xor(acc, ushort(1));
        if (sub_lane == 0) {
            s_out[r] = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < D) {
        const float v = s_out[tid] + b[tid];
        s_out[tid] = 0.5f * v * (1.0f + erf_approx<float>(v * SQRT_2_INV));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <int D, int BLOCK_THREADS>
kernel void kernel_zaya_router_mlp_topk1(
        constant ggml_metal_kargs_zaya_router_mlp_topk1 & args,
        device const float   * x,
        device const float   * norm_w,
        device const float   * fc1,
        device const float   * fc1_b,
        device const float   * fc2,
        device const float   * fc2_b,
        device const float   * out_w,
        device const float   * bal_bias,
        device       float   * out_weights,
        device       int32_t * out_safe_idx,
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int N_SG     = BLOCK_THREADS / 32;
    constexpr int SUB_WARP = 8;
    constexpr int N_SUB    = BLOCK_THREADS / SUB_WARP;
    constexpr int D4       = D >> 2;
    constexpr int K_ITERS  = D4 / SUB_WARP;

    threadgroup float4 s_h4[D4];
    threadgroup float4 s_tmp4[D4];
    threadgroup float  s_red[N_SG];
    threadgroup float * s_h   = (threadgroup float *) s_h4;
    threadgroup float * s_tmp = (threadgroup float *) s_tmp4;

    const int tid = int(tiitg);
    const int tok = int(tgpig);

    // 1. RMSNorm + norm_w
    const float xv = (tid < D) ? x[uint64_t(tok) * uint64_t(D) + uint64_t(tid)] : 0.0f;
    float ss = simd_sum(xv * xv);
    if (tiisg == 0) {
        s_red[sgitg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        float t = (int(tiisg) < N_SG) ? s_red[tiisg] : 0.0f;
        t = simd_sum(t);
        if (tiisg == 0) {
            s_red[0] = rsqrt(t / float(D) + args.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < D) {
        s_h[tid] = xv * s_red[0] * norm_w[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. fc1 + bias + gelu_erf
    zaya_router_linear_gelu<D, BLOCK_THREADS>(s_h4, fc1, fc1_b, s_tmp, tid);

    // 3. fc2 + bias + gelu_erf
    zaya_router_linear_gelu<D, BLOCK_THREADS>(s_tmp4, fc2, fc2_b, s_h, tid);

    // 4. out_w projection -> s_tmp[0..n_out-1]
    {
        const int sub_id   = tid / SUB_WARP;
        const int sub_lane = tid & (SUB_WARP - 1);
        for (int r = sub_id; r < args.n_out; r += N_SUB) {
            device const float4 * wo = (device const float4 *)(out_w + uint64_t(r) * uint64_t(D));
            float acc = 0.0f;
            FOR_UNROLL (int ki = 0; ki < K_ITERS; ++ki) {
                const float4 wv = wo[ki * SUB_WARP + sub_lane];
                const float4 hv = s_h4[ki * SUB_WARP + sub_lane];
                acc = fma(wv.x, hv.x, fma(wv.y, hv.y, fma(wv.z, hv.z, fma(wv.w, hv.w, acc))));
            }
            acc += simd_shuffle_xor(acc, ushort(4));
            acc += simd_shuffle_xor(acc, ushort(2));
            acc += simd_shuffle_xor(acc, ushort(1));
            if (sub_lane == 0) {
                s_tmp[r] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. Simdgroup-0 Softmax + BalBias + TopK(k=1) + Trailing Skip-Expert Mask
    if (sgitg == 0) {
        const int lane   = int(tiisg);
        const float logit = (lane < args.n_out) ? s_tmp[lane] : -INFINITY;
        const float max_l = simd_max(logit);
        const float ex    = (lane < args.n_out) ? exp(logit - max_l) : 0.0f;
        const float sum   = simd_sum(ex);
        const float prob  = (lane < args.n_out) ? (ex / sum) : 0.0f;

        float best_v = (lane < args.n_out) ? (prob + bal_bias[lane]) : -INFINITY;
        int   best_i = lane;
        FOR_UNROLL (ushort mask = 16; mask > 0; mask >>= 1) {
            const float ov = simd_shuffle_xor(best_v, mask);
            const int   oi = simd_shuffle_xor(best_i, mask);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        const float win_prob = simd_shuffle(prob, ushort(best_i));
        if (lane == 0) {
            const int32_t n_exp   = args.n_out - 1;
            const bool    is_skip = (best_i >= n_exp);
            out_weights[tok]      = is_skip ? 0.0f : win_prob;
            out_safe_idx[tok]     = is_skip ? (n_exp - 1) : int32_t(best_i);
        }
    }
}

typedef decltype(kernel_zaya_router_mlp_topk1<128, 256>) kernel_zaya_router_mlp_topk1_t;
template [[host_name("kernel_zaya_router_mlp_topk1_d128")]] kernel kernel_zaya_router_mlp_topk1_t kernel_zaya_router_mlp_topk1<128, 256>;
template [[host_name("kernel_zaya_router_mlp_topk1_d256")]] kernel kernel_zaya_router_mlp_topk1_t kernel_zaya_router_mlp_topk1<256, 512>;
template [[host_name("kernel_zaya_router_mlp_topk1_d512")]] kernel kernel_zaya_router_mlp_topk1_t kernel_zaya_router_mlp_topk1<512, 512>;

template <int HD>
kernel void kernel_zaya_cca_qk_norm(
        constant ggml_metal_kargs_zaya_cca_qk_norm & args,
        device const float * q_proj,
        device const float * k_proj,
        device const float * h_grp,
        device const float * qk_temp,
        device       float * out_q,
        device       float * out_k,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int N_SG = HD / 32;
    threadgroup float s_red[N_SG];

    const int d   = int(tiitg);
    const int kv  = int(tgpig.x);
    const int tok = int(tgpig.y);

    const uint64_t n_embd_q = uint64_t(args.n_head_q)  * uint64_t(HD);
    const uint64_t n_embd_k = uint64_t(args.n_head_kv) * uint64_t(HD);
    const uint64_t conv_ch  = n_embd_q + n_embd_k;

    const float kp = k_proj[(uint64_t(tok) * uint64_t(args.n_head_kv) + uint64_t(kv)) * uint64_t(HD) + uint64_t(d)];
    device const float * q_tok  = q_proj + uint64_t(tok) * n_embd_q;
    device const float * h_tok  = h_grp  + uint64_t(tok) * conv_ch;
    device       float * oq_tok = out_q  + uint64_t(tok) * n_embd_q;

    float k_res_sum = 0.0f;
    for (int g = 0; g < args.n_kv_grp; ++g) {
        const uint64_t h = uint64_t(kv * args.n_kv_grp + g);
        const float q_res = 0.5f * (q_tok[h * uint64_t(HD) + uint64_t(d)] + kp);
        k_res_sum += q_res;
        const float q_val = q_res + h_tok[h * uint64_t(HD) + uint64_t(d)];

        float ss = simd_sum(q_val * q_val);
        if (tiisg == 0) {
            s_red[sgitg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            float t = (int(tiisg) < N_SG) ? s_red[tiisg] : 0.0f;
            t = simd_sum(t);
            if (tiisg == 0) {
                s_red[0] = rsqrt(t / float(HD) + args.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float q_inv = s_red[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        oq_tok[h * uint64_t(HD) + uint64_t(d)] = q_val * q_inv;
    }

    const float k_res = k_res_sum * (1.0f / float(args.n_kv_grp));
    const float k_val = k_res + h_tok[n_embd_q + uint64_t(kv) * uint64_t(HD) + uint64_t(d)];

    float ss = simd_sum(k_val * k_val);
    if (tiisg == 0) {
        s_red[sgitg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        float t = (int(tiisg) < N_SG) ? s_red[tiisg] : 0.0f;
        t = simd_sum(t);
        if (tiisg == 0) {
            s_red[0] = rsqrt(t / float(HD) + args.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float k_inv = s_red[0];

    out_k[(uint64_t(tok) * uint64_t(args.n_head_kv) + uint64_t(kv)) * uint64_t(HD) + uint64_t(d)] = k_val * k_inv * qk_temp[kv];
}

typedef decltype(kernel_zaya_cca_qk_norm<128>) kernel_zaya_cca_qk_norm_t;
template [[host_name("kernel_zaya_cca_qk_norm_hd128")]] kernel kernel_zaya_cca_qk_norm_t kernel_zaya_cca_qk_norm<128>;
template [[host_name("kernel_zaya_cca_qk_norm_hd64")]]  kernel kernel_zaya_cca_qk_norm_t kernel_zaya_cca_qk_norm<64>;

// Fused ZAYA CCA Depthwise (d_k = 2, F16) + Grouped (g_k = 2, F16) Temporal Conv1d.
// Replaces 10-13 unfused ops (CPY f16->f32, CONT transpose, 2x MUL, 2x ADD, 2x MUL_MAT, 2x ADD) with 1 kernel!
template <int HD>
kernel void kernel_zaya_cca_conv_dw_grp_f16_k2(
        constant ggml_metal_kargs_zaya_cca_conv_dw_grp & args,
        device const float * pad_in,
        device const half2 * w_dw,
        device const float * dw_bias,
        device const char  * w_grp,
        device const float * grp_bias,
        device       float * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    threadgroup float s_h0[HD];
    threadgroup float s_h1[HD];

    const int     o      = int(tiitg);
    const int64_t g      = int64_t(tgpig.x);
    const int64_t ts     = int64_t(tgpig.y);
    const int64_t seq    = ts / int64_t(args.slice_tok);
    const int64_t t      = ts - seq * int64_t(args.slice_tok);
    const int64_t ch     = int64_t(args.n_grp) * HD;
    const int64_t g_off  = g * HD;
    const int64_t ch_idx = g_off + o;

    const float2 dw  = float2(w_dw[ch_idx]);
    const float  dwb = (args.has_dw_bias != 0) ? dw_bias[ch_idx] : 0.0f;
    device const float * p_base = pad_in + (seq * int64_t(args.pad_len) + t) * ch + ch_idx;
    const float p0 = p_base[0];
    const float p1 = p_base[ch];
    const float p2 = p_base[2 * ch];
    s_h0[o] = fma(dw.y, p1, fma(dw.x, p0, dwb));
    s_h1[o] = fma(dw.y, p2, fma(dw.x, p1, dwb));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const char   * w_base = w_grp + uint64_t(g) * args.w_nb2 + uint64_t(o) * args.w_nb1;
    device const half4  * w0     = (device const half4  *) w_base;
    device const half4  * w1     = (device const half4  *)(w_base + args.w_nb3);
    threadgroup const float4 * x0 = (threadgroup const float4 *) s_h0;
    threadgroup const float4 * x1 = (threadgroup const float4 *) s_h1;

    float4 acc = float4(0.0f);
    FOR_UNROLL (int k = 0; k < (HD >> 2); ++k) {
        acc = fma(float4(w0[k]), x0[k], acc);
        acc = fma(float4(w1[k]), x1[k], acc);
    }
    float out_v = (acc.x + acc.y) + (acc.z + acc.w);
    if (args.has_grp_bias != 0) {
        out_v += grp_bias[ch_idx];
    }
    dst[ts * ch + ch_idx] = out_v;
}

typedef decltype(kernel_zaya_cca_conv_dw_grp_f16_k2<128>) kernel_zaya_cca_conv_dw_grp_f16_k2_t;
template [[host_name("kernel_zaya_cca_conv_dw_grp_f16_k2_hd128")]] kernel kernel_zaya_cca_conv_dw_grp_f16_k2_t kernel_zaya_cca_conv_dw_grp_f16_k2<128>;
template [[host_name("kernel_zaya_cca_conv_dw_grp_f16_k2_hd64")]]  kernel kernel_zaya_cca_conv_dw_grp_f16_k2_t kernel_zaya_cca_conv_dw_grp_f16_k2<64>;

// Fused Sigmoid + optional Bias + Top-K + Normalize + Scale MoE Router (Inkling2 / DeepSeek-V3 style).
// Single-simdgroup register-resident (zero threadgroup memory, zero barriers), supports n_exp <= 256, k <= 16.
// Replaces 7-8 separate dispatches (SIGMOID, [ADD], ARGSORT, GET_ROWS, SUM_ROWS, CLAMP, DIV, [SCALE]) with 1 kernel!
kernel void kernel_topk_moe_sigmoid_bias_f32(
        constant ggml_metal_kargs_topk_moe_sigmoid & args,
        device const char  * logits_buf,
        device const float * bias_buf,
        device       char  * ids_buf,
        device       char  * w_buf,
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const int tok = int(tgpig);
    if (tok >= args.n_tok) {
        return;
    }

    const int lane  = int(tiisg);
    const int n_exp = args.n_exp;
    const int k     = args.k;

    device const float * logits  = (device const float *)(logits_buf + uint64_t(tok) * args.logits_nb1);
    device     int32_t * out_ids = (device     int32_t *)(ids_buf    + uint64_t(tok) * args.ids_nb1);
    device       float * out_w   = (device       float *)(w_buf      + uint64_t(tok) * args.w_nb1);

    float r_prob[8];
    float r_score[8];
    FOR_UNROLL (int e = 0; e < 8; ++e) {
        const int idx = lane + e * 32;
        if (idx < n_exp) {
            const float p = 1.0f / (1.0f + exp(-logits[idx]));
            r_prob[e]  = p;
            r_score[e] = (args.has_bias != 0) ? (p + bias_buf[idx]) : p;
        } else {
            r_prob[e]  = 0.0f;
            r_score[e] = -INFINITY;
        }
    }

    float sel_probs[16];
    float w_sum = 0.0f;
    for (int j = 0; j < k; ++j) {
        float best_v = -INFINITY;
        int   best_i = n_exp;
        FOR_UNROLL (int e = 0; e < 8; ++e) {
            const int idx = lane + e * 32;
            const float v = r_score[e];
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
        FOR_UNROLL (ushort mask = 16; mask > 0; mask >>= 1) {
            const float ov = simd_shuffle_xor(best_v, mask);
            const int   oi = simd_shuffle_xor(best_i, mask);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        const int win_lane = best_i & 31;
        const int win_e    = best_i >> 5;
        float my_p = 0.0f;
        if (lane == win_lane) {
            FOR_UNROLL (int e = 0; e < 8; ++e) {
                if (e == win_e) {
                    my_p       = r_prob[e];
                    r_score[e] = -INFINITY;
                }
            }
        }
        const float win_p = simd_shuffle(my_p, ushort(win_lane));
        if (lane == 0) {
            out_ids[j]   = int32_t(best_i);
            sel_probs[j] = win_p;
            w_sum       += win_p;
        }
    }

    if (lane == 0) {
        const float denom = clamp(w_sum, args.clamp_min, args.clamp_max);
        const float inv   = args.w_scale / denom;
        for (int j = 0; j < k; ++j) {
            out_w[j] = sel_probs[j] * inv;
        }
    }
}

// Fused ZAYA Router Down Projection: MUL_MAT(f32[d_in, d_out], x) + ADD(bias) [+ MUL(prev_h, eda_scale) + ADD].
// Replaces 2-4 dispatches with 1 coalesced SRAM-cached F32 matvec + epilogue!
kernel void kernel_zaya_router_down_f32(
        constant ggml_metal_kargs_zaya_router_down & args,
        device const float * w,
        device const float * x,
        device const float * bias,
        device const float * prev_h,
        device const float * eda_scale,
        device       float * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BLOCK_THREADS = 128;
    constexpr int N_SG          = 4;
    threadgroup float4 s_x4[1024]; // 16 KiB, supports d_in <= 4096

    const int tok = int(tgpig.y);
    const int r   = int(tgpig.x) * N_SG + int(sgitg);
    const int d4  = args.d_in >> 2;

    device const float4 * x4 = (device const float4 *)(x + uint64_t(tok) * uint64_t(args.d_in));
    for (int k = int(tiitg); k < d4; k += BLOCK_THREADS) {
        s_x4[k] = x4[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (r >= args.d_out) {
        return;
    }

    device const float4 * wr = (device const float4 *)(w + uint64_t(r) * uint64_t(args.d_in));
    float4 acc4 = float4(0.0f);
    for (int k = int(tiisg); k < d4; k += 32) {
        acc4 = fma(wr[k], s_x4[k], acc4);
    }
    const float acc = simd_sum((acc4.x + acc4.y) + (acc4.z + acc4.w));
    if (tiisg == 0) {
        const uint64_t out_i = uint64_t(tok) * uint64_t(args.d_out) + uint64_t(r);
        float out_v = acc + bias[r];
        if (args.has_eda != 0) {
            const float eda = (args.eda_vec != 0) ? eda_scale[r] : eda_scale[0];
            out_v = fma(prev_h[out_i], eda, out_v);
        }
        dst[out_i] = out_v;
    }
}

// Fused Inkling2 BlockAttentionResidual: [RMS_NORM(last)] + CONCAT(prev, last, 1) + MUL_MAT(q, stacked) + SCALE + SOFT_MAX + DSV4_MOE_WSUM.
// Register-resident float4 implementation: loads q_w and last ONCE into float4 registers (zero 16 KiB s_last shmem),
// fuses all n_prev+1 dot reductions behind ONE single threadgroup_barrier!
// Grid: (n_tok, 1, 1), threadgroup: (256, 1, 1). Supports n_embd <= 4096 (mult of 4), n_prev <= 31.
kernel void kernel_inkling_block_attn_res_f32(
        constant ggml_metal_kargs_inkling_block_attn_res & args,
        device const char  * prev_buf,
        device const char  * last_buf,
        device const float * q_w,
        device       char  * out_buf,
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BLOCK_THREADS = 256;
    constexpr int N_SG          = 8;
    threadgroup float s_red[32][N_SG]; // 1 KiB
    threadgroup float s_scores[32];    // 128 B

    const int tok = int(tgpig);
    if (tok >= args.n_tok) {
        return;
    }
    const int tid    = int(tiitg);
    const int d4     = args.n_embd >> 2;
    const int n_prev = args.n_prev;
    const int n_blk  = n_prev + 1;

    device const float4 * last4 = (device const float4 *)(last_buf + uint64_t(tok) * args.last_nb1);
    device const float4 * qw4   = (device const float4 *) q_w;

    // 1. Load last & q_w ONCE into registers (at most 4 float4s per thread for n_embd <= 4096)
    float4 l_reg[4];
    float4 q_reg[4];
    float ss_part = 0.0f;
    FOR_UNROLL (int k = 0; k < 4; ++k) {
        const int idx = tid + k * BLOCK_THREADS;
        if (idx < d4) {
            const float4 lv = last4[idx];
            l_reg[k] = lv;
            q_reg[k] = qw4[idx];
            if (args.norm_last != 0) {
                ss_part = fma(lv.x, lv.x, fma(lv.y, lv.y, fma(lv.z, lv.z, fma(lv.w, lv.w, ss_part))));
            }
        }
    }

    if (args.norm_last != 0) {
        const float ss = simd_sum(ss_part);
        if (tiisg == 0) { s_red[0][sgitg] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            float t = (int(tiisg) < N_SG) ? s_red[0][tiisg] : 0.0f;
            t = simd_sum(t);
            if (tiisg == 0) { s_scores[0] = rsqrt(t / float(args.n_embd) + args.eps); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float rms_inv = s_scores[0];
        FOR_UNROLL (int k = 0; k < 4; ++k) {
            if (tid + k * BLOCK_THREADS < d4) {
                l_reg[k] *= rms_inv;
            }
        }
    }

    // 2. Compute ALL n_blk dot products in registers with ZERO inner barriers
    {
        float dp = 0.0f;
        FOR_UNROLL (int k = 0; k < 4; ++k) {
            if (tid + k * BLOCK_THREADS < d4) {
                const float4 p = q_reg[k] * l_reg[k];
                dp += (p.x + p.y) + (p.z + p.w);
            }
        }
        const float sd = simd_sum(dp);
        if (tiisg == 0) { s_red[n_prev][sgitg] = sd; }
    }

    device const char * prev_tok = prev_buf + uint64_t(tok) * args.prev_nb2;
    for (int b = 0; b < n_prev; ++b) {
        device const float4 * pb4 = (device const float4 *)(prev_tok + uint64_t(b) * args.prev_nb1);
        float dp = 0.0f;
        FOR_UNROLL (int k = 0; k < 4; ++k) {
            const int idx = tid + k * BLOCK_THREADS;
            if (idx < d4) {
                const float4 p = q_reg[k] * pb4[idx];
                dp += (p.x + p.y) + (p.z + p.w);
            }
        }
        const float sd = simd_sum(dp);
        if (tiisg == 0) { s_red[b][sgitg] = sd; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Simdgroup-0 reduces all n_blk scores + softmax in 1 warp
    if (sgitg == 0) {
        const int lane = int(tiisg);
        float sc = -INFINITY;
        if (lane < n_blk) {
            float sum8 = (s_red[lane][0] + s_red[lane][1]) + (s_red[lane][2] + s_red[lane][3])
                       + (s_red[lane][4] + s_red[lane][5]) + (s_red[lane][6] + s_red[lane][7]);
            sc = sum8 * args.scale;
        }
        const float mx = simd_max(sc);
        const float ex = (lane < n_blk) ? exp(sc - mx) : 0.0f;
        const float sm = simd_sum(ex);
        if (lane < n_blk) {
            s_scores[lane] = ex / sm;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Vectorized weighted sum -> out
    device float4 * out4 = (device float4 *)(out_buf + uint64_t(tok) * args.out_nb1);
    const float w_last = s_scores[n_prev];
    FOR_UNROLL (int k = 0; k < 4; ++k) {
        const int idx = tid + k * BLOCK_THREADS;
        if (idx < d4) {
            float4 acc = l_reg[k] * w_last;
            for (int b = 0; b < n_prev; ++b) {
                device const float4 * pb4 = (device const float4 *)(prev_tok + uint64_t(b) * args.prev_nb1);
                acc = fma(pb4[idx], s_scores[b], acc);
            }
            out4[idx] = acc;
        }
    }
}

// Fused Inkling2 Static ShortConv step (d_conv = 3, kernel = 4, n_seq_tokens = 1):
// Replaces CONCAT + CPY(state) + SSM_CONV + ADD + [SCALE] (4-5 dispatches -> 1 kernel across 144 calls/token!).
// Alias-safe: reads p0, p1, p2 into registers BEFORE writing updated dst_state = {p1, p2, x0}.
kernel void kernel_inkling_shortconv_step_f32(
        constant ggml_metal_kargs_inkling_shortconv_step & args,
        device const char   * prev_buf,
        device const char   * x_buf,
        device const float4 * w_buf,
        device       char   * dst_st_buf,
        device       char   * out_buf,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    const int c = int(tgpig.x) * 128 + int(tiitg);
    const int s = int(tgpig.y);
    if (c >= args.C || s >= args.n_seqs) {
        return;
    }

    device const float * prev_c = (device const float *)(prev_buf   + uint64_t(s) * args.prev_nb2   + uint64_t(c) * args.prev_nb1);
    device       float * dst_c  = (device       float *)(dst_st_buf + uint64_t(s) * args.dst_st_nb2 + uint64_t(c) * args.dst_st_nb1);
    device const float * x_s    = (device const float *)(x_buf      + uint64_t(s) * args.x_nb1);
    device       float * out_s  = (device       float *)(out_buf    + uint64_t(s) * args.out_nb1);

    const float  p0 = prev_c[0];
    const float  p1 = prev_c[1];
    const float  p2 = prev_c[2];
    const float  x0 = x_s[c];
    const float4 w  = w_buf[c];

    dst_c[0] = p1;
    dst_c[1] = p2;
    dst_c[2] = x0;

    float y = fma(w.w, x0, fma(w.z, p2, fma(w.y, p1, w.x * p0))) + x0;
    if (args.has_scale != 0) {
        y *= args.scale;
    }
    out_s[c] = y;
}

// Fused SIGMOID(g) * x (gated attention output on Inkling2 / Qwen4)
kernel void kernel_sigmoid_mul_f32(
        constant ggml_metal_kargs_sigmoid_mul & args,
        device const float * g,
        device const float * x,
        device       float * dst,
        uint tid [[thread_position_in_grid]]) {
    const int i = int(tid);
    if (i < args.ne) {
        dst[i] = x[i] / (1.0f + exp(-g[i]));
    }
}

// Fused ZAYA post-MLP expert weighting + ZayaResidualScaling:
//   dst[t, d] = (h[t, d] * w[t] + hb[d]) * hs[d] + (r[t, d] + rb[d]) * rs[d]
// Replaces MUL(exps, weight) + 5-op ZayaResidualScaling (6 ops -> 1 kernel across 40 layers!).
kernel void kernel_zaya_wmul_res_scale_f32(
        constant ggml_metal_kargs_zaya_wmul_res_scale & args,
        device const float * h,
        device const float * w,
        device const float * hb,
        device const float * hs,
        device const float * r,
        device const float * rb,
        device const float * rs,
        device       float * dst,
        uint2 gid [[thread_position_in_grid]]) {
    const int d   = int(gid.x);
    const int tok = int(gid.y);
    if (d >= args.n_embd || tok >= args.n_tok) {
        return;
    }
    const uint64_t idx = uint64_t(tok) * uint64_t(args.n_embd) + uint64_t(d);
    const float hv  = h[idx] * w[tok];
    const float hbv = (args.hb_vec != 0) ? hb[d] : hb[0];
    const float hsv = (args.hs_vec != 0) ? hs[d] : hs[0];
    const float rbv = (args.rb_vec != 0) ? rb[d] : rb[0];
    const float rsv = (args.rs_vec != 0) ? rs[d] : rs[0];
    dst[idx] = fma(hv + hbv, hsv, (r[idx] + rbv) * rsv);
}

// 3D/4D Tucker direct core contraction (F16, F32, Q8_0) with optional u_e and scale.
kernel void kernel_tucker_core_direct(
        constant ggml_metal_kargs_tucker_contract & args,
        device const char * core,
        device const char * z_in,
        device const char * ids,
        device const char * u_e,
        device const char * scale,
        device       char * dst,
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint2 tpitg [[thread_position_in_threadgroup]]) {
    const int pair = int(tgpig.y);
    const int s    = pair % args.n_used;
    const int t    = pair / args.n_used;
    const int lane = int(tpitg.x);
    const int row  = int(tpitg.y);
    const int o    = int(tgpig.x) * 4 + row;

    const int e = *(device const int *) (ids + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);
    device float * dst_p = (device float *) (dst + uint64_t(s) * args.nb_d1 + uint64_t(t) * args.nb_d2);

    if (o >= args.r_out) {
        return;
    }
    if (e < 0 || e >= args.n_expert) {
        if (lane == 0) {
            dst_p[o] = 0.0f;
        }
        return;
    }
    const bool has_ue    = (args.flags & 1) != 0;
    const bool ue_f16    = (args.flags & 2) != 0;
    const bool has_scale = (args.flags & 4) != 0;
    const bool scale_f16 = (args.flags & 8) != 0;

    float sc = 1.0f;
    if (has_scale) {
        sc = scale_f16 ? float(((device const half *) scale)[e]) : ((device const float *) scale)[e];
    }
    if (sc == 0.0f) {
        if (lane == 0) {
            dst_p[o] = 0.0f;
        }
        return;
    }

    const int xs = (args.n_x == 1) ? 0 : s;
    device const float * z_col = (device const float *) (z_in + uint64_t(xs) * args.nb_z1 + uint64_t(t) * args.nb_z2);
    device const char  * ue_e  = has_ue ? (u_e + uint64_t(e) * args.nb_ue1) : nullptr;

    float sum = 0.0f;
    const int k_begin = has_ue ? 0 : e;
    const int k_end   = has_ue ? args.r_e : (e + 1);
    for (int k = k_begin; k < k_end; ++k) {
        float uk = 1.0f;
        if (has_ue) {
            uk = ue_f16 ? float(((device const half *) ue_e)[k]) : ((device const float *) ue_e)[k];
            if (uk == 0.0f) {
                continue;
            }
        }
        device const char * row_p = core + uint64_t(o) * args.nb_c1 + uint64_t(k) * args.nb_c2;
        float acc = 0.0f;
        if (args.core_kind == 0) {
            device const half * w = (device const half *) row_p;
            for (int i = lane; i < args.r_in; i += 32) {
                acc = fma(float(w[i]), z_col[i], acc);
            }
        } else if (args.core_kind == 1) {
            device const float * w = (device const float *) row_p;
            for (int i = lane; i < args.r_in; i += 32) {
                acc = fma(w[i], z_col[i], acc);
            }
        } else {
            device const block_q8_0 * blks = (device const block_q8_0 *) row_p;
            const int nb = args.r_in / QK8_0;
            for (int b = lane; b < nb; b += 32) {
                const float d = float(blks[b].d);
                device const int8_t * qs = blks[b].qs;
                device const float  * zb = z_col + b * QK8_0;
                float bacc = 0.0f;
                for (int j = 0; j < QK8_0; ++j) {
                    bacc = fma(float(qs[j]), zb[j], bacc);
                }
                acc = fma(d, bacc, acc);
            }
        }
        sum = fma(uk, acc, sum);
    }

    sum = simd_sum(sum);
    if (lane == 0) {
        dst_p[o] = sum * sc;
    }
}

// 3D/4D Tucker prefill mode-3/4 reduction (eliminates transpose + cont + tiny-K batched GEMM).
kernel void kernel_tucker_mode3_reduce(
        constant ggml_metal_kargs_tucker_contract & args,
        device const char * all_c,
        device const char * u_e,
        device const char * ids,
        device const char * scale,
        device       char * dst,
        uint2 gid [[thread_position_in_grid]]) {
    const int o    = int(gid.x);
    const int pair = int(gid.y);
    if (o >= args.r_out) {
        return;
    }
    const int s = pair % args.n_used;
    const int t = pair / args.n_used;
    const int e = *(device const int *) (ids + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);
    device float * dst_p = (device float *) (dst + uint64_t(s) * args.nb_d1 + uint64_t(t) * args.nb_d2);
    if (e < 0 || e >= args.n_expert) {
        dst_p[o] = 0.0f;
        return;
    }
    const bool ue_f16    = (args.flags & 2) != 0;
    const bool has_scale = (args.flags & 4) != 0;
    const bool scale_f16 = (args.flags & 8) != 0;
    float sc = 1.0f;
    if (has_scale) {
        sc = scale_f16 ? float(((device const half *) scale)[e]) : ((device const float *) scale)[e];
    }
    if (sc == 0.0f) {
        dst_p[o] = 0.0f;
        return;
    }
    const int xs = (args.n_x == 1) ? 0 : s;
    device const float * c_col = (device const float *) (all_c + uint64_t(xs) * args.nb_c1 + uint64_t(t) * args.nb_c2);
    device const char  * ue_e  = u_e + uint64_t(e) * args.nb_ue1;
    float acc = 0.0f;
    for (int k = 0; k < args.r_e; ++k) {
        const float uk = ue_f16 ? float(((device const half *) ue_e)[k]) : ((device const float *) ue_e)[k];
        acc = fma(uk, c_col[o + k * args.r_out], acc);
    }
    dst_p[o] = acc * sc;
}
