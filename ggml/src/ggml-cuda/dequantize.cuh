#include "common.cuh"

static __device__ __forceinline__ void dequantize_q4_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q4_0 * x = (const block_q4_0 *) vx;

    const float d = x[ib].d;

    const int vui = x[ib].qs[iqs];

    v.x = vui & 0xF;
    v.y = vui >> 4;

    v.x = (v.x - 8.0f) * d;
    v.y = (v.y - 8.0f) * d;
}

static __device__ __forceinline__ void dequantize_q4_1(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q4_1 * x = (const block_q4_1 *) vx;

    const float2 dm = __half22float2(x[ib].dm);

    const int vui = x[ib].qs[iqs];

    v.x = vui & 0xF;
    v.y = vui >> 4;

    v.x = (v.x * dm.x) + dm.y;
    v.y = (v.y * dm.x) + dm.y;
}

static __device__ __forceinline__ void dequantize_q5_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q5_0 * x = (const block_q5_0 *) vx;

    const float d = x[ib].d;

    uint32_t qh;
    memcpy(&qh, x[ib].qh, sizeof(qh));

    const int xh_0 = ((qh >> (iqs +  0)) << 4) & 0x10;
    const int xh_1 = ((qh >> (iqs + 12))     ) & 0x10;

    v.x = ((x[ib].qs[iqs] & 0xf) | xh_0);
    v.y = ((x[ib].qs[iqs] >>  4) | xh_1);

    v.x = (v.x - 16.0f) * d;
    v.y = (v.y - 16.0f) * d;
}

static __device__ __forceinline__ void dequantize_q5_1(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q5_1 * x = (const block_q5_1 *) vx;

    const float2 dm = __half22float2(x[ib].dm);

    uint32_t qh;
    memcpy(&qh, x[ib].qh, sizeof(qh));

    const int xh_0 = ((qh >> (iqs +  0)) << 4) & 0x10;
    const int xh_1 = ((qh >> (iqs + 12))     ) & 0x10;

    v.x = ((x[ib].qs[iqs] & 0xf) | xh_0);
    v.y = ((x[ib].qs[iqs] >>  4) | xh_1);

    v.x = (v.x * dm.x) + dm.y;
    v.y = (v.y * dm.x) + dm.y;
}

static __device__ __forceinline__ void dequantize_q8_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q8_0 * x = (const block_q8_0 *) vx;

    const float d = x[ib].d;

    v.x = x[ib].qs[iqs + 0];
    v.y = x[ib].qs[iqs + 1];

    v.x *= d;
    v.y *= d;
}

static __device__ const float nf4_dequant_table[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
    0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
};

static __device__ __forceinline__ void dequantize_nf4(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_nf4 * x = (const block_nf4 *) vx;

    const float d = __half2float(x[ib].d);
    const uint8_t byte = x[ib].qs[iqs];

    v.x = nf4_dequant_table[byte & 0x0F] * d;
    v.y = nf4_dequant_table[byte >> 4]    * d;
}

// TQ3_0: Uniform 3-bit quantization. val = (idx - 4) * d.
static __device__ __forceinline__ void dequantize_tq3_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_tq3_0 * x = (const block_tq3_0 *) vx;

    const float d = __half2float(x[ib].d);

    // v.x: element at position iqs (0..15)
    const int j0 = iqs;
    const uint8_t lo0 = (x[ib].qs[j0/4] >> (2*(j0%4))) & 0x3;
    const uint8_t hi0 = (x[ib].qh[j0/8] >> (j0%8)) & 0x1;
    const int idx0 = (int)(lo0 | (hi0 << 2));

    // v.y: element at position iqs + 16
    const int j1 = iqs + 16;
    const uint8_t lo1 = (x[ib].qs[j1/4] >> (2*(j1%4))) & 0x3;
    const uint8_t hi1 = (x[ib].qh[j1/8] >> (j1%8)) & 0x1;
    const int idx1 = (int)(lo1 | (hi1 << 2));

    v.x = ((float)idx0 - 3.5f) * d;
    v.y = ((float)idx1 - 3.5f) * d;
}
