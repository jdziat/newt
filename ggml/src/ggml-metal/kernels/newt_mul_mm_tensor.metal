#include "common.h"
#include "dequantize.h"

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

#ifdef GGML_METAL_HAS_TENSOR

constant bool    FC_mul_mm_bc_inp    [[function_constant(FC_MUL_MM + 0)]];
constant bool    FC_mul_mm_bc_out    [[function_constant(FC_MUL_MM + 1)]];
constant int32_t FC_mul_mm_epi_mode  [[function_constant(FC_MUL_MM + 2)]];
constant bool    FC_mul_mm_write_f32 [[function_constant(FC_MUL_MM + 3)]];
constant bool    FC_mul_mm_write_f16 [[function_constant(FC_MUL_MM + 4)]];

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

// Skinny-M Metal 4 NAX GEMM (NR0=64, NR1=16, NK=64, 4 independent execution_simdgroup 16x16x64 tiles)
// Keeps M5 Pro Neural Accelerators active for speculative verify and small-batch decode (n_tok = 4..47)
// with strict bounds clamping on src0/src1/dst so n_tok < 16 never reads or writes out of bounds.
template<typename S0, typename S0_4x4, typename S0_8x8, typename S1, typename S1_2x4, typename S1_8x8, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &), typename T0, typename T0_4x4, typename T1, typename T1_2x4>
kernel void kernel_mul_mm_tensor_skinny(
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
    constexpr int NR1 = 16;
    constexpr int NK  = 64;
    constexpr int SM  = 16; // NR0 / 4
    constexpr int SN  = 16; // NR1

    threadgroup S0    * sa = (threadgroup S0    *)(shmem);
    threadgroup S1    * sb = (threadgroup S1    *)(shmem + NR0 * NK * sizeof(S0));
    threadgroup float * sc = (threadgroup float *)(shmem);

    const int im = tgpig.z;
    const int r0 = tgpig.y * NR0;
    const int r1 = tgpig.x * NR1;

    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;
    if (nr0 <= 0 || nr1 <= 0) {
        return;
    }

    const short row_t = tiitg >> 1;      // 0 .. 63
    const short il0   = tiitg & 1;       // 0 or 1 (32 elems along K)
    const short row_b = tiitg >> 3;      // 0 .. 15
    const short col_b = (tiitg & 7) * 8; // 0, 8, ..., 56 (8 elems along K)

    const short lr0 = row_t < nr0 ? row_t : nr0 - 1;
    const short lr1 = row_b < nr1 ? row_b : nr1 - 1;

    const int i12 = im % args.ne12;
    const int i13 = im / args.ne12;

    const uint64_t offset0 = (i12 / args.r2) * args.nb02 + (i13 / args.r3) * args.nb03;

    const short il_init = (nl == 1) ? 0 : ((nl == 2) ? 0 : (2 * il0));
    const short blk_off = (nl == 1) ? (2 * il0) : ((nl == 2) ? il0 : 0);
    short il = il_init;

    device const block_q * x = (device const block_q *)(src0 + args.nb01 * (r0 + lr0) + offset0) + blk_off;

    const short iy = 32 * il0;
    device const T1 * y = (device const T1 *)(src1
        + args.nb13 * i13
        + args.nb12 * i12
        + args.nb11 * (r1 + lr1)
        + args.nb10 * col_b);

    auto tA = tensor<threadgroup S0, dextents<int32_t, 2>, tensor_inline>(sa + sgitg * SM * NK, dextents<int32_t, 2>(NK, SM));
    auto tB = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb,                   dextents<int32_t, 2>(NK, SN));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(SN, SM, NK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm;

    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();

    threadgroup S0_4x4 * sa_dst = (threadgroup S0_4x4 *)(sa + NK * row_t + 32 * il0);
    threadgroup S1_2x4 * sb_dst = (threadgroup S1_2x4 *)(sb + NK * row_b + col_b);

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
            threadgroup S1 * sb_s = sb + NK * row_b + col_b;
            for (short i = 0; i < 8; ++i) {
                sb_s[i] = (loop_k + col_b + i < args.ne00) ? (S1) y[i] : S1(0);
            }
        } else {
            device const T1_2x4 * y_src = (device const T1_2x4 *) y;
            sb_dst[0] = (S1_2x4)(y_src[0]);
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

    threadgroup float * sc_sg = sc + sgitg * (SM * SN);
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_sg, dextents<int32_t, 2>(SM, SN));
    cT.store(tC);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const int sr0  = r0 + sgitg * SM;
    const int snr0 = min(SM, args.ne0 - sr0);
    if (snr0 > 0 && tiisg < snr0) {
        for (int j = 0; j < nr1; ++j) {
            device float * D = (device float *) dst + sr0 + (r1 + j) * args.ne0 + im * args.ne1 * args.ne0;
            D[tiisg] = sc_sg[j * SM + tiisg];
        }
    }
}

typedef decltype(kernel_mul_mm_tensor_skinny<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, float4x4, 1, dequantize_f32, float, float4x4, float, float2x4>) mul_mm_tensor_skinny_t;

template [[host_name("kernel_mul_mm_tensor_skinny_f32_f32")]]     kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_f16_f32")]]     kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,     half,   half4x4,   float, float2x4>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_tensor_skinny_bf16_f32")]]    kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<bfloat, bfloat4x4, simdgroup_bfloat8x8, bfloat, bfloat2x4, simdgroup_bfloat8x8, bfloat4x4,     1,     dequantize_bf16,    bfloat, bfloat4x4, float, float2x4>;
#endif
template [[host_name("kernel_mul_mm_tensor_skinny_q4_0_f32")]]    kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_q4_1_f32")]]    kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_1,    2,     dequantize_q4_1,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_q5_0_f32")]]    kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_0,    2,     dequantize_q5_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_q5_1_f32")]]    kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_1,    2,     dequantize_q5_1,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_q8_0_f32")]]    kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_mxfp4_f32")]]   kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_q2_K_f32")]]    kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_q3_K_f32")]]    kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q3_K,    QK_NL, dequantize_q3_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_q4_K_f32")]]    kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_q5_K_f32")]]    kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_q6_K_f32")]]    kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_iq2_xxs_f32")]] kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_iq2_xs_f32")]]  kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_iq3_xxs_f32")]] kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_iq3_s_f32")]]   kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_iq2_s_f32")]]   kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_iq1_s_f32")]]   kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_iq1_m_f32")]]   kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_iq4_nl_f32")]]  kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_nl,  2,     dequantize_iq4_nl,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_iq4_xs_f32")]]  kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  float, float2x4>;

template [[host_name("kernel_mul_mm_tensor_skinny_f32_f16")]]     kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_f16_f16")]]     kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,     half,   half4x4,   half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_q4_0_f16")]]    kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_q4_1_f16")]]    kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_1,    2,     dequantize_q4_1,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_q5_0_f16")]]    kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_0,    2,     dequantize_q5_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_q5_1_f16")]]    kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_1,    2,     dequantize_q5_1,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_q8_0_f16")]]    kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_mxfp4_f16")]]   kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_q2_K_f16")]]    kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_q3_K_f16")]]    kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q3_K,    QK_NL, dequantize_q3_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_q4_K_f16")]]    kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_q5_K_f16")]]    kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_q6_K_f16")]]    kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_iq2_xxs_f16")]] kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_iq2_xs_f16")]]  kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_iq3_xxs_f16")]] kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_iq3_s_f16")]]   kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_iq2_s_f16")]]   kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_iq1_s_f16")]]   kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_iq1_m_f16")]]   kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_iq4_nl_f16")]]  kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_nl,  2,     dequantize_iq4_nl,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tensor_skinny_iq4_xs_f16")]]  kernel mul_mm_tensor_skinny_t kernel_mul_mm_tensor_skinny<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  half, half2x4>;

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

constant bool    FC_flash_attn_ext_has_mask  [[function_constant(FC_FLASH_ATTN_EXT + 0)]];
constant bool    FC_flash_attn_ext_has_sinks [[function_constant(FC_FLASH_ATTN_EXT + 1)]];
constant bool    FC_flash_attn_ext_has_bias  [[function_constant(FC_FLASH_ATTN_EXT + 2)]];
constant bool    FC_flash_attn_ext_has_scap  [[function_constant(FC_FLASH_ATTN_EXT + 3)]];
constant bool    FC_flash_attn_ext_has_kvpad [[function_constant(FC_FLASH_ATTN_EXT + 4)]];
constant bool    FC_flash_attn_ext_write_f16 [[function_constant(FC_FLASH_ATTN_EXT + 5)]];
constant bool    FC_flash_attn_ext_bc_mask   [[function_constant(FC_FLASH_ATTN_EXT + 10)]];
constant int32_t FC_flash_attn_ext_ns10      [[function_constant(FC_FLASH_ATTN_EXT + 20)]];
constant int32_t FC_flash_attn_ext_ns20      [[function_constant(FC_FLASH_ATTN_EXT + 21)]];

// Metal 4 NAX FlashAttention (F16 KV cache, Q=16, C=64, NSG=4)
template<int DK, int DV>
kernel void kernel_flash_attn_ext_nax_f16(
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

typedef decltype(kernel_flash_attn_ext_nax_f16<128, 128>) flash_attn_ext_nax_f16_t;
template [[host_name("kernel_flash_attn_ext_nax_f16_dk64_dv64")]]   kernel flash_attn_ext_nax_f16_t kernel_flash_attn_ext_nax_f16< 64,  64>;
template [[host_name("kernel_flash_attn_ext_nax_f16_dk80_dv80")]]   kernel flash_attn_ext_nax_f16_t kernel_flash_attn_ext_nax_f16< 80,  80>;
template [[host_name("kernel_flash_attn_ext_nax_f16_dk96_dv96")]]   kernel flash_attn_ext_nax_f16_t kernel_flash_attn_ext_nax_f16< 96,  96>;
template [[host_name("kernel_flash_attn_ext_nax_f16_dk112_dv112")]] kernel flash_attn_ext_nax_f16_t kernel_flash_attn_ext_nax_f16<112, 112>;
template [[host_name("kernel_flash_attn_ext_nax_f16_dk128_dv128")]] kernel flash_attn_ext_nax_f16_t kernel_flash_attn_ext_nax_f16<128, 128>;
template [[host_name("kernel_flash_attn_ext_nax_f16_dk192_dv128")]] kernel flash_attn_ext_nax_f16_t kernel_flash_attn_ext_nax_f16<192, 128>;
template [[host_name("kernel_flash_attn_ext_nax_f16_dk256_dv256")]] kernel flash_attn_ext_nax_f16_t kernel_flash_attn_ext_nax_f16<256, 256>;

#endif
