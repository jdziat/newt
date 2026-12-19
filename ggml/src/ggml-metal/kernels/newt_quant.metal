#include "common.h"
#include "dequantize.h"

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
        if (sg_n * SN < nr1) {
            auto sA = tA.slice(0, 0);
            auto sB = tB.slice(0, 0);
            mm.run(sB, sA, cT);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * sc_sg = sc + sgitg * (SM * SN);
    if (sg_n * SN < nr1) {
        auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_sg, dextents<int32_t, 2>(SM, SN));
        cT.store(tC);
    }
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
        if (sg_n * SN < nr1) {
            auto sA = tA.slice(0, 0);
            auto sB = tB.slice(0, 0);
            mm.run(sB, sA, cT);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * sc_sg = sc + sgitg * (SM * SN);
    if (sg_n * SN < nr1) {
        auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_sg, dextents<int32_t, 2>(SM, SN));
        cT.store(tC);
    }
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
        if (sg_n * SN < nr1) {
            auto sA = tA.slice(0, 0);
            auto sB = tB.slice(0, 0);
            mm.run(sB, sA, cT);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * sc_sg = sc + sgitg * (SM * SN);
    if (sg_n * SN < nr1) {
        auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_sg, dextents<int32_t, 2>(SM, SN));
        cT.store(tC);
    }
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
        if (sg_n * SN < nr1) {
            auto sA = tA.slice(0, 0);
            auto sB = tB.slice(0, 0);
            mm.run(sB, sA, cT);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * sc_sg = sc + sgitg * (SM * SN);
    if (sg_n * SN < nr1) {
        auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_sg, dextents<int32_t, 2>(SM, SN));
        cT.store(tC);
    }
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
        if (sg_n * SN < nr1) {
            auto sA = tA.slice(0, 0);
            auto sB = tB.slice(0, 0);
            mm.run(sB, sA, cT);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * sc_sg = sc + sgitg * (SM * SN);
    if (sg_n * SN < nr1) {
        auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_sg, dextents<int32_t, 2>(SM, SN));
        cT.store(tC);
    }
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
    // Cooperatively load LUT into threadgroup SRAM (2b: 1024, 4b: 512, 6b: 64, 8b: 256 floats)
    const int lut_elems = (args.bits == 2) ? 1024 : (args.bits == 4) ? 512 : (args.bits == 6) ? 64 : 256;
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
    } else if (args.bits == 4) {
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
    } else if (args.bits == 6) {
        const int n_quads   = args.d_in / 4;
        const int grp_quads = args.group_size / 4;
        device const float4 * x4 = (device const float4 *) x_col;
        for (int qi = int(tiisg); qi < n_quads; qi += 32) {
            const int g = qi / grp_quads;
            const float4 xv = x4[qi];
            for (int r = 0; r < nr; ++r) {
                const float sc = float(((device const half *)(s_base + uint64_t(r) * args.nb_s1))[g]);
                device const uchar * wp = (device const uchar *)(w_base + uint64_t(r) * args.nb_p1) + qi * 3;
                const uint u = uint(wp[0]) | (uint(wp[1]) << 8) | (uint(wp[2]) << 16);
                const float4 wv = float4(s_lut[ u        & 63u], s_lut[(u >>  6) & 63u],
                                         s_lut[(u >> 12) & 63u], s_lut[(u >> 18) & 63u]);
                acc[r] = fma(sc, dot(xv, wv), acc[r]);
            }
        }
    } else {
        // 8-bit: 1 weight per byte, 4 weights per float4
        const int n_quads   = args.d_in / 4;
        const int grp_quads = args.group_size / 4;
        device const float4 * x4 = (device const float4 *) x_col;
        for (int qi = int(tiisg); qi < n_quads; qi += 32) {
            const int g = qi / grp_quads;
            const float4 xv = x4[qi];
            for (int r = 0; r < nr; ++r) {
                const float sc = float(((device const half *)(s_base + uint64_t(r) * args.nb_s1))[g]);
                device const uchar * wp = (device const uchar *)(w_base + uint64_t(r) * args.nb_p1) + qi * 4;
                const float4 wv = float4(s_lut[wp[0]], s_lut[wp[1]], s_lut[wp[2]], s_lut[wp[3]]);
                acc[r] = fma(sc, dot(xv, wv), acc[r]);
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

    const int lut_elems = (args.bits == 2) ? 1024 : (args.bits == 4) ? 512 : (args.bits == 6) ? 64 : 256;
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
            } else if (args.bits == 4) {
                const int b0 = (k >> 1) + half_k * 8;
                threadgroup half2 * d2 = (threadgroup half2 *) d4;
                FOR_UNROLL (int c = 0; c < 8; ++c) {
                    d2[c] = sc_v * half2(lut2[w_row[b0 + c]]);
                }
            } else if (args.bits == 6) {
                const int b0 = ((k >> 2) * 3) + half_k * 12;
                FOR_UNROLL (int q = 0; q < 4; ++q) {
                    const uint u = uint(w_row[b0 + q * 3 + 0]) | (uint(w_row[b0 + q * 3 + 1]) << 8) | (uint(w_row[b0 + q * 3 + 2]) << 16);
                    d4[q] = sc_v * half4(s_lut[ u        & 63u], s_lut[(u >>  6) & 63u],
                                         s_lut[(u >> 12) & 63u], s_lut[(u >> 18) & 63u]);
                }
            } else {
                const int b0 = k + half_k * 16;
                FOR_UNROLL (int q = 0; q < 4; ++q) {
                    d4[q] = sc_v * half4(s_lut[w_row[b0 + q * 4 + 0]], s_lut[w_row[b0 + q * 4 + 1]],
                                         s_lut[w_row[b0 + q * 4 + 2]], s_lut[w_row[b0 + q * 4 + 3]]);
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
        if (sg_n * SN < nr1) {
            auto sA = tA.slice(0, 0);
            auto sB = tB.slice(0, 0);
            mm.run(sB, sA, cT);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * sc_sg = sc + sgitg * (SM * SN);
    if (sg_n * SN < nr1) {
        auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_sg, dextents<int32_t, 2>(SM, SN));
        cT.store(tC);
    }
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

    const int   lut_elems = (args.bits == 2) ? 1024 : (args.bits == 4) ? 512 : (args.bits == 6) ? 64 : 256;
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
                    } else if (args.bits == 4) {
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
                    } else if (args.bits == 6) {
                        const int b0 = (k >> 2) * 3;
                        FOR_UNROLL (int q = 0; q < 8; ++q) {
                            const uint u = uint(w_row[b0 + q * 3 + 0]) | (uint(w_row[b0 + q * 3 + 1]) << 8) | (uint(w_row[b0 + q * 3 + 2]) << 16);
                            sa4[q] = sc_v * half4(s_lut[ u        & 63u], s_lut[(u >>  6) & 63u],
                                                  s_lut[(u >> 12) & 63u], s_lut[(u >> 18) & 63u]);
                        }
                    } else {
                        FOR_UNROLL (int q = 0; q < 8; ++q) {
                            sa4[q] = sc_v * half4(s_lut[w_row[k + q * 4 + 0]], s_lut[w_row[k + q * 4 + 1]],
                                                  s_lut[w_row[k + q * 4 + 2]], s_lut[w_row[k + q * 4 + 3]]);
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
        if (sg_n * SN < nr1) {
            auto sA = tA.slice(0, 0);
            auto sB = tB.slice(0, 0);
            mm.run(sB, sA, cT);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * sc_sg = sc + sgitg * (SM * SN);
    if (sg_n * SN < nr1) {
        auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_sg, dextents<int32_t, 2>(SM, SN));
        cT.store(tC);
    }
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
