#include "common.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#include "mmid.cuh"

static __device__ __forceinline__ uint8_t compute_ue4m3_scale(float amax) {
    if (!(amax > 0.0f) || !isfinite(amax)) {
        return 0u;
    }

    const float target = amax * (1.0f / 6.0f);
    if (target >= 448.0f) {
        return 0x7Eu; // 448.0f (max finite UE4M3; never emit 0x7F NaN)
    }
    if (target < 0.015625f) {
        // Subnormal UE4M3: m * 2^-9, m in 1..7 (m==8 yields 0x08 = 0.015625f)
        int m = (int) ceilf(target * 512.0f);
        if (m < 1) {
            m = 1;
        }
        if (m > 8) {
            m = 8;
        }
        return (uint8_t) m;
    }

    const uint32_t u     = __float_as_uint(target);
    int            fexp  = (int) ((u >> 23) & 0xFFu) - 127;
    uint32_t       fmant = u & 0x7FFFFFu;
    uint32_t       m3    = fmant >> 20;
    if (fmant & 0xFFFFFu) {
        ++m3;
        if (m3 == 8u) {
            m3 = 0u;
            ++fexp;
        }
    }

    uint32_t code = ((uint32_t) (fexp + 7) << 3) | m3;
    if (code > 0x7Eu) {
        code = 0x7Eu;
    }
    return (uint8_t) code;
}

// Quantize FP32 activations into block_fp4_mmq for Blackwell native NVFP4 (B=16, UE4M3, sequential E2M1 nibbles).
// Each block_fp4_mmq holds 256 values = 4 groups of 64 values = 16 sub-blocks of 16 values:
//   d4[0..3]: 4 packed UE4M3 scales per uint32 (16 bytes total)
//   qs[0..127]: 256 sequential E2M1 nibbles (low nibble = even elem, high nibble = odd elem)
static __global__ void quantize_mmq_nvfp4(const float * __restrict__ x,
                                          const int32_t * __restrict__ ids,
                                          void * __restrict__ vy,
                                          const int64_t ne00,
                                          const int64_t s01,
                                          const int64_t s02,
                                          const int64_t s03,
                                          const int64_t ne0,
                                          const int     ne1,
                                          const int     ne2) {
    constexpr int vals_per_warp = QK_NVFP4; // 64 values = 4 sub-blocks of 16

    const int warp_id    = threadIdx.y;
    const int lane_id_32 = threadIdx.x;
    const int nwarps     = blockDim.y;

    const int64_t warp_start_offset = ((int64_t) blockIdx.y * nwarps + warp_id) * vals_per_warp;
    if (warp_start_offset >= ne0) {
        return;
    }

    const int64_t i1 = blockIdx.x;
    const int64_t i2 = blockIdx.z % ne2;
    const int64_t i3 = blockIdx.z / ne2;

    const int32_t raw_i01 = ids ? ids[i1] : (int32_t) i1;
    const int64_t i01     = raw_i01 >= 0 ? (int64_t) raw_i01 : 0;
    const int64_t i02     = i2;
    const int64_t i03     = i3;

    block_fp4_mmq * y = (block_fp4_mmq *) vy;

    constexpr int64_t block_fp4_mmq_size = 4 * QK_NVFP4; // 256 values
    const int64_t     ib0                = (int64_t) blockIdx.z * ((int64_t) ne1 * (ne0 / block_fp4_mmq_size));
    const int64_t     ib                 = ib0 + (warp_start_offset / block_fp4_mmq_size) * ne1 + blockIdx.x;
    const int64_t     quad_idx_in_block  = (warp_start_offset % block_fp4_mmq_size) / vals_per_warp;

    const int group_id      = lane_id_32 >> 2; // 0..7
    const int lane_in_group = lane_id_32 & 3;  // 0..3
    const int base          = group_id << 2;   // 0, 4, 8, ..., 28
    char2 *   yqs2          = (char2 *) y[ib].qs;

    const int64_t base_pos = i03 * s03 + i02 * s02 + i01 * s01;

    uint8_t scales[4];

#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int64_t i0 = warp_start_offset + b * 32 + lane_id_32;
        const float   xi = (i0 < ne00) ? x[base_pos + i0] : 0.0f;

        // Reduce amax independently across the two 16-lane sub-blocks (lanes 0..15 and 16..31).
        float amax = fabsf(xi);
#pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, mask, 16));
        }

        const uint8_t e = compute_ue4m3_scale(amax);
        scales[2 * b + 0] = e;
        scales[2 * b + 1] = (uint8_t) __shfl_sync(0xFFFFFFFF, (int) e, 16, WARP_SIZE);

        const float d_val = ggml_cuda_ue4m3_to_fp32(e);
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
        const float inv_s = (e == 0u) ? 0.0f : (1.0f / d_val);
#else
        const float inv_s = (e == 0u) ? 0.0f : __frcp_rn(d_val);
#endif

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080
        const float scaled_val = xi * inv_s;

        const float val0 = __shfl_sync(0xFFFFFFFF, scaled_val, base + 0, WARP_SIZE);
        const float val1 = __shfl_sync(0xFFFFFFFF, scaled_val, base + 1, WARP_SIZE);
        const float val2 = __shfl_sync(0xFFFFFFFF, scaled_val, base + 2, WARP_SIZE);
        const float val3 = __shfl_sync(0xFFFFFFFF, scaled_val, base + 3, WARP_SIZE);

        if (lane_in_group == 0) {
            __nv_fp4x4_e2m1 fp4_packed(make_float4(val0, val1, val2, val3));
            yqs2[quad_idx_in_block * 16 + b * 8 + group_id] = *(char2 *) &fp4_packed;
        }
#else
        const uint8_t q_val = ggml_cuda_float_to_fp4_e2m1(xi, inv_s);

        const uint8_t q0 = __shfl_sync(0xFFFFFFFF, q_val, base + 0, WARP_SIZE);
        const uint8_t q1 = __shfl_sync(0xFFFFFFFF, q_val, base + 1, WARP_SIZE);
        const uint8_t q2 = __shfl_sync(0xFFFFFFFF, q_val, base + 2, WARP_SIZE);
        const uint8_t q3 = __shfl_sync(0xFFFFFFFF, q_val, base + 3, WARP_SIZE);

        if (lane_in_group == 0) {
            char2 q;
            q.x = (char) ((q1 << 4) | q0);
            q.y = (char) ((q3 << 4) | q2);
            yqs2[quad_idx_in_block * 16 + b * 8 + group_id] = q;
        }
#endif
    }

    if (lane_id_32 == 0) {
        y[ib].d4[quad_idx_in_block] =
            ((uint32_t) scales[0])       |
            ((uint32_t) scales[1] <<  8) |
            ((uint32_t) scales[2] << 16) |
            ((uint32_t) scales[3] << 24);
    }
}

static void quantize_mmq_nvfp4_cuda(const float *                    x,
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
    GGML_ASSERT(ne0 % (4 * QK_NVFP4) == 0);

    constexpr int nwarps         = 8;
    constexpr int vals_per_warp  = QK_NVFP4;
    constexpr int vals_per_block = nwarps * vals_per_warp;

    const int64_t block_num_y = (ne0 + vals_per_block - 1) / vals_per_block;
    const dim3    num_blocks(ne1, block_num_y, ne2 * ne3);
    const dim3    block_size(WARP_SIZE, nwarps, 1);

    quantize_mmq_nvfp4<<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2);
}

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    switch (args.type_x) {
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0>(ctx, args, stream);
            break;
        case GGML_TYPE_TQ4_0:
            mul_mat_q_case<GGML_TYPE_TQ4_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0>(ctx, args, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_q_case<GGML_TYPE_MXFP4>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_q_case<GGML_TYPE_NVFP4>(ctx, args, stream);
            break;
        case GGML_TYPE_NF4:
            mul_mat_q_case<GGML_TYPE_NF4>(ctx, args, stream);
            break;
        case GGML_TYPE_TQ3_0:
            mul_mat_q_case<GGML_TYPE_TQ3_0>(ctx, args, stream);
            break;
        case GGML_TYPE_PQ3_0:
            mul_mat_q_case<GGML_TYPE_PQ3_0>(ctx, args, stream);
            break;
        case GGML_TYPE_PQ4_0:
            mul_mat_q_case<GGML_TYPE_PQ4_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       *  dst_d = (float       *)  dst->data;

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool use_stream_k = (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA)
                            || GGML_CUDA_CC_IS_CDNA(cc);

    // TODO: tighter pool buffer size vs q8 path
    const bool use_native_mxfp4 = blackwell_mma_available(cc) && src0->type == GGML_TYPE_MXFP4;
    const bool use_native_nvfp4 = blackwell_mma_available(cc) && src0->type == GGML_TYPE_NVFP4;
    const bool use_native_fp4   = use_native_mxfp4 || use_native_nvfp4;

    if (!ids) {
        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1 +
            get_mmq_x_max_host(cc)*sizeof(block_q8_1_mmq);
        const bool needs_fwht_buf = (src0->type == GGML_TYPE_PQ3_0 || src0->type == GGML_TYPE_PQ4_0 || src0->type == GGML_TYPE_PQ5_0 || src0->type == GGML_TYPE_TQ4_0 || src0->type == GGML_TYPE_TQ3_0);
        const bool can_cache_mmq = !use_native_fp4 && !needs_fwht_buf;
        const int  cache_mode    = 1 + (int) mmq_get_q8_1_ds_layout(src0->type);

        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12_in = src1->nb[2] / ts_src1;
        const int64_t s13_in = src1->nb[3] / ts_src1;

        void * y_ptr = nullptr;
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
        if (can_cache_mmq) {
            y_ptr = ctx.get_q8_1_cache_buf(nbytes_src1_q8_1);
        }

        if (y_ptr != nullptr) {
            const auto & ck = ctx.q8_1_cache;
            const bool hit = ck.valid && ck.mode == cache_mode && ck.src1_data == (const void *) src1_d &&
                ck.ne10 == ne10 && ck.ne11 == ne11 && ck.ne12 == ne12 && ck.ne13 == ne13 &&
                ck.s11 == s11 && ck.s12 == s12_in && ck.s13 == s13_in;
            if (!hit) {
                quantize_mmq_q8_1_cuda(src1_d, nullptr, y_ptr, src0->type, ne10, s11, s12_in, s13_in, ne10_padded,
                                       ne11, ne12, ne13, stream);
                CUDA_CHECK(cudaGetLastError());
                const ggml_tensor * base = src1->view_src ? src1->view_src : src1;
                ctx.q8_1_cache.valid      = true;
                ctx.q8_1_cache.src1_data  = (const void *) src1_d;
                ctx.q8_1_cache.base_start = (uintptr_t) base->data;
                ctx.q8_1_cache.base_end   = ctx.q8_1_cache.base_start + ggml_nbytes(base);
                ctx.q8_1_cache.ne10       = ne10;
                ctx.q8_1_cache.ne11       = ne11;
                ctx.q8_1_cache.ne12       = ne12;
                ctx.q8_1_cache.ne13       = ne13;
                ctx.q8_1_cache.s11        = s11;
                ctx.q8_1_cache.s12        = s12_in;
                ctx.q8_1_cache.s13        = s13_in;
                ctx.q8_1_cache.mode       = cache_mode;
            }
        } else {
            src1_q8_1.alloc(nbytes_src1_q8_1);
            y_ptr = src1_q8_1.get();
            if (use_native_mxfp4) {
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_mxfp4_cuda(src1_d, nullptr, y_ptr, src0->type, ne10, s11, s12_in, s13_in, ne10_padded,
                                        ne11, ne12, ne13, stream);
            } else if (use_native_nvfp4) {
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_nvfp4_cuda(src1_d, nullptr, y_ptr, src0->type, ne10, s11, s12_in, s13_in, ne10_padded,
                                        ne11, ne12, ne13, stream);
            } else {
                const bool needs_fwht = (src0->type == GGML_TYPE_PQ3_0 || src0->type == GGML_TYPE_PQ4_0 || src0->type == GGML_TYPE_PQ5_0);
                if (needs_fwht) {
                    const size_t needed = (size_t)(ne10_padded * ne11 * ne12 * ne13) * sizeof(float);
                    set_fwht_buffer(ctx.get_fwht_tmp(needed), needed);
                }
                quantize_mmq_q8_1_cuda(src1_d, nullptr, y_ptr, src0->type, ne10, s11, s12_in, s13_in, ne10_padded,
                                       ne11, ne12, ne13, stream);
                if (needs_fwht) {
                    set_fwht_buffer(nullptr, 0);
                }
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_fp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) /
                                    (8 * QK_MXFP4 * sizeof(int))  // block_fp4_mmq holds 256 values (8 MXFP4 or 4 NVFP4 blocks)
                                :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        const mmq_args args = {
            src0_d, src0->type, (const int *) y_ptr, nullptr, nullptr, dst_d,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            use_stream_k, ne1};
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream);
        return;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    GGML_ASSERT(ne1 == n_expert_used);

    // Skipped (MoE-Skip sentinel exp_id < 0) rows are already zeroed by ggml_cuda_mmid_zero_skipped
    // in ggml_cuda_mul_mat_id before dispatching to ggml_cuda_mul_mat_q.
    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    // Pad ids_dst by get_mmq_x_max_host(cc) because mul_mat_q loads a full mmq_x tile of ids_dst_shared,
    // and zero the padded tail so mul_mat_q never reads uninitialized pool memory.
    const int64_t ids_dst_pad = get_mmq_x_max_host(cc);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + ids_dst_pad);
    ggml_cuda_pool_alloc<int32_t> expert_bounds(ctx.pool(), ne02 + 1);

    {
        GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = nb12 / nb11;

        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), expert_bounds.get(),
            ne02, ne12, n_expert_used, ne11, si1, sis1, stream);
        CUDA_CHECK(cudaGetLastError());
        if (ids_dst_pad > 0) {
            CUDA_CHECK(cudaMemsetAsync(ids_dst.get() + ne_get_rows, 0, (size_t) ids_dst_pad * sizeof(int32_t), stream));
        }
    }

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * sizeof(block_q8_1)/QK8_1 +
        get_mmq_x_max_host(cc)*sizeof(block_q8_1_mmq);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);

    const int64_t ne11_flat = ne12*n_expert_used;
    const int64_t ne12_flat = 1;
    const int64_t ne13_flat = 1;

    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;

        if (use_native_mxfp4) {
            quantize_mmq_mxfp4_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                                    ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        } else if (use_native_nvfp4) {
            quantize_mmq_nvfp4_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                                    ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        } else {
            // PolarQuant: PQ4_0 uses fused FWHT+Q8_1 kernel (no buffer needed).
            // PQ3_0 still needs separate FWHT buffer path.
            const bool needs_fwht_buf = (src0->type == GGML_TYPE_PQ3_0 || src0->type == GGML_TYPE_PQ5_0);
            if (needs_fwht_buf) {
                const size_t needed = (size_t)(ne10_padded * ne11_flat * ne12_flat * ne13_flat) * sizeof(float);
                set_fwht_buffer(ctx.get_fwht_tmp(needed), needed);
            }
            quantize_mmq_q8_1_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            if (needs_fwht_buf) {
                set_fwht_buffer(nullptr, 0);
            }
        }
        CUDA_CHECK(cudaGetLastError());
    }

    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (8 * QK_MXFP4 * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    const mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1.get(), ids_dst.get(), expert_bounds.get(), dst_d,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02, ne02, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        use_stream_k, ne12};

    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream);
}

void ggml_cuda_op_mul_mat_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];

    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    const int64_t row_diff = row_high - row_low;
    const int64_t stride01 = ne00 / ggml_blck_size(src0->type);

    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    // The stream-k decomposition is only faster for recent NVIDIA GPUs.
    // Also its fixup needs to allocate a temporary buffer in the memory pool.
    // There are multiple parallel CUDA streams for src1_ncols != ne11 which would introduce a race condition for this buffer.
    const bool use_stream_k = ((GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA)
                            || GGML_CUDA_CC_IS_CDNA(cc))
                            && src1_ncols == ne11;
    const mmq_args args = {
        src0_dd_i, src0->type, (const int *) src1_ddq_i, nullptr, nullptr, dst_dd_i,
        ne00, row_diff, src1_ncols, stride01, ne11, nrows_dst,
        1, 1, 0, 0, 0,
        1, 1, 0, 0, 0,
        use_stream_k, src1_ncols};

    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_padded_row_size);
}

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    bool mmq_supported;

    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_TQ4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_NF4:
        case GGML_TYPE_TQ3_0:
        case GGML_TYPE_PQ3_0:
        case GGML_TYPE_PQ4_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
            mmq_supported = true;
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    if (turing_mma_available(cc)) {
        return true;
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        return false;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q2_K:
                    return ne11 <= 128;
                case GGML_TYPE_Q6_K:
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;

}
