#include "common-context.cuh"
#include "fattn-tile.cuh"

// Strided TQ3_0 -> FP16 tile loader for tiled FlashAttention (prefill / batched / non-contiguous KV views).
// Handles both standard uniform 3-bit TQ3_0 (pad == 0) and PolarQuant mode (pad stores FP16 L2 norm
// and payload is FWHT-rotated), matching convert.cu:dequantize_block_tq3_0 bit-for-bit.
static __global__ void dequantize_tq3_0_tile_to_fp16_kernel(
        const char * __restrict__ src,
        half       * __restrict__ dst,
        const int64_t ne0,
        const int64_t ne1,
        const int64_t ne2,
        const int64_t ne3,
        const size_t  nb1,
        const size_t  nb2,
        const size_t  nb3,
        const bool    use_lloyd_max) {
    const int lane = threadIdx.x;
    const int64_t nb_per_row   = ne0 / QK_TQ3_0;
    const int64_t total_blocks = nb_per_row * ne1 * ne2 * ne3;
    const int64_t stride_blk   = (int64_t) gridDim.x * (int64_t) blockDim.y;

    for (int64_t blk_idx = (int64_t) blockIdx.x * (int64_t) blockDim.y + (int64_t) threadIdx.y;
         blk_idx < total_blocks;
         blk_idx += stride_blk) {
        const int64_t ib  = blk_idx % nb_per_row;
        const int64_t row = blk_idx / nb_per_row;
        const int64_t i1  = row % ne1;
        const int64_t hs  = row / ne1;
        const int64_t i2  = hs % ne2;
        const int64_t i3  = hs / ne2;

        const block_tq3_0 * x =
            (const block_tq3_0 *) (src + (size_t) i3 * nb3 + (size_t) i2 * nb2 + (size_t) i1 * nb1) + ib;

        const float   d   = __half2float(x->d);
        const uint8_t lo  = (x->qs[lane / 4] >> (2 * (lane % 4))) & 0x3;
        const uint8_t hi  = (x->qh[lane / 8] >> (lane % 8)) & 0x1;
        const int     idx = (int) (lo | (hi << 2));
        float         val;
        if (use_lloyd_max) {
            constexpr float k_tq3_lloyd[8] = {
                -2.152f, -1.344f, -0.756f, -0.245f, 0.245f, 0.756f, 1.344f, 2.152f
            };
            val = k_tq3_lloyd[idx] * d;
        } else {
            val = ((float) idx - 3.5f) * d;
        }

        // PolarQuant: if pad contains non-zero FP16 L2 norm, apply inverse FWHT + denormalize
        ggml_half r_fp16;
        memcpy(&r_fp16, x->pad, sizeof(ggml_half));
        const float r = __half2float(r_fp16);
        if (r != 0.0f) {
            #pragma unroll
            for (int s = 1; s < 32; s <<= 1) {
                const float other = ggml_cuda_shfl_xor(val, s, 32);
                val = (lane & s) ? (other - val) : (val + other);
            }
            val *= (1.0f / 5.656854249f) * r; // 1/sqrt(32) * r
        }

        dst[blk_idx * QK_TQ3_0 + lane] = __float2half(val);
    }
}

static void dequantize_tq3_0_tensor_to_fp16_cuda(
        const ggml_tensor * src, half * dst, cudaStream_t stream) {
    GGML_ASSERT(src->type == GGML_TYPE_TQ3_0);
    GGML_ASSERT(src->nb[0] == sizeof(block_tq3_0));
    GGML_ASSERT(src->ne[0] % QK_TQ3_0 == 0);

    const int64_t ne0          = src->ne[0];
    const int64_t ne1          = src->ne[1];
    const int64_t ne2          = src->ne[2];
    const int64_t ne3          = src->ne[3];
    const int64_t total_blocks = (ne0 / QK_TQ3_0) * ne1 * ne2 * ne3;
    if (total_blocks == 0) {
        return;
    }

    constexpr int warps_per_cta = 4;
    const int64_t max_grid_x    = 65535LL * 16;
    const int64_t grid_x        = std::min<int64_t>((total_blocks + warps_per_cta - 1) / warps_per_cta, max_grid_x);
    const dim3 block_dim(QK_TQ3_0, warps_per_cta, 1);
    const dim3 grid_dim((unsigned int) grid_x, 1, 1);

    dequantize_tq3_0_tile_to_fp16_kernel<<<grid_dim, block_dim, 0, stream>>>(
        (const char *) src->data,
        dst,
        ne0, ne1, ne2, ne3,
        src->nb[1], src->nb[2], src->nb[3],
        ggml_cuda_tq3_lloyd_max_enabled());
    CUDA_CHECK(cudaGetLastError());
}

template <ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_tile_switch_head_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    switch (K->ne[0]) {
        case  40: {
            if constexpr (type_K == GGML_TYPE_F16 && type_V == GGML_TYPE_F16) {
                GGML_ASSERT(V->ne[0] == K->ne[0]);
                ggml_cuda_flash_attn_ext_tile_case< 40,  40, type_K, type_V>(ctx, dst);
            } else {
                GGML_ABORT("Unsupported head size");
            }
        } break;
        case  64: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 64,  64, type_K, type_V>(ctx, dst);
        } break;
        case  72: {
            if constexpr (type_K == GGML_TYPE_F16 && type_V == GGML_TYPE_F16) {
                GGML_ASSERT(V->ne[0] == K->ne[0]);
                ggml_cuda_flash_attn_ext_tile_case< 72,  72, type_K, type_V>(ctx, dst);
            } else {
                GGML_ABORT("Unsupported head size");
            }
        } break;
        case  80: {
            if constexpr (type_K == GGML_TYPE_F16 && type_V == GGML_TYPE_F16) {
                GGML_ASSERT(V->ne[0] == K->ne[0]);
                ggml_cuda_flash_attn_ext_tile_case< 80,  80, type_K, type_V>(ctx, dst);
            } else {
                GGML_ABORT("Unsupported head size");
            }
        } break;
        case  96: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 96,  96, type_K, type_V>(ctx, dst);
        } break;
        case 112: {
            if constexpr (type_K == GGML_TYPE_F16 && type_V == GGML_TYPE_F16) {
                GGML_ASSERT(V->ne[0] == K->ne[0]);
                ggml_cuda_flash_attn_ext_tile_case<112, 112, type_K, type_V>(ctx, dst);
            } else {
                GGML_ABORT("Unsupported head size");
            }
        } break;
        case 128: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<128, 128, type_K, type_V>(ctx, dst);
        } break;
        case 168: {
            if constexpr (type_K == GGML_TYPE_F16 && type_V == GGML_TYPE_F16) {
                GGML_ASSERT(V->ne[0] == K->ne[0]);
                ggml_cuda_flash_attn_ext_tile_case<168, 168, type_K, type_V>(ctx, dst);
            } else {
                GGML_ABORT("Unsupported head size");
            }
        } break;
        case 192: {
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_tile_case<192, 128, type_K, type_V>(ctx, dst);
        } break;
        case 256: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<256, 256, type_K, type_V>(ctx, dst);
        } break;
        case 320: {
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_tile_case<320, 256, type_K, type_V>(ctx, dst);
        } break;
        case 512: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<512, 512, type_K, type_V>(ctx, dst);
        } break;
        case 576: {
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_tile_case<576, 512, type_K, type_V>(ctx, dst);
        } break;
        default:
            GGML_ABORT("Unsupported head size");
    }
}

// The kernel reads K and V as they are if it is compiled for their types and Q has few columns per KV head,
// otherwise they are converted to FP16 on the host.
// Quantized data is read in whole blocks. Sparse attention is only implemented for FP16 data.
bool ggml_cuda_flash_attn_ext_tile_can_use_quant(const int cc, const ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    const bool compiled = (GGML_CUDA_FA_Q4_0_Q4_0 && K->type == GGML_TYPE_Q4_0 && V->type == GGML_TYPE_Q4_0) ||
                          (GGML_CUDA_FA_Q8_0_Q8_0 && K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0);
    if (!compiled || K->ne[0] % ggml_blck_size(K->type) != 0 || V->ne[0] % ggml_blck_size(V->type) != 0) {
        return false;
    }

#ifdef GGML_USE_HIP
    return !ggml_cuda_flash_attn_ext_tile_shall_use_sparse(cc, dst, K->ne[0], V->ne[0]);
#else
    // with Turing tensor cores the kernel is compiled for quantized K/V only with an indexed bias, see flash_attn_tile
    return !turing_mma_available(cc) || ggml_flash_attn_ext_bias_is_indexed(dst);
#endif // GGML_USE_HIP
}

// Whether the tile kernel is preferred over the vector and WMMA kernels for quantized K/V data, the caller checks the GPU.
bool ggml_cuda_flash_attn_ext_tile_shall_use_quant(const int cc, const ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];

    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    if (!ggml_cuda_flash_attn_ext_tile_can_use_quant(cc, dst) || logit_softcap != 0.0f) {
        return false;
    }

    // With many Q columns per KV head, dequantizing K/V in each tile can be slower than converting them to FP16 once.
    if (Q->ne[1]*(Q->ne[2]/K->ne[2]) > 64) {
        return false;
    }

    // Q columns per block as in launch_fattn_tile_switch_ncols2 and launch_fattn_tile_switch_ncols1.
    const int  gqa_ratio   = Q->ne[2] / K->ne[2];
    const bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && K->ne[1] % FATTN_KQ_STRIDE == 0;
    const int  ncols2      = !use_gqa_opt ? 1 : gqa_ratio % 8 == 0 ? 8 : gqa_ratio % 4 == 0 ? 4 : gqa_ratio % 2 == 0 ? 2 : 1;
    int ncols = std::max(ncols2, 2);
    while (ncols < 64 && ncols < Q->ne[1]*ncols2) {
        ncols *= 2;
    }

    // Not without GQA optimizations, for 32 Q columns with ncols2 < 8 or for 4 Q columns with ncols2 == 2.
    if (ncols2 < 2 || (ncols == 32 && ncols2 < 8) || (ncols == 4 && ncols2 == 2)) {
        return false;
    }

    // Head size 64 with 4 Q columns, head sizes 128 and 256 with 4 to 32 Q columns.
    return (K->ne[0] == 64 && ncols == 4) || ((K->ne[0] == 128 || K->ne[0] == 256) && ncols >= 4 && ncols <= 32);
}

void ggml_cuda_flash_attn_ext_tile(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    ggml_cuda_pool_alloc<half> K_tq3_f16(ctx.pool());
    ggml_cuda_pool_alloc<half> V_tq3_f16(ctx.pool());
    ggml_tensor K_tmp;
    ggml_tensor V_tmp;
    ggml_tensor dst_tmp;
    ggml_tensor * dst_run = dst;

    if (K->type == GGML_TYPE_TQ3_0 || V->type == GGML_TYPE_TQ3_0) {
        dst_tmp = *dst;
        cudaStream_t stream = ctx.stream();
        const bool V_shares_K = (K->type == GGML_TYPE_TQ3_0 && V->type == GGML_TYPE_TQ3_0 &&
                                 V->data == K->data &&
                                 V->ne[0] <= K->ne[0] && V->ne[1] == K->ne[1] &&
                                 V->ne[2] == K->ne[2] && V->ne[3] == K->ne[3] &&
                                 V->nb[1] == K->nb[1] && V->nb[2] == K->nb[2] && V->nb[3] == K->nb[3]);

        if (K->type == GGML_TYPE_TQ3_0) {
            K_tq3_f16.alloc(ggml_nelements(K));
            dequantize_tq3_0_tensor_to_fp16_cuda(K, K_tq3_f16.ptr, stream);

            K_tmp           = *K;
            K_tmp.type      = GGML_TYPE_F16;
            K_tmp.data      = K_tq3_f16.ptr;
            K_tmp.view_src  = nullptr;
            K_tmp.view_offs = 0;
            K_tmp.nb[0]     = sizeof(half);
            K_tmp.nb[1]     = (size_t) K->ne[0] * K_tmp.nb[0];
            K_tmp.nb[2]     = (size_t) K->ne[1] * K_tmp.nb[1];
            K_tmp.nb[3]     = (size_t) K->ne[2] * K_tmp.nb[2];
            dst_tmp.src[1]  = &K_tmp;
        }

        if (V->type == GGML_TYPE_TQ3_0) {
            if (V_shares_K) {
                V_tmp           = *V;
                V_tmp.type      = GGML_TYPE_F16;
                V_tmp.data      = K_tq3_f16.ptr;
                V_tmp.view_src  = nullptr;
                V_tmp.view_offs = 0;
                V_tmp.nb[0]     = K_tmp.nb[0];
                V_tmp.nb[1]     = K_tmp.nb[1];
                V_tmp.nb[2]     = K_tmp.nb[2];
                V_tmp.nb[3]     = K_tmp.nb[3];
                dst_tmp.src[2]  = &V_tmp;
            } else {
                V_tq3_f16.alloc(ggml_nelements(V));
                dequantize_tq3_0_tensor_to_fp16_cuda(V, V_tq3_f16.ptr, stream);

                V_tmp           = *V;
                V_tmp.type      = GGML_TYPE_F16;
                V_tmp.data      = V_tq3_f16.ptr;
                V_tmp.view_src  = nullptr;
                V_tmp.view_offs = 0;
                V_tmp.nb[0]     = sizeof(half);
                V_tmp.nb[1]     = (size_t) V->ne[0] * V_tmp.nb[0];
                V_tmp.nb[2]     = (size_t) V->ne[1] * V_tmp.nb[1];
                V_tmp.nb[3]     = (size_t) V->ne[2] * V_tmp.nb[2];
                dst_tmp.src[2]  = &V_tmp;
            }
        }

        dst_run = &dst_tmp;
        K = dst_run->src[1];
        V = dst_run->src[2];
    }

    if (ggml_cuda_flash_attn_ext_tile_can_use_quant(ggml_cuda_info().devices[ctx.device].cc, dst_run)) {
        if constexpr (GGML_CUDA_FA_Q4_0_Q4_0) {
            if (K->type == GGML_TYPE_Q4_0 && V->type == GGML_TYPE_Q4_0) {
                ggml_cuda_flash_attn_ext_tile_switch_head_size<GGML_TYPE_Q4_0, GGML_TYPE_Q4_0>(ctx, dst_run);
                return;
            }
        }
        if constexpr (GGML_CUDA_FA_Q8_0_Q8_0) {
            if (K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0) {
                ggml_cuda_flash_attn_ext_tile_switch_head_size<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst_run);
                return;
            }
        }
    }

    if constexpr (GGML_CUDA_FA_F16_F16) {
        if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
            ggml_cuda_flash_attn_ext_tile_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst_run);
            return;
        }
    }

    // Fallback: convert K and V to F16.
    ggml_cuda_flash_attn_ext_tile_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst_run);
}
