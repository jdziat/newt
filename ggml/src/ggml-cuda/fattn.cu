#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-tile.cuh"
#include "fattn-tq-qjl.cuh"
#include "fattn-vec.cuh"
#include "fattn-wmma-f16.cuh"
#include "fattn.cuh"

template <int DKQ, int DV, int ncols2>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * Q = dst->src[0];

    if constexpr (ncols2 <= 8) {
        if (turing_mma_available(cc) && Q->ne[1] <= 8/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8/ncols2, ncols2>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 16) {
        if ((turing_mma_available(cc) || amd_wmma_available(cc)) && Q->ne[1] <= 16/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2>(ctx, dst);
            return;
        }
    }

    if (ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING || amd_wmma_available(cc) || Q->ne[1] <= 32/ncols2) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2>(ctx, dst);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2>(ctx, dst);
}

template <int DKQ, int DV>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
    //     are put into the template specialization without GQA optimizations.
    bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && K->ne[1] % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    // On Volta the GQA optimizations aren't as impactful vs. minimizing wasted compute:
    if (cc == GGML_CUDA_CC_VOLTA) {
        if (use_gqa_opt && gqa_ratio % 8 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8>(ctx, dst);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 4 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4>(ctx, dst);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 2 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst);
            return;
        }

        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1>(ctx, dst);
        return;
    }

    if (use_gqa_opt && gqa_ratio > 4) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8>(ctx, dst);
        return;
    }

    if (use_gqa_opt && gqa_ratio > 2) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4>(ctx, dst);
        return;
    }

    if (use_gqa_opt && gqa_ratio > 1) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1>(ctx, dst);
}

static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    switch (Q->ne[0]) {
        case 64:
            GGML_ASSERT(V->ne[0] == 64);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 64,  64>(ctx, dst);
            break;
        case 80:
            GGML_ASSERT(V->ne[0] == 80);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 80,  80>(ctx, dst);
            break;
        case 96:
            GGML_ASSERT(V->ne[0] == 96);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 96,  96>(ctx, dst);
            break;
        case 112:
            GGML_ASSERT(V->ne[0] == 112);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<112, 112>(ctx, dst);
            break;
        case 128:
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128>(ctx, dst);
            break;
        case 168:
            GGML_ASSERT(V->ne[0] == 168);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<168, 168>(ctx, dst);
            break;
        case 256:
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256>(ctx, dst);
            break;
        case 512:
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<512, 512>(ctx, dst);
            break;
        case 576: {
            // For Deepseek, go straight to the ncols1 switch to avoid compiling unnecessary kernels.
            GGML_ASSERT(V->ne[0] == 512);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);

            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (gqa_ratio == 20) { // GLM 4.7 Flash
                if (cc >= GGML_CUDA_CC_DGX_SPARK) {
                    if (Q->ne[1] <= 8) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_BLACKWELL) {
                    if (Q->ne[1] <= 4 && K->ne[1] >= 65536) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 4) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    if (Q->ne[1] <= 4) {
                        if (K->ne[1] <= 16384) {
                            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                            break;
                        }
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 32>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                // Volta:
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
            } else if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512,  4>(ctx, dst);
            }
        } break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

#define FATTN_VEC_CASE(D, type_K, type_V)                                                                        \
    {                                                                                                            \
        const bool type_K_okay = K->type == (type_K) || (K->type == GGML_TYPE_F32 && (type_K) == GGML_TYPE_F16); \
        const bool type_V_okay = V->type == (type_V) || (V->type == GGML_TYPE_F32 && (type_V) == GGML_TYPE_F16); \
        if (Q->ne[0] == (D) && type_K_okay && type_V_okay) {                                                     \
            ggml_cuda_flash_attn_ext_vec_case<D, type_K, type_V>(ctx, dst);                                      \
            return;                                                                                              \
        }                                                                                                        \
    }                                                                                                            \

#define FATTN_VEC_CASES_ALL_D(type_K, type_V) \
    FATTN_VEC_CASE( 64, type_K, type_V)       \
    FATTN_VEC_CASE(128, type_K, type_V)       \
    FATTN_VEC_CASE(256, type_K, type_V)       \

static void ggml_cuda_flash_attn_ext_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_tensor * Q = dst->src[0];
    ggml_tensor * K = dst->src[1];
    ggml_tensor * V = dst->src[2];

#ifdef GGML_CUDA_FA_ALL_QUANTS
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_F16)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q4_0)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q4_1)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q5_0)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q5_1)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_TQ3_0, GGML_TYPE_TQ3_0)
#else
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_TQ3_0, GGML_TYPE_TQ3_0)
#endif // GGML_CUDA_FA_ALL_QUANTS

    GGML_ABORT("fatal error");
}

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE             =   0,
    BEST_FATTN_KERNEL_VEC              = 100,
    BEST_FATTN_KERNEL_TILE             = 200,
    BEST_FATTN_KERNEL_WMMA_F16         = 300,
    BEST_FATTN_KERNEL_RDNA35_D256_WMMA = 350,
    BEST_FATTN_KERNEL_MMA_F16          = 400,
};

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
#ifndef FLASH_ATTN_AVAILABLE
    GGML_UNUSED(device); GGML_UNUSED(dst);
    return BEST_FATTN_KERNEL_NONE;
#endif// FLASH_ATTN_AVAILABLE

    const ggml_tensor * KQV   = dst;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    if (sinks != nullptr) {
        if (sinks->type != GGML_TYPE_F32 || sinks->nb[0] != sizeof(float) ||
            sinks->ne[0] != Q->ne[2] ||
            (sinks->ne[1] != 1 && sinks->ne[1] != Q->ne[1]) ||
            sinks->ne[2] != 1 || sinks->ne[3] != 1) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }
    const bool has_2d_sinks = (sinks != nullptr && sinks->ne[1] > 1);

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // The effective batch size for the kernel can be increased by gqa_ratio.
    // The kernel versions without this optimization are also used for ALiBi, if there is no mask, or if the KV cache is not padded,
    bool gqa_opt_applies = gqa_ratio >= 2 && mask && mask->ne[2] == 1 && max_bias == 0.0f && K->ne[1] % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    const int cc = ggml_cuda_info().devices[device].cc;

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 168:
        case 256:
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 576:
            if (V->ne[0] != 512) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

#ifndef GGML_CUDA_FA_ALL_QUANTS
    if (K->type != V->type) {
        return BEST_FATTN_KERNEL_NONE;
    }
#endif // GGML_CUDA_FA_ALL_QUANTS

    switch (K->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
            break;
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
#ifndef GGML_CUDA_FA_ALL_QUANTS
            return BEST_FATTN_KERNEL_NONE;
#endif // GGML_CUDA_FA_ALL_QUANTS
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_TQ3_0:
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

    if (mask && mask->ne[2] != 1 && mask->ne[2] != Q->ne[2]) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
    const bool can_use_vector_kernel = Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && K->ne[1] % FATTN_KQ_STRIDE == 0;

    // TQ3_0 supports both vec (decode, Q->ne[1] == 1) and tiled (prefill / batched / non-256-aligned KV / mixed KV) kernels.
    if (K->type == GGML_TYPE_TQ3_0 || V->type == GGML_TYPE_TQ3_0) {
        if ((K->type == GGML_TYPE_TQ3_0 && K->ne[0] % QK_TQ3_0 != 0) ||
            (V->type == GGML_TYPE_TQ3_0 && V->ne[0] % QK_TQ3_0 != 0)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        // Only the vec kernel specializes (TQ3_0, TQ3_0) for decode; prefill/batched (Q->ne[1] > 1),
        // non-256-aligned KV, non-64-aligned head dims (96, 576/512), and mixed K/V use the tiled kernel.
        if (can_use_vector_kernel && Q->ne[1] == 1 && K->type == GGML_TYPE_TQ3_0 && V->type == GGML_TYPE_TQ3_0) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return BEST_FATTN_KERNEL_TILE;
    }

    // head_dim=168 has a working tile kernel but the MMA kernel template
    // doesn't handle the non-power-of-two D=168 layout yet — force TILE.
    if (Q->ne[0] == 168) {
        return BEST_FATTN_KERNEL_TILE;
    }

    const auto env_enabled = [](const char * name) -> bool {
        const char * val = std::getenv(name);
        return val != nullptr && val[0] != '\0' && std::atoi(val) != 0;
    };
    const bool rdna35_d256_wmma_eligible =
        Q->ne[0] == 256 && V->ne[0] == 256 &&
        K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16 &&
        Q->ne[1] >= 4 && !has_2d_sinks && !(mask && mask->ne[2] > 1) &&
        !env_enabled("LLAMA_RDNA35_D256_WMMA_DISABLE");

    if (rdna35_d256_wmma_eligible && env_enabled("LLAMA_RDNA35_D256_WMMA_FORCE")) {
        return BEST_FATTN_KERNEL_RDNA35_D256_WMMA;
    }

    // If Turing tensor cores are available, use them:
    if (turing_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel) {
            if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && Q->ne[3] == 1 && !(gqa_ratio > 4 && K->ne[1] >= 8192)) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            } else {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 2) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                } else {
                    if (Q->ne[1] == 1) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            }
            if (!gqa_opt_applies && Q->ne[1] == 1) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        int gqa_ratio_eff = 1;
        const int ncols2_max = Q->ne[0] == 576 ? 16 : 8;
        while (gqa_ratio % (2*gqa_ratio_eff) == 0 && gqa_ratio_eff < ncols2_max) {
            gqa_ratio_eff *= 2;
        }
        if (can_use_vector_kernel && Q->ne[1] * gqa_ratio_eff <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (Q->ne[1] * gqa_ratio_eff <= 16) {
            return BEST_FATTN_KERNEL_TILE; // On Volta tensor cores are only faster for sufficiently large matrices.
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // Use the WMMA kernel if possible (1D sinks and 2D mask only; 2D per-token sinks / 3D per-head mask use VEC / MMA_F16 / TILE).
    // ROCm 7.2.x rocWMMA v2.2 on RDNA3.5 (gfx1151) produces wrong attention outputs at head_dim=256 when ncols > 2 (prefill / MTP verify);
    // dispatch to our native __builtin_amdgcn_wmma_f32_16x16x16_f16_w32 split-tile D=256 WMMA kernel instead of falling back to slow scalar tile FA.
    // Avoid CU underutilization on speculative verify at long KV (n_q < 32 && n_kv > 2048) by
    // falling back to Split-K fattn-tile; use split-tile WMMA when n_q >= 32 or n_kv <= 2048.
    if (GGML_CUDA_CC_IS_RDNA3_5(cc) && rdna35_d256_wmma_eligible && (Q->ne[1] >= 32 || K->ne[1] <= 2048)) {
        return BEST_FATTN_KERNEL_RDNA35_D256_WMMA;
    }
    const bool wmma_rdna35_d256_bug = GGML_CUDA_CC_IS_RDNA3_5(cc) && Q->ne[0] >= 256;
    if (!wmma_rdna35_d256_bug && !has_2d_sinks && !(mask && mask->ne[2] > 1) && ggml_cuda_should_use_wmma_fattn(cc) && K->ne[1] % FATTN_KQ_STRIDE == 0 && Q->ne[0] != 40 && Q->ne[0] != 72 && Q->ne[0] != 512 && Q->ne[0] != 576) {
        if (can_use_vector_kernel && Q->ne[1] <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return BEST_FATTN_KERNEL_WMMA_F16;
    }

    if (amd_wmma_available(cc) && GGML_CUDA_CC_IS_RDNA4(cc) && gqa_opt_applies && Q->ne[0] <= 128 && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel) {
            if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
                if (Q->ne[1] == 1) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            } else {
                if (Q->ne[1] <= 2) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        }
        int gqa_ratio_eff = 1;
        const int ncols2_max = Q->ne[0] == 576 ? 16 : 8;
        while (gqa_ratio % (2*gqa_ratio_eff) == 0 && gqa_ratio_eff < ncols2_max) {
            gqa_ratio_eff *= 2;
        }
        if (Q->ne[1] * gqa_ratio_eff <= 8) {
            return BEST_FATTN_KERNEL_TILE; // AMD WMMA is only faster if the full tile width of 16 can be utilized.
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // If there are no tensor cores available, use the generic tile kernel:
    if (can_use_vector_kernel) {
        if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
            if (Q->ne[1] == 1) {
                if (!gqa_opt_applies) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        } else {
            if (Q->ne[1] <= 2) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
    }
    return BEST_FATTN_KERNEL_TILE;
}

#if defined(GGML_USE_HIP)
// Ultra-lean single-pass bs=1 F16 Flash-Decode kernel for RDNA4 (D=128, n_kv <= 2048).
// 1 block (8 warps = 256 threads) per Q head, 4 dims/lane (1x float4 Q, 1x uint2=4 halfs K/V).
// Zero split-K temp buffer or second combine kernel; cuts short-context bs=1 FA from ~11 us -> ~2.5 us.
static __global__ void k_fattn_decode_f16_d128_bs1(
        const char * __restrict__ Q,    const size_t q_nb2,
        const char * __restrict__ K,    const size_t k_nb1, const size_t k_nb2,
        const char * __restrict__ V,    const size_t v_nb1, const size_t v_nb2,
        const half * __restrict__ mask,
        float      * __restrict__ dst,
        const int                 n_kv,
        const int                 gqa_ratio,
        const float               scale) {
    constexpr int N_WARPS = 8;
    __shared__ float  s_m[N_WARPS];
    __shared__ float  s_l[N_WARPS];
    __shared__ float4 s_o[N_WARPS][32];

    const int head_q  = (int) blockIdx.x;
    const int head_kv = head_q / gqa_ratio;
    const int tid     = (int) threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const float4 * q_ptr = (const float4 *) (Q + (size_t) head_q * q_nb2);
    float4 q4 = q_ptr[lane];
    q4.x *= scale;
    q4.y *= scale;
    q4.z *= scale;
    q4.w *= scale;

    const char * K_h = K + (size_t) head_kv * k_nb2;
    const char * V_h = V + (size_t) head_kv * v_nb2;

    float  m   = -INFINITY;
    float  l   = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int kv = warp_id; kv < n_kv; kv += N_WARPS) {
        const float mv = mask ? __half2float(mask[kv]) : 0.0f;
        if (mv < -1e20f) {
            continue;
        }
        const uint2  kr = ((const uint2 *) (K_h + (size_t) kv * k_nb1))[lane];
        const half2  kh0 = *(const half2 *) &kr.x;
        const half2  kh1 = *(const half2 *) &kr.y;
        const float2 k0  = __half22float2(kh0);
        const float2 k1  = __half22float2(kh1);

        float s = fmaf(q4.x, k0.x, fmaf(q4.y, k0.y, fmaf(q4.z, k1.x, q4.w * k1.y)));
        s = warp_reduce_sum<32>(s) + mv;

        const float m_new = fmaxf(m, s);
        const float p_old = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float p_new = expf(s - m_new);
        l = fmaf(l, p_old, p_new);
        m = m_new;

        const uint2  vr = ((const uint2 *) (V_h + (size_t) kv * v_nb1))[lane];
        const half2  vh0 = *(const half2 *) &vr.x;
        const half2  vh1 = *(const half2 *) &vr.y;
        const float2 v0  = __half22float2(vh0);
        const float2 v1  = __half22float2(vh1);

        acc.x = fmaf(p_new, v0.x, acc.x * p_old);
        acc.y = fmaf(p_new, v0.y, acc.y * p_old);
        acc.z = fmaf(p_new, v1.x, acc.z * p_old);
        acc.w = fmaf(p_new, v1.y, acc.w * p_old);
    }

    if (lane == 0) {
        s_m[warp_id] = m;
        s_l[warp_id] = l;
    }
    s_o[warp_id][lane] = acc;
    __syncthreads();

    if (warp_id == 0) {
        float m_tot = -INFINITY;
        #pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            if (s_l[w] > 0.0f) {
                m_tot = fmaxf(m_tot, s_m[w]);
            }
        }
        float  l_tot = 0.0f;
        float4 o_tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            const float lw = s_l[w];
            if (lw > 0.0f) {
                const float sc = expf(s_m[w] - m_tot);
                l_tot = fmaf(lw, sc, l_tot);
                const float4 ow = s_o[w][lane];
                o_tot.x = fmaf(ow.x, sc, o_tot.x);
                o_tot.y = fmaf(ow.y, sc, o_tot.y);
                o_tot.z = fmaf(ow.z, sc, o_tot.z);
                o_tot.w = fmaf(ow.w, sc, o_tot.w);
            }
        }
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        float4 * dst_h = (float4 *) (dst + (size_t) head_q * 128);
        dst_h[lane] = make_float4(o_tot.x * inv_l, o_tot.y * inv_l, o_tot.z * inv_l, o_tot.w * inv_l);
    }
}
#endif // defined(GGML_USE_HIP)

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);
#if defined(GGML_USE_HIP)
    {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        const ggml_tensor * Q     = dst->src[0];
        const ggml_tensor * K     = dst->src[1];
        const ggml_tensor * V     = dst->src[2];
        const ggml_tensor * mask  = dst->src[3];
        const ggml_tensor * sinks = dst->src[4];
        const ggml_tensor * lse   = dst->src[5];
        float scale = 0.0f, max_bias = 0.0f, logit_softcap = 0.0f;
        memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
        memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
        memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
        if (GGML_CUDA_CC_IS_RDNA4(cc) && WARP_SIZE == 32 &&
            Q->type == GGML_TYPE_F32 && K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16 &&
            dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) &&
            Q->ne[0] == 128 && Q->ne[1] == 1 && Q->ne[3] == 1 &&
            K->ne[0] == 128 && K->ne[1] > 0 && K->ne[1] <= 2048 && K->ne[3] == 1 &&
            V->ne[0] == 128 && V->ne[1] == K->ne[1] && V->ne[2] == K->ne[2] && V->ne[3] == 1 &&
            dst->ne[0] == 128 && dst->ne[1] == Q->ne[2] && dst->ne[2] == 1 && dst->ne[3] == 1 &&
            Q->ne[2] % K->ne[2] == 0 &&
            max_bias == 0.0f && logit_softcap == 0.0f && !sinks && !lse &&
            (!mask || (mask->type == GGML_TYPE_F16 && mask->ne[0] >= K->ne[1] && mask->ne[1] == 1 && mask->ne[2] == 1 && mask->ne[3] == 1)) &&
            ((((uintptr_t) Q->data) & 15) == 0) && ((Q->nb[2] & 15) == 0) &&
            ((((uintptr_t) K->data) & 7) == 0) && ((K->nb[1] & 7) == 0) && ((K->nb[2] & 7) == 0) &&
            ((((uintptr_t) V->data) & 7) == 0) && ((V->nb[1] & 7) == 0) && ((V->nb[2] & 7) == 0) &&
            ((((uintptr_t) dst->data) & 15) == 0)) {
            const int gqa_ratio = (int) (Q->ne[2] / K->ne[2]);
            k_fattn_decode_f16_d128_bs1<<<(unsigned) Q->ne[2], 256, 0, ctx.stream()>>>(
                (const char *) Q->data, Q->nb[2],
                (const char *) K->data, K->nb[1], K->nb[2],
                (const char *) V->data, V->nb[1], V->nb[2],
                mask ? (const half *) mask->data : nullptr,
                (float *) dst->data,
                (int) K->ne[1], gqa_ratio, scale);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
#endif
    switch (ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst)) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("fatal error");
        case BEST_FATTN_KERNEL_TILE:
            ggml_cuda_flash_attn_ext_tile(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            ggml_cuda_flash_attn_ext_vec(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_WMMA_F16:
            ggml_cuda_flash_attn_ext_wmma_f16(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_RDNA35_D256_WMMA:
            if (!ggml_cuda_fattn_rdna35_d256_wmma(ctx, dst)) {
                ggml_cuda_flash_attn_ext_tile(ctx, dst);
            }
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
            break;
    }
}

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
    return ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_NONE;
}
