#include "ggml-cuda/common.cuh"
#include "ggml.h"
#include "topk-moe.cuh"

#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <initializer_list>
#include <mutex>
#include <string>

// Kernel config struct - passed by value to CUDA kernel
struct topk_moe_config {
    bool  use_sigmoid;
    bool  with_norm;
    bool  delayed_softmax;
    bool  moe_skip_active;
    bool  moe_skip_renorm;
    float moe_skip_top_p;
    float moe_skip_beta;
    int   moe_skip_min_k;
};

namespace {

struct moe_skip_snapshot {
    float   top_p;
    float   skip_beta;
    int32_t min_k;
    bool    renormalize;
    bool    active;
};

struct moe_skip_runtime_state {
    std::atomic<bool>     initialized{ false };
    std::atomic<uint64_t> seq{ 0 }; // even = quiescent, odd = write in progress (seqlock)
    std::atomic<float>    top_p{ 0.0f };
    std::atomic<float>    skip_beta{ 0.0f };
    std::atomic<int32_t>  min_k{ 1 };
    std::atomic<bool>     renormalize{ true };
    std::atomic<bool>     active{ false };
    std::atomic<uint64_t> generation{ 0 };
    std::mutex            mu;
};

moe_skip_runtime_state & get_moe_skip_state() {
    static moe_skip_runtime_state state;
    return state;
}

float moe_skip_parse_env_float(const char * name, float fallback) {
    const char * val = std::getenv(name);
    if (val == nullptr || val[0] == '\0') {
        return fallback;
    }
    char * end = nullptr;
    const float parsed = std::strtof(val, &end);
    if (end == val || !std::isfinite(parsed)) {
        return fallback;
    }
    return parsed;
}

int32_t moe_skip_parse_env_int32(const char * name, int32_t fallback) {
    const char * val = std::getenv(name);
    if (val == nullptr || val[0] == '\0') {
        return fallback;
    }
    char * end = nullptr;
    const long parsed = std::strtol(val, &end, 10);
    if (end == val) {
        return fallback;
    }
    return static_cast<int32_t>(parsed);
}

bool moe_skip_parse_env_bool(const char * name, bool fallback) {
    const char * val = std::getenv(name);
    if (val == nullptr || val[0] == '\0') {
        return fallback;
    }
    std::string lower;
    for (const char * p = val; *p != '\0'; ++p) {
        if (!std::isspace(static_cast<unsigned char>(*p))) {
            lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
        }
    }
    if (lower == "0" || lower == "false" || lower == "off" || lower == "no") {
        return false;
    }
    if (lower == "1" || lower == "true" || lower == "on" || lower == "yes") {
        return true;
    }
    return fallback;
}

void moe_skip_store_locked(
        moe_skip_runtime_state & state,
        float top_p, float skip_beta, int32_t min_k, bool renormalize,
        bool bump_generation) {
    if (!std::isfinite(top_p) || top_p <= 0.0f || top_p >= 1.0f) {
        top_p = 0.0f;
    }
    if (!std::isfinite(skip_beta) || skip_beta <= 0.0f) {
        skip_beta = 0.0f;
    }
    if (min_k < 1) {
        min_k = 1;
    }

    const bool     active = (top_p > 0.0f && top_p < 1.0f) || (skip_beta > 0.0f);
    const uint64_t s      = state.seq.load(std::memory_order_relaxed);
    state.seq.store(s + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);

    state.top_p.store(top_p, std::memory_order_relaxed);
    state.skip_beta.store(skip_beta, std::memory_order_relaxed);
    state.min_k.store(min_k, std::memory_order_relaxed);
    state.renormalize.store(renormalize, std::memory_order_relaxed);
    state.active.store(active, std::memory_order_relaxed);

    state.seq.store(s + 2, std::memory_order_release);
    state.initialized.store(true, std::memory_order_release);
    if (bump_generation) {
        state.generation.fetch_add(1, std::memory_order_release);
    }
}

void moe_skip_ensure_initialized(moe_skip_runtime_state & state) {
    if (state.initialized.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lock(state.mu);
    if (state.initialized.load(std::memory_order_relaxed)) {
        return;
    }
    const float   top_p  = moe_skip_parse_env_float("LLAMA_MOE_TOP_P", 0.0f);
    const float   beta   = moe_skip_parse_env_float("LLAMA_MOE_SKIP_BETA", 0.0f);
    const int32_t min_k  = moe_skip_parse_env_int32("LLAMA_MOE_MIN_K", 1);
    const bool    renorm = moe_skip_parse_env_bool("LLAMA_MOE_SKIP_RENORM", true);

    moe_skip_store_locked(state, top_p, beta, min_k, renorm, /*bump_generation=*/false);
}

moe_skip_snapshot moe_skip_load_snapshot(moe_skip_runtime_state & state) {
    moe_skip_ensure_initialized(state);
    moe_skip_snapshot snap{};
    for (;;) {
        const uint64_t s1 = state.seq.load(std::memory_order_acquire);
        if ((s1 & 1u) != 0u) {
            continue;
        }
        snap.top_p       = state.top_p.load(std::memory_order_relaxed);
        snap.skip_beta   = state.skip_beta.load(std::memory_order_relaxed);
        snap.min_k       = state.min_k.load(std::memory_order_relaxed);
        snap.renormalize = state.renormalize.load(std::memory_order_relaxed);
        snap.active      = (snap.top_p > 0.0f && snap.top_p < 1.0f) || (snap.skip_beta > 0.0f);
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint64_t s2 = state.seq.load(std::memory_order_relaxed);
        if (s1 == s2) {
            return snap;
        }
    }
}

} // namespace

extern "C" void ggml_cuda_moe_skip_set_runtime(float top_p, float skip_beta, int32_t min_k, bool renormalize) {
    moe_skip_runtime_state & state = get_moe_skip_state();
    std::lock_guard<std::mutex> lock(state.mu);
    moe_skip_store_locked(state, top_p, skip_beta, min_k, renormalize, /*bump_generation=*/true);
}

extern "C" uint64_t ggml_cuda_moe_skip_get_generation(void) {
    return get_moe_skip_state().generation.load(std::memory_order_acquire);
}

extern "C" bool ggml_cuda_moe_skip_is_active(void) {
    moe_skip_runtime_state & state = get_moe_skip_state();
    moe_skip_ensure_initialized(state);
    return state.active.load(std::memory_order_acquire);
}

// Warp-local softmax used for both the pre-top-k logits and the post-top-k delayed path.
template <int experts_per_thread, bool use_limit>
__device__ void softmax_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    float max_val = -INFINITY;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * WARP_SIZE;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            max_val = max(max_val, vals[i]);
        }
    }

    max_val = warp_reduce_max(max_val);

    float sum = 0.f;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * WARP_SIZE;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            const float val = __expf(vals[i] - max_val);
            vals[i]         = val;
            sum += val;
        } else {
            vals[i] = 0.f;
        }
    }

    sum = warp_reduce_sum(sum);

    const float inv_sum = 1.0f / sum;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * WARP_SIZE;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            vals[i] *= inv_sum;
        }
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sigmoid_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * WARP_SIZE;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? 1.f / (1.f + __expf(-vals[i])) : -INFINITY;
    }
}

/*
    This kernel does the following:
    1. optionally softmax over the logits per token [n_experts, n_tokens]
    2. argmax reduce over the top-k (n_experts_used) logits
    3. write weights + ids to global memory
    4. optionally normalize the weights or apply softmax over the selected logits

    It is intended as fusion of softmax->top-k->get_rows pipeline for MoE models
*/
template <int n_experts, bool has_bias>
__launch_bounds__(4 * WARP_SIZE, 1) __global__ void topk_moe_cuda(const float *         logits,
                                                                  float *               weights,
                                                                  int32_t *             ids,
                                                                  float *               bias,
                                                                  const int             n_rows,
                                                                  const int             n_expert_used,
                                                                  const float           clamp_val,
                                                                  const float           scale_val,
                                                                  const topk_moe_config config) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n_rows) {
        return;
    }

    logits += n_experts * row;
    weights += n_expert_used * row;
    ids += n_experts * row;

    constexpr int experts_per_thread = (n_experts + WARP_SIZE - 1) / WARP_SIZE;

    float wt[experts_per_thread];

    // Initialize all slots to -INFINITY
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        wt[i] = -INFINITY;
    }

#pragma unroll
    for (int i = 0; i < n_experts; i += WARP_SIZE) {
        const int expert  = i + threadIdx.x;
        wt[i / WARP_SIZE] = (n_experts % WARP_SIZE == 0 || expert < n_experts) ? logits[expert] : -INFINITY;
    }

    if (!config.delayed_softmax) {
        constexpr bool use_limit = (n_experts % WARP_SIZE != 0);
        if (config.use_sigmoid) {
           sigmoid_warp_inplace<experts_per_thread, use_limit>(wt, n_experts, threadIdx.x);
        } else {
           softmax_warp_inplace<experts_per_thread, use_limit>(wt, n_experts, threadIdx.x);
        }
    }

    // selection_wt is only needed when bias is present (selection uses wt + bias)
    // when no bias, we use wt directly for both selection and weight values
    float selection_wt[has_bias ? experts_per_thread : 1];

    if constexpr (has_bias) {
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            selection_wt[i] = -INFINITY;
        }
#pragma unroll
        for (int i = 0; i < n_experts; i += WARP_SIZE) {
            const int expert = i + threadIdx.x;
            selection_wt[i / WARP_SIZE] =
                (n_experts % WARP_SIZE == 0 || expert < n_experts) ? wt[i / WARP_SIZE] + bias[expert] : -INFINITY;
        }
    }

    //at this point, each thread holds either a portion of the softmax distribution
    //or the raw logits. We do the argmax reduce over n_expert_used, each time marking
    //the expert weight as -inf to exclude from the next iteration

    float wt_sum = 0.f;

    float   output_weights[experts_per_thread];
    int32_t output_ids[experts_per_thread];

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        output_weights[i] = 0.f;
        output_ids[i]     = -1;
    }

    for (int k = 0; k < n_expert_used; k++) {
        float max_val    = wt[0];
        int   max_expert = threadIdx.x;

        if constexpr (has_bias) {
            float max_val_s = selection_wt[0];

#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = threadIdx.x + i * WARP_SIZE;
                if ((n_experts % WARP_SIZE == 0 || expert < n_experts) && selection_wt[i] > max_val_s) {
                    max_val    = wt[i];
                    max_val_s  = selection_wt[i];
                    max_expert = expert;
                }
            }

#pragma unroll
            for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2) {
                const float val    = __shfl_xor_sync(0xFFFFFFFF, max_val, mask, WARP_SIZE);
                const float val_s  = __shfl_xor_sync(0xFFFFFFFF, max_val_s, mask, WARP_SIZE);
                const int   expert = __shfl_xor_sync(0xFFFFFFFF, max_expert, mask, WARP_SIZE);
                if (val_s > max_val_s || (val_s == max_val_s && expert < max_expert)) {
                    max_val    = val;
                    max_val_s  = val_s;
                    max_expert = expert;
                }
            }

            if ((max_expert & (WARP_SIZE - 1)) == threadIdx.x) {
                selection_wt[max_expert / WARP_SIZE] = -INFINITY;
            }
        } else {
#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = threadIdx.x + i * WARP_SIZE;
                if ((n_experts % WARP_SIZE == 0 || expert < n_experts) && wt[i] > max_val) {
                    max_val    = wt[i];
                    max_expert = expert;
                }
            }

#pragma unroll
            for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2) {
                const float val    = __shfl_xor_sync(0xFFFFFFFF, max_val, mask, WARP_SIZE);
                const int   expert = __shfl_xor_sync(0xFFFFFFFF, max_expert, mask, WARP_SIZE);
                if (val > max_val || (val == max_val && expert < max_expert)) {
                    max_val    = val;
                    max_expert = expert;
                }
            }

            if ((max_expert & (WARP_SIZE - 1)) == threadIdx.x) {
                wt[max_expert / WARP_SIZE] = -INFINITY;
            }
        }

        if ((k & (WARP_SIZE - 1)) == threadIdx.x) {
            output_weights[k / WARP_SIZE] = max_val;
            output_ids[k / WARP_SIZE]     = max_expert;
            if (config.with_norm) {
                wt_sum += max_val;
            }
        }
    }

    if (config.with_norm) {
        wt_sum              = warp_reduce_sum(wt_sum);
        wt_sum              = max(wt_sum, clamp_val);
        const float inv_sum = 1.0f / wt_sum;

        for (int i = 0; i < experts_per_thread; i++) {
            output_weights[i] *= inv_sum;
        }
    }

    if (config.delayed_softmax) {
        softmax_warp_inplace<experts_per_thread, true>(output_weights, n_expert_used, threadIdx.x);
    }

    if (config.moe_skip_active) {
        float total_w = 0.0f;
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            const int idx = i * WARP_SIZE + threadIdx.x;
            if (idx < n_expert_used) {
                total_w += output_weights[i];
            }
        }
        total_w = warp_reduce_sum(total_w);

        const int   min_k_eff    = config.moe_skip_min_k < 1 ? 1
                                   : (config.moe_skip_min_k > n_expert_used ? n_expert_used : config.moe_skip_min_k);
        const bool  use_top_p    = (config.moe_skip_top_p > 0.0f && config.moe_skip_top_p < 1.0f);
        const bool  use_beta     = (config.moe_skip_beta > 0.0f);
        const float top_p_thresh = config.moe_skip_top_p * total_w;

        float cum_kept_w = 0.0f;
        int   n_skipped  = 0;

        if constexpr (has_bias) {
            // Selection used (wt + bias), so output_weights may not be strictly descending in raw wt.
            float rem_w[experts_per_thread];
#pragma unroll
            for (int i = 0; i < experts_per_thread; i++) {
                const int idx = i * WARP_SIZE + threadIdx.x;
                rem_w[i]      = (idx < n_expert_used) ? output_weights[i] : -INFINITY;
            }

            float max_w       = 0.0f;
            float beta_thresh = 0.0f;

            for (int rank = 0; rank < n_expert_used; rank++) {
                float best_w    = rem_w[0];
                int   best_slot = threadIdx.x;
#pragma unroll
                for (int i = 1; i < experts_per_thread; i++) {
                    const int slot = threadIdx.x + i * WARP_SIZE;
                    if (slot < n_expert_used && rem_w[i] > best_w) {
                        best_w    = rem_w[i];
                        best_slot = slot;
                    }
                }
#pragma unroll
                for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2) {
                    const float val  = __shfl_xor_sync(0xFFFFFFFF, best_w, mask, WARP_SIZE);
                    const int   slot = __shfl_xor_sync(0xFFFFFFFF, best_slot, mask, WARP_SIZE);
                    if (val > best_w || (val == best_w && slot < best_slot)) {
                        best_w    = val;
                        best_slot = slot;
                    }
                }

                if (rank == 0) {
                    max_w       = best_w;
                    beta_thresh = config.moe_skip_beta * max_w;
                }

                bool skip = false;
                if (rank >= min_k_eff) {
                    const bool skip_p = use_top_p && (total_w > 0.0f) && (cum_kept_w >= top_p_thresh);
                    const bool skip_b = use_beta  && (max_w > 0.0f)   && (best_w < beta_thresh);
                    skip              = skip_p || skip_b;
                }

                if (skip) {
                    n_skipped++;
                } else {
                    cum_kept_w += best_w;
                }

#pragma unroll
                for (int i = 0; i < experts_per_thread; i++) {
                    const int slot = i * WARP_SIZE + threadIdx.x;
                    if (slot == best_slot) {
                        rem_w[i] = -INFINITY;
                        if (skip) {
                            output_weights[i] = 0.0f;
                            output_ids[i]     = -1;
                        }
                    }
                }
            }
        } else {
            // output_weights[0..n_expert_used-1] is already sorted in descending order.
            const float max_w       = __shfl_sync(0xFFFFFFFF, output_weights[0], 0, WARP_SIZE);
            const float beta_thresh = config.moe_skip_beta * max_w;

#pragma unroll
            for (int i = 0; i < experts_per_thread; i++) {
                const int base = i * WARP_SIZE;
                if (base >= n_expert_used) {
                    break;
                }
                const int seg_end = (n_expert_used - base) < WARP_SIZE ? (n_expert_used - base) : WARP_SIZE;
                for (int lane = 0; lane < seg_end; lane++) {
                    const int   slot = base + lane;
                    const float w_k  = __shfl_sync(0xFFFFFFFF, output_weights[i], lane, WARP_SIZE);
                    bool        skip = false;
                    if (slot >= min_k_eff) {
                        const bool skip_p = use_top_p && (total_w > 0.0f) && (cum_kept_w >= top_p_thresh);
                        const bool skip_b = use_beta  && (max_w > 0.0f)   && (w_k < beta_thresh);
                        skip              = skip_p || skip_b;
                    }
                    if (skip) {
                        n_skipped++;
                        if ((int) threadIdx.x == lane) {
                            output_weights[i] = 0.0f;
                            output_ids[i]     = -1;
                        }
                    } else {
                        cum_kept_w += w_k;
                    }
                }
            }
        }

        if (config.moe_skip_renorm && n_skipped > 0 && cum_kept_w > 0.0f && total_w > 0.0f) {
            const float renorm = total_w / cum_kept_w;
#pragma unroll
            for (int i = 0; i < experts_per_thread; i++) {
                const int idx = i * WARP_SIZE + threadIdx.x;
                if (idx < n_expert_used && output_ids[i] >= 0) {
                    output_weights[i] *= renorm;
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int idx = i * WARP_SIZE + threadIdx.x;
        if (idx < n_expert_used) {
            ids[idx]     = output_ids[i];
            weights[idx] = output_weights[i] * scale_val;
        }
    }
}

template<bool has_bias>
static void launch_topk_moe_cuda(ggml_backend_cuda_context & ctx,
                                 const float *               logits,
                                 float *                     weights,
                                 int32_t *                   ids,
                                 float *                     bias,
                                 const int                   n_rows,
                                 const int                   n_expert,
                                 const int                   n_expert_used,
                                 const float                 clamp_val,
                                 const float                 scale_val,
                                 const topk_moe_config       config) {
    GGML_ASSERT(!(config.with_norm && config.delayed_softmax) &&
                "delayed softmax is not supported with weight normalization");
    const int    rows_per_block = 4;
    dim3         grid_dims((n_rows + rows_per_block - 1) / rows_per_block, 1, 1);
    dim3         block_dims(WARP_SIZE, rows_per_block, 1);
    cudaStream_t stream = ctx.stream();

    switch (n_expert) {
        case 1:
            topk_moe_cuda<1, has_bias><<<grid_dims, block_dims, 0, stream>>>(logits, weights, ids, bias, n_rows, n_expert_used,
                                                                   clamp_val, scale_val, config);
            break;
        case 2:
            topk_moe_cuda<2, has_bias><<<grid_dims, block_dims, 0, stream>>>(logits, weights, ids, bias, n_rows, n_expert_used,
                                                                   clamp_val, scale_val, config);
            break;
        case 4:
            topk_moe_cuda<4, has_bias><<<grid_dims, block_dims, 0, stream>>>(logits, weights, ids, bias, n_rows, n_expert_used,
                                                                   clamp_val, scale_val, config);
            break;
        case 8:
            topk_moe_cuda<8, has_bias><<<grid_dims, block_dims, 0, stream>>>(logits, weights, ids, bias, n_rows, n_expert_used,
                                                                   clamp_val, scale_val, config);
            break;
        case 16:
            topk_moe_cuda<16, has_bias><<<grid_dims, block_dims, 0, stream>>>(logits, weights, ids, bias, n_rows, n_expert_used,
                                                                    clamp_val, scale_val, config);
            break;
        case 32:
            topk_moe_cuda<32, has_bias><<<grid_dims, block_dims, 0, stream>>>(logits, weights, ids, bias, n_rows, n_expert_used,
                                                                    clamp_val, scale_val, config);
            break;
        case 64:
            topk_moe_cuda<64, has_bias><<<grid_dims, block_dims, 0, stream>>>(logits, weights, ids, bias, n_rows, n_expert_used,
                                                                    clamp_val, scale_val, config);
            break;
        case 128:
            topk_moe_cuda<128, has_bias><<<grid_dims, block_dims, 0, stream>>>(logits, weights, ids, bias, n_rows, n_expert_used,
                                                                     clamp_val, scale_val, config);
            break;
        case 192:
            topk_moe_cuda<192, has_bias><<<grid_dims, block_dims, 0, stream>>>(logits, weights, ids, bias, n_rows, n_expert_used,
                                                                     clamp_val, scale_val, config);
            break;
        case 256:
            topk_moe_cuda<256, has_bias><<<grid_dims, block_dims, 0, stream>>>(logits, weights, ids, bias, n_rows, n_expert_used,
                                                                     clamp_val, scale_val, config);
            break;
        case 288:
            topk_moe_cuda<288, has_bias><<<grid_dims, block_dims, 0, stream>>>(logits, weights, ids, bias, n_rows, n_expert_used,
                                                                     clamp_val, scale_val, config);
            break;
        case 512:
            topk_moe_cuda<512, has_bias><<<grid_dims, block_dims, 0, stream>>>(logits, weights, ids, bias, n_rows, n_expert_used,
                                                                     clamp_val, scale_val, config);
            break;
        case 576:
            topk_moe_cuda<576, has_bias><<<grid_dims, block_dims, 0, stream>>>(logits, weights, ids, bias, n_rows, n_expert_used,
                                                                     clamp_val, scale_val, config);
            break;
        default:
            GGML_ASSERT(false && "fatal error");
            break;
    }
}

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context &     ctx,
                           const ggml_tensor *             logits,
                           ggml_tensor *                   weights,
                           ggml_tensor *                   ids,
                           const ggml_tensor *             clamp,
                           const ggml_tensor *             scale,
                           const ggml_tensor *             bias,
                           const ggml_cuda_topk_moe_args & args) {
    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);

    const int n_experts = logits->ne[0];
    const int n_rows    = logits->ne[1];

    const float * logits_d  = (const float *) logits->data;
    float *       weights_d = (float *) weights->data;
    int32_t *     ids_d     = (int32_t *) ids->data;
    float *       bias_d    = bias ? (float *) bias->data : nullptr;

    float scale_val = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;

    GGML_ASSERT(ids->nb[1] / ggml_type_size(ids->type) == (size_t) n_experts);

    const int n_expert_used = weights->ne[1];

    const bool with_norm = clamp != nullptr;

    float clamp_val = -INFINITY;
    if (clamp) {
        clamp_val = ggml_get_op_params_f32(clamp, 0);
    }

    moe_skip_runtime_state & skip_state = get_moe_skip_state();
    const moe_skip_snapshot  skip_snap  = moe_skip_load_snapshot(skip_state);

    topk_moe_config config;
    config.use_sigmoid     = args.sigmoid;
    config.with_norm       = with_norm;
    config.delayed_softmax = args.delayed_softmax;
    config.moe_skip_top_p  = skip_snap.top_p;
    config.moe_skip_beta   = skip_snap.skip_beta;
    config.moe_skip_min_k  = skip_snap.min_k;
    config.moe_skip_renorm = skip_snap.renormalize;
    config.moe_skip_active = skip_snap.active;

    if (bias) {
        launch_topk_moe_cuda<true>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config);
    } else {
        launch_topk_moe_cuda<false>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config);
    }
}

bool ggml_cuda_should_use_topk_moe(const ggml_tensor * gating_op,
                                   const ggml_tensor * weights,
                                   const ggml_tensor * logits,
                                   const ggml_tensor * ids) {
    const int n_expert = ids->nb[1] / ids->nb[0];
    if (((n_expert & (n_expert - 1)) != 0 || n_expert > 512) && n_expert != 192 && n_expert != 288 && n_expert != 576) {
        return false;
    }

    if (!ggml_is_contiguous(weights) || !ggml_is_contiguous(logits)) {
        return false;
    }

    if (gating_op->op == GGML_OP_SOFT_MAX) {
        const ggml_tensor * softmax  = gating_op;
        float               scale    = 1.0f;
        float               max_bias = 0.0f;

        memcpy(&scale, (const float *) softmax->op_params + 0, sizeof(float));
        memcpy(&max_bias, (const float *) softmax->op_params + 1, sizeof(float));

        if (!ggml_is_contiguous(softmax->src[0])) {
            return false;
        }

        if (scale != 1.0f || max_bias != 0.0f) {
            return false;
        }

        // don't fuse when masks or sinks are present
        if (softmax->src[1] || softmax->src[2]) {
            return false;
        }
    } else if (gating_op->op == GGML_OP_UNARY) {
        ggml_unary_op op = ggml_get_unary_op(gating_op);

        if (op != GGML_UNARY_OP_SIGMOID) {
            return false;
        }
    }

    return true;
}
