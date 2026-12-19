#include "moe-megakernel.cuh"
#include "common-reduce.cuh"
#include "common-launch.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(GGML_USE_HIP)
#include <hip/hip_cooperative_groups.h>
#define LLAMA_MOE_HAS_COOP_GROUPS 1
#elif !defined(GGML_USE_MUSA)
#include <cooperative_groups.h>
#define LLAMA_MOE_HAS_COOP_GROUPS 1
#else
#define LLAMA_MOE_HAS_COOP_GROUPS 0
#endif

namespace {

constexpr int MEGA_MAX_D_IN   = 4096;
constexpr int MEGA_MAX_N_FF   = 1024;
constexpr int MEGA_MAX_D_OUT  = 4096;
constexpr int MEGA_MAX_N_EXP  = 512;
constexpr int MEGA_MAX_N_USED = 16;
constexpr int MEGA_NWARPS     = 4;
constexpr int MEGA_BLOCK_SIZE = MEGA_NWARPS * WARP_SIZE; // 128 threads (multiple of 32 and 64)

static inline bool env_flag_enabled(const char * name) {
    const char * env = std::getenv(name);
    return env != nullptr && env[0] != '\0' &&
           std::strcmp(env, "0") != 0 &&
           std::strcmp(env, "false") != 0 &&
           std::strcmp(env, "off") != 0;
}

// Persistent per-device L2-resident scratchpad (~42 KB) so hot decode performs ZERO
// ggml_cuda_pool_alloc calls and stays 100% compatible with CUDA/HIP Graph capture.
struct llama_moe_mega_scratch {
    float      x_norm[MEGA_MAX_D_IN];
    block_q8_1 x_norm_q8[MEGA_MAX_D_IN / QK8_1];
    float      logits[MEGA_MAX_N_EXP];
    int32_t    sel_ids[MEGA_MAX_N_USED];
    float      sel_weights[MEGA_MAX_N_USED];
    block_q8_1 h_q8[MEGA_MAX_N_USED * (MEGA_MAX_N_FF / QK8_1)];
};

static inline bool moe_mega_stream_is_capturing(cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
    return hipStreamIsCapturing(stream, &cap_status) == hipSuccess &&
           cap_status != hipStreamCaptureStatusNone;
#elif defined(GGML_USE_MUSA)
    GGML_UNUSED(stream);
    return false;
#else
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
           cap_status != cudaStreamCaptureStatusNone;
#endif
}

static llama_moe_mega_scratch * moe_mega_get_scratch(ggml_backend_cuda_context & ctx) {
    if (ctx.device < 0 || ctx.device >= GGML_CUDA_MAX_DEVICES) {
        return nullptr;
    }
    const bool capturing = moe_mega_stream_is_capturing(ctx.stream());
    return (llama_moe_mega_scratch *) ctx.get_moe_mega_scratch_buf(sizeof(llama_moe_mega_scratch), capturing);
}

// POD kernel arguments passed by value.
struct moe_mega_kernel_args {
    const float * x;
    const void  * w_norm;
    const char  * w_router;
    const float * router_bias;
    const char  * w_gate;
    const char  * w_up;
    const char  * w_down;
    const float * residual;
    float       * dst;
    int32_t     * out_ids;
    float       * out_weights;
    llama_moe_mega_scratch * scratch;

    int    d_in;
    int    n_ff;
    int    d_out;
    int    n_expert;
    int    n_used;
    int    norm_is_f16;
    int    has_norm;
    int    apply_rmsnorm;
    int    router_is_f16;
    int    use_sigmoid;
    int    delayed_softmax;
    int    renormalize;
    int    min_k;

    float  rms_eps;
    float  norm_clamp;
    float  routed_scaling_factor;
    float  skip_top_p;
    float  skip_beta;

    size_t nb_r1;
    size_t nb_g1;
    size_t nb_g2;
    size_t nb_u1;
    size_t nb_u2;
    size_t nb_d1;
    size_t nb_d2;
};

// ============================================================================
// Device Phase Helpers (shared by single-launch cooperative & PDL split paths)
// ============================================================================

static __device__ __forceinline__ void moe_mega_phase1_rmsnorm_q8_1(
        const moe_mega_kernel_args & a,
        const int                    tid,
        const int                    warp_id,
        const int                    lane,
        float                      * s_red) {
    float inv_rms = 1.0f;
    if (a.apply_rmsnorm) {
        float sum_sq = 0.0f;
        for (int i = tid; i < a.d_in; i += MEGA_BLOCK_SIZE) {
            const float xi = a.x[i];
            sum_sq += xi * xi;
        }
        sum_sq = warp_reduce_sum<WARP_SIZE>(sum_sq);
        if (lane == 0) {
            s_red[warp_id] = sum_sq;
        }
        __syncthreads();
        if (tid == 0) {
            float total = 0.0f;
#pragma unroll
            for (int w = 0; w < MEGA_NWARPS; ++w) {
                total += s_red[w];
            }
            s_red[0] = rsqrtf(total / (float) a.d_in + a.rms_eps);
        }
        __syncthreads();
        inv_rms = s_red[0];
    }

    const int n_q8_blocks = a.d_in / QK8_1;
    for (int blk = warp_id; blk < n_q8_blocks; blk += MEGA_NWARPS) {
        const int i = blk * QK8_1 + lane;
        float w = 1.0f;
        if (a.has_norm) {
            w = a.norm_is_f16
                ? __half2float(((const half *) a.w_norm)[i])
                : ((const float *) a.w_norm)[i];
        }
        const float val = a.x[i] * inv_rms * w;
        a.scratch->x_norm[i] = val;

        const float amax = warp_reduce_max<WARP_SIZE>(fabsf(val));
        const float sum  = warp_reduce_sum<WARP_SIZE>(val);
        const float d    = amax * (1.0f / 127.0f);
        const int8_t q   = (amax == 0.0f) ? (int8_t) 0 : (int8_t) roundf(val / d);

        a.scratch->x_norm_q8[blk].qs[lane] = q;
        if (lane == 0) {
            a.scratch->x_norm_q8[blk].ds = make_half2(d, sum);
        }
    }
}

static __device__ __forceinline__ void moe_mega_phase2a_router_gemv(
        const moe_mega_kernel_args & a,
        const int                    warp_global,
        const int                    n_warps_total,
        const int                    lane) {
    const float * xn = a.scratch->x_norm;
    for (int e = warp_global; e < a.n_expert; e += n_warps_total) {
        const char * row_ptr = a.w_router + (size_t) e * a.nb_r1;
        float acc = 0.0f;
        if (a.router_is_f16) {
            if (((a.d_in & 1) == 0) && (((uintptr_t) row_ptr & 3u) == 0u)) {
                const half2  * r2 = (const half2  *) row_ptr;
                const float2 * x2 = (const float2 *) xn;
                const int n2 = a.d_in >> 1;
                for (int i = lane; i < n2; i += WARP_SIZE) {
                    const float2 rf = __half22float2(r2[i]);
                    const float2 xf = x2[i];
                    acc += rf.x * xf.x + rf.y * xf.y;
                }
            } else {
                const half * r1 = (const half *) row_ptr;
                for (int i = lane; i < a.d_in; i += WARP_SIZE) {
                    acc += __half2float(r1[i]) * xn[i];
                }
            }
        } else {
            if (((a.d_in & 3) == 0) && (((uintptr_t) row_ptr & 15u) == 0u)) {
                const float4 * r4 = (const float4 *) row_ptr;
                const float4 * x4 = (const float4 *) xn;
                const int n4 = a.d_in >> 2;
                for (int i = lane; i < n4; i += WARP_SIZE) {
                    const float4 rv = r4[i];
                    const float4 xv = x4[i];
                    acc += rv.x * xv.x + rv.y * xv.y + rv.z * xv.z + rv.w * xv.w;
                }
            } else {
                const float * r1 = (const float *) row_ptr;
                for (int i = lane; i < a.d_in; i += WARP_SIZE) {
                    acc += r1[i] * xn[i];
                }
            }
        }
        acc = warp_reduce_sum<WARP_SIZE>(acc);
        if (lane == 0) {
            a.scratch->logits[e] = acc;
        }
    }
}

static __device__ __forceinline__ void moe_mega_phase2b_topk_skip(
        const moe_mega_kernel_args & a,
        const int                    lane) {
    constexpr int MAX_PER_LANE = MEGA_MAX_N_EXP / WARP_SIZE; // 16

    float wt[MAX_PER_LANE];
    float sel[MAX_PER_LANE];

#pragma unroll
    for (int i = 0; i < MAX_PER_LANE; ++i) {
        const int e = lane + i * WARP_SIZE;
        wt[i] = (e < a.n_expert) ? a.scratch->logits[e] : -INFINITY;
    }

    if (!a.delayed_softmax) {
        if (a.use_sigmoid) {
#pragma unroll
            for (int i = 0; i < MAX_PER_LANE; ++i) {
                const int e = lane + i * WARP_SIZE;
                wt[i] = (e < a.n_expert) ? (1.0f / (1.0f + __expf(-wt[i]))) : -INFINITY;
            }
        } else {
            float max_v = -INFINITY;
#pragma unroll
            for (int i = 0; i < MAX_PER_LANE; ++i) {
                const int e = lane + i * WARP_SIZE;
                if (e < a.n_expert) {
                    max_v = fmaxf(max_v, wt[i]);
                }
            }
            max_v = warp_reduce_max<WARP_SIZE>(max_v);

            float sum_v = 0.0f;
#pragma unroll
            for (int i = 0; i < MAX_PER_LANE; ++i) {
                const int e = lane + i * WARP_SIZE;
                if (e < a.n_expert) {
                    const float ev = __expf(wt[i] - max_v);
                    wt[i] = ev;
                    sum_v += ev;
                } else {
                    wt[i] = 0.0f;
                }
            }
            sum_v = warp_reduce_sum<WARP_SIZE>(sum_v);
            const float inv_sum = 1.0f / sum_v;
#pragma unroll
            for (int i = 0; i < MAX_PER_LANE; ++i) {
                const int e = lane + i * WARP_SIZE;
                if (e < a.n_expert) {
                    wt[i] *= inv_sum;
                } else {
                    wt[i] = -INFINITY;
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < MAX_PER_LANE; ++i) {
        const int e = lane + i * WARP_SIZE;
        if (e < a.n_expert) {
            sel[i] = (a.router_bias != nullptr) ? (wt[i] + a.router_bias[e]) : wt[i];
        } else {
            sel[i] = -INFINITY;
        }
    }

    int32_t top_ids[MEGA_MAX_N_USED];
    float   top_w[MEGA_MAX_N_USED];

    for (int k = 0; k < a.n_used; ++k) {
        float best_s = sel[0];
        float best_w = wt[0];
        int   best_e = lane;

#pragma unroll
        for (int i = 1; i < MAX_PER_LANE; ++i) {
            const int e = lane + i * WARP_SIZE;
            if (e < a.n_expert && sel[i] > best_s) {
                best_s = sel[i];
                best_w = wt[i];
                best_e = e;
            }
        }

#pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
            const float os = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, best_s, mask, WARP_SIZE);
            const float ow = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, best_w, mask, WARP_SIZE);
            const int   oe = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, best_e, mask, WARP_SIZE);
            if (os > best_s || (os == best_s && oe < best_e)) {
                best_s = os;
                best_w = ow;
                best_e = oe;
            }
        }

        if ((best_e & (WARP_SIZE - 1)) == lane) {
            sel[best_e / WARP_SIZE] = -INFINITY;
        }

        if (lane == 0) {
            top_ids[k] = best_e;
            top_w[k]   = best_w;
        }
    }

    if (lane == 0) {
        if (a.delayed_softmax) {
            float max_v = -INFINITY;
            for (int u = 0; u < a.n_used; ++u) {
                max_v = fmaxf(max_v, top_w[u]);
            }
            float sum_v = 0.0f;
            for (int u = 0; u < a.n_used; ++u) {
                top_w[u] = __expf(top_w[u] - max_v);
                sum_v += top_w[u];
            }
            const float inv_s = 1.0f / sum_v;
            for (int u = 0; u < a.n_used; ++u) {
                top_w[u] *= inv_s;
            }
        }

        // Optional MoE-Skip dynamic pruning (emits exp_id = -1, weight = 0.0f for skipped slots).
        // When router_bias != nullptr, top_w is ordered by (wt + bias), not raw wt:
        // sort slot indices descending by raw top_w (tie-breaking by slot index ascending)
        // to match topk-moe.cu and llama-moe-skip.cpp bit-for-bit.
        const bool do_top_p = (a.skip_top_p > 0.0f && a.skip_top_p < 1.0f);
        const bool do_beta  = (a.skip_beta > 0.0f);
        if (do_top_p || do_beta) {
            int eff_min_k = a.min_k;
            if (eff_min_k < 1)        { eff_min_k = 1; }
            if (eff_min_k > a.n_used) { eff_min_k = a.n_used; }

            int order[MEGA_MAX_N_USED];
            for (int u = 0; u < a.n_used; ++u) {
                order[u] = u;
            }
            for (int i = 1; i < a.n_used; ++i) {
                const int   key_idx = order[i];
                const float key_w   = top_w[key_idx];
                int j = i - 1;
                while (j >= 0 && (top_w[order[j]] < key_w ||
                                  (top_w[order[j]] == key_w && order[j] > key_idx))) {
                    order[j + 1] = order[j];
                    --j;
                }
                order[j + 1] = key_idx;
            }

            const float w0 = top_w[order[0]];
            float topk_sum = 0.0f;
            for (int r = 0; r < a.n_used; ++r) {
                topk_sum += top_w[order[r]];
            }
            const float top_p_thresh = a.skip_top_p * topk_sum;
            const float beta_thresh  = a.skip_beta * w0;

            float cum = 0.0f;
            for (int r = 0; r < a.n_used; ++r) {
                const int   idx = order[r];
                const float w   = top_w[idx];
                bool drop = false;
                if (r >= eff_min_k) {
                    const bool skip_p = do_top_p && (topk_sum > 0.0f) && (cum >= top_p_thresh);
                    const bool skip_b = do_beta  && (w0 > 0.0f)       && (w < beta_thresh);
                    drop = skip_p || skip_b;
                }
                if (drop) {
                    top_ids[idx] = -1;
                    top_w[idx]   = 0.0f;
                } else {
                    cum += w;
                }
            }
        }

        if (a.renormalize) {
            float kept_sum = 0.0f;
            for (int u = 0; u < a.n_used; ++u) {
                if (top_ids[u] >= 0) {
                    kept_sum += top_w[u];
                }
            }
            const float inv = 1.0f / fmaxf(kept_sum, a.norm_clamp);
            for (int u = 0; u < a.n_used; ++u) {
                if (top_ids[u] >= 0) {
                    top_w[u] *= inv;
                }
            }
        }

        for (int u = 0; u < a.n_used; ++u) {
            const float wf = (top_ids[u] >= 0) ? (top_w[u] * a.routed_scaling_factor) : 0.0f;
            a.scratch->sel_ids[u]     = top_ids[u];
            a.scratch->sel_weights[u] = wf;
            if (a.out_ids != nullptr) {
                a.out_ids[u] = top_ids[u];
            }
            if (a.out_weights != nullptr) {
                a.out_weights[u] = wf;
            }
        }
    }
}

template <ggml_type WTYPE>
static __device__ __forceinline__ void moe_mega_phase3_gate_up_swiglu_q8_1(
        const moe_mega_kernel_args & a,
        const int                    block_id,
        const int                    n_blocks,
        const int                    warp_id,
        const int                    lane,
        float                      * s_h) {
    const int n_ff_blks    = a.n_ff / QK8_1;
    const int total_chunks = a.n_used * n_ff_blks;
    const block_q8_1 * x_q8 = a.scratch->x_norm_q8;

    for (int chunk = block_id; chunk < total_chunks; chunk += n_blocks) {
        const int u   = chunk / n_ff_blks;
        const int blk = chunk % n_ff_blks;

        const int32_t exp_id = a.scratch->sel_ids[u];
        if (exp_id < 0 || exp_id >= a.n_expert) {
            continue; // Uniform across all threads in CTA -> MoE-Skip zero weight loads!
        }

        const char * wg_exp = a.w_gate + (size_t) exp_id * a.nb_g2;
        const char * wu_exp = a.w_up   + (size_t) exp_id * a.nb_u2;

        for (int lr = warp_id; lr < QK8_1; lr += MEGA_NWARPS) {
            const int r = blk * QK8_1 + lr;
            const void * wg = wg_exp + (size_t) r * a.nb_g1;
            const void * wu = wu_exp + (size_t) r * a.nb_u1;

            float g = 0.0f;
            float up = 0.0f;

            if constexpr (WTYPE == GGML_TYPE_Q4_K) {
                const int n_w_blocks = a.d_in / QK_K;
                const int iqs = (lane & 15) * 2;
                for (int kbx = (lane >> 4); kbx < n_w_blocks; kbx += 2) {
                    const block_q8_1 * bx = x_q8 + kbx * (QK_K / QK8_1);
                    g  += vec_dot_q4_K_q8_1(wg, bx, kbx, iqs);
                    up += vec_dot_q4_K_q8_1(wu, bx, kbx, iqs);
                }
            } else {
                const int n_w_blocks = a.d_in / QK8_0;
                const int iqs = (lane & 3) * 2;
                for (int kbx = (lane >> 2); kbx < n_w_blocks; kbx += 8) {
                    const block_q8_1 * bx = x_q8 + kbx;
                    g  += vec_dot_q8_0_q8_1(wg, bx, kbx, iqs);
                    up += vec_dot_q8_0_q8_1(wu, bx, kbx, iqs);
                }
            }

            g  = warp_reduce_sum<WARP_SIZE>(g);
            up = warp_reduce_sum<WARP_SIZE>(up);
            if (lane == 0) {
                s_h[lr] = ggml_cuda_op_silu_single(g) * up;
            }
        }

        __syncthreads();

        if (warp_id == 0) {
            const float val  = s_h[lane];
            const float amax = warp_reduce_max<WARP_SIZE>(fabsf(val));
            const float sum  = warp_reduce_sum<WARP_SIZE>(val);
            const float d    = amax * (1.0f / 127.0f);
            const int8_t q   = (amax == 0.0f) ? (int8_t) 0 : (int8_t) roundf(val / d);

            block_q8_1 * h_dst = &a.scratch->h_q8[u * n_ff_blks + blk];
            h_dst->qs[lane] = q;
            if (lane == 0) {
                h_dst->ds = make_half2(d, sum);
            }
        }

        __syncthreads();
    }
}

template <ggml_type WTYPE>
static __device__ __forceinline__ void moe_mega_phase4_down_wsum_res(
        const moe_mega_kernel_args & a,
        const int                    block_id,
        const int                    n_blocks,
        const int                    tid,
        const int                    warp_id,
        const int                    lane,
        int32_t                    * s_ids,
        float                      * s_w) {
    if (tid < a.n_used) {
        s_ids[tid] = a.scratch->sel_ids[tid];
        s_w[tid]   = a.scratch->sel_weights[tid];
    }
    __syncthreads();

    const int n_ff_blks     = a.n_ff / QK8_1;
    const int n_w_blocks    = (WTYPE == GGML_TYPE_Q4_K) ? (a.n_ff / QK_K) : (a.n_ff / QK8_0);
    const int warp_global   = block_id * MEGA_NWARPS + warp_id;
    const int n_warps_total = n_blocks * MEGA_NWARPS;

    for (int c = warp_global; c < a.d_out; c += n_warps_total) {
        float acc = 0.0f;

        for (int u = 0; u < a.n_used; ++u) {
            const int32_t exp_id = s_ids[u];
            const float   wu     = s_w[u];
            if (exp_id < 0 || exp_id >= a.n_expert || wu == 0.0f) {
                continue;
            }
            const block_q8_1 * h_row = a.scratch->h_q8 + (size_t) u * (size_t) n_ff_blks;
            const void       * wr    = a.w_down + (size_t) exp_id * a.nb_d2 + (size_t) c * a.nb_d1;

            float du = 0.0f;
            if constexpr (WTYPE == GGML_TYPE_Q4_K) {
                const int iqs = (lane & 15) * 2;
                for (int kbx = (lane >> 4); kbx < n_w_blocks; kbx += 2) {
                    const block_q8_1 * bh = h_row + kbx * (QK_K / QK8_1);
                    du += vec_dot_q4_K_q8_1(wr, bh, kbx, iqs);
                }
            } else {
                const int iqs = (lane & 3) * 2;
                for (int kbx = (lane >> 2); kbx < n_w_blocks; kbx += 8) {
                    const block_q8_1 * bh = h_row + kbx;
                    du += vec_dot_q8_0_q8_1(wr, bh, kbx, iqs);
                }
            }

            acc += wu * du;
        }

        acc = warp_reduce_sum<WARP_SIZE>(acc);
        if (lane == 0) {
            a.dst[c] = (a.residual != nullptr) ? (acc + a.residual[c]) : acc;
        }
    }
}

// ============================================================================
// Path A: Single-Launch Cooperative MoE-Block Megakernel (1 launch, grid.sync)
// ============================================================================

#if LLAMA_MOE_HAS_COOP_GROUPS
template <ggml_type WTYPE>
__launch_bounds__(MEGA_BLOCK_SIZE, 2)
static __global__ void moe_block_megakernel_coop(const moe_mega_kernel_args a) {
    namespace cg = cooperative_groups;
    cg::grid_group grid = cg::this_grid();

    const int tid      = (int) threadIdx.x;
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int block_id = (int) blockIdx.x;
    const int n_blocks = (int) gridDim.x;

    __shared__ float   s_h[QK8_1];
    __shared__ int32_t s_ids[MEGA_MAX_N_USED];
    __shared__ float   s_w[MEGA_MAX_N_USED];

    // Phase 1: RMSNorm + inline Q8_1 quantization of x_norm (Block 0)
    if (block_id == 0) {
        moe_mega_phase1_rmsnorm_q8_1(a, tid, warp_id, lane, s_h);
    }
    grid.sync();

    // Phase 2a: Router GEMV logits = x_norm @ W_router^T (all CTAs)
    moe_mega_phase2a_router_gemv(a, block_id * MEGA_NWARPS + warp_id, n_blocks * MEGA_NWARPS, lane);
    grid.sync();

    // Phase 2b: Softmax/Sigmoid + Top-K + MoE-Skip (Block 0, Warp 0)
    if (block_id == 0 && warp_id == 0) {
        moe_mega_phase2b_topk_skip(a, lane);
    }
    grid.sync();

    // Phase 3: Fused Gate + Up + SwiGLU + inline Q8_1 quantization of h (all CTAs)
    moe_mega_phase3_gate_up_swiglu_q8_1<WTYPE>(a, block_id, n_blocks, warp_id, lane, s_h);
    grid.sync();

    // Phase 4: Fused Down + Weighted Sum + optional Residual (all CTAs)
    moe_mega_phase4_down_wsum_res<WTYPE>(a, block_id, n_blocks, tid, warp_id, lane, s_ids, s_w);
}
#endif // LLAMA_MOE_HAS_COOP_GROUPS

// ============================================================================
// Path B: Universal PDL-Chained Split Kernels (fallback when coop unavailable)
// ============================================================================

__launch_bounds__(MEGA_BLOCK_SIZE, 2)
static __global__ void moe_mega_split_norm_route_kernel(const moe_mega_kernel_args a) {
    const int tid     = (int) threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    __shared__ float s_red[MEGA_NWARPS];

    GGML_CUDA_PDL_WAIT();

    moe_mega_phase1_rmsnorm_q8_1(a, tid, warp_id, lane, s_red);
    __syncthreads();

    moe_mega_phase2a_router_gemv(a, warp_id, MEGA_NWARPS, lane);
    __syncthreads();

    if (warp_id == 0) {
        moe_mega_phase2b_topk_skip(a, lane);
    }
    __syncthreads();

    GGML_CUDA_PDL_TRIGGER();
}

template <ggml_type WTYPE>
__launch_bounds__(MEGA_BLOCK_SIZE, 2)
static __global__ void moe_mega_split_gate_up_kernel(const moe_mega_kernel_args a) {
    const int tid      = (int) threadIdx.x;
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int block_id = (int) blockIdx.x;
    const int n_blocks = (int) gridDim.x;

    __shared__ float s_h[QK8_1];

    GGML_CUDA_PDL_WAIT();
    moe_mega_phase3_gate_up_swiglu_q8_1<WTYPE>(a, block_id, n_blocks, warp_id, lane, s_h);
    GGML_CUDA_PDL_TRIGGER();
}

template <ggml_type WTYPE>
__launch_bounds__(MEGA_BLOCK_SIZE, 2)
static __global__ void moe_mega_split_down_kernel(const moe_mega_kernel_args a) {
    const int tid      = (int) threadIdx.x;
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int block_id = (int) blockIdx.x;
    const int n_blocks = (int) gridDim.x;

    __shared__ int32_t s_ids[MEGA_MAX_N_USED];
    __shared__ float   s_w[MEGA_MAX_N_USED];

    GGML_CUDA_PDL_WAIT();
    moe_mega_phase4_down_wsum_res<WTYPE>(a, block_id, n_blocks, tid, warp_id, lane, s_ids, s_w);
}

template <ggml_type WTYPE>
static void dispatch_moe_megakernel(
        ggml_backend_cuda_context  & ctx,
        const moe_mega_kernel_args & args) {
    const int dev = ctx.device;
    ggml_cuda_set_device(dev);
    const auto & dev_info = ggml_cuda_info().devices[dev];
    cudaStream_t stream = ctx.stream();

    const bool force_split = env_flag_enabled("LLAMA_MOE_MEGAKERNEL_FORCE_PDL_SPLIT");
    const bool capturing   = ctx.in_graph_capture || moe_mega_stream_is_capturing(stream);

#if LLAMA_MOE_HAS_COOP_GROUPS
    if (!force_split && !capturing && dev_info.supports_cooperative_launch) {
        int max_blocks_per_sm = 0;
        const cudaError_t occ_err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blocks_per_sm, moe_block_megakernel_coop<WTYPE>, MEGA_BLOCK_SIZE, 0);
        if (occ_err != cudaSuccess) {
            (void) cudaGetLastError();
        }
#if defined(GGML_USE_HIP)
        // On AMD ROCm (especially RDNA WGP scheduling), cap cooperative grids to 1 CTA per CU
        // (matching softmax.cu) so all CTAs are guaranteed co-resident at grid.sync().
        const int eff_blocks_per_sm = (occ_err == cudaSuccess && max_blocks_per_sm > 0) ? 1 : 0;
#else
        const int eff_blocks_per_sm = (occ_err == cudaSuccess && max_blocks_per_sm > 0) ? max_blocks_per_sm : 0;
#endif
        const int max_coop_blocks = eff_blocks_per_sm * dev_info.nsm;
        if (max_coop_blocks >= 1) {
            const int chunks_p3  = args.n_used * (args.n_ff / QK8_1);
            const int blocks_p4  = (args.d_out + MEGA_NWARPS - 1) / MEGA_NWARPS;
            const int blocks_p2  = (args.n_expert + MEGA_NWARPS - 1) / MEGA_NWARPS;
            const int desired    = std::max({ chunks_p3, blocks_p4, blocks_p2, 1 });
            const int grid_x     = std::min(max_coop_blocks, desired);

            moe_mega_kernel_args args_copy = args;
            void * kargs[] = { (void *) &args_copy };
            const cudaError_t coop_err = cudaLaunchCooperativeKernel(
                (void *) moe_block_megakernel_coop<WTYPE>,
                dim3((unsigned) grid_x, 1, 1),
                dim3(MEGA_BLOCK_SIZE, 1, 1),
                kargs,
                0,
                stream);
            if (coop_err == cudaSuccess) {
                return;
            }
            (void) cudaGetLastError();
        }
    }
#else
    GGML_UNUSED(dev_info);
    GGML_UNUSED(force_split);
    GGML_UNUSED(capturing);
#endif

    // Fallback: Universal PDL-chained split (hardware overlapped on SM90+/SM120).
    const int chunks_p3 = args.n_used * (args.n_ff / QK8_1);
    const int blocks_p4 = (args.d_out + MEGA_NWARPS - 1) / MEGA_NWARPS;

    ggml_cuda_launch_kernel_pdl(
        dim3(1, 1, 1), dim3(MEGA_BLOCK_SIZE, 1, 1), 0, stream,
        moe_mega_split_norm_route_kernel, args);

    ggml_cuda_launch_kernel_pdl(
        dim3((unsigned) std::max(chunks_p3, 1), 1, 1), dim3(MEGA_BLOCK_SIZE, 1, 1), 0, stream,
        moe_mega_split_gate_up_kernel<WTYPE>, args);

    ggml_cuda_launch_kernel_pdl(
        dim3((unsigned) std::max(blocks_p4, 1), 1, 1), dim3(MEGA_BLOCK_SIZE, 1, 1), 0, stream,
        moe_mega_split_down_kernel<WTYPE>, args);
}

} // namespace

// ============================================================================
// Public Entry Points
// ============================================================================

bool llama_cuda_pdl_launch_supported(int cc) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < 900) {
        return false;
    }
    const char * env = std::getenv("LLAMA_CUDA_PDL");
    if (env != nullptr && env[0] != '\0' && std::atoi(env) == 0) {
        return false;
    }
    return true;
#else
    GGML_UNUSED(cc);
    return false;
#endif
}

bool ggml_cuda_op_moe_block_megakernel(
        ggml_backend_cuda_context             & ctx,
        const ggml_tensor                     * x,
        const ggml_tensor                     * w_norm,
        const ggml_tensor                     * w_router,
        const ggml_tensor                     * router_bias,
        const ggml_tensor                     * w_gate,
        const ggml_tensor                     * w_up,
        const ggml_tensor                     * w_down,
        const ggml_tensor                     * residual,
        ggml_tensor                           * dst,
        int32_t                                 n_used,
        const ggml_cuda_moe_megakernel_params & params,
        ggml_tensor                           * out_ids,
        ggml_tensor                           * out_weights) {
    if (env_flag_enabled("LLAMA_MOE_MEGAKERNEL_DISABLE")) {
        return false;
    }
    if (!x || !w_router || !w_gate || !w_up || !w_down || !dst) {
        return false;
    }

    const ggml_type wtype = w_gate->type;
    if ((wtype != GGML_TYPE_Q4_K && wtype != GGML_TYPE_Q8_0) ||
        w_up->type != wtype || w_down->type != wtype) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (w_router->type != GGML_TYPE_F32 && w_router->type != GGML_TYPE_F16) {
        return false;
    }
    if (w_norm != nullptr && w_norm->type != GGML_TYPE_F32 && w_norm->type != GGML_TYPE_F16) {
        return false;
    }
    if (router_bias != nullptr && router_bias->type != GGML_TYPE_F32) {
        return false;
    }
    if (residual != nullptr && residual->type != GGML_TYPE_F32) {
        return false;
    }
    if (out_ids != nullptr && out_ids->type != GGML_TYPE_I32) {
        return false;
    }
    if (out_weights != nullptr && out_weights->type != GGML_TYPE_F32) {
        return false;
    }

    // n_tok == 1 decode constraints
    if (x->ne[1] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
        dst->ne[1] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (w_gate->ne[3] != 1 || w_up->ne[3] != 1 || w_down->ne[3] != 1 ||
        w_router->ne[2] != 1 || w_router->ne[3] != 1) {
        return false;
    }

    const int64_t d_in     = w_gate->ne[0];
    const int64_t n_ff     = w_gate->ne[1];
    const int64_t n_expert = w_gate->ne[2];
    const int64_t d_out    = w_down->ne[1];

    if (d_in <= 0 || d_in > MEGA_MAX_D_IN ||
        n_ff <= 0 || n_ff > MEGA_MAX_N_FF ||
        d_out <= 0 || d_out > MEGA_MAX_D_OUT ||
        n_expert <= 0 || n_expert > MEGA_MAX_N_EXP ||
        n_used < 1 || n_used > MEGA_MAX_N_USED || n_used > n_expert) {
        return false;
    }

    const int64_t qk = (wtype == GGML_TYPE_Q4_K) ? QK_K : QK8_0;
    if ((d_in % qk) != 0 || (n_ff % qk) != 0) {
        return false;
    }

    if (x->ne[0] != d_in || dst->ne[0] != d_out ||
        !ggml_are_same_shape(w_gate, w_up) ||
        w_down->ne[0] != n_ff || w_down->ne[2] != n_expert ||
        w_router->ne[0] != d_in || w_router->ne[1] != n_expert) {
        return false;
    }
    if (w_norm != nullptr && (w_norm->ne[0] != d_in || w_norm->ne[1] != 1 || w_norm->ne[2] != 1 || w_norm->ne[3] != 1)) {
        return false;
    }
    if (router_bias != nullptr && (router_bias->ne[0] != n_expert || router_bias->ne[1] != 1)) {
        return false;
    }
    if (residual != nullptr && (residual->ne[0] != d_out || residual->ne[1] != 1 || residual->ne[2] != 1 || residual->ne[3] != 1)) {
        return false;
    }
    if (out_ids != nullptr && ggml_nelements(out_ids) < n_used) {
        return false;
    }
    if (out_weights != nullptr && ggml_nelements(out_weights) < n_used) {
        return false;
    }

    const size_t tsz = ggml_type_size(wtype);
    if (w_gate->nb[0] != tsz || w_up->nb[0] != tsz || w_down->nb[0] != tsz ||
        w_router->nb[0] != ggml_type_size(w_router->type) ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(dst) ||
        (w_norm != nullptr && !ggml_is_contiguous(w_norm)) ||
        (router_bias != nullptr && !ggml_is_contiguous(router_bias)) ||
        (residual != nullptr && !ggml_is_contiguous(residual)) ||
        (out_ids != nullptr && !ggml_is_contiguous(out_ids)) ||
        (out_weights != nullptr && !ggml_is_contiguous(out_weights))) {
        return false;
    }

    llama_moe_mega_scratch * scratch = moe_mega_get_scratch(ctx);
    if (scratch == nullptr) {
        return false;
    }

    moe_mega_kernel_args args = {};
    args.x                     = (const float *) x->data;
    args.w_norm                = w_norm ? w_norm->data : nullptr;
    args.w_router              = (const char *) w_router->data;
    args.router_bias           = router_bias ? (const float *) router_bias->data : nullptr;
    args.w_gate                = (const char *) w_gate->data;
    args.w_up                  = (const char *) w_up->data;
    args.w_down                = (const char *) w_down->data;
    args.residual              = residual ? (const float *) residual->data : nullptr;
    args.dst                   = (float *) dst->data;
    args.out_ids               = out_ids ? (int32_t *) out_ids->data : nullptr;
    args.out_weights           = out_weights ? (float *) out_weights->data : nullptr;
    args.scratch               = scratch;

    args.d_in                  = (int) d_in;
    args.n_ff                  = (int) n_ff;
    args.d_out                 = (int) d_out;
    args.n_expert              = (int) n_expert;
    args.n_used                = (int) n_used;
    args.norm_is_f16           = (w_norm != nullptr && w_norm->type == GGML_TYPE_F16) ? 1 : 0;
    args.has_norm              = (w_norm != nullptr) ? 1 : 0;
    args.apply_rmsnorm         = params.apply_rmsnorm ? 1 : 0;
    args.router_is_f16         = (w_router->type == GGML_TYPE_F16) ? 1 : 0;
    args.use_sigmoid           = params.use_sigmoid ? 1 : 0;
    args.delayed_softmax       = params.delayed_softmax ? 1 : 0;
    args.renormalize           = params.renormalize ? 1 : 0;
    args.min_k                 = params.min_k;

    args.rms_eps               = params.rms_eps;
    args.norm_clamp            = params.norm_clamp;
    args.routed_scaling_factor = params.routed_scaling_factor;
    args.skip_top_p            = params.skip_top_p;
    args.skip_beta             = params.skip_beta;

    args.nb_r1                 = w_router->nb[1];
    args.nb_g1                 = w_gate->nb[1];
    args.nb_g2                 = w_gate->nb[2];
    args.nb_u1                 = w_up->nb[1];
    args.nb_u2                 = w_up->nb[2];
    args.nb_d1                 = w_down->nb[1];
    args.nb_d2                 = w_down->nb[2];

    if (wtype == GGML_TYPE_Q4_K) {
        dispatch_moe_megakernel<GGML_TYPE_Q4_K>(ctx, args);
    } else {
        dispatch_moe_megakernel<GGML_TYPE_Q8_0>(ctx, args);
    }

    return true;
}
