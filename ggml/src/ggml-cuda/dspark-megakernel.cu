// ============================================================================
// Weights That Stay: Persistent On-Chip Vocab-Shard Megakernel (CUDA)
// Targets: NVIDIA Blackwell (sm_120 / sm_120a), DGX Spark (sm_121), sm_80+
//
// Zero raw PTX, nvcc 13.1 clean, 0 warnings, matching extern "C" declarations.
// ============================================================================

#include "dspark-megakernel.cuh"
#include "common.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace {

static constexpr int DSPARK_MEGA_THREADS    = 256;
static constexpr int DSPARK_MEGA_WARP_SIZE  = 32;
static constexpr int DSPARK_MEGA_WARPS      = DSPARK_MEGA_THREADS / DSPARK_MEGA_WARP_SIZE;
static constexpr int DSPARK_MEGA_MAX_RANK   = 512;

__device__ __forceinline__ float dspark_sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Merge two online-softmax + argmax states with exact deterministic tie-breaking
// (lower vocab index wins ties, matching serial left-to-right scan).
__device__ __forceinline__ void dspark_combine_online(
        float   & max_a,
        int32_t & idx_a,
        float   & sum_a,
        float     max_b,
        int32_t   idx_b,
        float     sum_b) {
    if (idx_b < 0) {
        return;
    }
    if (idx_a < 0) {
        max_a = max_b;
        idx_a = idx_b;
        sum_a = sum_b;
        return;
    }
    const bool b_better = (max_b > max_a) || (max_b == max_a && idx_b < idx_a);
    if (b_better) {
        sum_a = sum_b + sum_a * expf(max_a - max_b);
        max_a = max_b;
        idx_a = idx_b;
    } else {
        sum_a = sum_a + sum_b * expf(max_b - max_a);
    }
}

// Persistent single-launch DSpark vocab-shard walk kernel.
// Grid:  (n_blocks, 1, 1) - 1 persistent CTA per sequence block.
// Block: (DSPARK_MEGA_THREADS, 1, 1) - 8 warps cooperating on vocab shards.
// Dynamic shared memory:
//   float   smem_markov[rank]
//   float   smem_state[rank]
//   float   smem_next_state[rank]
//   float   smem_w1[rank]
//   float   smem_max[DSPARK_MEGA_WARPS]
//   int32_t smem_idx[DSPARK_MEGA_WARPS]
//   float   smem_sum[DSPARK_MEGA_WARPS]
//   int32_t smem_ctrl[2]  // [0] = prev_tok, [1] = stop_flag
__global__ void dspark_megakernel_walk_kernel(
        const float   * __restrict__ base_logits,
        const float   * __restrict__ w1,
        const float   * __restrict__ w2,
        const float   * __restrict__ w2_b,
        const float   * __restrict__ hidden,
        const float   * __restrict__ f_rnn,
        const float   * __restrict__ joint_proj,
        const float   * __restrict__ joint_proj_b,
        const float   * __restrict__ conf_inp,
        const float   * __restrict__ conf_proj,
        const float   * __restrict__ conf_proj_b,
        const int32_t * __restrict__ d2t,
        const int32_t * __restrict__ anchor_tokens,
        int32_t       * __restrict__ out_tokens,
        float         * __restrict__ out_probs,
        float         * __restrict__ out_confs,
        int32_t       * __restrict__ out_n_steps,
        int32_t                      n_steps,
        int32_t                      n_vocab,
        int32_t                      n_vocab_in,
        int32_t                      rank,
        int32_t                      n_embd,
        int32_t                      n_joint,
        float                        softcap,
        float                        p_min) {
    extern __shared__ float smem[];

    float   * smem_markov     = smem;
    float   * smem_state      = smem_markov     + rank;
    float   * smem_next_state = smem_state      + rank;
    float   * smem_w1         = smem_next_state + rank;
    float   * smem_max        = smem_w1         + rank;
    float   * smem_sum        = smem_max        + DSPARK_MEGA_WARPS;
    int32_t * smem_idx        = reinterpret_cast<int32_t *>(smem_sum + DSPARK_MEGA_WARPS);
    int32_t * smem_ctrl       = smem_idx        + DSPARK_MEGA_WARPS;

    const int blk  = (int) blockIdx.x;
    const int tid  = (int) threadIdx.x;
    const int lane = tid & (DSPARK_MEGA_WARP_SIZE - 1);
    const int warp = tid / DSPARK_MEGA_WARP_SIZE;

    const bool is_rnn   = (joint_proj != nullptr && hidden != nullptr && n_joint > 0);
    const bool has_conf = (conf_proj != nullptr && conf_inp != nullptr && n_embd > 0);

    // Initialize recurrent state & anchor token on-chip once for all steps.
    for (int r = tid; r < rank; r += DSPARK_MEGA_THREADS) {
        smem_state[r] = 0.0f;
    }
    if (tid == 0) {
        smem_ctrl[0] = anchor_tokens[blk];
        smem_ctrl[1] = 0;
        out_n_steps[blk] = 0;
    }
    __syncthreads();

    const float * blk_base   = base_logits + (size_t) blk * (size_t) n_steps * (size_t) n_vocab;
    const float * blk_hidden = hidden   ? (hidden   + (size_t) blk * (size_t) n_steps * (size_t) n_embd) : nullptr;
    const float * blk_frnn   = f_rnn    ? (f_rnn    + (size_t) blk * (size_t) n_embd) : nullptr;
    const float * blk_cinp   = conf_inp ? (conf_inp + (size_t) blk * (size_t) n_steps * (size_t) n_embd) : nullptr;
    int32_t     * blk_otok   = out_tokens + (size_t) blk * (size_t) n_steps;
    float       * blk_oprob  = out_probs  + (size_t) blk * (size_t) n_steps;
    float       * blk_oconf  = out_confs  + (size_t) blk * (size_t) n_steps;

    const float inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    // Persistent step loop: weights stay resident in L1/L2 across all serial draft steps.
    for (int step = 0; step < n_steps; ++step) {
        if (smem_ctrl[1] != 0) {
            break;
        }

        const int32_t prev_raw = smem_ctrl[0];
        const int32_t prev_tok = (prev_raw >= 0 && prev_raw < n_vocab_in) ? prev_raw : 0;
        const float * w1_row   = w1 + (size_t) prev_tok * (size_t) rank;

        // Stage 1: Load w1[prev_tok] into on-chip shared memory.
        for (int r = tid; r < rank; r += DSPARK_MEGA_THREADS) {
            const float v = w1_row[r];
            smem_w1[r] = v;
            if (!is_rnn) {
                smem_markov[r] = v;
            }
        }
        __syncthreads();

        // Optional Stage 1b: Gated RNN state update entirely on-chip.
        if (is_rnn) {
            const float * h_step = blk_hidden + (size_t) step * (size_t) n_embd;
            for (int r = tid; r < rank; r += DSPARK_MEGA_THREADS) {
                const float * row_g = joint_proj + (size_t) (r)            * (size_t) n_joint;
                const float * row_c = joint_proj + (size_t) (rank + r)     * (size_t) n_joint;
                const float * row_m = joint_proj + (size_t) (2 * rank + r) * (size_t) n_joint;

                float acc_g = joint_proj_b ? joint_proj_b[r]            : 0.0f;
                float acc_c = joint_proj_b ? joint_proj_b[rank + r]     : 0.0f;
                float acc_m = joint_proj_b ? joint_proj_b[2 * rank + r] : 0.0f;

                int off = 0;
                for (int j = 0; j < rank; ++j) {
                    const float x = smem_state[j];
                    acc_g = fmaf(row_g[off + j], x, acc_g);
                    acc_c = fmaf(row_c[off + j], x, acc_c);
                    acc_m = fmaf(row_m[off + j], x, acc_m);
                }
                off += rank;
                for (int j = 0; j < rank; ++j) {
                    const float x = smem_w1[j];
                    acc_g = fmaf(row_g[off + j], x, acc_g);
                    acc_c = fmaf(row_c[off + j], x, acc_c);
                    acc_m = fmaf(row_m[off + j], x, acc_m);
                }
                off += rank;
                for (int j = 0; j < n_embd; ++j) {
                    const float x = h_step[j];
                    acc_g = fmaf(row_g[off + j], x, acc_g);
                    acc_c = fmaf(row_c[off + j], x, acc_c);
                    acc_m = fmaf(row_m[off + j], x, acc_m);
                }
                off += n_embd;
                if (blk_frnn != nullptr && off + n_embd <= n_joint) {
                    for (int j = 0; j < n_embd; ++j) {
                        const float x = blk_frnn[j];
                        acc_g = fmaf(row_g[off + j], x, acc_g);
                        acc_c = fmaf(row_c[off + j], x, acc_c);
                        acc_m = fmaf(row_m[off + j], x, acc_m);
                    }
                }

                const float gate   = dspark_sigmoidf(acc_g);
                const float cand   = tanhf(acc_c);
                const float prev_s = smem_state[r];
                smem_next_state[r] = cand + gate * (prev_s - cand);
                smem_markov[r]     = tanhf(acc_m);
            }
            __syncthreads();
            for (int r = tid; r < rank; r += DSPARK_MEGA_THREADS) {
                smem_state[r] = smem_next_state[r];
            }
            __syncthreads();
        }

        // Stage 2: Vocab-sharded dot(w2[v], markov) + base_logits + online argmax & softmax.
        const float * base_step = blk_base + (size_t) step * (size_t) n_vocab;

        float   local_max = -FLT_MAX;
        int32_t local_idx = -1;
        float   local_sum = 0.0f;

        for (int v = tid; v < n_vocab; v += DSPARK_MEGA_THREADS) {
            const float * w2_row = w2 + (size_t) v * (size_t) rank;
            float dot = w2_b ? w2_b[v] : 0.0f;
            int r = 0;
            for (; r + 3 < rank; r += 4) {
                dot = fmaf(w2_row[r + 0], smem_markov[r + 0], dot);
                dot = fmaf(w2_row[r + 1], smem_markov[r + 1], dot);
                dot = fmaf(w2_row[r + 2], smem_markov[r + 2], dot);
                dot = fmaf(w2_row[r + 3], smem_markov[r + 3], dot);
            }
            for (; r < rank; ++r) {
                dot = fmaf(w2_row[r], smem_markov[r], dot);
            }

            float logit = base_step[v] + dot;
            if (softcap > 0.0f) {
                logit = softcap * tanhf(logit * inv_softcap);
            }

            if (local_idx < 0) {
                local_max = logit;
                local_idx = v;
                local_sum = 1.0f;
            } else if (logit > local_max || (logit == local_max && v < local_idx)) {
                local_sum = local_sum * expf(local_max - logit) + 1.0f;
                local_max = logit;
                local_idx = v;
            } else {
                local_sum += expf(logit - local_max);
            }
        }

        // Stage 3: Warp-level online reduction.
        const unsigned full_mask = 0xFFFFFFFFu;
        for (int offset = DSPARK_MEGA_WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const float   other_max = __shfl_xor_sync(full_mask, local_max, offset);
            const int32_t other_idx = __shfl_xor_sync(full_mask, local_idx, offset);
            const float   other_sum = __shfl_xor_sync(full_mask, local_sum, offset);
            // Only fold each pair once via deterministic lane ordering so sum_exp is exact.
            if ((lane & offset) == 0) {
                dspark_combine_online(local_max, local_idx, local_sum, other_max, other_idx, other_sum);
            }
        }

        if (lane == 0) {
            smem_max[warp] = local_max;
            smem_idx[warp] = local_idx;
            smem_sum[warp] = local_sum;
        }
        __syncthreads();

        // Stage 4: Block-level final reduction + calibrated confidence + p_min early-stop.
        if (tid == 0) {
            float   best_max = -FLT_MAX;
            int32_t best_idx = -1;
            float   tot_sum  = 0.0f;
            for (int w = 0; w < DSPARK_MEGA_WARPS; ++w) {
                dspark_combine_online(best_max, best_idx, tot_sum, smem_max[w], smem_idx[w], smem_sum[w]);
            }

            const float max_prob = (tot_sum > 0.0f) ? (1.0f / tot_sum) : 0.0f;
            float conf = max_prob;
            if (has_conf) {
                const float * ci = blk_cinp + (size_t) step * (size_t) n_embd;
                float cacc = conf_proj_b ? conf_proj_b[0] : 0.0f;
                for (int j = 0; j < n_embd; ++j) {
                    cacc = fmaf(conf_proj[j], ci[j], cacc);
                }
                for (int j = 0; j < rank; ++j) {
                    cacc = fmaf(conf_proj[n_embd + j], smem_markov[j], cacc);
                }
                conf = dspark_sigmoidf(cacc);
            }

            if (best_idx < 0 || (p_min > 0.0f && conf < p_min)) {
                smem_ctrl[1] = 1;
            } else {
                const int32_t tok = d2t ? d2t[best_idx] : best_idx;
                blk_otok[step]  = tok;
                blk_oprob[step] = max_prob;
                blk_oconf[step] = conf;
                smem_ctrl[0]    = tok;
                out_n_steps[blk] = step + 1;
            }
        }
        __syncthreads();
    }
}

} // anonymous namespace

extern "C" int ggml_cuda_dspark_megakernel_walk_device(
        const ggml_dspark_megakernel_params * p) {
    if (!p || !p->base_logits || !p->w1 || !p->w2 || !p->anchor_tokens ||
        !p->out_tokens || !p->out_probs || !p->out_confs || !p->out_n_steps) {
        return -1;
    }
    if (p->n_blocks <= 0 || p->n_steps <= 0 || p->n_vocab <= 0 ||
        p->n_vocab_in <= 0 || p->rank <= 0 || p->rank > DSPARK_MEGA_MAX_RANK) {
        return -2;
    }

    const size_t smem_bytes =
        (size_t) (4 * p->rank + 2 * DSPARK_MEGA_WARPS) * sizeof(float) +
        (size_t) (DSPARK_MEGA_WARPS + 2) * sizeof(int32_t);

    cudaStream_t stream = p->stream ? static_cast<cudaStream_t>(p->stream) : nullptr;
    dim3 grid((unsigned int) p->n_blocks, 1u, 1u);
    dim3 block((unsigned int) DSPARK_MEGA_THREADS, 1u, 1u);

    dspark_megakernel_walk_kernel<<<grid, block, smem_bytes, stream>>>(
            p->base_logits,
            p->w1,
            p->w2,
            p->w2_b,
            p->hidden,
            p->f_rnn,
            p->joint_proj,
            p->joint_proj_b,
            p->conf_inp,
            p->conf_proj,
            p->conf_proj_b,
            p->d2t,
            p->anchor_tokens,
            p->out_tokens,
            p->out_probs,
            p->out_confs,
            p->out_n_steps,
            p->n_steps,
            p->n_vocab,
            p->n_vocab_in,
            p->rank,
            p->n_embd,
            p->n_joint,
            p->softcap,
            p->p_min);

    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : -3;
}

extern "C" int ggml_cuda_dspark_megakernel_walk(
        const ggml_dspark_megakernel_params * hp) {
    if (!hp || !hp->base_logits || !hp->w1 || !hp->w2 || !hp->anchor_tokens ||
        !hp->out_tokens || !hp->out_probs || !hp->out_confs || !hp->out_n_steps) {
        return -1;
    }
    if (hp->n_blocks <= 0 || hp->n_steps <= 0 || hp->n_vocab <= 0 ||
        hp->n_vocab_in <= 0 || hp->rank <= 0 || hp->rank > DSPARK_MEGA_MAX_RANK) {
        return -2;
    }

    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
        return -4;
    }

    const size_t base_bytes   = (size_t) hp->n_blocks * (size_t) hp->n_steps * (size_t) hp->n_vocab * sizeof(float);
    const size_t w1_bytes     = (size_t) hp->n_vocab_in * (size_t) hp->rank * sizeof(float);
    const size_t w2_bytes     = (size_t) hp->n_vocab * (size_t) hp->rank * sizeof(float);
    const size_t w2b_bytes    = hp->w2_b ? ((size_t) hp->n_vocab * sizeof(float)) : 0u;
    const size_t hidden_bytes = (hp->hidden && hp->n_embd > 0)
            ? ((size_t) hp->n_blocks * (size_t) hp->n_steps * (size_t) hp->n_embd * sizeof(float)) : 0u;
    const size_t frnn_bytes   = (hp->f_rnn && hp->n_embd > 0)
            ? ((size_t) hp->n_blocks * (size_t) hp->n_embd * sizeof(float)) : 0u;
    const size_t jp_bytes     = (hp->joint_proj && hp->n_joint > 0)
            ? ((size_t) 3 * (size_t) hp->rank * (size_t) hp->n_joint * sizeof(float)) : 0u;
    const size_t jpb_bytes    = (hp->joint_proj_b && jp_bytes > 0u)
            ? ((size_t) 3 * (size_t) hp->rank * sizeof(float)) : 0u;
    const size_t cinp_bytes   = (hp->conf_inp && hp->conf_proj && hp->n_embd > 0)
            ? ((size_t) hp->n_blocks * (size_t) hp->n_steps * (size_t) hp->n_embd * sizeof(float)) : 0u;
    const size_t cproj_bytes  = (cinp_bytes > 0u)
            ? ((size_t) (hp->n_embd + hp->rank) * sizeof(float)) : 0u;
    const size_t cprojb_bytes = (cinp_bytes > 0u && hp->conf_proj_b) ? sizeof(float) : 0u;
    const size_t d2t_bytes    = hp->d2t ? ((size_t) hp->n_vocab * sizeof(int32_t)) : 0u;
    const size_t anchor_bytes = (size_t) hp->n_blocks * sizeof(int32_t);
    const size_t otok_bytes   = (size_t) hp->n_blocks * (size_t) hp->n_steps * sizeof(int32_t);
    const size_t oprob_bytes  = (size_t) hp->n_blocks * (size_t) hp->n_steps * sizeof(float);
    const size_t onst_bytes   = (size_t) hp->n_blocks * sizeof(int32_t);

    float   * d_base   = nullptr;
    float   * d_w1     = nullptr;
    float   * d_w2     = nullptr;
    float   * d_w2b    = nullptr;
    float   * d_hidden = nullptr;
    float   * d_frnn   = nullptr;
    float   * d_jp     = nullptr;
    float   * d_jpb    = nullptr;
    float   * d_cinp   = nullptr;
    float   * d_cproj  = nullptr;
    float   * d_cprojb = nullptr;
    int32_t * d_d2t    = nullptr;
    int32_t * d_anchor = nullptr;
    int32_t * d_otok   = nullptr;
    float   * d_oprob  = nullptr;
    float   * d_oconf  = nullptr;
    int32_t * d_onst   = nullptr;

    int rc = -5;
    const bool alloc_ok =
        cudaMalloc((void **) &d_base,   base_bytes)   == cudaSuccess &&
        cudaMalloc((void **) &d_w1,     w1_bytes)     == cudaSuccess &&
        cudaMalloc((void **) &d_w2,     w2_bytes)     == cudaSuccess &&
        (!w2b_bytes    || cudaMalloc((void **) &d_w2b,    w2b_bytes)    == cudaSuccess) &&
        (!hidden_bytes || cudaMalloc((void **) &d_hidden, hidden_bytes) == cudaSuccess) &&
        (!frnn_bytes   || cudaMalloc((void **) &d_frnn,   frnn_bytes)   == cudaSuccess) &&
        (!jp_bytes     || cudaMalloc((void **) &d_jp,     jp_bytes)     == cudaSuccess) &&
        (!jpb_bytes    || cudaMalloc((void **) &d_jpb,    jpb_bytes)    == cudaSuccess) &&
        (!cinp_bytes   || cudaMalloc((void **) &d_cinp,   cinp_bytes)   == cudaSuccess) &&
        (!cproj_bytes  || cudaMalloc((void **) &d_cproj,  cproj_bytes)  == cudaSuccess) &&
        (!cprojb_bytes || cudaMalloc((void **) &d_cprojb, cprojb_bytes) == cudaSuccess) &&
        (!d2t_bytes    || cudaMalloc((void **) &d_d2t,    d2t_bytes)    == cudaSuccess) &&
        cudaMalloc((void **) &d_anchor, anchor_bytes) == cudaSuccess &&
        cudaMalloc((void **) &d_otok,   otok_bytes)   == cudaSuccess &&
        cudaMalloc((void **) &d_oprob,  oprob_bytes)  == cudaSuccess &&
        cudaMalloc((void **) &d_oconf,  oprob_bytes)  == cudaSuccess &&
        cudaMalloc((void **) &d_onst,   onst_bytes)   == cudaSuccess;

    if (alloc_ok) {
        const bool cpy_ok =
            cudaMemcpy(d_base,   hp->base_logits,   base_bytes,   cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(d_w1,     hp->w1,            w1_bytes,     cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(d_w2,     hp->w2,            w2_bytes,     cudaMemcpyHostToDevice) == cudaSuccess &&
            (!w2b_bytes    || cudaMemcpy(d_w2b,    hp->w2_b,         w2b_bytes,    cudaMemcpyHostToDevice) == cudaSuccess) &&
            (!hidden_bytes || cudaMemcpy(d_hidden, hp->hidden,       hidden_bytes, cudaMemcpyHostToDevice) == cudaSuccess) &&
            (!frnn_bytes   || cudaMemcpy(d_frnn,   hp->f_rnn,        frnn_bytes,   cudaMemcpyHostToDevice) == cudaSuccess) &&
            (!jp_bytes     || cudaMemcpy(d_jp,     hp->joint_proj,   jp_bytes,     cudaMemcpyHostToDevice) == cudaSuccess) &&
            (!jpb_bytes    || cudaMemcpy(d_jpb,    hp->joint_proj_b, jpb_bytes,    cudaMemcpyHostToDevice) == cudaSuccess) &&
            (!cinp_bytes   || cudaMemcpy(d_cinp,   hp->conf_inp,     cinp_bytes,   cudaMemcpyHostToDevice) == cudaSuccess) &&
            (!cproj_bytes  || cudaMemcpy(d_cproj,  hp->conf_proj,    cproj_bytes,  cudaMemcpyHostToDevice) == cudaSuccess) &&
            (!cprojb_bytes || cudaMemcpy(d_cprojb, hp->conf_proj_b,  cprojb_bytes, cudaMemcpyHostToDevice) == cudaSuccess) &&
            (!d2t_bytes    || cudaMemcpy(d_d2t,    hp->d2t,          d2t_bytes,    cudaMemcpyHostToDevice) == cudaSuccess) &&
            cudaMemcpy(d_anchor, hp->anchor_tokens, anchor_bytes, cudaMemcpyHostToDevice) == cudaSuccess;

        if (cpy_ok) {
            ggml_dspark_megakernel_params dp = *hp;
            dp.base_logits   = d_base;
            dp.w1            = d_w1;
            dp.w2            = d_w2;
            dp.w2_b          = d_w2b;
            dp.hidden        = d_hidden;
            dp.f_rnn         = d_frnn;
            dp.joint_proj    = d_jp;
            dp.joint_proj_b  = d_jpb;
            dp.conf_inp      = d_cinp;
            dp.conf_proj     = d_cproj;
            dp.conf_proj_b   = d_cprojb;
            dp.d2t           = d_d2t;
            dp.anchor_tokens = d_anchor;
            dp.out_tokens    = d_otok;
            dp.out_probs     = d_oprob;
            dp.out_confs     = d_oconf;
            dp.out_n_steps   = d_onst;

            if (ggml_cuda_dspark_megakernel_walk_device(&dp) == 0 &&
                cudaDeviceSynchronize() == cudaSuccess &&
                cudaMemcpy(hp->out_tokens,  d_otok,  otok_bytes,  cudaMemcpyDeviceToHost) == cudaSuccess &&
                cudaMemcpy(hp->out_probs,   d_oprob, oprob_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                cudaMemcpy(hp->out_confs,   d_oconf, oprob_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                cudaMemcpy(hp->out_n_steps, d_onst,  onst_bytes,  cudaMemcpyDeviceToHost) == cudaSuccess) {
                rc = 0;
            }
        }
    }

    if (d_onst)   { cudaFree(d_onst);   }
    if (d_oconf)  { cudaFree(d_oconf);  }
    if (d_oprob)  { cudaFree(d_oprob);  }
    if (d_otok)   { cudaFree(d_otok);   }
    if (d_anchor) { cudaFree(d_anchor); }
    if (d_d2t)    { cudaFree(d_d2t);    }
    if (d_cprojb) { cudaFree(d_cprojb); }
    if (d_cproj)  { cudaFree(d_cproj);  }
    if (d_cinp)   { cudaFree(d_cinp);   }
    if (d_jpb)    { cudaFree(d_jpb);    }
    if (d_jp)     { cudaFree(d_jp);     }
    if (d_frnn)   { cudaFree(d_frnn);   }
    if (d_hidden) { cudaFree(d_hidden); }
    if (d_w2b)    { cudaFree(d_w2b);    }
    if (d_w2)     { cudaFree(d_w2);     }
    if (d_w1)     { cudaFree(d_w1);     }
    if (d_base)   { cudaFree(d_base);   }

    return rc;
}
