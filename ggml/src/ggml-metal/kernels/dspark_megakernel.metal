// SPDX-License-Identifier: MIT
// Weights That Stay: SIP-Safe Metal 4 / Apple M5 Pro Persistent Vocab-Shard DSpark Megakernel
// Zero private SPIs, 100% SIP-safe, SIMD-group 32-lane online softmax + argmax reductions.

#include <metal_stdlib>

using namespace metal;

struct dspark_mega_walk_kargs {
    uint32_t n_blocks;
    uint32_t n_steps;
    uint32_t n_vocab;
    uint32_t n_vocab_in;
    uint32_t rank;
    uint32_t n_embd;
    uint32_t n_joint;
    // bit0: has_w2_b, bit1: is_rnn, bit2: has_frnn, bit3: has_conf,
    // bit4: has_d2t,  bit5: has_joint_proj_b, bit6: has_conf_proj_b
    uint32_t flags;
    float    softcap;
    float    p_min;
    uint32_t pad0;
    uint32_t pad1;
};

static inline float dspark_mtl_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline void dspark_mtl_combine(
        thread float   & max_a,
        thread int32_t & idx_a,
        thread float   & sum_a,
        float            max_b,
        int32_t          idx_b,
        float            sum_b) {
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
        sum_a = sum_b + sum_a * exp(max_a - max_b);
        max_a = max_b;
        idx_a = idx_b;
    } else {
        sum_a = sum_a + sum_b * exp(max_b - max_a);
    }
}

// Persistent single-dispatch DSpark vocab-shard megakernel for Apple Silicon.
// Threadgroup: (256, 1, 1) - 8 SIMD groups of 32 lanes per sequence block.
// Grid:        (n_blocks, 1, 1)
kernel void kernel_dspark_megakernel_walk_f32(
        constant dspark_mega_walk_kargs & args          [[buffer(0)]],
        device const float              * base_logits   [[buffer(1)]],
        device const float              * w1            [[buffer(2)]],
        device const float              * w2            [[buffer(3)]],
        device const float              * w2_b          [[buffer(4)]],
        device const float              * hidden        [[buffer(5)]],
        device const float              * f_rnn         [[buffer(6)]],
        device const float              * joint_proj    [[buffer(7)]],
        device const float              * joint_proj_b  [[buffer(8)]],
        device const float              * conf_inp      [[buffer(9)]],
        device const float              * conf_proj     [[buffer(10)]],
        device const float              * conf_proj_b   [[buffer(11)]],
        device const int32_t            * d2t           [[buffer(12)]],
        device const int32_t            * anchor_tokens [[buffer(13)]],
        device       int32_t            * out_tokens    [[buffer(14)]],
        device       float              * out_probs     [[buffer(15)]],
        device       float              * out_confs     [[buffer(16)]],
        device       int32_t            * out_n_steps   [[buffer(17)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]],
        uint  sgid  [[simdgroup_index_in_threadgroup]]) {
    const uint blk = tgpig.x;
    if (blk >= args.n_blocks || args.rank == 0u || args.rank > 512u) {
        return;
    }

    constexpr uint TG_THREADS = 256u;
    constexpr uint N_SG       = 8u;

    threadgroup float   tg_markov[512];
    threadgroup float   tg_state[512];
    threadgroup float   tg_next_state[512];
    threadgroup float   tg_w1[512];
    threadgroup float   tg_max[N_SG];
    threadgroup int32_t tg_idx[N_SG];
    threadgroup float   tg_sum[N_SG];
    threadgroup int32_t tg_prev;
    threadgroup int32_t tg_stop;

    const bool has_w2_b         = (args.flags & 1u)  != 0u;
    const bool is_rnn           = (args.flags & 2u)  != 0u;
    const bool has_frnn         = (args.flags & 4u)  != 0u;
    const bool has_conf         = (args.flags & 8u)  != 0u;
    const bool has_d2t          = (args.flags & 16u) != 0u;
    const bool has_joint_proj_b = (args.flags & 32u) != 0u;
    const bool has_conf_proj_b  = (args.flags & 64u) != 0u;

    for (uint r = tid; r < args.rank; r += TG_THREADS) {
        tg_state[r] = 0.0f;
    }
    if (tid == 0u) {
        tg_prev = anchor_tokens[blk];
        tg_stop = 0;
        out_n_steps[blk] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong blk_base_off   = (ulong)blk * (ulong)args.n_steps * (ulong)args.n_vocab;
    const ulong blk_hidden_off = (ulong)blk * (ulong)args.n_steps * (ulong)args.n_embd;
    const ulong blk_frnn_off   = (ulong)blk * (ulong)args.n_embd;
    const ulong blk_out_off    = (ulong)blk * (ulong)args.n_steps;
    const float inv_softcap    = (args.softcap > 0.0f) ? (1.0f / args.softcap) : 0.0f;

    for (uint step = 0u; step < args.n_steps; ++step) {
        if (tg_stop != 0) {
            break;
        }

        const int32_t prev_raw = tg_prev;
        const uint prev_tok    = (prev_raw >= 0 && (uint)prev_raw < args.n_vocab_in) ? (uint)prev_raw : 0u;
        const ulong w1_off     = (ulong)prev_tok * (ulong)args.rank;

        for (uint r = tid; r < args.rank; r += TG_THREADS) {
            const float v = w1[w1_off + r];
            tg_w1[r] = v;
            if (!is_rnn) {
                tg_markov[r] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (is_rnn) {
            const ulong h_off = blk_hidden_off + (ulong)step * (ulong)args.n_embd;
            for (uint r = tid; r < args.rank; r += TG_THREADS) {
                const ulong rg = (ulong)(r)                 * (ulong)args.n_joint;
                const ulong rc = (ulong)(args.rank + r)     * (ulong)args.n_joint;
                const ulong rm = (ulong)(2u * args.rank + r) * (ulong)args.n_joint;

                float acc_g = has_joint_proj_b ? joint_proj_b[r]                 : 0.0f;
                float acc_c = has_joint_proj_b ? joint_proj_b[args.rank + r]     : 0.0f;
                float acc_m = has_joint_proj_b ? joint_proj_b[2u * args.rank + r] : 0.0f;

                uint off = 0u;
                for (uint j = 0u; j < args.rank; ++j) {
                    const float x = tg_state[j];
                    acc_g = fma(joint_proj[rg + off + j], x, acc_g);
                    acc_c = fma(joint_proj[rc + off + j], x, acc_c);
                    acc_m = fma(joint_proj[rm + off + j], x, acc_m);
                }
                off += args.rank;
                for (uint j = 0u; j < args.rank; ++j) {
                    const float x = tg_w1[j];
                    acc_g = fma(joint_proj[rg + off + j], x, acc_g);
                    acc_c = fma(joint_proj[rc + off + j], x, acc_c);
                    acc_m = fma(joint_proj[rm + off + j], x, acc_m);
                }
                off += args.rank;
                for (uint j = 0u; j < args.n_embd; ++j) {
                    const float x = hidden[h_off + j];
                    acc_g = fma(joint_proj[rg + off + j], x, acc_g);
                    acc_c = fma(joint_proj[rc + off + j], x, acc_c);
                    acc_m = fma(joint_proj[rm + off + j], x, acc_m);
                }
                off += args.n_embd;
                if (has_frnn && off + args.n_embd <= args.n_joint) {
                    for (uint j = 0u; j < args.n_embd; ++j) {
                        const float x = f_rnn[blk_frnn_off + j];
                        acc_g = fma(joint_proj[rg + off + j], x, acc_g);
                        acc_c = fma(joint_proj[rc + off + j], x, acc_c);
                        acc_m = fma(joint_proj[rm + off + j], x, acc_m);
                    }
                }

                const float gate   = dspark_mtl_sigmoid(acc_g);
                const float cand   = tanh(acc_c);
                const float prev_s = tg_state[r];
                tg_next_state[r] = cand + gate * (prev_s - cand);
                tg_markov[r]     = tanh(acc_m);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = tid; r < args.rank; r += TG_THREADS) {
                tg_state[r] = tg_next_state[r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const ulong base_step_off = blk_base_off + (ulong)step * (ulong)args.n_vocab;

        float   local_max = -FLT_MAX;
        int32_t local_idx = -1;
        float   local_sum = 0.0f;

        for (uint v = tid; v < args.n_vocab; v += TG_THREADS) {
            const ulong w2_off = (ulong)v * (ulong)args.rank;
            float dot = has_w2_b ? w2_b[v] : 0.0f;
            for (uint r = 0u; r < args.rank; ++r) {
                dot = fma(w2[w2_off + r], tg_markov[r], dot);
            }
            float logit = base_logits[base_step_off + v] + dot;
            if (args.softcap > 0.0f) {
                logit = args.softcap * tanh(logit * inv_softcap);
            }
            if (local_idx < 0) {
                local_max = logit;
                local_idx = (int32_t)v;
                local_sum = 1.0f;
            } else if (logit > local_max || (logit == local_max && (int32_t)v < local_idx)) {
                local_sum = local_sum * exp(local_max - logit) + 1.0f;
                local_max = logit;
                local_idx = (int32_t)v;
            } else {
                local_sum += exp(logit - local_max);
            }
        }

        // SIMD-group reduction using simd_shuffle_xor with exact non-overlapping folding.
        for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
            const float   o_max = simd_shuffle_xor(local_max, offset);
            const int32_t o_idx = simd_shuffle_xor(local_idx, offset);
            const float   o_sum = simd_shuffle_xor(local_sum, offset);
            if ((lane & (uint)offset) == 0u) {
                dspark_mtl_combine(local_max, local_idx, local_sum, o_max, o_idx, o_sum);
            }
        }

        if (lane == 0u) {
            tg_max[sgid] = local_max;
            tg_idx[sgid] = local_idx;
            tg_sum[sgid] = local_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float   best_max = -FLT_MAX;
            int32_t best_idx = -1;
            float   tot_sum  = 0.0f;
            for (uint s = 0u; s < N_SG; ++s) {
                dspark_mtl_combine(best_max, best_idx, tot_sum, tg_max[s], tg_idx[s], tg_sum[s]);
            }

            const float max_prob = (tot_sum > 0.0f) ? (1.0f / tot_sum) : 0.0f;
            float conf = max_prob;
            if (has_conf) {
                const ulong ci_off = blk_hidden_off + (ulong)step * (ulong)args.n_embd;
                float cacc = has_conf_proj_b ? conf_proj_b[0] : 0.0f;
                for (uint j = 0u; j < args.n_embd; ++j) {
                    cacc = fma(conf_proj[j], conf_inp[ci_off + j], cacc);
                }
                for (uint j = 0u; j < args.rank; ++j) {
                    cacc = fma(conf_proj[args.n_embd + j], tg_markov[j], cacc);
                }
                conf = dspark_mtl_sigmoid(cacc);
            }

            if (best_idx < 0 || (args.p_min > 0.0f && conf < args.p_min)) {
                tg_stop = 1;
            } else {
                const int32_t tok = has_d2t ? d2t[best_idx] : best_idx;
                out_tokens[blk_out_off + step] = tok;
                out_probs[blk_out_off + step]  = max_prob;
                out_confs[blk_out_off + step]  = conf;
                tg_prev = tok;
                out_n_steps[blk] = (int32_t)(step + 1u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
