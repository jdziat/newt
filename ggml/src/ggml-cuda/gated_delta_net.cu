#include "gated_delta_net.cuh"
#include "gated-delta-net-mma.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "ggml-cuda/common-fastdiv.cuh"
#include "ggml-cuda/convert.cuh"

#include <cstdint>
#include <cstdlib>
#include <cstring>

constexpr int gdn_cols_per_warp = 4;

static inline int gdn_statequant_env_mode() {
    const char * v = std::getenv("LLAMA_STATEQUANT");
    if (!v || v[0] == '\0') return 0;
    if (std::strcmp(v, "damp_int8") == 0 || std::strcmp(v, "damp") == 0 ||
        std::strcmp(v, "int8") == 0 || std::strcmp(v, "1") == 0) {
        return 1;
    }
    if (std::strcmp(v, "leap_int4") == 0 || std::strcmp(v, "leap") == 0 ||
        std::strcmp(v, "int4") == 0 || std::strcmp(v, "2") == 0) {
        return 2;
    }
    return 0;
}

template <int width>
static __device__ __forceinline__ float gdn_warp_reduce_max(float x) {
#pragma unroll
    for (int offset = width / 2; offset > 0; offset >>= 1) {
        x = fmaxf(x, ggml_cuda_shfl_xor(x, offset, width));
    }
    return x;
}

// replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
struct gdn_replay_args {
    const float *   pk;    // [S_v, H_k, n_pend, n_seqs]
    const float *   pv;    // [S_v, H, n_pend, n_seqs]
    const float *   pgb;   // [g0, H, 2*n_pend, n_seqs], gates then betas
    const int32_t * n_rep; // [n_seqs]
    int64_t         sk1, sk2, sk3; // head, token and seq strides in floats
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int             n_pend;
    bool            keep;  // write the state after the replay, not the final one
    int             n_rep_idx;
    uint8_t         rep_idx[48];

    // optional: store the k, v, g, beta inputs of the new tokens (fused cpys)
    float *         st[4];
    int64_t         st2[4]; // token stride in floats
    int64_t         st3[4]; // seq stride in floats

    // prologue: see ggml_cuda_gated_delta_net_prologue
    float           eps;
    float           qk_scale;
    const float *   dt;
    const float *   a;
};

// the scale of rms_norm_f32<float, 32, 1, true> for a row of 128 values, with the same order of the sums
static __device__ __forceinline__ float gdn_rms_norm_scale(const float * row, const int lane, const float eps) {
    const float4 x = ((const float4 *) row)[lane % 32];
    float tmp = 0.0f;
    tmp += x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
    tmp = warp_reduce_sum<32>(tmp);
    return rsqrtf(tmp / 128 + eps);
}

// T: type of q, k and v
// prologue: q and k are the raw rows, beta the logits and g the alpha of the gate (see ggml_cuda_gated_delta_net_prologue)
// sq_mode: 0 = FP32 (off), 1 = fused in-register DAMP INT8, 2 = fused in-register LeapQuant INT4
template <typename T, int S_v, bool KDA, bool keep_rs_t, bool replay = false, int cols_per_warp = gdn_cols_per_warp, bool prologue = false, int sq_mode = 0>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const T *     q,
                                     const T *     k,
                                     const T *     v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     const gdn_replay_args rep) {
    static_assert(!prologue || (!KDA && !keep_rs_t && S_v == 128 && std::is_same_v<T, float>), "the prologue is for F32, S_v 128 without KDA");
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    // Fused in-register StateQuant input quantization (0 extra kernel launches, 0 pool allocs, 0 extra HBM traffic)
    if constexpr (sq_mode == 1) {
        float amax_in = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            amax_in = fmaxf(amax_in, fabsf(s_shard[r]));
        }
        amax_in = gdn_warp_reduce_max<lanes_per_col>(amax_in);
        const float sc_in  = __half2float(__float2half_rn(amax_in * (1.0f / 127.0f)));
        const float inv_in = (sc_in > 0.0f) ? (1.0f / sc_in) : 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int qi = __float2int_rn(fminf(fmaxf(s_shard[r] * inv_in, -127.0f), 127.0f));
            s_shard[r]   = static_cast<float>(qi) * sc_in;
        }
    } else if constexpr (sq_mode == 2) {
        constexpr int elems_per_group = 32;
        constexpr int r_per_group     = elems_per_group / lanes_per_col;
        static_assert(rows_per_lane % r_per_group == 0, "rows_per_lane must divide cleanly into group-32 blocks");
        constexpr int n_groups        = rows_per_lane / r_per_group;
#pragma unroll
        for (int g = 0; g < n_groups; ++g) {
            float amax_g = 0.0f;
#pragma unroll
            for (int rg = 0; rg < r_per_group; ++rg) {
                amax_g = fmaxf(amax_g, fabsf(s_shard[g * r_per_group + rg]));
            }
            amax_g = gdn_warp_reduce_max<lanes_per_col>(amax_g);
            const float sc_g  = __half2float(__float2half_rn(amax_g * (1.0f / 7.0f)));
            const float inv_g = (sc_g > 0.0f) ? (1.0f / sc_g) : 0.0f;
#pragma unroll
            for (int rg = 0; rg < r_per_group; ++rg) {
                const int idx = g * r_per_group + rg;
                const int qi  = __float2int_rn(fminf(fmaxf(s_shard[idx] * inv_g, -7.0f), 7.0f));
                s_shard[idx]  = static_cast<float>(qi) * sc_g;
            }
        }
    }

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const int     pt       = (rep.n_rep_idx > 0 && t < rep.n_rep_idx) ? (int) rep.rep_idx[t] : t;
            const float * k_t      = pk + pt * rep.sk2;
            const float   v_col    = pv[pt * rep.sv2 + col];
            const float * g_t      = pgb + pt * rep.sg2;
            const float   beta_val = pgb[(rep.n_pend + pt) * rep.sg2];

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = k_t[r * lanes_per_col + lane_in_col];
            }

            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(KDA ? g_t[r * lanes_per_col + lane_in_col] : g_t[0]);
            }

            // same update as below, without the attention output
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += (KDA ? g_reg[r] : 1.0f) * s_shard[r] * k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
            const float delta_col = (v_col - (KDA ? 1.0f : g_reg[0]) * kv_col) * beta_val;

#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r] = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
            }
        }

        if (rep.keep) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                state[col * S_v + r * lanes_per_col + lane_in_col] = s_shard[r];
            }
        }
    }

    for (int t = 0; t < n_tokens; t++) {
        const T * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const T * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const T * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = ggml_cuda_cast<float>(k_t[i]);
            q_reg[r] = ggml_cuda_cast<float>(q_t[i]);
        }

        [[maybe_unused]] float g_log = 0.0f;
        if constexpr (!KDA) {
            g_log = *g_t;
        }

        if constexpr (prologue) {
            // each step rounds as the op it stands for
            const float scale_k = gdn_rms_norm_scale(k_t, lane, rep.eps);
            const float scale_q = gdn_rms_norm_scale(q_t, lane, rep.eps);
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r]  = scale_k * k_reg[r];
                k_reg[r] *= rep.qk_scale;
                q_reg[r]  = scale_q * q_reg[r];
                q_reg[r] *= rep.qk_scale;
            }

            beta_val = 1.0f / (1.0f + expf(-beta_val));

            const float alpha = g_log + rep.dt[h_idx];
            g_log = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * rep.a[h_idx];
        }

        if constexpr (replay && !KDA) {
            if (rep.st[0] != nullptr) {
                // keep the inputs of this token pending: one CTA per k head writes k, each column its v
                const bool first = blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0;
                if (first && h_idx < neqk1_magic.z) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        dk[r * lanes_per_col + lane_in_col] = k_reg[r];
                    }
                }
                if (lane_in_col == 0) {
                    rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = ggml_cuda_cast<float>(v_t[col]);
                }
                if (first && lane_in_col == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_log;
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        if constexpr (!KDA) {
            const float g_val = expf(g_log);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (ggml_cuda_cast<float>(v_t[col]) - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // same arithmetic as the replay loop, so that a replayed state matches bit for bit
            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(g_t[r * lanes_per_col + lane_in_col]);
            }

            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += g_reg[r] * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (ggml_cuda_cast<float>(v_t[col]) - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
        if constexpr (sq_mode == 1) {
            float amax_out = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                amax_out = fmaxf(amax_out, fabsf(s_shard[r]));
            }
            amax_out = gdn_warp_reduce_max<lanes_per_col>(amax_out);
            const float sc_out  = __half2float(__float2half_rn(amax_out * (1.0f / 127.0f)));
            const float inv_out = (sc_out > 0.0f) ? (1.0f / sc_out) : 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int qo = __float2int_rn(fminf(fmaxf(s_shard[r] * inv_out, -127.0f), 127.0f));
                s_shard[r]   = static_cast<float>(qo) * sc_out;
            }
        }
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * lanes_per_col + lane_in_col;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

// Coalesced float4 full-warp double-buffered decode kernel for S_v == 128, n_tokens == 1, !KDA, !keep_rs_t, !replay.
// Each warp (32 lanes) processes COLS_PER_WARP = 4 state columns one at a time, with 1 lane = 1 float4 (4 elems),
// turning 32 scalar 32-bit strided loads/stores per lane into 100% coalesced 512-byte warp transactions (LDG.E.128 / STG.E.128),
// halving register pressure (~30 regs vs ~80 regs) for full SM occupancy, and eliminating duplicate prologue Q/K loads.
// When streaming == true (state > 16 MB, e.g. batched B=16..128 decode), uses __ldcs/__stcs to saturate GDDR7 without
// thrashing L1 or evicting model weights from L2 cache.
// PDL-SAFE: ggml_cuda_pdl_sync() executes as the very first statement before ANY global read (beta, g, q, k, v, dt, a, state).
template <typename T, bool prologue, bool streaming>
__global__ void __launch_bounds__(128, 4)
gated_delta_net_decode_f4_cuda(
        const T * __restrict__     q,
        const T * __restrict__     k,
        const T * __restrict__     v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        const float *              curr_state,
        float * __restrict__       dst,
        float *                    state,
        int64_t                    H,
        int64_t                    sq1,
        int64_t                    sq3,
        int64_t                    sv1,
        int64_t                    sv3,
        int64_t                    sb1,
        int64_t                    sb3,
        const uint3                neqk1_magic,
        const uint3                rq3_magic,
        float                      scale,
        const gdn_replay_args      rep) {
    static_assert(!prologue || std::is_same_v<T, float>, "prologue requires F32 q/k/v");
    ggml_cuda_pdl_sync();

    constexpr int S_v           = 128;
    constexpr int COLS_PER_WARP = 4;

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      lane     = threadIdx.x; // 0..31
    const int      col0     = (blockIdx.z * blockDim.y + threadIdx.y) * COLS_PER_WARP;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const T * q_t = q + iq3 * sq3 + iq1 * sq1;
    const T * k_t = k + iq3 * sq3 + iq1 * sq1;
    const T * v_t = v + sequence * sv3 + h_idx * sv1;

    const int64_t gb_offset = sequence * sb3 + h_idx * sb1;
    float beta_val = beta[gb_offset];
    float g_log    = g[gb_offset];

    float4 k4, q4;
    if constexpr (std::is_same_v<T, float>) {
        if constexpr (prologue) {
            k4 = ((const float4 *) k_t)[lane];
            q4 = ((const float4 *) q_t)[lane];
        } else if ((((uintptr_t) k_t | (uintptr_t) q_t) & 15) == 0) {
            k4 = ((const float4 *) k_t)[lane];
            q4 = ((const float4 *) q_t)[lane];
        } else {
            const int i = lane * 4;
            k4 = make_float4(k_t[i], k_t[i + 1], k_t[i + 2], k_t[i + 3]);
            q4 = make_float4(q_t[i], q_t[i + 1], q_t[i + 2], q_t[i + 3]);
        }
    } else {
        const int i = lane * 4;
        k4 = make_float4(ggml_cuda_cast<float>(k_t[i]),     ggml_cuda_cast<float>(k_t[i + 1]),
                         ggml_cuda_cast<float>(k_t[i + 2]), ggml_cuda_cast<float>(k_t[i + 3]));
        q4 = make_float4(ggml_cuda_cast<float>(q_t[i]),     ggml_cuda_cast<float>(q_t[i + 1]),
                         ggml_cuda_cast<float>(q_t[i + 2]), ggml_cuda_cast<float>(q_t[i + 3]));
    }

    if constexpr (prologue) {
        const float k_ss    = warp_reduce_sum<32>(k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w);
        const float q_ss    = warp_reduce_sum<32>(q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w);
        const float scale_k = rsqrtf(k_ss / 128 + rep.eps);
        const float scale_q = rsqrtf(q_ss / 128 + rep.eps);
        k4.x = (scale_k * k4.x) * rep.qk_scale;
        k4.y = (scale_k * k4.y) * rep.qk_scale;
        k4.z = (scale_k * k4.z) * rep.qk_scale;
        k4.w = (scale_k * k4.w) * rep.qk_scale;
        q4.x = (scale_q * q4.x) * rep.qk_scale;
        q4.y = (scale_q * q4.y) * rep.qk_scale;
        q4.z = (scale_q * q4.z) * rep.qk_scale;
        q4.w = (scale_q * q4.w) * rep.qk_scale;

        beta_val = 1.0f / (1.0f + expf(-beta_val));
        const float alpha = g_log + rep.dt[h_idx];
        g_log = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * rep.a[h_idx];
    }

    const float g_val = expf(g_log);

    float v_vals[COLS_PER_WARP];
#pragma unroll
    for (int c = 0; c < COLS_PER_WARP; ++c) {
        v_vals[c] = ggml_cuda_cast<float>(v_t[col0 + c]);
    }

    const int64_t state_off = (sequence * H + h_idx) * S_v * S_v + (int64_t) col0 * S_v;
    const float4 * s_in4    = (const float4 *) (curr_state + state_off);
    float4       * s_out4   = (      float4 *) (state      + state_off);
    float        * attn_out = dst + (sequence * H + h_idx) * S_v + col0;

    auto load_s4 = [&](int c) -> float4 {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if constexpr (streaming) {
            return __ldcs(s_in4 + c * 32 + lane);
        }
#endif
        return s_in4[c * 32 + lane];
    };
    auto store_s4 = [&](int c, float4 val) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if constexpr (streaming) {
            __stcs(s_out4 + c * 32 + lane, val);
            return;
        }
#endif
        s_out4[c * 32 + lane] = val;
    };

    float4 s_cur = load_s4(0);
#pragma unroll
    for (int c = 0; c < COLS_PER_WARP; ++c) {
        float4 s_nxt;
        if (c + 1 < COLS_PER_WARP) {
            s_nxt = load_s4(c + 1);
        }

        const float kv_part = s_cur.x * k4.x + s_cur.y * k4.y + s_cur.z * k4.z + s_cur.w * k4.w;
        const float kv_col  = warp_reduce_sum<32>(kv_part);
        const float delta   = (v_vals[c] - g_val * kv_col) * beta_val;

        s_cur.x = g_val * s_cur.x + k4.x * delta;
        s_cur.y = g_val * s_cur.y + k4.y * delta;
        s_cur.z = g_val * s_cur.z + k4.z * delta;
        s_cur.w = g_val * s_cur.w + k4.w * delta;

        const float attn_part = s_cur.x * q4.x + s_cur.y * q4.y + s_cur.z * q4.z + s_cur.w * q4.w;
        const float attn_col  = warp_reduce_sum<32, true>(attn_part);

        store_s4(c, s_cur);
        if (lane == 0) {
            attn_out[c] = attn_col * scale;
        }
        if (c + 1 < COLS_PER_WARP) {
            s_cur = s_nxt;
        }
    }
}

// Store new-token (k, v, g, beta) into pending replay cache buffers when running chunkwise Tensor-Core MMA.
// Grid: (n_tokens, H, n_seqs) so n_tokens > 65535 never overflows gridDim.y.
template <typename T>
__global__ void gdn_store_pending_cuda(
        const T * __restrict__     k,
        const T * __restrict__     v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        int64_t                    H_k,
        int64_t                    sq1,
        int64_t                    sq2,
        int64_t                    sq3,
        int64_t                    sv1,
        int64_t                    sv2,
        int64_t                    sv3,
        int64_t                    sb1,
        int64_t                    sb2,
        int64_t                    sb3,
        const uint3                rq3_magic,
        const gdn_replay_args      rep) {
    const int i   = threadIdx.x; // 0..127
    const int t   = blockIdx.x;
    const int h   = blockIdx.y;
    const int seq = blockIdx.z;

    if (h < H_k) {
        const uint32_t iq3 = fastdiv((uint32_t) seq, rq3_magic);
        const T * k_t = k + (int64_t) iq3 * sq3 + (int64_t) t * sq2 + (int64_t) h * sq1;
        rep.st[0][seq * rep.st3[0] + t * rep.st2[0] + (int64_t) h * 128 + i] = ggml_cuda_cast<float>(k_t[i]);
    }
    const T * v_t = v + (int64_t) seq * sv3 + (int64_t) t * sv2 + (int64_t) h * sv1;
    rep.st[1][seq * rep.st3[1] + t * rep.st2[1] + (int64_t) h * 128 + i] = ggml_cuda_cast<float>(v_t[i]);
    if (i == 0) {
        const int64_t gb_offset = (int64_t) seq * sb3 + (int64_t) t * sb2 + (int64_t) h * sb1;
        rep.st[2][seq * rep.st3[2] + t * rep.st2[2] + h] = g[gb_offset];
        rep.st[3][seq * rep.st3[3] + t * rep.st2[3] + h] = beta[gb_offset];
    }
}

extern bool ggml_cuda_gdn_replay_mma_launch(
        int device,
        const float * pk, const float * pv, const float * pgb, const int32_t * n_rep,
        const float * state_in, float * state_out,
        int64_t H, int64_t H_k, int64_t n_seqs,
        int64_t sk1, int64_t sk2, int64_t sk3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sg1, int64_t sg2, int64_t sg3,
        int n_pend, cudaStream_t stream);

template <typename T, bool KDA, bool keep_rs_t, bool replay = false>
static void launch_gated_delta_net(
        const T *     q_d, const T *     k_d, const T *     v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const gdn_replay_args & rep, cudaStream_t stream, bool prologue = false) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int cols_per_warp = gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    // Fast coalesced float4 full-warp decode kernel for S_v=128, n_tokens=1, !KDA, !keep_rs_t, !replay.
    if constexpr (!KDA && !keep_rs_t && !replay) {
        static const bool no_decode_f4 = std::getenv("GGML_GDN_NO_DECODE_F4") != nullptr;
        const int sq_mode = (n_tokens == 1 && n_seqs == 1 && std::is_same_v<T, float>) ? gdn_statequant_env_mode() : 0;
        const bool aligned_state = ((((uintptr_t) s_d | (uintptr_t) state_d) & 15) == 0);
        const bool aligned_pro_qk = !prologue || ((((uintptr_t) q_d | (uintptr_t) k_d) & 15) == 0 && (sq1 % 4 == 0) && (sq3 % 4 == 0));
        if (!no_decode_f4 && S_v == 128 && n_tokens == 1 && warp_size == 32 && sq_mode == 0 && aligned_state && aligned_pro_qk) {
            // Stream state (__ldcs/__stcs) when working set > 16 MB (e.g. batched B=16..128) so state does not thrash L1/L2.
            const bool use_streaming = (H * n_seqs > 256);
            if constexpr (std::is_same_v<T, float>) {
                if (prologue) {
                    if (use_streaming) {
                        ggml_cuda_kernel_launch(gated_delta_net_decode_f4_cuda<float, true, true>, launch_params,
                            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                            sq1, sq3, sv1, sv3, sb1, sb3, neqk1_magic, rq3_magic, scale, rep);
                    } else {
                        ggml_cuda_kernel_launch(gated_delta_net_decode_f4_cuda<float, true, false>, launch_params,
                            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                            sq1, sq3, sv1, sv3, sb1, sb3, neqk1_magic, rq3_magic, scale, rep);
                    }
                    return;
                }
            }
            GGML_ASSERT(!prologue);
            if (use_streaming) {
                ggml_cuda_kernel_launch(gated_delta_net_decode_f4_cuda<T, false, true>, launch_params,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                    sq1, sq3, sv1, sv3, sb1, sb3, neqk1_magic, rq3_magic, scale, rep);
            } else {
                ggml_cuda_kernel_launch(gated_delta_net_decode_f4_cuda<T, false, false>, launch_params,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                    sq1, sq3, sv1, sv3, sb1, sb3, neqk1_magic, rq3_magic, scale, rep);
            }
            return;
        }
    }
    if constexpr (!KDA && !keep_rs_t && std::is_same_v<T, float>) {
        if (prologue) {
            GGML_ASSERT(S_v == 128);
            const int sq_mode = (!replay && n_tokens == 1 && n_seqs == 1) ? gdn_statequant_env_mode() : 0;
            if (sq_mode == 1) {
                ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, false, false, replay, gdn_cols_per_warp, true, 1>, launch_params,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                    n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
                return;
            }
            if (sq_mode == 2) {
                ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, false, false, replay, gdn_cols_per_warp, true, 2>, launch_params,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                    n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
                return;
            }
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, false, false, replay, gdn_cols_per_warp, true, 0>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            return;
        }
        if constexpr (!replay) {
            if (n_tokens == 1 && n_seqs == 1 && (S_v == 64 || S_v == 128)) {
                const int sq_mode = gdn_statequant_env_mode();
                if (sq_mode == 1) {
                    if (S_v == 64) {
                        ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 64, false, false, false, gdn_cols_per_warp, false, 1>, launch_params,
                            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                            n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
                    } else {
                        ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, false, false, false, gdn_cols_per_warp, false, 1>, launch_params,
                            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                            n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
                    }
                    return;
                }
                if (sq_mode == 2) {
                    if (S_v == 64) {
                        ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 64, false, false, false, gdn_cols_per_warp, false, 2>, launch_params,
                            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                            n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
                    } else {
                        ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, false, false, false, gdn_cols_per_warp, false, 2>, launch_params,
                            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                            n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
                    }
                    return;
                }
            }
        }
    }
    GGML_ASSERT(!prologue);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 16, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 32, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 64, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

template <typename T>
static ggml_cuda_gdn_mma_args<T> ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const T *) q->data,
        (const T *) k->data,
        (const T *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const float *) state->data,
        (float *) dst->data,
        nullptr,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(T)),
        (int64_t) (q->nb[2] / sizeof(T)),
        (int64_t) (q->nb[3] / sizeof(T)),
        (int64_t) (v->nb[1] / sizeof(T)),
        (int64_t) (v->nb[2] / sizeof(T)),
        (int64_t) (v->nb[3] / sizeof(T)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) S_v),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && S_v == 128 && q->ne[0] == 128,
    };
}

struct gdn_tree_args {
    int8_t  parents[GGML_TREE_MAX_NODES];
    int32_t n_tree;
};

// Exact TreeWY / Low-Rank Affine Residual Gated DeltaNet for S_v = 128, scalar gate, N <= 128.
// Reads committed root state S_0 ONCE into registers (optionally replaying accepted pending tokens
// in-place first) and accumulates per-node pseudo-values vtilde[u] in warp-private shared memory
// with zero CTA barriers inside the tree loop.
template <typename T, int S_v, bool replay, int num_warps>
__global__ void __launch_bounds__(ggml_cuda_get_physical_warp_size() * num_warps, 2)
gated_delta_net_treewy_cuda(const T *             q,
                            const T *             k,
                            const T *             v,
                            const float *         g,
                            const float *         beta,
                            const float *         curr_state,
                            float *               dst,
                            float *               state,
                            int64_t               H,
                            int64_t               n_tokens,
                            int64_t               sq1,
                            int64_t               sq2,
                            int64_t               sq3,
                            int64_t               sv1,
                            int64_t               sv2,
                            int64_t               sv3,
                            int64_t               sb1,
                            int64_t               sb2,
                            int64_t               sb3,
                            const uint3           neqk1_magic,
                            const uint3           rq3_magic,
                            float                 scale,
                            const gdn_replay_args rep,
                            const gdn_tree_args   tree) {
    constexpr int warp_size     = ggml_cuda_get_physical_warp_size();
    constexpr int cols_per_warp = gdn_cols_per_warp;
    constexpr int rows_per_lane = S_v / warp_size;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      lane     = threadIdx.x;
    const int      warp     = threadIdx.y;
    const int      col0     = (blockIdx.z * num_warps + warp) * cols_per_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const int64_t state_in_offset  = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset = (sequence * H + h_idx) * S_v * S_v;
    curr_state += state_in_offset;
    state      += state_out_offset;
    float * attn_data = dst + (sequence * n_tokens * H + h_idx) * S_v;

    float s_shard[cols_per_warp][rows_per_lane];
    ggml_cuda_pdl_sync();
#pragma unroll
    for (int c = 0; c < cols_per_warp; ++c) {
        const float * s_col = curr_state + (col0 + c) * S_v;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            s_shard[c][r] = s_col[r * warp_size + lane];
        }
    }

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; ++t) {
            const int     pt       = (rep.n_rep_idx > 0 && t < rep.n_rep_idx) ? (int) rep.rep_idx[t] : t;
            const float * k_t      = pk + pt * rep.sk2;
            const float * v_t      = pv + pt * rep.sv2;
            const float   g_val    = expf(pgb[pt * rep.sg2]);
            const float   beta_val = pgb[(rep.n_pend + pt) * rep.sg2];

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                k_reg[r] = k_t[r * warp_size + lane];
            }

#pragma unroll
            for (int c = 0; c < cols_per_warp; ++c) {
                float kv_part = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; ++r) {
                    kv_part += s_shard[c][r] * k_reg[r];
                }
                const float kv_col    = warp_reduce_sum<warp_size>(kv_part);
                const float delta_col = (v_t[col0 + c] - g_val * kv_col) * beta_val;
#pragma unroll
                for (int r = 0; r < rows_per_lane; ++r) {
                    s_shard[c][r] = g_val * s_shard[c][r] + k_reg[r] * delta_col;
                }
            }
        }
    }

    // Preserve the post-replay committed root state S_0 in the state output buffer.
#pragma unroll
    for (int c = 0; c < cols_per_warp; ++c) {
        float * s_dst = state + (col0 + c) * S_v;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            s_dst[r * warp_size + lane] = s_shard[c][r];
        }
    }

    // Lane 0 of each warp exclusively reads & writes its own slice: zero barriers needed.
    __shared__ float sh_vtilde[num_warps][GGML_TREE_MAX_NODES][cols_per_warp];
    __shared__ float sh_log_g [num_warps][GGML_TREE_MAX_NODES];

    for (int u = 0; u < tree.n_tree; ++u) {
        const int par = (int) tree.parents[u];

        const T * q_u = q + iq3 * sq3 + u * sq2 + iq1 * sq1;
        const T * k_u = k + iq3 * sq3 + u * sq2 + iq1 * sq1;
        const T * v_u = v + sequence * sv3 + u * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + u * sb2 + h_idx * sb1;
        const float   g_u       = g[gb_offset];
        const float   beta_u    = beta[gb_offset];

        float q_reg[rows_per_lane];
        float k_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            const int i = r * warp_size + lane;
            q_reg[r] = ggml_cuda_cast<float>(q_u[i]);
            k_reg[r] = ggml_cuda_cast<float>(k_u[i]);
        }

        float lg_u    = 0.0f;
        float gamma_u = 1.0f;
        if (lane == 0) {
            lg_u    = (par < 0 ? 0.0f : sh_log_g[warp][par]) + g_u;
            gamma_u = expf(lg_u);
        }

        float proj[cols_per_warp];
        float out_acc[cols_per_warp];
#pragma unroll
        for (int c = 0; c < cols_per_warp; ++c) {
            float pk_part = 0.0f;
            float pq_part = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                pk_part += s_shard[c][r] * k_reg[r];
                pq_part += s_shard[c][r] * q_reg[r];
            }
            const float pk_sum = warp_reduce_sum<warp_size, true>(pk_part);
            const float pq_sum = warp_reduce_sum<warp_size, true>(pq_part);
            if (lane == 0) {
                proj[c]    = gamma_u * pk_sum;
                out_acc[c] = gamma_u * pq_sum;
            }
        }

        // Walk strict ancestors a = par -> ... -> root (uniform across the warp)
        for (int a = par; a >= 0; a = (int) tree.parents[a]) {
            const T * k_a = k + iq3 * sq3 + a * sq2 + iq1 * sq1;
            float dkk_part = 0.0f;
            float dkq_part = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                const float ka_val = ggml_cuda_cast<float>(k_a[r * warp_size + lane]);
                dkk_part += ka_val * k_reg[r];
                dkq_part += ka_val * q_reg[r];
            }
            const float dkk = warp_reduce_sum<warp_size, true>(dkk_part);
            const float dkq = warp_reduce_sum<warp_size, true>(dkq_part);
            if (lane == 0) {
                const float decay = expf(lg_u - sh_log_g[warp][a]);
                const float w_kk  = decay * dkk;
                const float w_kq  = decay * dkq;
#pragma unroll
                for (int c = 0; c < cols_per_warp; ++c) {
                    const float vt = sh_vtilde[warp][a][c];
                    proj[c]    += w_kk * vt;
                    out_acc[c] += w_kq * vt;
                }
            }
        }

        float self_part = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            self_part += k_reg[r] * q_reg[r];
        }
        const float dot_self = warp_reduce_sum<warp_size, true>(self_part);

        if (lane == 0) {
            sh_log_g[warp][u] = lg_u;
#pragma unroll
            for (int c = 0; c < cols_per_warp; ++c) {
                const float vc   = ggml_cuda_cast<float>(v_u[col0 + c]);
                const float vt_u = (vc - proj[c]) * beta_u;
                sh_vtilde[warp][u][c] = vt_u;
                attn_data[col0 + c]   = (out_acc[c] + dot_self * vt_u) * scale;
            }
        }

        attn_data += S_v * H;
    }
}

template <typename T, bool replay>
static void launch_gated_delta_net_treewy(
        const T * q_d, const T * k_d, const T * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v, int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, const gdn_replay_args & rep, const gdn_tree_args & tree,
        cudaStream_t stream) {
    GGML_ASSERT(S_v == 128);
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    if (warp_size == 64) {
        constexpr int num_warps = 4;
        const dim3 grid_dims(H, n_seqs, S_v / (gdn_cols_per_warp * num_warps));
        const dim3 block_dims(64, num_warps, 1);
        const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, stream);
        ggml_cuda_kernel_launch(gated_delta_net_treewy_cuda<T, 128, replay, num_warps>, launch_params,
            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens,
            sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep, tree);
    } else {
        constexpr int num_warps = 8;
        const dim3 grid_dims(H, n_seqs, S_v / (gdn_cols_per_warp * num_warps));
        const dim3 block_dims(32, num_warps, 1);
        const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, stream);
        ggml_cuda_kernel_launch(gated_delta_net_treewy_cuda<T, 128, replay, num_warps>, launch_params,
            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens,
            sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep, tree);
    }
}

bool ggml_cuda_gated_delta_net_prologue_supported(int device, const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache & cache) {
    const ggml_tensor * v = dst->src[2];
    if ((ggml_get_op_params_i32(dst, 3) & 0xffff) != 0) {
        return false;
    }
    if (v->ne[0] != 128 || dst->src[3]->ne[0] != 1 || ggml_get_op_params_i32(dst, 0) > 1 || dst->src[0]->type != GGML_TYPE_F32) {
        return false;
    }
    if (dst->src[6] != nullptr) {
        // When chunkwise Tensor-Core MMA is supported (e.g. FastApply n_draft=16..128), skip the serial
        // prologue fusion so ggml_cuda_op_gated_delta_net_t dispatches chunkwise MMA replay + verify.
        ggml_cuda_gdn_mma_args<float> args = ggml_cuda_gdn_mma_args_from_tensor<float>(dst);
        args.state_out = cache.data;
        if (ggml_cuda_gdn_mma_supported(device, args)) {
            return false;
        }
        // replay: with the stores the kernel runs all the tokens of the ubatch
        return cache.in_dst[0] != nullptr;
    }
    ggml_cuda_gdn_mma_args<float> args = ggml_cuda_gdn_mma_args_from_tensor<float>(dst);
    args.state_out = cache.data;
    return !ggml_cuda_gdn_mma_supported(device, args);
}

template <typename T>
static void ggml_cuda_op_gated_delta_net_t(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_cuda_gated_delta_net_prologue * pro) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;

    const T *     q_d = (const T *) src_q->data;
    const T *     k_d = (const T *) src_k->data;
    const T *     v_d = (const T *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;
    if constexpr (std::is_same_v<T, float>) {
        // with a prologue the kernel reads what the q, k, g and beta nodes read
        if (pro) {
            q_d = pro->q;
            k_d = pro->k;
            g_d = pro->alpha;
            b_d = pro->beta;
        }
    } else {
        GGML_ASSERT(pro == nullptr);
    }

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in elements (beta strides used for both g and beta offset computation)
    const int64_t sq1 = pro ? pro->sq1 : nbq1 / sizeof(T);
    const int64_t sq2 = pro ? pro->sq2 : nbq2 / sizeof(T);
    const int64_t sq3 = pro ? pro->sq3 : nbq3 / sizeof(T);
    const int64_t sv1 = nbv1 / sizeof(T);
    const int64_t sv2 = nbv2 / sizeof(T);
    const int64_t sv3 = nbv3 / sizeof(T);
    const int64_t sb1 = pro ? pro->sb1 : nbb1 / sizeof(float);
    const int64_t sb2 = pro ? pro->sb2 : nbb2 / sizeof(float);
    const int64_t sb3 = pro ? pro->sb3 : nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;
    const int32_t tree_meta = ggml_get_op_params_i32(dst, 3);
    const int32_t n_tree    = tree_meta & 0xff;
    const int32_t n_rep_idx = (tree_meta >> 8) & 0xff;
    const int32_t rep_str   = (tree_meta >> 16) & 0xf;
    const int32_t eff_str   = (rep_str > 1) ? rep_str : 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    const ggml_tensor * src_pend  = dst->src[6];

    gdn_replay_args rep = {};
    if (src_pend) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];

        GGML_ASSERT(K == 1);
        rep.pk        = (const float *) src_pend->data;
        rep.pv        = (const float *) src_pv->data;
        rep.pgb       = (const float *) src_pgb->data;
        rep.n_rep     = (const int32_t *) dst->src[9]->data;
        rep.sk1       = src_pend->nb[1] / sizeof(float);
        rep.sk2       = src_pend->nb[2] / sizeof(float);
        rep.sk3       = src_pend->nb[3] / sizeof(float);
        rep.sv1       = src_pv->nb[1] / sizeof(float);
        rep.sv2       = src_pv->nb[2] / sizeof(float);
        rep.sv3       = src_pv->nb[3] / sizeof(float);
        rep.sg1       = src_pgb->nb[1] / sizeof(float);
        rep.sg2       = src_pgb->nb[2] / sizeof(float);
        rep.sg3       = src_pgb->nb[3] / sizeof(float);
        rep.n_pend    = ggml_get_op_params_i32(dst, 1);
        rep.keep      = ggml_get_op_params_i32(dst, 2) != 0;
        rep.n_rep_idx = n_rep_idx * eff_str;
        if (n_rep_idx > 0) {
            GGML_ASSERT(n_rep_idx <= 16 && rep.n_rep_idx <= 48);
            const uint8_t * raw_idx = ((const uint8_t *) dst->op_params) + GGML_GDN_REP_PARAMS_OFFSET;
            for (int r = 0; r < n_rep_idx; ++r) {
                for (int st = 0; st < eff_str; ++st) {
                    const uint32_t idx = (uint32_t) raw_idx[r] * (uint32_t) eff_str + (uint32_t) st;
                    GGML_ASSERT(idx <= 255u);
                    rep.rep_idx[r * eff_str + st] = (uint8_t) idx;
                }
            }
        }
        if (cache != nullptr) {
            for (int i = 0; i < 4; ++i) {
                rep.st[i]  = cache->in_dst[i];
                rep.st2[i] = cache->in_nb2[i];
                rep.st3[i] = cache->in_nb3[i];
            }
        }
    }

    if (n_tree > 0 && n_tree == n_tokens) {
        GGML_ASSERT(!kda && !keep_rs && !pro && S_v == 128 && n_tree <= GGML_TREE_MAX_NODES);
        gdn_tree_args tree = {};
        tree.n_tree = n_tree;
        memcpy(tree.parents, ((const int8_t *) dst->op_params) + 16, (size_t) n_tree);
        if (src_pend) {
            launch_gated_delta_net_treewy<T, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                neqk1, rq3, scale, rep, tree, stream);
        } else {
            launch_gated_delta_net_treewy<T, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                neqk1, rq3, scale, rep, tree, stream);
        }
        return;
    }

#define GDN_LAUNCH_N(KDA, KEEP, REPLAY, N_TOKENS, REP) \
    launch_gated_delta_net<T, KDA, KEEP, REPLAY>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, \
        S_v, H, N_TOKENS, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, \
        sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, REP, stream)
#define GDN_LAUNCH(KDA, KEEP, REPLAY) GDN_LAUNCH_N(KDA, KEEP, REPLAY, n_tokens, rep)

    if (pro) {
        GGML_ASSERT(cache && ggml_cuda_gated_delta_net_prologue_supported(ctx.device, dst, *cache));
        rep.eps      = pro->eps;
        rep.qk_scale = pro->qk_scale;
        rep.dt       = pro->dt;
        rep.a        = pro->a;
        if (src_pend) {
            launch_gated_delta_net<T, false, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream, /*prologue =*/ true);
        } else {
            launch_gated_delta_net<T, false, false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream, /*prologue =*/ true);
        }
        return;
    }

    if (!src_pend) {
        ggml_cuda_gdn_mma_args<T> args = ggml_cuda_gdn_mma_args_from_tensor<T>(dst);
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_launch(ctx.device, args, stream)) {
            return;
        }
    } else if (!kda && !keep_rs) {
        // Chunkwise Tensor-Core MMA with deferred replay (handles both rep.keep == false prefill
        // and rep.keep == true FastApply speculative verify with optional pending input stores).
        ggml_cuda_gdn_mma_args<T> args = ggml_cuda_gdn_mma_args_from_tensor<T>(dst);
        args.state     = state_d;
        args.state_out = rep.keep ? nullptr : state_d;
        if (ggml_cuda_gdn_mma_supported(ctx.device, args)) {
            bool replayed_mma = false;
            if (rep.n_rep_idx == 0 && rep.n_pend >= 16 && S_v == 128) {
                replayed_mma = ggml_cuda_gdn_replay_mma_launch(
                    ctx.device, rep.pk, rep.pv, rep.pgb, rep.n_rep, s_d, state_d,
                    H, neqk1, n_seqs,
                    rep.sk1, rep.sk2, rep.sk3, rep.sv1, rep.sv2, rep.sv3, rep.sg1, rep.sg2, rep.sg3,
                    rep.n_pend, stream);
            }
            if (!replayed_mma) {
                gdn_replay_args rep_only = rep;
                rep_only.keep = true;
                for (int i = 0; i < 4; ++i) {
                    rep_only.st[i] = nullptr;
                }
                GDN_LAUNCH_N(false, false, true, 0, rep_only);
            }
            if (rep.st[0] != nullptr && n_tokens > 0) {
                const uint3 rq3_magic = init_fastdiv_values(rq3);
                const dim3 st_grid((unsigned) n_tokens, (unsigned) H, (unsigned) n_seqs);
                gdn_store_pending_cuda<T><<<st_grid, 128, 0, stream>>>(
                    k_d, v_d, g_d, b_d, neqk1,
                    sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, rq3_magic, rep);
                CUDA_CHECK(cudaGetLastError());
            }
            ggml_cuda_gdn_mma_launch(ctx.device, args, stream);
            return;
        }
    }

    if (kda) {
        if (keep_rs) {
            GDN_LAUNCH(true, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(true, false, true);
        } else {
            GDN_LAUNCH(true, false, false);
        }
    } else {
        if (keep_rs) {
            GDN_LAUNCH(false, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(false, false, true);
        } else {
            GDN_LAUNCH(false, false, false);
        }
    }

#undef GDN_LAUNCH
#undef GDN_LAUNCH_N
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_cuda_gated_delta_net_prologue * pro = nullptr) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            ggml_cuda_op_gated_delta_net_t<float>(ctx, dst, cache, pro);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_op_gated_delta_net_t<nv_bfloat16>(ctx, dst, cache, pro);
            break;
        default:
            GGML_ABORT("unsupported type %s", ggml_type_name(dst->src[0]->type));
    }
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}

void ggml_cuda_op_gated_delta_net_prologue(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache,
        ggml_cuda_gated_delta_net_prologue pro) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache, &pro);
}
