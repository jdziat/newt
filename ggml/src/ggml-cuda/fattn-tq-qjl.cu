#include "fattn-tq-qjl.cuh"
#include "common-reduce.cuh"
#include "common-float.cuh"
#include "common-arch.cuh"
#include "common.cuh"
#include "common-context.cuh"
#include "common-math.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

// =================================================================================================
// Part 1: Fused GPU FA-TurboQuant-QJL + DuoAttention Decode Kernel
//
// Matches `src/llama-turboquant-qjl.cpp` bit-for-bit:
//   - SplitMix64 deterministic +/-1 sign vectors (64 signs per splitmix64 call)
//   - Orthogonal FWHT rotation R = (1/sqrt(d)) * H_d * D_{rot_seed}
//   - Unnormalized JL projection S = H_d * D_{jl_seed}, applied to q_rot: q_jl = S (R q)
//   - 2-bit / 3-bit unit-Gaussian N(0, 1) Lloyd-Max centroids
//   - Unbiased 1-bit QJL K inner product: norm_x * norm_r * sqrt(pi/2)/d * <q_jl, s>
//   - MMSE 1-bit QJL V reconstruction:  sqrt(2/pi)/d * S^T (sum_t w_t norm_x_t norm_r_t s_t)
//     fused with a single final R^T unrotation per query head
//   - Optional FP16 V accumulation path (when v_packed_d == nullptr && v_fp16_d != nullptr)
//   - In-kernel DuoAttention streaming vs retrieval head dispatch skipping middle tokens
// =================================================================================================

namespace {

constexpr float kTqSqrtPiOver2 = 1.2533141373155002512f; // sqrt(pi / 2)
constexpr float kTqSqrt2OverPi = 0.79788456080286535588f; // sqrt(2 / pi)

// Pure-VALU branchless symmetric Lloyd-Max centroid decoders (zero constant-cache or LDS traffic).
static __device__ __forceinline__ float tq_centroid_2bit(uint32_t idx) {
    const float mag = (((idx ^ (idx >> 1)) & 1U) != 0U) ? 0.452780f : 1.510418f;
    return (idx & 2U) ? mag : -mag;
}

static __device__ __forceinline__ float tq_centroid_3bit(uint32_t idx) {
    const uint32_t pos = idx & 4U;
    const uint32_t m   = (idx ^ (pos ? 0U : 3U)) & 3U;
    const float    m01 = (m & 1U) ? 0.756005f : 0.245094f;
    const float    m23 = (m & 1U) ? 2.151946f : 1.343909f;
    const float    mag = (m & 2U) ? m23 : m01;
    return pos ? mag : -mag;
}

static inline size_t tq_qjl_vec_bytes_host(int32_t d, int32_t bits, bool with_qjl) {
    if ((d != 64 && d != 128 && d != 256) || (bits != 2 && bits != 3)) {
        return 0;
    }
    const size_t idx_bytes  = (bits == 2) ? ((size_t) d / 4U) : (((size_t) d * 3U) / 8U);
    const size_t qjl_bytes  = with_qjl ? ((size_t) d / 8U) : 0U;
    const size_t meta_bytes = with_qjl ? 4U : 2U;
    return meta_bytes + idx_bytes + qjl_bytes;
}

static __device__ __forceinline__ uint64_t tq_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static __device__ __forceinline__ float tq_sign_at(int32_t idx, uint64_t seed) {
    const uint64_t block = (uint64_t) (idx >> 6);
    const int32_t  bit   = idx & 63;
    const uint64_t bits  = tq_splitmix64(seed ^ (block * 0x517cc1b727220a95ULL));
    return ((bits >> bit) & 1ULL) ? 1.0f : -1.0f;
}

static __device__ __forceinline__ float tq_load_fp16_le(const uint8_t * p) {
    const uint16_t u = (uint16_t) ((uint16_t) p[0] | ((uint16_t) p[1] << 8));
    half h;
    memcpy(&h, &u, sizeof(h));
    return __half2float(h);
}

// In-place unnormalized Fast Walsh-Hadamard Transform H_D on shared memory buffer `buf[D]`.
// Caller block must have >= D / 2 threads (256 threads for D in {64, 128, 256}).
template <int D>
static __device__ __forceinline__ void tq_block_fwht_inplace(float * buf, int tid) {
    #pragma unroll
    for (int len = 1; len < D; len <<= 1) {
        if (tid < D / 2) {
            const int block_idx = tid / len;
            const int j         = tid - block_idx * len;
            const int idx0      = block_idx * (len << 1) + j;
            const int idx1      = idx0 + len;
            const float a       = buf[idx0];
            const float b       = buf[idx1];
            buf[idx0] = a + b;
            buf[idx1] = a - b;
        }
        __syncthreads();
    }
}

// Unpack `EPL` contiguous Lloyd-Max centroids starting at `elem0` (multiple of EPL, EPL in {2, 4, 8}).
template <int EPL>
static __device__ __forceinline__ void tq_unpack_centroids(
        const uint8_t * __restrict__ idx_src,
        int32_t                      elem0,
        int32_t                      bits,
        float                        (&out)[EPL]) {
    if (bits == 2) {
        if constexpr (EPL == 2) {
            const uint8_t p     = idx_src[elem0 >> 2];
            const int32_t shift = (elem0 & 3) * 2;
            out[0] = tq_centroid_2bit((p >> (shift + 0)) & 3U);
            out[1] = tq_centroid_2bit((p >> (shift + 2)) & 3U);
        } else if constexpr (EPL == 4) {
            const uint8_t p = idx_src[elem0 >> 2];
            out[0] = tq_centroid_2bit((p >> 0) & 3U);
            out[1] = tq_centroid_2bit((p >> 2) & 3U);
            out[2] = tq_centroid_2bit((p >> 4) & 3U);
            out[3] = tq_centroid_2bit((p >> 6) & 3U);
        } else {
            static_assert(EPL == 8, "Expected EPL in {2, 4, 8}");
            const uint8_t p0 = idx_src[(elem0 >> 2) + 0];
            const uint8_t p1 = idx_src[(elem0 >> 2) + 1];
            out[0] = tq_centroid_2bit((p0 >> 0) & 3U);
            out[1] = tq_centroid_2bit((p0 >> 2) & 3U);
            out[2] = tq_centroid_2bit((p0 >> 4) & 3U);
            out[3] = tq_centroid_2bit((p0 >> 6) & 3U);
            out[4] = tq_centroid_2bit((p1 >> 0) & 3U);
            out[5] = tq_centroid_2bit((p1 >> 2) & 3U);
            out[6] = tq_centroid_2bit((p1 >> 4) & 3U);
            out[7] = tq_centroid_2bit((p1 >> 6) & 3U);
        }
    } else {
        // 3-bit packing: 8 elements -> 3 bytes little-endian.
        // Because EPL in {2, 4, 8} and elem0 is a multiple of EPL, all EPL elements fall inside one 8-element group.
        const int32_t group = elem0 >> 3;
        const int32_t off   = elem0 & 7;
        const uint8_t * bp  = idx_src + group * 3;
        const uint32_t w    = (uint32_t) bp[0]
                            | ((uint32_t) bp[1] << 8)
                            | ((uint32_t) bp[2] << 16);
        #pragma unroll
        for (int e = 0; e < EPL; ++e) {
            out[e] = tq_centroid_3bit((w >> ((off + e) * 3)) & 7U);
        }
    }
}

template <int D, bool V_IS_FP16, bool V_WITH_QJL>
__launch_bounds__((D <= 128 ? 512 : 256))
static __global__ void k_fattn_tq_qjl_decode(
        const float   * __restrict__ q_d,
        const uint8_t * __restrict__ k_packed_d,
        const uint8_t * __restrict__ v_packed_d,
        const half    * __restrict__ v_fp16_d,
        float         * __restrict__ out_d,
        const int32_t                gqa_ratio,
        const int32_t                n_kv,
        const int32_t                k_bits,
        const int32_t                v_bits,
        const bool                   k_with_qjl,
        const size_t                 k_stride,
        const size_t                 v_stride,
        const float                  scale,
        const uint64_t               rot_seed,
        const uint64_t               jl_seed,
        const uint8_t * __restrict__ duo_is_streaming_d,
        const int32_t                duo_sink_len,
        const int32_t                duo_window_len) {
    constexpr int N_WARPS = (D <= 128) ? 16 : 8;
    constexpr int EPL     = D / 32; // 2 (D=64), 4 (D=128), 8 (D=256)

    __shared__ float s_q_rot[D];
    __shared__ float s_q_jl[D];
    __shared__ float s_m[N_WARPS];
    __shared__ float s_l[N_WARPS];
    __shared__ float s_o_u[N_WARPS][D];
    __shared__ float s_o_s[V_WITH_QJL ? N_WARPS : 1][V_WITH_QJL ? D : 1];

    const int head_q  = (int) blockIdx.x;
    const int head_kv = head_q / gqa_ratio;
    const int tid     = (int) threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int elem0   = lane * EPL;

    const float inv_sqrt_d = 1.0f / sqrtf((float) D);

    // -------------------------------------------------------------------------
    // Step 1: In-shared-memory FWHT rotation of Q and JL projection of Q_rot
    // -------------------------------------------------------------------------
    if (tid < D) {
        const float qv = q_d[(size_t) head_q * D + tid];
        s_q_rot[tid] = qv * tq_sign_at(tid, rot_seed);
    }
    __syncthreads();

    tq_block_fwht_inplace<D>(s_q_rot, tid);

    if (tid < D) {
        const float qr = s_q_rot[tid] * inv_sqrt_d;
        s_q_rot[tid] = qr;
        if (k_with_qjl) {
            s_q_jl[tid] = qr * tq_sign_at(tid, jl_seed);
        }
    }
    __syncthreads();

    if (k_with_qjl) {
        tq_block_fwht_inplace<D>(s_q_jl, tid);
    }

    // Cache this lane's Q_rot and Q_jl slices in registers for the KV loop.
    float rq_rot[EPL];
    float rq_jl[EPL];
    #pragma unroll
    for (int e = 0; e < EPL; ++e) {
        rq_rot[e] = s_q_rot[elem0 + e];
        rq_jl[e]  = k_with_qjl ? s_q_jl[elem0 + e] : 0.0f;
    }

    // -------------------------------------------------------------------------
    // Step 2: In-kernel DuoAttention head dispatch (streaming vs retrieval)
    // -------------------------------------------------------------------------
    const int32_t sink_len = (duo_sink_len > 0) ? duo_sink_len : 0;
    const int32_t win_len  = (duo_window_len > 0) ? duo_window_len : 0;
    const bool is_streaming = (duo_is_streaming_d != nullptr)
                           && (duo_is_streaming_d[head_kv] != 0)
                           && (n_kv > sink_len + win_len);
    const int32_t n_active = is_streaming ? (sink_len + win_len) : n_kv;

    const uint8_t * k_head = k_packed_d + (size_t) head_kv * (size_t) n_kv * k_stride;
    const uint8_t * v_head = V_IS_FP16 ? nullptr : (v_packed_d + (size_t) head_kv * (size_t) n_kv * v_stride);
    const half    * v_fp16 = V_IS_FP16 ? (v_fp16_d + (size_t) head_kv * (size_t) n_kv * (size_t) D) : nullptr;

    const size_t k_idx_off = k_with_qjl ? 4U : 2U;
    const size_t k_idx_len = (k_bits == 2) ? ((size_t) D / 4U) : (((size_t) D * 3U) / 8U);
    const size_t k_qjl_off = 4U + k_idx_len;

    const size_t v_idx_off = V_WITH_QJL ? 4U : 2U;
    const size_t v_idx_len = (v_bits == 2) ? ((size_t) D / 4U) : (((size_t) D * 3U) / 8U);
    const size_t v_qjl_off = 4U + v_idx_len;

    const float qjl_k_scale_base = kTqSqrtPiOver2 / (float) D;

    // -------------------------------------------------------------------------
    // Step 3: Multi-warp streaming online softmax + packed/FP16 V accumulation
    // -------------------------------------------------------------------------
    float m = -INFINITY;
    float l = 0.0f;
    float acc_u[EPL];
    float acc_s[V_WITH_QJL ? EPL : 1];
    #pragma unroll
    for (int e = 0; e < EPL; ++e) {
        acc_u[e] = 0.0f;
        if constexpr (V_WITH_QJL) {
            acc_s[e] = 0.0f;
        }
    }

    for (int32_t idx = warp_id; idx < n_active; idx += N_WARPS) {
        const int32_t t = is_streaming
            ? ((idx < sink_len) ? idx : (n_kv - win_len + (idx - sink_len)))
            : idx;

        // 3a. Issue ALL K and V loads upfront (zero dependent norm-check stalls!)
        const uint8_t * kp = k_head + (size_t) t * k_stride;
        const float k_norm_x_raw = tq_load_fp16_le(kp);
        const bool  k_valid      = (k_norm_x_raw != 0.0f) && isfinite(k_norm_x_raw);
        const float k_norm_x     = k_valid ? k_norm_x_raw : 0.0f;
        float k_norm_r = 0.0f;
        if (k_with_qjl && k_valid) {
            const float kr = tq_load_fp16_le(kp + 2);
            k_norm_r = (isfinite(kr) && kr > 0.0f) ? kr : 0.0f;
        }
        float kc[EPL];
        tq_unpack_centroids<EPL>(kp + k_idx_off, elem0, k_bits, kc);
        const uint8_t k_s_byte = k_with_qjl ? kp[k_qjl_off + (elem0 >> 3)] : 0U;

        // Prefetch V in parallel with K reduction & softmax
        bool  v_valid  = true;
        float v_norm_x = 0.0f;
        float v_norm_r = 0.0f;
        float vc[EPL];
        uint8_t v_s_byte = 0U;
        if constexpr (V_IS_FP16) {
            const half * vp = v_fp16 + (size_t) t * D + elem0;
            #pragma unroll
            for (int e = 0; e < EPL; ++e) {
                vc[e] = __half2float(vp[e]);
            }
        } else {
            const uint8_t * vp = v_head + (size_t) t * v_stride;
            const float v_norm_x_raw = tq_load_fp16_le(vp);
            v_valid  = (v_norm_x_raw != 0.0f) && isfinite(v_norm_x_raw);
            v_norm_x = v_valid ? v_norm_x_raw : 0.0f;
            if constexpr (V_WITH_QJL) {
                if (v_valid) {
                    const float vr = tq_load_fp16_le(vp + 2);
                    v_norm_r = (isfinite(vr) && vr > 0.0f) ? vr : 0.0f;
                }
                v_s_byte = vp[v_qjl_off + (elem0 >> 3)];
            }
            tq_unpack_centroids<EPL>(vp + v_idx_off, elem0, v_bits, vc);
        }

        float local_dot = 0.0f;
        if (k_valid) {
            float mse_dot = 0.0f;
            #pragma unroll
            for (int e = 0; e < EPL; ++e) {
                mse_dot = fmaf(rq_rot[e], kc[e], mse_dot);
            }
            local_dot = k_norm_x * inv_sqrt_d * mse_dot;

            if (k_with_qjl && k_norm_r > 0.0f) {
                const int32_t bit0 = elem0 & 7;
                float qjl_dot = 0.0f;
                #pragma unroll
                for (int e = 0; e < EPL; ++e) {
                    const float sgn = ((k_s_byte >> (bit0 + e)) & 1U) ? 1.0f : -1.0f;
                    qjl_dot = fmaf(rq_jl[e], sgn, qjl_dot);
                }
                local_dot = fmaf(k_norm_x * k_norm_r * qjl_k_scale_base, qjl_dot, local_dot);
            }
        }

        const float logit = scale * warp_reduce_sum<32>(local_dot);

        // 3b. Numerically stable online softmax update
        const float m_new = fmaxf(m, logit);
        const float p_old = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float p_new = expf(logit - m_new);
        l = fmaf(l, p_old, p_new);
        m = m_new;

        // 3c. Accumulate V_t (already loaded in registers!)
        if constexpr (V_IS_FP16) {
            #pragma unroll
            for (int e = 0; e < EPL; ++e) {
                acc_u[e] = fmaf(p_new, vc[e], acc_u[e] * p_old);
            }
        } else {
            if (v_valid) {
                const float u_coeff = p_new * v_norm_x * inv_sqrt_d;
                #pragma unroll
                for (int e = 0; e < EPL; ++e) {
                    acc_u[e] = fmaf(u_coeff, vc[e], acc_u[e] * p_old);
                }
                if constexpr (V_WITH_QJL) {
                    if (v_norm_r > 0.0f) {
                        const float r_coeff = p_new * v_norm_x * v_norm_r;
                        const int32_t bit0  = elem0 & 7;
                        #pragma unroll
                        for (int e = 0; e < EPL; ++e) {
                            const float sgn = ((v_s_byte >> (bit0 + e)) & 1U) ? 1.0f : -1.0f;
                            acc_s[e] = fmaf(r_coeff, sgn, acc_s[e] * p_old);
                        }
                    } else {
                        #pragma unroll
                        for (int e = 0; e < EPL; ++e) {
                            acc_s[e] *= p_old;
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int e = 0; e < EPL; ++e) {
                    acc_u[e] *= p_old;
                    if constexpr (V_WITH_QJL) {
                        acc_s[e] *= p_old;
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Step 4: Cross-warp softmax reduction
    // -------------------------------------------------------------------------
    if (lane == 0) {
        s_m[warp_id] = m;
        s_l[warp_id] = l;
    }
    #pragma unroll
    for (int e = 0; e < EPL; ++e) {
        s_o_u[warp_id][elem0 + e] = acc_u[e];
        if constexpr (V_WITH_QJL) {
            s_o_s[warp_id][elem0 + e] = acc_s[e];
        }
    }
    __syncthreads();

    if (tid < D) {
        float m_tot = -INFINITY;
        #pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            if (s_l[w] > 0.0f) {
                m_tot = fmaxf(m_tot, s_m[w]);
            }
        }

        float l_tot = 0.0f;
        float u_tot = 0.0f;
        float s_tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            const float lw = s_l[w];
            if (lw > 0.0f) {
                const float sc = expf(s_m[w] - m_tot);
                l_tot = fmaf(lw, sc, l_tot);
                u_tot = fmaf(s_o_u[w][tid], sc, u_tot);
                if constexpr (V_WITH_QJL) {
                    s_tot = fmaf(s_o_s[w][tid], sc, s_tot);
                }
            }
        }

        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        // Reuse s_q_rot / s_q_jl for the final inverse transforms.
        s_q_rot[tid] = u_tot * inv_l;
        if constexpr (V_WITH_QJL) {
            s_q_jl[tid] = s_tot * inv_l;
        }
    }
    __syncthreads();

    // -------------------------------------------------------------------------
    // Step 5: Final MMSE QJL adjoint S^T + FWHT unrotate R^T (once per head!)
    // -------------------------------------------------------------------------
    if constexpr (V_IS_FP16) {
        if (tid < D) {
            out_d[(size_t) head_q * D + tid] = s_q_rot[tid];
        }
    } else {
        if constexpr (V_WITH_QJL) {
            tq_block_fwht_inplace<D>(s_q_jl, tid);
            if (tid < D) {
                const float adj = s_q_jl[tid] * tq_sign_at(tid, jl_seed);
                s_q_rot[tid] = fmaf(kTqSqrt2OverPi / (float) D, adj, s_q_rot[tid]);
            }
            __syncthreads();
        }

        tq_block_fwht_inplace<D>(s_q_rot, tid);
        if (tid < D) {
            out_d[(size_t) head_q * D + tid] = s_q_rot[tid] * tq_sign_at(tid, rot_seed) * inv_sqrt_d;
        }
    }
}

template <int D, bool V_IS_FP16, bool V_WITH_QJL>
__launch_bounds__(256)
static __global__ void k_fattn_tq_qjl_decode_splitk(
        const float   * __restrict__ q_d,
        const uint8_t * __restrict__ k_packed_d,
        const uint8_t * __restrict__ v_packed_d,
        const half    * __restrict__ v_fp16_d,
        float2        * __restrict__ part_ml_d,
        float         * __restrict__ part_u_d,
        float         * __restrict__ part_s_d,
        const int32_t                gqa_ratio,
        const int32_t                n_kv,
        const int32_t                split_k,
        const int32_t                k_bits,
        const int32_t                v_bits,
        const bool                   k_with_qjl,
        const size_t                 k_stride,
        const size_t                 v_stride,
        const float                  scale,
        const uint64_t               rot_seed,
        const uint64_t               jl_seed,
        const uint8_t * __restrict__ duo_is_streaming_d,
        const int32_t                duo_sink_len,
        const int32_t                duo_window_len) {
    constexpr int N_WARPS = 8;
    constexpr int EPL     = D / 32;

    const int head_q   = (int) blockIdx.x;
    const int split_id = (int) blockIdx.y;
    const int head_kv  = head_q / gqa_ratio;
    const int tid      = (int) threadIdx.x;
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int elem0    = lane * EPL;

    const int32_t sink_len = (duo_sink_len > 0) ? duo_sink_len : 0;
    const int32_t win_len  = (duo_window_len > 0) ? duo_window_len : 0;
    const bool is_streaming = (duo_is_streaming_d != nullptr)
                           && (duo_is_streaming_d[head_kv] != 0)
                           && (n_kv > sink_len + win_len);

    const size_t part_idx = (size_t) head_q * (size_t) split_k + (size_t) split_id;

    int32_t idx_start = 0;
    int32_t idx_end   = 0;
    if (is_streaming) {
        if (split_id > 0) {
            if (tid == 0) {
                part_ml_d[part_idx] = make_float2(-INFINITY, 0.0f);
            }
            return;
        }
        idx_start = 0;
        idx_end   = sink_len + win_len;
    } else {
        const int32_t chunk = (n_kv + split_k - 1) / split_k;
        idx_start = split_id * chunk;
        idx_end   = idx_start + chunk;
        if (idx_end > n_kv) {
            idx_end = n_kv;
        }
        if (idx_start >= idx_end) {
            if (tid == 0) {
                part_ml_d[part_idx] = make_float2(-INFINITY, 0.0f);
            }
            return;
        }
    }

    __shared__ float s_q_rot[D];
    __shared__ float s_q_jl[D];
    __shared__ float s_m[N_WARPS];
    __shared__ float s_l[N_WARPS];
    __shared__ float s_o_u[N_WARPS][D];
    __shared__ float s_o_s[V_WITH_QJL ? N_WARPS : 1][V_WITH_QJL ? D : 1];

    const float inv_sqrt_d = 1.0f / sqrtf((float) D);

    if (tid < D) {
        const float qv = q_d[(size_t) head_q * D + tid];
        s_q_rot[tid] = qv * tq_sign_at(tid, rot_seed);
    }
    __syncthreads();

    tq_block_fwht_inplace<D>(s_q_rot, tid);

    if (tid < D) {
        const float qr = s_q_rot[tid] * inv_sqrt_d;
        s_q_rot[tid] = qr;
        if (k_with_qjl) {
            s_q_jl[tid] = qr * tq_sign_at(tid, jl_seed);
        }
    }
    __syncthreads();

    if (k_with_qjl) {
        tq_block_fwht_inplace<D>(s_q_jl, tid);
    }

    float rq_rot[EPL];
    float rq_jl[EPL];
    #pragma unroll
    for (int e = 0; e < EPL; ++e) {
        rq_rot[e] = s_q_rot[elem0 + e];
        rq_jl[e]  = k_with_qjl ? s_q_jl[elem0 + e] : 0.0f;
    }

    const uint8_t * k_head = k_packed_d + (size_t) head_kv * (size_t) n_kv * k_stride;
    const uint8_t * v_head = V_IS_FP16 ? nullptr : (v_packed_d + (size_t) head_kv * (size_t) n_kv * v_stride);
    const half    * v_fp16 = V_IS_FP16 ? (v_fp16_d + (size_t) head_kv * (size_t) n_kv * (size_t) D) : nullptr;

    const size_t k_idx_off = k_with_qjl ? 4U : 2U;
    const size_t k_idx_len = (k_bits == 2) ? ((size_t) D / 4U) : (((size_t) D * 3U) / 8U);
    const size_t k_qjl_off = 4U + k_idx_len;

    const size_t v_idx_off = V_WITH_QJL ? 4U : 2U;
    const size_t v_idx_len = (v_bits == 2) ? ((size_t) D / 4U) : (((size_t) D * 3U) / 8U);
    const size_t v_qjl_off = 4U + v_idx_len;

    const float qjl_k_scale_base = kTqSqrtPiOver2 / (float) D;

    float m = -INFINITY;
    float l = 0.0f;
    float acc_u[EPL];
    float acc_s[V_WITH_QJL ? EPL : 1];
    #pragma unroll
    for (int e = 0; e < EPL; ++e) {
        acc_u[e] = 0.0f;
        if constexpr (V_WITH_QJL) {
            acc_s[e] = 0.0f;
        }
    }

    for (int32_t idx = idx_start + warp_id; idx < idx_end; idx += N_WARPS) {
        const int32_t t = is_streaming
            ? ((idx < sink_len) ? idx : (n_kv - win_len + (idx - sink_len)))
            : idx;

        // Issue ALL K and V loads upfront in one parallel burst (no serialized norm branches!)
        const uint8_t * kp = k_head + (size_t) t * k_stride;
        const float k_norm_x_raw = tq_load_fp16_le(kp);
        const bool  k_valid      = (k_norm_x_raw != 0.0f) && isfinite(k_norm_x_raw);
        const float k_norm_x     = k_valid ? k_norm_x_raw : 0.0f;
        float k_norm_r = 0.0f;
        if (k_with_qjl && k_valid) {
            const float kr = tq_load_fp16_le(kp + 2);
            k_norm_r = (isfinite(kr) && kr > 0.0f) ? kr : 0.0f;
        }
        float kc[EPL];
        tq_unpack_centroids<EPL>(kp + k_idx_off, elem0, k_bits, kc);
        const uint8_t k_s_byte = k_with_qjl ? kp[k_qjl_off + (elem0 >> 3)] : 0U;

        bool  v_valid  = true;
        float v_norm_x = 0.0f;
        float v_norm_r = 0.0f;
        float vc[EPL];
        uint8_t v_s_byte = 0U;
        if constexpr (V_IS_FP16) {
            const half * vp = v_fp16 + (size_t) t * D + elem0;
            #pragma unroll
            for (int e = 0; e < EPL; ++e) {
                vc[e] = __half2float(vp[e]);
            }
        } else {
            const uint8_t * vp = v_head + (size_t) t * v_stride;
            const float v_norm_x_raw = tq_load_fp16_le(vp);
            v_valid  = (v_norm_x_raw != 0.0f) && isfinite(v_norm_x_raw);
            v_norm_x = v_valid ? v_norm_x_raw : 0.0f;
            if constexpr (V_WITH_QJL) {
                if (v_valid) {
                    const float vr = tq_load_fp16_le(vp + 2);
                    v_norm_r = (isfinite(vr) && vr > 0.0f) ? vr : 0.0f;
                }
                v_s_byte = vp[v_qjl_off + (elem0 >> 3)];
            }
            tq_unpack_centroids<EPL>(vp + v_idx_off, elem0, v_bits, vc);
        }

        float local_dot = 0.0f;
        if (k_valid) {
            float mse_dot = 0.0f;
            #pragma unroll
            for (int e = 0; e < EPL; ++e) {
                mse_dot = fmaf(rq_rot[e], kc[e], mse_dot);
            }
            local_dot = k_norm_x * inv_sqrt_d * mse_dot;

            if (k_with_qjl && k_norm_r > 0.0f) {
                const int32_t bit0 = elem0 & 7;
                float qjl_dot = 0.0f;
                #pragma unroll
                for (int e = 0; e < EPL; ++e) {
                    const float sgn = ((k_s_byte >> (bit0 + e)) & 1U) ? 1.0f : -1.0f;
                    qjl_dot = fmaf(rq_jl[e], sgn, qjl_dot);
                }
                local_dot = fmaf(k_norm_x * k_norm_r * qjl_k_scale_base, qjl_dot, local_dot);
            }
        }

        const float logit = scale * warp_reduce_sum<32>(local_dot);

        const float m_new = fmaxf(m, logit);
        const float p_old = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float p_new = expf(logit - m_new);
        l = fmaf(l, p_old, p_new);
        m = m_new;

        if constexpr (V_IS_FP16) {
            #pragma unroll
            for (int e = 0; e < EPL; ++e) {
                acc_u[e] = fmaf(p_new, vc[e], acc_u[e] * p_old);
            }
        } else {
            if (v_valid) {
                const float u_coeff = p_new * v_norm_x * inv_sqrt_d;
                #pragma unroll
                for (int e = 0; e < EPL; ++e) {
                    acc_u[e] = fmaf(u_coeff, vc[e], acc_u[e] * p_old);
                }
                if constexpr (V_WITH_QJL) {
                    if (v_norm_r > 0.0f) {
                        const float r_coeff = p_new * v_norm_x * v_norm_r;
                        const int32_t bit0  = elem0 & 7;
                        #pragma unroll
                        for (int e = 0; e < EPL; ++e) {
                            const float sgn = ((v_s_byte >> (bit0 + e)) & 1U) ? 1.0f : -1.0f;
                            acc_s[e] = fmaf(r_coeff, sgn, acc_s[e] * p_old);
                        }
                    } else {
                        #pragma unroll
                        for (int e = 0; e < EPL; ++e) {
                            acc_s[e] *= p_old;
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int e = 0; e < EPL; ++e) {
                    acc_u[e] *= p_old;
                    if constexpr (V_WITH_QJL) {
                        acc_s[e] *= p_old;
                    }
                }
            }
        }
    }

    if (lane == 0) {
        s_m[warp_id] = m;
        s_l[warp_id] = l;
    }
    #pragma unroll
    for (int e = 0; e < EPL; ++e) {
        s_o_u[warp_id][elem0 + e] = acc_u[e];
        if constexpr (V_WITH_QJL) {
            s_o_s[warp_id][elem0 + e] = acc_s[e];
        }
    }
    __syncthreads();

    if (tid < D) {
        float m_tot = -INFINITY;
        #pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            if (s_l[w] > 0.0f) {
                m_tot = fmaxf(m_tot, s_m[w]);
            }
        }

        float l_tot = 0.0f;
        float u_tot = 0.0f;
        float s_tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            const float lw = s_l[w];
            if (lw > 0.0f) {
                const float sc = expf(s_m[w] - m_tot);
                l_tot = fmaf(lw, sc, l_tot);
                u_tot = fmaf(s_o_u[w][tid], sc, u_tot);
                if constexpr (V_WITH_QJL) {
                    s_tot = fmaf(s_o_s[w][tid], sc, s_tot);
                }
            }
        }

        if (tid == 0) {
            part_ml_d[part_idx] = make_float2(m_tot, l_tot);
        }
        part_u_d[part_idx * D + tid] = u_tot;
        if constexpr (V_WITH_QJL) {
            part_s_d[part_idx * D + tid] = s_tot;
        }
    }
}

template <int D, bool V_IS_FP16, bool V_WITH_QJL>
__launch_bounds__(256)
static __global__ void k_fattn_tq_qjl_combine(
        const float2 * __restrict__ part_ml_d,
        const float  * __restrict__ part_u_d,
        const float  * __restrict__ part_s_d,
        float        * __restrict__ out_d,
        const int32_t               split_k,
        const uint64_t              rot_seed,
        const uint64_t              jl_seed) {
    __shared__ float s_u[D];
    __shared__ float s_s[V_WITH_QJL ? D : 1];

    const int head_q = (int) blockIdx.x;
    const int tid    = (int) threadIdx.x;
    const float inv_sqrt_d = 1.0f / sqrtf((float) D);

    const size_t base = (size_t) head_q * (size_t) split_k;

    if (tid < D) {
        float m_tot = -INFINITY;
        for (int s = 0; s < split_k; ++s) {
            const float2 ml = part_ml_d[base + s];
            if (ml.y > 0.0f) {
                m_tot = fmaxf(m_tot, ml.x);
            }
        }

        float l_tot = 0.0f;
        float u_tot = 0.0f;
        float s_tot = 0.0f;
        for (int s = 0; s < split_k; ++s) {
            const float2 ml = part_ml_d[base + s];
            if (ml.y > 0.0f) {
                const float sc = expf(ml.x - m_tot);
                l_tot = fmaf(ml.y, sc, l_tot);
                u_tot = fmaf(part_u_d[(base + s) * D + tid], sc, u_tot);
                if constexpr (V_WITH_QJL) {
                    s_tot = fmaf(part_s_d[(base + s) * D + tid], sc, s_tot);
                }
            }
        }

        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        s_u[tid] = u_tot * inv_l;
        if constexpr (V_WITH_QJL) {
            s_s[tid] = s_tot * inv_l;
        }
    }
    __syncthreads();

    if constexpr (V_IS_FP16) {
        if (tid < D) {
            out_d[(size_t) head_q * D + tid] = s_u[tid];
        }
    } else {
        if constexpr (V_WITH_QJL) {
            tq_block_fwht_inplace<D>(s_s, tid);
            if (tid < D) {
                const float adj = s_s[tid] * tq_sign_at(tid, jl_seed);
                s_u[tid] = fmaf(kTqSqrt2OverPi / (float) D, adj, s_u[tid]);
            }
            __syncthreads();
        }
        tq_block_fwht_inplace<D>(s_u, tid);
        if (tid < D) {
            out_d[(size_t) head_q * D + tid] = s_u[tid] * tq_sign_at(tid, rot_seed) * inv_sqrt_d;
        }
    }
}

static inline bool tq_stream_is_capturing(cudaStream_t stream) {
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

struct tq_splitk_buf {
    void * ptr   = nullptr;
    size_t bytes = 0;
};

struct tq_splitk_scratch_pool {
    std::mutex mu;
    std::map<std::pair<int, cudaStream_t>, tq_splitk_buf> bufs;
    // Never cudaFree a previously handed-out buffer while the process is alive because
    // a captured CUDA/HIP graph may still reference its device address; keep the pool
    // immortal so process/driver teardown reclaims VRAM without invoking runtime calls
    // inside DllMain/atexit static destructors.
    std::vector<std::pair<int, void *>> retired;
};

static void * tq_get_splitk_scratch(cudaStream_t stream, size_t need_bytes) {
    static auto * s_pool_ptr = new tq_splitk_scratch_pool();
    auto & s_pool = *s_pool_ptr;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return nullptr;
    }
    const std::pair<int, cudaStream_t> key(dev, stream);

    std::lock_guard<std::mutex> lock(s_pool.mu);
    auto & entry = s_pool.bufs[key];
    if (entry.bytes >= need_bytes && entry.ptr != nullptr) {
        return entry.ptr;
    }

    // Never call cudaMalloc/cudaFree/cudaStreamSynchronize during graph capture;
    // returning nullptr lets the caller cleanly fall back to single-block k_fattn_tq_qjl_decode.
    if (tq_stream_is_capturing(stream)) {
        return nullptr;
    }

    // Generous rounding (at least 1 MiB, doubling on growth) so reallocations rarely happen.
    const size_t min_alloc   = (size_t) 1024U * 1024U;
    const size_t rounded     = (need_bytes + 65535U) & ~size_t(65535U);
    const size_t alloc_bytes = std::max({ min_alloc, rounded, entry.bytes * 2U });

    void * new_ptr = nullptr;
    if (cudaMalloc(&new_ptr, alloc_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }

    if (entry.ptr != nullptr) {
        s_pool.retired.emplace_back(dev, entry.ptr);
    }
    entry.ptr   = new_ptr;
    entry.bytes = alloc_bytes;
    return entry.ptr;
}

template <int D>
static bool launch_fattn_tq_qjl_decode_dim(
        cudaStream_t    stream,
        const float   * q_d,
        const uint8_t * k_packed_d,
        const uint8_t * v_packed_d,
        const half    * v_fp16_d,
        float         * out_d,
        int32_t         n_head_q,
        int32_t         gqa_ratio,
        int32_t         n_kv,
        int32_t         k_bits,
        int32_t         v_bits,
        bool            k_with_qjl,
        bool            v_with_qjl,
        size_t          k_stride,
        size_t          v_stride,
        float           scale,
        uint64_t        rot_seed,
        uint64_t        jl_seed,
        const uint8_t * duo_is_streaming_d,
        int32_t         duo_sink_len,
        int32_t         duo_window_len) {
    // Use 2-stage Split-K for long KV sequences so retrieval heads saturate all GPU CUs/SMs
    // while DuoAttention streaming heads complete in split_id=0 and early-exit on split_id>0.
    int32_t split_k = 1;
    if (n_kv >= 512) {
        const int32_t target_blocks = (duo_is_streaming_d != nullptr) ? 512 : 256;
        int32_t sk = (target_blocks + n_head_q - 1) / n_head_q;
        const int32_t max_sk_kv = n_kv / 128;
        if (sk > max_sk_kv) {
            sk = max_sk_kv;
        }
        if (sk > 32) {
            sk = 32;
        }
        if (sk >= 2) {
            split_k = sk;
        }
    }

    if (split_k > 1) {
        const bool need_s = (v_packed_d != nullptr) && v_with_qjl;
        const size_t n_parts  = (size_t) n_head_q * (size_t) split_k;
        const size_t ml_bytes = ((n_parts * sizeof(float2)) + 255U) & ~size_t(255U);
        const size_t u_bytes  = ((n_parts * (size_t) D * sizeof(float)) + 255U) & ~size_t(255U);
        const size_t s_bytes  = need_s ? u_bytes : 0U;
        void * scratch = tq_get_splitk_scratch(stream, ml_bytes + u_bytes + s_bytes);
        if (scratch != nullptr) {
            float2 * part_ml = (float2 *) scratch;
            float  * part_u  = (float  *) ((uint8_t *) scratch + ml_bytes);
            float  * part_s  = need_s ? (float *) ((uint8_t *) scratch + ml_bytes + u_bytes) : nullptr;

            const dim3 grid1((unsigned int) n_head_q, (unsigned int) split_k, 1U);
            const dim3 grid2((unsigned int) n_head_q, 1U, 1U);
            const dim3 block(256U, 1U, 1U);

            if (v_packed_d == nullptr) {
                k_fattn_tq_qjl_decode_splitk<D, true, false><<<grid1, block, 0, stream>>>(
                    q_d, k_packed_d, nullptr, v_fp16_d, part_ml, part_u, nullptr,
                    gqa_ratio, n_kv, split_k, k_bits, 2, k_with_qjl, k_stride, 0,
                    scale, rot_seed, jl_seed, duo_is_streaming_d, duo_sink_len, duo_window_len);
                k_fattn_tq_qjl_combine<D, true, false><<<grid2, block, 0, stream>>>(
                    part_ml, part_u, nullptr, out_d, split_k, rot_seed, jl_seed);
            } else if (v_with_qjl) {
                k_fattn_tq_qjl_decode_splitk<D, false, true><<<grid1, block, 0, stream>>>(
                    q_d, k_packed_d, v_packed_d, nullptr, part_ml, part_u, part_s,
                    gqa_ratio, n_kv, split_k, k_bits, v_bits, k_with_qjl, k_stride, v_stride,
                    scale, rot_seed, jl_seed, duo_is_streaming_d, duo_sink_len, duo_window_len);
                k_fattn_tq_qjl_combine<D, false, true><<<grid2, block, 0, stream>>>(
                    part_ml, part_u, part_s, out_d, split_k, rot_seed, jl_seed);
            } else {
                k_fattn_tq_qjl_decode_splitk<D, false, false><<<grid1, block, 0, stream>>>(
                    q_d, k_packed_d, v_packed_d, nullptr, part_ml, part_u, nullptr,
                    gqa_ratio, n_kv, split_k, k_bits, v_bits, k_with_qjl, k_stride, v_stride,
                    scale, rot_seed, jl_seed, duo_is_streaming_d, duo_sink_len, duo_window_len);
                k_fattn_tq_qjl_combine<D, false, false><<<grid2, block, 0, stream>>>(
                    part_ml, part_u, nullptr, out_d, split_k, rot_seed, jl_seed);
            }

            return cudaGetLastError() == cudaSuccess;
        }
    }

    const dim3 grid((unsigned int) n_head_q, 1U, 1U);
    const dim3 block((unsigned int) (D <= 128 ? 512U : 256U), 1U, 1U);

    if (v_packed_d == nullptr) {
        k_fattn_tq_qjl_decode<D, true, false><<<grid, block, 0, stream>>>(
            q_d, k_packed_d, nullptr, v_fp16_d, out_d,
            gqa_ratio, n_kv, k_bits, 2, k_with_qjl, k_stride, 0,
            scale, rot_seed, jl_seed, duo_is_streaming_d, duo_sink_len, duo_window_len);
    } else if (v_with_qjl) {
        k_fattn_tq_qjl_decode<D, false, true><<<grid, block, 0, stream>>>(
            q_d, k_packed_d, v_packed_d, nullptr, out_d,
            gqa_ratio, n_kv, k_bits, v_bits, k_with_qjl, k_stride, v_stride,
            scale, rot_seed, jl_seed, duo_is_streaming_d, duo_sink_len, duo_window_len);
    } else {
        k_fattn_tq_qjl_decode<D, false, false><<<grid, block, 0, stream>>>(
            q_d, k_packed_d, v_packed_d, nullptr, out_d,
            gqa_ratio, n_kv, k_bits, v_bits, k_with_qjl, k_stride, v_stride,
            scale, rot_seed, jl_seed, duo_is_streaming_d, duo_sink_len, duo_window_len);
    }

    return cudaGetLastError() == cudaSuccess;
}

} // namespace

GGML_BACKEND_API bool ggml_cuda_fattn_tq_qjl_decode(
        cudaStream_t    stream,
        const float   * q_d,
        const uint8_t * k_packed_d,
        const uint8_t * v_packed_d,
        const half    * v_fp16_d,
        float         * out_d,
        int32_t         n_head_q,
        int32_t         n_head_kv,
        int32_t         n_kv,
        int32_t         d,
        int32_t         k_bits,
        int32_t         v_bits,
        bool            k_with_qjl,
        bool            v_with_qjl,
        float           scale,
        uint64_t        rot_seed,
        uint64_t        jl_seed,
        const uint8_t * duo_is_streaming_d,
        int32_t         duo_sink_len,
        int32_t         duo_window_len) {
    if (q_d == nullptr || out_d == nullptr ||
        n_head_q <= 0 || n_head_kv <= 0 || (n_head_q % n_head_kv) != 0 || n_kv < 0) {
        return false;
    }
    if (d != 64 && d != 128 && d != 256) {
        return false;
    }

    const size_t k_stride = tq_qjl_vec_bytes_host(d, k_bits, k_with_qjl);
    if (k_stride == 0) {
        return false;
    }

    size_t v_stride = 0;
    if (v_packed_d != nullptr) {
        v_stride = tq_qjl_vec_bytes_host(d, v_bits, v_with_qjl);
        if (v_stride == 0) {
            return false;
        }
    } else if (v_fp16_d == nullptr) {
        return false;
    }

    if (n_kv == 0) {
        return cudaMemsetAsync(out_d, 0, (size_t) n_head_q * (size_t) d * sizeof(float), stream) == cudaSuccess;
    }
    if (k_packed_d == nullptr) {
        return false;
    }

    const int32_t gqa_ratio = n_head_q / n_head_kv;

    switch (d) {
        case 64:
            return launch_fattn_tq_qjl_decode_dim<64>(
                stream, q_d, k_packed_d, v_packed_d, v_fp16_d, out_d,
                n_head_q, gqa_ratio, n_kv, k_bits, v_bits, k_with_qjl, v_with_qjl,
                k_stride, v_stride, scale, rot_seed, jl_seed,
                duo_is_streaming_d, duo_sink_len, duo_window_len);
        case 128:
            return launch_fattn_tq_qjl_decode_dim<128>(
                stream, q_d, k_packed_d, v_packed_d, v_fp16_d, out_d,
                n_head_q, gqa_ratio, n_kv, k_bits, v_bits, k_with_qjl, v_with_qjl,
                k_stride, v_stride, scale, rot_seed, jl_seed,
                duo_is_streaming_d, duo_sink_len, duo_window_len);
        case 256:
            return launch_fattn_tq_qjl_decode_dim<256>(
                stream, q_d, k_packed_d, v_packed_d, v_fp16_d, out_d,
                n_head_q, gqa_ratio, n_kv, k_bits, v_bits, k_with_qjl, v_with_qjl,
                k_stride, v_stride, scale, rot_seed, jl_seed,
                duo_is_streaming_d, duo_sink_len, duo_window_len);
        default:
            return false;
    }
}

// =================================================================================================
// Part 2: Native RDNA 3.5 (`gfx1151`) D=256 Split-Tile WMMA FlashAttention Prefill Kernel
//
// Directly executes `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` on gfx11xx (NO rocWMMA library).
// Splits D=256 into two 128-wide sub-tiles (`d_half = 0, 128`):
//   - Q @ K^T: 16x16x16 WMMA across all 16 K-steps (8 steps per d_half) for B_KV=32 (2x 16-KV tiles)
//   - Online softmax per query row with a single xor-16 lane shuffle (zero shared mem for P!)
//   - P @ V:   16x16x16 WMMA accumulating FP32 O_lo[0..127] and O_hi[128..255] with exact rescaling
//   - Full causal/arbitrary mask, GQA, ALiBi, logit softcap, 1D sinks, and optional LSE support
//
// On non-gfx11xx GPUs (NVIDIA CUDA or AMD RDNA4/CDNA), executes a lane-identical portable fallback
// that preserves the exact same RDNA 3.5 fragment algebra so tests verify every index & shuffle.
// =================================================================================================

namespace {

struct alignas(16) tq_wmma_f16_frag {
    half x[16];
};

// Hardware RDNA 3 / 3.5 wave32 WMMA:
//   acc[l] += sum_{k=0..15} A[2*l + half_id, k] * B[lane_i, k],  l in 0..7
// where lane `lane` (`lane_i = lane & 15`, `half_id = lane >> 4`) provides
// `a.x[0..15] = A[lane_i, 0..15]` and `b.x[0..15] = B[lane_i, 0..15]`.
static __device__ __forceinline__ void tq_wmma_f32_16x16x16_f16(
        float (&acc)[8],
        const tq_wmma_f16_frag & a,
        const tq_wmma_f16_frag & b,
        int lane) {
#if defined(GGML_USE_HIP) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
    GGML_UNUSED(lane);
    using halfx16_t = __attribute__((ext_vector_type(16))) _Float16;
    using floatx8_t = __attribute__((ext_vector_type(8))) float;
    halfx16_t a_v;
    halfx16_t b_v;
    floatx8_t c_v;
    memcpy(&a_v, a.x, sizeof(a_v));
    memcpy(&b_v, b.x, sizeof(b_v));
    memcpy(&c_v, acc, sizeof(c_v));
    c_v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_v, b_v, c_v);
    memcpy(acc, &c_v, sizeof(c_v));
#else
    const int half_id = (lane >> 4) & 1;
    float bf[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        bf[k] = __half2float(b.x[k]);
    }
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        const int src_lane = (l << 1) | half_id;
        float sum = acc[l];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float ak = __shfl_sync(GGML_CUDA_FULL_THREAD_MASK, __half2float(a.x[k]), src_lane, 32);
            sum = fmaf(ak, bf[k], sum);
        }
        acc[l] = sum;
    }
#endif
}

template <int N_WARPS>
__launch_bounds__(N_WARPS * 32)
static __global__ void k_fattn_rdna35_d256_wmma(
        const char  * __restrict__ Q,
        const char  * __restrict__ K,
        const char  * __restrict__ V,
        const char  * __restrict__ mask,
        const float * __restrict__ sinks,
        float       * __restrict__ dst,
        float       * __restrict__ dst_lse,
        const float                scale,
        const float                max_bias,
        const float                m0,
        const float                m1,
        const uint32_t             n_head_log2,
        const float                logit_softcap,
        const int32_t              n_q,
        const int32_t              n_head_q,
        const int32_t              n_kv,
        const int32_t              n_head_kv,
        const size_t               nb01,
        const size_t               nb02,
        const size_t               nb03,
        const size_t               nb11,
        const size_t               nb12,
        const size_t               nb13,
        const size_t               nb21,
        const size_t               nb22,
        const size_t               nb23,
        const int32_t              ne33,
        const size_t               nb31,
        const size_t               nb33) {
    constexpr int D         = 256;
    constexpr int D_HALF    = 128;
    constexpr int B_Q       = N_WARPS * 16;
    constexpr int B_KV      = 32;
    constexpr int N_THREADS = N_WARPS * 32;
    constexpr int Q_STRIDE  = 264; // 256 + 8 half padding (16-byte aligned, bank-conflict free)
    constexpr int K_STRIDE  = 136; // 128 + 8 half padding (16-byte aligned)
    constexpr int VT_STRIDE = 40;  // 32  + 8 half padding (16-byte aligned)

    __shared__ union {
        half  Q[B_Q][Q_STRIDE];
        float O[B_Q][D_HALF];
    } s_qo;

    __shared__ union {
        half K[B_KV][K_STRIDE];
        half VT[D_HALF][VT_STRIDE];
    } s_kv;

    __shared__ int s_any_valid;

    const int q_block = (int) blockIdx.x * B_Q;
    const int head_q  = (int) blockIdx.y;
    const int seq     = (int) blockIdx.z;
    const int gqa_ratio = n_head_q / n_head_kv;
    const int head_kv = head_q / gqa_ratio;

    const int tid     = (int) threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int lane_i  = lane & 15;
    const int half_id = lane >> 4;

    const int q_warp  = warp_id * 16;
    const int q_glob  = q_block + q_warp + lane_i;

    const char * Q_h = Q + (size_t) seq * nb03 + (size_t) head_q  * nb02;
    const char * K_h = K + (size_t) seq * nb13 + (size_t) head_kv * nb12;
    const char * V_h = V + (size_t) seq * nb23 + (size_t) head_kv * nb22;
    const char * M_s = mask ? (mask + (size_t) (seq % ne33) * nb33) : nullptr;
    const half * mask_q = (M_s && q_glob < n_q)
        ? (const half *) (M_s + (size_t) q_glob * nb31)
        : nullptr;

    const float slope = get_alibi_slope(max_bias, (uint32_t) head_q, n_head_log2, m0, m1);

    // -------------------------------------------------------------------------
    // Prologue: load Q tile [B_Q, 256] (FP32 * scale -> FP16) into shared memory
    // -------------------------------------------------------------------------
    for (int idx = tid; idx < B_Q * (D / 2); idx += N_THREADS) {
        const int qr  = idx >> 7;        // 0..B_Q-1
        const int dc2 = idx & 127;       // 0..127 (half2 index)
        const int qg  = q_block + qr;
        half2 qh2 = make_half2(0.0f, 0.0f);
        if (qg < n_q) {
            const float * qp = (const float *) (Q_h + (size_t) qg * nb01);
            qh2 = make_half2(qp[2 * dc2 + 0] * scale, qp[2 * dc2 + 1] * scale);
        }
        ((half2 *) &s_qo.Q[qr][0])[dc2] = qh2;
    }
    __syncthreads();

    // Per-lane online softmax & split D=256 FP32 output accumulators
    // Each lane owns ONE query `q = q_warp + lane_i`, with 8 dims per 16-wide chunk.
    float m_q = -INFINITY;
    float l_q = 0.0f;
    float O_lo[8][8]; // dims [0..127]
    float O_hi[8][8]; // dims [128..255]
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            O_lo[c][l] = 0.0f;
            O_hi[c][l] = 0.0f;
        }
    }

    // -------------------------------------------------------------------------
    // Main FlashAttention KV tile loop (B_KV = 32 tokens per step)
    // -------------------------------------------------------------------------
    for (int kv0 = 0; kv0 < n_kv; kv0 += B_KV) {
        // Optional exact mask early-out for fully-masked KV tiles (e.g. causal upper triangle)
        if (M_s != nullptr) {
            if (tid == 0) {
                s_any_valid = 0;
            }
            __syncthreads();

            int local_valid = 0;
            const int kv_end = (kv0 + B_KV < n_kv) ? (kv0 + B_KV) : n_kv;
            const int q_end  = (q_block + B_Q < n_q) ? (q_block + B_Q) : n_q;
            const int n_q_tile  = q_end - q_block;
            const int n_kv_tile = kv_end - kv0;
            const int total_m   = n_q_tile * n_kv_tile;
            for (int mi = tid; mi < total_m; mi += N_THREADS) {
                const int qr = mi / n_kv_tile;
                const int kr = mi - qr * n_kv_tile;
                const half * mp = (const half *) (M_s + (size_t) (q_block + qr) * nb31);
                if (__half2float(mp[kv0 + kr]) > -1e20f) {
                    local_valid = 1;
                    break;
                }
            }
            if (__any_sync(GGML_CUDA_FULL_THREAD_MASK, local_valid) && lane == 0) {
                atomicOr(&s_any_valid, 1);
            }
            __syncthreads();
            if (s_any_valid == 0) {
                continue;
            }
        }

        // ---------------------------------------------------------------------
        // Step A: Q @ K^T via split-tile (d_half = 0, 128) 16x16x16 WMMA
        // ---------------------------------------------------------------------
        float S0[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        float S1[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

        for (int d_half = 0; d_half < D; d_half += D_HALF) {
            // Load K[kv0..kv0+31, d_half..d_half+127] into s_kv.K[32][136]
            for (int idx = tid; idx < B_KV * (D_HALF / 2); idx += N_THREADS) {
                const int kv_loc = idx >> 6; // 0..31
                const int d2_loc = idx & 63; // 0..63
                const int kv_g   = kv0 + kv_loc;
                half2 kv2 = make_half2(0.0f, 0.0f);
                if (kv_g < n_kv) {
                    const half2 * kp2 = (const half2 *) (K_h + (size_t) kv_g * nb11) + (d_half >> 1);
                    kv2 = kp2[d2_loc];
                }
                ((half2 *) &s_kv.K[kv_loc][0])[d2_loc] = kv2;
            }
            __syncthreads();

            // 8 K-steps of 16 across this 128-wide half (16 total K-steps for D=256)
            for (int kd = 0; kd < D_HALF; kd += 16) {
                tq_wmma_f16_frag q_frag;
                tq_wmma_f16_frag k_frag;
                memcpy(q_frag.x, &s_qo.Q[q_warp + lane_i][d_half + kd], sizeof(q_frag.x));
                memcpy(k_frag.x, &s_kv.K[ 0 + lane_i][kd],              sizeof(k_frag.x));
                tq_wmma_f32_16x16x16_f16(S0, k_frag, q_frag, lane);

                memcpy(k_frag.x, &s_kv.K[16 + lane_i][kd],              sizeof(k_frag.x));
                tq_wmma_f32_16x16x16_f16(S1, k_frag, q_frag, lane);
            }
            __syncthreads();
        }

        // ---------------------------------------------------------------------
        // Step B: Softcap, ALiBi/mask, online softmax & O_lo/O_hi rescaling
        // ---------------------------------------------------------------------
        float tile_max = -INFINITY;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int kv_idx0 = kv0 + (l << 1) + half_id;
            const int kv_idx1 = kv_idx0 + 16;

            if (logit_softcap != 0.0f) {
                S0[l] = logit_softcap * tanhf(S0[l]);
                S1[l] = logit_softcap * tanhf(S1[l]);
            }

            if (kv_idx0 < n_kv) {
                if (mask_q != nullptr) {
                    S0[l] += slope * __half2float(mask_q[kv_idx0]);
                }
            } else {
                S0[l] = -INFINITY;
            }

            if (kv_idx1 < n_kv) {
                if (mask_q != nullptr) {
                    S1[l] += slope * __half2float(mask_q[kv_idx1]);
                }
            } else {
                S1[l] = -INFINITY;
            }

            tile_max = fmaxf(tile_max, fmaxf(S0[l], S1[l]));
        }

        // Exact max across both half-warps holding query `q = lane_i` (1 shuffle!)
        tile_max = fmaxf(tile_max, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, tile_max, 16, 32));

        float P0[8];
        float P1[8];
        const bool tile_valid = (tile_max > -1e30f);
        const float m_new = tile_valid ? fmaxf(m_q, tile_max) : m_q;
        const float alpha = (tile_valid && l_q > 0.0f) ? expf(m_q - m_new) : (tile_valid ? 0.0f : 1.0f);

        float p_sum = 0.0f;
        if (tile_valid) {
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float e0 = (S0[l] > -1e30f) ? expf(S0[l] - m_new) : 0.0f;
                const float e1 = (S1[l] > -1e30f) ? expf(S1[l] - m_new) : 0.0f;
                P0[l] = e0;
                P1[l] = e1;
                p_sum += e0 + e1;
            }
        } else {
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                P0[l] = 0.0f;
                P1[l] = 0.0f;
            }
        }
        // Unconditional warp shuffle (required by NVIDIA SM70+/SM120 Independent Thread Scheduling).
        p_sum += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, p_sum, 16, 32);

        if (tile_valid) {
            l_q = fmaf(l_q, alpha, p_sum);
            m_q = m_new;

            if (alpha != 1.0f) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        O_lo[c][l] *= alpha;
                        O_hi[c][l] *= alpha;
                    }
                }
            }
        }

        // ---------------------------------------------------------------------
        // Step C: Build mirrored FP16 P fragments in registers (zero shared mem!)
        // ---------------------------------------------------------------------
        tq_wmma_f16_frag p_frag0;
        tq_wmma_f16_frag p_frag1;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const float mine0  = P0[l];
            const float other0 = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, mine0, 16, 32);
            const float even0  = (half_id == 0) ? mine0 : other0;
            const float odd0   = (half_id == 0) ? other0 : mine0;
            p_frag0.x[2 * l + 0] = __float2half(even0);
            p_frag0.x[2 * l + 1] = __float2half(odd0);

            const float mine1  = P1[l];
            const float other1 = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, mine1, 16, 32);
            const float even1  = (half_id == 0) ? mine1 : other1;
            const float odd1   = (half_id == 0) ? other1 : mine1;
            p_frag1.x[2 * l + 0] = __float2half(even1);
            p_frag1.x[2 * l + 1] = __float2half(odd1);
        }

        // ---------------------------------------------------------------------
        // Step D: P @ V via split-tile (d_half = 0 -> O_lo, d_half = 128 -> O_hi)
        // ---------------------------------------------------------------------
        // Sub-tile 0: V[kv0..kv0+31, 0..127] -> O_lo
        for (int idx = tid; idx < B_KV * (D_HALF / 2); idx += N_THREADS) {
            const int kv_loc = idx >> 6; // 0..31
            const int d2_loc = idx & 63; // 0..63
            const int kv_g   = kv0 + kv_loc;
            half2 vv2 = make_half2(0.0f, 0.0f);
            if (kv_g < n_kv) {
                const half2 * vp2 = (const half2 *) (V_h + (size_t) kv_g * nb21);
                vv2 = vp2[d2_loc];
            }
            s_kv.VT[2 * d2_loc + 0][kv_loc] = __low2half(vv2);
            s_kv.VT[2 * d2_loc + 1][kv_loc] = __high2half(vv2);
        }
        __syncthreads();

        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            tq_wmma_f16_frag v_frag;
            memcpy(v_frag.x, &s_kv.VT[c * 16 + lane_i][ 0], sizeof(v_frag.x));
            tq_wmma_f32_16x16x16_f16(O_lo[c], v_frag, p_frag0, lane);

            memcpy(v_frag.x, &s_kv.VT[c * 16 + lane_i][16], sizeof(v_frag.x));
            tq_wmma_f32_16x16x16_f16(O_lo[c], v_frag, p_frag1, lane);
        }
        __syncthreads();

        // Sub-tile 1: V[kv0..kv0+31, 128..255] -> O_hi
        for (int idx = tid; idx < B_KV * (D_HALF / 2); idx += N_THREADS) {
            const int kv_loc = idx >> 6; // 0..31
            const int d2_loc = idx & 63; // 0..63
            const int kv_g   = kv0 + kv_loc;
            half2 vv2 = make_half2(0.0f, 0.0f);
            if (kv_g < n_kv) {
                const half2 * vp2 = (const half2 *) (V_h + (size_t) kv_g * nb21) + (D_HALF >> 1);
                vv2 = vp2[d2_loc];
            }
            s_kv.VT[2 * d2_loc + 0][kv_loc] = __low2half(vv2);
            s_kv.VT[2 * d2_loc + 1][kv_loc] = __high2half(vv2);
        }
        __syncthreads();

        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            tq_wmma_f16_frag v_frag;
            memcpy(v_frag.x, &s_kv.VT[c * 16 + lane_i][ 0], sizeof(v_frag.x));
            tq_wmma_f32_16x16x16_f16(O_hi[c], v_frag, p_frag0, lane);

            memcpy(v_frag.x, &s_kv.VT[c * 16 + lane_i][16], sizeof(v_frag.x));
            tq_wmma_f32_16x16x16_f16(O_hi[c], v_frag, p_frag1, lane);
        }
        __syncthreads();
    }

    // -------------------------------------------------------------------------
    // Epilogue: optional 1D attention sink, normalize, coalesced store to dst
    // -------------------------------------------------------------------------
    if (sinks != nullptr) {
        const float sink  = sinks[head_q];
        const float m_new = fmaxf(m_q, sink);
        const float alpha = (l_q > 0.0f) ? expf(m_q - m_new) : 0.0f;
        l_q = fmaf(l_q, alpha, expf(sink - m_new));
        m_q = m_new;
        if (alpha != 1.0f) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    O_lo[c][l] *= alpha;
                    O_hi[c][l] *= alpha;
                }
            }
        }
    }

    const float inv_l = (l_q > 0.0f) ? (1.0f / l_q) : 0.0f;

    if (dst_lse != nullptr && half_id == 0 && q_glob < n_q) {
        const size_t j_dst = ((size_t) seq * (size_t) n_q + (size_t) q_glob) * (size_t) n_head_q + (size_t) head_q;
        dst_lse[j_dst] = (l_q > 0.0f) ? (m_q + logf(l_q)) : -INFINITY;
    }

    // Stage O_lo [0..127] through s_qo.O for coalesced float4 global writes
    __syncthreads();
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            s_qo.O[q_warp + lane_i][c * 16 + (l << 1) + half_id] = O_lo[c][l] * inv_l;
        }
    }
    __syncthreads();

    for (int idx = tid; idx < B_Q * (D_HALF / 4); idx += N_THREADS) {
        const int qr = idx >> 5; // 0..B_Q-1 (32 float4s per 128 floats)
        const int d4 = idx & 31; // 0..31
        const int qg = q_block + qr;
        if (qg < n_q) {
            const size_t j_dst = ((size_t) seq * (size_t) n_q + (size_t) qg) * (size_t) n_head_q + (size_t) head_q;
            ((float4 *) (dst + j_dst * D))[d4] = ((const float4 *) &s_qo.O[qr][0])[d4];
        }
    }

    // Stage O_hi [128..255] through s_qo.O for coalesced float4 global writes
    __syncthreads();
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            s_qo.O[q_warp + lane_i][c * 16 + (l << 1) + half_id] = O_hi[c][l] * inv_l;
        }
    }
    __syncthreads();

    for (int idx = tid; idx < B_Q * (D_HALF / 4); idx += N_THREADS) {
        const int qr = idx >> 5;
        const int d4 = idx & 31;
        const int qg = q_block + qr;
        if (qg < n_q) {
            const size_t j_dst = ((size_t) seq * (size_t) n_q + (size_t) qg) * (size_t) n_head_q + (size_t) head_q;
            ((float4 *) (dst + j_dst * D + D_HALF))[d4] = ((const float4 *) &s_qo.O[qr][0])[d4];
        }
    }
}

} // namespace

bool ggml_cuda_fattn_rdna35_d256_wmma(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (dst == nullptr) {
        return false;
    }

    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * lse   = dst->src[5];

    if (Q == nullptr || K == nullptr || V == nullptr) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (Q->ne[0] != 256 || K->ne[0] != 256 || V->ne[0] != 256 || dst->ne[0] != 256) {
        return false;
    }
    if (Q->nb[0] != sizeof(float) || K->nb[0] != sizeof(half) || V->nb[0] != sizeof(half) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (K->ne[1] != V->ne[1] || K->ne[2] != V->ne[2] || K->ne[3] != V->ne[3] || Q->ne[3] != K->ne[3]) {
        return false;
    }
    if (Q->ne[1] <= 0 || K->ne[1] <= 0 || K->ne[2] <= 0 || (Q->ne[2] % K->ne[2]) != 0) {
        return false;
    }
    if (dst->ne[1] != Q->ne[2] || dst->ne[2] != Q->ne[1] || dst->ne[3] != Q->ne[3]) {
        return false;
    }
    if (mask != nullptr) {
        if (mask->type != GGML_TYPE_F16 || mask->nb[0] != sizeof(half) ||
            mask->ne[0] < K->ne[1] || mask->ne[1] < Q->ne[1] || mask->ne[2] != 1) {
            return false;
        }
    }
    if (sinks != nullptr) {
        if (sinks->type != GGML_TYPE_F32 || sinks->nb[0] != sizeof(float) ||
            sinks->ne[0] != Q->ne[2] || sinks->ne[1] != 1 || sinks->ne[2] != 1 || sinks->ne[3] != 1) {
            return false;
        }
    }
    if (lse != nullptr) {
        if (lse->type != GGML_TYPE_F32 || !ggml_is_contiguous(lse) ||
            ggml_nelements(lse) < Q->ne[1] * Q->ne[2] * Q->ne[3]) {
            return false;
        }
    }
    // Vectorized half2 K/V loads and float4 dst stores require 4-byte / 16-byte alignment.
    if ((((uintptr_t) K->data) & 3U) != 0U ||
        (K->nb[1] & 3U) != 0U || (K->nb[2] & 3U) != 0U || (K->nb[3] & 3U) != 0U ||
        (((uintptr_t) V->data) & 3U) != 0U ||
        (V->nb[1] & 3U) != 0U || (V->nb[2] & 3U) != 0U || (V->nb[3] & 3U) != 0U ||
        (((uintptr_t) dst->data) & 15U) != 0U) {
        return false;
    }

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = (uint32_t) Q->ne[2];
    const uint32_t n_head_log2 = 1U << (uint32_t) floorf(log2f((float) n_head));
    const float m0 = powf(2.0f, -(max_bias)        / (float) n_head_log2);
    const float m1 = powf(2.0f, -(max_bias * 0.5f) / (float) n_head_log2);

    const int32_t n_q       = (int32_t) Q->ne[1];
    const int32_t n_head_q  = (int32_t) Q->ne[2];
    const int32_t n_batch   = (int32_t) Q->ne[3];
    const int32_t n_kv      = (int32_t) K->ne[1];
    const int32_t n_head_kv = (int32_t) K->ne[2];

    cudaStream_t stream = ctx.stream();
    float * dst_lse = lse ? (float *) lse->data : nullptr;

    auto launch = [&](auto n_warps_tag) {
        constexpr int NW  = decltype(n_warps_tag)::value;
        constexpr int B_Q = NW * 16;
        const dim3 grid((unsigned int) ((n_q + B_Q - 1) / B_Q), (unsigned int) n_head_q, (unsigned int) n_batch);
        const dim3 block((unsigned int) (NW * 32), 1U, 1U);
        k_fattn_rdna35_d256_wmma<NW><<<grid, block, 0, stream>>>(
            (const char *) Q->data,
            (const char *) K->data,
            (const char *) V->data,
            mask ? (const char *) mask->data : nullptr,
            sinks ? (const float *) sinks->data : nullptr,
            (float *) dst->data,
            dst_lse,
            scale, max_bias, m0, m1, n_head_log2, logit_softcap,
            n_q, n_head_q, n_kv, n_head_kv,
            Q->nb[1], Q->nb[2], Q->nb[3],
            K->nb[1], K->nb[2], K->nb[3],
            V->nb[1], V->nb[2], V->nb[3],
            mask ? (int32_t) mask->ne[3] : 1,
            mask ? mask->nb[1] : 0U,
            mask ? mask->nb[3] : 0U);
    };

    if (n_q <= 16) {
        launch(std::integral_constant<int, 1>{});
    } else if (n_q <= 32) {
        launch(std::integral_constant<int, 2>{});
    } else {
        launch(std::integral_constant<int, 4>{});
    }

    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }
    return true;
}
