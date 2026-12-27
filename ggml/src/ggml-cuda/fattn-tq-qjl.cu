#include "fattn.cuh"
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

// =================================================================================================
// Part 3: Graph-Native GGML KV-Cache Compression (OSCAR2 / TQ2_QJL / TQ3_QJL) + 2KB Token (CUDA)
//   - Warp-32 FWHT-128 pack for GGML_OP_SET_ROWS (exact parity with CPU & KILN)
//   - Copy & F16/F32 dequant for GGML_OP_CPY
//   - Fused 8-warp decode for GGML_OP_FLASH_ATTN_EXT (DK==DV in {128, 256}, mixed K/V, F16 exact
//     sink+recent bypass) + GPU F16 dequant handoff to Tensor-Core MMA FlashAttention on prefill
//   - Native GGML_OP_KV_2KB_ENCODE & GGML_OP_KV_2KB_ATTN (prefill & decode, F16 exact bypass)
// =================================================================================================

namespace {

constexpr uint64_t kKvcTqRotSeed = 0x5451325f524f5431ULL; // GGML_KV_TQ_ROT_SEED
constexpr uint64_t kKvcTqJlSeed  = 0x5451325f514a4c31ULL; // GGML_KV_TQ_JL_SEED
constexpr float    kKvcInvSqrt128 = 0.08838834764831844f;
constexpr float    kKvcSqrt128    = 11.313708498984761f;
constexpr float    kKvcLog2E      = 1.4426950408889634f;

static __device__ __forceinline__ float kvc_shfl_xor_f32(float v, int mask) {
#if defined(GGML_USE_HIP)
    return __shfl_xor(v, mask);
#else
    return __shfl_xor_sync(0xffffffffU, v, mask);
#endif
}

static __device__ __forceinline__ uint32_t kvc_shfl_xor_u32(uint32_t v, int mask) {
#if defined(GGML_USE_HIP)
    return __shfl_xor(v, mask);
#else
    return __shfl_xor_sync(0xffffffffU, v, mask);
#endif
}

static __device__ __forceinline__ float kvc_warp32_sum(float v) {
    v += kvc_shfl_xor_f32(v, 16);
    v += kvc_shfl_xor_f32(v, 8);
    v += kvc_shfl_xor_f32(v, 4);
    v += kvc_shfl_xor_f32(v, 2);
    v += kvc_shfl_xor_f32(v, 1);
    return v;
}

static __device__ __forceinline__ float kvc_warp32_max(float v) {
    v = fmaxf(v, kvc_shfl_xor_f32(v, 16));
    v = fmaxf(v, kvc_shfl_xor_f32(v, 8));
    v = fmaxf(v, kvc_shfl_xor_f32(v, 4));
    v = fmaxf(v, kvc_shfl_xor_f32(v, 2));
    v = fmaxf(v, kvc_shfl_xor_f32(v, 1));
    return v;
}

static __device__ __forceinline__ void kvc_fwht128_warp(float * buf, int lane) {
    #pragma unroll
    for (int len = 1; len < 128; len <<= 1) {
        #pragma unroll
        for (int p = 0; p < 64; p += 32) {
            const int idx  = p + lane;
            const int blk  = idx / len;
            const int j    = idx - blk * len;
            const int i0   = blk * (len << 1) + j;
            const int i1   = i0 + len;
            const float a  = buf[i0];
            const float b  = buf[i1];
            buf[i0] = a + b;
            buf[i1] = a - b;
        }
        __syncwarp();
    }
}

static __device__ __forceinline__ void kvc_store_f16_le(uint8_t * p, float v) {
    const float clamped = fminf(65504.0f, fmaxf(-65504.0f, v));
    const half h = __float2half(clamped);
    uint16_t u = 0;
    memcpy(&u, &h, sizeof(u));
    p[0] = (uint8_t) (u & 0xffU);
    p[1] = (uint8_t) ((u >> 8) & 0xffU);
}

static __device__ __forceinline__ uint32_t kvc_tq2_quant(float z) {
    uint32_t q = 0;
    q += (z >= -0.981599f) ? 1U : 0U;
    q += (z >=  0.0f)      ? 1U : 0U;
    q += (z >=  0.981599f) ? 1U : 0U;
    return q;
}

static __device__ __forceinline__ uint32_t kvc_tq3_quant(float z) {
    uint32_t q = 0;
    q += (z >= -1.747927f) ? 1U : 0U;
    q += (z >= -1.049957f) ? 1U : 0U;
    q += (z >= -0.500550f) ? 1U : 0U;
    q += (z >=  0.0f)      ? 1U : 0U;
    q += (z >=  0.500550f) ? 1U : 0U;
    q += (z >=  1.049957f) ? 1U : 0U;
    q += (z >=  1.747927f) ? 1U : 0U;
    return q;
}

static __device__ __forceinline__ void kvc_pack_block128(
        const float * x_in, uint8_t * dst, int mode, int lane, float * sh_u, float * sh_r) {
    const int base = lane * 4;
    if (mode == 0) {
        // OSCAR2 (36 B/128): FWHT-128 + clip_sigma=2.15 + INT2
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            sh_u[base + k] = x_in[k];
        }
        __syncwarp();
        kvc_fwht128_warp(sh_u, lane);
        float v[4];
        float s1 = 0.0f, s2 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            v[k] = sh_u[base + k] * kKvcInvSqrt128;
            s1 += v[k];
            s2 += v[k] * v[k];
        }
        const float mean  = kvc_warp32_sum(s1) * (1.0f / 128.0f);
        const float ex2   = kvc_warp32_sum(s2) * (1.0f / 128.0f);
        const float sd    = sqrtf(fmaxf(0.0f, ex2 - mean * mean));
        const float lo    = mean - 2.15f * sd;
        const float hi    = mean + 2.15f * sd;
        const float scale = fmaxf(0.0f, hi - lo) * (1.0f / 3.0f);
        const half hs     = __float2half(fminf(65504.0f, fmaxf(-65504.0f, scale)));
        const half hz     = __float2half(fminf(65504.0f, fmaxf(-65504.0f, lo)));
        const float rs    = __half2float(hs);
        const float rz    = __half2float(hz);
        if (lane == 0) {
            uint16_t us = 0, uz = 0;
            memcpy(&us, &hs, 2);
            memcpy(&uz, &hz, 2);
            dst[0] = (uint8_t) (us & 0xffU);
            dst[1] = (uint8_t) ((us >> 8) & 0xffU);
            dst[2] = (uint8_t) (uz & 0xffU);
            dst[3] = (uint8_t) ((uz >> 8) & 0xffU);
        }
        const float inv_s = (rs > 1e-30f) ? (1.0f / rs) : 0.0f;
        uint32_t packed = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float qf = rintf((v[k] - rz) * inv_s);
            const uint32_t qi = (uint32_t) fminf(3.0f, fmaxf(0.0f, qf));
            packed |= (qi << (k * 2));
        }
        dst[4 + lane] = (uint8_t) packed;
        return;
    }

    // TQ2_QJL (mode==1, 52 B) or TQ3_QJL (mode==2, 68 B)
    float n2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        n2 += x_in[k] * x_in[k];
    }
    const float norm_x = sqrtf(kvc_warp32_sum(n2));
    if (norm_x <= 0.0f) {
        const int blk_bytes = (mode == 2) ? 68 : 52;
        for (int i = lane; i < blk_bytes; i += 32) {
            dst[i] = 0;
        }
        return;
    }

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        sh_u[base + k] = x_in[k] * tq_sign_at(base + k, kKvcTqRotSeed);
    }
    __syncwarp();
    kvc_fwht128_warp(sh_u, lane);

    const float inv_scale = kKvcInvSqrt128 / norm_x;
    float r2 = 0.0f;
    float res[4];
    if (mode == 1) {
        uint32_t packed = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float u = sh_u[base + k] * inv_scale;
            const uint32_t q = kvc_tq2_quant(u * kKvcSqrt128);
            packed |= (q << (k * 2));
            res[k] = u - tq_centroid_2bit(q) * kKvcInvSqrt128;
            r2 += res[k] * res[k];
        }
        dst[4 + lane] = (uint8_t) packed;
    } else {
        uint32_t q12 = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float u = sh_u[base + k] * inv_scale;
            const uint32_t q = kvc_tq3_quant(u * kKvcSqrt128);
            q12 |= (q << (k * 3));
            res[k] = u - tq_centroid_3bit(q) * kKvcInvSqrt128;
            r2 += res[k] * res[k];
        }
        const uint32_t peer = kvc_shfl_xor_u32(q12, 1);
        if ((lane & 1) == 0) {
            const uint32_t w24 = q12 | (peer << 12);
            const int off = 4 + (lane >> 1) * 3;
            dst[off + 0] = (uint8_t) (w24 & 0xffU);
            dst[off + 1] = (uint8_t) ((w24 >> 8) & 0xffU);
            dst[off + 2] = (uint8_t) ((w24 >> 16) & 0xffU);
        }
    }

    const float norm_r = sqrtf(kvc_warp32_sum(r2));
    if (lane == 0) {
        kvc_store_f16_le(dst + 0, norm_x);
        kvc_store_f16_le(dst + 2, norm_r);
    }

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        sh_r[base + k] = res[k] * tq_sign_at(base + k, kKvcTqJlSeed);
    }
    __syncwarp();
    kvc_fwht128_warp(sh_r, lane);

    uint32_t s4 = 0;
    if (norm_r > 0.0f) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (sh_r[base + k] >= 0.0f) {
                s4 |= (1U << k);
            }
        }
    }
    const uint32_t peer_s = kvc_shfl_xor_u32(s4, 1);
    if ((lane & 1) == 0) {
        const int qjl_off = (mode == 2) ? 52 : 36;
        dst[qjl_off + (lane >> 1)] = (uint8_t) (s4 | (peer_s << 4));
    }
}

static __device__ __forceinline__ void kvc_dequant_block128(
        const uint8_t * src, float * out4, int mode, int is_key, int lane, float * sh_u, float * sh_r) {
    const int base = lane * 4;
    const uint16_t u0 = (uint16_t) ((uint16_t) src[0] | ((uint16_t) src[1] << 8));
    const uint16_t u1 = (uint16_t) ((uint16_t) src[2] | ((uint16_t) src[3] << 8));
    if (((u0 & 0x7c00U) == 0x7c00U) || ((u1 & 0x7c00U) == 0x7c00U)) {
        out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
        return;
    }
    half h0, h1;
    memcpy(&h0, &u0, 2);
    memcpy(&h1, &u1, 2);
    const float f0 = __half2float(h0);
    const float f1 = __half2float(h1);

    if (mode == 0) {
        const uint8_t p = src[4 + lane];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            sh_u[base + k] = (float) ((p >> (k * 2)) & 3U) * f0 + f1;
        }
        __syncwarp();
        kvc_fwht128_warp(sh_u, lane);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            out4[k] = sh_u[base + k] * kKvcInvSqrt128;
        }
        return;
    }

    if (f0 == 0.0f) {
        out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
        return;
    }
    const float sc = f0 * kKvcInvSqrt128;
    if (mode == 1) {
        const uint8_t p = src[4 + lane];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            sh_u[base + k] = tq_centroid_2bit((p >> (k * 2)) & 3U) * sc;
        }
    } else {
        const int off = 4 + (lane >> 1) * 3;
        uint32_t w24 = (uint32_t) src[off] | ((uint32_t) src[off + 1] << 8) | ((uint32_t) src[off + 2] << 16);
        w24 >>= ((lane & 1) * 12);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            sh_u[base + k] = tq_centroid_3bit((w24 >> (k * 3)) & 7U) * sc;
        }
    }
    if (f1 != 0.0f) {
        const int qjl_off = (mode == 2) ? 52 : 36;
        const float qf = is_key ? (kTqSqrtPiOver2 / 128.0f) : (kTqSqrt2OverPi / 128.0f);
        const float rs = f0 * f1 * qf;
        const uint8_t sb = (src[qjl_off + (lane >> 1)] >> ((lane & 1) * 4)) & 0x0fU;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            sh_r[base + k] = ((sb >> k) & 1U) ? rs : -rs;
        }
        __syncwarp();
        kvc_fwht128_warp(sh_r, lane);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            sh_u[base + k] += sh_r[base + k] * tq_sign_at(base + k, kKvcTqJlSeed);
        }
    }
    __syncwarp();
    kvc_fwht128_warp(sh_u, lane);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        out4[k] = sh_u[base + k] * kKvcInvSqrt128 * tq_sign_at(base + k, kKvcTqRotSeed);
    }
}

static __device__ __forceinline__ float kvc_to_f32(float x)       { return x; }
static __device__ __forceinline__ float kvc_to_f32(nv_bfloat16 x) { return __bfloat162float(x); }
template <typename T> static __device__ __forceinline__ T kvc_from_f32(float x);
template <> __device__ __forceinline__ float kvc_from_f32<float>(float x) { return x; }
template <> __device__ __forceinline__ half  kvc_from_f32<half> (float x) { return __float2half(x); }

template <typename src_t, typename idx_t>
static __global__ void k_set_rows_kv_compress(
        const char * __restrict__ src0,
        const char * __restrict__ src1,
        uint8_t    * __restrict__ dst,
        int64_t ne01, int64_t ne02, int64_t dst_ne1,
        size_t nb01, size_t nb02, size_t nb03,
        size_t nb10, size_t nb11, size_t nb12,
        int64_t ne11, int64_t ne12,
        size_t nb1, size_t nb2, size_t nb3,
        int mode, int blk_bytes) {
    const int64_t r   = (int64_t) blockIdx.x;
    const int64_t blk = (int64_t) blockIdx.y;
    const int64_t i23 = (int64_t) blockIdx.z;
    const int64_t i3  = i23 / ne02;
    const int64_t i2  = i23 - i3 * ne02;
    const int lane    = threadIdx.x;

    const int64_t i11 = i2 % ne11;
    const int64_t i12 = i3 % ne12;
    const int64_t dst_row = (int64_t) (*(const idx_t *) (src1 + r * nb10 + i11 * nb11 + i12 * nb12));
    if (dst_row < 0 || dst_row >= dst_ne1) {
        return;
    }

    const src_t * xptr = (const src_t *) (src0 + r * nb01 + i2 * nb02 + i3 * nb03) + blk * 128 + lane * 4;
    float x4[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        x4[k] = kvc_to_f32(xptr[k]);
    }

    __shared__ float sh_u[128];
    __shared__ float sh_r[128];
    uint8_t * dptr = dst + dst_row * nb1 + i2 * nb2 + i3 * nb3 + blk * (size_t) blk_bytes;
    kvc_pack_block128(x4, dptr, mode, lane, sh_u, sh_r);
    (void) ne01;
}

static __global__ void k_cpy_kv_compress_same(
        const uint8_t * __restrict__ src, uint8_t * __restrict__ dst,
        int64_t n_blk, int64_t ne01, int64_t ne02, int64_t ne03,
        size_t nb01, size_t nb02, size_t nb03,
        size_t nb11, size_t nb12, size_t nb13,
        int blk_bytes) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total_blocks = n_blk * ne01 * ne02 * ne03;
    if (idx >= total_blocks) return;
    int64_t t = idx;
    const int64_t b  = t % n_blk; t /= n_blk;
    const int64_t i1 = t % ne01;  t /= ne01;
    const int64_t i2 = t % ne02;
    const int64_t i3 = t / ne02;
    const uint8_t * sp = src + i1 * nb01 + i2 * nb02 + i3 * nb03 + b * blk_bytes;
    uint8_t       * dp = dst + i1 * nb11 + i2 * nb12 + i3 * nb13 + b * blk_bytes;
    for (int k = 0; k < blk_bytes; ++k) dp[k] = sp[k];
}

template <typename dst_t>
static __global__ void k_dequant_kv_compress_4d(
        const uint8_t * __restrict__ src,
        char          * __restrict__ dst,
        const char    * __restrict__ exact,
        const int32_t * __restrict__ exact_map,
        int64_t ne1, int64_t ne2,
        size_t s_nb1, size_t s_nb2, size_t s_nb3,
        size_t d_nb1, size_t d_nb2, size_t d_nb3,
        size_t ex_nb1, size_t ex_nb2, size_t ex_nb3,
        int64_t ex_ne3, size_t em_nb1, int64_t em_ne1,
        int mode, int blk_bytes, int is_key) {
    const int64_t row = (int64_t) blockIdx.x;
    const int64_t blk = (int64_t) blockIdx.y;
    const int64_t i23 = (int64_t) blockIdx.z;
    const int64_t i3  = i23 / ne2;
    const int64_t i2  = i23 - i3 * ne2;
    const int lane    = threadIdx.x;

    dst_t * dp = (dst_t *) (dst + row * d_nb1 + i2 * d_nb2 + i3 * d_nb3) + blk * 128 + lane * 4;
    if (exact && exact_map) {
        const int32_t * em = (const int32_t *) ((const char *) exact_map + (i3 % em_ne1) * em_nb1);
        const int32_t slot = em[row];
        if (slot >= 0) {
            const half * ep = (const half *) (exact + (size_t) slot * ex_nb1 + i2 * ex_nb2 + (i3 % ex_ne3) * ex_nb3) + blk * 128 + lane * 4;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                dp[k] = kvc_from_f32<dst_t>(__half2float(ep[k]));
            }
            return;
        }
    }

    __shared__ float sh_u[128];
    __shared__ float sh_r[128];
    const uint8_t * sp = src + row * s_nb1 + i2 * s_nb2 + i3 * s_nb3 + blk * (size_t) blk_bytes;
    float out4[4];
    kvc_dequant_block128(sp, out4, mode, is_key, lane, sh_u, sh_r);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float v = fminf(65504.0f, fmaxf(-65504.0f, out4[k]));
        dp[k] = kvc_from_f32<dst_t>(v);
    }
    (void) ne1;
}

static __device__ __forceinline__ float2 kvc_load_half2_aligned(const uint8_t * p) {
    const uint32_t u32 = *(const uint32_t *) p;
    half2 h2;
    memcpy(&h2, &u32, sizeof(h2));
    return __half22float2(h2);
}

template <int N_BLK, int K_MODE_T, int V_MODE_T>
static __global__ void k_fattn_kv_compress_decode_split(
        const char    * __restrict__ q_ptr,
        const uint8_t * __restrict__ k_ptr,
        const uint8_t * __restrict__ v_ptr,
        const char    * __restrict__ mask_ptr,
        const char    * __restrict__ sinks_ptr,
        const char    * __restrict__ k_exact_ptr,
        const char    * __restrict__ v_exact_ptr,
        const char    * __restrict__ exact_map_ptr,
        char          * __restrict__ dst_ptr,
        float         * __restrict__ part_out_ptr,
        float2        * __restrict__ part_ml_ptr,
        int32_t N_KV, int32_t H_Q, int32_t gqa, float scale_log2e,
        int32_t n_splits,
        size_t q_nb2, size_t q_nb3,
        size_t k_nb1, size_t k_nb2, size_t k_nb3,
        size_t v_nb1, size_t v_nb2, size_t v_nb3,
        size_t m_nb2, size_t m_nb3, int32_t m_ne2, int32_t m_ne3,
        size_t dst_nb1, size_t dst_nb3,
        size_t sinks_nb0, size_t sinks_nb1, int32_t sinks_ne1,
        size_t k_ex_nb1, size_t k_ex_nb2, size_t k_ex_nb3, int32_t k_ex_ne3,
        size_t v_ex_nb1, size_t v_ex_nb2, size_t v_ex_nb3, int32_t v_ex_ne3,
        size_t emap_nb1, int32_t emap_ne1,
        int k_mode_rt, int v_mode_rt) {
    constexpr int D       = N_BLK * 128;
    constexpr int N_WARPS = 4;
    const int k_mode = (K_MODE_T >= 0) ? K_MODE_T : k_mode_rt;
    const int v_mode = (V_MODE_T >= 0) ? V_MODE_T : v_mode_rt;
    constexpr bool HAS_K_QJL = (K_MODE_T < 0 || K_MODE_T >= 1);
    constexpr bool HAS_V_QJL = (V_MODE_T < 0 || (V_MODE_T >= 1 && V_MODE_T <= 2));

    const int h_q      = blockIdx.x;
    const int batch    = blockIdx.y;
    const int split_id = blockIdx.z;
    if (h_q >= H_Q) return;
    const int h_kv = h_q / gqa;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sh_q_orig[D];
    __shared__ float sh_q_rot[D];
    __shared__ float sh_q_jl[HAS_K_QJL ? D : 1];
    __shared__ float sh_part_rot[N_WARPS][D];
    __shared__ float sh_part_jl[HAS_V_QJL ? N_WARPS : 1][HAS_V_QJL ? D : 1];
    __shared__ float sh_part_ex[N_WARPS][D];
    __shared__ float sh_m[N_WARPS];
    __shared__ float sh_l[N_WARPS];
    __shared__ float sh_q_sum[N_BLK];

    const float * qh = (const float *) (q_ptr + (size_t) h_q * q_nb2 + (size_t) batch * q_nb3);
    if (wid == 0) {
        #pragma unroll
        for (int b = 0; b < N_BLK; ++b) {
            const int bo = b * 128;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float qv = qh[bo + lane * 4 + k];
                sh_q_orig[bo + lane * 4 + k] = qv;
                sh_q_rot[bo + lane * 4 + k]  = (k_mode == 0) ? qv : (qv * tq_sign_at(lane * 4 + k, kKvcTqRotSeed));
            }
            __syncwarp();
            kvc_fwht128_warp(sh_q_rot + bo, lane);
            float qs = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float qr = sh_q_rot[bo + lane * 4 + k] * kKvcInvSqrt128;
                sh_q_rot[bo + lane * 4 + k] = qr;
                qs += qr;
                if constexpr (HAS_K_QJL) {
                    if (k_mode >= 1) {
                        sh_q_jl[bo + lane * 4 + k] = qr * tq_sign_at(lane * 4 + k, kKvcTqJlSeed);
                    }
                }
            }
            qs = kvc_warp32_sum(qs);
            if (lane == 0) sh_q_sum[b] = qs;
            if constexpr (HAS_K_QJL) {
                if (k_mode >= 1) {
                    __syncwarp();
                    kvc_fwht128_warp(sh_q_jl + bo, lane);
                }
            }
        }
    }
    __syncthreads();

    float q_rot[N_BLK][4];
    float q_jl[N_BLK][4];
    float q_sum[N_BLK];
    float acc_rot[N_BLK][4];
    float acc_jl[N_BLK][4];
    float acc_ex[N_BLK][4];
    #pragma unroll
    for (int b = 0; b < N_BLK; ++b) {
        q_sum[b] = sh_q_sum[b];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            q_rot[b][k] = sh_q_rot[b * 128 + lane * 4 + k];
            if constexpr (HAS_K_QJL) {
                q_jl[b][k] = (k_mode >= 1) ? sh_q_jl[b * 128 + lane * 4 + k] : 0.0f;
            } else {
                q_jl[b][k] = 0.0f;
            }
            acc_rot[b][k] = 0.0f;
            acc_jl[b][k]  = 0.0f;
            acc_ex[b][k]  = 0.0f;
        }
    }

    const uint8_t * kh = k_ptr + (size_t) h_kv * k_nb2 + (size_t) batch * k_nb3;
    const uint8_t * vh = v_ptr + (size_t) h_kv * v_nb2 + (size_t) batch * v_nb3;
    const half * mh = mask_ptr
        ? (const half *) (mask_ptr + (size_t) (h_q % m_ne2) * m_nb2 + (size_t) (batch % m_ne3) * m_nb3)
        : nullptr;
    const bool has_exact = (k_exact_ptr != nullptr && v_exact_ptr != nullptr && exact_map_ptr != nullptr);
    const char * keh = has_exact ? (k_exact_ptr + (size_t) h_kv * k_ex_nb2 + (size_t) (batch % k_ex_ne3) * k_ex_nb3) : nullptr;
    const char * veh = has_exact ? (v_exact_ptr + (size_t) h_kv * v_ex_nb2 + (size_t) (batch % v_ex_ne3) * v_ex_nb3) : nullptr;
    const int32_t * emap = has_exact ? (const int32_t *) (exact_map_ptr + (size_t) (batch % emap_ne1) * emap_nb1) : nullptr;

    const int k_blk_bytes = (k_mode == 0) ? 36 : ((k_mode == 1) ? 52 : 68);
    const int v_blk_bytes = (v_mode == 0) ? 36 : ((v_mode == 1) ? 52 : ((v_mode == 2) ? 68 : 256));
    const int k_qjl_off   = (k_mode == 2) ? 52 : 36;
    const int v_qjl_off   = (v_mode == 2) ? 52 : 36;

    const int split_chunk = (N_KV + n_splits - 1) / n_splits;
    const int s_t0        = split_id * split_chunk;
    const int s_t1        = min(s_t0 + split_chunk, N_KV);

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (int t = s_t0 + wid; t < s_t1; t += N_WARPS) {
        float mv = 0.0f;
        if (mh) {
            mv = __half2float(mh[t]);
            if (isinf(mv) && mv < 0.0f) continue;
        }
        const int32_t slot = has_exact ? emap[t] : -1;
        float dot = 0.0f;

        if (slot >= 0) {
            const half * ke = (const half *) (keh + (size_t) slot * k_ex_nb1);
            #pragma unroll
            for (int b = 0; b < N_BLK; ++b) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int d = b * 128 + lane * 4 + k;
                    dot += sh_q_orig[d] * __half2float(ke[d]);
                }
            }
            dot = kvc_warp32_sum(dot);
        } else {
            const uint8_t * kt = kh + (size_t) t * k_nb1;
            #pragma unroll
            for (int b = 0; b < N_BLK; ++b) {
                const uint8_t * kb = kt + b * k_blk_bytes;
                const float2 hdr = kvc_load_half2_aligned(kb);
                const float h0 = hdr.x;
                const float h1 = hdr.y;
                if (k_mode == 0) {
                    const uint8_t p = kb[4 + lane];
                    float bd = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        bd += q_rot[b][k] * (float) ((p >> (k * 2)) & 3U);
                    }
                    dot += kvc_warp32_sum(bd) * h0 + q_sum[b] * h1;
                } else {
                    float bd = 0.0f;
                    if (k_mode == 1) {
                        const uint8_t p = kb[4 + lane];
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            bd += q_rot[b][k] * tq_centroid_2bit((p >> (k * 2)) & 3U);
                        }
                    } else {
                        const int off = 4 + (lane >> 1) * 3;
                        uint32_t w24 = (uint32_t) kb[off] | ((uint32_t) kb[off + 1] << 8) | ((uint32_t) kb[off + 2] << 16);
                        w24 >>= ((lane & 1) * 12);
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            bd += q_rot[b][k] * tq_centroid_3bit((w24 >> (k * 3)) & 7U);
                        }
                    }
                    const uint8_t sb = (kb[k_qjl_off + (lane >> 1)] >> ((lane & 1) * 4)) & 0x0fU;
                    float jld = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        jld += ((sb >> k) & 1U) ? q_jl[b][k] : -q_jl[b][k];
                    }
                    dot += kvc_warp32_sum(bd * (h0 * kKvcInvSqrt128) + jld * (h0 * h1 * (kTqSqrtPiOver2 / 128.0f)));
                }
            }
        }

        const float sc = dot * scale_log2e + mv * kKvcLog2E;
        if (sc < -1e30f) continue;

        float w = 1.0f;
        if (l_sum == 0.0f) {
            m_max = sc;
        } else if (sc > m_max) {
            const float alpha = exp2f(m_max - sc);
            m_max = sc;
            l_sum *= alpha;
            #pragma unroll
            for (int b = 0; b < N_BLK; ++b) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    acc_rot[b][k] *= alpha;
                    if constexpr (HAS_V_QJL) acc_jl[b][k] *= alpha;
                    acc_ex[b][k]  *= alpha;
                }
            }
        } else {
            w = exp2f(sc - m_max);
        }
        l_sum += w;

        if (slot >= 0) {
            const half * ve = (const half *) (veh + (size_t) slot * v_ex_nb1);
            #pragma unroll
            for (int b = 0; b < N_BLK; ++b) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    acc_ex[b][k] += w * __half2float(ve[b * 128 + lane * 4 + k]);
                }
            }
        } else if (v_mode == 3) {
            const half * vf = (const half *) (vh + (size_t) t * v_nb1);
            #pragma unroll
            for (int b = 0; b < N_BLK; ++b) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    acc_ex[b][k] += w * __half2float(vf[b * 128 + lane * 4 + k]);
                }
            }
        } else {
            const uint8_t * vt = vh + (size_t) t * v_nb1;
            #pragma unroll
            for (int b = 0; b < N_BLK; ++b) {
                const uint8_t * vb = vt + b * v_blk_bytes;
                const float2 hdr = kvc_load_half2_aligned(vb);
                const float h0 = hdr.x;
                const float h1 = hdr.y;
                if (v_mode == 0) {
                    const float ws = w * h0;
                    const float wz = w * h1;
                    const uint8_t p = vb[4 + lane];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        acc_rot[b][k] += ws * (float) ((p >> (k * 2)) & 3U) + wz;
                    }
                } else {
                    const float wc = w * h0 * kKvcInvSqrt128;
                    const float wj = w * h0 * h1 * (kTqSqrt2OverPi / 128.0f);
                    const uint8_t sb = (vb[v_qjl_off + (lane >> 1)] >> ((lane & 1) * 4)) & 0x0fU;
                    if constexpr (HAS_V_QJL) {
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            acc_jl[b][k] += ((sb >> k) & 1U) ? wj : -wj;
                        }
                    }
                    if (v_mode == 1) {
                        const uint8_t p = vb[4 + lane];
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            acc_rot[b][k] += wc * tq_centroid_2bit((p >> (k * 2)) & 3U);
                        }
                    } else {
                        const int off = 4 + (lane >> 1) * 3;
                        uint32_t w24 = (uint32_t) vb[off] | ((uint32_t) vb[off + 1] << 8) | ((uint32_t) vb[off + 2] << 16);
                        w24 >>= ((lane & 1) * 12);
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            acc_rot[b][k] += wc * tq_centroid_3bit((w24 >> (k * 3)) & 7U);
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < N_BLK; ++b) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int d = b * 128 + lane * 4 + k;
            sh_part_rot[wid][d] = acc_rot[b][k];
            if constexpr (HAS_V_QJL) sh_part_jl[wid][d] = acc_jl[b][k];
            sh_part_ex[wid][d]  = acc_ex[b][k];
        }
    }
    if (lane == 0) {
        sh_m[wid] = m_max;
        sh_l[wid] = l_sum;
    }
    __syncthreads();

    if (wid != 0) return;

    float m_glob = -INFINITY;
    for (int w = 0; w < N_WARPS; ++w) {
        if (sh_l[w] > 0.0f) m_glob = fmaxf(m_glob, sh_m[w]);
    }
    float l_glob = 0.0f;
    #pragma unroll
    for (int b = 0; b < N_BLK; ++b) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc_rot[b][k] = 0.0f;
            acc_jl[b][k]  = 0.0f;
            acc_ex[b][k]  = 0.0f;
        }
    }
    for (int w = 0; w < N_WARPS; ++w) {
        if (sh_l[w] <= 0.0f) continue;
        const float aw = exp2f(sh_m[w] - m_glob);
        l_glob += aw * sh_l[w];
        #pragma unroll
        for (int b = 0; b < N_BLK; ++b) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int d = b * 128 + lane * 4 + k;
                acc_rot[b][k] += aw * sh_part_rot[w][d];
                if constexpr (HAS_V_QJL) acc_jl[b][k] += aw * sh_part_jl[w][d];
                acc_ex[b][k]  += aw * sh_part_ex[w][d];
            }
        }
    }

    // Unrotate this split's accumulated V into standard space
    float out_v[N_BLK][4];
    if (v_mode == 3) {
        #pragma unroll
        for (int b = 0; b < N_BLK; ++b) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                out_v[b][k] = acc_ex[b][k];
            }
        }
    } else {
        #pragma unroll
        for (int b = 0; b < N_BLK; ++b) {
            const int bo = b * 128;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                sh_q_rot[bo + lane * 4 + k] = acc_rot[b][k];
                if constexpr (HAS_V_QJL) {
                    if (v_mode >= 1) sh_part_jl[0][bo + lane * 4 + k] = acc_jl[b][k];
                }
            }
            __syncwarp();
            if constexpr (HAS_V_QJL) {
                if (v_mode >= 1) {
                    kvc_fwht128_warp(sh_part_jl[0] + bo, lane);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        sh_q_rot[bo + lane * 4 + k] += sh_part_jl[0][bo + lane * 4 + k] * tq_sign_at(lane * 4 + k, kKvcTqJlSeed);
                    }
                    __syncwarp();
                }
            }
            kvc_fwht128_warp(sh_q_rot + bo, lane);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float u = sh_q_rot[bo + lane * 4 + k] * kKvcInvSqrt128;
                if (v_mode >= 1) u *= tq_sign_at(lane * 4 + k, kKvcTqRotSeed);
                out_v[b][k] = u + acc_ex[b][k];
            }
        }
    }

    if (n_splits == 1) {
        float scale_old = 1.0f;
        if (sinks_ptr) {
            const float sv = *(const float *) (sinks_ptr + (size_t) h_q * sinks_nb0 + (size_t) (batch % sinks_ne1) * sinks_nb1);
            const float sl = sv * kKvcLog2E;
            if (l_glob > 0.0f) {
                const float mn = fmaxf(m_glob, sl);
                scale_old = exp2f(m_glob - mn);
                l_glob = l_glob * scale_old + exp2f(sl - mn);
            } else {
                l_glob = 1.0f;
                scale_old = 0.0f;
            }
        }
        const float inv_l = (l_glob > 0.0f) ? (scale_old / l_glob) : 0.0f;
        float * out = (float *) (dst_ptr + (size_t) h_q * dst_nb1 + (size_t) batch * dst_nb3);
        #pragma unroll
        for (int b = 0; b < N_BLK; ++b) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                out[b * 128 + lane * 4 + k] = out_v[b][k] * inv_l;
            }
        }
        return;
    }

    const size_t hb_idx = (size_t) batch * (size_t) H_Q + (size_t) h_q;
    const size_t sp_idx = hb_idx * (size_t) n_splits + (size_t) split_id;
    if (lane == 0) {
        part_ml_ptr[sp_idx] = make_float2(m_glob, l_glob);
    }
    float * pout = part_out_ptr + sp_idx * (size_t) D;
    #pragma unroll
    for (int b = 0; b < N_BLK; ++b) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            pout[b * 128 + lane * 4 + k] = out_v[b][k];
        }
    }
}

template <int N_BLK>
static __global__ void k_fattn_kv_compress_combine(
        const float  * __restrict__ part_out_ptr,
        const float2 * __restrict__ part_ml_ptr,
        const char   * __restrict__ sinks_ptr,
        char         * __restrict__ dst_ptr,
        int32_t H_Q, int32_t n_splits,
        size_t dst_nb1, size_t dst_nb3,
        size_t sinks_nb0, size_t sinks_nb1, int32_t sinks_ne1) {
    constexpr int D = N_BLK * 128;
    const int h_q   = blockIdx.x;
    const int batch = blockIdx.y;
    const int lane  = threadIdx.x;
    if (h_q >= H_Q) return;

    const size_t hb_idx = (size_t) batch * (size_t) H_Q + (size_t) h_q;
    const float2 * mls  = part_ml_ptr + hb_idx * (size_t) n_splits;
    const float  * outs = part_out_ptr + hb_idx * (size_t) n_splits * (size_t) D;

    float m_glob = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        const float2 ml = mls[s];
        if (ml.y > 0.0f) m_glob = fmaxf(m_glob, ml.x);
    }
    float l_glob = 0.0f;
    float acc[N_BLK][4];
    #pragma unroll
    for (int b = 0; b < N_BLK; ++b) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) acc[b][k] = 0.0f;
    }
    for (int s = 0; s < n_splits; ++s) {
        const float2 ml = mls[s];
        if (ml.y <= 0.0f) continue;
        const float aw = exp2f(ml.x - m_glob);
        l_glob += aw * ml.y;
        const float * ps = outs + (size_t) s * (size_t) D;
        #pragma unroll
        for (int b = 0; b < N_BLK; ++b) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc[b][k] += aw * ps[b * 128 + lane * 4 + k];
            }
        }
    }

    float scale_old = 1.0f;
    if (sinks_ptr) {
        const float sv = *(const float *) (sinks_ptr + (size_t) h_q * sinks_nb0 + (size_t) (batch % sinks_ne1) * sinks_nb1);
        const float sl = sv * kKvcLog2E;
        if (l_glob > 0.0f) {
            const float mn = fmaxf(m_glob, sl);
            scale_old = exp2f(m_glob - mn);
            l_glob = l_glob * scale_old + exp2f(sl - mn);
        } else {
            l_glob = 1.0f;
            scale_old = 0.0f;
        }
    }
    const float inv_l = (l_glob > 0.0f) ? (scale_old / l_glob) : 0.0f;
    float * out = (float *) (dst_ptr + (size_t) h_q * dst_nb1 + (size_t) batch * dst_nb3);
    #pragma unroll
    for (int b = 0; b < N_BLK; ++b) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            out[b * 128 + lane * 4 + k] = acc[b][k] * inv_l;
        }
    }
}

// Cooperative-tiled GQA-4 / GQA-8 Split-KV kernel for DK==DV in {128, 256}:
//   - 1 warp (32 lanes) per Q head -> G warps share every coalesced 32-bit K/V tile load from HBM (4x-8x less HBM!).
//   - Zero register spills on d=256 TQ2/TQ3_QJL (each warp holds only 1 Q head; exact FP16 acc lives in SMEM).
//   - Shared-memory c2/c3 LUTs + Zero-WHT inner loop (rotate Q once before loop, unrotate V once after).
template <int N_BLK, int G, int K_MODE, int V_MODE>
static __global__ void k_fattn_kvc_gqa_tiled_split(
        const char    * __restrict__ q_ptr,
        const uint8_t * __restrict__ k_ptr,
        const uint8_t * __restrict__ v_ptr,
        const char    * __restrict__ mask_ptr,
        const char    * __restrict__ sinks_ptr,
        const char    * __restrict__ k_exact_ptr,
        const char    * __restrict__ v_exact_ptr,
        const char    * __restrict__ exact_map_ptr,
        char          * __restrict__ dst_ptr,
        float         * __restrict__ part_out_ptr,
        float2        * __restrict__ part_ml_ptr,
        int32_t N_KV, int32_t H_Q, int32_t gqa, float scale_log2e,
        int32_t n_splits,
        size_t q_nb2, size_t q_nb3,
        size_t k_nb1, size_t k_nb2, size_t k_nb3,
        size_t v_nb1, size_t v_nb2, size_t v_nb3,
        size_t m_nb3, int32_t m_ne3,
        size_t dst_nb1, size_t dst_nb3,
        size_t sinks_nb0, size_t sinks_nb1, int32_t sinks_ne1,
        size_t k_ex_nb1, size_t k_ex_nb2, size_t k_ex_nb3, int32_t k_ex_ne3,
        size_t v_ex_nb1, size_t v_ex_nb2, size_t v_ex_nb3, int32_t v_ex_ne3,
        size_t emap_nb1, int32_t emap_ne1) {
    constexpr int D          = N_BLK * 128;
    constexpr int N_THREADS  = G * 32;
    constexpr int TILE_T     = 32;
    constexpr int K_BLK_B    = (K_MODE == 0) ? 36 : ((K_MODE == 1) ? 52 : 68);
    constexpr int V_BLK_B    = (V_MODE == 0) ? 36 : ((V_MODE == 1) ? 52 : ((V_MODE == 2) ? 68 : 256));
    constexpr int K_TOK_U32  = (N_BLK * K_BLK_B) / 4;
    constexpr int V_TOK_U32  = (N_BLK * V_BLK_B) / 4;
    constexpr bool HAS_K_QJL = (K_MODE >= 1);
    constexpr bool HAS_V_QJL = (V_MODE >= 1 && V_MODE <= 2);
    constexpr int K_QJL_OFF  = (K_MODE == 2) ? 52 : 36;
    constexpr int V_QJL_OFF  = (V_MODE == 2) ? 52 : 36;

    const int grp_idx  = blockIdx.x;
    const int batch    = blockIdx.y;
    const int split_id = blockIdx.z;
    const int h_q0     = grp_idx * G;
    if (h_q0 >= H_Q) return;
    const int h_kv     = h_q0 / gqa;
    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int h_q      = h_q0 + wid;

    __shared__ uint32_t sh_k[TILE_T * K_TOK_U32];
    __shared__ uint32_t sh_v[TILE_T * V_TOK_U32];
    __shared__ half     sh_mask[TILE_T];
    __shared__ int32_t  sh_slot[TILE_T];
    __shared__ float    sh_ex[G][D];
    __shared__ float    sh_fwht[G][128];
    __shared__ float    sh_c3[8];
    __shared__ float    sh_c2[4];

    if (tid < 8) {
        sh_c3[tid] = tq_centroid_3bit((uint32_t) tid);
    }
    if (tid < 4) {
        sh_c2[tid] = tq_centroid_2bit((uint32_t) tid);
    }

    // Each warp prepares its own Q head (h_q = h_q0 + wid) in parallel!
    const float * qh = (const float *) (q_ptr + (size_t) h_q * q_nb2 + (size_t) batch * q_nb3);
    float q_rot[N_BLK][4];
    float q_jl[HAS_K_QJL ? N_BLK : 1][4];
    float q_sum[N_BLK];
    float acc_rot[N_BLK][4];
    float acc_jl[HAS_V_QJL ? N_BLK : 1][4];

    #pragma unroll
    for (int b = 0; b < N_BLK; ++b) {
        const int bo = b * 128;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float qv = qh[bo + lane * 4 + k];
            sh_fwht[wid][lane * 4 + k] = (K_MODE == 0) ? qv : (qv * tq_sign_at(lane * 4 + k, kKvcTqRotSeed));
            sh_ex[wid][bo + lane * 4 + k] = 0.0f;
            acc_rot[b][k] = 0.0f;
            if constexpr (HAS_V_QJL) acc_jl[b][k] = 0.0f;
        }
        __syncwarp();
        kvc_fwht128_warp(sh_fwht[wid], lane);
        float qs = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float qr = sh_fwht[wid][lane * 4 + k] * kKvcInvSqrt128;
            q_rot[b][k] = qr;
            qs += qr;
            if constexpr (HAS_K_QJL) {
                sh_fwht[wid][lane * 4 + k] = qr * tq_sign_at(lane * 4 + k, kKvcTqJlSeed);
            }
        }
        q_sum[b] = kvc_warp32_sum(qs);
        if constexpr (HAS_K_QJL) {
            __syncwarp();
            kvc_fwht128_warp(sh_fwht[wid], lane);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                q_jl[b][k] = sh_fwht[wid][lane * 4 + k];
            }
        }
    }
    __syncthreads();

    const uint8_t * kh = k_ptr + (size_t) h_kv * k_nb2 + (size_t) batch * k_nb3;
    const uint8_t * vh = v_ptr + (size_t) h_kv * v_nb2 + (size_t) batch * v_nb3;
    const half    * mh = mask_ptr ? (const half *) (mask_ptr + (size_t) (batch % m_ne3) * m_nb3) : nullptr;
    const bool has_exact = (k_exact_ptr != nullptr && v_exact_ptr != nullptr && exact_map_ptr != nullptr);
    const char    * keh  = has_exact ? (k_exact_ptr + (size_t) h_kv * k_ex_nb2 + (size_t) (batch % k_ex_ne3) * k_ex_nb3) : nullptr;
    const char    * veh  = has_exact ? (v_exact_ptr + (size_t) h_kv * v_ex_nb2 + (size_t) (batch % v_ex_ne3) * v_ex_nb3) : nullptr;
    const int32_t * emap = has_exact ? (const int32_t *) (exact_map_ptr + (size_t) (batch % emap_ne1) * emap_nb1) : nullptr;

    const int split_chunk = (N_KV + n_splits - 1) / n_splits;
    const int s_t0        = split_id * split_chunk;
    const int s_t1        = min(s_t0 + split_chunk, N_KV);

    float m_max  = -INFINITY;
    float l_sum  = 0.0f;
    bool  has_ex = false;

    for (int t_base = s_t0; t_base < s_t1; t_base += TILE_T) {
        const int nt = min(TILE_T, s_t1 - t_base);

        // Cooperative coalesced tile load: all G warps share 1 HBM read of K, V, mask, exact_map!
        if (tid < nt) {
            sh_mask[tid] = mh ? mh[t_base + tid] : __float2half(0.0f);
            sh_slot[tid] = has_exact ? emap[t_base + tid] : -1;
        }
        const int total_k_u32 = nt * K_TOK_U32;
        for (int idx = tid; idx < total_k_u32; idx += N_THREADS) {
            const int tt = idx / K_TOK_U32;
            const int u  = idx - tt * K_TOK_U32;
            sh_k[idx] = ((const uint32_t *) (kh + (size_t) (t_base + tt) * k_nb1))[u];
        }
        const int total_v_u32 = nt * V_TOK_U32;
        for (int idx = tid; idx < total_v_u32; idx += N_THREADS) {
            const int tt = idx / V_TOK_U32;
            const int u  = idx - tt * V_TOK_U32;
            sh_v[idx] = ((const uint32_t *) (vh + (size_t) (t_base + tt) * v_nb1))[u];
        }
        __syncthreads();

        for (int tt = 0; tt < nt; ++tt) {
            const float mv = mh ? __half2float(sh_mask[tt]) : 0.0f;
            if (isinf(mv) && mv < 0.0f) continue;

            const int32_t slot = sh_slot[tt];
            float dot = 0.0f;

            if (slot >= 0) {
                const half * ke = (const half *) (keh + (size_t) slot * k_ex_nb1);
                #pragma unroll
                for (int b = 0; b < N_BLK; ++b) {
                    const int bo = b * 128 + lane * 4;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        dot += __ldg(&qh[bo + k]) * __half2float(ke[bo + k]);
                    }
                }
                dot = kvc_warp32_sum(dot);
            } else {
                const uint8_t * kt = (const uint8_t *) (sh_k + tt * K_TOK_U32);
                float dot_lane = 0.0f;
                float dot_bias = 0.0f;
                #pragma unroll
                for (int b = 0; b < N_BLK; ++b) {
                    const uint8_t * kb = kt + b * K_BLK_B;
                    const float2 hdr = kvc_load_half2_aligned(kb);
                    const float h0 = hdr.x, h1 = hdr.y;
                    if constexpr (K_MODE == 0) {
                        const uint8_t p = kb[4 + lane];
                        float bd = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            bd += q_rot[b][k] * (float) ((p >> (k * 2)) & 3U);
                        }
                        dot_lane += bd * h0;
                        dot_bias += q_sum[b] * h1;
                    } else {
                        float bd = 0.0f;
                        if constexpr (K_MODE == 1) {
                            const uint8_t p = kb[4 + lane];
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                bd += q_rot[b][k] * sh_c2[(p >> (k * 2)) & 3U];
                            }
                        } else {
                            const int off = 4 + (lane >> 1) * 3;
                            uint32_t w24 = (uint32_t) kb[off] | ((uint32_t) kb[off + 1] << 8) | ((uint32_t) kb[off + 2] << 16);
                            w24 >>= ((lane & 1) * 12);
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                bd += q_rot[b][k] * sh_c3[(w24 >> (k * 3)) & 7U];
                            }
                        }
                        const uint8_t sb = (kb[K_QJL_OFF + (lane >> 1)] >> ((lane & 1) * 4)) & 0x0fU;
                        float jld = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            jld += ((sb >> k) & 1U) ? q_jl[b][k] : -q_jl[b][k];
                        }
                        dot_lane += bd * (h0 * kKvcInvSqrt128) + jld * (h0 * h1 * (kTqSqrtPiOver2 / 128.0f));
                    }
                }
                dot = kvc_warp32_sum(dot_lane) + dot_bias;
            }

            const float sc = dot * scale_log2e + mv * kKvcLog2E;
            if (sc < -1e30f) continue;

            float w = 1.0f;
            if (l_sum == 0.0f) {
                m_max = sc;
            } else if (sc > m_max) {
                const float alpha = exp2f(m_max - sc);
                m_max = sc;
                l_sum *= alpha;
                #pragma unroll
                for (int b = 0; b < N_BLK; ++b) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        acc_rot[b][k] *= alpha;
                        if constexpr (HAS_V_QJL) acc_jl[b][k] *= alpha;
                    }
                }
                if (has_ex) {
                    #pragma unroll
                    for (int b = 0; b < N_BLK; ++b) {
                        const int bo = b * 128 + lane * 4;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) sh_ex[wid][bo + k] *= alpha;
                    }
                }
            } else {
                w = exp2f(sc - m_max);
            }
            l_sum += w;

            if (slot >= 0) {
                const half * ve = (const half *) (veh + (size_t) slot * v_ex_nb1);
                #pragma unroll
                for (int b = 0; b < N_BLK; ++b) {
                    const int bo = b * 128 + lane * 4;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        sh_ex[wid][bo + k] += w * __half2float(ve[bo + k]);
                    }
                }
                has_ex = true;
            } else if constexpr (V_MODE == 3) {
                const half * vf = (const half *) (sh_v + tt * V_TOK_U32);
                #pragma unroll
                for (int b = 0; b < N_BLK; ++b) {
                    const int bo = b * 128 + lane * 4;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        acc_rot[b][k] += w * __half2float(vf[bo + k]);
                    }
                }
            } else {
                const uint8_t * vt = (const uint8_t *) (sh_v + tt * V_TOK_U32);
                #pragma unroll
                for (int b = 0; b < N_BLK; ++b) {
                    const uint8_t * vb = vt + b * V_BLK_B;
                    const float2 hdr = kvc_load_half2_aligned(vb);
                    const float h0 = hdr.x, h1 = hdr.y;
                    if constexpr (V_MODE == 0) {
                        const float ws = w * h0;
                        const float wz = w * h1;
                        const uint8_t p = vb[4 + lane];
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            acc_rot[b][k] += ws * (float) ((p >> (k * 2)) & 3U) + wz;
                        }
                    } else {
                        const float wc = w * h0 * kKvcInvSqrt128;
                        const float wj = w * h0 * h1 * (kTqSqrt2OverPi / 128.0f);
                        const uint8_t sb = (vb[V_QJL_OFF + (lane >> 1)] >> ((lane & 1) * 4)) & 0x0fU;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            acc_jl[b][k] += ((sb >> k) & 1U) ? wj : -wj;
                        }
                        if constexpr (V_MODE == 1) {
                            const uint8_t p = vb[4 + lane];
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                acc_rot[b][k] += wc * sh_c2[(p >> (k * 2)) & 3U];
                            }
                        } else {
                            const int off = 4 + (lane >> 1) * 3;
                            uint32_t w24 = (uint32_t) vb[off] | ((uint32_t) vb[off + 1] << 8) | ((uint32_t) vb[off + 2] << 16);
                            w24 >>= ((lane & 1) * 12);
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                acc_rot[b][k] += wc * sh_c3[(w24 >> (k * 3)) & 7U];
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    // All G warps unrotate their own Q head's accumulated V in parallel!
    float out_v[N_BLK][4];
    #pragma unroll
    for (int b = 0; b < N_BLK; ++b) {
        const int bo = b * 128 + lane * 4;
        if constexpr (V_MODE == 3) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                out_v[b][k] = acc_rot[b][k] + (has_ex ? sh_ex[wid][bo + k] : 0.0f);
            }
        } else {
            if constexpr (HAS_V_QJL) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) sh_fwht[wid][lane * 4 + k] = acc_jl[b][k];
                __syncwarp();
                kvc_fwht128_warp(sh_fwht[wid], lane);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    acc_rot[b][k] += sh_fwht[wid][lane * 4 + k] * tq_sign_at(lane * 4 + k, kKvcTqJlSeed);
                }
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) sh_fwht[wid][lane * 4 + k] = acc_rot[b][k];
            __syncwarp();
            kvc_fwht128_warp(sh_fwht[wid], lane);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float u = sh_fwht[wid][lane * 4 + k] * kKvcInvSqrt128;
                if constexpr (HAS_V_QJL) u *= tq_sign_at(lane * 4 + k, kKvcTqRotSeed);
                out_v[b][k] = u + (has_ex ? sh_ex[wid][bo + k] : 0.0f);
            }
        }
    }

    if (n_splits == 1) {
        float scale_old = 1.0f;
        if (sinks_ptr) {
            const float sv = *(const float *) (sinks_ptr + (size_t) h_q * sinks_nb0 + (size_t) (batch % sinks_ne1) * sinks_nb1);
            const float sl = sv * kKvcLog2E;
            if (l_sum > 0.0f) {
                const float mn = fmaxf(m_max, sl);
                scale_old = exp2f(m_max - mn);
                l_sum = l_sum * scale_old + exp2f(sl - mn);
            } else {
                l_sum = 1.0f;
                scale_old = 0.0f;
            }
        }
        const float inv_l = (l_sum > 0.0f) ? (scale_old / l_sum) : 0.0f;
        float * out = (float *) (dst_ptr + (size_t) h_q * dst_nb1 + (size_t) batch * dst_nb3);
        #pragma unroll
        for (int b = 0; b < N_BLK; ++b) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                out[b * 128 + lane * 4 + k] = out_v[b][k] * inv_l;
            }
        }
        return;
    }

    const size_t hb_idx = (size_t) batch * (size_t) H_Q + (size_t) h_q;
    const size_t sp_idx = hb_idx * (size_t) n_splits + (size_t) split_id;
    if (lane == 0) part_ml_ptr[sp_idx] = make_float2(m_max, l_sum);
    float * pout = part_out_ptr + sp_idx * (size_t) D;
    #pragma unroll
    for (int b = 0; b < N_BLK; ++b) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            pout[b * 128 + lane * 4 + k] = out_v[b][k];
        }
    }
}

template <int N_BLK, int G>
static void dispatch_fattn_kvc_gqa_tiled(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v,
        const ggml_tensor * mask, const ggml_tensor * sinks,
        const ggml_tensor * k_exact, const ggml_tensor * v_exact, const ggml_tensor * exact_map,
        ggml_tensor * dst, float scale, int k_mode, int v_mode) {
    const int32_t N_KV     = (int32_t) k->ne[1];
    const int32_t H_Q      = (int32_t) q->ne[2];
    const int32_t B        = (int32_t) q->ne[3];
    const int32_t gqa      = (int32_t) (H_Q / k->ne[2]);
    const int32_t n_groups = H_Q / G;
    const int32_t max_sp   = (n_groups <= 2) ? 256 : ((n_groups <= 4) ? 128 : 64);
    const int32_t n_splits = (N_KV <= 256) ? 1 : std::min<int32_t>(max_sp, std::max<int32_t>(8, (N_KV + 127) / 128));
    cudaStream_t stream    = ctx.stream();

    ggml_cuda_pool_alloc<float>  part_out_buf(ctx.pool());
    ggml_cuda_pool_alloc<float2> part_ml_buf(ctx.pool());
    float  * part_out = nullptr;
    float2 * part_ml  = nullptr;
    if (n_splits > 1) {
        const size_t total_splits = (size_t) H_Q * (size_t) B * (size_t) n_splits;
        part_out_buf.alloc(total_splits * (size_t) (N_BLK * 128));
        part_ml_buf.alloc(total_splits);
        part_out = part_out_buf.ptr;
        part_ml  = part_ml_buf.ptr;
    }

    const dim3 grid((unsigned int) n_groups, (unsigned int) B, (unsigned int) n_splits);
    const dim3 block((unsigned int) (G * 32), 1U, 1U);

    auto run = [&](auto km_tag, auto vm_tag) {
        k_fattn_kvc_gqa_tiled_split<N_BLK, G, decltype(km_tag)::value, decltype(vm_tag)::value><<<grid, block, 0, stream>>>(
            (const char *) q->data, (const uint8_t *) k->data, (const uint8_t *) v->data,
            mask ? (const char *) mask->data : nullptr,
            sinks ? (const char *) sinks->data : nullptr,
            k_exact ? (const char *) k_exact->data : nullptr,
            v_exact ? (const char *) v_exact->data : nullptr,
            exact_map ? (const char *) exact_map->data : nullptr,
            (char *) dst->data, part_out, part_ml,
            N_KV, H_Q, gqa, scale * kKvcLog2E, n_splits,
            q->nb[2], q->ne[3] == 1 ? 0U : q->nb[3],
            k->nb[1], k->nb[2], k->ne[3] == 1 ? 0U : k->nb[3],
            v->nb[1], v->nb[2], v->ne[3] == 1 ? 0U : v->nb[3],
            mask ? mask->nb[3] : 0U, mask ? (int32_t) mask->ne[3] : 1,
            dst->nb[1], dst->ne[3] == 1 ? 0U : dst->nb[3],
            sinks ? sinks->nb[0] : 0U, sinks ? sinks->nb[1] : 0U, sinks ? (int32_t) sinks->ne[1] : 1,
            k_exact ? k_exact->nb[1] : 0U, k_exact ? k_exact->nb[2] : 0U, k_exact ? k_exact->nb[3] : 0U, k_exact ? (int32_t) k_exact->ne[3] : 1,
            v_exact ? v_exact->nb[1] : 0U, v_exact ? v_exact->nb[2] : 0U, v_exact ? v_exact->nb[3] : 0U, v_exact ? (int32_t) v_exact->ne[3] : 1,
            exact_map ? exact_map->nb[1] : 0U, exact_map ? (int32_t) exact_map->ne[1] : 1);
    };
    if      (k_mode == 0 && v_mode == 0) run(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
    else if (k_mode == 1 && v_mode == 1) run(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
    else if (k_mode == 2 && v_mode == 2) run(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
    else if (k_mode == 2 && v_mode == 0) run(std::integral_constant<int, 2>{}, std::integral_constant<int, 0>{});
    else if (k_mode == 0 && v_mode == 3) run(std::integral_constant<int, 0>{}, std::integral_constant<int, 3>{});
    else if (k_mode == 1 && v_mode == 3) run(std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{});
    else if (k_mode == 2 && v_mode == 3) run(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{});

    if (n_splits > 1) {
        const dim3 cgrid((unsigned int) H_Q, (unsigned int) B, 1U);
        k_fattn_kv_compress_combine<N_BLK><<<cgrid, dim3(32U, 1U, 1U), 0, stream>>>(
            part_out, part_ml,
            sinks ? (const char *) sinks->data : nullptr,
            (char *) dst->data, H_Q, n_splits,
            dst->nb[1], dst->ne[3] == 1 ? 0U : dst->nb[3],
            sinks ? sinks->nb[0] : 0U, sinks ? sinks->nb[1] : 0U, sinks ? (int32_t) sinks->ne[1] : 1);
    }
}

template <int N_BLK>
static void launch_fattn_kv_compress_decode(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v,
        const ggml_tensor * mask, const ggml_tensor * sinks,
        const ggml_tensor * k_exact, const ggml_tensor * v_exact, const ggml_tensor * exact_map,
        ggml_tensor * dst, float scale, int k_mode, int v_mode) {
    const int32_t N_KV = (int32_t) k->ne[1];
    const int32_t H_Q  = (int32_t) q->ne[2];
    const int32_t B    = (int32_t) q->ne[3];
    const int32_t gqa  = (int32_t) (H_Q / k->ne[2]);
    cudaStream_t stream = ctx.stream();

    // Fast cooperative-tiled GQA-8 / GQA-4 Split-KV path (shares every K/V load across 8 or 4 Q heads!)
    const bool mode_supported =
        (k_mode == 0 && v_mode == 0) || (k_mode == 1 && v_mode == 1) ||
        (k_mode == 2 && v_mode == 2) || (k_mode == 2 && v_mode == 0) ||
        (k_mode == 0 && v_mode == 3) || (k_mode == 1 && v_mode == 3) ||
        (k_mode == 2 && v_mode == 3);
    if (mode_supported && (!mask || mask->ne[2] == 1)) {
        if ((gqa % 8) == 0 && (H_Q % 8) == 0) {
            dispatch_fattn_kvc_gqa_tiled<N_BLK, 8>(ctx, q, k, v, mask, sinks, k_exact, v_exact, exact_map, dst, scale, k_mode, v_mode);
            return;
        }
        if ((gqa % 4) == 0 && (H_Q % 4) == 0) {
            dispatch_fattn_kvc_gqa_tiled<N_BLK, 4>(ctx, q, k, v, mask, sinks, k_exact, v_exact, exact_map, dst, scale, k_mode, v_mode);
            return;
        }
    }

    const int32_t n_splits = (N_KV <= 512) ? 1 : std::min<int32_t>(64, std::max<int32_t>(2, (N_KV + 255) / 256));

    ggml_cuda_pool_alloc<float>  part_out_buf(ctx.pool());
    ggml_cuda_pool_alloc<float2> part_ml_buf(ctx.pool());
    float  * part_out = nullptr;
    float2 * part_ml  = nullptr;
    if (n_splits > 1) {
        const size_t total_splits = (size_t) H_Q * (size_t) B * (size_t) n_splits;
        part_out_buf.alloc(total_splits * (size_t) (N_BLK * 128));
        part_ml_buf.alloc(total_splits);
        part_out = part_out_buf.ptr;
        part_ml  = part_ml_buf.ptr;
    }

    const dim3 grid((unsigned int) H_Q, (unsigned int) B, (unsigned int) n_splits);
    const dim3 block(128U, 1U, 1U);

    auto dispatch = [&](auto km_tag, auto vm_tag) {
        constexpr int KM = decltype(km_tag)::value;
        constexpr int VM = decltype(vm_tag)::value;
        k_fattn_kv_compress_decode_split<N_BLK, KM, VM><<<grid, block, 0, stream>>>(
            (const char *) q->data, (const uint8_t *) k->data, (const uint8_t *) v->data,
            mask ? (const char *) mask->data : nullptr,
            sinks ? (const char *) sinks->data : nullptr,
            k_exact ? (const char *) k_exact->data : nullptr,
            v_exact ? (const char *) v_exact->data : nullptr,
            exact_map ? (const char *) exact_map->data : nullptr,
            (char *) dst->data, part_out, part_ml,
            N_KV, H_Q, gqa, scale * kKvcLog2E, n_splits,
            q->nb[2], q->ne[3] == 1 ? 0U : q->nb[3],
            k->nb[1], k->nb[2], k->ne[3] == 1 ? 0U : k->nb[3],
            v->nb[1], v->nb[2], v->ne[3] == 1 ? 0U : v->nb[3],
            mask ? mask->nb[2] : 0U, mask ? mask->nb[3] : 0U,
            mask ? (int32_t) mask->ne[2] : 1, mask ? (int32_t) mask->ne[3] : 1,
            dst->nb[1], dst->ne[3] == 1 ? 0U : dst->nb[3],
            sinks ? sinks->nb[0] : 0U, sinks ? sinks->nb[1] : 0U, sinks ? (int32_t) sinks->ne[1] : 1,
            k_exact ? k_exact->nb[1] : 0U, k_exact ? k_exact->nb[2] : 0U, k_exact ? k_exact->nb[3] : 0U, k_exact ? (int32_t) k_exact->ne[3] : 1,
            v_exact ? v_exact->nb[1] : 0U, v_exact ? v_exact->nb[2] : 0U, v_exact ? v_exact->nb[3] : 0U, v_exact ? (int32_t) v_exact->ne[3] : 1,
            exact_map ? exact_map->nb[1] : 0U, exact_map ? (int32_t) exact_map->ne[1] : 1,
            k_mode, v_mode);
    };

    if (k_mode == 0 && v_mode == 0) {
        dispatch(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
    } else if (k_mode == 1 && v_mode == 1) {
        dispatch(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
    } else if (k_mode == 2 && v_mode == 2) {
        dispatch(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
    } else if (k_mode == 2 && v_mode == 0) {
        dispatch(std::integral_constant<int, 2>{}, std::integral_constant<int, 0>{});
    } else {
        dispatch(std::integral_constant<int, -1>{}, std::integral_constant<int, -1>{});
    }

    if (n_splits > 1) {
        const dim3 cgrid((unsigned int) H_Q, (unsigned int) B, 1U);
        k_fattn_kv_compress_combine<N_BLK><<<cgrid, dim3(32U, 1U, 1U), 0, stream>>>(
            part_out, part_ml,
            sinks ? (const char *) sinks->data : nullptr,
            (char *) dst->data, H_Q, n_splits,
            dst->nb[1], dst->ne[3] == 1 ? 0U : dst->nb[3],
            sinks ? sinks->nb[0] : 0U, sinks ? sinks->nb[1] : 0U, sinks ? (int32_t) sinks->ne[1] : 1);
    }
}

template <typename idx_t>
static __global__ void k_kv_2kb_encode_rows(
        const char * __restrict__ z_ptr,
        const char * __restrict__ idx_ptr,
        uint8_t    * __restrict__ dst_ptr,
        size_t z_nb1, size_t z_nb2,
        size_t idx_nb0, size_t idx_nb1, int64_t idx_ne1,
        size_t dst_nb1, size_t dst_nb2, int64_t n_cells) {
    const int64_t t   = (int64_t) blockIdx.x;
    const int64_t blk = (int64_t) blockIdx.y;
    const int64_t s   = (int64_t) blockIdx.z;
    const int lane    = threadIdx.x;

    const int64_t cell = (int64_t) (*(const idx_t *) (idx_ptr + t * idx_nb0 + (s % idx_ne1) * idx_nb1));
    if (cell < 0 || cell >= n_cells) return;

    const float * zb = (const float *) (z_ptr + t * z_nb1 + s * z_nb2) + blk * 32;
    const float v    = zb[lane];
    const float amax = kvc_warp32_max(fabsf(v));
    const float d    = amax * (1.0f / 7.0f);
    const half hd    = __float2half(fminf(65504.0f, fmaxf(-65504.0f, d)));
    const float rd   = __half2float(hd);
    const float invd = (rd > 1e-30f) ? (1.0f / rd) : 0.0f;

    uint8_t * db = dst_ptr + cell * dst_nb1 + s * dst_nb2 + blk * 18;
    if (lane == 0) {
        uint16_t u = 0;
        memcpy(&u, &hd, 2);
        db[0] = (uint8_t) (u & 0xffU);
        db[1] = (uint8_t) ((u >> 8) & 0xffU);
    }
    const int qi = max(0, min(15, (int) rintf(v * invd) + 8));
    const uint32_t q_hi = kvc_shfl_xor_u32((uint32_t) qi, 16);
    if (lane < 16) {
        db[2 + lane] = (uint8_t) (((uint32_t) qi) | (q_hi << 4));
    }
}

static __global__ void k_fattn_ggml_2kb(
        const char    * __restrict__ q_ptr,
        const uint8_t * __restrict__ codes_ptr,
        const float   * __restrict__ wk_ptr,
        const float   * __restrict__ wv_ptr,
        const char    * __restrict__ k_exact_ptr,
        const char    * __restrict__ v_exact_ptr,
        const char    * __restrict__ exact_map_ptr,
        const char    * __restrict__ mask_ptr,
        const char    * __restrict__ sinks_ptr,
        char          * __restrict__ dst_ptr,
        int32_t N_KV, int32_t d_head, int32_t n_lat_blocks,
        int32_t slice_block_off, int32_t slice_blocks, int32_t gqa, float scale_log2e,
        size_t q_nb1, size_t q_nb2, size_t q_nb3,
        size_t codes_nb1, size_t codes_nb2, int32_t codes_ne2,
        size_t wk_nb2, size_t wv_nb2,
        size_t k_ex_nb1, size_t k_ex_nb2, size_t k_ex_nb3, int32_t k_ex_ne3,
        size_t v_ex_nb1, size_t v_ex_nb2, size_t v_ex_nb3, int32_t v_ex_ne3,
        size_t emap_nb1, int32_t emap_ne1,
        size_t m_nb1, size_t m_nb2, size_t m_nb3, int32_t m_ne2, int32_t m_ne3,
        size_t sinks_nb0, size_t sinks_nb1, int32_t sinks_ne1,
        size_t dst_nb1, size_t dst_nb2, size_t dst_nb3) {
    const int h_q   = blockIdx.x;
    const int iq1   = blockIdx.y;
    const int batch = blockIdx.z;
    const int h_kv  = h_q / gqa;
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int d_slice = slice_blocks * 32;

    extern __shared__ float smem[];
    float * q_code  = smem;
    float * z_w0    = q_code + d_slice;
    float * z_w1    = z_w0   + d_slice;
    float * ex_w0   = z_w1   + d_slice;
    float * ex_w1   = ex_w0  + d_head;
    float * m_waves = ex_w1  + d_head;
    float * l_waves = m_waves + 2;

    const float * qh  = (const float *) (q_ptr + (size_t) iq1 * q_nb1 + (size_t) h_q * q_nb2 + (size_t) batch * q_nb3);
    const float * wkh = (const float *) ((const char *) wk_ptr + (size_t) h_kv * wk_nb2);
    const float * wvh = (const float *) ((const char *) wv_ptr + (size_t) h_kv * wv_nb2);

    for (int j = tid; j < d_slice; j += 64) {
        float acc = 0.0f;
        for (int d = 0; d < d_head; ++d) {
            acc += qh[d] * wkh[(size_t) d * (size_t) d_slice + (size_t) j];
        }
        q_code[j] = acc;
        z_w0[j]   = 0.0f;
        z_w1[j]   = 0.0f;
    }
    for (int d = tid; d < d_head; d += 64) {
        ex_w0[d] = 0.0f;
        ex_w1[d] = 0.0f;
    }
    __syncthreads();

    float * my_z  = (wid == 0) ? z_w0  : z_w1;
    float * my_ex = (wid == 0) ? ex_w0 : ex_w1;

    const uint8_t * codes_b = codes_ptr + (size_t) (batch % codes_ne2) * codes_nb2;
    const bool has_exact = (k_exact_ptr != nullptr && v_exact_ptr != nullptr && exact_map_ptr != nullptr);
    const char * keh = has_exact ? (k_exact_ptr + (size_t) h_kv * k_ex_nb2 + (size_t) (batch % k_ex_ne3) * k_ex_nb3) : nullptr;
    const char * veh = has_exact ? (v_exact_ptr + (size_t) h_kv * v_ex_nb2 + (size_t) (batch % v_ex_ne3) * v_ex_nb3) : nullptr;
    const int32_t * emap = has_exact ? (const int32_t *) (exact_map_ptr + (size_t) (batch % emap_ne1) * emap_nb1) : nullptr;
    const half * mh = mask_ptr
        ? (const half *) (mask_ptr + (size_t) iq1 * m_nb1 + (size_t) (h_q % m_ne2) * m_nb2 + (size_t) (batch % m_ne3) * m_nb3)
        : nullptr;

    const int chunk = (N_KV + 1) >> 1;
    const int t0    = wid * chunk;
    const int t1    = min(t0 + chunk, N_KV);

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (int t = t0; t < t1; ++t) {
        float mv = 0.0f;
        if (mh) {
            mv = __half2float(mh[t]);
            if (isinf(mv) && mv < 0.0f) continue;
        }
        const int32_t slot = has_exact ? emap[t] : -1;
        float dot = 0.0f;
        if (slot >= 0) {
            const half * ke = (const half *) (keh + (size_t) slot * k_ex_nb1);
            for (int d = lane; d < d_head; d += 32) {
                dot += qh[d] * __half2float(ke[d]);
            }
            dot = kvc_warp32_sum(dot);
        } else {
            const uint8_t * ct = codes_b + (size_t) t * codes_nb1;
            for (int sb = 0; sb < slice_blocks; ++sb) {
                const int cb = (slice_block_off + sb) % n_lat_blocks;
                const uint8_t * blk = ct + (size_t) cb * 18U;
                const float sc = tq_load_fp16_le(blk);
                const uint8_t pb = blk[2 + (lane & 15)];
                const int qv = (lane < 16) ? ((int) (pb & 0x0fU) - 8) : ((int) ((pb >> 4) & 0x0fU) - 8);
                dot += q_code[sb * 32 + lane] * ((float) qv * sc);
            }
            dot = kvc_warp32_sum(dot);
        }

        const float sc = dot * scale_log2e + mv * kKvcLog2E;
        if (sc < -1e30f) continue;
        float w = 1.0f;
        if (l_sum == 0.0f) {
            m_max = sc;
        } else if (sc > m_max) {
            const float alpha = exp2f(m_max - sc);
            m_max = sc;
            l_sum *= alpha;
            for (int j = lane; j < d_slice; j += 32) my_z[j] *= alpha;
            for (int d = lane; d < d_head;  d += 32) my_ex[d] *= alpha;
        } else {
            w = exp2f(sc - m_max);
        }
        l_sum += w;

        if (slot >= 0) {
            const half * ve = (const half *) (veh + (size_t) slot * v_ex_nb1);
            for (int d = lane; d < d_head; d += 32) {
                my_ex[d] += w * __half2float(ve[d]);
            }
        } else {
            const uint8_t * ct = codes_b + (size_t) t * codes_nb1;
            for (int sb = 0; sb < slice_blocks; ++sb) {
                const int cb = (slice_block_off + sb) % n_lat_blocks;
                const uint8_t * blk = ct + (size_t) cb * 18U;
                const float wsc = w * tq_load_fp16_le(blk);
                const uint8_t pb = blk[2 + (lane & 15)];
                const int qv = (lane < 16) ? ((int) (pb & 0x0fU) - 8) : ((int) ((pb >> 4) & 0x0fU) - 8);
                my_z[sb * 32 + lane] += wsc * (float) qv;
            }
        }
    }

    if (lane == 0) {
        m_waves[wid] = m_max;
        l_waves[wid] = l_sum;
    }
    __syncthreads();

    const float m0 = (l_waves[0] > 0.0f) ? m_waves[0] : -INFINITY;
    const float m1 = (l_waves[1] > 0.0f) ? m_waves[1] : -INFINITY;
    const float mg = fmaxf(m0, m1);
    const float a0 = (l_waves[0] > 0.0f) ? exp2f(m0 - mg) : 0.0f;
    const float a1 = (l_waves[1] > 0.0f) ? exp2f(m1 - mg) : 0.0f;
    float lg = a0 * l_waves[0] + a1 * l_waves[1];
    float scale_old = 1.0f;
    if (sinks_ptr) {
        const float sv = *(const float *) (sinks_ptr + (size_t) h_q * sinks_nb0 + (size_t) (iq1 % sinks_ne1) * sinks_nb1);
        const float sl = sv * kKvcLog2E;
        if (lg > 0.0f) {
            const float mn = fmaxf(mg, sl);
            scale_old = exp2f(mg - mn);
            lg = lg * scale_old + exp2f(sl - mn);
        } else {
            lg = 1.0f;
            scale_old = 0.0f;
        }
    }
    const float inv_l = (lg > 0.0f) ? (scale_old / lg) : 0.0f;
    const float w0 = a0 * inv_l;
    const float w1 = a1 * inv_l;

    for (int j = tid; j < d_slice; j += 64) {
        z_w0[j] = w0 * z_w0[j] + w1 * z_w1[j];
    }
    __syncthreads();

    float * out = (float *) (dst_ptr + (size_t) h_q * dst_nb1 + (size_t) iq1 * dst_nb2 + (size_t) batch * dst_nb3);
    for (int d = tid; d < d_head; d += 64) {
        float acc = w0 * ex_w0[d] + w1 * ex_w1[d];
        const float * wrow = wvh + (size_t) d * (size_t) d_slice;
        for (int j = 0; j < d_slice; ++j) {
            acc += wrow[j] * z_w0[j];
        }
        out[d] = acc;
    }
}

static inline int kvc_mode_from_type(ggml_type t) {
    if (t == GGML_TYPE_OSCAR2)  return 0;
    if (t == GGML_TYPE_TQ2_QJL) return 1;
    if (t == GGML_TYPE_TQ3_QJL) return 2;
    return 3; // F16
}

} // namespace

void ggml_cuda_set_rows_kv_compress(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    const int mode      = kvc_mode_from_type(dst->type);
    const int blk_bytes = (int) ggml_type_size(dst->type);
    const dim3 grid((unsigned int) src0->ne[1], (unsigned int) (src0->ne[0] / 128), (unsigned int) (src0->ne[2] * src0->ne[3]));
    const dim3 block(32U, 1U, 1U);
    if (grid.x == 0 || grid.y == 0 || grid.z == 0) return;

    cudaStream_t stream = ctx.stream();
    if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_I64) {
        k_set_rows_kv_compress<float, int64_t><<<grid, block, 0, stream>>>(
            (const char *) src0->data, (const char *) src1->data, (uint8_t *) dst->data,
            src0->ne[1], src0->ne[2], dst->ne[1],
            src0->nb[1], src0->nb[2], src0->nb[3],
            src1->nb[0], src1->nb[1], src1->nb[2],
            src1->ne[1], src1->ne[2],
            dst->nb[1], dst->nb[2], dst->nb[3], mode, blk_bytes);
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_I32) {
        k_set_rows_kv_compress<float, int32_t><<<grid, block, 0, stream>>>(
            (const char *) src0->data, (const char *) src1->data, (uint8_t *) dst->data,
            src0->ne[1], src0->ne[2], dst->ne[1],
            src0->nb[1], src0->nb[2], src0->nb[3],
            src1->nb[0], src1->nb[1], src1->nb[2],
            src1->ne[1], src1->ne[2],
            dst->nb[1], dst->nb[2], dst->nb[3], mode, blk_bytes);
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_I64) {
        k_set_rows_kv_compress<nv_bfloat16, int64_t><<<grid, block, 0, stream>>>(
            (const char *) src0->data, (const char *) src1->data, (uint8_t *) dst->data,
            src0->ne[1], src0->ne[2], dst->ne[1],
            src0->nb[1], src0->nb[2], src0->nb[3],
            src1->nb[0], src1->nb[1], src1->nb[2],
            src1->ne[1], src1->ne[2],
            dst->nb[1], dst->nb[2], dst->nb[3], mode, blk_bytes);
    } else {
        k_set_rows_kv_compress<nv_bfloat16, int32_t><<<grid, block, 0, stream>>>(
            (const char *) src0->data, (const char *) src1->data, (uint8_t *) dst->data,
            src0->ne[1], src0->ne[2], dst->ne[1],
            src0->nb[1], src0->nb[2], src0->nb[3],
            src1->nb[0], src1->nb[1], src1->nb[2],
            src1->ne[1], src1->ne[2],
            dst->nb[1], dst->nb[2], dst->nb[3], mode, blk_bytes);
    }
}

void ggml_cuda_cpy_kv_compress(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        ggml_tensor * src1) {
    cudaStream_t stream = ctx.stream();
    const int mode      = kvc_mode_from_type(src0->type);
    const int blk_bytes = (int) ggml_type_size(src0->type);
    if (src0->type == src1->type) {
        const int64_t n_blk = src0->ne[0] / 128;
        const int64_t total = n_blk * src0->ne[1] * src0->ne[2] * src0->ne[3];
        if (total == 0) return;
        const int threads = 256;
        const int blocks  = (int) ((total + threads - 1) / threads);
        k_cpy_kv_compress_same<<<blocks, threads, 0, stream>>>(
            (const uint8_t *) src0->data, (uint8_t *) src1->data,
            n_blk, src0->ne[1], src0->ne[2], src0->ne[3],
            src0->nb[1], src0->nb[2], src0->nb[3],
            src1->nb[1], src1->nb[2], src1->nb[3], blk_bytes);
        return;
    }

    const dim3 grid((unsigned int) src0->ne[1], (unsigned int) (src0->ne[0] / 128), (unsigned int) (src0->ne[2] * src0->ne[3]));
    const dim3 block(32U, 1U, 1U);
    if (grid.x == 0 || grid.y == 0 || grid.z == 0) return;
    if (src1->type == GGML_TYPE_F16) {
        k_dequant_kv_compress_4d<half><<<grid, block, 0, stream>>>(
            (const uint8_t *) src0->data, (char *) src1->data, nullptr, nullptr,
            src0->ne[1], src0->ne[2],
            src0->nb[1], src0->nb[2], src0->nb[3],
            src1->nb[1], src1->nb[2], src1->nb[3],
            0, 0, 0, 1, 0, 1, mode, blk_bytes, 0);
    } else {
        k_dequant_kv_compress_4d<float><<<grid, block, 0, stream>>>(
            (const uint8_t *) src0->data, (char *) src1->data, nullptr, nullptr,
            src0->ne[1], src0->ne[2],
            src0->nb[1], src0->nb[2], src0->nb[3],
            src1->nb[1], src1->nb[2], src1->nb[3],
            0, 0, 0, 1, 0, 1, mode, blk_bytes, 0);
    }
}

void ggml_cuda_flash_attn_ext_kv_compress(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q         = dst->src[0];
    const ggml_tensor * k         = dst->src[1];
    const ggml_tensor * v         = dst->src[2];
    const ggml_tensor * mask      = dst->src[3];
    const ggml_tensor * sinks     = dst->src[4];
    const ggml_tensor * kv_rows   = (dst->src[5] && dst->src[5]->type == GGML_TYPE_I32) ? dst->src[5] : nullptr;
    const ggml_tensor * bias      = dst->src[6];
    const ggml_tensor * bidxs     = dst->src[7];
    const ggml_tensor * k_exact   = dst->src[8];
    const ggml_tensor * v_exact   = dst->src[9];
    const ggml_tensor * exact_map = dst->src[10];

    const int64_t DK  = k->ne[0];
    const int64_t DV  = v->ne[0];
    const int64_t N_Q = q->ne[1];
    const int64_t H_Q = q->ne[2];
    const int64_t B   = q->ne[3];
    if (DK == 0 || DV == 0 || N_Q == 0 || H_Q == 0 || B == 0) return;

    float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    const auto is_kvc = [](ggml_type t) {
        return t == GGML_TYPE_OSCAR2 || t == GGML_TYPE_TQ2_QJL || t == GGML_TYPE_TQ3_QJL;
    };
    const bool k_kvc = is_kvc(k->type);
    const bool v_kvc = is_kvc(v->type);

    cudaStream_t stream = ctx.stream();

    // Fast native fused Split-KV decode (N_Q == 1, DK == DV in {128, 256}, saturates all Blackwell SMs!)
    if (k_kvc && (v_kvc || v->type == GGML_TYPE_F16) && N_Q == 1 && DK == DV && (DK == 128 || DK == 256) &&
        !kv_rows && !bias && !bidxs && max_bias == 0.0f && logit_softcap == 0.0f) {
        const int k_mode = kvc_mode_from_type(k->type);
        const int v_mode = kvc_mode_from_type(v->type);
        if (DK == 128) {
            launch_fattn_kv_compress_decode<1>(ctx, q, k, v, mask, sinks, k_exact, v_exact, exact_map, dst, scale, k_mode, v_mode);
        } else {
            launch_fattn_kv_compress_decode<2>(ctx, q, k, v, mask, sinks, k_exact, v_exact, exact_map, dst, scale, k_mode, v_mode);
        }
        return;
    }

    // Prefill / general path: GPU F16 dequant (with exact_map FP16 bypass!) -> standard CUDA MMA/Tile FA!
    ggml_cuda_pool_alloc<half> k_buf(ctx.pool());
    ggml_cuda_pool_alloc<half> v_buf(ctx.pool());
    ggml_tensor k_tmp = *k;
    ggml_tensor v_tmp = *v;
    ggml_tensor dst_tmp = *dst;
    dst_tmp.src[8] = dst_tmp.src[9] = dst_tmp.src[10] = nullptr;

    if (k_kvc) {
        const size_t n_el = (size_t) k->ne[0] * (size_t) k->ne[1] * (size_t) k->ne[2] * (size_t) k->ne[3];
        k_buf.alloc(n_el);
        k_tmp.type  = GGML_TYPE_F16;
        k_tmp.data  = k_buf.ptr;
        k_tmp.nb[0] = sizeof(half);
        k_tmp.nb[1] = k_tmp.nb[0] * (size_t) k->ne[0];
        k_tmp.nb[2] = k_tmp.nb[1] * (size_t) k->ne[1];
        k_tmp.nb[3] = k_tmp.nb[2] * (size_t) k->ne[2];
        k_tmp.view_src = nullptr;
        const dim3 grid((unsigned int) k->ne[1], (unsigned int) (k->ne[0] / 128), (unsigned int) (k->ne[2] * k->ne[3]));
        k_dequant_kv_compress_4d<half><<<grid, dim3(32U, 1U, 1U), 0, stream>>>(
            (const uint8_t *) k->data, (char *) k_tmp.data,
            k_exact ? (const char *) k_exact->data : nullptr,
            exact_map ? (const int32_t *) exact_map->data : nullptr,
            k->ne[1], k->ne[2],
            k->nb[1], k->nb[2], k->nb[3],
            k_tmp.nb[1], k_tmp.nb[2], k_tmp.nb[3],
            k_exact ? k_exact->nb[1] : 0U, k_exact ? k_exact->nb[2] : 0U, k_exact ? k_exact->nb[3] : 0U, k_exact ? k_exact->ne[3] : 1,
            exact_map ? exact_map->nb[1] : 0U, exact_map ? exact_map->ne[1] : 1,
            kvc_mode_from_type(k->type), (int) ggml_type_size(k->type), 1);
        dst_tmp.src[1] = &k_tmp;
    }
    if (v_kvc) {
        const size_t n_el = (size_t) v->ne[0] * (size_t) v->ne[1] * (size_t) v->ne[2] * (size_t) v->ne[3];
        v_buf.alloc(n_el);
        v_tmp.type  = GGML_TYPE_F16;
        v_tmp.data  = v_buf.ptr;
        v_tmp.nb[0] = sizeof(half);
        v_tmp.nb[1] = v_tmp.nb[0] * (size_t) v->ne[0];
        v_tmp.nb[2] = v_tmp.nb[1] * (size_t) v->ne[1];
        v_tmp.nb[3] = v_tmp.nb[2] * (size_t) v->ne[2];
        v_tmp.view_src = nullptr;
        const dim3 grid((unsigned int) v->ne[1], (unsigned int) (v->ne[0] / 128), (unsigned int) (v->ne[2] * v->ne[3]));
        k_dequant_kv_compress_4d<half><<<grid, dim3(32U, 1U, 1U), 0, stream>>>(
            (const uint8_t *) v->data, (char *) v_tmp.data,
            v_exact ? (const char *) v_exact->data : nullptr,
            exact_map ? (const int32_t *) exact_map->data : nullptr,
            v->ne[1], v->ne[2],
            v->nb[1], v->nb[2], v->nb[3],
            v_tmp.nb[1], v_tmp.nb[2], v_tmp.nb[3],
            v_exact ? v_exact->nb[1] : 0U, v_exact ? v_exact->nb[2] : 0U, v_exact ? v_exact->nb[3] : 0U, v_exact ? v_exact->ne[3] : 1,
            exact_map ? exact_map->nb[1] : 0U, exact_map ? exact_map->ne[1] : 1,
            kvc_mode_from_type(v->type), (int) ggml_type_size(v->type), 0);
        dst_tmp.src[2] = &v_tmp;
    }

    ggml_cuda_flash_attn_ext(ctx, &dst_tmp);
}

void ggml_cuda_op_kv_2kb_encode(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * z   = dst->src[0];
    const ggml_tensor * idx = dst->src[1];
    const dim3 grid((unsigned int) z->ne[1], (unsigned int) (z->ne[0] / 32), (unsigned int) z->ne[2]);
    if (grid.x == 0 || grid.y == 0 || grid.z == 0) return;
    cudaStream_t stream = ctx.stream();
    if (idx->type == GGML_TYPE_I64) {
        k_kv_2kb_encode_rows<int64_t><<<grid, dim3(32U, 1U, 1U), 0, stream>>>(
            (const char *) z->data, (const char *) idx->data, (uint8_t *) dst->data,
            z->nb[1], z->nb[2], idx->nb[0], idx->nb[1], idx->ne[1],
            dst->nb[1], dst->nb[2], dst->ne[1]);
    } else {
        k_kv_2kb_encode_rows<int32_t><<<grid, dim3(32U, 1U, 1U), 0, stream>>>(
            (const char *) z->data, (const char *) idx->data, (uint8_t *) dst->data,
            z->nb[1], z->nb[2], idx->nb[0], idx->nb[1], idx->ne[1],
            dst->nb[1], dst->nb[2], dst->ne[1]);
    }
}

void ggml_cuda_op_kv_2kb_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q         = dst->src[0];
    const ggml_tensor * codes     = dst->src[1];
    const ggml_tensor * wk        = dst->src[2];
    const ggml_tensor * wv        = dst->src[3];
    const ggml_tensor * k_exact   = dst->src[4];
    const ggml_tensor * v_exact   = dst->src[5];
    const ggml_tensor * exact_map = dst->src[6];
    const ggml_tensor * mask      = dst->src[7];
    const ggml_tensor * sinks     = dst->src[8];

    const int32_t d_head       = (int32_t) q->ne[0];
    const int32_t N_Q          = (int32_t) q->ne[1];
    const int32_t H_Q          = (int32_t) q->ne[2];
    const int32_t B            = (int32_t) q->ne[3];
    const int32_t n_lat_blocks = (int32_t) (codes->ne[0] / 18);
    const int32_t off_raw      = ggml_get_op_params_i32(dst, 1);
    const int32_t off_mod      = ((off_raw % n_lat_blocks) + n_lat_blocks) % n_lat_blocks;
    const int32_t slice_blocks = ggml_get_op_params_i32(dst, 2);
    const float   scale        = ggml_get_op_params_f32(dst, 0);
    if (H_Q == 0 || N_Q == 0 || B == 0) return;

    const size_t smem_bytes = ((size_t) slice_blocks * 32U * 3U + (size_t) d_head * 2U + 4U) * sizeof(float);
    const dim3 grid((unsigned int) H_Q, (unsigned int) N_Q, (unsigned int) B);
    cudaStream_t stream = ctx.stream();
    if (smem_bytes > 48U * 1024U) {
        cudaFuncSetAttribute(k_fattn_ggml_2kb, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem_bytes);
    }
    k_fattn_ggml_2kb<<<grid, dim3(64U, 1U, 1U), smem_bytes, stream>>>(
        (const char *) q->data, (const uint8_t *) codes->data,
        (const float *) wk->data, (const float *) wv->data,
        k_exact ? (const char *) k_exact->data : nullptr,
        v_exact ? (const char *) v_exact->data : nullptr,
        exact_map ? (const char *) exact_map->data : nullptr,
        mask ? (const char *) mask->data : nullptr,
        sinks ? (const char *) sinks->data : nullptr,
        (char *) dst->data,
        (int32_t) codes->ne[1], d_head, n_lat_blocks, off_mod, slice_blocks,
        (int32_t) (H_Q / wk->ne[2]), scale * kKvcLog2E,
        q->nb[1], q->nb[2], q->ne[3] == 1 ? 0U : q->nb[3],
        codes->nb[1], codes->ne[2] == 1 ? 0U : codes->nb[2], (int32_t) codes->ne[2],
        wk->nb[2], wv->nb[2],
        k_exact ? k_exact->nb[1] : 0U, k_exact ? k_exact->nb[2] : 0U, k_exact ? k_exact->nb[3] : 0U, k_exact ? (int32_t) k_exact->ne[3] : 1,
        v_exact ? v_exact->nb[1] : 0U, v_exact ? v_exact->nb[2] : 0U, v_exact ? v_exact->nb[3] : 0U, v_exact ? (int32_t) v_exact->ne[3] : 1,
        exact_map ? exact_map->nb[1] : 0U, exact_map ? (int32_t) exact_map->ne[1] : 1,
        mask ? mask->nb[1] : 0U, mask ? mask->nb[2] : 0U, mask ? mask->nb[3] : 0U,
        mask ? (int32_t) mask->ne[2] : 1, mask ? (int32_t) mask->ne[3] : 1,
        sinks ? sinks->nb[0] : 0U, sinks ? sinks->nb[1] : 0U, sinks ? (int32_t) sinks->ne[1] : 1,
        dst->nb[1], dst->nb[2], dst->ne[3] == 1 ? 0U : dst->nb[3]);
}
