#pragma once

// TurboQuant + QJL (Google Research, ICLR 2026):
// Online rotated KV vector quantization with beta/Gaussian Lloyd-Max scalar quantization
// (2-bit or 3-bit) plus a 1-bit Quantized Johnson-Lindenstrauss (QJL) residual sketch for
// provably unbiased attention inner-product estimation.
//
// Mathematical formulation:
//   1. Orthogonal rotation R = (1 / sqrt(d)) * H_d * D_R  (FWHT with deterministic per-head signs).
//      Strict isometry: ||R x||_2 == ||x||_2 and <R q, R k> == <q, k>.
//   2. Unit-sphere normalization u = (R x) / ||x||_2. For high-dim rotated vectors,
//      sqrt(d) * u_i ~ N(0, 1), quantized via exact Lloyd-Max centroids scaled by 1 / sqrt(d).
//   3. Residual r = u - u_hat, with ||r||_2 stored in FP16 and 1-bit sign sketch
//      s = sign(S r) in {-1, +1}^d, where S = H_d * D_S is an unnormalized signed-Hadamard
//      JL projection (orthogonal up to sqrt(d): S^T S = d * I).
//   4. Unbiased inner-product estimator for q_rot = R q and q_jl = S q_rot:
//        dot_est = ||x||_2 * <q_rot, u_hat>
//                + ||x||_2 * ||r||_2 * sqrt(pi / 2) / d * sum_i (q_jl[i] * s_i)
//      Since E[(S q_rot)_i * sign((S r)_i)] = sqrt(2 / pi) * <q_rot, r> / ||r||_2,
//      E[dot_est] == <q, x> identically (zero contraction bias).
//   5. Exact packed storage per d = 128 vector:
//        - bits = 2 + QJL: 32 B (2-bit) + 16 B (QJL) + 4 B (FP16 norm_x, norm_r) = 52 B (3.25 bpw)
//        - bits = 3 + QJL: 48 B (3-bit) + 16 B (QJL) + 4 B (FP16 norm_x, norm_r) = 68 B (4.25 bpw)
//        - bits = 2 plain: 32 B (2-bit) + 2 B (FP16 norm_x)                      = 34 B (2.125 bpw)
//        - bits = 3 plain: 48 B (3-bit) + 2 B (FP16 norm_x)                      = 50 B (3.125 bpw)

#include "llama.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#include <vector>
extern "C" {
#endif

// -------------------------------------------------------------------------------------------------
// Deterministic Per-Head Seeds & Fast Walsh-Hadamard / JL Transforms
// -------------------------------------------------------------------------------------------------

// Derive a deterministic, well-mixed 64-bit seed for a given (layer, kv_head, R vs S, K vs V).
LLAMA_API uint64_t llama_tq_head_seed(
    uint64_t base_seed,
    int32_t  layer,
    int32_t  kv_head,
    bool     is_jl,
    bool     is_value);

// In-place orthogonal randomized Fast Walsh-Hadamard Transform:
//   x <- (1 / sqrt(d)) * H_d * (D_seed * x)
// Requires power-of-2 d >= 2 (e.g. 64, 128, 256). Strictly norm-preserving (||R x||_2 == ||x||_2).
LLAMA_API bool llama_tq_fwht_rotate(
    float    * x,
    int32_t    d,
    uint64_t   seed);

// In-place exact inverse (transpose) of `llama_tq_fwht_rotate`:
//   x <- D_seed * ((1 / sqrt(d)) * H_d * x)
// Satisfies `unrotate(rotate(x, seed), seed) == x`.
LLAMA_API bool llama_tq_fwht_unrotate(
    float    * x,
    int32_t    d,
    uint64_t   seed);

// In-place fast signed-Hadamard JL projection (orthogonal up to sqrt(d)):
//   x <- H_d * (D_jl_seed * x),  ||S x||_2 == sqrt(d) * ||x||_2.
LLAMA_API bool llama_tq_jl_project(
    float    * x,
    int32_t    d,
    uint64_t   jl_seed);

// In-place adjoint of `llama_tq_jl_project`:
//   x <- D_jl_seed * (H_d * x),  satisfies S^T S = d * I.
LLAMA_API bool llama_tq_jl_adjoint(
    float    * x,
    int32_t    d,
    uint64_t   jl_seed);

// Precompute rotated query `q_rot_out = R q` and JL-projected query `q_jl_out = S q_rot_out`
// once per attention query before scoring all `n_kv` keys.
// `q_jl_out` may be nullptr when QJL is disabled.
LLAMA_API bool llama_tq_qjl_prepare_query(
    const float * q,
    float       * q_rot_out,
    float       * q_jl_out,
    int32_t       d,
    uint64_t      rot_seed,
    uint64_t      jl_seed);

// -------------------------------------------------------------------------------------------------
// Lloyd-Max Centroids & Packed Vector Layout
// -------------------------------------------------------------------------------------------------

// Returns exact packed byte size for one vector of power-of-2 dimension `d >= 8`
// at `bits` in {2, 3}, with or without the 1-bit QJL residual sketch.
// Returns 0 on invalid arguments.
LLAMA_API size_t llama_tq_qjl_vec_bytes(
    int32_t d,
    int32_t bits,
    bool    with_qjl);

// Returns pointer to exact unit-Gaussian N(0, 1) Lloyd-Max centroids:
//   - bits == 2: 4 floats ({-1.510418, -0.452780, +0.452780, +1.510418})
//   - bits == 3: 8 floats ({-2.151946, -1.343909, -0.756005, -0.245094,
//                           +0.245094, +0.756005, +1.343909, +2.151946})
// Returns nullptr for unsupported bit widths.
LLAMA_API const float * llama_tq_lloyd_max_centroids(int32_t bits);

// -------------------------------------------------------------------------------------------------
// Quantization, Unbiased Inner Product, Batch Scoring & Value Reconstruction
// -------------------------------------------------------------------------------------------------

// Quantize a single FP32 vector `x[0..d-1]` into `dst[0..dst_bytes-1]` using TurboQuant + QJL.
// Requires `d >= 8` (power of 2), `bits` in {2, 3}, and `dst_bytes >= llama_tq_qjl_vec_bytes(...)`.
LLAMA_API bool llama_tq_qjl_quantize(
    const float * x,
    int32_t       d,
    int32_t       bits,
    bool          with_qjl,
    uint64_t      rot_seed,
    uint64_t      jl_seed,
    uint8_t     * dst,
    size_t        dst_bytes);

// Unbiased inner-product estimator <q, k> from pre-rotated `q_rot = R q`,
// JL-projected `q_jl = S q_rot` (nullable when `with_qjl == false`), and packed key `packed_k`.
LLAMA_API float llama_tq_qjl_dot(
    const float   * q_rot,
    const float   * q_jl,
    const uint8_t * packed_k,
    int32_t         d,
    int32_t         bits,
    bool            with_qjl);

// Compute scaled attention logits `scores_out[j] = scale * <q, k_j>` for all `j in [0, n_kv)`
// against contiguous packed keys `packed_keys` (stride = `llama_tq_qjl_vec_bytes(d, bits, with_qjl)`).
LLAMA_API bool llama_tq_qjl_score_batch(
    const float   * q,
    const uint8_t * packed_keys,
    int32_t         n_kv,
    int32_t         d,
    int32_t         bits,
    bool            with_qjl,
    uint64_t        rot_seed,
    uint64_t        jl_seed,
    float           scale,
    float         * scores_out);

// Reconstruct a single quantized value vector `v_out[0..d-1]` from `packed_v`.
// When `with_qjl` is true, applies the MMSE 1-bit residual back-projection
//   r_hat = (norm_r * sqrt(2 / pi) / d) * S^T s
// before unrotating via R^T.
LLAMA_API bool llama_tq_qjl_dequant_v(
    const uint8_t * packed_v,
    int32_t         d,
    int32_t         bits,
    bool            with_qjl,
    uint64_t        rot_seed,
    uint64_t        jl_seed,
    float         * v_out);

// Compute weighted attention value aggregation `out_v = sum_{j=0}^{n_kv-1} weights[j] * dequant(v_j)`
// using linearity of R^T and S^T (only ONE S^T and ONE R^T pass for the entire sequence!).
LLAMA_API bool llama_tq_qjl_weighted_sum_v(
    const float   * weights,
    const uint8_t * packed_vals,
    int32_t         n_kv,
    int32_t         d,
    int32_t         bits,
    bool            with_qjl,
    uint64_t        rot_seed,
    uint64_t        jl_seed,
    float         * out_v);

#ifdef __cplusplus
} // extern "C"

// -------------------------------------------------------------------------------------------------
// C++ KV Cache Wrapper: `llama_turboquant_kv_cache`
// -------------------------------------------------------------------------------------------------

struct llama_tq_kv_config {
    int32_t  n_layers   = 1;
    int32_t  n_heads_kv = 1;
    int32_t  head_dim   = 128;
    int32_t  k_bits     = 3;                    // 2 or 3
    int32_t  v_bits     = 3;                    // 2 or 3
    bool     k_use_qjl  = true;                 // 1-bit QJL residual on keys (unbiased dot product)
    bool     v_use_qjl  = true;                 // 1-bit QJL MMSE residual on values (optional)
    uint64_t base_seed  = 0x54514A4C4B563031ULL; // "TQJLKV01"
};

class LLAMA_API llama_turboquant_kv_cache {
public:
    explicit llama_turboquant_kv_cache(const llama_tq_kv_config & cfg = {});

    bool valid() const { return valid_; }

    void clear();
    void clear_layer(int32_t layer);

    // Reserve capacity for `n_tokens` per (layer, kv_head) to avoid reallocations.
    void reserve(int32_t n_tokens);

    // Quantize and append one (K, V) token vector pair to `(layer, kv_head)`.
    bool append(int32_t layer, int32_t kv_head, const float * k_vec, const float * v_vec);

    // Current number of stored tokens in `(layer, kv_head)`.
    int32_t seq_len(int32_t layer, int32_t kv_head) const;

    // Score query `q_vec[head_dim]` against stored keys `[0..n_tokens-1]` of `(layer, kv_head)`.
    // If `max_tokens < 0`, scores all stored tokens.
    bool score(
        int32_t       layer,
        int32_t       kv_head,
        const float * q_vec,
        float         scale,
        float       * scores_out,
        int32_t       max_tokens = -1) const;

    // Aggregate stored quantized values weighted by `attn_weights[0..n_tokens-1]` into `out_v[head_dim]`.
    bool aggregate_v(
        int32_t       layer,
        int32_t       kv_head,
        const float * attn_weights,
        int32_t       n_tokens,
        float       * out_v) const;

    // Full single-head attention pass: score -> optional additive mask -> softmax -> weighted V sum.
    // `optional_mask` (if non-null) has length `seq_len(layer, kv_head)` with 0.0f / -INFINITY entries.
    bool attend(
        int32_t       layer,
        int32_t       kv_head,
        const float * q_vec,
        float         scale,
        float       * out_v,
        const float * optional_mask = nullptr) const;

    // Dequantize a single stored V vector at `token_pos` into `out_v[head_dim]`.
    bool dequant_v(int32_t layer, int32_t kv_head, int32_t token_pos, float * out_v) const;

    // Exact compressed K + V payload bytes currently stored across all layers/heads.
    size_t memory_bytes() const;

    // Equivalent FP16 (2 bytes/coord) K + V bytes for the exact same stored tokens.
    size_t fp16_equivalent_bytes() const;

    // Compression ratio `fp16_equivalent_bytes() / memory_bytes()` (0.0 if empty).
    double compression_ratio_vs_fp16() const;

    size_t k_vec_bytes() const { return k_stride_; }
    size_t v_vec_bytes() const { return v_stride_; }

    double bits_per_coord_k() const {
        return (cfg_.head_dim > 0) ? (8.0 * (double) k_stride_ / (double) cfg_.head_dim) : 0.0;
    }
    double bits_per_coord_v() const {
        return (cfg_.head_dim > 0) ? (8.0 * (double) v_stride_ / (double) cfg_.head_dim) : 0.0;
    }

    const llama_tq_kv_config & config() const { return cfg_; }

private:
    struct head_storage {
        std::vector<uint8_t> k_data;
        std::vector<uint8_t> v_data;
        int32_t              n_tokens = 0;
    };

    const head_storage * get_head(int32_t layer, int32_t kv_head) const;
    head_storage       * get_head_mut(int32_t layer, int32_t kv_head);

    llama_tq_kv_config   cfg_;
    bool                      valid_    = false;
    size_t                    k_stride_ = 0;
    size_t                    v_stride_ = 0;
    std::vector<head_storage> heads_;
};

#endif // __cplusplus
