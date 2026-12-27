#pragma once

// EAGLE-4 Low-Rank Draft LM Head (`d_model -> r -> n_vocab`)
//
// Factorizes a dense `[n_vocab, d_model]` LM head W into:
//   U : [r, d_model]  (F32 or F16)
//   V : [n_vocab, r]  (F32, F16, or Q8_0)
// such that `logits = V @ (U @ x)` approximates `W @ x` with >40-80% FLOP and
// weight-bandwidth reduction on large vocabularies (n_vocab = 151936..248320)
// without any vocabulary truncation.
//
// Factorization uses a zero-external-BLAS multi-core randomized power-iteration
// truncated SVD with cache-tiled Gram accumulation and optional importance
// weighting from token frequencies (`row_weights`) or hidden-state covariance
// (`col_weights` / `hidden_cov`).

#ifndef LLAMA_API
#    if defined(__has_include)
#        if __has_include("llama.h") && __has_include("ggml.h")
#            include "llama.h"
#        endif
#    endif
#endif

#ifndef LLAMA_API
#    ifdef LLAMA_SHARED
#        if defined(_WIN32) && !defined(__MINGW32__)
#            ifdef LLAMA_BUILD
#                define LLAMA_API __declspec(dllexport)
#            else
#                define LLAMA_API __declspec(dllimport)
#            endif
#        else
#            define LLAMA_API __attribute__ ((visibility ("default")))
#        endif
#    else
#        define LLAMA_API
#    endif
#endif

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum llama_lowrank_dtype {
    LLAMA_LOWRANK_F32  = 0,
    LLAMA_LOWRANK_F16  = 1,
    LLAMA_LOWRANK_Q8_0 = 2, // 32 weights per block: 2-byte F16 scale + 32 int8 quants (34 bytes/block)
};

struct llama_lowrank_fit_params {
    int32_t                       rank;           // target bottleneck rank r (e.g. 256, 512, 768)
    int32_t                       oversample;     // randomized SVD oversampling p (default 16)
    int32_t                       n_power_iters;  // power iteration steps q (default 2)
    int32_t                       n_threads;      // worker threads (<= 0 = auto)
    uint64_t                      seed;           // deterministic PRNG seed
    enum llama_lowrank_dtype u_dtype;        // F32 or F16 (default F32)
    enum llama_lowrank_dtype v_dtype;        // F32, F16, or Q8_0 (default Q8_0)
    bool                          balance_scales; // balance singular-value dynamic range across U and V (default true)
    float                         cov_damping;    // relative diagonal damping for hidden_cov Cholesky (default 1e-4)
    const float                 * row_weights;    // optional [n_vocab] >= 0 token frequency / importance weights
    const float                 * col_weights;    // optional [d_model] > 0 diagonal hidden variance E[x_j^2]
    const float                 * hidden_cov;     // optional [d_model, d_model] PSD hidden covariance E[x x^T]
};

struct llama_lowrank_head;

struct llama_lowrank_head_info {
    int32_t                       n_vocab;
    int32_t                       d_model;
    int32_t                       rank;
    enum llama_lowrank_dtype u_dtype;
    enum llama_lowrank_dtype v_dtype;
    uint64_t                      u_bytes;
    uint64_t                      v_bytes;
    uint64_t                      total_weight_bytes;
    uint64_t                      dense_f16_bytes;
    uint64_t                      dense_f32_bytes;
    double                        flop_reduction;      // 1 - lowrank_flops / dense_flops
    double                        bandwidth_reduction_vs_f16; // 1 - total_weight_bytes / dense_f16_bytes
};

// Default fit parameters for the requested rank.
LLAMA_API struct llama_lowrank_fit_params llama_lowrank_fit_params_default(int32_t rank);

// Factorize a dense F32 LM head W of shape [n_vocab, d_model] (row-major) into U [r, d_model] and V [n_vocab, r].
// Returns NULL on invalid arguments or allocation failure.
LLAMA_API struct llama_lowrank_head * llama_lowrank_head_fit_f32(
        const float                                * W,
        int32_t                                      n_vocab,
        int32_t                                      d_model,
        const struct llama_lowrank_fit_params * params);

// Factorize a dense F16 (IEEE 754 binary16 stored as uint16_t) LM head W of shape [n_vocab, d_model] (row-major).
LLAMA_API struct llama_lowrank_head * llama_lowrank_head_fit_f16(
        const uint16_t                             * W_f16,
        int32_t                                      n_vocab,
        int32_t                                      d_model,
        const struct llama_lowrank_fit_params * params);

// Free a low-rank head instance.
LLAMA_API void llama_lowrank_head_free(struct llama_lowrank_head * head);

// Query dimensions, dtypes, memory footprint, and theoretical FLOP/bandwidth reductions.
LLAMA_API struct llama_lowrank_head_info llama_lowrank_head_get_info(
        const struct llama_lowrank_head * head);

// Access the top-r singular values recorded during factorization (length = rank, or NULL).
LLAMA_API const float * llama_lowrank_head_singular_values(
        const struct llama_lowrank_head * head);

// Fast inference projection: computes `h_r = U @ x` then `logits = V @ h_r`.
//   hidden     : [n_tokens, d_model] row-major F32 input hidden states
//   n_tokens   : batch size (>= 1)
//   out_logits : [n_tokens, n_vocab] row-major F32 output logits
//   n_threads  : worker threads (<= 0 = auto, 1 = single-threaded)
// Returns true on success.
LLAMA_API bool llama_lowrank_head_forward_f32(
        const struct llama_lowrank_head * head,
        const float                          * hidden,
        int32_t                                n_tokens,
        float                                * out_logits,
        int32_t                                n_threads);

// Fast inference projection + fused top-K (or argmax for top_k == 1) extraction.
//   hidden         : [n_tokens, d_model] row-major F32 input hidden states
//   n_tokens       : batch size (>= 1)
//   top_k          : number of highest-logit tokens per input (1 <= top_k <= n_vocab)
//   out_ids        : [n_tokens, top_k] descending-sorted token ids
//   out_vals       : [n_tokens, top_k] corresponding logit values (may be NULL)
//   out_logits_opt : optional [n_tokens, n_vocab] full logit output (may be NULL to save memory traffic)
//   n_threads      : worker threads (<= 0 = auto, 1 = single-threaded)
// Returns true on success.
LLAMA_API bool llama_lowrank_head_topk_f32(
        const struct llama_lowrank_head * head,
        const float                          * hidden,
        int32_t                                n_tokens,
        int32_t                                top_k,
        int32_t                              * out_ids,
        float                                * out_vals,
        float                                * out_logits_opt,
        int32_t                                n_threads);

// Binary serialization: writes versioned SLRH file with FNV-1a integrity checksum.
LLAMA_API bool llama_lowrank_head_save(
        const struct llama_lowrank_head * head,
        const char                           * path);

// Binary deserialization: validates header, sizes, and FNV-1a checksum. Returns NULL on error.
LLAMA_API struct llama_lowrank_head * llama_lowrank_head_load(
        const char * path);

// Human-readable name for dtype enum.
LLAMA_API const char * llama_lowrank_dtype_name(enum llama_lowrank_dtype dtype);

#ifdef __cplusplus
} // extern "C"
#endif
