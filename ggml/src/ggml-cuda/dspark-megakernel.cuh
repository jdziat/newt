#pragma once

// ============================================================================
// Weights That Stay: Persistent On-Chip Vocab-Shard Megakernel for DSpark
//
// Targets:
//   - NVIDIA Blackwell (sm_120) & DGX Spark (sm_121) - persistent warp-tiled CTA
//   - Ampere/Hopper (sm_80..sm_90) fallback - identical bit-exact warp reduction
//
// Keeps vocab-shard weights (w2, w2_b) and Markov/RNN state resident on-chip
// across `steps = 0 .. n_steps - 1` serial draft iterations in a single kernel
// launch, exchanging only compact hidden/state vectors + device-side top-1
// argmax + online-softmax confidence (`max(softmax)`) and `p_min` early-stop.
//
// Pure C/C++ compatible header (ZERO CUDA SDK headers required in callers).
// ============================================================================

#include "ggml.h"
#include "ggml-backend.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ggml_dspark_megakernel_params {
    // Inputs (contiguous FP32 / I32)
    const float   * base_logits;   // [n_blocks, n_steps, n_vocab]
    const float   * w1;            // [n_vocab_in, rank]
    const float   * w2;            // [n_vocab, rank]
    const float   * w2_b;          // optional [n_vocab] (NULL if none)

    // Optional RNN head (Inkling2 / recurrent DSpark)
    const float   * hidden;        // optional [n_blocks, n_steps, n_embd]
    const float   * f_rnn;         // optional [n_blocks, n_embd]
    const float   * joint_proj;    // optional [3 * rank, n_joint] (row-major)
    const float   * joint_proj_b;  // optional [3 * rank]

    // Optional calibrated confidence head
    const float   * conf_inp;      // optional [n_blocks, n_steps, n_embd]
    const float   * conf_proj;     // optional [n_embd + rank]
    const float   * conf_proj_b;   // optional [1]

    // Optional draft-to-target vocab map
    const int32_t * d2t;           // optional [n_vocab]

    // Per-block initial committed anchor token
    const int32_t * anchor_tokens; // [n_blocks]

    // Outputs
    int32_t       * out_tokens;    // [n_blocks, n_steps]
    float         * out_probs;     // [n_blocks, n_steps] max(softmax(col))
    float         * out_confs;     // [n_blocks, n_steps] calibrated conf or max_prob
    int32_t       * out_n_steps;   // [n_blocks] emitted step count in [0, n_steps]

    // Dimensions
    int32_t         n_blocks;
    int32_t         n_steps;
    int32_t         n_vocab;
    int32_t         n_vocab_in;
    int32_t         rank;
    int32_t         n_embd;
    int32_t         n_joint;

    // Head parameters
    float           softcap;       // <= 0.0f disables softcap
    float           p_min;         // <= 0.0f disables confidence early-stopping

    // Optional opaque stream (cudaStream_t cast to void*, NULL = default stream)
    void          * stream;
} ggml_dspark_megakernel_params;

// Launch persistent DSpark megakernel on device pointers. Returns 0 on success.
GGML_BACKEND_API int ggml_cuda_dspark_megakernel_walk_device(
        const ggml_dspark_megakernel_params * dev_params);

// Plugin-safe host-buffer entry point registered via ggml_backend_cuda_reg_get_proc_address.
// Uploads inputs, launches persistent megakernel, synchronizes, downloads compact outputs.
// Returns 0 on success, non-zero on error/unsupported args.
GGML_BACKEND_API int ggml_cuda_dspark_megakernel_walk(
        const ggml_dspark_megakernel_params * host_params);

#ifdef __cplusplus
}
#endif
