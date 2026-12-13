#pragma once
#include "ggml.h"

// Input leaves the caller fills per bin (via ggml_backend_tensor_set after alloc).
struct llama_embd_loss_inputs {
    ggml_tensor * pool_idx;  // I32 [n_seq_max]        flat token index of each sequence's last token (pad: 0)
    ggml_tensor * query_idx; // I32 [n_q_max]          rows of pooled matrix that are queries        (pad: 0)
    ggml_tensor * cand_idx;  // I32 [n_c_max]          rows of pooled matrix that are candidates     (pad: 0)
    ggml_tensor * labels;    // F32 [n_c_max, n_q_max] one-hot positive per query column (pad col: all-zero)
    ggml_tensor * sim_mask;  // F32 [n_c_max, n_q_max] additive mask: 0 = allowed, -1e9 = excluded
};

// Builds the InfoNCE loss subgraph on top of t_embd (F32 [n_embd, n_tokens]).
// Returns the scalar loss tensor (shape [1]) to pass to ggml_opt as `outputs`
// with GGML_OPT_LOSS_TYPE_SUM. All-zero label columns contribute exactly zero
// loss and zero gradient, so padded query slots are free.
//
// NOTE: ggml_cross_entropy_loss normalizes by ggml_nrows(sim) = n_q_max (the
// number of QUERY columns): the CPU kernel scales the summed CE by -1/nr
// (ggml_compute_forward_cross_entropy_loss_f32). The returned scalar is
// therefore (sum of per-query CE) / n_q_max. A caller wanting the sum over
// real queries must multiply by n_q_max (and then divide by the real,
// unpadded query count for loss-per-query reporting).
ggml_tensor * llama_embd_infonce_loss(
    ggml_context * ctx,
    ggml_tensor  * t_embd,
    int32_t n_seq_max,
    int32_t n_q_max,
    int32_t n_c_max,
    float   temperature,
    llama_embd_loss_inputs * out_inputs);
