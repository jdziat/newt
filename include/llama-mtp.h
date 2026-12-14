#pragma once

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_tensor;
struct llama_mtp;

// Initialize MTP context from a model with nextn_predict_layers > 0.
// Defaults to prefer_gpu = true (GPU primary + CPU fallback scheduler),
// overridable via LLAMA_MTP_FORCE_CPU=1.
// Returns nullptr if the model has no MTP layers.
LLAMA_API llama_mtp * llama_mtp_init(const llama_model * model);

// Initialize MTP context with explicit GPU preference.
// When prefer_gpu is true (and LLAMA_MTP_FORCE_CPU is not set to a truthy value),
// inspects the MTP layer / model weights' backend device or falls back to the primary GPU
// backend (CUDA/Vulkan/HIP/Metal) via ggml_backend_sched with CPU fallback.
LLAMA_API llama_mtp * llama_mtp_init_ex(const llama_model * model, bool prefer_gpu);

LLAMA_API void llama_mtp_free(llama_mtp * mtp);

// Query whether this MTP module is backed by a GPU primary backend.
LLAMA_API bool llama_mtp_is_gpu(const llama_mtp * mtp);

// Run one MTP forward step.
// h_last: final hidden state from main model [n_embd] (before output_norm).
//         If nullptr, reuses the last device-resident MTP hidden state (if available).
// t_prev: last sampled token id.
// Returns pointer to logits array [n_vocab], valid until next eval call.
LLAMA_API float * llama_mtp_eval(llama_mtp * mtp, const float * h_last, llama_token t_prev);

// Run an unrolled n_steps GPU-resident MTP draft chain:
//   - h_last: host hidden state [n_embd], or nullptr to continue from the device-resident MTP hidden state.
//   - seed_token: initial token id for step 0.
//   - n_steps: number of autoregressive MTP draft steps to unroll (>= 1).
//   - out_tokens: caller-allocated array of n_steps tokens receiving GPU argmax draft token ids.
//   - out_probs: optional caller-allocated array of n_steps floats receiving max softmax prob per step (may be nullptr).
// Keeps intermediate hidden states and argmax token ids resident on device across all n_steps,
// copying back only the n_steps scalar token ids (and optional n_steps scalar probabilities).
// Returns the number of drafted tokens written (n_steps on success, 0 on error).
LLAMA_API int llama_mtp_draft_chain(
    llama_mtp   * mtp,
    const float      * h_last,
    llama_token   seed_token,
    int                n_steps,
    llama_token * out_tokens,
    float            * out_probs);

// Device-tensor variant of llama_mtp_draft_chain:
// Accepts a device-resident F32 tensor [n_embd] (or [n_embd, 1]) directly to avoid host->device copies.
LLAMA_API int llama_mtp_draft_chain_tensor(
    llama_mtp     * mtp,
    struct ggml_tensor * h_last_tensor,
    llama_token     seed_token,
    int                  n_steps,
    llama_token   * out_tokens,
    float              * out_probs);

// Get the MTP module's hidden state after the last eval or draft_chain (lazy host copy).
// Returns pointer to hidden state [n_embd], valid until next eval/draft_chain call.
LLAMA_API float * llama_mtp_get_hidden(llama_mtp * mtp);

// Get the MTP module's persistent device-resident hidden state tensor [n_embd, 1] (or nullptr if uninitialized).
LLAMA_API struct ggml_tensor * llama_mtp_get_hidden_tensor(llama_mtp * mtp);

// Check if a model has MTP layers.
LLAMA_API bool llama_model_has_mtp(const llama_model * model);

#ifdef __cplusplus
}
#endif
