#pragma once

// Internal DFlash2 (selector) graph builders — exposed for tests only.
//
// "DFlash2" here is upstream llama.cpp's dflash2-selector architecture
// (b10f9ca58: dynamic local convolution + candidate selector). It is NOT our
// internal "DFlash v2" (persistent KV materialization) — every dflash GGUF in
// the fleet is already that. The gate for the new architecture is the presence
// of the dflash.selector_hidden.weight tensor in the draft GGUF.
//
// These are shared statics by design so DEagle can adopt the selector later
// with identical tensor/key names (see study-dflash2.md §6).

#include "ggml.h"

#include <cstdint>

// Causal depthwise dynamic convolution within one block (single-block layout:
// the whole [hidden_size, n_tokens] tensor is one block; tap t reads pos-t,
// zero-padded at block start).
//   hidden : [hidden_size, n_tokens] F32 (contiguous)
//   dynamic: [2*kernel_size*n_groups, n_tokens] F32 (contiguous, from conv_proj)
//   base   : [hidden_size, kernel_size, 2] F32 static kernel
//   side   : 0 = pre (input-side), 1 = post (output-side)
// Returns [hidden_size, n_tokens] F32.
ggml_tensor * llama_dflash2_build_conv(
        ggml_context * ctx0,
        ggml_tensor  * hidden,
        ggml_tensor  * dynamic,
        ggml_tensor  * base,
        int            side,
        int64_t        kernel_size,
        int64_t        group_size);

// Candidate-selector lattice for one block (single-block layout).
//   logits    : [n_vocab, block_size] F32 (already logit_scale/softcap-transformed)
//   hidden    : [n_embd_gate, block_size] F32 — post-output-norm hidden (gate input)
//   tokens    : [block_size] I32 — block token ids (tokens[0] = anchor)
//   sel_prev  : [rank, n_vocab] predecessor codebook
//   sel_next  : [rank, n_vocab] successor codebook
//   sel_hidden: [n_embd_gate, rank] gate projection
//   n_embd_row: packed row width (>= top_k*(top_k+1)); upstream packs into n_embd
// Returns the packed lattice [n_embd_row, block_size] F32:
//   row i = [top_k candidate ids as f32 | top_k*top_k scores | zero pad],
//   score(prev, next) at offset top_k + prev*top_k + next; row 0 is zeros.
ggml_tensor * llama_dflash2_build_selector(
        ggml_context * ctx0,
        ggml_tensor  * logits,
        ggml_tensor  * hidden,
        ggml_tensor  * tokens,
        ggml_tensor  * sel_prev,
        ggml_tensor  * sel_next,
        ggml_tensor  * sel_hidden,
        int64_t        n_embd_row,
        int32_t        top_k);
