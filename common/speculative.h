#pragma once

#include "llama.h"
#include "llama-pearl-spec.h"
#include "common.h"

#include <cstdint>
#include <vector>

struct common_speculative;

// comma separated list of all types
std::string common_speculative_type_name_str();

// convert string to type
enum common_speculative_type common_speculative_type_from_name(const std::string & name);

// convert type to string
std::string common_speculative_type_to_str(enum common_speculative_type type);

// check if the llama_context is compatible for speculative decoding
// note: clears the memory of the context
bool common_speculative_is_compat(llama_context * ctx_tgt);

common_speculative * common_speculative_init(
        common_params_speculative & params,
        llama_context             * ctx_tgt,
        int32_t                          seq_id = 0);   // the target sequence (server slot) this state drafts for; only the DSpark drafter reads it (hidden rows are per sequence)

void common_speculative_free(common_speculative * spec);

// optionally call once at the beginning of a new generation
void common_speculative_begin(common_speculative * spec, const llama_tokens & prompt);

// sample up to n_draft tokens and add them to the batch using the draft model
llama_tokens common_speculative_draft(
                     common_speculative * spec,
        const common_params_speculative & params,
                     const llama_tokens & prompt,
                            llama_token   id_last);

// informs the speculative decoder that n_accepted tokens were accepted by the target model
void common_speculative_accept(common_speculative * spec, uint16_t n_accepted);

// print statistics about the speculative decoding
void common_speculative_print_stats(const common_speculative * spec);

// ZAYA1.5 Single-Forward self-speculative helpers (verify + bidirectional mask canvas in 1 forward pass)
bool         common_speculative_is_zaya_sf(const common_speculative * spec);
llama_token  common_speculative_zaya_sf_mask_token(const common_speculative * spec);
int32_t      common_speculative_zaya_sf_draft_len(const common_speculative * spec, int32_t n_draft_max);
int32_t      common_speculative_zaya_sf_canvas_len(const common_speculative * spec, int32_t n_draft);
llama_tokens common_speculative_zaya_sf_draft_from_canvas(
        common_speculative * spec,
        const common_params_speculative & params,
        int32_t canvas_row0,
        int32_t n_canvas,
        int32_t n_accepted,
        llama_token id_last,
        int32_t n_draft);

// Build a constant-size [id_last, draft_0..draft_{D-1}, MASK_0..MASK_{M-1}] batch for ZAYA1.5
// true single-forward masked verification (constant batch size keeps CUDA/HIP graphs enabled).
llama_zaya_sf_layout common_speculative_zaya_prepare_sf_batch(
        const common_speculative * spec,
        llama_batch              & batch,
        llama_token                id_last,
        const llama_tokens       & draft_tokens,
        int32_t                    fixed_n_draft,
        llama_pos                  n_past,
        llama_seq_id               seq_id = 0);

// True single-forward masked verification + next-block drafting: extracts exact masked hidden
// states `[n_verify + n_accepted + 1 ..]` from the verify pass and drafts the next block on GPU.
llama_tokens common_speculative_zaya_single_forward(
        common_speculative              * spec,
        const common_params_speculative & params,
        int32_t                           n_verify,
        int32_t                           n_accepted,
        llama_token                       t_bonus,
        int32_t                           n_draft);

// PEARL async overlap inspection helpers.
bool common_speculative_is_pearl(const common_speculative * spec);
bool common_speculative_pearl_stats(const common_speculative * spec, llama_pearl_stats * out_stats);
