#pragma once

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

// DeepSeek V4 Flash DSpark draft (Task 16B): the draft state (3 stage rings of window + R slots) and the draft graphs behind a C handle, for common/speculative.cpp
// (`--spec-type dspark`). Rows are the main model's DSpark hidden rows (LLAMA_DSV4_DSPARK_HIDDEN=1 exports them through llama_get_embeddings_raw_ith, one
// per OUTPUT row, width = llama_dsv4_draft_width()). See src/llama-memory-dsv4-draft.h for the rollback rule.
struct llama_dsv4_draft_handle;

// Host ring of the DSpark target hidden rows (Task 16D): with LLAMA_DSV4_DSPARK_HIDDEN=1 the context keeps the hidden row (width = n_target * n_embd floats) of the last
// (window + rollback) decoded POSITIONS, taken from EVERY row of every ubatch (not only the output rows), so a long prompt that ends in a short ubatch still gives the draft its
// whole window. nullptr when the position was never decoded, was overwritten by a later position of the same slot, or the tap is off. Valid until the next decode.
LLAMA_API const float * llama_dsv4_hidden_row(llama_context * ctx, int64_t pos);
// the same for the sequence (slot) `seq`: every sequence has its own ring (several slots under LLAMA_DSV4_DSPARK_MULTI); llama_dsv4_hidden_row is sequence 0
LLAMA_API const float * llama_dsv4_hidden_row_seq(llama_context * ctx, int32_t seq, int64_t pos);

// true: the model is a deepseek4 GGUF that carries the DSpark stages (converter --include-mtp)
LLAMA_API bool llama_model_has_dspark(const llama_model * model);

// nullptr (and a logged error) when the model has no stages or its stage weights are not in host memory. R = the target memory's rollback capacity
// (llama_memory_spec_rollback_max of ctx_tgt).
LLAMA_API llama_dsv4_draft_handle * llama_dsv4_draft_init(const llama_model * model, const llama_context * ctx_tgt, int32_t n_threads);
LLAMA_API void     llama_dsv4_draft_free (llama_dsv4_draft_handle * h);
LLAMA_API void     llama_dsv4_draft_clear(llama_dsv4_draft_handle * h);
LLAMA_API int64_t  llama_dsv4_draft_width(const llama_dsv4_draft_handle * h);    // floats per hidden row
LLAMA_API int32_t  llama_dsv4_draft_block(const llama_dsv4_draft_handle * h);    // drafted tokens per call
LLAMA_API int64_t  llama_dsv4_draft_n_tokens(const llama_dsv4_draft_handle * h); // context positions held
LLAMA_API int64_t  llama_dsv4_draft_known_lo(const llama_dsv4_draft_handle * h);
// rows [n][width] of positions pos0 ..; true on success (see llama_dsv4_draft::extend)
LLAMA_API bool     llama_dsv4_draft_extend(llama_dsv4_draft_handle * h, const float * rows, int64_t pos0, int64_t n);
// truncate to p0 positions; false (unchanged) beyond the rollback capacity
LLAMA_API bool     llama_dsv4_draft_seq_rm(llama_dsv4_draft_handle * h, int64_t p0);
// draft the block after the context [0, n_tokens()): ids[block], conf[block] (raw confidence logits) are written; false on failure
LLAMA_API bool     llama_dsv4_draft_run(llama_dsv4_draft_handle * h, int32_t anchor, int32_t * ids, float * conf);

// Task 16E: the adaptive block length + the "never slower than plain" gate of src/llama-spec-dsv4.h (dsv4_spec_pick_len / dsv4_spec_gate) behind C calls.
// v[n] = the measured verify time (ms) of n + 1 rows (v[0] = a plain step), n_v entries.
// pick_len: the block length k in [0, k_max] that maximizes the expected committed tokens per ms given the raw confidence logits conf[k_max].
LLAMA_API int32_t llama_dsv4_pick_len(const float * conf, int32_t k_max, const double * v, int32_t n_v);
struct llama_dsv4_gate_handle;
LLAMA_API llama_dsv4_gate_handle * llama_dsv4_gate_init(const double * v, int32_t n_v, double thr, int32_t skip_steps, int32_t max_skip);
LLAMA_API void   llama_dsv4_gate_free(llama_dsv4_gate_handle * h);
LLAMA_API bool   llama_dsv4_gate_skip(llama_dsv4_gate_handle * h);                                   // true: this step does not draft
LLAMA_API void   llama_dsv4_gate_observe(llama_dsv4_gate_handle * h, int32_t k, int32_t committed, double draft_ms);
LLAMA_API void   llama_dsv4_gate_reset(llama_dsv4_gate_handle * h);
LLAMA_API double llama_dsv4_gate_ema(const llama_dsv4_gate_handle * h);                              // tokens per ms (< 0: no estimate)
LLAMA_API int32_t llama_dsv4_gate_skip_left(const llama_dsv4_gate_handle * h);
LLAMA_API uint64_t llama_dsv4_gate_n_skipped(const llama_dsv4_gate_handle * h);

// Task 18B: the DSpark + suffix-decoding hybrid (src/llama-dsv4-hybrid-ctrl.h) behind C calls. One handle per slot; the history is committed tokens + the anchor.
//   llama_dsv4_hybrid_sync(h, committed, n, anchor);                 // makes the suffix index hold committed[0 .. n) + anchor (incremental; rebuilt when the stream restarted)
//   run = llama_dsv4_hybrid_begin(h, k_cap);                          // 1: run the DSpark draft now, 0: skip it this step
//   k   = llama_dsv4_hybrid_finish(h, ids, conf, n, ms, out, cap, &src);  // the candidate to verify; out[0 .. k); src 0 none / 1 suffix / 2 dspark / 3 merged
//   ... verify ...; llama_dsv4_hybrid_end(h, committed, next, n_next); // committed = 1 + accepted drafts; next = the target's tokens after the anchor
struct llama_dsv4_hybrid_handle;
LLAMA_API llama_dsv4_hybrid_handle * llama_dsv4_hybrid_init(const double * v, int32_t n_v, double dspark_ms, double suffix_ms, double margin, int32_t k_suffix_max,
                                                                         double gate_thr, int32_t skip_steps, int32_t max_skip);
LLAMA_API void     llama_dsv4_hybrid_free(llama_dsv4_hybrid_handle * h);
LLAMA_API void     llama_dsv4_hybrid_reset(llama_dsv4_hybrid_handle * h);
LLAMA_API void     llama_dsv4_hybrid_sync(llama_dsv4_hybrid_handle * h, const int32_t * committed, int64_t n, int32_t anchor);
LLAMA_API int32_t  llama_dsv4_hybrid_begin(llama_dsv4_hybrid_handle * h, int32_t k_cap);
LLAMA_API int32_t  llama_dsv4_hybrid_finish(llama_dsv4_hybrid_handle * h, const int32_t * ids, const float * conf, int32_t n, double dspark_ms, int32_t * out, int32_t cap, int32_t * src);
LLAMA_API void     llama_dsv4_hybrid_end(llama_dsv4_hybrid_handle * h, int32_t committed, const int32_t * next, int32_t n_next);
// counters: [steps, suffix, dspark, merged, none, dspark preempted by the suffix, dspark gate skips, suffix gate skips]
LLAMA_API void     llama_dsv4_hybrid_stats(const llama_dsv4_hybrid_handle * h, uint64_t * out8);

#ifdef __cplusplus
}
#endif
