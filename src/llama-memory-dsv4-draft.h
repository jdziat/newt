#pragma once

#include "models/models.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdint>
#include <functional>
#include <vector>

//
// DeepSeek V4 Flash DSpark draft state (Task 16B): the per-stage window rings of the draft + the graph runs on them, a sibling of llama_memory_dsv4
// (src/llama-memory-dsv4.h) with the SAME rollback rule, so one driver can truncate both with one position.
//
// What the draft needs of the past (model.py DSparkAttention): per stage the K = V rows (`own wkv` of main_x,
// kv_norm, RoPE, fp8 sim) of the last `window` context positions. The draft block itself is rebuilt every call and never cached. So the state is
// 3 stages x (window + R) slots x head_dim F32, position p in slot p % (window + R):
//   * extend(rows, pos0, n): the rows of ACCEPTED positions only (the rejected tail of a verify batch never reaches the ring, so there is nothing to undo);
//   * seq_rm(p0): truncation to p0 positions (an accepted run that is dropped later: a prefix-reuse rollback, a regenerate). The row of position x is
//     overwritten by position x + window + R, so with n live positions the rows [p0 - window, p0) are intact iff n - p0 <= R: the same rule as the memory
//     class's window ring (dsv4_min_truncate_pos). A truncation by more than R refuses and changes nothing; the caller clear()s and re-extends.
//   * known_lo: the lowest position whose row was supplied (the server exports the hidden rows of OUTPUT tokens only, so after a long prompt only the last
//     rows are known): the draft masks the unknown slots, it just sees less context until the window refills. extend() at a position beyond n_tokens()
//     leaves a gap that is masked the same way.
// Snapshot (state_get / state_set): header + the rings in full: 3 x (128 + 64) x 512 x 4 = 1.125 MiB at production size (0.75 MiB without R).
//
// The graphs run on ONE backend: the CPU (the stage weights are host buffers: the tests, the CPU server) or, since Task 16E, the one device that holds ALL the stage
// weights (`--model-draft ... -ngld 99`, the draft on the rank-0 GPU), through a [device, CPU] scheduler; the rings follow the weights. The graph is rebuilt per call
// (a few ms on the tiny model; caching it is a later optimization).
//
class llama_dsv4_draft {
public:
    // backend = nullptr: a private CPU backend with n_threads
    llama_dsv4_draft(const llama_model & model, uint32_t rollback, ggml_backend_t backend = nullptr, int n_threads = 4);
    ~llama_dsv4_draft();
    llama_dsv4_draft(const llama_dsv4_draft &) = delete;
    llama_dsv4_draft & operator=(const llama_dsv4_draft &) = delete;

    // empty state (the rings are zeroed so a stale row can never leak)
    void clear();

    // hidden rows [n][width()] of the main model for positions pos0 .. pos0 + n - 1. pos0 may be < n_tokens() (rows recomputed after a rollback: truncates to pos0 first,
    // false + unchanged if that is more than R back) or > n_tokens() (a gap, masked). n >= 1.
    bool extend(const float * hidden_rows, int64_t pos0, int64_t n);
    // truncate to p0 positions; false (nothing changed) if the live end - p0 > R. p0 >= n_tokens() is a no-op (true).
    bool seq_rm(int64_t p0);
    // draft the block after the context [0, n_tokens()): the anchor is the (not yet decoded) next token at position n_tokens(); returns the block_size drafted tokens
    // (the tokens at n_tokens() + 1 ..) and, when conf != nullptr, the raw confidence logits (sigmoid = survival of the prefix, see dsv4_spec_conf_cut)
    bool draft(int32_t anchor, std::vector<int32_t> & ids, std::vector<float> * conf = nullptr);

    int64_t  n_tokens()  const { return n_; }
    int64_t  known_lo()  const { return known_lo_; }
    uint32_t rollback()  const { return rollback_; }
    int64_t  slots()     const { return slots_; }
    int64_t  width()     const { return width_; }       // n_target * n_embd: the length of one hidden row
    int64_t  block()     const { return block_; }
    // lowest p0 seq_rm() accepts now
    int64_t  min_truncate_pos() const { return n_ > (int64_t) rollback_ ? n_ - (int64_t) rollback_ : 0; }
    size_t   bytes() const { return bytes_; }
    // the ring bytes of a model of this shape without building one (sizing for admission / the runbook)
    static size_t budget_bytes(int64_t n_stage, int64_t head_dim, int64_t window, int64_t rollback) { return (size_t) (n_stage * (window + rollback) * head_dim * 4); }

    // read one ring row of one stage (tests / diagnostics): position p must be live, known and not overwritten; F32 [head_dim]
    bool ring_row(int stage, int64_t p, std::vector<float> & out) const;

    std::vector<uint8_t> state_get() const;
    bool                 state_set(const std::vector<uint8_t> & blob);

    // counters (stats)
    uint64_t n_extend_rows = 0, n_drafts = 0;

private:
    const llama_model & model_;
    ggml_backend_t backend_ = nullptr;
    ggml_backend_t cpu_backend_ = nullptr;      // device draft only: the scheduler's fallback
    ggml_backend_sched_t sched_ = nullptr;      // device draft only
    bool own_backend_ = false;
    bool run_graph(ggml_cgraph * gf, const std::function<void()> & set_inputs, const std::function<void()> & read_outputs = nullptr);
    ggml_context * rctx_ = nullptr;
    ggml_backend_buffer_t rbuf_ = nullptr;
    dsv4_dspark_state st_;
    uint32_t rollback_ = 0;
    int64_t slots_ = 0, width_ = 0, block_ = 0, head_dim_ = 0;
    size_t bytes_ = 0;
    int64_t n_ = 0, known_lo_ = 0;
};
