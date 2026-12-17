#pragma once

#include "llama-batch.h"
#include "llama-memory.h"
#include "models/models.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

//
// DeepSeek V4 Flash memory (arch deepseek4): per layer one 512-wide KV head, a window ring plus (ratio 4 / 128 layers) the Compressor's raw-row ring
// and its position-addressed array of compressed entries, plus (ratio 4) the Indexer's own ring and entries. One slot per sequence (seq id = slot, n_seq_max slots,
// 1 .. MAX_SEQ): every persistent tensor of n_seq_max > 1 has the slot as its LAST dimension, so a slot is one contiguous slab; n_seq_max == 1 keeps the 2-D tensors.
//
// What the state is, and what can be rolled back
// ----------------------------------------------
//   * entry arrays ("out"): entry b lives in column b (position addressed). Nothing is ever shifted, so truncating a sequence to p0 never touches
//     them: entries b < p0 / ratio stay valid (they only depend on positions < p0), the others are ignored (n_vis comes from the positions) and
//     rewritten when the blocks complete again.
//   * rings (window, Compressor, Indexer): the position p lives at slot p % capacity and a newer position overwrites it. A ring of capacity C
//     holds the positions [max(0, hw - C), hw - 1], hw = the highest position count ever written since the last clear (the "high-water mark").
//     Continuing a sequence at p0 needs these positions of a ring:
//         window:        [p0 - window, p0 - 1]
//         Compressor:    [first_needed, p0 - 1], first_needed = (p0 / ratio) * ratio + ratio - rows, rows = coff * ratio (coff 2 for ratio 4)
//     so a plain ring (C = window / rows) can only continue at p0 = hw. The capacities here are window + R and rows + R slots (R = the
//     rollback capacity, a context parameter), which makes truncation exact for every p0 >= hw - R. Truncation by more than R refuses (seq_rm
//     returns false, state untouched) and the caller falls back to a state checkpoint (state_seq_get_data / set_data) or a full reprocess.
//   * the attention graph reads a ring of capacity C in full, as [ring ; ubatch] under a host-built mask, so R extra slots cost R masked keys per
//     query on every layer (the window stays `window` through the mask).
//
// Budget (production: 43 layers = 2 ratio-0 + 21 ratio-4 + 20 ratio-128, head 512, index_head_dim 128, window 128, F32, R = 64). Printed by the test
// memory_bytes_match_budget; per layer and per token:
//     window ring           (window + R) * 512 * 4                         = 384 KiB      every layer (43)
//     ratio-4 Compressor    ring (8 + R) * 2 * 2 * 512 * 4 = 576 KiB;  entries 512 B / token
//     ratio-4 Indexer       ring (8 + R) * 2 * 2 * 128 * 4 = 144 KiB;  entries 128 B / token
//     ratio-128 Compressor  ring (128 + R) * 2 * 512 * 4   = 768 KiB;  entries  16 B / token
//   => 13,760 B / token (21 * 640 + 20 * 16) plus a fixed 45.9 MiB of rings: 3.40 GiB at 256k tokens (entries 3.36), 13.48 GiB at 1M (entries 13.44).
// Snapshots (state_seq_get_data) hold the rings in full (45.9 MiB at R = 64) and, unless PARTIAL_ONLY, the complete entries of the live prefix.
// All of the above is per slot: S slots cost S times it (dsv4_memory_budget(dims with n_seq = S)); the scalar state (live tokens, high-water marks, poison flag, lineage) is per slot too.
//

// the production geometry arithmetic, usable without a model (tests, sizing for TP / admission)
struct dsv4_memory_dims {
    int64_t n_layer      = 0;       // main layers (hparams.n_layer; stage blocks have no memory here)
    std::vector<uint32_t> ratio;    // compress ratio per layer (0, 4, 128), size n_layer
    int64_t head_dim     = 512;     // the KV head
    int64_t idx_head_dim = 128;     // Indexer entry width
    int64_t window       = 128;
    int64_t rollback     = 64;      // R
    int64_t n_ctx        = 0;       // positions of ONE sequence
    int64_t n_seq        = 1;       // slots: every size below is per slot, the totals are n_seq times them
};

struct dsv4_memory_bytes {
    size_t window_ring = 0;         // all layers
    size_t comp_ring   = 0;         // Compressor rings of the compressed layers
    size_t idx_ring    = 0;
    size_t comp_out    = 0;         // entry arrays (n_ctx / ratio + 1 columns, the extra one is the scratch column)
    size_t idx_out     = 0;
    size_t total() const { return window_ring + comp_ring + idx_ring + comp_out + idx_out; }
};

// the memory budget of all slots, as one line for logs and the admission check of a server ("S slots x B bytes = T bytes")
std::string dsv4_memory_budget_report(const dsv4_memory_dims & d);

// per layer class, bytes per ring / per entry array column
struct dsv4_layer_bytes {
    size_t window_ring = 0, comp_ring = 0, idx_ring = 0;
    size_t comp_entry = 0, idx_entry = 0;     // one entry column
    int64_t n_comp_max = 0;
};

dsv4_layer_bytes  dsv4_memory_layer_bytes(uint32_t ratio, int64_t head_dim, int64_t idx_head_dim, int64_t window, int64_t rollback, int64_t n_ctx);
dsv4_memory_bytes dsv4_memory_budget(const dsv4_memory_dims & d);

// the lowest position a sequence of `n_tokens` tokens (high-water mark `hw`) can be truncated to exactly (ring math above); every position >= it works
int64_t dsv4_min_truncate_pos(int64_t hw, int64_t window, int64_t rollback, const std::vector<uint32_t> & ratios);

// The sequences of a ubatch as contiguous row ranges: rows [row0, row0 + n) belong to slot `slot` at positions pos0 .. pos0 + n - 1. Every token must carry exactly one
// sequence id and the rows of a sequence must be adjacent and at consecutive positions (what llama_batch_allocr::split_ragged produces). false (out untouched
// beyond what was appended) otherwise; *err (optional) says why.
struct dsv4_seq_group {
    int32_t slot = 0;
    int64_t row0 = 0, n = 0, pos0 = 0;
};
bool dsv4_ubatch_groups(const llama_ubatch & ub, std::vector<dsv4_seq_group> & out, std::string * err = nullptr);

// graph nodes one extra sequence of a ubatch adds per layer (its own window / compressor / indexer / sparse-attention nodes; measured on the tiny model with margin, see
// test reserve_and_many_slots): the scheduler's node budget (llama_context::graph_max_nodes) grows by (n_seq_max - 1) times this per layer
static constexpr uint32_t DSV4_NODES_PER_SEQ_LAYER = 300;
// LLAMA_DSV4_MS_UNROLLED=1: the per-sequence unrolled attention core of Task 25A (the reference of the equality tests, and a fallback); unset / 0: the batched core of
// Task 25B (src/models/deepseek4.cpp, build_dsv4_attn_core_batched), whose node count does not depend on the number of sequences. Read per graph build and by the node budget;
// it must be the same on every TP rank.
bool dsv4_ms_unrolled_from_env();
// graph nodes the batched core adds per layer over the one-sequence graph, whatever the number of sequences (gathers / scatters of the slot slabs, the padded layout; measured
// at the production layer count by test-deepseek4-multiseq graph_nodes_43, with margin): the node budget for n_seq_max > 1
static constexpr uint32_t DSV4_NODES_BATCHED_LAYER = 64;   // measured 31.3 (43 layers, fused decode graph of 2 / 8 sequences vs one sequence)

class llama_memory_dsv4 : public llama_memory_i {
public:
    static constexpr uint32_t MAX_SEQ = 32;   // slots (the design's row cap)

    // n_ctx: positions of ONE sequence (every slot has its own ceiling of n_ctx; the context passes n_ctx_seq). n_seq_max: slots, 1 .. MAX_SEQ. rollback: R (0 -> DEFAULT_ROLLBACK).
    // offload: allocate each layer on its model device (else CPU).
    llama_memory_dsv4(const llama_model & model, uint32_t n_ctx, uint32_t rollback, uint32_t n_seq_max, bool offload);

    static constexpr uint32_t DEFAULT_ROLLBACK = 64;

    llama_memory_context_ptr init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) override;
    llama_memory_context_ptr init_full() override;
    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override { return false; }

    void clear(bool data) override;

    // seq_rm: a slot, or -1 = every slot (a sequence id >= n_seq_max does not exist: nothing to remove, true). [p0, end) truncates (exact down to min_truncate_pos(), otherwise false and nothing changes); [0, end) clears.
    // A range that does not reach the end of the sequence (a hole or a prefix removal) is refused (false).
    bool seq_rm  (llama_seq_id seq_id, llama_pos p0, llama_pos p1) override;
    // seq_cp(src, dst, 0, p1) RESTORES a prefix: dst (which must be empty) becomes src truncated to min(p1, its end); p1 below the lowest exact truncation point of src
    // aborts, like every operation this memory cannot do exactly (a silent no-op would leave a state that is not the one the caller thinks it is): seq_cp with p0 != 0
    // or onto a non-empty slot, seq_add with a shift, seq_div with d != 1. seq_keep(s) clears every other slot.
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    // The shared-prefix pool's restore (Task 28). The largest prefix a source can serve is  min(common prefix with the new prompt, src live tokens)  provided it is
    // >= min_truncate_pos(src) (rings hold [hw - cap, hw)); the window / Compressor / Indexer rings and the entries of whole blocks [0, p / ratio) are copied, the partial
    // block at p lives in the rings, so p need NOT sit on a ratio-4 or ratio-128 block boundary (the continuation recomputes the open block from the ring rows).
    // false (nothing changed) when: src == dst, a slot does not exist, dst is not empty, a slot is poisoned, p <= 0, p > src live tokens, p < min_truncate_pos(src).
    bool seq_cp_prefix(llama_seq_id src, llama_seq_id dst, llama_pos p) override;
    // the same predicate without copying; *why (optional) names the refusal
    bool seq_cp_prefix_ok(llama_seq_id src, llama_seq_id dst, llama_pos p, std::string * why = nullptr) const;
    void seq_keep(llama_seq_id seq_id) override;
    void seq_add (llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) override;

    // 0 while the sequence holds anything: the live prefix [0, n) is conceptually all present (a caller that wants to know how far back it can
    // truncate asks min_truncate_pos())
    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;
    llama_pos seq_min_truncate_pos(llama_seq_id seq_id) const override;
    // (seq_id -1 = every slot: the largest end / the smallest start / the largest bound)

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state snapshot of ONE slot (seq_id -1 only when n_seq_max == 1; the bytes of slot 0 of a one-slot memory are exactly the single-sequence snapshots of before; a snapshot
    // restores into ANY slot, a PARTIAL_ONLY one only into the slot (and timeline) it came from): header + the rings in full + (not PARTIAL_ONLY) the complete entries of the live prefix. PARTIAL_ONLY (the server's context
    // checkpoints): the rings only; restoring it requires the entries of [0, n) to be in memory already, i.e. the memory still holds the same prefix
    // (checked against the high-water mark only; the caller guarantees it is the same tokens).
    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    // ---- specific API ----
    uint32_t n_ctx()      const { return n_ctx_; }                 // positions of one sequence
    uint32_t n_seq_max()  const { return (uint32_t) slots_.size(); }
    uint32_t rollback()   const { return rollback_; }
    uint32_t n_tokens(llama_seq_id s = 0)   const { return (uint32_t) slot(s).n; }    // live tokens of slot s (positions 0 .. n - 1)
    uint32_t high_water(llama_seq_id s = 0) const { return (uint32_t) slot(s).hw; }
    bool     poisoned(llama_seq_id s = 0)   const { return slot(s).poisoned; }        // a refused rollback of the last ubatch: only clearing the slot recovers
    // lowest p0 for which seq_rm(seq, p0, -1) is exact now (0 .. n)
    int64_t  min_truncate_pos(llama_seq_id s = 0) const;

    uint32_t window()      const { return window_; }
    uint32_t n_layer()     const { return (uint32_t) states.size(); }
    const dsv4_attn_state * layer_states() const { return states.data(); }   // persistent tensors only (no per-ubatch inputs)
    int64_t  window_ring_cap() const { return window_ + rollback_; }
    int64_t  comp_ring_cap(uint32_t ratio) const { return ratio <= 1 ? 0 : ((ratio == 4 ? 8 : (int64_t) ratio) + rollback_); }
    // V4.1 Engram: record raw tokens into slot's compressed-token history and compute exact NgramHashState hash ids
    void     record_engram_tokens(llama_seq_id s, int64_t pos0, const llama_token * tokens, int64_t n);
    void     compute_engram_hashes(llama_seq_id s, int64_t pos0, int64_t n, int engram_li, int32_t * out_ids) const;
    // sharded sizing later (TP): bytes of one layer, and the total
    size_t   layer_bytes(uint32_t il) const;     // all slots
    size_t   total_bytes() const;                // all slots
    size_t   slot_bytes() const { return total_bytes() / n_seq_max(); }
    std::string budget_report() const;

private:
    friend class llama_memory_dsv4_context;

    const llama_model & model;
    uint32_t n_ctx_    = 0;
    uint32_t rollback_ = 0;
    uint32_t window_   = 0;

    std::vector<dsv4_attn_state> states;     // persistent tensors, one per main layer (hparams.n_layer)
    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> ctxs_bufs;

    // The scalar state of ONE sequence.
    struct slot_t {
        int64_t n     = 0;      // live tokens
        int64_t hw    = 0;      // ring high-water mark (positions written since the last clear)
        int64_t ent_hw = 0;     // entry high-water mark (tokens whose entries were computed)
        // the last ubatch that was applied: [last_pos0, last_pos0 + last_n). Its refused rollback means a failed compute left the rings undefined.
        int64_t last_pos0 = -1, last_n = 0;
        bool    poisoned  = false;
        // Entry lineage, for PARTIAL_ONLY restores (rings only: they are only valid next to the entries of the SAME tokens). Every truncation (and clear / full
        // restore) starts a new epoch and records the position it forked at; a snapshot (uid, epoch, n) is entry-compatible with the slot now iff it comes from
        // this slot and no epoch after its own forked below its n. A ring of the last EPOCH_RING forks is kept; older snapshots are refused. The uid is per SLOT:
        // the entries of slot 1 are not the entries of slot 2.
        uint64_t uid   = 0;
        uint64_t epoch = 0;
        std::vector<int64_t> forks;
        // V4.1 Engram compressed token history [0..n_ctx-1] (-1 = DEAD)
        std::vector<int32_t> engram_tokens;
    };
    static constexpr uint64_t EPOCH_RING = 4096;
    std::vector<slot_t> slots_;

    slot_t & slot(llama_seq_id s)             { GGML_ASSERT(s >= 0 && (size_t) s < slots_.size()); return slots_[s]; }
    const slot_t & slot(llama_seq_id s) const { GGML_ASSERT(s >= 0 && (size_t) s < slots_.size()); return slots_[s]; }
    bool valid_slot(llama_seq_id s) const { return s >= 0 && (size_t) s < slots_.size(); }
    void bump_epoch(slot_t & sl, int64_t fork_pos);
    bool snapshot_entries_valid(const slot_t & sl, uint64_t uid, uint64_t epoch, int64_t n) const;
    // the slot's slab of a persistent tensor: byte offset of slot s (0 for a one-slot memory) and the bytes of one slot
    static size_t slab_off(const ggml_tensor * t, llama_seq_id s) { return t->ne[2] > 1 ? (size_t) s * t->nb[2] : 0; }
    static size_t slab_bytes(const ggml_tensor * t) { return t->ne[2] > 1 ? t->nb[2] : ggml_nbytes(t); }
    bool seq_rm_slot(llama_seq_id s, llama_pos p0, llama_pos p1);
    void clear_slot(llama_seq_id s);

    void zero_buffers();
    size_t entries_per_layer(uint32_t il) const;
    uint32_t ratio_of(uint32_t il) const;
};

class llama_memory_dsv4_context : public llama_memory_context_i {
public:
    explicit llama_memory_dsv4_context(llama_memory_status status);                       // failure
    explicit llama_memory_dsv4_context(llama_memory_dsv4 * mem);                          // full (worst case reserve)
    llama_memory_dsv4_context(llama_memory_dsv4 * mem, std::vector<llama_ubatch> ubatches);

    bool next() override;
    bool apply() override;
    llama_memory_status  get_status() const override { return status; }
    const llama_ubatch & get_ubatch() const override;

    const llama_memory_dsv4 * mem() const { return mem_; }
    bool is_full() const { return is_full_; }
    // position of the first token of the graph's ubatch: the ubatch's own, or (full / reserve) the worst case, the last n tokens of the context
    int64_t graph_pos0(const llama_ubatch & ubatch) const;
    // the sequences of the graph's ubatch (dsv4_ubatch_groups). Full / reserve: n_seqs equal groups of n_seq_tokens rows at slots 0 .. n_seqs - 1, each the last rows of
    // its context (the worst case of the graph shape). Throws std::runtime_error when the ubatch is not that shape.
    std::vector<dsv4_seq_group> graph_groups(const llama_ubatch & ubatch) const;

private:
    const llama_memory_status status;
    llama_memory_dsv4 * mem_ = nullptr;
    size_t i_next = 0;
    std::vector<llama_ubatch> ubatches;
    const bool is_full_ = false;
};
