#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-memory.h"

#include <map>
#include <set>
#include <vector>

//
// llama_memory_recurrent
//

// TODO: extract the cache state used for graph computation into llama_memory_recurrent_context_i
//       see the implementation of llama_kv_cache_context_i for an example how to do it
class llama_memory_recurrent : public llama_memory_i {
public:
    llama_memory_recurrent(
            const llama_model & model,
                         bool   no_alloc,
                    ggml_type   type_r,
                    ggml_type   type_s,
                         bool   offload,
                     uint32_t   mem_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_rs_seq,
                         bool   rs_replay,
        const layer_filter_cb & filter,
                     uint32_t   n_spec = 0);

    ~llama_memory_recurrent() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    bool prepare(const std::vector<llama_ubatch> & ubatches);

    // find a contiguous slot of memory cells and emplace the ubatch there
    bool find_slot(const llama_ubatch & ubatch, bool dry_run = false);

    bool get_can_shift() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    uint32_t head = 0; // the location where the batch will be placed in the cache (see find_slot())
    uint32_t size = 0; // total number of cells, shared across all sequences
    uint32_t used = 0; // used cells (i.e. at least one seq_id)

    // number of recurrent-state snapshots per seq for rollback; tensors are widened to (1 + n_rs_seq) groups
    uint32_t n_rs_seq = 0;

    // per-seq rollback index
    std::vector<uint32_t> rs_idx;

    // deferred commit: keep one state plane plus the inputs of the last ubatch, replay the accepted part in the next ubatch
    bool rs_replay = false;

    void set_rs_idx(llama_seq_id seq_id, uint32_t idx);

    // computed before each graph build
    uint32_t n = 0;

    // first zero-ed state
    int32_t rs_z = -1;

    // TODO: optimize for recurrent state needs
    struct mem_cell {
        llama_pos pos  = -1;
        int32_t   src  = -1; // used to know where states should be copied from
        int32_t   src0 = -1; // like src, but only used when setting the inputs (allowing to copy once)
        int32_t   tail = -1;

        // largest rollback whose snapshot the last ubatch guarantees: a ubatch of n <= n_rs_seq + 1 tokens
        // writes snapshots 0..n-1, a longer one only guarantees the final state (ggml_ssm_scan)
        uint32_t rs_max = 0;

        // rs_replay: valid tokens in the pending rows, and the pending tokens the current ubatch replays
        uint32_t rs_pend = 0;
        uint32_t rs_rep  = 0;

        // rs_replay speculative tree: non-contiguous accepted node indices to replay on next step
        std::vector<int32_t> rs_tree_path;
        std::vector<int32_t> rs_tree_rep;

        std::set<llama_seq_id> seq_id;

        bool has_seq_id(const llama_seq_id & id) const {
            return seq_id.find(id) != seq_id.end();
        }

        bool is_empty() const {
            return seq_id.empty();
        }

        bool is_same_seq(const mem_cell & other) const {
            return seq_id == other.seq_id;
        }
    };

    std::vector<mem_cell> cells;

    // per layer
    std::vector<ggml_tensor *> r_l;
    std::vector<ggml_tensor *> s_l;
    // a second conv history that must stay replicated across devices, so it cannot share the r row
    std::vector<ggml_tensor *> p_l;
    // rs_replay pending gdn inputs: k, v, and the gates then the betas
    std::vector<ggml_tensor *> spk_l;
    std::vector<ggml_tensor *> spv_l;
    std::vector<ggml_tensor *> spgb_l;

    // speculative decoding: checkpoint/restore for rollback
    struct state_checkpoint {
        int32_t cell_id = -1;
        llama_pos pos = -1;
        std::set<llama_seq_id> seq_ids;
        std::vector<std::vector<uint8_t>> r_data; // per-layer conv state
        std::vector<std::vector<uint8_t>> s_data; // per-layer SSM state
    };

    state_checkpoint checkpoint_cell(llama_seq_id seq_id) const;
    void restore_cell(const state_checkpoint & cp);

    bool supports_checkpoint_rollback() const override { return true; }
    bool supports_multi_slot_spec()     const override { return n_spec > 0 && n_spec_slots > 1; }

    // Speculative-decoding rollback without re-decoding (per-slot snapshot slabs).
    // The r_l / s_l tensors hold `n_spec_slots * n_spec` extra rows after the `size` cell rows:
    // cell c (0 <= c < n_spec_slots) owns snapshot rows [size + c * n_spec, size + (c + 1) * n_spec).
    // For single-slot configs (n_spec_slots == 1), all cells share slab [size, size + n_spec) with
    // invalidation/materialization in find_slot() before overwrite.
    // A graph that processes a ubatch of 2 <= n <= n_spec + 1 tokens writes the state after each of its
    // first n - 1 tokens into each participating cell's snapshot slab. seq_rm(seq, p0, -1) that cuts into
    // that ubatch restores the cell's src to its own slab row so the next graph gathers from there with
    // zero copy and zero re-decode.
    void set_spec_tree(const int32_t * parents, int32_t n_nodes) override;
    bool commit_spec_tree(llama_seq_id seq_id, const int32_t * path_nodes, int32_t n_path, llama_pos pos_start) override;

    std::vector<int32_t> spec_tree_parents;

    uint32_t get_n_spec()       const { return n_spec; }
    uint32_t get_n_spec_slots() const { return n_spec_slots; }
    uint32_t get_n_spec_total() const { return n_spec_slots * n_spec; }

    // Absolute row base in r_l / s_l for cell `cell_id`'s snapshot slab, or -1 if unavailable.
    int64_t get_spec_row_base_for_cell(uint32_t cell_id) const {
        if (n_spec == 0 || n_spec_slots == 0 || cell_id >= size) {
            return -1;
        }
        if (n_spec_slots == 1) {
            return (int64_t) size;
        }
        if (cell_id >= n_spec_slots) {
            return -1;
        }
        return (int64_t) size + (int64_t) cell_id * (int64_t) n_spec;
    }

    // the graph writes snapshot rows for this ubatch shape (must match find_slot's rule)
    bool spec_rows_active(const llama_ubatch & ubatch) const {
        if (n_spec == 0 || n_spec_slots == 0) {
            return false;
        }
        const uint32_t n_eff = (ubatch.zaya_sf_n_verify > 0 && ubatch.n_seqs == 1 && (uint32_t) ubatch.zaya_sf_n_verify < ubatch.n_seq_tokens)
            ? (uint32_t) ubatch.zaya_sf_n_verify
            : ubatch.n_seq_tokens;
        if (!spec_tree_parents.empty() && ubatch.n_seqs == 1 && n_eff == spec_tree_parents.size()) {
            if (n_eff < 2 || n_eff > n_spec) {
                return false;
            }
            return true;
        }
        if (n_eff < 2 || n_eff > n_spec + 1) {
            return false;
        }
        if (ubatch.n_seqs == 1) {
            return true;
        }
        return multi_seq_ubatch_spec && ubatch.n_seqs <= n_spec_slots;
    }
    // copy pending snapshot redirects into the cell rows (host round trip; rare paths only)
    void spec_materialize();
    void spec_materialize_cell(uint32_t cell_id);

    // ReplaySSM (arXiv:2610.13778): lightweight per-cell input-buffer ring rollback option.
    // Enabled via LLAMA_REPLAY_SSM=1 (or set_replay_ssm_enabled(true)); falls back to
    // VRAM snapshot rows by default.
    struct replay_ssm_entry {
        llama_token token = 0;
        llama_pos   pos   = -1;
    };

    struct replay_ssm_ring {
        uint32_t       capacity = 0;
        uint32_t       head     = 0;
        uint32_t       count    = 0;
        llama_pos ckpt_pos = -1;
        bool           has_ckpt = false;
        std::vector<replay_ssm_entry> entries;

        void init(uint32_t cap) {
            capacity = cap;
            head     = 0;
            count    = 0;
            ckpt_pos = -1;
            has_ckpt = false;
            entries.assign(cap, replay_ssm_entry{});
        }

        void clear() {
            head     = 0;
            count    = 0;
            ckpt_pos = -1;
            has_ckpt = false;
        }

        void set_checkpoint(llama_pos pos) {
            head     = 0;
            count    = 0;
            ckpt_pos = pos;
            has_ckpt = true;
        }

        bool push(llama_token tok, llama_pos pos) {
            if (capacity == 0) {
                return false;
            }
            if (count == capacity) {
                head     = (head + 1) % capacity;
                has_ckpt = false;
            } else {
                count++;
            }
            const uint32_t idx = (head + count - 1) % capacity;
            entries[idx] = { tok, pos };
            return true;
        }

        uint32_t commit(llama_pos commit_pos) {
            uint32_t dropped = 0;
            while (count > 0 && entries[head].pos <= commit_pos) {
                head = (head + 1) % capacity;
                count--;
                dropped++;
            }
            ckpt_pos = commit_pos;
            has_ckpt = true;
            return dropped;
        }

        bool rollback(llama_pos keep_pos, std::vector<llama_token> * out_replay_tokens = nullptr) {
            if (!has_ckpt || keep_pos < ckpt_pos) {
                return false;
            }
            while (count > 0) {
                const uint32_t last_idx = (head + count - 1) % capacity;
                if (entries[last_idx].pos > keep_pos) {
                    count--;
                } else {
                    break;
                }
            }
            if (out_replay_tokens) {
                out_replay_tokens->clear();
                out_replay_tokens->reserve(count);
                for (uint32_t i = 0; i < count; ++i) {
                    const auto & e = entries[(head + i) % capacity];
                    if (e.pos > ckpt_pos && e.pos <= keep_pos) {
                        out_replay_tokens->push_back(e.token);
                    }
                }
            }
            return true;
        }

        llama_pos last_pos() const {
            if (count == 0) {
                return has_ckpt ? ckpt_pos : -1;
            }
            return entries[(head + count - 1) % capacity].pos;
        }
    };

    bool is_replay_ssm_enabled() const { return replay_ssm_enabled; }
    void set_replay_ssm_enabled(bool enable, uint32_t ring_cap = 64);
    replay_ssm_ring &       get_replay_ring(uint32_t cell_id)       { return replay_rings.at(cell_id); }
    const replay_ssm_ring & get_replay_ring(uint32_t cell_id) const { return replay_rings.at(cell_id); }
    const std::vector<llama_token> & get_last_replay_tokens(uint32_t cell_id) const {
        return pending_replay_tokens.at(cell_id);
    }
    bool has_pending_replay(uint32_t cell_id) const {
        return cell_id < replay_pending.size() && replay_pending[cell_id];
    }
    void clear_pending_replay(uint32_t cell_id) {
        if (cell_id < replay_pending.size()) {
            replay_pending[cell_id] = false;
            pending_replay_tokens[cell_id].clear();
        }
    }

private:
    //const llama_model & model;
    const llama_hparams & hparams;

    const uint32_t n_seq_max = 1;

    const uint32_t n_spec = 0; // per-slot snapshot rows after the cell rows (0 = no rollback without re-decode)
    uint32_t       n_spec_slots = 0; // number of cells that own a VRAM snapshot slab (<= 16 by default)
    bool           multi_seq_ubatch_spec = false; // true when multi-sequence ubatches write per-cell snapshots
    struct spec_info {
        bool           valid    = false;
        int32_t        cell     = -1; // cell the last spec-shaped ubatch was placed in
        int64_t        row_base = -1; // absolute first snapshot row in r_l / s_l
        llama_pos pos0     = -1; // position of its first token
        uint32_t       n        = 0;  // its token count
    };
    std::vector<spec_info> spec_by_cell;

    // ReplaySSM lightweight per-cell input-buffer rings (opt-in via LLAMA_REPLAY_SSM=1)
    bool replay_ssm_enabled = false;
    std::vector<replay_ssm_ring>               replay_rings;
    std::vector<std::vector<llama_token>> pending_replay_tokens;
    std::vector<uint8_t>                       replay_pending;

    // ggml contexts for the RS cache along with the allocated backend buffers:
    llama_memory_bufs ctxs_bufs;

    // true if no layers - can happen if the layer filter removes all layers
    bool is_empty() const;

    size_t total_size() const;

    size_t size_r_bytes() const;
    size_t size_s_bytes() const;
    size_t size_p_bytes() const;

    void state_write_meta(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges) const;

    bool state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id = -1);
    bool state_read_data(llama_io_read_i & io, uint32_t cell_count);

    void state_clear(llama_seq_id seq_id, uint32_t cell_head, uint32_t cell_count);
};

class llama_memory_recurrent_context : public llama_memory_context_i {
public:
    // used for errors
    llama_memory_recurrent_context(llama_memory_status status);

    // used to create a full-cache or update context
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem);

    // used to create a batch processing context from a batch
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_memory_recurrent_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_memory_recurrent_context specific API
    //

    uint32_t get_n_rs() const;
    uint32_t get_head() const;
    int32_t  get_rs_z() const;
    uint32_t get_size() const;
    // total speculative snapshot rows after the get_size() cell rows (r_l / s_l tensors have get_size() + get_n_spec() rows)
    uint32_t get_n_spec() const;
    uint32_t get_n_spec_per_slot() const;
    uint32_t get_n_spec_slots() const;
    int64_t  get_spec_row_base_for_cell(uint32_t cell_id) const;
    bool     supports_multi_slot_spec() const;
    // whether the graph of ubatch writes the snapshot rows (llama_memory_recurrent::spec_rows_active)
    bool spec_rows_active(const llama_ubatch & ubatch) const;

    bool     get_rs_in_place() const; // every state of the ubatch is read from its own cell

    ggml_tensor * get_r_l(int32_t il) const;
    ggml_tensor * get_s_l(int32_t il) const;
    ggml_tensor * get_p_l(int32_t il) const;
    ggml_tensor * get_spk_l (int32_t il) const;
    ggml_tensor * get_spv_l (int32_t il) const;
    ggml_tensor * get_spgb_l(int32_t il) const;

    int32_t s_copy(int i) const;

    bool     get_rs_replay() const;
    bool     get_rs_snapshots() const; // rollback keeps per-seq snapshots: the states are never in place
    uint32_t get_rs_rep(int i) const; // pending tokens replayed by ubatch seq i

    const int32_t *              get_spec_tree_parents() const;
    int32_t                      get_spec_tree_n() const;
    const std::vector<int32_t> & get_rs_tree_rep(int i) const;

private:
    const llama_memory_status status;

    llama_memory_recurrent * mem;

    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    // TODO: extract all the state like `head` and `n` here
    //

    const bool is_full = false;
};
