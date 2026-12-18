#include "llama-memory-dsv4.h"

#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>

//
// geometry arithmetic
//

static int64_t dsv4_coff(uint32_t ratio) { return ratio == 4 ? 2 : 1; }

dsv4_layer_bytes dsv4_memory_layer_bytes(uint32_t ratio, int64_t head_dim, int64_t idx_head_dim, int64_t window, int64_t rollback, int64_t n_ctx) {
    GGML_ASSERT(ratio == 0 || ratio == 1 || ratio == 2 || ratio == 4 || ratio == 128);
    const size_t f = sizeof(float);
    dsv4_layer_bytes b;
    b.window_ring = (size_t) (window + rollback) * head_dim * f;
    if (ratio == 0) {
        return b;
    }
    const int64_t coff = dsv4_coff(ratio), rows = coff * ratio, cap = rows + rollback;
    b.n_comp_max = std::max<int64_t>(1, n_ctx / ratio);
    b.comp_ring  = ratio > 1 ? (size_t) (2 * coff * head_dim * cap) * f : 0;
    b.comp_entry = (size_t) head_dim * f;
    if (ratio == 4) {
        b.idx_ring  = (size_t) (2 * coff * idx_head_dim * cap) * f;
        b.idx_entry = (size_t) idx_head_dim * f;
    } else if (ratio == 1 || ratio == 2) {
        b.idx_entry = (size_t) idx_head_dim * f;
    }
    return b;
}

dsv4_memory_bytes dsv4_memory_budget(const dsv4_memory_dims & d) {
    GGML_ASSERT((int64_t) d.ratio.size() == d.n_layer && d.n_seq >= 1);
    dsv4_memory_bytes t;
    for (int64_t il = 0; il < d.n_layer; ++il) {
        const auto b = dsv4_memory_layer_bytes(d.ratio[il], d.head_dim, d.idx_head_dim, d.window, d.rollback, d.n_ctx);
        t.window_ring += b.window_ring;
        t.comp_ring   += b.comp_ring;
        t.idx_ring    += b.idx_ring;
        t.comp_out    += b.comp_entry * (size_t) (b.n_comp_max + 1);
        t.idx_out     += b.idx_entry * (size_t) (b.idx_entry ? b.n_comp_max + 1 : 0);
    }
    // every persistent tensor has a slab per slot: S slots cost S times one
    t.window_ring *= (size_t) d.n_seq; t.comp_ring *= (size_t) d.n_seq; t.idx_ring *= (size_t) d.n_seq;
    t.comp_out *= (size_t) d.n_seq; t.idx_out *= (size_t) d.n_seq;
    return t;
}

std::string dsv4_memory_budget_report(const dsv4_memory_dims & d) {
    const auto b = dsv4_memory_budget(d);
    const double MiB = 1024.0 * 1024.0;
    char buf[256];
    snprintf(buf, sizeof buf, "%lld slot(s) x %.2f MiB = %.2f MiB (rings %.2f MiB, entries %.2f MiB; n_ctx %lld per slot, R %lld)", (long long) d.n_seq, b.total() / MiB / d.n_seq, b.total() / MiB,
             (b.window_ring + b.comp_ring + b.idx_ring) / MiB, (b.comp_out + b.idx_out) / MiB, (long long) d.n_ctx, (long long) d.rollback);
    return buf;
}

bool dsv4_ubatch_groups(const llama_ubatch & ub, std::vector<dsv4_seq_group> & out, std::string * err) {
    auto fail = [&](const std::string & why) { if (err) *err = why; return false; };
    if (ub.n_tokens == 0) {
        return fail("empty ubatch");
    }
    const size_t first = out.size();
    for (uint32_t i = 0; i < ub.n_tokens; ++i) {
        if (!ub.n_seq_id || ub.n_seq_id[i] != 1 || !ub.seq_id || !ub.seq_id[i]) {
            return fail("token " + std::to_string(i) + " does not carry exactly one sequence id");
        }
        const int32_t s = ub.seq_id[i][0];
        if (out.size() > first && out.back().slot == s) {
            if (ub.pos[i] != out.back().pos0 + out.back().n) {
                return fail("positions of sequence " + std::to_string(s) + " are not consecutive (expected " + std::to_string(out.back().pos0 + out.back().n) + ", got " + std::to_string(ub.pos[i]) + " at token " + std::to_string(i) + ")");
            }
            out.back().n++;
            continue;
        }
        for (size_t g = first; g < out.size(); ++g) {
            if (out[g].slot == s) {
                return fail("the tokens of sequence " + std::to_string(s) + " are not adjacent in the ubatch");
            }
        }
        dsv4_seq_group g;
        g.slot = s; g.row0 = i; g.n = 1; g.pos0 = ub.pos[i];
        out.push_back(g);
    }
    return true;
}

// Can a sequence continue at p0 exactly when `hw` positions were ever written? Every ring must still hold the positions the continuation reads
// (see the header): a ring of capacity C holds [max(0, hw - C), hw - 1].
static bool dsv4_truncate_ok(int64_t p0, int64_t hw, int64_t window, int64_t rollback, const std::vector<uint32_t> & ratios) {
    {
        const int64_t need_lo = std::max<int64_t>(0, p0 - window);
        if (need_lo < std::max<int64_t>(0, hw - (window + rollback))) {
            return false;
        }
    }
    for (uint32_t r : ratios) {
        if (r == 0 || r == 1) {
            continue;
        }
        const int64_t rows = dsv4_coff(r) * r;
        const int64_t need_lo = std::max<int64_t>(0, (p0 / r) * r + r - rows);
        if (need_lo < std::max<int64_t>(0, hw - (rows + rollback))) {
            return false;
        }
    }
    return true;
}

int64_t dsv4_min_truncate_pos(int64_t hw, int64_t window, int64_t rollback, const std::vector<uint32_t> & ratios) {
    // the predicate is monotone in p0 (the needed range only moves up): binary search for the first p0 that works
    int64_t lo = 0, hi = hw;
    if (dsv4_truncate_ok(0, hw, window, rollback, ratios)) {
        return 0;
    }
    while (hi - lo > 1) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (dsv4_truncate_ok(mid, hw, window, rollback, ratios)) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return hi;
}

//
// llama_memory_dsv4
//

uint32_t llama_memory_dsv4::ratio_of(uint32_t il) const {
    return model.hparams.compress_ratio(il);
}

llama_memory_dsv4::llama_memory_dsv4(const llama_model & model, uint32_t n_ctx, uint32_t rollback, uint32_t n_seq_max, bool offload)
    : model(model), n_ctx_(n_ctx), rollback_(rollback ? rollback : DEFAULT_ROLLBACK), window_(model.hparams.dsv4_window) {
    const auto & hp = model.hparams;
    if (n_seq_max < 1 || n_seq_max > MAX_SEQ) {
        throw std::runtime_error("deepseek4: the memory holds 1 .. " + std::to_string(MAX_SEQ) + " sequences (a slot each: the window ring and the compressor state are per sequence); n_seq_max = " +
                                 std::to_string(n_seq_max));
    }
    slots_.resize(n_seq_max);
    {
        std::random_device rd;
        for (auto & sl : slots_) {
            sl.uid = ((uint64_t) rd() << 32) ^ rd();
            sl.forks.assign(EPOCH_RING, 0);
            if (hp.dsv4_engram_enabled()) {
                sl.engram_tokens.assign(n_ctx_, -1);
            }
        }
    }
    if (n_ctx_ == 0 || window_ == 0) {
        throw std::runtime_error("deepseek4 memory: n_ctx and the sliding window must be > 0");
    }
    const uint32_t n_layer = hp.n_layer;   // NOT model.layers.size(): the stage blocks (mtp / DSpark) past n_layer get no memory here

    struct buft_cmp {
        bool operator()(const ggml_backend_buffer_type_t & a, const ggml_backend_buffer_type_t & b) const {
            return strcmp(ggml_backend_buft_name(a), ggml_backend_buft_name(b)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, buft_cmp> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it != ctx_map.end()) {
            return it->second.get();
        }
        ggml_init_params ip = { size_t(5u * n_layer * ggml_tensor_overhead() + 1024), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        if (!ctx) {
            throw std::runtime_error("failed to create the ggml context of the deepseek4 memory");
        }
        ctx_map.emplace(buft, ctx);
        return ctx;
    };

    states.assign(n_layer, dsv4_attn_state());
    for (uint32_t il = 0; il < n_layer; ++il) {
        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
        if (offload) {
            buft = ggml_backend_dev_buffer_type(model.dev_layer(il));
        }
        ggml_context * ctx = ctx_for_buft(buft);
        const dsv4_layer_weights & w = model.layers[il].dsv4;
        GGML_ASSERT(w.wkv && "deepseek4 memory: layer without attention weights");
        const int64_t hd = w.wkv->ne[1];
        const uint32_t ratio = ratio_of(il);
        if (hp.dsv4_v41) {
            GGML_ASSERT(ratio == 0 || ratio == 1 || ratio == 2);
        } else {
            GGML_ASSERT(ratio == 0 || ratio == 4 || ratio == 128);
        }

        auto & st = states[il];
        // n_seq_max == 1 keeps the 2-D tensors of the single-sequence memory (the graph is then exactly the old one); S > 1 adds the slot as the last dimension
        const int64_t S = (int64_t) n_seq_max;
        auto new_t = [&](int64_t ne0, int64_t ne1) {
            return S == 1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1) : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, S);
        };
        st.n_window = window_ring_cap();
        st.win_kv   = new_t(hd, st.n_window);
        ggml_format_name(st.win_kv, "dsv4_win_kv_l%u", il);
        st.n_topk   = hp.index_topk;
        if (hp.dsv4_v41) {
            if (ratio != 0 && hp.dsv4_is_kv_source(il)) {
                const int64_t n_max = std::max<int64_t>(1, n_ctx_ / ratio);
                st.comp.ratio = ratio; st.comp.head_dim = hd; st.comp.n_comp_max = n_max;
                st.comp.out  = new_t(hd, n_max + 1);
                ggml_format_name(st.comp.out, "dsv4_comp_out_l%u", il);
                if (ratio > 1) {
                    const int64_t cap = comp_ring_cap(ratio);
                    st.comp.ring = new_t(2 * hd, cap);
                    ggml_format_name(st.comp.ring, "dsv4_comp_ring_l%u", il);
                }
                if (hp.dsv4_is_index_source(il)) {
                    const int64_t id = hp.indexer_head_dim;
                    st.idx.ratio = ratio; st.idx.head_dim = id; st.idx.n_comp_max = n_max;
                    st.idx.out   = new_t(id, n_max + 1);
                    ggml_format_name(st.idx.out, "dsv4_idx_out_l%u", il);
                }
            }
        } else if (ratio) {
            const int64_t coff = dsv4_coff(ratio), n_max = std::max<int64_t>(1, n_ctx_ / ratio), cap = comp_ring_cap(ratio);
            st.comp.ratio = ratio; st.comp.head_dim = hd; st.comp.n_comp_max = n_max;
            st.comp.ring = new_t(2 * coff * hd, cap);
            st.comp.out  = new_t(hd, n_max + 1);
            ggml_format_name(st.comp.ring, "dsv4_comp_ring_l%u", il);
            ggml_format_name(st.comp.out,  "dsv4_comp_out_l%u", il);
            if (ratio == 4) {
                const int64_t id = hp.indexer_head_dim;
                st.idx.ratio = 4; st.idx.head_dim = id; st.idx.n_comp_max = n_max;
                st.idx.ring = new_t(2 * coff * id, cap);
                st.idx.out  = new_t(id, n_max + 1);
                ggml_format_name(st.idx.ring, "dsv4_idx_ring_l%u", il);
                ggml_format_name(st.idx.out,  "dsv4_idx_out_l%u", il);
            }
        }
    }

    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft);
        if (!buf) {
            throw std::runtime_error("failed to allocate the buffer of the deepseek4 memory");
        }
        ggml_backend_buffer_clear(buf, 0);
        LLAMA_LOG_INFO("%s: %10s buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf) / 1024.0 / 1024.0);
        ctxs_bufs.emplace_back(std::move(ctx), buf);
    }
    LLAMA_LOG_INFO("%s: %u layers, window %u + %u rollback slots, n_ctx %u, %u sequence slot(s), %.2f MiB\n", __func__, n_layer, window_, rollback_, n_ctx_, n_seq_max,
            total_bytes() / 1024.0 / 1024.0);
}

size_t llama_memory_dsv4::layer_bytes(uint32_t il) const {
    GGML_ASSERT(il < states.size());
    const auto & st = states[il];
    size_t n = 0;
    for (const ggml_tensor * t : { st.win_kv, st.comp.ring, st.comp.out, st.idx.ring, st.idx.out }) {
        if (t) {
            n += ggml_nbytes(t);
        }
    }
    return n;
}

size_t llama_memory_dsv4::total_bytes() const {
    size_t n = 0;
    for (uint32_t il = 0; il < states.size(); ++il) {
        n += layer_bytes(il);
    }
    return n;
}

std::string llama_memory_dsv4::budget_report() const {
    dsv4_memory_dims d;
    d.n_layer = (int64_t) states.size(); d.head_dim = states.empty() ? 0 : states[0].win_kv->ne[0]; d.idx_head_dim = model.hparams.indexer_head_dim;
    d.window = window_; d.rollback = rollback_; d.n_ctx = n_ctx_; d.n_seq = (int64_t) n_seq_max();
    for (uint32_t il = 0; il < states.size(); ++il) {
        d.ratio.push_back(ratio_of(il));
    }
    return dsv4_memory_budget_report(d);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_dsv4::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> r;
    for (const auto & [_, buf] : ctxs_bufs) {
        r[ggml_backend_buffer_get_type(buf.get())] += ggml_backend_buffer_get_size(buf.get());
    }
    return r;
}

void llama_memory_dsv4::zero_buffers() {
    for (auto & [_, buf] : ctxs_bufs) {
        ggml_backend_buffer_clear(buf.get(), 0);
    }
}

void llama_memory_dsv4::bump_epoch(slot_t & sl, int64_t fork_pos) {
    sl.epoch++;
    sl.forks[sl.epoch % EPOCH_RING] = fork_pos;
}

bool llama_memory_dsv4::snapshot_entries_valid(const slot_t & sl, uint64_t uid, uint64_t epoch, int64_t n) const {
    if (uid != sl.uid || epoch > sl.epoch || sl.epoch - epoch >= EPOCH_RING) {
        return false;
    }
    for (uint64_t e = epoch + 1; e <= sl.epoch; ++e) {
        if (sl.forks[e % EPOCH_RING] < n) {
            return false;   // the timeline forked inside the snapshot's prefix: its entries are not these entries
        }
    }
    return true;
}

void llama_memory_dsv4::clear_slot(llama_seq_id s) {
    auto & sl = slot(s);
    if (slots_.size() > 1) {
        // Task 25B: a multi-slot memory zeroes the slot's slabs. The graph reads every ring slot and entry of a sequence's width and MASKS the stale ones (additive -inf):
        // finite stale values vanish, but a sequence aborted for non-finite values (its slot holds NaN / inf) would hand them to the next sequence of the slot
        // (NaN + -inf = NaN). One memset per slot and clear; the single-slot memory keeps its old behaviour (a non-finite value aborts the whole decode there).
        for (const auto & st : states) {
            for (ggml_tensor * t : { st.win_kv, st.comp.ring, st.comp.out, st.idx.ring, st.idx.out }) {
                if (t) {
                    ggml_backend_tensor_memset(t, 0, slab_off(t, s), slab_bytes(t));
                }
            }
        }
    }
    bump_epoch(sl, 0);
    sl.n = 0;
    sl.hw = 0;
    sl.ent_hw = 0;
    sl.last_pos0 = -1;
    sl.last_n = 0;
    sl.poisoned = false;
    if (!sl.engram_tokens.empty()) {
        std::fill(sl.engram_tokens.begin(), sl.engram_tokens.end(), -1);
    }
}

void llama_memory_dsv4::record_engram_tokens(llama_seq_id s, int64_t pos0, const llama_token * tokens, int64_t n) {
    const auto & hp = model.hparams;
    if (!hp.dsv4_engram_enabled() || !tokens || n <= 0) {
        return;
    }
    auto & sl = slot(s);
    if (sl.engram_tokens.empty()) {
        sl.engram_tokens.assign(n_ctx_, -1);
    }
    const auto & tmap = model.dsv4_engram.token_map;
    const int32_t pad_comp = (hp.dsv4_engram_pad_token_id < tmap.size()) ? tmap[hp.dsv4_engram_pad_token_id] : 0;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t p = pos0 + i;
        if (p >= 0 && (size_t) p < sl.engram_tokens.size()) {
            const int32_t tid = (int32_t) tokens[i];
            sl.engram_tokens[(size_t) p] = (tid >= 0 && (size_t) tid < tmap.size()) ? tmap[(size_t) tid] : pad_comp;
        }
    }
}

void llama_memory_dsv4::compute_engram_hashes(llama_seq_id s, int64_t pos0, int64_t n, int engram_li, int32_t * out_ids) const {
    const auto & hp = model.hparams;
    GGML_ASSERT(hp.dsv4_engram_enabled() && engram_li >= 0 && (uint32_t) engram_li < hp.dsv4_n_engram_layers);
    const uint32_t max_ng  = hp.dsv4_engram_max_ngram_size;
    const uint32_t n_heads = hp.dsv4_engram_n_heads;
    const uint32_t n_cols  = hp.dsv4_engram_n_hash_cols();
    const auto &   tmap    = model.dsv4_engram.token_map;
    const int64_t  pad_id  = (hp.dsv4_engram_pad_token_id < tmap.size()) ? (int64_t) tmap[hp.dsv4_engram_pad_token_id] : 0;
    const int64_t * mults   = model.dsv4_engram.multipliers.data() + (size_t) engram_li * max_ng;
    const int64_t * primes  = model.dsv4_engram.primes.data()      + (size_t) engram_li * n_cols;
    const int64_t * offsets = model.dsv4_engram.offsets.data()     + (size_t) engram_li * n_cols;
    const auto & sl = slot(s);

    for (int64_t t = 0; t < n; ++t) {
        const int64_t p = pos0 + t;
        bool blocked = false;
        int64_t rolling = 0;
        for (uint32_t shift = 0; shift < max_ng; ++shift) {
            int64_t tok = pad_id;
            if (!blocked) {
                if (p < (int64_t) shift || (size_t) (p - (int64_t) shift) >= sl.engram_tokens.size()) {
                    blocked = true;
                } else {
                    const int32_t src = sl.engram_tokens[(size_t) (p - (int64_t) shift)];
                    if (src < 0) { // DEAD (-1)
                        blocked = true;
                    } else {
                        tok = (int64_t) src;
                    }
                }
            }
            const int64_t prod = tok * mults[shift];
            if (shift == 0) {
                rolling = prod;
            } else {
                rolling ^= prod;
                const uint32_t ng_off = (shift - 1) * n_heads;
                for (uint32_t h = 0; h < n_heads; ++h) {
                    const uint32_t col = ng_off + h;
                    const uint64_t mod = (uint64_t) rolling % (uint64_t) primes[col];
                    const int64_t  hid = (int64_t) (mod + (uint64_t) offsets[col]);
                    GGML_ASSERT(hid >= 0 && hid < (int64_t) hp.dsv4_engram_num_embeddings[engram_li] &&
                                "deepseek4 (v41): engram hash id outside its embedding table");
                    out_ids[(size_t) t * n_cols + col] = (int32_t) hid;
                }
            }
        }
    }
}

void llama_memory_dsv4::clear(bool data) {
    for (uint32_t s = 0; s < slots_.size(); ++s) {
        clear_slot((llama_seq_id) s);
    }
    if (data) {
        zero_buffers();
    }
}

int64_t llama_memory_dsv4::min_truncate_pos(llama_seq_id s) const {
    std::vector<uint32_t> ratios(states.size());
    for (uint32_t il = 0; il < states.size(); ++il) {
        ratios[il] = ratio_of(il);
    }
    const auto & sl = slot(s);
    return std::min<int64_t>(sl.n, dsv4_min_truncate_pos(sl.hw, window_, rollback_, ratios));
}

bool llama_memory_dsv4::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (seq_id == -1) {
        bool ok = true;
        for (uint32_t s = 0; s < slots_.size(); ++s) {
            ok = seq_rm_slot((llama_seq_id) s, p0, p1) && ok;
        }
        return ok;
    }
    if (!valid_slot(seq_id)) {
        return true;   // the memory never holds that sequence
    }
    return seq_rm_slot(seq_id, p0, p1);
}

bool llama_memory_dsv4::seq_rm_slot(llama_seq_id s, llama_pos p0, llama_pos p1) {
    auto & sl = slot(s);
    if (p0 < 0) {
        p0 = 0;
    }
    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }
    if (p0 >= p1 || p0 >= sl.n) {
        return true;   // nothing at or after p0
    }
    if (p1 < sl.n) {
        // a hole or a prefix removal: position-addressed rings and entries cannot drop a middle
        LLAMA_LOG_WARN("%s: deepseek4: removing [%d, %d) of a sequence of %lld tokens is not supported (only a tail [p0, end) is)\n", __func__, (int) p0, (int) p1, (long long) sl.n);
        return false;
    }
    if (p0 == 0) {
        clear_slot(s);   // everything: the rings are unreachable at hw 0, the entries are rewritten from block 0
        return true;
    }
    if (sl.poisoned || p0 < min_truncate_pos(s)) {
        if (!sl.poisoned && p0 == sl.last_pos0) {
            // the decode failure path (it removes the failed ubatch): the ubatch was larger than the rollback capacity, so the rings are partly
            // overwritten by tokens that never completed. Nothing can be continued from it.
            sl.poisoned = true;
            LLAMA_LOG_ERROR("%s: deepseek4: rolling back the last ubatch [%d, +%lld) of sequence %d failed (more than %u tokens): the state is undefined, clear the sequence\n",
                    __func__, (int) p0, (long long) sl.last_n, (int) s, rollback_);
        }
        LLAMA_LOG_WARN("%s: deepseek4: cannot truncate sequence %d %lld -> %d (lowest exact position %lld, rollback capacity %u): restore a checkpoint or reprocess\n", __func__,
                (int) s, (long long) sl.n, (int) p0, (long long) min_truncate_pos(s), rollback_);
        return false;
    }
    sl.n = p0;
    bump_epoch(sl, p0);
    sl.last_pos0 = -1;
    return true;
}

// bytes [src_off, src_off + n) of a persistent tensor copied to dst_off (two slabs of one tensor). Both ends are views of the tensor, so ggml_backend_tensor_copy copies
// on the device that holds it when its buffer can (Vulkan: a buffer to buffer copy, nothing crosses the host), and through host memory otherwise (CPU buffers: a memcpy;
// a backend without a device copy: the get / set fallback inside ggml_backend_tensor_copy). Slabs of one tensor never overlap.
static void dsv4_copy_range(ggml_context * vctx, ggml_tensor * t, size_t src_off, size_t dst_off, size_t n) {
    GGML_ASSERT(n % sizeof(float) == 0 && t->type == GGML_TYPE_F32);
    ggml_tensor * a = ggml_view_1d(vctx, t, (int64_t) (n / sizeof(float)), src_off);
    ggml_tensor * b = ggml_view_1d(vctx, t, (int64_t) (n / sizeof(float)), dst_off);
    GGML_ASSERT(a && b);
    ggml_backend_view_init(a);
    ggml_backend_view_init(b);
    ggml_backend_tensor_copy(a, b);
}

void llama_memory_dsv4::seq_cp(llama_seq_id src, llama_seq_id dst, llama_pos p0, llama_pos p1) {
    if (src == dst) {
        return;
    }
    if (!valid_slot(src) || !valid_slot(dst)) {
        GGML_ABORT("deepseek4: seq_cp: sequence %d -> %d: no such slot (the memory has %zu)", (int) src, (int) dst, slots_.size());
    }
    if (p0 > 0) {
        GGML_ABORT("deepseek4: seq_cp from position %d: only a prefix [0, p1) can be restored into another sequence", (int) p0);
    }
    auto & a = slot(src);
    auto & d = slot(dst);
    if (d.n != 0 || d.poisoned || a.poisoned) {
        GGML_ABORT("deepseek4: seq_cp %d -> %d: the destination must be an empty sequence (%lld live tokens) and neither may be poisoned; seq_rm it first", (int) src, (int) dst, (long long) d.n);
    }
    const int64_t n = (p1 < 0 || p1 > a.n) ? a.n : p1;
    if (n < min_truncate_pos(src)) {
        GGML_ABORT("deepseek4: seq_cp %d -> %d: prefix %lld is below the lowest exact position %lld of the source (rollback capacity %u)", (int) src, (int) dst, (long long) n,
                (long long) min_truncate_pos(src), rollback_);
    }
    // the rings of the source in full (they hold [hw - cap, hw), which includes everything a continuation at n reads: exactly the rule of a truncation to n),
    // the entries of [0, n)
    ggml_init_params ip = { ggml_tensor_overhead() * (2 * 5 * states.size() + 8), nullptr, true };
    ggml_context_ptr vctx(ggml_init(ip));
    GGML_ASSERT(vctx);
    for (uint32_t il = 0; il < states.size(); ++il) {
        auto & st = states[il];
        const uint32_t ratio = ratio_of(il);
        auto copy_slab = [&](ggml_tensor * t, size_t bytes) {
            dsv4_copy_range(vctx.get(), t, slab_off(t, src), slab_off(t, dst), bytes);
        };
        copy_slab(st.win_kv, slab_bytes(st.win_kv));
        if (ratio && st.comp.out) {
            if (st.comp.ring) {
                copy_slab(st.comp.ring, slab_bytes(st.comp.ring));
            }
            if (st.idx.ring) {
                copy_slab(st.idx.ring, slab_bytes(st.idx.ring));
            }
            const int64_t n_ent = n / ratio;
            if (n_ent > 0) {
                copy_slab(st.comp.out, (size_t) n_ent * st.comp.out->nb[1]);
                if (st.idx.out) {
                    copy_slab(st.idx.out, (size_t) n_ent * st.idx.out->nb[1]);
                }
            }
        }
    }
    if (!a.engram_tokens.empty()) {
        if (d.engram_tokens.empty()) {
            d.engram_tokens.assign((size_t) n_ctx_, -1);
        } else {
            std::fill(d.engram_tokens.begin(), d.engram_tokens.end(), -1);
        }
        std::copy(a.engram_tokens.begin(), a.engram_tokens.begin() + (size_t) n, d.engram_tokens.begin());
    } else if (!d.engram_tokens.empty()) {
        std::fill(d.engram_tokens.begin(), d.engram_tokens.end(), -1);
    }
    d.n = n;
    d.hw = a.hw;
    d.ent_hw = n;
    d.last_pos0 = -1;
    d.last_n = 0;
    d.poisoned = false;
    bump_epoch(d, 0);
}

bool llama_memory_dsv4::seq_cp_prefix_ok(llama_seq_id src, llama_seq_id dst, llama_pos p, std::string * why) const {
    auto no = [&](const std::string & m) { if (why) *why = m; return false; };
    if (src == dst) {
        return no("source and destination are the same slot");
    }
    if (!valid_slot(src) || !valid_slot(dst)) {
        return no("no such slot (the memory has " + std::to_string(slots_.size()) + ")");
    }
    const auto & a = slot(src);
    const auto & d = slot(dst);
    if (d.n != 0) {
        return no("the destination holds " + std::to_string(d.n) + " tokens (it must be empty)");
    }
    if (a.poisoned || d.poisoned) {
        return no("a poisoned slot");
    }
    if (p <= 0 || p > a.n) {
        return no("prefix " + std::to_string(p) + " outside (0, " + std::to_string(a.n) + "]");
    }
    if (p < min_truncate_pos(src)) {
        return no("prefix " + std::to_string(p) + " is below the lowest exact position " + std::to_string(min_truncate_pos(src)) + " of the source");
    }
    return true;
}

bool llama_memory_dsv4::seq_cp_prefix(llama_seq_id src, llama_seq_id dst, llama_pos p) {
    std::string why;
    if (!seq_cp_prefix_ok(src, dst, p, &why)) {
        LLAMA_LOG_WARN("%s: deepseek4: seq_cp_prefix %d -> %d (%d tokens) refused: %s\n", __func__, (int) src, (int) dst, (int) p, why.c_str());
        return false;
    }
    seq_cp(src, dst, 0, p);
    return true;
}

void llama_memory_dsv4::seq_keep(llama_seq_id seq_id) {
    if (seq_id == -1) {
        return;   // keep every sequence
    }
    for (uint32_t s = 0; s < slots_.size(); ++s) {
        if ((llama_seq_id) s != seq_id) {
            clear_slot((llama_seq_id) s);   // keeping one sequence removes every other one
        }
    }
}

void llama_memory_dsv4::seq_add(llama_seq_id, llama_pos, llama_pos, llama_pos shift) {
    if (shift == 0) {
        return;
    }
    GGML_ABORT("deepseek4: seq_add (position shift) is not supported: the entries are position-addressed and RoPE'd at their absolute position");
}

void llama_memory_dsv4::seq_div(llama_seq_id, llama_pos, llama_pos, int d) {
    if (d == 1) {
        return;
    }
    GGML_ABORT("deepseek4: seq_div is not supported");
}

llama_pos llama_memory_dsv4::seq_pos_min(llama_seq_id seq_id) const {
    if (seq_id == -1) {
        for (const auto & sl : slots_) {
            if (sl.n > 0) {
                return 0;
            }
        }
        return -1;
    }
    return valid_slot(seq_id) && slot(seq_id).n > 0 ? 0 : -1;
}

llama_pos llama_memory_dsv4::seq_min_truncate_pos(llama_seq_id seq_id) const {
    if (seq_id == -1) {
        // the lowest position that is exact for EVERY sequence = the largest of the per-sequence bounds (each bound is exact from there up)
        llama_pos r = 0;
        for (uint32_t s = 0; s < slots_.size(); ++s) {
            r = std::max(r, seq_min_truncate_pos((llama_seq_id) s));
        }
        return r;
    }
    return valid_slot(seq_id) && slot(seq_id).n > 0 ? (llama_pos) min_truncate_pos(seq_id) : 0;
}

llama_pos llama_memory_dsv4::seq_pos_max(llama_seq_id seq_id) const {
    if (seq_id == -1) {
        llama_pos r = -1;
        for (const auto & sl : slots_) {
            r = std::max<llama_pos>(r, sl.n > 0 ? (llama_pos) (sl.n - 1) : -1);
        }
        return r;
    }
    return valid_slot(seq_id) && slot(seq_id).n > 0 ? (llama_pos) (slot(seq_id).n - 1) : -1;
}

//
// batches
//

llama_memory_context_ptr llama_memory_dsv4::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    balloc.split_reset();
    std::vector<llama_ubatch> ubatches;
    while (true) {
        // one ubatch per sequence for embeddings; otherwise ragged ubatches: every sequence of the batch contributes its next rows (at most n_ubatch rows in all, at most
        // n_seq_max sequences), so a decode batch of N sequences is ONE ubatch whatever the row count of each
        llama_ubatch ub = embd_all ? balloc.split_seq(n_ubatch) : balloc.split_ragged(n_ubatch, n_seq_max());
        if (ub.n_tokens == 0) {
            break;
        }
        ubatches.push_back(std::move(ub));
    }
    if (balloc.get_n_used() < balloc.get_n_tokens()) {
        return std::make_unique<llama_memory_dsv4_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }
    // per sequence: positions continuing the live ones without a gap, everything inside the context, no poisoned slot touched
    std::vector<int64_t> next(slots_.size());
    for (size_t s = 0; s < slots_.size(); ++s) {
        next[s] = slots_[s].n;
    }
    for (const auto & ub : ubatches) {
        std::vector<dsv4_seq_group> groups;
        std::string why;
        if (!dsv4_ubatch_groups(ub, groups, &why)) {
            LLAMA_LOG_ERROR("%s: deepseek4: %s\n", __func__, why.c_str());
            return std::make_unique<llama_memory_dsv4_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }
        for (const auto & g : groups) {
            if (!valid_slot(g.slot)) {
                LLAMA_LOG_ERROR("%s: deepseek4: sequence id %d, the memory holds %zu\n", __func__, (int) g.slot, slots_.size());
                return std::make_unique<llama_memory_dsv4_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
            }
            if (slots_[g.slot].poisoned) {
                LLAMA_LOG_ERROR("%s: deepseek4: the state of sequence %d is undefined after a failed ubatch that could not be rolled back; clear it first (seq_rm(%d, 0, -1))\n", __func__, (int) g.slot, (int) g.slot);
                return std::make_unique<llama_memory_dsv4_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
            }
            if (g.pos0 != next[g.slot]) {
                LLAMA_LOG_ERROR("%s: deepseek4: positions of sequence %d must continue it (expected %lld, got %lld)\n", __func__, (int) g.slot, (long long) next[g.slot], (long long) g.pos0);
                return std::make_unique<llama_memory_dsv4_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
            }
            next[g.slot] += g.n;
        }
    }
    for (size_t s = 0; s < slots_.size(); ++s) {
        if (next[s] > (int64_t) n_ctx_) {
            LLAMA_LOG_WARN("%s: deepseek4: %lld tokens of sequence %zu do not fit its context of %u\n", __func__, (long long) next[s], s, n_ctx_);
            return std::make_unique<llama_memory_dsv4_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }
    }
    return std::make_unique<llama_memory_dsv4_context>(this, std::move(ubatches));
}

llama_memory_context_ptr llama_memory_dsv4::init_full() {
    return std::make_unique<llama_memory_dsv4_context>(this);
}

llama_memory_context_ptr llama_memory_dsv4::init_update(llama_context *, bool) {
    return std::make_unique<llama_memory_dsv4_context>(LLAMA_MEMORY_STATUS_NO_UPDATE);
}

//
// state snapshots
//

static const uint32_t DSV4_STATE_MAGIC   = 0x34565344u;   // "DSV4"
static const uint32_t DSV4_STATE_VERSION = 3;

// The snapshot of ONE slot, in the byte layout of the single-sequence memory (a one-slot memory's snapshots are unchanged). seq_id -1: the only slot of a one-slot memory.
static llama_seq_id dsv4_snapshot_slot(llama_seq_id seq_id, size_t n_slots) {
    if (seq_id == -1 && n_slots == 1) {
        return 0;
    }
    if (seq_id < 0 || (size_t) seq_id >= n_slots) {
        throw std::runtime_error("deepseek4: a snapshot is of one sequence of " + std::to_string(n_slots) + " (got sequence " + std::to_string(seq_id) + ")");
    }
    return seq_id;
}

void llama_memory_dsv4::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    seq_id = dsv4_snapshot_slot(seq_id, slots_.size());
    const auto & sl = slot(seq_id);
    if (flags & ~(llama_state_seq_flags) LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) {
        throw std::runtime_error("deepseek4: unsupported state flags");
    }
    if (sl.poisoned) {
        throw std::runtime_error("deepseek4: the memory state is undefined (failed ubatch), refusing to snapshot it");
    }
    const bool partial = (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != 0;
    const uint32_t hdr[6] = { DSV4_STATE_MAGIC, DSV4_STATE_VERSION, partial ? 1u : 0u, (uint32_t) states.size(), window_, rollback_ };
    io.write(hdr, sizeof(hdr));
    const int64_t pos[3] = { sl.n, sl.hw, sl.ent_hw };
    io.write(pos, sizeof(pos));
    const uint64_t lineage[2] = { sl.uid, sl.epoch };
    io.write(lineage, sizeof(lineage));
    for (uint32_t il = 0; il < states.size(); ++il) {
        const auto & st = states[il];
        const uint32_t ratio = ratio_of(il);
        const int64_t geo[3] = { (int64_t) ratio, st.win_kv->ne[0], st.idx.head_dim };
        io.write(geo, sizeof(geo));
        io.write_tensor(st.win_kv, slab_off(st.win_kv, seq_id), slab_bytes(st.win_kv));
        if (ratio && st.comp.out) {
            if (st.comp.ring) {
                io.write_tensor(st.comp.ring, slab_off(st.comp.ring, seq_id), slab_bytes(st.comp.ring));
            }
            if (st.idx.ring) {
                io.write_tensor(st.idx.ring, slab_off(st.idx.ring, seq_id), slab_bytes(st.idx.ring));
            }
            if (!partial) {
                const int64_t n_ent = sl.n / ratio;
                if (n_ent > 0) {
                    io.write_tensor(st.comp.out, slab_off(st.comp.out, seq_id), (size_t) n_ent * st.comp.out->nb[1]);
                    if (st.idx.out) {
                        io.write_tensor(st.idx.out, slab_off(st.idx.out, seq_id), (size_t) n_ent * st.idx.out->nb[1]);
                    }
                }
            }
        }
    }
    const uint32_t has_engram = (!sl.engram_tokens.empty() && sl.n > 0) ? 1u : 0u;
    io.write(&has_engram, sizeof(has_engram));
    if (has_engram) {
        io.write(sl.engram_tokens.data(), (size_t) sl.n * sizeof(int32_t));
    }
}

void llama_memory_dsv4::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    seq_id = dsv4_snapshot_slot(seq_id, slots_.size());
    auto & sl = slot(seq_id);
    if (flags & ~(llama_state_seq_flags) LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) {
        throw std::runtime_error("deepseek4: unsupported state flags");
    }
    const bool partial = (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != 0;

    // header: validated before anything is touched
    uint32_t hdr[6];
    io.read_to(hdr, sizeof(hdr));
    int64_t pos[3];
    io.read_to(pos, sizeof(pos));
    uint64_t lineage[2];
    io.read_to(lineage, sizeof(lineage));
    if (hdr[0] != DSV4_STATE_MAGIC || (hdr[1] != 2u && hdr[1] != DSV4_STATE_VERSION)) {
        throw std::runtime_error("deepseek4: not a deepseek4 state snapshot");
    }
    const uint32_t snap_version = hdr[1];
    if ((hdr[2] != 0) != partial) {
        throw std::runtime_error("deepseek4: snapshot kind (full / PARTIAL_ONLY) does not match the restore flags");
    }
    if (hdr[3] != states.size() || hdr[4] != window_ || hdr[5] != rollback_) {
        throw std::runtime_error("deepseek4: snapshot geometry (layers / window / rollback capacity) differs from this memory");
    }
    const int64_t n = pos[0], hw = pos[1];
    if (n < 0 || n > (int64_t) n_ctx_ || hw < n) {
        throw std::runtime_error("deepseek4: snapshot does not fit this context");
    }
    if (partial && n > sl.ent_hw) {
        throw std::runtime_error("deepseek4: a PARTIAL_ONLY snapshot needs the entries of its prefix in memory (it is longer than anything this memory computed)");
    }
    if (partial && !snapshot_entries_valid(sl, lineage[0], lineage[1], n)) {
        throw std::runtime_error("deepseek4: a PARTIAL_ONLY snapshot belongs to another sequence or memory, or to a timeline that was truncated inside its prefix: the entries in memory are not its entries");
    }

    // from here on the live state is overwritten: any failure leaves the slot cleared, never half restored
    try {
        for (uint32_t il = 0; il < states.size(); ++il) {
            auto & st = states[il];
            const uint32_t ratio = ratio_of(il);
            int64_t geo[3];
            io.read_to(geo, sizeof(geo));
            if (geo[0] != (int64_t) ratio || geo[1] != st.win_kv->ne[0] || geo[2] != st.idx.head_dim) {
                throw std::runtime_error("deepseek4: snapshot layer geometry differs from this memory");
            }
            auto load = [&](ggml_tensor * t, size_t bytes) {
                ggml_backend_tensor_set(t, io.read(bytes), slab_off(t, seq_id), bytes);
            };
            load(st.win_kv, slab_bytes(st.win_kv));
            if (ratio && st.comp.out) {
                if (st.comp.ring) {
                    load(st.comp.ring, slab_bytes(st.comp.ring));
                }
                if (st.idx.ring) {
                    load(st.idx.ring, slab_bytes(st.idx.ring));
                }
                if (!partial) {
                    const int64_t n_ent = n / ratio;
                    if (n_ent > 0) {
                        load(st.comp.out, (size_t) n_ent * st.comp.out->nb[1]);
                        if (st.idx.out) {
                            load(st.idx.out, (size_t) n_ent * st.idx.out->nb[1]);
                        }
                    }
                }
            }
        }
        if (snap_version >= 3u) {
            uint32_t has_engram = 0u;
            io.read_to(&has_engram, sizeof(has_engram));
            if (has_engram > 1u) {
                throw std::runtime_error("deepseek4: corrupt snapshot engram-token flag");
            }
            if (has_engram) {
                if (sl.engram_tokens.empty()) {
                    sl.engram_tokens.assign((size_t) n_ctx_, -1);
                } else {
                    std::fill(sl.engram_tokens.begin(), sl.engram_tokens.end(), -1);
                }
                if (n > 0) {
                    io.read_to(sl.engram_tokens.data(), (size_t) n * sizeof(int32_t));
                }
            } else if (!sl.engram_tokens.empty()) {
                std::fill(sl.engram_tokens.begin(), sl.engram_tokens.end(), -1);
            }
        } else if (!sl.engram_tokens.empty()) {
            std::fill(sl.engram_tokens.begin(), sl.engram_tokens.end(), -1);
            if (n > 0) {
                io.read_to(sl.engram_tokens.data(), (size_t) n * sizeof(int32_t));
            }
        }
    } catch (...) {
        clear_slot(seq_id);
        if (slots_.size() == 1) {
            zero_buffers();   // the single-sequence memory zeroes everything (as it always did)
        }
        throw;
    }
    sl.n = n;
    sl.hw = hw;
    if (!partial) {
        sl.ent_hw = n;
    }
    bump_epoch(sl, partial ? n : 0);   // the entries after n (partial) / all entries (full) are not the old timeline's
    sl.last_pos0 = -1;
    sl.last_n = 0;
    sl.poisoned = false;
}

//
// llama_memory_dsv4_context
//

llama_memory_dsv4_context::llama_memory_dsv4_context(llama_memory_status status) : status(status) {}

llama_memory_dsv4_context::llama_memory_dsv4_context(llama_memory_dsv4 * mem)
    : status(LLAMA_MEMORY_STATUS_SUCCESS), mem_(mem), is_full_(true) {}

llama_memory_dsv4_context::llama_memory_dsv4_context(llama_memory_dsv4 * mem, std::vector<llama_ubatch> ubatches)
    : status(LLAMA_MEMORY_STATUS_SUCCESS), mem_(mem), ubatches(std::move(ubatches)) {}

bool llama_memory_dsv4_context::next() {
    GGML_ASSERT(!is_full_);
    return ++i_next < ubatches.size();
}

bool llama_memory_dsv4_context::apply() {
    GGML_ASSERT(mem_ && !ubatches.empty() && i_next < ubatches.size());
    if (is_full_) {
        return true;
    }
    const auto & ub = ubatches[i_next];
    std::vector<dsv4_seq_group> groups;
    std::string why;
    // every sequence of the ubatch is checked before any is advanced: a ubatch is applied whole or not at all
    bool ok = dsv4_ubatch_groups(ub, groups, &why);
    for (size_t i = 0; ok && i < groups.size(); ++i) {
        const auto & g = groups[i];
        ok = mem_->valid_slot(g.slot) && !mem_->slot(g.slot).poisoned && g.pos0 == mem_->slot(g.slot).n && mem_->slot(g.slot).n + g.n <= (int64_t) mem_->n_ctx_;
        if (!ok) {
            LLAMA_LOG_ERROR("%s: deepseek4: the ubatch at position %lld of sequence %d does not continue it (%lld live tokens)%s\n", __func__, (long long) g.pos0, (int) g.slot,
                    mem_->valid_slot(g.slot) ? (long long) mem_->slot(g.slot).n : -1LL, why.c_str());
        }
    }
    if (!ok) {
        return false;
    }
    for (const auto & g : groups) {
        auto & sl = mem_->slot(g.slot);
        if (ub.token && mem_->model.hparams.dsv4_engram_enabled()) {
            mem_->record_engram_tokens(g.slot, g.pos0, ub.token + g.row0, g.n);
        }
        sl.last_pos0 = sl.n;
        sl.last_n    = g.n;
        sl.n        += g.n;
        sl.hw        = std::max(sl.hw, sl.n);
        sl.ent_hw    = std::max(sl.ent_hw, sl.n);
    }
    return true;
}

const llama_ubatch & llama_memory_dsv4_context::get_ubatch() const {
    GGML_ASSERT(status == LLAMA_MEMORY_STATUS_SUCCESS && i_next < ubatches.size());
    return ubatches[i_next];
}

int64_t llama_memory_dsv4_context::graph_pos0(const llama_ubatch & ubatch) const {
    if (is_full_) {
        // worst case for the graph shape: the ubatch is the last one of a full context (most complete entries, the longest top-k)
        return std::max<int64_t>(0, (int64_t) mem_->n_ctx() - (int64_t) ubatch.n_tokens);
    }
    return ubatch.pos[0];
}

std::vector<dsv4_seq_group> llama_memory_dsv4_context::graph_groups(const llama_ubatch & ubatch) const {
    std::vector<dsv4_seq_group> groups;
    if (is_full_) {
        // the reserve ubatch (llama_batch_allocr::ubatch_reserve) has n_seqs sequences of n_seq_tokens rows; its token metadata is not meaningful
        GGML_ASSERT(ubatch.n_seqs >= 1 && ubatch.n_seqs <= mem_->n_seq_max() && ubatch.n_seq_tokens >= 1);
        for (uint32_t s = 0; s < ubatch.n_seqs; ++s) {
            dsv4_seq_group g;
            g.slot = (int32_t) s;
            g.row0 = (int64_t) s * ubatch.n_seq_tokens;
            g.n    = ubatch.n_seq_tokens;
            g.pos0 = std::max<int64_t>(0, (int64_t) mem_->n_ctx() - g.n);
            groups.push_back(g);
        }
        return groups;
    }
    std::string why;
    if (!dsv4_ubatch_groups(ubatch, groups, &why)) {
        throw std::runtime_error("deepseek4: " + why);
    }
    return groups;
}
