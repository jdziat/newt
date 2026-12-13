// C handle of the DSpark draft state (include/llama-dsv4.h), for common/speculative.cpp (`--spec-type dspark`).
#include "llama-dsv4.h"

#include "llama-context.h"
#include "llama-model.h"
#include "llama-memory-dsv4-draft.h"
#include "llama-dsv4-hybrid-ctrl.h"
#include "llama-spec-dsv4.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <memory>
#include <vector>

struct llama_dsv4_draft_handle {
    std::unique_ptr<llama_dsv4_draft> d;
};

const float * llama_dsv4_hidden_row(llama_context * ctx, int64_t pos) {
    return ctx ? ctx->dsv4_hid_row(pos, 0) : nullptr;
}

const float * llama_dsv4_hidden_row_seq(llama_context * ctx, int32_t seq, int64_t pos) {
    return ctx ? ctx->dsv4_hid_row(pos, seq) : nullptr;
}

bool llama_model_has_dspark(const llama_model * model) {
    return model && model->arch == LLM_ARCH_DEEPSEEK4 && model->hparams.dsv4_n_mtp > 0 && model->hparams.dsv4_dspark_block_size > 0;
}

llama_dsv4_draft_handle * llama_dsv4_draft_init(const llama_model * model, const llama_context * ctx_tgt, int32_t n_threads) {
    if (!llama_model_has_dspark(model)) {
        return nullptr;
    }
    const int32_t R = llama_memory_spec_rollback_max(llama_get_memory(const_cast<llama_context *>(ctx_tgt)));
    try {
        auto * h = new llama_dsv4_draft_handle;
        h->d = std::make_unique<llama_dsv4_draft>(*model, (uint32_t) std::max(R, 0), nullptr, std::max(n_threads, 1));
        return h;
    } catch (const std::exception & e) {
        fprintf(stderr, "llama_dsv4_draft_init: %s\n", e.what());
        return nullptr;
    }
}

void    llama_dsv4_draft_free(llama_dsv4_draft_handle * h) { delete h; }
void    llama_dsv4_draft_clear(llama_dsv4_draft_handle * h) { h->d->clear(); }
int64_t llama_dsv4_draft_width(const llama_dsv4_draft_handle * h) { return h->d->width(); }
int32_t llama_dsv4_draft_block(const llama_dsv4_draft_handle * h) { return (int32_t) h->d->block(); }
int64_t llama_dsv4_draft_n_tokens(const llama_dsv4_draft_handle * h) { return h->d->n_tokens(); }
int64_t llama_dsv4_draft_known_lo(const llama_dsv4_draft_handle * h) { return h->d->known_lo(); }
bool    llama_dsv4_draft_extend(llama_dsv4_draft_handle * h, const float * rows, int64_t pos0, int64_t n) { return h->d->extend(rows, pos0, n); }
bool    llama_dsv4_draft_seq_rm(llama_dsv4_draft_handle * h, int64_t p0) { return h->d->seq_rm(p0); }

bool llama_dsv4_draft_run(llama_dsv4_draft_handle * h, int32_t anchor, int32_t * ids, float * conf) {
    std::vector<int32_t> v;
    std::vector<float> c;
    if (!h->d->draft(anchor, v, &c)) {
        return false;
    }
    std::copy(v.begin(), v.end(), ids);
    if (conf) {
        std::copy(c.begin(), c.end(), conf);
    }
    return true;
}

// ---- Task 16E: adaptive block length and gate ----

int32_t llama_dsv4_pick_len(const float * conf, int32_t k_max, const double * v, int32_t n_v) {
    if (!conf || k_max < 0 || !v || n_v < 1) {
        return std::max<int32_t>(k_max, 0);
    }
    return dsv4_spec_pick_len(conf, k_max, std::vector<double>(v, v + n_v));
}

struct llama_dsv4_gate_handle {
    dsv4_spec_gate g;
};

llama_dsv4_gate_handle * llama_dsv4_gate_init(const double * v, int32_t n_v, double thr, int32_t skip_steps, int32_t max_skip) {
    if (!v || n_v < 1) {
        return nullptr;
    }
    return new llama_dsv4_gate_handle{ dsv4_spec_gate(std::vector<double>(v, v + n_v), thr, skip_steps, max_skip) };
}

void     llama_dsv4_gate_free(llama_dsv4_gate_handle * h) { delete h; }
bool     llama_dsv4_gate_skip(llama_dsv4_gate_handle * h) { return h->g.skip(); }
void     llama_dsv4_gate_observe(llama_dsv4_gate_handle * h, int32_t k, int32_t committed, double draft_ms) { h->g.observe(k, committed, draft_ms); }
void     llama_dsv4_gate_reset(llama_dsv4_gate_handle * h) { h->g.reset(); }
double   llama_dsv4_gate_ema(const llama_dsv4_gate_handle * h) { return h->g.ema(); }
int32_t  llama_dsv4_gate_skip_left(const llama_dsv4_gate_handle * h) { return h->g.skip_left(); }
uint64_t llama_dsv4_gate_n_skipped(const llama_dsv4_gate_handle * h) { return h->g.n_skipped; }

// ---- Task 18B: the DSpark + suffix hybrid ----

struct llama_dsv4_hybrid_handle {
    dsv4_hybrid_ctrl c;
    dsv4_hybrid_ctrl::plan plan;
    int64_t pushed = 0;               // tokens of (committed + anchor) in the suffix index
    explicit llama_dsv4_hybrid_handle(const dsv4_hybrid_cfg & cfg, double thr, int skip, int max_skip) : c(cfg, thr, skip, max_skip) {}
};

llama_dsv4_hybrid_handle * llama_dsv4_hybrid_init(const double * v, int32_t n_v, double dspark_ms, double suffix_ms, double margin, int32_t k_suffix_max,
                                                          double gate_thr, int32_t skip_steps, int32_t max_skip) {
    if (!v || n_v < 2) {
        return nullptr;
    }
    dsv4_hybrid_cfg cfg;
    cfg.v.assign(v, v + n_v);
    cfg.dspark_ms    = dspark_ms;
    cfg.suffix_ms    = suffix_ms;
    cfg.margin       = margin;
    cfg.k_suffix_max = std::min(std::max(k_suffix_max, 1), n_v - 1);      // rows beyond the cost table are not priced (the V4 verify path has a cost cliff past 8 rows)
    return new llama_dsv4_hybrid_handle(cfg, gate_thr, skip_steps, max_skip);
}

void llama_dsv4_hybrid_free(llama_dsv4_hybrid_handle * h) { delete h; }

void llama_dsv4_hybrid_reset(llama_dsv4_hybrid_handle * h) {
    h->c.reset();
    h->pushed = 0;
}

void llama_dsv4_hybrid_sync(llama_dsv4_hybrid_handle * h, const int32_t * committed, int64_t n, int32_t anchor) {
    if (h->pushed > n + 1) {                        // the stream restarted below the index (a new request / prompt reuse): rebuild
        h->c.reset();
        h->pushed = 0;
    }
    while (h->pushed < n) {
        h->c.push(committed[h->pushed++]);
    }
    if (h->pushed == n) {
        h->c.push(anchor);
        ++h->pushed;
    }
}

int32_t llama_dsv4_hybrid_begin(llama_dsv4_hybrid_handle * h, int32_t k_cap) {
    h->plan = h->c.begin_step(k_cap);
    return h->plan.run_dspark ? 1 : 0;
}

int32_t llama_dsv4_hybrid_finish(llama_dsv4_hybrid_handle * h, const int32_t * ids, const float * conf, int32_t n, double dspark_ms, int32_t * out, int32_t cap, int32_t * src) {
    std::vector<int32_t> d;
    std::vector<float> cf;
    if (h->plan.run_dspark && ids && conf && n > 0) {
        d.assign(ids, ids + n);
        cf.assign(conf, conf + n);
    }
    const auto ch = h->c.finish_step(h->plan, d, cf, dspark_ms);
    const int32_t k = std::min<int32_t>((int32_t) ch.tok.size(), cap);
    std::copy(ch.tok.begin(), ch.tok.begin() + k, out);
    if (src) {
        *src = (int32_t) ch.src;
    }
    return k;
}

void llama_dsv4_hybrid_end(llama_dsv4_hybrid_handle * h, int32_t committed, const int32_t * next, int32_t n_next) { h->c.end_step(committed, next, n_next); }

void llama_dsv4_hybrid_stats(const llama_dsv4_hybrid_handle * h, uint64_t * out8) {
    const auto & c = h->c;
    const uint64_t s[8] = { c.n_steps, c.n_src_suffix, c.n_src_dspark, c.n_src_merged, c.n_src_none, c.n_dspark_preempted, c.n_ds_gate_skips, c.n_sf_gate_skips };
    std::copy(s, s + 8, out8);
}
