#pragma once

#include "llama-dsv4-hybrid.h"
#include "llama-spec-dsv4.h"

// The per-request controller of the hybrid DSpark / suffix drafter (Task 18B): the suffix index, two realised-rate gates and DSpark's realised rate, around the pure policy of
// llama-dsv4-hybrid.h. Used by the server's DSpark state (common/speculative.cpp), by the in-process loop (dsv4_drafter_hybrid) and by the offline replay tool.
//
// Per step:
//   plan   = begin_step(k_cap);                          // suffix lookup (microseconds) + the decision whether to run the DSpark draft at all
//   [run DSpark when plan.run_dspark: d / conf, measure its time]
//   choice = finish_step(plan, d, conf, dspark_ms);      // the linear candidate to verify (tok empty: a plain step)
//   [verify, accept]
//   end_step(committed, next, n_next);                   // 1 + the accepted drafts and the target's tokens after the anchor: calibrates the suffix drafter, feeds both gates and DSpark's realised rate
// and push() for every token that enters the history (committed tokens, then the anchor: the suffix context = committed + anchor).
//
// Two gates, one per source of cost: gate_ds guards the DSpark draft run (its realised rate over the steps where it ran, whatever source was chosen), gate_sf guards the steps that
// verified a suffix candidate without DSpark. A closed gate_ds still allows suffix candidates (they cost microseconds and are priced by their calibrated probabilities); a closed
// gate_sf drops the suffix candidate. Both reset with the request.
class dsv4_hybrid_ctrl {
public:
    struct plan {
        dsv4_suffix_cand s;
        bool run_dspark = true;
    };

    explicit dsv4_hybrid_ctrl(const dsv4_hybrid_cfg & cfg, double thr = 1.0, int skip_steps = 16, int max_skip = 256)
        : cfg_(cfg), gate_ds_(extended(cfg.v), thr, skip_steps, max_skip), gate_sf_(extended(cfg.v), thr, skip_steps, max_skip) {}

    void reset() {                                   // a new request: new text, no carried back-off
        sfx_.reset();
        gate_ds_.reset();
        gate_sf_.reset();
        ds_rate_ = -1.0;
        last_ = {};
    }
    void push(int32_t t) { sfx_.push(t); }
    void set_history(const std::vector<int32_t> & h) { sfx_.set_history(h); }
    size_t history_size() const { return sfx_.size(); }

    plan begin_step(int k_cap) {
        plan p;
        last_ = {};
        if (k_cap > 0) {
            p.s = sfx_.draft(std::min(k_cap, cfg_.k_suffix_max));
            if (!p.s.empty() && gate_sf_.skip()) {   // the suffix gate is closed (its candidates did not pay lately): the candidate is ignored this step
                p.s = dsv4_suffix_cand{};
                ++n_sf_gate_skips;
            }
        }
        const bool gate_closed = gate_ds_.skip();
        p.run_dspark = !gate_closed;
        if (gate_closed) {
            ++n_ds_gate_skips;
        } else if (dsv4_hybrid_skip_dspark(cfg_, p.s, ds_rate_)) {
            p.run_dspark = false;
            ++n_dspark_preempted;
        }
        last_.ran = p.run_dspark;
        return p;
    }

    dsv4_hybrid_choice finish_step(const plan & p, const std::vector<int32_t> & d, const std::vector<float> & conf, double dspark_ms) {
        const dsv4_suffix_cand & s = p.s;
        if (p.run_dspark) {
            last_.dspark_ms = dspark_ms;
            if (dspark_ms > 0) {                      // the measured draft cost feeds the next steps' pricing
                cfg_.dspark_ms = ms_known_ ? 0.7 * cfg_.dspark_ms + 0.3 * dspark_ms : dspark_ms;
                ms_known_ = true;
            }
        }
        last_.ch = dsv4_hybrid_choose(cfg_, s, p.run_dspark ? d : std::vector<int32_t>(), p.run_dspark ? conf : std::vector<float>());
        last_.s = s;
        last_.d.clear();
        last_.pd.clear();
        if (p.run_dspark) {
            const size_t kd = std::min(d.size(), conf.size());
            last_.d.assign(d.begin(), d.begin() + kd);
            for (size_t i = 0; i < kd; ++i) last_.pd.push_back(1.0 / (1.0 + std::exp(-(double) conf[i])));
        }
        ++n_steps;
        switch (last_.ch.src) {
            case dsv4_hybrid_src::suffix: ++n_src_suffix; break;
            case dsv4_hybrid_src::dspark: ++n_src_dspark; break;
            case dsv4_hybrid_src::merged: ++n_src_merged; break;
            default:                      ++n_src_none;   break;
        }
        return last_.ch;
    }

    // committed = 1 + the accepted drafts; next[0 .. n_next) = the target's tokens after the anchor (the accepted drafts, then the bonus): the evidence for what DSpark's block would have
    // earned even when another source was verified instead
    void end_step(int committed, const int32_t * next = nullptr, int n_next = 0) {
        const int k = (int) last_.ch.tok.size();
        const int n_acc = std::max(committed - 1, 0);
        // suffix calibration: the leading run where the sent tokens are the suffix's own proposal (a DSpark token that equals it counts as the suffix's prediction too)
        size_t m = 0;
        while (m < last_.ch.tok.size() && m < last_.s.tok.size() && last_.ch.tok[m] == last_.s.tok[m]) ++m;
        if (m > 0) {
            sfx_.observe(last_.s, std::min<int>(n_acc, (int) m), (int) m);
        }
        const double cost = (last_.ran ? last_.dspark_ms : 0.0) + cfg_.suffix_ms;
        if (last_.ran) {
            gate_ds_.observe(k, committed, cost);
            // DSpark's own realised rate, counterfactual when another source was verified: its block against the target's tokens (a block that agrees with all of the evidence is censored:
            // only the part of the block the evidence covers counts, unless the evidence spans the whole block)
            if (next && !last_.d.empty()) {
                const size_t nd = last_.d.size();
                size_t lcp = 0;
                while (lcp < nd && (int) lcp < n_next && last_.d[lcp] == next[lcp]) ++lcp;
                if (lcp < std::min<size_t>(nd, (size_t) n_next) || (int) nd <= n_next) {
                    double unused = 0;
                    const int kopt = dsv4_hybrid_best_len(last_.pd, cfg_.v, 0.0, &unused);
                    const int n_use = std::min<int>((int) lcp, kopt);
                    const double r = (1.0 + n_use) / (cost + dsv4_hybrid_verify_ms(cfg_.v, kopt + 1));
                    ds_rate_ = ds_rate_ < 0 ? r : 0.7 * ds_rate_ + 0.3 * r;
                }
            }
        }
        if (last_.ch.src == dsv4_hybrid_src::suffix) {
            gate_sf_.observe(k, committed, cost);
        }
    }

    double ds_rate() const { return ds_rate_; }
    const dsv4_hybrid_cfg & cfg() const { return cfg_; }
    dsv4_suffix_draft & suffix() { return sfx_; }
    uint64_t n_steps = 0, n_src_suffix = 0, n_src_dspark = 0, n_src_merged = 0, n_src_none = 0, n_dspark_preempted = 0, n_ds_gate_skips = 0, n_sf_gate_skips = 0;

private:
    // the gates index their cost table by the draft count: extend the measured table (1 .. 6 rows) linearly to the suffix candidates' longest block
    static std::vector<double> extended(const std::vector<double> & v) {
        std::vector<double> e;
        for (int n = 1; n <= 16; ++n) e.push_back(dsv4_hybrid_verify_ms(v, n));
        return e;
    }

    struct last_step {
        dsv4_suffix_cand s;
        dsv4_hybrid_choice ch;
        std::vector<int32_t> d;      // DSpark's block of this step and its survival probabilities
        std::vector<double> pd;
        bool ran = false;
        double dspark_ms = 0;
    };
    dsv4_hybrid_cfg cfg_;
    dsv4_suffix_draft sfx_;
    dsv4_spec_gate gate_ds_, gate_sf_;
    double ds_rate_ = -1.0;
    bool ms_known_ = false;
    last_step last_;
};
