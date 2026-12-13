#pragma once

#include "llama-dsv4-suffix.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

// Hybrid DSpark / suffix candidate policy (Task 18B). Pure functions on host data (unit tested without a model).
//
// A step may verify ONE linear candidate [anchor, t1 .. tk] (V4's ring / compressor / indexer state has no tree verify). Candidate sources:
//   * DSpark: block of up to 5 tokens + confidence logits (survival of the prefix, conditional per token), costs a draft run (about 12.7 ms with the draft on the rank-0 GPU);
//   * suffix: up to k_suffix_max tokens from the suffix drafter with calibrated conditional probabilities p_i, costs microseconds;
//   * merged: DSpark block extended by the suffix tail when the suffix agrees with the whole block, or a suffix head followed by the DSpark tail.
// Every candidate is priced as the expected committed tokens per millisecond, (1 + sum_{i<k} S_i) / (draft + V(k + 1 rows)), S_i = the running product of the conditional probabilities
// and V the measured verify cost table (extended linearly past its last entry); the candidate with the best rate wins and the plain step (k = 0, rate 1 / V(1)) is always one of the options,
// so the policy never prices a draft below a plain step. The realised rate is guarded separately by dsv4_spec_gate (llama-spec-dsv4.h), one gate per source.

enum class dsv4_hybrid_src { none, suffix, dspark, merged };

struct dsv4_hybrid_cfg {
    std::vector<double> v;           // v[n - 1] = verify time (ms) of n rows
    double dspark_ms     = 12.7;     // DSpark draft run (measured live by the server and written back)
    double suffix_ms     = 0.3;      // suffix lookup
    double margin        = 1.5;      // the suffix candidate must beat DSpark's realised rate by this factor to skip the DSpark draft run
    int    k_suffix_max  = 8;        // longest suffix candidate (rollback and the verify cost table bound it)
    double mismatch_disc = 0.6;      // a DSpark tail that continues a suffix head it did not generate is less reliable (its Markov chain saw other tokens)
    bool   merge         = true;     // false: only the pure DSpark block or the pure suffix candidate (ablation)
};

struct dsv4_hybrid_choice {
    dsv4_hybrid_src src = dsv4_hybrid_src::none;
    std::vector<int32_t> tok;
    std::vector<double>  p;          // conditional acceptance estimates of the chosen tokens
    double rate = 0;                 // expected committed tokens per ms (verify only: the already-run drafts are sunk cost)
};

// verify time of `rows` rows; beyond the table the last marginal row cost continues linearly
inline double dsv4_hybrid_verify_ms(const std::vector<double> & v, int rows) {
    if (v.empty() || rows < 1) return 1.0;
    if ((size_t) rows <= v.size()) return v[(size_t) rows - 1];
    const double step = v.size() >= 2 ? std::max(v.back() - v[v.size() - 2], 0.0) : 0.0;
    return v.back() + (double) (rows - (int) v.size()) * step;
}

// the block length in [0, p.size()] with the best expected rate; draft_ms is charged to every k > 0. Ties -> the shorter block. *rate = the rate at the chosen length.
inline int dsv4_hybrid_best_len(const std::vector<double> & p, const std::vector<double> & v, double draft_ms, double * rate) {
    int best = 0;
    double best_rate = 1.0 / dsv4_hybrid_verify_ms(v, 1), s = 1.0, gain = 1.0;
    for (size_t k = 1; k <= p.size(); ++k) {
        s *= std::min(std::max(p[k - 1], 0.0), 1.0);
        gain += s;
        const double r = gain / (draft_ms + dsv4_hybrid_verify_ms(v, (int) k + 1));
        if (r > best_rate * (1.0 + 1e-12)) {
            best_rate = r;
            best = (int) k;
        }
    }
    if (rate) *rate = best_rate;
    return best;
}

inline std::vector<double> dsv4_hybrid_probs(const dsv4_suffix_cand & s, size_t k_max) {
    std::vector<double> p;
    for (size_t i = 0; i < s.p.size() && i < k_max; ++i) p.push_back(s.p[i]);
    return p;
}

// Before the DSpark draft run: is the suffix candidate good enough to skip it? ds_rate = DSpark's realised tokens per ms (EMA of the drafted steps, draft run included); < 0: unknown.
inline bool dsv4_hybrid_skip_dspark(const dsv4_hybrid_cfg & cfg, const dsv4_suffix_cand & s, double ds_rate) {
    if (s.empty() || ds_rate <= 0.0) return false;
    double rate = 0;
    const int k = dsv4_hybrid_best_len(dsv4_hybrid_probs(s, (size_t) cfg.k_suffix_max), cfg.v, cfg.suffix_ms, &rate);
    return k > 0 && rate >= cfg.margin * ds_rate;
}

// After both sources have run (d / conf may be empty when DSpark was skipped): the best linear candidate. conf = DSpark's raw confidence logits.
inline dsv4_hybrid_choice dsv4_hybrid_choose(const dsv4_hybrid_cfg & cfg, const dsv4_suffix_cand & s, const std::vector<int32_t> & d, const std::vector<float> & conf) {
    struct opt { dsv4_hybrid_src src; std::vector<int32_t> tok; std::vector<double> p; };
    const size_t ks = std::min<size_t>(s.tok.size(), (size_t) cfg.k_suffix_max), kd = std::min(d.size(), conf.size());
    std::vector<double> pd(kd);
    for (size_t i = 0; i < kd; ++i) pd[i] = 1.0 / (1.0 + std::exp(-(double) conf[i]));
    // positions where the suffix repeats DSpark's token (a leading run): two independent sources agreeing is stronger evidence than either alone
    size_t agree = 0;
    while (agree < ks && agree < kd && s.tok[agree] == d[agree]) ++agree;
    std::vector<opt> opts;
    if (kd > 0) {
        opt o{ dsv4_hybrid_src::dspark, std::vector<int32_t>(d.begin(), d.begin() + kd), pd };
        for (size_t i = 0; i < agree; ++i) {
            const double a = std::max(pd[i], (double) s.p[i]), b = std::min(pd[i], (double) s.p[i]);
            o.p[i] = a + 0.5 * (1.0 - a) * b;
        }
        opts.push_back(o);
    }
    if (cfg.merge && kd > 0 && ks > kd && agree == kd) {        // the suffix repeats the whole DSpark block and goes on
        opt o = opts.back();
        o.src = dsv4_hybrid_src::merged;
        for (size_t i = kd; i < ks; ++i) {
            o.tok.push_back(s.tok[i]);
            o.p.push_back(s.p[i]);
        }
        opts.push_back(o);
    }
    if (cfg.merge && kd > 0) {                      // suffix head, DSpark tail
        for (size_t m = agree + 1; m < ks && m < kd; ++m) {
            opt o{ dsv4_hybrid_src::merged, {}, {} };
            for (size_t i = 0; i < m; ++i) { o.tok.push_back(s.tok[i]); o.p.push_back(s.p[i]); }
            for (size_t i = m; i < kd; ++i) { o.tok.push_back(d[i]); o.p.push_back(pd[i] * cfg.mismatch_disc); }
            opts.push_back(o);
        }
    }
    if (ks > 0) {
        opt o{ dsv4_hybrid_src::suffix, std::vector<int32_t>(s.tok.begin(), s.tok.begin() + ks), {} };
        for (size_t i = 0; i < ks; ++i) o.p.push_back(s.p[i]);
        opts.push_back(o);
    }
    dsv4_hybrid_choice best;
    best.rate = 1.0 / dsv4_hybrid_verify_ms(cfg.v, 1);
    for (const auto & o : opts) {
        double r = 0;
        const int k = dsv4_hybrid_best_len(o.p, cfg.v, 0.0, &r);
        if (k > 0 && r > best.rate * (1.0 + 1e-12)) {
            best.rate = r;
            best.src = o.src;
            best.tok.assign(o.tok.begin(), o.tok.begin() + k);
            best.p.assign(o.p.begin(), o.p.begin() + k);
        }
    }
    return best;
}
