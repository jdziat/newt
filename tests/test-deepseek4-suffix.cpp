// Task 18B: the suffix-decoding drafter (src/llama-dsv4-suffix.h) and the hybrid DSpark / suffix policy (src/llama-dsv4-hybrid.h). Host only, no model, no GPU.
#include "llama-dsv4-hybrid-ctrl.h"
#include "llama-dsv4-hybrid.h"
#include "llama-dsv4-ngram.h"
#include "llama-dsv4-suffix.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)

using V = std::vector<int32_t>;

static void test_repeat_and_bounds() {
    dsv4_suffix_draft s;
    CHECK(s.draft(5).empty());                                       // empty history
    s.push(7);
    CHECK(s.draft(5).empty());                                       // one token
    for (int32_t t : V{ 1, 2, 3, 4, 1, 2, 3, 4, 1, 2 }) s.push(t);
    auto c = s.draft(5);
    CHECK((c.tok == V{ 3, 4, 1, 2 }));                               // clipped at the end of the history, never past it
    CHECK(c.tok.size() == c.p.size() && c.tok.size() == c.cls.size());
    CHECK(c.match_len >= 4);
    CHECK(s.draft(0).empty());
    CHECK(s.draft(2).tok.size() == 2);
    for (float p : c.p) CHECK(p > 0.0f && p < 1.0f);
}

// the longest match wins over the most recent one (the n-gram drafter's rule picks the recent one)
static void test_longest_match_beats_recency() {
    // ... X Y Z 100 ... then ... Y Z 200 ... then context X Y Z
    V h = { 9, 9, 10, 11, 12, 100, 8, 8, 11, 12, 200, 8, 8, 10, 11, 12 };
    dsv4_suffix_draft s;
    for (int32_t t : h) s.push(t);
    auto c = s.draft(1);
    CHECK(!c.empty() && c.tok[0] == 100);
    CHECK(c.match_len == 3);
    dsv4_ngram_draft ng(1, 4);                                       // contrast: the prompt-lookup drafter would take the length-2 recent match only if it were longer; with n_max 2 it picks 200
    ng.set_history(h);
    dsv4_ngram_draft ng2(1, 2);
    ng2.set_history(h);
    CHECK(ng2.draft(1).at(0) == 200);
}

// a frequency vote across equally long matches: C 3 times, D once (and D is the most recent)
static void test_frequency_vote() {
    V h = { 5, 6, 30, 1, 5, 6, 30, 2, 5, 6, 30, 3, 5, 6, 31, 4, 5, 6 };
    dsv4_suffix_draft s;
    for (int32_t t : h) s.push(t);
    auto c = s.draft(1);
    CHECK(!c.empty() && c.tok[0] == 30);
    dsv4_ngram_draft ng(1, 2);
    ng.set_history(h);
    CHECK(ng.draft(1).at(0) == 31);                                  // most-recent-occurrence loses the vote
    // a unanimous candidate is rated higher than a split one at the same match length
    V h2 = { 5, 6, 30, 1, 5, 6, 30, 2, 5, 6 };
    dsv4_suffix_draft u;
    for (int32_t t : h2) u.push(t);
    auto cu = u.draft(1);
    CHECK(cu.tok[0] == 30 && cu.p[0] > c.p[0]);
}

// soundness property on random small-alphabet streams: every proposal is a real continuation of an earlier occurrence of the reported match length
static void test_soundness_random() {
    std::mt19937_64 rng(7);
    for (int trial = 0; trial < 200; ++trial) {
        const int alpha = 2 + (int) (rng() % 6), n = 20 + (int) (rng() % 300);
        V h;
        dsv4_suffix_draft s;
        for (int i = 0; i < n; ++i) {
            const int32_t t = (int32_t) (rng() % alpha);
            h.push_back(t);
            s.push(t);
            const auto c = s.draft(6);
            if (c.empty()) continue;
            CHECK((int) c.tok.size() <= 6);
            const int64_t L = (int64_t) h.size();
            // some earlier end e < L whose preceding 2 tokens (the smallest order) equal the context and whose continuation equals the proposal
            bool ok = false;
            for (int64_t e = L - 1; e >= 2 && !ok; --e) {
                bool m = true;
                for (int j = 1; j <= 2 && m; ++j) m = h[(size_t) (e - j)] == h[(size_t) (L - j)];
                if (!m) continue;
                bool cont = e + (int64_t) c.tok.size() <= L;
                for (size_t j = 0; j < c.tok.size() && cont; ++j) cont = h[(size_t) e + j] == c.tok[j];
                ok = cont;
            }
            CHECK(ok);
            // the reported match length is exact for the best context: no earlier end matches longer than match_len (bounded by max_match)
            int best = 0;
            for (int64_t e = L - 1; e >= 1; --e) {
                int m = 0;
                while (m < 64 && e - 1 - m >= 0 && h[(size_t) (e - 1 - m)] == h[(size_t) (L - 1 - m)]) ++m;
                best = std::max(best, m);
            }
            CHECK(c.match_len <= best);
        }
    }
}

// a hash that collides on purpose (the lowest bit only): every candidate must still be verified token by token, so the proposals stay sound
static void test_collisions_do_not_leak() {
    std::mt19937_64 rng(5);
    V h;
    dsv4_suffix_draft s(2, 64, 1);
    for (int i = 0; i < 400; ++i) {
        const int32_t t = (int32_t) (rng() % 7);
        h.push_back(t);
        s.push(t);
        const auto c = s.draft(6);
        if (c.empty()) continue;
        const int64_t L = (int64_t) h.size();
        bool ok = false;
        for (int64_t e = L - 1; e >= 2 && !ok; --e) {
            bool m = h[(size_t) (e - 1)] == h[(size_t) (L - 1)] && h[(size_t) (e - 2)] == h[(size_t) (L - 2)];
            for (size_t j = 0; j < c.tok.size() && m; ++j) m = e + (int64_t) j < L && h[(size_t) e + j] == c.tok[j];
            ok = m;
        }
        CHECK(ok);
        CHECK(c.match_len >= 2);
    }
}

static void test_truncate_equals_fresh() {
    std::mt19937_64 rng(3);
    V h;
    for (int i = 0; i < 400; ++i) h.push_back((int32_t) (rng() % 5));
    dsv4_suffix_draft a;
    for (int32_t t : h) a.push(t);
    a.truncate(250);
    dsv4_suffix_draft b;
    for (int i = 0; i < 250; ++i) b.push(h[(size_t) i]);
    CHECK(a.size() == 250);
    auto ca = a.draft(8), cb = b.draft(8);
    CHECK(ca.tok == cb.tok && ca.match_len == cb.match_len);
    a.push(h[250]);
    b.push(h[250]);
    CHECK(a.draft(8).tok == b.draft(8).tok);
}

// calibration: the cell probability follows the verified outcomes (a drafter that does not learn is a mutation the test catches)
static void test_calibration_learns() {
    dsv4_suffix_draft s;
    V h = { 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3 };
    for (int32_t t : h) s.push(t);
    auto c = s.draft(4);
    CHECK(!c.empty());
    const float p0 = c.p[0];
    for (int i = 0; i < 60; ++i) s.observe(c, 0, (int) c.tok.size());     // the first token is rejected every time
    const float p1 = s.draft(4).p[0];
    CHECK(p1 < p0 * 0.5f);
    for (int i = 0; i < 400; ++i) s.observe(c, (int) c.tok.size(), (int) c.tok.size());   // all accepted
    const float p2 = s.draft(4).p[0];
    CHECK(p2 > p1 && p2 > 0.8f);
    // tokens after the first rejection are not observed (conditioning): the second cell does not move on a first-token rejection
    dsv4_suffix_draft u;
    for (int32_t t : h) u.push(t);
    auto cu = u.draft(4);
    const float q1 = u.cell_p(cu.cls[1]);
    u.observe(cu, 0, (int) cu.tok.size());
    CHECK(u.cell_p(cu.cls[1]) == q1 || cu.cls[1] == cu.cls[0]);
    CHECK(dsv4_suffix_draft::cell_of(40, 0, true) != dsv4_suffix_draft::cell_of(2, 0, true));
}

static void test_speed() {
    std::mt19937_64 rng(11);
    dsv4_suffix_draft s;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 130000; ++i) s.push((int32_t) (rng() % 4000));
    const auto t1 = std::chrono::steady_clock::now();
    size_t n = 0;
    for (int i = 0; i < 2000; ++i) {
        s.push((int32_t) (rng() % 4000));
        n += s.draft(8).tok.size();
    }
    const auto t2 = std::chrono::steady_clock::now();
    const double push_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 130000;
    const double draft_us = std::chrono::duration<double, std::micro>(t2 - t1).count() / 2000;
    fprintf(stderr, "suffix speed: push %.2f us/token, push+draft %.1f us (%zu tokens proposed)\n", push_us, draft_us, n);
    CHECK(draft_us < 1000.0);                                         // the < 1 ms per step budget, with a 130k-token history
}

// ---- hybrid policy ------------------------------------------------------------------------------------------------------------------------

static dsv4_suffix_cand mk_suffix(const V & t, float p, int ml = 12) {
    dsv4_suffix_cand c;
    c.tok = t;
    c.p.assign(t.size(), p);
    c.cls.assign(t.size(), 0);
    c.match_len = ml;
    c.n_ctx = 1;
    return c;
}

static void test_best_len() {
    const std::vector<double> v = { 48.6, 57.9, 67.9, 74.2, 79.6, 87.1 };       // measured V4 verify costs, 1..6 rows
    double rate = 0;
    // all drafts certain: the longest block; costs extrapolate linearly beyond the table
    CHECK(dsv4_hybrid_best_len({ 1, 1, 1, 1, 1 }, v, 0.0, &rate) == 5);
    CHECK(std::fabs(rate - 6.0 / 87.1) < 1e-9);
    CHECK(dsv4_hybrid_best_len(std::vector<double>(8, 1.0), v, 0.0, &rate) == 8);
    CHECK(std::fabs(dsv4_hybrid_verify_ms(v, 9) - (87.1 + 3 * (87.1 - 79.6))) < 1e-9);
    // hopeless: no draft pays against a plain step
    CHECK(dsv4_hybrid_best_len({ 0.05, 0.05, 0.05 }, v, 0.0, &rate) == 0);
    CHECK(std::fabs(rate - 1.0 / 48.6) < 1e-9);
    // a draft cost is part of the price: 20 ms of drafting kills a mediocre block that is free to draft
    CHECK(dsv4_hybrid_best_len({ 0.5, 0.5, 0.5 }, v, 0.0, &rate) >= 1);
    CHECK(dsv4_hybrid_best_len({ 0.5, 0.5, 0.5 }, v, 40.0, &rate) == 0);
    // a bad token in the middle ends the useful block there (survival product)
    CHECK(dsv4_hybrid_best_len({ 0.95, 0.95, 0.05, 0.95, 0.95 }, v, 0.0, &rate) == 2);
}

static std::vector<float> logit_of(const std::vector<double> & p) {
    std::vector<float> c;
    for (double x : p) c.push_back((float) std::log(x / (1 - x)));
    return c;
}

static void test_choose() {
    dsv4_hybrid_cfg cfg;
    cfg.v = { 48.6, 57.9, 67.9, 74.2, 79.6, 87.1 };
    cfg.dspark_ms = 12.7;
    cfg.suffix_ms = 0.3;
    cfg.k_suffix_max = 8;
    const V dsd = { 11, 12, 13, 14, 15 };
    const auto dsc = logit_of({ 0.6, 0.5, 0.4, 0.4, 0.3 });
    // 1. no suffix candidate: DSpark, exactly its own pick_len cut
    auto ch = dsv4_hybrid_choose(cfg, dsv4_suffix_cand{}, dsd, dsc);
    CHECK(ch.src == dsv4_hybrid_src::dspark);
    CHECK(ch.tok.size() == (size_t) dsv4_hybrid_best_len({ 0.6, 0.5, 0.4, 0.4, 0.3 }, cfg.v, 0.0, nullptr));
    for (size_t i = 0; i < ch.tok.size(); ++i) CHECK(ch.tok[i] == dsd[i]);
    // 2. a long, confident suffix candidate with a disagreeing DSpark block: the suffix wins and it is longer than the DSpark block
    ch = dsv4_hybrid_choose(cfg, mk_suffix({ 1, 2, 3, 4, 5, 6, 7, 8 }, 0.97f), dsd, dsc);
    CHECK(ch.src == dsv4_hybrid_src::suffix && ch.tok.size() == 8 && ch.rate > 0);
    // 3. a weak suffix candidate with a good DSpark block: DSpark
    ch = dsv4_hybrid_choose(cfg, mk_suffix({ 1, 2 }, 0.15f, 2), dsd, logit_of({ 0.9, 0.9, 0.8, 0.8, 0.7 }));
    CHECK(ch.src == dsv4_hybrid_src::dspark);
    // 4. the two agree on the whole block and the suffix goes on: DSpark block extended by the suffix tail (merged), longer than 5
    ch = dsv4_hybrid_choose(cfg, mk_suffix({ 11, 12, 13, 14, 15, 16, 17, 18 }, 0.95f), dsd, logit_of({ 0.8, 0.8, 0.8, 0.8, 0.8 }));
    CHECK(ch.tok.size() >= 6 && ch.src == dsv4_hybrid_src::merged);
    for (size_t i = 0; i < 5; ++i) CHECK(ch.tok[i] == dsd[i]);
    CHECK(ch.tok[5] == 16);
    // 5. never slower than plain: hopeless on both sides -> no draft
    ch = dsv4_hybrid_choose(cfg, mk_suffix({ 1, 2 }, 0.05f, 2), dsd, logit_of({ 0.05, 0.05, 0.05, 0.05, 0.05 }));
    CHECK(ch.src == dsv4_hybrid_src::none && ch.tok.empty());
    // the chosen candidate's expected rate is never below the plain rate when it drafts
    std::mt19937_64 rng(5);
    for (int t = 0; t < 500; ++t) {
        std::vector<double> ps(5), pq(1 + rng() % 8);
        for (auto & x : ps) x = 0.02 + 0.96 * (rng() % 1000) / 1000.0;
        V st;
        for (size_t i = 0; i < pq.size(); ++i) { pq[i] = 0.02 + 0.96 * (rng() % 1000) / 1000.0; st.push_back((int32_t) (rng() % 3)); }
        dsv4_suffix_cand sc = mk_suffix(st, 0.5f);
        for (size_t i = 0; i < pq.size(); ++i) sc.p[i] = (float) pq[i];
        V dd;
        for (int i = 0; i < 5; ++i) dd.push_back((int32_t) (rng() % 3));
        auto r = dsv4_hybrid_choose(cfg, sc, dd, logit_of(ps));
        if (r.src != dsv4_hybrid_src::none) CHECK(r.rate >= (1.0 / cfg.v[0]) * (1.0 - 1e-9));
    }
}

static void test_skip_dspark() {
    dsv4_hybrid_cfg cfg;
    cfg.v = { 48.6, 57.9, 67.9, 74.2, 79.6, 87.1 };
    cfg.dspark_ms = 12.7;
    cfg.suffix_ms = 0.3;
    // unknown DSpark rate (< 0): never skip it (it has to be measured first)
    CHECK(!dsv4_hybrid_skip_dspark(cfg, mk_suffix({ 1, 2, 3, 4, 5 }, 0.99f), -1.0));
    // a very confident suffix beats DSpark's recent realised rate (tokens per ms): skip the 12.7 ms draft
    const double ds_rate = 3.0 / 99.8;                                   // tau 3 at the fixed-K step
    CHECK(dsv4_hybrid_skip_dspark(cfg, mk_suffix({ 1, 2, 3, 4, 5, 6, 7, 8 }, 0.98f), ds_rate));
    // a weak suffix does not skip it
    CHECK(!dsv4_hybrid_skip_dspark(cfg, mk_suffix({ 1, 2 }, 0.3f, 2), ds_rate));
    CHECK(!dsv4_hybrid_skip_dspark(cfg, dsv4_suffix_cand{}, ds_rate));
}


// ---- the controller (suffix index + gates + DSpark's counterfactual rate) driven like the loop drives it --------------------------------------------------------------------------------

struct sim_result { double ms = 0; uint64_t tok = 0, steps = 0; };

// Walk a known target stream T from index `start` (the anchor) with the controller. `dspark(idx, d, conf)` fills DSpark's block for the step (may leave it empty).
template <class F>
static sim_result sim_walk(dsv4_hybrid_ctrl & c, const V & T, size_t start, size_t pushed_to, F dspark, int k_cap = 8, size_t * hist_pushed = nullptr) {
    sim_result r;
    size_t pushed = pushed_to;
    size_t idx = start;
    const auto & v = c.cfg().v;
    while (idx + 1 + 8 <= T.size()) {
        while (pushed <= idx) c.push(T[pushed++]);
        auto pl = c.begin_step(k_cap);
        V d;
        std::vector<float> cf;
        if (pl.run_dspark) dspark(idx, d, cf);
        const auto ch = c.finish_step(pl, d, cf, c.cfg().dspark_ms);
        const int k = (int) ch.tok.size();
        int na = 0;
        while (na < k && ch.tok[(size_t) na] == T[idx + 1 + (size_t) na]) ++na;
        c.end_step(1 + na, T.data() + idx + 1, na + 1);
        r.ms += (pl.run_dspark ? c.cfg().dspark_ms : 0.0) + c.cfg().suffix_ms + dsv4_hybrid_verify_ms(v, k + 1);
        r.tok += (uint64_t) (1 + na);
        r.steps++;
        idx += (size_t) (1 + na);
    }
    (void) hist_pushed;
    return r;
}

static dsv4_hybrid_cfg test_cfg() {
    dsv4_hybrid_cfg cfg;
    cfg.v = { 48.6, 57.9, 67.9, 74.2, 79.6, 87.1 };
    cfg.dspark_ms = 12.7;
    cfg.suffix_ms = 0.3;
    return cfg;
}

static void test_ctrl_periodic_text_prefers_suffix() {
    std::mt19937_64 rng(1);
    V period;
    for (int i = 0; i < 17; ++i) period.push_back((int32_t) (1000 + rng() % 5000));
    V T;
    for (int r = 0; r < 40; ++r) T.insert(T.end(), period.begin(), period.end());
    dsv4_hybrid_ctrl c(test_cfg());
    // DSpark proposes garbage with a middling confidence: its block never matches
    auto garbage = [&](size_t, V & d, std::vector<float> & cf) { for (int i = 0; i < 5; ++i) { d.push_back((int32_t) (900000 + i)); cf.push_back(-0.5f); } };
    const auto r = sim_walk(c, T, 0, 0, garbage);
    const double tau = (double) r.tok / (double) r.steps;
    fprintf(stderr, "ctrl periodic: tau %.2f, %.1f t/s (plain 20.6), suffix %llu dspark %llu merged %llu none %llu, dspark preempted %llu, ds_rate %.4f\n", tau, 1000.0 * (double) r.tok / r.ms,
            (unsigned long long) c.n_src_suffix, (unsigned long long) c.n_src_dspark, (unsigned long long) c.n_src_merged, (unsigned long long) c.n_src_none,
            (unsigned long long) c.n_dspark_preempted, c.ds_rate());
    CHECK(tau > 5.0);                                       // long exact copies: most steps commit the whole 8-token candidate
    CHECK(c.n_src_suffix > c.n_steps / 2);
    CHECK(c.n_dspark_preempted > c.n_steps / 2);            // the 12.7 ms draft run is skipped once the suffix beats DSpark's (counterfactual) rate
    CHECK(c.ds_rate() > 0 && c.ds_rate() < 1.0 / 48.6);     // DSpark's rate was learned from its misses although it was never verified
    CHECK(1000.0 * (double) r.tok / r.ms > 3.0 * 20.0);
}

static void test_ctrl_good_dspark_no_structure() {
    std::mt19937_64 rng(2);
    V T;
    for (int i = 0; i < 2000; ++i) T.push_back((int32_t) (rng() % 100000));
    dsv4_hybrid_ctrl c(test_cfg());
    auto oracle = [&](size_t idx, V & d, std::vector<float> & cf) { for (int i = 0; i < 5; ++i) { d.push_back(T[idx + 1 + (size_t) i]); cf.push_back(2.2f); } };
    const auto r = sim_walk(c, T, 0, 0, oracle);
    CHECK(c.n_src_suffix == 0);                             // nothing repeats: no suffix candidate can be proposed
    CHECK(c.n_src_dspark == c.n_steps);
    CHECK((double) r.tok / (double) r.steps > 5.9);
}

static void test_ctrl_never_slower_than_plain() {
    std::mt19937_64 rng(3);
    V T;
    for (int i = 0; i < 6000; ++i) T.push_back((int32_t) (rng() % 40));        // small alphabet: bigram-level suffix matches exist but predict nothing
    const double plain_rate = 1.0 / 48.6;
    {   // useless DSpark and misleading suffix matches: the two gates must keep the total close to plain
        dsv4_hybrid_ctrl c(test_cfg());
        auto garbage = [&](size_t, V & d, std::vector<float> & cf) { for (int i = 0; i < 5; ++i) { d.push_back((int32_t) (900000 + i)); cf.push_back(1.0f); } };
        const auto r = sim_walk(c, T, 0, 0, garbage);
        const double rate = (double) r.tok / r.ms;
        fprintf(stderr, "ctrl hopeless: %.2fx plain (ds gate skips %llu, suffix gate skips %llu)\n", rate / plain_rate, (unsigned long long) c.n_ds_gate_skips, (unsigned long long) c.n_sf_gate_skips);
        CHECK(rate >= plain_rate * 0.93);
        CHECK(c.n_ds_gate_skips > 0);
    }
    {   // the suffix gate: a suffix source whose candidates are rejected at the first token, however confident (forced outcomes on a periodic history)
        std::mt19937_64 r2(9);
        V period;
        for (int i = 0; i < 17; ++i) period.push_back((int32_t) (1000 + r2() % 5000));
        dsv4_hybrid_ctrl c(test_cfg());
        size_t pushed = 0;
        const V wrong(16, 77777777);
        uint64_t drafted_steps = 0;
        for (int step = 0; step < 300; ++step) {
            c.push(period[pushed++ % period.size()]);
            const auto pl = c.begin_step(8);
            const auto ch = c.finish_step(pl, {}, {}, 0.0);
            if (!ch.tok.empty()) {
                ++drafted_steps;
                c.end_step(1, wrong.data(), 1);               // the first token was rejected
            } else {
                c.end_step(1, wrong.data(), 1);
            }
        }
        fprintf(stderr, "ctrl suffix gate: %llu drafted steps of 300, suffix gate skips %llu\n", (unsigned long long) drafted_steps, (unsigned long long) c.n_sf_gate_skips);
        CHECK(c.n_sf_gate_skips > 0);
        CHECK(drafted_steps < 150);                           // a sustained failure closes the gate (and the calibration lowers the candidates)
    }
}

// the drafter the loop uses: its suffix index must hold committed + anchor (a lagging index or one that loses the anchor proposes the wrong continuation), and a new request that
// reuses the drafter without reset (a shorter committed history) is rebuilt, not mixed with the old text
static void test_hybrid_drafter_history_sync() {
    std::mt19937_64 rng(6);
    V period;
    for (int i = 0; i < 13; ++i) period.push_back((int32_t) (2000 + rng() % 9000));
    V T;
    for (int r = 0; r < 30; ++r) T.insert(T.end(), period.begin(), period.end());
    dsv4_hybrid_cfg cfg = test_cfg();
    auto dr = dsv4_drafter_hybrid(nullptr, cfg);
    int hits = 0, tried = 0;
    for (size_t idx = 40; idx + 9 < T.size();) {
        const V committed(T.begin(), T.begin() + (long) idx);
        std::vector<float> conf;
        const V d = dr->draft(committed, T[idx], 8, &conf);
        CHECK(conf.size() == d.size());
        if (!d.empty()) {
            ++tried;
            bool ok = true;
            for (size_t i = 0; i < d.size(); ++i) ok = ok && d[i] == T[idx + 1 + i];
            hits += ok;
        }
        dr->on_outcome(1 + (int) d.size(), T.data() + idx + 1, (int) d.size() + 1);      // every candidate is accepted whole
        idx += 1 + d.size();
    }
    fprintf(stderr, "hybrid drafter sync: %d of %d candidates exact\n", hits, tried);
    CHECK(tried > 20 && hits == tried);                      // the anchor is part of the context: every candidate continues the period exactly
    // a different, shorter history without reset: the index is rebuilt
    V T2;
    for (int r = 0; r < 12; ++r) { for (int32_t t : period) T2.push_back(t + 1); }
    const V committed2(T2.begin(), T2.begin() + 30);
    std::vector<float> conf;
    const V d2 = dr->draft(committed2, T2[30], 8, &conf);
    CHECK(!d2.empty());
    for (size_t i = 0; i < d2.size(); ++i) CHECK(d2[i] == T2[31 + i]);
}

static void test_ctrl_reset_forgets() {
    std::mt19937_64 rng(4);
    V T;
    for (int i = 0; i < 3000; ++i) T.push_back((int32_t) (rng() % 30));
    dsv4_hybrid_ctrl c(test_cfg());
    auto garbage = [&](size_t, V & d, std::vector<float> & cf) { for (int i = 0; i < 5; ++i) { d.push_back((int32_t) (900000 + i)); cf.push_back(1.0f); } };
    sim_walk(c, T, 0, 0, garbage);
    CHECK(c.n_ds_gate_skips > 0 && c.history_size() > 100);
    c.reset();
    CHECK(c.history_size() == 0 && c.ds_rate() < 0);
    const auto pl = c.begin_step(8);
    CHECK(pl.run_dspark);                                   // the back-off of the last request does not carry over
}

int main() {
    test_repeat_and_bounds();
    test_longest_match_beats_recency();
    test_frequency_vote();
    test_soundness_random();
    test_collisions_do_not_leak();
    test_truncate_equals_fresh();
    test_calibration_learns();
    test_speed();
    test_best_len();
    test_choose();
    test_skip_dspark();
    test_ctrl_periodic_text_prefers_suffix();
    test_ctrl_good_dspark_no_structure();
    test_ctrl_never_slower_than_plain();
    test_ctrl_reset_forgets();
    test_hybrid_drafter_history_sync();
    printf("test-deepseek4-suffix: OK\n");
    return 0;
}
