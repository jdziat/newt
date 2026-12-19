// DeepSeek V4 Flash speculative loop (Task 16B step 3): src/llama-spec-dsv4.{h,cpp} on the CPU tiny exact-weight model dsv4-tiny-mtp-f32.gguf.
//   (a) greedy: the loop's output is IDENTICAL to plain greedy decode for 300 tokens with the DSpark drafter, the n-gram drafter, scripted drafters accepting exactly 0..5,
//       no drafts, the confidence gate (threshold / throughput rule), and a stop token mid-block; a mutated acceptance (accept every draft) diverges
//   (b) sampling: the acceptance function reproduces the target distribution (chi-square, fixed seeds) for deterministic and stochastic drafts, first token and the pair; each
//       of three mutated rules (accept all / no residual / inverted ratio) fails the same bound; end to end on the tiny model: the 2nd generated token of the loop under
//       temperature + top-k follows the main model's distribution given the 1st (chi-square), the accept-all mutation fails it
//   (c) the pure helpers (probs / top-k / top-p, confidence cut, throughput rule)
//   (d) the stats struct (tau, per-position accept, histogram)
// Needs DSV4_TEST_GGUF; prints SKIP without it. DSV4_TEST_ONLY=<substring> selects tests.
#include "llama.h"
#include "llama-model.h"
#include "llama-memory.h"
#include "llama-memory-dsv4.h"
#include "llama-memory-dsv4-draft.h"
#include "llama-dsv4-hybrid.h"
#include "llama-spec-dsv4.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)

static int g_threads = 4;
static void quiet_log(ggml_log_level level, const char * text, void *) { if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr); }

static llama_model * load(const std::string & path) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode     = LLAMA_LOAD_MODE_NONE;
    llama_model * m = llama_model_load_from_file(path.c_str(), mp);
    CHECK(m != nullptr);
    return m;
}

static llama_context * make_ctx(llama_model * m, uint32_t n_ctx = 640, uint32_t rollback = 24) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = n_ctx; cp.n_ubatch = 64; cp.n_seq_max = 1;
    cp.n_threads = g_threads; cp.n_threads_batch = g_threads;
    cp.n_spec_rollback = rollback;
    llama_context * c = llama_init_from_model(m, cp);
    CHECK(c != nullptr);
    return c;
}

// ---- plain greedy (independent of the loop: one decode call per token) ---------------------------------------------------------------------------------------------
static std::vector<int32_t> plain_greedy(llama_model * m, const std::vector<int32_t> & prompt, int n_gen) {
    llama_context * ctx = make_ctx(m);
    auto tgt = dsv4_spec_target_from_context(ctx);
    const int64_t V = tgt->n_vocab();
    CHECK(tgt->decode(prompt.data(), 0, (int) prompt.size(), false));
    int32_t next = dsv4_spec_argmax(tgt->logits(0), V);
    std::vector<int32_t> gen;
    int64_t pos = (int64_t) prompt.size();
    for (int i = 0; i < n_gen; ++i) {
        gen.push_back(next);
        CHECK(tgt->decode(&next, pos++, 1, false));
        next = dsv4_spec_argmax(tgt->logits(0), V);
    }
    llama_free(ctx);
    return gen;
}

static std::vector<int32_t> prompt_of(const std::string & dir, int n) {
    // the prompt of the 16A fixtures: any fixed token list works; use a deterministic pseudo-random one in range
    (void) dir;
    std::mt19937 rng(77);
    std::vector<int32_t> v(n);
    for (auto & x : v) x = (int32_t) (1 + rng() % 60);
    return v;
}

struct run_out { std::vector<int32_t> tokens; dsv4_spec_stats st; int64_t mem_tokens = -1; };

static run_out run_loop(llama_model * m, const std::vector<int32_t> & prompt, int n_gen, dsv4_drafter * dr, const dsv4_spec_params & sp, uint32_t rollback = 24) {
    llama_context * ctx = make_ctx(m, 640, rollback);
    auto tgt = dsv4_spec_target_from_context(ctx);
    dsv4_spec_loop loop(*tgt, dr, sp);
    CHECK(loop.prefill(prompt));
    run_out r;
    CHECK(loop.generate(n_gen, &r.tokens));
    CHECK(loop.error().empty());
    r.st = loop.stats();
    auto * mem = dynamic_cast<llama_memory_dsv4 *>(llama_get_memory(ctx));
    CHECK(mem && !mem->poisoned());
    r.mem_tokens = (int64_t) mem->n_tokens();
    CHECK(r.mem_tokens == (int64_t) loop.committed().size());      // the memory holds exactly the committed rows: every rejected row was rolled back
    llama_free(ctx);
    return r;
}

static void report(const char * name, const dsv4_spec_stats & s) {
    printf("  %-38s %3llu steps, tau %.3f (committed %llu / drafted %llu / accepted %llu, accept rate %.3f), accepted-count histogram:", name, (unsigned long long) s.steps, s.tau(),
           (unsigned long long) s.committed, (unsigned long long) s.drafted, (unsigned long long) s.accepted, s.accept_rate());
    for (int i = 0; i <= 5; ++i) printf(" %d:%llu", i, (unsigned long long) s.accepted_hist[i]);
    printf("\n");
}

static void test_greedy_identical(llama_model * m, const std::string & dir) {
    printf("spec_loop_greedy_equals_plain_greedy (300 tokens)\n");
    const int N = 300;
    const auto prompt = prompt_of(dir, 20);
    const auto want = plain_greedy(m, prompt, N);
    std::vector<int32_t> truth = prompt;
    truth.insert(truth.end(), want.begin(), want.end());
    const int64_t V = m->output->ne[1];
    dsv4_spec_params sp;
    sp.k_max = 5;
    {   // the DSpark draft (greedy Markov chain) of the shipped stage weights
        llama_dsv4_draft draft(*m, 24, nullptr, g_threads);
        auto dr = dsv4_drafter_dspark(draft);
        const auto r = run_loop(m, prompt, N, dr.get(), sp);
        CHECK(r.tokens == want);
        report("dspark draft", r.st);
        CHECK(r.st.steps >= 1 && r.st.committed >= (uint64_t) N);
        // the confidence gate: a threshold cuts blocks (never changes the output), and the throughput rule with a verify-time table too
        dsv4_spec_params sg = sp;
        sg.conf_threshold = 0.5f;
        llama_dsv4_draft d2(*m, 24, nullptr, g_threads);
        auto dr2 = dsv4_drafter_dspark(d2);
        const auto g = run_loop(m, prompt, N, dr2.get(), sg);
        CHECK(g.tokens == want);
        report("dspark draft, confidence >= 0.5", g.st);
        CHECK(g.st.drafted < r.st.drafted);       // the gate shortened blocks
        dsv4_spec_params st2 = sp;
        st2.verify_time = { 1.0, 1.1, 1.2, 1.3, 1.4, 1.5 };
        llama_dsv4_draft d3(*m, 24, nullptr, g_threads);
        auto dr3 = dsv4_drafter_dspark(d3);
        const auto t = run_loop(m, prompt, N, dr3.get(), st2);
        CHECK(t.tokens == want);
        report("dspark draft, throughput rule", t.st);
    }
    {   // the n-gram drafter
        auto dr = dsv4_drafter_ngram(1, 4);
        const auto r = run_loop(m, prompt, N, dr.get(), sp);
        CHECK(r.tokens == want);
        report("n-gram (prompt lookup)", r.st);
        CHECK(r.st.tau() > 1.0);
    }
    // scripted drafters that propose the TRUE continuation, corrupted at index r (0..4: the verify accepts exactly r tokens; 5: all five accepted)
    for (int r = 0; r <= 5; ++r) {
        auto dr = dsv4_drafter_script([&](const std::vector<int32_t> & hist, int32_t, int k_max) {
            std::vector<int32_t> d;
            const size_t at = hist.size() + 1;      // hist = committed, the anchor is at position hist.size(); the proposals start one later
            for (int i = 0; i < k_max && at + i < truth.size(); ++i) d.push_back(truth[at + i]);
            if (r < (int) d.size()) d[(size_t) r] = (d[(size_t) r] + 1) % (int32_t) V;
            return d;
        });
        const auto o = run_loop(m, prompt, N, dr.get(), sp);
        CHECK(o.tokens == want);
        char nm[64];
        snprintf(nm, sizeof nm, "scripted, corrupt index %d", r);
        report(nm, o.st);
        if (r < 5) CHECK(o.st.accepted_hist[r] > 0 && o.st.accepted_hist[5] == 0);
        else CHECK(o.st.accepted_hist[5] > 0);
        CHECK((r == 0 || o.st.accepted_at[0] > 0) && o.st.drafted_at[0] == o.st.steps - o.st.no_draft_steps);   // per-position accounting
    }
    {   // no drafts: plain steps
        auto dr = dsv4_drafter_script([](const std::vector<int32_t> &, int32_t, int) { return std::vector<int32_t>(); });
        const auto o = run_loop(m, prompt, N, dr.get(), sp);
        CHECK(o.tokens == want && o.st.tau() == 1.0 && o.st.no_draft_steps == o.st.steps);
        report("no drafts (plain steps)", o.st);
        const auto o2 = run_loop(m, prompt, N, nullptr, sp);     // no drafter at all
        CHECK(o2.tokens == want);
    }
    {   // R = 8 (small rollback capacity): k is capped by R, still identical
        auto dr = dsv4_drafter_ngram(1, 4);
        dsv4_spec_params s2 = sp;
        s2.k_max = 5;
        const auto o = run_loop(m, prompt, N, dr.get(), s2, 3);     // R = 3 caps the draft at 3
        CHECK(o.tokens == want);
        for (int i = 3; i < 16; ++i) CHECK(o.st.drafted_at[i] == 0);
        report("n-gram, R = 3 caps k at 3", o.st);
    }
    {   // a stop token mid-block: the output ends at (and includes) its first occurrence; the memory holds exactly the committed rows
        const int at = 57;
        const int32_t stop = want[(size_t) at];
        size_t first = 0;
        while (want[first] != stop) ++first;
        dsv4_spec_params s3 = sp;
        s3.stop_tokens = { stop };
        for (int mode = 0; mode < 2; ++mode) {
            llama_dsv4_draft draft(*m, 24, nullptr, g_threads);
            auto dr = mode ? dsv4_drafter_dspark(draft) : dsv4_drafter_ngram(1, 4);
            llama_context * ctx = make_ctx(m);
            auto tgt = dsv4_spec_target_from_context(ctx);
            dsv4_spec_loop loop(*tgt, dr.get(), s3);
            CHECK(loop.prefill(prompt));
            std::vector<int32_t> got;
            CHECK(loop.generate(N, &got));
            CHECK(loop.finished());
            CHECK(got.size() == first + 1 && std::equal(got.begin(), got.end(), want.begin()));
            CHECK((int64_t) dynamic_cast<llama_memory_dsv4 *>(llama_get_memory(ctx))->n_tokens() == (int64_t) loop.committed().size());
            llama_free(ctx);
        }
        printf("  stop token (first occurrence at generated index %zu): output ends there, memory == committed rows\n", first);
    }
    {   // MUTATION of the loop: accept every draft (no argmax check) with a drafter that corrupts index 0 must diverge from greedy: the equality has teeth
        auto dr = dsv4_drafter_script([&](const std::vector<int32_t> & hist, int32_t, int k_max) {
            std::vector<int32_t> d;
            const size_t at = hist.size() + 1;
            for (int i = 0; i < k_max && at + i < truth.size(); ++i) d.push_back(truth[at + i]);
            if (!d.empty()) d[0] = (d[0] + 1) % (int32_t) V;
            return d;
        });
        dsv4_spec_params sm = sp;
        sm.test_accept_all = true;
        const auto o = run_loop(m, prompt, N, dr.get(), sm);
        CHECK(o.tokens != want);
        printf("  mutated loop (accept every draft): diverges from greedy, as it must\n");
    }
}

// ---- pure helpers ------------------------------------------------------------------------------------------------------------------------------------------------
static void test_helpers() {
    printf("spec_helpers\n");
    // probs: temperature, top-k, top-p
    const float lg[6] = { 2.0f, 1.0f, 0.5f, 0.0f, -1.0f, 1.0f };
    std::vector<double> p;
    dsv4_spec_probs(lg, 6, { 0.0f, 0, 1.0f }, p);
    CHECK(p[0] == 1.0 && std::accumulate(p.begin(), p.end(), 0.0) == 1.0);
    dsv4_spec_probs(lg, 6, { 1.0f, 0, 1.0f }, p);
    double z = 0;
    for (float x : lg) z += std::exp((double) x);
    for (int i = 0; i < 6; ++i) CHECK(std::fabs(p[(size_t) i] - std::exp((double) lg[i]) / z) < 1e-12);
    dsv4_spec_probs(lg, 6, { 1.0f, 2, 1.0f }, p);                       // top-2: tokens 0 and (tie 1 / 5: the lower index) 1
    CHECK(p[2] == 0 && p[3] == 0 && p[4] == 0 && p[5] == 0 && std::fabs(p[0] + p[1] - 1.0) < 1e-12 && p[0] > p[1]);
    dsv4_spec_probs(lg, 6, { 1.0f, 0, 0.5f }, p);                       // top-p 0.5: the first token alone holds ~0.42 -> two tokens needed
    CHECK(p[0] > 0 && p[1] > 0 && p[2] == 0 && std::fabs(p[0] + p[1] - 1.0) < 1e-12);
    dsv4_spec_probs(lg, 6, { 0.5f, 0, 1.0f }, p);                       // a colder distribution is sharper
    CHECK(p[0] > std::exp(2.0) / z);
    // confidence cut: the first i with sigmoid(conf_i) < threshold
    const float cf[5] = { 3.0f, 2.0f, -0.2f, 4.0f, 4.0f };            // sigmoid: .95 .88 .45 .98 .98
    CHECK(dsv4_spec_conf_cut(cf, 5, 0.0f) == 5);
    CHECK(dsv4_spec_conf_cut(cf, 5, 0.5f) == 2);
    CHECK(dsv4_spec_conf_cut(cf, 5, 0.4f) == 5);
    CHECK(dsv4_spec_conf_cut(cf, 5, 0.96f) == 0);
    // throughput rule: S_i = running product; a flat verify cost wants the full block, a steep one cuts
    const float good[5] = { 6.0f, 6.0f, 6.0f, 6.0f, 6.0f };
    CHECK(dsv4_spec_pick_len(good, 5, { 1, 1, 1, 1, 1, 1 }) == 5);
    CHECK(dsv4_spec_pick_len(good, 5, { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 }) == 0);              // a verify row costs a full step: speculation does not pay
    CHECK(dsv4_spec_pick_len(cf, 5, { 1.0, 1.1, 1.2, 1.3, 1.4, 1.5 }) == 5);               // cheap rows: the full block still pays
    CHECK(dsv4_spec_pick_len(cf, 5, { 1.0, 1.5, 2.0, 2.5, 3.0, 3.5 }) == 2);               // costly rows: the low-confidence third draft ends the useful block (rate 1.39 at k = 2)
    const float bad[5] = { -6.0f, -6.0f, -6.0f, -6.0f, -6.0f };
    CHECK(dsv4_spec_pick_len(bad, 5, { 1.0, 1.1, 1.2, 1.3, 1.4, 1.5 }) == 0);               // a hopeless draft is not worth even one extra row
    // Task 16E gate: measured verify time of 1..6 rows (a plain step, then k = 1..5 drafts) and a 15 ms draft
    {
        const std::vector<double> v = { 52, 64, 76, 82, 96, 104 };
        dsv4_spec_gate good(v, 1.0, 4, 32);
        for (int i = 0; i < 40; ++i) {                          // tau 4 at k = 5: 4 / (15 + 104) = 0.034 tokens/ms against 1/52 = 0.019
            CHECK(!good.skip());
            good.observe(5, 4, 15.0);
        }
        CHECK(good.n_skipped == 0 && good.skip_left() == 0);
        dsv4_spec_gate bad(v, 1.0, 4, 32);
        auto one_step = [&](dsv4_spec_gate & g, int committed) {   // one step of the loop: skip or draft + observe; returns whether it drafted
            if (g.skip()) return false;
            g.observe(5, committed, 15.0);
            return true;
        };
        CHECK(one_step(bad, 1) && one_step(bad, 1));            // two drafted steps at tau 1 (1 / 119 = 0.0084 < 0.019): the gate closes after min_obs = 2
        CHECK(bad.skip_left() == 4);
        int skipped = 0;
        while (!one_step(bad, 1)) { ++skipped; }
        CHECK(skipped == 4 && bad.n_skipped == 4 && bad.n_probes == 1);       // 4 plain steps, then the probe drafts
        CHECK(one_step(bad, 1));                                              // the probe (2 observations) fails again: the budget doubles
        CHECK(bad.skip_budget() == 8 && bad.skip_left() == 8);
        for (int i = 0; i < 8; ++i) CHECK(!one_step(bad, 1));
        CHECK(one_step(bad, 5) && one_step(bad, 5));                          // the next probe pays (tau 5): speculation stays on, the backoff resets
        CHECK(bad.skip_left() == 0 && bad.skip_budget() == 4);
        CHECK(one_step(bad, 5));
        // a new request starts clean: the back-off (budget 8 here) and an open skip window do not carry over
        for (int i = 0; i < 20 && bad.skip_left() == 0; ++i) CHECK(one_step(bad, 1));   // bad steps until the gate closes again (budget 4)
        CHECK(bad.skip_left() == 4);
        while (!one_step(bad, 1)) {}                                          // the 4 plain steps, then the first probe step
        CHECK(one_step(bad, 1));                                              // the probe fails: the budget doubles
        CHECK(bad.skip_budget() == 8 && bad.skip_left() == 8);
        bad.reset();
        CHECK(bad.skip_left() == 0 && bad.skip_budget() == 4 && bad.ema() < 0);
        CHECK(!bad.skip());
        // a break-even tau (committed / (15 + 104) == 1 / 52 -> 2.29 tokens): 2 tokens loses, 3 wins
        dsv4_spec_gate edge(v, 1.0, 4, 32);
        CHECK(one_step(edge, 3) && one_step(edge, 3) && edge.skip_left() == 0);
        dsv4_spec_gate edge2(v, 1.0, 4, 32);
        CHECK(one_step(edge2, 2) && one_step(edge2, 2) && edge2.skip_left() == 4);
    }
    // greedy acceptance on explicit rows
    const float rows[3][4] = { { 0, 5, 0, 0 }, { 0, 0, 7, 0 }, { 9, 0, 0, 0 } };
    int32_t bonus = -1;
    auto row = [&](int i) { return rows[i]; };
    const int32_t d_ok[2] = { 1, 2 }, d_bad[2] = { 1, 3 };
    CHECK(dsv4_spec_accept_greedy(row, 4, d_ok, 2, &bonus) == 2 && bonus == 0);
    CHECK(dsv4_spec_accept_greedy(row, 4, d_bad, 2, &bonus) == 1 && bonus == 2);
    CHECK(dsv4_spec_accept_greedy(row, 4, d_bad, 2, &bonus, /*accept_all*/ true) == 2);      // the mutation, to show it differs
    CHECK(dsv4_spec_accept_greedy(row, 4, d_ok, 0, &bonus) == 0 && bonus == 1);
    printf("  probs (temperature / top-k / top-p), confidence cut, throughput rule, greedy acceptance: ok\n");
}

// ---- sampling acceptance: statistics on synthetic distributions ------------------------------------------------------------------------------------------------------
static double chi2(const std::vector<double> & count, const std::vector<double> & p, double n) {
    double c = 0;
    int cells = 0;
    double rest_obs = 0, rest_exp = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        const double e = p[i] * n;
        if (e < 5.0) { rest_obs += count[i]; rest_exp += e; continue; }
        c += (count[i] - e) * (count[i] - e) / e;
        cells++;
    }
    if (rest_exp >= 5.0) { c += (rest_obs - rest_exp) * (rest_obs - rest_exp) / rest_exp; cells++; }
    else if (rest_obs >= 20) c += 1e9;          // many draws in cells the distribution makes (almost) impossible: infinite deviation
    (void) cells;
    return c;
}

static std::vector<double> normed(std::vector<double> v) { double s = 0; for (double x : v) s += x; for (auto & x : v) x /= s; return v; }

struct accept_stats { double chi_first = 0; double mean_acc = 0; };

// k drafts. target rows p_0..p_k (prefix independent: the synthetic model), draft rows q_0..q_k-1 (or one-hot when deterministic). The stream's first two tokens must be ~ p_0 x p_1.
static accept_stats run_accept(const std::vector<std::vector<double>> & P, const std::vector<std::vector<double>> & Q, bool deterministic, int k, int n_trials, uint64_t seed,
                               const dsv4_accept_mutation & mut) {
    std::mt19937_64 rng(seed);
    const size_t V = P[0].size();
    std::vector<double> first(V, 0);
    double acc = 0;
    for (int t = 0; t < n_trials; ++t) {
        std::vector<int32_t> d((size_t) k);
        // the proposal: a stochastic drafter reports its row q_i; a deterministic one proposes a token (here drawn from Q, independent of the target) with q = one-hot
        for (int i = 0; i < k; ++i) {
            d[(size_t) i] = dsv4_spec_draw(Q[(size_t) i], std::uniform_real_distribution<double>(0, 1)(rng));
        }
        int32_t next = -1;
        const int n_acc = dsv4_spec_accept_sample(P, deterministic ? nullptr : &Q, d.data(), k, rng, &next, mut);
        acc += n_acc;
        // the output stream: accepted drafts then `next`
        std::vector<int32_t> stream(d.begin(), d.begin() + n_acc);
        stream.push_back(next);
        first[(size_t) stream[0]] += 1;
    }
    accept_stats r;
    r.chi_first = chi2(first, P[0], n_trials);
    r.mean_acc = acc / n_trials;
    return r;
}

static void test_sampling_acceptance() {
    printf("spec_sampling_acceptance_distribution (synthetic p / q, chi-square, fixed seeds)\n");
    const std::vector<std::vector<double>> P = {
        normed({ 5, 3, 1, 0.5, 0.2, 0.2, 0.1, 0 }), normed({ 1, 1, 6, 2, 0.5, 0.5, 0.2, 0.1 }), normed({ 0.3, 4, 4, 0.3, 1, 1, 0.1, 0.3 }), normed({ 2, 2, 2, 2, 1, 1, 1, 1 }) };
    const std::vector<std::vector<double>> Q = {
        normed({ 1, 4, 3, 1, 1, 1, 1, 1 }), normed({ 3, 1, 1, 6, 1, 1, 1, 1 }), normed({ 1, 1, 1, 1, 4, 4, 1, 1 }) };
    const int n = 200000;
    // 7 cells after merging (df 6-7): the 0.9999 quantile of chi-square with 7 df is 26.0; fixed seeds make the outcome deterministic, the bound is the documented gate
    const double GATE = 26.0;
    for (int det = 0; det < 2; ++det) {
        const auto s = run_accept(P, Q, det, 3, n, 11 + det, {});
        printf("  %-34s first-token chi2 %.2f (gate %.1f), mean accepted %.3f\n", det ? "deterministic draft (one-hot q)" : "stochastic draft q", s.chi_first, GATE, s.mean_acc);
        CHECK(s.chi_first < GATE);
    }
    // the SECOND position: run with k = 1 where the draft for row 0 is always accepted or replaced; check the marginal of the token at position 1 given the stream continues: instead
    // test position 0 under k = 1 and k = 2 (the residual path and the bonus path), and that a perfect draft (q == p) accepts everything
    {
        std::vector<std::vector<double>> Q2 = { P[0], P[1], P[2] };
        const auto s = run_accept(P, Q2, false, 3, 20000, 5, {});
        CHECK(s.mean_acc == 3.0);                // q == p: ratio 1, every draft accepted
        CHECK(s.chi_first < GATE);
        printf("  q == p: every draft accepted (mean accepted 3.000), first-token chi2 %.2f\n", s.chi_first);
    }
    // mutations: each wrong rule must FAIL the same bound
    struct Mut { const char * name; dsv4_accept_mutation m; bool det; };
    for (const Mut & mu : { Mut{ "accept every draft", { true, false, false }, false }, Mut{ "no residual (resample from p)", { false, true, false }, false },
                            Mut{ "ratio inverted (q / p)", { false, false, true }, false }, Mut{ "no residual, deterministic draft", { false, true, false }, true } }) {
        const auto s = run_accept(P, Q, mu.det, 3, n, 17, mu.m);
        printf("  MUTATION %-32s first-token chi2 %.1f (must exceed %.1f)\n", mu.name, s.chi_first, GATE);
        CHECK(s.chi_first > GATE);
    }
}

// the second token of the stream, the real test of the residual: after the first token is fixed, what follows must follow p_1. A synthetic two-step model: the target at row 1
// depends on the token at row 0 (p1[t0]). Accept stream[0], then stream[1] (drawn / accepted at row 1) must follow p1[stream[0]].
static void test_sampling_acceptance_second_token() {
    printf("spec_sampling_acceptance_second_token (a target whose second row depends on the first token)\n");
    const size_t V = 6;
    const std::vector<double> p0 = normed({ 4, 3, 2, 1, 1, 0.5 });
    std::vector<std::vector<double>> p1(V);
    for (size_t a = 0; a < V; ++a) {
        std::vector<double> v(V, 0.4);
        v[(a + 1) % V] = 5.0; v[(a + 3) % V] = 2.0;
        p1[a] = normed(v);
    }
    const std::vector<double> q0 = normed({ 1, 3, 1, 3, 1, 1 });
    std::vector<std::vector<double>> q1(V);
    for (size_t a = 0; a < V; ++a) { q1[a] = normed({ 1, 1, 3, 1, 3, 1 }); }
    const int n = 300000;
    const double GATE = 25.7;    // 6 cells per conditional: the 0.9999 quantile of chi-square with 5 df
    for (int mode = 0; mode < 3; ++mode) {                    // 0 correct, 1 no residual, 2 accept-all
        dsv4_accept_mutation mut;
        mut.no_residual = mode == 1;
        mut.accept_all = mode == 2;
        std::mt19937_64 rng(1000 + mode);
        std::vector<double> cnt(V * V, 0.0);
        double n_tot = 0;
        for (int t = 0; t < n; ++t) {
            // the drafter proposes d0 ~ q0, then d1 ~ q1 (its own distribution: it does not see the target)
            const int32_t d0 = dsv4_spec_draw(q0, std::uniform_real_distribution<double>(0, 1)(rng));
            const int32_t d1 = dsv4_spec_draw(q1[(size_t) d0], std::uniform_real_distribution<double>(0, 1)(rng));
            // the verify rows: row 0 = p0; row 1 = p1[token at position 0] where that token is the draft d0 (if accepted); row 2 (bonus) irrelevant here (uniform)
            // The target row 1 is computed from the token the stream holds at position 0, which is d0 whenever row 1 is consulted at all (it is only consulted if d0 was accepted).
            std::vector<std::vector<double>> P = { p0, p1[(size_t) d0], std::vector<double>(V, 1.0 / V) };
            std::vector<std::vector<double>> Q = { q0, q1[(size_t) d0] };
            int32_t d[2] = { d0, d1 };
            int32_t next = -1;
            const int n_acc = dsv4_spec_accept_sample(P, &Q, d, 2, rng, &next, mut);
            std::vector<int32_t> stream(d, d + n_acc);
            stream.push_back(next);
            if (stream.size() >= 2) { cnt[(size_t) stream[0] * V + (size_t) stream[1]] += 1; n_tot += 1; }
            else { /* a rejection at row 0: the stream has one token (the residual draw); its successor would come from the next step */ }
        }
        // under correct speculative sampling, P(stream[0] = a, stream[1] = b) = P(first = a and n_acc >= 1 ...) is not p0 x p1; use the conditional on stream[0] = a AND the stream having
        // two tokens, which is exactly "d0 accepted": the law of stream[1] given (stream[0] = a, d0 accepted) is p1[a] (the second row is processed by the same lossless rule)
        double worst = 0;
        for (size_t a = 0; a < V; ++a) {
            double na = 0;
            std::vector<double> row(V);
            for (size_t b = 0; b < V; ++b) { row[b] = cnt[a * V + b]; na += row[b]; }
            if (na < 500) continue;
            worst = std::max(worst, chi2(row, p1[a], na));
        }
        printf("  %-26s worst conditional chi2 over first tokens: %.2f (gate %.1f)\n", mode == 0 ? "correct rule" : mode == 1 ? "MUTATION no residual" : "MUTATION accept all", worst, GATE);
        if (mode == 0) CHECK(worst < GATE);
        else CHECK(worst > GATE);
    }
}

// ---- end to end on the tiny model: sampled stream vs the main model's distribution ------------------------------------------------------------------------------
static void test_sampling_end_to_end(llama_model * m, const std::string & dir) {
    printf("spec_loop_sampling_end_to_end (tiny model, temperature 1.5, top-k 4)\n");
    const auto prompt = prompt_of(dir, 12);
    const int64_t V = m->output->ne[1];
    dsv4_sampling smp;
    smp.temperature = 1.5f;
    smp.top_k = 4;
    // the target distribution of the token after (prompt + a), from a plain decode
    llama_context * pc = make_ctx(m);
    auto pt = dsv4_spec_target_from_context(pc);
    std::map<int32_t, std::vector<double>> cond;
    auto cond_of = [&](int32_t a) -> const std::vector<double> & {
        auto it = cond.find(a);
        if (it != cond.end()) return it->second;
        llama_memory_clear(llama_get_memory(pc), true);
        std::vector<int32_t> t = prompt;
        t.push_back(a);
        CHECK(pt->decode(t.data(), 0, (int) t.size(), false));
        std::vector<double> p;
        dsv4_spec_probs(pt->logits(0), V, smp, p);
        return cond[a] = p;
    };
    // the drafter proposes the main model's top continuation (so acceptance is mixed): it asks a private plain context for the argmax chain
    llama_context * dc = make_ctx(m);
    auto dt = dsv4_spec_target_from_context(dc);
    auto greedy_chain = [&](const std::vector<int32_t> & hist, int32_t anchor, int k) {
        llama_memory_clear(llama_get_memory(dc), true);
        std::vector<int32_t> t = hist;
        t.push_back(anchor);
        std::vector<int32_t> d;
        CHECK(dt->decode(t.data(), 0, (int) t.size(), false));
        int32_t nx = dsv4_spec_argmax(dt->logits(0), V);
        for (int i = 0; i < k; ++i) {
            d.push_back(nx);
            CHECK(dt->decode(&nx, (int64_t) t.size() + i, 1, false));
            nx = dsv4_spec_argmax(dt->logits(0), V);
        }
        return d;
    };
    const int N = 1800;
    for (int mut = 0; mut < 2; ++mut) {
        std::map<int32_t, std::vector<double>> cnt;
        std::map<int32_t, double> tot;
        llama_context * ctx = make_ctx(m);
        auto tgt = dsv4_spec_target_from_context(ctx);
        for (int t = 0; t < N; ++t) {
            llama_memory_clear(llama_get_memory(ctx), true);
            auto dr = dsv4_drafter_script([&](const std::vector<int32_t> & h, int32_t a, int k) { return greedy_chain(h, a, std::min(k, 2)); });
            dsv4_spec_params sp;
            sp.sampling = smp;
            sp.seed = 9000 + (uint64_t) t;
            sp.k_max = 2;
            sp.test_accept_all = mut == 1;
            dsv4_spec_loop loop(*tgt, dr.get(), sp);
            CHECK(loop.prefill(prompt));
            std::vector<int32_t> out;
            CHECK(loop.step(&out));
            const int32_t a = out[0];
            // the stream's 2nd token: the accepted draft, or the next anchor (the residual / bonus draw)
            const int32_t b = out.size() >= 2 ? out[1] : loop.anchor();
            auto & c = cnt[a];
            if (c.empty()) c.assign((size_t) V, 0.0);
            c[(size_t) b] += 1;
            tot[a] += 1;
        }
        double worst = 0;
        int groups = 0;
        for (auto & kv : cnt) {
            if (tot[kv.first] < 100) continue;
            worst = std::max(worst, chi2(kv.second, cond_of(kv.first), tot[kv.first]));
            groups++;
        }
        printf("  %-22s %d first-token groups, worst chi2 of the 2nd token vs the main model's distribution: %.2f (gate 21.1)\n", mut ? "MUTATION accept all" : "correct acceptance", groups, worst);
        CHECK(groups >= 2);
        if (!mut) CHECK(worst < 21.1); else CHECK(worst > 21.1);
        llama_free(ctx);
    }
    llama_free(pc);
    llama_free(dc);
}

// a drafter wrapper that gives a scripted drafter a fixed confidence logit (the hybrid prices candidates by confidence)
struct fixed_conf_drafter : dsv4_drafter {
    std::unique_ptr<dsv4_drafter> in;
    float logit;
    fixed_conf_drafter(std::unique_ptr<dsv4_drafter> d, float l) : in(std::move(d)), logit(l) {}
    std::vector<int32_t> draft(const std::vector<int32_t> & c, int32_t a, int k, std::vector<float> * conf) override {
        auto d = in->draft(c, a, k, conf);
        if (conf) conf->assign(d.size(), logit);
        return d;
    }
};

// Task 18B: the hybrid DSpark / suffix drafter in the real loop on the tiny model: the output is EXACTLY plain greedy for every mix of sources (the verify rows are in order and the
// main model's argmax decides), and candidates longer than DSpark's block (up to 8 drafts) roll back exactly.
static void test_hybrid_identical(llama_model * m, const std::string & dir) {
    printf("hybrid_loop_greedy_equals_plain_greedy (300 tokens)\n");
    const int N = 300;
    const auto prompt = prompt_of(dir, 20);
    const auto want = plain_greedy(m, prompt, N);
    std::vector<int32_t> truth = prompt;
    truth.insert(truth.end(), want.begin(), want.end());
    const int64_t V = m->output->ne[1];
    dsv4_spec_params sp;
    sp.k_max = 8;
    dsv4_hybrid_cfg cfg;
    cfg.v = { 48.6, 57.9, 67.9, 74.2, 79.6, 87.1 };
    {   // DSpark (the shipped draft graphs) + suffix
        llama_dsv4_draft draft(*m, 24, nullptr, g_threads);
        auto dr = dsv4_drafter_hybrid(dsv4_drafter_dspark(draft), cfg);
        const auto r = run_loop(m, prompt, N, dr.get(), sp);
        CHECK(r.tokens == want);
        report("hybrid: dspark + suffix", r.st);
    }
    {   // suffix only (no DSpark)
        auto dr = dsv4_drafter_hybrid(nullptr, cfg);
        const auto r = run_loop(m, prompt, N, dr.get(), sp);
        CHECK(r.tokens == want);
        report("hybrid: suffix only", r.st);
    }
    {   // an oracle DSpark (the true continuation, high confidence): the longest accepted blocks
        auto script = dsv4_drafter_script([&](const std::vector<int32_t> & hist, int32_t, int k_max) {
            std::vector<int32_t> d;
            const size_t at = hist.size() + 1;
            for (int i = 0; i < std::min(k_max, 5) && at + i < truth.size(); ++i) d.push_back(truth[at + i]);
            return d;
        });
        auto dr = dsv4_drafter_hybrid(std::make_unique<fixed_conf_drafter>(std::move(script), 3.0f), cfg);
        const auto r = run_loop(m, prompt, N, dr.get(), sp);
        CHECK(r.tokens == want);
        report("hybrid: oracle dspark + suffix", r.st);
        CHECK(r.st.tau() > 3.0);
    }
    {   // a hostile DSpark (always wrong, over-confident): the output is still identical
        auto script = dsv4_drafter_script([&](const std::vector<int32_t> & hist, int32_t, int k_max) {
            std::vector<int32_t> d;
            for (int i = 0; i < std::min(k_max, 5); ++i) d.push_back((int32_t) ((hist.size() * 7 + (size_t) i * 13 + 1) % (size_t) V));
            return d;
        });
        auto dr = dsv4_drafter_hybrid(std::make_unique<fixed_conf_drafter>(std::move(script), 4.0f), cfg);
        const auto r = run_loop(m, prompt, N, dr.get(), sp);
        CHECK(r.tokens == want);
        report("hybrid: hostile dspark + suffix", r.st);
    }
    {   // MUTATION of the loop: accept every draft diverges from greedy through the hybrid drafter too
        auto dr = dsv4_drafter_hybrid(std::make_unique<fixed_conf_drafter>(dsv4_drafter_script([&](const std::vector<int32_t> & hist, int32_t, int k_max) {
            std::vector<int32_t> d;
            const size_t at = hist.size() + 1;
            for (int i = 0; i < std::min(k_max, 5) && at + i < truth.size(); ++i) d.push_back(truth[at + i]);
            if (!d.empty()) d[0] = (d[0] + 1) % (int32_t) V;
            return d;
        }), 4.0f), cfg);
        dsv4_spec_params sm = sp;
        sm.test_accept_all = true;
        const auto o = run_loop(m, prompt, N, dr.get(), sm);
        CHECK(o.tokens != want);
        printf("  mutated loop (accept every draft): diverges from greedy, as it must\n");
    }
}

static bool want(const char * name) {
    const char * only = getenv("DSV4_TEST_ONLY");
    return !only || !*only || strstr(name, only) != nullptr;
}

int main() {
    const char * dir = getenv("DSV4_TEST_GGUF");
    if (!dir || !*dir) {
        printf("test-deepseek4-specloop: SKIP (DSV4_TEST_GGUF not set)\n");
        return 0;
    }
    g_threads = std::max(1, (int) std::min(4u, std::thread::hardware_concurrency()));
    llama_backend_init();
    llama_log_set(quiet_log, nullptr);
    setenv("LLAMA_DSV4_ACT_SIM", "none", 1);
    setenv("LLAMA_DSV4_DSPARK_HIDDEN", "1", 1);
    if (want("helpers")) test_helpers();
    if (want("sampling_acceptance")) { test_sampling_acceptance(); test_sampling_acceptance_second_token(); }
    llama_model * m = load(std::string(dir) + "/dsv4-tiny-mtp-f32.gguf");
    CHECK(m->hparams.dsv4_n_mtp == 3);
    if (want("greedy")) test_greedy_identical(m, dir);
    if (want("hybrid")) test_hybrid_identical(m, dir);
    if (want("end_to_end")) test_sampling_end_to_end(m, dir);
    llama_model_free(m);
    llama_backend_free();
    printf("test-deepseek4-specloop: PASS\n");
    return 0;
}
