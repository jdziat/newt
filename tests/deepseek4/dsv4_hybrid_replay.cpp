// Task 18B offline replay: DSpark alone vs suffix alone vs the hybrid policy, on a recorded always-drafting DSpark trace (tests/deepseek4/dsv4_dbg_to_trace.py).
//
// For every recorded step the trace holds the DSpark block (ids + confidence) and, from the reconstructed greedy stream, what the target will say for the next tokens, so ANY linear
// candidate can be scored exactly (accepted = the leading run equal to the stream). Policies are evaluated PAIRED on the same steps with the measured V4 costs (a step costs
// draft + verify(k + 1 rows)); the real dsv4_spec_gate, dsv4_hybrid_* policy and dsv4_suffix_draft run, not copies. What this cannot say: the walk of a policy that accepts more per step
// visits different positions than the logged DSpark walk, so the numbers are a per-step paired estimate, not a re-run; the prompt tokens are not in the trace (the suffix history is the
// generated text only), which UNDER-estimates prompt-copying workloads (agentic / tool JSON / code edits).
//
//   dsv4_hybrid_replay TRACE [--dspark-ms 12.7] [--v 48.6,57.9,67.9,74.2,79.6,87.1] [--cal] [--min-steps N]
#include "llama-dsv4-hybrid-ctrl.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>

struct step { int idx; std::vector<int32_t> d; std::vector<float> p; };
struct request { std::string name; int prompt = 0; std::vector<int32_t> T; std::vector<step> steps; };

static std::vector<request> load(const char * path) {
    std::vector<request> r;
    std::ifstream f(path);
    std::string ln;
    while (std::getline(f, ln)) {
        std::istringstream is(ln);
        std::string tag;
        is >> tag;
        if (tag == "REQ") {
            r.emplace_back();
            is >> r.back().name >> r.back().prompt;
        } else if (tag == "T") {
            int32_t t;
            while (is >> t) r.back().T.push_back(t);
        } else if (tag == "S") {
            step s;
            is >> s.idx;
            std::string x;
            while (is >> x) {
                const size_t c = x.find(':');
                if (c == std::string::npos) { fprintf(stderr, "bad S token '%s'\n", x.c_str()); exit(2); }
                s.d.push_back((int32_t) atoi(x.substr(0, c).c_str()));
                s.p.push_back((float) atof(x.c_str() + c + 1));
            }
            r.back().steps.push_back(s);
        }
    }
    return r;
}

static int nacc_of(const std::vector<int32_t> & cand, const std::vector<int32_t> & T, int idx) {
    int n = 0;
    while (n < (int) cand.size() && idx + 1 + n < (int) T.size() && cand[(size_t) n] == T[(size_t) (idx + 1 + n)]) ++n;
    return n;
}

static std::vector<float> to_logit(const std::vector<float> & p) {
    std::vector<float> c;
    for (float x : p) {
        const double q = std::min(std::max((double) x, 0.005), 0.995);
        c.push_back((float) std::log(q / (1 - q)));
    }
    return c;
}

struct acc {
    double ms = 0;
    uint64_t tok = 0, steps = 0, drafted = 0;
    void add(int committed, double t, int k) { tok += (uint64_t) committed; ms += t; steps++; drafted += (uint64_t) k; }
    double tps() const { return ms > 0 ? 1000.0 * (double) tok / ms : 0; }
    double tau() const { return steps ? (double) tok / (double) steps : 0; }
};

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s TRACE [--dspark-ms X] [--v a,b,..] [--cal]\n", argv[0]); return 2; }
    dsv4_hybrid_cfg cfg;
    cfg.v = { 48.6, 57.9, 67.9, 74.2, 79.6, 87.1 };
    bool cal = false;
    const char * corpus = nullptr;
    int min_steps = 8;
    double suffix_ms = 0.3;
    uint64_t seed = 18;
    for (int i = 2; i < argc; ++i) {
        if (!strcmp(argv[i], "--dspark-ms") && i + 1 < argc) cfg.dspark_ms = atof(argv[++i]);
        else if (!strcmp(argv[i], "--suffix-ms") && i + 1 < argc) suffix_ms = atof(argv[++i]);
        else if (!strcmp(argv[i], "--min-steps") && i + 1 < argc) min_steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cal")) cal = true;
        else if (!strcmp(argv[i], "--kmax") && i + 1 < argc) cfg.k_suffix_max = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--margin") && i + 1 < argc) cfg.margin = atof(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = (uint64_t) atoll(argv[++i]);
        else if (!strcmp(argv[i], "--disc") && i + 1 < argc) cfg.mismatch_disc = atof(argv[++i]);
        else if (!strcmp(argv[i], "--corpus") && i + 1 < argc) corpus = argv[++i];
        else if (!strcmp(argv[i], "--v") && i + 1 < argc) {
            cfg.v.clear();
            std::istringstream is(argv[++i]);
            std::string x;
            while (std::getline(is, x, ',')) cfg.v.push_back(atof(x.c_str()));
        }
    }
    cfg.suffix_ms = suffix_ms;
    const double dms = cfg.dspark_ms;
    std::vector<double> vx;
    for (int n = 1; n <= 16; ++n) vx.push_back(dsv4_hybrid_verify_ms(cfg.v, n));
    const double V1 = vx[0];
    const int K = cfg.k_suffix_max;                     // longest candidate: steps whose truth is shorter than K are dropped for every policy
    auto reqs = load(argv[1]);

    // policy names, in print order
    const std::vector<std::string> pol = { "plain", "dspark k=5 fixed", "dspark k=2", "dspark k=3", "dspark k=4", "dspark adaptive+gate", "adaptive kmax=2", "adaptive kmax=3", "adaptive kmax=4", "suffix only", "hybrid (no merge)", "hybrid" };
    std::map<std::string, std::map<std::string, acc>> by_class;    // class -> policy -> acc
    std::map<std::string, std::map<std::string, uint64_t>> mix;    // class -> source -> steps (hybrid)
    std::map<std::string, std::vector<std::pair<uint64_t, uint64_t>>> calib;   // cell -> (n, accepted) of the ungated suffix candidates
    std::vector<std::pair<uint64_t, uint64_t>> cal_cell(dsv4_suffix_draft::kCells, { 0, 0 });
    std::map<std::string, std::map<int, uint64_t>> hit;            // class -> match-length bucket -> n steps with a suffix candidate
    std::map<std::string, std::pair<uint64_t, uint64_t>> sfx_tok;  // class -> (suffix tokens proposed on steps with a candidate, accepted), ungated
    std::map<std::string, uint64_t> n_steps_cls, n_cand_cls, n_sfx_better, n_ds_better;
    struct drate { uint64_t n[5] = {}, ok[5] = {}; };
    std::map<std::string, drate> dr;                               // class -> DSpark conditional per-position acceptance (real trace)
    uint64_t qa_n = 0, qa_ok = 0;                                  // P(DSpark token right | its prefix right, the suffix prefix and token right)

    for (const auto & rq : reqs) {
        if ((int) rq.steps.size() < min_steps) continue;
        const std::string cls = rq.name.substr(0, rq.name.find('.'));
        const std::string cl2 = cls.rfind("code", 0) == 0 ? "code" : cls.rfind("prose", 0) == 0 ? "prose" : cls.rfind("chat", 0) == 0 ? "chat" : "long";
        // the policies that carry state
        dsv4_spec_gate gate_ds(vx, 1.0, 16, 256);
        dsv4_spec_gate gate_km[3] = { dsv4_spec_gate(vx, 1.0, 16, 256), dsv4_spec_gate(vx, 1.0, 16, 256), dsv4_spec_gate(vx, 1.0, 16, 256) };
        dsv4_hybrid_cfg c1 = cfg, c2 = cfg;
        c2.merge = false;
        dsv4_hybrid_ctrl h_full(c1), h_nomerge(c2);
        dsv4_hybrid_cfg cs = cfg;
        dsv4_hybrid_ctrl h_sfx(cs);                   // suffix only: DSpark never runs
        dsv4_suffix_draft raw;                        // ungated suffix drafter for the statistics
        size_t pushed_full = 0, pushed_nm = 0, pushed_s = 0, pushed_raw = 0;
        auto sync = [&](dsv4_hybrid_ctrl & h, size_t & pushed, int idx) {
            while ((int) pushed <= idx) h.push(rq.T[pushed++]);
        };
        for (const auto & st : rq.steps) {
            if (st.idx + 1 + K > (int) rq.T.size() || st.d.size() < 5 || st.p.size() < 5) continue;
            const auto & T = rq.T;
            const std::vector<float> conf = to_logit(st.p);
            const std::vector<int32_t> d5(st.d.begin(), st.d.begin() + 5);
            const std::vector<float> c5(conf.begin(), conf.begin() + 5);
            auto add = [&](const std::string & p, int committed, double t, int k) {
                by_class[cl2][p].add(committed, t, k);
                by_class["ALL"][p].add(committed, t, k);
            };
            n_steps_cls[cl2]++;
            n_steps_cls["ALL"]++;
            const int na5 = nacc_of(d5, T, st.idx);
            for (int i = 0; i < 5; ++i) {
                if (i <= na5) { dr[cl2].n[i]++; dr["ALL"].n[i]++; if (i < na5) { dr[cl2].ok[i]++; dr["ALL"].ok[i]++; } }
            }
            add("plain", 1, V1, 0);
            add("dspark k=5 fixed", 1 + na5, dms + vx[5], 5);
            for (int k = 2; k <= 4; ++k) {
                const int na = std::min(na5, k);
                add("dspark k=" + std::to_string(k), 1 + na, dms + vx[(size_t) k], k);
            }
            // dspark adaptive (confidence / cost cut) + gate
            if (gate_ds.skip()) {
                add("dspark adaptive+gate", 1, V1, 0);
            } else {
                std::vector<double> p5;
                for (float x : st.p) p5.push_back(std::min(std::max((double) x, 0.005), 0.995));
                p5.resize(5);
                const int k = dsv4_hybrid_best_len(p5, cfg.v, 0.0, nullptr);
                const int na = std::min(na5, k);
                add("dspark adaptive+gate", 1 + na, dms + vx[(size_t) k], k);
                gate_ds.observe(k, 1 + na, dms);
            }
            for (int km = 2; km <= 4; ++km) {                  // the confidence / cost rule with the block capped at km drafts, own gate
                const std::string nm = "adaptive kmax=" + std::to_string(km);
                if (gate_km[km - 2].skip()) { add(nm, 1, V1, 0); continue; }
                std::vector<double> pk;
                for (int i = 0; i < km; ++i) pk.push_back(std::min(std::max((double) st.p[(size_t) i], 0.005), 0.995));
                const int k = dsv4_hybrid_best_len(pk, cfg.v, 0.0, nullptr);
                const int na = std::min(na5, k);
                add(nm, 1 + na, dms + vx[(size_t) k], k);
                gate_km[km - 2].observe(k, 1 + na, dms);
            }
            // suffix only
            {
                sync(h_sfx, pushed_s, st.idx);
                auto pl = h_sfx.begin_step(K);
                // DSpark never runs in this policy
                dsv4_hybrid_ctrl::plan p2 = pl;
                p2.run_dspark = false;
                const auto ch = h_sfx.finish_step(p2, {}, {}, 0.0);
                const int k = (int) ch.tok.size();
                const int na = nacc_of(ch.tok, T, st.idx);
                add("suffix only", 1 + na, suffix_ms + vx[(size_t) k], k);
                h_sfx.end_step(1 + na, T.data() + st.idx + 1, na + 1);
            }
            // hybrids
            for (int variant = 0; variant < 2; ++variant) {
                dsv4_hybrid_ctrl & h = variant == 0 ? h_nomerge : h_full;
                size_t & pushed = variant == 0 ? pushed_nm : pushed_full;
                sync(h, pushed, st.idx);
                auto pl = h.begin_step(K);
                std::vector<int32_t> d;
                std::vector<float> cf;
                if (pl.run_dspark) { d = d5; cf = c5; }
                const auto ch = h.finish_step(pl, d, cf, dms);
                const int k = (int) ch.tok.size();
                const int na = nacc_of(ch.tok, T, st.idx);
                const double t = (pl.run_dspark ? dms : 0.0) + suffix_ms + vx[(size_t) k];
                add(variant == 0 ? "hybrid (no merge)" : "hybrid", 1 + na, t, k);
                h.end_step(1 + na, T.data() + st.idx + 1, na + 1);
                if (variant == 1) {
                    const char * sn = ch.src == dsv4_hybrid_src::suffix ? "suffix" : ch.src == dsv4_hybrid_src::dspark ? "dspark" : ch.src == dsv4_hybrid_src::merged ? "merged" : "none";
                    mix[cl2][std::string(sn) + (pl.run_dspark ? "" : "(dspark skipped)")]++;
                    mix["ALL"][std::string(sn) + (pl.run_dspark ? "" : "(dspark skipped)")]++;
                }
            }
            // statistics of the raw (ungated, uncalibrated-by-gate) suffix drafter
            {
                while ((int) pushed_raw <= st.idx) raw.push(T[pushed_raw++]);
                const auto c = raw.draft(K);
                if (!c.empty()) {
                    n_cand_cls[cl2]++;
                    n_cand_cls["ALL"]++;
                    const int lb = c.match_len < 3 ? 0 : c.match_len < 5 ? 1 : c.match_len < 9 ? 2 : c.match_len < 16 ? 3 : c.match_len < 32 ? 4 : 5;
                    hit[cl2][lb]++;
                    hit["ALL"][lb]++;
                    const int na = nacc_of(c.tok, T, st.idx);
                    sfx_tok[cl2].first += c.tok.size();
                    sfx_tok[cl2].second += (uint64_t) na;
                    sfx_tok["ALL"].first += c.tok.size();
                    sfx_tok["ALL"].second += (uint64_t) na;
                    for (size_t i = 0; i < c.tok.size() && (int) i <= na; ++i) {
                        cal_cell[c.cls[i]].first++;
                        if ((int) i < na) cal_cell[c.cls[i]].second++;
                    }
                    for (int i = 0; i < 5 && i < na; ++i) {          // positions where the suffix prefix is right through i
                        if (i <= na5) { qa_n++; qa_ok += (uint64_t) (i < na5); }
                    }
                    raw.observe(c, na, (int) c.tok.size());
                }
            }
        }
    }

    printf("replay: %zu requests, dspark draft %.1f ms, suffix %.2f ms, verify ms (1..%zu rows) =", reqs.size(), dms, suffix_ms, cfg.v.size());
    for (double x : cfg.v) printf(" %.1f", x);
    printf("\n");
    for (const std::string cl : { "code", "prose", "chat", "long", "ALL" }) {
        if (!by_class.count(cl)) continue;
        printf("\n== %s (%llu steps, %llu with a suffix candidate = %.0f%%) ==\n", cl.c_str(), (unsigned long long) n_steps_cls[cl], (unsigned long long) n_cand_cls[cl],
               100.0 * (double) n_cand_cls[cl] / (double) std::max<uint64_t>(n_steps_cls[cl], 1));
        printf("  %-24s %8s %8s %8s\n", "policy", "tau", "t/s", "vs plain");
        const double base = by_class[cl]["plain"].tps();
        for (const auto & p : pol) {
            const auto & a = by_class[cl][p];
            printf("  %-24s %8.2f %8.1f %7.2fx\n", p.c_str(), a.tau(), a.tps(), a.tps() / base);
        }
        if (sfx_tok[cl].first) printf("  raw suffix: %.1f%% of proposed tokens accepted (prefix-wise), match-length buckets (<3,3-4,5-8,9-15,16-31,32+) steps: %llu %llu %llu %llu %llu %llu\n",
                                      100.0 * (double) sfx_tok[cl].second / (double) sfx_tok[cl].first, (unsigned long long) hit[cl][0], (unsigned long long) hit[cl][1], (unsigned long long) hit[cl][2],
                                      (unsigned long long) hit[cl][3], (unsigned long long) hit[cl][4], (unsigned long long) hit[cl][5]);
        printf("  hybrid sources:");
        for (const auto & kv : mix[cl]) printf(" %s=%llu", kv.first.c_str(), (unsigned long long) kv.second);
        printf("\n");
    }
    if (cal) {
        printf("\ncalibration cells (len bucket, pos class, unanimous): n, accepted-given-prefix\n");
        for (int c = 0; c < dsv4_suffix_draft::kCells; ++c) {
            if (cal_cell[(size_t) c].first)
                printf("  cell %2d (lb %d pc %d u %d): n=%llu rate=%.3f  (prior %.2f)\n", c, c / 8, (c / 2) % 4, c % 2, (unsigned long long) cal_cell[(size_t) c].first,
                       (double) cal_cell[(size_t) c].second / (double) cal_cell[(size_t) c].first, dsv4_suffix_draft::prior(c));
        }
    }
    if (!corpus) return 0;

    // ---- corpus mode: real TEXT (prompt + held-out continuation) walked by each policy, DSpark SYNTHESISED from the measured per-position acceptance of the real trace ----
    // The synthetic DSpark proposes the true token at position i with the conditional rate r_i of the workload class measured above (q_agree when the suffix is also right there,
    // measured on the real trace: the two sources are positively correlated, which is what limits what a merge can add), garbage after its first miss, and a confidence that is informative
    // (right tokens carry +0.12, wrong ones -0.12 around r_i, plus noise). Suffix drafter, policy, gates and costs are the production code. Numbers are ESTIMATES for proxy text.
    const double q_agree = qa_n ? (double) qa_ok / (double) qa_n : 0.9;
    printf("\n\n##### corpus mode (stand-in tokenizer, human text; DSpark synthesised; q_agree = %.2f from %llu real positions) #####\n", q_agree, (unsigned long long) qa_n);
    auto rates_of = [&](const std::string & cl) {
        std::vector<double> r(5, 0.6);
        const drate & d = dr.count(cl) && dr[cl].n[0] > 20 ? dr[cl] : dr["ALL"];
        for (int i = 0; i < 5; ++i) r[(size_t) i] = d.n[i] ? (double) d.ok[i] / (double) d.n[i] : 0.5;
        return r;
    };
    std::vector<request> cr;
    {
        std::ifstream f(corpus);
        std::string ln;
        while (std::getline(f, ln)) {
            std::istringstream is(ln);
            std::string tag;
            is >> tag;
            if (tag == "CORP") { cr.emplace_back(); is >> cr.back().name >> cr.back().prompt; }
            else if (tag == "T") { int32_t t; while (is >> t) cr.back().T.push_back(t); }
        }
    }
    std::vector<std::pair<uint64_t, uint64_t>> corp_cell(dsv4_suffix_draft::kCells, { 0, 0 });
    std::map<std::string, std::map<std::string, acc>> cc;
    std::map<std::string, std::map<std::string, uint64_t>> cmix;
    std::map<std::string, uint64_t> csteps, ccand;
    std::mt19937_64 rng(seed);
    auto u01 = [&]() { return (double) (rng() >> 11) / 9007199254740992.0; };
    for (const auto & rq : cr) {
        if (rq.prompt < 0 || rq.prompt > (int) rq.T.size()) { fprintf(stderr, "%s: prompt length outside the stream, skipped\n", rq.name.c_str()); continue; }
        const std::string cls = rq.name.substr(0, rq.name.find('.'));
        const std::string dcl = cls == "code" || cls == "codenoctx" || cls == "edit" || cls == "json" || cls == "jsontool" ? "code" : cls == "prose" ? "prose" : "chat";
        const std::vector<double> r = rates_of(dcl);
        for (int policy = 0; policy < 4; ++policy) {        // 0 plain, 1 dspark adaptive+gate, 2 suffix only, 3 hybrid
            dsv4_spec_gate gate_ds(vx, 1.0, 16, 256);
            dsv4_hybrid_ctrl h(cfg);
            dsv4_suffix_draft raw;
            std::vector<int32_t> hist(rq.T.begin(), rq.T.begin() + rq.prompt);
            if (policy >= 2) h.set_history(hist);
            size_t pushed = (size_t) rq.prompt;
            int idx = rq.prompt;                                          // the anchor = the first generated token
            const char * nm[] = { "plain", "dspark adaptive+gate", "suffix only", "hybrid" };
            if (policy == 3) {                                            // a raw copy for the statistics (same history as h)
                raw.set_history(hist);
            }
            size_t rawpushed = (size_t) rq.prompt;
            dsv4_suffix_draft raw1;
            if (policy == 1) raw1.set_history(hist);
            size_t rawpushed1 = (size_t) rq.prompt;
            while (idx + 1 + K <= (int) rq.T.size()) {
                const auto & T = rq.T;
                auto synth = [&](const dsv4_suffix_cand & sc, std::vector<int32_t> & d, std::vector<float> & cf) {
                    bool ok = true;
                    d.clear();
                    cf.clear();
                    for (int i = 0; i < 5; ++i) {
                        const int32_t truth = T[(size_t) (idx + 1 + i)];
                        double pr = r[(size_t) i];
                        const bool sfx_right = (size_t) i < sc.tok.size() && sc.tok[(size_t) i] == truth;
                        if (sfx_right) {
                            bool pre = true;
                            for (int j = 0; j < i && pre; ++j) pre = (size_t) j < sc.tok.size() && sc.tok[(size_t) j] == T[(size_t) (idx + 1 + j)];
                            if (pre) pr = std::max(pr, q_agree);
                        }
                        const bool right = ok && u01() < pr;
                        ok = right;
                        d.push_back(right ? truth : (int32_t) (200000 + (rng() % 1000)));
                        double p = pr + (right ? 0.12 : -0.12) + 0.1 * (u01() - 0.5);
                        p = std::min(std::max(p, 0.02), 0.98);
                        cf.push_back((float) std::log(p / (1 - p)));
                    }
                };
                auto add = [&](int committed, double t, int k) {
                    cc[cls][nm[policy]].add(committed, t, k);
                    cc["ALL"][nm[policy]].add(committed, t, k);
                };
                while (policy >= 2 && (int) pushed <= idx) h.push(T[pushed++]);
                if (policy == 0) {
                    add(1, V1, 0);
                    idx += 1;
                } else if (policy == 1) {
                    if (gate_ds.skip()) { add(1, V1, 0); idx += 1; continue; }
                    std::vector<int32_t> d;
                    std::vector<float> cf;
                    while ((int) rawpushed1 <= idx) raw1.push(T[rawpushed1++]);
                    synth(raw1.draft(K), d, cf);                      // the text's suffix predictability correlates the synthetic DSpark's hits, whatever policy runs
                    std::vector<double> p5;
                    for (float x : cf) p5.push_back(1.0 / (1.0 + std::exp(-(double) x)));
                    const int k = dsv4_hybrid_best_len(p5, cfg.v, 0.0, nullptr);
                    const int na = std::min(nacc_of(d, T, idx), k);
                    add(1 + na, dms + vx[(size_t) k], k);
                    gate_ds.observe(k, 1 + na, dms);
                    idx += 1 + na;
                } else {
                    auto pl = h.begin_step(K);
                    std::vector<int32_t> d;
                    std::vector<float> cf;
                    if (policy == 2) pl.run_dspark = false;
                    else if (pl.run_dspark) {
                        while ((int) rawpushed <= idx) raw.push(T[rawpushed++]);
                        synth(raw.draft(K), d, cf);               // the text's predictability, independent of what the gates let the policy see
                    }
                    const auto ch = h.finish_step(pl, d, cf, dms);
                    const int k = (int) ch.tok.size();
                    const int na = nacc_of(ch.tok, T, idx);
                    add(1 + na, (pl.run_dspark ? dms : 0.0) + suffix_ms + vx[(size_t) k], k);
                    h.end_step(1 + na, T.data() + idx + 1, na + 1);
                    if (policy == 3) {
                        const char * sn = ch.src == dsv4_hybrid_src::suffix ? "suffix" : ch.src == dsv4_hybrid_src::dspark ? "dspark" : ch.src == dsv4_hybrid_src::merged ? "merged" : "none";
                        cmix[cls][std::string(sn) + (pl.run_dspark ? "" : "(dspark skipped)")]++;
                        cmix["ALL"][std::string(sn) + (pl.run_dspark ? "" : "(dspark skipped)")]++;
                        csteps[cls]++;
                        csteps["ALL"]++;
                        while ((int) rawpushed <= idx) raw.push(T[rawpushed++]);
                        const auto rc = raw.draft(K);
                        if (!rc.empty()) {
                            ccand[cls]++;
                            ccand["ALL"]++;
                            const int rna = nacc_of(rc.tok, T, idx);
                            for (size_t i = 0; i < rc.tok.size() && (int) i <= rna; ++i) {
                                corp_cell[rc.cls[i]].first++;
                                if ((int) i < rna) corp_cell[rc.cls[i]].second++;
                            }
                            raw.observe(rc, rna, (int) rc.tok.size());
                        }
                    }
                    idx += 1 + na;
                }
            }
        }
    }
    const char * order[] = { "code", "codenoctx", "edit", "prose", "report", "json", "jsontool", "ALL" };
    for (const char * cl : order) {
        if (!cc.count(cl)) continue;
        printf("\n== %s ==  (hybrid steps with a suffix candidate: %.0f%%)\n  %-24s %8s %8s %8s\n", cl, 100.0 * (double) ccand[cl] / (double) std::max<uint64_t>(csteps[cl], 1), "policy", "tau", "t/s", "vs plain");
        const double base = cc[cl]["plain"].tps();
        for (const char * p : { "plain", "dspark adaptive+gate", "suffix only", "hybrid" }) {
            const auto & a = cc[cl][p];
            printf("  %-24s %8.2f %8.1f %7.2fx\n", p, a.tau(), a.tps(), a.tps() / base);
        }
        printf("  hybrid sources:");
        for (const auto & kv : cmix[cl]) printf(" %s=%llu", kv.first.c_str(), (unsigned long long) kv.second);
        printf("\n");
    }
    if (cal) {
        printf("\ncorpus calibration cells (ungated suffix candidates, human text): n, accepted-given-prefix\n");
        for (int c = 0; c < dsv4_suffix_draft::kCells; ++c) {
            if (corp_cell[(size_t) c].first)
                printf("  cell %2d (lb %d pc %d u %d): n=%llu rate=%.3f\n", c, c / 8, (c / 2) % 4, c % 2, (unsigned long long) corp_cell[(size_t) c].first, (double) corp_cell[(size_t) c].second / (double) corp_cell[(size_t) c].first);
        }
    }
    return 0;
}
