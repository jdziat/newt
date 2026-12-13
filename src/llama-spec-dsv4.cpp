#include "llama-spec-dsv4.h"

#include "llama-dsv4-hybrid-ctrl.h"
#include "llama-model.h"
#include "llama-memory.h"
#include "llama-memory-dsv4.h"
#include "llama-memory-dsv4-draft.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>

// ---- pure functions ----------------------------------------------------------------------------------------------------------------------------------------

int32_t dsv4_spec_argmax(const float * logits, int64_t n_vocab) {
    int64_t best = 0;
    for (int64_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    return (int32_t) best;
}

void dsv4_spec_probs(const float * logits, int64_t n_vocab, const dsv4_sampling & s, std::vector<double> & p) {
    p.assign((size_t) n_vocab, 0.0);
    if (s.temperature <= 0.0f) {
        p[(size_t) dsv4_spec_argmax(logits, n_vocab)] = 1.0;
        return;
    }
    const double inv_t = 1.0 / (double) s.temperature;
    double mx = -INFINITY;
    for (int64_t i = 0; i < n_vocab; ++i) {
        mx = std::max(mx, (double) logits[i]);
    }
    double sum = 0;
    for (int64_t i = 0; i < n_vocab; ++i) {
        p[(size_t) i] = std::exp(((double) logits[i] - mx) * inv_t);
        sum += p[(size_t) i];
    }
    for (auto & v : p) {
        v /= sum;
    }
    const bool use_k = s.top_k > 0 && s.top_k < n_vocab, use_p = s.top_p > 0.0f && s.top_p < 1.0f;
    if (!use_k && !use_p) {
        return;
    }
    std::vector<int32_t> idx((size_t) n_vocab);
    std::iota(idx.begin(), idx.end(), 0);
    // descending probability, ties to the lower index (the same order as the argmax)
    std::stable_sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) { return p[(size_t) a] > p[(size_t) b]; });
    size_t keep = (size_t) n_vocab;
    if (use_k) {
        keep = std::min<size_t>(keep, (size_t) s.top_k);
    }
    if (use_p) {
        double c = 0;
        size_t n = 0;
        while (n < keep) {
            c += p[(size_t) idx[n++]];
            if (c >= (double) s.top_p) {
                break;
            }
        }
        keep = n;
    }
    double kept = 0;
    for (size_t i = 0; i < keep; ++i) {
        kept += p[(size_t) idx[i]];
    }
    std::vector<double> out((size_t) n_vocab, 0.0);
    for (size_t i = 0; i < keep; ++i) {
        out[(size_t) idx[i]] = p[(size_t) idx[i]] / kept;
    }
    p.swap(out);
}

int32_t dsv4_spec_draw(const std::vector<double> & p, double u) {
    double c = 0;
    int32_t last = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        if (p[i] > 0.0) {
            last = (int32_t) i;
            c += p[i];
            if (u < c) {
                return (int32_t) i;
            }
        }
    }
    return last;    // rounding: the last non-zero entry
}

int dsv4_spec_accept_greedy(const std::function<const float *(int)> & row, int64_t n_vocab, const int32_t * draft, int k, int32_t * bonus, bool accept_all) {
    int n_acc = 0;
    while (n_acc < k && (accept_all || dsv4_spec_argmax(row(n_acc), n_vocab) == draft[n_acc])) {
        ++n_acc;
    }
    *bonus = dsv4_spec_argmax(row(n_acc), n_vocab);
    return n_acc;
}

int dsv4_spec_accept_sample(const std::vector<std::vector<double>> & p_rows, const std::vector<std::vector<double>> * q_rows, const int32_t * draft, int k,
                            std::mt19937_64 & rng, int32_t * next, const dsv4_accept_mutation & mut) {
    std::uniform_real_distribution<double> U(0.0, 1.0);
    for (int i = 0; i < k; ++i) {
        const std::vector<double> & p = p_rows[(size_t) i];
        const size_t d = (size_t) draft[i];
        const double pd = p[d];
        const double qd = q_rows ? (*q_rows)[(size_t) i][d] : 1.0;
        double acc;
        if (mut.ratio_inverted) {
            acc = pd > 0 ? std::min(1.0, qd / pd) : 1.0;
        } else {
            acc = qd > 0 ? std::min(1.0, pd / qd) : (pd > 0 ? 1.0 : 0.0);
        }
        if (mut.accept_all || U(rng) < acc) {
            continue;
        }
        // rejection: draw from normalize(max(p - q, 0)); the step ends here
        std::vector<double> r(p.size());
        double sum = 0;
        for (size_t j = 0; j < p.size(); ++j) {
            const double qj = q_rows ? (*q_rows)[(size_t) i][j] : (j == d ? 1.0 : 0.0);
            r[j] = std::max(p[j] - qj, 0.0);
            sum += r[j];
        }
        if (mut.no_residual || sum <= 0.0) {
            *next = dsv4_spec_draw(p, U(rng));
        } else {
            for (auto & v : r) {
                v /= sum;
            }
            *next = dsv4_spec_draw(r, U(rng));
        }
        return i;
    }
    *next = dsv4_spec_draw(p_rows[(size_t) k], U(rng));
    return k;
}

static double sigmoid_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }

int dsv4_spec_conf_cut(const float * conf, int k, float threshold) {
    if (threshold <= 0.0f) {
        return k;
    }
    for (int i = 0; i < k; ++i) {
        if (sigmoid_d(conf[i]) < (double) threshold) {
            return i;
        }
    }
    return k;
}

int dsv4_spec_pick_len(const float * conf, int k_max, const std::vector<double> & v) {
    int best = 0;
    double best_rate = -1;
    double surv = 1.0, sum = 0.0;
    for (int k = 0; k <= k_max; ++k) {
        if (k > 0) {
            surv *= sigmoid_d(conf[k - 1]);
            sum += surv;
        }
        if ((size_t) k + 1 > v.size() || v[(size_t) k] <= 0) {
            break;
        }
        const double rate = (1.0 + sum) / v[(size_t) k];
        if (rate > best_rate * (1.0 + 1e-12)) {     // ties keep the shorter block
            best_rate = rate;
            best = k;
        }
    }
    return best;
}

dsv4_spec_gate::dsv4_spec_gate(std::vector<double> v, double thr, int skip_steps, int max_skip, double alpha, int min_obs)
    : v_(std::move(v)), thr_(thr), alpha_(alpha), base_skip_(std::max(skip_steps, 1)), max_skip_(std::max(max_skip, skip_steps)), min_obs_(std::max(min_obs, 1)), budget_(base_skip_) {}

bool dsv4_spec_gate::skip() {
    if (skip_left_ > 0) {
        --skip_left_;
        ++n_skipped;
        if (skip_left_ == 0) {
            probing_ = true;           // the next drafted steps are the probe
            ++n_probes;
        }
        return true;
    }
    return false;
}

void dsv4_spec_gate::observe(int k, int committed, double draft_ms) {
    if (v_.empty() || k < 0 || (size_t) k >= v_.size() || committed < 1) {
        return;
    }
    const double rate = committed / (draft_ms + v_[(size_t) k]);
    ema_ = ema_ < 0 ? rate : (1.0 - alpha_) * ema_ + alpha_ * rate;
    if (++n_obs_ < min_obs_) {
        return;
    }
    const double plain = 1.0 / v_[0];
    if (ema_ < thr_ * plain) {
        if (probing_) {
            budget_ = std::min(budget_ * 2, max_skip_);     // the probe failed: wait longer
        }
        probing_ = false;
        skip_left_ = budget_;
        ema_ = -1.0;
        n_obs_ = 0;
    } else if (probing_) {
        probing_ = false;                                    // the probe paid: speculation is back, the backoff resets
        budget_ = base_skip_;
    }
}

void dsv4_spec_gate::reset() {
    // a new request is new text: the back-off of the previous one must not carry over (a chat answer that closed the gate for 256 steps made the next prose request skip all of its
    // 200 tokens: 1.0x plain instead of 1.2-1.5x on the first final measurement of Task 16E)
    ema_ = -1.0;
    n_obs_ = 0;
    probing_ = false;
    skip_left_ = 0;
    budget_ = base_skip_;
}

// ---- target on a llama_context -------------------------------------------------------------------------------------------------------------------------

namespace {

struct ctx_target : dsv4_spec_target {
    llama_context * ctx;
    int64_t V;
    bool last_all = true;       // the last decode made every row an output
    int  last_n = 0;
    explicit ctx_target(llama_context * c) : ctx(c), V(llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(c)))) {}
    int64_t n_vocab() const override { return V; }
    int64_t n_ctx() const override { return llama_n_ctx(ctx); }
    int n_ubatch() const override { return (int) llama_n_ubatch(ctx); }
    int rollback_max() const override {
        auto * m = dynamic_cast<llama_memory_dsv4 *>(llama_get_memory(ctx));
        return m ? (int) m->rollback() : 0;
    }
    bool decode(const int32_t * tok, int64_t pos0, int n, bool all_logits) override {
        std::vector<llama_token> t(tok, tok + n);
        std::vector<llama_pos> pos((size_t) n);
        std::vector<int32_t> n_seq((size_t) n, 1);
        std::vector<llama_seq_id> seq((size_t) n, 0);
        std::vector<llama_seq_id *> seq_ptr((size_t) n);
        std::vector<int8_t> lg((size_t) n, all_logits ? 1 : 0);
        lg[(size_t) n - 1] = 1;
        for (int i = 0; i < n; ++i) {
            pos[(size_t) i] = (llama_pos) (pos0 + i);
            seq_ptr[(size_t) i] = &seq[(size_t) i];
        }
        llama_batch b = { n, t.data(), nullptr, pos.data(), n_seq.data(), seq_ptr.data(), lg.data() };
        last_all = all_logits;
        last_n = n;
        return llama_decode(ctx, b) == 0;
    }
    // llama_get_logits_ith counts BATCH rows (the output rows are the whole batch, or only its last row)
    const float * logits(int row) override { return llama_get_logits_ith(ctx, last_all ? row : last_n - 1); }
    bool hidden_rows(int n, std::vector<float> & out) override {
        out.clear();
        for (int i = 0; i < n; ++i) {
            const float * h = llama_get_embeddings_raw_ith(ctx, i);
            if (!h) {
                return false;
            }
            const int64_t w = (int64_t) llama_get_model(ctx)->hparams.dsv4_dspark_n_target * llama_get_model(ctx)->hparams.n_embd;
            out.insert(out.end(), h, h + w);
        }
        return true;
    }
    bool seq_rm(int64_t p0) override { return llama_memory_seq_rm(llama_get_memory(ctx), 0, (llama_pos) p0, -1); }
    bool healthy() const override {
        auto * m = dynamic_cast<llama_memory_dsv4 *>(llama_get_memory(ctx));
        return !m || !m->poisoned();
    }
};

struct dspark_drafter : dsv4_drafter {
    llama_dsv4_draft & d;
    explicit dspark_drafter(llama_dsv4_draft & dd) : d(dd) {}
    bool needs_hidden() const override { return true; }
    void reset() override { d.clear(); }
    std::vector<int32_t> draft(const std::vector<int32_t> & committed, int32_t anchor, int k_max, std::vector<float> * conf) override {
        std::vector<int32_t> ids;
        if (d.n_tokens() != (int64_t) committed.size() || k_max <= 0 || !d.draft(anchor, ids, conf)) {
            if (conf) conf->clear();
            return {};
        }
        if ((int) ids.size() > k_max) {
            ids.resize((size_t) k_max);
        }
        return ids;
    }
    void on_commit(const float * rows, int64_t pos0, int64_t n) override { d.extend(rows, pos0, n); }
    bool seq_rm(int64_t p0) override { return d.seq_rm(p0); }
};

struct ngram_drafter : dsv4_drafter {
    dsv4_ngram_draft ng;
    ngram_drafter(int a, int b) : ng(a, b) {}
    std::vector<int32_t> draft(const std::vector<int32_t> & committed, int32_t anchor, int k_max, std::vector<float> * conf) override {
        if (conf) conf->clear();
        std::vector<int32_t> h = committed;
        h.push_back(anchor);
        ng.set_history(h);
        return k_max > 0 ? ng.draft(k_max) : std::vector<int32_t>();
    }
};

struct script_drafter : dsv4_drafter {
    std::function<std::vector<int32_t>(const std::vector<int32_t> &, int32_t, int)> fn;
    explicit script_drafter(decltype(fn) f) : fn(std::move(f)) {}
    std::vector<int32_t> draft(const std::vector<int32_t> & committed, int32_t anchor, int k_max, std::vector<float> * conf) override {
        if (conf) conf->clear();
        std::vector<int32_t> d = fn(committed, anchor, k_max);
        if ((int) d.size() > k_max) d.resize((size_t) std::max(k_max, 0));
        return d;
    }
};

int64_t now_us();

// Task 18B: the hybrid drafter (see llama-dsv4-hybrid-ctrl.h). The suffix history is committed + anchor, pushed incrementally.
struct hybrid_drafter : dsv4_drafter {
    std::unique_ptr<dsv4_drafter> ds;
    dsv4_hybrid_ctrl ctrl;
    size_t pushed = 0;                // tokens of (committed + anchor) already in the suffix index
    explicit hybrid_drafter(std::unique_ptr<dsv4_drafter> d, const dsv4_hybrid_cfg & cfg) : ds(std::move(d)), ctrl(cfg) {}
    bool needs_hidden() const override { return ds && ds->needs_hidden(); }
    void reset() override {
        ctrl.reset();
        pushed = 0;
        if (ds) ds->reset();
    }
    void on_commit(const float * rows, int64_t pos0, int64_t n) override { if (ds) ds->on_commit(rows, pos0, n); }
    bool seq_rm(int64_t p0) override { return ds ? ds->seq_rm(p0) : true; }
    void on_outcome(int committed, const int32_t * next, int n_next) override {
        ctrl.end_step(committed, next, n_next);
        if (ds) ds->on_outcome(committed, next, n_next);
    }
    std::vector<int32_t> draft(const std::vector<int32_t> & committed, int32_t anchor, int k_max, std::vector<float> * conf) override {
        if (conf) conf->clear();
        const size_t n = committed.size();
        if (pushed > n + 1) {                         // the loop restarted below the index (a new request without reset): rebuild
            ctrl.reset();
            pushed = 0;
        }
        while (pushed < n) ctrl.push(committed[pushed++]);
        if (pushed == n) { ctrl.push(anchor); ++pushed; }
        auto pl = ctrl.begin_step(k_max);
        std::vector<int32_t> d;
        std::vector<float> cf;
        double ms = 0;
        if (pl.run_dspark && ds && k_max > 0) {
            const int64_t t0 = now_us();
            d = ds->draft(committed, anchor, k_max, &cf);
            ms = (double) (now_us() - t0) / 1000.0;
        }
        if (cf.size() < d.size()) d.resize(cf.size());     // a DSpark block without confidence cannot be priced: not used
        auto ch = ctrl.finish_step(pl, d, cf, ms);
        if (conf) {
            for (double p : ch.p) {
                const double q = std::min(std::max(p, 1e-4), 1.0 - 1e-4);
                conf->push_back((float) std::log(q / (1.0 - q)));
            }
        }
        return ch.tok;
    }
};

int64_t now_us() { return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

} // namespace

std::unique_ptr<dsv4_spec_target> dsv4_spec_target_from_context(llama_context * ctx) { return std::make_unique<ctx_target>(ctx); }
std::unique_ptr<dsv4_drafter> dsv4_drafter_dspark(llama_dsv4_draft & draft) { return std::make_unique<dspark_drafter>(draft); }
std::unique_ptr<dsv4_drafter> dsv4_drafter_hybrid(std::unique_ptr<dsv4_drafter> dspark, const dsv4_hybrid_cfg & cfg) { return std::make_unique<hybrid_drafter>(std::move(dspark), cfg); }
std::unique_ptr<dsv4_drafter> dsv4_drafter_ngram(int n_min, int n_max) { return std::make_unique<ngram_drafter>(n_min, n_max); }
std::unique_ptr<dsv4_drafter> dsv4_drafter_script(std::function<std::vector<int32_t>(const std::vector<int32_t> &, int32_t, int)> fn) {
    return std::make_unique<script_drafter>(std::move(fn));
}

// ---- the loop ------------------------------------------------------------------------------------------------------------------------------------------------

dsv4_spec_loop::dsv4_spec_loop(dsv4_spec_target & target, dsv4_drafter * drafter, const dsv4_spec_params & params) : tgt_(target), drafter_(drafter), p_(params), rng_(params.seed) {}

int32_t dsv4_spec_loop::pick(const float * logits) {
    if (p_.sampling.temperature <= 0.0f) {
        return dsv4_spec_argmax(logits, tgt_.n_vocab());
    }
    std::vector<double> p;
    dsv4_spec_probs(logits, tgt_.n_vocab(), p_.sampling, p);
    return dsv4_spec_draw(p, std::uniform_real_distribution<double>(0.0, 1.0)(rng_));
}

bool dsv4_spec_loop::prefill(const std::vector<int32_t> & prompt) {
    err_.clear();
    finished_ = false;
    committed_.clear();
    if (prompt.empty() || (int64_t) prompt.size() >= tgt_.n_ctx()) {
        err_ = "prompt empty or longer than the context";
        return false;
    }
    if (drafter_) {
        drafter_->reset();
    }
    const bool hid = drafter_ && drafter_->needs_hidden();
    const int ub = std::max(1, tgt_.n_ubatch());
    int last_rows = 0;
    for (size_t first = 0; first < prompt.size(); first += (size_t) ub) {
        const int n = (int) std::min<size_t>((size_t) ub, prompt.size() - first);
        if (!tgt_.decode(prompt.data() + first, (int64_t) first, n, hid)) {
            err_ = "prefill decode failed";
            return false;
        }
        last_rows = hid ? n : 1;
        if (hid) {
            std::vector<float> rows;
            if (!tgt_.hidden_rows(n, rows)) {
                err_ = "the target exports no DSpark hidden rows (LLAMA_DSV4_DSPARK_HIDDEN=1 before the context is created)";
                return false;
            }
            drafter_->on_commit(rows.data(), (int64_t) first, n);
        }
        committed_.insert(committed_.end(), prompt.begin() + (long) first, prompt.begin() + (long) first + n);
    }
    anchor_ = pick(tgt_.logits(last_rows - 1));
    return true;
}

bool dsv4_spec_loop::step(std::vector<int32_t> * out) {
    err_.clear();
    if (finished_) {
        return true;
    }
    const int64_t n = (int64_t) committed_.size();
    const int64_t room = tgt_.n_ctx() - n - 1;       // positions n .. n + k must stay inside the context
    if (room < 0) {
        finished_ = true;
        return true;
    }
    const int kcap = (int) std::max<int64_t>(0, std::min<int64_t>({ (int64_t) p_.k_max, (int64_t) tgt_.rollback_max(), room }));
    std::vector<int32_t> d;
    std::vector<float> conf;
    const int64_t t0 = now_us();
    const bool drafter_ran = drafter_ && kcap > 0;      // draft() is called exactly when this holds; on_outcome follows only then
    if (drafter_ran) {
        d = drafter_->draft(committed_, anchor_, kcap, &conf);
        if ((int) d.size() > kcap) {
            d.resize((size_t) kcap);
        }
        if (conf.size() >= d.size() && !d.empty()) {
            const int kk = dsv4_spec_conf_cut(conf.data(), (int) d.size(), p_.conf_threshold);
            if (kk < (int) d.size()) {
                stats_.conf_cut_steps++;
                d.resize((size_t) kk);
            }
            if (!p_.verify_time.empty() && !d.empty()) {
                const int kp = dsv4_spec_pick_len(conf.data(), (int) d.size(), p_.verify_time);
                if (kp < (int) d.size()) {
                    stats_.conf_cut_steps++;
                    d.resize((size_t) kp);
                }
            }
        }
    }
    const int k = (int) d.size();
    stats_.draft_us += now_us() - t0;
    if (k == 0) {
        stats_.no_draft_steps++;
    }

    std::vector<int32_t> batch = { anchor_ };
    batch.insert(batch.end(), d.begin(), d.end());
    const int64_t t1 = now_us();
    if (!tgt_.decode(batch.data(), n, k + 1, true)) {
        err_ = "verify decode failed";
        return false;
    }
    stats_.verify_us += now_us() - t1;

    int n_acc = 0;
    int32_t bonus = 0;
    if (p_.sampling.temperature <= 0.0f) {
        n_acc = dsv4_spec_accept_greedy([&](int i) { return tgt_.logits(i); }, tgt_.n_vocab(), d.data(), k, &bonus, p_.test_accept_all);
    } else {
        std::vector<std::vector<double>> p_rows((size_t) k + 1);
        for (int i = 0; i <= k; ++i) {
            dsv4_spec_probs(tgt_.logits(i), tgt_.n_vocab(), p_.sampling, p_rows[(size_t) i]);
        }
        dsv4_accept_mutation mut;
        mut.accept_all = p_.test_accept_all;
        n_acc = dsv4_spec_accept_sample(p_rows, nullptr, d.data(), k, rng_, &bonus, mut);
    }
    if (drafter_ran) {
        std::vector<int32_t> nxt(d.begin(), d.begin() + n_acc);     // the target's tokens after the anchor: the accepted drafts, then the bonus
        nxt.push_back(bonus);
        drafter_->on_outcome(n_acc + 1, nxt.data(), (int) nxt.size());           // only after a draft() call of this step
    }
    int keep = n_acc + 1;       // the anchor and the accepted drafts
    // a stop token ends the generation at the first one committed (inclusive); the rows after it are dropped like a rejected tail
    for (int i = 0; i < keep; ++i) {
        if (std::find(p_.stop_tokens.begin(), p_.stop_tokens.end(), batch[(size_t) i]) != p_.stop_tokens.end()) {
            keep = i + 1;
            finished_ = true;
            break;
        }
    }
    const int64_t t2 = now_us();
    if (keep < k + 1) {
        if (!tgt_.seq_rm(n + keep)) {
            err_ = "rollback of the rejected rows failed";
            return false;
        }
    }
    stats_.rollback_us += now_us() - t2;
    if (!tgt_.healthy()) {
        err_ = "the main memory is poisoned";
        return false;
    }
    if (drafter_ && drafter_->needs_hidden()) {
        std::vector<float> rows;     // the hidden rows of the KEPT rows only
        if (!tgt_.hidden_rows(keep, rows)) {
            err_ = "missing DSpark hidden rows";
            return false;
        }
        drafter_->on_commit(rows.data(), n, keep);
    }
    committed_.insert(committed_.end(), batch.begin(), batch.begin() + keep);
    if (out) {
        out->insert(out->end(), batch.begin(), batch.begin() + keep);
    }
    anchor_ = bonus;
    stats_.steps++;
    stats_.committed += (uint64_t) keep;
    stats_.drafted += (uint64_t) k;
    stats_.accepted += (uint64_t) n_acc;
    stats_.accepted_hist[std::min(n_acc, 15)]++;
    for (int i = 0; i < k && i < 16; ++i) {
        stats_.drafted_at[i]++;
        stats_.accepted_at[i] += (i < n_acc);
    }
    return true;
}

bool dsv4_spec_loop::generate(int n_gen, std::vector<int32_t> * out) {
    std::vector<int32_t> g;
    while ((int) g.size() < n_gen && !finished_) {
        if (!step(&g)) {
            return false;
        }
    }
    if ((int) g.size() > n_gen) {
        g.resize((size_t) n_gen);
    }
    *out = std::move(g);
    return true;
}
