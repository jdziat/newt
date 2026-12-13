#pragma once

// DeepSeek V4 Flash speculative decoding driver (Task 16B): the host-side loop around the main model and a drafter, independent of the server.
//
//   draft  ->  verify batch [anchor, d1 .. dk]  ->  ONE decode of the batch (the ordinary multi-token ubatch path)  ->  acceptance  ->  commit the accepted rows
//          +  the bonus token (the next anchor)  ->  seq_rm of the rejected tail (<= R rows)  ->  drafter update with the ACCEPTED rows only  ->  repeat
//
// Terms: the anchor is the sampled token that is not decoded yet; the committed history is everything decoded and kept. One step commits `1 + n_acc` tokens
// (the anchor and the accepted drafts); tau = tokens committed per step (>= 1). The bonus token (from the verify logits after the last accepted row) becomes the next
// anchor, so a step with no draft is a plain decode step.
//
// Acceptance (DeepSpec base_evaluator):
//   * greedy (temperature <= 0): the accepted prefix is the leading run where the main argmax of row i equals draft i; the bonus is the argmax after it.
//   * sampling: standard speculative sampling (lossless): draft i is accepted with probability min(1, p(d_i) / q(d_i)); on rejection the token is drawn from
//     normalize(max(p - q, 0)) and the step ends; when all k are accepted the bonus is drawn from p after the last row. p is the main model's distribution at the
//     request's sampling parameters (temperature, top-k, top-p). The shipped DSpark / n-gram drafters are deterministic (q = one-hot at the draft token), for which the
//     rule reads "accept with probability p(d_i); on rejection draw from p with d_i removed"; a drafter that has real q rows passes them to dsv4_spec_accept_sample.
//   * the confidence head gates the block length: dsv4_spec_conf_cut / dsv4_spec_pick_len below (the two rules the scoping doc records).
//
// The target is an interface so the same loop drives a llama_context (CPU tests, the server's ngram / dspark states) and the in-process 3-rank rig of
// test-deepseek4-tp (lockstep DECODE + MEM_SEQ_RM carry the verify batch and the rollback to every rank; the drafted ids travel inside the batch).

#include "llama.h"
#include "llama-dsv4-ngram.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

struct llama_dsv4_draft;
struct dsv4_hybrid_cfg;

// ---- pure functions (unit tested on synthetic distributions) ---------------------------------------------------------------------------------------------

struct dsv4_sampling {
    float    temperature = 0.0f;      // <= 0: greedy
    int      top_k       = 0;         // 0: off
    float    top_p       = 1.0f;      // 1: off
};

// the main model's distribution over the vocabulary at the sampling parameters (temperature, then top-k, then top-p, renormalized); greedy -> one-hot at the argmax (first on ties)
void dsv4_spec_probs(const float * logits, int64_t n_vocab, const dsv4_sampling & s, std::vector<double> & p);

int32_t dsv4_spec_argmax(const float * logits, int64_t n_vocab);

// draw from a distribution (u in [0, 1))
int32_t dsv4_spec_draw(const std::vector<double> & p, double u);

// greedy acceptance over the verify rows: row(i) (n_vocab logits) is checked against draft[i]; returns n_acc in [0, k]; *bonus = the argmax of row n_acc
int dsv4_spec_accept_greedy(const std::function<const float *(int)> & row, int64_t n_vocab, const int32_t * draft, int k, int32_t * bonus, bool accept_all = false);

// sampling acceptance. p_rows: k + 1 target distributions (row i = the distribution of the token that draft i proposes; row k = the bonus distribution).
// q_rows: k draft distributions or nullptr when the drafter is deterministic (one-hot at draft[i]). Draws from `rng`. Returns n_acc in [0, k];
// *next = the token after the accepted prefix (the residual sample at the first rejection, or the bonus from p_rows[k]).
// accept_all / no_residual are TEST ONLY mutations (each is a bug the statistical test must catch).
struct dsv4_accept_mutation { bool accept_all = false; bool no_residual = false; bool ratio_inverted = false; };
int dsv4_spec_accept_sample(const std::vector<std::vector<double>> & p_rows, const std::vector<std::vector<double>> * q_rows, const int32_t * draft, int k,
                            std::mt19937_64 & rng, int32_t * next, const dsv4_accept_mutation & mut = {});

// confidence head: conf = the raw logits [k] of the block (sigmoid(conf_i) estimates the survival of the prefix up to draft i).
// Reference rule (draft_ops.py _confident_prefix_length as recorded in the scoping doc): cut the block at the first i with sigmoid(conf_i) < threshold; drafts [0, i) are kept.
// threshold <= 0: never cut. Returns the kept length.
int dsv4_spec_conf_cut(const float * conf, int k, float threshold);

// the load-aware rule of the scoping doc's T9: with S_i = the running product of sigmoid(conf_j), j <= i, and v[n] the measured verify time of an n-row batch (n = 1 .. v.size()),
// choose k in [0, k_max] maximizing (1 + sum_{i < k} S_i) / v[k + 1] (the expected committed tokens per unit time). Ties -> the shorter block.
int dsv4_spec_pick_len(const float * conf, int k_max, const std::vector<double> & v);

// Task 16E: the "never slower than a plain step" gate of the speculative loop. A drafted step with k drafts costs draft_ms + v[k] (v[n] = the verify time of n + 1 rows, v[0] =
// a plain step) and commits `committed` tokens (1 + the accepted drafts, measured, not predicted). The gate keeps an EMA of the realised rate (tokens per ms) of the drafted
// steps and compares it with the plain rate 1 / v[0]; below thr x plain (after `min_obs` observations) it skips drafting for `skip_steps` steps (plain steps), then probes
// again; a probe that fails doubles the skip budget (up to max_skip), a probe that pays resets it. skip() is called once per step before drafting.
class dsv4_spec_gate {
public:
    dsv4_spec_gate(std::vector<double> v, double thr = 1.0, int skip_steps = 16, int max_skip = 256, double alpha = 0.3, int min_obs = 2);
    bool   skip();                                              // true: do not draft this step; counts it
    void   observe(int k, int committed, double draft_ms);      // a drafted step finished
    void   reset();                                             // a new request: forget the EMA and the back-off
    double ema() const { return ema_; }
    int    skip_left() const { return skip_left_; }
    int    skip_budget() const { return budget_; }
    uint64_t n_skipped = 0, n_probes = 0;
private:
    std::vector<double> v_;
    double thr_, alpha_, ema_ = -1.0;
    int base_skip_, max_skip_, min_obs_, n_obs_ = 0, skip_left_ = 0, budget_;
    bool probing_ = false;
};

struct dsv4_spec_stats {
    uint64_t steps = 0, committed = 0, drafted = 0, accepted = 0, no_draft_steps = 0, conf_cut_steps = 0;
    uint64_t accepted_hist[16] = {};          // steps by accepted count
    uint64_t drafted_at[16] = {}, accepted_at[16] = {};     // per draft position
    int64_t  draft_us = 0, verify_us = 0, rollback_us = 0;
    double tau() const { return steps ? (double) committed / (double) steps : 0.0; }
    double accept_rate() const { return drafted ? (double) accepted / (double) drafted : 0.0; }
    double accept_rate_at(int i) const { return drafted_at[i] ? (double) accepted_at[i] / (double) drafted_at[i] : 0.0; }
};

// ---- the main model behind the loop ----------------------------------------------------------------------------------------------------------------------

struct dsv4_spec_target {
    virtual ~dsv4_spec_target() = default;
    virtual int64_t n_vocab() const = 0;
    virtual int64_t n_ctx() const = 0;
    virtual int     n_ubatch() const = 0;
    virtual int     rollback_max() const = 0;                      // R: rejected rows that can be removed exactly
    // decode tokens at positions pos0 .. pos0 + n - 1 (sequence 0) in ONE call; every row is an output when all_logits, else only the last
    virtual bool decode(const int32_t * tok, int64_t pos0, int n, bool all_logits) = 0;
    virtual const float * logits(int row) = 0;                     // of the last decode, rows counted over the OUTPUT rows
    // the DSpark target hidden rows of output rows 0 .. n - 1, concatenated [n][width] (false when the target does not export them)
    virtual bool hidden_rows(int n, std::vector<float> & out) = 0;
    virtual bool seq_rm(int64_t p0) = 0;                           // truncate the main memory to p0 positions
    virtual bool healthy() const { return true; }                  // false: the memory is poisoned / the group failed
};

// a llama_context (single process). Needs LLAMA_DSV4_DSPARK_HIDDEN=1 in the environment BEFORE the context is created for hidden().
std::unique_ptr<dsv4_spec_target> dsv4_spec_target_from_context(llama_context * ctx);

// ---- drafters ---------------------------------------------------------------------------------------------------------------------------------------------

struct dsv4_drafter {
    virtual ~dsv4_drafter() = default;
    virtual bool needs_hidden() const { return false; }
    virtual void reset() {}
    // up to k_max proposals for the tokens after `anchor`; `committed` = the decoded history (positions 0 .. n-1), the anchor goes to position n.
    // conf (optional): the raw confidence logits of the proposals.
    virtual std::vector<int32_t> draft(const std::vector<int32_t> & committed, int32_t anchor, int k_max, std::vector<float> * conf) = 0;
    // the main hidden rows [n][width] of the ACCEPTED positions pos0 ... (never a rejected row)
    virtual void on_commit(const float * hidden_rows, int64_t pos0, int64_t n) { (void) hidden_rows; (void) pos0; (void) n; }
    // the verified outcome of the last draft() call: `committed` = 1 + the accepted drafts; next[0 .. n_next) = the target's tokens after the anchor (the accepted drafts, then the
    // bonus). Task 18B: the hybrid drafter calibrates its sources and gates from it.
    virtual void on_outcome(int committed, const int32_t * next, int n_next) { (void) committed; (void) next; (void) n_next; }
    // the draft state was asked to forget everything after p0 (not called by the loop in normal operation: rejected rows never reach the drafter)
    virtual bool seq_rm(int64_t p0) { (void) p0; return true; }
};

// the DSpark draft graphs (greedy Markov chain, block_size tokens + confidence)
std::unique_ptr<dsv4_drafter> dsv4_drafter_dspark(llama_dsv4_draft & draft);
// prompt lookup, no weights
std::unique_ptr<dsv4_drafter> dsv4_drafter_ngram(int n_min = 1, int n_max = 4);
// Task 18B: DSpark + suffix-decoding hybrid (llama-dsv4-hybrid.h): per step the suffix candidate, the DSpark block, or a merge, whichever the calibrated expected-rate rule and the two
// realised-rate gates pick; `dspark` may be null (suffix only). The candidates are linear and verified in order, so the output is exactly the target's greedy output.
std::unique_ptr<dsv4_drafter> dsv4_drafter_hybrid(std::unique_ptr<dsv4_drafter> dspark, const dsv4_hybrid_cfg & cfg);
// scripted (tests): fn(committed, anchor, k_max)
std::unique_ptr<dsv4_drafter> dsv4_drafter_script(std::function<std::vector<int32_t>(const std::vector<int32_t> &, int32_t, int)> fn);

// ---- the loop ------------------------------------------------------------------------------------------------------------------------------------------------

struct dsv4_spec_params {
    int          k_max          = 5;       // drafts per step (capped by the drafter's block, the target's R, and the context)
    dsv4_sampling sampling;                // temperature <= 0: greedy acceptance
    uint64_t     seed           = 1;
    float        conf_threshold = 0.0f;    // 0: never cut
    std::vector<double> verify_time;       // v[n - 1] = verify time of n rows (empty: no throughput rule); with conf from the drafter picks the block length
    std::vector<int32_t> stop_tokens;      // generation ends at the first committed stop token (inclusive)
    bool         test_accept_all = false;  // TEST ONLY mutation: accept every draft (the equality / chi-square tests must catch it)
};

class dsv4_spec_loop {
public:
    dsv4_spec_loop(dsv4_spec_target & target, dsv4_drafter * drafter, const dsv4_spec_params & params);

    // decode the prompt (in ubatch-sized chunks), feed the drafter, draw the first anchor from the last row. False on a decode failure.
    bool prefill(const std::vector<int32_t> & prompt);
    // one speculative step: appends the committed tokens (anchor + accepted drafts) to *out. False on a decode / rollback failure.
    bool step(std::vector<int32_t> * out);
    // steps until at least n tokens were produced (out resized to exactly n) or a stop token / the context end; returns the tokens
    bool generate(int n, std::vector<int32_t> * out);

    bool finished() const { return finished_; }
    int32_t anchor() const { return anchor_; }
    const std::vector<int32_t> & committed() const { return committed_; }
    const dsv4_spec_stats & stats() const { return stats_; }
    std::string error() const { return err_; }

private:
    dsv4_spec_target & tgt_;
    dsv4_drafter * drafter_;
    dsv4_spec_params p_;
    std::mt19937_64 rng_;
    std::vector<int32_t> committed_;
    int32_t anchor_ = 0;
    bool finished_ = false;
    dsv4_spec_stats stats_;
    std::string err_;
    int32_t pick(const float * logits);
};
