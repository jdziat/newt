// DeepSeek V4 Flash speculative decoding foundations (Task 16A), CPU, tiny exact-weight model dsv4-tiny-mtp-f32.gguf, through the PUBLIC decode API:
//   * greedy draft + verify loops (DSpark draft graphs, the n-gram drafter, scripted drafters that accept 0..5 tokens) produce EXACTLY the tokens of plain greedy decode
//     for 200 tokens; accepted-token statistics (tau = tokens committed per verify step) are printed
//   * verify-block rollback at pool-block boundaries: a 6-row verify batch that contains a ratio-4 / ratio-128 pool block completion, truncated to every kept length 1..6
//     (seq_rm), then 40 more tokens == a cold recompute of the kept sequence
//   * the n-gram drafter's own unit tests (recency, longest suffix, bounds)
// Needs DSV4_TEST_GGUF (GGUFs + dspark_fixtures.*); prints SKIP without it. DSV4_TEST_ONLY=<substring> selects tests.
#include "llama.h"
#include "llama-model.h"
#include "llama-memory.h"
#include "llama-memory-dsv4.h"
#include "llama-dsv4-ngram.h"
#include "models/models.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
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

static llama_context * make_ctx(llama_model * m, uint32_t n_ctx, uint32_t rollback) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = n_ctx; cp.n_ubatch = 64; cp.n_seq_max = 1;
    cp.n_threads = g_threads; cp.n_threads_batch = g_threads;
    cp.n_spec_rollback = rollback;
    llama_context * c = llama_init_from_model(m, cp);
    CHECK(c != nullptr);
    return c;
}

static llama_memory_dsv4 * mem_of(llama_context * ctx) {
    auto * m = dynamic_cast<llama_memory_dsv4 *>(llama_get_memory(ctx));
    CHECK(m != nullptr);
    return m;
}

// tokens t[first, first + n) at positions first.. in ONE decode call; logits [n][V] (every row is an output)
static std::vector<float> decode(llama_context * ctx, const std::vector<int32_t> & t, int first, int n, int64_t V) {
    std::vector<llama_token> tok(t.begin() + first, t.begin() + first + n);
    std::vector<llama_pos> pos(n);
    std::vector<int32_t> n_seq(n, 1);
    std::vector<llama_seq_id> seq(n, 0);
    std::vector<llama_seq_id *> seq_ptr(n);
    std::vector<int8_t> logits(n, 1);
    for (int i = 0; i < n; ++i) { pos[i] = first + i; seq_ptr[i] = &seq[i]; }
    llama_batch b = { n, tok.data(), nullptr, pos.data(), n_seq.data(), seq_ptr.data(), logits.data() };
    CHECK(llama_decode(ctx, b) == 0);
    std::vector<float> out;
    for (int i = 0; i < n; ++i) {
        const float * p = llama_get_logits_ith(ctx, i);
        CHECK(p);
        out.insert(out.end(), p, p + V);
    }
    return out;
}

static int argmax(const float * p, int64_t V) { return (int) (std::max_element(p, p + V) - p); }

// ---- a harness that runs the DSpark draft graphs on the CPU backend (rings of its own; the weights are the loaded model's) ---------------------------------------------------
struct dspark_drafter {
    llama_model & m;
    ggml_backend_t cpu;
    ggml_context * rctx = nullptr;
    ggml_backend_buffer_t rbuf = nullptr;
    dsv4_dspark_state ds;
    int64_t width;

    dspark_drafter(llama_model & m, ggml_backend_t cpu) : m(m), cpu(cpu), width((int64_t) m.hparams.dsv4_dspark_n_target * m.hparams.n_embd) {
        ggml_init_params rp = { ggml_tensor_overhead() * 16, nullptr, true };
        rctx = ggml_init(rp);
        ds = dsv4_dspark_state_new(rctx, m);
        rbuf = ggml_backend_alloc_ctx_tensors(rctx, cpu);
        CHECK(rbuf);
        reset();
    }
    ~dspark_drafter() { ggml_backend_buffer_free(rbuf); ggml_free(rctx); }
    void reset() {
        for (ggml_tensor * r : ds.ring) { std::vector<float> z(ggml_nelements(r), 0.0f); ggml_backend_tensor_set(r, z.data(), 0, z.size() * 4); }
    }
    // rows of main hidden [n][width] at positions pos0 ..
    void ctx_update(const float * rows, int64_t pos0, int64_t n) {
        const auto & hp = m.hparams;
        ggml_init_params ip = { 256u * 1024 * 1024, nullptr, true };
        ggml_context * ctx0 = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 16384, false);
        ggml_tensor * mh = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, width, n);
        ggml_set_input(mh);
        dsv4_dspark_ctx_in in = dsv4_dspark_new_ctx_inputs(ctx0, hp, n);
        dsv4_graph_ctx g{ m, ctx0, gf };
        build_dsv4_dspark_ctx_update(g, ds, mh, in);
        ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        CHECK(ggml_gallocr_alloc_graph(galloc, gf));
        ggml_backend_tensor_set(mh, rows, 0, (size_t) n * width * 4);
        dsv4_dspark_set_ctx_inputs(in, hp.dsv4_window, pos0, n);
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        ggml_gallocr_free(galloc);
        ggml_free(ctx0);
    }
    // block of drafted tokens (the block_size ids that follow the anchor), context end q (rows 0..q are in the rings); conf: sigmoid-free logits
    std::vector<int32_t> draft(int64_t q, int32_t anchor, std::vector<float> * conf = nullptr) {
        const auto & hp = m.hparams;
        ggml_init_params ip = { 512u * 1024 * 1024, nullptr, true };
        ggml_context * ctx0 = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 65536, false);
        dsv4_dspark_draft_in in = dsv4_dspark_new_draft_inputs(ctx0, hp);
        dsv4_graph_ctx g{ m, ctx0, gf };
        dsv4_dspark_draft_out out = build_dsv4_dspark_draft(g, ds, in);
        for (ggml_tensor * t : out.ids) { ggml_set_output(t); ggml_build_forward_expand(gf, t); }
        ggml_set_output(out.conf);
        ggml_build_forward_expand(gf, out.conf);
        ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        CHECK(ggml_gallocr_alloc_graph(galloc, gf));
        dsv4_dspark_set_draft_inputs(in, hp, q, anchor);
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        std::vector<int32_t> ids;
        for (ggml_tensor * t : out.ids) { int32_t v; ggml_backend_tensor_get(t, &v, 0, 4); ids.push_back(v); }
        if (conf) { conf->resize(ggml_nelements(out.conf)); ggml_backend_tensor_get(out.conf, conf->data(), 0, conf->size() * 4); }
        ggml_gallocr_free(galloc);
        ggml_free(ctx0);
        return ids;
    }
};

// ---- plain greedy -------------------------------------------------------------------------------------------------------------------------------------------------------------
// prompt then n_gen greedy tokens, one decode call each; returns the generated tokens
static std::vector<int32_t> plain_greedy(llama_model * m, const std::vector<int32_t> & prompt, int n_gen) {
    const int64_t V = m->output->ne[1];
    llama_context * ctx = make_ctx(m, 512, 24);
    std::vector<int32_t> seq = prompt;
    std::vector<float> lg = decode(ctx, seq, 0, (int) seq.size(), V);
    std::vector<int32_t> gen;
    int next = argmax(lg.data() + (seq.size() - 1) * V, V);
    for (int i = 0; i < n_gen; ++i) {
        gen.push_back(next);
        seq.push_back(next);
        lg = decode(ctx, seq, (int) seq.size() - 1, 1, V);
        next = argmax(lg.data(), V);
    }
    llama_free(ctx);
    return gen;
}

// ---- the speculative loop -----------------------------------------------------------------------------------------------------------------------------------------------
// drafter(history incl. the anchor as its last element, q) -> proposed tokens (0..5). The loop is the DeepSpec base_evaluator greedy rule: one main forward over
// [anchor, d1..dk], the accepted prefix is the leading run of argmax matches, the next anchor is the argmax after it (the "bonus" token), KV truncated to the kept rows.
struct spec_stats {
    int steps = 0, committed = 0, drafted = 0, accepted = 0;
    int accepted_hist[8] = {};
    double tau() const { return steps ? (double) committed / steps : 0.0; }
};

using drafter_fn = std::function<std::vector<int32_t>(const std::vector<int32_t> & committed_with_anchor, int64_t q)>;

static std::vector<int32_t> spec_greedy(llama_model * m, const std::vector<int32_t> & prompt, int n_gen, const drafter_fn & drafter, dspark_drafter * ds, spec_stats * st,
                                        uint32_t rollback = 24, bool accept_all = false) {
    const int64_t V = m->output->ne[1];
    const int64_t W = ds ? ds->width : 0;
    llama_context * ctx = make_ctx(m, 512, rollback);
    std::vector<int32_t> seq = prompt;               // committed tokens (their KV and hidden are in place)
    std::vector<float> lg = decode(ctx, seq, 0, (int) seq.size(), V);
    if (ds) {
        ds->reset();
        std::vector<float> rows;
        for (int i = 0; i < (int) seq.size(); ++i) {
            const float * h = llama_get_embeddings_raw_ith(ctx, i);
            CHECK(h);
            rows.insert(rows.end(), h, h + W);
        }
        ds->ctx_update(rows.data(), 0, (int64_t) seq.size());
    }
    std::vector<int32_t> gen;
    int anchor = argmax(lg.data() + (seq.size() - 1) * V, V);   // the next token, not yet decoded
    while ((int) gen.size() < n_gen) {
        const int64_t q = (int64_t) seq.size() - 1;              // last committed position (hidden known)
        std::vector<int32_t> hist = seq;
        hist.push_back(anchor);
        std::vector<int32_t> d = drafter(hist, q);
        if (d.size() > 5) d.resize(5);
        std::vector<int32_t> batch = { anchor };
        batch.insert(batch.end(), d.begin(), d.end());
        const int k = (int) d.size();
        std::vector<int32_t> full = seq;
        full.insert(full.end(), batch.begin(), batch.end());
        const std::vector<float> vl = decode(ctx, full, (int) seq.size(), k + 1, V);   // logits of positions q+1 .. q+1+k
        int n_acc = 0;
        while (n_acc < k && (accept_all || argmax(vl.data() + (size_t) n_acc * V, V) == d[n_acc])) ++n_acc;
        const int bonus = argmax(vl.data() + (size_t) n_acc * V, V);
        // keep rows 0..n_acc (the anchor and the accepted drafts), drop the rest of the verify block
        const int keep = n_acc + 1;
        if (keep < k + 1) {
            CHECK(llama_memory_seq_rm(llama_get_memory(ctx), 0, (llama_pos) (seq.size() + keep), -1));
        }
        CHECK(!mem_of(ctx)->poisoned());
        if (ds) {   // the main hidden of the kept rows go into the draft rings (ONLY accepted rows: the ring never needs a rollback)
            std::vector<float> rows;
            for (int i = 0; i < keep; ++i) {
                const float * h = llama_get_embeddings_raw_ith(ctx, i);
                CHECK(h);
                rows.insert(rows.end(), h, h + W);
            }
            ds->ctx_update(rows.data(), (int64_t) seq.size(), keep);
        }
        for (int i = 0; i < keep; ++i) {
            seq.push_back(batch[i]);
            gen.push_back(batch[i]);
        }
        anchor = bonus;
        if (st) {
            st->steps++; st->committed += keep; st->drafted += k; st->accepted += n_acc; st->accepted_hist[std::min(n_acc, 7)]++;
        }
    }
    llama_free(ctx);
    gen.resize(n_gen);
    return gen;
}

static std::vector<int32_t> prompt_of(const std::string & dir, int n) {
    std::ifstream js(dir + "/dspark_fixtures.json");
    CHECK(js.good());
    nlohmann::json j = nlohmann::json::parse(js);
    const size_t off = (size_t) j["tensors"]["tok"]["offset"].get<int64_t>();
    std::ifstream bin(dir + "/dspark_fixtures.bin", std::ios::binary);
    std::vector<float> v(n);
    bin.seekg((std::streamoff) off * 4);
    bin.read((char *) v.data(), n * 4);
    return std::vector<int32_t>(v.begin(), v.end());
}

static void print_first_diff(const char * what, const std::vector<int32_t> & a, const std::vector<int32_t> & b) {
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        if (a[i] != b[i]) { fprintf(stderr, "%s: first difference at generated token %zu: %d vs %d\n", what, i, a[i], b[i]); return; }
    }
}

// ---- n-gram drafter unit tests ---------------------------------------------------------------------------------------------------------------------------------------------
static void test_ngram_unit() {
    printf("ngram_drafter_unit\n");
    {   // a repeated pattern is continued from its most recent earlier occurrence
        dsv4_ngram_draft d(1, 4);
        d.set_history({ 1, 2, 3, 4, 5, 9, 9, 1, 2, 3 });
        CHECK((d.draft(5) == std::vector<int32_t>{ 4, 5, 9, 9, 1 }));   // suffix [1,2,3] occurred at 0..2, followed by 4 5 9 9 1
        CHECK((d.draft(2) == std::vector<int32_t>{ 4, 5 }));            // k bounds the proposal
    }
    {   // the LONGEST suffix wins over a shorter one with another continuation
        dsv4_ngram_draft d(1, 4);
        d.set_history({ 7, 8, 5, 6, 0, 8, 5, 6, 1, 7, 8, 5, 6 });
        CHECK((d.draft(1) == std::vector<int32_t>{ 0 }));     // the 4-gram [7,8,5,6] -> first occurrence follows with 0; the 3-gram's recent hit would give 1
        // (history: 7 8 5 6 0 | 8 5 6 1 | 7 8 5 6; the suffix 7 8 5 6 occurred once earlier, at 0..3, followed by 0)
    }
    {   // the MOST RECENT of two equally long matches wins
        dsv4_ngram_draft d(1, 2);
        d.set_history({ 3, 4, 10, 3, 4, 20, 3, 4 });
        CHECK((d.draft(1) == std::vector<int32_t>{ 20 }));
    }
    {   // no earlier occurrence -> nothing; a match must leave at least one following token (the suffix itself never matches itself)
        dsv4_ngram_draft d(1, 3);
        d.set_history({ 1, 2, 3, 4 });
        CHECK(d.draft(5).empty());
        d.set_history({ 1 });
        CHECK(d.draft(5).empty());
        d.set_history({});
        CHECK(d.draft(5).empty());
        d.set_history({ 5, 5 });
        CHECK((d.draft(3) == std::vector<int32_t>{ 5 }));               // [5] at 0 followed by 5
    }
    {   // never past the end of the history; push / truncate
        dsv4_ngram_draft d(1, 4);
        d.set_history({ 1, 2, 1, 2 });
        CHECK((d.draft(5) == std::vector<int32_t>{ 1, 2 }));            // 3-gram none, 2-gram [1,2] at 0..1 followed by 1 2 (up to the end)
        d.push(9);
        CHECK(d.draft(3).empty());
        d.truncate(4);
        CHECK(d.size() == 4 && (d.draft(1) == std::vector<int32_t>{ 1 }));
    }
    {   // n_min: a 1-token match is not enough when n_min = 2
        dsv4_ngram_draft d(2, 4);
        d.set_history({ 1, 7, 2, 3, 1 });
        CHECK(d.draft(3).empty());
    }
}

// ---- the loops -----------------------------------------------------------------------------------------------------------------------------------------------------------------
static void report(const char * name, const spec_stats & s) {
    printf("  %-34s %3d steps, tau %.3f (committed %d / drafted %d / accepted %d), accepted-count histogram:", name, s.steps, s.tau(), s.committed, s.drafted, s.accepted);
    for (int i = 0; i <= 5; ++i) printf(" %d:%d", i, s.accepted_hist[i]);
    printf("\n");
}

static void test_spec_equals_greedy(llama_model * m, ggml_backend_t cpu, const std::string & dir) {
    printf("spec_decode_equals_plain_greedy (200 tokens, tiny exact-weight model)\n");
    const int N = 200;
    const auto prompt = prompt_of(dir, 20);
    const auto want = plain_greedy(m, prompt, N);

    {   // the DSpark draft (greedy Markov chain, 5 tokens) of the shipped stage weights; the random tiny model accepts little: tau is reported, not required
        dspark_drafter ds(*m, cpu);
        spec_stats st;
        const auto got = spec_greedy(m, prompt, N, [&](const std::vector<int32_t> & hist, int64_t q) { return ds.draft(q, hist.back()); }, &ds, &st);
        if (got != want) print_first_diff("dspark", got, want);
        CHECK(got == want);
        report("dspark draft", st);
        CHECK(st.steps >= 1 && st.committed >= N);
    }
    {   // the n-gram drafter (prompt lookup): needs no weights; the tiny model repeats itself so it accepts
        dsv4_ngram_draft ng(1, 4);
        spec_stats st;
        const auto got = spec_greedy(m, prompt, N, [&](const std::vector<int32_t> & hist, int64_t) {
            ng.set_history(hist);
            return ng.draft(5);
        }, nullptr, &st);
        if (got != want) print_first_diff("ngram", got, want);
        CHECK(got == want);
        report("n-gram (prompt lookup)", st);
    }
    // scripted drafters: propose the TRUE continuation but corrupt it at index r (r = 0..4: the verify accepts exactly r tokens; r = 5: nothing corrupted, all 5 accepted),
    // and a drafter that always misses (accepted 0) or proposes nothing: every acceptance count of the loop and the rollback after it, 200 tokens each
    std::vector<int32_t> truth = prompt;
    truth.insert(truth.end(), want.begin(), want.end());
    for (int r = 0; r <= 5; ++r) {
        spec_stats st;
        const auto got = spec_greedy(m, prompt, N, [&](const std::vector<int32_t> & hist, int64_t) {
            std::vector<int32_t> d;
            const size_t at = hist.size();    // hist.back() is the anchor at position at - 1; the draft proposes the tokens from position `at` on
            for (int i = 0; i < 5 && at + i < truth.size(); ++i) d.push_back(truth[at + i]);
            if (r < (int) d.size()) d[r] = (d[r] + 1) % (int) m->output->ne[1];
            return d;
        }, nullptr, &st);
        if (got != want) print_first_diff("scripted", got, want);
        CHECK(got == want);
        char nm[64];
        snprintf(nm, sizeof nm, "scripted, corrupt index %d", r);
        report(nm, st);
        if (r < 5) CHECK(st.accepted_hist[r] > 0 && st.accepted_hist[5] == 0 + (r == 5));
        if (r == 5) CHECK(st.accepted_hist[5] > 0);
    }
    {
        spec_stats st;
        const auto got = spec_greedy(m, prompt, N, [](const std::vector<int32_t> &, int64_t) { return std::vector<int32_t>(); }, nullptr, &st);
        CHECK(got == want);
        report("no drafts (plain steps)", st);
        CHECK(st.tau() == 1.0);
    }
    {   // mutation of the loop itself: a verify that ACCEPTS EVERYTHING (no argmax check) with the corrupting drafter must diverge from greedy (the equality has teeth)
        spec_stats st;
        const auto got = spec_greedy(m, prompt, N, [&](const std::vector<int32_t> & hist, int64_t) {
            std::vector<int32_t> d;
            const size_t at = hist.size();
            for (int i = 0; i < 5 && at + i < truth.size(); ++i) d.push_back(truth[at + i]);
            if (!d.empty()) d[0] = (d[0] + 1) % (int) m->output->ne[1];
            return d;
        }, nullptr, &st, 24, /*accept_all=*/true);
        CHECK(got != want);
        printf("  mutated loop (accept every draft): diverges from greedy, as it must\n");
    }
}

// verify-block rollback at pool-block boundaries: P0 chosen so the 6-row batch [P0, P0 + 6) contains a pool block completion, every kept length 1..6, then 40 tokens
static void test_rollback_at_pool_boundaries(llama_model * m) {
    printf("verify_rollback_at_pool_block_boundaries\n");
    const int64_t V = m->output->ne[1];
    std::mt19937 rng(5);
    auto rnd = [&](int n) { std::vector<int32_t> v(n); for (auto & x : v) x = (int32_t) (rng() % (V - 1)); return v; };
    const auto S1 = rnd(260), S2 = rnd(260);
    struct Case { const char * what; int p0; };
    // ratio-4 blocks complete at positions 3, 7, ...; ratio-128 at 127: the batch starts 0..5 positions before (and one after) the completion
    std::vector<Case> cases;
    for (int j = 5; j >= 0; --j) cases.push_back({ "ratio-4 completion at 63", 63 - j });
    cases.push_back({ "ratio-4, batch starts right after 63", 64 });
    for (int j = 5; j >= 0; --j) cases.push_back({ "ratio-128 completion at 127", 127 - j });
    cases.push_back({ "ratio-128, batch starts right after 127", 128 });
    cases.push_back({ "start of the sequence (ratio-4 completion at 3)", 0 });
    cases.push_back({ "ratio-4 completion at 3, batch starts 1 before", 2 });
    int n_cases = 0, n_exact = 0, n_cold_close = 0, n_flip = 0, n_twin_exact = 0;
    double worst_twin = 0;
    for (uint32_t R : { 8u, 24u }) {
        llama_context * a = make_ctx(m, 256, R), * ref = make_ctx(m, 256, R);
        for (const Case & c : cases) {
            for (int keep = 1; keep <= 6; ++keep) {
                const int ext = 40;
                // truncated run: prefix in ONE call, the 6-row verify batch, truncate to `keep` rows, 40 different tokens
                llama_memory_clear(llama_get_memory(a), true);
                if (c.p0 > 0) decode(a, S1, 0, c.p0, V);
                decode(a, S1, c.p0, 6, V);
                if (keep < 6) CHECK(llama_memory_seq_rm(llama_get_memory(a), 0, c.p0 + keep, -1));
                CHECK(mem_of(a)->n_tokens() == (uint32_t) (c.p0 + keep) && !mem_of(a)->poisoned());
                std::vector<int32_t> seqA = S1;
                std::copy(S2.begin() + c.p0 + keep, S2.begin() + c.p0 + keep + ext, seqA.begin() + c.p0 + keep);
                const auto got = decode(a, seqA, c.p0 + keep, ext, V);
                auto rel = [&](const std::vector<float> & x, const std::vector<float> & y) {
                    double d = 0, mx = 0;
                    for (size_t i = 0; i < x.size(); ++i) { d = std::max(d, (double) std::fabs(x[i] - y[i])); mx = std::max(mx, (double) std::fabs(y[i])); }
                    return d / mx;
                };
                // (1) THE GATE, the twin: the same prefix call, a 6-row verify block with the SAME kept rows but DIFFERENT rejected rows (so the ubatch shapes are identical and
                // the kept rows are computed by the very same kernels), truncated to `keep`, the same 40 tokens. Rows only attend to earlier rows, so if the rollback erases
                // the rejected rows completely the two runs are bit-identical; a stale ring slot, pool-block entry or compressor ring row of a rejected token shows here.
                llama_memory_clear(llama_get_memory(ref), true);
                if (c.p0 > 0) decode(ref, S1, 0, c.p0, V);
                std::vector<int32_t> twin = S1;
                for (int i = keep; i < 6; ++i) twin[c.p0 + i] = (S1[c.p0 + i] + 1 + i) % (int32_t) (V - 1);
                decode(ref, twin, c.p0, 6, V);
                if (keep < 6) CHECK(llama_memory_seq_rm(llama_get_memory(ref), 0, c.p0 + keep, -1));
                const auto twin_logits = decode(ref, seqA, c.p0 + keep, ext, V);
                const double dt = rel(got, twin_logits);
                worst_twin = std::max(worst_twin, dt);
                n_twin_exact += (dt == 0.0);
                if (!(dt < 2e-6)) fprintf(stderr, "  R=%u %s: p0 %d keep %d: twin rel diff %.3e\n", R, c.what, c.p0, keep, dt);
                CHECK(dt < 2e-6);
                if (keep == 3) {   // the oracle can fail: a twin whose KEPT last row differs gives different logits (the continuation does depend on the kept rows)
                    llama_memory_clear(llama_get_memory(ref), true);
                    if (c.p0 > 0) decode(ref, S1, 0, c.p0, V);
                    std::vector<int32_t> bad = twin;
                    bad[c.p0 + keep - 1] = (bad[c.p0 + keep - 1] + 17) % (int32_t) (V - 1);
                    decode(ref, bad, c.p0, 6, V);
                    CHECK(llama_memory_seq_rm(llama_get_memory(ref), 0, c.p0 + keep, -1));
                    CHECK(rel(got, decode(ref, seqA, c.p0 + keep, ext, V)) > 1e-4);
                }
                // (2) the cold recompute of the kept sequence (the kept rows in one call): informational. It decodes the kept rows with another ubatch shape than the 6-row block, and a
                // random sequence has near-ties (an expert choice, a Q8 activation rounding) that flip with the summation order, so a few percent of the cases differ by 1e-3
                // although the twin is exact; those are counted, not gated (the twin is the gate).
                llama_memory_clear(llama_get_memory(ref), true);
                if (c.p0 > 0) decode(ref, S1, 0, c.p0, V);
                decode(ref, S1, c.p0, keep, V);
                const auto want = decode(ref, seqA, c.p0 + keep, ext, V);
                const double d = rel(got, want);
                n_exact += (d == 0.0);
                n_cold_close += (d < 2e-6);
                n_cases++;
                if (!(d < 2e-6)) n_flip++;
            }
        }
        printf("  R=%2u: %zu start points x kept length 1..6 (+40 tokens) == cold recompute\n", R, cases.size());
        llama_free(a);
        llama_free(ref);
    }
    printf("  %d cases: vs the twin run (same shapes, other rejected rows) bit-identical in %d, worst rel diff %.3e (gate 2e-6); vs a cold recompute of the kept rows: bit-identical %d, within 2e-6 %d, "
           "%d differ by chunking flips (informational)\n", n_cases, n_twin_exact, worst_twin, n_exact, n_cold_close, n_flip);
}

static bool want(const char * name) {
    const char * only = getenv("DSV4_TEST_ONLY");
    return !only || !*only || strstr(name, only) != nullptr;
}

int main() {
    const char * dir = getenv("DSV4_TEST_GGUF");
    if (!dir || !*dir) {
        printf("test-deepseek4-spec: SKIP (DSV4_TEST_GGUF not set)\n");
        return 0;
    }
    const std::string d = std::string(dir) + "/";
    g_threads = std::max(1, (int) std::min(4u, std::thread::hardware_concurrency()));
    llama_backend_init();
    llama_log_set(quiet_log, nullptr);
    setenv("LLAMA_DSV4_ACT_SIM", "none", 1);
    setenv("LLAMA_DSV4_DSPARK_HIDDEN", "1", 1);   // the main graph exports the target hiddens (t_embd_raw)
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, g_threads);
    llama_model * m = load(d + "dsv4-tiny-mtp-f32.gguf");
    CHECK(m->hparams.dsv4_n_mtp == 3);

    if (want("ngram")) test_ngram_unit();
    if (want("rollback")) test_rollback_at_pool_boundaries(m);
    if (want("spec_decode")) test_spec_equals_greedy(m, cpu, dir);

    llama_model_free(m);
    ggml_backend_free(cpu);
    llama_backend_free();
    printf("test-deepseek4-spec: PASS\n");
    return 0;
}
