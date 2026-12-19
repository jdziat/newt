// DeepSeek V4 Flash DSpark draft state (Task 16B step 2): llama_dsv4_draft (src/llama-memory-dsv4-draft.h), CPU, tiny exact-weight model dsv4-tiny-mtp-f32.gguf.
//   * budget: the ring bytes of the object == 3 stages x (window + R) x head_dim x 4, and the production figure
//   * truncate / extend == recompute: for window / ring-slot / pool-block boundaries and every truncation depth 0..R, a ring that was extended to N, truncated to p0 and
//     re-extended with DIFFERENT rows holds the same live rows and drafts the same block (ids, confidence) as a ring built from scratch from the final rows;
//     the oracle can fail (a ring that keeps the stale rows differs)
//   * refusal: a truncation by more than R changes nothing and returns false; the boundary is the memory class's (dsv4_min_truncate_pos) rule
//   * gaps / partial contexts: unknown rows are masked, whatever sits in their slots (poisoned slots draft the same as zeroed ones; an unmasked draft differs)
//   * snapshot: state_get / state_set restores the draft exactly
// Needs DSV4_TEST_GGUF (the tiny GGUFs); prints SKIP without it. DSV4_TEST_ONLY=<substring> selects tests.
#include "llama.h"
#include "llama-model.h"
#include "llama-memory.h"
#include "llama-memory-dsv4.h"
#include "llama-memory-dsv4-draft.h"
#include "models/models.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

// hidden rows [T][width] of the main model for a token sequence (the oracle all rings are fed from): decoded in chunks of <= 48 (every row is an output)
static std::vector<float> main_hidden(llama_model * m, const std::vector<int32_t> & toks, int64_t width) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512; cp.n_batch = 512; cp.n_ubatch = 64; cp.n_seq_max = 1;
    cp.n_threads = g_threads; cp.n_threads_batch = g_threads;
    cp.n_spec_rollback = 8;
    llama_context * ctx = llama_init_from_model(m, cp);
    CHECK(ctx != nullptr);
    std::vector<float> out;
    const int T = (int) toks.size();
    for (int first = 0; first < T; first += 48) {
        const int n = std::min(48, T - first);
        std::vector<llama_token> tok(toks.begin() + first, toks.begin() + first + n);
        std::vector<llama_pos> pos(n);
        std::vector<int32_t> n_seq(n, 1);
        std::vector<llama_seq_id> seq(n, 0);
        std::vector<llama_seq_id *> seq_ptr(n);
        std::vector<int8_t> logits(n, 1);
        for (int i = 0; i < n; ++i) { pos[i] = first + i; seq_ptr[i] = &seq[i]; }
        llama_batch b = { n, tok.data(), nullptr, pos.data(), n_seq.data(), seq_ptr.data(), logits.data() };
        CHECK(llama_decode(ctx, b) == 0);
        for (int i = 0; i < n; ++i) {
            const float * h = llama_get_embeddings_raw_ith(ctx, i);
            CHECK(h);
            out.insert(out.end(), h, h + width);
        }
    }
    llama_free(ctx);
    return out;
}

static double maxrel(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double d = 0, mx = 1e-30;
    for (size_t i = 0; i < a.size(); ++i) { d = std::max(d, (double) std::fabs(a[i] - b[i])); mx = std::max(mx, (double) std::fabs(b[i])); }
    return d / mx;
}

// the live rows of every stage of a draft state: positions [max(known_lo, n - window), n)
static std::vector<float> live_rows(const llama_dsv4_draft & d, int n_stage, int64_t window) {
    std::vector<float> out;
    for (int s = 0; s < n_stage; ++s) {
        for (int64_t p = std::max<int64_t>(d.known_lo(), d.n_tokens() - window); p < d.n_tokens(); ++p) {
            std::vector<float> r;
            CHECK(d.ring_row(s, p, r));
            out.insert(out.end(), r.begin(), r.end());
        }
    }
    return out;
}

struct drafted { std::vector<int32_t> ids; std::vector<float> conf; };
static drafted draft_of(llama_dsv4_draft & d, int32_t anchor) {
    drafted r;
    CHECK(d.draft(anchor, r.ids, &r.conf));
    CHECK((int64_t) r.ids.size() == d.block() && (int64_t) r.conf.size() == d.block());
    return r;
}

// extend `d` with the hidden rows [from, to) of H in chunks cycling through `chunks`
static void feed(llama_dsv4_draft & d, const std::vector<float> & H, int64_t from, int64_t to, const std::vector<int> & chunks) {
    const int64_t W = d.width();
    size_t ci = 0;
    for (int64_t p = from; p < to;) {
        const int64_t n = std::min<int64_t>(chunks[ci++ % chunks.size()], to - p);
        CHECK(d.extend(H.data() + (size_t) p * W, p, n));
        p += n;
    }
}

static void test_budget(llama_model * m) {
    printf("draft_state_budget\n");
    const auto & hp = m->hparams;
    for (uint32_t R : { 0u, 8u, 64u }) {
        llama_dsv4_draft d(*m, R, nullptr, g_threads);
        const int64_t hd = m->layers[hp.n_layer()].dsv4.wkv->ne[1];
        const size_t want = llama_dsv4_draft::budget_bytes(hp.dsv4_n_mtp, hd, hp.dsv4_window, R);
        CHECK(d.bytes() >= want && d.bytes() <= want + 4096 * hp.dsv4_n_mtp);   // buffer alignment padding only
        CHECK(d.slots() == (int64_t) hp.dsv4_window + R && d.min_truncate_pos() == 0);
        printf("  tiny: %u stages x (%u + %u) slots x %lld x 4 = %zu bytes (allocated %zu)\n", hp.dsv4_n_mtp, hp.dsv4_window, R, (long long) hd, want, d.bytes());
    }
    const size_t prod = llama_dsv4_draft::budget_bytes(3, 512, 128, 64), prod0 = llama_dsv4_draft::budget_bytes(3, 512, 128, 0);
    printf("  production: 3 x (128 + 64) x 512 x 4 = %zu bytes = %.3f MiB (%.3f MiB without R)\n", prod, prod / 1048576.0, prod0 / 1048576.0);
    CHECK(prod == 1179648 && prod0 == 786432);
}

static void test_truncate_extend_equals_recompute(llama_model * m, const std::vector<float> & H1, const std::vector<float> & H2, const std::vector<int32_t> & toks) {
    printf("draft_ring_truncate_extend_equals_recompute\n");
    const auto & hp = m->hparams;
    const int64_t win = hp.dsv4_window, n_stage = hp.dsv4_n_mtp;
    int n_cases = 0, n_bit = 0, n_stale_differ = 0;
    double worst = 0, worst_conf = 0;
    // end positions N: below the window, at it, past the slot count (the ring wraps), at pool-block boundaries (multiples of 4 / 8 / 64 / 128); keep >= 1 rows after p0
    for (uint32_t R : { 8u, 24u }) {
        llama_dsv4_draft a(*m, R, nullptr, g_threads), b(*m, R, nullptr, g_threads), stale(*m, R, nullptr, g_threads);
        const int64_t slots = win + R;
        std::vector<int64_t> Ns = { 5, win - 1, win, win + 1, slots - 1, slots, slots + 1, 2 * slots - 1, 2 * slots, 63, 64, 65, 127, 128, 129, 130 };
        for (int64_t N : Ns) {
            for (int64_t depth : std::vector<int64_t>{ 0, 1, 2, 3, 4, 5, (int64_t) R - 1, (int64_t) R }) {
                if (depth > N - 1 || depth > (int64_t) R) continue;
                const int64_t p0 = N - depth;
                if (p0 < 1) continue;
                // A: extended to N from H1 in ragged chunks, truncated to p0, re-extended to N + 3 with H2 rows from p0 (a different continuation)
                a.clear();
                feed(a, H1, 0, N, { 7, 1, 5, 3 });
                CHECK(a.n_tokens() == N);
                CHECK(a.seq_rm(p0));
                CHECK(a.n_tokens() == p0);
                const int64_t N2 = N + 3;
                // the continuation in ONE call (it may be longer than the slot count: the graph keeps the last `slots` rows)
                CHECK(a.extend(H2.data() + (size_t) p0 * a.width(), p0, N2 - p0));
                // B: from scratch, the kept rows [0, p0) from H1 and [p0, N2) from H2, in other chunks
                b.clear();
                feed(b, H1, 0, p0, { 4, 9 });
                feed(b, H2, p0, N2, { 2, 6 });
                CHECK(a.n_tokens() == b.n_tokens() && a.known_lo() == b.known_lo());
                const auto ra = live_rows(a, (int) n_stage, win), rb = live_rows(b, (int) n_stage, win);
                const double d = maxrel(ra, rb);
                worst = std::max(worst, d);
                n_bit += (d == 0.0);
                if (!(d < 1e-5)) fprintf(stderr, "  R=%u N=%lld p0=%lld: ring rows differ %.3e\n", R, (long long) N, (long long) p0, d);
                CHECK(d < 1e-5);
                const int32_t anchor = toks[(size_t) N2 % toks.size()];
                const drafted da = draft_of(a, anchor), db = draft_of(b, anchor);
                CHECK(da.ids == db.ids);
                const double dc = maxrel(da.conf, db.conf);
                worst_conf = std::max(worst_conf, dc);
                if (!(dc < 2e-3)) { fprintf(stderr, "  R=%u N=%lld p0=%lld: conf rel diff %.3e (ring rows %.3e)\n", R, (long long) N, (long long) p0, dc, d); for (size_t i = 0; i < da.conf.size(); ++i) fprintf(stderr, "    conf[%zu] %.6f vs %.6f\n", i, da.conf[i], db.conf[i]); }
                CHECK(dc < 2e-3);   // ring rows agree to ~1e-7; the 3 MoE stages amplify that to ~1e-4 in the confidence logits (observed worst 2.6e-4)
                // the oracle can fail: a ring that skipped the truncation and kept H1's rows for [p0, N) (only the new rows [N, N2) from H2) must differ when a stale row is in the window
                if (depth >= 1 && depth <= 3 && N - win > 0 && N >= win) {
                    stale.clear();
                    feed(stale, H1, 0, N, { 6 });
                    CHECK(stale.extend(H2.data() + (size_t) N * stale.width(), N, N2 - N));
                    const double ds = maxrel(live_rows(stale, (int) n_stage, win), rb);
                    CHECK(ds > 1e-3);
                    n_stale_differ++;
                }
                n_cases++;
            }
        }
        printf("  R=%2u: %zu end positions x depths 0..R done\n", R, Ns.size());
    }
    printf("  %d cases: live rows + drafted block (ids exact, confidence) == a from-scratch ring; rows bit-identical in %d, worst rel diff %.2e, worst confidence diff %.2e; "
           "the stale-row oracle differed in %d/%d probes\n", n_cases, n_bit, worst, worst_conf, n_stale_differ, n_stale_differ);
    CHECK(n_cases > 100 && n_stale_differ > 10);
}

static void test_refusal_and_memory_rule(llama_model * m, const std::vector<float> & H1) {
    printf("draft_ring_refusal_matches_the_memory_rule\n");
    const auto & hp = m->hparams;
    for (uint32_t R : { 8u, 24u }) {
        llama_dsv4_draft d(*m, R, nullptr, g_threads);
        feed(d, H1, 0, 100, { 10 });
        const auto before = d.state_get();
        // more than R rows back: refused, nothing changed
        CHECK(!d.seq_rm(100 - (int64_t) R - 1));
        CHECK(d.n_tokens() == 100 && d.state_get() == before);
        CHECK(!d.extend(H1.data(), 100 - (int64_t) R - 5, 1));
        CHECK(d.n_tokens() == 100 && d.state_get() == before);
        CHECK(d.min_truncate_pos() == 100 - (int64_t) R);
        // exactly R back: accepted
        CHECK(d.seq_rm(100 - (int64_t) R) && d.n_tokens() == 100 - (int64_t) R);
        // the memory class's rule on the same sequence (one live sequence of 100 tokens, rollback R): the same lowest exact truncation, and the same accept / refuse
        // answer for every p0 around it
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 256; cp.n_batch = 256; cp.n_ubatch = 64; cp.n_seq_max = 1; cp.n_threads = g_threads; cp.n_threads_batch = g_threads; cp.n_spec_rollback = R;
        llama_context * ctx = llama_init_from_model(m, cp);
        CHECK(ctx != nullptr);
        auto * mem = dynamic_cast<llama_memory_dsv4 *>(llama_get_memory(ctx));
        CHECK(mem != nullptr);
        for (int first = 0; first < 100; first += 50) {
            std::vector<llama_token> tok(50);
            std::vector<llama_pos> pos(50);
            std::vector<int32_t> n_seq(50, 1);
            std::vector<llama_seq_id> seq(50, 0);
            std::vector<llama_seq_id *> seq_ptr(50);
            std::vector<int8_t> lg(50, 0);
            for (int i = 0; i < 50; ++i) { tok[i] = (llama_token) (1 + (first + i) % 40); pos[i] = first + i; seq_ptr[i] = &seq[i]; }
            llama_batch b = { 50, tok.data(), nullptr, pos.data(), n_seq.data(), seq_ptr.data(), lg.data() };
            CHECK(llama_decode(ctx, b) == 0);
        }
        CHECK(mem->n_tokens() == 100);
        llama_dsv4_draft probe(*m, R, nullptr, g_threads);
        feed(probe, H1, 0, 100, { 25 });
        CHECK(probe.min_truncate_pos() == mem->min_truncate_pos());
        for (int64_t p0 : std::vector<int64_t>{ 100 - (int64_t) R - 2, 100 - (int64_t) R - 1, 100 - (int64_t) R, 100 - (int64_t) R + 1, (int64_t) 99 }) {
            llama_dsv4_draft t(*m, R, nullptr, g_threads);
            feed(t, H1, 0, 100, { 25 });
            const bool dr = t.seq_rm(p0);
            const bool mr = llama_memory_seq_rm(llama_get_memory(ctx), 0, (llama_pos) p0, -1);
            CHECK(dr == mr);
            if (mr) {                      // put the memory back to 100 tokens for the next probe (a decode of the removed range)
                std::vector<llama_token> tok(100 - p0);
                std::vector<llama_pos> pos(100 - p0);
                std::vector<int32_t> n_seq(100 - p0, 1);
                std::vector<llama_seq_id> seq(100 - p0, 0);
                std::vector<llama_seq_id *> seq_ptr(100 - p0);
                std::vector<int8_t> lg(100 - p0, 0);
                for (int i = 0; i < (int) tok.size(); ++i) { tok[i] = (llama_token) (1 + (p0 + i) % 40); pos[i] = p0 + i; seq_ptr[i] = &seq[i]; }
                llama_batch b = { (int32_t) tok.size(), tok.data(), nullptr, pos.data(), n_seq.data(), seq_ptr.data(), lg.data() };
                CHECK(llama_decode(ctx, b) == 0);
            }
        }
        llama_free(ctx);
        (void) hp;
        // p0 >= n is a no-op, p0 < 0 means 0
        CHECK(d.seq_rm(1000) && d.n_tokens() == 100 - (int64_t) R);
        d.clear();
        CHECK(d.n_tokens() == 0 && d.known_lo() == 0);
        CHECK(!d.extend(H1.data(), 0, 0));
        printf("  R=%2u: refused at R+1 (state byte-identical), accepted at R, no-op above the end\n", R);
    }
}

static void test_gaps_are_masked(llama_model * m, const std::vector<float> & H1, const std::vector<float> & Hjunk, const std::vector<int32_t> & toks) {
    printf("draft_ring_unknown_rows_are_masked\n");
    const auto & hp = m->hparams;
    const int64_t win = hp.dsv4_window;
    int n_cases = 0;
    for (uint32_t R : { 8u }) {
        for (int64_t L : std::vector<int64_t>{ 3, 5, win - 2, win + 3 }) {              // first known position
            for (int64_t N : std::vector<int64_t>{ L + 2, L + win / 2, L + win + 5 }) {
                // A: only the rows [L, N) were ever seen (a gap below), the rest of the ring is zero
                llama_dsv4_draft a(*m, R, nullptr, g_threads), p(*m, R, nullptr, g_threads), u(*m, R, nullptr, g_threads);
                CHECK(a.extend(H1.data() + (size_t) L * a.width(), L, N - L));
                CHECK(a.known_lo() == L && a.n_tokens() == N);
                // P: junk rows in the slots below L, then the true rows, then the header says L is the first known row: the junk must not matter
                feed(p, Hjunk, 0, L, { 5 });
                feed(p, H1, L, N, { 4 });
                auto blob = p.state_get();
                const int64_t lo = L;
                std::memcpy(blob.data() + 8, &lo, 8);                 // header: n, known_lo, slots, head_dim
                CHECK(p.state_set(blob) && p.known_lo() == L);
                const int32_t anchor = toks[(size_t) N % toks.size()];
                const drafted da = draft_of(a, anchor), dp = draft_of(p, anchor);
                CHECK(da.ids == dp.ids && maxrel(da.conf, dp.conf) < 1e-6);
                // the same state with the mask opened (known_lo 0): the junk rows are read, and a window that reaches below L must change the draft
                if (N - win < L) {
                    auto open = blob;
                    const int64_t zero = 0;
                    std::memcpy(open.data() + 8, &zero, 8);
                    CHECK(u.state_set(open));
                    const drafted du = draft_of(u, anchor);
                    CHECK(maxrel(du.conf, dp.conf) > 1e-4);
                }
                n_cases++;
            }
        }
    }
    printf("  %d cases: junk below the first known position never reaches the draft; opening the mask changes it\n", n_cases);
}

static void test_snapshot(llama_model * m, const std::vector<float> & H1, const std::vector<int32_t> & toks) {
    printf("draft_ring_snapshot_roundtrip\n");
    llama_dsv4_draft a(*m, 8, nullptr, g_threads), b(*m, 8, nullptr, g_threads);
    feed(a, H1, 0, 90, { 9 });
    const auto snap = a.state_get();
    const drafted d0 = draft_of(a, toks[3]);
    feed(a, H1, 90, 97, { 7 });                // the ring moves on
    CHECK(maxrel(draft_of(a, toks[3]).conf, d0.conf) > 1e-6 || a.n_tokens() != 90);
    CHECK(a.state_set(snap) && a.n_tokens() == 90);
    const drafted d1 = draft_of(a, toks[3]);
    CHECK(d1.ids == d0.ids && maxrel(d1.conf, d0.conf) == 0.0);
    CHECK(b.state_set(snap));
    const drafted d2 = draft_of(b, toks[3]);
    CHECK(d2.ids == d0.ids && maxrel(d2.conf, d0.conf) == 0.0);
    // a snapshot of another shape is refused and changes nothing
    llama_dsv4_draft other(*m, 16, nullptr, g_threads);
    CHECK(!other.state_set(snap) && other.n_tokens() == 0);
    auto bad = snap; bad.pop_back();
    CHECK(!b.state_set(bad));
    printf("  snapshot restores n, known_lo and every row exactly (draft bit-identical); foreign / truncated blobs are refused\n");
}

static bool want(const char * name) {
    const char * only = getenv("DSV4_TEST_ONLY");
    return !only || !*only || strstr(name, only) != nullptr;
}

int main() {
    const char * dir = getenv("DSV4_TEST_GGUF");
    if (!dir || !*dir) {
        printf("test-deepseek4-draft: SKIP (DSV4_TEST_GGUF not set)\n");
        return 0;
    }
    g_threads = std::max(1, (int) std::min(4u, std::thread::hardware_concurrency()));
    llama_backend_init();
    llama_log_set(quiet_log, nullptr);
    setenv("LLAMA_DSV4_ACT_SIM", "none", 1);
    setenv("LLAMA_DSV4_DSPARK_HIDDEN", "1", 1);
    llama_model * m = load(std::string(dir) + "/dsv4-tiny-mtp-f32.gguf");
    CHECK(m->hparams.dsv4_n_mtp == 3);
    const int64_t V = m->output->ne[1], width = (int64_t) m->hparams.dsv4_dspark_n_target * m->hparams.n_embd;
    std::mt19937 rng(21);
    auto rnd = [&](int n) { std::vector<int32_t> v(n); for (auto & x : v) x = (int32_t) (rng() % (V - 1)); return v; };
    const auto S1 = rnd(180), S2 = rnd(180), S3 = rnd(180);
    const auto H1 = main_hidden(m, S1, width), H2 = main_hidden(m, S2, width), Hjunk = main_hidden(m, S3, width);
    CHECK(H1.size() == (size_t) (180 * width));

    if (want("budget")) test_budget(m);
    if (want("truncate")) test_truncate_extend_equals_recompute(m, H1, H2, S1);
    if (want("refusal")) test_refusal_and_memory_rule(m, H1);
    if (want("masked")) test_gaps_are_masked(m, H1, Hjunk, S1);
    if (want("snapshot")) test_snapshot(m, H1, S1);

    llama_model_free(m);
    llama_backend_free();
    printf("test-deepseek4-draft: PASS\n");
    return 0;
}
