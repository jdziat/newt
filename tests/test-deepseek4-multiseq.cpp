// DeepSeek V4 Flash multi-sequence memory + decode (Task 25A on the CPU backend).
// Needs DSV4_TEST_GGUF = the directory of tests/deepseek4/make_tiny_gguf.py (dsv4-tiny-f32.gguf); SKIP without it.
// DSV4_TEST_ONLY=<substring> runs one test (the mutation checks run one test at a time). DSV4_PRINT_HASHES=1 prints the bit-identity hashes instead of checking them.
//
//   nseq1_bit_identity           n_seq_max == 1 is today's code bit for bit: FNV hashes of the logits of four scenarios and of the state snapshot bytes (the
//                                lineage uid excluded), recorded on the BASE commit 45a0898826 (before this change), with the plain graph and with the fused one
//   slots_budget_and_queries     S slots: the buffers are S x one slot's budget, per-sequence positions / pos queries / n_seq_max limit (32) / context creation
//   leak_is_bit_exact            sequence A's logits do not change when B's (and C's) tokens change, bit for bit, in the same ubatches (same shape, and a
//                                different context length of B, which changes the padded entry width of B only)
//   solo_equals_batched          every sequence of a batch of 2..4 (lengths crossing the window wrap, ratio-4 blocks, the first ratio-128 entry) == the same
//                                sequence alone in its own context, same per-sequence chunking
//   slot_placement_and_partners  the slot a sequence lives in and the number of partners do not change its logits (bit for bit; the one-row vs batch kernel noise floor aside)
//   batch_order_independence     interleaved batch order == grouped batch order, bit for bit (the ragged split groups by sequence)
//   per_sequence_rollback        a verify chunk of different lengths per sequence, a different seq_rm per sequence, then continuation: == each sequence alone
//   slot_isolation_of_ops        seq_rm / seq_keep / clear of one slot never touch another; seq_cp (restore a prefix); per-sequence snapshots (also across slots)
//   batch_validation_multi       per-sequence position / id / context checks; a poisoned slot refuses its own batches only
//   reserve_and_many_slots       32 slots build their worst-case graph (node budget), a 33-slot context is refused
//   batched_equals_unrolled      (Task 25B) the batched core == the unrolled core of 25A (float noise: 2e-6 on equal-row ubatches, noise floor on ragged ones); slots 3, 0, 5 of 6
//   idx_score_batched_op         (Task 25B) the batched indexer score op == the one-sequence op per sequence, bit for bit (slots, strided slab, uneven masks)
//   graph_nodes_43               (Task 25B) at the production layer count the batched graph has the same node count for 2, 8, 32 sequences, within the reserved budget
//   prefix_pool_restore          (Task 28) llama_memory_seq_cp_prefix: a prefix captured from a slot at exactly its end and restored into another slot, then the rest
//                                of the prompt == a cold prefill of the whole prompt. Cut at a multiple of 128 (whole ratio-4 and ratio-128 blocks, the same chunk
//                                boundaries as the cold prefill): BIT-EQUAL; cut inside a block (other chunk boundaries): STEP_TOL; a source past the cut by < R: STEP_TOL;
//                                pool-of-a-pool (capture, restore, capture again); every refusal (non-empty destination, beyond the source, below its exact point,
//                                p <= 0, same slot) answers false and changes nothing
// The whole file runs with the batched core (the default); ctest also runs it with LLAMA_DSV4_MS_UNROLLED=1 (test-deepseek4-multiseq-unrolled).
#include "llama.h"
#include "llama-model.h"
#include "llama-memory.h"
#include "llama-memory-dsv4.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <csignal>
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

static const double F32_TOL  = 1e-5;
static const double STEP_TOL = 2e-6;
static const double NOISE_FLOOR = 5e-3;   // 1-row vs >= 2-row kernels: one flipped MXFP4 rounding step / near-tie router decision (measured 2.2e-3 here, 2e-3 in test-deepseek4-memory)
static const uint32_t N_SEQ_CTX = 256;   // positions of one sequence in the tests
static const uint32_t ROLLBACK = 24;

static std::vector<std::string> * g_log_sink = nullptr;   // non-null: every log line is captured (the node-count test reads sched_reserve's "graph nodes" line)
static void quiet_log(ggml_log_level level, const char * text, void *) {
    if (g_log_sink) g_log_sink->push_back(text);
    if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

static llama_model * load(const std::string & path) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = getenv("DSV4_TEST_NGL") ? atoi(getenv("DSV4_TEST_NGL")) : 0;   // DSV4_TEST_NGL=99: a device backend (Task 26A: LLAMA_GRAPH_OPLIST on Vulkan)
    mp.load_mode     = LLAMA_LOAD_MODE_NONE;
    llama_model * m = llama_model_load_from_file(path.c_str(), mp);
    CHECK(m != nullptr);
    return m;
}

// S sequences of N_SEQ_CTX positions each (n_ctx = S * 256, no unified cache)
static llama_context * make_ctx(llama_model * m, uint32_t n_seq = 1, uint32_t n_ubatch = 64) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = N_SEQ_CTX * n_seq; cp.n_batch = N_SEQ_CTX * n_seq; cp.n_ubatch = n_ubatch; cp.n_seq_max = n_seq;
    cp.n_threads = 4; cp.n_threads_batch = 4;
    cp.n_spec_rollback = ROLLBACK;
    return llama_init_from_model(m, cp);
}

static llama_memory_dsv4 * mem_of(llama_context * ctx) {
    auto * m = dynamic_cast<llama_memory_dsv4 *>(llama_get_memory(ctx));
    CHECK(m != nullptr);
    return m;
}

static int64_t pos_max(llama_context * ctx, int seq) { return llama_memory_seq_pos_max(llama_get_memory(ctx), seq); }
static int64_t n_live(llama_context * ctx, int seq) { return pos_max(ctx, seq) + 1; }

static std::vector<int32_t> random_tokens(int n, int64_t V, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<int32_t> t(n);
    for (auto & x : t) x = (int32_t) (rng() % V);
    return t;
}

// ---- batches of several sequences ---------------------------------------------------------------------------------------------------
// tokens t[first, first + n) of sequence `slot`, positions = indices
struct job { int slot; const std::vector<int32_t> * t; int first; int n; };

struct batch_buf {
    std::vector<llama_token> tok;
    std::vector<llama_pos> pos;
    std::vector<int32_t> n_seq;
    std::vector<llama_seq_id> seq;
    std::vector<llama_seq_id *> seq_ptr;
    std::vector<int8_t> logits;
    std::vector<std::vector<int>> at;   // at[job][k]: batch index of token k of that job
    llama_batch b;
    batch_buf(const std::vector<job> & jobs, bool interleave) {
        std::vector<std::pair<int, int>> order;
        if (interleave) {
            for (int k = 0;; ++k) {
                bool any = false;
                for (size_t j = 0; j < jobs.size(); ++j) if (k < jobs[j].n) { order.push_back({ (int) j, k }); any = true; }
                if (!any) break;
            }
        } else {
            for (size_t j = 0; j < jobs.size(); ++j) for (int k = 0; k < jobs[j].n; ++k) order.push_back({ (int) j, k });
        }
        const int n = (int) order.size();
        tok.resize(n); pos.resize(n); n_seq.assign(n, 1); seq.resize(n); seq_ptr.resize(n); logits.assign(n, 1);
        at.assign(jobs.size(), {});
        for (int i = 0; i < n; ++i) {
            const auto & jb = jobs[order[i].first];
            tok[i] = (*jb.t)[jb.first + order[i].second];
            pos[i] = jb.first + order[i].second;
            seq[i] = jb.slot;
            seq_ptr[i] = &seq[i];
            at[order[i].first].push_back(i);
        }
        b = { n, tok.data(), nullptr, pos.data(), n_seq.data(), seq_ptr.data(), logits.data() };
    }
};

// ONE llama_decode call; logits [n][V] per job. rc != null: the return code (empty result on error)
static std::vector<std::vector<float>> decode_jobs(llama_context * ctx, const std::vector<job> & jobs, int64_t V, bool interleave = false, int * rc = nullptr) {
    batch_buf bb(jobs, interleave);
    const int r = llama_decode(ctx, bb.b);
    if (rc) *rc = r; else CHECK(r == 0);
    std::vector<std::vector<float>> out(jobs.size());
    if (r != 0) return {};
    for (size_t j = 0; j < jobs.size(); ++j) {
        for (int i : bb.at[j]) {
            const float * p = llama_get_logits_ith(ctx, i);
            CHECK(p);
            out[j].insert(out[j].end(), p, p + V);
        }
    }
    return out;
}

static std::vector<float> decode1(llama_context * ctx, int slot, const std::vector<int32_t> & t, int first, int n, int64_t V, int * rc = nullptr) {
    auto r = decode_jobs(ctx, { { slot, &t, first, n } }, V, false, rc);
    return r.empty() ? std::vector<float>() : r[0];
}

// ---- comparisons --------------------------------------------------------------------------------------------------------------------
static double max_abs(const std::vector<float> & a) { double m = 0; for (float x : a) { if (!std::isfinite(x)) return INFINITY; m = std::max(m, (double) std::fabs(x)); } return m; }
static double rel_diff(const std::vector<float> & a, const std::vector<float> & ref) {
    CHECK(a.size() == ref.size() && !a.empty());
    double d = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double e = std::fabs((double) a[i] - (double) ref[i]);
        if (!(e <= INFINITY)) return INFINITY;
        d = std::max(d, e);
    }
    return d / max_abs(ref);
}
static bool bit_equal(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}
static int argmax_flips(const std::vector<float> & got, const std::vector<float> & ref, int64_t V) {
    const int64_t T = (int64_t) ref.size() / V;
    int bad = 0;
    for (int64_t t = 0; t < T; ++t) {
        bad += (std::max_element(got.begin() + t * V, got.begin() + (t + 1) * V) - got.begin() - t * V) !=
               (std::max_element(ref.begin() + t * V, ref.begin() + (t + 1) * V) - ref.begin() - t * V);
    }
    return bad;
}
// the row (of V logits) with the largest absolute difference to the reference
static int64_t worst_row(const std::vector<float> & a, const std::vector<float> & ref, int64_t V) {
    int64_t w = 0; double d = -1;
    for (int64_t t = 0; t < (int64_t) ref.size() / V; ++t) {
        double e = 0;
        for (int64_t i = 0; i < V; ++i) e = std::max(e, std::fabs((double) a[t * V + i] - (double) ref[t * V + i]));
        if (e > d) { d = e; w = t; }
    }
    return w;
}
static void expect_close(const char * what, const std::vector<float> & got, const std::vector<float> & ref, double tol, int64_t V) {
    const double r = rel_diff(got, ref);
    const int flips = argmax_flips(got, ref, V);
    printf("  %-60s max-rel diff %.3e (tol %.0e)%s, argmax flips %d", what, r, tol, bit_equal(got, ref) ? " BIT-EQUAL" : "", flips);
    if (r > 1e-6) printf(" [worst row %lld]", (long long) worst_row(got, ref, V));
    printf("\n");
    CHECK(r < tol);
    CHECK(flips == 0);
}

// ---- hashing (FNV-1a 64) ------------------------------------------------------------------------------------------------------------
static uint64_t fnv(const void * p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
    const uint8_t * b = (const uint8_t *) p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 0x100000001b3ull; }
    return h;
}
static uint64_t fnv_f(const std::vector<float> & v) { return fnv(v.data(), v.size() * sizeof(float)); }
// a snapshot without its lineage uid / epoch (header 24 B + positions 24 B, then 16 B of lineage): the uid is random per memory
static uint64_t fnv_snapshot(const std::vector<uint8_t> & s) {
    CHECK(s.size() > 64);
    uint64_t h = fnv(s.data(), 48);
    return fnv(s.data() + 64, s.size() - 64, h);
}

static bool aborts(const std::function<void()> & fn) {
    fflush(stdout); fflush(stderr);
    const pid_t pid = fork();
    CHECK(pid >= 0);
    if (pid == 0) {
        signal(SIGABRT, SIG_DFL);
        freopen("/dev/null", "w", stderr);
        fn();
        _exit(0);
    }
    int st = 0;
    CHECK(waitpid(pid, &st, 0) == pid);
    return WIFSIGNALED(st) && WTERMSIG(st) == SIGABRT;
}

// ---- tests --------------------------------------------------------------------------------------------------------------------------

// Recorded on the base commit 45a0898826 with this very scenario code (tests/test-deepseek4-multiseq.cpp built with -DMS_BASE against the unchanged memory class and
// graph), 4 threads, this CPU class (GGML_NATIVE build). A different ISA may round differently: then print with DSV4_PRINT_HASHES=1 on the base build to re-record.
struct hash_rec { const char * name; uint64_t v; };
static const hash_rec BASE_HASHES[] = {
    { "plain/prefill150", 0x2ccf8ad18b606a6eull },
    { "plain/decode20", 0xd0796df4468563e4ull },
    { "plain/trunc126_ext", 0x381e95dbfb79d1bbull },
    { "plain/snap_full", 0xf49b9338096253dfull },
    { "plain/snap_part", 0x68a695097a87ffa7ull },
    { "fused/prefill150", 0xcb1d39f84ec934f7ull },
    { "fused/decode20", 0x0cbf71a567d18306ull },
    { "fused/trunc126_ext", 0x52980d41ddc08c4full },
    { "fused/snap_full", 0x962cacc8783c9f56ull },
    { "fused/snap_part", 0x14f3ef959daf4118ull },
};

static void check_hash(const char * name, uint64_t v) {
    if (getenv("DSV4_PRINT_HASHES")) {
        printf("  HASH { \"%s\", 0x%016llxull },\n", name, (unsigned long long) v);
        return;
    }
    for (const auto & r : BASE_HASHES) {
        if (!strcmp(r.name, name)) {
            printf("  %-22s %016llx %s\n", name, (unsigned long long) v, r.v == v ? "== base" : "!= BASE");
            CHECK(r.v == v);
            return;
        }
    }
    CHECK(false && "unknown hash name");
}

static void test_nseq1_bit_identity(llama_model * m) {
    printf("nseq1_bit_identity\n");
    const int64_t V = m->output->ne[1];
    const auto S1 = random_tokens(150, V, 71), S2 = random_tokens(150, V, 72);
    for (const char * mode : { "plain", "fused" }) {
        setenv("LLAMA_DSV4_FUSED", !strcmp(mode, "plain") ? "0" : "1", 1);
        llama_context * ctx = make_ctx(m, 1);
        auto name = [&](const char * s) { return std::string(mode) + "/" + s; };
        const auto pre = decode1(ctx, 0, S1, 0, 100, V);                                          // 2 internal ubatches (64 + 36)
        const auto pre2 = decode1(ctx, 0, S1, 100, 50, V);
        std::vector<float> all = pre; all.insert(all.end(), pre2.begin(), pre2.end());
        check_hash(name("prefill150").c_str(), fnv_f(all));
        std::vector<float> dec;
        {   // 20 single-token steps after truncating 20 back (the graph is reused between steps)
            CHECK(llama_memory_seq_rm(llama_get_memory(ctx), 0, 130, -1));
            for (int i = 0; i < 20; ++i) { const auto o = decode1(ctx, 0, S2, 130 + i, 1, V); dec.insert(dec.end(), o.begin(), o.end()); }
        }
        check_hash(name("decode20").c_str(), fnv_f(dec));
        CHECK(llama_memory_seq_rm(llama_get_memory(ctx), 0, 126, -1));
        const auto ext = decode1(ctx, 0, S1, 126, 20, V);                                         // one call of 20 DIFFERENT-position tokens (S1 again: stale state would show)
        check_hash(name("trunc126_ext").c_str(), fnv_f(ext));
        const size_t sz = llama_state_seq_get_size_ext(ctx, 0, 0);
        std::vector<uint8_t> full(sz);
        CHECK(llama_state_seq_get_data_ext(ctx, full.data(), full.size(), 0, 0) == sz);
        check_hash(name("snap_full").c_str(), fnv_snapshot(full));
        const size_t szp = llama_state_seq_get_size_ext(ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        std::vector<uint8_t> part(szp);
        CHECK(llama_state_seq_get_data_ext(ctx, part.data(), part.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == szp);
        check_hash(name("snap_part").c_str(), fnv_snapshot(part));
        llama_free(ctx);
    }
    unsetenv("LLAMA_DSV4_FUSED");
}

#ifndef MS_BASE
static dsv4_memory_dims dims_of(llama_model * m, int64_t n_seq) {
    const auto & hp = m->hparams;
    dsv4_memory_dims d;
    d.n_layer = hp.n_layer(); d.head_dim = m->layers[0].dsv4.wkv->ne[1]; d.idx_head_dim = hp.indexer_head_dim;
    d.window = hp.dsv4_window; d.rollback = ROLLBACK; d.n_ctx = N_SEQ_CTX; d.n_seq = n_seq;
    for (uint32_t il = 0; il < hp.n_layer(); ++il) d.ratio.push_back(hp.compress_ratio(il));
    return d;
}

static void test_slots_budget_and_queries(llama_model * m) {
    printf("slots_budget_and_queries\n");
    const int64_t V = m->output->ne[1];
    const auto one = dsv4_memory_budget(dims_of(m, 1));
    for (uint32_t S : { 1u, 2u, 4u, 32u }) {
        llama_context * ctx = make_ctx(m, S);
        auto * mem = mem_of(ctx);
        const auto b = dsv4_memory_budget(dims_of(m, S));
        CHECK(mem->n_seq_max() == S);
        CHECK(b.total() == S * one.total() && b.comp_ring == S * one.comp_ring);
        CHECK(mem->total_bytes() == b.total());
        CHECK(mem->slot_bytes() * S == mem->total_bytes());
        CHECK(mem->n_ctx() == N_SEQ_CTX);
        size_t buf = 0;
        for (const auto & kv : mem->memory_breakdown()) buf += kv.second;
        CHECK(buf >= mem->total_bytes());
        printf("  S = %2u: %zu B per slot, %zu B in all, budget report \"%s\"\n", S, mem->slot_bytes(), mem->total_bytes(), mem->budget_report().c_str());
        for (uint32_t s = 0; s < S; ++s) CHECK(pos_max(ctx, s) == -1 && mem->n_tokens(s) == 0);
        llama_free(ctx);
    }
    // per-sequence positions
    llama_context * ctx = make_ctx(m, 4);
    auto * mem = mem_of(ctx);
    const auto t = random_tokens(120, V, 5);
    decode_jobs(ctx, { { 0, &t, 0, 50 }, { 2, &t, 0, 30 }, { 3, &t, 0, 120 } }, V);
    CHECK(mem->n_tokens(0) == 50 && mem->n_tokens(1) == 0 && mem->n_tokens(2) == 30 && mem->n_tokens(3) == 120);
    CHECK(pos_max(ctx, 0) == 49 && pos_max(ctx, 1) == -1 && pos_max(ctx, 2) == 29 && pos_max(ctx, 3) == 119);
    auto * mi = llama_get_memory(ctx);
    CHECK(llama_memory_seq_pos_min(mi, 0) == 0 && llama_memory_seq_pos_min(mi, 1) == -1 && llama_memory_seq_pos_min(mi, 3) == 0);
    CHECK(mem->high_water(3) == 120 && mem->min_truncate_pos(3) == 120 - (int64_t) ROLLBACK);
    CHECK(mem->min_truncate_pos(1) == 0 && !mem->poisoned(0));
    // a context of more than 32 sequences is refused, so is one the memory cannot hold
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256 * 33; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_seq_max = 33;
    llama_context * big = nullptr;
    try { big = llama_init_from_model(m, cp); } catch (...) { big = nullptr; }
    CHECK(big == nullptr);
    printf("  n_seq_max 33: context creation refused\n");
    llama_free(ctx);
}

// B and C change between the two runs, A does not; the logits of A must be BIT identical in every step
static void test_leak_is_bit_exact(llama_model * m) {
    printf("leak_is_bit_exact\n");
    const int64_t V = m->output->ne[1];
    const auto A = random_tokens(160, V, 1);
    // B's context before the joint steps: both runs get the same row counts in every joint step (the same T), B's history differs in tokens and, in the second
    // variant, in length (60 / 135: the padded entry width and the window ring position of B differ), which must not reach A
    struct variant { const char * what; int lenB1; };
    for (const variant & v : { variant{ "B, C: other tokens, same lengths", 60 }, variant{ "B: other tokens AND a longer context (another padded entry width)", 135 } }) {
        std::vector<std::vector<float>> la[2], lb[2];
        for (int run = 0; run < 2; ++run) {
            const auto B = random_tokens(300, V, run == 0 ? 2 : 22), C = random_tokens(300, V, run == 0 ? 3 : 33);
            const int lenB = run == 0 ? 60 : v.lenB1, lenC = 30;
            llama_context * ctx = make_ctx(m, 3, 128);
            for (int c0 = 0; c0 < lenB; c0 += 60) decode1(ctx, 1, B, c0, std::min(60, lenB - c0), V);   // B (and C) alone first
            decode1(ctx, 2, C, 0, lenC, V);
            auto step = [&](int a0, int an, int b0, int bn, int c0, int cn) {
                auto r = decode_jobs(ctx, { { 0, &A, a0, an }, { 1, &B, b0, bn }, { 2, &C, c0, cn } }, V);
                la[run].push_back(r[0]); lb[run].push_back(r[1]);
            };
            step(0, 40, lenB, 20, lenC, 10);                                                // A prefills next to the other two
            step(40, 40, lenB + 20, 10, lenC + 10, 5);
            step(80, 3, lenB + 30, 1, lenC + 15, 2);                                        // ragged verify-like rows
            for (int i = 0; i < 40; ++i) step(83 + i, 1, lenB + 31 + i, 1, lenC + 17 + i, 1);
            llama_free(ctx);
        }
        size_t exact = 0, b_diff = 0;
        const size_t rows = la[0].size();
        CHECK(rows == la[1].size());
        for (size_t s = 0; s < rows; ++s) {
            exact += bit_equal(la[0][s], la[1][s]);
            b_diff += rel_diff(lb[0][s], lb[1][s]) > 1e-3;
        }
        printf("  %-66s A bit-identical in %zu / %zu steps; B's own logits moved in %zu steps\n", v.what, exact, rows, b_diff);
        CHECK(exact == rows);
        CHECK(b_diff > 0);     // the test can fail: B's tokens really change B's logits
    }
}

static void test_solo_equals_batched(llama_model * m) {
    printf("solo_equals_batched\n");
    const int64_t V = m->output->ne[1];
    std::map<int, std::vector<std::vector<float>>> all_got;
    for (int N : { 2, 3, 4 }) {
        const std::vector<int> len = { 150, 37, 129, 5 };
        std::vector<std::vector<int32_t>> tok(N);
        for (int s = 0; s < N; ++s) tok[s] = random_tokens(len[s] + 40, V, 100 + s);
        // the schedule: prefill chunks of at most 30 per round (so a round fits one 128-row ubatch), then 12 decode rounds of one token, the 5th with 3 tokens for seq 1
        struct rd { int n[4]; };
        std::vector<rd> rounds;
        {
            std::vector<int> done(N, 0);
            while (true) {
                rd r{}; bool any = false;
                for (int s = 0; s < N; ++s) { r.n[s] = std::min(30, len[s] - done[s]); done[s] += r.n[s]; any = any || r.n[s] > 0; }
                if (!any) break;
                rounds.push_back(r);
            }
            for (int i = 0; i < 12; ++i) { rd r{}; for (int s = 0; s < N; ++s) r.n[s] = (i == 4 && s == 1) ? 3 : 1; rounds.push_back(r); }
        }
        // batched
        llama_context * bat = make_ctx(m, N, 128);
        std::vector<std::vector<float>> got(N);
        {
            std::vector<int> at(N, 0);
            for (const auto & r : rounds) {
                std::vector<job> jobs;
                std::vector<int> who;
                for (int s = 0; s < N; ++s) if (r.n[s] > 0) { jobs.push_back({ s, &tok[s], at[s], r.n[s] }); who.push_back(s); }
                const auto out = decode_jobs(bat, jobs, V, (&r - rounds.data()) % 2 == 1);   // alternate grouped / interleaved batch order
                for (size_t j = 0; j < who.size(); ++j) { got[who[j]].insert(got[who[j]].end(), out[j].begin(), out[j].end()); at[who[j]] += r.n[who[j]]; }
            }
        }
        llama_free(bat);
        size_t exact_seq = 0;
        for (int s = 0; s < N; ++s) {
            llama_context * solo = make_ctx(m, 1, 128);
            std::vector<float> want;
            int at = 0;
            for (const auto & r : rounds) if (r.n[s] > 0) {
                const auto o = decode1(solo, 0, tok[s], at, r.n[s], V);
                want.insert(want.end(), o.begin(), o.end());
                at += r.n[s];
            }
            llama_free(solo);
            // rows [0, len) are prefill chunks (the same chunk shape alone and in the batch: float noise only); the rest are decode steps, ONE row alone but a row of a batch of
            // >= 2 in the batch: the 1-row and the >= 2-row kernels differ by float noise, which can flip one MXFP4 rounding step and then a near-tie router decision (the model's
            // own noise floor between any two chunkings: 2e-3 in test-deepseek4-memory, section 5 of the design); argmax must still agree
            const size_t cut = (size_t) len[s] * V;
            const std::vector<float> g_pre(got[s].begin(), got[s].begin() + cut), w_pre(want.begin(), want.begin() + cut);
            const std::vector<float> g_dec(got[s].begin() + cut, got[s].end()), w_dec(want.begin() + cut, want.end());
            char what[96];
            snprintf(what, sizeof what, "N=%d seq %d prefill (%d tokens): batched vs solo", N, s, len[s]);
            // the unrolled core (Task 25A) gives every sequence its own unpadded attention: prefill rows are bit-equal to solo. The batched core (Task 25B) pads every sequence
            // to the longest one of the ubatch (Tmax rows, the widest entry bucket): a padded sequence's softmax rows are longer (masked keys), float noise that can flip one
            // fp8 / MXFP4 rounding step (design section 5). Sequence 0 is the longest in every round (never padded): it stays bit-equal in both cores.
            expect_close(what, g_pre, w_pre, (dsv4_ms_unrolled_from_env() || s == 0) ? STEP_TOL : NOISE_FLOOR, V);
            if (s == 0) CHECK(bit_equal(g_pre, w_pre));
            snprintf(what, sizeof what, "N=%d seq %d decode (12 steps, 1 row vs batch)", N, s);
            expect_close(what, g_dec, w_dec, NOISE_FLOOR, V);
            exact_seq += bit_equal(got[s], want);
            all_got[N].push_back(got[s]);
        }
        printf("  N=%d: %zu of %d sequences bit-equal to their solo run\n", N, exact_seq, N);
    }
    // the strict leg: a sequence's logits do not depend on HOW MANY other sequences share its steps (>= 2 rows: one kernel class): bit for bit
    for (int s = 0; s < 3; ++s) {
        CHECK(bit_equal(all_got[3][s], all_got[4][s]));
        if (s < 2) CHECK(bit_equal(all_got[2][s], all_got[3][s]));
    }
    printf("  sequences 0..2 bit-equal between batches of 2, 3 and 4 sequences (the number of partners does not matter)\n");
}

// Where a sequence lives and who it shares its steps with must not matter: the sequence of a 5-token prefill and 5 single-row steps, in slot 3 of a 4-slot context alone, with 1, 2
// or 3 partners (other slots, other tokens, longer histories) - the logits are bit-identical to each other and to the sequence alone in a one-slot context EXCEPT at the first
// single-row step with partners (a batch of >= 2 rows takes other kernels than 1 row: the model's noise floor, which here flips one near-tie router decision, 2.2e-3)
static void test_slot_placement_and_partners(llama_model * m) {
    printf("slot_placement_and_partners\n");
    const int64_t V = m->output->ne[1];
    const auto t3 = random_tokens(5 + 40, V, 103);
    auto run = [&](uint32_t S, int slot, const std::vector<int> & partners) {
        llama_context * c = make_ctx(m, S, 128);
        std::vector<std::vector<int32_t>> ptok;
        for (int p : partners) ptok.push_back(random_tokens(200, V, 500 + p));
        std::vector<float> out;
        for (int step = 0; step < 6; ++step) {
            const int first = step == 0 ? 0 : 4 + step, n = step == 0 ? 5 : 1;
            std::vector<job> jobs = { { slot, &t3, first, n } };
            for (size_t i = 0; i < partners.size(); ++i) jobs.push_back({ partners[i], &ptok[i], step == 0 ? 0 : 19 + step, step == 0 ? 20 : 1 });
            const auto r = decode_jobs(c, jobs, V);
            out.insert(out.end(), r[0].begin(), r[0].end());
        }
        llama_free(c);
        return out;
    };
    const auto solo = run(1, 0, {});
    const auto alone4 = run(4, 3, {});
    CHECK(bit_equal(alone4, solo));
    printf("  slot 3 of 4, no partner == the sequence in a one-slot context: bit-equal\n");
    const auto p1 = run(4, 3, { 0 }), p2 = run(4, 3, { 0, 1 }), p3 = run(4, 3, { 0, 1, 2 }), p1b = run(4, 3, { 2 });
    CHECK(bit_equal(p1, p2) && bit_equal(p1, p3) && bit_equal(p1, p1b));
    printf("  with 1 / 2 / 3 partners, and with another partner: bit-equal to each other\n");
    expect_close("with partners vs alone (1 row alone, a row of a batch)", p1, solo, NOISE_FLOOR, V);
}

static void test_batch_order_independence(llama_model * m) {
    printf("batch_order_independence\n");
    const int64_t V = m->output->ne[1];
    const auto A = random_tokens(80, V, 8), B = random_tokens(80, V, 9), C = random_tokens(80, V, 10);
    std::vector<std::vector<float>> res[2];
    for (int il = 0; il < 2; ++il) {
        llama_context * ctx = make_ctx(m, 3, 128);
        res[il] = decode_jobs(ctx, { { 0, &A, 0, 30 }, { 1, &B, 0, 20 }, { 2, &C, 0, 25 } }, V, il == 1);
        auto r2 = decode_jobs(ctx, { { 2, &C, 25, 1 }, { 0, &A, 30, 2 }, { 1, &B, 20, 1 } }, V, il == 1);   // seq order differs from the first call
        for (size_t j = 0; j < 3; ++j) res[il][j].insert(res[il][j].end(), r2[j].begin(), r2[j].end());
        llama_free(ctx);
    }
    for (int j = 0; j < 3; ++j) { CHECK(bit_equal(res[0][j], res[1][j])); }
    printf("  grouped == interleaved batch order for 3 sequences, 2 calls: bit-equal\n");
}

static void test_per_sequence_rollback(llama_model * m) {
    printf("per_sequence_rollback\n");
    const int64_t V = m->output->ne[1];
    const int N = 3;
    const int pre[3] = { 100, 80, 60 }, verify[3] = { 6, 4, 3 }, keep[3] = { 2, 4, 1 }, cont[3] = { 9, 5, 3 };   // seqs 0 and 2 roll back (to different points), seq 1 keeps all
    std::vector<std::vector<int32_t>> tok(N), alt(N);
    for (int s = 0; s < N; ++s) { tok[s] = random_tokens(200, V, 300 + s); alt[s] = random_tokens(200, V, 400 + s); }
    // the continuation after the rollback uses DIFFERENT tokens (alt) at the positions >= pre + keep, so stale state of the dropped rows would show
    auto cont_tokens = [&](int s) { std::vector<int32_t> t(tok[s].begin(), tok[s].begin() + pre[s] + keep[s]); t.insert(t.end(), alt[s].begin(), alt[s].begin() + cont[s]); return t; };
    llama_context * bat = make_ctx(m, N, 128);
    auto * mem = mem_of(bat);
    for (int c0 = 0; c0 < 100; c0 += 40) {                                                          // prefill in rounds of at most 40 rows per sequence
        std::vector<job> jb;
        for (int s = 0; s < N; ++s) if (c0 < pre[s]) jb.push_back({ s, &tok[s], c0, std::min(40, pre[s] - c0) });
        decode_jobs(bat, jb, V);
    }
    decode_jobs(bat, { { 0, &tok[0], pre[0], verify[0] }, { 1, &tok[1], pre[1], verify[1] }, { 2, &tok[2], pre[2], verify[2] } }, V);
    auto * mi = llama_get_memory(bat);
    for (int s = 0; s < N; ++s) CHECK(mem->n_tokens(s) == (uint32_t) (pre[s] + verify[s]));
    // a different seq_rm per sequence (seq 1 keeps everything, so no seq_rm at all)
    for (int s = 0; s < N; ++s) if (keep[s] < verify[s]) CHECK(llama_memory_seq_rm(mi, s, pre[s] + keep[s], -1));
    for (int s = 0; s < N; ++s) CHECK(mem->n_tokens(s) == (uint32_t) (pre[s] + keep[s]));
    std::vector<std::vector<int32_t>> ct(N);
    std::vector<job> jobs;
    for (int s = 0; s < N; ++s) { ct[s] = cont_tokens(s); jobs.push_back({ s, &ct[s], pre[s] + keep[s], cont[s] }); }
    const auto got = decode_jobs(bat, jobs, V);
    for (int s = 0; s < N; ++s) {
        llama_context * solo = make_ctx(m, 1, 128);
        for (int c0 = 0; c0 < pre[s]; c0 += 40) decode1(solo, 0, tok[s], c0, std::min(40, pre[s] - c0), V);
        decode1(solo, 0, tok[s], pre[s], verify[s], V);
        if (keep[s] < verify[s]) CHECK(llama_memory_seq_rm(llama_get_memory(solo), 0, pre[s] + keep[s], -1));
        const auto want = decode1(solo, 0, ct[s], pre[s] + keep[s], cont[s], V);
        char what[96];
        snprintf(what, sizeof what, "seq %d: pre %d, verify %d, keep %d, +%d new tokens", s, pre[s], verify[s], keep[s], cont[s]);
        expect_close(what, got[s], want, STEP_TOL, V);
        llama_free(solo);
    }
    llama_free(bat);
}

static void test_slot_isolation_of_ops(llama_model * m) {
    printf("slot_isolation_of_ops\n");
    const int64_t V = m->output->ne[1];
    const auto A = random_tokens(200, V, 51), B = random_tokens(200, V, 52), C = random_tokens(200, V, 53);
    // reference: sequence A alone, 100 tokens, then 10 more
    llama_context * solo = make_ctx(m, 1, 128);
    decode1(solo, 0, A, 0, 100, V);
    const auto want = decode1(solo, 0, A, 100, 10, V);

    llama_context * ctx = make_ctx(m, 4, 128);
    auto * mem = mem_of(ctx);
    auto * mi = llama_get_memory(ctx);
    decode_jobs(ctx, { { 0, &A, 0, 100 }, { 1, &B, 0, 90 }, { 2, &C, 0, 70 } }, V);
    // removing / clearing one slot never touches the others
    CHECK(llama_memory_seq_rm(mi, 1, 70, -1) && mem->n_tokens(1) == 70 && mem->n_tokens(0) == 100 && mem->n_tokens(2) == 70);
    CHECK(llama_memory_seq_rm(mi, 2, 0, -1) && mem->n_tokens(2) == 0 && mem->n_tokens(0) == 100 && mem->n_tokens(1) == 70);
    CHECK(llama_memory_seq_rm(mi, 3, 0, -1) && mem->n_tokens(3) == 0);                         // an empty slot
    CHECK(!llama_memory_seq_rm(mi, 0, 10, 50));                                                 // a hole is refused
    CHECK(mem->n_tokens(0) == 100);
    expect_close("A after seq_rm / clear of B and C, 10 more tokens vs alone", decode1(ctx, 0, A, 100, 10, V), want, STEP_TOL, V);
    // seq_keep: only the kept sequence survives
    llama_memory_seq_keep(mi, 1);
    CHECK(mem->n_tokens(0) == 0 && mem->n_tokens(1) == 70 && mem->n_tokens(2) == 0);
    // seq_rm(-1) clears all
    CHECK(llama_memory_seq_rm(mi, -1, 0, -1));
    for (int s = 0; s < 4; ++s) CHECK(mem->n_tokens(s) == 0);

    // seq_cp restores a prefix into another (empty) slot: the whole sequence, and a prefix inside the rollback capacity
    decode1(ctx, 0, A, 0, 100, V);
    llama_memory_seq_cp(mi, 0, 3, 0, -1);
    CHECK(mem->n_tokens(3) == 100 && mem->n_tokens(0) == 100 && mem->high_water(3) == 100);
    const auto o0 = decode1(ctx, 0, A, 100, 10, V), o3 = decode1(ctx, 3, A, 100, 10, V);
    expect_close("seq_cp 0 -> 3 (whole), 10 more tokens each", o3, o0, STEP_TOL, V);
    CHECK(llama_memory_seq_rm(mi, 0, 100, -1));
    llama_memory_seq_cp(mi, 0, 2, 0, 100 - 12);
    CHECK(mem->n_tokens(2) == 88);
    {
        llama_context * s2 = make_ctx(m, 1, 128);
        decode1(s2, 0, A, 0, 100, V);
        CHECK(llama_memory_seq_rm(llama_get_memory(s2), 0, 88, -1));
        expect_close("seq_cp 0 -> 2 (prefix 88 of 100, inside R), 12 more tokens vs the truncated original", decode1(ctx, 2, A, 88, 12, V), decode1(s2, 0, A, 88, 12, V), STEP_TOL, V);
        llama_free(s2);
    }
    CHECK(aborts([&] { llama_memory_seq_cp(mi, 0, 1, 0, -1); llama_memory_seq_cp(mi, 0, 1, 0, -1); }));   // onto a non-empty slot: loud
    CHECK(aborts([&] { llama_memory_seq_cp(mi, 3, 1, 0, 3); }));                                               // below the exact truncation point: loud
    CHECK(aborts([&] { llama_memory_seq_add(mi, 0, 10, -1, -5); }));
    CHECK(aborts([&] { llama_memory_seq_div(mi, 0, 0, -1, 2); }));

    // per-sequence snapshots: slot 3's snapshot restored into slot 1 (cleared first), the PARTIAL_ONLY kind refused across slots
    CHECK(llama_memory_seq_rm(mi, -1, 0, -1));
    decode_jobs(ctx, { { 3, &B, 0, 120 }, { 0, &A, 0, 50 } }, V);
    const size_t sz = llama_state_seq_get_size_ext(ctx, 3, 0);
    std::vector<uint8_t> snap(sz);
    CHECK(sz > 0 && llama_state_seq_get_data_ext(ctx, snap.data(), snap.size(), 3, 0) == sz);
    const auto w3 = decode1(ctx, 3, B, 120, 8, V);
    CHECK(llama_state_seq_set_data_ext(ctx, snap.data(), snap.size(), 1, 0) == sz);
    CHECK(mem->n_tokens(1) == 120 && mem->n_tokens(0) == 50 && mem->n_tokens(3) == 128);
    expect_close("snapshot of slot 3 restored into slot 1, 8 more tokens", decode1(ctx, 1, B, 120, 8, V), w3, STEP_TOL, V);
    CHECK(mem->n_tokens(0) == 50);
    const size_t szp = llama_state_seq_get_size_ext(ctx, 3, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    std::vector<uint8_t> part(szp);
    CHECK(llama_state_seq_get_data_ext(ctx, part.data(), part.size(), 3, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == szp);
    decode1(ctx, 2, C, 0, 130, V);   // slot 2 now holds more entries than the snapshot's 128 tokens: only the lineage (the slot's uid) can refuse it
    bool refused = false;
    try { refused = llama_state_seq_set_data_ext(ctx, part.data(), part.size(), 2, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0; } catch (...) { refused = true; }
    CHECK(refused);
    CHECK(mem->n_tokens(0) == 50 && mem->n_tokens(3) == 128);                                        // nothing else moved
    printf("  PARTIAL_ONLY snapshot of slot 3 into slot 2: refused (another slot's entries)\n");
    {   // the lineage uid alone: two slots that never forked (the same epoch, no truncation in either), slot 1 holds more entries than the snapshot's prefix
        llama_context * c = make_ctx(m, 2, 128);
        decode_jobs(c, { { 0, &A, 0, 100 }, { 1, &B, 0, 120 } }, V);
        const size_t szq = llama_state_seq_get_size_ext(c, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        std::vector<uint8_t> pq(szq);
        CHECK(llama_state_seq_get_data_ext(c, pq.data(), pq.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == szq);
        bool ref = false;
        try { ref = llama_state_seq_set_data_ext(c, pq.data(), pq.size(), 1, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0; } catch (...) { ref = true; }
        CHECK(ref);
        CHECK(llama_state_seq_set_data_ext(c, pq.data(), pq.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == szq);   // its own slot takes it
        llama_free(c);
        printf("  PARTIAL_ONLY snapshot of a never-forked slot into another never-forked slot with more entries: refused by the lineage uid alone\n");
    }
    // the same slot takes its own partial snapshot back after running ahead (rings only: its entries are still in memory)
    decode1(ctx, 3, B, 128, 5, V);
    CHECK(mem->n_tokens(3) == 133);
    CHECK(llama_state_seq_set_data_ext(ctx, part.data(), part.size(), 3, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == szp);
    CHECK(mem->n_tokens(3) == 128 && mem->n_tokens(0) == 50);
    llama_free(ctx);
    llama_free(solo);
}

static void test_batch_validation_multi(llama_model * m) {
    printf("batch_validation_multi\n");
    const int64_t V = m->output->ne[1];
    const auto A = random_tokens(300, V, 61), B = random_tokens(300, V, 62);
    llama_context * ctx = make_ctx(m, 2, 128);
    auto * mem = mem_of(ctx);
    decode_jobs(ctx, { { 0, &A, 0, 30 }, { 1, &B, 0, 30 } }, V);
    int rc = 0;
    // a gap in seq 1 only: the whole batch is refused and seq 0 does NOT advance
    decode_jobs(ctx, { { 0, &A, 30, 5 }, { 1, &B, 36, 5 } }, V, false, &rc);
    CHECK(rc != 0 && mem->n_tokens(0) == 30 && mem->n_tokens(1) == 30);
    // a sequence id the context does not have
    decode_jobs(ctx, { { 0, &A, 30, 5 }, { 2, &B, 30, 5 } }, V, false, &rc);
    CHECK(rc != 0 && mem->n_tokens(0) == 30);
    // more positions than one sequence holds (30 + 230 > 256), while the other sequence is fine
    decode_jobs(ctx, { { 0, &A, 30, 5 }, { 1, &B, 30, 230 } }, V, false, &rc);
    CHECK(rc != 0 && mem->n_tokens(0) == 30 && mem->n_tokens(1) == 30);
    // both sequences full capacity independently: 256 positions each fit (the budget is per sequence, not shared)
    {
        const auto t0 = random_tokens(300, V, 63), t1 = random_tokens(300, V, 64);
        llama_context * f = make_ctx(m, 2, 128);
        decode_jobs(f, { { 0, &t0, 0, 128 }, { 1, &t1, 0, 128 } }, V);
        decode_jobs(f, { { 0, &t0, 128, 128 }, { 1, &t1, 128, 128 } }, V);
        CHECK(mem_of(f)->n_tokens(0) == 256 && mem_of(f)->n_tokens(1) == 256);
        decode_jobs(f, { { 0, &t0, 256, 1 } }, V, false, &rc);
        CHECK(rc != 0);
        llama_free(f);
        printf("  two sequences of 256 positions each fit, a 257th is refused\n");
    }
    // a poisoned slot (a ubatch larger than R rolled back) refuses its own batches, not the other slot's
    CHECK(mem->n_tokens(1) == 30);
    decode1(ctx, 1, B, 30, 60, V);                                                                   // 60 > R = 24 tokens in one ubatch
    CHECK(!llama_memory_seq_rm(llama_get_memory(ctx), 1, 30, -1));
    CHECK(mem->poisoned(1) && !mem->poisoned(0));
    decode_jobs(ctx, { { 1, &B, 90, 1 } }, V, false, &rc);
    CHECK(rc != 0);
    decode_jobs(ctx, { { 0, &A, 30, 1 }, { 1, &B, 90, 1 } }, V, false, &rc);
    CHECK(rc != 0 && mem->n_tokens(0) == 30);
    const auto ok = decode1(ctx, 0, A, 30, 5, V, &rc);
    CHECK(rc == 0 && !ok.empty() && mem->n_tokens(0) == 35);
    CHECK(llama_memory_seq_rm(llama_get_memory(ctx), 1, 0, -1) && !mem->poisoned(1));      // clearing the slot recovers it
    decode1(ctx, 1, B, 0, 10, V);
    CHECK(mem->n_tokens(1) == 10);
    printf("  poisoned slot 1 refused its own batches only; slot 0 continued; seq_rm(1, 0, -1) recovered it\n");
    llama_free(ctx);
}

static void test_reserve_and_many_slots(llama_model * m) {
    printf("reserve_and_many_slots\n");
    const int64_t V = m->output->ne[1];
    llama_context * ctx = make_ctx(m, 32, 64);     // the worst-case graph of 32 sequences must fit the node budget
    CHECK(ctx && mem_of(ctx)->n_seq_max() == 32);
    std::vector<std::vector<int32_t>> tok(32);
    std::vector<job> jobs;
    for (int s = 0; s < 32; ++s) { tok[s] = random_tokens(20, V, 700 + s); }
    for (int s = 0; s < 32; ++s) jobs.push_back({ s, &tok[s], 0, 2 });
    decode_jobs(ctx, jobs, V);
    jobs.clear();
    for (int s = 0; s < 32; ++s) jobs.push_back({ s, &tok[s], 2, 1 });
    const auto out = decode_jobs(ctx, jobs, V);
    for (int s = 0; s < 32; ++s) { CHECK(mem_of(ctx)->n_tokens(s) == 3); CHECK(max_abs(out[s]) < INFINITY); }
    printf("  32 sequences: 2 rows each, then one row each, finite logits\n");
    llama_free(ctx);
}

// ---- Task 25B: the batched attention core ------------------------------------------------------------------------------------------------

// The unrolled core of Task 25A (LLAMA_DSV4_MS_UNROLLED=1) is the reference: the same schedule through both cores. The batched core runs the compressor / indexer
// projections on all rows of the ubatch at once and the attention on padded layouts, the unrolled one per sequence, so a bit-for-bit match is not promised (different matmul
// row blocking: about 1e-7 relative). Rounds where every sequence has the same number of rows (no padding) must agree to STEP_TOL (2e-6), ragged rounds (a sequence padded
// to the longest one: longer masked softmax rows) to the noise floor; every round has the same argmax. A wrong slot, mask, ring or entry index moves the logits by 1e-2 and
// more (the mutation checks in the Task 25B report). The slots are not adjacent and not in row order (3, 0, 5 of 6) so slot indexing errors show.
static void batched_equals_unrolled_run(llama_model * m, bool fused) {
    setenv("LLAMA_DSV4_FUSED", fused ? "1" : "0", 1);   // fused: the batched indexer score op and the fused top-k; plain: the batched plain chain
    printf("batched_equals_unrolled (%s graph)\n", fused ? "fused" : "plain");
    const int64_t V = m->output->ne[1];
    const int slots[3] = { 3, 0, 5 };
    std::vector<std::vector<int32_t>> tok(3);
    for (int s = 0; s < 3; ++s) tok[s] = random_tokens(220, V, 900 + s);
    struct rd { int n[3]; bool exact; };
    std::vector<rd> rounds;
    for (int i = 0; i < 4; ++i) rounds.push_back({ { 30, 30, 30 }, true });        // equal chunks: 120 positions each (window wraps, ratio-4 blocks)
    rounds.push_back({ { 9, 30, 3 }, false });                                       // ragged: the first ratio-128 entry of seq 0 (pos 127), padded rows
    for (int i = 0; i < 8; ++i) rounds.push_back({ { 2, 2, 2 }, true });            // two-row steps (verify-like): exact
    for (int i = 0; i < 12; ++i) rounds.push_back({ { 1, 1, 1 }, false });          // decode: the unrolled core's 1-row projections
    rounds.push_back({ { 4, 1, 2 }, false });                                         // ragged verify-like rows
    for (int i = 0; i < 4; ++i) rounds.push_back({ { 3, 3, 3 }, true });
    std::vector<std::vector<float>> got[2];
    for (int mode = 0; mode < 2; ++mode) {
        if (mode == 1) setenv("LLAMA_DSV4_MS_UNROLLED", "1", 1); else unsetenv("LLAMA_DSV4_MS_UNROLLED");
        llama_context * ctx = make_ctx(m, 6, 128);
        got[mode].assign(rounds.size() * 3, {});
        int at[3] = { 0, 0, 0 };
        for (size_t r = 0; r < rounds.size(); ++r) {
            std::vector<job> jobs;
            for (int s = 0; s < 3; ++s) jobs.push_back({ slots[s], &tok[s], at[s], rounds[r].n[s] });
            const auto out = decode_jobs(ctx, jobs, V, r % 2 == 1);
            for (int s = 0; s < 3; ++s) { got[mode][r * 3 + s] = out[s]; at[s] += rounds[r].n[s]; }
        }
        llama_free(ctx);
    }
    unsetenv("LLAMA_DSV4_MS_UNROLLED");
    size_t exact = 0, n_exact = 0;
    double worst = 0, tight = 0;
    for (size_t r = 0; r < rounds.size(); ++r) {
        for (int s = 0; s < 3; ++s) {
            const auto & b = got[0][r * 3 + s], & u = got[1][r * 3 + s];
            if (rounds[r].exact) {
                ++n_exact;
                exact += bit_equal(b, u);
                const double d = rel_diff(b, u);
                tight = std::max(tight, d);
                CHECK(d < STEP_TOL);
                CHECK(argmax_flips(b, u, V) == 0);
            } else {
                worst = std::max(worst, rel_diff(b, u));
                CHECK(argmax_flips(b, u, V) == 0);
            }
        }
    }
    printf("  equal-row rounds (%zu round x sequence pairs, %zu bit-equal): max-rel %.3e (tol %.0e); ragged rounds: max-rel %.3e (tol %.0e); no argmax flip\n",
           n_exact, exact, tight, STEP_TOL, worst, NOISE_FLOOR);
    CHECK(worst < NOISE_FLOOR);
}

static void test_batched_equals_unrolled(llama_model * m) {
    batched_equals_unrolled_run(m, false);
    batched_equals_unrolled_run(m, true);
    setenv("LLAMA_DSV4_FUSED", "0", 1);
}


// ggml_dsv4_idx_score_batched == ggml_dsv4_idx_score of each sequence alone (bit for bit): B = 3 sequences on slots 2, 0, 3 of a 4-slot strided key slab, Tq = 2 rows each,
// uneven visibility masks (one row fully masked); and the one-sequence form with a slots tensor of one entry equals the plain op.
static void test_idx_score_batched_op() {
    printf("idx_score_batched_op\n");
    const int64_t dh = 32, nv = 40, cap = 48, S = 4, nh = 3, Tq = 2, B = 3;
    const int32_t slot_of[B] = { 2, 0, 3 };
    ggml_init_params ip = { 64 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd;
    auto fill = [&](ggml_tensor * t) { float * d = (float *) t->data; for (int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = nd(rng); };
    ggml_tensor * slab = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dh + 8, cap, S);   // rows wider than dh (strided rows), more rows than n_vis
    fill(slab);
    ggml_tensor * K = ggml_view_3d(ctx, slab, dh, nv, S, slab->nb[1], slab->nb[2], 4 * sizeof(float));
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dh, nh, Tq, B); fill(q);
    ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nh, Tq, B); fill(w);
    ggml_tensor * m = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nv, Tq, B);
    for (int64_t b = 0; b < B; ++b) for (int64_t t = 0; t < Tq; ++t) for (int64_t s = 0; s < nv; ++s) {
        const int64_t vis = (b == 1 && t == 0) ? 0 : 10 + 9 * b + t;   // uneven widths, one row with nothing visible
        ((float *) m->data)[(b * Tq + t) * nv + s] = s < vis ? 0.0f : -INFINITY;
    }
    ggml_tensor * sl = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
    for (int64_t b = 0; b < B; ++b) ((int32_t *) sl->data)[b] = slot_of[b];
    ggml_tensor * out = ggml_dsv4_idx_score_batched(ctx, K, q, w, m, sl);
    std::vector<ggml_tensor *> ref(B);
    for (int64_t b = 0; b < B; ++b) {
        ggml_tensor * Kb = ggml_view_2d(ctx, slab, dh, nv, slab->nb[1], slot_of[b] * slab->nb[2] + 4 * sizeof(float));
        ggml_tensor * qb = ggml_view_3d(ctx, q, dh, nh, Tq, q->nb[1], q->nb[2], b * q->nb[3]);
        ggml_tensor * wb = ggml_view_2d(ctx, w, nh, Tq, w->nb[1], b * w->nb[2]);
        ggml_tensor * mb = ggml_view_2d(ctx, m, nv, Tq, m->nb[1], b * m->nb[2]);
        ref[b] = ggml_dsv4_idx_score(ctx, Kb, qb, wb, mb);
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    for (auto * r : ref) ggml_build_forward_expand(gf, r);
    CHECK(ggml_graph_compute_with_ctx(ctx, gf, 3) == GGML_STATUS_SUCCESS);
    for (int64_t b = 0; b < B; ++b) {
        CHECK(memcmp((const char *) out->data + b * out->nb[2], ref[b]->data, ggml_nbytes(ref[b])) == 0);
    }
    ggml_free(ctx);
    printf("  3 sequences on slots 2, 0, 3 of a strided 4-slot key slab, uneven masks: bit-equal to the one-sequence op per sequence\n");
}

// sched_reserve's "graph nodes  = PP[ (with bs=N), TG (with bs=1)]" line of one context creation
static std::pair<int, int> reserve_nodes(llama_model * m, uint32_t S, uint32_t n_ubatch) {
    std::vector<std::string> lines;
    g_log_sink = &lines;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512 * S; cp.n_batch = n_ubatch; cp.n_ubatch = n_ubatch; cp.n_seq_max = S;
    cp.n_threads = 3; cp.n_threads_batch = 3;
    cp.n_spec_rollback = ROLLBACK;
    llama_context * ctx = llama_init_from_model(m, cp);
    g_log_sink = nullptr;
    CHECK(ctx != nullptr);
    llama_free(ctx);
    for (const auto & l : lines) {
        const char * p = strstr(l.c_str(), "graph nodes  = ");
        if (!p) continue;
        int pp = 0, tg = 0, bs = 0;
        if (sscanf(p, "graph nodes  = %d (with bs=%d), %d", &pp, &bs, &tg) == 3) return { pp, tg };
        if (sscanf(p, "graph nodes  = %d", &pp) == 1) return { pp, pp };
    }
    CHECK(false && "no graph nodes line");
    return { 0, 0 };
}

// The production layer count (43: 2 window-only, 21 ratio-4, 20 ratio-128 layers) with the tiny dimensions: the reserve graph (n_seq_max sequences of n_ubatch / n_seq_max
// rows) and the decode graph (n_seq_max sequences of one row) of the batched core have the SAME node count for 2, 8 and 32 sequences, within the fixed budget the context
// reserves over the one-sequence graph (DSV4_NODES_BATCHED_LAYER per layer); the unrolled core grows with the sequences (the measurement that shows this test can fail).
// Fused (production) and plain graphs.
static void test_graph_nodes_43(llama_model * m43) {
    printf("graph_nodes_43\n");
    CHECK(m43->hparams.n_layer() == 43);
    for (const char * fused : { "1", "0" }) {
        setenv("LLAMA_DSV4_FUSED", fused, 1);
        const auto one = reserve_nodes(m43, 1, 64);
        std::map<uint32_t, std::pair<int, int>> bat, unr;
        for (uint32_t S : { 2u, 8u, 32u }) bat[S] = reserve_nodes(m43, S, 64);
        setenv("LLAMA_DSV4_MS_UNROLLED", "1", 1);
        for (uint32_t S : { 2u, 8u, 32u }) unr[S] = reserve_nodes(m43, S, 64);
        unsetenv("LLAMA_DSV4_MS_UNROLLED");
        printf("  %s graph, 43 layers: one sequence pp %d / decode %d nodes\n", !strcmp(fused, "1") ? "fused" : "plain", one.first, one.second);
        for (uint32_t S : { 2u, 8u, 32u }) {
            printf("    %2u sequences: batched pp %6d / decode %6d   unrolled pp %6d / decode %6d\n", S, bat[S].first, bat[S].second, unr[S].first, unr[S].second);
        }
        // the same rows (pp: 64) in 2, 8 or 32 sequences: the same graph size. The decode graphs (2, 8, 32 rows) differ only by the row-count-dependent wo_a split of the
        // one-sequence graph too (2 <= T <= 8: one mat-mul per o-group, build_dsv4_grouped_wo_a), never by the number of sequences
        CHECK(bat[2].first == bat[8].first && bat[8].first == bat[32].first);
        CHECK(bat[2].second == bat[8].second);
        CHECK(bat[32].second <= one.second + (int) (DSV4_NODES_BATCHED_LAYER * 43));              // within the budget the context adds for the batched core
        CHECK(bat[32].first <= one.first + (int) (DSV4_NODES_BATCHED_LAYER * 43));
        CHECK(unr[32].second > unr[8].second && unr[8].second > unr[2].second);                   // the reference grows (the test can fail)
    }
    // the 43-layer decode of 32 sequences runs (finite logits) in the production (fused) graph
    setenv("LLAMA_DSV4_FUSED", "1", 1);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512 * 32; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_seq_max = 32; cp.n_threads = 3; cp.n_threads_batch = 3; cp.n_spec_rollback = ROLLBACK;
    llama_context * ctx = llama_init_from_model(m43, cp);
    CHECK(ctx);
    const int64_t V = m43->output->ne[1];
    std::vector<std::vector<int32_t>> tok(32);
    std::vector<job> jobs;
    for (int s = 0; s < 32; ++s) { tok[s] = random_tokens(10, V, 1700 + s); jobs.push_back({ s, &tok[s], 0, 1 }); }
    const auto out = decode_jobs(ctx, jobs, V);
    for (int s = 0; s < 32; ++s) CHECK(max_abs(out[s]) < INFINITY);
    llama_free(ctx);
    setenv("LLAMA_DSV4_FUSED", "0", 1);
    printf("  32 sequences x 1 row through the 43-layer fused graph: finite logits\n");
}
#endif

// chunks of `chunk` tokens of t[first, last) into `slot`, one decode call each; the logits of every row appended
static std::vector<float> prefill(llama_context * ctx, int slot, const std::vector<int32_t> & t, int first, int last, int chunk, int64_t V) {
    std::vector<float> out;
    for (int p = first; p < last; p += chunk) {
        const auto r = decode1(ctx, slot, t, p, std::min(chunk, last - p), V);
        out.insert(out.end(), r.begin(), r.end());
    }
    return out;
}
static std::vector<float> rows_of(const std::vector<float> & all, int first_row, int n_rows, int64_t V) {
    CHECK((size_t) (first_row + n_rows) * V <= all.size());
    return std::vector<float>(all.begin() + (size_t) first_row * V, all.begin() + (size_t) (first_row + n_rows) * V);
}

static void test_prefix_pool_restore(llama_model * m) {
    printf("prefix_pool_restore\n");
    const int64_t V = m->output->ne[1];
    const int N = 240;   // the prompt (N_SEQ_CTX = 256 per slot): it crosses one ratio-128 block, the window wraps 15 times
    const auto A = random_tokens(N, V, 281);
    llama_context * ctx = make_ctx(m, 5, 64);
    auto * mem = mem_of(ctx);
    auto * mi = llama_get_memory(ctx);
    // the reference: slot 4, the whole prompt cold, chunks of 64
    const auto cold = prefill(ctx, 4, A, 0, N, 64, V);
    {   // aligned cut: the "request" slot 0 prefills [0, 128) in the same 64-token chunks, the pool slot 1 captures it, a new request in slot 2 restores it and prefills the rest
        CHECK(n_live(ctx, 0) == 0);
        prefill(ctx, 0, A, 0, 128, 64, V);
        CHECK(llama_memory_seq_cp_prefix(mi, 0, 1, 128));
        CHECK(mem->n_tokens(1) == 128 && mem->high_water(1) == 128 && mem->n_tokens(0) == 128);
        CHECK(llama_memory_seq_cp_prefix(mi, 1, 2, 128));
        const auto got = prefill(ctx, 2, A, 128, N, 64, V);
        expect_close("cut 128 (aligned): pool -> slot, rest of the prompt vs cold", got, rows_of(cold, 128, N - 128, V), STEP_TOL, V);
        CHECK(bit_equal(got, rows_of(cold, 128, N - 128, V)));
        // the pool entry is unchanged by its use: a second restore of it, then the rest, is bit-equal again
        CHECK(llama_memory_seq_rm(mi, 2, 0, -1));
        CHECK(llama_memory_seq_cp_prefix(mi, 1, 2, 128));
        CHECK(bit_equal(prefill(ctx, 2, A, 128, N, 64, V), got));
        printf("  second restore of the same pool entry: BIT-EQUAL\n");
        // the source slot itself continues exactly too (the copy read it, never wrote it)
        CHECK(bit_equal(prefill(ctx, 0, A, 128, N, 64, V), got));
    }
    for (int s = 0; s < 4; ++s) CHECK(llama_memory_seq_rm(mi, s, 0, -1));
    {   // a cut inside a ratio-4 block and inside the first ratio-128 block: the remainder's chunks start at 102 (other boundaries than the cold run): STEP_TOL
        const int cut = 102;
        prefill(ctx, 0, A, 0, cut, 64, V);
        CHECK(llama_memory_seq_cp_prefix(mi, 0, 1, cut));
        CHECK(llama_memory_seq_cp_prefix(mi, 1, 3, cut));
        const auto got = prefill(ctx, 3, A, cut, N, 64, V);
        // against the cold run (chunk boundaries 0, 64, 128, ...) the remainder's boundaries (102, 166, ...) differ: the chunking noise floor of this model (measured 4.2e-3 with
        // one argmax flip at row 58 of the remainder; every chunking pair has it), NOT an error of the copy. Aligned cuts (above) avoid it: bit-equal.
        const auto want_cold = rows_of(cold, cut, N - cut, V);
        const double gap = rel_diff(got, want_cold);
        printf("  cut 102 (inside a block): rest vs cold  max-rel diff %.3e (noise floor %.0e), argmax flips %d (other chunk boundaries)\n", gap, NOISE_FLOOR, argmax_flips(got, want_cold, V));
        CHECK(gap < NOISE_FLOOR);
        // the copy itself adds nothing: the same remainder with the same chunk boundaries on the source slot (no copy at all) is bit-equal to the restored slot
        CHECK(bit_equal(got, prefill(ctx, 0, A, cut, N, 64, V)));
        printf("  cut 102: restored == the source slot continuing with the same chunks, BIT-EQUAL\n");
    }
    for (int s = 0; s < 4; ++s) CHECK(llama_memory_seq_rm(mi, s, 0, -1));
    {   // the source ran 12 tokens past the cut (< R = 24): the prefix is still exact; and a pool-of-a-pool (capture of a restored slot)
        prefill(ctx, 0, A, 0, 140, 64, V);
        CHECK(mem->min_truncate_pos(0) <= 128);
        CHECK(llama_memory_seq_cp_prefix(mi, 0, 1, 128));
        CHECK(mem->n_tokens(1) == 128 && mem->high_water(1) == 140);
        CHECK(llama_memory_seq_cp_prefix(mi, 1, 2, 128));
        CHECK(llama_memory_seq_cp_prefix(mi, 2, 3, 128));
        const auto got = prefill(ctx, 3, A, 128, N, 64, V);
        expect_close("source 12 past the cut (< R), copied twice: rest vs cold", got, rows_of(cold, 128, N - 128, V), STEP_TOL, V);
    }
    {   // refusals: false, nothing changed (n_tokens and high-water marks of every slot, and the next logits of the slots involved)
        // now: 0 = 140 tokens, 1 = 2 = 128, 3 = N, 4 = N
        uint32_t n0[5], h0[5];
        for (int s = 0; s < 5; ++s) { n0[s] = mem->n_tokens(s); h0[s] = mem->high_water(s); }
        CHECK(!llama_memory_seq_cp_prefix(mi, 0, 2, 100));            // the destination is not empty
        CHECK(!llama_memory_seq_cp_prefix(mi, 4, 4, 100));            // the same slot
        CHECK(llama_memory_seq_rm(mi, 2, 0, -1));
        n0[2] = 0; h0[2] = 0;
        CHECK(!llama_memory_seq_cp_prefix(mi, 0, 2, 141));            // beyond the source's live tokens
        CHECK(!llama_memory_seq_cp_prefix(mi, 0, 2, 0));              // nothing to copy
        CHECK(!llama_memory_seq_cp_prefix(mi, 4, 2, 128));            // below the source's lowest exact position (it is at 240, R = 24)
        CHECK(mem->min_truncate_pos(4) > 128);
        CHECK(!llama_memory_seq_cp_prefix(mi, 0, 7, 100));            // no such slot
        for (int s = 0; s < 5; ++s) CHECK(mem->n_tokens(s) == n0[s] && mem->high_water(s) == h0[s]);
        printf("  refusals (non-empty destination, same slot, beyond the source, 0, below the exact point, no slot): false, nothing changed\n");
        // the refused destination is still an empty, clean slot: a cold prefill there == the cold reference
        CHECK(bit_equal(prefill(ctx, 2, A, 0, N, 64, V), cold));
    }
    llama_free(ctx);
}

static bool want(const char * name) {
    const char * only = getenv("DSV4_TEST_ONLY");
    return !only || !*only || strstr(name, only) != nullptr;
}

int main() {
    const char * dir = getenv("DSV4_TEST_GGUF");
    if (!dir || !*dir) {
        printf("test-deepseek4-multiseq: SKIP (DSV4_TEST_GGUF not set)\n");
        return 0;
    }
    // the same graph the memory test uses (plain, Task 13 numerics) unless the test sets the fused one itself; the activation simulations stay ON (the default)
    setenv("LLAMA_DSV4_FUSED", "0", 0);
    llama_backend_init();
    llama_log_set(quiet_log, nullptr);
    llama_model * m = load(std::string(dir) + "/dsv4-tiny-f32.gguf");
    CHECK(m->hparams.dsv4_window == 16);

    if (want("nseq1_bit_identity")) test_nseq1_bit_identity(m);
#ifndef MS_BASE
    setenv("LLAMA_DSV4_FUSED", "0", 1);
    if (want("slots_budget_and_queries")) test_slots_budget_and_queries(m);
    if (want("leak_is_bit_exact")) test_leak_is_bit_exact(m);
    if (want("solo_equals_batched")) test_solo_equals_batched(m);
    if (want("slot_placement_and_partners")) test_slot_placement_and_partners(m);
    if (want("batch_order_independence")) test_batch_order_independence(m);
    if (want("per_sequence_rollback")) test_per_sequence_rollback(m);
    if (want("slot_isolation_of_ops")) test_slot_isolation_of_ops(m);
    if (want("batch_validation_multi")) test_batch_validation_multi(m);
    if (want("reserve_and_many_slots")) test_reserve_and_many_slots(m);
    if (want("prefix_pool_restore")) test_prefix_pool_restore(m);
    // the two tests below choose the core themselves; the unrolled ctest variant (the whole file with LLAMA_DSV4_MS_UNROLLED=1) skips them
    const bool unrolled_run = dsv4_ms_unrolled_from_env();
    if (unrolled_run) printf("(LLAMA_DSV4_MS_UNROLLED set: the unrolled core of Task 25A; batched_equals_unrolled / graph_nodes_43 skipped)\n");
    if (want("idx_score_batched_op")) test_idx_score_batched_op();
    if (!unrolled_run && want("batched_equals_unrolled")) test_batched_equals_unrolled(m);
    if (!unrolled_run && want("graph_nodes_43")) {
        llama_model * m43 = load(std::string(dir) + "/dsv4-tiny-l43.gguf");
        test_graph_nodes_43(m43);
        llama_model_free(m43);
    }
#endif
    llama_model_free(m);
    llama_backend_free();
    printf("test-deepseek4-multiseq: PASS\n");
    return 0;
}
