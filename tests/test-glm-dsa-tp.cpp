// GLM-5.3 (glm-dsa) tensor parallelism, graph level (Task 2): three loopback ranks (one thread each, CPU backend, each with its
// own model loaded through the TP shard loader and its own context) run the SAME decode calls; rank 0's logits must equal the
// single-process path.
//
// What "equal" means. The v1 default wire is F32 (R9, tp_config::wire_f32); F16 stays selectable (spec 2.2) and rounds every partial
// (relative 2^-11 per element, 24 times in the 4-layer fixture), so F16 logits cannot match the single process at 1e-5. The
// graph math (head split, kv_b layout, KDA state split, expert FF split, reduction placement) is therefore proven with the F32
// wire (the default: same protocol, no rounding), where the only difference to the single process is
// the summation order of the partial dot products (measured below, ~1e-7). The F16-wire error is measured and printed, with a
// loose sanity bound, because that is what the cluster runs.
//
// Parts (tiny synthetic model: always; 4-layer fixture: GLM_DSA_TEST_GGUF, e.g. /tmp/glm-dsa-4l-f32.gguf):
//   [1] test_tp_logits_equal_single      16-token prompt, per-row logits, F32 wire (1e-5) and F16 wire (measured)
//   [2] test_tp_decode_and_multi_ubatch  prefill + 16 single-token decodes; 8+8, 10+6, 4x4 ubatch splits; per-rank state sizes
//   [3] test_tp_graph_reuse              decode steps inside one n_kv padding block reuse the cached graph (custom-op userdata valid)
//   [4] test_nodes_count                 exactly 2 all-reduce nodes per layer + 1 embed broadcast + 1 all-gather
//   [5] test_kda_state_sized_per_rank    recurrent state bytes per rank = the rank's share of the single-process state
//   [6] test_replicated_choices_agree    LLAMA_TP_CHECK=1: hidden, router top-k and indexer top-k hashes agree on every token;
//                                        a corrupted hash is DETECTED (negative control)
//   [7] test_identity_config_n_ranks_1   TP config with one rank == the single-process graph
//   [8] test_overflow_fails_cleanly      an F16 overflow fails decode on every rank, nothing hangs
//   [9] skewed shares                    0.5 / 0.3 / 0.2 instead of thirds
//   [10] test_local_failure_aborts_peers_fast  a failure outside a collective on one rank fails the others within 250 ms (not at the 5 s timeout)
//   [1b] F16 wire still works (error printed)
#include <atomic>
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include "../src/llama-arch.h"
#include "../src/llama-context.h"
#include "../src/llama-graph.h"
#include "../src/llama-model.h"
#include "../src/llama-tp-ops.h"
#include "../src/llama-tp-shard.h"
#include "../src/llama-tp.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); fflush(stderr); _exit(1); } } while (0)

static int g_nt = 2; // compute threads per rank (3 ranks + their spin-waiting must not starve each other)

// ---------------------------------------------------------------------------------------------------------------------
// tiny synthetic model: the test-glm-dsa-decode layout with 12 heads (6 granules of 2: 3 ranks get 4 heads each, skewed 0.5/0.3/0.2 gets 6/4/2) -- layers 0-2 dense, 3 DSA, 4 KDA + MoE
// ---------------------------------------------------------------------------------------------------------------------
struct dims {
    uint32_t n_layer, n_embd, n_head, kda_head, topk, idx_heads, idx_dim, pool, n_expert, n_used, n_shared, n_dense_lead,
             n_ff_exp, n_ff, d_conv, n_lora_kv, n_lora_q, head_k, head_v, vocab;
};
static const dims TINY = { 5, 64, 12, 16, 32, 2, 8, 4, 6, 2, 1, 3, 24, 48, 4, 12, 24, 16, 16, 32 };

static gguf_context * make_kv(const dims & d) {
    gguf_context * g = gguf_init_empty();
    auto u32 = [&](const char * k, uint32_t v) { gguf_set_val_u32(g, k, v); };
    gguf_set_val_str(g, "general.architecture", "glm-dsa");
    u32("glm-dsa.block_count", d.n_layer);
    u32("glm-dsa.context_length", 202752);
    u32("glm-dsa.embedding_length", d.n_embd);
    u32("glm-dsa.attention.head_count", d.n_head);
    gguf_set_val_f32(g, "glm-dsa.attention.layer_norm_rms_epsilon", 1e-5f);
    u32("glm-dsa.kda.head_dim", d.kda_head);
    u32("glm-dsa.attention.index_topk", d.topk);
    u32("glm-dsa.mhc.hc_mult", 4);
    u32("glm-dsa.mhc.sinkhorn_iters", 20);
    gguf_set_val_f32(g, "glm-dsa.mhc.eps", 1e-6f);
    u32("glm-dsa.attention.indexer.head_count", d.idx_heads);
    u32("glm-dsa.attention.indexer.key_length", d.idx_dim);
    u32("glm-dsa.attention.indexer.pool_size", d.pool);
    u32("glm-dsa.expert_count", d.n_expert);
    u32("glm-dsa.expert_used_count", d.n_used);
    u32("glm-dsa.expert_shared_count", d.n_shared);
    gguf_set_val_f32(g, "glm-dsa.expert_weights_scale", 2.5f);
    u32("glm-dsa.leading_dense_block_count", d.n_dense_lead);
    u32("glm-dsa.expert_feed_forward_length", d.n_ff_exp);
    u32("glm-dsa.feed_forward_length", d.n_ff);
    u32("glm-dsa.ssm.conv_kernel", d.d_conv);
    u32("glm-dsa.attention.kv_lora_rank", d.n_lora_kv);
    u32("glm-dsa.attention.q_lora_rank", d.n_lora_q);
    u32("glm-dsa.attention.key_length", d.head_k);
    u32("glm-dsa.attention.value_length", d.head_v);
    u32("glm-dsa.vocab_size", d.vocab);
    gguf_set_val_str(g, "tokenizer.ggml.model", "none");
    return g;
}

struct tensor_spec { std::string name; std::vector<int64_t> ne; int kind; }; // kind: 0 random, 1 ones (norms), 2 negative (A)

static std::vector<tensor_spec> tensor_specs(const dims & d) {
    const LLM_TN tn(LLM_ARCH_GLM_DSA);
    std::vector<tensor_spec> v;
    auto add = [&](const std::string & n, std::vector<int64_t> ne, int kind = 0) { v.push_back({ n, std::move(ne), kind }); };
    const int64_t E = d.n_embd, H = d.n_head, di = (int64_t) d.kda_head * H, hc_mix = 6 * 4;
    add(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { E, d.vocab });
    add(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { E }, 1);
    add(tn(LLM_TENSOR_OUTPUT, "weight"), { E, d.vocab });
    for (uint32_t i = 0; i < d.n_layer; ++i) {
        const bool dsa = i % 4 == 3;
        add(tn(LLM_TENSOR_ATTN_NORM, "weight", i), { E }, 1);
        add(tn(LLM_TENSOR_FFN_NORM,  "weight", i), { E }, 1);
        add(tn(LLM_TENSOR_HC_ATTN_FN,    i), { 4 * E, hc_mix });
        add(tn(LLM_TENSOR_HC_ATTN_BASE,  i), { hc_mix });
        add(tn(LLM_TENSOR_HC_ATTN_SCALE, i), { 3 }, 1);
        add(tn(LLM_TENSOR_HC_FFN_FN,     i), { 4 * E, hc_mix });
        add(tn(LLM_TENSOR_HC_FFN_BASE,   i), { hc_mix });
        add(tn(LLM_TENSOR_HC_FFN_SCALE,  i), { 3 }, 1);
        if (dsa) {
            add(tn(LLM_TENSOR_ATTN_Q_A,        "weight", i), { E, d.n_lora_q });
            add(tn(LLM_TENSOR_ATTN_Q_A_NORM,   "weight", i), { d.n_lora_q }, 1);
            add(tn(LLM_TENSOR_ATTN_Q_B,        "weight", i), { d.n_lora_q, H * d.head_k });
            add(tn(LLM_TENSOR_ATTN_KV_A_MQA,   "weight", i), { E, d.n_lora_kv });
            add(tn(LLM_TENSOR_ATTN_KV_A_NORM,  "weight", i), { d.n_lora_kv }, 1);
            add(tn(LLM_TENSOR_ATTN_KV_B,       "weight", i), { d.n_lora_kv, H * (d.head_k + d.head_v) });
            add(tn(LLM_TENSOR_ATTN_OUT,        "weight", i), { H * d.head_v, E });
            add(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), { d.n_lora_q, (int64_t) d.idx_heads * d.idx_dim });
            add(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), { E, d.idx_dim });
            add(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), { d.idx_dim }, 1);
            add(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), { d.idx_dim });
            add(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), { E, d.idx_heads });
            add(tn(LLM_TENSOR_INDEXER_KPOOL_APE,  i), { d.idx_dim, d.pool });
            add(tn(LLM_TENSOR_INDEXER_KPOOL_GATE, i), { E, d.idx_dim });
        } else {
            add(tn(LLM_TENSOR_SSM_CONV1D_Q, "weight", i), { d.d_conv, 1, di, 1 });
            add(tn(LLM_TENSOR_SSM_CONV1D_K, "weight", i), { d.d_conv, 1, di, 1 });
            add(tn(LLM_TENSOR_SSM_CONV1D_V, "weight", i), { d.d_conv, 1, di, 1 });
            add(tn(LLM_TENSOR_ATTN_Q, "weight", i), { E, di });
            add(tn(LLM_TENSOR_ATTN_K, "weight", i), { E, di });
            add(tn(LLM_TENSOR_ATTN_V, "weight", i), { E, di });
            add(tn(LLM_TENSOR_SSM_F_A,  "weight", i), { E, d.kda_head });
            add(tn(LLM_TENSOR_SSM_F_B,  "weight", i), { d.kda_head, di });
            add(tn(LLM_TENSOR_SSM_BETA, "weight", i), { E, H });
            add(tn(LLM_TENSOR_SSM_A, i), { 1, H, 1, 1 }, 2);
            add(tn(LLM_TENSOR_SSM_DT, "bias", i), { di });
            add(tn(LLM_TENSOR_SSM_G_A,  "weight", i), { E, d.kda_head });
            add(tn(LLM_TENSOR_SSM_G_B,  "weight", i), { d.kda_head, di });
            add(tn(LLM_TENSOR_SSM_NORM, "weight", i), { d.kda_head }, 1);
            add(tn(LLM_TENSOR_ATTN_OUT, "weight", i), { di, E });
        }
        if (i < d.n_dense_lead) {
            add(tn(LLM_TENSOR_FFN_GATE, "weight", i), { E, d.n_ff });
            add(tn(LLM_TENSOR_FFN_DOWN, "weight", i), { d.n_ff, E });
            add(tn(LLM_TENSOR_FFN_UP,   "weight", i), { E, d.n_ff });
        } else {
            add(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), { E, d.n_expert });
            add(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), { d.n_expert });
            add(tn(LLM_TENSOR_FFN_GATE_EXPS,   "weight", i), { E, d.n_ff_exp, d.n_expert });
            add(tn(LLM_TENSOR_FFN_DOWN_EXPS,   "weight", i), { d.n_ff_exp, E, d.n_expert });
            add(tn(LLM_TENSOR_FFN_UP_EXPS,     "weight", i), { E, d.n_ff_exp, d.n_expert });
            add(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), { E, (int64_t) d.n_ff_exp * d.n_shared });
            add(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), { (int64_t) d.n_ff_exp * d.n_shared, E });
            add(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), { E, (int64_t) d.n_ff_exp * d.n_shared });
        }
    }
    return v;
}

static std::string write_tiny_gguf(const char * name) {
    const auto specs = tensor_specs(TINY);
    gguf_context * g = make_kv(TINY);
    size_t bytes = 0;
    for (const auto & s : specs) { int64_t n = 1; for (auto x : s.ne) n *= x; bytes += n * 4 + 256; }
    ggml_init_params ip = { bytes + 64u * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    CHECK(ctx);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 0.1f);
    for (const auto & s : specs) {
        ggml_tensor * t = ggml_new_tensor(ctx, GGML_TYPE_F32, (int) s.ne.size(), s.ne.data());
        ggml_set_name(t, s.name.c_str());
        float * p = (float *) t->data;
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            p[i] = s.kind == 1 ? 1.0f : s.kind == 2 ? -0.5f : nd(rng);
        }
        gguf_add_tensor(g, t);
    }
    const std::string path = std::string("/tmp/") + name;
    CHECK(gguf_write_to_file(g, path.c_str(), false));
    gguf_free(g);
    ggml_free(ctx);
    return path;
}

// ---------------------------------------------------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------------------------------------------------
struct batch_in {
    std::vector<llama_token> tok;
    std::vector<llama_pos>   pos;
    std::vector<int32_t>          n_seq;
    std::vector<llama_seq_id> seq;
    std::vector<llama_seq_id *> seq_ptr;
    std::vector<int8_t>           logits;
    llama_batch b;
    batch_in(const std::vector<llama_token> & t, int first, int n) {
        tok.assign(t.begin() + first, t.begin() + first + n);
        pos.resize(n); n_seq.assign(n, 1); seq.assign(n, 0); seq_ptr.resize(n); logits.assign(n, 1);
        for (int i = 0; i < n; ++i) { pos[i] = first + i; seq_ptr[i] = &seq[i]; }
        b = { n, tok.data(), nullptr, pos.data(), n_seq.data(), seq_ptr.data(), logits.data() };
    }
};

static bool g_tp_split = false; // make_ctx: build prefill ubatches as two overlapped half-batches (llama_context_params::tp_split_ubatch)
static llama_context * make_ctx(llama_model * model, uint32_t n_ctx, uint32_t n_batch, uint32_t n_ubatch) {
    llama_context_params cp = llama_context_default_params();
    cp.tp_split_ubatch = g_tp_split;
    cp.n_ctx = n_ctx; cp.n_batch = n_batch; cp.n_ubatch = n_ubatch; cp.n_seq_max = 1;
    cp.n_threads = g_nt; cp.n_threads_batch = g_nt;
    return llama_init_from_model(model, cp);
}

static std::vector<float> row(llama_context * ctx, int i, int V) {
    const float * p = llama_get_logits_ith(ctx, i);
    CHECK(p);
    return std::vector<float>(p, p + V);
}
static double max_abs(const std::vector<float> & a) { double m = 0; for (float x : a) m = std::max(m, (double) std::fabs(x)); return m; }
// max |a - b| / max |b|
static double rel(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) { CHECK(std::isfinite(a[i])); m = std::max(m, (double) std::fabs(a[i] - b[i])); }
    return m / max_abs(b);
}
static int argmax(const std::vector<float> & a) { return (int) (std::max_element(a.begin(), a.end()) - a.begin()); }
static std::vector<llama_token> random_tokens(int n, int vocab, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<llama_token> t(n);
    for (auto & x : t) x = (llama_token) (rng() % vocab);
    return t;
}
static void clear_mem(llama_context * ctx) { llama_memory_clear(llama_get_memory(ctx), true); }
static int dec(llama_context * ctx, const std::vector<llama_token> & t, int first, int n) {
    batch_in b(t, first, n);
    return llama_decode(ctx, b.b);
}
static int n_vocab_of(llama_model * m) { return (int) llama_vocab_n_tokens(llama_model_get_vocab(m)); }

// single-process reference: logits of every position of a single pass over t[0..L)
static std::vector<std::vector<float>> full_pass(llama_context * ctx, const std::vector<llama_token> & t, int L, int V) {
    clear_mem(ctx);
    CHECK(dec(ctx, t, 0, L) == 0);
    std::vector<std::vector<float>> r;
    for (int i = 0; i < L; ++i) r.push_back(row(ctx, i, V));
    return r;
}

// ---------------------------------------------------------------------------------------------------------------------
// the rig: n loopback ranks, one model + comm each (a context is made per test)
// ---------------------------------------------------------------------------------------------------------------------
struct rank_slot {
    std::unique_ptr<tp_comm> comm;
    tp_model_config          cfg;
    llama_model *       model = nullptr;
    llama_context *     ctx   = nullptr;
};
struct rig {
    int                    n = 0;
    std::vector<double>    shares;
    std::vector<rank_slot> r;
    std::string            path;
};

// watchdog: a hung collective must fail the test, not the CI job
static void run_with_watchdog(const char * what, int seconds, const std::function<void()> & fn) {
    auto fut = std::async(std::launch::async, fn);
    if (fut.wait_for(std::chrono::seconds(seconds)) != std::future_status::ready) {
        fprintf(stderr, "HANG: %s did not finish within %d s\n", what, seconds);
        fflush(stderr);
        _exit(2);
    }
    fut.get();
}

static void run_ranks(rig & g, const std::function<void(int)> & fn, int timeout_s = 900) {
    run_with_watchdog("rank threads", timeout_s, [&]() {
        std::vector<std::thread> th;
        for (int i = 0; i < g.n; ++i) th.emplace_back([&, i]() { fn(i); });
        for (auto & t : th) t.join();
    });
}

// rig_create: the 8-bit prefill wire (tp_config::wire_q8) on every rank. Atomic because the rank threads read it; run_wire sets it
// before rig_create starts them and resets it after they are joined, so one test never sees another's value
static std::atomic<bool> g_rig_q8{false};
static void rig_create(rig & g, const std::string & path, int n, const std::vector<double> & shares, bool wire_f32, int timeout_ms = 120000) {
    g.n = n; g.shares = shares; g.path = path;
    g.r.clear();
    g.r.resize(n);
    uint16_t port = 0;
    int fd = tp_listen(0, &port);
    CHECK(fd >= 0);
    run_ranks(g, [&](int i) {
        tp_config c;
        c.rank = i; c.n_ranks = n; c.shares = shares; c.build_hash = "t2"; c.connect_timeout_ms = 20000; c.wire_f32 = wire_f32; c.wire_q8 = g_rig_q8;
        if (i == 0) c.listen_fd = fd; else c.peers = { "127.0.0.1:" + std::to_string(port) };
        g.r[i].comm = tp_comm::create(c);
        CHECK(g.r[i].comm);
        CHECK(g.r[i].comm->wire_f32() == wire_f32);
        g.r[i].comm->set_timeout_ms(timeout_ms);
        g.r[i].comm->set_spin_us(200);
        g.r[i].cfg.comm = g.r[i].comm.get(); g.r[i].cfg.rank = i; g.r[i].cfg.n_ranks = n; g.r[i].cfg.shares = shares;
        llama_model_params mp = llama_model_default_params();
        mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.n_gpu_layers = 0; mp.tp = &g.r[i].cfg;
        g.r[i].model = llama_model_load_from_file(path.c_str(), mp);
        CHECK(g.r[i].model);
    });
}

static void rig_ctx(rig & g, uint32_t n_ctx, uint32_t n_batch, uint32_t n_ubatch) {
    run_ranks(g, [&](int i) {
        if (g.r[i].ctx) { llama_free(g.r[i].ctx); g.r[i].ctx = nullptr; }
        g.r[i].ctx = make_ctx(g.r[i].model, n_ctx, n_batch, n_ubatch);
        CHECK(g.r[i].ctx);
    });
}

static void rig_free(rig & g) {
    for (auto & s : g.r) { if (s.ctx) llama_free(s.ctx); s.ctx = nullptr; }
    for (auto & s : g.r) { if (s.model) llama_model_free(s.model); s.model = nullptr; }
    g.r.clear();
}

// the same decode call on every rank; returns the per-rank status and (rank 0) the logits rows
struct tp_decode_out { std::vector<int> status; std::vector<std::vector<float>> rows0; };
static tp_decode_out rig_decode(rig & g, const std::vector<llama_token> & t, int first, int n, int V, int timeout_s = 900) {
    tp_decode_out o;
    o.status.assign(g.n, -99);
    run_ranks(g, [&](int i) {
        o.status[i] = dec(g.r[i].ctx, t, first, n);
        if (i == 0 && o.status[i] == 0) {
            for (int k = 0; k < n; ++k) o.rows0.push_back(row(g.r[i].ctx, k, V));
        }
    }, timeout_s);
    return o;
}
static void rig_clear(rig & g) {
    for (auto & s : g.r) clear_mem(s.ctx);
}

struct single_ref {
    llama_model * model = nullptr;
    int V = 0;
    void load(const std::string & path) {
        llama_model_params mp = llama_model_default_params();
        mp.load_mode = LLAMA_LOAD_MODE_MMAP; mp.n_gpu_layers = 0;
        model = llama_model_load_from_file(path.c_str(), mp);
        CHECK(model);
        V = n_vocab_of(model);
    }
};

static double g_worst_f32 = 0, g_worst_f16 = 0;

// ---------------------------------------------------------------------------------------------------------------------
// [1] logits equal the single process
// ---------------------------------------------------------------------------------------------------------------------
static void test_tp_logits_equal_single(const char * label, single_ref & ref, rig & g, const std::vector<llama_token> & toks, double tol_f32) {
    const int L = (int) toks.size(), V = ref.V;
    printf("[1] %s: %d-token prompt, %d ranks (shares", label, L, g.n);
    for (double s : g.shares) printf(" %.2f", s);
    printf("), F32 wire vs single process\n");
    llama_context * rctx = make_ctx(ref.model, 256, 256, 256);
    CHECK(rctx);
    auto want = full_pass(rctx, toks, L, V);
    llama_free(rctx);

    rig_ctx(g, 256, 256, 256);
    auto o = rig_decode(g, toks, 0, L, V);
    for (int st : o.status) CHECK(st == 0);
    CHECK((int) o.rows0.size() == L);
    double worst = 0; int n_arg = 0;
    for (int i = 0; i < L; ++i) { worst = std::max(worst, rel(o.rows0[i], want[i])); n_arg += argmax(o.rows0[i]) == argmax(want[i]); }
    printf("    F32 wire: worst rel diff over %d positions %.3e, argmax equal %d / %d\n", L, worst, n_arg, L);
    g_worst_f32 = std::max(g_worst_f32, worst);
    CHECK(worst < tol_f32);
    CHECK(n_arg == L);
}

// F16 wire stays selectable (tp_config::wire_f32 = false): runs, is finite, and its error against the single process is PRINTED (not asserted
// tight: ~1e-3 from rounding every partial; on a random-weight model a rounding can also flip a router / indexer top-k choice).
static void test_f16_wire_still_works(const char * label, single_ref & ref, const std::string & path, const std::vector<llama_token> & toks) {
    const int L = (int) toks.size(), V = ref.V;
    printf("[1b] %s: F16 wire (explicit config), error against the single process printed\n", label);
    llama_context * rctx = make_ctx(ref.model, 256, 256, 256);
    auto want = full_pass(rctx, toks, L, V);
    llama_free(rctx);
    rig g;
    rig_create(g, path, 3, {}, false);
    rig_ctx(g, 256, 256, 256);
    auto o = rig_decode(g, toks, 0, L, V);
    for (int st : o.status) CHECK(st == 0);
    double worst = 0; int n_arg = 0;
    for (int i = 0; i < L; ++i) { worst = std::max(worst, rel(o.rows0[i], want[i])); n_arg += argmax(o.rows0[i]) == argmax(want[i]); }
    printf("    F16 wire: worst rel diff over %d positions %.3e, argmax equal %d / %d\n", L, worst, n_arg, L);
    g_worst_f16 = std::max(g_worst_f16, worst);
    rig_free(g);
}

// ---------------------------------------------------------------------------------------------------------------------
// [2] prefill + single-token decodes and ubatch splits
// ---------------------------------------------------------------------------------------------------------------------
static void test_tp_decode_and_multi_ubatch(const char * label, single_ref & ref, rig & g, int L, double tol) {
    const int V = ref.V;
    printf("[2] %s: prefill + single-token decodes and 8+8 / 10+6 / 4x4 ubatch splits, %d ranks\n", label, g.n);
    const auto toks = random_tokens(L, V, 11);
    llama_context * rctx = make_ctx(ref.model, 256, 256, 256);
    auto want = full_pass(rctx, toks, L, V);
    llama_free(rctx);

    struct cfg { const char * name; uint32_t ub; int first_call; int per_call; };
    const int P = L / 2;
    for (const cfg & c : { cfg{ "prefill + single-token decodes", 256, P, 1 }, cfg{ "n_ubatch 8 (8+8)", 8, L, L }, cfg{ "n_ubatch 10 (10+6)", 10, L, L },
                           cfg{ "n_ubatch 4 (4x4)", 4, L, L } }) {
        rig_ctx(g, 256, 256, c.ub);
        double worst = 0; int n_arg = 0, n_rows = 0;
        int first = 0;
        int n = std::min(c.first_call, L);
        while (first < L) {
            auto o = rig_decode(g, toks, first, n, V);
            for (int st : o.status) CHECK(st == 0);
            for (int i = 0; i < n; ++i) {
                worst = std::max(worst, rel(o.rows0[i], want[first + i]));
                n_arg += argmax(o.rows0[i]) == argmax(want[first + i]);
                n_rows++;
            }
            first += n;
            n = std::min(c.per_call, L - first);
        }
        printf("    %-30s: worst rel diff over %d positions %.3e (tol %.0e), argmax equal %d / %d\n", c.name, n_rows, worst, tol, n_arg, n_rows);
        g_worst_f32 = std::max(g_worst_f32, worst);
        CHECK(worst < tol && n_arg == n_rows);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// [3] graph reuse
// ---------------------------------------------------------------------------------------------------------------------
static void test_tp_graph_reuse(const char * label, single_ref & ref, rig & g, int P, int K, double tol) {
    const int V = ref.V, L = P + K;
    printf("[3] %s: %d-token prefill + %d single-token decodes inside one n_kv padding block: cached graph reused on every rank\n", label, P, K);
    const auto toks = random_tokens(L, V, 777);
    llama_context * rctx = make_ctx(ref.model, 1024, 512, 512);
    auto want = full_pass(rctx, toks, L, V);
    llama_free(rctx);

    rig_ctx(g, 1024, 512, 512);
    auto o = rig_decode(g, toks, 0, P, V);
    for (int st : o.status) CHECK(st == 0);
    std::vector<int> rebuilt_r0;
    double worst = 0;
    for (int t = P; t < L; ++t) {
        std::vector<int> before(g.n);
        for (int i = 0; i < g.n; ++i) before[i] = llama_perf_context(g.r[i].ctx).n_reused;
        auto d = rig_decode(g, toks, t, 1, V);
        for (int st : d.status) CHECK(st == 0);
        for (int i = 0; i < g.n; ++i) {
            const bool reused = llama_perf_context(g.r[i].ctx).n_reused > before[i];
            if (i == 0 && !reused) rebuilt_r0.push_back(t);
            if (t > P) CHECK(reused); // every step after the first single-token step reuses the graph, on every rank
        }
        worst = std::max(worst, rel(d.rows0[0], want[t]));
    }
    printf("    rank 0 rebuilt the graph at positions [");
    for (int t : rebuilt_r0) printf(" %d", t);
    printf(" ] (expect only %d = the first single-token step), %d / %d steps reused; worst rel diff %.3e\n", P, K - (int) rebuilt_r0.size(), K, worst);
    CHECK((rebuilt_r0 == std::vector<int>{ P }));
    g_worst_f32 = std::max(g_worst_f32, worst);
    CHECK(worst < tol);
}

// ---------------------------------------------------------------------------------------------------------------------
// [4] node counts
// ---------------------------------------------------------------------------------------------------------------------
static void test_nodes_count(const char * label, rig & g, int n_layer, int n_check_per_layer_expected) {
    printf("[4] %s: TP node counts in the reserved graph of every rank\n", label);
    rig_ctx(g, 256, 256, 16);
    for (int i = 0; i < g.n; ++i) {
        ggml_cgraph * gf = g.r[i].ctx->get_gf_res_reserve()->get_gf();
        CHECK(gf);
        int by_kind[TP_SITE_KINDS] = {};
        std::vector<int> attn_layers, ffn_layers;
        int n_custom = 0;
        for (int k = 0; k < ggml_graph_n_nodes(gf); ++k) {
            ggml_tensor * n = ggml_graph_node(gf, k);
            if (n->op == GGML_OP_CUSTOM) n_custom++;
            const int kind = tp_node_kind(n);
            if (kind < 0) continue;
            by_kind[kind]++;
            if (kind == TP_SITE_ATTN) attn_layers.push_back(atoi(strrchr(n->name, '-') + 1));
            if (kind == TP_SITE_FFN)  ffn_layers.push_back(atoi(strrchr(n->name, '-') + 1));
        }
        printf("    rank %d: %d nodes, custom %d = embed %d, attn all-reduce %d, ffn all-reduce %d, all-gather %d, checks %d/%d/%d\n", i,
               ggml_graph_n_nodes(gf), n_custom, by_kind[TP_SITE_EMBED], by_kind[TP_SITE_ATTN], by_kind[TP_SITE_FFN], by_kind[TP_SITE_LOGITS],
               by_kind[TP_SITE_CHECK_HIDDEN], by_kind[TP_SITE_CHECK_ROUTER], by_kind[TP_SITE_CHECK_INDEXER]);
        CHECK(by_kind[TP_SITE_EMBED] == 1);
        CHECK(by_kind[TP_SITE_LOGITS] == 1);
        CHECK(by_kind[TP_SITE_ATTN] == n_layer && by_kind[TP_SITE_FFN] == n_layer);
        // exactly one of each per layer, in layer order
        for (int l = 0; l < n_layer; ++l) CHECK(attn_layers[l] == l && ffn_layers[l] == l);
        CHECK(n_custom == by_kind[TP_SITE_EMBED] + by_kind[TP_SITE_LOGITS] + 2 * n_layer + by_kind[TP_SITE_CHECK_HIDDEN] +
                          by_kind[TP_SITE_CHECK_ROUTER] + by_kind[TP_SITE_CHECK_INDEXER]); // no stray custom op
        CHECK(by_kind[TP_SITE_CHECK_HIDDEN] + by_kind[TP_SITE_CHECK_ROUTER] + by_kind[TP_SITE_CHECK_INDEXER] == n_check_per_layer_expected);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// [5] per-rank state sizes
// ---------------------------------------------------------------------------------------------------------------------
static void test_kda_state_sized_per_rank(const char * label, single_ref & ref, rig & g, int n_kda_layers, int L) {
    const int V = ref.V;
    printf("[5] %s: recurrent state per rank = the rank's head share of the single-process state; DSA cache replicated\n", label);
    const auto toks = random_tokens(L, V, 5);
    const auto & hp1 = ref.model->hparams;
    const int n_head = (int) hp1.n_head();
    const auto counts = tp_head_counts(n_head, g.n, g.shares);

    llama_context * rctx = make_ctx(ref.model, 256, 256, 256);
    CHECK(dec(rctx, toks, 0, L) == 0);
    const size_t one_partial = llama_state_seq_get_size_ext(rctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    const size_t one_full    = llama_state_seq_get_size(rctx, 0);
    llama_free(rctx);

    rig_ctx(g, 256, 256, 256);
    auto o = rig_decode(g, toks, 0, L, V);
    for (int st : o.status) CHECK(st == 0);
    size_t sum_partial = 0;
    std::vector<size_t> part(g.n), full(g.n);
    uint64_t sum_r = 0, sum_s = 0;
    for (int i = 0; i < g.n; ++i) {
        const auto & hp = g.r[i].model->hparams;
        // hparams: n_head_arr stays FULL, the local count is separate, and the state sizes follow the local count
        CHECK((int) hp.n_head() == n_head);
        CHECK((int64_t) hp.tp_n_head_kda() == counts[i]);
        CHECK(hp.n_embd_r() == 3 * (hp.ssm_d_conv - 1) * counts[i] * hp.n_embd_head_kda);
        CHECK(hp.n_embd_s() == (uint32_t) (hp.n_embd_head_kda * hp.n_embd_head_kda * counts[i]));
        sum_r += hp.n_embd_r(); sum_s += hp.n_embd_s();
        part[i] = llama_state_seq_get_size_ext(g.r[i].ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        full[i] = llama_state_seq_get_size(g.r[i].ctx, 0);
        sum_partial += part[i];
    }
    CHECK(sum_r == hp1.n_embd_r() && sum_s == hp1.n_embd_s()); // the shares tile the full state exactly
    // size = header + n_kda_layers * (n_embd_r + n_embd_s) * 4 B: the per-rank sizes must differ from the single process by exactly the state share
    const int64_t hdr_num = (int64_t) sum_partial - (int64_t) one_partial;
    CHECK(hdr_num % (g.n - 1) == 0);
    const int64_t hdr = hdr_num / (g.n - 1);
    printf("    single-process recurrent state %zu B (KDA layers %d); per-rank:", one_partial, n_kda_layers);
    for (int i = 0; i < g.n; ++i) printf(" rank %d: %d heads, %zu B;", i, (int) counts[i], part[i]);
    printf(" fixed header %lld B\n", (long long) hdr);
    CHECK(hdr >= 0 && hdr < 4096);
    for (int i = 0; i < g.n; ++i) {
        const auto & hp = g.r[i].model->hparams;
        CHECK((int64_t) part[i] == hdr + (int64_t) n_kda_layers * ((int64_t) hp.n_embd_r() + hp.n_embd_s()) * 4);
        // the attention cache (DSA latent + indexer pack) is not head dependent: identical on every rank and in the single process
        CHECK(full[i] - part[i] == one_full - one_partial);
    }
    for (int i = 1; i < g.n; ++i) CHECK(full[i] - part[i] == full[0] - part[0]);
}

// ---------------------------------------------------------------------------------------------------------------------
// [6] replicated choices agree (LLAMA_TP_CHECK=1)
// ---------------------------------------------------------------------------------------------------------------------
static void test_replicated_choices_agree(const char * path, int L, int n_moe, int n_dsa, int n_layer) {
    printf("[6] LLAMA_TP_CHECK=1: hidden / router / indexer hashes agree across ranks on every token; a corrupted hash is detected\n");
    setenv("LLAMA_TP_CHECK", "1", 1);
    const dims & d = TINY;
    const int V = d.vocab;
    {
        rig g;
        rig_create(g, path, 3, {}, true);
        rig_ctx(g, 256, 256, 16);
        const auto toks = random_tokens(L, V, 21);
        auto o = rig_decode(g, toks, 0, L / 2, V);
        for (int st : o.status) CHECK(st == 0);
        for (int t = L / 2; t < L; ++t) {
            o = rig_decode(g, toks, t, 1, V);
            for (int st : o.status) CHECK(st == 0);
        }
        int64_t executed[TP_SITE_KINDS] = {};
        for (int i = 0; i < g.n; ++i) {
            tp_graph_state * st = llama_model_tp_state(g.r[i].model);
            CHECK(st && st->check_every == 1 && !st->failed.load());
            for (auto & s : st->sites) if (s.kind >= TP_SITE_CHECK_HIDDEN) executed[s.kind] += (int64_t) s.calls;
        }
        // 1 prefill + (L - L/2) decodes, each executes every check node once, on each of the 3 ranks
        const int steps = 1 + (L - L / 2);
        printf("    %d decode calls with the check on: hidden checks %lld, router checks %lld, indexer checks %lld executed (all ranks), none failed\n",
               steps, (long long) executed[TP_SITE_CHECK_HIDDEN], (long long) executed[TP_SITE_CHECK_ROUTER], (long long) executed[TP_SITE_CHECK_INDEXER]);
        CHECK(executed[TP_SITE_CHECK_HIDDEN]  == (int64_t) steps * n_layer * g.n);
        CHECK(executed[TP_SITE_CHECK_ROUTER]  == (int64_t) steps * n_moe * g.n);
        CHECK(executed[TP_SITE_CHECK_INDEXER] == (int64_t) steps * n_dsa * g.n);
        rig_free(g);
    }
    {
        // negative control: rank 2 lies about its hashes; every rank must fail, with a message naming what disagreed
        rig g;
        rig_create(g, path, 3, {}, true, 10000);
        rig_ctx(g, 256, 256, 16);
        llama_model_tp_state(g.r[1].model)->test_corrupt_hash_rank = 1;
        const auto toks = random_tokens(L, V, 22);
        auto o = rig_decode(g, toks, 0, 8, V, 60);
        printf("    corrupted hash on rank 1: decode status per rank %d %d %d\n", o.status[0], o.status[1], o.status[2]);
        for (int st : o.status) CHECK(st != 0);
        const std::string e0 = llama_model_tp_state(g.r[0].model)->error();
        printf("    rank 0 error: %s\n", e0.c_str());
        CHECK(e0.find("consistency check FAILED") != std::string::npos);
        rig_free(g);
    }
    unsetenv("LLAMA_TP_CHECK");
}

// ---------------------------------------------------------------------------------------------------------------------
// [7] identity config
// ---------------------------------------------------------------------------------------------------------------------
static void test_identity_config(const char * label, single_ref & ref, const std::string & path, int L) {
    printf("[7] %s: TP config with one rank == the single-process graph\n", label);
    const int V = ref.V;
    const auto toks = random_tokens(L, V, 31);
    llama_context * rctx = make_ctx(ref.model, 256, 256, 256);
    auto want = full_pass(rctx, toks, L, V);
    llama_free(rctx);

    tp_model_config cfg; // comm = nullptr, rank 0 of 1
    llama_model_params mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.n_gpu_layers = 0; mp.tp = &cfg;
    llama_model * m = llama_model_load_from_file(path.c_str(), mp);
    CHECK(m);
    CHECK(llama_model_tp_state(m) && !llama_model_tp_state(m)->active());
    CHECK(m->hparams.tp_n_head_local == 0 && m->hparams.n_embd_r() == ref.model->hparams.n_embd_r() && m->hparams.n_embd_s() == ref.model->hparams.n_embd_s());
    llama_context * ctx = make_ctx(m, 256, 256, 256);
    auto got = full_pass(ctx, toks, L, V);
    int n_tp_nodes = 0;
    ggml_cgraph * gf = ctx->get_gf_res_reserve()->get_gf();
    for (int k = 0; k < ggml_graph_n_nodes(gf); ++k) n_tp_nodes += tp_node_kind(ggml_graph_node(gf, k)) >= 0;
    double worst = 0;
    for (int i = 0; i < L; ++i) worst = std::max(worst, rel(got[i], want[i]));
    printf("    %d TP nodes in the graph, worst rel diff %.3e\n", n_tp_nodes, worst);
    CHECK(n_tp_nodes == 0);
    CHECK(worst < 1e-6); // same graph; the only difference is where the weights live (read path vs mmap)
    llama_free(ctx);
    llama_model_free(m);
}

// ---------------------------------------------------------------------------------------------------------------------
// [8] overflow
// ---------------------------------------------------------------------------------------------------------------------
static void test_overflow_fails_cleanly(const char * path, int L) {
    printf("[8] an F16 overflow in an all-reduce fails THAT decode on every rank (TP_DECODE_NONFINITE), the group survives and the next decode works\n");
    const int V = TINY.vocab;
    for (int bad_rank = 0; bad_rank < 3; ++bad_rank) {
        rig g;
        rig_create(g, path, 3, {}, false, 10000); // F16 wire: that is where the overflow check lives
        rig_ctx(g, 256, 256, 16);
        const auto toks = random_tokens(L, V, 41);
        auto ok = rig_decode(g, toks, 0, 4, V, 60);                   // healthy decode first
        for (int st : ok.status) CHECK(st == 0);
        for (int i = 0; i < 3; ++i) {
            llama_model_tp_state(g.r[i].model)->test_overflow_rank = bad_rank;
            llama_model_tp_state(g.r[i].model)->test_overflow_call = llama_model_tp_state(g.r[i].model)->test_n_allreduce_seen.load() + 3;
        }
        const auto t0 = std::chrono::steady_clock::now();
        auto o = rig_decode(g, toks, 4, 4, V, 60);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        printf("    overflow injected on rank %d: decode status per rank %d %d %d after %.0f ms\n", bad_rank, o.status[0], o.status[1], o.status[2], ms);
        // Task 24: every rank fails THAT decode with the non-finite code (the hub's verdict reaches every rank as an ERROR frame), the group is NOT broken
        for (int st : o.status) CHECK(st == TP_DECODE_NONFINITE);
        for (int i = 0; i < 3; ++i) CHECK(!llama_model_tp_state(g.r[i].model)->failed.load());
        // the sequence state of the failed ubatch is not usable: the caller (the server) clears it on every rank, then the same tokens decode again on the same comms
        for (int i = 0; i < 3; ++i) {
            llama_model_tp_state(g.r[i].model)->test_overflow_call = -1;
            llama_memory_clear(llama_get_memory(g.r[i].ctx), true);
        }
        auto o2 = rig_decode(g, toks, 0, 4, V, 60);
        printf("    next decode of the same tokens: status per rank %d %d %d\n", o2.status[0], o2.status[1], o2.status[2]);
        for (int st : o2.status) CHECK(st == 0);
        rig_free(g);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// [10] a LOCAL failure (outside any collective) aborts the peers fast
// ---------------------------------------------------------------------------------------------------------------------
static void test_local_failure_aborts_peers_fast(const char * path, int L) {
    printf("[10] rank 1 fails locally after the embed broadcast: ranks 0 and 2 fail within 250 ms (comm timeout 5000 ms)\n");
    const int V = TINY.vocab;
    rig g;
    rig_create(g, path, 3, {}, true, 5000);
    rig_ctx(g, 256, 256, 16);
    const auto toks = random_tokens(L, V, 51);
    auto ok = rig_decode(g, toks, 0, 4, V, 60); // healthy first
    for (int st : ok.status) CHECK(st == 0);
    llama_model_tp_state(g.r[1].model)->test_local_fail_rank = 1;
    std::vector<double> ms(3, 0);
    std::vector<int> status(3, -99);
    run_ranks(g, [&](int i) {
        const auto t0 = std::chrono::steady_clock::now();
        status[i] = dec(g.r[i].ctx, toks, 4, 4);
        ms[i] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }, 60);
    printf("    decode status per rank %d %d %d, elapsed %.0f / %.0f / %.0f ms\n", status[0], status[1], status[2], ms[0], ms[1], ms[2]);
    for (int st : status) CHECK(st != 0);
    CHECK(ms[0] < 250 && ms[2] < 250); // far below the 5000 ms comm timeout: the abort path, not the timeout path
    rig_free(g);
}

// ---------------------------------------------------------------------------------------------------------------------
// the suites
// ---------------------------------------------------------------------------------------------------------------------
// ---------------------------------------------------------------------------------------------------------------------
// [1c] 8-bit prefill wire (--tp-wire q8): logits and router choices against the F16 and F32 wires
// ---------------------------------------------------------------------------------------------------------------------
// Rank 0's router top-k ids (every ffn_moe_topk node, in execution order) captured through the eval callback.
struct topk_log { std::vector<std::vector<int32_t>> per_node; };
static bool topk_cb(struct ggml_tensor * t, bool ask, void * ud) {
    if (strncmp(t->name, "ffn_moe_topk", 12) != 0) return false;
    if (ask) return true;
    auto * lg = (topk_log *) ud;
    std::vector<int32_t> v((size_t) ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(int32_t));
    lg->per_node.push_back(std::move(v));
    return true;
}
struct wire_run { std::vector<std::vector<float>> rows; topk_log topk; };
static wire_run run_wire(const std::string & path, bool f32, bool q8, const std::vector<llama_token> & toks, int V, uint32_t n_ubatch) {
    rig g;
    g_rig_q8 = q8;
    rig_create(g, path, 3, {}, f32);
    g_rig_q8 = false;
    CHECK(g.r[0].comm->wire_q8() == q8);
    wire_run w;
    rig_ctx(g, 256, 256, n_ubatch);
    llama_set_eval_callback(g.r[0].ctx, topk_cb, &w.topk);
    auto o = rig_decode(g, toks, 0, (int) toks.size(), V);
    for (int st : o.status) CHECK(st == 0);
    w.rows = o.rows0;
    rig_free(g);
    return w;
}
static void test_q8_wire_prefill(const char * label, const std::string & path, single_ref & ref, int L) {
    const int V = ref.V;
    printf("[1c] %s: %d-token prefill (> 8 tokens, so the 8-bit wire is used), q8 vs F16 vs F32 wire\n", label, L);
    const auto toks = random_tokens(L, V, 91);
    const uint32_t ub = 256;
    wire_run f32 = run_wire(path, true, false, toks, V, ub);
    wire_run f16 = run_wire(path, false, false, toks, V, ub);
    wire_run q8  = run_wire(path, false, true, toks, V, ub);
    CHECK(q8.rows.size() == (size_t) L && f16.rows.size() == (size_t) L);
    double w_q8 = 0, w_f16 = 0; int a_q8 = 0, a_f16 = 0;
    for (int i = 0; i < L; ++i) {
        w_q8  = std::max(w_q8,  rel(q8.rows[i],  f32.rows[i]));
        w_f16 = std::max(w_f16, rel(f16.rows[i], f32.rows[i]));
        a_q8  += argmax(q8.rows[i])  == argmax(f32.rows[i]);
        a_f16 += argmax(f16.rows[i]) == argmax(f32.rows[i]);
    }
    printf("    logits vs the F32 wire: q8 worst rel diff %.3e, top-1 agreement %d / %d; (F16 wire: %.3e, %d / %d)\n", w_q8, a_q8, L, w_f16, a_f16, L);
    // router choices: for every (node, token) the set of selected experts must match; counted against the F32 and the F16 wire
    auto agree = [&](const wire_run & a, const wire_run & b, size_t * total) {
        size_t same = 0; *total = 0;
        CHECK(a.topk.per_node.size() == b.topk.per_node.size());
        for (size_t nidx = 0; nidx < a.topk.per_node.size() && nidx < b.topk.per_node.size(); ++nidx) {
            const auto & x = a.topk.per_node[nidx]; const auto & y = b.topk.per_node[nidx];
            CHECK(x.size() == y.size() && !x.empty());
            CHECK(x.size() % (size_t) L == 0); // [n_used, L] per node: the slicing below needs whole token rows
            const size_t k = x.size() / (size_t) L;
            for (int t = 0; t < L; ++t) {
                std::vector<int32_t> xs(x.begin() + t * k, x.begin() + (t + 1) * k), ys(y.begin() + t * k, y.begin() + (t + 1) * k);
                std::sort(xs.begin(), xs.end()); std::sort(ys.begin(), ys.end());
                same += xs == ys; (*total)++;
            }
        }
        return same;
    };
    size_t tot_a = 0, tot_b = 0;
    const size_t s_q8_f32 = agree(q8, f32, &tot_a), s_f16_f32 = agree(f16, f32, &tot_b);
    printf("    router top-k expert sets equal to the F32 wire: q8 %zu / %zu token-layers, F16 %zu / %zu\n", s_q8_f32, tot_a, s_f16_f32, tot_b);
    CHECK(tot_a > 0);
    // q8 adds ~1e-2 relative per partial: loose sanity bounds, the measured numbers above are what the gate reads
    CHECK(w_q8 < 0.25);
    CHECK(a_q8 >= L * 3 / 4);
}

// [11] the 8-bit wire is for prefill only: a 1-token decode (and an 8-token verify) must be bit-identical with and without wire_q8
static void test_q8_decode_untouched(const std::string & path, single_ref & ref) {
    const int V = ref.V;
    printf("[11] decode (<= 8 tokens) is bit-identical on the F16 wire with and without the 8-bit prefill wire\n");
    const auto toks = random_tokens(8, V, 5);
    wire_run a = run_wire(path, false, false, toks, V, 256);
    wire_run b = run_wire(path, false, true, toks, V, 256);
    CHECK(a.rows.size() == b.rows.size() && !a.rows.empty());
    // exact equality is intended: decode runs the F16 wire in both runs, whose hub sums in rank order (deterministic), so any difference is a regression
    for (size_t i = 0; i < a.rows.size(); ++i) CHECK(a.rows[i] == b.rows[i]);
}

// ---------------------------------------------------------------------------------------------------------------------
// [12] split-ubatch prefill: two half-batches with overlapped reductions give the unsplit graph's logits
// ---------------------------------------------------------------------------------------------------------------------
static int64_t split_site_calls(rig & g, int rank) {
    tp_graph_state * st = llama_model_tp_state(g.r[rank].model);
    int64_t n = 0;
    // the site table has TP_MAX_LAYERS (512) zero-initialised entries per kind, so layers the model lacks read as 0 calls; 64 covers every model here
    for (int k : { (int) TP_SITE_ATTN_H2, (int) TP_SITE_FFN_H2 }) for (int l = 0; l < 64; ++l) n += (int64_t) st->site(k, l)->calls;
    return n;
}
static void test_split_ubatch(const char * label, single_ref & ref, const std::string & path, double tol) {
    const int V = ref.V;
    printf("[12] %s: split-ubatch prefill (two half-batches, overlapped all-reduces) against the single process, F32 wire\n", label);
    struct cfg { const char * name; int L; uint32_t ub; int first; int per; };
    for (const cfg & c : { cfg{ "128 tokens (64 + 64), one ubatch", 128, 256, 128, 128 }, cfg{ "130 tokens (64 + 66)", 130, 256, 130, 130 },
                           cfg{ "200 tokens (64 + 136)", 200, 256, 200, 200 },
                           cfg{ "300 tokens in ubatches of 128 (two split, one tail of 44 not split) + 6 single-token decodes", 306, 128, 300, 1 } }) {
        const auto toks = random_tokens(c.L, V, 4242 + c.L);
        llama_context * rctx = make_ctx(ref.model, 512, 512, 512);
        auto want = full_pass(rctx, toks, c.L, V);
        llama_free(rctx);
        rig g;
        g_tp_split = true;
        rig_create(g, path, 3, {}, true);
        rig_ctx(g, 512, 512, c.ub);
        g_tp_split = false;
        double worst = 0; int n_arg = 0, n_rows = 0;
        int first = 0, n = c.first;
        while (first < c.L) {
            auto o = rig_decode(g, toks, first, n, V);
            for (int st : o.status) CHECK(st == 0);
            for (int i = 0; i < n; ++i) {
                worst = std::max(worst, rel(o.rows0[i], want[first + i]));
                n_arg += argmax(o.rows0[i]) == argmax(want[first + i]);
                n_rows++;
            }
            first += n;
            n = std::min(c.per, c.L - first);
        }
        const int64_t calls = split_site_calls(g, 0);
        printf("    %-60s: worst rel diff over %d positions %.3e (tol %.0e), argmax %d / %d, second-half reductions executed on rank 0: %lld\n",
               c.name, n_rows, worst, tol, n_arg, n_rows, (long long) calls);
        CHECK(worst < tol && n_arg == n_rows);
        CHECK(calls > 0); // the split path really ran
        rig_free(g);
    }
}

// the split is off by default and under LLAMA_TP_CHECK, and a ubatch below 128 tokens is never split
static void test_split_ubatch_off_cases(single_ref & ref, const std::string & path) {
    const int V = ref.V;
    printf("[13] split off: default (tp_split_ubatch = false) on a 192-token ubatch, and a 127-token ubatch with the split on (below the 128-token minimum)\n");
    for (int mode = 0; mode < 2; ++mode) {
        // mode 0: long enough to split (>= 128) but the flag is off, so a regression that ignores tp_split_ubatch splits here;
        // mode 1: the flag is on but the ubatch is below the minimum
        const int n_tok = mode == 0 ? 192 : 127;
        const auto toks = random_tokens(n_tok, V, 5);
        rig g;
        g_tp_split = mode == 1;
        rig_create(g, path, 3, {}, true);
        rig_ctx(g, 256, 256, 256);
        g_tp_split = false;
        auto o = rig_decode(g, toks, 0, n_tok, V);
        for (int st : o.status) CHECK(st == 0);
        CHECK(split_site_calls(g, 0) == 0);
        rig_free(g);
    }
}

static void suite_tiny() {
    printf("=== tiny synthetic model (12 heads x 16, 3 ranks = 4 heads each) ===\n");
    const std::string path = write_tiny_gguf("glm-dsa-tp-tiny.gguf");
    single_ref ref; ref.load(path);
    const int n_kda = 4, n_layer = (int) TINY.n_layer; // layers 0,1,2 (dense + KDA), 4 (KDA + MoE) -> 4 KDA, layer 3 DSA + dense? see make_kv: 3 dense lead
    (void) n_kda;
    {
        rig g;
        rig_create(g, path, 3, {}, true);
        test_tp_logits_equal_single("tiny", ref, g, random_tokens(16, ref.V, 3), 1e-5);
        // (the F16 wire has its own rig below)
        test_tp_decode_and_multi_ubatch("tiny", ref, g, 16, 1e-5);
        test_tp_graph_reuse("tiny", ref, g, 20, 8, 1e-5);
        test_nodes_count("tiny", g, n_layer, 0);
        test_kda_state_sized_per_rank("tiny", ref, g, 4, 16);
        rig_free(g);
    }
    {
        // skewed shares: 12 heads = 6 granules of 2 -> 6/4/2 heads; expert FF 24 -> 12/7/5; dense 48 -> 24/14/10; vocab 32 -> 16/10/6
        rig g;
        rig_create(g, path, 3, { 0.5, 0.3, 0.2 }, true);
        test_tp_logits_equal_single("tiny skewed", ref, g, random_tokens(16, ref.V, 3), 1e-5);
        test_kda_state_sized_per_rank("tiny skewed", ref, g, 4, 16);
        rig_free(g);
    }
    test_f16_wire_still_works("tiny", ref, path, random_tokens(16, ref.V, 3));
    test_q8_wire_prefill("tiny", path, ref, 16);
    test_q8_decode_untouched(path, ref);
    test_split_ubatch("tiny", ref, path, 2e-5);
    test_split_ubatch_off_cases(ref, path);
    test_local_failure_aborts_peers_fast(path.c_str(), 12);
    test_replicated_choices_agree(path.c_str(), 12, /*n_moe*/ 2, /*n_dsa*/ 1, n_layer);
    test_identity_config("tiny", ref, path, 16);
    test_overflow_fails_cleanly(path.c_str(), 12);
    llama_model_free(ref.model);
    remove(path.c_str());
}

static void suite_fixture(const char * path) {
    printf("=== 4-layer fixture %s (64 heads: 22/22/20 for equal shares) ===\n", path);
    single_ref ref; ref.load(path);
    const auto prompt = [&](int n) { std::vector<llama_token> t(n); for (int i = 0; i < n; ++i) t[i] = i + 1; return t; }(16); // the HF fixture prompt
    {
        rig g;
        rig_create(g, path, 3, {}, true);
        for (int i = 0; i < 3; ++i) {
            const auto & hp = g.r[i].model->hparams;
            printf("    rank %d: local heads %u of %u, n_embd_r %u, n_embd_s %u\n", i, hp.tp_n_head_kda(), hp.n_head(), hp.n_embd_r(), hp.n_embd_s());
        }
        CHECK(g.r[0].model->hparams.tp_n_head_kda() == 22 && g.r[1].model->hparams.tp_n_head_kda() == 22 && g.r[2].model->hparams.tp_n_head_kda() == 20);
        test_tp_logits_equal_single("fixture", ref, g, prompt, 1e-5);
        test_tp_decode_and_multi_ubatch("fixture", ref, g, 16, 1e-5);
        test_tp_graph_reuse("fixture", ref, g, 20, 6, 1e-5);
        test_nodes_count("fixture", g, 4, 0);
        test_kda_state_sized_per_rank("fixture", ref, g, 3, 16);
        for (int i = 0; i < 3; ++i) {
            tp_graph_state * st = llama_model_tp_state(g.r[i].model);
            printf("    rank %d: %lld all-reduces, %.1f us each (loopback, F32 wire, %d compute threads/rank)\n", i, (long long) st->n_allreduce.load(),
                   st->n_allreduce.load() ? (double) st->us_allreduce.load() / (double) st->n_allreduce.load() : 0.0, g_nt);
        }
        rig_free(g);
    }
    {
        rig g;
        rig_create(g, path, 3, { 0.5, 0.3, 0.2 }, true);
        for (int i = 0; i < 3; ++i) printf("    skewed rank %d: local heads %u\n", i, g.r[i].model->hparams.tp_n_head_kda());
        test_tp_logits_equal_single("fixture skewed", ref, g, prompt, 1e-5);
        test_tp_decode_and_multi_ubatch("fixture skewed", ref, g, 16, 1e-5);
        test_kda_state_sized_per_rank("fixture skewed", ref, g, 3, 16);
        rig_free(g);
    }
    test_f16_wire_still_works("fixture", ref, path, prompt);
    test_q8_wire_prefill("fixture", path, ref, 16);
    test_identity_config("fixture", ref, path, 16);
    llama_model_free(ref.model);
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    llama_backend_init();
    const std::string which = argc > 1 ? argv[1] : "all";
    if (which == "all" || which == "tiny") suite_tiny();
    const char * gguf = getenv("GLM_DSA_TEST_GGUF");
    if ((which == "all" || which == "fixture") && gguf && *gguf) {
        suite_fixture(gguf);
    } else if (which != "tiny") {
        printf("=== fixture parts SKIP (GLM_DSA_TEST_GGUF not set; build it with tests/glm-dsa/make_test_gguf.py) ===\n");
    }
    printf("worst rel diff, F32 wire: %.3e; worst rel diff, F16 wire (1 prompt): %.3e\n", g_worst_f32, g_worst_f16);
    llama_backend_free();
    printf("test-glm-dsa-tp: PASS\n");
    return 0;
}
