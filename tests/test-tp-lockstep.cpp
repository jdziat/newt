// GLM-5.3 (glm-dsa) tensor parallelism, lockstep runtime (Task 3): the command layer, worker bring-up from a GGUF metadata blob,
// error semantics, unsupported calls, comm hardening (protocol version, abort vs concurrent recv).
//
// Three ranks run as threads of this process over loopback (F32 wire): rank 0 is the test thread driving the public API
// (llama_decode, llama_memory_*) exactly like the server; ranks 1 and 2 run tp_worker_run, the same function the
// llama-tp-worker binary runs. The workers are never given a model path (tp_worker_run has no such parameter) and an
// fopen/open interposer records every file open done by a worker thread, so "the worker never opens the GGUF" is observed, not
// assumed.
//
// Tiny synthetic model: always. 4-layer fixture (GLM_DSA_TEST_GGUF, e.g. /tmp/glm-dsa-4l-f32.gguf): greedy identity + bring-up.
//
//   test_command_roundtrip                     batch serialization incl. multi-seq ids, positions, logits flags, null arrays, garbage
//   test_proto_version_mismatch                default proto is 2; a proto-1 leaf is refused with both versions named
//   test_abort_concurrent_with_recv            thread A in recv, thread B aborts: no crash, no hang (200x)
//   test_lockstep_greedy_identity              greedy 40 tokens through the command layer == single process (fixture)
//   test_worker_bringup_without_gguf           metadata blob + streamed shards; no worker thread opens a .gguf; logits at 1e-5
//   test_seq_rm_rollback_under_tp              decode, MEM_SEQ_RM of the last 3 positions, redecode == single process
//   test_symmetric_errors_do_not_kill_group    -1 (n_tokens 0, over-long batch) and +1 (KV full) are returned; the next decode works
//   test_asymmetric_result_is_fatal            a rank reporting a different code aborts the group, rank 0 names the rank
//   test_unsupported_call_fails_loudly         seq_add, seq_div, state_seq_*, checkpoints ... fail with a message naming the call
//   test_worker_loss_aborts_all                a worker's comm dies mid-decode: rank 0 and the other worker fail within the bound
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include "../src/llama-arch.h"
#include "../src/llama-context.h"
#include "../src/llama-graph.h"
#include "../src/llama-model.h"
#include "../src/llama-tp-cmd.h"
#include "../src/llama-tp-ops.h"
#include "../src/llama-tp-shard.h"
#include "../src/llama-tp.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); fflush(stderr); _exit(1); } } while (0)
#define CHECKF(cond, ...) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d): ", #cond, __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); fflush(stderr); _exit(1); } } while (0)

static int g_nt = 2; // compute threads per rank

// ---------------------------------------------------------------------------------------------------------------------
// open() interposer: records the file opens of threads that asked to be tracked (the executable's definitions win over libc's for
// calls coming from libggml / libllama, because they are referenced by those shared objects at link time)
// ---------------------------------------------------------------------------------------------------------------------
static thread_local bool g_track_thread = false;
static std::mutex                 g_open_mu;
static std::vector<std::string>   g_tracked_opens; // paths opened by tracked threads
static std::atomic<int>           g_untracked_gguf_opens{0};

static void note_open(const char * path) {
    if (!path) return;
    if (g_track_thread) {
        std::lock_guard<std::mutex> lk(g_open_mu);
        g_tracked_opens.emplace_back(path);
    } else if (strstr(path, ".gguf")) {
        g_untracked_gguf_opens++;
    }
}
extern "C" {
FILE * fopen(const char * p, const char * m) {
    static auto real = (FILE * (*)(const char *, const char *)) dlsym(RTLD_NEXT, "fopen");
    note_open(p);
    return real(p, m);
}
FILE * fopen64(const char * p, const char * m) {
    static auto real = (FILE * (*)(const char *, const char *)) dlsym(RTLD_NEXT, "fopen64");
    note_open(p);
    return real(p, m);
}
#ifdef O_TMPFILE
#define TP_LOCKSTEP_OPEN_MODE_MASK (O_CREAT | O_TMPFILE)
#else
#define TP_LOCKSTEP_OPEN_MODE_MASK (O_CREAT)
#endif
int open(const char * p, int flags, ...) {
    static auto real = (int (*)(const char *, int, ...)) dlsym(RTLD_NEXT, "open");
    mode_t mode = 0;
    if (flags & TP_LOCKSTEP_OPEN_MODE_MASK) { va_list ap; va_start(ap, flags); mode = (mode_t) va_arg(ap, int); va_end(ap); }
    note_open(p);
    return real(p, flags, mode);
}
int open64(const char * p, int flags, ...) {
    static auto real = (int (*)(const char *, int, ...)) dlsym(RTLD_NEXT, "open64");
    mode_t mode = 0;
    if (flags & TP_LOCKSTEP_OPEN_MODE_MASK) { va_list ap; va_start(ap, flags); mode = (mode_t) va_arg(ap, int); va_end(ap); }
    note_open(p);
    return real(p, flags, mode);
}
int openat(int dirfd, const char * p, int flags, ...) {
    static auto real = (int (*)(int, const char *, int, ...)) dlsym(RTLD_NEXT, "openat");
    mode_t mode = 0;
    if (flags & TP_LOCKSTEP_OPEN_MODE_MASK) { va_list ap; va_start(ap, flags); mode = (mode_t) va_arg(ap, int); va_end(ap); }
    note_open(p);
    return real(dirfd, p, flags, mode);
}
}

// ---------------------------------------------------------------------------------------------------------------------
// stderr / log capture
// ---------------------------------------------------------------------------------------------------------------------
static std::mutex       g_log_mu;
static std::string      g_log;
static ggml_log_callback g_prev_log = nullptr;
static void *            g_prev_log_ud = nullptr;
static void log_cb(ggml_log_level lvl, const char * text, void * ud) {
    { std::lock_guard<std::mutex> lk(g_log_mu); g_log += text; }
    (void) lvl; (void) ud;
}
static void log_capture_begin() {
    { std::lock_guard<std::mutex> lk(g_log_mu); g_log.clear(); }
    llama_log_get(&g_prev_log, &g_prev_log_ud);
    llama_log_set(log_cb, nullptr);
}
static std::string log_capture_end() {
    llama_log_set(g_prev_log, g_prev_log_ud);
    std::lock_guard<std::mutex> lk(g_log_mu);
    return g_log;
}

struct stderr_capture {
    int   saved = -1;
    FILE * tmp   = nullptr;
    void begin() { fflush(stderr); saved = dup(2); tmp = tmpfile(); dup2(fileno(tmp), 2); }
    std::string end() {
        fflush(stderr);
        dup2(saved, 2);
        close(saved);
        rewind(tmp);
        std::string s; char buf[1024]; size_t n;
        while ((n = fread(buf, 1, sizeof(buf), tmp)) > 0) s.append(buf, n);
        fclose(tmp);
        return s;
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// tiny synthetic model: the test-glm-dsa-tp layout (12 heads: 3 ranks get 4 heads each) -- layers 0-2 dense, 3 DSA, 4 KDA + MoE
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

static std::string write_tiny_gguf(const char * name, bool with_vocab = false) {
    const auto specs = tensor_specs(TINY);
    gguf_context * g = make_kv(TINY);
    if (with_vocab) {
        // a minimal SPM vocabulary so a server can detokenize sampled ids (the default tiny model has no vocab: tests use raw ids)
        std::vector<std::string> toks = { "<unk>", "<s>", "</s>" };
        for (uint32_t i = toks.size(); i < TINY.vocab; ++i) toks.push_back("t" + std::to_string(i));
        std::vector<const char *> ptrs;
        for (auto & t : toks) ptrs.push_back(t.c_str());
        std::vector<float>   scores(toks.size(), 0.f);
        std::vector<int32_t> types(toks.size(), 1);
        types[0] = 2; types[1] = 3; types[2] = 3;
        gguf_set_val_str(g, "tokenizer.ggml.model", "llama");
        gguf_set_arr_str(g, "tokenizer.ggml.tokens", ptrs.data(), ptrs.size());
        gguf_set_arr_data(g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
        gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
        gguf_set_val_u32(g, "tokenizer.ggml.unknown_token_id", 0);
        gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", 1);
        gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 2);
    }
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

static std::vector<float> row(llama_context * ctx, int i, int V) {
    const float * p = llama_get_logits_ith(ctx, i);
    CHECK(p);
    return std::vector<float>(p, p + V);
}
static double max_abs(const std::vector<float> & a) { double m = 0; for (float x : a) m = std::max(m, (double) std::fabs(x)); return m; }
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
static int dec(llama_context * ctx, const std::vector<llama_token> & t, int first, int n) {
    batch_in b(t, first, n);
    return llama_decode(ctx, b.b);
}
static int n_vocab_of(llama_model * m) { return (int) llama_vocab_n_tokens(llama_model_get_vocab(m)); }

static llama_context_params make_cp(uint32_t n_ctx, uint32_t n_batch, uint32_t n_ubatch, uint32_t n_spec_rollback = 0) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = n_batch; cp.n_ubatch = n_ubatch; cp.n_seq_max = 1;
    cp.n_threads = g_nt; cp.n_threads_batch = g_nt;
    cp.n_spec_rollback = n_spec_rollback;
    return cp;
}

// the single-process reference: plain model + context, no TP, no command layer
struct single_ref {
    llama_model *   model = nullptr;
    llama_context * ctx   = nullptr;
    int                  V     = 0;
    void load(const std::string & path, const llama_context_params & cp) {
        llama_model_params mp = llama_model_default_params();
        mp.use_mmap = true; mp.n_gpu_layers = 0;
        model = llama_model_load_from_file(path.c_str(), mp);
        CHECK(model);
        V = n_vocab_of(model);
        ctx = llama_init_from_model(model, cp);
        CHECK(ctx);
    }
    void free_all() {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
        ctx = nullptr; model = nullptr;
    }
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

using sclk = std::chrono::steady_clock;
static double since(sclk::time_point t0) { return std::chrono::duration<double>(sclk::now() - t0).count(); }

// ---------------------------------------------------------------------------------------------------------------------
// the lockstep rig: rank 0 = this thread (hub), ranks 1 and 2 = tp_worker_run on their own threads
// ---------------------------------------------------------------------------------------------------------------------
struct lrig {
    std::string               path;
    std::vector<double>       shares;
    bool                      wire_f32 = true;
    int                       comm_timeout_ms = 20000;
    std::unique_ptr<tp_comm>  hub;
    std::atomic<tp_comm *>    wcomm[2] = { nullptr, nullptr };
    tp_model_config           cfg0;
    llama_model *        model = nullptr;
    llama_context *      ctx   = nullptr;
    std::thread               wth[2];
    std::atomic<int>          wstate[2] = { 0, 0 };  // 0 running, 1 returned true, 2 returned false
    std::string               werr[2];
    tp_worker_hooks           hooks[2];
    bool                      up = false;
    // liveness knobs (scaled down in the tests that exercise them; 0 = production defaults)
    int                       idle_ms = 0, bringup_ms = 0, keepalive_ms = 3000, hb_interval_ms = 0, hb_timeout_ms = 0;
    int                       ready_delay_ms[2] = { 0, 0 };
    bool                      skip_finish = false;   // the hub never finishes bring-up (never sends GO)
    std::atomic<int64_t>      ready_us[2] = { 0, 0 };
};

static bool lrig_up(lrig & g, const std::string & path, const llama_context_params & cp, const std::vector<double> & shares,
                    std::string * err = nullptr, bool wire_f32 = true) {
    g.path = path; g.shares = shares; g.wire_f32 = wire_f32;
    uint16_t port = 0;
    int fd = tp_listen(0, &port);
    CHECK(fd >= 0);
    for (int r = 1; r <= 2; ++r) {
        g.wth[r - 1] = std::thread([&g, r, port, wire_f32]() {
            g_track_thread = true;
            tp_config c;
            c.rank = r; c.n_ranks = 3; c.shares = g.shares; c.build_hash = "t3"; c.connect_timeout_ms = 30000; c.wire_f32 = wire_f32;
            c.peers = { "127.0.0.1:" + std::to_string(port) };
            std::unique_ptr<tp_comm> comm = tp_comm::create(c);
            if (!comm) { g.werr[r - 1] = "comm create failed"; g.wstate[r - 1] = 2; return; }
            comm->set_timeout_ms(g.comm_timeout_ms);
            comm->set_spin_us(200);
            g.wcomm[r - 1] = comm.get();
            tp_worker_config wc;
            wc.mparams = llama_model_default_params();
            wc.mparams.use_mmap = false; wc.mparams.n_gpu_layers = 0;
            wc.n_threads = g_nt; wc.n_threads_batch = g_nt;
            if (g.idle_ms > 0) wc.idle_timeout_ms = g.idle_ms;
            if (g.bringup_ms > 0) wc.bringup_timeout_ms = g.bringup_ms;
            wc.test_ready_delay_ms = g.ready_delay_ms[r - 1];
            std::string e;
            const bool ok = tp_worker_run(*comm, wc, &g.hooks[r - 1], &e);
            g.werr[r - 1] = e;
            g.wcomm[r - 1] = nullptr;
            g.wstate[r - 1] = ok ? 1 : 2;
        });
    }
    tp_config c;
    c.rank = 0; c.n_ranks = 3; c.shares = shares; c.build_hash = "t3"; c.connect_timeout_ms = 30000; c.wire_f32 = wire_f32; c.listen_fd = fd;
    g.hub = tp_comm::create(c);
    CHECK(g.hub);
    g.hub->set_timeout_ms(g.comm_timeout_ms);
    g.hub->set_spin_us(200);
    std::string e;
    if (!tp_hub_send_bringup(*g.hub, path, cp, &e)) {
        if (err) *err = e;
        return false;
    }
    g.cfg0.comm = g.hub.get(); g.cfg0.rank = 0; g.cfg0.n_ranks = 3; g.cfg0.shares = shares; g.cfg0.stream_to_workers = true;
    llama_model_params mp = llama_model_default_params();
    mp.use_mmap = false; mp.n_gpu_layers = 0; mp.tp = &g.cfg0;
    g.model = llama_model_load_from_file(path.c_str(), mp);
    CHECK(g.model);
    g.ctx = llama_init_from_model(g.model, cp);
    CHECK(g.ctx);
    if (g.skip_finish) {
        return true; // the workers are (or will be) READY and wait for a hub that never speaks
    }
    if (g.hb_interval_ms > 0) tp_cmd_layer_of(g.model)->set_heartbeat(g.hb_interval_ms, g.hb_timeout_ms);
    if (!tp_hub_finish_bringup(*g.hub, g.model, 600000, &e, g.keepalive_ms)) {
        if (err) *err = e;
        return false;
    }
    g.up = true;
    return true;
}

// clean shutdown: SHUTDOWN to the workers, join, free
static void lrig_down(lrig & g) {
    if (g.model) tp_cmd_shutdown(g.model);
    for (int i = 0; i < 2; ++i) if (g.wth[i].joinable()) g.wth[i].join();
    if (g.ctx) llama_free(g.ctx);
    if (g.model) llama_model_free(g.model);
    g.ctx = nullptr; g.model = nullptr;
    g.hub.reset();
}

static void wait_workers_done(lrig & g, double seconds) {
    auto t0 = sclk::now();
    while ((g.wstate[0] == 0 || g.wstate[1] == 0) && since(t0) < seconds) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    CHECKF(g.wstate[0] != 0 && g.wstate[1] != 0, "workers still running after %.1f s (states %d %d)", seconds, g.wstate[0].load(), g.wstate[1].load());
}

static std::string g_tiny_path;
static std::string tiny_path() {
    if (g_tiny_path.empty()) g_tiny_path = write_tiny_gguf("glm-dsa-tiny-lockstep.gguf");
    return g_tiny_path;
}

// ---------------------------------------------------------------------------------------------------------------------
// test_command_roundtrip
// ---------------------------------------------------------------------------------------------------------------------
static void expect_equal_batches(const llama_batch & a, const llama_batch & b) {
    CHECK(a.n_tokens == b.n_tokens);
    CHECK((a.token != nullptr) == (b.token != nullptr));
    CHECK((a.pos != nullptr) == (b.pos != nullptr));
    CHECK((a.n_seq_id != nullptr) == (b.n_seq_id != nullptr));
    CHECK((a.seq_id != nullptr) == (b.seq_id != nullptr));
    CHECK((a.logits != nullptr) == (b.logits != nullptr));
    for (int i = 0; i < a.n_tokens; ++i) {
        if (a.token) CHECK(a.token[i] == b.token[i]);
        if (a.pos) CHECK(a.pos[i] == b.pos[i]);
        if (a.logits) CHECK(a.logits[i] == b.logits[i]);
        const int ns = a.n_seq_id ? a.n_seq_id[i] : 1;
        if (a.n_seq_id) CHECK(a.n_seq_id[i] == b.n_seq_id[i]);
        if (a.seq_id) for (int s = 0; s < ns; ++s) CHECK(a.seq_id[i][s] == b.seq_id[i][s]);
    }
}

static void test_command_roundtrip() {
    printf("test_command_roundtrip\n");
    std::mt19937 rng(5);
    // 1) fully populated, multi-seq ids per token, mixed logits flags
    for (int n : { 1, 2, 7, 64, 512 }) {
        std::vector<llama_token> tok(n); std::vector<llama_pos> pos(n); std::vector<int32_t> ns(n);
        std::vector<std::vector<llama_seq_id>> ids(n); std::vector<llama_seq_id *> ptr(n); std::vector<int8_t> lg(n);
        for (int i = 0; i < n; ++i) {
            tok[i] = rng() % 150000; pos[i] = (llama_pos) (rng() % 100000); ns[i] = 1 + rng() % 3;
            for (int s = 0; s < ns[i]; ++s) ids[i].push_back((llama_seq_id) (rng() % 8));
            ptr[i] = ids[i].data(); lg[i] = (int8_t) (rng() & 1);
        }
        llama_batch b = { n, tok.data(), nullptr, pos.data(), ns.data(), ptr.data(), lg.data() };
        std::vector<uint8_t> blob; std::string err;
        CHECK(tp_batch_serialize(b, blob, &err));
        tp_batch_owned o; CHECK(o.parse(blob.data(), blob.size(), &err));
        expect_equal_batches(b, o.b);
    }
    // 2) null arrays stay null (llama_batch_get_one style: no pos, no seq ids, no logits flags)
    {
        std::vector<llama_token> tok = { 5, 6, 7 };
        llama_batch b = { 3, tok.data(), nullptr, nullptr, nullptr, nullptr, nullptr };
        std::vector<uint8_t> blob; std::string err;
        CHECK(tp_batch_serialize(b, blob, &err));
        tp_batch_owned o; CHECK(o.parse(blob.data(), blob.size(), &err));
        expect_equal_batches(b, o.b);
        CHECK(!o.b.pos && !o.b.seq_id && !o.b.n_seq_id && !o.b.logits);
    }
    // 3) seq_id present, n_seq_id absent: one id per token
    {
        std::vector<llama_token> tok = { 1, 2 }; std::vector<llama_seq_id> s0 = { 3 }, s1 = { 4 };
        std::vector<llama_seq_id *> ptr = { s0.data(), s1.data() };
        llama_batch b = { 2, tok.data(), nullptr, nullptr, nullptr, ptr.data(), nullptr };
        std::vector<uint8_t> blob; std::string err;
        CHECK(tp_batch_serialize(b, blob, &err));
        tp_batch_owned o; CHECK(o.parse(blob.data(), blob.size(), &err));
        CHECK(o.b.seq_id && !o.b.n_seq_id && o.b.seq_id[0][0] == 3 && o.b.seq_id[1][0] == 4);
    }
    // 4) n_tokens == 0 survives (the symmetric -1 case must reach every rank); embeddings and negative n_tokens are refused
    {
        std::vector<llama_token> tok(1, 0);
        llama_batch b = { 0, tok.data(), nullptr, nullptr, nullptr, nullptr, nullptr };
        std::vector<uint8_t> blob; std::string err;
        CHECK(tp_batch_serialize(b, blob, &err));
        tp_batch_owned o; CHECK(o.parse(blob.data(), blob.size(), &err));
        CHECK(o.b.n_tokens == 0);
        float e[4] = {0};
        llama_batch be = { 1, nullptr, e, nullptr, nullptr, nullptr, nullptr };
        err.clear(); CHECK(!tp_batch_serialize(be, blob, &err)); CHECK(err.find("embedding") != std::string::npos);
        llama_batch bn = { -3, tok.data(), nullptr, nullptr, nullptr, nullptr, nullptr };
        err.clear(); CHECK(!tp_batch_serialize(bn, blob, &err)); CHECK(!err.empty());
    }
    // 5) garbage and truncation never crash and never parse
    {
        std::vector<llama_token> tok(40); std::vector<llama_pos> pos(40); std::vector<int32_t> ns(40, 1);
        std::vector<llama_seq_id> sq(40, 0); std::vector<llama_seq_id *> ptr(40); std::vector<int8_t> lg(40, 1);
        for (int i = 0; i < 40; ++i) { tok[i] = i; pos[i] = i; ptr[i] = &sq[i]; }
        llama_batch b = { 40, tok.data(), nullptr, pos.data(), ns.data(), ptr.data(), lg.data() };
        std::vector<uint8_t> blob; std::string err;
        CHECK(tp_batch_serialize(b, blob, &err));
        for (size_t cut = 0; cut < blob.size(); cut += 7) {
            tp_batch_owned o; std::string e;
            CHECK(!o.parse(blob.data(), cut, &e));
        }
        for (int it = 0; it < 2000; ++it) {
            std::vector<uint8_t> m = blob;
            for (int k = 0; k < 4; ++k) m[rng() % m.size()] ^= (uint8_t) (1u << (rng() % 8));
            tp_batch_owned o; std::string e;
            (void) o.parse(m.data(), m.size(), &e); // either outcome is fine, it must not crash or read out of bounds
        }
        std::vector<uint8_t> extra = blob; extra.push_back(0);
        tp_batch_owned o; CHECK(!o.parse(extra.data(), extra.size(), &err)); // trailing bytes
    }
    // 6) context parameters
    {
        llama_context_params p = make_cp(4096, 512, 256, 3);
        p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED; p.rope_freq_base = 12345.f; p.type_k = GGML_TYPE_F16;
        tp_ctx_wire w = tp_ctx_wire_from(p);
        llama_context_params q = make_cp(1, 2, 3, 0);
        const std::string diff = tp_ctx_wire_apply(w, q);
        CHECK(q.n_ctx == 4096 && q.n_batch == 512 && q.n_ubatch == 256 && q.n_spec_rollback == 3);
        CHECK(q.rope_freq_base == 12345.f && q.type_k == GGML_TYPE_F16 && q.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED);
        CHECK(diff.find("n_ctx") != std::string::npos);
        CHECK(q.n_threads == g_nt); // local fields untouched
        CHECK(!q.tp_split_ubatch);  // off on both sides
    }
    // 7) the split-ubatch flag is rank 0's: it travels to a worker that has it off, and back to off
    {
        llama_context_params p = make_cp(4096, 512, 256, 0);
        p.tp_split_ubatch = true;
        llama_context_params q = make_cp(4096, 512, 256, 0);
        const std::string diff = tp_ctx_wire_apply(tp_ctx_wire_from(p), q);
        CHECK(q.tp_split_ubatch && diff.find("tp_split_ubatch") != std::string::npos);
        p.tp_split_ubatch = false;
        q.tp_split_ubatch = true; // the worker's own value is overwritten
        tp_ctx_wire_apply(tp_ctx_wire_from(p), q);
        CHECK(!q.tp_split_ubatch);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// comm hardening
// ---------------------------------------------------------------------------------------------------------------------
static void test_proto_version_mismatch() {
    printf("test_proto_version_mismatch\n");
    CHECK(tp_config{}.proto_version == 2); // bumped when the HELLO layout changed (wire mode), Task 2
    stderr_capture cap; cap.begin();
    uint16_t port = 0; int fd = tp_listen(0, &port); CHECK(fd >= 0);
    std::unique_ptr<tp_comm> hub, leaf;
    std::thread a([&]() { tp_config c; c.rank = 0; c.n_ranks = 2; c.build_hash = "x"; c.listen_fd = fd; c.connect_timeout_ms = 5000; hub = tp_comm::create(c); });
    std::thread b([&]() { tp_config c; c.rank = 1; c.n_ranks = 2; c.build_hash = "x"; c.proto_version = 1; c.peers = { "127.0.0.1:" + std::to_string(port) }; c.connect_timeout_ms = 5000; leaf = tp_comm::create(c); });
    a.join(); b.join();
    const std::string log = cap.end();
    CHECK(!hub && !leaf);
    CHECKF(log.find("protocol version mismatch: hub 2, leaf 1") != std::string::npos, "log was: %s", log.c_str());
}

static void test_abort_concurrent_with_recv() {
    printf("test_abort_concurrent_with_recv (200 iterations)\n");
    std::mt19937 rng(11);
    for (int it = 0; it < 200; ++it) {
        uint16_t port = 0; int fd = tp_listen(0, &port); CHECK(fd >= 0);
        std::unique_ptr<tp_comm> hub, leaf;
        std::thread a([&]() { tp_config c; c.rank = 0; c.n_ranks = 2; c.build_hash = "x"; c.listen_fd = fd; c.connect_timeout_ms = 5000; hub = tp_comm::create(c); });
        std::thread b([&]() { tp_config c; c.rank = 1; c.n_ranks = 2; c.build_hash = "x"; c.peers = { "127.0.0.1:" + std::to_string(port) }; c.connect_timeout_ms = 5000; leaf = tp_comm::create(c); });
        a.join(); b.join();
        CHECK(hub && leaf);
        hub->set_timeout_ms(20000); leaf->set_timeout_ms(20000);
        // which side blocks and what it blocks in varies: recv_from with a long deadline, or a collective
        const int mode = it % 3;
        std::atomic<bool> got{false};
        auto t0 = sclk::now();
        std::thread owner([&]() {
            char buf[64];
            bool ok;
            if (mode == 0) ok = hub->recv_from(1, buf, sizeof(buf), 20000);
            else if (mode == 1) { std::vector<float> v(4096, 1.f); ok = hub->allreduce_sum_f16(v.data(), v.size()); }
            else { std::vector<char> big(64 << 20, 1); ok = hub->send_to(1, big.data(), big.size()) && hub->recv_from(1, buf, sizeof(buf), 20000); }
            CHECK(!ok);
            got = true;
        });
        std::this_thread::sleep_for(std::chrono::microseconds(rng() % 3000));
        std::thread aborter([&]() { hub->abort("test abort from another thread"); });
        aborter.join();
        owner.join();
        CHECKF(since(t0) < 3.0, "iteration %d took %.2f s", it, since(t0));
        CHECK(got.load());
        CHECK(!hub->ok());
        CHECK(hub->last_error().find("test abort") != std::string::npos);
        hub->abort("again"); // idempotent
        // the peer sees the connection go away
        char c;
        CHECK(!leaf->recv_from(0, &c, 1, 2000));
        leaf.reset(); hub.reset();
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// drivers shared by the model tests
// ---------------------------------------------------------------------------------------------------------------------
// greedy generation: prefill `prompt`, then n_new single-token decodes, each next token = argmax of the last row
struct gen_out { std::vector<llama_token> toks; std::vector<std::vector<float>> last_rows; };
static gen_out greedy(llama_context * ctx, const std::vector<llama_token> & prompt, int n_new, int V) {
    gen_out o;
    llama_memory_clear(llama_get_memory(ctx), true);
    CHECK(dec(ctx, prompt, 0, (int) prompt.size()) == 0);
    std::vector<float> r = row(ctx, (int) prompt.size() - 1, V);
    std::vector<llama_token> all = prompt;
    for (int i = 0; i < n_new; ++i) {
        o.last_rows.push_back(r);
        const llama_token t = (llama_token) argmax(r);
        o.toks.push_back(t);
        all.push_back(t);
        CHECK(dec(ctx, all, (int) all.size() - 1, 1) == 0);
        r = row(ctx, 0, V);
    }
    return o;
}

// ---------------------------------------------------------------------------------------------------------------------
// test_lockstep_greedy_identity + test_worker_bringup_without_gguf (they share one fixture rig: bring-up is the expensive part)
// ---------------------------------------------------------------------------------------------------------------------
static void test_fixture(const char * path) {
    printf("test_worker_bringup_without_gguf + test_lockstep_greedy_identity (fixture %s)\n", path);
    const int NNEW = 40;
    single_ref ref; ref.load(path, make_cp(512, 64, 32));
    const std::vector<llama_token> prompt = random_tokens(16, ref.V, 42);
    const gen_out want = greedy(ref.ctx, prompt, NNEW, ref.V);
    ref.free_all();

    const int untracked_before = g_untracked_gguf_opens.load();
    { std::lock_guard<std::mutex> lk(g_open_mu); g_tracked_opens.clear(); }
    lrig g;
    std::string err;
    auto t0 = sclk::now();
    CHECKF(lrig_up(g, path, make_cp(512, 64, 32), { 1, 1, 1 }, &err), "bring-up failed: %s", err.c_str());
    printf("    bring-up (hub reads the GGUF once, streams shards to 2 workers): %.1f s\n", since(t0));

    // ---- test_worker_bringup_without_gguf
    {
        std::lock_guard<std::mutex> lk(g_open_mu);
        int gguf_opens = 0;
        for (const auto & p : g_tracked_opens) { if (p.find(".gguf") != std::string::npos) gguf_opens++; }
        printf("    worker threads opened %zu files in total, %d of them .gguf; the hub thread opened .gguf files %d times\n",
               g_tracked_opens.size(), gguf_opens, g_untracked_gguf_opens.load() - untracked_before);
        CHECKF(gguf_opens == 0, "a worker opened the GGUF");
        CHECK(g_untracked_gguf_opens.load() > untracked_before); // the interposer works: it sees the hub's own opens
    }
    CHECK(g.model->hparams.tp_n_head_kda() == 22);
    // the workers' tensors are shards: their model is smaller than the hub's full replicated parts + shards
    tp_cmd_layer * layer = tp_cmd_layer_of(g.model);
    CHECK(layer && layer->enabled.load());
    CHECK(tp_hub_ping(g.model) == 0);

    // logits of the prompt at 1e-5 vs the single process, then the greedy run
    {
        llama_memory_clear(llama_get_memory(g.ctx), true);
        CHECK(dec(g.ctx, prompt, 0, 16) == 0);
        single_ref r2; r2.load(path, make_cp(512, 64, 32));
        CHECK(dec(r2.ctx, prompt, 0, 16) == 0);
        double worst = 0;
        for (int i = 0; i < 16; ++i) {
            const double e = rel(row(g.ctx, i, ref.V), row(r2.ctx, i, ref.V));
            worst = std::max(worst, e);
        }
        printf("    prompt logits vs single process (F32 wire): worst rel %.2e\n", worst);
        CHECKF(worst < 1e-5, "rel %.3e", worst);
        r2.free_all();
    }
    // ---- test_lockstep_greedy_identity
    {
        const gen_out got = greedy(g.ctx, prompt, NNEW, ref.V);
        int same = 0; double worst = 0;
        for (int i = 0; i < NNEW; ++i) {
            same += got.toks[i] == want.toks[i];
            worst = std::max(worst, rel(got.last_rows[i], want.last_rows[i]));
        }
        printf("    greedy %d tokens: %d identical, worst row rel %.2e\n", NNEW, same, worst);
        CHECK(same == NNEW);
        CHECKF(worst < 1e-5, "rel %.3e", worst);
        CHECK(tp_cmd_layer_of(g.model)->n_cmds.load() > NNEW);
    }
    lrig_down(g);
    wait_workers_done(g, 5);
    CHECK(g.wstate[0] == 1 && g.wstate[1] == 1); // both loops ended on SHUTDOWN
}

// ---------------------------------------------------------------------------------------------------------------------
// test_seq_rm_rollback_under_tp
// ---------------------------------------------------------------------------------------------------------------------
static void test_seq_rm_rollback_under_tp() {
    printf("test_seq_rm_rollback_under_tp\n");
    const std::string path = tiny_path();
    const int L = 12;
    // n_spec_rollback = 3 gives the recurrent memory snapshot rows, so seq_rm of the last 3 positions is legal (the server never
    // asks for more under TP: speculation is off, and seq_rm that cannot roll back returns false on every rank)
    for (int spec : { 3, 0 }) {
        single_ref ref; ref.load(path, make_cp(64, 16, 8, spec));
        const auto toks = random_tokens(L + 3, ref.V, 9);
        lrig g;
        std::string err;
        CHECKF(lrig_up(g, path, make_cp(64, 16, 8, spec), { 1, 1, 1 }, &err), "%s", err.c_str());

        llama_memory_t m_ref = llama_get_memory(ref.ctx), m_tp = llama_get_memory(g.ctx);
        for (int phase = 0; phase < 2; ++phase) {
            llama_memory_clear(m_ref, true); llama_memory_clear(m_tp, true);
            // prefill L tokens, then one-token steps
            CHECK(dec(ref.ctx, toks, 0, L) == 0); CHECK(dec(g.ctx, toks, 0, L) == 0);
            for (int k = 0; k < L; ++k) CHECK(rel(row(g.ctx, k, ref.V), row(ref.ctx, k, ref.V)) < 1e-5);
            // roll back the last 3 positions on both
            const bool r_ref = llama_memory_seq_rm(m_ref, 0, L - 3, -1);
            const bool r_tp  = llama_memory_seq_rm(m_tp, 0, L - 3, -1);
            printf("    n_spec_rollback=%d: seq_rm(last 3) single=%d tp=%d\n", spec, (int) r_ref, (int) r_tp);
            CHECK(r_ref == r_tp);
            CHECK(r_tp == (spec > 0));
            CHECK(llama_memory_seq_pos_max(m_tp, 0) == llama_memory_seq_pos_max(m_ref, 0));
            if (!r_tp) { // could not roll back: both must have stayed identical; clear and redo is the server's fallback
                break;
            }
            // redecode the same three positions with different tokens
            std::vector<llama_token> t2(toks.begin(), toks.begin() + L - 3);
            for (int k = 0; k < 3; ++k) t2.push_back(toks[L + k]);
            CHECK(dec(ref.ctx, t2, L - 3, 3) == 0); CHECK(dec(g.ctx, t2, L - 3, 3) == 0);
            for (int k = 0; k < 3; ++k) {
                const double e = rel(row(g.ctx, k, ref.V), row(ref.ctx, k, ref.V));
                CHECKF(e < 1e-5, "redecode row %d rel %.3e", k, e);
            }
            // and the group keeps working: one more step
            std::vector<llama_token> t3 = t2; t3.push_back(7);
            CHECK(dec(ref.ctx, t3, L, 1) == 0); CHECK(dec(g.ctx, t3, L, 1) == 0);
            CHECK(rel(row(g.ctx, 0, ref.V), row(ref.ctx, 0, ref.V)) < 1e-5);
        }
        CHECK(tp_hub_ping(g.model) == 0);
        lrig_down(g);
        wait_workers_done(g, 5);
        CHECK(g.wstate[0] == 1 && g.wstate[1] == 1);
        ref.free_all();
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// test_symmetric_errors_do_not_kill_group
// ---------------------------------------------------------------------------------------------------------------------
static void test_symmetric_errors_do_not_kill_group() {
    printf("test_symmetric_errors_do_not_kill_group\n");
    const std::string path = tiny_path();
    // n_ctx is padded up to 256 cells, n_batch 16: a 20-token batch exceeds n_batch (-1); sixteen 16-token batches fill the cache,
    // the next one has no slot (+1)
    single_ref ref; ref.load(path, make_cp(32, 16, 8));
    lrig g;
    std::string err;
    CHECKF(lrig_up(g, path, make_cp(32, 16, 8), { 1, 1, 1 }, &err), "%s", err.c_str());
    const auto toks = random_tokens(300, ref.V, 3);

    log_capture_begin();
    // -1: n_tokens == 0
    {
        std::vector<llama_token> t1(1, 0);
        llama_batch b0 = { 0, t1.data(), nullptr, nullptr, nullptr, nullptr, nullptr };
        CHECK(llama_decode(g.ctx, b0) == -1);
        CHECK(llama_decode(ref.ctx, b0) == -1);
    }
    // -1: batch larger than n_batch
    {
        batch_in b(toks, 0, 20);
        CHECK(llama_decode(g.ctx, b.b) == -1);
        batch_in b2(toks, 0, 20);
        CHECK(llama_decode(ref.ctx, b2.b) == -1);
    }
    // -1: sequence must continue at its position
    {
        batch_in b(toks, 5, 3);
        CHECK(llama_decode(g.ctx, b.b) == -1);
        batch_in b2(toks, 5, 3);
        CHECK(llama_decode(ref.ctx, b2.b) == -1);
    }
    for (int i = 0; i < 3; ++i) CHECK(g.wstate[0] == 0 && g.wstate[1] == 0 && g.hub->ok());
    CHECK(tp_hub_ping(g.model) == 0);

    // a valid decode still works on all ranks and matches
    CHECK(dec(g.ctx, toks, 0, 16) == 0); CHECK(dec(ref.ctx, toks, 0, 16) == 0);
    for (int k = 0; k < 16; ++k) CHECK(rel(row(g.ctx, k, ref.V), row(ref.ctx, k, ref.V)) < 1e-5);
    const int n_fill = (int) llama_n_ctx(ref.ctx);
    printf("    cache holds %d cells\n", n_fill);
    for (int first = 16; first < n_fill; first += 16) {
        CHECK(dec(g.ctx, toks, first, 16) == 0); CHECK(dec(ref.ctx, toks, first, 16) == 0);
    }
    // +1: no KV slot left
    {
        batch_in b(toks, n_fill, 4);
        const int r_tp = llama_decode(g.ctx, b.b);
        batch_in b2(toks, n_fill, 4);
        const int r_ref = llama_decode(ref.ctx, b2.b);
        printf("    KV full: tp %d single %d\n", r_tp, r_ref);
        CHECK(r_ref == 1 && r_tp == 1);
    }
    CHECK(g.hub->ok()); CHECK(g.wstate[0] == 0 && g.wstate[1] == 0);
    CHECK(tp_hub_ping(g.model) == 0);
    // free the slots and decode again: the group is intact and in step
    llama_memory_clear(llama_get_memory(g.ctx), true); llama_memory_clear(llama_get_memory(ref.ctx), true);
    CHECK(dec(g.ctx, toks, 0, 8) == 0); CHECK(dec(ref.ctx, toks, 0, 8) == 0);
    for (int k = 0; k < 8; ++k) {
        const double e = rel(row(g.ctx, k, ref.V), row(ref.ctx, k, ref.V));
        CHECKF(e < 1e-5, "row %d rel %.3e after the errors", k, e);
    }
    CHECK(dec(g.ctx, toks, 8, 1) == 0); CHECK(dec(ref.ctx, toks, 8, 1) == 0);
    CHECK(rel(row(g.ctx, 0, ref.V), row(ref.ctx, 0, ref.V)) < 1e-5);
    const std::string log = log_capture_end();
    CHECK(log.find("group is unusable") == std::string::npos); // nothing aborted the group
    lrig_down(g);
    wait_workers_done(g, 5);
    CHECK(g.wstate[0] == 1 && g.wstate[1] == 1);
    ref.free_all();
}

// ---------------------------------------------------------------------------------------------------------------------
// test_asymmetric_result_is_fatal
// ---------------------------------------------------------------------------------------------------------------------
static void test_asymmetric_result_is_fatal() {
    printf("test_asymmetric_result_is_fatal\n");
    const std::string path = tiny_path();
    lrig g;
    g.comm_timeout_ms = 3000;
    // rank 1 reports -1 for its SECOND decode although it computed fine (a rank-local divergence of the integer result)
    g.hooks[0].reply_hook = [](uint32_t op, uint32_t, int32_t r) -> int32_t {
        static std::atomic<int> n{0};
        if (op == TP_CMD_DECODE && n++ == 1) return -1;
        return r;
    };
    std::string err;
    CHECKF(lrig_up(g, path, make_cp(64, 16, 8), { 1, 1, 1 }, &err), "%s", err.c_str());
    const auto toks = random_tokens(32, n_vocab_of(g.model), 4);
    CHECK(dec(g.ctx, toks, 0, 8) == 0);
    stderr_capture cap; cap.begin();
    log_capture_begin();
    auto t0 = sclk::now();
    const int r = dec(g.ctx, toks, 8, 1);
    const double dt = since(t0);
    const std::string elog = cap.end();
    const std::string log = log_capture_end() + elog;
    printf("    asymmetric decode returned %d after %.3f s\n", r, dt);
    CHECK(r == TP_ERR_GROUP);
    CHECK(dt < 2.0);
    const std::string why = tp_cmd_layer_of(g.model)->error;
    printf("    rank 0 error: %s\n", why.c_str());
    CHECK(why.find("rank 1") != std::string::npos);
    CHECK(why.find("-1") != std::string::npos);
    CHECK(!g.hub->ok());
    // every later call fails at once, nothing hangs, nothing reaches the workers
    t0 = sclk::now();
    CHECK(dec(g.ctx, toks, 8, 1) == TP_ERR_GROUP);
    CHECK(!llama_memory_seq_rm(llama_get_memory(g.ctx), 0, 4, -1));
    CHECK(since(t0) < 0.5);
    // the other ranks leave their loops with an error
    wait_workers_done(g, 4);
    CHECK(g.wstate[0] == 2 && g.wstate[1] == 2);
    printf("    workers stopped: \"%s\" / \"%s\"\n", g.werr[0].c_str(), g.werr[1].c_str());
    CHECK(!g.werr[0].empty() && !g.werr[1].empty());
    lrig_down(g);
}

// ---------------------------------------------------------------------------------------------------------------------
// test_unsupported_call_fails_loudly
// ---------------------------------------------------------------------------------------------------------------------
// runs fn with LLAMA_TP_CKPT=0 and puts the operator's value back
static bool with_ckpt_off(const std::function<bool()> & fn) {
    struct restore {
        const char *      old_value = getenv("LLAMA_TP_CKPT"); // read once
        const bool        had       = old_value != nullptr;
        const std::string saved     = had ? old_value : "";
        ~restore() {
            if (had) setenv("LLAMA_TP_CKPT", saved.c_str(), 1); else unsetenv("LLAMA_TP_CKPT");
        }
    } guard;
    setenv("LLAMA_TP_CKPT", "0", 1);
    return fn();
}

static void test_unsupported_call_fails_loudly() {
    printf("test_unsupported_call_fails_loudly\n");
    const std::string path = tiny_path();
    lrig g;
    std::string err;
    CHECKF(lrig_up(g, path, make_cp(64, 16, 8), { 1, 1, 1 }, &err), "%s", err.c_str());
    tp_cmd_layer * layer = tp_cmd_layer_of(g.model);
    const auto toks = random_tokens(16, n_vocab_of(g.model), 6);
    CHECK(dec(g.ctx, toks, 0, 8) == 0);
    llama_memory_t mem = llama_get_memory(g.ctx);
    std::vector<uint8_t> buf(1 << 16);

    struct item { const char * name; std::function<bool()> fails; };
    const std::vector<item> items = {
        { "llama_memory_seq_add",      [&]() { llama_memory_seq_add(mem, 0, 0, 4, 1); return true; } },
        { "llama_memory_seq_div",      [&]() { llama_memory_seq_div(mem, 0, 0, 4, 2); return true; } },
        { "llama_memory_seq_cp",       [&]() { llama_memory_seq_cp(mem, 0, 1, -1, -1); return true; } },
        { "llama_memory_seq_keep",     [&]() { llama_memory_seq_keep(mem, 0); return true; } },
        // the checkpoint calls (PARTIAL_ONLY state, attention-only seq_rm) are collectives since Task 19; with LLAMA_TP_CKPT=0 they are refused
        { "llama_memory_seq_rm_attn_only", [&]() { return with_ckpt_off([&]() { return !llama_memory_seq_rm_attn_only(mem, 0, 4, -1); }); } },
        { "llama_memory_checkpoint_save",  [&]() { return llama_memory_checkpoint_save(mem, 0) == nullptr; } },
        { "llama_state_seq_get_size",  [&]() { return llama_state_seq_get_size(g.ctx, 0) == 0; } },
        { "llama_state_seq_get_size_ext", [&]() { return with_ckpt_off([&]() { return llama_state_seq_get_size_ext(g.ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0; }); } },
        { "llama_state_seq_get_data",  [&]() { return llama_state_seq_get_data(g.ctx, buf.data(), buf.size(), 0) == 0; } },
        { "llama_state_seq_get_data_ext", [&]() { return llama_state_seq_get_data_ext(g.ctx, buf.data(), buf.size(), 0, 0) == 0; } },
        { "llama_state_seq_set_data",  [&]() { return llama_state_seq_set_data(g.ctx, buf.data(), buf.size(), 0) == 0; } },
        { "llama_state_seq_set_data_ext", [&]() { return llama_state_seq_set_data_ext(g.ctx, buf.data(), buf.size(), 0, 0) == 0; } },
        { "llama_state_get_size",      [&]() { return llama_state_get_size(g.ctx) == 0; } },
        { "llama_state_get_data",      [&]() { return llama_state_get_data(g.ctx, buf.data(), buf.size()) == 0; } },
        { "llama_state_set_data",      [&]() { return llama_state_set_data(g.ctx, buf.data(), buf.size()) == 0; } },
        { "llama_state_save_file",     [&]() { return !llama_state_save_file(g.ctx, "/tmp/tp-lockstep-unsupported.bin", toks.data(), 4); } },
        { "llama_state_load_file",     [&]() { size_t n = 0; return !llama_state_load_file(g.ctx, "/tmp/tp-lockstep-unsupported.bin", nullptr, 0, &n); } },
        { "llama_state_seq_save_file", [&]() { return llama_state_seq_save_file(g.ctx, "/tmp/tp-lockstep-unsupported.bin", 0, toks.data(), 4) == 0; } },
        { "llama_state_seq_load_file", [&]() { size_t n = 0; return llama_state_seq_load_file(g.ctx, "/tmp/tp-lockstep-unsupported.bin", 0, nullptr, 0, &n) == 0; } },
        { "llama_set_warmup",          [&]() { llama_set_warmup(g.ctx, true); return true; } },
        { "llama_set_embeddings",      [&]() { llama_set_embeddings(g.ctx, true); return true; } },
        { "llama_set_causal_attn",     [&]() { llama_set_causal_attn(g.ctx, false); return true; } },
        // per-request backend sampling attaches sampler nodes to rank 0's graph only (review I1)
        { "llama_set_sampler",         [&]() {
              llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
              llama_sampler_chain_add(chain, llama_sampler_init_greedy());
              const bool r = llama_set_sampler(g.ctx, 0, chain);
              llama_sampler_free(chain);
              return !r; } },
        { "llama_set_layer_output_all_tokens", [&]() { llama_set_layer_output_all_tokens(g.ctx, true); return true; } },
    };
    // detaching a sampler (nullptr) is what the server does for every non-backend request: allowed, silent
    {
        log_capture_begin();
        CHECK(llama_set_sampler(g.ctx, 0, nullptr) || true);
        CHECK(log_capture_end().find("not supported under tensor parallelism") == std::string::npos);
    }
    // supports_checkpoint / can_shift are queries: they answer "no" without an error
    CHECK(!llama_memory_supports_checkpoint(mem));
    CHECK(!llama_memory_can_shift(mem));
    CHECK(llama_memory_spec_rollback_max(mem) == 0);
    for (const auto & it : items) {
        log_capture_begin();
        const int before = layer->n_unsupported.load();
        const bool ok = it.fails();
        const std::string log = log_capture_end();
        const std::string want = std::string(it.name) + " is not supported under tensor parallelism";
        CHECKF(ok, "%s did not return its failure value", it.name);
        CHECKF(log.find(want) != std::string::npos, "%s: no message naming the call; log was: %s", it.name, log.c_str());
        CHECKF(layer->n_unsupported.load() == before + 1, "%s: not counted", it.name);
        printf("    %-40s -> refused, logged\n", it.name);
    }
    // none of that touched the group: the position is unchanged, a decode and a seq_rm still work on all ranks
    CHECK(g.hub->ok());
    CHECK(llama_memory_seq_pos_max(mem, 0) == 7);
    CHECK(tp_hub_ping(g.model) == 0);
    CHECK(dec(g.ctx, toks, 8, 1) == 0);
    CHECK(g.wstate[0] == 0 && g.wstate[1] == 0);
    lrig_down(g);
    wait_workers_done(g, 5);
    CHECK(g.wstate[0] == 1 && g.wstate[1] == 1);
}

// ---------------------------------------------------------------------------------------------------------------------
// test_worker_loss_aborts_all
// ---------------------------------------------------------------------------------------------------------------------
static void test_worker_loss_aborts_all() {
    printf("test_worker_loss_aborts_all\n");
    const std::string path = tiny_path();
    for (int victim = 1; victim <= 2; ++victim) {
        lrig g;
        g.comm_timeout_ms = 3000;
        // the victim's comm dies right after it received the second DECODE (before it computes): mid-decode from everyone else's view
        g.hooks[victim - 1].before_exec = [&g, victim](uint32_t op, uint32_t) {
            static std::atomic<int> n[3];
            if (op == TP_CMD_DECODE && n[victim]++ == 1) {
                tp_comm * c = g.wcomm[victim - 1].load();
                if (c) c->abort("test: this worker's comm dies mid-decode");
            }
        };
        std::string err;
        CHECKF(lrig_up(g, path, make_cp(64, 16, 8), { 1, 1, 1 }, &err), "%s", err.c_str());
        const auto toks = random_tokens(32, n_vocab_of(g.model), 8);
        CHECK(dec(g.ctx, toks, 0, 8) == 0);
        stderr_capture cap; cap.begin();
        auto t0 = sclk::now();
        const int r = dec(g.ctx, toks, 8, 1);
        const double dt = since(t0);
        cap.end();
        printf("    victim rank %d: rank 0 decode returned %d after %.3f s\n", victim, r, dt);
        CHECK(r != 0);
        CHECK(dt < 2.5); // the bound: far below the comm timeout (3 s), the peers see EOF at once
        CHECK(!g.hub->ok());
        wait_workers_done(g, 4);
        CHECK(g.wstate[0] == 2 && g.wstate[1] == 2);
        // later calls fail at once
        t0 = sclk::now();
        CHECK(dec(g.ctx, toks, 8, 1) != 0);
        CHECK(since(t0) < 0.5);
        lrig_down(g);
    }
}


// ---------------------------------------------------------------------------------------------------------------------
// liveness (review I2): keepalive options, application heartbeat, group-failure callback
// ---------------------------------------------------------------------------------------------------------------------
// two-rank comm pair (hub = rank 0 in this thread's returned unique_ptr, leaf = out param)
static std::unique_ptr<tp_comm> make_pair_hub(std::unique_ptr<tp_comm> & leaf, bool raw_leaf, int * raw_fd = nullptr, const char * hash = "hb") {
    uint16_t port = 0; int fd = tp_listen(0, &port); CHECK(fd >= 0);
    std::unique_ptr<tp_comm> hub;
    std::thread a([&]() { tp_config c; c.rank = 0; c.n_ranks = 2; c.build_hash = hash; c.listen_fd = fd; c.connect_timeout_ms = 5000; hub = tp_comm::create(c); });
    std::thread b([&]() {
        if (!raw_leaf) {
            tp_config c; c.rank = 1; c.n_ranks = 2; c.build_hash = hash; c.peers = { "127.0.0.1:" + std::to_string(port) }; c.connect_timeout_ms = 5000;
            leaf = tp_comm::create(c);
            return;
        }
        // a raw socket "peer": valid HELLO, reads the ACK, then never reads or writes again and never closes
        int s = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in addr{}; addr.sin_family = AF_INET; addr.sin_port = htons(port); addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        CHECK(connect(s, (sockaddr *) &addr, sizeof(addr)) == 0);
        const std::string h = hash;
        uint32_t w[4 + 5] = { 0x31504d54u, 1, 0, (uint32_t) (20 + h.size()), 2, 1, 2, 1, (uint32_t) h.size() };
        std::string msg((const char *) w, sizeof(w)); msg += h;
        CHECK(send(s, msg.data(), msg.size(), 0) == (ssize_t) msg.size());
        char ack[16 + 64]; CHECK(recv(s, ack, 16, MSG_WAITALL) == 16);
        uint32_t len; memcpy(&len, ack + 12, 4); CHECK(len <= 64); CHECK(recv(s, ack + 16, len, MSG_WAITALL) == (ssize_t) len);
        *raw_fd = s;
    });
    a.join(); b.join();
    CHECK(hub);
    return hub;
}

static void test_heartbeat_detects_black_holed_peer() {
    printf("test_heartbeat_detects_black_holed_peer\n");
    // socket options on every link (hub and leaf)
    {
        std::unique_ptr<tp_comm> leaf; auto hub = make_pair_hub(leaf, false);
        CHECK(leaf);
        for (tp_comm * c : { hub.get(), leaf.get() }) {
            int ka = 0, idle = 0, intvl = 0, cnt = 0, uto = 0;
            CHECK(c->socket_options_for_test(c->rank() == 0 ? 1 : 0, &ka, &idle, &intvl, &cnt, &uto));
            CHECKF(ka == 1 && idle == 5 && intvl == 2 && cnt == 3 && uto == 15000, "rank %d: keepalive %d idle %d intvl %d cnt %d user_timeout %d", c->rank(), ka, idle, intvl, cnt, uto);
        }
    }
    // a peer whose kernel is alive but whose process never reads: keepalive probes are answered by its kernel, so only the
    // application heartbeat can see it
    int raw = -1;
    std::unique_ptr<tp_comm> leaf; auto hub = make_pair_hub(leaf, true, &raw);
    hub->set_timeout_ms(5000);
    auto L = std::make_shared<tp_cmd_layer>();
    L->comm = hub.get(); L->rank = 0; L->n_ranks = 2; L->enabled = true;
    std::atomic<int> fired{0}; std::string why; std::mutex mu;
    L->on_group_failure = [&](const std::string & w) { std::lock_guard<std::mutex> lk(mu); why = w; fired++; };
    auto t0 = sclk::now();
    L->set_heartbeat(100, 600); // ping every 100 ms of idleness, the reply is due within 600 ms
    while (fired.load() == 0 && since(t0) < 5.0) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    const double dt = since(t0);
    printf("    black-holed peer detected after %.2f s: %s\n", dt, why.c_str());
    CHECK(fired.load() == 1);
    CHECK(dt < 3.0);
    CHECK(why.find("rank 1") != std::string::npos);
    CHECK(!hub->ok());
    L->set_heartbeat(0, 0); // stops the thread
    close(raw);
}

static void test_idle_worker_survives_long_idle_with_pings() {
    printf("test_idle_worker_survives_long_idle_with_pings\n");
    std::unique_ptr<tp_comm> leaf; auto hub = make_pair_hub(leaf, false);
    CHECK(leaf);
    hub->set_timeout_ms(5000); leaf->set_timeout_ms(5000);
    auto L = std::make_shared<tp_cmd_layer>();
    L->comm = hub.get(); L->rank = 0; L->n_ranks = 2; L->enabled = true;
    std::atomic<int> fired{0};
    L->on_group_failure = [&](const std::string &) { fired++; };
    std::string werr; std::atomic<int> wstate{0};
    // the worker gives up after 600 ms without ANY frame (production: 15 s); idles for 3 s = 5x that, kept alive by the hub's pings
    std::thread w([&]() { wstate = tp_worker_loop(*leaf, nullptr, nullptr, &werr, 600) ? 1 : 2; });
    L->set_heartbeat(100, 2000);
    std::this_thread::sleep_for(std::chrono::milliseconds(3000));
    CHECK(wstate.load() == 0);
    CHECK(fired.load() == 0);
    CHECK(L->n_cmds.load() >= 15); // ~30 pings expected
    printf("    idle 3 s, %lld heartbeat pings, worker alive\n", (long long) L->n_cmds.load());
    // the hub goes quiet (heartbeat stopped, no commands): the worker must notice within its deadline, abort the group and leave
    auto t0 = sclk::now();
    L->set_heartbeat(0, 0);
    w.join();
    const double dt = since(t0);
    printf("    hub silent: worker left after %.2f s with: %s\n", dt, werr.c_str());
    CHECK(wstate.load() == 2);
    CHECK(dt < 2.0);
    CHECK(werr.find("heartbeat") != std::string::npos);
    CHECK(!leaf->ok()); // the worker aborted the group
}

static void test_group_failure_callback_fires_once() {
    printf("test_group_failure_callback_fires_once\n");
    std::unique_ptr<tp_comm> leaf; auto hub = make_pair_hub(leaf, false);
    CHECK(leaf);
    hub->set_timeout_ms(3000); leaf->set_timeout_ms(3000);
    auto L = std::make_shared<tp_cmd_layer>();
    L->comm = hub.get(); L->rank = 0; L->n_ranks = 2; L->enabled = true;
    std::atomic<int> fired{0}; std::string why; std::mutex mu;
    L->on_group_failure = [&](const std::string & w) { std::lock_guard<std::mutex> lk(mu); why = w; fired++; };
    std::string werr;
    std::thread w([&]() { (void) tp_worker_loop(*leaf, nullptr, nullptr, &werr, 5000); });
    CHECK(tp_hub_ping_layer(L.get()) == 0);
    CHECK(fired.load() == 0); // healthy: no callback
    L->set_heartbeat(50, 1000);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    leaf->abort("test: the worker's link dies");   // the worker side breaks
    w.join();
    auto t0 = sclk::now();
    while (fired.load() == 0 && since(t0) < 3.0) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    CHECK(fired.load() == 1);
    // several more failing commands and heartbeats: still exactly one notification
    for (int i = 0; i < 5; ++i) CHECK(tp_hub_ping_layer(L.get()) == TP_ERR_GROUP);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    L->set_heartbeat(0, 0);
    CHECKF(fired.load() == 1, "callback fired %d times", fired.load());
    { std::lock_guard<std::mutex> lk(mu); printf("    reason: %s\n", why.c_str()); CHECK(!why.empty()); }
    // an orderly shutdown is not a failure
    std::unique_ptr<tp_comm> leaf2; auto hub2 = make_pair_hub(leaf2, false);
    auto L2 = std::make_shared<tp_cmd_layer>();
    L2->comm = hub2.get(); L2->rank = 0; L2->n_ranks = 2; L2->enabled = true;
    std::atomic<int> fired2{0};
    L2->on_group_failure = [&](const std::string &) { fired2++; };
    std::string werr2; std::atomic<int> st2{0};
    std::thread w2([&]() { st2 = tp_worker_loop(*leaf2, nullptr, nullptr, &werr2, 5000) ? 1 : 2; });
    L2->set_heartbeat(50, 1000);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    tp_hub_shutdown_layer(L2.get());
    w2.join();
    CHECK(st2.load() == 1);
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    CHECK(fired2.load() == 0);
}

// ---------------------------------------------------------------------------------------------------------------------
// bring-up liveness (review N1): a READY worker must not time out while slower workers (or the hub) are still loading
// ---------------------------------------------------------------------------------------------------------------------
static void test_staggered_ready_survives() {
    printf("test_staggered_ready_survives\n");
    lrig g;
    g.comm_timeout_ms = 20000;
    g.idle_ms = 600;            // running deadline 0.6 s (production 15 s)
    g.bringup_ms = 30000;       // first-frame (bring-up) deadline
    g.keepalive_ms = 100;       // hub keepalive to READY workers while it waits (production 3 s)
    g.hb_interval_ms = 100; g.hb_timeout_ms = 3000;
    g.ready_delay_ms[1] = 2400; // worker 2 becomes READY 4x the running deadline after worker 1
    std::string err;
    auto t0 = sclk::now();
    CHECKF(lrig_up(g, tiny_path(), make_cp(64, 16, 8), { 1, 1, 1 }, &err), "%s", err.c_str());
    printf("    bring-up took %.2f s (worker 2 READY 2.4 s late; worker 1 waited with a 0.6 s deadline)\n", since(t0));
    CHECK(since(t0) > 2.3);
    CHECK(g.wstate[0] == 0 && g.wstate[1] == 0); // nobody timed out
    CHECK(g.hub->ok());
    // the group works: a decode, and the heartbeat keeps both alive through an idle spell longer than the deadline
    const auto toks = random_tokens(16, n_vocab_of(g.model), 12);
    CHECK(dec(g.ctx, toks, 0, 8) == 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    CHECK(dec(g.ctx, toks, 8, 1) == 0);
    CHECK(g.wstate[0] == 0 && g.wstate[1] == 0);
    lrig_down(g);
    wait_workers_done(g, 5);
    CHECK(g.wstate[0] == 1 && g.wstate[1] == 1);
}

static void test_worker_times_out_if_hub_never_goes() {
    printf("test_worker_times_out_if_hub_never_goes\n");
    lrig g;
    g.idle_ms = 500;          // must NOT be what ends the wait
    g.bringup_ms = 2500;      // the bring-up deadline: THIS is what ends it
    g.skip_finish = true;
    std::string err;
    CHECKF(lrig_up(g, tiny_path(), make_cp(64, 16, 8), { 1, 1, 1 }, &err), "%s", err.c_str());
    auto t0 = sclk::now();
    wait_workers_done(g, 8);
    const double dt = since(t0);
    printf("    workers left %.2f s after the hub finished loading: \"%s\"\n", dt, g.werr[0].c_str());
    CHECK(g.wstate[0] == 2 && g.wstate[1] == 2);
    CHECK(dt > 1.5);  // not the 0.5 s running deadline
    CHECK(dt < 5.0);  // not never
    CHECK(g.werr[0].find("bring-up timeout") != std::string::npos);
    for (int i = 0; i < 2; ++i) if (g.wth[i].joinable()) g.wth[i].join();
    if (g.ctx) llama_free(g.ctx);
    if (g.model) llama_model_free(g.model);
    g.ctx = nullptr; g.model = nullptr; g.hub.reset();
}

static void test_post_first_frame_deadline_applies() {
    printf("test_post_first_frame_deadline_applies\n");
    lrig g;
    g.idle_ms = 700;
    g.bringup_ms = 30000;   // generous: it must not be the one that fires
    g.hb_interval_ms = 100; g.hb_timeout_ms = 3000;
    std::string err;
    CHECKF(lrig_up(g, tiny_path(), make_cp(64, 16, 8), { 1, 1, 1 }, &err), "%s", err.c_str());
    // the GO ping was the first frame; now the hub goes silent
    tp_cmd_layer_of(g.model)->set_heartbeat(0, 0);
    auto t0 = sclk::now();
    wait_workers_done(g, 8);
    const double dt = since(t0);
    printf("    silent hub detected after %.2f s: \"%s\"\n", dt, g.werr[0].c_str());
    CHECK(g.wstate[0] == 2 && g.wstate[1] == 2);
    CHECK(dt < 2.5);   // the heartbeat deadline (0.7 s), not the 30 s bring-up timeout
    CHECK(g.werr[0].find("heartbeat") != std::string::npos);
    for (int i = 0; i < 2; ++i) if (g.wth[i].joinable()) g.wth[i].join();
    if (g.ctx) llama_free(g.ctx);
    if (g.model) llama_model_free(g.model);
    g.ctx = nullptr; g.model = nullptr; g.hub.reset();
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    llama_backend_init();
    // --write-tiny PATH: write the tiny synthetic glm-dsa GGUF used by these tests and exit (the server pytest uses it)
    if (argc == 3 && std::string(argv[1]) == "--write-tiny") {
        const std::string tmp = write_tiny_gguf("glm-dsa-tiny-lockstep-vocab.gguf", true);
        if (rename(tmp.c_str(), argv[2]) != 0) {
            // different filesystem: copy
            std::string cmd = "cp '" + tmp + "' '" + argv[2] + "'";
            CHECK(system(cmd.c_str()) == 0);
        }
        printf("wrote %s\n", argv[2]);
        return 0;
    }
    std::vector<std::string> want;
    for (int i = 1; i < argc; ++i) want.push_back(argv[i]);
    auto run = [&](const char * name) { return want.empty() || std::find(want.begin(), want.end(), name) != want.end(); };
#ifndef TP_LOCKSTEP_COMM_ONLY
    if (run("roundtrip"))   test_command_roundtrip();
#endif
    if (run("proto"))       test_proto_version_mismatch();
    if (run("abort"))       test_abort_concurrent_with_recv();
    if (run("heartbeat"))   test_heartbeat_detects_black_holed_peer();
    if (run("idle"))        test_idle_worker_survives_long_idle_with_pings();
    if (run("callback"))    test_group_failure_callback_fires_once();
    if (run("staggered"))   test_staggered_ready_survives();
    if (run("nohub"))       test_worker_times_out_if_hub_never_goes();
    if (run("firstframe"))  test_post_first_frame_deadline_applies();
#ifndef TP_LOCKSTEP_COMM_ONLY
    if (run("seq_rm"))      test_seq_rm_rollback_under_tp();
    if (run("symmetric"))   test_symmetric_errors_do_not_kill_group();
    if (run("asymmetric"))  test_asymmetric_result_is_fatal();
    if (run("unsupported")) test_unsupported_call_fails_loudly();
    if (run("loss"))        test_worker_loss_aborts_all();
    const char * gguf = getenv("GLM_DSA_TEST_GGUF");
    if (run("fixture")) {
        if (gguf && *gguf) test_fixture(gguf);
        else printf("=== fixture parts SKIP (GLM_DSA_TEST_GGUF not set; build it with tests/glm-dsa/make_test_gguf.py) ===\n");
    }
#endif
    llama_backend_free();
    printf("test-tp-lockstep: PASS\n");
    return 0;
}
