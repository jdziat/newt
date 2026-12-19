// GLM-5.3 (glm-dsa) prefix reuse under tensor parallelism (Task 19), CPU loopback: three ranks (rank 0 = the test thread driving the public API
// exactly like the server, ranks 1 and 2 = tp_worker_run). A context checkpoint is the recurrent (KDA) state, PARTIAL_ONLY: under TP
// llama_state_seq_get/set_data_ext gather every rank's shard to rank 0 and scatter them back (TP_CMD_STATE_GATHER / SCATTER).
//
//   [1] restore vs cold: bit-identical logits for the suffix after restore + attention-only truncation, at prefix lengths that are not
//       multiples of 4 (pool size) or 64 (KDA chunk), with the state dirtied (decoded past the checkpoint) before the restore
//   [2] restore then speculative rollback (snapshot rows of a spec-shaped batch after a restore), bit-exact vs the same steps without restore
//   [3] a snapshot redirect recorded BEFORE the restore must not survive it (regression guard: state_read clears spec.valid)
//   [4] restore then MTP decode: tokens equal the MTP-off run of the same split
//   [5] a checkpoint is refused (all-or-nothing, group alive, state untouched) for: another --tp-shares, another rank count, a bad magic,
//       a truncated blob
//   [6] LLAMA_TP_CHECK=1 throughout: the hashes agree on every rank after a restore and the group never failed
//   [7] LLAMA_TP_CKPT=0: checkpoints are refused again
#include "ggml-backend.h"
#include "gguf.h"

#include "arg.h"
#include "common.h"
#include "speculative.h"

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
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); fflush(stderr); _exit(1); } } while (0)
#define CHECKF(cond, ...) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d): ", #cond, __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); fflush(stderr); _exit(1); } } while (0)

static int g_nt = 2;
static const double TOL = 2e-5;
using sclk = std::chrono::steady_clock;

// ---------------------------------------------------------------------------------------------------------------------
// tiny synthetic models (12 heads so that 3 ranks split them): trunk only / trunk + NextN / MTP-only
// ---------------------------------------------------------------------------------------------------------------------
struct dims {
    uint32_t n_layer, n_embd, n_head, kda_head, topk, idx_heads, idx_dim, pool, n_expert, n_used, n_shared, n_dense_lead,
             n_ff_exp, n_ff, d_conv, n_lora_kv, n_lora_q, head_k, head_v, vocab;
};
static const dims TINY = { 5, 64, 12, 16, 32, 2, 8, 4, 6, 2, 1, 3, 24, 48, 4, 12, 24, 16, 16, 32 };

static gguf_context * make_kv(const dims & d, uint32_t n_nextn) {
    gguf_context * g = gguf_init_empty();
    auto u32 = [&](const char * k, uint32_t v) { gguf_set_val_u32(g, k, v); };
    gguf_set_val_str(g, "general.architecture", "glm-dsa");
    u32("glm-dsa.block_count", d.n_layer + n_nextn);
    if (n_nextn > 0) u32("glm-dsa.nextn_predict_layers", n_nextn);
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
    // a minimal vocabulary (common_speculative / sampling need token texts)
    gguf_set_val_str(g, "tokenizer.ggml.model", "none");
    return g;
}

struct tensor_spec { std::string name; std::vector<int64_t> ne; int kind; }; // kind: 0 random, 1 ones (norms), 2 negative (A)

// which: 0 = trunk only, 1 = trunk + NextN layer, 2 = NextN layer + token_embd / output (MTP-only GGUF)
static std::vector<tensor_spec> tensor_specs(const dims & d, int which) {
    const LLM_TN tn(LLM_ARCH_GLM_DSA);
    std::vector<tensor_spec> v;
    auto add = [&](const std::string & n, std::vector<int64_t> ne, int kind = 0) { v.push_back({ n, std::move(ne), kind }); };
    const int64_t E = d.n_embd, H = d.n_head, di = (int64_t) d.kda_head * H, hc_mix = 6 * 4;
    add(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { E, d.vocab });
    add(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { E }, 1);
    add(tn(LLM_TENSOR_OUTPUT, "weight"), { E, d.vocab });
    auto dsa_attn = [&](uint32_t i) {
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
    };
    auto moe = [&](uint32_t i) {
        add(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), { E, d.n_expert });
        add(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), { d.n_expert });
        add(tn(LLM_TENSOR_FFN_GATE_EXPS,   "weight", i), { E, d.n_ff_exp, d.n_expert });
        add(tn(LLM_TENSOR_FFN_DOWN_EXPS,   "weight", i), { d.n_ff_exp, E, d.n_expert });
        add(tn(LLM_TENSOR_FFN_UP_EXPS,     "weight", i), { E, d.n_ff_exp, d.n_expert });
        add(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), { E, (int64_t) d.n_ff_exp * d.n_shared });
        add(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), { (int64_t) d.n_ff_exp * d.n_shared, E });
        add(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), { E, (int64_t) d.n_ff_exp * d.n_shared });
    };
    for (uint32_t i = 0; which != 2 && i < d.n_layer; ++i) {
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
            dsa_attn(i);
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
            moe(i);
        }
    }
    if (which != 0) {
        const uint32_t i = d.n_layer; // the NextN layer: DSA block + MoE, no mHC
        add(tn(LLM_TENSOR_ATTN_NORM, "weight", i), { E }, 1);
        add(tn(LLM_TENSOR_FFN_NORM,  "weight", i), { E }, 1);
        dsa_attn(i);
        moe(i);
        add(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), { 2 * E, E });
        add(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), { E }, 1);
        add(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), { E }, 1);
        add(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), { E }, 1);
    }
    return v;
}

static std::string write_tiny_gguf(const char * name, int which) {
    const auto specs = tensor_specs(TINY, which);
    gguf_context * g = make_kv(TINY, which == 0 ? 0 : 1);
    // tokenizer: plain byte-ish tokens so that common_* helpers work
    {
        std::vector<std::string> toks;
        for (uint32_t i = 0; i < TINY.vocab; ++i) toks.push_back("t" + std::to_string(i));
        std::vector<const char *> p;
        for (auto & t : toks) p.push_back(t.c_str());
        gguf_set_arr_str(g, "tokenizer.ggml.tokens", p.data(), p.size());
        std::vector<int32_t> tt(TINY.vocab, 1);
        gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tt.data(), tt.size());
        std::vector<float> sc(TINY.vocab, 0.0f);
        gguf_set_arr_data(g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, sc.data(), sc.size());
    }
    size_t bytes = 0;
    for (const auto & s : specs) { int64_t n = 1; for (auto x : s.ne) n *= x; bytes += n * 4 + 256; }
    ggml_init_params ip = { bytes + 64u * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    CHECK(ctx);
    for (const auto & s : specs) {
        ggml_tensor * t = ggml_new_tensor(ctx, GGML_TYPE_F32, (int) s.ne.size(), s.ne.data());
        ggml_set_name(t, s.name.c_str());
        // weights depend on the tensor name only: the trunk is identical in all three files
        std::mt19937 rng((uint32_t) std::hash<std::string>{}(s.name));
        std::normal_distribution<float> nd(0.f, 0.1f);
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
// the lockstep rig (from test-tp-lockstep.cpp)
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
            wc.mparams.load_mode = LLAMA_LOAD_MODE_NONE; wc.mparams.n_gpu_layers = 0;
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
    mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.n_gpu_layers = 0; mp.tp = &g.cfg0;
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
    batch_in(const std::vector<llama_token> & t, int p0) {
        const int n = (int) t.size();
        tok = t;
        pos.resize(n); n_seq.assign(n, 1); seq.assign(n, 0); seq_ptr.resize(n); logits.assign(n, 1);
        for (int i = 0; i < n; ++i) { pos[i] = p0 + i; seq_ptr[i] = &seq[i]; }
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
static int dec(llama_context * ctx, const std::vector<llama_token> & t, int p0) {
    batch_in b(t, p0);
    return llama_decode(ctx, b.b);
}
static llama_context_params make_cp(uint32_t n_spec_rollback) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_seq_max = 1;
    cp.n_threads = g_nt; cp.n_threads_batch = g_nt;
    cp.n_spec_rollback = n_spec_rollback;
    return cp;
}
static double since(sclk::time_point t0) { return std::chrono::duration<double>(sclk::now() - t0).count(); }
static void wait_workers_done(lrig & g, double seconds) {
    auto t0 = sclk::now();
    while ((g.wstate[0] == 0 || g.wstate[1] == 0) && since(t0) < seconds) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    CHECKF(g.wstate[0] != 0 && g.wstate[1] != 0, "workers still running after %.1f s", seconds);
}
static void run_with_watchdog(const char * what, int seconds, const std::function<void()> & fn) {
    auto fut = std::async(std::launch::async, fn);
    if (fut.wait_for(std::chrono::seconds(seconds)) != std::future_status::ready) {
        fprintf(stderr, "HANG: %s did not finish within %d s\n", what, seconds);
        fflush(stderr);
        _exit(2);
    }
    fut.get();
}

struct gen_result {
    std::vector<llama_token> toks;
    std::vector<std::vector<float>> logits; // logits that produced toks[i] (plain runs)
    int n_steps = 0, n_drafted = 0, n_accepted = 0;
    double worst = 0;
};

// plain greedy decode on any context (single process or TP rank 0)
static gen_result greedy_plain(llama_context * ctx, const std::vector<llama_token> & prompt, int n_gen) {
    const int V = TINY.vocab;
    llama_memory_clear(llama_get_memory(ctx), true);
    gen_result r;
    CHECK(dec(ctx, prompt, 0) == 0);
    auto lg = row(ctx, (int) prompt.size() - 1, V);
    int pos = (int) prompt.size();
    for (int i = 0; i < n_gen; ++i) {
        r.logits.push_back(lg);
        const llama_token t = argmax(lg);
        r.toks.push_back(t);
        CHECK(dec(ctx, { t }, pos++) == 0);
        lg = row(ctx, 0, V);
    }
    return r;
}

static int first_diff(const std::vector<llama_token> & a, const std::vector<llama_token> & b, int n) {
    for (int i = 0; i < n; ++i) if (a[i] != b[i]) return i;
    return -1;
}

static llama_context * make_dft_ctx(llama_model * head) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256; cp.n_batch = 256; cp.n_ubatch = 256;
    cp.n_threads = g_nt; cp.n_threads_batch = g_nt;
    return llama_init_from_model(head, cp);
}

static common_params_speculative make_sp(llama_context * ctx_tgt, llama_context * ctx_dft, int n_draft) {
    common_params_speculative sp;
    sp.types = { COMMON_SPECULATIVE_TYPE_MTP };
    sp.draft.n_max = n_draft;
    sp.draft.n_min = 0;
    sp.draft.p_min = 0.0f;
    sp.draft.ctx_tgt = ctx_tgt;
    sp.draft.ctx_dft = ctx_dft;
    return sp;
}

static llama_tokens spec_draft_one(common_speculative * spec, const common_params_speculative & sp, const llama_tokens & cache, llama_token id_last) {
    llama_tokens draft;
    auto & dp = common_speculative_get_draft_params(spec, 0);
    dp.drafting = true;
    dp.n_max    = sp.draft.n_max;
    dp.pos0     = (llama_pos) cache.size();
    dp.id_last  = id_last;
    dp.prompt   = &cache;
    dp.result   = &draft;
    common_speculative_draft(spec);
    return draft;
}

static tp_graph_state * tp_state_of(llama_context * ctx) { return ctx->get_model().tp_state.get(); }

// ---------------------------------------------------------------------------------------------------------------------
// checkpoint helpers (the server's calls)
// ---------------------------------------------------------------------------------------------------------------------
static const llama_state_seq_flags CK = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;

static std::vector<uint8_t> ckpt_get(llama_context * ctx) {
    const size_t n = llama_state_seq_get_size_ext(ctx, 0, CK);
    CHECK(n > 0);
    std::vector<uint8_t> b(n);
    CHECK(llama_state_seq_get_data_ext(ctx, b.data(), n, 0, CK) == n);
    return b;
}
static size_t ckpt_set(llama_context * ctx, const std::vector<uint8_t> & b) {
    return llama_state_seq_set_data_ext(ctx, b.data(), b.size(), 0, CK);
}
static bool alive(llama_model * m) {
    tp_cmd_layer * L = tp_cmd_layer_of(m);
    std::lock_guard<std::mutex> lk(L->mu);
    return !L->dead;
}
// prefill [from, to) of toks in ubatch-sized pieces (logits for every token: the last row of each piece is the one callers read)
static void prefill(llama_context * ctx, const std::vector<llama_token> & toks, int from, int to) {
    for (int p = from; p < to; p += 64) {
        const int e = std::min(to, p + 64);
        CHECK(dec(ctx, std::vector<llama_token>(toks.begin() + p, toks.begin() + e), p) == 0);
    }
}
static std::vector<std::vector<float>> dec_rows(llama_context * ctx, const std::vector<llama_token> & t, int p0) {
    CHECK(dec(ctx, t, p0) == 0);
    std::vector<std::vector<float>> r;
    for (int i = 0; i < (int) t.size(); ++i) r.push_back(row(ctx, i, TINY.vocab));
    return r;
}
static bool same_bits(const std::vector<std::vector<float>> & a, const std::vector<std::vector<float>> & b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) if (a[i].size() != b[i].size() || memcmp(a[i].data(), b[i].data(), a[i].size() * sizeof(float)) != 0) return false;
    return true;
}

// what the server does after a checkpoint restore at prefix length L: attention-only truncation to L
static void restore_at(llama_context * ctx, const std::vector<uint8_t> & blob, int L) {
    CHECKF(ckpt_set(ctx, blob) == blob.size(), "restore failed");
    CHECK(llama_memory_seq_rm_attn_only(llama_get_memory(ctx), 0, L, -1));
    CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == L - 1);
}

// [1]
static void test_restore_vs_cold(lrig & g) {
    printf("== [1] restore vs cold ==\n");
    llama_context * ctx = g.ctx;
    auto * mem = llama_get_memory(ctx);
    for (int L : { 13, 30, 70, 131 }) {
        const int N = L + 21;
        const auto toks = random_tokens(N + 8, TINY.vocab, 700 + L);
        const std::vector<llama_token> suffix(toks.begin() + L, toks.begin() + N);
        // cold: prefix then suffix, no checkpoint involved
        llama_memory_clear(mem, true);
        prefill(ctx, toks, 0, L);
        const auto cold = dec_rows(ctx, suffix, L);
        // checkpointed run: the same, with a checkpoint at L and the state dirtied past it
        llama_memory_clear(mem, true);
        prefill(ctx, toks, 0, L);
        const std::vector<uint8_t> blob = ckpt_get(ctx);
        const auto first = dec_rows(ctx, suffix, L);
        CHECKF(same_bits(first, cold), "L=%d: taking a checkpoint changed the next logits", L);
        prefill(ctx, toks, N, N + 8); // positions beyond: the state is ahead of the checkpoint now
        restore_at(ctx, blob, L);
        const auto restored = dec_rows(ctx, suffix, L);
        CHECKF(same_bits(restored, cold), "L=%d: restored suffix logits differ from the cold run", L);
        // a second restore of the same blob (a checkpoint is reusable) after a different continuation
        const auto other = random_tokens(9, TINY.vocab, 900 + L);
        CHECK(dec(ctx, other, N) == 0);
        restore_at(ctx, blob, L);
        CHECKF(same_bits(dec_rows(ctx, suffix, L), cold), "L=%d: second restore differs", L);
        printf("    L=%d (L%%4=%d, L%%64=%d): blob %zu bytes, %d suffix rows bit-identical to cold\n", L, L % 4, L % 64, blob.size(), (int) cold.size());
        CHECK(alive(g.model));
    }
}

// [2] and [3]
static void test_restore_rollback(lrig & g) {
    printf("== [2] restore then speculative rollback, [3] stale snapshot redirect ==\n");
    llama_context * ctx = g.ctx;
    auto * mem = llama_get_memory(ctx);
    const int L = 22;
    const auto toks = random_tokens(L + 12, TINY.vocab, 1234);
    const std::vector<llama_token> verify(toks.begin() + L, toks.begin() + L + 3);
    {
        std::vector<std::vector<float>> ref, got;
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<std::vector<float>> out;
            llama_memory_clear(mem, true);
            prefill(ctx, toks, 0, L);
            if (pass == 1) {
                const auto blob = ckpt_get(ctx);
                prefill(ctx, toks, L, L + 7);
                restore_at(ctx, blob, L);
            }
            for (auto & r : dec_rows(ctx, verify, L)) out.push_back(r);
            CHECK(llama_memory_seq_rm(mem, 0, L + 2, -1));
            CHECK(llama_memory_seq_pos_max(mem, 0) == L + 1);
            for (auto & r : dec_rows(ctx, { toks[L + 9] }, L + 2)) out.push_back(r);
            (pass == 0 ? ref : got) = out;
        }
        CHECKF(same_bits(ref, got), "restore then rollback: logits differ from the run without a restore");
        printf("    rollback after a restore: %zu rows bit-identical to the run without one\n", got.size());
    }
    // [3] a redirect recorded before the restore: run X (spec batch ends at L-1), checkpoint run Y (same positions, other tokens), restore Y
    {
        const int P = 20; // checkpoint position P - 1
        const auto y = random_tokens(P + 4, TINY.vocab, 4001), x = random_tokens(P + 4, TINY.vocab, 4002);
        std::vector<llama_token> yt = y, xt = x;
        for (int i = 0; i < P - 3; ++i) xt[i] = yt[i];   // same prefix, different last three tokens
        llama_memory_clear(mem, true);
        prefill(ctx, yt, 0, P - 3);
        CHECK(dec(ctx, { yt[P - 3], yt[P - 2], yt[P - 1] }, P - 3) == 0);
        const auto blob = ckpt_get(ctx);                  // state after Y at position P - 1
        llama_memory_clear(mem, true);
        prefill(ctx, xt, 0, P - 3);
        CHECK(dec(ctx, { xt[P - 3], xt[P - 2], xt[P - 1] }, P - 3) == 0); // a spec-shaped last ubatch ending at P - 1: the snapshot rows hold X
        CHECKF(ckpt_set(ctx, blob) == blob.size(), "restore failed");
        // a regression guard: find_slot (the single-sequence restore path) and clear() already reset the redirect, so this passes without the
        // explicit `spec = {}` in state_read too (checked); it fails if a future restore path keeps the redirect
        const bool ok = llama_memory_seq_rm(mem, 0, P - 1, -1);
        CHECKF(!ok, "a seq_rm after a restore was redirected to a pre-restore snapshot row");
        printf("    stale snapshot redirect after a restore is refused\n");
        CHECK(alive(g.model));
    }
}

// [4]
static void test_restore_mtp(lrig & g, llama_model * head) {
    printf("== [4] restore then MTP decode ==\n");
    llama_context * ctx = g.ctx;
    auto * mem = llama_get_memory(ctx);
    const int V = TINY.vocab, n_gen = 60, L = 19;
    const auto prompt = random_tokens(L + 14, V, 2024);
    // MTP-off reference with the same split: prefix, then suffix
    auto start = [&](bool via_restore) {
        llama_memory_clear(mem, true);
        prefill(ctx, prompt, 0, L);
        if (via_restore) {
            const auto blob = ckpt_get(ctx);
            prefill(ctx, prompt, L, (int) prompt.size());
            restore_at(ctx, blob, L);
        }
        CHECK(dec(ctx, std::vector<llama_token>(prompt.begin() + L, prompt.end()), L) == 0);
        return argmax(row(ctx, (int) prompt.size() - L - 1, V));
    };
    std::vector<llama_token> plain;
    {
        llama_token id = start(false);
        int pos = (int) prompt.size();
        for (int i = 0; i < n_gen; ++i) { plain.push_back(id); CHECK(dec(ctx, { id }, pos++) == 0); id = argmax(row(ctx, 0, V)); }
    }
    for (int nd : { 1, 3 }) {
        llama_context * ctx_dft = make_dft_ctx(head);
        CHECK(ctx_dft);
        common_params_speculative sp = make_sp(g.ctx, ctx_dft, nd);
        common_speculative * spec = common_speculative_init(sp, 1);
        CHECK(spec);
        llama_token id_last = start(true);
        common_speculative_begin(spec, 0, prompt);
        llama_tokens cache(prompt.begin(), prompt.end());
        std::vector<llama_token> got = { id_last };
        int drafted = 0, accepted = 0;
        while ((int) got.size() < n_gen) {
            llama_tokens draft = spec_draft_one(spec, sp, cache, id_last);
            const int P = (int) cache.size();
            std::vector<llama_token> b = { id_last };
            b.insert(b.end(), draft.begin(), draft.end());
            CHECK(dec(ctx, b, P) == 0);
            int acc = 0;
            llama_token next = -1;
            for (int i = 0; i <= (int) draft.size(); ++i) {
                next = argmax(row(ctx, i, V));
                if (i < (int) draft.size() && draft[i] == next) { acc++; continue; }
                break;
            }
            drafted += (int) draft.size(); accepted += acc;
            common_speculative_accept(spec, 0, (uint16_t) acc);
            cache.push_back(id_last);
            for (int i = 0; i < acc; ++i) { cache.push_back(draft[i]); got.push_back(draft[i]); }
            if (acc < (int) draft.size()) CHECK(llama_memory_seq_rm(mem, 0, (llama_pos) cache.size(), -1));
            got.push_back(next);
            id_last = next;
        }
        got.resize(n_gen);
        const int fd = first_diff(got, plain, n_gen);
        printf("    draft max %d: %d drafted, %d accepted, first difference vs MTP-off %d\n", nd, drafted, accepted, fd);
        CHECK(fd < 0);
        common_speculative_free(spec);
        llama_free(ctx_dft);
    }
}

// [5]
static void test_refusals(lrig & g, const std::vector<uint8_t> & foreign_blob) {
    printf("== [5] refused checkpoints ==\n");
    llama_context * ctx = g.ctx;
    auto * mem = llama_get_memory(ctx);
    const int L = 17;
    const auto toks = random_tokens(L + 10, TINY.vocab, 55);
    llama_memory_clear(mem, true);
    prefill(ctx, toks, 0, L);
    const std::vector<uint8_t> blob = ckpt_get(ctx);
    const llama_pos pmax = llama_memory_seq_pos_max(mem, 0); // the state every refusal must leave untouched
    auto refused = [&](const char * what, std::vector<uint8_t> b) {
        const int64_t before = tp_cmd_layer_of(g.model)->n_cmds.load();
        CHECKF(ckpt_set(ctx, b) == 0, "%s: the restore was accepted", what);
        CHECKF(tp_cmd_layer_of(g.model)->n_cmds.load() == before, "%s: a worker was told about a restore that rank 0 refused", what);
        CHECK(alive(g.model));
        CHECK(llama_memory_seq_pos_max(mem, 0) == pmax);
        printf("    refused: %s\n", what);
    };
    CHECKF(!foreign_blob.empty(), "no blob from the other group");
    refused("blob from a group with other --tp-shares", foreign_blob);
    { auto b = blob; b[0] ^= 0xff; refused("bad magic", b); }
    { auto b = blob; b[8] = 2; refused("another rank count", b); }
    { auto b = blob; b.pop_back(); refused("truncated blob", b); }
    { auto b = blob; b.resize(10); refused("truncated header", b); }
    { auto b = blob; b.push_back(0); refused("trailing byte", b); }
    // the group still works and the accepted checkpoint restores
    CHECKF(ckpt_set(ctx, blob) == blob.size(), "a valid checkpoint was refused after the refusals");
    CHECK(alive(g.model));
}

// [7]
static void test_kill_switch(lrig & g) {
    printf("== [7] LLAMA_TP_CKPT=0 ==\n");
    llama_context * ctx = g.ctx;
    const auto toks = random_tokens(20, TINY.vocab, 77);
    llama_memory_clear(llama_get_memory(ctx), true);
    prefill(ctx, toks, 0, 20);
    setenv("LLAMA_TP_CKPT", "0", 1);
    CHECK(!tp_ckpt_enabled());
    const int before = tp_cmd_layer_of(g.model)->n_unsupported.load();
    CHECK(llama_state_seq_get_size_ext(ctx, 0, CK) == 0);
    uint8_t dummy[8] = {};
    CHECK(llama_state_seq_set_data_ext(ctx, dummy, sizeof(dummy), 0, CK) == 0);
    CHECK(tp_cmd_layer_of(g.model)->n_unsupported.load() == before + 2);
    CHECK(!llama_memory_seq_rm_attn_only(llama_get_memory(ctx), 0, 10, -1));
    CHECK(tp_cmd_layer_of(g.model)->n_unsupported.load() == before + 3);
    unsetenv("LLAMA_TP_CKPT");
    CHECK(tp_ckpt_enabled());
    CHECK(!ckpt_get(ctx).empty());
    // full-state (flags 0) calls stay refused either way
    CHECK(llama_state_seq_get_size_ext(ctx, 0, (llama_state_seq_flags) 0) == 0);
    CHECK(alive(g.model));
    printf("    refused with the switch off, working with it on, full-state still refused\n");
}

static std::vector<uint8_t> make_foreign_blob(const std::string & path) {
    lrig g2;
    std::string err;
    CHECKF(lrig_up(g2, path, make_cp(3), { 2, 1, 1 }, &err, true), "bring-up (other shares) failed: %s", err.c_str());
    const auto toks = random_tokens(17, TINY.vocab, 55);
    llama_memory_clear(llama_get_memory(g2.ctx), true);
    prefill(g2.ctx, toks, 0, 17);
    auto b = ckpt_get(g2.ctx);
    lrig_down(g2);
    wait_workers_done(g2, 5);
    return b;
}

int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    g_nt = 2;
    llama_backend_init();
    const char * op_check = getenv("LLAMA_TP_CHECK");
    const char * op_ckpt  = getenv("LLAMA_TP_CKPT");
    const std::string saved_check = op_check ? op_check : "", saved_ckpt = op_ckpt ? op_ckpt : "";
    setenv("LLAMA_TP_CHECK", "1", 1);
    unsetenv("LLAMA_TP_CKPT"); // the feature is on unless the operator's environment says otherwise: the test pins it
    const std::string p1 = write_tiny_gguf("glm-dsa-tpck-full.gguf", 1);
    const std::string p2 = write_tiny_gguf("glm-dsa-tpck-head.gguf", 2);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * head = llama_model_load_from_file(p2.c_str(), mp);
    CHECK(head);
    const std::vector<uint8_t> foreign = make_foreign_blob(p1);
    printf("blob from {2,1,1}: %zu bytes\n", foreign.size());

    lrig g;
    std::string err;
    auto t0 = sclk::now();
    llama_context_params cp = make_cp(3);
    cp.n_ctx = 512;
    CHECKF(lrig_up(g, p1, cp, { 1, 1, 1 }, &err, true), "bring-up failed: %s", err.c_str());
    printf("bring-up %.1f s\n", since(t0));
    run_with_watchdog("restore vs cold", 300, [&]() { test_restore_vs_cold(g); });
    run_with_watchdog("rollback", 120, [&]() { test_restore_rollback(g); });
    run_with_watchdog("mtp", 300, [&]() { test_restore_mtp(g, head); });
    run_with_watchdog("refusals", 120, [&]() { test_refusals(g, foreign); });
    run_with_watchdog("kill switch", 60, [&]() { test_kill_switch(g); });
    CHECK(tp_state_of(g.ctx)->check_every == 1 && !tp_state_of(g.ctx)->failed.load());
    printf("== [6] LLAMA_TP_CHECK=1: hashes agreed on every rank through all of the above, group alive ==\n");
    CHECK(alive(g.model));
    lrig_down(g);
    wait_workers_done(g, 5);
    llama_model_free(head);
    llama_backend_free();
    // put the operator's values back
    if (op_check) setenv("LLAMA_TP_CHECK", saved_check.c_str(), 1); else unsetenv("LLAMA_TP_CHECK");
    if (op_ckpt)  setenv("LLAMA_TP_CKPT",  saved_ckpt.c_str(),  1); else unsetenv("LLAMA_TP_CKPT");
    printf("test-glm-dsa-tp-ckpt: PASS\n");
    return 0;
}
