// GLM-5.3 (glm-dsa) MTP speculative decoding under tensor parallelism (Task 10), CPU loopback: three ranks (rank 0 = the test thread
// driving the public API exactly like the server, ranks 1 and 2 = tp_worker_run). The target is the FULL GGUF (trunk + NextN layer):
// under TP the NextN layer is excluded and the MTP head runs from a separate MTP-only GGUF as a plain (non-TP) model on rank 0.
//
//   [1] MTP-on greedy (--spec-type mtp, draft length 1 and 3) is token-identical to MTP-off greedy on the same TP group AND to the
//       single process, F32 wire; per-position verify logits match plain decode (2e-5); rejected drafts are rolled back with
//       llama_memory_seq_rm on every rank (a rank that disagreed would make the group fail)
//   [2] scripted drafts accepting 0 / 1 / 2 / 3 of 3 drafted tokens in rotation (forced mismatch paths, partial accepts)
//   [3] LLAMA_TP_CHECK=1 over all of the above: hidden / router / indexer hashes agree on every rank, the group never failed
//   [4] graph reuse: a stream of fixed 2-token verify batches reuses the cached graph on rank 0
//   [5] F16 wire: the same run completes cleanly (tokens compared with the F16 MTP-off run, difference printed)
//   [6] the guards: MTP survives tp_apply_server_guards only with --tp-wire f16 and a draft model, draft-max forced to 1
#include "llama.h"
#include "ggml.h"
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

static std::string write_tiny_gguf(const char * name, int which, bool spm_vocab = false) {
    const auto specs = tensor_specs(TINY, which);
    gguf_context * g = make_kv(TINY, which == 0 ? 0 : 1);
    if (spm_vocab) {
        // a minimal SPM vocabulary (as test-tp-lockstep --write-tiny) so a server can detokenize sampled ids; vocabulary type "none" aborts there
        std::vector<std::string> toks = { "<unk>", "<s>", "</s>" };
        for (uint32_t i = toks.size(); i < TINY.vocab; ++i) toks.push_back("t" + std::to_string(i));
        std::vector<const char *> p;
        for (auto & t : toks) p.push_back(t.c_str());
        std::vector<float>   sc(toks.size(), 0.f);
        std::vector<int32_t> tt(toks.size(), 1);
        tt[0] = 2; tt[1] = 3; tt[2] = 3;
        gguf_set_val_str(g, "tokenizer.ggml.model", "llama");
        gguf_set_arr_str(g, "tokenizer.ggml.tokens", p.data(), p.size());
        gguf_set_arr_data(g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, sc.data(), sc.size());
        gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tt.data(), tt.size());
        gguf_set_val_u32(g, "tokenizer.ggml.unknown_token_id", 0);
        gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", 1);
        gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 2);
    } else {
        // tokenizer: plain byte-ish tokens so that common_* helpers work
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

// speculative greedy decode: draft_fn(cache, id_last, step) gives the draft; verification is greedy; rejected drafts roll back with
// seq_rm (which, under TP, is a command to every rank). Mirrors the server's loop. ref (plain run) gives the per-position logits
// to compare the verify rows against.
using draft_fn_t = std::function<llama_tokens(const llama_tokens & cache, llama_token id_last, int step)>;
static gen_result greedy_spec(llama_context * ctx, const std::vector<llama_token> & prompt, int n_gen, int n_draft,
                              const draft_fn_t & draft_fn, const gen_result & ref, common_speculative * spec, common_params_speculative * sp) {
    const int V = TINY.vocab;
    auto * mem = llama_get_memory(ctx);
    llama_memory_clear(mem, true);
    if (spec) common_speculative_begin(spec, 0, prompt);
    gen_result r;
    llama_tokens cache(prompt.begin(), prompt.end());
    CHECK(dec(ctx, prompt, 0) == 0);
    llama_token id_last = argmax(row(ctx, (int) prompt.size() - 1, V));
    r.toks.push_back(id_last);
    int step = 0;
    while ((int) r.toks.size() < n_gen) {
        llama_tokens draft = draft_fn(cache, id_last, step++);
        CHECK((int) draft.size() <= n_draft);
        const int P = (int) cache.size();
        std::vector<llama_token> b = { id_last };
        b.insert(b.end(), draft.begin(), draft.end());
        CHECK(dec(ctx, b, P) == 0);
        int acc = 0;
        llama_token next = -1;
        for (int i = 0; i <= (int) draft.size(); ++i) {
            const auto lg = row(ctx, i, V);
            const int gpos = P + i - (int) prompt.size();
            if (gpos + 1 < (int) ref.logits.size()) {
                r.worst = std::max(r.worst, rel(lg, ref.logits[gpos + 1]));
            }
            next = argmax(lg);
            if (i < (int) draft.size() && draft[i] == next) { acc++; continue; }
            break;
        }
        r.n_steps++;
        r.n_drafted  += (int) draft.size();
        r.n_accepted += acc;
        if (spec) common_speculative_accept(spec, 0, (uint16_t) acc);
        cache.push_back(id_last);
        for (int i = 0; i < acc; ++i) { cache.push_back(draft[i]); r.toks.push_back(draft[i]); }
        if (acc < (int) draft.size()) {
            CHECK(llama_memory_seq_rm(mem, 0, (llama_pos) cache.size(), -1));
        }
        CHECK(llama_memory_seq_pos_max(mem, 0) == (llama_pos) cache.size() - 1);
        r.toks.push_back(next);
        id_last = next;
    }
    r.toks.resize(n_gen);
    (void) sp;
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

// one full TP session on a wire: MTP-off reference, MTP on (draft 1 / 3), scripted rejections, reuse
static void run_tp_session(const char * label, bool wire_f32, int n_spec, const std::string & full_path, llama_model * head,
                           const std::vector<gen_result> & single, const std::vector<std::vector<llama_token>> & prompts, int n_gen) {
    printf("== %s wire, n_spec_rollback %d ==\n", label, n_spec);
    setenv("LLAMA_TP_CHECK", "1", 1);
    lrig g;
    std::string err;
    auto t0 = sclk::now();
    CHECKF(lrig_up(g, full_path, make_cp(n_spec), { 1, 1, 1 }, &err, wire_f32), "bring-up failed: %s", err.c_str());
    printf("    bring-up %.1f s (target = FULL GGUF with a NextN layer; the TP group excludes it)\n", since(t0));
    CHECK(g.model->hparams.n_layer_nextn == 1);
    tp_graph_state * st = tp_state_of(g.ctx);
    CHECK(st && st->check_every == 1);
    int n_pass = 0;
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        const auto & prompt = prompts[pi];
        const gen_result plain = greedy_plain(g.ctx, prompt, n_gen);
        if (wire_f32) {
            CHECKF(first_diff(plain.toks, single[pi].toks, n_gen) < 0, "TP plain != single process");
        }
        // [1] MTP via common_speculative
        for (int nd : { 1, 3 }) {
            if (nd > n_spec) continue; // the memory rolls back at most n_spec_rollback drafted tokens
            llama_context * ctx_dft = make_dft_ctx(head);
            CHECK(ctx_dft);
            common_params_speculative sp = make_sp(g.ctx, ctx_dft, nd);
            common_speculative * spec = common_speculative_init(sp, 1);
            CHECK(spec);
            draft_fn_t mtp = [&](const llama_tokens & cache, llama_token id_last, int) { return spec_draft_one(spec, sp, cache, id_last); };
            const auto before = llama_perf_context(g.ctx).n_reused;
            gen_result s;
            run_with_watchdog("mtp spec decode", 120, [&]() { s = greedy_spec(g.ctx, prompt, n_gen, nd, mtp, plain, spec, &sp); });
            const int fd = first_diff(s.toks, plain.toks, n_gen);
            printf("    prompt %zu, draft max %d: %d steps, %d drafted, %d accepted, first difference vs MTP-off %d, worst verify-row rel %.2e, graph reuses %d\n",
                   pi, nd, s.n_steps, s.n_drafted, s.n_accepted, fd, s.worst, llama_perf_context(g.ctx).n_reused - before);
            if (wire_f32) {
                CHECK(fd < 0);
                CHECK(s.worst < TOL);
            } else {
                CHECK(s.n_drafted > 0);
            }
            CHECK(!st->failed.load());
            common_speculative_free(spec);
            llama_free(ctx_dft);
            n_pass++;
        }
        // [2] scripted drafts: accept a of 3 drafted tokens, a rotating 0,1,2,3 (a draft token is made wrong by +1 mod V)
        if (wire_f32) {
            const int V = TINY.vocab;
            draft_fn_t scripted = [&](const llama_tokens & cache, llama_token, int step) {
                const int a = step % (n_spec + 1);
                const int g0 = (int) cache.size() - (int) prompt.size() + 1; // generated index of the token predicted after id_last
                llama_tokens d;
                for (int j = 0; j < n_spec && g0 + j < (int) plain.toks.size(); ++j) {
                    llama_token t = plain.toks[g0 + j];
                    d.push_back(j < a ? t : (t + 1) % V);
                }
                return d;
            };
            gen_result s = greedy_spec(g.ctx, prompt, n_gen, n_spec, scripted, plain, nullptr, nullptr);
            const int fd = first_diff(s.toks, plain.toks, n_gen);
            printf("    prompt %zu, scripted accept 0/1/2/3 of 3: %d steps, %d drafted, %d accepted, first difference %d, worst verify-row rel %.2e\n",
                   pi, s.n_steps, s.n_drafted, s.n_accepted, fd, s.worst);
            CHECK(fd < 0);
            CHECK(s.worst < TOL);
            CHECK(s.n_accepted > 0 && s.n_accepted < s.n_drafted);
            CHECK(!st->failed.load());
            // every draft wrong: every step rolls back
            draft_fn_t wrong = [&](const llama_tokens & cache, llama_token, int) {
                const int g0 = (int) cache.size() - (int) prompt.size() + 1;
                llama_tokens d;
                if (g0 < (int) plain.toks.size()) d.push_back((plain.toks[g0] + 1) % V);
                return d;
            };
            s = greedy_spec(g.ctx, prompt, n_gen, 1, wrong, plain, nullptr, nullptr);
            CHECK(first_diff(s.toks, plain.toks, n_gen) < 0 && s.n_accepted == 0 && s.worst < TOL);
            printf("    prompt %zu, every draft wrong (draft 1): identical, %d rollbacks\n", pi, s.n_steps);
            CHECK(!st->failed.load());
        }
    }
    // [4] a stream of fixed 2-token verify batches (all accepted) reuses the graph
    if (wire_f32) {
        const auto & prompt = prompts[0];
        const gen_result plain = greedy_plain(g.ctx, prompt, n_gen);
        const int V = TINY.vocab; (void) V;
        draft_fn_t oracle = [&](const llama_tokens & cache, llama_token, int) {
            const int g0 = (int) cache.size() - (int) prompt.size() + 1;
            llama_tokens d;
            if (g0 < (int) plain.toks.size()) d.push_back(plain.toks[g0]);
            return d;
        };
        const int r0 = llama_perf_context(g.ctx).n_reused;
        gen_result s = greedy_spec(g.ctx, prompt, n_gen, 1, oracle, plain, nullptr, nullptr);
        const int reused = llama_perf_context(g.ctx).n_reused - r0;
        printf("    fixed 2-token verify stream: %d steps, %d graph reuses on rank 0\n", s.n_steps, reused);
        CHECK(first_diff(s.toks, plain.toks, n_gen) < 0);
        CHECK(reused >= s.n_steps / 2);
    }
    CHECK(!st->failed.load());
    CHECK(tp_hub_ping(g.model) == 0);
    printf("    LLAMA_TP_CHECK=1: no hash mismatch, group never failed (%d MTP runs)\n", n_pass);
    lrig_down(g);
    wait_workers_done(g, 5);
    CHECK(g.wstate[0] == 1 && g.wstate[1] == 1);
    unsetenv("LLAMA_TP_CHECK");
}


// the MTP head's INPUTS: rank 0's pre-norm hidden rows (llama_get_embeddings_raw_ith) and the draft the head proposes from them
// must equal the single process's for a 1-token decode, a 2-token verify batch and after a rollback
static std::vector<float> raw_row(llama_context * ctx, int i) {
    const float * h = llama_get_embeddings_raw_ith(ctx, i);
    CHECKF(h, "no embd_raw row %d", i);
    return std::vector<float>(h, h + llama_model_n_embd(llama_get_model(ctx)));
}
static void test_embd_raw_inputs(const char * label, bool wire_f32, const std::string & full_path, llama_model * trunk, llama_model * head) {
    printf("== embd_raw inputs, %s wire ==\n", label);
    const double tol = wire_f32 ? 1e-5 : 5e-2;
    lrig g;
    std::string err;
    CHECKF(lrig_up(g, full_path, make_cp(3), { 1, 1, 1 }, &err, wire_f32), "%s", err.c_str());
    llama_context * rc = llama_init_from_model(trunk, make_cp(3));
    CHECK(rc);
    const int V = TINY.vocab;
    const auto toks = random_tokens(40, V, 5);
    int n_bad = 0; double worst = 0; int n_cmp = 0, n_draft_same = 0, n_draft = 0;
    auto cmp = [&](const char * what, int n_rows) {
        CHECKF(llama_get_embeddings_raw_n_tokens(g.ctx) == llama_get_embeddings_raw_n_tokens(rc), "%s: n rows %d vs %d", what,
               llama_get_embeddings_raw_n_tokens(g.ctx), llama_get_embeddings_raw_n_tokens(rc));
        for (int i = 0; i < n_rows; ++i) {
            const double e = rel(raw_row(g.ctx, i), raw_row(rc, i));
            worst = std::max(worst, e); n_cmp++;
            if (e > tol) { n_bad++; printf("    MISMATCH %s row %d rel %.3e\n", what, i, e); }
            if (wire_f32 && e != 0.0) printf("    %s row %d not bit-identical: rel %.3e\n", what, i, e);
        }
    };
    // MTP draft from each context (a fresh head context per side): same proposed ids?
    auto drafts = [&](llama_context * c, const llama_tokens & cache, llama_token id_last, int nd) {
        llama_context * ctx_dft = make_dft_ctx(head);
        CHECK(ctx_dft);
        common_params_speculative sp = make_sp(c, ctx_dft, nd);
        common_speculative * spec = common_speculative_init(sp, 1);
        CHECK(spec);
        common_speculative_begin(spec, 0, cache);
        auto d = spec_draft_one(spec, sp, cache, id_last);
        common_speculative_free(spec);
        llama_free(ctx_dft);
        return d;
    };
    auto both = [&](const std::vector<llama_token> & t, int p0) { CHECK(dec(g.ctx, t, p0) == 0); CHECK(dec(rc, t, p0) == 0); };
    const std::vector<llama_token> prompt(toks.begin(), toks.begin() + 16);
    {   // regression (the scrambled t_embd_raw): the hidden of a multi-token batch == the one-token-at-a-time hidden, single process
        llama_context * ra = llama_init_from_model(trunk, make_cp(3));
        llama_context * rb = llama_init_from_model(trunk, make_cp(3));
        CHECK(dec(ra, prompt, 0) == 0);
        for (int i = 0; i < 16; ++i) CHECK(dec(rb, { prompt[i] }, i) == 0);
        const double e = rel(raw_row(ra, 15), raw_row(rb, 0));
        printf("    single process, 16-token batch vs 16 x 1 token, last row: raw hidden rel %.3e (logits rel %.3e)\n", e, rel(row(ra, 15, V), row(rb, 0, V)));
        CHECK(e < 1e-5);
        llama_free(ra); llama_free(rb);
    }
    {   // a prompt batch outputs its last row only (as the server's prefill does); the 1-token ground truth is the same position
        // decoded one token at a time
        batch_in bt(prompt, 0), br(prompt, 0);
        std::fill(bt.logits.begin(), bt.logits.end(), 0); bt.logits.back() = 1;
        std::fill(br.logits.begin(), br.logits.end(), 0); br.logits.back() = 1;
        CHECK(llama_decode(g.ctx, bt.b) == 0);
        CHECK(llama_decode(rc, br.b) == 0);
        llama_context * r1 = llama_init_from_model(trunk, make_cp(3));
        for (int i = 0; i < 16; ++i) CHECK(dec(r1, { prompt[i] }, i) == 0);
        const auto truth = raw_row(r1, 0);
        const double et = rel(raw_row(g.ctx, 0), truth), es = rel(raw_row(rc, 0), truth);
        printf("    prefill last row vs 1-token ground truth: TP %.3e, single %.3e\n", et, es);
        CHECK(et < tol && es < 1e-5);
        cmp("prefill 16 (last row)", 1);
        llama_free(r1);
    }
    // 1-token decodes
    for (int k = 16; k < 22; ++k) { both({ toks[k] }, k); cmp("decode 1", 1); }
    // 2-token verify batch (graph switches T=1 -> T=2)
    both({ toks[22], toks[23] }, 22);
    cmp("verify 2", 2);
    {   // ground truth for the 2-token batch: the same positions one token at a time (single process)
        llama_context * r1 = llama_init_from_model(trunk, make_cp(3));
        std::vector<std::vector<float>> tr;
        for (int i = 0; i < 24; ++i) { CHECK(dec(r1, { toks[i] }, i) == 0); if (i >= 22) tr.push_back(raw_row(r1, 0)); }
        for (int i = 0; i < 2; ++i) {
            const double et = rel(raw_row(g.ctx, i), tr[i]), es = rel(raw_row(rc, i), tr[i]);
            printf("    verify-2 row %d vs 1-token truth: TP %.3e, single %.3e\n", i, et, es);
            CHECK(et < tol && es < 1e-5);
        }
        llama_free(r1);
    }
    // a draft from the hidden of the verify batch (the head sees rows of positions 22..23)
    {
        llama_tokens cache(toks.begin(), toks.begin() + 23);
        const auto dt = drafts(g.ctx, cache, toks[23], 1), ds = drafts(rc, cache, toks[23], 1);
        n_draft++; n_draft_same += dt == ds;
        CHECKF(dt == ds, "draft ids differ TP %d vs single %d", dt.empty() ? -1 : dt[0], ds.empty() ? -1 : ds[0]);
    }
    // rollback of the second token on both, then continue. The hidden rows are read lazily, AFTER the seq_rm command (as the server's
    // next draft does): they must still be the verify batch's rows
    CHECK(llama_memory_seq_rm(llama_get_memory(g.ctx), 0, 23, -1));
    CHECK(llama_memory_seq_rm(llama_get_memory(rc), 0, 23, -1));
    cmp("verify 2 rows read after seq_rm", 2);
    both({ toks[30], toks[31] }, 23);
    cmp("verify 2 after rollback", 2);
    both({ toks[32] }, 25);
    cmp("decode 1 after rollback", 1);
    for (int rep = 0; rep < 4; ++rep) { // repeated 2-token batches (graph reuse)
        const int p = 26 + 2 * rep;
        both({ toks[p], toks[p + 1] }, p);
        cmp("verify 2 (reused graph)", 2);
    }
    {
        llama_tokens cache(toks.begin(), toks.begin() + 33);
        const auto dt = drafts(g.ctx, cache, toks[33], 1), ds = drafts(rc, cache, toks[33], 1);
        n_draft++; n_draft_same += dt == ds;
    }
    printf("    %d embd_raw rows compared, worst rel %.3e, %d beyond tolerance; draft ids equal in %d / %d\n", n_cmp, worst, n_bad, n_draft_same, n_draft);
    CHECK(n_bad == 0);
    llama_free(rc);
    lrig_down(g);
    wait_workers_done(g, 5);
}

static bool parse(common_params & p, std::vector<std::string> args) {
    std::vector<char *> argv;
    static std::string prog = "test";
    argv.push_back(prog.data());
    for (auto & a : args) argv.push_back(a.data());
    return common_params_parse((int) argv.size(), argv.data(), p, LLAMA_EXAMPLE_SERVER);
}

static void test_guards() {
    printf("== guards ==\n");
    // MTP + f16 + draft model + --spec-draft-n-max 8: kept, draft-max clamped to 3
    {
        common_params p;
        CHECK(parse(p, { "--tp", "3", "--tp-wire", "f16", "--spec-type", "mtp", "--model-draft", "/tmp/x.gguf", "--spec-draft-n-max", "8" }));
        CHECK(p.speculative.types.size() == 1 && p.speculative.types[0] == COMMON_SPECULATIVE_TYPE_MTP);
        tp_apply_server_guards(p);
        CHECK(p.speculative.types.size() == 1 && p.speculative.types[0] == COMMON_SPECULATIVE_TYPE_MTP && p.speculative.draft.n_max == 3);
        CHECK(tp_apply_server_guards(p) == 0);
    }
    // F32 wire: refused (type off)
    {
        common_params p;
        CHECK(parse(p, { "--tp", "3", "--spec-type", "mtp", "--model-draft", "/tmp/x.gguf", "--spec-draft-n-max", "1" }));
        tp_apply_server_guards(p);
        CHECK(p.speculative.types.size() == 1 && p.speculative.types[0] == COMMON_SPECULATIVE_TYPE_NONE);
    }
    // no draft model: refused
    {
        common_params p;
        CHECK(parse(p, { "--tp", "3", "--tp-wire", "f16", "--spec-type", "mtp" }));
        tp_apply_server_guards(p);
        CHECK(p.speculative.types.size() == 1 && p.speculative.types[0] == COMMON_SPECULATIVE_TYPE_NONE);
    }
    // other spec types and the full-state prompt cache stay refused; prompt reuse + checkpoints are on (Task 19) unless LLAMA_TP_CKPT=0
    {
        const char * op_ckpt = getenv("LLAMA_TP_CKPT");
        const std::string saved_ckpt = op_ckpt ? op_ckpt : "";
        common_params p;
        CHECK(parse(p, { "--tp", "3", "--tp-wire", "f16", "--cache-ram", "4096", "--ctx-checkpoints", "8" }));
        setenv("LLAMA_TP_CKPT", "1", 1); // pinned on: an exported =0 must not change what this block checks
        p.speculative.types = { COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE };
        tp_apply_server_guards(p);
        CHECK(p.speculative.types.size() == 1 && p.speculative.types[0] == COMMON_SPECULATIVE_TYPE_NONE && p.cache_ram_mib == 0 && p.n_ctx_checkpoints == 8 && p.cache_prompt);
        common_params p2;
        CHECK(parse(p2, { "--tp", "3", "--tp-wire", "f16", "--cache-ram", "4096", "--ctx-checkpoints", "8" }));
        p2.speculative.types = { COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE };
        setenv("LLAMA_TP_CKPT", "0", 1);
        tp_apply_server_guards(p2);
        CHECK(p2.n_ctx_checkpoints == 0 && !p2.cache_prompt);
        if (op_ckpt) setenv("LLAMA_TP_CKPT", saved_ckpt.c_str(), 1); else unsetenv("LLAMA_TP_CKPT"); // the operator's value back
    }
    // without --tp nothing changes
    {
        common_params p;
        CHECK(parse(p, { "--spec-type", "mtp", "--spec-draft-n-max", "4" }));
        CHECK(tp_apply_server_guards(p) == 0 && p.speculative.types.size() == 1 && p.speculative.types[0] == COMMON_SPECULATIVE_TYPE_MTP && p.speculative.draft.n_max == 4);
    }
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    // --write-tiny-mtp FULL HEAD: write the tiny target (trunk + NextN layer) and its MTP-only head and exit (the server pytest
    // tools/server/tests/unit/test_tp_mtp.py runs a real 3-process TP group with them)
    if (argc == 4 && std::string(argv[1]) == "--write-tiny-mtp") {
        const char * out[2] = { argv[2], argv[3] };
        for (int i = 0; i < 2; ++i) {
            const std::string tmp = write_tiny_gguf(i == 0 ? "glm-dsa-tpmtp-full-w.gguf" : "glm-dsa-tpmtp-head-w.gguf", i == 0 ? 1 : 2, true);
            if (rename(tmp.c_str(), out[i]) != 0) {
                CHECK(system(("cp '" + tmp + "' '" + out[i] + "'").c_str()) == 0);
            }
            printf("wrote %s\n", out[i]);
        }
        return 0;
    }
    g_nt = 2;
    llama_backend_init();
    test_guards();
    const std::string p0 = write_tiny_gguf("glm-dsa-tpmtp-trunk.gguf", 0);
    const std::string p1 = write_tiny_gguf("glm-dsa-tpmtp-full.gguf", 1);
    const std::string p2 = write_tiny_gguf("glm-dsa-tpmtp-head.gguf", 2);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * trunk = llama_model_load_from_file(p0.c_str(), mp);
    llama_model * head  = llama_model_load_from_file(p2.c_str(), mp);
    CHECK(trunk && head);

    const int n_gen = 100;
    std::vector<std::vector<llama_token>> prompts = { random_tokens(17, TINY.vocab, 31), random_tokens(9, TINY.vocab, 32) };
    std::vector<gen_result> single;
    {
        llama_context * c = llama_init_from_model(trunk, make_cp(0));
        CHECK(c);
        for (auto & p : prompts) single.push_back(greedy_plain(c, p, n_gen));
        llama_free(c);
    }
    test_embd_raw_inputs("F32", true, p1, trunk, head);
    test_embd_raw_inputs("F16", false, p1, trunk, head);
    run_tp_session("F32", true, 1, p1, head, single, prompts, n_gen);
    run_tp_session("F16", false, 1, p1, head, single, prompts, n_gen);
    run_tp_session("F32", true, 3, p1, head, single, prompts, n_gen);
    run_tp_session("F16", false, 3, p1, head, single, prompts, n_gen);

    llama_model_free(trunk);
    llama_model_free(head);
    llama_backend_free();
    printf("test-glm-dsa-tp-mtp: PASS\n");
    return 0;
}
