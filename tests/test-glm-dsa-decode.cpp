// GLM-5.3 (glm-dsa) incremental decode and multi-ubatch prefill: KDA state + DSA cache carried across ubatches.
//
// Oracle everywhere: ONE single-pass prefill of the whole prompt (the path test-glm-dsa-model-graph validates against HF at 4.2e-6 for
// 16 tokens). Parts that need no weights file run on a tiny synthetic model (5 layers, DSA layer 3, index_topk 32 so the sparse
// selection is really exercised); parts [1] and [2b] need the 4-layer HF fixture GGUF (GLM_DSA_TEST_GGUF; SKIP lines otherwise).
//
//  [1]  4-layer HF model: prefill 13 then 3 single-token decodes == full single-pass runs over 14/15/16 tokens (2e-5 relative) and
//       the same DSA selected token ids; the full runs and the incremental run against HF logits (fixture logits_seq: prompts of
//       13..17 tokens, last position); both attention paths (gather the selected latents / expand all cached latents)
//  [2]  multi-ubatch prefill: 16 tokens as 8+8, 10+6, 4x4 and one token per call == the single 16-token pass (logits + argmax)
//  [3]  tiny model: 70-token prefill + 100 single-token decodes == one 170-token pass (crosses the 64-token KDA chunk and 25 pools)
//  [4]  server defaults (n_batch 2048, n_ubatch 512, 600-token prompt), context clamps
//  [5]  sequence ops: seq_rm + reuse, partial seq_rm (refused, state untouched), state save/restore, shift refused, bad batches -> -1
//  [6]  stale-cache negatives: garbage written into the cached ckv / indexer pack changes the next logits (the cache IS read)
//  [10] pool-key cache: cached keys == per-step recompute (1e-6) across prefill/decode/seq_rm/multi-ubatch/spec rollback
//  [7]  decode graph reuse: consecutive single-token steps inside one 256-cell n_kv block reuse the graph (what lets an RPC backend
//       send GRAPH_RECOMPUTE); crossing the block boundary rebuilds once and the logits still match one full pass
#include "llama.h"
#include "llama-arch.h"
#include "llama-model.h"
#include "llama-memory-hybrid.h"
#include "models/models.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)

// relative to max|ref|. The single-pass path itself is at ~4e-6 of HF; incremental vs single pass is measured in the report
static const double TOL = 2e-5;

// ---------------------------------------------------------------------------------------------------------------------
// tiny synthetic model (same layout as test-glm-dsa-model-graph.cpp)
// ---------------------------------------------------------------------------------------------------------------------
struct dims {
    uint32_t n_layer, n_embd, n_head, kda_head, topk, idx_heads, idx_dim, pool, n_expert, n_used, n_shared, n_dense_lead,
             n_ff_exp, n_ff, d_conv, n_lora_kv, n_lora_q, head_k, head_v, vocab;
};
// layers 0-2 dense, 3 DSA, 4 KDA + MoE; index_topk 32 = 8 pools (+3 tail) of the 4-token pools
static const dims TINY = { 5, 64, 4, 16, 32, 2, 8, 4, 6, 2, 1, 3, 24, 48, 4, 12, 24, 16, 16, 32 };
static const int DSA_LAYER = 3;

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

// wkv_qtype != F32: the attn_kv_b weights are stored in that type (quantized from the same random values); with `dequantized` they are
// stored as F32 holding the dequantized values (the exact-math oracle for the quantized file)
static std::string write_tiny_gguf(const char * name, const dims & D = TINY, ggml_type wkv_qtype = GGML_TYPE_F32, bool dequantized = false) {
    const auto specs = tensor_specs(D);
    gguf_context * g = make_kv(D);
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
        if (wkv_qtype != GGML_TYPE_F32 && s.name.find("attn_kv_b") != std::string::npos) {
            const int64_t ne0 = s.ne[0], nrows = ggml_nelements(t) / ne0;
            std::vector<uint8_t> q(ggml_row_size(wkv_qtype, ne0) * nrows);
            ggml_quantize_chunk(wkv_qtype, p, q.data(), 0, nrows, ne0, nullptr);
            if (dequantized) {
                const ggml_type_traits * tr = ggml_get_type_traits(wkv_qtype);
                for (int64_t r = 0; r < nrows; ++r) tr->to_float(q.data() + r * ggml_row_size(wkv_qtype, ne0), p + r * ne0, ne0);
            } else {
                ggml_tensor * tq = ggml_new_tensor(ctx, wkv_qtype, (int) s.ne.size(), s.ne.data());
                ggml_set_name(tq, s.name.c_str());
                memcpy(tq->data, q.data(), q.size());
                gguf_add_tensor(g, tq);
                continue;
            }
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
static int g_nt = 4;

struct batch_in {
    std::vector<llama_token> tok;
    std::vector<llama_pos>   pos;
    std::vector<int32_t>          n_seq;
    std::vector<llama_seq_id> seq;
    std::vector<llama_seq_id *> seq_ptr;
    std::vector<int8_t>           logits;
    llama_batch b;

    // tokens t[first .. first+n), positions p0.., sequence s, logits for all
    batch_in(const std::vector<llama_token> & t, int first, int n, llama_seq_id s = 0, int p0 = -1) {
        if (p0 < 0) p0 = first;
        tok.assign(t.begin() + first, t.begin() + first + n);
        pos.resize(n); n_seq.assign(n, 1); seq.assign(n, s); seq_ptr.resize(n); logits.assign(n, 1);
        for (int i = 0; i < n; ++i) { pos[i] = p0 + i; seq_ptr[i] = &seq[i]; }
        b = { n, tok.data(), nullptr, pos.data(), n_seq.data(), seq_ptr.data(), logits.data() };
    }
};

static llama_context * make_ctx(llama_model * model, uint32_t n_ctx, uint32_t n_batch, uint32_t n_ubatch, uint32_t n_seq_max = 1) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = n_batch; cp.n_ubatch = n_ubatch; cp.n_seq_max = n_seq_max;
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

// DSA selected token ids of the last DSA layer, captured with an eval callback on the "glm_dsa_topk-<il>" tensor
struct capture {
    std::vector<int32_t> ids;
    int64_t width = 0, n = 0; // [width, n] I32, -1 invalid
    int n_calls = 0;
};
static bool eval_cb(ggml_tensor * t, bool ask, void * ud) {
    if (strcmp(t->name, ("glm_dsa_topk-" + std::to_string(DSA_LAYER)).c_str()) != 0) return false;
    if (ask) return true;
    auto * c = (capture *) ud;
    c->width = t->ne[0]; c->n = t->ne[1];
    c->ids.resize(ggml_nelements(t));
    ggml_backend_tensor_get(t, c->ids.data(), 0, ggml_nbytes(t));
    c->n_calls++;
    return true;
}
// the selected set of query column `col` (sorted, -1 removed)
static std::vector<int32_t> sel_set(const capture & c, int64_t col) {
    CHECK(col >= 0 && col < c.n);
    std::vector<int32_t> s;
    for (int64_t i = 0; i < c.width; ++i) if (c.ids[col * c.width + i] >= 0) s.push_back(c.ids[col * c.width + i]);
    std::sort(s.begin(), s.end());
    return s;
}

static void clear_mem(llama_context * ctx) { llama_memory_clear(llama_get_memory(ctx), true); }

// decode tokens [first, first + n) at positions first.. of sequence 0; 0 on success
static int dec(llama_context * ctx, const std::vector<llama_token> & t, int first, int n) {
    batch_in b(t, first, n);
    return llama_decode(ctx, b.b);
}

// single pass over t[0..L): logits of every position
static std::vector<std::vector<float>> full_pass(llama_context * ctx, const std::vector<llama_token> & t, int L, int V) {
    clear_mem(ctx);
    CHECK(dec(ctx, t, 0, L) == 0);
    std::vector<std::vector<float>> r;
    for (int i = 0; i < L; ++i) r.push_back(row(ctx, i, V));
    return r;
}

static std::map<std::string, std::vector<float>> read_f32_safetensors(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    CHECK(f.good());
    uint64_t hlen = 0;
    f.read((char *) &hlen, 8);
    std::string hdr(hlen, '\0');
    f.read(hdr.data(), hlen);
    auto j = nlohmann::json::parse(hdr);
    std::map<std::string, std::vector<float>> out;
    for (auto it = j.begin(); it != j.end(); ++it) {
        if (it.key() == "__metadata__" || it.value()["dtype"].get<std::string>() != "F32") continue;
        const uint64_t b = it.value()["data_offsets"][0].get<uint64_t>();
        const uint64_t e = it.value()["data_offsets"][1].get<uint64_t>();
        std::vector<float> v((e - b) / 4);
        f.seekg(8 + hlen + b);
        f.read((char *) v.data(), e - b);
        out[it.key()] = std::move(v);
    }
    return out;
}

static void multi_ubatch(llama_model * model, int V, int L, const std::vector<llama_token> & toks);

// ---------------------------------------------------------------------------------------------------------------------
// [1] 4-layer HF model: prefill 13 + single-token decodes vs full single passes and vs HF
// ---------------------------------------------------------------------------------------------------------------------
static void test_hf_decode(const char * gguf_path) {
    printf("[1] 4-layer HF model: prefill 13 + 4 single-token decodes vs full single passes and HF (%s)\n", gguf_path);
    const char * fix_dir = getenv("GLM_DSA_FIXTURES");
    const std::string dir = fix_dir ? fix_dir : GLM_DSA_FIXTURE_DIR;
    const auto seqfix = read_f32_safetensors(dir + "/logits_seq.safetensors");
    const auto l4     = read_f32_safetensors(dir + "/logits4.safetensors");
    const int V = 154880, N = 17;

    llama_model_params mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_MMAP; mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(gguf_path, mp);
    CHECK(model);

    std::vector<llama_token> toks(N);
    for (int i = 0; i < N; ++i) toks[i] = i + 1; // the fixture prompt: token ids 1..N
    llama_context * ctx = make_ctx(model, 256, 256, 256);
    CHECK(ctx);
    capture cap;
    llama_set_eval_callback(ctx, eval_cb, &cap);

    // fixture sanity: the 16-token entry is the last row of logits4
    {
        std::vector<float> a = seqfix.at("logits_16"), b(l4.at("logits").begin() + (size_t) 15 * V, l4.at("logits").begin() + (size_t) 16 * V);
        CHECK(rel(a, b) < 1e-6);
    }

    // full single passes and their DSA selections (last query)
    std::map<int, std::vector<float>> full;
    std::map<int, std::vector<int32_t>> full_sel;
    for (int L = 13; L <= N; ++L) {
        glm_dsa_set_attn_mode(0);
        auto r = full_pass(ctx, toks, L, V);
        full[L] = r[L - 1];
        full_sel[L] = sel_set(cap, L - 1);
        const double h = rel(full[L], seqfix.at("logits_" + std::to_string(L)));
        printf("    full pass L=%2d vs HF: rel %.3e, %zu selected ids for the last query\n", L, h, full_sel[L].size());
        CHECK(h < TOL);
    }
    // the comparison can fail: HF logits of another length differ by far more than the tolerance
    CHECK(rel(full[14], seqfix.at("logits_15")) > 100 * TOL);

    // incremental: prefill 13, then one token per call, both attention paths
    for (int mode : { 1, 2, 0 }) {
        glm_dsa_set_attn_mode(mode);
        const char * mname = mode == 1 ? "gather" : mode == 2 ? "expand" : "auto";
        clear_mem(ctx);
        CHECK(dec(ctx, toks, 0, 13) == 0);
        {
            auto lg = row(ctx, 12, V);
            const double d = rel(lg, full[13]), h = rel(lg, seqfix.at("logits_13"));
            printf("    [%-6s] prefill 13: vs full %.3e, vs HF %.3e\n", mname, d, h);
            CHECK(d < TOL && h < TOL);
        }
        for (int L = 14; L <= N; ++L) {
            CHECK(dec(ctx, toks, L - 1, 1) == 0);
            auto lg = row(ctx, 0, V);
            const double d = rel(lg, full[L]), h = rel(lg, seqfix.at("logits_" + std::to_string(L)));
            const bool same = sel_set(cap, 0) == full_sel[L];
            printf("    [%-6s] decode to L=%2d: vs full pass %.3e, vs HF %.3e, selected ids equal: %s, argmax %d (HF %d)\n",
                   mname, L, d, h, same ? "yes" : "NO", argmax(lg), argmax(seqfix.at("logits_" + std::to_string(L))));
            CHECK(d < TOL && h < TOL && same);
            CHECK(argmax(lg) == argmax(seqfix.at("logits_" + std::to_string(L))));
        }
    }
    glm_dsa_set_attn_mode(0);
    llama_free(ctx);

    // [2b] multi-ubatch prefill of the HF prompt (16 tokens) on the 4-layer model
    printf("[2b] 4-layer model: 16 tokens as 8+8, 10+6, 4x4 and 1x16 vs the single pass (HF-validated)\n");
    multi_ubatch(model, V, 16, toks);
    llama_model_free(model);
}

// ---------------------------------------------------------------------------------------------------------------------
// [2] multi-ubatch prefill
// ---------------------------------------------------------------------------------------------------------------------
static void multi_ubatch(llama_model * model, int V, int L, const std::vector<llama_token> & toks) {
    llama_context * ref_ctx = make_ctx(model, 256, 256, 256);
    CHECK(ref_ctx);
    auto ref = full_pass(ref_ctx, toks, L, V);
    llama_free(ref_ctx);

    struct cfg { const char * name; uint32_t ub; int per_call; };
    for (const cfg & c : { cfg{ "n_ubatch 8", 8, L }, cfg{ "n_ubatch 10", 10, L }, cfg{ "n_ubatch 4", 4, L }, cfg{ "1 token per call", 256, 1 } }) {
        llama_context * ctx = make_ctx(model, 256, 256, c.ub);
        CHECK(ctx);
        double worst = 0; int n_arg = 0;
        for (int first = 0; first < L; first += c.per_call) {
            const int n = std::min(c.per_call, L - first);
            CHECK(dec(ctx, toks, first, n) == 0);
            for (int i = 0; i < n; ++i) {
                auto lg = row(ctx, i, V);
                worst = std::max(worst, rel(lg, ref[first + i]));
                n_arg += argmax(lg) == argmax(ref[first + i]);
            }
        }
        printf("    %-18s: worst rel diff over %d positions %.3e (tol %.0e), argmax equal %d / %d\n", c.name, L, worst, TOL, n_arg, L);
        CHECK(worst < TOL && n_arg == L);
        llama_free(ctx);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// [3] long random run on the tiny model
// ---------------------------------------------------------------------------------------------------------------------
static void test_long(llama_model * model) {
    const int V = TINY.vocab, P = 70, K = 100, L = P + K;
    printf("[3] tiny model: %d-token prefill + %d single-token decodes vs one %d-token pass (random tokens)\n", P, K, L);
    const auto toks = random_tokens(L, V, 123);
    llama_context * ctx = make_ctx(model, 512, 512, 512);
    CHECK(ctx);
    capture cap;
    llama_set_eval_callback(ctx, eval_cb, &cap);

    glm_dsa_set_attn_mode(2);
    auto ref = full_pass(ctx, toks, L, V);
    const capture full_cap = cap;
    CHECK(full_cap.n == L);
    int n_sparse = 0; // queries whose selection really excludes visible tokens
    for (int t = 0; t < L; ++t) n_sparse += (int) sel_set(full_cap, t).size() < t + 1;
    printf("    oracle: single pass over %d tokens, %d of them select fewer tokens than are visible (index_topk %d = %d pools + tail)\n",
           L, n_sparse, (int) TINY.topk, (int) TINY.topk / (int) TINY.pool);
    CHECK(n_sparse > 80);

    for (int mode : { 1, 2 }) {
        glm_dsa_set_attn_mode(mode);
        clear_mem(ctx);
        CHECK(dec(ctx, toks, 0, P) == 0);
        double worst = 0; int n_sel_same = 0, n_arg = 0;
        for (int i = 0; i < P; ++i) worst = std::max(worst, rel(row(ctx, i, V), ref[i]));
        for (int t = P; t < L; ++t) {
            CHECK(dec(ctx, toks, t, 1) == 0);
            auto lg = row(ctx, 0, V);
            worst = std::max(worst, rel(lg, ref[t]));
            n_arg += argmax(lg) == argmax(ref[t]);
            n_sel_same += sel_set(cap, 0) == sel_set(full_cap, t);
        }
        printf("    %-6s path: worst rel diff %.3e (tol %.0e), argmax equal %d / %d, selected ids equal %d / %d\n",
               mode == 1 ? "gather" : "expand", worst, TOL, n_arg, K, n_sel_same, K);
        CHECK(worst < TOL && n_arg == K && n_sel_same == K);
    }
    glm_dsa_set_attn_mode(0);
    llama_free(ctx);
    printf("    (the 170-token oracle itself is validated against HF only up to 17 tokens: no larger HF fixture exists)\n");
}

// ---------------------------------------------------------------------------------------------------------------------
// [4] server defaults, clamps
// ---------------------------------------------------------------------------------------------------------------------
static void test_defaults(llama_model * model) {
    const int V = TINY.vocab, L = 600;
    printf("[4] tiny model, server defaults n_batch 2048 / n_ubatch 512, %d-token prompt, context clamps\n", L);
    const auto toks = random_tokens(L + 3, V, 99);
    llama_context * one = make_ctx(model, 4096, 1024, 1024);
    CHECK(one);
    auto ref = full_pass(one, toks, L, V);
    llama_free(one);

    llama_context * ctx = make_ctx(model, 4096, 2048, 512);
    CHECK(ctx);
    CHECK(llama_n_ubatch(ctx) == 512 && llama_n_batch(ctx) == 2048);
    CHECK(dec(ctx, toks, 0, L) == 0); // 512 + 88
    double worst = 0;
    int first_bad = -1;
    for (int i = 0; i < L; ++i) {
        const double d = rel(row(ctx, i, V), ref[i]);
        if (d > TOL && first_bad < 0) first_bad = i;
        worst = std::max(worst, d);
    }
    if (first_bad >= 0) printf("    first position over tolerance: %d\n", first_bad);
    printf("    600 tokens as 512 + 88 ubatches vs one ubatch: worst rel diff %.3e (tol %.0e)\n", worst, TOL);
    CHECK(worst < TOL);
    // keeps decoding
    for (int t = L; t < L + 3; ++t) CHECK(dec(ctx, toks, t, 1) == 0);
    llama_free(ctx);

    // clamps: n_ctx <= 32768; n_ubatch * n_ctx <= 2^24 (the scores of one ubatch)
    struct c { uint32_t n_ctx, n_batch, n_ubatch, e_ctx, e_ub; };
    for (const c & k : { c{ 65536, 2048, 2048, 32768, 512 }, c{ 8192, 8192, 4096, 8192, 2048 }, c{ 4096, 4096, 4096, 4096, 4096 }, c{ 2048, 2048, 512, 2048, 512 } }) {
        llama_context * x = make_ctx(model, k.n_ctx, k.n_batch, k.n_ubatch);
        CHECK(x);
        printf("    requested n_ctx %5u n_batch %5u n_ubatch %5u -> n_ctx %5u n_batch %5u n_ubatch %5u\n", k.n_ctx, k.n_batch, k.n_ubatch,
               llama_n_ctx(x), llama_n_batch(x), llama_n_ubatch(x));
        CHECK(llama_n_ctx(x) == k.e_ctx && llama_n_ubatch(x) == k.e_ub);
        llama_free(x);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// [5] sequence operations
// ---------------------------------------------------------------------------------------------------------------------
static void test_seq_ops(llama_model * model) {
    const int V = TINY.vocab, L = 16;
    printf("[5] tiny model: sequence operations\n");
    const auto toks = random_tokens(L + 2, V, 5);
    llama_context * ctx = make_ctx(model, 256, 256, 256);
    CHECK(ctx);
    llama_memory_t mem = llama_get_memory(ctx);
    auto ref = full_pass(ctx, toks, L + 1, V); // positions 0..16

    // whole-sequence removal, then reuse from position 0
    clear_mem(ctx);
    CHECK(dec(ctx, toks, 0, L) == 0);
    CHECK(llama_memory_seq_pos_max(mem, 0) == L - 1);
    CHECK(llama_memory_seq_rm(mem, 0, -1, -1));
    CHECK(llama_memory_seq_pos_max(mem, 0) == -1);
    CHECK(dec(ctx, toks, 0, L) == 0);
    double w = 0;
    for (int i = 0; i < L; ++i) w = std::max(w, rel(row(ctx, i, V), ref[i]));
    printf("    seq_rm(0, -1, -1) = true, then the prompt again from position 0: rel diff %.3e\n", w);
    CHECK(w < TOL);

    // partial removal: the recurrent KDA state cannot be rewound, so it is refused and NOTHING changes
    CHECK(!llama_memory_seq_rm(mem, 0, 8, -1));
    CHECK(llama_memory_seq_pos_max(mem, 0) == L - 1);
    CHECK(dec(ctx, toks, L, 1) == 0);
    w = rel(row(ctx, 0, V), ref[L]);
    printf("    seq_rm(0, 8, -1) = false (refused); the next token afterwards: rel diff vs the full pass %.3e\n", w);
    CHECK(w < TOL);

    // context shift: refused, state untouched
    CHECK(!llama_memory_can_shift(mem));
    clear_mem(ctx);
    CHECK(dec(ctx, toks, 0, L) == 0);
    llama_memory_seq_add(mem, 0, 0, -1, -4); // logged error, no change
    CHECK(llama_memory_seq_pos_max(mem, 0) == L - 1);
    CHECK(dec(ctx, toks, L, 1) == 0);
    w = rel(row(ctx, 0, V), ref[L]);
    printf("    can_shift = false; seq_add is a refused no-op (positions unchanged, next token rel diff %.3e)\n", w);
    CHECK(w < TOL);

    // state save / restore (the slot-save path): another context and the same context after a clear reproduce the next-token logits
    clear_mem(ctx);
    CHECK(dec(ctx, toks, 0, L) == 0);
    const size_t sz = llama_state_seq_get_size(ctx, 0);
    std::vector<uint8_t> buf(sz);
    CHECK(llama_state_seq_get_data(ctx, buf.data(), buf.size(), 0) == sz);
    CHECK(dec(ctx, toks, L, 1) == 0);
    const auto next_a = row(ctx, 0, V);
    {
        llama_context * ctx2 = make_ctx(model, 256, 256, 256);
        CHECK(llama_state_seq_set_data(ctx2, buf.data(), buf.size(), 0) > 0);
        CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx2), 0) == L - 1);
        CHECK(dec(ctx2, toks, L, 1) == 0);
        const double d = rel(row(ctx2, 0, V), next_a);
        printf("    state_seq round trip (%zu bytes) into a fresh context: next-token rel diff %.3e\n", sz, d);
        CHECK(d < 1e-6);
        // and it keeps going: two more tokens
        CHECK(dec(ctx2, toks, L + 1, 1) == 0);
        llama_free(ctx2);
    }
    clear_mem(ctx);
    CHECK(llama_state_seq_set_data(ctx, buf.data(), buf.size(), 0) > 0);
    CHECK(dec(ctx, toks, L, 1) == 0);
    const double d2 = rel(row(ctx, 0, V), next_a);
    printf("    state_seq restore into the same context after clear: next-token rel diff %.3e\n", d2);
    CHECK(d2 < 1e-6);

    // unsupported batches are error codes, the context stays usable
    clear_mem(ctx);
    CHECK(dec(ctx, toks, 0, L) == 0);
    {
        batch_in gap(toks, 0, 2, 0, L + 4);            // positions skip ahead of the sequence end
        CHECK(llama_decode(ctx, gap.b) == -1);
        batch_in two(toks, 0, 4, 0, L);                // two sequences in one batch
        two.seq[2] = 1; two.seq[3] = 1;
        CHECK(llama_decode(ctx, two.b) == -1);
        batch_in dup(toks, 0, 2, 0, 3);                // overlapping positions
        CHECK(llama_decode(ctx, dup.b) == -1);
        printf("    position gap / overlap / two sequences in a batch: decode() = -1 each\n");
    }
    CHECK(dec(ctx, toks, L, 1) == 0);
    w = rel(row(ctx, 0, V), ref[L]);
    CHECK(w < TOL);
    printf("    the context is still usable afterwards (rel diff %.3e)\n", w);
    llama_free(ctx);
}

// ---------------------------------------------------------------------------------------------------------------------
// [6] stale-cache negatives
// ---------------------------------------------------------------------------------------------------------------------
static void test_stale_cache(llama_model * model) {
    const int V = TINY.vocab;
    printf("[6] tiny model: the cache is really read (garbage in a cached entry changes the next logits)\n");
    const auto toks = random_tokens(80, V, 11);
    llama_context * ctx = make_ctx(model, 256, 256, 256);
    CHECK(ctx);
    capture cap;
    llama_set_eval_callback(ctx, eval_cb, &cap);
    auto * hyb = dynamic_cast<llama_memory_hybrid *>(llama_get_memory(ctx));
    CHECK(hyb);
    ggml_tensor * K = hyb->get_mem_attn()->get_layer_k(DSA_LAYER);
    ggml_tensor * Vt = hyb->get_mem_attn()->get_layer_v(DSA_LAYER);
    CHECK(K && Vt);
    const int pk_w = glm_dsa_pool_cache_enabled() ? (int) TINY.idx_dim : 0; // pool-key cache: the row is [ik | gate | valid | pk]
    CHECK(K->ne[0] == TINY.n_lora_kv && Vt->ne[0] == 2 * TINY.idx_dim + 1 + pk_w); // [ckv] and [ik | gate | valid (| pk)]
    CHECK(hyb->get_mem_attn()->get_layer_k(0) == nullptr);                  // KDA layers have no DSA cache
    printf("    layer %d cache: K [%lld, %lld] = ckv, V [%lld, %lld] = [ik %d | gate %d | valid 1]; layers 0-2, 4 have none\n", DSA_LAYER,
           (long long) K->ne[0], (long long) K->ne[1], (long long) Vt->ne[0], (long long) Vt->ne[1], (int) TINY.idx_dim, (int) TINY.idx_dim);

    auto run = [&](int n_past, auto && corrupt) {
        clear_mem(ctx);
        CHECK(dec(ctx, toks, 0, n_past) == 0);
        corrupt();
        CHECK(dec(ctx, toks, n_past, 1) == 0);
        return std::make_pair(row(ctx, 0, V), sel_set(cap, 0));
    };
    auto set_rows = [&](ggml_tensor * t, int r0, int r1, int c0, int c1, float val) { // t[c0..c1) of rows r0..r1
        const int64_t n = t->ne[0];
        std::vector<float> d(n);
        for (int r = r0; r < r1; ++r) {
            ggml_backend_tensor_get(t, d.data(), (size_t) r * n * 4, n * 4);
            for (int c = c0; c < c1; ++c) d[c] = val;
            ggml_backend_tensor_set(t, d.data(), (size_t) r * n * 4, n * 4);
        }
    };

    // (a) latent ckv of cached token 5 (13 cached tokens <= 35 selectable: every one is attended)
    {
        auto clean = run(13, [] {});
        auto again = run(13, [] {});
        CHECK(rel(clean.first, again.first) < 1e-6);
        auto bad = run(13, [&] { set_rows(K, 5, 6, 0, (int) K->ne[0], 7.0f); });
        const double d = rel(bad.first, clean.first);
        printf("    (a) ckv of cached token 5 overwritten: next logits change by %.3e (relative); repeat of the clean run: <1e-6\n", d);
        CHECK(d > 100 * TOL);
    }
    // (b) indexer pack of every cached token (62 cached tokens, 15 pools, 8 selected): zero ik and gate -> all pool scores equal
    {
        auto clean = run(62, [] {});
        auto bad = run(62, [&] {
            set_rows(Vt, 0, 62, 0, 2 * (int) TINY.idx_dim, 0.0f);
            if (pk_w) set_rows(Vt, 0, 62, 2 * (int) TINY.idx_dim + 1, (int) Vt->ne[0], 0.0f); // the cached pool keys are what is scored
        });
        const double d = rel(bad.first, clean.first);
        const bool sel_changed = bad.second != clean.second;
        printf("    (b) ik/gate of the 62 cached tokens zeroed: selected ids %s, next logits change by %.3e\n", sel_changed ? "change" : "SAME", d);
        CHECK(sel_changed);
        CHECK(d > 10 * TOL);
        if (pk_w) {
            // (c) pool-key cache: scoring reads the stored keys of the complete pools (cell 4p + 3), not ik / gate
            auto badpk = run(62, [&] { for (int p = 0; p < 15; ++p) set_rows(Vt, 4 * p + 3, 4 * p + 4, 2 * (int) TINY.idx_dim + 1, (int) Vt->ne[0], 0.0f); });
            printf("    (c) pool keys of the 15 complete pools zeroed: selected ids %s, next logits change by %.3e\n",
                   badpk.second != clean.second ? "change" : "SAME", rel(badpk.first, clean.first));
            CHECK(badpk.second != clean.second && rel(badpk.first, clean.first) > 10 * TOL);
            auto only_ik = run(62, [&] { set_rows(Vt, 0, 62, 0, 2 * (int) TINY.idx_dim, 0.0f); });
            CHECK(only_ik.second == clean.second && rel(only_ik.first, clean.first) < 1e-6);
            printf("    (d) with the keys cached, zeroing only ik / gate of the cached tokens changes nothing (logits within 1e-6)\n");
        }
    }
    llama_free(ctx);
}

// ---------------------------------------------------------------------------------------------------------------------
// [7] decode graph reuse across tokens and across an n_kv padding boundary
// ---------------------------------------------------------------------------------------------------------------------
// The DSA cache pads n_kv to a multiple of 256 (llama_kv_cache::get_n_kv), so a decode step at position p+1 inside the same
// 256-block has the same shapes as the step at p, the context reuses the previous graph object as is (only input DATA changes) and
// the scheduler keeps its splits: an RPC backend then sees node-for-node the same ggml_tensor structs and sends
// RPC_CMD_GRAPH_RECOMPUTE instead of the serialized graph. Crossing the boundary (n_kv 256 -> 512) rebuilds once, and the padded
// cells (never written, pack valid = 0, beyond every query position) must not change the logits.
static void test_graph_reuse(llama_model * model) {
    const int V = TINY.vocab, P = 250, K = 16, L = P + K; // decodes at positions 250..265: n_kv 256 up to position 255, 512 from 256
    printf("[7] tiny model: %d-token prefill + %d single-token decodes across the n_kv 256 boundary: graph reuse + logits vs one pass\n", P, K);
    const auto toks = random_tokens(L, V, 777);
    llama_context * ctx = make_ctx(model, 1024, 512, 512);
    CHECK(ctx);
    for (int mode : { 1, 2, 0 }) {
        glm_dsa_set_attn_mode(mode);
        auto ref = full_pass(ctx, toks, L, V);
        clear_mem(ctx);
        CHECK(dec(ctx, toks, 0, P) == 0);
        double worst = 0; int n_arg = 0;
        std::vector<int> rebuilt;
        for (int t = P; t < L; ++t) {
            const int before = llama_perf_context(ctx).n_reused;
            CHECK(dec(ctx, toks, t, 1) == 0);
            if (llama_perf_context(ctx).n_reused == before) {
                rebuilt.push_back(t);
            }
            auto lg = row(ctx, 0, V);
            worst = std::max(worst, rel(lg, ref[t]));
            n_arg += argmax(lg) == argmax(ref[t]);
        }
        std::string rb;
        for (int t : rebuilt) rb += " " + std::to_string(t);
        printf("    mode %d: rebuilt graph at positions [%s ] (expect 250 = first single-token step, 256 = n_kv 256 -> 512), reused %d / %d;"
               " worst rel diff %.3e (tol %.0e), argmax equal %d / %d\n",
               mode, rb.c_str(), K - (int) rebuilt.size(), K, worst, TOL, n_arg, K);
        CHECK((rebuilt == std::vector<int>{ 250, 256 }));
        CHECK(worst < TOL && n_arg == K);
    }
    glm_dsa_set_attn_mode(0);
    llama_free(ctx);
}

// ---------------------------------------------------------------------------------------------------------------------
// [8] MLA weight absorption at decode: absorbed latent-space attention == the expand-then-attend path
// ---------------------------------------------------------------------------------------------------------------------
static void test_absorb(llama_model * model) {
    const int V = TINY.vocab, P = 70, K = 100, L = P + K;
    printf("[8] tiny model: absorbed vs expanded decode (%d-token prefill, then %d decodes; width %d, so cells go from <= width to > width)\n",
           P, K, (int) TINY.topk + (int) TINY.pool - 1);
    const auto toks = random_tokens(L, V, 77);
    llama_context * ctx = make_ctx(model, 512, 512, 512);
    CHECK(ctx);
    // decodes of 1 token, then of 3 tokens (T > 1 exercises the per-query gather batch)
    auto run = [&](int absorb, int mode) {
        glm_dsa_set_absorb(absorb);
        glm_dsa_set_attn_mode(mode);
        clear_mem(ctx);
        CHECK(dec(ctx, toks, 0, 20) == 0); // short prefill: the decodes below start with N <= width (dense) and cross it (gather)
        std::vector<std::vector<float>> out;
        int t = 20;
        for (; t < 60; ++t) { CHECK(dec(ctx, toks, t, 1) == 0); out.push_back(row(ctx, 0, V)); }
        for (; t + 3 <= L; t += 3) { CHECK(dec(ctx, toks, t, 3) == 0); for (int i = 0; i < 3; ++i) out.push_back(row(ctx, i, V)); }
        return out;
    };
    for (int mode : { 0, 1, 2 }) {
        const auto ref = run(0, mode);
        const auto got = run(1, mode);
        CHECK(ref.size() == got.size());
        double worst = 0, any = 0;
        int n_arg = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double d = rel(got[i], ref[i]);
            worst = std::max(worst, d); any = std::max(any, d);
            n_arg += argmax(got[i]) == argmax(ref[i]);
        }
        printf("    mode %d (%s): worst rel diff %.3e (tol %.0e), argmax equal %d / %zu\n", mode, mode == 1 ? "gather" : mode == 2 ? "expand" : "auto",
               worst, TOL, n_arg, ref.size());
        CHECK(worst < TOL && n_arg == (int) ref.size());
        CHECK(any > 0); // the two paths really differ (rounding order), so the absorbed graph was exercised
    }
    glm_dsa_set_absorb(-1);
    glm_dsa_set_attn_mode(0);
    llama_free(ctx);
}

// ---------------------------------------------------------------------------------------------------------------------
// [9] quantized wkv_b (Q4_K / Q6_K / Q8_0): absorption must engage (load-time F32 W_k^T) and agree with an F32 model of the dequantized weights
// ---------------------------------------------------------------------------------------------------------------------
static void test_absorb_quant() {
    dims DQ = TINY;
    DQ.n_lora_kv = 256; // K-quants need rows of 256
    printf("[9] quantized wkv_b (n_lora_kv 256): absorbed vs the old path, both against an F32 model holding the dequantized weights\n");
    const int V = DQ.vocab, P = 70, K = 60;
    const auto toks = random_tokens(P + K, V, 91);
    llama_model_params mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false; // CPU repacked weights cannot be read back (absorption is skipped for them, see build_glm_dsa_absorb_weights)
    auto run = [&](llama_model * m, int absorb) {
        llama_context * ctx = make_ctx(m, 256, 256, 256);
        CHECK(ctx);
        glm_dsa_set_absorb(absorb);
        clear_mem(ctx);
        CHECK(dec(ctx, toks, 0, P) == 0);
        std::vector<std::vector<float>> out;
        for (int t = P; t < P + K; ++t) { CHECK(dec(ctx, toks, t, 1) == 0); out.push_back(row(ctx, 0, V)); }
        glm_dsa_set_absorb(-1);
        llama_free(ctx);
        return out;
    };
    const std::string pf = write_tiny_gguf("glm-dsa-decode-q-f32.gguf", DQ);
    (void) pf;
    for (ggml_type qt : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 }) {
        const std::string po = write_tiny_gguf("glm-dsa-decode-q-oracle.gguf", DQ, qt, true);
        const std::string pq = write_tiny_gguf("glm-dsa-decode-q-quant.gguf", DQ, qt, false);
        llama_model * mo = llama_model_load_from_file(po.c_str(), mp);
        llama_model * mq = llama_model_load_from_file(pq.c_str(), mp);
        CHECK(mo && mq);
        CHECK(mq->layers[DSA_LAYER].wkv_b->type == qt);
        CHECK(mq->layers[DSA_LAYER].wk_b != nullptr && (mq->layers[DSA_LAYER].wk_b->type == GGML_TYPE_F16 || mq->layers[DSA_LAYER].wk_b->type == GGML_TYPE_F32) && mq->layers[DSA_LAYER].wv_b != nullptr); // load-time W_k^T, W_v exist
        CHECK(mo->layers[DSA_LAYER].wk_b != nullptr);
        const auto ref = run(mo, 0);       // exact F32 math on the dequantized weights
        const auto old = run(mq, 0);       // old path on the quantized weights (q8-quantized activations)
        const auto abs = run(mq, 1);       // absorbed on the quantized weights
        double e_old = 0, e_abs = 0, e_ab = 0;
        int n_arg = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            e_old = std::max(e_old, rel(old[i], ref[i]));
            e_abs = std::max(e_abs, rel(abs[i], ref[i]));
            e_ab  = std::max(e_ab, rel(abs[i], old[i]));
            n_arg += argmax(abs[i]) == argmax(ref[i]);
        }
        printf("    %-5s: vs F32 oracle: old path %.3e, absorbed %.3e; absorbed vs old %.3e; argmax equal to the oracle %d / %zu\n",
               ggml_type_name(qt), e_old, e_abs, e_ab, n_arg, ref.size());
        CHECK(e_abs <= 2 * e_old + 1e-5); // the absorbed path is no less accurate than the old one
        CHECK(e_ab > 0);                  // and really is a different graph
        llama_model_free(mo);
        llama_model_free(mq);
        remove(po.c_str());
        remove(pq.c_str());
    }
    remove(pf.c_str());
}


// ---------------------------------------------------------------------------------------------------------------------
// [10] pool-key cache (LLAMA_GLM_POOL_KEY_CACHE): cached pool keys == recomputing them every step
// ---------------------------------------------------------------------------------------------------------------------
static llama_context * make_ctx_spec(llama_model * model, uint32_t n_ctx, uint32_t n_spec) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = n_ctx; cp.n_ubatch = n_ctx; cp.n_seq_max = 1;
    cp.n_threads = g_nt; cp.n_threads_batch = g_nt; cp.n_spec_rollback = n_spec;
    return llama_init_from_model(model, cp);
}

// one scenario in one mode: every logits row it produces, in order
static std::vector<std::vector<float>> pk_scenario(llama_model * model, int pk, int which, int V) {
    glm_dsa_set_pool_cache(pk);
    std::vector<std::vector<float>> out;
    const int L = 170;
    const auto toks = random_tokens(L, V, 4242);
    if (which == 0) {
        // 70-token prefill + decodes: N goes from below to above the 35-wide selection (the dense and the gather attention), 17 pools -> 42
        llama_context * ctx = make_ctx(model, 512, 512, 512);
        CHECK(ctx);
        CHECK(dec(ctx, toks, 0, 70) == 0);
        for (int i = 0; i < 70; ++i) out.push_back(row(ctx, i, V));
        for (int t = 70; t < L; ++t) { CHECK(dec(ctx, toks, t, 1) == 0); out.push_back(row(ctx, 0, V)); }
        // seq_rm of the whole sequence, then the same cache cells reused with a different prompt
        clear_mem(ctx);
        const auto toks2 = random_tokens(L, V, 99);
        CHECK(dec(ctx, toks2, 0, 37) == 0);
        for (int i = 0; i < 37; ++i) out.push_back(row(ctx, i, V));
        for (int t = 37; t < 80; t += 3) { CHECK(dec(ctx, toks2, t, std::min(3, 80 - t)) == 0); for (int i = 0; i < std::min(3, 80 - t); ++i) out.push_back(row(ctx, i, V)); }
        llama_free(ctx);
    } else if (which == 1) {
        // multi-ubatch prefill: pools that straddle ubatch boundaries (6 + 5 + 7 + 1 + 13 + ... tokens)
        llama_context * ctx = make_ctx(model, 512, 512, 512);
        CHECK(ctx);
        int p = 0;
        for (int n : { 6, 5, 7, 1, 13, 2, 3, 4, 9, 30 }) {
            CHECK(dec(ctx, toks, p, n) == 0);
            for (int i = 0; i < n; ++i) out.push_back(row(ctx, i, V));
            p += n;
        }
        llama_free(ctx);
    } else {
        // speculative rollback (n_spec_rollback 3): verify batches with accepted / rejected drafts, rejected tails seq_rm'd and the cells
        // re-decoded with other tokens - the pools that complete inside the re-decoded span must get fresh keys
        llama_context * ctx = make_ctx_spec(model, 512, 3);
        CHECK(ctx);
        auto * mem = llama_get_memory(ctx);
        std::mt19937 rng(8);
        CHECK(dec(ctx, toks, 0, 23) == 0);
        int pos = 23;
        while (pos < 150) {
            const int k = 1 + (int) (rng() % 3), acc = (int) (rng() % (k + 1));
            std::vector<llama_token> b = { toks[pos] };
            for (int i = 0; i < k; ++i) {
                llama_token d = toks[pos + 1 + i];
                if (i >= acc) d = (llama_token) ((d + 1 + rng() % (V - 1)) % V);
                b.push_back(d);
            }
            batch_in bi(b, 0, (int) b.size(), 0, pos);
            CHECK(llama_decode(ctx, bi.b) == 0);
            for (int i = 0; i <= k; ++i) out.push_back(row(ctx, i, V));
            if (acc < k) CHECK(llama_memory_seq_rm(mem, 0, pos + acc + 1, -1));
            pos += acc + 1;
        }
        llama_free(ctx);
    }
    glm_dsa_set_pool_cache(-1);
    return out;
}

static void test_pool_key_cache(llama_model * model) {
    const int V = TINY.vocab;
    printf("[10] tiny model: cached pool keys vs recomputing them every step (kill switch LLAMA_GLM_POOL_KEY_CACHE=0)\n");
    const char * names[3] = { "prefill 70 + 100 decodes, seq_rm, 3-token decodes", "multi-ubatch prefill (pools straddle ubatches)", "speculative rollback + re-decode" };
    for (int which = 0; which < 3; ++which) {
        const auto ref = pk_scenario(model, 0, which, V);
        const auto got = pk_scenario(model, 1, which, V);
        CHECK(ref.size() == got.size() && !ref.empty());
        double worst = 0; int n_arg = 0;
        for (size_t i = 0; i < ref.size(); ++i) { worst = std::max(worst, rel(got[i], ref[i])); n_arg += argmax(got[i]) == argmax(ref[i]); }
        printf("    %-52s %4zu rows: worst rel diff %.3e (tol 1e-6), argmax equal %d / %zu\n", names[which], ref.size(), worst, n_arg, ref.size());
        CHECK(worst < 1e-6 && n_arg == (int) ref.size());
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// [11] MoE router in the Vulkan-fusable op sequence (LLAMA_GLM_ROUTER_FUSION): same logits as the old router graph
// ---------------------------------------------------------------------------------------------------------------------
static std::vector<std::vector<float>> router_scenario(llama_model * model, int fusion, int V) {
    glm_set_router_fusion(fusion);
    std::vector<std::vector<float>> out;
    const auto toks = random_tokens(120, V, 555);
    llama_context * ctx = make_ctx(model, 256, 256, 256);
    CHECK(ctx);
    CHECK(dec(ctx, toks, 0, 40) == 0);                                   // prefill: T = 40 routers
    for (int i = 0; i < 40; ++i) out.push_back(row(ctx, i, V));
    for (int t = 40; t < 80; ++t) { CHECK(dec(ctx, toks, t, 1) == 0); out.push_back(row(ctx, 0, V)); }   // T = 1
    for (int t = 80; t + 3 <= 120; t += 3) { CHECK(dec(ctx, toks, t, 3) == 0); for (int i = 0; i < 3; ++i) out.push_back(row(ctx, i, V)); }
    llama_free(ctx);
    glm_set_router_fusion(-1);
    return out;
}

static void test_router_fusion(llama_model * model) {
    const int V = TINY.vocab;
    printf("[11] tiny model: MoE router in the Vulkan-fusable sequence (clamp 1e-20 instead of +1e-20) vs the old router graph\n");
    const auto ref = router_scenario(model, 0, V);
    const auto got = router_scenario(model, 1, V);
    CHECK(ref.size() == got.size() && !ref.empty());
    double worst = 0; int n_arg = 0;
    for (size_t i = 0; i < ref.size(); ++i) { worst = std::max(worst, rel(got[i], ref[i])); n_arg += argmax(got[i]) == argmax(ref[i]); }
    printf("    %zu rows (prefill 40, 40 single-token decodes, 3-token decodes): worst rel diff %.3e (tol 1e-6), argmax equal %d / %zu\n",
           ref.size(), worst, n_arg, ref.size());
    CHECK(worst < 1e-6 && n_arg == (int) ref.size());
}

// ---------------------------------------------------------------------------------------------------------------------
// [12] KDA decode graph trims (LLAMA_GLM_KDA_ELIDE_CONT): free reshapes instead of CONT copies, bit-identical
// ---------------------------------------------------------------------------------------------------------------------
static std::vector<std::vector<float>> kda_scenario(llama_model * model, int elide, int V) {
    glm_set_kda_elide_cont(elide);
    std::vector<std::vector<float>> out;
    const auto toks = random_tokens(130, V, 616);
    llama_context * ctx = make_ctx(model, 256, 256, 256);
    CHECK(ctx);
    CHECK(dec(ctx, toks, 0, 70) == 0);                                   // chunked prefill (crosses the 64-token KDA chunk)
    for (int i = 0; i < 70; ++i) out.push_back(row(ctx, i, V));
    for (int t = 70; t < 100; ++t) { CHECK(dec(ctx, toks, t, 1) == 0); out.push_back(row(ctx, 0, V)); }   // T = 1: the autoregressive path
    for (int t = 100; t + 3 <= 130; t += 3) { CHECK(dec(ctx, toks, t, 3) == 0); for (int i = 0; i < 3; ++i) out.push_back(row(ctx, i, V)); }
    llama_free(ctx);
    glm_set_kda_elide_cont(-1);
    return out;
}

static void test_kda_elide(llama_model * model) {
    const int V = TINY.vocab;
    printf("[12] tiny model: KDA decode graph with CONT copies elided vs the old graph\n");
    const auto ref = kda_scenario(model, 0, V);
    const auto got = kda_scenario(model, 1, V);
    CHECK(ref.size() == got.size() && !ref.empty());
    double worst = 0; int n_arg = 0;
    for (size_t i = 0; i < ref.size(); ++i) { worst = std::max(worst, rel(got[i], ref[i])); n_arg += argmax(got[i]) == argmax(ref[i]); }
    printf("    %zu rows (prefill 70, 30 single-token decodes, 3-token decodes): worst rel diff %.3e (tol 1e-6), argmax equal %d / %zu\n",
           ref.size(), worst, n_arg, ref.size());
    CHECK(worst < 1e-6 && n_arg == (int) ref.size());
}

// ---------------------------------------------------------------------------------------------------------------------
// [13] fused KDA decode step (GGML_OP_KDA_STEP, LLAMA_GLM_KDA_FUSED): one node instead of ~16, same logits (CPU reference op)
// ---------------------------------------------------------------------------------------------------------------------
static void test_kda_fused(llama_model * model) {
    const int V = TINY.vocab;
    printf("[13] tiny model: fused KDA decode step vs the graph path (kill switch LLAMA_GLM_KDA_FUSED=0)\n");
    const char * names[4] = { "prefill 70 + 30 decodes + 3-token decodes", "prefill 70 + 100 decodes, seq_rm, 3-token decodes",
                              "multi-ubatch prefill", "speculative rollback + re-decode (snapshot rows)" };
    for (int which = 0; which < 4; ++which) {
        std::vector<std::vector<float>> res[2];
        for (int fused = 0; fused < 2; ++fused) {
            glm_set_kda_fused(fused);
            res[fused] = which == 0 ? kda_scenario(model, 1, V) : pk_scenario(model, 1, which - 1, V);
            glm_set_kda_fused(-1);
        }
        CHECK(res[0].size() == res[1].size() && !res[0].empty());
        double worst = 0; int n_arg = 0;
        for (size_t i = 0; i < res[0].size(); ++i) { worst = std::max(worst, rel(res[1][i], res[0][i])); n_arg += argmax(res[1][i]) == argmax(res[0][i]); }
        printf("    %-52s %4zu rows: worst rel diff %.3e (tol 1e-5), argmax equal %d / %zu\n", names[which], res[0].size(), worst, n_arg, res[0].size());
        CHECK(worst < 1e-5 && n_arg == (int) res[0].size());
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// [14] fused KDA conv (GGML_OP_KDA_CONV, LLAMA_GLM_KDA_CONV_FUSED): conv + SiLU + state update (+ snapshot rows) in one op
// ---------------------------------------------------------------------------------------------------------------------
static void test_kda_conv_fused(llama_model * model) {
    const int V = TINY.vocab;
    // op level (CPU, random data): new conv state identical, y within 2.4e-7 absolute of the SSM_CONV + SILU chain (float rounding)
    printf("[14] tiny model: fused KDA conv + conv-state update vs the SSM_CONV chain (kill switch LLAMA_GLM_KDA_CONV_FUSED=0)\n");
    const char * names[4] = { "prefill 70 + 30 decodes + 3-token decodes", "prefill 70 + 100 decodes, seq_rm, 3-token decodes",
                              "multi-ubatch prefill", "speculative rollback + re-decode (snapshot rows)" };
    for (int which = 0; which < 4; ++which) {
        std::vector<std::vector<float>> res[2];
        for (int fused = 0; fused < 2; ++fused) {
            glm_set_kda_conv_fused(fused);
            res[fused] = which == 0 ? kda_scenario(model, 1, V) : pk_scenario(model, 1, which - 1, V);
            glm_set_kda_conv_fused(-1);
        }
        CHECK(res[0].size() == res[1].size() && !res[0].empty());
        double worst = 0; int n_arg = 0;
        for (size_t i = 0; i < res[0].size(); ++i) { worst = std::max(worst, rel(res[1][i], res[0][i])); n_arg += argmax(res[1][i]) == argmax(res[0][i]); }
        printf("    %-52s %4zu rows: worst rel diff %.3e (tol 1e-5), argmax equal %d / %zu\n", names[which], res[0].size(), worst, n_arg, res[0].size());
        CHECK(worst < 1e-5 && n_arg == (int) res[0].size());
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// [15] split-K mHC fn mat-vec at T = 1 (LLAMA_GLM_MHC_SPLITK): chunk-major derived weights + partial sums summed in MHC_PRE
// ---------------------------------------------------------------------------------------------------------------------
static void test_mhc_splitk(llama_model * model) {
    const int V = TINY.vocab;
    printf("[15] tiny model: split-K mHC mat-vec (derived chunk-major fn weights, partial z summed in MHC_PRE) vs the single mat-vec\n");
    const char * names[4] = { "prefill 70 + 30 decodes + 3-token decodes", "prefill 70 + 100 decodes, seq_rm, 3-token decodes",
                              "multi-ubatch prefill", "speculative rollback + re-decode" };
    int n_split = 0;
    for (const auto & l : model->layers) if (l.hc_attn_fn_split) n_split++;
    printf("    derived split weights on %d layers\n", n_split);
    CHECK(n_split == (int) model->hparams.n_layer());
    for (int which = 0; which < 4; ++which) {
        std::vector<std::vector<float>> res[2];
        for (int on = 0; on < 2; ++on) {
            glm_set_mhc_splitk(on);
            res[on] = which == 0 ? kda_scenario(model, 1, V) : pk_scenario(model, 1, which - 1, V);
            glm_set_mhc_splitk(-1);
        }
        CHECK(res[0].size() == res[1].size() && !res[0].empty());
        double worst = 0; int n_arg = 0;
        for (size_t i = 0; i < res[0].size(); ++i) { worst = std::max(worst, rel(res[1][i], res[0][i])); n_arg += argmax(res[1][i]) == argmax(res[0][i]); }
        printf("    %-52s %4zu rows: worst rel diff %.3e (tol 1e-5), argmax equal %d / %zu\n", names[which], res[0].size(), worst, n_arg, res[0].size());
        CHECK(worst < 1e-5 && n_arg == (int) res[0].size());
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// [16] position-only DSA indexer tensors shared by the 11 DSA layers of a graph (LLAMA_GLM_DSA_SHARED): same math, fewer nodes
// ---------------------------------------------------------------------------------------------------------------------
static void test_dsa_shared(llama_model * model) {
    const int V = TINY.vocab;
    printf("[16] tiny model: shared position-only DSA tensors vs the per-layer build\n");
    const char * names[4] = { "prefill 70 + 30 decodes + 3-token decodes", "prefill 70 + 100 decodes, seq_rm, 3-token decodes",
                              "multi-ubatch prefill", "speculative rollback + re-decode" };
    for (int which = 0; which < 4; ++which) {
        std::vector<std::vector<float>> res[2];
        for (int on = 0; on < 2; ++on) {
            glm_set_dsa_shared(on);
            res[on] = which == 0 ? kda_scenario(model, 1, V) : pk_scenario(model, 1, which - 1, V);
            glm_set_dsa_shared(-1);
        }
        CHECK(res[0].size() == res[1].size() && !res[0].empty());
        double worst = 0; int n_arg = 0;
        for (size_t i = 0; i < res[0].size(); ++i) { worst = std::max(worst, rel(res[1][i], res[0][i])); n_arg += argmax(res[1][i]) == argmax(res[0][i]); }
        printf("    %-52s %4zu rows: worst rel diff %.3e (tol 1e-6; same ops, expected 0), argmax equal %d / %zu\n", names[which], res[0].size(), worst, n_arg, res[0].size());
        CHECK(worst < 1e-6 && n_arg == (int) res[0].size());
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// [17] fused clamped SwiGLU (GGML_GLU_OP_SWIGLU_LIMIT, LLAMA_GLM_SWIGLU_FUSED) vs CLAMP, CLAMP, SILU, MUL
// ---------------------------------------------------------------------------------------------------------------------
static void test_swiglu_fused(llama_model * model) {
    const int V = TINY.vocab;
    printf("[17] tiny model: fused clamped SwiGLU (dense MLP, routed experts, shared expert) vs the 4-op chain\n");
    const char * names[4] = { "prefill 70 + 30 decodes + 3-token decodes", "prefill 70 + 100 decodes, seq_rm, 3-token decodes",
                              "multi-ubatch prefill", "speculative rollback + re-decode" };
    for (int which = 0; which < 4; ++which) {
        std::vector<std::vector<float>> res[2];
        for (int on = 0; on < 2; ++on) {
            glm_set_swiglu_fused(on);
            res[on] = which == 0 ? kda_scenario(model, 1, V) : pk_scenario(model, 1, which - 1, V);
            glm_set_swiglu_fused(-1);
        }
        CHECK(res[0].size() == res[1].size() && !res[0].empty());
        double worst = 0; int n_arg = 0;
        for (size_t i = 0; i < res[0].size(); ++i) { worst = std::max(worst, rel(res[1][i], res[0][i])); n_arg += argmax(res[1][i]) == argmax(res[0][i]); }
        printf("    %-52s %4zu rows: worst rel diff %.3e (tol 1e-5), argmax equal %d / %zu\n", names[which], res[0].size(), worst, n_arg, res[0].size());
        CHECK(worst < 1e-5 && n_arg == (int) res[0].size());
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// [18] KDA forget gate folded into GGML_OP_KDA_STEP (LLAMA_GLM_KDA_GATE_FUSED) vs the ADD, MUL, NEG, SIGMOID, SCALE chain
// ---------------------------------------------------------------------------------------------------------------------
static void test_kda_gate_fused(llama_model * model) {
    const int V = TINY.vocab;
    printf("[18] tiny model: KDA forget gate folded into the step op vs the 5-op gate chain\n");
    const char * names[4] = { "prefill 70 + 30 decodes + 3-token decodes", "prefill 70 + 100 decodes, seq_rm, 3-token decodes",
                              "multi-ubatch prefill", "speculative rollback + re-decode" };
    for (int which = 0; which < 4; ++which) {
        std::vector<std::vector<float>> res[2];
        for (int on = 0; on < 2; ++on) {
            glm_set_kda_gate_fused(on);
            res[on] = which == 0 ? kda_scenario(model, 1, V) : pk_scenario(model, 1, which - 1, V);
            glm_set_kda_gate_fused(-1);
        }
        CHECK(res[0].size() == res[1].size() && !res[0].empty());
        double worst = 0; int n_arg = 0;
        for (size_t i = 0; i < res[0].size(); ++i) { worst = std::max(worst, rel(res[1][i], res[0][i])); n_arg += argmax(res[1][i]) == argmax(res[0][i]); }
        printf("    %-52s %4zu rows: worst rel diff %.3e (tol 1e-5), argmax equal %d / %zu\n", names[which], res[0].size(), worst, n_arg, res[0].size());
        CHECK(worst < 1e-5 && n_arg == (int) res[0].size());
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// [19] F16 router copy (LLAMA_GLM_ROUTER_F16=1, load-time): (a) tiny model end to end vs the F32 router; (b) top-8 agreement of the 288-expert
//      router at the real shape with synthetic weights / activations (the real model cannot run here: this bounds the selection-flip rate only)
// ---------------------------------------------------------------------------------------------------------------------
static void test_router_f16(const std::string & path, llama_model * f32_model) {
    const int V = TINY.vocab;
    printf("[19] F16 router copy (opt-in): tiny model vs the F32 router, and top-8 agreement at 288 experts\n");
    setenv("LLAMA_GLM_ROUTER_F16", "1", 1);
    llama_model_params mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.n_gpu_layers = 0;
    llama_model * h = llama_model_load_from_file(path.c_str(), mp);
    unsetenv("LLAMA_GLM_ROUTER_F16");
    CHECK(h);
    int n_f16 = 0;
    for (const auto & l : h->layers) n_f16 += l.ffn_gate_inp_f16 != nullptr;
    printf("    derived F16 routers on %d layers (MoE layers: %d)\n", n_f16, (int) h->hparams.n_layer() - (int) h->hparams.n_layer_dense_lead);
    CHECK(n_f16 == (int) h->hparams.n_layer() - (int) h->hparams.n_layer_dense_lead);
    auto a = kda_scenario(f32_model, 1, V), b = kda_scenario(h, 1, V);
    CHECK(a.size() == b.size() && !a.empty());
    double worst = 0; int n_arg = 0;
    for (size_t i = 0; i < a.size(); ++i) { worst = std::max(worst, rel(b[i], a[i])); n_arg += argmax(b[i]) == argmax(a[i]); }
    printf("    tiny model, %zu logit rows: worst rel diff %.3e, argmax equal %d / %zu\n", a.size(), worst, n_arg, a.size());
    CHECK(worst < 5e-3 && n_arg == (int) a.size());
    llama_model_free(h);

    // (b) real router shape: W [288, 4096] ~ N(0, 0.02), u = RMS-normed N(0, 1) * norm weight ~ 1 (the router input), bias ~ N(0, 0.02): selection = top-8 of sigmoid(z) + bias
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int E = 4096, NE = 288, NU = 8, NT = 2000;
    std::vector<float> W((size_t) E * NE), Wh((size_t) E * NE), bias(NE);
    for (auto & x : W) x = 0.02f * nd(rng);
    for (size_t i = 0; i < W.size(); ++i) Wh[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(W[i]));
    for (auto & x : bias) x = 0.02f * nd(rng);
    std::vector<float> u(E);
    int same_set = 0, same_order = 0; double max_dz = 0, sum_dz = 0; int64_t n_dz = 0;
    for (int t = 0; t < NT; ++t) {
        double ss = 0; for (auto & x : u) { x = nd(rng); ss += (double) x * x; }
        const float inv = 1.0f / std::sqrt((float) (ss / E) + 1e-5f);
        for (auto & x : u) x *= inv;
        std::vector<float> za(NE), zb(NE);
        for (int e = 0; e < NE; ++e) {
            double sa = 0, sb = 0;
            for (int k = 0; k < E; ++k) { sa += (double) W[(size_t) e * E + k] * u[k]; sb += (double) Wh[(size_t) e * E + k] * u[k]; }
            za[e] = (float) sa; zb[e] = (float) sb;
            max_dz = std::max(max_dz, std::fabs(sa - sb)); sum_dz += std::fabs(sa - sb); n_dz++;
        }
        auto topk = [&](const std::vector<float> & z) {
            std::vector<int> idx(NE); for (int e = 0; e < NE; ++e) idx[e] = e;
            auto sc = [&](int e) { return 1.0f / (1.0f + std::exp(-z[e])) + bias[e]; };
            std::partial_sort(idx.begin(), idx.begin() + NU, idx.end(), [&](int x, int y) { return sc(x) > sc(y); });
            idx.resize(NU);
            return idx;
        };
        auto ia = topk(za), ib = topk(zb);
        same_order += ia == ib;
        std::sort(ia.begin(), ia.end()); std::sort(ib.begin(), ib.end());
        same_set += ia == ib;
    }
    printf("    288 experts, %d tokens, synthetic router: |dz| max %.2e mean %.2e; top-8 set equal %d / %d (%.2f%%), order equal %d / %d\n", NT, max_dz, sum_dz / n_dz, same_set, NT,
           100.0 * same_set / NT, same_order, NT);
    CHECK(same_set >= NT * 97 / 100); // F16 rounding flips only near-ties: not a bit-exact change, hence opt-in
}

// ---------------------------------------------------------------------------------------------------------------------
// [16] single-tensor limit guard (task 18): the attention scores [n_ctx, n_head, n_ubatch] F32 must stay below the device's single-tensor
// limit (Vulkan: maxStorageBufferRange; above it the op silently moves to the CPU or the GPU faults), so the context clamps n_ubatch
// ---------------------------------------------------------------------------------------------------------------------
static void test_tensor_limit(llama_model * model) {
    printf("[16] tiny model: LLAMA_GLM_DSA_MAX_TENSOR_BYTES clamps n_ubatch (scores [n_ctx, n_head, n_ubatch] F32)\n");
    // n_ctx 4096, n_head 4: 4096 * 4 * 4 B = 64 KiB per ubatch row -> 4 MiB allows 64 rows
    setenv("LLAMA_GLM_DSA_MAX_TENSOR_BYTES", "4194304", 1);
    llama_context * x = make_ctx(model, 4096, 512, 512);
    CHECK(x);
    printf("    limit 4194304 B: n_ubatch 512 -> %u\n", llama_n_ubatch(x));
    CHECK(llama_n_ubatch(x) == 64);
    llama_free(x);
    setenv("LLAMA_GLM_DSA_MAX_TENSOR_BYTES", "0", 1); // 0 = unlimited
    x = make_ctx(model, 4096, 512, 512);
    CHECK(x && llama_n_ubatch(x) == 512);
    llama_free(x);
    unsetenv("LLAMA_GLM_DSA_MAX_TENSOR_BYTES");
}

// ---------------------------------------------------------------------------------------------------------------------
// [17] dense absorbed prefill: the two [lora, N] x [lora, n_head * T] GEMMs (LLAMA_GLM_DSA_DENSE_GEMM, default) == the mat-vec batched over
// n_head * T (=0). Needs prefill ubatches to run absorbed: LLAMA_GLM_DSA_ABSORB_MAX_T >= 32 in the environment (read once per process).
// ---------------------------------------------------------------------------------------------------------------------
static void test_dense_gemm(llama_model * model) {
    const char * e = getenv("LLAMA_GLM_DSA_ABSORB_MAX_T");
    if (!e || atoi(e) < 32) {
        printf("[17] SKIP (set LLAMA_GLM_DSA_ABSORB_MAX_T=32 or more to run the dense-GEMM check)\n");
        return;
    }
    const int V = TINY.vocab, L = 150;
    printf("[17] tiny model: dense absorbed prefill, GEMM vs batched mat-vec (%d tokens as 32-token ubatches, then 3 decodes)\n", L);
    const auto toks = random_tokens(L + 3, V, 55);
    auto run = [&](const char * gemm) {
        setenv("LLAMA_GLM_DSA_DENSE_GEMM", gemm, 1);
        llama_context * ctx = make_ctx(model, 512, 512, 32);
        CHECK(ctx);
        std::vector<std::vector<float>> out;
        for (int first = 0; first < L; first += 32) { const int n = std::min(32, L - first); CHECK(dec(ctx, toks, first, n) == 0); out.push_back(row(ctx, n - 1, V)); }
        for (int t = L; t < L + 3; ++t) { CHECK(dec(ctx, toks, t, 1) == 0); out.push_back(row(ctx, 0, V)); }
        llama_free(ctx);
        return out;
    };
    const auto a = run("0"), b = run("1");
    unsetenv("LLAMA_GLM_DSA_DENSE_GEMM");
    double worst = 0;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, rel(b[i], a[i]));
    printf("    worst rel diff %.3e (tol %.0e) over %zu rows\n", worst, TOL, a.size());
    CHECK(worst < TOL);
}

// ---------------------------------------------------------------------------------------------------------------------
// [18] fused sparse latent attention (GGML_OP_DSA_ATTN, task 23): cached prefill with T > 8 through the op == the dense path.
// The tiny model's width is index_topk + pool - 1 = 35 cells: prefill in 12-token ubatches so N goes from below the width (the op is not
// used: N <= width) to above it (used), then 9-token batches (still > 8, fused) and decodes (never fused). Rollback is covered by [10]/[14] (the op reads the same cache cells).
// The CPU op is the reference of the Vulkan one (test-backend-ops DSA_ATTN).
// ---------------------------------------------------------------------------------------------------------------------
static void test_sparse_attn(llama_model * model) {
    const int V = TINY.vocab, L = 150;
    printf("[18] tiny model: fused sparse latent attention vs the dense path (%d tokens as 12-token ubatches, then 9-token batches, then decodes)\n", L);
    const auto toks = random_tokens(L + 6, V, 66);
    auto run = [&](int sparse) {
        glm_set_dsa_sparse_attn(sparse);
        llama_context * ctx = make_ctx(model, 512, 512, 12);
        CHECK(ctx);
        std::vector<std::vector<float>> out;
        int first = 0;
        for (; first < 100;) { const int n = std::min(12, 100 - first); CHECK(dec(ctx, toks, first, n) == 0); out.push_back(row(ctx, n - 1, V)); first += n; }
        for (; first + 9 <= L; first += 9) { CHECK(dec(ctx, toks, first, 9) == 0); out.push_back(row(ctx, 8, V)); }
        for (int t = first; t < first + 3; ++t) { CHECK(dec(ctx, toks, t, 1) == 0); out.push_back(row(ctx, 0, V)); }
        llama_free(ctx);
        glm_set_dsa_sparse_attn(-1);
        return out;
    };
    const int64_t b0 = glm_dsa_sparse_attn_built();
    const auto dense = run(0);
    CHECK(glm_dsa_sparse_attn_built() == b0); // the dense run must not build the fused op
    const auto sparse = run(1);
    const int64_t n_fused = glm_dsa_sparse_attn_built() - b0;
    printf("    fused DSA_ATTN nodes built in the sparse run: %lld\n", (long long) n_fused);
    CHECK(n_fused > 0); // the op was really used
    CHECK(dense.size() == sparse.size());
    double worst = 0;
    int n_arg = 0;
    for (size_t i = 0; i < dense.size(); ++i) {
        const double d = rel(sparse[i], dense[i]);
        worst = std::max(worst, d);
        n_arg += argmax(sparse[i]) == argmax(dense[i]);
    }
    printf("    worst rel diff %.3e (tol %.0e), argmax equal %d / %zu\n", worst, TOL, n_arg, dense.size());
    CHECK(worst < TOL && n_arg == (int) dense.size());
}

// ---------------------------------------------------------------------------------------------------------------------
// [19] fused indexer head reduction (GGML_OP_DSA_IDX_REDUCE, task 23) vs the scale / relu / mul / cont(permute) / sum_rows chain it replaces:
// the selected tokens (and so the logits) must not change. Prefill in 12-token ubatches (cached, N crossing the width), 9-token batches, decodes.
// ---------------------------------------------------------------------------------------------------------------------
static void test_idx_reduce(llama_model * model) {
    const int V = TINY.vocab, L = 150;
    printf("[19] tiny model: fused indexer head reduction vs the op chain (%d tokens as 12-token ubatches, 9-token batches, decodes)\n", L);
    const auto toks = random_tokens(L + 6, V, 67);
    auto run = [&](int fused) {
        glm_set_dsa_idx_reduce(fused);
        llama_context * ctx = make_ctx(model, 512, 512, 12);
        CHECK(ctx);
        std::vector<std::vector<float>> out;
        int first = 0;
        for (; first < 100;) { const int n = std::min(12, 100 - first); CHECK(dec(ctx, toks, first, n) == 0); out.push_back(row(ctx, n - 1, V)); first += n; }
        for (; first + 9 <= L; first += 9) { CHECK(dec(ctx, toks, first, 9) == 0); out.push_back(row(ctx, 8, V)); }
        for (int t = first; t < first + 3; ++t) { CHECK(dec(ctx, toks, t, 1) == 0); out.push_back(row(ctx, 0, V)); }
        llama_free(ctx);
        glm_set_dsa_idx_reduce(-1);
        return out;
    };
    const auto chain = run(0), fused = run(1);
    CHECK(chain.size() == fused.size());
    double worst = 0, any = 0;
    int n_arg = 0;
    for (size_t i = 0; i < chain.size(); ++i) {
        const double d = rel(fused[i], chain[i]);
        worst = std::max(worst, d); any = std::max(any, d);
        n_arg += argmax(fused[i]) == argmax(chain[i]);
    }
    printf("    worst rel diff %.3e (tol %.0e), argmax equal %d / %zu\n", worst, TOL, n_arg, chain.size());
    CHECK(worst < TOL && n_arg == (int) chain.size());
}

// ---------------------------------------------------------------------------------------------------------------------
// [15] long-context prefill on the GPU (task 18): a cluster rank died with a Vulkan page fault once the cache passed ~18k cells while prefilling
// 512-token ubatches MLA-absorbed. GLM_DSA_LONG_CTX=<tokens> (needs a GPU; run with LLAMA_GLM_DSA_ABSORB_MAX_T=4096
// LLAMA_GLM_DSA_WINDOW_ELEMS=268435456 LLAMA_GLM_DSA_MAX_CTX=1048576): the tiny model, weights + caches on the GPU,
// prefilled in 512-token ubatches; every ubatch's last-row logits are compared with the same run on the CPU.
// ---------------------------------------------------------------------------------------------------------------------
// GLM_DSA_LONG_CTX_TRACE=1: evaluate the graph node by node and log every node with > 1M elements before it runs, so a GPU fault
// names the op that caused it (the last line printed)
static bool trace_cb(ggml_tensor * t, bool ask, void *) {
    // GLM_DSA_LONG_CTX_TRACE_OPS=<comma list of op names>: only those nodes are evaluated alone (everything else batches as usual)
    if (const char * ops = getenv("GLM_DSA_LONG_CTX_TRACE_OPS")) {
        if (!strstr(ops, ggml_op_name(t->op)) || ggml_nelements(t) < 1000000) return false;
        if (ask) { fprintf(stderr, "ALONE %s %s [%lld,%lld,%lld,%lld]\n", ggml_op_name(t->op), t->name, (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]); fflush(stderr); }
        return true;
    }
    if (ggml_nelements(t) < 1000000) return false;
    if (ask) {
        fprintf(stderr, "TRACE %s %s [%lld,%lld,%lld,%lld] src0 %s [%lld,%lld,%lld,%lld]\n", ggml_op_name(t->op), t->name, (long long) t->ne[0], (long long) t->ne[1],
                (long long) t->ne[2], (long long) t->ne[3], t->src[0] ? t->src[0]->name : "-", t->src[0] ? (long long) t->src[0]->ne[0] : 0,
                t->src[0] ? (long long) t->src[0]->ne[1] : 0, t->src[0] ? (long long) t->src[0]->ne[2] : 0, t->src[0] ? (long long) t->src[0]->ne[3] : 0);
        fflush(stderr);
    }
    return true;
}
static void test_long_ctx_gpu(const std::string & path, int L) {
    printf("[15] tiny model, %d-token prefill as 512-token ubatches, GPU vs CPU\n", L);
    const auto toks = random_tokens(L, TINY.vocab, 1234);
    auto run = [&](int ngl) {
        llama_model_params mp = llama_model_default_params();
        mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.n_gpu_layers = ngl;
        llama_model * m = llama_model_load_from_file(path.c_str(), mp);
        CHECK(m);
        llama_context * ctx = make_ctx(m, getenv("GLM_DSA_LONG_CTX_NCTX") ? (uint32_t) atoi(getenv("GLM_DSA_LONG_CTX_NCTX")) : (uint32_t) (L + 64), 2048, getenv("GLM_DSA_LONG_CTX_UB") ? (uint32_t) atoi(getenv("GLM_DSA_LONG_CTX_UB")) : 512);
        CHECK(ctx);
        std::vector<std::vector<float>> out;
        for (int first = 0; first < L; first += 512) {
            const int n = std::min(512, L - first);
            if (getenv("GLM_DSA_LONG_CTX_EVERY")) { printf("    ngl %d: starting ubatch at %d\n", ngl, first); fflush(stdout); }
            if (getenv("GLM_DSA_LONG_CTX_TRACE") && first >= atoi(getenv("GLM_DSA_LONG_CTX_TRACE"))) llama_set_eval_callback(ctx, trace_cb, nullptr);
            CHECK(dec(ctx, toks, first, n) == 0);
            out.push_back(row(ctx, n - 1, TINY.vocab));
            if (getenv("GLM_DSA_LONG_CTX_EVERY") || first % 4096 == 0) { printf("    ngl %d: %d / %d tokens\n", ngl, first + n, L); fflush(stdout); }
        }
        llama_free(ctx);
        llama_model_free(m);
        return out;
    };
    // GLM_DSA_LONG_CTX_REF=<file>: write (missing file) or compare against (existing file) the per-ubatch logits, so the reference can be
    // produced by a separate CPU-only process (GGML_VK_VISIBLE_DEVICES=99); without it the run only checks that the GPU does not fault
    const auto gpu = run(99);
    const char * ref_path = getenv("GLM_DSA_LONG_CTX_REF");
    if (!ref_path) {
        printf("    %zu ubatches decoded, no reference compared\n", gpu.size());
        return;
    }
    std::vector<std::vector<float>> cpu;
    if (FILE * f = fopen(ref_path, "rb")) {
        for (size_t i = 0; i < gpu.size(); ++i) {
            std::vector<float> r(TINY.vocab);
            CHECK(fread(r.data(), sizeof(float), r.size(), f) == r.size());
            cpu.push_back(r);
        }
        fclose(f);
    } else {
        FILE * w = fopen(ref_path, "wb");
        CHECK(w);
        for (const auto & r : gpu) fwrite(r.data(), sizeof(float), r.size(), w);
        fclose(w);
        printf("    wrote the reference logits of %zu ubatches to %s\n", gpu.size(), ref_path);
        return;
    }
    double worst = 0;
    for (size_t i = 0; i < gpu.size(); ++i) {
        worst = std::max(worst, rel(gpu[i], cpu[i]));
        if (getenv("GLM_DSA_LONG_CTX_EVERY")) printf("    ubatch %zu: rel diff %.3e\n", i, rel(gpu[i], cpu[i]));
    }
    printf("    worst rel diff GPU vs CPU over %zu ubatches: %.3e (tol %.0e)\n", gpu.size(), worst, TOL);
    CHECK(worst < TOL);
}

int main() {
    g_nt = std::max(1, (int) std::min(8u, std::thread::hardware_concurrency()));
    llama_backend_init();

    const std::string path = write_tiny_gguf("glm-dsa-decode-tiny.gguf");
    llama_model_params mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.n_gpu_layers = 0;
    llama_model * tiny = llama_model_load_from_file(path.c_str(), mp);
    CHECK(tiny);

    if (const char * lc = getenv("GLM_DSA_LONG_CTX")) {
        // GLM_DSA_LONG_CTX_HEADS=<n>: attention dims of the real model (n_head heads, latent 512, head 128, index_topk 2048 = width 2051,
        // 32 indexer heads of 128) around the tiny trunk, so the attention tensors have their real per-token size
        const char * hh = getenv("GLM_DSA_LONG_CTX_HEADS");
        dims big = TINY;
        big.n_head = hh ? (uint32_t) atoi(hh) : TINY.n_head;
        if (hh) { big.n_lora_kv = 512; big.head_k = 128; big.head_v = 128; big.topk = 2048; big.idx_heads = 32; big.idx_dim = 128; }
        const std::string bpath = write_tiny_gguf("glm-dsa-long-ctx.gguf", big);
        test_long_ctx_gpu(bpath, atoi(lc));
        remove(bpath.c_str());
        remove(path.c_str());
        printf("test-glm-dsa-decode: PASS (long-context part only)\n");
        return 0;
    }
    const char * gguf_path = getenv("GLM_DSA_TEST_GGUF");
    const bool have_hf = gguf_path && *gguf_path;
    if (have_hf) {
        test_hf_decode(gguf_path);
    } else {
        printf("[1] [2b] SKIP (GLM_DSA_TEST_GGUF not set; build it with tests/glm-dsa/make_test_gguf.py)\n");
    }
    {
        printf("[2] tiny model: 16 tokens as 8+8, 10+6, 4x4 and 1x16 vs the single pass\n");
        multi_ubatch(tiny, TINY.vocab, 16, random_tokens(16, TINY.vocab, 3));
        printf("[2] tiny model, 22 tokens (pool boundary: 22 = 5 pools + 2) as 8+8+6 / 1x22\n");
        multi_ubatch(tiny, TINY.vocab, 22, random_tokens(22, TINY.vocab, 4));
    }
    test_long(tiny);
    test_defaults(tiny);
    test_seq_ops(tiny);
    test_stale_cache(tiny);
    test_graph_reuse(tiny);
    test_absorb(tiny);
    test_absorb_quant();
    test_pool_key_cache(tiny);
    test_router_fusion(tiny);
    test_kda_elide(tiny);
    test_kda_fused(tiny);
    test_kda_conv_fused(tiny);
    test_mhc_splitk(tiny);
    test_dsa_shared(tiny);
    test_swiglu_fused(tiny);
    test_kda_gate_fused(tiny);
    test_router_f16(path, tiny);
    test_tensor_limit(tiny);
    test_dense_gemm(tiny);
    test_sparse_attn(tiny);
    test_idx_reduce(tiny);

    llama_model_free(tiny);
    remove(path.c_str());
    llama_backend_free();
    printf("test-glm-dsa-decode: PASS%s\n", have_hf ? "" : " (HF parts skipped)");
    return 0;
}
