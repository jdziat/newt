// GLM-5.3 (glm-dsa) MTP speculative decoding plumbing, on tiny synthetic models (no weights file needed).
//
// The MTP head of the tiny model has random weights: these tests check plumbing and state handling, not draft quality.
//  [1] a full GGUF with a NextN (MTP) layer (block_count 6, nextn_predict_layers 1) gives the same trunk logits as the GGUF without
//      it: the trunk ignores the NextN layer and the main memory holds no cache for it
//  [2] snapshot rollback (n_spec_rollback 3): verify batches [t, d1..dk] with accepted / forced-rejected drafts, then
//      seq_rm(p, -1) of the rejected tail; every kept position's logits == one single pass over the final sequence (2e-5
//      relative), the decode continues from the rolled-back state, partial seq_rm outside the snapshot window is still refused
//  [3] MTP head (MTP-only GGUF, draft context): batched rows == the same rows one at a time (its DSA cache), the hidden input
//      matters, chained hidden output exists
//  [4] common_speculative (--spec-type mtp + MTP draft model): greedy speculative decode with draft length 1 and 3 is
//      token-identical to plain greedy decode, and the per-position logits of the verify batches match plain decode (2e-5)
#include "llama.h"
#include "llama-arch.h"
#include "llama-model.h"
#include "llama-model-loader.h"
#include "llama-tp-shard.h"
#include "models/models.h"

#include "common.h"
#include "speculative.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)

static const double TOL = 2e-5;

// ---------------------------------------------------------------------------------------------------------------------
// tiny synthetic models: layers 0-2 dense KDA, 3 DSA, 4 KDA + MoE; optional NextN layer 5 (DSA + MoE + nextn.*)
// ---------------------------------------------------------------------------------------------------------------------
struct dims {
    uint32_t n_layer, n_embd, n_head, kda_head, topk, idx_heads, idx_dim, pool, n_expert, n_used, n_shared, n_dense_lead,
             n_ff_exp, n_ff, d_conv, n_lora_kv, n_lora_q, head_k, head_v, vocab;
};
static const dims TINY = { 5, 64, 4, 16, 32, 2, 8, 4, 6, 2, 1, 3, 24, 48, 4, 12, 24, 16, 16, 32 };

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

    batch_in(const std::vector<llama_token> & t, int p0) {
        const int n = (int) t.size();
        tok = t;
        pos.resize(n); n_seq.assign(n, 1); seq.assign(n, 0); seq_ptr.resize(n); logits.assign(n, 1);
        for (int i = 0; i < n; ++i) { pos[i] = p0 + i; seq_ptr[i] = &seq[i]; }
        b = { n, tok.data(), nullptr, pos.data(), n_seq.data(), seq_ptr.data(), logits.data() };
    }
};

static llama_context * make_ctx(llama_model * model, uint32_t n_ctx, uint32_t n_spec) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = n_ctx; cp.n_ubatch = n_ctx; cp.n_seq_max = 1;
    cp.n_threads = g_nt; cp.n_threads_batch = g_nt;
    cp.n_spec_rollback = n_spec;
    return llama_init_from_model(model, cp);
}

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
static void clear_mem(llama_context * ctx) { llama_memory_clear(llama_get_memory(ctx), true); }
static int dec(llama_context * ctx, const std::vector<llama_token> & t, int p0) {
    batch_in b(t, p0);
    return llama_decode(ctx, b.b);
}
static std::vector<std::vector<float>> full_pass(llama_context * ctx, const std::vector<llama_token> & t, int V) {
    clear_mem(ctx);
    CHECK(dec(ctx, t, 0) == 0);
    std::vector<std::vector<float>> r;
    for (size_t i = 0; i < t.size(); ++i) r.push_back(row(ctx, (int) i, V));
    return r;
}

// ---------------------------------------------------------------------------------------------------------------------
// [1] the NextN layer does not change the trunk
// ---------------------------------------------------------------------------------------------------------------------
static void test_nextn_ignored(llama_model * plain, llama_model * with_mtp) {
    printf("[1] trunk with and without the NextN layer in the GGUF\n");
    const int V = TINY.vocab, L = 40;
    CHECK(with_mtp->hparams.n_layer_all == TINY.n_layer + 1 && with_mtp->hparams.n_layer_nextn == 1 && !with_mtp->hparams.nextn_only);
    CHECK(with_mtp->layers[TINY.n_layer].nextn.eh_proj != nullptr);
    const auto toks = random_tokens(L, V, 11);
    llama_context * a = make_ctx(plain, 128, 0);
    llama_context * b = make_ctx(with_mtp, 128, 0);
    CHECK(a && b);
    const auto ra = full_pass(a, toks, V);
    const auto rb = full_pass(b, toks, V);
    double worst = 0;
    for (int i = 0; i < L; ++i) worst = std::max(worst, rel(rb[i], ra[i]));
    printf("    %d positions, worst rel diff %.3e (expect 0)\n", L, worst);
    CHECK(worst == 0.0);
    // the main memory of the MTP GGUF holds no cache for the NextN layer: incremental decode == single pass
    clear_mem(b);
    CHECK(dec(b, std::vector<llama_token>(toks.begin(), toks.begin() + 20), 0) == 0);
    for (int p = 20; p < L; ++p) {
        CHECK(dec(b, { toks[p] }, p) == 0);
        CHECK(rel(row(b, 0, V), ra[p]) < TOL);
    }
    llama_free(a);
    llama_free(b);
}

// ---------------------------------------------------------------------------------------------------------------------
// [2] snapshot rollback without re-decode
// ---------------------------------------------------------------------------------------------------------------------
static void test_rollback(llama_model * model) {
    printf("[2] snapshot rollback (n_spec_rollback 3): verify batches with accepted / rejected drafts == one single pass\n");
    const int V = TINY.vocab;
    const int P = 23;           // prompt
    const int N = 140;          // final length (crosses the 64-token KDA chunk and many 4-token pools)
    std::mt19937 rng(5);

    // reference: the final sequence is a fixed random sequence; drafts are taken from it (accepted) or random (rejected)
    const auto seq = random_tokens(N, V, 21);
    llama_context * ref_ctx = make_ctx(model, 256, 0);
    const auto ref = full_pass(ref_ctx, seq, V);
    llama_free(ref_ctx);

    llama_context * ctx = make_ctx(model, 256, 3);
    CHECK(ctx);
    auto * mem = llama_get_memory(ctx);
    CHECK(llama_memory_spec_rollback_max(mem) == 3);
    CHECK(dec(ctx, std::vector<llama_token>(seq.begin(), seq.begin() + P), 0) == 0);
    CHECK(rel(row(ctx, P - 1, V), ref[P - 1]) < TOL);

    int pos = P;               // next position to decode (seq[pos] is the "sampled" token)
    int n_rounds = 0, n_acc_total = 0, n_rej = 0;
    double worst = 0;
    int hist[4] = { 0, 0, 0, 0 };
    while (pos < N - 4) {
        const int k = 1 + (int) (rng() % 3);            // drafts 1..3
        const int acc = (int) (rng() % (k + 1));         // accepted drafts 0..k
        std::vector<llama_token> b = { seq[pos] };
        for (int i = 0; i < k; ++i) {
            llama_token d = seq[pos + 1 + i];
            if (i >= acc) {
                d = (llama_token) ((d + 1 + rng() % (V - 1)) % V); // != the true token
            }
            b.push_back(d);
        }
        CHECK(dec(ctx, b, pos) == 0);
        // rows 0..acc are positions of the true sequence
        for (int i = 0; i <= acc; ++i) {
            worst = std::max(worst, rel(row(ctx, i, V), ref[pos + i]));
        }
        const int keep_end = pos + acc + 1; // positions < keep_end stay
        if (acc < k) {
            CHECK(llama_memory_seq_rm(mem, 0, keep_end, -1));
            n_rej++;
        }
        CHECK(llama_memory_seq_pos_max(mem, 0) == keep_end - 1);
        hist[acc]++;
        n_acc_total += acc;
        n_rounds++;
        pos = keep_end;
    }
    // plain single-token decodes after the last rollback continue from the right state
    for (; pos < N; ++pos) {
        CHECK(dec(ctx, { seq[pos] }, pos) == 0);
        worst = std::max(worst, rel(row(ctx, 0, V), ref[pos]));
    }
    printf("    %d verify rounds (accepted 0/1/2/3: %d/%d/%d/%d), %d rollbacks, worst rel diff %.3e (tol %.0e)\n",
           n_rounds, hist[0], hist[1], hist[2], hist[3], n_rej, worst, TOL);
    CHECK(worst < TOL);
    GGML_UNUSED(n_acc_total);

    // outside the snapshot window partial removal is still refused (and changes nothing)
    {
        const llama_pos pm = llama_memory_seq_pos_max(mem, 0);
        CHECK(!llama_memory_seq_rm(mem, 0, pm - 5, -1));                 // last ubatch was a single token: no snapshot
        CHECK(llama_memory_seq_pos_max(mem, 0) == pm);
        CHECK(dec(ctx, { 3, 4, 5 }, pm + 1) == 0);
        CHECK(llama_memory_seq_rm(mem, 0, pm + 2, -1));                  // inside: ok
        CHECK(!llama_memory_seq_rm(mem, 0, pm + 1, -1));                 // a second rollback in the same window: refused
    }

    // RED: the same rejected round without rollback leaves the state after the rejected draft (the logits differ)
    {
        clear_mem(ctx);
        CHECK(dec(ctx, std::vector<llama_token>(seq.begin(), seq.begin() + P), 0) == 0);
        const llama_token wrong = (llama_token) ((seq[P + 1] + 7) % V);
        CHECK(dec(ctx, { seq[P], wrong }, P) == 0);
        // no seq_rm: position P+1 holds the wrong token, so decoding seq[P+1] at P+2 must not match the reference at P+1
        llama_context * bad = make_ctx(model, 256, 3);
        CHECK(dec(bad, std::vector<llama_token>(seq.begin(), seq.begin() + P), 0) == 0);
        CHECK(dec(bad, { seq[P], wrong }, P) == 0);
        // pretend the state was rolled back by only removing the attention part: not possible through the public API, so
        // compare "rollback" vs "no rollback" continuation instead
        CHECK(llama_memory_seq_rm(llama_get_memory(bad), 0, P + 1, -1));
        CHECK(dec(bad, { seq[P + 1] }, P + 1) == 0);
        CHECK(dec(ctx, { seq[P + 1] }, P + 2) == 0);
        const double d_ok  = rel(row(bad, 0, V), ref[P + 1]);
        const double d_bad = rel(row(ctx, 0, V), ref[P + 1]);
        printf("    rolled back: rel diff %.3e; not rolled back: %.3e (must be large)\n", d_ok, d_bad);
        CHECK(d_ok < TOL && d_bad > 1e-3);
        llama_free(bad);
    }
    llama_free(ctx);
}

// ---------------------------------------------------------------------------------------------------------------------
// [3] MTP head
// ---------------------------------------------------------------------------------------------------------------------
static void test_mtp_head(llama_model * mtp) {
    printf("[3] MTP head: batched rows == rows one at a time, the hidden input is used\n");
    const int V = TINY.vocab, E = TINY.n_embd, n = 12;
    CHECK(mtp->hparams.nextn_only);
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> H((size_t) n * E);
    for (auto & x : H) x = nd(rng);
    const auto toks = random_tokens(n, V, 4);

    llama_context * a = make_ctx(mtp, 64, 0);
    CHECK(a);
    llama_set_input_hidden(a, H.data(), n);
    CHECK(dec(a, toks, 0) == 0);
    std::vector<std::vector<float>> batched, hid;
    for (int i = 0; i < n; ++i) {
        batched.push_back(row(a, i, V));
        const float * h = llama_get_embeddings_raw_ith(a, i);
        CHECK(h);
        hid.emplace_back(h, h + E);
    }
    clear_mem(a);
    double worst = 0, worst_h = 0;
    for (int i = 0; i < n; ++i) {
        llama_set_input_hidden(a, H.data() + (size_t) i * E, 1);
        CHECK(dec(a, { toks[i] }, i) == 0);
        worst = std::max(worst, rel(row(a, 0, V), batched[i]));
        const float * h = llama_get_embeddings_raw_ith(a, 0);
        worst_h = std::max(worst_h, rel(std::vector<float>(h, h + E), hid[i]));
    }
    printf("    %d rows: worst rel diff logits %.3e, block output %.3e (tol %.0e)\n", n, worst, worst_h, TOL);
    CHECK(worst < TOL && worst_h < TOL);
    // the hidden input matters
    clear_mem(a);
    std::vector<float> H2 = H;
    for (int i = 0; i < E; ++i) H2[(size_t) (n - 1) * E + i] *= -1.0f;
    llama_set_input_hidden(a, H2.data(), n);
    CHECK(dec(a, toks, 0) == 0);
    const double dh = rel(row(a, n - 1, V), batched[n - 1]);
    printf("    flipping h of the last row changes its logits by %.3e (must be > 1e-3); earlier rows unchanged\n", dh);
    CHECK(dh > 1e-3);
    CHECK(rel(row(a, 0, V), batched[0]) < TOL);
    llama_free(a);
}

// ---------------------------------------------------------------------------------------------------------------------
// [4] common_speculative with the MTP head: greedy identity
// ---------------------------------------------------------------------------------------------------------------------
struct gen_result { std::vector<llama_token> toks; int n_drafted = 0, n_accepted = 0; double worst = 0; };

static gen_result greedy_plain(llama_model * model, const std::vector<llama_token> & prompt, int n_gen, std::vector<std::vector<float>> * logits) {
    const int V = TINY.vocab;
    llama_context * ctx = make_ctx(model, 256, 0);
    gen_result r;
    CHECK(dec(ctx, prompt, 0) == 0);
    auto lg = row(ctx, (int) prompt.size() - 1, V);
    int pos = (int) prompt.size();
    for (int i = 0; i < n_gen; ++i) {
        if (logits) logits->push_back(lg);
        const llama_token t = argmax(lg);
        r.toks.push_back(t);
        CHECK(dec(ctx, { t }, pos++) == 0);
        lg = row(ctx, 0, V);
    }
    llama_free(ctx);
    return r;
}

static gen_result greedy_spec(llama_model * model, llama_model * mtp, const std::vector<llama_token> & prompt, int n_gen,
        int n_draft, const std::vector<std::vector<float>> & ref_logits) {
    const int V = TINY.vocab;
    llama_context * ctx = make_ctx(model, 256, (uint32_t) n_draft);
    llama_context_params cp_dft = llama_context_default_params();
    cp_dft.n_ctx = 256; cp_dft.n_batch = 256; cp_dft.n_ubatch = 256;
    cp_dft.n_threads = g_nt; cp_dft.n_threads_batch = g_nt;
    llama_context * ctx_dft = llama_init_from_model(mtp, cp_dft);
    CHECK(ctx_dft);

    common_params_speculative sp;
    sp.types = { COMMON_SPECULATIVE_TYPE_MTP };
    sp.draft.n_max = n_draft;
    sp.draft.n_min = 0;
    sp.draft.p_min = 0.0f;
    sp.draft.ctx_tgt = ctx;
    sp.draft.ctx_dft = ctx_dft;

    auto * mem = llama_get_memory(ctx);
    common_speculative * spec = common_speculative_init(sp, 1);
    CHECK(spec);
    common_speculative_begin(spec, 0, prompt);

    gen_result r;
    llama_tokens cache(prompt.begin(), prompt.end());
    CHECK(dec(ctx, prompt, 0) == 0);
    llama_token id_last = argmax(row(ctx, (int) prompt.size() - 1, V));
    r.toks.push_back(id_last);
    while ((int) r.toks.size() < n_gen) {
        llama_tokens draft;
        {
            auto & dp = common_speculative_get_draft_params(spec, 0);
            dp.drafting = true;
            dp.n_max    = sp.draft.n_max;
            dp.pos0     = (llama_pos) cache.size();
            dp.id_last  = id_last;
            dp.prompt   = &cache;
            dp.result   = &draft;
            common_speculative_draft(spec);
        }
        CHECK((int) draft.size() <= n_draft);
        const int P = (int) cache.size();
        std::vector<llama_token> b = { id_last };
        b.insert(b.end(), draft.begin(), draft.end());
        CHECK(dec(ctx, b, P) == 0);
        // greedy verification
        int acc = 0;
        llama_token next = -1;
        for (int i = 0; i <= (int) draft.size(); ++i) {
            const auto lg = row(ctx, i, V);
            const int gpos = P + i - (int) prompt.size(); // index into the generated sequence of the token predicted here
            if (gpos + 1 < (int) ref_logits.size()) {
                r.worst = std::max(r.worst, rel(lg, ref_logits[gpos + 1]));
            }
            next = argmax(lg);
            if (i < (int) draft.size() && draft[i] == next) {
                acc++;
                continue;
            }
            break;
        }
        r.n_drafted  += (int) draft.size();
        r.n_accepted += acc;
        common_speculative_accept(spec, 0, (uint16_t) acc);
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
    common_speculative_free(spec);
    llama_free(ctx_dft);
    llama_free(ctx);
    return r;
}

static void test_spec_identity(llama_model * model, llama_model * mtp) {
    printf("[4] common_speculative --spec-type mtp: greedy output == plain greedy decode\n");
    const int n_gen = 120;
    for (uint32_t seed : { 31u, 32u }) {
        const auto prompt = random_tokens(17, TINY.vocab, seed);
        std::vector<std::vector<float>> ref_logits;
        const auto plain = greedy_plain(model, prompt, n_gen, &ref_logits);
        for (int nd : { 1, 3 }) {
            const auto s = greedy_spec(model, mtp, prompt, n_gen, nd, ref_logits);
            int first_diff = -1;
            for (int i = 0; i < n_gen; ++i) if (s.toks[i] != plain.toks[i]) { first_diff = i; break; }
            printf("    seed %u, draft max %d: %d tokens, %d drafted, %d accepted (random MTP weights), first difference %d, "
                   "worst verify-row rel diff %.3e\n", seed, nd, n_gen, s.n_drafted, s.n_accepted, first_diff, s.worst);
            CHECK(first_diff < 0);
            CHECK(s.worst < TOL);
        }
    }
}


// ---------------------------------------------------------------------------------------------------------------------
// [5] tensor parallelism: the NextN layer is excluded (R8); TP off keeps loading it ([1] above)
// ---------------------------------------------------------------------------------------------------------------------
#define CHECKM(cond, ...) do { if (!(cond)) { fprintf(stderr, "CHECK FAILED %s:%d: %s ", __FILE__, __LINE__, #cond); fprintf(stderr, " " __VA_ARGS__); fprintf(stderr, "\n"); exit(1); } } while (0)
static void test_tp_excludes_nextn(const std::string & path) {
    printf("[5] TP on: NextN tensors are not created; TP off still loads them\n");
    for (int rank = 0; rank < 2; ++rank) {
        llama_model_params mp = llama_model_default_params();
        mp.load_mode = LLAMA_LOAD_MODE_NONE;
        std::vector<std::string> splits;
        llama_model_loader  ml(nullptr, nullptr, nullptr, path, splits, nullptr, LLAMA_LOAD_MODE_NONE, false, false, true, nullptr, nullptr);
        std::unique_ptr<llama_model> model_ptr(llama_model_create(ml, mp));
        llama_model & model = *model_ptr;
        tp_shard_context         tc;
        tc.enabled = true; tc.rank = rank; tc.n_ranks = 2; tc.shares = {1, 1};
        ml.tp = &tc;
        model.load_hparams(ml);
        model.load_vocab(ml);
        model.load_stats(ml);
        CHECKM(model.hparams.n_layer_nextn == 1);
        CHECKM(model.load_tensors(ml));
        CHECKM(tc.n_main_layers == (int) TINY.n_layer, "n_main_layers = %d", tc.n_main_layers);
        const auto & nx = model.layers[TINY.n_layer];
        CHECKM(nx.nextn.eh_proj == nullptr && nx.nextn.enorm == nullptr && nx.nextn.hnorm == nullptr && nx.nextn.shared_head_norm == nullptr,
              "nextn.* must not be created under TP");
        CHECKM(nx.wq_b == nullptr && nx.wkv_b == nullptr && nx.wo == nullptr && nx.ffn_gate_exps == nullptr && nx.ffn_down_shexp == nullptr && nx.attn_norm == nullptr,
              "the NextN layer's attn/ffn tensors must not be created under TP");
        // the last trunk layers are still sharded as usual: DSA layer 3 (4 heads x 16 -> 2 heads each), MoE layer 4 (n_ff_exp 24 -> 12)
        const auto & dsa = model.layers[3];
        CHECKM(dsa.wq_b && dsa.wq_b->ne[1] == 2 * TINY.head_k, "layer 3 q_b is the rank's head slice");
        const auto & moe = model.layers[4];
        CHECKM(moe.ffn_gate_exps && moe.ffn_gate_exps->ne[1] == TINY.n_ff_exp / 2 && moe.ffn_down_exps->ne[0] == TINY.n_ff_exp / 2, "layer 4 experts are the rank's FF slice");
        CHECKM(ml.n_created == ml.n_tensors, "every GGUF tensor accounted for (%d of %d)", ml.n_created, ml.n_tensors);
    }
}

int main() {
    g_nt = std::max(1, std::min(8, (int) std::thread::hardware_concurrency()));
    llama_backend_init();
    const std::string p0 = write_tiny_gguf("glm-dsa-mtp-trunk.gguf", 0);
    const std::string p1 = write_tiny_gguf("glm-dsa-mtp-full.gguf", 1);
    const std::string p2 = write_tiny_gguf("glm-dsa-mtp-head.gguf", 2);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * trunk = llama_model_load_from_file(p0.c_str(), mp);
    llama_model * full  = llama_model_load_from_file(p1.c_str(), mp);
    llama_model * head  = llama_model_load_from_file(p2.c_str(), mp);
    CHECK(trunk && full && head);

    test_nextn_ignored(trunk, full);
    test_tp_excludes_nextn(p1);
    test_rollback(trunk);
    test_mtp_head(head);
    test_spec_identity(trunk, head);

    llama_model_free(trunk);
    llama_model_free(full);
    llama_model_free(head);
    llama_backend_free();
    printf("test-glm-dsa-mtp: PASS\n");
    return 0;
}
