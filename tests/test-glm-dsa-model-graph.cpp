// GLM-5.3 full-model prefill graph (build_glm_model_graph / llm_build_glm_dsa), through the real context.
//
//  1. 45-layer node budget (always runs): synthetic hparams and tensor shapes of the released model, no weights. Builds the whole
//     graph in a no-alloc context, checks the layer types (DSA at 3,7,...,43, dense MLP only at 0-2), prints the node and
//     tensor counts for several n_tokens and asserts both fit glm_dsa_graph_max_nodes(n_tokens), the budget llama_context::graph_max_nodes uses.
//     Task 5c: the same budget is checked for the CACHED graphs the context really builds (n_tokens = n_ubatch <= 4096, n_kv up to
//     GLM_DSA_MAX_CTX; gather and expand attention paths).
//  2. tiny synthetic model through a real llama_context on the CPU (always runs): n_ctx / n_ubatch clamps (GLM_DSA_MAX_CTX,
//     n_ubatch * n_ctx <= GLM_DSA_MAX_WINDOW_ELEMS), a prefill produces finite logits, continuation and single-token decode work, and
//     the requests the cache cannot serve (batch longer than n_batch, position gap, two sequences) make decode() return an error
//     code - no abort, no exception - and leave the context usable. (Equivalence of decode / multi-ubatch with a single pass:
//     test-glm-dsa-decode.cpp.)
//  3. 4-layer HF fixture (needs GLM_DSA_TEST_GGUF, tests/glm-dsa/make_test_gguf.py; SKIP without): logits of the 16-token prompt
//     vs the HF `logits` fixture, hidden state vs the HF `final` fixture, argmax per position.
#include "llama.h"
#include "llama-arch.h"
#include "llama-model.h"
#include "llama-model-loader.h"
#include "models/models.h"

#include "ggml.h"
#include "ggml-impl.h" // ggml_can_fuse_subgraph / ggml_check_edges: the generic half of the Vulkan fusion predicate
#include "gguf.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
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

// ---------------------------------------------------------------------------------------------------------------------
// GGUF keys shared by the synthetic models
// ---------------------------------------------------------------------------------------------------------------------
struct dims {
    uint32_t n_layer, n_embd, n_head, kda_head, topk, idx_heads, idx_dim, pool, n_expert, n_used, n_shared, n_dense_lead,
             n_ff_exp, n_ff, d_conv, n_lora_kv, n_lora_q, head_k, head_v, vocab;
};

// the released GLM-5.3-Flash (official_config_text.json), 45 layers
static const dims REAL = { 45, 4096, 64, 128, 2048, 32, 128, 4, 288, 8, 1, 3, 2048, 12288, 4, 512, 1536, 256, 256, 154880 };
// small enough to run on the CPU in a second; layers 0-2 dense, 3 DSA (stride rule), 4 KDA + MoE
static const dims TINY = { 5, 64, 4, 16, 32, 2, 8, 4, 6, 2, 1, 3, 24, 48, 4, 12, 24, 16, 16, 32 };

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

// every tensor of the glm-dsa loader (load_tensors), in the loader's shapes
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
// Vulkan topk-moe fusion matcher (mirror of ggml-vulkan.cpp: topk_moe_sigmoid_norm_bias, its edges and ggml_vk_can_fuse_topk_moe, plus
// the trailing SCALE fusion). Counts the MoE routers of a graph that the Vulkan backend would fuse into TOPK_MOE_SIGMOID_NORM_BIAS.
// ---------------------------------------------------------------------------------------------------------------------
static int count_vk_fusable_routers(ggml_cgraph * gf, int * n_sigmoid_out = nullptr) {
    static const ggml_op ops[] = { GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
                                   GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE };
    const int n_ops = 11;
    const std::initializer_list<std::array<int, 3>> edges = { { 1, 0, 0 }, { 2, 0, 0 }, { 3, 0, 2 }, { 4, 0, 3 }, { 5, 0, 1 }, { 5, 1, 4 },
                                                              { 6, 0, 5 }, { 7, 0, 6 }, { 8, 0, 7 }, { 9, 0, 6 }, { 9, 1, 8 }, { 10, 0, 9 } };
    int n = 0, n_sig = 0;
    for (int i = 0; i < gf->n_nodes; ++i) {
        const ggml_tensor * nd = gf->nodes[i];
        if (nd->op == GGML_OP_UNARY && ggml_get_unary_op(nd) == GGML_UNARY_OP_SIGMOID && nd->src[0]->ne[0] == 288) {
            n_sig++;
        }
        if (i + n_ops > gf->n_nodes) continue;
        const int outs[2] = { i + 4, i + 10 };
        if (!ggml_can_fuse_subgraph(gf, i, n_ops, ops, outs, 2) || !ggml_check_edges(gf, i, edges)) continue;
        // ggml_vk_can_fuse_topk_moe
        const ggml_tensor * sig = gf->nodes[i], * add = gf->nodes[i + 2], * weights = gf->nodes[i + 10], * gr = gf->nodes[i + 5], * as = gf->nodes[i + 3];
        const ggml_tensor * bias = add->src[1];
        if (ggml_nrows(bias) != 1 || !ggml_is_contiguous(bias) || bias->type != GGML_TYPE_F32) continue;
        if (gr->src[0]->op != GGML_OP_RESHAPE || as->src[0] != add) continue;
        if (!ggml_is_contiguous(sig->src[0]) || !ggml_is_contiguous(weights) || sig->ne[0] > 512) continue;
        if (gf->nodes[i + 4]->nb[1] / ggml_type_size(gf->nodes[i + 4]->type) != (size_t) sig->ne[0]) continue; // ids row stride == n_experts
        // the trailing scale: DIV, RESHAPE, SCALE with the scale as the only output
        if (i + 11 < gf->n_nodes) {
            const ggml_op sops[] = { GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE };
            const int souts[1] = { i + 11 };
            if (!ggml_can_fuse_subgraph(gf, i + 9, 3, sops, souts, 1)) continue; // without it the fusion still applies, but this graph has one
        }
        n++;
    }
    if (n_sigmoid_out) *n_sigmoid_out = n_sig;
    return n;
}


// ---------------------------------------------------------------------------------------------------------------------
// Task 14 census: per-op dispatch counts of one decode token (T = 1, cached, n_kv given) by layer-section type. A graph section is
// delimited by the MHC_PRE nodes (2 per layer: attention half, FFN half); the section kind comes from the layer index (DSA at i % 4 == 3,
// dense FFN for i < 3). View-only ops (RESHAPE/VIEW/PERMUTE/TRANSPOSE/NONE) are not dispatches. GLM_CENSUS=1 prints the table, and with
// GLM_CENSUS=2 also the op sequence (with output shapes) of one section of each kind.
// ---------------------------------------------------------------------------------------------------------------------
static int g_census_level = 0;
static bool g_census_arm = false;
static bool census_is_view(const ggml_tensor * t) {
    return t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
}
static std::string census_name(const ggml_tensor * t) {
    std::string n = ggml_op_name(t->op);
    if (t->op == GGML_OP_UNARY) n = std::string("UNARY.") + ggml_unary_op_name(ggml_get_unary_op(t));
    if (t->op == GGML_OP_GLU)   n = std::string("GLU.") + ggml_glu_op_name(ggml_get_glu_op(t));
    return n;
}
static void census_print(ggml_cgraph * gf, int level) {
    // sections: [begin, end) node ranges starting at each MHC_PRE
    std::vector<int> starts;
    for (int i = 0; i < gf->n_nodes; ++i) if (gf->nodes[i]->op == GGML_OP_MHC_PRE) starts.push_back(i);
    CHECK(starts.size() == 90);
    const int tail_begin = starts.back();
    (void) tail_begin;
    std::map<std::string, std::map<std::string, int>> tab; // kind -> op -> count
    std::map<std::string, int> nsec;
    std::map<std::string, std::vector<std::string>> seq;
    int total = 0;
    for (size_t s = 0; s < starts.size(); ++s) {
        const int il = (int) s / 2;
        const bool attn = s % 2 == 0;
        const std::string kind = attn ? (il % 4 == 3 ? "DSA attn" : "KDA attn") : (il < 3 ? "dense FFN" : "MoE FFN");
        const int b = starts[s], e = s + 1 < starts.size() ? starts[s + 1] : gf->n_nodes;
        nsec[kind]++;
        for (int i = b; i < e; ++i) {
            const ggml_tensor * t = gf->nodes[i];
            if (census_is_view(t)) continue;
            const std::string k2 = s + 1 == starts.size() && i - b > 40 && 0 ? "tail" : kind;
            tab[k2][census_name(t)]++;
            total++;
            if (level > 1 && nsec[kind] == (kind == "dense FFN" ? 1 : 5)) {
                char buf[160];
                snprintf(buf, sizeof(buf), "%-16s [%lld,%lld,%lld,%lld]", census_name(t).c_str(), (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]);
                seq[kind].push_back(buf);
            }
        }
    }
    printf("CENSUS decode T=1: %d graph nodes, %d non-view (dispatch candidates, before Vulkan fusion)\n", gf->n_nodes, total);
    int grand = 0;
    for (auto & [kind, ops] : tab) {
        int n = 0; for (auto & [o, c] : ops) n += c;
        printf("CENSUS %-10s x%2d sections: %4d ops/section-sum, %6.1f per section\n", kind.c_str(), nsec[kind], n, (double) n / nsec[kind]);
        for (auto & [o, c] : ops) printf("CENSUS   %-22s %5d  (%.2f per section)\n", o.c_str(), c, (double) c / nsec[kind]);
        grand += n;
    }
    printf("CENSUS sections sum %d; remainder (embd, hc_head, out norm, head, all-gather etc.) %d\n", grand, total - grand);
    if (level > 1) for (auto & [kind, v] : seq) { printf("CENSUS SEQ %s\n", kind.c_str()); for (auto & l : v) printf("CENSUS SEQ   %s\n", l.c_str()); }
}

// ---------------------------------------------------------------------------------------------------------------------
// 1. 45-layer node budget
// ---------------------------------------------------------------------------------------------------------------------
static void test_node_budget() {
    printf("[1] 45-layer graph node budget (synthetic hparams, no weights)\n");
    if (const char * c = getenv("GLM_CENSUS")) g_census_level = atoi(c);
    llama_model_params mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    std::unique_ptr<llama_model> model_ptr;
    {
        gguf_context * g = make_kv(REAL);
        const std::string path = "/tmp/glm-dsa-real-kv.gguf";
        CHECK(gguf_write_to_file(g, path.c_str(), true));
        gguf_free(g);
        std::vector<std::string> splits;
        llama_model_loader ml(nullptr, nullptr, nullptr, path, splits, nullptr, LLAMA_LOAD_MODE_NONE, false, true, false, nullptr, nullptr);
        model_ptr.reset(llama_model_create(ml, mp));
        model_ptr->load_hparams(ml);
        remove(path.c_str());
    }
    llama_model & model = *model_ptr;
    const auto & hp = model.hparams;
    CHECK(hp.n_layer() == 45);
    int n_dsa = 0;
    for (uint32_t il = 0; il < 45; ++il) {
        const bool dsa = il % 4 == 3;
        CHECK(hp.dsa_layer_arr[il] == dsa && hp.recurrent_layer_arr[il] == !dsa);
        n_dsa += dsa;
    }
    CHECK(n_dsa == 11 && hp.dsa_layer_arr[3] && hp.dsa_layer_arr[43] && !hp.dsa_layer_arr[44]);
    CHECK(hp.n_layer_dense_lead == 3);

    // tensors with the real shapes, never allocated
    ggml_init_params wp = { 64u * 1024 * 1024, nullptr, true };
    ggml_context * wctx = ggml_init(wp);
    std::map<std::string, ggml_tensor *> by_name;
    for (const auto & s : tensor_specs(REAL)) {
        ggml_tensor * t = ggml_new_tensor(wctx, GGML_TYPE_F32, (int) s.ne.size(), s.ne.data());
        ggml_set_name(t, s.name.c_str());
        by_name[s.name] = t;
    }
    const LLM_TN tn(LLM_ARCH_GLM_DSA);
    auto W = [&](const std::string & n) { auto it = by_name.find(n); return it == by_name.end() ? nullptr : it->second; };
    model.tok_embd    = W(tn(LLM_TENSOR_TOKEN_EMBD, "weight"));
    model.output_norm = W(tn(LLM_TENSOR_OUTPUT_NORM, "weight"));
    model.output      = W(tn(LLM_TENSOR_OUTPUT, "weight"));
    model.layers.resize(45);
    for (int i = 0; i < 45; ++i) {
        auto & L = model.layers[i];
        L.attn_norm = W(tn(LLM_TENSOR_ATTN_NORM, "weight", i));
        L.ffn_norm  = W(tn(LLM_TENSOR_FFN_NORM, "weight", i));
        L.hc_attn_fn = W(tn(LLM_TENSOR_HC_ATTN_FN, i)); L.hc_attn_base = W(tn(LLM_TENSOR_HC_ATTN_BASE, i)); L.hc_attn_scale = W(tn(LLM_TENSOR_HC_ATTN_SCALE, i));
        L.hc_ffn_fn  = W(tn(LLM_TENSOR_HC_FFN_FN, i));  L.hc_ffn_base  = W(tn(LLM_TENSOR_HC_FFN_BASE, i));  L.hc_ffn_scale  = W(tn(LLM_TENSOR_HC_FFN_SCALE, i));
        L.wq_a = W(tn(LLM_TENSOR_ATTN_Q_A, "weight", i)); L.attn_q_a_norm = W(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", i));
        L.wq_b = W(tn(LLM_TENSOR_ATTN_Q_B, "weight", i)); L.wkv_a_mqa = W(tn(LLM_TENSOR_ATTN_KV_A_MQA, "weight", i));
        L.attn_kv_a_norm = W(tn(LLM_TENSOR_ATTN_KV_A_NORM, "weight", i)); L.wkv_b = W(tn(LLM_TENSOR_ATTN_KV_B, "weight", i));
        L.indexer_attn_q_b = W(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i)); L.indexer_attn_k = W(tn(LLM_TENSOR_INDEXER_ATTN_K, "weight", i));
        L.indexer_k_norm = W(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", i)); L.indexer_k_norm_b = W(tn(LLM_TENSOR_INDEXER_K_NORM, "bias", i));
        L.indexer_proj = W(tn(LLM_TENSOR_INDEXER_PROJ, "weight", i));
        L.indexer_kpool_ape = W(tn(LLM_TENSOR_INDEXER_KPOOL_APE, i)); L.indexer_kpool_gate = W(tn(LLM_TENSOR_INDEXER_KPOOL_GATE, i));
        L.ssm_q_conv = W(tn(LLM_TENSOR_SSM_CONV1D_Q, "weight", i)); L.ssm_k_conv = W(tn(LLM_TENSOR_SSM_CONV1D_K, "weight", i));
        L.ssm_v_conv = W(tn(LLM_TENSOR_SSM_CONV1D_V, "weight", i));
        L.wq = W(tn(LLM_TENSOR_ATTN_Q, "weight", i)); L.wk = W(tn(LLM_TENSOR_ATTN_K, "weight", i)); L.wv = W(tn(LLM_TENSOR_ATTN_V, "weight", i));
        L.ssm_f_a = W(tn(LLM_TENSOR_SSM_F_A, "weight", i)); L.ssm_f_b = W(tn(LLM_TENSOR_SSM_F_B, "weight", i));
        L.ssm_beta = W(tn(LLM_TENSOR_SSM_BETA, "weight", i)); L.ssm_a = W(tn(LLM_TENSOR_SSM_A, i)); L.ssm_dt_b = W(tn(LLM_TENSOR_SSM_DT, "bias", i));
        L.ssm_g_a = W(tn(LLM_TENSOR_SSM_G_A, "weight", i)); L.ssm_g_b = W(tn(LLM_TENSOR_SSM_G_B, "weight", i));
        L.ssm_o_norm = W(tn(LLM_TENSOR_SSM_NORM, "weight", i));
        L.wo = W(tn(LLM_TENSOR_ATTN_OUT, "weight", i));
        L.ffn_gate = W(tn(LLM_TENSOR_FFN_GATE, "weight", i)); L.ffn_down = W(tn(LLM_TENSOR_FFN_DOWN, "weight", i)); L.ffn_up = W(tn(LLM_TENSOR_FFN_UP, "weight", i));
        L.ffn_gate_inp = W(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i)); L.ffn_exp_probs_b = W(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias", i));
        L.ffn_gate_exps = W(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i)); L.ffn_down_exps = W(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i));
        L.ffn_up_exps = W(tn(LLM_TENSOR_FFN_UP_EXPS, "weight", i));
        L.ffn_gate_shexp = W(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i)); L.ffn_down_shexp = W(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i));
        L.ffn_up_shexp = W(tn(LLM_TENSOR_FFN_UP_SHEXP, "weight", i));
        // dense MLP exactly for layers 0-2, MoE after; KDA tensors exactly on non-DSA layers
        CHECK((L.ffn_gate != nullptr) == (i < 3) && (L.ffn_gate_inp != nullptr) == (i >= 3));
        CHECK((L.wq_a != nullptr) == (i % 4 == 3) && (L.ssm_a != nullptr) == (i % 4 != 3));
    }

    // node / tensor counts for a forward of T tokens with one output row. The KDA chunk loop is unrolled per 64-token chunk,
    // so the count grows with T: measure a few T and the worst case the context reserves (GLM_DSA_MAX_PREFILL_TOKENS)
    int g_n_fusable = 0, g_n_sigmoid = 0;
    int64_t g_n_cont = 0, g_n_cpy = 0;
    auto count = [&](int64_t T, int64_t & n_nodes, int64_t & n_tensors, int64_t n_kv = 0, bool pool_keys = false) {
        ggml_init_params gp = { 2048u * 1024 * 1024, nullptr, true };
        ggml_context * ctx0 = ggml_init(gp);
        CHECK(ctx0);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 1 << 18, false);
        ggml_tensor * inp = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, REAL.n_embd, T);
        ggml_tensor * out_ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
        const glm_graph_ctx gc{ model, ctx0, gf };
        // cached form: the layer's K/V cache tensors and set_rows stores as llm_build_glm_dsa wires them (no allocation here)
        glm_dsa_cache_fn cache_fn;
        ggml_tensor * k_idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, T);
        ggml_tensor * qpos   = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, T);
        if (n_kv > 0) {
            cache_fn = [&](int, glm_dsa_cache & c) {
                auto store = [&, n_kv](int64_t rows) {
                    ggml_tensor * cache = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, rows, n_kv, 1);
                    return [&ctx0, gf, cache, k_idxs, n_kv](ggml_tensor * cur) {
                        ggml_tensor * w = ggml_set_rows(ctx0, cache, ggml_reshape_2d(ctx0, cur, cur->ne[0], cur->ne[1]), k_idxs);
                        ggml_build_forward_expand(gf, w);
                        return ggml_view_2d(ctx0, w, cur->ne[0], n_kv, w->nb[1], 0);
                    };
                };
                c.store_ckv  = store(REAL.n_lora_kv);
                c.store_pack = store((pool_keys ? 3 : 2) * REAL.idx_dim + 1);
                c.pool_keys = pool_keys;
                c.qpos = qpos;
                c.n_kv = n_kv;
            };
        }
        ggml_tensor * logits = build_glm_model_graph(gc, inp, out_ids, nullptr, nullptr, cache_fn);
        ggml_build_forward_expand(gf, logits);
        CHECK(logits->ne[0] == REAL.vocab && logits->ne[1] == 1);
        n_tensors = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx0); t; t = ggml_get_next_tensor(ctx0, t)) n_tensors++;
        n_nodes = ggml_graph_n_nodes(gf);
        g_n_fusable = count_vk_fusable_routers(gf, &g_n_sigmoid);
        if (g_census_level > 0 && g_census_arm) { census_print(gf, g_census_level); }
        g_n_cont = g_n_cpy = 0;
        for (int i = 0; i < gf->n_nodes; ++i) { g_n_cont += gf->nodes[i]->op == GGML_OP_CONT; g_n_cpy += gf->nodes[i]->op == GGML_OP_CPY; }
        ggml_free(ctx0);
    };
    int64_t worst = 0;
    for (int64_t T : std::vector<int64_t>{ 1, 16, 64, 65, 512, 2048, GLM_DSA_MAX_PREFILL_TOKENS }) {
        int64_t n_nodes, n_tensors;
        count(T, n_nodes, n_tensors);
        const int64_t budget = glm_dsa_graph_max_nodes((uint32_t) T);
        printf("    T = %5lld: n_nodes = %6lld, tensors in the graph context = %6lld, glm_dsa_graph_max_nodes = %6lld (x%.2f)\n",
            (long long) T, (long long) n_nodes, (long long) n_tensors, (long long) budget, (double) budget / std::max(n_nodes, n_tensors));
        CHECK(n_nodes < budget);
        CHECK(n_tensors < budget); // llm_graph_result sizes its metadata buffer by tensor_overhead * max_nodes
        CHECK((double) budget >= 1.1 * std::max(n_nodes, n_tensors));
        worst = std::max(worst, std::max(n_nodes, n_tensors));
    }
    printf("    worst case (T = %d): %lld\n", (int) GLM_DSA_MAX_PREFILL_TOKENS, (long long) worst);

    // cached graphs: T = n_ubatch (what graph_reserve passes to graph_max_nodes) and n_kv = n_ctx. The server default (512, 32768), the
    // single-token decode in both attention paths, and the largest window that satisfies n_ubatch * n_ctx <= GLM_DSA_MAX_WINDOW_ELEMS
    struct cc { int64_t T, n_kv; int mode; const char * what; };
    for (const cc & c : { cc{ 1, 32768, 0, "decode, auto (gather)" }, cc{ 1, 32768, 2, "decode, expand" }, cc{ 512, 32768, 0, "server default ubatch" },
                          cc{ 512, 32768, 1, "gather forced" }, cc{ 4096, 4096, 0, "largest window" } }) {
        glm_dsa_set_attn_mode(c.mode);
        int64_t n_nodes, n_tensors;
        count(c.T, n_nodes, n_tensors, c.n_kv);
        const int64_t budget = glm_dsa_graph_max_nodes((uint32_t) c.T);
        printf("    cached T = %5lld, n_kv = %5lld (%-22s): n_nodes = %6lld, tensors = %6lld, budget = %6lld (x%.2f)\n", (long long) c.T,
            (long long) c.n_kv, c.what, (long long) n_nodes, (long long) n_tensors, (long long) budget, (double) budget / std::max(n_nodes, n_tensors));
        CHECK(n_nodes < budget && n_tensors < budget);
        CHECK((double) budget >= 1.1 * std::max(n_nodes, n_tensors));
        CHECK((uint64_t) c.T * c.n_kv <= GLM_DSA_MAX_WINDOW_ELEMS);
    }
    glm_dsa_set_attn_mode(0);
    if (g_census_level > 0) {
        // census of one decode token: GLM_CENSUS_NKV cells (default 512: the dense-mask path, the short-context profile) and 32768 (gather)
        for (int64_t nkv : { (int64_t) (getenv("GLM_CENSUS_NKV") ? atoll(getenv("GLM_CENSUS_NKV")) : 512), (int64_t) 32768 }) {
            printf("CENSUS n_kv = %lld\n", (long long) nkv);
            int64_t a, b;
            g_census_arm = true;
            count(1, a, b, nkv, glm_dsa_pool_cache_enabled());
            g_census_arm = false;
        }
    }

    // decode node counts, recompute vs cached pool keys (graph optimisation helper: the "before / after" of the pool-key cache)
    for (int mode : { 0, 2 }) {
        glm_dsa_set_attn_mode(mode);
        int64_t n0, t0, n1, t1;
        count(1, n0, t0, 32768, false);
        count(1, n1, t1, 32768, true);
        printf("    T = 1 decode, n_kv = 32768, attn mode %d: pool keys recomputed %lld nodes, cached %lld nodes (%+lld)\n", mode, (long long) n0,
            (long long) n1, (long long) (n1 - n0));
        CHECK(n1 < glm_dsa_graph_max_nodes(1) && t1 < glm_dsa_graph_max_nodes(1));
    }
    glm_dsa_set_attn_mode(0);

    // MoE router: the Vulkan topk-moe fusion (one kernel per layer instead of 11 nodes) needs the op sequence of build_moe_ffn
    for (int fusion : { 0, 1 }) {
        glm_set_router_fusion(fusion);
        for (int64_t T : std::vector<int64_t>{ 1, 16 }) {
            int64_t n_nodes, n_tensors;
            count(T, n_nodes, n_tensors);
            printf("    router %-7s T = %2lld: n_nodes = %lld, MoE routers matching TOPK_MOE_SIGMOID_NORM_BIAS (+scale) = %d of %d sigmoid-gated MoE layers\n",
                fusion ? "fusable" : "old", (long long) T, (long long) n_nodes, g_n_fusable, g_n_sigmoid);
            CHECK(g_n_sigmoid == 42);                          // layers 3..44
            CHECK(g_n_fusable == (fusion ? 42 : 0));
        }
    }
    glm_set_router_fusion(-1);

    // decode (T = 1) CONT / CPY census of the whole 45-layer graph: 34 KDA layers dominate it. Before / after the KDA CONT elision
    // (the other levers stay at their defaults, so the delta is exactly the elision)
    {
        int64_t cont[2] = {}, nodes[2] = {};
        glm_set_kda_fused(0); // the census below is of the unfused recurrence (the fused op has no CONTs at all)
        for (int elide : { 0, 1 }) {
            glm_set_kda_elide_cont(elide);
            int64_t n_nodes, n_tensors;
            count(1, n_nodes, n_tensors);
            printf("    T = 1 (uncached),             KDA cont elision %d: n_nodes = %lld, CONT = %lld, CPY = %lld\n", elide, (long long) n_nodes, (long long) g_n_cont, (long long) g_n_cpy);
            nodes[elide] = n_nodes; cont[elide] = g_n_cont;
            count(1, n_nodes, n_tensors, 32768, glm_dsa_pool_cache_enabled());
            printf("    T = 1 (cached decode, n_kv 32768), KDA cont elision %d: n_nodes = %lld, CONT = %lld, CPY = %lld\n", elide, (long long) n_nodes, (long long) g_n_cont, (long long) g_n_cpy);
        }
        glm_set_kda_elide_cont(-1);
        glm_set_kda_fused(-1);
        // fused KDA step: ~16 nodes (3 CONT) per layer collapse into one GGML_OP_KDA_STEP + 2 views
        {
            int64_t n_nodes, n_tensors;
            glm_set_kda_fused(1);
            count(1, n_nodes, n_tensors);
            printf("    T = 1 (uncached),             fused KDA step: n_nodes = %lld (vs %lld), CONT = %lld (vs %lld)\n", (long long) n_nodes, (long long) nodes[1],
                   (long long) g_n_cont, (long long) cont[1]);
            CHECK(nodes[1] - n_nodes >= 10 * 34 && g_n_cont < cont[1]);
            glm_set_kda_fused(-1);
        }
        // per KDA layer: 4 CONT copies go (gk_t, v_diff_t, k_beta_t, the final o); the 3 transposes feeding the first three are replaced by one reshape each
        CHECK(cont[0] - cont[1] == 4 * 34 && nodes[0] - nodes[1] == 3 * 34);
    }

    ggml_free(wctx);
}

// ---------------------------------------------------------------------------------------------------------------------
// helpers for the context tests
// ---------------------------------------------------------------------------------------------------------------------
struct batch_in {
    std::vector<llama_token> tok;
    std::vector<llama_pos>   pos;
    std::vector<int32_t>          n_seq;
    std::vector<llama_seq_id> seq;
    std::vector<llama_seq_id *> seq_ptr;
    std::vector<int8_t>           logits;
    llama_batch b;

    // n tokens (ids from `first`), positions p0.., sequence `s`, logits for all
    batch_in(int n, int first, int p0, llama_seq_id s = 0) {
        tok.resize(n); pos.resize(n); n_seq.assign(n, 1); seq.assign(n, s); seq_ptr.resize(n); logits.assign(n, 1);
        for (int i = 0; i < n; ++i) { tok[i] = first + i; pos[i] = p0 + i; seq_ptr[i] = &seq[i]; }
        b = { n, tok.data(), nullptr, pos.data(), n_seq.data(), seq_ptr.data(), logits.data() };
    }
};

static llama_context * make_ctx(llama_model * model, uint32_t n_ctx, uint32_t n_batch, uint32_t n_ubatch, bool embeddings, int nt) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = n_batch; cp.n_ubatch = n_ubatch; cp.n_seq_max = 1;
    cp.n_threads = nt; cp.n_threads_batch = nt; cp.embeddings = embeddings;
    return llama_init_from_model(model, cp);
}

static bool all_finite(const float * p, size_t n) {
    for (size_t i = 0; i < n; ++i) if (!std::isfinite(p[i])) return false;
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. tiny model through a real context
// ---------------------------------------------------------------------------------------------------------------------
static void test_tiny_context(int nt) {
    printf("[2] tiny synthetic model: context clamps, prefill, continuation, unsupported requests\n");
    const std::string path = write_tiny_gguf("glm-dsa-tiny.gguf");
    llama_model_params mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    CHECK(model);
    const int V = TINY.vocab;

    // n_ctx above GLM_DSA_MAX_CTX is clamped; n_ubatch is clamped so that n_ubatch * n_ctx stays within GLM_DSA_MAX_WINDOW_ELEMS
    llama_context * ctx = make_ctx(model, 65536, 8192, 8192, false, nt);
    CHECK(ctx);
    printf("    requested n_ctx 65536 / n_batch 8192 / n_ubatch 8192 -> %u / %u / %u\n", llama_n_ctx(ctx), llama_n_batch(ctx), llama_n_ubatch(ctx));
    CHECK(llama_n_ctx(ctx) == GLM_DSA_MAX_CTX);
    CHECK(llama_n_batch(ctx) == 8192);
    CHECK(llama_n_ubatch(ctx) == GLM_DSA_MAX_WINDOW_ELEMS / GLM_DSA_MAX_CTX);
    llama_free(ctx);

    ctx = make_ctx(model, 4096, 4096, 4096, false, nt);
    CHECK(ctx);
    CHECK(llama_n_ctx(ctx) == 4096 && llama_n_ubatch(ctx) == 4096); // 4096 x 4096 is exactly the window
    {
        // a normal prefill from an empty state works and gives finite logits for every position
        batch_in b(16, 1, 0);
        CHECK(llama_decode(ctx, b.b) == 0);
        for (int i = 0; i < 16; ++i) CHECK(all_finite(llama_get_logits_ith(ctx, i), V));
        // continuation (multi-turn) and single-token decode work now: the DSA cache carries the earlier tokens
        batch_in more(6, 17, 16);
        CHECK(llama_decode(ctx, more.b) == 0);
        batch_in one(1, 5, 22);
        CHECK(llama_decode(ctx, one.b) == 0);
        CHECK(all_finite(llama_get_logits_ith(ctx, 0), V));
        printf("    prefill 16, continuation of 6, single-token decode: decode() = 0 each\n");
    }
    {
        // errors, not aborts: a batch longer than n_batch, a gap in the positions
        const int n = 4097;
        batch_in big(n, 0, 0);
        CHECK(llama_decode(ctx, big.b) == -1);
        batch_in gap(1, 5, 40);
        CHECK(llama_decode(ctx, gap.b) == -1);
        printf("    batch of %d tokens > n_batch, position gap: decode() = -1 each\n", n);
    }
    llama_memory_clear(llama_get_memory(ctx), true);
    {
        // the context is still usable after the errors
        batch_in b(16, 1, 0);
        CHECK(llama_decode(ctx, b.b) == 0);
        CHECK(all_finite(llama_get_logits_ith(ctx, 15), V));
    }
    llama_free(ctx);

    // a prompt longer than n_ubatch is split into ubatches now
    ctx = make_ctx(model, 256, 32, 8, false, nt);
    CHECK(ctx);
    CHECK(llama_n_ubatch(ctx) == 8);
    {
        batch_in b(16, 1, 0);
        CHECK(llama_decode(ctx, b.b) == 0);
        for (int i = 0; i < 16; ++i) CHECK(all_finite(llama_get_logits_ith(ctx, i), V));
    }
    llama_free(ctx);

    llama_model_free(model);
    remove(path.c_str());
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. 4-layer HF fixture
// ---------------------------------------------------------------------------------------------------------------------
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

// Tolerances, relative to max|ref|. Measured (CPU, F32 weights and compute, seed-0 fixture): hidden 3.9e-6, logits 4.2e-6, i.e. the
// 4-layer chain floor of test-glm-dsa-mhc (2-4e-6) plus one matmul. Budget = ~5x the measured floor; the position-shifted control
// below is at 1.4, five orders of magnitude away, and the smallest HF top1-top2 margin (5e-3) is 3 orders above the error.
static const double TOL_HIDDEN = 2e-5;
static const double TOL_LOGITS = 2e-5;

static void test_fixture(const char * gguf_path, int nt) {
    printf("[3] 4-layer HF fixture through the context (%s)\n", gguf_path);
    const char * fix_dir = getenv("GLM_DSA_FIXTURES");
    const std::string dir = fix_dir ? fix_dir : GLM_DSA_FIXTURE_DIR;
    const auto lay = read_f32_safetensors(dir + "/layers4.safetensors");
    const auto lg  = read_f32_safetensors(dir + "/logits4.safetensors");
    const int T = 16, E = 4096, V = 154880;
    CHECK(lay.at("final").size() == (size_t) T * E && lg.at("logits").size() == (size_t) T * V);
    const auto & final_ref  = lay.at("final");
    const auto & logits_ref = lg.at("logits");

    llama_model_params mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_MMAP; mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(gguf_path, mp);
    CHECK(model);
    CHECK((int) llama_model_n_embd(model) == E);

    // logits for all 16 positions (token ids 1..16, the fixture prompt)
    std::vector<float> logits((size_t) T * V);
    {
        llama_context * ctx = make_ctx(model, 64, 64, 64, false, nt);
        CHECK(ctx);
        batch_in b(T, 1, 0);
        CHECK(llama_decode(ctx, b.b) == 0);
        for (int i = 0; i < T; ++i) memcpy(&logits[(size_t) i * V], llama_get_logits_ith(ctx, i), V * sizeof(float));
        llama_free(ctx);
    }
    // hidden state (output_norm result = the HF `final`): the embeddings output of the same graph
    std::vector<float> hidden((size_t) T * E);
    {
        llama_context * ctx = make_ctx(model, 64, 64, 64, true, nt);
        CHECK(ctx);
        batch_in b(T, 1, 0);
        CHECK(llama_decode(ctx, b.b) == 0);
        const float * e = llama_get_embeddings(ctx);
        CHECK(e);
        memcpy(hidden.data(), e, hidden.size() * sizeof(float));
        llama_free(ctx);
    }

    auto max_abs = [](const std::vector<float> & a) { double m = 0; for (float x : a) m = std::max(m, (double) std::fabs(x)); return m; };
    auto max_diff = [](const std::vector<float> & a, const std::vector<float> & b) { double m = 0; for (size_t i = 0; i < a.size(); ++i) m = std::max(m, (double) std::fabs(a[i] - b[i])); return m; };
    const double h_rel = max_diff(hidden, final_ref) / max_abs(final_ref);
    const double l_rel = max_diff(logits, logits_ref) / max_abs(logits_ref);
    printf("    hidden vs HF final : scale %.4g, max rel diff %.3e (tol %.0e)\n", max_abs(final_ref), h_rel, TOL_HIDDEN);
    printf("    logits vs HF logits: scale %.4g, max rel diff %.3e (tol %.0e)\n", max_abs(logits_ref), l_rel, TOL_LOGITS);
    // a wrong reference must NOT pass: the logits of another position
    {
        std::vector<float> shifted(logits_ref.size());
        for (int i = 0; i < T; ++i) memcpy(&shifted[(size_t) i * V], &logits_ref[(size_t) ((i + 1) % T) * V], V * sizeof(float));
        const double wrong = max_diff(logits, shifted) / max_abs(logits_ref);
        printf("    (control) logits vs position-shifted HF logits: rel diff %.3e\n", wrong);
        CHECK(wrong > 100 * TOL_LOGITS);
    }
    CHECK(h_rel < TOL_HIDDEN);
    CHECK(l_rel < TOL_LOGITS);

    int n_same = 0;
    double min_margin = 1e30;
    for (int i = 0; i < T; ++i) {
        auto argmax = [&](const float * p) { return (int) (std::max_element(p, p + V) - p); };
        const int a = argmax(&logits[(size_t) i * V]), r = argmax(&logits_ref[(size_t) i * V]);
        n_same += a == r;
        std::vector<float> row(&logits_ref[(size_t) i * V], &logits_ref[(size_t) i * V] + V);
        std::partial_sort(row.begin(), row.begin() + 2, row.end(), std::greater<float>());
        min_margin = std::min(min_margin, (double) (row[0] - row[1]));
    }
    printf("    argmax equal at %d / %d positions (smallest HF top1-top2 margin %.3e)\n", n_same, T, min_margin);
    CHECK(n_same == T);

    llama_model_free(model);
}

int main() {
    const int nt = std::max(1, (int) std::min(8u, std::thread::hardware_concurrency()));
    llama_backend_init();

    test_node_budget();
    test_tiny_context(nt);

    const char * gguf_path = getenv("GLM_DSA_TEST_GGUF");
    if (!gguf_path || !*gguf_path) {
        printf("test-glm-dsa-model-graph: [1][2] PASS; [3] SKIP (GLM_DSA_TEST_GGUF not set; build it with tests/glm-dsa/make_test_gguf.py)\n");
        llama_backend_free();
        return 0;
    }
    test_fixture(gguf_path, nt);

    llama_backend_free();
    printf("test-glm-dsa-model-graph: PASS\n");
    return 0;
}
