// Tests for the glm-dsa architecture registration: arch enum, GGUF hparams, layer-type table.
#include "llama-arch.h"

#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)

struct gguf_ptr {
    gguf_context * ctx = gguf_init_empty();
    ~gguf_ptr() { gguf_free(ctx); }
};

static void set_u32(gguf_context * g, const char * key, uint32_t v) { gguf_set_val_u32(g, key, v); }

static void set_f32(gguf_context * g, const char * key, float v) { gguf_set_val_f32(g, key, v); }

// every key the converter writes; distinctive values (not the released-model numbers) so a silent
// fallback to a default cannot pass
static void set_required(gguf_context * g) {
    gguf_set_val_str(g, "general.architecture", "glm-dsa");
    set_u32(g, "glm-dsa.block_count",           45);
    set_u32(g, "glm-dsa.embedding_length",      4096);
    set_u32(g, "glm-dsa.attention.head_count",  64);
    set_u32(g, "glm-dsa.kda.head_dim",          128);
    set_u32(g, "glm-dsa.attention.index_topk",  2048);
    set_u32(g, "glm-dsa.mhc.hc_mult",           5);
    set_u32(g, "glm-dsa.mhc.sinkhorn_iters",    7);
    set_f32(g, "glm-dsa.mhc.eps",               1e-5f);
    set_u32(g, "glm-dsa.attention.indexer.head_count",  16);
    set_u32(g, "glm-dsa.attention.indexer.key_length",  64);
    set_u32(g, "glm-dsa.attention.indexer.pool_size",   8);
    set_u32(g, "glm-dsa.expert_count",          16);
    set_u32(g, "glm-dsa.expert_used_count",     4);
    set_u32(g, "glm-dsa.expert_shared_count",   2);
    set_f32(g, "glm-dsa.expert_weights_scale",  1.5f);
    set_u32(g, "glm-dsa.leading_dense_block_count", 2); // NOT 3: must not move DSA placement
    set_u32(g, "glm-dsa.attention.kv_lora_rank", 100);
    set_u32(g, "glm-dsa.attention.q_lora_rank",  200);
    set_u32(g, "glm-dsa.attention.key_length",   96);
    set_u32(g, "glm-dsa.attention.value_length", 80);
}

int main() {
    // arch enum and name
    CHECK(llm_arch_from_string("glm-dsa") == LLM_ARCH_GLM_DSA);
    CHECK(std::string(llm_arch_name(LLM_ARCH_GLM_DSA)) == "glm-dsa");

    // tensor names for the arch (spec tensor table)
    LLM_TN tn(LLM_ARCH_GLM_DSA);
    CHECK(tn(LLM_TENSOR_HC_ATTN_FN,     "weight", 3).str() == "blk.3.hc_attn_fn.weight");
    CHECK(tn(LLM_TENSOR_HC_FFN_BASE,    "weight", 3).str() == "blk.3.hc_ffn_base.weight");
    CHECK(tn(LLM_TENSOR_ATTN_Q_A,       "weight", 3).str() == "blk.3.attn_q_a.weight");
    CHECK(tn(LLM_TENSOR_ATTN_KV_A_MQA,  "weight", 3).str() == "blk.3.attn_kv_a_mqa.weight");
    CHECK(tn(LLM_TENSOR_SSM_G_A,        "weight", 0).str() == "blk.0.ssm_g_a.weight");
    CHECK(tn(LLM_TENSOR_FFN_GATE_INP,   "weight", 3).str() == "blk.3.ffn_gate_inp.weight");
    CHECK(tn(LLM_TENSOR_FFN_EXP_PROBS_B,"bias",   3).str() == "blk.3.exp_probs_b.bias");
    CHECK(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", 3).str() == "blk.3.indexer.attn_q_b.weight");
    CHECK(tn(LLM_TENSOR_INDEXER_PROJ,   "weight", 3).str() == "blk.3.indexer.proj.weight");
    CHECK(tn(LLM_TENSOR_INDEXER_KPOOL_APE, "weight", 3).str() == "blk.3.indexer.kpool_ape.weight");

    // label mapping (spec 3b)
    llm_glm_dsa_layer_type t;
    CHECK(llm_glm_dsa_layer_type_from_label("deepseek_sparse_attention", t) && t == GLM_DSA_LAYER_DSA);
    CHECK(llm_glm_dsa_layer_type_from_label("linear_attention",          t) && t == GLM_DSA_LAYER_KDA);
    CHECK(!llm_glm_dsa_layer_type_from_label("full_attention", t));

    // hparams from GGUF, layer types derived by the 4-stride rule
    {
        gguf_ptr g; set_required(g.ctx);
        llm_glm_dsa_hparams hp; std::string err;
        CHECK(llm_glm_dsa_hparams_from_gguf(g.ctx, hp, err));
        CHECK(hp.n_layer == 45 && hp.n_embd == 4096 && hp.n_head == 64);
        CHECK(hp.n_embd_head_kda == 128 && hp.index_topk == 2048);
        // exactly the supplied values, no spec fallback
        CHECK(hp.hc_mult == 5 && hp.hc_sinkhorn_iters == 7 && hp.hc_eps == 1e-5f);
        CHECK(hp.indexer_n_head == 16 && hp.indexer_head_dim == 64 && hp.indexer_pool_size == 8);
        CHECK(hp.n_expert == 16 && hp.n_expert_used == 4 && hp.n_expert_shared == 2);
        CHECK(hp.expert_weights_scale == 1.5f && hp.n_layer_dense_lead == 2);
        CHECK(hp.n_lora_kv == 100 && hp.n_lora_q == 200);
        CHECK(hp.n_embd_head_qk_nope == 96 && hp.n_embd_head_qk_rope == 0 && hp.n_embd_head_v == 80);
        CHECK(hp.layer_types.size() == 45);
        int n_dsa = 0, n_kda = 0;
        for (int i = 0; i < 45; ++i) {
            const bool want_dsa = i >= 3 && (i - 3) % 4 == 0; // 3,7,...,43
            CHECK((hp.layer_types[i] == GLM_DSA_LAYER_DSA) == want_dsa);
            (hp.layer_types[i] == GLM_DSA_LAYER_DSA ? n_dsa : n_kda)++;
        }
        CHECK(n_dsa == 11 && n_kda == 34);
        CHECK(hp.layer_types[43] == GLM_DSA_LAYER_DSA && hp.layer_types[44] == GLM_DSA_LAYER_KDA);
    }

    // explicit per-layer key list, with the released label
    {
        gguf_ptr g; set_required(g.ctx);
        std::vector<const char *> labels(45, "linear_attention");
        for (int i = 3; i < 45; i += 4) { labels[i] = "deepseek_sparse_attention"; }
        gguf_set_arr_str(g.ctx, "glm-dsa.attention.layer_types", labels.data(), labels.size());
        llm_glm_dsa_hparams hp; std::string err;
        CHECK(llm_glm_dsa_hparams_from_gguf(g.ctx, hp, err));
        int n_dsa = 0;
        for (int i = 0; i < 45; ++i) {
            const bool want_dsa = i >= 3 && (i - 3) % 4 == 0;
            CHECK((hp.layer_types[i] == GLM_DSA_LAYER_DSA) == want_dsa);
            n_dsa += hp.layer_types[i] == GLM_DSA_LAYER_DSA;
        }
        CHECK(n_dsa == 11);
    }

    // bad list: wrong length, unknown label
    {
        gguf_ptr g; set_required(g.ctx);
        std::vector<const char *> labels(44, "linear_attention");
        gguf_set_arr_str(g.ctx, "glm-dsa.attention.layer_types", labels.data(), labels.size());
        llm_glm_dsa_hparams hp; std::string err;
        CHECK(!llm_glm_dsa_hparams_from_gguf(g.ctx, hp, err));
        CHECK(err.find("layer_types") != std::string::npos);
    }
    {
        gguf_ptr g; set_required(g.ctx);
        std::vector<const char *> labels(45, "full_attention");
        gguf_set_arr_str(g.ctx, "glm-dsa.attention.layer_types", labels.data(), labels.size());
        llm_glm_dsa_hparams hp; std::string err;
        CHECK(!llm_glm_dsa_hparams_from_gguf(g.ctx, hp, err));
        CHECK(err.find("full_attention") != std::string::npos);
    }

    // each missing required key is reported by name
    const char * required[] = {
        "glm-dsa.block_count", "glm-dsa.embedding_length", "glm-dsa.attention.head_count",
        "glm-dsa.kda.head_dim", "glm-dsa.attention.index_topk",
        "glm-dsa.mhc.hc_mult", "glm-dsa.mhc.sinkhorn_iters", "glm-dsa.mhc.eps",
        "glm-dsa.attention.indexer.head_count", "glm-dsa.attention.indexer.key_length",
        "glm-dsa.attention.indexer.pool_size", "glm-dsa.expert_count", "glm-dsa.expert_used_count",
        "glm-dsa.expert_shared_count", "glm-dsa.expert_weights_scale", "glm-dsa.leading_dense_block_count",
        "glm-dsa.attention.kv_lora_rank", "glm-dsa.attention.q_lora_rank",
        "glm-dsa.attention.key_length", "glm-dsa.attention.value_length",
    };
    for (const char * key : required) {
        gguf_ptr g; set_required(g.ctx);
        gguf_remove_key(g.ctx, key);
        llm_glm_dsa_hparams hp; std::string err;
        CHECK(!llm_glm_dsa_hparams_from_gguf(g.ctx, hp, err));
        CHECK(err.find(key) != std::string::npos);
    }

    // wrong-typed key is an error, not an abort
    {
        gguf_ptr g; set_required(g.ctx);
        gguf_set_val_str(g.ctx, "glm-dsa.mhc.hc_mult", "4");
        llm_glm_dsa_hparams hp; std::string err;
        CHECK(!llm_glm_dsa_hparams_from_gguf(g.ctx, hp, err));
        CHECK(err.find("glm-dsa.mhc.hc_mult") != std::string::npos);
    }

    // stride fallback ignores leading_dense_block_count (set to 2 above) and is exactly idx % 4 == 3
    {
        gguf_ptr g; set_required(g.ctx);
        set_u32(g.ctx, "glm-dsa.leading_dense_block_count", 0);
        llm_glm_dsa_hparams hp; std::string err;
        CHECK(llm_glm_dsa_hparams_from_gguf(g.ctx, hp, err));
        for (int i = 0; i < 45; ++i) {
            CHECK((hp.layer_types[i] == GLM_DSA_LAYER_DSA) == (i % 4 == 3));
        }
    }

    // graph build is explicitly not implemented
    CHECK(std::string(llm_glm_dsa_graph_error()) == "glm-dsa graph not implemented (DSA attention and mHC: Tasks 4-5)");

    printf("test-glm-dsa-arch: OK\n");
    return 0;
}
