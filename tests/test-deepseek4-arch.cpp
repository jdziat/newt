// Tests for the deepseek4 (DeepSeek V4 Flash) architecture registration: arch enum, KV keys, tensor names.
// The name list is shared with tests/deepseek4/test_constants.py through tests/deepseek4/gguf_names.txt.
#include "llama-arch.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)

struct tensor_case { llm_tensor id; const char * tmpl; };
struct kv_case     { llm_kv id;     const char * key;  };

static const tensor_case TENSORS[] = {
    { LLM_TENSOR_TOKEN_EMBD,            "token_embd" },
    { LLM_TENSOR_OUTPUT_NORM,           "output_norm" },
    { LLM_TENSOR_OUTPUT,                "output" },
    { LLM_TENSOR_DSV4_HC_HEAD_FN,       "hc_head_fn" },
    { LLM_TENSOR_DSV4_HC_HEAD_BASE,     "hc_head_base" },
    { LLM_TENSOR_DSV4_HC_HEAD_SCALE,    "hc_head_scale" },
    { LLM_TENSOR_ATTN_NORM,             "blk.%d.attn_norm" },
    { LLM_TENSOR_FFN_NORM,              "blk.%d.ffn_norm" },
    { LLM_TENSOR_HC_ATTN_FN,            "blk.%d.hc_attn_fn" },
    { LLM_TENSOR_HC_ATTN_BASE,          "blk.%d.hc_attn_base" },
    { LLM_TENSOR_HC_ATTN_SCALE,         "blk.%d.hc_attn_scale" },
    { LLM_TENSOR_HC_FFN_FN,             "blk.%d.hc_ffn_fn" },
    { LLM_TENSOR_HC_FFN_BASE,           "blk.%d.hc_ffn_base" },
    { LLM_TENSOR_HC_FFN_SCALE,          "blk.%d.hc_ffn_scale" },
    { LLM_TENSOR_ATTN_Q_A,              "blk.%d.attn_q_a" },
    { LLM_TENSOR_ATTN_Q_A_NORM,         "blk.%d.attn_q_a_norm" },
    { LLM_TENSOR_ATTN_Q_B,              "blk.%d.attn_q_b" },
    { LLM_TENSOR_DSV4_ATTN_KV,          "blk.%d.attn_kv" },
    { LLM_TENSOR_DSV4_ATTN_KV_NORM,     "blk.%d.attn_kv_norm" },
    { LLM_TENSOR_DSV4_ATTN_SINK,        "blk.%d.attn_sink" },
    { LLM_TENSOR_DSV4_ATTN_O_A,         "blk.%d.attn_o_a" },
    { LLM_TENSOR_DSV4_ATTN_O_B,         "blk.%d.attn_o_b" },
    { LLM_TENSOR_FFN_GATE_INP,          "blk.%d.ffn_gate_inp" },
    { LLM_TENSOR_DSV4_FFN_GATE_TID2EID, "blk.%d.ffn_gate_tid2eid" },
    { LLM_TENSOR_FFN_EXP_PROBS_B,       "blk.%d.exp_probs_b" },
    { LLM_TENSOR_FFN_GATE_EXPS,         "blk.%d.ffn_gate_exps" },
    { LLM_TENSOR_FFN_DOWN_EXPS,         "blk.%d.ffn_down_exps" },
    { LLM_TENSOR_FFN_UP_EXPS,           "blk.%d.ffn_up_exps" },
    { LLM_TENSOR_FFN_GATE_SHEXP,        "blk.%d.ffn_gate_shexp" },
    { LLM_TENSOR_FFN_DOWN_SHEXP,        "blk.%d.ffn_down_shexp" },
    { LLM_TENSOR_FFN_UP_SHEXP,          "blk.%d.ffn_up_shexp" },
    { LLM_TENSOR_DSV4_COMP_WKV,         "blk.%d.compressor.wkv" },
    { LLM_TENSOR_DSV4_COMP_WGATE,       "blk.%d.compressor.wgate" },
    { LLM_TENSOR_DSV4_COMP_APE,         "blk.%d.compressor.ape" },
    { LLM_TENSOR_DSV4_COMP_NORM,        "blk.%d.compressor.norm" },
    { LLM_TENSOR_DSV4_IDX_WQ_B,         "blk.%d.indexer.wq_b" },
    { LLM_TENSOR_DSV4_IDX_WEIGHTS_PROJ, "blk.%d.indexer.weights_proj" },
    { LLM_TENSOR_DSV4_IDX_WKV,          "blk.%d.indexer.wkv" },
    { LLM_TENSOR_DSV4_IDX_WGATE,        "blk.%d.indexer.wgate" },
    { LLM_TENSOR_DSV4_IDX_APE,          "blk.%d.indexer.ape" },
    { LLM_TENSOR_DSV4_IDX_NORM,         "blk.%d.indexer.norm" },
    { LLM_TENSOR_DSV4_DSPARK_MAIN_PROJ,    "blk.%d.dspark.main_proj" },
    { LLM_TENSOR_DSV4_DSPARK_MAIN_NORM,    "blk.%d.dspark.main_norm" },
    { LLM_TENSOR_DSV4_DSPARK_NORM,         "blk.%d.dspark.norm" },
    { LLM_TENSOR_DSV4_DSPARK_HC_HEAD_FN,   "blk.%d.dspark.hc_head_fn" },
    { LLM_TENSOR_DSV4_DSPARK_HC_HEAD_BASE, "blk.%d.dspark.hc_head_base" },
    { LLM_TENSOR_DSV4_DSPARK_HC_HEAD_SCALE,"blk.%d.dspark.hc_head_scale" },
    { LLM_TENSOR_DSV4_DSPARK_MARKOV_W1,    "blk.%d.dspark.markov_w1" },
    { LLM_TENSOR_DSV4_DSPARK_MARKOV_W2,    "blk.%d.dspark.markov_w2" },
    { LLM_TENSOR_DSV4_DSPARK_CONF_PROJ,    "blk.%d.dspark.confidence_proj" },
    { LLM_TENSOR_DSV4_IDX_WK,              "blk.%d.indexer.wk" },
    { LLM_TENSOR_INDEXER_K_NORM,           "blk.%d.indexer.k_norm" },
    { LLM_TENSOR_DSV4_ENGRAM_EMBED,        "blk.%d.engram_embed" },
    { LLM_TENSOR_DSV4_ENGRAM_WKV,          "blk.%d.engram_wkv" },
    { LLM_TENSOR_DSV4_ENGRAM_Q_WEIGHT,     "blk.%d.engram_q_weight" },
    { LLM_TENSOR_DSV4_ENGRAM_K_WEIGHT,     "blk.%d.engram_k_weight" },
};

static const kv_case KVS[] = {
    { LLM_KV_DSV4_COMPRESS_RATIOS,      "deepseek4.compress_ratios" },
    { LLM_KV_DSV4_HC_MULT,              "deepseek4.hc_mult" },
    { LLM_KV_DSV4_HC_SINKHORN_ITERS,    "deepseek4.hc_sinkhorn_iters" },
    { LLM_KV_DSV4_HC_EPS,               "deepseek4.hc_eps" },
    { LLM_KV_DSV4_SLIDING_WINDOW,       "deepseek4.sliding_window" },
    { LLM_KV_DSV4_O_GROUPS,             "deepseek4.o_groups" },
    { LLM_KV_DSV4_O_LORA_RANK,          "deepseek4.o_lora_rank" },
    { LLM_KV_DSV4_Q_LORA_RANK,          "deepseek4.q_lora_rank" },
    { LLM_KV_DSV4_N_HASH_LAYERS,        "deepseek4.n_hash_layers" },
    { LLM_KV_DSV4_ORIGINAL_LAYER_IDS,   "deepseek4.original_layer_ids" },
    { LLM_KV_DSV4_SWIGLU_LIMIT,         "deepseek4.swiglu_limit" },
    { LLM_KV_DSV4_ROUTE_SCALE,          "deepseek4.route_scale" },
    { LLM_KV_DSV4_COMPRESS_ROPE_THETA,  "deepseek4.compress_rope_theta" },
    { LLM_KV_DSV4_INDEXER_N_HEAD,       "deepseek4.indexer.n_head" },
    { LLM_KV_DSV4_INDEXER_HEAD_DIM,     "deepseek4.indexer.head_dim" },
    { LLM_KV_DSV4_INDEXER_TOP_K,        "deepseek4.indexer.top_k" },
    { LLM_KV_DSV4_DSPARK_BLOCK_SIZE,    "deepseek4.dspark.block_size" },
    { LLM_KV_DSV4_DSPARK_NOISE_TOKEN_ID,"deepseek4.dspark.noise_token_id" },
    { LLM_KV_DSV4_DSPARK_TARGET_LAYER_IDS, "deepseek4.dspark.target_layer_ids" },
    { LLM_KV_DSV4_DSPARK_MARKOV_RANK,   "deepseek4.dspark.markov_rank" },
    { LLM_KV_DSV4_DSPARK_ONLY,          "deepseek4.dspark.only" },
    { LLM_KV_DSV4_V41,                       "deepseek4.v41" },
    { LLM_KV_DSV4_KV_SOURCE_LAYER_IDS,       "deepseek4.kv_source_layer_ids" },
    { LLM_KV_DSV4_INDEX_SOURCE_LAYER_IDS,    "deepseek4.index_source_layer_ids" },
    { LLM_KV_DSV4_CANDIDATE_SOURCE_LAYER_ID, "deepseek4.candidate_source_layer_id" },
    { LLM_KV_DSV4_CANDIDATE_TOPK_BLOCKS,     "deepseek4.candidate_topk_blocks" },
    { LLM_KV_DSV4_CANDIDATE_BLOCK_SIZE,      "deepseek4.candidate_block_size" },
    { LLM_KV_DSV4_DSPARK_EXPERT_COUNT,       "deepseek4.dspark.expert_count" },
    { LLM_KV_DSV4_DSPARK_EXPERT_USED_COUNT,  "deepseek4.dspark.expert_used_count" },
    { LLM_KV_DSV4_ENGRAM_LAYER_IDS,             "deepseek4.engram.layer_ids" },
    { LLM_KV_DSV4_ENGRAM_NUM_EMBEDDINGS,        "deepseek4.engram.num_embeddings" },
    { LLM_KV_DSV4_ENGRAM_MAX_NGRAM_SIZE,        "deepseek4.engram.max_ngram_size" },
    { LLM_KV_DSV4_ENGRAM_VOCAB_SIZE,            "deepseek4.engram.vocab_size" },
    { LLM_KV_DSV4_ENGRAM_N_HEADS,               "deepseek4.engram.n_heads" },
    { LLM_KV_DSV4_ENGRAM_HEAD_DIM,              "deepseek4.engram.head_dim" },
    { LLM_KV_DSV4_ENGRAM_PAD_TOKEN_ID,          "deepseek4.engram.pad_token_id" },
    { LLM_KV_DSV4_ENGRAM_COMPRESSED_VOCAB_SIZE, "deepseek4.engram.compressed_vocab_size" },
    { LLM_KV_DSV4_ENGRAM_TOKEN_MAP,             "deepseek4.engram.token_map" },
    { LLM_KV_DSV4_ENGRAM_PRIMES,                "deepseek4.engram.primes" },
    { LLM_KV_DSV4_ENGRAM_OFFSETS,               "deepseek4.engram.offsets" },
    { LLM_KV_DSV4_ENGRAM_MULTIPLIERS,           "deepseek4.engram.multipliers" },
};

int main() {
    CHECK(llm_arch_from_string("deepseek4") == LLM_ARCH_DEEPSEEK4);
    CHECK(std::string(llm_arch_name(LLM_ARCH_DEEPSEEK4)) == "deepseek4");

    // tensor names format for layer 3, with and without a suffix
    LLM_TN tn(LLM_ARCH_DEEPSEEK4);
    std::set<std::string> have_tensor;
    for (const auto & c : TENSORS) {
        char expect[128];
        snprintf(expect, sizeof(expect), c.tmpl, 3);
        CHECK(tn(c.id, 3).str() == expect);   // really compares the name (the old `|| has "%d"` made this always true)
        CHECK(tn(c.id, "weight", 3).str() == std::string(expect) + ".weight");
        have_tensor.insert(c.tmpl);
    }
    CHECK(tn(LLM_TENSOR_DSV4_ATTN_SINK, "weight", 3).str() == "blk.3.attn_sink.weight");
    CHECK(tn(LLM_TENSOR_DSV4_IDX_APE,   "weight", 40).str() == "blk.40.indexer.ape.weight");

    // every tensor of the arch has loader info (llm_tensor_info_for throws on a missing entry)
    for (const auto & c : TENSORS) { (void) llm_tensor_info_for(c.id); }

    // KV keys
    LLM_KV kv(LLM_ARCH_DEEPSEEK4);
    std::set<std::string> have_kv;
    for (const auto & c : KVS) {
        CHECK(kv(c.id) == c.key);
        have_kv.insert(c.key);
    }

    // the shared name list (also read by test_constants.py) and this table must agree exactly
    std::ifstream f(DSV4_NAMES_FILE);
    CHECK(f.good());
    std::set<std::string> file_tensor, file_kv;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        const size_t sp = line.find(' ');
        const std::string what = line.substr(0, sp), name = line.substr(sp + 1);
        if (what == "tensor") file_tensor.insert(name);
        else if (what == "kv") file_kv.insert(name);
        else CHECK(what == "arch" && name == "deepseek4");
    }
    CHECK(file_tensor == have_tensor);
    CHECK(file_kv == have_kv);

    printf("test-deepseek4-arch: OK (%zu tensors, %zu keys)\n", have_tensor.size(), have_kv.size());
    return 0;
}
