// glm-dsa through the real model path: load_hparams stores the hparams, KDA layers follow the
// kimi-linear convention (n_head_kv == 0, recurrent), and load_tensors rejects a tensor-less GGUF with a missing-tensor error.
#include "llama.h"
#include "llama-model.h"
#include "llama-model-loader.h"

#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)

static const int N_LAYER = 8;

static std::string write_gguf(const char * name, std::vector<const char *> * layer_types, const char * skip_key) {
    gguf_context * g = gguf_init_empty();
    auto u32 = [&](const char * k, uint32_t v) { if (!skip_key || std::string(k) != skip_key) gguf_set_val_u32(g, k, v); };
    auto f32 = [&](const char * k, float v)    { if (!skip_key || std::string(k) != skip_key) gguf_set_val_f32(g, k, v); };
    gguf_set_val_str(g, "general.architecture", "glm-dsa");
    u32("glm-dsa.block_count", N_LAYER);
    u32("glm-dsa.context_length", 4096);
    u32("glm-dsa.embedding_length", 64);
    u32("glm-dsa.attention.head_count", 4);
    f32("glm-dsa.attention.layer_norm_rms_epsilon", 1e-5f);
    u32("glm-dsa.kda.head_dim", 16);
    u32("glm-dsa.attention.index_topk", 32);
    u32("glm-dsa.mhc.hc_mult", 4);
    u32("glm-dsa.mhc.sinkhorn_iters", 20);
    f32("glm-dsa.mhc.eps", 1e-6f);
    u32("glm-dsa.attention.indexer.head_count", 2);
    u32("glm-dsa.attention.indexer.key_length", 8);
    u32("glm-dsa.attention.indexer.pool_size", 4);
    u32("glm-dsa.expert_count", 6);
    u32("glm-dsa.expert_used_count", 2);
    u32("glm-dsa.expert_shared_count", 1);
    f32("glm-dsa.expert_weights_scale", 2.5f);
    u32("glm-dsa.leading_dense_block_count", 3);
    u32("glm-dsa.expert_feed_forward_length", 24);
    u32("glm-dsa.ssm.conv_kernel", 4);
    u32("glm-dsa.attention.kv_lora_rank", 12);
    u32("glm-dsa.attention.q_lora_rank", 24);
    u32("glm-dsa.attention.key_length", 16);
    u32("glm-dsa.attention.value_length", 16);
    if (layer_types) {
        gguf_set_arr_str(g, "glm-dsa.attention.layer_types", layer_types->data(), layer_types->size());
    }
    const std::string path = std::string("/tmp/") + name;
    CHECK(gguf_write_to_file(g, path.c_str(), true));
    gguf_free(g);
    return path;
}

static std::unique_ptr<llama_model> load_hparams(const std::string & path, const llama_model_params & mp) {
    std::vector<std::string> splits;
    llama_model_loader ml(nullptr, nullptr, nullptr, path, splits, nullptr, LLAMA_LOAD_MODE_NONE, false, true, false, nullptr, nullptr);
    std::unique_ptr<llama_model> model(llama_model_create(ml, mp));
    model->load_hparams(ml);
    return model;
}

int main() {
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_NONE;

    // layer_types is authoritative: DSA at 2 and 5, which is NOT the idx % 4 == 3 rule
    std::vector<const char *> types(N_LAYER, "linear_attention");
    types[2] = "deepseek_sparse_attention";
    types[5] = "deepseek_sparse_attention";
    {
        const std::string path = write_gguf("glm-dsa-test-a.gguf", &types, nullptr);
        auto model_ptr = load_hparams(path, mp);
        const auto & model = *model_ptr;
        const auto & hp = model.hparams;
        CHECK(model.arch == LLM_ARCH_GLM_DSA);
        CHECK(hp.hc_mult == 4 && hp.hc_sinkhorn_iters == 20 && hp.hc_eps == 1e-6f);
        CHECK(hp.index_topk == 32 && hp.indexer_n_head == 2 && hp.indexer_head_dim == 8 && hp.indexer_pool_size == 4);
        CHECK(hp.n_expert == 6 && hp.n_expert_used() == 2 && hp.n_expert_shared == 1);
        CHECK(hp.n_embd_head_kda == 16 && hp.n_lora_kv == 12 && hp.n_lora_q == 24);
        for (int i = 0; i < N_LAYER; ++i) {
            const bool dsa = i == 2 || i == 5;
            CHECK(hp.dsa_layer_arr[i] == dsa);
            CHECK(hp.recurrent_layer_arr[i] == !dsa);
            CHECK((hp.n_head_kv(i) == 0) == !dsa);   // kimi-linear convention
            CHECK(!dsa || hp.n_head_kv(i) == hp.n_head(i));
        }
        remove(path.c_str());
    }

    // no layer_types: stride rule idx % 4 == 3 -> DSA at 3 and 7
    {
        const std::string path = write_gguf("glm-dsa-test-b.gguf", nullptr, nullptr);
        auto model_ptr = load_hparams(path, mp);
        const auto & model = *model_ptr;
        for (int i = 0; i < N_LAYER; ++i) {
            CHECK(model.hparams.dsa_layer_arr[i] == (i % 4 == 3));
            CHECK(model.hparams.recurrent_layer_arr[i] == (i % 4 != 3));
        }
        remove(path.c_str());
    }

    // a missing key surfaces from the model path, naming the key
    {
        const std::string path = write_gguf("glm-dsa-test-c.gguf", nullptr, "glm-dsa.expert_count");
        bool threw = false;
        try { (void) load_hparams(path, mp); } catch (const std::runtime_error & e) {
            threw = std::string(e.what()).find("glm-dsa.expert_count") != std::string::npos;
        }
        CHECK(threw);
        remove(path.c_str());
    }

    // load_tensors now creates glm-dsa tensors: this tensor-less GGUF is rejected with a missing-tensor error
    {
        const std::string path = write_gguf("glm-dsa-test-d.gguf", nullptr, nullptr);
        std::vector<std::string> splits;
        llama_model_loader ml(nullptr, nullptr, nullptr, path, splits, nullptr, LLAMA_LOAD_MODE_NONE, false, true, false, nullptr, nullptr);
        std::unique_ptr<llama_model> model_ptr(llama_model_create(ml, mp));
        model_ptr->load_hparams(ml);
        std::string msg;
        try { model_ptr->load_tensors(ml); } catch (const std::runtime_error & e) { msg = e.what(); }
        CHECK(msg.find("missing tensor") != std::string::npos || msg.find("not found") != std::string::npos);
        remove(path.c_str());
    }

    llama_backend_free();
    printf("test-glm-dsa-model: OK\n");
    return 0;
}
