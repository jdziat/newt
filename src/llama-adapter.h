#pragma once

#include "llama.h"

#include "ggml-cpp.h"

#include <string>
#include <unordered_map>
#include <vector>

// TODO: pimpl

//
// llama_adapter_cvec
//

struct llama_adapter_cvec {
    ggml_tensor * tensor_for(int il) const;

    ggml_tensor * apply_to(ggml_context * ctx, ggml_tensor * cur, int  il) const;

    bool apply(
            const llama_model & model,
            const float * data,
            size_t len,
            int32_t n_embd,
            int32_t il_start,
            int32_t il_end);

private:
    bool init(const llama_model & model);

    int32_t layer_start = -1;
    int32_t layer_end   = -1;

    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    std::vector<ggml_tensor *> tensors; // per layer
};

using llama_adapter_cvec_ptr = std::shared_ptr<llama_adapter_cvec>;

//
// llama_adapter_lora
//

struct llama_adapter_lora_weight {
    ggml_tensor * a = nullptr;
    ggml_tensor * b = nullptr;

    // get actual scale based on rank and alpha
    float get_scale(float alpha, float adapter_scale) const {
        const float rank  = (float) b->ne[0];
        const float scale = alpha ? adapter_scale * alpha / rank : adapter_scale;
        return scale;
    }

    llama_adapter_lora_weight() = default;
    llama_adapter_lora_weight(ggml_tensor * a, ggml_tensor * b) : a(a), b(b) {}
};

struct llama_adapter_lora {
    llama_model * model = nullptr;

    // map tensor name to lora_a_b
    std::unordered_map<std::string, llama_adapter_lora_weight> ab_map;

    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    float alpha;

    // gguf metadata
    std::unordered_map<std::string, std::string> gguf_kv;

    // activated lora (aLoRA)
    std::vector<llama_token> alora_invocation_tokens;

    explicit llama_adapter_lora(llama_model * model) : model(model) {}
    ~llama_adapter_lora() = default;

    llama_adapter_lora_weight * get_weight(ggml_tensor * w);

    uint32_t get_n_nodes() const {
        return ab_map.size() * 6u; // a, b, scale, add, 2 x mul_mat
    }
};

// Create new LoRA adapter with random initialization for training
// target_modules: list of module name patterns to create LoRA for (null = all linear layers)
// buft: buffer type for LoRA tensor allocation (null = CPU). For training, pass the GPU buffer type
//        to avoid expensive CPU↔GPU transfers during forward/backward pass.
llama_adapter_lora * llama_adapter_lora_create(
        llama_model * model,
        int rank,
        float alpha,
        const char ** target_modules,
        int n_target_modules,
        ggml_backend_buffer_type_t buft = nullptr);

// Save trained LoRA adapter weights to GGUF file
// model is needed to write general.architecture metadata required for loading
bool llama_adapter_lora_save(
        const llama_adapter_lora * adapter,
        const llama_model * model,
        const char * path);

using llama_adapter_loras = std::unordered_map<llama_adapter_lora *, float>;
using llama_adapter_loras_ptr = std::unique_ptr<llama_adapter_loras>;

// DeepSeek V4 Flash (arch deepseek4): which weights its graph runs through build_lora_mm (so an adapter on them has an effect and a gradient). A LoRA on any other tensor would be
// silently ignored by the graph: the dense attention projections wq_a / wq_b / wkv / wo_b, the shared expert, the MAIN compressor's wkv / wgate, and the routed experts
// ffn_{gate,up,down}_exps (ONE adapter pair shared by all experts of the tensor: A [K, r], B [r, ff], build_lora_mm_id). NOT: the grouped wo_a, the indexer (its selection is
// discrete, no gradient reaches it), the router and the embeddings.
bool llama_dsv4_lora_target_supported(const std::string & tensor_name);

// qwen4exp: tensors a default LoRA skips (indexer, PLE conv kernel, router, NextN head); an explicit target list can still name them
bool llama_q4x_lora_default_skip(const std::string & tensor_name);

// How a supported DeepSeek V4 LoRA target sits in a tensor-parallel group (see src/llama-tp-shard.cpp: the weight is cut by the shard plan):
//   REPLICATED  the weight is replicated (attn_q_a, attn_kv, compressor.*): A and B are replicated and their gradients are whole on every rank
//   COL         the weight is cut on its OUTPUT dim (attn_q_b, ffn_{gate,up}_{shexp,exps}): A [in, r] is replicated but its gradient is a per-rank part (all-reduced);
//               B [r, out_local] is this rank's slice
//   ROW         the weight is cut on its INPUT dim (attn_o_b, ffn_down_{shexp,exps}): A [in_local, r] is this rank's slice; B [r, out] is replicated and its
//               gradient is a per-rank part (all-reduced)
enum llama_dsv4_lora_tp_kind { LLAMA_DSV4_LORA_TP_REPLICATED, LLAMA_DSV4_LORA_TP_COL, LLAMA_DSV4_LORA_TP_ROW };
llama_dsv4_lora_tp_kind llama_dsv4_lora_tp_kind_of(const std::string & tensor_name);   // names that are not supported targets count as REPLICATED (the training gate refuses them)
