#pragma once

#include "../llama-model.h"
#include "../llama-graph.h"

// TODO: remove in follow-up PR - move to .cpp files
#include "../llama-memory-recurrent.h"
#include <cmath>
#include <functional>
#include <memory>

struct llm_graph_context_mamba : public llm_graph_context {
    llm_graph_context_mamba(const llm_graph_params & params);

    virtual ~llm_graph_context_mamba() = default;

    ggml_tensor * build_mamba_layer(llm_graph_input_rs * inp, ggml_tensor * cur, const llama_model & model, const llama_ubatch & ubatch, int il);
    ggml_tensor * build_mamba2_layer(llm_graph_input_rs * inp, ggml_tensor * cur, const llama_model & model, const llama_ubatch & ubatch, int il) const;

};

// Base class for RWKV-related models
struct llm_build_rwkv6_base : public llm_graph_context {
    const llama_model & model;

    llm_build_rwkv6_base(const llama_model & model, const llm_graph_params & params);

    virtual ~llm_build_rwkv6_base() = default;

    ggml_tensor * build_rwkv6_channel_mix(const llama_layer * layer,
                                          ggml_tensor *       cur,
                                          ggml_tensor *       x_prev,
                                          llm_arch            arch) const;

    ggml_tensor * build_rwkv6_time_mix(llm_graph_input_rs * inp,
                                       ggml_tensor *        cur,
                                       ggml_tensor *        x_prev,
                                       const llama_ubatch & ubatch,
                                       int                  il) const;
};

// Base class for RWKV7-related models
struct llm_build_rwkv7_base : public llm_graph_context {
    const llama_model & model;

    llm_build_rwkv7_base(const llama_model & model, const llm_graph_params & params);

    virtual ~llm_build_rwkv7_base() = default;

    // RWKV7-specific graph building methods
    ggml_tensor * build_rwkv7_channel_mix(const llama_layer * layer,
                                          ggml_tensor *       cur,
                                          ggml_tensor *       x_prev,
                                          llm_arch            arch) const;
    ggml_tensor * build_rwkv7_time_mix(llm_graph_input_rs * inp,
                                       ggml_tensor *        cur,
                                       ggml_tensor *        x_prev,
                                       ggml_tensor *&       first_layer_value,
                                       const llama_ubatch & ubatch,
                                       int                  il) const;
};

struct llm_build_afmoe : public llm_graph_context {
    llm_build_afmoe(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_apertus : public llm_graph_context {
    llm_build_apertus(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_arcee : public llm_graph_context {
    llm_build_arcee(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_arctic : public llm_graph_context {
    llm_build_arctic(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_arwkv7 : public llm_build_rwkv7_base {
    llm_build_arwkv7(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_baichuan : public llm_graph_context {
    llm_build_baichuan(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_bailingmoe2 : public llm_graph_context {
    llm_build_bailingmoe2(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_bailingmoe : public llm_graph_context {
    llm_build_bailingmoe(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_bert : public llm_graph_context {
    llm_build_bert(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_bitnet : public llm_graph_context {
    llm_build_bitnet(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_bloom : public llm_graph_context {
    llm_build_bloom(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_chameleon : public llm_graph_context {
    llm_build_chameleon(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_chatglm : public llm_graph_context {
    llm_build_chatglm(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_codeshell : public llm_graph_context {
    llm_build_codeshell(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_cogvlm : public llm_graph_context {
    llm_build_cogvlm(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_cohere2_iswa : public llm_graph_context {
    llm_build_cohere2_iswa(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_command_r : public llm_graph_context {
    llm_build_command_r(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_dbrx : public llm_graph_context {
    llm_build_dbrx(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_deci : public llm_graph_context {
    llm_build_deci(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_deepseek2 : public llm_graph_context {
    llm_build_deepseek2(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_deepseek : public llm_graph_context {
    llm_build_deepseek(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_dots1 : public llm_graph_context {
    llm_build_dots1(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_dream : public llm_graph_context {
    llm_build_dream(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_ernie4_5 : public llm_graph_context {
    llm_build_ernie4_5(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_ernie4_5_moe : public llm_graph_context {
    llm_build_ernie4_5_moe(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_paddleocr : public llm_graph_context {
    llm_build_paddleocr(const llama_model & model, const llm_graph_params & params);
};

template <bool iswa>
struct llm_build_exaone4 : public llm_graph_context {
    llm_build_exaone4(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_exaone : public llm_graph_context {
    llm_build_exaone(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_exaone_moe : public llm_graph_context {
    llm_build_exaone_moe(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_falcon : public llm_graph_context {
    llm_build_falcon(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_falcon_h1 : public llm_graph_context_mamba {
    llm_build_falcon_h1(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_gemma2_iswa : public llm_graph_context {
    llm_build_gemma2_iswa(const llama_model & model, const llm_graph_params & params);
};

template <bool iswa>
struct llm_build_gemma3 : public llm_graph_context {
    llm_build_gemma3(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_gemma3n_iswa : public llm_graph_context {
    const llama_model & model;

    const int64_t n_embd_head;
    const int64_t n_embd_altup;
    const int64_t n_altup;
    const int     i_altup_act;
    const int     n_layer_sparsity = 10; // number of layers using activation sparsity
    const float   f_sparsity_std_mul = 1.6448533535003662f; // std_multiplier = normal_dist.icdf(0.95)

    llm_build_gemma3n_iswa(const llama_model & model, const llm_graph_params & params);
    ggml_tensor * calc_magnitude(ggml_tensor * x);
    ggml_tensor * view_2d_slice(ggml_tensor * x, int idx);
    ggml_tensor * get_per_layer_inputs();
    ggml_tensor * project_per_layer_inputs(ggml_tensor * inputs_embeds, ggml_tensor * inp_per_layer);
    ggml_tensor * gaussian_topk(ggml_tensor * x);
    ggml_tensor * altup_compute_router_modalities(ggml_tensor * x, int il);
    ggml_tensor * altup_predict(ggml_tensor * cur, int il);
    ggml_tensor * laurel(ggml_tensor * cur, int il);
    ggml_tensor * altup_correct(ggml_tensor * predictions, ggml_tensor * activated, int il);
};

struct llm_build_gemma4_iswa : public llm_graph_context {
    const llama_model & model;

    const int64_t n_embd_ple;

    llm_build_gemma4_iswa(const llama_model & model, const llm_graph_params & params);

    ggml_tensor * get_per_layer_inputs();
    ggml_tensor * project_per_layer_inputs(ggml_tensor * inputs_embeds, ggml_tensor * inp_per_layer);
};

// Block-sparse landmark attention variant of Gemma-4 ISWA.  Opt-in via
// LLAMA_LANDMARK_ATTN=1 env var.  Replaces dense attention on the
// 10 global-attention layers with block-sparse landmark scoring (mean-of-K
// per 1024-token block → top-k selection → sparse attend).  SWA layers,
// FFN, PLE, norms, residuals, RoPE, KV store are identical to the base.
struct llm_build_gemma4_iswa_landmark : public llm_graph_context {
    const llama_model & model;
    const int64_t n_embd_ple;
    const int32_t landmark_block_size;  // B, default 1024
    const int32_t landmark_top_k;       // default 8

    llm_build_gemma4_iswa_landmark(const llama_model & model, const llm_graph_params & params);

    ggml_tensor * get_per_layer_inputs();
    ggml_tensor * project_per_layer_inputs(ggml_tensor * inputs_embeds, ggml_tensor * inp_per_layer);
};

struct llm_build_gemma4_moe : public llm_graph_context {
    const llama_model & model;

    const int64_t n_embd_ple;

    llm_build_gemma4_moe(const llama_model & model, const llm_graph_params & params);

    ggml_tensor * get_per_layer_inputs();
    ggml_tensor * project_per_layer_inputs(ggml_tensor * inputs_embeds, ggml_tensor * inp_per_layer);
    ggml_tensor * build_scaled_moe_ffn(ggml_tensor * cur, ggml_tensor * logits, ggml_tensor * gate_up_exps, const llama_layer & layer, int il);
};

struct llm_build_gemma_embedding : public llm_graph_context {
    llm_build_gemma_embedding(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_gemma : public llm_graph_context {
    llm_build_gemma(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_glm4 : public llm_graph_context {
    llm_build_glm4(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_glm4_moe : public llm_graph_context {
    llm_build_glm4_moe(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_gpt2 : public llm_graph_context {
    llm_build_gpt2(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_gptneox : public llm_graph_context {
    llm_build_gptneox(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_granite : public llm_graph_context {
    llm_build_granite(const llama_model & model, const llm_graph_params & params);

private:
    ggml_tensor * build_attention_layer(
              ggml_tensor             * cur,
              ggml_tensor             * inp_pos,
              llm_graph_input_attn_kv * inp_attn,
        const llama_model             & model,
        const int64_t                 n_embd_head,
        const int                     il);

    ggml_tensor * build_layer_ffn(
              ggml_tensor       * cur,
              ggml_tensor       * inpSA,
        const llama_model       & model,
        const int                 il);
};

struct llm_build_granite_hybrid : public llm_graph_context_mamba {
    llm_build_granite_hybrid(const llama_model & model, const llm_graph_params & params);
    ggml_tensor * build_layer_ffn(ggml_tensor * cur, ggml_tensor * inpSA, const llama_model & model, const int il);
    ggml_tensor * build_attention_layer(ggml_tensor * cur, ggml_tensor * inp_pos, llm_graph_input_attn_kv * inp_attn,
        const llama_model & model,const int64_t n_embd_head, const int il);
};

struct llm_build_grok : public llm_graph_context {
    llm_build_grok(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_grovemoe : public llm_graph_context {
    llm_build_grovemoe(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_hunyuan_dense : public llm_graph_context {
    llm_build_hunyuan_dense(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_hunyuan_moe : public llm_graph_context {
    llm_build_hunyuan_moe(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_inkling2_loop : public llm_graph_context {
    llm_build_inkling2_loop(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_internlm2 : public llm_graph_context {
    llm_build_internlm2(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_jais : public llm_graph_context {
    llm_build_jais(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_jamba : public llm_graph_context_mamba {
    llm_build_jamba(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_kimi_linear : public llm_graph_context_mamba {
    llm_build_kimi_linear(const llama_model & model, const llm_graph_params & params);

    std::pair<ggml_tensor *, ggml_tensor *> build_kda_autoregressive(
                ggml_tensor * q,
                ggml_tensor * k,
                ggml_tensor * v,
                ggml_tensor * gk,
                ggml_tensor * beta,
                ggml_tensor * state,
                        int   il);

    std::pair<ggml_tensor *, ggml_tensor *> build_kda_chunking(
                ggml_tensor * q,
                ggml_tensor * k,
                ggml_tensor * v,
                ggml_tensor * gk,
                ggml_tensor * beta,
                ggml_tensor * state,
                ggml_tensor * causal_mask,
                ggml_tensor * identity,
                ggml_tensor * diag_mask,
                        int   il);

    const llama_model & model;
};

struct llm_build_lfm2 : public llm_graph_context {
    const llama_model & model;

    llm_build_lfm2(const llama_model & model, const llm_graph_params & params);
    ggml_tensor * build_moe_feed_forward(ggml_tensor * cur, int il) const;
    ggml_tensor * build_dense_feed_forward(ggml_tensor * cur, int il) const;
    ggml_tensor * build_attn_block(ggml_tensor * cur, ggml_tensor * inp_pos, llm_graph_input_attn_kv * inp_attn, int il) const;
    ggml_tensor * build_shortconv_block(ggml_tensor * cur, llm_graph_input_rs * inp_recr, int il);

};

struct llm_build_llada : public llm_graph_context {
    llm_build_llada(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_llada_moe : public llm_graph_context {
    llm_build_llada_moe(const llama_model & model, const llm_graph_params & params);
};

template <bool embed>
struct llm_build_llama : public llm_graph_context {
    llm_build_llama(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_llama_iswa : public llm_graph_context {
    llm_build_llama_iswa(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_maincoder : public llm_graph_context {
    llm_build_maincoder(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_mamba : public llm_graph_context_mamba {
    llm_build_mamba(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_mimo2_iswa : public llm_graph_context {
    llm_build_mimo2_iswa(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_minicpm3 : public llm_graph_context {
    llm_build_minicpm3(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_minimax_m2 : public llm_graph_context {
    llm_build_minimax_m2(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_mistral3 : public llm_graph_context {
    llm_build_mistral3(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_modern_bert : public llm_graph_context {
    llm_build_modern_bert(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_mpt : public llm_graph_context {
    llm_build_mpt(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_nemotron : public llm_graph_context {
    llm_build_nemotron(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_nemotron_h : public llm_graph_context_mamba {
    llm_build_nemotron_h(const llama_model & model, const llm_graph_params & params);
    ggml_tensor * build_ffn_layer(ggml_tensor * cur, const llama_model & model, const int il);
    ggml_tensor * build_attention_layer(ggml_tensor * cur, llm_graph_input_attn_kv * inp_attn,
        const llama_model & model, const int64_t n_embd_head, const int il);
};

struct llm_build_neo_bert : public llm_graph_context {
    llm_build_neo_bert(const llama_model & model, const llm_graph_params & params);
};

template <bool iswa>
struct llm_build_olmo2 : public llm_graph_context {
    llm_build_olmo2(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_olmoe : public llm_graph_context {
    llm_build_olmoe(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_olmo : public llm_graph_context {
    llm_build_olmo(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_openai_moe_iswa : public llm_graph_context {
    llm_build_openai_moe_iswa(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_openelm : public llm_graph_context {
    llm_build_openelm(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_orion : public llm_graph_context {
    llm_build_orion(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_pangu_embedded : public llm_graph_context {
    llm_build_pangu_embedded(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_phi2 : public llm_graph_context {
    llm_build_phi2(const llama_model & model, const llm_graph_params & params);
};

template<bool iswa>
struct llm_build_phi3 : public llm_graph_context {
    llm_build_phi3(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_plamo2 : public llm_graph_context_mamba {
    llm_build_plamo2(const llama_model & model, const llm_graph_params & params);
    private:
        ggml_tensor * build_plamo2_mamba_layer(llm_graph_input_rs * inp, ggml_tensor * cur, const llama_model & model, const llama_ubatch & ubatch, int il);
        ggml_tensor * build_plamo2_attn_layer(llm_graph_input_attn_kv * inp, ggml_tensor * inp_pos, ggml_tensor * cur,
                                                const llama_model & model, int il);
};

struct llm_build_plamo : public llm_graph_context {
    llm_build_plamo(const llama_model & model, const llm_graph_params & params);
};

template <bool iswa>
struct llm_build_plamo3 : public llm_graph_context {
    llm_build_plamo3(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_plm : public llm_graph_context {
    llm_build_plm(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_qwen2 : public llm_graph_context {
    llm_build_qwen2(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_qwen2moe : public llm_graph_context {
    llm_build_qwen2moe(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_qwen2vl : public llm_graph_context {
    llm_build_qwen2vl(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_qwen3 : public llm_graph_context {
    llm_build_qwen3(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_qwen3moe : public llm_graph_context {
    llm_build_qwen3moe(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_qwen3vl : public llm_graph_context {
    llm_build_qwen3vl(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_qwen3vlmoe : public llm_graph_context {
    llm_build_qwen3vlmoe(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_zaya : public llm_graph_context {
    const llama_model & model;
    llm_build_zaya(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_qwen3next : public llm_graph_context_mamba {
    llm_build_qwen3next(const llama_model & model, const llm_graph_params & params);
private:
    ggml_tensor * build_layer_attn(
    llm_graph_input_attn_kv * inp_attn,
                ggml_tensor * cur,
                ggml_tensor * inp_pos,
                        int   il);

    ggml_tensor * build_layer_attn_linear(
         llm_graph_input_rs * inp,
                ggml_tensor * cur,
                ggml_tensor * causal_mask,
                ggml_tensor * identity,
                ggml_tensor * diag_mask,
                        int   il);

    ggml_tensor * build_layer_ffn(
                ggml_tensor * cur,
                        int   il);

    // returns pair of output and new state
    std::pair<ggml_tensor *, ggml_tensor *> build_delta_net_chunking(
                ggml_tensor * q,
                ggml_tensor * k,
                ggml_tensor * v,
                ggml_tensor * g,
                ggml_tensor * beta,
                ggml_tensor * state,
                ggml_tensor * causal_mask,
                ggml_tensor * identity,
                ggml_tensor * diag_mask,
                        int   il);

    // returns pair of output and new state
    std::pair<ggml_tensor *, ggml_tensor *> build_delta_net_autoregressive(
                ggml_tensor * q,
                ggml_tensor * k,
                ggml_tensor * v,
                ggml_tensor * g,
                ggml_tensor * beta,
                ggml_tensor * state,
                int           il);

    ggml_tensor * build_norm_gated(
                ggml_tensor * input,
                ggml_tensor * weights,
                ggml_tensor * gate,
                        int   layer);

    // returns pair of qkv, z
    std::pair<ggml_tensor *, ggml_tensor *> build_qkvz(
                ggml_tensor * input,
                        int   il);

    const llama_model & model;
};

struct llm_build_qwen35 : public llm_graph_context_mamba {
    llm_build_qwen35(const llama_model & model, const llm_graph_params & params);
private:
    ggml_tensor * build_layer_attn(
    llm_graph_input_attn_kv * inp_attn,
                ggml_tensor * cur,
                ggml_tensor * inp_pos,
                        int * sections,
                        int   il);

    ggml_tensor * build_layer_attn_linear(
         llm_graph_input_rs * inp,
                ggml_tensor * cur,
                ggml_tensor * causal_mask,
                ggml_tensor * identity,
                ggml_tensor * diag_mask,
                        int   il);

    ggml_tensor * build_layer_ffn(
                ggml_tensor * cur,
                        int   il);

    // returns pair of output and new state
    std::pair<ggml_tensor *, ggml_tensor *> build_delta_net_chunking(
                ggml_tensor * q,
                ggml_tensor * k,
                ggml_tensor * v,
                ggml_tensor * g,
                ggml_tensor * beta,
                ggml_tensor * state,
                ggml_tensor * causal_mask,
                ggml_tensor * identity,
                ggml_tensor * diag_mask,
                        int   il);

    // returns pair of output and new state
    std::pair<ggml_tensor *, ggml_tensor *> build_delta_net_autoregressive(
                ggml_tensor * q,
                ggml_tensor * k,
                ggml_tensor * v,
                ggml_tensor * g,
                ggml_tensor * beta,
                ggml_tensor * state,
                int           il);

    ggml_tensor * build_norm_gated(
                ggml_tensor * input,
                ggml_tensor * weights,
                ggml_tensor * gate,
                        int   layer);

    // returns pair of qkv, z
    std::pair<ggml_tensor *, ggml_tensor *> build_qkvz(
                ggml_tensor * input,
                        int   il);

    const llama_model & model;
};

// Qwen3.8-Flash-Next (qwen4exp): gated-residual hyper-connections, GDN (sigmoid gate) / QSA attention, MoE, n-gram (PLE) layer
struct llm_build_qwen4exp : public llm_graph_context_mamba {
    llm_build_qwen4exp(const llama_model & model, const llm_graph_params & params);
private:
    ggml_tensor * build_hc_mix(ggml_tensor * R, ggml_tensor * w_norm, ggml_tensor * w_down, ggml_tensor * w_up,
                               ggml_tensor * w_inject, ggml_tensor ** inject, int il);
    ggml_tensor * build_hc_combine(ggml_tensor * R, ggml_tensor * y, ggml_tensor * inject, int il);
    ggml_tensor * build_layer_attn(llm_graph_input_attn_kv * inp, ggml_tensor * cur, ggml_tensor * inp_pos, int * sections, int il);
    ggml_tensor * build_qsa_mask(llm_graph_input_attn_kv * inp, ggml_tensor * cur, ggml_tensor * k_raw, ggml_tensor * inp_pos,
                                 int * sections, int il);
    ggml_tensor * build_layer_attn_linear(llm_graph_input_rs * inp, ggml_tensor * rows, ggml_tensor * cur, ggml_tensor * causal_mask,
                                          ggml_tensor * identity, ggml_tensor * diag_mask, int il);
    ggml_tensor * build_ple(llm_graph_input_rs * inp, ggml_tensor * rows, llm_graph_input_attn_kv * inp_attn, ggml_tensor * R, ggml_tensor * pre_emb, int il);
    ggml_tensor * build_layer_ffn(ggml_tensor * cur, int il);
    // the NextN / MTP draft head (a model with hparams.nextn_only)
    void build_mtp(const llama_model & model);
    // writes `part` ([len, n_seqs]) into columns [col0, col0 + len) of the recurrent rows of this ubatch's sequences
    void store_rs_part(llm_graph_input_rs * inp, ggml_tensor * states_all, ggml_tensor * part, int64_t col0, int64_t len);
    // speculative snapshot rows of the recurrent memory (n_spec_rollback > 0): gather that sees them, the speculative-shape test, a write into one
    ggml_tensor * build_rs_spec(llm_graph_input_rs * inp, ggml_tensor * states_all, int32_t state_size, int32_t n_seqs);
    int64_t spec_row0(llm_graph_input_rs * inp) const;
    void store_snapshot_part(ggml_tensor * states_all, int64_t row, ggml_tensor * part, int64_t col0, int64_t n_embd_row);
    std::pair<ggml_tensor *, ggml_tensor *> build_delta_net_chunking(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * g,
            ggml_tensor * beta, ggml_tensor * state, ggml_tensor * causal_mask, ggml_tensor * identity, ggml_tensor * diag_mask, int il);
    std::pair<ggml_tensor *, ggml_tensor *> build_delta_net_autoregressive(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
            ggml_tensor * g, ggml_tensor * beta, ggml_tensor * state, int il);

    ggml_tensor * hc_mean_w_cache = nullptr;
    int64_t       hc_mean_w_nt    = 0;

    const llama_model & model;
    // the QSA block inputs depend only on the ubatch and the cache layout, so the 12 QSA layers share one set
    struct llm_graph_input_q4x_qsa * qsa_inp = nullptr;
    // tensor parallelism (null = off): the token mixers and the MoE are this rank's slice, see llama-tp-shard.h (tp_q4x_geom)
    struct tp_graph_state * tp = nullptr;
    // TEST HOOK (test-qwen4exp-tp RED halves): LLAMA_TP_TEST_Q4X_SKIP_AR = 1 skips the mixer all-reduce, 2 the MoE one
    int test_skip_ar = 0;
};

struct llm_build_qwen35moe : public llm_graph_context_mamba {
    llm_build_qwen35moe(const llama_model & model, const llm_graph_params & params);
private:
    ggml_tensor * build_layer_attn(
    llm_graph_input_attn_kv * inp_attn,
                ggml_tensor * cur,
                ggml_tensor * inp_pos,
                        int * sections,
                        int   il);

    ggml_tensor * build_layer_attn_linear(
         llm_graph_input_rs * inp,
                ggml_tensor * cur,
                ggml_tensor * causal_mask,
                ggml_tensor * identity,
                ggml_tensor * diag_mask,
                        int   il);

    ggml_tensor * build_layer_ffn(
                ggml_tensor * cur,
                        int   il);

    // returns pair of output and new state
    std::pair<ggml_tensor *, ggml_tensor *> build_delta_net_chunking(
                ggml_tensor * q,
                ggml_tensor * k,
                ggml_tensor * v,
                ggml_tensor * g,
                ggml_tensor * beta,
                ggml_tensor * state,
                ggml_tensor * causal_mask,
                ggml_tensor * identity,
                ggml_tensor * diag_mask,
                        int   il);

    // returns pair of output and new state
    std::pair<ggml_tensor *, ggml_tensor *> build_delta_net_autoregressive(
                ggml_tensor * q,
                ggml_tensor * k,
                ggml_tensor * v,
                ggml_tensor * g,
                ggml_tensor * beta,
                ggml_tensor * state,
                int           il);

    ggml_tensor * build_norm_gated(
                ggml_tensor * input,
                ggml_tensor * weights,
                ggml_tensor * gate,
                        int   layer);

    // returns pair of qkv, z
    std::pair<ggml_tensor *, ggml_tensor *> build_qkvz(
                ggml_tensor * input,
                        int   il);

    const llama_model & model;
};

struct llm_build_qwen : public llm_graph_context {
    llm_build_qwen(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_refact : public llm_graph_context {
    llm_build_refact(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_rnd1 : public llm_graph_context {
    llm_build_rnd1(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_rwkv6 : public llm_build_rwkv6_base {
    llm_build_rwkv6(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_rwkv6qwen2 : public llm_build_rwkv6_base {
    llm_build_rwkv6qwen2(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_rwkv7 : public llm_build_rwkv7_base {
    llm_build_rwkv7(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_seed_oss : public llm_graph_context {
    llm_build_seed_oss(const llama_model & model, const llm_graph_params & params);
};

template <bool iswa>
struct llm_build_smallthinker : public llm_graph_context {
    llm_build_smallthinker(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_smollm3 : public llm_graph_context {
    llm_build_smollm3(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_stablelm : public llm_graph_context {
    llm_build_stablelm(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_starcoder2 : public llm_graph_context {
    llm_build_starcoder2(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_starcoder : public llm_graph_context {
    llm_build_starcoder(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_step35_iswa : public llm_graph_context {
    llm_build_step35_iswa(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_t5_dec : public llm_graph_context {
    llm_build_t5_dec(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_t5_enc : public llm_graph_context {
    llm_build_t5_enc(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_wavtokenizer_dec : public llm_graph_context {
    llm_build_wavtokenizer_dec(const llama_model & model, const llm_graph_params & params);
};

struct llm_build_xverse : public llm_graph_context {
    llm_build_xverse(const llama_model & model, const llm_graph_params & params);
};

//
// KDA recurrence shared by kimi-linear and glm-dsa (kimi-linear.cpp). cb(tensor, name, il) is a debug-name callback.
//

using llm_kda_cb = std::function<void(ggml_tensor *, const char *, int)>;

// l2_eps_in_sum: q,k are normalised as x*rsqrt(||x||^2 + eps) (fla / HF) instead of x/max(||x||, eps) (ggml_l2_norm).
// q,k [S_k, H, n_tokens, n_seqs], v [S_v, H, ...], gk [S_k, H, ...] (log decay), beta [H, 1, n_tokens, n_seqs] (raw, sigmoid applied here),
// state [S_v, S_v, H, n_seqs]; returns {output [S_v, H, n_tokens, n_seqs], new_state}
std::pair<ggml_tensor *, ggml_tensor *> llm_kda_chunking(
        ggml_context * ctx0, const llm_kda_cb & cb, float eps_norm,
        ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * gk, ggml_tensor * beta, ggml_tensor * state,
        ggml_tensor * causal_mask, ggml_tensor * identity, ggml_tensor * diag_mask, int il,
        bool l2_eps_in_sum = false);

// single-token variant of the above
std::pair<ggml_tensor *, ggml_tensor *> llm_kda_autoregressive(
        ggml_context * ctx0, const llm_kda_cb & cb, float eps_norm,
        ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * gk, ggml_tensor * beta, ggml_tensor * state, int il,
        bool l2_eps_in_sum = false,
        bool elide_trivial_cont = false); // transposes that only swap a size-1 dim with another become free reshapes (3 CONT nodes fewer, bit-identical)

// depthwise causal conv1d + SiLU for one of q/k/v (qkv = 0/1/2) with the kimi-linear conv-state layout;
// conv_states_all == nullptr skips the write-back of the new conv state
ggml_tensor * llm_kda_causal_conv1d(ggml_cgraph * gf, ggml_context * ctx0, ggml_tensor * conv_states_all, ggml_tensor * conv_state_all,
        int64_t qkv, ggml_tensor * x, ggml_tensor * proj_w, ggml_tensor * conv_w, int64_t d_conv, int64_t head_dim, int64_t n_head,
        int64_t n_seq_tokens, int64_t n_seqs, int64_t n_tokens, int64_t kv_head,
        ggml_tensor ** conv_x_out = nullptr); // optional: [d_conv - 1 + n_seq_tokens, d_inner, n_seqs] old state ++ new inputs

//
// GLM-5.3 (glm-dsa) block builders (glm-dsa.cpp). Separately callable units: the full graph (DSA attention, mHC) is Tasks 4-5.
//

struct glm_graph_ctx {
    const llama_model & model;
    ggml_context * ctx0;
    ggml_cgraph  * gf;
    // optional: names intermediates (llm_graph_context::cb); the DSA layer reports the selected token ids as "glm_dsa_topk" (TEST HOOK
    // for an eval callback: the tensor is only kept in the graph when this is set)
    const std::function<void(ggml_tensor *, const char *, int)> * cb = nullptr;
    // build_lora_mm_id of the graph context (handles LittleBit expert stacks and LoRA adapters); empty falls back to ggml_mul_mat_id
    std::function<ggml_tensor *(ggml_tensor *, ggml_tensor *, ggml_tensor *)> lora_mm_id;
    // position-only tensors shared by every DSA layer of this graph (visibility masks, tail ids, padding...); built by the first DSA
    // layer, see glm_dsa_shared in glm-dsa.cpp. Mutable: the context is passed by const reference.
    mutable std::shared_ptr<struct glm_dsa_shared> dsa_shared;
    // the caller's memory plumbing allows the split-ubatch prefill (one sequence, no speculative snapshot rows, row-range cache writes)
    bool tp_split_ok = false;
};

// optional intermediates, for tests
struct glm_kda_debug {
    ggml_tensor * qkv_conv = nullptr; // [3*d_inner, n_tokens] q|k|v after depthwise conv + SiLU
    ggml_tensor * g        = nullptr; // [head_dim, n_head, n_tokens] forget gate (log decay)
    ggml_tensor * beta     = nullptr; // [n_head, n_tokens] sigmoid(b_proj)
};

// Recurrent state of one KDA layer in the kimi-linear layout (see llm_build_kimi_linear / memory-recurrent).
// All inputs optional: a default-constructed state means "empty state, discard the new state" (single sequence from scratch).
struct glm_kda_state {
    ggml_tensor * conv_state_in   = nullptr; // [n_embd_r, n_seqs] gathered conv state; nullptr = zeros
    ggml_tensor * ssm_state_in    = nullptr; // [n_embd_s, n_seqs] gathered KDA state;  nullptr = zeros
    ggml_tensor * conv_states_all = nullptr; // write-back target for the new conv state (r_l); nullptr = no write-back
    ggml_tensor * ssm_states_all  = nullptr; // write-back target for the new KDA state (s_l);  nullptr = no write-back
    int64_t       kv_head         = 0;       // first row of the target tensors
    int64_t       n_seqs          = 1;       // sequences in u; n_tokens % n_seqs == 0
    // speculative snapshot rows (llama_memory_recurrent::get_n_spec): >= 0 = the recurrence runs token by token and the state
    // after token t (t < n_tokens - 1) is written to row spec_row0 + t of the target tensors (one sequence only); -1 = off
    int64_t       spec_row0       = -1;
    ggml_tensor * ssm_state_out   = nullptr; // [head_dim, head_dim, n_head, n_seqs] new KDA state (set by the builder)
    // set by the caller: also build conv_state_out (the new conv state in the layout of conv_state_in); needs n_seq_tokens > 8 (not the
    // fused decode conv). Used by the split-ubatch prefill, where the second half-batch starts from the first one's state.
    bool          want_state_out  = false;
    ggml_tensor * conv_state_out  = nullptr; // [n_embd_r, n_seqs]
    glm_kda_debug * dbg           = nullptr;
};

// u: [n_embd, n_tokens] (already normalized). Returns the KDA block output including o_proj: [n_embd, n_tokens].
ggml_tensor * build_glm_kda_layer(const glm_graph_ctx & ctx, int layer_idx, ggml_tensor * u, glm_kda_state * st = nullptr);

struct glm_moe_debug {
    ggml_tensor * router_logits = nullptr; // [n_expert, n_tokens] F32
    ggml_tensor * topk_idx      = nullptr; // [n_expert_used, n_tokens] I32 (sorted by biased score)
    ggml_tensor * topk_w        = nullptr; // [1, n_expert_used, n_tokens] normalised and scaled weights
    ggml_tensor * shared_out    = nullptr; // [n_embd, n_tokens]
};

// sigmoid-scored noaux_tc MoE + shared expert (layers >= n_layer_dense_lead): returns routed + shared [n_embd, n_tokens]
ggml_tensor * build_glm_moe(const glm_graph_ctx & ctx, int layer_idx, ggml_tensor * u, glm_moe_debug * dbg = nullptr);

// dense SwiGLU MLP with the GLM clamps (layers < n_layer_dense_lead): [n_embd, n_tokens]
ggml_tensor * build_glm_dense_mlp(const glm_graph_ctx & ctx, int layer_idx, ggml_tensor * u);

// GLM_DSA_MAX_PREFILL_TOKENS (cap on the UNCACHED DSA prefill window; the cached form is bounded by GLM_DSA_MAX_WINDOW_ELEMS) lives in llama-arch.h; arithmetic in glm-dsa.cpp.

// optional intermediates of the DSA layer, for tests
struct glm_dsa_debug {
    ggml_tensor * qr   = nullptr; // [n_lora_q, n_tokens]  q_a_layernorm(q_a_proj(u))
    ggml_tensor * ckv  = nullptr; // [n_lora_kv, n_tokens] kv_a_layernorm(kv_a_proj(u))  (the latent a KV cache stores)
    ggml_tensor * q    = nullptr; // [head_k, n_head, n_tokens]
    ggml_tensor * k    = nullptr; // [head_k, n_head, n_tokens]
    ggml_tensor * v    = nullptr; // [head_v, n_head, n_tokens]
    ggml_tensor * topk = nullptr; // [index_topk + pool - 1, n_tokens] I32, -1 = invalid
};

// DSA cache plumbing of one DSA layer (see the comment block above build_glm_indexer in glm-dsa.cpp for the layout).
// Passing one makes the layer a cached layer: token t of the call sits at position qpos[t], the cache holds positions 0..n_kv-1 in
// cells 0..n_kv-1 (cell index == position), and the call's own tokens are written to the cache before it is read back.
struct glm_dsa_cache {
    // store the call's [n_lora_kv, n_tokens] latent / [2*D+1, n_tokens] indexer pack; each returns a view [n, n_kv] of the cache AFTER the
    // write (a real graph dependency on the write)
    std::function<ggml_tensor *(ggml_tensor * ckv_cur)>  store_ckv;
    std::function<ggml_tensor *(ggml_tensor * pack_cur)> store_pack;
    // split-ubatch prefill: the same writes for the rows [tok0, tok0 + cur->ne[1]) of the ubatch (the index tensors are sliced); the second
    // half's write is ordered after the first one's by the shared cache tensor. Null = this plumbing cannot be split.
    std::function<ggml_tensor *(ggml_tensor * ckv_cur, int64_t tok0)>  store_ckv_at;
    std::function<ggml_tensor *(ggml_tensor * pack_cur, int64_t tok0)> store_pack_at;
    ggml_tensor * qpos = nullptr; // F32 [n_tokens]: position of each token of this call
    // the pack rows are [ik | gate | valid | pk] (3 * D + 1 wide): the pool key of a pool is stored in the row of its LAST token, so the
    // indexer reads it instead of recomputing every pool each step (glm_dsa_pool_cache_enabled; the caller sizes the cache rows)
    bool          pool_keys = false;
    int64_t       n_kv = 0;       // cells read (>= the highest position + 1; cells past it are zero or stale and never visible)
};
using glm_dsa_cache_fn = std::function<void(int layer_idx, glm_dsa_cache & cache)>;

// TEST HOOK: attention path of a cached DSA layer. 0 = auto (gather the selected latents when n_topk_width * n_tokens < n_kv, else expand
// every cached latent and mask), 1 = always gather, 2 = always expand. Both are the same math.
void glm_dsa_set_attn_mode(int mode);
// TEST HOOK: MLA weight absorption at decode (T <= 8, cached): -1 = environment default (LLAMA_GLM_DSA_ABSORB=0 disables), 0 = off, 1 = on.
void glm_dsa_set_absorb(int mode);
// TEST HOOK: MoE router graph shape: -1 = environment default (LLAMA_GLM_ROUTER_FUSION=0 disables), 0 = the old unfused-pattern graph, 1 = the Vulkan-fusable one.
void glm_set_router_fusion(int mode);
// TEST HOOK: KDA decode graph trims (free reshapes instead of CONT copies of size-1 transposes and of an already contiguous o): -1 = environment
// default (LLAMA_GLM_KDA_ELIDE_CONT=0 disables), 0 = off, 1 = on.
void glm_set_kda_elide_cont(int mode);
// fused single-token KDA step (GGML_OP_KDA_STEP): -1 = LLAMA_GLM_KDA_FUSED env (default on), 0 = graph path, 1 = fused
void glm_set_kda_fused(int mode);
// fused q/k/v causal conv + SiLU + conv state (GGML_OP_KDA_CONV, T <= 8): -1 = LLAMA_GLM_KDA_CONV_FUSED env (default on), 0 = graph path, 1 = fused
void glm_set_kda_conv_fused(int mode);
// TEST HOOK: fused sparse latent attention for cached prefill (GGML_OP_DSA_ATTN): -1 = LLAMA_GLM_DSA_SPARSE_ATTN env (default on above a minimum N,
// device permitting), 0 = dense path, 1 = fused op wherever it builds (any N > width, CPU included)
void glm_set_dsa_sparse_attn(int mode);
int64_t glm_dsa_sparse_attn_built(); // fused GGML_OP_DSA_ATTN nodes built so far (tests)
// TEST HOOK: fused indexer head reduction (GGML_OP_DSA_IDX_REDUCE): -1 = LLAMA_GLM_DSA_IDX_REDUCE env (default on, device permitting), 0 = op chain, 1 = fused op (CPU too)
void glm_set_dsa_idx_reduce(int mode);

// DSA indexer. u: [n_embd, n_tokens] normalized block input, qr: [n_lora_q, n_tokens].
// Returns I32 raw token indices [n_topk + pool - 1, n_tokens]: the selected pools expanded to pool_size tokens each (best pool first),
// then the visible tokens of the query's incomplete pool, then -1 padding. -1 marks an invalid entry and may appear anywhere.
// n_topk = 0 uses hparams.index_topk; a smaller value is a TEST HOOK that shrinks the token budget (pools selected = n_topk / pool_size).
// Single sequence from an empty state (token i has position i).
ggml_tensor * build_glm_indexer(const glm_graph_ctx & ctx, int layer_idx, ggml_tensor * u, ggml_tensor * qr, int64_t n_topk = 0);

// DSA attention block (NoPE MLA expanded to full multi-head, sparse mask from the indexer). Returns [n_embd, n_tokens] including o_proj.
// n_topk: see build_glm_indexer.
// cache: nullptr = uncached (single sequence from position 0, whole prompt in this call); else the cached form (glm_dsa_cache).
ggml_tensor * build_glm_dsa_layer(const glm_graph_ctx & ctx, int layer_idx, ggml_tensor * u, glm_dsa_debug * dbg = nullptr, int64_t n_topk = 0,
        const glm_dsa_cache * cache = nullptr);

// mHC residual (HF Glm5NextTextHyperConnection). X is the hc_mult-stream state [n_embd, hc_mult, n_tokens] (stream-major, as HF's
// [S, hc_mult, hidden]). fn [hc_mult*n_embd, (2+hc_mult)*hc_mult], base [(2+hc_mult)*hc_mult], scale [3] (pre, post, comb).
struct glm_mhc_weights {
    ggml_tensor * u;    // [n_embd, n_tokens] sum_n pre[n] * X[:, n]; the block's own RMSNorm is the CALLER's job (HF applies it after the collapse)
    ggml_tensor * post; // [hc_mult, n_tokens]
    ggml_tensor * pre;  // [hc_mult, n_tokens] collapse weights (exposed for tests)
    ggml_tensor * C;    // [hc_mult (j), hc_mult (i), n_tokens]: element C[i, j] of HF's comb matrix at ne0 = j, ne1 = i. Rows and columns both sum to ~1
    ggml_tensor * packed = nullptr; // fused path only: the GGML_OP_MHC_PRE result (u, then per token pre, post, C), input of ggml_mhc_post
};
// Fused (GGML_OP_MHC_PRE) unless the environment sets LLAMA_GLM_MHC_FUSED=0; read at every call, so one process can build both.
bool glm_mhc_fused_enabled();
// fn_split: optional chunk-major copy of fn (layer.hc_*_fn_split) for the split-K T = 1 mat-vec of the fused path
glm_mhc_weights build_glm_mhc_pre(const glm_graph_ctx & ctx, ggml_tensor * X, ggml_tensor * fn, ggml_tensor * base, ggml_tensor * scale, ggml_tensor * fn_split = nullptr);
// split-K mHC mat-vec: -1 = LLAMA_GLM_MHC_SPLITK env (default 4 chunks), 0 = single mat-vec, 1 = on (when the split weights exist)
void glm_set_mhc_splitk(int mode);
// TEST HOOK: share the position-only DSA indexer tensors across layers (default on; env LLAMA_GLM_DSA_SHARED=0 = off). -1 = env.
void glm_set_dsa_shared(int mode);
// TEST HOOK: fuse the clamped SwiGLU (CLAMP, CLAMP, SILU, MUL) into one GGML_GLU_OP_SWIGLU_LIMIT (default on; env LLAMA_GLM_SWIGLU_FUSED=0). -1 = env.
void glm_set_swiglu_fused(int mode);
// TEST HOOK: fold the KDA forget-gate chain (ADD, MUL, NEG, SIGMOID, SCALE) into the KDA_STEP op (default on; env LLAMA_GLM_KDA_GATE_FUSED=0). -1 = env.
void glm_set_kda_gate_fused(int mode);
// the two explicit forms; the unrolled one is the reference graph of ~230 small ggml ops
glm_mhc_weights build_glm_mhc_pre_unrolled(const glm_graph_ctx & ctx, ggml_tensor * X, ggml_tensor * fn, ggml_tensor * base, ggml_tensor * scale);
glm_mhc_weights build_glm_mhc_pre_fused(const glm_graph_ctx & ctx, ggml_tensor * X, ggml_tensor * fn, ggml_tensor * base, ggml_tensor * scale, ggml_tensor * fn_split = nullptr);

// X'[:, j] = post[j] * a + sum_i C[i, j] * X[:, i]; a: [n_embd, n_tokens] block output. Returns [n_embd, hc_mult, n_tokens].
ggml_tensor * build_glm_mhc_post(const glm_graph_ctx & ctx, ggml_tensor * X, ggml_tensor * a, ggml_tensor * post, ggml_tensor * C);
// same, from build_glm_mhc_pre's result: GGML_OP_MHC_POST when w.packed is set, else the unrolled graph above
ggml_tensor * build_glm_mhc_post(const glm_graph_ctx & ctx, ggml_tensor * X, ggml_tensor * a, const glm_mhc_weights & w);

// hyper-connection head: unweighted mean over the streams -> [n_embd, n_tokens]. The caller applies output_norm and the lm head.
ggml_tensor * build_glm_hc_head(const glm_graph_ctx & ctx, ggml_tensor * X);

// Full GLM-5.3 forward. inp_embd: [n_embd, n_tokens] F32 token embeddings; the function expands them to
// hc_mult identical streams, runs every layer (mHC -> attn_norm -> KDA or DSA block -> mHC, mHC -> ffn_norm -> dense MLP or MoE -> mHC),
// then hc_head (mean over the streams) -> output_norm -> lm head. inp_out_ids (optional, I32) selects the rows that get logits.
// kda_state(il, st) fills the recurrent-state plumbing of KDA layer il (null = empty state, nothing written back).
// Without dsa_cache the DSA layers have no cache: the call must hold the whole sequence from position 0 (GLM_DSA_MAX_PREFILL_TOKENS);
// with it, ubatches continue the sequence (the KDA state is carried by kda_state).
// Returns the logits [n_vocab, n_out]; dbg->hidden is the output_norm result [n_embd, n_out].
struct glm_model_debug {
    ggml_tensor * hidden          = nullptr; // [n_embd, n_out] output_norm(hc_head(streams)), what lm_head consumes
    ggml_tensor * hidden_pre_norm = nullptr; // [n_embd, n_out] hc_head(streams) before output_norm (the MTP head's h input)
};
using glm_kda_state_fn = std::function<void(int layer_idx, glm_kda_state & st)>;
// dsa_cache(il, c) fills the cache plumbing of DSA layer il (null = uncached layers: the whole prompt in one call).
ggml_tensor * build_glm_model_graph(const glm_graph_ctx & ctx, ggml_tensor * inp_embd, ggml_tensor * inp_out_ids,
        const glm_kda_state_fn & kda_state = nullptr, glm_model_debug * dbg = nullptr, const glm_dsa_cache_fn & dsa_cache = nullptr);

// GLM-5.3 MTP head (one NextN layer il): tok_embd = embeddings of t_{i+1} [n_embd, T], h = main-model hidden h_i [n_embd, T] (pre
// output_norm); returns logits of t_{i+2} for the inp_out_ids rows and, in *hidden_out, the block output of those rows (for chaining).
ggml_tensor * build_glm_mtp_head(const glm_graph_ctx & ctx, int il, ggml_tensor * tok_embd, ggml_tensor * h, ggml_tensor * inp_out_ids,
        const glm_dsa_cache * cache, ggml_tensor ** hidden_out = nullptr);

// graph context wiring build_glm_model_graph into the model: token embedding, hybrid memory (recurrent KDA state + DSA cache), outputs.
struct llm_build_glm_dsa : public llm_graph_context_mamba {
    llm_build_glm_dsa(const llama_model & model, const llm_graph_params & params);

    const llama_model & model;
};

//
// DeepSeek V4 Flash (deepseek4.cpp) block builders. Separately callable units; the full graph is a later task.
//

// Task 15 fusions: a bit mask, every bit has its own kill switch. LLAMA_DSV4_FUSED=0 turns all of them off (the Task 13 graph);
// LLAMA_DSV4_FUSE_<NAME>=0 turns one off. Read once per graph build, identical on every rank.
enum {
    DSV4_FUSE_SWIGLU   = 1,    // GLU swiglu_limit node instead of clamp / clamp / silu / mul (routed and shared expert)
    DSV4_FUSE_MOESUM   = 2,    // one weighted-sum node over the routed experts instead of mul + n_used views + adds
    DSV4_FUSE_HADAMARD = 4,    // the indexer's Hadamard rotation as ONE GGML_OP_FWHT node instead of the 7-stage butterfly (widths >= 32)
    DSV4_FUSE_VIEWS    = 8,    // no ggml_cont of the strided tail / nope views around the tail RoPE (ROPE and CONCAT read strided rows)
    DSV4_FUSE_IDXSCORE = 16,   // Task 15B: ONE GGML_OP_DSV4_IDX_SCORE node (relu(q.k) head-weighted sum + mask) instead of mul_mat / relu / mul / permute-cont / sum_rows / add over [n_vis, n_head, T]
    DSV4_FUSE_TOPK     = 32,   // Task 15B: ONE GGML_OP_DSV4_TOPK node (sorted, lowest-index ties) instead of the full argsort of the n_vis columns + a view
    DSV4_FUSE_ALL      = 63,
};
const int DSV4_FUSE_COUNT = 6;
const char * const DSV4_FUSE_NAMES[] = { "SWIGLU", "MOESUM", "HADAMARD", "VIEWS", "IDXSCORE", "TOPK" };
// `fused_env` = value of LLAMA_DSV4_FUSED, `item_env(i)` = value of LLAMA_DSV4_FUSE_<name of bit i>; nullptr = unset. "0" disables, anything else keeps.
int dsv4_fuse_parse(const char * fused_env, const char * const * item_env);
// the environment's mask (reads the variables)
int dsv4_fuse_from_env();

struct dsv4_graph_ctx {
    const llama_model & model;
    ggml_context * ctx0;
    ggml_cgraph  * gf;
    // true: one GGML_OP_MHC_PRE / GGML_OP_MHC_POST node pair (shared with glm-dsa) instead of the ~230-node plain graph
    bool fused_mhc = true;
    // tensor parallelism (null = single process): the attention output (row-parallel wo_b) and the MoE sum (routed + shared, split on ff) are partial sums
    // that are all-reduced per layer, and the vocab-split logits are all-gathered to rank 0. Every other op is replicated and runs on every rank.
    struct tp_graph_state * tp = nullptr;
    // expert parallelism (training, src/llama-ep.h; null = every expert is local): the routed experts of the model are this rank's shard, the tokens travel to their owners
    // (all-to-all) and back. Mutually exclusive with `tp`.
    struct ep_state * ep = nullptr;
    // activation-quantization simulation of the reference (model.py applies act_quant / fp4_act_quant IN PLACE to the KV nope dims, the compressed entries and the
    // indexer q / keys; the checkpoint is quantization-aware trained): a DSV4_ACT_SIM_* bit mask. -1 (default) = dsv4_act_sim_from_env(): the model's behaviour is
    // fp8 + fp4 ON; LLAMA_DSV4_ACT_SIM=none|fp8|fp4|fp8+fp4 is the kill switch. Read once per graph build; a pure function of (env, model), identical on every rank.
    int act_sim = -1;
    // DSV4_FUSE_* mask; -1 (default) = dsv4_fuse_from_env(). Resolved once per model graph build (build_dsv4_model_graph).
    int fuse = -1;
    // TEST ONLY (Task 14 sensitivity mutation): 0 = off, 1 / 2 = skip all-reduce #1 (attention) / #2 (MoE) in every layer; -1 (default) = resolved from the environment
    // (dsv4_test_skip_ar_parse). Never set by production code.
    int test_skip_ar = -1;
    // MEASUREMENT ONLY (Task 23A, LLAMA_DSV4_EXPERT_LOG=1 on rank 0): when set, build_dsv4_moe appends each layer's selected-expert ids (a contiguous
    // I32 [n_used, T] copy) so the context can log the distinct experts per layer of every ubatch. Null in production: no extra node.
    std::vector<std::pair<int, ggml_tensor *>> * moe_idx = nullptr;
    // TRAINING (LoRA, Phase 1): the graph is built for backward. Every fused op without a backward is replaced by its plain equivalent (fuse mask 0, fused_mhc off, whatever the
    // environment says), the attention reads no ring state (the whole sequence is one ubatch from position 0: window keys are the ubatch's own rows, compressed entries come from
    // the compressor output directly), the router weights are gathered through a differentiable one-hot, and build_dsv4_model_graph needs only the per-layer INPUT tensors of
    // dsv4_train_make_inputs() in `states`, never a memory object.
    bool training = false;
    // build_lora_mm of the graph context: y = W x + the adapters' B A x for the weight W. Empty: a plain ggml_mul_mat (no adapter attached).
    std::function<ggml_tensor *(ggml_tensor * w, ggml_tensor * x)> lora_mm;
    // build_lora_mm_id of the graph context: y = mul_mat_id(W, x, ids) + the adapters' B A x (an adapter on a routed-expert tensor is shared by all experts). Empty: a plain mul_mat_id.
    std::function<ggml_tensor *(ggml_tensor * w, ggml_tensor * x, ggml_tensor * ids)> lora_mm_id;
};

enum { DSV4_ACT_SIM_FP8 = 1, DSV4_ACT_SIM_FP4 = 2 };
// LLAMA_DSV4_ACT_SIM: unset / "" / "fp8+fp4" -> both (the default); "none" -> 0; "fp8" -> FP8; "fp4" -> FP4 (tests); anything else throws (a typo must not silently
// change the numerics). `value` is the environment value (nullptr = unset).
int dsv4_act_sim_parse(const char * value);
// LLAMA_DSV4_TEST_SKIP_AR (unset / "" / "0" -> 0; "1" / "2" -> that all-reduce is skipped). It is a test-only mutation hook: a value other than 0 is REJECTED (throws) unless
// LLAMA_DSV4_TEST_ONLY is set to a non-empty value (`test_only`), and a value that is not 0 / 1 / 2 throws. Must be identical on every rank (checked at the bring-up).
int dsv4_test_skip_ar_parse(const char * skip, const char * test_only);
int dsv4_test_skip_ar_resolved();   // from this process's environment
int dsv4_act_sim_mode(const dsv4_graph_ctx & g);   // g.act_sim when >= 0, else the environment
const char * dsv4_act_sim_name(int mode);          // the resolved mask as the canonical value: none | fp8 | fp4 | fp8+fp4
// block sizes of the simulations: fp8 over the nope dims (64, or the gcd with 64 when the width is not a multiple of it: tiny test models), fp4 over the indexer rows
constexpr int DSV4_FP4_BLOCK = 32;
int dsv4_fp8_block(int64_t nope_width);

// one mHC mix: fn [hc*n_embd, (2+hc)*hc] (ggml order, ne0 = input), base [(2+hc)*hc] (hc_head: [hc]), scale [3] (hc_head: [1])
struct dsv4_hc_weights {
    ggml_tensor * fn    = nullptr;
    ggml_tensor * base  = nullptr;
    ggml_tensor * scale = nullptr;
};

// result of the collapse. x: [n_embd, n_tokens] (the caller applies attn_norm / ffn_norm), post: [hc, n_tokens],
// comb: [hc (j), hc (i), n_tokens] (element comb[i, j] of the reference at ne0 = j, ne1 = i; columns sum to 1, rows to ~1).
struct dsv4_hc {
    ggml_tensor * x    = nullptr;
    ggml_tensor * pre  = nullptr;   // V4.1 pipelined mHC: [hc, n_tokens] pre mix yielded for the NEXT sublayer
    ggml_tensor * post = nullptr;
    ggml_tensor * comb = nullptr;
    ggml_tensor * packed = nullptr; // fused path only: the GGML_OP_MHC_PRE result, input of ggml_mhc_post
};

// the indexer's Hadamard rotation of x [d, ...] exactly as the graph builds it (one FWHT node when DSV4_FUSE_HADAMARD, else the butterfly); for tests
ggml_tensor * dsv4_hadamard_probe(const dsv4_graph_ctx & g, ggml_tensor * x);

// the RoPE of one layer class (ratio 0: no YaRN, rope_theta; 4 / 128: compress_rope_theta + YaRN) applied to x [n_rot, n_head, n_tokens]; for tests
ggml_tensor * dsv4_rope_probe(ggml_context * ctx0, ggml_tensor * x, ggml_tensor * pos, const llama_hparams & hp, uint32_t ratio);

// X: [n_embd, hc, n_tokens] contiguous F32 residual streams. il is for diagnostics only (the weights come in w).
dsv4_hc build_dsv4_hc_pre(const dsv4_graph_ctx & g, int il, ggml_tensor * X, const dsv4_hc_weights & w);
// returns [n_embd, hc, n_tokens]: post[j] * sub_out + sum_i comb[i, j] * X[:, i]. sub_out: [n_embd, n_tokens]
ggml_tensor * build_dsv4_hc_post(const dsv4_graph_ctx & g, ggml_tensor * sub_out, ggml_tensor * X, const dsv4_hc & h);
// final head mix (no Sinkhorn): fn [hc*n_embd, hc], base [hc], scale [1]. Returns [n_embd, n_tokens]; the caller applies the output norm.
ggml_tensor * build_dsv4_hc_head(const dsv4_graph_ctx & g, ggml_tensor * X, const dsv4_hc_weights & w);
// V4.1 pipelined mHC collapse: sum_n pre_mix[n, t] * X[:, n, t] -> [n_embd, T]. pre_mix == nullptr means initial one-hot [1, 0, ..., 0] (slice 0).
ggml_tensor * build_dsv4_hc_collapse(ggml_context * ctx0, ggml_tensor * X, ggml_tensor * pre_mix);
// V4.1 Engram layer: lookup hash_ids in engram_embed (+ TP mask & allreduce), wkv, normalized dot product + signed-sqrt sigmoid gate + add to X.
ggml_tensor * build_dsv4_engram(const dsv4_graph_ctx & g, int il, ggml_tensor * X, ggml_tensor * hash_ids, ggml_tensor * tp_mask = nullptr);
// x * rsqrt(mean(x^2) + hparams.f_norm_rms_eps) * weight (attn_norm, ffn_norm, q/kv norms, output norm)
ggml_tensor * build_dsv4_norm(const dsv4_graph_ctx & g, ggml_tensor * x, ggml_tensor * weight);

// ---- DeepSeek V4 Compressor / Indexer (compressed layers, ratio 4 and 128) ----
//
// Compressed entry b pools the tokens of block b (positions b*ratio .. b*ratio+ratio-1; ratio 4 also pools the previous block's other channel
// half, "overlap", model.py:285-383). Entries are POSITION ADDRESSED: entry b lives in column b of `out`, so nothing depends on how the
// prompt was cut into ubatches. A block that is still incomplete is held, as its raw rows, in `ring` until its last token arrives.
//
// ring  [2*coff*d, coff*ratio]: slot (p % (coff*ratio)) holds position p's kv (coff*d rows) then its score + ape[p % ratio] (coff*d rows).
//       coff = 2 for ratio 4, else 1. It always holds the last coff*ratio positions (the previous block and the open block for ratio 4).
// out   [d, n_comp_max + 1]: pooled, normed, roped entries; column n_comp_max is a scratch column for the unused block slots of a ubatch.
//       Memory: (n_ctx / ratio + 1) * d * 4 bytes per layer (F32): 128 MiB at 256k context for a ratio-4 main compressor (d = 512), 4 MiB
//       for ratio 128, 16 MiB for the indexer's (d = 128).
// The graph attends the compressed entries it reads from the result of its own set_rows write (a true data dependency, no ordering by luck).
struct dsv4_comp_state {
    int64_t       ratio      = 0;
    int64_t       head_dim   = 0;    // d
    int64_t       n_comp_max = 0;
    ggml_tensor * ring       = nullptr;   // persistent, zero-initialised
    ggml_tensor * out        = nullptr;   // persistent, zero-initialised
    ggml_tensor * written    = nullptr;   // set by build_dsv4_compressor: the set_rows result (a view of `out`) later readers must use
};

// Per-ubatch inputs of a compressed layer (ubatch of n tokens at positions pos0 .. pos0 + n - 1). Shapes only depend on (ratio, n):
// nb = ceil(n / ratio) block slots, rows = coff * ratio. Unused block slots gather ring slot 0 (finite) and write the scratch column.
struct dsv4_comp_inputs {
    ggml_tensor * pos        = nullptr;   // I32 [n]            absolute positions of the ubatch (the layer's `pos`; set by build_dsv4_attn_layer)
    ggml_tensor * ape_idx    = nullptr;   // I32 [n]            p % ratio
    ggml_tensor * gather_idx = nullptr;   // I32 [rows * nb]    row k of block slot j -> column of [ring (rows) ; ubatch (n)]
    ggml_tensor * pool_mask  = nullptr;   // F32 [rows, nb]     additive on the pooling logits: -inf for positions before 0 (block 0 overlap half)
    ggml_tensor * comp_pos   = nullptr;   // I32 [nb]           position of the first token of the block (RoPE of the entry)
    ggml_tensor * write_idx  = nullptr;   // I64 [nb]           entry index b, scratch column for unused slots
    ggml_tensor * ring_idx   = nullptr;   // I64 [min(n, rows)] ring slot of each of the LAST min(n, rows) tokens
    ggml_tensor * vis_mask   = nullptr;   // F32 [n_vis, n]     additive: 0 when entry s is complete at the query's position ((q + 1) / ratio > s), else -inf
    ggml_tensor * vis_len    = nullptr;   // I32 [n]            V4.1 candidate blocks: exact (q + 1) / ratio per query
    int64_t       n_vis      = 0;         // WIDTH of the entry view and of vis_mask: the entries complete after this ubatch, (pos0 + n) / ratio (0: no compressed
                                              // entry exists yet), or the bucket >= that of the graph-shape contract (columns >= the complete entries are -inf in vis_mask)
};

struct dsv4_comp_host_inputs {
    int64_t nb = 0, rows = 0, n_vis = 0, ring_cap = 0;
    int64_t n_pad = 0;   // width of the entry view / vis_mask the graph uses: n_vis, or the bucket the caller asked for (>= n_vis)
    std::vector<int32_t> ape_idx, gather_idx, comp_pos, vis_len;
    std::vector<float>   pool_mask, vis_mask;
    std::vector<int64_t> write_idx, ring_idx;
};
// ring_cap (0: rows): capacity of the Compressor ring, >= rows. Position p lives at slot p % ring_cap, so a ring of rows + R slots keeps the last R
// positions beyond the pooling window (the V4 memory class uses that for exact rollback, see llama-memory-dsv4.h).
// n_pad (0: exact, = the number of complete entries): width of vis_mask and of the entry view the graph reads, a bucket >= n_vis (the extra columns are -inf in
// vis_mask). The model graph passes dsv4_vis_pad() so the shape depends on the bucket, not on pos0 (see below).
dsv4_comp_host_inputs dsv4_comp_make_inputs(int64_t ratio, int64_t n_comp_max, int64_t pos0, int64_t n, int64_t ring_cap = 0, int64_t n_pad = 0);

// ---- graph-shape contract ----
// The shape of the per-ubatch graph is a deterministic function of (n, pos0 only through the buckets below): every TP rank builds the identical graph and a
// backend's command reuse survives until a bucket boundary. The compressed entries a layer reads are padded to
//     dsv4_vis_pad = 0 if n_vis == 0 (no compressed branch), else min(n_comp_max, max(min_bucket, next_pow2(n_vis))),     n_vis = (pos0 + n) / ratio,
// with min_bucket = next_pow2(index_topk) for the ratio-4 class (so the indexer's k = min(topk, width) is the constant min(topk, n_comp_max)) and
// DSV4_VIS_MIN_BUCKET for ratio 128. The padded columns are masked (-inf additive) and hold finite entries, so they contribute exactly 0.
static constexpr int64_t DSV4_VIS_MIN_BUCKET = 16;   // smallest padded width of the ratio-128 class
int64_t dsv4_vis_min_bucket(uint32_t ratio, int64_t n_topk);
int64_t dsv4_vis_pad(int64_t n_vis, int64_t n_comp_max, int64_t min_bucket);
// TEST-ONLY hook (never call it in production code): false = exact legacy shapes (width = n_vis, k = min(topk, n_vis), no compressed branch while n_vis == 0). Default true.
void dsv4_set_vis_padding(bool on);
bool dsv4_vis_padding();
// the shape-determining part of a ubatch's graph: the ubatch size and the padded width of each compressed class (index 0: ratio 4, 1: ratio 128)
struct dsv4_graph_key {
    int64_t n = 0;
    int64_t pad[2] = { 0, 0 };
    bool operator==(const dsv4_graph_key & o) const { return n == o.n && pad[0] == o.pad[0] && pad[1] == o.pad[1]; }
    bool operator!=(const dsv4_graph_key & o) const { return !(*this == o); }
};
// Several sequences in one ubatch (Task 25A): the shape of the graph is the list of (slot, rows, padded entry widths) of its sequences, in row order (the slot is part of it:
// the graph's views of the persistent tensors are at the slot's offset). A one-sequence ubatch of slot 0 is the dsv4_graph_key above and nothing else.
struct dsv4_graph_group_key {
    int32_t slot = 0;
    dsv4_graph_key key;
    bool operator==(const dsv4_graph_group_key & o) const { return slot == o.slot && key == o.key; }
};
// comp_max4 / comp_max128: entry capacity of each class (0: no layer of that class); everything else is a function of (pos0, n)
dsv4_graph_key dsv4_graph_key_of(int64_t pos0, int64_t n, int64_t comp_max4, int64_t comp_max128, int64_t n_topk);

// ---- DeepSeek V4 attention (window-only layers, and compressed layers through the Compressor / Indexer above) ----
//
// State of ONE attention layer across ubatches. The window ring holds K == V of the single KV head (post kv_norm, post RoPE) of the last
// n_window positions at slot (position % n_window): 128 in production, 16 in the tiny tests so it wraps. The graph attends over
// [ring (n_window slots) ; the ubatch's own kv (n_tokens)] under `mask`, then writes the ubatch into the ring with GGML_OP_SET_ROWS.
// The per-ubatch inputs are produced on the host by dsv4_attn_make_inputs() and uploaded by the caller before compute.
// Several sequences in one ubatch, BATCHED attention core (Task 25B, design build tasks B3 / B4; the default for n_seq_max > 1, LLAMA_DSV4_MS_UNROLLED=1 keeps the
// per-sequence unrolled core of Task 25A). The B sequences of the ubatch are padded to Tmax rows each: query / key / value tensors carry a trailing [.., Tmax, B] layout, the
// persistent slabs ([.., cap, n_seq_max], the slot as the last dimension) are read through host-built row indices (slot * cap + row), so the graph's node count does not
// depend on B and the slots of a ubatch need not be adjacent. Every index tensor is a per-ubatch input shared by all layers; one set per ratio class (index 0: ratio 4,
// 1: ratio 128). Padded rows (t >= n of their sequence) read their sequence's first row, attend one key, and are never unpacked or written.
struct dsv4_batch_class_inputs {
    int64_t       ratio = 0;
    int64_t       n_pad = 0;                // padded entry width (the max of the sequences' dsv4_vis_pad); 0 = no compressed branch in this ubatch
    int64_t       nb    = 0;                // block slots of all sequences, sum of ceil(n_s / ratio)
    ggml_tensor * ape_idx     = nullptr;    // I32 [T]                    p % ratio of every packed row
    ggml_tensor * ring_gather = nullptr;    // I32 [cap * B]              row of the flat ring slab [2cd, cap * n_seq_max]: slot_b * cap + r
    ggml_tensor * gather_idx  = nullptr;    // I32 [rows * nb]            row of X = [gathered rings (cap * B) ; packed new rows (T)]
    ggml_tensor * pool_mask   = nullptr;    // F32 [rows, nb]
    ggml_tensor * comp_pos    = nullptr;    // I32 [nb]
    ggml_tensor * write_idx   = nullptr;    // I64 [nb]                   row of the flat entry slab [d, (n_comp_max + 1) * n_seq_max] (slot_b * (n_comp_max + 1) + entry, scratch column per slot)
    ggml_tensor * ring_src    = nullptr;    // I32 [n_ring]               row of X holding each ring write
    ggml_tensor * ring_dst    = nullptr;    // I64 [n_ring]               row of the flat ring slab
    ggml_tensor * vis_mask    = nullptr;    // F32 [n_pad, Tmax * B]      (null when n_pad == 0)
    ggml_tensor * vis_len     = nullptr;    // I32 [Tmax * B]             V4.1 candidate blocks: exact (q + 1) / ratio per padded row
    ggml_tensor * ent_gather  = nullptr;    // I32 [n_pad * B]            row of the flat entry slab: slot_b * (n_comp_max + 1) + j (dense ratio-128 keys; the plain indexer's keys)
    ggml_tensor * ent_off     = nullptr;    // F32 [1, Tmax * B]          slot_b * (n_comp_max + 1) of each padded row (the ratio-4 top-k -> slab row offset)
    ggml_tensor * slots       = nullptr;    // I32 [B]                    slot of each sequence (the batched indexer score op)
};

struct dsv4_batch_inputs {
    int64_t       B = 0, Tmax = 0;
    ggml_tensor * pack_idx   = nullptr;     // I32 [Tmax * B]             packed row of each padded row
    ggml_tensor * unpack_idx = nullptr;     // I32 [T]                    padded row (b * Tmax + t) of each packed row
    ggml_tensor * win_gather = nullptr;     // I32 [W * B]                row of the flat window slab [hd, W * n_seq_max]
    ggml_tensor * win_mask   = nullptr;     // F32 [W + Tmax, Tmax * B]   per sequence, keys [its ring ; its padded rows]
    ggml_tensor * win_src    = nullptr;     // I32 [n_win]                row of the flat keys [hd, (W + Tmax) * B] holding each ring write
    ggml_tensor * win_dst    = nullptr;     // I64 [n_win]                row of the flat window slab
    dsv4_batch_class_inputs cls[2];
};

// Host side of dsv4_batch_inputs for one ubatch: the sequences (row ranges, slots, positions) and the static geometry. Pure function (the graph-shape contract: the shapes
// are a function of B, the row counts and the padded widths only, never of the slots or of the positions inside a bucket).
struct dsv4_batch_class_geo {
    int64_t ratio = 0, n_comp_max = 0, ring_cap = 0, n_topk = 0;
};
struct dsv4_batch_host_class {
    int64_t n_pad = 0, nb = 0, rows = 0;
    std::vector<int32_t> ape_idx, ring_gather, gather_idx, comp_pos, ring_src, ent_gather, slots, vis_len;
    std::vector<float>   pool_mask, vis_mask, ent_off;
    std::vector<int64_t> write_idx, ring_dst;
};
struct dsv4_batch_host_inputs {
    int64_t B = 0, Tmax = 0, T = 0;
    std::vector<int32_t> pack_idx, unpack_idx, win_gather, win_src, pos, neg_pos;
    std::vector<float>   win_mask;
    std::vector<int64_t> win_dst;
    std::vector<dsv4_batch_host_class> cls;   // one per geometry class, same order
};
struct dsv4_seq_group;
dsv4_batch_host_inputs dsv4_batch_make_inputs(const std::vector<dsv4_seq_group> & groups, int64_t win, int64_t win_cap, const std::vector<dsv4_batch_class_geo> & classes);

struct dsv4_attn_state {
    int64_t       n_window = 0;
    ggml_tensor * win_kv   = nullptr;   // [head_dim, n_window] F32, persistent, zero-initialised, written by the graph

    // per-ubatch inputs (n = n_tokens of the ubatch)
    ggml_tensor * pos      = nullptr;   // I32 [n]            absolute positions (RoPE of q and kv)
    ggml_tensor * neg_pos  = nullptr;   // I32 [n]            -pos (inverse RoPE of the attention output)
    ggml_tensor * mask     = nullptr;   // F32 [n_window + n, n]  additive: 0 attend, -inf not (key order: ring slots, then the ubatch)
    ggml_tensor * ring_idx = nullptr;   // I64 [min(n, n_window)] ring slot of each of the LAST min(n, n_window) tokens of the ubatch

    // ---- Compressed layers (ratio 4 / 128); all null / empty for ratio-0 layers ----
    dsv4_comp_inputs comp_in;   // per-ubatch inputs shared by the layer's compressors and the indexer (host: dsv4_comp_make_inputs)
    dsv4_comp_state  comp;      // the layer's Compressor (head_dim rows, attended in addition to the window)
    dsv4_comp_state  idx;       // the Indexer's own Compressor (index_head_dim rows, ratio 4 only)
    int64_t          n_topk = 0;  // Indexer top-k setting (index_topk, 512 in the model); the graph uses min(n_topk, n_vis)
    ggml_tensor *    dbg_topk = nullptr;  // OUT: the indexer's selection of this ubatch (I32 [k, T], best first), set by build_dsv4_attn_layer for a ratio-4 layer that has entries; read only by the dump hook

    // ---- several sequences in one ubatch (Task 25A) ----
    // Empty: the ubatch is ONE sequence and everything above is its state (the single-sequence graph). Otherwise the ubatch's rows are the concatenation of the sequences in
    // `groups` (row ranges): the per-row inputs pos / neg_pos are [T] over all rows, win_kv / comp.* / idx.* above are the persistent tensors of ALL slots (3-D, the slot as the
    // last dimension) and each group reads / writes its own slot through views. Each group has its own mask / ring / compressor inputs (comp_in.pos is unused: the layer
    // slices `pos`). Only the attention core is per sequence; everything row-wise runs on the packed rows.
    struct group_t {
        int32_t       slot = 0;
        int64_t       row0 = 0, n = 0;        // rows [row0, row0 + n) of the ubatch
        ggml_tensor * mask = nullptr;         // F32 [n_window + n, n]
        ggml_tensor * ring_idx = nullptr;     // I64 [min(n, n_window)]
        dsv4_comp_inputs comp_in;             // this sequence's compressor inputs of the layer's class
    };
    std::vector<group_t> groups;
    // non-null: the batched core (Task 25B) over the sequences described there; `groups` is then empty. pos / neg_pos stay the packed per-row inputs.
    const dsv4_batch_inputs * batch = nullptr;
};

// host-side per-ubatch inputs of dsv4_attn_state for tokens at absolute positions pos0 .. pos0 + n - 1 (position p lives in ring slot p % win;
// before this ubatch the ring holds the positions max(0, pos0 - win) .. pos0 - 1). Query q attends the keys with q - win < p <= q.
struct dsv4_attn_host_inputs {
    std::vector<int32_t> pos, neg_pos;
    std::vector<float>   mask;       // [win + n][n], ne0 fastest
    std::vector<int64_t> ring_idx;   // [min(n, win)]
};
// cap (0: win): capacity of the ring (slot of position p = p % cap, cap >= win); the attended window stays `win` (the mask), keys are [cap ring slots ; n].
dsv4_attn_host_inputs dsv4_attn_make_inputs(int64_t win, int64_t pos0, int64_t n, int64_t cap = 0);

// ---- training graph inputs (dsv4_graph_ctx::training) ----
// The training graph is stateless: ONE sequence, positions 0 .. n - 1, the whole sequence in one ubatch. Its per-layer inputs are
//   pos / neg_pos  I32 [n]           RoPE positions and their negatives
//   mask           F32 [n, n]        window attention: query t attends the keys t - win < j <= t (the keys are the ubatch's own rows; there is no ring)
//   comp_in        (compressed layers) the compressor / indexer inputs of dsv4_comp_make_inputs, cut to the n / ratio COMPLETE blocks, gather indices pointing into the
//                  ubatch rows themselves: ape_idx I32 [n], gather_idx I32 [rows * nb], pool_mask F32 [rows, nb], comp_pos I32 [nb], vis_mask F32 [nb, n], n_vis = nb
// All layers of one ratio class share one set (like the inference graph), so this is 4 + 2 * 5 tensors for the model, not per layer.
struct dsv4_train_inputs {
    struct cls_t {
        int64_t       ratio = 0, n_vis = 0;
        ggml_tensor * ape_idx = nullptr, * gather_idx = nullptr, * pool_mask = nullptr, * comp_pos = nullptr, * vis_mask = nullptr;
    };
    ggml_tensor * pos = nullptr, * neg_pos = nullptr, * mask = nullptr;
    cls_t cls[2];   // 0: ratio 4, 1: ratio 128 (ratio == 0: the class has no layer in the model or no complete block in n tokens)
};
struct dsv4_train_host_inputs {
    std::vector<int32_t> pos, neg_pos;
    std::vector<float>   mask;                                    // [n][n]
    struct cls_t {
        int64_t n_vis = 0;
        std::vector<int32_t> ape_idx, gather_idx, comp_pos;
        std::vector<float>   pool_mask, vis_mask;
    } cls[2];
};
dsv4_train_host_inputs dsv4_train_make_host_inputs(const llama_hparams & hp, int64_t n);
// creates the input tensors in ctx0 (marked as inputs) and points states[il] (il < hp.n_layer) at them; states[il].win_kv / comp.ring / comp.out stay null
dsv4_train_inputs dsv4_train_make_inputs(ggml_context * ctx0, const llama_hparams & hp, int64_t n, dsv4_attn_state * states);
// the routed-expert weights picked from the router scores (scores [n_expert, T], idx [n_used, T] I32 -> [n_used, T]); training: a form with a gradient (see the definition)
ggml_tensor * dsv4_router_pick(ggml_context * ctx0, ggml_tensor * scores, ggml_tensor * idx, bool training);
// fills the tensors of dsv4_train_make_inputs (after allocation)
void dsv4_train_upload(const dsv4_train_inputs & in, const llama_hparams & hp, int64_t n);

// u: [n_embd, n_tokens] normed attention input (attn_norm applied by the caller). Returns [n_embd, n_tokens] (the block's attention output,
// before hc_post). Window-only (compress ratio 0) layers: hparams.n_rot RoPE dims at hparams.rope_freq_base_train, no YaRN.
// Also adds the ring write to g.gf (after the returned tensor's subgraph).
struct dsv4_v41_shared_attn;
ggml_tensor * build_dsv4_attn_layer(const dsv4_graph_ctx & g, int il, ggml_tensor * u, dsv4_attn_state * st, dsv4_v41_shared_attn * shared = nullptr);

// Compressor for the layer's tokens u [n_embd, n_tokens]: pools every completed block into st->out (set_rows into the persistent array,
// ring updated as well) and returns the set_rows result (st->written). indexer_branch: the indexer's compressor (weights idx_*, head
// dim index_head_dim, Hadamard rotation of the entries; the reference's fp4 simulation is not applied). `in` are the per-ubatch inputs.
ggml_tensor * build_dsv4_compressor(const dsv4_graph_ctx & g, int il, ggml_tensor * u, dsv4_comp_state * st, const dsv4_comp_inputs & in, bool indexer_branch);

// Indexer (ratio 4): q from the normed q-lora qr [q_lora, n_tokens], keys from the indexer compressor (updated here from u). Returns I32 [k, n_tokens]
// with k = min(n_topk, in.n_vis): the selected entry indices, best first. Slots whose entry is not complete at the query's position hold
// an in-range index (an entry completed later in this ubatch: readable, finite memory, never a -1 sentinel) and are flagged by *valid_mask (F32 [k, n_tokens], 0 valid / -inf invalid, the additive mask of
// the sparse op). scores_out (optional): the masked score matrix [n_vis, n_tokens] (-inf for entries that are not complete yet).
ggml_tensor * build_dsv4_indexer(const dsv4_graph_ctx & g, int il, ggml_tensor * u, ggml_tensor * qr, dsv4_comp_state * st, const dsv4_comp_inputs & in,
                                 int64_t n_topk, ggml_tensor ** valid_mask, ggml_tensor ** scores_out = nullptr);

// Sparse attention over the window keys, the compressed entries and one sink logit per head (no value). q [hd, H, T] (RoPE applied).
//   Kwin [hd, S] with additive mask win_mask [S, T]  (window ring + ubatch keys)
//   compressed entries, either shared: Kc [hd, N] with additive c_mask [N, T] (ratio 128: every complete entry), or gathered per query:
//   Kc [hd, N] rows picked by c_idx [k, T] (I32) with additive c_mask [k, T] (ratio 4: indexer top-k): cost O((S + k) * H) per query.
// Returns the attention output [hd, H, T] (not yet inverse-roped). Kc may be null (window only).
ggml_tensor * build_dsv4_sparse_attn(const dsv4_graph_ctx & g, ggml_tensor * q, ggml_tensor * Kwin, ggml_tensor * win_mask, ggml_tensor * Kc,
                                     ggml_tensor * c_idx, ggml_tensor * c_mask, ggml_tensor * sink, float scale);

// Task 16E: the grouped wo_a projection oa[olr, T, G] = per-group wo_a[:, g] x og[:, :, g], wa [in, olr, G] (view of the weight), og [in, T, G].
// ONE batched ggml_mul_mat with ne12 = G and 2 <= T <= 8 columns cannot take the Vulkan mat-vec path (mat-vec batches only when T == 1) and falls to the
// matrix-matrix path, 6x slower per call than the 1-row decode at T = 6 (the 6-row speculative verify: 187-281 us against 46 us, 42 calls per step). For
// 2 <= T <= 8 (and G > 1) this emits one 2-D mat-mul per group (each is a 6-column mat-vec: the weights are read once) and concatenates the results along
// dim 2; the shape, the values and the following permute are the same. LLAMA_DSV4_WOA_SPLIT=0 keeps the single batched node.
ggml_tensor * build_dsv4_grouped_wo_a(const dsv4_graph_ctx & g, ggml_tensor * wa, ggml_tensor * og);

// ---- DeepSeek V4 MoE and the full model graph ----

// What a MoE layer chose, for the tests (and later the TP router check): idx I32 [n_used, T], weights F32 [1, n_used, T] (normalised, route-scaled),
// routed / shared: the two outputs before they are added.
struct dsv4_moe_debug {
    ggml_tensor * idx     = nullptr;
    ggml_tensor * weights = nullptr;
    ggml_tensor * routed  = nullptr;
    ggml_tensor * shared  = nullptr;
};

// Routed + shared experts of layer il on u [n_embd, T] (ffn_norm applied by the caller). Scoring sqrt(softplus(logits)); the selection bias
// (layers >= n_hash_layers) shifts the top-k choice only; hash layers (il < n_hash_layers) take the experts from tid2eid[tok_ids] (tok_ids: I32 [T],
// may be null for bias-routed layers). The selected scores are renormalised when expert_weights_norm, then times expert_weights_scale. SwiGLU with
// dsv4_swiglu_limit (> 0): up clamped to +-limit, gate clamped above only, for the routed AND the shared expert. Returns [n_embd, T].
ggml_tensor * build_dsv4_moe(const dsv4_graph_ctx & g, int il, ggml_tensor * u, ggml_tensor * tok_ids, dsv4_moe_debug * dbg = nullptr);

// Embedding -> hc_mult copies -> per layer [hc_pre, attn_norm, attention, hc_post, hc_pre, ffn_norm, MoE, hc_post] -> hc_head -> output norm -> head.
// tok_ids: I32 [T] (embedding rows and the hash routing). inp_embd: [n_embd, T] when the caller already looked the embedding up (else get_rows of
// tok_embd). out_ids: I32 [n_out] rows whose logits are wanted (null: every position). states: hparams.n_layer attention states, owned by the caller
// (the per-ubatch input tensors of each one are filled by the caller; the V4 memory class of Task 10 will own them). Returns F32 logits
// [n_vocab, n_out]. layer_out (optional): the residual stream [n_embd, hc, T] after every layer. dump_cfg + dump_out (both or neither;
// src/llama-dsv4-dump.h, LLAMA_DSV4_DUMP_LAYERS): for every layer the config selects, the residual stream and the routed expert ids are marked
// as graph outputs and appended to dump_out; nothing else changes (one extra copy node per dumped layer for the expert ids).
// dspark_taps (optional): resized to hparams.dsv4_dspark_n_target; entry i = the mean over the hc streams of target layer i, [n_embd, T], built right after
// that layer and marked as a graph OUTPUT (Task 16D: a late read of the residual raced on Vulkan). layer_out is never changed by it.
// V4.1 per-ubatch Engram graph inputs: one I32 [n_hash_cols * T] tensor (plus optional F32 [1, n_hash_cols * T] TP ownership mask) per Engram layer.
struct dsv4_v41_engram_inputs {
    std::vector<ggml_tensor *> ids;
    std::vector<ggml_tensor *> mask;
};

// V4.1 shared CSA2 runtime tensors handed down from kv_source / index_source / candidate_source layers to downstream consumers in one graph build.
struct dsv4_v41_shared_attn {
    // Indexed per compression-ratio class (dsv4_ratio_slot(ratio): 1 for ratio 128, 0 otherwise):
    // single-seq and batched modes use `ratio_slot`, while multi-seq unrolled mode uses `group * 2 + ratio_slot`.
    struct slot_t {
        ggml_tensor * compress_kv = nullptr;   // [hd, n_vis] (or flat slab in batched mode)
        ggml_tensor * index_k     = nullptr;   // [idx_dim, n_vis] (or flat slab in batched mode)
        ggml_tensor * topk_idxs   = nullptr;   // I32 [k, T] (or [k, TB] in batched mode)
        ggml_tensor * topk_mask   = nullptr;   // F32 [k, T] (or [k, TB] in batched mode)
        ggml_tensor * candidates  = nullptr;   // F32 [n_vis, T] (0 kept / -inf pruned)
        uint32_t      cand_ratio  = 0;         // compress_ratio of the candidate source layer
        int64_t       comp_n_max  = 0;         // n_comp_max of the kv source (batched mode)
        int64_t       idx_n_max   = 0;         // n_comp_max of the index source (batched mode)
    };
    std::vector<slot_t> slots;
    slot_t & at(size_t idx) { if (slots.size() <= idx) slots.resize(idx + 1); return slots[idx]; }
};

ggml_tensor * build_dsv4_model_graph(const dsv4_graph_ctx & g, ggml_tensor * tok_ids, ggml_tensor * inp_embd, ggml_tensor * out_ids,
                                     dsv4_attn_state * states, std::vector<ggml_tensor *> * layer_out = nullptr,
                                     const dsv4_dump_cfg * dump_cfg = nullptr, std::vector<dsv4_dump_tensor> * dump_out = nullptr,
                                     std::vector<ggml_tensor *> * dspark_taps = nullptr,
                                     const dsv4_v41_engram_inputs * engram_in = nullptr);

// The persistent attention states (hparams.n_layer of them, window ring + Compressor / Indexer tensors, per-ubatch input pointers null) of the V4 memory
// behind params.mctx (llama_memory_dsv4); nullptr when the graph has another memory. llm_build_deepseek4 copies them and adds the per-ubatch inputs.
const dsv4_attn_state * dsv4_graph_states(const llm_graph_params & params);

struct llm_build_deepseek4 : public llm_graph_context {
    llm_build_deepseek4(const llama_model & model, const llm_graph_params & params);
};

// ---- DeepSeek V4 DSpark draft (Task 16A; src/models/deepseek4-dspark.cpp) ----
//
// The shipped DSpark module is the `dsv4_n_mtp` stage blocks (blk.n_layer + k, ratio 0) plus main_proj / main_norm on the first and norm / hc_head / Markov /
// confidence on the last stage (reference: model.py DSparkBlock / DSparkAttention). Three graphs, all small:
//   1. build_dsv4_dspark_hidden: from the main graph's per-layer residuals (build_dsv4_model_graph layer_out), the mean over the hc streams of the target
//      layers, concatenated: main_hidden [n_target * n_embd, T].
//   2. build_dsv4_dspark_ctx_update: main_x = main_norm(main_proj(main_hidden)); per stage its own wkv + kv_norm + RoPE (+ the fp8 simulation of the nope dims)
//      of those rows into the stage's window ring (position p in slot p % window). Only ACCEPTED rows go in, so the ring never needs a rollback.
//   3. build_dsv4_dspark_draft: block [anchor, noise x (block - 1)] at positions q + 1 .. q + block through the stages (attention over [ring ; block rows],
//      every block row sees the whole ring and ALL block rows), hc_head, norm, the main head, then the greedy Markov chain (argmax of logits + markov_w2(markov_w1[prev]))
//      and the confidence head: all in one graph, the chain's argmax feeds the next get_rows on the device.
struct dsv4_dspark_opts {          // TEST ONLY mutations (each is a bug the tests must catch); production = all defaults
    bool     causal_block = false; // block row j only sees block rows <= j
    bool     no_markov    = false; // the chain takes the argmax of the plain head logits
    int64_t  noise_token  = -1;    // < 0: hparams.dsv4_dspark_noise_token
    int      target_shift = 0;     // read the layer t - target_shift instead of t
    bool     conf_normed  = false; // the confidence head reads the normed hidden
};

// persistent state: one window ring per stage, [head_dim, window] F32, position p in slot p % window
struct dsv4_dspark_state {
    int64_t win = 0;
    std::vector<ggml_tensor *> ring;
};
// creates the rings in `ctx` (no_alloc context; the caller allocates a buffer and zeroes it)
// slots 0 = the window; the production draft ring (llama-memory-dsv4-draft.h) uses window + R slots (position p in slot p % slots) so a rollback of <= R rows is exact
dsv4_dspark_state dsv4_dspark_state_new(ggml_context * ctx, const llama_model & model, int64_t slots = 0);

// taps: the dspark_taps of build_dsv4_model_graph (production); null = the mean is built here from layer_out (and always when o.target_shift != 0)
ggml_tensor * build_dsv4_dspark_hidden(const dsv4_graph_ctx & g, const std::vector<ggml_tensor *> & layer_out, const dsv4_dspark_opts & o = {},
                                       const std::vector<ggml_tensor *> * taps = nullptr);

struct dsv4_dspark_ctx_in {
    ggml_tensor * pos      = nullptr;   // I32 [n]            absolute positions of the rows
    ggml_tensor * ring_idx = nullptr;   // I64 [min(n, win)]  slots (position % win) of the LAST min(n, win) rows
};
dsv4_dspark_ctx_in dsv4_dspark_new_ctx_inputs(ggml_context * ctx0, const llama_hparams & hp, int64_t n, int64_t slots = 0);   // marks them as inputs
void dsv4_dspark_set_ctx_inputs(const dsv4_dspark_ctx_in & in, int64_t win, int64_t pos0, int64_t n);           // uploads (win = the ring slot count)
void build_dsv4_dspark_ctx_update(const dsv4_graph_ctx & g, const dsv4_dspark_state & st, ggml_tensor * main_hidden, const dsv4_dspark_ctx_in & in);

struct dsv4_dspark_draft_in {
    ggml_tensor * ids      = nullptr;   // I32 [block]        [anchor, noise, ...]
    ggml_tensor * pos      = nullptr;   // I32 [block]        q + 1 + j
    ggml_tensor * neg_pos  = nullptr;   // I32 [block]
    ggml_tensor * mask     = nullptr;   // F32 [win + block, block]  additive: ring slots >= min(win, q + 1) and (causal) later block rows are -inf
};
struct dsv4_dspark_draft_out {
    std::vector<ggml_tensor *> ids;     // block tensors I32 [1]: the drafted token of block row j (the token at position q + 2 + j)
    ggml_tensor * logits = nullptr;     // F32 [n_vocab, block] with the Markov bias
    ggml_tensor * hidden = nullptr;     // F32 [n_embd, block] hc_head output (before the norm)
    ggml_tensor * conf   = nullptr;     // F32 [1, block] confidence logits
    std::vector<ggml_tensor *> stage_out;   // F32 [n_embd, hc, block] after each stage
};
dsv4_dspark_draft_in dsv4_dspark_new_draft_inputs(ggml_context * ctx0, const llama_hparams & hp, int64_t slots = 0);
void dsv4_dspark_set_draft_inputs(const dsv4_dspark_draft_in & in, const llama_hparams & hp, int64_t q, int32_t anchor, const dsv4_dspark_opts & o = {},
                                  int64_t slots = 0, int64_t known_lo = 0);
dsv4_dspark_draft_out build_dsv4_dspark_draft(const dsv4_graph_ctx & g, const dsv4_dspark_state & st, const dsv4_dspark_draft_in & in, const dsv4_dspark_opts & o = {});
