#pragma once

#include "llama.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-hparams.h"
#include "llama-memory.h"
#include "llama-vocab.h"

#include "ggml-cpp.h"

#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct llama_cparams;
struct llama_ubatch;
struct llama_model_loader;

// available models
enum llm_type {
    LLM_TYPE_UNKNOWN,
    LLM_TYPE_14M,
    LLM_TYPE_17M,
    LLM_TYPE_22M,
    LLM_TYPE_33M,
    LLM_TYPE_47M,
    LLM_TYPE_60M,
    LLM_TYPE_70M,
    LLM_TYPE_80M,
    LLM_TYPE_109M,
    LLM_TYPE_137M,
    LLM_TYPE_140M,
    LLM_TYPE_149M,
    LLM_TYPE_160M,
    LLM_TYPE_190M,
    LLM_TYPE_220M,
    LLM_TYPE_250M,
    LLM_TYPE_256M,
    LLM_TYPE_270M,
    LLM_TYPE_335M,
    LLM_TYPE_350M,
    LLM_TYPE_360M,
    LLM_TYPE_395M,
    LLM_TYPE_410M,
    LLM_TYPE_450M,
    LLM_TYPE_475M,
    LLM_TYPE_558M,
    LLM_TYPE_700M,
    LLM_TYPE_770M,
    LLM_TYPE_780M,
    LLM_TYPE_950M,
    LLM_TYPE_0_3B,
    LLM_TYPE_0_5B,
    LLM_TYPE_0_6B,
    LLM_TYPE_1B,
    LLM_TYPE_1_2B,
    LLM_TYPE_1_3B,
    LLM_TYPE_1_4B,
    LLM_TYPE_1_5B,
    LLM_TYPE_1_6B,
    LLM_TYPE_1_7B,
    LLM_TYPE_1_8B,
    LLM_TYPE_2B,
    LLM_TYPE_2_6B,
    LLM_TYPE_2_8B,
    LLM_TYPE_2_9B,
    LLM_TYPE_3B,
    LLM_TYPE_4B,
    LLM_TYPE_6B,
    LLM_TYPE_6_9B,
    LLM_TYPE_7B,
    LLM_TYPE_8B,
    LLM_TYPE_9B,
    LLM_TYPE_11B,
    LLM_TYPE_12B,
    LLM_TYPE_13B,
    LLM_TYPE_14B,
    LLM_TYPE_15B,
    LLM_TYPE_16B,
    LLM_TYPE_20B,
    LLM_TYPE_26B,
    LLM_TYPE_27B,
    LLM_TYPE_30B,
    LLM_TYPE_31B,
    LLM_TYPE_32B,
    LLM_TYPE_34B,
    LLM_TYPE_35B,
    LLM_TYPE_36B,
    LLM_TYPE_40B,
    LLM_TYPE_65B,
    LLM_TYPE_70B,
    LLM_TYPE_120B,
    LLM_TYPE_142B,
    LLM_TYPE_236B,
    LLM_TYPE_290B,
    LLM_TYPE_314B,
    LLM_TYPE_405B,
    LLM_TYPE_671B,
    LLM_TYPE_SMALL,
    LLM_TYPE_MEDIUM,
    LLM_TYPE_LARGE,
    LLM_TYPE_XL,
    LLM_TYPE_A1_7B,
    LLM_TYPE_A2_7B,
    LLM_TYPE_8x7B,
    LLM_TYPE_8x22B,
    LLM_TYPE_16x12B,
    LLM_TYPE_16x3_8B,
    LLM_TYPE_10B_128x3_66B,
    LLM_TYPE_57B_A14B,
    LLM_TYPE_17B_16E, // llama4 Scout
    LLM_TYPE_17B_128E, // llama4 Maverick
    LLM_TYPE_A13B,
    LLM_TYPE_7B_A1B,
    LLM_TYPE_8B_A1B, // lfm2moe
    LLM_TYPE_16B_A1B,
    LLM_TYPE_21B_A3B, // Ernie MoE small
    LLM_TYPE_30B_A3B,
    LLM_TYPE_31B_A3_5B,
    LLM_TYPE_35B_A3B, // Qwen3.5
    LLM_TYPE_48B_A3B, // Kimi Linear
    LLM_TYPE_80B_A3B, // Qwen3 Next
    LLM_TYPE_100B_A6B,
    LLM_TYPE_102B_A12B, // Solar-Open
    LLM_TYPE_106B_A12B, // GLM-4.5-Air
    LLM_TYPE_196B_A11B, // Step3.5-Flash
    LLM_TYPE_230B_A10B, // Minimax M2
    LLM_TYPE_235B_A22B,
    LLM_TYPE_300B_A47B, // Ernie MoE big
    LLM_TYPE_310B_A15B, // /MiMo-V2-Flash
    LLM_TYPE_355B_A32B, // GLM-4.5
    LLM_TYPE_E2B,
    LLM_TYPE_E4B,
};

std::string llama_rope_scaling_type_name(llama_rope_scaling_type rope_scaling_type);

struct llama_layer_posnet {
    // resnet
    struct ggml_tensor * norm1   = nullptr;
    struct ggml_tensor * norm1_b = nullptr;

    struct ggml_tensor * conv1   = nullptr;
    struct ggml_tensor * conv1_b = nullptr;

    struct ggml_tensor * norm2   = nullptr;
    struct ggml_tensor * norm2_b = nullptr;

    struct ggml_tensor * conv2   = nullptr;
    struct ggml_tensor * conv2_b = nullptr;

    // attention
    struct ggml_tensor * attn_norm   = nullptr;
    struct ggml_tensor * attn_norm_b = nullptr;

    struct ggml_tensor * attn_q   = nullptr;
    struct ggml_tensor * attn_q_b = nullptr;

    struct ggml_tensor * attn_k   = nullptr;
    struct ggml_tensor * attn_k_b = nullptr;

    struct ggml_tensor * attn_v   = nullptr;
    struct ggml_tensor * attn_v_b = nullptr;

    struct ggml_tensor * attn_o   = nullptr;
    struct ggml_tensor * attn_o_b = nullptr;

    // normalize
    struct ggml_tensor * norm   = nullptr;
    struct ggml_tensor * norm_b = nullptr;
};

struct llama_layer_convnext {
    struct ggml_tensor * dw   = nullptr;
    struct ggml_tensor * dw_b = nullptr;

    struct ggml_tensor * norm   = nullptr;
    struct ggml_tensor * norm_b = nullptr;

    struct ggml_tensor * pw1   = nullptr;
    struct ggml_tensor * pw1_b = nullptr;

    struct ggml_tensor * pw2   = nullptr;
    struct ggml_tensor * pw2_b = nullptr;

    struct ggml_tensor * gamma = nullptr;
};

struct llama_layer_shortconv {
    struct ggml_tensor * in_proj  = nullptr;
    struct ggml_tensor * conv     = nullptr;
    struct ggml_tensor * out_proj = nullptr;
};

struct llama_layer_nextn {
    struct ggml_tensor * eh_proj          = nullptr;
    struct ggml_tensor * embed_tokens     = nullptr;
    struct ggml_tensor * enorm            = nullptr;
    struct ggml_tensor * hnorm            = nullptr;
    struct ggml_tensor * shared_head_head = nullptr;
    struct ggml_tensor * shared_head_norm = nullptr;
    // qwen4exp: the head's own hyper-connection output mixer
    struct ggml_tensor * hc_head_norm     = nullptr;
    struct ggml_tensor * hc_head_down     = nullptr;
    struct ggml_tensor * hc_head_up       = nullptr;
};

// DeepSeek V4 Flash (deepseek4): every per-block tensor of a main layer (blk.0..n_layer-1) or an mtp / DSpark stage block
// (model.layers[n_layer + k], k < hparams.dsv4_n_mtp). Which tensors exist follows hparams.compress_ratio(il) (compressor: ratio > 0,
// indexer: ratio 4) and hparams.dsv4_is_hash_layer(il) (tid2eid xor exp_probs_b). Shapes are ggml order (ne[0] = input dim).
struct dsv4_layer_weights {
    struct ggml_tensor * attn_norm = nullptr, * ffn_norm = nullptr;
    struct ggml_tensor * hc_attn_fn = nullptr, * hc_attn_base = nullptr, * hc_attn_scale = nullptr;   // fn [hc*n_embd, (2+hc)*hc]
    struct ggml_tensor * hc_ffn_fn  = nullptr, * hc_ffn_base  = nullptr, * hc_ffn_scale  = nullptr;
    // attention (1 KV head, head_dim = n_embd_head_k)
    struct ggml_tensor * wq_a = nullptr, * q_a_norm = nullptr, * wq_b = nullptr;   // [n_embd, q_lora] / [q_lora] / [q_lora, n_head*head_dim]
    struct ggml_tensor * wkv = nullptr, * kv_norm = nullptr, * attn_sink = nullptr; // [n_embd, head_dim] / [head_dim] / [n_head]
    struct ggml_tensor * wo_a = nullptr, * wo_b = nullptr;                          // [n_head*head_dim/o_groups, o_groups*o_lora] / [o_groups*o_lora, n_embd]
    // compressor (ratio > 0): coff = 2 for ratio 4 (overlap), else 1
    struct ggml_tensor * comp_wkv = nullptr, * comp_wgate = nullptr, * comp_ape = nullptr, * comp_norm = nullptr; // [n_embd, coff*hd] x2 / [coff*hd, ratio] / [hd]
    // indexer (V4.0: ratio 4 with its own compressor; V4.1: index_source_layers with wk/k_norm on kv_source_layers)
    struct ggml_tensor * idx_wq_b = nullptr, * idx_weights_proj = nullptr;          // [q_lora, idx_heads*idx_dim] / [n_embd, idx_heads]
    struct ggml_tensor * idx_wkv = nullptr, * idx_wgate = nullptr, * idx_ape = nullptr, * idx_norm = nullptr;
    struct ggml_tensor * idx_wk = nullptr, * idx_k_norm = nullptr;                  // V4.1: [hd, idx_dim] / [idx_dim]
    // Engram (V4.1, present on engram.layer_ids)
    struct ggml_tensor * engram_embed = nullptr, * engram_wkv = nullptr;            // [engram_hd, num_emb] / [n_hash_cols*engram_hd, (hc+1)*n_embd]
    struct ggml_tensor * engram_q_weight = nullptr, * engram_k_weight = nullptr;    // [n_embd, hc_mult] x2
    // router: hash layers carry tid2eid [n_expert_used, n_vocab] (I32) and no bias; the others carry exp_probs_b [n_expert]
    struct ggml_tensor * gate_inp = nullptr, * gate_tid2eid = nullptr, * exp_probs_b = nullptr;
    struct ggml_tensor * ffn_gate_exps = nullptr, * ffn_down_exps = nullptr, * ffn_up_exps = nullptr;   // experts: MXFP4 in the converter output
    struct ggml_tensor * ffn_gate_shexp = nullptr, * ffn_down_shexp = nullptr, * ffn_up_shexp = nullptr;
    // mtp / DSpark stage extras (optional per stage)
    struct ggml_tensor * dspark_main_proj = nullptr, * dspark_main_norm = nullptr, * dspark_norm = nullptr;
    struct ggml_tensor * dspark_hc_head_fn = nullptr, * dspark_hc_head_base = nullptr, * dspark_hc_head_scale = nullptr;
    struct ggml_tensor * dspark_markov_w1 = nullptr, * dspark_markov_w2 = nullptr, * dspark_confidence_proj = nullptr;
};

struct inkling2_loop_layer_weights {
    // Block attention residual queries
    struct ggml_tensor * attn_res_q      = nullptr;
    struct ggml_tensor * mlp_res_q       = nullptr;
    // Full-layer separate Q/K/V input layernorms
    struct ggml_tensor * q_in_norm       = nullptr;
    struct ggml_tensor * k_in_norm       = nullptr;
    struct ggml_tensor * v_in_norm       = nullptr;
    // Query L2-clip learned scale
    struct ggml_tensor * q_scale         = nullptr;
    // Static K/V shortconv (sliding layers) & dynamic K/V shortconv (full layers)
    struct ggml_tensor * k_sconv         = nullptr;
    struct ggml_tensor * v_sconv         = nullptr;
    struct ggml_tensor * k_dsconv        = nullptr;
    struct ggml_tensor * k_dsconv_proj   = nullptr;
    struct ggml_tensor * v_dsconv        = nullptr;
    struct ggml_tensor * v_dsconv_proj   = nullptr;
    // Per-token attention sink projection & relative position bias
    struct ggml_tensor * sink_proj       = nullptr;
    struct ggml_tensor * rel_linear      = nullptr;
    struct ggml_tensor * rel_scale       = nullptr;
    struct ggml_tensor * rel_proj        = nullptr;
    // Post-attention & post-MLP static shortconvs
    struct ggml_tensor * post_attn_sconv = nullptr;
    struct ggml_tensor * post_mlp_sconv  = nullptr;
    // 3-pass loop message gates (present on loop layers [loop_start, loop_end))
    struct ggml_tensor * loop_q_down     = nullptr;
    struct ggml_tensor * loop_q_fg       = nullptr;
    struct ggml_tensor * loop_q_mg       = nullptr;
    struct ggml_tensor * loop_k_down     = nullptr;
    struct ggml_tensor * loop_k_fg       = nullptr;
    struct ggml_tensor * loop_k_mg       = nullptr;
    struct ggml_tensor * loop_v_down     = nullptr;
    struct ggml_tensor * loop_v_fg       = nullptr;
    struct ggml_tensor * loop_v_mg       = nullptr;
    struct ggml_tensor * loop_mlp_down   = nullptr;
    struct ggml_tensor * loop_mlp_fg     = nullptr;
    struct ggml_tensor * loop_mlp_mg     = nullptr;
    // Optional per-pass CLDC diagonal scaling/bias & loop-specific tiny LoRA (loop layers)
    struct ggml_tensor * loop_cldc_s     = nullptr; // [n_embd, n_passes]
    struct ggml_tensor * loop_cldc_b     = nullptr; // [n_embd, n_passes]
    struct ggml_tensor * loop_lora_a     = nullptr; // [n_embd, rank, n_passes]
    struct ggml_tensor * loop_lora_b     = nullptr; // [rank, n_embd, n_passes]
};

struct llama_layer {
    // normalization
    struct ggml_tensor * attn_norm       = nullptr;
    struct ggml_tensor * attn_norm_b     = nullptr;
    struct ggml_tensor * attn_norm_2     = nullptr;
    struct ggml_tensor * attn_norm_2_b   = nullptr;
    struct ggml_tensor * attn_q_norm     = nullptr;
    struct ggml_tensor * attn_q_norm_b   = nullptr;
    struct ggml_tensor * attn_k_norm     = nullptr;
    struct ggml_tensor * attn_k_norm_b   = nullptr;
    struct ggml_tensor * attn_out_norm   = nullptr;
    struct ggml_tensor * attn_out_norm_b = nullptr;
    struct ggml_tensor * attn_q_a_norm   = nullptr;
    struct ggml_tensor * attn_kv_a_norm  = nullptr;
    struct ggml_tensor * attn_sub_norm   = nullptr;
    struct ggml_tensor * attn_post_norm  = nullptr;
    struct ggml_tensor * ffn_sub_norm    = nullptr;
    struct ggml_tensor * attn_norm_cross = nullptr;
    struct ggml_tensor * attn_norm_enc   = nullptr;
    struct ggml_tensor * ssm_norm        = nullptr;
    struct ggml_tensor * ssm_dt_norm     = nullptr;
    struct ggml_tensor * ssm_b_norm      = nullptr;
    struct ggml_tensor * ssm_c_norm      = nullptr;

    // attention
    struct ggml_tensor * wq        = nullptr;
    struct ggml_tensor * wk        = nullptr;
    struct ggml_tensor * wv        = nullptr;
    struct ggml_tensor * wo        = nullptr;
    struct ggml_tensor * wqkv      = nullptr;
    struct ggml_tensor * wq_a      = nullptr;
    struct ggml_tensor * wq_b      = nullptr;
    struct ggml_tensor * wkv_a_mqa = nullptr;
    struct ggml_tensor * wkv_b     = nullptr;
    struct ggml_tensor * wk_b      = nullptr;
    struct ggml_tensor * wv_b      = nullptr;
    struct ggml_tensor * wq_cross  = nullptr;
    struct ggml_tensor * wk_cross  = nullptr;
    struct ggml_tensor * wv_cross  = nullptr;
    struct ggml_tensor * wo_cross  = nullptr;
    struct ggml_tensor * wq_enc    = nullptr;
    struct ggml_tensor * wk_enc    = nullptr;
    struct ggml_tensor * wv_enc    = nullptr;
    struct ggml_tensor * wo_enc    = nullptr;
    struct ggml_tensor * wqkv_gate = nullptr;

    // attention bias
    struct ggml_tensor * bq   = nullptr;
    struct ggml_tensor * bk   = nullptr;
    struct ggml_tensor * bv   = nullptr;
    struct ggml_tensor * bo   = nullptr;
    struct ggml_tensor * bqkv = nullptr;

    // relative position bias
    struct ggml_tensor * attn_rel_b       = nullptr;
    struct ggml_tensor * attn_rel_b_enc   = nullptr;
    struct ggml_tensor * attn_rel_b_cross = nullptr;

    // normalization
    struct ggml_tensor * ffn_norm         = nullptr;
    struct ggml_tensor * ffn_norm_b       = nullptr;
    struct ggml_tensor * ffn_post_norm    = nullptr;
    struct ggml_tensor * ffn_pre_norm_2   = nullptr;
    struct ggml_tensor * ffn_post_norm_1  = nullptr;
    struct ggml_tensor * ffn_post_norm_2  = nullptr;
    struct ggml_tensor * layer_out_norm   = nullptr;
    struct ggml_tensor * layer_out_norm_b = nullptr;
    struct ggml_tensor * ffn_norm_exps    = nullptr;
    struct ggml_tensor * ffn_norm_enc     = nullptr;

    // ff
    struct ggml_tensor * ffn_gate     = nullptr; // w1
    struct ggml_tensor * ffn_down     = nullptr; // w2
    struct ggml_tensor * ffn_up       = nullptr; // w3
    struct ggml_tensor * ffn_gate_enc = nullptr;
    struct ggml_tensor * ffn_down_enc = nullptr;
    struct ggml_tensor * ffn_up_enc   = nullptr;

    // ff MoE
    struct ggml_tensor * ffn_gate_inp     = nullptr;
    struct ggml_tensor * ffn_gate_exps    = nullptr;
    struct ggml_tensor * ffn_down_exps    = nullptr;
    struct ggml_tensor * ffn_up_exps      = nullptr;
    struct ggml_tensor * ffn_gate_up_exps = nullptr; // fused gate+up expert weights (gemma4)
    struct ggml_tensor * ffn_gate_inp_b  = nullptr;
    struct ggml_tensor * ffn_gate_exps_b = nullptr;
    struct ggml_tensor * ffn_down_exps_b = nullptr;
    struct ggml_tensor * ffn_up_exps_b   = nullptr;
    struct ggml_tensor * ffn_gate_inp_s  = nullptr;
    struct ggml_tensor * ffn_down_exps_s = nullptr;

    // ff shared expert (shexp)
    struct ggml_tensor * ffn_gate_inp_shexp = nullptr;
    struct ggml_tensor * ffn_gate_shexp     = nullptr;
    struct ggml_tensor * ffn_down_shexp     = nullptr;
    struct ggml_tensor * ffn_up_shexp       = nullptr;

    // ff adjugate experts (chexps)
    struct ggml_tensor * ffn_gate_chexps     = nullptr;
    struct ggml_tensor * ffn_down_chexps     = nullptr;
    struct ggml_tensor * ffn_up_chexps       = nullptr;

    // ff LatentMoE projections
    struct ggml_tensor * ffn_latent_up   = nullptr; // hidden→latent before expert computation
    struct ggml_tensor * ffn_latent_down = nullptr; // latent→hidden after expert computation

    // ff bias
    struct ggml_tensor * ffn_gate_b = nullptr;
    struct ggml_tensor * ffn_down_b = nullptr; // b2
    struct ggml_tensor * ffn_up_b   = nullptr; // b3
    struct ggml_tensor * ffn_act    = nullptr;
    struct ggml_tensor * ffn_exp_probs_b = nullptr;

    // mamba proj
    struct ggml_tensor * ssm_in  = nullptr;
    struct ggml_tensor * ssm_x   = nullptr;
    struct ggml_tensor * ssm_dt  = nullptr;
    struct ggml_tensor * ssm_out = nullptr;

    // mamba
    struct ggml_tensor * ssm_conv1d = nullptr;
    struct ggml_tensor * ssm_a      = nullptr;
    struct ggml_tensor * ssm_d      = nullptr;

    // mamba bias
    struct ggml_tensor * ssm_conv1d_b = nullptr;
    struct ggml_tensor * ssm_dt_b     = nullptr;

    // qwen3next
    struct ggml_tensor * ssm_beta_alpha = nullptr;

    // qwen3.5
    struct ggml_tensor * ssm_alpha = nullptr;

    // rwkv
    struct ggml_tensor * time_mix_w1         = nullptr;
    struct ggml_tensor * time_mix_w2         = nullptr;
    struct ggml_tensor * time_mix_lerp_x     = nullptr;
    struct ggml_tensor * time_mix_lerp_w     = nullptr;
    struct ggml_tensor * time_mix_lerp_k     = nullptr;
    struct ggml_tensor * time_mix_lerp_v     = nullptr;
    struct ggml_tensor * time_mix_lerp_r     = nullptr;
    struct ggml_tensor * time_mix_lerp_g     = nullptr;
    struct ggml_tensor * time_mix_lerp_fused = nullptr;

    struct ggml_tensor * time_mix_first        = nullptr;
    struct ggml_tensor * time_mix_decay        = nullptr;
    struct ggml_tensor * time_mix_decay_w1     = nullptr;
    struct ggml_tensor * time_mix_decay_w2     = nullptr;
    struct ggml_tensor * time_mix_key          = nullptr;
    struct ggml_tensor * time_mix_key_b        = nullptr;
    struct ggml_tensor * time_mix_value        = nullptr;
    struct ggml_tensor * time_mix_value_b      = nullptr;
    struct ggml_tensor * time_mix_receptance   = nullptr;
    struct ggml_tensor * time_mix_receptance_b = nullptr;
    struct ggml_tensor * time_mix_gate         = nullptr;

    // rwkv7
    struct ggml_tensor * time_mix_w0         = nullptr;
    struct ggml_tensor * time_mix_a0         = nullptr;
    struct ggml_tensor * time_mix_a1         = nullptr;
    struct ggml_tensor * time_mix_a2         = nullptr;
    struct ggml_tensor * time_mix_v0         = nullptr;
    struct ggml_tensor * time_mix_v1         = nullptr;
    struct ggml_tensor * time_mix_v2         = nullptr;
    struct ggml_tensor * time_mix_g1         = nullptr;
    struct ggml_tensor * time_mix_g2         = nullptr;
    struct ggml_tensor * time_mix_k_k        = nullptr;
    struct ggml_tensor * time_mix_k_a        = nullptr;
    struct ggml_tensor * time_mix_r_k        = nullptr;

    struct ggml_tensor * time_mix_ln     = nullptr;
    struct ggml_tensor * time_mix_ln_b   = nullptr;
    struct ggml_tensor * time_mix_output = nullptr;

    struct ggml_tensor * channel_mix_lerp_k = nullptr;
    struct ggml_tensor * channel_mix_lerp_r = nullptr;

    struct ggml_tensor * channel_mix_key        = nullptr;
    struct ggml_tensor * channel_mix_receptance = nullptr;
    struct ggml_tensor * channel_mix_value      = nullptr;

    // long rope factors
    struct ggml_tensor * rope_long  = nullptr;
    struct ggml_tensor * rope_short = nullptr;
    struct ggml_tensor * rope_freqs = nullptr;

    // bitnet scale
    struct ggml_tensor * wq_scale       = nullptr;
    struct ggml_tensor * wk_scale       = nullptr;
    struct ggml_tensor * wv_scale       = nullptr;
    struct ggml_tensor * wo_scale       = nullptr;
    struct ggml_tensor * ffn_gate_scale = nullptr;
    struct ggml_tensor * ffn_up_scale   = nullptr;
    struct ggml_tensor * ffn_down_scale = nullptr;

    // per-layer output scale (gemma4)
    struct ggml_tensor * layer_out_scale = nullptr;

    // altup & laurel
    struct ggml_tensor * per_layer_inp_gate   = nullptr;
    struct ggml_tensor * per_layer_proj       = nullptr;
    struct ggml_tensor * per_layer_post_norm  = nullptr;
    struct ggml_tensor * altup_correct_coef   = nullptr;
    struct ggml_tensor * altup_correct_scale  = nullptr;
    struct ggml_tensor * altup_predict_coef   = nullptr;
    struct ggml_tensor * altup_router         = nullptr;
    struct ggml_tensor * altup_router_norm    = nullptr;
    struct ggml_tensor * laurel_l             = nullptr;
    struct ggml_tensor * laurel_r             = nullptr;
    struct ggml_tensor * laurel_post_norm     = nullptr;

    // openai-moe
    struct ggml_tensor * attn_sinks = nullptr;

    // cogvlm
    struct ggml_tensor * visexp_attn_wqkv = nullptr;
    struct ggml_tensor * visexp_attn_wo   = nullptr;
    struct ggml_tensor * visexp_ffn_gate  = nullptr;
    struct ggml_tensor * visexp_ffn_down  = nullptr;
    struct ggml_tensor * visexp_ffn_up    = nullptr;

    // xIELU activation parameters for Apertus
    struct ggml_tensor * ffn_act_alpha_n = nullptr;
    struct ggml_tensor * ffn_act_alpha_p = nullptr;
    struct ggml_tensor * ffn_act_beta    = nullptr;
    struct ggml_tensor * ffn_act_eps     = nullptr;

    // Kimi Linear KDA (using ssm_ prefix for consistency)
    // Note: ssm_dt_b already exists above (mamba bias), reused for Kimi dt_bias
    struct ggml_tensor * ssm_q_conv = nullptr;
    struct ggml_tensor * ssm_k_conv = nullptr;
    struct ggml_tensor * ssm_v_conv = nullptr;
    struct ggml_tensor * ssm_f_a    = nullptr;
    struct ggml_tensor * ssm_f_b    = nullptr;
    struct ggml_tensor * ssm_beta   = nullptr;
    struct ggml_tensor * ssm_g_a    = nullptr;
    struct ggml_tensor * ssm_g_b    = nullptr;
    struct ggml_tensor * ssm_o_norm = nullptr;

    // GLM-5.3 (glm-dsa) mHC hyper-connections (every layer) and DSA indexer (DSA layers)
    struct ggml_tensor * hc_attn_fn    = nullptr;
    struct ggml_tensor * hc_attn_base  = nullptr;
    struct ggml_tensor * hc_attn_scale = nullptr;
    struct ggml_tensor * hc_ffn_fn     = nullptr;
    // derived at load (not in the GGUF): the same fn weights chunk-major [K/n_split, M, n_split] for the split-K decode mat-vec; null = off
    struct ggml_tensor * hc_attn_fn_split = nullptr;
    struct ggml_tensor * ffn_gate_inp_f16 = nullptr; // glm-dsa: derived F16 copy of the F32 router matrix (LLAMA_GLM_ROUTER_F16=1), see build_glm_router_f16_weights
    struct ggml_tensor * hc_ffn_fn_split  = nullptr;
    struct ggml_tensor * hc_ffn_base   = nullptr;
    struct ggml_tensor * hc_ffn_scale  = nullptr;
    struct ggml_tensor * indexer_attn_q_b   = nullptr;
    struct ggml_tensor * indexer_attn_k     = nullptr;
    struct ggml_tensor * indexer_k_norm     = nullptr;
    struct ggml_tensor * indexer_k_norm_b   = nullptr;
    struct ggml_tensor * indexer_proj       = nullptr;
    struct ggml_tensor * indexer_kpool_ape  = nullptr;
    struct ggml_tensor * indexer_kpool_gate = nullptr;

    // Qwen3.8-Flash-Next (qwen4exp): gated residual before the token mixer and before the MoE, the QSA indexer (QSA layers; its
    // k norm is indexer_k_norm) and the n-gram (PLE) layer
    struct ggml_tensor * q4x_hc_attn_norm = nullptr, * q4x_hc_attn_down = nullptr, * q4x_hc_attn_up = nullptr, * q4x_hc_attn_inject = nullptr;
    struct ggml_tensor * q4x_hc_ffn_norm  = nullptr, * q4x_hc_ffn_down  = nullptr, * q4x_hc_ffn_up  = nullptr, * q4x_hc_ffn_inject  = nullptr;
    struct ggml_tensor * q4x_idx_q_proj = nullptr, * q4x_idx_k_proj = nullptr, * q4x_idx_q_norm = nullptr;
    struct ggml_tensor * q4x_ple_key = nullptr, * q4x_ple_value = nullptr;
    struct ggml_tensor * q4x_ple_norm_key = nullptr, * q4x_ple_norm_query = nullptr, * q4x_ple_norm_conv = nullptr, * q4x_ple_conv1d = nullptr;

    // sketch attention projections (Phase 2 — learned top-K retrieval)
    struct ggml_tensor * sketch_wq = nullptr; // [n_embd_head_k, d_sketch, n_head]
    struct ggml_tensor * sketch_wk = nullptr; // [n_embd_head_k, d_sketch, n_head_kv]
    // sk_cache stores sketched K projections updated incrementally as the KV
    // cache fills, so the graph never recomputes sketch_wk^T @ K_full per
    // ubatch (which scales O(n_kv * D_k * d_sketch) and dominates 5M wall time).
    // Layout: 3D contiguous [d_sketch * n_head_kv, kv_size_max, n_stream] —
    // identical pattern to the K cache. Viewed as 4D [d_sketch, kv_size, n_head_kv,
    // n_stream] for sketch_topk consumption.
    struct ggml_tensor * sk_cache = nullptr;

    struct llama_layer_posnet posnet;

    struct llama_layer_convnext convnext;

    struct llama_layer_shortconv shortconv;

    struct llama_layer_nextn nextn;

    struct dsv4_layer_weights dsv4;

    struct {
        struct ggml_tensor * attn_conv_dw      = nullptr;
        struct ggml_tensor * attn_conv_dw_b    = nullptr;
        struct ggml_tensor * attn_conv_grp     = nullptr;
        struct ggml_tensor * attn_conv_grp_b   = nullptr;
        struct ggml_tensor * attn_v_cur        = nullptr;
        struct ggml_tensor * attn_v_del        = nullptr;
        struct ggml_tensor * attn_qk_temp      = nullptr;

        struct ggml_tensor * attn_res_h_scale  = nullptr;
        struct ggml_tensor * attn_res_h_bias   = nullptr;
        struct ggml_tensor * attn_res_r_scale  = nullptr;
        struct ggml_tensor * attn_res_r_bias   = nullptr;

        struct ggml_tensor * ffn_res_h_scale   = nullptr;
        struct ggml_tensor * ffn_res_h_bias    = nullptr;
        struct ggml_tensor * ffn_res_r_scale   = nullptr;
        struct ggml_tensor * ffn_res_r_bias    = nullptr;

        struct ggml_tensor * gate_down         = nullptr;
        struct ggml_tensor * gate_down_b       = nullptr;
        struct ggml_tensor * gate_eda_scale    = nullptr;
        struct ggml_tensor * gate_mlp_norm     = nullptr;
        struct ggml_tensor * gate_mlp_fc1      = nullptr;
        struct ggml_tensor * gate_mlp_fc1_b    = nullptr;
        struct ggml_tensor * gate_mlp_fc2      = nullptr;
        struct ggml_tensor * gate_mlp_fc2_b    = nullptr;
        struct ggml_tensor * gate_mlp_out      = nullptr;
        struct ggml_tensor * gate_bal_bias     = nullptr;
    } zaya;

    struct inkling2_loop_layer_weights inkling;
};

struct tp_graph_state;
struct tp_model_config;
struct tp_shard_context;

struct llama_dynaexq_model_runtime;

struct llama_model {
    // Every weight slot a graph builder reads through the model struct (the top-level tensors and every pointer of every layer), in a fixed order. ONE enumeration serves
    // the trainable-parameter marking, the snapshot and the base-weight ZeRO-3 handle (docs/multi-gpu-training.md, "Base-weight ZeRO-3"): a graph that reads a weight
    // from anywhere else is not covered by it.
    template <class F> void for_each_weight_slot(F && f) {
        f(tok_embd); f(type_embd); f(pos_embd); f(tok_norm); f(tok_norm_b); f(output_norm); f(output_norm_b); f(output); f(output_b);
        f(output_norm_enc); f(cls); f(cls_b); f(cls_out); f(cls_out_b);
        f(q4x_hc_head_norm); f(q4x_hc_head_down); f(q4x_hc_head_up);   // qwen4exp's final hyper-connection mixer (null elsewhere)
        f(zaya_in_scale); f(zaya_in_bias); f(zaya_diff_output); f(zaya_diff_markov_w1); f(zaya_diff_markov_w2); f(zaya_diff_vocab_map);
        f(inkling_final_res_q); f(inkling_loop_msg_q);                  // inkling2_loop global residual & loop-message queries
        for (auto & layer : layers) {
            auto * ptrs = reinterpret_cast<struct ggml_tensor **>(&layer);
            for (size_t i = 0; i < sizeof(layer) / sizeof(struct ggml_tensor *); ++i) { f(ptrs[i]); }
        }
    }

    // base-weight ZeRO-3 shard-at-load (params.zero3_shard_load): the weights kept as a host mapping, and the device each of them would have been uploaded to
    std::map<const struct ggml_tensor *, ggml_backend_dev_t> zero3_dev;
    // Drops the resident pages of [off, off+len) bytes of `t` when `t` lives in a read-only file mapping (the page cache keeps the file; a later read faults it back in). Anything else
    // (a heap or device tensor, a writable copy) is left alone: returns false.
    bool release_host_pages(const struct ggml_tensor * t, size_t off, size_t len) const;

    llm_type type = LLM_TYPE_UNKNOWN;
    llm_arch arch = LLM_ARCH_UNKNOWN;

    std::string name = "n/a";

    llama_hparams hparams = {};
    llama_vocab   vocab;

    // DeepSeek-V4.1 Engram precomputed hash tables (kept out of hparams so hparams stays trivially copyable)
    struct dsv4_engram_tables {
        std::vector<int32_t> token_map;
        std::vector<int64_t> primes;      // [n_engram_layers * (max_ngram_size - 1) * n_heads]
        std::vector<int64_t> offsets;     // [n_engram_layers * (max_ngram_size - 1) * n_heads]
        std::vector<int64_t> multipliers; // [n_engram_layers * max_ngram_size]
    } dsv4_engram;

    // Tensor parallelism: null = off. Owned by the model; the custom-op userdata of every graph points into it, so it
    // lives exactly as long as the model (graphs and contexts never outlive their model).
    std::shared_ptr<tp_graph_state> tp_state;
    // expert parallelism (training): the loaded shard layout (set by ep_setup while loading) and the live state (set by llama_ep_attach once the group is connected)
    std::shared_ptr<struct ep_state> ep;
    int  ep_rank = 0, ep_n_ranks = 1;
    bool ep_interleaved = false;
    // what this process's load of the model cost (filled by load_tensors, read by the W13 shard-load test and the finetune log):
    // file_bytes_read = bytes read from the GGUF through the read path, resident_bytes = tensor bytes in anonymous / backend buffers, mapped_bytes = tensor bytes
    // backed by a read-only file mapping (only the pages a step touches become resident: the frozen PLE table under EP)
    struct load_stats_t { uint64_t file_bytes_read = 0; uint64_t resident_bytes = 0; uint64_t mapped_bytes = 0; };
    load_stats_t shard_load;
    void ep_setup(const struct ep_model_config & cfg, tp_shard_context & tpc);
    // Called by the loader after load_hparams: validates the config, fills `tpc` for the tensor loader and sets
    // hparams.tp_n_head_local / creates tp_state.
    void tp_setup(const tp_model_config & cfg, tp_shard_context & tpc);

    // for classifier models
    std::vector<std::string> classifier_labels;

    struct ggml_tensor * tok_embd   = nullptr;
    struct ggml_tensor * type_embd  = nullptr;
    struct ggml_tensor * pos_embd   = nullptr;
    struct ggml_tensor * tok_norm   = nullptr;
    struct ggml_tensor * tok_norm_b = nullptr;

    struct ggml_tensor * output_norm     = nullptr;
    struct ggml_tensor * output_norm_b   = nullptr;
    struct ggml_tensor * output          = nullptr;
    struct ggml_tensor * output_b        = nullptr;
    struct ggml_tensor * output_norm_enc = nullptr;

    // qwen4exp final gated-residual mixer (it is the output norm; the n-gram table is tok_embd_per_layer)
    struct ggml_tensor * q4x_hc_head_norm = nullptr, * q4x_hc_head_down = nullptr, * q4x_hc_head_up = nullptr;

    // deepseek4 head mHC mix (final hc_head: [hc*n_embd, hc] / [hc] / [1])
    struct ggml_tensor * dsv4_hc_head_fn = nullptr, * dsv4_hc_head_base = nullptr, * dsv4_hc_head_scale = nullptr;

    // ZAYA1.5 input residual scaling + diffusion draft heads (`dspark_markov`)
    struct ggml_tensor * zaya_in_scale       = nullptr;
    struct ggml_tensor * zaya_in_bias        = nullptr;
    struct ggml_tensor * zaya_diff_output    = nullptr;
    struct ggml_tensor * zaya_diff_markov_w1 = nullptr;
    struct ggml_tensor * zaya_diff_markov_w2 = nullptr;
    struct ggml_tensor * zaya_diff_vocab_map = nullptr;

    // inkling2_loop global block-attention-residual final query & loop message queries
    struct ggml_tensor * inkling_final_res_q = nullptr;
    struct ggml_tensor * inkling_loop_msg_q  = nullptr;

    // classifier
    struct ggml_tensor * cls       = nullptr;
    struct ggml_tensor * cls_b     = nullptr;
    struct ggml_tensor * cls_out   = nullptr;
    struct ggml_tensor * cls_out_b = nullptr;

    struct ggml_tensor * conv1d   = nullptr;
    struct ggml_tensor * conv1d_b = nullptr;

    // gemma3n altup
    struct ggml_tensor * tok_embd_per_layer   = nullptr;
    struct ggml_tensor * altup_proj           = nullptr;
    struct ggml_tensor * altup_unembd_proj    = nullptr;
    struct ggml_tensor * per_layer_model_proj = nullptr;
    struct ggml_tensor * per_layer_proj_norm  = nullptr;

    std::vector<llama_layer> layers;

    // LittleBit linears (loader: blk.N.<linear>.weight.lb.* tensors in the GGUF). The key is the shape-only placeholder
    // that sits in the layer struct where the dense weight would be; build_lora_mm swaps the matmul for the factored op.
    llama_littlebit_map littlebit;
    // owns the placeholders; no_alloc, never given a backend buffer
    ggml_context_ptr littlebit_ctx;

    // Optional DynaExq async FP8/F16 hot-expert promotion runtime (non-null when --dynaexq-budget-gb > 0)
    std::unique_ptr<llama_dynaexq_model_runtime> dynaexq;

    //Dense linear projections for SentenceTransformers models like embeddinggemma
    // For Sentence Transformers models structure see
    // https://sbert.net/docs/sentence_transformer/usage/custom_models.html#structure-of-sentence-transformer-models
    struct ggml_tensor * dense_2_out_layers = nullptr;
    struct ggml_tensor * dense_3_out_layers = nullptr;

    // Shortcut head weights (loaded via llama_model_load_shortcut from a
    // medusa GGUF).  When present, the graph builder adds MLP branches at
    // each head's layer that compute draft logits inside the target graph.
    static constexpr int LLAMA_MAX_SHORTCUT_HEADS = 8;
    struct ggml_tensor * shortcut_up  [LLAMA_MAX_SHORTCUT_HEADS] = {};
    struct ggml_tensor * shortcut_down[LLAMA_MAX_SHORTCUT_HEADS] = {};
    int32_t              shortcut_layers[LLAMA_MAX_SHORTCUT_HEADS] = {};
    int32_t              n_shortcut_heads = 0;
    int32_t              shortcut_primary_head = -1; // -1 = last head (deepest layer)
    ggml_context       * ctx_shortcut = nullptr;
    ggml_backend_buffer_t buf_shortcut = nullptr;

    // gguf metadata
    std::unordered_map<std::string, std::string> gguf_kv;

    // list of devices used in this model
    std::vector<ggml_backend_dev_t> devices;

    // for quantize-stats only
    std::vector<std::pair<std::string, struct ggml_tensor *>> tensors_by_name;

    // for keeping track of associated LoRA adapters
    std::unordered_set<llama_adapter_lora *> loras;

    int64_t t_load_us  = 0;
    int64_t t_start_us = 0;

    explicit llama_model(const struct llama_model_params & params);
    ~llama_model();

    void load_stats  (llama_model_loader & ml);
    void load_arch   (llama_model_loader & ml);
    void load_hparams(llama_model_loader & ml);
    void load_vocab  (llama_model_loader & ml);
    void build_glm_router_f16_weights(); // per MoE layer: F16 copy of the F32 router (layer.ffn_gate_inp_f16), opt-in
    void build_glm_mhc_splitk_weights(); // per layer: chunk-major copies of the mHC fn weights (layer.hc_*_fn_split), see llama-model.cpp
    void build_glm_dsa_absorb_weights(); // per DSA layer: F32 W_k^T from wkv_b into layer.wk_b (see llama-model.cpp)
    bool load_tensors(llama_model_loader & ml); // returns false if cancelled by progress_callback

    std::string arch_name() const;
    std::string type_name() const;

    std::string desc() const;

    size_t size() const; // file size
    size_t n_tensors() const;
    size_t n_devices() const;

    uint32_t n_gpu_layers() const;
    llama_split_mode split_mode() const;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // total number of parameters in the model
    uint64_t n_elements() const;

    void print_info() const;

    ggml_backend_dev_t dev_layer(int il) const;
    ggml_backend_dev_t dev_output() const;

    ggml_backend_buffer_type_t select_buft(int il) const;

    bool has_tensor_overrides() const;

    const struct ggml_tensor * get_tensor(const char * name) const;

    float get_rope_freq_base (const llama_cparams & cparams, int il) const;
    float get_rope_freq_scale(const llama_cparams & cparams, int il) const;

    ggml_tensor * get_rope_factors(const llama_cparams & cparams, int il) const;

    // TODO: move this to new llm_arch_model_i interface
    llama_memory_i * create_memory(const llama_memory_params & params, const llama_cparams & cparams) const;

    // TODO: move this to new llm_arch_model_i interface
    ggml_cgraph * build_graph(const llm_graph_params & params) const;

private:
    llama_model_params params;

    struct impl;
    std::unique_ptr<impl> pimpl;
};

const char * llm_type_name(llm_type type);

// For internal test use
// TODO: remove
const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model * model);
