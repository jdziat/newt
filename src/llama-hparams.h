#pragma once

#include "llama.h"

#include <array>
#include <bitset>
#include <cassert>
#include <cmath>

// bump if necessary
#define LLAMA_MAX_LAYERS  512
#define LLAMA_MAX_EXPERTS 1024 // Kimi K3
#define LLAMA_MAX_PLE_NGRAM 8  // qwen4exp, deepseek41 (all hash modules)
#define LLAMA_MAX_PLE_HEADS 64 // qwen4exp, deepseek41 (all hash modules)

enum llama_expert_gating_func_type {
    LLAMA_EXPERT_GATING_FUNC_TYPE_NONE           = 0,
    LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX        = 1,
    LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID        = 2,
    LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT = 3, // applied to the router weights instead of the logits
    LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS  = 4,
};

enum llama_swa_type {
    LLAMA_SWA_TYPE_NONE      = 0,
    LLAMA_SWA_TYPE_STANDARD  = 1,
    LLAMA_SWA_TYPE_CHUNKED   = 2,
    LLAMA_SWA_TYPE_SYMMETRIC = 3,
};

// how the non-causal mask should be constructed with llama_set_causal_attn(ctx, false)
// (e.g. mtmd decoding image tokens)
enum llama_non_causal_type {
    LLAMA_NON_CAUSAL_TYPE_ALL      = 0, // all layers non-causal, SWA still applied (gemma 3, qwen-vl, ...)
    LLAMA_NON_CAUSAL_TYPE_SWA_ONLY = 1, // SWA layers non-causal, dense layers stay causal (gemma 4)
    LLAMA_NON_CAUSAL_TYPE_SWA_FULL = 2, // all layers non-causal, SWA not applied between tokens of the current ubatch (deepseek 4)
    LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY = 3, // dense layers non-causal, SWA layers stay causal (lfm3 d1)
};

// M-RoPE: which input position slot feeds each RoPE section
enum llama_rope_section_order {
    LLAMA_ROPE_SECTION_ORDER_UNSPECIFIED = -1,
    LLAMA_ROPE_SECTION_ORDER_TYXZ        = 0, // default, slot i feeds section i
    LLAMA_ROPE_SECTION_ORDER_ZYXT        = 1, // MiniCPM-V 4.7: time last
};

// forward declaration; full definition in llama-graph.h
enum llm_ffn_op_type : int;

struct llama_hparams_posnet {
    uint32_t n_embd;
    uint32_t n_layer;
};

struct llama_hparams_convnext {
    uint32_t n_embd;
    uint32_t n_layer;
};

struct llama_hparams {
    // note: use the `_impl` suffix to avoid name conflict between members and getters
    //       for example: n_embd_out() vs n_embd_out_impl

    bool vocab_only;
    bool rope_finetuned;
    bool use_par_res;
    bool swin_norm;
    bool norm_before_residual = false;
    bool norm_before_fc       = false;

    uint32_t n_ctx_train; // context size the model was trained on
    uint32_t n_embd;
    uint32_t n_layer_all;
    uint32_t n_layer_nextn = 0;
    uint32_t n_layer_decision = 0; // trailing blocks that form the decision head

    // granite-switch: index of the single-head "router" KV layer that encodes
    // per-token adapter selection. -1 when the model has no such layer.
    int32_t  router_layer = -1;
    uint32_t n_expert = 0;
    uint32_t n_rel_attn_bkts = 0;
    uint32_t n_value_expert      = 0; // MoVA value experts (K2 Horizon)
    uint32_t n_value_expert_used = 0;

    // TODO: this needs to be reworked
    int32_t  n_layer_kv_from_start = -1; // if non-negative, the first n_layer_kv_from_start layers have KV cache

    // layer il reads the KV cache of layer kv_source_impl[il] (own cache if equal to il)
    std::array<uint32_t, LLAMA_MAX_LAYERS> kv_source_impl;

    // different head size for full_attention and SWA layers
    uint32_t n_embd_head_k_full; // dimension of keys (d_k). d_q is assumed to be the same, but there are n_head q heads, and only n_head_kv k-v heads
    uint32_t n_embd_head_v_full; // dimension of values (d_v) aka n_embd_head
    uint32_t n_embd_head_k_swa;
    uint32_t n_embd_head_v_swa;

    // different RoPE dimensions for full_attention and SWA layers
    uint32_t n_rot_full;
    uint32_t n_rot_swa;

    // note: deepseek2 using MLA converts into MQA with larger heads, then decompresses to MHA
    uint32_t n_embd_head_k_mla_impl = 0;
    uint32_t n_embd_head_v_mla_impl = 0;

    // for WavTokenizer
    struct llama_hparams_posnet   posnet;
    struct llama_hparams_convnext convnext;

    uint32_t n_shortconv_l_cache  = 0;
    uint32_t n_sconv_channels     = 0;

    std::array<uint32_t, LLAMA_MAX_LAYERS> n_head_arr;
    std::array<uint32_t, LLAMA_MAX_LAYERS> n_head_kv_arr;
    std::array<uint32_t, LLAMA_MAX_LAYERS> n_ff_arr;

    // per-layer expert feed-forward size
    std::array<uint32_t, LLAMA_MAX_LAYERS> n_ff_exp_arr;
    // per-layer top-k expert routing count
    std::array<uint32_t, LLAMA_MAX_LAYERS> n_expert_used_arr;

    uint32_t n_layer_dense_lead = 0;
    uint32_t n_lora_q           = 0;
    uint32_t n_lora_kv          = 0;
    uint32_t n_ff_shexp         = 0;
    uint32_t n_ff_chexp         = 0;
    uint32_t n_expert_shared    = 0;
    uint32_t n_norm_groups      = 0;
    uint32_t n_expert_groups    = 0;
    uint32_t n_group_used       = 0;
    uint32_t n_group_experts    = 0;

    // MLA + SWA (i.e. dots3note)
    uint32_t n_lora_kv_swa           = 0;
    uint32_t n_embd_head_k_mla_swa   = 0;
    uint32_t n_embd_head_v_mla_swa   = 0;

    float    expert_group_scale   = 0.05f;
    float    expert_weights_scale = 0.0f;
    bool     expert_weights_norm  = false;
    bool     router_bias_on_logits = false;
    float    relu_clamp = 0.0f;
    float    expert_weights_norm_eps = 0.0f; // > 0: weights / (sum + eps), else the sum is clamped
    bool     expert_router_f32    = false;   // compute the router logits in F32
    uint32_t expert_gating_func   = LLAMA_EXPERT_GATING_FUNC_TYPE_NONE;
    uint32_t moe_every_n_layers   = 0;
    uint32_t moe_latent_size      = 0;

    float f_norm_eps;
    float f_norm_rms_eps;
    float f_norm_group_eps;
    float f_norm_rms_eps_latent = 0.0f; // RMS norm of the MLA q/kv latents (Raon-1 mini)

    // post norms use their own epsilon
    float f_post_norm_eps = 0.0f;

    float f_attn_logit_softcapping   = 50.0f;
    float f_router_logit_softcapping = 30.0f;
    float f_final_logit_softcapping  = 30.0f;

    // for RWKV
    uint32_t rescale_every_n_layers = 0;
    uint32_t time_mix_extra_dim     = 0;
    uint32_t time_decay_extra_dim   = 0;
    uint32_t wkv_head_size          = 0;
    uint32_t token_shift_count      = 2;
    uint32_t n_lora_decay           = 0;
    uint32_t n_lora_iclr            = 0;
    uint32_t n_lora_value_res_mix   = 0;
    uint32_t n_lora_gate            = 0;

    float    rope_attn_factor = 1.0f;
    float    rope_freq_base_train;
    float    rope_freq_base_train_swa  = 10000.0f;
    float    rope_freq_scale_train;
    float    rope_freq_scale_train_swa = 1.0f;
    float    rope_scaling_alpha        = 0.0f;  // NTK-aware alpha for XDRoPE

    uint32_t n_ctx_orig_yarn;
    float    rope_yarn_log_mul = 0.0f;

    float    yarn_ext_factor  = -1.0f;
    float    yarn_attn_factor =  1.0f;
    float    yarn_beta_fast   = 32.0f;
    float    yarn_beta_slow   =  1.0f;

    std::array<int, 4> rope_sections;

    enum llama_rope_section_order rope_section_order = LLAMA_ROPE_SECTION_ORDER_TYXZ;

    // Per-layer RoPE enable flags (1 = use RoPE, 0 = NoPE)
    // by default, all layers use RoPE (controlled by rope_finetuned)
    std::array<uint32_t, LLAMA_MAX_LAYERS> rope_pattern;

    // Sliding Window Attention (SWA)
    llama_swa_type swa_type = LLAMA_SWA_TYPE_NONE;
    // the size of the sliding window (0 - no SWA)
    uint32_t n_swa = 0;

    // see llama_non_causal_type
    // note: for SWA_FULL, older tokens (outside the current ubatch) are still window-clipped
    llama_non_causal_type non_causal_type = LLAMA_NON_CAUSAL_TYPE_ALL;

    // if is_swa_impl[il] == 1, then layer il is SWA
    // if is_swa_impl[il] == 0, then layer il is dense (i.e. non-SWA)
    // by default, all layers are dense
    // note: using uint32_t type for compatibility reason
    std::array<uint32_t, LLAMA_MAX_LAYERS> is_swa_impl;

    // for hybrid state space models
    std::array<uint32_t, LLAMA_MAX_LAYERS> is_recr_impl;

    // for State Space Models
    uint32_t ssm_d_conv  = 0;
    uint32_t ssm_d_inner = 0;
    uint32_t ssm_d_state = 0;
    uint32_t ssm_dt_rank = 0;
    uint32_t ssm_n_group = 0;
    uint32_t ssm_householder_count = 0;
    float    ssm_decay_min = 0.0f;
    float    ssm_norm_eps = 0.0f; // 0 = use f_norm_rms_eps

    // for MiniMax-Text-01 linear attention
    uint32_t n_embd_head_la = 0;

    // for Kimi Linear KDA
    uint32_t n_embd_head_kda = 0;
    bool     kda_safe_gate = false;

    // for ZAYA1 CCA layers: q + k channels in the conv state
    uint32_t n_cca_qk = 0;

    // for ZAYA1: width of the router MLP
    uint32_t n_router_hidden = 0;

    // kimi-k3
    uint32_t n_expert_latent      = 0;      // routed_expert_hidden_size (0 = experts run at n_embd)
    uint32_t attn_res_block_size  = 0;      // 0 = no cross-layer attention residuals
    float    kda_gate_lower_bound = -INFINITY;
    float    situ_beta            = 1.0f;
    float    situ_linear_beta     = 0.0f;   // 0 = no linear-beta transform on the up branch

    // hrm-text (looped H/L stacks)
    uint32_t n_hrm_layers_per_stack = 0;
    uint32_t n_hrm_h_cycles = 0;
    uint32_t n_hrm_l_cycles = 0;
    bool     hrm_prefix_lm = false;

    // metis16 (passes over shared layers, depth memory)
    uint32_t metis_n_pass         = 0;
    uint32_t metis_n_mem          = 0;
    uint32_t metis_n_route        = 0;
    uint32_t metis_pass_lora_rank = 0;
    float    metis_cont_limit     = 0.0f;

    // limite
    float    f_xsa_eps = 0.0f;
    std::array<float, 3> final_logit_sigmoid_capping = {}; // scale, shift, temperature
    uint32_t n_mudd_ff   = 0;
    uint32_t n_mudd_taps = 0;
    std::array<int32_t, LLAMA_MAX_LAYERS> mudd_tap_idx; // [n_layer][n_mudd_taps], -1 = no mixing

    // inkling2
    uint32_t n_relative        = 0;
    uint32_t n_relative_extent = 0;
    uint32_t n_vocab_unpadded  = 0;
    uint32_t n_vocab_padded    = 0;
    uint32_t n_log_scale_floor = 0;
    float    f_log_scale_alpha = 0.0f;
    float    f_qk_clip         = 0.0f;
    float    f_relative_clip   = 0.0f;

    // for GLM-5.3 (glm-dsa): mHC hyper-connections and the DSA indexer
    uint32_t hc_mult           = 0;
    uint32_t hc_sinkhorn_iters = 0;
    float    hc_eps            = 0.0f;
    uint32_t index_topk        = 0;
    uint32_t indexer_head_dim  = 0;
    uint32_t indexer_pool_size = 0;
    uint32_t n_embd_head_qk_nope_dsa = 0; // MLA nope dim (qk_rope is 0, so this is the whole q/k head)
    // per-layer type for glm-dsa: true = DSA (MLA + indexer), false = KDA (recurrent, n_head_kv == 0)
    std::array<bool, LLAMA_MAX_LAYERS> dsa_layer_arr{};
    // glm-dsa: the GGUF holds only the MTP / NextN layer(s) (+ token_embd / output): an MTP draft model. Its graph is the
    // MTP head (models/glm-dsa.cpp), its memory a DSA cache of the NextN layer(s) only
    bool nextn_only = false;

    // Qwen3.8-Flash-Next (qwen4exp), see models/qwen4exp.cpp. hc_mult = the residual stream count (hyper_connection.count),
    // indexer_n_head / indexer_head_dim are shared with glm-dsa; q4x_ratio[il] > 0 marks a QSA layer (block size), whose K
    // cache row also carries the raw indexer key: n_embd_k_gqa(il) = n_head_kv * head_dim + indexer_head_dim.
    uint32_t q4x_hc_low_rank = 0;
    uint32_t q4x_idx_top_k   = 0;   // token budget; the selection keeps q4x_idx_top_k / ratio whole blocks + the tail
    std::array<uint32_t, LLAMA_MAX_LAYERS> q4x_ratio{};
    // n-gram hash embedding (PLE) on one layer: rows = (mix_n mod vocab[h]) + offset[h], mix_n = XOR_j t_{i-j} * mult[j]
    int32_t  q4x_ple_layer        = -1;
    uint32_t q4x_ple_ngram        = 0;
    uint32_t q4x_ple_heads_per_ngram = 0;
    uint32_t q4x_ple_n_heads      = 0;   // (ngram - 1) * heads_per_ngram
    uint32_t q4x_ple_head_dim     = 0;   // embedding_length_per_layer_input
    uint32_t q4x_ple_conv_kernel  = 0;   // dilation = ngram
    int32_t  q4x_ple_eos          = -1;
    int32_t  q4x_ple_image_token  = -1;  // -1: absent from the file (embeddings-only batches then hash as EOS)
    int32_t  q4x_ple_video_token  = -1;  // <|video_pad|>: the key, else the vocab entry of that name (filled after the vocab is loaded); -1: none, a video batch hashes as an image
    std::array<uint64_t, 8>  q4x_ple_mult{};
    std::array<uint32_t, 64> q4x_ple_offset{};
    std::array<uint32_t, 64> q4x_ple_vocab{};
    bool     is_q4x_qsa(uint32_t il) const { return il < LLAMA_MAX_LAYERS && q4x_ratio[il] > 0; }
    // PLE dilated-conv history kept per sequence in the recurrent row behind the GDN conv state: (kernel - 1) * ngram rows of hc * n_embd
    uint32_t q4x_ple_conv_state() const { return q4x_ple_layer < 0 ? 0 : (q4x_ple_conv_kernel - 1) * q4x_ple_ngram * hc_mult * n_embd; }

    // DeepSeek V4 Flash (deepseek4). hc_mult / hc_sinkhorn_iters / hc_eps, index_topk, indexer_n_head / indexer_head_dim,
    // n_lora_q and expert_weights_scale (route_scale) are shared with glm-dsa.
    // Per-layer compression ratio of the main layers (0 = window attention only, 4 = overlap compressor + indexer, 128 = compressor only);
    // the GGUF array also carries the DSpark / mtp stage entries (blk.n_layer + k), see dsv4_mtp_ratio.
    std::array<uint32_t, LLAMA_MAX_LAYERS> dsv4_compress_ratio{};
    std::array<uint32_t, 8> dsv4_mtp_ratio{};
    uint32_t dsv4_n_mtp           = 0;   // mtp / DSpark stage blocks present in the file (blk.n_layer .. n_layer + dsv4_n_mtp - 1)
    bool     dsv4_dspark_only     = false;   // deepseek4.dspark.only: a stage-only draft GGUF (convert --mtp-only): stages + embed + head, the main layers 0..n_layer-1 are NOT in the file
    uint32_t dsv4_window          = 0;   // sliding_window
    uint32_t dsv4_o_groups        = 0;
    uint32_t dsv4_n_hash_layers   = 0;   // layers [0, n) route by tid2eid, the rest by gate.bias (a --layers subset: n counts the kept layers of the original hash prefix)
    // layer subset (converter --layers): the checkpoint layer each loaded layer came from (identity when the GGUF has no original_layer_ids)
    std::array<uint32_t, LLAMA_MAX_LAYERS> dsv4_orig_layer{};
    bool     dsv4_is_subset       = false;
    float    dsv4_swiglu_limit    = 0.0f;
    float    dsv4_compress_rope_theta = 0.0f;
    uint32_t dsv4_dspark_block_size  = 0;
    uint32_t dsv4_dspark_noise_token = 0;
    uint32_t dsv4_dspark_markov_rank = 0;
    uint32_t dsv4_dspark_n_target = 0;
    std::array<uint32_t, 8> dsv4_dspark_target_layers{};   // layers whose output feeds the DSpark stages (40,41,42 in the real model)
    // DeepSeek-V4.1-Flash-1214 (v41 mode): pipelined mHC, CSA2 (ratio 0/1/2, shared KV/indexer, two-level candidates), Engram, MTP expert counts
    static constexpr uint32_t DSV4_MAX_ENGRAM_LAYERS = 16;
    bool     dsv4_v41                     = false;
    std::array<bool, LLAMA_MAX_LAYERS> dsv4_is_kv_source_arr{};
    std::array<bool, LLAMA_MAX_LAYERS> dsv4_is_index_source_arr{};
    int32_t  dsv4_candidate_source_layer  = -1;
    uint32_t dsv4_candidate_topk_blocks   = 0;
    uint32_t dsv4_candidate_block_size    = 0;
    uint32_t dsv4_dspark_n_expert         = 0;
    uint32_t dsv4_dspark_n_expert_used    = 0;
    // Engram scalar/fixed metadata (large tables live on llama_model::dsv4_engram to keep hparams trivially copyable)
    uint32_t dsv4_n_engram_layers = 0;
    std::array<uint32_t, DSV4_MAX_ENGRAM_LAYERS> dsv4_engram_layer_ids{};
    std::array<uint32_t, DSV4_MAX_ENGRAM_LAYERS> dsv4_engram_num_embeddings{};
    uint32_t dsv4_engram_max_ngram_size        = 0;
    uint32_t dsv4_engram_vocab_size            = 0;
    uint32_t dsv4_engram_n_heads               = 0;
    uint32_t dsv4_engram_head_dim              = 0;
    uint32_t dsv4_engram_pad_token_id          = 0;
    uint32_t dsv4_engram_compressed_vocab_size = 0;

    uint32_t compress_ratio(uint32_t il) const { return il < LLAMA_MAX_LAYERS ? dsv4_compress_ratio[il] : 0; }
    bool     dsv4_is_hash_layer(uint32_t il) const { return il < dsv4_n_hash_layers; }
    uint32_t dsv4_original_layer(uint32_t il) const { return il < LLAMA_MAX_LAYERS ? dsv4_orig_layer[il] : il; }
    bool     dsv4_is_kv_source(uint32_t il) const { return il < LLAMA_MAX_LAYERS && dsv4_is_kv_source_arr[il]; }
    bool     dsv4_is_index_source(uint32_t il) const { return il < LLAMA_MAX_LAYERS && dsv4_is_index_source_arr[il]; }
    int      dsv4_engram_index(uint32_t il) const {
        for (uint32_t i = 0; i < dsv4_n_engram_layers; ++i) {
            if (dsv4_engram_layer_ids[i] == il) { return (int) i; }
        }
        return -1;
    }
    bool     dsv4_engram_enabled() const { return dsv4_n_engram_layers > 0; }
    uint32_t dsv4_engram_n_hash_cols() const {
        return dsv4_engram_max_ngram_size > 1 ? (dsv4_engram_max_ngram_size - 1) * dsv4_engram_n_heads : 0;
    }

    // Inkling-2-Loop (ThinkingMachines Inkling-2-Mini): 3-pass looped MoE with block attention residuals,
    // hidden-conditioned relative position bias, per-token attention sinks, static/dynamic short convs, and softcapped SwiGLU.
    uint32_t inkling_loop_start          = 0;
    uint32_t inkling_loop_end            = 0;
    uint32_t inkling_loop_num_passes     = 1;
    uint32_t inkling_loop_gate_rank      = 0;
    uint32_t inkling_attn_res_block_size = 0;
    uint32_t inkling_d_rel               = 0;
    uint32_t inkling_rel_extent          = 0;
    uint32_t inkling_log_scale_n_floor   = 8192;
    float    inkling_qk_l2_clip          = 22.627417f;
    float    inkling_rel_l2_clip         = 8.0f;
    float    inkling_log_scale_alpha     = 0.1f;
    float    inkling_mlp_gate_softcap    = 4.0f;
    float    inkling_mlp_up_softcap      = 25.0f;

    uint32_t n_layer_cache() const {
        const uint32_t nl = n_layer();
        if (inkling_loop_num_passes > 1 && inkling_loop_end > inkling_loop_start) {
            return nl + (inkling_loop_num_passes - 1) * (inkling_loop_end - inkling_loop_start);
        }
        return nl;
    }

    uint32_t physical_layer(uint32_t cache_il) const {
        const uint32_t nl = n_layer();
        if (cache_il < nl) {
            return cache_il;
        }
        if (inkling_loop_num_passes > 1 && inkling_loop_end > inkling_loop_start) {
            const uint32_t n_loop = inkling_loop_end - inkling_loop_start;
            const uint32_t extra  = cache_il - nl;
            if (extra < (inkling_loop_num_passes - 1) * n_loop) {
                return inkling_loop_start + (extra % n_loop);
            }
        }
        return cache_il;
    }

    // for hybrid state space models (legacy Newt array, kept in sync with is_recr_impl)
    std::array<bool, LLAMA_MAX_LAYERS> recurrent_layer_arr{};

    bool ssm_dt_b_c_rms = false;

    float f_clamp_kqv      = 0.0f;
    float f_max_alibi_bias = 0.0f;
    float f_logit_scale    = 0.0f;

    // Additional scale factors (Granite/Granite MoE)
    float f_residual_scale  = 0.0f;
    float f_embedding_scale = 0.0f;
    float f_attention_scale = 0.0f;

    // grok-2
    float    f_attn_out_scale = 0.0f;
    uint32_t attn_temp_length = 0;

    float    f_attn_value_scale = 0.0f;

    bool causal_attn   = true;
    bool use_alibi     = false;
    bool hadamard      = false; // TurboQuant: weights use Hadamard rotation
    bool attn_soft_cap = false;
    bool use_kq_norm   = false;

    // for Classifiers
    uint32_t n_cls_out = 1;

    // input embedding dimension (0 = use n_embd)
    uint32_t n_embd_inp_impl = 0;

    // encoder input embedding dimension (0 = use n_embd_inp())
    // e.g. the eagle3 encoder fuses target_layers * target_hidden features
    uint32_t n_embd_inp_enc_impl = 0;

    // output embedding dimension (0 = use n_embd)
    uint32_t n_embd_out_impl = 0;

    // width of the hidden state read by the NextN/MTP head (0 = use n_embd_out())
    // e.g. hyper-connection models pass all hc residual streams
    uint32_t n_embd_nextn_impl = 0;

    // output vocabulary size (0 = use the tokenizer vocabulary size)
    uint32_t n_vocab_out_impl = 0;

    uint32_t dflash_block_size       = 0;
    uint32_t dflash_conv_kernel_size = 0;
    uint32_t dflash_conv_group_size  = 0;
    uint32_t dflash_selector_rank    = 0;
    uint32_t dflash_selector_top_k   = 0;
    bool     dflash_softcap_post     = false; // DFlash2 softcaps the selector scores instead of the logits
    bool     dspark_f_rnn            = false; // rnn markov head reads f_rnn from embd_state
    uint32_t dflash_lm_head_rank     = 0;     // EAGLE-4 low-rank candidate vocabulary head rank (0 = disabled)
    uint32_t dflash_lm_head_top_k    = 0;     // EAGLE-4 shortlist size for exact lm_head rerank (0 = low-rank only)
    uint32_t lilicorr_hidden_size    = 0;
    uint32_t lilicorr_candidate_topk = 0;
    uint32_t lilicorr_num_heads      = 0;
    uint32_t lilicorr_layers         = 0;
    float    lilicorr_vector_eps     = 0.0f;
    float    lilicorr_logit_scale    = 0.0f;

    // llama4 smallthinker
    uint32_t n_moe_layer_step        = 0;
    uint32_t n_no_rope_layer_step    = 4;
    uint32_t n_attn_temp_floor_scale = 0;
    float    f_attn_temp_scale       = 0.0f;
    float    f_attn_temp_offset      = 0.0f; // offset position index
    // use (1 + (pos + offset) / floor_scale) ^ scale instead of the llama4 log form
    bool     attn_temp_pow           = false;

    // realtime models: number of tokens the output lags behind the audio input
    uint32_t n_tokens_delay          = 0;

    // each sequence is paired with an unconditional one
    bool     classifier_free_guidance = false;

    // gemma3n altup
    uint32_t n_altup      = 4; // altup_num_inputs
    uint32_t i_altup_act  = 0; // altup_active_idx
    uint32_t laurel_rank  = 64;

    // ZAYA1.5 CCA + EDA Router + Self-Speculative Diffusion
    uint32_t zaya_cca_time0         = 0;
    uint32_t zaya_cca_time1         = 0;
    uint32_t zaya_router_hidden     = 0;
    uint32_t zaya_diff_block_size   = 0;
    uint32_t zaya_diff_markov_rank  = 0;
    uint32_t zaya_diff_mask_token   = 0;
    uint32_t n_embd_altup = 256;

    // needed for sentence-transformers dense layers
    uint32_t dense_2_feat_in  = 0;  // in_features of the 2_Dense
    uint32_t dense_2_feat_out = 0;  // out_features of the 2_Dense
    uint32_t dense_3_feat_in  = 0;  // in_features of the 3_Dense
    uint32_t dense_3_feat_out = 0;  // out_features of the 3_Dense

    // xIELU
    std::array<float, LLAMA_MAX_LAYERS> xielu_alpha_n;
    std::array<float, LLAMA_MAX_LAYERS> xielu_alpha_p;
    std::array<float, LLAMA_MAX_LAYERS> xielu_beta;
    std::array<float, LLAMA_MAX_LAYERS> xielu_eps;

    // DSA (deepseek sparse attention)
    uint32_t indexer_n_head    = 0;
    uint32_t indexer_head_size = 0;
    uint32_t indexer_top_k     = 0;
    uint32_t indexer_kpool     = 0; // k-pool size
    bool     indexer_kpool_select_tail = true;
    // head-size slots per cached indexer row, the last one holds the pooled key
    uint32_t indexer_kpool_row = 3;
    // pools are consecutive cells in sequence order, not runs of consecutive positions
    bool     indexer_kpool_by_order = false;
    // MSA
    uint32_t indexer_block_size  = 0;
    uint32_t indexer_local_blocks = 0;

    // Indexer is "full" (1) or "shared" (0)
    // Shared indexers reuse top-k from previous full layer
    std::array<uint32_t, LLAMA_MAX_LAYERS> is_indexer_full_impl;

    // DeepSeek-V4
    uint32_t dsv4_o_group_count        = 0;
    uint32_t dsv4_o_lora_rank          = 0;
    uint32_t dsv4_hc_mult              = 0;
    bool     dsv4_hc_single_pass       = false; // DeepSeek-V4.1 DSpark draft: lagged pre-mix, no hc_head
    uint32_t dsv4_hc_sinkhorn_iters    = 0;
    uint32_t dsv4_hash_layer_count     = 0;
    float    dsv4_compress_rope_base   = 0.0f;
    float    dsv4_hc_eps               = 0.0f;
    std::array<uint32_t, LLAMA_MAX_LAYERS> dsv4_compress_ratios;

    // deepseek41
    std::array<int32_t, LLAMA_MAX_LAYERS> dsv41_kv_src;   // layer whose compressed KV this layer reads, -1 = none
    std::array<int32_t, LLAMA_MAX_LAYERS> dsv41_topk_src; // layer whose top-k this layer uses, -1 = none
    int32_t  dsv41_cand_src         = -1;    // -1 = no candidate block selection
    uint32_t dsv41_cand_topk_blocks = 0;
    uint32_t dsv41_cand_block_size  = 0;

    // 0 = full rank (DeepSeek-V4)
    uint32_t hc_low_rank = 0;

    // scale of the hyper-connection post gate (DeepSeek-V4 hardcodes 2.0)
    float    hc_magnitude = 0.0f;

    uint32_t ple_ngram_size      = 0;
    uint32_t ple_heads_per_ngram = 0;
    uint32_t ple_conv_kernel     = 0;
    uint32_t ple_n_heads         = 0;   // (ngram_size - 1) * heads_per_ngram
    uint32_t ple_head_dim        = 0;
    uint32_t ple_eos_token_id    = 0;
    // the id the PLE hash stands in at image positions; 0 makes the loader fall back to EOS
    uint32_t ple_image_token_id  = 0;
    // the id the KV cells record at embedding (image) positions for the n-gram history; LLAMA_TOKEN_NULL = none
    llama_token ple_embd_token   = LLAMA_TOKEN_NULL;
    // hash constant sets, stored back to back: 1 shared by all PLE layers (qwen4exp), or 1 per PLE layer in layer order (deepseek41)
    uint32_t ple_n_modules       = 1;
    // deepseek41 Engram: the token that pads the n-gram history, an index into llama_model::engram_token_map
    uint32_t engram_pad_id       = 0;
    // the file lists PLE layer indices, so this is never a per-layer gguf array and can hold one bit per layer
    std::bitset<LLAMA_MAX_LAYERS> is_ple_impl;
    // the hash multipliers reach ~2e13 and have to stay 64-bit
    std::array<uint64_t, LLAMA_MAX_PLE_NGRAM>  ple_layer_multipliers;
    // head offsets and vocab sizes are token-space indices; the gather truncates them to int32 anyway
    std::array<uint32_t, LLAMA_MAX_PLE_HEADS>  ple_head_offsets;
    std::array<uint32_t, LLAMA_MAX_PLE_HEADS>  ple_head_vocab_sizes;

    bool is_ple(uint32_t il) const;

    // PLE conv history rows: (kernel - 1) * ngram_size; 0 without a PLE module
    uint32_t ple_conv_state() const;

    // qwen3vl deepstack
    // When parsed from GGUF, this implies the first N layers consume the first
    // N deepstack embeddings. Use deepstack_mapping_arr if you need a more
    // complex mapping. If using deepstack_mapping_arr, also make sure to set
    // n_deepstack_layers to the number of unique deepstack layers so that
    // n_embd_imp is accurate (see granite.cpp).
    // TODO: can be expressed via the `new n_embd_inp_impl` and remove this param
    uint32_t n_deepstack_layers = 0;

    // deepstack layer array (Granite4 Vision)
    // -1  => no deepstack
    // >=0 => input embedding index for deepstack injection
    std::array<int32_t, LLAMA_MAX_LAYERS> deepstack_mapping_arr;

    // gemma4 per-layer embedding
    uint32_t n_embd_per_layer = 0;

    // needed by encoder-decoder models (e.g. T5, FLAN-T5)
    // ref: https://github.com/ggml-org/llama.cpp/pull/8141
    llama_token dec_start_token_id = LLAMA_TOKEN_NULL;
    uint32_t    dec_n_layer        = 0;

    enum llama_pooling_type      pooling_type            = LLAMA_POOLING_TYPE_NONE;
    enum llama_pooling_type      pooling_type_cls        = LLAMA_POOLING_TYPE_UNSPECIFIED; // pooling before the classifier head (RANK)
    enum llama_rope_type         rope_type               = LLAMA_ROPE_TYPE_NONE;
    enum llama_rope_scaling_type rope_scaling_type_train = LLAMA_ROPE_SCALING_TYPE_NONE;

    // Resolved FFN gated activation flavor for archs that read
    // `<arch>.hidden_activation` from the GGUF (e.g. ModernBert derivatives).
    // Defaults to LLM_FFN_NONE (sentinel = 0); the mapping from the GGUF
    // string to a real op is done at hparam-load time via
    // llm_ffn_op_type_from_string() in llama-model.cpp, mirroring how
    // rope_scaling_type_train is handled.
    enum llm_ffn_op_type llm_ffn_op;
    enum ggml_unary_op   act_cls = GGML_UNARY_OP_TANH; // activation of the classifier head (RANK)

    // Step35: optional per-layer clamps for (Swi)GLU
    std::array<float, LLAMA_MAX_LAYERS> swiglu_clamp_exp; // clamping for expert FFN
    std::array<float, LLAMA_MAX_LAYERS> swiglu_clamp_shexp; // shared expert
    std::array<float, LLAMA_MAX_LAYERS> swiglu_clamp;       // dense FFN
    // this value n_pattern means that every nth layer is dense (i.e. non-SWA)
    // dense_first means whether the pattern is start with a dense layer
    // note that if n_pattern == 0, all layers are SWA
    //           if n_pattern == 1, all layers are dense
    // example 1: n_pattern = 3, dense_first = false
    //   il == 0: swa
    //   il == 1: swa
    //   il == 2: dense
    //   il == 3: swa
    //   il == 4: swa
    //   il == 5: dense
    //   il == 6: swa
    //   etc ...
    // example 2: n_pattern = 2, dense_first = true
    //   il == 0: dense
    //   il == 1: swa
    //   il == 2: dense
    //   il == 3: swa
    //   etc ...
    void set_swa_pattern(uint32_t n_pattern, bool dense_first = false);

    // return true if one of the layers is SWA
    bool is_swa_any() const;

    bool is_swa(uint32_t il) const;

    bool is_indexer_full(uint32_t il) const;

    void set_recr_pattern(uint32_t n_pattern, bool dense_first = false);

    // whether or not the given layer is recurrent (for hybrid models)
    bool is_recr(uint32_t il) const;
    bool is_recurrent(uint32_t il) const { return is_recr(il); }

    uint32_t n_head(uint32_t il = 0) const;

    // Tensor parallelism (glm-dsa): the attention heads THIS rank computes. n_head_arr always keeps the FULL counts (tensor
    // creation, n_embd_head_v and every size derived at load time read them), so nothing is overridden after loading: the graph
    // builders and the recurrent-state sizing call these accessors instead. 0 = TP off (they return the full count, so the
    // single-process path is unchanged).
    uint32_t tp_n_head_local = 0;
    uint32_t tp_n_head_kda(uint32_t il = 0) const { return tp_n_head_local ? tp_n_head_local : n_head(il); }
    uint32_t tp_n_head_dsa(uint32_t il = 0) const { return tp_n_head_local ? tp_n_head_local : n_head(il); }

    // Tensor parallelism (deepseek4): this rank's slice of the grouped attention and of the FFN intermediate. tp_n_head_local above
    // is the head count (a whole number of o-groups); these come from tp_group_counts / tp_ff_counts, the functions tp_plan_shard
    // cuts the tensors with, so a graph built from them matches the loaded shard shapes. 0 = TP off (full counts).
    uint32_t tp_n_group_local     = 0; // o-groups of wo_a / wo_b
    uint32_t tp_n_ff_exp_local    = 0; // routed-expert intermediate (ffn_{gate,up}_exps rows / ffn_down_exps columns)
    uint32_t tp_n_ff_shexp_local  = 0; // shared-expert intermediate
    uint32_t tp_moe_expert_begin  = 0; // expert-sharded MoE TP: first global expert index owned by this rank
    uint32_t tp_moe_expert_count  = 0; // expert-sharded MoE TP: number of experts owned by this rank (0 = off)
    uint32_t tp_dsv4_o_groups() const { return tp_n_group_local ? tp_n_group_local : (dsv4_o_group_count ? dsv4_o_group_count : dsv4_o_groups); }
    uint32_t tp_dsv4_ff_exp() const { return tp_n_ff_exp_local ? tp_n_ff_exp_local : n_ff_exp(); }
    uint32_t tp_dsv4_ff_shexp() const { return tp_n_ff_shexp_local ? tp_n_ff_shexp_local : n_ff_exp() * n_expert_shared; }

    // Tensor parallelism (qwen4exp): this rank's GDN key heads (ssm_n_group is the full count; value heads = key heads * ssm_dt_rank /
    // ssm_n_group in the converter's tiled order, see tp_q4x_geom). tp_n_head_local holds the attention heads (a whole number per kv
    // group). 0 = TP off. The GDN graph, n_embd_r() and n_embd_s() read these accessors.
    uint32_t tp_q4x_gdn_k_local = 0;
    uint32_t tp_q4x_gdn_k_heads() const { return tp_q4x_gdn_k_local ? tp_q4x_gdn_k_local : ssm_n_group; }
    uint32_t tp_q4x_gdn_v_heads() const { return ssm_n_group ? tp_q4x_gdn_k_heads() * (ssm_dt_rank / ssm_n_group) : ssm_dt_rank; }
    uint32_t tp_q4x_gdn_d_inner() const { return tp_q4x_gdn_k_local ? ssm_d_state * tp_q4x_gdn_v_heads() : ssm_d_inner; }

    uint32_t n_head_kv(uint32_t il = 0) const;

    uint32_t n_ff(uint32_t il = 0) const;

    uint32_t n_ff_exp(uint32_t il = 0) const;

    uint32_t n_expert_used(uint32_t il = 0) const;

    // return the maximum n_expert_used across all layers
    uint32_t n_expert_used_max() const;

    uint32_t n_gqa(uint32_t il = 0) const;

    uint32_t n_rot(uint32_t il = 0) const;

    // dimension of main + auxiliary input embeddings
    uint32_t n_embd_inp() const;

    // dimension of the encoder input embeddings
    uint32_t n_embd_inp_enc() const;

    // dimension of output embeddings
    uint32_t n_embd_out() const;

    // dimension of the hidden state read by the NextN/MTP head
    uint32_t n_embd_nextn() const;

    // dimension of key/value embeddings for each head (per layer)
    uint32_t n_embd_head_k(uint32_t il = 0) const;
    uint32_t n_embd_head_v(uint32_t il = 0) const;
    uint32_t n_embd_head_k_l(uint32_t il = 0) const { return n_embd_head_k(il); }
    uint32_t n_embd_head_v_l(uint32_t il = 0) const { return n_embd_head_v(il); }
    // dimension of key embeddings across all k-v heads
    uint32_t n_embd_k_gqa(uint32_t il = 0) const;

    // dimension of value embeddings across all k-v heads
    uint32_t n_embd_v_gqa(uint32_t il = 0) const;

    // true if any layer has a different n_embd_k_gqa/n_embd_v_gqa
    bool is_n_embd_k_gqa_variable() const;
    bool is_n_embd_v_gqa_variable() const;

    // return the maximum n_embd_k_gqa/n_embd_v_gqa across all layers
    uint32_t n_embd_k_gqa_max() const;
    uint32_t n_embd_v_gqa_max() const;

    // dimension of the rolling state embeddings
    // corresponds to Mamba's conv_states size or RWKV's token_shift states size
    uint32_t n_embd_r() const;

    // dimension of the recurrent state embeddings
    uint32_t n_embd_s() const;

    uint32_t n_pos_per_embd() const;

    // note: currently only support if either all or none of the layers are MLA
    bool is_mla() const;

    uint32_t n_embd_head_k_mla() const;
    uint32_t n_embd_head_v_mla() const;

    bool has_kv(uint32_t il) const;

    uint32_t kv_source(uint32_t il) const;

    bool has_rope(uint32_t il) const;

    // number of effective layers (excludes nextn layers)
    uint32_t n_layer() const;

    // note that this function uses different SWA parameters from those in the hparams
    // note: inlined on purpose for performance reasons
    // TODO: think of a better place for this function
    // TODO: pack the SWA params in a struct?
    static bool is_masked_swa(uint32_t n_swa, llama_swa_type swa_type, llama_pos p0, llama_pos p1) {
        assert(p0 >= 0 && p1 >= 0);

        switch (swa_type) {
            case LLAMA_SWA_TYPE_NONE:
                {
                } break;
            case LLAMA_SWA_TYPE_STANDARD:
                {
                    if (p1 - p0 >= (int32_t) n_swa) {
                        return true;
                    }
                } break;
            case LLAMA_SWA_TYPE_CHUNKED:
                {
                    const llama_pos pos_chunk_start = (p1 / n_swa) * n_swa;

                    if (p0 < pos_chunk_start) {
                        return true;
                    }
                } break;
            case LLAMA_SWA_TYPE_SYMMETRIC:
                {
                    const int32_t half_n_swa = (int32_t) n_swa / 2;
                    const int32_t pos_diff = p1 - p0;

                    // Mask if outside the symmetric window
                    if (pos_diff < -half_n_swa || pos_diff > half_n_swa) {
                        return true;
                    }
                } break;
        }

        return false;
    }


    bool use_mrope() const;
};

static_assert(std::is_trivially_copyable<llama_hparams>::value, "llama_hparams must be trivially copyable");

// glm-dsa: cache the DSA indexer's pool keys in the pack row ([ik | gate | valid | pk], 3 * indexer_head_dim + 1 floats) instead of
// recomputing them over every cached cell each step. On by default; LLAMA_GLM_POOL_KEY_CACHE=0 restores the 2 * D + 1 row and the
// recompute path. The cache width (n_embd_v_gqa) and the graph builder both follow this one predicate, so it must not change while a
// context lives. glm_dsa_set_pool_cache is a TEST HOOK: -1 = environment default, 0 = off, 1 = on.
bool glm_dsa_pool_cache_enabled();
void glm_dsa_set_pool_cache(int mode);
