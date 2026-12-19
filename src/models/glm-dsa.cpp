#include "models.h"
#include "llama-memory-hybrid.h"
#include "../llama-memory-hybrid.h"
#include "../llama-tp-ops.h"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "llama-kv-cache.h"
#include "llama-kv-cache-dsa.h"

// https://huggingface.co/zai-org/GLM-5.2/blob/main/config.json#L26
const std::array<uint32_t, LLAMA_MAX_LAYERS> GLM_5_2_DEFAULT_INDEXER_TYPES = {
    1, 1,
    1, 0, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
};

void llama_model_glm_dsa::load_arch_hparams(llama_model_loader & ml) {
    {
        uint32_t probe_hc = 0;
        ml.get_key(LLM_KV_MHC_HC_MULT, probe_hc, false);
        if (probe_hc > 0) {
            is_newt_kda_dsa = true;

                llm_glm_dsa_hparams dsa;
                std::string err;
                if (!llm_glm_dsa_hparams_from_gguf(ml.metadata, dsa, err)) {
                    throw std::runtime_error("glm-dsa: " + err);
                }

                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
                ml.get_key(LLM_KV_SSM_CONV_KERNEL,             hparams.ssm_d_conv);
                ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

                hparams.n_embd_head_kda    = dsa.n_embd_head_kda;
                hparams.n_lora_kv          = dsa.n_lora_kv;
                hparams.n_lora_q           = dsa.n_lora_q;
                hparams.n_expert_shared    = dsa.n_expert_shared;
                hparams.n_layer_dense_lead = dsa.n_layer_dense_lead;
                hparams.expert_weights_scale = dsa.expert_weights_scale;
                hparams.hc_mult            = dsa.hc_mult;
                hparams.hc_sinkhorn_iters  = dsa.hc_sinkhorn_iters;
                hparams.hc_eps             = dsa.hc_eps;
                hparams.index_topk         = dsa.index_topk;
                hparams.indexer_n_head     = dsa.indexer_n_head;
                hparams.indexer_head_dim   = dsa.indexer_head_dim;
                hparams.indexer_pool_size  = dsa.indexer_pool_size;
                hparams.n_embd_head_qk_nope_dsa = dsa.n_embd_head_qk_nope;
                hparams.n_layer_nextn      = dsa.n_nextn;
                // MTP-only GGUF (convert_hf_to_gguf.py --mtp-only): NextN layer(s) present, trunk absent
                hparams.nextn_only = dsa.n_nextn > 0 && ml.get_weight("blk.0.attn_norm.weight") == nullptr &&
                    ml.get_weight(format("blk.%u.nextn.eh_proj.weight", hparams.n_layer_all - 1).c_str()) != nullptr;

                // same convention as kimi-linear: KDA layers have n_head_kv == 0 and are recurrent
                for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
                    const bool is_dsa = dsa.layer_types[i] == GLM_DSA_LAYER_DSA;
                    hparams.dsa_layer_arr[i]       = is_dsa;
                    hparams.n_head_kv_arr[i]       = is_dsa ? hparams.n_head(i) : 0;
                    hparams.is_recr_impl[i]        = !is_dsa;
                    hparams.recurrent_layer_arr[i] = !is_dsa;
                }

                type = LLM_TYPE_UNKNOWN;
            
            return;
        }
    }
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,    hparams.f_norm_rms_eps);
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, false);

    // MoE parameters
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,         hparams.n_expert_shared);
    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,   hparams.n_layer_dense_lead, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,         hparams.expert_weights_norm, false);

    // deepseek MLA parameters
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,      hparams.n_lora_q);
    ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,     hparams.n_lora_kv);
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   hparams.n_embd_head_k_mla_impl, false);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, hparams.n_embd_head_v_mla_impl, false);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,        hparams.n_expert_shared);

    // DSA parameters
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);

    // Expert gating function (GLM-4.5 uses sigmoid)
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,          hparams.expert_gating_func, false);
    if (hparams.expert_gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_NONE) {
        hparams.expert_gating_func =  LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID;
    }

    // BC for GLM 5, 5.1 (full indexers) without indexer_types metadata
    const bool is_pre_5_2 = hparams.n_ctx_train < 1048576;
    if (is_pre_5_2) {
        std::fill(hparams.is_indexer_full_impl.begin(), hparams.is_indexer_full_impl.end(), 1);
    } else {
        hparams.is_indexer_full_impl = GLM_5_2_DEFAULT_INDEXER_TYPES;
    }
    ml.get_key_or_arr(LLM_KV_ATTENTION_INDEXER_TYPES, hparams.is_indexer_full_impl, hparams.n_layer(), false);

    switch (hparams.n_layer()) {
        case 78: type = LLM_TYPE_744B_A40B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_glm_dsa::load_arch_tensors(llama_model_loader & ml) {
    if (is_newt_kda_dsa) {
        LLAMA_LOAD_LOCALS;

                    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
                    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
                    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

                    const int64_t d_conv      = hparams.ssm_d_conv;
                    const int64_t head_kda    = hparams.n_embd_head_kda;
                    const int64_t d_inner     = head_kda * n_head;          // 64 * 128 = 8192
                    const int64_t n_lora_q    = hparams.n_lora_q;
                    const int64_t n_lora_kv   = hparams.n_lora_kv;
                    const int64_t head_k      = hparams.n_embd_head_qk_nope_dsa; // NoPE: qk_rope is 0
                    const int64_t head_v      = n_embd_head_v;
                    const int64_t hc_mult     = hparams.hc_mult;
                    const int64_t hc_mix      = (2 + hc_mult) * hc_mult;    // pre + post + comb logits
                    const int64_t idx_dim     = hparams.indexer_head_dim;
                    const int64_t idx_heads   = hparams.indexer_n_head;
                    const int64_t n_ff_exp    = hparams.n_ff_exp();
                    const int64_t n_ff_shexp  = n_ff_exp * std::max<uint32_t>(hparams.n_expert_shared, 1);

                    // MTP / NextN layers (the last n_layer_nextn): optional in a full GGUF (a GGUF converted without them,
                    // or with them stripped, still loads), required in an MTP-only GGUF, whose trunk layers are absent instead
                    const int n_main = n_layer;

                    for (int i = 0; i < n_layer_all; ++i) {
                        auto & layer = layers[i];
                        const bool nextn = i >= n_main;
                        if (nextn && !hparams.nextn_only && ml.get_weight(tn(LLM_TENSOR_NEXTN_EH_PROJ, "weight", i).str().c_str()) == nullptr) {
                            continue; // full GGUF without its MTP layer
                        }
                        if (!nextn && hparams.nextn_only) {
                            continue; // MTP-only GGUF: no trunk tensors
                        }

                        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
                        layer.ffn_norm  = create_tensor(tn(LLM_TENSOR_FFN_NORM,  "weight", i), {n_embd}, 0);

                        if (nextn) {
                            // the NextN block has no hyper-connections (plain pre-norm residual), see models/glm-dsa.cpp
                            layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2 * n_embd, n_embd}, 0);
                            layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}, 0);
                            layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}, 0);
                            layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, 0);
                        } else {
                        // mHC: written without a weight suffix
                        layer.hc_attn_fn    = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN,    i), {hc_mult * n_embd, hc_mix}, 0);
                        layer.hc_attn_base  = create_tensor(tn(LLM_TENSOR_HC_ATTN_BASE,  i), {hc_mix}, 0);
                        layer.hc_attn_scale = create_tensor(tn(LLM_TENSOR_HC_ATTN_SCALE, i), {3}, 0);
                        layer.hc_ffn_fn     = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,     i), {hc_mult * n_embd, hc_mix}, 0);
                        layer.hc_ffn_base   = create_tensor(tn(LLM_TENSOR_HC_FFN_BASE,   i), {hc_mix}, 0);
                        layer.hc_ffn_scale  = create_tensor(tn(LLM_TENSOR_HC_FFN_SCALE,  i), {3}, 0);
                        }

                        if (hparams.dsa_layer_arr[i]) {
                            // DSA layer: MLA (NoPE, q/kv low-rank) + sparse indexer
                            layer.wq_a          = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,        "weight", i), {n_embd, n_lora_q}, 0);
                            layer.attn_q_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM,   "weight", i), {n_lora_q}, 0);
                            layer.wq_b          = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,        "weight", i), {n_lora_q, n_head * head_k}, 0);
                            layer.wkv_a_mqa     = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA,   "weight", i), {n_embd, n_lora_kv}, 0);
                            layer.attn_kv_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM, "weight", i), {n_lora_kv}, 0);
                            layer.wkv_b         = create_tensor(tn(LLM_TENSOR_ATTN_KV_B,       "weight", i), {n_lora_kv, n_head * (head_k + head_v)}, 0);
                            layer.wo            = create_tensor(tn(LLM_TENSOR_ATTN_OUT,        "weight", i), {n_head * head_v, n_embd}, 0);

                            layer.indexer_attn_q_b   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_lora_q, idx_heads * idx_dim}, 0);
                            layer.indexer_attn_k     = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, idx_dim}, 0);
                            layer.indexer_k_norm     = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {idx_dim}, 0);
                            layer.indexer_k_norm_b   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {idx_dim}, 0);
                            layer.indexer_proj       = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, idx_heads}, 0);
                            layer.indexer_kpool_ape  = create_tensor(tn(LLM_TENSOR_GLM_DSA_INDEXER_KPOOL_APE,  i), {idx_dim, (int64_t) hparams.indexer_pool_size}, 0);
                            layer.indexer_kpool_gate = create_tensor(tn(LLM_TENSOR_GLM_DSA_INDEXER_KPOOL_GATE, i), {n_embd, idx_dim}, 0);
                        } else {
                            // KDA layer: tensor names shared with kimi-linear
                            layer.ssm_q_conv = create_tensor(tn(LLM_TENSOR_SSM_CONV1D_Q, "weight", i), {d_conv, 1, d_inner, 1}, 0);
                            layer.ssm_k_conv = create_tensor(tn(LLM_TENSOR_SSM_CONV1D_K, "weight", i), {d_conv, 1, d_inner, 1}, 0);
                            layer.ssm_v_conv = create_tensor(tn(LLM_TENSOR_SSM_CONV1D_V, "weight", i), {d_conv, 1, d_inner, 1}, 0);

                            layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", i), {n_embd, d_inner}, 0);
                            layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K, "weight", i), {n_embd, d_inner}, 0);
                            layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V, "weight", i), {n_embd, d_inner}, 0);

                            layer.ssm_f_a  = create_tensor(tn(LLM_TENSOR_SSM_F_A,  "weight", i), {n_embd, head_kda}, 0);
                            layer.ssm_f_b  = create_tensor(tn(LLM_TENSOR_SSM_F_B,  "weight", i), {head_kda, d_inner}, 0);
                            layer.ssm_beta = create_tensor(tn(LLM_TENSOR_SSM_BETA, "weight", i), {n_embd, n_head}, 0);
                            layer.ssm_a    = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, i), {1, n_head, 1, 1}, 0); // -exp(A_log), converted
                            layer.ssm_dt_b = create_tensor(tn(LLM_TENSOR_SSM_DT, "bias", i), {d_inner}, 0);
                            layer.ssm_g_a  = create_tensor(tn(LLM_TENSOR_SSM_G_A,  "weight", i), {n_embd, head_kda}, 0);
                            layer.ssm_g_b  = create_tensor(tn(LLM_TENSOR_SSM_G_B,  "weight", i), {head_kda, d_inner}, 0);
                            layer.ssm_o_norm = create_tensor(tn(LLM_TENSOR_SSM_NORM, "weight", i), {head_kda}, 0);
                            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {d_inner, n_embd}, 0);
                        }

                        if (i < (int) hparams.n_layer_dense_lead) {
                            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
                            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
                            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
                        } else {
                            layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, 0);
                            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, 0);
                            layer.ffn_gate_exps   = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS,   "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
                            layer.ffn_down_exps   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,   "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
                            layer.ffn_up_exps     = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,     "weight", i), {n_embd, n_ff_exp, n_expert}, 0);

                            layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, n_ff_shexp}, 0);
                            layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_shexp, n_embd}, 0);
                            layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, n_ff_shexp}, 0);
                        }
                    }
                
        return;
    }
    LLAMA_LOAD_LOCALS;
    const int64_t n_expert_shared = hparams.n_expert_shared;

    const auto nf = nextn_flags(ml);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    const bool is_mla = hparams.is_mla();
    if (!is_mla) {
        throw std::runtime_error("GLM_DSA architecture requires MLA");
    }

    // note: these are the actual head sizes you get when treating as MHA or after "decompression" using wv_b for MLA
    const int64_t n_embd_head_k_mla = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_v_mla = hparams.n_embd_head_v_mla();

    const int64_t n_embd_head_qk_rope = hparams.n_rot();
    const int64_t n_embd_head_qk_nope = n_embd_head_k_mla - n_embd_head_qk_rope;

    const int64_t q_lora_rank  = hparams.n_lora_q;
    const int64_t kv_lora_rank = hparams.n_lora_kv;

    const int64_t n_ff_exp        = hparams.n_ff_exp();

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    // try to load output.weight, if not found, use token_embd (tied embeddings)
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (!output) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    for (int i = 0; i < n_layer_all; ++i) {
        // NextN/MTP layers (i >= n_layer) are full decoder blocks used by the
        // LLM_GRAPH_TYPE_DECODER_MTP draft head; load them like qwen35moe/step35/hy_v3.
        const int flags = (i >= n_layer) ? mtp_flags : trunk_flags;

        auto & layer = layers[i];

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, flags);
        layer.attn_q_a_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", i), {q_lora_rank}, flags);
        layer.attn_kv_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM, "weight", i), {kv_lora_rank}, flags);

        layer.wq_a = create_tensor(tn(LLM_TENSOR_ATTN_Q_A, "weight", i), {n_embd, q_lora_rank}, flags);
        layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q_B, "weight", i), {q_lora_rank, n_head * n_embd_head_k_mla}, flags);

        layer.wkv_a_mqa = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA, "weight", i), {n_embd, kv_lora_rank + n_embd_head_qk_rope}, flags);

        // note: only old legacy GGUF files will have the unsplit wkv_b tensor in
        layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K_B, "weight", i), {n_embd_head_qk_nope, kv_lora_rank, n_head}, flags);
        layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V_B, "weight", i), {kv_lora_rank, n_embd_head_v_mla, n_head}, flags);

        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_head * n_embd_head_v_mla, n_embd}, flags);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, flags);

        // DSA indexer
        layer.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {hparams.indexer_head_size}, flags | TENSOR_NOT_REQUIRED);
        layer.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {hparams.indexer_head_size}, flags | TENSOR_NOT_REQUIRED);
        layer.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, hparams.indexer_n_head}, flags | TENSOR_NOT_REQUIRED);
        layer.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, hparams.indexer_head_size}, flags | TENSOR_NOT_REQUIRED);
        layer.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {q_lora_rank, hparams.indexer_n_head * hparams.indexer_head_size}, flags | TENSOR_NOT_REQUIRED);
        if (i < (int) hparams.n_layer_dense_lead) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, flags);
        } else {
            layer.ffn_gate_inp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {n_embd, n_expert}, flags);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias", i), {n_expert}, TENSOR_NOT_REQUIRED);

            if (n_expert == 0) {
                throw std::runtime_error("n_expert must be > 0");
            }
            if (n_expert_used == 0) {
                throw std::runtime_error("n_expert_used must be > 0");
            }

            // MoE branch
            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {  n_embd, n_ff_exp, n_expert}, flags);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp,   n_embd, n_expert}, flags);
            layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {  n_embd, n_ff_exp, n_expert}, flags);

            // Shared expert branch
            layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, n_ff_exp * n_expert_shared}, flags);
            layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {        n_ff_exp * n_expert_shared, n_embd}, flags);
            layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, n_ff_exp * n_expert_shared}, flags);
        }

        // NextN/MTP tensors - the NextN-specific wiring around the extra decoder block
        if (i >= n_layer) {
            layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ, "weight", i), { 2 * n_embd, n_embd }, flags);
            layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM, "weight", i), { n_embd }, flags);
            layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM, "weight", i), { n_embd }, flags);

            // Optional tensors
            layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS, "weight", i), { n_embd, n_vocab }, flags | TENSOR_NOT_REQUIRED);
            layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", i), { n_embd, n_vocab }, flags | TENSOR_NOT_REQUIRED);
            layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), { n_embd }, flags | TENSOR_NOT_REQUIRED);
        }
    }
}

llama_memory_i * llama_model_glm_dsa::create_memory(const llama_memory_params & params, const llama_cparams & cparams) const {
    if (is_newt_kda_dsa) {
        if (hparams.nextn_only) {
            const uint32_t n_main = hparams.n_layer();
            return new llama_kv_cache(
                    *this, params.no_alloc, hparams, GGML_TYPE_F32, GGML_TYPE_F32, false,
                    cparams.offload_kqv, true, cparams.n_ctx, cparams.n_seq_max, 0, LLAMA_SWA_TYPE_NONE,
                    nullptr, [n_main](int il) { return (uint32_t) il >= n_main; }, nullptr, nullptr);
        }
        return new llama_memory_hybrid(
                *this, params.no_alloc,
                GGML_TYPE_F32, GGML_TYPE_F32, false, cparams.n_ctx, 0, LLAMA_SWA_TYPE_NONE,
                GGML_TYPE_F32, GGML_TYPE_F32, std::max((uint32_t) 1, cparams.n_seq_max),
                cparams.n_seq_max, cparams.n_rs_seq, false, cparams.offload_kqv, cparams.kv_unified,
                [this](int il) {
                    return !hparams.is_recr(il) && (uint32_t) il < hparams.n_layer();
                },
                nullptr, cparams.n_spec_rollback);
    }
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP && hparams.n_layer_nextn > 0) {
        // The NextN/MTP draft head runs dense MLA (no DSA indexer), so the
        // MTP context uses a plain attention KV cache holding only the
        // nextn layer(s) - same pattern as the hybrid Qwen3.5 MTP context.
        llama_kv_cache::layer_filter_cb filter =
            [&](uint32_t il) { return il >= hparams.n_layer(); };

        return new llama_kv_cache(
                *this,
                params.no_alloc,
                hparams,
                params.type_k,
                params.type_v,
                !cparams.flash_attn,
                cparams.offload_kqv,
                cparams.kv_unified,
                cparams.n_ctx_seq,
                cparams.n_seq_max,
                hparams.n_swa,
                hparams.swa_type,
                nullptr,
                filter,
                nullptr,
                nullptr);
    }

    // Main context: DSA cache for the trunk layers only - the nextn
    // layer(s) are never attended by the trunk graph.
    llama_kv_cache::layer_filter_cb filter_mla = nullptr;
    if (hparams.n_layer_nextn > 0) {
        filter_mla = [&](uint32_t il) { return il < hparams.n_layer(); };
    }
    llama_kv_cache::layer_filter_cb filter_lid = [&](uint32_t il) { return il < hparams.n_layer() && hparams.is_indexer_full(il); };

    return new llama_kv_cache_dsa(
            *this,
            params.no_alloc,
            params.type_k,
            params.type_v,
            !cparams.flash_attn,
            cparams.offload_kqv,
            cparams.kv_unified,
            cparams.n_ctx_seq,
            cparams.n_seq_max,
            hparams.n_swa,
            hparams.swa_type,
            filter_mla,
            filter_lid,
            nullptr);
}

llama_rope_params llama_model_glm_dsa::get_rope_params_indexer(const llama_cparams & cparams, int il) const {
    auto res = llama_model::get_rope_params_indexer(cparams, il);

    res.type = LLAMA_ROPE_TYPE_NORM;

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_glm_dsa::build_arch_graph(const llm_graph_params & params) const {
    if (is_newt_kda_dsa) {
        return std::make_unique<graph_newt>(*this, params);
    }
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

llama_model_glm_dsa::graph::graph(const llm_graph_params & params) :
    llm_graph_context(params) {
    const bool is_mla = hparams.is_mla();
    GGML_ASSERT(is_mla);

    // note: these are the actual head sizes you get when treating as MHA or after "decompression" using wv_b for MLA
    const int64_t n_embd_head_k = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_v = hparams.n_embd_head_v_mla();
    GGML_UNUSED(n_embd_head_v);

    const int64_t n_embd_head_qk_rope = hparams.n_rot();
    const int64_t n_embd_head_qk_nope = n_embd_head_k - n_embd_head_qk_rope;

    const int64_t n_indexer_head = hparams.indexer_n_head;
    const int64_t n_embd_indexer_head = hparams.indexer_head_size;
    const uint32_t n_indexer_top_k = hparams.indexer_top_k;

    // the indexer head layout is [rope | nope]
    GGML_ASSERT(hparams.n_rot() <= n_embd_indexer_head);

    const uint32_t kv_lora_rank = hparams.n_lora_kv;

    // We have to pre-scale kq_scale and attn_factor to make the YaRN RoPE work correctly.
    // See https://github.com/ggml-org/llama.cpp/discussions/7416 for detailed explanation.
    // And also: https://github.com/ggml-org/llama.cpp/pull/17945 [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]

    // first cancel the adjustment from llama_hparams::yarn_attn_factor_adjust to get the original attn_factor
    GGML_ASSERT(ext_factor >= 0.0f);
    const float attn_factor_org = attn_factor * (1.0f + 0.1f * logf(1.0f / freq_scale));

    // use the original attn_factor to pre-scale the kq_scale
    const float mscale   = attn_factor_org * (1.0f + 0.1f * hparams.rope_yarn_log_mul * logf(1.0f / freq_scale));
    const float kq_scale = 1.0f * mscale * mscale / sqrtf(float(n_embd_head_k));

    ggml_tensor * cur;
    ggml_tensor * inpL;

    // {n_embd, n_tokens}
    inpL = build_inp_embd(model.tok_embd);

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();

    llm_graph_input_attn_k_dsa * inp_attn_dsa = build_attn_inp_k_dsa();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // Difference vs Deepseek 3.2: shared indexer layers reuse the top_k from the previous full indexer layers
    // See https://huggingface.co/zai-org/GLM-5.2/blob/main/config.json#L30
    ggml_tensor * prev_top_k = nullptr;
    for (int il = 0; il < n_layer; ++il) {
        ggml_tensor * inpSA = inpL;

        // norm
        cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self_attention
        {
            ggml_tensor * qr = build_lora_mm(model.layers[il].wq_a, cur);
            cb(qr, "qr", il);

            qr = build_norm(qr, model.layers[il].attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
            cb(qr, "qr", il);

            ggml_tensor * top_k = nullptr;

            // lightning indexer
            if (hparams.is_indexer_full(il)) {
                // "full" layer
                ggml_tensor * indexer_q = build_lora_mm(model.layers[il].indexer_attn_q_b, qr);
                cb(indexer_q, "indexer_q", il);

                // {n_embd_indexer_head, n_indexer_head, n_tokens}
                indexer_q = ggml_reshape_3d(ctx0, indexer_q, n_embd_indexer_head, n_indexer_head, n_tokens);
                indexer_q = build_rope_indexer(indexer_q, inp_pos, il);
                cb(indexer_q, "indexer_q", il);

                ggml_tensor * indexer_k = build_lora_mm(model.layers[il].indexer_attn_k, cur);
                cb(indexer_k, "indexer_k", il);

                indexer_k = build_norm(indexer_k, model.layers[il].indexer_k_norm, model.layers[il].indexer_k_norm_b, LLM_NORM, il);
                cb(indexer_k, "indexer_k", il);

                // {n_embd_indexer_head, 1, n_tokens}
                indexer_k = ggml_reshape_3d(ctx0, indexer_k, n_embd_indexer_head, 1, n_tokens);
                indexer_k = build_rope_indexer(indexer_k, inp_pos, il);
                cb(indexer_k, "indexer_k", il);

                // perform Hadamard transform on indexer q and k
                indexer_q = ggml_mul_mat(ctx0, inp_attn_dsa->self_k_rot_lid[il], indexer_q);
                cb(indexer_q, "indexer_q", il);
                indexer_k = ggml_mul_mat(ctx0, inp_attn_dsa->self_k_rot_lid[il], indexer_k);
                cb(indexer_k, "indexer_k", il);

                // store indexer keys to KV cache
                const auto * mctx_lid = inp_attn_dsa->mctx->get_lid();
                const auto & k_idxs_lid = inp_attn_dsa->get_k_idxs_lid();
                ggml_build_forward_expand(gf, mctx_lid->cpy_k(ctx0, indexer_k, k_idxs_lid, il));

                // prepare indexer weights
                ggml_tensor * indexer_weights = build_lora_mm(model.layers[il].indexer_proj, cur);
                cb(indexer_weights, "indexer_weights", il);

                // get cached indexer keys
                indexer_k = mctx_lid->get_k(ctx0, il);

                // split the batch into streams if needed
                const auto n_stream = indexer_k->ne[3];
                indexer_q = ggml_view_4d(ctx0, indexer_q, indexer_q->ne[0], indexer_q->ne[1], indexer_q->ne[2]/n_stream, n_stream, indexer_q->nb[1], indexer_q->nb[2], indexer_q->nb[3]/n_stream, 0);
                indexer_weights = ggml_view_4d(ctx0, indexer_weights, indexer_weights->ne[0], indexer_weights->ne[1]/n_stream, indexer_weights->ne[2], n_stream, indexer_weights->nb[1], indexer_weights->nb[2]/n_stream, indexer_weights->nb[3]/n_stream, 0);

                // pre-scale weights to avoid scaling operations on huge indexer_score tensor
                indexer_weights = ggml_scale(ctx0, indexer_weights, 1.0f / sqrtf(float(n_embd_indexer_head * n_indexer_head)));
                cb(indexer_weights, "indexer_weights", il);

                ggml_tensor * indexer_score = ggml_lightning_indexer(ctx0, indexer_q, indexer_k, indexer_weights, inp_attn_dsa->self_attn_mask_lid.raw);
                cb(indexer_score, "indexer_score", il);

                // get indices of top k indexer scores
                uint32_t n_top_k = indexer_score->ne[0] < n_indexer_top_k ? indexer_score->ne[0] : n_indexer_top_k;
                top_k = ggml_cont(ctx0, ggml_top_k(ctx0, indexer_score, n_top_k));
                prev_top_k = top_k;
                cb(top_k, "top_k", il);
            } else {
                // "shared" indexer layer - reuse top-k from a previous full layer
                GGML_ASSERT(prev_top_k != nullptr && "shared indexer layer must follow a previous full indexer layer");
                top_k = prev_top_k;
                cb(top_k, "top_k", il);
            }

            ggml_tensor * q = build_lora_mm(model.layers[il].wq_b, qr);
            cb(q, "q", il);

            // split into {n_embd_head_qk_nope, n_head, n_tokens}
            ggml_tensor * q_nope =
                ggml_view_3d(ctx0, q, n_embd_head_qk_nope, n_head, n_tokens, ggml_row_size(q->type, n_embd_head_k),
                             ggml_row_size(q->type, n_embd_head_k) * n_head, 0);
            cb(q_nope, "q_nope", il);

            // and {n_embd_head_qk_rope, n_head, n_tokens}
            ggml_tensor * q_pe = ggml_view_3d(
                ctx0, q, n_embd_head_qk_rope, n_head, n_tokens, ggml_row_size(q->type, n_embd_head_k),
                ggml_row_size(q->type, n_embd_head_k) * n_head, ggml_row_size(q->type, n_embd_head_qk_nope));
            cb(q_pe, "q_pe", il);

            ggml_tensor * kv_cmpr_pe = build_lora_mm(model.layers[il].wkv_a_mqa, cur);
            cb(kv_cmpr_pe, "kv_cmpr_pe", il);

            // split into {kv_lora_rank, n_tokens}
            ggml_tensor * kv_cmpr =
                ggml_view_2d(ctx0, kv_cmpr_pe, kv_lora_rank, n_tokens,
                             ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope), 0);
            cb(kv_cmpr, "kv_cmpr", il);

            // and {n_embd_head_qk_rope, 1, n_tokens}
            ggml_tensor * k_pe = ggml_view_3d(ctx0, kv_cmpr_pe, n_embd_head_qk_rope, 1, n_tokens,
                                              ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
                                              ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
                                              ggml_row_size(kv_cmpr_pe->type, kv_lora_rank));
            cb(k_pe, "k_pe", il);

            q_pe = build_rope(q_pe, inp_pos, il);
            cb(q_pe, "q_pe", il);

            k_pe = build_rope(k_pe, inp_pos, il);
            cb(k_pe, "k_pe", il);

            kv_cmpr = build_norm(kv_cmpr, model.layers[il].attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);
            cb(kv_cmpr, "kv_cmpr", il);

            // MLA attention
            {
                // {n_embd_head_qk_nope, n_tokens, n_head}
                q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);
                cb(q_nope, "q_nope_perm", il);

                // {n_embd_head_qk_nope, kv_lora_rank, n_head} x {n_embd_head_qk_nope, n_tokens, n_head}
                ggml_tensor * q_nope_absorbed = build_lora_mm(model.layers[il].wk_b, q_nope);
                cb(q_nope_absorbed, "q_nope_absorbed", il);

                // {kv_lora_rank, n_head, n_tokens}
                q_nope_absorbed = ggml_permute(ctx0, q_nope_absorbed, 0, 2, 1, 3);
                cb(q_nope_absorbed, "q_nope_absorbed_perm", il);

                // {n_embd_head_qk_rope + kv_lora_rank, n_head, n_tokens}
                // note: rope must go first for in-place context shifting in build_rope_shift()
                ggml_tensor * Qcur = ggml_concat(ctx0, q_nope_absorbed, q_pe, 0);
                cb(Qcur, "Qcur", il);

                kv_cmpr = ggml_reshape_3d(ctx0, kv_cmpr, kv_lora_rank, 1, n_tokens);
                cb(kv_cmpr, "kv_cmpr_reshape", il);

                // {n_embd_head_qk_rope + kv_lora_rank, 1, n_tokens}
                ggml_tensor * Kcur = ggml_concat(ctx0, kv_cmpr, k_pe, 0);
                cb(Kcur, "Kcur", il);

                // {kv_lora_rank, 1, n_tokens}
                ggml_tensor * Vcur = kv_cmpr;
                cb(Vcur, "Vcur", il);

                // note: MLA with the absorption optimization converts into MQA (ie: GQA with 1 group)
                cur = build_attn(inp_attn_dsa,
                        model.layers[il].wo, NULL,
                        Qcur, Kcur, Vcur, nullptr, nullptr, model.layers[il].wv_b, top_k, kq_scale, il);
            }
        }
        // when unmasked nextn embeddings are requested, t_h_nextn must keep all rows,
        // so the early output masking has to be skipped (it is applied after the final norm instead)
        if (il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
            cur   = ggml_get_rows(ctx0, cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }
        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            cur = build_ffn(cur,
                model.layers[il].ffn_up, NULL,
                model.layers[il].ffn_gate, NULL,
                model.layers[il].ffn_down, NULL,
                NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
            cb(cur, "ffn_out", il);
        } else {
            // MoE branch
            ggml_tensor * moe_out = build_moe_ffn(cur,
                model.layers[il].ffn_gate_inp,
                model.layers[il].ffn_up_exps,
                model.layers[il].ffn_gate_exps,
                model.layers[il].ffn_down_exps,
                model.layers[il].ffn_exp_probs_b,
                n_expert, n_expert_used,
                LLM_FFN_SILU, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il,
                nullptr,
                model.layers[il].ffn_gate_up_exps);
            cb(moe_out, "ffn_moe_out", il);

            // FFN shared expert
            {
                ggml_tensor * ffn_shexp =
                    build_ffn(cur,
                        model.layers[il].ffn_up_shexp, NULL,
                        model.layers[il].ffn_gate_shexp, NULL,
                        model.layers[il].ffn_down_shexp, NULL,
                        NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
                cb(ffn_shexp, "ffn_shexp", il);

                cur = ggml_add(ctx0, moe_out, ffn_shexp);
                cb(cur, "ffn_out", il);
            }
        }
        cur = ggml_add(ctx0, cur, ffn_inp);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }
    cur = inpL;

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);

    // post-norm hidden state feeds the NextN/MTP draft head
    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (crop_after_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

// LLM_GRAPH_TYPE_DECODER_MTP draft head for GLM-5.2 (GLM_DSA).
// Semantics mirror the deepseek-family NextN/MTP layer:
//   enorm(embed) + hnorm(prev_hidden) -> concat(e, h) -> eh_proj ->
//   full glm_dsa decoder block (dense MLA attention + sigmoid-gated MoE FFN
//   with shared expert, exactly as the trunk deepseek2 graph builds it) ->
//   shared_head_norm (fallback output_norm) -> shared LM head.
// The DSA indexer is not used at runtime (same as the trunk graph).
llama_model_glm_dsa::graph_mtp::graph_mtp(const llm_graph_params & params)
    : llm_graph_context(params) {
    GGML_ASSERT(hparams.n_layer_nextn > 0 && "GLM_DSA MTP requires n_layer_nextn > 0");
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "GLM_DSA MTP currently only supports a single MTP block");
    GGML_ASSERT(hparams.is_mla() && "GLM_DSA MTP requires MLA");

    const int il = hparams.n_layer() + cparams.nextn_layer_offset;
    GGML_ASSERT(cparams.nextn_layer_offset >= 0 &&
                cparams.nextn_layer_offset < (int) hparams.n_layer_nextn &&
                "nextn_layer_offset out of range [0, n_layer_nextn)");
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm   && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm   && "MTP block missing nextn.hnorm");
    GGML_ASSERT(layer.ffn_gate_inp  && "MTP block missing ffn_gate_inp");

    // note: these are the actual head sizes you get when treating as MHA or after "decompression" using wv_b for MLA
    const int64_t n_embd_head_k = hparams.n_embd_head_k_mla();

    const int64_t n_embd_head_qk_rope = hparams.n_rot();
    const int64_t n_embd_head_qk_nope = n_embd_head_k - n_embd_head_qk_rope;

    const uint32_t kv_lora_rank = hparams.n_lora_kv;

    // We have to pre-scale kq_scale and attn_factor to make the YaRN RoPE work correctly.
    // See the deepseek2 trunk graph for the detailed explanation - this must match it EXACTLY.
    GGML_ASSERT(ext_factor >= 0.0f);
    const float attn_factor_org = attn_factor * (1.0f + 0.1f * logf(1.0f / freq_scale));

    const float mscale   = attn_factor_org * (1.0f + 0.1f * hparams.rope_yarn_log_mul * logf(1.0f / freq_scale));
    const float kq_scale = 1.0f * mscale * mscale / sqrtf(float(n_embd_head_k));

    // TODO: extract in a common llm_graph_context::build_inp_embd_h()
    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    ggml_tensor * tok_embd;
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.token) {
        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;

        tok_embd = ggml_get_rows(ctx0, tok_embd_w, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd);

    ggml_tensor * h_embd = inp->h;

    res->add_input(std::move(inp));

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // MLA with the absorption optimization uses a K-only cache (V is a view of K)
    auto * inp_attn = build_attn_inp_k();

    ggml_tensor * h_norm = build_norm(h_embd, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * concat = ggml_concat(ctx0, e_norm, h_norm, /*dim=*/ 0);
    cb(concat, "mtp_concat", il);

    ggml_tensor * cur = build_lora_mm(layer.nextn.eh_proj, concat);
    cb(cur, "mtp_eh_proj", il);

    ggml_tensor * inpSA = cur;

    cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_norm", il);

    // self-attention: dense MLA, same construction as the deepseek2 trunk graph
    {
        ggml_tensor * q = build_lora_mm(layer.wq_a, cur);
        cb(q, "mtp_q", il);

        q = build_norm(q, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
        cb(q, "mtp_q", il);

        q = build_lora_mm(layer.wq_b, q);
        cb(q, "mtp_q", il);

        // split into {n_embd_head_qk_nope, n_head, n_tokens}
        ggml_tensor * q_nope =
            ggml_view_3d(ctx0, q, n_embd_head_qk_nope, n_head, n_tokens, ggml_row_size(q->type, n_embd_head_k),
                         ggml_row_size(q->type, n_embd_head_k) * n_head, 0);
        cb(q_nope, "mtp_q_nope", il);

        // and {n_embd_head_qk_rope, n_head, n_tokens}
        ggml_tensor * q_pe = ggml_view_3d(
            ctx0, q, n_embd_head_qk_rope, n_head, n_tokens, ggml_row_size(q->type, n_embd_head_k),
            ggml_row_size(q->type, n_embd_head_k) * n_head, ggml_row_size(q->type, n_embd_head_qk_nope));
        cb(q_pe, "mtp_q_pe", il);

        ggml_tensor * kv_cmpr_pe = build_lora_mm(layer.wkv_a_mqa, cur);
        cb(kv_cmpr_pe, "mtp_kv_cmpr_pe", il);

        // split into {kv_lora_rank, n_tokens}
        ggml_tensor * kv_cmpr =
            ggml_view_2d(ctx0, kv_cmpr_pe, kv_lora_rank, n_tokens,
                         ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope), 0);
        cb(kv_cmpr, "mtp_kv_cmpr", il);

        // and {n_embd_head_qk_rope, 1, n_tokens}
        ggml_tensor * k_pe = ggml_view_3d(ctx0, kv_cmpr_pe, n_embd_head_qk_rope, 1, n_tokens,
                                          ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
                                          ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
                                          ggml_row_size(kv_cmpr_pe->type, kv_lora_rank));
        cb(k_pe, "mtp_k_pe", il);

        q_pe = build_rope(q_pe, inp_pos, il);
        cb(q_pe, "mtp_q_pe", il);

        k_pe = build_rope(k_pe, inp_pos, il);
        cb(k_pe, "mtp_k_pe", il);

        kv_cmpr = build_norm(kv_cmpr, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);
        cb(kv_cmpr, "mtp_kv_cmpr", il);

        // {n_embd_head_qk_nope, n_tokens, n_head}
        q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);
        cb(q_nope, "mtp_q_nope_perm", il);

        // {n_embd_head_qk_nope, kv_lora_rank, n_head} x {n_embd_head_qk_nope, n_tokens, n_head}
        ggml_tensor * q_nope_absorbed = build_lora_mm(layer.wk_b, q_nope);
        cb(q_nope_absorbed, "mtp_q_nope_absorbed", il);

        // {kv_lora_rank, n_head, n_tokens}
        q_nope_absorbed = ggml_permute(ctx0, q_nope_absorbed, 0, 2, 1, 3);
        cb(q_nope_absorbed, "mtp_q_nope_absorbed_perm", il);

        // {n_embd_head_qk_rope + kv_lora_rank, n_head, n_tokens}
        // note: rope must go first for in-place context shifting in build_rope_shift()
        ggml_tensor * Qcur = ggml_concat(ctx0, q_nope_absorbed, q_pe, 0);
        cb(Qcur, "mtp_Qcur", il);

        kv_cmpr = ggml_reshape_3d(ctx0, kv_cmpr, kv_lora_rank, 1, n_tokens);
        cb(kv_cmpr, "mtp_kv_cmpr_reshape", il);

        // {n_embd_head_qk_rope + kv_lora_rank, 1, n_tokens}
        ggml_tensor * Kcur = ggml_concat(ctx0, kv_cmpr, k_pe, 0);
        cb(Kcur, "mtp_Kcur", il);

        // {kv_lora_rank, 1, n_tokens}
        ggml_tensor * Vcur = kv_cmpr;
        cb(Vcur, "mtp_Vcur", il);

        // note: MLA with the absorption optimization converts into MQA (ie: GQA with 1 group)
        cur = build_attn(inp_attn,
                layer.wo, NULL,
                Qcur, Kcur, Vcur, nullptr, nullptr, layer.wv_b, kq_scale, il);
        cb(cur, "mtp_attn_out", il);
    }

    ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
    cb(ffn_inp, "mtp_ffn_inp", il);

    cur = build_norm(ffn_inp, layer.ffn_norm, NULL, LLM_NORM_RMS, il);
    cb(cur, "mtp_ffn_norm", il);

    // MoE FFN with shared expert - same construction as the deepseek2 trunk graph
    ggml_tensor * moe_out = build_moe_ffn(cur,
        layer.ffn_gate_inp,
        layer.ffn_up_exps,
        layer.ffn_gate_exps,
        layer.ffn_down_exps,
        layer.ffn_exp_probs_b,
        n_expert, n_expert_used,
        LLM_FFN_SILU, hparams.expert_weights_norm,
        hparams.expert_weights_scale,
        (llama_expert_gating_func_type) hparams.expert_gating_func,
        il,
        nullptr,
        layer.ffn_gate_up_exps);
    cb(moe_out, "mtp_ffn_moe_out", il);

    // FFN shared expert
    ggml_tensor * ffn_shexp =
        build_ffn(cur,
            layer.ffn_up_shexp, NULL,
            layer.ffn_gate_shexp, NULL,
            layer.ffn_down_shexp, NULL,
            NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(ffn_shexp, "mtp_ffn_shexp", il);

    cur = ggml_add(ctx0, moe_out, ffn_shexp);
    cb(cur, "mtp_ffn_out", il);

    cur = ggml_add(ctx0, cur, ffn_inp);
    cb(cur, "mtp_post_ffn", il);

    // shared_head_norm applied after the decoder block, before the shared LM head.
    // The post-norm hidden state seeds the next MTP step.
    ggml_tensor * head_norm_w = layer.nextn.shared_head_norm
            ? layer.nextn.shared_head_norm
            : model.output_norm;
    GGML_ASSERT(head_norm_w && "GLM_DSA MTP: missing both nextn.shared_head_norm and output_norm");
    cur = build_norm(cur, head_norm_w, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    cb(cur, "mtp_shared_head_norm", -1);

    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    GGML_ASSERT(head_w && "GLM_DSA MTP: missing LM head (nextn.shared_head_head or model.output)");
    cur = build_lora_mm(head_w, cur);
    cb(cur, "result_output", -1);

    res->t_logits = cur;
}

// ---- Newt v1.0.0 GLM-DSA (KDA+DSA / mHC / TP / Spec Rollback) graph ----
// GLM-5.3 (glm-dsa) block builders: KDA layer, dense MLP and MoE.
//
// These are separately callable units (the full forward, with DSA attention and mHC, is built from them later).
// Dataflow follows HF modeling_glm5_next.py (Glm5NextTextLinearAttention / ForgetGate / TopkRouter / MoE / MLP);
// the KDA recurrence and the conv-state layout are shared with kimi-linear (kimi-linear.cpp).


// config.json: linear_attn_config.gate_lower_bound and swiglu_limit. Neither is written to the GGUF yet.
static constexpr float GLM_KDA_GATE_LOWER_BOUND = -5.0f;
static constexpr float GLM_SWIGLU_LIMIT         = 10.0f;
// fla l2norm eps (use_qk_l2norm_in_kernel), added inside the sqrt; NOT rms_norm_eps
static constexpr float GLM_KDA_QK_L2_EPS        = 1e-6f;
static constexpr int   GLM_KDA_CHUNK_SIZE       = 64;
// smallest cache length (cells) at which the fused sparse attention beats the dense absorbed GEMMs on the Vulkan backend (measured, see task-23-report.md)
static constexpr int64_t GLM_DSA_SPARSE_ATTN_DEFAULT_MIN_N = 4096;

static int g_glm_dsa_attn_mode = 0; // see glm_dsa_set_attn_mode
void glm_dsa_set_attn_mode(int mode) { g_glm_dsa_attn_mode = mode; }

static int g_glm_dsa_absorb = -1; // see glm_dsa_set_absorb
void glm_dsa_set_absorb(int mode) { g_glm_dsa_absorb = mode; }

// MLA weight absorption at decode (default on; LLAMA_GLM_DSA_ABSORB=0 restores the expand-then-attend path for A/B)
static bool glm_dsa_absorb_enabled() {
    if (g_glm_dsa_absorb >= 0) {
        return g_glm_dsa_absorb != 0;
    }
    const char * v = getenv("LLAMA_GLM_DSA_ABSORB");
    return v == nullptr || v[0] == '\0' || strcmp(v, "0") != 0;
}

static int64_t glm_dsa_absorb_max_t() { // LLAMA_GLM_DSA_ABSORB_MAX_T: largest ubatch that runs MLA-absorbed (prefill too); default 8 (decode / verify)
    static const int64_t v = [] { const char * e = getenv("LLAMA_GLM_DSA_ABSORB_MAX_T"); return e && atoll(e) > 0 ? (int64_t) atoll(e) : (int64_t) 8; }();
    return v;
}

// Absorbed latent mat-vecs at T > 1: the Vulkan mul_mat_vec path batches either ne11 (T columns) or ne12 (n_head), not both,
// so [hk, T, n_head] activations fall to the generic mul_mat (3-4.5x slower per op at T=2). Issue one batched n=1 mat-vec per token instead.
// LLAMA_GLM_DSA_PERTOKEN_MV=0 restores the single multi-column op.
static bool glm_dsa_pertoken_mv_enabled() {
    const char * v = getenv("LLAMA_GLM_DSA_PERTOKEN_MV");
    return v == nullptr || v[0] == '\0' || strcmp(v, "0") != 0;
}

// Dense absorbed attention at prefill sizes (T > 8): q.ckv^T and softmax.ckv as ONE [lora, N] x [lora, n_head * T] GEMM each, instead of a
// mat-vec batched over n_head * T that re-streams the whole latent cache once per (head, token). At T = 512, n_head = 22, N = 18432 the
// batched mat-vec is 0.8 s (243 GFLOPS) per op and per layer: the kq + o ops of one DSA layer plus its neighbours in one submission pass
// the ~2 s amdgpu compute-ring watchdog (Vulkan ErrorDeviceLost / "ring comp timeout" at ~18k tokens). LLAMA_GLM_DSA_DENSE_GEMM=0
// restores the batched mat-vec.
static bool glm_dsa_dense_gemm_enabled() {
    const char * v = getenv("LLAMA_GLM_DSA_DENSE_GEMM");
    return v == nullptr || v[0] == '\0' || strcmp(v, "0") != 0;
}

// the backend device of layer il; null when the model has no device table (a graph built without a loaded model: node-count tests)
static ggml_backend_dev_t glm_layer_dev(const glm_graph_ctx & g, int il) {
    try {
        return g.model.dev_layer(il);
    } catch (const std::out_of_range &) {
        return nullptr;
    }
}

// Fused sparse latent attention for cached prefill (GGML_OP_DSA_ATTN, T > 8): the absorbed attention over only the <= `width` selected latent
// rows of each query instead of dense GEMMs / softmax over all N cached cells, so the cost is independent of the context length.
// LLAMA_GLM_DSA_SPARSE_ATTN=0 restores the dense path; the op is used only where the layer's device supports it (a device without
// it, and the CPU backend, keep the dense path unless forced) and only when N >= LLAMA_GLM_DSA_SPARSE_ATTN_MIN_N (below that the
// dense GEMMs are faster, see docs). glm_set_dsa_sparse_attn: -1 = env, 0 = off, 1 = on wherever the op builds (tests; ignores the CPU
// restriction and the minimum N).
static int g_glm_dsa_sparse_attn = -1;
void glm_set_dsa_sparse_attn(int mode) { g_glm_dsa_sparse_attn = mode; }
static int64_t g_glm_dsa_sparse_attn_built = 0; // fused-op nodes put into graphs so far (tests: proves the op was really used)
int64_t glm_dsa_sparse_attn_built() { return g_glm_dsa_sparse_attn_built; }
static int64_t glm_dsa_sparse_attn_min_n() {
    static const int64_t v = [] { const char * e = getenv("LLAMA_GLM_DSA_SPARSE_ATTN_MIN_N"); return e && e[0] ? (int64_t) atoll(e) : (int64_t) GLM_DSA_SPARSE_ATTN_DEFAULT_MIN_N; }();
    return v;
}
// LLAMA_GLM_DSA_SPARSE_ATTN=force: like the test hook 1 (any N > width, the CPU backend included): CPU-only runs of the op
static bool glm_dsa_sparse_attn_forced() {
    if (g_glm_dsa_sparse_attn >= 0) {
        return g_glm_dsa_sparse_attn == 1;
    }
    const char * v = getenv("LLAMA_GLM_DSA_SPARSE_ATTN");
    return v && strcmp(v, "force") == 0;
}
static bool glm_dsa_sparse_attn_wanted(int64_t N) {
    if (g_glm_dsa_sparse_attn >= 0) {
        return g_glm_dsa_sparse_attn != 0;
    }
    const char * v = getenv("LLAMA_GLM_DSA_SPARSE_ATTN");
    return (v == nullptr || v[0] == '\0' || strcmp(v, "0") != 0) && (N >= glm_dsa_sparse_attn_min_n() || glm_dsa_sparse_attn_forced());
}

// Fused indexer head reduction (GGML_OP_DSA_IDX_REDUCE: relu, head weights and the head sum in one pass over the pool scores; the five-op chain
// made 5 passes over a [n_pool, 32, T] tensor, ~10 ms per layer at N = 28k and growing with N). LLAMA_GLM_DSA_IDX_REDUCE=0 restores the chain;
// only where the layer's device supports the op (the CPU backend keeps the chain unless forced: glm_set_dsa_idx_reduce(1)).
static int g_glm_dsa_idx_reduce = -1;
void glm_set_dsa_idx_reduce(int mode) { g_glm_dsa_idx_reduce = mode; }
static bool glm_dsa_idx_reduce_ok(const glm_graph_ctx & g, int il, ggml_tensor * node) {
    if (g_glm_dsa_idx_reduce == 0) {
        return false;
    }
    if (g_glm_dsa_idx_reduce < 0) {
        const char * v = getenv("LLAMA_GLM_DSA_IDX_REDUCE");
        if (v && v[0] == '0') {
            return false;
        }
    }
    ggml_backend_dev_t dev = glm_layer_dev(g, il);
    return dev && ggml_backend_dev_supports_op(dev, node) && (g_glm_dsa_idx_reduce == 1 || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU);
}

static int g_glm_kda_elide_cont = -1; // see glm_set_kda_elide_cont
void glm_set_kda_elide_cont(int mode) { g_glm_kda_elide_cont = mode; }
static bool glm_kda_elide_cont_enabled() {
    if (g_glm_kda_elide_cont >= 0) {
        return g_glm_kda_elide_cont != 0;
    }
    const char * v = getenv("LLAMA_GLM_KDA_ELIDE_CONT");
    return v == nullptr || v[0] == '\0' || strcmp(v, "0") != 0;
}

// mHC z mat-vec as n chunks of the contraction at T = 1 (see llama_model::build_glm_mhc_splitk_weights; kill switch LLAMA_GLM_MHC_SPLITK=0)
int glm_mhc_splitk_chunks();
static int g_glm_mhc_splitk = -1; // see glm_set_mhc_splitk
void glm_set_mhc_splitk(int mode) { g_glm_mhc_splitk = mode; }
static bool glm_mhc_splitk_enabled() {
    return g_glm_mhc_splitk >= 0 ? g_glm_mhc_splitk != 0 : glm_mhc_splitk_chunks() > 1;
}

static int g_glm_kda_fused = -1; // see glm_set_kda_fused
void glm_set_kda_fused(int mode) { g_glm_kda_fused = mode; }

// single-token KDA recurrence as one GGML_OP_KDA_STEP node (default on; LLAMA_GLM_KDA_FUSED=0 restores the ~16-node graph)
static bool glm_kda_fused_enabled() {
    if (g_glm_kda_fused >= 0) {
        return g_glm_kda_fused != 0;
    }
    const char * v = getenv("LLAMA_GLM_KDA_FUSED");
    return v == nullptr || v[0] == '\0' || strcmp(v, "0") != 0;
}

// multi-token prefill KDA recurrence as one register-resident GGML_OP_KDA_STEP (last_state_only) node instead of the ~60-node chunking graph
// (default on for n_seq_tokens <= 512; LLAMA_GLM_KDA_PREFILL_FUSED=0 restores llm_kda_chunking)
static bool glm_kda_prefill_fused_enabled() {
    const char * v = getenv("LLAMA_GLM_KDA_PREFILL_FUSED");
    return v == nullptr || v[0] == '\0' || strcmp(v, "0") != 0;
}

static int g_glm_kda_gate_fused = -1; // see glm_set_kda_gate_fused
void glm_set_kda_gate_fused(int mode) { g_glm_kda_gate_fused = mode; }
static bool glm_kda_gate_fused_enabled() {
    if (g_glm_kda_gate_fused >= 0) {
        return g_glm_kda_gate_fused != 0;
    }
    // default ON with the single-pass 128-thread register-resident kda_step kernel; =0 or =false restores the unfused gate chain
    const char * v = getenv("LLAMA_GLM_KDA_GATE_FUSED");
    return v == nullptr || v[0] == '\0' || (strcmp(v, "0") != 0 && strcmp(v, "false") != 0);
}

static int g_glm_kda_conv_fused = -1; // see glm_set_kda_conv_fused
void glm_set_kda_conv_fused(int mode) { g_glm_kda_conv_fused = mode; }

// q/k/v causal conv + SiLU + conv-state update as one GGML_OP_KDA_CONV node (default on; LLAMA_GLM_KDA_CONV_FUSED=0 restores the 3x5 nodes)
static bool glm_kda_conv_fused_enabled() {
    if (g_glm_kda_conv_fused >= 0) {
        return g_glm_kda_conv_fused != 0;
    }
    const char * v = getenv("LLAMA_GLM_KDA_CONV_FUSED");
    return v == nullptr || v[0] == '\0' || strcmp(v, "0") != 0;
}

static int g_glm_router_fusion = -1; // see glm_set_router_fusion
void glm_set_router_fusion(int mode) { g_glm_router_fusion = mode; }

// MoE router in the op sequence the Vulkan topk-moe fusion matches (default on; LLAMA_GLM_ROUTER_FUSION=0 restores the old graph)
static bool glm_router_fusion_enabled() {
    if (g_glm_router_fusion >= 0) {
        return g_glm_router_fusion != 0;
    }
    const char * v = getenv("LLAMA_GLM_ROUTER_FUSION");
    return v == nullptr || v[0] == '\0' || strcmp(v, "0") != 0;
}

// the model's TP state when tensor parallelism is ACTIVE (n_ranks > 1), else nullptr: every TP code path below is guarded by it
static tp_graph_state * glm_tp(const glm_graph_ctx & g) {
    tp_graph_state * st = g.model.tp_state.get();
    return st && st->active() ? st : nullptr;
}

static ggml_tensor * glm_zeros(ggml_context * ctx0, ggml_tensor * t) {
    return ggml_fill_inplace(ctx0, t, 0.0f);
}

static int g_glm_swiglu_fused = -1; // see glm_set_swiglu_fused
void glm_set_swiglu_fused(int mode) { g_glm_swiglu_fused = mode; }
static bool glm_swiglu_fused_enabled() {
    if (g_glm_swiglu_fused >= 0) {
        return g_glm_swiglu_fused != 0;
    }
    const char * v = getenv("LLAMA_GLM_SWIGLU_FUSED");
    return !(v && v[0] == '0');
}

// silu(min(gate, limit)) * clamp(up, -limit, limit); the clamps are GLM's difference from plain SwiGLU. One GGML_GLU_OP_SWIGLU_LIMIT node
// (CLAMP, CLAMP, SILU, MUL = 4 dispatches before; LLAMA_GLM_SWIGLU_FUSED=0 restores them)
static ggml_tensor * glm_swiglu_act(ggml_context * ctx0, ggml_tensor * gate, ggml_tensor * up) {
    if (glm_swiglu_fused_enabled() && gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 && ggml_is_contiguous_1(gate) &&
        ggml_is_contiguous_1(up) && ggml_are_same_shape(gate, up)) {
        return ggml_swiglu_limit(ctx0, gate, up, GLM_SWIGLU_LIMIT);
    }
    gate = ggml_clamp(ctx0, gate, -FLT_MAX, GLM_SWIGLU_LIMIT);
    up   = ggml_clamp(ctx0, up,   -GLM_SWIGLU_LIMIT, GLM_SWIGLU_LIMIT);
    return ggml_mul(ctx0, ggml_silu(ctx0, gate), up);
}

// down(swiglu_act(gate(u), up(u)))
static ggml_tensor * glm_swiglu_ffn(ggml_context * ctx0, ggml_tensor * u, ggml_tensor * w_gate, ggml_tensor * w_up, ggml_tensor * w_down) {
    ggml_tensor * gate = ggml_mul_mat(ctx0, w_gate, u);
    ggml_tensor * up   = ggml_mul_mat(ctx0, w_up,   u);
    return ggml_mul_mat(ctx0, w_down, glm_swiglu_act(ctx0, gate, up));
}

ggml_tensor * build_glm_dense_mlp(const glm_graph_ctx & g, int il, ggml_tensor * u) {
    const auto & layer = g.model.layers[il];
    GGML_ASSERT(layer.ffn_gate && layer.ffn_up && layer.ffn_down && "layer is not a dense MLP layer");
    return glm_swiglu_ffn(g.ctx0, u, layer.ffn_gate, layer.ffn_up, layer.ffn_down);
}

ggml_tensor * build_glm_moe(const glm_graph_ctx & g, int il, ggml_tensor * u, glm_moe_debug * dbg) {
    ggml_context * ctx0 = g.ctx0;
    const auto & hp    = g.model.hparams;
    const auto & layer = g.model.layers[il];
    GGML_ASSERT(layer.ffn_gate_inp && layer.ffn_exp_probs_b && "layer is not a MoE layer");

    const int64_t n_embd   = u->ne[0];
    const int64_t n_tokens = u->ne[1];
    const int64_t n_expert = hp.n_expert;
    const int64_t n_used   = hp.n_expert_used(il);

    // router in F32: logits [n_expert, n_tokens]; s = sigmoid(logits) (scoring_func sigmoid, n_group = 1)
    // router in F32 (an opt-in F16 copy, LLAMA_GLM_ROUTER_F16=1, halves the bytes read per token)
    ggml_tensor * logits = ggml_mul_mat(ctx0, layer.ffn_gate_inp_f16 ? layer.ffn_gate_inp_f16 : layer.ffn_gate_inp, u);
    ggml_tensor * probs  = ggml_sigmoid(ctx0, logits);

    ggml_tensor * idx;
    ggml_tensor * weights;
    if (glm_router_fusion_enabled()) {
        // The op sequence the Vulkan backend fuses into one TOPK_MOE_SIGMOID_NORM_BIAS kernel (ggml_vk_can_fuse_topk_moe), same as
        // llm_graph_context::build_moe_ffn: sigmoid, reshape, add(bias), argsort(+view), get_rows, reshape, sum_rows, clamp, div, reshape,
        // scale. The clamp replaces the (sum + 1e-20) of the unfused form: identical except for a weight sum below ~1e-13 (1e-20 is
        // added to nothing above that), and a zero sum still gives zero weights. The nodes must be consecutive in the graph, so the
        // routing weights are expanded here, before anything else reaches the router tensors.
        ggml_tensor * probs3     = ggml_reshape_3d(ctx0, probs, 1, n_expert, n_tokens);
        ggml_tensor * selection  = ggml_add(ctx0, probs, layer.ffn_exp_probs_b);                 // noaux_tc: the bias shifts the selection only
        idx                      = ggml_argsort_top_k(ctx0, selection, n_used);                  // [n_used, n_tokens] I32
        weights                  = ggml_get_rows(ctx0, probs3, idx);                             // [1, n_used, n_tokens]
        weights                  = ggml_reshape_2d(ctx0, weights, n_used, n_tokens);
        ggml_tensor * wsum       = ggml_clamp(ctx0, ggml_sum_rows(ctx0, weights), 1e-20f, INFINITY); // [1, n_tokens]
        weights                  = ggml_div(ctx0, weights, wsum);                                // weights = s[idx] / sum(s[idx]) (norm_topk_prob)
        weights                  = ggml_reshape_3d(ctx0, weights, 1, n_used, n_tokens);
        weights                  = ggml_scale(ctx0, weights, hp.expert_weights_scale);           // * routed_scaling
        ggml_build_forward_expand(g.gf, weights);
    } else {
        // noaux_tc: the bias shifts the SELECTION only, the weights below come from the unbiased s
        ggml_tensor * selection = ggml_add(ctx0, probs, layer.ffn_exp_probs_b);
        idx = ggml_argsort_top_k(ctx0, selection, n_used); // [n_used, n_tokens] I32

        // weights = s[idx] / sum(s[idx]) * routed_scaling (norm_topk_prob = true)
        weights = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, probs, 1, n_expert, n_tokens), idx); // [1, n_used, n_tokens]
        weights = ggml_reshape_2d(ctx0, weights, n_used, n_tokens);
        ggml_tensor * wsum = ggml_scale_bias(ctx0, ggml_sum_rows(ctx0, weights), 1.0f, 1e-20f); // [1, n_tokens]
        weights = ggml_div(ctx0, weights, wsum);
        weights = ggml_scale(ctx0, weights, hp.expert_weights_scale);
        weights = ggml_reshape_3d(ctx0, weights, 1, n_used, n_tokens);
    }
    ggml_format_name(idx, "ffn_moe_topk-%d", il); // tests read the router choices through the eval callback
    if (tp_graph_state * tp = glm_tp(g); tp && tp->check_every > 0) {
        // LLAMA_TP_CHECK: the router is replicated, so every rank must choose the same experts
        ggml_build_forward_expand(g.gf, tp_hash_check(ctx0, idx, tp, TP_SITE_CHECK_ROUTER, il));
    }

    // routed experts (stacked 3D tensors); same clamped SwiGLU as the dense MLP
    auto mm_id = [&](ggml_tensor * w, ggml_tensor * x, ggml_tensor * ids) -> ggml_tensor * {
        return g.lora_mm_id ? g.lora_mm_id(w, x, ids) : ggml_mul_mat_id(ctx0, w, x, ids);
    };
    ggml_tensor * cur  = ggml_reshape_3d(ctx0, u, n_embd, 1, n_tokens);
    ggml_tensor * up   = mm_id(layer.ffn_up_exps,   cur, idx); // [n_ff_exp, n_used, n_tokens]
    ggml_tensor * gate = mm_id(layer.ffn_gate_exps, cur, idx);
    ggml_tensor * down = mm_id(layer.ffn_down_exps, glm_swiglu_act(ctx0, gate, up), idx); // [n_embd, n_used, n_tokens]
    down = ggml_mul(ctx0, down, weights);

    ggml_tensor * routed = nullptr;
    for (int64_t i = 0; i < n_used; ++i) {
        ggml_tensor * e = ggml_view_2d(ctx0, down, n_embd, n_tokens, down->nb[2], i * down->nb[1]);
        routed = routed ? ggml_add(ctx0, routed, e) : e;
    }
    routed = ggml_cont(ctx0, routed);

    // shared expert (width n_ff_exp * n_shared), added unscaled
    ggml_tensor * shared = glm_swiglu_ffn(ctx0, u, layer.ffn_gate_shexp, layer.ffn_up_shexp, layer.ffn_down_shexp);

    if (dbg) {
        dbg->router_logits = logits;
        dbg->topk_idx      = ggml_cont(ctx0, idx);
        dbg->topk_w        = ggml_cont(ctx0, weights); // a copy: a view of an in-graph tensor is not safe to mark as output
        dbg->shared_out    = shared;
    }
    return ggml_add(ctx0, routed, shared);
}

// one decode token through the fused op; same results as llm_kda_autoregressive(.., l2_eps_in_sum = true).
// q,k,v [S,H,1,B] (any strides, nb[0] = 4), gk [S,H,1,B], beta_raw [H,1,1,B], state [S,S,H,B]; returns {o [S,1,H,B] (as the graph path), new state}
static std::pair<ggml_tensor *, ggml_tensor *> glm_kda_step(ggml_context * ctx0, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
        ggml_tensor * gk, ggml_tensor * beta_raw, ggml_tensor * state, ggml_tensor * gate_dt = nullptr, ggml_tensor * gate_a = nullptr,
        bool last_state_only = false) {
    const int64_t S = q->ne[0], H = q->ne[1], T = q->ne[2], B = q->ne[3];
    // gate_dt / gate_a given: gk is the raw f_b projection and the op applies lower_bound * sigmoid(-(a * (gk + dt))) itself
    ggml_tensor * r;
    if (last_state_only) {
        r = gate_dt ? ggml_kda_step_gated_last_state(ctx0, state, q, k, v, gk, beta_raw, gate_dt, gate_a, GLM_KDA_QK_L2_EPS, 1.0f / sqrtf((float) v->ne[0]), GLM_KDA_GATE_LOWER_BOUND)
                    : ggml_kda_step_last_state(ctx0, state, q, k, v, gk, beta_raw, GLM_KDA_QK_L2_EPS, 1.0f / sqrtf((float) v->ne[0]));
    } else {
        r = gate_dt ? ggml_kda_step_gated(ctx0, state, q, k, v, gk, beta_raw, gate_dt, gate_a, GLM_KDA_QK_L2_EPS, 1.0f / sqrtf((float) v->ne[0]), GLM_KDA_GATE_LOWER_BOUND)
                    : ggml_kda_step(ctx0, state, q, k, v, gk, beta_raw, GLM_KDA_QK_L2_EPS, 1.0f / sqrtf((float) v->ne[0]));
    }
    const size_t fs = sizeof(float);
    ggml_tensor * o  = ggml_view_4d(ctx0, r, v->ne[0], H, T, B, v->ne[0]*fs, v->ne[0]*H*fs, v->ne[0]*H*T*fs, 0);
    ggml_tensor * ns = ggml_view_4d(ctx0, r, v->ne[0], S, H, B, v->ne[0]*fs, v->ne[0]*S*fs, v->ne[0]*S*H*fs,
                                    (size_t) v->ne[0]*H*T*B*fs);
    return { o, ns };
}

ggml_tensor * build_glm_kda_layer(const glm_graph_ctx & g, int il, ggml_tensor * u, glm_kda_state * st) {
    ggml_context * ctx0 = g.ctx0;
    ggml_cgraph  * gf   = g.gf;
    const auto & hp    = g.model.hparams;
    const auto & layer = g.model.layers[il];
    GGML_ASSERT(layer.ssm_a && layer.ssm_q_conv && "layer is not a KDA layer");

    glm_kda_state local;
    if (!st) {
        st = &local;
    }

    const int64_t n_head   = hp.tp_n_head_kda(il); // this rank's heads under TP (the weights are the rank's head slice)
    const int64_t head_dim = hp.n_embd_head_kda;
    const int64_t d_conv   = hp.ssm_d_conv;
    const int64_t d_inner  = n_head * head_dim;
    const int64_t n_tokens = u->ne[1];
    const int64_t n_seqs   = st->n_seqs;
    GGML_ASSERT(n_tokens % n_seqs == 0);
    const int64_t n_seq_tokens = n_tokens / n_seqs;

    // states in the kimi-linear layout; none given = empty state
    ggml_tensor * conv_state = st->conv_state_in ? st->conv_state_in
        : glm_zeros(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hp.n_embd_r(), n_seqs));
    ggml_tensor * state = st->ssm_state_in ? st->ssm_state_in
        : glm_zeros(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hp.n_embd_s(), n_seqs));
    state = ggml_reshape_4d(ctx0, state, head_dim, head_dim, n_head, n_seqs);

    // speculative snapshots: the state after each token but the last goes to its own row (see glm_kda_state::spec_row0)
    const bool spec = st->spec_row0 >= 0 && n_seqs == 1 && n_seq_tokens >= 2 && st->conv_states_all && st->ssm_states_all;

    // depthwise causal conv + SiLU on the q/k/v projections (writes the new conv state when a target is given)
    ggml_tensor * conv_x[3] = { nullptr, nullptr, nullptr };
    ggml_tensor * q, * k, * v;
    // decode-sized batches (the spec verify at T <= 8 included) take one op for the three convs; prefill keeps the SSM_CONV chain.
    // A caller that wants the new conv state as a tensor (want_state_out: the split-ubatch H1 hand-over) forces the unfused chain on purpose:
    // the fused op writes the state in place, and the `want_state_out && !conv_fused` block below is what produces conv_state_out.
    const bool conv_fused = glm_kda_conv_fused_enabled() && !st->want_state_out && n_seq_tokens <= 8 && ggml_is_contiguous(conv_state) &&
        conv_state->type == GGML_TYPE_F32 && conv_state->ne[0] == 3 * (d_conv - 1) * d_inner &&
        layer.ssm_q_conv->type == GGML_TYPE_F32 && layer.ssm_k_conv->type == GGML_TYPE_F32 && layer.ssm_v_conv->type == GGML_TYPE_F32 &&
        layer.wq->ne[1] == d_inner && layer.wk->ne[1] == d_inner && layer.wv->ne[1] == d_inner;
    if (conv_fused) {
        const int n_snap = spec ? (int) n_seq_tokens - 1 : 0;
        ggml_tensor * xs[3] = { ggml_mul_mat(ctx0, layer.wq, u), ggml_mul_mat(ctx0, layer.wk, u), ggml_mul_mat(ctx0, layer.wv, u) };
        ggml_tensor * cw[3] = { layer.ssm_q_conv, layer.ssm_k_conv, layer.ssm_v_conv };
        for (int i = 0; i < 3; ++i) {
            cw[i] = ggml_reshape_2d(ctx0, cw[i], d_conv, d_inner);
        }
        const int64_t n_r = hp.n_embd_r();
        ggml_tensor * r = ggml_kda_conv(ctx0, conv_state, xs[0], xs[1], xs[2], cw[0], cw[1], cw[2], n_snap);
        const size_t  fs = sizeof(float);
        ggml_tensor * ys[3];
        for (int i = 0; i < 3; ++i) {
            ys[i] = ggml_view_4d(ctx0, r, head_dim, n_head, n_seq_tokens, n_seqs, head_dim*fs, d_inner*fs, d_inner*n_seq_tokens*fs,
                                 (size_t) i*d_inner*n_tokens*fs);
        }
        q = ys[0]; k = ys[1]; v = ys[2];
        const size_t s_new_off = (size_t) 3*d_inner*n_tokens*fs;
        if (st->conv_states_all) {
            // one write-back for q|k|v (the snapshot rows below are the same layout)
            ggml_build_forward_expand(gf, ggml_cpy(ctx0,
                ggml_view_1d(ctx0, r, n_r*n_seqs, s_new_off),
                ggml_view_1d(ctx0, st->conv_states_all, n_r*n_seqs, st->kv_head * n_r * ggml_element_size(st->conv_states_all))));
            if (spec) {
                for (int64_t t = 0; t < n_snap; ++t) {
                    ggml_build_forward_expand(gf, ggml_cpy(ctx0,
                        ggml_view_1d(ctx0, r, n_r, s_new_off + (size_t) (n_r*n_seqs + t*n_r)*fs),
                        ggml_view_1d(ctx0, st->conv_states_all, n_r, (st->spec_row0 + t) * n_r * ggml_element_size(st->conv_states_all))));
                }
            }
        }
    } else {
    q = llm_kda_causal_conv1d(gf, ctx0, st->conv_states_all, conv_state, 0, u, layer.wq, layer.ssm_q_conv, d_conv, head_dim, n_head, n_seq_tokens, n_seqs, n_tokens, st->kv_head, &conv_x[0]);
    k = llm_kda_causal_conv1d(gf, ctx0, st->conv_states_all, conv_state, 1, u, layer.wk, layer.ssm_k_conv, d_conv, head_dim, n_head, n_seq_tokens, n_seqs, n_tokens, st->kv_head, &conv_x[1]);
    v = llm_kda_causal_conv1d(gf, ctx0, st->conv_states_all, conv_state, 2, u, layer.wv, layer.ssm_v_conv, d_conv, head_dim, n_head, n_seq_tokens, n_seqs, n_tokens, st->kv_head, &conv_x[2]);
    }
    if (spec && !conv_fused) {
        // conv state after token t = columns t+1 .. t+d_conv-1 of [old state | new inputs], same layout as the write-back
        const int64_t conv_state_size = (d_conv - 1) * d_inner;
        const size_t  es = ggml_element_size(st->conv_states_all);
        for (int64_t t = 0; t + 1 < n_seq_tokens; ++t) {
            for (int qkv = 0; qkv < 3; ++qkv) {
                ggml_tensor * cx = conv_x[qkv];
                ggml_tensor * w  = ggml_view_3d(ctx0, cx, d_conv - 1, d_inner, 1, cx->nb[1], cx->nb[2], (t + 1) * cx->nb[0]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, w,
                    ggml_view_1d(ctx0, st->conv_states_all, conv_state_size,
                        ((st->spec_row0 + t) * hp.n_embd_r() + qkv * conv_state_size) * es)));
            }
        }
    }

    if (st->want_state_out && !conv_fused) {
        // the new conv state in the layout of conv_state_in: [q | k | v] per sequence, each (d_conv - 1) x d_inner
        const int64_t css = (d_conv - 1) * d_inner;
        ggml_tensor * parts[3];
        for (int i = 0; i < 3; ++i) {
            ggml_tensor * cx   = conv_x[i];
            ggml_tensor * last = ggml_view_3d(ctx0, cx, d_conv - 1, d_inner, n_seqs, cx->nb[1], cx->nb[2], n_seq_tokens * cx->nb[0]);
            parts[i] = ggml_reshape_2d(ctx0, ggml_cont(ctx0, last), css, n_seqs);
        }
        st->conv_state_out = ggml_concat(ctx0, ggml_concat(ctx0, parts[0], parts[1], 0), parts[2], 0);
    }

    // forget gate: g = lower_bound * sigmoid(exp(A_log) * (f_b(f_a(u)) + dt_bias)), per key channel.
    // ssm_a holds -exp(A_log) (converter), so exp(A_log) * x = -(ssm_a * x). (kimi-linear: -exp(A_log) * softplus(x) instead)
    ggml_tensor * gate_x = ggml_mul_mat(ctx0, layer.ssm_f_b, ggml_mul_mat(ctx0, layer.ssm_f_a, u));
    auto gate_chain = [&](ggml_tensor * x) {
        x = ggml_add(ctx0, x, layer.ssm_dt_b);
        x = ggml_reshape_3d(ctx0, x, head_dim, n_head, n_tokens);
        x = ggml_mul(ctx0, x, ggml_reshape_3d(ctx0, layer.ssm_a, 1, n_head, 1));
        return ggml_scale(ctx0, ggml_sigmoid(ctx0, ggml_neg(ctx0, x)), GLM_KDA_GATE_LOWER_BOUND);
    };
    // the fused recurrence op can take the raw projection and apply ADD(dt), MUL(A), NEG, SIGMOID, SCALE itself (5 dispatches fewer)
    const bool gate_fold = glm_kda_gate_fused_enabled() && !st->dbg && layer.ssm_dt_b->type == GGML_TYPE_F32 && layer.ssm_a->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(layer.ssm_dt_b) && ggml_is_contiguous(layer.ssm_a) && ggml_nelements(layer.ssm_dt_b) == d_inner &&
        ggml_nelements(layer.ssm_a) == n_head && gate_x->type == GGML_TYPE_F32;
    ggml_tensor * gate = gate_fold ? ggml_reshape_3d(ctx0, gate_x, head_dim, n_head, n_tokens) : gate_chain(gate_x);
    ggml_tensor * gk = ggml_reshape_4d(ctx0, gate, head_dim, n_head, n_seq_tokens, n_seqs);

    // beta = sigmoid(b_proj(u)); the shared recurrence applies the sigmoid itself, so it gets the raw projection
    ggml_tensor * beta_raw = ggml_mul_mat(ctx0, layer.ssm_beta, u);
    ggml_tensor * beta = ggml_reshape_4d(ctx0, beta_raw, n_head, 1, n_seq_tokens, n_seqs);

    const llm_kda_cb cb = [](ggml_tensor *, const char *, int) {};
    const bool elide = glm_kda_elide_cont_enabled();
    // the op takes F32 q/k/v with unit stride (any other strides), contiguous gk/beta/state; anything else keeps the graph path
    const bool fused = glm_kda_fused_enabled() && q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F32 && v->type == GGML_TYPE_F32 &&
        q->nb[0] == sizeof(float) && k->nb[0] == sizeof(float) && v->nb[0] == sizeof(float) && ggml_is_contiguous(state) &&
        ggml_is_contiguous(gk) && ggml_is_contiguous(beta) && state->ne[0] == v->ne[0] && state->ne[1] == q->ne[0];
    // the step op (T = 1, speculative token loop, or fused register-resident prefill for T <= 512) applies the gate itself;
    // the chunked prefill recurrence and the non-fused fallback need the finished log-decay
    const bool prefill_kda_fused = fused && !spec && n_seq_tokens > 1 && n_seq_tokens <= 512 && glm_kda_prefill_fused_enabled() &&
        !st->dbg && glm_layer_dev(g, il) != nullptr && ggml_backend_dev_type(glm_layer_dev(g, il)) != GGML_BACKEND_DEVICE_TYPE_CPU;
    const bool op_gate = gate_fold && fused && (spec || n_seq_tokens == 1 || prefill_kda_fused);
    if (gate_fold && !op_gate) {
        gk = ggml_reshape_4d(ctx0, gate_chain(gate_x), head_dim, n_head, n_seq_tokens, n_seqs);
    }
    ggml_tensor * gdt = op_gate ? layer.ssm_dt_b : nullptr;
    ggml_tensor * ga  = op_gate ? layer.ssm_a : nullptr;
    std::pair<ggml_tensor *, ggml_tensor *> r;
    if (spec) {
        // token-by-token recurrence (the same op sequence as single-token decode), snapshot after every token but the last
        auto tok = [&](ggml_tensor * x, int64_t t) {
            return ggml_view_4d(ctx0, x, x->ne[0], x->ne[1], 1, 1, x->nb[1], x->nb[2], x->nb[3], t * x->nb[2]);
        };
        ggml_tensor * s_t = state;
        ggml_tensor * o_all = nullptr;
        for (int64_t t = 0; t < n_seq_tokens; ++t) {
            auto rt = fused ? glm_kda_step(ctx0, tok(q, t), tok(k, t), tok(v, t), tok(gk, t), tok(beta, t), s_t, gdt, ga)
                            : llm_kda_autoregressive(ctx0, cb, GLM_KDA_QK_L2_EPS, tok(q, t), tok(k, t), tok(v, t), tok(gk, t), tok(beta, t), s_t, il, true, elide);
            ggml_tensor * o_t = ggml_reshape_2d(ctx0, rt.first, d_inner, 1);
            o_all = o_all ? ggml_concat(ctx0, o_all, o_t, 1) : o_t;
            s_t = rt.second;
            if (t + 1 < n_seq_tokens) {
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, s_t,
                    ggml_view_1d(ctx0, st->ssm_states_all, hp.n_embd_s(),
                        (st->spec_row0 + t) * hp.n_embd_s() * ggml_element_size(st->ssm_states_all))));
            }
        }
        r = { o_all, s_t };
    } else if (n_seq_tokens == 1) {
        r = fused ? glm_kda_step(ctx0, q, k, v, gk, beta, state, gdt, ga)
                  : llm_kda_autoregressive(ctx0, cb, GLM_KDA_QK_L2_EPS, q, k, v, gk, beta, state, il, true, elide);
    } else if (prefill_kda_fused) {
        r = glm_kda_step(ctx0, q, k, v, gk, beta, state, gdt, ga, /*last_state_only=*/true);
    } else {
        ggml_tensor * causal = ggml_tri(ctx0, ggml_fill_inplace(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, GLM_KDA_CHUNK_SIZE, GLM_KDA_CHUNK_SIZE), 1.0f), GGML_TRI_TYPE_LOWER);
        ggml_tensor * ident  = ggml_diag(ctx0, ggml_fill_inplace(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, GLM_KDA_CHUNK_SIZE), 1.0f));
        ggml_tensor * diag   = ggml_add(ctx0, causal, ident);
        ggml_build_forward_expand(gf, causal);
        ggml_build_forward_expand(gf, ident);
        ggml_build_forward_expand(gf, diag);
        r = llm_kda_chunking(ctx0, cb, GLM_KDA_QK_L2_EPS, q, k, v, gk, beta, state, causal, ident, diag, il, true);
    }
    ggml_tensor * o         = r.first;
    ggml_tensor * new_state = r.second;
    st->ssm_state_out = new_state;
    if (st->ssm_states_all) {
        ggml_build_forward_expand(gf,
            ggml_cpy(ctx0, new_state,
                ggml_view_1d(ctx0, st->ssm_states_all, hp.n_embd_s() * n_seqs,
                    st->kv_head * hp.n_embd_s() * ggml_element_size(st->ssm_states_all))));
    }

    if (st->dbg) {
        auto flat = [&](ggml_tensor * t) { return ggml_reshape_2d(ctx0, ggml_cont(ctx0, t), d_inner, n_tokens); };
        st->dbg->qkv_conv = ggml_concat(ctx0, ggml_concat(ctx0, flat(q), flat(k), 0), flat(v), 0);
        st->dbg->g        = gate;
        st->dbg->beta     = ggml_sigmoid(ctx0, beta_raw);
    }

    // o = RMSNorm(o) * o_norm * sigmoid(g_b(g_a(u))), then o_proj
    ggml_tensor * g2 = ggml_mul_mat(ctx0, layer.ssm_g_b, ggml_mul_mat(ctx0, layer.ssm_g_a, u));
    g2 = ggml_reshape_3d(ctx0, g2, head_dim, n_head, n_tokens);
    o  = ggml_reshape_3d(ctx0, o, head_dim, n_head, n_tokens);
    o  = ggml_mul(ctx0, ggml_rms_norm(ctx0, o, hp.f_norm_rms_eps), layer.ssm_o_norm);
    o  = ggml_mul(ctx0, o, ggml_sigmoid(ctx0, g2));
    // o is the output of a ggml_mul, already contiguous: a reshape suffices where the old graph copied it
    o  = elide && ggml_is_contiguous(o) ? ggml_reshape_2d(ctx0, o, d_inner, n_tokens) : ggml_cont_2d(ctx0, o, d_inner, n_tokens);
    return ggml_mul_mat(ctx0, layer.wo, o);
}

// ---------------------------------------------------------------------------------------------------------------
// DSA indexer and attention (HF Glm5NextTextIndexer / Glm5NextTextAttention)
//
// Cache (Task 5c). A DSA layer keeps, per token position (one cell per position, cell index == position, one sequence), in the hybrid
// memory's attention cache (llama_kv_cache, F32; the K and V tensors of the layer are reused for these two rows):
//   K row = ckv   [n_lora_kv = 512]  the MLA latent (kv_a_layernorm output); k and v are re-expanded from it with wkv_b
//   V row = pack  [ik(128) | gate(128) | valid(1) (| pk(128))] = 257 (385 with the pool-key cache) values: ik = LayerNorm(wk(u)), gate = kpool_gate(u), valid = the padding
//           flag (1 for every token of the one dense sequence; stored for HF parity, cells past the sequence end read 0)
// = 769 floats = 3076 B per token per DSA layer, x 11 layers = 33.8 KB per token (4096 tokens: 139 MB, 32768 tokens: 1.1 GB).
// Pool keys (pool p = tokens 4p..4p+3 counted from the first valid token, key = sum softmax(gate + ape) * ik per channel) are cached
// by default (LLAMA_GLM_POOL_KEY_CACHE=0 turns it off): the call that holds a pool's 4th token computes the key from the pool's
// 4 pack rows and stores it in the pk slot of that token's row; the indexer reads the keys of the complete pools from there. A partial
// pool never has a key (its 4th cell is not written yet) and its tokens reach attention through the tail. Without the cache every
// call recomputes the keys of all cached + new tokens - exact, but O(n_kv * 128) of 4-wide softmax / sum rows per layer per step.
// Selection: indexer scores of the new queries against the complete pools, top-k pools + tail -> token ids (cells).
// Attention reads the selected cached latents (gather path: gather selected ckv rows, expand with wkv_b, softmax per query) or, when
// many tokens are selected per call (a prefill ubatch), expands every cached latent once and masks. Same math, two shapes.
// Absorption: qk_rope_head_dim = 0, so decode (cached, T <= 8) runs MLA absorbed (q_abs = Wk^T q in latent space, o = Wv softmax(q_abs ckv^T) ckv)
// and never expands per-token K/V; prefill keeps the expand path. LLAMA_GLM_DSA_ABSORB=0 restores the old path.
// ---------------------------------------------------------------------------------------------------------------

// Window limits. Uncached (build without a cache): the whole prompt in one call, scores grow with T^2. Memory per DSA layer at
// T = 4096, F32:
//   attention scores kq [T_kv, T_q, 64]          = 4096 * 4096 * 64 * 4 B = 4.3 GB (soft_max writes a second copy: 8.6 GB)
//   expanded k and v   [256, 64, T] each          = 0.54 GB each
//   indexer scores     [n_pools, 32, T]           = 1024 * 32 * 4096 * 4 B = 0.54 GB, a handful of live copies (~2.7 GB)
// i.e. about 9-14 GB of transient graph memory. Cached: n_kv x T instead of T x T, so the same budget is n_ubatch * n_ctx <=
// GLM_DSA_MAX_WINDOW_ELEMS (= 4096 * 4096); the context clamps n_ubatch / n_ctx to it, and the builder fails with a clear error
// instead of an allocator abort if it is ever called with more.
static uint64_t g_glm_dsa_max_tensor_bytes = 0;
void glm_dsa_set_max_tensor_bytes(uint64_t bytes) { g_glm_dsa_max_tensor_bytes = bytes; }
uint64_t glm_dsa_max_tensor_bytes() {
    if (const char * e = getenv("LLAMA_GLM_DSA_MAX_TENSOR_BYTES")) {
        return (uint64_t) strtoull(e, nullptr, 10);
    }
    return g_glm_dsa_max_tensor_bytes;
}

static void glm_dsa_check_window(int64_t n_tokens, int64_t n_kv, bool cached, int64_t n_head = 0) {
    const uint64_t max_bytes = glm_dsa_max_tensor_bytes();
    if (cached && max_bytes > 0 && n_head > 0 && (uint64_t) n_tokens * (uint64_t) n_kv * (uint64_t) n_head * 4 > max_bytes) {
        throw std::runtime_error("GLM-5.3 DSA layer: the attention scores of n_tokens = " + std::to_string(n_tokens) + ", n_kv = " + std::to_string(n_kv) +
            ", n_head = " + std::to_string(n_head) + " are " + std::to_string((uint64_t) n_tokens * n_kv * n_head * 4 / 1000000) + " MB, above the " +
            std::to_string(max_bytes / 1000000) + " MB limit of a single graph tensor on this device (the op would run on the CPU or fault the GPU); " +
            "lower n_ubatch or n_ctx (LLAMA_GLM_DSA_MAX_TENSOR_BYTES overrides the limit)");
    }
    if (!cached ? n_tokens > GLM_DSA_MAX_PREFILL_TOKENS : (uint64_t) n_tokens * (uint64_t) n_kv > glm_dsa_max_window_elems()) {
        const double kq_gb = (double) n_tokens * n_kv * 64 * 4 / 1e9;
        throw std::runtime_error("GLM-5.3 DSA layer: n_tokens = " + std::to_string(n_tokens) + ", n_kv = " + std::to_string(n_kv) +
            (cached ? " exceeds the n_ubatch * n_ctx window of " + std::to_string(glm_dsa_max_window_elems())
                    : " exceeds the uncached prefill limit of " + std::to_string(GLM_DSA_MAX_PREFILL_TOKENS) + " tokens") +
            " (attention scores alone would need ~" + std::to_string((int) kq_gb) + " GB)");
    }
}

// per-token indexer keys of the new tokens: ik = LayerNorm(wk(u)) (eps 1e-6, with bias), gate = kpool_gate(u); both [D, T]
struct glm_idx_keys { ggml_tensor * ik; ggml_tensor * gate; };

static glm_idx_keys glm_indexer_keys(const glm_graph_ctx & g, int il, ggml_tensor * u) {
    ggml_context * ctx0 = g.ctx0;
    const auto & layer = g.model.layers[il];
    ggml_tensor * ik = ggml_mul_mat(ctx0, layer.indexer_attn_k, u); // [D, T]
    ik = ggml_norm(ctx0, ik, 1e-6f);
    ik = ggml_add(ctx0, ggml_mul(ctx0, ik, layer.indexer_k_norm), layer.indexer_k_norm_b);
    return { ik, ggml_mul_mat(ctx0, layer.indexer_kpool_gate, u) };
}

// pool keys of `n` complete pools from their per-token keys ik, gate [D, n * P] (contiguous):
// pool key = sum_j softmax_j(gate_j + ape_j) * ik_j  (softmax over the P tokens of a pool, per channel). Returns [D, n].
static ggml_tensor * glm_pool_keys(const glm_graph_ctx & g, int il, ggml_tensor * ik, ggml_tensor * gate, int64_t n) {
    ggml_context * ctx0 = g.ctx0;
    const auto & layer = g.model.layers[il];
    const int64_t P = g.model.hparams.indexer_pool_size;
    const int64_t D = g.model.hparams.indexer_head_dim;
    ggml_tensor * logits = ggml_add(ctx0, ggml_reshape_3d(ctx0, gate, D, P, n), layer.indexer_kpool_ape); // [D, P, n]
    ggml_tensor * probs  = ggml_soft_max(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, logits, 1, 0, 2, 3)));    // [P, D, n]
    ggml_tensor * ikp    = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, ik, D, P, n), 1, 0, 2, 3));
    return ggml_reshape_2d(ctx0, ggml_sum_rows(ctx0, ggml_mul(ctx0, probs, ikp)), D, n);
}

// Position-only tensors of the DSA indexer / cache plumbing. They depend on the query positions, the cell count and the layer-invariant
// hparams only, so all 11 DSA layers of a graph read the same ones; the first DSA layer builds them (lazily, per field) and the graph
// context keeps them for the rest (g.dsa_shared). Before this every layer rebuilt ~36 dispatches of identical arange / scale / sub /
// repeat / clamp / fill / concat chains per token. LLAMA_GLM_DSA_SHARED=0 restores the per-layer build (kill switch).
struct glm_dsa_shared {
    const ggml_tensor * qpos_in = nullptr; // cache->qpos (nullptr = uncached: positions 0..T-1, qpos_unc)
    int64_t T = 0, N = 0, n_topk = 0;
    bool    pool_keys = false;
    ggml_tensor * qpos_unc = nullptr;
    ggml_tensor * tiebreak = nullptr; // [n_pool] arange * 1e-30
    ggml_tensor * vis      = nullptr; // [n_pool, T] 0/1: the pool's last token is visible
    ggml_tensor * vis_off  = nullptr; // scale_bias(vis, FLT_MAX, -FLT_MAX)
    ggml_tensor * table    = nullptr; // [P, n_pool] token ids of each pool
    ggml_tensor * tail_pad = nullptr; // [P - 1 + pad, T] tail ids ++ -1 padding to the fixed output width
    ggml_tensor * ones     = nullptr; // [1, width, T] of 1 (dense mask scatter source)
    ggml_tensor * valid    = nullptr; // [1, T] of 1
    ggml_tensor * cell_i   = nullptr; // [P * T] I32 cells (pos - P + 1 .. pos) clamped to the cache
};

static int g_glm_dsa_shared = -1; // see glm_set_dsa_shared
void glm_set_dsa_shared(int mode) { g_glm_dsa_shared = mode; }
static bool glm_dsa_shared_enabled() {
    if (g_glm_dsa_shared >= 0) {
        return g_glm_dsa_shared != 0;
    }
    const char * v = getenv("LLAMA_GLM_DSA_SHARED");
    return !(v && v[0] == '0');
}

// the shared set of this graph for these (T, N, qpos, pool_keys, n_topk); a different key (another graph shape in the same context)
// starts a fresh set. With the kill switch off every call gets a fresh set, i.e. the old per-layer build.
static glm_dsa_shared & glm_dsa_get_shared(const glm_graph_ctx & g, int64_t T, int64_t N, const ggml_tensor * qpos_in, bool pool_keys, int64_t n_topk) {
    auto & sh = g.dsa_shared;
    if (!glm_dsa_shared_enabled() || !sh || sh->T != T || sh->N != N || sh->qpos_in != qpos_in || sh->pool_keys != pool_keys || sh->n_topk != n_topk) {
        sh = std::make_shared<glm_dsa_shared>();
        sh->T = T; sh->N = N; sh->qpos_in = qpos_in; sh->pool_keys = pool_keys; sh->n_topk = n_topk;
    }
    return *sh;
}

// F32 (-1 = invalid) form of the indexer output; the public entry point casts it to I32.
// u, qr: the T query tokens; ik_all, gate_all: [D, N] keys of ALL N tokens the queries may see (N = T when uncached, else the cache
// cells); qpos: F32 [T] position of each query (token position == key index).
// index_kpool_always_select_tail is hard-wired to true: GLM-5.3-Flash's config has it set, and the 2051-wide layout assumes it.
static ggml_tensor * glm_indexer_f32(const glm_graph_ctx & g, int il, ggml_tensor * u, ggml_tensor * qr,
        ggml_tensor * ik_all, ggml_tensor * gate_all, ggml_tensor * qpos, int64_t n_topk, glm_dsa_shared & sh, ggml_tensor * pk_cached = nullptr, int64_t n_cells = 0) {
    ggml_context * ctx0 = g.ctx0;
    const auto & hp    = g.model.hparams;
    const auto & layer = g.model.layers[il];
    GGML_ASSERT(layer.indexer_attn_q_b && layer.indexer_kpool_gate && "layer is not a DSA layer");

    const int64_t T = u->ne[1];
    // pk_cached (pool-key cache): [D, n_pool] keys of the complete pools read from the cache (null when there are none); the caller then passes
    // the cell count n_cells and ik_all / gate_all are unused
    const int64_t N = n_cells > 0 ? n_cells : ik_all->ne[1];
    const int64_t P = hp.indexer_pool_size;
    const int64_t D = hp.indexer_head_dim;
    const int64_t H = hp.indexer_n_head;
    if (n_topk <= 0) {
        n_topk = hp.index_topk;
    }
    // HF drops the incomplete last pool (keep = pool_valid.any(0)): its tokens appear only through the tail, and the pool
    // section is floor(N / P) pools wide, so the tail and the -1 padding start at the same slot as in HF.
    // (With a cache N is the cell count; cells past the sequence end form pools that are never visible.)
    const int64_t n_pool = N / P;
    const int64_t sel_k  = std::min<int64_t>(n_topk / P, n_pool);
    const int64_t width  = n_topk + P - 1;
    if (n_topk < P) {
        throw std::runtime_error("GLM-5.3 DSA indexer: n_topk " + std::to_string(n_topk) + " is smaller than the pool size");
    }
    ggml_tensor * out = nullptr;
    if (sel_k > 0) {
        ggml_tensor * pk;
        if (pk_cached) {
            GGML_ASSERT(pk_cached->ne[0] == D && pk_cached->ne[1] == n_pool);
            pk = pk_cached;
        } else {
            ggml_tensor * ik   = ik_all;
            ggml_tensor * gate = gate_all;
            if (n_pool * P != N) {
                // only complete pools are scored: drop the tokens of the incomplete last pool (they reach attention via the tail)
                ik   = ggml_cont(ctx0, ggml_view_2d(ctx0, ik,   D, n_pool * P, ik->nb[1],   0));
                gate = ggml_cont(ctx0, ggml_view_2d(ctx0, gate, D, n_pool * P, gate->nb[1], 0));
            }
            pk = glm_pool_keys(g, il, ik, gate, n_pool); // [D, n_pool]
        }

        // scores[p, t] = sum_h w[h, t] * relu(iq[:, h, t] . pk[:, p] * D^-0.5), w = weights_proj(u) * H^-0.5
        ggml_tensor * iq = ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, layer.indexer_attn_q_b, qr), D, H * T);
        ggml_tensor * s  = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, pk, iq), n_pool, H, T);
        ggml_tensor * w = ggml_scale(ctx0, ggml_mul_mat(ctx0, layer.indexer_proj, u), 1.0f / sqrtf((float) H)); // [H, T]
        ggml_tensor * scores;
        ggml_tensor * red = ggml_dsa_idx_reduce(ctx0, s, w, 1.0f / sqrtf((float) D));
        if (glm_dsa_idx_reduce_ok(g, il, red)) {
            // one pass over the [n_pool, H, T] scores instead of scale, relu, mul, cont(permute), sum_rows
            scores = red;
        } else {
            s = ggml_relu(ctx0, ggml_scale(ctx0, s, 1.0f / sqrtf((float) D)));
            s = ggml_mul(ctx0, s, ggml_reshape_3d(ctx0, w, 1, H, T));
            s = ggml_sum_rows(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, s, 1, 0, 2, 3)));   // [1, n_pool, T]
            scores = ggml_reshape_2d(ctx0, s, n_pool, T);
        }
        // deterministic ties: relu leaves exact-zero scores, and std::partial_sort picks among equal values by row width and history,
        // so the selection would depend on how the sequence was chunked (n_kv, ubatch size). -1e-30 * pool index makes the lower
        // (older) pool win a tie; it is below float resolution for any nonzero score (HF's torch.topk is arbitrary on ties, too).
        if (!sh.tiebreak) {
            sh.tiebreak = ggml_scale(ctx0, ggml_arange(ctx0, 0.0f, (float) n_pool, 1.0f), 1e-30f);
        }
        scores = ggml_sub(ctx0, scores, sh.tiebreak);

        // visibility: a pool is selectable only when its LAST token is visible (<= the query position)
        if (!sh.vis) {
            ggml_tensor * pool_end = ggml_scale_bias(ctx0, ggml_arange(ctx0, 0.0f, (float) n_pool, 1.0f), (float) P, (float) (P - 1)); // [n_pool]
            ggml_tensor * qmat     = ggml_repeat(ctx0, ggml_reshape_2d(ctx0, qpos, 1, T), scores);       // [n_pool, T]
            // vis = (q - pool_end >= 0) as exact 0/1: clamp(2 * diff + 1, 0, 1) for integral diff
            sh.vis     = ggml_clamp(ctx0, ggml_scale_bias(ctx0, ggml_sub(ctx0, qmat, pool_end), 2.0f, 1.0f), 0.0f, 1.0f);
            sh.vis_off = ggml_scale_bias(ctx0, sh.vis, FLT_MAX, -FLT_MAX);
        }
        ggml_tensor * vis = sh.vis;
        // masked_fill(~visible, finfo.min)
        scores = ggml_add(ctx0, ggml_mul(ctx0, scores, vis), sh.vis_off);

        // top (n_topk / P) pools: prefer GGML_OP_TOP_K when supported by the layer's device (avoids >1024 ARGSORT
        // CPU fallbacks on ROCm/HIP at n_ctx > 4096 and CUB DeviceSegmentedSort scratch/sync on CUDA); fall back
        // to ggml_argsort_top_k when the device does not support large-K GGML_OP_TOP_K (e.g. Vulkan).
        ggml_tensor * sel = nullptr;
        if (ggml_backend_dev_t dev = glm_layer_dev(g, il); dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            ggml_tensor * cand = ggml_top_k(ctx0, scores, (int) sel_k);
            if (ggml_backend_dev_supports_op(dev, cand)) {
                sel = cand;
            }
        }
        if (!sel) {
            sel = ggml_argsort_top_k(ctx0, scores, (int) sel_k);                                      // [sel_k, T] I32
        }
        ggml_tensor * sel_valid = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, vis, 1, n_pool, T), sel); // [1, sel_k, T]

        // expand each pool to its P raw token ids; invalid pools become -1. Ids are exact in F32 (< 2^24).
        if (!sh.table) {
            sh.table = ggml_reshape_2d(ctx0, ggml_arange(ctx0, 0.0f, (float) (n_pool * P), 1.0f), P, n_pool);
        }
        ggml_tensor * table = sh.table;
        // get_rows needs a->ne[2] == idx->ne[1]: gather with the flattened index vector instead
        ggml_tensor * raw   = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, table, ggml_reshape_1d(ctx0, ggml_cont(ctx0, sel), sel_k * T)), P, sel_k, T);
        raw = ggml_scale_bias(ctx0, ggml_mul(ctx0, ggml_scale_bias(ctx0, raw, 1.0f, 1.0f), sel_valid), 1.0f, -1.0f);
        out = ggml_reshape_2d(ctx0, raw, P * sel_k, T);
    }

    // tail: the visible tokens of the incomplete pool the query sits in: positions (t+1) - tc .. t, tc = (t+1) mod P; then the -1 padding to
    // the fixed output width. Position-only, so built once per graph (tail_pad = tail ++ padding).
    {
        const int64_t pad = width - ((out ? out->ne[0] : 0) + (P > 1 ? P - 1 : 0));
        GGML_ASSERT(pad >= 0);
        if (!sh.tail_pad && (P > 1 || pad > 0)) {
            ggml_tensor * tail = nullptr;
            if (P > 1) {
                ggml_tensor * q1    = ggml_scale_bias(ctx0, qpos, 1.0f, 1.0f);
                ggml_tensor * tc    = ggml_sub(ctx0, q1, ggml_scale(ctx0, ggml_floor(ctx0, ggml_scale(ctx0, q1, 1.0f / (float) P)), (float) P));
                ggml_tensor * start = ggml_sub(ctx0, q1, tc);
                ggml_tensor * shape = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, P - 1, T); // shape template only
                ggml_tensor * startM = ggml_repeat(ctx0, ggml_reshape_2d(ctx0, start, 1, T), shape);
                ggml_tensor * tcM    = ggml_repeat(ctx0, ggml_reshape_2d(ctx0, tc,    1, T), shape);
                ggml_tensor * j      = ggml_arange(ctx0, 0.0f, (float) (P - 1), 1.0f);
                ggml_tensor * tail_ok = ggml_clamp(ctx0, ggml_scale_bias(ctx0, ggml_sub(ctx0, tcM, j), 2.0f, -1.0f), 0.0f, 1.0f); // j < tc
                tail = ggml_add(ctx0, startM, j);
                tail = ggml_scale_bias(ctx0, ggml_mul(ctx0, ggml_scale_bias(ctx0, tail, 1.0f, 1.0f), tail_ok), 1.0f, -1.0f);
            }
            if (pad > 0) {
                ggml_tensor * fill = ggml_fill_inplace(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, pad, T), -1.0f);
                tail = tail ? ggml_concat(ctx0, tail, fill, 0) : fill;
            }
            sh.tail_pad = tail;
        }
        if (sh.tail_pad) {
            out = out ? ggml_concat(ctx0, out, sh.tail_pad, 0) : sh.tail_pad;
        }
    }
    GGML_ASSERT(out && out->ne[0] == width);
    return out;
}

ggml_tensor * build_glm_indexer(const glm_graph_ctx & g, int il, ggml_tensor * u, ggml_tensor * qr, int64_t n_topk) {
    // uncached form: token i is at position i, the keys are those of the T tokens themselves
    const int64_t T = u->ne[1];
    glm_dsa_check_window(T, T, false);
    const glm_idx_keys keys = glm_indexer_keys(g, il, u);
    glm_dsa_shared & sh = glm_dsa_get_shared(g, T, T, nullptr, false, n_topk);
    if (!sh.qpos_unc) {
        sh.qpos_unc = ggml_arange(g.ctx0, 0.0f, (float) T, 1.0f);
    }
    // F32 -> I32 cast: supported by the Vulkan backend (cpy_f32_i32 pipelines)
    return ggml_cast(g.ctx0, glm_indexer_f32(g, il, u, qr, keys.ik, keys.gate, sh.qpos_unc, n_topk, sh), GGML_TYPE_I32);
}

ggml_tensor * build_glm_dsa_layer(const glm_graph_ctx & g, int il, ggml_tensor * u, glm_dsa_debug * dbg, int64_t n_topk, const glm_dsa_cache * cache) {
    ggml_context * ctx0 = g.ctx0;
    const auto & hp    = g.model.hparams;
    const auto & layer = g.model.layers[il];
    GGML_ASSERT(layer.wq_a && layer.wkv_b && layer.indexer_attn_q_b && "layer is not a DSA layer");

    const int64_t n_head = hp.tp_n_head_dsa(il); // this rank's heads under TP
    const int64_t hk     = hp.n_embd_head_qk_nope_dsa; // NoPE: qk_rope is 0, so the key head is the nope part only
    const int64_t hv     = hp.n_embd_head_v(il);
    const int64_t D      = hp.indexer_head_dim;
    const int64_t T      = u->ne[1];

    ggml_tensor * qr = ggml_mul(ctx0, ggml_rms_norm(ctx0, ggml_mul_mat(ctx0, layer.wq_a, u), hp.f_norm_rms_eps), layer.attn_q_a_norm);
    ggml_tensor * q  = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, layer.wq_b, qr), hk, n_head, T);

    // latent KV (the thing the cache stores), expanded below to full multi-head k and v: kv_b_proj -> [head_k + head_v, n_head, N]
    ggml_tensor * ckv = ggml_mul(ctx0, ggml_rms_norm(ctx0, ggml_mul_mat(ctx0, layer.wkv_a_mqa, u), hp.f_norm_rms_eps), layer.attn_kv_a_norm);

    // keys of every token a query may see: just this call's tokens (uncached) or the whole cache after writing this call's tokens
    const glm_idx_keys keys = glm_indexer_keys(g, il, u);
    ggml_tensor * ckv_all = ckv;
    ggml_tensor * ik_all  = keys.ik;
    ggml_tensor * gate_all = keys.gate;
    ggml_tensor * pk_cached = nullptr; // pool-key cache: keys of the complete pools read back from the cache
    ggml_tensor * qpos;
    int64_t N = T;
    glm_dsa_shared & sh = glm_dsa_get_shared(g, T, cache ? cache->n_kv : T, cache ? cache->qpos : nullptr, cache && cache->pool_keys, n_topk);
    if (cache) {
        GGML_ASSERT(cache->store_ckv && cache->store_pack && cache->qpos && cache->n_kv >= 1);
        N = cache->n_kv;
        glm_dsa_check_window(T, N, true, n_head);
        if (!sh.valid) {
            sh.valid = ggml_fill_inplace(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, T), 1.0f);
        }
        ggml_tensor * valid = sh.valid;
        ggml_tensor * pack  = ggml_concat(ctx0, ggml_concat(ctx0, keys.ik, keys.gate, 0), valid, 0); // [2D + 1, T]
        ckv_all = cache->store_ckv(ckv);                                                              // [n_lora_kv, N]
        ggml_tensor * pack_all;
        if (cache->pool_keys) {
            // Pool-key cache: the row of the LAST token of each pool (position % P == P - 1) also holds that pool's key, computed once
            // here from the pool's P pack rows (some may come from earlier calls, so they are read back from the cache) instead of by
            // every later call over all cells. Two writes: the keys first, then the same rows with the pool key appended. The key slot
            // of any other token is written too (the pool "ending" at it) but never read: only cells P*p+P-1 of complete pools are.
            // A rolled-back cell is rewritten by its re-decode (both writes), and a pool is only read once its last cell is visible.
            const int64_t P = hp.indexer_pool_size;
            pack_all = cache->store_pack(ggml_concat(ctx0, pack, keys.ik, 0));                        // [3D + 1, N]; pk slot is a placeholder
            ggml_tensor * ik_c   = ggml_view_2d(ctx0, pack_all, D, N, pack_all->nb[1], 0);
            ggml_tensor * gate_c = ggml_view_2d(ctx0, pack_all, D, N, pack_all->nb[1], D * ggml_element_size(pack_all));
            // cells (pos - P + 1 .. pos) of every token of the call; negative positions (first pool) clamp to 0 and are never read
            if (!sh.cell_i) {
                ggml_tensor * j   = ggml_arange(ctx0, -(float) (P - 1), 1.0f, 1.0f);                                  // [P]
                ggml_tensor * cell = ggml_clamp(ctx0, ggml_add(ctx0, ggml_repeat(ctx0, ggml_reshape_2d(ctx0, cache->qpos, 1, T),
                                     ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, P, T)), j), 0.0f, (float) (N - 1));    // [P, T]
                sh.cell_i = ggml_reshape_1d(ctx0, ggml_cast(ctx0, ggml_cont(ctx0, cell), GGML_TYPE_I32), P * T);
            }
            ggml_tensor * cell_i = sh.cell_i;
            ggml_tensor * ik_w   = ggml_get_rows(ctx0, ik_c,   cell_i);                                       // [D, P * T]
            ggml_tensor * gate_w = ggml_get_rows(ctx0, gate_c, cell_i);
            ggml_tensor * pk_new = glm_pool_keys(g, il, ik_w, gate_w, T);                                     // [D, T]
            pack_all = cache->store_pack(ggml_concat(ctx0, pack, pk_new, 0));                                 // [3D + 1, N]
        } else {
            pack_all = cache->store_pack(pack);                                                           // [2D + 1, N]
        }
        if (cache->pool_keys) {
            // keys of the complete pools: the pk slot of cells P*p + P - 1, p < N / P (a strided view, made contiguous for the matmul)
            const int64_t P = hp.indexer_pool_size;
            const int64_t n_pool = N / P;
            if (n_pool > 0) {
                const size_t es = ggml_element_size(pack_all);
                pk_cached = ggml_cont(ctx0, ggml_view_2d(ctx0, pack_all, D, n_pool, P * pack_all->nb[1], (P - 1) * pack_all->nb[1] + (2 * D + 1) * es));
            }
        } else {
            ik_all   = ggml_cont(ctx0, ggml_view_2d(ctx0, pack_all, D, N, pack_all->nb[1], 0));
            gate_all = ggml_cont(ctx0, ggml_view_2d(ctx0, pack_all, D, N, pack_all->nb[1], D * ggml_element_size(pack_all)));
        }
        qpos = cache->qpos;
    } else {
        glm_dsa_check_window(T, T, false);
        if (!sh.qpos_unc) {
            sh.qpos_unc = ggml_arange(ctx0, 0.0f, (float) T, 1.0f);
        }
        qpos = sh.qpos_unc;
    }

    // selected token ids [width, T] (cells == positions), -1 = invalid
    ggml_tensor * idx_f = glm_indexer_f32(g, il, u, qr, ik_all, gate_all, qpos, n_topk, sh, pk_cached, N);
    const int64_t width = idx_f->ne[0];
    ggml_tensor * idx_i = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);
    if (tp_graph_state * tp = glm_tp(g); tp && tp->check_every > 0) {
        // LLAMA_TP_CHECK: the indexer is replicated, so every rank must select the same tokens
        ggml_build_forward_expand(g.gf, tp_hash_check(ctx0, idx_i, tp, TP_SITE_CHECK_INDEXER, il));
    }
    if (g.cb) {
        (*g.cb)(idx_i, "glm_dsa_topk", il);
        ggml_build_forward_expand(g.gf, idx_i); // kept in the graph so an eval callback can read it
    }
    ggml_tensor * invalid = ggml_clamp(ctx0, ggml_scale_bias(ctx0, idx_f, -2.0f, -1.0f), 0.0f, 1.0f); // 1 iff idx < 0 (integral idx)

    const bool gather = cache && (g_glm_dsa_attn_mode == 1 || (g_glm_dsa_attn_mode == 0 && width * T < N));
    // sparse mask over all N cached cells: token s is attended by query t iff s is in idx[:, t] (the indexer already applied causality).
    // Ones are scattered into a [1, N + 1, T] map; invalid (-1) entries go to the extra trash row N.
    auto dense_mask = [&]() {
        ggml_tensor * idx_s = ggml_cast(ctx0, ggml_add(ctx0, idx_f, ggml_scale(ctx0, invalid, (float) (N + 1))), GGML_TYPE_I32);
        ggml_tensor * dst   = ggml_fill_inplace(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, N + 1, T), 0.0f);
        ggml_build_forward_expand(g.gf, dst); // the zero fill must run before the scatter
        if (!sh.ones) {
            sh.ones = ggml_fill_inplace(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, width, T), 1.0f);
        }
        ggml_tensor * ones = sh.ones;
        ggml_tensor * sc   = ggml_set_rows(ctx0, dst, ones, idx_s);
        ggml_tensor * m01  = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, sc, 1, N, T, sc->nb[1], sc->nb[2], 0), N, T); // [kv, q]
        return ggml_scale_bias(ctx0, m01, FLT_MAX, -FLT_MAX); // 1 -> 0, 0 -> finfo.min (HF eager)
    };

    const bool absorb_weights = glm_dsa_absorb_enabled() && layer.wk_b && layer.wk_b->ne[0] == hk && layer.wk_b->ne[2] == n_head &&
                                (!layer.wv_b || layer.wv_b->ne[1] == hv) && layer.wkv_b->ne[1] == n_head * (hk + hv);
    // fused sparse attention (cached prefill only; decode-sized batches keep the absorbed mat-vec path)
    ggml_tensor * sparse_ol = nullptr; // [lora, n_head, T]
    // (the gather / dense-mask test modes pick the path under test: they disable the fused op)
    if (cache && !dbg && T > 8 && absorb_weights && N > width && g_glm_dsa_attn_mode == 0 && glm_dsa_sparse_attn_wanted(N)) {
        ggml_tensor * qa3 = ggml_mul_mat(ctx0, layer.wk_b, ggml_permute(ctx0, q, 0, 2, 1, 3));                 // [lora, T, n_head]
        ggml_prec_set_acc(qa3, GGML_PREC_F32);
        qa3 = ggml_cont(ctx0, ggml_permute(ctx0, qa3, 0, 2, 1, 3));                                              // [lora, n_head, T]
        ggml_tensor * node = ggml_dsa_attn(ctx0, qa3, ckv_all, idx_i, 1.0f / sqrtf((float) hk));
        ggml_backend_dev_t dev = glm_layer_dev(g, il);
        const bool dev_ok = dev && ggml_backend_dev_supports_op(dev, node) &&
                            (glm_dsa_sparse_attn_forced() || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU);
        if (dev_ok) {
            sparse_ol = node;
            ++g_glm_dsa_sparse_attn_built;
        }
    }
    const bool absorb = !sparse_ol && cache && !dbg && T <= glm_dsa_absorb_max_t() && absorb_weights;
    ggml_tensor * o;
    if (sparse_ol) {
        // o_h = Wv_h (sum_s p_s c_s): the per-head value expansion of the latent attention output, as in the absorbed branch below
        const int64_t lora = layer.wkv_b->ne[0];
        const size_t  rb   = layer.wkv_b->nb[1];
        ggml_tensor * wv   = layer.wv_b ? layer.wv_b : ggml_view_3d(ctx0, layer.wkv_b, lora, hv, n_head, rb, rb * (hk + hv), rb * hk);
        ggml_tensor * ol3  = ggml_permute(ctx0, sparse_ol, 0, 2, 1, 3);                                        // [lora, T, n_head]
        o = ggml_mul_mat(ctx0, wv, ol3);                                                                         // [hv, T, n_head]
        ggml_prec_set_acc(o, GGML_PREC_F32);
        o = ggml_cont_2d(ctx0, ggml_permute(ctx0, o, 0, 2, 1, 3), hv * n_head, T);
    } else if (absorb) {
        // MLA weight absorption (qk_rope = 0): with k_h = Wk_h c and v_h = Wv_h c for the latent c,
        //   q_h . k_h = (Wk_h^T q_h) . c    and    sum_s p_s v_h,s = Wv_h (sum_s p_s c_s)
        // so attention runs on the shared latents directly and the per-token K/V expansion (the decode cost that grew with context) is gone.
        const int64_t lora = layer.wkv_b->ne[0];
        const size_t  rb   = layer.wkv_b->nb[1];
        // Wk_h^T as [hk, lora, n_head], F32, built once at load from wkv_b (build_glm_dsa_absorb_weights): no per-token cast or transpose
        ggml_tensor * wkT = layer.wk_b;
        // Wv_h: the V rows of each head, [lora, hv, n_head] (contraction over the latent = ne0 already)
        // (a quantized wkv_b gets an exact F32 copy at load: multiplying the quantized rows would also quantize the latent-space activations)
        ggml_tensor * wv  = layer.wv_b ? layer.wv_b : ggml_view_3d(ctx0, layer.wkv_b, lora, hv, n_head, rb, rb * (hk + hv), rb * hk);

        const bool per_token = T > 1 && T <= 8 && glm_dsa_pertoken_mv_enabled();
        ggml_tensor * qa;
        if (per_token) {
            qa = nullptr;
            for (int64_t t = 0; t < T; ++t) {
                ggml_tensor * qt = ggml_view_3d(ctx0, q, hk, 1, n_head, q->nb[1], q->nb[1], t * q->nb[2]);    // [hk, 1, n_head]
                ggml_tensor * r  = ggml_mul_mat(ctx0, wkT, qt);                                                // [lora, 1, n_head]
                r  = ggml_reshape_4d(ctx0, r, lora, 1, n_head, 1);
                qa = qa ? ggml_concat(ctx0, qa, r, 3) : r;
            }                                                                                                  // [lora, 1, n_head, T]
        } else {
            qa = ggml_mul_mat(ctx0, wkT, ggml_permute(ctx0, q, 0, 2, 1, 3));                                   // [lora, T, n_head]
            qa = ggml_reshape_4d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, qa, 0, 2, 1, 3)), lora, 1, n_head, T); // [lora, 1, n_head, T]
        }

        ggml_tensor * sel;  // [lora, S, 1, T or 1]
        ggml_tensor * mask; // [width or N, 1, 1, T]
        if (gather) {
            // each query reads <= `width` cached latents; invalid (-1) slots read row 0 and are masked
            ggml_tensor * idx_g = ggml_cast(ctx0, ggml_add(ctx0, idx_f, invalid), GGML_TYPE_I32);
            sel  = ggml_reshape_4d(ctx0, ggml_get_rows(ctx0, ckv_all, ggml_reshape_1d(ctx0, ggml_cont(ctx0, idx_g), width * T)), lora, width, 1, T);
            mask = ggml_reshape_4d(ctx0, ggml_scale(ctx0, invalid, -FLT_MAX), width, 1, 1, T);
        } else {
            sel  = ggml_reshape_4d(ctx0, ckv_all, lora, N, 1, 1); // shared by every query (mul_mat broadcasts it over T)
            mask = ggml_reshape_4d(ctx0, dense_mask(), N, 1, 1, T);
        }
        const bool dense_gemm = !gather && T > 8 && glm_dsa_dense_gemm_enabled();
        ggml_tensor * kq_in;
        if (dense_gemm) {
            ggml_tensor * s2 = ggml_mul_mat(ctx0, ggml_reshape_2d(ctx0, sel, lora, N), ggml_reshape_2d(ctx0, qa, lora, n_head * T));
            ggml_prec_set_acc(s2, GGML_PREC_F32);
            kq_in = ggml_reshape_4d(ctx0, s2, N, 1, n_head, T);
        } else {
            kq_in = ggml_mul_mat(ctx0, sel, qa);
        }
        // in place on the GEMM scores (a reshape view of the matmul output is never reused by the allocator, which doubled the scores' memory)
        ggml_tensor * kq  = dense_gemm ? ggml_soft_max_ext_inplace(ctx0, kq_in, mask, 1.0f / sqrtf((float) hk), 0.0f)
                                       : ggml_soft_max_ext(ctx0, kq_in, mask, 1.0f / sqrtf((float) hk), 0.0f);   // [S, 1, n_head, T]
        ggml_tensor * selT = ggml_cont(ctx0, ggml_permute(ctx0, sel, 1, 0, 2, 3));                              // [S, lora, 1, T or 1]
        ggml_tensor * ol;                                                                                        // [lora, 1, n_head, T]
        if (dense_gemm) {
            ggml_tensor * o2 = ggml_mul_mat(ctx0, ggml_reshape_2d(ctx0, selT, N, lora), ggml_reshape_2d(ctx0, kq, N, n_head * T));
            ggml_prec_set_acc(o2, GGML_PREC_F32);
            ol = ggml_reshape_4d(ctx0, o2, lora, 1, n_head, T);
        } else {
            ol = ggml_mul_mat(ctx0, selT, kq);
        }
        if (per_token) {
            ggml_tensor * oc = nullptr;
            for (int64_t t = 0; t < T; ++t) {
                ggml_tensor * ot = ggml_view_3d(ctx0, ol, lora, 1, n_head, ol->nb[1], ol->nb[2], t * ol->nb[3]); // [lora, 1, n_head]
                ggml_tensor * r  = ggml_reshape_4d(ctx0, ggml_mul_mat(ctx0, wv, ot), hv, 1, n_head, 1);          // [hv, 1, n_head, 1]
                oc = oc ? ggml_concat(ctx0, oc, r, 3) : r;
            }
            o = ggml_reshape_2d(ctx0, oc, hv * n_head, T);
        } else {
            ggml_tensor * ol3 = ggml_permute(ctx0, ggml_reshape_3d(ctx0, ol, lora, n_head, T), 0, 2, 1, 3);     // [lora, T, n_head]
            o = ggml_mul_mat(ctx0, wv, ol3);                                                                     // [hv, T, n_head]
            o = ggml_cont_2d(ctx0, ggml_permute(ctx0, o, 0, 2, 1, 3), hv * n_head, T);
        }
    } else if (gather) {
        // gather-then-expand: each query attends to <= `width` (2051) cached latents, so gather those rows of ckv, expand just them
        // with kv_b_proj (width * T rows instead of N) and run a per-query softmax. Invalid (-1) slots read row 0 and are masked.
        ggml_tensor * idx_g = ggml_cast(ctx0, ggml_add(ctx0, idx_f, invalid), GGML_TYPE_I32);                // -1 -> 0
        ggml_tensor * sel   = ggml_get_rows(ctx0, ckv_all, ggml_reshape_1d(ctx0, ggml_cont(ctx0, idx_g), width * T)); // [n_lora_kv, width * T]
        ggml_tensor * kv    = ggml_reshape_4d(ctx0, ggml_mul_mat(ctx0, layer.wkv_b, sel), hk + hv, n_head, width, T);
        ggml_tensor * k     = ggml_view_4d(ctx0, kv, hk, n_head, width, T, kv->nb[1], kv->nb[2], kv->nb[3], 0);
        ggml_tensor * v     = ggml_view_4d(ctx0, kv, hv, n_head, width, T, kv->nb[1], kv->nb[2], kv->nb[3], hk * ggml_element_size(kv));
        ggml_tensor * kp    = ggml_permute(ctx0, k, 0, 2, 1, 3);                                              // [hk, width, n_head, T]
        ggml_tensor * qp    = ggml_permute(ctx0, ggml_reshape_4d(ctx0, q, hk, n_head, 1, T), 0, 2, 1, 3);     // [hk, 1, n_head, T]
        ggml_tensor * vt    = ggml_cont(ctx0, ggml_permute(ctx0, v, 1, 2, 0, 3));                             // [width, hv, n_head, T]
        ggml_tensor * mask  = ggml_reshape_4d(ctx0, ggml_scale(ctx0, invalid, -FLT_MAX), width, 1, 1, T);     // finfo.min on invalid slots
        ggml_tensor * kq    = ggml_soft_max_ext(ctx0, ggml_mul_mat(ctx0, kp, qp), mask, 1.0f / sqrtf((float) hk), 0.0f); // [width, 1, n_head, T]
        o = ggml_cont_2d(ctx0, ggml_mul_mat(ctx0, vt, kq), hv * n_head, T);                                   // [hv, 1, n_head, T]
    } else {
        ggml_tensor * kv = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, layer.wkv_b, ckv_all), hk + hv, n_head, N);
        ggml_tensor * k  = ggml_view_3d(ctx0, kv, hk, n_head, N, kv->nb[1], kv->nb[2], 0);
        ggml_tensor * v  = ggml_view_3d(ctx0, kv, hv, n_head, N, kv->nb[1], kv->nb[2], hk * ggml_element_size(kv));

        ggml_tensor * mask = dense_mask();

        // softmax(q k^T * head_k^-0.5 + mask) v, per head
        ggml_tensor * qp = ggml_permute(ctx0, q, 0, 2, 1, 3); // [hk, T, n_head]
        ggml_tensor * kp = ggml_permute(ctx0, k, 0, 2, 1, 3);
        ggml_tensor * vt = ggml_cont(ctx0, ggml_permute(ctx0, v, 1, 2, 0, 3)); // [N, hv, n_head]
        ggml_tensor * kq = ggml_soft_max_ext(ctx0, ggml_mul_mat(ctx0, kp, qp), mask, 1.0f / sqrtf((float) hk), 0.0f); // [N, T, n_head]
        o = ggml_mul_mat(ctx0, vt, kq);                                                // [hv, T, n_head]
        o = ggml_cont_2d(ctx0, ggml_permute(ctx0, o, 0, 2, 1, 3), hv * n_head, T);
        if (dbg) {
            dbg->k = ggml_cont(ctx0, k); // a copy: a view of an in-graph tensor is not safe to mark as output
            dbg->v = ggml_cont(ctx0, v);
        }
    }

    if (dbg) {
        dbg->qr   = qr;
        dbg->ckv  = ckv;
        dbg->q    = ggml_cont(ctx0, q);
        dbg->topk = idx_i;
    }
    return ggml_mul_mat(ctx0, layer.wo, o);
}

// ---------------------------------------------------------------------------
// mHC residual. HF Glm5NextTextHyperConnection: xn = unweighted RMSNorm over the flattened hc_mult*n_embd (rms_norm_eps),
// z = xn @ fn^T, pre = sigmoid(z_pre*s0 + b_pre) + eps, post = 2*sigmoid(z_post*s1 + b_post),
// C = softmax_j(z_C*s2 + b_C) + eps, then column-normalise (sum over i) once and (row, column) normalise hc_sinkhorn_iters-1
// more times, every division by (sum + eps). The LAST op is the column normalisation, so columns sum to 1 exactly and rows to ~1.
// ---------------------------------------------------------------------------

// ggml's [hc, hc, T] transpose of the two matrix dims, contiguous
static ggml_tensor * glm_mat_t(ggml_context * ctx0, ggml_tensor * m) {
    return ggml_cont(ctx0, ggml_permute(ctx0, m, 1, 0, 2, 3));
}

// m / (sum over ne0 + eps)
static ggml_tensor * glm_norm_ne0(ggml_context * ctx0, ggml_tensor * m, float eps) {
    return ggml_div(ctx0, m, ggml_scale_bias(ctx0, ggml_sum_rows(ctx0, m), 1.0f, eps));
}

glm_mhc_weights build_glm_mhc_pre_unrolled(const glm_graph_ctx & g, ggml_tensor * X, ggml_tensor * fn, ggml_tensor * base, ggml_tensor * scale) {
    ggml_context * ctx0 = g.ctx0;
    const auto & hp = g.model.hparams;
    const int64_t hc       = hp.hc_mult;
    const int64_t n_embd   = X->ne[0];
    const int64_t n_tokens = X->ne[2];
    GGML_ASSERT(X->ne[1] == hc && ggml_is_contiguous(X));
    GGML_ASSERT(fn->ne[0] == hc * n_embd && fn->ne[1] == (2 + hc) * hc);
    GGML_ASSERT(hp.hc_sinkhorn_iters >= 1);

    ggml_tensor * flat = ggml_reshape_2d(ctx0, X, hc * n_embd, n_tokens);
    ggml_tensor * z    = ggml_mul_mat(ctx0, fn, ggml_rms_norm(ctx0, flat, hp.f_norm_rms_eps)); // [(2+hc)*hc, n_tokens]

    auto zs = [&](int64_t off, int64_t n) { return ggml_view_2d(ctx0, z, n, n_tokens, z->nb[1], off * sizeof(float)); };
    auto bs = [&](int64_t off, int64_t n) { return ggml_view_1d(ctx0, base, n, off * ggml_element_size(base)); };
    auto ss = [&](int64_t i) { return ggml_view_1d(ctx0, scale, 1, i * ggml_element_size(scale)); };

    ggml_tensor * pre  = ggml_scale_bias(ctx0, ggml_sigmoid(ctx0, ggml_add(ctx0, ggml_mul(ctx0, zs(0, hc), ss(0)), bs(0, hc))), 1.0f, hp.hc_eps);
    ggml_tensor * post = ggml_scale(ctx0, ggml_sigmoid(ctx0, ggml_add(ctx0, ggml_mul(ctx0, zs(hc, hc), ss(1)), bs(hc, hc))), 2.0f);

    // comb logits [hc (j), hc (i), n_tokens]: HF view(hc, hc) puts column j fastest
    ggml_tensor * zc = ggml_reshape_3d(ctx0, ggml_cont(ctx0, zs(2 * hc, hc * hc)), hc, hc, n_tokens);
    ggml_tensor * bc = ggml_reshape_2d(ctx0, ggml_cont(ctx0, bs(2 * hc, hc * hc)), hc, hc);
    ggml_tensor * C  = ggml_add(ctx0, ggml_mul(ctx0, zc, ss(2)), bc);
    C = ggml_scale_bias(ctx0, ggml_soft_max(ctx0, C), 1.0f, hp.hc_eps); // softmax over j (ne0)

    // sum over i (dim -2) = ne0 of the transposed matrix; the matrix alternates layout, an even number of transposes in total
    C = glm_mat_t(ctx0, C);
    C = glm_norm_ne0(ctx0, C, hp.hc_eps);          // column normalisation
    for (uint32_t it = 1; it < hp.hc_sinkhorn_iters; ++it) {
        C = glm_mat_t(ctx0, C);
        C = glm_norm_ne0(ctx0, C, hp.hc_eps);      // row normalisation
        C = glm_mat_t(ctx0, C);
        C = glm_norm_ne0(ctx0, C, hp.hc_eps);      // column normalisation
    }
    C = glm_mat_t(ctx0, C);

    // u[h, t] = sum_n pre[n, t] * X[h, n, t]
    ggml_tensor * Xs = ggml_cont(ctx0, ggml_permute(ctx0, X, 1, 0, 2, 3));          // [hc, n_embd, n_tokens]
    ggml_tensor * u  = ggml_mul_mat(ctx0, Xs, ggml_reshape_3d(ctx0, pre, hc, 1, n_tokens)); // [n_embd, 1, n_tokens]
    return { ggml_reshape_2d(ctx0, u, n_embd, n_tokens), post, pre, C };
}

ggml_tensor * build_glm_mhc_post(const glm_graph_ctx & g, ggml_tensor * X, ggml_tensor * a, ggml_tensor * post, ggml_tensor * C) {
    ggml_context * ctx0 = g.ctx0;
    const int64_t hc       = X->ne[1];
    const int64_t n_embd   = X->ne[0];
    const int64_t n_tokens = X->ne[2];
    GGML_ASSERT(a->ne[0] == n_embd && a->ne[1] == n_tokens && C->ne[0] == hc && C->ne[1] == hc);

    // sum_i C[i, j] X[:, i]: contract over i, which must be ne0 of both operands
    ggml_tensor * Xs  = ggml_cont(ctx0, ggml_permute(ctx0, X, 1, 0, 2, 3));        // [i, n_embd, n_tokens]
    ggml_tensor * mix = ggml_mul_mat(ctx0, Xs, glm_mat_t(ctx0, C));                // [n_embd, j, n_tokens]
    ggml_tensor * out = ggml_mul(ctx0, ggml_repeat(ctx0, ggml_reshape_3d(ctx0, a, n_embd, 1, n_tokens), X),
                                 ggml_reshape_3d(ctx0, post, 1, hc, n_tokens));
    return ggml_add(ctx0, out, mix);
}

bool glm_mhc_fused_enabled() {
    const char * v = getenv("LLAMA_GLM_MHC_FUSED");
    return v == nullptr || v[0] == '\0' || strcmp(v, "0") != 0;
}

// Fused form: z = fn @ X_flat stays a regular mul_mat (a GEMM for prefill, a mat-vec for decode), everything else (the RMS
// normalisation, sigmoid / softmax / Sinkhorn on the hc x hc matrix and the collapse u) is ONE GGML_OP_MHC_PRE node that
// replaces ~230 small nodes. pre / post / C are exposed as ggml_cont views of the packed result: nodes only exist in a graph
// that uses them (tests); the model graph hands .packed to ggml_mhc_post.
glm_mhc_weights build_glm_mhc_pre_fused(const glm_graph_ctx & g, ggml_tensor * X, ggml_tensor * fn, ggml_tensor * base, ggml_tensor * scale, ggml_tensor * fn_split) {
    ggml_context * ctx0 = g.ctx0;
    const auto & hp = g.model.hparams;
    const int64_t hc       = hp.hc_mult;
    const int64_t n_embd   = X->ne[0];
    const int64_t n_tokens = X->ne[2];
    const int64_t M        = (2 + hc) * hc;
    GGML_ASSERT(X->ne[1] == hc && ggml_is_contiguous(X));
    GGML_ASSERT(fn->ne[0] == hc * n_embd && fn->ne[1] == M);
    GGML_ASSERT(hp.hc_sinkhorn_iters >= 1);

    ggml_tensor * z;
    if (fn_split && n_tokens == 1 && glm_mhc_splitk_enabled() && fn_split->ne[0] * fn_split->ne[2] == hc * n_embd && fn_split->ne[1] == M) {
        // split-K decode: [kc, M, n_split] chunk-major weights x X as [kc, 1, n_split] -> n_split partial z [M, 1, n_split], summed in MHC_PRE
        z = ggml_mul_mat(ctx0, fn_split, ggml_reshape_3d(ctx0, X, fn_split->ne[0], 1, fn_split->ne[2]));
    } else {
        z = ggml_mul_mat(ctx0, fn, ggml_reshape_2d(ctx0, X, hc * n_embd, n_tokens)); // [M, n_tokens], unnormalised x
    }
    ggml_tensor * w = ggml_mhc_pre(ctx0, X, z, base, scale, hp.f_norm_rms_eps, hp.hc_eps, (int) hp.hc_sinkhorn_iters);

    const size_t fs  = sizeof(float);
    const size_t off = (size_t) n_embd * n_tokens * fs;
    glm_mhc_weights r;
    r.u      = ggml_view_2d(ctx0, w, n_embd, n_tokens, n_embd * fs, 0);
    r.pre    = ggml_cont(ctx0, ggml_view_2d(ctx0, w, hc, n_tokens, M * fs, off));
    r.post   = ggml_cont(ctx0, ggml_view_2d(ctx0, w, hc, n_tokens, M * fs, off + hc * fs));
    r.C      = ggml_cont(ctx0, ggml_view_3d(ctx0, w, hc, hc, n_tokens, hc * fs, M * fs, off + 2 * hc * fs));
    r.packed = w;
    return r;
}

glm_mhc_weights build_glm_mhc_pre(const glm_graph_ctx & g, ggml_tensor * X, ggml_tensor * fn, ggml_tensor * base, ggml_tensor * scale, ggml_tensor * fn_split) {
    return glm_mhc_fused_enabled() ? build_glm_mhc_pre_fused(g, X, fn, base, scale, fn_split) : build_glm_mhc_pre_unrolled(g, X, fn, base, scale);
}

ggml_tensor * build_glm_mhc_post(const glm_graph_ctx & g, ggml_tensor * X, ggml_tensor * a, const glm_mhc_weights & w) {
    if (w.packed) {
        GGML_ASSERT(ggml_is_contiguous(X) && a->ne[0] == X->ne[0] && a->ne[1] == X->ne[2]);
        return ggml_mhc_post(g.ctx0, X, a, w.packed);
    }
    return build_glm_mhc_post(g, X, a, w.post, w.C);
}

ggml_tensor * build_glm_hc_head(const glm_graph_ctx & g, ggml_tensor * X) {
    ggml_context * ctx0 = g.ctx0;
    const int64_t hc = X->ne[1];
    ggml_tensor * Xs = ggml_cont(ctx0, ggml_permute(ctx0, X, 1, 0, 2, 3));         // [hc, n_embd, n_tokens]
    ggml_tensor * m  = ggml_scale(ctx0, ggml_sum_rows(ctx0, Xs), 1.0f / (float) hc);
    return ggml_reshape_2d(ctx0, m, X->ne[0], X->ne[2]);
}

// ---------------------------------------------------------------------------
// Full-model graph (spec 3a). One decoder layer, HF Glm5NextTextDecoderLayer:
//   X1 = mhc_post(X, attn(norm(mhc_pre(X).u)))   then   X2 = mhc_post(X1, ffn(norm(mhc_pre(X1).u)))
// ---------------------------------------------------------------------------

static ggml_tensor * glm_rms_norm(const glm_graph_ctx & g, ggml_tensor * u, ggml_tensor * w) {
    return ggml_mul(g.ctx0, ggml_rms_norm(g.ctx0, u, g.model.hparams.f_norm_rms_eps), w);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Split-ubatch prefill (tensor parallelism): the ubatch is built as two half-batches H1 = tokens [0, T1) and H2 = [T1, T), every
// layer-level op per half, so that the all-reduce of one half travels while the GPU computes the other. Per layer:
//     (wait ffn-reduce of layer L-1 for H1) attn(H1) publish ; (wait ... for H2) attn(H2) publish ;
//     wait attn H1 -> ffn(H1) publish ; wait attn H2 -> ffn(H2) publish
// so the sum of every reduction is needed one half-batch compute later than it was published. Dependencies: a half needs its OWN
// reduced output of the previous step; H2's attention also needs H1's KDA recurrent state (handed over as tensors: H1 does not write
// its state back, only H2 writes the final one) and H1's rows of the DSA cache at the same layer (the cache writes chain through the
// shared cache tensor: H2's reads are views of H2's write, which comes after H1's in the graph). The wait of a half is ordered after the
// other half's last op through an `anchor` source so a scheduler cannot hoist it in front of the compute it is meant to overlap.
// The split point depends on n_tokens only (tp_split_point), and the caller checks the preconditions: one sequence, no speculative rows,
// a cache plumbing that can write row ranges.
// ---------------------------------------------------------------------------------------------------------------------------------
static ggml_tensor * glm_token_view3(ggml_context * ctx0, ggml_tensor * x, int64_t t0, int64_t n) {
    return ggml_view_3d(ctx0, x, x->ne[0], x->ne[1], n, x->nb[1], x->nb[2], (size_t) t0 * x->nb[2]);
}

static ggml_tensor * glm_build_trunk_split(const glm_graph_ctx & g, ggml_tensor * X, int64_t T1, tp_graph_state * tp,
        const glm_kda_state_fn & kda_state, const glm_dsa_cache_fn & dsa_cache) {
    ggml_context * ctx0 = g.ctx0;
    const auto & model  = g.model;
    const auto & hp     = model.hparams;
    const int64_t T     = X->ne[2];
    GGML_ASSERT(T1 > 0 && T1 < T && tp && kda_state && dsa_cache);

    struct half {
        glm_graph_ctx    g;
        int64_t          t0, n;
        ggml_tensor *    X;
        glm_mhc_weights  w;
        ggml_tensor *    part = nullptr; // the pending reduction's partial / ticket
        ggml_tensor *    tick = nullptr;
        int              k_attn, k_ffn;
    };
    half h[2] = {
        { glm_graph_ctx{ model, ctx0, g.gf }, 0,  T1,     glm_token_view3(ctx0, X, 0, T1),  {}, nullptr, nullptr, TP_SITE_ATTN,    TP_SITE_FFN },
        { glm_graph_ctx{ model, ctx0, g.gf }, T1, T - T1, glm_token_view3(ctx0, X, T1, T - T1), {}, nullptr, nullptr, TP_SITE_ATTN_H2, TP_SITE_FFN_H2 },
    };
    h[0].g.cb = g.cb;
    h[1].g.cb = g.cb;

    // per-layer hand-over from H1's attention to H2's
    glm_kda_state  st_layer;
    ggml_tensor *  h1_conv = nullptr, * h1_ssm = nullptr;
    glm_dsa_cache  c_layer;
    ggml_tensor *  prev_ticket = nullptr; // the publishes form a chain: every rank issues them in the same order whatever a backend does with independent nodes

    auto attn = [&](int hi, int il) {
        half & x = h[hi];
        const auto & layer = model.layers[il];
        x.w = build_glm_mhc_pre(x.g, x.X, layer.hc_attn_fn, layer.hc_attn_base, layer.hc_attn_scale, layer.hc_attn_fn_split);
        ggml_tensor * ua = glm_rms_norm(x.g, x.w.u, layer.attn_norm);
        ggml_tensor * a;
        if (hp.dsa_layer_arr[il]) {
            if (hi == 0) {
                c_layer = glm_dsa_cache{};
                dsa_cache(il, c_layer);
                GGML_ASSERT(c_layer.store_ckv_at && c_layer.store_pack_at);
            }
            // x.t0 + x.n <= T for both halves: T1 < T is asserted at the top of the function and the halves are [0, T1) and [T1, T)
            glm_dsa_cache c = c_layer;
            c.qpos          = ggml_view_1d(ctx0, c_layer.qpos, x.n, (size_t) x.t0 * c_layer.qpos->nb[0]);
            c.store_ckv     = [&c_layer, t0 = x.t0](ggml_tensor * cur) { return c_layer.store_ckv_at(cur, t0); };
            c.store_pack    = [&c_layer, t0 = x.t0](ggml_tensor * cur) { return c_layer.store_pack_at(cur, t0); };
            a = build_glm_dsa_layer(x.g, il, ua, nullptr, 0, &c);
        } else {
            glm_kda_state st;
            if (hi == 0) {
                st_layer = glm_kda_state{};
                kda_state(il, st_layer);
                // precondition, not input validation: tp_split_ok (set in build_glm_model_graph from n_seqs == 1 && spec_row0 < 0) gates this whole
                // path, so the assertion only fires if that gate and the state callback disagree
                GGML_ASSERT(st_layer.n_seqs == 1 && st_layer.spec_row0 < 0);
                st = st_layer;
                st.conv_states_all = nullptr; // H1 does not write its state back: H2 writes the final one
                st.ssm_states_all  = nullptr;
                st.want_state_out  = true;
            } else {
                st = st_layer;
                st.conv_state_in = h1_conv;
                st.ssm_state_in  = h1_ssm;
            }
            a = build_glm_kda_layer(x.g, il, ua, &st);
            if (hi == 0) {
                GGML_ASSERT(st.conv_state_out && st.ssm_state_out);
                h1_conv = st.conv_state_out;
                h1_ssm  = ggml_reshape_2d(ctx0, st.ssm_state_out, hp.n_embd_s(), 1);
            }
        }
        x.part = a;
        x.tick = prev_ticket = tp_publish(ctx0, a, prev_ticket, tp, il, x.k_attn);
    };
    auto ffn = [&](int hi, int il) {
        half & x = h[hi];
        const auto & layer = model.layers[il];
        x.w = build_glm_mhc_pre(x.g, x.X, layer.hc_ffn_fn, layer.hc_ffn_base, layer.hc_ffn_scale, layer.hc_ffn_fn_split);
        ggml_tensor * uf = glm_rms_norm(x.g, x.w.u, layer.ffn_norm);
        ggml_tensor * f  = il < (int) hp.n_layer_dense_lead ? build_glm_dense_mlp(x.g, il, uf) : build_glm_moe(x.g, il, uf);
        x.part = f;
        x.tick = prev_ticket = tp_publish(ctx0, f, prev_ticket, tp, il, x.k_ffn);
    };
    // the half's pending reduction (attention when `is_ffn` is false): wait, then the mHC expand
    auto finish = [&](int hi, int il, bool is_ffn, ggml_tensor * anchor) {
        half & x = h[hi];
        ggml_tensor * full = tp_wait(ctx0, x.part, x.tick, anchor, tp, il, is_ffn ? x.k_ffn : x.k_attn);
        x.X = build_glm_mhc_post(x.g, x.X, full, x.w);
    };

    const int n_main = (int) hp.n_layer();
    for (int il = 0; il < n_main; ++il) {
        if (il > 0) {
            finish(0, il - 1, true, h[1].part);
        }
        attn(0, il);
        if (il > 0) {
            finish(1, il - 1, true, h[0].part);
        }
        attn(1, il);
        finish(0, il, false, h[1].part);
        ffn(0, il);
        finish(1, il, false, h[0].part);
        ffn(1, il);
    }
    finish(0, n_main - 1, true, h[1].part);
    // the anchor is the OTHER half's last op: H1 has just finished (h[0].X is its post-ffn hidden, the newest node of H1), so H2's
    // final wait cannot be hoisted in front of any of H1's compute. (Inside the loop the anchor is the other half's partial, which
    // was its newest op at that point.)
    finish(1, n_main - 1, true, h[0].X);
    return ggml_concat(ctx0, h[0].X, h[1].X, 2);
}

ggml_tensor * build_glm_model_graph(const glm_graph_ctx & g, ggml_tensor * inp_embd, ggml_tensor * inp_out_ids,
        const glm_kda_state_fn & kda_state, glm_model_debug * dbg, const glm_dsa_cache_fn & dsa_cache) {

    ggml_context * ctx0 = g.ctx0;
    const auto & model = g.model;
    const auto & hp    = model.hparams;
    if (!model.output || !model.output_norm) {
        throw std::runtime_error("glm-dsa graph: output / output_norm tensors are missing");
    }
    const int64_t n_embd   = inp_embd->ne[0];
    const int64_t n_tokens = inp_embd->ne[1];
    const int64_t hc       = hp.hc_mult;
    tp_graph_state * tp    = glm_tp(g);
    // fails here, with a clear message, instead of inside the first DSA layer (the cached form is checked per layer: n_tokens x n_kv)
    if (!dsa_cache) {
        glm_dsa_check_window(n_tokens, n_tokens, false);
    }

    // embedding -> hc_mult identical streams [n_embd, hc, n_tokens]
    ggml_tensor * X = ggml_repeat(ctx0, ggml_reshape_3d(ctx0, inp_embd, n_embd, 1, n_tokens),
                                  ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, hc, n_tokens));

    // the NextN (MTP) layer(s) at the end of block_count are not part of the trunk; the MTP head runs them (build_glm_mtp_head)
    const uint32_t n_main = hp.n_layer();
    // split-ubatch prefill: from the negotiated flag and n_tokens only (every rank decides identically)
    int64_t T1 = 0;
    if (tp && tp->split_ubatch && g.tp_split_ok && kda_state && dsa_cache && n_main > 0) {
        T1 = tp_split_point(n_tokens);
    }
    if (T1 > 0) {
        X = glm_build_trunk_split(g, X, T1, tp, kda_state, dsa_cache);
    }
    // T1 > 0: glm_build_trunk_split built every one of the n_main layers above (it loops 0..n_main-1), so the plain trunk loop is skipped.
    // The per-layer hidden-state hash check (LLAMA_TP_CHECK) and the device-boundary copy of that loop are not needed on this path: the split is
    // never built while the hash check is on (llama-context.cpp: split_ubatch = tp_split_ubatch && check_every == 0), and a layer split over RPC
    // does not run together with tensor parallelism.
    for (uint32_t il = 0; il < (T1 > 0 ? 0 : n_main); ++il) {
        const auto & layer = model.layers[il];

        // Device boundary (layer split, e.g. over RPC): the stream X is consumed by the fused mHC pre both as X and as its flat
        // reshape (the z mat-vec), and the scheduler sends each of those views to the next device separately: the same
        // n_embd * hc * 4 B twice per boundary per token. One copy pinned to this layer's device (the "norm" name is the context's
        // existing pin hook, see llama_context::graph_get_cb) makes X cross once and the views form on the far side.
        if (g.cb && il > 0 && model.dev_layer(il) != model.dev_layer(il - 1)) {
            X = ggml_cont(ctx0, X);
            (*g.cb)(X, "norm", il);
        }

        // attention half
        glm_mhc_weights wa = build_glm_mhc_pre(g, X, layer.hc_attn_fn, layer.hc_attn_base, layer.hc_attn_scale, layer.hc_attn_fn_split);
        ggml_tensor * ua = glm_rms_norm(g, wa.u, layer.attn_norm);
        ggml_tensor * a;
        if (hp.dsa_layer_arr[il]) {
            if (dsa_cache) {
                glm_dsa_cache c;
                dsa_cache(il, c);
                a = build_glm_dsa_layer(g, il, ua, nullptr, 0, &c);
            } else {
                a = build_glm_dsa_layer(g, il, ua);   // uncached: sees only this call's tokens
            }
        } else {
            glm_kda_state st;
            if (kda_state) {
                kda_state(il, st);
            }
            a = build_glm_kda_layer(g, il, ua, &st);
        }
        if (tp) {
            // o_proj is row-parallel over the rank's head slice: `a` is a partial sum. The mHC expand needs the full sum.
            a = tp_allreduce(ctx0, a, tp, (int) il, TP_SITE_ATTN);
        }
        X = build_glm_mhc_post(g, X, a, wa);

        // ffn half
        glm_mhc_weights wf = build_glm_mhc_pre(g, X, layer.hc_ffn_fn, layer.hc_ffn_base, layer.hc_ffn_scale, layer.hc_ffn_fn_split);
        ggml_tensor * uf = glm_rms_norm(g, wf.u, layer.ffn_norm);
        ggml_tensor * f  = il < hp.n_layer_dense_lead ? build_glm_dense_mlp(g, il, uf) : build_glm_moe(g, il, uf);
        if (tp) {
            // dense down / (routed experts + shared expert, already summed) are partial over the rank's FF slice
            f = tp_allreduce(ctx0, f, tp, (int) il, TP_SITE_FFN);
        }
        X = build_glm_mhc_post(g, X, f, wf);
        if (tp && tp->check_every > 0) {
            ggml_build_forward_expand(g.gf, tp_hash_check(ctx0, X, tp, TP_SITE_CHECK_HIDDEN, (int) il));
        }
    }

    // hc_head is a plain mean over the streams (no learned head weights in this checkpoint), then output_norm and lm_head
    ggml_tensor * cur = build_glm_hc_head(g, X);
    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }
    if (dbg) {
        dbg->hidden_pre_norm = cur;
    }
    cur = glm_rms_norm(g, cur, model.output_norm);
    if (dbg) {
        dbg->hidden = cur;
    }
    ggml_tensor * logits = ggml_mul_mat(ctx0, model.output, cur); // TP: this rank's vocab slice [n_vocab_local, n_out]
    if (tp) {
        logits = tp_allgather_logits(ctx0, logits, (int64_t) model.vocab.n_tokens(), tp);
    }
    return logits;
}

// ---------------------------------------------------------------------------
// MTP head (NextN layer of an MTP-only GGUF, convert_hf_to_gguf.py --mtp-only), DeepSeek-V3 formulation as in DwarfStar's GLM-5.3 MTP:
//   x   = eh_proj(concat(enorm(embed(t_{i+1})), hnorm(h_i)))       h_i = the main model's hc_head mean (pre output_norm) at position i
//   x  += dsa_attn(attn_norm(x))                                    the layer's own DSA cache, one row per MTP position
//   x  += moe(ffn_norm(x))
//   logits = output(shared_head_norm(x))                            predicts t_{i+2}; x is also returned (t_embd_raw) for chaining
// No hyper-connections: the NextN layer ships no hc_* tensors (a plain pre-norm residual block).
// ---------------------------------------------------------------------------
ggml_tensor * build_glm_mtp_head(const glm_graph_ctx & g, int il, ggml_tensor * tok_embd, ggml_tensor * h, ggml_tensor * inp_out_ids,
        const glm_dsa_cache * cache, ggml_tensor ** hidden_out) {
    ggml_context * ctx0 = g.ctx0;
    const auto & model = g.model;
    const auto & layer = model.layers[il];
    if (!layer.nextn.eh_proj || !layer.nextn.enorm || !layer.nextn.hnorm || !layer.nextn.shared_head_norm || !layer.ffn_gate_inp) {
        throw std::runtime_error("glm-dsa MTP head: layer " + std::to_string(il) + " has no NextN tensors");
    }
    ggml_tensor * e = glm_rms_norm(g, tok_embd, layer.nextn.enorm);
    ggml_tensor * hn = glm_rms_norm(g, h, layer.nextn.hnorm);
    ggml_tensor * x = ggml_mul_mat(ctx0, layer.nextn.eh_proj, ggml_concat(ctx0, e, hn, 0)); // [n_embd, n_tokens]

    ggml_tensor * a = build_glm_dsa_layer(g, il, glm_rms_norm(g, x, layer.attn_norm), nullptr, 0, cache);
    x = ggml_add(ctx0, x, a);
    ggml_tensor * f = build_glm_moe(g, il, glm_rms_norm(g, x, layer.ffn_norm));
    x = ggml_add(ctx0, x, f);

    if (inp_out_ids) {
        x = ggml_get_rows(ctx0, x, inp_out_ids);
    }
    if (hidden_out) {
        *hidden_out = x;
    }
    return ggml_mul_mat(ctx0, model.output, glm_rms_norm(g, x, layer.nextn.shared_head_norm));
}

// graph of an MTP-only model: tokens t_{i+1} at MTP positions i (relative to the draft window), h_i from llama_set_input_hidden
static void build_glm_dsa_mtp(llama_model_glm_dsa::graph_newt & b, const llama_model & model) {
    ggml_context * ctx0 = b.ctx0;
    const auto & hparams = model.hparams;
    const int il = (int) hparams.n_layer(); // the first NextN layer (one MTP step = one layer)
    if (hparams.n_layer_nextn != 1) {
        throw std::runtime_error("glm-dsa MTP head: " + std::to_string(hparams.n_layer_nextn) + " NextN layers (only 1 supported)");
    }

    ggml_tensor * inpL = b.build_inp_embd(model.tok_embd);

    auto inp_h = std::make_unique<llm_graph_input_hidden>(b.cross);
    inp_h->hidden = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd, b.n_tokens);
    ggml_set_input(inp_h->hidden);
    ggml_set_name(inp_h->hidden, "mtp_hidden_inp");
    ggml_tensor * h = inp_h->hidden;
    b.res->add_input(std::move(inp_h));

    auto * inp_attn = b.build_attn_inp_kv();
    ggml_build_forward_expand(b.gf, inp_attn->self_attn_mask.raw); // allocated, unused (visibility comes from the indexer)
    ggml_tensor * qpos = ggml_cast(ctx0, b.build_inp_pos(), GGML_TYPE_F32);
    ggml_tensor * inp_out_ids = b.build_inp_out_ids();

    const auto * attn = inp_attn->mctx;
    const int64_t n_kv = attn->get_n_kv();
    glm_dsa_cache c;
    c.n_kv = n_kv;
    c.qpos = qpos;
    c.pool_keys = glm_dsa_pool_cache_enabled();
    c.store_ckv = [&b, ctx0, attn, inp_attn, il, n_kv](ggml_tensor * cur) {
        ggml_tensor * w = attn->cpy_k(ctx0, ggml_reshape_3d(ctx0, cur, cur->ne[0], 1, cur->ne[1]), inp_attn->get_k_idxs(), il);
        ggml_build_forward_expand(b.gf, w);
        return ggml_view_2d(ctx0, w, cur->ne[0], n_kv, w->nb[1], 0);
    };
    c.store_pack = [&b, ctx0, attn, inp_attn, il, n_kv](ggml_tensor * cur) {
        ggml_tensor * w = attn->cpy_v(ctx0, ggml_reshape_3d(ctx0, cur, cur->ne[0], 1, cur->ne[1]), inp_attn->get_v_idxs(), il);
        ggml_build_forward_expand(b.gf, w);
        return ggml_view_2d(ctx0, w, cur->ne[0], n_kv, w->nb[1], 0);
    };

    const std::function<void(ggml_tensor *, const char *, int)> name_cb = [&b](ggml_tensor * t, const char * name, int i) { b.cb(t, name, i); };
    glm_graph_ctx g{ model, ctx0, b.gf };
    g.cb = &name_cb;
    g.lora_mm_id = [&b](ggml_tensor * w, ggml_tensor * x, ggml_tensor * ids) { return b.build_lora_mm_id(w, x, ids); };
    ggml_tensor * hidden = nullptr;
    ggml_tensor * logits = build_glm_mtp_head(g, il, inpL, h, inp_out_ids, &c, &hidden);
    b.cb(hidden, "result_embd_raw", -1);
    b.res->t_embd_raw = hidden;
    b.cb(logits, "result_output", -1);
    b.res->t_logits = logits;
    ggml_build_forward_expand(b.gf, logits);
}

llama_model_glm_dsa::graph_newt::graph_newt(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params) {
    if (model.hparams.nextn_only) {
        build_glm_dsa_mtp(*this, model);
        return;
    }
    tp_graph_state * tp = model.tp_state && model.tp_state->active() ? model.tp_state.get() : nullptr;
    ggml_tensor * inpL;
    if (tp) {
        // rank 0 does the embedding lookup (workers hold a one-row stub and have no token input at all); the block is broadcast
        inpL = tp->rank == 0 ? build_inp_embd(model.tok_embd) : nullptr;
        inpL = tp_embed_broadcast(ctx0, inpL, hparams.n_embd, ubatch.n_tokens, tp);
        ggml_build_forward_expand(gf, inpL);
    } else {
        inpL = build_inp_embd(model.tok_embd);
    }
    cb(inpL, "model.embed_tokens", -1);

    // Hybrid memory: the recurrent module holds the KDA conv + 128x128 delta state per KDA layer, the attention cache holds the DSA
    // layers' latent ckv and indexer pack per position (layout in the DSA comment block above). A ubatch continues the sequence:
    // its tokens sit at positions pos[0]..; cell index == position (decode() verifies it before every batch).
    auto * inp = build_inp_mem_hybrid();
    llm_graph_input_rs      * inp_rs   = inp->get_recr();
    llm_graph_input_attn_kv * inp_attn = inp->get_attn();
    // the standard attention input also builds a [n_kv, n_tokens] KQ mask that set_input() fills; glm-dsa does not use it (visibility
    // comes from the indexer), so keep it in the graph as a leaf so that it is allocated
    ggml_build_forward_expand(gf, inp_attn->self_attn_mask.raw);
    ggml_tensor * inp_pos = build_inp_pos();
    ggml_tensor * qpos    = ggml_cast(ctx0, inp_pos, GGML_TYPE_F32);
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const int64_t n_seqs = ubatch.n_seqs;
    GGML_ASSERT(n_seqs != 0 && ubatch.equal_seqs() && ubatch.n_tokens == ubatch.n_seq_tokens * n_seqs);

    const auto * mctx_cur = inp_rs->mctx;
    // the state tensors have get_size() cell rows + speculative snapshot rows; a rolled-back cell gathers its state
    // from a snapshot row through s_copy (llama_memory_recurrent::seq_rm), so the gather sees all rows
    const int64_t  spec_row0 = mctx_cur->spec_rows_active(ubatch)
        ? mctx_cur->get_spec_row_base_for_cell(mctx_cur->get_head())
        : -1;
    const glm_kda_state_fn kda_state = [&](int il, glm_kda_state & st) {
        st.conv_states_all = mctx_cur->get_r_l(il);
        st.conv_state_in   = build_rs(inp_rs, st.conv_states_all, hparams.n_embd_r(), n_seqs);
        st.ssm_states_all  = mctx_cur->get_s_l(il);
        st.ssm_state_in    = build_rs(inp_rs, st.ssm_states_all, hparams.n_embd_s(), n_seqs);
        st.kv_head         = mctx_cur->get_head();
        st.n_seqs          = n_seqs;
        st.spec_row0       = spec_row0;
    };

    const auto * attn = inp_attn->mctx;
    const int64_t n_kv = attn->get_n_kv();
    const glm_dsa_cache_fn dsa_cache = [&](int il, glm_dsa_cache & c) {
        c.n_kv = n_kv;
        c.qpos = qpos;
        c.pool_keys = glm_dsa_pool_cache_enabled();
        // cpy_k / cpy_v are set_rows into the layer's K / V cache tensors; the returned tensor is the whole cache after the write
        c.store_ckv = [this, attn, inp_attn, il, n_kv](ggml_tensor * cur) {
            ggml_tensor * w = attn->cpy_k(ctx0, ggml_reshape_3d(ctx0, cur, cur->ne[0], 1, cur->ne[1]), inp_attn->get_k_idxs(), il);
            ggml_build_forward_expand(gf, w);
            return ggml_view_2d(ctx0, w, cur->ne[0], n_kv, w->nb[1], 0);
        };
        c.store_pack = [this, attn, inp_attn, il, n_kv](ggml_tensor * cur) {
            ggml_tensor * w = attn->cpy_v(ctx0, ggml_reshape_3d(ctx0, cur, cur->ne[0], 1, cur->ne[1]), inp_attn->get_v_idxs(), il);
            ggml_build_forward_expand(gf, w);
            return ggml_view_2d(ctx0, w, cur->ne[0], n_kv, w->nb[1], 0);
        };
        // the same writes for a row range of the ubatch (split-ubatch prefill): the index tensors are views of the full ones
        auto rows = [](ggml_context * ctx, ggml_tensor * idxs, int64_t tok0, int64_t n) {
            GGML_ASSERT(ggml_n_dims(idxs) == 1 && tok0 + n <= idxs->ne[0]);
            return ggml_view_1d(ctx, idxs, n, (size_t) tok0 * idxs->nb[0]);
        };
        c.store_ckv_at = [this, attn, inp_attn, il, n_kv, rows](ggml_tensor * cur, int64_t tok0) {
            ggml_tensor * w = attn->cpy_k(ctx0, ggml_reshape_3d(ctx0, cur, cur->ne[0], 1, cur->ne[1]), rows(ctx0, inp_attn->get_k_idxs(), tok0, cur->ne[1]), il);
            ggml_build_forward_expand(gf, w);
            return ggml_view_2d(ctx0, w, cur->ne[0], n_kv, w->nb[1], 0);
        };
        c.store_pack_at = [this, attn, inp_attn, il, n_kv, rows](ggml_tensor * cur, int64_t tok0) {
            ggml_tensor * w = attn->cpy_v(ctx0, ggml_reshape_3d(ctx0, cur, cur->ne[0], 1, cur->ne[1]), rows(ctx0, inp_attn->get_v_idxs(), tok0, cur->ne[1]), il);
            ggml_build_forward_expand(gf, w);
            return ggml_view_2d(ctx0, w, cur->ne[0], n_kv, w->nb[1], 0);
        };
    };

    const std::function<void(ggml_tensor *, const char *, int)> name_cb = [this](ggml_tensor * t, const char * name, int il) { cb(t, name, il); };
    glm_graph_ctx g{ model, ctx0, gf };
    g.cb = &name_cb;
    g.lora_mm_id = [this](ggml_tensor * w, ggml_tensor * x, ggml_tensor * ids) { return build_lora_mm_id(w, x, ids); };
    g.tp_split_ok = n_seqs == 1 && spec_row0 < 0;
    glm_model_debug dbg;
    ggml_tensor * logits = build_glm_model_graph(g, inpL, inp_out_ids, kda_state, &dbg, dsa_cache);
    // pre-norm hidden of the output rows (hc_head mean of the streams): the MTP head's h input (llama_get_embeddings_raw_ith)
    // a dedicated copy: the hc_head / get_rows result is consumed by output_norm in the same graph and its buffer can be reused
    // by a later node, which scrambled the rows the MTP head reads back whenever the batch had more than one token
    ggml_tensor * hidden_raw = ggml_cont(ctx0, dbg.hidden_pre_norm);
    cb(hidden_raw, "result_embd_raw", -1);
    res->t_embd_raw = hidden_raw;
    ggml_build_forward_expand(gf, hidden_raw);
    cb(dbg.hidden, "result_norm", -1);
    res->t_embd = dbg.hidden;
    cb(logits, "result_output", -1);
    res->t_logits = logits;

    ggml_build_forward_expand(gf, logits);
}
