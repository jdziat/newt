#include "llama-model.h"
#include "llama-dynaexq-gguf.h"
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
#include <sys/mman.h>
#include <unistd.h>
#endif
#include "llama-ep.h"
#include "llama-tp-ops.h"
#include "llama-tp-cmd.h"

#include "llama-arch.h"
#include "llama-ext.h"
#include "llama-hparams.h"
#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-cparams.h"
#include "llama-model-loader.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-dsv4.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include "llama.h"
#include "models/models.h"

#include "ggml.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cassert>
#include <cfloat>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <functional>
#include <map>
#include <numeric>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <unordered_set>
#include <string>
#include <vector>

static llama_model * llama_model_mapping(llm_arch arch, const llama_model_params & params) {
    switch (arch) {
        case LLM_ARCH_CLIP:
            return new llama_model_clip(params);
        case LLM_ARCH_LLAMA:
            return new llama_model_llama(params);
        case LLM_ARCH_LLAMA4:
            return new llama_model_llama4(params);
        case LLM_ARCH_LLAMA_EMBED:
            return new llama_model_llama_embed(params);
        case LLM_ARCH_MAINCODER:
            return new llama_model_maincoder(params);
        case LLM_ARCH_MAION_CODER:
            return new llama_model_maion_coder(params);
        case LLM_ARCH_TALKIE:
            return new llama_model_talkie(params);
        case LLM_ARCH_DECI:
            return new llama_model_deci(params);
        case LLM_ARCH_BAICHUAN:
            return new llama_model_baichuan(params);
        case LLM_ARCH_FALCON:
            return new llama_model_falcon(params);
        case LLM_ARCH_GROK:
            return new llama_model_grok(params);
        case LLM_ARCH_STARCODER:
            return new llama_model_starcoder(params);
        case LLM_ARCH_REFACT:
            return new llama_model_refact(params);
        case LLM_ARCH_BERT:
            return new llama_model_bert(params);
        case LLM_ARCH_JINA_BERT_V2:
            return new llama_model_jina_bert_v2(params);
        case LLM_ARCH_JINA_BERT_V3:
            return new llama_model_jina_bert_v3(params);
        case LLM_ARCH_NOMIC_BERT:
            return new llama_model_nomic_bert(params);
        case LLM_ARCH_NOMIC_BERT_MOE:
            return new llama_model_nomic_bert_moe(params);
        case LLM_ARCH_MODERN_BERT:
            return new llama_model_modern_bert(params);
        case LLM_ARCH_NEO_BERT:
            return new llama_model_neo_bert(params);
        case LLM_ARCH_EUROBERT:
            return new llama_model_eurobert(params);
        case LLM_ARCH_BLOOM:
            return new llama_model_bloom(params);
        case LLM_ARCH_MPT:
            return new llama_model_mpt(params);
        case LLM_ARCH_STABLELM:
            return new llama_model_stablelm(params);
        case LLM_ARCH_MELLUM:
            return new llama_model_mellum(params);
        case LLM_ARCH_NANBEIGE:
            return new llama_model_nanbeige(params);
        case LLM_ARCH_QWEN:
            return new llama_model_qwen(params);
        case LLM_ARCH_QWEN2:
            return new llama_model_qwen2(params);
        case LLM_ARCH_DREAM:
            return new llama_model_dream(params);
        case LLM_ARCH_LLADA:
            return new llama_model_llada(params);
        case LLM_ARCH_LLADA_MOE:
            return new llama_model_llada_moe(params);
        case LLM_ARCH_RND1:
            return new llama_model_rnd1(params);
        case LLM_ARCH_QWEN2VL:
            return new llama_model_qwen2vl(params);
        case LLM_ARCH_QWEN2MOE:
            return new llama_model_qwen2moe(params);
        case LLM_ARCH_SENSENOVA_U1:
            return new llama_model_sensenova_u1(params);
        case LLM_ARCH_QWEN3:
            return new llama_model_qwen3(params);
        case LLM_ARCH_AION:
            return new llama_model_aion(params);
        case LLM_ARCH_FLINT:
            return new llama_model_flint(params);
        case LLM_ARCH_QWEN3MOE:
            return new llama_model_qwen3moe(params);
        case LLM_ARCH_QWEN3VL:
            return new llama_model_qwen3vl(params);
        case LLM_ARCH_QWEN3VLMOE:
            return new llama_model_qwen3vlmoe(params);
        case LLM_ARCH_QWEN3TTS:
            return new llama_model_qwen3tts(params);
        case LLM_ARCH_POCKETTTS:
            return new llama_model_pockettts(params);
        case LLM_ARCH_MOSHI:
            return new llama_model_moshi(params);
        case LLM_ARCH_ZONOS3:
            return new llama_model_zonos3(params);
        case LLM_ARCH_KOKORO:
            return new llama_model_kokoro(params);
        case LLM_ARCH_TINY_VOCA:
            return new llama_model_tiny_voca(params);
        case LLM_ARCH_PHI2:
            return new llama_model_phi2(params);
        case LLM_ARCH_PHI3:
            return new llama_model_phi3(params);
        case LLM_ARCH_PHIMOE:
            return new llama_model_phimoe(params);
        case LLM_ARCH_PLAMO:
            return new llama_model_plamo(params);
        case LLM_ARCH_PLAMO2:
            return new llama_model_plamo2(params);
        case LLM_ARCH_PLAMO3:
            return new llama_model_plamo3(params);
        case LLM_ARCH_GPT2:
            return new llama_model_gpt2(params);
        case LLM_ARCH_CODESHELL:
            return new llama_model_codeshell(params);
        case LLM_ARCH_ORION:
            return new llama_model_orion(params);
        case LLM_ARCH_INTERNLM2:
            return new llama_model_internlm2(params);
        case LLM_ARCH_MINICPM3:
            return new llama_model_minicpm3(params);
        case LLM_ARCH_GEMMA:
            return new llama_model_gemma(params);
        case LLM_ARCH_GEMMA2:
            return new llama_model_gemma2(params);
        case LLM_ARCH_GEMMA3:
            return new llama_model_gemma3(params);
        case LLM_ARCH_GEMMA3N:
            return new llama_model_gemma3n(params);
        case LLM_ARCH_GEMMA4:
            return new llama_model_gemma4(params);
        case LLM_ARCH_GEMMA4_ASSISTANT:
            return new llama_model_gemma4_assistant(params);
        case LLM_ARCH_GEMMA_EMBEDDING:
            return new llama_model_gemma_embedding(params);
        case LLM_ARCH_GEMMA_EMBEDDING2:
            return new llama_model_gemma_embedding2(params);
        case LLM_ARCH_STARCODER2:
            return new llama_model_starcoder2(params);
        case LLM_ARCH_MAMBA:
            return new llama_model_mamba(params);
        case LLM_ARCH_MAMBA2:
            return new llama_model_mamba2(params);
        case LLM_ARCH_MAPLE:
            return new llama_model_maple(params);
        case LLM_ARCH_JAMBA:
            return new llama_model_jamba(params);
        case LLM_ARCH_XVERSE:
            return new llama_model_xverse(params);
        case LLM_ARCH_COMMAND_R:
            return new llama_model_command_r(params);
        case LLM_ARCH_COHERE2:
            return new llama_model_cohere2(params);
        case LLM_ARCH_COHERE2MOE:
            return new llama_model_cohere2moe(params);
        case LLM_ARCH_DBRX:
            return new llama_model_dbrx(params);
        case LLM_ARCH_OLMO:
            return new llama_model_olmo(params);
        case LLM_ARCH_OLMO2:
            return new llama_model_olmo2(params);
        case LLM_ARCH_OLMOE:
            return new llama_model_olmoe(params);
        case LLM_ARCH_MUSE_GLIMMER:
            return new llama_model_muse_glimmer(params);
        case LLM_ARCH_MUSE_SPARK:
            return new llama_model_muse_spark(params);
        case LLM_ARCH_OPENELM:
            return new llama_model_openelm(params);
        case LLM_ARCH_GPTNEOX:
            return new llama_model_gptneox(params);
        case LLM_ARCH_ARCTIC:
            return new llama_model_arctic(params);
        case LLM_ARCH_DEEPSEEK:
            return new llama_model_deepseek(params);
        case LLM_ARCH_DEEPSEEK2:
            return new llama_model_deepseek2(params);
        case LLM_ARCH_DEEPSEEK2OCR:
            return new llama_model_deepseek2ocr(params);
        case LLM_ARCH_DEEPSEEK32:
            return new llama_model_deepseek32(params);
        case LLM_ARCH_DOTS3NOTE:
            return new llama_model_dots3note(params);
        case LLM_ARCH_DEEPSEEK4:
            return new llama_model_deepseek4(params);
        case LLM_ARCH_DEEPSEEK41:
            return new llama_model_deepseek41(params);
        case LLM_ARCH_XING4_0:
            return new llama_model_xing4_0(params);
        case LLM_ARCH_GLM_DSA:
            return new llama_model_glm_dsa(params);
        case LLM_ARCH_MISTRAL4:
            return new llama_model_mistral4(params);
        case LLM_ARCH_MISTRAL_LARGE4:
            return new llama_model_mistral_large4(params);
        case LLM_ARCH_NEMOCHONK:
            return new llama_model_nemochonk(params);
        case LLM_ARCH_CHATGLM:
            return new llama_model_chatglm(params);
        case LLM_ARCH_GLM4:
            return new llama_model_glm4(params);
        case LLM_ARCH_GLM4_MOE:
            return new llama_model_glm4_moe(params);
        case LLM_ARCH_BITNET:
            return new llama_model_bitnet(params);
        case LLM_ARCH_T5:
            return new llama_model_t5(params);
        case LLM_ARCH_T5ENCODER:
            return new llama_model_t5encoder(params);
        case LLM_ARCH_COHERE_ASR_V2:
            return new llama_model_cohere_asr_v2(params);
        case LLM_ARCH_JAIS:
            return new llama_model_jais(params);
        case LLM_ARCH_JAIS2:
            return new llama_model_jais2(params);
        case LLM_ARCH_NEMOTRON:
            return new llama_model_nemotron(params);
        case LLM_ARCH_NEMOTRON_H:
            return new llama_model_nemotron_h(params);
        case LLM_ARCH_NEMOTRON_H_MOE:
            return new llama_model_nemotron_h_moe(params);
        case LLM_ARCH_METIS16:
            return new llama_model_metis16(params);
        case LLM_ARCH_EXAONE:
            return new llama_model_exaone(params);
        case LLM_ARCH_EXAONE4:
            return new llama_model_exaone4(params);
        case LLM_ARCH_EXAONE_MOE:
            return new llama_model_exaone_moe(params);
        case LLM_ARCH_RWKV6:
            return new llama_model_rwkv6(params);
        case LLM_ARCH_RWKV6QWEN2:
            return new llama_model_rwkv6qwen2(params);
        case LLM_ARCH_RWKV7:
            return new llama_model_rwkv7(params);
        case LLM_ARCH_ARWKV7:
            return new llama_model_arwkv7(params);
        case LLM_ARCH_GRANITE:
            return new llama_model_granite(params);
        case LLM_ARCH_GRANITE_MOE:
            return new llama_model_granite_moe(params);
        case LLM_ARCH_GRANITE_SWITCH:
            return new llama_model_granite_switch(params);
        case LLM_ARCH_MINICPM:
            return new llama_model_minicpm(params);
        case LLM_ARCH_GRANITE_HYBRID:
            return new llama_model_granite_hybrid(params);
        case LLM_ARCH_GRANITE_SWA:
            return new llama_model_granite_swa(params);
        case LLM_ARCH_CHAMELEON:
            return new llama_model_chameleon(params);
        case LLM_ARCH_WAVTOKENIZER_DEC:
            return new llama_model_wavtokenizer_dec(params);
        case LLM_ARCH_PLM:
            return new llama_model_plm(params);
        case LLM_ARCH_BAILINGMOE:
            return new llama_model_bailingmoe(params);
        case LLM_ARCH_BAILINGMOE2:
            return new llama_model_bailingmoe2(params);
        case LLM_ARCH_BAILINGMOE3:
            return new llama_model_bailingmoe3(params);
        case LLM_ARCH_SEED_OSS:
            return new llama_model_seed_oss(params);
        case LLM_ARCH_DOTS1:
            return new llama_model_dots1(params);
        case LLM_ARCH_ARCEE:
            return new llama_model_arcee(params);
        case LLM_ARCH_AFMOE:
            return new llama_model_afmoe(params);
        case LLM_ARCH_MINICPM5_MOE:
            return new llama_model_minicpm5_moe(params);
        case LLM_ARCH_LAGUNA:
            return new llama_model_laguna(params);
        case LLM_ARCH_RICURSIVE:
            return new llama_model_ricursive(params);
        case LLM_ARCH_ERNIE4_5:
            return new llama_model_ernie4_5(params);
        case LLM_ARCH_ERNIE4_5_MOE:
            return new llama_model_ernie4_5_moe(params);
        case LLM_ARCH_PADDLEOCR:
            return new llama_model_paddleocr(params);
        case LLM_ARCH_HUNYUAN_MOE:
            return new llama_model_hunyuan_moe(params);
        case LLM_ARCH_HUNYUAN_VL:
            return new llama_model_hunyuan_vl(params);
        case LLM_ARCH_HUNYUAN_DENSE:
            return new llama_model_hunyuan_dense(params);
        case LLM_ARCH_HY_V3:
            return new llama_model_hy_v3(params);
        case LLM_ARCH_HY_V4:
            return new llama_model_hy_v4(params);
        case LLM_ARCH_HY_V4_FLASH:
            return new llama_model_hy_v4_flash(params);
        case LLM_ARCH_SMOLLM3:
            return new llama_model_smollm3(params);
        case LLM_ARCH_OPENAI_MOE:
            return new llama_model_openai_moe(params);
        case LLM_ARCH_FALCON_H1:
            return new llama_model_falcon_h1(params);
        case LLM_ARCH_INKLING2:
            return new llama_model_inkling2(params);
        case LLM_ARCH_INKLING2_LOOP:
            return new llama_model_inkling2_loop(params);
        case LLM_ARCH_LFM2:
            return new llama_model_lfm2(params);
        case LLM_ARCH_LFM2MOE:
            return new llama_model_lfm2moe(params);
        case LLM_ARCH_LFM3:
            return new llama_model_lfm3(params);
        case LLM_ARCH_ZAYA1:
            return new llama_model_zaya1(params);
        case LLM_ARCH_ZAYA:
            return new llama_model_zaya(params);
        case LLM_ARCH_SMALLTHINKER:
            return new llama_model_smallthinker(params);
        case LLM_ARCH_GROVEMOE:
            return new llama_model_grovemoe(params);
        case LLM_ARCH_APERTUS:
            return new llama_model_apertus(params);
        case LLM_ARCH_MINIMAX_01:
            return new llama_model_minimax_01(params);
        case LLM_ARCH_MINIMAX_M2:
            return new llama_model_minimax_m2(params);
        case LLM_ARCH_MINIMAX_M3:
            return new llama_model_minimax_m3(params);
        case LLM_ARCH_HRM_TEXT:
            return new llama_model_hrm_text(params);
        case LLM_ARCH_BEAM:
            return new llama_model_beam(params);
        case LLM_ARCH_ERGO:
            return new llama_model_ergo(params);
        case LLM_ARCH_LIMITE:
            return new llama_model_limite(params);
        case LLM_ARCH_COGVLM:
            return new llama_model_cogvlm(params);
        case LLM_ARCH_PANGU_EMBED:
            return new llama_model_pangu_embed(params);
        case LLM_ARCH_QWEN3NEXT:
            return new llama_model_qwen3next(params);
        case LLM_ARCH_QWEN35:
            return new llama_model_qwen35(params);
        case LLM_ARCH_QWEN35MOE:
            return new llama_model_qwen35moe(params);
        case LLM_ARCH_CLEF:
            return new llama_model_clef(params);
        case LLM_ARCH_CLEF_OMNI:
            return new llama_model_clef_omni(params);
        case LLM_ARCH_CLEF2:
            return new llama_model_clef2(params);
        case LLM_ARCH_VLLM_DECISION2:
            return new llama_model_vllm_decision2(params);
        case LLM_ARCH_CLOVER_MOE:
            return new llama_model_clover_moe(params);
        case LLM_ARCH_QWEN4EXP:
            return new llama_model_qwen4exp(params);
        case LLM_ARCH_MISTRAL3:
            return new llama_model_mistral3(params);
        case LLM_ARCH_EAGLE3:
            return new llama_model_eagle3(params);
        case LLM_ARCH_DFLASH:
            return new llama_model_dflash(params);
        case LLM_ARCH_MIMO2:
            return new llama_model_mimo2(params);
        case LLM_ARCH_KIMI_LINEAR:
            return new llama_model_kimi_linear(params);
        case LLM_ARCH_KIMI_K3:
            return new llama_model_kimi_k3(params);
        case LLM_ARCH_KIMI_K31:
            return new llama_model_kimi_k31(params);
        case LLM_ARCH_RAON1_MINI:
            return new llama_model_raon1_mini(params);
        case LLM_ARCH_GLM5_NEXT:
            return new llama_model_glm5_next(params);
        case LLM_ARCH_STEP35:
            return new llama_model_step35(params);
        case LLM_ARCH_SPARK2_5:
            return new llama_model_spark2_5(params);
        case LLM_ARCH_K2_HORIZON:
            return new llama_model_k2_horizon(params);
        case LLM_ARCH_KOLIBRI1:
        case LLM_ARCH_BIENENELFE1:
            return new llama_model_bienenelfe1(params);
        case LLM_ARCH_DOMYN_EDGE:
            return new llama_model_domyn_edge(params);
        default:
            throw std::runtime_error(std::string("unsupported model architecture: '") + llm_arch_name(arch) + "'");
    }

}

llama_model * llama_model_create(llm_arch arch, const llama_model_params & params) {
    llama_model * model = llama_model_mapping(arch, params);

    if (model != nullptr) {
        model->arch = arch;
        if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR && !llm_arch_supports_sm_tensor(arch)) {
            throw std::runtime_error(std::string("LLAMA_SPLIT_MODE_TENSOR not implemented for architecture '") + llm_arch_name(arch) + "'");
        }
    }

    return model;
}

llama_model * llama_model_create(llama_model_loader & ml, const llama_model_params & params) {
    llm_arch arch = ml.get_arch();
    if (arch == LLM_ARCH_UNKNOWN) {
        throw std::runtime_error("unknown model architecture: '" + ml.get_arch_name() + "'");
    }

    return llama_model_create(arch, params);
}

struct ggml_backend_meta_split_state llama_meta_device_get_split_state(const struct ggml_tensor * tensor, void * userdata) {
    const llama_meta_device_get_split_state_userdata * ud = (const llama_meta_device_get_split_state_userdata *) userdata;
    const llama_hparams & hparams = ud->model->hparams;
    const std::string tensor_name = tensor->name;
    const bool is_dsv4 = ud->model->arch == LLM_ARCH_DEEPSEEK4 || ud->model->arch == LLM_ARCH_DEEPSEEK41 ||
        (ud->model->arch == LLM_ARCH_DFLASH && hparams.dsv4_hc_mult > 0);
    const bool is_glm5_next = ud->model->arch == LLM_ARCH_GLM5_NEXT;

    // a per-output-channel scale indexes the weight's ne[1], so it splits on ne[0] to match
    if (tensor_name.size() >= 6 && tensor_name.compare(tensor_name.size() - 6, 6, ".scale") == 0) {
        const std::string weight_name = tensor_name.substr(0, tensor_name.size() - 6) + ".weight";
        const ggml_tensor * w = ud->model->get_tensor(weight_name.c_str());
        if (w != nullptr) {
            ggml_backend_meta_split_state ws = llama_meta_device_get_split_state(w, userdata);
            if (ws.axis == GGML_BACKEND_SPLIT_AXIS_1 && tensor->ne[0] == w->ne[1]) {
                ws.axis = GGML_BACKEND_SPLIT_AXIS_0;
                return ws;
            }
        }
        return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
    }

    static const std::regex pattern_q_weight        ("blk\\.\\d*\\.attn_q.weight");
    static const std::regex pattern_kv_weight       ("blk\\.\\d*\\.attn_(k|v).weight");
    static const std::regex pattern_v_exps_weight   ("blk\\.\\d*\\.attn_v_exps.weight"); // K2 Horizon MoVA
    static const std::regex pattern_qkv_weight      ("blk\\.\\d*\\.attn_qkv.weight");
    static const std::regex pattern_qkv_gate_weight ("blk\\.\\d*\\.attn_qkv_gate.weight");
    static const std::regex pattern_q_bias          ("blk\\.\\d*\\.attn_q\\.bias");
    static const std::regex pattern_kv_bias         ("blk\\.\\d*\\.attn_(k|v)\\.bias");
    static const std::regex pattern_qkv_bias        ("blk\\.\\d*\\.attn_qkv.bias");
    static const std::regex pattern_qk_norm         ("blk\\.\\d*\\.attn_(q|k)_norm\\.weight");
    static const std::regex pattern_kv_cache        ("cache_(k|v)_l\\d*");
    static const std::regex pattern_idx_cache       ("cache_idx_(k|v)_l\\d*");
    static const std::regex pattern_dsv4_state      ("dsv4_(csa|hca|lid)_state_(kv|score)_l\\d*");
    static const std::regex pattern_attn_sinks      ("blk\\.\\d*\\.attn_sinks.weight");
    static const std::regex pattern_attn_gate_bias  ("blk\\.\\d*\\.attn_gate\\.bias");
    static const std::regex pattern_attn_out_weight ("blk\\.\\d*\\.attn_output.weight");
    static const std::regex pattern_attn_out_bias   ("blk\\.\\d*\\.attn_output.bias");
    static const std::regex pattern_attn_out_a_weight("blk\\.\\d*\\.attn_output_a\\.weight");
    static const std::regex pattern_attn_out_b_weight("blk\\.\\d*\\.attn_output_b\\.weight");
    static const std::regex pattern_attn_q_b_weight ("blk\\.\\d*\\.attn_q_b\\.weight");
    static const std::regex pattern_attn_kv_b_weight("blk\\.\\d*\\.attn_(k|v)_b\\.weight");
    static const std::regex pattern_attn_gate_weight("blk\\.\\d*\\.attn_gate.weight");

    static const std::regex pattern_ssm_dt          ("blk\\.\\d*\\.ssm_dt.bias");
    static const std::regex pattern_ssm_a           ("blk\\.\\d*\\.ssm_a");
    static const std::regex pattern_ssm_alpha       ("blk\\.\\d*\\.ssm_alpha.weight");
    static const std::regex pattern_ssm_beta        ("blk\\.\\d*\\.ssm_beta.weight");
    static const std::regex pattern_ssm_beta_alpha  ("blk\\.\\d*\\.ssm_ba.weight");
    static const std::regex pattern_ssm_beta_alpha_cat("blk\\.\\d*\\.ssm_beta_alpha.weight");
    static const std::regex pattern_r_cache         ("cache_r_l\\d*");
    static const std::regex pattern_ple_r_cache     ("cache_ple_r_l\\d*");
    static const std::regex pattern_s_cache         ("cache_s_l\\d*");
    static const std::regex pattern_spk_cache       ("cache_spk_l\\d*");
    static const std::regex pattern_spv_cache       ("cache_spv_l\\d*");
    static const std::regex pattern_spgb_cache      ("cache_spgb_l\\d*");
    static const std::regex pattern_ssm_conv1d      ("blk\\.\\d*\\.ssm_conv1d.weight");
    static const std::regex pattern_ssm_out_weight  ("blk\\.\\d*\\.ssm_out.weight");
    static const std::regex pattern_kda_conv1d      ("blk\\.\\d*\\.ssm_conv1d_(q|k|v)\\.weight");
    static const std::regex pattern_kda_gate_b      ("blk\\.\\d*\\.ssm_(f|g)_b\\.weight");

    static const std::regex pattern_ffn_up_weight     ("blk\\.\\d*\\.ffn_up(_exps)?.weight");
    static const std::regex pattern_ffn_up_bias       ("blk\\.\\d*\\.ffn_up(_exps)?.bias");
    static const std::regex pattern_ffn_gate_weight   ("blk\\.\\d*\\.ffn_gate(_exps)?.weight");
    static const std::regex pattern_ffn_gate_bias     ("blk\\.\\d*\\.ffn_gate(_exps)?.bias");
    static const std::regex pattern_ffn_gate_up_weight("blk\\.\\d*\\.ffn_gate_up(_exps)?.weight");
    static const std::regex pattern_ffn_down_weight   ("blk\\.\\d*\\.ffn_down(_exps)?.weight");
    static const std::regex pattern_ffn_down_bias         ("blk\\.\\d*\\.ffn_down.bias");
    static const std::regex pattern_ffn_down_exps_bias    ("blk\\.\\d*\\.ffn_down_exps.bias");
    static const std::regex pattern_ffn_up_shexp_weight   ("blk\\.\\d*\\.ffn_up_shexp.weight");
    static const std::regex pattern_ffn_gate_shexp_weight ("blk\\.\\d*\\.ffn_gate_shexp.weight");
    static const std::regex pattern_ffn_down_shexp_weight ("blk\\.\\d*\\.ffn_down_shexp.weight");

    static const std::regex pattern_output_weight("output\\.weight");
    static const std::regex pattern_output_bias  ("output\\.bias");

    struct tensor_config {
        ggml_backend_meta_split_axis axis;

        const ggml_tensor * tensor_axis_0;

        uint32_t il;
        size_t   rotation; // when assigning tensor slices, rotate how the rounding is done for more even allocation
    };

    auto get_tensor_config_impl = [&](
                const ggml_backend_meta_split_axis axis, const std::string & suffix = "", const std::string & suffix_fallback = "") -> tensor_config {
        // the layers in a tensor can be inhomogeneous, if the pattern is cleanly divided by the number of GPUs there can be aliasing effects,
        //     count only the same type of previous layers to avoid this
        auto get_il_eff = [&](const size_t il){
            size_t ret = 0;
            const bool il_is_recr = hparams.is_recr(il);
            const bool il_is_swa  = hparams.is_swa(il);
            for (size_t il_prev = 0; il_prev < il; il_prev++) {
                ret += hparams.is_recr(il_prev) == il_is_recr && hparams.is_swa(il_prev) == il_is_swa;
            }
            return ret;
        };

        // a Gemma 4 assistant (MTP) model shares the KV cache of the last target layer with own KV of each SWA type,
        //     but it cannot see the target's layer layout when its weights are split,
        //     so count the layers with own KV from the end for the target: the shared layers then always get rotation 0
        auto get_il_eff_kv = [&](const size_t il){
            if (ud->model->arch != LLM_ARCH_GEMMA4) {
                return get_il_eff(il);
            }
            size_t ret = 0;
            const bool il_is_swa = hparams.is_swa(il);
            for (size_t il_next = il + 1; il_next < hparams.n_layer(); il_next++) {
                ret += hparams.has_kv(il_next) && hparams.is_swa(il_next) == il_is_swa;
            }
            return ret;
        };

        uint32_t il;
        std::string prefix;
        size_t rotation;
        if (tensor_name.substr(0, 4) == "blk.") {
            const size_t length_prefix = tensor_name.find('.', 4);
            GGML_ASSERT(length_prefix != std::string::npos);
            prefix = tensor_name.substr(0, length_prefix + 1);
            il = std::stoull(tensor_name.substr(4, length_prefix));
            const bool is_attn = tensor_name.compare(prefix.size(), 5, "attn_") == 0;
            if (is_attn && ud->model->arch == LLM_ARCH_GEMMA4_ASSISTANT) {
                // the assistant reads the KV of the last target layer with own KV and the same SWA type, see get_il_eff_kv
                rotation = 0;
            } else {
                // attention heads must be on the same device as the KV of the source layer
                rotation = (is_attn ? get_il_eff_kv(hparams.kv_source(il)) : get_il_eff(il)) % ud->n_devices;
            }
        } else if (tensor_name.substr(0, 6) == "cache_") {
            const size_t layer_index_start = tensor_name.find("_l", 6);
            GGML_ASSERT(layer_index_start != std::string::npos);
            il = std::stoull(tensor_name.substr(layer_index_start + 2));
            prefix = "blk." + std::to_string(il) + ".";
            rotation = get_il_eff_kv(il) % ud->n_devices;
        } else {
            il = 0;
            rotation = hparams.n_layer() % ud->n_devices;
        }
        const ggml_tensor * tensor_axis_0 = suffix.empty() ? tensor : ud->model->get_tensor((prefix + suffix).c_str());
        if (tensor_axis_0 == nullptr) {
            GGML_ASSERT(!suffix_fallback.empty());
            tensor_axis_0 = ud->model->get_tensor((prefix + suffix_fallback).c_str());
        }
        GGML_ASSERT(tensor_axis_0 != nullptr);
        return {axis, tensor_axis_0, il, rotation};
    };

    auto get_tensor_config = [&]() -> tensor_config {
        if (ud->model->arch == LLM_ARCH_HRM_TEXT || ud->model->arch == LLM_ARCH_METIS16) {
            // aliased cache slots cannot satisfy the meta-split invariants, so replicate all tensors
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, tensor, 0, 0};
        }
        if (is_dsv4) {
            if (std::regex_match(tensor_name, pattern_kv_cache) ||
                    std::regex_match(tensor_name, pattern_dsv4_state)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            if (std::regex_match(tensor_name, pattern_attn_sinks)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output_a.weight");
            }
            if (std::regex_match(tensor_name, pattern_attn_q_b_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output_a.weight");
            }
            if (std::regex_match(tensor_name, pattern_attn_out_a_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_2);
            }
            if (std::regex_match(tensor_name, pattern_attn_out_b_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
            }
        }
        if (is_glm5_next) {
            // split the KDA and MLA heads, the MLA latent cache and the indexer stay mirrored
            if (std::regex_match(tensor_name, pattern_kv_cache)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            if (std::regex_match(tensor_name, pattern_attn_q_b_weight) || std::regex_match(tensor_name, pattern_kda_gate_b) ||
                    std::regex_match(tensor_name, pattern_ssm_beta)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight");
            }
            if (std::regex_match(tensor_name, pattern_attn_kv_b_weight) || std::regex_match(tensor_name, pattern_kda_conv1d)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_2, "attn_output.weight");
            }
            if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a) ||
                    std::regex_match(tensor_name, pattern_r_cache) || std::regex_match(tensor_name, pattern_s_cache) ||
                    std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache) ||
                    std::regex_match(tensor_name, pattern_spgb_cache)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight");
            }
        }
        if (is_dsv4 || is_glm5_next) {
            if (std::regex_match(tensor_name, pattern_ffn_up_shexp_weight) ||
                    std::regex_match(tensor_name, pattern_ffn_gate_shexp_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ffn_down_shexp.weight");
            }
            if (std::regex_match(tensor_name, pattern_ffn_down_shexp_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ffn_down_shexp.weight");
            }
        }

        // the qsa indexer has one key head and its projections are mirrored, so its cache cannot be split
        if (std::regex_match(tensor_name, pattern_idx_cache)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        // the PLE table is model-level and its conv is mirrored, so every device runs the whole conv and needs the whole history
        if (std::regex_match(tensor_name, pattern_ple_r_cache)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        // standard attention
        if (std::regex_match(tensor_name, pattern_q_weight) || std::regex_match(tensor_name, pattern_kv_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight", "ssm_out.weight");
        }
        // routed value experts {n_embd, n_embd_v_gqa, n_expert} produce V, so they split like attn_v
        if (std::regex_match(tensor_name, pattern_v_exps_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight");
        }
        if (std::regex_match(tensor_name, pattern_q_bias) || std::regex_match(tensor_name, pattern_kv_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight", "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_gate_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight", "ssm_out.weight");
        }
        if ( std::regex_match(tensor_name, pattern_qkv_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight", "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_qk_norm)) {
            return get_tensor_config_impl(tensor->ne[1] == 1 ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight");
        }
        if (std::regex_match(tensor_name, pattern_kv_cache) || std::regex_match(tensor_name, pattern_attn_sinks) ||
                std::regex_match(tensor_name, pattern_attn_gate_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight");
        }
        if (std::regex_match(tensor_name, pattern_attn_out_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
        }
        if (std::regex_match(tensor_name, pattern_attn_out_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        if (std::regex_match(tensor_name, pattern_attn_gate_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight", "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_alpha) || std::regex_match(tensor_name, pattern_ssm_beta) ||
                std::regex_match(tensor_name, pattern_ssm_beta_alpha) || std::regex_match(tensor_name, pattern_ssm_beta_alpha_cat)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_r_cache) || std::regex_match(tensor_name, pattern_s_cache) ||
                std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache) ||
                std::regex_match(tensor_name, pattern_spgb_cache)) {
            if (ud->model->arch == LLM_ARCH_LFM2 || ud->model->arch == LLM_ARCH_LFM2MOE || ud->model->arch == LLM_ARCH_LFM3) {
                // the LFM2 shortconv block runs fully mirrored, so its conv state must be mirrored too
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED, "");
            }
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_conv1d)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_out_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
        }

        // FFN
        if (std::regex_match(tensor_name, pattern_ffn_up_weight) || std::regex_match(tensor_name, pattern_ffn_gate_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_up_bias) || std::regex_match(tensor_name, pattern_ffn_gate_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_gate_up_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_down_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_down_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        if (std::regex_match(tensor_name, pattern_ffn_down_exps_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_PARTIAL, "ffn_down_exps.weight");
        }

        // output
        if (std::regex_match(tensor_name, pattern_output_weight)) {
            if (is_dsv4) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1);
        }
        if (std::regex_match(tensor_name, pattern_output_bias)) {
            const ggml_tensor * output_weight = ud->model->get_tensor("output.weight");
            GGML_ASSERT(output_weight != nullptr);
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
        }

        // everything else
        return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
    };

    // if a model has fused tensors they need to be separated into "segments", see the comments on ggml_backend_meta_split_state struct
    auto get_split_segments = [&](int axis, uint32_t il) -> std::vector<std::pair<int64_t, uint32_t>> {
        if (is_glm5_next && std::regex_match(tensor_name, pattern_r_cache)) {
            // the conv state holds the q, k and v windows one after the other
            const int64_t d_inner         = hparams.n_head(il) * hparams.n_embd_head_kda;
            const int64_t conv_state_size = (hparams.ssm_d_conv - 1) * d_inner;
            if (tensor->ne[axis] != 3*conv_state_size) {
                // replay: q, k and v histories [d_inner, window + pending], every column is a block of heads
                GGML_ASSERT(tensor->ne[axis] % (3*d_inner) == 0);
                return {{d_inner, uint32_t(tensor->ne[axis] / d_inner)}};
            }
            return {{conv_state_size, 3}};
        }
        if (is_glm5_next && (std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache) ||
                std::regex_match(tensor_name, pattern_spgb_cache))) {
            // replay pending inputs, per token: k [S_k, H], v [S_v, H], then the gates [S_v, H] and the betas (in element 0)
            const int64_t d_inner = hparams.n_head(il) * hparams.n_embd_head_kda;
            GGML_ASSERT(tensor->ne[axis] % d_inner == 0);
            return {{d_inner, uint32_t(tensor->ne[axis] / d_inner)}};
        }
        // TODO: deduplicate condition [TAG_SPLIT_QGATE_QWEN]
        // zonos3 has the qwen35 GDN layout, its attention layers have no fused qkv
        if (ud->model->arch == LLM_ARCH_QWEN3NEXT || ud->model->arch == LLM_ARCH_QWEN35 || ud->model->arch == LLM_ARCH_QWEN35MOE || ud->model->arch == LLM_ARCH_CLEF || ud->model->arch == LLM_ARCH_CLOVER_MOE ||
                ud->model->arch == LLM_ARCH_QWEN4EXP || ud->model->arch == LLM_ARCH_CLEF2 || ud->model->arch == LLM_ARCH_ZONOS3) {

            // fused full attention layers with Q gate tensors that need n_embd doubled:
            if (!hparams.is_recr(il) && (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_bias))) {
                const int64_t n_embd      = hparams.n_head(il) * hparams.n_embd_head_k(il) * 2;
                const int64_t n_embd_gqa  = hparams.n_embd_v_gqa(il);
                GGML_ASSERT(hparams.n_embd_k_gqa(il) == n_embd_gqa);
                GGML_ASSERT(tensor->ne[axis] == n_embd + 2*n_embd_gqa);
                return {{n_embd, 1}, {n_embd_gqa, 2}};
            }

            const int64_t head_k_dim = hparams.ssm_d_state;
            const int64_t head_v_dim = hparams.ssm_d_state;
            const int64_t n_k_heads  = hparams.ssm_n_group;
            const int64_t n_v_heads  = hparams.ssm_dt_rank;
            const int64_t key_dim    = head_k_dim * n_k_heads;
            const int64_t value_dim  = head_v_dim * n_v_heads;

            // both Qwen 3 Next and Qwen 3.5 support n_v_heads > n_k_heads but the broadcasting pattern is different:
            //   - Qwen 3 Next: [k0_v0, k0_v1, k1_v2, k1_v3] (this is the default split pattern)
            //   - Qwen 3.5:    [k0_v0, k1_v1, k0_v2, k1_v3] (needs segmenting of V on the scale of K to get the correct pattern)
            if (ud->model->arch == LLM_ARCH_QWEN3NEXT) {
                if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_ssm_conv1d)) {
                    GGML_ASSERT(tensor->ne[axis] == 2*key_dim + value_dim);
                    return {{key_dim, 2}, {value_dim, 1}};
                }
                if (std::regex_match(tensor_name, pattern_r_cache)) {
                    // the replay layouts need the Qwen 3.5 pattern, llama_context keeps Qwen 3 Next on snapshots
                    GGML_ASSERT(tensor->ne[axis] == (2*key_dim + value_dim) * (hparams.ssm_d_conv - 1));
                    return {{key_dim * (hparams.ssm_d_conv - 1), 2}, {value_dim * (hparams.ssm_d_conv - 1), 1}};
                }
            } else {
                const int64_t head_ratio = n_v_heads / n_k_heads;
                if (std::regex_match(tensor_name, pattern_qkv_gate_weight)) {
                    GGML_ASSERT(tensor->ne[axis] == 2*key_dim + 2*value_dim);
                    return {{key_dim, 2 + 2*head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_ssm_beta_alpha_cat)) {
                    GGML_ASSERT(tensor->ne[axis] == 2*n_v_heads);
                    return {{n_k_heads, 2*head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_ssm_conv1d)) {
                    GGML_ASSERT(tensor->ne[axis] == 2*key_dim + value_dim);
                    return {{key_dim, 2 + head_ratio}};
                }
                if ((hparams.is_recr(il) && std::regex_match(tensor_name, pattern_attn_gate_weight)) || std::regex_match(tensor_name, pattern_ssm_out_weight)) {
                    return {{key_dim, head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a) ||
                        std::regex_match(tensor_name, pattern_ssm_alpha) || std::regex_match(tensor_name, pattern_ssm_beta)) {
                    return {{n_k_heads, head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_r_cache)) {
                    const int64_t n_conv_ch = 2*key_dim + value_dim;
                    if (tensor->ne[axis] != n_conv_ch * (hparams.ssm_d_conv - 1)) {
                        // replay: [channels, window + pending] per cell, every column is a q, k, v block
                        GGML_ASSERT(tensor->ne[axis] % n_conv_ch == 0);
                        return {{key_dim, uint32_t((2 + head_ratio) * (tensor->ne[axis] / n_conv_ch))}};
                    }
                    return {{key_dim * (hparams.ssm_d_conv - 1), 2 + head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_s_cache)) {
                    return {{n_k_heads * head_v_dim * head_v_dim, head_ratio}};
                }
                // replay pending inputs, per token: k [S_k, H_k], v [S_v, H_v], then the gates and betas [H_v]
                if (std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache)) {
                    GGML_ASSERT(tensor->ne[axis] % key_dim == 0);
                    return {{key_dim, uint32_t(tensor->ne[axis] / key_dim)}};
                }
                if (std::regex_match(tensor_name, pattern_spgb_cache)) {
                    GGML_ASSERT(tensor->ne[axis] % n_k_heads == 0);
                    return {{n_k_heads, uint32_t(tensor->ne[axis] / n_k_heads)}};
                }
            }

            // the FFN is the same for Qwen 3 Next and Qwen 3.5:
            if (std::regex_match(tensor_name, pattern_ffn_gate_up_weight)) {
                const int64_t n_ff_exp = hparams.n_ff_exp(il);
                GGML_ASSERT(tensor->ne[axis] == 2*n_ff_exp);
                return {{n_ff_exp, 2}};
            }
            return {{tensor->ne[axis], 1}};
        }

        if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_bias)) {
            const int64_t n_embd_q = hparams.n_head(il) * hparams.n_embd_head_k(il);
            const int64_t n_embd_k = hparams.n_embd_k_gqa(il);
            const int64_t n_embd_v = hparams.n_embd_v_gqa(il);
            GGML_ASSERT(tensor->ne[axis] == n_embd_q + n_embd_k + n_embd_v);
            if (n_embd_k == n_embd_v) {
                return {{n_embd_q, 1}, {n_embd_k, 2}};
            }
            // uneven K/V head sizes (e.g. MiMo d_k=192 d_v=128): split K and V as separate
            // segments so each device gets whole heads of both
            return {{n_embd_q, 1}, {n_embd_k, 1}, {n_embd_v, 1}};
        }
        if (std::regex_match(tensor_name, pattern_ffn_up_weight) || std::regex_match(tensor_name, pattern_ffn_up_bias)) {
            const int64_t n_ff = hparams.n_ff(il);
            // some models such as Phi 3 have fused up + gate tensors named "up" tensors, which need to be segmented
            if (tensor->ne[axis] == 2*n_ff) {
                return {{n_ff, 2}};
            }
            return {{tensor->ne[axis], 1}};
        }
        if (std::regex_match(tensor_name, pattern_ffn_gate_up_weight)) {
            const int64_t n_ff_exp = hparams.n_ff_exp(il);
            GGML_ASSERT(tensor->ne[axis] == 2*n_ff_exp);
            return {{n_ff_exp, 2}};
        }
        return {{tensor->ne[axis], 1}};
    };

    auto get_split_granularity = [&](int64_t blck_size, uint32_t il, const std::vector<std::pair<int64_t, uint32_t>> & segments) -> std::vector<int64_t> {
        // for better performance it may make sense to round up blck_size to a higher power of 2 so that more efficient kernels can be used
        if (is_glm5_next && hparams.is_recr(il)) {
            // KDA, each device holds whole heads
            const int64_t head_dim        = hparams.n_embd_head_kda;
            const int64_t blck_size_perf  = std::lcm(blck_size, 128);
            const int64_t granularity_qkv = std::lcm(blck_size_perf, head_dim);
            if (std::regex_match(tensor_name, pattern_q_weight) || std::regex_match(tensor_name, pattern_kv_weight) ||
                    std::regex_match(tensor_name, pattern_kda_conv1d) || std::regex_match(tensor_name, pattern_kda_gate_b) ||
                    std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_attn_out_weight)) {
                return {granularity_qkv};
            }
            if (std::regex_match(tensor_name, pattern_ssm_a) || std::regex_match(tensor_name, pattern_ssm_beta)) {
                return {granularity_qkv / head_dim};
            }
            if (std::regex_match(tensor_name, pattern_r_cache)) {
                // replay: channels first, each segment is a single conv column
                const int64_t conv_state_size = (hparams.ssm_d_conv - 1) * hparams.n_head(il) * head_dim;
                const bool    replay          = tensor->ne[0] != 3*conv_state_size;
                return std::vector<int64_t>(segments.size(), granularity_qkv * (replay ? 1 : hparams.ssm_d_conv - 1));
            }
            if (std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache) ||
                    std::regex_match(tensor_name, pattern_spgb_cache)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv);
            }
            if (std::regex_match(tensor_name, pattern_s_cache)) {
                return {granularity_qkv * head_dim};
            }
        } else if (is_glm5_next) {
            // MLA, each device holds whole heads
            // an even number of heads per device, the HIP tile FA kernel for D=512 needs an even GQA ratio
            const int64_t granularity_head = std::lcm(std::lcm(hparams.n_embd_head_v_mla(), blck_size) / hparams.n_embd_head_v_mla(), int64_t(2));
            if (std::regex_match(tensor_name, pattern_attn_q_b_weight)) {
                return {granularity_head * hparams.n_embd_head_k_mla()};
            }
            if (std::regex_match(tensor_name, pattern_attn_kv_b_weight)) {
                return {granularity_head};
            }
            if (std::regex_match(tensor_name, pattern_attn_out_weight)) {
                return {granularity_head * hparams.n_embd_head_v_mla()};
            }
        } else if (hparams.is_recr(il)) {
            // linear attention
            const int64_t head_dim        = hparams.ssm_d_state;
            const int64_t blck_size_perf  = std::lcm(blck_size, 128);
            const int64_t granularity_qkv = std::lcm(blck_size_perf, head_dim);
            if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_attn_gate_weight) ||
                    std::regex_match(tensor_name, pattern_ssm_conv1d) || std::regex_match(tensor_name, pattern_ssm_out_weight) ||
                    std::regex_match(tensor_name, pattern_qkv_gate_weight)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv);
            }
            if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a) ||
                    std::regex_match(tensor_name, pattern_ssm_alpha) || std::regex_match(tensor_name, pattern_ssm_beta) ||
                    std::regex_match(tensor_name, pattern_ssm_beta_alpha_cat)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv / head_dim);
            }
            if (std::regex_match(tensor_name, pattern_ssm_beta_alpha)) {
                return std::vector<int64_t>(segments.size(), 2 * (granularity_qkv / head_dim));
            }
            if (std::regex_match(tensor_name, pattern_r_cache)) {
                // replay: [channels, window + pending], each segment is a single conv column
                const int64_t n_conv_ch = 2*hparams.ssm_n_group*hparams.ssm_d_state + hparams.ssm_d_inner;
                const bool    replay    = tensor->ne[0] != n_conv_ch * (hparams.ssm_d_conv - 1);
                return std::vector<int64_t>(segments.size(), granularity_qkv * (replay ? 1 : hparams.ssm_d_conv - 1));
            }
            if (std::regex_match(tensor_name, pattern_s_cache)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv * head_dim);
            }
            if (std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv);
            }
            if (std::regex_match(tensor_name, pattern_spgb_cache)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv / head_dim);
            }
        } else {
            // regular attention
            const uint32_t n_gqa    = hparams.n_gqa(il);
            const uint32_t n_embd_q = n_gqa * hparams.n_embd_head_k(il);

            // to handle head sizes like 80, only increase granularity while it doesn't cause underutilization
            int64_t blck_size_perf = blck_size;
            while (blck_size_perf < 128 && blck_size_perf*ud->n_devices < n_embd_q) {
                blck_size_perf *= 2;
            }

            const int64_t granularity_q    = std::lcm(n_embd_q, blck_size_perf);
            const int64_t granularity_head = granularity_q / hparams.n_embd_head_k(il); // for tensors with one value per head
            if (std::regex_match(tensor_name, pattern_attn_gate_bias)) {
                GGML_ASSERT(segments.size() == 1);
                return {granularity_head};
            }
            if (std::regex_match(tensor_name, pattern_attn_sinks)) {
                GGML_ASSERT(segments.size() == 1);
                if (is_dsv4) {
                    return {hparams.n_head(il) / hparams.dsv4_o_group_count};
                }
                return {granularity_head};
            }

            if (is_dsv4) {
                if (std::regex_match(tensor_name, pattern_attn_q_b_weight)) {
                    GGML_ASSERT(segments.size() == 1);
                    // the grouped output projection requires each device to hold whole groups of heads
                    const int64_t n_head_group = hparams.n_head(il) / hparams.dsv4_o_group_count;
                    return {n_head_group * hparams.n_embd_head_k(il)};
                }
                if (std::regex_match(tensor_name, pattern_attn_out_a_weight)) {
                    GGML_ASSERT(segments.size() == 1);
                    return {1};
                }
                if (std::regex_match(tensor_name, pattern_attn_out_b_weight)) {
                    GGML_ASSERT(segments.size() == 1);
                    // the boundaries must align with wo_a's per-group split, so quant blocks must not straddle groups
                    GGML_ASSERT(hparams.dsv4_o_lora_rank % blck_size == 0);
                    return {hparams.dsv4_o_lora_rank};
                }
            }
            if (std::regex_match(tensor_name, pattern_q_weight) || std::regex_match(tensor_name, pattern_q_bias)) {
                GGML_ASSERT(segments.size() == 1);
                // some models have Q gate tensors, for those cases the granularity needs to be doubled:
                // TODO: deduplicate condition [TAG_SPLIT_QGATE_QWEN]
                if (ud->model->arch == LLM_ARCH_QWEN3NEXT || ud->model->arch == LLM_ARCH_QWEN35 || ud->model->arch == LLM_ARCH_QWEN35MOE || ud->model->arch == LLM_ARCH_CLEF || ud->model->arch == LLM_ARCH_CLOVER_MOE ||
                        ud->model->arch == LLM_ARCH_QWEN4EXP || ud->model->arch == LLM_ARCH_CLEF2) {
                    return {std::lcm(2*n_embd_q, blck_size_perf)};
                }
                return {granularity_q};
            }
            if (std::regex_match(tensor_name, pattern_attn_out_weight)) {
                GGML_ASSERT(segments.size() == 1);
                return {granularity_head * hparams.n_embd_head_v(il)};
            }
            if (std::regex_match(tensor_name, pattern_attn_gate_weight)) {
                GGML_ASSERT(segments.size() == 1);
                if (tensor->ne[1] == hparams.n_head(il)) {
                    return {granularity_head};
                }
                return {granularity_q};
            }

            const int64_t granularity_kv = granularity_q / n_gqa;
            // the V head size can differ from the K head size (e.g. MiMo d_k=192 d_v=128):
            // align V tensors to whole V heads at the same head-index scale as Q and K so all
            // three stay in lockstep per device
            const int64_t granularity_v  = (granularity_kv / hparams.n_embd_head_k(il)) * hparams.n_embd_head_v(il);
            if (std::regex_match(tensor_name, pattern_kv_weight) ||
                std::regex_match(tensor_name, pattern_v_exps_weight) ||
                std::regex_match(tensor_name, pattern_kv_bias) ||
                std::regex_match(tensor_name, pattern_kv_cache)) {
                GGML_ASSERT(segments.size() == 1);
                const bool is_v = tensor_name.find("attn_v") != std::string::npos || tensor_name.find("cache_v") != std::string::npos;
                return {is_v ? granularity_v : granularity_kv};
            }
            if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_bias)) {
                // fused full attention layers need Q gate tensors handled like above:
                // TODO: deduplicate condition [TAG_SPLIT_QGATE_QWEN]
                if (ud->model->arch == LLM_ARCH_QWEN3NEXT || ud->model->arch == LLM_ARCH_QWEN35 || ud->model->arch == LLM_ARCH_QWEN35MOE || ud->model->arch == LLM_ARCH_CLEF || ud->model->arch == LLM_ARCH_CLOVER_MOE ||
                        ud->model->arch == LLM_ARCH_QWEN4EXP || ud->model->arch == LLM_ARCH_CLEF2) {
                    return {std::lcm(2*n_embd_q, blck_size_perf), granularity_kv};
                }
                if (segments.size() == 3) {
                    // uneven K/V head sizes: per-segment granularity, V aligned to whole V heads
                    return {granularity_q, granularity_kv, granularity_v};
                }
                GGML_ASSERT(segments.size() == 2);
                return {granularity_q, granularity_kv};
            }
        }

        // FFN
        if (std::regex_match(tensor_name, pattern_ffn_up_weight) || std::regex_match(tensor_name, pattern_ffn_up_bias) ||
                std::regex_match(tensor_name, pattern_ffn_gate_weight) || std::regex_match(tensor_name, pattern_ffn_gate_bias) ||
                std::regex_match(tensor_name, pattern_ffn_gate_up_weight) ||
                std::regex_match(tensor_name, pattern_ffn_down_weight) ||
                std::regex_match(tensor_name, pattern_ffn_up_shexp_weight) ||
                std::regex_match(tensor_name, pattern_ffn_gate_shexp_weight) ||
                std::regex_match(tensor_name, pattern_ffn_down_shexp_weight)) {
            const int64_t blck_size_perf = std::lcm(blck_size, 128);
            GGML_ASSERT(segments.size() == 1);
            return {blck_size_perf};
        }

        if (ud->model->arch == LLM_ARCH_STEP35 || ud->model->arch == LLM_ARCH_LAGUNA) {
            GGML_ASSERT(segments.size() == 1);
            if (std::regex_match(tensor_name, pattern_attn_gate_weight)) {
                return {hparams.n_head(il) / hparams.n_head_kv(il)};
            }
        }

        // everything else
        GGML_ASSERT(segments.size() == 1);
        return {1};
    };

    ggml_backend_meta_split_state split_state;
    memset(&split_state, 0, sizeof(split_state));
    tensor_config tc = get_tensor_config();
    split_state.axis = tc.axis;
    if (split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS) {
        const int64_t blck_size = ggml_blck_size(tc.tensor_axis_0->type);
        const float * tensor_split = ud->model->tensor_split();
        std::vector<float> tensor_split_scan;
        tensor_split_scan.reserve(ud->n_devices);
        for (size_t j = 0; j < ud->n_devices; j++) {
            tensor_split_scan.push_back(tensor_split == nullptr ? 0.0f : tensor_split[(j + tc.rotation) % ud->n_devices]);
            if (j > 0) {
                tensor_split_scan[j] += tensor_split_scan[j - 1];
            }
        }
        const std::vector<std::pair<int64_t, uint32_t>> segments = get_split_segments(split_state.axis, tc.il);
        const std::vector<int64_t> granularity = get_split_granularity(blck_size, tc.il, segments);
        for (size_t is = 0; is < segments.size(); is++) {
            const int64_t  ne_s = segments[is].first;
            const uint32_t nr_s = segments[is].second;
            const int64_t  g_s  = granularity[is];
            int64_t low = 0;
            size_t j = 0;
            for (; j < ud->n_devices - 1; j++) {
                int64_t high = tensor_split_scan.back() == 0.0f ?
                    ne_s * (j+1)/ud->n_devices : ne_s * tensor_split_scan[j]/tensor_split_scan.back();
                if (high % g_s != 0) {
                    high -= high % g_s;
                }
                split_state.ne[is*ud->n_devices + (j + tc.rotation) % ud->n_devices] = high - low;
                low = high;
            }
            split_state.ne[is*ud->n_devices + (j + tc.rotation) % ud->n_devices] = ne_s - low;
            split_state.nr[is] = nr_s;
        }
        split_state.n_segments = segments.size();
    } else {
        memset(split_state.ne, 0, sizeof(split_state.ne));
        split_state.nr[0] = 1;
        split_state.n_segments = 1;
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
            GGML_ASSERT(tc.tensor_axis_0 != tensor);
            const ggml_backend_meta_split_state source_split_state = llama_meta_device_get_split_state(tc.tensor_axis_0, userdata);
            GGML_ASSERT(source_split_state.axis >= 0 && source_split_state.axis < GGML_MAX_DIMS);
            for (size_t j = 0; j < ud->n_devices; j++) {
                for (size_t is = 0; is < source_split_state.n_segments; is++) {
                    split_state.ne[j] += source_split_state.ne[is*ud->n_devices + j] * source_split_state.nr[is];
                }
            }
        }
    }
    return split_state;
    GGML_UNUSED(userdata);
}

const char * llm_type_name(llm_type type) {
    switch (type) {
        case LLM_TYPE_14M:           return "14M";
        case LLM_TYPE_17M:           return "17M";
        case LLM_TYPE_22M:           return "22M";
        case LLM_TYPE_33M:           return "33M";
        case LLM_TYPE_47M:           return "47M";
        case LLM_TYPE_60M:           return "60M";
        case LLM_TYPE_70M:           return "70M";
        case LLM_TYPE_80M:           return "80M";
        case LLM_TYPE_109M:          return "109M";
        case LLM_TYPE_137M:          return "137M";
        case LLM_TYPE_140M:          return "140M";
        case LLM_TYPE_149M:          return "149M";
        case LLM_TYPE_160M:          return "160M";
        case LLM_TYPE_190M:          return "190M";
        case LLM_TYPE_220M:          return "220M";
        case LLM_TYPE_230M:          return "230M";
        case LLM_TYPE_250M:          return "250M";
        case LLM_TYPE_256M:          return "256M";
        case LLM_TYPE_270M:          return "270M";
        case LLM_TYPE_335M:          return "335M";
        case LLM_TYPE_350M:          return "350M";
        case LLM_TYPE_360M:          return "360M";
        case LLM_TYPE_395M:          return "395M";
        case LLM_TYPE_410M:          return "410M";
        case LLM_TYPE_450M:          return "450M";
        case LLM_TYPE_475M:          return "475M";
        case LLM_TYPE_558M:          return "558M";
        case LLM_TYPE_700M:          return "700M";
        case LLM_TYPE_770M:          return "770M";
        case LLM_TYPE_780M:          return "780M";
        case LLM_TYPE_950M:          return "950M";
        case LLM_TYPE_0_3B:          return "0.3B";
        case LLM_TYPE_0_5B:          return "0.5B";
        case LLM_TYPE_0_6B:          return "0.6B";
        case LLM_TYPE_0_8B:          return "0.8B";
        case LLM_TYPE_1B:            return "1B";
        case LLM_TYPE_1_2B:          return "1.2B";
        case LLM_TYPE_1_3B:          return "1.3B";
        case LLM_TYPE_1_4B:          return "1.4B";
        case LLM_TYPE_1_5B:          return "1.5B";
        case LLM_TYPE_1_6B:          return "1.6B";
        case LLM_TYPE_1_7B:          return "1.7B";
        case LLM_TYPE_1_8B:          return "1.8B";
        case LLM_TYPE_2B:            return "2B";
        case LLM_TYPE_2_6B:          return "2.6B";
        case LLM_TYPE_2_8B:          return "2.8B";
        case LLM_TYPE_2_9B:          return "2.9B";
        case LLM_TYPE_3B:            return "3B";
        case LLM_TYPE_4B:            return "4B";
        case LLM_TYPE_6B:            return "6B";
        case LLM_TYPE_6_9B:          return "6.9B";
        case LLM_TYPE_7B:            return "7B";
        case LLM_TYPE_8B:            return "8B";
        case LLM_TYPE_9B:            return "9B";
        case LLM_TYPE_10B:           return "10B";
        case LLM_TYPE_11B:           return "11B";
        case LLM_TYPE_12B:           return "12B";
        case LLM_TYPE_13B:           return "13B";
        case LLM_TYPE_14B:           return "14B";
        case LLM_TYPE_15B:           return "15B";
        case LLM_TYPE_16B:           return "16B";
        case LLM_TYPE_20B:           return "20B";
        case LLM_TYPE_26B:           return "26B";
        case LLM_TYPE_27B:           return "27B";
        case LLM_TYPE_30B:           return "30B";
        case LLM_TYPE_31B:           return "31B";
        case LLM_TYPE_32B:           return "32B";
        case LLM_TYPE_34B:           return "34B";
        case LLM_TYPE_35B:           return "35B";
        case LLM_TYPE_36B:           return "36B";
        case LLM_TYPE_40B:           return "40B";
        case LLM_TYPE_65B:           return "65B";
        case LLM_TYPE_70B:           return "70B";
        case LLM_TYPE_120B:          return "120B";
        case LLM_TYPE_142B:          return "142B";
        case LLM_TYPE_236B:          return "236B";
        case LLM_TYPE_290B:          return "290B";
        case LLM_TYPE_314B:          return "314B";
        case LLM_TYPE_405B:          return "405B";
        case LLM_TYPE_456B:          return "456B";
        case LLM_TYPE_671B:          return "671B";
        case LLM_TYPE_SMALL:         return "0.1B";
        case LLM_TYPE_MEDIUM:        return "0.4B";
        case LLM_TYPE_LARGE:         return "0.8B";
        case LLM_TYPE_XL:            return "1.5B";
        case LLM_TYPE_A1_7B:         return "A1.7B";
        case LLM_TYPE_A2_7B:         return "A2.7B";
        case LLM_TYPE_8x7B:          return "8x7B";
        case LLM_TYPE_8x22B:         return "8x22B";
        case LLM_TYPE_16x12B:        return "16x12B";
        case LLM_TYPE_16x3_8B:       return "16x3.8B";
        case LLM_TYPE_10B_128x3_66B: return "10B+128x3.66B";
        case LLM_TYPE_57B_A14B:      return "57B.A14B";
        case LLM_TYPE_816B_A42B:     return "816B.A42B";
        case LLM_TYPE_78B_A3_5B:     return "78B.A3.5B";
        case LLM_TYPE_17B_16E:       return "17Bx16E (Scout)";
        case LLM_TYPE_17B_128E:      return "17Bx128E (Maverick)";
        case LLM_TYPE_A13B:          return "A13B";
        case LLM_TYPE_1B_A400M:      return "1B.A400M";
        case LLM_TYPE_3B_A800M:      return "3B.A800M";
        case LLM_TYPE_7B_A1B:        return "7B.A1B";
        case LLM_TYPE_8B_A1B:        return "8B.A1B";
        case LLM_TYPE_7_9B_A1_3B:    return "7.9B.A1.3B";
        case LLM_TYPE_12B_A2_5B:     return "12B.A2.5B";
        case LLM_TYPE_16B_A1B:       return "16B.A1B";
        case LLM_TYPE_21B_A3B:       return "21B.A3B";
        case LLM_TYPE_24B_A2B:       return "24B.A2B";
        case LLM_TYPE_26B_A4B:       return "26B.A4B";
        case LLM_TYPE_29B_A4B:       return "29B.A4B";
        case LLM_TYPE_30B_A3B:       return "30B.A3B";
        case LLM_TYPE_31B_A3_5B:     return "31B.A3.5B";
        case LLM_TYPE_32B_A9B:       return "32B.A9B";
        case LLM_TYPE_35B_A3B:       return "35B.A3B";
        case LLM_TYPE_48B_A3B:       return "48B.A3B";
        case LLM_TYPE_75B_A9B:       return "75B.A9B";
        case LLM_TYPE_80B_A3B:       return "80B.A3B";
        case LLM_TYPE_A3B:           return "A3B";
        case LLM_TYPE_100B_A6B:      return "100B.A6B";
        case LLM_TYPE_102B_A12B:     return "102B.A12B";
        case LLM_TYPE_106B_A12B:     return "106B.A12B";
        case LLM_TYPE_118B_A8B:      return "118B.A8B";
        case LLM_TYPE_120B_A12B:     return "120B.A12B";
        case LLM_TYPE_122B_A10B:     return "122B.A10B";
        case LLM_TYPE_124B_A5_1B:    return "124B.A5.1B";
        case LLM_TYPE_196B_A11B:     return "196B.A11B";
        case LLM_TYPE_230B_A10B:     return "230B.A10B";
        case LLM_TYPE_428B_A23B:     return "428B.A23B";
        case LLM_TYPE_235B_A22B:     return "235B.A22B";
        case LLM_TYPE_288B_A19B:     return "288B.A19B";
        case LLM_TYPE_300B_A47B:     return "300B.A47B";
        case LLM_TYPE_310B_A15B:     return "310B.A15B";
        case LLM_TYPE_355B_A32B:     return "355B.A32B";
        case LLM_TYPE_397B_A17B:     return "397B.A17B";
        case LLM_TYPE_685B_A37B:     return "685B.A37B";
        case LLM_TYPE_744B_A40B:     return "744B.A40B";
        case LLM_TYPE_2_8T_A50B:     return "2.8T.A50B";
        case LLM_TYPE_320B_A18B:     return "320B.A18B";
        case LLM_TYPE_E2B:           return "E2B";
        case LLM_TYPE_E4B:           return "E4B";
        default:                     return "?B";
    }
}

static const char * llama_expert_gating_func_name(llama_expert_gating_func_type type) {
    switch (type) {
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX: return "softmax";
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID: return "sigmoid";
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS: return "sqrtsoftplus";
        default:                                    return "unknown";
    }
}

static const std::map<llama_rope_scaling_type, const char *> LLAMA_ROPE_SCALING_TYPES = {
    { LLAMA_ROPE_SCALING_TYPE_NONE,       "none"       },
    { LLAMA_ROPE_SCALING_TYPE_LINEAR,     "linear"     },
    { LLAMA_ROPE_SCALING_TYPE_YARN,       "yarn"       },
    { LLAMA_ROPE_SCALING_TYPE_LONGROPE,   "longrope"   },
};

std::string llama_rope_scaling_type_name(llama_rope_scaling_type rope_scaling_type) {
    return LLAMA_ROPE_SCALING_TYPES.at(rope_scaling_type);
}

static llama_rope_scaling_type llama_rope_scaling_type_from_string(const std::string & name) {
    for (const auto & kv : LLAMA_ROPE_SCALING_TYPES) {
        if (kv.second == name) {
            return (llama_rope_scaling_type) kv.first;
        }
    }

    return LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED;
}

static const std::map<llama_rope_section_order, const char *> LLAMA_ROPE_SECTION_ORDERS = {
    { LLAMA_ROPE_SECTION_ORDER_TYXZ, "tyxz" },
    { LLAMA_ROPE_SECTION_ORDER_ZYXT, "zyxt" },
};

std::string llama_rope_section_order_name(llama_rope_section_order rope_section_order) {
    return LLAMA_ROPE_SECTION_ORDERS.at(rope_section_order);
}

static llama_rope_section_order llama_rope_section_order_from_string(const std::string & name) {
    for (const auto & kv : LLAMA_ROPE_SECTION_ORDERS) {
        if (kv.second == name) {
            return kv.first;
        }
    }

    return LLAMA_ROPE_SECTION_ORDER_UNSPECIFIED;
}

// Maps GGUF activation names to the FFN op type used by the graph builders.
static const std::map<std::string, llm_ffn_op_type> LLM_FFN_OP_TYPES_FROM_STRING = {
    { "gelu",              LLM_FFN_GEGLU_ERF },
    { "gelu_python",       LLM_FFN_GEGLU_ERF },
    { "gelu_pytorch_tanh", LLM_FFN_GEGLU     },
    { "gelu_new",          LLM_FFN_GEGLU     },
    { "gelu_fast",         LLM_FFN_GEGLU     },
    { "gelu_accurate",     LLM_FFN_GEGLU     },
    { "gelu_python_tanh",  LLM_FFN_GEGLU     },
    { "geglu",             LLM_FFN_GEGLU     },
    { "silu",              LLM_FFN_SWIGLU    },
    { "swish",             LLM_FFN_SWIGLU    },
    { "swiglu",            LLM_FFN_SWIGLU    },
    { "relu",              LLM_FFN_RELU      },
    { "reglu",             LLM_FFN_REGLU     },
};

// transformers names, "gelu" is the exact (erf) variant
static const std::map<std::string, ggml_unary_op> LLM_CLS_ACT_TYPES_FROM_STRING = {
    { "gelu", GGML_UNARY_OP_GELU_ERF },
    { "silu", GGML_UNARY_OP_SILU     },
    { "tanh", GGML_UNARY_OP_TANH     },
};

llm_ffn_op_type llm_ffn_op_type_from_string(const std::string & name, llm_ffn_op_type fallback) {
    const auto it = LLM_FFN_OP_TYPES_FROM_STRING.find(name);
    if (it != LLM_FFN_OP_TYPES_FROM_STRING.end()) {
        return it->second;
    }
    return fallback;
}

// CPU: ACCEL -> GPU host -> CPU extra -> CPU
static buft_list_t make_cpu_buft_list(const std::vector<llama_device> & devices, bool use_extra_bufts, bool no_host) {
    buft_list_t buft_list;

    // add ACCEL buffer types
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
            auto * buft = ggml_backend_dev_buffer_type(dev);
            // skip
            if (buft != ggml_backend_cpu_buffer_type()) {
                buft_list.emplace_back(dev, buft);
            }
        }
    }

    // add a host buffer type
    // storing the tensors in a host buffer is useful when the processing of large batches
    // is offloaded to a GPU device, since it reduces the time spent on data transfers
    // generally, this will be done using the first device in the list
    // a better approach would be to handle this on a weight-by-weight basis using the offload_op
    // function of the device to determine if it would benefit from being stored in a host buffer
    if (!no_host) {
        for (const auto & dev : devices) {
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev.dev);
            if (buft) {
                buft_list.emplace_back(dev.dev, buft);
                break;
            }
        }
    }

    // add extra buffer types
    if (use_extra_bufts) {
        auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu_dev == nullptr) {
            throw std::runtime_error(format("%s: no CPU backend found", __func__));
        }

        auto * cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");
        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(cpu_dev);
            while (extra_bufts && *extra_bufts) {
                buft_list.emplace_back(cpu_dev, *extra_bufts);
                ++extra_bufts;
            }
        }
    }

    // add the CPU buffer type
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            buft_list.emplace_back(dev, ggml_backend_dev_buffer_type(dev));
        }
    }

    return buft_list;
}

// GPU: split if LLAMA_SPLIT_MODE_ROW -> GPU
static buft_list_t make_gpu_buft_list(ggml_backend_dev_t dev, llama_split_mode split_mode, const float * tensor_split) {
    buft_list_t buft_list;

    // add the device split buffer type if requested and available
    if (split_mode == LLAMA_SPLIT_MODE_ROW) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto ggml_backend_split_buffer_type_fn = (ggml_backend_split_buffer_type_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_split_buffer_type");
        if (ggml_backend_split_buffer_type_fn) {
            size_t dev_index = [&]() {
                auto * reg = ggml_backend_dev_backend_reg(dev);
                for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
                    if (ggml_backend_reg_dev_get(reg, i) == dev) {
                        return i;
                    }
                }
                throw std::runtime_error(format("device %s not found in its backend reg", ggml_backend_dev_name(dev)));
            }();
            auto * buft = ggml_backend_split_buffer_type_fn(dev_index, tensor_split);
            if (buft != nullptr) {
                buft_list.emplace_back(dev, buft);
            }
        } else {
            throw std::runtime_error(format("device %s does not support split buffers", ggml_backend_dev_name(dev)));
        }
    }

    // add the device default buffer type
    buft_list.emplace_back(dev, ggml_backend_dev_buffer_type(dev));

    // add the device extra buffer type (if any)
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg) {
        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");

        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(dev);
            while (extra_bufts && *extra_bufts) {
                buft_list.emplace_back(dev, *extra_bufts);
                ++extra_bufts;
            }
        }
    }

    return buft_list;
}

struct llama_model::impl {
    impl() = default;
    ~impl() = default;

    uint64_t n_elements = 0;

    size_t n_bytes = 0;

    std::string desc_str;

    llama_ftype ftype = LLAMA_FTYPE_ALL_F32;

    // model memory mapped files
    llama_mmaps mappings;
    std::vector<std::string> mapping_paths;

    // objects representing data potentially being locked in memory
    llama_mlocks mlock_bufs;
    llama_mlocks mlock_mmaps;

    // contexts where the model tensors metadata is stored as well as the corresponding buffers:
    std::vector<std::pair<ggml_context_ptr, std::vector<ggml_backend_buffer_ptr>>> ctxs_bufs;

    // bytes of the tensors that are read on demand from the mapped file
    size_t lazy_size = 0;

    buft_list_t cpu_buft_list;
    std::map<ggml_backend_dev_t, buft_list_t> gpu_buft_list;

    struct layer_dev {
        ggml_backend_dev_t dev;
        buft_list_t * buft_list;
    };

    layer_dev dev_input = {};
    layer_dev dev_output = {};
    std::vector<layer_dev> dev_layer;

    bool has_tensor_overrides;

    std::vector<float> tensor_split_owned;
};

bool llama_prec_policy::apply(ggml_tensor * res, const ggml_tensor * w) const {
    if (!res) {
        return false;
    }

    const ggml_tensor * key = w ? w : res->src[0];
    if (!key) {
        return false;
    }

    bool applied = false;

    const auto it_acc = prec_acc.find(key);
    if (it_acc != prec_acc.end()) {
        applied |= ggml_prec_set_acc(res, it_acc->second);
    }

    const auto it_src1 = prec_src1.find(key);
    if (it_src1 != prec_src1.end()) {
        applied |= ggml_prec_set_src(res, it_src1->second, 1);
    }

    return applied;
}

void llama_prec_policy::load(llama_model_loader & ml, const llama_model & model) {
    std::vector<std::string> tensor_names;
    if (!ml.get_arr(LLM_KV_GENERAL_TENSOR_EXTRA_NAME, tensor_names, false)) {
        return;
    }

    const gguf_context * ctx = ml.metadata;
    const std::string key = ml.llm_kv(LLM_KV_GENERAL_TENSOR_EXTRA_PREC_A4);
    const int kid = gguf_find_key(ctx, key.c_str());
    if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY || gguf_get_arr_type(ctx, kid) != GGUF_TYPE_BOOL) {
        throw std::runtime_error(format("%s must be a bool array", key.c_str()));
    }

    const size_t n_values = gguf_get_arr_n(ctx, kid);
    if (n_values != tensor_names.size()) {
        throw std::runtime_error(format(
            "%s tensor/value length mismatch (%zu vs %zu)",
            key.c_str(), tensor_names.size(), n_values));
    }

    // tensors that can not use 4-bit activations, keep src1 at higher precision
    const int8_t * values = (const int8_t *) gguf_get_arr_data(ctx, kid);
    std::unordered_set<std::string> want;
    for (size_t i = 0; i < n_values; ++i) {
        if (values[i] == 0) {
            want.insert(tensor_names[i]);
        }
    }

    // resolve names to tensor pointers
    for (const auto & [name, w] : model.tensors_by_name) {
        if (want.count(name)) {
            prec_src1.emplace(w, GGML_PREC_Q8);
        }
    }
}

llama_model::llama_model(const llama_model_params & params) : params(params), pimpl(std::make_unique<impl>()) {
    if (params.tensor_split != nullptr) {
        // llama_model_params stores tensor_split as a borrowed pointer, but the model
        // may need it later for tensor-parallel KV-cache split metadata.
        pimpl->tensor_split_owned.assign(params.tensor_split, params.tensor_split + llama_max_devices());
        this->params.tensor_split = pimpl->tensor_split_owned.data();
    }
    pimpl->has_tensor_overrides = params.tensor_buft_overrides && params.tensor_buft_overrides[0].pattern;
}

llama_model::~llama_model() {
    for (auto * lora : loras) {
        delete lora;
    }
    if (buf_shortcut) {
        ggml_backend_buffer_free(buf_shortcut);
    }
    if (ctx_shortcut) {
        ggml_free(ctx_shortcut);
    }
    if (buf_tp_moe) {
        ggml_backend_buffer_free(buf_tp_moe);
        buf_tp_moe = nullptr;
    }
    if (ctx_tp_moe) {
        ggml_free(ctx_tp_moe);
        ctx_tp_moe = nullptr;
    }
    if (buf_slrh) {
        ggml_backend_buffer_free(buf_slrh);
        buf_slrh = nullptr;
    }
    if (ctx_slrh) {
        ggml_free(ctx_slrh);
        ctx_slrh = nullptr;
    }
    tp_moe_expert_table = nullptr;
}

void llama_model_base::load_stats(llama_model_loader & ml) {
    pimpl->n_elements = ml.n_elements;
    pimpl->n_bytes = ml.n_bytes;
}

void llama_model_base::load_hparams(llama_model_loader & ml) {
    const gguf_context * ctx = ml.metadata;

    // get metadata as string
    for (int i = 0; i < gguf_get_n_kv(ctx); i++) {
        gguf_type type = gguf_get_kv_type(ctx, i);
        if (type == GGUF_TYPE_ARRAY) {
            // only the string arrays listed here are kept, see llama_model_meta_arr_str()
            static const char * const kept_prefixes[] = { "tokenizer.tts_dict" };
            const std::string arr_name = gguf_get_key(ctx, i);
            const bool is_kept = std::any_of(std::begin(kept_prefixes), std::end(kept_prefixes), [&](const char * prefix) {
                return arr_name.rfind(prefix, 0) == 0;
            });
            if (is_kept && gguf_get_arr_type(ctx, i) == GGUF_TYPE_STRING) {
                auto & arr = gguf_kv_arr[arr_name];
                const size_t n = gguf_get_arr_n(ctx, i);
                arr.reserve(n);
                for (size_t j = 0; j < n; j++) {
                    arr.emplace_back(gguf_get_arr_str(ctx, i, j));
                }
            }
            continue;
        }
        const char * name = gguf_get_key(ctx, i);
        const std::string value = gguf_kv_to_str(ctx, i);
        gguf_kv.emplace(name, value);
    }

    load_hparams_hadamard(ml);

    // Fail fast if weights were rotated by ParoQuant (W * diag(s) * R) without runtime .slpq activation folding.
    {
        const int pq_kid = gguf_find_key(ctx, "llama.paroquant.enabled");
        if (pq_kid >= 0 && gguf_get_kv_type(ctx, pq_kid) == GGUF_TYPE_BOOL && gguf_get_val_bool(ctx, pq_kid)) {
            std::string sidecar_hint = "<model>.slpq";
            const int sc_kid = gguf_find_key(ctx, "llama.paroquant.sidecar");
            if (sc_kid >= 0 && gguf_get_kv_type(ctx, sc_kid) == GGUF_TYPE_STRING) {
                sidecar_hint = gguf_get_val_str(ctx, sc_kid);
            }
            throw std::runtime_error(format(
                "model has ParoQuant-rotated weights (llama.paroquant.enabled=true, sidecar='%s'), "
                "which require matching runtime activation folding X * diag(1/s) * R from the .slpq sidecar; "
                "refusing to load uncompensated rotated weights to prevent corrupted output",
                sidecar_hint.c_str()));
        }
    }

    // get general kv
    ml.get_key(LLM_KV_GENERAL_NAME, name, false);

    // everything past this point is not vocab-related
    // for CLIP models, we only need to load tensors, no hparams
    if (hparams.vocab_only || ml.get_arch() == LLM_ARCH_CLIP) {
        return;
    }

    // glm-dsa: validate its keys first so a missing key is reported by name, before the generic
    // expert-count asserts below can abort
    llm_glm_dsa_hparams dsa;
    if (arch == LLM_ARCH_GLM_DSA && gguf_find_key(ctx, ml.llm_kv(LLM_KV_MHC_HC_MULT).c_str()) >= 0) {
        std::string err;
        if (!llm_glm_dsa_hparams_from_gguf(ctx, dsa, err)) {
            throw std::runtime_error("glm-dsa: " + err);
        }
    }

    ml.get_key(LLM_KV_CONTEXT_LENGTH,          hparams.n_ctx_train);
    ml.get_key(LLM_KV_VOCAB_SIZE_OUT,          hparams.n_vocab_out_impl, false);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH,        hparams.n_embd);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH_OUT,    hparams.n_embd_out_impl, false);
    ml.get_key(LLM_KV_ATTENTION_CAUSAL,        hparams.causal_attn,     false);
    ml.get_key(LLM_KV_POOLING_TYPE,            hparams.pooling_type,    false);
    ml.get_key(LLM_KV_CLASSIFIER_POOLING_TYPE, hparams.pooling_type_cls, false);
    ml.get_key(LLM_KV_CLASSIFIER_FREE_GUIDANCE, hparams.classifier_free_guidance, false);
    std::string act_cls;
    if (ml.get_key(LLM_KV_CLASSIFIER_ACTIVATION, act_cls, false)) {
        const auto it = LLM_CLS_ACT_TYPES_FROM_STRING.find(act_cls);
        GGML_ASSERT(it != LLM_CLS_ACT_TYPES_FROM_STRING.end() && "unsupported classifier activation");
        hparams.act_cls = it->second;
    }
    ml.get_key(LLM_KV_BLOCK_COUNT,             hparams.n_layer_all);
    GGML_ASSERT(hparams.n_layer_all > 0 && hparams.n_layer_all <= LLAMA_MAX_LAYERS);
    ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS,    hparams.n_layer_nextn,   false);
    GGML_ASSERT(hparams.n_layer_nextn <= hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_COUNT,            hparams.n_expert,        false);
    std::fill(hparams.n_expert_used_arr.begin(), hparams.n_expert_used_arr.end(), 0);
    ml.get_key_or_arr(LLM_KV_EXPERT_USED_COUNT, hparams.n_expert_used_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_GROUP_COUNT,      hparams.n_expert_groups, false);
    ml.get_key(LLM_KV_EXPERT_GROUP_USED_COUNT, hparams.n_group_used,    false);

    if (arch == LLM_ARCH_HUNYUAN_VL || arch == LLM_ARCH_HUNYUAN_DENSE) {
        if (hparams.n_expert <= 1) {
            hparams.n_expert = 0;
            std::fill(hparams.n_expert_used_arr.begin(), hparams.n_expert_used_arr.end(), 0);
        }
    }

    if (arch == LLM_ARCH_WAVTOKENIZER_DEC) {
        ml.get_key(LLM_KV_FEATURES_LENGTH,  hparams.n_embd);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH, hparams.n_embd_out_impl);

        ml.get_key(LLM_KV_POSNET_EMBEDDING_LENGTH, hparams.posnet.n_embd);
        ml.get_key(LLM_KV_POSNET_BLOCK_COUNT,      hparams.posnet.n_layer);

        ml.get_key(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, hparams.convnext.n_embd);
        ml.get_key(LLM_KV_CONVNEXT_BLOCK_COUNT,      hparams.convnext.n_layer);

        GGML_ASSERT(hparams.posnet.n_layer   <= hparams.n_layer_all);
        GGML_ASSERT(hparams.convnext.n_layer <= hparams.n_layer_all);
    }

    // TurboQuant: check for Hadamard rotation flag in quantization metadata
    {
        const int kid = gguf_find_key(ml.metadata, "general.quantization.hadamard");
        if (kid >= 0 && gguf_get_val_bool(ml.metadata, kid)) {
            hparams.hadamard = true;
            LLAMA_LOG_INFO("%s: Hadamard rotation enabled (TurboQuant)\n", __func__);
        }
    }

    // models may route a different number of experts per layer, so validate the maximum
    uint32_t n_expert_used_max = hparams.n_expert_used_max();

    if (hparams.n_expert > LLAMA_MAX_EXPERTS || n_expert_used_max > hparams.n_expert ||
            (hparams.n_expert > 0 && n_expert_used_max == 0)) {
        throw std::runtime_error(format("invalid expert count: %u experts, %u used", hparams.n_expert, n_expert_used_max));
    }
    if (hparams.n_expert > 0) {
        GGML_ASSERT(hparams.n_expert_groups < hparams.n_expert);
        if (hparams.n_expert_groups > 1) {
            GGML_ASSERT(hparams.n_expert % hparams.n_expert_groups == 0);
            GGML_ASSERT(hparams.n_group_used > 0);
            GGML_ASSERT(hparams.n_group_used < hparams.n_expert_groups);
        }
    } else {
        GGML_ASSERT(hparams.n_expert_groups == 0);
    }

    std::fill(hparams.n_head_arr.begin(),       hparams.n_head_arr.end(),       0);
    std::fill(hparams.n_head_kv_arr.begin(),    hparams.n_head_kv_arr.end(),    0);
    std::fill(hparams.n_ff_arr.begin(),         hparams.n_ff_arr.end(),         0);
    std::fill(hparams.n_ff_exp_arr.begin(),     hparams.n_ff_exp_arr.end(),     0);
    std::fill(hparams.dsa_layer_arr.begin(), hparams.dsa_layer_arr.end(), false);

    std::fill(hparams.rope_sections.begin(), hparams.rope_sections.end(), 0);
    std::fill(hparams.rope_pattern.begin(),  hparams.rope_pattern.end(), 1);
    std::fill(hparams.is_swa_impl.begin(),   hparams.is_swa_impl.end(), 0);
    std::fill(hparams.is_recr_impl.begin(),  hparams.is_recr_impl.end(),  llm_arch_is_recurrent(ml.get_arch()) ? 1 : 0);
    std::fill(hparams.is_indexer_full_impl.begin(), hparams.is_indexer_full_impl.end(), 0);
    std::iota(hparams.kv_source_impl.begin(), hparams.kv_source_impl.end(), 0);

    std::fill(hparams.xielu_alpha_n.begin(), hparams.xielu_alpha_n.end(), 0.0f);
    std::fill(hparams.xielu_alpha_p.begin(), hparams.xielu_alpha_p.end(), 0.0f);
    std::fill(hparams.xielu_beta.begin(),    hparams.xielu_beta.end(), 0.0f);
    std::fill(hparams.xielu_eps.begin(),     hparams.xielu_eps.end(), 0.0f);
    std::fill(hparams.swiglu_clamp_exp.begin(),   hparams.swiglu_clamp_exp.end(),   0.0f);
    std::fill(hparams.swiglu_clamp_shexp.begin(), hparams.swiglu_clamp_shexp.end(), 0.0f);

    std::fill(hparams.swiglu_clamp_exp.begin(),   hparams.swiglu_clamp_exp.end(),   0.0f);
    std::fill(hparams.swiglu_clamp_shexp.begin(), hparams.swiglu_clamp_shexp.end(), 0.0f);
    std::fill(hparams.swiglu_clamp.begin(),       hparams.swiglu_clamp.end(),       0.0f);

    ml.get_key_or_arr(LLM_KV_FEED_FORWARD_LENGTH,  hparams.n_ff_arr,   hparams.n_layer_all, false);
    ml.get_key_or_arr(LLM_KV_ATTENTION_HEAD_COUNT, hparams.n_head_arr, hparams.n_layer_all, false);

    // Populate deepstack_mapping_arr - initialized to -1 (no deepstack)
    std::fill(hparams.deepstack_mapping_arr.begin(), hparams.deepstack_mapping_arr.end(), -1);

    // n_head_kv is optional, default to n_head
    hparams.n_head_kv_arr = hparams.n_head_arr;

    ml.get_key_or_arr(LLM_KV_ATTENTION_HEAD_COUNT_KV, hparams.n_head_kv_arr, hparams.n_layer_all, false);

    bool rope_finetuned = false;
    ml.get_key(LLM_KV_ROPE_SCALING_FINETUNED, rope_finetuned, false);
    hparams.rope_finetuned = rope_finetuned;

    hparams.n_ctx_orig_yarn = hparams.n_ctx_train;
    ml.get_key(LLM_KV_ROPE_SCALING_ORIG_CTX_LEN, hparams.n_ctx_orig_yarn, false);

    // rope_freq_base (optional)
    hparams.rope_freq_base_train = 10000.0f;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE, hparams.rope_freq_base_train, false);

    std::string rope_scaling("linear");
    ml.get_key(LLM_KV_ROPE_SCALING_TYPE, rope_scaling, false);
    hparams.rope_scaling_type_train = llama_rope_scaling_type_from_string(rope_scaling);
    GGML_ASSERT(hparams.rope_scaling_type_train != LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED);

    std::string rope_section_order("tyxz");
    ml.get_key(LLM_KV_ROPE_SECTION_ORDER, rope_section_order, false);
    hparams.rope_section_order = llama_rope_section_order_from_string(rope_section_order);
    if (hparams.rope_section_order == LLAMA_ROPE_SECTION_ORDER_UNSPECIFIED) {
        throw std::runtime_error("unknown rope section order: " + rope_section_order);
    }

    // TODO: Handle SWA metadata similarly when models start implementing it
    // rope_freq_scale (inverse of the kv) is optional
    float ropescale = 0.0f;
    if (!ml.get_key(LLM_KV_ROPE_SCALING_FACTOR, ropescale, false)) {
        // try the old key name
        ml.get_key(LLM_KV_ROPE_SCALE_LINEAR, ropescale, false);
    }
    hparams.rope_freq_scale_train = ropescale == 0.0f ? 1.0f : 1.0f/ropescale;

    ml.get_key(LLM_KV_ROPE_SCALING_ATTN_FACTOR,      hparams.rope_attn_factor,   false);
    ml.get_key(LLM_KV_ROPE_SCALING_ALPHA,            hparams.rope_scaling_alpha, false);
    ml.get_key(LLM_KV_ROPE_SCALING_YARN_EXT_FACTOR,  hparams.yarn_ext_factor,    false);
    ml.get_key(LLM_KV_ROPE_SCALING_YARN_ATTN_FACTOR, hparams.yarn_attn_factor,   false);
    ml.get_key(LLM_KV_ROPE_SCALING_YARN_BETA_FAST,   hparams.yarn_beta_fast,     false);
    ml.get_key(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,   hparams.yarn_beta_slow,     false);

    // non-transformer models do not have attention heads
    if (hparams.n_head() > 0) {
        // gpt-neox n_rot = rotary_pct * (n_embd / n_head)
        // gpt-j n_rot = rotary_dim

        hparams.n_embd_head_k_full = hparams.n_embd / hparams.n_head();
        ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH, hparams.n_embd_head_k_full, false);

        hparams.n_embd_head_v_full = hparams.n_embd / hparams.n_head();
        ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH, hparams.n_embd_head_v_full, false);

        // sanity check for n_rot (optional)
        hparams.n_rot_full = hparams.n_embd_head_k_full;

        ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT, hparams.n_rot_full, false);

        if (arch == LLM_ARCH_LLAMA || arch == LLM_ARCH_DECI || arch == LLM_ARCH_FALCON || arch == LLM_ARCH_LLAMA_EMBED) {
            if (hparams.n_rot_full != hparams.n_embd_head_k_full) {
                throw std::runtime_error(format("invalid n_rot: %u, expected %u", hparams.n_rot_full, hparams.n_embd_head_k_full));
            }
        }
    } else {
        hparams.n_rot_full = 0;
        hparams.n_embd_head_k_full = 0;
        hparams.n_embd_head_v_full = 0;
    }

    // head size and n_rot for SWA layers
    {
        hparams.n_embd_head_k_swa = hparams.n_embd_head_k_full;
        hparams.n_embd_head_v_swa = hparams.n_embd_head_v_full;
        ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_SWA, hparams.n_embd_head_k_swa, false);
        ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, hparams.n_embd_head_v_swa, false);

        hparams.n_rot_swa = hparams.n_rot_full;
        ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT_SWA, hparams.n_rot_swa, false);
    }

    // for classifier models
    ml.get_arr(LLM_KV_CLASSIFIER_OUTPUT_LABELS, classifier_labels, false);
    if (!classifier_labels.empty()) {
        hparams.n_cls_out = classifier_labels.size();
    }

    // for decision models
    ml.get_arr(LLM_KV_DECISION_LABELS, decision_labels, false);
    {
        const gguf_context * ctx = ml.metadata;
        const std::string prefix = std::string(llm_arch_name(arch)) + ".decision.calibration.";
        for (int64_t i = 0; i < gguf_get_n_kv(ctx); i++) {
            const std::string key = gguf_get_key(ctx, i);
            if (key.rfind(prefix, 0) == 0) {
                ml.get_arr(key, decision_calibration[key.substr(prefix.size())]);
            }
        }
    }

    // per-arch hparams
    load_arch_hparams(ml);

    pimpl->n_bytes = ml.n_bytes;

    pimpl->desc_str = arch_name() + " " + type_name() + " " + ml.ftype_name();

    pimpl->ftype = ml.ftype;

    if (hparams.f_max_alibi_bias > 0.0f) {
        hparams.use_alibi = true;
    }

    hparams.rope_type = llama_model_rope_type(this);

    if (hparams.rope_section_order != LLAMA_ROPE_SECTION_ORDER_TYXZ && hparams.n_pos_per_embd() != 4) {
        throw std::runtime_error("rope section order " + llama_rope_section_order_name(hparams.rope_section_order) + " requires M-RoPE");
    }
}

void llama_model_base::load_vocab(llama_model_loader & ml) {
    const auto kv = LLM_KV(arch);

    vocab.load(ml, kv);

    // GGUFs written before the video key existed: the placeholder is the vocab entry of that name
    if (arch == LLM_ARCH_QWEN4EXP && hparams.q4x_ple_layer >= 0 && hparams.q4x_ple_video_token < 0) {
        const llama_token t = vocab.text_to_token("<|video_pad|>");
        hparams.q4x_ple_video_token = t == LLAMA_TOKEN_NULL ? -1 : (int32_t) t;
    }
}

void llama_model::tp_setup(const tp_model_config & cfg, tp_shard_context & tpc, const llama_model_loader * ml) {
    if (arch != LLM_ARCH_GLM_DSA && arch != LLM_ARCH_DEEPSEEK4 && arch != LLM_ARCH_DEEPSEEK41 && arch != LLM_ARCH_QWEN4EXP &&
        arch != LLM_ARCH_NEMOCHONK && arch != LLM_ARCH_INKLING2 && arch != LLM_ARCH_INKLING2_LOOP) {
        throw std::runtime_error(std::string("tensor parallelism supports glm-dsa, deepseek4, deepseek41, qwen4exp, nemochonk, and inkling2 only (got ") + llm_arch_name(arch) + ")");
    }
    if (cfg.n_ranks < 1 || cfg.rank < 0 || cfg.rank >= cfg.n_ranks) {
        throw std::runtime_error("tp: bad rank " + std::to_string(cfg.rank) + " of " + std::to_string(cfg.n_ranks));
    }
    if (cfg.n_ranks > 1 && (!cfg.comm || cfg.comm->rank() != cfg.rank || cfg.comm->n_ranks() != cfg.n_ranks)) {
        throw std::runtime_error("tp: the communicator does not match rank " + std::to_string(cfg.rank) + " of " + std::to_string(cfg.n_ranks));
    }
    std::vector<double> shares = cfg.shares.empty() ? std::vector<double>((size_t) cfg.n_ranks, 1.0) : cfg.shares;
    if ((int) shares.size() != cfg.n_ranks) {
        throw std::runtime_error("tp: " + std::to_string(shares.size()) + " shares for " + std::to_string(cfg.n_ranks) + " ranks");
    }
    tpc.enabled = true;
    tpc.rank    = cfg.rank;
    tpc.n_ranks = cfg.n_ranks;
    tpc.shares  = shares;
    tpc.n_head  = (int) hparams.n_head();
    // the graph's local head count comes from the same function the loader's shard plan uses
    if (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) {
        // grouped attention: heads are cut in whole o-groups, so the head, group and FF slices all come from the plan's own functions
        tpc.n_group        = (int) (arch == LLM_ARCH_DEEPSEEK41 ? hparams.dsv4_o_group_count : hparams.dsv4_o_groups);
        tpc.n_main_layers  = (int) hparams.n_layer(); // the mtp / DSpark stages (blk.n_layer+) are not part of the TP trunk (v1)
        if (cfg.n_ranks > 1) {
            hparams.tp_n_head_local    = (uint32_t) tp_head_counts(tpc.n_head, cfg.n_ranks, shares, tpc.n_group)[cfg.rank];
            hparams.tp_n_group_local   = (uint32_t) tp_group_counts(tpc.n_group, cfg.n_ranks, shares)[cfg.rank];
            hparams.tp_n_ff_exp_local  = (uint32_t) tp_ff_counts(hparams.n_ff_exp(), cfg.n_ranks, shares)[cfg.rank];
            hparams.tp_n_ff_shexp_local = (uint32_t) tp_ff_counts((int64_t) hparams.n_ff_exp() * hparams.n_expert_shared, cfg.n_ranks, shares)[cfg.rank];
        }
    } else if (arch == LLM_ARCH_QWEN4EXP) {
        // the plan's geometry (llama-tp-shard.h, tp_q4x_geom): attention heads in kv groups, GDN by key head in the tiled v order,
        // FF on the expert dim, vocab rows; the n-gram table and token_embd on rank 0
        tp_q4x_geom & g = tpc.q4x;
        g.n_head       = (int) hparams.n_head();
        g.n_head_kv    = (int) hparams.n_head_kv();
        g.head_dim     = (int) hparams.n_embd_head_k();
        g.gdn_k_heads  = (int) hparams.ssm_n_group;
        g.gdn_v_per_k  = hparams.ssm_n_group ? (int) (hparams.ssm_dt_rank / hparams.ssm_n_group) : 0;
        g.gdn_head_dim = (int) hparams.ssm_d_state;
        // TEST HOOK (test-qwen4exp-tp RED half): LLAMA_TP_TEST_Q4X_SHIFT=<k> shifts every rank's GDN key-head range; never set in production
        if (const char * e = getenv("LLAMA_TP_TEST_Q4X_SHIFT")) {
            g.test_shift_gdn = atoi(e);
        }
        if (const char * e = getenv("LLAMA_TP_REPLICATE_ATTN")) {
            g.replicate_attn = (e[0] == '1');
        }
        tpc.has_q4x = true;
        if (cfg.n_ranks > 1) {
            if (g.replicate_attn) {
                hparams.tp_n_head_local    = hparams.n_head();
                hparams.tp_q4x_gdn_k_local = hparams.ssm_n_group;
            } else {
                hparams.tp_n_head_local     = (uint32_t) (tp_q4x_heads_per_group(g, cfg.n_ranks, shares)[cfg.rank] * g.n_head_kv);
                hparams.tp_q4x_gdn_k_local  = (uint32_t) tp_q4x_gdn_k_counts(g, cfg.n_ranks, shares)[cfg.rank];
            }
            hparams.tp_n_ff_exp_local   = (uint32_t) tp_q4x_ff_counts(hparams.n_ff_exp(), cfg.n_ranks, shares)[cfg.rank];
            hparams.tp_n_ff_shexp_local = (uint32_t) tp_q4x_ff_counts(hparams.n_ff_shexp, cfg.n_ranks, shares)[cfg.rank];
        }
    } else if (arch == LLM_ARCH_NEMOCHONK) {
        tp_q4x_geom & g = tpc.q4x;
        g.n_head                = (int) hparams.n_head();
        g.n_head_kv             = 1;
        g.head_dim              = (int) hparams.n_embd_head_k();
        g.gdn_k_heads           = (int) hparams.ssm_n_group;
        g.gdn_v_per_k           = hparams.ssm_n_group ? (int) (hparams.ssm_d_inner / hparams.ssm_n_group) : 0;
        g.gdn_head_dim          = (int) hparams.ssm_d_state;
        g.ssm_householder_count = (int) hparams.ssm_householder_count;
        if (ml != nullptr && cfg.n_ranks > 1) {
            for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
                const std::string fn = "blk." + std::to_string(il) + ".ffn_down_exps.weight";
                if (const ggml_tensor * fm = ml->get_tensor_meta(fn.c_str())) {
                    if (ggml_blck_size(fm->type) >= 128) {
                        g.shexp_q256 = true;
                    }
                    break;
                }
            }
        }
        tpc.has_q4x       = true;
        tpc.n_main_layers = (int) hparams.n_layer();
        if (cfg.n_ranks > 1) {
            hparams.tp_n_head_local    = (uint32_t) tp_split_counts(g.n_head, cfg.n_ranks, shares, 1)[cfg.rank];
            hparams.tp_q4x_gdn_k_local = (uint32_t) tp_split_counts(g.gdn_k_heads, cfg.n_ranks, shares, 1)[cfg.rank];
        }
    } else if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        tp_q4x_geom & g  = tpc.q4x;
        g.n_head         = (int) hparams.n_head();
        g.n_head_kv      = (int) hparams.n_head_kv();
        g.head_dim       = (int) hparams.n_embd_head_k();
        g.replicate_attn = true;
        g.moe_ep_tp      = true;
        g.is_inkling2    = true;
        tpc.has_q4x      = true;
        tpc.n_main_layers = (int) hparams.n_layer();
        if (cfg.n_ranks > 1) {
            hparams.tp_n_head_local = hparams.n_head();
            const auto ec = tp_split_counts(hparams.n_expert, cfg.n_ranks, shares, 1);
            int64_t eb = 0;
            for (int r = 0; r < cfg.rank; ++r) {
                eb += ec[r];
            }
            hparams.tp_moe_expert_begin = (uint32_t) eb;
            hparams.tp_moe_expert_count = (uint32_t) ec[cfg.rank];
            hparams.tp_n_ff_exp_local   = hparams.n_ff_exp();
        }
    } else {
        hparams.tp_n_head_local = cfg.n_ranks > 1 ? (uint32_t) tp_head_counts(tpc.n_head, cfg.n_ranks, shares)[cfg.rank] : 0;
    }
    tp_state = std::make_shared<tp_graph_state>(cfg.comm, cfg.rank, cfg.n_ranks, shares, tpc.n_head);
    tp_state->n_group = tpc.n_group; // every consumer of tp_head_counts (ckpt_heads) must pass it: deepseek4 counts are group-aligned
    tp_state->has_q4x = tpc.has_q4x;
    tp_state->q4x     = tpc.q4x;
    if (cfg.n_ranks > 1) {
        tp_state->cmd          = std::make_shared<tp_cmd_layer>();
        tp_state->cmd->comm    = cfg.comm;
        tp_state->cmd->rank    = cfg.rank;
        tp_state->cmd->n_ranks = cfg.n_ranks;
        tpc.comm               = cfg.comm;
        tpc.stream_to_workers  = cfg.stream_to_workers && cfg.rank == 0;
        tpc.recv_from_hub      = cfg.meta_blob != nullptr && cfg.rank != 0;
        if (cfg.rank == 0 && cfg.meta_blob != nullptr) {
            throw std::runtime_error("tp: rank 0 reads the GGUF itself (meta_blob is for workers)");
        }
    }
}

void llama_model::ep_setup(const ep_model_config & cfg, tp_shard_context & tpc) {
    // deepseek4 builds its own MoE block (dsv4_moe), qwen4exp goes through llm_graph_context::build_moe_ffn (the model's ep state routes it to ep_moe_ffn)
    if (arch != LLM_ARCH_DEEPSEEK4 && arch != LLM_ARCH_QWEN4EXP) {
        throw std::runtime_error(std::string("expert parallelism supports deepseek4 and qwen4exp only (got ") + llm_arch_name(arch) + ")");
    }
    if (cfg.n_ranks < 1 || cfg.rank < 0 || cfg.rank >= cfg.n_ranks) {
        throw std::runtime_error("ep: bad rank " + std::to_string(cfg.rank) + " of " + std::to_string(cfg.n_ranks));
    }
    if (hparams.n_expert < (uint32_t) cfg.n_ranks) {
        throw std::runtime_error("ep: " + std::to_string(hparams.n_expert) + " experts cannot be split over " + std::to_string(cfg.n_ranks) + " ranks");
    }
    tpc.enabled        = true;
    tpc.ep             = true;
    tpc.ep_interleaved = cfg.interleaved;
    tpc.map_frozen     = cfg.map_ple && arch == LLM_ARCH_QWEN4EXP;
    tpc.rank           = cfg.rank;
    tpc.n_ranks        = cfg.n_ranks;
    ep_rank        = cfg.rank;
    ep_n_ranks     = cfg.n_ranks;
    ep_interleaved = cfg.interleaved;
    // the state exists from the load on, UNATTACHED (no group yet): the context's scheduler reserve builds a graph before llama_ep_attach connects the group
    ep = std::make_shared<ep_state>(ep_layout{ (int64_t) hparams.n_expert, cfg.n_ranks, cfg.rank, cfg.interleaved }, nullptr);
}

void llama_model_base::load_prec_policy(llama_model_loader & ml) {
    // the reference computes the router in F32: https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L565
    if (hparams.expert_gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS || hparams.expert_router_f32) {
        for (const auto & layer : layers) {
            prec_policy.set_acc(layer.ffn_gate_inp, GGML_PREC_F32);
        }
    }

    if (getenv("LLAMA_MOE_AMAX_SKIP") != nullptr) {
        LLAMA_LOG_WARN("LLAMA_MOE_AMAX_SKIP is set - the MoE amax rescaling is disabled\n");

        if (llm_arch_mmid_down_bf16(arch)) {
            for (const auto & layer : layers) {
                if (layer.ffn_down_exps) {
                    prec_policy.set_src1(layer.ffn_down_exps, GGML_PREC_BF16);
                }
            }
        }
    }

    // per-tensor activation precision policy
    prec_policy.load(ml, *this);
}

struct llama_model_base::tensor_load_ctx {
    struct pending_csr_shard_t {
        ggml_tensor * ph = nullptr;
        tp_shard      base_sh;
        int64_t       d_in_full = 0, d_out_full = 0, n_expert_full = 1;
        bool          stack = false;
        bool          is_ep = false;
        int           ep_rank = 0, ep_n_ranks = 1;
        bool          ep_interleaved = false;
    };
    struct pending_ep_se_remap_t {
        ggml_tensor * ph = nullptr;
        int64_t       n_expert_full = 1;
        int           ep_rank = 0, ep_n_ranks = 1;
        bool          ep_interleaved = false;
    };

    llama_model_base & self;
    llama_model_loader & ml;
    ggml_context_ptr mapped_ctx;
    std::vector<pending_csr_shard_t>   pending_csr_shards;
    std::vector<pending_ep_se_remap_t> pending_ep_se_remaps;
    std::unordered_map<std::string, ggml_tensor *> tucker_shared_cache;

    tensor_load_ctx(llama_model_base & self_, llama_model_loader & ml_) : self(self_), ml(ml_) {}

    bool zero3_shard_eligible(llm_tensor which, const ggml_tensor * t_meta, int duplicated) const {
        if (duplicated || (self.arch != LLM_ARCH_LLAMA && self.arch != LLM_ARCH_GRANITE)) { return false; }
        if (which == LLM_TENSOR_TOKEN_EMBD || which == LLM_TENSOR_ROPE_FREQS || which == LLM_TENSOR_ROPE_FACTORS_LONG || which == LLM_TENSOR_ROPE_FACTORS_SHORT) { return false; }
        return t_meta->type == GGML_TYPE_F32 || t_meta->type == GGML_TYPE_BF16 || t_meta->type == GGML_TYPE_F16;
    }

    // Try Newt factorized / quantized linear formats (LittleBit, Tequila, BITCOS, NestQuant E8, FLUTE, QTIP, Tucker, TD-MoE)
    // and optional Tier-2 overlays on native tensors.
    ggml_tensor * try_factorized_or_overlay(const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, ggml_tensor * native_t) {
        auto & hparams       = self.hparams;
        auto & pimpl         = self.pimpl;
        auto & littlebit     = self.littlebit;
        auto & littlebit_ctx = self.littlebit_ctx;
        auto & arch          = self.arch;
        const auto TENSOR_DUPLICATED   = llama_model_loader::TENSOR_DUPLICATED;
        const auto TENSOR_NOT_REQUIRED = llama_model_loader::TENSOR_NOT_REQUIRED;
        (void) arch; (void) TENSOR_DUPLICATED; (void) TENSOR_NOT_REQUIRED;
        // Helper: resolve the layer's buffer-type list for a tensor name.
        auto layer_buft_list = [&](const LLM_TN_IMPL & tn) -> buft_list_t * {
            llm_tensor_info info;
            try {
                info = llm_tensor_info_for(tn.tensor);
            } catch (const std::out_of_range &) {
                throw std::runtime_error(format("missing tensor info mapping for %s", tn.str().c_str()));
            }
            switch (info.layer) {
                case LLM_TENSOR_LAYER_INPUT:     return pimpl->dev_input.buft_list;
                case LLM_TENSOR_LAYER_OUTPUT:    return pimpl->dev_output.buft_list;
                case LLM_TENSOR_LAYER_REPEATING: return pimpl->dev_layer.at(tn.bid).buft_list;
                default: GGML_ABORT("invalid layer %d for tensor %s", info.layer, tn.str().c_str());
            }
        };

        // Buffer type for the factors of a LittleBit/Tequila linear: the first buffer type of the layer's list that takes a plain
        // F16/F32 vector (the scales are consumed by GGML_OP_MUL-like ops). The CPU "extra" types (repack) only accept
        // MUL_MAT weights and would corrupt the load, so the dense weight's own selection must not be used.
        auto littlebit_buft = [&](const LLM_TN_IMPL & tn, ggml_tensor * l_meta) -> ggml_backend_buffer_type_t {
            buft_list_t * buft_list = layer_buft_list(tn);
            ggml_backend_buffer_type_t buft = llama_model_loader::select_weight_buft(hparams, l_meta, nullptr, GGML_OP_CPY, buft_list);
            if (!buft) {
                throw std::runtime_error(format("littlebit: no compatible buffer type for the factors of %s", tn.str().c_str()));
            }
            auto * buft_dev = ggml_backend_buft_get_device(buft);
            if (ml.use_mmap && buft_dev && buft == ggml_backend_dev_host_buffer_type(buft_dev)) {
                auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                if (!cpu_dev) {
                    throw std::runtime_error("no CPU backend found");
                }
                buft = ggml_backend_dev_buffer_type(cpu_dev);
            }
            return buft;
        };

        auto read_gguf_int_opt = [&](const std::string & key, int64_t def_val) -> int64_t {
            const int kd = gguf_find_key(ml.metadata, key.c_str());
            if (kd < 0) {
                return def_val;
            }
            const enum gguf_type kt = gguf_get_kv_type(ml.metadata, kd);
            if (kt == GGUF_TYPE_UINT32) {
                return (int64_t) gguf_get_val_u32(ml.metadata, kd);
            }
            if (kt == GGUF_TYPE_INT32) {
                return (int64_t) gguf_get_val_i32(ml.metadata, kd);
            }
            if (kt == GGUF_TYPE_UINT64) {
                const uint64_t v = gguf_get_val_u64(ml.metadata, kd);
                if (v > (uint64_t) INT64_MAX) {
                    throw std::runtime_error(format("gguf metadata '%s' overflows int64", key.c_str()));
                }
                return (int64_t) v;
            }
            if (kt == GGUF_TYPE_INT64) {
                return gguf_get_val_i64(ml.metadata, kd);
            }
            throw std::runtime_error(format("gguf metadata '%s' has non-integer type %d", key.c_str(), (int) kt));
        };

        // 3D/4D cross-expert & cross-layer Tucker shared tensor cache: ensures shared tensors
        // (`tucker_group.{g}.{proj}.*` and joint Gate+Up `ffn_gu_exps.weight.tucker.u_in`) are allocated
        // once per device buffer type so pointer equality (`gate.u_in == up.u_in`) triggers U_in reuse.
        const int64_t tucker_layer_group_size = read_gguf_int_opt("tucker.layer_group_size", 0);
        std::unordered_set<std::string>                tucker_created_names;

        auto tucker_strip_blk_prefix = [](const std::string & base) -> std::string {
            if (base.rfind("blk.", 0) == 0) {
                const size_t dot2 = base.find('.', 4);
                if (dot2 != std::string::npos && dot2 + 1 < base.size()) {
                    return base.substr(dot2 + 1);
                }
            }
            return base;
        };

        auto tucker_joint_gu_base = [](const std::string & base) -> std::string {
            size_t pos = base.find("ffn_gate_exps");
            if (pos != std::string::npos) {
                std::string out = base;
                out.replace(pos, std::strlen("ffn_gate_exps"), "ffn_gu_exps");
                return out;
            }
            pos = base.find("ffn_up_exps");
            if (pos != std::string::npos) {
                std::string out = base;
                out.replace(pos, std::strlen("ffn_up_exps"), "ffn_gu_exps");
                return out;
            }
            return {};
        };

        auto tucker_group_id_for = [&](const LLM_TN_IMPL & tn, const std::string & base) -> int64_t {
            int64_t g = read_gguf_int_opt("tucker.group." + base, -1);
            if (g < 0) {
                g = read_gguf_int_opt(base + ".tucker.group", -1);
            }
            if (g < 0 && tucker_layer_group_size > 0 && tn.bid >= 0) {
                g = (int64_t) tn.bid / tucker_layer_group_size;
            }
            return g;
        };

        auto tucker_resolve_meta = [&](const LLM_TN_IMPL & tn, const std::string & base, const char * suffix, std::string & resolved_name, bool & is_shared) -> ggml_tensor * {
            const std::string local_name = base + ".tucker." + suffix;
            if (ggml_tensor * m = ml.get_tensor_meta(local_name.c_str())) {
                resolved_name = local_name;
                is_shared = false;
                return m;
            }
            const int64_t g = tucker_group_id_for(tn, base);
            if (g >= 0) {
                const std::string shared_name = format("tucker_group.%lld.%s.%s", (long long) g, tucker_strip_blk_prefix(base).c_str(), suffix);
                if (ggml_tensor * m = ml.get_tensor_meta(shared_name.c_str())) {
                    resolved_name = shared_name;
                    is_shared = true;
                    return m;
                }
            }
            // Joint Gate+Up shared U_in fallback: blk.{L}.ffn_gu_exps.weight.tucker.u_in or tucker_group.{g}.ffn_gu_exps.weight.u_in
            if (std::strcmp(suffix, "u_in") == 0) {
                const std::string gu_base = tucker_joint_gu_base(base);
                if (!gu_base.empty()) {
                    const std::string gu_local = gu_base + ".tucker.u_in";
                    if (ggml_tensor * m = ml.get_tensor_meta(gu_local.c_str())) {
                        resolved_name = gu_local;
                        is_shared = true;
                        return m;
                    }
                    if (g >= 0) {
                        const std::string gu_shared = format("tucker_group.%lld.%s.u_in", (long long) g, tucker_strip_blk_prefix(gu_base).c_str());
                        if (ggml_tensor * m = ml.get_tensor_meta(gu_shared.c_str())) {
                            resolved_name = gu_shared;
                            is_shared = true;
                            return m;
                        }
                    }
                }
            }
            resolved_name.clear();
            is_shared = false;
            return nullptr;
        };

        auto tucker_create_weight = [&](const LLM_TN_IMPL & tn, const std::string & tname, ggml_tensor * t_meta, ggml_op op, const std::initializer_list<int64_t> & dims, bool is_shared, bool forbid_cpu_extra = false) -> ggml_tensor * {
            buft_list_t * buft_list = layer_buft_list(tn);
            ggml_backend_buffer_type_t buft = llama_model_loader::select_weight_buft(hparams, t_meta, nullptr, op, buft_list);
            if (!buft) {
                throw std::runtime_error(format("tucker: no compatible buffer type for '%s'", tname.c_str()));
            }
            auto * dev = ggml_backend_buft_get_device(buft);
            if (ml.use_mmap && dev && buft == ggml_backend_dev_host_buffer_type(dev)) {
                auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                if (!cpu_dev) {
                    throw std::runtime_error("no CPU backend found");
                }
                buft = ggml_backend_dev_buffer_type(cpu_dev);
                dev = cpu_dev;
            }
            // GGML_OP_TUCKER_CONTRACT reads raw F16/F32/Q8_0 blocks on CPU and does not accept CPU_REPACK extra bufts.
            if (forbid_cpu_extra && dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU &&
                buft != ggml_backend_dev_buffer_type(dev)) {
                buft = ggml_backend_dev_buffer_type(dev);
            }
            if (is_shared) {
                const std::string ckey = std::to_string((uintptr_t) buft) + ":" + tname;
                auto it = tucker_shared_cache.find(ckey);
                if (it != tucker_shared_cache.end()) {
                    return it->second;
                }
                const int dup_flag = (tucker_created_names.find(tname) != tucker_created_names.end()) ? TENSOR_DUPLICATED : 0;
                ggml_context * wctx = ml.ctx_for_buft(hparams, buft);
                ggml_tensor * t = ml.create_tensor(wctx, tname, dims, dup_flag);
                tucker_created_names.insert(tname);
                tucker_shared_cache.emplace(ckey, t);
                return t;
            }
            ggml_context * wctx = ml.ctx_for_buft(hparams, buft);
            return ml.create_tensor(wctx, tname, dims, 0);
        };

        // Plan a logical base linear [d_in, d_out, (n_expert)] under TP or EP for any rank r.
        // Returns empty function when TP/EP is not active or n_ranks <= 1.
        auto make_linear_base_plan = [&](const std::string & base, bool stack, int64_t d_in, int64_t d_out, int64_t n_expert) -> std::function<tp_shard(int)> {
            if (!ml.tp_active() || ml.tp->n_ranks <= 1) {
                return {};
            }
            tp_tensor_shape base_full{};
            base_full.ne[0] = d_in;
            base_full.ne[1] = d_out;
            base_full.ne[2] = stack ? n_expert : 1;
            base_full.ne[3] = 1;
            base_full.type  = GGML_TYPE_F16;
            const bool   is_ep       = ml.tp->ep;
            const int    n_ranks     = ml.tp->n_ranks;
            const bool   interleaved = ml.tp->ep_interleaved;
            const auto   shares      = ml.tp->effective_shares();
            const int    n_head      = ml.tp->n_head > 0 ? ml.tp->n_head : 64;
            const int    n_main      = ml.tp->n_main_layers;
            const int    n_group     = ml.tp->n_group;
            const bool   has_q4x     = ml.tp->has_q4x;
            const auto   q4x_copy    = ml.tp->q4x;
            return [=](int r) -> tp_shard {
                if (is_ep) {
                    return ep_plan_shard(base, base_full, r, n_ranks, interleaved);
                }
                return tp_plan_shard(base, base_full, r, shares, GGML_TYPE_F16, n_head, n_main, n_group, has_q4x ? &q4x_copy : nullptr);
            };
        };

        // Derive a sub-tensor's per-rank tp_shard from the base linear's tp_shard:
        //   - When base_sh splits `match_base_dim`, map its [begin, count) onto `sub_dim` scaled by num / den.
        //   - Otherwise replicate (NONE), or propagate EXCLUDED.
        auto derive_sub_plan = [&](const std::function<tp_shard(int)> & base_plan,
                                   int match_base_dim, int sub_dim, int64_t num, int64_t den, int64_t sub_full_dim,
                                   bool zero_other_ranks_on_dim0 = false) -> std::function<tp_shard(int)> {
            if (!base_plan) {
                return {};
            }
            return [=](int r) -> tp_shard {
                const tp_shard bsh = base_plan(r);
                tp_shard s;
                if (bsh.kind == tp_split::EXCLUDED) {
                    s.kind = tp_split::EXCLUDED;
                    return s;
                }
                if (zero_other_ranks_on_dim0 && bsh.kind != tp_split::NONE && bsh.dim == 0) {
                    s.absent = (r != 0);
                    return s;
                }
                if (bsh.kind == tp_split::NONE || bsh.dim != match_base_dim) {
                    return s; // NONE (replicated)
                }
                GGML_ASSERT((bsh.begin * num) % den == 0 && (bsh.count * num) % den == 0);
                s.kind     = bsh.kind;
                s.dim      = sub_dim;
                s.begin    = (bsh.begin * num) / den;
                s.count    = (bsh.count * num) / den;
                s.full_dim = sub_full_dim;
                for (const auto & sg : bsh.segs) {
                    GGML_ASSERT((sg.first * num) % den == 0 && (sg.second * num) % den == 0);
                    s.segs.push_back({ (sg.first * num) / den, (sg.second * num) / den });
                }
                return s;
            };
        };

        auto replicate_or_exclude_plan = [&](const std::function<tp_shard(int)> & base_plan) -> std::function<tp_shard(int)> {
            if (!base_plan) {
                return {};
            }
            return [=](int r) -> tp_shard {
                tp_shard s;
                if (base_plan(r).kind == tp_split::EXCLUDED) {
                    s.kind = tp_split::EXCLUDED;
                }
                return s;
            };
        };

        // Optional Tier-2 enhancements shared by LittleBit, Tequila, NextGen, and native 3D MoE linears:
        //   - <base>.lb.bias: KBVQ-MoE channel-wise affine bias correction (F32/F16 [d_out] or [d_out, n_expert])
        //   - <base>.lb.sparse_{row_ptr,col_idx,val}: SpQR / Apple Super-Weights sparse CSR residual
        //   - <base>.se_ids + <base>.se_weights: intra-layer Super-Expert mixed-precision dense bypass (3D stacks)
        //   - <base>.tucker.* / tucker_group.{g}.{proj}.*: 3D/4D cross-expert & cross-layer Tucker shared-subspace overlay
        auto load_tier2_enhancements = [&](
                const LLM_TN_IMPL & tn,
                const std::string & base,
                bool stack,
                int64_t d_in,
                int64_t d_out,
                int64_t n_expert,
                ggml_context * ctx,
                llama_littlebit_linear & lb,
                const std::function<tp_shard(int)> & base_plan = {},
                bool * needs_csr_shard_out = nullptr,
                bool * needs_ep_se_remap_out = nullptr) {
            const tp_shard bsh = base_plan ? base_plan(ml.tp->rank) : tp_shard{};
            const bool     is_ep = base_plan && ml.tp_active() && ml.tp->ep;
            if (ml.get_tensor_meta((base + ".lb.bias").c_str())) {
                // Under TP dim-1 (gate/up): bias [d_out, (n_expert)] splits dim 0 (d_out).
                // Under TP dim-0 (down): bias is added once after partial sum -> absent on workers (only rank 0 applies it).
                // Under EP dim-2 (n_expert): bias [d_out, n_expert] splits dim 1 (n_expert).
                std::function<tp_shard(int)> bias_plan;
                if (base_plan) {
                    if (is_ep && stack) {
                        bias_plan = derive_sub_plan(base_plan, 2, 1, 1, 1, n_expert);
                    } else {
                        bias_plan = derive_sub_plan(base_plan, 1, 0, 1, 1, d_out, /*zero_other_ranks_on_dim0=*/true);
                    }
                }
                if (stack) {
                    lb.bias = ml.create_tensor_with_plan(ctx, base + ".lb.bias", { d_out, n_expert }, 0, bias_plan);
                } else {
                    lb.bias = ml.create_tensor_with_plan(ctx, base + ".lb.bias", { d_out }, 0, bias_plan);
                }
                if (lb.bias) {
                    if (lb.bias->type != GGML_TYPE_F32 && lb.bias->type != GGML_TYPE_F16) {
                        throw std::runtime_error(format("littlebit: '%s.lb.bias' must be F32 or F16", base.c_str()));
                    }
                    // On TP dim-0 workers, bias is absent (1-row stub): detach so graph skips adding bias on workers
                    if (base_plan && !is_ep && bsh.kind != tp_split::NONE && bsh.dim == 0 && ml.tp->rank != 0) {
                        lb.bias = nullptr;
                    }
                }
            }
            if (const ggml_tensor * rp_meta = ml.get_tensor_meta((base + ".lb.sparse_row_ptr").c_str())) {
                const ggml_tensor * ci_meta = ml.get_tensor_meta((base + ".lb.sparse_col_idx").c_str());
                const ggml_tensor * vl_meta = ml.get_tensor_meta((base + ".lb.sparse_val").c_str());
                if (!ci_meta || !vl_meta) {
                    throw std::runtime_error(format("littlebit: '%s.lb.sparse_row_ptr' requires sparse_col_idx and sparse_val", base.c_str()));
                }
                if (ci_meta->ne[0] != vl_meta->ne[0]) {
                    throw std::runtime_error(format("littlebit: '%s' sparse_col_idx (%lld) != sparse_val (%lld)",
                            base.c_str(), (long long) ci_meta->ne[0], (long long) vl_meta->ne[0]));
                }
                const int64_t expected_rp = stack ? (d_out * n_expert + 1) : (d_out + 1);
                if (rp_meta->ne[0] != expected_rp) {
                    throw std::runtime_error(format("littlebit: '%s.lb.sparse_row_ptr' length %lld != expected %lld",
                            base.c_str(), (long long) rp_meta->ne[0], (long long) expected_rp));
                }
                auto rep_plan = replicate_or_exclude_plan(base_plan);
                lb.sparse_row_ptr = ml.create_tensor_with_plan(ctx, base + ".lb.sparse_row_ptr", { expected_rp },   0, rep_plan);
                lb.sparse_col_idx = ml.create_tensor_with_plan(ctx, base + ".lb.sparse_col_idx", { ci_meta->ne[0] }, 0, rep_plan);
                lb.sparse_val     = ml.create_tensor_with_plan(ctx, base + ".lb.sparse_val",     { vl_meta->ne[0] }, 0, rep_plan);
                if (lb.sparse_row_ptr) {
                    if (lb.sparse_row_ptr->type != GGML_TYPE_I32 || lb.sparse_col_idx->type != GGML_TYPE_I32 ||
                        (lb.sparse_val->type != GGML_TYPE_F16 && lb.sparse_val->type != GGML_TYPE_F32)) {
                        throw std::runtime_error(format("littlebit: '%s' sparse CSR tensors have wrong types (want I32/I32/F16|F32)", base.c_str()));
                    }
                    if (base_plan && bsh.kind != tp_split::NONE && bsh.kind != tp_split::EXCLUDED && needs_csr_shard_out) {
                        *needs_csr_shard_out = true;
                    }
                }
            }
            if (stack) {
                if (const ggml_tensor * se_ids_meta = ml.get_tensor_meta((base + ".se_ids").c_str())) {
                    ggml_tensor * se_w_meta = ml.get_tensor_meta((base + ".se_weights").c_str());
                    if (!se_w_meta) {
                        throw std::runtime_error(format("littlebit: '%s.se_ids' requires '%s.se_weights'", base.c_str(), base.c_str()));
                    }
                    const int64_t n_se = se_ids_meta->ne[0];
                    if (n_se <= 0 || n_se > n_expert || se_ids_meta->ne[1] != 1 || se_ids_meta->ne[2] != 1) {
                        throw std::runtime_error(format("littlebit: '%s.se_ids' has invalid count %lld (n_expert=%lld)",
                                base.c_str(), (long long) n_se, (long long) n_expert));
                    }
                    auto rep_plan = replicate_or_exclude_plan(base_plan);
                    lb.se_ids = ml.create_tensor_with_plan(ctx, base + ".se_ids", { n_se }, 0, rep_plan);
                    if (lb.se_ids && lb.se_ids->type != GGML_TYPE_I32) {
                        throw std::runtime_error(format("littlebit: '%s.se_ids' must be I32", base.c_str()));
                    }
                    buft_list_t * se_buft_list = layer_buft_list(tn);
                    ggml_backend_buffer_type_t se_buft = llama_model_loader::select_weight_buft(hparams, se_w_meta, nullptr, GGML_OP_MUL_MAT_ID, se_buft_list);
                    if (!se_buft) {
                        throw std::runtime_error(format("littlebit: no compatible buffer type for '%s.se_weights'", base.c_str()));
                    }
                    auto * se_dev = ggml_backend_buft_get_device(se_buft);
                    if (ml.use_mmap && se_dev && se_buft == ggml_backend_dev_host_buffer_type(se_dev)) {
                        auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                        if (!cpu_dev) {
                            throw std::runtime_error("no CPU backend found");
                        }
                        se_buft = ggml_backend_dev_buffer_type(cpu_dev);
                    }
                    ggml_context * se_ctx = ml.ctx_for_buft(hparams, se_buft);
                    // Under TP: se_weights [d_in, d_out, n_se] shards on dim 0 (down) or dim 1 (gate/up) identically to base.
                    // Under EP: load replicated and compact to owned super-experts post-load.
                    std::function<tp_shard(int)> se_w_plan;
                    if (base_plan) {
                        if (is_ep) {
                            se_w_plan = rep_plan;
                        } else if (bsh.kind != tp_split::NONE && bsh.kind != tp_split::EXCLUDED && (bsh.dim == 0 || bsh.dim == 1)) {
                            se_w_plan = derive_sub_plan(base_plan, bsh.dim, bsh.dim, 1, 1, bsh.dim == 0 ? d_in : d_out);
                        } else {
                            se_w_plan = rep_plan;
                        }
                    }
                    lb.se_weights = ml.create_tensor_with_plan(se_ctx, base + ".se_weights", { d_in, d_out, n_se }, 0, se_w_plan);
                    if (lb.se_ids && lb.se_weights && is_ep && needs_ep_se_remap_out) {
                        *needs_ep_se_remap_out = true;
                    }
                }

                // Optional 3D/4D Cross-Expert & Cross-Layer Tucker Shared-Subspace Overlay:
                // Triggered when per-layer `<base>.tucker.core` or `<base>.tucker.u_e` exists, or when
                // standalone/4D shared `tucker_group.{g}.{proj}.*` tensors exist for this layer.
                std::string u_in_name, u_out_name, core_name;
                bool u_in_shared = false, u_out_shared = false, core_shared = false;
                ggml_tensor * ue_meta   = ml.get_tensor_meta((base + ".tucker.u_e").c_str());
                ggml_tensor * core_meta = tucker_resolve_meta(tn, base, "core", core_name, core_shared);
                if (core_meta) {
                    if (base_plan && ml.tp_active() && ml.tp->n_ranks > 1) {
                        const tp_shard bsh = base_plan(ml.tp->rank);
                        if (bsh.kind != tp_split::NONE && bsh.kind != tp_split::EXCLUDED) {
                            throw std::runtime_error(format("tucker: '%s' does not yet support active TP/EP sharding", base.c_str()));
                        }
                    }
                    ggml_tensor * u_in_meta  = tucker_resolve_meta(tn, base, "u_in",  u_in_name,  u_in_shared);
                    ggml_tensor * u_out_meta = tucker_resolve_meta(tn, base, "u_out", u_out_name, u_out_shared);
                    if (!u_in_meta || !u_out_meta) {
                        throw std::runtime_error(format("tucker: '%s' has core '%s' but is missing u_in or u_out",
                                base.c_str(), core_name.c_str()));
                    }
                    const int64_t r_in  = core_meta->ne[0];
                    const int64_t r_out = core_meta->ne[1];
                    const int64_t r_e   = core_meta->ne[2];
                    if (r_in <= 0 || r_out <= 0 || r_e <= 0) {
                        throw std::runtime_error(format("tucker: '%s' invalid core shape [%lld,%lld,%lld]",
                                core_name.c_str(), (long long) r_in, (long long) r_out, (long long) r_e));
                    }
                    if (u_in_meta->ne[0] != d_in || u_in_meta->ne[1] != r_in || u_in_meta->ne[2] != 1) {
                        throw std::runtime_error(format("tucker: '%s' shape [%lld,%lld] != expected [%lld,%lld]",
                                u_in_name.c_str(), (long long) u_in_meta->ne[0], (long long) u_in_meta->ne[1],
                                (long long) d_in, (long long) r_in));
                    }
                    if (u_out_meta->ne[0] != r_out || u_out_meta->ne[1] != d_out || u_out_meta->ne[2] != 1) {
                        throw std::runtime_error(format("tucker: '%s' shape [%lld,%lld] != expected [%lld,%lld]",
                                u_out_name.c_str(), (long long) u_out_meta->ne[0], (long long) u_out_meta->ne[1],
                                (long long) r_out, (long long) d_out));
                    }
                    if (ue_meta) {
                        if (ue_meta->ne[0] != r_e || ue_meta->ne[1] != n_expert || ue_meta->ne[2] != 1) {
                            throw std::runtime_error(format("tucker: '%s.tucker.u_e' shape [%lld,%lld] != expected [%lld,%lld]",
                                    base.c_str(), (long long) ue_meta->ne[0], (long long) ue_meta->ne[1],
                                    (long long) r_e, (long long) n_expert));
                        }
                        if (ue_meta->type != GGML_TYPE_F32 && ue_meta->type != GGML_TYPE_F16) {
                            throw std::runtime_error(format("tucker: '%s.tucker.u_e' must be F32 or F16", base.c_str()));
                        }
                        lb.tucker.u_e = ml.create_tensor(ctx, base + ".tucker.u_e", { r_e, n_expert }, 0);
                    } else if (r_e != n_expert) {
                        throw std::runtime_error(format("tucker: '%s' core ne[2]=%lld != n_expert=%lld without '%s.tucker.u_e'",
                                core_name.c_str(), (long long) r_e, (long long) n_expert, base.c_str()));
                    }
                    const ggml_op core_op = ue_meta ? GGML_OP_MUL_MAT : GGML_OP_MUL_MAT_ID;
                    lb.tucker.u_in  = tucker_create_weight(tn, u_in_name,  u_in_meta,  GGML_OP_MUL_MAT, { d_in, r_in },       u_in_shared);
                    lb.tucker.u_out = tucker_create_weight(tn, u_out_name, u_out_meta, GGML_OP_MUL_MAT, { r_out, d_out },     u_out_shared);
                    lb.tucker.core  = tucker_create_weight(tn, core_name,  core_meta,  core_op,         { r_in, r_out, r_e }, core_shared, /*forbid_cpu_extra=*/true);
                    lb.tucker.d_in  = d_in;
                    lb.tucker.d_out = d_out;
                    if (ggml_tensor * sc_meta = ml.get_tensor_meta((base + ".tucker.scale").c_str())) {
                        if (sc_meta->ne[0] != n_expert || sc_meta->ne[1] != 1) {
                            throw std::runtime_error(format("tucker: '%s.tucker.scale' length %lld != n_expert=%lld",
                                    base.c_str(), (long long) sc_meta->ne[0], (long long) n_expert));
                        }
                        if (sc_meta->type != GGML_TYPE_F32 && sc_meta->type != GGML_TYPE_F16) {
                            throw std::runtime_error(format("tucker: '%s.tucker.scale' must be F32 or F16", base.c_str()));
                        }
                        lb.tucker.scale = ml.create_tensor(ctx, base + ".tucker.scale", { n_expert }, 0);
                    }
                } else if (ue_meta) {
                    throw std::runtime_error(format("tucker: '%s.tucker.u_e' found without matching core tensor", base.c_str()));
                }
            }
            if (const ggml_tensor * pl_meta = ml.get_tensor_meta((base + ".fq.pl").c_str())) {
                if (base_plan && ml.tp_active() && ml.tp->n_ranks > 1 && !ml.tp->ep) {
                    const tp_shard bsh = base_plan(ml.tp->rank);
                    if (bsh.kind != tp_split::NONE && bsh.kind != tp_split::EXCLUDED && bsh.dim == 0) {
                        throw std::runtime_error(format("flatquant: '%s' cannot be combined with TP dim-0 (input) sharding", base.c_str()));
                    }
                }
                const ggml_tensor * pr_meta = ml.get_tensor_meta((base + ".fq.pr").c_str());
                if (!pr_meta) {
                    throw std::runtime_error(format("flatquant: '%s.fq.pl' requires '%s.fq.pr'", base.c_str(), base.c_str()));
                }
                const int64_t d_l = pl_meta->ne[0];
                const int64_t d_r = pr_meta->ne[0];
                if (d_l <= 0 || d_r <= 0 || pl_meta->ne[1] != d_l || pr_meta->ne[1] != d_r || d_l * d_r != d_in) {
                    throw std::runtime_error(format("flatquant: '%s' invalid Kronecker factors (%lldx%lld, %lldx%lld) for d_in=%lld",
                            base.c_str(), (long long) pl_meta->ne[0], (long long) pl_meta->ne[1],
                            (long long) pr_meta->ne[0], (long long) pr_meta->ne[1], (long long) d_in));
                }
                const auto fq_plan = replicate_or_exclude_plan(base_plan);
                lb.flatquant.pl = ml.create_tensor_with_plan(ctx, base + ".fq.pl", { d_l, d_l }, 0, fq_plan);
                lb.flatquant.pr = ml.create_tensor_with_plan(ctx, base + ".fq.pr", { d_r, d_r }, 0, fq_plan);
                if (lb.flatquant.pl && lb.flatquant.pr) {
                    if (lb.flatquant.pl->type != GGML_TYPE_F32 || lb.flatquant.pr->type != GGML_TYPE_F32) {
                        throw std::runtime_error(format("flatquant: '%s.fq.pl' and '.fq.pr' must be F32", base.c_str()));
                    }
                    if (ml.get_tensor_meta((base + ".ost.scale").c_str())) {
                        lb.flatquant.ost_scale = ml.create_tensor_with_plan(ctx, base + ".ost.scale", { d_in }, 0, fq_plan);
                        if (lb.flatquant.ost_scale && lb.flatquant.ost_scale->type != GGML_TYPE_F32) {
                            throw std::runtime_error(format("flatquant: '%s.ost.scale' must be F32", base.c_str()));
                        }
                    }
                    if (ml.get_tensor_meta((base + ".ost.pre_scale").c_str())) {
                        lb.flatquant.ost_pre_scale = ml.create_tensor_with_plan(ctx, base + ".ost.pre_scale", { d_in }, 0, fq_plan);
                        if (lb.flatquant.ost_pre_scale && lb.flatquant.ost_pre_scale->type != GGML_TYPE_F32) {
                            throw std::runtime_error(format("flatquant: '%s.ost.pre_scale' must be F32", base.c_str()));
                        }
                    }
                }
            }
        };

        // Creates the factor tensors of one LittleBit linear and returns the shape-only placeholder for the dense weight
        // (null when the file has no factors for it). The placeholder lives in littlebit_ctx, which is never allocated:
        // the graph builder only uses it as the key of the factor table (build_lora_mm), so the dense matrix costs nothing.
        auto create_littlebit_linear = [&](const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne) -> ggml_tensor * {
            const std::string base = tn.str();
            ggml_tensor * l_meta = ml.get_tensor_meta((base + ".lb.l").c_str());
            if (!l_meta) {
                return nullptr;
            }
            if (ne.size() != 2 && ne.size() != 3) {
                throw std::runtime_error(format("littlebit: '%s' is neither a 2D linear nor a 3D expert stack", base.c_str()));
            }
            // expert stack (MoE): every factor tensor gets a trailing expert dimension, the placeholder is [d_in, d_out, n_expert]
            const bool    stack    = ne.size() == 3;
            const int64_t d_in     = *ne.begin(), d_out = *(ne.begin() + 1);
            const int64_t n_expert = stack ? *(ne.begin() + 2) : 1;
            ggml_backend_buffer_type_t buft = littlebit_buft(tn, l_meta);
            ggml_context * ctx = ml.ctx_for_buft(hparams, buft);

            auto make_path = [&](const std::string & prefix, bool required, int64_t stack_slices, llama_littlebit_path & p) {
                const ggml_tensor * lm = ml.get_tensor_meta((prefix + ".l").c_str());
                if (!lm) {
                    if (required) {
                        throw std::runtime_error(format("littlebit: missing tensor '%s.l'", prefix.c_str()));
                    }
                    return;
                }
                const int64_t r  = lm->ne[0];
                const int64_t rb = (r + 7) / 8;
                if (stack_slices > 0) {
                    if (lm->ne[1] != stack_slices || lm->ne[2] != 1) {
                        throw std::runtime_error(format("littlebit: '%s.l' has %lld slices, expected %lld",
                                prefix.c_str(), (long long) lm->ne[1], (long long) stack_slices));
                    }
                    p.u = ml.create_tensor(ctx, prefix + ".u_sign", { rb, d_out, stack_slices }, 0);
                    p.v = ml.create_tensor(ctx, prefix + ".v_sign", { rb, d_in,  stack_slices }, 0);
                    p.h = ml.create_tensor(ctx, prefix + ".h",      { d_out,     stack_slices }, 0);
                    p.g = ml.create_tensor(ctx, prefix + ".g",      { d_in,      stack_slices }, 0);
                    p.l = ml.create_tensor(ctx, prefix + ".l",      { r,         stack_slices }, 0);
                } else {
                    p.u = ml.create_tensor(ctx, prefix + ".u_sign", { rb, d_out }, 0);
                    p.v = ml.create_tensor(ctx, prefix + ".v_sign", { rb, d_in  }, 0);
                    p.h = ml.create_tensor(ctx, prefix + ".h",      { d_out    }, 0);
                    p.g = ml.create_tensor(ctx, prefix + ".g",      { d_in     }, 0);
                    p.l = ml.create_tensor(ctx, prefix + ".l",      { r        }, 0);
                }
                if (p.u->type != GGML_TYPE_I8 || p.v->type != GGML_TYPE_I8 ||
                    p.h->type != GGML_TYPE_F16 || p.g->type != GGML_TYPE_F16 || p.l->type != GGML_TYPE_F16) {
                    throw std::runtime_error(format("littlebit: '%s' factors have the wrong types (want I8 signs, F16 scales)", prefix.c_str()));
                }
            };
            llama_littlebit_linear lb;
            make_path(base + ".lb", true, stack ? n_expert : 0, lb.primary);
            make_path(base + ".lb_res", false, stack ? n_expert : 0, lb.residual);
            if (stack) {
                const ggml_tensor * gmeta = ml.get_tensor_meta((base + ".lb_shared.group_ids").c_str());
                if (gmeta) {
                    const ggml_tensor * sh_l = ml.get_tensor_meta((base + ".lb_shared.l").c_str());
                    if (!sh_l || sh_l->ne[1] <= 0) {
                        throw std::runtime_error(format("littlebit: '%s.lb_shared.group_ids' requires stacked '%s.lb_shared.l' [r, K]",
                                base.c_str(), base.c_str()));
                    }
                    make_path(base + ".lb_shared", true, sh_l->ne[1], lb.shared);
                    lb.shared_group_ids = ml.create_tensor(ctx, base + ".lb_shared.group_ids", { n_expert }, 0);
                    if (lb.shared_group_ids->type != GGML_TYPE_I32) {
                        throw std::runtime_error(format("littlebit: '%s.lb_shared.group_ids' must be I32", base.c_str()));
                    }
                } else {
                    make_path(base + ".lb_shared", false, 0, lb.shared);
                }
                if (lb.shared.u) {
                    lb.shared_alpha = ml.create_tensor(ctx, base + ".lb_shared.alpha", { n_expert }, 0);
                    if (lb.shared_alpha->type != GGML_TYPE_F32 && lb.shared_alpha->type != GGML_TYPE_F16) {
                        throw std::runtime_error(format("littlebit: '%s.lb_shared.alpha' must be F32 or F16", base.c_str()));
                    }
                }
            }
            load_tier2_enhancements(tn, base, stack, d_in, d_out, n_expert, ctx, lb);
            // activation precision of the student (W1Ax): optional key, absent = 16 (format.md, "Activation bits")
            if (const int kid = gguf_find_key(ml.metadata, "littlebit.act_bits"); kid >= 0) {
                const uint32_t ab = gguf_get_val_u32(ml.metadata, kid);
                if (ab != 16 && ab != 8 && ab != 6 && ab != 4) {
                    throw std::runtime_error(format("littlebit: littlebit.act_bits = %u is not one of 16, 8, 6, 4", ab));
                }
                if (stack && ab != 16) {
                    throw std::runtime_error("littlebit: littlebit.act_bits < 16 is not supported for expert stacks (MoE)");
                }
                lb.act_bits = (int) ab;
                // R1: int32 accumulation must not overflow for this linear (rows x max|q| < 2^31)
                for (const auto * path : { &lb.primary, &lb.residual }) {
                    if (path->u && path->v && !ggml_littlebit_act_overflow_ok(path->u->ne[0], path->v->ne[1], (int) ab)) {
                        throw std::runtime_error(format("littlebit: '%s' is too large for the int32 accumulators at act bits %u", base.c_str(), ab));
                    }
                }
            }

            if (!littlebit_ctx) {
                // room for every linear of every layer (attention, FFN and the MoE / shared-expert variants), no data
                ggml_init_params ip = { ggml_tensor_overhead() * (size_t) (hparams.n_layer() * 32 + 64), nullptr, /*no_alloc =*/ true };
                littlebit_ctx.reset(ggml_init(ip));
                GGML_ASSERT(littlebit_ctx);
            }
            ggml_tensor * ph = stack ? ggml_new_tensor_3d(littlebit_ctx.get(), GGML_TYPE_F16, d_in, d_out, n_expert)
                                     : ggml_new_tensor_2d(littlebit_ctx.get(), GGML_TYPE_F16, d_in, d_out);
            ggml_set_name(ph, base.c_str());
            littlebit.emplace(ph, lb);
            return ph;
        };

        // Creates the tensors of a Tequila 1.58-bit (TQ1_58) linear or MoE expert stack and registers it in the
        // placeholder map (coexists seamlessly with LittleBit, IQ2_XXS, Q4_K, Q6_K, F16 in ParetoQ hybrid GGUFs).
        auto create_tequila_linear = [&](const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne) -> ggml_tensor * {
            const std::string base = tn.str();
            ggml_tensor * p_meta = ml.get_tensor_meta((base + ".tq158.packed").c_str());
            if (!p_meta) {
                return nullptr;
            }
            if (ne.size() != 2 && ne.size() != 3) {
                throw std::runtime_error(format("tequila: '%s' is neither a 2D linear nor a 3D expert stack", base.c_str()));
            }
            const bool    stack    = ne.size() == 3;
            const int64_t d_in     = *ne.begin(), d_out = *(ne.begin() + 1);
            const int64_t n_expert = stack ? *(ne.begin() + 2) : 1;

            int64_t tq_d_in = d_in;
            int kd = gguf_find_key(ml.metadata, ("tequila." + base + ".d_in").c_str());
            if (kd < 0) {
                kd = gguf_find_key(ml.metadata, ("tequila.d_in." + base).c_str());
            }
            if (kd >= 0) {
                const enum gguf_type kt = gguf_get_kv_type(ml.metadata, kd);
                if (kt == GGUF_TYPE_UINT32) {
                    tq_d_in = (int64_t) gguf_get_val_u32(ml.metadata, kd);
                } else if (kt == GGUF_TYPE_INT32) {
                    tq_d_in = (int64_t) gguf_get_val_i32(ml.metadata, kd);
                } else if (kt == GGUF_TYPE_UINT64) {
                    const uint64_t v = gguf_get_val_u64(ml.metadata, kd);
                    if (v > (uint64_t) INT64_MAX) {
                        throw std::runtime_error(format("tequila: '%s' metadata d_in overflows int64", base.c_str()));
                    }
                    tq_d_in = (int64_t) v;
                } else if (kt == GGUF_TYPE_INT64) {
                    tq_d_in = gguf_get_val_i64(ml.metadata, kd);
                } else {
                    throw std::runtime_error(format("tequila: '%s' metadata d_in has non-integer GGUF type %d", base.c_str(), (int) kt));
                }
                if (tq_d_in != d_in) {
                    throw std::runtime_error(format("tequila: '%s' metadata d_in=%lld != expected %lld",
                            base.c_str(), (long long) tq_d_in, (long long) d_in));
                }
            }
            const int64_t packed_cols = (tq_d_in + 4) / 5;
            ggml_tensor * s_meta = ml.get_tensor_meta((base + ".tq158.scales").c_str());
            if (!s_meta) {
                throw std::runtime_error(format("tequila: missing tensor '%s.tq158.scales'", base.c_str()));
            }
            if (s_meta->ne[0] != 1 && s_meta->ne[0] != d_out) {
                throw std::runtime_error(format("tequila: '%s.tq158.scales' ne[0]=%lld must be 1 or d_out=%lld",
                        base.c_str(), (long long) s_meta->ne[0], (long long) d_out));
            }
            if (stack && s_meta->ne[1] != n_expert) {
                throw std::runtime_error(format("tequila: '%s.tq158.scales' ne[1]=%lld != n_expert=%lld",
                        base.c_str(), (long long) s_meta->ne[1], (long long) n_expert));
            }
            ggml_backend_buffer_type_t buft = littlebit_buft(tn, s_meta);
            ggml_context * ctx = ml.ctx_for_buft(hparams, buft);

            llama_littlebit_linear lb;
            auto & tq = lb.tequila;
            tq.d_in = tq_d_in;
            const int64_t s_ne0 = s_meta->ne[0];
            if (stack) {
                tq.packed = ml.create_tensor(ctx, base + ".tq158.packed", { packed_cols, d_out, n_expert }, 0);
                tq.scales = ml.create_tensor(ctx, base + ".tq158.scales", { s_ne0, n_expert }, 0);
                if (ml.get_tensor_meta((base + ".tq158.bias").c_str())) {
                    tq.bias = ml.create_tensor(ctx, base + ".tq158.bias", { d_out, n_expert }, 0);
                }
            } else {
                tq.packed = ml.create_tensor(ctx, base + ".tq158.packed", { packed_cols, d_out }, 0);
                tq.scales = ml.create_tensor(ctx, base + ".tq158.scales", { s_ne0 }, 0);
                if (ml.get_tensor_meta((base + ".tq158.bias").c_str())) {
                    tq.bias = ml.create_tensor(ctx, base + ".tq158.bias", { d_out }, 0);
                }
            }
            if (tq.packed->type != GGML_TYPE_I8) {
                throw std::runtime_error(format("tequila: '%s.tq158.packed' must be I8", base.c_str()));
            }
            if (tq.scales->type != GGML_TYPE_F16 && tq.scales->type != GGML_TYPE_F32) {
                throw std::runtime_error(format("tequila: '%s.tq158.scales' must be F16 or F32", base.c_str()));
            }
            if (tq.bias && tq.bias->type != GGML_TYPE_F32 && tq.bias->type != GGML_TYPE_F16) {
                throw std::runtime_error(format("tequila: '%s.tq158.bias' must be F32 or F16", base.c_str()));
            }

            load_tier2_enhancements(tn, base, stack, d_in, d_out, n_expert, ctx, lb);

            if (!littlebit_ctx) {
                ggml_init_params ip = { ggml_tensor_overhead() * (size_t) (hparams.n_layer() * 32 + 64), nullptr, /*no_alloc =*/ true };
                littlebit_ctx.reset(ggml_init(ip));
                GGML_ASSERT(littlebit_ctx);
            }
            ggml_tensor * ph = stack ? ggml_new_tensor_3d(littlebit_ctx.get(), GGML_TYPE_F16, d_in, d_out, n_expert)
                                     : ggml_new_tensor_2d(littlebit_ctx.get(), GGML_TYPE_F16, d_in, d_out);
            ggml_set_name(ph, base.c_str());
            littlebit.emplace(ph, lb);
            return ph;
        };

        auto load_svdquant_branch = [&](const std::string & base,
                                        const std::string & meta_prefix,
                                        bool stack, int64_t d_in, int64_t d_out, int64_t n_expert,
                                        ggml_context * ctx,
                                        ggml_tensor *& l1_out, ggml_tensor *& l2_out, int32_t & rank_out,
                                        const std::function<tp_shard(int)> & base_plan = {}) {
            ggml_tensor * l1_meta = ml.get_tensor_meta((base + ".svdq.l1").c_str());
            ggml_tensor * l2_meta = ml.get_tensor_meta((base + ".svdq.l2").c_str());
            const int64_t meta_rank = read_gguf_int_opt(meta_prefix + "." + base + ".rank", -1);
            if ((l1_meta == nullptr) != (l2_meta == nullptr)) {
                throw std::runtime_error(format("%s: '%s.svdq.l1' and '%s.svdq.l2' must both be present",
                        meta_prefix.c_str(), base.c_str(), base.c_str()));
            }
            if (!l1_meta) {
                if (meta_rank > 0) {
                    throw std::runtime_error(format("%s: '%s' metadata rank=%lld but missing '%s.svdq.l1/.l2'",
                            meta_prefix.c_str(), base.c_str(), (long long) meta_rank, base.c_str()));
                }
                l1_out   = nullptr;
                l2_out   = nullptr;
                rank_out = 0;
                return;
            }
            const int64_t r = l1_meta->ne[0];
            if (r <= 0 || r > INT32_MAX) {
                throw std::runtime_error(format("%s: '%s.svdq.l1' has invalid rank %lld",
                        meta_prefix.c_str(), base.c_str(), (long long) r));
            }
            if (meta_rank >= 0 && meta_rank != r) {
                throw std::runtime_error(format("%s: '%s' metadata rank=%lld != svdq.l1 ne[0]=%lld",
                        meta_prefix.c_str(), base.c_str(), (long long) meta_rank, (long long) r));
            }
            // TP dim-1: l1 [r, d_out, (E)] splits dim 1, l2 [d_in, r, (E)] replicated.
            // TP dim-0: l1 replicated, l2 splits dim 0.
            // EP dim-2: both split dim 2.
            std::function<tp_shard(int)> l1_plan, l2_plan;
            if (base_plan) {
                const bool is_ep = ml.tp_active() && ml.tp->ep;
                if (is_ep && stack) {
                    l1_plan = derive_sub_plan(base_plan, 2, 2, 1, 1, n_expert);
                    l2_plan = derive_sub_plan(base_plan, 2, 2, 1, 1, n_expert);
                } else {
                    l1_plan = derive_sub_plan(base_plan, 1, 1, 1, 1, d_out);
                    l2_plan = derive_sub_plan(base_plan, 0, 0, 1, 1, d_in);
                }
            }
            if (stack) {
                l1_out = ml.create_tensor_with_plan(ctx, base + ".svdq.l1", { r, d_out, n_expert }, 0, l1_plan);
                l2_out = ml.create_tensor_with_plan(ctx, base + ".svdq.l2", { d_in, r, n_expert }, 0, l2_plan);
            } else {
                l1_out = ml.create_tensor_with_plan(ctx, base + ".svdq.l1", { r, d_out }, 0, l1_plan);
                l2_out = ml.create_tensor_with_plan(ctx, base + ".svdq.l2", { d_in, r }, 0, l2_plan);
            }
            if (l1_out && (l1_out->type != GGML_TYPE_F16 || l2_out->type != GGML_TYPE_F16)) {
                throw std::runtime_error(format("%s: '%s.svdq.l1/.l2' must be F16", meta_prefix.c_str(), base.c_str()));
            }
            rank_out = l1_out ? (int32_t) r : 0;
        };

        auto register_littlebit_placeholder = [&](const std::string & base, bool stack,
                                                  int64_t d_in, int64_t d_out, int64_t n_expert,
                                                  const llama_littlebit_linear & lb) -> ggml_tensor * {
            if (!littlebit_ctx) {
                ggml_init_params ip = { ggml_tensor_overhead() * (size_t) (hparams.n_layer() * 32 + 64), nullptr, /*no_alloc =*/ true };
                littlebit_ctx.reset(ggml_init(ip));
                GGML_ASSERT(littlebit_ctx);
            }
            ggml_tensor * ph = stack ? ggml_new_tensor_3d(littlebit_ctx.get(), GGML_TYPE_F16, d_in, d_out, n_expert)
                                     : ggml_new_tensor_2d(littlebit_ctx.get(), GGML_TYPE_F16, d_in, d_out);
            ggml_set_name(ph, base.c_str());
            littlebit.emplace(ph, lb);
            return ph;
        };

        // Creates the tensors of a BITCOS (~1.48 bpw) zero-density ternary linear or MoE expert stack and
        // registers it in the placeholder map (supports folded bias, SpQR CSR residual, and Super-Expert bypass).
        auto create_bitcos_linear = [&](const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne) -> ggml_tensor * {
            const std::string base = tn.str();
            ggml_tensor * bm_meta = ml.get_tensor_meta((base + ".bitcos.bitmap").c_str());
            if (!bm_meta) {
                return nullptr;
            }
            if (ne.size() != 2 && ne.size() != 3) {
                throw std::runtime_error(format("bitcos: '%s' is neither a 2D linear nor a 3D expert stack", base.c_str()));
            }
            const bool    stack    = ne.size() == 3;
            const int64_t d_in     = *ne.begin(), d_out = *(ne.begin() + 1);
            const int64_t n_expert = stack ? *(ne.begin() + 2) : 1;

            int64_t bc_d_in = d_in;
            const std::string d_in_keys[] = {
                "bitcos.d_in." + base,
                "bitcos." + base + ".d_in",
                "tequila.d_in." + base,
                "tequila." + base + ".d_in",
            };
            for (const auto & key : d_in_keys) {
                if (gguf_find_key(ml.metadata, key.c_str()) >= 0) {
                    bc_d_in = read_gguf_int_opt(key, d_in);
                    break;
                }
            }
            if (bc_d_in != d_in) {
                throw std::runtime_error(format("bitcos: '%s' metadata d_in=%lld != expected %lld",
                        base.c_str(), (long long) bc_d_in, (long long) d_in));
            }
            const int64_t bm_row_bytes = (bc_d_in + 7) / 8;
            if (bm_meta->ne[0] != bm_row_bytes || bm_meta->ne[1] != d_out ||
                (stack ? bm_meta->ne[2] != n_expert : bm_meta->ne[2] != 1)) {
                throw std::runtime_error(format("bitcos: '%s.bitcos.bitmap' shape [%lld,%lld,%lld] != expected [%lld,%lld,%lld]",
                        base.c_str(),
                        (long long) bm_meta->ne[0], (long long) bm_meta->ne[1], (long long) bm_meta->ne[2],
                        (long long) bm_row_bytes, (long long) d_out, (long long) n_expert));
            }

            ggml_tensor * sg_meta = ml.get_tensor_meta((base + ".bitcos.signs").c_str());
            const int64_t max_sign_bytes = std::max<int64_t>(1, (d_out * n_expert * bc_d_in + 7) / 8);
            if (!sg_meta || sg_meta->ne[0] < 1 || sg_meta->ne[0] > max_sign_bytes) {
                throw std::runtime_error(format("bitcos: invalid tensor '%s.bitcos.signs' length %lld (expected 1..%lld)",
                        base.c_str(), sg_meta ? (long long) sg_meta->ne[0] : -1LL, (long long) max_sign_bytes));
            }
            ggml_tensor * off_meta = ml.get_tensor_meta((base + ".bitcos.row_nz_off").c_str());
            const int64_t expected_off = d_out * n_expert + 1;
            if (!off_meta || off_meta->ne[0] != expected_off) {
                throw std::runtime_error(format("bitcos: '%s.bitcos.row_nz_off' length %lld != expected %lld",
                        base.c_str(), off_meta ? (long long) off_meta->ne[0] : -1LL, (long long) expected_off));
            }
            ggml_tensor * s_meta = ml.get_tensor_meta((base + ".bitcos.scales").c_str());
            if (!s_meta) {
                throw std::runtime_error(format("bitcos: missing tensor '%s.bitcos.scales'", base.c_str()));
            }
            if (s_meta->ne[0] != 1 && s_meta->ne[0] != d_out) {
                throw std::runtime_error(format("bitcos: '%s.bitcos.scales' ne[0]=%lld must be 1 or d_out=%lld",
                        base.c_str(), (long long) s_meta->ne[0], (long long) d_out));
            }
            if (stack && s_meta->ne[1] != n_expert) {
                throw std::runtime_error(format("bitcos: '%s.bitcos.scales' ne[1]=%lld != n_expert=%lld",
                        base.c_str(), (long long) s_meta->ne[1], (long long) n_expert));
            }

            ggml_backend_buffer_type_t buft = littlebit_buft(tn, s_meta);
            ggml_context * ctx = ml.ctx_for_buft(hparams, buft);

            llama_littlebit_linear lb;
            auto & tq = lb.tequila;
            tq.d_in = bc_d_in;
            const int64_t s_ne0 = s_meta->ne[0];
            if (stack) {
                tq.bitcos_bitmap = ml.create_tensor(ctx, base + ".bitcos.bitmap", { bm_row_bytes, d_out, n_expert }, 0);
                tq.bitcos_scales = ml.create_tensor(ctx, base + ".bitcos.scales", { s_ne0, n_expert }, 0);
                if (ml.get_tensor_meta((base + ".bitcos.bias").c_str())) {
                    tq.bitcos_bias = ml.create_tensor(ctx, base + ".bitcos.bias", { d_out, n_expert }, 0);
                }
            } else {
                tq.bitcos_bitmap = ml.create_tensor(ctx, base + ".bitcos.bitmap", { bm_row_bytes, d_out }, 0);
                tq.bitcos_scales = ml.create_tensor(ctx, base + ".bitcos.scales", { s_ne0 }, 0);
                if (ml.get_tensor_meta((base + ".bitcos.bias").c_str())) {
                    tq.bitcos_bias = ml.create_tensor(ctx, base + ".bitcos.bias", { d_out }, 0);
                }
            }
            tq.bitcos_signs      = ml.create_tensor(ctx, base + ".bitcos.signs",      { sg_meta->ne[0] }, 0);
            tq.bitcos_row_nz_off = ml.create_tensor(ctx, base + ".bitcos.row_nz_off", { expected_off },   0);

            if (tq.bitcos_bitmap->type != GGML_TYPE_I8 || tq.bitcos_signs->type != GGML_TYPE_I8) {
                throw std::runtime_error(format("bitcos: '%s.bitcos.{bitmap,signs}' must be I8", base.c_str()));
            }
            if (tq.bitcos_row_nz_off->type != GGML_TYPE_I32) {
                throw std::runtime_error(format("bitcos: '%s.bitcos.row_nz_off' must be I32", base.c_str()));
            }
            if (tq.bitcos_scales->type != GGML_TYPE_F16 && tq.bitcos_scales->type != GGML_TYPE_F32) {
                throw std::runtime_error(format("bitcos: '%s.bitcos.scales' must be F16 or F32", base.c_str()));
            }
            if (tq.bitcos_bias && tq.bitcos_bias->type != GGML_TYPE_F32 && tq.bitcos_bias->type != GGML_TYPE_F16) {
                throw std::runtime_error(format("bitcos: '%s.bitcos.bias' must be F32 or F16", base.c_str()));
            }

            load_tier2_enhancements(tn, base, stack, d_in, d_out, n_expert, ctx, lb);
            return register_littlebit_placeholder(base, stack, d_in, d_out, n_expert, lb);
        };

        // NestQuant 8D Gosset E8 nested lattice linear / MoE stack: "<name>.e8.{codes,scales}" (+ optional "<name>.svdq.{l1,l2}")
        auto create_nestquant_e8_linear = [&](const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne) -> ggml_tensor * {
            const std::string base = tn.str();
            ggml_tensor * c_meta = ml.get_tensor_meta((base + ".e8.codes").c_str());
            if (!c_meta) {
                return nullptr;
            }
            if (ne.size() != 2 && ne.size() != 3) {
                throw std::runtime_error(format("nestquant: '%s' is neither a 2D linear nor a 3D expert stack", base.c_str()));
            }
            const bool    stack    = ne.size() == 3;
            const int64_t d_in     = *ne.begin(), d_out = *(ne.begin() + 1);
            const int64_t n_expert = stack ? *(ne.begin() + 2) : 1;
            if (d_in <= 0 || (d_in % 8) != 0) {
                throw std::runtime_error(format("nestquant: '%s' d_in=%lld must be a positive multiple of 8", base.c_str(), (long long) d_in));
            }
            ggml_tensor * s_meta = ml.get_tensor_meta((base + ".e8.scales").c_str());
            if (!s_meta || s_meta->ne[0] <= 0 || (d_in % s_meta->ne[0]) != 0) {
                throw std::runtime_error(format("nestquant: missing or invalid tensor '%s.e8.scales'", base.c_str()));
            }

            const int64_t q_def = (c_meta->type == GGML_TYPE_I8) ? 2 : 4;
            const int64_t q_val = read_gguf_int_opt("nestquant." + base + ".q", q_def);
            if (q_val != 2 && q_val != 3 && q_val != 4) {
                throw std::runtime_error(format("nestquant: '%s' invalid q=%lld (expected 2, 3, or 4)", base.c_str(), (long long) q_val));
            }
            const int64_t gs_def = d_in / s_meta->ne[0];
            const int64_t gs_val = read_gguf_int_opt("nestquant." + base + ".group_size", gs_def);
            if (gs_val <= 0 || (gs_val % 8) != 0 || (d_in % gs_val) != 0 || s_meta->ne[0] != d_in / gs_val) {
                throw std::runtime_error(format("nestquant: '%s' invalid group_size=%lld for d_in=%lld",
                        base.c_str(), (long long) gs_val, (long long) d_in));
            }
            const int64_t hdim = read_gguf_int_opt("nestquant." + base + ".hadamard_dim", 0);
            if (hdim != 0 && hdim != 8 && hdim != 16) {
                throw std::runtime_error(format("nestquant: '%s' invalid hadamard_dim=%lld", base.c_str(), (long long) hdim));
            }

            ggml_backend_buffer_type_t buft = littlebit_buft(tn, s_meta);
            ggml_context * ctx = ml.ctx_for_buft(hparams, buft);

            llama_littlebit_linear lb;
            auto & nq = lb.nestquant_e8;
            nq.q            = (int32_t) q_val;
            nq.group_size   = (int32_t) gs_val;
            nq.d_in         = d_in;
            nq.hadamard_dim = (int32_t) hdim;
            const int64_t n_blocks8 = d_in / 8;
            const int64_t n_groups  = d_in / gs_val;
            if (stack) {
                nq.codes  = ml.create_tensor(ctx, base + ".e8.codes",  { n_blocks8, d_out, n_expert }, 0);
                nq.scales = ml.create_tensor(ctx, base + ".e8.scales", { n_groups,  d_out, n_expert }, 0);
            } else {
                nq.codes  = ml.create_tensor(ctx, base + ".e8.codes",  { n_blocks8, d_out }, 0);
                nq.scales = ml.create_tensor(ctx, base + ".e8.scales", { n_groups,  d_out }, 0);
            }
            if (nq.codes->type != (nq.q == 2 ? GGML_TYPE_I8 : GGML_TYPE_I16)) {
                throw std::runtime_error(format("nestquant: '%s.e8.codes' must be %s for q=%d",
                        base.c_str(), nq.q == 2 ? "I8" : "I16", nq.q));
            }
            if (nq.scales->type != GGML_TYPE_F16) {
                throw std::runtime_error(format("nestquant: '%s.e8.scales' must be F16", base.c_str()));
            }
            load_svdquant_branch(base, "nestquant", stack, d_in, d_out, n_expert, ctx, nq.l1, nq.l2, nq.rank);
            load_tier2_enhancements(tn, base, stack, d_in, d_out, n_expert, ctx, lb);
            return register_littlebit_placeholder(base, stack, d_in, d_out, n_expert, lb);
        };

        // FLUTE pre-expanded SRAM-LUT linear / MoE stack: "<name>.flute.{packed,scales,vec_lut}" (+ optional "<name>.svdq.{l1,l2}")
        auto create_flute_linear = [&](const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne) -> ggml_tensor * {
            const std::string base = tn.str();
            ggml_tensor * p_meta = ml.get_tensor_meta((base + ".flute.packed").c_str());
            if (!p_meta) {
                return nullptr;
            }
            if (ne.size() != 2 && ne.size() != 3) {
                throw std::runtime_error(format("flute: '%s' is neither a 2D linear nor a 3D expert stack", base.c_str()));
            }
            const bool    stack    = ne.size() == 3;
            const int64_t d_in     = *ne.begin(), d_out = *(ne.begin() + 1);
            const int64_t n_expert = stack ? *(ne.begin() + 2) : 1;
            if (d_in <= 0 || (d_in % 4) != 0) {
                throw std::runtime_error(format("flute: '%s' d_in=%lld must be a positive multiple of 4", base.c_str(), (long long) d_in));
            }
            ggml_tensor * s_meta = ml.get_tensor_meta((base + ".flute.scales").c_str());
            ggml_tensor * l_meta = ml.get_tensor_meta((base + ".flute.vec_lut").c_str());
            if (!s_meta || !l_meta || s_meta->ne[0] <= 0 || (d_in % s_meta->ne[0]) != 0) {
                throw std::runtime_error(format("flute: missing or invalid scales/vec_lut tensors for '%s'", base.c_str()));
            }

            const int64_t bits_def = (p_meta->ne[0] * 4 == d_in)     ? 2
                                   : (p_meta->ne[0] * 2 == d_in)     ? 4
                                   : (p_meta->ne[0] * 4 == d_in * 3) ? 6
                                   : (p_meta->ne[0]     == d_in)     ? 8 : 4;
            const int64_t bits_val = read_gguf_int_opt("flute." + base + ".bits", bits_def);
            if (bits_val != 2 && bits_val != 4 && bits_val != 6 && bits_val != 8) {
                throw std::runtime_error(format("flute: '%s' invalid bits=%lld (expected 2, 4, 6, or 8)", base.c_str(), (long long) bits_val));
            }
            const int64_t lut_ne0 = (bits_val == 2) ? (256 * 4)
                                  : (bits_val == 4) ? (256 * 2)
                                  : (bits_val == 6) ? 64 : 256;
            const int64_t gs_def = d_in / s_meta->ne[0];
            const int64_t gs_val = read_gguf_int_opt("flute." + base + ".group_size", gs_def);
            if (gs_val <= 0 || (gs_val % 4) != 0 || (d_in % gs_val) != 0 || s_meta->ne[0] != d_in / gs_val) {
                throw std::runtime_error(format("flute: '%s' invalid group_size=%lld for d_in=%lld",
                        base.c_str(), (long long) gs_val, (long long) d_in));
            }

            const auto base_plan = make_linear_base_plan(base, stack, d_in, d_out, n_expert);
            const tp_shard bsh   = base_plan ? base_plan(ml.tp->rank) : tp_shard{};
            if (base_plan && bsh.kind != tp_split::NONE && bsh.kind != tp_split::EXCLUDED && bsh.dim == 0) {
                for (int r = 0; r < ml.tp->n_ranks; ++r) {
                    const tp_shard rsh = base_plan(r);
                    if (rsh.begin % gs_val != 0 || rsh.count % gs_val != 0 ||
                        (rsh.begin * bits_val) % 8 != 0 || (rsh.count * bits_val) % 8 != 0) {
                        throw std::runtime_error(format("flute: TP dim-0 shard of '%s' rank %d [%lld, +%lld) is not aligned to group_size=%lld",
                                base.c_str(), r, (long long) rsh.begin, (long long) rsh.count, (long long) gs_val));
                    }
                }
            }

            ggml_backend_buffer_type_t buft = littlebit_buft(tn, s_meta);
            ggml_context * ctx = ml.ctx_for_buft(hparams, buft);

            llama_littlebit_linear lb;
            auto & fl = lb.flute;
            const int64_t k_bytes  = (d_in * bits_val) / 8;
            const int64_t n_groups = d_in / gs_val;
            std::function<tp_shard(int)> p_plan, s_plan, lut_plan;
            if (base_plan) {
                if (bsh.kind == tp_split::EXCLUDED) {
                    p_plan = s_plan = lut_plan = replicate_or_exclude_plan(base_plan);
                } else if (bsh.kind != tp_split::NONE && bsh.dim == 0) {
                    p_plan   = derive_sub_plan(base_plan, 0, 0, bits_val, 8,      k_bytes);
                    s_plan   = derive_sub_plan(base_plan, 0, 0, 1,        gs_val, n_groups);
                    lut_plan = replicate_or_exclude_plan(base_plan);
                } else if (bsh.kind != tp_split::NONE && bsh.dim == 1) {
                    p_plan   = derive_sub_plan(base_plan, 1, 1, 1, 1, d_out);
                    s_plan   = derive_sub_plan(base_plan, 1, 1, 1, 1, d_out);
                    lut_plan = replicate_or_exclude_plan(base_plan);
                } else if (bsh.kind != tp_split::NONE && bsh.dim == 2 && stack) {
                    p_plan   = derive_sub_plan(base_plan, 2, 2, 1, 1, n_expert);
                    s_plan   = derive_sub_plan(base_plan, 2, 2, 1, 1, n_expert);
                    lut_plan = replicate_or_exclude_plan(base_plan);
                } else {
                    p_plan = s_plan = lut_plan = replicate_or_exclude_plan(base_plan);
                }
            }
            if (stack) {
                fl.packed = ml.create_tensor_with_plan(ctx, base + ".flute.packed", { k_bytes,  d_out, n_expert }, 0, p_plan);
                fl.scales = ml.create_tensor_with_plan(ctx, base + ".flute.scales", { n_groups, d_out, n_expert }, 0, s_plan);
            } else {
                fl.packed = ml.create_tensor_with_plan(ctx, base + ".flute.packed", { k_bytes,  d_out }, 0, p_plan);
                fl.scales = ml.create_tensor_with_plan(ctx, base + ".flute.scales", { n_groups, d_out }, 0, s_plan);
            }
            fl.vec_lut = ml.create_tensor_with_plan(ctx, base + ".flute.vec_lut", { lut_ne0 }, 0, lut_plan);

            bool needs_csr = false, needs_ep_se = false;
            load_svdquant_branch(base, "flute", stack, d_in, d_out, n_expert, ctx, fl.l1, fl.l2, fl.rank, base_plan);
            load_tier2_enhancements(tn, base, stack, d_in, d_out, n_expert, ctx, lb, base_plan, &needs_csr, &needs_ep_se);
            if (bsh.kind == tp_split::EXCLUDED) {
                return nullptr;
            }
            if (fl.packed->type != GGML_TYPE_I8 || fl.scales->type != GGML_TYPE_F16 || fl.vec_lut->type != GGML_TYPE_F32) {
                throw std::runtime_error(format("flute: '%s' tensors have wrong types (want I8 packed, F16 scales, F32 vec_lut)", base.c_str()));
            }
            const int64_t d_in_loc     = (fl.packed->ne[0] * 8) / bits_val;
            const int64_t d_out_loc    = fl.packed->ne[1];
            const int64_t n_expert_loc = stack ? fl.packed->ne[2] : 1;
            fl.bits       = (int32_t) bits_val;
            fl.group_size = (int32_t) gs_val;
            fl.d_in       = d_in_loc;
            ggml_tensor * ph = register_littlebit_placeholder(base, stack, d_in_loc, d_out_loc, n_expert_loc, lb);
            if (needs_csr) {
                pending_csr_shards.push_back({ ph, bsh, d_in, d_out, n_expert, stack, ml.tp->ep, ml.tp->rank, ml.tp->n_ranks, ml.tp->ep_interleaved });
            }
            if (needs_ep_se) {
                pending_ep_se_remaps.push_back({ ph, n_expert, ml.tp->rank, ml.tp->n_ranks, ml.tp->ep_interleaved });
            }
            return ph;
        };

        // QTIP Viterbi bitshift trellis VQ linear / MoE stack: "<name>.qtip.{packed,scales,init_states,codebook}"
        auto create_qtip_linear = [&](const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne) -> ggml_tensor * {
            const std::string base = tn.str();
            ggml_tensor * p_meta = ml.get_tensor_meta((base + ".qtip.packed").c_str());
            if (!p_meta) {
                return nullptr;
            }
            if (ne.size() != 2 && ne.size() != 3) {
                throw std::runtime_error(format("qtip: '%s' is neither a 2D linear nor a 3D expert stack", base.c_str()));
            }
            const bool    stack    = ne.size() == 3;
            const int64_t d_in     = *ne.begin(), d_out = *(ne.begin() + 1);
            const int64_t n_expert = stack ? *(ne.begin() + 2) : 1;
            const int64_t qt_d_in  = read_gguf_int_opt("qtip." + base + ".d_in", d_in);
            if (qt_d_in != d_in || d_in <= 0) {
                throw std::runtime_error(format("qtip: '%s' metadata d_in=%lld != expected %lld",
                        base.c_str(), (long long) qt_d_in, (long long) d_in));
            }
            ggml_tensor * s_meta  = ml.get_tensor_meta((base + ".qtip.scales").c_str());
            ggml_tensor * is_meta = ml.get_tensor_meta((base + ".qtip.init_states").c_str());
            ggml_tensor * cb_meta = ml.get_tensor_meta((base + ".qtip.codebook").c_str());
            if (!s_meta || !is_meta || !cb_meta || s_meta->ne[0] <= 0 || (d_in % s_meta->ne[0]) != 0) {
                throw std::runtime_error(format("qtip: missing or invalid scales/init_states/codebook tensors for '%s'", base.c_str()));
            }

            int64_t L_def = 0;
            while (((int64_t) 1 << L_def) < cb_meta->ne[0] && L_def < 16) {
                ++L_def;
            }
            const int64_t L_val  = read_gguf_int_opt("qtip." + base + ".L", L_def);
            const int64_t R_val  = read_gguf_int_opt("qtip." + base + ".R", 2);
            const int64_t gs_def = d_in / s_meta->ne[0];
            const int64_t gs_val = read_gguf_int_opt("qtip." + base + ".group_size", gs_def);
            if (R_val < 1 || R_val > 8 || L_val < R_val || L_val > 12 || cb_meta->ne[0] != ((int64_t) 1 << L_val)) {
                throw std::runtime_error(format("qtip: '%s' invalid L=%lld R=%lld codebook_ne0=%lld",
                        base.c_str(), (long long) L_val, (long long) R_val, (long long) cb_meta->ne[0]));
            }
            if (gs_val <= 0 || (d_in % gs_val) != 0 || s_meta->ne[0] != d_in / gs_val) {
                throw std::runtime_error(format("qtip: '%s' invalid group_size=%lld for d_in=%lld",
                        base.c_str(), (long long) gs_val, (long long) d_in));
            }

            const auto base_plan = make_linear_base_plan(base, stack, d_in, d_out, n_expert);
            const tp_shard bsh   = base_plan ? base_plan(ml.tp->rank) : tp_shard{};
            if (base_plan && bsh.kind != tp_split::NONE && bsh.kind != tp_split::EXCLUDED && bsh.dim == 0) {
                for (int r = 0; r < ml.tp->n_ranks; ++r) {
                    const tp_shard rsh = base_plan(r);
                    if (rsh.begin % gs_val != 0 || rsh.count % gs_val != 0 ||
                        (rsh.begin * R_val) % 8 != 0 || (rsh.count * R_val) % 8 != 0) {
                        throw std::runtime_error(format("qtip: TP dim-0 shard of '%s' rank %d [%lld, +%lld) is not aligned to group_size=%lld (R=%lld)",
                                base.c_str(), r, (long long) rsh.begin, (long long) rsh.count, (long long) gs_val, (long long) R_val));
                    }
                }
            }

            ggml_backend_buffer_type_t buft = littlebit_buft(tn, s_meta);
            ggml_context * ctx = ml.ctx_for_buft(hparams, buft);

            llama_littlebit_linear lb;
            auto & qt = lb.qtip;
            const int64_t row_bytes = (d_in * R_val + 7) / 8;
            const int64_t n_groups  = d_in / gs_val;
            const int64_t cb_size   = (int64_t) 1 << L_val;
            std::function<tp_shard(int)> p_plan, s_plan, cb_plan;
            if (base_plan) {
                if (bsh.kind == tp_split::EXCLUDED) {
                    p_plan = s_plan = cb_plan = replicate_or_exclude_plan(base_plan);
                } else if (bsh.kind != tp_split::NONE && bsh.dim == 0) {
                    p_plan  = derive_sub_plan(base_plan, 0, 0, R_val, 8,      row_bytes);
                    s_plan  = derive_sub_plan(base_plan, 0, 0, 1,     gs_val, n_groups);
                    cb_plan = replicate_or_exclude_plan(base_plan);
                } else if (bsh.kind != tp_split::NONE && bsh.dim == 1) {
                    p_plan  = derive_sub_plan(base_plan, 1, 1, 1, 1, d_out);
                    s_plan  = derive_sub_plan(base_plan, 1, 1, 1, 1, d_out);
                    cb_plan = replicate_or_exclude_plan(base_plan);
                } else if (bsh.kind != tp_split::NONE && bsh.dim == 2 && stack) {
                    p_plan  = derive_sub_plan(base_plan, 2, 2, 1, 1, n_expert);
                    s_plan  = derive_sub_plan(base_plan, 2, 2, 1, 1, n_expert);
                    cb_plan = replicate_or_exclude_plan(base_plan);
                } else {
                    p_plan = s_plan = cb_plan = replicate_or_exclude_plan(base_plan);
                }
            }
            if (stack) {
                qt.packed_bits = ml.create_tensor_with_plan(ctx, base + ".qtip.packed",      { row_bytes, d_out, n_expert }, 0, p_plan);
                qt.scales      = ml.create_tensor_with_plan(ctx, base + ".qtip.scales",      { n_groups,  d_out, n_expert }, 0, s_plan);
                qt.init_states = ml.create_tensor_with_plan(ctx, base + ".qtip.init_states", { n_groups,  d_out, n_expert }, 0, s_plan);
            } else {
                qt.packed_bits = ml.create_tensor_with_plan(ctx, base + ".qtip.packed",      { row_bytes, d_out }, 0, p_plan);
                qt.scales      = ml.create_tensor_with_plan(ctx, base + ".qtip.scales",      { n_groups,  d_out }, 0, s_plan);
                qt.init_states = ml.create_tensor_with_plan(ctx, base + ".qtip.init_states", { n_groups,  d_out }, 0, s_plan);
            }
            qt.codebook = ml.create_tensor_with_plan(ctx, base + ".qtip.codebook", { cb_size }, 0, cb_plan);
            bool needs_csr = false, needs_ep_se = false;
            load_tier2_enhancements(tn, base, stack, d_in, d_out, n_expert, ctx, lb, base_plan, &needs_csr, &needs_ep_se);
            if (bsh.kind == tp_split::EXCLUDED) {
                return nullptr;
            }
            if (qt.packed_bits->type != GGML_TYPE_I8 || qt.scales->type != GGML_TYPE_F16 ||
                qt.init_states->type != GGML_TYPE_I16 || qt.codebook->type != GGML_TYPE_F32) {
                throw std::runtime_error(format("qtip: '%s' tensors have wrong types (want I8 packed, F16 scales, I16 init_states, F32 codebook)", base.c_str()));
            }
            const int64_t d_in_loc     = qt.scales->ne[0] * gs_val;
            const int64_t d_out_loc    = qt.packed_bits->ne[1];
            const int64_t n_expert_loc = stack ? qt.packed_bits->ne[2] : 1;
            qt.d_in       = d_in_loc;
            qt.L          = (int32_t) L_val;
            qt.R          = (int32_t) R_val;
            qt.group_size = (int32_t) gs_val;
            ggml_tensor * ph = register_littlebit_placeholder(base, stack, d_in_loc, d_out_loc, n_expert_loc, lb);
            if (needs_csr) {
                pending_csr_shards.push_back({ ph, bsh, d_in, d_out, n_expert, stack, ml.tp->ep, ml.tp->rank, ml.tp->n_ranks, ml.tp->ep_interleaved });
            }
            if (needs_ep_se) {
                pending_ep_se_remaps.push_back({ ph, n_expert, ml.tp->rank, ml.tp->n_ranks, ml.tp->ep_interleaved });
            }
            return ph;
        };

        // Standalone 3D/4D Cross-Expert & Cross-Layer Tucker MoE linear (used when no base quantized residual
        // weight is stored and the expert stack is represented purely by Tucker + optional SpQR/bias/Super-Expert).
        auto create_tucker_linear = [&](const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne) -> ggml_tensor * {
            if (ne.size() != 3) {
                return nullptr;
            }
            const std::string base = tn.str();
            std::string core_name;
            bool core_shared = false;
            ggml_tensor * core_meta = tucker_resolve_meta(tn, base, "core", core_name, core_shared);
            if (!core_meta) {
                return nullptr;
            }
            const int64_t d_in     = *ne.begin();
            const int64_t d_out    = *(ne.begin() + 1);
            const int64_t n_expert = *(ne.begin() + 2);
            ggml_tensor * aux_meta = ml.get_tensor_meta((base + ".tucker.u_e").c_str());
            if (!aux_meta) {
                aux_meta = core_meta;
            }
            ggml_backend_buffer_type_t buft = littlebit_buft(tn, aux_meta);
            ggml_context * ctx = ml.ctx_for_buft(hparams, buft);
            llama_littlebit_linear lb{};
            load_tier2_enhancements(tn, base, /*stack=*/true, d_in, d_out, n_expert, ctx, lb);
            if (!lb.tucker.is_active()) {
                return nullptr;
            }
            return register_littlebit_placeholder(base, /*stack=*/true, d_in, d_out, n_expert, lb);
        };

        // TD-MoE 3D Cross-Expert Tucker Decomposition: "<name>.tdmoe.{v,core,u}"
        auto create_tdmoe_linear = [&](const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne) -> ggml_tensor * {
            const std::string base = tn.str();
            ggml_tensor * c_meta = ml.get_tensor_meta((base + ".tdmoe.core").c_str());
            if (!c_meta) {
                return nullptr;
            }
            if (ne.size() != 3) {
                throw std::runtime_error(format("tdmoe: '%s' requires a 3D expert stack", base.c_str()));
            }
            if (ml.tp_active() && ml.tp->n_ranks > 1) {
                throw std::runtime_error(format("tdmoe: '%s' does not yet support multi-rank TP/EP sharding", base.c_str()));
            }
            const int64_t d_in     = *ne.begin();
            const int64_t d_out    = *(ne.begin() + 1);
            const int64_t n_expert = *(ne.begin() + 2);
            ggml_tensor * v_meta = ml.get_tensor_meta((base + ".tdmoe.v").c_str());
            ggml_tensor * u_meta = ml.get_tensor_meta((base + ".tdmoe.u").c_str());
            if (!v_meta || !u_meta) {
                throw std::runtime_error(format("tdmoe: '%s.tdmoe.core' requires '.tdmoe.v' and '.tdmoe.u'", base.c_str()));
            }
            const int64_t r_in  = c_meta->ne[0];
            const int64_t r_out = c_meta->ne[1];
            if (r_in <= 0 || r_out <= 0 || c_meta->ne[2] != n_expert ||
                v_meta->ne[0] != d_in || v_meta->ne[1] != r_in || v_meta->ne[2] != 1 ||
                u_meta->ne[0] != r_out || u_meta->ne[1] != d_out || u_meta->ne[2] != 1) {
                throw std::runtime_error(format("tdmoe: '%s' shape mismatch (d_in=%lld d_out=%lld E=%lld, r_in=%lld r_out=%lld)",
                        base.c_str(), (long long) d_in, (long long) d_out, (long long) n_expert,
                        (long long) r_in, (long long) r_out));
            }
            buft_list_t * bl = layer_buft_list(tn);
            auto pick_buft = [&](ggml_tensor * meta, ggml_op op) -> ggml_context * {
                ggml_backend_buffer_type_t bt = llama_model_loader::select_weight_buft(hparams, meta, nullptr, op, bl);
                if (!bt) {
                    throw std::runtime_error(format("tdmoe: no compatible buffer type for '%s'", meta->name));
                }
                auto * dev = ggml_backend_buft_get_device(bt);
                if (ml.use_mmap && dev && bt == ggml_backend_dev_host_buffer_type(dev)) {
                    auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                    if (!cpu_dev) {
                        throw std::runtime_error("no CPU backend found");
                    }
                    bt = ggml_backend_dev_buffer_type(cpu_dev);
                }
                return ml.ctx_for_buft(hparams, bt);
            };
            llama_littlebit_linear lb{};
            lb.tdmoe.v    = ml.create_tensor(pick_buft(v_meta, GGML_OP_MUL_MAT),    base + ".tdmoe.v",    { d_in,  r_in            }, 0);
            lb.tdmoe.core = ml.create_tensor(pick_buft(c_meta, GGML_OP_MUL_MAT_ID), base + ".tdmoe.core", { r_in,  r_out, n_expert }, 0);
            lb.tdmoe.u    = ml.create_tensor(pick_buft(u_meta, GGML_OP_MUL_MAT),    base + ".tdmoe.u",    { r_out, d_out           }, 0);
            ggml_backend_buffer_type_t aux_buft = littlebit_buft(tn, v_meta);
            load_tier2_enhancements(tn, base, /*stack=*/true, d_in, d_out, n_expert, ml.ctx_for_buft(hparams, aux_buft), lb);
            return register_littlebit_placeholder(base, /*stack=*/true, d_in, d_out, n_expert, lb);
        };

        // Which tensors base-weight ZeRO-3 may keep as a host mapping: the weights a full fine-tune trains (not the token embedding or the rope tables, which the trainer never
        // trains), and only in the architectures whose graph builders read them through the model slots. Quantized tensors are frozen and stay on the device.
        auto zero3_shard_eligible = [&](llm_tensor which, const ggml_tensor * t_meta, int duplicated) {
            if (duplicated || (arch != LLM_ARCH_LLAMA && arch != LLM_ARCH_GRANITE)) { return false; }
            if (which == LLM_TENSOR_TOKEN_EMBD || which == LLM_TENSOR_ROPE_FREQS || which == LLM_TENSOR_ROPE_FACTORS_LONG || which == LLM_TENSOR_ROPE_FACTORS_SHORT) { return false; }
            return t_meta->type == GGML_TYPE_F32 || t_meta->type == GGML_TYPE_BF16 || t_meta->type == GGML_TYPE_F16;
        };


        if (!native_t) {
            if (ggml_tensor * ph = create_littlebit_linear(tn, ne)) { return ph; }
            if (ggml_tensor * ph = create_tequila_linear(tn, ne)) { return ph; }
            if (ggml_tensor * ph = create_bitcos_linear(tn, ne)) { return ph; }
            if (ggml_tensor * ph = create_nestquant_e8_linear(tn, ne)) { return ph; }
            if (ggml_tensor * ph = create_flute_linear(tn, ne)) { return ph; }
            if (ggml_tensor * ph = create_qtip_linear(tn, ne)) { return ph; }
            if (ggml_tensor * ph = create_tucker_linear(tn, ne)) { return ph; }
            if (ggml_tensor * ph = create_tdmoe_linear(tn, ne)) { return ph; }
            return nullptr;
        }
        ggml_tensor * t = native_t;
            // Optional Tier-2 overlays (.se_ids/.se_weights, .lb.bias, .lb.sparse_*, .tucker.*, .fq.pl/.fq.pr) on standard native
            // GGML quantized/dense 2D or 3D tensors (e.g. Q4_K blk.{L}.ffn_{gate,up,down}_exps.weight).
            if (t && (ne.size() == 2 || ne.size() == 3) && littlebit.find(t) == littlebit.end()) {
                const bool stack = (ne.size() == 3);
                const std::string base = tn.str();
                ggml_tensor * t2_meta = stack ? ml.get_tensor_meta((base + ".se_ids").c_str()) : nullptr;
                if (!t2_meta) {
                    t2_meta = ml.get_tensor_meta((base + ".lb.bias").c_str());
                }
                if (!t2_meta) {
                    t2_meta = ml.get_tensor_meta((base + ".lb.sparse_row_ptr").c_str());
                }
                if (!t2_meta && stack) {
                    std::string core_name;
                    bool core_shared = false;
                    t2_meta = tucker_resolve_meta(tn, base, "core", core_name, core_shared);
                }
                if (!t2_meta && stack) {
                    t2_meta = ml.get_tensor_meta((base + ".tucker.u_e").c_str());
                }
                if (!t2_meta) {
                    t2_meta = ml.get_tensor_meta((base + ".fq.pl").c_str());
                }
                if (t2_meta) {
                    ggml_backend_buffer_type_t t2_buft = littlebit_buft(tn, t2_meta);
                    ggml_context * t2_ctx = ml.ctx_for_buft(hparams, t2_buft);
                    llama_littlebit_linear lb{};
                    lb.dense_weight = t;
                    load_tier2_enhancements(tn, base, stack, t->ne[0], t->ne[1], stack ? t->ne[2] : 1, t2_ctx, lb);
                    littlebit.emplace(t, lb);
                }
            }

        return t;
    }
};

bool llama_model_base::load_tensors(llama_model_loader & ml) {
    const auto & split_mode   = params.split_mode;
    const bool use_mlock      = params.load_mode == LLAMA_LOAD_MODE_MLOCK || params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK;
    const auto & tensor_split = params.tensor_split;

    const int n_layer_all = hparams.n_layer_all;
    const int n_gpu_layers = this->n_gpu_layers();

    const bool use_mmap_buffer = true;

    // Tensor parallelism: shards are read through the read path, so the file is never mapped
    if (ml.tp_active()) {
        if (!ml.tp->ep && arch != LLM_ARCH_GLM_DSA && arch != LLM_ARCH_DEEPSEEK4 && arch != LLM_ARCH_DEEPSEEK41 && arch != LLM_ARCH_QWEN4EXP &&
            arch != LLM_ARCH_NEMOCHONK && arch != LLM_ARCH_INKLING2 && arch != LLM_ARCH_INKLING2_LOOP) {
            throw std::runtime_error(std::string("tensor parallelism supports glm-dsa, deepseek4, deepseek41, qwen4exp, nemochonk, and inkling2 only (got ") + llm_arch_name(arch) + ")");
        }
        ml.use_mmap = false;
        if (!ml.tp->ep && arch == LLM_ARCH_DEEPSEEK41 && ml.tp->rank == 0) {
            ml.lazy.mode = LLAMA_LAZY_MODE_ON;
        }
        if (ml.tp->n_head <= 0) {
            ml.tp->n_head = (int) hparams.n_head();
        }
        if (hparams.nextn_only) {
            throw std::runtime_error("tensor parallelism cannot load an MTP-only GGUF (no trunk layers)");
        }
        if (arch == LLM_ARCH_GLM_DSA && hparams.n_layer_nextn > 0) {
            ml.tp->n_main_layers = (int) hparams.n_layer();
            LLAMA_LOG_WARN("%s: MTP head ignored under tensor parallelism (%u NextN layer(s) from blk.%d are not loaded)\n",
                __func__, hparams.n_layer_nextn, ml.tp->n_main_layers);
        }
    }

    this->ml = &ml; // to be used by create_tensor() and load_arch_tensors()

    if (ml.use_mmap && params.load_mode == LLAMA_LOAD_MODE_AUTO) {
        for (const auto & dev : devices) {
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev.dev, &props);
            if (!props.caps.mmap_support) {
                ml.use_mmap = false;
                break;
            }
        }
    }

    // resolve AUTO on systems without mmap support (e.g. iGPUs): fall back to OFF unless mmap is in use; see #28160, #31943
    if (ml.lazy.mode == LLAMA_LAZY_MODE_AUTO && !ml.use_mmap) {
        for (const auto & dev : devices) {
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev.dev, &props);
            if (!props.caps.mmap_support) {
                ml.lazy.mode = LLAMA_LAZY_MODE_OFF;
                break;
            }
        }
    }

    const char * load_mode_name = params.load_mode == LLAMA_LOAD_MODE_AUTO
        ? llama_load_mode_name(ml.use_mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE)
        : llama_load_mode_name(params.load_mode);

    LLAMA_LOG_INFO("%s: loading model tensors, this can take a while... (load_mode = %s)\n",
        __func__, load_mode_name);

    // build a list of buffer types for the CPU and GPU devices
    pimpl->cpu_buft_list = make_cpu_buft_list(devices, params.use_extra_bufts, params.no_host);
    for (const auto & dev : devices) {
        buft_list_t buft_list = make_gpu_buft_list(dev.dev, split_mode, tensor_split);
        // add CPU buffer types as a fallback
        buft_list.insert(buft_list.end(), pimpl->cpu_buft_list.begin(), pimpl->cpu_buft_list.end());
        pimpl->gpu_buft_list.emplace(dev.dev, std::move(buft_list));
    }

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev == nullptr) {
        throw std::runtime_error(format("%s: no CPU backend found", __func__));
    }

    // calculate the split points
    bool all_zero = tensor_split == nullptr || std::all_of(tensor_split, tensor_split + n_devices(), [](float x) { return x == 0.0f; });
    std::vector<float> splits(n_devices());
    if (all_zero) {
        // default split, by free memory (falling back to total memory if all devices report 0 free,
        // e.g. ROCm hipMemGetInfo reporting 0 free while VRAM is still partially allocatable)
        std::vector<size_t> totals(n_devices(), 0);
        for (size_t i = 0; i < n_devices(); ++i) {
            ggml_backend_dev_t dev = devices[i].dev;
            size_t total = 0;
            size_t free  = 0;
            ggml_backend_dev_memory(dev, &free, &total);

            // devices can return 0 bytes for free and total memory if they do not
            // have any to report. in this case, we will use the host memory as a fallback
            // fixes: https://github.com/ggml-org/llama.cpp/issues/18577
            if (free == 0 && total == 0) {
                ggml_backend_dev_memory(cpu_dev, &free, &total);
            }
            splits[i] = (float) free;
            totals[i] = total;
        }
        if (std::all_of(splits.begin(), splits.end(), [](float x) { return x <= 0.0f; })) {
            for (size_t i = 0; i < n_devices(); ++i) {
                splits[i] = totals[i] > 0 ? (float) totals[i] : 1.0f;
            }
        }
    } else {
        std::copy(tensor_split, tensor_split + n_devices(), splits.begin());
    }

    // sum and normalize the splits to get the split points
    float split_sum = 0.0f;
    for (size_t i = 0; i < n_devices(); ++i) {
        split_sum += splits[i];
        splits[i] = split_sum;
    }
    for (size_t i = 0; i < n_devices(); ++i) {
        splits[i] = split_sum != 0.0f ? splits[i] / split_sum : float(i + 1) / n_devices();
    }

    const int i_gpu_start = std::max(n_layer_all + 1 - n_gpu_layers, 0);
    const int act_gpu_layers = devices.empty() ? 0 : std::min(n_gpu_layers, n_layer_all + 1);
    auto get_layer_buft_list = [&](int il) -> llama_model::impl::layer_dev {
        const bool is_swa = il < n_layer_all && hparams.is_swa(il);
        if (il < i_gpu_start || (il - i_gpu_start) >= act_gpu_layers) {
            LLAMA_LOG_DEBUG("load_tensors: layer %3d assigned to device %s, is_swa = %d\n", il, ggml_backend_dev_name(cpu_dev), is_swa);
            return {cpu_dev, &pimpl->cpu_buft_list};
        }
        int layer_gpu = std::upper_bound(splits.begin(), splits.begin() + n_devices(), float(il - i_gpu_start)/act_gpu_layers) - splits.begin();
        layer_gpu = std::min(layer_gpu, int(devices.size()) - 1);
        auto * dev = devices.at(layer_gpu).dev;
        LLAMA_LOG_DEBUG("load_tensors: layer %3d assigned to device %s, is_swa = %d\n", il, ggml_backend_dev_name(dev), is_swa);
        return {dev, &pimpl->gpu_buft_list.at(dev)};
    };

    // assign the input layer
    // there is very little benefit to offloading the input layer, so always keep it on the CPU
    pimpl->dev_input = { cpu_dev, &pimpl->cpu_buft_list };

    // assign the repeating layers to the devices according to the splits
    pimpl->dev_layer.resize(n_layer_all);
    for (int il = 0; il < n_layer_all; ++il) {
        pimpl->dev_layer[il] = get_layer_buft_list(il);
    }
    // deepseek4 mtp / DSpark stage blocks (blk.n_layer + k) share the device of the last main layer
    for (uint32_t k = 0; k < hparams.dsv4_n_mtp; ++k) {
        pimpl->dev_layer.push_back(pimpl->dev_layer[n_layer_all - 1]);
    }

    // assign the output layer
    pimpl->dev_output = get_layer_buft_list(n_layer_all);

    load_ctx = std::make_unique<tensor_load_ctx>(*this, ml);
    const auto TENSOR_NOT_REQUIRED = llama_model_loader::TENSOR_NOT_REQUIRED;

    // create tensors for the weights
    {
        // TODO: move to a separate function
        const auto tn = LLM_TN(arch);

        const int64_t n_expert = hparams.n_expert;

        if (n_expert > 0 && hparams.n_expert_used_max() == 0) {
            throw std::runtime_error("model has expert layers but no expert layers are used");
        }

        layers.resize(n_layer_all);

        if (arch == LLM_ARCH_DEEPSEEK4 && hparams.dsv4_n_mtp > 0 && layers.size() < hparams.n_layer() + hparams.dsv4_n_mtp) {
            layers.resize(hparams.n_layer() + hparams.dsv4_n_mtp);
        }
        // call the per-model loading function
        load_arch_tensors(ml);

        for (int i = 0; i < n_layer_all; ++i) {
            auto & layer = layers[i];

            if (hparams.has_kv(i)) {
                layer.k_cache_s = create_tensor(tn(LLM_TENSOR_ATTN_K, "k_scale", i), {1}, TENSOR_NOT_REQUIRED);
                layer.v_cache_s = create_tensor(tn(LLM_TENSOR_ATTN_V, "v_scale", i), {1}, TENSOR_NOT_REQUIRED);

                if ((layer.k_cache_s && layer.k_cache_s->type != GGML_TYPE_F32) ||
                    (layer.v_cache_s && layer.v_cache_s->type != GGML_TYPE_F32)) {
                    throw std::runtime_error(format("KV cache scales for layer %d must be F32", i));
                }
            }
        }
        post_arch_tensors(ml);
    }

    ml.done_getting_tensors();

    if (per_layer_tok_embd && ml.lazy.has(per_layer_tok_embd)) {
        LLAMA_LOG_INFO("%s: enabling prefetch for '%s'\n", __func__, per_layer_tok_embd->name);

        can_prefetch.insert(per_layer_tok_embd);
    }

    // populate tensors_by_name
    for (auto & [_, ctx_ptr] : ml.ctx_map) {
        for (auto * cur = ggml_get_first_tensor(ctx_ptr.get()); cur != NULL; cur = ggml_get_next_tensor(ctx_ptr.get(), cur)) {
            tensors_by_name.emplace_back(ggml_get_name(cur), cur);
        }
    }

    load_prec_policy(ml);

    // simple heuristic to disable prefetch when it is (probably) not helpful
    // if the model (without the lazy tensors, which are never prefetched) is larger than host RAM, then the first shards may be evicted before they are uploaded,
    // defeating the purpose of prefetching in the first place
    bool prefetch = true;
    if (ml.use_mmap && !use_mlock && act_gpu_layers > 0) {
        size_t free, total;
        ggml_backend_dev_memory(cpu_dev, &free, &total);
        prefetch = total == 0 || ml.n_bytes - ml.lazy.n_bytes() <= total;
    }
    if (params.mmap_lazy) {
        prefetch = false;
    }
    ml.init_mappings(prefetch, use_mlock ? &pimpl->mlock_mmaps : nullptr);
    pimpl->mappings.reserve(ml.mappings.size());

    // create the backend buffers
    // note: the buffers are owned by pimpl->ctxs_bufs, this is a raw-pointer view used to load the data
    std::vector<std::pair<ggml_context *, std::vector<ggml_backend_buffer_t>>> ctx_bufs;
    ctx_bufs.reserve(ml.ctx_map.size());

    // reserve hint: each context creates one buffer per file, or more when its tensors are spread
    //     across disjoint ranges of a file (see get_mapping_ranges)
    pimpl->ctxs_bufs.reserve(ml.ctx_map.size() * ml.files.size());

    for (auto & [ctx_key, ctx_ptr] : ml.ctx_map) {
        ggml_backend_buffer_type_t buft = ctx_key.buft;
        ggml_context * ctx = ctx_ptr.get();

        // skip contexts without tensors
        if (ggml_get_first_tensor(ctx) == nullptr) {
            continue;
        }

        if (ctx_key.lazy) {
            pimpl->lazy_size += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, buft);
        }

        // check if it is possible to use buffer_from_host_ptr with this buffer type
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            // FIXME: workaround for CPU backend buft having a NULL device
            dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (!dev) {
                throw std::runtime_error(format("%s: no CPU backend found", __func__));
            }
        }
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        bool buffer_from_host_ptr_supported = props.caps.buffer_from_host_ptr;
        bool is_default_buft = buft == ggml_backend_dev_buffer_type(dev);

        std::vector<ggml_backend_buffer_ptr> bufs;

        // a lazy context is mapped whatever the load mode, but the memory-fit pass maps nothing
        const bool is_lazy_mapped = ctx_key.lazy && !ml.no_alloc;

        if ((ml.use_mmap || is_lazy_mapped) && use_mmap_buffer && buffer_from_host_ptr_supported && is_default_buft) {
            GGML_ASSERT(!ml.no_alloc);
            const size_t max_size = ggml_get_max_tensor_size(ctx);

            for (uint32_t idx = 0; idx < ml.files.size(); idx++) {
                // map the mmap regions that contain the tensors of this context
                // this is important for metal with apple silicon: a backend buffer pins everything it
                //     wraps, so the regions owned by the other contexts (lazy tensors read on demand
                //     from disk, MoE tensors kept on the CPU, etc) are left out and stay out of RAM
                // this also allows using partial offloading when the model size exceeds the metal buffer
                //     size, but not the RAM size
                void * addr = ml.mappings.at(idx)->addr();

                for (const auto & range : ml.get_mapping_ranges(idx, ctx)) {
                    ggml_backend_buffer_t buf = ggml_backend_dev_buffer_from_host_ptr(dev, (char *) addr + range.first, range.last - range.first, max_size);
                    if (buf == nullptr) {
                        throw std::runtime_error(format("unable to allocate %s buffer", ggml_backend_buft_name(buft)));
                    }
                    bufs.emplace_back(buf);
                }
            }
        } else {
            ggml_backend_buffer_t buf;
            if (ml.no_alloc) {
                buf = ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0); // dummy buffer
                for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                    t->buffer = buf; // set dummy buffer for weights so that the backend scheduler won't try to allocate them
                }
            } else {
                buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft); // real buffer
            }
            if (buf == nullptr) {
                throw std::runtime_error(format("unable to allocate %s buffer", ggml_backend_buft_name(buft)));
            }
            // lock the buffers that hold the tensors: a multi_buffer has no base, and its parts are pageable memory when pinning fails
            if (use_mlock && !ml.no_alloc && ggml_backend_buffer_is_host(buf)) {
                std::vector<ggml_backend_buffer_t> lock_bufs;
                for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                    if (t->buffer != nullptr && std::find(lock_bufs.begin(), lock_bufs.end(), t->buffer) == lock_bufs.end()) {
                        lock_bufs.push_back(t->buffer);
                    }
                }
                for (ggml_backend_buffer_t lock_buf : lock_bufs) {
                    pimpl->mlock_bufs.emplace_back(new llama_mlock);
                    auto & mlock_buf = pimpl->mlock_bufs.back();
                    mlock_buf->init   (ggml_backend_buffer_get_base(lock_buf));
                    mlock_buf->grow_to(ggml_backend_buffer_get_size(lock_buf));
                }
            }
            bufs.emplace_back(buf);
        }

        std::vector<ggml_backend_buffer_t> buf_ptrs;
        buf_ptrs.reserve(bufs.size());

        for (auto & buf : bufs) {
            // indicate that this buffer contains weights
            // this is used by ggml_backend_sched to improve op scheduling: ops that use a weight are preferably scheduled to the backend that contains the weight
            ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

            buf_ptrs.emplace_back(buf.get());
        }

        pimpl->ctxs_bufs.emplace_back(std::move(ctx_ptr), std::move(bufs));

        ctx_bufs.emplace_back(ctx, std::move(buf_ptrs));
    }

    if (llama_supports_gpu_offload()) {
        const int n_gpu = std::min(n_gpu_layers, n_layer_all);

        int n_repeating = n_gpu;
        if (n_repeating > 0) {
            LLAMA_LOG_INFO("%s: offloading output layer to GPU\n", __func__);
            n_repeating--;
        }
        LLAMA_LOG_INFO("%s: offloading %d repeating layers to GPU\n", __func__, n_repeating);

        const int max_backend_supported_layers = n_layer_all + 1;
        const int max_offloadable_layers       = n_layer_all + 1;

        LLAMA_LOG_INFO("%s: offloaded %d/%d layers to GPU\n", __func__, std::min(n_gpu_layers, max_offloadable_layers), max_backend_supported_layers);
    }

    // print memory requirements per buffer type
    for (auto & [_, bufs] : pimpl->ctxs_bufs) {
        for (auto & buf: bufs) {
            LLAMA_LOG_INFO("%s: %12s model buffer size = %8.2f MiB\n",
                __func__, ggml_backend_buffer_name(buf.get()), ggml_backend_buffer_get_size(buf.get()) / 1024.0 / 1024.0);
        }
    }

    if (ml.no_alloc) {
        return true;
    }

    // without mmap, load non-host buffers first: their tensors go through a staging buffer, which is cheapest while the fewest weights are resident
    if (!ml.use_mmap) {
        std::stable_partition(ctx_bufs.begin(), ctx_bufs.end(), [](const auto & x) {
            const auto & bufs = x.second;
            return !bufs.empty() && !ggml_backend_buffer_is_host(bufs[0]);
        });
    }

    // load tensor data
    for (auto & [ctx, bufs] : ctx_bufs) {
        if (!ml.load_all_data(ctx, bufs, use_mlock ? &pimpl->mlock_mmaps : NULL, params.progress_callback, params.progress_callback_user_data)) {
            return false;
        }
    }

    if (!ml.tp_stream_done()) {
        throw std::runtime_error("tp: failed to finish streaming shards to the workers");
    }
    ml.tp_recv_all(); // worker: receive this rank's tensors from rank 0 (no-op elsewhere)

    // Post-load TP/EP sharding for Tier-2 sparse CSR residuals and EP Super-Expert IDs/weights
    for (const auto & item : load_ctx->pending_csr_shards) {
        auto & lb = littlebit.at(item.ph);
        if (!lb.sparse_row_ptr || !lb.sparse_col_idx || !lb.sparse_val) {
            continue;
        }
        const int64_t n_rp_full = lb.sparse_row_ptr->ne[0];
        const int64_t nnz_full  = lb.sparse_col_idx->ne[0];
        const size_t  val_es    = ggml_element_size(lb.sparse_val);
        if (n_rp_full < 1 || nnz_full < 0) {
            throw std::runtime_error("tp: invalid CSR tensor dimensions during post-load sharding");
        }
        std::vector<int32_t> rp_full((size_t) n_rp_full);
        std::vector<int32_t> ci_full((size_t) nnz_full);
        std::vector<uint8_t> vl_full((size_t) nnz_full * val_es);
        ggml_backend_tensor_get(lb.sparse_row_ptr, rp_full.data(), 0, (size_t) n_rp_full * sizeof(int32_t));
        if (rp_full[0] != 0 || (int64_t) rp_full.back() != nnz_full) {
            throw std::runtime_error("tp: corrupt CSR row_ptr endpoints during post-load sharding");
        }
        for (int64_t i = 0; i + 1 < n_rp_full; ++i) {
            if (rp_full[(size_t) i] < 0 || rp_full[(size_t) (i + 1)] < rp_full[(size_t) i] || (int64_t) rp_full[(size_t) (i + 1)] > nnz_full) {
                throw std::runtime_error("tp: non-monotone or out-of-range CSR row_ptr during post-load sharding");
            }
        }
        if (nnz_full > 0) {
            ggml_backend_tensor_get(lb.sparse_col_idx, ci_full.data(), 0, (size_t) nnz_full * sizeof(int32_t));
            ggml_backend_tensor_get(lb.sparse_val,     vl_full.data(), 0, (size_t) nnz_full * val_es);
        }
        std::vector<int32_t> new_rp;
        std::vector<int32_t> new_ci;
        std::vector<uint8_t> new_vl;
        new_rp.push_back(0);
        auto append_row_runs = [&](int64_t grow, const std::vector<std::pair<int64_t, int64_t>> & col_runs) {
            if (grow < 0 || grow + 1 >= n_rp_full) {
                throw std::runtime_error("tp: CSR row index out of range during post-load sharding");
            }
            const int32_t beg = rp_full[(size_t) grow];
            const int32_t end = rp_full[(size_t) (grow + 1)];
            int64_t loc_off = 0;
            for (const auto & run : col_runs) {
                const int64_t col_lo = run.first;
                const int64_t col_hi = run.first + run.second;
                for (int32_t k = beg; k < end; ++k) {
                    const int32_t col = ci_full[(size_t) k];
                    if (col >= col_lo && col < col_hi) {
                        new_ci.push_back((int32_t) (loc_off + (col - col_lo)));
                        const uint8_t * vp = vl_full.data() + (size_t) k * val_es;
                        new_vl.insert(new_vl.end(), vp, vp + val_es);
                    }
                }
                loc_off += run.second;
            }
            new_rp.push_back((int32_t) new_ci.size());
        };
        const std::vector<std::pair<int64_t, int64_t>> full_col_run = { { 0, item.d_in_full } };
        if (item.is_ep && item.stack) {
            const ep_layout lay{ item.n_expert_full, item.ep_n_ranks, item.ep_rank, item.ep_interleaved };
            const int64_t n_loc = lay.count(item.ep_rank);
            for (int64_t le = 0; le < n_loc; ++le) {
                const int64_t ge = lay.global(item.ep_rank, le);
                for (int64_t r = 0; r < item.d_out_full; ++r) {
                    append_row_runs(ge * item.d_out_full + r, full_col_run);
                }
            }
        } else if (item.base_sh.dim == 1) {
            const int64_t n_exp = item.stack ? item.n_expert_full : 1;
            const auto runs = item.base_sh.segs.empty()
                ? std::vector<std::pair<int64_t, int64_t>>{ { item.base_sh.begin, item.base_sh.count } }
                : item.base_sh.segs;
            for (int64_t e = 0; e < n_exp; ++e) {
                for (const auto & run : runs) {
                    for (int64_t r = run.first; r < run.first + run.second; ++r) {
                        append_row_runs(e * item.d_out_full + r, full_col_run);
                    }
                }
            }
        } else if (item.base_sh.dim == 2 && item.stack) {
            const auto exp_runs = item.base_sh.segs.empty()
                ? std::vector<std::pair<int64_t, int64_t>>{ { item.base_sh.begin, item.base_sh.count } }
                : item.base_sh.segs;
            for (const auto & run : exp_runs) {
                for (int64_t e = run.first; e < run.first + run.second; ++e) {
                    for (int64_t r = 0; r < item.d_out_full; ++r) {
                        append_row_runs(e * item.d_out_full + r, full_col_run);
                    }
                }
            }
        } else if (item.base_sh.dim == 0) {
            const int64_t total_rows = item.stack ? (item.d_out_full * item.n_expert_full) : item.d_out_full;
            const auto col_runs = item.base_sh.segs.empty()
                ? std::vector<std::pair<int64_t, int64_t>>{ { item.base_sh.begin, item.base_sh.count } }
                : item.base_sh.segs;
            for (int64_t grow = 0; grow < total_rows; ++grow) {
                append_row_runs(grow, col_runs);
            }
        }
        if (new_ci.empty()) {
            lb.sparse_row_ptr = nullptr;
            lb.sparse_col_idx = nullptr;
            lb.sparse_val     = nullptr;
        } else {
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(lb.sparse_row_ptr->buffer);
            ggml_init_params ip = { ggml_tensor_overhead() * 4 + 256, nullptr, true };
            ggml_context_ptr c_ptr(ggml_init(ip));
            ggml_tensor * t_rp = ggml_new_tensor_1d(c_ptr.get(), GGML_TYPE_I32, (int64_t) new_rp.size());
            ggml_tensor * t_ci = ggml_new_tensor_1d(c_ptr.get(), GGML_TYPE_I32, (int64_t) new_ci.size());
            ggml_tensor * t_vl = ggml_new_tensor_1d(c_ptr.get(), lb.sparse_val->type, (int64_t) new_ci.size());
            ggml_backend_buffer_ptr b_ptr(ggml_backend_alloc_ctx_tensors_from_buft(c_ptr.get(), buft));
            ggml_backend_tensor_set(t_rp, new_rp.data(), 0, new_rp.size() * sizeof(int32_t));
            ggml_backend_tensor_set(t_ci, new_ci.data(), 0, new_ci.size() * sizeof(int32_t));
            ggml_backend_tensor_set(t_vl, new_vl.data(), 0, new_vl.size());
            lb.sparse_row_ptr = t_rp;
            lb.sparse_col_idx = t_ci;
            lb.sparse_val     = t_vl;
            std::vector<ggml_backend_buffer_ptr> bv;
            bv.push_back(std::move(b_ptr));
            pimpl->ctxs_bufs.emplace_back(std::move(c_ptr), std::move(bv));
        }
    }
    for (const auto & item : load_ctx->pending_ep_se_remaps) {
        auto & lb = littlebit.at(item.ph);
        if (!lb.se_ids || !lb.se_weights) {
            continue;
        }
        const ep_layout lay{ item.n_expert_full, item.ep_n_ranks, item.ep_rank, item.ep_interleaved };
        const int64_t n_se = lb.se_ids->ne[0];
        std::vector<int32_t> old_ids((size_t) n_se);
        ggml_backend_tensor_get(lb.se_ids, old_ids.data(), 0, (size_t) n_se * sizeof(int32_t));
        std::vector<int32_t> keep_slots;
        std::vector<int32_t> new_local_ids;
        for (int64_t k = 0; k < n_se; ++k) {
            const int32_t ge = old_ids[(size_t) k];
            if (ge >= 0 && ge < item.n_expert_full && lay.owner(ge) == item.ep_rank) {
                keep_slots.push_back((int32_t) k);
                new_local_ids.push_back((int32_t) lay.local(ge));
            }
        }
        if (keep_slots.empty()) {
            lb.se_ids     = nullptr;
            lb.se_weights = nullptr;
        } else {
            const size_t slice_bytes = lb.se_weights->nb[2];
            std::vector<uint8_t> new_w((size_t) keep_slots.size() * slice_bytes);
            for (size_t i = 0; i < keep_slots.size(); ++i) {
                ggml_backend_tensor_get(lb.se_weights, new_w.data() + i * slice_bytes, (size_t) keep_slots[i] * slice_bytes, slice_bytes);
            }
            ggml_backend_buffer_type_t id_buft = ggml_backend_buffer_get_type(lb.se_ids->buffer);
            ggml_backend_buffer_type_t w_buft  = ggml_backend_buffer_get_type(lb.se_weights->buffer);
            ggml_init_params ip = { ggml_tensor_overhead() * 4 + 256, nullptr, true };
            ggml_context_ptr c_id(ggml_init(ip));
            ggml_tensor * t_id = ggml_new_tensor_1d(c_id.get(), GGML_TYPE_I32, (int64_t) new_local_ids.size());
            ggml_backend_buffer_ptr b_id(ggml_backend_alloc_ctx_tensors_from_buft(c_id.get(), id_buft));
            ggml_backend_tensor_set(t_id, new_local_ids.data(), 0, new_local_ids.size() * sizeof(int32_t));
            ggml_context_ptr c_w(ggml_init(ip));
            ggml_tensor * t_w = ggml_new_tensor_3d(c_w.get(), lb.se_weights->type, lb.se_weights->ne[0], lb.se_weights->ne[1], (int64_t) keep_slots.size());
            ggml_backend_buffer_ptr b_w(ggml_backend_alloc_ctx_tensors_from_buft(c_w.get(), w_buft));
            ggml_backend_tensor_set(t_w, new_w.data(), 0, new_w.size());
            lb.se_ids     = t_id;
            lb.se_weights = t_w;
            std::vector<ggml_backend_buffer_ptr> bv_id, bv_w;
            bv_id.push_back(std::move(b_id));
            bv_w.push_back(std::move(b_w));
            pimpl->ctxs_bufs.emplace_back(std::move(c_id), std::move(bv_id));
            pimpl->ctxs_bufs.emplace_back(std::move(c_w),  std::move(bv_w));
        }
    }

    // Validate loaded Tier-2 index tensors (sparse CSR row_ptr/col_idx and Super-Expert se_ids)
    // once their data has been populated, so corrupt GGUF indices fail cleanly at load time.
    for (const auto & kv : littlebit) {
        const ggml_tensor * ph = kv.first;
        const auto & lb = kv.second;
        const int64_t d_in     = ph->ne[0];
        const int64_t n_expert = (ph->ne[2] > 1) ? ph->ne[2] : 1;
        if (lb.sparse_row_ptr && lb.sparse_col_idx) {
            const int64_t n_rp = lb.sparse_row_ptr->ne[0];
            const int64_t nnz  = lb.sparse_col_idx->ne[0];
            std::vector<int32_t> rp((size_t) n_rp);
            ggml_backend_tensor_get(lb.sparse_row_ptr, rp.data(), 0, (size_t) n_rp * sizeof(int32_t));
            if (n_rp < 1 || rp[0] != 0 || rp[(size_t) (n_rp - 1)] != nnz) {
                throw std::runtime_error(format("littlebit: '%s' sparse_row_ptr must start at 0 and end at nnz=%lld (got [%d..%d])",
                        ggml_get_name(ph), (long long) nnz, n_rp > 0 ? rp[0] : -1, n_rp > 0 ? rp[(size_t) (n_rp - 1)] : -1));
            }
            for (int64_t i = 1; i < n_rp; ++i) {
                if (rp[(size_t) i] < rp[(size_t) (i - 1)] || rp[(size_t) i] > nnz) {
                    throw std::runtime_error(format("littlebit: '%s' sparse_row_ptr is not monotone non-decreasing at index %lld",
                            ggml_get_name(ph), (long long) i));
                }
            }
            if (nnz > 0) {
                std::vector<int32_t> ci((size_t) nnz);
                ggml_backend_tensor_get(lb.sparse_col_idx, ci.data(), 0, (size_t) nnz * sizeof(int32_t));
                for (int64_t i = 0; i < nnz; ++i) {
                    if (ci[(size_t) i] < 0 || (int64_t) ci[(size_t) i] >= d_in) {
                        throw std::runtime_error(format("littlebit: '%s' sparse_col_idx[%lld]=%d out of range [0, %lld)",
                                ggml_get_name(ph), (long long) i, ci[(size_t) i], (long long) d_in));
                    }
                }
            }
        }
        if (lb.se_ids) {
            const int64_t n_se = lb.se_ids->ne[0];
            std::vector<int32_t> se((size_t) n_se);
            ggml_backend_tensor_get(lb.se_ids, se.data(), 0, (size_t) n_se * sizeof(int32_t));
            for (int64_t i = 0; i < n_se; ++i) {
                if (se[(size_t) i] < 0 || (int64_t) se[(size_t) i] >= n_expert) {
                    throw std::runtime_error(format("littlebit: '%s' se_ids[%lld]=%d out of range [0, %lld)",
                            ggml_get_name(ph), (long long) i, se[(size_t) i], (long long) n_expert));
                }
            }
        }
    }

    // DynaExq async FP8/F16 hot-expert promotion runtime:
    // Attaches all MoE expert stacks (gate/up/down), auto-pins any loaded Super-Expert IDs (`*.se_ids`),
    // and streams high-precision host experts from `--dynaexq-hp-gguf` into pinned Host-RAM.
    if (params.dynaexq_budget_gb > 0.0 && !ml.no_alloc) {
        llama_dynaexq_model_config dcfg;
        dcfg.vram_budget_gb = params.dynaexq_budget_gb;
        dcfg.hp_dtype       = (params.dynaexq_hp_dtype == (int32_t) LLAMA_DYNAEXQ_DTYPE_F16)
            ? LLAMA_DYNAEXQ_DTYPE_F16
            : LLAMA_DYNAEXQ_DTYPE_FP8_E4M3;
        dcfg.hp_gguf_path   = params.dynaexq_hp_gguf_path ? params.dynaexq_hp_gguf_path : "";
        dcfg.promote_top_k  = params.dynaexq_promote_top_k > 0 ? params.dynaexq_promote_top_k : 4;
        dcfg.ewma_alpha     = params.dynaexq_ewma_alpha > 0.0f ? params.dynaexq_ewma_alpha : 0.05f;
        dcfg.device_id      = params.main_gpu >= 0 ? params.main_gpu : 0;

        auto rt = std::make_unique<llama_dynaexq_model_runtime>(dcfg);
        size_t n_attached = 0;
        for (int32_t il = 0; il < (int32_t) layers.size(); ++il) {
            const struct { const char * name; ggml_tensor * w; } projs[3] = {
                { "ffn_gate_exps", layers[il].ffn_gate_exps },
                { "ffn_up_exps",   layers[il].ffn_up_exps   },
                { "ffn_down_exps", layers[il].ffn_down_exps },
            };
            for (const auto & pr : projs) {
                if (!pr.w || pr.w->ne[2] <= 1) {
                    continue;
                }
                std::vector<int32_t> se_vec;
                auto it_lb = littlebit.find(pr.w);
                if (it_lb != littlebit.end() && it_lb->second.se_ids != nullptr) {
                    const int64_t n_se = it_lb->second.se_ids->ne[0];
                    se_vec.resize((size_t) n_se);
                    ggml_backend_tensor_get(it_lb->second.se_ids, se_vec.data(), 0, (size_t) n_se * sizeof(int32_t));
                }
                const int32_t d_in     = (int32_t) pr.w->ne[0];
                const int32_t d_out    = (int32_t) pr.w->ne[1];
                const int32_t n_expert = (int32_t) pr.w->ne[2];
                if (rt->attach_projection(il, pr.name, d_out, d_in, n_expert,
                        se_vec.empty() ? nullptr : se_vec.data(), (int32_t) se_vec.size())) {
                    rt->bind_weight_tensor(il, pr.name, pr.w);
                    ++n_attached;
                }
            }
        }
        if (n_attached > 0) {
            rt->finalize();
            if (!dcfg.hp_gguf_path.empty()) {
                if (!rt->load_hp_gguf(dcfg.hp_gguf_path)) {
                    throw std::runtime_error(format("dynaexq: failed to load high-precision donor GGUF '%s'",
                            dcfg.hp_gguf_path.c_str()));
                }
            }
            const auto st = rt->aggregate_stats();
            LLAMA_LOG_INFO("%s: DynaExq enabled: projections=%zu, loaded_experts=%lld, pinned_se=%llu, budget=%.2f GiB, dtype=%s\n",
                    __func__, n_attached, (long long) rt->n_loaded_experts(),
                    (unsigned long long) st.pinned_super_experts,
                    (double) st.bytes_budget / (1024.0 * 1024.0 * 1024.0),
                    dcfg.hp_dtype == LLAMA_DYNAEXQ_DTYPE_F16 ? "F16" : "FP8_E4M3");
            dynaexq = std::move(rt);
        }
    }

    // EP: map the frozen PLE table. A read-only MAP_SHARED mapping with random-access advice: nothing is read until the lookup touches a row, and the pages are clean file cache the kernel can drop
    if (load_ctx->mapped_ctx) {
        auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        std::vector<ggml_backend_buffer_ptr> bufs;
        for (ggml_tensor * t = ggml_get_first_tensor(load_ctx->mapped_ctx.get()); t != nullptr; t = ggml_get_next_tensor(load_ctx->mapped_ctx.get(), t)) {
            const auto & w = ml.require_weight(ggml_get_name(t));
            std::unique_ptr<llama_mmap> mm = std::make_unique<llama_mmap>(ml.files.at(w.idx).get(), 0, false);
#ifdef MADV_RANDOM
            if (madvise(mm->addr(), mm->size(), MADV_RANDOM) != 0) {
                LLAMA_LOG_WARN("%s: madvise(MADV_RANDOM) on the mapped '%s' failed\n", __func__, ggml_get_name(t));
            }
#endif
            uint8_t * data = (uint8_t *) mm->addr() + w.offs;
            ggml_backend_buffer_t buf = ggml_backend_dev_buffer_from_host_ptr(cpu_dev, data, ggml_nbytes(t), ggml_nbytes(t));
            if (buf == nullptr) {
                throw std::runtime_error(format("%s: cannot map '%s'", __func__, ggml_get_name(t)));
            }
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_tensor_alloc(buf, t, data);
            shard_load.mapped_bytes += ggml_nbytes(t);
            bufs.emplace_back(buf);
            pimpl->mappings.emplace_back(std::move(mm));
            tensors_by_name.emplace_back(ggml_get_name(t), t);
        }
        pimpl->ctxs_bufs.emplace_back(std::move(load_ctx->mapped_ctx), std::move(bufs));
    }

    if (use_mmap_buffer) {
        for (size_t idx = 0; idx < ml.mappings.size(); idx++) {
            pimpl->mapping_paths.emplace_back(ml.files.at(idx)->path());
            pimpl->mappings.emplace_back(std::move(ml.mappings[idx]));
        }
    }

    // what this process paid for the load (the W13 shard-load test, the finetune log): bytes read from the file, tensor bytes held in buffers, tensor bytes that are a file mapping
    shard_load.file_bytes_read = 0;
    for (const auto & f : ml.files) {
        shard_load.file_bytes_read += f ? f->bytes_read() : 0;
    }
    shard_load.resident_bytes = 0;
    for (const auto & cb : pimpl->ctxs_bufs) {
        for (auto * t = ggml_get_first_tensor(cb.first.get()); t != nullptr; t = ggml_get_next_tensor(cb.first.get(), t)) {
            shard_load.resident_bytes += ggml_nbytes(t);
        }
    }
    shard_load.resident_bytes -= std::min<uint64_t>(shard_load.resident_bytes, shard_load.mapped_bytes);

    if (arch == LLM_ARCH_GLM_DSA && hparams.hc_mult > 0) {
        build_glm_dsa_absorb_weights();
        build_glm_mhc_splitk_weights();
        build_glm_router_f16_weights();
    }

    if (per_layer_tok_embd_s) {
        ggml_backend_tensor_get(per_layer_tok_embd_s, &per_layer_tok_embd_scale, 0, sizeof(per_layer_tok_embd_scale));
    }

    // Expert-sharded MoE TP: remap super-expert global IDs to local [0, e_count) (non-local -> -2)
    // and build a device-resident [e_count] lookup table {e_begin, ..., e_end - 1} for GPU routing.
    if (hparams.tp_moe_expert_count > 0 && hparams.tp_moe_expert_count < hparams.n_expert && !ml.no_alloc) {
        const int32_t eb = (int32_t) hparams.tp_moe_expert_begin;
        const int32_t ec = (int32_t) hparams.tp_moe_expert_count;
        const int32_t ee = eb + ec;
        for (auto & kv : littlebit) {
            if (kv.second.se_ids != nullptr) {
                const int64_t n_se = kv.second.se_ids->ne[0];
                std::vector<int32_t> sv((size_t) n_se);
                ggml_backend_tensor_get(kv.second.se_ids, sv.data(), 0, (size_t) n_se * sizeof(int32_t));
                int n_local_se = 0;
                for (int64_t k = 0; k < n_se; ++k) {
                    if (sv[(size_t) k] >= eb && sv[(size_t) k] < ee) {
                        sv[(size_t) k] -= eb;
                        n_local_se++;
                    } else {
                        sv[(size_t) k] = -2;
                    }
                }
                if (n_local_se == 0) {
                    kv.second.se_ids     = nullptr;
                    kv.second.se_weights = nullptr;
                } else {
                    ggml_backend_tensor_set(kv.second.se_ids, sv.data(), 0, (size_t) n_se * sizeof(int32_t));
                }
            }
        }
        ggml_backend_buffer_type_t tbl_buft = ggml_backend_cpu_buffer_type();
        if (!layers.empty() && layers[0].ffn_gate_inp != nullptr && layers[0].ffn_gate_inp->buffer != nullptr) {
            tbl_buft = ggml_backend_buffer_get_type(layers[0].ffn_gate_inp->buffer);
        }
        ggml_init_params tp_p = { ggml_tensor_overhead() * 4, nullptr, true };
        ctx_tp_moe = ggml_init(tp_p);
        tp_moe_expert_table = ggml_new_tensor_1d(ctx_tp_moe, GGML_TYPE_I32, ec);
        ggml_set_name(tp_moe_expert_table, "tp_moe_expert_table");
        buf_tp_moe = ggml_backend_alloc_ctx_tensors_from_buft(ctx_tp_moe, tbl_buft);
        std::vector<int32_t> tbl((size_t) ec);
        for (int32_t k = 0; k < ec; ++k) {
            tbl[(size_t) k] = eb + k;
        }
        ggml_backend_tensor_set(tp_moe_expert_table, tbl.data(), 0, (size_t) ec * sizeof(int32_t));
    }

    load_tensors_hadamard();

    load_ctx.reset();
    return true;
}

// mHC fn mat-vec (m = 24, k = hc * n_embd = 16384, one token): 24 rows give a handful of workgroups on a 40-CU GPU (14 us, 75 GB/s in the graph).
// The same bytes as n_split chunks of the contraction run as a batched mat-vec (4 chunks: 3 us in test-backend-ops) and GGML_OP_MHC_PRE adds the
// partial sums. That needs the weights chunk-major [k / n_split, m, n_split] (row m of chunk c = old row m, columns c*kc ..), which a view of the
// stored [k, m] cannot express (the mat-vec wants dims 0/1 contiguous), so it is built ONCE here as a derived per-layer tensor in the same buffer
// type (+1.57 MB per site, 141 MB per rank). LLAMA_GLM_MHC_SPLITK=<n> picks the chunk count (default 4; 0/1 = off; must divide k).
int glm_mhc_splitk_chunks() {
    const char * v = getenv("LLAMA_GLM_MHC_SPLITK");
    return v == nullptr || v[0] == '\0' ? 4 : atoi(v);
}

void llama_model::build_glm_mhc_splitk_weights() {
    const int n_split = glm_mhc_splitk_chunks();
    if (n_split <= 1) {
        return;
    }
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        auto & layer = layers[il];
        for (int which = 0; which < 2; ++which) {
            ggml_tensor *  w   = which == 0 ? layer.hc_attn_fn : layer.hc_ffn_fn;
            ggml_tensor *& out = which == 0 ? layer.hc_attn_fn_split : layer.hc_ffn_fn_split;
            if (!w || !w->buffer || w->type != GGML_TYPE_F32 || w->ne[2] != 1 || w->ne[0] % n_split != 0) {
                continue;
            }
            const int64_t K = w->ne[0], M = w->ne[1], kc = K / n_split;
            ggml_init_params ip = { ggml_tensor_overhead() * 2 + 1024, nullptr, true };
            ggml_context_ptr ctx_ptr(ggml_init(ip));
            ggml_tensor * t = ggml_new_tensor_3d(ctx_ptr.get(), GGML_TYPE_F32, kc, M, n_split);
            ggml_set_name(t, format("blk.%u.%s_split.weight", il, which == 0 ? "hc_attn_fn" : "hc_ffn_fn").c_str());
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_ptr.get(), ggml_backend_buffer_get_type(w->buffer));
            if (!buf) {
                LLAMA_LOG_WARN("%s: layer %u: no memory for the split-K mHC weights, decode keeps the single mat-vec\n", __func__, il);
                continue;
            }
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            std::vector<float> src((size_t) K * M), dst((size_t) K * M);
            ggml_backend_tensor_get(w, src.data(), 0, src.size() * sizeof(float));
            for (int64_t c = 0; c < n_split; ++c) {
                for (int64_t m = 0; m < M; ++m) {
                    memcpy(dst.data() + (size_t) (c * M + m) * kc, src.data() + (size_t) m * K + c * kc, (size_t) kc * sizeof(float));
                }
            }
            ggml_backend_tensor_set(t, dst.data(), 0, dst.size() * sizeof(float));
            out = t;
            std::vector<ggml_backend_buffer_ptr> bufs;
            bufs.emplace_back(buf);
            pimpl->ctxs_bufs.emplace_back(std::move(ctx_ptr), std::move(bufs));
        }
    }
}

// MoE router [n_embd, n_expert = 288] is F32 and read every token by a mat-vec of 4.7 MB (30 us, 46 per token, 1.4 ms). An F16 copy halves the
// bytes (~15 us). The copy is derived at load (not in the GGUF), the F32 original stays for the CPU / fallbacks, and the rounding (2^-11 relative per
// weight) can flip near-tied top-8 selections, so it is OPT-IN: LLAMA_GLM_ROUTER_F16=1. Gate it on perplexity (+-0.01) and the TP replicated-choice
// check before turning it on for a model.
bool glm_router_f16_enabled() {
    const char * v = getenv("LLAMA_GLM_ROUTER_F16");
    return v != nullptr && v[0] != '\0' && strcmp(v, "0") != 0;
}

void llama_model::build_glm_router_f16_weights() {
    if (!glm_router_f16_enabled()) {
        return;
    }
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        auto & layer = layers[il];
        ggml_tensor * w = layer.ffn_gate_inp;
        if (!w || !w->buffer || w->type != GGML_TYPE_F32 || w->ne[2] != 1 || w->ne[3] != 1 || strstr(ggml_backend_buffer_name(w->buffer), "REPACK") != nullptr) {
            continue;
        }
        const int64_t K = w->ne[0], M = w->ne[1];
        ggml_init_params ip = { ggml_tensor_overhead() * 2 + 1024, nullptr, true };
        ggml_context_ptr ctx_ptr(ggml_init(ip));
        ggml_tensor * t = ggml_new_tensor_2d(ctx_ptr.get(), GGML_TYPE_F16, K, M);
        ggml_set_name(t, format("blk.%u.ffn_gate_inp_f16.weight", il).c_str());
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_ptr.get(), ggml_backend_buffer_get_type(w->buffer));
        if (!buf) {
            LLAMA_LOG_WARN("%s: layer %u: no memory for the F16 router, keeping F32\n", __func__, il);
            continue;
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::vector<float> src((size_t) K * M);
        std::vector<ggml_fp16_t> dst((size_t) K * M);
        ggml_backend_tensor_get(w, src.data(), 0, src.size() * sizeof(float));
        ggml_fp32_to_fp16_row(src.data(), dst.data(), (int64_t) src.size());
        ggml_backend_tensor_set(t, dst.data(), 0, dst.size() * sizeof(ggml_fp16_t));
        layer.ffn_gate_inp_f16 = t;
        std::vector<ggml_backend_buffer_ptr> bufs;
        bufs.emplace_back(buf);
        pimpl->ctxs_bufs.emplace_back(std::move(ctx_ptr), std::move(bufs));
    }
}

// Absorbed-MLA decode (src/models/glm-dsa.cpp) needs W_k^T per head: [hk, n_lora_kv, n_head_local] with the contraction (hk) contiguous.
// wkv_b is [n_lora_kv, n_head_local * (hk + hv)] in whatever type the GGUF has (Q4_K, Q6_K, ...); the transpose of its K rows is built ONCE
// here, dequantized to F32 (exact; a few MB per layer), as an extra per-layer tensor (layer.wk_b, unused by glm-dsa otherwise) in the same
// buffer type as wkv_b. It is not in the GGUF, and it is built from the rank's own wkv_b shard so it is TP-aware. The V side keeps using
// wkv_b through strided views.
void llama_model::build_glm_dsa_absorb_weights() {
    const int64_t hk = hparams.n_embd_head_qk_nope_dsa, hv = hparams.n_embd_head_v();
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        auto & layer = layers[il];
        ggml_tensor * w = layer.wkv_b;
        if (!w || !w->buffer || (w->ne[1] % (hk + hv)) != 0) {
            continue;
        }
        if (strstr(ggml_backend_buffer_name(w->buffer), "REPACK") != nullptr) {
            continue; // CPU repacked weights cannot be read back in their original layout: decode keeps the expand path
        }
        const ggml_type_traits * tr = ggml_get_type_traits(w->type);
        if (w->type != GGML_TYPE_F32 && !(tr && tr->to_float)) {
            continue;
        }
        const int64_t lora = w->ne[0], nh = w->ne[1] / (hk + hv);

        const bool need_v = w->type != GGML_TYPE_F32; // F32 wkv_b: the V side uses views of it directly
        // Store derived absorbed weights in F16 for non-F32 wkv_b (halves VRAM and decode read bandwidth;
        // F16's 11-bit mantissa is exact for F16 weights and adds <= 2^-11 relative rounding on quantized wkv_b).
        // Set LLAMA_GLM_DSA_ABSORB_F32=1 to keep exact F32.
        const char * f32_env = getenv("LLAMA_GLM_DSA_ABSORB_F32");
        const bool use_f16 = (w->type != GGML_TYPE_F32) && !(f32_env && f32_env[0] != '\0' && strcmp(f32_env, "0") != 0);
        const ggml_type absorb_type = use_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;

        ggml_init_params ip = { ggml_tensor_overhead() * 3 + 1024, nullptr, true };
        ggml_context_ptr ctx_ptr(ggml_init(ip));
        ggml_tensor * t  = ggml_new_tensor_3d(ctx_ptr.get(), absorb_type, hk, lora, nh);
        ggml_tensor * tv = need_v ? ggml_new_tensor_3d(ctx_ptr.get(), absorb_type, lora, hv, nh) : nullptr;
        ggml_set_name(t, format("blk.%u.attn_k_b_absorb.weight", il).c_str());
        if (tv) ggml_set_name(tv, format("blk.%u.attn_v_b_absorb.weight", il).c_str());
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_ptr.get(), ggml_backend_buffer_get_type(w->buffer));
        if (!buf) {
            LLAMA_LOG_WARN("%s: layer %u: no memory for the absorbed K weights, decode keeps the expand path\n", __func__, il);
            continue;
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        // Bulk transfer the entire wkv_b tensor once instead of nh*(hk+hv) per-row GPU->CPU copies (32k syncs/layer).
        const size_t row_bytes = ggml_row_size(w->type, lora);
        const size_t n_rows    = (size_t) nh * (size_t) (hk + hv);
        std::vector<uint8_t> raw_all(n_rows * row_bytes);
        ggml_backend_tensor_get(w, raw_all.data(), 0, raw_all.size());

        std::vector<float> row((size_t) lora);
        std::vector<float> out((size_t) hk * lora * nh), outv(need_v ? (size_t) lora * hv * nh : 0);
        for (int64_t h = 0; h < nh; ++h) {
            for (int64_t d = 0; d < hk + hv; ++d) {
                const uint8_t * raw_row = raw_all.data() + (size_t) (h * (hk + hv) + d) * row_bytes;
                if (w->type == GGML_TYPE_F32) {
                    memcpy(row.data(), raw_row, row_bytes);
                } else {
                    tr->to_float(raw_row, row.data(), lora);
                }
                if (d >= hk) { // V rows are already [lora] contiguous: [lora, hv, n_head]
                    if (need_v) memcpy(outv.data() + (size_t) (h * hv + (d - hk)) * lora, row.data(), (size_t) lora * sizeof(float));
                    continue;
                }
                for (int64_t l = 0; l < lora; ++l) {
                    out[(size_t) (h * lora + l) * hk + d] = row[l];
                }
            }
        }
        if (use_f16) {
            std::vector<ggml_fp16_t> out_f16(out.size());
            ggml_fp32_to_fp16_row(out.data(), out_f16.data(), (int64_t) out.size());
            ggml_backend_tensor_set(t, out_f16.data(), 0, out_f16.size() * sizeof(ggml_fp16_t));
            if (tv) {
                std::vector<ggml_fp16_t> outv_f16(outv.size());
                ggml_fp32_to_fp16_row(outv.data(), outv_f16.data(), (int64_t) outv.size());
                ggml_backend_tensor_set(tv, outv_f16.data(), 0, outv_f16.size() * sizeof(ggml_fp16_t));
                layer.wv_b = tv;
            }
        } else {
            ggml_backend_tensor_set(t, out.data(), 0, out.size() * sizeof(float));
            if (tv) {
                ggml_backend_tensor_set(tv, outv.data(), 0, outv.size() * sizeof(float));
                layer.wv_b = tv;
            }
        }
        layer.wk_b = t;
        std::vector<ggml_backend_buffer_ptr> bufs;
        bufs.emplace_back(buf);
        pimpl->ctxs_bufs.emplace_back(std::move(ctx_ptr), std::move(bufs));
    }
}


// read and check the prism.hadamard metadata, and record the folded weights (load_tensors_hadamard makes the tensors)
void llama_model_base::load_hparams_hadamard(llama_model_loader & ml) {
    uint32_t hadamard_version = 0;
    ml.get_key(LLM_KV_PRISM_HADAMARD_TIED_OUTPUT, hdmd.tied_output, false);
    if (ml.get_key(LLM_KV_PRISM_HADAMARD_VERSION, hadamard_version, false)) {
        if (hadamard_version != 1 && hadamard_version != 2) {
            throw std::runtime_error(format("unsupported prism.hadamard.version: %u", hadamard_version));
        }

        // the rotation blocks of the inputs of ffn_down, attn_output and ssm_out would straddle the device slices,
        // and the sign vectors and the grouped GDN head order of ssm_out have no tensor split state
        if (split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("LLAMA_SPLIT_MODE_TENSOR is not supported for models with Hadamard-folded weights (prism.hadamard), use -sm layer");
        }

        if ((hadamard_version == 2) != hdmd.tied_output) {
            throw std::runtime_error("prism.hadamard version 2 requires tied_output=true; version 1 forbids it");
        }
        if (hdmd.tied_output && ml.get_weight("output.weight")) {
            throw std::runtime_error("prism.hadamard.tied_output requires output.weight to be absent");
        }

        uint32_t block_size = 0;
        std::string transform;
        std::string axis;
        std::string sign_mode;
        std::vector<std::string> weight_names;

        ml.get_key(LLM_KV_PRISM_HADAMARD_BLOCK_SIZE, block_size);
        ml.get_key(LLM_KV_PRISM_HADAMARD_TRANSFORM, transform);
        ml.get_key(LLM_KV_PRISM_HADAMARD_AXIS, axis);
        ml.get_key(LLM_KV_PRISM_HADAMARD_SIGN_MODE, sign_mode);
        ml.get_arr(LLM_KV_PRISM_HADAMARD_WEIGHT_NAMES, weight_names);

        if (block_size == 0 || (block_size & (block_size - 1)) != 0) {
            throw std::runtime_error(format("invalid prism.hadamard.block_size: %u", block_size));
        }
        if (transform != "normalized-sylvester-walsh-hadamard") {
            throw std::runtime_error(format("unsupported prism.hadamard.transform: %s", transform.c_str()));
        }
        if (axis != "input-last-dimension") {
            throw std::runtime_error(format("unsupported prism.hadamard.axis: %s", axis.c_str()));
        }
        if (sign_mode != "identity" && sign_mode != "explicit") {
            throw std::runtime_error(format("unsupported prism.hadamard.sign_mode: %s", sign_mode.c_str()));
        }
        if (weight_names.empty()) {
            throw std::runtime_error("prism.hadamard.weight_names is empty");
        }

        if (sign_mode == "explicit") {
            std::vector<int32_t> sign_widths;
            std::vector<int32_t> sign_values;
            ml.get_arr(LLM_KV_PRISM_HADAMARD_SIGN_WIDTHS, sign_widths);
            ml.get_arr(LLM_KV_PRISM_HADAMARD_SIGN_VALUES, sign_values);
            // explicit mode with no widths gives an empty sign table, which acts as identity and changes the model
            if (sign_widths.empty()) {
                throw std::runtime_error("prism.hadamard.sign_mode is explicit but sign_widths is empty");
            }
            size_t off = 0;
            for (const int32_t width : sign_widths) {
                if (width <= 0 || (uint32_t) width % block_size != 0 || off + width > sign_values.size()) {
                    throw std::runtime_error(format("invalid prism.hadamard sign width: %d", width));
                }
                if (hdmd.sign_data.count(width)) {
                    throw std::runtime_error(format("duplicate prism.hadamard sign width: %d", width));
                }
                auto & vec = hdmd.sign_data[width];
                vec.assign(sign_values.begin() + off, sign_values.begin() + off + width);
                for (const int32_t v : vec) {
                    if (v != 1 && v != -1) {
                        throw std::runtime_error("prism.hadamard sign values must be +/-1");
                    }
                }
                off += width;
            }
            if (off != sign_values.size()) {
                throw std::runtime_error("prism.hadamard.sign_values length mismatch");
            }
        }

        ml.get_key(LLM_KV_PRISM_HADAMARD_GDN_V_GROUPED, hdmd.gdn_v_grouped, false);

        // only build_lora_mm/build_lora_mm_id apply the transform: refuse archs and tensor kinds that can skip them
        switch (arch) {
            case LLM_ARCH_LFM3:
            case LLM_ARCH_LLAMA:
            case LLM_ARCH_QWEN3:
            case LLM_ARCH_QWEN3MOE:
            case LLM_ARCH_QWEN35:
            case LLM_ARCH_QWEN35MOE:
            case LLM_ARCH_QWEN3NEXT:
            case LLM_ARCH_QWEN4EXP:
                break;
            default:
                throw std::runtime_error(format(
                    "prism.hadamard: arch '%s' is not verified to apply the activation transform to all folded weights",
                    llm_arch_name(arch)));
        }

        // a folded weight W_f = W*D*H is the weight W with the +1/-1 signs D and the normalized block Hadamard H folded in
        // H*H = I and D*D = I, so W*x = W_f*(H*(D*x)): the graph applies D, then H, to the matmul input
        const auto is_foldable_weight = [](const std::string & name) {
            static const char * kinds[] = {
                "attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate", "attn_qkv_gate", "attn_output",
                "ffn_gate", "ffn_up", "ffn_down",
                "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_up_exps",
                "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
                "ssm_out",
                "shortconv.in_proj", "shortconv.out_proj",
            };
            if (name == "output.weight") {
                return true; // the output head is built through build_lora_mm in every arch
            }
            if (name.compare(0, 4, "blk.") != 0) {
                return false;
            }
            size_t pos = 4;
            while (pos < name.size() && isdigit((unsigned char) name[pos])) {
                pos++;
            }
            if (pos == 4 || pos >= name.size() || name[pos] != '.') {
                return false;
            }
            pos++;
            for (const char * kind : kinds) {
                const std::string suffix = std::string(kind) + ".weight";
                if (name.compare(pos, std::string::npos, suffix) == 0) {
                    return true;
                }
            }
            return false;
        };

        for (const auto & weight_name : weight_names) {
            if (!is_foldable_weight(weight_name)) {
                throw std::runtime_error(format(
                    "prism.hadamard: weight '%s' is not on a verified Hadamard-aware matmul path", weight_name.c_str()));
            }
            if (!hdmd.weight_blocks.emplace(weight_name, block_size).second) {
                throw std::runtime_error(format("duplicate prism.hadamard weight: %s", weight_name.c_str()));
            }
        }

        // tables read by row lookup store latent rows: the inverse transform goes on the lookup result
        std::vector<std::string> inverse_names;
        ml.get_arr(LLM_KV_PRISM_HADAMARD_INVERSE_WEIGHT_NAMES, inverse_names, false);
        for (const auto & name : inverse_names) {
            // the graph applies the inverse only after the token-embedding lookup, other latent tables stay rotated
            if (name != "token_embd.weight") {
                throw std::runtime_error(format(
                    "prism.hadamard: weight '%s' is not a verified inverse-after-lookup table", name.c_str()));
            }
            if (hdmd.weight_blocks.count(name) || !hdmd.inverse_blocks.emplace(name, block_size).second) {
                throw std::runtime_error(format("duplicate prism.hadamard inverse weight: %s", name.c_str()));
            }
        }
    }

    if (hdmd.tied_output) {
        if (hadamard_version != 2) {
            throw std::runtime_error("prism.hadamard.tied_output requires version 2");
        }
        const auto it = hdmd.inverse_blocks.find("token_embd.weight");
        if (it == hdmd.inverse_blocks.end()) {
            throw std::runtime_error("prism.hadamard.tied_output requires a latent token embedding");
        }
        hdmd.weight_blocks.emplace("token_embd.weight", it->second);
    } else if (hdmd.inverse_blocks.count("token_embd.weight") && !ml.get_weight("output.weight")) {
        throw std::runtime_error("a tied Hadamard output requires version 2 and tied_output=true");
    }
}

// make one Hadamard matrix per block size and one sign vector per width (the GGUF does not contain them)
// each tensor goes on the buffer type of its weights (never a CPU extra type), and each transform goes in hdmd.rot or hdmd.inv
void llama_model_base::load_tensors_hadamard() {
    if (hdmd.weight_blocks.empty() && hdmd.inverse_blocks.empty()) {
        return;
    }

    struct hadamard_rotation {
        uint32_t block_size;
        ggml_backend_buffer_type_t buft;
        ggml_tensor * tensor;
    };

    std::vector<hadamard_rotation> rotations;
    std::map<std::pair<uint32_t, ggml_backend_buffer_type_t>, ggml_tensor *> sign_tensors;

    const std::pair<const std::unordered_map<std::string, uint32_t> *, llama_hadamard_rotations *> groups[] = {
        { &hdmd.weight_blocks,  &hdmd.rot },
        { &hdmd.inverse_blocks, &hdmd.inv  },
    };
    // inverse transforms use the buffer type of the forward rotations, not the host type of a CPU-mapped table (no PCIe round trip per token)
    ggml_backend_buffer_type_t preferred_buft = nullptr;

    for (const auto & [blocks, target] : groups) {
        for (const auto & entry : *blocks) {
            const std::string & weight_name = entry.first;
            const uint32_t block_size = entry.second;
            const ggml_tensor * weight = get_tensor(weight_name.c_str());
            if (hdmd.tied_output && weight_name == "token_embd.weight") {
                weight = target == &hdmd.rot ? output : tok_embd;
                if (!weight || strcmp(weight->name, "token_embd.weight") != 0) {
                    throw std::runtime_error("prism.hadamard.tied_output is not bound to the token embedding");
                }
            }
            if (weight == nullptr) {
                throw std::runtime_error(format("prism.hadamard weight not found: %s", weight_name.c_str()));
            }
            if (weight->ne[0] % block_size != 0) {
                throw std::runtime_error(format(
                    "prism.hadamard block size %u does not divide input dimension %lld for %s",
                    block_size, (long long) weight->ne[0], weight_name.c_str()));
            }
            if (weight->buffer == nullptr) {
                throw std::runtime_error(format("prism.hadamard weight has no buffer: %s", weight_name.c_str()));
            }

            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(weight->buffer);
            // CPU extra buffer types (e.g. CPU_REPACK) only accept tensors they can repack
            if (ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft)) {
                if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    buft = ggml_backend_dev_buffer_type(dev);
                }
            }
            if (target == &hdmd.rot) {
                preferred_buft = buft;
            } else if (preferred_buft) {
                buft = preferred_buft;
            }
            auto it = std::find_if(rotations.begin(), rotations.end(),
                    [block_size, buft](const hadamard_rotation & rotation) {
                        return rotation.block_size == block_size && rotation.buft == buft;
                    });

            if (it == rotations.end()) {
                ggml_init_params params = {
                    /*.mem_size   =*/ ggml_tensor_overhead(),
                    /*.mem_buffer =*/ NULL,
                    /*.no_alloc   =*/ true,
                };
                ggml_context_ptr ctx { ggml_init(params) };
                if (!ctx) {
                    throw std::runtime_error("failed to create Hadamard rotation context");
                }

                ggml_tensor * rotation = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, block_size, block_size);
                char rotation_name[GGML_MAX_NAME];
                snprintf(rotation_name, sizeof(rotation_name), "prism.hadamard.%u", block_size);
                ggml_set_name(rotation, rotation_name);

                ggml_backend_buffer_ptr buffer { ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft) };
                if (!buffer) {
                    throw std::runtime_error(format("unable to allocate %s Hadamard rotation buffer", ggml_backend_buft_name(buft)));
                }
                ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

                std::vector<float> data((size_t) block_size * block_size);
                const float scale = 1.0f / sqrtf((float) block_size);
                for (uint32_t row = 0; row < block_size; ++row) {
                    for (uint32_t col = 0; col < block_size; ++col) {
                        uint32_t parity = row & col;
                        parity ^= parity >> 16;
                        parity ^= parity >> 8;
                        parity ^= parity >> 4;
                        parity ^= parity >> 2;
                        parity ^= parity >> 1;
                        data[(size_t) row * block_size + col] = (parity & 1) ? -scale : scale;
                    }
                }
                ggml_backend_tensor_set(rotation, data.data(), 0, data.size() * sizeof(float));

                std::vector<ggml_backend_buffer_ptr> buffers;
                buffers.emplace_back(std::move(buffer));
                pimpl->ctxs_bufs.emplace_back(std::move(ctx), std::move(buffers));
                rotations.push_back({ block_size, buft, rotation });
                it = std::prev(rotations.end());
            }

            ggml_tensor * sign_tensor = nullptr;
            if (!hdmd.sign_data.empty()) {
                const uint32_t width = (uint32_t) weight->ne[0];
                const auto sd = hdmd.sign_data.find(width);
                if (sd == hdmd.sign_data.end()) {
                    throw std::runtime_error(format(
                        "prism.hadamard has no sign vector for width %u (%s)", width, weight_name.c_str()));
                }
                const auto key = std::make_pair(width, buft);
                auto st = sign_tensors.find(key);
                if (st == sign_tensors.end()) {
                    ggml_init_params params = {
                        /*.mem_size   =*/ ggml_tensor_overhead(),
                        /*.mem_buffer =*/ NULL,
                        /*.no_alloc   =*/ true,
                    };
                    ggml_context_ptr ctx { ggml_init(params) };
                    if (!ctx) {
                        throw std::runtime_error("failed to create Hadamard sign context");
                    }

                    ggml_tensor * signs = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, width);
                    char sign_name[GGML_MAX_NAME];
                    snprintf(sign_name, sizeof(sign_name), "prism.hadamard.signs.%u", width);
                    ggml_set_name(signs, sign_name);

                    ggml_backend_buffer_ptr buffer { ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft) };
                    if (!buffer) {
                        throw std::runtime_error(format("unable to allocate %s Hadamard sign buffer", ggml_backend_buft_name(buft)));
                    }
                    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

                    std::vector<float> data(width);
                    for (uint32_t i = 0; i < width; ++i) {
                        data[i] = (float) sd->second[i];
                    }
                    ggml_backend_tensor_set(signs, data.data(), 0, data.size() * sizeof(float));

                    std::vector<ggml_backend_buffer_ptr> buffers;
                    buffers.emplace_back(std::move(buffer));
                    pimpl->ctxs_bufs.emplace_back(std::move(ctx), std::move(buffers));
                    st = sign_tensors.emplace(key, signs).first;
                }
                sign_tensor = st->second;
            }

            llama_hadamard_transform transform { it->tensor, sign_tensor };
            // the GDN output projection reads its value heads in tiled order, see set_gdn_v_perm
            if (hdmd.gdn_v_grouped && weight_name.find(".ssm_out.") != std::string::npos &&
                !transform.set_gdn_v_perm(weight->ne[0], hparams.ssm_dt_rank, hparams.ssm_n_group)) {
                throw std::runtime_error(format("prism.hadamard: bad GDN head geometry for %s", weight_name.c_str()));
            }
            target->emplace(weight, transform);
        }
    }

    LLAMA_LOG_INFO("%s: loaded %zu Hadamard-folded weight(s) (%zu inverse-lookup) using %zu rotation(s) and %zu sign vector(s)\n",
            __func__, hdmd.rot.size() + hdmd.inv.size(), hdmd.inv.size(), rotations.size(), sign_tensors.size());
}



ggml_tensor * llama_model_base::create_tensor(llama_model_loader & ml, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    const buft_list_t * buft_list_layer = nullptr;
    if (tn.bid != -1) {
        // blocks that are not model layers (e.g. the blocks of a head) go with the output
        buft_list_layer = (size_t) tn.bid < pimpl->dev_layer.size() ? pimpl->dev_layer.at(tn.bid).buft_list : pimpl->dev_output.buft_list;
    }

    ggml_tensor * t_meta = ml.get_tensor_meta(tn.str().c_str());
    if (!t_meta && load_ctx && !(flags & llama_model_loader::TENSOR_SKIP)) {
        if (ggml_tensor * ph = load_ctx->try_factorized_or_overlay(tn, ne, nullptr)) {
            return ph;
        }
    }

    // EP: the frozen PLE table lives in its own context that is never allocated; mapped read-only after load
    if (t_meta && load_ctx && ml.tp_active() && ml.tp->map_frozen && tn.tensor == LLM_TENSOR_PER_LAYER_TOKEN_EMBD) {
        if (!load_ctx->mapped_ctx) {
            ggml_init_params ip = { ggml_tensor_overhead() * 4 + 1024, nullptr, true };
            load_ctx->mapped_ctx.reset(ggml_init(ip));
        }
        return ml.create_tensor(load_ctx->mapped_ctx.get(), tn.str(), ne, flags);
    }

    // Base-weight ZeRO-3 shard-at-load: keep eligible trainable weights on CPU host mapping and record target device
    ggml_backend_dev_t zero3_dev_of = nullptr;
    const buft_list_t * use_buft_input  = pimpl->dev_input.buft_list;
    const buft_list_t * use_buft_output = pimpl->dev_output.buft_list;
    const buft_list_t * use_buft_layer  = buft_list_layer;
    if (t_meta && load_ctx && params.zero3_shard_load && load_ctx->zero3_shard_eligible(tn.tensor, t_meta, flags & TENSOR_DUPLICATED)) {
        const llm_tensor_info info = llm_tensor_info_for(tn.tensor);
        const buft_list_t * orig_list =
            info.layer == LLM_TENSOR_LAYER_INPUT  ? use_buft_input :
            info.layer == LLM_TENSOR_LAYER_OUTPUT ? use_buft_output : use_buft_layer;
        if (orig_list && !orig_list->empty()) {
            ggml_backend_buffer_type_t orig_buft = llama_model_loader::select_weight_buft(hparams, t_meta, nullptr, info.op, orig_list);
            ggml_backend_dev_t d = orig_buft ? ggml_backend_buft_get_device(orig_buft) : nullptr;
            if (d && ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                zero3_dev_of    = d;
                use_buft_input  = &pimpl->cpu_buft_list;
                use_buft_output = &pimpl->cpu_buft_list;
                use_buft_layer  = &pimpl->cpu_buft_list;
            }
        }
    }

    ggml_tensor * t = ml.create_tensor(
        hparams, &pimpl->cpu_buft_list, use_buft_input, use_buft_output, use_buft_layer,
        tn, ne, flags);

    if (t && zero3_dev_of) {
        zero3_dev[t] = zero3_dev_of;
    }

    if (t && load_ctx && (ne.size() == 2 || ne.size() == 3) && littlebit.find(t) == littlebit.end()) {
        load_ctx->try_factorized_or_overlay(tn, ne, t);
    }

    if (tn.suffix == nullptr || strcmp(tn.suffix, "weight") != 0 || (flags & llama_model_loader::TENSOR_NO_SCALE)) {
        return t;
    }
    const ggml_op op = llm_tensor_info_for(tn.tensor).op;
    if (op != GGML_OP_MUL_MAT && op != GGML_OP_MUL_MAT_ID) {
        return t;
    }
    if (t == nullptr && !(flags & llama_model_loader::TENSOR_SKIP)) {
        return t;
    }

    const int scale_flags = TENSOR_NOT_REQUIRED | (flags & (TENSOR_SKIP | TENSOR_DUPLICATED));
    const std::pair<const char *, std::unordered_map<const ggml_tensor *, ggml_tensor *> *> scale_suffixes[] = {
        { "scale",       &w_scales.scale       },
        { "input_scale", &w_scales.input_scale },
    };
    for (const auto & [suffix, map] : scale_suffixes) {
        const LLM_TN_IMPL tn_s(tn.arch, tn.tensor, suffix, tn.bid, tn.xid);
        const std::string name = tn_s.str();
        const ggml_tensor * meta = ml.get_tensor_meta(name.c_str());
        const int64_t * sne = nullptr;
        if (meta != nullptr) {
            sne = meta->ne;
        } else {
            const int64_t tid = gguf_find_tensor(ml.metadata, name.c_str());
            if (tid == -1) {
                continue;
            }
            sne = gguf_get_tensor_ne(ml.metadata, tid);
        }
        ggml_tensor * s = ml.create_tensor(
            hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, buft_list_layer,
            tn_s, {sne[0], sne[1], sne[2], sne[3]}, scale_flags);
        if (t != nullptr && s != nullptr) {
            if (s->type != GGML_TYPE_F32) {
                throw std::runtime_error(format("scale tensor %s must be F32", s->name));
            }
            if (strcmp(suffix, "input_scale") == 0 && !ggml_is_scalar(s) &&
                    !(op == GGML_OP_MUL_MAT_ID && ggml_is_vector(s) && s->ne[0] == t->ne[2])) {
                throw std::runtime_error(format("input scale tensor %s must be scalar or have one value per expert", s->name));
            }
            (*map)[t] = s;
        }
    }

    return t;
}

std::string llama_model::arch_name() const {
    return llm_arch_name(arch);
}

std::string llama_model::type_name() const {
    return llm_type_name(type);
}

std::string llama_model::desc() const {
    return pimpl->desc_str;
}

llama_ftype llama_model::ftype() const {
    return pimpl->ftype;
}

size_t llama_model::size() const {
    return pimpl->n_bytes;
}

size_t llama_model::n_tensors() const {
    return tensors_by_name.size();
}

size_t llama_model::n_devices() const {
    return devices.size();
}

bool llama_model::release_host_pages(const struct ggml_tensor * t, size_t off, size_t len) const {
#ifdef __linux__
    // Best-effort by design: a slice smaller than a page frees nothing (the page is shared with a neighbour);
    // such tensors are negligible against the large matrices this exists for, and the caller ignores the result.
    if (!t || !t->data || len == 0) { return false; }
    const uintptr_t lo = (uintptr_t) t->data + off, hi = lo + len;
    for (const auto & m : pimpl->mappings) {
        const uintptr_t base = (uintptr_t) m->addr();
        if (lo < base || hi > base + m->size()) { continue; }
        const uintptr_t page = (uintptr_t) sysconf(_SC_PAGESIZE);
        const uintptr_t a = (lo + page - 1) & ~(page - 1), b = hi & ~(page - 1);   // whole pages inside the range only: a boundary page is shared with the neighbouring tensor
        return b > a && madvise((void *) a, b - a, MADV_DONTNEED) == 0;
    }
#else
    (void) t; (void) off; (void) len;
#endif
    return false;
}


const float * llama_model::tensor_split() const {
    return params.tensor_split;
}

uint32_t llama_model::n_gpu_layers() const {
    // note: plus 1 for the "output" layer
    return params.n_gpu_layers >= 0 ? params.n_gpu_layers : hparams.n_layer_all + 1;
}

llama_split_mode llama_model::split_mode() const {
    return params.split_mode;
}

llama_load_mode llama_model::load_mode() const {
    return params.load_mode;
}

std::vector<llama_model::mapping> llama_model::get_mappings() const {
    std::vector<mapping> res;
    for (size_t i = 0; i < pimpl->mappings.size(); i++) {
        res.push_back({ pimpl->mapping_paths[i], pimpl->mappings[i]->addr(), pimpl->mappings[i]->size() });
    }
    return res;
}

bool llama_model::no_alloc() const {
    return params.no_alloc;
}

bool llama_model::no_host() const {
    return params.no_host;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_model::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & [ctx, bufs] : pimpl->ctxs_bufs) {
        if (no_alloc()) {
            GGML_ASSERT(bufs.size() == 1);
            ggml_backend_buffer_t buf = bufs[0].get();
            GGML_ASSERT(ggml_backend_buffer_get_base(buf) == nullptr);
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
            ret[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        } else {
            for (const auto & buf : bufs) {
                // GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) != nullptr); // multi_buffer does not have a defined base
                ret[ggml_backend_buffer_get_type(buf.get())] += ggml_backend_buffer_get_size(buf.get());
            }
        }
    }
    return ret;
}

size_t llama_model::lazy_size() const {
    return pimpl->lazy_size;
}

uint64_t llama_model::n_elements() const {
    return pimpl->n_elements;
}

void llama_model::print_info() const {
    const std::string rope_scaling_type = llama_rope_scaling_type_name(hparams.rope_scaling_type_train);

    auto print_f = [](const std::function<int32_t(uint32_t)> & f, uint32_t n) {
        bool is_var = false;

        std::vector<int32_t> v;
        for (uint32_t i = 0; i < n; ++i) {
            v.push_back(f(i));
            if (v[i] != v[0]) {
                is_var = true;
            }
        }

        std::stringstream ss;

        if (is_var) {
            ss << "[";
            for (uint32_t i = 0; i < n; ++i) {
                ss << v[i];
                if (i < n - 1) {
                    ss << ", ";
                }
            }
            ss << "]";
        } else {
            ss << v[0];
        }

        return ss.str();
    };

    // hparams
    LLAMA_LOG_INFO("%s: arch                  = %s\n",     __func__, arch_name().c_str());
    LLAMA_LOG_INFO("%s: vocab_only            = %d\n",     __func__, hparams.vocab_only);
    LLAMA_LOG_INFO("%s: no_alloc              = %d\n",     __func__, no_alloc());

    if (!hparams.vocab_only) {
        LLAMA_LOG_INFO("%s: n_ctx_train           = %u\n",     __func__, hparams.n_ctx_train);
        LLAMA_LOG_INFO("%s: n_embd_inp            = %u\n",     __func__, hparams.n_embd_inp());
        LLAMA_LOG_INFO("%s: n_embd                = %u\n",     __func__, hparams.n_embd);
        LLAMA_LOG_INFO("%s: n_embd_out            = %u\n",     __func__, hparams.n_embd_out());
        LLAMA_LOG_INFO("%s: n_layer               = %u\n",     __func__, hparams.n_layer());
        LLAMA_LOG_INFO("%s: n_layer_all           = %u\n",     __func__, hparams.n_layer_all);
        LLAMA_LOG_INFO("%s: n_head                = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_head(il);    }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_head_kv             = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_head_kv(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_rot                 = %u\n",     __func__, hparams.n_rot_full);
        LLAMA_LOG_INFO("%s: n_swa                 = %u\n",     __func__, hparams.n_swa);
        LLAMA_LOG_INFO("%s: is_swa_any            = %u\n",     __func__, hparams.is_swa_any());
        LLAMA_LOG_INFO("%s: non_causal_type       = %d\n",     __func__, hparams.non_causal_type);
        LLAMA_LOG_INFO("%s: n_embd_head_k         = %u\n",     __func__, hparams.n_embd_head_k_full);
        LLAMA_LOG_INFO("%s: n_embd_head_v         = %u\n",     __func__, hparams.n_embd_head_v_full);
        LLAMA_LOG_INFO("%s: n_gqa                 = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_gqa(il);        }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_embd_k_gqa          = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_embd_k_gqa(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_embd_v_gqa          = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_embd_v_gqa(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: f_norm_eps            = %.1e\n",   __func__, hparams.f_norm_eps);
        LLAMA_LOG_INFO("%s: f_norm_rms_eps        = %.1e\n",   __func__, hparams.f_norm_rms_eps);
        LLAMA_LOG_INFO("%s: f_clamp_kqv           = %.1e\n",   __func__, hparams.f_clamp_kqv);
        LLAMA_LOG_INFO("%s: f_max_alibi_bias      = %.1e\n",   __func__, hparams.f_max_alibi_bias);
        LLAMA_LOG_INFO("%s: f_logit_scale         = %.1e\n",   __func__, hparams.f_logit_scale);
        LLAMA_LOG_INFO("%s: f_attn_scale          = %.1e\n",   __func__, hparams.f_attention_scale);
        LLAMA_LOG_INFO("%s: f_attn_value_scale    = %.4f\n",   __func__, hparams.f_attn_value_scale);
        LLAMA_LOG_INFO("%s: n_ff                  = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_ff(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_expert              = %u\n",     __func__, hparams.n_expert);
        LLAMA_LOG_INFO("%s: n_expert_used         = %u\n",     __func__, hparams.n_expert_used());
        LLAMA_LOG_INFO("%s: n_expert_groups       = %d\n",     __func__, hparams.n_expert_groups);
        LLAMA_LOG_INFO("%s: n_group_used          = %d\n",     __func__, hparams.n_group_used);
        LLAMA_LOG_INFO("%s: causal attn           = %d\n",     __func__, hparams.causal_attn);
        LLAMA_LOG_INFO("%s: pooling type          = %d\n",     __func__, hparams.pooling_type);
        LLAMA_LOG_INFO("%s: rope type             = %d\n",     __func__, hparams.rope_type);
        LLAMA_LOG_INFO("%s: rope scaling          = %s\n",     __func__, rope_scaling_type.c_str());
        LLAMA_LOG_INFO("%s: freq_base_train       = %.1f\n",   __func__, hparams.rope_freq_base_train);
        LLAMA_LOG_INFO("%s: freq_scale_train      = %g\n",     __func__, hparams.rope_freq_scale_train);
        if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
            LLAMA_LOG_INFO("%s: freq_base_swa         = %.1f\n",   __func__, hparams.rope_freq_base_train_swa);
            LLAMA_LOG_INFO("%s: freq_scale_swa        = %g\n",     __func__, hparams.rope_freq_scale_train_swa);
            LLAMA_LOG_INFO("%s: n_embd_head_k_swa     = %u\n",     __func__, hparams.n_embd_head_k_swa);
            LLAMA_LOG_INFO("%s: n_embd_head_v_swa     = %u\n",     __func__, hparams.n_embd_head_v_swa);
            LLAMA_LOG_INFO("%s: n_rot_swa             = %u\n",     __func__, hparams.n_rot_swa);
        }
        LLAMA_LOG_INFO("%s: n_ctx_orig_yarn       = %u\n",     __func__, hparams.n_ctx_orig_yarn);
        LLAMA_LOG_INFO("%s: rope_yarn_log_mul     = %.4f\n",   __func__, hparams.rope_yarn_log_mul);
        LLAMA_LOG_INFO("%s: rope_finetuned        = %s\n",     __func__, hparams.rope_finetuned ? "yes" : "unknown");
        if (arch == LLM_ARCH_GRANITE &&
            std::any_of(hparams.deepstack_mapping_arr.begin(),
                        hparams.deepstack_mapping_arr.end(),
                        [](const auto & entry) { return entry >= 0; })) {
            LLAMA_LOG_INFO("%s: deepstack_mapping_arr = %s\n", __func__,
                           print_f([&](uint32_t il) { return hparams.deepstack_mapping_arr[il]; },
                           hparams.n_layer_all).c_str());
        }
        // MRoPE (Multi-axis Rotary Position Embedding) sections
        if (const auto & s = hparams.rope_sections; s[0] || s[1] || s[2] || s[3]) {
            LLAMA_LOG_INFO("%s: mrope sections        = [%d, %d, %d, %d]\n", __func__, s[0], s[1], s[2], s[3]);
        }
        if (hparams.rope_section_order != LLAMA_ROPE_SECTION_ORDER_TYXZ) {
            LLAMA_LOG_INFO("%s: rope section order    = %s\n", __func__, llama_rope_section_order_name(hparams.rope_section_order).c_str());
        }
        if (!classifier_labels.empty()) {
            LLAMA_LOG_INFO("%s: n_cls_out             = %u\n", __func__, hparams.n_cls_out);

            size_t i = 0;
            for (const auto & label : classifier_labels) {
                LLAMA_LOG_INFO("%s: cls_label[%2zu]         = %s\n", __func__, i++, label.c_str());
            }
        }

        if (arch == LLM_ARCH_MAMBA ||
                arch == LLM_ARCH_MAMBA2 ||
                arch == LLM_ARCH_JAMBA ||
                arch == LLM_ARCH_FALCON_H1 ||
                arch == LLM_ARCH_PLAMO2 ||
                arch == LLM_ARCH_GRANITE_HYBRID ||
                arch == LLM_ARCH_QWEN3NEXT ||
                arch == LLM_ARCH_QWEN35 ||
                arch == LLM_ARCH_QWEN35MOE ||
                arch == LLM_ARCH_CLOVER_MOE ||
                arch == LLM_ARCH_ZONOS3 ||
                arch == LLM_ARCH_NEMOTRON_H ||
                arch == LLM_ARCH_NEMOTRON_H_MOE) {
            LLAMA_LOG_INFO("%s: ssm_d_conv            = %u\n",     __func__, hparams.ssm_d_conv);
            LLAMA_LOG_INFO("%s: ssm_d_inner           = %u\n",     __func__, hparams.ssm_d_inner);
            LLAMA_LOG_INFO("%s: ssm_d_state           = %u\n",     __func__, hparams.ssm_d_state);
            LLAMA_LOG_INFO("%s: ssm_dt_rank           = %u\n",     __func__, hparams.ssm_dt_rank);
            LLAMA_LOG_INFO("%s: ssm_n_group           = %u\n",     __func__, hparams.ssm_n_group);
            LLAMA_LOG_INFO("%s: ssm_dt_b_c_rms        = %d\n",     __func__, hparams.ssm_dt_b_c_rms);
        }

        LLAMA_LOG_INFO("%s: model type            = %s\n",     __func__, type_name().c_str());
        if (pimpl->n_elements >= 1e12) {
            LLAMA_LOG_INFO("%s: model params          = %.2f T\n", __func__, pimpl->n_elements*1e-12);
        } else if (pimpl->n_elements >= 1e9) {
            LLAMA_LOG_INFO("%s: model params          = %.2f B\n", __func__, pimpl->n_elements*1e-9);
        } else if (pimpl->n_elements >= 1e6) {
            LLAMA_LOG_INFO("%s: model params          = %.2f M\n", __func__, pimpl->n_elements*1e-6);
        } else {
            LLAMA_LOG_INFO("%s: model params          = %.2f K\n", __func__, pimpl->n_elements*1e-3);
        }

        // general kv
        LLAMA_LOG_INFO("%s: general.name          = %s\n",    __func__, name.c_str());

        if (arch == LLM_ARCH_DEEPSEEK) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
        }

        if (arch == LLM_ARCH_DEEPSEEK2 || arch == LLM_ARCH_DEEPSEEK2OCR ||
                arch == LLM_ARCH_DEEPSEEK32 || arch == LLM_ARCH_GLM_DSA ||
                arch == LLM_ARCH_DOTS3NOTE || arch == LLM_ARCH_MISTRAL4 ||
                arch == LLM_ARCH_MISTRAL_LARGE4 || arch == LLM_ARCH_HY_V4 ||
                arch == LLM_ARCH_HY_V4_FLASH) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_lora_q              = %d\n",     __func__, hparams.n_lora_q);
            LLAMA_LOG_INFO("%s: n_lora_kv             = %d\n",     __func__, hparams.n_lora_kv);
            LLAMA_LOG_INFO("%s: n_embd_head_k_mla     = %d\n",     __func__, hparams.n_embd_head_k_mla());
            LLAMA_LOG_INFO("%s: n_embd_head_v_mla     = %d\n",     __func__, hparams.n_embd_head_v_mla());
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
            LLAMA_LOG_INFO("%s: expert_weights_norm   = %d\n",     __func__, hparams.expert_weights_norm);
            LLAMA_LOG_INFO("%s: expert_gating_func    = %s\n",     __func__, llama_expert_gating_func_name((llama_expert_gating_func_type) hparams.expert_gating_func));
        }

        if (arch == LLM_ARCH_QWEN2MOE) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_ff_shexp            = %d\n",     __func__, hparams.n_ff_shexp);
        }

        if (arch == LLM_ARCH_MELLUM ||
                arch == LLM_ARCH_COHERE2MOE ||
                arch == LLM_ARCH_QWEN3MOE ||
                arch == LLM_ARCH_OPENAI_MOE ||
                arch == LLM_ARCH_QWEN3VLMOE ||
                arch == LLM_ARCH_RND1) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
        }

        if (arch == LLM_ARCH_MINICPM ||
                arch == LLM_ARCH_GRANITE ||
                arch == LLM_ARCH_GRANITE_MOE ||
                arch == LLM_ARCH_GRANITE_HYBRID ||
                arch == LLM_ARCH_GRANITE_SWITCH ||
                arch == LLM_ARCH_NEMOTRON_H_MOE) {
            LLAMA_LOG_INFO("%s: f_embedding_scale     = %f\n", __func__, hparams.f_embedding_scale);
            LLAMA_LOG_INFO("%s: f_residual_scale      = %f\n", __func__, hparams.f_residual_scale);
            LLAMA_LOG_INFO("%s: f_attention_scale     = %f\n", __func__, hparams.f_attention_scale);
            LLAMA_LOG_INFO("%s: n_ff_shexp            = %d\n", __func__, hparams.n_ff_shexp);
        }

        if (arch == LLM_ARCH_BAILINGMOE) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
            LLAMA_LOG_INFO("%s: expert_weights_norm   = %d\n",     __func__, hparams.expert_weights_norm);
        }

        if (arch == LLM_ARCH_BAILINGMOE2 || arch == LLM_ARCH_BAILINGMOE3) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_ff_shexp            = %d\n",     __func__, hparams.n_ff_shexp);
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
            LLAMA_LOG_INFO("%s: expert_weights_norm   = %d\n",     __func__, hparams.expert_weights_norm);
            LLAMA_LOG_INFO("%s: expert_gating_func    = %s\n",     __func__, llama_expert_gating_func_name((llama_expert_gating_func_type) hparams.expert_gating_func));
            LLAMA_LOG_INFO("%s: n_layer_nextn         = %d\n",     __func__, hparams.n_layer_nextn);
        }

        if (arch == LLM_ARCH_SMALLTHINKER || arch == LLM_ARCH_LFM2MOE) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: expert_gating_func    = %s\n",     __func__, llama_expert_gating_func_name((llama_expert_gating_func_type) hparams.expert_gating_func));
        }

        if (arch == LLM_ARCH_GROVEMOE) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_ff_chexp            = %d\n",     __func__, hparams.n_ff_chexp);
            LLAMA_LOG_INFO("%s: n_group_experts       = %d\n",     __func__, hparams.n_group_experts);
            LLAMA_LOG_INFO("%s: expert_group_scale    = %.2f\n",   __func__, hparams.expert_group_scale);
        }
    }

    if (arch == LLM_ARCH_INKLING2_LOOP) {
        LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
        LLAMA_LOG_INFO("%s: n_layer_cache         = %d\n",     __func__, hparams.n_layer_cache());
        LLAMA_LOG_INFO("%s: loop_range            = [%u, %u) x %u passes\n", __func__,
                hparams.inkling_loop_start, hparams.inkling_loop_end, hparams.inkling_loop_num_passes);
        LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
    }

    vocab.print_info();
}

ggml_backend_dev_t llama_model::dev_layer(int il) const {
    if (il < 0 || (size_t) il >= pimpl->dev_layer.size()) {
        return nullptr;
    }
    return pimpl->dev_layer[il].dev;
}

ggml_backend_dev_t llama_model::dev_output() const {
    return pimpl->dev_output.dev;
}

template<typename F>
static bool buft_supported(ggml_backend_buffer_type_t buft, ggml_backend_dev_t dev, F & fn) {
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*8,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };

    ggml_context_ptr ctx { ggml_init(params) };
    if (!ctx) {
        throw std::runtime_error(format("failed to create ggml context"));
    }

    ggml_backend_buffer_ptr buf { ggml_backend_buft_alloc_buffer(buft, 0) };
    ggml_tensor * op_tensor = fn(ctx.get());
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op_tensor->src[i] != nullptr) {
            assert(op_tensor->src[i]->buffer == nullptr);
            op_tensor->src[i]->buffer = buf.get();
        }
    }

    bool op_supported = ggml_backend_dev_supports_op(dev, op_tensor);

    return op_supported;
}

template<typename F>
static ggml_backend_buffer_type_t select_buft(const buft_list_t & buft_list, const F & fn) {
    for (const auto & cur : buft_list) {
        ggml_backend_dev_t cur_dev = cur.first;
        ggml_backend_buffer_type_t cur_buft = cur.second;
        if (buft_supported(cur_buft, cur_dev, fn)) {
            return cur_buft;
        }
    }

    throw std::runtime_error(format("no suitable buffer type found"));
}

ggml_backend_buffer_type_t llama_model::select_buft(int il) const {
    return ::select_buft(
            *pimpl->dev_layer.at(il).buft_list,
            [&](ggml_context * ctx) {
                ggml_tensor * cur = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
                ggml_tensor * layer_dir = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
                return ggml_add(ctx, cur, layer_dir);
            });
}

bool llama_model::has_tensor_overrides() const {
    return pimpl->has_tensor_overrides;
}

const ggml_tensor * llama_model::get_tensor(const char * name) const {
    auto it = std::find_if(tensors_by_name.begin(), tensors_by_name.end(),
            [name](const std::pair<std::string, ggml_tensor *> & it) {
                return it.first == name;
            });
    if (it == tensors_by_name.end()) {
        return nullptr;
    }

    return it->second;
}

llama_rope_params llama_model::get_rope_params(const llama_cparams & cparams, int il) const {
    llama_rope_params res;

    res.n_rot       = hparams.has_rope(il) ? hparams.n_rot(il) : 0;
    res.n_offs      = hparams.n_lora_kv > 0 ? hparams.n_embd_head_k(il) - hparams.n_rot(il) : 0;
    res.type        = hparams.rope_type;
    res.n_ctx_orig  = cparams.n_ctx_orig_yarn;
    res.freq_base   = get_rope_freq_base (cparams, il);
    res.freq_scale  = get_rope_freq_scale(cparams, il);
    res.ext_factor  = cparams.yarn_ext_factor;
    res.attn_factor = cparams.yarn_attn_factor;
    res.beta_fast   = cparams.yarn_beta_fast;
    res.beta_slow   = cparams.yarn_beta_slow;
    res.factors     = get_rope_factors(cparams, il);

    return res;
}

llama_rope_params llama_model::get_rope_params_indexer(const llama_cparams & cparams, int il) const {
    llama_rope_params res = get_rope_params(cparams, il);

    res.n_offs     = 0;
    res.type       = LLAMA_ROPE_TYPE_NEOX;
    res.freq_base  = cparams.rope_freq_base;
    res.freq_scale = cparams.rope_freq_scale;
    res.factors    = nullptr;

    return res;
}

float llama_model::get_yarn_attn_factor(const llama_cparams & cparams) const {
    auto get_mscale = [](float scale, float mscale) {
        return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
    };

    if (cparams.yarn_ext_factor == 0.0f) {
        return cparams.yarn_attn_factor;
    }

    const float factor = 1.0f / cparams.rope_freq_scale;

    float yarn;
    if (hparams.rope_yarn_log_mul != 0.0f) {
        // ref: https://github.com/huggingface/transformers/blob/6d00f6b0a5679c36510f203e4226e36f517c3032/src/transformers/modeling_rope_utils.py#L336-L348
        // note: we assume mscale == 1.0f
        // TODO: start reading the actual value of mscale and handle the case where it is not 1.0f
        const float mscale          = 1.0f;
        const float mscale_all_dims = hparams.rope_yarn_log_mul;

        yarn = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);

        LLAMA_LOG_WARN("%s: setting new yarn_attn_factor = %.4f (mscale == %.1f, mscale_all_dim = %.1f)\n",
                __func__, yarn, mscale, mscale_all_dims);
    } else {
        yarn = get_mscale(factor, 1.0f);
    }

    return yarn;
}

float llama_model::get_rope_freq_base (const llama_cparams & cparams, int il) const {
    return hparams.is_swa(il) ? hparams.rope_freq_base_train_swa : cparams.rope_freq_base;
}

float llama_model::get_rope_freq_scale(const llama_cparams & cparams, int il) const {
    return hparams.is_swa(il) ? hparams.rope_freq_scale_train_swa : cparams.rope_freq_scale;
}

ggml_tensor * llama_model::get_rope_factors(const llama_cparams & cparams, int il) const {
    const uint32_t n_ctx_seq = cparams.n_ctx_seq;

    // choose long/short freq factors based on the context size
    if (layers[il].rope_freqs != nullptr) {
        return layers[il].rope_freqs;
    }

    if (n_ctx_seq > hparams.n_ctx_orig_yarn) {
        return layers[il].rope_long;
    }

    return layers[il].rope_short;
}

llama_memory_i * llama_model::create_memory(const llama_memory_params & params, const llama_cparams & cparams) const {
    if (llm_arch_is_recurrent(arch)) {
        return new llama_memory_recurrent(
                *this,
                params.no_alloc,
                GGML_TYPE_F32,
                GGML_TYPE_F32,
                cparams.offload_kqv,
                std::max((uint32_t) 1, cparams.n_seq_max),
                cparams.n_seq_max,
                cparams.n_rs_seq,
                false,
                nullptr);
    }

    memory_layers layers = get_memory_layers(params, cparams);

    const bool is_hybrid = llm_arch_is_hybrid(arch) && (arch != LLM_ARCH_GLM_DSA || hparams.hc_mult > 0);
    if (!is_hybrid) {
        return create_memory_attn(params, cparams, layers);
    }

    const bool force_v_trans = (arch == LLM_ARCH_INKLING2_LOOP) &&
                               static_cast<const llama_model_inkling2_loop *>(this)->is_newt_format;

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        // Use hybrid-iswa for hybrid models with SWA
        return new llama_memory_hybrid_iswa(
            /* model             */ *this,
            /* no_alloc          */ params.no_alloc,
            /* attn_type_k       */ params.type_k,
            /* attn_type_v       */ params.type_v,
            /* attn_v_trans      */ force_v_trans ? true : !cparams.flash_attn,
            /* attn_swa_full     */ params.swa_full,
            /* attn_kv_size      */ cparams.n_ctx_seq,
            /* attn_n_ubatch     */ cparams.n_ubatch,
            /* recurrent_type_r  */ GGML_TYPE_F32,
            /* recurrent_type_s  */ GGML_TYPE_F32,
            /* recurrent_rs_size */ std::max((uint32_t) 1, cparams.n_seq_max),
            /* n_seq_max         */ cparams.n_seq_max,
            /* n_rs_seq          */ cparams.n_rs_seq,
            /* offload           */ cparams.offload_kqv,
            /* unified           */ cparams.kv_unified,
            /* filter_attn       */ std::move(layers.attn),
            /* filter_recr       */ std::move(layers.recr),
            /* n_spec            */ arch == LLM_ARCH_INKLING2_LOOP ? cparams.n_spec_rollback : 0,
            /* kv_compress       */ &params.kv_compress);
    }

    if (layers.use_idx) {
        // sparse attention over a per-token indexer cache, in its own memory type
        return new llama_memory_hybrid_idx(
            /* model             */ *this,
            /* no_alloc          */ params.no_alloc,
            /* attn_type_k       */ params.type_k,
            /* attn_type_v       */ params.type_v,
            /* attn_v_trans      */ !cparams.flash_attn,
            /* attn_kv_size      */ cparams.n_ctx_seq,
            /* attn_n_swa        */ hparams.n_swa,
            /* attn_swa_type     */ hparams.swa_type,
            /* recurrent_type_k  */ GGML_TYPE_F32,
            /* recurrent_type_v  */ (arch == LLM_ARCH_QWEN4EXP && params.type_v == GGML_TYPE_F16) ? GGML_TYPE_F16 : GGML_TYPE_F32,
            /* recurrent_kv_size */ std::max((uint32_t) 1, cparams.n_seq_max),
            /* n_seq_max         */ cparams.n_seq_max,
            /* n_rs_seq          */ cparams.n_rs_seq,
            /* rs_replay         */ cparams.rs_replay,
            /* offload           */ cparams.offload_kqv,
            /* unified           */ cparams.kv_unified,
            /* filter_attn       */ std::move(layers.attn),
            /* filter_recr       */ std::move(layers.recr),
            /* filter_idx        */ std::move(layers.idx));
    }

    return new llama_memory_hybrid(
        /* model             */ *this,
        /* no_alloc          */ params.no_alloc,
        /* attn_type_k       */ params.type_k,
        /* attn_type_v       */ params.type_v,
        /* attn_v_trans      */ force_v_trans ? true : !cparams.flash_attn,
        /* attn_kv_size      */ cparams.n_ctx_seq,
        /* attn_n_swa        */ hparams.n_swa,
        /* attn_swa_type     */ hparams.swa_type,
        /* recurrent_type_k  */ GGML_TYPE_F32,
        /* recurrent_type_v  */ (arch == LLM_ARCH_QWEN4EXP && params.type_v == GGML_TYPE_F16) ? GGML_TYPE_F16 : GGML_TYPE_F32,
        /* recurrent_kv_size */ std::max((uint32_t) 1, cparams.n_seq_max),
        /* n_seq_max         */ cparams.n_seq_max,
        /* n_rs_seq          */ cparams.n_rs_seq,
        /* rs_replay         */ cparams.rs_replay,
        /* offload           */ cparams.offload_kqv,
        /* unified           */ cparams.kv_unified,
        /* filter_attn       */ std::move(layers.attn),
        /* filter_recr       */ std::move(layers.recr),
        /* n_spec            */ (arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_ZAYA || arch == LLM_ARCH_ZAYA1 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_INKLING2_LOOP || arch == LLM_ARCH_GLM_DSA) ? cparams.n_spec_rollback : 0,
        /* kv_compress       */ &params.kv_compress);
}

llama_model::memory_layers llama_model::get_memory_layers(const llama_memory_params & /*params*/, const llama_cparams & /*cparams*/) const {
    return {};
}

llama_memory_i * llama_model::create_memory_attn(const llama_memory_params & params, const llama_cparams & cparams, const memory_layers & layers) const {
    llama_kv_cache::layer_filter_cb filter = layers.attn;

    // don't filter when n_layer_nextn is repurposed for a router layer the trunk attends
    // or when a model is entirely n_layer_nextn layers and has no trunk
    if (hparams.n_layer_nextn > 0 && hparams.n_layer() > 0 && hparams.router_layer < 0) {
        if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
            filter = [&](uint32_t il) { return il >= hparams.n_layer(); };
        } else {
            filter = [&](uint32_t il) { return il <  hparams.n_layer(); };
        }
    }

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        GGML_ASSERT(hparams.is_swa_any());

        return new llama_kv_cache_iswa(
                *this,
                params.no_alloc,
                params.type_k,
                params.type_v,
                !cparams.flash_attn,
                cparams.offload_kqv,
                params.swa_full,
                cparams.kv_unified,
                cparams.n_ctx_seq,
                cparams.n_seq_max,
                cparams.n_ubatch,
                layers.share ? llama_get_memory(cparams.ctx_other) : nullptr,
                filter,
                layers.reuse,
                layers.share,
                &params.kv_compress);
    }

    GGML_ASSERT(!hparams.is_swa_any());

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
            nullptr,
            "",
            false,
            &params.kv_compress);
}

llama_model::memory_layers llama_model::get_memory_layers_trunk() const {
    memory_layers res;

    res.attn = [this](uint32_t il) { return il < hparams.n_layer() && !hparams.is_recr(il); };
    res.recr = [this](uint32_t il) { return il < hparams.n_layer() &&  hparams.is_recr(il); };

    return res;
}

ggml_cgraph * llama_model::build_graph(const llm_graph_params & params) const {
    std::unique_ptr<llm_graph_context> llm = build_arch_graph(params);

    // add on pooling layer
    llm->build_pooling(cls, cls_b, cls_out, cls_out_b, cls_norm);

    // add the LM head (if the context outputs logits)
    llm->build_logits();

    // add backend sampling layers (if any)
    llm->build_sampling();

    // if the gguf model was converted with --sentence-transformers-dense-modules
    // there will be two additional dense projection layers
    // dense linear projections are applied after pooling
    // TODO: move reranking logic here and generalize
    llm->build_dense_out(dense_2_out_layers, dense_2_out_layers_b, dense_3_out_layers);

    llm->build_layer_inp_dev();

    llm->build_h_nextn_dev();

    llm->res->set_outputs(params);

    ggml_cgraph * gf = llm->res->get_gf();

    // One place decides the matmul precision of the whole graph: every MUL_MAT / MUL_MAT_ID node, however it was created (shared helpers, the TP
    // split ops), is flagged for an architecture that needs chunk-size-invariant results, and none is for any other (the default Vulkan kernels,
    // bit-identical to the code before the qwen3.8 diagnosis). The graph is built the same way on every TP rank, so every rank picks the same kernels.
    if (llm_arch_needs_exact_matmul(arch)) {
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ggml_tensor * node = ggml_graph_node(gf, i);
            if (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID || node->op == GGML_OP_MUL_MAT_LORA) {
                ggml_mul_mat_set_exact(node, true);
            }
        }
    }

    return gf;
}


//
// interface implementation
//

llama_model_params llama_model_default_params() {
    llama_model_params result = {
        /*.devices                     =*/ nullptr,
        /*.tensor_buft_overrides       =*/ nullptr,
        /*.n_gpu_layers                =*/ -1,
        /*.split_mode                  =*/ LLAMA_SPLIT_MODE_LAYER,
        /*.load_mode                   =*/ LLAMA_LOAD_MODE_AUTO,
        /*.lazy_mode                   =*/ LLAMA_LAZY_MODE_AUTO,
        /*.main_gpu                    =*/ 0,
        /*.tensor_split                =*/ nullptr,
        /*.progress_callback           =*/ nullptr,
        /*.progress_callback_user_data =*/ nullptr,
        /*.kv_overrides                =*/ nullptr,
        /*.vocab_only                  =*/ false,
        /*.check_tensors               =*/ false,
        /*.use_extra_bufts             =*/ true,
        /*.no_host                     =*/ false,
        /*.no_alloc                    =*/ false,
        /*.load_mtp                    =*/ false,
        /*.mmap_lazy                   =*/ false,
        /*.zero3_shard_load            =*/ false,
        /*.tp                          =*/ nullptr,
        /*.ep                          =*/ nullptr,
        /*.dynaexq_budget_gb           =*/ 0.0,
        /*.dynaexq_hp_gguf_path        =*/ nullptr,
        /*.dynaexq_hp_dtype            =*/ 0,
        /*.dynaexq_promote_top_k       =*/ 4,
        /*.dynaexq_ewma_alpha          =*/ 0.05f,
    };

    return result;
}

const llama_vocab * llama_model_get_vocab(const llama_model * model) {
    return &model->vocab;
}

void llama_model_free(llama_model * model) {
    delete model;
}

int32_t llama_model_n_ctx_train(const llama_model * model) {
    return model->hparams.n_ctx_train;
}

int32_t llama_model_n_embd(const llama_model * model) {
    return model->hparams.n_embd;
}

bool llama_model_dynaexq_stats_json(
        const llama_model * model,
        char                   * buf,
        size_t                   buf_size) {
    if (!model || !model->dynaexq || !buf || buf_size == 0) {
        return false;
    }
    const auto st = model->dynaexq->aggregate_stats();
    std::snprintf(buf, buf_size,
            "{\"enabled\":true,\"hot_hits\":%llu,\"floor_fallbacks\":%llu,\"total_lookups\":%llu,"
            "\"hit_rate\":%.6f,\"promotions_completed\":%llu,\"evictions\":%llu,"
            "\"pinned_super_experts\":%llu,\"bytes_used\":%zu,\"bytes_budget\":%zu}",
            (unsigned long long) st.hot_hits,
            (unsigned long long) st.floor_fallbacks,
            (unsigned long long) st.total_lookups,
            st.hit_rate,
            (unsigned long long) st.promotions_completed,
            (unsigned long long) st.evictions,
            (unsigned long long) st.pinned_super_experts,
            st.bytes_used,
            st.bytes_budget);
    return true;
}

int32_t llama_model_n_embd_inp(const llama_model * model) {
    return model->hparams.n_embd_inp();
}

int32_t llama_model_n_embd_out(const llama_model * model) {
    return model->hparams.n_embd_out();
}

int32_t llama_model_n_embd_nextn(const llama_model * model) {
    return model->hparams.n_embd_nextn();
}

int32_t llama_model_n_layer(const llama_model * model) {
    return model->hparams.n_layer();
}

int32_t llama_model_n_layer_nextn(const llama_model * model) {
    return model->hparams.n_layer_nextn;
}

int32_t llama_model_n_layer_swa(const llama_model * model) {
    int32_t n_layer_swa = 0;
    for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
        n_layer_swa += model->hparams.is_swa(il);
    }
    return n_layer_swa;
}

llama_dflash_variant llama_model_dflash_variant(const llama_model * model) {
    const auto * dflash = dynamic_cast<const llama_model_dflash *>(model);
    if (dflash == nullptr) {
        return LLAMA_DFLASH_VARIANT_NONE;
    }

    switch (dflash->variant) {
        case llama_model_dflash::VARIANT_DFLASH:   return LLAMA_DFLASH_VARIANT_DFLASH;
        case llama_model_dflash::VARIANT_DFLASH2:  return LLAMA_DFLASH_VARIANT_DFLASH2;
        case llama_model_dflash::VARIANT_DSPARK:   return LLAMA_DFLASH_VARIANT_DSPARK;
        case llama_model_dflash::VARIANT_LILICORR: return LLAMA_DFLASH_VARIANT_LILICORR;
    }

    return LLAMA_DFLASH_VARIANT_NONE;
}

int32_t llama_model_dflash_selector_top_k(const llama_model * model) {
    return model->hparams.dflash_selector_top_k;
}

int32_t llama_model_n_head(const llama_model * model) {
    return model->hparams.n_head();
}

int32_t llama_model_n_head_kv(const llama_model * model) {
    return model->hparams.n_head_kv();
}

int32_t llama_model_n_swa(const llama_model * model) {
    // dsv4 kv-cache has SWA but it cannot be used as a rollback because of
    // other compression ratios, so we return 0 here
    if (model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) {
        return 0;
    }
    return model->hparams.n_swa;
}

int32_t llama_model_n_embd_head_k(const llama_model * model) {
    return model->hparams.n_embd_head_k();
}

bool llama_model_is_swa(const llama_model * model, int32_t il) {
    return model->hparams.is_swa(il);
}

bool llama_model_has_kv(const llama_model * model, int32_t il) {
    return model->hparams.has_kv(il);
}

void llama_model_set_sketch_attn(
        llama_model * model,
        int32_t il,
        struct ggml_tensor * wq,
        struct ggml_tensor * wk) {
    GGML_ASSERT(il >= 0 && il < (int32_t)model->layers.size());
    model->layers[il].sketch_wq = wq;
    model->layers[il].sketch_wk = wk;
}

ggml_backend_buffer_type_t llama_model_select_buft(const llama_model * model, int32_t il) {
    if (!model || il < 0 || (size_t) il >= model->layers.size()) {
        return nullptr;
    }
    return model->select_buft(il);
}

uint32_t llama_model_n_cls_out(const struct llama_model * model) {
    return model->hparams.n_cls_out;
}

const char * llama_model_cls_label(const struct llama_model * model, uint32_t i) {
    if (i < model->classifier_labels.size()) {
        return model->classifier_labels[i].c_str();
    }

    return nullptr;
}

const char * llama_model_decision_label(const struct llama_model * model, uint32_t i) {
    if (i < model->decision_labels.size()) {
        return model->decision_labels[i].c_str();
    }

    return nullptr;
}

std::vector<float> llama_model_decision_calibration(const struct llama_model * model, const char * name) {
    const auto it = model->decision_calibration.find(name);
    return it == model->decision_calibration.end() ? std::vector<float>() : it->second;
}

llama_rope_type llama_model_rope_type(const llama_model * model) {
    switch (model->arch) {
        // these models do not use RoPE
        case LLM_ARCH_CLIP:
        case LLM_ARCH_GPT2:
        case LLM_ARCH_GPTJ:
        case LLM_ARCH_MPT:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_BLOOM:
        case LLM_ARCH_MAMBA:
        case LLM_ARCH_MAMBA2:
        case LLM_ARCH_JAMBA:
        case LLM_ARCH_JINA_BERT_V2:
        case LLM_ARCH_T5:
        case LLM_ARCH_T5ENCODER:
        case LLM_ARCH_JAIS:
        case LLM_ARCH_RWKV6:
        case LLM_ARCH_RWKV6QWEN2:
        case LLM_ARCH_RWKV7:
        case LLM_ARCH_ARWKV7:
        case LLM_ARCH_WAVTOKENIZER_DEC:
        case LLM_ARCH_NEMOCHONK:
        case LLM_ARCH_NEMOTRON_H:
        case LLM_ARCH_NEMOTRON_H_MOE:
        case LLM_ARCH_METIS16:
        case LLM_ARCH_KIMI_LINEAR:
        case LLM_ARCH_KIMI_K3:
        case LLM_ARCH_KIMI_K31:
        case LLM_ARCH_RAON1_MINI:
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_STARCODER:
        case LLM_ARCH_INKLING2:
        case LLM_ARCH_INKLING2_LOOP:
        case LLM_ARCH_KOKORO:
            return LLAMA_ROPE_TYPE_NONE;

        // use what we call a normal RoPE, operating on pairs of consecutive head values
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_LLADA:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_DECI:
        case LLM_ARCH_BAICHUAN:
        case LLM_ARCH_INTERNLM2:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_XVERSE:
        case LLM_ARCH_COMMAND_R:
        case LLM_ARCH_COHERE2:
        case LLM_ARCH_COHERE2MOE:
        case LLM_ARCH_OLMO:
        case LLM_ARCH_ARCTIC:
        case LLM_ARCH_DEEPSEEK:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK2OCR:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_MUSE_GLIMMER:
        case LLM_ARCH_XING4_0:
        case LLM_ARCH_MUSE_SPARK:
        case LLM_ARCH_PLM:
        case LLM_ARCH_CHATGLM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_GRANITE_HYBRID:
        case LLM_ARCH_GRANITE_SWITCH:
        case LLM_ARCH_GRANITE_SWA:
        case LLM_ARCH_CHAMELEON:
        case LLM_ARCH_BAILINGMOE:
        case LLM_ARCH_NEO_BERT:
        case LLM_ARCH_SMOLLM3:
        case LLM_ARCH_ARCEE:
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_EAGLE3:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_MISTRAL_LARGE4:
        case LLM_ARCH_LLAMA_EMBED:
        case LLM_ARCH_MAINCODER:
        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_NANBEIGE:
        case LLM_ARCH_POCKETTTS:
        case LLM_ARCH_MOSHI:
        case LLM_ARCH_ZONOS3:
        case LLM_ARCH_LIMITE:
        case LLM_ARCH_TINY_VOCA:
        case LLM_ARCH_ERGO:
            return LLAMA_ROPE_TYPE_NORM;
        case LLM_ARCH_BAILINGMOE3:
            // VL files carry mrope sections; text-only files keep NORM rope
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NORM;
        // HY_V4 rotates consecutive pairs, matching the reference implementation
        case LLM_ARCH_HY_V4:
            return LLAMA_ROPE_TYPE_NORM;
        // HY_V4_FLASH keeps the interleaved rope rows and reorders them in the graph for M-RoPE (see src/models/hy-v4-flash.cpp)
        case LLM_ARCH_HY_V4_FLASH:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_IMROPE : LLAMA_ROPE_TYPE_NORM;

        // the pairs of head values are offset by n_rot/2
        case LLM_ARCH_FALCON:
        case LLM_ARCH_FALCON_H1:
        case LLM_ARCH_ZAYA:
        case LLM_ARCH_GROK:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_BERT:
        case LLM_ARCH_JINA_BERT_V3:
        case LLM_ARCH_MODERN_BERT:
        case LLM_ARCH_NOMIC_BERT:
        case LLM_ARCH_NOMIC_BERT_MOE:
        case LLM_ARCH_EUROBERT:
        case LLM_ARCH_STABLELM:
        case LLM_ARCH_BITNET:
        case LLM_ARCH_QWEN:
        case LLM_ARCH_QWEN2:
        case LLM_ARCH_DREAM:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN3:
        case LLM_ARCH_AION:
        case LLM_ARCH_VLLM_DECISION2:
        case LLM_ARCH_FLINT:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_RND1:
        case LLM_ARCH_RICURSIVE:
        case LLM_ARCH_OLMO2:
        case LLM_ARCH_OLMOE:
        case LLM_ARCH_PHI2:
        case LLM_ARCH_PHI3:
        case LLM_ARCH_PHIMOE:
        case LLM_ARCH_PLAMO:
        case LLM_ARCH_PLAMO2:
        case LLM_ARCH_PLAMO3:
        case LLM_ARCH_GEMMA:
        case LLM_ARCH_GEMMA2:
        case LLM_ARCH_GEMMA3:
        case LLM_ARCH_GEMMA3N:
        case LLM_ARCH_GEMMA4:
        case LLM_ARCH_MAION_CODER:
        case LLM_ARCH_GEMMA4_ASSISTANT:
        case LLM_ARCH_GEMMA_EMBEDDING:
        case LLM_ARCH_GEMMA_EMBEDDING2:
        case LLM_ARCH_STARCODER2:
        case LLM_ARCH_OPENELM:
        case LLM_ARCH_GPTNEOX:
        case LLM_ARCH_CODESHELL:
        case LLM_ARCH_ORION:
        case LLM_ARCH_NEMOTRON:
        case LLM_ARCH_EXAONE:
        case LLM_ARCH_EXAONE4:
        case LLM_ARCH_EXAONE_MOE:
        case LLM_ARCH_MINICPM3:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_DOTS1:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_JAIS2:
        case LLM_ARCH_OPENAI_MOE:
        case LLM_ARCH_HUNYUAN_DENSE:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_LFM2:
        case LLM_ARCH_LFM2MOE:
        case LLM_ARCH_LFM3:
        case LLM_ARCH_ZAYA1:
        case LLM_ARCH_SMALLTHINKER:
        case LLM_ARCH_SEED_OSS:
        case LLM_ARCH_GROVEMOE:
        case LLM_ARCH_APERTUS:
        case LLM_ARCH_MINIMAX_01:
        case LLM_ARCH_MINIMAX_M2:
        case LLM_ARCH_MINIMAX_M3:
        case LLM_ARCH_COGVLM:
        case LLM_ARCH_PANGU_EMBED:
        case LLM_ARCH_AFMOE:
        case LLM_ARCH_MINICPM5_MOE:
        case LLM_ARCH_LAGUNA:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_CLOVER_MOE:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_SPARK2_5:
        case LLM_ARCH_TALKIE:
        case LLM_ARCH_K2_HORIZON:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_MAPLE:
        case LLM_ARCH_HRM_TEXT:
        case LLM_ARCH_BEAM:
        case LLM_ARCH_BIENENELFE1:
        case LLM_ARCH_KOLIBRI1:
        case LLM_ARCH_DOMYN_EDGE:
        case LLM_ARCH_COHERE_ASR_V2:
            return LLAMA_ROPE_TYPE_NEOX;

        case LLM_ARCH_DFLASH:
            // drafts for M-RoPE targets carry rope sections and follow the target's temporal dim
            if (const auto & s = model->hparams.rope_sections; s[0] || s[1] || s[2] || s[3]) {
                return LLAMA_ROPE_TYPE_MROPE;
            }
            // DSV4 and ML4 DSpark drafters use normal RoPE; legacy DFlash backbones are NeoX
            return model->hparams.dsv4_hc_mult > 0 || model->hparams.n_lora_kv > 0 ? LLAMA_ROPE_TYPE_NORM : LLAMA_ROPE_TYPE_NEOX;

        case LLM_ARCH_SENSENOVA_U1:
        case LLM_ARCH_QWEN2VL:
        case LLM_ARCH_PADDLEOCR:
            return LLAMA_ROPE_TYPE_MROPE;
        case LLM_ARCH_QWEN3VL:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_QWEN35:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_CLEF:
        case LLM_ARCH_CLEF_OMNI:
        case LLM_ARCH_CLEF2:
        case LLM_ARCH_QWEN4EXP:
        case LLM_ARCH_QWEN3TTS:
            return LLAMA_ROPE_TYPE_IMROPE;

        case LLM_ARCH_GLM4:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NORM;
        case LLM_ARCH_GLM4_MOE:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NEOX;
        case LLM_ARCH_GLM_DSA:
            return model->hparams.n_rot() == 0 ? LLAMA_ROPE_TYPE_NONE : LLAMA_ROPE_TYPE_NORM;

        case LLM_ARCH_HUNYUAN_VL:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NEOX;

        // all model arches should be listed explicitly here
        case LLM_ARCH_UNKNOWN:
            GGML_ABORT("unknown architecture");
    }

    return LLAMA_ROPE_TYPE_NONE;
}

float llama_model_rope_freq_scale_train(const llama_model * model) {
    return model->hparams.rope_freq_scale_train;
}

int32_t llama_model_meta_val_str(const llama_model * model, const char * key, char * buf, size_t buf_size) {
    const auto & it = model->gguf_kv.find(key);
    if (it == model->gguf_kv.end()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_model_meta_count(const llama_model * model) {
    return (int)model->gguf_kv.size();
}

const char * llama_model_meta_key_str(llama_model_meta_key key) {
    switch (key) {
        case LLAMA_MODEL_META_KEY_SAMPLING_SEQUENCE:        return "general.sampling.sequence";
        case LLAMA_MODEL_META_KEY_SAMPLING_TOP_K:           return "general.sampling.top_k";
        case LLAMA_MODEL_META_KEY_SAMPLING_TOP_P:           return "general.sampling.top_p";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIN_P:           return "general.sampling.min_p";
        case LLAMA_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY: return "general.sampling.xtc_probability";
        case LLAMA_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD:   return "general.sampling.xtc_threshold";
        case LLAMA_MODEL_META_KEY_SAMPLING_TEMP:            return "general.sampling.temp";
        case LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N:  return "general.sampling.penalty_last_n";
        case LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT:  return "general.sampling.penalty_repeat";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT:        return "general.sampling.mirostat";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU:    return "general.sampling.mirostat_tau";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA:    return "general.sampling.mirostat_eta";
        default:                                            return nullptr;
    }
}

int32_t llama_model_meta_key_by_index(const llama_model * model, int i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)model->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = model->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->first.c_str());
}

int32_t llama_model_meta_val_str_by_index(const llama_model * model, int32_t i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)model->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = model->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_model_meta_arr_n(const llama_model * model, const char * key) {
    const auto it = model->gguf_kv_arr.find(key);
    if (it == model->gguf_kv_arr.end() || it->second.size() > (size_t) INT32_MAX) {
        return -1;
    }
    return (int32_t) it->second.size();
}

const char * llama_model_meta_arr_str(const llama_model * model, const char * key, int32_t i) {
    const auto it = model->gguf_kv_arr.find(key);
    if (it == model->gguf_kv_arr.end() || i < 0 || (size_t) i >= it->second.size()) {
        return nullptr;
    }
    return it->second[i].c_str();
}

int32_t llama_model_desc(const llama_model * model, char * buf, size_t buf_size) {
    return snprintf(buf, buf_size, "%s", model->desc().c_str());
}

llama_ftype llama_model_ftype(const llama_model * model) {
    return model->ftype();
}

uint64_t llama_model_size(const llama_model * model) {
    return model->size();
}

const char * llama_model_chat_template(const llama_model * model, const char * name) {
    const auto key = name ? LLM_KV(model->arch, name)(LLM_KV_TOKENIZER_CHAT_TEMPLATE)
        : LLM_KV(model->arch)(LLM_KV_TOKENIZER_CHAT_TEMPLATE);
    const auto & it = model->gguf_kv.find(key);
    if (it == model->gguf_kv.end()) {
        // one-off fix for very popular models (so we are not flooded with issues)
        // do not extend this list unless absolutely necessary
        // Mistral-Small-2503 does not have built-in chat template
        llama_vocab_pre_type pre_type = model->vocab.get_pre_type();
        if (!name && pre_type == LLAMA_VOCAB_PRE_TYPE_TEKKEN && model->layers.size() == 40) {
            return "mistral-v7-tekken";
        }

        return nullptr;
    }

    return it->second.c_str();
}

uint64_t llama_model_n_params(const llama_model * model) {
    return model->n_elements();
}

bool llama_model_has_encoder(const llama_model * model) {
    switch (model->arch) {
        case LLM_ARCH_T5:
        case LLM_ARCH_T5ENCODER:
        case LLM_ARCH_COHERE_ASR_V2:
        case LLM_ARCH_EAGLE3:
        case LLM_ARCH_DFLASH:    return true;
        default:                 return false;
    }
}

bool llama_model_has_decoder(const llama_model * model) {
    switch (model->arch) {
        case LLM_ARCH_T5ENCODER: return false;
        default:                 return true;
    }
}

llama_token llama_model_decoder_start_token(const llama_model * model) {
    return model->hparams.dec_start_token_id;
}

bool llama_model_is_recurrent(const llama_model * model) {
    return llm_arch_is_recurrent(model->arch);
}

bool llama_model_is_hybrid(const llama_model * model) {
    return llm_arch_is_hybrid(model->arch) && (model->arch != LLM_ARCH_GLM_DSA || model->hparams.hc_mult > 0);
}

bool llama_model_is_diffusion(const llama_model * model) {
    return llm_arch_is_diffusion(model->arch);
}

bool llama_model_is_mtp_only(const llama_model * model) {
    return (model->arch == LLM_ARCH_GLM_DSA || model->arch == LLM_ARCH_QWEN4EXP) && model->hparams.nextn_only;
}

const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model * model) {
    return model->tensors_by_name;
}

// ---------------------------------------------------------------------------
// Load shortcut head weights from a medusa GGUF into the target model.
// The GGUF must contain medusa.head.0.up.weight and medusa.head.0.down.weight
// (both [n_embd, n_embd]) and optionally medusa.layer_indices.
// ---------------------------------------------------------------------------
int32_t llama_model_load_shortcut(llama_model * model, const char * path) {
    if (!model || !path) {
        return -1;
    }

    // Free previous shortcut resources (safe to call multiple times)
    if (model->buf_shortcut) {
        ggml_backend_buffer_free(model->buf_shortcut);
        model->buf_shortcut = nullptr;
    }
    if (model->ctx_shortcut) {
        ggml_free(model->ctx_shortcut);
        model->ctx_shortcut = nullptr;
    }
    for (int k = 0; k < llama_model::LLAMA_MAX_SHORTCUT_HEADS; ++k) {
        model->shortcut_up[k]     = nullptr;
        model->shortcut_down[k]   = nullptr;
        model->shortcut_layers[k] = 0;
    }
    model->n_shortcut_heads = 0;

    // Open GGUF
    gguf_init_params gguf_params = { /*.no_alloc =*/ false, /*.ctx =*/ nullptr };
    ggml_context * gguf_meta_ctx = nullptr;
    gguf_params.ctx = &gguf_meta_ctx;

    gguf_context_ptr gguf_ctx(gguf_init_from_file(path, gguf_params));
    if (!gguf_ctx) {
        fprintf(stderr, "%s: failed to open %s\n", __func__, path);
        return -1;
    }

    // Read layer_indices array
    std::vector<int32_t> layer_indices;
    {
        int key_id = gguf_find_key(gguf_ctx.get(), "medusa.layer_indices");
        if (key_id >= 0) {
            const int n_arr = (int) gguf_get_arr_n(gguf_ctx.get(), key_id);
            const int32_t * data = (const int32_t *) gguf_get_arr_data(gguf_ctx.get(), key_id);
            for (int i = 0; i < n_arr && i < llama_model::LLAMA_MAX_SHORTCUT_HEADS; ++i) {
                layer_indices.push_back(data[i]);
            }
        }
    }
    // LLAMA_SHORTCUT_LAYER overrides layer_indices from GGUF
    const char * layer_env = getenv("LLAMA_SHORTCUT_LAYER");
    if (layer_env) {
        layer_indices.clear();
        layer_indices.push_back((int32_t) atoi(layer_env));
        fprintf(stderr, "%s: LLAMA_SHORTCUT_LAYER=%d override\n", __func__, layer_indices[0]);
    } else if (layer_indices.empty()) {
        layer_indices.push_back((int32_t)(model->hparams.n_layer() / 4));
        fprintf(stderr, "%s: no medusa.layer_indices, defaulting to layer %d\n",
                __func__, layer_indices[0]);
    }

    // Validate layer indices
    for (int k = 0; k < (int) layer_indices.size(); ++k) {
        if (layer_indices[k] >= (int) model->hparams.n_layer()) {
            fprintf(stderr, "%s: layer_indices[%d]=%d >= n_layer %d\n",
                    __func__, k, layer_indices[k], (int) model->hparams.n_layer());
            ggml_free(gguf_meta_ctx);
            return -1;
        }
    }

    const int64_t n_embd = model->hparams.n_embd;

    // Probe for head weight tensors — load as many as available.
    // For hydra: layer_indices may have fewer entries than heads (e.g., 1 index for 4 heads).
    // Probe up to MAX_SHORTCUT_HEADS regardless of layer_indices count.
    struct src_pair { ggml_tensor * up; ggml_tensor * down; };
    std::vector<src_pair> srcs;
    for (int k = 0; k < llama_model::LLAMA_MAX_SHORTCUT_HEADS; ++k) {
        char name_up[64], name_down[64];
        snprintf(name_up,   sizeof(name_up),   "medusa.head.%d.up.weight",   k);
        snprintf(name_down, sizeof(name_down), "medusa.head.%d.down.weight", k);

        ggml_tensor * su = ggml_get_tensor(gguf_meta_ctx, name_up);
        ggml_tensor * sd = ggml_get_tensor(gguf_meta_ctx, name_down);
        if (!su || !sd) {
            fprintf(stderr, "%s: head %d missing, stopping at %d heads\n", __func__, k, (int) srcs.size());
            break;
        }
        if (su->ne[0] != n_embd || su->ne[1] != n_embd ||
            sd->ne[0] != n_embd || sd->ne[1] != n_embd) {
            fprintf(stderr, "%s: head %d shape mismatch (expected [%lld, %lld])\n",
                    __func__, k, (long long) n_embd, (long long) n_embd);
            ggml_free(gguf_meta_ctx);
            return -1;
        }
        srcs.push_back({su, sd});
    }

    if (srcs.empty()) {
        fprintf(stderr, "%s: no head weights found in %s\n", __func__, path);
        ggml_free(gguf_meta_ctx);
        return -1;
    }

    int n_heads = (int) srcs.size();
    {
        const char * max_env = getenv("LLAMA_SHORTCUT_MAX_HEADS");
        if (max_env) {
            n_heads = std::min(n_heads, atoi(max_env));
        }
    }

    // Create ggml context for all weight tensors (2 per head)
    const size_t ctx_size = 2 * n_heads * ggml_tensor_overhead();
    struct ggml_init_params ctx_params = {
        /*.mem_size   =*/ ctx_size,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx_sc = ggml_init(ctx_params);
    if (!ctx_sc) {
        ggml_free(gguf_meta_ctx);
        return -1;
    }

    // Determine storage type: convert F32 → F16 to halve memory/bandwidth.
    // LLAMA_SHORTCUT_F32=1 keeps original type (for debugging).
    const bool keep_f32 = getenv("LLAMA_SHORTCUT_F32") &&
                          atoi(getenv("LLAMA_SHORTCUT_F32")) != 0;
    const ggml_type dst_type = (keep_f32 || srcs[0].up->type == GGML_TYPE_F16)
        ? srcs[0].up->type : GGML_TYPE_F16;

    // Create tensor metadata for all heads
    struct dst_pair { ggml_tensor * up; ggml_tensor * down; };
    std::vector<dst_pair> dsts;
    for (int k = 0; k < n_heads; ++k) {
        char name_up[64], name_down[64];
        snprintf(name_up,   sizeof(name_up),   "shortcut_up.%d",   k);
        snprintf(name_down, sizeof(name_down), "shortcut_down.%d", k);

        ggml_tensor * up   = ggml_new_tensor_2d(ctx_sc, dst_type, n_embd, n_embd);
        ggml_tensor * down = ggml_new_tensor_2d(ctx_sc, dst_type, n_embd, n_embd);
        ggml_set_name(up,   name_up);
        ggml_set_name(down, name_down);
        dsts.push_back({up, down});
    }

    // Allocate single GPU buffer for all tensors
    ggml_backend_buffer_type_t buft = nullptr;
    if (!model->devices.empty()) {
        buft = ggml_backend_dev_buffer_type(model->devices[0].dev);
    }
    if (!buft) {
        buft = ggml_backend_cpu_buffer_type();
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_sc, buft);
    if (!buf) {
        fprintf(stderr, "%s: failed to allocate shortcut buffer\n", __func__);
        ggml_free(ctx_sc);
        ggml_free(gguf_meta_ctx);
        return -1;
    }

    // Copy data from GGUF to GPU, converting F32 → F16 if needed
    const bool needs_convert = (dst_type != srcs[0].up->type);
    std::vector<ggml_fp16_t> conv_buf;
    if (needs_convert) {
        conv_buf.resize(n_embd * n_embd);
    }

    for (int k = 0; k < n_heads; ++k) {
        if (needs_convert) {
            // Convert F32 → F16 on CPU, then upload
            const float * src_f32;

            src_f32 = (const float *) srcs[k].up->data;
            for (int64_t i = 0; i < n_embd * n_embd; ++i) {
                conv_buf[i] = ggml_fp32_to_fp16(src_f32[i]);
            }
            ggml_backend_tensor_set(dsts[k].up, conv_buf.data(), 0, ggml_nbytes(dsts[k].up));

            src_f32 = (const float *) srcs[k].down->data;
            for (int64_t i = 0; i < n_embd * n_embd; ++i) {
                conv_buf[i] = ggml_fp32_to_fp16(src_f32[i]);
            }
            ggml_backend_tensor_set(dsts[k].down, conv_buf.data(), 0, ggml_nbytes(dsts[k].down));
        } else {
            // Same type — direct copy
            ggml_backend_tensor_set(dsts[k].up,   srcs[k].up->data,   0, ggml_nbytes(srcs[k].up));
            ggml_backend_tensor_set(dsts[k].down, srcs[k].down->data, 0, ggml_nbytes(srcs[k].down));
        }
    }

    ggml_free(gguf_meta_ctx);

    // Store in model
    for (int k = 0; k < n_heads; ++k) {
        model->shortcut_up[k]     = dsts[k].up;
        model->shortcut_down[k]   = dsts[k].down;
        // For hydra: replicate last layer index if fewer indices than heads
        model->shortcut_layers[k] = layer_indices[std::min(k, (int) layer_indices.size() - 1)];
    }
    model->n_shortcut_heads = n_heads;
    model->ctx_shortcut     = ctx_sc;
    model->buf_shortcut     = buf;

    const size_t buf_size_mb = ggml_backend_buffer_get_size(buf) / (1024 * 1024);
    fprintf(stderr, "%s: loaded %d shortcut heads from %s (layers=[", __func__, n_heads, path);
    for (int k = 0; k < n_heads; ++k) {
        fprintf(stderr, "%s%d", k ? "," : "", model->shortcut_layers[k]);
    }
    fprintf(stderr, "], type=%s%s, n_embd=%lld, %zu MiB)\n",
            ggml_type_name(dsts[0].up->type),
            needs_convert ? " (converted from f32)" : "",
            (long long) n_embd, buf_size_mb);

    return 0;
}

int32_t llama_get_shortcut_layer(const llama_model * model) {
    if (!model || model->n_shortcut_heads == 0) {
        return -1;
    }
    return model->shortcut_layers[0];
}

int32_t llama_get_shortcut_layer_ith(const llama_model * model, int32_t head_idx) {
    if (!model || head_idx < 0 || head_idx >= model->n_shortcut_heads) {
        return -1;
    }
    return model->shortcut_layers[head_idx];
}

int32_t llama_get_n_shortcut_heads(const llama_model * model) {
    if (!model) {
        return 0;
    }
    return model->n_shortcut_heads;
}

void llama_set_shortcut_primary_head(llama_model * model, int32_t head_idx) {
    if (!model) {
        return;
    }
    model->shortcut_primary_head = head_idx;
}

tp_graph_state * llama_model_tp_state(const llama_model * model) {
    return model->tp_state.get();
}


int32_t llama_model_n_expert(const struct llama_model * model) {
    return model->hparams.n_expert;
}

size_t llama_model_lazy_size(const struct llama_model * model) {
    return model->lazy_size();
}

int32_t llama_model_n_devices(const struct llama_model * model) {
    return (int32_t)model->devices.size();
}

ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i) {
    if (i < 0 || i >= (int)model->devices.size()) {
        return nullptr;
    }
    return model->devices[i].dev;
}

void llama_model_set_attn_rot(struct llama_model * model, bool value) {
    model->attn_rot = value;
}

//
// llama_model_base
//

llama_model_base::llama_model_base(const struct llama_model_params & params) : llama_model(params), model(this), tn(model->arch),
    TENSOR_DUPLICATED     (llama_model_loader::TENSOR_DUPLICATED),
    TENSOR_NOT_REQUIRED   (llama_model_loader::TENSOR_NOT_REQUIRED),
    TENSOR_SKIP           (llama_model_loader::TENSOR_SKIP),
    TENSOR_SKIP_IF_VIRTUAL(llama_model_loader::TENSOR_SKIP_IF_VIRTUAL),
    TENSOR_ALLOW_RESHAPE  (llama_model_loader::TENSOR_ALLOW_RESHAPE),
    TENSOR_READ_LAZY      (llama_model_loader::TENSOR_READ_LAZY),
    TENSOR_NO_SCALE       (llama_model_loader::TENSOR_NO_SCALE) {}

llama_model_base::~llama_model_base() = default;

ggml_tensor * llama_model_base::create_row_view(ggml_tensor * fused, const std::string & name, int64_t row0, int64_t n_rows) {
    GGML_ASSERT(ml != nullptr && ml->last_ctx != nullptr);
    return ml->create_row_view(ml->last_ctx, fused, name, row0, n_rows);
}

ggml_tensor * llama_model_base::create_tensor(const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    GGML_ASSERT(ml != nullptr);
    return create_tensor(*ml, tn, ne, flags);
}

void llama_model_base::create_tensor_gate_up_exps(llama_layer & layer, int bid, int64_t n_embd_, int64_t n_ff_, int64_t n_expert_, int flags) {
    if (flags & TENSOR_SKIP) {
        const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;

        create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", bid), {n_embd_, n_ff_ * 2, n_expert_}, skip | TENSOR_SKIP_IF_VIRTUAL);
        create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS,    "weight", bid), {n_embd_, n_ff_,     n_expert_}, skip);
        create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", bid), {n_embd_, n_ff_,     n_expert_}, skip);
        return;
    }

    layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", bid), {n_embd_, n_ff_ * 2, n_expert_}, TENSOR_NOT_REQUIRED);
    if (layer.ffn_gate_up_exps == nullptr) {
        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", bid), {n_embd_, n_ff_, n_expert_}, flags);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", bid), {n_embd_, n_ff_, n_expert_}, flags);
    }
}

void llama_model_base::create_tensor_qkv(llama_layer & layer, int bid,
        int64_t n_embd_, int64_t n_embd_q_, int64_t n_embd_k_, int64_t n_embd_v_,
        int flags) {
    const int64_t n_embd_qkv = n_embd_q_ + n_embd_k_ + n_embd_v_;

    if (flags & TENSOR_SKIP) {
        const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;

        create_tensor(tn(LLM_TENSOR_ATTN_QKV, "weight", bid), {n_embd_, n_embd_qkv}, skip | TENSOR_SKIP_IF_VIRTUAL);
        create_tensor(tn(LLM_TENSOR_ATTN_QKV, "bias",   bid), {n_embd_qkv},          skip | TENSOR_SKIP_IF_VIRTUAL);
        create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", bid), {n_embd_, n_embd_q_},  skip);
        create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", bid), {n_embd_, n_embd_k_},  skip);
        create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", bid), {n_embd_, n_embd_v_},  skip);
        create_tensor(tn(LLM_TENSOR_ATTN_Q,   "bias",   bid), {n_embd_q_},           skip);
        create_tensor(tn(LLM_TENSOR_ATTN_K,   "bias",   bid), {n_embd_k_},           skip);
        create_tensor(tn(LLM_TENSOR_ATTN_V,   "bias",   bid), {n_embd_v_},           skip);
        return;
    }

    layer.wqkv = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "weight", bid), {n_embd_, n_embd_qkv}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
    if (layer.wqkv) {
        layer.wqkv_b = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "bias", bid), {n_embd_qkv}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
        // Fused weights may coexist with separate Q/K/V biases in legacy or custom GGUFs.
        if (!layer.wqkv_b) {
            layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q, "bias", bid), {n_embd_q_}, TENSOR_NOT_REQUIRED);
            layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K, "bias", bid), {n_embd_k_}, TENSOR_NOT_REQUIRED);
            layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V, "bias", bid), {n_embd_v_}, TENSOR_NOT_REQUIRED);
        }
    } else {
        layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", bid), {n_embd_, n_embd_q_}, flags);
        layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K, "weight", bid), {n_embd_, n_embd_k_}, flags);
        layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V, "weight", bid), {n_embd_, n_embd_v_}, flags);
        layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q, "bias", bid), {n_embd_q_}, TENSOR_NOT_REQUIRED);
        layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K, "bias", bid), {n_embd_k_}, TENSOR_NOT_REQUIRED);
        layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V, "bias", bid), {n_embd_v_}, TENSOR_NOT_REQUIRED);
    }
}

llama_model_base::nextn_flags_t llama_model_base::nextn_flags(llama_model_loader & ml, llm_tensor trunk_probe) const {
    int trunk = 0;
    int mtp   = 0;

    // a file without the first trunk layer is MTP-only, a file without the first NextN layer is trunk-only
    if (hparams.n_layer_nextn > 0) {
        if (ml.get_weight(tn(trunk_probe, "weight", 0).str().c_str()) == nullptr) {
            trunk = TENSOR_NOT_REQUIRED;
        }
        if (ml.get_weight(tn(LLM_TENSOR_NEXTN_EH_PROJ, "weight", hparams.n_layer()).str().c_str()) == nullptr) {
            mtp = TENSOR_NOT_REQUIRED;
        }
    }

    if (!ml.load_mtp) {
        mtp |= TENSOR_SKIP;
    }

    return { trunk, mtp };
}

void llama_model_base::load_swa_pattern(llama_model_loader & ml, uint32_t n_pattern, bool dense_first) {
    if (ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl, false)) {
        return;
    }

    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern, false);
    hparams.set_swa_pattern(n_pattern, dense_first);
}

const int32_t * llama_model_target_layer_ids(const struct llama_model * model) {
    const auto & v = model->target_layer_ids;
    return v.empty() ? nullptr : v.data();
}

uint32_t llama_model_target_layer_ids_n(const struct llama_model * model) {
    return (uint32_t) model->target_layer_ids.size();
}

bool llama_model_attach_lowrank_head(
        struct llama_model * model,
        const void         * u_data,
        int32_t              u_dtype,
        const void         * v_data,
        int32_t              v_dtype,
        int32_t              d_model,
        int32_t              rank,
        int32_t              n_vocab,
        int32_t              top_k) {
    if (!model || !u_data || !v_data || d_model <= 0 || rank <= 0 || n_vocab <= 0) {
        return false;
    }
    if ((uint32_t) d_model != model->hparams.n_embd) {
        LLAMA_LOG_WARN("%s: d_model mismatch (slrh=%d, model=%u)\n", __func__, d_model, model->hparams.n_embd);
        return false;
    }
    const int64_t expected_vocab = model->d2t    ? model->d2t->ne[0]
                                 : model->output ? model->output->ne[1]
                                                 : (int64_t) model->vocab.n_tokens();
    if ((int64_t) n_vocab != expected_vocab) {
        LLAMA_LOG_WARN("%s: n_vocab mismatch (slrh=%d, draft_vocab=%lld)\n",
                __func__, n_vocab, (long long) expected_vocab);
        return false;
    }

    ggml_type v_ggml = GGML_TYPE_COUNT;
    int32_t eff_rank = rank;
    if (v_dtype == 0) {
        v_ggml = GGML_TYPE_F32;
    } else if (v_dtype == 1) {
        v_ggml = GGML_TYPE_F16;
    } else if (v_dtype == 2) {
        v_ggml = GGML_TYPE_Q8_0;
        eff_rank = ((rank + 31) / 32) * 32;
    } else {
        return false;
    }
    if (u_dtype != 0 && u_dtype != 1) {
        return false;
    }

    // Place SLRH on the same backend buffer type as the draft model's output / output_norm / layer 0
    const ggml_tensor * ref_t = model->output      ? model->output
                              : model->output_norm ? model->output_norm
                              : (!model->layers.empty() ? model->layers[0].wq : nullptr);
    ggml_backend_buffer_type_t buft = (ref_t && ref_t->buffer)
            ? ggml_backend_buffer_get_type(ref_t->buffer)
            : ggml_backend_cpu_buffer_type();
    const bool is_gpu = (buft != ggml_backend_cpu_buffer_type());
    const bool keep_u_f32 = (std::getenv("LLAMA_SLRH_U_F32") != nullptr);
    const ggml_type u_ggml = (u_dtype == 1 || (is_gpu && !keep_u_f32)) ? GGML_TYPE_F16 : GGML_TYPE_F32;

    if (model->buf_slrh) {
        ggml_backend_buffer_free(model->buf_slrh);
        model->buf_slrh = nullptr;
    }
    if (model->ctx_slrh) {
        model->dflash_lm_down = nullptr;
        model->dflash_lm_up   = nullptr;
        ggml_free(model->ctx_slrh);
        model->ctx_slrh = nullptr;
    }

    ggml_init_params p = { ggml_tensor_overhead() * 8, nullptr, true };
    model->ctx_slrh = ggml_init(p);
    if (!model->ctx_slrh) {
        return false;
    }

    ggml_tensor * t_down = ggml_new_tensor_2d(model->ctx_slrh, u_ggml, d_model, eff_rank);
    ggml_tensor * t_up   = ggml_new_tensor_2d(model->ctx_slrh, v_ggml, eff_rank, n_vocab);
    ggml_set_name(t_down, "draft_lm_down.weight");
    ggml_set_name(t_up,   "draft_lm_up.weight");

    model->buf_slrh = ggml_backend_alloc_ctx_tensors_from_buft(model->ctx_slrh, buft);
    if (!model->buf_slrh) {
        ggml_free(model->ctx_slrh);
        model->ctx_slrh = nullptr;
        return false;
    }

    // Upload U ([d_model, eff_rank], converting F32->F16 on GPU and zero-padding any tail rows)
    const size_t n_u_src = (size_t) d_model * (size_t) rank;
    const size_t n_u_dst = (size_t) d_model * (size_t) eff_rank;
    if (u_ggml == GGML_TYPE_F16 && u_dtype == 0) {
        std::vector<ggml_fp16_t> u_f16(n_u_dst, (ggml_fp16_t) 0);
        ggml_fp32_to_fp16_row((const float *) u_data, u_f16.data(), n_u_src);
        ggml_backend_tensor_set(t_down, u_f16.data(), 0, u_f16.size() * sizeof(ggml_fp16_t));
    } else if (eff_rank > rank) {
        const size_t elem_sz = (u_ggml == GGML_TYPE_F16) ? sizeof(ggml_fp16_t) : sizeof(float);
        std::vector<uint8_t> u_pad(n_u_dst * elem_sz, 0);
        std::memcpy(u_pad.data(), u_data, n_u_src * elem_sz);
        ggml_backend_tensor_set(t_down, u_pad.data(), 0, u_pad.size());
    } else {
        ggml_backend_tensor_set(t_down, u_data, 0, ggml_nbytes(t_down));
    }

    // Upload V ([eff_rank, n_vocab], bit-exact match for F32/F16/Q8_0)
    ggml_backend_tensor_set(t_up, v_data, 0, ggml_nbytes(t_up));

    model->dflash_lm_down               = t_down;
    model->dflash_lm_up                 = t_up;
    model->hparams.dflash_lm_head_rank  = (uint32_t) eff_rank;
    const uint32_t eff_top_k = (top_k < 0)
            ? (model->output != nullptr ? 128u : 0u)
            : (uint32_t) top_k;
    model->hparams.dflash_lm_head_top_k = eff_top_k;

    LLAMA_LOG_INFO("%s: GPU EAGLE-4 SLRH attached on %s (U=%s [%d,%d] %.2f MiB, V=%s [%d,%d] %.2f MiB, top_k=%d)\n",
            __func__, ggml_backend_buft_name(buft),
            ggml_type_name(u_ggml), d_model, eff_rank, (double) ggml_nbytes(t_down) / (1024.0 * 1024.0),
            ggml_type_name(v_ggml), eff_rank, n_vocab, (double) ggml_nbytes(t_up)   / (1024.0 * 1024.0),
            (int) model->hparams.dflash_lm_head_top_k);
    return true;
}

// read rows [row0, row0 + n_rows) of a 2D tensor as F32
static void llama_tensor_rows_to_f32(const ggml_tensor * tensor, int64_t row0, int64_t n_rows, float * out) {
    const size_t   nelements = (size_t) n_rows * tensor->ne[0];
    const size_t   offset    = (size_t) row0 * tensor->nb[1];
    const size_t   nbytes    = ggml_row_size(tensor->type, tensor->ne[0]) * n_rows;

    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(tensor, out, offset, nbytes);
        return;
    }

    std::vector<uint8_t> buf(nbytes);
    ggml_backend_tensor_get(tensor, buf.data(), offset, nbytes);

    const ggml_type_traits * traits = ggml_get_type_traits(tensor->type);
    if (tensor->type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) buf.data(), out, nelements);
    } else if (tensor->type == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row((const ggml_bf16_t *) buf.data(), out, nelements);
    } else if (ggml_is_quantized(tensor->type) && traits->to_float != nullptr) {
        traits->to_float(buf.data(), out, nelements);
    } else {
        GGML_ABORT("unsupported tensor type for dequantization: %s", ggml_type_name(tensor->type));
    }
}

uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out) {
    if (model->vocab.n_tokens() == 0 || model->tok_embd == nullptr) {
        return 0;
    }

    const ggml_tensor * tensor = model->tok_embd;
    const size_t nelements = ggml_nelements(tensor);
    GGML_ASSERT(nelements <= UINT32_MAX); // for the return type

    if (out == nullptr) {
        return (uint32_t) nelements;
    }

    llama_tensor_rows_to_f32(tensor, 0, tensor->ne[1], out);

    return (uint32_t) nelements;
}

uint32_t llama_model_n_tokens_delay(const struct llama_model * model) {
    return model->hparams.n_tokens_delay;
}

bool llama_model_classifier_free_guidance(const struct llama_model * model) {
    return model->hparams.classifier_free_guidance;
}

uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out) {
    if (model->vocab.n_tokens() == 0 || model->tok_embd == nullptr || tokens == nullptr || out == nullptr) {
        return 0;
    }

    const ggml_tensor * tensor = model->tok_embd;
    for (uint32_t i = 0; i < n_tokens; i++) {
        if (tokens[i] < 0 || tokens[i] >= tensor->ne[1]) {
            return 0;
        }
        llama_tensor_rows_to_f32(tensor, tokens[i], 1, out + (size_t) i * tensor->ne[0]);
    }

    return n_tokens * (uint32_t) tensor->ne[0];
}

std::vector<ggml_tensor *> llama_quant_get_tensors(const llama_model * model, const char * name) {
    std::vector<ggml_tensor *> res;
    for (const auto & [tname, tensor] : model->tensors_by_name) {
        if (tname == name) { res.push_back(tensor); }
    }

    return res;
}
