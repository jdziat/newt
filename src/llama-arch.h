#pragma once

#include "ggml.h" // ggml_op

#include <cstdint>
#include <string>
#include <set>
#include <vector>

struct gguf_context;

//
// gguf constants (sync with gguf.py)
//

enum llm_arch {
    LLM_ARCH_CLIP,
    LLM_ARCH_LLAMA,
    LLM_ARCH_LLAMA4,
    LLM_ARCH_DECI,
    LLM_ARCH_FALCON,
    LLM_ARCH_BAICHUAN,
    LLM_ARCH_GROK,
    LLM_ARCH_GPT2,
    LLM_ARCH_GPTJ,
    LLM_ARCH_GPTNEOX,
    LLM_ARCH_MPT,
    LLM_ARCH_STARCODER,
    LLM_ARCH_REFACT,
    LLM_ARCH_BERT,
    LLM_ARCH_MODERN_BERT,
    LLM_ARCH_NOMIC_BERT,
    LLM_ARCH_NOMIC_BERT_MOE,
    LLM_ARCH_NEO_BERT,
    LLM_ARCH_JINA_BERT_V2,
    LLM_ARCH_JINA_BERT_V3,
    LLM_ARCH_BLOOM,
    LLM_ARCH_STABLELM,
    LLM_ARCH_QWEN,
    LLM_ARCH_QWEN2,
    LLM_ARCH_QWEN2MOE,
    LLM_ARCH_QWEN2VL,
    LLM_ARCH_QWEN3,
    LLM_ARCH_QWEN3MOE,
    LLM_ARCH_QWEN3NEXT,
    LLM_ARCH_QWEN3VL,
    LLM_ARCH_QWEN3VLMOE,
    LLM_ARCH_QWEN35,
    LLM_ARCH_QWEN35MOE,
    LLM_ARCH_PHI2,
    LLM_ARCH_PHI3,
    LLM_ARCH_PHIMOE,
    LLM_ARCH_PLAMO,
    LLM_ARCH_PLAMO2,
    LLM_ARCH_PLAMO3,
    LLM_ARCH_CODESHELL,
    LLM_ARCH_ORION,
    LLM_ARCH_INTERNLM2,
    LLM_ARCH_MINICPM,
    LLM_ARCH_MINICPM3,
    LLM_ARCH_GEMMA,
    LLM_ARCH_GEMMA2,
    LLM_ARCH_GEMMA3,
    LLM_ARCH_GEMMA3N,
    LLM_ARCH_GEMMA4,
    LLM_ARCH_GEMMA_EMBEDDING,
    LLM_ARCH_STARCODER2,
    LLM_ARCH_MAMBA,
    LLM_ARCH_MAMBA2,
    LLM_ARCH_JAMBA,
    LLM_ARCH_FALCON_H1,
    LLM_ARCH_XVERSE,
    LLM_ARCH_COMMAND_R,
    LLM_ARCH_COHERE2,
    LLM_ARCH_DBRX,
    LLM_ARCH_OLMO,
    LLM_ARCH_OLMO2,
    LLM_ARCH_OLMOE,
    LLM_ARCH_OPENELM,
    LLM_ARCH_ARCTIC,
    LLM_ARCH_DEEPSEEK,
    LLM_ARCH_DEEPSEEK2,
    LLM_ARCH_CHATGLM,
    LLM_ARCH_GLM4,
    LLM_ARCH_GLM4_MOE,
    LLM_ARCH_BITNET,
    LLM_ARCH_T5,
    LLM_ARCH_T5ENCODER,
    LLM_ARCH_JAIS,
    LLM_ARCH_NEMOTRON,
    LLM_ARCH_NEMOTRON_H,
    LLM_ARCH_NEMOTRON_H_MOE,
    LLM_ARCH_EXAONE,
    LLM_ARCH_EXAONE4,
    LLM_ARCH_EXAONE_MOE,
    LLM_ARCH_RWKV6,
    LLM_ARCH_RWKV6QWEN2,
    LLM_ARCH_RWKV7,
    LLM_ARCH_ARWKV7,
    LLM_ARCH_GRANITE,
    LLM_ARCH_GRANITE_MOE,
    LLM_ARCH_GRANITE_HYBRID,
    LLM_ARCH_CHAMELEON,
    LLM_ARCH_WAVTOKENIZER_DEC,
    LLM_ARCH_PLM,
    LLM_ARCH_BAILINGMOE,
    LLM_ARCH_BAILINGMOE2,
    LLM_ARCH_DOTS1,
    LLM_ARCH_ARCEE,
    LLM_ARCH_AFMOE,
    LLM_ARCH_ERNIE4_5,
    LLM_ARCH_ERNIE4_5_MOE,
    LLM_ARCH_HUNYUAN_MOE,
    LLM_ARCH_HUNYUAN_DENSE,
    LLM_ARCH_SMOLLM3,
    LLM_ARCH_OPENAI_MOE,
    LLM_ARCH_LFM2,
    LLM_ARCH_LFM2MOE,
    LLM_ARCH_DREAM,
    LLM_ARCH_SMALLTHINKER,
    LLM_ARCH_LLADA,
    LLM_ARCH_LLADA_MOE,
    LLM_ARCH_SEED_OSS,
    LLM_ARCH_GROVEMOE,
    LLM_ARCH_APERTUS,
    LLM_ARCH_MINIMAX_M2,
    LLM_ARCH_COGVLM,
    LLM_ARCH_RND1,
    LLM_ARCH_PANGU_EMBED,
    LLM_ARCH_MISTRAL3,
    LLM_ARCH_MIMO2,
    LLM_ARCH_STEP35,
    LLM_ARCH_LLAMA_EMBED,
    LLM_ARCH_MAINCODER,
    LLM_ARCH_KIMI_LINEAR,
    LLM_ARCH_GLM_DSA,
    LLM_ARCH_DEEPSEEK4,
    LLM_ARCH_QWEN4EXP,     // Qwen3.8-Flash-Next (HF qwen4_exp)
    LLM_ARCH_INKLING2_LOOP, // ThinkingMachines Inkling-2-Mini (3-pass looped MoE)
    LLM_ARCH_PADDLEOCR,
    LLM_ARCH_ZAYA,
    LLM_ARCH_UNKNOWN,
};

enum llm_kv {
    LLM_KV_GENERAL_TYPE,
    LLM_KV_GENERAL_ARCHITECTURE,
    LLM_KV_GENERAL_QUANTIZATION_VERSION,
    LLM_KV_GENERAL_ALIGNMENT,
    LLM_KV_GENERAL_FILE_TYPE,
    LLM_KV_GENERAL_SAMPLING_SEQUENCE,
    LLM_KV_GENERAL_SAMPLING_TOP_K,
    LLM_KV_GENERAL_SAMPLING_TOP_P,
    LLM_KV_GENERAL_SAMPLING_MIN_P,
    LLM_KV_GENERAL_SAMPLING_XTC_PROBABILITY,
    LLM_KV_GENERAL_SAMPLING_XTC_THRESHOLD,
    LLM_KV_GENERAL_SAMPLING_TEMP,
    LLM_KV_GENERAL_SAMPLING_PENALTY_LAST_N,
    LLM_KV_GENERAL_SAMPLING_PENALTY_REPEAT,
    LLM_KV_GENERAL_SAMPLING_MIROSTAT,
    LLM_KV_GENERAL_SAMPLING_MIROSTAT_TAU,
    LLM_KV_GENERAL_SAMPLING_MIROSTAT_ETA,
    LLM_KV_GENERAL_NAME,
    LLM_KV_GENERAL_AUTHOR,
    LLM_KV_GENERAL_VERSION,
    LLM_KV_GENERAL_URL,
    LLM_KV_GENERAL_DESCRIPTION,
    LLM_KV_GENERAL_LICENSE,
    LLM_KV_GENERAL_SOURCE_URL,
    LLM_KV_GENERAL_SOURCE_HF_REPO,

    LLM_KV_VOCAB_SIZE,
    LLM_KV_CONTEXT_LENGTH,
    LLM_KV_EMBEDDING_LENGTH,
    LLM_KV_EMBEDDING_LENGTH_OUT,
    LLM_KV_EMBEDDING_LENGTH_PER_LAYER_INP,
    LLM_KV_FEATURES_LENGTH,
    LLM_KV_BLOCK_COUNT,
    LLM_KV_LEADING_DENSE_BLOCK_COUNT,
    LLM_KV_FEED_FORWARD_LENGTH,
    LLM_KV_EXPERT_FEED_FORWARD_LENGTH,
    LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH,
    LLM_KV_EXPERT_CHUNK_FEED_FORWARD_LENGTH,
    LLM_KV_SWIGLU_CLAMP_EXP,
    LLM_KV_SWIGLU_CLAMP_SHEXP,
    LLM_KV_USE_PARALLEL_RESIDUAL,
    LLM_KV_TENSOR_DATA_LAYOUT,
    LLM_KV_EXPERT_COUNT,
    LLM_KV_EXPERT_USED_COUNT,
    LLM_KV_EXPERT_SHARED_COUNT,
    LLM_KV_EXPERT_GROUP_COUNT,
    LLM_KV_EXPERT_GROUP_USED_COUNT,
    LLM_KV_EXPERT_WEIGHTS_SCALE,
    LLM_KV_EXPERT_WEIGHTS_NORM,
    LLM_KV_EXPERT_GATING_FUNC,
    LLM_KV_EXPERT_GROUP_SCALE,
    LLM_KV_EXPERTS_PER_GROUP,
    LLM_KV_MOE_EVERY_N_LAYERS,
    LLM_KV_NEXTN_PREDICT_LAYERS,

    LLM_KV_EAGLE3_LAYER_INDICES,
    LLM_KV_EAGLE3_HIDDEN_SIZE,
    LLM_KV_EAGLE3_N_HEAD,
    LLM_KV_EAGLE3_N_HEAD_KV,

    LLM_KV_NUM_DEEPSTACK_LAYERS,
    LLM_KV_POOLING_TYPE,
    LLM_KV_LOGIT_SCALE,
    LLM_KV_DECODER_START_TOKEN_ID,
    LLM_KV_DECODER_BLOCK_COUNT,
    LLM_KV_ATTN_LOGIT_SOFTCAPPING,
    LLM_KV_ROUTER_LOGIT_SOFTCAPPING,
    LLM_KV_FINAL_LOGIT_SOFTCAPPING,
    LLM_KV_SWIN_NORM,
    LLM_KV_RESCALE_EVERY_N_LAYERS,
    LLM_KV_TIME_MIX_EXTRA_DIM,
    LLM_KV_TIME_DECAY_EXTRA_DIM,
    LLM_KV_RESIDUAL_SCALE,
    LLM_KV_EMBEDDING_SCALE,
    LLM_KV_TOKEN_SHIFT_COUNT,
    LLM_KV_INTERLEAVE_MOE_LAYER_STEP,
    LLM_KV_FULL_ATTENTION_INTERVAL,

    LLM_KV_ATTENTION_HEAD_COUNT,
    LLM_KV_ATTENTION_HEAD_COUNT_KV,
    LLM_KV_ATTENTION_MAX_ALIBI_BIAS,
    LLM_KV_ATTENTION_CLAMP_KQV,
    LLM_KV_ATTENTION_KEY_LENGTH,
    LLM_KV_ATTENTION_VALUE_LENGTH,
    LLM_KV_ATTENTION_LAYERNORM_EPS,
    LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,
    LLM_KV_ATTENTION_GROUPNORM_EPS,
    LLM_KV_ATTENTION_GROUPNORM_GROUPS,
    LLM_KV_ATTENTION_CAUSAL,
    LLM_KV_ATTENTION_Q_LORA_RANK,
    LLM_KV_ATTENTION_KV_LORA_RANK,
    LLM_KV_ATTENTION_DECAY_LORA_RANK,
    LLM_KV_ATTENTION_ICLR_LORA_RANK,
    LLM_KV_ATTENTION_VALUE_RESIDUAL_MIX_LORA_RANK,
    LLM_KV_ATTENTION_GATE_LORA_RANK,
    LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT,
    LLM_KV_ATTENTION_SLIDING_WINDOW,
    LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN,
    LLM_KV_ATTENTION_SHARED_KV_LAYERS,
    LLM_KV_ATTENTION_SCALE,
    LLM_KV_ATTENTION_OUTPUT_SCALE,
    LLM_KV_ATTENTION_TEMPERATURE_LENGTH,
    LLM_KV_ATTENTION_TEMPERATURE_SCALE,
    LLM_KV_ATTENTION_KEY_LENGTH_MLA,
    LLM_KV_ATTENTION_VALUE_LENGTH_MLA,
    LLM_KV_ATTENTION_KEY_LENGTH_SWA,
    LLM_KV_ATTENTION_VALUE_LENGTH_SWA,

    LLM_KV_ROPE_DIMENSION_COUNT,
    LLM_KV_ROPE_DIMENSION_COUNT_SWA,
    LLM_KV_ROPE_DIMENSION_SECTIONS,
    LLM_KV_ROPE_FREQ_BASE,
    LLM_KV_ROPE_FREQ_BASE_SWA,
    LLM_KV_ROPE_SCALE_LINEAR,
    LLM_KV_ROPE_SCALING_TYPE,
    LLM_KV_ROPE_SCALING_FACTOR,
    LLM_KV_ROPE_SCALING_ATTN_FACTOR,
    LLM_KV_ROPE_SCALING_ORIG_CTX_LEN,
    LLM_KV_ROPE_SCALING_FINETUNED,
    LLM_KV_ROPE_SCALING_YARN_LOG_MUL,
    LLM_KV_ROPE_SCALING_YARN_EXT_FACTOR,
    LLM_KV_ROPE_SCALING_YARN_ATTN_FACTOR,
    LLM_KV_ROPE_SCALING_YARN_BETA_FAST,
    LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,

    LLM_KV_SPLIT_NO,
    LLM_KV_SPLIT_COUNT,
    LLM_KV_SPLIT_TENSORS_COUNT,

    LLM_KV_SSM_INNER_SIZE,
    LLM_KV_SSM_CONV_KERNEL,
    LLM_KV_SSM_STATE_SIZE,
    LLM_KV_SSM_TIME_STEP_RANK,
    LLM_KV_SSM_GROUP_COUNT,
    LLM_KV_SSM_DT_B_C_RMS,

    LLM_KV_KDA_HEAD_DIM,

    // GLM-5.3 (glm-dsa)
    LLM_KV_ATTENTION_INDEX_TOPK,
    LLM_KV_ATTENTION_LAYER_TYPES,
    LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,
    LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,
    LLM_KV_ATTENTION_INDEXER_POOL_SIZE,
    LLM_KV_MHC_HC_MULT,
    LLM_KV_MHC_SINKHORN_ITERS,
    LLM_KV_MHC_EPS,

    // DeepSeek V4 Flash (deepseek4)
    LLM_KV_DSV4_COMPRESS_RATIOS,
    LLM_KV_DSV4_HC_MULT,
    LLM_KV_DSV4_HC_SINKHORN_ITERS,
    LLM_KV_DSV4_HC_EPS,
    LLM_KV_DSV4_SLIDING_WINDOW,
    LLM_KV_DSV4_O_GROUPS,
    LLM_KV_DSV4_O_LORA_RANK,
    LLM_KV_DSV4_Q_LORA_RANK,
    LLM_KV_DSV4_N_HASH_LAYERS,
    LLM_KV_DSV4_ORIGINAL_LAYER_IDS,
    LLM_KV_DSV4_SWIGLU_LIMIT,
    LLM_KV_DSV4_ROUTE_SCALE,
    LLM_KV_DSV4_COMPRESS_ROPE_THETA,
    LLM_KV_DSV4_INDEXER_N_HEAD,
    LLM_KV_DSV4_INDEXER_HEAD_DIM,
    LLM_KV_DSV4_INDEXER_TOP_K,
    // DSpark / mtp stages (provisional until the DSpark milestone)
    LLM_KV_DSV4_DSPARK_BLOCK_SIZE,
    LLM_KV_DSV4_DSPARK_NOISE_TOKEN_ID,
    LLM_KV_DSV4_DSPARK_TARGET_LAYER_IDS,
    LLM_KV_DSV4_DSPARK_MARKOV_RANK,
    LLM_KV_DSV4_DSPARK_ONLY,

    // Qwen3.8-Flash-Next (qwen4exp); key names as written by llama.cpp PR #27742
    LLM_KV_Q4X_HC_COUNT,
    LLM_KV_Q4X_HC_LOW_RANK,
    LLM_KV_Q4X_INDEXER_TOP_K,
    LLM_KV_Q4X_COMPRESS_RATIOS,
    LLM_KV_Q4X_PLE_LAYERS,
    LLM_KV_Q4X_PLE_NGRAM_SIZE,
    LLM_KV_Q4X_PLE_HEADS_PER_NGRAM,
    LLM_KV_Q4X_PLE_CONV_KERNEL,
    LLM_KV_Q4X_PLE_LAYER_MULTIPLIERS,
    LLM_KV_Q4X_PLE_HEAD_OFFSETS,
    LLM_KV_Q4X_PLE_HEAD_VOCAB_SIZES,
    LLM_KV_Q4X_PLE_EOS_TOKEN_ID,
    LLM_KV_Q4X_PLE_IMAGE_TOKEN_ID,
    LLM_KV_Q4X_PLE_VIDEO_TOKEN_ID,

    // Inkling-2-Loop (ThinkingMachines Inkling-2-Mini)
    LLM_KV_INKLING_LOOP_START,
    LLM_KV_INKLING_LOOP_END,
    LLM_KV_INKLING_LOOP_NUM_PASSES,
    LLM_KV_INKLING_LOOP_GATE_RANK,
    LLM_KV_INKLING_ATTN_RES_BLOCK_LAYERS,
    LLM_KV_INKLING_D_REL,
    LLM_KV_INKLING_REL_EXTENT,
    LLM_KV_INKLING_QK_L2_CLIP,
    LLM_KV_INKLING_REL_L2_CLIP,
    LLM_KV_INKLING_LOG_SCALE_ALPHA,
    LLM_KV_INKLING_LOG_SCALE_N_FLOOR,
    LLM_KV_INKLING_MLP_GATE_SOFTCAP,
    LLM_KV_INKLING_MLP_UP_SOFTCAP,
    LLM_KV_INKLING_SWA_LAYERS,

    LLM_KV_WKV_HEAD_SIZE,

    LLM_KV_TOKENIZER_MODEL,
    LLM_KV_TOKENIZER_PRE,
    LLM_KV_TOKENIZER_LIST,
    LLM_KV_TOKENIZER_TOKEN_TYPE,
    LLM_KV_TOKENIZER_TOKEN_TYPE_COUNT,
    LLM_KV_TOKENIZER_SCORES,
    LLM_KV_TOKENIZER_MERGES,
    LLM_KV_TOKENIZER_BOS_ID,
    LLM_KV_TOKENIZER_EOS_ID,
    LLM_KV_TOKENIZER_EOT_ID,
    LLM_KV_TOKENIZER_EOM_ID,
    LLM_KV_TOKENIZER_UNK_ID,
    LLM_KV_TOKENIZER_SEP_ID,
    LLM_KV_TOKENIZER_PAD_ID,
    LLM_KV_TOKENIZER_CLS_ID,
    LLM_KV_TOKENIZER_MASK_ID,
    LLM_KV_TOKENIZER_ADD_BOS,
    LLM_KV_TOKENIZER_ADD_EOS,
    LLM_KV_TOKENIZER_ADD_SEP,
    LLM_KV_TOKENIZER_ADD_PREFIX,
    LLM_KV_TOKENIZER_REMOVE_EXTRA_WS,
    LLM_KV_TOKENIZER_PRECOMPILED_CHARSMAP,
    LLM_KV_TOKENIZER_HF_JSON,
    LLM_KV_TOKENIZER_RWKV,
    LLM_KV_TOKENIZER_CHAT_TEMPLATE,
    LLM_KV_TOKENIZER_FIM_PRE_ID,
    LLM_KV_TOKENIZER_FIM_SUF_ID,
    LLM_KV_TOKENIZER_FIM_MID_ID,
    LLM_KV_TOKENIZER_FIM_PAD_ID,
    LLM_KV_TOKENIZER_FIM_REP_ID,
    LLM_KV_TOKENIZER_FIM_SEP_ID,

    LLM_KV_ADAPTER_TYPE,
    LLM_KV_ADAPTER_LORA_ALPHA,
    LLM_KV_ADAPTER_LORA_TASK_NAME,
    LLM_KV_ADAPTER_LORA_PROMPT_PREFIX,
    LLM_KV_ADAPTER_ALORA_INVOCATION_TOKENS,

    LLM_KV_POSNET_EMBEDDING_LENGTH,
    LLM_KV_POSNET_BLOCK_COUNT,

    LLM_KV_CONVNEXT_EMBEDDING_LENGTH,
    LLM_KV_CONVNEXT_BLOCK_COUNT,

    LLM_KV_CLASSIFIER_OUTPUT_LABELS,

    LLM_KV_SHORTCONV_L_CACHE,

    LLM_KV_XIELU_ALPHA_N,
    LLM_KV_XIELU_ALPHA_P,
    LLM_KV_XIELU_BETA,
    LLM_KV_XIELU_EPS,

    // deprecated:
    LLM_KV_TOKENIZER_PREFIX_ID,
    LLM_KV_TOKENIZER_SUFFIX_ID,
    LLM_KV_TOKENIZER_MIDDLE_ID,

    // sentence-transformers dense layers in and out features
    LLM_KV_DENSE_2_FEAT_IN,
    LLM_KV_DENSE_2_FEAT_OUT,
    LLM_KV_DENSE_3_FEAT_IN,
    LLM_KV_DENSE_3_FEAT_OUT,

    // Diffusion model metadata keys (image/video generation)
    // General diffusion parameters
    LLM_KV_DIFFUSION_MODEL_TYPE,           // "sd15", "sdxl", "flux", "sd3", "video"
    LLM_KV_DIFFUSION_IN_CHANNELS,
    LLM_KV_DIFFUSION_OUT_CHANNELS,
    LLM_KV_DIFFUSION_LATENT_CHANNELS,
    LLM_KV_DIFFUSION_PREDICTION_TYPE,      // "epsilon", "v_prediction", "sample"

    // Scheduler parameters
    LLM_KV_DIFFUSION_SCHEDULER_TYPE,       // "ddpm", "ddim", "euler", "euler_a", "dpm", "flow_match"
    LLM_KV_DIFFUSION_SCHEDULER_TIMESTEPS,
    LLM_KV_DIFFUSION_SCHEDULER_BETA_START,
    LLM_KV_DIFFUSION_SCHEDULER_BETA_END,
    LLM_KV_DIFFUSION_SCHEDULER_BETA_SCHEDULE, // "linear", "scaled_linear", "squaredcos_cap_v2"

    // VAE encoder parameters
    LLM_KV_DIFFUSION_VAE_ENCODER_IN_CHANNELS,
    LLM_KV_DIFFUSION_VAE_ENCODER_OUT_CHANNELS,
    LLM_KV_DIFFUSION_VAE_ENCODER_BLOCK_COUNT,
    LLM_KV_DIFFUSION_VAE_ENCODER_EMBEDDING_LENGTH,
    LLM_KV_DIFFUSION_VAE_ENCODER_DOUBLE_Z,
    LLM_KV_DIFFUSION_VAE_ENCODER_CHANNEL_MULT,
    LLM_KV_DIFFUSION_VAE_ENCODER_RESNET_GROUPS,

    // VAE decoder parameters
    LLM_KV_DIFFUSION_VAE_DECODER_IN_CHANNELS,
    LLM_KV_DIFFUSION_VAE_DECODER_OUT_CHANNELS,
    LLM_KV_DIFFUSION_VAE_DECODER_BLOCK_COUNT,
    LLM_KV_DIFFUSION_VAE_DECODER_EMBEDDING_LENGTH,
    LLM_KV_DIFFUSION_VAE_DECODER_CHANNEL_MULT,
    LLM_KV_DIFFUSION_VAE_DECODER_RESNET_GROUPS,

    // VAE scaling factor
    LLM_KV_DIFFUSION_VAE_SCALING_FACTOR,
    LLM_KV_DIFFUSION_VAE_SHIFT_FACTOR,     // for FLUX/SD3

    // U-Net parameters (SD1.5, SDXL)
    LLM_KV_DIFFUSION_UNET_IN_CHANNELS,
    LLM_KV_DIFFUSION_UNET_OUT_CHANNELS,
    LLM_KV_DIFFUSION_UNET_BLOCK_COUNT,
    LLM_KV_DIFFUSION_UNET_CONTEXT_DIM,
    LLM_KV_DIFFUSION_UNET_MODEL_CHANNELS,
    LLM_KV_DIFFUSION_UNET_ATTENTION_HEAD_COUNT,
    LLM_KV_DIFFUSION_UNET_TRANSFORMER_DEPTH,
    LLM_KV_DIFFUSION_UNET_CHANNEL_MULT,
    LLM_KV_DIFFUSION_UNET_USE_LINEAR_PROJECTION,
    LLM_KV_DIFFUSION_UNET_TIME_EMBEDDING_DIM,

    // DiT/MMDiT parameters (FLUX, SD3)
    LLM_KV_DIFFUSION_DIT_IN_CHANNELS,
    LLM_KV_DIFFUSION_DIT_OUT_CHANNELS,
    LLM_KV_DIFFUSION_DIT_HIDDEN_SIZE,
    LLM_KV_DIFFUSION_DIT_DEPTH,
    LLM_KV_DIFFUSION_DIT_NUM_HEADS,
    LLM_KV_DIFFUSION_DIT_PATCH_SIZE,
    LLM_KV_DIFFUSION_DIT_MLP_RATIO,
    LLM_KV_DIFFUSION_DIT_JOINT_ATTENTION_DIM,  // for MM-DiT (SD3)
    LLM_KV_DIFFUSION_DIT_POOLED_PROJECTION_DIM, // for FLUX/SD3

    // Text encoder parameters (CLIP, T5, etc.)
    LLM_KV_DIFFUSION_TEXT_ENCODER_COUNT,   // number of text encoders (1 for SD, 2 for SDXL, 3 for SD3)
    LLM_KV_DIFFUSION_TEXT_ENCODER_TYPE,    // "clip_l", "clip_g", "t5_xxl", "clip_l+clip_g", etc.
    LLM_KV_DIFFUSION_TEXT_ENCODER_HIDDEN_SIZE,
    LLM_KV_DIFFUSION_TEXT_ENCODER_INTERMEDIATE_SIZE,
    LLM_KV_DIFFUSION_TEXT_ENCODER_NUM_HEADS,
    LLM_KV_DIFFUSION_TEXT_ENCODER_NUM_LAYERS,
    LLM_KV_DIFFUSION_TEXT_ENCODER_MAX_POSITION,
    LLM_KV_DIFFUSION_TEXT_ENCODER_PROJECTION_DIM,

    // Temporal/video model parameters
    LLM_KV_DIFFUSION_TEMPORAL_BLOCK_COUNT,
    LLM_KV_DIFFUSION_TEMPORAL_ATTENTION_HEAD_COUNT,
    LLM_KV_DIFFUSION_TEMPORAL_MAX_FRAMES,
    LLM_KV_DIFFUSION_TEMPORAL_COMPRESSION_RATIO,

    // Image size parameters
    LLM_KV_DIFFUSION_IMAGE_SIZE,           // default image size
    LLM_KV_DIFFUSION_SAMPLE_SIZE,          // latent sample size

    // Existing text-diffusion parameter (for LLaDA, Dream, etc.)
    LLM_KV_DIFFUSION_SHIFT_LOGITS,

    // ZAYA1.5 CCA + EDA Router + Self-Speculative Diffusion parameters
    LLM_KV_ZAYA_CCA_TIME0,
    LLM_KV_ZAYA_CCA_TIME1,
    LLM_KV_ZAYA_ROUTER_HIDDEN_SIZE,
    LLM_KV_ZAYA_DIFF_BLOCK_SIZE,
    LLM_KV_ZAYA_DIFF_MARKOV_RANK,
    LLM_KV_ZAYA_DIFF_MASK_TOKEN_ID,
};

enum llm_tensor {
    LLM_TENSOR_TOKEN_EMBD,
    LLM_TENSOR_TOKEN_EMBD_NORM,
    LLM_TENSOR_TOKEN_TYPES,
    LLM_TENSOR_POS_EMBD,
    LLM_TENSOR_DENSE_2_OUT,
    LLM_TENSOR_DENSE_3_OUT,
    LLM_TENSOR_OUTPUT,
    LLM_TENSOR_OUTPUT_NORM,
    LLM_TENSOR_OUTPUT_NORM_LFM2, // fix for wrong tensor name
    LLM_TENSOR_ROPE_FREQS,
    LLM_TENSOR_ROPE_FACTORS_LONG,
    LLM_TENSOR_ROPE_FACTORS_SHORT,
    LLM_TENSOR_ATTN_Q,
    LLM_TENSOR_ATTN_K,
    LLM_TENSOR_ATTN_V,
    LLM_TENSOR_ATTN_QKV,
    LLM_TENSOR_ATTN_OUT,
    LLM_TENSOR_ATTN_NORM,
    LLM_TENSOR_ATTN_NORM_2,
    LLM_TENSOR_ATTN_OUT_NORM,
    LLM_TENSOR_ATTN_POST_NORM,
    LLM_TENSOR_ATTN_ROT_EMBD,
    LLM_TENSOR_ATTN_SINKS,
    LLM_TENSOR_ATTN_GATE,
    LLM_TENSOR_FFN_GATE_INP,
    LLM_TENSOR_FFN_GATE_INP_SHEXP,
    LLM_TENSOR_FFN_NORM,
    LLM_TENSOR_FFN_POST_NORM,
    LLM_TENSOR_FFN_PRE_NORM_2,
    LLM_TENSOR_FFN_POST_NORM_1,
    LLM_TENSOR_FFN_POST_NORM_2,
    LLM_TENSOR_FFN_GATE,
    LLM_TENSOR_FFN_DOWN,
    LLM_TENSOR_FFN_UP,
    LLM_TENSOR_FFN_ACT,
    LLM_TENSOR_FFN_DOWN_EXP,  // split experts for backward compatibility
    LLM_TENSOR_FFN_GATE_EXP,
    LLM_TENSOR_FFN_UP_EXP,
    LLM_TENSOR_FFN_NORM_EXPS,
    LLM_TENSOR_FFN_DOWN_EXPS, // merged experts
    LLM_TENSOR_FFN_GATE_EXPS,
    LLM_TENSOR_FFN_UP_EXPS,
    LLM_TENSOR_FFN_GATE_UP_EXPS, // fused gate+up expert weights (gemma4)
    LLM_TENSOR_FFN_DOWN_SHEXP,
    LLM_TENSOR_FFN_GATE_SHEXP,
    LLM_TENSOR_FFN_UP_SHEXP,
    LLM_TENSOR_FFN_DOWN_CHEXPS,
    LLM_TENSOR_FFN_GATE_CHEXPS,
    LLM_TENSOR_FFN_UP_CHEXPS,
    LLM_TENSOR_FFN_EXP_PROBS_B,
    LLM_TENSOR_FFN_LATENT_UP,    // LatentMoE: projects hidden→latent before expert computation
    LLM_TENSOR_FFN_LATENT_DOWN,  // LatentMoE: projects latent→hidden after expert computation
    LLM_TENSOR_ATTN_Q_NORM,
    LLM_TENSOR_ATTN_K_NORM,
    LLM_TENSOR_LAYER_OUT_NORM,
    LLM_TENSOR_LAYER_OUT_SCALE,
    LLM_TENSOR_POST_ATTN_NORM,
    LLM_TENSOR_POST_MLP_NORM,
    LLM_TENSOR_PER_LAYER_TOKEN_EMBD, // gemma3n
    LLM_TENSOR_PER_LAYER_MODEL_PROJ, // gemma3n
    LLM_TENSOR_PER_LAYER_INP_GATE,   // gemma3n
    LLM_TENSOR_PER_LAYER_PROJ,       // gemma3n
    LLM_TENSOR_PER_LAYER_PROJ_NORM,  // gemma3n
    LLM_TENSOR_PER_LAYER_POST_NORM,  // gemma3n
    LLM_TENSOR_ALTUP_PROJ,           // gemma3n
    LLM_TENSOR_ALTUP_UNEMBD_PROJ,    // gemma3n
    LLM_TENSOR_ALTUP_CORRECT_COEF,   // gemma3n
    LLM_TENSOR_ALTUP_CORRECT_SCALE,  // gemma3n
    LLM_TENSOR_ALTUP_PREDICT_COEF,   // gemma3n
    LLM_TENSOR_ALTUP_ROUTER,         // gemma3n
    LLM_TENSOR_ALTUP_ROUTER_NORM,    // gemma3n
    LLM_TENSOR_LAUREL_L,             // gemma3n
    LLM_TENSOR_LAUREL_R,             // gemma3n
    LLM_TENSOR_LAUREL_POST_NORM,     // gemma3n
    LLM_TENSOR_SSM_IN,
    LLM_TENSOR_SSM_CONV1D,
    LLM_TENSOR_SSM_X,
    LLM_TENSOR_SSM_DT,
    LLM_TENSOR_SSM_DT_NORM,
    LLM_TENSOR_SSM_A,
    LLM_TENSOR_SSM_A_NOSCAN,        // qwen3next special case with MUL instead of SSM_SCAN
    LLM_TENSOR_SSM_B_NORM,
    LLM_TENSOR_SSM_C_NORM,
    LLM_TENSOR_SSM_D,
    LLM_TENSOR_SSM_NORM,
    LLM_TENSOR_SSM_OUT,
    LLM_TENSOR_SSM_BETA_ALPHA,      // qwen3next
    LLM_TENSOR_SSM_ALPHA,           // qwen3.5
    // Kimi Linear KDA (using SSM_ prefix for consistency)
    LLM_TENSOR_SSM_CONV1D_Q,        // kimi: Q conv1d weight
    LLM_TENSOR_SSM_CONV1D_K,        // kimi: K conv1d weight
    LLM_TENSOR_SSM_CONV1D_V,        // kimi: V conv1d weight
    LLM_TENSOR_SSM_F_A,             // kimi: forget gate projection A
    LLM_TENSOR_SSM_F_B,             // kimi: forget gate projection B
    LLM_TENSOR_SSM_BETA,            // kimi: beta mixing coefficient and qwen3.5
    LLM_TENSOR_SSM_G_A,             // kimi: output gate projection A
    LLM_TENSOR_SSM_G_B,             // kimi: output gate projection B
    LLM_TENSOR_TIME_MIX_W0,
    LLM_TENSOR_TIME_MIX_W1,
    LLM_TENSOR_TIME_MIX_W2,
    LLM_TENSOR_TIME_MIX_A0,
    LLM_TENSOR_TIME_MIX_A1,
    LLM_TENSOR_TIME_MIX_A2,
    LLM_TENSOR_TIME_MIX_V0,
    LLM_TENSOR_TIME_MIX_V1,
    LLM_TENSOR_TIME_MIX_V2,
    LLM_TENSOR_TIME_MIX_G1,
    LLM_TENSOR_TIME_MIX_G2,
    LLM_TENSOR_TIME_MIX_K_K,
    LLM_TENSOR_TIME_MIX_K_A,
    LLM_TENSOR_TIME_MIX_R_K,
    LLM_TENSOR_TIME_MIX_LERP_X,
    LLM_TENSOR_TIME_MIX_LERP_W,
    LLM_TENSOR_TIME_MIX_LERP_K,
    LLM_TENSOR_TIME_MIX_LERP_V,
    LLM_TENSOR_TIME_MIX_LERP_R,
    LLM_TENSOR_TIME_MIX_LERP_G,
    LLM_TENSOR_TIME_MIX_LERP_FUSED,
    LLM_TENSOR_TIME_MIX_FIRST,
    LLM_TENSOR_TIME_MIX_DECAY,
    LLM_TENSOR_TIME_MIX_DECAY_W1,
    LLM_TENSOR_TIME_MIX_DECAY_W2,
    LLM_TENSOR_TIME_MIX_KEY,
    LLM_TENSOR_TIME_MIX_VALUE,
    LLM_TENSOR_TIME_MIX_RECEPTANCE,
    LLM_TENSOR_TIME_MIX_GATE,
    LLM_TENSOR_TIME_MIX_LN,
    LLM_TENSOR_TIME_MIX_OUTPUT,
    LLM_TENSOR_CHANNEL_MIX_LERP_K,
    LLM_TENSOR_CHANNEL_MIX_LERP_R,
    LLM_TENSOR_CHANNEL_MIX_KEY,
    LLM_TENSOR_CHANNEL_MIX_RECEPTANCE,
    LLM_TENSOR_CHANNEL_MIX_VALUE,
    LLM_TENSOR_ATTN_Q_A,
    LLM_TENSOR_ATTN_Q_B,
    LLM_TENSOR_ATTN_KV_A_MQA,
    LLM_TENSOR_ATTN_KV_B,
    LLM_TENSOR_ATTN_K_B,
    LLM_TENSOR_ATTN_V_B,
    LLM_TENSOR_ATTN_Q_A_NORM,
    LLM_TENSOR_ATTN_KV_A_NORM,
    LLM_TENSOR_ATTN_SUB_NORM,
    LLM_TENSOR_FFN_SUB_NORM,
    LLM_TENSOR_DEC_ATTN_NORM,
    LLM_TENSOR_DEC_ATTN_Q,
    LLM_TENSOR_DEC_ATTN_K,
    LLM_TENSOR_DEC_ATTN_V,
    LLM_TENSOR_DEC_ATTN_OUT,
    LLM_TENSOR_DEC_ATTN_REL_B,
    LLM_TENSOR_DEC_CROSS_ATTN_NORM,
    LLM_TENSOR_DEC_CROSS_ATTN_Q,
    LLM_TENSOR_DEC_CROSS_ATTN_K,
    LLM_TENSOR_DEC_CROSS_ATTN_V,
    LLM_TENSOR_DEC_CROSS_ATTN_OUT,
    LLM_TENSOR_DEC_CROSS_ATTN_REL_B,
    LLM_TENSOR_DEC_FFN_NORM,
    LLM_TENSOR_DEC_FFN_GATE,
    LLM_TENSOR_DEC_FFN_DOWN,
    LLM_TENSOR_DEC_FFN_UP,
    LLM_TENSOR_DEC_OUTPUT_NORM,
    LLM_TENSOR_ENC_ATTN_NORM,
    LLM_TENSOR_ENC_ATTN_Q,
    LLM_TENSOR_ENC_ATTN_K,
    LLM_TENSOR_ENC_ATTN_V,
    LLM_TENSOR_ENC_ATTN_OUT,
    LLM_TENSOR_ENC_ATTN_REL_B,
    LLM_TENSOR_ENC_FFN_NORM,
    LLM_TENSOR_ENC_FFN_GATE,
    LLM_TENSOR_ENC_FFN_DOWN,
    LLM_TENSOR_ENC_FFN_UP,
    LLM_TENSOR_ENC_OUTPUT_NORM,
    LLM_TENSOR_CLS,
    LLM_TENSOR_CLS_OUT,
    LLM_TENSOR_CONV1D,
    LLM_TENSOR_CONVNEXT_DW,
    LLM_TENSOR_CONVNEXT_NORM,
    LLM_TENSOR_CONVNEXT_PW1,
    LLM_TENSOR_CONVNEXT_PW2,
    LLM_TENSOR_CONVNEXT_GAMMA,
    LLM_TENSOR_POS_NET_CONV1,
    LLM_TENSOR_POS_NET_CONV2,
    LLM_TENSOR_POS_NET_NORM,
    LLM_TENSOR_POS_NET_NORM1,
    LLM_TENSOR_POS_NET_NORM2,
    LLM_TENSOR_POS_NET_ATTN_NORM,
    LLM_TENSOR_POS_NET_ATTN_Q,
    LLM_TENSOR_POS_NET_ATTN_K,
    LLM_TENSOR_POS_NET_ATTN_V,
    LLM_TENSOR_POS_NET_ATTN_OUT,
    LLM_TENSOR_SHORTCONV_CONV,
    LLM_TENSOR_SHORTCONV_INPROJ,
    LLM_TENSOR_SHORTCONV_OUTPROJ,
    LLM_TENSOR_VISEXP_ATTN_QKV,
    LLM_TENSOR_VISEXP_ATTN_OUT,
    LLM_TENSOR_VISEXP_FFN_GATE,
    LLM_TENSOR_VISEXP_FFN_DOWN,
    LLM_TENSOR_VISEXP_FFN_UP,
    LLM_TENSOR_NEXTN_EH_PROJ,
    LLM_TENSOR_NEXTN_EMBED_TOKENS,
    LLM_TENSOR_NEXTN_ENORM,
    LLM_TENSOR_NEXTN_HNORM,
    LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD,
    LLM_TENSOR_NEXTN_SHARED_HEAD_NORM,
    // qwen4exp MTP head: its own head mixer (stands in for the output norm)
    LLM_TENSOR_NEXTN_HC_HEAD_NORM,
    LLM_TENSOR_NEXTN_HC_HEAD_DOWN,
    LLM_TENSOR_NEXTN_HC_HEAD_UP,

    // GLM-5.3 (glm-dsa) hyper-connections and DSA indexer
    LLM_TENSOR_HC_ATTN_FN,
    LLM_TENSOR_HC_ATTN_BASE,
    LLM_TENSOR_HC_ATTN_SCALE,
    LLM_TENSOR_HC_FFN_FN,
    LLM_TENSOR_HC_FFN_BASE,
    LLM_TENSOR_HC_FFN_SCALE,
    LLM_TENSOR_INDEXER_ATTN_Q_B,
    LLM_TENSOR_INDEXER_ATTN_K,
    LLM_TENSOR_INDEXER_K_NORM,
    LLM_TENSOR_INDEXER_PROJ,
    LLM_TENSOR_INDEXER_KPOOL_APE,
    LLM_TENSOR_INDEXER_KPOOL_GATE,

    // DeepSeek V4 Flash (deepseek4); q/kv-lora, hc_*, router, experts and norms reuse the generic enums above
    LLM_TENSOR_DSV4_ATTN_KV,
    LLM_TENSOR_DSV4_ATTN_KV_NORM,
    LLM_TENSOR_DSV4_ATTN_SINK,
    LLM_TENSOR_DSV4_ATTN_O_A,
    LLM_TENSOR_DSV4_ATTN_O_B,
    LLM_TENSOR_DSV4_FFN_GATE_TID2EID,
    LLM_TENSOR_DSV4_COMP_WKV,
    LLM_TENSOR_DSV4_COMP_WGATE,
    LLM_TENSOR_DSV4_COMP_APE,
    LLM_TENSOR_DSV4_COMP_NORM,
    LLM_TENSOR_DSV4_IDX_WQ_B,
    LLM_TENSOR_DSV4_IDX_WEIGHTS_PROJ,
    LLM_TENSOR_DSV4_IDX_WKV,
    LLM_TENSOR_DSV4_IDX_WGATE,
    LLM_TENSOR_DSV4_IDX_APE,
    LLM_TENSOR_DSV4_IDX_NORM,
    LLM_TENSOR_DSV4_HC_HEAD_FN,
    LLM_TENSOR_DSV4_HC_HEAD_BASE,
    LLM_TENSOR_DSV4_HC_HEAD_SCALE,
    // DSpark / mtp stage blocks (blk.<n_layer + k>); provisional until the DSpark milestone
    LLM_TENSOR_DSV4_DSPARK_MAIN_PROJ,
    LLM_TENSOR_DSV4_DSPARK_MAIN_NORM,
    LLM_TENSOR_DSV4_DSPARK_NORM,
    LLM_TENSOR_DSV4_DSPARK_HC_HEAD_FN,
    LLM_TENSOR_DSV4_DSPARK_HC_HEAD_BASE,
    LLM_TENSOR_DSV4_DSPARK_HC_HEAD_SCALE,
    LLM_TENSOR_DSV4_DSPARK_MARKOV_W1,
    LLM_TENSOR_DSV4_DSPARK_MARKOV_W2,
    LLM_TENSOR_DSV4_DSPARK_CONF_PROJ,

    // Qwen3.8-Flash-Next (qwen4exp): gated residual, QSA indexer, n-gram (PLE) layer
    LLM_TENSOR_Q4X_HC_HEAD_NORM,
    LLM_TENSOR_Q4X_HC_HEAD_DOWN,
    LLM_TENSOR_Q4X_HC_HEAD_UP,
    LLM_TENSOR_Q4X_HC_ATTN_NORM,
    LLM_TENSOR_Q4X_HC_ATTN_DOWN,
    LLM_TENSOR_Q4X_HC_ATTN_UP,
    LLM_TENSOR_Q4X_HC_ATTN_INJECT,
    LLM_TENSOR_Q4X_HC_FFN_NORM,
    LLM_TENSOR_Q4X_HC_FFN_DOWN,
    LLM_TENSOR_Q4X_HC_FFN_UP,
    LLM_TENSOR_Q4X_HC_FFN_INJECT,
    LLM_TENSOR_Q4X_ATTN_QKV_GATE,      // unsloth's fused layout: file-only, viewed as the separate tensors
    LLM_TENSOR_Q4X_SSM_BETA_ALPHA,
    LLM_TENSOR_Q4X_HC_ATTN_DOWN_INJECT,
    LLM_TENSOR_Q4X_HC_FFN_DOWN_INJECT,
    LLM_TENSOR_Q4X_IDX_Q_PROJ,
    LLM_TENSOR_Q4X_IDX_K_PROJ,
    LLM_TENSOR_Q4X_IDX_Q_NORM,
    LLM_TENSOR_Q4X_PLE_KEY,
    LLM_TENSOR_Q4X_PLE_VALUE,
    LLM_TENSOR_Q4X_PLE_NORM_KEY,
    LLM_TENSOR_Q4X_PLE_NORM_QUERY,
    LLM_TENSOR_Q4X_PLE_NORM_CONV,
    LLM_TENSOR_Q4X_PLE_CONV1D,

    // Inkling-2-Loop (ThinkingMachines Inkling-2-Mini)
    LLM_TENSOR_INKLING_FINAL_RES_Q,
    LLM_TENSOR_INKLING_LOOP_MSG_Q,
    LLM_TENSOR_INKLING_ATTN_RES_Q,
    LLM_TENSOR_INKLING_MLP_RES_Q,
    LLM_TENSOR_INKLING_ATTN_Q_IN_NORM,
    LLM_TENSOR_INKLING_ATTN_K_IN_NORM,
    LLM_TENSOR_INKLING_ATTN_V_IN_NORM,
    LLM_TENSOR_INKLING_ATTN_Q_SCALE,
    LLM_TENSOR_INKLING_ATTN_K_SCONV,
    LLM_TENSOR_INKLING_ATTN_V_SCONV,
    LLM_TENSOR_INKLING_ATTN_K_DSCONV,
    LLM_TENSOR_INKLING_ATTN_K_DSCONV_PROJ,
    LLM_TENSOR_INKLING_ATTN_V_DSCONV,
    LLM_TENSOR_INKLING_ATTN_V_DSCONV_PROJ,
    LLM_TENSOR_INKLING_ATTN_SINK_PROJ,
    LLM_TENSOR_INKLING_ATTN_REL_LINEAR,
    LLM_TENSOR_INKLING_ATTN_REL_SCALE,
    LLM_TENSOR_INKLING_ATTN_REL_PROJ,
    LLM_TENSOR_INKLING_POST_ATTN_SCONV,
    LLM_TENSOR_INKLING_POST_MLP_SCONV,
    LLM_TENSOR_INKLING_LOOP_Q_DOWN,
    LLM_TENSOR_INKLING_LOOP_Q_FG,
    LLM_TENSOR_INKLING_LOOP_Q_MG,
    LLM_TENSOR_INKLING_LOOP_K_DOWN,
    LLM_TENSOR_INKLING_LOOP_K_FG,
    LLM_TENSOR_INKLING_LOOP_K_MG,
    LLM_TENSOR_INKLING_LOOP_V_DOWN,
    LLM_TENSOR_INKLING_LOOP_V_FG,
    LLM_TENSOR_INKLING_LOOP_V_MG,
    LLM_TENSOR_INKLING_LOOP_MLP_DOWN,
    LLM_TENSOR_INKLING_LOOP_MLP_FG,
    LLM_TENSOR_INKLING_LOOP_MLP_MG,
    LLM_TENSOR_LOOP_CLDC_S,
    LLM_TENSOR_LOOP_CLDC_B,
    LLM_TENSOR_LOOP_LORA_A,
    LLM_TENSOR_LOOP_LORA_B,

    // EAGLE3 speculative decoding head
    LLM_TENSOR_EAGLE3_FC,
    LLM_TENSOR_EAGLE3_ATTN_NORM,
    LLM_TENSOR_EAGLE3_ATTN_Q,
    LLM_TENSOR_EAGLE3_ATTN_K,
    LLM_TENSOR_EAGLE3_ATTN_V,
    LLM_TENSOR_EAGLE3_ATTN_OUTPUT,
    LLM_TENSOR_EAGLE3_FFN_NORM,
    LLM_TENSOR_EAGLE3_FFN_GATE,
    LLM_TENSOR_EAGLE3_FFN_UP,
    LLM_TENSOR_EAGLE3_FFN_DOWN,
    LLM_TENSOR_EAGLE3_LM_HEAD,
    LLM_TENSOR_EAGLE3_D2T,

    // Diffusion model tensors (image/video generation)
    // VAE encoder tensors
    LLM_TENSOR_DIFFUSION_VAE_ENC_CONV_IN,
    LLM_TENSOR_DIFFUSION_VAE_ENC_CONV_OUT,
    LLM_TENSOR_DIFFUSION_VAE_ENC_NORM_OUT,
    LLM_TENSOR_DIFFUSION_VAE_ENC_DOWN_BLOCK,      // blk.%d
    LLM_TENSOR_DIFFUSION_VAE_ENC_DOWN_RESNET,     // blk.%d.resnet.%d
    LLM_TENSOR_DIFFUSION_VAE_ENC_DOWN_SAMPLE,     // blk.%d.downsample
    LLM_TENSOR_DIFFUSION_VAE_ENC_MID_BLOCK,
    LLM_TENSOR_DIFFUSION_VAE_ENC_MID_ATTN,
    LLM_TENSOR_DIFFUSION_VAE_QUANT_CONV,

    // VAE decoder tensors
    LLM_TENSOR_DIFFUSION_VAE_DEC_CONV_IN,
    LLM_TENSOR_DIFFUSION_VAE_DEC_CONV_OUT,
    LLM_TENSOR_DIFFUSION_VAE_DEC_NORM_OUT,
    LLM_TENSOR_DIFFUSION_VAE_DEC_UP_BLOCK,        // blk.%d
    LLM_TENSOR_DIFFUSION_VAE_DEC_UP_RESNET,       // blk.%d.resnet.%d
    LLM_TENSOR_DIFFUSION_VAE_DEC_UP_SAMPLE,       // blk.%d.upsample
    LLM_TENSOR_DIFFUSION_VAE_DEC_MID_BLOCK,
    LLM_TENSOR_DIFFUSION_VAE_DEC_MID_ATTN,
    LLM_TENSOR_DIFFUSION_VAE_POST_QUANT_CONV,

    // U-Net tensors (SD1.5, SDXL)
    LLM_TENSOR_DIFFUSION_UNET_TIME_EMBED,
    LLM_TENSOR_DIFFUSION_UNET_LABEL_EMBED,        // for class-conditional models
    LLM_TENSOR_DIFFUSION_UNET_CONV_IN,
    LLM_TENSOR_DIFFUSION_UNET_CONV_OUT,
    LLM_TENSOR_DIFFUSION_UNET_DOWN_BLOCK,         // blk.%d
    LLM_TENSOR_DIFFUSION_UNET_DOWN_RESNET,        // blk.%d.resnet.%d
    LLM_TENSOR_DIFFUSION_UNET_DOWN_ATTN,          // blk.%d.attn.%d
    LLM_TENSOR_DIFFUSION_UNET_DOWN_SAMPLE,        // blk.%d.downsample
    LLM_TENSOR_DIFFUSION_UNET_MID_BLOCK,
    LLM_TENSOR_DIFFUSION_UNET_MID_RESNET,
    LLM_TENSOR_DIFFUSION_UNET_MID_ATTN,
    LLM_TENSOR_DIFFUSION_UNET_UP_BLOCK,           // blk.%d
    LLM_TENSOR_DIFFUSION_UNET_UP_RESNET,          // blk.%d.resnet.%d
    LLM_TENSOR_DIFFUSION_UNET_UP_ATTN,            // blk.%d.attn.%d
    LLM_TENSOR_DIFFUSION_UNET_UP_SAMPLE,          // blk.%d.upsample

    // DiT/MMDiT tensors (FLUX, SD3)
    LLM_TENSOR_DIFFUSION_DIT_PATCH_EMBED,
    LLM_TENSOR_DIFFUSION_DIT_POS_EMBED,
    LLM_TENSOR_DIFFUSION_DIT_TIME_EMBED,
    LLM_TENSOR_DIFFUSION_DIT_VEC_EMBED,           // for pooled text embeddings
    LLM_TENSOR_DIFFUSION_DIT_GUIDANCE_EMBED,      // for guidance scale embedding (FLUX)
    LLM_TENSOR_DIFFUSION_DIT_CONTEXT_EMBED,       // for text context embedding
    LLM_TENSOR_DIFFUSION_DIT_BLOCK,               // blk.%d
    LLM_TENSOR_DIFFUSION_DIT_BLOCK_NORM1,         // blk.%d.norm1
    LLM_TENSOR_DIFFUSION_DIT_BLOCK_NORM2,         // blk.%d.norm2
    LLM_TENSOR_DIFFUSION_DIT_BLOCK_ATTN_QKV,      // blk.%d.attn.qkv
    LLM_TENSOR_DIFFUSION_DIT_BLOCK_ATTN_PROJ,     // blk.%d.attn.proj
    LLM_TENSOR_DIFFUSION_DIT_BLOCK_MLP,           // blk.%d.mlp
    LLM_TENSOR_DIFFUSION_DIT_BLOCK_ADALN,         // blk.%d.adaln (adaLN-Zero modulation)
    LLM_TENSOR_DIFFUSION_DIT_JOINT_BLOCK,         // joint_blk.%d (MMDiT SD3)
    LLM_TENSOR_DIFFUSION_DIT_SINGLE_BLOCK,        // single_blk.%d (FLUX single stream)
    LLM_TENSOR_DIFFUSION_DIT_FINAL_NORM,
    LLM_TENSOR_DIFFUSION_DIT_FINAL_LINEAR,

    // Text encoder tensors (CLIP, T5)
    LLM_TENSOR_DIFFUSION_TEXT_ENC_TOKEN_EMBD,
    LLM_TENSOR_DIFFUSION_TEXT_ENC_POS_EMBD,
    LLM_TENSOR_DIFFUSION_TEXT_ENC_BLOCK,          // blk.%d
    LLM_TENSOR_DIFFUSION_TEXT_ENC_BLOCK_NORM1,
    LLM_TENSOR_DIFFUSION_TEXT_ENC_BLOCK_NORM2,
    LLM_TENSOR_DIFFUSION_TEXT_ENC_BLOCK_ATTN_Q,
    LLM_TENSOR_DIFFUSION_TEXT_ENC_BLOCK_ATTN_K,
    LLM_TENSOR_DIFFUSION_TEXT_ENC_BLOCK_ATTN_V,
    LLM_TENSOR_DIFFUSION_TEXT_ENC_BLOCK_ATTN_PROJ,
    LLM_TENSOR_DIFFUSION_TEXT_ENC_BLOCK_MLP,
    LLM_TENSOR_DIFFUSION_TEXT_ENC_FINAL_NORM,
    LLM_TENSOR_DIFFUSION_TEXT_ENC_TEXT_PROJECTION,

    // Temporal/video tensors
    LLM_TENSOR_DIFFUSION_TEMPORAL_BLOCK,          // temporal_blk.%d
    LLM_TENSOR_DIFFUSION_TEMPORAL_ATTN,
    LLM_TENSOR_DIFFUSION_TEMPORAL_CONV,
    LLM_TENSOR_DIFFUSION_TEMPORAL_NORM,

    // ZAYA1.5 CCA + Residual Scaling + Cross-Layer EDA Router + Diffusion Draft Heads
    LLM_TENSOR_ZAYA_IN_SCALE,
    LLM_TENSOR_ZAYA_IN_BIAS,
    LLM_TENSOR_ZAYA_ATTN_CONV_DW,
    LLM_TENSOR_ZAYA_ATTN_CONV_GRP,
    LLM_TENSOR_ZAYA_ATTN_V_CUR,
    LLM_TENSOR_ZAYA_ATTN_V_DEL,
    LLM_TENSOR_ZAYA_ATTN_QK_TEMP,
    LLM_TENSOR_ZAYA_ATTN_RES_H_SCALE,
    LLM_TENSOR_ZAYA_ATTN_RES_H_BIAS,
    LLM_TENSOR_ZAYA_ATTN_RES_R_SCALE,
    LLM_TENSOR_ZAYA_ATTN_RES_R_BIAS,
    LLM_TENSOR_ZAYA_FFN_RES_H_SCALE,
    LLM_TENSOR_ZAYA_FFN_RES_H_BIAS,
    LLM_TENSOR_ZAYA_FFN_RES_R_SCALE,
    LLM_TENSOR_ZAYA_FFN_RES_R_BIAS,
    LLM_TENSOR_ZAYA_GATE_DOWN,
    LLM_TENSOR_ZAYA_GATE_EDA_SCALE,
    LLM_TENSOR_ZAYA_GATE_MLP_NORM,
    LLM_TENSOR_ZAYA_GATE_MLP_FC1,
    LLM_TENSOR_ZAYA_GATE_MLP_FC2,
    LLM_TENSOR_ZAYA_GATE_MLP_OUT,
    LLM_TENSOR_ZAYA_GATE_BAL_BIAS,
    LLM_TENSOR_ZAYA_DIFF_OUTPUT,
    LLM_TENSOR_ZAYA_DIFF_MARKOV_W1,
    LLM_TENSOR_ZAYA_DIFF_MARKOV_W2,
};

enum llm_tensor_layer {
    LLM_TENSOR_LAYER_INPUT,
    LLM_TENSOR_LAYER_REPEATING,
    LLM_TENSOR_LAYER_OUTPUT,
};

struct LLM_KV {
    LLM_KV(llm_arch arch, const char * suffix = nullptr);

    llm_arch arch;
    const char * suffix;

    std::string operator()(llm_kv kv) const;
};

// helper to handle gguf constants
// usage:
//
//   const auto tn = LLM_TN(LLM_ARCH_LLAMA);
//
//   std::string name = tn(LLM_TENSOR_OUTPUT);                     -> "output"
//   std::string name = tn(LLM_TENSOR_TOKEN_EMBD, "bias");         -> "token_embd.bias"
//   std::string name = tn(LLM_TENSOR_ATTN_NORM, "weight", 3);     -> "blk.3.attn_norm.weight"
//
struct LLM_TN_IMPL {
    const llm_arch arch;
    const llm_tensor tensor;
    const char * const suffix;
    const int bid;
    const int xid;

    const std::set<llm_tensor> model_tensors;

    LLM_TN_IMPL(llm_arch arch, llm_tensor tensor, const char * suffix, int bid, int xid);

    std::string str() const;

    operator std::string() const {
        return str();
    }

    friend bool operator==(const std::string & str, const LLM_TN_IMPL & tn) {
        return str == tn.str();
    }

    friend bool operator!=(const std::string & str, const LLM_TN_IMPL & tn) {
        return str != tn.str();
    }
};

struct LLM_TN {
    LLM_TN(llm_arch arch) : arch(arch) {}

    llm_arch arch;

    LLM_TN_IMPL operator()(llm_tensor tensor, const char * suffix, int bid = -1, int xid = -1) const {
        return LLM_TN_IMPL(arch, tensor, suffix, bid, xid);
    }

    LLM_TN_IMPL operator()(llm_tensor tensor, int bid = -1, int xid = -1) const {
        return LLM_TN_IMPL(arch, tensor, nullptr, bid, xid);
    }
};


struct llm_tensor_info {
    llm_tensor_layer layer;
    ggml_op op;
};

const char * llm_arch_name(llm_arch arch);

llm_arch llm_arch_from_string(const std::string & name);

const llm_tensor_info & llm_tensor_info_for(llm_tensor tensor);

bool llm_arch_is_recurrent(const llm_arch & arch);
bool llm_arch_is_hybrid   (const llm_arch & arch);
// architectures whose graph needs chunk-size-invariant matmuls (ggml_mul_mat_set_exact on every MUL_MAT / MUL_MAT_ID): the result of a token must not depend on
// how many tokens share its ubatch because the recurrent state it feeds is carried across ubatches (qwen4exp multi-slot, see the diag report). Everything else
// keeps the default (faster) Vulkan matmul precision.
bool llm_arch_needs_exact_matmul(const llm_arch & arch);
bool llm_arch_is_diffusion(const llm_arch & arch);

//
// glm-dsa (GLM-5.3-Flash): hparams that do not fit the generic loader
//

enum llm_glm_dsa_layer_type {
    GLM_DSA_LAYER_KDA,
    GLM_DSA_LAYER_DSA,
};

// every field except n_embd_head_qk_rope is REQUIRED in the GGUF: a missing key is an error naming
// the key, never a silent fallback to the released-model number (a reduced fixture must not load as 288 experts).
struct llm_glm_dsa_hparams {
    uint32_t n_layer = 0;
    uint32_t n_embd  = 0;
    uint32_t n_head  = 0;

    uint32_t n_embd_head_kda = 0;
    uint32_t index_topk      = 0;

    uint32_t hc_mult           = 0;
    uint32_t hc_sinkhorn_iters = 0;
    float    hc_eps            = 0.0f;

    uint32_t indexer_n_head    = 0;
    uint32_t indexer_head_dim  = 0;
    uint32_t indexer_pool_size = 0;

    uint32_t n_expert             = 0;
    uint32_t n_expert_used        = 0;
    uint32_t n_expert_shared      = 0;
    float    expert_weights_scale = 0.0f;
    uint32_t n_layer_dense_lead   = 0; // first MoE layer; NOT used to place DSA layers

    uint32_t n_lora_kv = 0;
    uint32_t n_lora_q  = 0;
    // MLA head dims. qk_nope is attention.key_length (NOT nope+rope as in deepseek2: qk_rope is 0, NoPE text attention)
    uint32_t n_embd_head_qk_nope = 0;
    uint32_t n_embd_head_qk_rope = 0; // optional (rope.dimension_count), 0 when absent
    uint32_t n_embd_head_v       = 0;

    // MTP / NextN layers at the end of block_count (optional key, 0 when absent); always DSA blocks
    uint32_t n_nextn = 0;

    // GGUF layer_types (when present) is authoritative; otherwise DSA where idx % 4 == 3
    std::vector<llm_glm_dsa_layer_type> layer_types; // size n_layer
};

// maps a layer-type label to a type; accepts the released config label "deepseek_sparse_attention" as DSA
bool llm_glm_dsa_layer_type_from_label(const std::string & label, llm_glm_dsa_layer_type & type);

// reads the glm-dsa keys from GGUF metadata; on failure returns false and sets err (names the key)
bool llm_glm_dsa_hparams_from_gguf(const gguf_context * ctx, llm_glm_dsa_hparams & hp, std::string & err);

// error text for graph build of this arch until the graph builders land
const char * llm_glm_dsa_graph_error();

// Cap on the UNCACHED DSA prefill window (build_glm_model_graph / build_glm_dsa_layer without a cache: n_tokens per forward); exceeding
// it throws std::runtime_error in the graph builder. The context always builds the cached form (limits below). Arithmetic in models/glm-dsa.cpp.
static constexpr int64_t GLM_DSA_MAX_PREFILL_TOKENS = 4096;

// Cached glm-dsa (Task 5c): n_ctx cap and the per-ubatch score window. One DSA layer materialises attention scores [n_kv, n_ubatch, 64]
// (+ a softmax copy) and indexer scores, so the transient graph memory is ~ n_ubatch * n_ctx * (64 * 4 B * 2 + ...) = the 9-14 GB the
// 4096-token uncached prefill needed, when n_ubatch * n_ctx = 4096 * 4096. The context clamps n_ubatch so the product stays within
// GLM_DSA_MAX_WINDOW_ELEMS (n_ctx 32768 -> n_ubatch 512, the server default). n_ctx itself is capped at GLM_DSA_MAX_CTX: the DSA cache
// is 33.8 KB per token (1.1 GB at 32768, F32) and the absorbed-MLA path that would make longer contexts cheap is not implemented.
static constexpr uint32_t GLM_DSA_MAX_CTX          = 32768;
static constexpr uint64_t GLM_DSA_MAX_WINDOW_ELEMS = 4096ull * 4096ull;

// Runtime limits: the constants above are the defaults; LLAMA_GLM_DSA_MAX_CTX / LLAMA_GLM_DSA_WINDOW_ELEMS override them
// (long-context serving: decode and prefill use the gather path, whose transients do not scale with n_ctx * n_ubatch like the dense path).
#include <cstdlib>
static inline uint32_t glm_dsa_max_ctx() {
    static const uint32_t v = [] { const char * e = getenv("LLAMA_GLM_DSA_MAX_CTX"); return e && atoll(e) > 0 ? (uint32_t) atoll(e) : GLM_DSA_MAX_CTX; }();
    return v;
}
static inline uint64_t glm_dsa_max_window_elems() {
    static const uint64_t v = [] { const char * e = getenv("LLAMA_GLM_DSA_WINDOW_ELEMS"); return e && atoll(e) > 0 ? (uint64_t) atoll(e) : GLM_DSA_MAX_WINDOW_ELEMS; }();
    return v;
}

// Largest single graph tensor the attention may materialise (the F32 scores [n_kv, n_head, n_ubatch] of the dense path). On Vulkan a tensor
// above maxStorageBufferRange (4 GiB - 1 on RADV) makes supports_op() say no, so the scheduler silently runs the op on the CPU backend
// behind a multi-GB Vulkan_Host compute buffer (measured: -c 131072 -ub 512 at 22 heads = 5.9 GB scores, a 15.9 GB host buffer).
// 0 = no limit. The context sets the default (4 GiB - 1 when a Vulkan device is in use) via glm_dsa_set_max_tensor_bytes;
// LLAMA_GLM_DSA_MAX_TENSOR_BYTES overrides it (0 disables).
uint64_t glm_dsa_max_tensor_bytes();
void     glm_dsa_set_max_tensor_bytes(uint64_t bytes);

// graph_max_nodes for glm-dsa (n_tokens = the ubatch size, <= 4096; cached graphs measured in test-glm-dsa-model-graph: +~1.4k nodes over the
// uncached ones at T = 512): nodes AND tensors of the full 45-layer graph must fit (llm_graph_result sizes its metadata by it).
// Not a function of the layer count alone: the KDA chunk loop is unrolled per 64-token chunk, so it grows with n_tokens.
// Measured (tests/test-glm-dsa-model-graph.cpp, released layer structure): ~27k nodes at T = 1, +~1.45k per extra 64-token chunk,
// 120.5k nodes / 121.4k tensors at T = 4096. The budget keeps >= 10% headroom over the larger of the two at every T.
static constexpr uint32_t glm_dsa_graph_max_nodes(uint32_t n_tokens) {
    return 36000u + 26u * n_tokens;
}
