#include <algorithm>
#include "llama-model-saver.h"

#include "gguf.h"

#include "llama.h"
#include "llama-hparams.h"
#include "llama-model.h"
#include "llama-vocab.h"

#include <string>

llama_model_saver::llama_model_saver(const struct llama_model & model) : model(model), llm_kv(model.arch) {
    gguf_ctx = gguf_init_empty();
}

llama_model_saver::~llama_model_saver() {
    if (shadow_ctx) { ggml_free(shadow_ctx); }
    gguf_free(gguf_ctx);
}

void llama_model_saver::add_kv(const enum llm_kv key, const uint32_t value) {
    gguf_set_val_u32(gguf_ctx, llm_kv(key).c_str(), value);
}

void llama_model_saver::add_kv(const enum llm_kv key, const int32_t value) {
    gguf_set_val_i32(gguf_ctx, llm_kv(key).c_str(), value);
}

void llama_model_saver::add_kv(const enum llm_kv key, const float value) {
    gguf_set_val_f32(gguf_ctx, llm_kv(key).c_str(), value);
}

void llama_model_saver::add_kv(const enum llm_kv key, const bool value) {
    gguf_set_val_bool(gguf_ctx, llm_kv(key).c_str(), value);
}

void llama_model_saver::add_kv(const enum llm_kv key, const char * value) {
    gguf_set_val_str(gguf_ctx, llm_kv(key).c_str(), value);
}

[[noreturn]]
void llama_model_saver::add_kv(const enum llm_kv key, const char value) {
    GGML_UNUSED(key);
    GGML_UNUSED(value);
    GGML_ABORT("fatal error"); // this should never be called, only needed to make the template below compile
}

template <typename Container>
void llama_model_saver::add_kv(const enum llm_kv key, const Container & value, const bool per_layer) {
    const size_t n_values = per_layer ? size_t(model.hparams.n_layer) : value.size();
    GGML_ASSERT(n_values <= value.size());

    if (n_values == 0) {
        return;
    }

    if (per_layer) {
        bool all_values_the_same = true;
        for (size_t i = 1; i < n_values; ++i) {
            if (value[i] != value[0]) {
                all_values_the_same = false;
                break;
            }
        }
        if (all_values_the_same) {
            add_kv(key, value[0]);
            return;
        }
    }

    if (std::is_same<typename Container::value_type, uint8_t>::value) {
        gguf_set_arr_data(gguf_ctx, llm_kv(key).c_str(), GGUF_TYPE_UINT8, value.data(), n_values);
    } else if (std::is_same<typename Container::value_type, int8_t>::value) {
        gguf_set_arr_data(gguf_ctx, llm_kv(key).c_str(), GGUF_TYPE_INT8, value.data(), n_values);
    } else if (std::is_same<typename Container::value_type, uint32_t>::value) {
        gguf_set_arr_data(gguf_ctx, llm_kv(key).c_str(), GGUF_TYPE_UINT32, value.data(), n_values);
    } else if (std::is_same<typename Container::value_type, int32_t>::value) {
        gguf_set_arr_data(gguf_ctx, llm_kv(key).c_str(), GGUF_TYPE_INT32, value.data(), n_values);
    } else if (std::is_same<typename Container::value_type, float>::value) {
        gguf_set_arr_data(gguf_ctx, llm_kv(key).c_str(), GGUF_TYPE_FLOAT32, value.data(), n_values);
    } else if (std::is_same<Container, std::string>::value) {
        gguf_set_val_str(gguf_ctx, llm_kv(key).c_str(), reinterpret_cast<const char *>(value.data()));
    } else {
        GGML_ABORT("fatal error");
    }
}

void llama_model_saver::add_kv(const enum llm_kv key, const std::vector<std::string> & value) {
    std::vector<const char *> tmp(value.size());
    for (size_t i = 0; i < value.size(); ++i) {
        tmp[i] = value[i].c_str();
    }
    gguf_set_arr_str(gguf_ctx, llm_kv(key).c_str(), tmp.data(), tmp.size());
}

void llama_model_saver::add_tensor(const struct ggml_tensor * tensor) {
    if (!tensor) {
        return;
    }
    if (gguf_find_tensor(gguf_ctx, tensor->name) >= 0) {
        GGML_ASSERT(std::string(tensor->name) == "rope_freqs.weight"); // FIXME
        return;
    }
    gguf_add_tensor(gguf_ctx, tensor);
    added.push_back(tensor);
}

void llama_model_saver::add_kv_from_model() {
    const llama_hparams & hparams = model.hparams;
    const llama_vocab   & vocab   = model.vocab;

    const int32_t n_vocab = vocab.n_tokens();
    std::vector<std::string> tokens(n_vocab);
    std::vector<float>       scores(n_vocab);
    std::vector<int32_t>     token_types(n_vocab);

    for (int32_t id = 0; id < n_vocab; ++id) {
        const llama_vocab::token_data & token_data = vocab.get_token_data(id);

        tokens[id] = token_data.text;
        scores[id] = token_data.score;

        switch(token_data.attr) {
            case LLAMA_TOKEN_ATTR_UNKNOWN:      token_types[id] = LLAMA_TOKEN_TYPE_UNKNOWN;      break;
            case LLAMA_TOKEN_ATTR_UNUSED:       token_types[id] = LLAMA_TOKEN_TYPE_UNUSED;       break;
            case LLAMA_TOKEN_ATTR_NORMAL:       token_types[id] = LLAMA_TOKEN_TYPE_NORMAL;       break;
            case LLAMA_TOKEN_ATTR_CONTROL:      token_types[id] = LLAMA_TOKEN_TYPE_CONTROL;      break;
            case LLAMA_TOKEN_ATTR_USER_DEFINED: token_types[id] = LLAMA_TOKEN_TYPE_USER_DEFINED; break;
            case LLAMA_TOKEN_ATTR_BYTE:         token_types[id] = LLAMA_TOKEN_TYPE_BYTE;         break;
            case LLAMA_TOKEN_ATTR_UNDEFINED:
            default:                            token_types[id] = LLAMA_TOKEN_TYPE_UNDEFINED;    break;
        }
    }

    // add_kv(LLM_KV_GENERAL_TYPE,                      ???);
    add_kv(LLM_KV_GENERAL_ARCHITECTURE,              model.arch_name());
    // add_kv(LLM_KV_GENERAL_QUANTIZATION_VERSION,      ???);
    // add_kv(LLM_KV_GENERAL_ALIGNMENT,                 ???);
    add_kv(LLM_KV_GENERAL_NAME,                      model.name);
    // add_kv(LLM_KV_GENERAL_AUTHOR,                    ???);
    // add_kv(LLM_KV_GENERAL_VERSION,                   ???);
    // add_kv(LLM_KV_GENERAL_URL,                       ???);
    // add_kv(LLM_KV_GENERAL_DESCRIPTION,               ???);
    // add_kv(LLM_KV_GENERAL_LICENSE,                   ???);
    // add_kv(LLM_KV_GENERAL_SOURCE_URL,                ???);
    // add_kv(LLM_KV_GENERAL_SOURCE_HF_REPO,            ???);

    add_kv(LLM_KV_VOCAB_SIZE,                        vocab.n_tokens());
    add_kv(LLM_KV_CONTEXT_LENGTH,                    hparams.n_ctx_train);
    add_kv(LLM_KV_EMBEDDING_LENGTH,                  hparams.n_embd);
    if (hparams.n_embd_out_impl > 0) {
        add_kv(LLM_KV_EMBEDDING_LENGTH_OUT,          hparams.n_embd_out_impl);
    }
    add_kv(LLM_KV_BLOCK_COUNT,                       hparams.n_layer);
    add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT,         hparams.n_layer_dense_lead);
    add_kv(LLM_KV_FEED_FORWARD_LENGTH,               hparams.n_ff_arr, true);
    add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        hparams.n_ff_exp);
    add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp);
    add_kv(LLM_KV_USE_PARALLEL_RESIDUAL,             hparams.use_par_res);
    // add_kv(LLM_KV_TENSOR_DATA_LAYOUT,                ???);
    add_kv(LLM_KV_EXPERT_COUNT,                      hparams.n_expert);
    add_kv(LLM_KV_EXPERT_USED_COUNT,                 hparams.n_expert_used);
    add_kv(LLM_KV_EXPERT_SHARED_COUNT,               hparams.n_expert_shared);
    add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,              hparams.expert_weights_scale);
    add_kv(LLM_KV_POOLING_TYPE,                      uint32_t(hparams.pooling_type));
    add_kv(LLM_KV_LOGIT_SCALE,                       hparams.f_logit_scale);
    add_kv(LLM_KV_DECODER_START_TOKEN_ID,            hparams.dec_start_token_id);
    add_kv(LLM_KV_ATTN_LOGIT_SOFTCAPPING,            hparams.f_attn_logit_softcapping);
    add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,           hparams.f_final_logit_softcapping);
    add_kv(LLM_KV_SWIN_NORM,                         hparams.swin_norm);
    add_kv(LLM_KV_RESCALE_EVERY_N_LAYERS,            hparams.rescale_every_n_layers);
    add_kv(LLM_KV_TIME_MIX_EXTRA_DIM,                hparams.time_mix_extra_dim);
    add_kv(LLM_KV_TIME_DECAY_EXTRA_DIM,              hparams.time_decay_extra_dim);
    add_kv(LLM_KV_RESIDUAL_SCALE,                    hparams.f_residual_scale);
    add_kv(LLM_KV_EMBEDDING_SCALE,                   hparams.f_embedding_scale);

    add_kv(LLM_KV_ATTENTION_HEAD_COUNT,              hparams.n_head_arr, true);
    add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,           hparams.n_head_kv_arr, true);
    add_kv(LLM_KV_ATTENTION_MAX_ALIBI_BIAS,          hparams.f_max_alibi_bias);
    add_kv(LLM_KV_ATTENTION_CLAMP_KQV,               hparams.f_clamp_kqv);
    add_kv(LLM_KV_ATTENTION_KEY_LENGTH,              hparams.n_embd_head_k);
    add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,            hparams.n_embd_head_v);
    add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,           hparams.f_norm_eps);
    add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);
    add_kv(LLM_KV_ATTENTION_CAUSAL,                  hparams.causal_attn);
    add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,             hparams.n_lora_q);
    add_kv(LLM_KV_ATTENTION_KV_LORA_RANK,            hparams.n_lora_kv);
    add_kv(LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT,  hparams.n_rel_attn_bkts);
    add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,          hparams.n_swa);
    add_kv(LLM_KV_ATTENTION_SCALE,                   hparams.f_attention_scale);

    const float rope_scaling_factor = hparams.rope_freq_scale_train == 1.0f ? 0.0f : 1.0f/hparams.rope_freq_scale_train;

    add_kv(LLM_KV_ROPE_DIMENSION_COUNT,              hparams.n_rot);
    add_kv(LLM_KV_ROPE_FREQ_BASE,                    hparams.rope_freq_base_train);
    // add_kv(LLM_KV_ROPE_SCALE_LINEAR,                 rope_scaling_factor); // old name
    add_kv(LLM_KV_ROPE_SCALING_TYPE,                 llama_rope_scaling_type_name(hparams.rope_scaling_type_train));
    add_kv(LLM_KV_ROPE_SCALING_FACTOR,               rope_scaling_factor);
    add_kv(LLM_KV_ROPE_SCALING_ATTN_FACTOR,          hparams.rope_attn_factor);
    add_kv(LLM_KV_ROPE_SCALING_ORIG_CTX_LEN,         hparams.n_ctx_orig_yarn);
    add_kv(LLM_KV_ROPE_SCALING_FINETUNED,            hparams.rope_finetuned);
    add_kv(LLM_KV_ROPE_SCALING_YARN_LOG_MUL,         hparams.rope_yarn_log_mul);
    if (hparams.rope_sections[0] > 0 || hparams.rope_sections[1] > 0 || hparams.rope_sections[2] > 0 || hparams.rope_sections[3] > 0) {   // multi-section rope (qwen4exp, qwen3vl): the loader REQUIRES the key, an export without it does not load
        int32_t sec[4];
        for (int i = 0; i < 4; ++i) { sec[i] = (int32_t) hparams.rope_sections[i]; }
        gguf_set_arr_data(gguf_ctx, llm_kv(LLM_KV_ROPE_DIMENSION_SECTIONS).c_str(), GGUF_TYPE_INT32, sec, 4);
    }

    if (model.arch == LLM_ARCH_QWEN4EXP) {   // the keys the qwen4exp loader REQUIRES and the generic list above does not hold: without them an export (after training, after a resharded resume) does not load
        add_kv(LLM_KV_SSM_GROUP_COUNT,         hparams.ssm_n_group);
        add_kv(LLM_KV_Q4X_HC_COUNT,            hparams.hc_mult);
        add_kv(LLM_KV_Q4X_HC_LOW_RANK,         hparams.q4x_hc_low_rank);
        add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
        add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_dim);
        add_kv(LLM_KV_Q4X_INDEXER_TOP_K,       hparams.q4x_idx_top_k);
        {
            std::vector<uint32_t> ratios(hparams.n_layer);   // always an array: the template would collapse equal values to a scalar the loader does read, but keep the converter's form
            for (uint32_t i = 0; i < hparams.n_layer; ++i) { ratios[i] = hparams.q4x_ratio[i]; }
            gguf_set_arr_data(gguf_ctx, llm_kv(LLM_KV_Q4X_COMPRESS_RATIOS).c_str(), GGUF_TYPE_UINT32, ratios.data(), ratios.size());
        }
        {
            uint32_t interval = 4;   // the first full-attention layer closes the first interval
            for (uint32_t i = 0; i < hparams.n_layer; ++i) { if (!hparams.recurrent_layer_arr[i]) { interval = i + 1; break; } }
            add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, interval);
        }
        if (hparams.q4x_ple_layer >= 0) {
            const uint32_t layer = (uint32_t) hparams.q4x_ple_layer;
            gguf_set_arr_data(gguf_ctx, llm_kv(LLM_KV_Q4X_PLE_LAYERS).c_str(), GGUF_TYPE_UINT32, &layer, 1);
            add_kv(LLM_KV_Q4X_PLE_NGRAM_SIZE,      hparams.q4x_ple_ngram);
            add_kv(LLM_KV_Q4X_PLE_HEADS_PER_NGRAM, hparams.q4x_ple_heads_per_ngram);
            add_kv(LLM_KV_Q4X_PLE_CONV_KERNEL,     hparams.q4x_ple_conv_kernel);
            add_kv(LLM_KV_Q4X_PLE_EOS_TOKEN_ID,    (uint32_t) hparams.q4x_ple_eos);
            add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER_INP, hparams.q4x_ple_head_dim);
            if (hparams.q4x_ple_image_token >= 0) { add_kv(LLM_KV_Q4X_PLE_IMAGE_TOKEN_ID, (uint32_t) hparams.q4x_ple_image_token); }
            if (hparams.q4x_ple_video_token >= 0) { add_kv(LLM_KV_Q4X_PLE_VIDEO_TOKEN_ID, (uint32_t) hparams.q4x_ple_video_token); }
            std::vector<uint64_t> mult(hparams.q4x_ple_ngram), offs(hparams.q4x_ple_n_heads), sizes(hparams.q4x_ple_n_heads);   // uint64 arrays, as the loader requires
            for (size_t j = 0; j < mult.size(); ++j)  { mult[j]  = hparams.q4x_ple_mult[j]; }
            for (size_t h = 0; h < offs.size(); ++h)  { offs[h]  = hparams.q4x_ple_offset[h]; sizes[h] = hparams.q4x_ple_vocab[h]; }
            gguf_set_arr_data(gguf_ctx, llm_kv(LLM_KV_Q4X_PLE_LAYER_MULTIPLIERS).c_str(), GGUF_TYPE_UINT64, mult.data(),  mult.size());
            gguf_set_arr_data(gguf_ctx, llm_kv(LLM_KV_Q4X_PLE_HEAD_OFFSETS).c_str(),      GGUF_TYPE_UINT64, offs.data(),  offs.size());
            gguf_set_arr_data(gguf_ctx, llm_kv(LLM_KV_Q4X_PLE_HEAD_VOCAB_SIZES).c_str(),  GGUF_TYPE_UINT64, sizes.data(), sizes.size());
        }
    }

    // TODO: implement split file support
    // add_kv(LLM_KV_SPLIT_NO,                          ???);
    // add_kv(LLM_KV_SPLIT_COUNT,                       ???);
    // add_kv(LLM_KV_SPLIT_TENSORS_COUNT,               ???);

    add_kv(LLM_KV_SSM_INNER_SIZE,                    hparams.ssm_d_inner);
    add_kv(LLM_KV_SSM_CONV_KERNEL,                   hparams.ssm_d_conv);
    add_kv(LLM_KV_SSM_STATE_SIZE,                    hparams.ssm_d_state);
    add_kv(LLM_KV_SSM_TIME_STEP_RANK,                hparams.ssm_dt_rank);
    add_kv(LLM_KV_SSM_DT_B_C_RMS,                    hparams.ssm_dt_b_c_rms);

    add_kv(LLM_KV_WKV_HEAD_SIZE,                     hparams.wkv_head_size);

    add_kv(LLM_KV_TOKENIZER_MODEL,                   vocab.get_tokenizer_model());
    add_kv(LLM_KV_TOKENIZER_PRE,                     vocab.get_tokenizer_pre());
    add_kv(LLM_KV_TOKENIZER_LIST,                    tokens);
    add_kv(LLM_KV_TOKENIZER_TOKEN_TYPE,              token_types);
    add_kv(LLM_KV_TOKENIZER_TOKEN_TYPE_COUNT,        vocab.n_token_types());
    add_kv(LLM_KV_TOKENIZER_SCORES,                  scores);
    add_kv(LLM_KV_TOKENIZER_MERGES,                  vocab.get_bpe_merges());
    // FIXME llama_token is type i32 but when reading in a GGUF file u32 is expected, not an issue for writing though
    add_kv(LLM_KV_TOKENIZER_BOS_ID,                  uint32_t(vocab.token_bos()));
    add_kv(LLM_KV_TOKENIZER_EOS_ID,                  uint32_t(vocab.token_eos()));
    add_kv(LLM_KV_TOKENIZER_EOT_ID,                  uint32_t(vocab.token_eot()));
    add_kv(LLM_KV_TOKENIZER_EOM_ID,                  uint32_t(vocab.token_eom()));
    add_kv(LLM_KV_TOKENIZER_UNK_ID,                  uint32_t(vocab.token_unk()));
    add_kv(LLM_KV_TOKENIZER_SEP_ID,                  uint32_t(vocab.token_sep()));
    add_kv(LLM_KV_TOKENIZER_PAD_ID,                  uint32_t(vocab.token_pad()));
    // add_kv(LLM_KV_TOKENIZER_CLS_ID,                  uint32_t(vocab.token_bos())); // deprecated
    // add_kv(LLM_KV_TOKENIZER_MASK_ID,                 ???);
    add_kv(LLM_KV_TOKENIZER_ADD_BOS,                 vocab.get_add_bos());
    add_kv(LLM_KV_TOKENIZER_ADD_EOS,                 vocab.get_add_eos());
    add_kv(LLM_KV_TOKENIZER_ADD_SEP,                 vocab.get_add_sep());
    add_kv(LLM_KV_TOKENIZER_ADD_PREFIX,              vocab.get_add_space_prefix());
    add_kv(LLM_KV_TOKENIZER_REMOVE_EXTRA_WS,         vocab.get_remove_extra_whitespaces());
    add_kv(LLM_KV_TOKENIZER_PRECOMPILED_CHARSMAP,    vocab.get_precompiled_charsmap());
    // add_kv(LLM_KV_TOKENIZER_HF_JSON,                 ???);
    // add_kv(LLM_KV_TOKENIZER_RWKV,                    ???);
    add_kv(LLM_KV_TOKENIZER_FIM_PRE_ID,              uint32_t(vocab.token_fim_pre()));
    add_kv(LLM_KV_TOKENIZER_FIM_SUF_ID,              uint32_t(vocab.token_fim_suf()));
    add_kv(LLM_KV_TOKENIZER_FIM_MID_ID,              uint32_t(vocab.token_fim_mid()));
    add_kv(LLM_KV_TOKENIZER_FIM_PAD_ID,              uint32_t(vocab.token_fim_pad()));
    add_kv(LLM_KV_TOKENIZER_FIM_REP_ID,              uint32_t(vocab.token_fim_rep()));
    add_kv(LLM_KV_TOKENIZER_FIM_SEP_ID,              uint32_t(vocab.token_fim_sep()));

    // TODO: implement LoRA support
    // add_kv(LLM_KV_ADAPTER_TYPE,                      ???);
    // add_kv(LLM_KV_ADAPTER_LORA_ALPHA,                ???);

    // deprecated
    // add_kv(LLM_KV_TOKENIZER_PREFIX_ID,               ???);
    // add_kv(LLM_KV_TOKENIZER_SUFFIX_ID,               ???);
    // add_kv(LLM_KV_TOKENIZER_MIDDLE_ID,               ???);
}

void llama_model_saver::add_tensors_from_model(int64_t n_ep_experts) {
    if (n_ep_experts > 0 && !shadow_ctx) {
        ggml_init_params ip = { (model.layers.size() * 3 + 16) * ggml_tensor_overhead() + 4096, nullptr, true };
        shadow_ctx = ggml_init(ip);
    }
    auto add = [&](const struct ggml_tensor * t) {
        if (n_ep_experts > 0 && t && std::string(t->name).find("_exps.weight") != std::string::npos && t->ne[2] != n_ep_experts) {
            struct ggml_tensor * full = ggml_new_tensor_3d(shadow_ctx, t->type, t->ne[0], t->ne[1], n_ep_experts);
            ggml_set_name(full, t->name);
            add_tensor(full);
        } else {
            add_tensor(t);
        }
    };
    if (std::string(model.output->name) != std::string(model.tok_embd->name)) {
        add(model.tok_embd); // some models use the same tensor for tok_embd and output
    }
    add(model.tok_embd_per_layer);   // qwen4exp n-gram table
    add(model.type_embd);
    add(model.pos_embd);
    add(model.tok_norm);
    add(model.tok_norm_b);
    add(model.output_norm);
    add(model.output_norm_b);
    add(model.output);
    add(model.output_b);
    add(model.output_norm_enc);
    add(model.cls);
    add(model.cls_b);
    add(model.cls_out);
    add(model.cls_out_b);
    add(model.q4x_hc_head_norm); add(model.q4x_hc_head_down); add(model.q4x_hc_head_up);   // qwen4exp's final mixer (null elsewhere): without them a trained file would lack the tensors that were trained

    for (const struct llama_layer & layer : model.layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            add(reinterpret_cast<const struct ggml_tensor * const *>(&layer)[i]);
        }
    }
}

void llama_model_saver::save(const std::string & path_model) {
    gguf_write_to_file(gguf_ctx, path_model.c_str(), false);
}

bool llama_model_saver::save_streamed(const std::string & path_model, const std::function<bool(const struct ggml_tensor *, void *, size_t)> & read, std::string * why) {
    auto fail = [&](const std::string & m) { if (why) { *why = m; } return false; };
    FILE * f = fopen(path_model.c_str(), "wb");
    if (!f) { return fail("cannot open " + path_model); }
    bool ok = true;
    std::vector<uint8_t> meta(gguf_get_meta_size(gguf_ctx));
    gguf_get_meta_data(gguf_ctx, meta.data());
    ok = fwrite(meta.data(), 1, meta.size(), f) == meta.size();
    const size_t align = gguf_get_alignment(gguf_ctx);
    size_t written = 0;   // bytes of the data section so far
    size_t maxb = 0;
    auto ranged = [&](const ggml_tensor * t) { return chunk_bytes > 0 && read_range && rangeable && ggml_nbytes(t) > chunk_bytes && rangeable(t); };
    peak_ranged_buffer_bytes = 0;
    for (const ggml_tensor * t : added) {
        maxb = std::max(maxb, ranged(t) ? chunk_bytes : ggml_nbytes(t));
        if (rangeable && read_range && rangeable(t)) { peak_ranged_buffer_bytes = std::max(peak_ranged_buffer_bytes, ranged(t) ? chunk_bytes : ggml_nbytes(t)); }
    }
    peak_buffer_bytes = maxb;
    std::vector<uint8_t> buf(maxb);
    const std::vector<uint8_t> zeros(align, 0);
    // `read` may be a collective (ZeRO-3 export: every rank gathers tensor i together): after a write error the loop still reads every remaining tensor, so the other ranks are
    // not left waiting in a gather; only a failed `read` (the group is broken) ends it early
    for (size_t i = 0; i < added.size(); ++i) {
        const ggml_tensor * t = added[i];
        const size_t nb = ggml_nbytes(t);
        if (ranged(t)) {   // not a collective: only this rank writes, so a write error may stop at once
            const int64_t id = gguf_find_tensor(gguf_ctx, t->name);
            const size_t want = gguf_get_tensor_offset(gguf_ctx, id);
            if (!ok || want < written) { ok = false; continue; }
            if (want > written) { ok = fwrite(zeros.data(), 1, want - written, f) == want - written; written = want; }
            for (size_t off = 0; ok && off < nb; off += chunk_bytes) {
                const size_t n = std::min(chunk_bytes, nb - off);
                if (!read_range(t, off, buf.data(), n)) { fclose(f); return fail(std::string("cannot read tensor ") + t->name); }
                ok = fwrite(buf.data(), 1, n, f) == n;
            }
            written += nb;
            continue;
        }
        if (!read(t, buf.data(), nb)) { fclose(f); return fail(std::string("cannot read tensor ") + t->name); }
        if (!ok) { continue; }
        const int64_t id = gguf_find_tensor(gguf_ctx, t->name);
        const size_t want = gguf_get_tensor_offset(gguf_ctx, id);
        if (want < written) { ok = false; continue; }
        if (want > written) { ok = fwrite(zeros.data(), 1, want - written, f) == want - written; written = want; }
        ok = ok && fwrite(buf.data(), 1, nb, f) == nb;
        written += nb;
    }
    if (ok && (written % align) != 0) { const size_t pad = align - written % align; ok = fwrite(zeros.data(), 1, pad, f) == pad; }
    ok = (fclose(f) == 0) && ok;
    return ok ? true : fail("cannot write " + path_model);
}
