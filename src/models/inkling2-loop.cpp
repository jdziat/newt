#include "models.h"
#include "../llama-memory-hybrid.h"
#include "../llama-memory-hybrid-iswa.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

int llama_model_inkling2_loop::layer_phys(int il) const {
    return il < n_phys ? il : core_start + (il - n_phys) % (core_end - core_start);
}

void llama_model_inkling2_loop::load_arch_hparams(llama_model_loader & ml) {
    uint32_t tmp_start = 0;
    if (!ml.get_key(LLM_KV_LOOP_START, tmp_start, false) && ml.get_key(LLM_KV_INKLING_LOOP_START, tmp_start, false)) {
        is_newt_format = true;
        n_phys = (int) hparams.n_layer();

                ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
                ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,      hparams.f_norm_rms_eps);
                if (!ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false) ||
                    hparams.expert_weights_scale == 0.0f) {
                    hparams.expert_weights_scale = 8.0f;
                }
                ml.get_key(LLM_KV_EXPERT_GATING_FUNC,               hparams.expert_gating_func,   false);
                if (hparams.expert_gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_NONE) {
                    hparams.expert_gating_func = LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID;
                }
                ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,          hparams.f_final_logit_softcapping, false);
                ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,         hparams.n_swa,                     false);
                if (!ml.get_key(LLM_KV_SHORTCONV_L_CACHE,           hparams.n_shortconv_l_cache,       false)) {
                    hparams.n_shortconv_l_cache = 4;
                }
                if (hparams.n_shortconv_l_cache < 2) {
                    throw std::runtime_error("inkling2_loop: shortconv.l_cache must be >= 2");
                }

                ml.get_key(LLM_KV_INKLING_LOOP_START,               hparams.inkling_loop_start,          false);
                ml.get_key(LLM_KV_INKLING_LOOP_END,                 hparams.inkling_loop_end,            false);
                ml.get_key(LLM_KV_INKLING_LOOP_NUM_PASSES,          hparams.inkling_loop_num_passes,     false);
                ml.get_key(LLM_KV_INKLING_LOOP_GATE_RANK,           hparams.inkling_loop_gate_rank,      false);
                ml.get_key(LLM_KV_INKLING_ATTN_RES_BLOCK_LAYERS,    hparams.inkling_attn_res_block_size, false);
                ml.get_key(LLM_KV_INKLING_D_REL,                    hparams.inkling_d_rel);
                ml.get_key(LLM_KV_INKLING_REL_EXTENT,               hparams.inkling_rel_extent);
                ml.get_key(LLM_KV_INKLING_QK_L2_CLIP,               hparams.inkling_qk_l2_clip,          false);
                ml.get_key(LLM_KV_INKLING_REL_L2_CLIP,              hparams.inkling_rel_l2_clip,         false);
                ml.get_key(LLM_KV_INKLING_LOG_SCALE_ALPHA,          hparams.inkling_log_scale_alpha,     false);
                ml.get_key(LLM_KV_INKLING_LOG_SCALE_N_FLOOR,        hparams.inkling_log_scale_n_floor,   false);
                ml.get_key(LLM_KV_INKLING_MLP_GATE_SOFTCAP,         hparams.inkling_mlp_gate_softcap,    false);
                ml.get_key(LLM_KV_INKLING_MLP_UP_SOFTCAP,           hparams.inkling_mlp_up_softcap,      false);

                if (hparams.inkling_loop_num_passes == 0) {
                    hparams.inkling_loop_num_passes = 1;
                }
                if (hparams.inkling_attn_res_block_size == 0) {
                    hparams.inkling_attn_res_block_size = 6;
                }
                if (hparams.inkling_loop_end > hparams.n_layer() || hparams.inkling_loop_start > hparams.inkling_loop_end) {
                    throw std::runtime_error("inkling2_loop: invalid loop_start/loop_end bounds");
                }
                if (hparams.n_layer_cache() > LLAMA_MAX_LAYERS) {
                    throw std::runtime_error("inkling2_loop: effective cache layers exceed LLAMA_MAX_LAYERS");
                }

                // Per-layer sliding window flags (1 = sliding attention, 0 = full attention)
                std::fill(hparams.is_swa_impl.begin(), hparams.is_swa_impl.end(), false);
                std::array<uint32_t, LLAMA_MAX_LAYERS> swa_flags{};
                if (ml.get_key_or_arr(LLM_KV_INKLING_SWA_LAYERS, swa_flags, hparams.n_layer(), false)) {
                    for (uint32_t i = 0; i < hparams.n_layer(); ++i) {
                        hparams.is_swa_impl[i] = swa_flags[i] != 0;
                    }
                } else {
                    // Default Inkling-2-Mini pattern: full attention every 6th layer (5, 11, 17, 23)
                    hparams.set_swa_pattern(hparams.inkling_attn_res_block_size, false);
                }
                if (hparams.is_swa_any() && hparams.n_swa > 0) {
                    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
                }
                // All layers have short causal convolutions stored in the recurrent state cache
                for (uint32_t i = 0; i < hparams.n_layer(); ++i) {
                    hparams.is_recr_impl[i] = true;
                }

                switch (hparams.n_layer()) {
                    case 24: type = LLM_TYPE_30B_A3B; break; // Inkling-2-Mini (26.4B total, ~3B active)
                    default: type = LLM_TYPE_UNKNOWN;
                }
            
        return;
    }
    llama_model_inkling2::load_arch_hparams(ml);

    ml.get_key(LLM_KV_LOOP_START,     core_start);
    ml.get_key(LLM_KV_LOOP_END,       core_end);
    ml.get_key(LLM_KV_LOOP_COUNT,     n_passes);
    ml.get_key(LLM_KV_LOOP_GATE_RANK, gate_rank);
    ml.get_key(LLM_KV_LOOP_VARYING,   varying, false);

    n_phys = hparams.n_layer();
    const uint32_t block = hparams.attn_res_block_size;
    // a fixed loop needs at least 2 passes, a variable loop at least 1
    if (n_passes < (varying ? 1u : 2u) || !gate_rank || !core_start || core_start >= core_end || core_end > (uint32_t) n_phys ||
        core_start % block || core_end % block || hparams.n_layer_nextn) {
        throw std::runtime_error(format("inkling2_loop: invalid loop core [%u, %u) with block size %u, %u passes or gate rank %u for %d layers",
                core_start, core_end, block, n_passes, gate_rank, n_phys));
    }
    const size_t n_slot = n_phys + (size_t) (n_passes - 1)*(core_end - core_start);
    if (n_slot > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("inkling2_loop: %zu cache slots exceed the maximum of %d", n_slot, LLAMA_MAX_LAYERS));
    }

    // expand to the cache slots before load_tensors() allocates the layers and the memory
    hparams.n_layer_all = n_slot;
    for (int il = n_phys; il < (int) n_slot; ++il) {
        const int p = layer_phys(il);
        hparams.n_head_arr[il]        = hparams.n_head_arr[p];
        hparams.n_head_kv_arr[il]     = hparams.n_head_kv_arr[p];
        hparams.n_ff_arr[il]          = hparams.n_ff_arr[p];
        hparams.n_ff_exp_arr[il]      = hparams.n_ff_exp_arr[p];
        hparams.n_expert_used_arr[il] = hparams.n_expert_used_arr[p];
        hparams.is_swa_impl[il]       = hparams.is_swa_impl[p];
        hparams.is_recr_impl[il]      = hparams.is_recr_impl[p];
    }
}

void llama_model_inkling2_loop::load_arch_tensors(llama_model_loader & ml) {
    if (is_newt_format) {
        LLAMA_LOAD_LOCALS;

                    tok_embd            = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,         "weight"), { n_embd, n_vocab }, 0);
                    tok_norm            = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM,    "weight", 0), { n_embd }, 0);
                    output_norm         = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,        "weight"), { n_embd }, 0);
                    output              = create_tensor(tn(LLM_TENSOR_OUTPUT,             "weight"), { n_embd, n_vocab }, 0);
                    inkling_final_res_q = create_tensor(tn(LLM_TENSOR_INKLING_FINAL_RES_Q,"weight"), { n_embd }, 0);

                    const int64_t n_loop_layers = (int64_t) (hparams.inkling_loop_end - hparams.inkling_loop_start);
                    if (n_loop_layers > 0 && hparams.inkling_loop_num_passes > 1) {
                        inkling_loop_msg_q = create_tensor(
                            tn(LLM_TENSOR_INKLING_LOOP_MSG_Q, "weight"),
                            { n_embd, 4, n_loop_layers }, 0);
                    }

                    const int64_t d_rel     = hparams.inkling_d_rel;
                    const int64_t sconv_k   = hparams.n_shortconv_l_cache;
                    const int64_t gate_rank = hparams.inkling_loop_gate_rank;
                    const int64_t n_ff_exp  = hparams.n_ff_exp();

                    for (int i = 0; i < n_layer; ++i) {
                        auto & layer = layers[i];
                        auto & ink   = layer.inkling;
                        const bool is_sliding = hparams.is_swa(i);
                        const bool is_loop    = (i >= (int) hparams.inkling_loop_start && i < (int) hparams.inkling_loop_end);
                        const int64_t nh      = hparams.n_head(i);
                        const int64_t nh_kv   = hparams.n_head_kv(i);
                        const int64_t hd      = hparams.n_embd_head_k_l(i);
                        const int64_t d_q     = nh * hd;
                        const int64_t d_kv    = nh_kv * hd;
                        const int64_t rel_ext = is_sliding ? hparams.n_swa : hparams.inkling_rel_extent;

                        if (i > 0) {
                            if (is_sliding) {
                                ink.attn_res_q = create_tensor(tn(LLM_TENSOR_INKLING_ATTN_RES_Q, "weight", i), { n_embd }, 0);
                            } else {
                                ink.attn_res_q = create_tensor(tn(LLM_TENSOR_INKLING_ATTN_RES_Q, "weight", i), { n_embd, 3 }, 0);
                            }
                        }
                        ink.mlp_res_q = create_tensor(tn(LLM_TENSOR_INKLING_MLP_RES_Q, "weight", i), { n_embd }, 0);

                        if (is_sliding) {
                            layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), { n_embd }, 0);
                        } else {
                            ink.q_in_norm = create_tensor(tn(LLM_TENSOR_INKLING_ATTN_Q_IN_NORM, "weight", i), { n_embd }, 0);
                            ink.k_in_norm = create_tensor(tn(LLM_TENSOR_INKLING_ATTN_K_IN_NORM, "weight", i), { n_embd }, 0);
                            ink.v_in_norm = create_tensor(tn(LLM_TENSOR_INKLING_ATTN_V_IN_NORM, "weight", i), { n_embd }, 0);
                        }
                        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), { n_embd }, 0);

                        layer.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,               "weight", i), { n_embd, d_q }, 0);
                        ink.q_scale      = create_tensor(tn(LLM_TENSOR_INKLING_ATTN_Q_SCALE, "weight", i), { hd, nh }, 0);
                        layer.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,               "weight", i), { n_embd, d_kv }, 0);
                        layer.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,               "weight", i), { n_embd, d_kv }, 0);
                        layer.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,             "weight", i), { d_q, n_embd }, 0);
                        layer.wqkv_gate  = create_tensor(tn(LLM_TENSOR_ATTN_GATE,            "weight", i), { n_embd, d_q }, 0);

                        if (is_sliding) {
                            ink.k_sconv = create_tensor(tn(LLM_TENSOR_INKLING_ATTN_K_SCONV, "weight", i), { sconv_k, d_kv }, 0);
                            ink.v_sconv = create_tensor(tn(LLM_TENSOR_INKLING_ATTN_V_SCONV, "weight", i), { sconv_k, d_kv }, 0);
                        } else {
                            ink.k_dsconv      = create_tensor(tn(LLM_TENSOR_INKLING_ATTN_K_DSCONV,      "weight", i), { d_kv, sconv_k }, 0);
                            ink.k_dsconv_proj = create_tensor(tn(LLM_TENSOR_INKLING_ATTN_K_DSCONV_PROJ, "weight", i), { n_embd, nh_kv * sconv_k }, 0);
                            ink.v_dsconv      = create_tensor(tn(LLM_TENSOR_INKLING_ATTN_V_DSCONV,      "weight", i), { d_kv, sconv_k }, 0);
                            ink.v_dsconv_proj = create_tensor(tn(LLM_TENSOR_INKLING_ATTN_V_DSCONV_PROJ, "weight", i), { n_embd, nh_kv * sconv_k }, 0);
                        }

                        ink.sink_proj  = create_tensor(tn(LLM_TENSOR_INKLING_ATTN_SINK_PROJ,  "weight", i), { n_embd, nh }, 0);
                        ink.rel_linear = create_tensor(tn(LLM_TENSOR_INKLING_ATTN_REL_LINEAR, "weight", i), { n_embd, nh * d_rel }, 0);
                        ink.rel_scale  = create_tensor(tn(LLM_TENSOR_INKLING_ATTN_REL_SCALE,  "weight", i), { d_rel, nh }, 0);
                        ink.rel_proj   = create_tensor(tn(LLM_TENSOR_INKLING_ATTN_REL_PROJ,   "weight", i), { d_rel, rel_ext }, 0);

                        ink.post_attn_sconv = create_tensor(tn(LLM_TENSOR_INKLING_POST_ATTN_SCONV, "weight", i), { sconv_k, n_embd }, 0);
                        ink.post_mlp_sconv  = create_tensor(tn(LLM_TENSOR_INKLING_POST_MLP_SCONV,  "weight", i), { sconv_k, n_embd }, 0);

                        if (is_loop && hparams.inkling_loop_num_passes > 1) {
                            ink.loop_q_down   = create_tensor(tn(LLM_TENSOR_INKLING_LOOP_Q_DOWN,   "weight", i), { 2 * n_embd, gate_rank }, 0);
                            ink.loop_q_fg     = create_tensor(tn(LLM_TENSOR_INKLING_LOOP_Q_FG,     "weight", i), { gate_rank, n_embd }, 0);
                            ink.loop_q_mg     = create_tensor(tn(LLM_TENSOR_INKLING_LOOP_Q_MG,     "weight", i), { gate_rank, n_embd }, 0);
                            ink.loop_k_down   = create_tensor(tn(LLM_TENSOR_INKLING_LOOP_K_DOWN,   "weight", i), { 2 * n_embd, gate_rank }, 0);
                            ink.loop_k_fg     = create_tensor(tn(LLM_TENSOR_INKLING_LOOP_K_FG,     "weight", i), { gate_rank, n_embd }, 0);
                            ink.loop_k_mg     = create_tensor(tn(LLM_TENSOR_INKLING_LOOP_K_MG,     "weight", i), { gate_rank, n_embd }, 0);
                            ink.loop_v_down   = create_tensor(tn(LLM_TENSOR_INKLING_LOOP_V_DOWN,   "weight", i), { 2 * n_embd, gate_rank }, 0);
                            ink.loop_v_fg     = create_tensor(tn(LLM_TENSOR_INKLING_LOOP_V_FG,     "weight", i), { gate_rank, n_embd }, 0);
                            ink.loop_v_mg     = create_tensor(tn(LLM_TENSOR_INKLING_LOOP_V_MG,     "weight", i), { gate_rank, n_embd }, 0);
                            ink.loop_mlp_down = create_tensor(tn(LLM_TENSOR_INKLING_LOOP_MLP_DOWN, "weight", i), { 2 * n_embd, gate_rank }, 0);
                            ink.loop_mlp_fg   = create_tensor(tn(LLM_TENSOR_INKLING_LOOP_MLP_FG,   "weight", i), { gate_rank, n_embd }, 0);
                            ink.loop_mlp_mg   = create_tensor(tn(LLM_TENSOR_INKLING_LOOP_MLP_MG,   "weight", i), { gate_rank, n_embd }, 0);
                        }

                        if (is_loop) {
                            const int64_t n_passes = std::max<int64_t>(1, (int64_t) hparams.inkling_loop_num_passes);
                            ink.loop_cldc_s = create_tensor(tn(LLM_TENSOR_LOOP_CLDC_S, "weight", i), { n_embd, n_passes }, TENSOR_NOT_REQUIRED);
                            ink.loop_cldc_b = create_tensor(tn(LLM_TENSOR_LOOP_CLDC_B, "bias",   i), { n_embd, n_passes }, TENSOR_NOT_REQUIRED);
                            if (ink.loop_cldc_b == nullptr) {
                                ink.loop_cldc_b = create_tensor(tn(LLM_TENSOR_LOOP_CLDC_B, "weight", i), { n_embd, n_passes }, TENSOR_NOT_REQUIRED);
                            }

                            const auto lora_a_tn = tn(LLM_TENSOR_LOOP_LORA_A, "weight", i);
                            if (const ggml_tensor * lora_a_meta = ml.get_tensor_meta(lora_a_tn.str().c_str())) {
                                const int64_t lora_rank = lora_a_meta->ne[1];
                                if (lora_rank > 0) {
                                    ink.loop_lora_a = create_tensor(lora_a_tn, { n_embd, lora_rank, n_passes }, TENSOR_NOT_REQUIRED);
                                    ink.loop_lora_b = create_tensor(tn(LLM_TENSOR_LOOP_LORA_B, "weight", i), { lora_rank, n_embd, n_passes }, TENSOR_NOT_REQUIRED);
                                }
                            }
                        }

                        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,   "weight", i), { n_embd, n_expert }, 0);
                        layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias", i), { n_expert }, 0);
                        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS,  "weight", i), { n_embd, n_ff_exp, n_expert }, 0);
                        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,    "weight", i), { n_embd, n_ff_exp, n_expert }, 0);
                        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,  "weight", i), { n_ff_exp, n_embd, n_expert }, 0);
                    }
                
        return;
    }
    llama_model_inkling2::load_arch_tensors(ml);

    const int64_t n_embd = hparams.n_embd;
    const int64_t rank   = gate_rank;
    const llm_tensor down[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_Q_CTRL_DOWN,   LLM_TENSOR_LOOP_K_CTRL_DOWN,   LLM_TENSOR_LOOP_V_CTRL_DOWN,   LLM_TENSOR_LOOP_FFN_CTRL_DOWN   };
    const llm_tensor gain[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_Q_CTRL_GAIN,   LLM_TENSOR_LOOP_K_CTRL_GAIN,   LLM_TENSOR_LOOP_V_CTRL_GAIN,   LLM_TENSOR_LOOP_FFN_CTRL_GAIN   };
    const llm_tensor forget[LOOP_CTRL_COUNT] = { LLM_TENSOR_LOOP_Q_CTRL_FORGET, LLM_TENSOR_LOOP_K_CTRL_FORGET, LLM_TENSOR_LOOP_V_CTRL_FORGET, LLM_TENSOR_LOOP_FFN_CTRL_FORGET };

    loop_layers.resize(core_end - core_start);
    for (uint32_t il = core_start; il < core_end; ++il) {
        auto & l = loop_layers[il - core_start];
        // the q, k, v and ffn message queries
        l.msg_query = create_tensor(tn(LLM_TENSOR_LOOP_MSG_QUERY, "weight", il), {n_embd, LOOP_CTRL_COUNT}, TENSOR_NO_SCALE);
        for (int c = 0; c < LOOP_CTRL_COUNT; ++c) {
            l.ctrl_down[c]   = create_tensor(tn(down[c],   "weight", il), {2*n_embd, rank}, 0);
            l.ctrl_gain[c]   = create_tensor(tn(gain[c],   "weight", il), {rank, n_embd}, 0);
            l.ctrl_forget[c] = create_tensor(tn(forget[c], "weight", il), {rank, n_embd}, 0);
        }
    }
}

void llama_model_inkling2_loop::post_arch_tensors(llama_model_loader &) {
    if (is_newt_format) { return; }
    // share the physical weights, each cache slot keeps its own KV and conv state
    for (int il = n_phys; il < (int) hparams.n_layer(); ++il) {
        layers[il] = layers[layer_phys(il)];
    }
}

llama_model::memory_layers llama_model_inkling2_loop::get_memory_layers(const llama_memory_params & params, const llama_cparams & cparams) const {
    if (is_newt_format) {
        memory_layers res;
        res.attn = [](uint32_t) { return true; };
        res.recr = [](uint32_t) { return true; };
        return res;
    }
    return llama_model_inkling2::get_memory_layers(params, cparams);
}

std::unique_ptr<llm_graph_context> llama_model_inkling2_loop::build_arch_graph(const llm_graph_params & params) const {
    if (is_newt_format) {
        return std::make_unique<graph_newt>(*this, params);
    }
    return std::make_unique<graph>(params);
}

llama_model_inkling2_loop::graph::graph(const llm_graph_params & params) : llama_model_inkling2::graph(params, no_build{}) {
    const auto & m = static_cast<const llama_model_inkling2_loop &>(model);
    const int start = m.core_start;
    const int end   = m.core_end;

    auto * cur = build_inputs();
    std::vector<ggml_tensor *> blocks;

    // DSpark target features are indexed by layer visit, not by cache slot
    int visit = 0;

    for (int il = 0; il < start; ++il) {
        res->t_layer_inp[visit++] = cur;
        cur = build_layer(il, il, cur, blocks);
    }

    // every pass starts from the prelude output
    auto * prelude = cur;
    const auto prelude_blocks = blocks;
    const uint32_t n_passes_eff = (cparams.inkling_max_passes > 0 && (uint32_t) cparams.inkling_max_passes < m.n_passes)
        ? (uint32_t) cparams.inkling_max_passes
        : m.n_passes;
    for (uint32_t pass = 0; pass < n_passes_eff; ++pass) {
        // the bank of the previous pass: its blocks after the first core block, and its output
        std::vector<ggml_tensor *> bank;
        ggml_tensor * bank_out = nullptr;
        if (pass > 0) {
            bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
            bank_out = cur;
            cur = prelude;
            blocks = prelude_blocks;
        }
        for (int ip = start; ip < end; ++ip) {
            const int il = pass == 0 ? ip : m.n_phys + (pass - 1)*(end - start) + (ip - start);
            res->t_layer_inp[visit++] = cur;
            if (pass == 0) {
                cur = build_layer(il, ip, cur, blocks);
                continue;
            }
            const auto & loop = m.loop_layers[ip - start];
            cur = build_layer(il, ip, cur, blocks, mix(bank, bank_out, loop.msg_query), &loop);
        }
    }

    for (int il = end; il < m.n_phys; ++il) {
        res->t_layer_inp[visit++] = cur;
        cur = build_layer(il, il, cur, blocks);
    }
    GGML_ASSERT(visit == m.n_phys + (int) (n_passes_eff - 1)*(end - start));
    // When running early-exit passes (< m.n_passes), alias unvisited slots to the final
    // pre-tail visit so DSpark/DFlash2 extract_layers targeting deeper visits remain valid.
    for (int v = visit; v < (int) n_layer; ++v) {
        res->t_layer_inp[v] = res->t_layer_inp[visit - 1];
    }
    build_output(cur, blocks);
}

// ---- Newt v1.0.0 Inkling-2-Loop graph implementation ----



namespace {

// Custom graph input supplying Inkling-2-Loop's per-token log_scale (for Full attention
// Q & relative-position states) and relative-distance gather indices / validity masks
// against both the base (Full) and SWA KV caches.
class llm_graph_input_inkling : public llm_graph_input_i {
public:
    llm_graph_input_inkling(
            const llama_hparams & hparams,
            const llama_kv_cache_context * mctx_base,
            const llama_kv_cache_context * mctx_swa,
            int64_t n_tokens_built) :
        hparams(hparams),
        mctx_base(mctx_base),
        mctx_swa(mctx_swa),
        n_tokens_built(n_tokens_built),
        n_kv_base_built(mctx_base ? mctx_base->get_n_kv() : 0),
        n_kv_swa_built(mctx_swa ? mctx_swa->get_n_kv() : 0) {
    }

    ~llm_graph_input_inkling() override = default;

    void set_input(const llama_ubatch * ubatch) override {
        GGML_ASSERT(log_scale != nullptr && ggml_backend_buffer_is_host(log_scale->buffer));
        float * ls_data = (float *) log_scale->data;
        const float alpha   = hparams.inkling_log_scale_alpha;
        const float n_floor = hparams.inkling_log_scale_n_floor;
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            const float ratio = std::max(float(ubatch->pos[i] + 1) / n_floor, 1.0f);
            ls_data[i] = 1.0f + alpha * std::log(ratio);
        }

        if (mctx_base != nullptr && rel_idx_base != nullptr && rel_valid_base != nullptr) {
            mctx_base->set_input_inkling_rel(rel_idx_base, rel_valid_base, ubatch, hparams.inkling_rel_extent);
        }
        if (mctx_swa != nullptr && rel_idx_swa != nullptr && rel_valid_swa != nullptr) {
            mctx_swa->set_input_inkling_rel(rel_idx_swa, rel_valid_swa, ubatch, hparams.n_swa);
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        if (params.mctx == nullptr) {
            return false;
        }
        const bool use_iswa = (hparams.swa_type != LLAMA_SWA_TYPE_NONE);
        mctx_base = use_iswa
                ? static_cast<const llama_memory_hybrid_iswa_context *>(params.mctx)->get_attn()->get_base()
                : static_cast<const llama_memory_hybrid_context *>(params.mctx)->get_attn();
        mctx_swa = use_iswa
                ? static_cast<const llama_memory_hybrid_iswa_context *>(params.mctx)->get_attn()->get_swa()
                : nullptr;

        if ((int64_t) params.ubatch.n_tokens != n_tokens_built) {
            return false;
        }
        if ((mctx_base != nullptr) != (rel_idx_base != nullptr)) {
            return false;
        }
        if ((mctx_swa != nullptr) != (rel_idx_swa != nullptr)) {
            return false;
        }
        if (mctx_base != nullptr && mctx_base->get_n_kv() != n_kv_base_built) {
            return false;
        }
        if (mctx_swa != nullptr && mctx_swa->get_n_kv() != n_kv_swa_built) {
            return false;
        }
        return true;
    }

    ggml_tensor * log_scale      = nullptr; // F32 [1, 1, n_tokens]
    ggml_tensor * rel_idx_base   = nullptr; // I32 [n_kv_base, n_tokens]
    ggml_tensor * rel_valid_base = nullptr; // F32 [n_kv_base, n_tokens]
    ggml_tensor * rel_idx_swa    = nullptr; // I32 [n_kv_swa,  n_tokens]
    ggml_tensor * rel_valid_swa  = nullptr; // F32 [n_kv_swa,  n_tokens]

private:
    const llama_hparams hparams;
    const llama_kv_cache_context * mctx_base;
    const llama_kv_cache_context * mctx_swa;
    const int64_t n_tokens_built;
    const uint32_t n_kv_base_built;
    const uint32_t n_kv_swa_built;
};

} // namespace

llama_model_inkling2_loop::graph_newt::graph_newt(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params) {
    GGML_ASSERT(hparams.n_shortconv_l_cache > 1);
    GGML_ASSERT(ubatch.equal_seqs());

    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_seqs       = ubatch.n_seqs;
    GGML_ASSERT(n_seqs > 0);
    GGML_ASSERT(ubatch.n_tokens == (uint32_t) (n_seq_tokens * n_seqs));

    const int64_t sconv_k = hparams.n_shortconv_l_cache;
    const int64_t d_conv  = sconv_k - 1;
    const int64_t d_rel   = hparams.inkling_d_rel;

    const int64_t off_k_sconv    = 0;
    const int64_t off_v_sconv    = off_k_sconv + d_conv * hparams.n_embd_k_gqa_max();
    const int64_t off_post_attn  = off_v_sconv + d_conv * hparams.n_embd_v_gqa_max();
    const int64_t off_post_mlp   = off_post_attn + d_conv * n_embd;
    const int64_t n_embd_r_total = hparams.n_embd_r();
    GGML_ASSERT(off_post_mlp + d_conv * n_embd == n_embd_r_total);

    // Hybrid memory inputs: ISWA (Full + SWA KV + Recurrent) or plain Hybrid (Full KV + Recurrent)
    const bool use_iswa = (hparams.swa_type != LLAMA_SWA_TYPE_NONE);
    llm_graph_input_mem_hybrid_iswa * inp_hybrid_iswa = use_iswa ? build_inp_mem_hybrid_iswa() : nullptr;
    llm_graph_input_mem_hybrid      * inp_hybrid_flat = use_iswa ? nullptr : build_inp_mem_hybrid();

    llm_graph_input_rs * inp_recr = use_iswa ? inp_hybrid_iswa->get_recr() : inp_hybrid_flat->get_recr();
    const llama_memory_recurrent_context * mctx_recr = use_iswa
            ? static_cast<const llama_memory_hybrid_iswa_context *>(mctx)->get_recr()
            : static_cast<const llama_memory_hybrid_context *>(mctx)->get_recr();
    const llama_kv_cache_context * mctx_base = use_iswa
            ? static_cast<const llama_memory_hybrid_iswa_context *>(mctx)->get_attn()->get_base()
            : static_cast<const llama_memory_hybrid_context *>(mctx)->get_attn();
    const llama_kv_cache_context * mctx_swa = use_iswa
            ? static_cast<const llama_memory_hybrid_iswa_context *>(mctx)->get_attn()->get_swa()
            : nullptr;

    // Register Inkling-specific dynamic inputs (log_scale + relative distance indices/masks)
    auto inp_ink_uptr = std::make_unique<llm_graph_input_inkling>(hparams, mctx_base, mctx_swa, n_tokens);
    inp_ink_uptr->log_scale = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, 1, n_tokens);
    ggml_set_input(inp_ink_uptr->log_scale);

    if (mctx_base != nullptr) {
        const uint32_t n_kv_base = mctx_base->get_n_kv();
        inp_ink_uptr->rel_idx_base   = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv_base, n_tokens);
        inp_ink_uptr->rel_valid_base = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_kv_base, n_tokens);
        ggml_set_input(inp_ink_uptr->rel_idx_base);
        ggml_set_input(inp_ink_uptr->rel_valid_base);
    }
    if (mctx_swa != nullptr) {
        const uint32_t n_kv_swa = mctx_swa->get_n_kv();
        inp_ink_uptr->rel_idx_swa   = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv_swa, n_tokens);
        inp_ink_uptr->rel_valid_swa = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_kv_swa, n_tokens);
        ggml_set_input(inp_ink_uptr->rel_idx_swa);
        ggml_set_input(inp_ink_uptr->rel_valid_swa);
    }
    auto * inp_ink = (llm_graph_input_inkling *) res->add_input(std::move(inp_ink_uptr));

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // Helper: L2Clip along dim 0: x * min(1, tau / (||x||_2 + 1e-6)) == x / max(1, (||x||_2 + 1e-6) / tau)
    auto build_l2_clip = [&](ggml_tensor * x, float tau) -> ggml_tensor * {
        ggml_tensor * nrm   = ggml_sqrt(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, x)));
        ggml_tensor * denom = ggml_clamp(ctx0, ggml_scale_bias(ctx0, nrm, 1.0f / tau, 1e-6f / tau), 1.0f, INFINITY);
        return ggml_div(ctx0, x, denom);
    };

    // Helper: BlockAttentionResidual / MessageAttentionResidual with pre-normalized cached blocks.
    // `blocks_norm` is a contiguous [n_embd, B, n_tokens] tensor of already-RMSNorm'd historical blocks
    // (or nullptr if B == 0), so historical blocks are normalized and concatenated only at block boundaries
    // instead of 97x per token, and CUDA/HIP fuses the entire 10-11 node subgraph into 1 kernel.
    auto concat_blocks_tree = [&](const std::vector<ggml_tensor *> & vec) -> ggml_tensor * {
        if (vec.empty()) {
            return nullptr;
        }
        std::vector<ggml_tensor *> items = vec;
        while (items.size() > 1) {
            std::vector<ggml_tensor *> next;
            next.reserve((items.size() + 1) / 2);
            for (size_t i = 0; i < items.size(); i += 2) {
                if (i + 1 < items.size()) {
                    next.push_back(ggml_concat(ctx0, items[i], items[i + 1], 1));
                } else {
                    next.push_back(items[i]);
                }
            }
            items = std::move(next);
        }
        ggml_build_forward_expand(gf, items[0]);
        return items[0];
    };

    auto push_block_norm = [&](std::vector<ggml_tensor *> & vec, ggml_tensor * & cat_norm, ggml_tensor * h) {
        ggml_tensor * h_norm = ggml_reshape_3d(ctx0, ggml_rms_norm(ctx0, h, norm_rms_eps), n_embd, 1, n_tokens);
        vec.push_back(h_norm);
        cat_norm = (cat_norm == nullptr) ? h_norm : ggml_concat(ctx0, cat_norm, h_norm, 1);
        ggml_build_forward_expand(gf, cat_norm);
    };

    auto build_attn_res = [&](ggml_tensor * blocks_norm,
                              ggml_tensor * partial,
                              ggml_tensor * query_w,
                              int64_t n_q) -> ggml_tensor * {
        ggml_tensor * q_2d = (n_q == 1) ? ggml_reshape_2d(ctx0, query_w, n_embd, 1) : query_w; // [n_embd, n_q]
        ggml_build_forward_expand(gf, partial);
        ggml_build_forward_expand(gf, q_2d);
        if (blocks_norm != nullptr) {
            ggml_build_forward_expand(gf, blocks_norm);
        }

        ggml_tensor * p_rn = ggml_rms_norm(ctx0, partial, norm_rms_eps);          // [n_embd, n_tokens]
        ggml_tensor * p_3d = ggml_reshape_3d(ctx0, p_rn, n_embd, 1, n_tokens);    // [n_embd, 1, n_tokens]
        ggml_tensor * stacked_norm = (blocks_norm != nullptr)
                ? ggml_concat(ctx0, blocks_norm, p_3d, 1)                         // [n_embd, B+1, n_tokens]
                : p_3d;

        ggml_tensor * scores = ggml_mul_mat(ctx0, q_2d, stacked_norm);            // [n_q, B+1, n_tokens]
        scores = ggml_scale(ctx0, scores, 1.0f / sqrtf(float(n_embd)));
        ggml_tensor * scores_t = ggml_cont(ctx0, ggml_transpose(ctx0, scores));   // [B+1, n_q, n_tokens]
        ggml_tensor * weights  = ggml_soft_max(ctx0, scores_t);                   // [B+1, n_q, n_tokens]

        if (n_q == 1) {
            ggml_tensor * w3  = ggml_reshape_3d(ctx0, weights, 1, stacked_norm->ne[1], n_tokens);
            ggml_tensor * out = ggml_dsv4_moe_wsum(ctx0, stacked_norm, w3);       // [n_embd, n_tokens]
            ggml_build_forward_expand(gf, out);
            return out;
        }
        ggml_tensor * stacked_t = ggml_cont(ctx0, ggml_transpose(ctx0, stacked_norm)); // [B+1, n_embd, n_tokens]
        ggml_tensor * out       = ggml_mul_mat(ctx0, stacked_t, weights);              // [n_embd, n_q, n_tokens]
        ggml_build_forward_expand(gf, out);
        return out;
    };

    auto extract_res_q = [&](ggml_tensor * res_3d, int64_t qi, int64_t n_q) -> ggml_tensor * {
        if (n_q == 1) {
            return (res_3d->ne[2] == 1 && res_3d->ne[1] == n_tokens)
                    ? res_3d
                    : ggml_reshape_2d(ctx0, res_3d, n_embd, n_tokens);
        }
        if (n_tokens == 1) {
            // Contiguous 2D [n_embd, 1] view with zero copy kernel when decoding 1 token.
            return ggml_view_2d(ctx0, res_3d, n_embd, 1, res_3d->nb[1], qi * res_3d->nb[1]);
        }
        return ggml_cont(ctx0, ggml_view_2d(ctx0, res_3d, n_embd, n_tokens, res_3d->nb[2], qi * res_3d->nb[1]));
    };

    // Helper: Inkling2LoopMessageGate: (1 - forget_gate) * h + message_gate * msg
    auto build_msg_gate = [&](ggml_tensor * h,
                              ggml_tensor * msg,
                              ggml_tensor * w_down,
                              ggml_tensor * w_fg,
                              ggml_tensor * w_mg) -> ggml_tensor * {
        ggml_build_forward_expand(gf, h);
        ggml_build_forward_expand(gf, msg);
        ggml_tensor * h_n = ggml_rms_norm(ctx0, h,   norm_rms_eps);
        ggml_tensor * m_n = ggml_rms_norm(ctx0, msg, norm_rms_eps);
        ggml_tensor * cat = ggml_concat(ctx0, h_n, m_n, 0); // [2*n_embd, n_tokens]
        ggml_tensor * low = build_lora_mm(w_down, cat);     // [gate_rank, n_tokens]
        ggml_tensor * fg_raw = build_lora_mm(w_fg, low);
        ggml_tensor * mg_raw = build_lora_mm(w_mg, low);
        ggml_build_forward_expand(gf, fg_raw);
        ggml_build_forward_expand(gf, mg_raw);
        ggml_tensor * fg  = ggml_tanh(ctx0, fg_raw);
        ggml_tensor * mg  = ggml_tanh(ctx0, mg_raw);
        ggml_tensor * out = ggml_add(ctx0, ggml_sub(ctx0, h, ggml_mul(ctx0, fg, h)), ggml_mul(ctx0, mg, msg));
        ggml_build_forward_expand(gf, out);
        return out;
    };

    // Helper: static causal ShortConv (used for Sliding K/V and all post_attn / post_mlp)
    auto build_static_sconv = [&](ggml_tensor * x,
                                  ggml_tensor * conv_w,
                                  ggml_tensor * conv_rs,
                                  ggml_tensor * conv_state,
                                  uint32_t kv_head,
                                  int64_t off,
                                  int64_t C) -> ggml_tensor * {
        ggml_tensor * x_3d = ggml_reshape_3d(ctx0, x, C, n_seq_tokens, n_seqs);
        ggml_tensor * x_T  = ggml_transpose(ctx0, x_3d); // [n_seq_tokens, C, n_seqs]

        ggml_tensor * conv_prev = ggml_view_3d(
                ctx0, conv_rs, d_conv, C, n_seqs,
                d_conv * sizeof(float), conv_rs->nb[1], off * sizeof(float));
        ggml_tensor * bx = ggml_concat(ctx0, conv_prev, x_T, 0); // [d_conv + n_seq_tokens, C, n_seqs]

        ggml_tensor * new_conv = ggml_view_3d(
                ctx0, bx, d_conv, C, n_seqs,
                bx->nb[1], bx->nb[2], (bx->ne[0] - d_conv) * bx->nb[0]);
        ggml_tensor * dst_slice = ggml_view_3d(
                ctx0, conv_state, d_conv, C, n_seqs,
                d_conv * sizeof(float), conv_state->nb[1],
                (kv_head * n_embd_r_total + off) * sizeof(float));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_conv, dst_slice));
        if (mctx_recr->spec_rows_active(ubatch) && n_seqs == 1 && n_seq_tokens >= 2) {
            const int64_t srow0 = mctx_recr->get_spec_row_base_for_cell(kv_head);
            if (srow0 >= 0) {
                for (int64_t t = 0; t + 1 < n_seq_tokens; ++t) {
                    ggml_tensor * snap = ggml_view_2d(
                            ctx0, bx, d_conv, C, bx->nb[1], (size_t) (t + 1) * bx->nb[0]);
                    ggml_tensor * snap_dst = ggml_view_2d(
                            ctx0, conv_state, d_conv, C, d_conv * sizeof(float),
                            (size_t) ((srow0 + t) * n_embd_r_total + off) * sizeof(float));
                    ggml_build_forward_expand(gf, ggml_cpy(ctx0, snap, snap_dst));
                }
            }
        }

        ggml_tensor * conv_out = ggml_ssm_conv(ctx0, bx, conv_w); // [C, n_seq_tokens, n_seqs]
        conv_out = ggml_reshape_2d(ctx0, conv_out, C, n_tokens);
        ggml_tensor * res_out = ggml_scale(ctx0, ggml_add(ctx0, conv_out, x), 1.0f / sqrtf(float(sconv_k + 1)));
        ggml_build_forward_expand(gf, res_out);
        return res_out;
    };

    // Helper: dynamic causal ShortConv (used for Full K/V)
    auto build_dynamic_sconv = [&](ggml_tensor * x,
                                   ggml_tensor * dyn_inp,
                                   ggml_tensor * static_w,
                                   ggml_tensor * weight_proj,
                                   int64_t nh_kv,
                                   int64_t hd,
                                   ggml_tensor * conv_rs,
                                   ggml_tensor * conv_state,
                                   uint32_t kv_head,
                                   int64_t off) -> ggml_tensor * {
        // dyn_w: [sconv_k, nh_kv, n_tokens] (lag 0 = current token)
        // Expand dyn_w before the conv subgraph so CUDA/HIP can fuse state update + 4-lag dynamic conv + residual scale.
        ggml_tensor * dyn_w = ggml_reshape_3d(ctx0, build_lora_mm(weight_proj, dyn_inp), sconv_k, nh_kv, n_tokens);
        ggml_build_forward_expand(gf, dyn_w);

        const int64_t C = nh_kv * hd;
        ggml_tensor * x_3d = ggml_reshape_3d(ctx0, x, C, n_seq_tokens, n_seqs);
        ggml_tensor * x_T  = ggml_transpose(ctx0, x_3d); // [n_seq_tokens, C, n_seqs]

        ggml_tensor * conv_prev = ggml_view_3d(
                ctx0, conv_rs, d_conv, C, n_seqs,
                d_conv * sizeof(float), conv_rs->nb[1], off * sizeof(float));
        ggml_tensor * bx = ggml_concat(ctx0, conv_prev, x_T, 0); // [d_conv + n_seq_tokens, C, n_seqs]

        ggml_tensor * new_conv = ggml_view_3d(
                ctx0, bx, d_conv, C, n_seqs,
                bx->nb[1], bx->nb[2], (bx->ne[0] - d_conv) * bx->nb[0]);
        ggml_tensor * dst_slice = ggml_view_3d(
                ctx0, conv_state, d_conv, C, n_seqs,
                d_conv * sizeof(float), conv_state->nb[1],
                (kv_head * n_embd_r_total + off) * sizeof(float));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_conv, dst_slice));
        if (mctx_recr->spec_rows_active(ubatch) && n_seqs == 1 && n_seq_tokens >= 2) {
            const int64_t srow0 = mctx_recr->get_spec_row_base_for_cell(kv_head);
            if (srow0 >= 0) {
                for (int64_t t = 0; t + 1 < n_seq_tokens; ++t) {
                    ggml_tensor * snap = ggml_view_2d(
                            ctx0, bx, d_conv, C, bx->nb[1], (size_t) (t + 1) * bx->nb[0]);
                    ggml_tensor * snap_dst = ggml_view_2d(
                            ctx0, conv_state, d_conv, C, d_conv * sizeof(float),
                            (size_t) ((srow0 + t) * n_embd_r_total + off) * sizeof(float));
                    ggml_build_forward_expand(gf, ggml_cpy(ctx0, snap, snap_dst));
                }
            }
        }

        ggml_tensor * acc = nullptr;
        for (int64_t lag = 0; lag < sconv_k; ++lag) {
            ggml_tensor * x_lag_T = ggml_view_3d(
                    ctx0, bx, n_seq_tokens, C, n_seqs,
                    bx->nb[1], bx->nb[2], (d_conv - lag) * bx->nb[0]);
            ggml_tensor * x_lag = ggml_cont(ctx0, ggml_transpose(ctx0, x_lag_T)); // [C, n_seq_tokens, n_seqs]
            ggml_tensor * x_lag_h = ggml_reshape_3d(ctx0, x_lag, hd, nh_kv, n_tokens);

            ggml_tensor * w_stat = ggml_reshape_2d(
                    ctx0, ggml_view_1d(ctx0, static_w, C, lag * static_w->nb[1]), hd, nh_kv);
            ggml_tensor * w_dyn = ggml_cont(
                    ctx0, ggml_view_3d(ctx0, dyn_w, 1, nh_kv, n_tokens, dyn_w->nb[1], dyn_w->nb[2], lag * dyn_w->nb[0]));

            ggml_tensor * term = (n_tokens == 1)
                    ? ggml_mul(ctx0, x_lag_h, ggml_add(ctx0, ggml_reshape_3d(ctx0, w_stat, hd, nh_kv, 1), w_dyn))
                    : ggml_add(ctx0, ggml_mul(ctx0, x_lag_h, w_stat), ggml_mul(ctx0, x_lag_h, w_dyn));
            acc = (acc == nullptr) ? term : ggml_add(ctx0, acc, term);
        }

        acc = ggml_reshape_2d(ctx0, acc, C, n_tokens);
        ggml_tensor * res_out = ggml_scale(ctx0, ggml_add(ctx0, acc, x), 1.0f / sqrtf(float(2 * sconv_k + 1)));
        ggml_build_forward_expand(gf, res_out);
        return res_out;
    };

    // Hoist 4D reshapes of rel_valid_base / rel_valid_swa once per graph so the backend scheduler
    // sees 1 input per cache type instead of 48 duplicate reshaped host views.
    ggml_tensor * rv_4d_base_cached = nullptr;
    ggml_tensor * rv_4d_swa_cached  = nullptr;

    // Helper: run one physical layer `il` using cache slot `cache_il`, optional loop pass index
    // (`pass >= 0` for looped layers, `-1` for non-loop layers), and optional 4-message slice
    // (`all_messages` at offset `msg_q0`, or nullptr). Updates `block_norms_vec` and `blocks_norm`
    // in place at block boundaries so the boundary RMSNorm + concat is performed once instead of twice.
    auto build_decoder_layer = [&](int il,
                                   int cache_il,
                                   int pass,
                                   ggml_tensor * hidden_states,
                                   std::vector<ggml_tensor *> & block_norms_vec,
                                   ggml_tensor * & blocks_norm,
                                   ggml_tensor * all_messages,
                                   int64_t msg_q0) -> ggml_tensor * {
        const auto & layer = model.layers[il];
        const auto & ink   = layer.inkling;
        const bool is_sliding        = hparams.is_swa(il);
        const bool is_block_boundary = (il % (int) hparams.inkling_attn_res_block_size) == 0;
        const int64_t nh    = hparams.n_head(il);
        const int64_t nh_kv = hparams.n_head_kv(il);
        const int64_t hd    = hparams.n_embd_head_k_l(il);
        const int64_t d_kv  = nh_kv * hd;

        // Load recurrent conv state buffer for this cache slot once (sees speculative snapshot rows when n_spec > 0)
        const uint32_t kv_head   = mctx_recr->get_head();
        ggml_tensor * conv_state = mctx_recr->get_r_l(cache_il);
        ggml_tensor * conv_rs    = build_rs(inp_recr, conv_state, (int32_t) n_embd_r_total, (int32_t) n_seqs);

        ggml_tensor * block_residual = hidden_states;

        ggml_tensor * q_h = nullptr;
        ggml_tensor * k_h = nullptr;
        ggml_tensor * v_h = nullptr;
        ggml_tensor * mlp_msg = nullptr;

        if (is_sliding) {
            ggml_tensor * h_in = hidden_states;
            if (ink.attn_res_q != nullptr) {
                h_in = extract_res_q(build_attn_res(blocks_norm, hidden_states, ink.attn_res_q, 1), 0, 1);
            }
            if (all_messages == nullptr) {
                q_h = build_norm(h_in, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
                ggml_build_forward_expand(gf, q_h);
                k_h = q_h;
                v_h = q_h;
            } else {
                const int64_t n_msg_q = all_messages->ne[1];
                ggml_tensor * q_msg = extract_res_q(all_messages, msg_q0 + 0, n_msg_q);
                ggml_tensor * k_msg = extract_res_q(all_messages, msg_q0 + 1, n_msg_q);
                ggml_tensor * v_msg = extract_res_q(all_messages, msg_q0 + 2, n_msg_q);
                mlp_msg             = extract_res_q(all_messages, msg_q0 + 3, n_msg_q);
                q_h = build_norm(build_msg_gate(h_in, q_msg, ink.loop_q_down, ink.loop_q_fg, ink.loop_q_mg),
                                 layer.attn_norm, nullptr, LLM_NORM_RMS, il);
                k_h = build_norm(build_msg_gate(h_in, k_msg, ink.loop_k_down, ink.loop_k_fg, ink.loop_k_mg),
                                 layer.attn_norm, nullptr, LLM_NORM_RMS, il);
                v_h = build_norm(build_msg_gate(h_in, v_msg, ink.loop_v_down, ink.loop_v_fg, ink.loop_v_mg),
                                 layer.attn_norm, nullptr, LLM_NORM_RMS, il);
            }
        } else {
            ggml_tensor * q_pre = hidden_states;
            ggml_tensor * k_pre = hidden_states;
            ggml_tensor * v_pre = hidden_states;
            if (ink.attn_res_q != nullptr) {
                ggml_tensor * res3 = build_attn_res(blocks_norm, hidden_states, ink.attn_res_q, 3);
                q_pre = extract_res_q(res3, 0, 3);
                k_pre = extract_res_q(res3, 1, 3);
                v_pre = extract_res_q(res3, 2, 3);
            }
            if (all_messages != nullptr) {
                const int64_t n_msg_q = all_messages->ne[1];
                ggml_tensor * q_msg = extract_res_q(all_messages, msg_q0 + 0, n_msg_q);
                ggml_tensor * k_msg = extract_res_q(all_messages, msg_q0 + 1, n_msg_q);
                ggml_tensor * v_msg = extract_res_q(all_messages, msg_q0 + 2, n_msg_q);
                mlp_msg             = extract_res_q(all_messages, msg_q0 + 3, n_msg_q);
                q_pre = build_msg_gate(q_pre, q_msg, ink.loop_q_down, ink.loop_q_fg, ink.loop_q_mg);
                k_pre = build_msg_gate(k_pre, k_msg, ink.loop_k_down, ink.loop_k_fg, ink.loop_k_mg);
                v_pre = build_msg_gate(v_pre, v_msg, ink.loop_v_down, ink.loop_v_fg, ink.loop_v_mg);
            }
            q_h = build_norm(q_pre, ink.q_in_norm, nullptr, LLM_NORM_RMS, il);
            k_h = build_norm(k_pre, ink.k_in_norm, nullptr, LLM_NORM_RMS, il);
            v_h = build_norm(v_pre, ink.v_in_norm, nullptr, LLM_NORM_RMS, il);
        }

        // Group all projections sharing q_h consecutively so CUDA/HIP fuses them into 1 multi-output matvec
        // (5 projections on pass-0 sliding: wq + rel_linear + sink_proj + wk + wv; 3 projections otherwise).
        ggml_tensor * Qlin     = build_lora_mm(layer.wq, q_h);
        ggml_tensor * rel_lin  = build_lora_mm(ink.rel_linear, q_h);
        ggml_tensor * sink_raw = build_lora_mm(ink.sink_proj, q_h); // [nh, n_tokens]
        ggml_build_forward_expand(gf, Qlin);
        ggml_build_forward_expand(gf, rel_lin);
        ggml_build_forward_expand(gf, sink_raw);
        ggml_tensor * Klin = nullptr;
        ggml_tensor * Vlin = nullptr;
        if (k_h == q_h && v_h == q_h) {
            Klin = build_lora_mm(layer.wk, q_h);
            Vlin = build_lora_mm(layer.wv, q_h);
            ggml_build_forward_expand(gf, Klin);
            ggml_build_forward_expand(gf, Vlin);
        }

        // K & V ShortConvs first (static on Sliding, dynamic on Full) so all 4 post-projection
        // preps (Q, rel_states, K->cache, V->cache) sit consecutively for 1-kernel bs=1 fusion.
        if (Klin == nullptr) {
            Klin = build_lora_mm(layer.wk, k_h);
        }
        ggml_tensor * Kconv = is_sliding
                ? build_static_sconv(Klin, ink.k_sconv, conv_rs, conv_state, kv_head, off_k_sconv, d_kv)
                : build_dynamic_sconv(Klin, k_h, ink.k_dsconv, ink.k_dsconv_proj, nh_kv, hd, conv_rs, conv_state, kv_head, off_k_sconv);
        if (Vlin == nullptr) {
            Vlin = build_lora_mm(layer.wv, v_h);
        }
        ggml_tensor * Vconv = is_sliding
                ? build_static_sconv(Vlin, ink.v_sconv, conv_rs, conv_state, kv_head, off_v_sconv, d_kv)
                : build_dynamic_sconv(Vlin, v_h, ink.v_dsconv, ink.v_dsconv_proj, nh_kv, hd, conv_rs, conv_state, kv_head, off_v_sconv);
        ggml_build_forward_expand(gf, Kconv);
        ggml_build_forward_expand(gf, Vconv);

        // Select KV cache slot indices and mask for this layer
        const llama_kv_cache_context * mctx_kv = (use_iswa && is_sliding) ? mctx_swa : mctx_base;
        ggml_tensor * k_idxs = nullptr;
        ggml_tensor * v_idxs = nullptr;
        ggml_tensor * kq_mask = nullptr;
        if (use_iswa) {
            auto * inp_a = inp_hybrid_iswa->get_attn();
            k_idxs  = is_sliding ? inp_a->get_k_idxs_swa() : inp_a->get_k_idxs();
            v_idxs  = is_sliding ? inp_a->get_v_idxs_swa() : inp_a->get_v_idxs();
            kq_mask = is_sliding ? inp_a->self_attn_mask_swa.raw : inp_a->self_attn_mask.raw;
        } else {
            auto * inp_a = inp_hybrid_flat->get_attn();
            k_idxs  = inp_a->get_k_idxs();
            v_idxs  = inp_a->get_v_idxs();
            kq_mask = inp_a->self_attn_mask.raw;
        }

        // Consecutive Q / rel_states / K->cache / V->cache preps (fused into 1 kernel at bs=1)
        ggml_tensor * Qcur = ggml_reshape_3d(ctx0, Qlin, hd, nh, n_tokens);
        Qcur = build_l2_clip(ggml_mul(ctx0, Qcur, ink.q_scale), hparams.inkling_qk_l2_clip);
        if (!is_sliding) {
            Qcur = ggml_mul(ctx0, Qcur, inp_ink->log_scale);
        }
        cb(Qcur, "Qcur", il);

        ggml_tensor * rel_states = ggml_reshape_3d(ctx0, rel_lin, d_rel, nh, n_tokens);
        rel_states = build_l2_clip(ggml_mul(ctx0, rel_states, ink.rel_scale), hparams.inkling_rel_l2_clip);
        if (!is_sliding) {
            rel_states = ggml_mul(ctx0, rel_states, inp_ink->log_scale);
        }

        ggml_tensor * Kcur = build_l2_clip(ggml_reshape_3d(ctx0, Kconv, hd, nh_kv, n_tokens), hparams.inkling_qk_l2_clip);
        cb(Kcur, "Kcur", il);
        ggml_tensor * k_written = mctx_kv->cpy_k(ctx0, Kcur, k_idxs, cache_il);

        ggml_tensor * Vcur = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, Vconv, hd, nh_kv, n_tokens), norm_rms_eps);
        cb(Vcur, "Vcur", il);
        ggml_tensor * v_written = mctx_kv->cpy_v(ctx0, Vcur, v_idxs, cache_il);

        ggml_build_forward_expand(gf, Qcur);
        ggml_build_forward_expand(gf, rel_states);
        ggml_build_forward_expand(gf, k_written);
        ggml_build_forward_expand(gf, v_written);

        ggml_tensor * K_cache = mctx_kv->get_k(ctx0, cache_il, k_written); // [hd, nh_kv, n_kv, n_stream]
        ggml_tensor * V_cache = mctx_kv->get_v(ctx0, cache_il, v_written); // [n_kv, nh_kv, hd, n_stream] (v_trans=true)
        const int64_t n_kv     = K_cache->ne[2];
        const int64_t n_stream = K_cache->ne[3];
        const int64_t n_tps    = n_tokens / n_stream;
        GGML_ASSERT(n_tokens % n_stream == 0);

        ggml_tensor * Q_4d = ggml_view_4d(
                ctx0, Qcur, hd, nh, n_tps, n_stream,
                Qcur->nb[1], Qcur->nb[2], Qcur->nb[3] / n_stream, 0);
        const bool v_trans = V_cache->nb[1] > V_cache->nb[2];
        ggml_tensor * Q_p = ggml_permute(ctx0, Q_4d,    0, 2, 1, 3); // [hd, n_tps, nh, n_stream]
        ggml_tensor * K_p = ggml_permute(ctx0, K_cache, 0, 2, 1, 3); // [hd, n_kv,  nh_kv, n_stream]
        ggml_tensor * V_p = ggml_permute(ctx0, V_cache, 0, 2, 1, 3); // [n_kv, hd,  nh_kv, n_stream] (if v_trans)

        ggml_tensor * rel_idx   = (use_iswa && is_sliding) ? inp_ink->rel_idx_swa   : inp_ink->rel_idx_base;
        ggml_tensor * rel_valid = (use_iswa && is_sliding) ? inp_ink->rel_valid_swa : inp_ink->rel_valid_base;
        ggml_tensor * & rv_cache = (use_iswa && is_sliding) ? rv_4d_swa_cached : rv_4d_base_cached;
        if (rv_cache == nullptr) {
            rv_cache = ggml_reshape_4d(ctx0, rel_valid, n_kv, n_tps, 1, n_stream);
            ggml_build_forward_expand(gf, rv_cache);
        }
        if (!v_trans) {
            V_p = ggml_cont(ctx0, ggml_transpose(ctx0, V_p));
        }
        ggml_build_forward_expand(gf, Q_p);
        ggml_build_forward_expand(gf, K_p);
        ggml_build_forward_expand(gf, V_p);
        ggml_build_forward_expand(gf, rel_states);
        ggml_build_forward_expand(gf, sink_raw);
        ggml_build_forward_expand(gf, kq_mask);

        ggml_tensor * kq_raw = ggml_mul_mat(ctx0, K_p, Q_p); // [n_kv, n_tps, nh, n_stream]
        ggml_prec_set_acc(kq_raw, GGML_PREC_F32);
        // rel_proj: [d_rel, rel_ext] -> rel_logits: [rel_ext, nh, n_tokens]
        ggml_tensor * rel_logits = ggml_mul_mat(ctx0, ink.rel_proj, rel_states);
        ggml_build_forward_expand(gf, kq_raw);
        ggml_build_forward_expand(gf, rel_logits);

        ggml_tensor * kq = ggml_scale(ctx0, kq_raw, 1.0f / sqrtf(float(hd)));
        ggml_tensor * rel_logits_t = ggml_cont(ctx0, ggml_transpose(ctx0, rel_logits));

        ggml_tensor * pb_raw  = ggml_get_rows(ctx0, rel_logits_t, rel_idx); // [nh, n_kv, n_tokens]
        ggml_tensor * pb_4d   = ggml_reshape_4d(ctx0, pb_raw, nh, n_kv, n_tps, n_stream);
        ggml_tensor * pb_perm = ggml_cont(ctx0, ggml_permute(ctx0, pb_4d, 2, 0, 1, 3)); // [n_kv, n_tps, nh, n_stream]
        ggml_tensor * pos_bias = ggml_mul(ctx0, pb_perm, rv_cache);

        kq = ggml_add(ctx0, kq, pos_bias);
        ggml_tensor * kq_mask_f32 = kq_mask->type == GGML_TYPE_F32 ? kq_mask : ggml_cast(ctx0, kq_mask, GGML_TYPE_F32);
        kq = ggml_add(ctx0, kq, kq_mask_f32);

        // Per-token attention sinks: softmax([kq, sink], dim=0)[..., :-1]
        ggml_tensor * sink_4d   = ggml_reshape_4d(ctx0, sink_raw, nh, 1, n_tps, n_stream);
        ggml_tensor * sink_perm = ggml_cont(ctx0, ggml_permute(ctx0, sink_4d, 2, 0, 1, 3)); // [1, n_tps, nh, n_stream]

        ggml_tensor * kq_ext    = ggml_concat(ctx0, kq, sink_perm, 0); // [n_kv + 1, n_tps, nh, n_stream]
        ggml_tensor * probs_ext = ggml_soft_max(ctx0, kq_ext);
        ggml_tensor * probs     = ggml_cont(ctx0, ggml_view_4d(
                ctx0, probs_ext, n_kv, n_tps, nh, n_stream,
                probs_ext->nb[1], probs_ext->nb[2], probs_ext->nb[3], 0));
        ggml_build_forward_expand(gf, probs);

        // Attention output: V @ probs
        ggml_tensor * kqv = ggml_mul_mat(ctx0, V_p, probs); // [hd, n_tps, nh, n_stream]
        ggml_tensor * attn_out = ggml_permute(ctx0, kqv, 0, 2, 1, 3);
        attn_out = ggml_cont_2d(ctx0, attn_out, hd * nh, n_tokens);
        ggml_build_forward_expand(gf, attn_out);

        // Sigmoid-gated output projection (expand attn_out first so CUDA/HIP fuses wqkv_gate + sigmoid + mul)
        ggml_tensor * o_gate_raw = build_lora_mm(layer.wqkv_gate, q_h);
        ggml_tensor * o_gate     = ggml_sigmoid(ctx0, o_gate_raw);
        ggml_tensor * attn_gated = ggml_mul(ctx0, attn_out, o_gate);
        ggml_build_forward_expand(gf, attn_gated);
        attn_out = build_lora_mm(layer.wo, attn_gated);
        cb(attn_out, "attn_out", il);

        // Post-attention ShortConv
        attn_out = build_static_sconv(attn_out, ink.post_attn_sconv, conv_rs, conv_state, kv_head, off_post_attn, n_embd);

        // Block-boundary residual update for MLP input (also persists into subsequent layers)
        ggml_tensor * residual = attn_out;
        if (is_block_boundary) {
            push_block_norm(block_norms_vec, blocks_norm, block_residual);
        } else {
            residual = ggml_add(ctx0, block_residual, attn_out);
            ggml_build_forward_expand(gf, residual);
        }

        // MLP BlockAttentionResidual (+ optional MLP MessageGate in passes >= 1)
        ggml_tensor * mlp_in = extract_res_q(build_attn_res(blocks_norm, residual, ink.mlp_res_q, 1), 0, 1);
        if (mlp_msg != nullptr) {
            mlp_in = build_msg_gate(mlp_in, mlp_msg, ink.loop_mlp_down, ink.loop_mlp_fg, ink.loop_mlp_mg);
        }

        // Optional per-pass CLDC diagonal scaling and bias on loop layers
        if (pass >= 0 && ink.loop_cldc_s != nullptr && pass < ink.loop_cldc_s->ne[1]) {
            ggml_tensor * s_p = ggml_view_1d(ctx0, ink.loop_cldc_s, n_embd, (size_t) pass * ink.loop_cldc_s->nb[1]);
            if (s_p->type != GGML_TYPE_F32) {
                s_p = ggml_cast(ctx0, s_p, GGML_TYPE_F32);
            }
            mlp_in = ggml_mul(ctx0, mlp_in, s_p);
        }
        if (pass >= 0 && ink.loop_cldc_b != nullptr && pass < ink.loop_cldc_b->ne[1]) {
            ggml_tensor * b_p = ggml_view_1d(ctx0, ink.loop_cldc_b, n_embd, (size_t) pass * ink.loop_cldc_b->nb[1]);
            if (b_p->type != GGML_TYPE_F32) {
                b_p = ggml_cast(ctx0, b_p, GGML_TYPE_F32);
            }
            mlp_in = ggml_add(ctx0, mlp_in, b_p);
        }

        // Post-attention RMSNorm + Sparse MoE (Softcapped SwiGLU via build_moe_ffn)
        ggml_tensor * mlp_norm = build_norm(mlp_in, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        ggml_tensor * mlp_out  = build_moe_ffn(
                mlp_norm,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                layer.ffn_exp_probs_b,
                n_expert, n_expert_used,
                LLM_FFN_SILU,
                /* norm_w  = */ true,
                /* w_scale = */ hparams.expert_weights_scale,
                LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,
                il);
        cb(mlp_out, "ffn_moe_out", il);
        ggml_build_forward_expand(gf, mlp_out);

        // Optional per-pass loop-specific tiny LoRA delta: delta = mul_mat(B_p, mul_mat(A_p, mlp_in))
        if (pass >= 0 && ink.loop_lora_a != nullptr && ink.loop_lora_b != nullptr &&
            pass < ink.loop_lora_a->ne[2] && pass < ink.loop_lora_b->ne[2]) {
            const int64_t lora_rank = ink.loop_lora_a->ne[1];
            ggml_tensor * a_p = ggml_view_2d(
                    ctx0, ink.loop_lora_a, n_embd, lora_rank,
                    ink.loop_lora_a->nb[1], (size_t) pass * ink.loop_lora_a->nb[2]);
            ggml_tensor * b_p = ggml_view_2d(
                    ctx0, ink.loop_lora_b, lora_rank, n_embd,
                    ink.loop_lora_b->nb[1], (size_t) pass * ink.loop_lora_b->nb[2]);
            ggml_tensor * lora_mid   = ggml_mul_mat(ctx0, a_p, mlp_in);
            ggml_tensor * lora_delta = ggml_mul_mat(ctx0, b_p, lora_mid);
            mlp_out = ggml_add(ctx0, mlp_out, lora_delta);
        }

        // Post-MLP ShortConv + residual
        mlp_out = build_static_sconv(mlp_out, ink.post_mlp_sconv, conv_rs, conv_state, kv_head, off_post_mlp, n_embd);
        ggml_tensor * out = ggml_add(ctx0, residual, mlp_out);
        ggml_build_forward_expand(gf, out);
        cb(out, "l_out", il);
        return out;
    };

    // Normed token embeddings
    ggml_tensor * hidden_states = build_inp_embd(model.tok_embd);
    hidden_states = build_norm(hidden_states, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
    cb(hidden_states, "inp_embd_norm", -1);
    ggml_build_forward_expand(gf, hidden_states);

    std::vector<ggml_tensor *> block_norms_vec;
    ggml_tensor * blocks_norm = nullptr;
    const int loop_start      = (int) hparams.inkling_loop_start;
    const int loop_end        = (int) hparams.inkling_loop_end;
    const int n_loop_layers   = loop_end - loop_start;
    const int n_loop_passes   = (int) hparams.inkling_loop_num_passes;

    // 1. Pre-loop layers [0, loop_start)
    for (int il = 0; il < loop_start; ++il) {
        hidden_states = build_decoder_layer(il, il, -1, hidden_states, block_norms_vec, blocks_norm, nullptr, 0);
    }

    ggml_tensor * pre_loop_hidden = hidden_states;
    std::vector<ggml_tensor *> pre_loop_blocks_vec = block_norms_vec;
    ggml_tensor * pre_loop_blocks_norm = blocks_norm;
    const size_t n_pre_loop_blocks = pre_loop_blocks_vec.size();

    // 2. First pass over loop layers [loop_start, loop_end)
    for (int il = loop_start; il < loop_end; ++il) {
        hidden_states = build_decoder_layer(il, il, 0, hidden_states, block_norms_vec, blocks_norm, nullptr, 0);
    }

    // 3. Subsequent loop passes [1, n_loop_passes)
    // Hoist all 4*n_loop_layers MessageAttentionResidual queries into 1 fused call per pass
    // since prev_blocks and prev_hidden are invariant across all layers in the pass.
    ggml_tensor * all_msg_q = (n_loop_passes > 1 && model.inkling_loop_msg_q != nullptr)
            ? ggml_reshape_2d(ctx0, model.inkling_loop_msg_q, n_embd, 4 * n_loop_layers)
            : nullptr;
    for (int pass = 1; pass < n_loop_passes; ++pass) {
        std::vector<ggml_tensor *> prev_blocks_vec;
        if (block_norms_vec.size() > n_pre_loop_blocks + 1) {
            prev_blocks_vec.assign(block_norms_vec.begin() + (ptrdiff_t) (n_pre_loop_blocks + 1), block_norms_vec.end());
        }
        ggml_tensor * prev_blocks_norm = concat_blocks_tree(prev_blocks_vec);
        ggml_tensor * prev_hidden      = hidden_states;
        ggml_tensor * all_messages     = build_attn_res(prev_blocks_norm, prev_hidden, all_msg_q, 4 * n_loop_layers);

        hidden_states   = pre_loop_hidden;
        block_norms_vec = pre_loop_blocks_vec;
        blocks_norm     = pre_loop_blocks_norm;

        const int cache_offset = (int) n_layer + (pass - 1) * n_loop_layers - loop_start;
        for (int li = 0; li < n_loop_layers; ++li) {
            const int il = loop_start + li;
            hidden_states = build_decoder_layer(il, il + cache_offset, pass, hidden_states, block_norms_vec, blocks_norm, all_messages, 4 * li);
        }
    }

    // 4. Post-loop layers [loop_end, n_layer)
    for (int il = loop_end; il < n_layer; ++il) {
        hidden_states = build_decoder_layer(il, il, -1, hidden_states, block_norms_vec, blocks_norm, nullptr, 0);
    }

    // Final BlockAttentionResidual + output RMSNorm + lm_head + logit softcapping
    ggml_tensor * cur = extract_res_q(build_attn_res(blocks_norm, hidden_states, model.inkling_final_res_q, 1), 0, 1);

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    if (hparams.f_final_logit_softcapping > 0.0f) {
        const float cap = hparams.f_final_logit_softcapping;
        cur = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f / cap)), cap);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
