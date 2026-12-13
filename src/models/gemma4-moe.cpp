#include "models.h"

#include <cmath>

ggml_tensor * llm_build_gemma4_moe::get_per_layer_inputs() {
    auto inp = std::make_unique<llm_graph_input_embd>(n_embd);

    // AN IMAGE CHUNK HAS NO TOKEN IDS. See gemma4-iswa.cpp for the crash this
    // guard replaces: an embedding batch (ubatch.token == nullptr) used to
    // abort the process inside mtmd_helper_decode_image_chunk. Same resolution
    // as gemma3n-iswa: take the PADDING token's per-layer row and broadcast it.
    if (!ubatch.token) {
        const int64_t embd_size = model.tok_embd_per_layer->ne[0];  // n_embd_ple * n_layer
        ggml_tensor * padding = ggml_view_1d(ctx0, model.tok_embd_per_layer, embd_size, 0);
        ggml_tensor * vis = ggml_cast(ctx0, padding, GGML_TYPE_F32);
        vis = ggml_reshape_3d(ctx0, vis, n_embd_ple, n_layer, 1);
        cb(vis, "inp_per_layer_vision", -1);
        return vis;
    }

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
    ggml_set_input(inp->tokens);
    res->t_inp_tokens = inp->tokens;

    ggml_tensor * inp_per_layer = ggml_get_rows(ctx0, model.tok_embd_per_layer, inp->tokens);
    inp_per_layer = ggml_reshape_3d(ctx0, inp_per_layer, n_embd_ple, n_layer, n_tokens);
    inp_per_layer = ggml_scale(ctx0, inp_per_layer, sqrtf((float) n_embd_ple));
    cb(inp_per_layer, "inp_per_layer_selected", -1);

    res->add_input(std::move(inp));

    return inp_per_layer;
}

ggml_tensor * llm_build_gemma4_moe::project_per_layer_inputs(ggml_tensor * inputs_embeds, ggml_tensor * inp_per_layer) {
    const float per_layer_projection_scale = 1.0f / sqrtf((float) n_embd);
    const float per_layer_input_scale      = 1.0f / sqrtf(2.0f);

    ggml_tensor * per_layer_proj = ggml_mul_mat(ctx0, model.per_layer_model_proj, inputs_embeds);
    per_layer_proj = ggml_scale(ctx0, per_layer_proj, per_layer_projection_scale);
    per_layer_proj = ggml_reshape_3d(ctx0, per_layer_proj, n_embd_ple, n_layer, n_tokens);
    per_layer_proj = build_norm(per_layer_proj, model.per_layer_proj_norm, nullptr, LLM_NORM_RMS, -1);
    cb(per_layer_proj, "per_layer_proj", -1);

    inp_per_layer = ggml_add(ctx0, per_layer_proj, inp_per_layer);
    inp_per_layer = ggml_scale(ctx0, inp_per_layer, per_layer_input_scale);
    cb(inp_per_layer, "inp_per_layer", -1);

    return ggml_cont(ctx0, ggml_permute(ctx0, inp_per_layer, 0, 2, 1, 3));
}

ggml_tensor * llm_build_gemma4_moe::build_scaled_moe_ffn(
        ggml_tensor * cur,
        ggml_tensor * logits,
        ggml_tensor * gate_up_exps,
        const llama_layer & layer,
        int il) {
    const int64_t n_embd_cur = cur->ne[0];
    // Use the live token count from the tensors, not the n_tokens member: on the
    // last layer inp_out_ids reduces the token dim to n_outputs, so the member is stale.
    const int64_t n_tok = cur->ne[1];

    ggml_tensor * probs = ggml_soft_max(ctx0, logits);
    cb(probs, "ffn_moe_probs", il);

    ggml_tensor * selected_experts = ggml_argsort_top_k(ctx0, probs, n_expert_used);
    cb(selected_experts->src[0], "ffn_moe_argsort", il);
    cb(selected_experts, "ffn_moe_topk", il);

    if (cparams.track_expert_usage) {
        res->t_moe_topk[il] = selected_experts;
    }

    probs = ggml_reshape_3d(ctx0, probs, 1, n_expert, n_tok);

    ggml_tensor * weights = ggml_get_rows(ctx0, probs, selected_experts);
    cb(weights, "ffn_moe_weights", il);

    ggml_build_forward_expand(gf, weights);

    cur = ggml_reshape_3d(ctx0, cur, n_embd_cur, 1, n_tok);

    // Single matmul on the CONTIGUOUS fused gate+up expert weights, then split the
    // f32 result with ggml_geglu (gelu(first half = gate) * second half = up).
    // Splitting the quantized weight into gate/up VIEWS and running two mul_mat_id
    // is computed incorrectly by ggml-vulkan (garbage), while a matmul on the
    // contiguous fused tensor is correct across backends.
    cur = build_lora_mm_id(gate_up_exps, cur, selected_experts); // [2*n_ff_exp, n_expert_used, n_tokens]
    cb(cur, "ffn_moe_gate_up", il);
    cur = ggml_geglu(ctx0, cur);                                 // [n_ff_exp, n_expert_used, n_tokens]
    cb(cur, "ffn_moe_geglu", il);

    ggml_tensor * experts = build_lora_mm_id(layer.ffn_down_exps, cur, selected_experts);
    cb(experts, "ffn_moe_down", il);

    // Per-expert output scale. The scale table is token-independent ([n_expert]), but
    // gather it the SAME batched way build_moe_ffn gathers expert weights — broadcast to
    // [1, n_expert, n_tokens] then batched get_rows (a->ne[2]==selected->ne[1]==n_tokens).
    // The previous flatten-then-get_rows form is computed incorrectly by ggml-vulkan.
    const int64_t n_sel_tok = selected_experts->ne[1]; // actual tokens this ubatch
    ggml_tensor * down_scales = ggml_reshape_3d(ctx0, layer.ffn_down_exps_s, 1, n_expert, 1);
    down_scales = ggml_repeat_4d(ctx0, down_scales, 1, n_expert, n_sel_tok, 1); // [1, n_expert, n_tokens]
    down_scales = ggml_get_rows(ctx0, down_scales, selected_experts);           // [1, n_expert_used, n_tokens]
    experts = ggml_mul(ctx0, experts, down_scales);
    cb(experts, "ffn_moe_down_s", il);

    experts = ggml_mul(ctx0, experts, weights);
    cb(experts, "ffn_moe_weighted", il);

    ggml_tensor * cur_experts[LLAMA_MAX_EXPERTS] = { nullptr };

    GGML_ASSERT(n_expert_used > 0);

    for (uint32_t i = 0; i < hparams.n_expert_used; ++i) {
        cur_experts[i] = ggml_view_2d(ctx0, experts, n_embd_cur, n_tok, experts->nb[2], i * experts->nb[1]);
        ggml_build_forward_expand(gf, cur_experts[i]);
    }

    ggml_tensor * moe_out = cur_experts[0];
    for (uint32_t i = 1; i < hparams.n_expert_used; ++i) {
        moe_out = ggml_add(ctx0, moe_out, cur_experts[i]);
    }

    if (hparams.n_expert_used == 1) {
        moe_out = ggml_cont(ctx0, moe_out);
    }

    cb(moe_out, "ffn_moe_out", il);

    return moe_out;
}

llm_build_gemma4_moe::llm_build_gemma4_moe(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params),
    model(model),
    n_embd_ple(model.hparams.n_embd_altup) {
    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);
    inpL = ggml_scale(ctx0, inpL, ubatch.token ? sqrtf((float) n_embd) : 1.0f);
    cb(inpL, "inp_scaled", -1);

    ggml_tensor * inp_pos = build_inp_pos();
    auto * inp_attn = build_attn_inp_kv_iswa();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    ggml_tensor * inp_per_layer = nullptr;
    if (n_embd_ple > 0 && model.tok_embd_per_layer) {
        inp_per_layer = project_per_layer_inputs(inpL, get_per_layer_inputs());
    }

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        const bool is_swa_l = hparams.is_swa(il);
        const int64_t n_embd_head_k_l = is_swa_l && hparams.n_embd_head_k_swa > 0 ? hparams.n_embd_head_k_swa : hparams.n_embd_head_k;
        const int64_t n_embd_head_v_l = is_swa_l && hparams.n_embd_head_v_swa > 0 ? hparams.n_embd_head_v_swa : hparams.n_embd_head_v;
        const int64_t n_rot_l         = is_swa_l && hparams.n_rot_swa > 0         ? hparams.n_rot_swa         : n_rot;

        const int64_t n_head_l    = hparams.n_head(il);
        const int64_t n_head_kv_l = hparams.n_head_kv(il);

        const float freq_base_l  = model.get_rope_freq_base(cparams, il);
        const float freq_scale_l = model.get_rope_freq_scale(cparams, il);

        cur = build_norm(inpL, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        ggml_tensor * rope_ff = is_swa_l ? nullptr : layer.rope_freqs;

        ggml_tensor * Qcur = build_lora_mm(layer.wq, cur);
        cb(Qcur, "Qcur", il);
        Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head_k_l, n_head_l, n_tokens);
        Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
        cb(Qcur, "Qcur_normed", il);
        Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, rope_ff,
                n_rot_l, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                ext_factor, attn_factor, beta_fast, beta_slow);
        cb(Qcur, "Qcur_pos", il);

        if (hparams.has_kv(il)) {
            ggml_tensor * Kcur = build_lora_mm(layer.wk, cur);
            cb(Kcur, "Kcur", il);

            ggml_tensor * Vcur = build_lora_mm(layer.wv ? layer.wv : layer.wk, cur);
            cb(Vcur, "Vcur", il);

            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head_k_l, n_head_kv_l, n_tokens);
            const int64_t v_head_dim = layer.wv ? n_embd_head_v_l : n_embd_head_k_l;
            Vcur = ggml_reshape_3d(ctx0, Vcur, v_head_dim, n_head_kv_l, n_tokens);

            Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
            Vcur = ggml_rms_norm(ctx0, Vcur, hparams.f_norm_rms_eps);
            cb(Kcur, "Kcur_normed", il);
            cb(Vcur, "Vcur_normed", il);

            Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, rope_ff,
                    n_rot_l, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                    ext_factor, attn_factor, beta_fast, beta_slow);
            cb(Kcur, "Kcur_pos", il);

            cur = build_attn(inp_attn, layer.wo, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr,
                    hparams.f_attention_scale, il);
        } else {
            cur = build_attn(inp_attn, layer.wo, nullptr,
                    Qcur, nullptr, nullptr, nullptr, nullptr, nullptr,
                    hparams.f_attention_scale, il);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur  = ggml_get_rows(ctx0, cur,  inp_out_ids);
            inpL = ggml_get_rows(ctx0, inpL, inp_out_ids);
        }

        cur = build_norm(cur, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_post_norm", il);

        ggml_tensor * attn_out = ggml_add(ctx0, cur, inpL);
        cb(attn_out, "attn_out", il);

        ggml_tensor * cur_mlp = build_norm(attn_out, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur_mlp, "ffn_norm_1", il);

        cur_mlp = build_ffn(cur_mlp,
                layer.ffn_up,   nullptr, nullptr,
                layer.ffn_gate, nullptr, nullptr,
                layer.ffn_down, nullptr, nullptr,
                nullptr,
                LLM_FFN_GELU, LLM_FFN_PAR, il);
        cur_mlp = build_norm(cur_mlp, layer.ffn_post_norm_1, nullptr, LLM_NORM_RMS, il);
        cb(cur_mlp, "ffn_mlp", il);

        ggml_tensor * cur_moe = build_norm(attn_out, layer.ffn_pre_norm_2, nullptr, LLM_NORM_RMS, il);
        cb(cur_moe, "ffn_norm_2", il);

        ggml_tensor * tmp = ggml_rms_norm(ctx0, attn_out, hparams.f_norm_rms_eps);
        tmp = ggml_scale(ctx0, tmp, 1.0f / sqrtf((float) n_embd));
        tmp = ggml_mul(ctx0, tmp, layer.ffn_gate_inp_s);
        ggml_tensor * logits = build_lora_mm(layer.ffn_gate_inp, tmp);
        cb(logits, "ffn_moe_logits", il);

        cur_moe = build_scaled_moe_ffn(cur_moe, logits, layer.ffn_gate_up_exps, layer, il);
        cur_moe = build_norm(cur_moe, layer.ffn_post_norm_2, nullptr, LLM_NORM_RMS, il);
        cb(cur_moe, "ffn_moe", il);

        cur = ggml_add(ctx0, cur_mlp, cur_moe);
        cb(cur, "ffn_moe_combined", il);

        cur = build_norm(cur, layer.ffn_post_norm, nullptr, LLM_NORM_RMS, -1);
        cb(cur, "ffn_post_norm", il);

        cur = ggml_add(ctx0, cur, attn_out);

        if (inp_per_layer && layer.per_layer_inp_gate) {
            ggml_tensor * pe_in = cur;
            cb(cur, "pe_in", il);

            cur = build_lora_mm(layer.per_layer_inp_gate, cur);
            cur = ggml_gelu(ctx0, cur);

            ggml_tensor * inp_this_layer = ggml_view_2d(ctx0, inp_per_layer,
                    n_embd_ple, n_tokens,
                    ggml_row_size(inp_per_layer->type, n_embd_ple),
                    il * n_embd_ple * n_tokens * ggml_element_size(inp_per_layer));

            if (il == n_layer - 1 && inp_out_ids) {
                inp_this_layer = ggml_get_rows(ctx0, inp_this_layer, inp_out_ids);
            }

            cur = ggml_mul(ctx0, cur, inp_this_layer);
            cur = build_lora_mm(layer.per_layer_proj, cur);
            cur = build_norm(cur, layer.per_layer_post_norm, nullptr, LLM_NORM_RMS, il);
            cb(cur, "per_layer_embd_out", il);

            cur = ggml_add(ctx0, pe_in, cur);
        }

        if (layer.layer_out_scale) {
            cur = ggml_mul(ctx0, cur, layer.layer_out_scale);
            cb(cur, "out_scaled", il);
        }

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        if (il == (int) (n_layer / 4)) {
            res->t_embd_raw = cur;
        }

        inpL = cur;
    }

    cur = build_norm(inpL, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);

    if (hparams.f_final_logit_softcapping) {
        cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_final_logit_softcapping);
        cur = ggml_tanh(ctx0, cur);
        cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
