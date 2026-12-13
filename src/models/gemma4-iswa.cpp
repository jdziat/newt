#include "models.h"

#include <cmath>

// PLE helper: get per-layer token embeddings [n_embd_ple, n_layer, n_tokens]
ggml_tensor * llm_build_gemma4_iswa::get_per_layer_inputs() {
    auto inp = std::make_unique<llm_graph_input_embd>(n_embd);

    ggml_tensor * inp_per_layer;

    // AN IMAGE CHUNK HAS NO TOKEN IDS, AND THIS USED TO ABORT ON ONE.
    //
    // The PLE table is indexed by token id, so `GGML_ASSERT(ubatch.token)` was
    // here with the comment "gemma4 is text-only". It is not: the E4B carries a
    // vision tower, and mtmd decodes an image as an EMBEDDING batch with
    // ubatch.token == nullptr. Observed on CUDA: the
    // chat rendered one picture, the next turn replayed it, and the child died
    // with "gemma4-iswa.cpp:11: GGML_ASSERT(ubatch.token) failed" inside
    // mtmd_helper_decode_image_chunk. The router reloaded the model, the user
    // waited ~20 s, asked again, and it died again, which is what "renders one
    // image then stalls" was.
    //
    // Same resolution as gemma3n-iswa, which has the identical PLE structure:
    // an embedding batch takes the PADDING token's per-layer row, broadcast
    // over the chunk's tokens.
    if (!ubatch.token) {
        const int64_t embd_size = model.tok_embd_per_layer->ne[0];  // n_embd_ple * n_layer

        ggml_tensor * padding = ggml_view_1d(ctx0, model.tok_embd_per_layer, embd_size, 0);
        inp_per_layer = ggml_cast(ctx0, padding, GGML_TYPE_F32);
        inp_per_layer = ggml_reshape_3d(ctx0, inp_per_layer, n_embd_ple, n_layer, 1);
        cb(inp_per_layer, "inp_per_layer_vision", -1);

        return inp_per_layer;
    }

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
    ggml_set_input(inp->tokens);
    res->t_inp_tokens = inp->tokens;

    inp_per_layer = ggml_get_rows(ctx0, model.tok_embd_per_layer, inp->tokens);
    inp_per_layer = ggml_reshape_3d(ctx0, inp_per_layer, n_embd_ple, n_layer, n_tokens);
    inp_per_layer = ggml_scale(ctx0, inp_per_layer, sqrtf((float) n_embd_ple));
    cb(inp_per_layer, "inp_per_layer_selected", -1);

    res->add_input(std::move(inp));

    return inp_per_layer;
}

// PLE helper: project per-layer inputs → [n_embd_ple, n_tokens, n_layer]
ggml_tensor * llm_build_gemma4_iswa::project_per_layer_inputs(ggml_tensor * inputs_embeds, ggml_tensor * inp_per_layer) {
    const float per_layer_projection_scale = 1.0f / sqrtf((float) n_embd);
    const float per_layer_input_scale      = 1.0f / sqrtf(2.0f);

    // project main embeddings into PLE space
    ggml_tensor * per_layer_proj = ggml_mul_mat(ctx0, model.per_layer_model_proj, inputs_embeds);
    per_layer_proj               = ggml_scale(ctx0, per_layer_proj, per_layer_projection_scale);
    per_layer_proj               = ggml_reshape_3d(ctx0, per_layer_proj, n_embd_ple, n_layer, n_tokens);
    per_layer_proj               = build_norm(per_layer_proj, model.per_layer_proj_norm, NULL, LLM_NORM_RMS, -1);
    cb(per_layer_proj, "per_layer_proj", -1);

    // combine with PLE token embeddings
    inp_per_layer = ggml_add(ctx0, per_layer_proj, inp_per_layer);
    inp_per_layer = ggml_scale(ctx0, inp_per_layer, per_layer_input_scale);
    cb(inp_per_layer, "inp_per_layer", -1);

    // permute to [n_embd_ple, n_tokens, n_layer] for easy per-layer slicing
    inp_per_layer = ggml_cont(ctx0, ggml_permute(ctx0, inp_per_layer, 0, 2, 1, 3));

    return inp_per_layer;
}

llm_build_gemma4_iswa::llm_build_gemma4_iswa(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params),
    model(model),
    n_embd_ple(model.hparams.n_embd_altup) {

    // Runtime override for FFN skip (env var takes precedence over cparams).
    {
        static int env_checked = -1;
        if (env_checked < 0) {
            const char * e = getenv("LLAMA_SKIP_FFN_ABOVE");
            env_checked = e ? atoi(e) : -1;
            if (env_checked >= 0) {
                fprintf(stderr, "gemma4-iswa: LLAMA_SKIP_FFN_ABOVE=%d (skip FFN above layer %d)\n", env_checked, env_checked);
            }
        }
        if (env_checked >= 0) {
            const_cast<llama_cparams &>(cparams).skip_ffn_above = env_checked;
        }
    }


    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    // Gemma convention: scale embeddings by sqrt(n_embd). NOT for raw image
    // embeddings, which arrive already scaled by the vision tower (the same
    // rule gemma3n-iswa applies).
    inpL = ggml_scale(ctx0, inpL, ubatch.token ? sqrtf((float) n_embd) : 1.0f);
    cb(inpL, "inp_scaled", -1);

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();

    // ISWA attention input
    auto * inp_attn = build_attn_inp_kv_iswa();

    // PLE: get and project per-layer inputs → [n_embd_ple, n_tokens, n_layer]
    ggml_tensor * inp_per_layer = nullptr;
    if (n_embd_ple > 0 && model.tok_embd_per_layer) {
        inp_per_layer = project_per_layer_inputs(inpL, get_per_layer_inputs());
    }

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        // per-layer RoPE params (SWA vs global)
        const float freq_base_l  = model.get_rope_freq_base (cparams, il);
        const float freq_scale_l = model.get_rope_freq_scale(cparams, il);

        // per-layer head dimensions (SWA layers may have smaller heads)
        const bool  is_swa_l       = hparams.is_swa(il);
        const int64_t n_embd_head_k_l = is_swa_l && hparams.n_embd_head_k_swa > 0
            ? hparams.n_embd_head_k_swa : hparams.n_embd_head_k;
        const int64_t n_embd_head_v_l = is_swa_l && hparams.n_embd_head_v_swa > 0
            ? hparams.n_embd_head_v_swa : hparams.n_embd_head_v;
        const int64_t n_rot_l = is_swa_l && hparams.n_rot_swa > 0
            ? hparams.n_rot_swa : n_rot;

        const int64_t n_head_l    = hparams.n_head(il);
        const int64_t n_head_kv_l = hparams.n_head_kv(il);

        // norm
        cur = build_norm(inpL, layer.attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // RoPE freq_factors: SWA layers rotate all dims (no freq_factors).
        // Global layers use freq_factors to implement proportional RoPE
        // (only a fraction of dims rotated, rest identity via ff=1e30).
        ggml_tensor * rope_ff = is_swa_l ? nullptr : layer.rope_freqs;

        // self-attention
        if (hparams.has_kv(il)) {
            // full Q/K/V projection + KV cache store
            ggml_tensor * Qcur = build_lora_mm(layer.wq, cur);
            cb(Qcur, "Qcur", il);

            ggml_tensor * Kcur = build_lora_mm(layer.wk, cur);
            cb(Kcur, "Kcur", il);

            // tied K/V: global layers may not have separate V weights
            ggml_tensor * Vcur = build_lora_mm(layer.wv ? layer.wv : layer.wk, cur);
            cb(Vcur, "Vcur", il);

            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head_k_l, n_head_l,    n_tokens);
            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head_k_l, n_head_kv_l, n_tokens);
            // when V=K (tied), v_head_dim equals k_head_dim
            const int64_t v_head_dim = layer.wv ? n_embd_head_v_l : n_embd_head_k_l;
            Vcur = ggml_reshape_3d(ctx0, Vcur, v_head_dim, n_head_kv_l, n_tokens);

            // V normalization (Gemma4-specific)
            Vcur = ggml_rms_norm(ctx0, Vcur, hparams.f_norm_rms_eps);
            cb(Vcur, "Vcur_normed", il);

            // QK norm
            if (layer.attn_q_norm) {
                Qcur = build_norm(Qcur, layer.attn_q_norm, NULL, LLM_NORM_RMS, il);
            }
            if (layer.attn_k_norm) {
                Kcur = build_norm(Kcur, layer.attn_k_norm, NULL, LLM_NORM_RMS, il);
            }

            cb(Qcur, "Qcur_normed", il);
            cb(Kcur, "Kcur_normed", il);

            Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, rope_ff,
                n_rot_l, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                ext_factor, attn_factor, beta_fast, beta_slow);

            Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, rope_ff,
                n_rot_l, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                ext_factor, attn_factor, beta_fast, beta_slow);

            cb(Qcur, "Qcur_pos", il);
            cb(Kcur, "Kcur_pos", il);

            // attention scale: Gemma4 uses global query_pre_attn_scalar, not per-layer
            // head dim. Passed as kq_scale so the FA kernel / soft_max_ext folds it
            // internally, avoiding an extra ggml_scale op per layer.
            cur = build_attn(inp_attn, layer.wo, NULL,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr,
                hparams.f_attention_scale, il);
        } else {
            // Q-only, reuse KV from earlier layers
            ggml_tensor * Qcur = build_lora_mm(layer.wq, cur);
            cb(Qcur, "Qcur", il);

            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head_k_l, n_head_l, n_tokens);

            if (layer.attn_q_norm) {
                Qcur = build_norm(Qcur, layer.attn_q_norm, NULL, LLM_NORM_RMS, il);
            }
            cb(Qcur, "Qcur_normed", il);

            Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, rope_ff,
                n_rot_l, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                ext_factor, attn_factor, beta_fast, beta_slow);
            cb(Qcur, "Qcur_pos", il);

            // attention scale folded into kq_scale (see full-layer branch above)
            cur = build_attn(inp_attn, layer.wo, NULL,
                Qcur, nullptr, nullptr, nullptr, nullptr, nullptr,
                hparams.f_attention_scale, il);
        }

        // post-attention norm
        cur = build_norm(cur, layer.attn_post_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_post_norm", il);

        // residual
        ggml_tensor * sa_out = ggml_add(ctx0, cur, inpL);
        cb(sa_out, "sa_out", il);

        // FFN: conditionally skipped when skip_ffn_above is set and
        // il > skip_ffn_above.  Attention always runs above (for KV
        // cache validity).  Skipping FFN saves ~50% of per-layer compute.
        const int32_t skip_ffn_above = cparams.skip_ffn_above;
        if (skip_ffn_above < 0 || il <= skip_ffn_above) {
            // FFN norm
            cur = build_norm(sa_out, layer.ffn_norm, NULL, LLM_NORM_RMS, il);
            cb(cur, "ffn_norm", il);

            // feed-forward network
            if (layer.ffn_gate_inp) {
                // MoE FFN (26B model) — fused gate_up_exps
                // split fused [n_embd, 2*n_ff_exp, n_expert] into gate_exps and up_exps
                const int64_t n_ff_exp = hparams.n_ff_exp;
                ggml_tensor * gate_exps = ggml_view_3d(ctx0, layer.ffn_gate_up_exps,
                    layer.ffn_gate_up_exps->ne[0], n_ff_exp, n_expert,
                    layer.ffn_gate_up_exps->nb[1],
                    layer.ffn_gate_up_exps->nb[2] / 2,
                    0);
                ggml_tensor * up_exps = ggml_view_3d(ctx0, layer.ffn_gate_up_exps,
                    layer.ffn_gate_up_exps->ne[0], n_ff_exp, n_expert,
                    layer.ffn_gate_up_exps->nb[1],
                    layer.ffn_gate_up_exps->nb[2] / 2,
                    ggml_row_size(layer.ffn_gate_up_exps->type, layer.ffn_gate_up_exps->ne[0]) * n_ff_exp);

                cur = build_moe_ffn(cur,
                    layer.ffn_gate_inp,
                    up_exps, gate_exps, layer.ffn_down_exps,
                    nullptr,
                    n_expert, n_expert_used,
                    LLM_FFN_GELU, false, false, 0.0f,
                    (llama_expert_gating_func_type) hparams.expert_gating_func,
                    il);
                cb(cur, "ffn_moe_out", il);
            } else {
                // dense FFN with GELU
                cur = build_ffn(cur,
                    layer.ffn_up,   NULL, NULL,
                    layer.ffn_gate, NULL, NULL,
                    layer.ffn_down, NULL, NULL,
                    NULL,
                    LLM_FFN_GELU, LLM_FFN_PAR, il);
                cb(cur, "ffn_out", il);
            }

            // post-FFN norm
            cur = build_norm(cur, layer.ffn_post_norm, NULL, LLM_NORM_RMS, -1);
            cb(cur, "ffn_post_norm", il);

            // residual
            cur = ggml_add(ctx0, cur, sa_out);
        } else {
            // Skip FFN — attention residual passes through directly.
            // The hidden state quality degrades but the shortcut head's
            // own logits are used for prediction, not the degraded output.
            cur = sa_out;
        }

        // PLE gating
        if (inp_per_layer && layer.per_layer_inp_gate) {
            // gate = gelu(inp_gate(cur)) → [n_embd_ple, n_tokens]
            // HF Gemma4 uses act_fn (gelu_pytorch_tanh) here, not sigmoid.
            ggml_tensor * gate = build_lora_mm(layer.per_layer_inp_gate, cur);
            gate = ggml_gelu(ctx0, gate);
            cb(gate, "ple_gate", il);

            // extract PLE slice for this layer [n_embd_ple, n_tokens]
            // inp_per_layer shape: [n_embd_ple, n_tokens, n_layer]
            ggml_tensor * ple_slice = ggml_view_2d(ctx0, inp_per_layer,
                n_embd_ple, n_tokens,
                ggml_row_size(inp_per_layer->type, n_embd_ple),
                il * n_embd_ple * n_tokens * ggml_element_size(inp_per_layer));
            cb(ple_slice, "ple_slice", il);

            // gated multiply
            ggml_tensor * gated = ggml_mul(ctx0, gate, ple_slice);
            cb(gated, "ple_gated", il);

            // project back to n_embd and normalize
            ggml_tensor * projected = build_lora_mm(layer.per_layer_proj, gated);
            projected = build_norm(projected, layer.per_layer_post_norm, NULL, LLM_NORM_RMS, il);
            cb(projected, "ple_projected", il);

            cur = ggml_add(ctx0, cur, projected);
        }

        // per-layer output scale
        if (layer.layer_out_scale) {
            cur = ggml_mul(ctx0, cur, layer.layer_out_scale);
            cb(cur, "l_out_scaled", il);
        }

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // Shortcut / hydra head branches.  When multiple heads share the
        // same layer (hydra), they chain: head K takes head K-1's pre-norm
        // hidden + the embedding of head K-1's argmax token.  When heads are
        // at different layers (multiskip), they branch independently.
        // Runs BEFORE the last-layer reduction below so shortcut layers
        // (typically n_layer/4) still see the full-token `cur` and each head
        // does its own ggml_get_rows on sc_input.
        {
            ggml_tensor * prev_h_raw  = nullptr;  // pre-norm residual for chaining
            ggml_tensor * prev_argmax = nullptr;  // I32 argmax for embedding lookup

            for (int k = 0; k < model.n_shortcut_heads; ++k) {
                if (il != model.shortcut_layers[k] || !model.shortcut_up[k]) {
                    continue;
                }

                // Determine input: chain from previous head or start fresh
                ggml_tensor * sc_input;
                const bool is_chained = (k > 0
                    && model.shortcut_layers[k] == model.shortcut_layers[k - 1]
                    && prev_h_raw != nullptr && prev_argmax != nullptr);

                if (is_chained) {
                    // Hydra chain: h_raw + token_embedding (matches training).
                    // Use model.output (GPU) instead of model.tok_embd (CPU_Mapped)
                    // to avoid CPU↔GPU graph splits. For Gemma-4, output is a
                    // TENSOR_DUPLICATED copy of tok_embd already on GPU.
                    ggml_tensor * embd_gpu = model.output ? model.output : model.tok_embd;
                    ggml_tensor * tok_emb = ggml_get_rows(ctx0, embd_gpu, prev_argmax);
                    sc_input = ggml_add(ctx0, prev_h_raw, tok_emb);
                } else {
                    // Independent branch from layer output
                    sc_input = cur;
                    if (inp_out_ids) {
                        sc_input = ggml_get_rows(ctx0, sc_input, inp_out_ids);
                    }
                }

                // MLP: up → SiLU → down → residual (pre-norm)
                ggml_tensor * sc_up = ggml_mul_mat(ctx0, model.shortcut_up[k], sc_input);
                sc_up = ggml_silu(ctx0, sc_up);
                ggml_tensor * sc_down = ggml_mul_mat(ctx0, model.shortcut_down[k], sc_up);
                ggml_tensor * sc_h_raw = ggml_add(ctx0, sc_down, sc_input);

                // Export pre-norm hidden: only as graph output for the LAST
                // head in a chain (or non-chained heads). Intermediate chain
                // states are consumed by the next head — marking them as output
                // may interfere with the allocator's buffer reuse.
                {
                    const bool is_last_chain = (k + 1 >= model.n_shortcut_heads
                        || model.shortcut_layers[k + 1] != model.shortcut_layers[k]);
                    char name[64];
                    snprintf(name, sizeof(name), "shortcut_hidden_%d", k);
                    ggml_set_name(sc_h_raw, name);
                    if (is_last_chain || !is_chained) {
                        ggml_set_output(sc_h_raw);
                        ggml_build_forward_expand(gf, sc_h_raw);
                    }
                    res->t_shortcut_hidden[k] = sc_h_raw;
                }

                // Norm + lm_head + softmax + argmax + confidence.
                // For hydra chains: ALL heads need logits (for chaining verification).
                // For multiskip: only primary head (or all if primary == -2).
                // SKIP chained lm_head during reservation (n_tokens=512) — too expensive.
                const int primary = model.shortcut_primary_head >= 0
                    ? model.shortcut_primary_head : (model.n_shortcut_heads - 1);
                const bool is_chain_head = is_chained
                    || (k + 1 < model.n_shortcut_heads
                        && model.shortcut_layers[k + 1] == model.shortcut_layers[k]);
                // All chained heads need logits (for in-graph argmax + confidence).
                // This adds lm_head matmuls to the reservation pass, but Blackwell
                // handles it fine. Strix Halo may be slow during reservation.
                const bool needs_logits = is_chain_head
                    || (k == primary)
                    || (model.shortcut_primary_head == -2);

                if (needs_logits) {
                    ggml_tensor * sc_normed = build_norm(sc_h_raw, model.output_norm, NULL, LLM_NORM_RMS, -1);
                    ggml_tensor * sc_logits = build_lora_mm(model.output, sc_normed);

                    // NOTE: intentionally skip softcapping for shortcut heads.
                    // The standalone medusa path doesn't softcap, and the heads
                    // were trained without it.

                    {
                        char name[64];
                        snprintf(name, sizeof(name), "shortcut_logits_%d", k);
                        ggml_set_name(sc_logits, name);
                        ggml_set_output(sc_logits);
                        res->t_shortcut_logits[k] = sc_logits;
                        ggml_build_forward_expand(gf, sc_logits);
                    }

                    // In-graph: softmax → argmax + Herfindahl confidence
                    ggml_tensor * sc_probs  = ggml_soft_max(ctx0, sc_logits);
                    ggml_tensor * sc_token  = ggml_argmax(ctx0, sc_probs);
                    ggml_tensor * sc_sqr    = ggml_mul(ctx0, sc_probs, sc_probs);
                    ggml_tensor * sc_conf   = ggml_sum_rows(ctx0, sc_sqr);

                    {
                        char nt[64], nc[64];
                        snprintf(nt, sizeof(nt), "shortcut_token_%d", k);
                        snprintf(nc, sizeof(nc), "shortcut_conf_%d",  k);
                        ggml_set_name(sc_token, nt);
                        ggml_set_name(sc_conf,  nc);
                        ggml_set_output(sc_token);
                        ggml_set_output(sc_conf);
                        res->t_shortcut_token[k]      = sc_token;
                        res->t_shortcut_confidence[k]  = sc_conf;
                        ggml_build_forward_expand(gf, sc_token);
                        ggml_build_forward_expand(gf, sc_conf);
                    }

                    prev_argmax = sc_token;
                }

                // Always store h_raw for chaining (computed before logits check)
                prev_h_raw = sc_h_raw;
            }
        }

        // Reduce to output tokens on the last layer (must be after PLE gating
        // and shortcut heads which expect the full-token `cur`).
        if (il == n_layer - 1 && inp_out_ids) {
            cur  = ggml_get_rows(ctx0,  cur, inp_out_ids);
            inpL = ggml_get_rows(ctx0, inpL, inp_out_ids);
        }


        // Export `l_out` at layer `n_layer/4` as `t_embd_raw`. This is
        // the hidden state eagle3-extract captures by default (its first
        // selected layer) and the exact feature medusa-train reads as
        // input. Exposing it via a graph-output tensor lets the Medusa
        // CLI read it through llama_get_embeddings_raw_ith() —
        // which, crucially, does not install an eval callback and
        // therefore does not disable CUDA graph replay for the
        // speculation batch forwards.
        //
        // We intentionally do NOT call `cb(cur, "result_embd_raw", -1)`:
        // that call would rename the tensor away from "l_out-<il>",
        // breaking the `llama_set_layer_output_indices` capture
        // path (which matches on the "l_out-" prefix).  Multi-checkpoint
        // consumers — shortcut-calibrate and any future multiskip
        // inference — need layer `n_layer/4` captured alongside the
        // other checkpoints, and we want single-callback consumers of
        // t_embd_raw to keep working via the stored tensor pointer
        // (`res->get_embd_raw()`), which doesn't care about the name.
        {
            static const int medusa_layer_override = []() {
                const char * env = getenv("LLAMA_MEDUSA_LAYER");
                return env ? atoi(env) : -1;
            }();
            const int target_layer = (medusa_layer_override >= 0)
                ? medusa_layer_override
                : (int) (n_layer / 4);
            if (il == target_layer) {
                res->t_embd_raw = cur;
            }
        }

        // input for next layer
        inpL = cur;
    }

    cur = inpL;

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur);

    // final logit softcapping
    if (hparams.f_final_logit_softcapping) {
        cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_final_logit_softcapping);
        cur = ggml_tanh(ctx0, cur);
        cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
