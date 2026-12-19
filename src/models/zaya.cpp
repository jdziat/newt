#include "models.h"

#include "../llama-memory-hybrid.h"

#include <cmath>
#include <cstdlib>

// Exact ZAYA1.5-8B-Diffusion forward graph (modeling_zaya.py):
//   - Input residual scaling: (embed_tokens + in_bias) * in_scale
//   - 40x ZayaDecoderLayer:
//       1. RMSNorm -> Compressed Convolutional Attention (CCA):
//          - q_proj, k_proj -> GQA residual averaging + causal depthwise & grouped Conv1d (recurrent state r_l)
//          - v_proj_current + delayed v_proj_delayed (recurrent state s_l)
//          - L2 QK norm scaled to sqrt(head_dim) + learned per-KV-head key scale `attn_qk_temp`
//          - Partial NeoX RoPE (0.5 * head_dim) + GQA attention + o_proj
//       2. ZayaResidualScaling (`post_attention_residual_scale`)
//       3. RMSNorm -> Cross-layer EDA ZayaRouter (down_proj + prev_router_h * eda_scale -> RMSNorm-GELU-GELU MLP ->
//          17-class softmax + balancing_biases -> top-k with trailing skip-expert masking) ->
//          SwiGLU routed experts via `build_lora_mm_id` (native dense + LittleBit GGML_OP_LITTLEBIT_MUL_MAT_ID!)
//       4. ZayaResidualScaling (`post_mlp_residual_scale`)
//   - Final RMSNorm + tied lm_head

static ggml_tensor * build_zaya_res_scale(
        ggml_context * ctx0,
        ggml_tensor  * h,
        ggml_tensor  * r,
        ggml_tensor  * h_scale,
        ggml_tensor  * h_bias,
        ggml_tensor  * r_scale,
        ggml_tensor  * r_bias) {
    ggml_tensor * hs = ggml_mul(ctx0, ggml_add(ctx0, h, h_bias), h_scale);
    ggml_tensor * rs = ggml_mul(ctx0, ggml_add(ctx0, r, r_bias), r_scale);
    return ggml_add(ctx0, hs, rs);
}

void llama_model_zaya::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    if (!ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false)) {
        for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
            hparams.n_ff_exp_arr[il] = hparams.n_ff(il);
        }
    }
    ml.get_key(LLM_KV_ZAYA_CCA_TIME0,              hparams.zaya_cca_time0,        false);
    ml.get_key(LLM_KV_ZAYA_CCA_TIME1,              hparams.zaya_cca_time1,        false);
    ml.get_key(LLM_KV_ZAYA_ROUTER_HIDDEN_SIZE,     hparams.zaya_router_hidden,    false);
    ml.get_key(LLM_KV_ZAYA_DIFF_BLOCK_SIZE,        hparams.zaya_diff_block_size,  false);
    ml.get_key(LLM_KV_ZAYA_DIFF_MARKOV_RANK,       hparams.zaya_diff_markov_rank, false);
    ml.get_key(LLM_KV_ZAYA_DIFF_MASK_TOKEN_ID,     hparams.zaya_diff_mask_token,  false);

    if (hparams.zaya_cca_time0 == 0)     { hparams.zaya_cca_time0     = 2; }
    if (hparams.zaya_cca_time1 == 0)     { hparams.zaya_cca_time1     = 2; }
    if (hparams.zaya_router_hidden == 0) { hparams.zaya_router_hidden = 256; }

    std::fill(hparams.is_recr_impl.begin(), hparams.is_recr_impl.end(), true);

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_8B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_zaya::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_head_0   = hparams.n_head(0);
    const int64_t n_head_kv0 = hparams.n_head_kv(0);
    const int64_t n_embd_q   = n_head_0   * n_embd_head_k;
    const int64_t n_embd_k   = n_head_kv0 * n_embd_head_k;
    const int64_t n_embd_v   = n_head_kv0 * n_embd_head_v;
    const int64_t conv_ch    = n_embd_q + n_embd_k;
    const int64_t conv_grp   = n_head_0 + n_head_kv0;
    const int64_t r_hid      = hparams.zaya_router_hidden;
    const int64_t n_rcls     = n_expert + 1; // +1 skip expert
    const int64_t n_ff_exp   = hparams.n_ff_exp();

    tok_embd      = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,    "weight"), {n_embd, n_vocab}, 0);
    zaya_in_scale = create_tensor(tn(LLM_TENSOR_ZAYA_IN_SCALE, "weight"), {n_embd}, 0);
    zaya_in_bias  = create_tensor(tn(LLM_TENSOR_ZAYA_IN_BIAS,  "weight"), {n_embd}, 0);
    output_norm   = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,   "weight"), {n_embd}, 0);
    output        = create_tensor(tn(LLM_TENSOR_OUTPUT,        "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    int64_t n_diff_vocab = n_vocab;
    {
        const std::string vmap_name = tn(LLM_TENSOR_ZAYA_DIFF_VOCAB_MAP);
        if (const ggml_tensor * vmap_meta = ml.get_tensor_meta(vmap_name.c_str())) {
            if (vmap_meta->ne[0] > 0 && vmap_meta->ne[0] <= n_vocab) {
                zaya_diff_vocab_map = create_tensor(tn(LLM_TENSOR_ZAYA_DIFF_VOCAB_MAP), {vmap_meta->ne[0]}, TENSOR_NOT_REQUIRED);
                if (zaya_diff_vocab_map) {
                    n_diff_vocab = vmap_meta->ne[0];
                }
            }
        }
    }
    zaya_diff_output = create_tensor(tn(LLM_TENSOR_ZAYA_DIFF_OUTPUT, "weight"), {n_embd, n_diff_vocab}, TENSOR_NOT_REQUIRED);
    if (hparams.zaya_diff_markov_rank > 0) {
        const int64_t mr = hparams.zaya_diff_markov_rank;
        int64_t n_w1_vocab = n_vocab;
        const std::string w1_name = tn(LLM_TENSOR_ZAYA_DIFF_MARKOV_W1, "weight");
        if (const ggml_tensor * w1_meta = ml.get_tensor_meta(w1_name.c_str())) {
            if (w1_meta->ne[1] == n_diff_vocab) {
                n_w1_vocab = n_diff_vocab;
            }
        }
        zaya_diff_markov_w1 = create_tensor(tn(LLM_TENSOR_ZAYA_DIFF_MARKOV_W1, "weight"), {mr, n_w1_vocab}, TENSOR_NOT_REQUIRED);
        zaya_diff_markov_w2 = create_tensor(tn(LLM_TENSOR_ZAYA_DIFF_MARKOV_W2, "weight"), {n_diff_vocab, mr}, TENSOR_NOT_REQUIRED);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];
        auto & zw    = layer.zaya;

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        layer.wq        = create_tensor(tn(LLM_TENSOR_ATTN_Q,    "weight", i), {n_embd, n_embd_q}, 0);
        layer.wk        = create_tensor(tn(LLM_TENSOR_ATTN_K,    "weight", i), {n_embd, n_embd_k}, 0);
        layer.wo        = create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "weight", i), {n_embd_q, n_embd}, 0);

        zw.attn_v_cur      = create_tensor(tn(LLM_TENSOR_ZAYA_ATTN_V_CUR,    "weight", i), {n_embd, n_embd_v / 2}, 0);
        zw.attn_v_del      = create_tensor(tn(LLM_TENSOR_ZAYA_ATTN_V_DEL,    "weight", i), {n_embd, n_embd_v / 2}, 0);
        zw.attn_conv_dw    = create_tensor(tn(LLM_TENSOR_ZAYA_ATTN_CONV_DW,  "weight", i), {hparams.zaya_cca_time0, conv_ch}, 0);
        zw.attn_conv_dw_b  = create_tensor(tn(LLM_TENSOR_ZAYA_ATTN_CONV_DW,  "bias",   i), {conv_ch}, TENSOR_NOT_REQUIRED);
        zw.attn_conv_grp   = create_tensor(tn(LLM_TENSOR_ZAYA_ATTN_CONV_GRP, "weight", i), {n_embd_head_k, n_embd_head_k, conv_grp, hparams.zaya_cca_time1}, TENSOR_NO_SCALE);
        zw.attn_conv_grp_b = create_tensor(tn(LLM_TENSOR_ZAYA_ATTN_CONV_GRP, "bias",   i), {conv_ch}, TENSOR_NOT_REQUIRED);
        zw.attn_qk_temp    = create_tensor(tn(LLM_TENSOR_ZAYA_ATTN_QK_TEMP,  "weight", i), {n_head_kv0}, 0);

        zw.attn_res_h_scale = create_tensor(tn(LLM_TENSOR_ZAYA_ATTN_RES_H_SCALE, "weight", i), {n_embd}, 0);
        zw.attn_res_h_bias  = create_tensor(tn(LLM_TENSOR_ZAYA_ATTN_RES_H_BIAS,  "weight", i), {n_embd}, 0);
        zw.attn_res_r_scale = create_tensor(tn(LLM_TENSOR_ZAYA_ATTN_RES_R_SCALE, "weight", i), {n_embd}, 0);
        zw.attn_res_r_bias  = create_tensor(tn(LLM_TENSOR_ZAYA_ATTN_RES_R_BIAS,  "weight", i), {n_embd}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);

        zw.ffn_res_h_scale = create_tensor(tn(LLM_TENSOR_ZAYA_FFN_RES_H_SCALE, "weight", i), {n_embd}, 0);
        zw.ffn_res_h_bias  = create_tensor(tn(LLM_TENSOR_ZAYA_FFN_RES_H_BIAS,  "weight", i), {n_embd}, 0);
        zw.ffn_res_r_scale = create_tensor(tn(LLM_TENSOR_ZAYA_FFN_RES_R_SCALE, "weight", i), {n_embd}, 0);
        zw.ffn_res_r_bias  = create_tensor(tn(LLM_TENSOR_ZAYA_FFN_RES_R_BIAS,  "weight", i), {n_embd}, 0);

        zw.gate_down      = create_tensor(tn(LLM_TENSOR_ZAYA_GATE_DOWN,     "weight", i), {n_embd, r_hid}, 0);
        zw.gate_down_b    = create_tensor(tn(LLM_TENSOR_ZAYA_GATE_DOWN,     "bias",   i), {r_hid}, 0);
        if (i > 0) {
            zw.gate_eda_scale = create_tensor(tn(LLM_TENSOR_ZAYA_GATE_EDA_SCALE, "weight", i), {r_hid}, 0);
        }
        zw.gate_mlp_norm  = create_tensor(tn(LLM_TENSOR_ZAYA_GATE_MLP_NORM, "weight", i), {r_hid}, 0);
        zw.gate_mlp_fc1   = create_tensor(tn(LLM_TENSOR_ZAYA_GATE_MLP_FC1,  "weight", i), {r_hid, r_hid}, 0);
        zw.gate_mlp_fc1_b = create_tensor(tn(LLM_TENSOR_ZAYA_GATE_MLP_FC1,  "bias",   i), {r_hid}, 0);
        zw.gate_mlp_fc2   = create_tensor(tn(LLM_TENSOR_ZAYA_GATE_MLP_FC2,  "weight", i), {r_hid, r_hid}, 0);
        zw.gate_mlp_fc2_b = create_tensor(tn(LLM_TENSOR_ZAYA_GATE_MLP_FC2,  "bias",   i), {r_hid}, 0);
        zw.gate_mlp_out   = create_tensor(tn(LLM_TENSOR_ZAYA_GATE_MLP_OUT,  "weight", i), {r_hid, n_rcls}, 0);
        zw.gate_bal_bias  = create_tensor(tn(LLM_TENSOR_ZAYA_GATE_BAL_BIAS, "weight", i), {n_rcls}, 0);

        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
    }
}

llama_model::memory_layers llama_model_zaya::get_memory_layers(const llama_memory_params &, const llama_cparams &) const {
    memory_layers res;
    res.attn = [](uint32_t) { return true; };
    res.recr = [](uint32_t) { return true; };
    return res;
}

std::unique_ptr<llm_graph_context> llama_model_zaya::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

llama_model_zaya::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params) {
    (void) model;
    const int64_t n_embd_head = hparams.n_embd_head_k();
    const int64_t n_head_0    = hparams.n_head(0);
    const int64_t n_head_kv0  = hparams.n_head_kv(0);
    const int64_t n_kv_groups = n_head_0 / n_head_kv0;
    const int64_t n_embd_q    = n_head_0   * n_embd_head;
    const int64_t n_embd_k    = n_head_kv0 * n_embd_head;
    const int64_t n_embd_v    = n_head_kv0 * hparams.n_embd_head_v();
    const int64_t conv_ch     = n_embd_q + n_embd_k;
    const int64_t conv_grp    = n_head_0 + n_head_kv0;
    const int64_t d_k         = hparams.zaya_cca_time0;
    const int64_t g_k         = hparams.zaya_cca_time1;
    const int64_t conv_k      = (d_k - 1) + (g_k - 1);

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_v());
    GGML_ASSERT(n_head_0 % n_head_kv0 == 0);
    GGML_ASSERT(n_embd_v % 2 == 0);

    const auto * mctx_recr  = static_cast<const llama_memory_hybrid_context *>(mctx)->get_recr();
    const uint32_t kv_head  = mctx_recr->get_head();
    const int64_t n_seq_tok = ubatch.n_seq_tokens;
    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t sf_nv     = (ubatch.zaya_sf_n_verify > 0 && n_seqs == 1 && n_seq_tok > (int64_t) ubatch.zaya_sf_n_verify)
        ? (int64_t) ubatch.zaya_sf_n_verify : 0;
    const int64_t sf_nc     = sf_nv > 0 ? (n_seq_tok - sf_nv) : 0;
    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tok * n_seqs);

    ggml_tensor * inp_pos     = build_inp_pos();
    auto *        inp_hybrid  = build_inp_mem_hybrid();
    auto *        inp_attn    = inp_hybrid->get_attn();
    auto *        inp_recr    = inp_hybrid->get_recr();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // Token embeddings + input residual scaling
    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    inpL = ggml_mul(ctx0, ggml_add(ctx0, inpL, model.zaya_in_bias), model.zaya_in_scale);
    cb(inpL, "zaya_in_scaled", -1);

    ggml_tensor * prev_router_h = nullptr;

    for (int il = 0; il < n_layer; ++il) {
        const auto & lw = model.layers[il];
        const auto & zw = lw.zaya;

        ggml_tensor * residual = inpL;

        // 1. Pre-attention RMSNorm
        ggml_tensor * cur = build_norm(residual, lw.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // 2. ZAYA Compressed Convolutional Attention (CCA)
        {
            ggml_tensor * q_proj   = build_lora_mm(lw.wq, cur);         // [n_embd_q, n_tokens]
            ggml_tensor * k_proj   = build_lora_mm(lw.wk, cur);         // [n_embd_k, n_tokens]
            ggml_tensor * v_cur_2d = build_lora_mm(zw.attn_v_cur, cur); // [v_half, n_tokens]
            ggml_tensor * v_del_2d = build_lora_mm(zw.attn_v_del, cur); // [v_half, n_tokens]
            // Materialize attn_norm + Q/K/V_cur/V_del contiguously for 4-output GPU fusion.
            ggml_build_forward_expand(gf, q_proj);
            ggml_build_forward_expand(gf, k_proj);
            ggml_build_forward_expand(gf, v_cur_2d);
            ggml_build_forward_expand(gf, v_del_2d);

            // Causal conv path on qk_states = concat([q_proj, k_proj], dim=0): [conv_ch, n_seq_tok, n_seqs]
            ggml_tensor * qk_flat = ggml_concat(ctx0, q_proj, k_proj, 0);
            ggml_tensor * qk_3d   = ggml_reshape_3d(ctx0, qk_flat, conv_ch, n_seq_tok, n_seqs);

            ggml_tensor * conv_state = mctx_recr->get_r_l(il);
            const uint32_t rs_rows   = (uint32_t) conv_state->ne[1];
            const int64_t  eff_tok   = sf_nv > 0 ? sf_nv : n_seq_tok;
            const int64_t  srow0     = (mctx_recr->spec_rows_active(ubatch) && n_seqs == 1 && eff_tok >= 2)
                                       ? mctx_recr->get_spec_row_base_for_cell(kv_head)
                                       : -1;
            const bool     spec_snap = srow0 >= 0;
            const bool     cca_bs1   = (n_seqs == 1 && n_seq_tok == 1 && sf_nv == 0 &&
                                        mctx_recr->get_rs_z() < 0 && mctx_recr->get_n_rs() == 1);
            ggml_tensor * conv_rs    = nullptr;
            if (cca_bs1) {
                ggml_tensor * states = ggml_reshape_2d(ctx0, conv_state, hparams.n_embd_r(), rs_rows);
                conv_rs = ggml_get_rows(ctx0, states, inp_recr->s_copy_main);
                ggml_build_forward_expand(gf, conv_rs);
            } else {
                conv_rs = build_rs(inp_recr, conv_state, hparams.n_embd_r(), n_seqs);
            }
            ggml_tensor * prev_conv  = ggml_reshape_3d(ctx0, conv_rs, conv_ch, conv_k, n_seqs);

            ggml_tensor * qk_v   = sf_nv > 0
                ? ggml_view_3d(ctx0, qk_3d, conv_ch, sf_nv, 1, qk_3d->nb[1], qk_3d->nb[2], 0)
                : qk_3d;
            ggml_tensor * qk_pad = ggml_concat(ctx0, prev_conv, qk_v, 1); // [conv_ch, conv_k + eff_tok, n_seqs]

            // Persist last `conv_k` verify time steps back to recurrent conv state r_l
            ggml_tensor * new_conv = ggml_view_3d(
                ctx0, qk_pad,
                conv_ch, conv_k, n_seqs,
                qk_pad->nb[1], qk_pad->nb[2],
                (size_t) (qk_pad->ne[1] - conv_k) * qk_pad->nb[1]);
            ggml_build_forward_expand(
                gf,
                ggml_cpy(
                    ctx0,
                    new_conv,
                    ggml_view_1d(
                        ctx0, conv_state, ggml_nelements(new_conv),
                        (size_t) kv_head * conv_k * conv_ch * ggml_element_size(new_conv))));
            if (spec_snap) {
                // Speculative rollback snapshots in conv_k (=2) bulk 2D copies (non-overlapping views):
                // conv state after verify token t is columns (t + 1 .. t + conv_k) of qk_pad.
                const int64_t n_snap = eff_tok - 1;
                const size_t  el_sz  = ggml_element_size(conv_state);
                for (int64_t c = 0; c < conv_k; ++c) {
                    ggml_tensor * snap_c = ggml_view_2d(
                        ctx0, qk_pad,
                        conv_ch, n_snap,
                        qk_pad->nb[1],
                        (size_t) (1 + c) * qk_pad->nb[1]);
                    ggml_tensor * dst_c = ggml_view_2d(
                        ctx0, conv_state,
                        conv_ch, n_snap,
                        (size_t) hparams.n_embd_r() * el_sz,
                        (size_t) (srow0 * hparams.n_embd_r() + c * conv_ch) * el_sz);
                    ggml_build_forward_expand(gf, ggml_cpy(ctx0, snap_c, dst_c));
                }
            }

            auto run_cca_conv = [&](ggml_tensor * pad_in, int64_t slice_tok) -> ggml_tensor * {
                const int64_t l_mid = (g_k - 1) + slice_tok;
                ggml_tensor * conv_dw_f32 = zw.attn_conv_dw->type == GGML_TYPE_F32
                    ? zw.attn_conv_dw
                    : ggml_cast(ctx0, zw.attn_conv_dw, GGML_TYPE_F32);
                ggml_tensor * conv_dw_t = ggml_cont(ctx0, ggml_transpose(ctx0, conv_dw_f32)); // [conv_ch, d_k]
                ggml_tensor * h_dw = nullptr;
                for (int64_t dt = 0; dt < d_k; ++dt) {
                    ggml_tensor * x_dt = ggml_view_3d(
                        ctx0, pad_in,
                        conv_ch, l_mid, n_seqs,
                        pad_in->nb[1], pad_in->nb[2],
                        (size_t) dt * pad_in->nb[1]);
                    ggml_tensor * w_dt = ggml_view_1d(
                        ctx0, conv_dw_t, conv_ch,
                        (size_t) dt * conv_dw_t->nb[1]);
                    ggml_tensor * term = ggml_mul(ctx0, x_dt, w_dt);
                    h_dw = h_dw ? ggml_add(ctx0, h_dw, term) : term;
                }
                if (zw.attn_conv_dw_b) {
                    h_dw = ggml_add(ctx0, h_dw, zw.attn_conv_dw_b);
                }

                ggml_tensor * h_dw_4d = ggml_reshape_4d(ctx0, h_dw, n_embd_head, conv_grp, l_mid, n_seqs);
                ggml_tensor * h_grp_acc = nullptr;
                for (int64_t dt = 0; dt < g_k; ++dt) {
                    ggml_tensor * h_sl = ggml_view_4d(
                        ctx0, h_dw_4d,
                        n_embd_head, conv_grp, slice_tok, n_seqs,
                        h_dw_4d->nb[1], h_dw_4d->nb[2], h_dw_4d->nb[3],
                        (size_t) dt * h_dw_4d->nb[2]);
                    ggml_tensor * h_dt = (slice_tok == 1 && n_seqs == 1)
                        ? ggml_reshape_4d(ctx0, h_sl, n_embd_head, 1, conv_grp, n_seqs)
                        : ggml_cont(ctx0, ggml_permute(ctx0, h_sl, 0, 2, 1, 3));
                    ggml_tensor * w_dt = ggml_view_3d(
                        ctx0, zw.attn_conv_grp,
                        n_embd_head, n_embd_head, conv_grp,
                        zw.attn_conv_grp->nb[1], zw.attn_conv_grp->nb[2],
                        (size_t) dt * zw.attn_conv_grp->nb[3]);
                    ggml_tensor * part = ggml_mul_mat(ctx0, w_dt, h_dt);
                    h_grp_acc = h_grp_acc ? ggml_add(ctx0, h_grp_acc, part) : part;
                }
                const int64_t slice_total = slice_tok * n_seqs;
                ggml_tensor * h_out = (slice_tok == 1)
                    ? ggml_reshape_2d(ctx0, h_grp_acc, conv_ch, slice_total)
                    : ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, h_grp_acc, 0, 2, 1, 3)), conv_ch, slice_total);
                if (zw.attn_conv_grp_b) {
                    h_out = ggml_add(ctx0, h_out, zw.attn_conv_grp_b);
                }
                return h_out;
            };

            ggml_tensor * h_grp = run_cca_conv(qk_pad, eff_tok);
            if (sf_nv > 0) {
                // Single-Forward mask canvas starts from the exact CCA conv state right after anchor token 0.
                ggml_tensor * canvas_prev_conv = ggml_view_3d(
                    ctx0, qk_pad,
                    conv_ch, conv_k, 1,
                    qk_pad->nb[1], qk_pad->nb[2],
                    (size_t) 1 * qk_pad->nb[1]);
                ggml_tensor * qk_c = ggml_view_3d(
                    ctx0, qk_3d,
                    conv_ch, sf_nc, 1,
                    qk_3d->nb[1], qk_3d->nb[2],
                    (size_t) sf_nv * qk_3d->nb[1]);
                ggml_tensor * qk_pad_c = ggml_concat(ctx0, canvas_prev_conv, qk_c, 1);
                ggml_tensor * h_grp_c  = run_cca_conv(qk_pad_c, sf_nc);
                h_grp = ggml_concat(ctx0, h_grp, h_grp_c, 1);
            }
            // Materialize h_grp before QK residual+norm so Pattern 6-QK is contiguous in cgraph->nodes.
            ggml_build_forward_expand(gf, h_grp);
            if (!cca_bs1) {
                // Keep qk_pad live across h_grp allocation so fused DW+Grp Conv1d never aliases its input.
                ggml_build_forward_expand(gf, ggml_view_1d(ctx0, qk_pad, 1, 0));
            }

            // Residual path + Conv Add + ZayaQKNorm (contiguous 2-output subgraph for GPU fusion):
            //   q_res = (q_proj + broadcast_kv(k_proj)) * 0.5
            //   k_res = mean_over_group(q_res)
            //   Qcur  = rms_norm(q_res + q_conv, 1e-12)
            //   Kcur  = rms_norm(k_res + k_conv, 1e-12) * qk_temp
            ggml_tensor * q_4d     = ggml_reshape_4d(ctx0, q_proj, n_embd_head, n_kv_groups, n_head_kv0, n_tokens);
            ggml_tensor * k_4d     = ggml_reshape_4d(ctx0, k_proj, n_embd_head, 1, n_head_kv0, n_tokens);
            ggml_tensor * q_res_4d = ggml_scale(ctx0, ggml_add(ctx0, q_4d, k_4d), 0.5f);
            ggml_tensor * q_res    = ggml_reshape_3d(ctx0, q_res_4d, n_embd_head, n_head_0, n_tokens);

            // Put n_kv_groups on ne[0] for ggml_mean -> [1, n_embd_head, n_head_kv0, n_tokens]
            ggml_tensor * k_res_p  = ggml_cont(ctx0, ggml_permute(ctx0, q_res_4d, 1, 0, 2, 3));
            ggml_tensor * k_res    = ggml_reshape_3d(ctx0, ggml_mean(ctx0, k_res_p), n_embd_head, n_head_kv0, n_tokens);

            ggml_tensor * q_conv = ggml_view_2d(ctx0, h_grp, n_embd_q, n_tokens, h_grp->nb[1], 0);
            ggml_tensor * k_conv = ggml_view_2d(ctx0, h_grp, n_embd_k, n_tokens, h_grp->nb[1], (size_t) n_embd_q * ggml_element_size(h_grp));
            if (n_tokens > 1) {
                q_conv = ggml_cont(ctx0, q_conv);
                k_conv = ggml_cont(ctx0, k_conv);
            }

            ggml_tensor * Qcur = ggml_add(ctx0, q_res, ggml_reshape_3d(ctx0, q_conv, n_embd_head, n_head_0,   n_tokens));
            ggml_tensor * Kcur = ggml_add(ctx0, k_res, ggml_reshape_3d(ctx0, k_conv, n_embd_head, n_head_kv0, n_tokens));

            // ZayaQKNorm: x * sqrt(head_dim) / ||x||_2 == rms_norm(x, eps) + per-KV-head learned temp on K
            Qcur = ggml_rms_norm(ctx0, Qcur, 1e-12f);
            if (cca_bs1) {
                Qcur = ggml_rope_ext(
                    ctx0, Qcur, inp_pos, nullptr,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
            }
            Kcur = ggml_rms_norm(ctx0, Kcur, 1e-12f);
            ggml_tensor * qk_temp = ggml_reshape_3d(ctx0, zw.attn_qk_temp, 1, n_head_kv0, 1);
            Kcur = ggml_mul(ctx0, Kcur, qk_temp);
            ggml_build_forward_expand(gf, Qcur);
            ggml_build_forward_expand(gf, Kcur);
            // Keep Q/K/h_grp inputs live across Qcur/Kcur allocation so fused CCA QK kernels never alias inputs.
            ggml_build_forward_expand(gf, ggml_view_1d(ctx0, q_proj, 1, 0));
            ggml_build_forward_expand(gf, ggml_view_1d(ctx0, k_proj, 1, 0));
            if (!cca_bs1) {
                ggml_build_forward_expand(gf, ggml_view_1d(ctx0, h_grp, 1, 0));
            }

            // Delayed Value path: v_cur (current) + v_del (previous token via recurrent state s_l)
            const int64_t v_half = n_embd_v / 2;
            ggml_tensor * v_cur_3d = ggml_reshape_3d(ctx0, v_cur_2d, v_half, n_seq_tok, n_seqs);
            ggml_tensor * v_del_3d = ggml_reshape_3d(ctx0, v_del_2d, v_half, n_seq_tok, n_seqs);

            ggml_tensor * v_state  = mctx_recr->get_s_l(il);
            ggml_tensor * v_rs     = nullptr;
            if (cca_bs1) {
                ggml_tensor * v_states = ggml_reshape_2d(ctx0, v_state, hparams.n_embd_s(), rs_rows);
                v_rs = ggml_get_rows(ctx0, v_states, inp_recr->s_copy_main);
                ggml_build_forward_expand(gf, v_rs);
            } else {
                // gathered=true prevents v_state overwrite below from clobbering v_prev when eff_tok == 1
                v_rs = build_rs(inp_recr, v_state, hparams.n_embd_s(), n_seqs, nullptr, true);
            }
            ggml_tensor * v_prev   = ggml_reshape_3d(ctx0, v_rs, v_half, 1, n_seqs);

            ggml_tensor * v_del_shifted = v_prev;
            if (eff_tok > 1) {
                ggml_tensor * v_del_prefix = ggml_view_3d(
                    ctx0, v_del_3d,
                    v_half, eff_tok - 1, n_seqs,
                    v_del_3d->nb[1], v_del_3d->nb[2], 0);
                v_del_shifted = ggml_concat(ctx0, v_prev, v_del_prefix, 1);
            }
            // Write last verify token's v_del_raw into recurrent state s_l
            ggml_tensor * v_last = ggml_view_3d(
                ctx0, v_del_3d,
                v_half, 1, n_seqs,
                v_del_3d->nb[1], v_del_3d->nb[2],
                (size_t) (eff_tok - 1) * v_del_3d->nb[1]);
            ggml_build_forward_expand(
                gf,
                ggml_cpy(
                    ctx0,
                    v_last,
                    ggml_view_1d(
                        ctx0, v_state, ggml_nelements(v_last),
                        (size_t) kv_head * v_half * ggml_element_size(v_last))));
            if (spec_snap) {
                // Speculative rollback snapshots in ONE bulk 2D copy: delayed-value state after verify token t is v_del_3d[:, t].
                const int64_t n_snap = eff_tok - 1;
                ggml_tensor * v_snaps = ggml_view_2d(
                    ctx0, v_del_3d, v_half, n_snap, v_del_3d->nb[1], 0);
                ggml_tensor * v_dst = ggml_view_2d(
                    ctx0, v_state, v_half, n_snap,
                    (size_t) hparams.n_embd_s() * ggml_element_size(v_state),
                    (size_t) srow0 * hparams.n_embd_s() * ggml_element_size(v_state));
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, v_snaps, v_dst));
            }
            if (sf_nv > 0) {
                // Single-Forward mask canvas delayed-V starts from anchor token 0's v_del.
                ggml_tensor * v_anchor = ggml_view_3d(
                    ctx0, v_del_3d,
                    v_half, 1, 1,
                    v_del_3d->nb[1], v_del_3d->nb[2], 0);
                ggml_tensor * v_del_c_shifted = v_anchor;
                if (sf_nc > 1) {
                    ggml_tensor * v_del_c_prefix = ggml_view_3d(
                        ctx0, v_del_3d,
                        v_half, sf_nc - 1, 1,
                        v_del_3d->nb[1], v_del_3d->nb[2],
                        (size_t) sf_nv * v_del_3d->nb[1]);
                    v_del_c_shifted = ggml_concat(ctx0, v_anchor, v_del_c_prefix, 1);
                }
                v_del_shifted = ggml_concat(ctx0, v_del_shifted, v_del_c_shifted, 1);
            }

            ggml_tensor * v_full = ggml_concat(ctx0, v_cur_3d, v_del_shifted, 0); // [n_embd_v, n_seq_tok, n_seqs]
            if (cca_bs1) {
                ggml_build_forward_expand(gf, v_full);
            }
            ggml_tensor * Vcur   = ggml_reshape_3d(ctx0, v_full, n_embd_head, n_head_kv0, n_tokens);

            // Partial NeoX RoPE (for cca_bs1, Qcur RoPE was already placed right after QK norm for mega-fusion)
            if (!cca_bs1) {
                Qcur = ggml_rope_ext(
                    ctx0, Qcur, inp_pos, nullptr,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
            }
            Kcur = ggml_rope_ext(
                ctx0, Kcur, inp_pos, nullptr,
                n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(
                inp_attn,
                lw.wo, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr,
                1.0f / sqrtf(float(n_embd_head)), il);
            cb(cur, "attn_out", il);
        }

        // 3. Post-attention residual scaling
        residual = build_zaya_res_scale(
            ctx0, cur, residual,
            zw.attn_res_h_scale, zw.attn_res_h_bias,
            zw.attn_res_r_scale, zw.attn_res_r_bias);
        cb(residual, "post_attn_res", il);

        // 4. Post-attention RMSNorm + Cross-layer EDA Router + Top-k MoE (native LittleBit!)
        cur = build_norm(residual, lw.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        ggml_tensor * ffn_par = nullptr;
        {
            // Router hidden state with cross-layer EDA skip connection
            ggml_tensor * r_h = ggml_add(ctx0, ggml_mul_mat(ctx0, zw.gate_down, cur), zw.gate_down_b);
            if (il > 0 && prev_router_h != nullptr && zw.gate_eda_scale != nullptr) {
                r_h = ggml_add(ctx0, r_h, ggml_mul(ctx0, prev_router_h, zw.gate_eda_scale));
            }
            prev_router_h = r_h;

            // ZayaRouterMLP: RMSNorm -> fc1 -> GELU (exact erf) -> fc2 -> GELU (exact erf) -> out_proj
            ggml_tensor * r_mlp = build_norm(r_h, zw.gate_mlp_norm, nullptr, LLM_NORM_RMS, il);
            r_mlp = ggml_gelu_erf(ctx0, ggml_add(ctx0, ggml_mul_mat(ctx0, zw.gate_mlp_fc1, r_mlp), zw.gate_mlp_fc1_b));
            r_mlp = ggml_gelu_erf(ctx0, ggml_add(ctx0, ggml_mul_mat(ctx0, zw.gate_mlp_fc2, r_mlp), zw.gate_mlp_fc2_b));
            ggml_tensor * r_logits = ggml_mul_mat(ctx0, zw.gate_mlp_out, r_mlp); // [n_expert + 1, n_tokens]

            ggml_tensor * r_probs  = ggml_soft_max(ctx0, r_logits);
            ggml_tensor * r_biased = ggml_add(ctx0, r_probs, zw.gate_bal_bias);

            // Optional ZEDA/CASE calibrated skip-expert #16 bias (default 0.0 = 100% lossless)
            static const float zaya_skip_bias = []() -> float {
                const char * e = std::getenv("LLAMA_ZAYA_SKIP_BIAS");
                return (e && e[0] != '\0') ? std::strtof(e, nullptr) : 0.0f;
            }();
            if (zaya_skip_bias != 0.0f && r_biased->ne[0] == n_expert + 1) {
                ggml_tensor * skip_row = ggml_view_2d(
                        ctx0, r_biased, 1, n_tokens, r_biased->nb[1], (size_t) n_expert * sizeof(float));
                ggml_tensor * skip_shifted = ggml_scale_bias(ctx0, skip_row, 1.0f, zaya_skip_bias);
                r_biased = ggml_set_2d(
                        ctx0, r_biased, skip_shifted, r_biased->nb[1], (size_t) n_expert * sizeof(float));
            }

            ggml_tensor * selected = ggml_argsort_top_k(ctx0, r_biased, n_expert_used); // [n_expert_used, n_tokens] I32
            ggml_tensor * weights  = ggml_get_rows(
                ctx0,
                ggml_reshape_3d(ctx0, r_probs, 1, n_expert + 1, n_tokens),
                selected); // [1, n_expert_used, n_tokens]

            // Mask trailing skip expert (idx == n_expert -> weight = 0).
            // When all 3 MoE projections use FLUTE, QTIP, or NestQuant-E8 (whose CPU/CUDA/HIP/Metal/Vulkan
            // kernels all short-circuit e < 0 -> 0.0f without touching weights) and have no get_rows overlays,
            // emit sentinel idx = -1 for true zero-compute skip-expert execution; otherwise clamp to [0, n_expert - 1].
            auto zaya_exps_skip_safe = [&](const ggml_tensor * w) -> bool {
                if (tequila && tequila->find(w) != tequila->end()) {
                    return false;
                }
                const llama_littlebit_linear * lb = find_littlebit_linear(w);
                if (!lb) {
                    return false;
                }
                if (lb->bias || lb->shared.u || lb->se_ids || lb->se_weights ||
                    lb->tucker.is_active() || lb->primary.u ||
                    lb->tequila.packed || lb->tequila.is_bitcos() || lb->tdmoe.core) {
                    return false;
                }
                return lb->flute.packed != nullptr ||
                       lb->qtip.packed_bits != nullptr || lb->nestquant_e8.codes != nullptr;
            };
            const bool can_zero_compute_skip =
                zaya_exps_skip_safe(lw.ffn_up_exps) &&
                zaya_exps_skip_safe(lw.ffn_gate_exps) &&
                zaya_exps_skip_safe(lw.ffn_down_exps);

            ggml_tensor * idx_f    = ggml_cast(ctx0, selected, GGML_TYPE_F32);
            ggml_tensor * valid_2d = ggml_clamp(ctx0, ggml_scale_bias(ctx0, idx_f, -1.0f, float(n_expert)), 0.0f, 1.0f);
            ggml_tensor * valid_f  = ggml_reshape_3d(ctx0, valid_2d, 1, n_expert_used, n_tokens);
            weights = ggml_mul(ctx0, weights, valid_f);
            ggml_tensor * safe_idx = nullptr;
            if (can_zero_compute_skip) {
                // idx < n_expert => valid_2d=1 => idx*1 + 0 = idx; idx == n_expert => valid_2d=0 => 0 + (-1) = -1
                ggml_tensor * skip_f = ggml_add(ctx0, ggml_mul(ctx0, idx_f, valid_2d), ggml_scale_bias(ctx0, valid_2d, 1.0f, -1.0f));
                safe_idx = ggml_cast(ctx0, skip_f, GGML_TYPE_I32);
            } else {
                safe_idx = ggml_cast(ctx0, ggml_clamp(ctx0, idx_f, 0.0f, float(n_expert - 1)), GGML_TYPE_I32);
            }
            ggml_build_forward_expand(gf, weights);
            ggml_build_forward_expand(gf, safe_idx);

            // Routed SwiGLU experts via build_lora_mm_id -> dispatches natively to GGML_OP_LITTLEBIT_MUL_MAT_ID!
            ggml_tensor * cur_3d = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);
            ggml_tensor * y_tk_up   = nullptr;
            ggml_tensor * y_tk_gate = nullptr;
            build_tucker_gate_up_pre(lw.ffn_up_exps, lw.ffn_gate_exps, cur_3d, safe_idx, y_tk_up, y_tk_gate);
            ggml_tensor * up     = build_lora_mm_id(lw.ffn_up_exps,   cur_3d, safe_idx, /*skip_tucker=*/false, y_tk_up);
            ggml_tensor * gate   = build_lora_mm_id(lw.ffn_gate_exps, cur_3d, safe_idx, /*skip_tucker=*/false, y_tk_gate);
            ggml_tensor * par    = ggml_swiglu_split(ctx0, gate, up);
            ggml_build_forward_expand(gf, par);
            // Keep ffn_norm and pre-expanded Tucker residuals live across par allocation so fused GateUpSwiGLU never aliases its inputs.
            ggml_build_forward_expand(gf, ggml_view_1d(ctx0, cur, 1, 0));
            if (y_tk_up)   { ggml_build_forward_expand(gf, ggml_view_1d(ctx0, y_tk_up,   1, 0)); }
            if (y_tk_gate) { ggml_build_forward_expand(gf, ggml_view_1d(ctx0, y_tk_gate, 1, 0)); }
            ffn_par = par;
            ggml_tensor * y_tk_down = build_tucker_down_hoist(lw.ffn_down_exps, par, safe_idx, weights);
            ggml_tensor * exps   = build_lora_mm_id(lw.ffn_down_exps, par, safe_idx, /*skip_tucker=*/(y_tk_down != nullptr));
            ggml_tensor * moe_out = nullptr;
            if (n_expert_used == 1) {
                moe_out = ggml_reshape_2d(ctx0, ggml_mul(ctx0, exps, weights), n_embd, n_tokens);
            } else if (!cparams.kv_grad_passthrough) {
                moe_out = ggml_dsv4_moe_wsum(ctx0, exps, weights);
            } else {
                ggml_tensor * weighted = ggml_mul(ctx0, exps, weights);
                for (int e = 0; e < n_expert_used; ++e) {
                    ggml_tensor * slice = ggml_view_2d(
                        ctx0, weighted, n_embd, n_tokens,
                        weighted->nb[2], (size_t) e * weighted->nb[1]);
                    moe_out = (e == 0) ? slice : ggml_add(ctx0, moe_out, slice);
                }
            }
            if (y_tk_down) {
                moe_out = ggml_add(ctx0, moe_out, y_tk_down);
            }
            cur = moe_out;
            cb(cur, "ffn_moe_out", il);
        }

        // 5. Post-MLP residual scaling
        inpL = build_zaya_res_scale(
            ctx0, cur, residual,
            zw.ffn_res_h_scale, zw.ffn_res_h_bias,
            zw.ffn_res_r_scale, zw.ffn_res_r_bias);
        cb(inpL, "l_out", il);
        ggml_build_forward_expand(gf, inpL);
        if (ffn_par) {
            // Keep par live across inpL allocation so fused DownWRes never aliases its input.
            ggml_build_forward_expand(gf, ggml_view_1d(ctx0, ffn_par, 1, 0));
        }
    }

    ggml_tensor * cur = inpL;
    if (sf_nv > 0) {
        // Single-Forward: normalize all (verify + canvas) rows for t_embd_raw,
        // then slice only verify rows (inp_out_ids) before lm_head to skip canvas vocab matmul.
        cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
        cb(cur, "result_norm", -1);
        ggml_tensor * embd_raw = ggml_cont(ctx0, cur);
        cb(embd_raw, "result_embd_raw", -1);
        res->t_embd_raw = embd_raw;
        ggml_build_forward_expand(gf, embd_raw);
        if (inp_out_ids) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
        }
        res->t_embd = cur;
    } else {
        if (inp_out_ids) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
        }

        cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
        cb(cur, "result_norm", -1);
        res->t_embd = cur;

        if (model.zaya_diff_output != nullptr || cparams.n_spec_rollback > 0) {
            ggml_tensor * embd_raw = ggml_cont(ctx0, cur);
            cb(embd_raw, "result_embd_raw", -1);
            res->t_embd_raw = embd_raw;
            ggml_build_forward_expand(gf, embd_raw);
        }
    }

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
