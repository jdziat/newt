#include "models.h"
#include "llama-memory-recurrent.h"

#include <cstdlib>

void llama_model_zaya1::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    if (!ml.get_key(LLM_KV_SSM_CONV_KERNEL,        hparams.ssm_d_conv, false)) {
        hparams.ssm_d_conv = 2;
    }
    ml.get_key(LLM_KV_ROUTER_HIDDEN_SIZE,          hparams.n_router_hidden);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_ZAYA_DIFF_BLOCK_SIZE,        hparams.zaya_diff_block_size,  false);
    ml.get_key(LLM_KV_ZAYA_DIFF_MARKOV_RANK,       hparams.zaya_diff_markov_rank, false);
    ml.get_key(LLM_KV_ZAYA_DIFF_MASK_TOKEN_ID,     hparams.zaya_diff_mask_token,  false);

    if (hparams.ssm_d_conv != 2) {
        throw std::runtime_error("zaya1: only ssm.conv_kernel == 2 is supported");
    }
    // the two kv heads are v_cur and v_del, and the router picks one expert
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (hparams.n_head_kv(il) != 2 || hparams.n_embd_head_v(il) != hparams.n_embd_head_k(il) || hparams.n_expert_used(il) != 1) {
            throw std::runtime_error("zaya1: only 2 kv heads of equal k/v size and 1 used expert are supported");
        }
    }

    hparams.n_cca_qk = (hparams.n_head() + hparams.n_head_kv()) * hparams.n_embd_head_k();

    std::fill(hparams.is_recr_impl.begin(), hparams.is_recr_impl.end(), true);

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_8B_A1B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_zaya1::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_embd_head = n_embd_head_k;
    const int64_t n_group     = n_head + n_head_kv;
    const int64_t n_qk        = hparams.n_cca_qk;
    const int64_t d_conv      = hparams.ssm_d_conv;
    const int64_t n_ff_exp    = hparams.n_ff_exp();

    const int64_t n_router    = hparams.n_router_hidden;

    auto create_tensor_compat = [&](const LLM_TN_IMPL & primary, const LLM_TN_IMPL & legacy,
                                    const std::initializer_list<int64_t> & ne, int flags) -> ggml_tensor * {
        ggml_tensor * t = create_tensor(primary, ne, flags | TENSOR_NOT_REQUIRED);
        if (!t) {
            t = create_tensor(legacy, ne, flags);
        }
        return t;
    };

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    res_scale_in   = create_tensor_compat(tn(LLM_TENSOR_RES_SCALE_IN, "weight", 0), tn(LLM_TENSOR_ZAYA_IN_SCALE, "weight"), {n_embd}, 0);
    res_scale_in_b = create_tensor_compat(tn(LLM_TENSOR_RES_SCALE_IN, "bias",   0), tn(LLM_TENSOR_ZAYA_IN_BIAS,  "weight"), {n_embd}, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (output == nullptr) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    // optional self-speculative diffusion draft heads (with optional vocab trim map)
    int64_t n_diff_vocab = n_vocab;
    {
        const std::string vmap_name = tn(LLM_TENSOR_ZAYA_DIFF_VOCAB_MAP).str();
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
        const std::string w1_name = tn(LLM_TENSOR_ZAYA_DIFF_MARKOV_W1, "weight").str();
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
        auto & z     = layer.zaya1;

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        // the two value heads are v_cur and v_del (fused attn_v in canonical zaya1, split attn_v_cur/del in legacy zaya)
        if (ml.get_tensor_meta(tn(LLM_TENSOR_ZAYA_ATTN_V_CUR, "weight", i).str().c_str()) != nullptr) {
            layer.wq     = create_tensor(tn(LLM_TENSOR_ATTN_Q,          "weight", i), {n_embd, n_embd_head * n_head},    0);
            layer.wk     = create_tensor(tn(LLM_TENSOR_ATTN_K,          "weight", i), {n_embd, n_embd_head * n_head_kv}, 0);
            z.attn_v_cur = create_tensor(tn(LLM_TENSOR_ZAYA_ATTN_V_CUR, "weight", i), {n_embd, n_embd_v_gqa / 2},        0);
            z.attn_v_del = create_tensor(tn(LLM_TENSOR_ZAYA_ATTN_V_DEL, "weight", i), {n_embd, n_embd_v_gqa / 2},        0);
        } else {
            create_tensor_qkv(layer, i, n_embd, n_embd_head * n_head, n_embd_head * n_head_kv, n_embd_v_gqa, 0);
        }

        layer.ssm_conv1d   = create_tensor_compat(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), tn(LLM_TENSOR_ZAYA_ATTN_CONV_DW,  "weight", i), {d_conv, n_qk}, 0);
        layer.ssm_conv1d_b = create_tensor_compat(tn(LLM_TENSOR_SSM_CONV1D,   "bias",   i), tn(LLM_TENSOR_ZAYA_ATTN_CONV_DW,  "bias",   i), {n_qk}, 0);
        z.cca_conv_grp     = create_tensor_compat(tn(LLM_TENSOR_CCA_CONV_GRP, "weight", i), tn(LLM_TENSOR_ZAYA_ATTN_CONV_GRP, "weight", i), {n_embd_head, n_embd_head, n_group, d_conv}, TENSOR_NO_SCALE);
        z.cca_conv_grp_b   = create_tensor_compat(tn(LLM_TENSOR_CCA_CONV_GRP, "bias",   i), tn(LLM_TENSOR_ZAYA_ATTN_CONV_GRP, "bias",   i), {n_qk}, 0);
        z.cca_temp         = create_tensor_compat(tn(LLM_TENSOR_CCA_TEMP,     "weight", i), tn(LLM_TENSOR_ZAYA_ATTN_QK_TEMP,  "weight", i), {n_head_kv}, 0);

        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head * n_head, n_embd}, 0);

        z.attn_res_hs = create_tensor(tn(LLM_TENSOR_ATTN_RES_SCALE_HS, "weight", i), {n_embd}, TENSOR_NOT_REQUIRED);
        if (z.attn_res_hs != nullptr) {
            layer.attn_resid_scale   = create_tensor(tn(LLM_TENSOR_ATTN_RESID_SCALE, "weight", i), {n_embd}, 0);
            layer.attn_resid_scale_b = create_tensor(tn(LLM_TENSOR_ATTN_RESID_SCALE, "bias",   i), {n_embd}, 0);
        } else {
            z.attn_res_hs            = create_tensor(tn(LLM_TENSOR_ZAYA_ATTN_RES_H_SCALE, "weight", i), {n_embd}, 0);
            z.attn_res_hb            = create_tensor(tn(LLM_TENSOR_ZAYA_ATTN_RES_H_BIAS,  "weight", i), {n_embd}, 0);
            layer.attn_resid_scale   = create_tensor(tn(LLM_TENSOR_ZAYA_ATTN_RES_R_SCALE, "weight", i), {n_embd}, 0);
            layer.attn_resid_scale_b = create_tensor(tn(LLM_TENSOR_ZAYA_ATTN_RES_R_BIAS,  "weight", i), {n_embd}, 0);
        }

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);

        layer.ffn_gate_inp   = create_tensor_compat(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), tn(LLM_TENSOR_ZAYA_GATE_DOWN, "weight", i), {n_embd, n_router}, 0);
        layer.ffn_gate_inp_b = create_tensor_compat(tn(LLM_TENSOR_FFN_GATE_INP, "bias",   i), tn(LLM_TENSOR_ZAYA_GATE_DOWN, "bias",   i), {n_router}, 0);
        z.router_eda   = create_tensor_compat(tn(LLM_TENSOR_ROUTER_EDA,  "weight", i), tn(LLM_TENSOR_ZAYA_GATE_EDA_SCALE, "weight", i), {n_router}, i == 0 ? TENSOR_NOT_REQUIRED : 0);
        z.router_norm  = create_tensor_compat(tn(LLM_TENSOR_ROUTER_NORM, "weight", i), tn(LLM_TENSOR_ZAYA_GATE_MLP_NORM,  "weight", i), {n_router}, 0);
        z.router_fc1   = create_tensor_compat(tn(LLM_TENSOR_ROUTER_FC1,  "weight", i), tn(LLM_TENSOR_ZAYA_GATE_MLP_FC1,   "weight", i), {n_router, n_router}, 0);
        z.router_fc1_b = create_tensor_compat(tn(LLM_TENSOR_ROUTER_FC1,  "bias",   i), tn(LLM_TENSOR_ZAYA_GATE_MLP_FC1,   "bias",   i), {n_router}, 0);
        z.router_fc2   = create_tensor_compat(tn(LLM_TENSOR_ROUTER_FC2,  "weight", i), tn(LLM_TENSOR_ZAYA_GATE_MLP_FC2,   "weight", i), {n_router, n_router}, 0);
        z.router_fc2_b = create_tensor_compat(tn(LLM_TENSOR_ROUTER_FC2,  "bias",   i), tn(LLM_TENSOR_ZAYA_GATE_MLP_FC2,   "bias",   i), {n_router}, 0);
        // one extra class for the skip expert
        z.router_out   = create_tensor_compat(tn(LLM_TENSOR_ROUTER_OUT,  "weight", i), tn(LLM_TENSOR_ZAYA_GATE_MLP_OUT,   "weight", i), {n_router, n_expert + 1}, 0);
        layer.ffn_exp_probs_b = create_tensor_compat(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias", i), tn(LLM_TENSOR_ZAYA_GATE_BAL_BIAS, "weight", i), {n_expert + 1}, 0);

        create_tensor_gate_up_exps(layer, i, n_embd, n_ff_exp, n_expert, 0);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd, n_expert}, 0);

        z.ffn_res_hs = create_tensor(tn(LLM_TENSOR_FFN_RES_SCALE_HS, "weight", i), {n_embd}, TENSOR_NOT_REQUIRED);
        if (z.ffn_res_hs != nullptr) {
            layer.ffn_resid_scale   = create_tensor(tn(LLM_TENSOR_FFN_RESID_SCALE, "weight", i), {n_embd}, 0);
            layer.ffn_resid_scale_b = create_tensor(tn(LLM_TENSOR_FFN_RESID_SCALE, "bias",   i), {n_embd}, 0);
        } else {
            z.ffn_res_hs            = create_tensor(tn(LLM_TENSOR_ZAYA_FFN_RES_H_SCALE, "weight", i), {n_embd}, 0);
            z.ffn_res_hb            = create_tensor(tn(LLM_TENSOR_ZAYA_FFN_RES_H_BIAS,  "weight", i), {n_embd}, 0);
            layer.ffn_resid_scale   = create_tensor(tn(LLM_TENSOR_ZAYA_FFN_RES_R_SCALE, "weight", i), {n_embd}, 0);
            layer.ffn_resid_scale_b = create_tensor(tn(LLM_TENSOR_ZAYA_FFN_RES_R_BIAS,  "weight", i), {n_embd}, 0);
        }
    }
}

llama_model::memory_layers llama_model_zaya1::get_memory_layers(const llama_memory_params &, const llama_cparams &) const {
    memory_layers res;

    res.attn = [](uint32_t) { return true; };
    res.recr = [](uint32_t) { return true; };

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_zaya1::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

static ggml_tensor * zaya1_residual_scale(ggml_context * ctx, ggml_tensor * hs, ggml_tensor * res,
        ggml_tensor * s_hs, ggml_tensor * s_res, ggml_tensor * b, ggml_tensor * b_hs) {
    if (b_hs != nullptr) {
        return ggml_add(ctx,
                ggml_mul(ctx, ggml_add(ctx, hs, b_hs), s_hs),
                ggml_mul(ctx, ggml_add(ctx, res, b), s_res));
    }
    return ggml_add(ctx, ggml_mul(ctx, hs, s_hs), ggml_add(ctx, ggml_mul(ctx, res, s_res), b));
}

// grouped causal conv1d with kernel 2, as one mul_mat per tap broadcast over the groups
// x: {n_embd_head * n_group, n_t + 1, n_seqs}, w: {n_embd_head (in), n_embd_head (out), n_group, 2}
// returns {n_embd_head * n_group, n_t, n_seqs} with the bias b added
static ggml_tensor * zaya1_conv_grouped(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    const int64_t n_embd_head = w->ne[0];
    const int64_t n_group     = w->ne[2];
    const int64_t n_t         = x->ne[1] - 1;
    const int64_t n_seqs      = x->ne[2];
    GGML_ASSERT(w->ne[3] == 2);

    x = ggml_reshape_4d(ctx, x, n_embd_head, n_group, n_t + 1, n_seqs);
    x = ggml_permute(ctx, x, 0, 2, 1, 3);

    ggml_tensor * x_prev = ggml_view_4d(ctx, x, n_embd_head, n_t, n_group, n_seqs, x->nb[1], x->nb[2], x->nb[3], 0);
    ggml_tensor * x_cur  = ggml_view_4d(ctx, x, n_embd_head, n_t, n_group, n_seqs, x->nb[1], x->nb[2], x->nb[3], x->nb[1]);

    ggml_tensor * w_prev = ggml_view_3d(ctx, w, n_embd_head, n_embd_head, n_group, w->nb[1], w->nb[2], 0);
    ggml_tensor * w_cur  = ggml_view_3d(ctx, w, n_embd_head, n_embd_head, n_group, w->nb[1], w->nb[2], w->nb[3]);

    ggml_tensor * y = ggml_add(ctx, ggml_mul_mat(ctx, w_prev, x_prev), ggml_mul_mat(ctx, w_cur, x_cur));

    y = ggml_add(ctx, ggml_permute(ctx, y, 0, 2, 1, 3), ggml_reshape_2d(ctx, b, n_embd_head, n_group));
    return ggml_reshape_3d(ctx, y, n_embd_head * n_group, n_t, n_seqs);
}

ggml_tensor * llama_model_zaya1::graph::build_cca_block(const llama_model & model, ggml_tensor * cur,
        ggml_tensor * inp_pos, llm_graph_input_mem_hybrid * inp, int il) {
    const auto & layer = model.layers[il];
    const auto & z     = layer.zaya1;

    const auto * mctx_cur = inp->get_recr()->mctx;
    const uint32_t kv_head = mctx_cur->get_head();

    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t zaya_v       = (ubatch.zaya_sf_n_verify > 0 && n_seqs == 1 && (int64_t) ubatch.zaya_sf_n_verify < n_seq_tokens)
        ? (int64_t) ubatch.zaya_sf_n_verify : 0;
    const int64_t n_ver        = zaya_v > 0 ? zaya_v : n_seq_tokens;
    const int64_t n_can        = zaya_v > 0 ? (n_seq_tokens - zaya_v) : 0;
    const int64_t srow0        = (!cparams.rs_replay && mctx_cur->spec_rows_active(ubatch) && n_seqs == 1 && n_ver >= 2)
        ? mctx_cur->get_spec_row_base_for_cell(kv_head)
        : -1;
    const bool    spec_snap    = (srow0 >= 0);
    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

    const int64_t n_embd_head = hparams.n_embd_head_k();
    const int64_t n_head_kv   = hparams.n_head_kv(il);
    const int64_t n_q         = n_embd_head * n_head;
    const int64_t n_qk        = hparams.n_cca_qk;
    const int64_t n_v_half    = hparams.n_embd_v_gqa(il) / 2;
    const int64_t n_hist      = 2 * (hparams.ssm_d_conv - 1);

    ggml_tensor * q_proj = nullptr;
    ggml_tensor * k_proj = nullptr;
    ggml_tensor * v_raw  = nullptr;
    if (z.attn_v_cur && z.attn_v_del) {
        q_proj = build_lora_mm(layer.wq, cur);
        k_proj = build_lora_mm(layer.wk, cur);
        ggml_tensor * v_cur_2d = build_lora_mm(z.attn_v_cur, cur);
        ggml_tensor * v_del_2d = build_lora_mm(z.attn_v_del, cur);
        v_raw = ggml_concat(ctx0, v_cur_2d, v_del_2d, 0);
    } else {
        auto [q, k, v] = build_qkv(layer, cur,
                n_embd_head, n_head, n_embd_head, n_head_kv, n_embd_head, n_head_kv, il, false);
        q_proj = q;
        k_proj = k;
        v_raw  = v;
    }
    ggml_tensor * qk_raw = ggml_concat(ctx0, q_proj, k_proj, 0);
    cb(qk_raw, "cca_qk_raw", il);
    cb(v_raw,  "cca_v_raw",  il);

    const size_t  es    = ggml_element_size(qk_raw);
    const int64_t n_rep = n_head / n_head_kv;

    ggml_tensor * q_raw = ggml_view_4d(ctx0, qk_raw, n_embd_head, n_rep, n_head_kv, n_tokens,
            n_embd_head * es, n_embd_head * n_rep * es, qk_raw->nb[1], 0);
    ggml_tensor * k_raw = ggml_view_4d(ctx0, qk_raw, n_embd_head, 1, n_head_kv, n_tokens,
            n_embd_head * es, n_embd_head * es, qk_raw->nb[1], n_q * es);
    ggml_tensor * q_res = ggml_scale(ctx0, ggml_add(ctx0, q_raw, k_raw), 0.5f); // {n_embd_head, n_rep, n_head_kv, n_tokens}
    ggml_tensor * k_res = nullptr;
    for (int64_t r = 0; r < n_rep; ++r) {
        ggml_tensor * q_r = ggml_view_4d(ctx0, q_res, n_embd_head, 1, n_head_kv, n_tokens,
                q_res->nb[1], q_res->nb[2], q_res->nb[3], r * q_res->nb[1]);
        k_res = k_res ? ggml_add(ctx0, k_res, q_r) : q_r;
    }
    k_res = ggml_scale(ctx0, k_res, 1.0f / n_rep);
    q_res = ggml_reshape_3d(ctx0, q_res, n_embd_head, n_head,    n_tokens);
    k_res = ggml_reshape_3d(ctx0, k_res, n_embd_head, n_head_kv, n_tokens);

    // conv state: the last n_hist raw q/k columns of each sequence
    ggml_tensor * conv_state = mctx_cur->get_r_l(il);
    ggml_tensor * conv_rs    = build_rs(inp->get_recr(), conv_state, hparams.n_embd_r(), n_seqs);
    conv_rs = ggml_reshape_3d(ctx0, conv_rs, n_hist, n_qk, n_seqs);

    ggml_tensor * qk = ggml_view_3d(ctx0, qk_raw, n_qk, n_ver, n_seqs, qk_raw->nb[1], n_ver * qk_raw->nb[1], 0);
    qk = ggml_concat(ctx0, conv_rs, ggml_transpose(ctx0, qk), 0); // {n_hist + n_ver, n_qk, n_seqs}

    // delayed value state: v_del of the previous token
    ggml_tensor * v_state = mctx_cur->get_s_l(il);
    ggml_tensor * v_rs    = build_rs(inp->get_recr(), v_state, hparams.n_embd_s(), n_seqs);
    ggml_tensor * v_del_ext = ggml_concat(ctx0,
            ggml_reshape_3d(ctx0, v_rs, n_v_half, 1, n_seqs),
            ggml_view_3d(ctx0, v_raw, n_v_half, n_ver, n_seqs, v_raw->nb[1], n_ver * v_raw->nb[1], n_v_half * es), 1); // {n_v_half, n_ver + 1, n_seqs}

    {
        const size_t conv_row = ggml_row_size(conv_state->type, n_hist * n_qk);
        const size_t v_row    = ggml_row_size(v_state->type, n_v_half);

        ggml_build_forward_expand(gf, ggml_cpy(ctx0,
                ggml_view_3d(ctx0, qk, n_hist, n_qk, n_seqs, qk->nb[1], qk->nb[2], n_ver * ggml_element_size(qk)),
                ggml_view_2d(ctx0, conv_state, n_hist * n_qk, n_seqs, conv_state->nb[1], kv_head * conv_row)));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0,
                ggml_view_2d(ctx0, v_del_ext, n_v_half, n_seqs, v_del_ext->nb[2], n_ver * v_del_ext->nb[1]),
                ggml_view_2d(ctx0, v_state, n_v_half, n_seqs, v_state->nb[1], kv_head * v_row)));

        if (spec_snap) {
            for (int64_t t = 0; t + 1 < n_ver; ++t) {
                ggml_build_forward_expand(gf, ggml_cpy(ctx0,
                        ggml_view_3d(ctx0, qk, n_hist, n_qk, 1, qk->nb[1], qk->nb[2], (size_t) (t + 1) * ggml_element_size(qk)),
                        ggml_view_1d(ctx0, conv_state, n_hist * n_qk, (size_t) (srow0 + t) * conv_row)));
            }
            ggml_build_forward_expand(gf, ggml_cpy(ctx0,
                    ggml_view_2d(ctx0, v_del_ext, n_v_half, n_ver - 1, v_del_ext->nb[1], v_del_ext->nb[1]),
                    ggml_view_2d(ctx0, v_state, n_v_half, n_ver - 1, v_state->nb[1], (size_t) srow0 * v_row)));
        }
    }

    // depthwise conv, then grouped conv
    // Cast F16/BF16 conv kernel to F32 so GPU GGML_OP_SSM_CONV always stays on GPU.
    ggml_tensor * conv_w = (layer.ssm_conv1d->type != GGML_TYPE_F32)
        ? ggml_cast(ctx0, layer.ssm_conv1d, GGML_TYPE_F32)
        : layer.ssm_conv1d;
    ggml_tensor * qk_conv = ggml_ssm_conv(ctx0, qk, conv_w); // {n_qk, n_ver + 1, n_seqs}
    qk_conv = ggml_add(ctx0, qk_conv, layer.ssm_conv1d_b);
    qk_conv = zaya1_conv_grouped(ctx0, qk_conv, z.cca_conv_grp, z.cca_conv_grp_b); // {n_qk, n_ver, n_seqs}
    if (zaya_v > 0) {
        // single-forward mask canvas starts from the conv state right after anchor token 0
        ggml_tensor * canvas_prev_conv = ggml_view_3d(ctx0, qk, n_hist, n_qk, 1, qk->nb[1], qk->nb[2], ggml_element_size(qk));
        ggml_tensor * qk_can = ggml_view_3d(ctx0, qk_raw, n_qk, n_can, 1, qk_raw->nb[1], n_can * qk_raw->nb[1], (size_t) n_ver * qk_raw->nb[1]);
        ggml_tensor * qk_c = ggml_concat(ctx0, canvas_prev_conv, ggml_transpose(ctx0, qk_can), 0);
        ggml_tensor * qk_conv_c = ggml_ssm_conv(ctx0, qk_c, conv_w);
        qk_conv_c = ggml_add(ctx0, qk_conv_c, layer.ssm_conv1d_b);
        qk_conv_c = zaya1_conv_grouped(ctx0, qk_conv_c, z.cca_conv_grp, z.cca_conv_grp_b);
        qk_conv = ggml_concat(ctx0, qk_conv, qk_conv_c, 1);
    }
    qk_conv = ggml_reshape_2d(ctx0, qk_conv, n_qk, n_tokens);
    cb(qk_conv, "cca_qk_conv", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, qk_conv, n_embd_head, n_head, n_tokens,
            n_embd_head * ggml_element_size(qk_conv), qk_conv->nb[1], 0);
    ggml_tensor * Kcur = ggml_view_3d(ctx0, qk_conv, n_embd_head, n_head_kv, n_tokens,
            n_embd_head * ggml_element_size(qk_conv), qk_conv->nb[1], n_q * ggml_element_size(qk_conv));
    Qcur = ggml_add(ctx0, Qcur, q_res);
    Kcur = ggml_add(ctx0, Kcur, k_res);

    // L2 norm to sqrt(head_dim), then per kv head key temperature
    const float head_scale = sqrtf((float) n_embd_head);
    Qcur = ggml_scale(ctx0, ggml_l2_norm(ctx0, Qcur, 1e-6f), head_scale);
    Kcur = ggml_scale(ctx0, ggml_l2_norm(ctx0, Kcur, 1e-6f), head_scale);
    Kcur = ggml_mul(ctx0, Kcur, ggml_reshape_2d(ctx0, z.cca_temp, 1, n_head_kv));
    cb(Qcur, "cca_q", il);
    cb(Kcur, "cca_k", il);

    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    // value heads: head 0 = current token, head 1 = previous token
    ggml_tensor * v_prev = ggml_view_3d(ctx0, v_del_ext, n_v_half, n_ver, n_seqs,
            v_del_ext->nb[1], v_del_ext->nb[2], 0);
    if (zaya_v > 0) {
        // single-forward mask canvas delayed-V starts from anchor token 0's v_del
        ggml_tensor * v_anchor = ggml_view_3d(ctx0, v_del_ext, n_v_half, 1, 1,
                v_del_ext->nb[1], v_del_ext->nb[2], v_del_ext->nb[1]);
        ggml_tensor * v_prev_c = v_anchor;
        if (n_can > 1) {
            ggml_tensor * v_del_c_prefix = ggml_view_3d(ctx0, v_raw, n_v_half, n_can - 1, 1,
                    v_raw->nb[1], (n_can - 1) * v_raw->nb[1], (size_t) n_ver * v_raw->nb[1] + n_v_half * es);
            v_prev_c = ggml_concat(ctx0, v_anchor, v_del_c_prefix, 1);
        }
        v_prev = ggml_concat(ctx0, v_prev, v_prev_c, 1);
    }
    ggml_tensor * v_cur = ggml_view_3d(ctx0, v_raw, n_v_half, n_seq_tokens, n_seqs, v_raw->nb[1], n_seq_tokens * v_raw->nb[1], 0);
    ggml_tensor * Vcur  = ggml_concat(ctx0, v_cur, v_prev, 0);
    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    cb(Vcur, "cca_v", il);

    return build_attn(inp->get_attn(),
            layer.wo, NULL,
            Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f / sqrtf((float) n_embd_head), il);
}

ggml_tensor * llama_model_zaya1::graph::build_router_moe(const llama_model & model, ggml_tensor * cur,
        ggml_tensor *& router_state, int il) {
    const auto & layer = model.layers[il];
    const auto & z     = layer.zaya1;

    ggml_tensor * r = ggml_add(ctx0, build_lora_mm(layer.ffn_gate_inp, cur), layer.ffn_gate_inp_b);
    if (router_state) {
        r = ggml_add(ctx0, r, ggml_mul(ctx0, router_state, z.router_eda));
    }
    router_state = r;

    r = build_norm(r, z.router_norm, NULL, LLM_NORM_RMS, il);
    r = ggml_gelu_erf(ctx0, ggml_add(ctx0, build_lora_mm(z.router_fc1, r), z.router_fc1_b));
    r = ggml_gelu_erf(ctx0, ggml_add(ctx0, build_lora_mm(z.router_fc2, r), z.router_fc2_b));
    ggml_tensor * logits = build_lora_mm(z.router_out, r); // {n_expert + 1, n_tokens}
    ggml_tensor * probs  = ggml_soft_max(ctx0, logits);
    cb(probs, "router_probs", il);

    const int64_t n_rows = cur->ne[1];
    ggml_tensor * scores = ggml_add(ctx0, probs, layer.ffn_exp_probs_b);
    ggml_tensor * real   = ggml_cont(ctx0, ggml_view_2d(ctx0, scores, n_expert, n_rows, scores->nb[1], 0));
    ggml_tensor * skip   = ggml_view_2d(ctx0, scores, 1, n_rows, scores->nb[1], n_expert * ggml_element_size(scores));
    ggml_tensor * expert = ggml_argsort_top_k(ctx0, real, 1); // {1, n_rows}
    ggml_tensor * best   = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, real, 1, n_expert, n_rows), expert), 1, n_rows);
    ggml_tensor * keep   = ggml_scale_bias(ctx0, ggml_step(ctx0, ggml_sub(ctx0, skip, best)), -1.0f, 1.0f);
    cb(keep, "router_keep", il);

    ggml_tensor * moe = build_moe_ffn(cur,
            nullptr,
            layer.ffn_up_exps,
            layer.ffn_gate_exps,
            layer.ffn_down_exps,
            nullptr,
            n_expert + 1, n_expert_used,
            LLM_FFN_SILU, false,
            0.0f,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX,
            il,
            logits,
            layer.ffn_gate_up_exps,
            expert);

    return ggml_mul(ctx0, moe, keep);
}

llama_model_zaya1::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params) {
    ggml_tensor * cur = build_inp_embd(model.tok_embd);
    cur = ggml_mul(ctx0, ggml_add(ctx0, cur, model.res_scale_in_b), model.res_scale_in);
    cb(cur, "inp_scaled", -1);

    auto * inp = build_inp_mem_hybrid();

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const int64_t zaya_v = (!cparams.training && ubatch.zaya_sf_n_verify > 0 && ubatch.n_seqs == 1 && (int64_t) ubatch.zaya_sf_n_verify < ubatch.n_seq_tokens)
        ? (int64_t) ubatch.zaya_sf_n_verify : 0;

    const bool use_zaya15_fused_graph =
        !cparams.training &&
        inp != nullptr &&
        n_layer > 0 &&
        model.layers[0].zaya1.attn_v_cur != nullptr &&
        model.layers[0].zaya1.attn_v_del != nullptr &&
        model.layers[0].zaya1.attn_res_hb != nullptr &&
        model.layers[0].zaya1.ffn_res_hb != nullptr &&
        std::getenv("LLAMA_ZAYA_LEGACY_GRAPH") == nullptr;

    ggml_tensor * router_state = nullptr;

    if (use_zaya15_fused_graph) {
        const int64_t n_embd_head = hparams.n_embd_head_k();
        const int64_t n_head_0    = hparams.n_head(0);
        const int64_t n_head_kv0  = hparams.n_head_kv(0);
        const int64_t n_kv_groups = n_head_0 / n_head_kv0;
        const int64_t n_embd_q    = n_head_0   * n_embd_head;
        const int64_t n_embd_k    = n_head_kv0 * n_embd_head;
        const int64_t n_embd_v    = n_head_kv0 * hparams.n_embd_head_v();
        const int64_t conv_ch     = n_embd_q + n_embd_k;
        const int64_t conv_grp    = n_head_0 + n_head_kv0;
        const int64_t d_k         = hparams.ssm_d_conv;
        const int64_t g_k         = hparams.ssm_d_conv;
        const int64_t conv_k      = (d_k - 1) + (g_k - 1);

        auto *        inp_attn    = inp->get_attn();
        auto *        inp_recr    = inp->get_recr();
        const auto *  mctx_recr   = inp_recr ? inp_recr->mctx : nullptr;
        const uint32_t kv_head    = mctx_recr ? mctx_recr->get_head() : 0;

        const int64_t n_seq_tok   = ubatch.n_seq_tokens;
        const int64_t n_seqs      = ubatch.n_seqs;
        const int64_t sf_nv       = zaya_v;
        const int64_t sf_nc       = sf_nv > 0 ? (n_seq_tok - sf_nv) : 0;
        const int64_t eff_tok     = sf_nv > 0 ? sf_nv : n_seq_tok;
        const int64_t srow0       = (!cparams.rs_replay && mctx_recr && mctx_recr->spec_rows_active(ubatch) && n_seqs == 1 && eff_tok >= 2)
                                    ? mctx_recr->get_spec_row_base_for_cell(kv_head) : -1;
        const bool    spec_snap   = srow0 >= 0;
        const bool    cca_bs1     = (n_seqs == 1 && n_seq_tok == 1 && sf_nv == 0 &&
                                     mctx_recr && mctx_recr->get_rs_z() < 0 && mctx_recr->get_n_rs() == 1);

        ggml_tensor * inpL = cur;
        for (int il = 0; il < n_layer; ++il) {
            const auto & layer = model.layers[il];
            const auto & z     = layer.zaya1;
            const auto   rp    = model.get_rope_params(cparams, il);

            res->t_layer_inp[il] = inpL;
            ggml_tensor * residual = inpL;

            // 1. Pre-attention RMSNorm
            cur = build_norm(residual, layer.attn_norm, NULL, LLM_NORM_RMS, il);
            cb(cur, "attn_norm", il);

            // 2. ZAYA Compressed Convolutional Attention (CCA) — fusion-aligned topology for KILN & CUDA
            {
                ggml_tensor * q_proj   = build_lora_mm(layer.wq,     cur);
                ggml_tensor * k_proj   = build_lora_mm(layer.wk,     cur);
                ggml_tensor * v_cur_2d = build_lora_mm(z.attn_v_cur, cur);
                ggml_tensor * v_del_2d = build_lora_mm(z.attn_v_del, cur);
                ggml_build_forward_expand(gf, q_proj);
                ggml_build_forward_expand(gf, k_proj);
                ggml_build_forward_expand(gf, v_cur_2d);
                ggml_build_forward_expand(gf, v_del_2d);

                ggml_tensor * qk_flat = ggml_concat(ctx0, q_proj, k_proj, 0);
                ggml_tensor * qk_3d   = ggml_reshape_3d(ctx0, qk_flat, conv_ch, n_seq_tok, n_seqs);

                ggml_tensor * conv_state = mctx_recr->get_r_l(il);
                const uint32_t rs_rows   = (uint32_t) conv_state->ne[1];
                ggml_tensor * conv_rs    = nullptr;
                if (cca_bs1) {
                    ggml_tensor * states = ggml_reshape_2d(ctx0, conv_state, hparams.n_embd_r(), rs_rows);
                    conv_rs = ggml_get_rows(ctx0, states, inp_recr->s_copy_main);
                    ggml_build_forward_expand(gf, conv_rs);
                } else {
                    conv_rs = build_rs(inp_recr, conv_state, hparams.n_embd_r(), n_seqs);
                }
                ggml_tensor * prev_conv = ggml_reshape_3d(ctx0, conv_rs, conv_ch, conv_k, n_seqs);

                ggml_tensor * qk_v   = sf_nv > 0
                    ? ggml_view_3d(ctx0, qk_3d, conv_ch, sf_nv, 1, qk_3d->nb[1], qk_3d->nb[2], 0)
                    : qk_3d;
                ggml_tensor * qk_pad = ggml_concat(ctx0, prev_conv, qk_v, 1);

                ggml_tensor * new_conv = ggml_view_3d(
                    ctx0, qk_pad, conv_ch, conv_k, n_seqs,
                    qk_pad->nb[1], qk_pad->nb[2],
                    (size_t) (qk_pad->ne[1] - conv_k) * qk_pad->nb[1]);
                ggml_build_forward_expand(
                    gf,
                    ggml_cpy(
                        ctx0, new_conv,
                        ggml_view_1d(ctx0, conv_state, ggml_nelements(new_conv),
                                     (size_t) kv_head * conv_k * conv_ch * ggml_element_size(new_conv))));
                if (spec_snap) {
                    const int64_t n_snap = eff_tok - 1;
                    const size_t  el_sz  = ggml_element_size(conv_state);
                    for (int64_t c = 0; c < conv_k; ++c) {
                        ggml_tensor * snap_c = ggml_view_2d(
                            ctx0, qk_pad, conv_ch, n_snap, qk_pad->nb[1],
                            (size_t) (1 + c) * qk_pad->nb[1]);
                        ggml_tensor * dst_c = ggml_view_2d(
                            ctx0, conv_state, conv_ch, n_snap,
                            (size_t) hparams.n_embd_r() * el_sz,
                            (size_t) (srow0 * hparams.n_embd_r() + c * conv_ch) * el_sz);
                        ggml_build_forward_expand(gf, ggml_cpy(ctx0, snap_c, dst_c));
                    }
                }

                auto run_cca_conv = [&](ggml_tensor * pad_in, int64_t slice_tok) -> ggml_tensor * {
                    const int64_t l_mid = (g_k - 1) + slice_tok;
                    ggml_tensor * conv_dw_f32 = layer.ssm_conv1d->type == GGML_TYPE_F32
                        ? layer.ssm_conv1d
                        : ggml_cast(ctx0, layer.ssm_conv1d, GGML_TYPE_F32);
                    ggml_tensor * conv_dw_t = ggml_cont(ctx0, ggml_transpose(ctx0, conv_dw_f32));
                    ggml_tensor * h_dw = nullptr;
                    for (int64_t dt = 0; dt < d_k; ++dt) {
                        ggml_tensor * x_dt = ggml_view_3d(
                            ctx0, pad_in, conv_ch, l_mid, n_seqs,
                            pad_in->nb[1], pad_in->nb[2], (size_t) dt * pad_in->nb[1]);
                        ggml_tensor * w_dt = ggml_view_1d(
                            ctx0, conv_dw_t, conv_ch, (size_t) dt * conv_dw_t->nb[1]);
                        ggml_tensor * term = ggml_mul(ctx0, x_dt, w_dt);
                        h_dw = h_dw ? ggml_add(ctx0, h_dw, term) : term;
                    }
                    if (layer.ssm_conv1d_b) {
                        h_dw = ggml_add(ctx0, h_dw, layer.ssm_conv1d_b);
                    }

                    ggml_tensor * h_dw_4d = ggml_reshape_4d(ctx0, h_dw, n_embd_head, conv_grp, l_mid, n_seqs);
                    ggml_tensor * h_grp_acc = nullptr;
                    for (int64_t dt = 0; dt < g_k; ++dt) {
                        ggml_tensor * h_sl = ggml_view_4d(
                            ctx0, h_dw_4d, n_embd_head, conv_grp, slice_tok, n_seqs,
                            h_dw_4d->nb[1], h_dw_4d->nb[2], h_dw_4d->nb[3],
                            (size_t) dt * h_dw_4d->nb[2]);
                        ggml_tensor * h_dt = (slice_tok == 1 && n_seqs == 1)
                            ? ggml_reshape_4d(ctx0, h_sl, n_embd_head, 1, conv_grp, n_seqs)
                            : ggml_cont(ctx0, ggml_permute(ctx0, h_sl, 0, 2, 1, 3));
                        ggml_tensor * w_dt = ggml_view_3d(
                            ctx0, z.cca_conv_grp, n_embd_head, n_embd_head, conv_grp,
                            z.cca_conv_grp->nb[1], z.cca_conv_grp->nb[2],
                            (size_t) dt * z.cca_conv_grp->nb[3]);
                        ggml_tensor * part = ggml_mul_mat(ctx0, w_dt, h_dt);
                        h_grp_acc = h_grp_acc ? ggml_add(ctx0, h_grp_acc, part) : part;
                    }
                    const int64_t slice_total = slice_tok * n_seqs;
                    ggml_tensor * h_out = (slice_tok == 1)
                        ? ggml_reshape_2d(ctx0, h_grp_acc, conv_ch, slice_total)
                        : ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, h_grp_acc, 0, 2, 1, 3)), conv_ch, slice_total);
                    if (z.cca_conv_grp_b) {
                        h_out = ggml_add(ctx0, h_out, z.cca_conv_grp_b);
                    }
                    return h_out;
                };

                ggml_tensor * h_grp = run_cca_conv(qk_pad, eff_tok);
                if (sf_nv > 0) {
                    ggml_tensor * canvas_prev_conv = ggml_view_3d(
                        ctx0, qk_pad, conv_ch, conv_k, 1,
                        qk_pad->nb[1], qk_pad->nb[2], (size_t) 1 * qk_pad->nb[1]);
                    ggml_tensor * qk_c = ggml_view_3d(
                        ctx0, qk_3d, conv_ch, sf_nc, 1,
                        qk_3d->nb[1], qk_3d->nb[2], (size_t) sf_nv * qk_3d->nb[1]);
                    ggml_tensor * qk_pad_c = ggml_concat(ctx0, canvas_prev_conv, qk_c, 1);
                    ggml_tensor * h_grp_c  = run_cca_conv(qk_pad_c, sf_nc);
                    h_grp = ggml_concat(ctx0, h_grp, h_grp_c, 1);
                }
                ggml_build_forward_expand(gf, h_grp);
                if (!cca_bs1) {
                    ggml_build_forward_expand(gf, ggml_view_1d(ctx0, qk_pad, 1, 0));
                }

                ggml_tensor * q_4d     = ggml_reshape_4d(ctx0, q_proj, n_embd_head, n_kv_groups, n_head_kv0, n_tokens);
                ggml_tensor * k_4d     = ggml_reshape_4d(ctx0, k_proj, n_embd_head, 1, n_head_kv0, n_tokens);
                ggml_tensor * q_res_4d = ggml_scale(ctx0, ggml_add(ctx0, q_4d, k_4d), 0.5f);
                ggml_tensor * q_res    = ggml_reshape_3d(ctx0, q_res_4d, n_embd_head, n_head_0, n_tokens);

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

                Qcur = ggml_rms_norm(ctx0, Qcur, 1e-12f);
                if (cca_bs1) {
                    Qcur = ggml_rope_ext(
                        ctx0, Qcur, inp_pos, rp.factors,
                        rp.n_rot, rp.type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                        rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
                }
                Kcur = ggml_rms_norm(ctx0, Kcur, 1e-12f);
                ggml_tensor * qk_temp = ggml_reshape_3d(ctx0, z.cca_temp, 1, n_head_kv0, 1);
                Kcur = ggml_mul(ctx0, Kcur, qk_temp);
                if (cca_bs1) {
                    Kcur = ggml_rope_ext(
                        ctx0, Kcur, inp_pos, rp.factors,
                        rp.n_rot, rp.type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                        rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
                }
                ggml_build_forward_expand(gf, Qcur);
                ggml_build_forward_expand(gf, Kcur);
                ggml_build_forward_expand(gf, ggml_view_1d(ctx0, q_proj, 1, 0));
                ggml_build_forward_expand(gf, ggml_view_1d(ctx0, k_proj, 1, 0));
                if (!cca_bs1) {
                    ggml_build_forward_expand(gf, ggml_view_1d(ctx0, h_grp, 1, 0));
                }

                const int64_t v_half = n_embd_v / 2;
                ggml_tensor * v_cur_3d = ggml_reshape_3d(ctx0, v_cur_2d, v_half, n_seq_tok, n_seqs);
                ggml_tensor * v_del_3d = ggml_reshape_3d(ctx0, v_del_2d, v_half, n_seq_tok, n_seqs);

                ggml_tensor * v_state = mctx_recr->get_s_l(il);
                ggml_tensor * v_rs    = nullptr;
                if (cca_bs1) {
                    ggml_tensor * v_states = ggml_reshape_2d(ctx0, v_state, hparams.n_embd_s(), rs_rows);
                    v_rs = ggml_get_rows(ctx0, v_states, inp_recr->s_copy_main);
                    ggml_build_forward_expand(gf, v_rs);
                } else {
                    v_rs = build_rs(inp_recr, v_state, hparams.n_embd_s(), n_seqs, nullptr, true);
                }
                ggml_tensor * v_prev = ggml_reshape_3d(ctx0, v_rs, v_half, 1, n_seqs);

                ggml_tensor * v_del_shifted = v_prev;
                if (eff_tok > 1) {
                    ggml_tensor * v_del_prefix = ggml_view_3d(
                        ctx0, v_del_3d, v_half, eff_tok - 1, n_seqs,
                        v_del_3d->nb[1], v_del_3d->nb[2], 0);
                    v_del_shifted = ggml_concat(ctx0, v_prev, v_del_prefix, 1);
                }
                ggml_tensor * v_last = ggml_view_3d(
                    ctx0, v_del_3d, v_half, 1, n_seqs,
                    v_del_3d->nb[1], v_del_3d->nb[2],
                    (size_t) (eff_tok - 1) * v_del_3d->nb[1]);
                ggml_build_forward_expand(
                    gf,
                    ggml_cpy(
                        ctx0, v_last,
                        ggml_view_1d(ctx0, v_state, ggml_nelements(v_last),
                                     (size_t) kv_head * v_half * ggml_element_size(v_last))));
                if (spec_snap) {
                    const int64_t n_snap = eff_tok - 1;
                    ggml_tensor * v_snaps = ggml_view_2d(ctx0, v_del_3d, v_half, n_snap, v_del_3d->nb[1], 0);
                    ggml_tensor * v_dst   = ggml_view_2d(
                        ctx0, v_state, v_half, n_snap,
                        (size_t) hparams.n_embd_s() * ggml_element_size(v_state),
                        (size_t) srow0 * hparams.n_embd_s() * ggml_element_size(v_state));
                    ggml_build_forward_expand(gf, ggml_cpy(ctx0, v_snaps, v_dst));
                }
                if (sf_nv > 0) {
                    ggml_tensor * v_anchor = ggml_view_3d(ctx0, v_del_3d, v_half, 1, 1, v_del_3d->nb[1], v_del_3d->nb[2], 0);
                    ggml_tensor * v_del_c_shifted = v_anchor;
                    if (sf_nc > 1) {
                        ggml_tensor * v_del_c_prefix = ggml_view_3d(
                            ctx0, v_del_3d, v_half, sf_nc - 1, 1,
                            v_del_3d->nb[1], v_del_3d->nb[2], (size_t) sf_nv * v_del_3d->nb[1]);
                        v_del_c_shifted = ggml_concat(ctx0, v_anchor, v_del_c_prefix, 1);
                    }
                    v_del_shifted = ggml_concat(ctx0, v_del_shifted, v_del_c_shifted, 1);
                }

                ggml_tensor * v_full = ggml_concat(ctx0, v_cur_3d, v_del_shifted, 0);
                if (cca_bs1) {
                    ggml_build_forward_expand(gf, v_full);
                }
                ggml_tensor * Vcur = ggml_reshape_3d(ctx0, v_full, n_embd_head, n_head_kv0, n_tokens);

                if (!cca_bs1) {
                    Qcur = ggml_rope_ext(
                        ctx0, Qcur, inp_pos, rp.factors,
                        rp.n_rot, rp.type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                        rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
                    Kcur = ggml_rope_ext(
                        ctx0, Kcur, inp_pos, rp.factors,
                        rp.n_rot, rp.type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                        rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
                }

                cb(Qcur, "Qcur", il);
                cb(Kcur, "Kcur", il);
                cb(Vcur, "Vcur", il);

                cur = build_attn(
                    inp_attn, layer.wo, NULL,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr,
                    1.0f / sqrtf((float) n_embd_head), il);
                cb(cur, "attn_out", il);
            }

            // 3. Post-attention residual scaling
            residual = zaya1_residual_scale(ctx0, cur, residual, z.attn_res_hs, layer.attn_resid_scale, layer.attn_resid_scale_b, z.attn_res_hb);
            cb(residual, "post_attn_res", il);

            // 4. Post-attention RMSNorm + Cross-layer EDA Router + Top-k MoE
            cur = build_norm(residual, layer.ffn_norm, NULL, LLM_NORM_RMS, il);
            cb(cur, "ffn_norm", il);

            ggml_tensor * ffn_par = nullptr;
            {
                ggml_tensor * r_h = ggml_add(ctx0, build_lora_mm(layer.ffn_gate_inp, cur), layer.ffn_gate_inp_b);
                if (il > 0 && router_state != nullptr && z.router_eda != nullptr) {
                    r_h = ggml_add(ctx0, r_h, ggml_mul(ctx0, router_state, z.router_eda));
                }
                router_state = r_h;

                ggml_tensor * r_mlp = build_norm(r_h, z.router_norm, NULL, LLM_NORM_RMS, il);
                r_mlp = ggml_gelu_erf(ctx0, ggml_add(ctx0, build_lora_mm(z.router_fc1, r_mlp), z.router_fc1_b));
                r_mlp = ggml_gelu_erf(ctx0, ggml_add(ctx0, build_lora_mm(z.router_fc2, r_mlp), z.router_fc2_b));
                ggml_tensor * r_logits = build_lora_mm(z.router_out, r_mlp);

                ggml_tensor * r_probs  = ggml_soft_max(ctx0, r_logits);
                ggml_tensor * r_biased = ggml_add(ctx0, r_probs, layer.ffn_exp_probs_b);

                ggml_tensor * selected = ggml_argsort_top_k(ctx0, r_biased, n_expert_used);
                ggml_tensor * weights  = ggml_get_rows(
                    ctx0,
                    ggml_reshape_3d(ctx0, r_probs, 1, n_expert + 1, n_tokens),
                    selected);

                auto zaya_exps_skip_safe = [&](const ggml_tensor * w) -> bool {
                    const llama_littlebit_linear * lb = find_littlebit_linear(w);
                    if (!lb) { return false; }
                    if (lb->bias || lb->shared.u || lb->se_ids || lb->se_weights ||
                        lb->tucker.is_active() || lb->primary.u ||
                        lb->tequila.packed || lb->tequila.is_bitcos() || lb->tdmoe.core) {
                        return false;
                    }
                    return lb->flute.packed != nullptr ||
                           lb->qtip.packed_bits != nullptr || lb->nestquant_e8.codes != nullptr;
                };
                const bool can_zero_compute_skip =
                    zaya_exps_skip_safe(layer.ffn_up_exps) &&
                    zaya_exps_skip_safe(layer.ffn_gate_exps) &&
                    zaya_exps_skip_safe(layer.ffn_down_exps);

                ggml_tensor * idx_f    = ggml_cast(ctx0, selected, GGML_TYPE_F32);
                ggml_tensor * valid_2d = ggml_clamp(ctx0, ggml_scale_bias(ctx0, idx_f, -1.0f, float(n_expert)), 0.0f, 1.0f);
                ggml_tensor * valid_f  = ggml_reshape_3d(ctx0, valid_2d, 1, n_expert_used, n_tokens);
                weights = ggml_mul(ctx0, weights, valid_f);
                ggml_tensor * safe_idx = nullptr;
                if (can_zero_compute_skip) {
                    ggml_tensor * skip_f = ggml_add(ctx0, ggml_mul(ctx0, idx_f, valid_2d), ggml_scale_bias(ctx0, valid_2d, 1.0f, -1.0f));
                    safe_idx = ggml_cast(ctx0, skip_f, GGML_TYPE_I32);
                } else {
                    safe_idx = ggml_cast(ctx0, ggml_clamp(ctx0, idx_f, 0.0f, float(n_expert - 1)), GGML_TYPE_I32);
                }
                ggml_build_forward_expand(gf, weights);
                ggml_build_forward_expand(gf, safe_idx);

                ggml_tensor * cur_3d = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);
                ggml_tensor * y_tk_up   = nullptr;
                ggml_tensor * y_tk_gate = nullptr;
                build_tucker_gate_up_pre(layer.ffn_up_exps, layer.ffn_gate_exps, cur_3d, safe_idx, y_tk_up, y_tk_gate);
                ggml_tensor * up   = build_lora_mm_id(layer.ffn_up_exps,   cur_3d, safe_idx, nullptr, true, il, /*skip_tucker=*/false, y_tk_up);
                ggml_tensor * gate = build_lora_mm_id(layer.ffn_gate_exps, cur_3d, safe_idx, nullptr, true, il, /*skip_tucker=*/false, y_tk_gate);
                ggml_tensor * par  = ggml_swiglu_split(ctx0, gate, up);
                ggml_build_forward_expand(gf, par);
                ggml_build_forward_expand(gf, ggml_view_1d(ctx0, cur, 1, 0));
                if (y_tk_up)   { ggml_build_forward_expand(gf, ggml_view_1d(ctx0, y_tk_up,   1, 0)); }
                if (y_tk_gate) { ggml_build_forward_expand(gf, ggml_view_1d(ctx0, y_tk_gate, 1, 0)); }
                ffn_par = par;
                ggml_tensor * y_tk_down = build_tucker_down_hoist(layer.ffn_down_exps, par, safe_idx, weights);
                ggml_tensor * exps      = build_lora_mm_id(layer.ffn_down_exps, par, safe_idx, nullptr, true, il, /*skip_tucker=*/(y_tk_down != nullptr));
                ggml_tensor * moe_out   = (n_expert_used == 1)
                    ? ggml_reshape_2d(ctx0, ggml_mul(ctx0, exps, weights), n_embd, n_tokens)
                    : ggml_dsv4_moe_wsum(ctx0, exps, weights);
                if (y_tk_down) {
                    moe_out = ggml_add(ctx0, moe_out, y_tk_down);
                }
                cur = moe_out;
                cb(cur, "ffn_moe_out", il);
            }

            // 5. Post-MLP residual scaling
            inpL = zaya1_residual_scale(ctx0, cur, residual, z.ffn_res_hs, layer.ffn_resid_scale, layer.ffn_resid_scale_b, z.ffn_res_hb);
            inpL = build_cvec(inpL, il);
            cb(inpL, "l_out", il);
            ggml_build_forward_expand(gf, inpL);
            if (ffn_par) {
                ggml_build_forward_expand(gf, ggml_view_1d(ctx0, ffn_par, 1, 0));
            }
        }
        cur = inpL;
    } else {
    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        const auto & z     = layer.zaya1;

        res->t_layer_inp[il] = cur;

        ggml_tensor * residual = cur;

        cur = build_norm(cur, layer.attn_norm, NULL, LLM_NORM_RMS, il);
        cur = build_cca_block(model, cur, inp_pos, inp, il);
        cb(cur, "attn_out", il);

        if (il == n_layer - 1 && inp_out_ids && zaya_v == 0) {
            cur          = ggml_get_rows(ctx0, cur,          inp_out_ids);
            residual     = ggml_get_rows(ctx0, residual,     inp_out_ids);
            if (router_state) {
                router_state = ggml_get_rows(ctx0, router_state, inp_out_ids);
            }
        }

        residual = zaya1_residual_scale(ctx0, cur, residual, z.attn_res_hs, layer.attn_resid_scale, layer.attn_resid_scale_b, z.attn_res_hb);

        cur = build_norm(residual, layer.ffn_norm, NULL, LLM_NORM_RMS, il);
        cur = build_router_moe(model, cur, router_state, il);
        cb(cur, "ffn_moe_out", il);

        cur = zaya1_residual_scale(ctx0, cur, residual, z.ffn_res_hs, layer.ffn_resid_scale, layer.ffn_resid_scale_b, z.ffn_res_hb);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);
    }
    }

    if (zaya_v > 0) {
        // single-forward mode: capture all (verify + canvas) post-norm rows in t_embd_raw before slicing for lm_head
        cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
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
        if (use_zaya15_fused_graph && inp_out_ids) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
        }
        cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
        cb(cur, "result_norm", -1);
        res->t_embd = cur;

        if (!cparams.training && (model.zaya_diff_output != nullptr || cparams.n_spec_rollback > 0)) {
            ggml_tensor * embd_raw = ggml_cont(ctx0, cur);
            cb(embd_raw, "result_embd_raw", -1);
            res->t_embd_raw = embd_raw;
            ggml_build_forward_expand(gf, embd_raw);
        }
    }

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
