// dots.ocr vision encoder (dots_vit)
//
// dots.ocr's vision tower is a Qwen2.5-VL-style ViT — Conv2d patchify, RMSNorm
// pre-norm blocks, fused-QKV attention, SwiGLU MLP, 2D vision RoPE — but with
// these differences from Qwen2/2.5-VL:
//   - a single Conv2d patchify (temporal_patch_size = 1) plus a patch bias and a
//     post-patchify RMSNorm (pre_ln); NOT the dual-conv temporal merge.
//   - FULL (bidirectional) attention everywhere; there is no window-attention
//     pattern (so no window mask).
//   - NO biases on the attention / MLP projections.
//   - a post-trunk RMSNorm (post_ln) followed by a Qwen2-VL-style LayerNorm
//     merger: ln_q (LayerNorm) -> 2x2 spatial merge -> Linear -> GELU -> Linear.
// The LLM half is a plain Qwen2-1.5B (1D RoPE) handled outside mtmd, so
// mtmd_decode_use_mrope() must return false for this projector.

#include "models.h"

ggml_cgraph * clip_graph_dots_ocr::build() {
    GGML_ASSERT(model.class_embedding == nullptr);

    const int  batch_size       = 1;
    const int  n_pos            = n_patches;
    const int  num_position_ids = n_pos * 4; // 2D vision RoPE: 4 dims per position

    const norm_type norm_t = NORM_TYPE_RMS;
    int mrope_sections[4] = {d_head / 4, d_head / 4, d_head / 4, d_head / 4};

    ggml_tensor * inp_raw = build_inp_raw();

    // --- single Conv2d patchify (temporal_patch_size = 1) ---
    ggml_tensor * inp = ggml_conv_2d(ctx0, model.patch_embeddings_0, inp_raw, patch_size, patch_size, 0, 0, 1, 1);

    GGML_ASSERT(img.nx % (patch_size * 2) == 0);
    GGML_ASSERT(img.ny % (patch_size * 2) == 0);

    // reorder raster patches into 2x2-block order so the merger's reshape groups
    // each spatial 2x2 block (same layout as Qwen2-VL, minus the temporal conv).
    {
        inp = ggml_permute(ctx0, inp, 1, 2, 0, 3);  // [w, h, c, b] -> [c, w, h, b]
        inp = ggml_cont_4d(
            ctx0, inp,
            n_embd * 2, n_patches_x / 2, n_patches_y, batch_size);
        inp = ggml_reshape_4d(
            ctx0, inp,
            n_embd * 2, n_patches_x / 2, 2, batch_size * (n_patches_y / 2));
        inp = ggml_permute(ctx0, inp, 0, 2, 1, 3);
        inp = ggml_cont_3d(
            ctx0, inp,
            n_embd, n_patches_x * n_patches_y, batch_size);
    }

    // patch bias (broadcast over the patch axis)
    if (model.patch_bias) {
        inp = ggml_add(ctx0, inp, model.patch_bias);
        cb(inp, "patch_bias", -1);
    }

    // vision RoPE positions (filled by clip_image_batch_encode set_input)
    ggml_tensor * positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, num_position_ids);
    ggml_set_name(positions, "positions");
    ggml_set_input(positions);

    ggml_tensor * inpL = inp;

    // pre-layernorm (patchifier.norm, RMSNorm)
    if (model.pre_ln_w) {
        inpL = build_norm(inpL, model.pre_ln_w, model.pre_ln_b, norm_t, eps, -1);
    }

    for (int il = 0; il < n_layer; il++) {
        const auto & layer = model.layers[il];

        ggml_tensor * cur = inpL; // residual

        // layernorm1 (RMSNorm)
        cur = build_norm(cur, layer.ln_1_w, layer.ln_1_b, norm_t, eps, il);
        cb(cur, "ln1", il);

        // self-attention (no projection biases, full attention, 2D vision RoPE)
        {
            ggml_tensor * Qcur = ggml_mul_mat(ctx0, layer.q_w, cur);
            ggml_tensor * Kcur = ggml_mul_mat(ctx0, layer.k_w, cur);
            ggml_tensor * Vcur = ggml_mul_mat(ctx0, layer.v_w, cur);

            Qcur = ggml_reshape_3d(ctx0, Qcur, d_head, n_head, n_patches);
            Kcur = ggml_reshape_3d(ctx0, Kcur, d_head, n_head, n_patches);
            Vcur = ggml_reshape_3d(ctx0, Vcur, d_head, n_head, n_patches);

            Qcur = ggml_rope_multi(
                ctx0, Qcur, positions, nullptr,
                d_head / 2, mrope_sections, GGML_ROPE_TYPE_VISION, 32768, hparams.rope_theta, 1, 0, 1, 32, 1);
            Kcur = ggml_rope_multi(
                ctx0, Kcur, positions, nullptr,
                d_head / 2, mrope_sections, GGML_ROPE_TYPE_VISION, 32768, hparams.rope_theta, 1, 0, 1, 32, 1);
            cb(Qcur, "Qcur_rope", il);
            cb(Kcur, "Kcur_rope", il);

            // full attention: no mask
            cur = build_attn(layer.o_w, layer.o_b,
                Qcur, Kcur, Vcur, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);
        }

        // residual 1
        cur = ggml_add(ctx0, cur, inpL);
        inpL = cur;

        // layernorm2 (RMSNorm)
        cur = build_norm(cur, layer.ln_2_w, layer.ln_2_b, norm_t, eps, il);
        cb(cur, "ffn_inp_normed", il);

        // SwiGLU MLP: down(silu(gate) * up)
        cur = build_ffn(cur,
            layer.ff_up_w,   layer.ff_up_b,
            layer.ff_gate_w, layer.ff_gate_b,
            layer.ff_down_w, layer.ff_down_b,
            hparams.ffn_op, il);
        cb(cur, "ffn_out", il);

        // residual 2
        cur = ggml_add(ctx0, inpL, cur);
        inpL = cur;
    }

    // post-trunk RMSNorm
    if (model.post_ln_w) {
        inpL = build_norm(inpL, model.post_ln_w, model.post_ln_b, norm_t, eps, n_layer);
    }

    // --- merger / projector ---
    // ln_q is a LayerNorm applied on the per-patch features BEFORE the 2x2 merge
    ggml_tensor * embeddings = build_norm(inpL, model.mm_input_norm_w, model.mm_input_norm_b, NORM_TYPE_NORMAL, 1e-5f, -1);
    // 2x2 spatial merge: [n_embd, n_pos] -> [n_embd*4, n_pos/4]
    embeddings = ggml_reshape_3d(ctx0, embeddings, n_embd * 4, n_pos / 4, batch_size);
    // mlp.0 (Linear) -> GELU -> mlp.2 (Linear)
    embeddings = build_ffn(embeddings,
                        model.mm_0_w, model.mm_0_b,
                        nullptr, nullptr,
                        model.mm_1_w, model.mm_1_b,
                        FFN_GELU, -1);
    cb(embeddings, "projected", -1);

    ggml_build_forward_expand(gf, embeddings);

    return gf;
}
