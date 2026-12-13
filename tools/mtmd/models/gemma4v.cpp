#include "models.h"
#include <cmath>

// GEMMA-4'S VISION TOWER.
//
// Ported from upstream llama.cpp (tools/mtmd/models/gemma4v.cpp). Three things
// make it not a SigLIP tower, and each is why this file exists rather than
// another arm in siglip.cpp:
//
//   1. TWO POSITION TABLES, not one. `v.position_embd.weight` is
//      [n_embd, n_pos, 2]: one lookup table for the patch's column and one for
//      its row, added separately. SigLIP's single learned 1D table cannot
//      express that.
//   2. 2D RoPE INSIDE EVERY LAYER, on top of the learned tables, with the first
//      half of each head's dims rotated by x and the second half by y.
//   3. POOL, SCALE, NORM, PROJECT. The tokens are average-pooled by n_merge,
//      scaled by sqrt(n_embd), RMS-normed and projected once. The gemma3 path
//      pools too but normalises with a soft-embedding weight this file does not
//      have.
//
// Upstream uses ggml_rope_set_offset to rotate the two halves in one op. This
// fork has no such API, so the halves are roped as explicit views and
// concatenated, which is what build_rope_2d already does for other towers and
// is the same arithmetic.

ggml_cgraph * clip_graph_gemma4v::build() {
    ggml_tensor * inp_raw = build_inp_raw();

    // patches = 2 * (patches - 0.5), i.e. [0,1] -> [-1,1]
    inp_raw = ggml_scale_bias(ctx0, inp_raw, 2.0f, -1.0f);
    ggml_set_name(inp_raw, "inp_raw_scaled");

    ggml_tensor * inp = ggml_conv_2d(ctx0, model.patch_embeddings_0, inp_raw, patch_size, patch_size, 0, 0, 1, 1);
    inp = ggml_reshape_3d(ctx0, inp, n_patches, n_embd, 1);
    inp = ggml_cont(ctx0, ggml_transpose(ctx0, inp));
    ggml_set_name(inp, "inp");
    // note: no patch bias

    ggml_tensor * pos_x = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_patches);
    ggml_set_name(pos_x, "pos_x");
    ggml_set_input(pos_x);

    ggml_tensor * pos_y = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_patches);
    ggml_set_name(pos_y, "pos_y");
    ggml_set_input(pos_y);

    {
        const int64_t pos_size = model.position_embeddings->ne[1];
        const size_t  nb1      = ggml_row_size(model.position_embeddings->type, n_embd);

        // TABLE ORDER: x first, y second, as upstream. Both halves were dumped
        // from gemma-4-26B-A4B-it's mmproj and both carry real per-row variation
        // (mean |w| 0.0095 and 0.0096, adjacent rows differ by 0.015), so
        // neither is a padding block and the order is not detectable from the
        // data. Swapping them changed no answer in the probe set.
        ggml_tensor * tbl_x = ggml_view_2d(ctx0, model.position_embeddings, n_embd, pos_size, nb1, 0);
        ggml_tensor * tbl_y = ggml_view_2d(ctx0, model.position_embeddings, n_embd, pos_size, nb1, pos_size * nb1);

        inp = ggml_add(ctx0, inp, ggml_get_rows(ctx0, tbl_x, pos_x));
        inp = ggml_add(ctx0, inp, ggml_get_rows(ctx0, tbl_y, pos_y));
        cb(inp, "pos_embd", -1);
    }

    // 2D RoPE, NeoX ordering: first half of the head dims by x, second by y.
    auto add_pos = [&](ggml_tensor * cur, const clip_layer &) {
        const int64_t n_dim  = cur->ne[0];
        const int64_t n_head = cur->ne[1];
        const int64_t n_pos  = cur->ne[2];

        ggml_tensor * first = ggml_view_3d(ctx0, cur,
            n_dim/2, n_head, n_pos,
            ggml_row_size(cur->type, n_dim),
            ggml_row_size(cur->type, n_dim*n_head),
            0);
        first = ggml_rope_ext(ctx0, ggml_cont(ctx0, first), pos_x, nullptr,
            n_dim/2, GGML_ROPE_TYPE_NEOX, 0, hparams.rope_theta,
            1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        ggml_tensor * second = ggml_view_3d(ctx0, cur,
            n_dim/2, n_head, n_pos,
            ggml_row_size(cur->type, n_dim),
            ggml_row_size(cur->type, n_dim*n_head),
            n_dim/2 * ggml_element_size(cur));
        second = ggml_rope_ext(ctx0, ggml_cont(ctx0, second), pos_y, nullptr,
            n_dim/2, GGML_ROPE_TYPE_NEOX, 0, hparams.rope_theta,
            1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        return ggml_concat(ctx0, first, second, 0);
    };

    // kq_scale is 1 for this tower (the scaling is folded into the trained
    // weights); it is set in clip_graph's constructor because this fork makes
    // the member const.
    ggml_tensor * cur = build_vit(
                        inp, n_patches,
                        NORM_TYPE_RMS,
                        hparams.ffn_op,
                        nullptr, // the learned position embeddings are added above
                        add_pos);

    // Gemma4VisionPooler
    {
        const int kernel_size = hparams.n_merge;
        GGML_ASSERT(kernel_size > 0);

        cur = ggml_cont_4d(ctx0, ggml_transpose(ctx0, cur), n_patches_x, n_patches_y, n_embd, 1);
        cur = ggml_pool_2d(ctx0, cur, GGML_OP_POOL_AVG,
                           kernel_size, kernel_size, kernel_size, kernel_size, 0, 0);
        const int out_x = n_patches_x / kernel_size;
        const int out_y = n_patches_y / kernel_size;
        cur = ggml_reshape_3d(ctx0, cur, out_x * out_y, n_embd, 1);
        cur = ggml_cont(ctx0, ggml_transpose(ctx0, cur));
        cur = ggml_scale(ctx0, cur, sqrtf((float) n_embd));
        cb(cur, "pooled", -1);
    }

    // hidden_states = (hidden_states - std_bias) * std_scale
    if (model.std_bias && model.std_scale) {
        cur = ggml_sub(ctx0, cur, model.std_bias);
        cur = ggml_mul(ctx0, cur, model.std_scale);
        cb(cur, "std_scaled", -1);
    }

    // Gemma4MultimodalEmbedder: embedding_pre_projection_norm, then one matmul.
    {
        cur = ggml_rms_norm(ctx0, cur, hparams.eps);
        cur = ggml_mul_mat(ctx0, model.mm_input_proj_w, cur);
        cb(cur, "projected", -1);
    }

    ggml_build_forward_expand(gf, cur);
    return gf;
}
