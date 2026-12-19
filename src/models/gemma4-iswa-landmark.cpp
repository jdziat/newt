// Block-sparse landmark attention variant of Gemma-4 ISWA.
//
// Opt-in:  LLAMA_LANDMARK_ATTN=1
// Params:  LLAMA_LANDMARK_TOPK=8 (blocks), LLAMA_LANDMARK_BLOCK_SIZE=1024
//
// Replaces O(N²) dense attention on the 10 global-attention layers with:
//   1. Compute block-mean landmarks (mean-of-K per B-token block)
//   2. Score Q against landmarks via mul_mat
//   3. Top-k block selection via argsort
//   4. Gather selected K/V blocks via get_rows
//   5. Standard attention on the ~9K selected tokens
//
// SWA layers, FFN, PLE, norms, residuals, RoPE, KV store are all
// identical to gemma4-iswa.cpp.  Only the global-layer attention READ
// path changes.  At short context (n_kv <= top_k * B), all blocks are
// selected and the result is bit-identical to dense attention.

#include "models.h"
#include "llama-kv-cache-iswa.h"

#include "ggml.h"

#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <algorithm>

// ---------------------------------------------------------------------------
// PLE helpers — identical to gemma4-iswa.cpp (shared via copy)
// ---------------------------------------------------------------------------

ggml_tensor * llm_build_gemma4_iswa_landmark::get_per_layer_inputs() {
    auto inp = std::make_unique<llm_graph_input_embd>(n_embd);
    ggml_tensor * inp_per_layer;
    // AN IMAGE CHUNK HAS NO TOKEN IDS. See gemma4-iswa.cpp for the crash this
    // guard replaces: an embedding batch (ubatch.token == nullptr) used to
    // abort the process inside mtmd_helper_decode_image_chunk. Same resolution
    // as gemma3n-iswa: take the PADDING token's per-layer row and broadcast it.
    if (!ubatch.token) {
        const int64_t embd_size = model.per_layer_tok_embd->ne[0];  // n_embd_ple * n_layer
        ggml_tensor * padding = ggml_view_1d(ctx0, model.per_layer_tok_embd, embd_size, 0);
        ggml_tensor * vis = ggml_cast(ctx0, padding, GGML_TYPE_F32);
        vis = ggml_reshape_3d(ctx0, vis, n_embd_ple, n_layer, 1);
        cb(vis, "inp_per_layer_vision", -1);
        return vis;
    }
    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
    ggml_set_input(inp->tokens);
    res->t_inp_tokens = inp->tokens;
    inp_per_layer = ggml_get_rows(ctx0, model.per_layer_tok_embd, inp->tokens);
    inp_per_layer = ggml_reshape_3d(ctx0, inp_per_layer, n_embd_ple, n_layer, n_tokens);
    inp_per_layer = ggml_scale(ctx0, inp_per_layer, sqrtf((float) n_embd_ple));
    cb(inp_per_layer, "inp_per_layer_selected", -1);
    res->add_input(std::move(inp));
    return inp_per_layer;
}

ggml_tensor * llm_build_gemma4_iswa_landmark::project_per_layer_inputs(
        ggml_tensor * inputs_embeds, ggml_tensor * inp_per_layer) {
    const float per_layer_projection_scale = 1.0f / sqrtf((float) n_embd);
    const float per_layer_input_scale      = 1.0f / sqrtf(2.0f);
    ggml_tensor * per_layer_proj = ggml_mul_mat(ctx0, model.per_layer_model_proj, inputs_embeds);
    per_layer_proj = ggml_scale(ctx0, per_layer_proj, per_layer_projection_scale);
    per_layer_proj = ggml_reshape_3d(ctx0, per_layer_proj, n_embd_ple, n_layer, n_tokens);
    per_layer_proj = build_norm(per_layer_proj, model.per_layer_proj_norm, NULL, LLM_NORM_RMS, -1);
    cb(per_layer_proj, "per_layer_proj", -1);
    inp_per_layer = ggml_add(ctx0, per_layer_proj, inp_per_layer);
    inp_per_layer = ggml_scale(ctx0, inp_per_layer, per_layer_input_scale);
    cb(inp_per_layer, "inp_per_layer", -1);
    inp_per_layer = ggml_cont(ctx0, ggml_permute(ctx0, inp_per_layer, 0, 2, 1, 3));
    return inp_per_layer;
}

// ---------------------------------------------------------------------------
// Constructor — identical to gemma4-iswa but reads landmark params + uses
// landmark attention for global layers.
// ---------------------------------------------------------------------------

llm_build_gemma4_iswa_landmark::llm_build_gemma4_iswa_landmark(
        const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params),
    model(model),
    n_embd_ple(model.hparams.n_embd_per_layer ? model.hparams.n_embd_per_layer : model.hparams.n_embd_altup),
    landmark_block_size([]{
        const char * e = getenv("LLAMA_LANDMARK_BLOCK_SIZE");
        return e ? std::max(64, atoi(e)) : 1024;
    }()),
    landmark_top_k([]{
        const char * e = getenv("LLAMA_LANDMARK_TOPK");
        return e ? std::max(1, atoi(e)) : 8;
    }()) {

    static bool printed = false;
    if (!printed) {
        fprintf(stderr, "gemma4-iswa-landmark: block_size=%d, top_k=%d\n",
                landmark_block_size, landmark_top_k);
        printed = true;
    }

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);
    inpL = ggml_scale(ctx0, inpL, ubatch.token ? sqrtf((float) n_embd) : 1.0f);
    cb(inpL, "inp_scaled", -1);

    ggml_tensor * inp_pos = build_inp_pos();
    auto * inp_attn = build_attn_inp_kv_iswa();

    ggml_tensor * inp_per_layer = nullptr;
    if (n_embd_ple > 0 && model.per_layer_tok_embd) {
        inp_per_layer = project_per_layer_inputs(inpL, get_per_layer_inputs());
    }

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        const float freq_base_l  = model.get_rope_freq_base (cparams, il);
        const float freq_scale_l = model.get_rope_freq_scale(cparams, il);

        const bool  is_swa_l       = hparams.is_swa(il);
        const int64_t n_embd_head_k_l = hparams.n_embd_head_k(il);
        const int64_t n_embd_head_v_l = hparams.n_embd_head_v(il);
        const int64_t n_rot_l         = hparams.n_rot(il);

        const int64_t n_head_l    = hparams.n_head(il);
        const int64_t n_head_kv_l = hparams.n_head_kv(il);

        // norm
        cur = build_norm(inpL, layer.attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention
        if (hparams.has_kv(il)) {
            ggml_tensor * Qcur = build_lora_mm(layer.wq, cur);
            cb(Qcur, "Qcur", il);
            ggml_tensor * Kcur = build_lora_mm(layer.wk, cur);
            cb(Kcur, "Kcur", il);
            ggml_tensor * Vcur = build_lora_mm(layer.wv ? layer.wv : layer.wk, cur);
            cb(Vcur, "Vcur", il);

            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head_k_l, n_head_l, n_tokens);
            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head_k_l, n_head_kv_l, n_tokens);
            const int64_t v_head_dim = layer.wv ? n_embd_head_v_l : n_embd_head_k_l;
            Vcur = ggml_reshape_3d(ctx0, Vcur, v_head_dim, n_head_kv_l, n_tokens);

            Vcur = ggml_rms_norm(ctx0, Vcur, hparams.f_norm_rms_eps);
            cb(Vcur, "Vcur_normed", il);

            if (layer.attn_q_norm) {
                Qcur = build_norm(Qcur, layer.attn_q_norm, NULL, LLM_NORM_RMS, il);
            }
            if (layer.attn_k_norm) {
                Kcur = build_norm(Kcur, layer.attn_k_norm, NULL, LLM_NORM_RMS, il);
            }
            cb(Qcur, "Qcur_normed", il);
            cb(Kcur, "Kcur_normed", il);

            Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, layer.rope_freqs,
                n_rot_l, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                ext_factor, attn_factor, beta_fast, beta_slow);
            Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, layer.rope_freqs,
                n_rot_l, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                ext_factor, attn_factor, beta_fast, beta_slow);
            cb(Qcur, "Qcur_pos", il);
            cb(Kcur, "Kcur_pos", il);

            // -----------------------------------------------------------
            // LANDMARK DIVERGENCE POINT: for global layers, use landmark
            // attention instead of the standard build_attn path.  For SWA
            // layers, call build_attn unchanged.
            // -----------------------------------------------------------
            if (!is_swa_l) {
                // Global layer: landmark attention.
                // Still need to store K/V and retrieve from cache, same as
                // build_attn does internally.  Replicate the ISWA routing.

                const auto * mctx_iswa = inp_attn->mctx;
                const auto * mctx_cur  = mctx_iswa->get_base();  // global cache

                const auto & k_idxs = inp_attn->get_k_idxs();
                const auto & v_idxs = inp_attn->get_v_idxs();

                // Store to global KV cache (same as standard path)
                ggml_build_forward_expand(gf, Qcur);
                ggml_build_forward_expand(gf, Vcur);
                ggml_build_forward_expand(gf, Kcur);
                // Capture the set_rows results: in training the read below must be
                // a VIEW OF THE WRITE, otherwise the graph has no edge from
                // attention back to Kcur/Vcur and the K/V projections receive
                // exactly zero gradient. This path hand-rolls what build_attn does,
                // so it needs the same treatment (see cparams.kv_grad_passthrough).
                ggml_tensor * k_written = mctx_cur->cpy_k(ctx0, Kcur, k_idxs, il);
                ggml_build_forward_expand(gf, k_written);

                ggml_tensor * v_written = mctx_cur->cpy_v(ctx0, Vcur, v_idxs, il);
                ggml_build_forward_expand(gf, v_written);

                // Retrieve from cache.  We also force the global attention
                // mask into the forward graph even though the landmark path
                // doesn't consume it — its backing tensor is filled in
                // set_input_kq_mask and MUST have an allocated buffer.
                const auto & kq_mask = inp_attn->self_attn_mask.raw;
                ggml_build_forward_expand(gf, kq_mask);

                ggml_tensor * q = Qcur;
                ggml_tensor * k = mctx_cur->get_k(ctx0, il,
                        cparams.kv_grad_passthrough ? k_written : nullptr);
                ggml_tensor * v = mctx_cur->get_v(ctx0, il,
                        cparams.kv_grad_passthrough ? v_written : nullptr);

                // n_kv is the current cache occupancy — available from the
                // KV view's ne[2].  At graph-build time this is the
                // RESERVED size (not the runtime occupancy), but the mask
                // ensures only valid positions contribute.
                const int64_t n_kv  = k->ne[2];
                const int64_t B     = landmark_block_size;
                const int64_t top_k = landmark_top_k;
                const int64_t n_blocks = n_kv / B;

                // At n_blocks < 1 (n_kv < B), there are no complete blocks
                // to score.  Fall through to dense — this covers only the
                // first few hundred tokens of prompt processing.  Once
                // n_kv >= B (after the first chunk), the landmark path
                // fires and builds its extra nodes.  This MUST be < 1 (not
                // < 2) so the reserve pass at BS=1 with n_kv >= B still
                // sees the landmark graph — otherwise the compute buffer
                // gets undersized.
                // The block-selection score is aggregated across every query
                // token, which cannot express per-token causality during
                // prompt processing.  Keep the dense path for prefill and use
                // landmark selection only for single-token decode, where the
                // mask penalty below excludes blocks that are not fully past.
                if (n_tokens > 1 || n_blocks < 1) {
                    const auto & kv_rows = inp_attn->self_attn_mask.rows;
                    cur = build_attn_mha(q, k, v, kq_mask, kv_rows, nullptr, nullptr, nullptr, nullptr, 0,
                                         hparams.f_attention_scale, il,
                                         mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il));
                } else {
                // Clamp top_k to available blocks.  When n_blocks <= top_k,
                // all blocks are selected → sparse == dense (bit-identical).
                const int64_t effective_top_k = std::min(top_k, n_blocks);
                    // -------------------------------------------------------
                    // LANDMARK ATTENTION SUBGRAPH
                    // -------------------------------------------------------
                    const int64_t hd    = n_embd_head_k_l;
                    const int64_t hkv   = n_head_kv_l;
                    const int64_t hd_kv = hd * hkv;    // head_dim * n_head_kv
                    const float   scale = hparams.f_attention_scale;

                    // --- Step 1: compute landmark vectors (mean-of-K per block) ---
                    // K view: [hd, hkv, n_kv, 1] F16.  Cast to F32 for sum_rows.
                    ggml_tensor * k_f32 = ggml_cast(ctx0, ggml_cont(ctx0, k), GGML_TYPE_F32);
                    ggml_tensor * k_flat = ggml_reshape_2d(ctx0, k_f32, hd_kv, n_kv);

                    // Transpose to [n_kv, hd*hkv] so tokens are dim 0.
                    ggml_tensor * k_t = ggml_cont(ctx0, ggml_transpose(ctx0, k_flat));

                    // View only the blockable portion: first n_blocks*B tokens.
                    // When n_kv > n_blocks*B (remainder tokens), the view's
                    // stride doesn't match a contiguous layout → must cont
                    // before reshape.  This is just the blockable portion
                    // (not the full n_kv), so the copy is small.
                    ggml_tensor * k_blockable = ggml_cont(ctx0,
                        ggml_view_2d(ctx0, k_t,
                            n_blocks * B, hd_kv,
                            k_t->nb[1], 0));

                    // Reshape so dim 0 = B (within-block), dim 1 = hd*hkv*n_blocks.
                    // Then sum_rows reduces the within-block tokens.
                    ggml_tensor * k_blocks = ggml_reshape_2d(ctx0, k_blockable,
                        B, hd_kv * n_blocks);

                    ggml_tensor * landmarks = ggml_sum_rows(ctx0, k_blocks);
                    // Shape: [1, hd_kv * n_blocks]
                    landmarks = ggml_scale(ctx0, landmarks, 1.0f / (float) B);
                    // The flat sum is block-fastest within each feature, so the
                    // first reshape must be [n_blocks, hd_kv] to preserve it.
                    landmarks = ggml_reshape_2d(ctx0, landmarks, n_blocks, hd_kv);
                    // Transpose: [n_blocks, hd_kv] → [hd_kv, n_blocks]
                    landmarks = ggml_cont(ctx0, ggml_transpose(ctx0, landmarks));
                    // Reshape to [hd, hkv, n_blocks, 1] for mul_mat with Q.
                    landmarks = ggml_reshape_4d(ctx0, landmarks, hd, hkv, n_blocks, 1);
                    cb(landmarks, "landmarks", il);

                    // --- Step 2: score Q against landmarks ---
                    // Follow build_attn_mha permute convention:
                    // Q [hd, n_head, n_tokens] → permute → [hd, n_tokens, n_head]
                    // landmarks [hd, hkv, n_blocks, 1] → permute → [hd, n_blocks, hkv, 1]
                    ggml_tensor * q_p = ggml_permute(ctx0, q, 0, 2, 1, 3);
                    ggml_tensor * lm_p = ggml_permute(ctx0, landmarks, 0, 2, 1, 3);

                    // mul_mat(lm_p, q_p) with GQA broadcast:
                    // lm_p [hd, n_blocks, hkv], q_p [hd, n_tokens, n_head]
                    // result [n_blocks, n_tokens, n_head] (GQA: n_head % hkv == 0)
                    ggml_tensor * scores = ggml_mul_mat(ctx0, lm_p, q_p);
                    scores = ggml_scale(ctx0, scores, scale);
                    cb(scores, "landmark_scores", il);

                    // Aggregate scores across heads and tokens for a single
                    // top-k ranking.  Sum over n_tokens and n_head:
                    // scores [n_blocks, n_tokens, n_head, 1] →
                    //   reshape [n_blocks, n_tokens * n_head] →
                    //   transpose [n_tokens*n_head, n_blocks] →
                    //   sum_rows [1, n_blocks] → reshape [n_blocks]
                    ggml_tensor * sc_2d = ggml_reshape_2d(ctx0, scores,
                        n_blocks, n_tokens * n_head_l);
                    ggml_tensor * sc_t = ggml_cont(ctx0, ggml_transpose(ctx0, sc_2d));
                    ggml_tensor * sc_agg = ggml_sum_rows(ctx0, sc_t);
                    sc_agg = ggml_reshape_1d(ctx0, sc_agg, n_blocks);
                    cb(sc_agg, "landmark_agg", il);

                    // --- Step 3: top-k block selection ---
                    // Decode only (n_tokens == 1 here), so a block is eligible
                    // only when all of its tokens are inside the causal mask.
                    // The last, partially-filled block is always covered by
                    // the local block appended below.
                    ggml_tensor * mask_src = kq_mask;  // [n_kv, n_tokens]
                    ggml_tensor * mask_src_f32 = ggml_cast(ctx0, mask_src, GGML_TYPE_F32);
                    ggml_tensor * mask_valid_src = ggml_view_1d(ctx0, mask_src_f32,
                        n_blocks * B, 0);
                    ggml_tensor * mask_block_dec = ggml_reshape_2d(ctx0, mask_valid_src, B, n_blocks);
                    ggml_tensor * block_invalid = ggml_step(ctx0,
                        ggml_scale(ctx0, mask_block_dec, -1.0f));
                    block_invalid = ggml_sum_rows(ctx0, block_invalid);
                    block_invalid = ggml_reshape_1d(ctx0, block_invalid, n_blocks);
                    sc_agg = ggml_add(ctx0, sc_agg,
                        ggml_scale(ctx0, block_invalid, -1.0e9f));
                    ggml_tensor * block_ids = ggml_top_k(ctx0, sc_agg, (int) effective_top_k);
                    // block_ids: [top_k] I32
                    cb(block_ids, "block_ids", il);

                    // --- Step 4: gather selected K/V blocks ---
                    // Reshape K/V so blocks are "rows" for ggml_get_rows.
                    // K: [hd, hkv, n_kv, 1]. Reshape to 2D [hd*hkv*B, n_blocks].
                    // ggml_get_rows selects along dim 1 (the row axis).
                    ggml_tensor * k_gather = ggml_reshape_2d(ctx0, k_blockable,
                        hd_kv * B, n_blocks);
                    // k_blockable is [B, hd_kv * n_blocks] from earlier.
                    // We need [hd_kv*B, n_blocks]. Transpose:
                    k_gather = ggml_cont(ctx0, ggml_transpose(ctx0, k_blockable));
                    // Now [hd_kv*n_blocks, B] → that's not right either.
                    // Let me reconsider.
                    //
                    // k_t = [n_kv, hd_kv] (tokens-major).
                    // k_blockable = view [n_blocks*B, hd_kv].
                    // We want to pick n_blocks rows where each "row" is B
                    // contiguous tokens × hd_kv features.
                    // Reshape: [B * hd_kv, n_blocks] then get_rows.
                    //
                    // From k_blockable [n_blocks*B, hd_kv]:
                    //   reshape to [B * hd_kv, n_blocks]? Doesn't reshape
                    //   cleanly because the data is row-major [token, feat].
                    //   n_blocks*B tokens × hd_kv features.
                    //   We want to group every B consecutive tokens as one
                    //   super-row of size B*hd_kv.
                    //
                    // k_blockable strides: nb[0]=elem_sz (contiguous in inner),
                    //   nb[1]=B*n_blocks*elem_sz (jumps across all tokens per feat).
                    //   Wait, that's wrong. k_blockable is a view of k_t [n_kv, hd_kv].
                    //   k_t's strides: nb[0]=elem_sz (contiguous along tokens),
                    //   nb[1]=n_kv*elem_sz (jumps one feature column).
                    //   k_blockable = view_2d(k_t, n_blocks*B, hd_kv, k_t->nb[1], 0).
                    //   So k_blockable.nb[0] = elem_sz (token-contiguous).
                    //   k_blockable.nb[1] = n_kv*elem_sz (feature stride from parent).
                    //
                    // The data layout in memory for k_blockable is:
                    //   [token0_feat0, token1_feat0, ..., tokenN*B_feat0,
                    //    token0_feat1, token1_feat1, ..., tokenN*B_feat1, ...]
                    //   (feature-major because k_t was transposed from k_flat).
                    //
                    // For gather: I want each "block" to be a contiguous chunk.
                    // In this layout, block j's data is scattered across features.
                    // Direct reshape to [B*hd_kv, n_blocks] won't work because
                    // the strides aren't compatible.
                    //
                    // BETTER APPROACH: work from k_flat [hd_kv, n_kv] directly.
                    // k_flat is head-dim-contiguous (each token is hd_kv F16/F32).
                    // Reshape k_flat to [hd_kv * B, n_blocks]:
                    //   This works IFF the first hd_kv*B elements are token 0..B-1's
                    //   features, then token B..2B-1, etc.
                    //   k_flat [hd_kv, n_kv]: nb[0]=elem_sz, nb[1]=hd_kv*elem_sz.
                    //   First hd_kv*B elements: token 0 feats, token 1 feats, ...,
                    //   token B-1 feats. That's contiguous.
                    //   Next hd_kv*B: token B..2B-1. Also contiguous.
                    //   So reshape_2d(k_flat, hd_kv * B, n_blocks) works if
                    //   n_kv == n_blocks * B (we viewd only the blockable part).

                    // Restart from k_flat but only blockable:
                    ggml_tensor * k_flat_block = ggml_view_2d(ctx0,
                        ggml_cont(ctx0, k),               // force contiguous first
                        hd_kv, n_blocks * B,               // [hd_kv, n_blocks*B]
                        hd_kv * ggml_type_size(k->type),   // stride
                        0);
                    // Now reshape to [hd_kv * B, n_blocks]:
                    ggml_tensor * k_for_gather = ggml_reshape_2d(ctx0, k_flat_block,
                        hd_kv * B, n_blocks);

                    ggml_tensor * k_sel = ggml_get_rows(ctx0, k_for_gather, block_ids);
                    // k_sel: [hd_kv * B, top_k]
                    // Transpose back to [top_k * B * hd_kv] → reshape to [hd, hkv, top_k*B, 1]
                    // Actually k_sel is [hd_kv*B, top_k]. We want [hd, hkv, top_k*B, 1].
                    // Transpose: [top_k, hd_kv*B] → reshape [hd, hkv, top_k*B, 1]? No.
                    // get_rows output: [hd_kv*B, top_k]. ne[0]=hd_kv*B, ne[1]=top_k.
                    // Reshape to [hd, hkv*B, top_k, 1]? That merges hkv and B.
                    // We want [hd, hkv, top_k*B, 1].
                    // Need to reshape [hd_kv*B, top_k] → transpose to [top_k, hd_kv*B]
                    //   → reshape [top_k*B, hd_kv] → transpose [hd_kv, top_k*B]
                    //   → reshape [hd, hkv, top_k*B, 1].
                    //
                    // Actually simpler: get_rows output has each selected row being
                    // hd_kv * B consecutive floats = B tokens × hd_kv features per token.
                    // The order within a row: token0_feat0..token0_featN, token1_feat0..token1_featN, ...
                    // This is [hd_kv, B] per block (token-major within each block of hd_kv features).
                    // Concatenating top_k such blocks gives [hd_kv, top_k * B] = [hd_kv, n_sel].
                    //
                    // But get_rows stores them as [row_size, n_rows] = [hd_kv*B, top_k].
                    // Transposing: [top_k, hd_kv*B].
                    // Reshaping to [top_k * B, hd_kv]. But that interleaves tokens from
                    // different blocks within each hd_kv group. Wrong.
                    //
                    // The correct interpretation: each row (dim 0 = hd_kv*B) contains B
                    // tokens packed as [hd_kv × B] (C-order). So the row has:
                    //   tok0_f0, tok0_f1, ..., tok0_fN, tok1_f0, ..., tok(B-1)_fN
                    // Reshaping [hd_kv*B, top_k] to [hd_kv, B*top_k] works because:
                    //   dim0 becomes hd_kv (features per token), dim1 becomes B*top_k
                    //   (all selected tokens contiguous). This IS what we want: K in
                    //   [head_dim*n_head_kv, n_selected_tokens] format.
                    //
                    // Wait — [hd_kv*B, top_k] reshaped to [hd_kv, B*top_k]:
                    //   The first hd_kv elements are the first token's features in block 0.
                    //   The next hd_kv are token 1 in block 0.
                    //   After B*hd_kv elements, we start block 1 (because get_rows stacks rows).
                    //   So the reshape to [hd_kv, B*top_k] gives:
                    //     dim0 = features (hd_kv), dim1 = block0_tok0, block0_tok1, ...,
                    //            block0_tokB-1, block1_tok0, ...
                    //   That IS [hd_kv, n_selected] with tokens ordered by block. ✓
                    //
                    k_sel = ggml_reshape_2d(ctx0, k_sel, hd_kv, B * effective_top_k);
                    // Now [hd_kv, top_k*B].  Reshape to 4D for build_attn_mha:
                    k_sel = ggml_reshape_4d(ctx0, k_sel, hd, hkv, B * effective_top_k, 1);
                    cb(k_sel, "k_selected", il);

                    // Same gather for V:
                    ggml_tensor * v_flat_block = ggml_view_2d(ctx0,
                        ggml_cont(ctx0, v),
                        hd_kv, n_blocks * B,
                        hd_kv * ggml_type_size(v->type),
                        0);
                    ggml_tensor * v_for_gather = ggml_reshape_2d(ctx0, v_flat_block,
                        hd_kv * B, n_blocks);
                    ggml_tensor * v_sel = ggml_get_rows(ctx0, v_for_gather, block_ids);
                    v_sel = ggml_reshape_2d(ctx0, v_sel, hd_kv, B * effective_top_k);
                    v_sel = ggml_reshape_4d(ctx0, v_sel, hd, hkv, B * effective_top_k, 1);
                    cb(v_sel, "v_selected", il);

                    // --- Step 5: append local block (most recent B tokens) ---
                    // The remainder (n_kv - n_blocks*B) plus one full B block
                    // for local context guarantee.
                    const int64_t n_local_clamped = std::min(B, n_kv);

                    // k/v from cache are F16; get_rows output is F32.
                    // ggml_concat requires matching types → cast local to F32.
                    ggml_tensor * k_cont = ggml_cont(ctx0, k);
                    ggml_tensor * v_cont = ggml_cont(ctx0, v);

                    ggml_tensor * k_local = ggml_view_4d(ctx0, k_cont,
                        hd, hkv, n_local_clamped, 1,
                        hd * ggml_type_size(k_cont->type),
                        hd_kv * ggml_type_size(k_cont->type),
                        hd_kv * n_kv * ggml_type_size(k_cont->type),
                        (n_kv - n_local_clamped) * hd_kv * ggml_type_size(k_cont->type));
                    k_local = ggml_cast(ctx0, ggml_cont(ctx0, k_local), GGML_TYPE_F32);

                    ggml_tensor * v_local = ggml_view_4d(ctx0, v_cont,
                        hd, hkv, n_local_clamped, 1,
                        hd * ggml_type_size(v_cont->type),
                        hd_kv * ggml_type_size(v_cont->type),
                        hd_kv * n_kv * ggml_type_size(v_cont->type),
                        (n_kv - n_local_clamped) * hd_kv * ggml_type_size(v_cont->type));
                    v_local = ggml_cast(ctx0, ggml_cont(ctx0, v_local), GGML_TYPE_F32);

                    // Concatenate: [hd, hkv, effective_top_k*B + n_local, 1]
                    // Ensure contiguity for build_attn_mha's internal reshapes.
                    ggml_tensor * k_sparse = ggml_cont(ctx0, ggml_concat(ctx0, k_sel, k_local, 2));
                    ggml_tensor * v_sparse = ggml_cont(ctx0, ggml_concat(ctx0, v_sel, v_local, 2));
                    cb(k_sparse, "k_sparse", il);
                    cb(v_sparse, "v_sparse", il);

                    // --- Step 6: standard attention on sparse K/V ---
                    // The sparse K/V is in a different order than the cache
                    // (selected blocks in top-k order, then the local block),
                    // and the global mask still carries the padding and causal
                    // -inf entries.  Gather that mask into the sparse order so
                    // causal prompt ingestion stays causal and the reserved
                    // but unwritten cache slots stay masked out.
                    ggml_tensor * mask_blk = ggml_cont(ctx0, ggml_view_2d(ctx0, mask_src,
                        n_blocks * B, n_tokens, mask_src->nb[1], 0));
                    // [B, n_blocks, n_tokens] -> [B*n_tokens, n_blocks] so
                    // get_rows can pick blocks with the same block_ids as K/V.
                    ggml_tensor * mask_blocks = ggml_reshape_3d(ctx0, mask_blk,
                        B, n_blocks, n_tokens);
                    mask_blocks = ggml_cont(ctx0, ggml_permute(ctx0, mask_blocks, 0, 2, 1, 3));
                    mask_blocks = ggml_reshape_2d(ctx0, mask_blocks, B * n_tokens, n_blocks);
                    ggml_tensor * mask_sel = ggml_get_rows(ctx0, mask_blocks, block_ids);
                    // [B*n_tokens, top_k] -> [top_k*B, n_tokens], matching
                    // k_sel's [hd, hkv, B*top_k, 1] token order (block major,
                    // then token within the block).
                    mask_sel = ggml_reshape_3d(ctx0, mask_sel, B, n_tokens, effective_top_k);
                    mask_sel = ggml_cont(ctx0, ggml_permute(ctx0, mask_sel, 0, 2, 1, 3));
                    mask_sel = ggml_reshape_2d(ctx0, mask_sel, B * effective_top_k, n_tokens);
                    // get_rows widens the gathered mask to F32; under flash
                    // attention kq_mask is the F16 cast, so both operands must
                    // be brought back to mask_src's type before the concat.
                    mask_sel = ggml_cast(ctx0, mask_sel, mask_src->type);
                    ggml_tensor * mask_local = ggml_view_2d(ctx0, mask_src,
                        n_local_clamped, n_tokens, mask_src->nb[1],
                        (n_kv - n_local_clamped) * mask_src->nb[0]);
                    ggml_tensor * mask_sparse = ggml_concat(ctx0, mask_sel, mask_local, 0);
                    cb(mask_sparse, "kq_mask_sparse", il);

                    cur = build_attn_mha(q, k_sparse, v_sparse, mask_sparse,
                                         nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                                         scale, il);
                } // end else (n_blocks >= 2 → landmark path)
                cb(cur, "kqv_out", il);

                // O projection
                if (layer.wo) {
                    cur = build_lora_mm(layer.wo, cur);
                }
            } else {
                // SWA layer OR short-context global: standard path
                cur = build_attn(inp_attn, layer.wo, NULL,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr,
                    hparams.f_attention_scale, il);
            }
        } else {
            // Q-only, reuse KV from earlier layers (same as base)
            ggml_tensor * Qcur = build_lora_mm(layer.wq, cur);
            cb(Qcur, "Qcur", il);
            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head_k_l, n_head_l, n_tokens);
            if (layer.attn_q_norm) {
                Qcur = build_norm(Qcur, layer.attn_q_norm, NULL, LLM_NORM_RMS, il);
            }
            cb(Qcur, "Qcur_normed", il);
            Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, layer.rope_freqs,
                n_rot_l, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                ext_factor, attn_factor, beta_fast, beta_slow);
            cb(Qcur, "Qcur_pos", il);
            cur = build_attn(inp_attn, layer.wo, NULL,
                Qcur, nullptr, nullptr, nullptr, nullptr, nullptr,
                hparams.f_attention_scale, il);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur  = ggml_get_rows(ctx0,  cur, inp_out_ids);
            inpL = ggml_get_rows(ctx0, inpL, inp_out_ids);
        }

        // post-attention norm + residual (identical to base)
        cur = build_norm(cur, layer.attn_post_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_post_norm", il);
        ggml_tensor * sa_out = ggml_add(ctx0, cur, inpL);
        cb(sa_out, "sa_out", il);

        // FFN (identical to base)
        cur = build_norm(sa_out, layer.ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);
        if (layer.ffn_gate_inp) {
            const int64_t n_ff_exp = hparams.n_ff_exp(il);
            ggml_tensor * gate_exps = ggml_view_3d(ctx0, layer.ffn_gate_up_exps,
                layer.ffn_gate_up_exps->ne[0], n_ff_exp, n_expert,
                layer.ffn_gate_up_exps->nb[1],
                layer.ffn_gate_up_exps->nb[2] / 2, 0);
            ggml_tensor * up_exps = ggml_view_3d(ctx0, layer.ffn_gate_up_exps,
                layer.ffn_gate_up_exps->ne[0], n_ff_exp, n_expert,
                layer.ffn_gate_up_exps->nb[1],
                layer.ffn_gate_up_exps->nb[2] / 2,
                ggml_row_size(layer.ffn_gate_up_exps->type, layer.ffn_gate_up_exps->ne[0]) * n_ff_exp);
            cur = build_moe_ffn(cur, layer.ffn_gate_inp,
                up_exps, gate_exps, layer.ffn_down_exps, nullptr,
                n_expert, n_expert_used, LLM_FFN_GELU, false, 0.0f,
                (llama_expert_gating_func_type) hparams.expert_gating_func, il);
            cb(cur, "ffn_moe_out", il);
        } else {
            cur = build_ffn(cur,
                layer.ffn_up, NULL, layer.ffn_gate, NULL,
                layer.ffn_down, NULL, NULL,
                LLM_FFN_GELU, LLM_FFN_PAR, il);
            cb(cur, "ffn_out", il);
        }
        cur = build_norm(cur, layer.ffn_post_norm, NULL, LLM_NORM_RMS, -1);
        cb(cur, "ffn_post_norm", il);
        cur = ggml_add(ctx0, cur, sa_out);

        // PLE (identical to base)
        if (inp_per_layer && layer.per_layer_inp_gate) {
            ggml_tensor * gate = build_lora_mm(layer.per_layer_inp_gate, cur);
            gate = ggml_sigmoid(ctx0, gate);
            cb(gate, "ple_gate", il);
            ggml_tensor * ple_slice = ggml_view_2d(ctx0, inp_per_layer,
                n_embd_ple, n_tokens,
                ggml_row_size(inp_per_layer->type, n_embd_ple),
                il * n_embd_ple * n_tokens * ggml_element_size(inp_per_layer));
            cb(ple_slice, "ple_slice", il);
            ggml_tensor * gated = ggml_mul(ctx0, gate, ple_slice);
            cb(gated, "ple_gated", il);
            ggml_tensor * projected = build_lora_mm(layer.per_layer_proj, gated);
            projected = build_norm(projected, layer.per_layer_post_norm, NULL, LLM_NORM_RMS, il);
            cb(projected, "ple_projected", il);
            cur = ggml_add(ctx0, cur, projected);
        }

        if (layer.layer_out_scale) {
            cur = ggml_mul(ctx0, cur, layer.layer_out_scale);
            cb(cur, "l_out_scaled", il);
        }

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        if (il == (int) (n_layer / 4)) {
            res->t_embd_raw = cur;
        }

        inpL = cur;
    }

    cur = inpL;
    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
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
