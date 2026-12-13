#include "models.h"

// SAM window partition: [C, W_pad, H_pad] → [C, num_windows, ws*ws]
// W_pad = nw_w * ws, H_pad = nw_h * ws
static ggml_tensor * sam_window_partition(ggml_context * ctx, ggml_tensor * cur,
        int ws, int nw_w, int nw_h) {
    const int64_t C = cur->ne[0];

    // [C, W_pad, H_pad] → [C, ws, nw_w, H_pad]  (split W_pad = ws * nw_w)
    cur = ggml_reshape_4d(ctx, cur, C, ws, nw_w, nw_h * ws);
    // → [C, nw_w, ws, H_pad]  (swap ws↔nw_w: old dim 1→new dim 2, old dim 2→new dim 1)
    cur = ggml_cont(ctx, ggml_permute(ctx, cur, 0, 2, 1, 3));
    // → [C*nw_w, ws, ws, nw_h]  (fold C*nw_w, split H_pad = ws * nw_h)
    cur = ggml_reshape_4d(ctx, cur, C * nw_w, ws, ws, nw_h);
    // → [C*nw_w, nw_h, ws, ws]  (move nw_h before ws dims)
    // ggml permute: ne[ax_i] = a->ne[i] (axis specifies WHERE src dim goes)
    // src dim 0(C*nw_w)→dim 0, src dim 1(ws)→dim 2, src dim 2(ws)→dim 3, src dim 3(nw_h)→dim 1
    cur = ggml_cont(ctx, ggml_permute(ctx, cur, 0, 2, 3, 1));
    // → [C, nw_w*nw_h, ws*ws]
    cur = ggml_reshape_3d(ctx, cur, C, nw_w * nw_h, ws * ws);
    return cur;
}

// SAM window unpartition: [C, num_windows, ws*ws] → [C, orig_w, orig_h]
static ggml_tensor * sam_window_unpartition(ggml_context * ctx, ggml_tensor * cur,
        int ws, int nw_w, int nw_h, int orig_w, int orig_h) {
    const int64_t C = cur->ne[0];
    const int W_pad = nw_w * ws;
    const int H_pad = nw_h * ws;

    // [C, nw_w*nw_h, ws*ws] → [C*nw_w, nw_h, ws, ws]
    cur = ggml_reshape_4d(ctx, cur, C * nw_w, nw_h, ws, ws);
    // → [C*nw_w, ws, ws, nw_h]  (inverse of partition's permute(0,2,3,1))
    // ggml permute: ne[ax_i] = a->ne[i] (axis specifies WHERE src dim goes)
    // src dim 0(C*nw_w)→dim 0, src dim 1(nw_h)→dim 3, src dim 2(ws)→dim 1, src dim 3(ws)→dim 2
    cur = ggml_cont(ctx, ggml_permute(ctx, cur, 0, 3, 1, 2));
    // → [C*nw_w, ws, H_pad]  (ws * nw_h = H_pad)
    cur = ggml_reshape_3d(ctx, cur, C * nw_w, ws, H_pad);
    // → [C, nw_w, ws, H_pad]
    cur = ggml_reshape_4d(ctx, cur, C, nw_w, ws, H_pad);
    // → [C, ws, nw_w, H_pad]
    cur = ggml_cont(ctx, ggml_permute(ctx, cur, 0, 2, 1, 3));
    // → [C, W_pad, H_pad]
    cur = ggml_reshape_3d(ctx, cur, C, W_pad, H_pad);

    // Remove padding if needed
    if (W_pad != orig_w || H_pad != orig_h) {
        cur = ggml_view_3d(ctx, cur, C, orig_w, orig_h,
            cur->nb[1], cur->nb[2], 0);
        cur = ggml_cont(ctx, cur);
    }

    return cur;
}

ggml_cgraph * clip_graph_deepseek_ocr::build() {
    // SAM ViT-B parameters (from hparams: 768 embd, 12 heads, 64 d_head, 16 patch_size)
    const int sam_n_embd  = n_embd; // 768
    const int sam_n_head  = n_head; // 12
    const int sam_d_head  = d_head; // 64
    const int sam_n_block = (int)model.sam_layers.size(); // 12
    const float sam_eps   = eps; // 1e-6
    const float sam_kq_scale = 1.0f / sqrtf((float)sam_d_head);
    const int n_spatial = n_patches_x * n_patches_y;
    const int sam_ws = 14; // SAM ViT-B window size

    // Get raw image input [W, H, 3]
    ggml_tensor * inp_raw = build_inp_raw(3);

    // === SAM ViT-B Forward Pass ===

    // 1. Patch embedding: Conv2d(3, 768, k=16, s=16)
    // ggml_conv_2d outputs [out_W, out_H, out_C] (channel-last)
    ggml_tensor * cur = ggml_conv_2d(ctx0, model.patch_embeddings_0, inp_raw,
                                      patch_size, patch_size, 0, 0, 1, 1);

    // Permute from channel-last [W, H, C] to channel-first [C, W, H]
    // so that ne[0]=C for broadcasting with 1D bias/weight tensors
    cur = ggml_cont(ctx0, ggml_permute(ctx0, cur, 1, 2, 0, 3));

    if (model.patch_bias) {
        cur = ggml_add(ctx0, cur, model.patch_bias);
    }
    cb(cur, "patch_embed", -1);

    // 2. Add positional embedding
    // position_embeddings stored as [C=768, W=64, H=64] in GGUF (channel-first)
    // cur is [C=768, n_patches_x, n_patches_y] after permute
    if (model.position_embeddings) {
        ggml_tensor * pos = model.position_embeddings;
        // Reshape to 3D if needed (strip batch dim)
        if (ggml_n_dims(pos) == 4) {
            pos = ggml_reshape_3d(ctx0, pos, pos->ne[0], pos->ne[1], pos->ne[2]);
        }
        // Interpolate if spatial dimensions don't match
        if (pos->ne[1] != n_patches_x || pos->ne[2] != n_patches_y) {
            pos = ggml_interpolate(ctx0, pos,
                pos->ne[0], n_patches_x, n_patches_y, 1,
                GGML_SCALE_MODE_BICUBIC);
        }
        cur = ggml_add(ctx0, cur, pos);
        cb(cur, "pos_embed", -1);
    }

    // Create per-block input tensors for gathered rel_pos tables
    // Global blocks (2,5,8,11): [d_head, n_patches, n_patches] (full spatial)
    // Windowed blocks (others):  [d_head, ws, ws] (window-local)
    std::vector<ggml_tensor *> sam_Rh(sam_n_block);
    std::vector<ggml_tensor *> sam_Rw(sam_n_block);
    for (int il = 0; il < sam_n_block; ++il) {
        const bool is_global = model.sam_global_attn_indexes.count(il) > 0;
        const int S_h = is_global ? n_patches_y : sam_ws;
        const int S_w = is_global ? n_patches_x : sam_ws;

        sam_Rh[il] = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, sam_d_head, S_h, S_h);
        ggml_set_name(sam_Rh[il], string_format("sam_Rh_%d", il).c_str());
        ggml_set_input(sam_Rh[il]);

        sam_Rw[il] = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, sam_d_head, S_w, S_w);
        ggml_set_name(sam_Rw[il], string_format("sam_Rw_%d", il).c_str());
        ggml_set_input(sam_Rw[il]);
    }

    // 3. SAM Transformer blocks (12 blocks)
    // cur shape: [C=768, W=n_patches_x, H=n_patches_y] (channel-first)
    for (int il = 0; il < sam_n_block; ++il) {
        const auto & layer = model.sam_layers[il];
        ggml_tensor * residual = cur; // [C, W, H]

        const bool is_global = model.sam_global_attn_indexes.count(il) > 0;

        // Determine attention spatial dimensions
        int attn_S_x, attn_S_y, n_batch, num_windows;
        int nw_w = 1, nw_h = 1;

        // Pre-LayerNorm on original spatial tokens (BEFORE padding)
        // Reference order: norm1(x) → Attention(pad → QKV → ...)
        cur = ggml_reshape_2d(ctx0, cur, sam_n_embd, n_spatial);
        cur = build_norm(cur, layer.ln_1_w, layer.ln_1_b, NORM_TYPE_NORMAL, sam_eps, il);
        cb(cur, "sam_ln1", il);
        cur = ggml_reshape_3d(ctx0, cur, sam_n_embd, n_patches_x, n_patches_y);

        if (is_global) {
            attn_S_x    = n_patches_x;
            attn_S_y    = n_patches_y;
            num_windows  = 1;
            n_batch      = sam_n_head;

            // Flatten: [C, W, H] → [C, W*H]
            cur = ggml_reshape_2d(ctx0, cur, sam_n_embd, n_spatial);
        } else {
            attn_S_x    = sam_ws;
            attn_S_y    = sam_ws;
            nw_w        = (n_patches_x + sam_ws - 1) / sam_ws;
            nw_h        = (n_patches_y + sam_ws - 1) / sam_ws;
            num_windows  = nw_w * nw_h;
            n_batch      = sam_n_head * num_windows;

            // Pad spatial dims to multiples of window_size (after LN, zeros stay as zeros)
            ggml_tensor * cur_pad = cur;
            const int W_pad = nw_w * sam_ws;
            const int H_pad = nw_h * sam_ws;
            if (W_pad != n_patches_x || H_pad != n_patches_y) {
                cur_pad = ggml_pad(ctx0, cur, 0, W_pad - n_patches_x, H_pad - n_patches_y, 0);
            }

            // Window partition: [C, W_pad, H_pad] → [C, num_windows, ws*ws]
            cur = sam_window_partition(ctx0, cur_pad, sam_ws, nw_w, nw_h);

            // Reorder so spatial tokens are contiguous per window before flattening.
            // ggml column-major: ne[1] varies fastest, so [C, num_windows, ws*ws] flattens as
            // idx = win + num_windows*tok — scrambling windows! We need idx = tok + ws*ws*win.
            // Permute to [C, ws*ws, num_windows] first.
            cur = ggml_cont(ctx0, ggml_permute(ctx0, cur, 0, 2, 1, 3));

            // Flatten windows: [C, ws*ws, num_windows] → [C, total_tokens]
            cur = ggml_reshape_2d(ctx0, cur, sam_n_embd, num_windows * sam_ws * sam_ws);
        }

        const int n_attn_tokens = attn_S_x * attn_S_y; // tokens per attention context
        const int total_tokens  = n_attn_tokens * (is_global ? 1 : num_windows);

        // Self-attention with decomposed relative position bias
        {
            // QKV projection: [2304, 768] x [768, total_tokens] → [2304, total_tokens]
            ggml_tensor * qkv = ggml_mul_mat(ctx0, layer.qkv_w, cur);
            if (layer.qkv_b) {
                qkv = ggml_add(ctx0, qkv, layer.qkv_b);
            }

            // Split into Q, K, V: [d_head, n_head, total_tokens]
            const size_t dh_bytes = ggml_row_size(qkv->type, sam_d_head);
            ggml_tensor * Qcur = ggml_cont(ctx0, ggml_view_3d(ctx0, qkv,
                sam_d_head, sam_n_head, total_tokens,
                dh_bytes, qkv->nb[1], 0));

            ggml_tensor * Kcur = ggml_cont(ctx0, ggml_view_3d(ctx0, qkv,
                sam_d_head, sam_n_head, total_tokens,
                dh_bytes, qkv->nb[1],
                ggml_row_size(qkv->type, sam_n_embd)));

            ggml_tensor * Vcur = ggml_cont(ctx0, ggml_view_3d(ctx0, qkv,
                sam_d_head, sam_n_head, total_tokens,
                dh_bytes, qkv->nb[1],
                ggml_row_size(qkv->type, 2 * sam_n_embd)));

            // For windowed attention: rearrange so windows are batched with heads
            // [d_head, n_head, total_tokens] → [d_head, n_attn_tokens, n_head * num_windows]
            if (!is_global) {
                // Reshape: [d_head, n_head, ws*ws, num_windows]
                Qcur = ggml_reshape_4d(ctx0, Qcur, sam_d_head, sam_n_head, n_attn_tokens, num_windows);
                // Permute: [d_head, ws*ws, n_head, num_windows]
                Qcur = ggml_cont(ctx0, ggml_permute(ctx0, Qcur, 0, 2, 1, 3));
                // Reshape: [d_head, ws*ws, n_batch]
                Qcur = ggml_reshape_3d(ctx0, Qcur, sam_d_head, n_attn_tokens, n_batch);

                Kcur = ggml_reshape_4d(ctx0, Kcur, sam_d_head, sam_n_head, n_attn_tokens, num_windows);
                Kcur = ggml_cont(ctx0, ggml_permute(ctx0, Kcur, 0, 2, 1, 3));
                Kcur = ggml_reshape_3d(ctx0, Kcur, sam_d_head, n_attn_tokens, n_batch);

                Vcur = ggml_reshape_4d(ctx0, Vcur, sam_d_head, sam_n_head, n_attn_tokens, num_windows);
                Vcur = ggml_cont(ctx0, ggml_permute(ctx0, Vcur, 0, 2, 1, 3));
                Vcur = ggml_reshape_3d(ctx0, Vcur, sam_d_head, n_attn_tokens, n_batch);
            }

            cb(Qcur, "sam_Q", il);
            cb(Kcur, "sam_K", il);
            cb(Vcur, "sam_V", il);

            // === Decomposed relative position bias ===
            // Q/K/V layout:
            //   Global:  [d_head, n_spatial,     n_head]
            //   Window:  [d_head, ws*ws,         n_head * num_windows]
            // Unified:   [d_head, n_attn_tokens, n_batch]

            // For rel_pos: need Q4d = [d_head, HEIGHT, BATCH, WIDTH]
            // This layout ensures the Q_h/Q_w reshape cleanly separates
            // the HEIGHT/WIDTH spatial dimensions for Rh/Rw batching.
            //
            // Token ordering from spatial [C, W, H]: tok = w + W*h (width varies fastest)
            // In reshape of n_attn_tokens into (ne_fast, ne_slow):
            //   ne_fast = WIDTH (attn_S_y for windowed, n_patches_y for global)
            //   ne_slow = HEIGHT (attn_S_x for windowed, n_patches_x for global)
            ggml_tensor * Q4d;
            if (is_global) {
                // [d_head, n_head, n_spatial] → [d_head, n_head, WIDTH, HEIGHT]
                Q4d = ggml_reshape_4d(ctx0, Qcur, sam_d_head, sam_n_head, attn_S_y, attn_S_x);
                // → [d_head, HEIGHT, n_head, WIDTH] (match windowed layout)
                Q4d = ggml_cont(ctx0, ggml_permute(ctx0, Q4d, 0, 2, 3, 1));
            } else {
                // [d_head, n_attn_tokens, n_batch] → [d_head, WIDTH, HEIGHT, n_batch]
                Q4d = ggml_reshape_4d(ctx0, Qcur, sam_d_head, attn_S_y, attn_S_x, n_batch);
                // → [d_head, HEIGHT, n_batch, WIDTH]
                Q4d = ggml_cont(ctx0, ggml_permute(ctx0, Q4d, 0, 3, 1, 2));
            }

            // --- Height bias ---
            // Python einsum: relative_height[b,h,w,k] = sum_c r_q[b,h,w,c] * Rh[h,k,c]
            // Rh: [d_head, q_h, k_h] → permute to [d_head, k_h, q_h] for mul_mat
            ggml_tensor * Rh_p = ggml_cont(ctx0, ggml_permute(ctx0, sam_Rh[il], 0, 2, 1, 3));
            // Q4d = [d_head, HEIGHT, BATCH, WIDTH]
            // permute(0,3,1,2) → [d_head, BATCH, WIDTH, HEIGHT]
            // reshape merges (BATCH, WIDTH) → ne[1], HEIGHT → ne[2] (Rh batch dim)
            ggml_tensor * Q_h = ggml_cont(ctx0, ggml_permute(ctx0, Q4d, 0, 3, 1, 2));
            Q_h = ggml_reshape_3d(ctx0, Q_h, sam_d_head, attn_S_x * n_batch, attn_S_y);
            // mul_mat: contracts d_head, batches over HEIGHT → [k_h, BATCH*WIDTH, HEIGHT]
            ggml_tensor * bias_h = ggml_mul_mat(ctx0, Rh_p, Q_h);
            // ne[1] merged = batch + n_batch*width
            // reshape_4d splits ne[1] as (n_batch, width) → [k_h, batch, width, height]
            bias_h = ggml_reshape_4d(ctx0, bias_h, attn_S_y, n_batch, attn_S_y, attn_S_x);
            // permute to [k_h, width, height, batch]
            bias_h = ggml_cont(ctx0, ggml_permute(ctx0, bias_h, 0, 3, 1, 2));
            // Flatten: [k_h, width*height, batch] = [k_h, n_attn_tokens, n_batch]
            bias_h = ggml_reshape_3d(ctx0, bias_h, attn_S_y, n_attn_tokens, n_batch);
            cb(bias_h, "sam_bias_h", il);

            // --- Width bias ---
            // Python einsum: relative_width[b,h,w,k] = sum_c r_q[b,h,w,c] * Rw[w,k,c]
            // Rw: [d_head, q_w, k_w] → permute to [d_head, k_w, q_w] for mul_mat
            ggml_tensor * Rw_p = ggml_cont(ctx0, ggml_permute(ctx0, sam_Rw[il], 0, 2, 1, 3));
            // Q4d = [d_head, HEIGHT, BATCH, WIDTH]
            // permute(0,2,1,3) → [d_head, BATCH, HEIGHT, WIDTH]
            // reshape merges (BATCH, HEIGHT) → ne[1], WIDTH → ne[2] (Rw batch dim)
            ggml_tensor * Q_w = ggml_cont(ctx0, ggml_permute(ctx0, Q4d, 0, 2, 1, 3));
            Q_w = ggml_reshape_3d(ctx0, Q_w, sam_d_head, attn_S_y * n_batch, attn_S_x);
            // mul_mat: contracts d_head, batches over WIDTH → [k_w, BATCH*HEIGHT, WIDTH]
            ggml_tensor * bias_w = ggml_mul_mat(ctx0, Rw_p, Q_w);
            // ne[1] merged = batch + n_batch*height
            // reshape_4d splits ne[1] as (n_batch, height) → [k_w, batch, height, width]
            bias_w = ggml_reshape_4d(ctx0, bias_w, attn_S_x, n_batch, attn_S_x, attn_S_y);
            // permute to [k_w, width, height, batch]
            bias_w = ggml_cont(ctx0, ggml_permute(ctx0, bias_w, 0, 3, 2, 1));
            // Flatten: [k_w, width*height, batch] = [k_w, n_attn_tokens, n_batch]
            bias_w = ggml_reshape_3d(ctx0, bias_w, attn_S_x, n_attn_tokens, n_batch);
            cb(bias_w, "sam_bias_w", il);

            // === Compute attention with bias ===
            // Scale Q for main QK^T (SAM scales Q, uses scale=1 in softmax)
            ggml_tensor * Q_scaled = ggml_scale(ctx0, Qcur, sam_kq_scale);

            // For global: permute [d_head, n_head, n_spatial] → [d_head, n_spatial, n_head]
            // For windowed: already [d_head, n_attn_tokens, n_batch]
            ggml_tensor * q, * k;
            if (is_global) {
                q = ggml_permute(ctx0, Q_scaled, 0, 2, 1, 3);
                k = ggml_permute(ctx0, Kcur,     0, 2, 1, 3);
            } else {
                q = Q_scaled;
                k = Kcur;
            }

            // kq = K^T @ Q_scaled → [n_attn_tokens, n_attn_tokens, n_batch]
            ggml_tensor * kq = ggml_mul_mat(ctx0, k, q);

            // Reshape kq to 4D for decomposed bias: [S_x, S_y, n_attn_tokens_q, n_batch]
            kq = ggml_reshape_4d(ctx0, kq, attn_S_x, attn_S_y, n_attn_tokens, n_batch);

            // Add height bias: [1, S_y, n_attn_tokens, n_batch] broadcast to [S_x, S_y, ...]
            ggml_tensor * bh = ggml_reshape_4d(ctx0, bias_h, 1, attn_S_y, n_attn_tokens, n_batch);
            bh = ggml_repeat_4d(ctx0, bh, attn_S_x, attn_S_y, n_attn_tokens, n_batch);
            kq = ggml_add(ctx0, kq, bh);

            // Add width bias: [S_x, 1, n_attn_tokens, n_batch] broadcast to [S_x, S_y, ...]
            ggml_tensor * bw = ggml_reshape_4d(ctx0, bias_w, attn_S_x, 1, n_attn_tokens, n_batch);
            bw = ggml_repeat_4d(ctx0, bw, attn_S_x, attn_S_y, n_attn_tokens, n_batch);
            kq = ggml_add(ctx0, kq, bw);

            // Flatten back to [n_attn_tokens, n_attn_tokens, n_batch]
            kq = ggml_reshape_3d(ctx0, kq, n_attn_tokens, n_attn_tokens, n_batch);

            // Softmax with scale=1.0 (Q already scaled)
            kq = ggml_soft_max_ext(ctx0, kq, nullptr, 1.0f, 0.0f);

            // V @ softmax(kq) → output
            ggml_tensor * v;
            if (is_global) {
                v = ggml_cont(ctx0, ggml_permute(ctx0, Vcur, 1, 2, 0, 3));
            } else {
                // Vcur: [d_head, n_attn_tokens, n_batch]
                // For mul_mat(v, kq), v must be [n_attn_tokens, d_head, n_batch]
                v = ggml_cont(ctx0, ggml_permute(ctx0, Vcur, 1, 0, 2, 3));
            }
            ggml_tensor * kqv = ggml_mul_mat(ctx0, v, kq);

            if (is_global) {
                cur = ggml_permute(ctx0, kqv, 0, 2, 1, 3);
                cur = ggml_cont_2d(ctx0, cur, sam_n_embd, n_spatial);
            } else {
                // kqv: [d_head, n_attn_tokens, n_batch]
                // Reshape back: [d_head, ws*ws, n_head, num_windows]
                cur = ggml_reshape_4d(ctx0, kqv, sam_d_head, n_attn_tokens, sam_n_head, num_windows);
                // → [d_head, n_head, ws*ws, num_windows]
                cur = ggml_cont(ctx0, ggml_permute(ctx0, cur, 0, 2, 1, 3));
                // → [C, total_tokens]
                cur = ggml_reshape_2d(ctx0, cur, sam_n_embd, total_tokens);
            }

            // Output projection
            cur = ggml_mul_mat(ctx0, layer.o_w, cur);
            if (layer.o_b) {
                cur = ggml_add(ctx0, cur, layer.o_b);
            }
            cb(cur, "sam_attn_out", il);
        }

        // Window unpartition (if windowed attention)
        if (!is_global) {
            // Token ordering: idx = tok + ws*ws * win (spatial contiguous per window)
            // [C, total_tokens] → [C, ws*ws, num_windows]
            cur = ggml_reshape_3d(ctx0, cur, sam_n_embd, n_attn_tokens, num_windows);
            // → [C, num_windows, ws*ws] (expected by unpartition)
            cur = ggml_cont(ctx0, ggml_permute(ctx0, cur, 0, 2, 1, 3));
            // Unpartition → [C, W, H]
            cur = sam_window_unpartition(ctx0, cur, sam_ws, nw_w, nw_h, n_patches_x, n_patches_y);
            // Flatten for residual
            cur = ggml_reshape_2d(ctx0, cur, sam_n_embd, n_spatial);
        }

        // Residual connection
        residual = ggml_reshape_2d(ctx0, residual, sam_n_embd, n_spatial);
        cur = ggml_add(ctx0, cur, residual);
        ggml_tensor * ffn_inp = cur;

        // Pre-LayerNorm 2
        cur = build_norm(cur, layer.ln_2_w, layer.ln_2_b, NORM_TYPE_NORMAL, sam_eps, il);
        cb(cur, "sam_ln2", il);

        // MLP: GELU activation (lin1 -> GELU -> lin2)
        cur = build_ffn(cur,
            layer.ff_up_w, layer.ff_up_b,     // lin1
            nullptr, nullptr,                  // no gate
            layer.ff_down_w, layer.ff_down_b,  // lin2
            FFN_GELU_ERF, il);
        cb(cur, "sam_ffn_out", il);

        // Residual 2
        cur = ggml_add(ctx0, cur, ffn_inp);
        cb(cur, "sam_block_out", il);

        // Reshape back to spatial format [C, W, H] for next block
        cur = ggml_reshape_3d(ctx0, cur, sam_n_embd, n_patches_x, n_patches_y);
    }

    // === SAM Neck ===
    // cur shape: [C=768, W, H] (channel-first) — need [W, H, C] for ggml_conv_2d

    // Conv2d 1x1: 768 -> 256
    cur = ggml_cont(ctx0, ggml_permute(ctx0, cur, 2, 0, 1, 3)); // [C,W,H] -> [W,H,C]
    cur = ggml_conv_2d(ctx0, model.sam_neck_conv1_w, cur, 1, 1, 0, 0, 1, 1);
    cur = ggml_cont(ctx0, ggml_permute(ctx0, cur, 1, 2, 0, 3)); // [W,H,C] -> [C,W,H]
    cb(cur, "neck_conv1", -1);

    // LayerNorm2d: normalize over channel dimension
    {
        const int64_t neck_w = cur->ne[1];
        const int64_t neck_h = cur->ne[2];
        cur = ggml_reshape_2d(ctx0, cur, 256, neck_w * neck_h);
        cur = build_norm(cur, model.sam_neck_ln1_w, model.sam_neck_ln1_b, NORM_TYPE_NORMAL, sam_eps, -1);
        cur = ggml_reshape_3d(ctx0, cur, 256, neck_w, neck_h);
    }
    cb(cur, "neck_ln1", -1);

    // Conv2d 3x3: 256 -> 256 (pad=1)
    cur = ggml_cont(ctx0, ggml_permute(ctx0, cur, 2, 0, 1, 3)); // [C,W,H] -> [W,H,C]
    cur = ggml_conv_2d(ctx0, model.sam_neck_conv2_w, cur, 1, 1, 1, 1, 1, 1);
    cur = ggml_cont(ctx0, ggml_permute(ctx0, cur, 1, 2, 0, 3)); // [W,H,C] -> [C,W,H]
    cb(cur, "neck_conv2", -1);

    // LayerNorm2d
    {
        const int64_t neck_w = cur->ne[1];
        const int64_t neck_h = cur->ne[2];
        cur = ggml_reshape_2d(ctx0, cur, 256, neck_w * neck_h);
        cur = build_norm(cur, model.sam_neck_ln2_w, model.sam_neck_ln2_b, NORM_TYPE_NORMAL, sam_eps, -1);
        cur = ggml_reshape_3d(ctx0, cur, 256, neck_w, neck_h);
    }
    cb(cur, "neck_ln2", -1);

    // === net_2: Conv2d 3x3, stride=2, pad=1 (256 -> 512) ===
    cur = ggml_cont(ctx0, ggml_permute(ctx0, cur, 2, 0, 1, 3)); // [C,W,H] -> [W,H,C]
    cur = ggml_conv_2d(ctx0, model.sam_net_2_w, cur, 2, 2, 1, 1, 1, 1);
    cur = ggml_cont(ctx0, ggml_permute(ctx0, cur, 1, 2, 0, 3)); // [W,H,C] -> [C,W,H]
    cb(cur, "net_2", -1);

    // === net_3: Conv2d 3x3, stride=2, pad=1 (512 -> 896) ===
    cur = ggml_cont(ctx0, ggml_permute(ctx0, cur, 2, 0, 1, 3)); // [C,W,H] -> [W,H,C]
    cur = ggml_conv_2d(ctx0, model.sam_net_3_w, cur, 2, 2, 1, 1, 1, 1);
    cur = ggml_cont(ctx0, ggml_permute(ctx0, cur, 1, 2, 0, 3)); // [W,H,C] -> [C,W,H]
    cb(cur, "net_3", -1);

    // Flatten spatial to sequence: [C=896, W', H'] -> [896, W'*H']
    const int64_t out_w = cur->ne[1];
    const int64_t out_h = cur->ne[2];
    const int n_visual_tokens = (int)(out_w * out_h);
    cur = ggml_reshape_2d(ctx0, cur, 896, n_visual_tokens);
    cb(cur, "sam_features", -1);

    // === Qwen2-0.5B DeepEncoder ===
    // Architecture: Qwen2Decoder2Encoder with learnable query tokens, RoPE, and
    // custom attention mask (visual tokens: bidirectional, query tokens: causal + attend to visual)
    const int v2_n_embd    = 896;
    const int v2_n_head    = 14;
    const int v2_n_kv_head = 2;
    const int v2_d_head    = v2_n_embd / v2_n_head; // 64
    const int v2_n_layer   = (int)model.v2_layers.size(); // 24
    const float v2_kq_scale = 1.0f / sqrtf((float)v2_d_head);
    const float rope_theta = 1000000.0f;

    // Select query embeddings based on visual token count
    // query_1024: [896, 256] for n_visual=256 (1024x1024), query_768: [896, 144] for n_visual=144
    ggml_tensor * query_w = (n_visual_tokens == 144) ? model.v2_query_768_w : model.v2_query_1024_w;
    GGML_ASSERT(query_w != nullptr);
    const int n_query = (int)query_w->ne[1]; // 256 or 144
    const int n_combined = n_visual_tokens + n_query;

    // Concatenate visual features [896, n_visual] with query embeddings [896, n_query]
    // → combined [896, n_combined]
    ggml_tensor * query_cast = (query_w->type != cur->type)
        ? ggml_cast(ctx0, query_w, cur->type)
        : query_w;
    cur = ggml_concat(ctx0, cur, query_cast, 1);
    cb(cur, "v2_combined", -1);

    // Create position IDs: [0, 1, 2, ..., n_combined-1] for RoPE
    ggml_tensor * v2_positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_combined);
    ggml_set_name(v2_positions, "v2_positions");
    ggml_set_input(v2_positions);

    // Create attention mask: [n_combined, n_combined] (additive, 0=attend, -inf=block)
    ggml_tensor * v2_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_combined, n_combined);
    ggml_set_name(v2_mask, "v2_mask");
    ggml_set_input(v2_mask);

    ggml_tensor * inpL = cur;

    for (int il = 0; il < v2_n_layer; ++il) {
        const auto & layer = model.v2_layers[il];
        cur = inpL;

        // RMSNorm (input_layernorm)
        cur = build_norm(cur, layer.ln_1_w, nullptr, NORM_TYPE_RMS, eps, il);
        cb(cur, "v2_ln1", il);

        // GQA Self-Attention with RoPE (14 query heads, 2 KV heads)
        {
            ggml_tensor * Qcur = ggml_mul_mat(ctx0, layer.q_w, cur);
            if (layer.q_b) {
                Qcur = ggml_add(ctx0, Qcur, layer.q_b);
            }

            ggml_tensor * Kcur = ggml_mul_mat(ctx0, layer.k_w, cur);
            if (layer.k_b) {
                Kcur = ggml_add(ctx0, Kcur, layer.k_b);
            }

            ggml_tensor * Vcur = ggml_mul_mat(ctx0, layer.v_w, cur);
            if (layer.v_b) {
                Vcur = ggml_add(ctx0, Vcur, layer.v_b);
            }

            // Reshape for GQA: [embd, n_tokens] -> [d_head, n_head, n_tokens]
            Qcur = ggml_reshape_3d(ctx0, Qcur, v2_d_head, v2_n_head, n_combined);
            Kcur = ggml_reshape_3d(ctx0, Kcur, v2_d_head, v2_n_kv_head, n_combined);
            Vcur = ggml_reshape_3d(ctx0, Vcur, v2_d_head, v2_n_kv_head, n_combined);

            // Apply RoPE to Q and K (Qwen2 uses NeoX-style half-rotation, theta=1M)
            Qcur = ggml_rope_ext(ctx0, Qcur, v2_positions, nullptr,
                v2_d_head, GGML_ROPE_TYPE_NEOX, 0, rope_theta,
                1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            Kcur = ggml_rope_ext(ctx0, Kcur, v2_positions, nullptr,
                v2_d_head, GGML_ROPE_TYPE_NEOX, 0, rope_theta,
                1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            cb(Qcur, "v2_Q", il);
            cb(Kcur, "v2_K", il);
            cb(Vcur, "v2_V", il);

            // Permute from [d_head, n_head, n_tokens] to [d_head, n_tokens, n_head]
            ggml_tensor * q = ggml_permute(ctx0, Qcur, 0, 2, 1, 3);
            ggml_tensor * k = ggml_permute(ctx0, Kcur, 0, 2, 1, 3);

            // NOTE: Flash attention is disabled for the Qwen2 encoder because the
            // hybrid causal/bidirectional mask is incompatible with flash attention
            // (matches the original Python implementation which rejects flash_attention_2)
            {
                // Non-flash GQA: repeat K/V heads to match Q heads (grouped, not interleaved)
                // HuggingFace repeat_kv: [kv0]*n_rep + [kv1]*n_rep (grouped)
                // ggml_repeat_4d tiles: [kv0, kv1, kv0, kv1, ...] (interleaved) -- WRONG for GQA
                // Fix: reshape to add rep dim, repeat, reshape back
                const int n_rep = v2_n_head / v2_n_kv_head; // 14 / 2 = 7

                // k: [d_head=64, n_tokens=512, n_kv=2] (permuted, not contiguous)
                // → [64, 512, 1, 2] → repeat → [64, 512, 7, 2] → reshape → [64, 512, 14]
                k = ggml_cont(ctx0, k);
                k = ggml_reshape_4d(ctx0, k, v2_d_head, n_combined, 1, v2_n_kv_head);
                k = ggml_repeat_4d(ctx0, k, v2_d_head, n_combined, n_rep, v2_n_kv_head);
                k = ggml_reshape_3d(ctx0, k, v2_d_head, n_combined, v2_n_head);

                // Vcur: [d_head=64, n_kv=2, n_tokens=512]
                // GQA repeat: [64, 1, 2, 512] → [64, 7, 2, 512] → [64, 14, 512]
                ggml_tensor * Vrep = ggml_reshape_4d(ctx0, Vcur, v2_d_head, 1, v2_n_kv_head, n_combined);
                Vrep = ggml_repeat_4d(ctx0, Vrep, v2_d_head, n_rep, v2_n_kv_head, n_combined);
                Vrep = ggml_reshape_3d(ctx0, Vrep, v2_d_head, v2_n_head, n_combined);
                // Transpose for mul_mat: [64, 14, n_comb] → [n_comb, 64, 14]
                // ggml_permute semantics: ne[axis_i] = a->ne[i], so src dim 0→dst 1, 1→2, 2→0
                ggml_tensor * v = ggml_cont(ctx0, ggml_permute(ctx0, Vrep, 1, 2, 0, 3));

                ggml_tensor * kq = ggml_mul_mat(ctx0, k, q);
                kq = ggml_soft_max_ext(ctx0, kq, v2_mask, v2_kq_scale, 0.0f);
                ggml_tensor * kqv = ggml_mul_mat(ctx0, v, kq);
                cur = ggml_permute(ctx0, kqv, 0, 2, 1, 3);
                cur = ggml_cont_2d(ctx0, cur, v2_d_head * v2_n_head, n_combined);
            }
            cb(cur, "v2_attn", il);

            // Output projection
            cur = ggml_mul_mat(ctx0, layer.o_w, cur);
            if (layer.o_b) {
                cur = ggml_add(ctx0, cur, layer.o_b);
            }
            cb(cur, "v2_attn_out", il);
        }

        // Residual
        cur = ggml_add(ctx0, cur, inpL);
        inpL = cur;

        // RMSNorm (post_attention_layernorm)
        cur = build_norm(cur, layer.ln_2_w, nullptr, NORM_TYPE_RMS, eps, il);
        cb(cur, "v2_ln2", il);

        // SiLU gated MLP: down(silu(gate(x)) * up(x))
        cur = build_ffn(cur,
            layer.ff_up_w, nullptr,      // up_proj (no bias)
            layer.ff_gate_w, nullptr,    // gate_proj (no bias)
            layer.ff_down_w, nullptr,    // down_proj (no bias)
            FFN_SILU, il);
        cb(cur, "v2_ffn_out", il);

        // Residual 2
        cur = ggml_add(ctx0, cur, inpL);
        inpL = cur;
    }

    // Final RMSNorm
    cur = build_norm(inpL, model.v2_output_norm_w, nullptr, NORM_TYPE_RMS, eps, -1);
    cb(cur, "v2_output_norm", -1);

    // Extract only query token outputs (skip visual tokens)
    // cur shape: [896, n_combined] → take [896, n_query] starting at offset n_visual_tokens
    cur = ggml_view_2d(ctx0, cur, v2_n_embd, n_query,
        cur->nb[1], (size_t)n_visual_tokens * cur->nb[1]);
    cur = ggml_cont(ctx0, cur);
    ggml_set_output(cur);
    ggml_set_name(cur, "v2_query_out");
    cb(cur, "v2_query_out", -1);

    // === Linear Projector (896 -> 1280) ===
    cur = ggml_mul_mat(ctx0, model.mm_0_w, cur);
    cur = ggml_add(ctx0, cur, model.mm_0_b);
    cb(cur, "projected", -1);
    ggml_set_output(cur);
    ggml_set_name(cur, "v2_projected");

    // === Append view separator ===
    if (model.view_separator) {
        ggml_tensor * sep = ggml_reshape_2d(ctx0, model.view_separator, 1280, 1);
        if (sep->type != cur->type) {
            sep = ggml_cast(ctx0, sep, cur->type);
        }
        cur = ggml_concat(ctx0, cur, sep, 1);
    }
    cb(cur, "final_output", -1);

    // Build the main graph (final output must be last node)
    ggml_build_forward_expand(gf, cur);
    return gf;
}
