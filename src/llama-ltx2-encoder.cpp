// LTX-2.5 text conditioning: the Gemma-4-12B tower, all-layer capture, and the
// two aggregate projections.
//
// WHAT MAKES THIS DIFFERENT FROM EVERY OTHER TEXT ENCODER IN THE TREE
//
// LTX-2.5 does not condition on the final hidden state. Its
// `text_embedding_projection.video_aggregate_embed.weight` is [4096, 188160],
// and 188160 == 49 * 3840: a learned aggregate over ALL 49 hidden states of the
// 48-block tower. So this forward cannot keep one running activation and hand
// back the last one -- it has to hold every block's output alive and stack them.
// At 3840 x seq per state that is cheap; correctness of the ORDER is the hard
// part, and ltx2_encoder_stack_states in the header documents the measurement
// that settled it.
//
// THE TOWER IS NOT A PLAIN GEMMA-3 EITHER. From the checkpoint's own
// gemma_config, carried into the GGUF as ltx2.encoder.* KV by Task 7b:
//
//   - 48 blocks in a Gemma-3-style 5:1 interleave. The eight blocks at
//     [5,11,17,23,29,35,41,47] are "full_attention": 16 query heads of 512 with
//     ONE KV head, RoPE theta 1e6 rotating only a QUARTER of each head
//     (partial_rotary_factor 0.25 -> 128 of 512 channels), and no sliding
//     window. The other forty are "sliding_attention": 16 query heads of 256
//     with 8 KV heads, RoPE theta 1e4 rotating everything, and a 1024-token
//     causal window.
//   - attention_k_eq_v is true, so on the eight full_attention blocks V IS K.
//     That is not an optimisation this file chose: those blocks carry no
//     v_proj tensor at all, which is why 40 of 48 blocks have one.
//   - every block carries a scalar `layer_scalar` with no counterpart in any
//     Gemma this tree can see. See ltx2_encoder_layer_scalar_mode.
//
// WHAT IS ASSUMED RATHER THAN READ, all of it recorded in the task-7d report:
// there is no Gemma-4 reference implementation available offline (transformers
// 4.57 has gemma/gemma2/gemma3/gemma3n and no gemma4_unified_text), so the
// block wiring below is Gemma-3's -- pre/post norms around both sub-blocks,
// Gemma's (1 + w) RMSNorm, the sqrt(hidden) embedding scale, 1/sqrt(head_dim)
// attention scaling, NeoX-style rotary pairing, a causal mask -- applied to
// this config. Every one of those is a place this could be wrong while still
// producing a finite, plausible tensor.
//
// Three of them are cheap to flip and are exposed as `ltx2_encoder_variant`
// flags so Task 7c's sweep can rank them without a rebuild: the (1 + w) norm,
// the rotary pairing, and the causal mask. `layer_scalar`'s reading is a
// separate five-way switch. The other assumptions are NOT switchable and the
// enum comments say why -- an unexposed assumption with a stated reason is
// honest; an unexposed assumption that merely looks settled is the trap this
// branch keeps falling into.

#include "llama-ltx2.h"
#include "llama-ltx2-gpu.h"

#include "llama-model-loader.h"
#include "llama-vocab.h"
#include "llama-arch.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Slot 0 is the cached vocabulary, slot 1 the ggml_context owning the last
// encode's outputs. Both are handed back to ltx2_free through
// ltx2_encoder_release, which is why the slots live on ltx2_ctx rather than in
// a file-static registry keyed by pointer.
// ---------------------------------------------------------------------------

void ltx2_encoder_release(struct ltx2_ctx * ctx) {
    if (!ctx) { return; }
    void ** v = ltx2_encoder_slot(ctx, 0);
    if (v && *v) { delete (llama_vocab *) *v; *v = nullptr; }
    void ** o = ltx2_encoder_slot(ctx, 1);
    if (o && *o) { ggml_free((struct ggml_context *) *o); *o = nullptr; }
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

bool ltx2_encoder_layer_geometry_of(const struct ltx2_encoder_config * cfg,
                                     int layer,
                                     struct ltx2_encoder_layer_geometry * out) {
    if (!cfg || !out || layer < 0 || layer >= cfg->block_count) {
        return false;
    }
    const bool full = cfg->layer_is_full_attention[layer] != 0;

    *out = {};
    out->is_full_attention = full ? 1 : 0;
    out->n_heads    = cfg->num_attention_heads;
    out->head_dim   = full ? cfg->global_head_dim            : cfg->head_dim;
    out->n_kv_heads = full ? cfg->num_global_key_value_heads : cfg->num_key_value_heads;
    out->rope_theta = full ? cfg->rope_theta_full            : cfg->rope_theta_sliding;

    const float prf = full ? cfg->rope_partial_rotary_factor_full
                           : cfg->rope_partial_rotary_factor_sliding;
    // Rotary width must stay even: ggml rotates in pairs and copies the tail
    // through, so an odd n_dims would straddle a pair.
    int rot = (int) lroundf((float) out->head_dim * prf);
    rot -= rot % 2;
    out->rot_dim = rot;

    // V := K only where the checkpoint actually omits v_proj. Keyed off
    // attention_k_eq_v AND the per-layer flag, so a checkpoint that turned the
    // feature off does not silently keep the substitution.
    out->v_is_k = (full && cfg->attention_k_eq_v) ? 1 : 0;

    // The window is a property of the SLIDING layers only; the global ones see
    // the whole (causal) prefix, which is the entire point of the interleave.
    out->window = full ? 0 : cfg->sliding_window;

    if (out->head_dim <= 0 || out->n_heads <= 0 || out->n_kv_heads <= 0 ||
        out->rot_dim <= 0 || out->rot_dim > out->head_dim ||
        out->n_heads % out->n_kv_heads != 0) {
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// The 49-state stack
// ---------------------------------------------------------------------------

struct ggml_tensor * ltx2_encoder_stack_states(
    struct ggml_context * ctx,
    struct ggml_tensor * const * states,
    int n_states
) {
    if (!ctx || !states || n_states <= 0 || !states[0]) {
        return nullptr;
    }
    const int64_t hidden = states[0]->ne[0];
    const int64_t seq    = states[0]->ne[1];
    for (int i = 0; i < n_states; i++) {
        if (!states[i] || states[i]->ne[0] != hidden || states[i]->ne[1] != seq) {
            return nullptr;
        }
    }

    // Concatenate along a middle axis to get [hidden, n_states, seq], then swap
    // the first two so the STATE index is the fastest-varying one. The `cont`
    // is what makes the permutation real rather than a stride relabelling; a
    // reshape without it would silently hand back the block-major layout, which
    // is the exact bug this ordering exists to avoid.
    struct ggml_tensor * acc = ggml_reshape_3d(ctx, states[0], hidden, 1, seq);
    for (int i = 1; i < n_states; i++) {
        acc = ggml_concat(ctx, acc, ggml_reshape_3d(ctx, states[i], hidden, 1, seq), 1);
    }
    struct ggml_tensor * t = ggml_cont(ctx, ggml_permute(ctx, acc, 1, 0, 2, 3));
    return ggml_reshape_2d(ctx, t, hidden * n_states, seq);
}

// ---------------------------------------------------------------------------
// Tokenization -- the encoder GGUF's own tokenizer.ggml.* KV, through the
// repo's llama_vocab rather than a bespoke reader.
// ---------------------------------------------------------------------------

static llama_vocab * ltx2_encoder_vocab(struct ltx2_ctx * ctx) {
    void ** slot = ltx2_encoder_slot(ctx, 0);
    if (!slot) { return nullptr; }
    if (*slot) { return (llama_vocab *) *slot; }

    const char * path = ltx2_encoder_path_of(ctx);
    if (!path) {
        fprintf(stderr, "ltx2_encoder_tokenize: no encoder file was loaded\n");
        return nullptr;
    }

    llama_vocab * v = nullptr;
    try {
        std::vector<std::string> splits;
        // no_alloc: the vocabulary lives in KV, so nothing here needs tensor
        // data -- important, because the encoder file is 26 GB.
        llama_model_loader ml(/*metadata=*/nullptr, /*set_tensor_data=*/nullptr, /*set_tensor_data_ud=*/nullptr,
                              path, splits, /*file=*/nullptr,
                              /*load_mode=*/LLAMA_LOAD_MODE_AUTO,
                              /*check_tensors=*/false, /*no_alloc=*/true, /*load_mtp=*/false,
                              nullptr, nullptr);
        v = new llama_vocab();
        v->load(ml, ml.llm_kv);
    } catch (const std::exception & e) {
        fprintf(stderr, "ltx2_encoder_tokenize: could not read the tokenizer out of %s: %s\n",
                path, e.what());
        delete v;
        return nullptr;
    }
    *slot = v;
    return v;
}

int ltx2_encoder_tokenize(struct ltx2_ctx * ctx, const char * prompt, int32_t * out, int out_cap) {
    if (!ctx || !prompt || !out || out_cap <= 0) {
        return -1;
    }
    llama_vocab * v = ltx2_encoder_vocab(ctx);
    if (!v) { return -1; }

    // add_special = true gives Gemma's BOS (id 2) and no EOS -- the vocab's own
    // add_bos/add_eos flags, not a choice made here.
    std::vector<llama_token> ids = v->tokenize(std::string(prompt), /*add_special=*/true,
                                                    /*parse_special=*/true);
    if ((int) ids.size() > out_cap) {
        fprintf(stderr, "ltx2_encoder_tokenize: prompt is %zu tokens, buffer holds %d\n",
                ids.size(), out_cap);
        return -1;
    }
    for (size_t i = 0; i < ids.size(); i++) {
        out[i] = (int32_t) ids[i];
    }
    return (int) ids.size();
}

// ---------------------------------------------------------------------------
// Graph pieces
// ---------------------------------------------------------------------------

namespace {

struct ggml_tensor * f32(struct ggml_context * ctx, struct ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 ? t : ggml_cast(ctx, t, GGML_TYPE_F32);
}

// Gemma-4-unified's RMSNorm: normalize, then scale by PLAIN `w`.
// `Gemma4UnifiedRMSNorm.forward` is `_norm(x) * self.weight` -- there is no
// (1 + w) here, unlike Gemma-2/3. The checkpoint agrees independently: its norm
// weights have mean 6.6 and run to 600, which is not a residual around 1.
// The refuted (1 + w) reading stays selectable as a variant flag.
struct ggml_tensor * gemma_norm(struct ggml_context * ctx, struct ggml_tensor * x,
                                struct ggml_tensor * w, float eps, int variant) {
    struct ggml_tensor * n = ggml_rms_norm(ctx, x, eps);
    if (variant & LTX2_ENC_VARIANT_ONE_PLUS_W_RMS_NORM) {
        return ggml_add(ctx, n, ggml_mul(ctx, n, f32(ctx, w)));
    }
    return ggml_mul(ctx, n, f32(ctx, w));
}

// The `proportional` rope of the full_attention blocks, expressed as a channel
// PERMUTATION plus an ordinary NeoX rope.
//
// The reference builds inv_freq as 64 frequencies `base^(-2i/head_dim)` -- the
// exponent runs over the FULL 512-wide head, not over the 128 rotated channels
// -- followed by 192 ZEROS, then applies the usual rotate_half. rotate_half
// pairs channel j with j + head_dim/2, so the rotation touches exactly
// {0..63} u {256..319} and every other channel passes through untouched.
//
// ggml's NeoX rope pairs j with j + n_dims/2 inside the FIRST n_dims channels,
// so gathering those two ranges to the front -- order [0..63, 256..319, rest] --
// makes n_dims = 128 reproduce the pairing exactly. The frequency exponent is
// then fixed by re-basing: base^(-2i/512) == (base^(1/4))^(-2i/128).
//
// The permutation is applied identically to Q and K and to nothing else, and
// attention only ever contracts Q against K over this axis, so it never has to
// be undone -- V is not rotated and o_proj sees the attention output, not K.
struct ggml_tensor * proportional_rope_gather(struct ggml_context * ctx, struct ggml_tensor * x,
                                              int64_t head_dim, int64_t rot_pairs) {
    // x is [head_dim, n_heads, seq]. Slice along dim 0 and reassemble.
    const int64_t half = head_dim / 2;
    auto slice = [&](int64_t off, int64_t n) {
        return ggml_cont(ctx, ggml_view_3d(ctx, x, n, x->ne[1], x->ne[2],
                                           x->nb[1], x->nb[2], (size_t) off * x->nb[0]));
    };
    struct ggml_tensor * out = ggml_concat(ctx, slice(0, rot_pairs), slice(half, rot_pairs), 0);
    if (rot_pairs < half) {
        out = ggml_concat(ctx, out, slice(rot_pairs, half - rot_pairs), 0);
        out = ggml_concat(ctx, out, slice(half + rot_pairs, half - rot_pairs), 0);
    }
    return out;
}

struct ggml_tensor * linear(struct ggml_context * ctx, struct ggml_tensor * x,
                            struct ggml_tensor * w) {
    return ggml_mul_mat(ctx, w, x);
}

// One residual add, under whichever reading of `layer_scalar` is selected.
// Every mode goes through here so the five are genuinely five wirings and not
// four wirings plus a fallthrough -- see ltx2_encoder_layer_scalar_mode for why
// the space is shaped this way. Returns null on an unknown mode rather than
// picking one; the setter refuses those, so reaching it means memory got
// scribbled on, and a silent default is exactly what this file refuses.
struct ggml_tensor * apply_layer_scalar(struct ggml_context * ctx,
                                        struct ggml_tensor * h,
                                        struct ggml_tensor * delta,
                                        struct ggml_tensor * s,
                                        int mode, bool is_attn) {
    switch (mode) {
        case LTX2_ENC_LAYER_SCALAR_BOTH_RESIDUALS:
            return ggml_add(ctx, h, ggml_mul(ctx, delta, s));
        case LTX2_ENC_LAYER_SCALAR_ATTN_ONLY:
            return ggml_add(ctx, h, is_attn ? ggml_mul(ctx, delta, s) : delta);
        case LTX2_ENC_LAYER_SCALAR_MLP_ONLY:
            return ggml_add(ctx, h, is_attn ? delta : ggml_mul(ctx, delta, s));
        case LTX2_ENC_LAYER_SCALAR_RESIDUAL_STREAM:
            // The other shape of hypothesis: the scalar damps the STREAM the
            // delta lands in, not the delta. Not a reparameterisation of the
            // above -- it compounds across the 48 blocks and the modes above
            // do not.
            return ggml_add(ctx, ggml_mul(ctx, h, s), delta);
        case LTX2_ENC_LAYER_SCALAR_IGNORED:
            return ggml_add(ctx, h, delta);
        case LTX2_ENC_LAYER_SCALAR_BLOCK_OUTPUT:
            // The reference: both residual adds run plain, and the scalar is
            // applied ONCE to the block's output. Handled here so the mode
            // still goes through the one function, but the multiply happens on
            // the MLP side only -- the attention side is a bare add.
            return is_attn ? ggml_add(ctx, h, delta)
                           : ggml_mul(ctx, ggml_add(ctx, h, delta), s);
        default:
            return nullptr;
    }
}

// Causal mask, optionally windowed. `window > 0` keeps j in (i - window, i],
// which is Gemma's sliding attention; `window == 0` is the plain causal prefix.
// Written into a data-backed context so it can be shared across the 48 blocks.
//
// LTX2_ENC_VARIANT_BIDIRECTIONAL drops the causal half while KEEPING the
// window, because the window is stated by the config and the causality is only
// inferred (from `use_bidirectional_attention: "vision"`). Those are two
// different confidences and the switch must not conflate them.
struct ggml_tensor * build_mask(struct ggml_context * aux, int64_t seq, int window, int variant) {
    const bool bidir = (variant & LTX2_ENC_VARIANT_BIDIRECTIONAL) != 0;
    struct ggml_tensor * m = ggml_new_tensor_2d(aux, GGML_TYPE_F32, seq, seq);
    if (!m || !m->data) { return nullptr; }
    float * d = (float *) m->data;
    for (int64_t i = 0; i < seq; i++) {          // query
        for (int64_t j = 0; j < seq; j++) {      // key
            const bool causal  = bidir || j <= i;
            const int64_t dist = j > i ? j - i : i - j;
            const bool in_win  = (window <= 0) || (bidir ? dist < (int64_t) window
                                                         : j > i - (int64_t) window);
            d[i * seq + j] = (causal && in_win) ? 0.0f : -INFINITY;
        }
    }
    return m;
}

}  // namespace

// ---------------------------------------------------------------------------
// The tower
// ---------------------------------------------------------------------------

bool ltx2_encode_tokens(struct ltx2_ctx * ctx,
                        const int32_t * tokens, int n_tokens,
                        struct ggml_tensor ** cond_video,
                        struct ggml_tensor ** cond_audio,
                        struct ggml_tensor ** states_out, int states_cap, int * n_states_out) {
    if (!ctx || !tokens || n_tokens <= 0) {
        fprintf(stderr, "ltx2_encode_tokens: no tokens\n");
        return false;
    }
    const struct ltx2_encoder_config  * ec = ltx2_encoder_config_of(ctx);
    const struct ltx2_encoder_weights * w  = ltx2_encoder_weights_of(ctx);
    if (!ec || !w || !w->layers || w->n_layers != ec->block_count) {
        fprintf(stderr, "ltx2_encode_tokens: no text encoder was loaded (pass encoder_path to ltx2_load)\n");
        return false;
    }

    const int n_states = LTX2_ENCODER_N_AGGREGATE_STATES(ec->block_count);
    if (n_states_out) { *n_states_out = n_states; }
    if (states_out && states_cap < n_states) {
        fprintf(stderr, "ltx2_encode_tokens: %d hidden states to hand back, caller has room for %d\n",
                n_states, states_cap);
        return false;
    }

    // The aggregate projection's input width is the model's own statement of
    // how many states it expects. If the tower's depth and the projection
    // disagree, stacking anyway would produce a correctly-shaped wrong answer
    // for one of them -- refuse instead.
    const int64_t hidden = ec->hidden_size;
    if (!w->agg_video_w || !w->agg_audio_w) {
        fprintf(stderr, "ltx2_encode_tokens: the aggregate projections are missing\n");
        return false;
    }
    if (w->agg_video_w->ne[0] != hidden * n_states || w->agg_audio_w->ne[0] != hidden * n_states) {
        fprintf(stderr, "ltx2_encode_tokens: the aggregate projections take %lld/%lld inputs but the "
                        "tower produces %d states x %lld = %lld\n",
                (long long) w->agg_video_w->ne[0], (long long) w->agg_audio_w->ne[0],
                n_states, (long long) hidden, (long long) (hidden * n_states));
        return false;
    }

    const int seq = n_tokens;

    // ---- data-backed aux context: token ids, positions, the two masks -------
    const size_t aux_mem = (size_t) seq * (size_t) seq * sizeof(float) * 2
                         + (size_t) seq * sizeof(int32_t) * 2
                         + 16ull * 1024 * 1024;
    struct ggml_init_params ap = { aux_mem, nullptr, /*.no_alloc =*/ false };
    struct ggml_context * aux = ggml_init(ap);
    if (!aux) {
        fprintf(stderr, "ltx2_encode_tokens: could not allocate the %zu-byte table context\n", aux_mem);
        return false;
    }

    struct ggml_tensor * ids = ggml_new_tensor_1d(aux, GGML_TYPE_I32, seq);
    struct ggml_tensor * pos = ggml_new_tensor_1d(aux, GGML_TYPE_I32, seq);
    for (int i = 0; i < seq; i++) {
        const int32_t id = tokens[i];
        if (id < 0 || id >= ec->vocab_size) {
            fprintf(stderr, "ltx2_encode_tokens: token %d at position %d is outside the %d-token vocabulary\n",
                    id, i, ec->vocab_size);
            ggml_free(aux);
            return false;
        }
        ((int32_t *) ids->data)[i] = id;
        ((int32_t *) pos->data)[i] = i;
    }

    const int variant = ltx2_encoder_variant_of(ctx);
    struct ggml_tensor * mask_causal  = build_mask(aux, seq, 0, variant);
    struct ggml_tensor * mask_sliding = build_mask(aux, seq, ec->sliding_window, variant);
    if (!mask_causal || !mask_sliding) {
        fprintf(stderr, "ltx2_encode_tokens: could not build the attention masks\n");
        ggml_free(aux);
        return false;
    }

    // ---- graph context -----------------------------------------------------
    const size_t n_nodes = 65536;
    const size_t g_mem = n_nodes * (ggml_tensor_overhead() + 128) + ggml_graph_overhead_custom(n_nodes, false);
    struct ggml_init_params gp = { g_mem, nullptr, /*.no_alloc =*/ true };
    struct ggml_context * gctx = ggml_init(gp);
    if (!gctx) {
        fprintf(stderr, "ltx2_encode_tokens: could not allocate the %zu-byte graph context\n", g_mem);
        ggml_free(aux);
        return false;
    }

    auto bail = [&](const char * why) {
        fprintf(stderr, "ltx2_encode_tokens: %s\n", why);
        ggml_free(gctx);
        ggml_free(aux);
        return false;
    };

    const float eps = ec->rms_norm_eps;
    const int   ls_mode = ltx2_encoder_layer_scalar_mode_of(ctx);

    // ---- state 0: the scaled embedding -------------------------------------
    // Gemma scales the embedding lookup by sqrt(hidden). Without it every
    // downstream RMSNorm sees a differently-scaled input and the whole tower
    // drifts -- and because RMSNorm is scale-invariant, the drift shows up only
    // through the residual stream, i.e. subtly.
    struct ggml_tensor * h = ggml_get_rows(gctx, w->embed_tokens, ids);
    h = ggml_scale(gctx, h, sqrtf((float) hidden));

    std::vector<struct ggml_tensor *> states;
    states.reserve((size_t) n_states);
    states.push_back(h);

    for (int il = 0; il < ec->block_count; il++) {
        struct ltx2_encoder_layer_geometry g = {};
        if (!ltx2_encoder_layer_geometry_of(ec, il, &g)) {
            char why[128];
            snprintf(why, sizeof(why), "block %d has an unusable geometry", il);
            return bail(why);
        }
        const struct ltx2_encoder_layer_weights & lw = w->layers[il];

        // V := K on the full_attention blocks. There is no v_proj there to use.
        if (!g.v_is_k && !lw.v_proj) {
            char why[160];
            snprintf(why, sizeof(why),
                     "block %d is a sliding_attention block but carries no v_proj", il);
            return bail(why);
        }
        if (g.v_is_k && lw.v_proj) {
            char why[160];
            snprintf(why, sizeof(why),
                     "block %d is a full_attention block (V := K) yet carries a v_proj -- the "
                     "checkpoint and attention_k_eq_v disagree", il);
            return bail(why);
        }

        // ---- attention -----------------------------------------------------
        struct ggml_tensor * x = gemma_norm(gctx, h, lw.input_layernorm, eps, variant);

        struct ggml_tensor * q = linear(gctx, x, lw.q_proj);   // [n_heads*hd, seq]
        struct ggml_tensor * k = linear(gctx, x, lw.k_proj);   // [n_kv*hd,    seq]
        struct ggml_tensor * v = g.v_is_k ? k : linear(gctx, x, lw.v_proj);

        q = ggml_reshape_3d(gctx, q, g.head_dim, g.n_heads,    seq);
        k = ggml_reshape_3d(gctx, k, g.head_dim, g.n_kv_heads, seq);
        v = ggml_reshape_3d(gctx, v, g.head_dim, g.n_kv_heads, seq);

        // Per-head RMSNorm on Q and K, before the rotation (Gemma's order).
        q = gemma_norm(gctx, q, lw.q_norm, eps, variant);
        k = gemma_norm(gctx, k, lw.k_norm, eps, variant);

        // V carries its own norm, and it is SCALE-FREE: the reference builds it
        // as `Gemma4UnifiedRMSNorm(head_dim, eps, with_scale=False)`, so there is
        // no v_norm tensor in the checkpoint to look for and its absence is not
        // evidence the norm is absent. V is normalized from the RAW k_proj/v_proj
        // output and is never rotated.
        v = ggml_rms_norm(gctx, v, eps);

        // NeoX pairing -- (x[j], x[j + rot/2]) -- which is what transformers'
        // rotate_half does and what Gemma checkpoints are laid out for; our
        // converter copies the projections through unpermuted, so this is the
        // pairing that matches them. `rot_dim < head_dim` on the full blocks
        // leaves the remaining channels unrotated, which is precisely
        // partial_rotary_factor.
        const int rope_mode = (variant & LTX2_ENC_VARIANT_ROPE_INTERLEAVED)
                            ? GGML_ROPE_TYPE_NORMAL : GGML_ROPE_TYPE_NEOX;
        int   rope_dims  = g.rot_dim;
        float rope_theta = g.rope_theta;
        if (g.rot_dim < g.head_dim) {
            // `proportional` rope -- see proportional_rope_gather. Re-base so the
            // 128-wide NeoX rotation carries the reference's head_dim-wide
            // exponent, then gather the two rotated ranges to the front.
            rope_theta = powf(g.rope_theta, (float) g.rot_dim / (float) g.head_dim);
            q = proportional_rope_gather(gctx, q, g.head_dim, g.rot_dim / 2);
            k = proportional_rope_gather(gctx, k, g.head_dim, g.rot_dim / 2);
            rope_dims = g.rot_dim;
        }
        q = ggml_rope_ext(gctx, q, pos, nullptr, rope_dims, rope_mode,
                          0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(gctx, k, pos, nullptr, rope_dims, rope_mode,
                          0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        // [hd, n_heads, seq] -> [hd, seq, n_heads] so the head axis broadcasts.
        q = ggml_cont(gctx, ggml_permute(gctx, q, 0, 2, 1, 3));
        k = ggml_cont(gctx, ggml_permute(gctx, k, 0, 2, 1, 3));

        // GQA rides ggml_mul_mat's dim-2 broadcast: 16 query heads over 8 (or
        // 1) KV heads, no explicit repeat.
        struct ggml_tensor * kq = ggml_mul_mat(gctx, k, q);   // [seq_k, seq_q, n_heads]
        // Scale 1.0, NOT 1/sqrt(head_dim). `Gemma4UnifiedTextAttention.__init__`
        // sets `self.scaling = 1.0` and passes it explicitly, so the
        // `head_dim**-0.5` default inside eager_attention_forward never runs.
        // Q and K are already RMS-normalized per head, which is what makes an
        // unscaled logit well-conditioned; dividing again by 16 (sliding) or
        // 22.6 (global) flattens the softmax, and flattening it matters more the
        // more keys there are.
        kq = ggml_soft_max_ext(gctx, kq, g.window > 0 ? mask_sliding : mask_causal,
                               1.0f, 0.0f);

        // V transposed to [seq_k, hd, n_kv] for the second matmul.
        struct ggml_tensor * vt = ggml_cont(gctx, ggml_permute(gctx, v, 1, 2, 0, 3));
        struct ggml_tensor * o  = ggml_mul_mat(gctx, vt, kq);  // [hd, seq_q, n_heads]

        o = ggml_cont(gctx, ggml_permute(gctx, o, 0, 2, 1, 3));            // [hd, n_heads, seq]
        o = ggml_reshape_2d(gctx, o, (int64_t) g.head_dim * g.n_heads, seq);
        o = linear(gctx, o, lw.o_proj);
        o = gemma_norm(gctx, o, lw.post_attention_layernorm, eps, variant);

        h = apply_layer_scalar(gctx, h, o, f32(gctx, lw.layer_scalar), ls_mode, /*is_attn=*/true);
        if (!h) { return bail("unknown layer_scalar mode"); }

        // ---- feed-forward --------------------------------------------------
        struct ggml_tensor * y = gemma_norm(gctx, h, lw.pre_feedforward_layernorm, eps, variant);
        // hidden_activation = gelu_pytorch_tanh; ggml_gelu is the tanh
        // approximation (ggml_gelu_erf is the exact one).
        struct ggml_tensor * gate = ggml_gelu(gctx, linear(gctx, y, lw.gate_proj));
        y = ggml_mul(gctx, gate, linear(gctx, y, lw.up_proj));
        y = linear(gctx, y, lw.down_proj);
        y = gemma_norm(gctx, y, lw.post_feedforward_layernorm, eps, variant);

        h = apply_layer_scalar(gctx, h, y, f32(gctx, lw.layer_scalar), ls_mode, /*is_attn=*/false);
        if (!h) { return bail("unknown layer_scalar mode"); }

        // HuggingFace's hidden-state tuple appends BEFORE each block and the
        // post-model.norm state after the last one, so the raw output of the
        // final block is the one state that never appears.
        if (il + 1 < ec->block_count) {
            states.push_back(h);
        }
    }
    states.push_back(gemma_norm(gctx, h, w->final_norm, eps, variant));

    if ((int) states.size() != n_states) {
        return bail("captured hidden-state count does not match the tower depth");
    }

    // ---- text_encoder_norm_type --------------------------------------------
    //
    // PER_TOKEN_RMS: every captured state is RMS-normalized per token over the
    // hidden axis before it enters the stack. The raw states span 51x in RMS
    // across the tower while the aggregate projection's per-state column norms
    // span only ~2x, so stacking them raw hands state 48 twenty-five times the
    // weight state 0 gets. `states_out` keeps the RAW tensors: it is documented
    // as the tower's hidden states, and it is the aggregate's input -- not the
    // tower's output -- that this key describes.
    std::vector<struct ggml_tensor *> stack_in = states;
    const struct ltx2_config * dit_cfg = ltx2_config_of(ctx);
    const int tenorm = dit_cfg ? dit_cfg->text_encoder_norm_type : LTX2_TEXT_ENC_NORM_NONE;
    if (tenorm == LTX2_TEXT_ENC_NORM_PER_TOKEN_RMS) {
        for (int i = 0; i < n_states; i++) {
            stack_in[(size_t) i] = ggml_rms_norm(gctx, stack_in[(size_t) i], eps);
        }
    } else if (tenorm != LTX2_TEXT_ENC_NORM_NONE) {
        return bail("unknown text_encoder_norm_type");
    }

    // ---- stack + the two aggregate projections -----------------------------
    struct ggml_tensor * stacked = ltx2_encoder_stack_states(gctx, stack_in.data(), n_states);
    if (!stacked) { return bail("could not stack the hidden states"); }

    // PER-MODALITY RESCALE, before each projection and not after. diffusers 0.40
    // connectors.py, the `per_modality_projections` (LTX-2.3+) branch:
    //
    //     video_scale_factor = sqrt(video_hidden_dim / caption_channels)
    //     video_text_emb_proj = self.video_text_proj_in(norm_emb * video_scale_factor)
    //
    // and the audio pair the same with audio_hidden_dim. It compensates the
    // per-token RMS normalization above for the width each stream projects into:
    // sqrt(4096/3840) = 1.0328 for video, sqrt(2048/3840) = 0.7303 for audio.
    // It multiplies the INPUT, so the projections' biases are unscaled -- which
    // is why it cannot be folded into a single scale of the result.
    const double cap_ch = dit_cfg ? (double) dit_cfg->caption_channels : 0.0;
    float sv = 1.0f, sa = 1.0f;
    if (cap_ch > 0.0 && dit_cfg) {
        sv = (float) sqrt((double) dit_cfg->cross_attention_dim       / cap_ch);
        sa = (float) sqrt((double) dit_cfg->audio_cross_attention_dim / cap_ch);
    }
    struct ggml_tensor * stk_v = (sv == 1.0f) ? stacked : ggml_scale(gctx, stacked, sv);
    struct ggml_tensor * stk_a = (sa == 1.0f) ? stacked : ggml_scale(gctx, stacked, sa);

    struct ggml_tensor * cv = ggml_add(gctx, ggml_mul_mat(gctx, w->agg_video_w, stk_v),
                                       f32(gctx, w->agg_video_b));
    struct ggml_tensor * ca = ggml_add(gctx, ggml_mul_mat(gctx, w->agg_audio_w, stk_a),
                                       f32(gctx, w->agg_audio_b));

    // ---- compute -----------------------------------------------------------
    struct ggml_cgraph * gf = ggml_new_graph_custom(gctx, n_nodes, false);
    ggml_build_forward_expand(gf, cv);
    ggml_build_forward_expand(gf, ca);
    if (states_out) {
        // TRAP: every captured state is CONSUMED (by the next block, and by the
        // stack), so the allocator is free to reuse its buffer the moment the
        // last consumer has run -- handing the caller a live tensor pointing at
        // someone else's numbers. ggml_set_output is what pins them.
        for (int i = 0; i < n_states; i++) {
            ggml_set_output(states[(size_t) i]);
            ggml_build_forward_expand(gf, states[(size_t) i]);
        }
    }

    // ---- the accelerated path ----------------------------------------------
    //
    // THE ONLY SOUND DEGRADATION IS "THE DEVICE WAS NEVER PREPARED".
    //
    // Once ltx2_gpu_prepare succeeds, this stage's weights live in device buffers
    // and their ->data is device memory. Handing that same graph to the CPU backend
    // makes it read a Vulkan/CUDA allocation as host memory, which segfaults inside
    // ggml_compute_forward_dup -- verified, not theorised: test_gpu_degradation_paths
    // forced a run failure and the "retrying on the CPU" retry crashed every time
    // until this changed. So a failure AFTER a successful prepare is a hard failure
    // with a diagnostic, not a retry.
    //
    // The degradation that does work, and is the one that matters, is upstream:
    // no device, backend init failure, or a weight upload that failed and rolled
    // every tensor back to host memory. In all three ltx2_gpu_prepare returns false,
    // the weights are host-resident, and the CPU path below is exactly the
    // pre-offload code.
    //
    // The 26 GiB bf16 Gemma tower is the single biggest host-RAM consumer of an
    // LTX-2.5 render, and on the fleet's 96 GiB-VRAM / 60 GiB-RAM box that is
    // what makes a long clip impossible rather than merely slow. The weights
    // migrate into device buffers once (ltx2_gpu_prepare over ctx_enc, cached on
    // ltx2_ctx so a second encode does not re-upload) and the forward runs on a
    // ggml_backend_sched over {GPU, CPU}, which falls back per-op rather than
    // failing. Everything degrades to the CPU path below.
    //
    // The 49 captured hidden states stay device-resident for the run and are
    // copied out with everything else: at 3840 x seq f32 they are ~0.6 MiB per
    // state per 1k tokens, immaterial next to the weights.
    bool ok = false;
    bool device_ran = false;
    ggml_backend_t backend = nullptr;
    ggml_gallocr_t alloc   = nullptr;

    // Non-empty exactly when the accelerated path ran: sched's buffers die with
    // sched, so the results have to be read back INSIDE ltx2_gpu_run. Order is
    // cv, ca, then the captured states -- the same order copy_out visits them.
    std::vector<std::vector<char>> host_out;

    struct ltx2_gpu_state * g = ltx2_encoder_gpu_state(ctx);
    // A STREAMED encoder whose device buffers were released (see
    // ltx2_encoder_release_device) has no host copy to migrate; it must be
    // streamed again from the file. ltx2_gpu_free reset `tried`, so this is
    // the "not prepared" state; ltx2_gpu_prepare below would otherwise walk a
    // no_alloc context and migrate nothing usable.
    if (g && !g->tried && ltx2_encoder_was_streamed(ctx)) {
        // Release any previous device buffers before restreaming; otherwise a
        // release/reprepare cycle leaks the old backend and every buffer it owns.
        ltx2_gpu_free(*g);
        if (!ltx2_gpu_prepare_streamed(*g, ltx2_encoder_path_of(ctx), ltx2_encoder_gguf(ctx),
                                       ltx2_encoder_weight_ctx(ctx), ltx2_n_threads_of(ctx),
                                       "encoder", "text encoder")) {
            return bail("the text encoder's device buffers were released and could not be "
                        "streamed back from the file");
        }
    }
    if (g && ltx2_gpu_prepare(*g, ltx2_encoder_weight_ctx(ctx), ltx2_n_threads_of(ctx),
                              "encoder", "text encoder")) {
        // No `inputs`: this graph has no ggml_set_input leaf -- the token
        // embeddings and every scalar arrived as data-backed tensors in `aux`,
        // which ltx2_gpu_run finds by walking the graph and stages itself.
        std::vector<std::pair<struct ggml_tensor *, void *>> outs;
        host_out.reserve((size_t) n_states + 2);
        auto want = [&](struct ggml_tensor * t) {
            host_out.emplace_back(ggml_nbytes(t));
            outs.push_back({ t, host_out.back().data() });
        };
        want(cv);
        want(ca);
        if (states_out) {
            for (int i = 0; i < n_states; i++) { want(states[(size_t) i]); }
        }
        ok = ltx2_gpu_run(*g, gf, {}, outs, "encoder");
        if (!ok) {
            host_out.clear();
            return bail("the accelerated forward failed and the tower's weights are "
                        "device-resident, so there is no CPU graph to retry -- set "
                        "LLAMA_LTX2_DEVICE=CPU or LLAMA_LTX2_CPU_STAGES=encoder "
                        "to run this stage host-side");
        }
        device_ran = true;
    }

    // ---- the CPU path (what runs when no GPU was prepared) -----------------
    if (!device_ran) {
        backend = ggml_backend_cpu_init();
        if (!backend) { return bail("no CPU backend"); }
        ggml_backend_cpu_set_n_threads(backend, ltx2_n_threads_of(ctx));

        alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!alloc || !ggml_gallocr_alloc_graph(alloc, gf)) {
            if (alloc) { ggml_gallocr_free(alloc); }
            ggml_backend_free(backend);
            return bail("graph allocation failed");
        }
        ok = (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    }

    // ---- copy the results somewhere that outlives the graph ----------------
    // The graph's tensors live in the gallocr buffer, which dies with this
    // call. Anything the caller keeps has to be copied into a context owned by
    // ltx2_ctx -- and the previous encode's context is released here, which is
    // why the header says a second encode invalidates the first's tensors.
    if (ok) {
        void ** oslot = ltx2_encoder_slot(ctx, 1);
        if (oslot && *oslot) { ggml_free((struct ggml_context *) *oslot); *oslot = nullptr; }

        size_t need = ggml_nbytes(cv) + ggml_nbytes(ca) + 1024;
        if (states_out) {
            for (int i = 0; i < n_states; i++) { need += ggml_nbytes(states[(size_t) i]) + 256; }
        }
        need += (size_t) (n_states + 4) * ggml_tensor_overhead() + 1024 * 1024;

        struct ggml_init_params op = { need, nullptr, /*.no_alloc =*/ false };
        struct ggml_context * octx = ggml_init(op);
        if (!octx) {
            ok = false;
        } else {
            // On the accelerated path the numbers were already read back into
            // host_out (sched's buffers are gone by now and src->data dangles);
            // on the CPU path they are still in the gallocr buffer.
            size_t oi = 0;
            auto copy_out = [&](struct ggml_tensor * src) {
                struct ggml_tensor * d = ggml_new_tensor(octx, src->type, ggml_n_dims(src), src->ne);
                if (!host_out.empty()) {
                    memcpy(d->data, host_out[oi].data(), ggml_nbytes(src));
                } else {
                    ggml_backend_tensor_get(src, d->data, 0, ggml_nbytes(src));
                }
                oi++;
                return d;
            };
            struct ggml_tensor * dv = copy_out(cv);
            struct ggml_tensor * da = copy_out(ca);
            for (int i = 0; states_out && i < n_states; i++) {
                states_out[i] = copy_out(states[(size_t) i]);
            }
            if (cond_video) { *cond_video = dv; }
            if (cond_audio) { *cond_audio = da; }
            if (oslot) { *oslot = octx; } else { ggml_free(octx); ok = false; }
        }
    }

    if (alloc)   { ggml_gallocr_free(alloc); }
    if (backend) { ggml_backend_free(backend); }
    ggml_free(gctx);
    ggml_free(aux);
    return ok;
}

bool ltx2_encode_prompt(struct ltx2_ctx * ctx, const char * prompt,
                        struct ggml_tensor ** cond_video,
                        struct ggml_tensor ** cond_audio) {
    if (!ctx || !prompt) { return false; }

    std::vector<int32_t> ids(8192);
    const int n = ltx2_encoder_tokenize(ctx, prompt, ids.data(), (int) ids.size());
    if (n <= 0) {
        fprintf(stderr, "ltx2_encode_prompt: the prompt produced no tokens\n");
        return false;
    }
    return ltx2_encode_tokens(ctx, ids.data(), n, cond_video, cond_audio, nullptr, 0, nullptr);
}
