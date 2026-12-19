// DeepSeek V4 Flash DSpark draft graphs (Task 16A). Reference: HF inference/model.py DSparkBlock / DSparkAttention / DSparkMarkovHead / DSparkConfidenceHead
// (lines 744-877, 906-936) and tests/deepseek4/ref_layers.py RefDSpark (a port of those classes, checked against the real HF code in test_dspark_ref.py).
// Declarations and the contract: the "DSpark draft" block at the end of models.h.
#include "models.h"

#include "llama-model.h"
#include "llama-graph.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {

int dsv4_dspark_n_stage(const llama_hparams & hp) {
    GGML_ASSERT(hp.dsv4_n_mtp > 0 && hp.dsv4_dspark_block_size > 0 && "deepseek4: the model has no DSpark stages");
    return (int) hp.dsv4_n_mtp;
}

// last rd dims of x [hd, H, T] rotated (ratio-0 RoPE: rope_theta, no YaRN), the rest kept; fp8_sim: the fp8 simulation of the nope dims (model.py:758 / 774)
ggml_tensor * dspark_rope_tail(const dsv4_graph_ctx & g, ggml_tensor * x, ggml_tensor * pos, bool fp8_sim) {
    ggml_context * ctx0 = g.ctx0;
    const auto & hp = g.model.hparams;
    const int64_t hd = x->ne[0], rd = hp.n_rot();
    const size_t  es = ggml_element_size(x);
    ggml_tensor * nope = ggml_view_3d(ctx0, x, hd - rd, x->ne[1], x->ne[2], x->nb[1], x->nb[2], 0);
    ggml_tensor * tail = ggml_view_3d(ctx0, x, rd,      x->ne[1], x->ne[2], x->nb[1], x->nb[2], (hd - rd) * es);
    tail = dsv4_rope_probe(ctx0, ggml_cont(ctx0, tail), pos, hp, 0);
    nope = fp8_sim ? ggml_dsv4_actq(ctx0, nope, GGML_DSV4_ACTQ_FP8_E4M3, dsv4_fp8_block(hd - rd), true) : ggml_cont(ctx0, nope);
    return ggml_concat(ctx0, nope, tail, 0);
}

// kv_norm(wkv u) with the RoPE at `pos` and the fp8 simulation: [hd, T]
ggml_tensor * dspark_kv_rows(const dsv4_graph_ctx & g, const dsv4_layer_weights & w, ggml_tensor * u, ggml_tensor * pos) {
    const auto & hp = g.model.hparams;
    const int64_t hd = w.wkv->ne[1], T = u->ne[1];
    ggml_tensor * kv = build_dsv4_norm(g, ggml_mul_mat(g.ctx0, w.wkv, u), w.kv_norm);
    const bool sim = (dsv4_act_sim_mode(g) & DSV4_ACT_SIM_FP8) != 0;
    if (hp.dsv4_v41) {
        kv = ggml_reshape_2d(g.ctx0, dspark_rope_tail(g, ggml_reshape_3d(g.ctx0, kv, hd, 1, T), pos, false), hd, T);
        if (sim) {
            kv = ggml_dsv4_actq(g.ctx0, kv, GGML_DSV4_ACTQ_FP8_E4M3, (int) std::gcd<int64_t, int64_t>(hd, 32), true);
        }
        return kv;
    }
    return ggml_reshape_2d(g.ctx0, dspark_rope_tail(g, ggml_reshape_3d(g.ctx0, kv, hd, 1, T), pos, sim), hd, T);
}

// DSparkAttention.forward for a decode call: block rows u [n_embd, B] against [ring ; block rows]
ggml_tensor * dspark_attn(const dsv4_graph_ctx & g, int il, ggml_tensor * u, ggml_tensor * ring, const dsv4_dspark_draft_in & in) {
    ggml_context * ctx0 = g.ctx0;
    const auto & hp = g.model.hparams;
    const dsv4_layer_weights & w = g.model.layers[il].dsv4;
    GGML_ASSERT(w.wq_a && w.q_a_norm && w.wq_b && w.wkv && w.kv_norm && w.attn_sink && w.wo_a && w.wo_b);
    const int64_t hd = w.wkv->ne[1], H = w.attn_sink->ne[0], B = u->ne[1], rd = hp.n_rot();
    const int64_t G  = hp.tp_dsv4_o_groups();
    const int64_t olr = w.wo_a->ne[1] / G;
    GGML_ASSERT(!g.tp && "deepseek4: the DSpark draft has no tensor-parallel graph yet (Task 16 T7)");
    GGML_ASSERT(G > 0 && H % G == 0 && rd > 0 && rd < hd && rd % 2 == 0);
    GGML_ASSERT(ring->ne[0] == hd && ring->ne[1] >= (int64_t) hp.dsv4_window && ring->type == GGML_TYPE_F32);   // window (+ R rollback slots)
    GGML_ASSERT(in.mask->ne[0] == ring->ne[1] + B && in.mask->ne[1] == B && in.pos->ne[0] == B && in.neg_pos->ne[0] == B);

    ggml_tensor * qr = build_dsv4_norm(g, ggml_mul_mat(ctx0, w.wq_a, u), w.q_a_norm);
    ggml_tensor * q  = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, w.wq_b, qr), hd, H, B);
    if (!hp.dsv4_v41) {
        q = ggml_rms_norm(ctx0, q, hp.f_norm_rms_eps);
    }
    q = dspark_rope_tail(g, q, in.pos, false);
    ggml_tensor * kv = dspark_kv_rows(g, w, u, in.pos);                                  // [hd, B]: recomputed every call, never cached
    ggml_tensor * K  = ggml_concat(ctx0, ring, kv, 1);                                   // [hd, win + B]
    ggml_tensor * o  = build_dsv4_sparse_attn(g, q, K, in.mask, nullptr, nullptr, nullptr, w.attn_sink, 1.0f / std::sqrt((float) hd));   // [hd, H, B]
    o = dspark_rope_tail(g, o, in.neg_pos, false);                                       // inverse RoPE
    ggml_tensor * o3 = ggml_reshape_3d(ctx0, o, hd * (H / G), G, B);
    if (hp.dsv4_v41 && (dsv4_act_sim_mode(g) & DSV4_ACT_SIM_FP8)) {
        o3 = ggml_dsv4_actq(ctx0, o3, GGML_DSV4_ACTQ_FP8_E4M3, (int) std::gcd<int64_t, int64_t>(hd * (H / G), 32), true);
    }
    ggml_tensor * og = ggml_cont(ctx0, ggml_permute(ctx0, o3, 0, 2, 1, 3));                                                 // [in, B, G]
    ggml_tensor * wa = ggml_view_3d(ctx0, w.wo_a, w.wo_a->ne[0], olr, G, w.wo_a->nb[1], w.wo_a->nb[1] * olr, 0);          // [in, olr, G]
    ggml_tensor * oa = ggml_cont(ctx0, ggml_permute(ctx0, build_dsv4_grouped_wo_a(g, wa, og), 0, 2, 1, 3));              // [olr, G, B]
    return ggml_mul_mat(ctx0, w.wo_b, ggml_reshape_2d(ctx0, oa, G * olr, B));
}

} // namespace

dsv4_dspark_state dsv4_dspark_state_new(ggml_context * ctx, const llama_model & model, int64_t slots) {
    const auto & hp = model.hparams;
    const int n = dsv4_dspark_n_stage(hp);
    dsv4_dspark_state st;
    GGML_ASSERT(slots == 0 || slots >= (int64_t) hp.dsv4_window);
    st.win = slots > 0 ? slots : hp.dsv4_window;
    for (int k = 0; k < n; ++k) {
        const int64_t hd = model.layers[hp.n_layer() + k].dsv4.wkv->ne[1];
        st.ring.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hd, st.win));
    }
    return st;
}

ggml_tensor * build_dsv4_dspark_hidden(const dsv4_graph_ctx & g, const std::vector<ggml_tensor *> & layer_out, const dsv4_dspark_opts & o,
                                       const std::vector<ggml_tensor *> * taps) {
    ggml_context * ctx0 = g.ctx0;
    const auto & hp = g.model.hparams;
    // the tap needs the dspark keys only (target layer ids), not the stage tensors (Task 16D: the production main GGUF has none)
    GGML_ASSERT(hp.dsv4_dspark_block_size > 0 && hp.dsv4_dspark_n_target > 0 && layer_out.size() >= hp.n_layer());
    GGML_ASSERT(!taps || taps->size() == hp.dsv4_dspark_n_target);
    ggml_tensor * out = nullptr;
    for (uint32_t i = 0; i < hp.dsv4_dspark_n_target; ++i) {
        if (taps && o.target_shift == 0) {
            ggml_tensor * mm = (*taps)[i];                                                    // the mean realized right after its layer (Task 16D), [n_embd, T]
            GGML_ASSERT(mm && mm->ne[0] == layer_out[0]->ne[0] && mm->ne[1] == layer_out[0]->ne[2]);
            out = out ? ggml_concat(ctx0, out, mm, 0) : mm;
            continue;
        }
        const int64_t t = std::max<int64_t>((int64_t) hp.dsv4_dspark_target_layers[i] - o.target_shift, 0);
        ggml_tensor * X = layer_out[t];                                                       // [n_embd, hc, T]
        GGML_ASSERT(X->ne[1] == (int64_t) hp.hc_mult);
        // h.mean(dim=2): the mean over the hc streams
        ggml_tensor * m = ggml_mean(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, X, 1, 0, 2, 3)));   // [1, n_embd, T]
        m = ggml_reshape_2d(ctx0, m, X->ne[0], X->ne[2]);
        out = out ? ggml_concat(ctx0, out, m, 0) : m;
    }
    return out;                                                                               // [n_target * n_embd, T]
}

dsv4_dspark_ctx_in dsv4_dspark_new_ctx_inputs(ggml_context * ctx0, const llama_hparams & hp, int64_t n, int64_t slots) {
    dsv4_dspark_ctx_in in;
    in.pos      = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n);
    in.ring_idx = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, std::min<int64_t>(n, slots > 0 ? slots : (int64_t) hp.dsv4_window));
    ggml_set_input(in.pos);
    ggml_set_input(in.ring_idx);
    return in;
}

void dsv4_dspark_set_ctx_inputs(const dsv4_dspark_ctx_in & in, int64_t win, int64_t pos0, int64_t n) {
    GGML_ASSERT(pos0 >= 0 && n > 0);
    std::vector<int32_t> pos(n);
    for (int64_t j = 0; j < n; ++j) {
        pos[j] = (int32_t) (pos0 + j);
    }
    std::vector<int64_t> idx;
    const int64_t nw = std::min(n, win);
    for (int64_t j = 0; j < nw; ++j) {
        idx.push_back((pos0 + n - nw + j) % win);
    }
    GGML_ASSERT(ggml_nbytes(in.pos) == pos.size() * 4 && ggml_nbytes(in.ring_idx) == idx.size() * 8);
    ggml_backend_tensor_set(in.pos, pos.data(), 0, pos.size() * 4);
    ggml_backend_tensor_set(in.ring_idx, idx.data(), 0, idx.size() * 8);
}

void build_dsv4_dspark_ctx_update(const dsv4_graph_ctx & g, const dsv4_dspark_state & st, ggml_tensor * main_hidden, const dsv4_dspark_ctx_in & in) {
    ggml_context * ctx0 = g.ctx0;
    const auto & hp = g.model.hparams;
    const int n_stage = dsv4_dspark_n_stage(hp);
    const dsv4_layer_weights & s0 = g.model.layers[hp.n_layer()].dsv4;
    GGML_ASSERT(s0.dspark_main_proj && s0.dspark_main_norm && (int) st.ring.size() == n_stage);
    GGML_ASSERT(main_hidden->ne[0] == s0.dspark_main_proj->ne[0] && main_hidden->ne[1] == in.pos->ne[0]);
    const int64_t n = main_hidden->ne[1], win = st.win, nw = std::min(n, win);
    // DSparkBlock.forward_embed: main_x = main_norm(main_proj(main_hidden)), shared by every stage
    ggml_tensor * main_x = build_dsv4_norm(g, ggml_mul_mat(ctx0, s0.dspark_main_proj, main_hidden), s0.dspark_main_norm);
    for (int k = 0; k < n_stage; ++k) {
        const dsv4_layer_weights & w = g.model.layers[hp.n_layer() + k].dsv4;
        ggml_tensor * kv  = dspark_kv_rows(g, w, main_x, in.pos);                                               // the stage's OWN wkv on the shared main_x
        ggml_tensor * src = ggml_cont(ctx0, ggml_view_2d(ctx0, kv, kv->ne[0], nw, kv->nb[1], (n - nw) * kv->nb[1]));
        ggml_build_forward_expand(g.gf, ggml_set_rows(ctx0, st.ring[k], src, in.ring_idx));
    }
}

dsv4_dspark_draft_in dsv4_dspark_new_draft_inputs(ggml_context * ctx0, const llama_hparams & hp, int64_t slots) {
    dsv4_dspark_n_stage(hp);
    const int64_t B = hp.dsv4_dspark_block_size, W = slots > 0 ? slots : (int64_t) hp.dsv4_window;
    dsv4_dspark_draft_in in;
    in.ids     = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, B);
    in.pos     = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, B);
    in.neg_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, B);
    in.mask    = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, W + B, B);
    for (ggml_tensor * t : { in.ids, in.pos, in.neg_pos, in.mask }) {
        ggml_set_input(t);
    }
    return in;
}

void dsv4_dspark_set_draft_inputs(const dsv4_dspark_draft_in & in, const llama_hparams & hp, int64_t q, int32_t anchor, const dsv4_dspark_opts & o,
                                  int64_t slots, int64_t known_lo) {
    GGML_ASSERT(q >= 0);
    const int64_t B = hp.dsv4_dspark_block_size, Wn = hp.dsv4_window, W = slots > 0 ? slots : Wn;
    GGML_ASSERT(W >= Wn && (int64_t) in.mask->ne[0] == W + B);
    std::vector<int32_t> ids(B, o.noise_token >= 0 ? (int32_t) o.noise_token : (int32_t) hp.dsv4_dspark_noise_token), pos(B), neg(B);
    ids[0] = anchor;
    for (int64_t j = 0; j < B; ++j) {
        pos[j] = (int32_t) (q + 1 + j);     // block row j sits at position q + 1 + j (model.py:769 freqs_cis[start_pos + seqlen : + block_size])
        neg[j] = -pos[j];
    }
    // get_dspark_topk_idxs: the last min(window, q + 1) context positions (their ring slots: position % slots) and every block row (model.py:744-748).
    // known_lo > 0: the rows below that position were never seen (the server only exports the hidden rows of output tokens), they stay masked.
    const int64_t lo = std::max<int64_t>({ 0, q + 1 - Wn, known_lo });
    std::vector<float> mask((size_t) (W + B) * B, -INFINITY);
    for (int64_t j = 0; j < B; ++j) {
        float * row = mask.data() + (size_t) j * (W + B);
        for (int64_t p = lo; p <= q; ++p) {
            row[p % W] = 0.0f;
        }
        for (int64_t b = 0; b < B; ++b) {
            if (!o.causal_block || b <= j) {
                row[W + b] = 0.0f;
            }
        }
    }
    ggml_backend_tensor_set(in.ids, ids.data(), 0, ids.size() * 4);
    ggml_backend_tensor_set(in.pos, pos.data(), 0, pos.size() * 4);
    ggml_backend_tensor_set(in.neg_pos, neg.data(), 0, neg.size() * 4);
    ggml_backend_tensor_set(in.mask, mask.data(), 0, mask.size() * 4);
}

dsv4_dspark_draft_out build_dsv4_dspark_draft(const dsv4_graph_ctx & g_in, const dsv4_dspark_state & st, const dsv4_dspark_draft_in & in, const dsv4_dspark_opts & o) {
    dsv4_graph_ctx g = g_in;
    g.act_sim = dsv4_act_sim_mode(g_in);
    g.fuse    = g_in.fuse >= 0 ? g_in.fuse : dsv4_fuse_from_env();
    ggml_context * ctx0 = g.ctx0;
    const auto & m  = g.model;
    const auto & hp = m.hparams;
    const int n_stage = dsv4_dspark_n_stage(hp);
    const int64_t B = hp.dsv4_dspark_block_size, n_embd = hp.n_embd, hc = hp.hc_mult;
    GGML_ASSERT(m.tok_embd && m.output && (int) st.ring.size() == n_stage && in.ids->ne[0] == B);
    const dsv4_layer_weights & wl = m.layers[hp.n_layer() + n_stage - 1].dsv4;
    GGML_ASSERT(wl.dspark_norm && wl.dspark_markov_w1 && wl.dspark_markov_w2 && wl.dspark_confidence_proj);
    if (!hp.dsv4_v41) {
        GGML_ASSERT(wl.dspark_hc_head_fn && wl.dspark_hc_head_base && wl.dspark_hc_head_scale);
    }

    // forward_embed: embed(draft ids), repeated over the hc streams
    ggml_tensor * emb = ggml_get_rows(ctx0, m.tok_embd, in.ids);                                        // [n_embd, B]
    ggml_tensor * X = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, emb, n_embd, 1, B), n_embd, hc, B, 1);
    dsv4_dspark_draft_out out;
    ggml_tensor * pre_mix = nullptr; // V4.1 pipelined mHC (nullptr = identity [1, 0, ..., 0])
    for (int k = 0; k < n_stage; ++k) {
        const int il = (int) hp.n_layer() + k;
        const dsv4_layer_weights & w = m.layers[il].dsv4;
        dsv4_hc h = build_dsv4_hc_pre(g, il, X, { w.hc_attn_fn, w.hc_attn_base, w.hc_attn_scale });
        ggml_tensor * attn_in = hp.dsv4_v41 ? build_dsv4_hc_collapse(ctx0, X, pre_mix) : h.x;
        ggml_tensor * a = dspark_attn(g, il, build_dsv4_norm(g, attn_in, w.attn_norm), st.ring[k], in);
        X = build_dsv4_hc_post(g, a, X, h);
        ggml_tensor * attn_pre = h.pre;
        h = build_dsv4_hc_pre(g, il, X, { w.hc_ffn_fn, w.hc_ffn_base, w.hc_ffn_scale });
        ggml_tensor * ffn_in = hp.dsv4_v41 ? build_dsv4_hc_collapse(ctx0, X, attn_pre) : h.x;
        ggml_tensor * f = build_dsv4_moe(g, il, build_dsv4_norm(g, ffn_in, w.ffn_norm), nullptr);        // stages are never hash layers
        X = build_dsv4_hc_post(g, f, X, h);
        pre_mix = h.pre;
        out.stage_out.push_back(X);
    }

    // forward_head: V4.0 hc_head or V4.1 final hc_pre(X, pre_mix), then the LAST stage's norm and main head
    ggml_tensor * hid    = hp.dsv4_v41
        ? build_dsv4_hc_collapse(ctx0, X, pre_mix)
        : build_dsv4_hc_head(g, X, { wl.dspark_hc_head_fn, wl.dspark_hc_head_base, wl.dspark_hc_head_scale });   // [n_embd, B]
    ggml_tensor * normed = build_dsv4_norm(g, hid, wl.dspark_norm);
    ggml_tensor * logits = ggml_mul_mat(ctx0, m.output, normed);                                        // [n_vocab, B]
    const int64_t V = logits->ne[0];

    // the greedy Markov chain (temperature 0): bias_i = markov_w2(markov_w1[prev]), logits_i += bias_i, draft_{i+1} = argmax(logits_i), prev = draft_{i+1}
    ggml_tensor * prev = ggml_view_1d(ctx0, in.ids, 1, 0);                                              // the anchor
    ggml_tensor * biased = nullptr, * embeds = nullptr;
    for (int64_t i = 0; i < B; ++i) {
        ggml_tensor * e   = ggml_get_rows(ctx0, wl.dspark_markov_w1, prev);                              // [rank, 1]
        ggml_tensor * col = ggml_view_2d(ctx0, logits, V, 1, logits->nb[1], i * logits->nb[1]);
        ggml_tensor * li  = o.no_markov ? ggml_cont(ctx0, col) : ggml_add(ctx0, col, ggml_mul_mat(ctx0, wl.dspark_markov_w2, e));   // [V, 1]
        prev   = ggml_argmax(ctx0, li);                                                                  // I32 [1]
        biased = biased ? ggml_concat(ctx0, biased, li, 1) : li;
        embeds = embeds ? ggml_concat(ctx0, embeds, e, 1) : e;
        out.ids.push_back(prev);
    }
    // confidence: proj([hidden ; markov_embed]) (the hc_head output BEFORE the norm, model.py:875)
    ggml_tensor * conf_in = ggml_concat(ctx0, o.conf_normed ? normed : hid, embeds, 0);                  // [n_embd + rank, B]
    out.conf   = ggml_mul_mat(ctx0, wl.dspark_confidence_proj, conf_in);                                 // [1, B]
    out.logits = biased;
    out.hidden = hid;
    return out;
}
