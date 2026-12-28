// DeepSeek V4 Flash block builders: mHC residual (hc_pre / hc_post / hc_head) and norms.
// Reference: HF inference/model.py Block.hc_pre / hc_post / hc_head and kernel.py hc_split_sinkhorn.
#include "models.h"

#include "llama-hparams.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "llama-memory-dsv4.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-graph.h"
#include "llama-tp-ops.h"
#include "llama-tp-shard.h"
#include "llama-ep.h"

#include "ggml.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

// ggml's [hc, hc, T] transpose of the two matrix dims, contiguous
static ggml_tensor * dsv4_mat_t(ggml_context * ctx0, ggml_tensor * m) {
    return ggml_cont(ctx0, ggml_permute(ctx0, m, 1, 0, 2, 3));
}

// y = W x of one dense projection: the graph context's build_lora_mm when an adapter is attached (inference and training alike), else a plain mul_mat.
// The routed experts go through lora_mm_id (MUL_MAT_ID); the grouped wo_a is not a projection of this kind and stays plain: see llama_dsv4_lora_target_supported.
static ggml_tensor * dsv4_mm(const dsv4_graph_ctx & g, ggml_tensor * w, ggml_tensor * x) {
    return g.lora_mm ? g.lora_mm(w, x) : ggml_mul_mat(g.ctx0, w, x);
}

// TENSOR-PARALLEL TRAINING (see "training" in src/llama-tp-ops.h): a REPLICATED activation that is about to feed SHARDED compute goes through tp_enter, whose backward
// all-reduces the gradient (each rank's gradient only holds the part that flows through its slice). Exactly one tp_enter per replicated tensor that feeds sharded
// compute, and none in front of its replicated consumers (the router, the indexer, the residual). One call site per (layer, kind); kind 0..4, layer n_layer = the head.
static ggml_tensor * dsv4_tp_enter(const dsv4_graph_ctx & g, ggml_tensor * x, int il, int kind) {
    if (!g.training || !g.tp || !x) {
        return x;
    }
    const int site = il * 8 + kind;
    GGML_ASSERT(kind >= 0 && kind < 8 && site < TP_MAX_LAYERS);
    return tp_enter(g.ctx0, x, g.tp, site);
}

// the compressor projections: the main compressor's feed the attention keys (hooked); the indexer's only feed a discrete top-k selection, no gradient reaches them (plain)
static ggml_tensor * dsv4_proj(const dsv4_graph_ctx & g, ggml_tensor * w, ggml_tensor * x, bool indexer_branch) {
    return indexer_branch ? ggml_mul_mat(g.ctx0, w, x) : dsv4_mm(g, w, x);
}

// m / (sum over ne0 + eps)
static ggml_tensor * dsv4_norm_ne0(ggml_context * ctx0, ggml_tensor * m, float eps) {
    return ggml_div(ctx0, m, ggml_scale_bias(ctx0, ggml_sum_rows(ctx0, m), 1.0f, eps));
}

ggml_tensor * build_dsv4_norm(const dsv4_graph_ctx & g, ggml_tensor * x, ggml_tensor * weight) {
    return ggml_mul(g.ctx0, ggml_rms_norm(g.ctx0, x, g.model.hparams.f_norm_rms_eps), weight);
}

// V4 and GLM-5.3 share the Sinkhorn: softmax over j + eps, then a column step, then iters-1 (row, column) rounds, every division by
// (sum + eps); the LAST op is a column step. The only difference between the plain and the fused form is the node count.
static dsv4_hc build_dsv4_hc_pre_plain(const dsv4_graph_ctx & g, ggml_tensor * X, const dsv4_hc_weights & w) {
    ggml_context * ctx0 = g.ctx0;
    const auto & hp = g.model.hparams;
    const int64_t hc       = hp.hc_mult;
    const int64_t n_embd   = X->ne[0];
    const int64_t n_tokens = X->ne[2];

    ggml_tensor * flat = ggml_reshape_2d(ctx0, X, hc * n_embd, n_tokens);
    // mixes = linear(x, fn) * rsqrt(mean(x^2) + norm_eps) == linear(rms_norm(x), fn)
    ggml_tensor * z = ggml_mul_mat(ctx0, w.fn, ggml_rms_norm(ctx0, flat, hp.f_norm_rms_eps)); // [(2+hc)*hc, n_tokens]

    auto zs = [&](int64_t off, int64_t n) { return ggml_view_2d(ctx0, z, n, n_tokens, z->nb[1], off * sizeof(float)); };
    auto bs = [&](int64_t off, int64_t n) { return ggml_view_1d(ctx0, w.base, n, off * ggml_element_size(w.base)); };
    auto ss = [&](int64_t i) { return ggml_view_1d(ctx0, w.scale, 1, i * ggml_element_size(w.scale)); };

    ggml_tensor * pre  = ggml_scale_bias(ctx0, ggml_sigmoid(ctx0, ggml_add(ctx0, ggml_mul(ctx0, zs(0, hc), ss(0)), bs(0, hc))), 1.0f, hp.hc_eps);
    ggml_tensor * post = ggml_scale(ctx0, ggml_sigmoid(ctx0, ggml_add(ctx0, ggml_mul(ctx0, zs(hc, hc), ss(1)), bs(hc, hc))), 2.0f);

    // comb logits [hc (j), hc (i), n_tokens]: the reference's view(hc, hc) puts column j fastest
    ggml_tensor * zc = ggml_reshape_3d(ctx0, ggml_cont(ctx0, zs(2 * hc, hc * hc)), hc, hc, n_tokens);
    ggml_tensor * bc = ggml_reshape_2d(ctx0, ggml_cont(ctx0, bs(2 * hc, hc * hc)), hc, hc);
    ggml_tensor * C  = ggml_add(ctx0, ggml_mul(ctx0, zc, ss(2)), bc);
    C = ggml_scale_bias(ctx0, ggml_soft_max(ctx0, C), 1.0f, hp.hc_eps); // softmax over j (ne0)

    // sum over i (dim -2) = ne0 of the transposed matrix; the matrix alternates layout, an even number of transposes in total
    C = dsv4_mat_t(ctx0, C);
    C = dsv4_norm_ne0(ctx0, C, hp.hc_eps);          // column normalisation
    for (uint32_t it = 1; it < hp.hc_sinkhorn_iters; ++it) {
        C = dsv4_mat_t(ctx0, C);
        C = dsv4_norm_ne0(ctx0, C, hp.hc_eps);      // row normalisation
        C = dsv4_mat_t(ctx0, C);
        C = dsv4_norm_ne0(ctx0, C, hp.hc_eps);      // column normalisation
    }
    C = dsv4_mat_t(ctx0, C);

    // x[h, t] = sum_n pre[n, t] * X[h, n, t]
    ggml_tensor * Xs = ggml_cont(ctx0, ggml_permute(ctx0, X, 1, 0, 2, 3));                       // [hc, n_embd, n_tokens]
    ggml_tensor * u  = ggml_mul_mat(ctx0, Xs, ggml_reshape_3d(ctx0, pre, hc, 1, n_tokens));      // [n_embd, 1, n_tokens]
    dsv4_hc r;
    r.x    = ggml_reshape_2d(ctx0, u, n_embd, n_tokens);
    r.pre  = pre;
    r.post = post;
    r.comb = C;
    return r;
}

// z = fn @ X_flat stays a regular mul_mat; the RMS scale, sigmoid / softmax / Sinkhorn and the collapse are ONE GGML_OP_MHC_PRE node.
static dsv4_hc build_dsv4_hc_pre_fused(const dsv4_graph_ctx & g, ggml_tensor * X, const dsv4_hc_weights & w) {
    ggml_context * ctx0 = g.ctx0;
    const auto & hp = g.model.hparams;
    const int64_t hc       = hp.hc_mult;
    const int64_t n_embd   = X->ne[0];
    const int64_t n_tokens = X->ne[2];
    const int64_t M        = (2 + hc) * hc;

    ggml_tensor * z = ggml_mul_mat(ctx0, w.fn, ggml_reshape_2d(ctx0, X, hc * n_embd, n_tokens)); // unnormalised
    ggml_tensor * p = ggml_mhc_pre(ctx0, X, z, w.base, w.scale, hp.f_norm_rms_eps, hp.hc_eps, (int) hp.hc_sinkhorn_iters);

    const size_t fs  = sizeof(float);
    const size_t off = (size_t) n_embd * n_tokens * fs;
    dsv4_hc r;
    r.x      = ggml_view_2d(ctx0, p, n_embd, n_tokens, n_embd * fs, 0);
    r.pre    = ggml_cont(ctx0, ggml_view_2d(ctx0, p, hc, n_tokens, M * fs, off));
    r.post   = ggml_cont(ctx0, ggml_view_2d(ctx0, p, hc, n_tokens, M * fs, off + hc * fs));
    r.comb   = ggml_cont(ctx0, ggml_view_3d(ctx0, p, hc, hc, n_tokens, hc * fs, M * fs, off + 2 * hc * fs));
    r.packed = p;
    return r;
}

dsv4_hc build_dsv4_hc_pre(const dsv4_graph_ctx & g, int il, ggml_tensor * X, const dsv4_hc_weights & w) {
    const auto & hp = g.model.hparams;
    const int64_t hc = hp.hc_mult;
    GGML_ASSERT(il >= 0);
    GGML_ASSERT(X->ne[1] == hc && ggml_is_contiguous(X));
    GGML_ASSERT(w.fn && w.base && w.scale);
    GGML_ASSERT(w.fn->ne[0] == hc * X->ne[0] && w.fn->ne[1] == (2 + hc) * hc);
    GGML_ASSERT(hp.hc_sinkhorn_iters >= 1);
    return g.fused_mhc ? build_dsv4_hc_pre_fused(g, X, w) : build_dsv4_hc_pre_plain(g, X, w);
}

ggml_tensor * build_dsv4_hc_post(const dsv4_graph_ctx & g, ggml_tensor * sub_out, ggml_tensor * X, const dsv4_hc & h) {
    ggml_context * ctx0 = g.ctx0;
    const int64_t hc       = X->ne[1];
    const int64_t n_embd   = X->ne[0];
    const int64_t n_tokens = X->ne[2];
    GGML_ASSERT(sub_out->ne[0] == n_embd && sub_out->ne[1] == n_tokens);
    if (h.packed) {
        GGML_ASSERT(ggml_is_contiguous(X));
        // the fused op reads post / comb out of h.packed: h.post and h.comb (what the plain path would use) must be the views build_dsv4_hc_pre_fused
        // cut from it, otherwise a caller that edited one of them would be silently ignored here
        GGML_ASSERT(h.post && h.comb && h.post->src[0] && h.comb->src[0]);
        GGML_ASSERT(h.post->src[0]->view_src == h.packed && h.comb->src[0]->view_src == h.packed);
        GGML_ASSERT(h.post->ne[0] == hc && h.post->ne[1] == n_tokens && h.comb->ne[0] == hc && h.comb->ne[1] == hc && h.comb->ne[2] == n_tokens);
        return ggml_mhc_post(ctx0, X, sub_out, h.packed);
    }
    GGML_ASSERT(h.comb->ne[0] == hc && h.comb->ne[1] == hc);
    // sum_i comb[i, j] X[:, i]: contract over i, which must be ne0 of both operands
    ggml_tensor * Xs  = ggml_cont(ctx0, ggml_permute(ctx0, X, 1, 0, 2, 3));                // [i, n_embd, n_tokens]
    ggml_tensor * mix = ggml_mul_mat(ctx0, Xs, dsv4_mat_t(ctx0, h.comb));                  // [n_embd, j, n_tokens]
    ggml_tensor * out = ggml_mul(ctx0, ggml_repeat(ctx0, ggml_reshape_3d(ctx0, sub_out, n_embd, 1, n_tokens), X),
                                 ggml_reshape_3d(ctx0, h.post, 1, hc, n_tokens));
    return ggml_add(ctx0, out, mix);
}

ggml_tensor * build_dsv4_hc_head(const dsv4_graph_ctx & g, ggml_tensor * X, const dsv4_hc_weights & w) {
    ggml_context * ctx0 = g.ctx0;
    const auto & hp = g.model.hparams;
    const int64_t hc       = hp.hc_mult;
    const int64_t n_embd   = X->ne[0];
    const int64_t n_tokens = X->ne[2];
    GGML_ASSERT(X->ne[1] == hc && ggml_is_contiguous(X));
    GGML_ASSERT(w.fn->ne[0] == hc * n_embd && w.fn->ne[1] == hc);

    ggml_tensor * flat = ggml_reshape_2d(ctx0, X, hc * n_embd, n_tokens);
    ggml_tensor * m    = ggml_mul_mat(ctx0, w.fn, ggml_rms_norm(ctx0, flat, hp.f_norm_rms_eps));  // [hc, n_tokens]
    ggml_tensor * pre  = ggml_scale_bias(ctx0, ggml_sigmoid(ctx0, ggml_add(ctx0, ggml_mul(ctx0, m, w.scale), w.base)), 1.0f, hp.hc_eps);

    ggml_tensor * Xs = ggml_cont(ctx0, ggml_permute(ctx0, X, 1, 0, 2, 3));                        // [hc, n_embd, n_tokens]
    ggml_tensor * u  = ggml_mul_mat(ctx0, Xs, ggml_reshape_3d(ctx0, pre, hc, 1, n_tokens));       // [n_embd, 1, n_tokens]
    return ggml_reshape_2d(ctx0, u, n_embd, n_tokens);
}

ggml_tensor * build_dsv4_hc_collapse(ggml_context * ctx0, ggml_tensor * X, ggml_tensor * pre_mix) {
    const int64_t n_embd   = X->ne[0];
    const int64_t hc       = X->ne[1];
    const int64_t n_tokens = X->ne[2];
    GGML_ASSERT(ggml_is_contiguous(X));
    if (!pre_mix) {
        // initial one-hot [1, 0, ..., 0]: slice stream 0 directly
        return ggml_cont(ctx0, ggml_view_2d(ctx0, X, n_embd, n_tokens, X->nb[2], 0));
    }
    GGML_ASSERT(pre_mix->ne[0] == hc && pre_mix->ne[1] == n_tokens);
    ggml_tensor * Xs = ggml_cont(ctx0, ggml_permute(ctx0, X, 1, 0, 2, 3));                        // [hc, n_embd, n_tokens]
    ggml_tensor * u  = ggml_mul_mat(ctx0, Xs, ggml_reshape_3d(ctx0, pre_mix, hc, 1, n_tokens));   // [n_embd, 1, n_tokens]
    return ggml_reshape_2d(ctx0, u, n_embd, n_tokens);
}

ggml_tensor * build_dsv4_engram(const dsv4_graph_ctx & g, int il, ggml_tensor * X, ggml_tensor * hash_ids, ggml_tensor * tp_mask) {
    ggml_context * ctx0 = g.ctx0;
    const auto & hp = g.model.hparams;
    const dsv4_layer_weights & w = g.model.layers[il].dsv4;
    GGML_ASSERT(w.engram_embed && w.engram_wkv && w.engram_q_weight && w.engram_k_weight && hash_ids);
    const int64_t n_embd   = X->ne[0];
    const int64_t hc       = X->ne[1];
    const int64_t T        = X->ne[2];
    const int64_t eng_hd   = hp.dsv4_engram_head_dim;
    const int64_t n_cols   = (int64_t) hp.dsv4_engram_n_hash_cols();
    GGML_ASSERT(hc == hp.hc_mult && w.engram_embed->ne[0] == eng_hd && hash_ids->ne[0] == n_cols * T);
    GGML_ASSERT(w.engram_wkv->ne[0] == n_cols * eng_hd && w.engram_wkv->ne[1] == (hc + 1) * n_embd);

    ggml_tensor * emb = ggml_get_rows(ctx0, w.engram_embed, hash_ids);                             // [eng_hd, n_cols * T]
    if (tp_mask) {
        GGML_ASSERT(tp_mask->ne[0] == 1 && tp_mask->ne[1] == n_cols * T);
        emb = ggml_mul(ctx0, emb, tp_mask);
    }
    emb = ggml_reshape_2d(ctx0, emb, n_cols * eng_hd, T);                                          // [n_cols * eng_hd, T]
    if (g.tp) {
        emb = tp_allreduce(ctx0, emb, g.tp, il, TP_SITE_ENGRAM);
    }

    ggml_tensor * kv = dsv4_mm(g, w.engram_wkv, emb);                                              // [(hc + 1) * n_embd, T]
    const size_t fs  = sizeof(float);
    ggml_tensor * key = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_view_2d(ctx0, kv, hc * n_embd, T, kv->nb[1], 0)), n_embd, hc, T);
    ggml_tensor * val = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_view_2d(ctx0, kv, n_embd, T, kv->nb[1], (size_t) (hc * n_embd) * fs)), n_embd, 1, T);

    // normalized dot product per (token, hc copy) over dim:
    // dot = (h * q_weight * k_weight * key).sum(-1) * rstd(h) * rstd(key) * dim^-0.5
    ggml_tensor * qk_w  = ggml_mul(ctx0, w.engram_q_weight, w.engram_k_weight);                    // [n_embd, hc]
    ggml_tensor * h_n   = ggml_rms_norm(ctx0, X,   hp.f_norm_rms_eps);                             // [n_embd, hc, T]
    ggml_tensor * k_n   = ggml_rms_norm(ctx0, key, hp.f_norm_rms_eps);                             // [n_embd, hc, T]
    ggml_tensor * prod  = ggml_mul(ctx0, ggml_mul(ctx0, h_n, k_n), qk_w);                          // [n_embd, hc, T]
    ggml_tensor * dot   = ggml_scale(ctx0, ggml_sum_rows(ctx0, prod), 1.0f / std::sqrt((float) n_embd)); // [1, hc, T]
    ggml_tensor * mag   = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, dot), 1e-6f, FLT_MAX));
    ggml_tensor * gate  = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, dot), mag));            // [1, hc, T]
    ggml_tensor * gated = ggml_mul(ctx0, ggml_repeat_4d(ctx0, val, n_embd, hc, T, 1), gate);       // [n_embd, hc, T]
    return ggml_add(ctx0, X, gated);
}

dsv4_attn_host_inputs dsv4_attn_make_inputs(int64_t win, int64_t pos0, int64_t n, int64_t cap) {
    if (cap == 0) {
        cap = win;
    }
    GGML_ASSERT(win > 0 && cap >= win && pos0 >= 0 && n > 0);
    dsv4_attn_host_inputs r;
    const int64_t S = cap + n;
    r.pos.resize(n);
    r.neg_pos.resize(n);
    r.mask.assign((size_t) S * n, -INFINITY);
    for (int64_t t = 0; t < n; ++t) {
        const int64_t q = pos0 + t;
        r.pos[t]     = (int32_t) q;
        r.neg_pos[t] = (int32_t) -q;
        float * row = r.mask.data() + (size_t) t * S;
        for (int64_t s = 0; s < cap; ++s) {
            // newest position p < pos0 with p % cap == s; absent while the ring is still filling
            const int64_t p = pos0 - 1 - (((pos0 - 1 - s) % cap) + cap) % cap;
            if (pos0 > 0 && p >= 0 && p > q - win) {
                row[s] = 0.0f;
            }
        }
        for (int64_t j = 0; j <= t; ++j) {
            if (t - j < win) {
                row[cap + j] = 0.0f;
            }
        }
    }
    const int64_t nw = std::min(n, cap);
    for (int64_t j = 0; j < nw; ++j) {
        r.ring_idx.push_back((pos0 + n - nw + j) % cap);
    }
    return r;
}

// RoPE of one layer type. Ratio-0 layers: rope_theta, no YaRN. Compressed layers: compress_rope_theta + YaRN (model.py:482-485, 205-235), used for
// q, the window kv, the compressed entries and the inverse RoPE of the output alike. ggml's YaRN scales cos / sin by
// attn_factor * (1 + 0.1 ln(1 / freq_scale)); the reference's polar() has magnitude 1, so attn_factor cancels that factor.
struct dsv4_rope {
    float theta = 10000.0f, freq_scale = 1.0f, ext = 0.0f, attn = 1.0f, beta_fast = 32.0f, beta_slow = 1.0f;
    int   n_ctx_orig = 0;
};

static dsv4_rope dsv4_rope_for(const llama_hparams & hp, uint32_t ratio) {
    dsv4_rope r;
    if (ratio == 0) {
        r.theta = hp.rope_freq_base_train;
        return r;
    }
    r.theta = hp.dsv4_compress_rope_theta;
    if (hp.rope_freq_scale_train != 1.0f) {
        r.freq_scale = hp.rope_freq_scale_train;
        r.ext        = 1.0f;
        r.attn       = 1.0f / (1.0f + 0.1f * std::log(1.0f / r.freq_scale));
        r.beta_fast  = hp.yarn_beta_fast;
        r.beta_slow  = hp.yarn_beta_slow;
        r.n_ctx_orig = (int) hp.n_ctx_orig_yarn;
    }
    return r;
}

int dsv4_act_sim_parse(const char * value) {
    const std::string v = value ? value : "";
    if (v.empty() || v == "fp8+fp4") return DSV4_ACT_SIM_FP8 | DSV4_ACT_SIM_FP4;
    if (v == "none") return 0;
    if (v == "fp8")  return DSV4_ACT_SIM_FP8;
    if (v == "fp4")  return DSV4_ACT_SIM_FP4;
    throw std::runtime_error("LLAMA_DSV4_ACT_SIM=" + v + ": expected none, fp8, fp4 or fp8+fp4");
}

int dsv4_test_skip_ar_parse(const char * skip, const char * test_only) {
    const std::string v = skip ? skip : "";
    if (v.empty() || v == "0") return 0;
    if (v != "1" && v != "2") {
        throw std::runtime_error("LLAMA_DSV4_TEST_SKIP_AR=" + v + ": expected 0, 1 or 2");
    }
    if (!test_only || !*test_only) {
        throw std::runtime_error("LLAMA_DSV4_TEST_SKIP_AR=" + v + " is a test-only mutation hook: it is refused unless LLAMA_DSV4_TEST_ONLY is set");
    }
    return v == "1" ? 1 : 2;
}

int dsv4_test_skip_ar_resolved() {
    return dsv4_test_skip_ar_parse(getenv("LLAMA_DSV4_TEST_SKIP_AR"), getenv("LLAMA_DSV4_TEST_ONLY"));
}

const char * dsv4_act_sim_name(int mode) {
    switch (mode & (DSV4_ACT_SIM_FP8 | DSV4_ACT_SIM_FP4)) {
        case 0:  return "none";
        case DSV4_ACT_SIM_FP8: return "fp8";
        case DSV4_ACT_SIM_FP4: return "fp4";
        default: return "fp8+fp4";
    }
}

int dsv4_act_sim_mode(const dsv4_graph_ctx & g) {
    return g.act_sim >= 0 ? g.act_sim : dsv4_act_sim_parse(getenv("LLAMA_DSV4_ACT_SIM"));
}

// act_quant(x[..., :-rd], 64, ue8m0, ..., inplace) of model.py: the model's block is 64 (the nope width 448 = 7 x 64); a tiny test model whose width is not a multiple
// of 64 uses the gcd (the same rule as ref_layers.act_quant_sim)
int dsv4_fp8_block(int64_t nope_width) {
    return (int) std::gcd<int64_t, int64_t>(nope_width, 64);
}

static int dsv4_fuse_mode(const dsv4_graph_ctx & g);

// last rd dims of x [hd, n_head, n_tokens] rotated (adjacent pairs, GGML_ROPE_TYPE_NORMAL == the reference's complex pairs), the rest kept.
// fp8_sim: the fp8 e4m3 simulation of the nope dims (model.py:512 / 378: after the RoPE, rope dims stay untouched), applied to the strided nope view directly
// (it takes the place of the contiguous copy the concat needed anyway).
static ggml_tensor * dsv4_rope_tail(ggml_context * ctx0, ggml_tensor * x, ggml_tensor * pos, int rd, const dsv4_rope & r, bool fp8_sim = false, bool strided = false) {
    const int64_t hd = x->ne[0];
    const size_t  es = ggml_element_size(x);
    ggml_tensor * nope = ggml_view_3d(ctx0, x, hd - rd, x->ne[1], x->ne[2], x->nb[1], x->nb[2], 0);
    ggml_tensor * tail = ggml_view_3d(ctx0, x, rd,      x->ne[1], x->ne[2], x->nb[1], x->nb[2], (hd - rd) * es);
    // strided: ROPE and CONCAT read the strided rows of the views directly (both backends take rows with a stride), so the two contiguous copies disappear
    tail = ggml_rope_ext(ctx0, strided ? tail : ggml_cont(ctx0, tail), pos, nullptr, rd, GGML_ROPE_TYPE_NORMAL, r.n_ctx_orig, r.theta, r.freq_scale, r.ext, r.attn, r.beta_fast, r.beta_slow);
    nope = fp8_sim ? ggml_dsv4_actq(ctx0, nope, GGML_DSV4_ACTQ_FP8_E4M3, dsv4_fp8_block(hd - rd), true) : (strided ? nope : ggml_cont(ctx0, nope));
    return ggml_concat(ctx0, nope, tail, 0);
}

// The rotation the graph applies for one layer class, on a bare [rd, n_head, n_tokens] tensor (tests/test-deepseek4-yarn.cpp compares it with the reference table): the same
// dsv4_rope_for parameters and the same ggml_rope_ext call as dsv4_rope_tail, without the nope split.
ggml_tensor * dsv4_rope_probe(ggml_context * ctx0, ggml_tensor * x, ggml_tensor * pos, const llama_hparams & hp, uint32_t ratio) {
    const dsv4_rope r = dsv4_rope_for(hp, ratio);
    return ggml_rope_ext(ctx0, x, pos, nullptr, (int) hp.n_rot(), GGML_ROPE_TYPE_NORMAL, r.n_ctx_orig, r.theta, r.freq_scale, r.ext, r.attn, r.beta_fast, r.beta_slow);
}

// ---- Compressor / Indexer / sparse attention (compressed layers) ---------------------------------------------------------------------

// ---- graph-shape contract (see models.h) ----
static bool g_dsv4_vis_padding = true;
void dsv4_set_vis_padding(bool on) { g_dsv4_vis_padding = on; }
bool dsv4_vis_padding() { return g_dsv4_vis_padding; }

static int64_t dsv4_next_pow2(int64_t v) {
    int64_t p = 1;
    while (p < v) {
        p <<= 1;
    }
    return p;
}

static inline int dsv4_ratio_slot(int64_t ratio) {
    return (ratio == 4 || ratio == 1) ? 0 : 1;
}

int64_t dsv4_vis_min_bucket(uint32_t ratio, int64_t n_topk) {
    return (ratio == 4 || ratio == 1 || ratio == 2) ? dsv4_next_pow2(std::max<int64_t>(n_topk, 1)) : DSV4_VIS_MIN_BUCKET;
}

int64_t dsv4_vis_pad(int64_t n_vis, int64_t n_comp_max, int64_t min_bucket) {
    GGML_ASSERT(n_vis >= 0 && n_comp_max > 0 && min_bucket > 0 && n_vis <= n_comp_max);
    // bucket 0: nothing complete yet, the graph has no compressed branch at all (also exactly the legacy graph, bit for bit)
    if (!g_dsv4_vis_padding || n_vis == 0) {
        return n_vis;
    }
    return std::min(n_comp_max, std::max(min_bucket, dsv4_next_pow2(n_vis)));
}

dsv4_graph_key dsv4_graph_key_of(int64_t pos0, int64_t n, int64_t comp_max4, int64_t comp_max128, int64_t n_topk) {
    GGML_ASSERT(pos0 >= 0 && n > 0);
    dsv4_graph_key k;
    k.n = n;
    if (comp_max4 > 0) {
        k.pad[0] = dsv4_vis_pad((pos0 + n) / 4, comp_max4, dsv4_vis_min_bucket(4, n_topk));
    }
    if (comp_max128 > 0) {
        k.pad[1] = dsv4_vis_pad((pos0 + n) / 128, comp_max128, dsv4_vis_min_bucket(128, n_topk));
    }
    return k;
}

static dsv4_graph_key dsv4_graph_key_of_v41(int64_t pos0, int64_t n, int64_t comp_max1, int64_t comp_max2, int64_t n_topk) {
    GGML_ASSERT(pos0 >= 0 && n > 0);
    dsv4_graph_key k;
    k.n = n;
    if (comp_max1 > 0) {
        k.pad[0] = dsv4_vis_pad(pos0 + n, comp_max1, dsv4_vis_min_bucket(1, n_topk));
    }
    if (comp_max2 > 0) {
        k.pad[1] = dsv4_vis_pad((pos0 + n) / 2, comp_max2, dsv4_vis_min_bucket(2, n_topk));
    }
    return k;
}

dsv4_comp_host_inputs dsv4_comp_make_inputs(int64_t ratio, int64_t n_comp_max, int64_t pos0, int64_t n, int64_t ring_cap, int64_t n_pad) {
    GGML_ASSERT((ratio == 1 || ratio == 2 || ratio == 4 || ratio == 128) && n_comp_max > 0 && pos0 >= 0 && n > 0);
    dsv4_comp_host_inputs r;
    r.n_vis = (pos0 + n) / ratio;
    GGML_ASSERT(r.n_vis <= n_comp_max && "context exceeds the compressed-entry capacity");
    GGML_ASSERT(n_pad == 0 || (n_pad >= r.n_vis && n_pad <= n_comp_max));
    r.n_pad = n_pad > 0 ? n_pad : r.n_vis;
    r.vis_len.resize((size_t) n);
    for (int64_t t = 0; t < n; ++t) {
        r.vis_len[(size_t) t] = (int32_t) ((pos0 + t + 1) / ratio);
    }
    if (ratio == 1) {
        r.rows = 1;
        r.ring_cap = 0;
        r.nb = n;
        r.comp_pos.resize((size_t) n);
        r.write_idx.resize((size_t) n);
        for (int64_t j = 0; j < n; ++j) {
            r.comp_pos[(size_t) j]  = (int32_t) (pos0 + j);
            r.write_idx[(size_t) j] = pos0 + j;
        }
        if (r.n_pad > 0) {
            r.vis_mask.assign((size_t) r.n_pad * n, -INFINITY);
            for (int64_t t = 0; t < n; ++t) {
                const int64_t vis = pos0 + t + 1;
                for (int64_t s2 = 0; s2 < vis; ++s2) {
                    r.vis_mask[(size_t) t * r.n_pad + s2] = 0.0f;
                }
            }
        }
        return r;
    }
    const int64_t rows = (ratio == 4 ? 2 : 1) * ratio;
    if (ring_cap == 0) {
        ring_cap = rows;
    }
    GGML_ASSERT(ring_cap >= rows);
    r.rows  = rows;
    r.ring_cap = ring_cap;
    r.nb    = (n + ratio - 1) / ratio;
    r.ape_idx.resize(n);
    for (int64_t t = 0; t < n; ++t) {
        r.ape_idx[t] = (int32_t) ((pos0 + t) % ratio);
    }
    r.gather_idx.assign((size_t) rows * r.nb, 0);
    r.pool_mask.assign((size_t) rows * r.nb, 0.0f);
    r.comp_pos.assign(r.nb, 0);
    r.write_idx.assign(r.nb, n_comp_max);   // the scratch column
    // block b ends at position e = b*ratio + ratio - 1; the first end at or after pos0, then every `ratio` tokens
    const int64_t e0 = pos0 + (ratio - 1 - pos0 % ratio);
    for (int64_t j = 0; j < r.nb; ++j) {
        const int64_t e = e0 + j * ratio;
        if (e > pos0 + n - 1) {
            continue;   // unused slot: finite gather of ring slot 0, written to the scratch column
        }
        const int64_t b = e / ratio;
        r.write_idx[j] = b;
        r.comp_pos[j]  = (int32_t) (b * ratio);
        for (int64_t k = 0; k < rows; ++k) {
            const int64_t p = e - rows + 1 + k;   // the position held by row k of this block's pooling window
            const size_t  o = (size_t) j * rows + k;
            if (p < 0) {
                r.pool_mask[o]  = -INFINITY;      // block 0 has no previous block (overlap_transform: zeros / -inf)
                r.gather_idx[o] = 0;
            } else if (p >= pos0) {
                r.gather_idx[o] = (int32_t) (ring_cap + (p - pos0));   // a token of this ubatch
            } else {
                r.gather_idx[o] = (int32_t) (p % ring_cap);            // carried in the ring
            }
        }
    }
    const int64_t nw = std::min(n, ring_cap);
    for (int64_t j = 0; j < nw; ++j) {
        r.ring_idx.push_back((pos0 + n - nw + j) % ring_cap);
    }
    if (r.n_pad > 0) {
        r.vis_mask.assign((size_t) r.n_pad * n, -INFINITY);   // columns >= n_vis (the bucket padding) stay -inf
        for (int64_t t = 0; t < n; ++t) {
            const int64_t vis = (pos0 + t + 1) / ratio;   // entries s < vis are complete at position pos0 + t
            for (int64_t s2 = 0; s2 < vis; ++s2) {
                r.vis_mask[(size_t) t * r.n_pad + s2] = 0.0f;
            }
        }
    }
    return r;
}

int dsv4_fuse_parse(const char * fused_env, const char * const * item_env) {
    int mask = DSV4_FUSE_ALL;
    if (fused_env && std::string(fused_env) == "0") {
        return 0;
    }
    for (int i = 0; i < DSV4_FUSE_COUNT; ++i) {
        if (item_env && item_env[i] && std::string(item_env[i]) == "0") {
            mask &= ~(1 << i);
        }
    }
    return mask;
}

int dsv4_fuse_from_env() {
    const char * items[DSV4_FUSE_COUNT];
    for (int i = 0; i < DSV4_FUSE_COUNT; ++i) {
        items[i] = getenv((std::string("LLAMA_DSV4_FUSE_") + DSV4_FUSE_NAMES[i]).c_str());
    }
    return dsv4_fuse_parse(getenv("LLAMA_DSV4_FUSED"), items);
}

static int dsv4_fuse_mode(const dsv4_graph_ctx & g) {
    return g.fuse >= 0 ? g.fuse : dsv4_fuse_from_env();
}

// x [d, M] (any leading shape flattened): the orthonormal Walsh-Hadamard transform over ne0 (Sylvester order, scale d^-0.5), as log2(d) butterfly
// stages: pairs (i, i + h) become (a + b, a - b). model.py:253-257 rotate_activation.
static ggml_tensor * dsv4_hadamard(ggml_context * ctx0, ggml_tensor * x) {
    const int64_t d = x->ne[0];
    GGML_ASSERT(d > 1 && (d & (d - 1)) == 0);
    const int64_t M = ggml_nelements(x) / d;
    ggml_tensor * cur = ggml_reshape_2d(ctx0, ggml_cont(ctx0, x), d, M);
    for (int64_t h = 1; h < d; h *= 2) {
        const int64_t G = d / (2 * h);
        ggml_tensor * x4 = ggml_reshape_4d(ctx0, cur, h, 2, G, M);
        ggml_tensor * a = ggml_cont(ctx0, ggml_view_4d(ctx0, x4, h, 1, G, M, x4->nb[1], x4->nb[2], x4->nb[3], 0));
        ggml_tensor * b = ggml_cont(ctx0, ggml_view_4d(ctx0, x4, h, 1, G, M, x4->nb[1], x4->nb[2], x4->nb[3], x4->nb[1]));
        cur = ggml_reshape_2d(ctx0, ggml_concat(ctx0, ggml_add(ctx0, a, b), ggml_sub(ctx0, a, b), 1), d, M);
    }
    ggml_tensor * out = ggml_scale(ctx0, cur, 1.0f / std::sqrt((float) d));
    return ggml_reshape_3d(ctx0, out, x->ne[0], x->ne[1], x->ne[2]);
}

// the same transform as ONE GGML_OP_FWHT node (CPU kernel and Vulkan shader run the butterfly above in the same order, so the result is bit-identical); the butterfly
// stays the plain form (kill switch LLAMA_DSV4_FUSE_HADAMARD=0, or a width the op does not take: it needs a power of two >= 32)
static ggml_tensor * dsv4_hadamard(const dsv4_graph_ctx & g, ggml_tensor * x) {
    const int64_t d = x->ne[0];
    if (!(dsv4_fuse_mode(g) & DSV4_FUSE_HADAMARD) || d < 32 || d > 1024 || (d & (d - 1)) != 0) {
        return dsv4_hadamard(g.ctx0, x);
    }
    return ggml_fwht_block(g.ctx0, ggml_cont(g.ctx0, x), (int) d);
}

ggml_tensor * dsv4_hadamard_probe(const dsv4_graph_ctx & g, ggml_tensor * x) {
    return dsv4_hadamard(g, x);
}

// the pooling of the gathered block windows G [2cd, rows, nb] into nb entries [d, nb]: softmax over the rows of each channel (+ pool_mask), weighted sum, RMS norm,
// RoPE of the tail at comp_pos (+ fp8 simulation of the nope dims), and for the indexer branch the Hadamard rotation (+ fp4 simulation). Row-wise in the blocks.
static ggml_tensor * dsv4_comp_pool(const dsv4_graph_ctx & g, ggml_tensor * G, int64_t ratio, int64_t d, int64_t nb, ggml_tensor * pool_mask, ggml_tensor * comp_pos,
                                    ggml_tensor * norm, bool indexer_branch) {
    ggml_context * ctx0 = g.ctx0;
    const auto & hp = g.model.hparams;
    const bool    overlap = ratio == 4;
    const int64_t coff = overlap ? 2 : 1, rows = coff * ratio, cd = coff * d;
    GGML_ASSERT(G->ne[0] == 2 * cd && G->ne[1] == rows && G->ne[2] == nb);
    const int64_t rd = hp.n_rot();
    const size_t es = sizeof(float);
    auto part = [&](int64_t row0, int64_t ch0) {   // [d, ratio, nb] slice of G
        return ggml_cont(ctx0, ggml_view_3d(ctx0, G, d, ratio, nb, G->nb[1], G->nb[2], row0 * G->nb[1] + ch0 * es));
    };
    ggml_tensor * kvp, * scp;
    if (overlap) {
        // rows [0, ratio): the previous block, first d channels; rows [ratio, 2 ratio): this block, last d channels (overlap_transform)
        kvp = ggml_concat(ctx0, part(0, 0), part(ratio, d), 1);
        scp = ggml_concat(ctx0, part(0, cd), part(ratio, cd + d), 1);
    } else {
        kvp = part(0, 0);
        scp = part(0, cd);
    }
    // softmax over the rows of each channel, additive -inf mask for positions before 0
    scp = ggml_add(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, scp, 1, 0, 2, 3)), ggml_reshape_3d(ctx0, pool_mask, rows, 1, nb));  // [rows, d, nb]
    kvp = ggml_cont(ctx0, ggml_permute(ctx0, kvp, 1, 0, 2, 3));                                                                    // [rows, d, nb]
    ggml_tensor * pooled = ggml_reshape_2d(ctx0, ggml_sum_rows(ctx0, ggml_mul(ctx0, kvp, ggml_soft_max(ctx0, scp))), d, nb);       // [d, nb]

    ggml_tensor * ent = ggml_mul(ctx0, ggml_rms_norm(ctx0, pooled, hp.f_norm_rms_eps), norm);
    const int sim = dsv4_act_sim_mode(g);
    // model.py:371-378: the main compressor's entries get the fp8 simulation of their nope dims (after the RoPE); the indexer's entries are Hadamard rotated, then fp4
    ent = ggml_reshape_2d(ctx0, dsv4_rope_tail(ctx0, ggml_reshape_3d(ctx0, ent, d, 1, nb), comp_pos, (int) rd, dsv4_rope_for(hp, (uint32_t) ratio),
                                               !indexer_branch && (sim & DSV4_ACT_SIM_FP8), (dsv4_fuse_mode(g) & DSV4_FUSE_VIEWS) != 0), d, nb);
    if (indexer_branch) {
        ent = ggml_reshape_2d(ctx0, dsv4_hadamard(g, ent), d, nb);
        if (sim & DSV4_ACT_SIM_FP4) {
            ent = ggml_dsv4_actq(ctx0, ent, GGML_DSV4_ACTQ_FP4_E2M1, DSV4_FP4_BLOCK, true);
        }
    }
    return ent;
}

ggml_tensor * build_dsv4_compressor(const dsv4_graph_ctx & g, int il, ggml_tensor * u, dsv4_comp_state * st, const dsv4_comp_inputs & in, bool indexer_branch) {
    ggml_context * ctx0 = g.ctx0;
    const auto & hp = g.model.hparams;
    GGML_ASSERT(il >= 0 && (uint32_t) il < hp.n_layer() + hp.dsv4_n_mtp);
    GGML_ASSERT(st && st->ring && st->out && in.gather_idx && in.pool_mask && in.comp_pos && in.write_idx && in.ring_idx && in.ape_idx);
    const dsv4_layer_weights & w = g.model.layers[il].dsv4;
    ggml_tensor * wkv   = indexer_branch ? w.idx_wkv   : w.comp_wkv;
    ggml_tensor * wgate = indexer_branch ? w.idx_wgate : w.comp_wgate;
    ggml_tensor * ape   = indexer_branch ? w.idx_ape   : w.comp_ape;
    ggml_tensor * norm  = indexer_branch ? w.idx_norm  : w.comp_norm;
    GGML_ASSERT(wkv && wgate && ape && norm);

    const int64_t ratio = st->ratio, d = st->head_dim, n = u->ne[1];
    const bool    overlap = ratio == 4;
    GGML_ASSERT(ratio == 4 || ratio == 128);
    const int64_t coff = overlap ? 2 : 1, rows = coff * ratio, cd = coff * d, nb = (n + ratio - 1) / ratio;
    const int64_t rd = hp.n_rot();
    GGML_ASSERT(wkv->ne[1] == cd && wgate->ne[1] == cd && ape->ne[0] == cd && ape->ne[1] == ratio && norm->ne[0] == d);
    const int64_t cap = st->ring->ne[1];   // ring capacity: rows + rollback slots (positions p live at slot p % cap)
    GGML_ASSERT(st->ring->ne[0] == 2 * cd && cap >= rows && st->ring->type == GGML_TYPE_F32);
    GGML_ASSERT(st->out->ne[0] == d && st->out->ne[1] == st->n_comp_max + 1 && st->out->type == GGML_TYPE_F32);
    GGML_ASSERT(in.gather_idx->ne[0] == rows * nb && in.pool_mask->ne[0] == rows && in.pool_mask->ne[1] == nb && in.comp_pos->ne[0] == nb && in.write_idx->ne[0] == nb);
    GGML_ASSERT(in.ring_idx->ne[0] == std::min(n, cap) && in.ape_idx->ne[0] == n);
    GGML_ASSERT(rd > 0 && rd < d && rd % 2 == 0);

    // rows of the new tokens: kv and (gate logit + ape[p % ratio]); the pooling window of a block is gathered from [ring ; these]
    ggml_tensor * kv    = dsv4_proj(g, wkv, u, indexer_branch);                                                 // [cd, n]
    ggml_tensor * score = ggml_add(ctx0, dsv4_proj(g, wgate, u, indexer_branch), ggml_get_rows(ctx0, ape, in.ape_idx));   // [cd, n]
    ggml_tensor * X     = ggml_concat(ctx0, st->ring, ggml_concat(ctx0, kv, score, 0), 1);                              // [2cd, cap + n]
    ggml_tensor * G     = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, X, in.gather_idx), 2 * cd, rows, nb);               // [2cd, rows, nb]

    ggml_tensor * ent = dsv4_comp_pool(g, G, ratio, d, nb, in.pool_mask, in.comp_pos, norm, indexer_branch);

    // entry write: position addressed (column b), unused block slots land in the scratch column
    st->written = ggml_set_rows(ctx0, st->out, ent, in.write_idx);
    ggml_build_forward_expand(g.gf, st->written);
    // ring write of the last min(n, cap) tokens; its source is cut from X, the only ring reader, so it runs after every read of the ring
    const int64_t nw = std::min(n, cap);
    ggml_tensor * src = ggml_cont(ctx0, ggml_view_2d(ctx0, X, 2 * cd, nw, X->nb[1], (cap + n - nw) * X->nb[1]));
    ggml_build_forward_expand(g.gf, ggml_set_rows(ctx0, st->ring, src, in.ring_idx));
    return st->written;
}


// The compressor of the TRAINING graph: the same pooling as build_dsv4_compressor (dsv4_comp_pool), but the windows are gathered from the ubatch's own rows (the sequence starts at
// position 0, there is no ring) and the entries are returned as a tensor [d, n_vis] instead of being scattered into a persistent array (a set_rows into persistent state has no
// gradient path to its source's readers). in.gather_idx indexes the rows of X = [kv ; score] [2cd, n]; only the n_vis complete blocks are pooled.
static ggml_tensor * build_dsv4_compressor_train(const dsv4_graph_ctx & g, int il, ggml_tensor * u, int64_t ratio, const dsv4_comp_inputs & in, bool indexer_branch) {
    ggml_context * ctx0 = g.ctx0;
    const auto & hp = g.model.hparams;
    GGML_ASSERT(il >= 0 && (uint32_t) il < hp.n_layer() + hp.dsv4_n_mtp && (ratio == 4 || ratio == 128));
    const dsv4_layer_weights & w = g.model.layers[il].dsv4;
    ggml_tensor * wkv   = indexer_branch ? w.idx_wkv   : w.comp_wkv;
    ggml_tensor * wgate = indexer_branch ? w.idx_wgate : w.comp_wgate;
    ggml_tensor * ape   = indexer_branch ? w.idx_ape   : w.comp_ape;
    ggml_tensor * norm  = indexer_branch ? w.idx_norm  : w.comp_norm;
    GGML_ASSERT(wkv && wgate && ape && norm && in.ape_idx && in.gather_idx && in.pool_mask && in.comp_pos && in.n_vis > 0);
    const int64_t d = norm->ne[0], n = u->ne[1], nb = in.n_vis;
    const bool    overlap = ratio == 4;
    const int64_t coff = overlap ? 2 : 1, rows = coff * ratio, cd = coff * d;
    GGML_ASSERT(wkv->ne[1] == cd && wgate->ne[1] == cd && ape->ne[0] == cd && ape->ne[1] == ratio);
    GGML_ASSERT(in.ape_idx->ne[0] == n && in.gather_idx->ne[0] == rows * nb && in.pool_mask->ne[0] == rows && in.pool_mask->ne[1] == nb && in.comp_pos->ne[0] == nb);
    ggml_tensor * kv    = dsv4_proj(g, wkv, u, indexer_branch);                                                          // [cd, n]
    ggml_tensor * score = ggml_add(ctx0, dsv4_proj(g, wgate, u, indexer_branch), ggml_get_rows(ctx0, ape, in.ape_idx));   // [cd, n]
    ggml_tensor * X     = ggml_concat(ctx0, kv, score, 0);                                                               // [2cd, n]
    ggml_tensor * G     = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, X, in.gather_idx), 2 * cd, rows, nb);                // [2cd, rows, nb]
    return dsv4_comp_pool(g, G, ratio, d, nb, in.pool_mask, in.comp_pos, norm, indexer_branch);                          // [d, nb]
}

// the part of the indexer after its keys exist: K [dh, >= n_vis] are the indexer compressor's entries (the inference graph reads them through the set_rows result of its own
// write; the training graph passes the compressor output itself)
static ggml_tensor * dsv4_indexer_select(const dsv4_graph_ctx & g, int il, ggml_tensor * u, ggml_tensor * qr, ggml_tensor * K, const dsv4_comp_inputs & in,
                                         int64_t n_topk, ggml_tensor ** valid_mask, ggml_tensor ** scores_out) {
    ggml_context * ctx0 = g.ctx0;
    const auto & hp = g.model.hparams;
    GGML_ASSERT(il >= 0 && (uint32_t) il < hp.n_layer() + hp.dsv4_n_mtp);
    const dsv4_layer_weights & w = g.model.layers[il].dsv4;
    GGML_ASSERT(w.idx_wq_b && w.idx_weights_proj && in.pos && in.vis_mask && valid_mask);
    GGML_ASSERT(in.n_vis > 0 && n_topk > 0);
    const int64_t T = u->ne[1], nh = hp.indexer_n_head, dh = hp.indexer_head_dim, n_vis = in.n_vis;
    GGML_ASSERT(w.idx_wq_b->ne[1] == nh * dh && w.idx_weights_proj->ne[1] == nh && K->ne[0] == dh && K->ne[1] == n_vis);
    GGML_ASSERT(in.vis_mask->ne[0] == n_vis && in.vis_mask->ne[1] == T);

    // q: wq_b(q_lora), RoPE of the last rd dims, Hadamard (model.py:419-422; the fp4 simulation of the reference is not applied)
    ggml_tensor * q = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, w.idx_wq_b, qr), dh, nh, T);
    q = dsv4_rope_tail(ctx0, q, in.pos, (int) hp.n_rot(), dsv4_rope_for(hp, 4), false, (dsv4_fuse_mode(g) & DSV4_FUSE_VIEWS) != 0);
    q = dsv4_hadamard(g, q);
    if (dsv4_act_sim_mode(g) & DSV4_ACT_SIM_FP4) {
        q = ggml_dsv4_actq(ctx0, q, GGML_DSV4_ACTQ_FP4_E2M1, DSV4_FP4_BLOCK, true);   // model.py:420-422: rotate_activation, then fp4_act_quant in place
    }

    // score[s, t] = sum_h relu(q[h, t] . k[s]) * w[h, t],  w = weights_proj(u) * (dh^-0.5 * nh^-0.5)
    ggml_tensor * wgt = ggml_scale(ctx0, ggml_mul_mat(ctx0, w.idx_weights_proj, u), 1.0f / std::sqrt((float) dh * (float) nh));   // [nh, T]
    ggml_tensor * sc;
    if (dsv4_fuse_mode(g) & DSV4_FUSE_IDXSCORE) {
        // one node, never the [n_vis, nh, T] matrix (Task 15B): the plain chain below is its definition
        sc = ggml_dsv4_idx_score(ctx0, K, ggml_is_contiguous(q) ? q : ggml_cont(ctx0, q), wgt, in.vis_mask);                         // [n_vis, T]
    } else {
        sc = ggml_relu(ctx0, ggml_mul_mat(ctx0, K, ggml_reshape_2d(ctx0, q, dh, nh * T)));                                           // [n_vis, nh*T]
        sc = ggml_mul(ctx0, ggml_reshape_3d(ctx0, sc, n_vis, nh, T), ggml_reshape_3d(ctx0, wgt, 1, nh, T));
        sc = ggml_sum_rows(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, sc, 1, 0, 2, 3)));                                              // [1, n_vis, T]
        sc = ggml_add(ctx0, ggml_reshape_2d(ctx0, sc, n_vis, T), in.vis_mask);
    }
    if (scores_out) {
        *scores_out = sc;
    }

    // k is min(topk, width) where width is the bucket of the graph-shape contract: with the model graph's min bucket (>= topk) that is the constant
    // min(topk, n_comp_max), whatever the position. A row with fewer than k complete entries selects masked slots too (in-range indices, flagged by valid_mask).
    // Ties between equal scores resolve to the LOWEST index (ARGSORT is a deterministic total order in ggml-cpu, ties lowest index; contract doc, "tie-break"), the same on every rank.
    const int64_t k = std::min<int64_t>(n_topk, n_vis);
    ggml_tensor * idx = (dsv4_fuse_mode(g) & DSV4_FUSE_TOPK) ? ggml_dsv4_topk(ctx0, sc, (int) k)                                     // I32 [k, T], best first, one node
                                                             : ggml_cont(ctx0, ggml_argsort_top_k(ctx0, sc, (int) k));
    *valid_mask = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, in.vis_mask, 1, n_vis, T), idx), k, T);
    return idx;
}

ggml_tensor * build_dsv4_indexer(const dsv4_graph_ctx & g, int il, ggml_tensor * u, ggml_tensor * qr, dsv4_comp_state * st, const dsv4_comp_inputs & in,
                                 int64_t n_topk, ggml_tensor ** valid_mask, ggml_tensor ** scores_out) {
    const auto & hp = g.model.hparams;
    GGML_ASSERT(il >= 0 && (uint32_t) il < hp.n_layer() + hp.dsv4_n_mtp);
    GGML_ASSERT(in.n_vis > 0 && st->head_dim == (int64_t) hp.indexer_head_dim);
    // keys: the indexer's own compressor (Hadamard rotated entries); read through the set_rows result
    ggml_tensor * written = build_dsv4_compressor(g, il, u, st, in, true);
    ggml_tensor * K = ggml_view_2d(g.ctx0, written, hp.indexer_head_dim, in.n_vis, written->nb[1], 0);
    return dsv4_indexer_select(g, il, u, qr, K, in, n_topk, valid_mask, scores_out);
}

// ---- V4.1 CSA2 helpers (candidate block selection, pre-RoPE compressor, shared-KV / shared-index indexer) ----

static void dsv4_select_candidate_blocks_cb(ggml_tensor * dst, int ith, int nth, void * userdata) {
    static_assert(sizeof(uintptr_t) >= 8, "dsv4_select_candidate_blocks_cb requires 64-bit uintptr_t");
    const uintptr_t packed = (uintptr_t) userdata;
    const int32_t topk_blocks = (int32_t) (packed >> 32);
    const int32_t block_size  = (int32_t) (packed & 0xffffffffu);
    const ggml_tensor * sc_t  = dst->src[0]; // F32 [width, T]
    const ggml_tensor * len_t = dst->src[1]; // I32 [T]
    const int64_t width = sc_t->ne[0];
    const int64_t T     = sc_t->ne[1];
    const float   * sc_data  = (const float *) sc_t->data;
    const int32_t * len_data = (const int32_t *) len_t->data;
    float * out_data = (float *) dst->data;

    const int64_t num_blocks = (width + block_size - 1) / block_size;
    const int64_t k = std::min<int64_t>(topk_blocks, num_blocks);
    std::vector<std::pair<float, int64_t>> bscores((size_t) std::max<int64_t>(num_blocks, 0));

    for (int64_t t = ith; t < T; t += nth) {
        const float * row_in  = sc_data  + (size_t) t * (size_t) width;
        float       * row_out = out_data + (size_t) t * (size_t) width;
        std::fill(row_out, row_out + width, -INFINITY);
        const int32_t clen = len_data[t];
        if (clen <= 0 || num_blocks <= 0 || k <= 0) {
            continue;
        }
        const int64_t last_blk = (int64_t) (clen - 1) / block_size;
        for (int64_t b = 0; b < num_blocks; ++b) {
            float mx = -INFINITY;
            if (b == last_blk) {
                mx = INFINITY;
            } else {
                const int64_t p0 = b * block_size;
                const int64_t p1 = std::min<int64_t>(p0 + block_size, width);
                for (int64_t p = p0; p < p1; ++p) {
                    if (row_in[p] > mx) {
                        mx = row_in[p];
                    }
                }
            }
            bscores[(size_t) b] = { mx, b };
        }
        auto cmp = [](const std::pair<float, int64_t> & a, const std::pair<float, int64_t> & b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        };
        if (k < num_blocks) {
            std::nth_element(bscores.begin(), bscores.begin() + k, bscores.end(), cmp);
        }
        for (int64_t i = 0; i < k; ++i) {
            if (bscores[(size_t) i].first > -INFINITY) {
                const int64_t b  = bscores[(size_t) i].second;
                const int64_t p0 = b * block_size;
                const int64_t p1 = std::min<int64_t>(p0 + block_size, width);
                std::fill(row_out + p0, row_out + p1, 0.0f);
            }
        }
    }
}

static ggml_tensor * dsv4_select_candidate_blocks(ggml_context * ctx0, ggml_tensor * index_score, ggml_tensor * vis_len, int32_t topk_blocks, int32_t block_size) {
    GGML_ASSERT(index_score && vis_len && topk_blocks > 0 && block_size > 0);
    GGML_ASSERT(index_score->ne[1] == vis_len->ne[0] && vis_len->type == GGML_TYPE_I32);
    ggml_tensor * sc_c  = ggml_is_contiguous(index_score) ? index_score : ggml_cont(ctx0, index_score);
    ggml_tensor * len_c = ggml_is_contiguous(vis_len)     ? vis_len     : ggml_cont(ctx0, vis_len);
    ggml_tensor * args[2] = { sc_c, len_c };
    static_assert(sizeof(uintptr_t) >= 8, "dsv4_select_candidate_blocks requires 64-bit uintptr_t");
    const uintptr_t packed = ((uintptr_t) (uint32_t) topk_blocks << 32) | (uintptr_t) (uint32_t) block_size;
    return ggml_custom_4d(ctx0, GGML_TYPE_F32, sc_c->ne[0], sc_c->ne[1], 1, 1, args, 2, dsv4_select_candidate_blocks_cb, GGML_N_TASKS_MAX, (void *) packed);
}

// V4.1 pre-RoPE compressor pooling for ratio 2 (coff = 1, no APE, no RoPE/quant yet): G [2d, 2, nb] -> latent [d, nb]
static ggml_tensor * dsv4_v41_comp_pool_pre_rope(const dsv4_graph_ctx & g, ggml_tensor * G, int64_t ratio, int64_t d, int64_t nb,
                                                 ggml_tensor * pool_mask, ggml_tensor * norm) {
    ggml_context * ctx0 = g.ctx0;
    const auto & hp = g.model.hparams;
    GGML_ASSERT(ratio == 2 && G->ne[0] == 2 * d && G->ne[1] == ratio && G->ne[2] == nb);
    const size_t es = sizeof(float);
    ggml_tensor * kvp = ggml_cont(ctx0, ggml_view_3d(ctx0, G, d, ratio, nb, G->nb[1], G->nb[2], 0));
    ggml_tensor * scp = ggml_cont(ctx0, ggml_view_3d(ctx0, G, d, ratio, nb, G->nb[1], G->nb[2], (size_t) d * es));
    scp = ggml_add(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, scp, 1, 0, 2, 3)), ggml_reshape_3d(ctx0, pool_mask, ratio, 1, nb)); // [ratio, d, nb]
    kvp = ggml_cont(ctx0, ggml_permute(ctx0, kvp, 1, 0, 2, 3));                                                                   // [ratio, d, nb]
    ggml_tensor * pooled = ggml_reshape_2d(ctx0, ggml_sum_rows(ctx0, ggml_mul(ctx0, kvp, ggml_soft_max(ctx0, scp))), d, nb);      // [d, nb]
    return ggml_mul(ctx0, ggml_rms_norm(ctx0, pooled, hp.f_norm_rms_eps), norm);
}

// V4.1 KV-source compressor step (single-sequence / per-group): computes pre-RoPE latent, optionally writes index_k (if index_source),
// rotates + writes compress_kv, and publishes both to `sh`.
static void dsv4_v41_kv_source_step(const dsv4_graph_ctx & g, int il, uint32_t ratio, ggml_tensor * u,
                                    dsv4_comp_state * comp, dsv4_comp_state * idx, const dsv4_comp_inputs & in,
                                    dsv4_v41_shared_attn::slot_t & sh) {
    ggml_context * ctx0 = g.ctx0;
    const auto & hp = g.model.hparams;
    const dsv4_layer_weights & w = g.model.layers[il].dsv4;
    GGML_ASSERT(comp && comp->out && w.comp_wkv && w.comp_norm && in.comp_pos && in.write_idx);
    const int64_t hd = comp->head_dim, n = u->ne[1], rd = hp.n_rot();
    const bool strided_views = (dsv4_fuse_mode(g) & DSV4_FUSE_VIEWS) != 0;
    const dsv4_rope rope = dsv4_rope_for(hp, ratio);
    const int sim = dsv4_act_sim_mode(g);

    ggml_tensor * latent = nullptr;
    int64_t nb = 0;
    if (ratio == 1) {
        nb = n;
        latent = build_dsv4_norm(g, dsv4_mm(g, w.comp_wkv, u), w.comp_norm); // [hd, n] pre-RoPE
    } else {
        GGML_ASSERT(ratio == 2 && comp->ring && w.comp_wgate && in.gather_idx && in.pool_mask && in.ring_idx);
        const int64_t cap = comp->ring->ne[1];
        nb = (n + 1) / 2;
        ggml_tensor * kv_c = dsv4_mm(g, w.comp_wkv, u);                      // [hd, n]
        ggml_tensor * sc_c = dsv4_mm(g, w.comp_wgate, u);                    // [hd, n]
        ggml_tensor * Xc   = ggml_concat(ctx0, comp->ring, ggml_concat(ctx0, kv_c, sc_c, 0), 1); // [2*hd, cap + n]
        ggml_tensor * G    = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, Xc, in.gather_idx), 2 * hd, 2, nb);
        latent = dsv4_v41_comp_pool_pre_rope(g, G, 2, hd, nb, in.pool_mask, w.comp_norm);
        const int64_t nw = std::min(n, cap);
        ggml_tensor * src = ggml_cont(ctx0, ggml_view_2d(ctx0, Xc, 2 * hd, nw, Xc->nb[1], (cap + n - nw) * Xc->nb[1]));
        ggml_build_forward_expand(g.gf, ggml_set_rows(ctx0, comp->ring, src, in.ring_idx));
    }

    // Indexer K (derived from pre-RoPE latent on layers that are both kv_source and index_source)
    if (hp.dsv4_is_index_source((uint32_t) il) && w.idx_wk && w.idx_k_norm) {
        GGML_ASSERT(idx && idx->out);
        const int64_t idx_dh = hp.indexer_head_dim;
        ggml_tensor * ik = build_dsv4_norm(g, ggml_mul_mat(ctx0, w.idx_wk, latent), w.idx_k_norm); // [idx_dh, nb]
        ik = ggml_reshape_2d(ctx0, dsv4_rope_tail(ctx0, ggml_reshape_3d(ctx0, ik, idx_dh, 1, nb), in.comp_pos, (int) rd, rope, false, strided_views), idx_dh, nb);
        if (sim & DSV4_ACT_SIM_FP4) {
            ik = ggml_dsv4_actq(ctx0, ik, GGML_DSV4_ACTQ_FP4_E2M1, (int) std::gcd<int64_t, int64_t>(idx_dh, 32), true);
        }
        idx->written = ggml_set_rows(ctx0, idx->out, ik, in.write_idx);
        ggml_build_forward_expand(g.gf, idx->written);
        sh.index_k = in.n_vis > 0 ? ggml_view_2d(ctx0, idx->written, idx_dh, in.n_vis, idx->written->nb[1], 0) : nullptr;
    }

    // Compressed KV: RoPE + optional FP4 block-16 quant -> write to comp->out
    ggml_tensor * ck = ggml_reshape_2d(ctx0, dsv4_rope_tail(ctx0, ggml_reshape_3d(ctx0, latent, hd, 1, nb), in.comp_pos, (int) rd, rope, false, strided_views), hd, nb);
    if (sim & DSV4_ACT_SIM_FP4) {
        ck = ggml_dsv4_actq(ctx0, ck, GGML_DSV4_ACTQ_FP4_E2M1, (int) std::gcd<int64_t, int64_t>(hd, 16), true);
    }
    comp->written = ggml_set_rows(ctx0, comp->out, ck, in.write_idx);
    ggml_build_forward_expand(g.gf, comp->written);
    sh.compress_kv = in.n_vis > 0 ? ggml_view_2d(ctx0, comp->written, hd, in.n_vis, comp->written->nb[1], 0) : nullptr;
}

// V4.1 indexer selection (single-sequence / per-group): no Hadamard, two-level candidate block pre-filtering
static ggml_tensor * dsv4_v41_indexer_select(const dsv4_graph_ctx & g, int il, uint32_t ratio, ggml_tensor * u, ggml_tensor * qr,
                                             const dsv4_comp_inputs & in, int64_t n_topk,
                                             dsv4_v41_shared_attn::slot_t & sh, ggml_tensor ** valid_mask) {
    ggml_context * ctx0 = g.ctx0;
    const auto & hp = g.model.hparams;
    const dsv4_layer_weights & w = g.model.layers[il].dsv4;
    GGML_ASSERT(w.idx_wq_b && w.idx_weights_proj && sh.index_k && in.pos && in.vis_mask && valid_mask && in.n_vis > 0 && n_topk > 0);
    const int64_t T = u->ne[1], nh = hp.indexer_n_head, dh = hp.indexer_head_dim, n_vis = in.n_vis;
    ggml_tensor * K = sh.index_k;
    GGML_ASSERT(K->ne[0] == dh && K->ne[1] == n_vis && in.vis_mask->ne[0] == n_vis && in.vis_mask->ne[1] == T);

    ggml_tensor * q = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, w.idx_wq_b, qr), dh, nh, T);
    q = dsv4_rope_tail(ctx0, q, in.pos, (int) hp.n_rot(), dsv4_rope_for(hp, ratio), false, (dsv4_fuse_mode(g) & DSV4_FUSE_VIEWS) != 0);
    if (dsv4_act_sim_mode(g) & DSV4_ACT_SIM_FP4) {
        q = ggml_dsv4_actq(ctx0, q, GGML_DSV4_ACTQ_FP4_E2M1, (int) std::gcd<int64_t, int64_t>(dh, 32), true);
    }
    ggml_tensor * wgt = ggml_scale(ctx0, ggml_mul_mat(ctx0, w.idx_weights_proj, u), 1.0f / std::sqrt((float) dh * (float) nh)); // [nh, T]
    ggml_tensor * sc;
    if (dsv4_fuse_mode(g) & DSV4_FUSE_IDXSCORE) {
        sc = ggml_dsv4_idx_score(ctx0, K, ggml_is_contiguous(q) ? q : ggml_cont(ctx0, q), wgt, in.vis_mask);
    } else {
        sc = ggml_relu(ctx0, ggml_mul_mat(ctx0, K, ggml_reshape_2d(ctx0, q, dh, nh * T)));
        sc = ggml_mul(ctx0, ggml_reshape_3d(ctx0, sc, n_vis, nh, T), ggml_reshape_3d(ctx0, wgt, 1, nh, T));
        sc = ggml_sum_rows(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, sc, 1, 0, 2, 3)));
        sc = ggml_add(ctx0, ggml_reshape_2d(ctx0, sc, n_vis, T), in.vis_mask);
    }
    if (il == hp.dsv4_candidate_source_layer && hp.dsv4_candidate_topk_blocks > 0 && hp.dsv4_candidate_block_size > 0) {
        GGML_ASSERT(in.vis_len);
        sh.candidates = dsv4_select_candidate_blocks(ctx0, sc, in.vis_len, (int32_t) hp.dsv4_candidate_topk_blocks, (int32_t) hp.dsv4_candidate_block_size);
        sh.cand_ratio = ratio;
    } else if (hp.dsv4_candidate_source_layer >= 0 && hp.dsv4_candidate_source_layer < il && sh.candidates && sh.cand_ratio == ratio && sh.candidates->ne[0] == n_vis) {
        sc = ggml_add(ctx0, sc, sh.candidates);
    }
    const int64_t k = std::min<int64_t>(n_topk, n_vis);
    ggml_tensor * idx = (dsv4_fuse_mode(g) & DSV4_FUSE_TOPK) ? ggml_dsv4_topk(ctx0, sc, (int) k)
                                                             : ggml_cont(ctx0, ggml_argsort_top_k(ctx0, sc, (int) k));
    *valid_mask = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, in.vis_mask, 1, n_vis, T), idx), k, T);
    sh.topk_idxs = idx;
    sh.topk_mask = *valid_mask;
    return idx;
}

ggml_tensor * build_dsv4_sparse_attn(const dsv4_graph_ctx & g, ggml_tensor * q, ggml_tensor * Kwin, ggml_tensor * win_mask, ggml_tensor * Kc,
                                     ggml_tensor * c_idx, ggml_tensor * c_mask, ggml_tensor * sink, float scale) {
    ggml_context * ctx0 = g.ctx0;
    const int64_t hd = q->ne[0], H = q->ne[1], T = q->ne[2], S = Kwin->ne[1];
    GGML_ASSERT(Kwin->ne[0] == hd && win_mask->ne[0] == S && win_mask->ne[1] == T && sink->ne[0] == H);
    GGML_ASSERT((Kc == nullptr) == (c_mask == nullptr) && (c_idx == nullptr || Kc != nullptr));

    ggml_tensor * q2 = ggml_reshape_2d(ctx0, q, hd, H * T);
    auto masked = [&](ggml_tensor * sc, ggml_tensor * mask, int64_t n) {   // sc [n, H*T] or [n, H, T] -> scaled + additive mask [n, 1, T]
        return ggml_add(ctx0, ggml_reshape_3d(ctx0, ggml_scale(ctx0, sc, scale), n, H, T), ggml_reshape_3d(ctx0, mask, n, 1, T));
    };
    ggml_tensor * sw = masked(ggml_mul_mat(ctx0, Kwin, q2), win_mask, S);        // [S, H, T]

    ggml_tensor * Kg = nullptr, * sc_c = nullptr;
    int64_t nc = 0;
    if (Kc) {
        GGML_ASSERT(Kc->ne[0] == hd);
        if (c_idx) {
            // per-query gather of the selected entries: O(k) keys per query, never the whole compressed array
            nc = c_idx->ne[0];
            GGML_ASSERT(c_idx->ne[1] == T && c_mask->ne[0] == nc && c_mask->ne[1] == T && c_idx->type == GGML_TYPE_I32);
            Kg = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, Kc, ggml_reshape_1d(ctx0, ggml_cont(ctx0, c_idx), nc * T)), hd, nc, T);
            sc_c = masked(ggml_mul_mat(ctx0, Kg, q), c_mask, nc);                  // [nc, H, T]
        } else {
            nc = Kc->ne[1];
            GGML_ASSERT(c_mask->ne[0] == nc && c_mask->ne[1] == T);
            sc_c = masked(ggml_mul_mat(ctx0, Kc, q2), c_mask, nc);                 // [nc, H, T]
        }
    }

    ggml_tensor * all = Kc ? ggml_concat(ctx0, sw, sc_c, 0) : sw;
    ggml_tensor * snk = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, sink, 1, H, 1), 1, H, T, 1);
    ggml_tensor * p = ggml_soft_max(ctx0, ggml_concat(ctx0, all, snk, 0));                                  // [S + nc + 1, H, T]; the sink has no value
    auto slice = [&](int64_t off, int64_t n) { return ggml_cont(ctx0, ggml_view_3d(ctx0, p, n, H, T, p->nb[1], p->nb[2], off * sizeof(float))); };

    ggml_tensor * o = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, Kwin)), ggml_reshape_2d(ctx0, slice(0, S), S, H * T));   // [hd, H*T]
    if (Kc) {
        ggml_tensor * pc = slice(S, nc);
        ggml_tensor * oc;
        if (c_idx) {
            oc = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, Kg, 1, 0, 2, 3)), pc);                                            // [hd, H, T]
        } else {
            oc = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, Kc)), ggml_reshape_2d(ctx0, pc, nc, H * T));
        }
        o = ggml_add(ctx0, o, ggml_reshape_2d(ctx0, oc, hd, H * T));
    }
    return ggml_reshape_3d(ctx0, o, hd, H, T);
}

// ---- batched attention core for several sequences (Task 25B, design B3 / B4) ------------------------------------------------------------

bool dsv4_ms_unrolled_from_env() {
    const char * e = getenv("LLAMA_DSV4_MS_UNROLLED");
    return e && *e && std::string(e) != "0";
}

dsv4_batch_host_inputs dsv4_batch_make_inputs(const std::vector<dsv4_seq_group> & groups, int64_t win, int64_t cap, const std::vector<dsv4_batch_class_geo> & classes) {
    GGML_ASSERT(!groups.empty() && win > 0 && cap >= win);
    dsv4_batch_host_inputs r;
    const int64_t B = (int64_t) groups.size();
    r.B = B;
    for (const auto & g : groups) {
        GGML_ASSERT(g.row0 == r.T && g.n > 0 && g.pos0 >= 0 && "dsv4_batch_make_inputs: the sequences must be contiguous row ranges in row order");
        r.T += g.n;
        r.Tmax = std::max(r.Tmax, g.n);
    }
    const int64_t Tmax = r.Tmax, TB = Tmax * B, S = cap + Tmax, nwp = std::min(Tmax, cap);
    r.pack_idx.assign((size_t) TB, 0);
    r.unpack_idx.assign((size_t) r.T, 0);
    r.win_gather.resize((size_t) (cap * B));
    r.win_mask.assign((size_t) (S * TB), -INFINITY);
    for (int64_t b = 0; b < B; ++b) {
        const auto & g = groups[b];
        for (int64_t t = 0; t < Tmax; ++t) {
            r.pack_idx[b * Tmax + t] = (int32_t) (g.row0 + std::min(t, g.n - 1));   // padded rows repeat the sequence's last row
        }
        for (int64_t t = 0; t < g.n; ++t) {
            r.unpack_idx[g.row0 + t] = (int32_t) (b * Tmax + t);
        }
        for (int64_t i = 0; i < cap; ++i) {
            r.win_gather[b * cap + i] = (int32_t) (g.slot * cap + i);
        }
        const auto hi = dsv4_attn_make_inputs(win, g.pos0, g.n, cap);
        r.pos.insert(r.pos.end(), hi.pos.begin(), hi.pos.end());
        r.neg_pos.insert(r.neg_pos.end(), hi.neg_pos.begin(), hi.neg_pos.end());
        for (int64_t t = 0; t < g.n; ++t) {
            float * row = r.win_mask.data() + (size_t) ((b * Tmax + t) * S);
            const float * src = hi.mask.data() + (size_t) (t * (cap + g.n));
            std::copy(src, src + cap + g.n, row);   // ring columns, then this sequence's rows (the columns up to cap + Tmax stay -inf)
        }
        for (int64_t t = g.n; t < Tmax; ++t) {
            r.win_mask[(size_t) ((b * Tmax + t) * S + cap)] = 0.0f;   // a padded row attends one finite key, its sequence's first row
        }
        const int64_t nw = (int64_t) hi.ring_idx.size();
        for (int64_t j = 0; j < nwp; ++j) {
            const int64_t jj = j < nw ? j : 0;   // missing writes repeat the first one (the same value to the same row)
            r.win_src.push_back((int32_t) (b * S + cap + (g.n - nw + jj)));
            r.win_dst.push_back(g.slot * cap + hi.ring_idx[jj]);
        }
    }
    for (const auto & c : classes) {
        dsv4_batch_host_class h;
        const int64_t ratio = c.ratio, ncm = c.n_comp_max, rc = c.ring_cap, rows = (ratio == 4 ? 2 : 1) * ratio;
        const bool has_ring = ratio > 1 && rc > 0;
        const int64_t nbm = (Tmax + ratio - 1) / ratio, nbT = B * nbm, nwr = has_ring ? std::min(Tmax, rc) : 0;
        const int64_t min_bucket = dsv4_vis_min_bucket((uint32_t) ratio, c.n_topk);
        std::vector<int64_t> pad_b(B);
        for (int64_t b = 0; b < B; ++b) {
            pad_b[b] = dsv4_vis_pad((groups[b].pos0 + groups[b].n) / ratio, ncm, min_bucket);
            h.n_pad = std::max(h.n_pad, pad_b[b]);
        }
        h.nb = nbT;
        h.rows = rows;
        if (has_ring) {
            h.ring_gather.resize((size_t) (rc * B));
            h.gather_idx.assign((size_t) (rows * nbT), 0);
            h.pool_mask.assign((size_t) (rows * nbT), 0.0f);
        }
        h.comp_pos.assign((size_t) nbT, 0);
        h.write_idx.assign((size_t) nbT, 0);
        h.slots.resize((size_t) B);
        h.ent_off.resize((size_t) TB);
        if (h.n_pad > 0) {
            h.vis_mask.assign((size_t) (h.n_pad * TB), -INFINITY);
            h.vis_len.assign((size_t) TB, 0);
            h.ent_gather.resize((size_t) (h.n_pad * B));
        }
        for (int64_t b = 0; b < B; ++b) {
            const auto & g = groups[b];
            const int64_t eb = g.slot * (ncm + 1);   // first row of this slot in the flat entry slab
            h.slots[b] = g.slot;
            if (has_ring) {
                for (int64_t i = 0; i < rc; ++i) {
                    h.ring_gather[b * rc + i] = (int32_t) (g.slot * rc + i);
                }
            }
            for (int64_t t = 0; t < Tmax; ++t) {
                h.ent_off[b * Tmax + t] = (float) eb;
            }
            for (int64_t j = 0; j < h.n_pad; ++j) {
                h.ent_gather[b * h.n_pad + j] = (int32_t) (eb + j);
            }
            const auto ci = dsv4_comp_make_inputs(ratio, ncm, g.pos0, g.n, has_ring ? rc : 0, pad_b[b]);
            GGML_ASSERT(ci.nb <= nbm);
            for (int64_t j = 0; j < nbm; ++j) {
                const int64_t jj = b * nbm + j;
                if (j >= ci.nb) {
                    h.write_idx[jj] = eb + ncm;                // the slot's scratch column
                    if (has_ring) {
                        for (int64_t k = 0; k < rows; ++k) {
                            h.gather_idx[jj * rows + k] = (int32_t) (b * rc);   // finite, unmasked, written nowhere
                        }
                    }
                    continue;
                }
                h.write_idx[jj] = eb + ci.write_idx[j];
                h.comp_pos[jj]  = ci.comp_pos[j];
                if (has_ring) {
                    for (int64_t k = 0; k < rows; ++k) {
                        const int32_t g0 = ci.gather_idx[j * rows + k];
                        h.pool_mask[jj * rows + k]  = ci.pool_mask[j * rows + k];
                        h.gather_idx[jj * rows + k] = g0 < rc ? (int32_t) (b * rc + g0) : (int32_t) (rc * B + g.row0 + (g0 - rc));
                    }
                }
            }
            h.ape_idx.insert(h.ape_idx.end(), ci.ape_idx.begin(), ci.ape_idx.end());
            const int64_t nw = (int64_t) ci.ring_idx.size();
            for (int64_t j = 0; j < nwr; ++j) {
                const int64_t jj = j < nw ? j : 0;
                h.ring_src.push_back((int32_t) (rc * B + g.row0 + (g.n - nw + jj)));
                h.ring_dst.push_back(g.slot * rc + ci.ring_idx[jj]);
            }
            if (pad_b[b] > 0) {
                for (int64_t t = 0; t < g.n; ++t) {
                    std::copy(ci.vis_mask.begin() + t * pad_b[b], ci.vis_mask.begin() + (t + 1) * pad_b[b], h.vis_mask.begin() + (b * Tmax + t) * h.n_pad);
                    h.vis_len[(size_t) (b * Tmax + t)] = ci.vis_len[(size_t) t];
                }
            }
        }
        r.cls.push_back(std::move(h));
    }
    return r;
}

// pack the rows of all sequences into the padded layout: x [c, T] -> [c, len(idx)]
static ggml_tensor * dsv4_pack_rows(ggml_context * ctx0, ggml_tensor * x2d, ggml_tensor * idx) {
    return ggml_get_rows(ctx0, ggml_is_contiguous(x2d) ? x2d : ggml_cont(ctx0, x2d), idx);
}

// the compressor of the batched core: every sequence's pooling windows come from [its ring ; the packed rows of the ubatch]; the entry / ring writes go to the flat slabs of the
// slots through host-built row indices. Returns the set_rows result: a flat view [d, (n_comp_max + 1) * n_seq_max] of the entry slab.
static ggml_tensor * build_dsv4_compressor_batched(const dsv4_graph_ctx & g, int il, ggml_tensor * u, dsv4_comp_state * st, const dsv4_batch_class_inputs & ci, bool indexer_branch) {
    ggml_context * ctx0 = g.ctx0;
    const auto & hp = g.model.hparams;
    GGML_ASSERT(il >= 0 && (uint32_t) il < hp.n_layer() + hp.dsv4_n_mtp);
    GGML_ASSERT(st && st->ring && st->out && ci.gather_idx && ci.pool_mask && ci.comp_pos && ci.write_idx && ci.ring_gather && ci.ring_src && ci.ring_dst && ci.ape_idx);
    const dsv4_layer_weights & w = g.model.layers[il].dsv4;
    ggml_tensor * wkv   = indexer_branch ? w.idx_wkv   : w.comp_wkv;
    ggml_tensor * wgate = indexer_branch ? w.idx_wgate : w.comp_wgate;
    ggml_tensor * ape   = indexer_branch ? w.idx_ape   : w.comp_ape;
    ggml_tensor * norm  = indexer_branch ? w.idx_norm  : w.comp_norm;
    GGML_ASSERT(wkv && wgate && ape && norm);
    const int64_t ratio = st->ratio, d = st->head_dim;
    GGML_ASSERT(ratio == 4 || ratio == 128);
    const int64_t coff = ratio == 4 ? 2 : 1, rows = coff * ratio, cd = coff * d;
    const int64_t cap = st->ring->ne[1], S = st->ring->ne[2], nbT = ci.nb;
    GGML_ASSERT(wkv->ne[1] == cd && wgate->ne[1] == cd && ape->ne[0] == cd && ape->ne[1] == ratio && norm->ne[0] == d);
    GGML_ASSERT(st->ring->ne[0] == 2 * cd && cap >= rows && S > 1 && st->out->ne[2] == S && st->out->ne[0] == d && st->out->ne[1] == st->n_comp_max + 1);
    GGML_ASSERT(ci.gather_idx->ne[0] == rows * nbT && ci.pool_mask->ne[0] == rows && ci.pool_mask->ne[1] == nbT && ci.comp_pos->ne[0] == nbT && ci.write_idx->ne[0] == nbT);

    ggml_tensor * ring_flat = ggml_reshape_2d(ctx0, st->ring, 2 * cd, cap * S);
    ggml_tensor * out_flat  = ggml_reshape_2d(ctx0, st->out, d, (st->n_comp_max + 1) * S);
    ggml_tensor * kv    = dsv4_proj(g, wkv, u, indexer_branch);                                                     // [cd, T]
    ggml_tensor * score = ggml_add(ctx0, dsv4_proj(g, wgate, u, indexer_branch), ggml_get_rows(ctx0, ape, ci.ape_idx));   // [cd, T]
    ggml_tensor * X     = ggml_concat(ctx0, ggml_get_rows(ctx0, ring_flat, ci.ring_gather), ggml_concat(ctx0, kv, score, 0), 1);   // [2cd, cap * B + T]
    ggml_tensor * G     = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, X, ci.gather_idx), 2 * cd, rows, nbT);
    ggml_tensor * ent   = dsv4_comp_pool(g, G, ratio, d, nbT, ci.pool_mask, ci.comp_pos, norm, indexer_branch);
    st->written = ggml_set_rows(ctx0, out_flat, ent, ci.write_idx);
    ggml_build_forward_expand(g.gf, st->written);
    ggml_build_forward_expand(g.gf, ggml_set_rows(ctx0, ring_flat, ggml_get_rows(ctx0, X, ci.ring_src), ci.ring_dst));   // ordered after every ring read through X
    return st->written;
}

// the indexer of the batched core: scores [n_pad, Tmax * B] (one batched op, or the plain chain batched over ne2), top-k per padded row (indices local to the sequence)
static ggml_tensor * build_dsv4_indexer_batched(const dsv4_graph_ctx & g, int il, ggml_tensor * u, ggml_tensor * qr, dsv4_comp_state * st, ggml_tensor * pos,
                                                const dsv4_batch_inputs & bi, const dsv4_batch_class_inputs & ci, int64_t n_topk, ggml_tensor ** valid_mask) {
    ggml_context * ctx0 = g.ctx0;
    const auto & hp = g.model.hparams;
    const dsv4_layer_weights & w = g.model.layers[il].dsv4;
    GGML_ASSERT(w.idx_wq_b && w.idx_weights_proj && ci.vis_mask && ci.slots && valid_mask && ci.n_pad > 0 && n_topk > 0);
    const int64_t T = u->ne[1], nh = hp.indexer_n_head, dh = hp.indexer_head_dim, n_pad = ci.n_pad, B = bi.B, Tmax = bi.Tmax, TB = B * Tmax;
    GGML_ASSERT(w.idx_wq_b->ne[1] == nh * dh && w.idx_weights_proj->ne[1] == nh && st->head_dim == dh);

    ggml_tensor * written = build_dsv4_compressor_batched(g, il, u, st, ci, true);

    ggml_tensor * q = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, w.idx_wq_b, qr), dh, nh, T);
    q = dsv4_rope_tail(ctx0, q, pos, (int) hp.n_rot(), dsv4_rope_for(hp, 4), false, (dsv4_fuse_mode(g) & DSV4_FUSE_VIEWS) != 0);
    q = dsv4_hadamard(g, q);
    if (dsv4_act_sim_mode(g) & DSV4_ACT_SIM_FP4) {
        q = ggml_dsv4_actq(ctx0, q, GGML_DSV4_ACTQ_FP4_E2M1, DSV4_FP4_BLOCK, true);
    }
    ggml_tensor * wgt = ggml_scale(ctx0, ggml_mul_mat(ctx0, w.idx_weights_proj, u), 1.0f / std::sqrt((float) dh * (float) nh));   // [nh, T]
    ggml_tensor * qp  = ggml_reshape_4d(ctx0, dsv4_pack_rows(ctx0, ggml_reshape_2d(ctx0, ggml_is_contiguous(q) ? q : ggml_cont(ctx0, q), dh * nh, T), bi.pack_idx), dh, nh, Tmax, B);
    ggml_tensor * wp  = ggml_reshape_3d(ctx0, dsv4_pack_rows(ctx0, wgt, bi.pack_idx), nh, Tmax, B);

    ggml_tensor * sc;
    if (dsv4_fuse_mode(g) & DSV4_FUSE_IDXSCORE) {
        const size_t slab = (size_t) (st->n_comp_max + 1) * written->nb[1];
        ggml_tensor * K = ggml_view_3d(ctx0, written, dh, n_pad, st->out->ne[2], written->nb[1], slab, 0);       // [dh, n_pad, n_seq_max]: the slot's slab, rows from entry 0
        sc = ggml_reshape_2d(ctx0, ggml_dsv4_idx_score_batched(ctx0, K, qp, wp, ggml_reshape_3d(ctx0, ci.vis_mask, n_pad, Tmax, B), ci.slots), n_pad, TB);
    } else {
        ggml_tensor * Kg = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, written, ci.ent_gather), dh, n_pad, B);       // each sequence's entries [dh, n_pad, B]
        sc = ggml_relu(ctx0, ggml_mul_mat(ctx0, Kg, ggml_reshape_3d(ctx0, qp, dh, nh * Tmax, B)));                  // [n_pad, nh * Tmax, B]
        sc = ggml_mul(ctx0, ggml_reshape_4d(ctx0, sc, n_pad, nh, Tmax, B), ggml_reshape_4d(ctx0, wp, 1, nh, Tmax, B));
        sc = ggml_sum_rows(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, sc, 1, 0, 2, 3)));                              // [1, n_pad, Tmax, B]
        sc = ggml_add(ctx0, ggml_reshape_2d(ctx0, sc, n_pad, TB), ci.vis_mask);
    }
    const int64_t k = std::min<int64_t>(n_topk, n_pad);
    ggml_tensor * idx = (dsv4_fuse_mode(g) & DSV4_FUSE_TOPK) ? ggml_dsv4_topk(ctx0, sc, (int) k) : ggml_cont(ctx0, ggml_argsort_top_k(ctx0, sc, (int) k));
    *valid_mask = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, ci.vis_mask, 1, n_pad, TB), idx), k, TB);
    return idx;
}

// sparse attention of the batched core. qp [hd, H, Tmax * B] (sequence-major rows), Kwin [hd, S, B], win_mask [S, Tmax * B]; the compressed part is either dense per sequence
// (Kc [hd, nc, B] with c_mask [nc, Tmax * B]) or gathered per query (Kg [hd, k, Tmax * B] with c_mask [k, Tmax * B]), or absent. Returns [hd, H, Tmax * B].
static ggml_tensor * build_dsv4_sparse_attn_batched(const dsv4_graph_ctx & g, ggml_tensor * qp, ggml_tensor * Kwin, ggml_tensor * win_mask, ggml_tensor * Kc, ggml_tensor * Kg,
                                                    ggml_tensor * c_mask, ggml_tensor * sink, float scale, int64_t Tmax, int64_t B) {
    ggml_context * ctx0 = g.ctx0;
    const int64_t hd = qp->ne[0], H = qp->ne[1], TB = qp->ne[2], S = Kwin->ne[1];
    GGML_ASSERT(TB == Tmax * B && Kwin->ne[0] == hd && Kwin->ne[2] == B && win_mask->ne[0] == S && win_mask->ne[1] == TB && sink->ne[0] == H && !(Kc && Kg));
    ggml_tensor * q3 = ggml_reshape_3d(ctx0, qp, hd, H * Tmax, B);
    auto masked = [&](ggml_tensor * sc, ggml_tensor * mask, int64_t n) {   // sc [n, H * Tmax, B] or [n, H, TB] -> scaled + additive mask, [n, H, Tmax, B]
        return ggml_add(ctx0, ggml_reshape_4d(ctx0, ggml_scale(ctx0, sc, scale), n, H, Tmax, B), ggml_reshape_4d(ctx0, mask, n, 1, Tmax, B));
    };
    ggml_tensor * sw = masked(ggml_mul_mat(ctx0, Kwin, q3), win_mask, S);
    int64_t nc = 0;
    ggml_tensor * sc_c = nullptr;
    if (Kc) {
        nc = Kc->ne[1];
        GGML_ASSERT(c_mask && c_mask->ne[0] == nc && Kc->ne[2] == B);
        sc_c = masked(ggml_mul_mat(ctx0, Kc, q3), c_mask, nc);
    } else if (Kg) {
        nc = Kg->ne[1];
        GGML_ASSERT(c_mask && c_mask->ne[0] == nc && Kg->ne[2] == TB);
        sc_c = masked(ggml_mul_mat(ctx0, Kg, qp), c_mask, nc);
    }
    ggml_tensor * all = sc_c ? ggml_concat(ctx0, sw, sc_c, 0) : sw;
    ggml_tensor * snk = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, sink, 1, H, 1), 1, H, Tmax, B);
    ggml_tensor * p = ggml_soft_max(ctx0, ggml_concat(ctx0, all, snk, 0));                                  // [S + nc + 1, H, Tmax, B]; the sink has no value
    auto slice = [&](int64_t off, int64_t n) { return ggml_cont(ctx0, ggml_view_4d(ctx0, p, n, H, Tmax, B, p->nb[1], p->nb[2], p->nb[3], off * sizeof(float))); };
    ggml_tensor * o = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, Kwin)), ggml_reshape_3d(ctx0, slice(0, S), S, H * Tmax, B));   // [hd, H * Tmax, B]
    if (Kc) {
        o = ggml_add(ctx0, o, ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, Kc)), ggml_reshape_3d(ctx0, slice(S, nc), nc, H * Tmax, B)));
    } else if (Kg) {
        ggml_tensor * oc = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, Kg, 1, 0, 2, 3)), ggml_reshape_3d(ctx0, slice(S, nc), nc, H, TB));   // [hd, H, TB]
        o = ggml_add(ctx0, o, ggml_reshape_3d(ctx0, oc, hd, H * Tmax, B));
    }
    return ggml_reshape_3d(ctx0, o, hd, H, TB);
}

// The whole attention core of a layer for the batched ubatch: q [hd, H, T] and kv [hd, T] (RoPE applied, packed rows), u [n_embd, T], qr [q_lora, T]. Returns o [hd, H, T] in
// packed row order. Window keys, compressor, indexer and sparse attention run on the padded [.., Tmax, B] layout; everything is read / written through host-built row indices of the
// flat slot slabs, so the node count is the same for any number of sequences.
static ggml_tensor * build_dsv4_attn_core_batched(const dsv4_graph_ctx & g, int il, uint32_t ratio, ggml_tensor * u, ggml_tensor * qr, ggml_tensor * q, ggml_tensor * kv,
                                                  dsv4_attn_state * st, const dsv4_layer_weights & w, int64_t hd, int64_t H,
                                                  dsv4_v41_shared_attn * shared = nullptr) {
    ggml_context * ctx0 = g.ctx0;
    const auto & hp = g.model.hparams;
    const dsv4_batch_inputs & bi = *st->batch;
    const int64_t T = u->ne[1], B = bi.B, Tmax = bi.Tmax, TB = B * Tmax, W = st->n_window, S = st->win_kv->ne[2];
    GGML_ASSERT(S > 1 && st->win_kv->ne[1] == W && bi.pack_idx->ne[0] == TB && bi.unpack_idx->ne[0] == T);
    ggml_tensor * qp   = ggml_reshape_3d(ctx0, dsv4_pack_rows(ctx0, ggml_reshape_2d(ctx0, ggml_is_contiguous(q) ? q : ggml_cont(ctx0, q), hd * H, T), bi.pack_idx), hd, H, TB);
    ggml_tensor * kv_p = ggml_reshape_3d(ctx0, dsv4_pack_rows(ctx0, kv, bi.pack_idx), hd, Tmax, B);
    ggml_tensor * win_flat = ggml_reshape_2d(ctx0, st->win_kv, hd, W * S);
    ggml_tensor * ring_g   = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, win_flat, bi.win_gather), hd, W, B);
    ggml_tensor * K = ggml_concat(ctx0, ring_g, kv_p, 1);                                                    // [hd, W + Tmax, B]

    ggml_tensor * Kc = nullptr, * Kg = nullptr, * c_mask = nullptr;
    if (ratio != 0) {
        const dsv4_batch_class_inputs & ci = bi.cls[dsv4_ratio_slot(ratio)];
        if (hp.dsv4_v41) {
            GGML_ASSERT(shared != nullptr);
            auto & sh = shared->at((size_t) dsv4_ratio_slot(ratio));
            const bool strided_views = (dsv4_fuse_mode(g) & DSV4_FUSE_VIEWS) != 0;
            const dsv4_rope rope = dsv4_rope_for(hp, ratio);
            const int sim = dsv4_act_sim_mode(g);
            if (hp.dsv4_is_kv_source((uint32_t) il)) {
                GGML_ASSERT(st->comp.ratio == (int64_t) ratio && st->comp.out && w.comp_wkv && w.comp_norm);
                const int64_t nbT = ci.nb;
                ggml_tensor * latent = nullptr;
                if (ratio == 1) {
                    ggml_tensor * u_p = dsv4_pack_rows(ctx0, u, bi.pack_idx); // [n_embd, TB]
                    latent = build_dsv4_norm(g, dsv4_mm(g, w.comp_wkv, u_p), w.comp_norm);
                } else {
                    GGML_ASSERT(ratio == 2 && st->comp.ring && w.comp_wgate);
                    const int64_t cap = st->comp.ring->ne[1];
                    ggml_tensor * ring_flat = ggml_reshape_2d(ctx0, st->comp.ring, 2 * hd, cap * S);
                    ggml_tensor * kv_c = dsv4_mm(g, w.comp_wkv, u);
                    ggml_tensor * sc_c = dsv4_mm(g, w.comp_wgate, u);
                    ggml_tensor * Xc   = ggml_concat(ctx0, ggml_get_rows(ctx0, ring_flat, ci.ring_gather), ggml_concat(ctx0, kv_c, sc_c, 0), 1);
                    ggml_tensor * G    = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, Xc, ci.gather_idx), 2 * hd, 2, nbT);
                    latent = dsv4_v41_comp_pool_pre_rope(g, G, 2, hd, nbT, ci.pool_mask, w.comp_norm);
                    ggml_build_forward_expand(g.gf, ggml_set_rows(ctx0, ring_flat, ggml_get_rows(ctx0, Xc, ci.ring_src), ci.ring_dst));
                }
                sh.index_k = nullptr;
                if (hp.dsv4_is_index_source((uint32_t) il) && w.idx_wk && w.idx_k_norm) {
                    GGML_ASSERT(st->idx.out);
                    const int64_t idx_dh = hp.indexer_head_dim;
                    ggml_tensor * idx_out_flat = ggml_reshape_2d(ctx0, st->idx.out, idx_dh, (st->idx.n_comp_max + 1) * S);
                    ggml_tensor * ik = build_dsv4_norm(g, ggml_mul_mat(ctx0, w.idx_wk, latent), w.idx_k_norm);
                    ik = ggml_reshape_2d(ctx0, dsv4_rope_tail(ctx0, ggml_reshape_3d(ctx0, ik, idx_dh, 1, nbT), ci.comp_pos, (int) hp.n_rot(), rope, false, strided_views), idx_dh, nbT);
                    if (sim & DSV4_ACT_SIM_FP4) {
                        ik = ggml_dsv4_actq(ctx0, ik, GGML_DSV4_ACTQ_FP4_E2M1, (int) std::gcd<int64_t, int64_t>(idx_dh, 32), true);
                    }
                    st->idx.written = ggml_set_rows(ctx0, idx_out_flat, ik, ci.write_idx);
                    ggml_build_forward_expand(g.gf, st->idx.written);
                    sh.index_k   = st->idx.written;
                    sh.idx_n_max = st->idx.n_comp_max;
                }
                ggml_tensor * comp_out_flat = ggml_reshape_2d(ctx0, st->comp.out, hd, (st->comp.n_comp_max + 1) * S);
                ggml_tensor * ck = ggml_reshape_2d(ctx0, dsv4_rope_tail(ctx0, ggml_reshape_3d(ctx0, latent, hd, 1, nbT), ci.comp_pos, (int) hp.n_rot(), rope, false, strided_views), hd, nbT);
                if (sim & DSV4_ACT_SIM_FP4) {
                    ck = ggml_dsv4_actq(ctx0, ck, GGML_DSV4_ACTQ_FP4_E2M1, (int) std::gcd<int64_t, int64_t>(hd, 16), true);
                }
                st->comp.written = ggml_set_rows(ctx0, comp_out_flat, ck, ci.write_idx);
                ggml_build_forward_expand(g.gf, st->comp.written);
                sh.compress_kv = st->comp.written;
            }
            if (ci.n_pad > 0) {
                if (hp.dsv4_is_index_source((uint32_t) il)) {
                    GGML_ASSERT(w.idx_wq_b && w.idx_weights_proj && sh.index_k && ci.vis_mask && ci.slots && st->n_topk > 0);
                    const int64_t nh = hp.indexer_n_head, dh = hp.indexer_head_dim, n_pad = ci.n_pad;
                    ggml_tensor * qi = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, w.idx_wq_b, qr), dh, nh, T);
                    qi = dsv4_rope_tail(ctx0, qi, st->pos, (int) hp.n_rot(), rope, false, strided_views);
                    if (sim & DSV4_ACT_SIM_FP4) {
                        qi = ggml_dsv4_actq(ctx0, qi, GGML_DSV4_ACTQ_FP4_E2M1, (int) std::gcd<int64_t, int64_t>(dh, 32), true);
                    }
                    ggml_tensor * wgt = ggml_scale(ctx0, ggml_mul_mat(ctx0, w.idx_weights_proj, u), 1.0f / std::sqrt((float) dh * (float) nh));
                    ggml_tensor * qip = ggml_reshape_4d(ctx0, dsv4_pack_rows(ctx0, ggml_reshape_2d(ctx0, ggml_is_contiguous(qi) ? qi : ggml_cont(ctx0, qi), dh * nh, T), bi.pack_idx), dh, nh, Tmax, B);
                    ggml_tensor * wp  = ggml_reshape_3d(ctx0, dsv4_pack_rows(ctx0, wgt, bi.pack_idx), nh, Tmax, B);
                    ggml_tensor * sc;
                    if (dsv4_fuse_mode(g) & DSV4_FUSE_IDXSCORE) {
                        const size_t slab = (size_t) (sh.idx_n_max + 1) * sh.index_k->nb[1];
                        ggml_tensor * Ki = ggml_view_3d(ctx0, sh.index_k, dh, n_pad, S, sh.index_k->nb[1], slab, 0);
                        sc = ggml_reshape_2d(ctx0, ggml_dsv4_idx_score_batched(ctx0, Ki, qip, wp, ggml_reshape_3d(ctx0, ci.vis_mask, n_pad, Tmax, B), ci.slots), n_pad, TB);
                    } else {
                        ggml_tensor * Kg_i = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, sh.index_k, ci.ent_gather), dh, n_pad, B);
                        sc = ggml_relu(ctx0, ggml_mul_mat(ctx0, Kg_i, ggml_reshape_3d(ctx0, qip, dh, nh * Tmax, B)));
                        sc = ggml_mul(ctx0, ggml_reshape_4d(ctx0, sc, n_pad, nh, Tmax, B), ggml_reshape_4d(ctx0, wp, 1, nh, Tmax, B));
                        sc = ggml_sum_rows(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, sc, 1, 0, 2, 3)));
                        sc = ggml_add(ctx0, ggml_reshape_2d(ctx0, sc, n_pad, TB), ci.vis_mask);
                    }
                    if (il == hp.dsv4_candidate_source_layer && hp.dsv4_candidate_topk_blocks > 0 && hp.dsv4_candidate_block_size > 0) {
                        GGML_ASSERT(ci.vis_len);
                        sh.candidates = dsv4_select_candidate_blocks(ctx0, sc, ci.vis_len, (int32_t) hp.dsv4_candidate_topk_blocks, (int32_t) hp.dsv4_candidate_block_size);
                        sh.cand_ratio = ratio;
                    } else if (hp.dsv4_candidate_source_layer >= 0 && hp.dsv4_candidate_source_layer < il && sh.candidates && sh.cand_ratio == ratio && sh.candidates->ne[0] == n_pad) {
                        sc = ggml_add(ctx0, sc, sh.candidates);
                    }
                    const int64_t k = std::min<int64_t>(st->n_topk, n_pad);
                    ggml_tensor * idx = (dsv4_fuse_mode(g) & DSV4_FUSE_TOPK) ? ggml_dsv4_topk(ctx0, sc, (int) k) : ggml_cont(ctx0, ggml_argsort_top_k(ctx0, sc, (int) k));
                    sh.topk_idxs = idx;
                    sh.topk_mask = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, ci.vis_mask, 1, n_pad, TB), idx), k, TB);
                }
                GGML_ASSERT(sh.compress_kv && sh.topk_idxs && sh.topk_mask);
                const int64_t k = sh.topk_idxs->ne[0];
                ggml_tensor * idx_f = ggml_add(ctx0, ggml_cast(ctx0, sh.topk_idxs, GGML_TYPE_F32), ci.ent_off);
                ggml_tensor * flat  = ggml_reshape_1d(ctx0, ggml_cast(ctx0, idx_f, GGML_TYPE_I32), k * TB);
                Kg = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, sh.compress_kv, flat), hd, k, TB);
                c_mask = sh.topk_mask;
            } else if (hp.dsv4_is_index_source((uint32_t) il)) {
                sh.topk_idxs = nullptr;
                sh.topk_mask = nullptr;
                if (il == hp.dsv4_candidate_source_layer) {
                    sh.candidates = nullptr;
                }
            }
        } else {
            GGML_ASSERT(st->comp.ratio == (int64_t) ratio);
            ggml_tensor * written = build_dsv4_compressor_batched(g, il, u, &st->comp, ci, false);
            if (ratio == 4 && ci.n_pad == 0) {
                build_dsv4_compressor_batched(g, il, u, &st->idx, ci, true);   // nothing complete yet: the indexer's compressor still takes these tokens
            }
            if (ci.n_pad > 0) {
                if (ratio == 4) {
                    GGML_ASSERT(st->n_topk > 0);
                    ggml_tensor * idx = build_dsv4_indexer_batched(g, il, u, qr, &st->idx, st->pos, bi, ci, st->n_topk, &c_mask);   // I32 [k, TB], local to the sequence
                    const int64_t k = idx->ne[0];
                    // slab row = slot * (n_comp_max + 1) + local entry; the add runs in float32 (exact for the row counts here), the graph has no integer add
                    ggml_tensor * idx_f = ggml_add(ctx0, ggml_cast(ctx0, idx, GGML_TYPE_F32), ci.ent_off);
                    ggml_tensor * flat  = ggml_reshape_1d(ctx0, ggml_cast(ctx0, idx_f, GGML_TYPE_I32), k * TB);
                    Kg = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, written, flat), hd, k, TB);
                } else {
                    Kc = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, written, ci.ent_gather), hd, ci.n_pad, B);
                    c_mask = ci.vis_mask;
                }
            }
        }
    }
    ggml_tensor * o = build_dsv4_sparse_attn_batched(g, qp, K, bi.win_mask, Kc, Kg, c_mask, w.attn_sink, 1.0f / std::sqrt((float) hd), Tmax, B);   // [hd, H, TB]
    // the ring write of every sequence's last min(Tmax, W) rows into ITS slot; its source is cut from K (the only reader of the rings)
    ggml_tensor * K_flat = ggml_reshape_2d(ctx0, K, hd, (W + Tmax) * B);
    ggml_build_forward_expand(g.gf, ggml_set_rows(ctx0, win_flat, ggml_get_rows(ctx0, K_flat, bi.win_src), bi.win_dst));
    return ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, o, hd * H, TB), bi.unpack_idx), hd, H, T);
}

// Several sequences in one ubatch (Task 25A, design build task B3): q / kv / the projections run on the packed rows of all sequences; the attention core (window keys, compressor,
// indexer, sparse attention, ring writes) is unrolled per sequence on its row slice and its slot of the persistent tensors, and the per-sequence outputs are concatenated back
// along the row axis before the (row-wise) inverse RoPE, wo_a and wo_b. A sequence never reads another sequence's rows, entries or ring, so its output is independent of the
// others (the leak test); with one group covering all rows this builds the same nodes as the single-sequence builder.
static ggml_tensor * build_dsv4_attn_layer_groups(const dsv4_graph_ctx & g, int il, ggml_tensor * u, dsv4_attn_state * st,
                                                  dsv4_v41_shared_attn * shared = nullptr) {
    ggml_context * ctx0 = g.ctx0;
    const auto & hp = g.model.hparams;
    GGML_ASSERT(il >= 0 && (uint32_t) il < hp.n_layer() + hp.dsv4_n_mtp);
    const uint32_t ratio = (uint32_t) il < hp.n_layer() ? hp.compress_ratio(il) : hp.dsv4_mtp_ratio[il - hp.n_layer()];
    GGML_ASSERT(hp.dsv4_v41 ? (ratio == 0 || ratio == 1 || ratio == 2) : (ratio == 0 || ratio == 4 || ratio == 128));
    GGML_ASSERT(st && st->win_kv && st->pos && st->neg_pos && (!st->groups.empty() || st->batch));
    const dsv4_layer_weights & w = g.model.layers[il].dsv4;
    st->dbg_topk = nullptr;
    GGML_ASSERT(w.wq_a && w.q_a_norm && w.wq_b && w.wkv && w.kv_norm && w.attn_sink && w.wo_a && w.wo_b);

    const int64_t hd = w.wkv->ne[1];
    const int64_t H  = w.attn_sink->ne[0];
    const int64_t T  = u->ne[1];
    const int64_t G  = hp.tp_dsv4_o_groups();
    GGML_ASSERT((hp.tp_n_head_local == 0 || (int64_t) hp.tp_n_head_local == H) && "deepseek4 TP: attn_sink slice != hparams.tp_n_head_local");
    GGML_ASSERT((hp.tp_n_group_local == 0 || H * (int64_t) hp.dsv4_o_groups == (int64_t) hp.n_head() * G) && "deepseek4 TP: heads per o-group differ from the full model");
    const int64_t rd = hp.n_rot();
    const int64_t W  = st->n_window;
    const int64_t olr = w.wo_a->ne[1] / G;
    GGML_ASSERT(G > 0 && H % G == 0 && rd > 0 && rd < hd && rd % 2 == 0);
    GGML_ASSERT(w.wq_b->ne[1] == H * hd && w.wo_a->ne[0] == hd * (H / G) && w.wo_a->ne[1] == G * olr);
    GGML_ASSERT(st->win_kv->ne[0] == hd && st->win_kv->ne[1] == W && st->win_kv->type == GGML_TYPE_F32 && st->pos->ne[0] == T);
    const dsv4_rope rope = dsv4_rope_for(hp, ratio);

    ggml_tensor * qr = build_dsv4_norm(g, dsv4_mm(g, w.wq_a, u), w.q_a_norm);
    ggml_tensor * q = ggml_reshape_3d(ctx0, dsv4_mm(g, w.wq_b, qr), hd, H, T);
    if (!hp.dsv4_v41) {
        q = ggml_rms_norm(ctx0, q, hp.f_norm_rms_eps);
    }
    const bool strided_views = (dsv4_fuse_mode(g) & DSV4_FUSE_VIEWS) != 0;
    q = dsv4_rope_tail(ctx0, q, st->pos, (int) rd, rope, false, strided_views);
    ggml_tensor * kv = build_dsv4_norm(g, dsv4_mm(g, w.wkv, u), w.kv_norm);
    if (hp.dsv4_v41) {
        kv = ggml_reshape_2d(ctx0, dsv4_rope_tail(ctx0, ggml_reshape_3d(ctx0, kv, hd, 1, T), st->pos, (int) rd, rope, false, strided_views), hd, T);
        if (dsv4_act_sim_mode(g) & DSV4_ACT_SIM_FP8) {
            kv = ggml_dsv4_actq(ctx0, kv, GGML_DSV4_ACTQ_FP8_E4M3, (int) std::gcd<int64_t, int64_t>(hd, 32), true);
        }
    } else {
        kv = ggml_reshape_2d(ctx0, dsv4_rope_tail(ctx0, ggml_reshape_3d(ctx0, kv, hd, 1, T), st->pos, (int) rd, rope, (dsv4_act_sim_mode(g) & DSV4_ACT_SIM_FP8) != 0, strided_views), hd, T);
    }

    // the rows [row0, row0 + n) of a tensor whose dimension `dim` (0..2) is the row axis (the tensor itself when they are all of it)
    auto rows_of = [&](ggml_tensor * t, int dim, int64_t row0, int64_t n) -> ggml_tensor * {
        GGML_ASSERT(t->ne[dim] == T && dim <= 2);
        if (row0 == 0 && n == T) {
            return t;
        }
        switch (dim) {
            case 0:  return ggml_view_1d(ctx0, t, n, row0 * t->nb[0]);
            case 1:  return ggml_view_2d(ctx0, t, t->ne[0], n, t->nb[1], row0 * t->nb[1]);
            default: return ggml_view_3d(ctx0, t, t->ne[0], t->ne[1], n, t->nb[1], t->nb[2], row0 * t->nb[2]);
        }
    };
    // the slab of one slot of a persistent tensor (the tensor itself for a one-slot memory)
    auto slot_of = [&](ggml_tensor * t, int32_t slot) -> ggml_tensor * {
        if (t->ne[2] > 1) {
            return ggml_view_2d(ctx0, t, t->ne[0], t->ne[1], t->nb[1], (size_t) slot * t->nb[2]);
        }
        GGML_ASSERT(slot == 0);
        return t;
    };
    auto slot_comp = [&](const dsv4_comp_state & c, int32_t slot) {
        dsv4_comp_state r = c;
        r.ring = c.ring ? slot_of(c.ring, slot) : nullptr;
        r.out  = c.out  ? slot_of(c.out,  slot) : nullptr;
        r.written = nullptr;
        return r;
    };

    ggml_tensor * o = nullptr;
    if (st->batch) {
        o = build_dsv4_attn_core_batched(g, il, ratio, u, qr, q, kv, st, w, hd, H, shared);
    }
    for (size_t gi_idx = 0; gi_idx < st->groups.size(); ++gi_idx) {
        const auto & gr = st->groups[gi_idx];
        ggml_tensor * q_g  = rows_of(q, 2, gr.row0, gr.n);
        ggml_tensor * kv_g = rows_of(kv, 1, gr.row0, gr.n);
        ggml_tensor * u_g  = rows_of(u, 1, gr.row0, gr.n);
        ggml_tensor * win  = slot_of(st->win_kv, gr.slot);
        GGML_ASSERT(gr.mask->ne[0] == W + gr.n && gr.mask->ne[1] == gr.n && gr.ring_idx->ne[0] == std::min(gr.n, W));
        ggml_tensor * K_g = ggml_concat(ctx0, win, kv_g, 1);                                       // [hd, W + n]
        ggml_tensor * Kc = nullptr, * c_idx = nullptr, * c_mask = nullptr;
        if (ratio != 0) {
            dsv4_comp_inputs in = gr.comp_in;
            in.pos = rows_of(st->pos, 0, gr.row0, gr.n);
            if (hp.dsv4_v41) {
                GGML_ASSERT(shared != nullptr);
                auto & sh = shared->at(gi_idx * 2u + (size_t) dsv4_ratio_slot(ratio));
                if (hp.dsv4_is_kv_source((uint32_t) il)) {
                    dsv4_comp_state comp = slot_comp(st->comp, gr.slot);
                    dsv4_comp_state idx  = st->idx.out ? slot_comp(st->idx, gr.slot) : st->idx;
                    dsv4_v41_kv_source_step(g, il, ratio, u_g, &comp, &idx, in, sh);
                }
                if (in.n_vis > 0) {
                    Kc = sh.compress_kv;
                    if (hp.dsv4_is_index_source((uint32_t) il)) {
                        GGML_ASSERT(st->n_topk > 0);
                        c_idx = dsv4_v41_indexer_select(g, il, ratio, u_g, rows_of(qr, 1, gr.row0, gr.n), in, st->n_topk, sh, &c_mask);
                        if (st->groups.size() == 1) {
                            st->dbg_topk = c_idx;
                        }
                    } else {
                        c_idx  = sh.topk_idxs;
                        c_mask = sh.topk_mask;
                    }
                } else if (hp.dsv4_is_index_source((uint32_t) il)) {
                    sh.topk_idxs = nullptr;
                    sh.topk_mask = nullptr;
                    if (il == hp.dsv4_candidate_source_layer) {
                        sh.candidates = nullptr;
                    }
                }
            } else {
                dsv4_comp_state comp = slot_comp(st->comp, gr.slot), idx = st->idx.ring ? slot_comp(st->idx, gr.slot) : st->idx;   // ratio 128 has no indexer
                GGML_ASSERT(comp.ratio == (int64_t) ratio && ((in.vis_mask != nullptr) == (in.n_vis > 0)));
                ggml_tensor * written = build_dsv4_compressor(g, il, u_g, &comp, in, false);
                if (ratio == 4 && in.n_vis == 0) {
                    build_dsv4_compressor(g, il, u_g, &idx, in, true);
                }
                if (in.n_vis > 0) {
                    Kc = ggml_view_2d(ctx0, written, hd, in.n_vis, written->nb[1], 0);
                    if (ratio == 4) {
                        GGML_ASSERT(st->n_topk > 0);
                        c_idx = build_dsv4_indexer(g, il, u_g, rows_of(qr, 1, gr.row0, gr.n), &idx, in, st->n_topk, &c_mask);
                        if (st->groups.size() == 1) {
                            st->dbg_topk = c_idx;
                        }
                    } else {
                        c_mask = in.vis_mask;
                    }
                }
            }
        }
        ggml_tensor * o_g = build_dsv4_sparse_attn(g, q_g, K_g, gr.mask, Kc, c_idx, c_mask, w.attn_sink, 1.0f / std::sqrt((float) hd));   // [hd, H, n]
        o = o ? ggml_concat(ctx0, o, o_g, 2) : o_g;
        // the ring write of this sequence's last min(n, W) tokens into ITS slot; its source is cut from K_g (the only reader of the slot's ring)
        const int64_t nw = std::min(gr.n, W);
        ggml_tensor * src = ggml_cont(ctx0, ggml_view_2d(ctx0, K_g, hd, nw, K_g->nb[1], (W + gr.n - nw) * K_g->nb[1]));
        ggml_build_forward_expand(g.gf, ggml_set_rows(ctx0, win, src, gr.ring_idx));
    }
    o = dsv4_rope_tail(ctx0, o, st->neg_pos, (int) rd, rope, false, strided_views);                                                           // inverse RoPE

    ggml_tensor * o3 = ggml_reshape_3d(ctx0, o, hd * (H / G), G, T);
    if (hp.dsv4_v41 && (dsv4_act_sim_mode(g) & DSV4_ACT_SIM_FP8)) {
        o3 = ggml_dsv4_actq(ctx0, o3, GGML_DSV4_ACTQ_FP8_E4M3, (int) std::gcd<int64_t, int64_t>(hd * (H / G), 32), true);
    }
    ggml_tensor * og = ggml_cont(ctx0, ggml_permute(ctx0, o3, 0, 2, 1, 3));                                                 // [in, T, G]
    ggml_tensor * wa = ggml_view_3d(ctx0, w.wo_a, w.wo_a->ne[0], olr, G, w.wo_a->nb[1], w.wo_a->nb[1] * olr, 0);          // [in, olr, G]
    ggml_tensor * oa = ggml_cont(ctx0, ggml_permute(ctx0, build_dsv4_grouped_wo_a(g, wa, og), 0, 2, 1, 3));              // [olr, G, T]
    ggml_tensor * out = dsv4_mm(g, w.wo_b, ggml_reshape_2d(ctx0, oa, G * olr, T));
    ggml_build_forward_expand(g.gf, out);
    return out;
}

ggml_tensor * build_dsv4_attn_layer(const dsv4_graph_ctx & g, int il, ggml_tensor * u, dsv4_attn_state * st, dsv4_v41_shared_attn * shared) {
    if (st && (!st->groups.empty() || st->batch)) {
        return build_dsv4_attn_layer_groups(g, il, u, st, shared);
    }
    ggml_context * ctx0 = g.ctx0;
    const auto & hp = g.model.hparams;
    // stage blocks (mtp / DSpark, Task 16) live at il >= n_layer and reuse this builder
    GGML_ASSERT(il >= 0 && (uint32_t) il < hp.n_layer() + hp.dsv4_n_mtp);
    const uint32_t ratio = (uint32_t) il < hp.n_layer() ? hp.compress_ratio(il) : hp.dsv4_mtp_ratio[il - hp.n_layer()];
    GGML_ASSERT(hp.dsv4_v41 ? (ratio == 0 || ratio == 1 || ratio == 2) : (ratio == 0 || ratio == 4 || ratio == 128));
    const bool train = g.training;   // stateless: no ring, the keys are the ubatch's own rows
    GGML_ASSERT(st && st->pos && st->neg_pos && st->mask && (train || (st->win_kv && st->ring_idx)));
    GGML_ASSERT(!train || (st->groups.empty() && !st->batch && !st->win_kv));
    const dsv4_layer_weights & w = g.model.layers[il].dsv4;
    st->dbg_topk = nullptr;
    GGML_ASSERT(w.wq_a && w.q_a_norm && w.wq_b && w.wkv && w.kv_norm && w.attn_sink && w.wo_a && w.wo_b);

    const int64_t hd = w.wkv->ne[1];
    const int64_t H  = w.attn_sink->ne[0];
    const int64_t T  = u->ne[1];
    // TP: H (attn_sink / wq_b), G (wo_a / wo_b) are this rank's slice; the head -> group map (H / G heads per group) is the full model's
    const int64_t G  = hp.tp_dsv4_o_groups();
    GGML_ASSERT((hp.tp_n_head_local == 0 || (int64_t) hp.tp_n_head_local == H) && "deepseek4 TP: attn_sink slice != hparams.tp_n_head_local");
    GGML_ASSERT((hp.tp_n_group_local == 0 || H * (int64_t) hp.dsv4_o_groups == (int64_t) hp.n_head() * G) && "deepseek4 TP: heads per o-group differ from the full model");
    const int64_t rd = hp.n_rot();
    const int64_t W  = train ? 0 : st->n_window;
    const int64_t S  = W + T;
    const int64_t olr = w.wo_a->ne[1] / G;
    GGML_ASSERT(G > 0 && H % G == 0 && rd > 0 && rd < hd && rd % 2 == 0);
    GGML_ASSERT(w.wq_b->ne[1] == H * hd && w.wo_a->ne[0] == hd * (H / G) && w.wo_a->ne[1] == G * olr);
    GGML_ASSERT(train || (st->win_kv->ne[0] == hd && st->win_kv->ne[1] == W && st->win_kv->type == GGML_TYPE_F32));
    GGML_ASSERT(st->mask->ne[0] == S && st->mask->ne[1] == T && st->pos->ne[0] == T);
    GGML_ASSERT(train || st->ring_idx->ne[0] == std::min(T, W));
    const dsv4_rope rope = dsv4_rope_for(hp, ratio);

    // q: wq_b(q_norm(wq_a u)), per-head RMS without weight (V4.0 only; omitted in V4.1), RoPE on the last rd dims.
    ggml_tensor * qr = build_dsv4_norm(g, dsv4_mm(g, w.wq_a, u), w.q_a_norm);
    ggml_tensor * q = ggml_reshape_3d(ctx0, dsv4_mm(g, w.wq_b, dsv4_tp_enter(g, qr, il, 0)), hd, H, T);
    if (!hp.dsv4_v41) {
        q = ggml_rms_norm(ctx0, q, hp.f_norm_rms_eps);
    }
    const bool strided_views = (dsv4_fuse_mode(g) & DSV4_FUSE_VIEWS) != 0;
    q = dsv4_rope_tail(ctx0, q, st->pos, (int) rd, rope, false, strided_views);

    // the single KV head: kv_norm(wkv u), RoPE on the last rd dims; K == V
    ggml_tensor * kv = build_dsv4_norm(g, dsv4_mm(g, w.wkv, u), w.kv_norm);
    if (hp.dsv4_v41) {
        kv = ggml_reshape_2d(ctx0, dsv4_rope_tail(ctx0, ggml_reshape_3d(ctx0, kv, hd, 1, T), st->pos, (int) rd, rope, false, strided_views), hd, T);
        if (dsv4_act_sim_mode(g) & DSV4_ACT_SIM_FP8) {
            kv = ggml_dsv4_actq(ctx0, kv, GGML_DSV4_ACTQ_FP8_E4M3, (int) std::gcd<int64_t, int64_t>(hd, 32), true);
        }
    } else {
        // model.py:508-512: the nope dims get the fp8 simulation before the entry enters the window cache and the attention (the ring then holds quantized rows)
        kv = ggml_reshape_2d(ctx0, dsv4_rope_tail(ctx0, ggml_reshape_3d(ctx0, kv, hd, 1, T), st->pos, (int) rd, rope, (dsv4_act_sim_mode(g) & DSV4_ACT_SIM_FP8) != 0, strided_views), hd, T);
    }

    // window keys: [ring ; ubatch] (training: the ubatch's rows alone, the sequence starts at position 0)
    ggml_tensor * K = train ? kv : ggml_concat(ctx0, st->win_kv, kv, 1);                       // [hd, S]
    K = dsv4_tp_enter(g, K, il, 1);   // the single KV head is replicated, every rank's heads read it

    // compressed entries. Both paths read the entries through the set_rows result of this graph's own write, so the read
    // is ordered after the write by data dependency (entries completed inside this ubatch are visible to the queries after them).
    ggml_tensor * Kc = nullptr, * c_idx = nullptr, * c_mask = nullptr;
    if (train) {
        // the entries are tensors of this graph (no persistent array): the n / ratio complete blocks, pooled straight from the rows of u
        if (ratio != 0 && st->comp_in.n_vis > 0) {
            st->comp_in.pos = st->pos;
            Kc = build_dsv4_compressor_train(g, il, u, ratio, st->comp_in, false);                // [hd, n_vis]
            if (ratio == 4) {
                GGML_ASSERT(st->n_topk > 0);
                // the indexer's selection is discrete: no gradient flows through it (its scores are built the same way, they are just never differentiated into)
                ggml_tensor * ik = build_dsv4_compressor_train(g, il, u, 4, st->comp_in, true);   // [index_head_dim, n_vis]
                c_idx = dsv4_indexer_select(g, il, u, qr, ik, st->comp_in, st->n_topk, &c_mask, nullptr);
            } else {
                c_mask = st->comp_in.vis_mask;
            }
        }
    } else if (ratio != 0) {
        if (hp.dsv4_v41) {
            GGML_ASSERT(shared != nullptr);
            auto & sh = shared->at((size_t) dsv4_ratio_slot(ratio));
            st->comp_in.pos = st->pos;
            if (hp.dsv4_is_kv_source((uint32_t) il)) {
                dsv4_v41_kv_source_step(g, il, ratio, u, &st->comp, &st->idx, st->comp_in, sh);
            }
            if (st->comp_in.n_vis > 0) {
                Kc = sh.compress_kv;
                if (hp.dsv4_is_index_source((uint32_t) il)) {
                    GGML_ASSERT(st->n_topk > 0);
                    c_idx = dsv4_v41_indexer_select(g, il, ratio, u, qr, st->comp_in, st->n_topk, sh, &c_mask);
                    st->dbg_topk = c_idx;
                } else {
                    c_idx  = sh.topk_idxs;
                    c_mask = sh.topk_mask;
                }
            } else if (hp.dsv4_is_index_source((uint32_t) il)) {
                sh.topk_idxs = nullptr;
                sh.topk_mask = nullptr;
                if (il == hp.dsv4_candidate_source_layer) {
                    sh.candidates = nullptr;
                }
            }
        } else {
            GGML_ASSERT(st->comp.ratio == (int64_t) ratio && ((st->comp_in.vis_mask != nullptr) == (st->comp_in.n_vis > 0)));
            st->comp_in.pos = st->pos;
            ggml_tensor * written = build_dsv4_compressor(g, il, u, &st->comp, st->comp_in, false);
            if (ratio == 4 && st->comp_in.n_vis == 0) {
                // nothing complete yet: the indexer's compressor still has to take these tokens into its state
                build_dsv4_compressor(g, il, u, &st->idx, st->comp_in, true);
            }
            if (st->comp_in.n_vis > 0) {
                Kc = ggml_view_2d(ctx0, written, hd, st->comp_in.n_vis, written->nb[1], 0);
                if (ratio == 4) {
                    GGML_ASSERT(st->n_topk > 0);
                    c_idx = build_dsv4_indexer(g, il, u, qr, &st->idx, st->comp_in, st->n_topk, &c_mask);
                    st->dbg_topk = c_idx;
                } else {
                    c_mask = st->comp_in.vis_mask;   // every complete entry is visible
                }
            }
        }
    }

    Kc = dsv4_tp_enter(g, Kc, il, 2);   // the compressed entries too (replicated, read by every rank's heads); c_idx / c_mask are discrete
    ggml_tensor * o = build_dsv4_sparse_attn(g, q, K, st->mask, Kc, c_idx, c_mask, w.attn_sink, 1.0f / std::sqrt((float) hd));    // [hd, H, T]
    o = dsv4_rope_tail(ctx0, o, st->neg_pos, (int) rd, rope, false, strided_views);                                                                      // inverse RoPE

    // grouped wo_a: head h belongs to group h / (H / G), group g uses rows [g * olr, (g + 1) * olr) of wo_a; then wo_b
    ggml_tensor * o3 = ggml_reshape_3d(ctx0, o, hd * (H / G), G, T);
    if (hp.dsv4_v41 && (dsv4_act_sim_mode(g) & DSV4_ACT_SIM_FP8)) {
        o3 = ggml_dsv4_actq(ctx0, o3, GGML_DSV4_ACTQ_FP8_E4M3, (int) std::gcd<int64_t, int64_t>(hd * (H / G), 32), true);
    }
    ggml_tensor * og = ggml_cont(ctx0, ggml_permute(ctx0, o3, 0, 2, 1, 3));                                                 // [in, T, G]
    ggml_tensor * wa = ggml_view_3d(ctx0, w.wo_a, w.wo_a->ne[0], olr, G, w.wo_a->nb[1], w.wo_a->nb[1] * olr, 0);          // [in, olr, G]
    ggml_tensor * oa = ggml_cont(ctx0, ggml_permute(ctx0, build_dsv4_grouped_wo_a(g, wa, og), 0, 2, 1, 3));              // [olr, G, T]
    ggml_tensor * out = dsv4_mm(g, w.wo_b, ggml_reshape_2d(ctx0, oa, G * olr, T));

    // ring write: the last min(T, W) tokens go to their slots (ordered after the reads through its data dependency on K)
    ggml_build_forward_expand(g.gf, out);
    if (train) {
        return out;   // nothing persists between training steps
    }
    const int64_t nw = std::min(T, W);
    // the write source is cut from K (= concat(ring, kv)), the only ring reader: the write cannot be scheduled before every ring read,
    // whatever order a backend (graph_optimize, scheduler splits) runs the nodes in. The last nw columns of K are the last nw tokens of kv.
    ggml_tensor * src = ggml_cont(ctx0, ggml_view_2d(ctx0, K, hd, nw, K->nb[1], (S - nw) * K->nb[1]));
    ggml_build_forward_expand(g.gf, ggml_set_rows(ctx0, st->win_kv, src, st->ring_idx));
    return out;
}

// ---- MoE and the full model graph --------------------------------------------------------------------------------------------------------

ggml_tensor * build_dsv4_grouped_wo_a(const dsv4_graph_ctx & g, ggml_tensor * wa, ggml_tensor * og) {
    ggml_context * ctx0 = g.ctx0;
    const int64_t G = wa->ne[2], T = og->ne[1];
    GGML_ASSERT(og->ne[2] == G && wa->ne[0] == og->ne[0]);
    static const bool split_enabled = []() { const char * e = getenv("LLAMA_DSV4_WOA_SPLIT"); return !(e && std::string(e) == "0"); }();
    if (!split_enabled || G < 2 || T < 2 || T > 8) {
        return ggml_mul_mat(ctx0, wa, og);                                                                  // [olr, T, G]
    }
    ggml_tensor * out = nullptr;
    for (int64_t gi = 0; gi < G; ++gi) {
        ggml_tensor * wg = ggml_view_2d(ctx0, wa, wa->ne[0], wa->ne[1], wa->nb[1], gi * wa->nb[2]);         // [in, olr]
        ggml_tensor * xg = ggml_view_2d(ctx0, og, og->ne[0], T, og->nb[1], gi * og->nb[2]);                 // [in, T]
        ggml_tensor * yg = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, wg, xg), wa->ne[1], T, 1);              // [olr, T, 1]
        out = out ? ggml_concat(ctx0, out, yg, 2) : yg;
    }
    return out;
}

// silu(min(gate, limit)) * clamp(up, -limit, limit) in float32 (model.py:605-609): the clamps apply to the routed AND the shared expert, the gate only
// from above. limit <= 0 is plain SwiGLU.
static ggml_tensor * dsv4_swiglu(const dsv4_graph_ctx & g, ggml_tensor * gate, ggml_tensor * up, float limit) {
    ggml_context * ctx0 = g.ctx0;
    if (limit > 0.0f && (dsv4_fuse_mode(g) & DSV4_FUSE_SWIGLU)) {
        // ONE GLU node: silu(min(gate, limit)) * clamp(up, -limit, limit), the same function in the same float32 order as the plain chain below
        return ggml_swiglu_limit(ctx0, gate, up, limit);
    }
    if (limit > 0.0f) {
        up   = ggml_clamp(ctx0, up, -limit, limit);
        gate = ggml_clamp(ctx0, gate, -FLT_MAX, limit);
    }
    return ggml_mul(ctx0, ggml_silu(ctx0, gate), up);
}

namespace { ggml_tensor * dsv4_probe(ggml_context * ctx0, ggml_cgraph * gf, ggml_tensor * t, int il, const char * label, int rank); }

// weights[i, t] = scores[idx[i, t], t] for scores [n_expert, T] and idx [n_used, T] (I32). Inference: a GET_ROWS. Training: see below.
ggml_tensor * dsv4_router_pick(ggml_context * ctx0, ggml_tensor * scores, ggml_tensor * idx, bool training) {
    const int64_t n_expert = scores->ne[0], T = scores->ne[1], n_used = idx->ne[0];
    if (!training) {
        return ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, scores, 1, n_expert, T), idx), n_used, T);
    }
    // GET_ROWS of a 3-D source has NO gradient in ggml_compute_backward (it sets a zero one): the router weights multiply every expert output, so the gradient of every
    // layer below this one would silently miss the router path. The same gather as a one-hot contraction: onehot[e, i, t] = relu(1 - |e - idx[i, t]|) is exactly 1 at the
    // selected expert and exactly 0 elsewhere (integer distances), so the forward value is bit-identical and every op has a backward.
    ggml_tensor * e_pos = ggml_reshape_3d(ctx0, ggml_arange(ctx0, 0.0f, (float) n_expert, 1.0f), n_expert, 1, 1);
    ggml_tensor * shape = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_expert, n_used, T);
    ggml_tensor * idx_f = ggml_reshape_3d(ctx0, ggml_cast(ctx0, ggml_cont(ctx0, idx), GGML_TYPE_F32), 1, n_used, T);
    ggml_tensor * dist  = ggml_abs(ctx0, ggml_sub(ctx0, ggml_repeat(ctx0, e_pos, shape), ggml_repeat(ctx0, idx_f, shape)));
    ggml_tensor * onehot = ggml_relu(ctx0, ggml_scale_bias(ctx0, dist, -1.0f, 1.0f));
    ggml_tensor * picked = ggml_mul(ctx0, onehot, ggml_repeat(ctx0, ggml_reshape_3d(ctx0, scores, n_expert, 1, T), shape));   // [n_expert, n_used, T]
    return ggml_reshape_2d(ctx0, ggml_sum_rows(ctx0, picked), n_used, T);
}

ggml_tensor * build_dsv4_moe(const dsv4_graph_ctx & g, int il, ggml_tensor * u, ggml_tensor * tok_ids, dsv4_moe_debug * dbg) {
    ggml_context * ctx0 = g.ctx0;
    const auto & hp = g.model.hparams;
    GGML_ASSERT(il >= 0 && (uint32_t) il < hp.n_layer() + hp.dsv4_n_mtp);
    const dsv4_layer_weights & w = g.model.layers[il].dsv4;
    GGML_ASSERT(w.gate_inp && w.ffn_gate_exps && w.ffn_up_exps && w.ffn_down_exps && w.ffn_gate_shexp && w.ffn_up_shexp && w.ffn_down_shexp);
    const int64_t n_embd = u->ne[0], T = u->ne[1];
    const int64_t n_expert = ((uint32_t) il >= hp.n_layer() && hp.dsv4_dspark_n_expert > 0)      ? hp.dsv4_dspark_n_expert      : hp.n_expert;
    const int64_t n_used   = ((uint32_t) il >= hp.n_layer() && hp.dsv4_dspark_n_expert_used > 0) ? hp.dsv4_dspark_n_expert_used : hp.n_expert_used();
    GGML_ASSERT(w.gate_inp->ne[0] == n_embd && w.gate_inp->ne[1] == n_expert && n_used <= n_expert);
    // TP: the experts and the shared expert are cut on ff; the router (gate_inp, bias, tid2eid) is replicated, so every rank picks the same experts
    GGML_ASSERT(w.ffn_up_exps->ne[1] == (int64_t) hp.tp_dsv4_ff_exp() && w.ffn_gate_exps->ne[1] == (int64_t) hp.tp_dsv4_ff_exp() &&
                w.ffn_down_exps->ne[0] == (int64_t) hp.tp_dsv4_ff_exp() && "deepseek4 TP: routed-expert ff slice != hparams.tp_n_ff_exp_local");
    GGML_ASSERT(w.ffn_up_shexp->ne[1] == (int64_t) hp.tp_dsv4_ff_shexp() && w.ffn_gate_shexp->ne[1] == (int64_t) hp.tp_dsv4_ff_shexp() &&
                w.ffn_down_shexp->ne[0] == (int64_t) hp.tp_dsv4_ff_shexp() && "deepseek4 TP: shared-expert ff slice != hparams.tp_n_ff_shexp_local");

    // scores = sqrt(softplus(x @ gate^T)) (model.py:576); the router stays in F32
    ggml_tensor * logits = ggml_mul_mat(ctx0, w.gate_inp, u);                              // [n_expert, T]
    ggml_tensor * scores = ggml_sqrt(ctx0, ggml_softplus(ctx0, logits));
    const int prank = g.tp ? g.tp->rank : 0;
    dsv4_probe(ctx0, g.gf, u, il, "moe_u", prank);
    dsv4_probe(ctx0, g.gf, scores, il, "moe_scores", prank);
    dsv4_probe(ctx0, g.gf, logits, il, "moe_logits", prank);

    ggml_tensor * idx;
    const bool hash = (uint32_t) il < hp.n_layer() && hp.dsv4_is_hash_layer((uint32_t) il);
    if (hash) {
        // hash layers: the experts are a function of the token id (model.py:581-582); the weights still come from the scores
        GGML_ASSERT(w.gate_tid2eid && !w.exp_probs_b && tok_ids && tok_ids->ne[0] == T);
        GGML_ASSERT(w.gate_tid2eid->type == GGML_TYPE_I32 && w.gate_tid2eid->ne[0] == n_used);
        idx = ggml_get_rows(ctx0, w.gate_tid2eid, tok_ids);                                // I32 [n_used, T]
    } else {
        // the bias shifts the SELECTION only (model.py:577-580); the weights below are gathered from the unbiased scores
        GGML_ASSERT(w.exp_probs_b && !w.gate_tid2eid && w.exp_probs_b->ne[0] == n_expert);
        idx = ggml_argsort_top_k(ctx0, ggml_add(ctx0, scores, w.exp_probs_b), (int) n_used);   // I32 [n_used, T], best first
    }

    dsv4_probe(ctx0, g.gf, idx, il, "moe_idx", prank);
    if (g.moe_idx) {
        ggml_tensor * ids = ggml_cont(ctx0, idx);
        ggml_build_forward_expand(g.gf, ids);
        g.moe_idx->emplace_back(il, ids);
    }

    // weights = scores[idx], renormalised over the selected experts, then * route_scale (model.py:583-588)
    ggml_tensor * weights = dsv4_router_pick(ctx0, scores, idx, g.training);
    dsv4_probe(ctx0, g.gf, weights, il, "moe_wraw", prank);
    if (hp.expert_weights_norm && (!hp.dsv4_v41 || n_used > 1)) {
        ggml_tensor * denom = ggml_sum_rows(ctx0, weights);
        if (hp.dsv4_v41) {
            denom = ggml_scale_bias(ctx0, denom, 1.0f, 1e-20f);
        }
        weights = ggml_div(ctx0, weights, denom);
    }
    weights = ggml_reshape_3d(ctx0, ggml_scale(ctx0, weights, hp.expert_weights_scale), 1, n_used, T);
    weights = dsv4_tp_enter(g, weights, il, 4);   // replicated routing weights multiply this rank's (partial) expert outputs
    // the router above reads the raw u (replicated); the experts, routed and shared, read it through tp_enter (sharded on the ff dim)
    ggml_tensor * u_exp = dsv4_tp_enter(g, u, il, 3);

    // routed experts, merged tensors [n_embd (K), n_ff, n_expert] (MXFP4); the routing weight multiplies the expert output (linear in w2)
    ggml_tensor * cur  = ggml_reshape_3d(ctx0, u_exp, n_embd, 1, T);
    // EXPERT PARALLELISM: the expert tensors of this model are the rank's shard (n_local of n_expert). A sharded model with no ep state would read expert ids past the shard.
    GGML_ASSERT((g.ep != nullptr) == (w.ffn_up_exps->ne[2] != n_expert) && "deepseek4: expert tensors are sharded but the graph has no expert-parallel state (or the reverse)");
    ggml_tensor * routed = nullptr;
    if (g.ep) {
        GGML_ASSERT(!g.tp && "expert parallelism excludes tensor parallelism");   // the non-training builder only reserves the context's scheduler for an EP model: nothing runs it, the training graph does
        // the weights and ids live on this rank; the rows travel to the owners and come back (ep_moe_ffn does the weighting and the slot sum on the origin rank)
        ep_moe_args a;
        a.u = u_exp; a.ids = idx; a.weights = weights;
        a.gate = w.ffn_gate_exps; a.up = w.ffn_up_exps; a.down = w.ffn_down_exps; a.layer = il;
        a.mm_id = [&](ggml_tensor * we, ggml_tensor * x, ggml_tensor * ids) { return g.lora_mm_id ? g.lora_mm_id(we, x, ids) : ggml_mul_mat_id(ctx0, we, x, ids); };
        a.act   = [&](ggml_tensor * gt, ggml_tensor * up_) { return dsv4_swiglu(g, gt, up_, hp.dsv4_swiglu_limit); };
        routed = ep_moe_ffn(ctx0, g.ep, a);
    } else {
    // LoRA on the routed experts (adapter shared by all experts, build_lora_mm_id); no adapter: the plain mul_mat_id
    auto mm_id = [&](ggml_tensor * we, ggml_tensor * x) { return g.lora_mm_id ? g.lora_mm_id(we, x, idx) : ggml_mul_mat_id(ctx0, we, x, idx); };
    ggml_tensor * up   = mm_id(w.ffn_up_exps, cur);                                        // [n_ff, n_used, T]
    ggml_tensor * gate = mm_id(w.ffn_gate_exps, cur);
    dsv4_probe(ctx0, g.gf, up, il, "moe_up", prank);
    dsv4_probe(ctx0, g.gf, gate, il, "moe_gate", prank);
    ggml_tensor * down = mm_id(w.ffn_down_exps, dsv4_swiglu(g, gate, up, hp.dsv4_swiglu_limit));   // [n_embd, n_used, T]
    dsv4_probe(ctx0, g.gf, down, il, "moe_down", prank);
    dsv4_probe(ctx0, g.gf, weights, il, "moe_weights", prank);
    if (dsv4_fuse_mode(g) & DSV4_FUSE_MOESUM) {
        routed = ggml_dsv4_moe_wsum(ctx0, down, weights);   // one node: sum_i down[:, i] * weights[i], the same order and rounding as the loop below
    } else {
        down = ggml_mul(ctx0, down, weights);
        for (int64_t i = 0; i < n_used; ++i) {
            ggml_tensor * e = ggml_view_2d(ctx0, down, n_embd, T, down->nb[2], (size_t) i * down->nb[1]);
            routed = routed ? ggml_add(ctx0, routed, e) : e;
        }
    }
    }   // g.ep

    // the shared expert (one, width n_ff_exp * n_shared), added unscaled, same clamped SwiGLU
    ggml_tensor * sgate  = dsv4_mm(g, w.ffn_gate_shexp, u_exp);
    ggml_tensor * sup    = dsv4_mm(g, w.ffn_up_shexp, u_exp);
    ggml_tensor * shared = dsv4_mm(g, w.ffn_down_shexp, dsv4_swiglu(g, sgate, sup, hp.dsv4_swiglu_limit));
    dsv4_probe(ctx0, g.gf, shared, il, "moe_shared", prank);
    dsv4_probe(ctx0, g.gf, routed, il, "moe_routed", prank);

    if (dbg) {
        dbg->idx     = ggml_cont(ctx0, idx);
        dbg->weights = ggml_cont(ctx0, weights);
        dbg->routed  = ggml_cont(ctx0, routed);
        dbg->shared  = shared;
    }
    return ggml_add(ctx0, routed, shared);
}

// LLAMA_DSV4_FINITE_PROBE=1 (debug only, Task 24): a CPU custom node after chosen tensors that logs, per graph execution, the largest |value| and the first
// non-finite value of the tensor (stderr line "DSV4_PROBE"). Off (no node at all) unless the variable is set when the graph is built.
namespace {
struct dsv4_probe_site { int il; const char * label; int rank; uint64_t calls; float thr; };

void dsv4_probe_cb(ggml_tensor * dst, int ith, int /*nth*/, void * userdata) {
    if (ith != 0) {
        return;
    }
    dsv4_probe_site * s = (dsv4_probe_site *) userdata;
    ((float *) dst->data)[0] = 0.0f;
    const ggml_tensor * src = dst->src[0];
    const int64_t row = src->ne[0], rows = ggml_nelements(src) / row;
    if (src->type == GGML_TYPE_I32) {
        // expert ids: every id in [0, thr) and no id twice in a row (thr = n_expert for these sites)
        const int32_t * ids = (const int32_t *) src->data;
        int64_t n_bad = 0, bad_row = -1;
        for (int64_t r = 0; r < rows; ++r) {
            bool bad = false;
            for (int64_t c = 0; c < row; ++c) {
                const int32_t v = ids[r * row + c];
                if (v < 0 || v >= (int32_t) s->thr) { bad = true; }
                for (int64_t c2 = 0; c2 < c; ++c2) { if (ids[r * row + c2] == v) { bad = true; } }
            }
            if (bad) { if (bad_row < 0) { bad_row = r; } n_bad++; }
        }
        s->calls++;
        if (n_bad > 0) {
            fprintf(stderr, "DSV4_PROBE rank %d layer %d %s call %llu BAD EXPERT IDS in %lld of %lld rows, first row %lld:", s->rank, s->il, s->label, (unsigned long long) s->calls,
                    (long long) n_bad, (long long) rows, (long long) bad_row);
            for (int64_t c = 0; c < row; ++c) { fprintf(stderr, " %d", ids[bad_row * row + c]); }
            fprintf(stderr, "\n");
        }
        return;
    }
    const float * d = (const float *) src->data;
    float mx = 0.0f;
    int64_t mxr = 0, bad_row = -1, bad_col = -1, n_bad = 0;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < row; ++c) {
            const float v = d[r * row + c];
            if (!std::isfinite(v)) {
                if (bad_row < 0) { bad_row = r; bad_col = c; }
                n_bad++;
            } else if (std::fabs(v) > mx) {
                mx = std::fabs(v);
                mxr = r;
            }
        }
    }
    const uint64_t call = s->calls++;
    if (!strcmp(s->label, "moe_logits")) {
        // rows whose largest router logit is below -16.6: log(1 + exp(x)) is exactly 0 in float for every expert of the row
        int64_t n_low = 0, first_low = -1;
        float   best = -1e30f;
        for (int64_t r = 0; r < rows; ++r) {
            float m = -1e30f;
            for (int64_t c = 0; c < row; ++c) { m = std::max(m, d[r * row + c]); }
            if (m < -16.6f) { if (first_low < 0) { first_low = r; best = m; } n_low++; }
        }
        if (n_low > 0) {
            fprintf(stderr, "DSV4_PROBE rank %d layer %d %s call %llu ROWS WITH EVERY LOGIT < -16.6: %lld of %lld, first row %lld (its max logit %g)\n", s->rank, s->il, s->label,
                    (unsigned long long) call, (long long) n_low, (long long) rows, (long long) first_low, (double) best);
        }
    }
    if (!strcmp(s->label, "moe_wraw")) {
        // rows whose selected scores are ALL zero: the renormalisation divides 0 by 0
        int64_t n_zero = 0, first_zero = -1;
        for (int64_t r = 0; r < rows; ++r) {
            bool z = true;
            for (int64_t c = 0; c < row; ++c) { if (d[r * row + c] != 0.0f) { z = false; } }
            if (z) { if (first_zero < 0) { first_zero = r; } n_zero++; }
        }
        if (n_zero > 0) {
            fprintf(stderr, "DSV4_PROBE rank %d layer %d %s call %llu ALL-ZERO selected scores in %lld of %lld rows, first row %lld\n", s->rank, s->il, s->label,
                    (unsigned long long) call, (long long) n_zero, (long long) rows, (long long) first_zero);
        }
    }
    if (n_bad > 0 || mx > s->thr) {
        fprintf(stderr, "DSV4_PROBE rank %d layer %d %s call %llu rows %lld maxabs %g (row %lld) nonfinite %lld first (row %lld col %lld)\n", s->rank, s->il, s->label,
                (unsigned long long) call, (long long) rows, (double) mx, (long long) mxr, (long long) n_bad, (long long) bad_row, (long long) bad_col);
    }
}

ggml_tensor * dsv4_probe(ggml_context * ctx0, ggml_cgraph * gf, ggml_tensor * t, int il, const char * label, int rank) {
    static const bool on = getenv("LLAMA_DSV4_FINITE_PROBE") && *getenv("LLAMA_DSV4_FINITE_PROBE") != '0';
    static const int from = getenv("LLAMA_DSV4_FINITE_PROBE_FROM") ? atoi(getenv("LLAMA_DSV4_FINITE_PROBE_FROM")) : 0;
    static const char * only = getenv("LLAMA_DSV4_FINITE_PROBE_ONLY");   // a label, e.g. ffn_partial
    if (!on || (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32) || il < from || (only && strcmp(only, label) != 0)) {
        return t;
    }
    static const float thr = getenv("LLAMA_DSV4_FINITE_PROBE_THR") ? (float) atof(getenv("LLAMA_DSV4_FINITE_PROBE_THR")) : 3.0e4f;
    dsv4_probe_site * s = new dsv4_probe_site{ il, label, rank, 0, t->type == GGML_TYPE_I32 ? 256.0f : thr };   // lives as long as the process (debug only)
    ggml_tensor * c = ggml_is_contiguous(t) ? t : ggml_cont(ctx0, t);
    ggml_tensor * args[1] = { c };
    ggml_tensor * r = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, args, 1, dsv4_probe_cb, 1, s);
    ggml_build_forward_expand(gf, r);
    return t;
}
}  // namespace

ggml_tensor * build_dsv4_model_graph(const dsv4_graph_ctx & g_in, ggml_tensor * tok_ids, ggml_tensor * inp_embd, ggml_tensor * out_ids,
                                     dsv4_attn_state * states, std::vector<ggml_tensor *> * layer_out,
                                     const dsv4_dump_cfg * dump_cfg, std::vector<dsv4_dump_tensor> * dump_out,
                                     std::vector<ggml_tensor *> * dspark_taps,
                                     const dsv4_v41_engram_inputs * engram_in) {
    if (g_in.model.hparams.dsv4_dspark_only) {
        throw std::runtime_error("deepseek4: build_dsv4_model_graph: a stage-only DSpark GGUF has no main layers");
    }
    // the activation simulation mode is resolved ONCE per graph build (not once per site: one getenv instead of ~100)
    dsv4_graph_ctx g = g_in;
    g.act_sim = dsv4_act_sim_mode(g_in);
    g.fuse = dsv4_fuse_mode(g_in);
    if (g.training) {
        // the plain graph: every fused op (MHC_PRE / MHC_POST, FWHT, DSV4_IDX_SCORE / TOPK, MOE_WSUM, SWIGLU_LIMIT, the strided views) has no backward, and each has its plain
        // equivalent in this file. The environment (LLAMA_DSV4_FUSED...) must not be able to switch one back on under a backward pass. DSV4_ACTQ stays (straight-through backward).
        g.fuse       = 0;
        g.fused_mhc  = false;
        if (g.tp) {
            const std::string why = tp_training_refusal(g.tp);
            if (!why.empty()) {
                throw std::runtime_error("deepseek4 training: " + why);
            }
        }
    }
    ggml_context * ctx0 = g.ctx0;
    const auto & m  = g.model;
    const auto & hp = m.hparams;
    GGML_ASSERT(tok_ids && tok_ids->type == GGML_TYPE_I32 && states);
    GGML_ASSERT(m.tok_embd && m.output && m.output_norm);
    GGML_ASSERT(hp.dsv4_v41 || (m.dsv4_hc_head_fn && m.dsv4_hc_head_base && m.dsv4_hc_head_scale));
    const int64_t T = tok_ids->ne[0], n_embd = hp.n_embd, hc = hp.hc_mult;

    // embedding, then hc_mult identical copies of the stream (Transformer.forward: h.unsqueeze(2).repeat(1, 1, hc_mult, 1))
    ggml_tensor * emb = inp_embd ? inp_embd : ggml_get_rows(ctx0, m.tok_embd, tok_ids);
    GGML_ASSERT(emb->ne[0] == n_embd && emb->ne[1] == T);
    ggml_tensor * X = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, emb, n_embd, 1, T), n_embd, hc, T, 1);

    auto emit_dspark_tap = [&](int il) {
        if (!dspark_taps) {
            return;
        }
        dspark_taps->resize(hp.dsv4_dspark_n_target, nullptr);
        for (uint32_t ti = 0; ti < hp.dsv4_dspark_n_target; ++ti) {
            if ((int) hp.dsv4_dspark_target_layers[ti] == il) {
                ggml_tensor * mm = ggml_mean(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, X, 1, 0, 2, 3)));   // [1, n_embd, T]
                mm = ggml_reshape_2d(ctx0, mm, n_embd, T);
                ggml_set_name(mm, "dsv4_tap_mean");
                ggml_set_output(mm);
                ggml_build_forward_expand(g.gf, mm);
                (*dspark_taps)[ti] = mm;
            }
        }
    };

    dsv4_v41_shared_attn v41_shared;
    ggml_tensor * pre_mix = nullptr; // V4.1 pipelined mHC: nullptr = initial one-hot [1, 0, ..., 0]

    // Never size anything from model.layers.size(): the loader appends the mtp / DSpark stage blocks after n_layer
    for (int il = 0; il < (int) hp.n_layer(); ++il) {
        const dsv4_layer_weights & w = m.layers[il].dsv4;
        if (hp.dsv4_v41) {
            const int eng_idx = hp.dsv4_engram_index((uint32_t) il);
            if (eng_idx >= 0 && w.engram_embed != nullptr) {
                GGML_ASSERT(engram_in && (size_t) eng_idx < engram_in->ids.size() && engram_in->ids[(size_t) eng_idx]);
                ggml_tensor * e_mask = ((size_t) eng_idx < engram_in->mask.size()) ? engram_in->mask[(size_t) eng_idx] : nullptr;
                X = build_dsv4_engram(g, il, X, engram_in->ids[(size_t) eng_idx], e_mask);
            }
            // V4.1 DSpark reads the attention input of its target layers (after Engram, before the block)
            emit_dspark_tap(il);
        }
        // attention half
        const int prank = g.tp ? g.tp->rank : 0;
        dsv4_probe(ctx0, g.gf, X, il, "X_in", prank);
        dsv4_hc h = build_dsv4_hc_pre(g, il, X, { w.hc_attn_fn, w.hc_attn_base, w.hc_attn_scale });
        ggml_tensor * attn_in = hp.dsv4_v41 ? build_dsv4_hc_collapse(ctx0, X, pre_mix) : h.x;
        ggml_tensor * a = build_dsv4_attn_layer(g, il, build_dsv4_norm(g, attn_in, w.attn_norm), &states[il], hp.dsv4_v41 ? &v41_shared : nullptr);
        dsv4_probe(ctx0, g.gf, a, il, "attn_partial", prank);
        if (g.tp && g.test_skip_ar != 1) {
            // all-reduce #1: wo_b is row-parallel over this rank's o-groups, so `a` is a partial [n_embd, T]; the mHC expand needs the full sum
            a = tp_allreduce(ctx0, a, g.tp, il, TP_SITE_ATTN);
        }
        dsv4_probe(ctx0, g.gf, a, il, "attn_sum", prank);
        X = build_dsv4_hc_post(g, a, X, h);
        ggml_tensor * attn_pre = h.pre;
        dsv4_probe(ctx0, g.gf, X, il, "X_mid", prank);
        // MoE half
        h = build_dsv4_hc_pre(g, il, X, { w.hc_ffn_fn, w.hc_ffn_base, w.hc_ffn_scale });
        ggml_tensor * ffn_in = hp.dsv4_v41 ? build_dsv4_hc_collapse(ctx0, X, attn_pre) : h.x;
        dsv4_probe(ctx0, g.gf, ffn_in, il, "ffn_in", prank);
        const bool dump_il = dump_cfg && dump_out && !g.tp && dump_cfg->selected(il);
        dsv4_moe_debug moe_dbg;
        ggml_tensor * f = build_dsv4_moe(g, il, build_dsv4_norm(g, ffn_in, w.ffn_norm), tok_ids, dump_il ? &moe_dbg : nullptr);
        dsv4_probe(ctx0, g.gf, f, il, "ffn_partial", prank);
        if (g.tp && g.test_skip_ar != 2) {
            // all-reduce #2: routed + shared expert outputs (already summed, ONE reduce) are partial over this rank's ff slice
            f = tp_allreduce(ctx0, f, g.tp, il, TP_SITE_FFN);
        }
        X = build_dsv4_hc_post(g, f, X, h);
        pre_mix = h.pre;
        if (g.tp && g.tp->check_every > 0 && (g.tp->check_all_layers || il == (int) hp.n_layer() - 1)) {
            ggml_build_forward_expand(g.gf, tp_hash_check(ctx0, X, g.tp, TP_SITE_CHECK_HIDDEN, il));
        }
        if (layer_out) {
            layer_out->push_back(X);   // always the residual stream [n_embd, hc, T] (the documented contract; the taps below have their own vector)
        }
        if (!hp.dsv4_v41) {
            emit_dspark_tap(il);
        }
        if (dump_il) {
            GGML_ASSERT(ggml_is_contiguous(X) && X->type == GGML_TYPE_F32 && moe_dbg.idx);
            ggml_set_output(X);
            ggml_set_output(moe_dbg.idx);
            ggml_build_forward_expand(g.gf, X);
            ggml_build_forward_expand(g.gf, moe_dbg.idx);
            dump_out->push_back({ il, 0, X });
            dump_out->push_back({ il, 1, moe_dbg.idx });
            if (hp.dsv4_v41 ? hp.dsv4_is_index_source((uint32_t) il) : (hp.compress_ratio((uint32_t) il) == 4)) {
                // the build's own indexer selection (kind 2), so real_layer_diff can compare it with the reference's. A ubatch without complete entries has no
                // selection: the item has no tensor and the writer fills -1 rows. The row width is the constant min(index_topk, entry capacity).
                ggml_tensor * tk = states[il].dbg_topk;
                if (tk) {
                    GGML_ASSERT(tk->type == GGML_TYPE_I32 && ggml_is_contiguous(tk));
                    ggml_set_output(tk);
                    ggml_build_forward_expand(g.gf, tk);
                }
                const int64_t cap = states[il].idx.n_comp_max > 0 ? states[il].idx.n_comp_max : (int64_t) hp.index_topk;
                dump_out->push_back({ il, 2, tk, std::min<int64_t>((int64_t) hp.index_topk, cap) });
            }
        }
    }

    // V4.1: final collapse using last layer's ffn_pre (no hc_head_*); V4.0: hc_head (model.py:709-716)
    ggml_tensor * cur = hp.dsv4_v41
        ? build_dsv4_hc_collapse(ctx0, X, pre_mix)
        : build_dsv4_hc_head(g, X, { m.dsv4_hc_head_fn, m.dsv4_hc_head_base, m.dsv4_hc_head_scale });   // [n_embd, T]
    if (out_ids) {
        cur = ggml_get_rows(ctx0, cur, out_ids);
    }
    const char * rep_out_env = std::getenv("LLAMA_TP_REPLICATE_OUTPUT");
    const bool   rep_out     = rep_out_env && rep_out_env[0] == '1';
    if (g.tp && g.tp->rank != 0 && !g.training &&
        (rep_out || !m.output || m.output->ne[1] == (int64_t) m.vocab.n_tokens())) {
        ggml_build_forward_expand(g.gf, cur);
        return nullptr;
    }
    ggml_tensor * head_in = dsv4_tp_enter(g, build_dsv4_norm(g, cur, m.output_norm), (int) hp.n_layer(), 0);   // the head is cut by vocab rows
    ggml_tensor * logits = ggml_mul_mat(ctx0, m.output, head_in);                                                // [n_vocab, n_out] F32
    if (g.tp && m.output && m.output->ne[1] < (int64_t) m.vocab.n_tokens()) {
        // output.weight is cut by vocab rows (tp_plan_shard VOCAB): this rank's logits are its slice; rank 0 gets the full row in vocab order. Training: EVERY rank needs the
        // full logits (the loss is replicated), and the backward of the gather hands each rank its rows.
        logits = g.training ? tp_logits_all(ctx0, logits, (int64_t) m.vocab.n_tokens(), g.tp) : tp_allgather_logits(ctx0, logits, (int64_t) m.vocab.n_tokens(), g.tp);
    }
    return logits;
}

// ---- graph inputs fed from the V4 memory ----------------------------------------------------------------------------------------------------
//
// Every layer of one ubatch needs the SAME host inputs apart from the persistent tensors: the window inputs (pos, neg_pos, mask, ring_idx) are one set for
// all layers, the compressor inputs one set per ratio class (4, 128). So the graph has 4 + 2 * 8 input tensors instead of that times 43, and one upload.
// The graph SHAPE depends on the padded entry width of each class (dsv4_vis_pad: a bucket of n_vis, so it changes only at bucket boundaries) and on n; the
// key is dsv4_graph_key_of and can_reuse compares it.
namespace {

struct dsv4_class_inputs {
    int64_t ratio = 0, n_comp_max = 0, ring_cap = 0;
    int64_t n_pad = 0;                       // padded entry width of the graph the tensors belong to (the class's part of dsv4_graph_key)
    int64_t n_topk = 0;
    dsv4_comp_inputs in;
};

class llm_graph_input_dsv4_newt : public llm_graph_input_i {
public:
    llm_graph_input_dsv4_newt(int64_t win, int64_t win_cap) : win(win), win_cap(win_cap) {}

    // one sequence of a multi-sequence ubatch (n_seq_max > 1): its row range, its slot, and its own window / compressor inputs (one set per ratio class, like `classes`)
    struct group_in {
        int32_t slot = 0;
        int64_t row0 = 0, n = 0;
        ggml_tensor * mask = nullptr, * ring_idx = nullptr;
        std::vector<dsv4_class_inputs> classes;
        dsv4_graph_key key;   // the shape key of this sequence (the padded widths of its classes)
    };
    std::vector<group_in> gins;   // empty: the one-sequence graph (n_seq_max == 1), everything below the group code is its input

    // the shape key of a sequence at pos0 with n rows, from the class capacities of this graph
    dsv4_graph_key group_key(int64_t pos0, int64_t n) const {
        int64_t cm[2] = { 0, 0 }, topk = 0;
        for (const auto & c : classes_proto) {
            cm[dsv4_ratio_slot(c.ratio)] = c.n_comp_max;
            topk = std::max(topk, c.n_topk);
        }
        return is_v41 ? dsv4_graph_key_of_v41(pos0, n, cm[0], cm[1], topk)
                      : dsv4_graph_key_of(pos0, n, cm[0], cm[1], topk);
    }
    std::vector<dsv4_class_inputs> classes_proto;   // the classes' static part (ratio, n_comp_max, ring_cap, n_topk) for group_key

    void set_engram_inputs(const llama_ubatch * ubatch, const std::vector<dsv4_seq_group> * groups) {
        if (engram_ids.empty() || !mem || !hp) {
            return;
        }
        const int64_t n = ubatch->n_tokens;
        const int64_t n_cols = (int64_t) hp->dsv4_engram_n_hash_cols();
        std::vector<int32_t> h_ids((size_t) (n_cols * n), 0);
        std::vector<float>   h_mask;
        if (tp_n_ranks > 1) {
            h_mask.resize((size_t) (n_cols * n), 0.0f);
        }
        for (size_t eng_li = 0; eng_li < engram_ids.size(); ++eng_li) {
            if (groups) {
                for (const auto & g : *groups) {
                    mem->compute_engram_hashes(g.slot, g.pos0, g.n, (int) eng_li, h_ids.data() + (size_t) g.row0 * (size_t) n_cols);
                }
            } else {
                mem->compute_engram_hashes(0, ubatch->pos[0], n, (int) eng_li, h_ids.data());
            }
            if (tp_n_ranks > 1) {
                const auto counts = tp_engram_counts((int64_t) hp->dsv4_engram_num_embeddings[eng_li], tp_n_ranks, tp_shares);
                int64_t row_start = 0;
                for (int r = 0; r < tp_rank; ++r) {
                    row_start += counts[(size_t) r];
                }
                const int64_t row_end = row_start + counts[(size_t) tp_rank];
                for (size_t k = 0; k < h_ids.size(); ++k) {
                    const int64_t gid = h_ids[k];
                    if (gid >= row_start && gid < row_end) {
                        h_ids[k]  = (int32_t) (gid - row_start);
                        h_mask[k] = 1.0f;
                    } else {
                        h_ids[k]  = 0;
                        h_mask[k] = 0.0f;
                    }
                }
                if (eng_li < engram_mask.size() && engram_mask[eng_li]) {
                    up(engram_mask[eng_li], h_mask.data(), h_mask.size() * sizeof(float));
                }
            }
            up(engram_ids[eng_li], h_ids.data(), h_ids.size() * sizeof(int32_t));
        }
    }

    void set_input_groups(const llama_ubatch * ubatch) {
        std::vector<dsv4_seq_group> groups;
        std::string why;
        const bool groups_ok = dsv4_ubatch_groups(*ubatch, groups, &why);
        GGML_ASSERT(groups_ok && "deepseek4: the ubatch is not a set of sequences at consecutive positions");
        GGML_ASSERT(groups.size() == gins.size() && "deepseek4: graph reused for a ubatch with another set of sequences");
        const int64_t n = ubatch->n_tokens;
        if (tokens) {
            GGML_ASSERT(ubatch->token && "deepseek4 TP worker: the ubatch carries no token ids");
            up(tokens, ubatch->token, (size_t) n * sizeof(int32_t));
        }
        std::vector<int32_t> pos_all, neg_all;
        pos_all.reserve(n); neg_all.reserve(n);
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            const auto & g = groups[gi];
            auto & in = gins[gi];
            GGML_ASSERT(g.slot == in.slot && g.row0 == in.row0 && g.n == in.n && "deepseek4: graph reused for another sequence layout");
            const auto hi = dsv4_attn_make_inputs(win, g.pos0, g.n, win_cap);
            pos_all.insert(pos_all.end(), hi.pos.begin(), hi.pos.end());
            neg_all.insert(neg_all.end(), hi.neg_pos.begin(), hi.neg_pos.end());
            up(in.mask, hi.mask.data(), hi.mask.size() * 4);
            up(in.ring_idx, hi.ring_idx.data(), hi.ring_idx.size() * 8);
            for (auto & c : in.classes) {
                const auto ci = dsv4_comp_make_inputs(c.ratio, c.n_comp_max, g.pos0, g.n, c.ring_cap,
                                                      dsv4_vis_pad((g.pos0 + g.n) / c.ratio, c.n_comp_max, dsv4_vis_min_bucket((uint32_t) c.ratio, c.n_topk)));
                GGML_ASSERT(ci.n_pad == c.n_pad && "deepseek4: graph reused across a different entry bucket");
                up(c.in.ape_idx, ci.ape_idx.data(), ci.ape_idx.size() * 4);
                up(c.in.gather_idx, ci.gather_idx.data(), ci.gather_idx.size() * 4);
                up(c.in.pool_mask, ci.pool_mask.data(), ci.pool_mask.size() * 4);
                up(c.in.comp_pos, ci.comp_pos.data(), ci.comp_pos.size() * 4);
                up(c.in.write_idx, ci.write_idx.data(), ci.write_idx.size() * 8);
                up(c.in.ring_idx, ci.ring_idx.data(), ci.ring_idx.size() * 8);
                if (c.in.vis_mask) {
                    up(c.in.vis_mask, ci.vis_mask.data(), ci.vis_mask.size() * 4);
                }
                if (c.in.vis_len) {
                    up(c.in.vis_len, ci.vis_len.data(), ci.vis_len.size() * 4);
                }
            }
        }
        up(pos, pos_all.data(), pos_all.size() * 4);
        up(neg_pos, neg_all.data(), neg_all.size() * 4);
        set_engram_inputs(ubatch, &groups);
    }

    // ---- batched core (Task 25B): one set of index inputs for all sequences, shapes a function of (T, B, Tmax, pads) only ----
    bool batched = false;
    dsv4_batch_inputs bin;                       // the graph's input tensors
    std::vector<dsv4_batch_class_geo> bgeo;      // class geometry, bin.cls order (ratio 4/1, then 128/2, only the classes the model has)
    std::vector<int> bcls;                       // bin.cls slot (0: ratio 4/1, 1: ratio 128/2) of each bgeo entry
    int64_t bT = 0;                              // rows of the graph
    int64_t bpad[2] = { 0, 0 };                  // class pads of the graph (index 0: ratio 4/1, 1: ratio 128/2)

    // the key of the batched graph for these sequences
    bool batch_key_matches(const std::vector<dsv4_seq_group> & groups) const {
        if ((int64_t) groups.size() != bin.B) {
            return false;
        }
        int64_t T = 0, Tmax = 0, pad[2] = { 0, 0 };
        for (const auto & g : groups) {
            T += g.n;
            Tmax = std::max(Tmax, g.n);
        }
        for (const auto & c : bgeo) {
            const int64_t mb = dsv4_vis_min_bucket((uint32_t) c.ratio, c.n_topk);
            const int sl = dsv4_ratio_slot(c.ratio);
            for (const auto & g : groups) {
                pad[sl] = std::max(pad[sl], dsv4_vis_pad((g.pos0 + g.n) / c.ratio, c.n_comp_max, mb));
            }
        }
        return T == bT && Tmax == bin.Tmax && pad[0] == bpad[0] && pad[1] == bpad[1];
    }

    void set_input_batched(const llama_ubatch * ubatch) {
        std::vector<dsv4_seq_group> groups;
        std::string why;
        const bool ok = dsv4_ubatch_groups(*ubatch, groups, &why);
        GGML_ASSERT(ok && "deepseek4: the ubatch is not a set of sequences at consecutive positions");
        GGML_ASSERT(batch_key_matches(groups) && "deepseek4: graph reused for a ubatch of another shape");
        if (tokens) {
            GGML_ASSERT(ubatch->token && "deepseek4 TP worker: the ubatch carries no token ids");
            up(tokens, ubatch->token, (size_t) ubatch->n_tokens * sizeof(int32_t));
        }
        const auto h = dsv4_batch_make_inputs(groups, win, win_cap, bgeo);
        up(pos, h.pos.data(), h.pos.size() * 4);
        up(neg_pos, h.neg_pos.data(), h.neg_pos.size() * 4);
        up(bin.pack_idx, h.pack_idx.data(), h.pack_idx.size() * 4);
        up(bin.unpack_idx, h.unpack_idx.data(), h.unpack_idx.size() * 4);
        up(bin.win_gather, h.win_gather.data(), h.win_gather.size() * 4);
        up(bin.win_mask, h.win_mask.data(), h.win_mask.size() * 4);
        up(bin.win_src, h.win_src.data(), h.win_src.size() * 4);
        up(bin.win_dst, h.win_dst.data(), h.win_dst.size() * 8);
        for (size_t i = 0; i < bgeo.size(); ++i) {
            const auto & hc = h.cls[i];
            auto & c = bin.cls[bcls[i]];
            up(c.ape_idx, hc.ape_idx.data(), hc.ape_idx.size() * 4);
            up(c.ring_gather, hc.ring_gather.data(), hc.ring_gather.size() * 4);
            up(c.gather_idx, hc.gather_idx.data(), hc.gather_idx.size() * 4);
            up(c.pool_mask, hc.pool_mask.data(), hc.pool_mask.size() * 4);
            up(c.comp_pos, hc.comp_pos.data(), hc.comp_pos.size() * 4);
            up(c.write_idx, hc.write_idx.data(), hc.write_idx.size() * 8);
            up(c.ring_src, hc.ring_src.data(), hc.ring_src.size() * 4);
            up(c.ring_dst, hc.ring_dst.data(), hc.ring_dst.size() * 8);
            up(c.ent_off, hc.ent_off.data(), hc.ent_off.size() * 4);
            up(c.slots, hc.slots.data(), hc.slots.size() * 4);
            if (c.vis_mask) {
                up(c.vis_mask, hc.vis_mask.data(), hc.vis_mask.size() * 4);
                up(c.ent_gather, hc.ent_gather.data(), hc.ent_gather.size() * 4);
            }
            if (c.vis_len) {
                up(c.vis_len, hc.vis_len.data(), hc.vis_len.size() * 4);
            }
        }
        set_engram_inputs(ubatch, &groups);
    }

    void set_input(const llama_ubatch * ubatch) override {
        if (batched) {
            set_input_batched(ubatch);
            return;
        }
        if (!gins.empty()) {
            set_input_groups(ubatch);
            return;
        }
        const int64_t n = ubatch->n_tokens, pos0 = ubatch->pos[0];
        for (int64_t i = 0; i < n; ++i) {
            GGML_ASSERT(ubatch->pos[i] == pos0 + i && "deepseek4: a ubatch is one sequence at consecutive positions");
        }
        if (tokens) {
            GGML_ASSERT(ubatch->token && "deepseek4 TP worker: the ubatch carries no token ids");
            up(tokens, ubatch->token, (size_t) n * sizeof(int32_t));
        }
        const auto hi = dsv4_attn_make_inputs(win, pos0, n, win_cap);
        up(pos, hi.pos.data(), hi.pos.size() * 4);
        up(neg_pos, hi.neg_pos.data(), hi.neg_pos.size() * 4);
        up(mask, hi.mask.data(), hi.mask.size() * 4);
        up(ring_idx, hi.ring_idx.data(), hi.ring_idx.size() * 8);
        for (auto & c : classes) {
            const auto ci = dsv4_comp_make_inputs(c.ratio, c.n_comp_max, pos0, n, c.ring_cap,
                                                  dsv4_vis_pad((pos0 + n) / c.ratio, c.n_comp_max, dsv4_vis_min_bucket((uint32_t) c.ratio, c.n_topk)));
            GGML_ASSERT(ci.n_pad == c.n_pad && "deepseek4: graph reused across a different entry bucket");
            up(c.in.ape_idx, ci.ape_idx.data(), ci.ape_idx.size() * 4);
            up(c.in.gather_idx, ci.gather_idx.data(), ci.gather_idx.size() * 4);
            up(c.in.pool_mask, ci.pool_mask.data(), ci.pool_mask.size() * 4);
            up(c.in.comp_pos, ci.comp_pos.data(), ci.comp_pos.size() * 4);
            up(c.in.write_idx, ci.write_idx.data(), ci.write_idx.size() * 8);
            up(c.in.ring_idx, ci.ring_idx.data(), ci.ring_idx.size() * 8);
            if (c.in.vis_mask) {
                up(c.in.vis_mask, ci.vis_mask.data(), ci.vis_mask.size() * 4);
            }
            if (c.in.vis_len) {
                up(c.in.vis_len, ci.vis_len.data(), ci.vis_len.size() * 4);
            }
        }
        set_engram_inputs(ubatch, nullptr);
    }

    // the graph is reusable iff every shape that depends on the position is unchanged: the number of complete entries of each ratio class
    // (everything else depends on the ubatch size, which allow_reuse compares)
    bool can_reuse(const llm_graph_params & params) override {
        const int64_t n = params.ubatch.n_tokens;
        if (n != pos->ne[0] || params.ubatch.pos == nullptr) {
            return false;
        }
        const auto * mc = dynamic_cast<const llama_memory_dsv4_context *>(params.mctx);
        if (!mc || mc->is_full()) {
            return false;
        }
        if (batched) {
            std::vector<dsv4_seq_group> groups;
            return dsv4_ubatch_groups(params.ubatch, groups) && batch_key_matches(groups);
        }
        if (!gins.empty()) {
            // several sequences: reusable iff the same slots with the same row counts and the same padded entry widths, in the same order
            std::vector<dsv4_seq_group> groups;
            if (!dsv4_ubatch_groups(params.ubatch, groups) || groups.size() != gins.size()) {
                return false;
            }
            for (size_t gi = 0; gi < groups.size(); ++gi) {
                if (groups[gi].slot != gins[gi].slot || groups[gi].row0 != gins[gi].row0 || groups[gi].n != gins[gi].n ||
                    group_key(groups[gi].pos0, groups[gi].n) != gins[gi].key) {
                    return false;
                }
            }
            return true;
        }
        const int64_t pos0 = mc->graph_pos0(params.ubatch);
        // the same key function the builder used (a function of (pos0, n) and the model alone, identical on every TP rank)
        int64_t cm[2] = { 0, 0 }, topk = 0;
        for (const auto & c : classes) {
            cm[dsv4_ratio_slot(c.ratio)] = c.n_comp_max;
            topk = std::max(topk, c.n_topk);
        }
        const dsv4_graph_key k = is_v41 ? dsv4_graph_key_of_v41(pos0, n, cm[0], cm[1], topk)
                                        : dsv4_graph_key_of(pos0, n, cm[0], cm[1], topk);
        for (const auto & c : classes) {
            if (k.pad[dsv4_ratio_slot(c.ratio)] != c.n_pad) {
                return false;
            }
        }
        return true;
    }

    int64_t win, win_cap;
    bool is_v41 = false;
    const llama_memory_dsv4 * mem = nullptr;
    const llama_hparams * hp = nullptr;
    int tp_rank = 0, tp_n_ranks = 1;
    std::vector<double> tp_shares;
    std::vector<ggml_tensor *> engram_ids;
    std::vector<ggml_tensor *> engram_mask;
    ggml_tensor * pos = nullptr, * neg_pos = nullptr, * mask = nullptr, * ring_idx = nullptr;
    ggml_tensor * tokens = nullptr;   // TP workers only: I32 [n] token ids (the hash-routed layers read them; rank 0's come from build_inp_embd)
    std::vector<dsv4_class_inputs> classes;

private:
    static void up(ggml_tensor * t, const void * d, size_t bytes) {
        if (t) {
            GGML_ASSERT(ggml_nbytes(t) == bytes);
            // the batched core creates a few inputs only some graph variants read (slots: the fused indexer score; ent_off: ratio 4; ent_gather: the plain indexer and
            // ratio 128); an input no node reads has no buffer and nothing to fill
            if (t->buffer) {
                ggml_backend_tensor_set(t, d, 0, bytes);
            }
        }
    }
};

} // namespace

const dsv4_attn_state * dsv4_graph_states(const llm_graph_params & params) {
    const auto * mc = dynamic_cast<const llama_memory_dsv4_context *>(params.mctx);
    return mc ? mc->mem()->layer_states() : nullptr;
}

// ---- training graph inputs --------------------------------------------------------------------------------------------------------------------

dsv4_train_host_inputs dsv4_train_make_host_inputs(const llama_hparams & hp, int64_t n) {
    GGML_ASSERT(n > 0);
    dsv4_train_host_inputs r;
    // window keys are the ubatch's own rows: the ring columns of dsv4_attn_make_inputs(pos0 = 0) are all -inf, so the mask is its ubatch half
    const int64_t win = hp.dsv4_window;
    const dsv4_attn_host_inputs hi = dsv4_attn_make_inputs(win, 0, n, win);
    r.pos = hi.pos;
    r.neg_pos = hi.neg_pos;
    r.mask.resize((size_t) n * n);
    for (int64_t t = 0; t < n; ++t) {
        std::copy(hi.mask.begin() + (size_t) t * (win + n) + win, hi.mask.begin() + (size_t) (t + 1) * (win + n), r.mask.begin() + (size_t) t * n);
    }
    for (int c = 0; c < 2; ++c) {
        const int64_t ratio = c == 0 ? 4 : 128;
        const int64_t n_vis = n / ratio;
        if (n_vis == 0) {
            continue;
        }
        // the exact (unpadded) shapes: n_vis complete blocks; ring_cap = rows, so the gather index of position p is rows + p -> p in the ubatch's own rows
        const dsv4_comp_host_inputs ci = dsv4_comp_make_inputs(ratio, n_vis, 0, n, 0, n_vis);
        auto & o = r.cls[c];
        o.n_vis = n_vis;
        o.ape_idx = ci.ape_idx;
        o.comp_pos.assign(ci.comp_pos.begin(), ci.comp_pos.begin() + n_vis);
        o.gather_idx.resize((size_t) ci.rows * n_vis);
        o.pool_mask.assign(ci.pool_mask.begin(), ci.pool_mask.begin() + (size_t) ci.rows * n_vis);
        for (size_t k = 0; k < o.gather_idx.size(); ++k) {
            const int32_t g = ci.gather_idx[k];
            o.gather_idx[k] = g >= ci.rows ? (int32_t) (g - ci.rows) : 0;   // slot < rows: the masked "before position 0" rows (finite, weight exactly 0)
        }
        o.vis_mask = ci.vis_mask;   // [n_vis, n]
        GGML_ASSERT((int64_t) o.vis_mask.size() == n_vis * n);
    }
    return r;
}

dsv4_train_inputs dsv4_train_make_inputs(ggml_context * ctx0, const llama_hparams & hp, int64_t n, dsv4_attn_state * states) {
    GGML_ASSERT(n > 0 && states);
    auto new_in = [&](ggml_type type, int64_t ne0, int64_t ne1 = 1) {
        ggml_tensor * t = ne1 == 1 ? ggml_new_tensor_1d(ctx0, type, ne0) : ggml_new_tensor_2d(ctx0, type, ne0, ne1);
        ggml_set_input(t);
        return t;
    };
    dsv4_train_inputs in;
    in.pos     = new_in(GGML_TYPE_I32, n);
    in.neg_pos = new_in(GGML_TYPE_I32, n);
    in.mask    = new_in(GGML_TYPE_F32, n, n);
    for (int c = 0; c < 2; ++c) {
        const int64_t ratio = c == 0 ? 4 : 128, n_vis = n / ratio;
        bool used = false;
        for (uint32_t il = 0; il < hp.n_layer(); ++il) {
            used = used || hp.compress_ratio(il) == (uint32_t) ratio;
        }
        if (!used || n_vis == 0) {
            continue;
        }
        const int64_t rows = (ratio == 4 ? 2 : 1) * ratio;
        auto & o = in.cls[c];
        o.ratio      = ratio;
        o.n_vis      = n_vis;
        o.ape_idx    = new_in(GGML_TYPE_I32, n);
        o.gather_idx = new_in(GGML_TYPE_I32, rows * n_vis);
        o.pool_mask  = new_in(GGML_TYPE_F32, rows, n_vis);
        o.comp_pos   = new_in(GGML_TYPE_I32, n_vis);
        o.vis_mask   = new_in(GGML_TYPE_F32, n_vis, n);
    }
    for (uint32_t il = 0; il < hp.n_layer(); ++il) {
        auto & s = states[il];
        s = dsv4_attn_state();
        s.pos = in.pos; s.neg_pos = in.neg_pos; s.mask = in.mask;
        s.n_topk = (int64_t) hp.index_topk;
        if (const uint32_t ratio = hp.compress_ratio(il)) {
            const auto & o = in.cls[ratio == 4 ? 0 : 1];
            s.comp.ratio = ratio;
            if (o.n_vis > 0) {
                s.comp_in.ape_idx = o.ape_idx; s.comp_in.gather_idx = o.gather_idx; s.comp_in.pool_mask = o.pool_mask;
                s.comp_in.comp_pos = o.comp_pos; s.comp_in.vis_mask = o.vis_mask; s.comp_in.n_vis = o.n_vis;
            }
        }
    }
    return in;
}

void dsv4_train_upload(const dsv4_train_inputs & in, const llama_hparams & hp, int64_t n) {
    const dsv4_train_host_inputs h = dsv4_train_make_host_inputs(hp, n);
    auto up = [](ggml_tensor * t, const void * d, size_t bytes) {
        if (t && t->buffer) {   // an input no node reads has no buffer
            GGML_ASSERT(ggml_nbytes(t) == bytes);
            ggml_backend_tensor_set(t, d, 0, bytes);
        }
    };
    up(in.pos, h.pos.data(), h.pos.size() * 4);
    up(in.neg_pos, h.neg_pos.data(), h.neg_pos.size() * 4);
    up(in.mask, h.mask.data(), h.mask.size() * 4);
    for (int c = 0; c < 2; ++c) {
        const auto & o = in.cls[c];
        if (o.n_vis == 0) {
            continue;
        }
        const auto & x = h.cls[c];
        GGML_ASSERT(x.n_vis == o.n_vis);
        up(o.ape_idx, x.ape_idx.data(), x.ape_idx.size() * 4);
        up(o.gather_idx, x.gather_idx.data(), x.gather_idx.size() * 4);
        up(o.pool_mask, x.pool_mask.data(), x.pool_mask.size() * 4);
        up(o.comp_pos, x.comp_pos.data(), x.comp_pos.size() * 4);
        up(o.vis_mask, x.vis_mask.data(), x.vis_mask.size() * 4);
    }
}

namespace {

// graph input of the training graph: the per-ubatch tensors of dsv4_train_make_inputs, filled from the ubatch (one sequence, positions 0 .. n - 1)
class llm_graph_input_dsv4_train : public llm_graph_input_i {
public:
    llm_graph_input_dsv4_train(const llama_hparams & hp) : hp(hp) {}

    void set_input(const llama_ubatch * ubatch) override {
        check(*ubatch);
        dsv4_train_upload(in, hp, ubatch->n_tokens);
    }

    bool can_reuse(const llm_graph_params & params) override {
        return params.ubatch.n_tokens == in.pos->ne[0] && params.ubatch.pos != nullptr;
    }

    // the training graph has no ring: the ubatch must be the whole sequence, from position 0, one sequence (a packed bin of several sequences is another graph)
    static void check(const llama_ubatch & ub) {
        for (int64_t i = 0; i < (int64_t) ub.n_tokens; ++i) {
            if (ub.pos[i] != (int32_t) i) {
                throw std::runtime_error("deepseek4 training: a training ubatch is one sequence at positions 0 .. n - 1 (got position " + std::to_string(ub.pos[i]) + " at row " +
                                         std::to_string(i) + "); packed bins and ubatches smaller than the training context are not supported");
            }
        }
        if (ub.n_seqs_unq > 1) {
            throw std::runtime_error("deepseek4 training: a training ubatch is ONE sequence (sequence packing is not supported)");
        }
    }

    dsv4_train_inputs in;
    const llama_hparams & hp;
};

// TP worker, training: the token ids of the ubatch (the hash-routed layers read them; rank 0's come from build_inp_embd)
class llm_graph_input_dsv4_tokens : public llm_graph_input_i {
public:
    void set_input(const llama_ubatch * ubatch) override {
        if (tokens && tokens->buffer) {
            GGML_ASSERT(ubatch->token && ggml_nelements(tokens) == (int64_t) ubatch->n_tokens);
            ggml_backend_tensor_set(tokens, ubatch->token, 0, (size_t) ubatch->n_tokens * sizeof(int32_t));
        }
    }
    bool can_reuse(const llm_graph_params & params) override { return tokens && params.ubatch.n_tokens == tokens->ne[0]; }
    ggml_tensor * tokens = nullptr;
};

} // namespace

llm_build_deepseek4::llm_build_deepseek4(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    if (model.hparams.dsv4_dspark_only) {
        throw std::runtime_error("deepseek4: the main graph cannot be built from a stage-only DSpark GGUF (deepseek4.dspark.only: no main layers)");
    }
    if (cparams.training) {
        // LoRA training: the stateless plain graph; no memory object is read (the context still owns one for inference, it is not touched)
        const auto & hp = model.hparams;
        tp_graph_state * tp = model.tp_state && model.tp_state->active() ? model.tp_state.get() : nullptr;
        const int64_t n = ubatch.n_tokens;
        GGML_ASSERT(n > 0);
        llm_graph_input_dsv4_train::check(ubatch);
        std::vector<dsv4_attn_state> st(hp.n_layer());
        auto inp = std::make_unique<llm_graph_input_dsv4_train>(hp);
        inp->in = dsv4_train_make_inputs(ctx0, hp, n, st.data());
        res->add_input(std::move(inp));
        ggml_tensor * inpL;
        if (tp) {
            // as the inference graph: rank 0 looks the embedding up (the workers hold a one-row stub) and broadcasts the block; the hash-routed layers read the token ids on EVERY
            // rank, so a worker gets a plain token input (filled from the ubatch). No gradient reaches the embedding (it is not trained), so the broadcast has no backward.
            if (tp->rank == 0) {
                inpL = build_inp_embd(model.tok_embd);
            } else {
                auto tk = std::make_unique<llm_graph_input_dsv4_tokens>();
                tk->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n);
                ggml_set_input(tk->tokens);
                res->t_inp_tokens = tk->tokens;
                res->add_input(std::move(tk));
                inpL = nullptr;
            }
            inpL = tp_embed_broadcast(ctx0, inpL, hp.n_embd, n, tp);
            ggml_build_forward_expand(gf, inpL);
        } else {
            inpL = build_inp_embd(model.tok_embd);
        }
        cb(inpL, "model.embed_tokens", -1);
        dsv4_graph_ctx g{ model, ctx0, gf };
        g.training = true;
        g.tp = tp;
        g.ep = model.ep ? model.ep.get() : nullptr;
        if (g.ep && !g.ep->active()) {
            throw std::runtime_error("deepseek4 training: the model holds an expert shard but no expert-parallel group is attached (call llama_ep_attach before the first training graph)");
        }
        g.test_skip_ar = 0;   // never perturbed by LLAMA_DSV4_TEST_SKIP_AR
        if (!loras->empty() || (littlebit && !littlebit->empty())) {
            g.lora_mm = [this](ggml_tensor * w, ggml_tensor * x) { return build_lora_mm(w, x); };
            g.lora_mm_id = [this](ggml_tensor * w, ggml_tensor * x, ggml_tensor * ids) { return build_lora_mm_id(w, x, ids); };
        }
        g.act_sim = dsv4_act_sim_mode(g);
        res->dsv4_act_sim = dsv4_act_sim_name(g.act_sim);
        ggml_tensor * out_ids = build_inp_out_ids();
        ggml_tensor * logits = build_dsv4_model_graph(g, res->t_inp_tokens, inpL, out_ids, st.data(), nullptr, nullptr, nullptr, nullptr);
        cb(logits, "result_output", -1);
        res->t_logits = logits;
        ggml_build_forward_expand(gf, logits);
        return;
    }
    const auto * mc = dynamic_cast<const llama_memory_dsv4_context *>(params.mctx);
    if (!mc || !dsv4_graph_states(params)) {
        throw std::runtime_error("deepseek4: the graph needs the V4 memory (llama_memory_dsv4); the context has none");
    }
    const auto & hp = model.hparams;
    std::vector<dsv4_attn_state> st(dsv4_graph_states(params), dsv4_graph_states(params) + hp.n_layer());
    const int64_t n = ubatch.n_tokens, pos0 = mc->graph_pos0(ubatch);
    GGML_ASSERT(n > 0 && pos0 >= 0);

    // per-ubatch inputs, shared by all layers (see above)
    tp_graph_state * tp = model.tp_state && model.tp_state->active() ? model.tp_state.get() : nullptr;
    auto inp = std::make_unique<llm_graph_input_dsv4_newt>((int64_t) hp.dsv4_window, mc->mem()->window_ring_cap());
    inp->is_v41     = hp.dsv4_v41;
    inp->mem        = mc->mem();
    inp->hp         = &hp;
    inp->tp_rank    = tp ? tp->rank : 0;
    inp->tp_n_ranks = tp ? tp->n_ranks : 1;
    if (tp) {
        inp->tp_shares = tp->shares;
    }
    auto new_in = [&](ggml_type type, int64_t ne0, int64_t ne1 = 1) {
        ggml_tensor * t = ne1 == 1 ? ggml_new_tensor_1d(ctx0, type, ne0) : ggml_new_tensor_2d(ctx0, type, ne0, ne1);
        ggml_set_input(t);
        return t;
    };
    const uint32_t class_ratios[2] = { hp.dsv4_v41 ? 1u : 4u, hp.dsv4_v41 ? 2u : 128u };
    const int64_t cap_w = mc->mem()->window_ring_cap();
    if (mc->mem()->n_seq_max() > 1) {
        // Several sequence slots (Task 25A): the ubatch is a set of sequences (row ranges); per-row inputs are [T] over all rows, every sequence has its own window and compressor
        // inputs (shapes from ITS position and row count: the padded entry widths of the graph-shape contract per sequence), and the layers unroll the attention core per sequence.
        const std::vector<dsv4_seq_group> groups = mc->graph_groups(ubatch);
        inp->pos     = new_in(GGML_TYPE_I32, n);
        inp->neg_pos = new_in(GGML_TYPE_I32, n);
        if (groups.size() >= 2 && !dsv4_ms_unrolled_from_env()) {
            // Task 25B: the batched core (several sequences in ONE set of padded batched nodes; the node count does not depend on the number of sequences)
            inp->batched = true;
            for (uint32_t ratio : class_ratios) {
                for (uint32_t il = 0; il < hp.n_layer(); ++il) {
                    if (hp.compress_ratio(il) == ratio && st[il].comp.n_comp_max > 0) {
                        dsv4_batch_class_geo c;
                        c.ratio = ratio;
                        c.ring_cap = mc->mem()->comp_ring_cap(ratio);
                        c.n_comp_max = st[il].comp.n_comp_max;
                        c.n_topk = (hp.dsv4_v41 || ratio == 4) ? (int64_t) hp.index_topk : 0;
                        inp->bgeo.push_back(c);
                        inp->bcls.push_back(dsv4_ratio_slot(ratio));
                        break;
                    }
                }
            }
            const auto h = dsv4_batch_make_inputs(groups, (int64_t) hp.dsv4_window, cap_w, inp->bgeo);
            auto & bn = inp->bin;
            bn.B = h.B; bn.Tmax = h.Tmax;
            inp->bT = h.T;
            GGML_ASSERT(h.T == n);
            bn.pack_idx   = new_in(GGML_TYPE_I32, (int64_t) h.pack_idx.size());
            bn.unpack_idx = new_in(GGML_TYPE_I32, (int64_t) h.unpack_idx.size());
            bn.win_gather = new_in(GGML_TYPE_I32, (int64_t) h.win_gather.size());
            bn.win_mask   = new_in(GGML_TYPE_F32, cap_w + h.Tmax, h.Tmax * h.B);
            bn.win_src    = new_in(GGML_TYPE_I32, (int64_t) h.win_src.size());
            bn.win_dst    = new_in(GGML_TYPE_I64, (int64_t) h.win_dst.size());
            for (size_t i = 0; i < inp->bgeo.size(); ++i) {
                const auto & hc = h.cls[i];
                auto & c = bn.cls[inp->bcls[i]];
                c.ratio = inp->bgeo[i].ratio; c.n_pad = hc.n_pad; c.nb = hc.nb;
                inp->bpad[inp->bcls[i]] = hc.n_pad;
                if (!hp.dsv4_v41) {
                    c.ape_idx = new_in(GGML_TYPE_I32, (int64_t) hc.ape_idx.size());
                }
                if (c.ratio > 1) {
                    c.ring_gather = new_in(GGML_TYPE_I32, (int64_t) hc.ring_gather.size());
                    c.gather_idx  = new_in(GGML_TYPE_I32, (int64_t) hc.gather_idx.size());
                    c.pool_mask   = new_in(GGML_TYPE_F32, hc.rows, hc.nb);
                    c.ring_src    = new_in(GGML_TYPE_I32, (int64_t) hc.ring_src.size());
                    c.ring_dst    = new_in(GGML_TYPE_I64, (int64_t) hc.ring_dst.size());
                }
                c.comp_pos    = new_in(GGML_TYPE_I32, (int64_t) hc.comp_pos.size());
                c.write_idx   = new_in(GGML_TYPE_I64, (int64_t) hc.write_idx.size());
                c.ent_off     = new_in(GGML_TYPE_F32, 1, h.Tmax * h.B);
                c.slots       = new_in(GGML_TYPE_I32, h.B);
                if (hc.n_pad > 0) {
                    c.vis_mask   = new_in(GGML_TYPE_F32, hc.n_pad, h.Tmax * h.B);
                    c.ent_gather = new_in(GGML_TYPE_I32, hc.n_pad * h.B);
                    if (hp.dsv4_v41) {
                        c.vis_len = new_in(GGML_TYPE_I32, h.Tmax * h.B);
                    }
                }
            }
            for (uint32_t il = 0; il < hp.n_layer(); ++il) {
                auto & s = st[il];
                s.pos = inp->pos; s.neg_pos = inp->neg_pos;
                s.batch = &inp->bin;
            }
        } else {
        std::vector<dsv4_class_inputs> protos;   // ratio classes present in the model: (ratio, n_comp_max, ring_cap, n_topk)
        for (uint32_t ratio : class_ratios) {
            for (uint32_t il = 0; il < hp.n_layer(); ++il) {
                if (hp.compress_ratio(il) == ratio && st[il].comp.n_comp_max > 0) {
                    dsv4_class_inputs c;
                    c.ratio = ratio;
                    c.ring_cap = mc->mem()->comp_ring_cap(ratio);
                    c.n_comp_max = st[il].comp.n_comp_max;
                    c.n_topk = (hp.dsv4_v41 || ratio == 4) ? (int64_t) hp.index_topk : 0;
                    protos.push_back(c);
                    break;
                }
            }
        }
        inp->classes_proto = protos;
        int64_t rows = 0;
        for (const auto & g : groups) {
            GGML_ASSERT(g.row0 == rows && g.n > 0 && g.pos0 >= 0 && g.slot >= 0 && (uint32_t) g.slot < mc->mem()->n_seq_max());
            rows += g.n;
            llm_graph_input_dsv4_newt::group_in gi;
            gi.slot = g.slot; gi.row0 = g.row0; gi.n = g.n;
            gi.mask     = new_in(GGML_TYPE_F32, cap_w + g.n, g.n);
            gi.ring_idx = new_in(GGML_TYPE_I64, std::min(g.n, cap_w));
            for (auto c : protos) {
                const auto ci = dsv4_comp_make_inputs(c.ratio, c.n_comp_max, g.pos0, g.n, c.ring_cap,
                                                      dsv4_vis_pad((g.pos0 + g.n) / c.ratio, c.n_comp_max, dsv4_vis_min_bucket((uint32_t) c.ratio, c.n_topk)));
                c.n_pad = ci.n_pad;
                auto & in = c.in;
                if (!hp.dsv4_v41) {
                    in.ape_idx = new_in(GGML_TYPE_I32, g.n);
                }
                if (c.ratio > 1) {
                    in.gather_idx = new_in(GGML_TYPE_I32, ci.rows * ci.nb);
                    in.pool_mask  = new_in(GGML_TYPE_F32, ci.rows, ci.nb);
                    in.ring_idx   = new_in(GGML_TYPE_I64, std::min(g.n, c.ring_cap));
                }
                in.comp_pos   = new_in(GGML_TYPE_I32, ci.nb);
                in.write_idx  = new_in(GGML_TYPE_I64, ci.nb);
                in.n_vis      = ci.n_pad;
                if (ci.n_pad > 0) {
                    in.vis_mask = new_in(GGML_TYPE_F32, ci.n_pad, g.n);
                    if (hp.dsv4_v41) {
                        in.vis_len = new_in(GGML_TYPE_I32, g.n);
                    }
                }
                gi.classes.push_back(c);
            }
            gi.key = inp->group_key(g.pos0, g.n);
            inp->gins.push_back(gi);
        }
        GGML_ASSERT(rows == n);
        for (uint32_t il = 0; il < hp.n_layer(); ++il) {
            auto & s = st[il];
            s.pos = inp->pos; s.neg_pos = inp->neg_pos;
            const uint32_t r = hp.compress_ratio(il);
            for (const auto & gi : inp->gins) {
                dsv4_attn_state::group_t gr;
                gr.slot = gi.slot; gr.row0 = gi.row0; gr.n = gi.n; gr.mask = gi.mask; gr.ring_idx = gi.ring_idx;
                if (r) {
                    for (const auto & c : gi.classes) {
                        if ((uint32_t) c.ratio == r) {
                            gr.comp_in = c.in;
                        }
                    }
                }
                s.groups.push_back(gr);
            }
        }
        }   // unrolled (Task 25A) core
    } else {
        const int64_t cap_w = mc->mem()->window_ring_cap();
        inp->pos      = new_in(GGML_TYPE_I32, n);
        inp->neg_pos  = new_in(GGML_TYPE_I32, n);
        inp->mask     = new_in(GGML_TYPE_F32, cap_w + n, n);
        inp->ring_idx = new_in(GGML_TYPE_I64, std::min(n, cap_w));
        for (uint32_t ratio : class_ratios) {
            int64_t n_comp_max = 0;
            for (uint32_t il = 0; il < hp.n_layer(); ++il) {
                if (hp.compress_ratio(il) == ratio && st[il].comp.n_comp_max > 0) {
                    n_comp_max = st[il].comp.n_comp_max;
                    break;
                }
            }
            if (n_comp_max <= 0) {
                continue;
            }
            dsv4_class_inputs c;
            c.ratio = ratio;
            c.ring_cap = mc->mem()->comp_ring_cap(ratio);
            c.n_comp_max = n_comp_max;
            c.n_topk = (hp.dsv4_v41 || ratio == 4) ? (int64_t) hp.index_topk : 0;
            // shapes only (the values are set per ubatch); the entry width is the bucket of the contract, not the number of complete entries
            const auto ci = dsv4_comp_make_inputs(ratio, c.n_comp_max, pos0, n, c.ring_cap,
                                                  dsv4_vis_pad((pos0 + n) / ratio, c.n_comp_max, dsv4_vis_min_bucket(ratio, (int64_t) hp.index_topk)));
            c.n_pad = ci.n_pad;
            auto & in = c.in;
            if (!hp.dsv4_v41) {
                in.ape_idx = new_in(GGML_TYPE_I32, n);
            }
            if (ratio > 1) {
                in.gather_idx = new_in(GGML_TYPE_I32, ci.rows * ci.nb);
                in.pool_mask  = new_in(GGML_TYPE_F32, ci.rows, ci.nb);
                in.ring_idx   = new_in(GGML_TYPE_I64, std::min(n, c.ring_cap));
            }
            in.comp_pos   = new_in(GGML_TYPE_I32, ci.nb);
            in.write_idx  = new_in(GGML_TYPE_I64, ci.nb);
            in.n_vis      = ci.n_pad;   // the width of the entry view / vis_mask (>= the complete entries: the padding is masked)
            in.pos        = inp->pos;
            if (ci.n_pad > 0) {
                in.vis_mask = new_in(GGML_TYPE_F32, ci.n_pad, n);
                if (hp.dsv4_v41) {
                    in.vis_len = new_in(GGML_TYPE_I32, n);
                }
            }
            inp->classes.push_back(c);
        }
        for (uint32_t il = 0; il < hp.n_layer(); ++il) {
            auto & s = st[il];
            s.pos = inp->pos; s.neg_pos = inp->neg_pos; s.mask = inp->mask; s.ring_idx = inp->ring_idx;
            if (const uint32_t r = hp.compress_ratio(il)) {
                for (const auto & c : inp->classes) {
                    if ((uint32_t) c.ratio == r) {
                        s.comp_in = c.in;
                    }
                }
            }
        }
    }
    dsv4_v41_engram_inputs engram_in;
    if (hp.dsv4_v41 && hp.dsv4_engram_enabled()) {
        const int64_t n_cols = (int64_t) hp.dsv4_engram_n_hash_cols();
        const size_t n_eng = hp.dsv4_n_engram_layers;
        engram_in.ids.resize(n_eng, nullptr);
        inp->engram_ids.resize(n_eng, nullptr);
        if (tp) {
            engram_in.mask.resize(n_eng, nullptr);
            inp->engram_mask.resize(n_eng, nullptr);
        }
        for (size_t eng_li = 0; eng_li < n_eng; ++eng_li) {
            ggml_tensor * id_t = new_in(GGML_TYPE_I32, n_cols * n);
            engram_in.ids[eng_li] = id_t;
            inp->engram_ids[eng_li] = id_t;
            if (tp) {
                ggml_tensor * m_t = new_in(GGML_TYPE_F32, 1, n_cols * n);
                engram_in.mask[eng_li] = m_t;
                inp->engram_mask[eng_li] = m_t;
            }
        }
    }
    llm_graph_input_dsv4_newt * inp_tokens = inp.get();
    res->add_input(std::move(inp));

    ggml_tensor * inpL;
    if (tp) {
        // rank 0 looks the embedding up (workers hold a one-row stub) and broadcasts the block. The hash-routed layers need the token ids on EVERY rank
        // (tid2eid is replicated), so a worker gets a plain token input instead of build_inp_embd's embedding lookup.
        if (tp->rank == 0) {
            inpL = build_inp_embd(model.tok_embd);
        } else {
            inp_tokens->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n);
            ggml_set_input(inp_tokens->tokens);
            res->t_inp_tokens = inp_tokens->tokens;
            inpL = nullptr;
        }
        inpL = tp_embed_broadcast(ctx0, inpL, hp.n_embd, n, tp);
        ggml_build_forward_expand(gf, inpL);
    } else {
        inpL = build_inp_embd(model.tok_embd);
    }
    cb(inpL, "model.embed_tokens", -1);
    dsv4_graph_ctx g{ model, ctx0, gf };
    g.tp = tp;
    g.ep = model.ep ? model.ep.get() : nullptr;
    if (!loras->empty() || (littlebit && !littlebit->empty())) {
        g.lora_mm = [this](ggml_tensor * w, ggml_tensor * x) { return build_lora_mm(w, x); };   // the same adapters/LittleBit dispatch as the training graph
        g.lora_mm_id = [this](ggml_tensor * w, ggml_tensor * x, ggml_tensor * ids) { return build_lora_mm_id(w, x, ids); };
    }
    g.act_sim = dsv4_act_sim_mode(g);   // resolved once for the whole graph (throws on a bad LLAMA_DSV4_ACT_SIM)
    g.fuse = dsv4_fuse_mode(g);
    g.test_skip_ar = tp ? dsv4_test_skip_ar_resolved() : 0;   // throws when LLAMA_DSV4_TEST_SKIP_AR is set without LLAMA_DSV4_TEST_ONLY
    res->dsv4_act_sim = dsv4_act_sim_name(g.act_sim);
    // LLAMA_DSV4_DUMP_LAYERS is read here, once per graph build (never per token); unset = no extra work at all
    const dsv4_dump_cfg dump_cfg = dsv4_dump_config_from_env();
    res->dsv4_dump_dir = dump_cfg.dir;
    // DSpark (Task 16A): LLAMA_DSV4_DSPARK_HIDDEN=1 exports the target layers' hidden rows (mean over the hc streams, concatenated, one row per OUTPUT row) as
    // t_embd_raw (llama_get_embeddings_raw_ith); unset = no extra node. Needs a GGUF with the DSpark stages and no TP.
    // Task 16D: the tap needs only the dspark KEYS of the GGUF (target layer ids), not the stage tensors: the production main GGUF has none (the stages live in a rank-0-only draft
    // file), and under TP the tap is built on rank 0 alone: it is local arithmetic on the replicated hc streams (no collective), so the workers' graphs stay as they are.
    const bool want_dspark = (!tp || tp->rank == 0) && hp.dsv4_dspark_n_target > 0 && hp.dsv4_dspark_block_size > 0
        && getenv("LLAMA_DSV4_DSPARK_HIDDEN") && *getenv("LLAMA_DSV4_DSPARK_HIDDEN") == '1';
    // Task 23A measurement: LLAMA_DSV4_EXPERT_LOG=1 makes rank 0 read every layer's expert ids back after each ubatch (llama-context.cpp logs
    // DSV4_EXPERTS lines). It adds 43 small graph outputs and a read-back per ubatch, so it is for counting runs only, never for timing.
    static const bool expert_log = getenv("LLAMA_DSV4_EXPERT_LOG") && *getenv("LLAMA_DSV4_EXPERT_LOG") == '1';
    std::vector<std::pair<int, ggml_tensor *>> moe_idx;
    if (expert_log && (!tp || tp->rank == 0)) {
        g.moe_idx = &moe_idx;
    }
    std::vector<ggml_tensor *> layer_out, taps;
    ggml_tensor * out_ids = build_inp_out_ids();
    ggml_tensor * logits = build_dsv4_model_graph(g, res->t_inp_tokens, inpL, out_ids, st.data(), want_dspark ? &layer_out : nullptr,
                                                  dump_cfg.on ? &dump_cfg : nullptr, dump_cfg.on ? &res->t_dsv4_dump : nullptr,
                                                  want_dspark ? &taps : nullptr,
                                                  engram_in.ids.empty() ? nullptr : &engram_in);
    for (const auto & [il, ids] : moe_idx) {
        res->t_moe_topk[il] = ids;   // marked as outputs by set_outputs(); read back in llama_context::process_ubatch
    }
    if (logits) {
        cb(logits, "result_output", -1);
        res->t_logits = logits;
        ggml_build_forward_expand(gf, logits);
    } else {
        res->t_logits = nullptr;
    }
    if (want_dspark) {
        ggml_tensor * hid = build_dsv4_dspark_hidden(g, layer_out, {}, &taps);
        res->t_embd_raw = out_ids ? ggml_get_rows(ctx0, hid, out_ids) : hid;
        res->t_dsv4_hid = hid;
        cb(res->t_embd_raw, "result_embd_raw", -1);
        ggml_build_forward_expand(gf, res->t_embd_raw);
        ggml_build_forward_expand(gf, hid);
    }
}

void llama_model_deepseek4::load_arch_hparams(llama_model_loader & ml) {
    {
        uint32_t probe_newt = 0;
        uint32_t probe_up   = 0;
        const bool has_newt = ml.get_key(LLM_KV_DSV4_HC_MULT, probe_newt, false);
        const bool has_up   = ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT, probe_up, false);
        if (has_newt && !has_up) {
            is_newt_format = true;

            ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
            ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
            ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,         hparams.n_expert_shared);
            ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,         hparams.expert_weights_norm);   // required: model.py always renormalises for sqrtsoftplus, a missing key must not silently mean "no"

            ml.get_key(LLM_KV_DSV4_HC_MULT,             hparams.hc_mult);
            ml.get_key(LLM_KV_DSV4_HC_SINKHORN_ITERS,   hparams.hc_sinkhorn_iters);
            ml.get_key(LLM_KV_DSV4_HC_EPS,              hparams.hc_eps);
            ml.get_key(LLM_KV_DSV4_SLIDING_WINDOW,      hparams.dsv4_window);
            ml.get_key(LLM_KV_DSV4_O_GROUPS,            hparams.dsv4_o_groups);
            ml.get_key(LLM_KV_DSV4_O_LORA_RANK,         hparams.dsv4_o_lora_rank);
            ml.get_key(LLM_KV_DSV4_Q_LORA_RANK,         hparams.n_lora_q);
            ml.get_key(LLM_KV_DSV4_N_HASH_LAYERS,       hparams.dsv4_n_hash_layers);
            ml.get_key(LLM_KV_DSV4_SWIGLU_LIMIT,        hparams.dsv4_swiglu_limit);
            ml.get_key(LLM_KV_DSV4_ROUTE_SCALE,         hparams.expert_weights_scale);
            ml.get_key(LLM_KV_DSV4_COMPRESS_ROPE_THETA, hparams.dsv4_compress_rope_theta);
            ml.get_key(LLM_KV_DSV4_INDEXER_N_HEAD,      hparams.indexer_n_head);
            ml.get_key(LLM_KV_DSV4_INDEXER_HEAD_DIM,    hparams.indexer_head_dim);
            ml.get_key(LLM_KV_DSV4_INDEXER_TOP_K,       hparams.index_topk);
            // head_dim and the RoPE width have NO usable default: n_embd / n_head is not the V4 head_dim (512 vs 64) and the generic
            // n_rot default is the whole head. rope.dimension_count is qk_rope_head_dim (64), the rotated tail of every head.
            ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH,     hparams.n_embd_head_k_full);
            hparams.n_embd_head_k_swa = hparams.n_embd_head_k_full;
            ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT,     hparams.n_rot_full);
            hparams.n_rot_swa = hparams.n_rot_full;
            if (hparams.n_rot() == 0 || hparams.n_rot() >= hparams.n_embd_head_k() || hparams.n_rot() % 2 != 0) {
                throw std::runtime_error(format("deepseek4: rope.dimension_count %u must be even and smaller than the head dim %u",
                    hparams.n_rot(), hparams.n_embd_head_k()));
            }
            // DeepSeek-V4.1-Flash-1214 (v41 mode): optional bool key; absent = V4.0
            ml.get_key(LLM_KV_DSV4_V41, hparams.dsv4_v41, false);
            if (hparams.dsv4_v41) {
                std::vector<uint32_t> kv_src, idx_src;
                ml.get_arr(LLM_KV_DSV4_KV_SOURCE_LAYER_IDS,    kv_src,  false);
                ml.get_arr(LLM_KV_DSV4_INDEX_SOURCE_LAYER_IDS, idx_src, false);
                for (uint32_t l : kv_src) {
                    if (l >= hparams.n_layer() || l >= LLAMA_MAX_LAYERS) {
                        throw std::runtime_error(format("deepseek4 (v41): kv_source_layer_id %u out of range (block_count=%u)", l, hparams.n_layer()));
                    }
                    hparams.dsv4_is_kv_source_arr[l] = true;
                }
                for (uint32_t l : idx_src) {
                    if (l >= hparams.n_layer() || l >= LLAMA_MAX_LAYERS) {
                        throw std::runtime_error(format("deepseek4 (v41): index_source_layer_id %u out of range (block_count=%u)", l, hparams.n_layer()));
                    }
                    hparams.dsv4_is_index_source_arr[l] = true;
                }
                ml.get_key(LLM_KV_DSV4_CANDIDATE_SOURCE_LAYER_ID, hparams.dsv4_candidate_source_layer, false);
                ml.get_key(LLM_KV_DSV4_CANDIDATE_TOPK_BLOCKS,     hparams.dsv4_candidate_topk_blocks,  false);
                ml.get_key(LLM_KV_DSV4_CANDIDATE_BLOCK_SIZE,      hparams.dsv4_candidate_block_size,   false);
                ml.get_key(LLM_KV_DSV4_DSPARK_EXPERT_COUNT,       hparams.dsv4_dspark_n_expert,        false);
                ml.get_key(LLM_KV_DSV4_DSPARK_EXPERT_USED_COUNT,  hparams.dsv4_dspark_n_expert_used,   false);
            }

            // DSpark keys are optional (a GGUF converted from a checkpoint without the stages has none)
            ml.get_key(LLM_KV_DSV4_DSPARK_BLOCK_SIZE,     hparams.dsv4_dspark_block_size,  false);
            ml.get_key(LLM_KV_DSV4_DSPARK_NOISE_TOKEN_ID, hparams.dsv4_dspark_noise_token, false);
            ml.get_key(LLM_KV_DSV4_DSPARK_MARKOV_RANK,    hparams.dsv4_dspark_markov_rank, false);
            // `convert --mtp-only`: a stage-only draft GGUF. block_count is still the MAIN layer count (the stages are blk.<block_count + k>, the target ids are main
            // layer ids) but the main layers 0..block_count-1, output_norm and the main hc_head are NOT in the file; the draft owns its norm / hc_head and shares the
            // main model's embedding and head, which the file carries. Such a model drafts only: the main graph builders and the context refuse it.
            ml.get_key(LLM_KV_DSV4_DSPARK_ONLY, hparams.dsv4_dspark_only, false);
            {
                std::vector<uint32_t> targets;
                ml.get_arr(LLM_KV_DSV4_DSPARK_TARGET_LAYER_IDS, targets, false);
                if (targets.size() > hparams.dsv4_dspark_target_layers.size()) {
                    throw std::runtime_error(format("deepseek4: dspark.target_layer_ids has %zu entries (max %zu)", targets.size(), hparams.dsv4_dspark_target_layers.size()));
                }
                hparams.dsv4_dspark_n_target = (uint32_t) targets.size();
                std::copy(targets.begin(), targets.end(), hparams.dsv4_dspark_target_layers.begin());
            }

            if (hparams.n_layer() > LLAMA_MAX_LAYERS) {
                throw std::runtime_error(format("deepseek4: block_count %u exceeds the layer limit %d", hparams.n_layer(), LLAMA_MAX_LAYERS));
            }
            if (hparams.n_expert == 0 || hparams.n_expert_used() == 0) {
                throw std::runtime_error("deepseek4: expert_count and expert_used_count are required");
            }
            if (hparams.dsv4_dspark_n_expert > 0 || hparams.dsv4_dspark_n_expert_used > 0) {
                const uint32_t eff_dspark_n_expert = hparams.dsv4_dspark_n_expert > 0
                    ? hparams.dsv4_dspark_n_expert
                    : hparams.n_expert;
                const uint32_t eff_dspark_n_used = hparams.dsv4_dspark_n_expert_used > 0
                    ? hparams.dsv4_dspark_n_expert_used
                    : hparams.n_expert_used();
                if (eff_dspark_n_used > eff_dspark_n_expert) {
                    throw std::runtime_error(format("deepseek4 (v41): effective dspark expert_used_count %u exceeds expert_count %u",
                        eff_dspark_n_used, eff_dspark_n_expert));
                }
            }
            if (hparams.dsv4_o_groups == 0 || hparams.n_head() % hparams.dsv4_o_groups != 0) {
                throw std::runtime_error(format("deepseek4: o_groups %u must divide head_count %u", hparams.dsv4_o_groups, hparams.n_head()));
            }
            if (hparams.dsv4_n_hash_layers > hparams.n_layer()) {
                throw std::runtime_error(format("deepseek4: n_hash_layers %u exceeds block_count %u", hparams.dsv4_n_hash_layers, hparams.n_layer()));
            }

            // compress_ratios: one entry per main layer, then one per mtp / DSpark stage (V4.0: 0/4/128; V4.1: 0/1/2)
            std::vector<uint32_t> ratios;
            ml.get_arr(LLM_KV_DSV4_COMPRESS_RATIOS, ratios);
            if (ratios.size() < hparams.n_layer()) {
                throw std::runtime_error(format("deepseek4: compress_ratios has %zu entries, need at least block_count = %u",
                    ratios.size(), hparams.n_layer()));
            }
            auto check_ratio = [&](size_t idx) {
                if (hparams.dsv4_v41) {
                    if (ratios[idx] != 0 && ratios[idx] != 1 && ratios[idx] != 2) {
                        throw std::runtime_error(format("deepseek4 (v41): unsupported compress ratio %u at index %zu (expected 0, 1 or 2)", ratios[idx], idx));
                    }
                } else {
                    if (ratios[idx] != 0 && ratios[idx] != 4 && ratios[idx] != 128) {
                        throw std::runtime_error(format("deepseek4: unsupported compress ratio %u at index %zu (expected 0, 4 or 128)", ratios[idx], idx));
                    }
                }
            };
            for (uint32_t i = 0; i < hparams.n_layer(); ++i) {
                check_ratio(i);
                hparams.dsv4_compress_ratio[i] = ratios[i];
            }

            // layer subset written by `convert --layers`: which checkpoint layer each loaded layer is (diagnostics and the dump manifest only; the
            // per-layer behaviour already follows compress_ratios and n_hash_layers, which the converter wrote for the subset)
            for (uint32_t i = 0; i < hparams.n_layer(); ++i) {
                hparams.dsv4_orig_layer[i] = i;
            }
            {
                std::vector<uint32_t> orig;
                if (ml.get_arr(LLM_KV_DSV4_ORIGINAL_LAYER_IDS, orig, false)) {
                    if (orig.size() != hparams.n_layer()) {
                        throw std::runtime_error(format("deepseek4: original_layer_ids has %zu entries, block_count is %u", orig.size(), hparams.n_layer()));
                    }
                    for (uint32_t i = 0; i < hparams.n_layer(); ++i) {
                        if (i > 0 && orig[i] <= orig[i - 1]) {
                            throw std::runtime_error("deepseek4: original_layer_ids must be strictly ascending");
                        }
                        hparams.dsv4_orig_layer[i] = orig[i];
                    }
                    hparams.dsv4_is_subset = true;
                }
            }

            // YaRN of the compressed layers (V4.0 requires YaRN keys; V4.1 enables YaRN only when original_context_length > 0 and factor > 1)
            bool any_compressed = false;
            for (uint32_t i = 0; i < hparams.n_layer(); ++i) {
                any_compressed = any_compressed || hparams.dsv4_compress_ratio[i] != 0;
            }
            if (any_compressed) {
                float factor = 0.0f;
                uint32_t orig_ctx = 0;
                const bool has_factor = ml.get_key(LLM_KV_ROPE_SCALING_FACTOR, factor, false) && (factor > 1.0f);
                const bool has_orig   = ml.get_key(LLM_KV_ROPE_SCALING_ORIG_CTX_LEN, orig_ctx, false) && (orig_ctx > 0);
                if (!hparams.dsv4_v41) {
                    if (!has_factor) {
                        throw std::runtime_error("deepseek4: compressed layers need the YaRN key deepseek4.rope.scaling.factor (> 1; 16 in the real model)");
                    }
                    if (!has_orig) {
                        throw std::runtime_error("deepseek4: compressed layers need the YaRN key deepseek4.rope.scaling.original_context_length");
                    }
                    if (hparams.rope_scaling_type_train != LLAMA_ROPE_SCALING_TYPE_YARN) {
                        throw std::runtime_error("deepseek4: deepseek4.rope.scaling.type must be yarn");
                    }
                    hparams.rope_freq_scale_train = 1.0f / factor;
                    hparams.n_ctx_orig_yarn       = orig_ctx;
                    ml.get_key(LLM_KV_ROPE_SCALING_YARN_BETA_FAST, hparams.yarn_beta_fast);
                    ml.get_key(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW, hparams.yarn_beta_slow);
                } else if (has_factor && has_orig) {
                    if (hparams.rope_scaling_type_train != LLAMA_ROPE_SCALING_TYPE_YARN) {
                        throw std::runtime_error("deepseek4 (v41): deepseek4.rope.scaling.type must be yarn when YaRN scaling keys are set");
                    }
                    hparams.rope_freq_scale_train = 1.0f / factor;
                    hparams.n_ctx_orig_yarn       = orig_ctx;
                    ml.get_key(LLM_KV_ROPE_SCALING_YARN_BETA_FAST, hparams.yarn_beta_fast, false);
                    ml.get_key(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW, hparams.yarn_beta_slow, false);
                }
            }

            // Engram metadata (V4.1 optional n-gram hash tables)
            if (hparams.dsv4_v41) {
                std::vector<uint32_t> eng_lids;
                ml.get_arr(LLM_KV_DSV4_ENGRAM_LAYER_IDS, eng_lids, false);
                if (!eng_lids.empty()) {
                    if (eng_lids.size() > llama_hparams::DSV4_MAX_ENGRAM_LAYERS) {
                        throw std::runtime_error(format("deepseek4 (v41): engram.layer_ids has %zu entries (max %u)",
                            eng_lids.size(), llama_hparams::DSV4_MAX_ENGRAM_LAYERS));
                    }
                    std::vector<uint32_t> eng_nemb;
                    ml.get_arr(LLM_KV_DSV4_ENGRAM_NUM_EMBEDDINGS, eng_nemb);
                    ml.get_key(LLM_KV_DSV4_ENGRAM_MAX_NGRAM_SIZE, hparams.dsv4_engram_max_ngram_size);
                    ml.get_key(LLM_KV_DSV4_ENGRAM_VOCAB_SIZE,     hparams.dsv4_engram_vocab_size);
                    ml.get_key(LLM_KV_DSV4_ENGRAM_N_HEADS,        hparams.dsv4_engram_n_heads);
                    ml.get_key(LLM_KV_DSV4_ENGRAM_HEAD_DIM,       hparams.dsv4_engram_head_dim);
                    ml.get_key(LLM_KV_DSV4_ENGRAM_PAD_TOKEN_ID,   hparams.dsv4_engram_pad_token_id);
                    ml.get_key(LLM_KV_DSV4_ENGRAM_COMPRESSED_VOCAB_SIZE, hparams.dsv4_engram_compressed_vocab_size);

                    const size_t n_eng = eng_lids.size();
                    if (eng_nemb.size() != n_eng ||
                        hparams.dsv4_engram_max_ngram_size < 2 ||
                        hparams.dsv4_engram_n_heads == 0 ||
                        hparams.dsv4_engram_head_dim == 0) {
                        throw std::runtime_error("deepseek4 (v41): invalid Engram metadata sizes");
                    }
                    for (size_t i = 0; i < n_eng; ++i) {
                        if (eng_lids[i] >= hparams.n_layer()) {
                            throw std::runtime_error(format("deepseek4 (v41): engram.layer_ids[%zu]=%u out of range (block_count=%u)", i, eng_lids[i], hparams.n_layer()));
                        }
                        for (size_t j = 0; j < i; ++j) {
                            if (eng_lids[i] == eng_lids[j]) {
                                throw std::runtime_error(format("deepseek4 (v41): duplicate engram.layer_id %u", eng_lids[i]));
                            }
                        }
                    }
                    hparams.dsv4_n_engram_layers = (uint32_t) n_eng;
                    std::copy(eng_lids.begin(), eng_lids.end(), hparams.dsv4_engram_layer_ids.begin());
                    std::copy(eng_nemb.begin(), eng_nemb.end(), hparams.dsv4_engram_num_embeddings.begin());

                    auto read_i64_arr = [&](enum llm_kv k, size_t n_expected) -> std::vector<int64_t> {
                        const std::string key = ml.llm_kv(k);
                        const int kid = gguf_find_key(ml.metadata, key.c_str());
                        if (kid < 0 || gguf_get_kv_type(ml.metadata, kid) != GGUF_TYPE_ARRAY) {
                            throw std::runtime_error(format("deepseek4 (v41): missing array key %s", key.c_str()));
                        }
                        const size_t n = gguf_get_arr_n(ml.metadata, kid);
                        if (n_expected > 0 && n != n_expected) {
                            throw std::runtime_error(format("deepseek4 (v41): %s has %zu entries, expected %zu", key.c_str(), n, n_expected));
                        }
                        std::vector<int64_t> out(n);
                        const enum gguf_type at = gguf_get_arr_type(ml.metadata, kid);
                        const void * data = gguf_get_arr_data(ml.metadata, kid);
                        if (at == GGUF_TYPE_INT64) {
                            const int64_t * p = (const int64_t *) data;
                            for (size_t i = 0; i < n; ++i) out[i] = p[i];
                        } else if (at == GGUF_TYPE_UINT64) {
                            const uint64_t * p = (const uint64_t *) data;
                            for (size_t i = 0; i < n; ++i) out[i] = (int64_t) p[i];
                        } else if (at == GGUF_TYPE_INT32) {
                            const int32_t * p = (const int32_t *) data;
                            for (size_t i = 0; i < n; ++i) out[i] = (int64_t) p[i];
                        } else if (at == GGUF_TYPE_UINT32) {
                            const uint32_t * p = (const uint32_t *) data;
                            for (size_t i = 0; i < n; ++i) out[i] = (int64_t) p[i];
                        } else {
                            throw std::runtime_error(format("deepseek4 (v41): %s has unsupported array type %d", key.c_str(), (int) at));
                        }
                        return out;
                    };
                    const auto tmap64 = read_i64_arr(LLM_KV_DSV4_ENGRAM_TOKEN_MAP, 0);
                    dsv4_engram.token_map.resize(tmap64.size());
                    for (size_t i = 0; i < tmap64.size(); ++i) {
                        if (tmap64[i] < std::numeric_limits<int32_t>::min() ||
                            tmap64[i] > std::numeric_limits<int32_t>::max()) {
                            throw std::runtime_error(format("deepseek4 (v41): engram.token_map[%zu]=%lld overflows int32", i, (long long) tmap64[i]));
                        }
                        dsv4_engram.token_map[i] = (int32_t) tmap64[i];
                    }
                    const size_t n_cols = (size_t) (hparams.dsv4_engram_max_ngram_size - 1) * hparams.dsv4_engram_n_heads;
                    dsv4_engram.primes      = read_i64_arr(LLM_KV_DSV4_ENGRAM_PRIMES,      n_eng * n_cols);
                    dsv4_engram.offsets     = read_i64_arr(LLM_KV_DSV4_ENGRAM_OFFSETS,     n_eng * n_cols);
                    dsv4_engram.multipliers = read_i64_arr(LLM_KV_DSV4_ENGRAM_MULTIPLIERS, n_eng * hparams.dsv4_engram_max_ngram_size);
                    for (size_t li = 0; li < n_eng; ++li) {
                        const uint64_t limit = (uint64_t) eng_nemb[li];
                        for (size_t col = 0; col < n_cols; ++col) {
                            const int64_t pr = dsv4_engram.primes[li * n_cols + col];
                            const int64_t of = dsv4_engram.offsets[li * n_cols + col];
                            if (pr <= 0 || of < 0 || (uint64_t) of >= limit || (uint64_t) (pr - 1) >= limit - (uint64_t) of) {
                                throw std::runtime_error(format(
                                    "deepseek4 (v41): engram layer %zu col %zu prime=%lld offset=%lld exceeds num_embeddings=%llu",
                                    li, col, (long long) pr, (long long) of, (unsigned long long) limit));
                            }
                        }
                    }
                }
            }

            // mtp / DSpark stage blocks blk.<n_layer + k> are loaded when present (as extra layers past n_layer), never required
            hparams.dsv4_n_mtp = 0;
            while (hparams.dsv4_n_mtp < hparams.dsv4_mtp_ratio.size() &&
                    ml.get_weight(format("blk.%u.attn_norm.weight", hparams.n_layer() + hparams.dsv4_n_mtp).c_str()) != nullptr) {
                const size_t idx = (size_t) hparams.n_layer() + hparams.dsv4_n_mtp;
                if (idx >= ratios.size()) {
                    throw std::runtime_error(format("deepseek4: blk.%zu is present but compress_ratios has only %zu entries", idx, ratios.size()));
                }
                check_ratio(idx);
                if (ratios[idx] != 0) {
                    // model.py DSparkAttention: `assert self.compress_ratio == 0`; the stages attend to a sliding window of main KV rows plus their own block
                    throw std::runtime_error(format("deepseek4: DSpark stage %u (blk.%zu) has compress ratio %u in compress_ratios[%zu]: the stages are window-only (ratio 0)",
                        hparams.dsv4_n_mtp, idx, ratios[idx], idx));
                }
                hparams.dsv4_mtp_ratio[hparams.dsv4_n_mtp] = ratios[idx];
                hparams.dsv4_n_mtp++;
            }
            if (hparams.dsv4_dspark_only && hparams.dsv4_n_mtp == 0) {
                throw std::runtime_error(format("deepseek4: deepseek4.dspark.only is set but the GGUF has no DSpark stage block (blk.%u.attn_norm.weight)", hparams.n_layer()));
            }
            if (hparams.dsv4_n_mtp > 0) {
                // the stage blocks are only meaningful together with the DSpark metadata they were trained with (model.py DSparkBlock): refuse a half-described draft
                const uint32_t n_t = hparams.dsv4_dspark_n_target;
                if (hparams.dsv4_dspark_block_size == 0) {
                    throw std::runtime_error(format("deepseek4: the GGUF has %u DSpark stage block(s) but no deepseek4.dspark.block_size (> 0)", hparams.dsv4_n_mtp));
                }
                if (n_t == 0) {
                    throw std::runtime_error(format("deepseek4: the GGUF has %u DSpark stage block(s) but no deepseek4.dspark.target_layer_ids", hparams.dsv4_n_mtp));
                }
                if (hparams.dsv4_dspark_markov_rank == 0) {
                    throw std::runtime_error(format("deepseek4: the GGUF has %u DSpark stage block(s) but no deepseek4.dspark.markov_rank (> 0)", hparams.dsv4_n_mtp));
                }
                for (uint32_t i = 0; i < n_t; ++i) {
                    const uint32_t t = hparams.dsv4_dspark_target_layers[i];
                    if (t >= hparams.n_layer() || (i > 0 && t <= hparams.dsv4_dspark_target_layers[i - 1])) {
                        throw std::runtime_error(format("deepseek4: deepseek4.dspark.target_layer_ids[%u] = %u must be a main layer (< block_count %u) and the list strictly ascending",
                            i, t, hparams.n_layer()));
                    }
                }
            }

            // one KV head of head_dim, no per-layer attention cache layout differences at the hparams level
            for (uint32_t i = 0; i < hparams.n_layer(); ++i) {
                hparams.n_head_kv_arr[i] = 1;
            }

            type = LLM_TYPE_UNKNOWN;
            return;
        }
    }

    if (hparams.n_layer_nextn > 0) {
        const uint32_t n_layer_main = hparams.n_layer_all - hparams.n_layer_nextn;
        const std::string mtp_probe = "blk." + std::to_string(n_layer_main) + ".nextn.eh_proj.weight";
        if (ml.get_weight(mtp_probe.c_str()) == nullptr) {
            hparams.n_layer_nextn = 0;
        }
    }

    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,       hparams.n_lora_q);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);

    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,         hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,         hparams.expert_weights_norm);
    ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP,     hparams.swiglu_clamp_exp,   hparams.n_layer_all);
    if (!ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_SHEXP,   hparams.swiglu_clamp_shexp, hparams.n_layer_all, 0)) {
        hparams.swiglu_clamp_shexp = hparams.swiglu_clamp_exp;
    }

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);

    ml.get_key(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,         hparams.dsv4_o_group_count);
    ml.get_key(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,           hparams.dsv4_o_lora_rank);
    ml.get_key(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,    hparams.dsv4_compress_rope_base);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,               hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, hparams.dsv4_hc_sinkhorn_iters);
    ml.get_key(LLM_KV_HYPER_CONNECTION_EPSILON,             hparams.dsv4_hc_eps);
    ml.get_key(LLM_KV_HASH_LAYER_COUNT,                     hparams.dsv4_hash_layer_count);

    hparams.n_embd_nextn_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    uint32_t n_compress_ratios = 0;
    ml.get_arr_n(LLM_KV_ATTENTION_COMPRESS_RATIOS, n_compress_ratios);
    if (n_compress_ratios < hparams.n_layer_all) {
        throw std::runtime_error("DeepSeek-V4 compress_ratios is shorter than block_count");
    }
    GGML_ASSERT(n_compress_ratios <= LLAMA_MAX_LAYERS);
    ml.get_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios);

    ml.get_key(LLM_KV_EXPERT_GATING_FUNC, hparams.expert_gating_func);
    if (hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS) {
        throw std::runtime_error("DeepSeek-V4 loader currently expects sqrtsoftplus MoE scoring");
    }
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    hparams.set_swa_pattern(0);
    // tokens of an image span attend bidirectionally to the whole span, the window only applies to older tokens
    // ref: get_window_topk_idxs_visible in the reference impl
    hparams.non_causal_type = LLAMA_NON_CAUSAL_TYPE_SWA_FULL;
    for (uint32_t il = hparams.n_layer(); il < hparams.n_layer_all; ++il) {
        hparams.is_swa_impl[il] = true;
    }

    switch (hparams.n_layer()) {
        case 43: type = LLM_TYPE_UNKNOWN; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_deepseek4::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    if (is_newt_format) {
        const bool dspark_only = hparams.dsv4_dspark_only;   // stage-only draft GGUF: no main layer, no output_norm, no main hc_head (see load_hparams)
        tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
        if (!dspark_only) {
            output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
        }
        output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

        const int64_t hc_mult    = hparams.hc_mult;
        const int64_t hc_mix     = (2 + hc_mult) * hc_mult;   // pre (hc) + post (hc) + comb (hc*hc) logits
        const int64_t hd         = n_embd_head_k;             // head_dim (1 KV head)
        const int64_t n_lora_q   = hparams.n_lora_q;
        const int64_t og         = hparams.dsv4_o_groups;
        const int64_t olr        = hparams.dsv4_o_lora_rank;
        const int64_t idx_dim    = hparams.indexer_head_dim;
        const int64_t idx_heads  = hparams.indexer_n_head;
        const int64_t n_ff_exp   = hparams.n_ff_exp();
        const int64_t n_ff_shexp = n_ff_exp * std::max<uint32_t>(hparams.n_expert_shared, 1);

        // final head mHC mix (V4.0 only; V4.1 uses pipelined mHC pre_mix and has no hc_head_*)
        if (!dspark_only) {
            if (!hparams.dsv4_v41) {
                dsv4_hc_head_fn    = create_tensor(tn(LLM_TENSOR_DSV4_HC_HEAD_FN,    "weight"), {hc_mult * n_embd, hc_mult}, 0);
                dsv4_hc_head_base  = create_tensor(tn(LLM_TENSOR_DSV4_HC_HEAD_BASE,  "weight"), {hc_mult}, 0);
                dsv4_hc_head_scale = create_tensor(tn(LLM_TENSOR_DSV4_HC_HEAD_SCALE, "weight"), {1}, 0);
            }
        } else {
            // a stage-only file must not carry any main-model tensor: it would be silently ignored, and a file with main layers is not stage-only
            for (int i = 0; i < n_layer; ++i) {
                const std::string nm = tn(LLM_TENSOR_ATTN_NORM, "weight", i).str();
                if (ml.get_weight(nm.c_str()) != nullptr) {
                    throw std::runtime_error(format("deepseek4: %s: a GGUF with deepseek4.dspark.only carries no main layer tensors (the main layers are not part of a stage-only draft); "
                        "drop the flag or convert with --mtp-only", nm.c_str()));
                }
            }
            for (llm_tensor t : { LLM_TENSOR_OUTPUT_NORM, LLM_TENSOR_DSV4_HC_HEAD_FN, LLM_TENSOR_DSV4_HC_HEAD_BASE, LLM_TENSOR_DSV4_HC_HEAD_SCALE }) {
                const std::string nm = tn(t, "weight").str();
                if (ml.get_weight(nm.c_str()) != nullptr) {
                    throw std::runtime_error(format("deepseek4: %s: a GGUF with deepseek4.dspark.only carries no main-model output tensors (the draft has its own norm / hc_head)", nm.c_str()));
                }
            }
        }

        // DSpark stage blocks (blk.n_layer + k) are full V4 blocks: they are validated STRICTLY, exactly like the main layers
        auto mk = [&](const LLM_TN_IMPL & t, const std::initializer_list<int64_t> & ne, int flags, bool /*stage*/) -> ggml_tensor * {
            return create_tensor(t, ne, flags);
        };
        if (hparams.dsv4_n_mtp > 0) {
            if (hparams.dsv4_dspark_block_size == 0 || hparams.dsv4_dspark_noise_token >= (uint32_t) n_vocab) {
                throw std::runtime_error(format("deepseek4: deepseek4.dspark.noise_token_id = %u is not a token of the %lld-token vocabulary",
                    hparams.dsv4_dspark_noise_token, (long long) n_vocab));
            }
        }
        // main layers 0..n_layer-1, then the optional mtp / DSpark stage blocks n_layer..n_layer+dsv4_n_mtp-1.
        for (int i = dspark_only ? n_layer : 0; i < n_layer + (int) hparams.dsv4_n_mtp; ++i) {
            auto & layer = layers[i];
            auto & w     = layer.dsv4;
            const bool     mtp   = i >= n_layer;
            const uint32_t ratio = mtp ? hparams.dsv4_mtp_ratio[i - n_layer] : hparams.compress_ratio(i);
            const bool     hash  = !mtp && hparams.dsv4_is_hash_layer(i);

            w.attn_norm = mk(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0, mtp);
            w.ffn_norm  = mk(tn(LLM_TENSOR_FFN_NORM,  "weight", i), {n_embd}, 0, mtp);
            w.hc_attn_fn    = mk(tn(LLM_TENSOR_HC_ATTN_FN,    "weight", i), {hc_mult * n_embd, hc_mix}, 0, mtp);
            w.hc_attn_base  = mk(tn(LLM_TENSOR_HC_ATTN_BASE,  "weight", i), {hc_mix}, 0, mtp);
            w.hc_attn_scale = mk(tn(LLM_TENSOR_HC_ATTN_SCALE, "weight", i), {3}, 0, mtp);
            w.hc_ffn_fn     = mk(tn(LLM_TENSOR_HC_FFN_FN,     "weight", i), {hc_mult * n_embd, hc_mix}, 0, mtp);
            w.hc_ffn_base   = mk(tn(LLM_TENSOR_HC_FFN_BASE,   "weight", i), {hc_mix}, 0, mtp);
            w.hc_ffn_scale  = mk(tn(LLM_TENSOR_HC_FFN_SCALE,  "weight", i), {3}, 0, mtp);

            w.wq_a      = mk(tn(LLM_TENSOR_ATTN_Q_A,      "weight", i), {n_embd, n_lora_q}, 0, mtp);
            w.q_a_norm  = mk(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", i), {n_lora_q}, 0, mtp);
            w.wq_b      = mk(tn(LLM_TENSOR_ATTN_Q_B,      "weight", i), {n_lora_q, n_head * hd}, 0, mtp);
            w.wkv       = mk(tn(LLM_TENSOR_DSV4_ATTN_KV,      "weight", i), {n_embd, hd}, 0, mtp);
            w.kv_norm   = mk(tn(LLM_TENSOR_DSV4_ATTN_KV_NORM, "weight", i), {hd}, 0, mtp);
            w.attn_sink = mk(tn(LLM_TENSOR_DSV4_ATTN_SINK,    "weight", i), {n_head}, 0, mtp);
            w.wo_a      = mk(tn(LLM_TENSOR_DSV4_ATTN_O_A,     "weight", i), {n_head * hd / og, og * olr}, 0, mtp);
            w.wo_b      = mk(tn(LLM_TENSOR_DSV4_ATTN_O_B,     "weight", i), {og * olr, n_embd}, 0, mtp);

            if (hparams.dsv4_v41) {
                if (!mtp && hparams.dsv4_is_kv_source(i)) {
                    w.comp_wkv  = mk(tn(LLM_TENSOR_DSV4_COMP_WKV,  "weight", i), {n_embd, hd}, 0, mtp);
                    if (ratio > 1) {
                        w.comp_wgate = mk(tn(LLM_TENSOR_DSV4_COMP_WGATE, "weight", i), {n_embd, hd}, 0, mtp);
                    }
                    w.comp_norm = mk(tn(LLM_TENSOR_DSV4_COMP_NORM, "weight", i), {hd}, 0, mtp);
                }
                if (!mtp && hparams.dsv4_is_index_source(i)) {
                    w.idx_wq_b         = mk(tn(LLM_TENSOR_DSV4_IDX_WQ_B,         "weight", i), {n_lora_q, idx_heads * idx_dim}, 0, mtp);
                    w.idx_weights_proj = mk(tn(LLM_TENSOR_DSV4_IDX_WEIGHTS_PROJ, "weight", i), {n_embd, idx_heads}, 0, mtp);
                    if (hparams.dsv4_is_kv_source(i)) {
                        w.idx_wk     = mk(tn(LLM_TENSOR_DSV4_IDX_WK,     "weight", i), {hd, idx_dim}, 0, mtp);
                        w.idx_k_norm = mk(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", i), {idx_dim}, 0, mtp);
                    }
                }
                if (!mtp) {
                    const int eng_idx = hparams.dsv4_engram_index(i);
                    if (eng_idx >= 0) {
                        const int64_t eng_rows = (int64_t) hparams.dsv4_engram_num_embeddings[eng_idx];
                        const int64_t eng_hd   = (int64_t) hparams.dsv4_engram_head_dim;
                        const int64_t eng_cols = (int64_t) hparams.dsv4_engram_n_hash_cols();
                        w.engram_embed    = mk(tn(LLM_TENSOR_DSV4_ENGRAM_EMBED,    "weight", i), {eng_hd, eng_rows}, 0, mtp);
                        w.engram_wkv      = mk(tn(LLM_TENSOR_DSV4_ENGRAM_WKV,      "weight", i), {eng_cols * eng_hd, (hc_mult + 1) * n_embd}, 0, mtp);
                        w.engram_q_weight = mk(tn(LLM_TENSOR_DSV4_ENGRAM_Q_WEIGHT, "weight", i), {n_embd, hc_mult}, 0, mtp);
                        w.engram_k_weight = mk(tn(LLM_TENSOR_DSV4_ENGRAM_K_WEIGHT, "weight", i), {n_embd, hc_mult}, 0, mtp);
                    }
                }
            } else {
                if (ratio != 0) {
                    const int64_t coff = ratio == 4 ? 2 : 1;   // ratio 4 pools overlapping blocks
                    w.comp_wkv   = mk(tn(LLM_TENSOR_DSV4_COMP_WKV,   "weight", i), {n_embd, coff * hd}, 0, mtp);
                    w.comp_wgate = mk(tn(LLM_TENSOR_DSV4_COMP_WGATE, "weight", i), {n_embd, coff * hd}, 0, mtp);
                    w.comp_ape   = mk(tn(LLM_TENSOR_DSV4_COMP_APE,   "weight", i), {coff * hd, (int64_t) ratio}, 0, mtp);
                    w.comp_norm  = mk(tn(LLM_TENSOR_DSV4_COMP_NORM,  "weight", i), {hd}, 0, mtp);
                }
                if (ratio == 4) {
                    w.idx_wq_b         = mk(tn(LLM_TENSOR_DSV4_IDX_WQ_B,         "weight", i), {n_lora_q, idx_heads * idx_dim}, 0, mtp);
                    w.idx_weights_proj = mk(tn(LLM_TENSOR_DSV4_IDX_WEIGHTS_PROJ, "weight", i), {n_embd, idx_heads}, 0, mtp);
                    w.idx_wkv          = mk(tn(LLM_TENSOR_DSV4_IDX_WKV,          "weight", i), {n_embd, 2 * idx_dim}, 0, mtp);
                    w.idx_wgate        = mk(tn(LLM_TENSOR_DSV4_IDX_WGATE,        "weight", i), {n_embd, 2 * idx_dim}, 0, mtp);
                    w.idx_ape          = mk(tn(LLM_TENSOR_DSV4_IDX_APE,          "weight", i), {2 * idx_dim, 4}, 0, mtp);
                    w.idx_norm         = mk(tn(LLM_TENSOR_DSV4_IDX_NORM,         "weight", i), {idx_dim}, 0, mtp);
                }
            }

            // router: hash layers look the experts up by token id and carry no score bias; the others carry the bias
            // V4.1 MTP layers may have a different routed expert count (dsv4_dspark_n_expert)
            const int64_t layer_n_expert = (mtp && hparams.dsv4_dspark_n_expert > 0) ? (int64_t) hparams.dsv4_dspark_n_expert : n_expert;
            w.gate_inp = mk(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {n_embd, layer_n_expert}, 0, mtp);
            if (hash) {
                if (ml.get_weight(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias", i).str().c_str()) != nullptr) {
                    throw std::runtime_error(format("deepseek4: hash-routed layer %d (n_hash_layers = %u) must not carry exp_probs_b",
                        i, hparams.dsv4_n_hash_layers));
                }
                w.gate_tid2eid = mk(tn(LLM_TENSOR_DSV4_FFN_GATE_TID2EID, "weight", i), {n_expert_used, n_vocab}, 0, mtp);
            } else {
                if (ml.get_weight(tn(LLM_TENSOR_DSV4_FFN_GATE_TID2EID, "weight", i).str().c_str()) != nullptr) {
                    throw std::runtime_error(format("deepseek4: layer %d is not hash-routed (n_hash_layers = %u) but carries ffn_gate_tid2eid",
                        i, hparams.dsv4_n_hash_layers));
                }
                w.exp_probs_b = mk(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias", i), {layer_n_expert}, 0, mtp);
            }
            w.ffn_gate_exps = mk(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd, n_ff_exp, layer_n_expert}, 0, mtp);
            w.ffn_down_exps = mk(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd, layer_n_expert}, 0, mtp);
            w.ffn_up_exps   = mk(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd, n_ff_exp, layer_n_expert}, 0, mtp);
            w.ffn_gate_shexp = mk(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, n_ff_shexp}, 0, mtp);
            w.ffn_down_shexp = mk(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_shexp, n_embd}, 0, mtp);
            w.ffn_up_shexp   = mk(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, n_ff_shexp}, 0, mtp);

            if (mtp) {
                // per-stage extras (model.py DSparkBlock.__init__): stage 0 owns main_proj / main_norm, the LAST stage owns the output side (norm, [V4.0 hc_head],
                // both Markov matrices, the confidence head); a one-stage draft owns both. Everything else carries none, and a stray extra is an error.
                const int      k      = i - n_layer;
                const bool     first  = k == 0, last = k == (int) hparams.dsv4_n_mtp - 1;
                const int64_t  rank   = hparams.dsv4_dspark_markov_rank;
                const int64_t  n_tgt  = hparams.dsv4_dspark_n_target;
                auto stray = [&](llm_tensor t, bool of_first) {
                    const std::string nm = tn(t, "weight", i).str();
                    if (ml.get_weight(nm.c_str()) != nullptr) {
                        throw std::runtime_error(format("deepseek4: %s: this DSpark extra tensor exists only on the %s stage (blk.%d)", nm.c_str(),
                            of_first ? "first" : "last", of_first ? n_layer : n_layer + (int) hparams.dsv4_n_mtp - 1));
                    }
                };
                if (first) {
                    w.dspark_main_proj = mk(tn(LLM_TENSOR_DSV4_DSPARK_MAIN_PROJ, "weight", i), {n_tgt * n_embd, n_embd}, 0, true);   // [dim, n_target * dim]
                    w.dspark_main_norm = mk(tn(LLM_TENSOR_DSV4_DSPARK_MAIN_NORM, "weight", i), {n_embd}, 0, true);
                } else {
                    stray(LLM_TENSOR_DSV4_DSPARK_MAIN_PROJ, true);
                    stray(LLM_TENSOR_DSV4_DSPARK_MAIN_NORM, true);
                }
                if (last) {
                    w.dspark_norm          = mk(tn(LLM_TENSOR_DSV4_DSPARK_NORM,          "weight", i), {n_embd}, 0, true);
                    if (!hparams.dsv4_v41) {
                        w.dspark_hc_head_fn    = mk(tn(LLM_TENSOR_DSV4_DSPARK_HC_HEAD_FN,    "weight", i), {hc_mult * n_embd, hc_mult}, 0, true);
                        w.dspark_hc_head_base  = mk(tn(LLM_TENSOR_DSV4_DSPARK_HC_HEAD_BASE,  "weight", i), {hc_mult}, 0, true);
                        w.dspark_hc_head_scale = mk(tn(LLM_TENSOR_DSV4_DSPARK_HC_HEAD_SCALE, "weight", i), {1}, 0, true);
                    }
                    w.dspark_markov_w1     = mk(tn(LLM_TENSOR_DSV4_DSPARK_MARKOV_W1,     "weight", i), {rank, n_vocab}, 0, true);          // [vocab, rank]
                    w.dspark_markov_w2     = mk(tn(LLM_TENSOR_DSV4_DSPARK_MARKOV_W2,     "weight", i), {rank, n_vocab}, 0, true);
                    w.dspark_confidence_proj = mk(tn(LLM_TENSOR_DSV4_DSPARK_CONF_PROJ,   "weight", i), {n_embd + rank, 1}, 0, true);        // [1, dim + rank]
                } else {
                    stray(LLM_TENSOR_DSV4_DSPARK_NORM, false);
                    stray(LLM_TENSOR_DSV4_DSPARK_HC_HEAD_FN, false);
                    stray(LLM_TENSOR_DSV4_DSPARK_HC_HEAD_BASE, false);
                    stray(LLM_TENSOR_DSV4_DSPARK_HC_HEAD_SCALE, false);
                    stray(LLM_TENSOR_DSV4_DSPARK_MARKOV_W1, false);
                    stray(LLM_TENSOR_DSV4_DSPARK_MARKOV_W2, false);
                    stray(LLM_TENSOR_DSV4_DSPARK_CONF_PROJ, false);
                }
            }
        }
        return;
    }

    const int64_t q_lora_rank     = hparams.n_lora_q;
    const int64_t n_ff_exp        = hparams.n_ff_exp();
    const int64_t n_expert_shared = hparams.n_expert_shared;

    const int64_t n_embd_head = hparams.n_embd_head_k();
    const int64_t o_groups    = hparams.dsv4_o_group_count;
    const int64_t o_lora_rank = hparams.dsv4_o_lora_rank;
    const int64_t hc_mult     = hparams.dsv4_hc_mult;
    const int64_t hc_dim      = hc_mult * n_embd;
    const int64_t hc_mix_dim  = (2 + hc_mult) * hc_mult;

    const auto nf = nextn_flags(ml);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    hc_head_fn    = create_tensor(tn(LLM_TENSOR_HC_HEAD_FN, "weight"),    {hc_dim, hc_mult}, 0);
    hc_head_base  = create_tensor(tn(LLM_TENSOR_HC_HEAD_BASE, "weight"),  {hc_mult}, 0);
    hc_head_scale = create_tensor(tn(LLM_TENSOR_HC_HEAD_SCALE, "weight"), {1}, 0);

    for (int i = 0; i < n_layer_all; ++i) {
        auto & layer = layers[i];
        const int flags = i < n_layer ? trunk_flags : mtp_flags;

        layer.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, flags);
        layer.attn_sinks    = create_tensor(tn(LLM_TENSOR_ATTN_SINKS,    "weight", i), {n_head}, flags);
        layer.wq_a          = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,      "weight", i), {n_embd, q_lora_rank}, flags);
        layer.attn_q_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", i), {q_lora_rank}, flags);
        layer.wq_b          = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,      "weight", i), {q_lora_rank, n_head * n_embd_head}, flags);
        layer.wkv           = create_tensor(tn(LLM_TENSOR_ATTN_KV,       "weight", i), {n_embd, n_embd_head}, flags);
        layer.attn_kv_norm  = create_tensor(tn(LLM_TENSOR_ATTN_KV_NORM,  "weight", i), {n_embd_head}, flags);
        // for wo_a, the shape in the file is (n_head * n_embd_head / o_groups, o_lora_rank*o_groups)
        // so we reshape here, to avoid reshaping the tensor in the graph
        layer.wo_a          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_A,    "weight", i), {n_head * n_embd_head / o_groups, o_lora_rank, o_groups}, flags | TENSOR_ALLOW_RESHAPE);
        layer.wo_b          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_B,    "weight", i), {o_groups * o_lora_rank, n_embd}, flags);

        layer.hc_attn_fn    = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN,    "weight", i), {hc_dim, hc_mix_dim}, flags);
        layer.hc_attn_base  = create_tensor(tn(LLM_TENSOR_HC_ATTN_BASE,  "weight", i), {hc_mix_dim}, flags);
        layer.hc_attn_scale = create_tensor(tn(LLM_TENSOR_HC_ATTN_SCALE, "weight", i), {3}, flags);
        layer.hc_ffn_fn     = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,     "weight", i), {hc_dim, hc_mix_dim}, flags);
        layer.hc_ffn_base   = create_tensor(tn(LLM_TENSOR_HC_FFN_BASE,   "weight", i), {hc_mix_dim}, flags);
        layer.hc_ffn_scale  = create_tensor(tn(LLM_TENSOR_HC_FFN_SCALE,  "weight", i), {3}, flags);

        const int64_t ratio = hparams.dsv4_compress_ratios[i];
        if (ratio != 0) {
            const int64_t coff = ratio == 4 ? 2 : 1;

            layer.attn_comp_wkv   = create_tensor(tn(LLM_TENSOR_ATTN_COMPRESSOR_WKV,   "weight", i), {n_embd, coff * n_embd_head}, flags);
            layer.attn_comp_wgate = create_tensor(tn(LLM_TENSOR_ATTN_COMPRESSOR_WGATE, "weight", i), {n_embd, coff * n_embd_head}, flags);
            layer.attn_comp_ape   = create_tensor(tn(LLM_TENSOR_ATTN_COMPRESSOR_APE,   "weight", i), {coff * n_embd_head, ratio}, flags);
            layer.attn_comp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_COMPRESSOR_NORM,  "weight", i), {n_embd_head}, flags);

            if (ratio == 4) {
                const int64_t n_embd_indexer = hparams.indexer_head_size;

                layer.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, hparams.indexer_n_head}, flags);
                layer.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {q_lora_rank, hparams.indexer_n_head * n_embd_indexer}, flags);

                layer.indexer_comp_wkv   = create_tensor(tn(LLM_TENSOR_INDEXER_COMPRESSOR_WKV,   "weight", i), {n_embd, 2 * n_embd_indexer}, flags);
                layer.indexer_comp_wgate = create_tensor(tn(LLM_TENSOR_INDEXER_COMPRESSOR_WGATE, "weight", i), {n_embd, 2 * n_embd_indexer}, flags);
                layer.indexer_comp_ape   = create_tensor(tn(LLM_TENSOR_INDEXER_COMPRESSOR_APE,   "weight", i), {2 * n_embd_indexer, ratio}, flags);
                layer.indexer_comp_norm  = create_tensor(tn(LLM_TENSOR_INDEXER_COMPRESSOR_NORM,  "weight", i), {n_embd_indexer}, flags);
            } else if (ratio != 128) {
                throw std::runtime_error("DeepSeek-V4 loader only supports compression ratios 0, 4, and 128");
            }
        }

        layer.ffn_gate_inp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {n_embd, n_expert}, flags);
        if ((uint32_t) i < hparams.dsv4_hash_layer_count) {
            layer.ffn_gate_tid2eid = create_tensor(tn(LLM_TENSOR_FFN_GATE_TID2EID, "weight", i), {n_expert_used, n_vocab}, flags);
        } else {
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias", i), {n_expert}, flags);
        }
        // vision variant only: routing bias for image tokens
        layer.ffn_exp_probs_b_vl = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B_VL, "bias", i), {n_expert}, flags | TENSOR_NOT_REQUIRED);
        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, flags);

        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd,   n_ff_exp, n_expert}, flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd,   n_expert}, flags);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd,   n_ff_exp, n_expert}, flags);

        layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd,                     n_ff_exp * n_expert_shared}, flags);
        layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_exp * n_expert_shared, n_embd                    }, flags);
        layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd,                     n_ff_exp * n_expert_shared}, flags);

        if (i >= n_layer) {
            layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2 * n_embd, n_embd}, flags);
            layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd},             flags);
            layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd},             flags);
            layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", i), {n_embd, n_vocab},    TENSOR_NOT_REQUIRED | flags);
            layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", i), {n_embd, n_vocab},    TENSOR_NOT_REQUIRED | flags);
            layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd},             TENSOR_NOT_REQUIRED | flags);
        }
    }
}

llama_memory_i * llama_model_deepseek4::create_memory(const llama_memory_params & params, const llama_cparams & cparams) const {
    if (is_newt_format) {
        return new llama_memory_dsv4(*this, cparams.n_ctx_seq, cparams.n_spec_rollback, cparams.n_seq_max, cparams.offload_kqv);
    }

    GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE);

    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        const llama_memory_i::layer_filter_cb filter_mtp = [&](int32_t il) {
            return il >= (int32_t) hparams.n_layer();
        };

        return new llama_kv_cache_iswa(
                *this,
                params.no_alloc,
                params.type_k,
                params.type_v,
                !cparams.flash_attn,
                cparams.offload_kqv,
                params.swa_full,
                cparams.kv_unified,
                cparams.n_ctx_seq,
                cparams.n_seq_max,
                cparams.n_ubatch,
                nullptr,
                filter_mtp,
                nullptr,
                nullptr);
    }

    return new llama_kv_cache_dsv4(
            *this,
            params.no_alloc,
            params.type_k,
            params.type_v,
            !cparams.flash_attn,
            cparams.offload_kqv,
            params.swa_full,
            cparams.kv_unified,
            cparams.n_ctx_seq,
            cparams.n_seq_max,
            cparams.n_ubatch,
            cparams.n_rs_seq,
            nullptr,
            nullptr);
}

std::unique_ptr<llm_graph_context> llama_model_deepseek4::build_arch_graph(const llm_graph_params & params) const {
    if (is_newt_format) {
        return std::make_unique<llm_build_deepseek4>(*this, params);
    }
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

static size_t dsv4_elem_offset(const ggml_tensor * t, int64_t i) {
    return ggml_row_size(t->type, i);
}

static ggml_tensor * dsv4_view_1d(ggml_context * ctx, ggml_tensor * t, int64_t ne0, int64_t i0) {
    return ggml_view_1d(ctx, t, ne0, dsv4_elem_offset(t, i0));
}

static ggml_tensor * dsv4_view_2d(
        ggml_context * ctx,
        ggml_tensor  * t,
        int64_t        ne0,
        int64_t        ne1,
        int64_t        i0) {
    return ggml_view_2d(ctx, t, ne0, ne1, t->nb[1], dsv4_elem_offset(t, i0));
}

static ggml_tensor * dsv4_append_zero_row(ggml_context * ctx, ggml_tensor * t, bool neg_inf) {
    ggml_tensor * row = ggml_view_1d(ctx, t, t->ne[0], 0);
    row = ggml_fill(ctx, row, neg_inf ? -INFINITY : 0.0f);
    row = ggml_reshape_2d(ctx, row, t->ne[0], 1);

    return ggml_concat(ctx, t, row, 1);
}

struct dsv4_state_tensors {
    ggml_tensor * kv;
    ggml_tensor * score;
};

static dsv4_state_tensors dsv4_build_state_restore(
        ggml_context * ctx,
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_dsv4_comp_state * state,
        int32_t il) {
    dsv4_state_tensors restored = {
        state->get_kv_all(ctx, il),
        state->get_score_all(ctx, il),
    };

    if (inp.state_restore_src_idxs == nullptr || inp.state_restore_dst_idxs == nullptr) {
        return restored;
    }

    ggml_tensor * kv_rows = ggml_get_rows(ctx, restored.kv, inp.state_restore_src_idxs);
    restored.kv = state->cpy_kv(ctx, kv_rows, inp.state_restore_dst_idxs, il);

    ggml_tensor * score_rows = ggml_get_rows(ctx, restored.score, inp.state_restore_src_idxs);
    restored.score = state->cpy_score(ctx, score_rows, inp.state_restore_dst_idxs, il);

    return restored;
}

static dsv4_state_tensors dsv4_build_state_snapshot(
        ggml_context * ctx,
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_dsv4_comp_state * state,
        ggml_tensor * source_kv,
        ggml_tensor * source_score,
        int32_t il) {
    if (inp.state_snapshot_src_idxs == nullptr || inp.state_snapshot_dst_idxs == nullptr ||
            source_kv == nullptr || source_score == nullptr) {
        return {};
    }

    ggml_tensor * kv_rows = ggml_get_rows(ctx, source_kv, inp.state_snapshot_src_idxs);
    ggml_tensor * kv = state->cpy_kv(ctx, kv_rows, inp.state_snapshot_dst_idxs, il);

    ggml_tensor * score_rows = ggml_get_rows(ctx, source_score, inp.state_snapshot_src_idxs);
    ggml_tensor * score = state->cpy_score(ctx, score_rows, inp.state_snapshot_dst_idxs, il);

    return { kv, score };
}

static constexpr int64_t DSV4_CSA_RATIO  = 4;
static constexpr int64_t DSV4_HCA_RATIO  = 128;

ggml_tensor * llama_model_deepseek4::graph::build_hc_mean(ggml_tensor * x) const {
    const int64_t hc = x->ne[1];

    ggml_tensor * acc = ggml_view_2d(ctx0, x, x->ne[0], x->ne[2], x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx0, acc, ggml_view_2d(ctx0, x, x->ne[0], x->ne[2], x->nb[2], s*x->nb[1]));
    }
    return ggml_scale(ctx0, acc, 1.0f/hc);
}

static ggml_tensor * dsv4_hc_affine(
        ggml_context * ctx,
        ggml_tensor  * x,
        ggml_tensor  * scale,
        ggml_tensor  * base) {
    x = ggml_mul(ctx, x, scale);
    x = ggml_add(ctx, x, base);
    return x;
}

ggml_tensor * llama_model_deepseek4::graph::build_hc_pre(
        ggml_tensor * x,
        ggml_tensor * weights,
        int           il) const {
    GGML_ASSERT(x->ne[0] == n_embd);
    GGML_ASSERT(x->ne[1] == hparams.dsv4_hc_mult);

    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[2];

    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        ggml_tensor * result = ggml_dsv4_hc_pre(ctx0, x, weights);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, result, il});
        return result;
    }

    ggml_tensor * result = nullptr;
    for (int64_t ih = 0; ih < hc; ++ih) {
        ggml_tensor * xh = ggml_view_2d(ctx0, x, n_embd, nt, x->nb[2], ih*x->nb[1]);
        ggml_tensor * wh = ggml_view_2d(ctx0, weights, 1, nt, weights->nb[1], ih*weights->nb[0]);
        ggml_tensor * cur = ggml_mul(ctx0, xh, wh);
        result = result ? ggml_add(ctx0, result, cur) : cur;
    }

    return result;
}

ggml_tensor * llama_model_deepseek4::graph::build_hc_sinkhorn(
        ggml_tensor * comb,
        int           il) const {
    GGML_UNUSED(il);

    // comb is [dst_hc, src_hc, n_tokens]. Sinkhorn follows the reference:
    // row softmax over dst, one column normalization, then repeated row/column normalization.
    comb = ggml_soft_max(ctx0, comb);

    ggml_tensor * eps = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1);
    eps = ggml_fill(ctx0, eps, hparams.dsv4_hc_eps);

    comb = ggml_add(ctx0, comb, eps);

    auto norm_cols = [&]() {
        ggml_tensor * comb_src_dst = ggml_cont(ctx0, ggml_permute(ctx0, comb, 1, 0, 2, 3));
        ggml_tensor * col_sum = ggml_sum_rows(ctx0, comb_src_dst);
        col_sum = ggml_add(ctx0, col_sum, eps);
        col_sum = ggml_permute(ctx0, col_sum, 1, 0, 2, 3);
        comb = ggml_div(ctx0, comb, col_sum);
    };

    auto norm_rows = [&]() {
        ggml_tensor * row_sum = ggml_sum_rows(ctx0, comb);
        row_sum = ggml_add(ctx0, row_sum, eps);
        comb = ggml_div(ctx0, comb, row_sum);
    };

    norm_cols();
    for (uint32_t i = 1; i < hparams.dsv4_hc_sinkhorn_iters; ++i) {
        norm_rows();
        norm_cols();
    }

    return comb;
}

llama_model_deepseek4::graph::hc_pre
llama_model_deepseek4::graph::build_hc_pre(
        ggml_tensor * x,
        ggml_tensor * hc_fn,
        ggml_tensor * hc_scale,
        ggml_tensor * hc_base,
        int il) const {
    hc_mixes mixes = build_hc_mixes(x, hc_fn, hc_scale, hc_base, il);
    return { build_hc_pre(x, mixes.pre, il), mixes.post, mixes.comb };
}

llama_model_deepseek4::graph::hc_mixes
llama_model_deepseek4::graph::build_hc_mixes(
        ggml_tensor * x,
        ggml_tensor * hc_fn,
        ggml_tensor * hc_scale,
        ggml_tensor * hc_base,
        int il) const {
    const int64_t hc         = hparams.dsv4_hc_mult;
    const int64_t hc_dim     = hc*n_embd;
    const int64_t hc_mix_dim = (2 + hc)*hc;
    const int64_t nt         = x->ne[2];

    GGML_ASSERT(hc == 4);
    GGML_ASSERT(hc_fn->ne[1] == hc_mix_dim);

    ggml_tensor * flat = ggml_reshape_2d(ctx0, x, hc_dim, nt);
    ggml_tensor * flat_norm = ggml_rms_norm(ctx0, flat, norm_rms_eps);
    ggml_tensor * mixes = build_lora_mm(hc_fn, flat_norm);
    cb(mixes, "hc_mixes", il);

    ggml_tensor * scale_pre  = dsv4_view_1d(ctx0, hc_scale, 1, 0);
    ggml_tensor * scale_post = dsv4_view_1d(ctx0, hc_scale, 1, 1);

    ggml_tensor * base_pre  = dsv4_view_1d(ctx0, hc_base, hc, 0);
    ggml_tensor * base_post = dsv4_view_1d(ctx0, hc_base, hc, hc);

    ggml_tensor * pre = dsv4_view_2d(ctx0, mixes, hc, nt, 0);
    pre = dsv4_hc_affine(ctx0, pre, scale_pre, base_pre);
    pre = ggml_sigmoid(ctx0, pre);
    pre = ggml_scale_bias(ctx0, pre, 1.0f, hparams.dsv4_hc_eps);
    cb(pre, "hc_pre", il);

    ggml_tensor * post = dsv4_view_2d(ctx0, mixes, hc, nt, hc);
    post = dsv4_hc_affine(ctx0, post, scale_post, base_post);
    post = ggml_sigmoid(ctx0, post);
    post = ggml_scale(ctx0, post, 2.0f);
    cb(post, "hc_post", il);

    ggml_tensor * comb = nullptr;
    if (cparams.fused_dsv4_hc_comb) {
        comb = ggml_dsv4_hc_comb(ctx0, mixes, hc_scale, hc_base, hparams.dsv4_hc_eps,
                (int32_t) hparams.dsv4_hc_sinkhorn_iters);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_COMB, comb, il});
    } else {
        ggml_tensor * scale_comb = dsv4_view_1d(ctx0, hc_scale, 1, 2);
        ggml_tensor * base_comb  = dsv4_view_1d(ctx0, hc_base, hc*hc, 2*hc);

        comb = dsv4_view_2d(ctx0, mixes, hc*hc, nt, 2*hc);
        comb = dsv4_hc_affine(ctx0, comb, scale_comb, base_comb);
        comb = ggml_reshape_3d(ctx0, comb, hc, hc, nt);
        comb = build_hc_sinkhorn(comb, il);
    }
    cb(comb, "hc_comb", il);

    return { pre, post, comb };
}

ggml_tensor * llama_model_deepseek4::graph::build_hc_post(
        ggml_tensor * x,
        ggml_tensor * residual,
        ggml_tensor * post,
        ggml_tensor * comb,
        int il) const {
    GGML_ASSERT(x->ne[0] == n_embd);
    GGML_ASSERT(residual->ne[1] == hparams.dsv4_hc_mult);

    if (cparams.fused_dsv4_hc_post) {
        ggml_tensor * result = ggml_dsv4_hc_post(ctx0, x, residual, post, comb);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, result, il});
        return result;
    }

    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[1];

    ggml_tensor * out = nullptr;
    for (int64_t dst = 0; dst < hc; ++dst) {
        ggml_tensor * post_dst = ggml_view_2d(ctx0, post, 1, nt, post->nb[1], dst*post->nb[0]);
        ggml_tensor * cur = ggml_mul(ctx0, x, post_dst);

        for (int64_t src = 0; src < hc; ++src) {
            ggml_tensor * res_src = ggml_view_2d(ctx0, residual, n_embd, nt, residual->nb[2], src*residual->nb[1]);
            ggml_tensor * comb_src_dst = ggml_view_2d(ctx0, comb, 1, nt, comb->nb[2],
                    dst*comb->nb[0] + src*comb->nb[1]);
            cur = ggml_add(ctx0, cur, ggml_mul(ctx0, res_src, comb_src_dst));
        }

        cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, nt);
        out = out ? ggml_concat(ctx0, out, cur, 1) : cur;
    }

    return out;
}

ggml_tensor * llama_model_deepseek4::graph::build_hc_head(
        ggml_tensor * x,
        ggml_tensor * hc_fn,
        ggml_tensor * hc_scale,
        ggml_tensor * hc_base) const {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc*n_embd;
    const int64_t nt     = x->ne[2];

    ggml_tensor * flat = ggml_reshape_2d(ctx0, x, hc_dim, nt);
    ggml_tensor * flat_norm = ggml_rms_norm(ctx0, flat, norm_rms_eps);
    ggml_tensor * mixes = build_lora_mm(hc_fn, flat_norm);
    cb(mixes, "hc_head_mixes", -1);

    ggml_tensor * pre = dsv4_hc_affine(ctx0, mixes, hc_scale, hc_base);
    pre = ggml_sigmoid(ctx0, pre);
    pre = ggml_scale_bias(ctx0, pre, 1.0f, hparams.dsv4_hc_eps);
    cb(pre, "hc_head_pre", -1);

    return build_hc_pre(x, pre, -1);
}

ggml_tensor * llama_model_deepseek4::graph::build_hca_compressed_kv_from_state(
        ggml_tensor * kv_state,
        ggml_tensor * score_state,
        ggml_tensor * state_read_idxs,
        ggml_tensor * comp_pos,
        ggml_tensor * norm,
        int64_t n_embd_head,
        const char * name,
        int il) const {
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;
    const int64_t n_blocks         = comp_pos ? comp_pos->ne[0] : 0;

    GGML_ASSERT(n_blocks > 0);
    GGML_ASSERT(state_read_idxs);
    GGML_ASSERT(state_read_idxs->ne[0] == DSV4_HCA_RATIO*n_blocks);
    GGML_ASSERT(n_embd_head >= n_embd_head_rope);

    ggml_tensor * kv = ggml_get_rows(ctx0, kv_state, state_read_idxs);
    kv = ggml_reshape_3d(ctx0, kv, n_embd_head, DSV4_HCA_RATIO, n_blocks);
    cb(kv, name, il);

    ggml_tensor * score = ggml_get_rows(ctx0, score_state, state_read_idxs);
    score = ggml_reshape_3d(ctx0, score, n_embd_head, DSV4_HCA_RATIO, n_blocks);
    cb(score, name, il);

    ggml_tensor * values = ggml_cont(ctx0, ggml_permute(ctx0, kv, 1, 0, 2, 3));
    ggml_tensor * scores = ggml_cont(ctx0, ggml_permute(ctx0, score, 1, 0, 2, 3));

    ggml_tensor * weights = ggml_soft_max(ctx0, scores);
    ggml_tensor * comp = ggml_mul(ctx0, values, weights);
    comp = ggml_sum_rows(ctx0, comp);
    comp = ggml_cont(ctx0, ggml_permute(ctx0, comp, 1, 0, 2, 3));
    cb(comp, name, il);

    comp = build_norm(comp, norm, nullptr, LLM_NORM_RMS, il);
    cb(comp, name, il);

    comp = ggml_rope_ext(ctx0, comp, comp_pos, nullptr, n_embd_head_rope, rope_type, n_ctx_orig,
            hparams.dsv4_compress_rope_base, freq_scale, ext_factor,
            dsv4_rope_attn_factor(freq_scale, ext_factor), beta_fast, beta_slow);
    comp = ggml_rope_set_offset(comp, n_embd_head_nope);
    cb(comp, name, il);

    return comp;
}

ggml_tensor * llama_model_deepseek4::graph::build_overlap_compressed_kv_from_state(
        ggml_tensor * kv_state,
        ggml_tensor * score_state,
        ggml_tensor * state_read_idxs,
        ggml_tensor * comp_pos,
        ggml_tensor * norm,
        int64_t ratio,
        int64_t n_embd_head,
        const char * name,
        int il) const {
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;
    const int64_t n_blocks         = comp_pos ? comp_pos->ne[0] : 0;

    GGML_ASSERT(n_blocks > 0);
    GGML_ASSERT(state_read_idxs);
    GGML_ASSERT(state_read_idxs->ne[0] == 2*ratio*n_blocks);
    GGML_ASSERT(kv_state->ne[0] == 2*n_embd_head);
    GGML_ASSERT(score_state->ne[0] == 2*n_embd_head);
    GGML_ASSERT(n_embd_head >= n_embd_head_rope);

    kv_state    = dsv4_append_zero_row(ctx0, kv_state,    false);
    score_state = dsv4_append_zero_row(ctx0, score_state, true);

    const int64_t n_read = ratio*n_blocks;

    ggml_tensor * kv_rows = ggml_get_rows(ctx0, kv_state, state_read_idxs);
    ggml_tensor * score_rows = ggml_get_rows(ctx0, score_state, state_read_idxs);

    ggml_tensor * kv_prev = ggml_cont(ctx0,
            ggml_view_2d(ctx0, kv_rows, n_embd_head, n_read, kv_rows->nb[1], 0));
    kv_prev = ggml_reshape_3d(ctx0, kv_prev, n_embd_head, ratio, n_blocks);
    cb(kv_prev, name, il);

    ggml_tensor * score_prev = ggml_cont(ctx0,
            ggml_view_2d(ctx0, score_rows, n_embd_head, n_read, score_rows->nb[1], 0));
    score_prev = ggml_reshape_3d(ctx0, score_prev, n_embd_head, ratio, n_blocks);
    cb(score_prev, name, il);

    ggml_tensor * kv_cur = ggml_cont(ctx0,
            ggml_view_2d(ctx0, kv_rows, n_embd_head, n_read, kv_rows->nb[1],
                n_read*kv_rows->nb[1] + ggml_row_size(kv_rows->type, n_embd_head)));
    kv_cur = ggml_reshape_3d(ctx0, kv_cur, n_embd_head, ratio, n_blocks);

    ggml_tensor * score_cur = ggml_cont(ctx0,
            ggml_view_2d(ctx0, score_rows, n_embd_head, n_read, score_rows->nb[1],
                n_read*score_rows->nb[1] + ggml_row_size(score_rows->type, n_embd_head)));
    score_cur = ggml_reshape_3d(ctx0, score_cur, n_embd_head, ratio, n_blocks);

    ggml_tensor * values = ggml_concat(ctx0, kv_prev, kv_cur, 1);
    ggml_tensor * scores = ggml_concat(ctx0, score_prev, score_cur, 1);

    values = ggml_cont(ctx0, ggml_permute(ctx0, values, 1, 0, 2, 3));
    scores = ggml_cont(ctx0, ggml_permute(ctx0, scores, 1, 0, 2, 3));

    ggml_tensor * weights = ggml_soft_max(ctx0, scores);
    ggml_tensor * comp = ggml_mul(ctx0, values, weights);
    comp = ggml_sum_rows(ctx0, comp);
    comp = ggml_cont(ctx0, ggml_permute(ctx0, comp, 1, 0, 2, 3));
    cb(comp, name, il);

    comp = build_norm(comp, norm, nullptr, LLM_NORM_RMS, il);
    cb(comp, name, il);

    comp = ggml_rope_ext(ctx0, comp, comp_pos, nullptr, n_embd_head_rope, rope_type, n_ctx_orig,
            hparams.dsv4_compress_rope_base, freq_scale, ext_factor,
            dsv4_rope_attn_factor(freq_scale, ext_factor), beta_fast, beta_slow);
    comp = ggml_rope_set_offset(comp, n_embd_head_nope);
    cb(comp, name, il);

    return comp;
}

ggml_tensor * llama_model_deepseek4::graph::build_lid_top_k(
        llm_graph_input_dsv4 * inp_dsv4,
        ggml_tensor * qr,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        int il) const {
    const auto & layer = model.layers[il];
    const auto & inp_lid = inp_dsv4->get_lid();
    const int64_t n_embd_indexer_head      = hparams.indexer_head_size;
    const int64_t n_embd_indexer_head_rope = hparams.n_rot();
    const int64_t n_embd_indexer_head_nope = n_embd_indexer_head - n_embd_indexer_head_rope;
    const int64_t n_indexer_head           = hparams.indexer_n_head;
    const int64_t nt                       = cur->ne[1];

    GGML_ASSERT(inp_lid.kq_mask);
    GGML_ASSERT(inp_lid.k_rot[il]);
    GGML_ASSERT(n_embd_indexer_head >= n_embd_indexer_head_rope);

    ggml_tensor * indexer_q = build_lora_mm(layer.indexer_attn_q_b, qr);
    indexer_q = ggml_reshape_3d(ctx0, indexer_q, n_embd_indexer_head, n_indexer_head, nt);
    cb(indexer_q, "lid_q", il);

    indexer_q = ggml_rope_ext(ctx0, indexer_q, inp_pos, nullptr, n_embd_indexer_head_rope,
            rope_type, n_ctx_orig, hparams.dsv4_compress_rope_base, freq_scale,
            ext_factor, dsv4_rope_attn_factor(freq_scale, ext_factor), beta_fast, beta_slow);
    indexer_q = ggml_rope_set_offset(indexer_q, n_embd_indexer_head_nope);
    cb(indexer_q, "lid_q_rope", il);

    indexer_q = llama_mul_mat_hadamard(ctx0, indexer_q, inp_lid.k_rot[il]);
    cb(indexer_q, "lid_q_rot", il);

    ggml_tensor * indexer_weights = build_lora_mm(layer.indexer_proj, cur);
    indexer_weights = ggml_scale(ctx0, indexer_weights, 1.0f/sqrtf(float(n_embd_indexer_head*n_indexer_head)));
    cb(indexer_weights, "lid_weights", il);

    ggml_tensor * indexer_k = inp_dsv4->mctx->get_lid()->get_k(ctx0, il);
    const int64_t n_lid = inp_lid.kq_mask->ne[0];
    GGML_ASSERT(n_lid > 0);
    GGML_ASSERT(n_lid <= indexer_k->ne[2]);

    indexer_k = ggml_view_4d(ctx0, indexer_k,
            indexer_k->ne[0], indexer_k->ne[1], n_lid, indexer_k->ne[3],
            indexer_k->nb[1], indexer_k->nb[2], indexer_k->nb[3], 0);
    cb(indexer_k, "lid_k", il);

    const int64_t n_stream = indexer_k->ne[3];
    indexer_q = ggml_view_4d(ctx0, indexer_q,
            indexer_q->ne[0], indexer_q->ne[1], indexer_q->ne[2]/n_stream, n_stream,
            indexer_q->nb[1], indexer_q->nb[2], indexer_q->nb[3]/n_stream, 0);
    indexer_weights = ggml_view_4d(ctx0, indexer_weights,
            indexer_weights->ne[0], indexer_weights->ne[1]/n_stream, indexer_weights->ne[2], n_stream,
            indexer_weights->nb[1], indexer_weights->nb[2]/n_stream, indexer_weights->nb[3]/n_stream, 0);

    ggml_tensor * indexer_score = ggml_lightning_indexer(ctx0, indexer_q, indexer_k, indexer_weights, inp_lid.kq_mask);
    cb(indexer_score, "lid_score_masked", il);

    const uint32_t n_top_k = indexer_score->ne[0] < hparams.indexer_top_k ? indexer_score->ne[0] : hparams.indexer_top_k;
    ggml_tensor * top_k = ggml_cont(ctx0, ggml_top_k(ctx0, indexer_score, n_top_k));
    cb(top_k, "lid_top_k", il);

    return top_k;
}

ggml_tensor * llama_model_deepseek4::graph::build_top_k_mask(
        ggml_tensor * kq_mask,
        ggml_tensor * top_k,
        const char * name,
        int il) const {
    GGML_ASSERT(kq_mask);
    GGML_ASSERT(top_k);

    if (cparams.fused_top_k_mask) {
        ggml_tensor * kq_mask_top_k = build_fused_top_k_mask(kq_mask, top_k, il);
        cb(kq_mask_top_k, name, il);

        return kq_mask_top_k;
    }

    ggml_tensor * kq_mask_all = ggml_fill(ctx0, kq_mask, -INFINITY);
    kq_mask_all = ggml_view_4d(ctx0, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], kq_mask_all->ne[3],
            kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);

    ggml_tensor * top_k_3d = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1,
            top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32, 1, top_k_3d->ne[0], top_k_3d->ne[1], top_k_3d->ne[2]);
    zeros = ggml_fill(ctx0, zeros, 0.0f);

    ggml_tensor * kq_mask_top_k = ggml_set_rows(ctx0, kq_mask_all, zeros, top_k_3d);
    kq_mask_top_k = ggml_view_4d(ctx0, kq_mask_top_k,
            kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, kq_mask_top_k->ne[3],
            kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);

    kq_mask_top_k = ggml_add(ctx0, kq_mask_top_k, kq_mask);
    cb(kq_mask_top_k, name, il);

    return kq_mask_top_k;
}

ggml_tensor * llama_model_deepseek4::graph::build_csa_lid_attention(
        llm_graph_input_dsv4 * inp_dsv4,
        llm_graph_input_dsv4_raw * inp_attn,
        ggml_tensor * q,
        ggml_tensor * kv,
        ggml_tensor * qr,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        ggml_tensor * sinks,
        float kq_scale,
        int il) const {
    const auto & inp_csa = inp_dsv4->get_csa();
    GGML_ASSERT(inp_csa.kq_mask);

    ggml_tensor * top_k = build_lid_top_k(inp_dsv4, qr, cur, inp_pos, il);

    ggml_tensor * k_rot = inp_attn->self_k_rot[il];
    if (k_rot) {
        q  = llama_mul_mat_hadamard(ctx0, q, k_rot);
        kv = llama_mul_mat_hadamard(ctx0, kv, k_rot);
    }

    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, kv);

    const llama_kv_cache_dsv4_raw_context * mctx_raw = inp_attn->mctx;

    ggml_build_forward_expand(gf, mctx_raw->cpy_k(ctx0, kv, inp_attn->get_k_idxs(), il));

    ggml_tensor * raw_k = mctx_raw->get_k(ctx0, il);
    cb(raw_k, "csa_raw_k", il);

    ggml_tensor * csa_k = inp_dsv4->mctx->get_csa()->get_k(ctx0, il);
    const int64_t n_csa = inp_csa.kq_mask->ne[0];
    GGML_ASSERT(n_csa > 0);
    GGML_ASSERT(n_csa <= csa_k->ne[2]);

    csa_k = ggml_view_4d(ctx0, csa_k,
            csa_k->ne[0], csa_k->ne[1], n_csa, csa_k->ne[3],
            csa_k->nb[1], csa_k->nb[2], csa_k->nb[3], 0);
    cb(csa_k, "csa_comp_k", il);

    ggml_tensor * k_all = ggml_concat(ctx0, raw_k, csa_k, 2);
    cb(k_all, "csa_k_all", il);

    ggml_tensor * raw_mask = inp_attn->self_attn_mask.raw;
    ggml_tensor * csa_mask = build_top_k_mask(inp_csa.kq_mask, top_k, "csa_top_k_mask", il);

    ggml_tensor * kq_mask = ggml_concat(ctx0, raw_mask, csa_mask, 0);
    cb(kq_mask, "csa_lid_kq_mask", il);

    const int64_t n_kv_max = std::min<int64_t>(raw_mask->ne[0], hparams.n_swa) + top_k->ne[0];
    ggml_tensor * out = build_attn_mha(q, k_all, k_all, kq_mask, nullptr, nullptr, nullptr, sinks, nullptr, n_kv_max, kq_scale, il);
    if (k_rot) {
        out = llama_mul_mat_hadamard(ctx0, out, k_rot);
    }
    cb(out, "attn_csa_lid", il);

    return out;
}

ggml_tensor * llama_model_deepseek4::graph::build_hca_attention(
        llm_graph_input_dsv4 * inp_dsv4,
        llm_graph_input_dsv4_raw * inp_attn,
        ggml_tensor * q,
        ggml_tensor * kv,
        ggml_tensor * sinks,
        float kq_scale,
        int il) const {
    const auto & inp_hca = inp_dsv4->get_hca();
    GGML_ASSERT(inp_hca.kq_mask);

    ggml_tensor * k_rot = inp_attn->self_k_rot[il];
    if (k_rot) {
        q  = llama_mul_mat_hadamard(ctx0, q, k_rot);
        kv = llama_mul_mat_hadamard(ctx0, kv, k_rot);
    }

    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, kv);

    const llama_kv_cache_dsv4_raw_context * mctx_raw = inp_attn->mctx;

    ggml_build_forward_expand(gf, mctx_raw->cpy_k(ctx0, kv, inp_attn->get_k_idxs(), il));

    ggml_tensor * raw_k = mctx_raw->get_k(ctx0, il);
    cb(raw_k, "hca_raw_k", il);

    ggml_tensor * hca_k = inp_dsv4->mctx->get_hca()->get_k(ctx0, il);
    const int64_t n_hca = inp_hca.kq_mask->ne[0];
    GGML_ASSERT(n_hca > 0);
    GGML_ASSERT(n_hca <= hca_k->ne[2]);

    hca_k = ggml_view_4d(ctx0, hca_k,
            hca_k->ne[0], hca_k->ne[1], n_hca, hca_k->ne[3],
            hca_k->nb[1], hca_k->nb[2], hca_k->nb[3], 0);
    cb(hca_k, "hca_comp_k", il);

    ggml_tensor * k_all = ggml_concat(ctx0, raw_k, hca_k, 2);
    cb(k_all, "hca_k_all", il);

    ggml_tensor * raw_mask = inp_attn->self_attn_mask.raw;
    ggml_tensor * hca_mask = inp_hca.kq_mask;

    ggml_tensor * kq_mask = ggml_concat(ctx0, raw_mask, hca_mask, 0);
    cb(kq_mask, "hca_kq_mask", il);

    ggml_tensor * out = build_attn_mha(q, k_all, k_all, kq_mask, nullptr, nullptr, nullptr, sinks, nullptr, 0, kq_scale, il);
    if (k_rot) {
        out = llama_mul_mat_hadamard(ctx0, out, k_rot);
    }
    cb(out, "attn_hca", il);

    return out;
}

ggml_tensor * llama_model_deepseek4::graph::build_raw_attention(
        llm_graph_input_dsv4_raw * inp_attn,
        ggml_tensor * q,
        ggml_tensor * kv,
        ggml_tensor * sinks,
        float kq_scale,
        int il) const {
    GGML_ASSERT(hparams.is_swa(il));

    ggml_tensor * k_rot = inp_attn->self_k_rot[il];

    if (k_rot) {
        q  = llama_mul_mat_hadamard(ctx0, q, k_rot);
        kv = llama_mul_mat_hadamard(ctx0, kv, k_rot);
    }

    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, kv);

    const llama_kv_cache_dsv4_raw_context * mctx_cur = inp_attn->mctx;

    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, kv, inp_attn->get_k_idxs(), il));

    ggml_tensor * kq_mask = inp_attn->self_attn_mask.raw;

    ggml_tensor * k = mctx_cur->get_k(ctx0, il);

    ggml_tensor * out = build_attn_mha(q, k, k, kq_mask, nullptr, nullptr, nullptr, sinks, nullptr, 0, kq_scale, il);
    if (k_rot) {
        out = llama_mul_mat_hadamard(ctx0, out, k_rot);
    }
    cb(out, "attn_raw", il);

    return out;
}

ggml_tensor * llama_model_deepseek4::graph::build_attention(
        llm_graph_input_dsv4 * inp_dsv4,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        int il) const {
    return build_attention_impl(inp_dsv4, nullptr, cur, inp_pos, il);
}

ggml_tensor * llama_model_deepseek4::graph::build_attention(
        llm_graph_input_attn_k_iswa * inp_mtp,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        int il) const {
    return build_attention_impl(nullptr, inp_mtp, cur, inp_pos, il);
}

ggml_tensor * llama_model_deepseek4::graph::build_attention_impl(
        llm_graph_input_dsv4 * inp_dsv4,
        llm_graph_input_attn_k_iswa * inp_mtp,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        int il) const {
    GGML_ASSERT((inp_dsv4 == nullptr) != (inp_mtp == nullptr));

    const auto & layer = model.layers[il];
    llm_graph_input_dsv4_raw * inp_attn = inp_dsv4 ? inp_dsv4->get_raw() : nullptr;

    const int64_t n_embd_head      = hparams.n_embd_head_k();
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;
    const int64_t n_groups         = hparams.dsv4_o_group_count;
    const int64_t n_heads_group    = n_head / n_groups;
    const int64_t o_lora_rank      = hparams.dsv4_o_lora_rank;
    const int64_t o_group_dim      = n_heads_group*n_embd_head;
    const int64_t nt               = cur->ne[1];

    GGML_ASSERT(n_embd_head == n_embd_head_v);
    GGML_ASSERT(n_head % n_groups == 0);

    const bool use_compress_rope = hparams.dsv4_compress_ratios[il] != 0;
    const float freq_base_l      = use_compress_rope ? hparams.dsv4_compress_rope_base : freq_base;
    const float freq_scale_l     = use_compress_rope ? freq_scale : 1.0f;
    const float ext_factor_l     = use_compress_rope ? ext_factor : 0.0f;
    const float attn_factor_l    = dsv4_rope_attn_factor(freq_scale_l, ext_factor_l);
    const float beta_fast_l      = use_compress_rope ? beta_fast : 0.0f;
    const float beta_slow_l      = use_compress_rope ? beta_slow : 0.0f;
    const int32_t n_ctx_orig_l   = use_compress_rope ? n_ctx_orig : 0;

    ggml_tensor * qr = build_lora_mm(layer.wq_a, cur);
    cb(qr, "qr", il);

    qr = build_norm(qr, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
    cb(qr, "qr_norm", il);

    ggml_tensor * q = build_lora_mm(layer.wq_b, qr);
    q = ggml_reshape_3d(ctx0, q, n_embd_head, n_head, nt);
    q = ggml_rms_norm(ctx0, q, norm_rms_eps);
    cb(q, "q_norm", il);

    q = ggml_rope_ext(ctx0, q, inp_pos, nullptr, n_embd_head_rope, rope_type, n_ctx_orig_l,
            freq_base_l, freq_scale_l, ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
    q = ggml_rope_set_offset(q, n_embd_head_nope);
    cb(q, "q", il);

    ggml_tensor * kv = build_lora_mm(layer.wkv, cur);
    kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
    kv = ggml_reshape_3d(ctx0, kv, n_embd_head, 1, nt);
    cb(kv, "kv_norm", il);

    kv = ggml_rope_ext(ctx0, kv, inp_pos, nullptr, n_embd_head_rope, rope_type, n_ctx_orig_l,
            freq_base_l, freq_scale_l, ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
    kv = ggml_rope_set_offset(kv, n_embd_head_nope);
    cb(kv, "kv", il);

    const int64_t ratio = hparams.dsv4_compress_ratios[il];
    GGML_ASSERT(inp_dsv4 || ratio == 0);

    ggml_tensor * hca_state_kv    = nullptr;
    ggml_tensor * hca_state_score = nullptr;
    ggml_tensor * hca_source_kv   = nullptr;
    ggml_tensor * hca_source_score = nullptr;
    if (ratio == DSV4_HCA_RATIO && inp_dsv4->get_hca().state_pos) {
        hca_state_kv = build_lora_mm(layer.attn_comp_wkv, cur);
        cb(hca_state_kv, "hca_state_kv", il);

        hca_state_score = build_lora_mm(layer.attn_comp_wgate, cur);
        cb(hca_state_score, "hca_state_score", il);

        ggml_tensor * ape = layer.attn_comp_ape;

        ggml_tensor * ape_rows = ggml_get_rows(ctx0, ape, inp_dsv4->get_hca().state_pos);
        hca_state_score = ggml_add(ctx0, hca_state_score, ape_rows);
        cb(hca_state_score, "hca_state_score_ape", il);

    }

    if (ratio == DSV4_CSA_RATIO && inp_dsv4->get_csa().state_pos) {
        ggml_tensor * csa_state_kv = build_lora_mm(layer.attn_comp_wkv, cur);
        cb(csa_state_kv, "csa_state_kv", il);

        ggml_tensor * csa_state_score = build_lora_mm(layer.attn_comp_wgate, cur);
        cb(csa_state_score, "csa_state_score", il);

        ggml_tensor * csa_ape = layer.attn_comp_ape;

        ggml_tensor * csa_ape_rows = ggml_get_rows(ctx0, csa_ape, inp_dsv4->get_csa().state_pos);
        csa_state_score = ggml_add(ctx0, csa_state_score, csa_ape_rows);
        cb(csa_state_score, "csa_state_score_ape", il);

        GGML_ASSERT(inp_dsv4->get_csa().state_write_idxs);

        const auto * csa_state = inp_dsv4->mctx->get_csa_state();
        const dsv4_state_tensors csa_restored = dsv4_build_state_restore(
                ctx0, inp_dsv4->get_csa(), csa_state, il);
        ggml_tensor * csa_base_kv = dsv4_view_2d(
                ctx0, csa_restored.kv, csa_restored.kv->ne[0], csa_state->get_n_rows(), 0);
        ggml_tensor * csa_base_score = dsv4_view_2d(
                ctx0, csa_restored.score, csa_restored.score->ne[0], csa_state->get_n_rows(), 0);

        ggml_tensor * csa_source_kv = ggml_concat(ctx0, csa_base_kv, csa_state_kv, 1);
        ggml_tensor * csa_source_score = ggml_concat(ctx0, csa_base_score, csa_state_score, 1);

        ggml_tensor * kv_comp_csa_state = build_overlap_compressed_kv_from_state(
                csa_source_kv,
                csa_source_score,
                inp_dsv4->get_csa().state_read_idxs,
                inp_dsv4->get_csa().state_write_pos,
                layer.attn_comp_norm,
                DSV4_CSA_RATIO,
                n_embd_head,
                "csa_state_compress",
                il);

        if (inp_dsv4->get_csa().k_rot[il]) {
            kv_comp_csa_state = llama_mul_mat_hadamard(ctx0, kv_comp_csa_state, inp_dsv4->get_csa().k_rot[il]);
            cb(kv_comp_csa_state, "csa_state_compress_rot", il);
        }

        ggml_build_forward_expand(gf, inp_dsv4->mctx->get_csa()->cpy_k(ctx0,
                    kv_comp_csa_state, inp_dsv4->get_csa().state_write_idxs, il));

        ggml_tensor * csa_snapshot_source_kv = ggml_concat(ctx0,
                csa_restored.kv, csa_state_kv, 1);
        ggml_tensor * csa_snapshot_source_score = ggml_concat(ctx0,
                csa_restored.score, csa_state_score, 1);

        const dsv4_state_tensors csa_snapshot = dsv4_build_state_snapshot(
                ctx0, inp_dsv4->get_csa(), csa_state, csa_snapshot_source_kv, csa_snapshot_source_score, il);
        if (csa_snapshot.kv != nullptr) {
            ggml_build_forward_expand(gf, csa_snapshot.kv);
        }
        if (csa_snapshot.score != nullptr) {
            ggml_build_forward_expand(gf, csa_snapshot.score);
        }

        ggml_tensor * csa_persist_kv = ggml_get_rows(ctx0, csa_state_kv, inp_dsv4->get_csa().state_persist_src_idxs);
        ggml_tensor * csa_persist_score = ggml_get_rows(ctx0, csa_state_score, inp_dsv4->get_csa().state_persist_src_idxs);

        csa_state_kv = inp_dsv4->mctx->get_csa_state()->cpy_kv(ctx0,
                csa_persist_kv, inp_dsv4->get_csa().state_persist_dst_idxs, il);
        csa_state_score = inp_dsv4->mctx->get_csa_state()->cpy_score(ctx0,
                csa_persist_score, inp_dsv4->get_csa().state_persist_dst_idxs, il);

        ggml_build_forward_expand(gf, csa_state_kv);
        ggml_build_forward_expand(gf, csa_state_score);

        ggml_tensor * lid_state_kv = build_lora_mm(layer.indexer_comp_wkv, cur);
        cb(lid_state_kv, "lid_state_kv", il);

        ggml_tensor * lid_state_score = build_lora_mm(layer.indexer_comp_wgate, cur);
        cb(lid_state_score, "lid_state_score", il);

        ggml_tensor * lid_ape = layer.indexer_comp_ape;

        ggml_tensor * lid_ape_rows = ggml_get_rows(ctx0, lid_ape, inp_dsv4->get_lid().state_pos);
        lid_state_score = ggml_add(ctx0, lid_state_score, lid_ape_rows);
        cb(lid_state_score, "lid_state_score_ape", il);

        GGML_ASSERT(inp_dsv4->get_lid().state_write_idxs);

        const auto * lid_state = inp_dsv4->mctx->get_lid_state();
        const dsv4_state_tensors lid_restored = dsv4_build_state_restore(
                ctx0, inp_dsv4->get_lid(), lid_state, il);
        ggml_tensor * lid_base_kv = dsv4_view_2d(
                ctx0, lid_restored.kv, lid_restored.kv->ne[0], lid_state->get_n_rows(), 0);
        ggml_tensor * lid_base_score = dsv4_view_2d(
                ctx0, lid_restored.score, lid_restored.score->ne[0], lid_state->get_n_rows(), 0);

        ggml_tensor * lid_source_kv = ggml_concat(ctx0, lid_base_kv, lid_state_kv, 1);
        ggml_tensor * lid_source_score = ggml_concat(ctx0, lid_base_score, lid_state_score, 1);

        ggml_tensor * kv_comp_lid_state = build_overlap_compressed_kv_from_state(
                lid_source_kv,
                lid_source_score,
                inp_dsv4->get_lid().state_read_idxs,
                inp_dsv4->get_lid().state_write_pos,
                layer.indexer_comp_norm,
                DSV4_CSA_RATIO,
                hparams.indexer_head_size,
                "lid_state_compress",
                il);

        if (inp_dsv4->get_lid().k_rot[il]) {
            kv_comp_lid_state = llama_mul_mat_hadamard(ctx0, kv_comp_lid_state, inp_dsv4->get_lid().k_rot[il]);
            cb(kv_comp_lid_state, "lid_state_compress_rot", il);
        }

        ggml_build_forward_expand(gf, inp_dsv4->mctx->get_lid()->cpy_k(ctx0,
                    kv_comp_lid_state, inp_dsv4->get_lid().state_write_idxs, il));

        ggml_tensor * lid_snapshot_source_kv = ggml_concat(ctx0,
                lid_restored.kv, lid_state_kv, 1);
        ggml_tensor * lid_snapshot_source_score = ggml_concat(ctx0,
                lid_restored.score, lid_state_score, 1);

        const dsv4_state_tensors lid_snapshot = dsv4_build_state_snapshot(
                ctx0, inp_dsv4->get_lid(), lid_state, lid_snapshot_source_kv, lid_snapshot_source_score, il);
        if (lid_snapshot.kv != nullptr) {
            ggml_build_forward_expand(gf, lid_snapshot.kv);
        }
        if (lid_snapshot.score != nullptr) {
            ggml_build_forward_expand(gf, lid_snapshot.score);
        }

        ggml_tensor * lid_persist_kv = ggml_get_rows(ctx0, lid_state_kv, inp_dsv4->get_lid().state_persist_src_idxs);
        ggml_tensor * lid_persist_score = ggml_get_rows(ctx0, lid_state_score, inp_dsv4->get_lid().state_persist_src_idxs);

        lid_state_kv = inp_dsv4->mctx->get_lid_state()->cpy_kv(ctx0,
                lid_persist_kv, inp_dsv4->get_lid().state_persist_dst_idxs, il);
        lid_state_score = inp_dsv4->mctx->get_lid_state()->cpy_score(ctx0,
                lid_persist_score, inp_dsv4->get_lid().state_persist_dst_idxs, il);

        ggml_build_forward_expand(gf, lid_state_kv);
        ggml_build_forward_expand(gf, lid_state_score);
    }

    const llama_dsv4_comp_state * hca_state = nullptr;
    dsv4_state_tensors hca_restored = {};
    if (ratio == DSV4_HCA_RATIO && inp_dsv4->get_hca().state_write_idxs) {
        GGML_ASSERT(hca_state_kv);
        GGML_ASSERT(hca_state_score);

        hca_state = inp_dsv4->mctx->get_hca_state();
        hca_restored = dsv4_build_state_restore(ctx0, inp_dsv4->get_hca(), hca_state, il);
        ggml_tensor * hca_base_kv = dsv4_view_2d(
                ctx0, hca_restored.kv, hca_restored.kv->ne[0], hca_state->get_n_rows(), 0);
        ggml_tensor * hca_base_score = dsv4_view_2d(
                ctx0, hca_restored.score, hca_restored.score->ne[0], hca_state->get_n_rows(), 0);

        hca_source_kv = ggml_concat(ctx0, hca_base_kv, hca_state_kv, 1);
        hca_source_score = ggml_concat(ctx0, hca_base_score, hca_state_score, 1);

        ggml_tensor * kv_comp_hca = build_hca_compressed_kv_from_state(
                hca_source_kv,
                hca_source_score,
                inp_dsv4->get_hca().state_read_idxs,
                inp_dsv4->get_hca().state_write_pos,
                layer.attn_comp_norm,
                n_embd_head,
                "hca_state_compress",
                il);

        if (inp_dsv4->get_hca().k_rot[il]) {
            kv_comp_hca = llama_mul_mat_hadamard(ctx0, kv_comp_hca, inp_dsv4->get_hca().k_rot[il]);
            cb(kv_comp_hca, "hca_state_compress_rot", il);
        }

        ggml_build_forward_expand(gf, inp_dsv4->mctx->get_hca()->cpy_k(ctx0,
                    kv_comp_hca, inp_dsv4->get_hca().state_write_idxs, il));
    }

    if (ratio == DSV4_HCA_RATIO && inp_dsv4->get_hca().state_pos) {
        GGML_ASSERT(hca_state_kv);
        GGML_ASSERT(hca_state_score);

        if (hca_state == nullptr) {
            hca_state = inp_dsv4->mctx->get_hca_state();
        }
        if (hca_restored.kv == nullptr) {
            hca_restored = dsv4_build_state_restore(ctx0, inp_dsv4->get_hca(), hca_state, il);
        }
        if (hca_source_kv == nullptr || hca_source_score == nullptr) {
            ggml_tensor * hca_base_kv = dsv4_view_2d(
                    ctx0, hca_restored.kv, hca_restored.kv->ne[0], hca_state->get_n_rows(), 0);
            ggml_tensor * hca_base_score = dsv4_view_2d(
                    ctx0, hca_restored.score, hca_restored.score->ne[0], hca_state->get_n_rows(), 0);

            hca_source_kv = ggml_concat(ctx0, hca_base_kv, hca_state_kv, 1);
            hca_source_score = ggml_concat(ctx0, hca_base_score, hca_state_score, 1);
        }

        ggml_tensor * hca_snapshot_source_kv = ggml_concat(ctx0,
                hca_restored.kv, hca_state_kv, 1);
        ggml_tensor * hca_snapshot_source_score = ggml_concat(ctx0,
                hca_restored.score, hca_state_score, 1);

        const dsv4_state_tensors hca_snapshot = dsv4_build_state_snapshot(
                ctx0, inp_dsv4->get_hca(), hca_state, hca_snapshot_source_kv, hca_snapshot_source_score, il);
        if (hca_snapshot.kv != nullptr) {
            ggml_build_forward_expand(gf, hca_snapshot.kv);
        }
        if (hca_snapshot.score != nullptr) {
            ggml_build_forward_expand(gf, hca_snapshot.score);
        }

        ggml_tensor * hca_persist_kv = ggml_get_rows(ctx0, hca_state_kv, inp_dsv4->get_hca().state_persist_src_idxs);
        ggml_tensor * hca_persist_score = ggml_get_rows(ctx0, hca_state_score, inp_dsv4->get_hca().state_persist_src_idxs);

        hca_state_kv = inp_dsv4->mctx->get_hca_state()->cpy_kv(ctx0,
                hca_persist_kv, inp_dsv4->get_hca().state_persist_dst_idxs, il);
        hca_state_score = inp_dsv4->mctx->get_hca_state()->cpy_score(ctx0,
                hca_persist_score, inp_dsv4->get_hca().state_persist_dst_idxs, il);

        ggml_build_forward_expand(gf, hca_state_kv);
        ggml_build_forward_expand(gf, hca_state_score);
    }

    ggml_tensor * out = nullptr;
    if (inp_mtp) {
        out = build_attn(inp_mtp,
                nullptr, nullptr,
                q, kv, kv,
                nullptr, layer.attn_sinks, nullptr,
                1.0f/sqrtf(float(n_embd_head)), il);
        cb(out, "attn_raw", il);
    } else if (ratio == DSV4_CSA_RATIO &&
            inp_dsv4->get_csa().kq_mask &&
            inp_dsv4->get_lid().kq_mask &&
            inp_dsv4->get_lid().k_rot[il]) {
        out = build_csa_lid_attention(inp_dsv4, inp_attn, q, kv, qr, cur, inp_pos, layer.attn_sinks,
                1.0f/sqrtf(float(n_embd_head)), il);
    } else if (ratio == DSV4_HCA_RATIO &&
            inp_dsv4->get_hca().kq_mask) {
        out = build_hca_attention(inp_dsv4, inp_attn, q, kv, layer.attn_sinks,
                1.0f/sqrtf(float(n_embd_head)), il);
    } else {
        out = build_raw_attention(inp_attn, q, kv, layer.attn_sinks,
                1.0f/sqrtf(float(n_embd_head)), il);
    }

    out = ggml_reshape_3d(ctx0, out, n_embd_head, n_head, nt);
    out = ggml_rope_ext_back(ctx0, out, inp_pos, nullptr, n_embd_head_rope, rope_type, n_ctx_orig_l,
            freq_base_l, freq_scale_l, ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
    out = ggml_rope_set_offset(out, n_embd_head_nope);
    cb(out, "attn_derope", il);

    out = ggml_reshape_3d(ctx0, out, o_group_dim, n_groups, nt);
    out = ggml_permute(ctx0, out, 0, 2, 1, 3);
    ggml_tensor * oa = build_lora_mm(layer.wo_a, out);
    cb(oa, "attn_wo_a", il);
    oa = ggml_permute(ctx0, oa, 0, 2, 1, 3);
    oa = ggml_cont_2d(ctx0, oa, o_lora_rank*n_groups, nt);

    out = build_lora_mm(layer.wo_b, oa);
    cb(out, "attn_out", il);

    return out;
}

llama_model_deepseek4::graph::graph(const llm_graph_params & params) :
    llm_graph_context(params) {
    ggml_tensor * cur;

    ggml_tensor * inp = build_inp_embd(model.tok_embd);
    ggml_tensor * inp_pos = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();
    llm_graph_input_dsv4 * inp_dsv4 = build_inp_dsv4();
    llm_graph_input_dsv4_raw * inp_attn = inp_dsv4->get_raw();
    ggml_build_forward_expand(gf, inp_attn->self_attn_mask.raw);

    const int64_t hc = hparams.dsv4_hc_mult;
    ggml_tensor * inpL = ggml_reshape_3d(ctx0, inp, n_embd, 1, n_tokens);
    inpL = ggml_repeat_4d(ctx0, inpL, n_embd, hc, n_tokens, 1);
    cb(inpL, "hc_init", -1);

    for (int il = 0; il < n_layer; ++il) {
        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = build_hc_mean(inpL);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        ggml_tensor * residual = inpL;
        const hc_pre attn_hc = build_hc_pre(inpL,
                model.layers[il].hc_attn_fn,
                model.layers[il].hc_attn_scale,
                model.layers[il].hc_attn_base,
                il);
        cur = attn_hc.cur;
        cb(cur, "hc_attn_pre", il);

        cur = build_norm(cur, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        cur = build_attention(inp_dsv4, cur, inp_pos, il);

        inpL = build_hc_post(cur, residual, attn_hc.post, attn_hc.comb, il);
        cb(inpL, "hc_attn_post", il);

        residual = inpL;
        const hc_pre ffn_hc = build_hc_pre(inpL,
                model.layers[il].hc_ffn_fn,
                model.layers[il].hc_ffn_scale,
                model.layers[il].hc_ffn_base,
                il);
        cur = ffn_hc.cur;
        cb(cur, "hc_ffn_pre", il);

        ggml_build_forward_expand(gf, residual);
        ggml_build_forward_expand(gf, ffn_hc.post);
        ggml_build_forward_expand(gf, ffn_hc.comb);

        cur = build_norm(cur, model.layers[il].ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        const auto & layer = model.layers[il];
        ggml_tensor * selected_experts = nullptr;
        ggml_tensor * exp_probs_b = layer.ffn_exp_probs_b;

        // may apply exp_probs_b_vl is input is from mtmd
        ASSERT_EMBD_OR_TOKEN(ubatch);
        const bool is_media = ubatch.embd != nullptr;
        if (is_media) {
            if (layer.ffn_exp_probs_b_vl) {
                exp_probs_b = layer.ffn_exp_probs_b_vl;
            }
        } else if ((uint32_t) il < hparams.dsv4_hash_layer_count) {
            selected_experts = ggml_get_rows(ctx0, layer.ffn_gate_tid2eid, res->t_inp_tokens);
            exp_probs_b = nullptr;
        }

        ggml_tensor * moe_out = build_moe_ffn(cur,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                exp_probs_b,
                n_expert, hparams.n_expert_used(),
                LLM_FFN_SILU, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il,
                nullptr,
                nullptr,
                selected_experts);
        cb(moe_out, "ffn_moe_out", il);

        ggml_tensor * ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp, nullptr,
                layer.ffn_gate_shexp, nullptr,
                layer.ffn_down_shexp, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);

        inpL = build_hc_post(cur, residual, ffn_hc.post, ffn_hc.comb, il);
        inpL = build_cvec(inpL, il);
        cb(inpL, "l_last", il);
    }

    if ((size_t) n_layer < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[n_layer]) {
        res->t_layer_inp[n_layer] = build_hc_mean(inpL);
        cb(res->t_layer_inp[n_layer], "layer_inp", n_layer);
        ggml_build_forward_expand(gf, res->t_layer_inp[n_layer]);
    }

    ggml_tensor * flat = ggml_reshape_2d(ctx0, inpL, n_embd*hc, n_tokens);
    ggml_tensor * flat_out = inp_out_ids ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;

    ggml_tensor * h_nextn = cparams.embeddings_nextn_masked ? flat_out : inpL;
    cb(h_nextn, "h_nextn", -1);
    res->t_h_nextn = h_nextn;

    if (inp_out_ids) {
        inpL = ggml_reshape_3d(ctx0, flat_out, n_embd, hc, n_outputs);
    }

    cur = build_hc_head(inpL, model.hc_head_fn, model.hc_head_scale, model.hc_head_base);
    cb(cur, "hc_head", -1);

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}


llama_model_deepseek4::graph_mtp::graph_mtp(const llm_graph_params & params) :
    graph(params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn > 0 && "DEEPSEEK4 MTP requires n_layer_nextn > 0");
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "DEEPSEEK4 MTP currently only supports a single MTP block");
    GGML_ASSERT(cparams.nextn_layer_offset >= 0 &&
            cparams.nextn_layer_offset < (int) hparams.n_layer_nextn &&
            "nextn_layer_offset out of range [0, n_layer_nextn)");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc = hparams.dsv4_hc_mult;
    GGML_ASSERT(hparams.n_embd_nextn() == (uint32_t) (n_embd*hc) && "DEEPSEEK4 MTP hidden width mismatch");

    const int il = hparams.n_layer() + cparams.nextn_layer_offset;
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm   && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm   && "MTP block missing nextn.hnorm");

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_nextn());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_nextn());

    ggml_tensor * tok_embd;
    if (ubatch.token) {
        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;

        tok_embd = ggml_get_rows(ctx0, tok_embd_w, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h_state = ggml_reshape_3d(ctx0, inp->h, n_embd, hc, n_tokens);
    cb(h_state, "mtp_h_state", il);

    res->add_input(std::move(inp));

    ggml_tensor * inp_pos = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();
    llm_graph_input_attn_k_iswa * inp_attn = build_attn_inp_k_iswa();

    ggml_tensor * h_norm = build_norm(h_state, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens);
    e_norm = ggml_repeat_4d(ctx0, e_norm, n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * concat = ggml_concat(ctx0, e_norm, h_norm, 0);
    cb(concat, "mtp_concat", il);

    ggml_tensor * inpL = build_lora_mm(layer.nextn.eh_proj, concat);
    cb(inpL, "mtp_eh_proj", il);

    ggml_tensor * residual = inpL;
    hc_pre attn_hc = build_hc_pre(inpL,
            layer.hc_attn_fn,
            layer.hc_attn_scale,
            layer.hc_attn_base,
            il);
    ggml_tensor * cur = attn_hc.cur;
    cb(cur, "mtp_hc_attn_pre", il);

    cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_norm", il);

    cur = build_attention(inp_attn, cur, inp_pos, il);

    inpL = build_hc_post(cur, residual, attn_hc.post, attn_hc.comb, il);
    cb(inpL, "mtp_hc_attn_post", il);

    residual = inpL;
    hc_pre ffn_hc = build_hc_pre(inpL,
            layer.hc_ffn_fn,
            layer.hc_ffn_scale,
            layer.hc_ffn_base,
            il);
    cur = ffn_hc.cur;
    cb(cur, "mtp_hc_ffn_pre", il);

    cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_ffn_norm", il);

    GGML_ASSERT((uint32_t) il >= hparams.dsv4_hash_layer_count && "DEEPSEEK4 MTP does not support hash-routed MTP blocks");
    ggml_tensor * moe_out = build_moe_ffn(cur,
            layer.ffn_gate_inp,
            layer.ffn_up_exps,
            layer.ffn_gate_exps,
            layer.ffn_down_exps,
            layer.ffn_exp_probs_b,
            n_expert, hparams.n_expert_used(),
            LLM_FFN_SILU, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il);
    cb(moe_out, "mtp_ffn_moe_out", il);

    ggml_tensor * ffn_shexp = build_ffn(cur,
            layer.ffn_up_shexp, nullptr,
            layer.ffn_gate_shexp, nullptr,
            layer.ffn_down_shexp, nullptr,
            nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(ffn_shexp, "mtp_ffn_shexp", il);

    cur = ggml_add(ctx0, moe_out, ffn_shexp);
    cb(cur, "mtp_ffn_out", il);

    inpL = build_hc_post(cur, residual, ffn_hc.post, ffn_hc.comb, il);
    inpL = build_cvec(inpL, il);
    cb(inpL, "mtp_l_out", il);

    ggml_tensor * flat = ggml_reshape_2d(ctx0, inpL, n_embd*hc, n_tokens);
    ggml_tensor * h_nextn = ggml_get_rows(ctx0, flat, inp_out_ids);
    cb(h_nextn, "h_nextn", -1);
    res->t_h_nextn = h_nextn;

    inpL = ggml_reshape_3d(ctx0, h_nextn, n_embd, hc, n_outputs);

    cur = build_hc_head(inpL, model.hc_head_fn, model.hc_head_scale, model.hc_head_base);
    cb(cur, "mtp_hc_head", -1);

    ggml_tensor * head_norm_w = layer.nextn.shared_head_norm ? layer.nextn.shared_head_norm : model.output_norm;
    GGML_ASSERT(head_norm_w && "DEEPSEEK4 MTP missing shared head norm");
    cur = build_norm(cur, head_norm_w, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "mtp_shared_head_norm", -1);
    res->t_embd = cur;

    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    GGML_ASSERT(head_w && "DEEPSEEK4 MTP missing LM head");
    cur = build_lora_mm(head_w, cur);
    cb(cur, "result_output", -1);

    res->t_logits = cur;
}
