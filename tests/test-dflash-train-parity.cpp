// Regression test for tools/dflash-train/main.cpp <-> src/models/dflash.cpp parity:
//   1. Batch-size invariance (batch_size=2 matches individual batch_size=1 runs on every slot),
//      catching block_embs [n_embd, batch, block] vs [n_embd, block, batch] transpose bugs.
//   2. Per-head MHA (n_head == n_head_kv) & GQA (n_head_kv < n_head) attention parity against
//      an independent C++ reference matching src/models/dflash.cpp (DFLARE ctx_mix/ctx_norm +
//      per-head QK RMSNorm + NeoX RoPE + non-causal attention + SwiGLU FFN + output_norm).

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

static void rms_norm_ref(const float * x, const float * w, float * y, int n, float eps) {
    double s2 = 0.0;
    for (int i = 0; i < n; ++i) s2 += (double)x[i] * (double)x[i];
    const float inv = 1.0f / std::sqrt((float)(s2 / (double)n) + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
}

// NeoX RoPE (split-half pairs (i, i + head_dim/2), mode = GGML_ROPE_TYPE_NEOX = 2)
static void rope_neox_ref(float * v, int head_dim, int pos, float theta) {
    const int half = head_dim / 2;
    for (int i = 0; i < half; ++i) {
        const float freq  = std::pow(theta, -2.0f * (float)i / (float)head_dim);
        const float angle = (float)pos * freq;
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const float x0 = v[i];
        const float x1 = v[i + half];
        v[i]        = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
    }
}

static void matvec_ref(const float * W, const float * x, float * y, int d_in, int d_out) {
    for (int o = 0; o < d_out; ++o) {
        double acc = 0.0;
        const float * row = W + (size_t)o * (size_t)d_in;
        for (int k = 0; k < d_in; ++k) acc += (double)row[k] * (double)x[k];
        y[o] = (float)acc;
    }
}

struct tiny_dflash_weights {
    int n_embd;
    int n_head;
    int n_head_kv;
    int head_dim;
    int n_ff;
    int n_feat_layers;
    int n_vocab;
    float norm_eps   = 1e-5f;
    float rope_theta = 10000.0f;

    std::vector<float> tok_embd;   // [n_embd, n_vocab]
    std::vector<float> output;     // [n_embd, n_vocab]
    std::vector<float> out_norm;   // [n_embd]
    std::vector<float> ctx_mix;    // [n_feat_layers]
    std::vector<float> ctx_norm;   // [n_embd]
    std::vector<float> attn_norm;  // [n_embd]
    std::vector<float> attn_q;     // [n_embd, n_embd]
    std::vector<float> attn_k;     // [n_embd, n_kv_dim]
    std::vector<float> attn_v;     // [n_embd, n_kv_dim]
    std::vector<float> attn_out;   // [n_embd, n_embd]
    std::vector<float> attn_q_norm;// [head_dim]
    std::vector<float> attn_k_norm;// [head_dim]
    std::vector<float> ffn_norm;   // [n_embd]
    std::vector<float> ffn_gate;   // [n_embd, n_ff]
    std::vector<float> ffn_up;     // [n_embd, n_ff]
    std::vector<float> ffn_down;   // [n_ff, n_embd]

    static tiny_dflash_weights make_random(int n_embd, int n_head, int n_head_kv, int n_ff, int n_feat_layers, int n_vocab, uint32_t seed) {
        tiny_dflash_weights w;
        w.n_embd        = n_embd;
        w.n_head        = n_head;
        w.n_head_kv     = n_head_kv;
        w.head_dim      = n_embd / n_head;
        w.n_ff          = n_ff;
        w.n_feat_layers = n_feat_layers;
        w.n_vocab       = n_vocab;

        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> ud(-0.25f, 0.25f);
        auto fill = [&](std::vector<float> & v, size_t n, float bias = 0.0f) {
            v.resize(n);
            for (float & x : v) x = ud(rng) + bias;
        };
        const int n_kv_dim = w.head_dim * n_head_kv;
        fill(w.tok_embd,    (size_t)n_embd * n_vocab);
        fill(w.output,      (size_t)n_embd * n_vocab);
        fill(w.out_norm,    (size_t)n_embd, 1.0f);
        fill(w.ctx_mix,     (size_t)n_feat_layers, 0.3f);
        fill(w.ctx_norm,    (size_t)n_embd, 1.0f);
        fill(w.attn_norm,   (size_t)n_embd, 1.0f);
        fill(w.attn_q,      (size_t)n_embd * n_embd);
        fill(w.attn_k,      (size_t)n_embd * n_kv_dim);
        fill(w.attn_v,      (size_t)n_embd * n_kv_dim);
        fill(w.attn_out,    (size_t)n_embd * n_embd);
        fill(w.attn_q_norm, (size_t)w.head_dim, 1.0f);
        fill(w.attn_k_norm, (size_t)w.head_dim, 1.0f);
        fill(w.ffn_norm,    (size_t)n_embd, 1.0f);
        fill(w.ffn_gate,    (size_t)n_embd * n_ff);
        fill(w.ffn_up,      (size_t)n_embd * n_ff);
        fill(w.ffn_down,    (size_t)n_ff * n_embd);
        return w;
    }
};

// Exact C++ reference matching src/models/dflash.cpp (build_inject_ctx_mix + build_layers + build_logits)
static std::vector<float> run_dflash_cpp_reference(
        const tiny_dflash_weights & w,
        const std::vector<float> & features, // [ctx_len, n_feat_layers, n_embd]
        const std::vector<int32_t> & block_tokens, // [block_size]
        int ctx_len,
        int block_size) {
    const int D     = w.n_embd;
    const int H     = w.n_head;
    const int Hkv   = w.n_head_kv;
    const int Dh    = w.head_dim;
    const int Dkv   = Hkv * Dh;
    const int kv_len = ctx_len + block_size;
    const int rep   = H / Hkv;

    // 1. Injected context K, V (positions 0..ctx_len-1)
    std::vector<float> K_all((size_t)kv_len * Dkv, 0.0f);
    std::vector<float> V_all((size_t)kv_len * Dkv, 0.0f);
    std::vector<float> tmp_mix(D), tmp_norm(D);

    for (int t = 0; t < ctx_len; ++t) {
        std::fill(tmp_mix.begin(), tmp_mix.end(), 0.0f);
        for (int fl = 0; fl < w.n_feat_layers; ++fl) {
            const float * src = features.data() + ((size_t)t * w.n_feat_layers + fl) * D;
            for (int d = 0; d < D; ++d) tmp_mix[d] += w.ctx_mix[fl] * src[d];
        }
        rms_norm_ref(tmp_mix.data(), w.ctx_norm.data(), tmp_norm.data(), D, w.norm_eps);
        float * kt = K_all.data() + (size_t)t * Dkv;
        float * vt = V_all.data() + (size_t)t * Dkv;
        matvec_ref(w.attn_k.data(), tmp_norm.data(), kt, D, Dkv);
        matvec_ref(w.attn_v.data(), tmp_norm.data(), vt, D, Dkv);
        for (int h = 0; h < Hkv; ++h) {
            std::vector<float> kh(Dh);
            rms_norm_ref(kt + h * Dh, w.attn_k_norm.data(), kh.data(), Dh, w.norm_eps);
            rope_neox_ref(kh.data(), Dh, t, w.rope_theta);
            std::memcpy(kt + h * Dh, kh.data(), (size_t)Dh * sizeof(float));
        }
    }

    // 2. Block embeddings (positions ctx_len..ctx_len+block_size-1)
    std::vector<float> X((size_t)block_size * D);
    for (int p = 0; p < block_size; ++p) {
        std::memcpy(X.data() + (size_t)p * D, w.tok_embd.data() + (size_t)block_tokens[p] * D, (size_t)D * sizeof(float));
    }

    std::vector<float> Q_all((size_t)block_size * D);
    for (int p = 0; p < block_size; ++p) {
        rms_norm_ref(X.data() + (size_t)p * D, w.attn_norm.data(), tmp_norm.data(), D, w.norm_eps);
        float * qp = Q_all.data() + (size_t)p * D;
        float * kp = K_all.data() + (size_t)(ctx_len + p) * Dkv;
        float * vp = V_all.data() + (size_t)(ctx_len + p) * Dkv;
        matvec_ref(w.attn_q.data(), tmp_norm.data(), qp, D, D);
        matvec_ref(w.attn_k.data(), tmp_norm.data(), kp, D, Dkv);
        matvec_ref(w.attn_v.data(), tmp_norm.data(), vp, D, Dkv);
        for (int h = 0; h < H; ++h) {
            std::vector<float> qh(Dh);
            rms_norm_ref(qp + h * Dh, w.attn_q_norm.data(), qh.data(), Dh, w.norm_eps);
            rope_neox_ref(qh.data(), Dh, ctx_len + p, w.rope_theta);
            std::memcpy(qp + h * Dh, qh.data(), (size_t)Dh * sizeof(float));
        }
        for (int h = 0; h < Hkv; ++h) {
            std::vector<float> kh(Dh);
            rms_norm_ref(kp + h * Dh, w.attn_k_norm.data(), kh.data(), Dh, w.norm_eps);
            rope_neox_ref(kh.data(), Dh, ctx_len + p, w.rope_theta);
            std::memcpy(kp + h * Dh, kh.data(), (size_t)Dh * sizeof(float));
        }
    }

    // 3. Per-head non-causal attention + output projection + residual + SwiGLU FFN
    const float scale = 1.0f / std::sqrt((float)Dh);
    std::vector<float> attn_concat((size_t)block_size * D, 0.0f);
    for (int h = 0; h < H; ++h) {
        const int hkv = h / rep;
        for (int p = 0; p < block_size; ++p) {
            const float * qv = Q_all.data() + (size_t)p * D + (size_t)h * Dh;
            std::vector<float> sc(kv_len);
            float mx = -1e30f;
            for (int k = 0; k < kv_len; ++k) {
                const float * kv = K_all.data() + (size_t)k * Dkv + (size_t)hkv * Dh;
                double dot = 0.0;
                for (int d = 0; d < Dh; ++d) dot += (double)qv[d] * (double)kv[d];
                sc[k] = (float)dot * scale;
                if (sc[k] > mx) mx = sc[k];
            }
            double sum = 0.0;
            for (int k = 0; k < kv_len; ++k) { sc[k] = std::exp(sc[k] - mx); sum += sc[k]; }
            for (int k = 0; k < kv_len; ++k) sc[k] /= (float)sum;

            float * dst = attn_concat.data() + (size_t)p * D + (size_t)h * Dh;
            for (int k = 0; k < kv_len; ++k) {
                const float * vv = V_all.data() + (size_t)k * Dkv + (size_t)hkv * Dh;
                for (int d = 0; d < Dh; ++d) dst[d] += sc[k] * vv[d];
            }
        }
    }

    std::vector<float> logits((size_t)block_size * w.n_vocab);
    std::vector<float> proj(D), ffn_g(w.n_ff), ffn_u(w.n_ff), ffn_o(D);
    for (int p = 0; p < block_size; ++p) {
        matvec_ref(w.attn_out.data(), attn_concat.data() + (size_t)p * D, proj.data(), D, D);
        for (int d = 0; d < D; ++d) X[(size_t)p * D + d] += proj[d];

        rms_norm_ref(X.data() + (size_t)p * D, w.ffn_norm.data(), tmp_norm.data(), D, w.norm_eps);
        matvec_ref(w.ffn_gate.data(), tmp_norm.data(), ffn_g.data(), D, w.n_ff);
        matvec_ref(w.ffn_up.data(),   tmp_norm.data(), ffn_u.data(), D, w.n_ff);
        for (int j = 0; j < w.n_ff; ++j) {
            const float sg = ffn_g[j] / (1.0f + std::exp(-ffn_g[j]));
            ffn_g[j] = sg * ffn_u[j];
        }
        matvec_ref(w.ffn_down.data(), ffn_g.data(), ffn_o.data(), w.n_ff, D);
        for (int d = 0; d < D; ++d) X[(size_t)p * D + d] += ffn_o[d];

        rms_norm_ref(X.data() + (size_t)p * D, w.out_norm.data(), tmp_norm.data(), D, w.norm_eps);
        matvec_ref(w.output.data(), tmp_norm.data(), logits.data() + (size_t)p * w.n_vocab, D, w.n_vocab);
    }
    return logits;
}

// Run the exact GGML graph pattern used in fixed tools/dflash-train/main.cpp
static std::vector<float> run_dflash_train_ggml_graph(
        const tiny_dflash_weights & w,
        const std::vector<float> & batch_inputs, // [batch_size, feat_dim * ctx_len + block_size]
        int ctx_len,
        int block_size,
        int batch_size) {
    const int D        = w.n_embd;
    const int H        = w.n_head;
    const int Hkv      = w.n_head_kv;
    const int Dh       = w.head_dim;
    const int Dkv      = Hkv * Dh;
    const int feat_dim = D * w.n_feat_layers;
    const int feat_tot = feat_dim * ctx_len;
    const int inp_dim  = feat_tot + block_size;
    const int kv_len   = ctx_len + block_size;

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_init_params sp { 64 * ggml_tensor_overhead() + 1024 * 1024, nullptr, true };
    ggml_context * ctx_s = ggml_init(sp);

    auto make1 = [&](int64_t n) { return ggml_new_tensor_1d(ctx_s, GGML_TYPE_F32, n); };
    auto make2 = [&](int64_t n0, int64_t n1) { return ggml_new_tensor_2d(ctx_s, GGML_TYPE_F32, n0, n1); };

    ggml_tensor * t_tok_embd  = make2(D, w.n_vocab);
    ggml_tensor * t_output    = make2(D, w.n_vocab);
    ggml_tensor * t_out_norm  = make1(D);
    ggml_tensor * t_ctx_mix   = make1(w.n_feat_layers);
    ggml_tensor * t_ctx_norm  = make1(D);
    ggml_tensor * t_attn_norm = make1(D);
    ggml_tensor * t_attn_q    = make2(D, D);
    ggml_tensor * t_attn_k    = make2(D, Dkv);
    ggml_tensor * t_attn_v    = make2(D, Dkv);
    ggml_tensor * t_attn_out  = make2(D, D);
    ggml_tensor * t_q_norm    = make1(Dh);
    ggml_tensor * t_k_norm    = make1(Dh);
    ggml_tensor * t_ffn_norm  = make1(D);
    ggml_tensor * t_ffn_gate  = make2(D, w.n_ff);
    ggml_tensor * t_ffn_up    = make2(D, w.n_ff);
    ggml_tensor * t_ffn_down  = make2(w.n_ff, D);
    ggml_tensor * t_inputs    = make2(inp_dim, batch_size);
    ggml_tensor * t_pos_kv    = ggml_new_tensor_1d(ctx_s, GGML_TYPE_I32, kv_len);
    ggml_tensor * t_pos_q     = ggml_new_tensor_1d(ctx_s, GGML_TYPE_I32, block_size);

    ggml_backend_buffer_t buf_s = ggml_backend_alloc_ctx_tensors(ctx_s, cpu);
    auto setf = [](ggml_tensor * t, const std::vector<float> & v) {
        ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float));
    };
    setf(t_tok_embd,  w.tok_embd);
    setf(t_output,    w.output);
    setf(t_out_norm,  w.out_norm);
    setf(t_ctx_mix,   w.ctx_mix);
    setf(t_ctx_norm,  w.ctx_norm);
    setf(t_attn_norm, w.attn_norm);
    setf(t_attn_q,    w.attn_q);
    setf(t_attn_k,    w.attn_k);
    setf(t_attn_v,    w.attn_v);
    setf(t_attn_out,  w.attn_out);
    setf(t_q_norm,    w.attn_q_norm);
    setf(t_k_norm,    w.attn_k_norm);
    setf(t_ffn_norm,  w.ffn_norm);
    setf(t_ffn_gate,  w.ffn_gate);
    setf(t_ffn_up,    w.ffn_up);
    setf(t_ffn_down,  w.ffn_down);
    setf(t_inputs,    batch_inputs);

    std::vector<int32_t> pos_kv(kv_len), pos_q(block_size);
    for (int i = 0; i < kv_len; ++i) pos_kv[i] = i;
    for (int i = 0; i < block_size; ++i) pos_q[i] = ctx_len + i;
    ggml_backend_tensor_set(t_pos_kv, pos_kv.data(), 0, pos_kv.size() * sizeof(int32_t));
    ggml_backend_tensor_set(t_pos_q,  pos_q.data(),  0, pos_q.size()  * sizeof(int32_t));

    ggml_init_params cp { 4096 * ggml_tensor_overhead() + 4 * ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(cp);

    ggml_tensor * features_2d = ggml_view_2d(ctx, t_inputs, feat_tot, batch_size, inp_dim * sizeof(float), 0);
    ggml_tensor * features_flat = ggml_reshape_2d(ctx, ggml_cont(ctx, features_2d), feat_dim, (int64_t)ctx_len * batch_size);
    ggml_tensor * feats_dflare = ggml_cont(ctx, ggml_permute(ctx,
        ggml_reshape_3d(ctx, features_flat, D, w.n_feat_layers, (int64_t)ctx_len * batch_size), 1, 0, 2, 3));

    std::vector<ggml_tensor *> pos_embs;
    for (int p = 0; p < block_size; ++p) {
        ggml_tensor * tf = ggml_view_2d(ctx, t_inputs, 1, batch_size, inp_dim * sizeof(float), (feat_tot + p) * sizeof(float));
        ggml_tensor * tids = ggml_cast(ctx, ggml_cont_1d(ctx, tf, batch_size), GGML_TYPE_I32);
        pos_embs.push_back(ggml_get_rows(ctx, t_tok_embd, tids));
    }
    ggml_tensor * block_embs = pos_embs[0];
    for (int p = 1; p < block_size; ++p) block_embs = ggml_concat(ctx, block_embs, pos_embs[p], 1);

    // Fix #1: Transpose [D, batch_size, block_size] -> [D, block_size, batch_size]
    ggml_tensor * x = ggml_reshape_2d(ctx,
        ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, block_embs, D, batch_size, block_size), 0, 2, 1, 3)),
        D, (int64_t)block_size * batch_size);

    ggml_tensor * x_norm = ggml_mul(ctx, ggml_rms_norm(ctx, x, w.norm_eps), t_attn_norm);
    ggml_tensor * ctx_src = ggml_reshape_2d(ctx, ggml_mul_mat(ctx, t_ctx_mix, feats_dflare), D, (int64_t)ctx_len * batch_size);
    ctx_src = ggml_mul(ctx, ggml_rms_norm(ctx, ctx_src, w.norm_eps), t_ctx_norm);

    ggml_tensor * k_tgt = ggml_mul_mat(ctx, t_attn_k, ctx_src);
    ggml_tensor * v_tgt = ggml_mul_mat(ctx, t_attn_v, ctx_src);
    ggml_tensor * q     = ggml_mul_mat(ctx, t_attn_q, x_norm);
    ggml_tensor * k_dft = ggml_mul_mat(ctx, t_attn_k, x_norm);
    ggml_tensor * v_dft = ggml_mul_mat(ctx, t_attn_v, x_norm);

    k_tgt = ggml_reshape_2d(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, ggml_reshape_3d(ctx, k_tgt, Dh, Hkv, (int64_t)ctx_len * batch_size), w.norm_eps), t_k_norm), Dkv, (int64_t)ctx_len * batch_size);
    k_dft = ggml_reshape_2d(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, ggml_reshape_3d(ctx, k_dft, Dh, Hkv, (int64_t)block_size * batch_size), w.norm_eps), t_k_norm), Dkv, (int64_t)block_size * batch_size);
    q     = ggml_reshape_2d(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, ggml_reshape_3d(ctx, q,     Dh, H,   (int64_t)block_size * batch_size), w.norm_eps), t_q_norm), D,   (int64_t)block_size * batch_size);

    ggml_tensor * k_cat = ggml_concat(ctx, ggml_reshape_3d(ctx, k_tgt, Dkv, ctx_len, batch_size), ggml_reshape_3d(ctx, k_dft, Dkv, block_size, batch_size), 1);
    ggml_tensor * v_cat = ggml_concat(ctx, ggml_reshape_3d(ctx, v_tgt, Dkv, ctx_len, batch_size), ggml_reshape_3d(ctx, v_dft, Dkv, block_size, batch_size), 1);

    // Fix #3: NeoX RoPE (mode = 2)
    ggml_tensor * q_4d_rope = ggml_rope_ext(ctx, ggml_reshape_4d(ctx, q, Dh, H, block_size, batch_size),
        t_pos_q, nullptr, Dh, GGML_ROPE_TYPE_NEOX, 0, w.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    ggml_tensor * k_4d_rope = ggml_rope_ext(ctx, ggml_reshape_4d(ctx, k_cat, Dh, Hkv, kv_len, batch_size),
        t_pos_kv, nullptr, Dh, GGML_ROPE_TYPE_NEOX, 0, w.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    // Fix #2: Per-head attention for BOTH GQA and MHA
    ggml_tensor * k_4d_heads = nullptr;
    ggml_tensor * v_4d_heads = nullptr;
    if (Hkv < H) {
        const int rep = H / Hkv;
        ggml_tensor * k_4d_in = ggml_reshape_4d(ctx, ggml_reshape_3d(ctx, k_4d_rope, Dh, Hkv, (int64_t)kv_len * batch_size), Dh, 1, Hkv, (int64_t)kv_len * batch_size);
        ggml_tensor * v_4d_in = ggml_reshape_4d(ctx, ggml_reshape_3d(ctx, v_cat,     Dh, Hkv, (int64_t)kv_len * batch_size), Dh, 1, Hkv, (int64_t)kv_len * batch_size);
        k_4d_heads = ggml_reshape_4d(ctx, ggml_repeat(ctx, k_4d_in, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, Dh, rep, Hkv, (int64_t)kv_len * batch_size)), Dh, H, kv_len, batch_size);
        v_4d_heads = ggml_reshape_4d(ctx, ggml_repeat(ctx, v_4d_in, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, Dh, rep, Hkv, (int64_t)kv_len * batch_size)), Dh, H, kv_len, batch_size);
    } else {
        k_4d_heads = k_4d_rope;
        v_4d_heads = ggml_reshape_4d(ctx, v_cat, Dh, H, kv_len, batch_size);
    }

    ggml_tensor * q_attn = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, q_4d_rope,  0, 2, 1, 3)), Dh, block_size, (int64_t)H * batch_size);
    ggml_tensor * k_attn = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, k_4d_heads, 0, 2, 1, 3)), Dh, kv_len,     (int64_t)H * batch_size);
    ggml_tensor * v_attn = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, v_4d_heads, 0, 2, 1, 3)), Dh, kv_len,     (int64_t)H * batch_size);

    ggml_tensor * scores = ggml_soft_max(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, k_attn, q_attn), 1.0f / std::sqrt((float)Dh)));
    ggml_tensor * attn_out = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_permute(ctx, v_attn, 1, 0, 2, 3)), scores);
    attn_out = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, attn_out, Dh, block_size, H, batch_size), 0, 2, 1, 3)), D, (int64_t)block_size * batch_size);

    x = ggml_add(ctx, x, ggml_mul_mat(ctx, t_attn_out, attn_out));
    ggml_tensor * x_ffn = ggml_mul(ctx, ggml_rms_norm(ctx, x, w.norm_eps), t_ffn_norm);
    ggml_tensor * gate = ggml_mul(ctx, ggml_silu(ctx, ggml_mul_mat(ctx, t_ffn_gate, x_ffn)), ggml_mul_mat(ctx, t_ffn_up, x_ffn));
    x = ggml_add(ctx, x, ggml_mul_mat(ctx, t_ffn_down, gate));

    // Fix #1 (return): Transpose [D, block_size, batch_size] -> [D, batch_size, block_size]
    x = ggml_reshape_2d(ctx,
        ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, x, D, block_size, batch_size), 0, 2, 1, 3)),
        D, (int64_t)batch_size * block_size);

    ggml_tensor * outputs = ggml_mul_mat(ctx, t_output, ggml_mul(ctx, ggml_rms_norm(ctx, x, w.norm_eps), t_out_norm));

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, false);
    ggml_build_forward_expand(gf, outputs);

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
    ggml_gallocr_alloc_graph(allocr, gf);
    ggml_backend_graph_compute(cpu, gf);

    std::vector<float> out((size_t)w.n_vocab * block_size * batch_size);
    ggml_backend_tensor_get(outputs, out.data(), 0, out.size() * sizeof(float));

    ggml_gallocr_free(allocr);
    ggml_free(ctx);
    ggml_backend_buffer_free(buf_s);
    ggml_free(ctx_s);
    ggml_backend_free(cpu);
    return out;
}

static bool verify_config(const char * label, int n_embd, int n_head, int n_head_kv, int n_ff, int n_feat_layers, int n_vocab) {
    const int ctx_len    = 4;
    const int block_size = 5;
    const int feat_dim   = n_embd * n_feat_layers;
    const int inp_dim    = feat_dim * ctx_len + block_size;

    const auto w = tiny_dflash_weights::make_random(n_embd, n_head, n_head_kv, n_ff, n_feat_layers, n_vocab, 12345u + n_head_kv);
    std::mt19937 rng(999u + n_head_kv);
    std::uniform_real_distribution<float> fd(-0.5f, 0.5f);

    std::vector<float> feats_a((size_t)ctx_len * feat_dim), feats_b((size_t)ctx_len * feat_dim);
    for (float & x : feats_a) x = fd(rng);
    for (float & x : feats_b) x = fd(rng);
    std::vector<int32_t> toks_a = { 3, 0, 0, 0, 0 };
    std::vector<int32_t> toks_b = { 7, 0, 2, 0, 5 };

    auto ref_a = run_dflash_cpp_reference(w, feats_a, toks_a, ctx_len, block_size);
    auto ref_b = run_dflash_cpp_reference(w, feats_b, toks_b, ctx_len, block_size);

    std::vector<float> batch_1_a((size_t)inp_dim), batch_1_b((size_t)inp_dim);
    std::memcpy(batch_1_a.data(), feats_a.data(), feats_a.size() * sizeof(float));
    std::memcpy(batch_1_b.data(), feats_b.data(), feats_b.size() * sizeof(float));
    for (int p = 0; p < block_size; ++p) {
        batch_1_a[ctx_len * feat_dim + p] = (float)toks_a[p];
        batch_1_b[ctx_len * feat_dim + p] = (float)toks_b[p];
    }

    auto got_b1_a = run_dflash_train_ggml_graph(w, batch_1_a, ctx_len, block_size, /*batch_size=*/1);
    auto got_b1_b = run_dflash_train_ggml_graph(w, batch_1_b, ctx_len, block_size, /*batch_size=*/1);

    std::vector<float> batch_2((size_t)2 * inp_dim);
    std::memcpy(batch_2.data(),           batch_1_a.data(), (size_t)inp_dim * sizeof(float));
    std::memcpy(batch_2.data() + inp_dim, batch_1_b.data(), (size_t)inp_dim * sizeof(float));

    auto got_b2 = run_dflash_train_ggml_graph(w, batch_2, ctx_len, block_size, /*batch_size=*/2);

    float max_diff = 0.0f;
    float max_b1_b2_diff = 0.0f;
    int argmax_mismatches = 0;
    for (int b = 0; b < 2; ++b) {
        const auto & ref    = (b == 0) ? ref_a    : ref_b;
        const auto & got_b1 = (b == 0) ? got_b1_a : got_b1_b;
        for (int p = 0; p < block_size; ++p) {
            const float * g_row  = got_b2.data() + (size_t)(p * 2 + b) * n_vocab;
            const float * b1_row = got_b1.data() + (size_t)p * n_vocab;
            const float * r_row  = ref.data()    + (size_t)p * n_vocab;
            int g_best = 0, r_best = 0;
            for (int v = 0; v < n_vocab; ++v) {
                const float d    = std::fabs(g_row[v] - r_row[v]);
                const float d_b1 = std::fabs(g_row[v] - b1_row[v]);
                if (d > max_diff) max_diff = d;
                if (d_b1 > max_b1_b2_diff) max_b1_b2_diff = d_b1;
                if (g_row[v] > g_row[g_best]) g_best = v;
                if (r_row[v] > r_row[r_best]) r_best = v;
            }
            if (g_best != r_best) argmax_mismatches++;
        }
    }

    printf("[%s] batch=2 vs batch=1: max_abs_diff=%.3e | vs dflash.cpp ref: max_abs_diff=%.3e argmax_mismatches=%d\n",
           label, max_b1_b2_diff, max_diff, argmax_mismatches);
    return (max_b1_b2_diff < 1e-5f && max_diff < 1e-4f && argmax_mismatches == 0);
}

} // namespace

int main() {
    bool ok = true;
    ok &= verify_config("DFlash-DFLARE MHA (H=4, Hkv=4)", 32, 4, 4, 64, 3, 16);
    ok &= verify_config("DFlash-DFLARE GQA (H=4, Hkv=2)", 32, 4, 2, 64, 5, 16);
    if (!ok) {
        fprintf(stderr, "FAIL: dflash-train parity check failed!\n");
        return 1;
    }
    printf("ALL DFLASH-TRAIN PARITY TESTS PASSED!\n");
    return 0;
}
