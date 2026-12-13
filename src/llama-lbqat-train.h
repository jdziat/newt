#pragma once

// Native LittleBit QAT, the trainer (plan P6c). Header only. The recipe is scripts/littlebit/qat.py's, step for step:
//   student = the dense model with every attention / MLP linear replaced by two LittleBit paths of F32 latents and scales,
//   teacher = the dense model (optionally round-tripped through Q8_0 / Q4_0, --teacher-bits), same weights for everything else,
//   loss    = KL(teacher || student) + lam * mean MSE of the layer outputs, 1 / accum per micro-batch sequence,
//   update  = global-norm clip, AdamW (scales, and latents with --optimizer adamw) or MeqMuon (latents with --optimizer meqmuon),
//             cosine schedule with 2 % linear warm-up,
//   export  = sign(latent) packed along the rank axis, scales rounded to F16, everything else copied from the dense GGUF.
//
// Files (all GGUF so that the existing tooling can read them):
//   latents / checkpoint  `<linear>.weight.pri_u` ... `.res_l`  F32, ggml ne [r, d_out] for u (the PyTorch [d_out, r] row-major bytes),
//                         plus `opt/<param>/<key>` state tensors and the keys lbqat.step, lbqat.iter, lbqat.seed
//   exported model        the layout of docs/littlebit/format.md; loads in the unchanged loader.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-opt.h"
#include "gguf.h"

#include "llama-lbqat.h"
#include "llama-lbqat-model.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

// -------------------------------------------------------------------------------------------------------------------------------
// token files: a numpy .npy of int32 / int64 ids (what qat.py caches as train_ids.npy / val_ids.npy)

static inline std::vector<int32_t> lbq_read_npy_ids(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("lbqat: cannot open " + path);
    unsigned char hdr[10];
    if (fread(hdr, 1, 10, f) != 10 || memcmp(hdr, "\x93NUMPY", 6) != 0) { fclose(f); throw std::runtime_error("lbqat: " + path + " is not a .npy file"); }
    const int major = hdr[6];
    uint32_t hl = hdr[8] | (hdr[9] << 8);
    if (major >= 2) {
        unsigned char ext[2];
        if (fread(ext, 1, 2, f) != 2) { fclose(f); throw std::runtime_error("lbqat: short .npy header"); }
        hl = hdr[8] | (hdr[9] << 8) | (ext[0] << 16) | (ext[1] << 24);
    }
    std::string h(hl, '\0');
    if (fread(&h[0], 1, hl, f) != hl) { fclose(f); throw std::runtime_error("lbqat: short .npy header"); }
    const bool i4 = h.find("'<i4'") != std::string::npos || h.find("\"<i4\"") != std::string::npos;
    const bool i8 = h.find("'<i8'") != std::string::npos || h.find("\"<i8\"") != std::string::npos;
    if ((!i4 && !i8) || h.find("True") != std::string::npos) { fclose(f); throw std::runtime_error("lbqat: " + path + " must be a C-order 1-D int32 or int64 array"); }
    const long body = ftell(f);
    fseek(f, 0, SEEK_END);
    const size_t n = (size_t) (ftell(f) - body)/(i4 ? 4 : 8);
    fseek(f, body, SEEK_SET);
    std::vector<int32_t> out(n);
    if (i4) {
        if (fread(out.data(), 4, n, f) != n) { fclose(f); throw std::runtime_error("lbqat: short .npy body"); }
    } else {
        std::vector<int64_t> t(n);
        if (fread(t.data(), 8, n, f) != n) { fclose(f); throw std::runtime_error("lbqat: short .npy body"); }
        for (size_t i = 0; i < n; ++i) out[i] = (int32_t) t[i];
    }
    fclose(f);
    return out;
}

// The visit order of the training sequences: epoch e is a permutation drawn from mt19937_64(seed * 1000003 + e). A pure function of
// (seed, step), so a resume at any step continues on the same rows. (Not numpy's permutation: the seeds change the data order only.)
struct lbq_order {
    int64_t n; uint64_t seed;
    std::vector<int64_t> perm; int64_t perm_epoch = -1;
    lbq_order(int64_t n_, uint64_t seed_) : n(n_), seed(seed_) {}
    int64_t row(int64_t k) {
        const int64_t e = k/n;
        if (e != perm_epoch) {
            perm.resize(n); std::iota(perm.begin(), perm.end(), 0);
            std::mt19937_64 g(seed*1000003ull + (uint64_t) e);
            std::shuffle(perm.begin(), perm.end(), g);
            perm_epoch = e;
        }
        return perm[k % n];
    }
};

// -------------------------------------------------------------------------------------------------------------------------------
// the dense GGUF on a backend

struct lbq_model_file {
    gguf_context * g = nullptr;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::string path;
    ~lbq_model_file() { if (buf) ggml_backend_buffer_free(buf); if (ctx) ggml_free(ctx); if (g) gguf_free(g); }
};

static inline std::unique_ptr<lbq_model_file> lbq_load_model(const std::string & path, ggml_backend_t be) {
    auto m = std::make_unique<lbq_model_file>();
    m->path = path;
    gguf_init_params ip = { /*no_alloc=*/ true, &m->ctx };
    m->g = gguf_init_from_file(path.c_str(), ip);
    if (!m->g) throw std::runtime_error("lbqat: cannot read " + path);
    m->buf = ggml_backend_alloc_ctx_tensors(m->ctx, be);
    if (!m->buf) throw std::runtime_error("lbqat: cannot allocate the model on the backend");
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("lbqat: cannot open " + path);
    const size_t base = gguf_get_data_offset(m->g);
    std::vector<uint8_t> tmp;
    for (int64_t i = 0; i < gguf_get_n_tensors(m->g); ++i) {
        ggml_tensor * t = ggml_get_tensor(m->ctx, gguf_get_tensor_name(m->g, i));
        tmp.resize(ggml_nbytes(t));
#ifdef _WIN32
        if (_fseeki64(f, (int64_t) (base + gguf_get_tensor_offset(m->g, i)), SEEK_SET) != 0 || fread(tmp.data(), 1, tmp.size(), f) != tmp.size()) {
#else
        if (fseeko(f, (off_t) (base + gguf_get_tensor_offset(m->g, i)), SEEK_SET) != 0 || fread(tmp.data(), 1, tmp.size(), f) != tmp.size()) {
#endif
            fclose(f); throw std::runtime_error(std::string("lbqat: short read of ") + t->name);
        }
        ggml_backend_tensor_set(t, tmp.data(), 0, tmp.size());
    }
    fclose(f);
    return m;
}

static inline std::vector<float> lbq_tensor_f32(const ggml_tensor * t) {
    const int64_t n = ggml_nelements(t);
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    std::vector<float> out(n);
    if (t->type == GGML_TYPE_F32) { memcpy(out.data(), raw.data(), raw.size()); return out; }
    const ggml_type_traits * tr = ggml_get_type_traits(t->type);
    if (!tr->to_float) throw std::runtime_error(std::string("lbqat: cannot read ") + t->name + " as F32");
    const int64_t nrow = ggml_nrows(t), nc = t->ne[0];
    for (int64_t r = 0; r < nrow; ++r) tr->to_float(raw.data() + r*t->nb[1], out.data() + r*nc, nc);
    return out;
}

// the teacher at --teacher-bits: 16 keeps the stored linears, 8 / 4 are a Q8_0 / Q4_0 round trip held packed, 32 is F32 copies.
struct lbq_teacher {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    lbq_dense dense;
    ~lbq_teacher() { if (buf) ggml_backend_buffer_free(buf); if (ctx) ggml_free(ctx); }
};

static inline std::unique_ptr<lbq_teacher> lbq_make_teacher(const lbq_dense & base, int bits, ggml_backend_t be) {
    auto t = std::make_unique<lbq_teacher>();
    t->dense = base;
    if (bits == 16) return t;
    if (bits != 32 && bits != 8 && bits != 4) throw std::runtime_error("lbqat: --teacher-bits must be 4, 8, 16 or 32");
    const ggml_type ty = bits == 32 ? GGML_TYPE_F32 : bits == 8 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q4_0;
    const size_t n_t = (size_t) base.hp.n_layer*LBQ_N_LIN;
    t->ctx = ggml_init({ n_t*ggml_tensor_overhead() + 1024, nullptr, true });
    std::vector<ggml_tensor *> made;
    for (int il = 0; il < base.hp.n_layer; ++il) for (int k = 0; k < LBQ_N_LIN; ++k) {
        const ggml_tensor * w = base.layer[il].lin[k];
        if (bits != 32 && w->ne[0] % ggml_blck_size(ty) != 0) {
            throw std::runtime_error(std::string("lbqat: --teacher-bits ") + std::to_string(bits) + ": " + w->name + " has " + std::to_string(w->ne[0]) + " input columns, not a multiple of the block");
        }
        ggml_tensor * q = ggml_new_tensor_2d(t->ctx, ty, w->ne[0], w->ne[1]);
        ggml_set_name(q, w->name);
        made.push_back(q);
        t->dense.layer[il].lin[k] = q;
    }
    t->buf = ggml_backend_alloc_ctx_tensors(t->ctx, be);
    if (!t->buf) throw std::runtime_error("lbqat: cannot allocate the teacher linears");
    size_t i = 0;
    std::vector<uint8_t> packed;
    for (int il = 0; il < base.hp.n_layer; ++il) for (int k = 0; k < LBQ_N_LIN; ++k, ++i) {
        const ggml_tensor * w = base.layer[il].lin[k];
        const std::vector<float> f = lbq_tensor_f32(w);
        ggml_tensor * q = made[i];
        packed.assign(ggml_nbytes(q), 0);
        if (ty == GGML_TYPE_F32) memcpy(packed.data(), f.data(), packed.size());
        else ggml_quantize_chunk(ty, f.data(), packed.data(), 0, w->ne[1], w->ne[0], nullptr);
        ggml_backend_tensor_set(q, packed.data(), 0, packed.size());
    }
    return t;
}

// -------------------------------------------------------------------------------------------------------------------------------
// the student: F32 latents and scales

struct lbq_student {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::vector<std::vector<std::vector<llama_lb_path>>> path;   // [layer][linear] -> paths (primary, residual)
    std::vector<ggml_tensor *> params;
    bool any_residual = false;
    float bpw = 0.0f;
    ~lbq_student() { if (buf) ggml_backend_buffer_free(buf); if (ctx) ggml_free(ctx); }
    static bool is_scale(const ggml_tensor * t) {
        const size_t n = strlen(t->name);
        return n > 2 && t->name[n - 2] == '_' && (t->name[n - 1] == 'h' || t->name[n - 1] == 'g' || t->name[n - 1] == 'l');
    }
    int64_t n_params() const { int64_t n = 0; for (auto * p : params) n += ggml_nelements(p); return n; }
};

static inline std::string lbq_pname(int il, int lin, const char * pth, const char * what) {
    return lbq_tn(il, lbq_lin_names[lin]) + "." + pth + "_" + what;
}

// F32 latents and scales from a latent GGUF (a checkpoint, or scripts/littlebit/export_latents.py). Shapes are checked against the dense model.
static inline std::unique_ptr<lbq_student> lbq_load_student(const std::string & path, const lbq_hparams & hp, ggml_backend_t be,
                                                            gguf_context ** keep_meta = nullptr, ggml_context ** keep_ctx = nullptr) {
    ggml_context * hctx = nullptr;
    gguf_init_params ip = { /*no_alloc=*/ false, &hctx };
    gguf_context * g = gguf_init_from_file(path.c_str(), ip);
    if (!g) throw std::runtime_error("lbqat: cannot read the latents " + path);
    auto s = std::make_unique<lbq_student>();
    const char * pths[2] = { "pri", "res" };
    const char * whats[5] = { "u", "v", "h", "g", "l" };
    s->ctx = ggml_init({ (size_t) hp.n_layer*LBQ_N_LIN*10*ggml_tensor_overhead() + 1024, nullptr, true });
    s->path.assign(hp.n_layer, std::vector<std::vector<llama_lb_path>>(LBQ_N_LIN));
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> copy;   // (device tensor, host source)
    for (int il = 0; il < hp.n_layer; ++il) for (int k = 0; k < LBQ_N_LIN; ++k) {
        for (int p = 0; p < 2; ++p) {
            ggml_tensor * src[5];
            int present = 0;
            for (int w = 0; w < 5; ++w) { src[w] = ggml_get_tensor(hctx, lbq_pname(il, k, pths[p], whats[w]).c_str()); present += src[w] != nullptr; }
            if (present == 0) {
                if (p == 0) throw std::runtime_error("lbqat: the latents lack the primary path of " + lbq_tn(il, lbq_lin_names[k]));
                continue;
            }
            if (present != 5) throw std::runtime_error("lbqat: incomplete path " + lbq_pname(il, k, pths[p], "*"));
            const int64_t r = src[0]->ne[0], d_out = hp.d_out(k), d_in = hp.d_in(k);
            const int64_t want[5][2] = { { r, d_out }, { r, d_in }, { d_out, 1 }, { d_in, 1 }, { r, 1 } };
            llama_lb_path lp;
            ggml_tensor ** slot[5] = { &lp.u, &lp.v, &lp.h, &lp.g, &lp.l };
            for (int w = 0; w < 5; ++w) {
                if (src[w]->type != GGML_TYPE_F32 || src[w]->ne[0] != want[w][0] || src[w]->ne[1] != want[w][1] || src[w]->ne[2] != 1) {
                    throw std::runtime_error(std::string("lbqat: latent tensor ") + src[w]->name + " has the wrong type or shape for this model");
                }
                ggml_tensor * t = w < 2 || w == 4 ? (w == 4 ? ggml_new_tensor_1d(s->ctx, GGML_TYPE_F32, r) : ggml_new_tensor_2d(s->ctx, GGML_TYPE_F32, want[w][0], want[w][1]))
                                                  : ggml_new_tensor_1d(s->ctx, GGML_TYPE_F32, want[w][0]);
                ggml_set_name(t, src[w]->name);
                *slot[w] = t; s->params.push_back(t); copy.emplace_back(t, src[w]);
            }
            s->path[il][k].push_back(lp);
            if (p == 1) s->any_residual = true;
        }
    }
    s->buf = ggml_backend_alloc_ctx_tensors(s->ctx, be);
    if (!s->buf) { gguf_free(g); ggml_free(hctx); throw std::runtime_error("lbqat: cannot allocate the latents on the backend"); }
    for (auto & c : copy) ggml_backend_tensor_set(c.first, c.second->data, 0, ggml_nbytes(c.first));
    if (int64_t kb = gguf_find_key(g, "lbqat.bpw"); kb >= 0) s->bpw = gguf_get_val_f32(g, kb);
    if (keep_meta) *keep_meta = g; else gguf_free(g);
    if (keep_ctx) *keep_ctx = hctx; else ggml_free(hctx);
    return s;
}

static inline int64_t lbq_kv_i64(const gguf_context * g, const char * key, int64_t def) {
    const int64_t k = gguf_find_key(g, key);
    if (k < 0) return def;
    switch (gguf_get_kv_type(g, k)) {
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(g, k);
        case GGUF_TYPE_INT32:  return gguf_get_val_i32(g, k);
        case GGUF_TYPE_UINT64: return (int64_t) gguf_get_val_u64(g, k);
        case GGUF_TYPE_INT64:  return gguf_get_val_i64(g, k);
        default: return def;
    }
}

// -------------------------------------------------------------------------------------------------------------------------------
// graphs

struct lbq_train_graph {
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * tokens = nullptr, * pos = nullptr, * mask = nullptr, * loss = nullptr, * kl = nullptr, * mse = nullptr;
    std::vector<int32_t> pos_data;
    std::vector<ggml_fp16_t> mask_data;
    ~lbq_train_graph() { if (ctx) ggml_free(ctx); }
};

struct lbq_cfg {
    int seq = 2048, accum = 4;
    float lam = 10.0f, k = 100.0f;
    float noise_scale = 0.0f;
    uint32_t ste_seed = 0u;
    float trust_radius = 0.0f;
    int lm_head_chunk = 0;   // > 0: chunked LM head over token chunks (avoids full [V, T] logit tensor)
    llama_lb_loss_type loss_type = LB_LOSS_KL;
    float jsd_beta = 0.5f, skew_alpha = 0.1f;
    bool grad_ckpt = false, exact_f32 = false;
    bool softmax_attn = false;   // plain softmax attention instead of flash
    bool kv_f16 = false;   // set for a GPU backend (see lbq_forward)
};

static inline std::unique_ptr<lbq_train_graph> lbq_build_train_graph(const lbq_dense & teacher, const lbq_dense & dense, const lbq_student & st, const lbq_cfg & c) {
    auto g = std::make_unique<lbq_train_graph>();
    const int64_t n_chunks = (c.lm_head_chunk > 0 && c.lm_head_chunk < c.seq) ? (c.seq + c.lm_head_chunk - 1) / c.lm_head_chunk : 1;
    const size_t nodes = 32768 + 2600*(size_t) dense.hp.n_layer + 256*(size_t) n_chunks;   // forward x2 + backward + chunked head + grad-norm nodes
    g->ctx = ggml_init({ nodes*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(nodes, true) + 4096, nullptr, true });
    ggml_context * x = g->ctx;
    const int64_t T = c.seq;
    g->tokens = ggml_new_tensor_1d(x, GGML_TYPE_I32, T); ggml_set_name(g->tokens, "tokens"); ggml_set_input(g->tokens);
    g->pos    = ggml_new_tensor_1d(x, GGML_TYPE_I32, T); ggml_set_name(g->pos, "pos");       ggml_set_input(g->pos);
    int64_t rows = 0;
    g->mask_data = lbq_causal_mask(T, &rows);
    g->mask = ggml_new_tensor_2d(x, GGML_TYPE_F16, T, rows); ggml_set_name(g->mask, "mask"); ggml_set_input(g->mask);
    g->pos_data.resize(T); std::iota(g->pos_data.begin(), g->pos_data.end(), 0);
    for (ggml_tensor * p : st.params) ggml_set_param(p);
    lbq_graph_in in = { g->tokens, g->pos, g->mask };
    const bool chunked = c.lm_head_chunk > 0 && c.lm_head_chunk < T;
    lbq_graph_out t_out = lbq_forward(x, teacher, in, [&](int il, int w, ggml_tensor * h) {
        ggml_tensor * y = ggml_mul_mat(x, teacher.layer[il].lin[w], h);
        ggml_mul_mat_set_prec(y, GGML_PREC_F32);
        return y;
    }, false, c.kv_f16, c.softmax_attn, /*skip_lm_head=*/chunked);
    llama_lb_ste_cfg ste{ c.k, c.noise_scale, c.ste_seed, c.trust_radius, c.exact_f32 };
    lbq_graph_out s_out = lbq_forward(x, dense, in, [&](int il, int w, ggml_tensor * h) {
        return llama_lb_linear_train_ex(x, st.path[il][w], h, ste, (uint32_t) (il * LBQ_N_LIN + w + 1));
    }, c.grad_ckpt, c.kv_f16, c.softmax_attn, /*skip_lm_head=*/chunked);
    ggml_tensor * loss = nullptr;
    if (chunked) {
        ggml_tensor * head = dense.output ? dense.output : dense.tok_embd;
        loss = llama_lb_distill_loss_chunked(x, s_out.final_hidden, t_out.final_hidden, head, s_out.taps, t_out.taps,
                                                  c.lam, c.lm_head_chunk, c.loss_type, c.jsd_beta, c.skew_alpha, &g->kl, &g->mse);
    } else {
        loss = llama_lb_distill_loss_ex(x, s_out.logits, s_out.taps, t_out.logits, t_out.taps,
                                             c.lam, c.loss_type, c.jsd_beta, c.skew_alpha, &g->kl, &g->mse);
    }
    g->loss = ggml_scale(x, loss, 1.0f/(float) c.accum);
    ggml_set_output(g->loss); ggml_set_output(g->kl); ggml_set_output(g->mse);
    g->gf = ggml_new_graph_custom(x, nodes, true);
    ggml_build_forward_expand(g->gf, g->loss);
    return g;
}

// ---- forward-only: NLL of the student (or teacher, st == nullptr) over one sequence -----------------------------------------------
static inline double lbq_eval_nll(const lbq_dense & d, const lbq_student * st, const lbq_cfg & c, const std::vector<int32_t> & ids, size_t off,
                                  const std::vector<ggml_backend_t> & backends, int64_t * n_scored) {
    const int64_t T = c.seq;
    const size_t nodes = 16384 + 1200*(size_t) d.hp.n_layer;
    ggml_context * x = ggml_init({ nodes*ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false) + 4096, nullptr, true });
    ggml_tensor * tok = ggml_new_tensor_1d(x, GGML_TYPE_I32, T); ggml_set_input(tok);
    ggml_tensor * pos = ggml_new_tensor_1d(x, GGML_TYPE_I32, T); ggml_set_input(pos);
    int64_t rows = 0;
    std::vector<ggml_fp16_t> md = lbq_causal_mask(T, &rows);
    ggml_tensor * mask = ggml_new_tensor_2d(x, GGML_TYPE_F16, T, rows); ggml_set_input(mask);
    ggml_tensor * idx = ggml_new_tensor_1d(x, GGML_TYPE_I32, T - 1); ggml_set_input(idx);
    lbq_graph_in in = { tok, pos, mask };
    lbq_graph_out o = lbq_forward(x, d, in, [&](int il, int w, ggml_tensor * h) {
        if (st) return llama_lb_linear_train(x, st->path[il][w], h, c.k, false);
        ggml_tensor * y = ggml_mul_mat(x, d.layer[il].lin[w], h);
        ggml_mul_mat_set_prec(y, GGML_PREC_F32);
        return y;
    }, false, c.kv_f16, c.softmax_attn);
    ggml_tensor * p = ggml_soft_max(x, o.logits);
    ggml_tensor * flat = ggml_reshape_2d(x, p, 1, d.hp.n_vocab*T);
    ggml_tensor * pick = ggml_get_rows(x, flat, idx);
    ggml_tensor * nll = ggml_scale(x, ggml_sum(x, ggml_log(x, ggml_clamp(x, pick, 1e-30f, 1.0f))), -1.0f);
    ggml_set_output(nll);
    ggml_cgraph * gf = ggml_new_graph_custom(x, nodes, false);
    ggml_build_forward_expand(gf, nll);
    std::vector<ggml_backend_buffer_type_t> bufts;
    for (auto b : backends) bufts.push_back(ggml_backend_get_default_buffer_type(b));
    ggml_backend_sched_t sched = ggml_backend_sched_new(const_cast<ggml_backend_t *>(backends.data()), bufts.data(), (int) backends.size(), nodes, false, false);
    if (!ggml_backend_sched_alloc_graph(sched, gf)) { ggml_backend_sched_free(sched); ggml_free(x); throw std::runtime_error("lbqat: eval graph allocation failed"); }
    std::vector<int32_t> pd(T), id(T - 1);
    std::iota(pd.begin(), pd.end(), 0);
    for (int64_t t = 0; t < T - 1; ++t) id[t] = (int32_t) (t*d.hp.n_vocab + ids[off + t + 1]);
    ggml_backend_tensor_set(tok, ids.data() + off, 0, T*4);
    ggml_backend_tensor_set(pos, pd.data(), 0, T*4);
    ggml_backend_tensor_set(mask, md.data(), 0, md.size()*sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(idx, id.data(), 0, (T - 1)*4);
    if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) { ggml_backend_sched_free(sched); ggml_free(x); throw std::runtime_error("lbqat: eval compute failed"); }
    float v = 0.0f;
    ggml_backend_tensor_get(nll, &v, 0, 4);
    ggml_backend_sched_free(sched);
    ggml_free(x);
    if (n_scored) *n_scored = T - 1;
    return (double) v;
}

// held-out perplexity over the first n_seqs sequences, as qat.py eval_ppl: exp(sum NLL / count) over positions 1 .. seq-1
static inline double lbq_eval_ppl(const lbq_dense & d, const lbq_student * st, const lbq_cfg & c, const std::vector<int32_t> & ids, int n_seqs,
                                  const std::vector<ggml_backend_t> & backends) {
    double nll = 0; int64_t cnt = 0;
    const int64_t avail = (int64_t) ids.size()/c.seq;
    for (int i = 0; i < std::min<int64_t>(n_seqs, avail); ++i) {
        int64_t n = 0;
        nll += lbq_eval_nll(d, st, c, ids, (size_t) i*c.seq, backends, &n);
        cnt += n;
    }
    if (cnt == 0) throw std::runtime_error("lbqat: no validation sequence of the training length");
    return std::exp(nll/(double) cnt);
}

// -------------------------------------------------------------------------------------------------------------------------------
// checkpoints and export

static inline void lbq_atomic_write(gguf_context * g, const std::string & path) {
    const std::string tmp = path + ".tmp";
    if (!gguf_write_to_file(g, tmp.c_str(), false)) throw std::runtime_error("lbqat: cannot write " + tmp);
    if (rename(tmp.c_str(), path.c_str()) != 0) throw std::runtime_error("lbqat: cannot rename " + tmp);
}

// params + optimizer state + step; `opt` may be null (latents only)
static inline void lbq_save_checkpoint(const std::string & path, const lbq_student & st, ggml_opt_context_t opt, int64_t step, int64_t seed, const std::string & optimizer) {
    int n_state = opt ? ggml_opt_state_count(opt) : 0;
    ggml_context * hc = ggml_init({ (size_t) (st.params.size() + n_state + 8)*ggml_tensor_overhead() + 4096, nullptr, true });
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> pairs;   // (host tensor, device source)
    gguf_context * g = gguf_init_empty();
    auto add = [&](const std::string & name, ggml_tensor * src) {
        ggml_tensor * h = ggml_new_tensor(hc, src->type, ggml_n_dims(src), src->ne);
        ggml_set_name(h, name.c_str());
        pairs.emplace_back(h, src);
    };
    for (ggml_tensor * p : st.params) add(p->name, p);
    for (int i = 0; i < n_state; ++i) {
        const ggml_tensor * p; const char * key; ggml_tensor * t;
        ggml_opt_state_get(opt, i, &p, &key, &t);
        add(std::string("opt/") + p->name + "/" + key, t);
    }
    // one host buffer for all of them
    size_t total = 0; for (auto & pr : pairs) total += GGML_PAD(ggml_nbytes(pr.first), 64);
    std::vector<uint8_t> host(total);
    size_t off = 0;
    for (auto & pr : pairs) {
        pr.first->data = host.data() + off;
        ggml_backend_tensor_get(pr.second, pr.first->data, 0, ggml_nbytes(pr.first));
        off += GGML_PAD(ggml_nbytes(pr.first), 64);
        gguf_add_tensor(g, pr.first);
    }
    gguf_set_val_u32(g, "lbqat.version", 1);
    gguf_set_val_u64(g, "lbqat.step", (uint64_t) step);
    gguf_set_val_u64(g, "lbqat.iter", opt ? (uint64_t) ggml_opt_get_iter(opt) : 1);
    gguf_set_val_u64(g, "lbqat.seed", (uint64_t) seed);
    gguf_set_val_f32(g, "lbqat.bpw", st.bpw);
    gguf_set_val_str(g, "lbqat.optimizer", optimizer.c_str());
    lbq_atomic_write(g, path);
    gguf_free(g);
    ggml_free(hc);
}

static inline float lbq_f16r(float x) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)); }

// the LittleBit GGUF of a student over a dense GGUF (path to the dense file): the layout of docs/littlebit/format.md
static inline void lbq_export(const std::string & dense_path, const lbq_student & st, const lbq_hparams & hp, const std::string & out_path) {
    ggml_context * dctx = nullptr;
    gguf_init_params ip = { /*no_alloc=*/ false, &dctx };
    gguf_context * src = gguf_init_from_file(dense_path.c_str(), ip);
    if (!src) throw std::runtime_error("lbqat: cannot read " + dense_path);
    gguf_context * out = gguf_init_empty();
    gguf_set_kv(out, src);
    ggml_context * nctx = ggml_init({ (size_t) hp.n_layer*LBQ_N_LIN*12*ggml_tensor_overhead() + 4096, nullptr, true });
    std::vector<std::vector<uint8_t>> keep;   // host bytes of the new tensors; they must outlive the write
    keep.reserve((size_t) hp.n_layer*LBQ_N_LIN*12);
    std::vector<std::string> linear_names;
    for (int il = 0; il < hp.n_layer; ++il) for (int k = 0; k < LBQ_N_LIN; ++k) linear_names.push_back(lbq_tn(il, lbq_lin_names[k]));
    for (int64_t i = 0; i < gguf_get_n_tensors(src); ++i) {
        const char * name = gguf_get_tensor_name(src, i);
        if (std::find(linear_names.begin(), linear_names.end(), name) != linear_names.end()) continue;
        gguf_add_tensor(out, ggml_get_tensor(dctx, name));
    }
    auto get = [&](ggml_tensor * t) { std::vector<float> v(ggml_nelements(t)); ggml_backend_tensor_get(t, v.data(), 0, v.size()*4); return v; };
    auto add_new = [&](const std::string & name, ggml_type ty, int64_t ne0, int64_t ne1, std::vector<uint8_t> && bytes) {
        ggml_tensor * t = ne1 > 0 ? ggml_new_tensor_2d(nctx, ty, ne0, ne1) : ggml_new_tensor_1d(nctx, ty, ne0);
        ggml_set_name(t, name.c_str());
        if (bytes.size() != ggml_nbytes(t)) throw std::runtime_error("lbqat: export size mismatch for " + name);
        keep.push_back(std::move(bytes));
        t->data = keep.back().data();
        gguf_add_tensor(out, t);
    };
    bool any_res = false;
    for (int il = 0; il < hp.n_layer; ++il) for (int k = 0; k < LBQ_N_LIN; ++k) {
        const std::string name = lbq_tn(il, lbq_lin_names[k]);
        const auto & paths = st.path[il][k];
        for (size_t p = 0; p < paths.size(); ++p) {
            const llama_lb_path & lp = paths[p];
            const std::string base = name + (p ? ".lb_res" : ".lb");
            const int64_t r = lp.l->ne[0], rb = (r + 7)/8;
            auto pack = [&](ggml_tensor * lat, int64_t rows) {
                const std::vector<float> v = get(lat);   // ne [r, rows]: row i is v[i*r .. i*r + r)
                std::vector<uint8_t> b((size_t) (rb*rows), 0);
                for (int64_t i = 0; i < rows; ++i) for (int64_t j = 0; j < r; ++j) if (v[i*r + j] >= 0.0f) b[i*rb + j/8] |= (uint8_t) (1u << (j % 8));
                return b;
            };
            auto f16v = [&](ggml_tensor * t) {
                const std::vector<float> v = get(t);
                std::vector<uint8_t> b(v.size()*2);
                ggml_fp32_to_fp16_row(v.data(), (ggml_fp16_t *) b.data(), (int64_t) v.size());
                return b;
            };
            add_new(base + ".u_sign", GGML_TYPE_I8, rb, lp.u->ne[1], pack(lp.u, lp.u->ne[1]));
            add_new(base + ".v_sign", GGML_TYPE_I8, rb, lp.v->ne[1], pack(lp.v, lp.v->ne[1]));
            add_new(base + ".h", GGML_TYPE_F16, lp.h->ne[0], 0, f16v(lp.h));
            add_new(base + ".g", GGML_TYPE_F16, lp.g->ne[0], 0, f16v(lp.g));
            add_new(base + ".l", GGML_TYPE_F16, r, 0, f16v(lp.l));
        }
        gguf_set_val_u32(out, ("littlebit." + name + ".rank").c_str(), (uint32_t) paths[0].l->ne[0]);
        gguf_set_val_bool(out, ("littlebit." + name + ".residual").c_str(), paths.size() > 1);
        any_res |= paths.size() > 1;
    }
    if (st.bpw > 0) gguf_set_val_f32(out, "littlebit.bpw", st.bpw);
    gguf_set_val_bool(out, "littlebit.residual", any_res);
    lbq_atomic_write(out, out_path);
    gguf_free(out); gguf_free(src); ggml_free(nctx); ggml_free(dctx);
}

// -------------------------------------------------------------------------------------------------------------------------------
// the training loop

struct lbq_train_opts {
    std::string optimizer = "adamw";   // adamw | adamw8bit | adamw4bit | lion | lion8bit | lion4bit | meqmuon | resqadam
    int64_t steps = 0, stop_at = 0, log_every = 10, eval_every = 200, save_every = 500;
    int val_seqs = 16;
    int resqadam_rank = 32, resqadam_interval = 400, q8_block = 128;
    bool cautious = false;
    bool gsq_anneal = false;
    float gsq_k_start = 8.0f, gsq_k_end = 48.0f;
    float gsq_noise_start = 0.0f, gsq_noise_cutoff = 0.8f;
    float trust_radius = 0.0f;
    bool offload_activations = false;
    float lr = 8e-5f, matrix_lr = -1.0f, warmup = 0.02f, clip = 1.0f;
    uint64_t seed = 0;
    std::string out_dir, resume;
    std::vector<int64_t> rows;   // test hook: the sequence index of micro-batch k (step * accum + mb), instead of the shuffled order
    bool quiet = false;
};

struct lbq_lr_ctx { const lbq_train_opts * o; int64_t step = 0; };

static inline ggml_opt_optimizer_params lbq_pars_cb(void * ud) {
    const lbq_lr_ctx * c = (const lbq_lr_ctx *) ud;
    const lbq_train_opts & o = *c->o;
    ggml_opt_optimizer_params p = ggml_opt_get_default_optimizer_params(nullptr);
    const float mlr = o.matrix_lr > 0 ? o.matrix_lr : o.lr;
    const float sc = llama_lb_lr_at(c->step, o.steps, 1.0f, o.warmup);
    p.adamw.alpha = std::max(o.lr*sc, 1e-30f);
    p.adamw.beta1 = 0.9f; p.adamw.beta2 = 0.999f; p.adamw.eps = 1e-8f; p.adamw.wd = 0.0f;
    p.adamw8bit.alpha = std::max(mlr*sc, 1e-30f); p.adamw8bit.beta1 = 0.9f; p.adamw8bit.beta2 = 0.999f; p.adamw8bit.eps = 1e-8f; p.adamw8bit.wd = 0.0f;
    p.adamw4bit.alpha = std::max(mlr*sc, 1e-30f); p.adamw4bit.beta1 = 0.9f; p.adamw4bit.beta2 = 0.999f; p.adamw4bit.eps = 1e-8f; p.adamw4bit.wd = 0.0f;
    p.lion.alpha      = std::max(mlr*sc, 1e-30f); p.lion.beta1 = 0.9f; p.lion.beta2 = 0.99f; p.lion.wd = 0.0f;
    p.lion8bit.alpha  = std::max(mlr*sc, 1e-30f); p.lion8bit.beta1 = 0.9f; p.lion8bit.beta2 = 0.99f; p.lion8bit.wd = 0.0f;
    p.lion4bit.alpha  = std::max(mlr*sc, 1e-30f); p.lion4bit.beta1 = 0.9f; p.lion4bit.beta2 = 0.99f; p.lion4bit.wd = 0.0f;
    p.meqmuon.alpha = std::max(mlr*sc, 1e-30f); p.meqmuon.mu = 0.95f; p.meqmuon.rho = 0.2f; p.meqmuon.wd = 0.0f;
    p.resqadam.alpha = std::max(mlr*sc, 1e-30f); p.resqadam.beta1 = 0.9f; p.resqadam.beta2 = 0.999f; p.resqadam.eps = 1e-8f; p.resqadam.wd = 0.0f;
    p.resqadam.interval = o.resqadam_interval > 0 ? o.resqadam_interval : 400;
    return p;
}

struct lbq_log_row { int64_t step; double loss, kl, mse, gnorm, lr; double val_ppl = -1; };

// Runs steps [step0, min(steps, stop_at)) and returns the loss rows. `student` is updated in place. The caller owns the backends.
static inline std::vector<lbq_log_row> lbq_train(const lbq_dense & dense, const lbq_dense & teacher, lbq_student & st, const lbq_cfg & cfg, const lbq_train_opts & o,
                                                 const std::vector<int32_t> & train_ids, const std::vector<int32_t> & val_ids,
                                                 ggml_backend_t be, int n_threads, int64_t * final_step = nullptr) {
    std::vector<lbq_log_row> rows;
    if (o.steps <= 0) throw std::runtime_error("lbqat: --steps is required");
    if (o.optimizer != "adamw" && o.optimizer != "adamw8bit" && o.optimizer != "adamw4bit" &&
        o.optimizer != "lion" && o.optimizer != "lion8bit" && o.optimizer != "lion4bit" &&
        o.optimizer != "meqmuon" && o.optimizer != "resqadam") {
        throw std::runtime_error("lbqat: --optimizer " + o.optimizer + " is not ported (adamw, adamw8bit, adamw4bit, lion, lion8bit, lion4bit, meqmuon, resqadam)");
    }
    if (o.gsq_anneal && (o.gsq_k_start <= 0.0f || o.gsq_k_end <= 0.0f)) {
        throw std::runtime_error("lbqat: --gsq-k-start and --gsq-k-end must be > 0");
    }
    const int64_t n_seq = (int64_t) train_ids.size()/cfg.seq;
    if (n_seq < 1) throw std::runtime_error("lbqat: the training data is shorter than one sequence");
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, n_threads);
    if (ggml_backend_is_cpu(be)) ggml_backend_cpu_set_n_threads(be, n_threads);
    std::vector<ggml_backend_t> bks = { be };
    if (!ggml_backend_is_cpu(be)) bks.push_back(cpu);
    ggml_backend_sched_t sched = ggml_backend_sched_new(bks.data(), nullptr, (int) bks.size(), 16384 + 600*(size_t) dense.hp.n_layer, false, true);

    // resume: params from the checkpoint were already loaded into `st` by the caller (--resume is --init-from plus state)
    gguf_context * rg = nullptr; ggml_context * rctx = nullptr;
    int64_t step0 = 0, iter0 = 1;
    if (!o.resume.empty()) {
        gguf_init_params ip = { /*no_alloc=*/ false, &rctx };
        rg = gguf_init_from_file(o.resume.c_str(), ip);
        if (!rg) throw std::runtime_error("lbqat: cannot read the checkpoint " + o.resume);
        step0 = lbq_kv_i64(rg, "lbqat.step", 0);
        iter0 = lbq_kv_i64(rg, "lbqat.iter", 1);
        const int64_t ko = gguf_find_key(rg, "lbqat.optimizer");
        if (ko >= 0 && o.optimizer != gguf_get_val_str(rg, ko)) throw std::runtime_error("lbqat: the checkpoint was trained with --optimizer " + std::string(gguf_get_val_str(rg, ko)));
        if ((uint64_t) lbq_kv_i64(rg, "lbqat.seed", (int64_t) o.seed) != o.seed) throw std::runtime_error("lbqat: the checkpoint was trained with another --seed (the data order would change)");
    }

    const bool dynamic_graph = o.gsq_anneal || o.gsq_noise_start > 0.0f;
    lbq_cfg step_cfg = cfg;
    if (o.trust_radius > 0.0f) step_cfg.trust_radius = o.trust_radius;
    if (o.offload_activations) step_cfg.grad_ckpt = true;
    if (o.gsq_anneal) {
        step_cfg.k = llama_lb_gsq_k_at(step0, o.steps, o.gsq_k_start, o.gsq_k_end);
    }
    if (o.gsq_noise_start > 0.0f) {
        step_cfg.noise_scale = llama_lb_gsq_noise_at(step0, o.steps, o.gsq_noise_start, o.gsq_noise_cutoff);
        step_cfg.ste_seed = (uint32_t) (o.seed ^ ((uint64_t) step0 * 1000003ull));
    }
    auto g = lbq_build_train_graph(teacher, dense, st, step_cfg);
    lbq_lr_ctx lrc{ &o, 0 };
    ggml_opt_params op = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_SUM);
    op.get_opt_pars = lbq_pars_cb; op.get_opt_pars_ud = &lrc;
    op.optimizer = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    op.max_grad_norm = o.clip;
    op.opt_period = cfg.accum;
    op.force_non_chunked_ce = true;
    op.q8_block = o.q8_block > 0 ? o.q8_block : 128;
    op.resqadam_rank = o.resqadam_rank > 0 ? o.resqadam_rank : 32;
    op.cautious = o.cautious;
    op.offload_checkpoints = o.offload_activations;
    ggml_opt_context_t opt = ggml_opt_init(op);
    if (o.optimizer == "adamw8bit") for (ggml_tensor * p : st.params) if (!lbq_student::is_scale(p)) ggml_opt_set_param_optimizer(opt, p, GGML_OPT_OPTIMIZER_TYPE_ADAMW8BIT);
    if (o.optimizer == "adamw4bit") for (ggml_tensor * p : st.params) if (!lbq_student::is_scale(p)) ggml_opt_set_param_optimizer(opt, p, GGML_OPT_OPTIMIZER_TYPE_ADAMW4BIT);
    if (o.optimizer == "lion")      for (ggml_tensor * p : st.params) if (!lbq_student::is_scale(p)) ggml_opt_set_param_optimizer(opt, p, GGML_OPT_OPTIMIZER_TYPE_LION);
    if (o.optimizer == "lion8bit")  for (ggml_tensor * p : st.params) if (!lbq_student::is_scale(p)) ggml_opt_set_param_optimizer(opt, p, GGML_OPT_OPTIMIZER_TYPE_LION8BIT);
    if (o.optimizer == "lion4bit")  for (ggml_tensor * p : st.params) if (!lbq_student::is_scale(p)) ggml_opt_set_param_optimizer(opt, p, GGML_OPT_OPTIMIZER_TYPE_LION4BIT);
    if (o.optimizer == "meqmuon")   for (ggml_tensor * p : st.params) if (!lbq_student::is_scale(p)) ggml_opt_set_param_optimizer(opt, p, GGML_OPT_OPTIMIZER_TYPE_MEQMUON);
    if (o.optimizer == "resqadam")  for (ggml_tensor * p : st.params) if (!lbq_student::is_scale(p)) ggml_opt_set_param_optimizer(opt, p, GGML_OPT_OPTIMIZER_TYPE_RESQADAM);
    ggml_opt_set_reuse_graphs(opt, !dynamic_graph);

    lbq_order order(n_seq, o.seed);
    const int64_t last = o.stop_at > 0 ? std::min(o.stop_at, o.steps) : o.steps;
    bool restored = o.resume.empty();
    auto t0 = std::chrono::steady_clock::now();
    auto logf = [&](const char * fmt, auto... a) { if (!o.quiet) { fprintf(stderr, fmt, a...); fflush(stderr); } };
    FILE * jl = o.out_dir.empty() ? nullptr : fopen((o.out_dir + "/log.jsonl").c_str(), "a");
    std::vector<ggml_fp16_t> dummy;
    int64_t step = step0;
    for (; step < last; ++step) {
        lrc.step = step;
        if (o.gsq_anneal) {
            step_cfg.k = llama_lb_gsq_k_at(step, o.steps, o.gsq_k_start, o.gsq_k_end);
        }
        if (o.gsq_noise_start > 0.0f) {
            step_cfg.noise_scale = llama_lb_gsq_noise_at(step, o.steps, o.gsq_noise_start, o.gsq_noise_cutoff);
        }
        double loss = 0, kl = 0, mse = 0;
        for (int mb = 0; mb < cfg.accum; ++mb) {
            std::unique_ptr<lbq_train_graph> prev_g;
            if (dynamic_graph) {
                if (o.gsq_noise_start > 0.0f) {
                    step_cfg.ste_seed = (uint32_t) (o.seed ^ ((uint64_t) (step * cfg.accum + mb + 1) * 1000003ull));
                }
                prev_g = std::move(g);
                g = lbq_build_train_graph(teacher, dense, st, step_cfg);
            }
            const int64_t r = o.rows.empty() ? order.row(step*cfg.accum + mb) : o.rows.at((size_t) (step*cfg.accum + mb));
            ggml_opt_prepare_alloc(opt, g->ctx, g->gf, g->tokens, g->loss);
            ggml_opt_alloc(opt, true);
            prev_g.reset();   // safe: ggml_backend_sched_reset has already cleared references to prev_g
            if (ggml_opt_alloc_failed(opt)) throw std::runtime_error("lbqat: graph allocation failed (out of memory)");
            if (!restored) {
                for (int i = 0; i < ggml_opt_state_count(opt); ++i) {
                    const ggml_tensor * p; const char * key; ggml_tensor * t;
                    ggml_opt_state_get(opt, i, &p, &key, &t);
                    ggml_tensor * h = ggml_get_tensor(rctx, (std::string("opt/") + p->name + "/" + key).c_str());
                    if (!h || ggml_nbytes(h) != ggml_nbytes(t)) throw std::runtime_error(std::string("lbqat: the checkpoint lacks the optimizer state ") + p->name + "/" + key);
                    ggml_backend_tensor_set(t, h->data, 0, ggml_nbytes(t));
                }
                ggml_opt_set_iter(opt, iter0);
                restored = true;
            }
            ggml_backend_tensor_set(g->tokens, train_ids.data() + (size_t) r*cfg.seq, 0, (size_t) cfg.seq*4);
            ggml_backend_tensor_set(g->pos, g->pos_data.data(), 0, g->pos_data.size()*4);
            ggml_backend_tensor_set(g->mask, g->mask_data.data(), 0, g->mask_data.size()*sizeof(ggml_fp16_t));
            ggml_opt_result_t res = ggml_opt_result_init();
            ggml_opt_eval(opt, res);
            if (ggml_opt_last_compute_status(opt) != GGML_STATUS_SUCCESS) throw std::runtime_error("lbqat: compute failed at step " + std::to_string(step));
            double l = 0; ggml_opt_result_loss(res, &l, nullptr); ggml_opt_result_free(res);
            float a = 0, b = 0;
            ggml_backend_tensor_get(g->kl, &a, 0, 4); ggml_backend_tensor_get(g->mse, &b, 0, 4);
            loss += l; kl += a/cfg.accum; mse += b/cfg.accum;
        }
        if (!std::isfinite(loss)) throw std::runtime_error("lbqat: the loss is not finite at step " + std::to_string(step));
        lbq_log_row row{ step + 1, loss, kl, mse, ggml_opt_grad_norm(opt), (double) llama_lb_lr_at(step, o.steps, o.lr, o.warmup) };
        const bool do_eval = !val_ids.empty() && ((step + 1) % o.eval_every == 0 || step + 1 == o.steps);
        if (do_eval) row.val_ppl = lbq_eval_ppl(dense, &st, cfg, val_ids, o.val_seqs, bks);
        rows.push_back(row);
        if ((step + 1) % o.log_every == 0 || step + 1 == o.steps || do_eval) {
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            logf("step %lld loss %.5g kl %.5g mse %.5g gnorm %.4g lr %.3g%s [%.0fs]\n", (long long) row.step, row.loss, row.kl, row.mse, row.gnorm, row.lr,
                 do_eval ? (" val ppl " + std::to_string(row.val_ppl)).c_str() : "", dt);
            if (jl) {
                fprintf(jl, "{\"step\": %lld, \"loss\": %.7g, \"kl\": %.7g, \"mse\": %.7g, \"gnorm\": %.7g, \"lr\": %.7g%s, \"t\": %.1f}\n", (long long) row.step, row.loss, row.kl, row.mse,
                        row.gnorm, row.lr, do_eval ? (", \"val_ppl\": " + std::to_string(row.val_ppl)).c_str() : "", dt);
                fflush(jl);
            }
        }
        if (!o.out_dir.empty() && o.save_every > 0 && (step + 1) % o.save_every == 0 && step + 1 < last) {
            lbq_save_checkpoint(o.out_dir + "/ckpt.gguf", st, opt, step + 1, (int64_t) o.seed, o.optimizer);
        }
    }
    if (!o.out_dir.empty()) lbq_save_checkpoint(o.out_dir + "/ckpt.gguf", st, opt, step, (int64_t) o.seed, o.optimizer);
    if (final_step) *final_step = step;
    if (jl) fclose(jl);
    ggml_opt_free(opt);
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    if (rg) gguf_free(rg);
    if (rctx) ggml_free(rctx);
    return rows;
}
