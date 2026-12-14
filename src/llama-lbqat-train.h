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
#include "llama-sparse-residual.h"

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
// the student: F32 or BF16 latents (or frozen 1-bit I8 signs in --scales-only mode) and F32 scales

struct lbq_student {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::vector<std::vector<std::vector<llama_lb_path>>> path;   // [layer][linear] paths (primary, residual)
    std::vector<std::vector<ggml_tensor *>> sparse_w;                 // optional frozen OATS sparse residual [d_in, d_out]
    std::vector<std::vector<llama_csr_matrix>> sparse_csr;       // compact CSR kept for checkpoint/export round-trip
    std::vector<ggml_tensor *> params;                                // trainable parameters (u,v,h,g,l or h,g,l in scales-only)
    std::vector<ggml_tensor *> frozen_signs;                          // frozen packed I8 u,v signs in scales-only mode
    ggml_type latent_type = GGML_TYPE_F32;
    bool scales_only = false;
    bool any_residual = false;
    bool any_sparse = false;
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

static inline std::vector<float> lbq_host_tensor_f32(const ggml_tensor * t) {
    const int64_t n = ggml_nelements(t);
    std::vector<float> out((size_t) n);
    if (t->type == GGML_TYPE_F32) {
        memcpy(out.data(), t->data, (size_t) n * sizeof(float));
        return out;
    }
    const ggml_type_traits * tr = ggml_get_type_traits(t->type);
    if (!tr->to_float) throw std::runtime_error(std::string("lbqat: cannot convert host tensor ") + t->name + " to F32");
    const int64_t nrow = ggml_nrows(t), nc = t->ne[0];
    for (int64_t r = 0; r < nrow; ++r) {
        tr->to_float((const uint8_t *) t->data + (size_t) r * t->nb[1], out.data() + (size_t) r * nc, nc);
    }
    return out;
}

static inline std::vector<uint8_t> lbq_pack_signs_f32(const float * v, int64_t r, int64_t rows) {
    const int64_t rb = (r + 7) / 8;
    std::vector<uint8_t> b((size_t) (rb * rows), 0);
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < r; ++j) {
            if (v[i * r + j] >= 0.0f) b[(size_t) (i * rb + (j >> 3))] |= (uint8_t) (1u << (j & 7));
        }
    }
    return b;
}

// Load student latents and scales from a latent/checkpoint GGUF.
// Supports F32 or BF16 latents (`latent_type`), or frozen packed 1-bit I8 signs (`scales_only = true`); scales h,g,l stay F32.
static inline std::unique_ptr<lbq_student> lbq_load_student(const std::string & path, const lbq_hparams & hp, ggml_backend_t be,
                                                            gguf_context ** keep_meta = nullptr, ggml_context ** keep_ctx = nullptr,
                                                            ggml_type latent_type = GGML_TYPE_F32, bool scales_only = false) {
    if (latent_type != GGML_TYPE_F32 && latent_type != GGML_TYPE_BF16) {
        throw std::runtime_error("lbqat: latent_type must be F32 or BF16");
    }
    ggml_context * hctx = nullptr;
    gguf_init_params ip = { /*no_alloc=*/ false, &hctx };
    gguf_context * g = gguf_init_from_file(path.c_str(), ip);
    if (!g) throw std::runtime_error("lbqat: cannot read the latents " + path);
    auto s = std::make_unique<lbq_student>();
    s->latent_type = scales_only ? GGML_TYPE_I8 : latent_type;
    s->scales_only = scales_only;
    const char * pths[2] = { "pri", "res" };
    const char * whats[5] = { "u", "v", "h", "g", "l" };
    s->ctx = ggml_init({ (size_t) hp.n_layer*LBQ_N_LIN*12*ggml_tensor_overhead() + 1024, nullptr, true });
    s->path.assign(hp.n_layer, std::vector<std::vector<llama_lb_path>>(LBQ_N_LIN));
    s->sparse_w.assign(hp.n_layer, std::vector<ggml_tensor *>(LBQ_N_LIN, nullptr));
    s->sparse_csr.assign(hp.n_layer, std::vector<llama_csr_matrix>(LBQ_N_LIN));
    std::vector<std::pair<ggml_tensor *, std::vector<uint8_t>>> copy_bytes;
    std::vector<std::pair<ggml_tensor *, std::vector<float>>> copy_sparse;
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
            const int64_t r = src[4]->ne[0], rb = (r + 7) / 8, d_out = hp.d_out(k), d_in = hp.d_in(k);
            const bool src_packed = (src[0]->type == GGML_TYPE_I8 && src[1]->type == GGML_TYPE_I8);
            if (src_packed && !scales_only) {
                // Loading a packed scales-only checkpoint automatically keeps scales_only mode (cannot invent continuous margins)
                s->scales_only = true;
                s->latent_type = GGML_TYPE_I8;
            }
            const bool use_packed = s->scales_only;
            const int64_t want[5][2] = { { use_packed ? rb : r, d_out }, { use_packed ? rb : r, d_in }, { d_out, 1 }, { d_in, 1 }, { r, 1 } };
            llama_lb_path lp;
            ggml_tensor ** slot[5] = { &lp.u, &lp.v, &lp.h, &lp.g, &lp.l };
            for (int w = 0; w < 5; ++w) {
                const bool is_lat = (w < 2);
                if (!is_lat) {
                    if (src[w]->type != GGML_TYPE_F32 || src[w]->ne[0] != want[w][0] || src[w]->ne[1] != want[w][1] || src[w]->ne[2] != 1) {
                        throw std::runtime_error(std::string("lbqat: scale tensor ") + src[w]->name + " has the wrong type or shape for this model");
                    }
                    ggml_tensor * t = ggml_new_tensor_1d(s->ctx, GGML_TYPE_F32, want[w][0]);
                    ggml_set_name(t, src[w]->name);
                    *slot[w] = t;
                    s->params.push_back(t);
                    std::vector<uint8_t> raw(ggml_nbytes(t));
                    memcpy(raw.data(), src[w]->data, raw.size());
                    copy_bytes.emplace_back(t, std::move(raw));
                } else {
                    const int64_t exp_ne0 = src_packed ? rb : r;
                    if (src[w]->ne[0] != exp_ne0 || src[w]->ne[1] != want[w][1] || src[w]->ne[2] != 1 ||
                        (!src_packed && src[w]->type != GGML_TYPE_F32 && src[w]->type != GGML_TYPE_BF16)) {
                        throw std::runtime_error(std::string("lbqat: latent tensor ") + src[w]->name + " has the wrong type or shape for this model");
                    }
                    if (use_packed) {
                        ggml_tensor * t = ggml_new_tensor_2d(s->ctx, GGML_TYPE_I8, rb, want[w][1]);
                        ggml_set_name(t, src[w]->name);
                        *slot[w] = t;
                        s->frozen_signs.push_back(t);
                        std::vector<uint8_t> raw;
                        if (src_packed) {
                            raw.assign((const uint8_t *) src[w]->data, (const uint8_t *) src[w]->data + ggml_nbytes(t));
                        } else {
                            const std::vector<float> vf = lbq_host_tensor_f32(src[w]);
                            raw = lbq_pack_signs_f32(vf.data(), r, want[w][1]);
                        }
                        copy_bytes.emplace_back(t, std::move(raw));
                    } else {
                        ggml_tensor * t = ggml_new_tensor_2d(s->ctx, latent_type, r, want[w][1]);
                        ggml_set_name(t, src[w]->name);
                        *slot[w] = t;
                        s->params.push_back(t);
                        std::vector<uint8_t> raw(ggml_nbytes(t));
                        if (src[w]->type == latent_type) {
                            memcpy(raw.data(), src[w]->data, raw.size());
                        } else if (latent_type == GGML_TYPE_BF16) {
                            const std::vector<float> vf = lbq_host_tensor_f32(src[w]);
                            ggml_fp32_to_bf16_row(vf.data(), (ggml_bf16_t *) raw.data(), (int64_t) vf.size());
                        } else {
                            const std::vector<float> vf = lbq_host_tensor_f32(src[w]);
                            memcpy(raw.data(), vf.data(), raw.size());
                        }
                        copy_bytes.emplace_back(t, std::move(raw));
                    }
                }
            }
            s->path[il][k].push_back(lp);
            if (p == 1) s->any_residual = true;
        }
        // Optional OATS / RS-MoE sparse residual stored as CSR tensors
        const std::string sbase = lbq_tn(il, lbq_lin_names[k]) + ".lb_sparse";
        ggml_tensor * srp = ggml_get_tensor(hctx, (sbase + ".row_ptr").c_str());
        ggml_tensor * sci = ggml_get_tensor(hctx, (sbase + ".col_idx").c_str());
        ggml_tensor * svl = ggml_get_tensor(hctx, (sbase + ".val").c_str());
        if (srp || sci || svl) {
            if (!srp || !sci || !svl) {
                throw std::runtime_error("lbqat: incomplete sparse residual tensors for " + sbase);
            }
            if (srp->type != GGML_TYPE_I32 || sci->type != GGML_TYPE_I32 || svl->type != GGML_TYPE_F32) {
                throw std::runtime_error("lbqat: wrong sparse residual tensor types for " + sbase);
            }
            llama_csr_matrix csr;
            csr.d_out = hp.d_out(k);
            csr.d_in  = hp.d_in(k);
            csr.row_ptr.assign((const int32_t *) srp->data, (const int32_t *) srp->data + ggml_nelements(srp));
            csr.col_idx.assign((const int32_t *) sci->data, (const int32_t *) sci->data + ggml_nelements(sci));
            csr.values.assign((const float *) svl->data, (const float *) svl->data + ggml_nelements(svl));
            llama_csr_validate(csr);
            std::vector<float> dense_s = llama_csr_to_dense(csr);
            ggml_tensor * sw = ggml_new_tensor_2d(s->ctx, GGML_TYPE_F32, csr.d_in, csr.d_out);
            ggml_set_name(sw, (sbase + ".dense").c_str());
            s->sparse_w[il][k] = sw;
            s->sparse_csr[il][k] = std::move(csr);
            s->any_sparse = true;
            copy_sparse.emplace_back(sw, std::move(dense_s));
        }
    }
    s->buf = ggml_backend_alloc_ctx_tensors(s->ctx, be);
    if (!s->buf) { gguf_free(g); ggml_free(hctx); throw std::runtime_error("lbqat: cannot allocate the latents on the backend"); }
    for (auto & c : copy_bytes) ggml_backend_tensor_set(c.first, c.second.data(), 0, c.second.size());
    for (auto & cs : copy_sparse) ggml_backend_tensor_set(cs.first, cs.second.data(), 0, ggml_nbytes(cs.first));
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
// offline Top-K teacher logit cache (LBK1 binary format: streaming reads, zero live teacher in VRAM)

struct lbq_topk_cache_header {
    char     magic[4];    // "LBK1"
    uint32_t version;     // 1
    uint32_t topk;        // K
    uint32_t vocab_size;  // V
    uint32_t seq_len;     // T
    uint32_t n_seqs;      // number of cached sequences
    uint64_t reserved;    // 0
};

struct lbq_topk_cache_reader {
    FILE * f = nullptr;
    lbq_topk_cache_header hdr{};
    size_t seq_bytes = 0;

    explicit lbq_topk_cache_reader(const std::string & path) {
        f = fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("lbqat: cannot open top-K teacher cache " + path);
        if (fread(&hdr, sizeof(hdr), 1, f) != 1 || memcmp(hdr.magic, "LBK1", 4) != 0 || hdr.version != 1) {
            fclose(f); f = nullptr;
            throw std::runtime_error("lbqat: invalid top-K teacher cache header in " + path);
        }
        seq_bytes = (size_t) hdr.seq_len * (size_t) hdr.topk * (sizeof(int32_t) + sizeof(ggml_fp16_t));
    }
    ~lbq_topk_cache_reader() { if (f) fclose(f); }

    void read_seq(int64_t row, std::vector<int32_t> & idx_out, std::vector<float> & logp_out) const {
        if (row < 0 || (uint64_t) row >= hdr.n_seqs) {
            throw std::runtime_error("lbqat: top-K cache sequence index out of bounds");
        }
        const size_t n = (size_t) hdr.seq_len * (size_t) hdr.topk;
        idx_out.resize(n);
        logp_out.resize(n);
        std::vector<ggml_fp16_t> lp16(n);
        const int64_t off = (int64_t) (sizeof(hdr) + (size_t) row * seq_bytes);
#ifdef _WIN32
        const int seek_rc = _fseeki64(f, off, SEEK_SET);
#else
        const int seek_rc = fseeko(f, (off_t) off, SEEK_SET);
#endif
        if (seek_rc != 0 ||
            fread(idx_out.data(), sizeof(int32_t), n, f) != n ||
            fread(lp16.data(), sizeof(ggml_fp16_t), n, f) != n) {
            throw std::runtime_error("lbqat: short read from top-K teacher cache");
        }
        ggml_fp16_to_fp32_row(lp16.data(), logp_out.data(), (int64_t) n);
    }
};

// -------------------------------------------------------------------------------------------------------------------------------
// graphs

struct lbq_train_graph {
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * tokens = nullptr, * pos = nullptr, * mask = nullptr, * loss = nullptr, * kl = nullptr, * mse = nullptr;
    ggml_tensor * topk_idx = nullptr, * topk_logp = nullptr, * ce_idx = nullptr, * ce_zero = nullptr;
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
    float relax_alpha = 0.0f;
    int lm_head_chunk = 0;   // > 0: chunked LM head over token chunks (avoids full [V, T] logit tensor)
    llama_lb_loss_type loss_type = LB_LOSS_KL;
    llama_lb_loss_norm loss_norm = LB_NORM_PAPER;
    float jsd_beta = 0.5f, skew_alpha = 0.1f;
    int topk_cache_k = 0;    // > 0: offline Top-K cached teacher mode (no live teacher graph)
    float ce_weight = 0.0f;  // optional next-token CE weight in offline Top-K cache mode
    bool grad_ckpt = false, exact_f32 = false;
    bool act_mxfp4 = false;
    int32_t mxfp4_block = 16;
    bool softmax_attn = false;   // plain softmax attention instead of flash
    bool kv_f16 = false;   // set for a GPU backend (see lbq_forward)
};

// Run the dense teacher forward once over `train_ids` and write a streaming `LBK1` Top-K teacher logit cache.
static inline void lbq_cache_teacher(const lbq_dense & teacher, const lbq_cfg & c, const std::vector<int32_t> & ids,
                                     int topk, int64_t max_seqs, const std::string & out_path,
                                     const std::vector<ggml_backend_t> & backends, bool quiet = false) {
    const int64_t T = c.seq;
    const int64_t V = teacher.hp.n_vocab;
    const int64_t K = std::max<int64_t>(1, std::min<int64_t>(topk, V));
    const int64_t avail = (int64_t) ids.size() / T;
    const int64_t n_seqs = (max_seqs > 0) ? std::min<int64_t>(avail, max_seqs) : avail;
    if (n_seqs < 1) throw std::runtime_error("lbqat cache-teacher: no full sequence of length " + std::to_string(T));

    const size_t nodes = 16384 + 1200 * (size_t) teacher.hp.n_layer;
    ggml_context * x = ggml_init({ nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false) + 4096, nullptr, true });
    ggml_tensor * tok = ggml_new_tensor_1d(x, GGML_TYPE_I32, T); ggml_set_input(tok);
    ggml_tensor * pos = ggml_new_tensor_1d(x, GGML_TYPE_I32, T); ggml_set_input(pos);
    int64_t rows = 0;
    std::vector<ggml_fp16_t> md = lbq_causal_mask(T, &rows);
    ggml_tensor * mask = ggml_new_tensor_2d(x, GGML_TYPE_F16, T, rows); ggml_set_input(mask);
    lbq_graph_in in = { tok, pos, mask };
    lbq_graph_out o = lbq_forward(x, teacher, in, [&](int il, int w, ggml_tensor * h) {
        ggml_tensor * y = ggml_mul_mat(x, teacher.layer[il].lin[w], h);
        ggml_mul_mat_set_prec(y, GGML_PREC_F32);
        return y;
    }, false, c.kv_f16, c.softmax_attn);
    ggml_set_output(o.logits);
    ggml_cgraph * gf = ggml_new_graph_custom(x, nodes, false);
    ggml_build_forward_expand(gf, o.logits);

    std::vector<ggml_backend_buffer_type_t> bufts;
    for (auto b : backends) bufts.push_back(ggml_backend_get_default_buffer_type(b));
    ggml_backend_sched_t sched = ggml_backend_sched_new(const_cast<ggml_backend_t *>(backends.data()), bufts.data(), (int) backends.size(), nodes, false, false);
    if (!ggml_backend_sched_alloc_graph(sched, gf)) {
        ggml_backend_sched_free(sched); ggml_free(x);
        throw std::runtime_error("lbqat cache-teacher: graph allocation failed");
    }

    const std::string tmp_path = out_path + ".tmp";
    FILE * f = fopen(tmp_path.c_str(), "wb");
    if (!f) { ggml_backend_sched_free(sched); ggml_free(x); throw std::runtime_error("lbqat cache-teacher: cannot open " + tmp_path); }
    lbq_topk_cache_header hdr{};
    memcpy(hdr.magic, "LBK1", 4);
    hdr.version    = 1;
    hdr.topk       = (uint32_t) K;
    hdr.vocab_size = (uint32_t) V;
    hdr.seq_len    = (uint32_t) T;
    hdr.n_seqs     = (uint32_t) n_seqs;
    hdr.reserved   = 0;
    fwrite(&hdr, sizeof(hdr), 1, f);

    std::vector<int32_t> pd((size_t) T); std::iota(pd.begin(), pd.end(), 0);
    std::vector<float> logits_h((size_t) (V * T));
    std::vector<int32_t> idx_buf((size_t) (K * T));
    std::vector<ggml_fp16_t> lp16_buf((size_t) (K * T));
    std::vector<int32_t> order((size_t) V);

    for (int64_t r = 0; r < n_seqs; ++r) {
        ggml_backend_tensor_set(tok, ids.data() + (size_t) r * T, 0, (size_t) T * sizeof(int32_t));
        ggml_backend_tensor_set(pos, pd.data(), 0, pd.size() * sizeof(int32_t));
        ggml_backend_tensor_set(mask, md.data(), 0, md.size() * sizeof(ggml_fp16_t));
        if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
            fclose(f); ggml_backend_sched_free(sched); ggml_free(x);
            throw std::runtime_error("lbqat cache-teacher: compute failed at seq " + std::to_string(r));
        }
        ggml_backend_tensor_get(o.logits, logits_h.data(), 0, logits_h.size() * sizeof(float));
        for (int64_t t = 0; t < T; ++t) {
            const float * z = logits_h.data() + (size_t) t * V;
            float max_z = -INFINITY;
            for (int64_t j = 0; j < V; ++j) if (z[j] > max_z) max_z = z[j];
            double sum_exp = 0.0;
            for (int64_t j = 0; j < V; ++j) sum_exp += std::exp((double) z[j] - (double) max_z);
            const double lse = (double) max_z + std::log(sum_exp);

            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + K, order.end(),
                              [&](int32_t a, int32_t b) { return z[a] > z[b]; });
            for (int64_t k = 0; k < K; ++k) {
                const int32_t id = order[(size_t) k];
                idx_buf[(size_t) (t * K + k)]  = id;
                lp16_buf[(size_t) (t * K + k)] = ggml_fp32_to_fp16((float) ((double) z[id] - lse));
            }
        }
        if (fwrite(idx_buf.data(), sizeof(int32_t), idx_buf.size(), f) != idx_buf.size() ||
            fwrite(lp16_buf.data(), sizeof(ggml_fp16_t), lp16_buf.size(), f) != lp16_buf.size()) {
            fclose(f); ggml_backend_sched_free(sched); ggml_free(x);
            throw std::runtime_error("lbqat cache-teacher: short write to " + tmp_path);
        }
        if (!quiet && ((r + 1) % 50 == 0 || r + 1 == n_seqs)) {
            fprintf(stderr, "cache-teacher: %lld/%lld seqs (T=%lld, K=%lld)\n", (long long) (r + 1), (long long) n_seqs, (long long) T, (long long) K);
        }
    }
    fclose(f);
    if (rename(tmp_path.c_str(), out_path.c_str()) != 0) {
        ggml_backend_sched_free(sched); ggml_free(x);
        throw std::runtime_error("lbqat cache-teacher: cannot rename " + tmp_path);
    }
    ggml_backend_sched_free(sched);
    ggml_free(x);
}

static inline std::unique_ptr<lbq_train_graph> lbq_build_train_graph(const lbq_dense * teacher, const lbq_dense & dense, const lbq_student & st, const lbq_cfg & c) {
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
    const bool use_topk_cache = c.topk_cache_k > 0;

    llama_lb_ste_cfg ste{ c.k, c.noise_scale, c.ste_seed, c.trust_radius, c.exact_f32, c.act_mxfp4, c.mxfp4_block, true };
    lbq_graph_out s_out = lbq_forward(x, dense, in, [&](int il, int w, ggml_tensor * h) {
        ggml_tensor * sw = (il < (int) st.sparse_w.size() && w < (int) st.sparse_w[il].size()) ? st.sparse_w[il][w] : nullptr;
        ggml_tensor * dskip = c.relax_alpha > 0.0f ? dense.layer[il].lin[w] : nullptr;
        return llama_lb_linear_with_sparse_residual(x, st.path[il][w], h, sw, ste, (uint32_t) (il * LBQ_N_LIN + w + 1), dskip, c.relax_alpha);
    }, c.grad_ckpt, c.kv_f16, c.softmax_attn, /*skip_lm_head=*/chunked);

    ggml_tensor * loss = nullptr;
    if (use_topk_cache) {
        g->topk_idx  = ggml_new_tensor_2d(x, GGML_TYPE_I32, c.topk_cache_k, T); ggml_set_name(g->topk_idx, "topk_idx");   ggml_set_input(g->topk_idx);
        g->topk_logp = ggml_new_tensor_2d(x, GGML_TYPE_F32, c.topk_cache_k, T); ggml_set_name(g->topk_logp, "topk_logp"); ggml_set_input(g->topk_logp);
        if (c.ce_weight > 0.0f && T > 1) {
            g->ce_idx  = ggml_new_tensor_2d(x, GGML_TYPE_I32, 1, T - 1); ggml_set_name(g->ce_idx, "ce_idx");   ggml_set_input(g->ce_idx);
            g->ce_zero = ggml_new_tensor_2d(x, GGML_TYPE_F32, 1, T - 1); ggml_set_name(g->ce_zero, "ce_zero"); ggml_set_input(g->ce_zero);
        }
        ggml_tensor * ce_out = nullptr;
        if (chunked) {
            ggml_tensor * head = dense.output ? dense.output : dense.tok_embd;
            loss = llama_lb_topk_tail_kl_loss_chunked(x, s_out.final_hidden, head, g->topk_idx, g->topk_logp,
                                                           c.lm_head_chunk, c.ce_weight, g->ce_idx, g->ce_zero,
                                                           &g->kl, &ce_out, c.loss_norm);
        } else {
            loss = llama_lb_topk_tail_kl_loss(x, s_out.logits, g->topk_idx, g->topk_logp,
                                                   c.ce_weight, g->ce_idx, g->ce_zero,
                                                   &g->kl, &ce_out, c.loss_norm);
        }
        g->mse = ce_out;   // report CE in the secondary metric slot when enabled (null when ce_weight == 0)
    } else {
        if (!teacher) throw std::runtime_error("lbqat: live teacher model required when --topk-cache is not set");
        lbq_graph_out t_out = lbq_forward(x, *teacher, in, [&](int il, int w, ggml_tensor * h) {
            ggml_tensor * y = ggml_mul_mat(x, teacher->layer[il].lin[w], h);
            ggml_mul_mat_set_prec(y, GGML_PREC_F32);
            return y;
        }, false, c.kv_f16, c.softmax_attn, /*skip_lm_head=*/chunked);
        if (chunked) {
            ggml_tensor * head = dense.output ? dense.output : dense.tok_embd;
            loss = llama_lb_distill_loss_chunked(x, s_out.final_hidden, t_out.final_hidden, head, s_out.taps, t_out.taps,
                                                      c.lam, c.lm_head_chunk, c.loss_type, c.jsd_beta, c.skew_alpha, &g->kl, &g->mse, c.loss_norm);
        } else {
            loss = llama_lb_distill_loss_ex(x, s_out.logits, s_out.taps, t_out.logits, t_out.taps,
                                                 c.lam, c.loss_type, c.jsd_beta, c.skew_alpha, &g->kl, &g->mse, c.loss_norm);
        }
    }
    g->loss = ggml_scale(x, loss, 1.0f/(float) c.accum);
    ggml_set_output(g->loss); ggml_set_output(g->kl); if (g->mse) ggml_set_output(g->mse);
    g->gf = ggml_new_graph_custom(x, nodes, true);
    ggml_build_forward_expand(g->gf, g->loss);
    return g;
}

static inline std::unique_ptr<lbq_train_graph> lbq_build_train_graph(const lbq_dense & teacher, const lbq_dense & dense, const lbq_student & st, const lbq_cfg & c) {
    return lbq_build_train_graph(&teacher, dense, st, c);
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
        if (st) {
            llama_lb_ste_cfg ste{ c.k, 0.0f, 0u, 0.0f, false };
            ggml_tensor * sw = (il < (int) st->sparse_w.size() && w < (int) st->sparse_w[il].size()) ? st->sparse_w[il][w] : nullptr;
            return llama_lb_linear_with_sparse_residual(x, st->path[il][w], h, sw, ste, 0u);
        }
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
    const size_t n_sparse_t = st.any_sparse ? st.sparse_csr.size() * LBQ_N_LIN * 3 : 0;
    ggml_context * hc = ggml_init({ (size_t) (st.params.size() + st.frozen_signs.size() + n_state + n_sparse_t + 8)*ggml_tensor_overhead() + 4096, nullptr, true });
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> pairs;   // (host tensor, device source)
    gguf_context * g = gguf_init_empty();
    auto add = [&](const std::string & name, ggml_tensor * src) {
        ggml_tensor * h = ggml_new_tensor(hc, src->type, ggml_n_dims(src), src->ne);
        ggml_set_name(h, name.c_str());
        pairs.emplace_back(h, src);
    };
    for (ggml_tensor * p : st.params) add(p->name, p);
    for (ggml_tensor * s : st.frozen_signs) add(s->name, s);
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
    if (st.any_sparse) {
        for (size_t il = 0; il < st.sparse_csr.size(); ++il) {
            for (size_t k = 0; k < st.sparse_csr[il].size(); ++k) {
                const auto & csr = st.sparse_csr[il][k];
                if (csr.row_ptr.empty()) continue;
                const std::string sbase = lbq_tn((int) il, lbq_lin_names[k]) + ".lb_sparse";
                ggml_tensor * trp = ggml_new_tensor_1d(hc, GGML_TYPE_I32, (int64_t) csr.row_ptr.size());
                ggml_set_name(trp, (sbase + ".row_ptr").c_str()); trp->data = const_cast<int32_t *>(csr.row_ptr.data()); gguf_add_tensor(g, trp);
                ggml_tensor * tci = ggml_new_tensor_1d(hc, GGML_TYPE_I32, (int64_t) csr.col_idx.size());
                ggml_set_name(tci, (sbase + ".col_idx").c_str()); tci->data = const_cast<int32_t *>(csr.col_idx.data()); gguf_add_tensor(g, tci);
                ggml_tensor * tvl = ggml_new_tensor_1d(hc, GGML_TYPE_F32, (int64_t) csr.values.size());
                ggml_set_name(tvl, (sbase + ".val").c_str()); tvl->data = const_cast<float *>(csr.values.data()); gguf_add_tensor(g, tvl);
            }
        }
    }
    gguf_set_val_u32(g, "lbqat.version", 1);
    gguf_set_val_u64(g, "lbqat.step", (uint64_t) step);
    gguf_set_val_u64(g, "lbqat.iter", opt ? (uint64_t) ggml_opt_get_iter(opt) : 1);
    gguf_set_val_u64(g, "lbqat.seed", (uint64_t) seed);
    gguf_set_val_f32(g, "lbqat.bpw", st.bpw);
    gguf_set_val_str(g, "lbqat.optimizer", optimizer.c_str());
    gguf_set_val_str(g, "lbqat.latent_dtype", st.scales_only ? "i8_packed" : (st.latent_type == GGML_TYPE_BF16 ? "bf16" : "f32"));
    gguf_set_val_bool(g, "lbqat.scales_only", st.scales_only);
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
    ggml_context * nctx = ggml_init({ (size_t) hp.n_layer*LBQ_N_LIN*15*ggml_tensor_overhead() + 4096, nullptr, true });
    std::vector<std::vector<uint8_t>> keep;   // host bytes of the new tensors; they must outlive the write
    keep.reserve((size_t) hp.n_layer*LBQ_N_LIN*15);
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
                if (lat->type == GGML_TYPE_I8) {
                    std::vector<uint8_t> b(ggml_nbytes(lat));
                    ggml_backend_tensor_get(lat, b.data(), 0, b.size());
                    return b;
                }
                const std::vector<float> v = lbq_tensor_f32(lat);   // ne [r, rows]: handles F32 & BF16
                return lbq_pack_signs_f32(v.data(), r, rows);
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
        if (st.any_sparse && il < (int) st.sparse_csr.size() && !st.sparse_csr[il][k].row_ptr.empty()) {
            const auto & csr = st.sparse_csr[il][k];
            const std::string sbase = name + ".lb_sparse";
            std::vector<uint8_t> b_rp(csr.row_ptr.size() * sizeof(int32_t));
            std::vector<uint8_t> b_ci(csr.col_idx.size() * sizeof(int32_t));
            std::vector<uint8_t> b_vl(csr.values.size() * sizeof(ggml_fp16_t));
            memcpy(b_rp.data(), csr.row_ptr.data(), b_rp.size());
            memcpy(b_ci.data(), csr.col_idx.data(), b_ci.size());
            ggml_fp32_to_fp16_row(csr.values.data(), (ggml_fp16_t *) b_vl.data(), (int64_t) csr.values.size());
            add_new(sbase + ".row_ptr", GGML_TYPE_I32, (int64_t) csr.row_ptr.size(), 0, std::move(b_rp));
            add_new(sbase + ".col_idx", GGML_TYPE_I32, (int64_t) csr.col_idx.size(), 0, std::move(b_ci));
            add_new(sbase + ".val",     GGML_TYPE_F16, (int64_t) csr.values.size(),  0, std::move(b_vl));
        }
    }
    if (st.bpw > 0) gguf_set_val_f32(out, "littlebit.bpw", st.bpw);
    gguf_set_val_bool(out, "littlebit.residual", any_res);
    if (st.any_sparse) gguf_set_val_bool(out, "littlebit.sparse_residual", true);
    lbq_atomic_write(out, out_path);
    gguf_free(out); gguf_free(src); ggml_free(nctx); ggml_free(dctx);
}

// -------------------------------------------------------------------------------------------------------------------------------
// the training loop

struct lbq_train_opts {
    std::string optimizer = "adamw";   // adamw | adamw8bit | adamw4bit | lion | lion8bit | lion4bit | meqmuon | resqadam | adopt | apollo | dion | dion3 | mars_m | schedule_free
    int64_t steps = 0, stop_at = 0, log_every = 10, eval_every = 200, save_every = 500;
    int val_seqs = 16;
    int resqadam_rank = 32, resqadam_interval = 400, q8_block = 128;
    bool cautious = false;
    bool cautious_wd = false;
    bool polar_express = false;
    bool wsds_schedule = false;
    bool gsq_anneal = false;
    float gsq_k_start = 8.0f, gsq_k_end = 48.0f;
    float gsq_noise_start = 0.0f, gsq_noise_cutoff = 0.8f;
    float relax_start = 0.0f, relax_cutoff = 0.5f;
    float trust_radius = 0.0f;
    bool offload_activations = false;
    bool act_mxfp4 = false;
    int32_t mxfp4_block = 16;
    std::string topk_cache;            // optional LBK1 Top-K teacher cache (zero live teacher in VRAM)
    float ce_weight = 0.0f;            // optional next-token CE weight with --topk-cache
    bool scales_only = false;          // Tier 2A: frozen 1-bit packed signs, train only F32 scales (h, g, l)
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
    float sc = 1.0f;
    if (o.optimizer == "schedule_free") {
        if (o.wsds_schedule && c->step == 0) {
            std::fprintf(stderr, "llama-lbqat-train: warning: --wsds decay is ignored with --optimizer schedule_free (using warmup + constant LR to preserve primal averaging)\n");
        }
        const int64_t w = std::max<int64_t>(0, (int64_t) std::llround((double) o.steps * (double) o.warmup));
        sc = (w > 0 && c->step < w) ? (float) (c->step + 1) / (float) w : 1.0f;
    } else if (o.wsds_schedule) {
        ggml_opt_wsds_params wp{};
        wp.base_lr = 1.0f;
        wp.min_lr = 0.0f;
        wp.warmup_steps = std::max<int64_t>(0, (int64_t) std::llround((double) o.steps * (double) o.warmup));
        wp.decay_steps = std::max<int64_t>(1, o.steps / 5);
        wp.stable_steps = std::max<int64_t>(0, o.steps - wp.warmup_steps - wp.decay_steps);
        wp.decay_start = -1;
        wp.decay_type = GGML_OPT_WSDS_DECAY_1_MINUS_SQRT;
        sc = ggml_opt_lr_wsds(c->step, &wp);
    } else {
        sc = llama_lb_lr_at(c->step, o.steps, 1.0f, o.warmup);
    }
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
    p.adopt.alpha  = std::max(mlr*sc, 1e-30f); p.adopt.beta1  = 0.9f; p.adopt.beta2  = 0.9999f; p.adopt.eps  = 1e-6f; p.adopt.wd  = 0.0f;
    p.apollo.alpha = std::max(mlr*sc, 1e-30f); p.apollo.beta1 = 0.9f; p.apollo.beta2 = 0.999f;  p.apollo.eps = 1e-8f; p.apollo.wd = 0.0f; p.apollo.interval = 200;
    p.dion.alpha   = std::max(mlr*sc, 1e-30f); p.dion.mu = 0.95f; p.dion.rho = 0.2f; p.dion.eps = 1e-8f; p.dion.wd = 0.0f;
    p.dion3.alpha  = std::max(mlr*sc, 1e-30f); p.dion3.mu = 0.95f; p.dion3.rho = 0.2f; p.dion3.eps = 1e-8f; p.dion3.wd = 0.0f;
    p.mars_m.alpha = std::max(mlr*sc, 1e-30f); p.mars_m.beta1 = 0.95f; p.mars_m.beta2 = 0.99f; p.mars_m.eps = 1e-8f; p.mars_m.wd = 0.0f; p.mars_m.gamma = 0.025f;
    p.schedule_free.alpha = std::max(mlr*sc, 1e-30f); p.schedule_free.beta1 = 0.9f; p.schedule_free.beta2 = 0.999f; p.schedule_free.eps = 1e-8f; p.schedule_free.wd = 0.0f;
    return p;
}

struct lbq_log_row { int64_t step; double loss, kl, mse, gnorm, lr; double val_ppl = -1; };

// Runs steps [step0, min(steps, stop_at)) and returns the loss rows. `student` is updated in place. The caller owns the backends.
// `teacher` may be null when `o.topk_cache` is provided (offline Top-K teacher cache mode, zero live teacher VRAM).
static inline std::vector<lbq_log_row> lbq_train(const lbq_dense & dense, const lbq_dense * teacher, lbq_student & st, const lbq_cfg & cfg, const lbq_train_opts & o,
                                                 const std::vector<int32_t> & train_ids, const std::vector<int32_t> & val_ids,
                                                 ggml_backend_t be, int n_threads, int64_t * final_step = nullptr) {
    std::vector<lbq_log_row> rows;
    if (o.steps <= 0) throw std::runtime_error("lbqat: --steps is required");
    if (o.optimizer != "adamw" && o.optimizer != "adamw8bit" && o.optimizer != "adamw4bit" &&
        o.optimizer != "lion" && o.optimizer != "lion8bit" && o.optimizer != "lion4bit" &&
        o.optimizer != "meqmuon" && o.optimizer != "resqadam" &&
        o.optimizer != "adopt" && o.optimizer != "apollo" && o.optimizer != "dion" &&
        o.optimizer != "dion3" && o.optimizer != "mars_m" && o.optimizer != "schedule_free") {
        throw std::runtime_error("lbqat: --optimizer " + o.optimizer + " is not ported (adamw, adamw8bit, adamw4bit, lion, lion8bit, lion4bit, meqmuon, resqadam, adopt, apollo, dion, dion3, mars_m, schedule_free)");
    }
    if (o.gsq_anneal && (o.gsq_k_start <= 0.0f || o.gsq_k_end <= 0.0f)) {
        throw std::runtime_error("lbqat: --gsq-k-start and --gsq-k-end must be > 0");
    }
    std::unique_ptr<lbq_topk_cache_reader> topk_reader;
    int64_t n_seq = (int64_t) train_ids.size() / cfg.seq;
    if (!o.topk_cache.empty()) {
        topk_reader = std::make_unique<lbq_topk_cache_reader>(o.topk_cache);
        if ((int64_t) topk_reader->hdr.vocab_size != dense.hp.n_vocab) {
            throw std::runtime_error("lbqat: --topk-cache vocab_size mismatch with model");
        }
        if ((int64_t) topk_reader->hdr.seq_len != cfg.seq) {
            throw std::runtime_error("lbqat: --topk-cache seq_len (" + std::to_string(topk_reader->hdr.seq_len) + ") != --seq (" + std::to_string(cfg.seq) + ")");
        }
        n_seq = std::min<int64_t>(n_seq, (int64_t) topk_reader->hdr.n_seqs);
    } else if (!teacher) {
        throw std::runtime_error("lbqat: teacher model is required unless --topk-cache is supplied");
    }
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

    const bool dynamic_graph = o.gsq_anneal || o.gsq_noise_start > 0.0f || o.relax_start > 0.0f || o.act_mxfp4;
    lbq_cfg step_cfg = cfg;
    if (topk_reader) {
        step_cfg.topk_cache_k = (int) topk_reader->hdr.topk;
        step_cfg.ce_weight    = o.ce_weight;
    }
    if (o.trust_radius > 0.0f) step_cfg.trust_radius = o.trust_radius;
    if (o.offload_activations) step_cfg.grad_ckpt = true;
    if (o.act_mxfp4) {
        step_cfg.act_mxfp4 = true;
        step_cfg.mxfp4_block = o.mxfp4_block <= 16 ? 16 : 32;
        step_cfg.ste_seed = (uint32_t) (o.seed ^ ((uint64_t) step0 * 1000003ull));
    }
    if (o.gsq_anneal) {
        step_cfg.k = llama_lb_gsq_k_at(step0, o.steps, o.gsq_k_start, o.gsq_k_end);
    }
    if (o.gsq_noise_start > 0.0f) {
        step_cfg.noise_scale = llama_lb_gsq_noise_at(step0, o.steps, o.gsq_noise_start, o.gsq_noise_cutoff);
        step_cfg.ste_seed = (uint32_t) (o.seed ^ ((uint64_t) step0 * 1000003ull));
    }
    if (o.relax_start > 0.0f) {
        step_cfg.relax_alpha = llama_lb_relax_alpha_at(step0, o.steps, o.relax_start, o.relax_cutoff);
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
    op.cautious_wd = o.cautious_wd;
    op.polar_express = o.polar_express;
    op.offload_checkpoints = o.offload_activations;
    if (st.latent_type == GGML_TYPE_BF16) {
        op.master_weights = GGML_OPT_MASTER_NONE;   // BF16 latents use counter-based stochastic rounding; scales remain F32
        op.sr_seed = (uint32_t) (o.seed ? o.seed : 1337u);
    }
    ggml_opt_context_t opt = ggml_opt_init(op);
    if (!st.scales_only) {
        if (o.optimizer == "adamw8bit")     for (ggml_tensor * p : st.params) if (!lbq_student::is_scale(p)) ggml_opt_set_param_optimizer(opt, p, GGML_OPT_OPTIMIZER_TYPE_ADAMW8BIT);
        if (o.optimizer == "adamw4bit")     for (ggml_tensor * p : st.params) if (!lbq_student::is_scale(p)) ggml_opt_set_param_optimizer(opt, p, GGML_OPT_OPTIMIZER_TYPE_ADAMW4BIT);
        if (o.optimizer == "lion")          for (ggml_tensor * p : st.params) if (!lbq_student::is_scale(p)) ggml_opt_set_param_optimizer(opt, p, GGML_OPT_OPTIMIZER_TYPE_LION);
        if (o.optimizer == "lion8bit")      for (ggml_tensor * p : st.params) if (!lbq_student::is_scale(p)) ggml_opt_set_param_optimizer(opt, p, GGML_OPT_OPTIMIZER_TYPE_LION8BIT);
        if (o.optimizer == "lion4bit")      for (ggml_tensor * p : st.params) if (!lbq_student::is_scale(p)) ggml_opt_set_param_optimizer(opt, p, GGML_OPT_OPTIMIZER_TYPE_LION4BIT);
        if (o.optimizer == "meqmuon")       for (ggml_tensor * p : st.params) if (!lbq_student::is_scale(p)) ggml_opt_set_param_optimizer(opt, p, GGML_OPT_OPTIMIZER_TYPE_MEQMUON);
        if (o.optimizer == "resqadam")      for (ggml_tensor * p : st.params) if (!lbq_student::is_scale(p)) ggml_opt_set_param_optimizer(opt, p, GGML_OPT_OPTIMIZER_TYPE_RESQADAM);
        if (o.optimizer == "adopt")         for (ggml_tensor * p : st.params) if (!lbq_student::is_scale(p)) ggml_opt_set_param_optimizer(opt, p, GGML_OPT_OPTIMIZER_TYPE_ADOPT);
        if (o.optimizer == "apollo")        for (ggml_tensor * p : st.params) if (!lbq_student::is_scale(p)) ggml_opt_set_param_optimizer(opt, p, GGML_OPT_OPTIMIZER_TYPE_APOLLO);
        if (o.optimizer == "dion")          for (ggml_tensor * p : st.params) if (!lbq_student::is_scale(p)) ggml_opt_set_param_optimizer(opt, p, GGML_OPT_OPTIMIZER_TYPE_DION);
        if (o.optimizer == "dion3")         for (ggml_tensor * p : st.params) if (!lbq_student::is_scale(p)) ggml_opt_set_param_optimizer(opt, p, GGML_OPT_OPTIMIZER_TYPE_DION3);
        if (o.optimizer == "mars_m")        for (ggml_tensor * p : st.params) if (!lbq_student::is_scale(p)) ggml_opt_set_param_optimizer(opt, p, GGML_OPT_OPTIMIZER_TYPE_MARS_M);
        if (o.optimizer == "schedule_free") for (ggml_tensor * p : st.params) if (!lbq_student::is_scale(p)) ggml_opt_set_param_optimizer(opt, p, GGML_OPT_OPTIMIZER_TYPE_SCHEDULE_FREE);
    }
    ggml_opt_set_reuse_graphs(opt, !dynamic_graph);

    lbq_order order(n_seq, o.seed);
    const int64_t last = o.stop_at > 0 ? std::min(o.stop_at, o.steps) : o.steps;
    bool restored = o.resume.empty();
    auto t0 = std::chrono::steady_clock::now();
    auto logf = [&](const char * fmt, auto... a) { if (!o.quiet) { fprintf(stderr, fmt, a...); fflush(stderr); } };
    FILE * jl = o.out_dir.empty() ? nullptr : fopen((o.out_dir + "/log.jsonl").c_str(), "a");
    std::vector<int32_t> topk_idx_h, ce_idx_h;
    std::vector<float> topk_lp_h, ce_zero_h;
    if (topk_reader && o.ce_weight > 0.0f && cfg.seq > 1) {
        ce_idx_h.resize((size_t) (cfg.seq - 1));
        ce_zero_h.assign((size_t) (cfg.seq - 1), 0.0f);
    }
    int64_t step = step0;
    for (; step < last; ++step) {
        lrc.step = step;
        if (o.gsq_anneal) {
            step_cfg.k = llama_lb_gsq_k_at(step, o.steps, o.gsq_k_start, o.gsq_k_end);
        }
        if (o.gsq_noise_start > 0.0f) {
            step_cfg.noise_scale = llama_lb_gsq_noise_at(step, o.steps, o.gsq_noise_start, o.gsq_noise_cutoff);
        }
        if (o.relax_start > 0.0f) {
            step_cfg.relax_alpha = llama_lb_relax_alpha_at(step, o.steps, o.relax_start, o.relax_cutoff);
        }
        double loss = 0, kl = 0, mse = 0;
        for (int mb = 0; mb < cfg.accum; ++mb) {
            std::unique_ptr<lbq_train_graph> prev_g;
            if (dynamic_graph) {
                if (o.gsq_noise_start > 0.0f || o.act_mxfp4) {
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
            const int32_t * seq_ptr = train_ids.data() + (size_t) r * cfg.seq;
            ggml_backend_tensor_set(g->tokens, seq_ptr, 0, (size_t) cfg.seq * 4);
            ggml_backend_tensor_set(g->pos, g->pos_data.data(), 0, g->pos_data.size() * 4);
            ggml_backend_tensor_set(g->mask, g->mask_data.data(), 0, g->mask_data.size() * sizeof(ggml_fp16_t));
            if (topk_reader) {
                topk_reader->read_seq(r, topk_idx_h, topk_lp_h);
                ggml_backend_tensor_set(g->topk_idx,  topk_idx_h.data(), 0, topk_idx_h.size() * sizeof(int32_t));
                ggml_backend_tensor_set(g->topk_logp, topk_lp_h.data(),  0, topk_lp_h.size() * sizeof(float));
                if (g->ce_idx && g->ce_zero) {
                    for (int t = 0; t < cfg.seq - 1; ++t) ce_idx_h[(size_t) t] = seq_ptr[t + 1];
                    ggml_backend_tensor_set(g->ce_idx,  ce_idx_h.data(),  0, ce_idx_h.size() * sizeof(int32_t));
                    ggml_backend_tensor_set(g->ce_zero, ce_zero_h.data(), 0, ce_zero_h.size() * sizeof(float));
                }
            }
            ggml_opt_result_t res = ggml_opt_result_init();
            ggml_opt_eval(opt, res);
            if (ggml_opt_last_compute_status(opt) != GGML_STATUS_SUCCESS) throw std::runtime_error("lbqat: compute failed at step " + std::to_string(step));
            double l = 0; ggml_opt_result_loss(res, &l, nullptr); ggml_opt_result_free(res);
            float a = 0, b = 0;
            ggml_backend_tensor_get(g->kl, &a, 0, 4);
            if (g->mse) ggml_backend_tensor_get(g->mse, &b, 0, 4);
            loss += l; kl += a/cfg.accum; mse += b/cfg.accum;
        }
        if (!std::isfinite(loss)) throw std::runtime_error("lbqat: the loss is not finite at step " + std::to_string(step));
        lbq_log_row row{ step + 1, loss, kl, mse, ggml_opt_grad_norm(opt), (double) llama_lb_lr_at(step, o.steps, o.lr, o.warmup) };
        const bool do_eval = !val_ids.empty() && ((step + 1) % o.eval_every == 0 || step + 1 == o.steps);
        if (do_eval) row.val_ppl = lbq_eval_ppl(dense, &st, cfg, val_ids, o.val_seqs, bks);
        rows.push_back(row);
        if ((step + 1) % o.log_every == 0 || step + 1 == o.steps || do_eval) {
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            logf("step %lld loss %.5g kl %.5g %s %.5g gnorm %.4g lr %.3g%s [%.0fs]\n", (long long) row.step, row.loss, row.kl,
                 topk_reader ? "ce" : "mse", row.mse, row.gnorm, row.lr,
                 do_eval ? (" val ppl " + std::to_string(row.val_ppl)).c_str() : "", dt);
            if (jl) {
                fprintf(jl, "{\"step\": %lld, \"loss\": %.7g, \"kl\": %.7g, \"%s\": %.7g, \"gnorm\": %.7g, \"lr\": %.7g%s, \"t\": %.1f}\n", (long long) row.step, row.loss, row.kl,
                        topk_reader ? "ce" : "mse", row.mse, row.gnorm, row.lr, do_eval ? (", \"val_ppl\": " + std::to_string(row.val_ppl)).c_str() : "", dt);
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

static inline std::vector<lbq_log_row> lbq_train(const lbq_dense & dense, const lbq_dense & teacher, lbq_student & st, const lbq_cfg & cfg, const lbq_train_opts & o,
                                                 const std::vector<int32_t> & train_ids, const std::vector<int32_t> & val_ids,
                                                 ggml_backend_t be, int n_threads, int64_t * final_step = nullptr) {
    return lbq_train(dense, &teacher, st, cfg, o, train_ids, val_ids, be, n_threads, final_step);
}
