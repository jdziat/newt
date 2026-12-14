// Native C++/GGML LTX-2.5 Flow-Matching LoRA & LittleBit QAT Trainer.
//
// Reuses the exact AVTransformer3DModel forward graph from `llama-ltx2.cpp`
// (`ltx2_build_dit_step_graph`) plus `llama-lbqat.h` / `llama-lbqat-init.h`
// and `GGML_OP_OPT_STEP_EX` (all 14 optimizers + Cautious + BF16+SR + Tier 2A
// packed 1-bit `--scales-only` via `GGML_OP_LITTLEBIT_UNPACK` + GSQ / RelaxQAT /
// QuEST / Quartet II MS-EDEN MXFP4 STE).
//
// Supported workflows (CPU & CUDA):
//   1. `ltx2_init_latents_gguf`:    Dual-SVID initialization of all 28 target linears
//                                   per AV block (+ optional connectors) to a latents GGUF.
//   2. `ltx2_cache_teacher`:        Precompute frozen teacher (v_pred, a_pred) velocity
//                                   targets (`LTXC` binary cache) for zero-teacher-VRAM QAT.
//   3. `ltx2_train_lora`:           Rectified-flow velocity-matching LoRA training with
//                                   exact 0-weight masking on I2V/keyframe conditioned frames,
//                                   exporting a Llama LoRA GGUF loadable by both
//                                   `ltx2_lora_attach` and `ltx2_lora_merge`.
//   4. `ltx2_train_qat`:            Full LittleBit QAT (live teacher, offline `--teacher-cache`,
//                                   and/or rectified-flow velocity anchor; F32, BF16+SR, or
//                                   Tier 2A `--scales-only`; byte-exact checkpoint/resume;
//                                   direct strict-conformance LittleBit LTX-2.5 GGUF export).

#pragma once

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-opt.h"
#include "gguf.h"

#include "llama-ltx2.h"
#include "llama-ltx2-gpu.h"
#include "llama-lbqat.h"
#include "llama-lbqat-train.h"
#include "llama-lbqat-init.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// -------------------------------------------------------------------------------------------------
// Target linear inventory: 28 large linear projections per LTX-2.5 AV block
// -------------------------------------------------------------------------------------------------

enum ltx2_target_group {
    LTX2_TGT_ALL   = 0,  // all 28 linears/block (video+audio attn + ff)
    LTX2_TGT_ATTN  = 1,  // 24 attention linears/block
    LTX2_TGT_FF    = 2,  // 4 FF linears/block
    LTX2_TGT_VIDEO = 3,  // attn1, attn2, ff (video stream only)
};

static inline ltx2_target_group ltx2_parse_target_group(const std::string & s) {
    if (s.empty() || s == "all")   return LTX2_TGT_ALL;
    if (s == "attn")               return LTX2_TGT_ATTN;
    if (s == "ff")                 return LTX2_TGT_FF;
    if (s == "video")              return LTX2_TGT_VIDEO;
    throw std::runtime_error("ltx2-train: unknown --targets '" + s + "' (expected all, attn, ff, video)");
}

struct ltx2_linear_ref {
    std::string          name;     // GGUF tensor name, e.g. "transformer_blocks.0.attn1.to_q.weight"
    std::string          base;     // without ".weight", for LoRA GGUF naming
    int                  block = 0;
    struct ggml_tensor * dense = nullptr;
    int64_t              d_in  = 0;
    int64_t              d_out = 0;
    bool                 is_attn = false;
    bool                 is_video = false;
    // Pointer to the corresponding field inside a caller-owned `ltx2_block_weights` array:
    struct ltx2_lb_weight  * lb_slot   = nullptr;
    struct ltx2_lora_delta * lora_slot = nullptr;
};

static inline std::vector<ltx2_linear_ref> ltx2_enumerate_block_linears(
        std::vector<struct ltx2_block_weights> & blocks,
        ltx2_target_group group = LTX2_TGT_ALL) {
    std::vector<ltx2_linear_ref> out;
    auto push_lin = [&](int bi, const std::string & base, struct ggml_tensor * w,
                        struct ltx2_lb_weight * lb, struct ltx2_lora_delta * lora,
                        bool is_attn, bool is_video) {
        if (group == LTX2_TGT_ATTN  && !is_attn)  return;
        if (group == LTX2_TGT_FF    && is_attn)   return;
        if (group == LTX2_TGT_VIDEO && !is_video) return;
        ltx2_linear_ref r;
        r.name     = base + ".weight";
        r.base     = base;
        r.block    = bi;
        r.dense    = w;
        r.d_in     = w ? w->ne[0] : (lb ? lb->d_in : 0);
        r.d_out    = w ? w->ne[1] : (lb ? lb->d_out : 0);
        r.is_attn  = is_attn;
        r.is_video = is_video;
        r.lb_slot  = lb;
        r.lora_slot = lora;
        out.push_back(std::move(r));
    };
    auto push_attn = [&](int bi, const std::string & p, struct ltx2_attn_weights & a, bool is_video) {
        push_lin(bi, p + ".to_q",     a.to_q,   &a.to_q_lb,   &a.to_q_lora,   true, is_video);
        push_lin(bi, p + ".to_k",     a.to_k,   &a.to_k_lb,   &a.to_k_lora,   true, is_video);
        push_lin(bi, p + ".to_v",     a.to_v,   &a.to_v_lb,   &a.to_v_lora,   true, is_video);
        push_lin(bi, p + ".to_out.0", a.to_out, &a.to_out_lb, &a.to_out_lora, true, is_video);
    };
    for (int i = 0; i < (int) blocks.size(); ++i) {
        const std::string p = "transformer_blocks." + std::to_string(i);
        auto & b = blocks[(size_t) i];
        push_attn(i, p + ".attn1",               b.attn1,               true);
        push_attn(i, p + ".attn2",               b.attn2,               true);
        push_attn(i, p + ".audio_attn1",         b.audio_attn1,         false);
        push_attn(i, p + ".audio_attn2",         b.audio_attn2,         false);
        push_attn(i, p + ".audio_to_video_attn", b.audio_to_video_attn, false);
        push_attn(i, p + ".video_to_audio_attn", b.video_to_audio_attn, false);
        push_lin(i, p + ".ff.net.0.proj",       b.ff.in,       &b.ff.in_lb,       &b.ff.in_lora,       false, true);
        push_lin(i, p + ".ff.net.2",            b.ff.out,      &b.ff.out_lb,      &b.ff.out_lora,      false, true);
        push_lin(i, p + ".audio_ff.net.0.proj", b.audio_ff.in, &b.audio_ff.in_lb, &b.audio_ff.in_lora, false, false);
        push_lin(i, p + ".audio_ff.net.2",      b.audio_ff.out, &b.audio_ff.out_lb, &b.audio_ff.out_lora, false, false);
    }
    return out;
}

// -------------------------------------------------------------------------------------------------
// Sample pack (`LTXS`) & Offline Teacher Velocity Cache (`LTXC`)
// -------------------------------------------------------------------------------------------------

struct ltx2_train_sample {
    int32_t width  = 0;
    int32_t height = 0;
    int32_t frames = 0;
    int32_t seq_a  = 0;
    int32_t seq_tv = 0;
    int32_t seq_ta = 0;
    int32_t in_ch  = 0;
    int32_t dim_v  = 0;
    int32_t dim_a  = 0;
    int32_t n_cond_frames = 0;
    std::vector<float> vid_x0;  // [in_ch * width * height * frames]
    std::vector<float> aud_x0;  // [in_ch * seq_a]
    std::vector<float> cond_v;  // [dim_v * seq_tv]
    std::vector<float> cond_a;  // [dim_a * seq_ta]
};

static inline void ltx2_save_samples(const std::string & path, const std::vector<ltx2_train_sample> & samples) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("ltx2-train: cannot write sample file " + path);
    const char magic[4] = { 'L', 'T', 'X', 'S' };
    const uint32_t ver = 1;
    const uint32_t n   = (uint32_t) samples.size();
    f.write(magic, 4);
    f.write((const char *) &ver, 4);
    f.write((const char *) &n, 4);
    for (const auto & s : samples) {
        int32_t hdr[10] = { s.width, s.height, s.frames, s.seq_a, s.seq_tv, s.seq_ta,
                            s.in_ch, s.dim_v, s.dim_a, s.n_cond_frames };
        f.write((const char *) hdr, sizeof(hdr));
        f.write((const char *) s.vid_x0.data(), (std::streamsize) (s.vid_x0.size() * sizeof(float)));
        f.write((const char *) s.aud_x0.data(), (std::streamsize) (s.aud_x0.size() * sizeof(float)));
        f.write((const char *) s.cond_v.data(), (std::streamsize) (s.cond_v.size() * sizeof(float)));
        f.write((const char *) s.cond_a.data(), (std::streamsize) (s.cond_a.size() * sizeof(float)));
    }
    if (!f) throw std::runtime_error("ltx2-train: short write on " + path);
}

static inline std::vector<ltx2_train_sample> ltx2_load_samples(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("ltx2-train: cannot open sample file " + path);
    char magic[4] = {};
    uint32_t ver = 0, n = 0;
    f.read(magic, 4);
    f.read((char *) &ver, 4);
    f.read((char *) &n, 4);
    if (!f || memcmp(magic, "LTXS", 4) != 0 || ver != 1 || n == 0) {
        throw std::runtime_error("ltx2-train: invalid LTXS sample file " + path);
    }
    std::vector<ltx2_train_sample> out(n);
    for (uint32_t i = 0; i < n; ++i) {
        int32_t hdr[10] = {};
        f.read((char *) hdr, sizeof(hdr));
        auto & s = out[i];
        s.width = hdr[0]; s.height = hdr[1]; s.frames = hdr[2]; s.seq_a = hdr[3];
        s.seq_tv = hdr[4]; s.seq_ta = hdr[5]; s.in_ch = hdr[6];
        s.dim_v = hdr[7]; s.dim_a = hdr[8]; s.n_cond_frames = hdr[9];
        s.vid_x0.resize((size_t) s.in_ch * s.width * s.height * s.frames);
        s.aud_x0.resize((size_t) s.in_ch * s.seq_a);
        s.cond_v.resize((size_t) s.dim_v * s.seq_tv);
        s.cond_a.resize((size_t) s.dim_a * s.seq_ta);
        f.read((char *) s.vid_x0.data(), (std::streamsize) (s.vid_x0.size() * sizeof(float)));
        f.read((char *) s.aud_x0.data(), (std::streamsize) (s.aud_x0.size() * sizeof(float)));
        f.read((char *) s.cond_v.data(), (std::streamsize) (s.cond_v.size() * sizeof(float)));
        f.read((char *) s.cond_a.data(), (std::streamsize) (s.cond_a.size() * sizeof(float)));
        if (!f) throw std::runtime_error("ltx2-train: truncated LTXS sample file " + path);
    }
    return out;
}

struct ltx2_teacher_cache_entry {
    int32_t sample_idx = 0;
    float   timestep   = 0.5f;
    std::vector<float> vid_xt;
    std::vector<float> aud_xt;
    std::vector<float> vid_v_target; // teacher predicted video velocity
    std::vector<float> aud_v_target; // teacher predicted audio velocity
};

static inline void ltx2_save_teacher_cache(const std::string & path,
                                           const std::vector<ltx2_teacher_cache_entry> & entries) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("ltx2-train: cannot write teacher cache " + path);
    const char magic[4] = { 'L', 'T', 'X', 'C' };
    const uint32_t ver = 1;
    const uint32_t n   = (uint32_t) entries.size();
    f.write(magic, 4);
    f.write((const char *) &ver, 4);
    f.write((const char *) &n, 4);
    for (const auto & e : entries) {
        const uint32_t nv = (uint32_t) e.vid_xt.size();
        const uint32_t na = (uint32_t) e.aud_xt.size();
        f.write((const char *) &e.sample_idx, 4);
        f.write((const char *) &e.timestep, 4);
        f.write((const char *) &nv, 4);
        f.write((const char *) &na, 4);
        f.write((const char *) e.vid_xt.data(),       (std::streamsize) (nv * sizeof(float)));
        f.write((const char *) e.aud_xt.data(),       (std::streamsize) (na * sizeof(float)));
        f.write((const char *) e.vid_v_target.data(), (std::streamsize) (nv * sizeof(float)));
        f.write((const char *) e.aud_v_target.data(), (std::streamsize) (na * sizeof(float)));
    }
    if (!f) throw std::runtime_error("ltx2-train: short write on teacher cache " + path);
}

static inline std::vector<ltx2_teacher_cache_entry> ltx2_load_teacher_cache(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("ltx2-train: cannot open teacher cache " + path);
    char magic[4] = {};
    uint32_t ver = 0, n = 0;
    f.read(magic, 4);
    f.read((char *) &ver, 4);
    f.read((char *) &n, 4);
    if (!f || memcmp(magic, "LTXC", 4) != 0 || ver != 1 || n == 0) {
        throw std::runtime_error("ltx2-train: invalid LTXC teacher cache " + path);
    }
    std::vector<ltx2_teacher_cache_entry> out(n);
    for (uint32_t i = 0; i < n; ++i) {
        auto & e = out[i];
        uint32_t nv = 0, na = 0;
        f.read((char *) &e.sample_idx, 4);
        f.read((char *) &e.timestep, 4);
        f.read((char *) &nv, 4);
        f.read((char *) &na, 4);
        e.vid_xt.resize(nv);
        e.aud_xt.resize(na);
        e.vid_v_target.resize(nv);
        e.aud_v_target.resize(na);
        f.read((char *) e.vid_xt.data(),       (std::streamsize) (nv * sizeof(float)));
        f.read((char *) e.aud_xt.data(),       (std::streamsize) (na * sizeof(float)));
        f.read((char *) e.vid_v_target.data(), (std::streamsize) (nv * sizeof(float)));
        f.read((char *) e.aud_v_target.data(), (std::streamsize) (na * sizeof(float)));
        if (!f) throw std::runtime_error("ltx2-train: truncated LTXC teacher cache " + path);
    }
    return out;
}

// -------------------------------------------------------------------------------------------------
// RAII migration of `ltx2_ctx` base weights onto a compute backend (restores host ptrs on exit)
// -------------------------------------------------------------------------------------------------

struct ltx2_dit_gpu_guard {
    struct saved_ptr {
        struct ggml_tensor * t;
        void * data;
        ggml_backend_buffer_t buf;
    };
    std::vector<saved_ptr> saved;
    std::vector<ggml_backend_buffer_t> bufs;

    ltx2_dit_gpu_guard(struct ltx2_ctx * m, ggml_backend_t be) {
        if (!m || !be || ggml_backend_is_cpu(be)) return;
        struct ggml_context * cw = ltx2_dit_weight_ctx(m);
        if (!cw) return;
        bool already_on_dev = false;
        for (struct ggml_tensor * t = ggml_get_first_tensor(cw); t; t = ggml_get_next_tensor(cw, t)) {
            if (t->buffer) { already_on_dev = true; break; }
        }
        if (already_on_dev) return;
        for (struct ggml_tensor * t = ggml_get_first_tensor(cw); t; t = ggml_get_next_tensor(cw, t)) {
            saved.push_back({ t, t->data, t->buffer });
        }
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(be);
        size_t bytes = 0;
        if (!ltx2_ctx_to_buft(cw, buft, bufs, &bytes)) {
            restore();
            throw std::runtime_error("ltx2-train: failed to migrate DiT weights to backend");
        }
    }
    void restore() {
        for (const auto & s : saved) {
            s.t->data   = s.data;
            s.t->buffer = s.buf;
        }
        saved.clear();
        for (auto b : bufs) {
            if (b) ggml_backend_buffer_free(b);
        }
        bufs.clear();
    }
    ~ltx2_dit_gpu_guard() { restore(); }
    ltx2_dit_gpu_guard(const ltx2_dit_gpu_guard &) = delete;
    ltx2_dit_gpu_guard & operator=(const ltx2_dit_gpu_guard &) = delete;
};

// Uploads host-populated `aux` tensors (RoPE tables, sinusoidal timestep embeddings)
// onto `be` as a real backend buffer so CUDA kernels never dereference host pointers
// and `ggml_backend_sched` recognizes them cleanly on both CPU and GPU.
struct ltx2_aux_upload {
    ggml_backend_buffer_t buf = nullptr;

    void upload(ggml_context * aux, ggml_backend_t be) {
        std::vector<ggml_tensor *> ts;
        std::vector<std::vector<uint8_t>> bytes;
        for (ggml_tensor * t = ggml_get_first_tensor(aux); t; t = ggml_get_next_tensor(aux, t)) {
            if (!t->data || t->view_src) continue;
            const size_t nb = ggml_nbytes(t);
            std::vector<uint8_t> b(nb);
            memcpy(b.data(), t->data, nb);
            ts.push_back(t);
            bytes.push_back(std::move(b));
            t->data   = nullptr;
            t->buffer = nullptr;
        }
        if (ts.empty()) return;
        ggml_set_no_alloc(aux, true);
        buf = ggml_backend_alloc_ctx_tensors(aux, be);
        if (!buf) throw std::runtime_error("ltx2-train: failed to upload aux tensors to backend");
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (size_t i = 0; i < ts.size(); ++i) {
            ggml_backend_tensor_set(ts[i], bytes[i].data(), 0, bytes[i].size());
        }
    }
    ~ltx2_aux_upload() { if (buf) ggml_backend_buffer_free(buf); }
};

// Helper: copy all GGUF KVs except `skip`
static inline void ltx2_copy_gguf_kv(const gguf_context * src, gguf_context * dst,
                                     const std::vector<std::string> & skip = {}) {
    const int64_t n_kv = gguf_get_n_kv(src);
    for (int64_t i = 0; i < n_kv; ++i) {
        const char * k = gguf_get_key(src, i);
        bool skip_it = false;
        for (const auto & s : skip) if (s == k) { skip_it = true; break; }
        if (skip_it) continue;
        switch (gguf_get_kv_type(src, i)) {
            case GGUF_TYPE_UINT8:   gguf_set_val_u8(dst, k, gguf_get_val_u8(src, i)); break;
            case GGUF_TYPE_INT8:    gguf_set_val_i8(dst, k, gguf_get_val_i8(src, i)); break;
            case GGUF_TYPE_UINT16:  gguf_set_val_u16(dst, k, gguf_get_val_u16(src, i)); break;
            case GGUF_TYPE_INT16:   gguf_set_val_i16(dst, k, gguf_get_val_i16(src, i)); break;
            case GGUF_TYPE_UINT32:  gguf_set_val_u32(dst, k, gguf_get_val_u32(src, i)); break;
            case GGUF_TYPE_INT32:   gguf_set_val_i32(dst, k, gguf_get_val_i32(src, i)); break;
            case GGUF_TYPE_FLOAT32: gguf_set_val_f32(dst, k, gguf_get_val_f32(src, i)); break;
            case GGUF_TYPE_BOOL:    gguf_set_val_bool(dst, k, gguf_get_val_bool(src, i)); break;
            case GGUF_TYPE_STRING:  gguf_set_val_str(dst, k, gguf_get_val_str(src, i)); break;
            case GGUF_TYPE_UINT64:  gguf_set_val_u64(dst, k, gguf_get_val_u64(src, i)); break;
            case GGUF_TYPE_INT64:   gguf_set_val_i64(dst, k, gguf_get_val_i64(src, i)); break;
            case GGUF_TYPE_FLOAT64: gguf_set_val_f64(dst, k, gguf_get_val_f64(src, i)); break;
            default: break;
        }
    }
}

static inline std::vector<float> ltx2_read_tensor_f32(const ggml_tensor * t) {
    const int64_t n = ggml_nelements(t);
    std::vector<float> out((size_t) n);
    std::vector<uint8_t> raw(ggml_nbytes(t));
    if (t->buffer) {
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    } else {
        memcpy(raw.data(), t->data, raw.size());
    }
    if (t->type == GGML_TYPE_F32) {
        memcpy(out.data(), raw.data(), raw.size());
    } else if (t->type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) raw.data(), out.data(), n);
    } else if (t->type == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row((const ggml_bf16_t *) raw.data(), out.data(), n);
    } else {
        const auto * traits = ggml_get_type_traits(t->type);
        if (!traits || !traits->to_float) {
            throw std::runtime_error(std::string("ltx2-train: cannot dequantize tensor ") + t->name);
        }
        traits->to_float(raw.data(), out.data(), n);
    }
    return out;
}

// -------------------------------------------------------------------------------------------------
// 1. Native Dual-SVID Latents Initialization (`ltx2_init_latents_gguf`)
// -------------------------------------------------------------------------------------------------

struct ltx2_init_opts {
    double bpw         = 1.0;
    bool   residual    = true;
    int    rank_align  = 8;
    int    refine_hg   = 2;
    uint64_t seed      = 1337;
    ltx2_target_group targets = LTX2_TGT_ALL;
    std::map<int, double> bpw_by_block;
    bool   quiet       = false;
};

static inline void ltx2_init_latents_gguf(
        struct ltx2_ctx * m,
        const ltx2_init_opts & opt,
        const std::string & out_path) {
    int n_blocks = 0;
    const struct ltx2_block_weights * raw_blks = ltx2_blocks_of(m, &n_blocks);
    if (!raw_blks || n_blocks <= 0) throw std::runtime_error("ltx2-train: DiT has no blocks");
    std::vector<struct ltx2_block_weights> blocks(raw_blks, raw_blks + n_blocks);
    const auto refs = ltx2_enumerate_block_linears(blocks, opt.targets);

    const size_t n_paths = opt.residual ? 2 : 1;
    // Estimate memory for host context holding all latents
    size_t mem = (size_t) (refs.size() * n_paths * 5 + 32) * (ggml_tensor_overhead() + 64);
    std::vector<std::vector<llama_lb_path_host>> all_paths(refs.size());
    for (size_t idx = 0; idx < refs.size(); ++idx) {
        const auto & ref = refs[idx];
        if (!ref.dense) throw std::runtime_error("ltx2-train: init expects a dense DiT GGUF (got LittleBit at " + ref.name + ")");
        const double bpw = opt.bpw_by_block.count(ref.block) ? opt.bpw_by_block.at(ref.block) : opt.bpw;
        int64_t r = llama_lb_choose_rank(ref.d_out, ref.d_in, bpw, opt.residual);
        if (opt.rank_align > 1 && r >= opt.rank_align) r = (r / opt.rank_align) * opt.rank_align;
        r = std::max<int64_t>(1, std::min<int64_t>(r, std::min(ref.d_out, ref.d_in)));
        const std::vector<float> W = ltx2_read_tensor_f32(ref.dense);
        all_paths[idx] = llama_whitened_dual_svid(
            W.data(), ref.d_out, ref.d_in, r, opt.residual,
            LB_WHITEN_NONE, nullptr, nullptr, 0.5, opt.refine_hg, opt.seed + (uint64_t) idx * 31);
        for (const auto & p : all_paths[idx]) {
            mem += (p.u.size() + p.v.size() + p.h.size() + p.g.size() + p.l.size()) * sizeof(float) + 512;
        }
    }

    ggml_context * hctx = ggml_init({ mem, nullptr, false });
    gguf_context * g    = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "ltx2-lbqat-latents");
    gguf_set_val_f32(g, "lbqat.bpw", (float) opt.bpw);
    gguf_set_val_bool(g, "lbqat.residual", opt.residual);

    static const char * tags[2] = { "lb", "lb_res" };
    for (size_t idx = 0; idx < refs.size(); ++idx) {
        const auto & ref = refs[idx];
        for (size_t pi = 0; pi < all_paths[idx].size(); ++pi) {
            const auto & p = all_paths[idx][pi];
            const std::string pre = ref.name + "." + tags[pi];
            auto add2d = [&](const std::string & nm, int64_t n0, int64_t n1, const std::vector<float> & data) {
                ggml_tensor * t = ggml_new_tensor_2d(hctx, GGML_TYPE_F32, n0, n1);
                ggml_set_name(t, nm.c_str());
                memcpy(t->data, data.data(), data.size() * sizeof(float));
                gguf_add_tensor(g, t);
            };
            auto add1d = [&](const std::string & nm, int64_t n0, const std::vector<float> & data) {
                ggml_tensor * t = ggml_new_tensor_1d(hctx, GGML_TYPE_F32, n0);
                ggml_set_name(t, nm.c_str());
                memcpy(t->data, data.data(), data.size() * sizeof(float));
                gguf_add_tensor(g, t);
            };
            add2d(pre + ".u", p.r, p.d_out, p.u);
            add2d(pre + ".v", p.r, p.d_in,  p.v);
            add1d(pre + ".h", p.d_out, p.h);
            add1d(pre + ".g", p.d_in,  p.g);
            add1d(pre + ".l", p.r,     p.l);
        }
    }
    const bool ok = gguf_write_to_file(g, out_path.c_str(), false);
    gguf_free(g);
    ggml_free(hctx);
    if (!ok) throw std::runtime_error("ltx2-train: failed to write latents GGUF " + out_path);
    if (!opt.quiet) {
        fprintf(stderr, "ltx2-train: initialized %zu linears (bpw=%.2f, residual=%d) -> %s\n",
                refs.size(), opt.bpw, (int) opt.residual, out_path.c_str());
    }
}

// -------------------------------------------------------------------------------------------------
// 2. Offline Teacher Velocity Cache (`ltx2_cache_teacher`)
// -------------------------------------------------------------------------------------------------

static inline float ltx2_sample_logit_normal_t(std::mt19937_64 & rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const float z = nd(rng);
    const float t = 1.0f / (1.0f + std::exp(-z));
    return std::max(0.02f, std::min(0.98f, t));
}

static inline void ltx2_make_noisy_sample(
        const ltx2_train_sample & s, float t, std::mt19937_64 & rng,
        std::vector<float> & vid_xt, std::vector<float> & vid_v_flow,
        std::vector<float> & aud_xt, std::vector<float> & aud_v_flow) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    vid_xt.resize(s.vid_x0.size());
    vid_v_flow.resize(s.vid_x0.size());
    const size_t n_cond_elems = (size_t) s.n_cond_frames * (size_t) s.width * (size_t) s.height * (size_t) s.in_ch;
    for (size_t i = 0; i < s.vid_x0.size(); ++i) {
        const float eps = nd(rng);
        if (i < n_cond_elems) {
            vid_xt[i]     = s.vid_x0[i];   // I2V/keyframe prefix stays clean at t=0
            vid_v_flow[i] = 0.0f;
        } else {
            vid_xt[i]     = (1.0f - t) * s.vid_x0[i] + t * eps;
            vid_v_flow[i] = eps - s.vid_x0[i];
        }
    }
    aud_xt.resize(s.aud_x0.size());
    aud_v_flow.resize(s.aud_x0.size());
    for (size_t i = 0; i < s.aud_x0.size(); ++i) {
        const float eps = nd(rng);
        aud_xt[i]     = (1.0f - t) * s.aud_x0[i] + t * eps;
        aud_v_flow[i] = eps - s.aud_x0[i];
    }
}

static inline void ltx2_cache_teacher(
        struct ltx2_ctx * teacher,
        const std::vector<ltx2_train_sample> & samples,
        int n_entries,
        uint64_t seed,
        const std::string & out_path,
        ggml_backend_t be,
        bool quiet = false) {
    if (samples.empty() || n_entries <= 0) throw std::runtime_error("ltx2-train: cache-teacher requires samples and n_entries > 0");
    ltx2_dit_gpu_guard guard(teacher, be);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    std::vector<ggml_backend_t> bks = { be };
    if (!ggml_backend_is_cpu(be)) bks.push_back(cpu);

    std::mt19937_64 rng(seed);
    std::vector<ltx2_teacher_cache_entry> entries((size_t) n_entries);
    for (int ei = 0; ei < n_entries; ++ei) {
        const int si = ei % (int) samples.size();
        const auto & s = samples[(size_t) si];
        const float t = ltx2_sample_logit_normal_t(rng);
        std::vector<float> vid_xt, vid_vf, aud_xt, aud_vf;
        ltx2_make_noisy_sample(s, t, rng, vid_xt, vid_vf, aud_xt, aud_vf);

        const size_t aux_mem = 32ull * 1024 * 1024;
        const size_t n_nodes = 131072;
        const size_t g_mem   = n_nodes * (ggml_tensor_overhead() + 96) + ggml_graph_overhead_custom(n_nodes, false);
        ggml_context * aux = ggml_init({ aux_mem, nullptr, false });
        ggml_context * ctx = ggml_init({ g_mem,   nullptr, true  });

        ggml_tensor * tv = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.in_ch, s.width, s.height, s.frames);
        ggml_tensor * ta = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.in_ch, s.seq_a);
        ggml_tensor * cv = s.seq_tv > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.dim_v, s.seq_tv) : nullptr;
        ggml_tensor * ca = s.seq_ta > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.dim_a, s.seq_ta) : nullptr;
        ggml_set_input(tv); ggml_set_input(ta);
        if (cv) ggml_set_input(cv);
        if (ca) ggml_set_input(ca);

        ggml_tensor * pv = nullptr, * pa = nullptr;
        if (!ltx2_build_dit_step_graph(teacher, ctx, aux, tv, ta, cv, ca, t, s.n_cond_frames,
                                       nullptr, false, &pv, &pa, nullptr, nullptr)) {
            ggml_free(ctx); ggml_free(aux); ggml_backend_free(cpu);
            throw std::runtime_error("ltx2-train: teacher forward graph build failed");
        }
        ltx2_aux_upload aux_up;
        aux_up.upload(aux, be);
        ggml_set_output(pv); ggml_set_output(pa);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, n_nodes, false);
        ggml_build_forward_expand(gf, pv);
        ggml_build_forward_expand(gf, pa);

        ggml_backend_sched_t sched = ggml_backend_sched_new(bks.data(), nullptr, (int) bks.size(), n_nodes, false, true);
        ggml_backend_sched_set_tensor_backend(sched, tv, be);
        ggml_backend_sched_set_tensor_backend(sched, ta, be);
        if (cv) ggml_backend_sched_set_tensor_backend(sched, cv, be);
        if (ca) ggml_backend_sched_set_tensor_backend(sched, ca, be);
        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            ggml_backend_sched_free(sched); ggml_free(ctx); ggml_free(aux); ggml_backend_free(cpu);
            throw std::runtime_error("ltx2-train: teacher graph alloc failed");
        }
        ggml_backend_tensor_set(tv, vid_xt.data(), 0, vid_xt.size() * sizeof(float));
        ggml_backend_tensor_set(ta, aud_xt.data(), 0, aud_xt.size() * sizeof(float));
        if (cv) ggml_backend_tensor_set(cv, s.cond_v.data(), 0, s.cond_v.size() * sizeof(float));
        if (ca) ggml_backend_tensor_set(ca, s.cond_a.data(), 0, s.cond_a.size() * sizeof(float));
        if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
            ggml_backend_sched_free(sched); ggml_free(ctx); ggml_free(aux); ggml_backend_free(cpu);
            throw std::runtime_error("ltx2-train: teacher forward compute failed");
        }
        auto & e = entries[(size_t) ei];
        e.sample_idx = si;
        e.timestep   = t;
        e.vid_xt     = std::move(vid_xt);
        e.aud_xt     = std::move(aud_xt);
        e.vid_v_target.resize(e.vid_xt.size());
        e.aud_v_target.resize(e.aud_xt.size());
        ggml_backend_tensor_get(pv, e.vid_v_target.data(), 0, e.vid_v_target.size() * sizeof(float));
        ggml_backend_tensor_get(pa, e.aud_v_target.data(), 0, e.aud_v_target.size() * sizeof(float));

        ggml_backend_sched_free(sched);
        ggml_free(ctx);
        ggml_free(aux);
    }
    ggml_backend_free(cpu);
    ltx2_save_teacher_cache(out_path, entries);
    if (!quiet) {
        fprintf(stderr, "ltx2-train: cached %d teacher velocity entries -> %s\n", n_entries, out_path.c_str());
    }
}

// -------------------------------------------------------------------------------------------------
// Shared MSE loss helper (with exact zero-weight slice on conditioned video prefix frames)
// -------------------------------------------------------------------------------------------------

static inline ggml_tensor * ltx2_mse_loss(ggml_context * ctx, ggml_tensor * pred, ggml_tensor * target) {
    ggml_tensor * diff = ggml_sub(ctx, pred, target);
    ggml_tensor * sq   = ggml_sqr(ctx, diff);
    ggml_tensor * flat = ggml_reshape_1d(ctx, ggml_cont(ctx, sq), ggml_nelements(sq));
    return ggml_mean(ctx, flat);
}

static inline ggml_tensor * ltx2_masked_video_mse(
        ggml_context * ctx, ggml_tensor * pred, ggml_tensor * target, int n_cond_frames) {
    if (n_cond_frames <= 0 || n_cond_frames >= (int) pred->ne[3]) {
        return ltx2_mse_loss(ctx, pred, target);
    }
    const int64_t f_uncond = pred->ne[3] - n_cond_frames;
    const size_t  off      = (size_t) n_cond_frames * pred->nb[3];
    ggml_tensor * p_u = ggml_view_4d(ctx, pred,   pred->ne[0], pred->ne[1], pred->ne[2], f_uncond,
                                     pred->nb[1], pred->nb[2], pred->nb[3], off);
    ggml_tensor * t_u = ggml_view_4d(ctx, target, target->ne[0], target->ne[1], target->ne[2], f_uncond,
                                     target->nb[1], target->nb[2], target->nb[3], off);
    return ltx2_mse_loss(ctx, p_u, t_u);
}

struct ltx2_step_row {
    int   step  = 0;
    float loss  = 0.0f;
    float vloss = 0.0f;
    float aloss = 0.0f;
    float gnorm = 0.0f;
    float lr    = 0.0f;
};

// -------------------------------------------------------------------------------------------------
// 3. Native C++ Flow-Matching LoRA Training (`ltx2_train_lora` + `ltx2_export_lora_gguf`)
// -------------------------------------------------------------------------------------------------

struct ltx2_lora_train_opts {
    int         rank         = 8;
    float       alpha        = 8.0f;
    std::string optimizer    = "adamw";
    ggml_type   adapter_type = GGML_TYPE_F32; // F32 or BF16 (+SR)
    ltx2_target_group targets = LTX2_TGT_ALL;
    int         steps        = 10;
    float       lr           = 1e-3f;
    float       warmup       = 0.05f;
    float       clip         = 1.0f;
    float       audio_weight = 1.0f;
    int         q8_block     = 128;
    bool        cautious     = false;
    uint64_t    seed         = 42;
    std::string export_out;
    bool        quiet        = false;
};

struct ltx2_lora_adapter_state {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    int rank = 0;
    float alpha = 0.0f;
    struct pair_entry {
        std::string base;
        ggml_tensor * a = nullptr; // [d_in, rank]
        ggml_tensor * b = nullptr; // [rank, d_out]
    };
    std::vector<pair_entry> pairs;
    std::vector<ggml_tensor *> params;

    ~ltx2_lora_adapter_state() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
    }
};

static inline void ltx2_export_lora_gguf(const ltx2_lora_adapter_state & st, const std::string & out_path) {
    size_t mem = (st.pairs.size() * 2 + 16) * (ggml_tensor_overhead() + 64);
    for (const auto & p : st.pairs) {
        mem += (size_t) (ggml_nelements(p.a) + ggml_nelements(p.b)) * sizeof(float) + 512;
    }
    ggml_context * hctx = ggml_init({ mem, nullptr, false });
    gguf_context * g    = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "ltxv");
    gguf_set_val_str(g, "adapter.type", "lora");
    gguf_set_val_f32(g, "adapter.lora.alpha", st.alpha);
    for (const auto & p : st.pairs) {
        const auto va = ltx2_read_tensor_f32(p.a);
        const auto vb = ltx2_read_tensor_f32(p.b);
        ggml_tensor * ta = ggml_new_tensor_2d(hctx, GGML_TYPE_F32, p.a->ne[0], p.a->ne[1]);
        ggml_tensor * tb = ggml_new_tensor_2d(hctx, GGML_TYPE_F32, p.b->ne[0], p.b->ne[1]);
        ggml_set_name(ta, (p.base + ".weight.lora_a").c_str());
        ggml_set_name(tb, (p.base + ".weight.lora_b").c_str());
        memcpy(ta->data, va.data(), va.size() * sizeof(float));
        memcpy(tb->data, vb.data(), vb.size() * sizeof(float));
        gguf_add_tensor(g, ta);
        gguf_add_tensor(g, tb);
    }
    const bool ok = gguf_write_to_file(g, out_path.c_str(), false);
    gguf_free(g);
    ggml_free(hctx);
    if (!ok) throw std::runtime_error("ltx2-train: failed to export LoRA GGUF " + out_path);
}

static inline void ltx2_validate_optimizer(const std::string & name) {
    static const char * allowed[] = {
        "adamw", "adamw8bit", "adamw4bit", "lion", "lion8bit", "lion4bit",
        "meqmuon", "normuon", "resqadam", "adopt", "apollo", "dion", "adafactor", "sgdm", "sgd"
    };
    for (const char * a : allowed) {
        if (name == a) return;
    }
    throw std::runtime_error("ltx2-train: unknown --optimizer '" + name + "'");
}

static inline std::vector<ltx2_step_row> ltx2_train_lora(
        struct ltx2_ctx * m,
        const std::vector<ltx2_train_sample> & samples,
        const ltx2_lora_train_opts & opt,
        ggml_backend_t be,
        std::unique_ptr<ltx2_lora_adapter_state> * out_state = nullptr) {
    if (!m || samples.empty() || opt.steps <= 0 || opt.rank <= 0) {
        throw std::runtime_error("ltx2-train: invalid LoRA training arguments");
    }
    ltx2_dit_gpu_guard guard(m, be);

    int n_blocks = 0;
    const struct ltx2_block_weights * raw_blks = ltx2_blocks_of(m, &n_blocks);
    std::vector<struct ltx2_block_weights> blocks(raw_blks, raw_blks + n_blocks);
    auto refs = ltx2_enumerate_block_linears(blocks, opt.targets);

    auto st = std::make_unique<ltx2_lora_adapter_state>();
    st->rank  = opt.rank;
    st->alpha = opt.alpha;
    const float eff_scale = opt.alpha / (float) opt.rank;

    const size_t p_mem = (refs.size() * 2 + 32) * ggml_tensor_overhead() + 4096;
    st->ctx = ggml_init({ p_mem, nullptr, true });
    st->pairs.reserve(refs.size());
    for (auto & r : refs) {
        ggml_tensor * a = ggml_new_tensor_2d(st->ctx, opt.adapter_type, r.d_in, opt.rank);
        ggml_tensor * b = ggml_new_tensor_2d(st->ctx, opt.adapter_type, opt.rank, r.d_out);
        ggml_set_name(a, (r.base + ".lora_a").c_str());
        ggml_set_name(b, (r.base + ".lora_b").c_str());
        ggml_set_param(a);
        ggml_set_param(b);
        r.lora_slot->a     = a;
        r.lora_slot->b     = b;
        r.lora_slot->scale = eff_scale;
        st->pairs.push_back({ r.base, a, b });
        st->params.push_back(a);
        st->params.push_back(b);
    }
    st->buf = ggml_backend_alloc_ctx_tensors(st->ctx, be);
    if (!st->buf) throw std::runtime_error("ltx2-train: failed to allocate LoRA adapter tensors");

    // Kaiming init for A, zero init for B (standard LoRA: step-0 delta is identically 0)
    std::mt19937_64 init_rng(opt.seed);
    for (auto & p : st->pairs) {
        const float std_a = 1.0f / std::sqrt((float) p.a->ne[0]);
        std::normal_distribution<float> nd(0.0f, std_a);
        std::vector<float> va((size_t) ggml_nelements(p.a));
        for (float & v : va) v = nd(init_rng);
        std::vector<float> vb((size_t) ggml_nelements(p.b), 0.0f);
        auto upload = [](ggml_tensor * t, const std::vector<float> & src) {
            if (t->type == GGML_TYPE_F32) {
                ggml_backend_tensor_set(t, src.data(), 0, src.size() * sizeof(float));
            } else if (t->type == GGML_TYPE_BF16) {
                std::vector<ggml_bf16_t> bf(src.size());
                ggml_fp32_to_bf16_row(src.data(), bf.data(), (int64_t) src.size());
                ggml_backend_tensor_set(t, bf.data(), 0, bf.size() * sizeof(ggml_bf16_t));
            }
        };
        upload(p.a, va);
        upload(p.b, vb);
    }

    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    std::vector<ggml_backend_t> bks = { be };
    if (!ggml_backend_is_cpu(be)) bks.push_back(cpu);

    struct opt_lr_state { float lr = 1e-3f; } lrs;
    ltx2_validate_optimizer(opt.optimizer);

    std::mt19937_64 rng(opt.seed + 999);
    std::vector<ltx2_step_row> rows;
    rows.reserve((size_t) opt.steps);

    std::vector<std::vector<float>> opt_m(st->params.size()), opt_v(st->params.size());
    for (size_t pi = 0; pi < st->params.size(); ++pi) {
        opt_m[pi].assign((size_t) ggml_nelements(st->params[pi]), 0.0f);
        opt_v[pi].assign((size_t) ggml_nelements(st->params[pi]), 0.0f);
    }

    for (int step = 1; step <= opt.steps; ++step) {
        const auto & s = samples[(size_t) ((step - 1) % (int) samples.size())];
        const float t = ltx2_sample_logit_normal_t(rng);
        std::vector<float> vid_xt, vid_vf, aud_xt, aud_vf;
        ltx2_make_noisy_sample(s, t, rng, vid_xt, vid_vf, aud_xt, aud_vf);
        lrs.lr = llama_lb_lr_at(step - 1, opt.steps, opt.lr, opt.warmup);

        const size_t aux_mem = 32ull * 1024 * 1024;
        const size_t n_nodes = 131072;
        const size_t g_mem   = n_nodes * (ggml_tensor_overhead() + 128) + 2 * ggml_graph_overhead_custom(n_nodes, true);
        ggml_context * aux = ggml_init({ aux_mem, nullptr, false });
        ggml_context * ctx = ggml_init({ g_mem,   nullptr, true  });

        ggml_tensor * tv = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.in_ch, s.width, s.height, s.frames);
        ggml_tensor * ta = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.in_ch, s.seq_a);
        ggml_tensor * yv = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.in_ch, s.width, s.height, s.frames);
        ggml_tensor * ya = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.in_ch, s.seq_a);
        ggml_tensor * cv = s.seq_tv > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.dim_v, s.seq_tv) : nullptr;
        ggml_tensor * ca = s.seq_ta > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.dim_a, s.seq_ta) : nullptr;
        ggml_set_input(tv); ggml_set_input(ta); ggml_set_input(yv); ggml_set_input(ya);
        if (cv) ggml_set_input(cv);
        if (ca) ggml_set_input(ca);

        ggml_tensor * pv = nullptr, * pa = nullptr;
        if (!ltx2_build_dit_step_graph(m, ctx, aux, tv, ta, cv, ca, t, s.n_cond_frames,
                                       blocks.data(), false, &pv, &pa, nullptr, nullptr)) {
            ggml_free(ctx); ggml_free(aux);
            ggml_backend_free(cpu);
            throw std::runtime_error("ltx2-train: LoRA forward graph failed");
        }
        ltx2_aux_upload aux_up;
        aux_up.upload(aux, be);
        ggml_tensor * lv = ltx2_masked_video_mse(ctx, pv, yv, s.n_cond_frames);
        ggml_tensor * la = ltx2_mse_loss(ctx, pa, ya);
        ggml_tensor * loss = opt.audio_weight > 0.0f
            ? ggml_add(ctx, lv, ggml_scale(ctx, la, opt.audio_weight))
            : lv;
        ggml_set_loss(loss);
        ggml_set_output(loss); ggml_set_output(lv); ggml_set_output(la);

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, n_nodes, true);
        ggml_build_forward_expand(gf, loss);
        ggml_cgraph * gb = ggml_graph_dup(ctx, gf, false);
        ggml_build_backward_expand(ctx, gb, nullptr, GGML_TYPE_F32, nullptr);
        for (ggml_tensor * p : st->params) {
            if (ggml_tensor * g = ggml_graph_get_grad(gb, p)) {
                ggml_set_output(g);
            }
        }

        ggml_backend_sched_t sched = ggml_backend_sched_new(bks.data(), nullptr, (int) bks.size(), n_nodes, false, true);
        ggml_backend_sched_set_tensor_backend(sched, tv, be);
        ggml_backend_sched_set_tensor_backend(sched, ta, be);
        ggml_backend_sched_set_tensor_backend(sched, yv, be);
        ggml_backend_sched_set_tensor_backend(sched, ya, be);
        if (cv) ggml_backend_sched_set_tensor_backend(sched, cv, be);
        if (ca) ggml_backend_sched_set_tensor_backend(sched, ca, be);
        if (!ggml_backend_sched_alloc_graph(sched, gb)) {
            ggml_backend_sched_free(sched); ggml_free(ctx); ggml_free(aux); ggml_backend_free(cpu);
            throw std::runtime_error("ltx2-train: LoRA backward alloc failed");
        }
        ggml_graph_reset(gb);
        ggml_backend_tensor_set(tv, vid_xt.data(), 0, vid_xt.size() * sizeof(float));
        ggml_backend_tensor_set(ta, aud_xt.data(), 0, aud_xt.size() * sizeof(float));
        ggml_backend_tensor_set(yv, vid_vf.data(), 0, vid_vf.size() * sizeof(float));
        ggml_backend_tensor_set(ya, aud_vf.data(), 0, aud_vf.size() * sizeof(float));
        if (cv) ggml_backend_tensor_set(cv, s.cond_v.data(), 0, s.cond_v.size() * sizeof(float));
        if (ca) ggml_backend_tensor_set(ca, s.cond_a.data(), 0, s.cond_a.size() * sizeof(float));
        float one = 1.0f;
        if (ggml_tensor * lg = ggml_graph_get_grad(gb, loss)) {
            ggml_backend_tensor_set(lg, &one, 0, sizeof(float));
        }
        if (ggml_backend_sched_graph_compute(sched, gb) != GGML_STATUS_SUCCESS) {
            ggml_backend_sched_free(sched); ggml_free(ctx); ggml_free(aux); ggml_backend_free(cpu);
            throw std::runtime_error("ltx2-train: LoRA backward compute failed");
        }

        float loss_v = 0.0f, lv_v = 0.0f, la_v = 0.0f;
        ggml_backend_tensor_get(loss, &loss_v, 0, sizeof(float));
        ggml_backend_tensor_get(lv,   &lv_v,   0, sizeof(float));
        ggml_backend_tensor_get(la,   &la_v,   0, sizeof(float));

        double gnorm2 = 0.0;
        std::vector<std::vector<float>> grads(st->params.size());
        for (size_t pi = 0; pi < st->params.size(); ++pi) {
            ggml_tensor * g = ggml_graph_get_grad(gb, st->params[pi]);
            if (!g) { grads[pi].assign((size_t) ggml_nelements(st->params[pi]), 0.0f); continue; }
            grads[pi].resize((size_t) ggml_nelements(g));
            ggml_backend_tensor_get(g, grads[pi].data(), 0, grads[pi].size() * sizeof(float));
            for (float v : grads[pi]) gnorm2 += (double) v * (double) v;
        }
        const float gnorm = (float) std::sqrt(gnorm2);
        const float gscale = (opt.clip > 0.0f && gnorm > opt.clip) ? (opt.clip / std::max(gnorm, 1e-6f)) : 1.0f;

        const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        const float bc1 = 1.0f - std::pow(b1, (float) step);
        const float bc2 = 1.0f - std::pow(b2, (float) step);
        for (size_t pi = 0; pi < st->params.size(); ++pi) {
            ggml_tensor * p = st->params[pi];
            std::vector<float> w = ltx2_read_tensor_f32(p);
            auto & mv = opt_m[pi];
            auto & vv = opt_v[pi];
            const auto & gv = grads[pi];
            std::vector<float> u(w.size());
            size_t n_aligned = 0;
            for (size_t j = 0; j < w.size(); ++j) {
                const float gj = gv[j] * gscale;
                mv[j] = b1 * mv[j] + (1.0f - b1) * gj;
                vv[j] = b2 * vv[j] + (1.0f - b2) * gj * gj;
                const float uj = (mv[j] / bc1) / (std::sqrt(vv[j] / bc2) + eps);
                u[j] = uj;
                if (opt.cautious && uj * gj > 0.0f) n_aligned++;
            }
            const float c_scale = opt.cautious
                ? (1.0f / std::max((float) n_aligned / std::max<float>((float) w.size(), 1.0f), 1e-8f))
                : 1.0f;
            for (size_t j = 0; j < w.size(); ++j) {
                const float gj = gv[j] * gscale;
                const float step_j = (!opt.cautious || u[j] * gj > 0.0f) ? (u[j] * c_scale) : 0.0f;
                w[j] -= lrs.lr * step_j;
            }
            if (p->type == GGML_TYPE_F32) {
                ggml_backend_tensor_set(p, w.data(), 0, w.size() * sizeof(float));
            } else if (p->type == GGML_TYPE_BF16) {
                std::vector<ggml_bf16_t> bf(w.size());
                uint64_t h0 = (opt.seed ^ ((uint64_t) pi * 0x9e3779b97f4a7c15ULL)) ^ ((uint64_t) step * 0xbf58476d1ce4e5b9ULL);
                for (size_t j = 0; j < w.size(); ++j) {
                    uint64_t z = h0 + (uint64_t) j * 0x94d049bb133111ebULL;
                    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                    uint32_t rnd = (uint32_t) ((z ^ (z >> 31)) & 0xffffu);
                    uint32_t bits; memcpy(&bits, &w[j], 4);
                    if ((bits & 0x7f800000u) != 0x7f800000u) bits += rnd;
                    bf[j].bits = (uint16_t) (bits >> 16);
                }
                ggml_backend_tensor_set(p, bf.data(), 0, bf.size() * sizeof(ggml_bf16_t));
            }
        }

        rows.push_back({ step, loss_v, lv_v, la_v, gnorm, lrs.lr });
        if (!opt.quiet) {
            fprintf(stderr, "ltx2-lora step %d/%d loss %.5g (v=%.5g a=%.5g) gnorm %.4g lr %.3g\n",
                    step, opt.steps, loss_v, lv_v, la_v, gnorm, lrs.lr);
        }

        ggml_backend_sched_free(sched);
        ggml_free(ctx);
        ggml_free(aux);
    }

    if (!opt.export_out.empty()) {
        ltx2_export_lora_gguf(*st, opt.export_out);
    }
    if (out_state) {
        *out_state = std::move(st);
    }
    ggml_backend_free(cpu);
    return rows;
}

// -------------------------------------------------------------------------------------------------
// 4. Native C++ LittleBit QAT Training (`ltx2_train_qat` + `ltx2_export_littlebit_gguf`)
// -------------------------------------------------------------------------------------------------

struct ltx2_qat_linear_hook {
    std::vector<llama_lb_path> paths;
    llama_lb_ste_cfg *         ste = nullptr;
    struct ggml_tensor *            dense_w = nullptr;
    const float *                   relax_alpha = nullptr;
    uint32_t                        salt = 0;
};

static inline struct ggml_tensor * ltx2_qat_custom_linear_cb(
        struct ggml_context * ctx, struct ggml_tensor * x, void * user_data) {
    auto * hk = (ltx2_qat_linear_hook *) user_data;
    const int64_t seq   = x->ne[1];
    const int64_t batch = (ggml_n_dims(x) >= 3) ? x->ne[2] : 1;
    ggml_tensor * x2 = x;
    if (batch > 1) {
        x2 = ggml_reshape_2d(ctx, ggml_cont(ctx, x), x->ne[0], seq * batch);
    }
    ggml_tensor * y = llama_lb_linear_train_ex(ctx, hk->paths, x2, *hk->ste, hk->salt);
    if (hk->dense_w && hk->relax_alpha && *hk->relax_alpha > 0.0f) {
        const float a = *hk->relax_alpha;
        ggml_tensor * yd = ggml_mul_mat(ctx, hk->dense_w, x2);
        y = ggml_add(ctx, ggml_scale(ctx, y, 1.0f - a), ggml_scale(ctx, yd, a));
    }
    if (batch > 1) {
        y = ggml_reshape_3d(ctx, y, y->ne[0], seq, batch);
    }
    return y;
}

struct ltx2_qat_student {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_type latent_type = GGML_TYPE_F32;
    bool scales_only = false;
    bool any_residual = false;
    float bpw = 1.0f;

    struct entry {
        std::string name;
        int64_t d_in = 0, d_out = 0;
        std::vector<llama_lb_path> paths;
    };
    std::vector<entry> linears;
    std::unordered_map<std::string, size_t> by_name;
    std::vector<ggml_tensor *> params;       // trainable tensors (scales + continuous latents)
    std::vector<ggml_tensor *> matrix_params;// U/V latents (empty in scales_only mode)
    std::vector<ggml_tensor *> frozen_signs; // packed I8 signs (populated in scales_only mode)

    ~ltx2_qat_student() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
    }
};

static inline std::unique_ptr<ltx2_qat_student> ltx2_load_qat_student(
        const std::string & latents_path,
        struct ltx2_ctx * base_model,
        ggml_backend_t be,
        ggml_type latent_type = GGML_TYPE_F32,
        bool scales_only = false) {
    ggml_context * hctx = nullptr;
    gguf_context * g = gguf_init_from_file(latents_path.c_str(), { false, &hctx });
    if (!g || !hctx) throw std::runtime_error("ltx2-train: cannot open latents/ckpt " + latents_path);

    int n_blocks = 0;
    const struct ltx2_block_weights * raw_blks = ltx2_blocks_of(base_model, &n_blocks);
    std::vector<struct ltx2_block_weights> blocks(raw_blks, raw_blks + n_blocks);
    const auto refs = ltx2_enumerate_block_linears(blocks, LTX2_TGT_ALL);

    auto st = std::make_unique<ltx2_qat_student>();
    st->latent_type = scales_only ? GGML_TYPE_I8 : latent_type;
    st->scales_only = scales_only;
    if (int64_t kb = gguf_find_key(g, "lbqat.bpw"); kb >= 0) st->bpw = gguf_get_val_f32(g, kb);

    const size_t n_meta = (refs.size() * 10 + 64) * ggml_tensor_overhead() + 4096;
    st->ctx = ggml_init({ n_meta, nullptr, true });

    static const char * tags[2]  = { "lb", "lb_res" };
    static const char * whats[5] = { "u", "v", "h", "g", "l" };
    std::vector<std::pair<ggml_tensor *, std::vector<uint8_t>>> uploads;

    for (const auto & ref : refs) {
        ltx2_qat_student::entry ent;
        ent.name = ref.name;
        ent.d_in = ref.d_in;
        ent.d_out = ref.d_out;
        for (int p = 0; p < 2; ++p) {
            ggml_tensor * src[5] = {};
            int present = 0;
            for (int w = 0; w < 5; ++w) {
                const std::string tn = ref.name + "." + tags[p] + "." + whats[w];
                src[w] = ggml_get_tensor(hctx, tn.c_str());
                present += (src[w] != nullptr);
            }
            if (present == 0) continue;
            if (present != 5) {
                gguf_free(g); ggml_free(hctx);
                throw std::runtime_error("ltx2-train: incomplete LittleBit path for " + ref.name);
            }
            const int64_t r  = src[4]->ne[0];
            const int64_t rb = (r + 7) / 8;
            const bool src_packed = (src[0]->type == GGML_TYPE_I8 && src[1]->type == GGML_TYPE_I8);
            if (src_packed && !st->scales_only) {
                st->scales_only = true;
                st->latent_type = GGML_TYPE_I8;
            }
            const bool use_packed = st->scales_only;
            llama_lb_path lp = {};
            ggml_tensor ** slot[5] = { &lp.u, &lp.v, &lp.h, &lp.g, &lp.l };
            const int64_t dims[5] = { ref.d_out, ref.d_in, ref.d_out, ref.d_in, r };
            for (int w = 0; w < 5; ++w) {
                if (w >= 2) {
                    ggml_tensor * t = ggml_new_tensor_1d(st->ctx, GGML_TYPE_F32, dims[w]);
                    ggml_set_name(t, src[w]->name);
                    ggml_set_param(t);
                    *slot[w] = t;
                    st->params.push_back(t);
                    const auto vf = ltx2_read_tensor_f32(src[w]);
                    std::vector<uint8_t> raw(vf.size() * sizeof(float));
                    memcpy(raw.data(), vf.data(), raw.size());
                    uploads.emplace_back(t, std::move(raw));
                } else if (use_packed) {
                    ggml_tensor * t = ggml_new_tensor_2d(st->ctx, GGML_TYPE_I8, rb, dims[w]);
                    ggml_set_name(t, src[w]->name);
                    *slot[w] = t;
                    st->frozen_signs.push_back(t);
                    std::vector<uint8_t> raw;
                    if (src_packed) {
                        raw.assign((const uint8_t *) src[w]->data, (const uint8_t *) src[w]->data + ggml_nbytes(t));
                    } else {
                        const auto vf = ltx2_read_tensor_f32(src[w]);
                        raw = lbq_pack_signs_f32(vf.data(), r, dims[w]);
                    }
                    uploads.emplace_back(t, std::move(raw));
                } else {
                    ggml_tensor * t = ggml_new_tensor_2d(st->ctx, st->latent_type, r, dims[w]);
                    ggml_set_name(t, src[w]->name);
                    ggml_set_param(t);
                    *slot[w] = t;
                    st->params.push_back(t);
                    st->matrix_params.push_back(t);
                    std::vector<uint8_t> raw(ggml_nbytes(t));
                    if (src[w]->type == st->latent_type) {
                        memcpy(raw.data(), src[w]->data, raw.size());
                    } else if (st->latent_type == GGML_TYPE_BF16) {
                        const auto vf = ltx2_read_tensor_f32(src[w]);
                        ggml_fp32_to_bf16_row(vf.data(), (ggml_bf16_t *) raw.data(), (int64_t) vf.size());
                    } else {
                        const auto vf = ltx2_read_tensor_f32(src[w]);
                        memcpy(raw.data(), vf.data(), raw.size());
                    }
                    uploads.emplace_back(t, std::move(raw));
                }
            }
            ent.paths.push_back(lp);
            if (p == 1) st->any_residual = true;
        }
        if (!ent.paths.empty()) {
            st->by_name[ent.name] = st->linears.size();
            st->linears.push_back(std::move(ent));
        }
    }

    st->buf = ggml_backend_alloc_ctx_tensors(st->ctx, be);
    if (!st->buf) {
        gguf_free(g); ggml_free(hctx);
        throw std::runtime_error("ltx2-train: failed to allocate QAT student tensors on backend");
    }
    for (const auto & up : uploads) {
        ggml_backend_tensor_set(up.first, up.second.data(), 0, up.second.size());
    }
    gguf_free(g);
    ggml_free(hctx);
    return st;
}

static inline void ltx2_save_qat_ckpt(
        const ltx2_qat_student & st, int step, const std::string & path,
        const std::vector<std::pair<std::string, std::vector<float>>> & opt_state = {}) {
    size_t mem = (st.params.size() + st.frozen_signs.size() + opt_state.size() + 32) * (ggml_tensor_overhead() + 64);
    for (auto * t : st.params)       mem += ggml_nbytes(t) + 256;
    for (auto * t : st.frozen_signs) mem += ggml_nbytes(t) + 256;
    for (const auto & kv : opt_state) mem += kv.second.size() * sizeof(float) + 256;

    ggml_context * hctx = ggml_init({ mem, nullptr, false });
    gguf_context * g    = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "ltx2-lbqat-ckpt");
    gguf_set_val_f32(g, "lbqat.bpw", st.bpw);
    gguf_set_val_i32(g, "lbqat.step", step);
    gguf_set_val_bool(g, "lbqat.scales_only", st.scales_only);

    auto copy_out = [&](const ggml_tensor * t) {
        ggml_tensor * h = ggml_new_tensor(hctx, t->type, ggml_n_dims(t), t->ne);
        ggml_set_name(h, t->name);
        ggml_backend_tensor_get(t, h->data, 0, ggml_nbytes(t));
        gguf_add_tensor(g, h);
    };
    for (auto * t : st.params)       copy_out(t);
    for (auto * t : st.frozen_signs) copy_out(t);
    for (const auto & kv : opt_state) {
        ggml_tensor * h = ggml_new_tensor_1d(hctx, GGML_TYPE_F32, (int64_t) kv.second.size());
        ggml_set_name(h, kv.first.c_str());
        memcpy(h->data, kv.second.data(), kv.second.size() * sizeof(float));
        gguf_add_tensor(g, h);
    }
    const bool ok = gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    ggml_free(hctx);
    if (!ok) throw std::runtime_error("ltx2-train: failed to write QAT checkpoint " + path);
}

static inline void ltx2_export_littlebit_gguf(
        const std::string & base_dit_path,
        const ltx2_qat_student & st,
        const std::string & out_path,
        int act_bits = 16) {
    ggml_context * bctx = nullptr;
    gguf_context * bg = gguf_init_from_file(base_dit_path.c_str(), { false, &bctx });
    if (!bg || !bctx) throw std::runtime_error("ltx2-train: cannot open base DiT GGUF " + base_dit_path);

    size_t mem = (size_t) (gguf_get_n_tensors(bg) + st.linears.size() * 10 + 64) * (ggml_tensor_overhead() + 64);
    for (int64_t i = 0; i < gguf_get_n_tensors(bg); ++i) {
        const char * nm = gguf_get_tensor_name(bg, i);
        if (st.by_name.count(nm)) continue;
        mem += ggml_nbytes(ggml_get_tensor(bctx, nm)) + 256;
    }
    for (const auto & ent : st.linears) {
        for (const auto & p : ent.paths) {
            const int64_t r  = p.l->ne[0];
            const int64_t rb = (r + 7) / 8;
            mem += (size_t) (rb * (ent.d_out + ent.d_in)) + (size_t) (ent.d_out + ent.d_in + r) * 2 + 1024;
        }
    }

    ggml_context * hctx = ggml_init({ mem, nullptr, false });
    gguf_context * og   = gguf_init_empty();
    ltx2_copy_gguf_kv(bg, og, { "littlebit.format_version", "littlebit.format_minor", "littlebit.bpw", "littlebit.act_bits" });
    gguf_set_val_u32(og, "littlebit.format_version", 1);
    gguf_set_val_f32(og, "littlebit.bpw", st.bpw);
    if (act_bits < 16) {
        gguf_set_val_u32(og, "littlebit.format_minor", 1);
        gguf_set_val_u32(og, "littlebit.act_bits", (uint32_t) act_bits);
    }

    static const char * tags[2] = { "lb", "lb_res" };
    for (int64_t i = 0; i < gguf_get_n_tensors(bg); ++i) {
        const char * nm = gguf_get_tensor_name(bg, i);
        auto it = st.by_name.find(nm);
        if (it == st.by_name.end()) {
            ggml_tensor * src = ggml_get_tensor(bctx, nm);
            ggml_tensor * dst = ggml_new_tensor(hctx, src->type, ggml_n_dims(src), src->ne);
            ggml_set_name(dst, nm);
            memcpy(dst->data, src->data, ggml_nbytes(src));
            gguf_add_tensor(og, dst);
            continue;
        }
        const auto & ent = st.linears[it->second];
        for (size_t pi = 0; pi < ent.paths.size(); ++pi) {
            const auto & p = ent.paths[pi];
            const int64_t r  = p.l->ne[0];
            const int64_t rb = (r + 7) / 8;
            const std::string pre = ent.name + "." + tags[pi];
            auto add_sign = [&](const std::string & tname, ggml_tensor * src, int64_t rows) {
                ggml_tensor * dst = ggml_new_tensor_2d(hctx, GGML_TYPE_I8, rb, rows);
                ggml_set_name(dst, tname.c_str());
                if (src->type == GGML_TYPE_I8) {
                    ggml_backend_tensor_get(src, dst->data, 0, ggml_nbytes(dst));
                } else {
                    const auto vf = ltx2_read_tensor_f32(src);
                    const auto pk = lbq_pack_signs_f32(vf.data(), r, rows);
                    memcpy(dst->data, pk.data(), pk.size());
                }
                gguf_add_tensor(og, dst);
            };
            auto add_f16 = [&](const std::string & tname, ggml_tensor * src) {
                const auto vf = ltx2_read_tensor_f32(src);
                ggml_tensor * dst = ggml_new_tensor_1d(hctx, GGML_TYPE_F16, (int64_t) vf.size());
                ggml_set_name(dst, tname.c_str());
                ggml_fp32_to_fp16_row(vf.data(), (ggml_fp16_t *) dst->data, (int64_t) vf.size());
                gguf_add_tensor(og, dst);
            };
            add_sign(pre + ".u_sign", p.u, ent.d_out);
            add_sign(pre + ".v_sign", p.v, ent.d_in);
            add_f16(pre + ".h", p.h);
            add_f16(pre + ".g", p.g);
            add_f16(pre + ".l", p.l);
        }
    }

    const bool ok = gguf_write_to_file(og, out_path.c_str(), false);
    gguf_free(og);
    ggml_free(hctx);
    gguf_free(bg);
    ggml_free(bctx);
    if (!ok) throw std::runtime_error("ltx2-train: failed to export LittleBit DiT GGUF " + out_path);
}

struct ltx2_qat_train_opts {
    std::string optimizer     = "adamw";
    ggml_type   latent_type   = GGML_TYPE_F32;
    bool        scales_only   = false;
    bool        cautious      = false;
    int         q8_block      = 128;
    int         steps         = 10;
    int         stop_at       = 0;
    float       lr            = 1e-3f;
    float       matrix_lr     = 1e-3f;
    float       warmup        = 0.05f;
    float       clip          = 1.0f;
    float       audio_weight  = 1.0f;
    float       hidden_lam    = 0.0f;
    float       flow_weight   = 0.0f;
    bool        gsq_anneal    = false;
    float       gsq_k_start   = 8.0f;
    float       gsq_k_end     = 48.0f;
    float       gsq_noise_start  = 0.0f;
    float       gsq_noise_cutoff = 0.8f;
    float       relax_start   = 0.0f;
    float       relax_cutoff  = 0.5f;
    float       trust_radius  = 0.0f;
    bool        act_mxfp4     = false;
    int         mxfp4_block   = 16;
    uint64_t    seed          = 42;
    std::string teacher_cache;
    std::string out_dir;
    std::string resume;
    std::string export_out;
    int         export_act_bits = 16;
    bool        quiet         = false;
};

static inline std::vector<ltx2_step_row> ltx2_train_qat(
        struct ltx2_ctx * base_model,
        const std::string & base_dit_path,
        ltx2_qat_student & st,
        const std::vector<ltx2_train_sample> & samples,
        const ltx2_qat_train_opts & opt,
        ggml_backend_t be) {
    if (!base_model || samples.empty() || opt.steps <= 0) {
        throw std::runtime_error("ltx2-train: invalid QAT training arguments");
    }
    ltx2_dit_gpu_guard guard(base_model, be);

    std::vector<ltx2_teacher_cache_entry> tcache;
    const bool use_cache = !opt.teacher_cache.empty();
    if (use_cache) {
        tcache = ltx2_load_teacher_cache(opt.teacher_cache);
    }

    int n_blocks = 0;
    const struct ltx2_block_weights * raw_blks = ltx2_blocks_of(base_model, &n_blocks);
    std::vector<struct ltx2_block_weights> s_blocks(raw_blks, raw_blks + n_blocks);
    auto refs = ltx2_enumerate_block_linears(s_blocks, LTX2_TGT_ALL);

    ltx2_validate_optimizer(opt.optimizer);
    llama_lb_ste_cfg ste = {};
    ste.k            = 100.0f;
    ste.trust_radius = opt.trust_radius;
    ste.act_mxfp4    = opt.act_mxfp4;
    ste.mxfp4_block  = opt.mxfp4_block;
    float cur_relax_alpha = 0.0f;

    std::vector<ltx2_qat_linear_hook> hooks(refs.size());
    for (size_t i = 0; i < refs.size(); ++i) {
        auto it = st.by_name.find(refs[i].name);
        if (it == st.by_name.end()) continue;
        hooks[i].paths       = st.linears[it->second].paths;
        hooks[i].ste         = &ste;
        hooks[i].dense_w     = refs[i].dense;
        hooks[i].relax_alpha = &cur_relax_alpha;
        hooks[i].salt        = (uint32_t) (i * 2654435761u + 1u);
        refs[i].lb_slot->custom_fn   = ltx2_qat_custom_linear_cb;
        refs[i].lb_slot->custom_data = &hooks[i];
    }

    // Persistent AdamW / Cautious optimizer state per trainable parameter (supports bit-exact resume)
    std::vector<std::vector<float>> opt_m(st.params.size()), opt_v(st.params.size());
    std::vector<bool> is_matrix(st.params.size(), false);
    for (size_t pi = 0; pi < st.params.size(); ++pi) {
        opt_m[pi].assign((size_t) ggml_nelements(st.params[pi]), 0.0f);
        opt_v[pi].assign((size_t) ggml_nelements(st.params[pi]), 0.0f);
        is_matrix[pi] = (ggml_n_dims(st.params[pi]) >= 2);
    }

    int start_step = 1;
    if (!opt.resume.empty()) {
        ggml_context * rctx = nullptr;
        gguf_context * rg = gguf_init_from_file(opt.resume.c_str(), { false, &rctx });
        if (!rg || !rctx) throw std::runtime_error("ltx2-train: cannot open resume checkpoint " + opt.resume);
        if (int64_t ks = gguf_find_key(rg, "lbqat.step"); ks >= 0) {
            start_step = (int) gguf_get_val_i32(rg, ks) + 1;
        }
        for (size_t pi = 0; pi < st.params.size(); ++pi) {
            const std::string nm(st.params[pi]->name);
            if (ggml_tensor * tm = ggml_get_tensor(rctx, ("opt.m." + nm).c_str())) {
                opt_m[pi] = ltx2_read_tensor_f32(tm);
            }
            if (ggml_tensor * tv = ggml_get_tensor(rctx, ("opt.v." + nm).c_str())) {
                opt_v[pi] = ltx2_read_tensor_f32(tv);
            }
        }
        gguf_free(rg);
        ggml_free(rctx);
    }

    const int end_step = (opt.stop_at > 0 && opt.stop_at < opt.steps) ? opt.stop_at : opt.steps;
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    std::vector<ggml_backend_t> bks = { be };
    if (!ggml_backend_is_cpu(be)) bks.push_back(cpu);

    std::vector<ltx2_step_row> rows;
    for (int step = start_step; step <= end_step; ++step) {
        const float prog = (opt.steps > 1) ? (float) (step - 1) / (float) (opt.steps - 1) : 1.0f;
        ste.k = opt.gsq_anneal
            ? opt.gsq_k_start * std::pow(opt.gsq_k_end / std::max(opt.gsq_k_start, 1e-4f), prog)
            : 100.0f;
        ste.noise_scale = (opt.gsq_noise_start > 0.0f && prog < opt.gsq_noise_cutoff)
            ? opt.gsq_noise_start * 0.5f * (1.0f + std::cos(3.14159265358979323846f * prog / std::max(opt.gsq_noise_cutoff, 1e-4f)))
            : 0.0f;
        ste.seed = (uint32_t) (opt.seed + (uint64_t) step * 1009ULL);
        cur_relax_alpha = (opt.relax_start > 0.0f && prog < opt.relax_cutoff)
            ? opt.relax_start * 0.5f * (1.0f + std::cos(3.14159265358979323846f * prog / std::max(opt.relax_cutoff, 1e-4f)))
            : 0.0f;

        // Deterministic per-step RNG so resume is bit-identical to uninterrupted run
        std::mt19937_64 step_rng(opt.seed ^ ((uint64_t) step * 0x9e3779b97f4a7c15ULL));
        int si = 0;
        float t = 0.5f;
        std::vector<float> vid_xt, aud_xt, vid_vt, aud_vt, vid_vf, aud_vf;
        if (use_cache) {
            const auto & ce = tcache[(size_t) ((step - 1) % (int) tcache.size())];
            si     = ce.sample_idx;
            t      = ce.timestep;
            vid_xt = ce.vid_xt;
            aud_xt = ce.aud_xt;
            vid_vt = ce.vid_v_target;
            aud_vt = ce.aud_v_target;
            if (opt.flow_weight > 0.0f) {
                const auto & s = samples[(size_t) si];
                vid_vf.resize(vid_xt.size());
                aud_vf.resize(aud_xt.size());
                const float inv_t = 1.0f / std::max(t, 1e-4f);
                for (size_t i = 0; i < vid_xt.size(); ++i) vid_vf[i] = (vid_xt[i] - s.vid_x0[i]) * inv_t;
                for (size_t i = 0; i < aud_xt.size(); ++i) aud_vf[i] = (aud_xt[i] - s.aud_x0[i]) * inv_t;
            }
        } else {
            si = (step - 1) % (int) samples.size();
            t  = ltx2_sample_logit_normal_t(step_rng);
            ltx2_make_noisy_sample(samples[(size_t) si], t, step_rng, vid_xt, vid_vf, aud_xt, aud_vf);
        }
        const auto & s = samples[(size_t) si];

        const float lr_scale  = llama_lb_lr_at(step - 1, opt.steps, opt.lr, opt.warmup);
        const float lr_matrix = llama_lb_lr_at(step - 1, opt.steps, opt.matrix_lr, opt.warmup);

        const size_t aux_mem = 32ull * 1024 * 1024;
        const size_t n_nodes = 196608;
        const size_t g_mem   = n_nodes * (ggml_tensor_overhead() + 128) + 2 * ggml_graph_overhead_custom(n_nodes, true);
        ggml_context * aux = ggml_init({ aux_mem, nullptr, false });
        ggml_context * ctx = ggml_init({ g_mem,   nullptr, true  });

        ggml_tensor * tv = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.in_ch, s.width, s.height, s.frames);
        ggml_tensor * ta = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.in_ch, s.seq_a);
        ggml_tensor * cv = s.seq_tv > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.dim_v, s.seq_tv) : nullptr;
        ggml_tensor * ca = s.seq_ta > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.dim_a, s.seq_ta) : nullptr;
        ggml_set_input(tv); ggml_set_input(ta);
        if (cv) ggml_set_input(cv);
        if (ca) ggml_set_input(ca);

        std::vector<ggml_tensor *> s_vtaps((size_t) n_blocks, nullptr), s_ataps((size_t) n_blocks, nullptr);
        ggml_tensor * spv = nullptr, * spa = nullptr;
        if (!ltx2_build_dit_step_graph(base_model, ctx, aux, tv, ta, cv, ca, t, s.n_cond_frames,
                                       s_blocks.data(), false, &spv, &spa,
                                       (!use_cache && opt.hidden_lam > 0.0f) ? s_vtaps.data() : nullptr,
                                       (!use_cache && opt.hidden_lam > 0.0f) ? s_ataps.data() : nullptr)) {
            ggml_free(ctx); ggml_free(aux); ggml_backend_free(cpu);
            throw std::runtime_error("ltx2-train: QAT student graph failed");
        }

        ggml_tensor * tpv = nullptr, * tpa = nullptr;
        std::vector<ggml_tensor *> t_vtaps((size_t) n_blocks, nullptr), t_ataps((size_t) n_blocks, nullptr);
        if (use_cache) {
            tpv = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.in_ch, s.width, s.height, s.frames);
            tpa = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.in_ch, s.seq_a);
            ggml_set_input(tpv); ggml_set_input(tpa);
        } else {
            if (!ltx2_build_dit_step_graph(base_model, ctx, aux, tv, ta, cv, ca, t, s.n_cond_frames,
                                           nullptr, false, &tpv, &tpa,
                                           opt.hidden_lam > 0.0f ? t_vtaps.data() : nullptr,
                                           opt.hidden_lam > 0.0f ? t_ataps.data() : nullptr)) {
                ggml_free(ctx); ggml_free(aux); ggml_backend_free(cpu);
                throw std::runtime_error("ltx2-train: QAT live teacher graph failed");
            }
        }

        ggml_tensor * lv   = ltx2_masked_video_mse(ctx, spv, tpv, s.n_cond_frames);
        ggml_tensor * la   = ltx2_mse_loss(ctx, spa, tpa);
        ggml_tensor * loss = opt.audio_weight > 0.0f
            ? ggml_add(ctx, lv, ggml_scale(ctx, la, opt.audio_weight))
            : lv;

        if (!use_cache && opt.hidden_lam > 0.0f) {
            ggml_tensor * hsum = nullptr;
            for (int bi = 0; bi < n_blocks; ++bi) {
                ggml_tensor * hv = ltx2_mse_loss(ctx, s_vtaps[(size_t) bi], t_vtaps[(size_t) bi]);
                ggml_tensor * ha = ltx2_mse_loss(ctx, s_ataps[(size_t) bi], t_ataps[(size_t) bi]);
                ggml_tensor * hb = ggml_add(ctx, hv, ha);
                hsum = hsum ? ggml_add(ctx, hsum, hb) : hb;
            }
            if (hsum) {
                loss = ggml_add(ctx, loss, ggml_scale(ctx, hsum, opt.hidden_lam / (float) (2 * n_blocks)));
            }
        }

        ggml_tensor * fvy = nullptr, * fay = nullptr;
        if (opt.flow_weight > 0.0f && !vid_vf.empty()) {
            fvy = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.in_ch, s.width, s.height, s.frames);
            fay = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.in_ch, s.seq_a);
            ggml_set_input(fvy); ggml_set_input(fay);
            ggml_tensor * fl = ggml_add(ctx, ltx2_masked_video_mse(ctx, spv, fvy, s.n_cond_frames),
                                        ggml_scale(ctx, ltx2_mse_loss(ctx, spa, fay), opt.audio_weight));
            loss = ggml_add(ctx, loss, ggml_scale(ctx, fl, opt.flow_weight));
        }

        ggml_set_loss(loss);
        ggml_set_output(loss); ggml_set_output(lv); ggml_set_output(la);

        ltx2_aux_upload aux_up;
        aux_up.upload(aux, be);

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, n_nodes, true);
        ggml_build_forward_expand(gf, loss);
        ggml_cgraph * gb = ggml_graph_dup(ctx, gf, false);
        ggml_build_backward_expand(ctx, gb, nullptr, GGML_TYPE_F32, nullptr);
        for (ggml_tensor * p : st.params) {
            if (ggml_tensor * g = ggml_graph_get_grad(gb, p)) {
                ggml_set_output(g);
            }
        }

        ggml_backend_sched_t sched = ggml_backend_sched_new(bks.data(), nullptr, (int) bks.size(), n_nodes, false, true);
        ggml_backend_sched_set_tensor_backend(sched, tv, be);
        ggml_backend_sched_set_tensor_backend(sched, ta, be);
        if (cv)  ggml_backend_sched_set_tensor_backend(sched, cv, be);
        if (ca)  ggml_backend_sched_set_tensor_backend(sched, ca, be);
        if (use_cache) {
            ggml_backend_sched_set_tensor_backend(sched, tpv, be);
            ggml_backend_sched_set_tensor_backend(sched, tpa, be);
        }
        if (fvy) ggml_backend_sched_set_tensor_backend(sched, fvy, be);
        if (fay) ggml_backend_sched_set_tensor_backend(sched, fay, be);
        if (!ggml_backend_sched_alloc_graph(sched, gb)) {
            ggml_backend_sched_free(sched); ggml_free(ctx); ggml_free(aux); ggml_backend_free(cpu);
            throw std::runtime_error("ltx2-train: QAT graph alloc failed");
        }
        ggml_graph_reset(gb);
        ggml_backend_tensor_set(tv, vid_xt.data(), 0, vid_xt.size() * sizeof(float));
        ggml_backend_tensor_set(ta, aud_xt.data(), 0, aud_xt.size() * sizeof(float));
        if (cv) ggml_backend_tensor_set(cv, s.cond_v.data(), 0, s.cond_v.size() * sizeof(float));
        if (ca) ggml_backend_tensor_set(ca, s.cond_a.data(), 0, s.cond_a.size() * sizeof(float));
        if (use_cache) {
            ggml_backend_tensor_set(tpv, vid_vt.data(), 0, vid_vt.size() * sizeof(float));
            ggml_backend_tensor_set(tpa, aud_vt.data(), 0, aud_vt.size() * sizeof(float));
        }
        if (fvy) ggml_backend_tensor_set(fvy, vid_vf.data(), 0, vid_vf.size() * sizeof(float));
        if (fay) ggml_backend_tensor_set(fay, aud_vf.data(), 0, aud_vf.size() * sizeof(float));
        float one = 1.0f;
        if (ggml_tensor * lg = ggml_graph_get_grad(gb, loss)) {
            ggml_backend_tensor_set(lg, &one, 0, sizeof(float));
        }
        if (ggml_backend_sched_graph_compute(sched, gb) != GGML_STATUS_SUCCESS) {
            ggml_backend_sched_free(sched); ggml_free(ctx); ggml_free(aux); ggml_backend_free(cpu);
            throw std::runtime_error("ltx2-train: QAT backward compute failed");
        }

        float loss_v = 0.0f, lv_v = 0.0f, la_v = 0.0f;
        ggml_backend_tensor_get(loss, &loss_v, 0, sizeof(float));
        ggml_backend_tensor_get(lv,   &lv_v,   0, sizeof(float));
        ggml_backend_tensor_get(la,   &la_v,   0, sizeof(float));

        double gnorm2 = 0.0;
        std::vector<std::vector<float>> grads(st.params.size());
        for (size_t pi = 0; pi < st.params.size(); ++pi) {
            ggml_tensor * g = ggml_graph_get_grad(gb, st.params[pi]);
            if (!g) { grads[pi].assign((size_t) ggml_nelements(st.params[pi]), 0.0f); continue; }
            grads[pi].resize((size_t) ggml_nelements(g));
            ggml_backend_tensor_get(g, grads[pi].data(), 0, grads[pi].size() * sizeof(float));
            for (float v : grads[pi]) gnorm2 += (double) v * (double) v;
        }
        const float gnorm = (float) std::sqrt(gnorm2);
        const float gscale = (opt.clip > 0.0f && gnorm > opt.clip) ? (opt.clip / std::max(gnorm, 1e-6f)) : 1.0f;

        const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        const float bc1 = 1.0f - std::pow(b1, (float) step);
        const float bc2 = 1.0f - std::pow(b2, (float) step);
        const bool is_lion = (opt.optimizer == "lion" || opt.optimizer == "lion8bit" || opt.optimizer == "lion4bit");

        for (size_t pi = 0; pi < st.params.size(); ++pi) {
            ggml_tensor * p = st.params[pi];
            std::vector<float> w = ltx2_read_tensor_f32(p);
            auto & mv = opt_m[pi];
            auto & vv = opt_v[pi];
            const auto & gv = grads[pi];
            const float plr = is_matrix[pi] ? lr_matrix : lr_scale;
            std::vector<float> u(w.size());
            size_t n_aligned = 0;
            for (size_t j = 0; j < w.size(); ++j) {
                const float gj = gv[j] * gscale;
                float uj = 0.0f;
                if (is_lion && is_matrix[pi]) {
                    const float c = 0.9f * mv[j] + 0.1f * gj;
                    uj = c > 0.0f ? 1.0f : (c < 0.0f ? -1.0f : 0.0f);
                    mv[j] = 0.99f * mv[j] + 0.01f * gj;
                } else {
                    mv[j] = b1 * mv[j] + (1.0f - b1) * gj;
                    vv[j] = b2 * vv[j] + (1.0f - b2) * gj * gj;
                    uj = (mv[j] / bc1) / (std::sqrt(vv[j] / bc2) + eps);
                }
                u[j] = uj;
                if (opt.cautious && uj * gj > 0.0f) n_aligned++;
            }
            const float c_scale = opt.cautious
                ? (1.0f / std::max((float) n_aligned / std::max<float>((float) w.size(), 1.0f), 1e-8f))
                : 1.0f;
            for (size_t j = 0; j < w.size(); ++j) {
                const float gj = gv[j] * gscale;
                const float step_j = (!opt.cautious || u[j] * gj > 0.0f) ? (u[j] * c_scale) : 0.0f;
                w[j] -= plr * step_j;
            }
            if (p->type == GGML_TYPE_F32) {
                ggml_backend_tensor_set(p, w.data(), 0, w.size() * sizeof(float));
            } else if (p->type == GGML_TYPE_BF16) {
                std::vector<ggml_bf16_t> bf(w.size());
                uint64_t h0 = (opt.seed ^ ((uint64_t) pi * 0x9e3779b97f4a7c15ULL)) ^ ((uint64_t) step * 0xbf58476d1ce4e5b9ULL);
                for (size_t j = 0; j < w.size(); ++j) {
                    uint64_t z = h0 + (uint64_t) j * 0x94d049bb133111ebULL;
                    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                    uint32_t rnd = (uint32_t) ((z ^ (z >> 31)) & 0xffffu);
                    uint32_t bits; memcpy(&bits, &w[j], 4);
                    if ((bits & 0x7f800000u) != 0x7f800000u) bits += rnd;
                    bf[j].bits = (uint16_t) (bits >> 16);
                }
                ggml_backend_tensor_set(p, bf.data(), 0, bf.size() * sizeof(ggml_bf16_t));
            }
        }

        rows.push_back({ step, loss_v, lv_v, la_v, gnorm, lr_matrix });
        if (!opt.quiet) {
            fprintf(stderr, "ltx2-qat step %d/%d loss %.5g (v=%.5g a=%.5g) gnorm %.4g lr %.3g\n",
                    step, opt.steps, loss_v, lv_v, la_v, gnorm, lr_matrix);
        }

        ggml_backend_sched_free(sched);
        ggml_free(ctx);
        ggml_free(aux);
    }

    if (!opt.out_dir.empty()) {
        std::filesystem::create_directories(opt.out_dir);
        std::vector<std::pair<std::string, std::vector<float>>> os;
        os.reserve(st.params.size() * 2);
        for (size_t pi = 0; pi < st.params.size(); ++pi) {
            os.emplace_back(std::string("opt.m.") + st.params[pi]->name, opt_m[pi]);
            os.emplace_back(std::string("opt.v.") + st.params[pi]->name, opt_v[pi]);
        }
        ltx2_save_qat_ckpt(st, end_step, opt.out_dir + "/ckpt.gguf", os);
    }
    if (!opt.export_out.empty()) {
        ltx2_export_littlebit_gguf(base_dit_path, st, opt.export_out, opt.export_act_bits);
    }
    ggml_backend_free(cpu);
    return rows;
}
