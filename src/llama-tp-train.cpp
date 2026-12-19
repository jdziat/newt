#include "llama-tp-train.h"
#include "llama-lr-sched.h"
#include "llama-ckpt.h"
#include "llama-ckpt-dist.h"
#include "llama-ckpt-opt.h"
#include "llama-hash.h"

#include "llama.h"
#include "llama-adapter.h"
#include "llama-context.h"
#include "llama-model.h"
#include "llama-tp-ops.h"
#include "llama-tp.h"

#include "ggml-backend.h"
#include "ggml-opt.h"
#include "gguf.h"

#ifndef _WIN32
#include <unistd.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>

namespace {

// ---------------------------------------------------------------------------------------------------------------------------------
// bytes
// ---------------------------------------------------------------------------------------------------------------------------------
struct wbuf {
    std::vector<uint8_t> b;
    template <typename T> void put(const T & v) { const size_t o = b.size(); b.resize(o + sizeof(T)); memcpy(b.data() + o, &v, sizeof(T)); }
    void put_str(const std::string & s) { put<uint32_t>((uint32_t) s.size()); b.insert(b.end(), s.begin(), s.end()); }
    void put_raw(const void * p, size_t n) { const size_t o = b.size(); b.resize(o + n); if (n) memcpy(b.data() + o, p, n); }
};
struct rbuf {
    const uint8_t * p; size_t n; size_t o = 0; bool bad = false;
    rbuf(const uint8_t * p_, size_t n_) : p(p_), n(n_) {}
    template <typename T> T get() { T v{}; if (o + sizeof(T) > n) { bad = true; return v; } memcpy(&v, p + o, sizeof(T)); o += sizeof(T); return v; }
    std::string get_str() { const uint32_t l = get<uint32_t>(); if (bad || o + l > n) { bad = true; return {}; } std::string s((const char *) p + o, l); o += l; return s; }
    bool get_raw(void * dst, size_t len) { if (o + len > n) { bad = true; return false; } if (len) memcpy(dst, p + o, len); o += len; return true; }
};

constexpr uint32_t JOB_MAGIC_V1 = 0x4A505454u;  // "TTPJ" (pre-resqadam/cautious)
constexpr uint32_t JOB_MAGIC    = 0x4A505455u;  // "TTPU" (v2: appends resqadam_rank + cautious)
constexpr uint32_t INIT_MAGIC   = 0x49505454u;  // "TTPI"
constexpr uint32_t CTL_MAGIC    = 0x43505454u;  // "TTPC"

enum ctl_cmd : uint32_t { CTL_RUN = 1, CTL_CANCEL = 2, CTL_END = 3, CTL_STOP_NONFINITE = 4, CTL_EVAL = 5, CTL_GEN = 6, CTL_GEN_DONE = 7 };

std::string job_encode(const tp_train_job & j) {
    wbuf w;
    w.put<uint32_t>(JOB_MAGIC);
    w.put<int32_t>(j.n_ctx_train); w.put<int32_t>(j.lora_rank); w.put<float>(j.lora_alpha);
    w.put<uint32_t>((uint32_t) j.targets.size());
    for (const auto & t : j.targets) w.put_str(t);
    w.put<int32_t>(j.epochs); w.put<int32_t>(j.stride); w.put<int32_t>(j.optimizer);
    w.put<float>(j.lr0); w.put<float>(j.lr_min); w.put<float>(j.decay_epochs); w.put<float>(j.wd); w.put<float>(j.max_grad_norm); w.put<float>(j.val_split);
    w.put<int32_t>(j.ckpt_every); w.put<int32_t>(j.timeout_ms); w.put<int32_t>(j.restore_timeout_ms);
    w.put<int32_t>(j.eval_windows); w.put<int32_t>(j.eval_every);
    w.put<int32_t>(j.warmup_steps); w.put<int32_t>(j.cosine ? 1 : 0);
    w.put<int32_t>(j.gen_new); w.put<int32_t>(j.gen_only ? 1 : 0);
    w.put_str(j.state_dir);   // every rank writes its own state file there (a directory all ranks share)
    w.put<uint64_t>(j.generation);
    w.put<int32_t>(j.master_weights); w.put<uint32_t>(j.sr_seed); w.put<int32_t>(j.adapter_dtype); w.put<int32_t>(j.q8_block);
    w.put<int32_t>(j.resqadam_rank); w.put<int32_t>(j.cautious ? 1 : 0);
    return std::string((const char *) w.b.data(), w.b.size());
}
bool job_decode(const uint8_t * p, size_t n, tp_train_job * j, std::string * why = nullptr) {
    rbuf r(p, n);
    const uint32_t magic = r.get<uint32_t>();
    if (magic != JOB_MAGIC) {
        if (why) {
            *why = magic == JOB_MAGIC_V1
                ? "TP protocol version mismatch: hub and worker binaries differ (v1 vs v2 job header); run matching llama builds on every rank"
                : "a malformed job blob";
        }
        return false;
    }
    j->n_ctx_train = r.get<int32_t>(); j->lora_rank = r.get<int32_t>(); j->lora_alpha = r.get<float>();
    const uint32_t nt = r.get<uint32_t>();
    if (r.bad || nt > 4096) return false;
    j->targets.clear();
    for (uint32_t i = 0; i < nt; ++i) j->targets.push_back(r.get_str());
    j->epochs = r.get<int32_t>(); j->stride = r.get<int32_t>(); j->optimizer = r.get<int32_t>();
    j->lr0 = r.get<float>(); j->lr_min = r.get<float>(); j->decay_epochs = r.get<float>(); j->wd = r.get<float>(); j->max_grad_norm = r.get<float>(); j->val_split = r.get<float>();
    j->ckpt_every = r.get<int32_t>(); j->timeout_ms = r.get<int32_t>(); j->restore_timeout_ms = r.get<int32_t>();
    j->eval_windows = r.get<int32_t>(); j->eval_every = r.get<int32_t>();
    j->warmup_steps = r.get<int32_t>(); j->cosine = r.get<int32_t>() != 0;
    j->gen_new = r.get<int32_t>(); j->gen_only = r.get<int32_t>() != 0;
    j->state_dir = r.get_str();
    j->generation = r.get<uint64_t>();
    j->master_weights = r.get<int32_t>(); j->sr_seed = r.get<uint32_t>(); j->adapter_dtype = r.get<int32_t>(); j->q8_block = r.get<int32_t>();
    j->resqadam_rank = r.get<int32_t>(); j->cautious = r.get<int32_t>() != 0;
    return !r.bad;
}

// A broadcast of a variable-size blob: a fixed 16-byte header {size, flag}, then the payload. flag < 0 = rank 0 reports a refusal and the payload is the message.
bool bcast_blob(tp_comm & comm, bool is_root, std::vector<uint8_t> & blob, int64_t * flag) {
    int64_t hdr[2] = { (int64_t) blob.size(), flag ? *flag : 0 };
    if (!comm.broadcast(hdr, sizeof(hdr))) return false;
    if (hdr[0] < 0 || hdr[0] > (int64_t) 64 << 30) return false;
    if (!is_root) blob.resize((size_t) hdr[0]);
    if (hdr[0] > 0 && !comm.broadcast(blob.data(), blob.size())) return false;
    if (flag) *flag = hdr[1];
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// the learning-rate schedule (the same function as lr_opt::get_lr, with its init())
// ---------------------------------------------------------------------------------------------------------------------------------
struct lr_sched {
    float lr0 = 0, lr_min = -1, decay = -1, scale = 0, wd = 0;
    int   epoch = 0;
    int64_t step = 0, warmup = 0, total = 0;   // the optimizer step being run (set before every step), the warmup length and the step count of the whole job
    bool  cosine = false;
    void init(const tp_train_job & j, int64_t total_steps) {
        warmup = j.warmup_steps; cosine = j.cosine; total = total_steps;
        lr0 = j.lr0; lr_min = j.lr_min; decay = j.decay_epochs; wd = j.wd;
        if (lr_min > 0 && lr_min < lr0) {
            const float nhalf = std::log(lr0 / lr_min) / 0.693147180559945f;
            float e = (float) j.epochs;
            if (decay > 0 && decay < e) e = decay; else decay = e;
            scale = nhalf / e;
        }
    }
    float lr_epoch() const { return lr_min <= 0 ? lr0 : (float) epoch >= decay ? lr_min : lr0 * std::pow(0.5f, (float) epoch * scale); }
    float lr() const { return llama_lr_at_step(cosine ? lr0 : lr_epoch(), lr_min, step, warmup, total, cosine); }
};
ggml_opt_optimizer_params sched_pars(void * ud) {
    const lr_sched * s = (const lr_sched *) ud;
    ggml_opt_optimizer_params r = ggml_opt_get_default_optimizer_params(nullptr);
    r.adamw.alpha = r.sgd.alpha = r.lion.alpha = r.adafactor.alpha = r.adamw8bit.alpha = r.adamw4bit.alpha = r.lion8bit.alpha = r.lion4bit.alpha = r.adopt.alpha = r.apollo.alpha = r.dion.alpha = r.sgdm.alpha = r.resqadam.alpha = r.meqmuon.alpha = r.normuon.alpha = s->lr();
    r.adamw.wd = r.sgd.wd = r.lion.wd = r.adafactor.wd = r.adamw8bit.wd = r.adamw4bit.wd = r.lion8bit.wd = r.lion4bit.wd = r.adopt.wd = r.apollo.wd = r.dion.wd = r.sgdm.wd = r.resqadam.wd = r.meqmuon.wd = r.normuon.wd = s->wd;
    return r;
}
bool no_base_params(const ggml_tensor *, void *) { return false; }

// ---------------------------------------------------------------------------------------------------------------------------------
// the shard layout of a rank's adapter
// ---------------------------------------------------------------------------------------------------------------------------------
struct slice_info {
    llama_dsv4_lora_tp_kind kind = LLAMA_DSV4_LORA_TP_REPLICATED;
    std::vector<int64_t> counts;   // per rank: extent of the sliced dimension (A dim 0 for ROW, B dim 1 for COL)
    int64_t full = 0;
    int64_t off  = 0;              // this rank's first index
};
using layout_t = std::vector<std::pair<std::string, slice_info>>;   // sorted by name

std::vector<std::string> sorted_names(const llama_adapter_lora * a) {
    std::vector<std::string> n;
    for (const auto & kv : a->ab_map) n.push_back(kv.first);
    std::sort(n.begin(), n.end());
    return n;
}
ggml_tensor * sliced_tensor(const llama_adapter_lora_weight & w, llama_dsv4_lora_tp_kind k) {
    return k == LLAMA_DSV4_LORA_TP_ROW ? w.a : k == LLAMA_DSV4_LORA_TP_COL ? w.b : nullptr;
}
int sliced_dim(llama_dsv4_lora_tp_kind k) { return k == LLAMA_DSV4_LORA_TP_ROW ? 0 : 1; }

// the tensor's values as F32, whatever its storage type (a bf16 / f16 adapter trains in low precision)
std::vector<float> get_f32(const ggml_tensor * t) {
    const size_t n = (size_t) ggml_nelements(t);
    std::vector<float> v(n);
    if (t->type == GGML_TYPE_F32) { ggml_backend_tensor_get(t, v.data(), 0, n * sizeof(float)); return v; }
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    const ggml_type_traits * tr = ggml_get_type_traits(t->type);
    if (!tr->to_float) { fprintf(stderr, "tp: cannot read a %s tensor as f32\n", ggml_type_name(t->type)); abort(); }
    tr->to_float(raw.data(), v.data(), (int64_t) n);
    return v;
}
void set_f32(ggml_tensor * t, const std::vector<float> & v) {
    if (t->type == GGML_TYPE_F32) { ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float)); return; }
    std::vector<uint8_t> raw(ggml_nbytes(t));
    const ggml_type_traits * tr = ggml_get_type_traits(t->type);
    if (!tr->from_float_ref) { fprintf(stderr, "tp: cannot write a %s tensor from f32\n", ggml_type_name(t->type)); abort(); }
    tr->from_float_ref(v.data(), raw.data(), (int64_t) v.size());
    ggml_backend_tensor_set(t, raw.data(), 0, raw.size());
}

// every rank learns every rank's extent of every sliced tensor (one all-reduce of exact integers)
bool build_layout(tp_comm & comm, const llama_adapter_lora * a, layout_t * out) {
    const int n = comm.n_ranks(), me = comm.rank();
    const std::vector<std::string> names = sorted_names(a);
    std::vector<size_t> sliced;
    for (size_t i = 0; i < names.size(); ++i) if (llama_dsv4_lora_tp_kind_of(names[i]) != LLAMA_DSV4_LORA_TP_REPLICATED) sliced.push_back(i);
    std::vector<float> slots(std::max<size_t>(1, sliced.size() * (size_t) n), 0.0f);
    for (size_t k = 0; k < sliced.size(); ++k) {
        const auto kind = llama_dsv4_lora_tp_kind_of(names[sliced[k]]);
        const ggml_tensor * t = sliced_tensor(a->ab_map.at(names[sliced[k]]), kind);
        slots[k * (size_t) n + (size_t) me] = (float) t->ne[sliced_dim(kind)];
    }
    if (!comm.allreduce_sum_f16(slots.data(), slots.size())) return false;
    out->clear();
    size_t k = 0;
    for (const auto & nm : names) {
        slice_info si;
        si.kind = llama_dsv4_lora_tp_kind_of(nm);
        if (si.kind != LLAMA_DSV4_LORA_TP_REPLICATED) {
            for (int r = 0; r < n; ++r) si.counts.push_back((int64_t) slots[k * (size_t) n + (size_t) r]);
            for (int r = 0; r < n; ++r) { if (r == me) si.off = si.full; si.full += si.counts[(size_t) r]; }
            ++k;
        }
        out->push_back({ nm, std::move(si) });
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// adapter files
// ---------------------------------------------------------------------------------------------------------------------------------
const char * KEY_STEP = "llama.tp_train.step";

} // namespace

const std::vector<std::string> & tp_train_default_targets() {
    static const std::vector<std::string> t = { "attn_q_a", "attn_q_b", "attn_kv", "attn_o_b", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
                                                "compressor.wkv", "compressor.wgate", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" };
    return t;
}

bool tp_full_lora_read(const std::string & path, tp_full_lora * out, std::string * err) {
    auto fail = [&](const std::string & m) { if (err) *err = path + ": " + m; return false; };
    ggml_context * meta = nullptr;
    gguf_init_params gp = { /*.no_alloc =*/ false, /*.ctx =*/ &meta };
    gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (!g) return fail("cannot read the adapter file");
    bool ok = true;
    std::string why;
    std::map<std::string, std::pair<tp_full_tensor, tp_full_tensor>> m;
    std::map<std::string, std::pair<bool, bool>> have;
    const int64_t ia = gguf_find_key(g, "adapter.lora.alpha");
    out->alpha = ia >= 0 ? gguf_get_val_f32(g, ia) : 0.0f;
    const int64_t is = gguf_find_key(g, KEY_STEP);
    out->step = is >= 0 ? (int64_t) gguf_get_val_u64(g, is) : 0;
    for (ggml_tensor * t = ggml_get_first_tensor(meta); t; t = ggml_get_next_tensor(meta, t)) {
        const std::string nm = t->name;
        const bool is_a = nm.size() > 7 && nm.compare(nm.size() - 7, 7, ".lora_a") == 0;
        const bool is_b = nm.size() > 7 && nm.compare(nm.size() - 7, 7, ".lora_b") == 0;
        if (!is_a && !is_b) continue;
        if (t->type != GGML_TYPE_F32 || ggml_n_dims(t) > 2) { ok = false; why = "tensor " + nm + " is not a 2-d F32 tensor"; break; }
        tp_full_tensor ft;
        ft.ne0 = t->ne[0]; ft.ne1 = t->ne[1];
        ft.v.resize((size_t) ggml_nelements(t));
        memcpy(ft.v.data(), t->data, ft.v.size() * sizeof(float));
        const std::string base = nm.substr(0, nm.size() - 7);
        (is_a ? m[base].first : m[base].second) = std::move(ft);
        (is_a ? have[base].first : have[base].second) = true;
    }
    gguf_free(g);
    ggml_free(meta);
    if (!ok) return fail(why);
    out->ab.clear();
    for (auto & kv : m) {
        if (!have[kv.first].first || !have[kv.first].second) return fail("tensor " + kv.first + " has only one of lora_a / lora_b");
        out->ab.push_back({ kv.first, std::move(kv.second) });
    }
    if (out->ab.empty()) return fail("no lora_a / lora_b tensors");
    return true;
}

bool tp_full_lora_write(const std::string & path, const std::string & arch_name, const tp_full_lora & a, std::string * err) {
    const std::string tmp = path + ".tmp";
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.type", "adapter");
    gguf_set_val_str(g, "general.architecture", arch_name.c_str());
    gguf_set_val_str(g, "adapter.type", "lora");
    gguf_set_val_f32(g, "adapter.lora.alpha", a.alpha);
    gguf_set_val_u64(g, KEY_STEP, (uint64_t) a.step);
    ggml_init_params ip = { /*.mem_size =*/ a.ab.size() * 2 * ggml_tensor_overhead() + 4096, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ggml_context * c = ggml_init(ip);
    std::vector<std::string> names;   // gguf keeps the pointers it was given until the write
    names.reserve(a.ab.size() * 2);
    for (const auto & kv : a.ab) {
        for (int i = 0; i < 2; ++i) {
            const tp_full_tensor & ft = i == 0 ? kv.second.first : kv.second.second;
            ggml_tensor * t = ggml_new_tensor_2d(c, GGML_TYPE_F32, ft.ne0, ft.ne1);
            names.push_back(kv.first + (i == 0 ? ".lora_a" : ".lora_b"));
            ggml_set_name(t, names.back().c_str());
            gguf_add_tensor(g, t);
            gguf_set_tensor_data(g, names.back().c_str(), ft.v.data());
        }
    }
    const bool ok = gguf_write_to_file(g, tmp.c_str(), false);
    gguf_free(g);
    ggml_free(c);
    if (!ok) { if (err) *err = "cannot write " + tmp; remove(tmp.c_str()); return false; }
    if (rename(tmp.c_str(), path.c_str()) != 0) { if (err) *err = "cannot rename " + tmp + " to " + path; remove(tmp.c_str()); return false; }
    return true;
}

uint32_t tp_full_lora_crc(const tp_full_lora & a) {
    uint32_t crc = 0;
    for (const auto & kv : a.ab) {
        crc = tp_crc32c(crc, kv.second.first.v.data(), kv.second.first.v.size() * sizeof(float));
        crc = tp_crc32c(crc, kv.second.second.v.data(), kv.second.second.v.size() * sizeof(float));
    }
    return crc;
}

namespace {

std::string init_encode(const tp_full_lora & f, int64_t start_step) {
    wbuf w;
    w.put<uint32_t>(INIT_MAGIC);
    w.put<float>(f.alpha);
    w.put<int64_t>(start_step);
    w.put<uint32_t>((uint32_t) f.ab.size());
    for (const auto & kv : f.ab) {
        w.put_str(kv.first);
        for (const tp_full_tensor * t : { &kv.second.first, &kv.second.second }) {
            w.put<int64_t>(t->ne0); w.put<int64_t>(t->ne1);
            w.put_raw(t->v.data(), t->v.size() * sizeof(float));
        }
    }
    return std::string((const char *) w.b.data(), w.b.size());
}
bool init_decode(const uint8_t * p, size_t n, tp_full_lora * f, int64_t * start_step) {
    rbuf r(p, n);
    if (r.get<uint32_t>() != INIT_MAGIC) return false;
    f->alpha = r.get<float>();
    *start_step = r.get<int64_t>();
    const uint32_t cnt = r.get<uint32_t>();
    if (r.bad) return false;
    f->ab.clear();
    for (uint32_t i = 0; i < cnt; ++i) {
        std::pair<std::string, std::pair<tp_full_tensor, tp_full_tensor>> e;
        e.first = r.get_str();
        for (tp_full_tensor * t : { &e.second.first, &e.second.second }) {
            t->ne0 = r.get<int64_t>(); t->ne1 = r.get<int64_t>();
            if (r.bad || t->ne0 < 0 || t->ne1 < 0 || (uint64_t) t->ne0 * (uint64_t) t->ne1 * 4 > n) return false;
            t->v.resize((size_t) (t->ne0 * t->ne1));
            if (!r.get_raw(t->v.data(), t->v.size() * sizeof(float))) return false;
        }
        f->ab.push_back(std::move(e));
    }
    return !r.bad;
}

using slice_get_t = std::function<std::vector<float>(const ggml_tensor *)>;
using slice_set_t = std::function<void(ggml_tensor *, const std::vector<float> &)>;

// Fills this rank's adapter (or, through `set`, any tensor that has the adapter tensor's shape and layout: the AdamW moments) from the FULL one. false + *why on a name / shape mismatch.
bool scatter_full(const tp_full_lora & full, llama_adapter_lora * a, const layout_t & layout, std::string * why, const slice_set_t & set_slice = set_f32) {
    std::map<std::string, const std::pair<tp_full_tensor, tp_full_tensor> *> by_name;
    for (const auto & kv : full.ab) by_name[kv.first] = &kv.second;
    for (const auto & ls : layout) {
        const auto it = by_name.find(ls.first);
        if (it == by_name.end()) { *why = "the adapter file has no tensor " + ls.first + " (is it an adapter for this model and these targets?)"; return false; }
        const auto & w = a->ab_map.at(ls.first);
        const tp_full_tensor & fa = it->second->first;
        const tp_full_tensor & fb = it->second->second;
        const slice_info & si = ls.second;
        const int64_t rank = w.a->ne[1];
        // the full shapes: the sliced dimension is the sum over the ranks, the rest is the local one
        const int64_t exp_a0 = si.kind == LLAMA_DSV4_LORA_TP_ROW ? si.full : w.a->ne[0];
        const int64_t exp_b1 = si.kind == LLAMA_DSV4_LORA_TP_COL ? si.full : w.b->ne[1];
        if (fa.ne0 != exp_a0 || fa.ne1 != rank || fb.ne0 != rank || fb.ne1 != exp_b1) {
            *why = "adapter tensor " + ls.first + " has shape A [" + std::to_string(fa.ne0) + "," + std::to_string(fa.ne1) + "] B [" + std::to_string(fb.ne0) + "," + std::to_string(fb.ne1) +
                   "], this model / rank / target set needs A [" + std::to_string(exp_a0) + "," + std::to_string(rank) + "] B [" + std::to_string(rank) + "," + std::to_string(exp_b1) + "]";
            return false;
        }
        if (si.kind == LLAMA_DSV4_LORA_TP_ROW) {
            const int64_t cnt = w.a->ne[0];
            std::vector<float> v((size_t) (cnt * rank));
            for (int64_t j = 0; j < rank; ++j) memcpy(v.data() + j * cnt, fa.v.data() + j * fa.ne0 + si.off, (size_t) cnt * sizeof(float));
            set_slice(w.a, v); set_slice(w.b, fb.v);
        } else if (si.kind == LLAMA_DSV4_LORA_TP_COL) {
            const int64_t cnt = w.b->ne[1];
            std::vector<float> v(fb.v.begin() + si.off * rank, fb.v.begin() + (si.off + cnt) * rank);
            set_slice(w.a, fa.v); set_slice(w.b, v);
        } else {
            set_slice(w.a, fa.v); set_slice(w.b, fb.v);
        }
    }
    return true;
}

// All ranks call it; rank 0 gets the FULL adapter in *out. false = a collective failed (the communicator is broken).
bool gather_full(tp_comm & comm, const llama_adapter_lora * a, const layout_t & layout, float alpha, int64_t step, tp_full_lora * out, const slice_get_t & get_slice = get_f32) {
    const bool root = comm.rank() == 0;
    if (root) { out->ab.clear(); out->alpha = alpha; out->step = step; }
    for (const auto & ls : layout) {
        const auto & w = a->ab_map.at(ls.first);
        const slice_info & si = ls.second;
        std::pair<tp_full_tensor, tp_full_tensor> e;
        if (si.kind == LLAMA_DSV4_LORA_TP_REPLICATED || !root) {
            // replicated: rank 0's copy is the adapter (bit-identical on every rank, which the CRC check proves)
        }
        for (int i = 0; i < 2; ++i) {
            ggml_tensor * t = i == 0 ? w.a : w.b;
            tp_full_tensor ft;
            const bool is_sliced = t == sliced_tensor(w, si.kind);
            if (!is_sliced) {
                if (root) { ft.ne0 = t->ne[0]; ft.ne1 = t->ne[1]; ft.v = get_slice(t); }
            } else {
                const std::vector<float> loc = get_slice(t);
                int64_t total_n = 0;
                for (int64_t c : si.counts) total_n += c;
                const int64_t other = si.kind == LLAMA_DSV4_LORA_TP_ROW ? t->ne[1] : t->ne[0];
                std::vector<float> all(root ? (size_t) (total_n * other) : 0);
                size_t got = 0;
                if (!comm.allgather_f16(loc.data(), loc.size(), root ? all.data() : nullptr, all.size(), &got)) return false;
                if (root) {
                    if (got != (size_t) (total_n * other)) return false;
                    if (si.kind == LLAMA_DSV4_LORA_TP_COL) {
                        ft.ne0 = other; ft.ne1 = total_n; ft.v = std::move(all);
                    } else {
                        ft.ne0 = total_n; ft.ne1 = other; ft.v.resize(all.size());
                        size_t pos = 0;
                        int64_t off = 0;
                        for (size_t r = 0; r < si.counts.size(); ++r) {
                            const int64_t cnt = si.counts[r];
                            for (int64_t j = 0; j < other; ++j) memcpy(ft.v.data() + j * total_n + off, all.data() + pos + j * cnt, (size_t) cnt * sizeof(float));
                            pos += (size_t) (cnt * other);
                            off += cnt;
                        }
                    }
                }
            }
            (i == 0 ? e.first : e.second) = std::move(ft);
        }
        if (root) out->ab.push_back({ ls.first, std::move(e) });
    }
    return true;
}

// CRC of the tensors that must be identical on every rank (the replicated ones). All ranks call it. true = identical.
bool replicas_identical(tp_comm & comm, const llama_adapter_lora * a, const layout_t & layout, std::string * why) {
    uint32_t crc = 0;
    for (const auto & ls : layout) {
        const auto & w = a->ab_map.at(ls.first);
        const ggml_tensor * sl = sliced_tensor(w, ls.second.kind);
        for (const ggml_tensor * t : { w.a, w.b }) {
            if (t == sl) continue;
            const std::vector<float> v = get_f32(t);
            crc = tp_crc32c(crc, v.data(), v.size() * sizeof(float));
        }
    }
    const int n = comm.n_ranks();
    std::vector<float> slots((size_t) 2 * n, 0.0f);
    slots[(size_t) 2 * comm.rank()]     = (float) (crc & 0xffffu);
    slots[(size_t) 2 * comm.rank() + 1] = (float) (crc >> 16);
    if (!comm.allreduce_sum_f16(slots.data(), slots.size())) { *why = "the replica check could not run: " + comm.last_error(); return false; }
    for (int r = 1; r < n; ++r) {
        if (slots[(size_t) 2 * r] != slots[0] || slots[(size_t) 2 * r + 1] != slots[1]) {
            char m[200];
            snprintf(m, sizeof m, "the replicated adapter tensors differ across ranks: crc rank 0 %08x, rank %d %08x", (uint32_t) slots[0] | ((uint32_t) slots[1] << 16), r,
                     (uint32_t) slots[(size_t) 2 * r] | ((uint32_t) slots[(size_t) 2 * r + 1] << 16));
            *why = m;
            return false;
        }
    }
    return true;
}

// ---- generic checkpoints (src/llama-ckpt.h, publication in src/llama-ckpt-dist.h): the full adapter on rank 0, every rank's own tensors and optimizer state ----
sckp_identity state_identity(const tp_train_job & j, int world, const std::string & arch) {
    sckp_identity id;
    std::vector<std::string> tg = j.targets.empty() ? tp_train_default_targets() : j.targets;
    std::sort(tg.begin(), tg.end());
    std::string tgs; for (auto & t : tg) tgs += t + ",";
    id.model_id = sal_sha256_hex("tp-lora|" + arch + "|" + j.identity_tag + "|rank=" + std::to_string(j.lora_rank) + "|targets=" + tgs);
    char cfg[512];
    snprintf(cfg, sizeof cfg, "n_ctx=%d;alpha=%.9g;epochs=%d;stride=%d;opt=%d;cautious=%d;lr0=%.9g;lr_min=%.9g;decay=%.9g;wd=%.9g;clip=%.9g;val=%.9g;warmup=%d;cosine=%d;master=%d;sr_seed=%u;adapter_dtype=%d;q8_block=%d",
             j.n_ctx_train, (double) j.lora_alpha, j.epochs, j.stride, j.optimizer, j.cautious ? 1 : 0, (double) j.lr0, (double) j.lr_min, (double) j.decay_epochs, (double) j.wd, (double) j.max_grad_norm, (double) j.val_split, j.warmup_steps, j.cosine ? 1 : 0,
             j.master_weights, (unsigned) j.sr_seed, j.adapter_dtype, j.q8_block);
    std::string cfg_s(cfg);
    if (j.resqadam_rank != 0 || j.cautious) {
        cfg_s += ";resq_rank=" + std::to_string(j.resqadam_rank) + ";cautious=" + (j.cautious ? "1" : "0");
    }
    id.config_hash = sal_sha256_hex(cfg_s + "|corpus=" + sal_sha256_hex(j.tokens.data(), j.tokens.size() * sizeof(int32_t)) + "|" + std::to_string(j.tokens.size()));
    id.world_size = world;
    id.layout = "tp-sharded";
    return id;
}

bool state_add_lora(sckp_file_writer & w, const char * prefix, const tp_full_lora & f, std::string * err) {
    for (const auto & kv : f.ab) {
        if (!w.add(std::string(prefix) + kv.first + ".lora_a", "f32", { kv.second.first.ne0, kv.second.first.ne1 }, kv.second.first.v.data(), kv.second.first.v.size() * 4, err)) return false;
        if (!w.add(std::string(prefix) + kv.first + ".lora_b", "f32", { kv.second.second.ne0, kv.second.second.ne1 }, kv.second.second.v.data(), kv.second.second.v.size() * 4, err)) return false;
    }
    return true;
}
bool state_read_lora(sckp_file_reader & r, const char * prefix, tp_full_lora * out, std::string * err) {
    std::map<std::string, std::pair<tp_full_tensor, tp_full_tensor>> m;
    const std::string pre = prefix;
    for (const sckp_entry & e : r.entries()) {
        if (e.name.compare(0, pre.size(), pre) != 0) continue;
        const std::string rest = e.name.substr(pre.size());
        const bool is_a = rest.size() > 7 && rest.compare(rest.size() - 7, 7, ".lora_a") == 0, is_b = rest.size() > 7 && rest.compare(rest.size() - 7, 7, ".lora_b") == 0;
        if (!is_a && !is_b) continue;
        if (e.dtype != "f32" || e.shape.size() != 2 || (uint64_t) (e.shape[0] * e.shape[1]) * 4 != e.nbytes) { if (err) *err = "state entry " + e.name + " is not a 2-d f32 tensor"; return false; }
        tp_full_tensor t; t.ne0 = e.shape[0]; t.ne1 = e.shape[1]; t.v.resize((size_t) (e.shape[0] * e.shape[1]));
        if (!r.read(e, t.v.data(), e.nbytes, err)) return false;
        (is_a ? m[rest.substr(0, rest.size() - 7)].first : m[rest.substr(0, rest.size() - 7)].second) = std::move(t);
    }
    out->ab.clear();
    for (auto & kv : m) out->ab.push_back({ kv.first, std::move(kv.second) });
    return !out->ab.empty();
}

// this rank's OWN adapter tensors, raw (any dtype): the exact bytes the optimizer holds
bool state_add_local(sckp_file_writer & w, const std::vector<ggml_tensor *> & ts, std::string * err) {
    for (const ggml_tensor * t : ts) {
        std::vector<uint8_t> b(ggml_nbytes(t));
        ggml_backend_tensor_get(t, b.data(), 0, b.size());
        if (!w.add(std::string("local.") + ggml_get_name(t), ggml_type_name(t->type), std::vector<int64_t>(t->ne, t->ne + ggml_n_dims(t)), b.data(), b.size(), err)) return false;
    }
    return true;
}
bool state_read_local(sckp_file_reader & r, const std::vector<ggml_tensor *> & ts, std::string * err) {
    for (ggml_tensor * t : ts) {
        const sckp_entry * e = r.find(std::string("local.") + ggml_get_name(t));
        if (!e) { if (err) *err = std::string("the state file has no tensor '") + ggml_get_name(t) + "'"; return false; }
        if (e->dtype != ggml_type_name(t->type) || e->nbytes != ggml_nbytes(t)) { if (err) *err = std::string("tensor '") + ggml_get_name(t) + "' has another dtype or shape in the checkpoint"; return false; }
        std::vector<uint8_t> b((size_t) e->nbytes);
        if (!r.read(*e, b.data(), b.size(), err)) return false;
        ggml_backend_tensor_set(t, b.data(), 0, b.size());
    }
    return true;
}

// the all-ranks vote of a setup phase: every rank puts 1 (ok) or 0 in its slot. Returns false when a collective failed; *bad lists the ranks that voted 0.
bool vote(tp_comm & comm, bool ok, std::vector<int> * bad) {
    std::vector<float> slots((size_t) comm.n_ranks(), 0.0f);
    slots[(size_t) comm.rank()] = ok ? 1.0f : 0.0f;
    if (!comm.allreduce_sum_f16(slots.data(), slots.size())) return false;
    bad->clear();
    for (int r = 0; r < comm.n_ranks(); ++r) if (slots[(size_t) r] != 1.0f) bad->push_back(r);
    return true;
}

std::string ranks_str(const std::vector<int> & v) {
    std::string s;
    for (int r : v) s += (s.empty() ? "" : ",") + std::to_string(r);
    return s;
}

struct cleanup_guard {
    llama_context * ctx; tp_comm & comm; int restore_timeout_ms;
    llama_adapter_lora * adapter = nullptr; bool opt = false;
    ~cleanup_guard() {
        if (opt) llama_opt_cleanup(ctx);
        if (adapter) {
            ctx->set_adapters_lora(nullptr, 0, nullptr);
            llama_model * m = const_cast<llama_model *>(&ctx->get_model());
            m->loras.erase(adapter);
            delete adapter;
        }
        comm.set_timeout_ms(restore_timeout_ms);
    }
};

} // namespace

std::vector<int64_t> tp_window_order(int64_t n_windows, uint64_t seed, int64_t epoch) {
    std::vector<int64_t> order((size_t) std::max<int64_t>(n_windows, 0));
    std::iota(order.begin(), order.end(), 0);
    if (seed != 0) {
        std::mt19937_64 rng(seed * 0x9E3779B97F4A7C15ull + (uint64_t) epoch);
        std::shuffle(order.begin(), order.end(), rng);
    }
    return order;
}

int32_t tp_train_run(llama_context * ctx, tp_comm & comm, const tp_train_job * root_job, const tp_train_hooks * hooks, tp_train_result * out) {
    tp_train_result local_res;
    tp_train_result & res = out ? *out : local_res;
    res = tp_train_result{};
    const int me = comm.rank();
    const bool root = me == 0;
    int restore_timeout = 30000;
    auto done = [&](int32_t status, const std::string & why) -> int32_t {
        res.status = status;
        if (!why.empty()) res.error = why;
        return status;
    };
    auto broken = [&](const std::string & why) -> int32_t {   // this rank failed or lost the group: take every peer down now
        comm.abort(why.c_str());
        fprintf(stderr, "[tp-train rank %d] FAILED: %s\n", me, why.c_str());
        return done(TP_TRAIN_FAILED, why);
    };
    if ((root && !root_job) || (!root && root_job)) return broken("tp_train_run: rank 0 passes the job, the other ranks pass none");
    if (!ctx) return broken("tp_train_run: no context");
    llama_model * model = const_cast<llama_model *>(&ctx->get_model());
    tp_graph_state * st = model->tp_state.get();
    if (!st || !st->active() || st->comm != &comm) return broken("tp_train_run: the model was not loaded with this tensor-parallel communicator");

    // ---- 1. the job ----
    tp_train_job job;
    {
        std::vector<uint8_t> blob;
        int64_t flag = 0;
        if (root) {
            std::string refuse;
            if (root_job->n_ctx_train <= 0) refuse = "n_ctx_train must be positive";
            else if (root_job->lora_rank <= 0) refuse = "lora_rank must be positive";
            else if (root_job->epochs <= 0) refuse = "epochs must be positive";
            else if (root_job->lr0 <= 0) refuse = "the learning rate must be positive";
            else if (root_job->warmup_steps < 0) refuse = "warmup_steps must not be negative";
            else if (root_job->max_grad_norm < 0 || !std::isfinite(root_job->max_grad_norm)) refuse = "max_grad_norm must be 0 (off) or positive";
            else if (root_job->val_split < 0.0f || root_job->val_split >= 1.0f) refuse = "val_split must be in [0, 1)";
            else if (root_job->eval_windows < 0 || root_job->eval_every < 0) refuse = "eval_windows and eval_every must not be negative";
            else if (root_job->eval_windows > 0 && root_job->val_split <= 0.0f) refuse = "a held-out evaluation needs val_split > 0 (the windows it reads are the ones kept out of the training)";
            else if (root_job->gen_new < 0 || root_job->gen_cont < 0 || root_job->gen_prefix < 0) refuse = "gen_new, gen_cont and gen_prefix must not be negative";
            else if (root_job->gen_new > 0 && (root_job->init_path.empty() || root_job->resume)) refuse = "the generation phase compares the base model with the adapter in init_path (a plain adapter file, not a resume)";
            else if (root_job->gen_new > 0 && root_job->gen_cont > 0 && (root_job->gen_prefix < 1 || root_job->gen_prefix + root_job->gen_new > root_job->n_ctx_train || root_job->gen_cont > root_job->eval_windows)) refuse = "gen_cont needs 1 <= gen_prefix, gen_prefix + gen_new <= the window, and gen_cont <= eval_windows";
            else if (root_job->gen_new > 0 && root_job->gen_only && root_job->gen_prompts.empty() && root_job->gen_cont == 0 && root_job->eval_windows == 0) refuse = "gen_only with nothing to do";
            else if (root_job->optimizer < 0 || root_job->optimizer >= GGML_OPT_OPTIMIZER_TYPE_COUNT
                     || root_job->optimizer == GGML_OPT_OPTIMIZER_TYPE_MEQMUON
                     || root_job->optimizer == GGML_OPT_OPTIMIZER_TYPE_NORMUON) refuse = "unsupported optimizer (adamw, sgd, lion, adafactor, adamw8bit, sgdm, adamw4bit, resqadam)";
            else if (root_job->master_weights < 0 || root_job->master_weights > 1) refuse = "master_weights must be 0 (none) or 1 (fp32)";
            else if (root_job->adapter_dtype != GGML_TYPE_F32 && root_job->adapter_dtype != GGML_TYPE_BF16 && root_job->adapter_dtype != GGML_TYPE_F16) refuse = "the adapter dtype must be f32, bf16 or f16";
            // (the generic checkpoint of a TP run holds every rank's own tensors and optimizer state, so every optimizer, adapter dtype and master-weight mode resumes exactly)
            else if (root_job->q8_block != 0 && (root_job->q8_block < 32 || root_job->q8_block > 1024 || (root_job->q8_block & (root_job->q8_block - 1)))) refuse = "q8_block must be a power of two in [32, 1024]";
            else if (root_job->resqadam_rank != 0 && (root_job->resqadam_rank < 1 || root_job->resqadam_rank > 1024)) refuse = "resqadam_rank must be in [1, 1024]";
            else {
                const int64_t stride = root_job->stride > 0 ? root_job->stride : std::max(1, root_job->n_ctx_train / 2);
                if ((int64_t) root_job->tokens.size() < (int64_t) root_job->n_ctx_train + 1 + stride) refuse = "the corpus has " + std::to_string(root_job->tokens.size()) + " tokens, fewer than one window of " + std::to_string(root_job->n_ctx_train + 1) + " plus the stride " + std::to_string(stride);
                else {
                    const int64_t n_all = ((int64_t) root_job->tokens.size() - root_job->n_ctx_train - 1) / stride;
                    if ((int64_t) ((float) n_all * (1.0f - root_job->val_split)) < 1) refuse = "val_split " + std::to_string(root_job->val_split) + " leaves no training window out of " + std::to_string(n_all);
                }
            }
            if (!refuse.empty()) { flag = -1; blob.assign(refuse.begin(), refuse.end()); }
            else { const std::string e = job_encode(*root_job); blob.assign(e.begin(), e.end()); }
        }
        if (!bcast_blob(comm, root, blob, &flag)) return broken("the job could not be broadcast: " + comm.last_error());
        if (flag < 0) return done(TP_TRAIN_REFUSED, std::string(blob.begin(), blob.end()));
        std::string decode_err;
        if (!job_decode(blob.data(), blob.size(), &job, &decode_err)) return broken(decode_err.empty() ? "a malformed job blob" : decode_err);
        if (root) {
            job.init_path = root_job->init_path; job.resume = root_job->resume; job.out_path = root_job->out_path; job.ckpt_path = root_job->ckpt_path;
            job.state_dir = root_job->state_dir; job.state_keep_last = root_job->state_keep_last; job.state_resume = root_job->state_resume; job.identity_tag = root_job->identity_tag;
        }
    }
    restore_timeout = job.restore_timeout_ms;
    comm.set_timeout_ms(job.timeout_ms);
    cleanup_guard guard{ ctx, comm, restore_timeout };

    const int64_t n_ctx = job.n_ctx_train;
    const int64_t stride = job.stride > 0 ? job.stride : std::max<int64_t>(1, n_ctx / 2);
    int64_t n_windows = 0, n_eval = 0;
    std::vector<int64_t> eval_idx;   // rank 0: the held-out windows (indices >= n_windows), evenly spread
    if (root) {   // rank 0 owns the corpus; the others only learn the window count below
        const int64_t n_all = ((int64_t) root_job->tokens.size() - n_ctx - 1) / stride;
        n_windows = (int64_t) ((float) n_all * (1.0f - job.val_split));   // the same arithmetic as llama-finetune's idata_split
        if (n_windows < 1) return broken("no training window");   // refused above
        const int64_t n_held = n_all - n_windows;
        n_eval = std::min<int64_t>(job.eval_windows, n_held);
        if (job.eval_windows > 0 && n_eval < 1) return broken("val_split leaves no held-out window to evaluate");
        for (int64_t k = 0; k < n_eval; ++k) eval_idx.push_back(n_windows + (k * n_held) / n_eval);
    }

    // ---- 2. the initial adapter (a resume file or an initial adapter), read by rank 0 only ----
    tp_full_lora init_full;
    int64_t start_step = 0;
    bool have_init = false;
    std::string resume_dir;   // a generic checkpoint: every rank restores its own file from it (the directory is shared)
    const bool state_on = !job.state_dir.empty();
    {
        std::vector<uint8_t> blob;
        int64_t flag = 0;
        if (root && !job.state_resume.empty()) {   // a generic checkpoint: verified (sha256 of every file), identity checked, then the adapter; every rank reads its own optimizer state
            std::string err, dir;
            sckp_manifest man;
            const sckp_identity want = state_identity(*root_job, comm.n_ranks(), model->arch_name());
            sckp_file_reader rd;
            bool ok_r = sckp_resolve(job.state_resume, job.state_dir, &dir, &err) && sckp_verify(dir, &man, &err) && sckp_check_identity(man, want, &err);
            const sckp_file_info * f0 = nullptr;
            if (ok_r) { for (const auto & f : man.files) if (f.rank == 0) f0 = &f; if (!f0) { err = "the manifest lists no state file"; ok_r = false; } }
            if (ok_r) ok_r = rd.open(dir + "/" + f0->name, &err) && state_read_lora(rd, "param.", &init_full, &err);
            if (ok_r) {
                auto it = man.meta.find("alpha");
                init_full.alpha = it != man.meta.end() ? (float) atof(it->second.c_str()) : 0.0f;
                start_step = man.step;
                resume_dir = dir;
                const std::string e = init_encode(init_full, start_step); blob.assign(e.begin(), e.end()); flag = 1;
                fprintf(stderr, "tp-train: resuming from %s (step %lld, with every rank's optimizer state)\n", dir.c_str(), (long long) man.step);
            } else {
                err = "cannot resume from the checkpoint: " + err;
                flag = -1; blob.assign(err.begin(), err.end());
            }
        } else if (root && !job.init_path.empty()) {
            std::string err;
            if (!tp_full_lora_read(job.init_path, &init_full, &err)) { flag = -1; blob.assign(err.begin(), err.end()); }
            else {
                start_step = job.resume ? init_full.step : 0; const std::string e = init_encode(init_full, start_step); blob.assign(e.begin(), e.end()); flag = 1;
                if (job.resume) fprintf(stderr, "tp-train: warning: %s is a plain adapter checkpoint without the optimizer state; it restarts from zero (resume from a --ckpt-dir checkpoint to keep it)\n", job.init_path.c_str());
            }
        }
        if (!bcast_blob(comm, root, blob, &flag)) return broken("the initial adapter could not be broadcast: " + comm.last_error());
        if (flag < 0) return done(TP_TRAIN_REFUSED, std::string(blob.begin(), blob.end()));
        if (flag == 1) {
            have_init = true;
            if (!root && !init_decode(blob.data(), blob.size(), &init_full, &start_step)) return broken("a malformed initial adapter blob");
        }
        // the directory of a generic checkpoint: every rank restores its own state file from it
        std::vector<uint8_t> db(resume_dir.begin(), resume_dir.end()); int64_t df = resume_dir.empty() ? 0 : 1;
        if (!bcast_blob(comm, root, db, &df)) return broken("the checkpoint directory could not be broadcast: " + comm.last_error());
        if (df == 1) resume_dir.assign(db.begin(), db.end());
    }
    // the step count: rank 0's windows, everyone's epochs. The window count is derived on every rank from rank 0's control broadcasts, so tell them now.
    {
        int64_t nw[2] = { n_windows, n_eval };
        if (!comm.broadcast(nw, sizeof(nw))) return broken("the window count could not be broadcast: " + comm.last_error());
        n_windows = nw[0]; n_eval = nw[1];
    }
    const int64_t total_steps = (int64_t) job.epochs * n_windows;
    res.total_steps = total_steps;

    // ---- 3. setup: the adapter, the optimizer; every failure is a symmetric refusal ----
    lr_sched sched;
    sched.init(job, total_steps);
    layout_t layout;
    llama_adapter_lora * adapter = nullptr;
    std::string local_err;
    bool ok = true;
    try {
        if ((int64_t) llama_n_ctx(ctx) < n_ctx) throw std::runtime_error("the context holds " + std::to_string(llama_n_ctx(ctx)) + " tokens, fewer than the " + std::to_string(n_ctx) + " of a training window (start every rank with -c " + std::to_string(n_ctx) + ")");
        if ((int64_t) llama_n_ubatch(ctx) < n_ctx) throw std::runtime_error("the micro-batch holds " + std::to_string(llama_n_ubatch(ctx)) + " tokens, fewer than the " + std::to_string(n_ctx) + " of a training window: the DeepSeek V4 training graph has no ring state, a window must be one micro-batch (start every rank with -ub " + std::to_string(n_ctx) + ")");
        if (model->arch != LLM_ARCH_DEEPSEEK4) throw std::runtime_error("tensor-parallel training is implemented for deepseek4 only");
        std::vector<const char *> tp;
        const std::vector<std::string> & targets = job.targets.empty() ? tp_train_default_targets() : job.targets;
        for (const auto & t : targets) tp.push_back(t.c_str());
        // A model with GPU layers needs its adapter in device memory too: a host adapter makes every LoRA input of the training graph a cross-backend copy, and one scheduler
        // split then holds more than GGML_SCHED_MAX_SPLIT_INPUTS of them (an abort; the server and the DS4 tests place the adapter on the device for the same reason).
        ggml_backend_buffer_type_t lora_buft = nullptr;
        if (model->n_gpu_layers() > 0 && !model->devices.empty()) lora_buft = ggml_backend_dev_buffer_type(model->devices[0].dev);
        llama_adapter_lora_set_train_dtype((ggml_type) job.adapter_dtype);
        adapter = llama_adapter_lora_create(model, job.lora_rank, job.lora_alpha > 0 ? job.lora_alpha : (float) job.lora_rank, tp.data(), (int) tp.size(), lora_buft);
        if (!adapter) throw std::runtime_error("cannot create the LoRA adapter (rank " + std::to_string(job.lora_rank) + ")");
        guard.adapter = adapter;
    } catch (const std::exception & e) { ok = false; local_err = e.what(); }
    std::vector<int> bad;
    if (!vote(comm, ok, &bad)) return broken("setup vote failed: " + comm.last_error());
    if (!bad.empty()) return done(TP_TRAIN_REFUSED, "setup failed on rank " + ranks_str(bad) + (local_err.empty() ? std::string() : ": " + local_err));
    if (hooks && hooks->test_hook) hooks->test_hook(me, -1, "setup");
    if (!build_layout(comm, adapter, &layout)) return broken("the shard layout could not be agreed: " + comm.last_error());

    ok = true;
    try {
        if (have_init && job.gen_new == 0) {   // the generation phase starts from the base model and loads the adapter after the base pass
            std::string why;
            if (!scatter_full(init_full, adapter, layout, &why)) throw std::runtime_error(why);
        }
        // the context member, not the public call: the public call is refused on a rank 0 under the command layer (a rank-0-only change would desync a decode). Here every rank
        // attaches (and later detaches) the same adapter inside one lockstep command, and nothing decodes in between.
        float scale = 1.0f;
        ctx->set_adapters_lora(&adapter, 1, &scale);
        llama_opt_params p{};
        p.n_ctx_train = (uint32_t) n_ctx;
        p.param_filter = no_base_params;
        p.get_opt_pars = sched_pars; p.get_opt_pars_ud = &sched;
        p.optimizer_type = (ggml_opt_optimizer_type) job.optimizer;
        p.gradient_checkpointing = false;
        p.max_grad_norm = job.max_grad_norm;
        p.master_weights = (ggml_opt_master_weights) job.master_weights;
        p.sr_seed = job.sr_seed;
        p.q8_block = job.q8_block;
        p.resqadam_rank = job.resqadam_rank;
        p.cautious = job.cautious;
        p.train_low_precision = job.adapter_dtype != GGML_TYPE_F32;
        p.cautious = job.cautious;
        llama_opt_init(ctx, model, p);
        guard.opt = true;
        if (!resume_dir.empty()) {   // this rank's own tensors and optimizer state, exactly as they were (the full adapter above was only the way in)
            std::string why;
            char fn[64]; snprintf(fn, sizeof fn, "/state-rank%04d.sckp", me);
            sckp_file_reader rf;
            std::vector<ggml_tensor *> loc((size_t) llama_opt_trainables(ctx, nullptr, 0));
            llama_opt_trainables(ctx, loc.data(), (int) loc.size());
            if (!rf.open(resume_dir + fn, &why) || !state_read_local(rf, loc, &why) || !sckp_read_opt_state(rf, llama_opt_get_context(ctx), &why))
                throw std::runtime_error("this rank cannot restore its state from " + resume_dir + ": " + why);
        }
    } catch (const std::exception & e) { ok = false; local_err = e.what(); }
    if (!vote(comm, ok, &bad)) return broken("setup vote failed: " + comm.last_error());
    if (!bad.empty()) return done(TP_TRAIN_REFUSED, "setup failed on rank " + ranks_str(bad) + (local_err.empty() ? std::string() : ": " + local_err));
    if (start_step < 0 || start_step > total_steps) return done(TP_TRAIN_REFUSED, "the checkpoint is at step " + std::to_string(start_step) + ", beyond the " + std::to_string(total_steps) + " steps of this job");

    // ---- 4. the steps ----
    const size_t ctl_bytes = 24 + (size_t) (n_ctx + 1) * sizeof(int32_t);
    std::vector<uint8_t> ctl(ctl_bytes);
    std::vector<int32_t> win((size_t) n_ctx + 1);
    const std::string ckpt_path = !job.ckpt_path.empty() ? job.ckpt_path : (!job.out_path.empty() ? job.out_path + ".ckpt" : std::string());
    bool bad_loss = false;
    int64_t step = start_step;
    int32_t final_status = TP_TRAIN_OK;
    std::string final_why;
    const std::string arch = model->arch_name();

    auto export_now = [&](int64_t at_step, bool write_ckpt, bool write_out, bool write_state, std::string * why) -> bool {   // collective; false = failed (communicator broken or a write failed on rank 0)
        if (hooks && hooks->test_adapter) hooks->test_adapter(me, adapter);
        tp_full_lora full;
        if (!gather_full(comm, adapter, layout, adapter->alpha, at_step, &full)) { *why = "the adapter gather failed: " + comm.last_error(); return false; }
        std::string rwhy;
        if (!replicas_identical(comm, adapter, layout, &rwhy)) { *why = rwhy; return false; }
        const bool with_state = write_state && state_on;
        if (with_state) {   // collective: every rank writes its own file; the coordinator publishes the checkpoint with the manifest last
            ggml_opt_context_t oc = llama_opt_get_context(ctx);
            std::vector<ggml_tensor *> loc((size_t) llama_opt_trainables(ctx, nullptr, 0));
            llama_opt_trainables(ctx, loc.data(), (int) loc.size());
            sckp_dist_save_args da;
            da.root = job.state_dir; da.keep_last = job.state_keep_last; da.step = at_step; da.generation = job.generation;
            if (hooks && hooks->is_pinned) da.is_pinned = hooks->is_pinned;
            if (hooks && hooks->ckpt_hook) da.hook = hooks->ckpt_hook;
            // TEST ONLY: LLAMA_TEST_KILL_CKPT=<rank>:<phase>:<step> kills that rank dead (_exit) at that phase of that step's checkpoint (the worker processes have no hooks)
            if (const char * k = getenv("LLAMA_TEST_KILL_CKPT")) {
                int kr = -1, ks = -1; char kp[32] = {};
                if (sscanf(k, "%d:%31[^:]:%d", &kr, kp, &ks) == 3 && kr == me && ks == (int) at_step) {
                    const std::string phase = kp;
                    auto prev = da.hook;
                    da.hook = [phase, prev](int r, const char * ph) { if (phase == ph) _exit(9); return prev ? prev(r, ph) : true; };
                }
            }
            if (root) da.id = state_identity(*root_job, comm.n_ranks(), arch);   // only the coordinator writes the manifest (only it holds the corpus the identity hashes)
            da.meta = { { "alpha", std::to_string((double) adapter->alpha) }, { "epoch", std::to_string(n_windows > 0 ? at_step / n_windows : 0) }, { "windows", std::to_string(n_windows) } };
            da.write_rank = [&](int rank, sckp_file_writer & w, std::string * e) {
                if (rank == 0 && !state_add_lora(w, "param.", full, e)) return false;
                return state_add_local(w, loc, e) && sckp_write_opt_state(w, oc, e);
            };
            std::string dir, serr;
            if (!sckp_dist_save(sckp_dist_group_tp(comm), da, &dir, &serr)) { *why = serr; return false; }
            if (root && hooks && hooks->on_state_saved) hooks->on_state_saved(dir);
        }
        if (root) {
            std::string err;
            if (write_ckpt && !ckpt_path.empty()) {
                if (!tp_full_lora_write(ckpt_path, arch, full, &err)) { *why = err; return false; }
                res.ckpt_path = ckpt_path;
                if (hooks && hooks->on_checkpoint) hooks->on_checkpoint(ckpt_path);
            }
            if (write_out && !job.out_path.empty()) {
                if (!tp_full_lora_write(job.out_path, arch, full, &err)) { *why = err; return false; }
                res.out_path = job.out_path;
            }
            res.adapter_crc = tp_full_lora_crc(full);
        }
        return true;
    };

    // One forward-only pass over the window in `win` (n_ctx + 1 tokens; the labels are the window shifted by one): the mean cross-entropy and, when asked, the greedy
    // prediction at every position. Collective: every rank calls it with the same window.
    auto forward_window = [&](const char * what, int64_t at_step, double * loss, std::vector<int32_t> * pred, std::string * why) -> bool {
        ggml_opt_dataset_t ds = ggml_opt_dataset_init(GGML_TYPE_I32, GGML_TYPE_I32, n_ctx, n_ctx, 1, 1);
        memcpy(ggml_opt_dataset_data(ds)->data, win.data(), (size_t) n_ctx * 4);
        memcpy(ggml_opt_dataset_labels(ds)->data, win.data() + 1, (size_t) n_ctx * 4);
        ggml_opt_result_t rt = ggml_opt_result_init(), re = ggml_opt_result_init();
        std::string err;
        try {
            llama_opt_epoch(ctx, ds, rt, re, 0, nullptr, nullptr);   // idata_split 0: the one datapoint is an evaluation datapoint
        } catch (const std::exception & e) { err = e.what(); }
        double l = 0, unc = 0;
        ggml_opt_result_loss(re, &l, &unc);
        if (pred) { pred->assign((size_t) n_ctx, -1); int64_t nd = 0; ggml_opt_result_ndata(re, &nd); if (nd == n_ctx) ggml_opt_result_pred(re, pred->data()); }
        ggml_opt_result_free(rt); ggml_opt_result_free(re);
        ggml_opt_dataset_free(ds);
        if (st->failed.load()) { *why = std::string(what) + " at step " + std::to_string(at_step) + ": " + st->error(); return false; }
        if (!err.empty() || ggml_opt_last_compute_status(llama_opt_get_context(ctx)) != GGML_STATUS_SUCCESS) { *why = std::string(what) + " at step " + std::to_string(at_step) + ": the compute failed" + (err.empty() ? std::string() : ": " + err); return false; }
        *loss = l;
        return true;
    };

    // held-out loss: every rank runs the same forward-only passes (the collectives of the forward graph need all of them). Rank 0 sends each window in a CTL_EVAL control
    // word; the loss is the mean over the windows (all of the same length), identical on every rank because the logits are.
    auto run_eval = [&](int64_t at_step, std::string * why) -> bool {
        if (n_eval <= 0) return true;
        double sum = 0;
        for (int64_t k = 0; k < n_eval; ++k) {
            memset(ctl.data(), 0, ctl.size());
            if (root) {
                const uint32_t magic = CTL_MAGIC, cmd = CTL_EVAL;
                memcpy(ctl.data(), &magic, 4); memcpy(ctl.data() + 4, &cmd, 4); memcpy(ctl.data() + 8, &at_step, 8);
                memcpy(ctl.data() + 24, root_job->tokens.data() + (size_t) (eval_idx[(size_t) k] * stride), (size_t) (n_ctx + 1) * sizeof(int32_t));
            }
            if (!comm.broadcast(ctl.data(), ctl.size())) { *why = "lost the group in the evaluation at step " + std::to_string(at_step) + ": " + comm.last_error(); return false; }
            uint32_t magic = 0, cmd = 0; int64_t s = -1;
            memcpy(&magic, ctl.data(), 4); memcpy(&cmd, ctl.data() + 4, 4); memcpy(&s, ctl.data() + 8, 8);
            if (magic != CTL_MAGIC || cmd != CTL_EVAL || s != at_step) { *why = "out of step in the evaluation: rank 0 is at step " + std::to_string(s) + " (command " + std::to_string(cmd) + "), this rank at " + std::to_string(at_step); return false; }
            memcpy(win.data(), ctl.data() + 24, (size_t) (n_ctx + 1) * sizeof(int32_t));
            double l = 0;
            if (!forward_window("evaluation", at_step, &l, nullptr, why)) return false;
            sum += l;
        }
        const double mean = sum / (double) n_eval;
        if (root) {
            res.evals.emplace_back(at_step, mean);
            if (hooks && hooks->on_eval) hooks->on_eval(at_step, mean, (int) n_eval);
        }
        return true;
    };

    // The generation phase. Rank 0 drives a sequence of forward passes (CTL_GEN: a window; CTL_GEN_DONE ends the pass of one condition), the other ranks follow. `script` is rank 0's
    // body: it calls `fwd(window, &loss, &pred)` as often as it likes. A window shorter than n_ctx + 1 is padded with token 0; the model is causal, so the padding after the last
    // real token does not change the predictions before it.
    int64_t gen_seq = 0;
    auto gen_pass = [&](const std::function<bool(const std::function<bool(const std::vector<int32_t> &, double *, std::vector<int32_t> *)> &, std::string *)> & script, std::string * why) -> bool {
        if (root) {
            auto fwd = [&](const std::vector<int32_t> & w, double * loss, std::vector<int32_t> * pred) -> bool {
                memset(ctl.data(), 0, ctl.size());
                const uint32_t magic = CTL_MAGIC, cmd = CTL_GEN;
                const int64_t s = gen_seq++;
                memcpy(ctl.data(), &magic, 4); memcpy(ctl.data() + 4, &cmd, 4); memcpy(ctl.data() + 8, &s, 8);
                std::vector<int32_t> padded(w);
                padded.resize((size_t) n_ctx + 1, 0);
                memcpy(ctl.data() + 24, padded.data(), (size_t) (n_ctx + 1) * sizeof(int32_t));
                if (!comm.broadcast(ctl.data(), ctl.size())) { *why = "lost the group in the generation phase: " + comm.last_error(); return false; }
                memcpy(win.data(), padded.data(), (size_t) (n_ctx + 1) * sizeof(int32_t));
                return forward_window("generation", s, loss, pred, why);
            };
            const bool ok_script = script(fwd, why);
            memset(ctl.data(), 0, ctl.size());
            const uint32_t magic = CTL_MAGIC, cmd = CTL_GEN_DONE;
            const int64_t s = gen_seq++;
            memcpy(ctl.data(), &magic, 4); memcpy(ctl.data() + 4, &cmd, 4); memcpy(ctl.data() + 8, &s, 8);
            const bool sent = comm.broadcast(ctl.data(), ctl.size());   // always sent, also after a failed script, so no peer is left waiting in its loop
            if (!ok_script) return false;                               // the script's own error is in *why
            if (!sent) { *why = "lost the group ending a generation pass: " + comm.last_error(); return false; }
            return true;
        }
        for (;;) {
            memset(ctl.data(), 0, ctl.size());
            if (!comm.broadcast(ctl.data(), ctl.size())) { *why = "lost the group in the generation phase: " + comm.last_error(); return false; }
            uint32_t magic = 0, cmd = 0; int64_t s = -1;
            memcpy(&magic, ctl.data(), 4); memcpy(&cmd, ctl.data() + 4, 4); memcpy(&s, ctl.data() + 8, 8);
            if (magic != CTL_MAGIC || s != gen_seq) { *why = "out of step in the generation phase: rank 0 is at " + std::to_string(s) + ", this rank at " + std::to_string(gen_seq); return false; }
            ++gen_seq;
            if (cmd == CTL_GEN_DONE) return true;
            if (cmd != CTL_GEN) { *why = "unknown control command " + std::to_string(cmd) + " in the generation phase"; return false; }
            memcpy(win.data(), ctl.data() + 24, (size_t) (n_ctx + 1) * sizeof(int32_t));
            double l = 0;
            if (!forward_window("generation", s, &l, nullptr, why)) return false;
        }
    };
    if (job.gen_new > 0) {
        std::vector<tp_gen_item> items;
        if (root) {
            if (root_job->gen_cont > n_eval) return broken("gen_cont is " + std::to_string(root_job->gen_cont) + " but only " + std::to_string(n_eval) + " held-out windows exist");
            for (int64_t k = 0; k < root_job->gen_cont; ++k) {
                tp_gen_item it;
                const int32_t * w = root_job->tokens.data() + (size_t) (eval_idx[(size_t) k] * stride);
                it.prompt.assign(w, w + root_job->gen_prefix);
                it.reference.assign(w + root_job->gen_prefix, w + root_job->gen_prefix + job.gen_new);
                items.push_back(std::move(it));
            }
            for (const auto & p : root_job->gen_prompts) {
                if (p.empty() || (int64_t) p.size() + job.gen_new > n_ctx) return broken("a generation prompt of " + std::to_string(p.size()) + " tokens does not fit with " + std::to_string(job.gen_new) + " new tokens in the window of " + std::to_string(n_ctx));
                tp_gen_item it; it.prompt = p; items.push_back(std::move(it));
            }
            res.gen.items = items;
        }
        for (int cond = 0; cond < 2; ++cond) {
            if (cond == 1) {   // the adapter: load it now (the base pass ran with the fresh adapter, B = 0, which adds exactly nothing)
                std::string why;
                bool ok_load = true;
                try { if (!scatter_full(init_full, adapter, layout, &why)) ok_load = false; } catch (const std::exception & e) { why = e.what(); ok_load = false; }
                if (!vote(comm, ok_load, &bad)) return broken("adapter load vote failed: " + comm.last_error());
                if (!bad.empty()) return broken("the adapter could not be loaded on rank " + ranks_str(bad) + (why.empty() ? std::string() : ": " + why));
            }
            std::string why;
            const bool ok_pass = gen_pass([&](const std::function<bool(const std::vector<int32_t> &, double *, std::vector<int32_t> *)> & fwd, std::string * w_why) -> bool {
                for (int64_t k = 0; k < n_eval; ++k) {   // the held-out windows, one by one
                    std::vector<int32_t> w(root_job->tokens.begin() + (eval_idx[(size_t) k] * stride), root_job->tokens.begin() + (eval_idx[(size_t) k] * stride) + n_ctx + 1);
                    double l = 0; std::vector<int32_t> pr;
                    if (!fwd(w, &l, &pr)) return false;
                    int64_t hit = 0;
                    for (int64_t t = 0; t < n_ctx; ++t) hit += pr[(size_t) t] == w[(size_t) t + 1];
                    res.gen.win_loss[cond].push_back(l);
                    res.gen.win_acc[cond].push_back((double) hit / (double) n_ctx);
                    fprintf(stderr, "[gen] cond %d window %lld loss %.4f top1 %.3f\n", cond, (long long) k, l, (double) hit / (double) n_ctx);
                }
                for (size_t i = 0; i < res.gen.items.size(); ++i) {   // greedy generation: the argmax at the last real position is the next token
                    std::vector<int32_t> seq = res.gen.items[i].prompt;
                    for (int32_t g = 0; g < job.gen_new; ++g) {
                        double l = 0; std::vector<int32_t> pr;
                        if (!fwd(seq, &l, &pr)) return false;
                        const int32_t nt = pr[seq.size() - 1];
                        if (nt < 0) { *w_why = "no prediction came back"; return false; }
                        seq.push_back(nt);
                        res.gen.items[i].out[cond].push_back(nt);
                    }
                    fprintf(stderr, "[gen] cond %d prompt %zu done\n", cond, i);
                }
                return true;
            }, &why);
            if (!ok_pass) return broken("generation phase (condition " + std::to_string(cond) + "): " + why);
        }
        if (job.gen_only) return done(TP_TRAIN_OK, "");
    }
    if (n_eval > 0) {
        std::string why;
        if (!run_eval(start_step, &why)) return broken(why);
    }

    std::vector<int64_t> order;   // rank 0: the window order of the current epoch
    for (;; ++step) {
        // control + the window: rank 0 decides, everyone follows
        {
            uint32_t cmd = CTL_RUN;
            if (root) {
                if (step >= total_steps) cmd = bad_loss ? CTL_STOP_NONFINITE : CTL_END;
                else if (bad_loss) cmd = CTL_STOP_NONFINITE;
                else if (hooks && hooks->should_cancel && hooks->should_cancel()) cmd = CTL_CANCEL;
                memset(ctl.data(), 0, ctl.size());
                const uint32_t magic = CTL_MAGIC;
                memcpy(ctl.data(), &magic, 4);
                memcpy(ctl.data() + 4, &cmd, 4);
                const int64_t s = step;
                memcpy(ctl.data() + 8, &s, 8);
                if (cmd == CTL_RUN) {
                    const int64_t g = step;
                    if (g % n_windows == 0 || order.empty()) order = tp_window_order(n_windows, root_job->window_seed, g / n_windows);
                    const int64_t w = order[(size_t) (g % n_windows)];
                    memcpy(win.data(), root_job->tokens.data() + (size_t) (w * stride), (size_t) (n_ctx + 1) * sizeof(int32_t));
                    memcpy(ctl.data() + 24, win.data(), (size_t) (n_ctx + 1) * sizeof(int32_t));
                }
            }
            if (!comm.broadcast(ctl.data(), ctl.size())) return broken("lost the group at step " + std::to_string(step) + ": " + comm.last_error());
            uint32_t magic = 0; int64_t s = -1;
            memcpy(&magic, ctl.data(), 4); memcpy(&cmd, ctl.data() + 4, 4); memcpy(&s, ctl.data() + 8, 8);
            if (magic != CTL_MAGIC || s != step) return broken("out of step: rank 0 is at step " + std::to_string(s) + ", this rank at " + std::to_string(step));
            if (cmd == CTL_END) break;
            if (cmd == CTL_CANCEL) { final_status = TP_TRAIN_CANCELLED; break; }
            if (cmd == CTL_STOP_NONFINITE) { final_status = TP_TRAIN_NONFINITE; final_why = "the loss became non-finite before step " + std::to_string(step); break; }
            if (cmd != CTL_RUN) return broken("unknown control command " + std::to_string(cmd));
            memcpy(win.data(), ctl.data() + 24, (size_t) (n_ctx + 1) * sizeof(int32_t));
        }
        if (hooks && hooks->test_hook) hooks->test_hook(me, step, "step_begin");

        // one optimizer step on one window: the whole window is one micro-batch (n_ubatch == n_ctx is required), so one epoch over a 1-window dataset is exactly one step
        sched.epoch = (int) (step / n_windows);
        sched.step  = step;
        ggml_opt_dataset_t ds = ggml_opt_dataset_init(GGML_TYPE_I32, GGML_TYPE_I32, n_ctx, n_ctx, 1, 1);
        memcpy(ggml_opt_dataset_data(ds)->data, win.data(), (size_t) n_ctx * 4);
        memcpy(ggml_opt_dataset_labels(ds)->data, win.data() + 1, (size_t) n_ctx * 4);
        ggml_opt_result_t rt = ggml_opt_result_init(), re = ggml_opt_result_init();
        std::string err;
        try {
            llama_opt_epoch(ctx, ds, rt, re, 1, nullptr, nullptr);
        } catch (const std::exception & e) { err = e.what(); }
        const bool compute_ok = err.empty() && ggml_opt_last_compute_status(llama_opt_get_context(ctx)) == GGML_STATUS_SUCCESS;
        double loss = 0, unc = 0;
        ggml_opt_result_loss(rt, &loss, &unc);
        ggml_opt_result_free(rt); ggml_opt_result_free(re);
        ggml_opt_dataset_free(ds);
        if (st->failed.load()) return broken("step " + std::to_string(step) + ": " + st->error());
        if (!compute_ok) return broken("step " + std::to_string(step) + ": the compute failed" + (err.empty() ? std::string() : ": " + err));
        std::string nf;
        if (st->take_nonfinite(&nf)) { comm.clear_overflow(); bad_loss = true; loss = NAN; }
        if (!std::isfinite(loss)) bad_loss = true;
        res.steps_done = step + 1;
        res.last_loss  = loss;
        if (root && hooks && hooks->on_step) {
            tp_train_progress pr;
            pr.step = step + 1; pr.total_steps = total_steps; pr.epoch = sched.epoch; pr.loss = loss; pr.lr = sched.lr();
            pr.grad_norm = ggml_opt_grad_norm(llama_opt_get_context(ctx));
            hooks->on_step(pr);
        }
        if (hooks && hooks->test_hook) hooks->test_hook(me, step, "step_end");
        if (job.ckpt_every > 0 && (step + 1) % job.ckpt_every == 0 && step + 1 < total_steps && !bad_loss) {
            std::string why;
            if (!export_now(step + 1, true, false, true, &why)) return broken("checkpoint at step " + std::to_string(step + 1) + ": " + why);
        }
        if (n_eval > 0 && job.eval_every > 0 && (step + 1) % job.eval_every == 0 && step + 1 < total_steps && !bad_loss) {
            std::string why;
            if (!run_eval(step + 1, &why)) return broken(why);
        }
    }
    if (n_eval > 0 && (final_status == TP_TRAIN_OK || final_status == TP_TRAIN_CANCELLED) && step > start_step) {   // also after a cancel: the exported adapter is the one measured
        std::string why;
        if (!run_eval(step, &why)) return broken(why);
    }

    // ---- 5. the end: the final export (also after a cancel: nothing computed is lost) ----
    if (final_status == TP_TRAIN_OK || final_status == TP_TRAIN_CANCELLED) {
        std::string why;
        if (!export_now(step, job.ckpt_every > 0 || final_status == TP_TRAIN_CANCELLED, true, true, &why)) return broken("final export: " + why);
    }
    return done(final_status, final_why);
}

bool llama_adapter_lora_load_values(struct llama_adapter_lora * adapter, const char * path, char * err, size_t err_size) {
    auto fail = [&](const std::string & m) { if (err && err_size) snprintf(err, err_size, "%s", m.c_str()); return false; };
    if (!adapter || !path) return fail("no adapter / path");
    tp_full_lora full;
    std::string e;
    if (!tp_full_lora_read(path, &full, &e)) return fail(e);
    std::map<std::string, const std::pair<tp_full_tensor, tp_full_tensor> *> by_name;
    for (const auto & kv : full.ab) by_name[kv.first] = &kv.second;
    for (auto & kv : adapter->ab_map) {
        const auto it = by_name.find(kv.first);
        if (it == by_name.end()) return fail(std::string(path) + " has no tensor " + kv.first);
        const tp_full_tensor & fa = it->second->first;
        const tp_full_tensor & fb = it->second->second;
        if (fa.ne0 != kv.second.a->ne[0] || fa.ne1 != kv.second.a->ne[1] || fb.ne0 != kv.second.b->ne[0] || fb.ne1 != kv.second.b->ne[1])
            return fail(std::string(path) + ": tensor " + kv.first + " has another shape than this adapter (other rank or model?)");
    }
    for (auto & kv : adapter->ab_map) {
        const auto & p = *by_name[kv.first];
        ggml_backend_tensor_set(kv.second.a, p.first.v.data(), 0, p.first.v.size() * sizeof(float));
        ggml_backend_tensor_set(kv.second.b, p.second.v.data(), 0, p.second.v.size() * sizeof(float));
    }
    return true;
}
