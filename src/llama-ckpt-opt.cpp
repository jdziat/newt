#include "llama-ckpt-opt.h"
#include "llama-hash.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cstring>
#include <set>

static std::vector<int64_t> shape_of(const ggml_tensor * t) { return std::vector<int64_t>(t->ne, t->ne + ggml_n_dims(t)); }

bool sckp_write_params(sckp_file_writer & w, const std::vector<ggml_tensor *> & params, std::string * err) {
    std::set<std::string> seen;
    for (const ggml_tensor * t : params) {
        const std::string nm = ggml_get_name(t);
        if (nm.empty()) { if (err) *err = "a trainable tensor has no name; it cannot be checkpointed"; return false; }
        if (!seen.insert(nm).second) { if (err) *err = "two trainable tensors are named '" + nm + "'; checkpoint entries are keyed by name"; return false; }
        std::vector<uint8_t> buf(ggml_nbytes(t));
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
        if (!w.add("param." + nm, ggml_type_name(t->type), shape_of(t), buf.data(), buf.size(), err)) return false;
    }
    return true;
}

bool sckp_read_params(sckp_file_reader & r, const std::vector<ggml_tensor *> & params, std::string * err) {
    for (ggml_tensor * t : params) {
        const std::string nm = ggml_get_name(t);
        const sckp_entry * e = r.find("param." + nm);
        if (!e) { if (err) *err = "the checkpoint has no trainable tensor '" + nm + "'"; return false; }
        if (e->dtype != ggml_type_name(t->type)) { if (err) *err = "tensor '" + nm + "' is " + e->dtype + " in the checkpoint, " + ggml_type_name(t->type) + " here"; return false; }
        if (e->shape != shape_of(t) || e->nbytes != ggml_nbytes(t)) { if (err) *err = "tensor '" + nm + "' has a different shape in the checkpoint"; return false; }
        std::vector<uint8_t> buf((size_t) e->nbytes);
        if (!r.read(*e, buf.data(), buf.size(), err)) return false;
        ggml_backend_tensor_set(t, buf.data(), 0, buf.size());
    }
    return true;
}

bool sckp_write_opt_state(sckp_file_writer & w, ggml_opt_context_t opt, std::string * err) {
    const int n = ggml_opt_state_named_count(opt);
    for (int i = 0; i < n; ++i) {
        char name[512]; ggml_tensor * t = nullptr;
        if (!ggml_opt_state_named_get(opt, i, name, sizeof name, &t)) { if (err) *err = "optimizer state " + std::to_string(i) + " is not allocated yet"; return false; }
        std::vector<uint8_t> buf(ggml_nbytes(t));
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
        if (!w.add(std::string("opt.") + name, ggml_type_name(t->type), shape_of(t), buf.data(), buf.size(), err)) return false;
    }
    const int64_t it = ggml_opt_get_iter(opt);
    if (!w.add("opt.iter", "i64", {}, &it, sizeof it, err)) return false;
    std::string rng(ggml_opt_state_serialize_rng(opt, nullptr, 0), '\0');
    ggml_opt_state_serialize_rng(opt, &rng[0], rng.size());
    return w.add_blob("opt.rng", rng, err);
}

bool sckp_read_opt_state(sckp_file_reader & r, ggml_opt_context_t opt, std::string * err) {
    for (const sckp_entry & e : r.entries()) {
        if (e.name.compare(0, 4, "opt.") != 0) continue;
        if (e.name == "opt.iter") {
            int64_t it = 0;
            if (e.nbytes != 8 || !r.read(e, &it, 8, err)) { if (err && err->empty()) *err = "opt.iter is malformed"; return false; }
            ggml_opt_state_set_iter(opt, it);
        } else if (e.name == "opt.rng") {
            std::string s;
            if (!r.read_blob(e.name, &s, err)) return false;
            if (!ggml_opt_state_restore_rng(opt, s.data(), s.size())) { if (err) *err = "opt.rng is not a valid generator state"; return false; }
        } else {
            std::vector<uint8_t> buf((size_t) e.nbytes);
            if (!r.read(e, buf.data(), buf.size(), err)) return false;
            ggml_opt_state_set(opt, e.name.c_str() + 4, buf.data(), buf.size());
        }
    }
    return true;
}

std::string sckp_model_id(const std::vector<ggml_tensor *> & params, int64_t ep_experts) {
    std::vector<std::string> v;
    for (const ggml_tensor * t : params) {
        std::string s = std::string(ggml_get_name(t)) + ":" + ggml_type_name(t->type);
        const bool ep_stack = ep_experts > 0 && std::string(ggml_get_name(t)).find("_exps.weight") != std::string::npos;
        for (int d = 0; d < ggml_n_dims(t); ++d) s += ":" + std::to_string(ep_stack && d == 2 ? ep_experts : t->ne[d]);
        v.push_back(s);
    }
    std::sort(v.begin(), v.end());
    std::string all;
    for (auto & s : v) all += s + "\n";
    return sal_sha256_hex(all);
}
