#pragma once
// LLAMA_DSV4_DUMP_LAYERS: debug dump of the DeepSeek V4 per-layer residual stream (and the routed expert ids) from the real decode path.
//
//   LLAMA_DSV4_DUMP_LAYERS = all | <list of LOADED layer indices: 0,3,5-7>
//   LLAMA_DSV4_DUMP_DIR    = directory (created if missing; required: without it the dump stays off and one line is logged)
//
// The environment is read when a graph is BUILT (dsv4_dump_config_from_env), never per token: with the variable unset the graph has no extra node and the
// decode path has no extra branch beyond `if (!res->t_dsv4_dump.empty())`. The dump tensors are graph outputs read after the ubatch has computed; they
// are views of values the graph computes anyway, so the numerics are untouched (a test compares the logits with and without the dump).
//
// Files in DIR (the loaded layer j came from checkpoint layer o = hparams.dsv4_original_layer(j): the identity unless the GGUF is a `convert --layers` subset):
//   layer_<o:03d>.f32          float32, [n_tokens][hc][n_embd] C order (ggml ne = [n_embd, hc, n_tokens]): the stream after the layer's second hc_post
//   layer_<o:03d>.experts.i32  int32,   [n_tokens][n_expert_used] C order: the routed experts of the layer's MoE (best first; hash layers: the tid2eid row)
//   layer_<o:03d>.topk.i32     (ratio-4 layers only) int32, [n_tokens][topk_k] C order: the BUILD's indexer selection per query, best first; an entry index >= (pos + 1) / 4 is a
//                              masked slot (no complete entry), -1 = no selection (a ubatch without complete entries, or the row padding). topk_k = min(index_topk, entry capacity).
//                              Extra disk: topk_k x n_tokens x 4 bytes per ratio-4 layer (512 x 4616 x 4 = 9.5 MB). Costs nothing with the dump off: the tensor is the graph's own.
//   manifest.json              rewritten after every ubatch: format, dtype, layout, n_embd, hc, act_sim (resolved), topk_k, n_tokens, token ids, ubatches, per-layer files
// Disk guard: before every ubatch the free space of DIR's filesystem is read (statvfs; LLAMA_DSV4_DUMP_FREE_BYTES overrides the reading, for tests) and the
// dump is turned off, loudly (stderr + "failed" in manifest.json, which real_layer_diff.py refuses), when the free space after the estimated rest of the dump
// (layers x remaining positions of n_ctx x hc x n_embd x 4 bytes + 5 GiB margin) would drop below 20 GiB (LLAMA_DSV4_DUMP_MIN_FREE overrides it). A short
// write (disk full) does the same. Estimate for a run: n_layers_dumped x T x 4 x n_embd x 4 bytes (4608 tokens x 5 layers x 4096 = 1.5 GB).
// Appended per ubatch; a ubatch at position 0 starts a new dump; a ubatch at position p < n_tokens dumped so far truncates the files to p tokens (a
// rollback / re-decode); p > n_tokens (a gap) is refused with an error and the dump is turned off. Tensor-parallel graphs are never dumped.

#include "ggml.h"
#include "ggml-backend.h"

#include <sys/stat.h>
#include <filesystem>
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/statvfs.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

struct dsv4_dump_cfg {
    bool            on  = false;
    bool            all = false;
    std::set<int>   ids;
    std::string     dir;

    bool selected(int il) const { return on && (all || ids.count(il) > 0); }
};

// parse the value of LLAMA_DSV4_DUMP_LAYERS ("all" or "0,3,5-7"); ok = false for anything else
inline dsv4_dump_cfg dsv4_dump_parse(const char * spec, bool * ok = nullptr) {
    dsv4_dump_cfg c;
    if (ok) *ok = true;
    if (!spec || !*spec) return c;
    if (!strcmp(spec, "all")) { c.all = true; c.on = true; return c; }
    std::string s = spec;
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t e = s.find(',', pos);
        if (e == std::string::npos) e = s.size();
        const std::string item = s.substr(pos, e - pos);
        pos = e + 1;
        int lo = -1, hi = -1, n = 0;
        if (sscanf(item.c_str(), "%d-%d%n", &lo, &hi, &n) == 2 && (size_t) n == item.size() && lo >= 0 && hi >= lo) {
            for (int i = lo; i <= hi; ++i) c.ids.insert(i);
        } else if (sscanf(item.c_str(), "%d%n", &lo, &n) == 1 && (size_t) n == item.size() && lo >= 0) {
            c.ids.insert(lo);
        } else {
            if (ok) *ok = false;
            return dsv4_dump_cfg();
        }
    }
    c.on = !c.ids.empty();
    return c;
}

inline dsv4_dump_cfg dsv4_dump_config_from_env() {
    const char * spec = getenv("LLAMA_DSV4_DUMP_LAYERS");
    if (!spec || !*spec) return dsv4_dump_cfg();
    bool ok = true;
    dsv4_dump_cfg c = dsv4_dump_parse(spec, &ok);
    if (!ok) {
        fprintf(stderr, "llama: LLAMA_DSV4_DUMP_LAYERS=%s is not 'all' or a list like 0,3,5-7: dump off\n", spec);
        return dsv4_dump_cfg();
    }
    const char * dir = getenv("LLAMA_DSV4_DUMP_DIR");
    if (!dir || !*dir) {
        fprintf(stderr, "llama: LLAMA_DSV4_DUMP_LAYERS is set but LLAMA_DSV4_DUMP_DIR is not: dump off\n");
        return dsv4_dump_cfg();
    }
    c.dir = dir;
    return c;
}

// one tensor of a built graph the dump reads after compute. kind 0: residual stream F32 [n_embd, hc, T]; kind 1: expert ids I32 [n_used, T];
// kind 2 (ratio-4 layers): the indexer's selection I32 [k_u, T] (best first, entry indices; an index >= (pos + 1) / 4 is a masked slot), t == nullptr when the ubatch
// had no complete entry (rows of -1)
struct dsv4_dump_tensor {
    int           il   = 0;   // loaded layer index
    int           kind = 0;
    ggml_tensor * t    = nullptr;
    int64_t       k    = 0;       // kind 2 only: the constant row width of the file (a ubatch's tensor may be narrower: padded with -1)
};

// persistent state of the dump of one context (what has been written so far)
struct dsv4_dump_state {
    int64_t              n_tokens = 0;
    std::vector<int32_t> tokens;
    std::vector<std::pair<int64_t, int64_t>> ubatches;   // (pos0, n)
    bool                 dead = false;
};

inline std::string dsv4_dump_file(const std::string & dir, uint32_t orig, int kind) {
    char b[64];
    snprintf(b, sizeof b, kind == 0 ? "/layer_%03u.f32" : kind == 1 ? "/layer_%03u.experts.i32" : "/layer_%03u.topk.i32", orig);
    return dir + b;
}

// write the tensors of one finished ubatch. orig_of(il) = checkpoint layer of loaded layer il. get(t, buf, nbytes) copies a tensor's bytes to the host.
inline int64_t dsv4_dump_free_bytes(const std::string & dir) {
    if (const char * o = getenv("LLAMA_DSV4_DUMP_FREE_BYTES")) return (int64_t) strtoll(o, nullptr, 10);
#ifdef _WIN32
    (void) dir;
    return -1;
#else
    struct statvfs v;
    if (statvfs(dir.c_str(), &v) != 0) return -1;
    return (int64_t) v.f_bavail * (int64_t) v.f_frsize;
#endif
}

inline void dsv4_dump_mark_failed(dsv4_dump_state & st, const std::string & dir, const std::string & why) {
    st.dead = true;
    fprintf(stderr, "llama: dsv4 dump FAILED, dump turned off: %s\n", why.c_str());
    std::string esc;
    for (char c : why) esc += (c == '"' || c == '\\') ? '_' : c;
    const std::string mp = dir + "/manifest.json";
    if (FILE * f = fopen(mp.c_str(), "wb")) {
        fprintf(f, "{\"format\": \"llama-dsv4-dump-1\", \"failed\": \"%s\"}\n", esc.c_str());
        fclose(f);
    }
}

template <typename OrigOf, typename Get>
inline void dsv4_dump_write(dsv4_dump_state & st, const std::string & dir, int64_t n_embd, int64_t hc, int64_t pos0, int64_t n, const int32_t * tokens,
                            const std::vector<dsv4_dump_tensor> & items, OrigOf orig_of, Get get, int64_t n_ctx = 0, const std::string & act_sim = "") {
    if (st.dead) return;
    if (pos0 == 0) {
        st = dsv4_dump_state();
    }
    if (pos0 > st.n_tokens) {
        fprintf(stderr, "llama: dsv4 dump: ubatch at position %lld but only %lld tokens dumped so far: dump off\n", (long long) pos0, (long long) st.n_tokens);
        st.dead = true;
        return;
    }
#ifdef _WIN32
    _mkdir(dir.c_str());
#else
    mkdir(dir.c_str(), 0755);
#endif
    {
        std::set<int> layers;
        for (const auto & it : items) layers.insert(it.il);
        const int64_t rest = std::max<int64_t>(n_ctx - pos0, n);
        const int64_t est  = (int64_t) layers.size() * rest * hc * n_embd * 4 + ((int64_t) 5 << 30);
        const char * mf    = getenv("LLAMA_DSV4_DUMP_MIN_FREE");
        const int64_t min_free = mf ? (int64_t) strtoll(mf, nullptr, 10) : ((int64_t) 20 << 30);
        const int64_t free = dsv4_dump_free_bytes(dir);
        if (free < 0 || free - est < min_free) {
            char b[300];
            snprintf(b, sizeof b, "%s: %lld bytes free, the rest of the dump needs about %lld (%zu layers x %lld positions) and %lld must stay free",
                     dir.c_str(), (long long) free, (long long) est, layers.size(), (long long) rest, (long long) min_free);
            dsv4_dump_mark_failed(st, dir, b);
            return;
        }
    }
    const bool truncate_to_pos0 = pos0 < st.n_tokens;
    int64_t n_used = 0, topk_k = 0;
    std::set<int> topk_layers;
    std::vector<char> buf;
    for (const auto & it : items) {
        const uint32_t orig = (uint32_t) orig_of(it.il);
        const std::string path = dsv4_dump_file(dir, orig, it.kind);
        const size_t row = it.kind == 0 ? (size_t) (hc * n_embd) * 4 : it.kind == 2 ? (size_t) it.k * 4 : (size_t) it.t->ne[0] * 4;
        if (it.kind == 1) n_used = it.t->ne[0];
        if (it.kind == 2) topk_k = it.k;
        if (truncate_to_pos0 || pos0 == 0) {
            FILE * f = fopen(path.c_str(), pos0 == 0 ? "wb" : "ab");
            if (f) fclose(f);
            if (pos0 > 0) {
                std::error_code ec;
                std::filesystem::resize_file(path, (uintmax_t) (row * (size_t) pos0), ec);
                if (ec) {
                    fprintf(stderr, "llama: dsv4 dump: cannot truncate %s\n", path.c_str());
                }
            }
        }
        size_t nbytes;
        if (it.kind == 2) {
            topk_layers.insert(it.il);
            nbytes = row * (size_t) n;
            buf.assign(nbytes, 0);
            std::vector<int32_t> tmp;
            if (it.t) {
                GGML_ASSERT(it.t->ne[0] <= it.k && it.t->ne[1] == n && it.t->type == GGML_TYPE_I32);
                tmp.resize((size_t) ggml_nelements(it.t));
                get(it.t, tmp.data(), ggml_nbytes(it.t));
            }
            int32_t * o = (int32_t *) buf.data();
            for (int64_t r = 0; r < n; ++r) {
                for (int64_t c = 0; c < it.k; ++c) o[r * it.k + c] = it.t && c < it.t->ne[0] ? tmp[(size_t) (r * it.t->ne[0] + c)] : -1;
            }
        } else {
            nbytes = ggml_nbytes(it.t);
            buf.resize(nbytes);
            get(it.t, buf.data(), nbytes);
        }
        FILE * f = fopen(path.c_str(), "ab");
        if (!f) {
            dsv4_dump_mark_failed(st, dir, "cannot open " + path);
            return;
        }
        const size_t wrote = fwrite(buf.data(), 1, nbytes, f);
        const int cl = fclose(f);
        if (wrote != nbytes || cl != 0) {
            dsv4_dump_mark_failed(st, dir, "short write to " + path + " (disk full?)");
            return;
        }
    }
    st.tokens.resize((size_t) pos0);
    st.tokens.insert(st.tokens.end(), tokens, tokens + n);
    while (!st.ubatches.empty() && st.ubatches.back().first >= pos0) st.ubatches.pop_back();
    if (!st.ubatches.empty() && st.ubatches.back().first + st.ubatches.back().second > pos0) {
        st.ubatches.back().second = pos0 - st.ubatches.back().first;
    }
    st.ubatches.emplace_back(pos0, n);
    st.n_tokens = pos0 + n;

    std::string j = "{\n  \"format\": \"llama-dsv4-dump-1\",\n  \"dtype\": \"float32\",\n"
                    "  \"layout\": \"[n_tokens][hc][n_embd] C order (ggml ne = [n_embd, hc, n_tokens]); experts: int32 [n_tokens][n_expert_used]\",\n";
    j += "  \"n_embd\": " + std::to_string(n_embd) + ",\n  \"hc\": " + std::to_string(hc) + ",\n  \"n_expert_used\": " + std::to_string(n_used) + ",\n";
    // the RESOLVED activation-quantization simulation the graph was built with (none | fp8 | fp4 | fp8+fp4; never the raw environment string): the reference must run with the same
    j += "  \"act_sim\": \"" + act_sim + "\",\n  \"topk_k\": " + std::to_string(topk_k) + ",\n";
    j += "  \"n_tokens\": " + std::to_string(st.n_tokens) + ",\n  \"tokens\": [";
    for (size_t i = 0; i < st.tokens.size(); ++i) j += (i ? "," : "") + std::to_string(st.tokens[i]);
    j += "],\n  \"ubatches\": [";
    for (size_t i = 0; i < st.ubatches.size(); ++i) {
        j += std::string(i ? "," : "") + "[" + std::to_string(st.ubatches[i].first) + "," + std::to_string(st.ubatches[i].second) + "]";
    }
    j += "],\n  \"layers\": [";
    std::set<int> seen;
    bool first = true;
    for (const auto & it : items) {
        if (!seen.insert(it.il).second) continue;
        const uint32_t orig = (uint32_t) orig_of(it.il);
        char b[256];
        char tk[64] = "";
        if (topk_layers.count(it.il)) snprintf(tk, sizeof tk, ", \"topk\": \"layer_%03u.topk.i32\"", orig);
        snprintf(b, sizeof b, "%s\n    {\"index\": %d, \"original_id\": %u, \"residual\": \"layer_%03u.f32\", \"experts\": \"layer_%03u.experts.i32\"%s}",
                 first ? "" : ",", it.il, orig, orig, orig, tk);
        j += b;
        first = false;
    }
    j += "\n  ]\n}\n";
    const std::string mp = dir + "/manifest.json";
    if (FILE * f = fopen(mp.c_str(), "wb")) {
        fwrite(j.data(), 1, j.size(), f);
        fclose(f);
    }
}
