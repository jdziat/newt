// DeepSeek V4 Flash DSpark draft graphs (src/models/deepseek4-dspark.cpp) on the exact-weight control model dsv4-tiny-mtp-f32.gguf against tests/deepseek4/ref_layers.py
// RefDSpark (a port of the HF DSpark classes, itself checked against the real HF code in tests/deepseek4/test_dspark_ref.py). Fixtures: tests/deepseek4/make_dspark_fixtures.py.
// Needs DSV4_TEST_GGUF = the directory holding the GGUF AND dspark_fixtures.{json,bin}; prints SKIP without it. DSV4_TEST_ONLY=<substring> selects tests.
//
// What is checked, per case (context end position q, anchor token; q + 1 < window / = window / wrapped):
//   * the main graph's target hiddens (build_dsv4_dspark_hidden over layer_out) == the reference main_hidden
//   * ctx_update rows (any chunking) -> the stage rings == the reference rings; draft -> ids EXACT, biased logits, hidden, confidence, per-stage outputs
//   * mutations (wrong target layer, no Markov bias, wrong noise token, causal block, confidence on the normed hidden) are caught
//   * the activation simulation (fp8) ON, and the fusion kill switch LLAMA_DSV4_FUSED=0 gives the same draft
#include "llama.h"
#include "llama-model.h"
#include "models/models.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)

// the exact-weight control model vs the float32 reference: the logits / hidden of the draft agree to a few 1e-7 relative (reference f32 vs f64: <= 2e-6 by construction of the
// fixtures); measured C++ vs reference gaps (printed by every run): logits / hidden / stages 1e-7 .. 3e-7, confidence 4e-7, rings 7e-7; the tolerances are 7x the largest
static const double DRAFT_TOL = 5e-6;     // logits, hidden, stage outputs (max |diff| / max |ref|)
static const double CONF_TOL  = 5e-6;
static const double RING_TOL  = 5e-6;
static const double HID_TOL   = 1e-5;     // main hidden from the main graph (20 robust-prompt tokens: the model-graph tests' F32_TOL)
static const double MUT_MIN   = 1e-3;     // a mutated build must be at least this far from the reference

static void quiet_log(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr);
}

struct fixtures {
    nlohmann::json sc;
    std::vector<float> bin;
    std::map<std::string, std::pair<size_t, size_t>> at;
    std::vector<float> operator[](const std::string & n) const {
        auto it = at.find(n);
        if (it == at.end()) { fprintf(stderr, "missing fixture %s\n", n.c_str()); exit(1); }
        return std::vector<float>(bin.begin() + it->second.first, bin.begin() + it->second.first + it->second.second);
    }
    std::vector<int32_t> ints(const std::string & n) const { auto v = (*this)[n]; return std::vector<int32_t>(v.begin(), v.end()); }
    double scalar(const std::string & n) const { CHECK(sc.contains(n)); return sc[n].get<double>(); }
};

static fixtures load_fixtures(const std::string & dir) {
    fixtures f;
    std::ifstream js(dir + "/dspark_fixtures.json");
    CHECK(js.good());
    nlohmann::json j = nlohmann::json::parse(js);
    f.sc = j["scalars"];
    for (auto & [name, v] : j["tensors"].items()) {
        size_t n = 1;
        for (auto & d : v["shape"]) n *= (size_t) d.get<int64_t>();
        f.at[name] = { (size_t) v["offset"].get<int64_t>(), n };
    }
    std::ifstream bin(dir + "/dspark_fixtures.bin", std::ios::binary | std::ios::ate);
    CHECK(bin.good());
    const size_t bytes = (size_t) bin.tellg();
    f.bin.resize((bytes + 3) / 4);  // round up: read() below writes all `bytes` bytes
    bin.seekg(0);
    bin.read((char *) f.bin.data(), bytes);
    return f;
}

static double rel_diff(const std::vector<float> & a, const std::vector<float> & ref) {
    CHECK(a.size() == ref.size());
    double m = 0, r = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i])) return INFINITY;
        m = std::max(m, (double) std::fabs((double) a[i] - ref[i]));
        r = std::max(r, (double) std::fabs((double) ref[i]));
    }
    return r > 0 ? m / r : m;
}

static llama_model * load(const std::string & path) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode     = LLAMA_LOAD_MODE_NONE;
    llama_model * m = llama_model_load_from_file(path.c_str(), mp);
    CHECK(m != nullptr);
    return m;
}

static ggml_gallocr_t new_galloc(ggml_backend_t cpu) { return ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu)); }

// ---- the main model's target hiddens: build_dsv4_model_graph (layer_out) -> build_dsv4_dspark_hidden ----------------------------------------------------------------------
struct layer_states {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::vector<dsv4_attn_state> st;
};
static void zero_tensor(ggml_tensor * t) { std::vector<float> z(ggml_nelements(t), 0.0f); ggml_backend_tensor_set(t, z.data(), 0, z.size() * 4); }
static void states_init(layer_states & S, const llama_model & m, ggml_backend_t cpu, int64_t n_ctx) {
    const auto & hp = m.hparams;
    ggml_init_params rp = { ggml_tensor_overhead() * 16 * hp.n_layer(), nullptr, true };
    S.ctx = ggml_init(rp);
    S.st.assign(hp.n_layer(), dsv4_attn_state());
    for (uint32_t il = 0; il < hp.n_layer(); ++il) {
        auto & st = S.st[il];
        const int64_t hd = m.layers[il].dsv4.wkv->ne[1];
        const int64_t r = hp.compress_ratio(il);
        st.n_window = hp.dsv4_window;
        st.win_kv = ggml_new_tensor_2d(S.ctx, GGML_TYPE_F32, hd, st.n_window);
        st.n_topk = hp.index_topk;
        if (r) {
            const int64_t coff = r == 4 ? 2 : 1, n_max = n_ctx / r;
            st.comp.ratio = r; st.comp.head_dim = hd; st.comp.n_comp_max = n_max;
            st.comp.ring = ggml_new_tensor_2d(S.ctx, GGML_TYPE_F32, 2 * coff * hd, coff * r);
            st.comp.out  = ggml_new_tensor_2d(S.ctx, GGML_TYPE_F32, hd, n_max + 1);
            if (r == 4) {
                const int64_t id = hp.indexer_head_dim;
                st.idx.ratio = 4; st.idx.head_dim = id; st.idx.n_comp_max = n_max;
                st.idx.ring = ggml_new_tensor_2d(S.ctx, GGML_TYPE_F32, 2 * 2 * id, 2 * r);
                st.idx.out  = ggml_new_tensor_2d(S.ctx, GGML_TYPE_F32, id, n_max + 1);
            }
        }
    }
    S.buf = ggml_backend_alloc_ctx_tensors(S.ctx, cpu);
    CHECK(S.buf);
    for (auto & st : S.st) for (ggml_tensor * t : { st.win_kv, st.comp.ring, st.comp.out, st.idx.ring, st.idx.out }) if (t) zero_tensor(t);
}
static void states_free(layer_states & S) { ggml_backend_buffer_free(S.buf); ggml_free(S.ctx); }

struct ubatch_host { dsv4_attn_host_inputs hi; dsv4_comp_host_inputs ci; };
static void make_inputs(ggml_context * ctx0, dsv4_attn_state & st, int64_t win, int64_t ratio, int64_t n_ctx, int64_t pos0, int T, ubatch_host & ub) {
    ub.hi = dsv4_attn_make_inputs(win, pos0, T);
    st.pos      = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, T);
    st.neg_pos  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, T);
    st.mask     = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, win + T, T);
    st.ring_idx = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, std::min<int64_t>(T, win));
    std::vector<ggml_tensor *> ins = { st.pos, st.neg_pos, st.mask, st.ring_idx };
    if (ratio) {
        ub.ci = dsv4_comp_make_inputs(ratio, n_ctx / ratio, pos0, T, 0, 0);
        auto & in = st.comp_in;
        in.ape_idx    = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, T);
        in.gather_idx = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ub.ci.rows * ub.ci.nb);
        in.pool_mask  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, ub.ci.rows, ub.ci.nb);
        in.comp_pos   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ub.ci.nb);
        in.write_idx  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, ub.ci.nb);
        in.ring_idx   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, std::min<int64_t>(T, ub.ci.rows));
        in.n_vis      = ub.ci.n_pad;
        in.pos        = st.pos;
        if (ub.ci.n_pad > 0) in.vis_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, ub.ci.n_pad, T);
        for (ggml_tensor * t : { in.ape_idx, in.gather_idx, in.pool_mask, in.comp_pos, in.write_idx, in.ring_idx, in.vis_mask }) if (t) ins.push_back(t);
    }
    for (ggml_tensor * t : ins) ggml_set_input(t);
}
static void upload_inputs(const dsv4_attn_state & st, const ubatch_host & ub) {
    auto up = [](ggml_tensor * t, const void * d, size_t n) { if (t) { CHECK(ggml_nbytes(t) == n); ggml_backend_tensor_set(t, d, 0, n); } };
    up(st.pos, ub.hi.pos.data(), ub.hi.pos.size() * 4);
    up(st.neg_pos, ub.hi.neg_pos.data(), ub.hi.neg_pos.size() * 4);
    up(st.mask, ub.hi.mask.data(), ub.hi.mask.size() * 4);
    up(st.ring_idx, ub.hi.ring_idx.data(), ub.hi.ring_idx.size() * 8);
    const auto & in = st.comp_in;
    if (!in.ape_idx) return;
    up(in.ape_idx, ub.ci.ape_idx.data(), ub.ci.ape_idx.size() * 4);
    up(in.gather_idx, ub.ci.gather_idx.data(), ub.ci.gather_idx.size() * 4);
    up(in.pool_mask, ub.ci.pool_mask.data(), ub.ci.pool_mask.size() * 4);
    up(in.comp_pos, ub.ci.comp_pos.data(), ub.ci.comp_pos.size() * 4);
    up(in.write_idx, ub.ci.write_idx.data(), ub.ci.write_idx.size() * 8);
    up(in.ring_idx, ub.ci.ring_idx.data(), ub.ci.ring_idx.size() * 8);
    if (in.vis_mask) up(in.vis_mask, ub.ci.vis_mask.data(), ub.ci.vis_mask.size() * 4);
}

// the whole main model over `tokens` in one ubatch; returns the main hidden [n_target * n_embd, T] of build_dsv4_dspark_hidden
static std::vector<float> run_main_hidden(llama_model & m, ggml_backend_t cpu, const std::vector<int32_t> & tokens, const dsv4_dspark_opts & o, int act_sim) {
    const auto & hp = m.hparams;
    const int T = (int) tokens.size();
    const int64_t n_ctx = 192;
    layer_states S;
    states_init(S, m, cpu, n_ctx);
    ggml_init_params ip = { 512u * 1024 * 1024, nullptr, true };
    ggml_context * ctx0 = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 131072, false);
    ggml_tensor * tok = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, T);
    ggml_set_input(tok);
    std::vector<dsv4_attn_state> st = S.st;
    std::vector<ubatch_host> ub(hp.n_layer());
    for (uint32_t il = 0; il < hp.n_layer(); ++il) make_inputs(ctx0, st[il], hp.dsv4_window, hp.compress_ratio(il), n_ctx, 0, T, ub[il]);
    dsv4_graph_ctx g{ m, ctx0, gf };
    g.fuse = 0;
    g.act_sim = act_sim;
    std::vector<ggml_tensor *> lo, taps;   // the taps: the production path (the server graph passes them); target_shift mutations read layer_out instead
    ggml_tensor * logits = build_dsv4_model_graph(g, tok, nullptr, nullptr, st.data(), &lo, nullptr, nullptr, &taps);
    for (ggml_tensor * x : lo) CHECK(x->ne[0] == hp.n_embd && x->ne[1] == (int64_t) hp.hc_mult && x->ne[2] == T);   // layer_out stays the residual contract
    ggml_tensor * mh = build_dsv4_dspark_hidden(g, lo, o, &taps);
    ggml_set_output(mh);
    ggml_build_forward_expand(gf, logits);
    ggml_build_forward_expand(gf, mh);
    ggml_gallocr_t galloc = new_galloc(cpu);
    CHECK(ggml_gallocr_alloc_graph(galloc, gf));
    ggml_backend_tensor_set(tok, tokens.data(), 0, (size_t) T * 4);
    for (uint32_t il = 0; il < hp.n_layer(); ++il) upload_inputs(st[il], ub[il]);
    CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
    CHECK(mh->ne[0] == (int64_t) hp.dsv4_dspark_n_target * hp.n_embd && mh->ne[1] == T);
    std::vector<float> v(ggml_nelements(mh));
    ggml_backend_tensor_get(mh, v.data(), 0, v.size() * 4);
    ggml_gallocr_free(galloc);
    ggml_free(ctx0);
    states_free(S);
    return v;
}

// ---- the draft: persistent rings, ctx_update chunks, then one draft graph --------------------------------------------------------------------------------------------------
struct draft_result {
    std::vector<int32_t> ids;      // [block + 1], ids[0] = the anchor
    std::vector<float> logits, hidden, conf;
    std::vector<std::vector<float>> stages, rings;
};

struct draft_runner {
    llama_model & m;
    ggml_backend_t cpu;
    int fuse = -1;
    int act_sim = 0;
    dsv4_dspark_opts opts;
    ggml_context * rctx = nullptr;
    ggml_backend_buffer_t rbuf = nullptr;
    dsv4_dspark_state ds;

    draft_runner(llama_model & m, ggml_backend_t cpu) : m(m), cpu(cpu) {
        ggml_init_params rp = { ggml_tensor_overhead() * 16, nullptr, true };
        rctx = ggml_init(rp);
        ds = dsv4_dspark_state_new(rctx, m);
        rbuf = ggml_backend_alloc_ctx_tensors(rctx, cpu);
        CHECK(rbuf);
        reset();
    }
    ~draft_runner() { ggml_backend_buffer_free(rbuf); ggml_free(rctx); }
    void reset() { for (ggml_tensor * r : ds.ring) zero_tensor(r); }

    dsv4_graph_ctx mk(ggml_context * ctx0, ggml_cgraph * gf) {
        dsv4_graph_ctx g{ m, ctx0, gf };
        g.fuse = fuse;
        g.act_sim = act_sim;
        return g;
    }


    // rows [pos0, pos0 + n) of main_hidden (row-major [T][width]) into the rings, as ONE ubatch
    void ctx_update(const std::vector<float> & main_hidden, int64_t width, int64_t pos0, int64_t n) {
        const auto & hp = m.hparams;
        ggml_init_params ip = { 256u * 1024 * 1024, nullptr, true };
        ggml_context * ctx0 = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 16384, false);
        ggml_tensor * mh = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, width, n);
        ggml_set_input(mh);
        dsv4_dspark_ctx_in in = dsv4_dspark_new_ctx_inputs(ctx0, hp, n);
        dsv4_graph_ctx g = mk(ctx0, gf);
        build_dsv4_dspark_ctx_update(g, ds, mh, in);
        ggml_gallocr_t galloc = new_galloc(cpu);
        CHECK(ggml_gallocr_alloc_graph(galloc, gf));
        ggml_backend_tensor_set(mh, main_hidden.data() + (size_t) pos0 * width, 0, (size_t) n * width * 4);
        dsv4_dspark_set_ctx_inputs(in, hp.dsv4_window, pos0, n);
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        ggml_gallocr_free(galloc);
        ggml_free(ctx0);
    }

    // the draft at context end q (rows 0..q already in the rings)
    draft_result draft(int64_t q, int32_t anchor) {
        const auto & hp = m.hparams;
        ggml_init_params ip = { 512u * 1024 * 1024, nullptr, true };
        ggml_context * ctx0 = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 65536, false);
        dsv4_dspark_draft_in in = dsv4_dspark_new_draft_inputs(ctx0, hp);
        dsv4_graph_ctx g = mk(ctx0, gf);
        dsv4_dspark_draft_out out = build_dsv4_dspark_draft(g, ds, in, opts);
        for (ggml_tensor * t : out.ids) { ggml_set_output(t); ggml_build_forward_expand(gf, t); }
        for (ggml_tensor * t : { out.logits, out.hidden, out.conf }) { ggml_set_output(t); ggml_build_forward_expand(gf, t); }
        for (ggml_tensor * t : out.stage_out) { ggml_set_output(t); ggml_build_forward_expand(gf, t); }
        ggml_gallocr_t galloc = new_galloc(cpu);
        CHECK(ggml_gallocr_alloc_graph(galloc, gf));
        dsv4_dspark_set_draft_inputs(in, hp, q, anchor, opts);
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        draft_result r;
        r.ids.push_back(anchor);
        for (ggml_tensor * t : out.ids) { int32_t v; ggml_backend_tensor_get(t, &v, 0, 4); r.ids.push_back(v); }
        auto get = [](ggml_tensor * t) { std::vector<float> v(ggml_nelements(t)); ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4); return v; };
        r.logits = get(out.logits);
        r.hidden = get(out.hidden);
        r.conf   = get(out.conf);
        for (ggml_tensor * t : out.stage_out) r.stages.push_back(get(t));
        for (ggml_tensor * t : ds.ring) r.rings.push_back(get(t));
        ggml_gallocr_free(galloc);
        ggml_free(ctx0);
        return r;
    }
};

// ---- tests ------------------------------------------------------------------------------------------------------------------------------------------------------------------
struct ctx_t {
    llama_model & m;
    ggml_backend_t cpu;
    const fixtures & f;
    int64_t width = 0;
    std::vector<float> mh;     // the reference main hidden [T][width]
};

static std::vector<float> slice_rows(const std::vector<float> & mh, int64_t width, int64_t a, int64_t b) {
    return std::vector<float>(mh.begin() + (size_t) a * width, mh.begin() + (size_t) b * width);
}

// build the rings for rows 0..q-1... then the draft at q (its own row q is written by a ctx_update of that row, like the reference's draft() does)
static draft_result run_case(draft_runner & r, const ctx_t & c, int64_t q, int32_t anchor, const std::vector<int> & chunks) {
    r.reset();
    int64_t p = 0;
    for (int n : chunks) {
        CHECK(p + n <= q + 1);
        r.ctx_update(c.mh, c.width, p, n);
        p += n;
    }
    CHECK(p == q + 1);
    return r.draft(q, anchor);
}

static std::vector<int> split_chunks(int64_t rows, int first, int step) {   // first rows, then `step` at a time
    std::vector<int> v;
    int64_t left = rows;
    int n = (int) std::min<int64_t>(first, left);
    while (left > 0) {
        v.push_back(n);
        left -= n;
        n = (int) std::min<int64_t>(step, left);
    }
    return v;
}

static void compare_case(const char * tag, const draft_result & got, const fixtures & f, const std::string & k, const ctx_t & c, bool check_rings, double * worst) {
    const auto ids = f.ints(k + ".ids");
    if (got.ids != ids) {
        fprintf(stderr, "%s %s: drafted ids differ:", tag, k.c_str());
        for (int v : got.ids) fprintf(stderr, " %d", v);
        fprintf(stderr, "  vs  ");
        for (int v : ids) fprintf(stderr, " %d", v);
        fprintf(stderr, "\n");
    }
    CHECK(got.ids == ids);
    const double dl = rel_diff(got.logits, f[k + ".logits"]), dh = rel_diff(got.hidden, f[k + ".hidden"]), dc = rel_diff(got.conf, f[k + ".conf"]);
    double ds = 0;
    for (size_t s = 0; s < got.stages.size(); ++s) ds = std::max(ds, rel_diff(got.stages[s], f[k + ".stage" + std::to_string(s)]));
    double dr = 0;
    if (check_rings) for (size_t s = 0; s < got.rings.size(); ++s) dr = std::max(dr, rel_diff(got.rings[s], f[k + ".ring" + std::to_string(s)]));
    printf("  %-34s %-8s logits %.2e hidden %.2e stages %.2e conf %.2e rings %.2e\n", tag, k.c_str(), dl, dh, ds, dc, dr);
    CHECK(dl < DRAFT_TOL && dh < DRAFT_TOL && ds < DRAFT_TOL);
    CHECK(dc < CONF_TOL);
    CHECK(dr < RING_TOL);
    *worst = std::max({ *worst, dl, dh, ds, dc, dr });
}

static const char * MODES[2] = { "off", "on" };

// ctx rows in chunks of every size, the draft after: ids exact, logits / hidden / confidence / per-stage outputs / rings equal the reference, for q + 1 < window, = window and wrapped
static void test_draft_matches_reference(ctx_t & c, int mode) {
    const int act = mode == 1 ? DSV4_ACT_SIM_FP8 : 0;
    draft_runner r(c.m, c.cpu);
    r.act_sim = act;
    r.fuse = 0;
    double worst = 0;
    for (int ci = 0; ci < (int) c.f.sc["qs"].size(); ++ci) {
        const std::string k = std::string(MODES[mode]) + ".c" + std::to_string(ci);
        const int64_t q = (int64_t) c.f.scalar(k + ".q");
        const int32_t anchor = (int32_t) c.f.scalar(k + ".anchor");
        // one big ubatch, one row at a time, and a ragged split (the speculative loop writes 1..6 accepted rows at once)
        const std::vector<std::vector<int>> splits = { { (int) q + 1 }, split_chunks(q + 1, 1, 1), split_chunks(q + 1, (int) (q + 2) / 2, 3), split_chunks(q + 1, 5, 6) };
        for (size_t si = 0; si < splits.size(); ++si) {
            if (si == 1 && q > 20) continue;   // the 1-row-at-a-time split of the long contexts adds nothing the ragged ones do not cover
            const draft_result got = run_case(r, c, q, anchor, splits[si]);
            char tag[64];
            snprintf(tag, sizeof tag, "draft act_sim=%s split%zu", MODES[mode], si);
            compare_case(tag, got, c.f, k, c, true, &worst);
        }
    }
    printf("test_draft_matches_reference(%s): worst %.2e\n", MODES[mode], worst);
}

// the mutations: each bug moves the draft away from the reference (so the comparisons above are not vacuous)
static void test_mutations_are_caught(ctx_t & c) {
    const std::string k = "off.c5";   // wrapped ring (q = 31)
    const int64_t q = (int64_t) c.f.scalar(k + ".q");
    const int32_t anchor = (int32_t) c.f.scalar(k + ".anchor");
    const std::vector<int> chunks = { (int) q + 1 };
    auto dist = [&](const draft_result & got) {
        return std::max({ rel_diff(got.logits, c.f[k + ".logits"]), rel_diff(got.conf, c.f[k + ".conf"]), rel_diff(got.hidden, c.f[k + ".hidden"]) });
    };
    {   // control: the unmutated build is inside the tolerance
        draft_runner r(c.m, c.cpu);
        r.fuse = 0;
        CHECK(dist(run_case(r, c, q, anchor, chunks)) < DRAFT_TOL);
    }
    struct Mut { const char * name; dsv4_dspark_opts o; };
    std::vector<Mut> muts(5);
    muts[0].name = "no_markov";    muts[0].o.no_markov = true;
    muts[1].name = "noise_token";  muts[1].o.noise_token = 0;
    muts[2].name = "causal_block"; muts[2].o.causal_block = true;
    muts[3].name = "conf_normed";  muts[3].o.conf_normed = true;
    muts[4].name = "wrong_target"; muts[4].o.target_shift = 1;
    for (const Mut & mu : muts) {
        draft_runner r(c.m, c.cpu);
        r.fuse = 0;
        r.opts = mu.o;
        double d;
        if (mu.o.target_shift) {
            // the bug lives in WHICH main layers feed the draft: run the main model over 20 tokens with the shifted targets, and compare with the right targets on the same rows
            const auto t = c.f.ints("tok");
            const std::vector<int32_t> tok(t.begin(), t.begin() + 20);
            ctx_t bad = c, good = c;
            bad.mh  = run_main_hidden(c.m, c.cpu, tok, mu.o, 0);
            good.mh = run_main_hidden(c.m, c.cpu, tok, dsv4_dspark_opts(), 0);
            draft_runner r0(c.m, c.cpu);
            r0.fuse = 0;
            const draft_result a = run_case(r, bad, 19, anchor, { 20 }), b = run_case(r0, good, 19, anchor, { 20 });
            d = std::max(rel_diff(a.logits, b.logits), rel_diff(a.conf, b.conf));
        } else {
            d = dist(run_case(r, c, q, anchor, chunks));
        }
        printf("  mutation %-13s moves the draft by %.2e (> %.0e required)\n", mu.name, d, MUT_MIN);
        CHECK(d > MUT_MIN);
    }
}

// the main graph's target hiddens (mean over hc of layers 3, 4, 5, concatenated) == the reference main hidden, on the robust 20-token prefix
static void test_main_hidden_matches_reference(ctx_t & c) {
    const auto tok = c.f.ints("tok");
    const int T = (int) c.f.scalar("hid_rows");
    const std::vector<float> got = run_main_hidden(c.m, c.cpu, std::vector<int32_t>(tok.begin(), tok.begin() + T), dsv4_dspark_opts(), 0);
    const std::vector<float> ref = slice_rows(c.mh, c.width, 0, T);
    const double d = rel_diff(got, ref);
    printf("  main hidden (layers %u %u %u, mean over hc) vs reference: %.2e\n", c.m.hparams.dsv4_dspark_target_layers[0], c.m.hparams.dsv4_dspark_target_layers[1], c.m.hparams.dsv4_dspark_target_layers[2], d);
    if (!(d < HID_TOL)) {
        for (int t = 0; t < T; ++t) for (int j = 0; j < 3; ++j) {
            std::vector<float> a(got.begin() + (size_t) t * c.width + j * c.m.hparams.n_embd, got.begin() + (size_t) t * c.width + (j + 1) * c.m.hparams.n_embd);
            std::vector<float> b(ref.begin() + (size_t) t * c.width + j * c.m.hparams.n_embd, ref.begin() + (size_t) t * c.width + (j + 1) * c.m.hparams.n_embd);
            fprintf(stderr, "    row %2d target %d: %.2e\n", t, j, rel_diff(a, b));
        }
    }
    CHECK(d < HID_TOL);
    // a different target layer set is a different tensor
    dsv4_dspark_opts o;
    o.target_shift = 1;
    CHECK(rel_diff(run_main_hidden(c.m, c.cpu, std::vector<int32_t>(tok.begin(), tok.begin() + T), o, 0), ref) > MUT_MIN);
}

// the fusion kill switch (LLAMA_DSV4_FUSED=0 is dsv4_graph_ctx::fuse = 0) and the default fusion give the same draft
static void test_fusion_kill_switch_same_draft(ctx_t & c) {
    const std::string k = "off.c4";   // q = 17, just wrapped
    const int64_t q = (int64_t) c.f.scalar(k + ".q");
    const int32_t anchor = (int32_t) c.f.scalar(k + ".anchor");
    draft_runner a(c.m, c.cpu), b(c.m, c.cpu);
    a.fuse = 0;
    b.fuse = -1;   // the environment: every fusion on unless the process says otherwise
    const draft_result ra = run_case(a, c, q, anchor, { (int) q + 1 }), rb = run_case(b, c, q, anchor, { (int) q + 1 });
    CHECK(ra.ids == rb.ids);
    const double d = rel_diff(rb.logits, ra.logits);
    printf("  fused vs plain draft logits: %.2e\n", d);
    CHECK(d < DRAFT_TOL);
}

// the stage-only GGUF (convert --mtp-only: stages + embed + head, no main layer, Task 16C) drafts EXACTLY like the full-with-stages GGUF: same ids, and logits / hidden /
// confidence / per-stage outputs / rings equal bit for bit (the weights are the same bytes; nothing but the loader's tensor set differs)
static bool same_bits(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && (a.empty() || memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

static void test_stage_only_draft_is_bit_identical(ctx_t & c, const std::string & path) {
    llama_model * so = load(path);
    CHECK(so->hparams.dsv4_dspark_only && so->output_norm == nullptr);
    draft_runner full(c.m, c.cpu), only(*so, c.cpu);
    full.fuse = only.fuse = 0;
    int n = 0;
    for (int ci = 0; ci < (int) c.f.sc["qs"].size(); ++ci) {
        const std::string k = "off.c" + std::to_string(ci);
        const int64_t q = (int64_t) c.f.scalar(k + ".q");
        const int32_t anchor = (int32_t) c.f.scalar(k + ".anchor");
        const std::vector<int> chunks = split_chunks(q + 1, 5, 6);
        const draft_result a = run_case(full, c, q, anchor, chunks), b = run_case(only, c, q, anchor, chunks);
        CHECK(a.ids == b.ids);
        CHECK(same_bits(a.logits, b.logits) && same_bits(a.hidden, b.hidden) && same_bits(a.conf, b.conf));
        CHECK(a.stages.size() == b.stages.size() && a.rings.size() == b.rings.size());
        for (size_t i = 0; i < a.stages.size(); ++i) CHECK(same_bits(a.stages[i], b.stages[i]));
        for (size_t i = 0; i < a.rings.size(); ++i) CHECK(same_bits(a.rings[i], b.rings[i]));
        ++n;
    }
    printf("  stage-only GGUF: %d cases, ids / logits / hidden / confidence / stage outputs / rings bit-identical to the full GGUF\n", n);
    llama_model_free(so);
}

static bool want(const char * name) {
    const char * only = getenv("DSV4_TEST_ONLY");
    return !only || !*only || strstr(name, only) != nullptr;
}

int main() {
    const char * dir = getenv("DSV4_TEST_GGUF");
    if (!dir || !*dir) {
        printf("test-deepseek4-dspark: SKIP (DSV4_TEST_GGUF not set)\n");
        return 0;
    }
    const std::string d = std::string(dir) + "/";
    llama_backend_init();
    llama_log_set(quiet_log, nullptr);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, std::max(1, (int) std::min(4u, std::thread::hardware_concurrency())));
    setenv("LLAMA_DSV4_ACT_SIM", "none", 1);   // the graphs below set their own act_sim; a stray environment must not leak into the default paths
    const fixtures f = load_fixtures(dir);
    llama_model * m = load(d + "dsv4-tiny-mtp-f32.gguf");
    const auto & hp = m->hparams;
    CHECK(hp.dsv4_n_mtp == 3 && hp.dsv4_dspark_block_size == (uint32_t) f.scalar("block_size") && hp.dsv4_dspark_n_target == 3);
    CHECK((int) hp.dsv4_window == (int) f.scalar("window") && (int) hp.dsv4_dspark_noise_token == (int) f.scalar("noise_token"));
    ctx_t c{ *m, cpu, f };
    c.width = (int64_t) hp.dsv4_dspark_n_target * hp.n_embd;
    c.mh = f["main_hidden"];
    CHECK((int64_t) c.mh.size() % c.width == 0);

    if (want("main_hidden")) { printf("main_hidden_matches_reference\n"); test_main_hidden_matches_reference(c); }
    if (want("draft_off")) { printf("draft_matches_reference (activation simulation off)\n"); test_draft_matches_reference(c, 0); }
    if (want("draft_on")) { printf("draft_matches_reference (fp8 simulation of the KV rows on)\n"); test_draft_matches_reference(c, 1); }
    if (want("mutations")) { printf("mutations_are_caught\n"); test_mutations_are_caught(c); }
    if (want("fusion")) { printf("fusion_kill_switch_same_draft\n"); test_fusion_kill_switch_same_draft(c); }
    if (want("stage_only")) { printf("stage_only_draft_is_bit_identical\n"); test_stage_only_draft_is_bit_identical(c, d + "dsv4-tiny-stages-f32.gguf"); }

    llama_model_free(m);
    ggml_backend_free(cpu);
    llama_backend_free();
    printf("test-deepseek4-dspark: PASS\n");
    return 0;
}
