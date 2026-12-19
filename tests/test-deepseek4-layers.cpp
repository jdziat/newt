// DeepSeek V4 Flash mHC builders (build_dsv4_hc_pre / build_dsv4_hc_post / build_dsv4_hc_head) vs tests/deepseek4/ref_ops.py.
// Needs DSV4_LAYER_FIXTURES = directory written by tests/deepseek4/make_layer_fixtures.py; prints SKIP and passes without it.
// Every check runs for the plain ggml graph and for the fused GGML_OP_MHC_PRE / GGML_OP_MHC_POST pair.
//
// Tolerance. The generator measures the float32 (ref_ops) vs float64 gap of every output: 6.6e-8 .. 2.2e-7 relative to max|ref|
// (worst: comb of the "wild" case, 2.19e-7). Our float32 graph sums in a different order than torch, so it is allowed
// REL_TOL = 6e-7 (about 10x the measured reference gap; a missing eps moves comb by ~1e-6 * hc and a wrong post formula by O(1)).
//
// Attention (ratio 0). Same measurement, make_layer_fixtures.py: float32 ref_layers.ref_attn_ratio0 vs its float64 clone, relative to
// max|ref| of the whole output stream: 2.96e-7 (prefill 8 + 12 decodes) and 3.61e-7 (prefill 200 + 10 decodes). The float32 graph then
// differs from the float32 reference by 2.8e-7 .. 5.8e-7 in every case below (sum order of the 136-wide dots, softmax, projections).
// ATTN_TOL = 1.5e-6 = 2.6x the largest observed C++ gap and 4x the f64 reference gap. The data are Gaussian (RMS ~ 1), so an eps of 1e-6
// moves the output by only ~1.6e-6: the second config (eps = 1e-2, "_eps" fixtures) is what catches an eps bug (1.2e-2 .. 1.4e-2 shift).
// The mutations listed in task-6-report.md (ignored sink, wrong RoPE dims, no inverse RoPE, window off by one, wrong wo_a group mapping,
// eps 0) all move the output by >= 1e-2.
//
// Compressed layers (ratio 4 and 128), reference ref_layers.ref_attn_compressed (Compressor, Indexer, Attention.forward of model.py for
// compress_ratio > 0, decode-time incremental state included). Tolerances: see COMP_TOL below.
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
#include <functional>
#include <map>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)

static const double REL_TOL = 6e-7;
static const double ATTN_TOL = 1.5e-6;
// Compressed layers. Measured float32 reference vs float64 clone (make_layer_fixtures.py, rel to max|ref|): 4.05e-7 (ratio 4, prefill 200 +
// 10 decodes) and 4.02e-7 (ratio 128, prefill 300 + 10); the reference's own prefill(N) vs prefill(5) + decodes differs by 6.4e-7 / 5.2e-7.
// The float32 C++ graph differs from the float32 reference by 1.5e-7 .. 9.1e-7 (layer outputs, ratio 4 worst), 1.1e-7 .. 4e-7 for entries / scores.
// COMP_TOL = 3e-6 = 3.3x the largest observed C++ gap and 4.7x the largest reference f32-vs-f64 gap. Every mutation listed in task-7-report.md
// moves some test output by >= 2.2e-2 (7000x COMP_TOL; most are O(0.1 .. 1)); the weakest are ratio-128 layer outputs under a block-boundary or theta
// error (2.2e-2, 3.8e-2). Dropping YaRN moves the 3-token window-only check by 3.7e-3 (1200x) and every longer test by 4.6e-1. The gate-logit std
// is ~1.5 and the eps = 1e-2 stress config shifts the reference output by 4.4e-2 (ratio 128) / 2.0e-1 (ratio 4), so an eps or scale bug cannot
// hide below COMP_TOL.
// rel_diff treats a NaN as an infinite difference (std::max(d, NaN) would silently keep d).
static const double COMP_TOL = 3e-6;
// The activation-quantization simulation of the graph (DSV4_ACT_SIM_* mask). Every test below except test_act_sim_* runs with it OFF (the fixtures of the
// plain reference, bit-for-bit what these tests checked before the simulations existed); test_act_sim_* sets it per case and always restores 0.
static int g_act_sim = 0;

struct in_spec {
    std::vector<int64_t> ne;
    const std::vector<float> * data;
};
using build_fn = std::function<std::vector<ggml_tensor *>(const dsv4_graph_ctx &, const std::vector<ggml_tensor *> &)>;

static std::vector<std::vector<float>> run_graph(const llama_model & model, ggml_backend_t cpu, bool fused,
                                                 const std::vector<in_spec> & ins, const build_fn & build) {
    ggml_init_params ip = { 256u * 1024 * 1024, nullptr, true };
    ggml_context * ctx0 = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 32768, false);
    std::vector<ggml_tensor *> ts;
    for (const auto & s : ins) {
        ggml_tensor * t = ggml_new_tensor(ctx0, GGML_TYPE_F32, (int) s.ne.size(), s.ne.data());
        CHECK((size_t) ggml_nelements(t) == s.data->size());
        ggml_set_input(t);
        ts.push_back(t);
    }
    dsv4_graph_ctx g{ model, ctx0, gf };
        g.act_sim = g_act_sim;
    g.fused_mhc = fused;
    auto outs = build(g, ts);
    for (auto * o : outs) { ggml_set_output(o); ggml_build_forward_expand(gf, o); }
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
    CHECK(ggml_gallocr_alloc_graph(galloc, gf));
    for (size_t i = 0; i < ts.size(); ++i) ggml_backend_tensor_set(ts[i], ins[i].data->data(), 0, ins[i].data->size() * 4);
    CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
    std::vector<std::vector<float>> res;
    for (auto * o : outs) {
        CHECK(o->type == GGML_TYPE_F32);
        std::vector<float> v(ggml_nelements(o));
        ggml_backend_tensor_get(o, v.data(), 0, v.size() * 4);
        res.push_back(std::move(v));
    }
    ggml_gallocr_free(galloc);
    ggml_free(ctx0);
    return res;
}

struct fixtures {
    int T, hc, E;
    nlohmann::json attn, cattn;
    std::vector<float> bin;
    std::map<std::string, std::pair<size_t, size_t>> at; // name -> offset, count
    const std::vector<float> & get(const std::string & n, std::vector<float> & tmp) const {
        auto it = at.find(n);
        CHECK(it != at.end());
        tmp.assign(bin.begin() + it->second.first, bin.begin() + it->second.first + it->second.second);
        return tmp;
    }
    std::vector<float> operator[](const std::string & n) const { std::vector<float> t; return get(n, t); }
};

static fixtures load_fixtures(const std::string & dir) {
    fixtures f;
    std::ifstream js(dir + "/layer_fixtures.json");
    CHECK(js.good());
    nlohmann::json j = nlohmann::json::parse(js);
    f.T = j["T"]; f.hc = j["hc"]; f.E = j["E"]; f.attn = j["attn"]; f.cattn = j["cattn"];
    for (auto & [name, v] : j["tensors"].items()) {
        size_t n = 1;
        for (auto & d : v["shape"]) n *= (size_t) d.get<int64_t>();
        f.at[name] = { (size_t) v["offset"].get<int64_t>(), n };
    }
    std::ifstream bin(dir + "/layer_fixtures.bin", std::ios::binary | std::ios::ate);
    CHECK(bin.good());
    const size_t bytes = (size_t) bin.tellg();
    f.bin.resize((bytes + 3) / 4);  // round up: read() below writes all `bytes` bytes
    bin.seekg(0);
    bin.read((char *) f.bin.data(), bytes);
    return f;
}

static double max_abs(const std::vector<float> & a) { double m = 0; for (float x : a) { if (!std::isfinite(x)) return INFINITY; m = std::max(m, (double) std::fabs(x)); } return m; }
static double rel_diff(const std::vector<float> & a, const std::vector<float> & ref) {
    CHECK(a.size() == ref.size());
    double d = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double e = std::fabs((double) a[i] - (double) ref[i]);
        if (!(e <= INFINITY)) return INFINITY;   // NaN (or inf - inf) must fail: std::max(d, NaN) would silently keep d
        d = std::max(d, e);
    }
    return d / max_abs(ref);
}
static void expect_close(const char * what, const std::vector<float> & got, const std::vector<float> & ref) {
    const double r = rel_diff(got, ref);
    printf("  %-28s rel diff %.3e (tol %.0e)\n", what, r, REL_TOL);
    CHECK(r < REL_TOL);
}

static void set_hparams(llama_model & model, const fixtures & f) {
    model.hparams.hc_mult = f.hc; model.hparams.hc_sinkhorn_iters = 20; model.hparams.hc_eps = 1e-6f; model.hparams.f_norm_rms_eps = 1e-6f;
}

struct pre_out { std::vector<float> x, post, comb; };

static pre_out run_pre(const llama_model & model, ggml_backend_t cpu, bool fused, const fixtures & f, const std::string & c) {
    const int64_t T = f.T, hc = f.hc, E = f.E, M = (2 + hc) * hc;
    auto x = f[c + ".x"], fn = f[c + ".fn"], base = f[c + ".base"], scale = f[c + ".scale"];
    auto r = run_graph(model, cpu, fused, { { { E, hc, T }, &x }, { { hc * E, M }, &fn }, { { M }, &base }, { { 3 }, &scale } },
        [&](const dsv4_graph_ctx & g, const std::vector<ggml_tensor *> & t) {
            dsv4_hc h = build_dsv4_hc_pre(g, 0, t[0], { t[1], t[2], t[3] });
            return std::vector<ggml_tensor *>{ h.x, h.post, h.comb };
        });
    return { r[0], r[1], r[2] };
}

static void test_hc_pre_matches_reference(const llama_model & model, ggml_backend_t cpu, const fixtures & f) {
    printf("hc_pre_matches_reference\n");
    for (bool fused : { false, true }) for (const char * c : { "mild", "wild" }) {
        printf(" [%s, %s]\n", fused ? "fused" : "plain", c);
        auto o = run_pre(model, cpu, fused, f, c);
        expect_close("x (collapse)", o.x, f[std::string(c) + ".y"]);
        expect_close("post", o.post, f[std::string(c) + ".post"]);
        expect_close("comb", o.comb, f[std::string(c) + ".comb"]);
    }
}

static void test_hc_post_matches_reference(const llama_model & model, ggml_backend_t cpu, const fixtures & f) {
    printf("hc_post_matches_reference\n");
    const int64_t T = f.T, hc = f.hc, E = f.E;
    for (bool fused : { false, true }) for (const char * c : { "mild", "wild" }) {
        printf(" [%s, %s]\n", fused ? "fused" : "plain", c);
        const std::string s = c;
        auto x = f[s + ".x"], fn = f[s + ".fn"], base = f[s + ".base"], scale = f[s + ".scale"], sub = f[s + ".sub"];
        auto r = run_graph(model, cpu, fused, { { { E, hc, T }, &x }, { { hc * E, (2 + hc) * hc }, &fn }, { { (2 + hc) * hc }, &base }, { { 3 }, &scale }, { { E, T }, &sub } },
            [&](const dsv4_graph_ctx & g, const std::vector<ggml_tensor *> & t) {
                dsv4_hc h = build_dsv4_hc_pre(g, 0, t[0], { t[1], t[2], t[3] });
                return std::vector<ggml_tensor *>{ build_dsv4_hc_post(g, t[4], t[0], h) };
            });
        expect_close("hc_post(pre(x))", r[0], f[s + ".out"]);
    }
    // post from the reference's own post/comb (isolates the expand from the Sinkhorn): plain path only, the fused post needs the packed result
    {
        const std::string s = "wild";
        auto x = f[s + ".x"], sub = f[s + ".sub"], post = f[s + ".post"], comb = f[s + ".comb"];
        auto r = run_graph(model, cpu, false, { { { E, hc, T }, &x }, { { E, T }, &sub }, { { hc, T }, &post }, { { hc, hc, T }, &comb } },
            [&](const dsv4_graph_ctx & g, const std::vector<ggml_tensor *> & t) {
                dsv4_hc h; h.post = t[2]; h.comb = t[3];
                return std::vector<ggml_tensor *>{ build_dsv4_hc_post(g, t[1], t[0], h) };
            });
        printf(" [plain, expand only from reference post/comb]\n");
        expect_close("hc_post", r[0], f[s + ".out"]);
    }
}

static void test_hc_head_matches_reference(const llama_model & model, ggml_backend_t cpu, const fixtures & f) {
    printf("hc_head_matches_reference\n");
    const int64_t T = f.T, hc = f.hc, E = f.E;
    auto x = f["head.x"], fn = f["head.fn"], base = f["head.base"], scale = f["head.scale"];
    auto r = run_graph(model, cpu, false, { { { E, hc, T }, &x }, { { hc * E, hc }, &fn }, { { hc }, &base }, { { 1 }, &scale } },
        [&](const dsv4_graph_ctx & g, const std::vector<ggml_tensor *> & t) {
            return std::vector<ggml_tensor *>{ build_dsv4_hc_head(g, t[0], { t[1], t[2], t[3] }) };
        });
    expect_close("hc_head", r[0], f["head.y"]);
}

// comb [T][hc (i)][hc (j)]: the reference ends on a column step (sum over i), so columns are tight and rows only converge.
// Rows are asserted at 1e-5 for the mild case (the reference notes: within 1e-5 at logit std 0.3); the wild case (std 3) reports
// them but only requires the loose bound the reference itself reaches (2e-2).
static void test_sinkhorn_rows_cols_sum_to_one(const llama_model & model, ggml_backend_t cpu, const fixtures & f) {
    printf("sinkhorn_rows_cols_sum_to_one\n");
    const int hc = f.hc;
    for (bool fused : { false, true }) for (const char * c : { "mild", "wild" }) {
        auto o = run_pre(model, cpu, fused, f, c);
        double col = 0, row = 0;
        for (int t = 0; t < f.T; ++t) for (int a = 0; a < hc; ++a) {
            double rs = 0, cs = 0;
            for (int b = 0; b < hc; ++b) { rs += o.comb[((size_t) t * hc + a) * hc + b]; cs += o.comb[((size_t) t * hc + b) * hc + a]; }
            row = std::max(row, std::fabs(rs - 1.0)); col = std::max(col, std::fabs(cs - 1.0));
        }
        printf("  [%s, %s] max|col sum - 1| %.3e   max|row sum - 1| %.3e\n", fused ? "fused" : "plain", c, col, row);
        CHECK(col < 1e-5);
        CHECK(row < (std::string(c) == "mild" ? 1e-5 : 5e-2));
    }
}

// ---- attention, ratio 0 ----------------------------------------------------------------------------------------------------------
struct attn_run_cfg { int64_t dim, n_head, hd, rd, q_lora, G, olr, win; float eps, theta; };

static attn_run_cfg get_attn_cfg(const fixtures & f) {
    const auto & a = f.attn;
    return { a["dim"], a["n_head"], a["head_dim"], a["rope_dim"], a["q_lora"], a["o_groups"], a["o_lora"], a["window"], a["eps"], a["rope_theta"] };
}

static void set_attn_hparams(llama_model & model, const attn_run_cfg & c) {
    model.hparams.n_layer_all = 1;
    model.hparams.n_rot_full = model.hparams.n_rot_swa = (uint32_t) c.rd;
    model.hparams.rope_freq_base_train = c.theta;
    model.hparams.f_norm_rms_eps = c.eps;
    model.hparams.dsv4_o_groups = (uint32_t) c.G;
    model.hparams.dsv4_o_lora_rank = (uint32_t) c.olr;
    model.hparams.dsv4_window = (uint32_t) c.win;
    model.layers.resize(1);
}

// Feeds x [n_total, dim] through the attention layer in ubatches of the given sizes (the window ring persists between them) and returns
// the concatenated outputs. sink_add is added to attn_sink.
static std::vector<float> run_attn_stream(llama_model & model, ggml_backend_t cpu, const fixtures & f, const attn_run_cfg & c,
                                          const std::vector<float> & x, const std::vector<int> & chunks, float sink_add, float eps = -1.0f) {
    model.hparams.f_norm_rms_eps = eps > 0 ? eps : c.eps;
    const char * wn[8] = { "wq_a", "q_norm", "wq_b", "wkv", "kv_norm", "attn_sink", "wo_a", "wo_b" };
    std::vector<float> wd[8];
    for (int i = 0; i < 8; ++i) wd[i] = f[std::string("attn.") + wn[i]];
    for (auto & v : wd[5]) v += sink_add;
    const int64_t hq = c.n_head * c.hd;
    const std::vector<int64_t> wne[8] = { { c.dim, c.q_lora }, { c.q_lora }, { c.q_lora, hq }, { c.dim, c.hd }, { c.hd }, { c.n_head },
                                          { hq / c.G, c.G * c.olr }, { c.G * c.olr, c.dim } };

    // persistent ring
    ggml_init_params rp = { ggml_tensor_overhead() * 4, nullptr, true };
    ggml_context * rctx = ggml_init(rp);
    ggml_tensor * ring = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, c.hd, c.win);
    ggml_backend_buffer_t rbuf = ggml_backend_alloc_ctx_tensors(rctx, cpu);
    CHECK(rbuf);
    { std::vector<float> z(ggml_nelements(ring), 0.0f); ggml_backend_tensor_set(ring, z.data(), 0, z.size() * 4); }

    std::vector<float> out;
    int64_t pos0 = 0;
    for (int T : chunks) {
        ggml_init_params ip = { 256u * 1024 * 1024, nullptr, true };
        ggml_context * ctx0 = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 32768, false);
        std::vector<ggml_tensor *> wt;
        for (int i = 0; i < 8; ++i) {
            ggml_tensor * t = ggml_new_tensor(ctx0, GGML_TYPE_F32, (int) wne[i].size(), wne[i].data());
            ggml_set_input(t);
            wt.push_back(t);
        }
        auto & lw = model.layers[0].dsv4;
        lw.wq_a = wt[0]; lw.q_a_norm = wt[1]; lw.wq_b = wt[2]; lw.wkv = wt[3]; lw.kv_norm = wt[4]; lw.attn_sink = wt[5]; lw.wo_a = wt[6]; lw.wo_b = wt[7];
        ggml_tensor * u = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, c.dim, T);
        ggml_set_input(u);
        dsv4_attn_state st;
        st.n_window = c.win;
        st.win_kv   = ring;
        st.pos      = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, T);
        st.neg_pos  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, T);
        st.mask     = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, c.win + T, T);
        st.ring_idx = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, std::min<int64_t>(T, c.win));
        for (ggml_tensor * t : { st.pos, st.neg_pos, st.mask, st.ring_idx }) ggml_set_input(t);

        dsv4_graph_ctx g{ model, ctx0, gf };
        g.act_sim = g_act_sim;
        ggml_tensor * o = build_dsv4_attn_layer(g, 0, u, &st);
        ggml_set_output(o);
        ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        CHECK(ggml_gallocr_alloc_graph(galloc, gf));
        for (int i = 0; i < 8; ++i) ggml_backend_tensor_set(wt[i], wd[i].data(), 0, wd[i].size() * 4);
        ggml_backend_tensor_set(u, x.data() + (size_t) pos0 * c.dim, 0, (size_t) T * c.dim * 4);
        dsv4_attn_host_inputs hi = dsv4_attn_make_inputs(c.win, pos0, T);
        ggml_backend_tensor_set(st.pos, hi.pos.data(), 0, hi.pos.size() * 4);
        ggml_backend_tensor_set(st.neg_pos, hi.neg_pos.data(), 0, hi.neg_pos.size() * 4);
        ggml_backend_tensor_set(st.mask, hi.mask.data(), 0, hi.mask.size() * 4);
        ggml_backend_tensor_set(st.ring_idx, hi.ring_idx.data(), 0, hi.ring_idx.size() * 8);
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        std::vector<float> v((size_t) T * c.dim);
        ggml_backend_tensor_get(o, v.data(), 0, v.size() * 4);
        out.insert(out.end(), v.begin(), v.end());
        ggml_gallocr_free(galloc);
        ggml_free(ctx0);
        pos0 += T;
    }
    ggml_backend_buffer_free(rbuf);
    ggml_free(rctx);
    return out;
}

static std::vector<int> chunking(int n_pre, int chunk, int n_dec) {
    std::vector<int> v;
    for (int left = n_pre; left > 0; left -= chunk) v.push_back(std::min(chunk, left));
    for (int i = 0; i < n_dec; ++i) v.push_back(1);
    return v;
}

static void expect_attn(const char * what, const std::vector<float> & got, const std::vector<float> & ref) {
    const double r = rel_diff(got, ref);
    printf("  %-44s rel diff %.3e (tol %.1e)\n", what, r, ATTN_TOL);
    CHECK(r < ATTN_TOL);
}

static void test_attn_ratio0_matches_reference(llama_model & model, ggml_backend_t cpu, const fixtures & f) {
    printf("attn_ratio0_matches_reference\n");
    const attn_run_cfg c = get_attn_cfg(f);
    set_attn_hparams(model, c);
    const std::vector<float> x = f["attn.x"];
    const int pre_a = f.attn["pre_a"], dec_a = f.attn["dec_a"], pre_b = f.attn["pre_b"], dec_b = f.attn["dec_b"];
    const std::vector<float> ref_a = f["attn.out_a"], ref_b = f["attn.out_b"];
    // prefill 8 (ubatch 8, window 16 not yet full) then 12 decodes: positions 8..19 pass the window edge (ring wraps while decoding)
    expect_attn("prefill 8 + 12 decodes", run_attn_stream(model, cpu, f, c, x, chunking(pre_a, 8, dec_a), 0.0f), ref_a);
    // the same stream with a 1-token "prefill" = pure decode from position 0
    expect_attn("20 decodes from position 0 (ubatch 1)", run_attn_stream(model, cpu, f, c, x, chunking(pre_a + dec_a, 1, 0), 0.0f), ref_a);
    // prefill 200 in one ubatch (> window 16: only the last 16 keys survive in the ring), then decodes
    expect_attn("prefill 200 (one ubatch) + 10 decodes", run_attn_stream(model, cpu, f, c, x, chunking(pre_b, 200, dec_b), 0.0f), ref_b);
    // prefill 200 as 25 ubatches of 8: the ring wraps ~12 times between ubatches
    expect_attn("prefill 200 as 25 x 8 + 10 decodes", run_attn_stream(model, cpu, f, c, x, chunking(pre_b, 8, dec_b), 0.0f), ref_b);
    // ubatch 17 > window 16 and a ragged tail
    expect_attn("prefill 200 as 11 x 17 + 13 + 10 decodes", run_attn_stream(model, cpu, f, c, x, chunking(pre_b, 17, dec_b), 0.0f), ref_b);
    // partly filled ring, then a multi-token ubatch larger than the window / exactly the window (prefill outputs do not depend on the
    // chunking, so the first n tokens of the full-prefill reference stream are the reference)
    auto prefix = [&](size_t n_tok) { return std::vector<float>(ref_b.begin(), ref_b.begin() + n_tok * c.dim); };
    expect_attn("5 + 20 + 15 (ubatch 20 > window, ring half full)", run_attn_stream(model, cpu, f, c, x, { 5, 20, 15 }, 0.0f), prefix(40));
    expect_attn("5 + 11 + 16 + 16 (ubatch == window)", run_attn_stream(model, cpu, f, c, x, { 5, 11, 16, 16 }, 0.0f), prefix(48));
    expect_attn("3 + 16 + 1 + 16 + 1 (== window, then decode)", run_attn_stream(model, cpu, f, c, x, { 3, 16, 1, 16, 1 }, 0.0f), prefix(37));
    // large eps config (1e-2 in q_norm, kv_norm and the per-head RMS): an eps bug is invisible at 1e-6 on unit-RMS data
    expect_attn("eps 1e-2: prefill 8 + 12 decodes", run_attn_stream(model, cpu, f, c, x, chunking(pre_a, 8, dec_a), 0.0f, 1e-2f), f["attn.out_a_eps"]);
    expect_attn("eps 1e-2: prefill 200 + 10 decodes", run_attn_stream(model, cpu, f, c, x, chunking(pre_b, 200, dec_b), 0.0f, 1e-2f), f["attn.out_b_eps"]);
}

static void test_attn_sink_sensitivity(llama_model & model, ggml_backend_t cpu, const fixtures & f) {
    printf("attn_sink_sensitivity\n");
    const attn_run_cfg c = get_attn_cfg(f);
    set_attn_hparams(model, c);
    const std::vector<float> x = f["attn.x"];
    const int pre_a = f.attn["pre_a"], dec_a = f.attn["dec_a"];
    const auto chunks = chunking(pre_a, 8, dec_a);
    const std::vector<float> base = run_attn_stream(model, cpu, f, c, x, chunks, 0.0f);
    const std::vector<float> bumped = run_attn_stream(model, cpu, f, c, x, chunks, 1.0f);
    expect_attn("sink + 1.0 vs reference(sink + 1.0)", bumped, f["attn.out_a_sink1"]);
    std::vector<float> d(base.size());
    for (size_t i = 0; i < d.size(); ++i) d[i] = bumped[i] - base[i];
    const double change = max_abs(d) / max_abs(base);
    printf("  sink + 1.0 changes the output by %.3e (relative; tol %.1e)\n", change, ATTN_TOL);
    CHECK(change > 100 * ATTN_TOL);
}

// ---- compressed layers ------------------------------------------------------------------------------------------------------------
struct comp_cfg {
    attn_run_cfg a;
    int64_t idx_heads, idx_dim, idx_topk, max_seq;
    float yarn_factor, beta_fast, beta_slow; int64_t yarn_orig;
};

static comp_cfg get_comp_cfg(const fixtures & f) {
    const auto & a = f.cattn;
    comp_cfg c;
    c.a = { a["dim"], a["n_head"], a["head_dim"], a["rope_dim"], a["q_lora"], a["o_groups"], a["o_lora"], a["window"], a["eps"], a["rope_theta"] };
    c.idx_heads = a["idx_heads"]; c.idx_dim = a["idx_dim"]; c.idx_topk = a["idx_topk"]; c.max_seq = a["max_seq"];
    c.yarn_factor = a["yarn"]["factor"]; c.beta_fast = a["yarn"]["beta_fast"]; c.beta_slow = a["yarn"]["beta_slow"]; c.yarn_orig = a["yarn"]["orig"];
    return c;
}

static void set_comp_hparams(llama_model & model, const comp_cfg & c, int ratio) {
    set_attn_hparams(model, c.a);
    model.hparams.dsv4_compress_rope_theta = c.a.theta;
    model.hparams.rope_freq_scale_train = 1.0f / c.yarn_factor;
    model.hparams.n_ctx_orig_yarn = (uint32_t) c.yarn_orig;
    model.hparams.yarn_beta_fast = c.beta_fast;
    model.hparams.yarn_beta_slow = c.beta_slow;
    model.hparams.indexer_n_head = (uint32_t) c.idx_heads;
    model.hparams.indexer_head_dim = (uint32_t) c.idx_dim;
    model.hparams.index_topk = (uint32_t) c.idx_topk;
    model.hparams.dsv4_compress_ratio[0] = (uint32_t) ratio;
}

// Every weight of a compressed layer, ggml shapes (ne0 = input dim), data from the fixtures family `fam` ("r4" / "r128").
static void bind_weights(llama_model & model, const fixtures & f, const comp_cfg & c, const std::string & fam, int ratio, float sink_add,
                         ggml_context * ctx0, std::vector<ggml_tensor *> & ts, std::vector<std::vector<float>> & data) {
    const auto & a = c.a;
    const int64_t hq = a.n_head * a.hd, coff = ratio == 4 ? 2 : 1;
    struct wd { const char * name; std::vector<int64_t> ne; ggml_tensor * dsv4_layer_weights::*slot; };
    const wd w[] = {
        { "wq_a", { a.dim, a.q_lora }, &dsv4_layer_weights::wq_a }, { "q_norm", { a.q_lora }, &dsv4_layer_weights::q_a_norm },
        { "wq_b", { a.q_lora, hq }, &dsv4_layer_weights::wq_b }, { "wkv", { a.dim, a.hd }, &dsv4_layer_weights::wkv },
        { "kv_norm", { a.hd }, &dsv4_layer_weights::kv_norm }, { "attn_sink", { a.n_head }, &dsv4_layer_weights::attn_sink },
        { "wo_a", { hq / a.G, a.G * a.olr }, &dsv4_layer_weights::wo_a }, { "wo_b", { a.G * a.olr, a.dim }, &dsv4_layer_weights::wo_b },
        { "comp.wkv", { a.dim, coff * a.hd }, &dsv4_layer_weights::comp_wkv }, { "comp.wgate", { a.dim, coff * a.hd }, &dsv4_layer_weights::comp_wgate },
        { "comp.ape", { coff * a.hd, ratio }, &dsv4_layer_weights::comp_ape }, { "comp.norm", { a.hd }, &dsv4_layer_weights::comp_norm },
    };
    const wd wi[] = {
        { "idx.wq_b", { a.q_lora, c.idx_heads * c.idx_dim }, &dsv4_layer_weights::idx_wq_b },
        { "idx.weights_proj", { a.dim, c.idx_heads }, &dsv4_layer_weights::idx_weights_proj },
        { "idx.comp.wkv", { a.dim, 2 * c.idx_dim }, &dsv4_layer_weights::idx_wkv }, { "idx.comp.wgate", { a.dim, 2 * c.idx_dim }, &dsv4_layer_weights::idx_wgate },
        { "idx.comp.ape", { 2 * c.idx_dim, 4 }, &dsv4_layer_weights::idx_ape }, { "idx.comp.norm", { c.idx_dim }, &dsv4_layer_weights::idx_norm },
    };
    auto & lw = model.layers[0].dsv4;
    lw = dsv4_layer_weights();
    auto add = [&](const wd & e) {
        ggml_tensor * t = ggml_new_tensor(ctx0, GGML_TYPE_F32, (int) e.ne.size(), e.ne.data());
        ggml_set_input(t);
        lw.*(e.slot) = t;
        std::vector<float> d = f[fam + "." + e.name];
        if (std::string(e.name) == "attn_sink") for (auto & v : d) v += sink_add;
        CHECK((size_t) ggml_nelements(t) == d.size());
        ts.push_back(t);
        data.push_back(std::move(d));
    };
    for (const auto & e : w) add(e);
    if (ratio == 4) for (const auto & e : wi) add(e);
}

// Persistent state of one compressed layer: window ring, Compressor ring + out, Indexer ring + out (ratio 4).
struct comp_layer_state {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    dsv4_attn_state st;
    int ratio = 0;
    int64_t n_max = 0;
};

static void zero_tensor(ggml_tensor * t) { std::vector<float> z(ggml_nelements(t), 0.0f); ggml_backend_tensor_set(t, z.data(), 0, z.size() * 4); }

static void comp_state_init(comp_layer_state & s, ggml_backend_t cpu, const comp_cfg & c, int ratio) {
    ggml_init_params rp = { ggml_tensor_overhead() * 16, nullptr, true };
    s.ctx = ggml_init(rp);
    s.ratio = ratio;
    s.n_max = c.max_seq / ratio;
    const int64_t coff = ratio == 4 ? 2 : 1;
    s.st.n_window = c.a.win;
    s.st.win_kv = ggml_new_tensor_2d(s.ctx, GGML_TYPE_F32, c.a.hd, c.a.win);
    s.st.comp.ratio = ratio; s.st.comp.head_dim = c.a.hd; s.st.comp.n_comp_max = s.n_max;
    s.st.comp.ring = ggml_new_tensor_2d(s.ctx, GGML_TYPE_F32, 2 * coff * c.a.hd, coff * ratio);
    s.st.comp.out  = ggml_new_tensor_2d(s.ctx, GGML_TYPE_F32, c.a.hd, s.n_max + 1);
    if (ratio == 4) {
        s.st.idx.ratio = 4; s.st.idx.head_dim = c.idx_dim; s.st.idx.n_comp_max = s.n_max;
        s.st.idx.ring = ggml_new_tensor_2d(s.ctx, GGML_TYPE_F32, 2 * 2 * c.idx_dim, 2 * ratio);
        s.st.idx.out  = ggml_new_tensor_2d(s.ctx, GGML_TYPE_F32, c.idx_dim, s.n_max + 1);
    }
    s.buf = ggml_backend_alloc_ctx_tensors(s.ctx, cpu);
    CHECK(s.buf);
    for (ggml_tensor * t : { s.st.win_kv, s.st.comp.ring, s.st.comp.out, s.st.idx.ring, s.st.idx.out }) if (t) zero_tensor(t);
}

static void comp_state_free(comp_layer_state & s) { ggml_backend_buffer_free(s.buf); ggml_free(s.ctx); }

// per-ubatch input tensors of a compressed layer (created in ctx0, uploaded after allocation)
struct comp_ubatch {
    dsv4_attn_host_inputs hi;
    dsv4_comp_host_inputs ci;
};

static void make_ubatch_inputs(ggml_context * ctx0, dsv4_attn_state & st, const comp_cfg & c, int ratio, int64_t pos0, int T, comp_ubatch & ub) {
    ub.hi = dsv4_attn_make_inputs(c.a.win, pos0, T);
    ub.ci = dsv4_comp_make_inputs(ratio, c.max_seq / ratio, pos0, T);
    st.pos      = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, T);
    st.neg_pos  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, T);
    st.mask     = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, c.a.win + T, T);
    st.ring_idx = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, std::min<int64_t>(T, c.a.win));
    auto & in = st.comp_in;
    in.ape_idx    = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, T);
    in.gather_idx = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ub.ci.rows * ub.ci.nb);
    in.pool_mask  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, ub.ci.rows, ub.ci.nb);
    in.comp_pos   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ub.ci.nb);
    in.write_idx  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, ub.ci.nb);
    in.ring_idx   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, std::min<int64_t>(T, ub.ci.rows));
    in.n_vis      = ub.ci.n_vis;
    in.pos        = st.pos;
    if (ub.ci.n_vis > 0) in.vis_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, ub.ci.n_vis, T);
    for (ggml_tensor * t : { st.pos, st.neg_pos, st.mask, st.ring_idx, in.ape_idx, in.gather_idx, in.pool_mask, in.comp_pos, in.write_idx, in.ring_idx, in.vis_mask }) {
        if (t) ggml_set_input(t);
    }
}

static void upload_ubatch_inputs(const dsv4_attn_state & st, const comp_ubatch & ub) {
    auto up = [](ggml_tensor * t, const void * d, size_t n) { if (t) { CHECK(ggml_nbytes(t) == n); ggml_backend_tensor_set(t, d, 0, n); } };
    up(st.pos, ub.hi.pos.data(), ub.hi.pos.size() * 4);
    up(st.neg_pos, ub.hi.neg_pos.data(), ub.hi.neg_pos.size() * 4);
    up(st.mask, ub.hi.mask.data(), ub.hi.mask.size() * 4);
    up(st.ring_idx, ub.hi.ring_idx.data(), ub.hi.ring_idx.size() * 8);
    const auto & in = st.comp_in;
    up(in.ape_idx, ub.ci.ape_idx.data(), ub.ci.ape_idx.size() * 4);
    up(in.gather_idx, ub.ci.gather_idx.data(), ub.ci.gather_idx.size() * 4);
    up(in.pool_mask, ub.ci.pool_mask.data(), ub.ci.pool_mask.size() * 4);
    up(in.comp_pos, ub.ci.comp_pos.data(), ub.ci.comp_pos.size() * 4);
    up(in.write_idx, ub.ci.write_idx.data(), ub.ci.write_idx.size() * 8);
    up(in.ring_idx, ub.ci.ring_idx.data(), ub.ci.ring_idx.size() * 8);
    if (in.vis_mask) up(in.vis_mask, ub.ci.vis_mask.data(), ub.ci.vis_mask.size() * 4);
}

struct comp_stream_opts {
    float sink_add = 0.0f;
    float eps = -1.0f;
    int64_t topk = -1;                          // -1: the fixture's idx_topk
    std::vector<float> * entries = nullptr;     // out: persistent compressed entries [n_ent][hd] after the stream
    std::vector<float> * idx_entries = nullptr; // out: persistent indexer entries [n_ent][idx_dim]
    std::vector<std::pair<int, int>> * actq_nodes = nullptr;   // out: (mode, block) of every GGML_OP_DSV4_ACTQ node of the first ubatch's graph
};

// The layer fed through build_dsv4_attn_layer in ubatches of the given sizes; returns the concatenated outputs.
static std::vector<float> run_comp_stream(llama_model & model, ggml_backend_t cpu, const fixtures & f, const comp_cfg & c, const std::string & fam, int ratio,
                                          const std::vector<float> & x, const std::vector<int> & chunks, const comp_stream_opts & o = {}) {
    set_comp_hparams(model, c, ratio);
    model.hparams.f_norm_rms_eps = o.eps > 0 ? o.eps : c.a.eps;
    comp_layer_state ls;
    comp_state_init(ls, cpu, c, ratio);
    std::vector<float> out;
    int64_t pos0 = 0;
    for (int T : chunks) {
        ggml_init_params ip = { 256u * 1024 * 1024, nullptr, true };
        ggml_context * ctx0 = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 65536, false);
        std::vector<ggml_tensor *> wt;
        std::vector<std::vector<float>> wdat;
        bind_weights(model, f, c, fam, ratio, o.sink_add, ctx0, wt, wdat);
        ggml_tensor * u = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, c.a.dim, T);
        ggml_set_input(u);
        dsv4_attn_state st = ls.st;
        for (ggml_tensor * t : wt) ggml_build_forward_expand(gf, t);
        st.n_topk = o.topk >= 0 ? o.topk : c.idx_topk;
        comp_ubatch ub;
        make_ubatch_inputs(ctx0, st, c, ratio, pos0, T, ub);
        dsv4_graph_ctx g{ model, ctx0, gf };
        g.act_sim = g_act_sim;
        ggml_tensor * res = build_dsv4_attn_layer(g, 0, u, &st);
        if (o.actq_nodes && pos0 == 0) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n = ggml_graph_node(gf, i);
                if (n->op == GGML_OP_DSV4_ACTQ) o.actq_nodes->push_back({ ((const int32_t *) n->op_params)[0], ((const int32_t *) n->op_params)[1] });
            }
        }
        ggml_set_output(res);
        ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        CHECK(ggml_gallocr_alloc_graph(galloc, gf));
        for (size_t i = 0; i < wt.size(); ++i) ggml_backend_tensor_set(wt[i], wdat[i].data(), 0, wdat[i].size() * 4);
        ggml_backend_tensor_set(u, x.data() + (size_t) pos0 * c.a.dim, 0, (size_t) T * c.a.dim * 4);
        upload_ubatch_inputs(st, ub);
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        std::vector<float> v((size_t) T * c.a.dim);
        ggml_backend_tensor_get(res, v.data(), 0, v.size() * 4);
        out.insert(out.end(), v.begin(), v.end());
        ggml_gallocr_free(galloc);
        ggml_free(ctx0);
        pos0 += T;
    }
    const int64_t n_ent = pos0 / ratio;
    if (o.entries) { o.entries->resize(n_ent * c.a.hd); if (n_ent) ggml_backend_tensor_get(ls.st.comp.out, o.entries->data(), 0, o.entries->size() * 4); }
    if (o.idx_entries && ratio == 4) { o.idx_entries->resize(n_ent * c.idx_dim); if (n_ent) ggml_backend_tensor_get(ls.st.idx.out, o.idx_entries->data(), 0, o.idx_entries->size() * 4); }
    comp_state_free(ls);
    return out;
}

static void expect_comp(const char * what, const std::vector<float> & got, const std::vector<float> & ref, double tol = COMP_TOL) {
    const double r = rel_diff(got, ref);
    printf("  %-52s rel diff %.3e (tol %.1e)\n", what, r, tol);
    CHECK(std::isfinite(r) && r < tol);
}

static std::string stream_name(int pre, int dec) { return "prefill " + std::to_string(pre) + " + " + std::to_string(dec) + " decodes"; }

// the reference streams of family fam ("r4" / "r128"): index, (prefill, decodes)
static std::vector<std::pair<int, int>> streams_of(const fixtures & f, const char * key) {
    std::vector<std::pair<int, int>> v;
    for (auto & s : f.cattn[key]) v.push_back({ s[0].get<int>(), s[1].get<int>() });
    return v;
}

static void test_compressor_matches_reference(llama_model & model, ggml_backend_t cpu, const fixtures & f, const char * fam, int ratio) {
    const comp_cfg c = get_comp_cfg(f);
    const auto streams = streams_of(f, ratio == 4 ? "r4_streams" : "r128_streams");
    const std::vector<float> x = f[std::string(fam) + ".x"];
    for (size_t i = 0; i < streams.size(); ++i) {
        const auto [pre, dec] = streams[i];
        const int n_ent = (pre + dec) / ratio;
        if (n_ent == 0) continue;
        // prefill in ubatches of 8 (blocks of 4 stay aligned) / 5 (cuts blocks) / one ubatch, then decodes
        std::set<int> seen;
        for (int chunk : { 5, 8, 1000 }) {
            if (!seen.insert(std::min(chunk, pre)).second) continue;   // the same partition twice
            std::vector<float> ent, ient;
            comp_stream_opts o; o.entries = &ent; o.idx_entries = &ient;
            run_comp_stream(model, cpu, f, c, fam, ratio, x, chunking(pre, chunk, dec), o);
            const std::string tag = std::string("s") + std::to_string(i) + " " + stream_name(pre, dec) + ", ubatch " + std::to_string(std::min(chunk, pre));
            expect_comp((tag + " entries").c_str(), ent, f[std::string(fam) + ".s" + std::to_string(i) + ".comp"]);
            if (ratio == 4) expect_comp((tag + " indexer entries (Hadamard)").c_str(), ient, f[std::string(fam) + ".s" + std::to_string(i) + ".idxcomp"]);
        }
    }
}

static void test_compressor_ratio4_overlap_matches_reference(llama_model & m, ggml_backend_t cpu, const fixtures & f) {
    printf("compressor_ratio4_overlap_matches_reference\n");
    test_compressor_matches_reference(m, cpu, f, "r4", 4);
}

static void test_compressor_ratio128_matches_reference(llama_model & m, ggml_backend_t cpu, const fixtures & f) {
    printf("compressor_ratio128_matches_reference\n");
    test_compressor_matches_reference(m, cpu, f, "r128", 128);
}

// ---- Indexer unit ----
struct idx_ubatch { int64_t pos0; int T; int64_t n_vis, k; std::vector<int32_t> idx; std::vector<float> mask, scores; };

static std::vector<idx_ubatch> run_indexer_stream(llama_model & model, ggml_backend_t cpu, const fixtures & f, const comp_cfg & c, const std::string & fam,
                                                   const std::vector<float> & x, const std::vector<int> & chunks, int64_t topk) {
    const int ratio = 4;
    set_comp_hparams(model, c, ratio);
    comp_layer_state ls;
    comp_state_init(ls, cpu, c, ratio);
    std::vector<idx_ubatch> res;
    int64_t pos0 = 0;
    for (int T : chunks) {
        ggml_init_params ip = { 256u * 1024 * 1024, nullptr, true };
        ggml_context * ctx0 = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 65536, false);
        std::vector<ggml_tensor *> wt;
        std::vector<std::vector<float>> wdat;
        bind_weights(model, f, c, fam, ratio, 0.0f, ctx0, wt, wdat);
        for (ggml_tensor * t : wt) ggml_build_forward_expand(gf, t);
        ggml_tensor * u = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, c.a.dim, T);
        ggml_set_input(u);
        dsv4_attn_state st = ls.st;
        comp_ubatch ub;
        make_ubatch_inputs(ctx0, st, c, ratio, pos0, T, ub);
        for (ggml_tensor * t : { st.pos, st.neg_pos, st.mask, st.ring_idx }) ggml_build_forward_expand(gf, t);
        for (ggml_tensor * t : { st.comp_in.ape_idx, st.comp_in.gather_idx, st.comp_in.pool_mask, st.comp_in.comp_pos, st.comp_in.write_idx, st.comp_in.ring_idx, st.comp_in.vis_mask }) {
            if (t) ggml_build_forward_expand(gf, t);
        }
        dsv4_graph_ctx g{ model, ctx0, gf };
        g.act_sim = g_act_sim;
        const auto & lw = model.layers[0].dsv4;
        ggml_tensor * qr = build_dsv4_norm(g, ggml_mul_mat(ctx0, lw.wq_a, u), lw.q_a_norm);
        ggml_tensor * vm = nullptr, * sc = nullptr, * idx = nullptr;
        if (ub.ci.n_vis > 0) {
            idx = build_dsv4_indexer(g, 0, u, qr, &st.idx, st.comp_in, topk, &vm, &sc);
            ggml_set_output(idx); ggml_set_output(vm); ggml_set_output(sc);
            ggml_build_forward_expand(gf, idx); ggml_build_forward_expand(gf, vm); ggml_build_forward_expand(gf, sc);
        } else {
            // no complete entry yet: the indexer still has to keep its compressor state
            ggml_tensor * w = build_dsv4_compressor(g, 0, u, &st.idx, st.comp_in, true);
            ggml_build_forward_expand(gf, w);
        }
        ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        CHECK(ggml_gallocr_alloc_graph(galloc, gf));
        for (size_t i = 0; i < wt.size(); ++i) ggml_backend_tensor_set(wt[i], wdat[i].data(), 0, wdat[i].size() * 4);
        ggml_backend_tensor_set(u, x.data() + (size_t) pos0 * c.a.dim, 0, (size_t) T * c.a.dim * 4);
        upload_ubatch_inputs(st, ub);
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        idx_ubatch r; r.pos0 = pos0; r.T = T; r.n_vis = ub.ci.n_vis; r.k = 0;
        if (idx) {
            r.k = idx->ne[0];
            r.idx.resize(ggml_nelements(idx)); ggml_backend_tensor_get(idx, r.idx.data(), 0, r.idx.size() * 4);
            r.mask.resize(ggml_nelements(vm));  ggml_backend_tensor_get(vm, r.mask.data(), 0, r.mask.size() * 4);
            r.scores.resize(ggml_nelements(sc)); ggml_backend_tensor_get(sc, r.scores.data(), 0, r.scores.size() * 4);
        }
        res.push_back(std::move(r));
        ggml_gallocr_free(galloc);
        ggml_free(ctx0);
        pos0 += T;
    }
    comp_state_free(ls);
    return res;
}

// Compares the selected SETS and the scores with the reference's one-shot prefill dump (tie-free Gaussian data).
static void check_indexer(const char * what, const std::vector<idx_ubatch> & got, const fixtures & f, const std::string & pre, int n_tok, int64_t topk, int ratio = 4) {
    const std::vector<float> ref_sc = f[pre + ".scores"], ref_tk = f[pre + ".topk"];
    const int64_t n_ent_all = ref_sc.size() / n_tok;
    const int64_t kref = ref_tk.size() / n_tok;
    CHECK(kref == std::min<int64_t>(topk, n_ent_all));
    double worst = 0, scmax = 0;
    for (float v : ref_sc) if (std::isfinite(v)) scmax = std::max(scmax, (double) std::fabs(v));
    int64_t n_sets = 0, n_valid = 0;
    for (const auto & u : got) {
        if (u.k == 0) continue;
        CHECK(u.k == std::min<int64_t>(topk, u.n_vis));
        for (int tt = 0; tt < u.T; ++tt) {
            const int64_t t = u.pos0 + tt, vis = (t + 1) / ratio;
            std::set<int> a, b;
            for (int j = 0; j < u.k; ++j) {
                const int idx = u.idx[(size_t) tt * u.k + j];
                CHECK(idx >= 0 && idx < u.n_vis);                              // never an out-of-range sentinel
                const float m = u.mask[(size_t) tt * u.k + j];
                CHECK(m == 0.0f || m == -INFINITY);
                if (m == 0.0f) { CHECK(idx < vis); a.insert(idx); }            // a valid slot is a complete entry
            }
            for (int64_t j = 0; j < kref; ++j) { const int v = (int) ref_tk[(size_t) t * kref + j]; if (v >= 0) b.insert(v); }
            CHECK((int64_t) b.size() == std::min<int64_t>(topk, vis));
            CHECK(a == b);
            n_sets++; n_valid += (int64_t) a.size();
            for (int64_t s = 0; s < u.n_vis; ++s) {
                const float gv = u.scores[(size_t) tt * u.n_vis + s], rv = ref_sc[(size_t) t * n_ent_all + s];
                if (std::isfinite(rv)) { CHECK(std::isfinite(gv)); worst = std::max(worst, (double) std::fabs(gv - rv) / scmax); }
                else CHECK(gv == rv);                                          // -inf where the entry is not complete
            }
        }
    }
    printf("  %-52s sets equal for %lld queries (%lld selected), scores rel diff %.3e (tol %.1e)\n", what, (long long) n_sets, (long long) n_valid, worst, COMP_TOL);
    CHECK(worst < COMP_TOL);
}

static void test_indexer_topk_matches_reference(llama_model & model, ggml_backend_t cpu, const fixtures & f) {
    printf("indexer_topk_matches_reference\n");
    const comp_cfg c = get_comp_cfg(f);
    const std::vector<float> x = f["r4.x"];
    for (int chunk : { 1000, 7, 4, 1 }) {
        const auto r = run_indexer_stream(model, cpu, f, c, "r4", x, chunking(210, chunk, 0), c.idx_topk);
        check_indexer(("top-4 of up to 52 entries, ubatch " + std::to_string(chunk)).c_str(), r, f, "r4", 210, c.idx_topk);
    }
    // top-k larger than the entry count: the reference keeps min(top-k, entries)
    const std::vector<float> xk = f["r4.k512.x"];
    const auto r = run_indexer_stream(model, cpu, f, c, "r4", xk, chunking(160, 13, 0), 512);
    check_indexer("top-512 of up to 40 entries, ubatch 13", r, f, "r4.k512", 160, 512);
}

// ---- sparse attention vs a dense masked softmax (host, double) ----
static void test_sparse_attn_equals_dense_masked(llama_model & model, ggml_backend_t cpu) {
    printf("sparse_attn_equals_dense_masked\n");
    const int64_t hd = 12, H = 3, T = 5, S = 9, N = 14, k = 6;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto rnd = [&](size_t n, float sc) { std::vector<float> v(n); for (auto & e : v) e = sc * nd(rng); return v; };
    const std::vector<float> q = rnd(hd * H * T, 1.0f), Kw = rnd(hd * S, 1.0f), Kc = rnd(hd * N, 1.0f), sink = rnd(H, 1.0f);
    std::vector<float> wmask(S * T, 0.0f), cmask_sh(N * T, 0.0f), cmask_g(k * T, 0.0f);
    std::vector<int32_t> cidx(k * T);
    for (auto & v : wmask) v = (rng() % 4 == 0) ? -INFINITY : 0.0f;
    for (auto & v : cmask_sh) v = (rng() % 3 == 0) ? -INFINITY : 0.0f;
    for (int64_t t = 0; t < T; ++t) {
        std::vector<int> perm(N);
        for (int i = 0; i < N; ++i) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int64_t j = 0; j < k; ++j) { cidx[t * k + j] = perm[j]; cmask_g[t * k + j] = (rng() % 4 == 0) ? -INFINITY : 0.0f; }
    }
    const float scale = 1.0f / std::sqrt((float) hd);
    // dense reference over [window S ; ALL N entries]: the additive mask is the selection (gathered mode: 0 only at the valid selected entries)
    auto dense = [&](bool gathered) {
        std::vector<float> o(hd * H * T, 0.0f);
        for (int64_t t = 0; t < T; ++t) for (int64_t h = 0; h < H; ++h) {
            std::vector<double> sel(N, -INFINITY), lg(S + N);
            if (!gathered) for (int64_t j = 0; j < N; ++j) sel[j] = cmask_sh[t * N + j];
            else for (int64_t j = 0; j < k; ++j) if (cmask_g[t * k + j] == 0.0f) sel[cidx[t * k + j]] = 0.0;
            for (int64_t s2 = 0; s2 < S + N; ++s2) {
                const float * key = s2 < S ? &Kw[s2 * hd] : &Kc[(s2 - S) * hd];
                const double m = s2 < S ? wmask[t * S + s2] : sel[s2 - S];
                double d = 0;
                for (int64_t e = 0; e < hd; ++e) d += (double) q[(t * H + h) * hd + e] * key[e];
                lg[s2] = d * scale + m;
            }
            double mx = sink[h];
            for (double v : lg) mx = std::max(mx, v);
            double den = std::exp(sink[h] - mx);
            for (double v : lg) den += std::exp(v - mx);
            for (int64_t s2 = 0; s2 < S + N; ++s2) {
                const float * key = s2 < S ? &Kw[s2 * hd] : &Kc[(s2 - S) * hd];
                const double p = std::exp(lg[s2] - mx) / den;
                for (int64_t e = 0; e < hd; ++e) o[(t * H + h) * hd + e] += (float) (p * key[e]);
            }
        }
        return o;
    };
    for (bool gathered : { false, true }) {
        ggml_init_params ip = { 64u * 1024 * 1024, nullptr, true };
        ggml_context * ctx0 = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 4096, false);
        auto in = [&](std::vector<int64_t> ne, ggml_type ty) { ggml_tensor * t = ggml_new_tensor(ctx0, ty, (int) ne.size(), ne.data()); ggml_set_input(t); return t; };
        ggml_tensor * tq = in({ hd, H, T }, GGML_TYPE_F32), * tkw = in({ hd, S }, GGML_TYPE_F32), * twm = in({ S, T }, GGML_TYPE_F32),
                    * tkc = in({ hd, N }, GGML_TYPE_F32), * tsk = in({ H }, GGML_TYPE_F32);
        ggml_tensor * tcm = gathered ? in({ k, T }, GGML_TYPE_F32) : in({ N, T }, GGML_TYPE_F32);
        ggml_tensor * tci = gathered ? in({ k, T }, GGML_TYPE_I32) : nullptr;
        dsv4_graph_ctx g{ model, ctx0, gf };
        g.act_sim = g_act_sim;
        ggml_tensor * o = build_dsv4_sparse_attn(g, tq, tkw, twm, tkc, tci, tcm, tsk, scale);
        ggml_set_output(o);
        ggml_build_forward_expand(gf, o);
        ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        CHECK(ggml_gallocr_alloc_graph(galloc, gf));
        auto up = [](ggml_tensor * t, const void * d) { ggml_backend_tensor_set(t, d, 0, ggml_nbytes(t)); };
        up(tq, q.data()); up(tkw, Kw.data()); up(twm, wmask.data()); up(tkc, Kc.data()); up(tsk, sink.data());
        up(tcm, gathered ? cmask_g.data() : cmask_sh.data());
        if (tci) up(tci, cidx.data());
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        std::vector<float> got(ggml_nelements(o));
        ggml_backend_tensor_get(o, got.data(), 0, got.size() * 4);
        ggml_gallocr_free(galloc);
        ggml_free(ctx0);
        const double r = rel_diff(got, dense(gathered));
        printf("  %-52s rel diff %.3e (tol %.1e)\n", gathered ? "gathered top-k entries vs dense masked" : "shared entries (ratio 128) vs dense masked", r, 1e-6);
        CHECK(r < 1e-6);
    }
}

// ---- layer level ----
static void test_compressed_matches_reference(llama_model & model, ggml_backend_t cpu, const fixtures & f, const char * fam, int ratio) {
    printf("compressed_layer_ratio%d_matches_reference\n", ratio);
    const comp_cfg c = get_comp_cfg(f);
    const std::vector<float> x = f[std::string(fam) + ".x"];
    const auto streams = streams_of(f, ratio == 4 ? "r4_streams" : "r128_streams");
    for (size_t i = 0; i < streams.size(); ++i) {
        const auto [pre, dec] = streams[i];
        const std::vector<float> ref = f[std::string(fam) + ".s" + std::to_string(i) + ".out"];
        std::set<int> seen;
        for (int chunk : { 1000, 8, 5, 1 }) {
            if (chunk == 1 && pre > 20) continue;
            if (!seen.insert(std::min(chunk, pre)).second) continue;
            const std::string tag = "s" + std::to_string(i) + " " + stream_name(pre, dec) + ", ubatch " + std::to_string(std::min(chunk, pre));
            expect_comp(tag.c_str(), run_comp_stream(model, cpu, f, c, fam, ratio, x, chunking(pre, chunk, dec)), ref);
        }
    }
}

// Review Focus 1: 3 tokens, no compressed entry exists (ratio 4 and 128): finite, equal to window-only attention
static void test_short_prompt_no_compressed_entries(llama_model & model, ggml_backend_t cpu, const fixtures & f) {
    printf("short_prompt_no_compressed_entries\n");
    const comp_cfg c = get_comp_cfg(f);
    for (auto [fam, ratio] : { std::pair<const char *, int>{ "r4", 4 }, { "r128", 128 } }) {
        const std::vector<float> x = f[std::string(fam) + ".x"];
        const std::vector<float> out = run_comp_stream(model, cpu, f, c, fam, ratio, x, { 3 });
        for (float v : out) CHECK(std::isfinite(v));
        expect_comp((std::string("ratio ") + std::to_string(ratio) + ": 3 tokens vs window-only reference").c_str(), out, f[std::string(fam) + ".winonly3"]);
        expect_comp((std::string("ratio ") + std::to_string(ratio) + ": 1 + 2 tokens vs window-only reference").c_str(), run_comp_stream(model, cpu, f, c, fam, ratio, x, { 1, 2 }), f[std::string(fam) + ".winonly3"]);
        // the first 3 outputs of every longer stream are the same window-only values (nothing is complete before position ratio - 1)
        if (ratio == 128) {
            auto s3 = f[std::string(fam) + ".s1.out"];
            s3.resize(3 * c.a.dim);
            expect_comp("ratio 128: stream 1 prefix == window-only", out, s3);
        }
    }
}

// Review Focus 2: any ubatch partition gives the one-shot result (blocks are cut at 1, 3, 5, 127 ...)
static void test_chunked_prefill_equals_oneshot(llama_model & model, ggml_backend_t cpu, const fixtures & f) {
    printf("chunked_prefill_equals_oneshot\n");
    const comp_cfg c = get_comp_cfg(f);
    struct cs { const char * fam; int ratio; int n; std::vector<std::vector<int>> parts; };
    const std::vector<cs> cases = {
        { "r4", 4, 200, { { 1, 3, 5, 127, 64 }, { 3, 1, 5, 7, 11, 13, 160 }, { 5, 5, 5, 185 }, { 2, 2, 196 }, { 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 13 } } },
        { "r128", 128, 300, { { 1, 3, 5, 127, 1, 100, 63 }, { 127, 1, 172 }, { 3, 124, 1, 2, 170 }, { 129, 171 }, { 255, 1, 44 } } },
    };
    for (const auto & cc : cases) {
        const std::vector<float> x = f[std::string(cc.fam) + ".x"];
        const auto one = run_comp_stream(model, cpu, f, c, cc.fam, cc.ratio, x, { cc.n });
        const auto ref_pre = streams_of(f, cc.ratio == 4 ? "r4_streams" : "r128_streams")[0];
        std::vector<float> ref = f[std::string(cc.fam) + ".s0.out"];
        ref.resize((size_t) cc.n * c.a.dim);   // the first n tokens of stream 0 are its prefill
        CHECK(ref_pre.first == cc.n);
        expect_comp((std::string(cc.fam) + ": one-shot vs reference").c_str(), one, ref);
        for (const auto & p : cc.parts) {
            int tot = 0; for (int v : p) tot += v;
            CHECK(tot == cc.n);
            std::string nm = std::string(cc.fam) + ": ubatches";
            for (size_t i = 0; i < std::min<size_t>(p.size(), 5); ++i) nm += " " + std::to_string(p[i]);
            if (p.size() > 5) nm += " ...";
            const auto got = run_comp_stream(model, cpu, f, c, cc.fam, cc.ratio, x, p);
            expect_comp((nm + " vs one-shot").c_str(), got, one);
            expect_comp((nm + " vs reference").c_str(), got, ref);
        }
    }
}

// Review Focus 3: top-512 with 40 entries
static void test_topk_larger_than_entries(llama_model & model, ggml_backend_t cpu, const fixtures & f) {
    printf("topk_larger_than_entries\n");
    const comp_cfg c = get_comp_cfg(f);
    const std::vector<float> x = f["r4.k512.x"];
    const std::vector<float> ref = f["r4.k512.out"];
    for (int chunk : { 1000, 13, 4, 1 }) {
        if (chunk == 1) continue;
        comp_stream_opts o; o.topk = 512;
        const auto out = run_comp_stream(model, cpu, f, c, "r4", 4, x, chunking(160, chunk, 6), o);
        for (float v : out) CHECK(std::isfinite(v));
        expect_comp(("top-512, 40 entries, prefill 160 + 6 decodes, ubatch " + std::to_string(std::min(chunk, 160))).c_str(), out, ref);
    }
    // and top-4 on the same data differs from top-512 (the selection is really in play)
    comp_stream_opts o4; o4.topk = 4;
    const auto out4 = run_comp_stream(model, cpu, f, c, "r4", 4, x, chunking(160, 1000, 6), o4);
    const double d = rel_diff(out4, ref);
    printf("  top-4 vs top-512 on the same stream differ by %.3e\n", d);
    CHECK(d > 100 * COMP_TOL);
}

static void test_compressed_sink_and_eps(llama_model & model, ggml_backend_t cpu, const fixtures & f) {
    printf("compressed_sink_and_eps\n");
    const comp_cfg c = get_comp_cfg(f);
    const auto s4 = streams_of(f, "r4_streams"), s128 = streams_of(f, "r128_streams");
    for (auto [fam, ratio] : { std::pair<const char *, int>{ "r4", 4 }, { "r128", 128 } }) {
        const auto [pre, dec] = (ratio == 4 ? s4 : s128)[0];
        const std::vector<float> x = f[std::string(fam) + ".x"];
        const auto ch = chunking(pre, 50, dec);
        comp_stream_opts o1; o1.sink_add = 1.0f;
        const auto bumped = run_comp_stream(model, cpu, f, c, fam, ratio, x, ch, o1);
        expect_comp((std::string(fam) + ": sink + 1.0 vs reference(sink + 1.0)").c_str(), bumped, f[std::string(fam) + ".s0.out_sink1"]);
        const auto base = run_comp_stream(model, cpu, f, c, fam, ratio, x, ch);
        std::vector<float> d(base.size());
        for (size_t i = 0; i < d.size(); ++i) d[i] = bumped[i] - base[i];
        const double change = max_abs(d) / max_abs(base);
        printf("  %s: sink + 1.0 changes the output by %.3e\n", fam, change);
        CHECK(change > 100 * COMP_TOL);
        comp_stream_opts oe; oe.eps = 1e-2f;
        expect_comp((std::string(fam) + ": eps 1e-2 (compressor norms, q, kv, per-head RMS)").c_str(), run_comp_stream(model, cpu, f, c, fam, ratio, x, ch, oe), f[std::string(fam) + ".s0.out_eps"]);
    }
}

// ---- the quantization the `gguf` reference emulates, against ggml's own mul_mat (Task 9C a) ----------------------------------------------------------
// Q8_0 weight x F32 activation (the activation is quantized to Q8_0 with the scale stored as F16), F16 weight x F32 activation (the activation becomes F16), MXFP4
// weight x F32 activation (Q8_0 again): the reference emulation is ref_layers.q8_act / half(). Random data, bit-identical inputs on both sides, so the only differences
// are the float summation order: ~1e-7 relative. Forgetting the F16 rounding of the block scale moves y by 2.0e-4 (measured in the generator), forgetting the activation
// quantization by 4.7e-3: both are far above Q8EMU_TOL.
static const double Q8EMU_TOL = 2e-6;

static std::vector<float> run_mul_mat_quant(ggml_backend_t cpu, ggml_type wtype, const std::vector<float> & w, int64_t K, int64_t N, const std::vector<float> & x, int64_t T) {
    ggml_init_params ip = { 64u * 1024 * 1024, nullptr, true };
    ggml_context * ctx0 = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 256, false);
    ggml_tensor * W = ggml_new_tensor_2d(ctx0, wtype, K, N);
    ggml_tensor * X = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, K, T);
    ggml_set_input(W); ggml_set_input(X);
    ggml_tensor * Y = ggml_mul_mat(ctx0, W, X);
    ggml_set_output(Y);
    ggml_build_forward_expand(gf, Y);
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
    CHECK(ggml_gallocr_alloc_graph(galloc, gf));
    std::vector<uint8_t> q(ggml_nbytes(W));
    if (wtype == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(w.data(), (ggml_fp16_t *) q.data(), (int64_t) w.size());
    } else {
        CHECK(ggml_quantize_chunk(wtype, w.data(), q.data(), 0, N, K, nullptr) == q.size());
    }
    ggml_backend_tensor_set(W, q.data(), 0, q.size());
    ggml_backend_tensor_set(X, x.data(), 0, x.size() * 4);
    CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
    std::vector<float> y((size_t) N * T);
    ggml_backend_tensor_get(Y, y.data(), 0, y.size() * 4);
    ggml_gallocr_free(galloc);
    ggml_free(ctx0);
    return y;
}

static void test_q8_emulation_matches_ggml_mul_mat(ggml_backend_t cpu, const fixtures & f) {
    printf("q8_emulation_matches_ggml_mul_mat\n");
    const int64_t T = 40, N = 48;
    auto check = [&](const char * what, ggml_type ty, const std::string & wkey, const std::string & xkey, const std::string & ykey, int64_t K) {
        const auto y = run_mul_mat_quant(cpu, ty, f[wkey], K, N, f[xkey], T);
        const double r = rel_diff(y, f[ykey]);
        printf("  %-52s rel diff %.3e (tol %.1e)\n", what, r, Q8EMU_TOL);
        CHECK(std::isfinite(r) && r < Q8EMU_TOL);
    };
    check("Q8_0 weight, F32 activation -> Q8_0 (F16 scale)", GGML_TYPE_Q8_0, "q8emu.w", "q8emu.x", "q8emu.y", 192);
    check("F16 weight, F32 activation -> F16", GGML_TYPE_F16, "q8emu.f16.w", "q8emu.f16.x", "q8emu.f16.y", 144);
    check("MXFP4 weight, F32 activation -> Q8_0 (F16 scale)", GGML_TYPE_MXFP4, "q8emu.mx.w", "q8emu.x", "q8emu.mx.y", 192);
}

// ---- GGML_OP_DSV4_ACTQ itself against the kernel-exact python implementation (ref_layers.act_quant_sim / fp4_sim) on the edge cases ----------------
// make_layer_fixtures.py actq_edge_cases: zero / signed-zero blocks, amax at and around the floor, amax = max * 2^j (the float32 product amax * (1/max) decides the rounded
// scale), every exact rounding tie of the format at scale 1, subnormal and huge values, NaN / Inf. float32 arithmetic with power-of-two scales is exact, so the result must
// be BIT-identical (NaN equal to NaN, the sign of a zero equal).
static bool same_bits_or_both_nan(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
    return a == b && std::signbit(a) == std::signbit(b);
}

static std::vector<float> run_actq(const llama_model & model, ggml_backend_t cpu, const std::vector<float> & x, int64_t block, int64_t rows, int mode, bool round_scale) {
    const std::vector<in_spec> ins = { { { block, rows }, &x } };
    auto outs = run_graph(model, cpu, true, ins, [&](const dsv4_graph_ctx & g, const std::vector<ggml_tensor *> & t) -> std::vector<ggml_tensor *> {
        return { ggml_dsv4_actq(g.ctx0, t[0], mode, (int) block, round_scale) };
    });
    return outs[0];
}

static void expect_bits(const char * what, const std::vector<float> & got, const std::vector<float> & ref, int64_t block) {
    CHECK(got.size() == ref.size());
    size_t bad = 0, first = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!same_bits_or_both_nan(got[i], ref[i])) { if (!bad++) first = i; }
    }
    printf("  %-44s %zu elements, %zu differ", what, got.size(), bad);
    if (bad) printf(" (first: block %zu element %zu: got %.9g ref %.9g)", first / block, first % block, got[first], ref[first]);
    printf("\n");
    CHECK(bad == 0);
}

static void test_actq_op_matches_python_edge_cases(llama_model & model, ggml_backend_t cpu, const fixtures & f) {
    printf("actq_op_matches_python_edge_cases\n");
    for (const auto & [name, mode, block] : { std::tuple<const char *, int, int64_t>{ "fp8", GGML_DSV4_ACTQ_FP8_E4M3, 64 }, { "fp4", GGML_DSV4_ACTQ_FP4_E2M1, 32 } }) {
        const std::vector<float> x = f[std::string("actq.") + name + ".in"];
        const int64_t rows = (int64_t) x.size() / block;
        expect_bits((std::string(name) + " (ue8m0 scale)").c_str(), run_actq(model, cpu, x, block, rows, mode, true), f[std::string("actq.") + name + ".out"], block);
        if (mode == GGML_DSV4_ACTQ_FP8_E4M3) {
            expect_bits("fp8 (non-rounded scale)", run_actq(model, cpu, x, block, rows, mode, false), f["actq.fp8.out_nors"], block);
        }
    }
    // a wrong block size is a different function: block 32 on the fp8 fixture must NOT reproduce it (the mutation "block 32 instead of 64")
    {
        const std::vector<float> x = f["actq.fp8.in"];
        const auto wrong = run_actq(model, cpu, x, 32, (int64_t) x.size() / 32, GGML_DSV4_ACTQ_FP8_E4M3, true);
        const auto ref = f["actq.fp8.out"];
        size_t diff = 0;
        for (size_t i = 0; i < ref.size(); ++i) diff += !same_bits_or_both_nan(wrong[i], ref[i]);
        printf("  fp8 with block 32 instead of 64 differs in %zu elements\n", diff);
        CHECK(diff >= 30);
    }
}

// ---- the activation-quantization simulations (Task 9C) ---------------------------------------------------------------------------
// Reference: ref_layers with fp8_sim_kv / fp4 on (kernel-exact act_quant_sim / fp4_sim, make_layer_fixtures.py "sim.*"). Each simulation individually and both.
// A fp8 / fp4 rounding boundary hit by the 1e-7 float noise of the graph would move one element by a whole quantization step (6 % of it for e4m3): the
// fixtures are fixed (seeded), and the tolerance is the plain one, so this test measures that no such flip occurs in these streams.
static void test_act_sim_attn_ratio0_matches_reference(llama_model & model, ggml_backend_t cpu, const fixtures & f) {
    printf("act_sim_attn_ratio0_matches_reference\n");
    const attn_run_cfg c = get_attn_cfg(f);
    set_attn_hparams(model, c);
    const std::vector<float> x = f["attn.x"];
    const int pre_a = f.attn["pre_a"], dec_a = f.attn["dec_a"], pre_b = f.attn["pre_b"], dec_b = f.attn["dec_b"];
    g_act_sim = DSV4_ACT_SIM_FP8;
    const auto a8 = run_attn_stream(model, cpu, f, c, x, chunking(pre_a, 8, dec_a), 0.0f);
    expect_attn("fp8 sim: prefill 8 + 12 decodes", a8, f["sim.attn.out_a_fp8"]);
    const auto b8 = run_attn_stream(model, cpu, f, c, x, chunking(pre_b, 200, dec_b), 0.0f);
    expect_attn("fp8 sim: prefill 200 + 10 decodes", b8, f["sim.attn.out_b_fp8"]);
    expect_attn("fp8 sim: prefill 200 as 25 x 8 + 10 decodes (quantized ring)", run_attn_stream(model, cpu, f, c, x, chunking(pre_b, 8, dec_b), 0.0f), f["sim.attn.out_b_fp8"]);
    // fp4 alone changes nothing on a ratio-0 layer (no indexer): the plain fixture
    g_act_sim = DSV4_ACT_SIM_FP4;
    expect_attn("fp4 sim only: ratio 0 layer unchanged", run_attn_stream(model, cpu, f, c, x, chunking(pre_a, 8, dec_a), 0.0f), f["attn.out_a"]);
    g_act_sim = 0;
    // the simulation is not vacuous: it moves the output far above the tolerance
    const double eff = rel_diff(a8, f["attn.out_a"]);
    printf("  fp8 sim moves the layer output by %.3e (tol %.1e)\n", eff, ATTN_TOL);
    CHECK(eff > 1000 * ATTN_TOL);
}

static void test_act_sim_compressed_matches_reference(llama_model & model, ggml_backend_t cpu, const fixtures & f, const char * fam0, int ratio) {
    printf("act_sim_compressed_ratio%d_matches_reference\n", ratio);
    const comp_cfg c = get_comp_cfg(f);
    const auto streams = streams_of(f, ratio == 4 ? "r4_streams" : "r128_streams");
    struct mode { const char * tag; int mask; };
    std::vector<mode> modes = { { "fp8", DSV4_ACT_SIM_FP8 } };
    if (ratio == 4) { modes.push_back({ "fp4", DSV4_ACT_SIM_FP4 }); modes.push_back({ "both", DSV4_ACT_SIM_FP8 | DSV4_ACT_SIM_FP4 }); }
    // "<fam>p": the weight family whose norm weights make the two halves of an fp8 block differ by 64x (see make_layer_fixtures.py)
    for (const std::string fam : { std::string(fam0), std::string(fam0) + "p" }) {
        const std::vector<float> x = f[fam + ".x"];
        // the "p" family has 64x larger kv channels in half of every block: the same float noise (1e-7 relative) is amplified there (measured 4e-6 vs 4e-7)
        const double tol = fam == fam0 ? COMP_TOL : 2e-5;
        for (int si : { 0, 3 }) {
            const auto [pre, dec] = streams[si];
            for (const mode & m : modes) {
                for (int chunk : { 1000, 5 }) {
                    g_act_sim = m.mask;
                    std::vector<float> ent, ient;
                    comp_stream_opts o; o.entries = &ent; o.idx_entries = &ient;
                    const auto out = run_comp_stream(model, cpu, f, c, fam, ratio, x, chunking(pre, chunk, dec), o);
                    g_act_sim = 0;
                    const std::string key = "sim." + fam + "." + m.tag + ".s" + std::to_string(si);
                    const std::string tag = fam + " " + m.tag + " s" + std::to_string(si) + " " + stream_name(pre, dec) + ", ubatch " + std::to_string(std::min(chunk, pre));
                    expect_comp((tag + " output").c_str(), out, f[key + ".out"], tol);
                    expect_comp((tag + " entries").c_str(), ent, f[key + ".comp"], tol);
                    if (ratio == 4) expect_comp((tag + " indexer entries").c_str(), ient, f[key + ".idxcomp"], tol);
                    // non-vacuous: the simulation moves the layer output / the entries it acts on
                    const double eff = rel_diff(out, f[key + ".base"]);
                    printf("    effect of %s on the layer output %.3e\n", m.tag, eff);
                    if (!(ratio == 4 && si == 3 && m.mask == DSV4_ACT_SIM_FP4)) CHECK(eff > 100 * COMP_TOL);   // s3 has <= top-k entries: fp4 alone selects the same set
                }
            }
        }
    }
}

// Where the graph applies the simulations, and with which block (a fp8 block of 32 instead of 64 is the SAME function on all but the data of a dynamic range above
// 2^17 within one block, since an e4m3 rounding with a power-of-two scale is scale invariant: the numeric tests cannot see it, so the nodes are checked directly).
// make_layer_fixtures.py: head_dim 136, rope 8 -> 128 nope dims -> fp8 block 64; the indexer rows are 32 wide -> fp4 block 32.
static void test_act_sim_graph_nodes(llama_model & model, ggml_backend_t cpu, const fixtures & f) {
    printf("act_sim_graph_nodes\n");
    const comp_cfg c = get_comp_cfg(f);
    CHECK(dsv4_fp8_block(448) == 64 && dsv4_fp8_block(128) == 64 && dsv4_fp8_block(36) == 4 && DSV4_FP4_BLOCK == 32);   // production nope width 448 = 7 blocks of 64
    CHECK(c.a.hd - c.a.rd == 128);
    struct want { int ratio, mask, n8, n4; };
    for (const want & w : { want{ 4, 0, 0, 0 }, want{ 4, DSV4_ACT_SIM_FP8, 2, 0 }, want{ 4, DSV4_ACT_SIM_FP4, 0, 2 }, want{ 4, 3, 2, 2 },
                            want{ 128, 0, 0, 0 }, want{ 128, 3, 2, 0 } }) {
        const std::string fam = w.ratio == 4 ? "r4" : "r128";
        g_act_sim = w.mask;
        std::vector<std::pair<int, int>> nodes;
        comp_stream_opts o; o.actq_nodes = &nodes;
        run_comp_stream(model, cpu, f, c, fam, w.ratio, f[fam + ".x"], { 30 }, o);
        g_act_sim = 0;
        int n8 = 0, n4 = 0;
        for (const auto & [mode, block] : nodes) {
            if (mode == GGML_DSV4_ACTQ_FP8_E4M3) { ++n8; CHECK(block == 64); } else { ++n4; CHECK(block == 32); }
        }
        printf("  ratio %d, simulations %d: %d fp8 nodes (block 64), %d fp4 nodes (block 32)\n", w.ratio, w.mask, n8, n4);
        CHECK(n8 == w.n8 && n4 == w.n4);   // kv + compressed entries; indexer q + indexer entries
    }
}

// DSV4_TEST_ONLY=<substring>: run only the tests whose name contains it (mutation checks against one test at a time)
static bool want(const char * name) {
    const char * only = getenv("DSV4_TEST_ONLY");
    return !only || !*only || strstr(name, only) != nullptr;
}

int main() {
    const char * dir = getenv("DSV4_LAYER_FIXTURES");
    if (!dir || !*dir) {
        printf("SKIP (DSV4_LAYER_FIXTURES not set; generate with tests/deepseek4/make_layer_fixtures.py)\n");
        return 0;
    }
    const int nt = std::max(1, (int) std::min(8u, std::thread::hardware_concurrency()));
    llama_backend_init();
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, nt);

    const fixtures f = load_fixtures(dir);
    std::unique_ptr<llama_model> model_ptr(llama_model_create(LLM_ARCH_DEEPSEEK4, llama_model_default_params()));
    llama_model & model = *model_ptr;
    set_hparams(model, f);
    if (want("test_hc_pre_matches_reference")) test_hc_pre_matches_reference(model, cpu, f);
    if (want("test_hc_post_matches_reference")) test_hc_post_matches_reference(model, cpu, f);
    if (want("test_hc_head_matches_reference")) test_hc_head_matches_reference(model, cpu, f);
    if (want("test_sinkhorn_rows_cols_sum_to_one")) test_sinkhorn_rows_cols_sum_to_one(model, cpu, f);
    if (want("test_attn_ratio0_matches_reference")) test_attn_ratio0_matches_reference(model, cpu, f);
    if (want("test_attn_sink_sensitivity")) test_attn_sink_sensitivity(model, cpu, f);
    if (want("test_q8_emulation")) test_q8_emulation_matches_ggml_mul_mat(cpu, f);
    if (want("test_actq_op")) test_actq_op_matches_python_edge_cases(model, cpu, f);
    if (want("test_act_sim_attn_ratio0")) test_act_sim_attn_ratio0_matches_reference(model, cpu, f);
    if (want("test_compressor_ratio4_overlap_matches_reference")) test_compressor_ratio4_overlap_matches_reference(model, cpu, f);
    if (want("test_compressor_ratio128_matches_reference")) test_compressor_ratio128_matches_reference(model, cpu, f);
    if (want("test_indexer_topk_matches_reference")) test_indexer_topk_matches_reference(model, cpu, f);
    if (want("test_sparse_attn_equals_dense_masked")) test_sparse_attn_equals_dense_masked(model, cpu);
    if (want("test_compressed_layer_ratio4")) test_compressed_matches_reference(model, cpu, f, "r4", 4);
    if (want("test_compressed_layer_ratio128")) test_compressed_matches_reference(model, cpu, f, "r128", 128);
    if (want("test_short_prompt_no_compressed_entries")) test_short_prompt_no_compressed_entries(model, cpu, f);
    if (want("test_chunked_prefill_equals_oneshot")) test_chunked_prefill_equals_oneshot(model, cpu, f);
    if (want("test_topk_larger_than_entries")) test_topk_larger_than_entries(model, cpu, f);
    if (want("test_compressed_sink_and_eps")) test_compressed_sink_and_eps(model, cpu, f);
    if (want("test_act_sim_graph_nodes")) test_act_sim_graph_nodes(model, cpu, f);
    if (want("test_act_sim_compressed_ratio4")) test_act_sim_compressed_matches_reference(model, cpu, f, "r4", 4);
    if (want("test_act_sim_compressed_ratio128")) test_act_sim_compressed_matches_reference(model, cpu, f, "r128", 128);
    printf("test-deepseek4-layers: PASS\n");
    ggml_backend_free(cpu);
    return 0;
}
