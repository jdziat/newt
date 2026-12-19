// DeepSeek V4 Flash MoE (build_dsv4_moe) and the full model graph (build_dsv4_model_graph) on the real tiny GGUFs of tests/deepseek4/make_tiny_gguf.py,
// against tests/deepseek4/ref_layers.py RefModel (an independent PyTorch forward from the safetensors checkpoint; fixtures:
// tests/deepseek4/make_model_fixtures.py). Needs DSV4_TEST_GGUF = the directory holding the GGUFs AND model_fixtures.{json,bin}; prints SKIP without it.
// DSV4_TEST_ONLY=<substring> runs only the tests whose name contains it (mutation checks one test at a time).
//
// Two models. dsv4-tiny.gguf is what `convert --outtype q8_0` makes: Q8_0 / F16 attention, shared-expert, embedding and head weights, MXFP4 experts. ggml's CPU
// matmul quantizes the ACTIVATION to Q8_0 (blocks of 32) in front of every quantized weight, and a value that lands within float noise of a rounding boundary
// flips one quantization step. RefModel models exactly that, so the q8 expectations are quantization aware, but no implementation can reproduce the flips:
// the reference's own float32 vs float64 clones differ by 1.9e-2 (base20) / 9.2e-3 (stress20) of max|logit| (make_model_fixtures.py; a single flipped
// element moves one attention output by 3e-3, and a 1e-7 relative perturbation flips ~1 in 8000 elements). The tests on that file therefore use Q8_TOL.
// dsv4-tiny-f32.gguf (`--outtype f32`) is the sharp control: every dense weight exact, only the MXFP4 experts quantize their activation (and rarely flip):
// reference f32 vs f64 gap 4.8e-7 (base20, stress20), 1.0e-2 (long150: ~900 token-layers of expert activations to flip in). The tolerances below are set from
// the measured C++ vs reference gaps (printed by every run); task-8-report.md has the table and the mutation results.
#include "llama.h"
#include "llama-model.h"
#include "models/models.h"
#include "llama-dsv4-dump.h"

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
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)

// Measured C++ vs reference (max |diff| / max |ref|): MoE layer 1.2e-7 .. 2.6e-7; full model f32 control 20 tokens 6.1e-7 (reference f32 vs f64: 4.8e-7);
// 150 tokens 9.1e-3 (reference f32 vs f64: 1.0e-2); Q8_0 model 1.7e-2 / 1.1e-2 (reference f32 vs f64: 1.9e-2 / 9.2e-3); decode vs prefill 1.5e-7 .. 2.3e-7.
static const double MOE_TOL  = 5e-6;   // one MoE layer, exact dense weights: 19x the largest observed gap
static const double F32_TOL  = 1e-5;   // full model, f32 control GGUF, 20 tokens: 16x the observed gap, 21x the reference's own f32 vs f64 gap
static const double LONG_TOL = 5e-2;   // full model, f32 control GGUF, 150 tokens: 5x the reference's own f32 vs f64 gap (activation-quantization flips)
static const double Q8_TOL   = 6e-2;   // full model, Q8_0 GGUF: 3x the reference's own f32 vs f64 gap
static const double STEP_TOL = 2e-6;   // decode vs prefill (one graph code, f32 control GGUF): 9x the observed gap

static int g_threads = 4;
// Task 11.5: DSV4_TEST_BACKEND=Vulkan0 runs the whole-model tests (test_tiny_model_logits_match_reference, act_sim, decode_equals_prefill, layer_subset: everything that goes through
// run_model) with the weights and the persistent states in that device's buffers and the graph through a [device, cpu] scheduler (DSV4_ACTQ falls back to the CPU).
// The CPU fixtures are then matched within DSV4_TEST_TOL_SCALE x the CPU tolerance (default 1; the device rounds the MoE differently: MXFP4 mat-vec in float, prefill in F16).
// Select the tests with DSV4_TEST_ONLY: the MoE / census unit tests build graphs on the CPU backend only.
static ggml_backend_t g_dev = nullptr;
static llama_model * g_probe_model = nullptr;   // any loaded model: the probes only need a context to hang the graph on
static double g_tol_scale = 1.0;

static void quiet_log(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr);
}

// ---- helpers ---------------------------------------------------------------------------------------------------------------------
static double max_abs(const std::vector<float> & a) { double m = 0; for (float x : a) { if (!std::isfinite(x)) return INFINITY; m = std::max(m, (double) std::fabs(x)); } return m; }
// NaN counts as an infinite difference (std::max(d, NaN) would silently keep d)
static double rel_diff(const std::vector<float> & a, const std::vector<float> & ref) {
    CHECK(a.size() == ref.size());
    double d = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double e = std::fabs((double) a[i] - (double) ref[i]);
        if (!(e <= INFINITY)) return INFINITY;
        d = std::max(d, e);
    }
    return d / max_abs(ref);
}
static double rms_rel(const std::vector<float> & a, const std::vector<float> & ref) {
    double s = 0, r = 0;
    for (size_t i = 0; i < a.size(); ++i) { const double e = (double) a[i] - (double) ref[i]; s += e * e; r += (double) ref[i] * ref[i]; }
    return std::sqrt(s / std::max(r, 1e-300));
}
static void expect_close(const char * what, const std::vector<float> & got, const std::vector<float> & ref, double tol) {
    const double r = rel_diff(got, ref);
    printf("  %-40s max-rel diff %.3e  rms-rel %.3e  (tol %.0e%s)\n", what, r, rms_rel(got, ref), tol * g_tol_scale, g_dev ? ", device" : "");
    CHECK(r < tol * g_tol_scale);
}

struct fixtures {
    nlohmann::json sc;
    std::vector<float> bin;
    std::map<std::string, std::pair<size_t, size_t>> at;
    std::vector<float> operator[](const std::string & n) const {
        auto it = at.find(n);
        CHECK(it != at.end());
        return std::vector<float>(bin.begin() + it->second.first, bin.begin() + it->second.first + it->second.second);
    }
    std::vector<int32_t> ints(const std::string & n) const { auto v = (*this)[n]; return std::vector<int32_t>(v.begin(), v.end()); }
    double scalar(const std::string & n) const { CHECK(sc.contains(n)); return sc[n].get<double>(); }
};

static fixtures load_fixtures(const std::string & dir) {
    fixtures f;
    std::ifstream js(dir + "/model_fixtures.json");
    CHECK(js.good());
    nlohmann::json j = nlohmann::json::parse(js);
    f.sc = j["scalars"];
    for (auto & [name, v] : j["tensors"].items()) {
        size_t n = 1;
        for (auto & d : v["shape"]) n *= (size_t) d.get<int64_t>();
        f.at[name] = { (size_t) v["offset"].get<int64_t>(), n };
    }
    std::ifstream bin(dir + "/model_fixtures.bin", std::ios::binary | std::ios::ate);
    CHECK(bin.good());
    const size_t bytes = (size_t) bin.tellg();
    f.bin.resize((bytes + 3) / 4);  // round up: read() below writes all `bytes` bytes
    bin.seekg(0);
    bin.read((char *) f.bin.data(), bytes);
    return f;
}

static llama_model * load(const std::string & path) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = g_dev ? 99 : 0;
    mp.load_mode     = LLAMA_LOAD_MODE_NONE;
    llama_model * m = llama_model_load_from_file(path.c_str(), mp);
    CHECK(m != nullptr);
    return m;
}

static ggml_gallocr_t new_galloc(ggml_backend_t cpu) { return ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu)); }

// ---- MoE unit runs -----------------------------------------------------------------------------------------------------------------
// a graph context with an explicit DSV4_FUSE_* mask (-1 follows the environment: LLAMA_DSV4_FUSED / LLAMA_DSV4_FUSE_*)
static dsv4_graph_ctx make_g(llama_model & m, ggml_context * ctx0, ggml_cgraph * gf, int fuse = -1) {
    dsv4_graph_ctx g{ m, ctx0, gf };
    g.fuse = fuse;
    return g;
}

struct moe_out { std::vector<float> out, weights, routed, shared; std::vector<int32_t> idx; };

static moe_out run_moe(llama_model & m, ggml_backend_t cpu, int il, const std::vector<float> & u, const std::vector<int32_t> & tok) {
    const int64_t E = m.hparams.n_embd, T = (int64_t) tok.size();
    CHECK((int64_t) u.size() == E * T);
    ggml_init_params ip = { 64u * 1024 * 1024, nullptr, true };
    ggml_context * ctx0 = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 4096, false);
    ggml_tensor * ut = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, E, T);
    ggml_tensor * tt = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, T);
    ggml_set_input(ut);
    ggml_set_input(tt);
    dsv4_graph_ctx g = make_g(m, ctx0, gf);
    dsv4_moe_debug dbg;
    ggml_tensor * y = build_dsv4_moe(g, il, ut, tt, &dbg);
    for (ggml_tensor * t : { y, dbg.idx, dbg.weights, dbg.routed, dbg.shared }) { ggml_set_output(t); ggml_build_forward_expand(gf, t); }
    ggml_gallocr_t galloc = new_galloc(cpu);
    CHECK(ggml_gallocr_alloc_graph(galloc, gf));
    ggml_backend_tensor_set(ut, u.data(), 0, u.size() * 4);
    if (tt->buffer) ggml_backend_tensor_set(tt, tok.data(), 0, tok.size() * 4);   // a bias-routed layer never reads the token ids
    CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
    auto get = [](ggml_tensor * t) { std::vector<float> v(ggml_nelements(t)); ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4); return v; };
    moe_out r;
    r.out = get(y); r.weights = get(dbg.weights); r.routed = get(dbg.routed); r.shared = get(dbg.shared);
    r.idx.resize(ggml_nelements(dbg.idx));
    ggml_backend_tensor_get(dbg.idx, r.idx.data(), 0, r.idx.size() * 4);
    ggml_gallocr_free(galloc);
    ggml_free(ctx0);
    return r;
}

// overwrite a model tensor (F32) for the duration of a scope; restores the original on destruction
struct tensor_override {
    ggml_tensor * t; std::vector<float> saved;
    tensor_override(ggml_tensor * t, const std::vector<float> & v) : t(t), saved(v.size()) {
        CHECK(t->type == GGML_TYPE_F32 && (size_t) ggml_nelements(t) == v.size());
        ggml_backend_tensor_get(t, saved.data(), 0, saved.size() * 4);
        ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4);
    }
    ~tensor_override() { ggml_backend_tensor_set(t, saved.data(), 0, saved.size() * 4); }
};

static void expect_moe(const char * tag, const moe_out & got, const fixtures & f, const std::string & pre) {
    char buf[96];
    CHECK(got.idx == f.ints(pre + ".idx"));
    printf("  %-40s experts equal for all %zu rows\n", (std::string(tag) + " idx").c_str(), got.idx.size() / 2);
    snprintf(buf, sizeof buf, "%s routing weights", tag);
    expect_close(buf, got.weights, f[pre + ".weights"], MOE_TOL);
    snprintf(buf, sizeof buf, "%s output", tag);
    expect_close(buf, got.out, f[pre + ".out"], MOE_TOL);
}

static void test_moe_sqrtsoftplus_selection_bias_matches_reference(llama_model & m, ggml_backend_t cpu, const fixtures & f) {
    printf("moe_sqrtsoftplus_selection_bias_matches_reference\n");
    const auto u = f["moe.u"];
    const auto tok = f.ints("moe.tok");
    // the checkpoint's own bias
    expect_moe("own bias", run_moe(m, cpu, 3, u, tok), f, "moe.own");
    // a strong override: the selection must follow the biased scores, the weights the UNBIASED ones (RefModel: weights sum to route_scale)
    tensor_override ov(m.layers[3].dsv4.exp_probs_b, f["moe.bias_ov"]);
    moe_out r = run_moe(m, cpu, 3, u, tok);
    expect_moe("override bias", r, f, "moe.bias");
    const auto nob = f.ints("moe.nobias.idx");
    int changed = 0;
    for (size_t t = 0; t < tok.size(); ++t) {
        std::vector<int32_t> a(r.idx.begin() + 2 * t, r.idx.begin() + 2 * t + 2), b(nob.begin() + 2 * t, nob.begin() + 2 * t + 2);
        std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
        changed += a != b;
    }
    printf("  the bias changes the chosen experts of %d / %zu rows\n", changed, tok.size());
    CHECK(changed >= 3);
    // route_scale: weights of the selected experts sum to expert_weights_scale for every row (renormalised from the unbiased scores, then scaled)
    for (size_t t = 0; t < tok.size(); ++t) {
        CHECK(std::fabs(r.weights[2 * t] + r.weights[2 * t + 1] - m.hparams.expert_weights_scale) < 1e-5);
    }
}

static void test_moe_hash_layer_uses_tid2eid(llama_model & m, ggml_backend_t cpu, const fixtures & f) {
    printf("moe_hash_layer_uses_tid2eid\n");
    const auto u = f["moe.u"];
    const auto tok = f.ints("moe.tok");
    CHECK(m.hparams.dsv4_is_hash_layer(0) && !m.layers[0].dsv4.exp_probs_b);
    moe_out r = run_moe(m, cpu, 0, u, tok);
    expect_moe("hash layer 0", r, f, "moe.hash");
    // the experts are the model's own tid2eid rows, token by token
    const ggml_tensor * t2e = m.layers[0].dsv4.gate_tid2eid;
    std::vector<int32_t> table(ggml_nelements(t2e));
    ggml_backend_tensor_get(t2e, table.data(), 0, table.size() * 4);
    const int64_t n_used = t2e->ne[0];
    for (size_t t = 0; t < tok.size(); ++t) {
        for (int64_t k = 0; k < n_used; ++k) CHECK(r.idx[t * n_used + k] == table[(size_t) tok[t] * n_used + k]);
    }
    CHECK(f.ints("moe.hash.tid2eid") == table);   // and that table is the checkpoint's
    // route_scale is read from the file, not assumed: 1.0 instead of 1.5
    const float save = m.hparams.expert_weights_scale;
    m.hparams.expert_weights_scale = 1.0f;
    moe_out r1 = run_moe(m, cpu, 0, u, tok);
    m.hparams.expert_weights_scale = save;
    expect_close("hash layer 0, route_scale 1.0", r1.out, f["moe.hash.out_scale1"], MOE_TOL);
    CHECK(rel_diff(r1.out, r.out) > 0.05);
}

static void test_swiglu_limit_clamps_up_both_sides_gate_above_only(llama_model & m, ggml_backend_t cpu, const fixtures & f) {
    printf("swiglu_limit_clamps_up_both_sides_gate_above_only\n");
    const auto u = f["moe.sw.u"];
    const auto tok = f.ints("moe.tok");
    tensor_override ov(m.layers[3].dsv4.exp_probs_b, f["moe.bias_ov"]);
    const float save = m.hparams.dsv4_swiglu_limit;
    m.hparams.dsv4_swiglu_limit = (float) f.scalar("moe_sw_limit");
    moe_out lim = run_moe(m, cpu, 3, u, tok);
    m.hparams.dsv4_swiglu_limit = 0.0f;
    moe_out nolim = run_moe(m, cpu, 3, u, tok);
    m.hparams.dsv4_swiglu_limit = save;
    // the reference (RefModel.moe with swiglu_limit): up to +-L, gate to <= L, routed AND shared; 25% of every side is beyond L
    expect_moe("limit binding", lim, f, "moe.sw");
    expect_close("no limit", nolim.out, f["moe.sw.out_nolimit"], MOE_TOL);
    const double effect = rel_diff(lim.out, nolim.out);
    printf("  the limit changes the output by %.3f (reference: %.3f); the wrong-clamp references differ from the right one by %.2e (gate clamped below), %.2e (up clamped above only), %.2e (gate / up swapped)\n",
           effect, f.scalar("moe_sw_limit_effect"), f.scalar("moe_sw_variant_gate_both_effect"), f.scalar("moe_sw_variant_up_hi_only_effect"), f.scalar("moe_sw_variant_swapped_effect"));
    CHECK(effect > 0.5);
    // the shared expert is clamped too: its output moves between the two runs
    CHECK(rel_diff(lim.shared, nolim.shared) > 0.05);
    CHECK(f.scalar("moe_sw_variant_gate_both_effect") > 0.05 && f.scalar("moe_sw_variant_up_hi_only_effect") > 0.05 && f.scalar("moe_sw_variant_swapped_effect") > 0.05);
}

// The PRODUCTION swiglu_limit (Task 12.5, step 3): 10.0, the value the converter writes from the real config and the loader reads (model.py:605-607). The tiny model's
// activations are ~1, so on ordinary inputs the clamp never fires at 10; the fixture scales the (normalised) input until 25-28% of the routed + shared gate / up
// pre-activations are beyond +-10 on EVERY side (asserted from the recorded stats below), then records the reference with and without the limit.
static void test_swiglu_limit_production_binds(llama_model & m, ggml_backend_t cpu, const fixtures & f) {
    printf("swiglu_limit_production_binds\n");
    CHECK(m.hparams.dsv4_swiglu_limit == 10.0f);   // as loaded from the GGUF, not overridden
    CHECK(f.scalar("moe_psw_limit") == 10.0);
    const double fr_up_hi = f.scalar("moe_psw_up_hi"), fr_up_lo = f.scalar("moe_psw_up_lo"), fr_g_hi = f.scalar("moe_psw_gate_hi"), fr_g_lo = f.scalar("moe_psw_gate_lo");
    printf("  input scale %.0f: share of the routed + shared pre-activations beyond +-10: up above %.3f, up below %.3f, gate above %.3f, gate below %.3f\n",
           f.scalar("moe_psw_input_scale"), fr_up_hi, fr_up_lo, fr_g_hi, fr_g_lo);
    CHECK(fr_up_hi > 0.15 && fr_up_lo > 0.15 && fr_g_hi > 0.15 && fr_g_lo > 0.15);
    const auto u = f["moe.psw.u"];
    const auto tok = f.ints("moe.tok");
    tensor_override ov(m.layers[3].dsv4.exp_probs_b, f["moe.bias_ov"]);
    moe_out lim = run_moe(m, cpu, 3, u, tok);                       // the loaded limit (10)
    const float save = m.hparams.dsv4_swiglu_limit;
    m.hparams.dsv4_swiglu_limit = 0.0f;
    moe_out nolim = run_moe(m, cpu, 3, u, tok);
    m.hparams.dsv4_swiglu_limit = save;
    expect_moe("production limit 10", lim, f, "moe.psw");
    expect_close("no limit", nolim.out, f["moe.psw.out_nolimit"], MOE_TOL);
    const double effect = rel_diff(lim.out, nolim.out);
    const double e_up = f.scalar("moe_psw_variant_up_hi_only_effect"), e_sw = f.scalar("moe_psw_variant_swapped_effect"), e_gb = f.scalar("moe_psw_variant_gate_both_effect");
    printf("  the limit changes the output by %.3f (reference %.3f); wrong-clamp references differ from the right one by %.2e (up clamped above only), %.2e (gate / up swapped), "
           "%.2e (gate also clamped below)\n", effect, f.scalar("moe_psw_limit_effect"), e_up, e_sw, e_gb);
    CHECK(effect > 0.5);
    CHECK(rel_diff(lim.shared, nolim.shared) > 0.05);               // the shared expert is clamped too
    // up clamped on both sides and gate from above bind strongly: a graph with either wrong would be O(1) away from the reference
    CHECK(e_up > 0.5 && e_sw > 0.5);
    // the lower side of the GATE is numerically inert at the production limit: silu(x) is -4.5e-4 at x = -10 and 0 below, so clamping the gate from below as well moves the
    // output by 4e-6 (about the tolerance): no float32 test can tell the two apart, and none needs to (the model output is the same to 5 digits).
    CHECK(e_gb < 1e-4);
}


// ---- full model runs ---------------------------------------------------------------------------------------------------------------
struct layer_states {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::vector<dsv4_attn_state> st;
};

static void zero_tensor(ggml_tensor * t) { std::vector<float> z(ggml_nelements(t), 0.0f); ggml_backend_tensor_set(t, z.data(), 0, z.size() * 4); }

// persistent state of every main layer (window ring; Compressor ring + entries; the Indexer's, ratio 4), sized for n_ctx positions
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

// per-ubatch input tensors of one layer (ctx0), filled later by upload_inputs
// pad_topk > 0: the entry widths are the buckets of the graph-shape contract (dsv4_vis_pad with that index_topk), 0: the exact widths of the reference tests
static void make_inputs(ggml_context * ctx0, dsv4_attn_state & st, int64_t win, int64_t ratio, int64_t n_ctx, int64_t pos0, int T, ubatch_host & ub, int64_t pad_topk = 0) {
    ub.hi = dsv4_attn_make_inputs(win, pos0, T);
    st.pos      = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, T);
    st.neg_pos  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, T);
    st.mask     = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, win + T, T);
    st.ring_idx = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, std::min<int64_t>(T, win));
    std::vector<ggml_tensor *> ins = { st.pos, st.neg_pos, st.mask, st.ring_idx };
    if (ratio) {
        ub.ci = dsv4_comp_make_inputs(ratio, n_ctx / ratio, pos0, T, 0,
                                      pad_topk > 0 ? dsv4_vis_pad((pos0 + T) / ratio, n_ctx / ratio, dsv4_vis_min_bucket((uint32_t) ratio, pad_topk)) : 0);
        auto & in = st.comp_in;
        in.ape_idx    = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, T);
        in.gather_idx = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ub.ci.rows * ub.ci.nb);
        in.pool_mask  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, ub.ci.rows, ub.ci.nb);
        in.comp_pos   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ub.ci.nb);
        in.write_idx  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, ub.ci.nb);
        in.ring_idx   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, std::min<int64_t>(T, ub.ci.rows));
        in.n_vis      = ub.ci.n_pad;   // = n_vis unless a padded width was asked for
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

// ---- graph-node census (Task 12.5 step 4) ------------------------------------------------------------------------------------------------------------
// ggml_graph_n_nodes of the V4 decode graph, by layer type and by builder section, plus an op histogram. Nodes depend on the layer TYPE (ratio 0 / 4 / 128, hash or bias
// router) and not on the dimensions (asserted: the 16-head / 8-group model has the same counts), so the production count is the type counts times the production
// layer mix (43 = 2 ratio-0 hash + 1 ratio-4 hash + 20 ratio-4 + 20 ratio-128). Direct builds of build_dsv4_model_graph (no backend compute): hparams.n_layer() is truncated
// to k layers and the counts are differenced. DSV4_CENSUS=1 prints the table.
struct census {
    int total = 0, compute = 0;                 // compute = without VIEW / RESHAPE / PERMUTE / TRANSPOSE / NONE (no kernel launch)
    std::map<std::string, int> ops;
};
static int g_census_fuse = -1;   // the DSV4_FUSE_* mask the census graphs are built with (-1: the environment)

static census census_of(const ggml_cgraph * gf, int from = 0) {
    census c;
    c.total = ggml_graph_n_nodes(const_cast<ggml_cgraph *>(gf)) - from;
    for (int i = from; i < from + c.total; ++i) {
        const ggml_tensor * t = ggml_graph_node(const_cast<ggml_cgraph *>(gf), i);
        const bool view = t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
        if (!view) c.compute++;
        c.ops[ggml_op_name(t->op)]++;
    }
    return c;
}

// the whole model graph of the first n_layers layers for T tokens at pos0 (state capacity n_ctx), padded = the buckets of the graph-shape contract
static census model_census(llama_model & m, ggml_backend_t cpu, int n_layers, int64_t pos0, int T, bool padded, int64_t n_ctx = 192) {
    auto & hp = m.hparams;
    const uint32_t save = hp.n_layer_all;
    hp.n_layer_all = (uint32_t) n_layers + hp.n_layer_nextn;
    layer_states S;
    if (n_layers > 0) states_init(S, m, cpu, n_ctx);   // zero layers (the embedding + head base graph) have no state tensors to allocate
    ggml_init_params ip = { 256u * 1024 * 1024, nullptr, true };
    ggml_context * ctx0 = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 131072, false);
    ggml_tensor * tok = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, T);
    ggml_set_input(tok);
    std::vector<dsv4_attn_state> st = S.st;
    std::vector<ubatch_host> ub(n_layers);
    for (int il = 0; il < n_layers; ++il) make_inputs(ctx0, st[il], hp.dsv4_window, hp.compress_ratio(il), n_ctx, pos0, T, ub[il], padded ? (int64_t) hp.index_topk : 0);
    dsv4_graph_ctx g = make_g(m, ctx0, gf, g_census_fuse);
    dsv4_attn_state none;   // zero layers: the builder wants a non-null states pointer and never reads it
    ggml_tensor * logits = build_dsv4_model_graph(g, tok, nullptr, nullptr, n_layers > 0 ? st.data() : &none, nullptr);
    ggml_build_forward_expand(gf, logits);
    const census c = census_of(gf);
    if (const char * lst = getenv("DSV4_CENSUS_LIST"); lst && atoi(lst) == n_layers) {   // DSV4_CENSUS_LIST=k: print every node of the k-layer graph (layer k-1 is the tail)
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            const ggml_tensor * t = ggml_graph_node(gf, i);
            printf("  NODE %4d %-12s [%lld,%lld,%lld,%lld] src0=%s%s\n", i, ggml_op_name(t->op), (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
                   t->src[0] ? ggml_op_name(t->src[0]->op) : "-", t->view_src ? " (view)" : "");
        }
    }
    ggml_free(ctx0);
    if (n_layers > 0) states_free(S);
    hp.n_layer_all = save;
    return c;
}

// one builder section of layer il on its own: kind 0 hc_pre, 1 hc_post, 2 norm, 3 MoE, 4 attention
static census section_census(llama_model & m, ggml_backend_t cpu, int il, int kind, int64_t pos0, int T, int64_t n_ctx = 192) {
    auto & hp = m.hparams;
    layer_states S;
    states_init(S, m, cpu, n_ctx);
    ggml_init_params ip = { 256u * 1024 * 1024, nullptr, true };
    ggml_context * ctx0 = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 16384, false);
    dsv4_graph_ctx g = make_g(m, ctx0, gf, g_census_fuse);
    const auto & w = m.layers[il].dsv4;
    const int64_t E = hp.n_embd, hc = hp.hc_mult;
    ggml_tensor * X = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, E, hc, T);
    ggml_tensor * u = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, E, T);
    ggml_tensor * tok = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, T);
    auto expand = [&](ggml_tensor * t) { if (t) ggml_build_forward_expand(gf, t); };
    ubatch_host ub;
    std::vector<dsv4_attn_state> st = S.st;
    // a layer consumes x (the norm) and packed (the fused hc_post, which asserts post / comb are views of packed): the post / comb views never enter the graph
    if (kind == 0) { const dsv4_hc h = build_dsv4_hc_pre(g, il, X, { w.hc_attn_fn, w.hc_attn_base, w.hc_attn_scale }); expand(h.x); expand(h.packed); }
    if (kind == 1) {
        // hc_post alone: the nodes it adds on top of an hc_pre that is already in the graph
        const dsv4_hc h = build_dsv4_hc_pre(g, il, X, { w.hc_attn_fn, w.hc_attn_base, w.hc_attn_scale });
        expand(h.x); expand(h.packed);
        const int before = ggml_graph_n_nodes(gf);
        expand(build_dsv4_hc_post(g, u, X, h));
        const census c = census_of(gf, before);
        ggml_free(ctx0);
        states_free(S);
        return c;
    }
    if (kind == 2) expand(build_dsv4_norm(g, u, w.attn_norm));
    if (kind == 3) expand(build_dsv4_moe(g, il, u, tok));
    if (kind == 4) {
        make_inputs(ctx0, st[il], hp.dsv4_window, hp.compress_ratio(il), n_ctx, pos0, T, ub, (int64_t) hp.index_topk);
        expand(build_dsv4_attn_layer(g, il, u, &st[il]));
    }
    const census c = census_of(gf);
    ggml_free(ctx0);
    states_free(S);
    return c;
}

static void test_graph_node_census(llama_model & f32, llama_model & g8, ggml_backend_t cpu) {
    printf("graph_node_census\n");
    const bool show = getenv("DSV4_CENSUS") != nullptr;
    auto & hp = f32.hparams;
    CHECK(hp.n_layer() == 6 && hp.compress_ratio(0) == 0 && hp.compress_ratio(1) == 0 && hp.compress_ratio(2) == 4 && hp.compress_ratio(3) == 128);
    const int64_t n_ctx = 192;
    const int64_t POS = 150;                      // decode at position 150: ratio 4 has 37 complete entries, ratio 128 has 1 (the compressed branches exist)
    struct row { const char * what; int il; };
    // per-layer delta of the whole-model graph: layers 0 (ratio 0, hash), 2 (ratio 4), 3 (ratio 128)
    auto layer_deltas = [&](llama_model & m, int T, int64_t pos0, bool padded, std::vector<census> & cum) {
        cum.clear();
        for (int k = 0; k <= 6; ++k) cum.push_back(model_census(m, cpu, k, pos0, T, padded, n_ctx));
    };
    std::vector<census> cum_f, cum_g, cum_plain, cum_cold;
    layer_deltas(f32, 1, POS, true, cum_f);
    layer_deltas(g8, 1, POS, true, cum_g);
    layer_deltas(f32, 1, POS, false, cum_plain);
    layer_deltas(f32, 1, 0, true, cum_cold);      // the first token: no complete entry yet, no compressed branch
    auto delta = [](const std::vector<census> & c, int il) { return c[il + 1].total - c[il].total; };
    auto delta_compute = [](const std::vector<census> & c, int il) { return c[il + 1].compute - c[il].compute; };
    const int L0 = delta(cum_f, 0), L0b = delta(cum_f, 1), L4 = delta(cum_f, 2), L128 = delta(cum_f, 3), L4b = delta(cum_f, 4), L128b = delta(cum_f, 5);
    printf("  one decode token at position %lld, bucketed graph: base (embedding + hc_head + output norm + head) %d nodes; per layer: ratio 0 %d / %d, ratio 4 %d / %d, ratio 128 %d / %d\n",
           (long long) POS, cum_f[0].total, L0, L0b, L4, L4b, L128, L128b);
    // layers of one type are identical, and so are the two dimension sets
    CHECK(L0 == L0b && L4 == L4b && L128 == L128b);
    for (int il = 0; il < 6; ++il) CHECK(delta(cum_f, il) == delta(cum_g, il) && delta_compute(cum_f, il) == delta_compute(cum_g, il));
    CHECK(cum_f[0].total == cum_g[0].total && cum_f[6].total == cum_g[6].total);
    CHECK(f32.hparams.n_head() != g8.hparams.n_head());   // the two models really differ in dimensions
    // padding changes widths, not the node count (as long as the compressed branch exists)
    CHECK(cum_plain[6].total == cum_f[6].total && cum_plain[6].compute == cum_f[6].compute);
    printf("  plain (exact widths) %d nodes == padded (buckets) %d nodes; first token (no compressed branch): %d nodes\n", cum_plain[6].total, cum_f[6].total, cum_cold[6].total);
    CHECK(cum_cold[6].total < cum_f[6].total);
    // a prefill ubatch has the same node count as a decode token (the graph is the same program on wider tensors)
    const census pf = model_census(f32, cpu, 6, 100, 48, true, n_ctx);
    printf("  48-token ubatch at position 100: %d nodes (decode token: %d)\n", pf.total, cum_f[6].total);
    CHECK(pf.total == cum_f[6].total);

    // sections of a layer (single-token decode)
    const int hc_pre = section_census(f32, cpu, 3, 0, POS, 1).total, hc_post = section_census(f32, cpu, 3, 1, POS, 1).total, nrm = section_census(f32, cpu, 3, 2, POS, 1).total;
    const int moe_bias = section_census(f32, cpu, 3, 3, POS, 1).total, moe_hash = section_census(f32, cpu, 0, 3, POS, 1).total;
    const int att0 = section_census(f32, cpu, 0, 4, POS, 1).total, att4 = section_census(f32, cpu, 2, 4, POS, 1).total, att128 = section_census(f32, cpu, 3, 4, POS, 1).total;
    printf("  sections (nodes): hc_pre %d, hc_post %d, norm %d, MoE bias router %d, MoE hash router %d, attention ratio 0 %d / ratio 4 %d / ratio 128 %d\n",
           hc_pre, hc_post, nrm, moe_bias, moe_hash, att0, att4, att128);
    const int glue0 = L0 - (2 * hc_pre + 2 * hc_post + 2 * nrm + att0 + moe_hash);
    const int glue4 = L4 - (2 * hc_pre + 2 * hc_post + 2 * nrm + att4 + moe_bias);
    const int glue128 = L128 - (2 * hc_pre + 2 * hc_post + 2 * nrm + att128 + moe_bias);
    printf("  layer total minus its sections (residual glue): ratio 0 %d, ratio 4 %d, ratio 128 %d\n", glue0, glue4, glue128);
    CHECK(glue0 == 0 && glue4 == 0 && glue128 == 0);   // the sections account for every node of a layer

    // The one dimension a layer's node count depends on: the routed-expert sum is a loop over n_expert_used (a VIEW and an ADD per used expert). Measured, not assumed:
    // MoE section of a bias-routed layer (2: ratio 4, 3: ratio 128) with n_expert_used forced from 2 to 6 (the production top-k; the tiny model has 6 experts). The hash
    // layers cannot be forced (tid2eid is [2, vocab]) but share the loop. The result is the same for every layer type.
    const auto used_save_arr = f32.hparams.n_expert_used_arr;
    const uint32_t used_save = f32.hparams.n_expert_used();
    const int moe2 = section_census(f32, cpu, 3, 3, POS, 1).total;
    const int moe2_l2 = section_census(f32, cpu, 2, 3, POS, 1).total;
    f32.hparams.n_expert_used_arr.fill(6);
    const int moe6 = section_census(f32, cpu, 3, 3, POS, 1).total;
    const int moe6_l2 = section_census(f32, cpu, 2, 3, POS, 1).total;
    f32.hparams.n_expert_used_arr = used_save_arr;
    const int d_used = moe6 - moe2;
    // with the MOESUM fusion (the default) the routed sum is ONE node whatever n_expert_used is, so the node count no longer depends on the top-k at all
    const bool wsum = (dsv4_fuse_from_env() & DSV4_FUSE_MOESUM) != 0;
    CHECK(d_used == moe6_l2 - moe2_l2);
    CHECK(wsum ? d_used == 0 : (d_used > 0 && d_used == 2 * (6 - (int) used_save)));    // plain: one VIEW + one ADD per additional used expert
    printf("  n_expert_used 2 -> 6 (production top-k): +%d nodes per layer (%s)\n", d_used, wsum ? "one weighted-sum node: independent of the top-k" : "a VIEW and an ADD per expert in the routed sum");
    // production: 2 ratio-0 hash layers, 1 ratio-4 hash layer, 20 ratio-4, 20 ratio-128 (43 layers); the head and embedding are the base
    const int hash_delta = moe_hash - moe_bias;   // a hash router replaces the bias-add / top-k of the score router
    const int prod_tiny_used = cum_f[0].total + 2 * L0 + 1 * (L4 + hash_delta) + 20 * L4 + 20 * L128;
    const int prod = prod_tiny_used + 43 * d_used;   // d_used is 0 with the MOESUM fusion: the top-6 production count equals the tiny top-2 one
    printf("  production layer mix (2 x ratio 0 hash, 1 x ratio 4 hash, 20 x ratio 4, 20 x ratio 128), top-6: %d nodes per decode token (%d with the tiny top-2; router hash - bias = %d nodes)\n",
           prod, prod_tiny_used, hash_delta);
    // the real context builds the same graph: its reserve graph (largest bucket, 1 token) logs "graph nodes" at init. The direct build adds none of the context glue
    // (inp_out_ids rows, ring writes), so the real count is the direct count plus a constant
    {
        static std::string logged;
        logged.clear();
        llama_log_set([](ggml_log_level, const char * text, void *) { logged += text; }, nullptr);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 192; cp.n_batch = 192; cp.n_ubatch = 64; cp.n_seq_max = 1; cp.n_threads = 2; cp.n_threads_batch = 2; cp.n_spec_rollback = 24;
        llama_context * ctx = llama_init_from_model(&f32, cp);
        llama_log_set(quiet_log, nullptr);
        CHECK(ctx);
        llama_free(ctx);
        const size_t at = logged.find("graph nodes");
        CHECK(at != std::string::npos);
        const std::string line = logged.substr(at, logged.find('\n', at) - at);
        printf("  real context reserve graph: %s\n", line.c_str());
        int pp = -1, tg = -1;
        CHECK(sscanf(line.c_str(), "graph nodes  = %d (with bs=%*d), %d (with bs=1)", &pp, &tg) == 2 || sscanf(line.c_str(), "graph nodes  = %d", &pp) == 1);
        if (tg < 0) tg = pp;
        printf("  direct build of one decode token: %d nodes; the context's reserve graph: %d nodes (context glue %+d)\n", cum_f[6].total, tg, tg - cum_f[6].total);
        CHECK(tg >= cum_f[6].total && tg - cum_f[6].total <= 8);
        if (show) printf("CENSUS context_tg %d context_pp %d direct %d\n", tg, pp, cum_f[6].total);
    }
    // tiny layer mix reproduces the measured total exactly (the extrapolation arithmetic is the identity on the tiny model)
    CHECK(cum_f[6].total == cum_f[0].total + 2 * L0 + 2 * L4 + 2 * L128);
    if (show) {
        printf("CENSUS base %d L0 %d L4 %d L128 %d hc_pre %d hc_post %d norm %d moe_bias %d moe_hash %d att0 %d att4 %d att128 %d prod %d tiny_total %d tiny_plain %d tiny_cold %d\n",
               cum_f[0].total, L0, L4, L128, hc_pre, hc_post, nrm, moe_bias, moe_hash, att0, att4, att128, prod, cum_f[6].total, cum_plain[6].total, cum_cold[6].total);
        printf("CENSUS compute-only: base %d L0 %d L4 %d L128 %d tiny_total %d\n", cum_f[0].compute, delta_compute(cum_f, 0), delta_compute(cum_f, 2), delta_compute(cum_f, 3), cum_f[6].compute);
        const int dcu = d_used / 2;   // of those nodes only the ADDs are kernels (the views are free)
        const int prod_c = cum_f[0].compute + 2 * delta_compute(cum_f, 0) + (delta_compute(cum_f, 2)) + 20 * delta_compute(cum_f, 2) + 20 * delta_compute(cum_f, 3) + 43 * dcu;
        printf("CENSUS production compute-only (top-6, hash router not adjusted): %d (top-6 adds %d compute nodes per layer)\n", prod_c, dcu);
        printf("CENSUS d_used %d prod %d\n", d_used, prod);
        for (int il : { 0, 2, 3 }) {
            printf("CENSUS ops layer %d:", il);
            std::map<std::string, int> d;
            for (auto & kv : cum_f[il + 1].ops) d[kv.first] = kv.second - (cum_f[il].ops.count(kv.first) ? cum_f[il].ops.at(kv.first) : 0);
            std::vector<std::pair<int, std::string>> v;
            for (auto & kv : d) if (kv.second) v.push_back({ kv.second, kv.first });
            std::sort(v.rbegin(), v.rend());
            for (auto & x : v) printf(" %s=%d", x.second.c_str(), x.first);
            printf("\n");
        }
        printf("CENSUS ops base:");
        for (auto & kv : cum_f[0].ops) printf(" %s=%d", kv.first.c_str(), kv.second);
        printf("\n");
    }
}


struct run_cfg {
    float eps = -1.0f, hc_eps = -1.0f, swiglu_limit = -1.0f;   // < 0: the file's value
    bool fused = true;
    int fuse = 0;                                              // dsv4_graph_ctx::fuse: 0 = the plain graph (the pre-existing reference tests check the graph logic at 1e-5; the fusions have test_fusion_*)
    int act_sim = -1;                                          // dsv4_graph_ctx::act_sim (-1: the environment, which main() sets to "none" for every pre-existing test)
    std::vector<std::vector<float>> * layers = nullptr;        // out: residual stream after every layer [T][hc][E] (single-chunk runs)
    std::vector<std::vector<float>> * taps = nullptr;          // out: the DSpark taps of build_dsv4_model_graph, per target [T][E] (single-chunk runs)
};

// tokens through the whole model in ubatches of the given sizes (the persistent states carry the sequence); returns logits [n_tokens][vocab]
static std::vector<float> run_model(llama_model & m, ggml_backend_t cpu, const std::vector<int32_t> & tokens, const std::vector<int> & chunks,
                                    const run_cfg & rc = {}) {
    auto & hp = m.hparams;
    const float s_eps = hp.f_norm_rms_eps, s_hc = hp.hc_eps, s_lim = hp.dsv4_swiglu_limit;
    if (rc.eps >= 0) hp.f_norm_rms_eps = rc.eps;
    if (rc.hc_eps >= 0) hp.hc_eps = rc.hc_eps;
    if (rc.swiglu_limit >= 0) hp.dsv4_swiglu_limit = rc.swiglu_limit;
    const int64_t n_ctx = 192;
    CHECK((int64_t) tokens.size() <= n_ctx);
    layer_states S;
    states_init(S, m, g_dev ? g_dev : cpu, n_ctx);
    ggml_backend_t sbes[2] = { g_dev, cpu };
    ggml_backend_sched_t sched = g_dev ? ggml_backend_sched_new(sbes, nullptr, 2, 131072, false, true) : nullptr;
    std::vector<float> out;
    int64_t pos0 = 0;
    for (int T : chunks) {
        CHECK(pos0 + T <= (int64_t) tokens.size());
        ggml_init_params ip = { 512u * 1024 * 1024, nullptr, true };
        ggml_context * ctx0 = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 131072, false);
        ggml_tensor * tok = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, T);
        ggml_set_input(tok);
        std::vector<dsv4_attn_state> st = S.st;
        std::vector<ubatch_host> ub(hp.n_layer());
        for (uint32_t il = 0; il < hp.n_layer(); ++il) make_inputs(ctx0, st[il], hp.dsv4_window, hp.compress_ratio(il), n_ctx, pos0, T, ub[il]);
        dsv4_graph_ctx g = make_g(m, ctx0, gf, rc.fuse);
        g.fused_mhc = rc.fused;
        g.act_sim = rc.act_sim;
        std::vector<ggml_tensor *> lo, taps;
        ggml_tensor * logits = build_dsv4_model_graph(g, tok, nullptr, nullptr, st.data(), &lo, nullptr, nullptr, rc.taps ? &taps : nullptr);
        CHECK(logits->ne[0] == m.output->ne[1] && logits->ne[1] == T && logits->type == GGML_TYPE_F32);
        ggml_set_output(logits);
        ggml_build_forward_expand(gf, logits);
        if (rc.layers) for (ggml_tensor * t : lo) { ggml_set_output(t); ggml_build_forward_expand(gf, t); }
        ggml_gallocr_t galloc = sched ? nullptr : new_galloc(cpu);
        if (sched) {
            ggml_backend_sched_reset(sched);
            CHECK(ggml_backend_sched_alloc_graph(sched, gf));
            if (getenv("DSV4_TEST_PLACEMENT")) {   // which ops the scheduler left on the CPU (the Vulkan fallbacks of the real graph), per ubatch
                std::map<std::string, int> cpu_ops;
                for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                    ggml_tensor * n = ggml_graph_node(gf, i);
                    ggml_backend_t b = ggml_backend_sched_get_tensor_backend(sched, n);
                    if (b == cpu && n->op != GGML_OP_NONE) cpu_ops[std::string(ggml_op_name(n->op)) + (n->src[0] ? std::string(" src0=") + ggml_type_name(n->src[0]->type) + " " + n->src[0]->name : "") + (n->op == GGML_OP_GET_ROWS && n->src[1] ? std::string(" idx=") + ggml_type_name(n->src[1]->type) + " " + n->src[1]->name + " dst=" + n->name + " src0op=" + ggml_op_name(n->src[0]->op) + " ne0=" + std::to_string(n->src[0]->ne[0]) + "," + std::to_string(n->src[0]->ne[1]) : "")]++;
                }
                printf("  placement T=%d: %d nodes, %d splits; on CPU:", T, ggml_graph_n_nodes(gf), ggml_backend_sched_get_n_splits(sched));
                for (const auto & kv : cpu_ops) printf(" %s x%d;", kv.first.c_str(), kv.second);
                printf("\n");
            }
        } else { CHECK(ggml_gallocr_alloc_graph(galloc, gf)); }
        ggml_backend_tensor_set(tok, tokens.data() + pos0, 0, (size_t) T * 4);
        for (uint32_t il = 0; il < hp.n_layer(); ++il) upload_inputs(st[il], ub[il]);
        CHECK((sched ? ggml_backend_sched_graph_compute(sched, gf) : ggml_backend_graph_compute(cpu, gf)) == GGML_STATUS_SUCCESS);
        std::vector<float> v(ggml_nelements(logits));
        ggml_backend_tensor_get(logits, v.data(), 0, v.size() * 4);
        out.insert(out.end(), v.begin(), v.end());
        if (rc.layers) {
            CHECK(lo.size() == hp.n_layer());
            rc.layers->resize(hp.n_layer());
            for (uint32_t il = 0; il < hp.n_layer(); ++il) {
                std::vector<float> h(ggml_nelements(lo[il]));
                ggml_backend_tensor_get(lo[il], h.data(), 0, h.size() * 4);
                auto & dst = (*rc.layers)[il];
                dst.insert(dst.end(), h.begin(), h.end());
            }
        }
        if (rc.taps) {
            CHECK(taps.size() == hp.dsv4_dspark_n_target);
            rc.taps->resize(taps.size());
            for (size_t i = 0; i < taps.size(); ++i) {
                CHECK(taps[i] && taps[i]->ne[0] == hp.n_embd && taps[i]->ne[1] == T);
                std::vector<float> h(ggml_nelements(taps[i]));
                ggml_backend_tensor_get(taps[i], h.data(), 0, h.size() * 4);
                (*rc.taps)[i].insert((*rc.taps)[i].end(), h.begin(), h.end());
            }
        }
        if (galloc) ggml_gallocr_free(galloc);
        ggml_free(ctx0);
        pos0 += T;
    }
    if (sched) ggml_backend_sched_free(sched);
    states_free(S);
    hp.f_norm_rms_eps = s_eps; hp.hc_eps = s_hc; hp.dsv4_swiglu_limit = s_lim;
    return out;
}

static std::vector<int> single(int n) { return std::vector<int>(1, n); }
static std::vector<int> ones(int n) { return std::vector<int>(n, 1); }

static void expect_argmax(const char * what, const std::vector<float> & got, const std::vector<float> & ref, int64_t V) {
    const int64_t T = (int64_t) ref.size() / V;
    int bad = 0;
    for (int64_t t = 0; t < T; ++t) {
        const auto a = std::max_element(got.begin() + t * V, got.begin() + (t + 1) * V) - (got.begin() + t * V);
        const auto b = std::max_element(ref.begin() + t * V, ref.begin() + (t + 1) * V) - (ref.begin() + t * V);
        bad += a != b;
    }
    printf("  %-40s argmax equal at %lld / %lld positions\n", what, (long long) (T - bad), (long long) T);
    CHECK(bad == 0);
}

static std::vector<int32_t> tokens_of(const fixtures & f, const char * name) { return f.ints(name); }

// full model vs the reference. layers: print the per-layer residual stream gaps (they localise a failure)
static void check_model(const char * what, llama_model & m, ggml_backend_t cpu, const fixtures & f, const std::string & key, const std::vector<int32_t> & tok,
                        const run_cfg & base, double tol, bool per_layer) {
    run_cfg rc = base;
    std::vector<std::vector<float>> layers;
    if (per_layer) rc.layers = &layers;
    const auto got = run_model(m, cpu, tok, single((int) tok.size()), rc);
    const auto ref = f[key + ".logits"];
    if (per_layer) {
        for (size_t il = 0; il < layers.size(); ++il) {
            char b[64];
            snprintf(b, sizeof b, "%s layer %zu stream", what, il);
            const double r = rel_diff(layers[il], f[key + ".layer" + std::to_string(il)]);
            printf("  %-40s max-rel diff %.3e\n", b, r);
        }
    }
    printf("  logits rel diff %.3e\n", rel_diff(got, ref)); fflush(stdout);
    expect_close((std::string(what) + " logits").c_str(), got, ref, tol);
    expect_argmax(what, got, ref, m.output->ne[1]);
}

static void test_tiny_model_logits_match_reference(llama_model & q8, llama_model & f32, ggml_backend_t cpu, const fixtures & f) {
    printf("tiny_model_logits_match_reference\n");
    const auto tok20 = tokens_of(f, "tok20");
    const auto tok150 = tokens_of(f, "tok_long");
    CHECK(tok20.size() == 20 && tok150.size() == 150);
    run_cfg stress;
    stress.eps = (float) f.scalar("stress_eps"); stress.hc_eps = (float) f.scalar("stress_hc_eps"); stress.swiglu_limit = (float) f.scalar("stress_swiglu_limit");
    // the sharp control first: exact dense weights; the plain and the fused mHC graphs
    check_model("f32 control, base, fused mHC", f32, cpu, f, "f32.base20", tok20, run_cfg(), F32_TOL, true);
    run_cfg plain; plain.fused = false;
    check_model("f32 control, base, plain mHC", f32, cpu, f, "f32.base20", tok20, plain, F32_TOL, false);
    check_model("f32 control, stress (eps, hc_eps, limit)", f32, cpu, f, "f32.stress20", tok20, stress, F32_TOL, false);
    check_model("f32 control, 150 tokens", f32, cpu, f, "f32.long150", tok150, run_cfg(), LONG_TOL, false);
    // the real recipe: Q8_0 weights, quantization-aware reference
    check_model("q8_0, base", q8, cpu, f, "q8.base20", tok20, run_cfg(), Q8_TOL, false);
    check_model("q8_0, stress", q8, cpu, f, "q8.stress20", tok20, stress, Q8_TOL, false);
}

// Task 16F: the DSpark taps never change layer_out. 16D wrote the realized tap mean INTO layer_out for the target layers ([n_embd, T] instead of the residual
// [n_embd, hc, T]), which broke every caller that reads a target layer's residual (tiny_model_logits_match_reference failed on the size of layer 3). With the taps
// requested: every layer_out entry is the full residual, the per-layer streams still match the reference, and each tap is the hc mean of its layer's residual.
static void test_dspark_taps_keep_layer_out(llama_model & f32, ggml_backend_t cpu, const fixtures & f) {
    printf("dspark_taps_keep_layer_out\n");
    const auto & hp = f32.hparams;
    CHECK(hp.dsv4_dspark_n_target > 0);   // the tiny GGUF carries the dspark keys: otherwise this test proves nothing
    const auto tok = tokens_of(f, "tok20");
    const int64_t T = (int64_t) tok.size(), E = hp.n_embd, hc = hp.hc_mult;
    std::vector<std::vector<float>> layers, taps;
    run_cfg rc; rc.layers = &layers; rc.taps = &taps;
    const auto got = run_model(f32, cpu, tok, single((int) T), rc);
    expect_close("logits with the taps requested", got, f["f32.base20.logits"], F32_TOL);
    CHECK(layers.size() == hp.n_layer() && taps.size() == hp.dsv4_dspark_n_target);
    for (uint32_t il = 0; il < hp.n_layer(); ++il) {
        CHECK((int64_t) layers[il].size() == E * hc * T);
        CHECK(rel_diff(layers[il], f["f32.base20.layer" + std::to_string(il)]) < F32_TOL);
    }
    double worst = 0;
    for (uint32_t i = 0; i < hp.dsv4_dspark_n_target; ++i) {
        const auto & X = layers[hp.dsv4_dspark_target_layers[i]];
        std::vector<float> mean((size_t) (E * T));
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t e = 0; e < E; ++e) {
                double s = 0;
                for (int64_t h = 0; h < hc; ++h) s += X[(size_t) ((t * hc + h) * E + e)];
                mean[(size_t) (t * E + e)] = (float) (s / hc);
            }
        }
        worst = std::max(worst, rel_diff(taps[i], mean));
    }
    printf("  %u taps, every layer_out entry is the residual [%lld, %lld, %lld]; tap vs host hc-mean max-rel %.3e\n", hp.dsv4_dspark_n_target, (long long) E, (long long) hc, (long long) T, worst);
    CHECK(worst < 1e-6);
}

// ---- the activation-quantization simulations (Task 9C) on the whole model ----------------------------------------------------------------------
// Every test above runs with LLAMA_DSV4_ACT_SIM=none (set in main): the plain reference, exactly what they checked before the simulations existed. Here the
// graph runs with the simulations ON against ref_layers with sims on (make_model_fixtures.py "sim*"), on the 20-token prompt tok_sim that the generator searched for:
// no rounding flip between the float32 and float64 references (gap 5.7e-7 for both simulations on the exact-weight control model).
static void test_act_sim_model_logits_match_reference(llama_model & f32, llama_model & q8, ggml_backend_t cpu, const fixtures & f) {
    printf("act_sim_model_logits_match_reference\n");
    const auto tok = tokens_of(f, "tok_sim");
    CHECK(tok.size() == 20);
    const auto none = f["nosim.f32.simp.logits"];
    struct mode { const char * tag; int mask; };
    for (const mode & m : { mode{ "both", DSV4_ACT_SIM_FP8 | DSV4_ACT_SIM_FP4 }, mode{ "fp8", DSV4_ACT_SIM_FP8 }, mode{ "fp4", DSV4_ACT_SIM_FP4 } }) {
        run_cfg rc; rc.act_sim = m.mask;
        const std::string key = std::string("sim") + m.tag + ".f32.simp";
        check_model((std::string("f32 control, sims ") + m.tag).c_str(), f32, cpu, f, key, tok, rc, F32_TOL, true);
        // the simulation is not vacuous: it moves the logits far above the tolerance
        const auto got = run_model(f32, cpu, tok, single((int) tok.size()), rc);
        const double eff = rel_diff(got, none);
        printf("  sims %s move the logits by %.3e (reference: %.3e)\n", m.tag, eff, f.scalar(key + ".effect_max_rel"));
        if (std::string(m.tag) != "fp4") CHECK(eff > 1000 * F32_TOL);   // fp4 alone: 5 entries vs top-4, at most the dropped entry changes
    }
    // sims on, decode == prefill (the quantized ring / entries are the same values whichever way they are produced)
    {
        run_cfg rc; rc.act_sim = DSV4_ACT_SIM_FP8 | DSV4_ACT_SIM_FP4;
        const auto pre = run_model(f32, cpu, tok, single((int) tok.size()), rc);
        const auto dec = run_model(f32, cpu, tok, ones((int) tok.size()), rc);
        expect_close("sims on: 20 x 1 token vs one prefill", dec, pre, STEP_TOL);
        expect_close("sims on: ragged ubatches vs one prefill", run_model(f32, cpu, tok, { 7, 1, 1, 5, 1, 4, 1 }, rc), pre, STEP_TOL);
    }
    // the Q8_0 model: its own Q8 activation rounding flips already move the logits by ~2e-2 between the float32 and float64 references, so only the structure is checked
    {
        run_cfg rc; rc.act_sim = DSV4_ACT_SIM_FP8 | DSV4_ACT_SIM_FP4;
        const auto got = run_model(q8, cpu, tok, single((int) tok.size()), rc);
        for (float v : got) CHECK(std::isfinite(v));
        const auto base = run_model(q8, cpu, tok, single((int) tok.size()), run_cfg{ -1.0f, -1.0f, -1.0f, true, 0, 0 });
        printf("  q8_0 model, sims on vs off: max-rel %.3e (reference %.3e)\n", rel_diff(got, base), f.scalar("simboth.q8.simp.effect_max_rel"));
        CHECK(rel_diff(got, base) > 1e-3);
    }
}


// ---- Task 15 fusions ----------------------------------------------------------------------------------------------------------------------

// the Hadamard rotation: the butterfly (the plain form) against the single FWHT node, on the CPU, at the production indexer width and the tiny model's
// Task 16E: the grouped wo_a projection at 2 <= T <= 8 columns is one 2-D mat-mul per group (no batched node: the Vulkan mat-vec batches over ne12 only at T == 1, the
// batched form fell to the 6x slower matrix-matrix path), with the same values as the single batched mul_mat; T == 1 and T > 8 keep the batched node.
static void test_grouped_wo_a(llama_model & m, ggml_backend_t cpu) {
    printf("grouped_wo_a\n");
    const int64_t K = 256, olr = 64;
    for (ggml_type wt : { GGML_TYPE_F32, GGML_TYPE_Q8_0 }) {
        for (int64_t G : { 1, 2, 4, 8 }) {
            for (int64_t T : { 1, 2, 3, 6, 8, 9 }) {
                ggml_init_params ip = { 64u * 1024 * 1024, nullptr, true };
                ggml_context * ctx0 = ggml_init(ip);
                ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 4096, false);
                dsv4_graph_ctx g = make_g(m, ctx0, gf);
                ggml_tensor * w  = ggml_new_tensor_2d(ctx0, wt, K, G * olr);
                ggml_tensor * x  = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, K, T, G);
                ggml_set_input(w); ggml_set_input(x);
                ggml_tensor * wa = ggml_view_3d(ctx0, w, K, olr, G, w->nb[1], w->nb[1] * olr, 0);
                ggml_tensor * got = build_dsv4_grouped_wo_a(g, wa, x);
                ggml_tensor * ref = ggml_mul_mat(ctx0, wa, x);
                ggml_set_output(got); ggml_set_output(ref);
                ggml_build_forward_expand(gf, got); ggml_build_forward_expand(gf, ref);
                CHECK(got->ne[0] == olr && got->ne[1] == T && got->ne[2] == G);
                // structure: the nodes the helper added (everything but `ref`) hold a MUL_MAT with a batched src1 only when the split does not apply
                int batched = 0;
                for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                    const ggml_tensor * t = ggml_graph_node(gf, i);
                    if (t == ref) continue;
                    if (t->op == GGML_OP_MUL_MAT && t->src[1]->ne[2] > 1) batched++;
                }
                const bool split = G >= 2 && T >= 2 && T <= 8;
                CHECK(split ? batched == 0 : batched == (G >= 2 ? 1 : 0));
                ggml_gallocr_t galloc = new_galloc(cpu);
                CHECK(ggml_gallocr_alloc_graph(galloc, gf));
                std::vector<float> wf((size_t) (K * G * olr)), xf((size_t) (K * T * G));
                for (size_t i = 0; i < wf.size(); ++i) wf[i] = std::sin(0.37f * (float) i) * 0.5f;
                for (size_t i = 0; i < xf.size(); ++i) xf[i] = std::cos(0.11f * (float) i);
                if (wt == GGML_TYPE_F32) {
                    ggml_backend_tensor_set(w, wf.data(), 0, wf.size() * 4);
                } else {
                    std::vector<uint8_t> q(ggml_nbytes(w));
                    ggml_quantize_chunk(wt, wf.data(), q.data(), 0, G * olr, K, nullptr);
                    ggml_backend_tensor_set(w, q.data(), 0, q.size());
                }
                ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * 4);
                CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
                std::vector<float> a((size_t) ggml_nelements(got)), b((size_t) ggml_nelements(ref));
                ggml_backend_tensor_get(got, a.data(), 0, a.size() * 4);
                ggml_backend_tensor_get(ref, b.data(), 0, b.size() * 4);
                const double e = rel_diff(a, b);
                printf("  %s G=%lld T=%lld: %s, rel diff vs the batched mul_mat %.3e\n", ggml_type_name(wt), (long long) G, (long long) T, split ? "split" : "batched", e);
                CHECK(e < 1e-6);
                ggml_gallocr_free(galloc);
                ggml_free(ctx0);
            }
        }
    }
}

static void test_fusion_hadamard_matches_butterfly(ggml_backend_t cpu) {
    printf("fusion_hadamard_matches_butterfly\n");
    for (int64_t d : { 128, 32, 16, 4 }) {
        const int64_t H = 7, T = 5;
        std::vector<float> x((size_t) (d * H * T));
        uint32_t r = 12345u + (uint32_t) d;
        for (auto & v : x) { r = r * 1664525u + 1013904223u; v = ((float) (r >> 8) / 16777216.0f - 0.5f) * 40.0f; }
        std::vector<float> res[2];
        int nodes[2] = { 0, 0 };
        for (int fused = 0; fused < 2; ++fused) {
            ggml_init_params ip = { 32u * 1024 * 1024, nullptr, true };
            ggml_context * ctx0 = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 4096, false);
            ggml_tensor * xt = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, d, H, T);
            ggml_set_input(xt);
            dsv4_graph_ctx g = make_g(*g_probe_model, ctx0, gf, fused ? DSV4_FUSE_HADAMARD : 0);
            ggml_tensor * y = dsv4_hadamard_probe(g, xt);
            ggml_set_output(y);
            ggml_build_forward_expand(gf, y);
            nodes[fused] = ggml_graph_n_nodes(gf);
            ggml_gallocr_t galloc = new_galloc(cpu);
            CHECK(ggml_gallocr_alloc_graph(galloc, gf));
            ggml_backend_tensor_set(xt, x.data(), 0, x.size() * 4);
            CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
            res[fused].resize(ggml_nelements(y));
            ggml_backend_tensor_get(y, res[fused].data(), 0, res[fused].size() * 4);
            ggml_gallocr_free(galloc);
            if (fused && g_dev) {   // the same matmul on the device (DSV4_TEST_BACKEND), against the CPU butterfly: a fresh graph, nothing allocated yet
                ggml_context * c2 = ggml_init(ip);
                ggml_cgraph * g2 = ggml_new_graph_custom(c2, 4096, false);
                ggml_tensor * x2 = ggml_new_tensor_3d(c2, GGML_TYPE_F32, d, H, T);
                ggml_set_input(x2);
                dsv4_graph_ctx gg = make_g(*g_probe_model, c2, g2, DSV4_FUSE_HADAMARD);
                ggml_tensor * y2 = dsv4_hadamard_probe(gg, x2);
                ggml_set_output(y2);
                ggml_build_forward_expand(g2, y2);
                ggml_backend_t sbes[2] = { g_dev, cpu };
                ggml_backend_sched_t sched = ggml_backend_sched_new(sbes, nullptr, 2, 4096, false, true);
                ggml_backend_sched_set_tensor_backend(sched, x2, g_dev);
                CHECK(ggml_backend_sched_alloc_graph(sched, g2));
                int on_dev = 0, fwht_on_dev = 0;
                for (int i = 0; i < ggml_graph_n_nodes(g2); ++i) if (ggml_graph_node(g2, i)->op == GGML_OP_FWHT && ggml_backend_sched_get_tensor_backend(sched, ggml_graph_node(g2, i)) == g_dev) fwht_on_dev++;
                for (int i = 0; i < ggml_graph_n_nodes(g2); ++i) if (ggml_graph_node(g2, i)->op == GGML_OP_MUL_MAT && ggml_backend_sched_get_tensor_backend(sched, ggml_graph_node(g2, i)) == g_dev) on_dev++;
                CHECK(on_dev == 0 && fwht_on_dev == (d >= 32 ? 1 : 0));   // the rotation really runs on the device (the butterfly of the narrow widths has no matmul)
                ggml_backend_tensor_set(x2, x.data(), 0, x.size() * 4);
                CHECK(ggml_backend_sched_graph_compute(sched, g2) == GGML_STATUS_SUCCESS);
                std::vector<float> dv(ggml_nelements(y2));
                ggml_backend_tensor_get(y2, dv.data(), 0, dv.size() * 4);
                ggml_backend_sched_free(sched);
                ggml_free(c2);
                const double ed = rel_diff(dv, res[0]);
                printf("  d=%lld on the device: fused vs CPU butterfly rel diff %.3e\n", (long long) d, ed);
                CHECK(ed == 0.0);   // bit-identical on the device too
            }
            ggml_free(ctx0);
        }
        const double e = rel_diff(res[1], res[0]);
        printf("  d=%lld: butterfly %d nodes, fused %d nodes, rel diff %.3e\n", (long long) d, nodes[0], nodes[1], e);
        CHECK(e == 0.0 || d < 32);   // FWHT is the same butterfly: bit-identical on the CPU
        CHECK(d < 32 ? nodes[1] == nodes[0] : (nodes[1] < nodes[0] && nodes[1] <= 3));
    }
}

// Task 15B: the indexer ops against the plain chain of build_dsv4_indexer on random data with the production geometry of the head loop (dh 128, 64 heads): the
// score chain (mul_mat / relu / mul / permute-cont / sum_rows / add of the mask, -inf in the masked tail), then the argsort-top-k. Keys come in duplicated groups
// (identical rows -> bit-identical scores) so that top-k has real ties, and a strided key matrix like the memory's entry array. CPU: fused vs plain (scores to float
// noise, indices EXACTLY equal: same comparator). Device (DSV4_TEST_BACKEND): fused scores vs the CPU chain, and the device top-k on the CPU chain's own scores
// must reproduce the CPU argsort prefix EXACTLY (ties to the lowest index, -inf ties, +-0).
struct idx_case { int64_t dh, nh, n_vis, T, n_valid, k; };
static bool same_scores(const std::vector<float> & a, const std::vector<float> & ref, double tol, double * worst) {
    CHECK(a.size() == ref.size());
    double mx = 0, d = 0;
    for (float v : ref) if (std::isfinite(v)) mx = std::max(mx, (double) std::fabs(v));
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(a[i])) {
            if (!(a[i] == ref[i])) { *worst = INFINITY; return false; }   // -inf must be -inf in the same place
            continue;
        }
        d = std::max(d, std::fabs((double) a[i] - (double) ref[i]));
    }
    *worst = d / std::max(mx, 1e-30);
    return *worst < tol;
}
static void test_fusion_indexer_ops_match_chain(ggml_backend_t cpu) {
    printf("fusion_indexer_ops_match_chain\n");
    const idx_case cases[] = {
        { 128, 64, 1024, 16, 700, 512 },    // production head loop, bucketed width, tail masked, k = 512
        { 128, 64, 8192, 1, 5000, 512 },    // a decode row at the 30k bucket
        { 128, 64, 520, 3, 520, 64 },       // width not a multiple of the 64-key tile
        { 32, 4, 33, 5, 20, 4 },            // tiny-model-like
        { 16, 4, 4, 1, 4, 4 },              // k == n_vis, nothing masked
        { 128, 24, 300, 4, 100, 50 },       // head count not a multiple of the 64-head tile
    };
    for (const idx_case & c : cases) {
        std::vector<float> K((size_t) (c.dh * (c.n_vis + 3))), Q((size_t) (c.dh * c.nh * c.T)), W((size_t) (c.nh * c.T)), M((size_t) (c.n_vis * c.T));
        uint32_t r = 777u + (uint32_t) c.n_vis;
        auto rnd = [&]() { r = r * 1664525u + 1013904223u; return (float) (r >> 8) / 16777216.0f - 0.5f; };
        for (auto & v : K) v = rnd();
        for (int64_t s = 0; s < c.n_vis + 3; ++s) {   // duplicated groups of 3 keys: identical rows -> exact ties
            if (s % 3 != 0) std::copy(K.begin() + (s - s % 3) * c.dh, K.begin() + (s - s % 3 + 1) * c.dh, K.begin() + s * c.dh);
        }
        for (auto & v : Q) v = rnd() * 2.0f;
        for (auto & v : W) v = rnd();
        for (int64_t t = 0; t < c.T; ++t) for (int64_t s = 0; s < c.n_vis; ++s) M[t * c.n_vis + s] = s < c.n_valid ? 0.0f : -INFINITY;
        const int64_t k = std::min(c.k, c.n_vis);
        struct res { std::vector<float> sc; std::vector<int32_t> idx; };
        auto run = [&](ggml_backend_t be, bool fused, const std::vector<float> * sc_in) {
            ggml_init_params ip = { 64u * 1024 * 1024, nullptr, true };
            ggml_context * ctx0 = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 4096, false);
            ggml_tensor * ent = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, c.dh, c.n_vis + 3);
            ggml_tensor * kt  = ggml_view_2d(ctx0, ent, c.dh, c.n_vis, ent->nb[1], 0);
            ggml_tensor * q   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, c.dh, c.nh, c.T);
            ggml_tensor * w   = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, c.nh, c.T);
            ggml_tensor * m   = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, c.n_vis, c.T);
            ggml_tensor * scin = sc_in ? ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, c.n_vis, c.T) : nullptr;
            for (ggml_tensor * t : { ent, q, w, m }) ggml_set_input(t);
            if (scin) ggml_set_input(scin);
            ggml_tensor * sc;
            if (scin) {
                sc = scin;
            } else if (fused) {
                sc = ggml_dsv4_idx_score(ctx0, kt, q, w, m);
            } else {   // the plain chain of build_dsv4_indexer
                sc = ggml_relu(ctx0, ggml_mul_mat(ctx0, kt, ggml_reshape_2d(ctx0, q, c.dh, c.nh * c.T)));
                sc = ggml_mul(ctx0, ggml_reshape_3d(ctx0, sc, c.n_vis, c.nh, c.T), ggml_reshape_3d(ctx0, w, 1, c.nh, c.T));
                sc = ggml_sum_rows(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, sc, 1, 0, 2, 3)));
                sc = ggml_add(ctx0, ggml_reshape_2d(ctx0, sc, c.n_vis, c.T), m);
            }
            ggml_tensor * idx = fused ? ggml_dsv4_topk(ctx0, sc, (int) k) : ggml_cont(ctx0, ggml_argsort_top_k(ctx0, sc, (int) k));
            ggml_set_output(sc); ggml_set_output(idx);
            ggml_build_forward_expand(gf, sc); ggml_build_forward_expand(gf, idx);
            ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
            CHECK(ggml_gallocr_alloc_graph(galloc, gf));
            if (scin) {   // top-k alone: the score inputs are not part of the graph (never allocated)
                ggml_backend_tensor_set(scin, sc_in->data(), 0, sc_in->size() * 4);
            } else {
                ggml_backend_tensor_set(ent, K.data(), 0, K.size() * 4); ggml_backend_tensor_set(q, Q.data(), 0, Q.size() * 4);
                ggml_backend_tensor_set(w, W.data(), 0, W.size() * 4);   ggml_backend_tensor_set(m, M.data(), 0, M.size() * 4);
            }
            CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
            res o; o.sc.resize(ggml_nelements(sc)); o.idx.resize(ggml_nelements(idx));
            ggml_backend_tensor_get(sc, o.sc.data(), 0, o.sc.size() * 4); ggml_backend_tensor_get(idx, o.idx.data(), 0, o.idx.size() * 4);
            ggml_gallocr_free(galloc); ggml_free(ctx0);
            return o;
        };
        const res plain = run(cpu, false, nullptr);
        const res fcpu  = run(cpu, true, nullptr);
        double worst = 0;
        const bool ok_sc = same_scores(fcpu.sc, plain.sc, 1e-5, &worst);
        printf("  dh %lld nh %lld n_vis %lld T %lld valid %lld k %lld: CPU fused vs chain: scores %.2e, indices %s\n", (long long) c.dh, (long long) c.nh, (long long) c.n_vis,
               (long long) c.T, (long long) c.n_valid, (long long) k, worst, fcpu.idx == plain.idx ? "identical" : "DIFFER");
        CHECK(ok_sc);
        CHECK(fcpu.idx == plain.idx);   // same comparator: exact (duplicated keys give exact ties, -inf ties in the tail)
        // the top-k op alone on the chain's own scores: same input -> must equal the argsort prefix exactly, incl. the ties
        const res topk_only = run(cpu, true, &plain.sc);
        CHECK(topk_only.idx == plain.idx);
        if (g_dev) {
            const res fdev = run(g_dev, true, nullptr);
            // F32 kernel (LLAMA_VK_IDX_SCORE_F32=1): float noise; the matrix-unit kernel rounds the operands to F16 (about 4e-4 of the largest score)
            const bool ok_dev = same_scores(fdev.sc, plain.sc, getenv("LLAMA_VK_IDX_SCORE_F32") ? 1e-4 : 5e-3, &worst);
            printf("    device fused scores vs CPU chain %.2e (the plain device matmul rounds to F16, the fused kernel is F32)\n", worst);
            CHECK(ok_dev);
            const res tdev = run(g_dev, true, &plain.sc);
            printf("    device top-k on the chain's scores: indices %s the CPU argsort prefix\n", tdev.idx == plain.idx ? "EQUAL" : "DIFFER from");
            CHECK(tdev.idx == plain.idx);
            // the device's own scores through the device top-k against the CPU argsort of the SAME scores (the selection is a function of the scores)
            const res cross = run(cpu, true, &fdev.sc);
            CHECK(cross.idx == fdev.idx);
        }
    }
}

// the whole model with every fusion on against the plain graph (fuse = 0): same function, only the op order differs
static void test_fusion_model_equivalence(llama_model & f32, ggml_backend_t cpu, const fixtures & f) {
    printf("fusion_model_equivalence\n");
    const auto tok = tokens_of(f, "tok20");
    for (int sim : { 0, 3 }) {
        for (int mode : { 0, 1 }) {   // 0: one prefill chunk, 1: token by token (decode)
            const std::vector<int> chunks = mode == 0 ? single((int) tok.size()) : ones((int) tok.size());
            run_cfg plain, fused;
            plain.fuse = 0; plain.act_sim = sim;
            fused.fuse = DSV4_FUSE_ALL; fused.act_sim = sim;
            const auto a = run_model(f32, cpu, tok, chunks, plain);
            const auto b = run_model(f32, cpu, tok, chunks, fused);
            const double e = rel_diff(b, a);
            printf("  sims %d, %s: fused vs plain rel diff %.3e\n", sim, mode ? "decode" : "prefill", e);
            // sims on: the fp4 quantizer rounds the rotated indexer q / keys, so a 1e-7 difference of the rotation can flip a rounding (one 0.5 step of one element)
            // and move one entry of the top-k; sims off must agree to float noise
            // Combined fusions with the simulations off: every fusion ALONE agrees with the plain graph to float noise (checked below), but two ulp-level changes together can
            // flip ONE near-tie router decision of the random-weight tiny model (measured: mask SWIGLU|MOESUM, layer 3, exactly one token of 20 jumps from 1e-7 to 1.5e-3,
            // the other 19 stay at 1e-7), which moves the logits by 3e-3. So the combined bound is the flip bound, the single-fusion bound is float noise.
            double bound = 1e-2;
            if (sim && mode) {   // control: the plain graph with a 1e-4 relative change of the norm eps (a ~1e-8 perturbation). With the simulations on, one flipped
                // fp8 / fp4 rounding in layer 1 moves the logits by 7.7e-3 for ANY perturbation of this size (measured: this control and the fusions give the
                // identical number), so the bound is the control's own movement; with the simulations off everything agrees to float noise (1.5e-7)
                run_cfg c; c.fuse = 0; c.act_sim = sim; c.eps = f32.hparams.f_norm_rms_eps * 1.0001f;
                const double ec = rel_diff(run_model(f32, cpu, tok, chunks, c), a);
                printf("    control (plain graph, rms eps x 1.0001): %.3e\n", ec);
                bound = std::max(bound, 1.5 * ec);
            }
            const bool ok_bound = e < bound;
            if (e > 2e-5 || (sim && mode) || !sim) {   // which fusion moves it: every single bit against the plain graph
                for (int bit : { DSV4_FUSE_SWIGLU, DSV4_FUSE_MOESUM, DSV4_FUSE_HADAMARD, DSV4_FUSE_VIEWS, DSV4_FUSE_IDXSCORE, DSV4_FUSE_TOPK }) {
                    run_cfg one; one.fuse = bit; one.act_sim = sim;
                    const double e1 = rel_diff(run_model(f32, cpu, tok, chunks, one), a);
                    printf("    only %s: %.3e\n", DSV4_FUSE_NAMES[__builtin_ctz(bit)], e1);
                    if (!sim) CHECK(e1 < 2e-5);
                    // the weighted-sum node rounds every product before the add, exactly as the plain MUL + ADD loop (no fma contraction in the CPU
                    // kernel, Task 17): bit-identical, not just float noise
                    if (!sim && bit == DSV4_FUSE_MOESUM) CHECK(e1 == 0.0);
                    {   // per layer (residual stream after the layer), plain vs this fusion: where the first jump is
                        std::vector<std::vector<float>> la, lb;
                        run_cfg pa, pb; pa.fuse = 0; pa.act_sim = sim; pb.fuse = bit; pb.act_sim = sim; pa.layers = &la; pb.layers = &lb;
                        run_model(f32, cpu, tok, chunks, pa); run_model(f32, cpu, tok, chunks, pb);
                        printf("      per-layer rel diff:");
                        for (size_t il = 0; il < la.size(); ++il) printf(" %.2e", rel_diff(lb[il], la[il]));
                        printf("\n");
                    }
                }
            }
            if (!ok_bound) {   // leave-one-out and pairs: is it one fusion or an interaction
                for (int m : { 3, 5, 9, 6, 10, 12, DSV4_FUSE_ALL & ~1, DSV4_FUSE_ALL & ~2, DSV4_FUSE_ALL & ~4, DSV4_FUSE_ALL & ~8, DSV4_FUSE_ALL & ~16, DSV4_FUSE_ALL & ~32 }) {
                    run_cfg one; one.fuse = m; one.act_sim = sim;
                    printf("    mask %2d: %.3e\n", m, rel_diff(run_model(f32, cpu, tok, chunks, one), a));
                    if (m == 3) {
                        std::vector<std::vector<float>> la, lb;
                        run_cfg pa, pb; pa.fuse = 0; pa.act_sim = sim; pb.fuse = m; pb.act_sim = sim; pa.layers = &la; pb.layers = &lb;
                        run_model(f32, cpu, tok, chunks, pa); run_model(f32, cpu, tok, chunks, pb);
                        printf("      per-layer rel diff:");
                        for (size_t il = 0; il < la.size(); ++il) {
                            printf(" %.2e", rel_diff(lb[il], la[il]));
                        }
                        printf("\n      per-token rel diff of layer 3: ");
                        const size_t E4 = la[3].size() / tok.size();
                        for (size_t t = 0; t < tok.size(); ++t) {
                            double n = 0, d = 0;
                            for (size_t k = 0; k < E4; ++k) { const double x = la[3][t * E4 + k], y = lb[3][t * E4 + k]; n += (x - y) * (x - y); d += x * x; }
                            printf(" %.1e", std::sqrt(n / std::max(d, 1e-30)));
                        }
                        printf("\n");
                    }
                }
            }
            CHECK(ok_bound);
        }
    }
}

// the fused graph against the independent reference (20 tokens, f32 control GGUF, sims off): each fusion alone at the plain graph's tolerance, all of them together
// at the flip bound (two ulp-level changes can flip one near-tie router decision of the random-weight tiny model, see test_fusion_model_equivalence)
static void test_fusion_reference(llama_model & f32, ggml_backend_t cpu, const fixtures & f) {
    printf("fusion_reference\n");
    const auto tok = tokens_of(f, "tok20");
    for (int mask : { DSV4_FUSE_SWIGLU, DSV4_FUSE_MOESUM, DSV4_FUSE_HADAMARD, DSV4_FUSE_VIEWS, DSV4_FUSE_IDXSCORE, DSV4_FUSE_TOPK, DSV4_FUSE_ALL }) {
        for (int mode : { 0, 1 }) {
            run_cfg rc; rc.fuse = mask;
            const auto got = run_model(f32, cpu, tok, mode ? ones((int) tok.size()) : single((int) tok.size()), rc);
            char what[96];
            snprintf(what, sizeof what, "fusion mask %2d, %s", mask, mode ? "decode" : "prefill");
            expect_close(what, got, f["f32.base20.logits"], mask == DSV4_FUSE_ALL ? 1e-2 : F32_TOL);
        }
    }
}

// the F16 storage of the replicated compressor / indexer / router matrices (gguf_subset.py --f16-tensors): `b` is a tiny model whose matrices hold bf16 values
// (as the real checkpoint does) stored as F32, `h` the same model stored as F16 (the values are identical). On the device (DSV4_TEST_BACKEND) the F16 mat-vec reads F32
// activations, so the two agree to float noise; the CPU kernel rounds the activation to F16 for an F16 weight (vec_dot_type), a 5e-4 relative step, which the 20 token logits
// show as ~1e-3 (a bound, not a measurement of the production path)
static void test_f16_small_matches_f32_storage(llama_model & h, llama_model & b, ggml_backend_t cpu, const fixtures & f) {
    printf("f16_small_matches_f32_storage\n");
    CHECK(h.layers[2].dsv4.comp_wkv->type == GGML_TYPE_F16 && h.layers[2].dsv4.idx_wkv->type == GGML_TYPE_F16 && h.layers[2].dsv4.gate_inp->type == GGML_TYPE_F16);
    CHECK(b.layers[2].dsv4.comp_wkv->type == GGML_TYPE_F32);
    const auto tok = tokens_of(f, "tok20");
    const auto x = run_model(b, cpu, tok, single((int) tok.size()));
    const auto y = run_model(h, cpu, tok, single((int) tok.size()));
    // the prefill graph multiplies several tokens at once (the device's matmul path rounds the activation to F16 for any weight type, F32 weights included), so the whole-model
    // bound is the F16 activation step either way; the decode path (one token) is checked separately below, where the device reads the F32 activation
    expect_close("f16 storage vs f32 storage of the same bf16 values", y, x, g_dev ? 5e-3 : 5e-2);
}

// the decode matvec on the device: F16 weights holding bf16 values give the F32 weights' result to float noise (the activation stays F32)
static void test_f16_matvec_device_exact(ggml_backend_t cpu) {
    if (!g_dev) return;
    printf("f16_matvec_device_exact\n");
    for (int64_t k_m : { 1024, 256, 512, 8 }) {
        const int64_t K = 4096, M = k_m;
        std::vector<float> w((size_t) (K * M)), x((size_t) K);
        uint32_t r = 777u + (uint32_t) M;
        auto rnd = [&]() { r = r * 1664525u + 1013904223u; return ((float) (r >> 8) / 16777216.0f - 0.5f); };
        for (auto & v : w) { uint32_t u; v = rnd() * 0.2f; memcpy(&u, &v, 4); u &= 0xFFFF0000u; memcpy(&v, &u, 4); }   // bf16 values
        for (auto & v : x) v = rnd() * 4.0f;
        std::vector<float> res[2];
        for (int h = 0; h < 2; ++h) {
            ggml_init_params ip = { 64u * 1024 * 1024, nullptr, true };
            ggml_context * c = ggml_init(ip);
            ggml_cgraph * g = ggml_new_graph_custom(c, 64, false);
            ggml_tensor * wt = ggml_new_tensor_2d(c, h ? GGML_TYPE_F16 : GGML_TYPE_F32, K, M);
            ggml_tensor * xt = ggml_new_tensor_2d(c, GGML_TYPE_F32, K, 1);
            ggml_set_input(wt); ggml_set_input(xt);
            ggml_tensor * y = ggml_mul_mat(c, wt, xt);
            ggml_set_output(y);
            ggml_build_forward_expand(g, y);
            ggml_backend_t sb[2] = { g_dev, cpu };
            ggml_backend_sched_t sched = ggml_backend_sched_new(sb, nullptr, 2, 64, false, true);
            ggml_backend_sched_set_tensor_backend(sched, wt, g_dev);
            ggml_backend_sched_set_tensor_backend(sched, xt, g_dev);
            CHECK(ggml_backend_sched_alloc_graph(sched, g));
            CHECK(ggml_backend_sched_get_tensor_backend(sched, y) == g_dev);
            if (h) { std::vector<ggml_fp16_t> w16(w.size()); ggml_fp32_to_fp16_row(w.data(), w16.data(), (int64_t) w.size()); ggml_backend_tensor_set(wt, w16.data(), 0, w16.size() * 2); }
            else ggml_backend_tensor_set(wt, w.data(), 0, w.size() * 4);
            ggml_backend_tensor_set(xt, x.data(), 0, x.size() * 4);
            CHECK(ggml_backend_sched_graph_compute(sched, g) == GGML_STATUS_SUCCESS);
            res[h].resize((size_t) M);
            ggml_backend_tensor_get(y, res[h].data(), 0, (size_t) M * 4);
            ggml_backend_sched_free(sched);
            ggml_free(c);
        }
        const double e = rel_diff(res[1], res[0]);
        printf("  m=%lld k=%lld: F16 vs F32 weights (bf16 values), one token, on the device: rel diff %.3e\n", (long long) M, (long long) K, e);
        CHECK(e < 1e-6);
    }
}

// node counts: every fusion removes nodes, the kill switches bring the plain counts back
static void test_fusion_node_counts(llama_model & f32, ggml_backend_t cpu) {
    printf("fusion_node_counts\n");
    setenv("LLAMA_DSV4_ACT_SIM", "fp8+fp4", 1);
    auto total = [&](int mask) { g_census_fuse = mask; return model_census(f32, cpu, 6, 150, 1, true); };
    const census plain = total(0), all = total(DSV4_FUSE_ALL);
    printf("  6-layer tiny model, one decode token: plain %d nodes (%d compute), all fusions %d (%d compute)\n", plain.total, plain.compute, all.total, all.compute);
    for (int i = 0; i < DSV4_FUSE_COUNT; ++i) {
        if (!((1 << i) & DSV4_FUSE_ALL)) continue;
        const census one = total(1 << i);
        printf("  only %s: %d nodes (%d compute)\n", DSV4_FUSE_NAMES[i], one.total, one.compute);
        CHECK(one.total < plain.total);
    }
    CHECK(all.total < plain.total);
    g_census_fuse = -1;
    setenv("LLAMA_DSV4_ACT_SIM", "none", 1);
}

static llama_context * make_decode_ctx(llama_model * m);
static std::vector<float> decode_call(llama_context * ctx, const std::vector<int32_t> & t, int first, int n, int64_t V);

// the default and the kill switch of the real decode path: llm_build_deepseek4 reads LLAMA_DSV4_ACT_SIM once per graph build
static void test_act_sim_env_default_and_kill_switch(llama_model & f32, ggml_backend_t cpu, const fixtures & f) {
    printf("act_sim_env_default_and_kill_switch\n");
    CHECK(dsv4_act_sim_parse(nullptr) == 3 && dsv4_act_sim_parse("") == 3 && dsv4_act_sim_parse("fp8+fp4") == 3);   // DEFAULT ON
    CHECK(dsv4_act_sim_parse("none") == 0 && dsv4_act_sim_parse("fp8") == DSV4_ACT_SIM_FP8 && dsv4_act_sim_parse("fp4") == DSV4_ACT_SIM_FP4);
    for (const char * bad : { "FP8", "fp8,fp4", "off", "0", "1", "fp8 fp4" }) {
        bool threw = false;
        try { dsv4_act_sim_parse(bad); } catch (const std::runtime_error &) { threw = true; }
        CHECK(threw);   // a typo must not silently change the numerics
    }
    const auto tok = tokens_of(f, "tok_sim");
    const int64_t V = f32.output->ne[1];
    auto decode_all = [&](const char * env) {
        if (env) setenv("LLAMA_DSV4_ACT_SIM", env, 1); else unsetenv("LLAMA_DSV4_ACT_SIM");
        llama_context * ctx = make_decode_ctx(&f32);
        const auto out = decode_call(ctx, tok, 0, (int) tok.size(), V);
        llama_free(ctx);
        return out;
    };
    const auto def    = decode_all(nullptr);          // unset = both ON
    const auto both   = decode_all("fp8+fp4");
    const auto none   = decode_all("none");
    const auto fp8    = decode_all("fp8");
    setenv("LLAMA_DSV4_ACT_SIM", "none", 1);   // back to the plain graph for every later test
    run_cfg r_none; r_none.act_sim = 0;
    run_cfg r_both; r_both.act_sim = 3;
    const auto g_none = run_model(f32, cpu, tok, single((int) tok.size()), r_none);
    const auto g_both = run_model(f32, cpu, tok, single((int) tok.size()), r_both);
    expect_close("decode path, env unset == both ON (bit equal)", def, both, 1e-12);
    expect_close("decode path, env none vs plain graph", none, g_none, STEP_TOL);
    expect_close("decode path, env both vs model graph sims 3", both, g_both, STEP_TOL);
    expect_close("decode path, env none vs reference without sims", none, f["nosim.f32.simp.logits"], F32_TOL);
    expect_close("decode path, env fp8+fp4 vs reference with sims", both, f["simboth.f32.simp.logits"], F32_TOL);
    expect_close("decode path, env fp8 vs reference fp8 only", fp8, f["simfp8.f32.simp.logits"], F32_TOL);
    CHECK(rel_diff(both, none) > 1e-2);
    // a bad value fails the graph build loudly: the reserve graph of the context creation throws, llama_init_from_model returns null (logged)
    setenv("LLAMA_DSV4_ACT_SIM", "bogus", 1);
    bool failed = false;
    try {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 256; cp.n_batch = 256; cp.n_ubatch = 64; cp.n_seq_max = 1; cp.n_threads = g_threads; cp.n_threads_batch = g_threads;
        llama_context * ctx = llama_init_from_model(&f32, cp);
        failed = ctx == nullptr;
        if (ctx) llama_free(ctx);
    } catch (const std::exception &) { failed = true; }
    setenv("LLAMA_DSV4_ACT_SIM", "none", 1);   // back to the plain graph for every later test
    printf("  LLAMA_DSV4_ACT_SIM=bogus: the build %s\n", failed ? "fails loudly" : "DID NOT FAIL");
    CHECK(failed);
}

// Node census of the simulations (Task 9C): the fp8 simulation of the KV nope dims takes the place of the contiguous copy (ggml_cont of the strided nope view) the concat needs
// anyway, so it adds NO node; the fp4 simulation of the indexer q and of the indexer's entries is one new node each, in ratio-4 layers only.
static void test_graph_node_census_sims_delta(llama_model & f32, ggml_backend_t cpu) {
    printf("graph_node_census_sims_delta\n");
    g_census_fuse = 0;   // the plain graph: with the VIEWS fusion the fp8 simulation no longer takes the place of a cont (+1 node per site instead of +0)
    const int64_t POS = 150;
    auto cum = [&](const char * env) {
        setenv("LLAMA_DSV4_ACT_SIM", env, 1);
        std::vector<census> v;
        for (int k = 0; k <= 6; ++k) v.push_back(model_census(f32, cpu, k, POS, 1, true));
        return v;
    };
    const auto none = cum("none"), both = cum("fp8+fp4"), fp8 = cum("fp8"), fp4 = cum("fp4");
    setenv("LLAMA_DSV4_ACT_SIM", "none", 1);
    int d_ratio4 = -1;
    for (int il = 0; il < 6; ++il) {
        const int dt = (both[il + 1].total - both[il].total) - (none[il + 1].total - none[il].total);
        const int dc = (both[il + 1].compute - both[il].compute) - (none[il + 1].compute - none[il].compute);
        const int d8 = (fp8[il + 1].total - fp8[il].total) - (none[il + 1].total - none[il].total);
        const int d4 = (fp4[il + 1].total - fp4[il].total) - (none[il + 1].total - none[il].total);
        printf("  layer %d (ratio %u): both %+d nodes (%+d compute), fp8 only %+d, fp4 only %+d\n", il, f32.hparams.compress_ratio(il), dt, dc, d8, d4);
        const bool r4 = f32.hparams.compress_ratio(il) == 4;
        CHECK(dt == (r4 ? 2 : 0) && dc == dt && d8 == 0 && d4 == (r4 ? 2 : 0));
        if (r4) d_ratio4 = dt;
    }
    CHECK(both[0].total == none[0].total);
    const int ops_none = none[6].ops.count("DSV4_ACTQ") ? none[6].ops.at("DSV4_ACTQ") : 0;
    // the fp8 simulation: 1 (kv) per layer + 1 (compressor entries) per compressed layer = 6 + 4; fp4: 2 per ratio-4 layer
    const int ops_both = both[6].ops.count("DSV4_ACTQ") ? both[6].ops.at("DSV4_ACTQ") : 0;
    printf("  tiny model (6 layers, 2 ratio-4): %d -> %d nodes (+%d), DSV4_ACTQ nodes %d -> %d; production mix (21 ratio-4 layers x %+d): %+d nodes of 10743 per decode token\n",
           none[6].total, both[6].total, both[6].total - none[6].total, ops_none, ops_both, d_ratio4, 21 * d_ratio4);
    CHECK(ops_none == 0 && ops_both == 6 + 4 + 4);
    CHECK(both[6].total - none[6].total == 4);
    g_census_fuse = -1;
}

static void test_decode_equals_prefill_logits(llama_model & f32, ggml_backend_t cpu, const fixtures & f) {
    printf("decode_equals_prefill_logits\n");
    const auto tok = tokens_of(f, "tok20");
    const int n = (int) tok.size();
    const auto pre = run_model(f32, cpu, tok, single(n));
    const auto dec = run_model(f32, cpu, tok, ones(n));                                     // token by token (the 1-token path)
    const auto mix = run_model(f32, cpu, tok, { 7, 1, 1, 5, 1, 4, 1 });                     // ragged ubatches, the window (16) wraps in the 3rd
    CHECK((int) (7 + 1 + 1 + 5 + 1 + 4 + 1) == n);
    expect_close("decode (20 x 1 token) vs one prefill", dec, pre, STEP_TOL);
    expect_close("ragged ubatches vs one prefill", mix, pre, STEP_TOL);
    // and the decode path against the independent reference, not only against our own prefill
    expect_close("decode vs reference", dec, f["f32.base20.logits"], F32_TOL);
    expect_argmax("decode", dec, f["f32.base20.logits"], f32.output->ne[1]);
    // a stream that crosses the first compressed block of the ratio-128 layers: 150 tokens one at a time vs one prefill
    const auto tl = tokens_of(f, "tok_long");
    // The 2e-6 bound needs the two runs to take the same near-tie decisions (router, indexer top-k) on 150 random-weight tokens, which holds only while no
    // score sits within an ulp of its neighbour: the Task 15 fusions change the float rounding by an ulp (swiglu_limit: scalar expf instead of the vectorised one), which on
    // this seed flips one near-tie in ONE of the two runs (5.2e-3). So the strict step check runs on the plain graph (fuse = 0: graph logic, not rounding), and the fused
    // graph is held to the reference (LONG_TOL) and to its own plain twin within the same tolerance.
    run_cfg plain; plain.fuse = 0;
    const auto pl = run_model(f32, cpu, tl, single((int) tl.size()), plain);
    const auto dl = run_model(f32, cpu, tl, ones((int) tl.size()), plain);
    expect_close("150 tokens decode vs prefill", dl, pl, STEP_TOL);
    expect_close("150 tokens decode vs reference", dl, f["f32.long150.logits"], LONG_TOL);
    run_cfg fused; fused.fuse = DSV4_FUSE_ALL;
    const auto pf = run_model(f32, cpu, tl, single((int) tl.size()), fused);
    const auto df = run_model(f32, cpu, tl, ones((int) tl.size()), fused);
    expect_close("150 tokens fused prefill vs reference", pf, f["f32.long150.logits"], LONG_TOL);
    expect_close("150 tokens fused decode vs reference", df, f["f32.long150.logits"], LONG_TOL);
    expect_close("150 tokens fused vs plain decode (flip bound)", df, dl, LONG_TOL);
}

// ---- Task 9a: layer subsets, small-module dtypes, LLAMA_DSV4_DUMP_LAYERS ---------------------------------------------------------------

// `convert --layers 1-2,4,5` (make_tiny_gguf.SUBSET): the subset model's logits and EVERY layer's residual stream equal the reference run over the same original
// layers (RefModel.forward(layers=[1,2,4,5]), f32 control weights). Layer 0 of the subset is the original hash layer 1, so a wrong per-layer hash flag fails here.
static void test_layer_subset_matches_reference(llama_model & sub, ggml_backend_t cpu, const fixtures & f) {
    printf("layer_subset_matches_reference\n");
    CHECK(sub.hparams.n_layer() == 4 && sub.hparams.dsv4_is_subset);
    const auto tok = tokens_of(f, "tok20");
    std::vector<std::vector<float>> layers;
    run_cfg rc; rc.layers = &layers;
    const auto got = run_model(sub, cpu, tok, single((int) tok.size()), rc);
    CHECK(layers.size() == 4);
    for (size_t j = 0; j < 4; ++j) {
        char b[64];
        snprintf(b, sizeof b, "subset layer %zu (original %u) stream", j, sub.hparams.dsv4_original_layer((uint32_t) j));
        expect_close(b, layers[j], f["sub.base20.layer" + std::to_string(j)], F32_TOL);
    }
    expect_close("subset logits", got, f["sub.base20.logits"], F32_TOL);
    expect_argmax("subset", got, f["sub.base20.logits"], sub.output->ne[1]);
}

// `--small-dtype f16|q8_0`: the compressor / indexer projections and the router gate stored narrow. The logits against the F32 control (same code, same prompt).
// Measured on the tiny model (tok20, printed by every run): f16 6.9e-3 max-rel (rms 5.5e-3), q8_0 8.9e-3 max-rel (rms 1.1e-2), argmax equal at 20 / 20. The
// checkpoint's own bf16 values are exact in F16, so the f16 error is the F16 ROUNDING OF THE ACTIVATION that ggml's CPU matmul applies in front of an F16 weight
// (2^-11 relative per element), amplified by the compressor / indexer recurrences; tolerances are 2x / 4.5x the measured gaps.
static const double SMALL_F16_TOL = 1.5e-2;
static const double SMALL_Q8_TOL  = 4e-2;
static void test_small_dtype_logits_stay_close(llama_model & f32, llama_model & f16, llama_model & q8, ggml_backend_t cpu, const fixtures & f) {
    printf("small_dtype_logits_stay_close\n");
    CHECK(f16.layers[2].dsv4.comp_wkv->type == GGML_TYPE_F16 && f16.layers[2].dsv4.gate_inp->type == GGML_TYPE_F16 && f16.layers[2].dsv4.comp_ape->type == GGML_TYPE_F32);
    CHECK(q8.layers[2].dsv4.comp_wkv->type == GGML_TYPE_Q8_0 && q8.layers[2].dsv4.idx_weights_proj->type == GGML_TYPE_Q8_0);
    const auto tok = tokens_of(f, "tok20");
    const auto ctl = run_model(f32, cpu, tok, single((int) tok.size()));
    const auto a   = run_model(f16, cpu, tok, single((int) tok.size()));
    const auto b   = run_model(q8, cpu, tok, single((int) tok.size()));
    expect_close("small-dtype f16 vs f32 control", a, ctl, SMALL_F16_TOL);
    expect_argmax("small f16", a, ctl, f32.output->ne[1]);
    expect_close("small-dtype q8_0 vs f32 control", b, ctl, SMALL_Q8_TOL);
    expect_argmax("small q8_0", b, ctl, f32.output->ne[1]);
    CHECK(rel_diff(a, ctl) > 0.0);   // really narrower, not a copy
}

static llama_context * make_decode_ctx(llama_model * m) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256; cp.n_batch = 256; cp.n_ubatch = 64; cp.n_seq_max = 1;
    cp.n_threads = g_threads; cp.n_threads_batch = g_threads;
    cp.n_spec_rollback = 24;
    llama_context * c = llama_init_from_model(m, cp);
    CHECK(c != nullptr);
    return c;
}

// tokens [first, first + n) at positions first.. in ONE llama_decode call; logits [n][V]
static std::vector<float> decode_call(llama_context * ctx, const std::vector<int32_t> & t, int first, int n, int64_t V) {
    std::vector<llama_token> tok(t.begin() + first, t.begin() + first + n);
    std::vector<llama_pos> pos(n);
    std::vector<int32_t> n_seq(n, 1);
    std::vector<llama_seq_id> seq(n, 0);
    std::vector<llama_seq_id *> seq_ptr(n);
    std::vector<int8_t> logits(n, 1);
    for (int i = 0; i < n; ++i) { pos[i] = first + i; seq_ptr[i] = &seq[i]; }
    llama_batch b = { n, tok.data(), nullptr, pos.data(), n_seq.data(), seq_ptr.data(), logits.data() };
    CHECK(llama_decode(ctx, b) == 0);
    std::vector<float> out;
    for (int i = 0; i < n; ++i) {
        const float * p = llama_get_logits_ith(ctx, i);
        CHECK(p);
        out.insert(out.end(), p, p + V);
    }
    return out;
}

static std::vector<char> slurp(const std::string & path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    CHECK(in.good());
    std::vector<char> v((size_t) in.tellg());
    in.seekg(0);
    in.read(v.data(), (std::streamsize) v.size());
    return v;
}

// LLAMA_DSV4_DUMP_LAYERS through the REAL decode path (llama_decode, ragged ubatches, the V4 memory): the dumped residual of every layer equals the
// direct graph runner's layer_out (same graph code; the real path pads the entry width and ring-addresses, so STEP_TOL, not bit equality), the manifest is
// right, the expert ids are valid (hash layer: equal to tid2eid[token]), the logits with and without the dump are identical (the dump must not touch the
// numerics), and a graph built with the variable unset writes nothing.
static void test_dump_layers_equals_layer_out(llama_model & m, ggml_backend_t cpu, const fixtures & f, const std::string & gguf_dir) {
    printf("dump_layers_equals_layer_out\n");
    const auto tok = tokens_of(f, "tok20");
    const std::vector<int> chunks = { 7, 1, 1, 5, 1, 4, 1 };
    const int64_t V = m.output->ne[1];
    const auto & hp = m.hparams;
    std::vector<std::vector<float>> direct;
    run_cfg rc; rc.layers = &direct;
    const auto direct_logits = run_model(m, cpu, tok, chunks, rc);

    const std::string dir = gguf_dir + "/dump-test-" + std::to_string((long long) getpid());
    // 1) dump off: nothing is written, logits are the baseline
    unsetenv("LLAMA_DSV4_DUMP_LAYERS");
    setenv("LLAMA_DSV4_DUMP_DIR", dir.c_str(), 1);
    std::vector<float> off;
    {
        llama_context * ctx = make_decode_ctx(&m);
        int first = 0;
        for (int n : chunks) { const auto o = decode_call(ctx, tok, first, n, V); off.insert(off.end(), o.begin(), o.end()); first += n; }
        llama_free(ctx);
    }
    struct stat sb;
    CHECK(stat(dir.c_str(), &sb) != 0);   // not even the directory

    // 2) dump all layers (the disk guard reads a pretend-free figure: this test is about the content, test_dump_disk_guard about the guard)
    setenv("LLAMA_DSV4_DUMP_FREE_BYTES", "100000000000", 1);
    setenv("LLAMA_DSV4_DUMP_LAYERS", "all", 1);
    std::vector<float> on;
    {
        llama_context * ctx = make_decode_ctx(&m);
        int first = 0;
        for (int n : chunks) { const auto o = decode_call(ctx, tok, first, n, V); on.insert(on.end(), o.begin(), o.end()); first += n; }
        llama_free(ctx);
    }
    unsetenv("LLAMA_DSV4_DUMP_LAYERS");
    CHECK(on.size() == off.size() && std::memcmp(on.data(), off.data(), on.size() * 4) == 0);   // bit-identical logits with the dump on
    expect_close("decode logits (dump on) vs direct runner", on, direct_logits, STEP_TOL);

    std::ifstream mj(dir + "/manifest.json");
    CHECK(mj.good());
    const nlohmann::json man = nlohmann::json::parse(mj);
    CHECK(man["format"] == "llama-dsv4-dump-1" && man["dtype"] == "float32");
    CHECK(man["n_embd"] == (int64_t) hp.n_embd && man["hc"] == (int64_t) hp.hc_mult && man["n_tokens"] == (int64_t) tok.size());
    CHECK(man["tokens"].get<std::vector<int32_t>>() == tok);
    CHECK(man["layers"].size() == hp.n_layer() && man["ubatches"].size() == chunks.size());
    const size_t stride = (size_t) hp.hc_mult * hp.n_embd;
    for (uint32_t il = 0; il < hp.n_layer(); ++il) {
        const auto & L = man["layers"][il];
        CHECK(L["index"] == (int) il && L["original_id"] == (int) hp.dsv4_original_layer(il));
        const auto raw = slurp(dir + "/" + L["residual"].get<std::string>());
        CHECK(raw.size() == tok.size() * stride * 4);
        std::vector<float> got(raw.size() / 4);
        std::memcpy(got.data(), raw.data(), raw.size());
        char b[64];
        snprintf(b, sizeof b, "dumped layer %u vs direct layer_out", il);
        expect_close(b, got, direct[il], STEP_TOL);
        snprintf(b, sizeof b, "dumped layer %u vs reference", il);
        expect_close(b, got, f["f32.base20.layer" + std::to_string(il)], F32_TOL);
        const auto ids = slurp(dir + "/" + L["experts"].get<std::string>());
        CHECK(ids.size() == tok.size() * hp.n_expert_used() * 4);
        const int32_t * e = (const int32_t *) ids.data();
        for (size_t i = 0; i < tok.size() * hp.n_expert_used(); ++i) CHECK(e[i] >= 0 && e[i] < (int32_t) hp.n_expert);
        // the build's indexer selection: ratio-4 layers only; per token, the complete entries (idx < (t + 1) / 4) are ALL selected while there are <= K of them, else exactly K
        CHECK(man["act_sim"] == "none");                                   // the RESOLVED mode (the environment of this test), never the raw string
        if (hp.compress_ratio(il) == 4) {
            const int64_t K = man["topk_k"].get<int64_t>();
            CHECK(L.contains("topk") && K == (int64_t) hp.index_topk);
            const auto tkraw = slurp(dir + "/" + L["topk"].get<std::string>());
            CHECK(tkraw.size() == tok.size() * (size_t) K * 4);
            const int32_t * tk = (const int32_t *) tkraw.data();
            for (size_t t = 0; t < tok.size(); ++t) {
                std::set<int32_t> valid;
                for (int64_t c = 0; c < K; ++c) { const int32_t v = tk[t * K + c]; CHECK(v >= -1); if (v >= 0 && v < (int32_t) ((t + 1) / 4)) valid.insert(v); }
                CHECK((int64_t) valid.size() == std::min<int64_t>(K, (int64_t) ((t + 1) / 4)));
            }
        } else {
            CHECK(!L.contains("topk"));
        }
        if (hp.dsv4_is_hash_layer(il)) {
            const ggml_tensor * t2e = m.layers[il].dsv4.gate_tid2eid;
            std::vector<int32_t> tab((size_t) ggml_nelements(t2e));
            ggml_backend_tensor_get(t2e, tab.data(), 0, tab.size() * 4);
            for (size_t i = 0; i < tok.size(); ++i) {
                for (uint32_t k = 0; k < hp.n_expert_used(); ++k) CHECK(e[i * hp.n_expert_used() + k] == tab[(size_t) tok[i] * hp.n_expert_used() + k]);
            }
        }
    }
    // 3) a list selects layers; a rollback to position 8 truncates the dump, a new sequence restarts it
    setenv("LLAMA_DSV4_DUMP_LAYERS", "1,3-4", 1);
    {
        llama_context * ctx = make_decode_ctx(&m);
        decode_call(ctx, tok, 0, 12, V);
        const auto m1 = nlohmann::json::parse(std::ifstream(dir + "/manifest.json"));
        CHECK(m1["layers"].size() == 3 && m1["layers"][0]["index"] == 1 && m1["layers"][2]["index"] == 4 && m1["n_tokens"] == 12);
        const auto before = slurp(dir + "/layer_003.f32");
        CHECK(before.size() == 12 * stride * 4);
        // a rollback to position 8 and a re-decode of the same tokens leaves the dump as it was (the files are truncated to 8 tokens, then appended)
        CHECK(llama_memory_seq_rm(llama_get_memory(ctx), 0, 8, -1));
        decode_call(ctx, tok, 8, 4, V);
        const auto after = slurp(dir + "/layer_003.f32");
        CHECK(after.size() == before.size());
        double worst = 0;
        for (size_t i = 0; i < before.size() / 4; ++i) worst = std::max(worst, (double) std::fabs(((const float *) after.data())[i] - ((const float *) before.data())[i]));
        CHECK(worst < 1e-4);
        const auto m2 = nlohmann::json::parse(std::ifstream(dir + "/manifest.json"));
        CHECK(m2["n_tokens"] == 12 && m2["ubatches"].dump() == "[[0,8],[8,4]]");
        llama_free(ctx);
    }
    unsetenv("LLAMA_DSV4_DUMP_LAYERS");
    unsetenv("LLAMA_DSV4_DUMP_DIR");
    unsetenv("LLAMA_DSV4_DUMP_FREE_BYTES");
    // cleanup of our own temp directory
    std::string cmd = "rm -rf '" + dir + "'";
    CHECK(system(cmd.c_str()) == 0);
}

// the disk guard of the dump: an unaffordable dump is refused LOUDLY (manifest "failed", no layer file), decoding goes on with the same logits, the thresholds are
// the documented ones (20 GiB must stay free after the estimate, 5 GiB margin), an unwritable directory fails instead of crashing
static void test_dump_disk_guard(llama_model & m, const fixtures & f, const std::string & gguf_dir) {
    printf("dump_disk_guard\n");
    const auto tok = tokens_of(f, "tok20");
    const int64_t V = m.output->ne[1];
    const std::string dir = gguf_dir + "/dump-guard-" + std::to_string((long long) getpid());
    auto run = [&](const char * free_bytes, const char * min_free) {
        setenv("LLAMA_DSV4_DUMP_LAYERS", "all", 1);
        setenv("LLAMA_DSV4_DUMP_DIR", dir.c_str(), 1);
        if (free_bytes) setenv("LLAMA_DSV4_DUMP_FREE_BYTES", free_bytes, 1); else unsetenv("LLAMA_DSV4_DUMP_FREE_BYTES");
        if (min_free) setenv("LLAMA_DSV4_DUMP_MIN_FREE", min_free, 1); else unsetenv("LLAMA_DSV4_DUMP_MIN_FREE");
        std::string cmd = "rm -rf '" + dir + "'";
        CHECK(system(cmd.c_str()) == 0);
        llama_context * ctx = make_decode_ctx(&m);
        const auto lg = decode_call(ctx, tok, 0, 12, V);
        llama_free(ctx);
        unsetenv("LLAMA_DSV4_DUMP_LAYERS"); unsetenv("LLAMA_DSV4_DUMP_DIR");
        unsetenv("LLAMA_DSV4_DUMP_FREE_BYTES"); unsetenv("LLAMA_DSV4_DUMP_MIN_FREE");
        return lg;
    };
    auto manifest_failed = [&]() { std::ifstream in(dir + "/manifest.json"); CHECK(in.good()); return nlohmann::json::parse(in).contains("failed"); };
    const auto base = run("100000000000", "1000");               // plenty of room: dumps
    CHECK(!manifest_failed());
    const auto tiny = run("1000", nullptr);                      // 1000 bytes free (< the 20 GiB floor): refused, decoding unaffected
    CHECK(manifest_failed());
    struct stat sb;
    CHECK(stat((dir + "/layer_000.f32").c_str(), &sb) != 0);
    CHECK(tiny.size() == base.size() && std::memcmp(tiny.data(), base.data(), tiny.size() * 4) == 0);
    // the boundary: the estimate for 6 layers is a few MB plus the 5 GiB margin; free = 5.5 GiB with 1 GiB required leaves 0.5 GiB < 1 GiB: refused; 6.5 GiB: fine
    run("5905580032", "1073741824");  CHECK(manifest_failed());
    run("6979321856", "1073741824");  CHECK(!manifest_failed());
    // an unwritable directory fails loudly instead of crashing or throwing
    dsv4_dump_state st;
    std::vector<dsv4_dump_tensor> none;
    dsv4_dump_write(st, "/proc/dsv4-no-such-dir/x", 192, 4, 0, 1, tok.data(), none, [](int il) { return il; }, [](ggml_tensor *, void *, size_t) {}, 64);
    CHECK(st.dead);
    std::string cmd = "rm -rf '" + dir + "'";
    CHECK(system(cmd.c_str()) == 0);
}

// the parser of the variable (no model): a malformed value turns the dump off instead of dumping something unintended
static void test_dump_env_parse() {
    printf("dump_env_parse\n");
    bool ok;
    auto c = dsv4_dump_parse("all", &ok);
    CHECK(ok && c.on && c.all && c.selected(0) && c.selected(99));
    c = dsv4_dump_parse("0,3,5-7", &ok);
    CHECK(ok && c.on && !c.all && c.selected(0) && c.selected(3) && !c.selected(4) && c.selected(5) && c.selected(7) && !c.selected(8));
    for (const char * bad : { "x", "3-", "-3", "5-2", "1,,2", "1 2", "all,1", "1.5" }) {
        dsv4_dump_parse(bad, &ok);
        CHECK(!ok);
    }
    c = dsv4_dump_parse("", &ok);
    CHECK(ok && !c.on);
    c = dsv4_dump_parse(nullptr, &ok);
    CHECK(ok && !c.on);
}

static bool want(const char * name) {
    const char * only = getenv("DSV4_TEST_ONLY");
    return !only || !*only || strstr(name, only) != nullptr;
}

int main() {
    const char * dir = getenv("DSV4_TEST_GGUF");
    if (!dir || !*dir) {
        printf("test-deepseek4-model-graph: SKIP (DSV4_TEST_GGUF not set)\n");
        return 0;
    }
    const std::string d = std::string(dir) + "/";
    g_threads = std::max(1, (int) std::min(8u, std::thread::hardware_concurrency()));
    llama_backend_init();
    llama_log_set(quiet_log, nullptr);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, g_threads);
    if (const char * be = getenv("DSV4_TEST_BACKEND"); be && *be) {
        g_dev = ggml_backend_init_by_name(be, nullptr);
        CHECK(g_dev != nullptr);
        printf("test-deepseek4-model-graph: device backend %s\n", be);
    }
    if (const char * sc = getenv("DSV4_TEST_TOL_SCALE"); sc && *sc) g_tol_scale = atof(sc);

    setenv("LLAMA_DSV4_ACT_SIM", "none", 1);   // every pre-existing test below compares with the plain reference (sims off); test_act_sim_* set their own
    const fixtures f = load_fixtures(dir);
    llama_model * q8  = load(d + "dsv4-tiny.gguf");
    llama_model * f32 = load(d + "dsv4-tiny-f32.gguf");
    CHECK(f32->layers[3].dsv4.wq_a->type == GGML_TYPE_F32 && q8->layers[3].dsv4.wq_a->type == GGML_TYPE_Q8_0);
    CHECK(f32->layers[3].dsv4.ffn_gate_exps->type == GGML_TYPE_MXFP4);

    g_probe_model = f32;
    if (want("grouped_wo_a")) test_grouped_wo_a(*f32, cpu);
    if (want("fusion_hadamard_matches_butterfly")) test_fusion_hadamard_matches_butterfly(cpu);
    if (want("fusion_indexer_ops_match_chain")) test_fusion_indexer_ops_match_chain(cpu);
    if (want("fusion_model_equivalence")) test_fusion_model_equivalence(*f32, cpu, f);
    if (want("fusion_reference")) test_fusion_reference(*f32, cpu, f);
    if (want("f16_matvec_device_exact")) test_f16_matvec_device_exact(cpu);
    if (want("f16_small_matches_f32_storage")) {
        llama_model * h = load(d + "dsv4-tiny-bf16small-f16.gguf");
        llama_model * b = load(d + "dsv4-tiny-f32-bf16small.gguf");
        test_f16_small_matches_f32_storage(*h, *b, cpu, f);
        llama_model_free(h);
        llama_model_free(b);
    }
    if (want("fusion_node_counts")) test_fusion_node_counts(*f32, cpu);
    if (want("moe_sqrtsoftplus_selection_bias_matches_reference")) test_moe_sqrtsoftplus_selection_bias_matches_reference(*f32, cpu, f);
    if (want("moe_hash_layer_uses_tid2eid")) test_moe_hash_layer_uses_tid2eid(*f32, cpu, f);
    if (want("swiglu_limit_clamps_up_both_sides_gate_above_only")) test_swiglu_limit_clamps_up_both_sides_gate_above_only(*f32, cpu, f);
    if (want("swiglu_limit_production_binds")) test_swiglu_limit_production_binds(*f32, cpu, f);
    if (want("tiny_model_logits_match_reference")) test_tiny_model_logits_match_reference(*q8, *f32, cpu, f);
    if (want("dspark_taps_keep_layer_out")) test_dspark_taps_keep_layer_out(*f32, cpu, f);
    if (want("decode_equals_prefill_logits")) test_decode_equals_prefill_logits(*f32, cpu, f);
    if (want("graph_node_census_sims_delta")) test_graph_node_census_sims_delta(*f32, cpu);
    if (want("act_sim_model_logits")) test_act_sim_model_logits_match_reference(*f32, *q8, cpu, f);
    if (want("act_sim_env_default")) test_act_sim_env_default_and_kill_switch(*f32, cpu, f);
    if (want("graph_node_census")) {
        llama_model * g8 = load(d + "dsv4-tiny-g8-f32.gguf");   // 16 heads / 8 o-groups / expert ff 160: other dimensions, same layer types
        test_graph_node_census(*f32, *g8, cpu);
        llama_model_free(g8);
    }

    if (want("layer_subset_matches_reference")) {
        llama_model * sub = load(d + "dsv4-tiny-sub-f32.gguf");
        test_layer_subset_matches_reference(*sub, cpu, f);
        llama_model_free(sub);
    }
    if (want("small_dtype_logits_stay_close")) {
        llama_model * a = load(d + "dsv4-tiny-small-f16.gguf");
        llama_model * b = load(d + "dsv4-tiny-small-q8.gguf");
        test_small_dtype_logits_stay_close(*f32, *a, *b, cpu, f);
        llama_model_free(a);
        llama_model_free(b);
    }
    if (want("dump_env_parse")) test_dump_env_parse();
    if (want("dump_disk_guard")) test_dump_disk_guard(*f32, f, dir);
    if (want("dump_layers_equals_layer_out")) {
        test_dump_layers_equals_layer_out(*f32, cpu, f, dir);
        llama_model * sub = load(d + "dsv4-tiny-sub-f32.gguf");   // the manifest of a subset carries the original ids
        setenv("LLAMA_DSV4_DUMP_FREE_BYTES", "100000000000", 1);
        setenv("LLAMA_DSV4_DUMP_LAYERS", "all", 1);
        const std::string sdir = std::string(dir) + "/dump-sub-" + std::to_string((long long) getpid());
        setenv("LLAMA_DSV4_DUMP_DIR", sdir.c_str(), 1);
        llama_context * ctx = make_decode_ctx(sub);
        const auto tok = tokens_of(f, "tok20");
        decode_call(ctx, tok, 0, 6, sub->output->ne[1]);
        llama_free(ctx);
        unsetenv("LLAMA_DSV4_DUMP_LAYERS");
        unsetenv("LLAMA_DSV4_DUMP_DIR");
        unsetenv("LLAMA_DSV4_DUMP_FREE_BYTES");
        const nlohmann::json man = nlohmann::json::parse(std::ifstream(sdir + "/manifest.json"));
        CHECK(man["layers"].size() == 4);
        const int orig[4] = { 1, 2, 4, 5 };
        for (int j = 0; j < 4; ++j) CHECK(man["layers"][j]["original_id"] == orig[j] && man["layers"][j]["residual"] == std::string("layer_00") + std::to_string(orig[j]) + ".f32");
        std::string cmd = "rm -rf '" + sdir + "'";
        CHECK(system(cmd.c_str()) == 0);
        llama_model_free(sub);
    }

    llama_model_free(q8);
    llama_model_free(f32);
    ggml_backend_free(cpu);
    llama_backend_free();
    printf("test-deepseek4-model-graph: PASS\n");
    return 0;
}
