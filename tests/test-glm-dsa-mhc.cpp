// GLM-5.3 mHC residual (build_glm_mhc_pre / build_glm_mhc_post / build_glm_hc_head).
//
// Every build_glm_mhc_pre check runs twice: the unrolled reference graph and the fused GGML_OP_MHC_PRE / GGML_OP_MHC_POST
// ops (build_glm_mhc_pre_fused + the glm_mhc_weights overload of build_glm_mhc_post), and the two are compared directly.
// Part 1 needs nothing: synthetic weights vs an independent double-precision implementation of HF's
// Glm5NextTextHyperConnection (always runs).
// Part 2 needs the 4-layer F32 GGUF (env GLM_DSA_TEST_GGUF, tests/glm-dsa/make_test_gguf.py) and the committed
// blocks4/layers4 fixtures; without the env var it prints SKIP and exits 0. It checks the mHC weights, the collapse +
// layer norm and the expand against the HF captures (teacher-forced), then runs layers 0-3 end to end with the real
// KDA / dense MLP / DSA / MoE builders and reports the error growth per layer.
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
#include <string>
#include <thread>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)

// ---------------------------------------------------------------------------
// graph runner: inputs are F32 tensors of the given ne, filled from host vectors; returns the F32 outputs
// ---------------------------------------------------------------------------
struct in_spec {
    std::vector<int64_t> ne;
    const std::vector<float> * data;
};

using build_fn = std::function<std::vector<ggml_tensor *>(const glm_graph_ctx &, const std::vector<ggml_tensor *> &)>;

static std::vector<std::vector<float>> run_graph(const llama_model & model, ggml_backend_t cpu, const std::vector<in_spec> & ins, const build_fn & build) {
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
    const glm_graph_ctx g{ model, ctx0, gf };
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

static double max_abs(const std::vector<float> & a) { double m = 0; for (float x : a) m = std::max(m, (double) std::fabs(x)); return m; }
static double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double m = 0; for (size_t i = 0; i < a.size(); ++i) m = std::max(m, (double) std::fabs(a[i] - b[i])); return m;
}

// rel = max|got-ref| / max|ref|; the wrong-reference twin shows the check can fail
static double expect_close(const char * what, const std::vector<float> & got, const std::vector<float> & ref,
                           const std::vector<float> & wrong_ref, double tol_rel) {
    const double scale = max_abs(ref);
    const double rel   = max_abs_diff(got, ref) / scale;
    const double wrong = max_abs_diff(got, wrong_ref) / scale;
    printf("  %-34s scale %.4g  rel diff %.3e (tol %.0e)   vs wrong ref %.3e\n", what, scale, rel, tol_rel, wrong);
    CHECK(scale > 1e-3);
    CHECK(rel < tol_rel);
    CHECK(wrong > 20 * tol_rel);
    return rel;
}

// ---------------------------------------------------------------------------
// independent double-precision HF reference (straight loops)
// ---------------------------------------------------------------------------
struct mhc_ref {
    std::vector<double> pre, post, C; // [T*hc], [T*hc], [T*hc*hc] with C[t][i][j]
    std::vector<double> u;            // [T*E]
};

static double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// X [T][hc][E]; fn [(2+hc)*hc][hc*E] row-major (HF nn.Linear layout); base [(2+hc)*hc]; scale[3]
static mhc_ref mhc_reference(const std::vector<float> & X, const std::vector<float> & fn, const std::vector<float> & base,
                             const std::vector<float> & scale, int T, int hc, int E, double rms_eps, double hc_eps, int iters) {
    mhc_ref r;
    const int K = hc * E, M = (2 + hc) * hc;
    r.pre.resize((size_t) T * hc); r.post.resize((size_t) T * hc); r.C.resize((size_t) T * hc * hc); r.u.assign((size_t) T * E, 0.0);
    for (int t = 0; t < T; ++t) {
        const float * x = &X[(size_t) t * K];
        double ms = 0; for (int k = 0; k < K; ++k) ms += (double) x[k] * x[k];
        const double inv = 1.0 / std::sqrt(ms / K + rms_eps);
        std::vector<double> z(M);
        for (int m = 0; m < M; ++m) { double s = 0; for (int k = 0; k < K; ++k) s += (double) fn[(size_t) m * K + k] * (x[k] * inv); z[m] = s; }
        for (int n = 0; n < hc; ++n) {
            r.pre [(size_t) t * hc + n] = sigmoid(z[n] * scale[0] + base[n]) + hc_eps;
            r.post[(size_t) t * hc + n] = 2.0 * sigmoid(z[hc + n] * scale[1] + base[hc + n]);
        }
        std::vector<double> C((size_t) hc * hc);
        for (int i = 0; i < hc; ++i) {
            double mx = -1e300, zs = 0;
            for (int j = 0; j < hc; ++j) mx = std::max(mx, z[2 * hc + i * hc + j] * scale[2] + base[2 * hc + i * hc + j]);
            for (int j = 0; j < hc; ++j) { C[i * hc + j] = std::exp(z[2 * hc + i * hc + j] * scale[2] + base[2 * hc + i * hc + j] - mx); zs += C[i * hc + j]; }
            for (int j = 0; j < hc; ++j) C[i * hc + j] = C[i * hc + j] / zs + hc_eps;
        }
        auto colnorm = [&]() { for (int j = 0; j < hc; ++j) { double s = 0; for (int i = 0; i < hc; ++i) s += C[i * hc + j]; for (int i = 0; i < hc; ++i) C[i * hc + j] /= (s + hc_eps); } };
        auto rownorm = [&]() { for (int i = 0; i < hc; ++i) { double s = 0; for (int j = 0; j < hc; ++j) s += C[i * hc + j]; for (int j = 0; j < hc; ++j) C[i * hc + j] /= (s + hc_eps); } };
        colnorm();
        for (int it = 1; it < iters; ++it) { rownorm(); colnorm(); }
        for (int i = 0; i < hc * hc; ++i) r.C[(size_t) t * hc * hc + i] = C[i];
        for (int n = 0; n < hc; ++n) for (int h = 0; h < E; ++h) r.u[(size_t) t * E + h] += r.pre[(size_t) t * hc + n] * x[(size_t) n * E + h];
    }
    return r;
}

// X'[t][j][h] = post[t][j]*a[t][h] + sum_i C[t][i][j]*X[t][i][h]
static std::vector<double> expand_reference(const std::vector<float> & X, const std::vector<float> & a, const std::vector<float> & post,
                                            const std::vector<float> & C, int T, int hc, int E) {
    std::vector<double> o((size_t) T * hc * E);
    for (int t = 0; t < T; ++t) for (int j = 0; j < hc; ++j) for (int h = 0; h < E; ++h) {
        double s = (double) post[(size_t) t * hc + j] * a[(size_t) t * E + h];
        for (int i = 0; i < hc; ++i) s += (double) C[((size_t) t * hc + i) * hc + j] * X[((size_t) t * hc + i) * E + h];
        o[((size_t) t * hc + j) * E + h] = s;
    }
    return o;
}

static std::vector<float> to_f32(const std::vector<double> & v) { return std::vector<float>(v.begin(), v.end()); }

static const char * mode_name(bool fused) { return fused ? "fused" : "unrolled"; }
static glm_mhc_weights mhc_pre(bool fused, const glm_graph_ctx & g, ggml_tensor * X, ggml_tensor * fn, ggml_tensor * base, ggml_tensor * scale) {
    return fused ? build_glm_mhc_pre_fused(g, X, fn, base, scale) : build_glm_mhc_pre_unrolled(g, X, fn, base, scale);
}

// the packed GGML_OP_MHC_PRE layout from separate pre/post/C (u left zero): feeds ggml_mhc_post with fixture weights
static std::vector<float> pack_mhc(const std::vector<float> & pre, const std::vector<float> & post, const std::vector<float> & C, int T, int hc, int E) {
    const int M = (2 + hc) * hc;
    std::vector<float> w((size_t) (E + M) * T, 0.f);
    float * s = w.data() + (size_t) E * T;
    for (int t = 0; t < T; ++t) {
        for (int n = 0; n < hc; ++n) { s[(size_t) t * M + n] = pre[(size_t) t * hc + n]; s[(size_t) t * M + hc + n] = post[(size_t) t * hc + n]; }
        for (int k = 0; k < hc * hc; ++k) s[(size_t) t * M + 2 * hc + k] = C[(size_t) t * hc * hc + k];
    }
    return w;
}

// ---------------------------------------------------------------------------
// Part 1: synthetic weights, no GGUF
// ---------------------------------------------------------------------------
static void test_pure_math(ggml_backend_t cpu) {
    printf("pure math: synthetic mHC vs double-precision HF reference\n");
    const int T = 5, hc = 4, E = 96, M = (2 + hc) * hc;
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> X((size_t) T * hc * E), fn((size_t) M * hc * E), base(M), scale = { 0.9f, 0.7f, 1.3f }, a((size_t) T * E);
    for (auto & v : X) v = 3.0f * nd(rng) + 0.5f;
    for (auto & v : fn) v = nd(rng) * 0.03f; // logits std ~0.6: C stays well conditioned, so 20 iterations reach 1e-4 on rows too
    for (auto & v : base) v = 0.5f * nd(rng);
    for (auto & v : a) v = nd(rng);

    for (uint32_t iters : { 1u, 3u, 20u }) {
        std::unique_ptr<llama_model> model_ptr(llama_model_create(LLM_ARCH_GLM_DSA, llama_model_default_params()));
        llama_model & model = *model_ptr;
        model.hparams.hc_mult = hc; model.hparams.hc_sinkhorn_iters = iters; model.hparams.hc_eps = 1e-6f; model.hparams.f_norm_rms_eps = 1e-5f;
        const auto ref = mhc_reference(X, fn, base, scale, T, hc, E, 1e-5, 1e-6, (int) iters);
        std::vector<float> ref_u = to_f32(ref.u), ref_post = to_f32(ref.post), ref_pre = to_f32(ref.pre), ref_C = to_f32(ref.C);

        std::vector<std::vector<float>> by_mode[2];
        for (bool fused : { false, true }) {
        auto res = run_graph(model, cpu,
            { { { E, hc, T }, &X }, { { (int64_t) hc * E, M }, &fn }, { { M }, &base }, { { 3 }, &scale }, { { E, T }, &a } },
            [&](const glm_graph_ctx & g, const std::vector<ggml_tensor *> & t) {
                auto w = mhc_pre(fused, g, t[0], t[1], t[2], t[3]);
                // the expand from this mode's own weights (fused: GGML_OP_MHC_POST on the packed result)
                return std::vector<ggml_tensor *>{ w.u, w.post, w.pre, w.C, build_glm_mhc_post(g, t[0], t[4], w) };
            });
        by_mode[fused] = res;
        printf(" iters=%u [%s]\n", iters, mode_name(fused));
        // wrong refs: the transposed C (rows/columns swapped) and pre/post swapped
        std::vector<float> C_t(ref_C.size());
        for (int t = 0; t < T; ++t) for (int i = 0; i < hc; ++i) for (int j = 0; j < hc; ++j) C_t[((size_t) t * hc + i) * hc + j] = ref_C[((size_t) t * hc + j) * hc + i];
        // C is [hc(j), hc(i), T] in ggml == C[t][i][j] row-major, the same bytes as the reference
        if (iters == 1) {
            // one column normalisation only: the transposed matrix is a different matrix, the twin must fail
            expect_close("C", res[3], ref_C, C_t, 1e-5);
        } else {
            const double scale_C = max_abs(ref_C);
            const double rel = max_abs_diff(res[3], ref_C) / scale_C;
            printf("  %-34s scale %.4g  rel diff %.3e (tol 1e-5)\n", "C", scale_C, rel);
            CHECK(rel < 1e-5);
        }
        expect_close("pre",  res[2], ref_pre,  ref_post, 1e-5);
        expect_close("post", res[1], ref_post, ref_pre,  1e-5);
        expect_close("u",    res[0], ref_u,    std::vector<float>(ref_u.size(), 0.f), 1e-5);

        // row/col sums of C. HF's last op is the column normalisation, so columns are 1 up to eps/colsum; rows converge with
        // iterations (a nearly empty column makes eps visible after a single pass, hence the check only at the production 20)
        double worst_col = 0, worst_row = 0;
        for (int t = 0; t < T; ++t) for (int k = 0; k < hc; ++k) {
            double cs = 0, rs = 0;
            for (int m = 0; m < hc; ++m) { cs += res[3][((size_t) t * hc + m) * hc + k]; rs += res[3][((size_t) t * hc + k) * hc + m]; }
            worst_col = std::max(worst_col, std::fabs(cs - 1.0)); worst_row = std::max(worst_row, std::fabs(rs - 1.0));
        }
        printf("  C sums: worst |col sum - 1| %.3e, worst |row sum - 1| %.3e\n", worst_col, worst_row);
        if (iters == 20) { CHECK(worst_col < 1e-4); CHECK(worst_row < 1e-4); }
        expect_close("expand (own weights)", res[4], to_f32(expand_reference(X, a, ref_post, ref_C, T, hc, E)), X, 1e-5);
        }
        {
            const char * nm[] = { "u", "post", "pre", "C", "expand" };
            for (int k = 0; k < 5; ++k) {
                const double rel = max_abs_diff(by_mode[1][k], by_mode[0][k]) / max_abs(by_mode[0][k]);
                printf("  fused vs unrolled %-16s rel diff %.3e\n", nm[k], rel);
                CHECK(rel < 1e-5);
            }
        }

        // expand + head with the reference weights
        auto ex = run_graph(model, cpu,
            { { { E, hc, T }, &X }, { { E, T }, &a }, { { hc, T }, &ref_post }, { { hc, hc, T }, &ref_C } },
            [&](const glm_graph_ctx & g, const std::vector<ggml_tensor *> & t) {
                return std::vector<ggml_tensor *>{ build_glm_mhc_post(g, t[0], t[1], t[2], t[3]), build_glm_hc_head(g, t[0]) };
            });
        const auto ex_ref = to_f32(expand_reference(X, a, ref_post, ref_C, T, hc, E));
        expect_close("expand", ex[0], ex_ref, X, 1e-5);
        // GGML_OP_MHC_POST alone, on the reference weights
        const auto packed = pack_mhc(ref_pre, ref_post, ref_C, T, hc, E);
        auto exf = run_graph(model, cpu, { { { E, hc, T }, &X }, { { E, T }, &a }, { { (int64_t) packed.size() }, &packed } },
            [&](const glm_graph_ctx & g, const std::vector<ggml_tensor *> & t) {
                return std::vector<ggml_tensor *>{ ggml_mhc_post(g.ctx0, t[0], t[1], t[2]) };
            });
        expect_close("expand (GGML_OP_MHC_POST)", exf[0], ex_ref, X, 1e-5);
        std::vector<float> head_ref((size_t) T * E);
        for (int t = 0; t < T; ++t) for (int h = 0; h < E; ++h) { double s = 0; for (int n = 0; n < hc; ++n) s += X[((size_t) t * hc + n) * E + h]; head_ref[(size_t) t * E + h] = (float) (s / hc); }
        expect_close("hc_head", ex[1], head_ref, std::vector<float>(head_ref.size(), 0.f), 1e-6);
    }
}

// ---------------------------------------------------------------------------
// safetensors reader (f32 only), reads just the requested keys
// ---------------------------------------------------------------------------
static std::map<std::string, std::vector<float>> read_f32_safetensors(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    CHECK(f.good());
    uint64_t hlen = 0;
    f.read((char *) &hlen, 8);
    std::string hdr(hlen, '\0');
    f.read(hdr.data(), hlen);
    auto j = nlohmann::json::parse(hdr);
    std::map<std::string, std::vector<float>> out;
    for (auto it = j.begin(); it != j.end(); ++it) {
        if (it.key() == "__metadata__" || it.value()["dtype"].get<std::string>() != "F32") continue;
        const uint64_t b = it.value()["data_offsets"][0].get<uint64_t>();
        const uint64_t e = it.value()["data_offsets"][1].get<uint64_t>();
        std::vector<float> v((e - b) / 4);
        f.seekg(8 + hlen + b);
        f.read((char *) v.data(), e - b);
        out[it.key()] = std::move(v);
    }
    return out;
}

static std::vector<float> get(const std::map<std::string, std::vector<float>> & m, const std::string & k, size_t n) {
    auto it = m.find(k);
    if (it == m.end()) { fprintf(stderr, "fixture key missing: %s\n", k.c_str()); exit(1); }
    CHECK(it->second.size() == n);
    return it->second;
}

static std::vector<float> tensor_row_f32(const ggml_tensor * t, int64_t row) {
    CHECK(t->type == GGML_TYPE_F32);
    std::vector<float> v(t->ne[0]);
    ggml_backend_tensor_get(t, v.data(), row * t->nb[1], v.size() * 4);
    return v;
}

// out = rms_norm(u) * w
static ggml_tensor * glm_norm(const glm_graph_ctx & g, ggml_tensor * u, ggml_tensor * w) {
    return ggml_mul(g.ctx0, ggml_rms_norm(g.ctx0, u, g.model.hparams.f_norm_rms_eps), w);
}

// Part 2 tolerances (relative to max|ref|), ~4-7x the measured F32-vs-F32 floor on the seed-0 fixture:
//   pre/post/C vs HF: 1.2e-6 / 1.1e-6 / 2.7e-6 worst of 8 halves (TOL_W 1e-5)
//   collapse u, norm(u) vs attn_in / mlp_in, expand, hc_head: <= 8.5e-7 / 2.7e-7 / 0 (bit-identical to HF) / 0 (TOL_BLOCK 2e-6;
//   the collapse u check uses TOL_W because its scale is the un-normalised stream)
//   4-layer chain with the real blocks: 1.7e-6, 2.0e-6, 4.1e-6, 3.6e-6 for layers 0..3 (TOL_CHAIN 2e-5)
static const double TOL_W      = 1e-5;
static const double TOL_BLOCK  = 2e-6;
static const double TOL_CHAIN  = 2e-5;

int main() {
    const int nt = std::max(1, (int) std::min(8u, std::thread::hardware_concurrency()));
    llama_backend_init();
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, nt);

    test_pure_math(cpu);

    const char * gguf_path = getenv("GLM_DSA_TEST_GGUF");
    if (!gguf_path || !*gguf_path) {
        printf("test-glm-dsa-mhc: pure-math PASS; fixture part SKIP (GLM_DSA_TEST_GGUF not set; build it with tests/glm-dsa/make_test_gguf.py)\n");
        ggml_backend_free(cpu);
        return 0;
    }
    const char * fix_dir = getenv("GLM_DSA_FIXTURES");
    const std::string dir = fix_dir ? fix_dir : GLM_DSA_FIXTURE_DIR;

    llama_model_params mp = llama_model_default_params();
    mp.load_mode     = LLAMA_LOAD_MODE_MMAP;
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(gguf_path, mp);
    CHECK(model != nullptr);
    printf("loaded %s\n", gguf_path);

    const int64_t T = 16, E = 4096, hc = (int64_t) model->hparams.hc_mult;
    CHECK(hc == 4);
    const size_t n_x = (size_t) T * hc * E, n_a = (size_t) T * E, n_p = (size_t) T * hc, n_c = (size_t) T * hc * hc;

    const auto blk = read_f32_safetensors(dir + "/blocks4.safetensors");
    const auto lay = read_f32_safetensors(dir + "/layers4.safetensors");
    auto key = [](int il, const char * k) { return std::to_string(il) + "." + k; };

    // embedding stream: token ids 1..16 expanded to 4 streams (HF: inputs_embeds.unsqueeze(2).expand(hc))
    std::vector<float> emb(n_x);
    for (int64_t t = 0; t < T; ++t) {
        const auto row = tensor_row_f32(model->tok_embd, t + 1);
        for (int64_t n = 0; n < hc; ++n) memcpy(&emb[((size_t) t * hc + n) * E], row.data(), E * 4);
    }
    std::vector<std::vector<float>> states;   // states[L] = output of layer L (fixture)
    for (int il = 0; il < 4; ++il) states.push_back(get(lay, "layer" + std::to_string(il), n_x));
    // final = norm(mean of the 4 streams): the head mean is Task 5b's, but the mean builder is checked on the layer-3 state here

    // ---- teacher-forced mHC halves -----------------------------------------------------------------------------
    printf("teacher-forced halves (inputs from the HF fixtures)\n");
    double worst_w = 0, worst_blk = 0, worst_col = 0, worst_row = 0, worst_fu = 0;
    for (int il = 0; il < 4; ++il) {
        const auto & L = model->layers[il];
        const std::vector<float> & x_in = il == 0 ? emb : states[il - 1];
        std::vector<float> x_mid;
        for (int half = 0; half < 2; ++half) {
            const bool attn = half == 0;
            const char * nm = attn ? "attn" : "ffn";
            printf("layer %d %s half\n", il, nm);
            const auto & X = attn ? x_in : x_mid;
            ggml_tensor * fn = attn ? L.hc_attn_fn : L.hc_ffn_fn, * base = attn ? L.hc_attn_base : L.hc_ffn_base,
                        * scale = attn ? L.hc_attn_scale : L.hc_ffn_scale, * nw = attn ? L.attn_norm : L.ffn_norm;
            const auto f_pre  = get(blk, key(il, attn ? "attn_hc_pre"  : "ffn_hc_pre"),  n_p);
            const auto f_post = get(blk, key(il, attn ? "attn_hc_post" : "ffn_hc_post"), n_p);
            const auto f_C    = get(blk, key(il, attn ? "attn_hc_C"     : "ffn_hc_C"),    n_c);
            const auto f_in   = get(blk, key(il, attn ? "attn_in"       : "mlp_in"),      n_a);
            const auto f_out  = get(blk, key(il, attn ? "attn_out"      : "mlp_out"),     n_a);

            const auto w_in   = get(blk, key((il + 1) % 4, attn ? "attn_in"       : "mlp_in"),      n_a);
            std::vector<std::vector<float>> by_mode[2];
            for (bool fused : { false, true }) {
            printf("  [%s]\n", mode_name(fused));
            auto res = run_graph(*model, cpu, { { { E, hc, T }, &X } },
                [&](const glm_graph_ctx & g, const std::vector<ggml_tensor *> & t) {
                    auto w = mhc_pre(fused, g, t[0], fn, base, scale);
                    return std::vector<ggml_tensor *>{ w.pre, w.post, w.C, w.u, glm_norm(g, w.u, nw) };
                });
            by_mode[fused] = res;
            // wrong references: a different layer's / the other half's weights
            const auto w_pre  = get(blk, key((il + 1) % 4, attn ? "attn_hc_pre"  : "ffn_hc_pre"),  n_p);
            const auto w_post = get(blk, key((il + 1) % 4, attn ? "attn_hc_post" : "ffn_hc_post"), n_p);
            const auto w_C    = get(blk, key((il + 1) % 4, attn ? "attn_hc_C"     : "ffn_hc_C"),    n_c);
            worst_w = std::max({ worst_w,
                expect_close("pre",  res[0], f_pre,  w_pre,  TOL_W),
                expect_close("post", res[1], f_post, w_post, TOL_W),
                expect_close("C",    res[2], f_C,    w_C,    TOL_W) });
            for (int64_t t = 0; t < T; ++t) for (int k = 0; k < hc; ++k) {
                double cs = 0, rs = 0;
                for (int m = 0; m < hc; ++m) { cs += res[2][((size_t) t * hc + m) * hc + k]; rs += res[2][((size_t) t * hc + k) * hc + m]; }
                worst_col = std::max(worst_col, std::fabs(cs - 1.0)); worst_row = std::max(worst_row, std::fabs(rs - 1.0));
            }
            // collapse: u from the fixture's own pre must equal our u (isolates pre from the collapse), then norm(u) == attn_in / mlp_in
            std::vector<float> u_ref(n_a, 0.f);
            for (int64_t t = 0; t < T; ++t) for (int64_t n = 0; n < hc; ++n) for (int64_t h = 0; h < E; ++h)
                u_ref[(size_t) t * E + h] += f_pre[(size_t) t * hc + n] * X[((size_t) t * hc + n) * E + h];
            const double scl = max_abs(u_ref);
            const double u_rel = max_abs_diff(res[3], u_ref) / scl;
            printf("  %-34s scale %.4g  rel diff %.3e (tol %.0e)\n", "collapse u", scl, u_rel, TOL_W);
            CHECK(u_rel < TOL_W);
            worst_blk = std::max(worst_blk, expect_close(attn ? "norm(u) == attn_in" : "norm(u) == mlp_in", res[4], f_in, w_in, TOL_BLOCK));
            }
            for (int k = 0; k < 5; ++k) {
                const double rel = max_abs_diff(by_mode[1][k], by_mode[0][k]) / max_abs(by_mode[0][k]);
                worst_fu = std::max(worst_fu, rel);
                CHECK(rel < 1e-5);
            }

            // expand with the block output and the FIXTURE post/C
            auto ex = run_graph(*model, cpu,
                { { { E, hc, T }, &X }, { { E, T }, &f_out }, { { hc, T }, &f_post }, { { hc, hc, T }, &f_C } },
                [&](const glm_graph_ctx & g, const std::vector<ggml_tensor *> & t) {
                    return std::vector<ggml_tensor *>{ build_glm_mhc_post(g, t[0], t[1], t[2], t[3]) };
                });
            {
                const auto packed = pack_mhc(f_pre, f_post, f_C, (int) T, (int) hc, (int) E);
                auto exf = run_graph(*model, cpu, { { { E, hc, T }, &X }, { { E, T }, &f_out }, { { (int64_t) packed.size() }, &packed } },
                    [&](const glm_graph_ctx & g, const std::vector<ggml_tensor *> & t) {
                        return std::vector<ggml_tensor *>{ ggml_mhc_post(g.ctx0, t[0], t[1], t[2]) };
                    });
                const double rel = max_abs_diff(exf[0], ex[0]) / max_abs(ex[0]);
                printf("  %-34s rel diff %.3e\n", "GGML_OP_MHC_POST vs unrolled", rel);
                worst_fu = std::max(worst_fu, rel);
                CHECK(rel < 1e-5);
            }
            if (attn) {
                x_mid = ex[0];
                // no fixture for the mid state; check against the double-precision expand of the same inputs
                const auto ref = to_f32(expand_reference(X, f_out, f_post, f_C, (int) T, (int) hc, (int) E));
                worst_blk = std::max(worst_blk, expect_close("expand (attn) vs double ref", ex[0], ref, X, TOL_BLOCK));
            } else {
                worst_blk = std::max(worst_blk, expect_close(("expand == layer" + std::to_string(il)).c_str(), ex[0], states[il], states[(il + 1) % 4], TOL_BLOCK));
            }
        }
    }
    printf("teacher-forced worst: weights %.3e, block/expand %.3e; fixture-layer C sums: |col-1| %.3e, |row-1| %.3e; fused vs unrolled %.3e\n",
           worst_w, worst_blk, worst_col, worst_row, worst_fu);
    // columns are the last op (exact up to eps); rows are NOT within 1e-4 on these random weights: HF itself leaves them at ~3e-2 after 20
    // iterations (C matches the fixture to 3e-6, so this is the reference behaviour, not a deviation)
    CHECK(worst_col < 1e-4 && worst_row < 0.1);

    // hc_head: mean of the layer-3 streams (HF head, before the final norm)
    {
        auto res = run_graph(*model, cpu, { { { E, hc, T }, &states[3] } },
            [&](const glm_graph_ctx & g, const std::vector<ggml_tensor *> & t) { return std::vector<ggml_tensor *>{ build_glm_hc_head(g, t[0]) }; });
        std::vector<float> ref(n_a);
        for (int64_t t = 0; t < T; ++t) for (int64_t h = 0; h < E; ++h) { double s = 0; for (int64_t n = 0; n < hc; ++n) s += states[3][((size_t) t * hc + n) * E + h]; ref[(size_t) t * E + h] = (float) (s / hc); }
        expect_close("hc_head(layer3 state)", res[0], ref, std::vector<float>(n_a, 0.f), 1e-6);
        // the fixture 'final' = output_norm(head): check that too, when the model has an output norm
        if (model->output_norm) {
            const auto fin = get(lay, "final", n_a);
            auto r2 = run_graph(*model, cpu, { { { E, hc, T }, &states[3] } },
                [&](const glm_graph_ctx & g, const std::vector<ggml_tensor *> & t) {
                    return std::vector<ggml_tensor *>{ glm_norm(g, build_glm_hc_head(g, t[0]), model->output_norm) };
                });
            expect_close("norm(hc_head) == final", r2[0], fin, ref, TOL_BLOCK);
        }
    }

    // ---- 4-layer end-to-end chain with the real block builders ---------------------------------------------------
    std::vector<float> chain_out[2];
    for (bool fused : { false, true }) {
    printf("4-layer chain [%s]: mhc_pre -> norm -> block -> mhc_post, twice per layer, from the embedding stream\n", mode_name(fused));
    std::vector<float> X = emb;
    double prev = 0;
    for (int il = 0; il < 4; ++il) {
        const auto & L = model->layers[il];
        auto res = run_graph(*model, cpu, { { { E, hc, T }, &X } },
            [&](const glm_graph_ctx & g, const std::vector<ggml_tensor *> & t) {
                auto wa = mhc_pre(fused, g, t[0], L.hc_attn_fn, L.hc_attn_base, L.hc_attn_scale);
                ggml_tensor * ua = glm_norm(g, wa.u, L.attn_norm);
                ggml_tensor * a  = il < 3 ? build_glm_kda_layer(g, il, ua) : build_glm_dsa_layer(g, il, ua);
                ggml_tensor * xm = build_glm_mhc_post(g, t[0], a, wa);
                auto wf = mhc_pre(fused, g, xm, L.hc_ffn_fn, L.hc_ffn_base, L.hc_ffn_scale);
                ggml_tensor * uf = glm_norm(g, wf.u, L.ffn_norm);
                ggml_tensor * f  = il < 3 ? build_glm_dense_mlp(g, il, uf) : build_glm_moe(g, il, uf);
                return std::vector<ggml_tensor *>{ build_glm_mhc_post(g, xm, f, wf) };
            });
        X = res[0];
        const double rel = expect_close(("chain layer" + std::to_string(il)).c_str(), X, states[il], states[(il + 1) % 4], TOL_CHAIN);
        printf("  error growth: layer %d rel %.3e (x%.2f vs previous layer)\n", il, rel, il ? rel / prev : 1.0);
        prev = rel;
    }
    chain_out[fused] = X;
    }
    {
        const double rel = max_abs_diff(chain_out[1], chain_out[0]) / max_abs(chain_out[0]);
        printf("4-layer chain fused vs unrolled: rel diff %.3e\n", rel);
        CHECK(rel < 1e-5);
    }

    llama_model_free(model);
    ggml_backend_free(cpu);
    printf("test-glm-dsa-mhc: PASS\n");
    return 0;
}
