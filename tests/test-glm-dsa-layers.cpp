// GLM-5.3 KDA / dense MLP / MoE block builders against the HF reference fixtures.
//
// Needs the 4-layer F32 GGUF (env GLM_DSA_TEST_GGUF, built by tests/glm-dsa/make_test_gguf.py from
// weights4.safetensors) and tests/glm-dsa/fixtures/blocks4.safetensors (per-layer block inputs/outputs captured
// from transformers' Glm5Next with the SAME random weights). Without the env var the test prints SKIP and exits 0.
//
// Tolerances are relative to max|reference| of the compared tensor and were set from the measured F32-vs-F32
// floor (numbers in the comments next to each TOL_*); every assertion also has a "wrong answer fails" twin.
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
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)

static const int64_t N_EMBD = 4096;
static const int64_t N_TOK  = 16;

// ---------------------------------------------------------------------------
// minimal safetensors reader (f32 / i64 / i32 only)
// ---------------------------------------------------------------------------
struct st_tensor {
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<char> data;
};

static std::map<std::string, st_tensor> read_safetensors(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    CHECK(f.good());
    uint64_t hlen = 0;
    f.read((char *) &hlen, 8);
    std::string hdr(hlen, '\0');
    f.read(hdr.data(), hlen);
    auto j = nlohmann::json::parse(hdr);
    std::map<std::string, st_tensor> out;
    for (auto it = j.begin(); it != j.end(); ++it) {
        if (it.key() == "__metadata__") continue;
        st_tensor t;
        t.dtype = it.value()["dtype"].get<std::string>();
        for (auto & d : it.value()["shape"]) t.shape.push_back(d.get<int64_t>());
        const uint64_t b = it.value()["data_offsets"][0].get<uint64_t>();
        const uint64_t e = it.value()["data_offsets"][1].get<uint64_t>();
        t.data.resize(e - b);
        f.seekg(8 + hlen + b);
        f.read(t.data.data(), e - b);
        out[it.key()] = std::move(t);
    }
    return out;
}

static std::vector<float> as_f32(const std::map<std::string, st_tensor> & m, const std::string & k, size_t n) {
    auto it = m.find(k);
    if (it == m.end()) { fprintf(stderr, "fixture key missing: %s\n", k.c_str()); exit(1); }
    CHECK(it->second.dtype == "F32");
    CHECK(it->second.data.size() == n * 4);
    std::vector<float> v(n);
    memcpy(v.data(), it->second.data.data(), n * 4);
    return v;
}

static std::vector<int64_t> as_i64(const std::map<std::string, st_tensor> & m, const std::string & k, size_t n) {
    auto it = m.find(k);
    CHECK(it != m.end());
    CHECK(it->second.dtype == "I64");
    CHECK(it->second.data.size() == n * 8);
    std::vector<int64_t> v(n);
    memcpy(v.data(), it->second.data.data(), n * 8);
    return v;
}

// ---------------------------------------------------------------------------
// graph runner
// ---------------------------------------------------------------------------
struct runner {
    ggml_backend_t cpu;
    int64_t n_tok = N_TOK;   // tokens per run (ragged-length DSA tests change it)
    explicit runner(int n_threads) {
        cpu = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(cpu, n_threads);
    }
    ~runner() { ggml_backend_free(cpu); }

    // build(ctx, gf, u) returns the named outputs; returns their host data
    using build_fn = std::function<std::vector<ggml_tensor *>(const glm_graph_ctx &, ggml_tensor * u)>;

    std::vector<std::vector<float>> run(const llama_model & model, const std::vector<float> & input, const build_fn & build,
                                        std::vector<std::vector<int32_t>> * i32_out = nullptr,
                                        const std::function<void()> & after_alloc = nullptr) {
        ggml_init_params ip = { 256u * 1024 * 1024, nullptr, true };
        ggml_context * ctx0 = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 32768, false);
        ggml_tensor * u = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, N_EMBD, n_tok);
        ggml_set_input(u);
        const glm_graph_ctx gctx{ model, ctx0, gf };
        auto outs = build(gctx, u);
        for (auto * o : outs) { ggml_set_output(o); ggml_build_forward_expand(gf, o); }
        ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        CHECK(ggml_gallocr_alloc_graph(galloc, gf));
        ggml_backend_tensor_set(u, input.data(), 0, input.size() * 4);
        if (after_alloc) after_alloc();
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        std::vector<std::vector<float>> res;
        for (auto * o : outs) {
            if (o->type == GGML_TYPE_I32) {
                std::vector<int32_t> v(ggml_nelements(o));
                ggml_backend_tensor_get(o, v.data(), 0, v.size() * 4);
                CHECK(i32_out);
                i32_out->push_back(std::move(v));
                res.emplace_back();
            } else {
                CHECK(o->type == GGML_TYPE_F32);
                std::vector<float> v(ggml_nelements(o));
                ggml_backend_tensor_get(o, v.data(), 0, v.size() * 4);
                res.push_back(std::move(v));
            }
        }
        ggml_gallocr_free(galloc);
        ggml_free(ctx0);
        return res;
    }
};


// One KDA call over n_tok tokens with explicit recurrent state in the kimi-linear layout. State goes in through
// conv_in/ssm_in (empty vectors = zeros) and comes out through the write-back targets (conv_states_all/ssm_states_all).
static std::vector<float> run_kda_stateful(const llama_model & model, ggml_backend_t cpu, int il, const float * x, int64_t n_tok,
                                           std::vector<float> & conv, std::vector<float> & ssm) {
    const auto & hp = model.hparams;
    ggml_init_params ip = { 256u * 1024 * 1024, nullptr, true };
    ggml_context * ctx0 = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 32768, false);
    ggml_tensor * u = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, N_EMBD, n_tok);
    ggml_set_input(u);
    ggml_tensor * conv_in = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hp.n_embd_r(), 1);
    ggml_tensor * ssm_in  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hp.n_embd_s(), 1);
    ggml_tensor * conv_all = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hp.n_embd_r(), 1);
    ggml_tensor * ssm_all  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hp.n_embd_s(), 1);
    ggml_set_input(conv_in); ggml_set_input(ssm_in); ggml_set_output(conv_all); ggml_set_output(ssm_all);
    glm_kda_state st;
    st.conv_state_in = conv_in; st.ssm_state_in = ssm_in;
    st.conv_states_all = conv_all; st.ssm_states_all = ssm_all;
    const glm_graph_ctx g{ model, ctx0, gf };
    ggml_tensor * out = build_glm_kda_layer(g, il, u, &st);
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
    CHECK(ggml_gallocr_alloc_graph(galloc, gf));
    ggml_backend_tensor_set(u, x, 0, n_tok * N_EMBD * 4);
    conv.resize(hp.n_embd_r(), 0.f); ssm.resize(hp.n_embd_s(), 0.f);
    ggml_backend_tensor_set(conv_in, conv.data(), 0, conv.size() * 4);
    ggml_backend_tensor_set(ssm_in, ssm.data(), 0, ssm.size() * 4);
    CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
    std::vector<float> res(n_tok * N_EMBD);
    ggml_backend_tensor_get(out, res.data(), 0, res.size() * 4);
    ggml_backend_tensor_get(conv_all, conv.data(), 0, conv.size() * 4);
    ggml_backend_tensor_get(ssm_all, ssm.data(), 0, ssm.size() * 4);
    ggml_gallocr_free(galloc);
    ggml_free(ctx0);
    return res;
}

static double max_abs(const std::vector<float> & a) {
    double m = 0; for (float x : a) m = std::max(m, (double) std::fabs(x)); return m;
}
static double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double m = 0; for (size_t i = 0; i < a.size(); ++i) m = std::max(m, (double) std::fabs(a[i] - b[i])); return m;
}

// relative error = max|a-b| / max|ref|, and a discriminating twin: the same metric against a wrong reference
static void expect_close(const char * what, const std::vector<float> & got, const std::vector<float> & ref,
                         const std::vector<float> & wrong_ref, double tol_rel) {
    const double scale = max_abs(ref);
    const double rel   = max_abs_diff(got, ref) / scale;
    const double wrong = max_abs_diff(got, wrong_ref) / scale;
    printf("  %-34s scale %.4g  rel diff %.3e (tol %.0e)   vs wrong ref %.3e\n", what, scale, rel, tol_rel, wrong);
    CHECK(scale > 1e-3);          // reference is not degenerate
    CHECK(rel < tol_rel);
    CHECK(wrong > 20 * tol_rel);  // the check can fail: a wrong reference is far outside the tolerance
}


// ---------------------------------------------------------------------------
// independent double-precision reference of the DSA layer (HF algorithm, straight loops, no ggml)
// ---------------------------------------------------------------------------
static std::vector<float> tensor_f32(const ggml_tensor * t) {
    CHECK(t && t->type == GGML_TYPE_F32);
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4);
    return v;
}

struct dsa_ref_result {
    std::vector<double> out;                      // [T, 4096]
    std::vector<std::vector<int>> allowed;        // per query: attended token ids (sorted)
    std::vector<std::vector<int>> pools;          // per query: selected valid pools, best first
};

// u [T,4096], qr [T,1536] and the HF q/k/v [T,64,256] come from the fixture; everything else from the model weights.
// n_topk = token budget (selected pools = n_topk / 4).
static dsa_ref_result dsa_reference(const llama_model & model, int il, const std::vector<float> & u, const std::vector<float> & qr,
                                    const std::vector<float> & q, const std::vector<float> & k, const std::vector<float> & v, int n_topk, int T) {
    const auto & L = model.layers[il];
    const int E = (int) N_EMBD, H = 32, D = 128, P = 4, NH = 64, HD = 256, QL = 1536;
    const auto Wq = tensor_f32(L.indexer_attn_q_b), Wk = tensor_f32(L.indexer_attn_k), Nw = tensor_f32(L.indexer_k_norm),
               Nb = tensor_f32(L.indexer_k_norm_b), Wp = tensor_f32(L.indexer_proj), Ape = tensor_f32(L.indexer_kpool_ape),
               Wg = tensor_f32(L.indexer_kpool_gate), Wo = tensor_f32(L.wo);
    // ggml weight [in, out] stores element (out o, in i) at o*in_dim + i
    std::vector<double> iq((size_t) T * H * D), kk((size_t) T * D), gg((size_t) T * D), wgt((size_t) T * H);
    for (int t = 0; t < T; ++t) {
        for (int o = 0; o < H * D; ++o) { double s = 0; for (int i = 0; i < QL; ++i) s += (double) Wq[(size_t) o * QL + i] * qr[(size_t) t * QL + i]; iq[(size_t) t * H * D + o] = s; }
        std::vector<double> kr(D);
        for (int d = 0; d < D; ++d) {
            double s = 0, g = 0;
            for (int i = 0; i < E; ++i) { s += (double) Wk[(size_t) d * E + i] * u[(size_t) t * E + i]; g += (double) Wg[(size_t) d * E + i] * u[(size_t) t * E + i]; }
            kr[d] = s; gg[(size_t) t * D + d] = g;
        }
        double mean = 0, var = 0; for (double x : kr) mean += x; mean /= D;
        for (double x : kr) { var += (x - mean) * (x - mean); }
        var /= D;   // LayerNorm: biased variance
        for (int d = 0; d < D; ++d) kk[(size_t) t * D + d] = (kr[d] - mean) / std::sqrt(var + 1e-6) * Nw[d] + Nb[d];
        for (int h = 0; h < H; ++h) { double s = 0; for (int i = 0; i < E; ++i) s += (double) Wp[(size_t) h * E + i] * u[(size_t) t * E + i]; wgt[(size_t) t * H + h] = s * std::pow((double) H, -0.5); }
    }
    const int NP = T / P;   // complete pools only (HF drops the incomplete last pool)
    std::vector<double> pk((size_t) NP * D);
    for (int p = 0; p < NP; ++p) for (int d = 0; d < D; ++d) {
        double lg[4], mx = -1e300, z = 0;
        for (int j = 0; j < P; ++j) { lg[j] = gg[(size_t) (P * p + j) * D + d] + Ape[(size_t) j * D + d]; mx = std::max(mx, lg[j]); }
        double acc = 0;
        for (int j = 0; j < P; ++j) { lg[j] = std::exp(lg[j] - mx); z += lg[j]; }
        for (int j = 0; j < P; ++j) acc += lg[j] / z * kk[(size_t) (P * p + j) * D + d];
        pk[(size_t) p * D + d] = acc;
    }
    dsa_ref_result r;
    r.out.assign((size_t) T * E, 0.0);
    r.allowed.resize(T); r.pools.resize(T);
    const int sel_k = std::min(n_topk / P, NP);
    for (int t = 0; t < T; ++t) {
        std::vector<std::pair<double, int>> cand;
        for (int p = 0; p < NP; ++p) {
            if (P * p + P - 1 > t) continue;                      // pool must be fully visible
            double sc = 0;
            for (int h = 0; h < H; ++h) {
                double s = 0; for (int d = 0; d < D; ++d) s += iq[((size_t) t * H + h) * D + d] * pk[(size_t) p * D + d];
                sc += wgt[(size_t) t * H + h] * std::max(0.0, s * std::pow((double) D, -0.5));
            }
            cand.push_back({ sc, p });
        }
        std::stable_sort(cand.begin(), cand.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
        std::set<int> allow;
        for (int i = 0; i < std::min<int>(sel_k, cand.size()); ++i) { r.pools[t].push_back(cand[i].second); for (int j = 0; j < P; ++j) allow.insert(P * cand[i].second + j); }
        const int tc = (t + 1) % P;
        for (int j = 0; j < tc; ++j) allow.insert(t + 1 - tc + j);   // incomplete tail
        r.allowed[t].assign(allow.begin(), allow.end());
        std::vector<double> ao((size_t) NH * HD, 0.0);
        for (int h = 0; h < NH; ++h) {
            std::vector<double> s(r.allowed[t].size());
            double mx = -1e300;
            for (size_t a = 0; a < s.size(); ++a) {
                double dot = 0; const int j = r.allowed[t][a];
                for (int d = 0; d < HD; ++d) dot += (double) q[((size_t) t * NH + h) * HD + d] * k[((size_t) j * NH + h) * HD + d];
                s[a] = dot / 16.0; mx = std::max(mx, s[a]);
            }
            double z = 0; for (double & x : s) { x = std::exp(x - mx); z += x; }
            for (size_t a = 0; a < s.size(); ++a) { const int j = r.allowed[t][a]; for (int d = 0; d < HD; ++d) ao[(size_t) h * HD + d] += s[a] / z * v[((size_t) j * NH + h) * HD + d]; }
        }
        for (int o = 0; o < E; ++o) { double s = 0; for (int i = 0; i < NH * HD; ++i) s += (double) Wo[(size_t) o * NH * HD + i] * ao[i]; r.out[(size_t) t * E + o] = s; }
    }
    return r;
}

int main() {
    const char * gguf_path = getenv("GLM_DSA_TEST_GGUF");
    if (!gguf_path || !*gguf_path) {
        printf("test-glm-dsa-layers: SKIP (GLM_DSA_TEST_GGUF not set; build it with tests/glm-dsa/make_test_gguf.py)\n");
        return 0;
    }
    const char * fix_dir = getenv("GLM_DSA_FIXTURES");
    const std::string blocks_path = std::string(fix_dir ? fix_dir : GLM_DSA_FIXTURE_DIR) + "/blocks4.safetensors";

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.load_mode     = LLAMA_LOAD_MODE_NONE;  // the negative check rewrites a bias tensor in place
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(gguf_path, mp);
    CHECK(model != nullptr);
    printf("loaded %s\n", gguf_path);

    const auto fx = read_safetensors(blocks_path);
    const int nt = std::max(1, (int) std::min(8u, std::thread::hardware_concurrency()));
    runner rn(nt);

    auto key = [](int il, const char * k) { return std::to_string(il) + "." + k; };
    const size_t n_act = (size_t) N_TOK * N_EMBD;

    // ---- KDA layers 0-2 -------------------------------------------------------------------------------------
    // Measured floors (relative to max|ref|), 4-layer seed-0 fixture, S=16:
    //   - HF torch F32 state vs a float64 recurrence on the same inputs: 2.2e-7 (the reference itself is clean)
    //   - ggml F32 vs HF F32: attn_out 7.5e-7 .. 8.6e-7 (layers 0-2), state_final 4.4e-7, qkv_conv / g / beta 3e-7
    //   - ggml rerun, 1 thread vs N threads: 0 (printed below)
    // History: with ggml_l2_norm (x / max(||x||, eps)) instead of fla's x * rsqrt(||x||^2 + eps) attn_out was 1.3e-5 and
    // state 8.4e-6 (||k||^2 is only ~0.08 here); a float64 recurrence with eps = 0 reproduces 8.2e-6. TOL_KDA = 5e-6 is
    // ~6x the worst measured layer and rejects that regression. The wrong-reference twin is 1.2 (> 2e5 x tolerance).
    const double TOL_KDA = 5e-6;
    for (int il = 0; il < 3; ++il) {
        printf("KDA layer %d\n", il);
        const auto in  = as_f32(fx, key(il, "attn_in"), n_act);
        const auto ref = as_f32(fx, key(il, "attn_out"), n_act);
        const auto wrong = as_f32(fx, key((il + 1) % 3, "attn_out"), n_act);
        glm_kda_debug dbg;
        auto res = rn.run(*model, in, [&](const glm_graph_ctx & g, ggml_tensor * u) {
            glm_kda_state st;
            st.dbg = &dbg;
            ggml_tensor * out = build_glm_kda_layer(g, il, u, &st);
            std::vector<ggml_tensor *> o = { out, dbg.qkv_conv, dbg.g, dbg.beta, st.ssm_state_out };
            return o;
        });
        expect_close("attn_out", res[0], ref, wrong, TOL_KDA);
        if (il == 0) {
            runner rn1(1);
            auto res1 = rn1.run(*model, in, [&](const glm_graph_ctx & g, ggml_tensor * u) {
                return std::vector<ggml_tensor *>{ build_glm_kda_layer(g, il, u) };
            });
            const double rerun = max_abs_diff(res1[0], res[0]) / max_abs(ref);
            printf("  rerun floor (1 thread vs %d threads, no state/debug args): %.3e\n", nt, rerun);
            CHECK(rerun < 1e-6);
            // intermediates (layer 0 only in the fixture): localises a failure to conv / gate / beta / recurrence
            const auto qkv = as_f32(fx, "0.kda_qkv_conv", (size_t) N_TOK * 24576);
            const auto g   = as_f32(fx, "0.kda_g", (size_t) N_TOK * 64 * 128);
            const auto b   = as_f32(fx, "0.kda_beta", (size_t) N_TOK * 64);
            const auto sf  = as_f32(fx, "0.kda_state_final", (size_t) 64 * 128 * 128);
            expect_close("kda_qkv_conv", res[1], qkv, std::vector<float>(qkv.size(), 0.f), 3e-6);
            expect_close("kda_g", res[2], g, std::vector<float>(g.size(), 0.f), 3e-6);
            expect_close("kda_beta", res[3], b, std::vector<float>(b.size(), 0.5f), 3e-6);
            expect_close("kda_state_final", res[4], sf, std::vector<float>(sf.size(), 0.f), 5e-6);
        }
    }

    // ---- KDA state continuation: prefill 10 tokens, then the remaining 6 as one chunk, and as 6 single-token decodes.
    // Exercises the conv/ssm state in + write-back conventions (shared with kimi-linear) and the autoregressive path.
    {
        printf("KDA state continuation (layer 0)\n");
        const auto in  = as_f32(fx, "0.attn_in", n_act);
        const auto ref = as_f32(fx, "0.attn_out", n_act);
        const int64_t n_a = 10, n_b = N_TOK - n_a;
        std::vector<float> conv, ssm;
        auto first = run_kda_stateful(*model, rn.cpu, 0, in.data(), n_a, conv, ssm);
        auto conv_a = conv; auto ssm_a = ssm;
        CHECK(max_abs(conv_a) > 0 && max_abs(ssm_a) > 0);   // state was actually written back

        auto rest = run_kda_stateful(*model, rn.cpu, 0, in.data() + n_a * N_EMBD, n_b, conv, ssm);
        std::vector<float> chunked(first); chunked.insert(chunked.end(), rest.begin(), rest.end());
        const auto wrong = as_f32(fx, "1.attn_out", n_act);
        expect_close("prefill 10 + chunk 6", chunked, ref, wrong, TOL_KDA);
        const auto sf = as_f32(fx, "0.kda_state_final", (size_t) 64 * 128 * 128);
        expect_close("state after 10 + 6", ssm, sf, std::vector<float>(sf.size(), 0.f), 5e-6);

        conv = conv_a; ssm = ssm_a;
        std::vector<float> decoded(first);
        for (int64_t t = n_a; t < N_TOK; ++t) {
            auto o = run_kda_stateful(*model, rn.cpu, 0, in.data() + t * N_EMBD, 1, conv, ssm);
            decoded.insert(decoded.end(), o.begin(), o.end());
        }
        expect_close("prefill 10 + 6 x decode", decoded, ref, wrong, TOL_KDA);
        expect_close("state after 10 + 6 decodes", ssm, sf, std::vector<float>(sf.size(), 0.f), 5e-6);
    }

    // ---- dense MLP layers 0-2 -------------------------------------------------------------------------------
    // dense MLP / MoE: measured 4e-7 .. 8.4e-7 (plain F32 matmuls), tolerance 1e-5
    const double TOL_MLP = 1e-5;
    for (int il = 0; il < 3; ++il) {
        printf("dense MLP layer %d\n", il);
        const auto in  = as_f32(fx, key(il, "mlp_in"), n_act);
        const auto ref = as_f32(fx, key(il, "mlp_out"), n_act);
        const auto wrong = as_f32(fx, key((il + 1) % 3, "mlp_out"), n_act);
        auto res = rn.run(*model, in, [&](const glm_graph_ctx & g, ggml_tensor * u) {
            return std::vector<ggml_tensor *>{ build_glm_dense_mlp(g, il, u) };
        });
        expect_close("mlp_out", res[0], ref, wrong, TOL_MLP);
    }

    // ---- MoE layer 3 ----------------------------------------------------------------------------------------
    {
        printf("MoE layer 3\n");
        const int il = 3;
        const int64_t n_expert = 16, n_used = 8;
        const auto in     = as_f32(fx, "3.mlp_in", n_act);
        const auto ref    = as_f32(fx, "3.mlp_out", n_act);
        const auto sh_ref = as_f32(fx, "3.shared_out", n_act);
        const auto logits_ref = as_f32(fx, "3.moe_router_logits", (size_t) N_TOK * n_expert);
        const auto idx_ref    = as_i64(fx, "3.moe_topk_idx", (size_t) N_TOK * n_used);
        const auto w_ref      = as_f32(fx, "3.moe_topk_w", (size_t) N_TOK * n_used);

        auto run_moe = [&](std::vector<float> & mlp, std::vector<float> & sh, std::vector<float> & logits,
                           std::vector<int32_t> & idx, std::vector<float> & w) {
            glm_moe_debug dbg;
            std::vector<std::vector<int32_t>> ints;
            auto res = rn.run(*model, in, [&](const glm_graph_ctx & g, ggml_tensor * u) {
                ggml_tensor * out = build_glm_moe(g, il, u, &dbg);
                return std::vector<ggml_tensor *>{ out, dbg.shared_out, dbg.router_logits, dbg.topk_idx, dbg.topk_w };
            }, &ints);
            mlp = res[0]; sh = res[1]; logits = res[2]; w = res[4];
            idx = ints[0];
            CHECK(idx.size() == (size_t) N_TOK * n_used && w.size() == (size_t) N_TOK * n_used);
        };

        std::vector<float> mlp, sh, logits, w;
        std::vector<int32_t> idx;
        run_moe(mlp, sh, logits, idx, w);

        expect_close("router_logits", logits, logits_ref, std::vector<float>(logits.size(), 0.f), 1e-5);
        expect_close("shared_out", sh, sh_ref, as_f32(fx, "3.mlp_out", n_act), 1e-5);
        expect_close("mlp_out (routed+shared)", mlp, ref, sh_ref, 1e-5);

        // top-k: equal as sets per token; weights equal per expert id (HF order is sorted=False, ours is sorted by score)
        int set_mismatch = 0;
        double wmax = 0;
        for (int64_t t = 0; t < N_TOK; ++t) {
            std::map<int64_t, float> hf, ours;
            for (int64_t k = 0; k < n_used; ++k) {
                hf[idx_ref[t * n_used + k]]   = w_ref[t * n_used + k];
                ours[idx[t * n_used + k]]     = w[t * n_used + k];
            }
            std::set<int64_t> a, b;
            for (auto & kv : hf) a.insert(kv.first);
            for (auto & kv : ours) b.insert(kv.first);
            if (a != b || ours.size() != (size_t) n_used) { ++set_mismatch; continue; }
            for (auto & kv : hf) wmax = std::max(wmax, (double) std::fabs(kv.second - ours[kv.first]));
        }
        printf("  top-k set mismatches %d / %lld, max |w - w_ref| %.3e\n", set_mismatch, (long long) N_TOK, wmax);
        CHECK(set_mismatch == 0);
        CHECK(wmax < 1e-5);

        // weights follow s[idx]/sum(s[idx]) * 2.5 with s = sigmoid(logits) (bias NOT in the weights)
        for (int64_t t = 0; t < N_TOK; ++t) {
            double sum = 0, wsum = 0;
            for (int64_t k = 0; k < n_used; ++k) { sum += 1.0 / (1.0 + std::exp(-(double) logits_ref[t * n_expert + idx_ref[t * n_used + k]])); wsum += w[t * n_used + k]; }
            CHECK(std::fabs(wsum - 2.5) < 1e-4);
        }

        // negative: a bias large on experts 0..7 must (a) change the selection in at least one token and
        // (b) leave the weights as s[idx]/sum*2.5, i.e. the bias is used for selection ONLY.
        ggml_tensor * bias = model->layers[il].ffn_exp_probs_b;
        CHECK(bias != nullptr);
        std::vector<float> bias_orig(n_expert);
        ggml_backend_tensor_get(bias, bias_orig.data(), 0, n_expert * 4);
        double bias_scale = 0; for (float b : bias_orig) bias_scale = std::max(bias_scale, (double) std::fabs(b));
        printf("  checkpoint e_score_correction_bias max|b| = %.3g (%s)\n", bias_scale,
               bias_scale == 0 ? "all zero: random-init HF model, so the checkpoint bias alone cannot discriminate" : "non-zero");
        std::vector<float> bias_new(n_expert, 0.f);
        for (int e = 0; e < 8; ++e) bias_new[e] = 10.0f;
        ggml_backend_tensor_set(bias, bias_new.data(), 0, n_expert * 4);
        std::vector<float> mlp2, sh2, logits2, w2;
        std::vector<int32_t> idx2;
        run_moe(mlp2, sh2, logits2, idx2, w2);
        ggml_backend_tensor_set(bias, bias_orig.data(), 0, n_expert * 4);

        int changed = 0, all_low = 0;
        for (int64_t t = 0; t < N_TOK; ++t) {
            std::set<int64_t> a, b;
            bool low = true;
            for (int64_t k = 0; k < n_used; ++k) { a.insert(idx_ref[t * n_used + k]); b.insert(idx2[t * n_used + k]); low &= idx2[t * n_used + k] < 8; }
            changed += a != b;
            all_low += low;
            double wsum = 0, ssum = 0;
            for (int64_t k = 0; k < n_used; ++k) {
                wsum += w2[t * n_used + k];
                ssum += 1.0 / (1.0 + std::exp(-(double) logits2[t * n_expert + idx2[t * n_used + k]]));
            }
            CHECK(std::fabs(wsum - 2.5) < 1e-4);
            for (int64_t k = 0; k < n_used; ++k) {
                const double s = 1.0 / (1.0 + std::exp(-(double) logits2[t * n_expert + idx2[t * n_used + k]]));
                CHECK(std::fabs(w2[t * n_used + k] - 2.5 * s / ssum) < 1e-4);
            }
        }
        printf("  bias +10 on experts 0..7: selection changed in %d / %lld tokens, all-low selection in %d\n", changed, (long long) N_TOK, all_low);
        CHECK(changed > 0);
        CHECK(all_low == N_TOK);
        CHECK(max_abs_diff(mlp2, ref) > 1e-2 * max_abs(ref));  // and the output moves with the selection
    }

    // ---- DSA layer 3 (indexer + sparse NoPE MLA) -------------------------------------------------------------
    {
        printf("DSA layer 3\n");
        const int il = 3;
        const int64_t W = 2048 + 3;
        const auto in   = as_f32(fx, "3.attn_in", n_act);
        const auto ref  = as_f32(fx, "3.attn_out", n_act);
        const auto qr_r = as_f32(fx, "3.qr", (size_t) N_TOK * 1536);
        const auto ckv_r = as_f32(fx, "3.ckv", (size_t) N_TOK * 512);
        const auto q_r  = as_f32(fx, "3.q", (size_t) N_TOK * 64 * 256);
        const auto k_r  = as_f32(fx, "3.k", (size_t) N_TOK * 64 * 256);
        const auto v_r  = as_f32(fx, "3.v", (size_t) N_TOK * 64 * 256);
        auto it = fx.find("3.idx_topk");
        CHECK(it != fx.end() && it->second.dtype == "I32" && it->second.data.size() == (size_t) N_TOK * W * 4);
        std::vector<int32_t> idx_ref(N_TOK * W);
        memcpy(idx_ref.data(), it->second.data.data(), idx_ref.size() * 4);

        glm_dsa_debug dbg;
        std::vector<std::vector<int32_t>> ints;
        auto res = rn.run(*model, in, [&](const glm_graph_ctx & g, ggml_tensor * u) {
            ggml_tensor * out = build_glm_dsa_layer(g, il, u, &dbg);
            return std::vector<ggml_tensor *>{ out, dbg.qr, dbg.ckv, dbg.q, dbg.k, dbg.v, dbg.topk };
        }, &ints);
        CHECK(ints.size() == 1 && ints[0].size() == (size_t) N_TOK * W);

        // (a) intermediates. Measured floors (ggml F32 vs HF F32, relative to max|ref|, S=16): qr 4.9e-7, ckv 4.2e-7,
        // q/k/v 5.2e-7 / 5.5e-7 / 6.7e-7, attn_out 8.0e-7; the double-precision reference vs HF attn_out: 3.7e-7.
        // Tolerances are ~6x the worst measured value; every wrong-reference twin is ~1 (> 1e5 x tolerance).
        const double TOL_QR = 5e-6, TOL_CKV = 5e-6, TOL_QKV = 5e-6, TOL_DSA = 5e-6;
        const auto zero = [](size_t n) { return std::vector<float>(n, 0.f); };
        expect_close("qr", res[1], qr_r, zero(qr_r.size()), TOL_QR);
        expect_close("ckv", res[2], ckv_r, zero(ckv_r.size()), TOL_CKV);
        expect_close("q", res[3], q_r, zero(q_r.size()), TOL_QKV);
        expect_close("k", res[4], k_r, zero(k_r.size()), TOL_QKV);
        expect_close("v", res[5], v_r, zero(v_r.size()), TOL_QKV);

        // (b) indexer indices. Full-row comparison: the layout (best pool first, expanded 4 tokens each, tail, -1 padding)
        // is deterministic given the scores, and ties are improbable with random weights, so a row must match slot by slot.
        // The multiset comparison (non -1 entries) is also reported so an ordering-only difference is distinguishable.
        int row_mismatch = 0, set_mismatch = 0, valid_total = 0;
        for (int64_t t = 0; t < N_TOK; ++t) {
            const int32_t * a = &ints[0][t * W]; const int32_t * b = &idx_ref[t * W];
            row_mismatch += memcmp(a, b, W * 4) != 0;
            std::multiset<int32_t> sa, sb;
            for (int64_t i = 0; i < W; ++i) { if (a[i] >= 0) sa.insert(a[i]); if (b[i] >= 0) sb.insert(b[i]); }
            set_mismatch += sa != sb;
            valid_total += (int) sb.size();
        }
        printf("  idx_topk: rows differing %d / %lld (slot-exact), as multisets %d / %lld, valid entries in fixture %d\n",
               row_mismatch, (long long) N_TOK, set_mismatch, (long long) N_TOK, valid_total);
        CHECK(valid_total > 40);   // not degenerate: pools and tails both present
        CHECK(set_mismatch == 0);
        CHECK(row_mismatch == 0);
        // the tail is always included: for every query t the tokens 4*floor((t+1)/4) .. t are in the row
        for (int64_t t = 0; t < N_TOK; ++t) {
            const int tc = (int) ((t + 1) % 4);
            for (int j = 0; j < tc; ++j) {
                bool found = false;
                for (int64_t i = 0; i < W; ++i) found |= ints[0][t * W + i] == (int32_t) (t + 1 - tc + j);
                CHECK(found);
            }
        }

        // (c) full layer output
        expect_close("attn_out", res[0], ref, as_f32(fx, "0.attn_out", n_act), TOL_DSA);

        // (d) the mask path that DROPS tokens. HF has no fixture for a reduced budget, so the check is against the
        // independent double reference (dsa_reference), which is first validated against the HF attn_out at full budget.
        const auto r_full = dsa_reference(*model, il, in, qr_r, q_r, k_r, v_r, 2048, (int) N_TOK);
        std::vector<float> r_full_f(r_full.out.begin(), r_full.out.end());
        expect_close("reference(2048) vs HF attn_out", r_full_f, ref, as_f32(fx, "0.attn_out", n_act), TOL_DSA);

        const int NTOPK_SMALL = 8;   // 2 pools: query 15 sees 4 complete pools and must drop 2 of them
        glm_dsa_debug dbg2;
        std::vector<std::vector<int32_t>> ints2;
        auto res2 = rn.run(*model, in, [&](const glm_graph_ctx & g, ggml_tensor * u) {
            ggml_tensor * out = build_glm_dsa_layer(g, il, u, &dbg2, NTOPK_SMALL);
            return std::vector<ggml_tensor *>{ out, dbg2.topk };
        }, &ints2);
        const int64_t W2 = NTOPK_SMALL + 3;
        CHECK(ints2[0].size() == (size_t) N_TOK * W2);
        const auto r_small = dsa_reference(*model, il, in, qr_r, q_r, k_r, v_r, NTOPK_SMALL, (int) N_TOK);
        std::vector<float> r_small_f(r_small.out.begin(), r_small.out.end());
        // (d1) selection equals the reference selection, and tokens are actually dropped
        int dropped_queries = 0, sel_mismatch = 0;
        for (int64_t t = 0; t < N_TOK; ++t) {
            std::set<int> got;
            for (int64_t i = 0; i < W2; ++i) if (ints2[0][t * W2 + i] >= 0) got.insert(ints2[0][t * W2 + i]);
            std::set<int> want(r_small.allowed[t].begin(), r_small.allowed[t].end());
            sel_mismatch += got != want;
            dropped_queries += (int) got.size() < (int) t + 1;
        }
        printf("  budget %d: selection mismatches vs reference %d, queries with dropped tokens %d / %lld\n", NTOPK_SMALL, sel_mismatch, dropped_queries, (long long) N_TOK);
        CHECK(sel_mismatch == 0);
        CHECK(dropped_queries >= 4);
        // (d2) output equals the reference with the drop, and differs from the all-visible HF output
        expect_close("attn_out (budget 8) vs reference", res2[0], r_small_f, ref, TOL_DSA);
        const double all_visible_gap = max_abs_diff(res2[0], ref) / max_abs(ref);
        printf("  budget-8 output vs all-visible HF attn_out: rel diff %.3e (must exceed 20 x TOL_DSA = %.0e: the mask matters)\n", all_visible_gap, 20 * TOL_DSA);
        CHECK(all_visible_gap > 20 * TOL_DSA);
        // (d3) the public indexer entry point with the fixture qr as input equals the layer's internal selection
        ggml_tensor * qr_in = nullptr;
        std::vector<std::vector<int32_t>> ints3;
        rn.run(*model, in, [&](const glm_graph_ctx & g, ggml_tensor * u) {
            qr_in = ggml_new_tensor_2d(g.ctx0, GGML_TYPE_F32, 1536, N_TOK);
            ggml_set_input(qr_in);
            return std::vector<ggml_tensor *>{ build_glm_indexer(g, il, u, qr_in) };
        }, &ints3, [&]() { ggml_backend_tensor_set(qr_in, qr_r.data(), 0, qr_r.size() * 4); });
        int pub_mismatch = 0;
        for (int64_t t = 0; t < N_TOK; ++t) pub_mismatch += memcmp(&ints3[0][t * W], &idx_ref[t * W], W * 4) != 0;
        printf("  build_glm_indexer(u, fixture qr): rows differing from fixture %d / %lld\n", pub_mismatch, (long long) N_TOK);
        CHECK(pub_mismatch == 0);
    }

    // ---- DSA layer 3 on ragged prompt lengths and a reduced token budget, vs HF fixtures --------------------------
    // dsa_t{1,13,17}.safetensors: HF runs of token ids 1..T (T % 4 != 0 except none). A T = 13 run is NOT a prefix of the T = 16 run:
    // HF drops the incomplete last pool, so the pool section is floor(T/4) pools wide and the tail starts at slot 4*floor(T/4)
    // (checked when the fixtures were generated: T=13 rows differ from T=16 prefix rows; T=17 rows equal them because it also has 4 pools).
    // dsa_t16_k8.safetensors: HF with index_topk = 8 (2 pools of 4 selected), T = 16: queries >= 7 can see more than 2 complete
    // pools and so really drop tokens. Weights are the same seed-0 model, only index_topk differs.
    {
        const std::string dir = fix_dir ? fix_dir : GLM_DSA_FIXTURE_DIR;
        struct cfgcase { const char * file; int T; int topk; };
        const cfgcase cases[] = { { "dsa_t1", 1, 0 }, { "dsa_t13", 13, 0 }, { "dsa_t17", 17, 0 }, { "dsa_t16_k8", 16, 8 } };
        // measured floors (relative to max|ref|): see the printed lines; TOL_RAGGED ~6x the worst
        const double TOL_RAGGED = 5e-6;
        for (const auto & c : cases) {
            printf("DSA layer 3, HF fixture %s (T=%d, index_topk=%d)\n", c.file, c.T, c.topk ? c.topk : 2048);
            const auto f = read_safetensors(dir + "/" + c.file + ".safetensors");
            const int64_t T = c.T;
            const int64_t W = (c.topk ? c.topk : 2048) + 3;
            const auto in  = as_f32(f, "3.attn_in", (size_t) T * N_EMBD);
            const auto ref = as_f32(f, "3.attn_out", (size_t) T * N_EMBD);
            const auto qr_r = as_f32(f, "3.qr", (size_t) T * 1536);
            const auto q_r = as_f32(f, "3.q", (size_t) T * 64 * 256);
            const auto k_r = as_f32(f, "3.k", (size_t) T * 64 * 256);
            const auto v_r = as_f32(f, "3.v", (size_t) T * 64 * 256);
            auto it = f.find("3.idx_topk");
            CHECK(it != f.end() && it->second.dtype == "I32" && it->second.data.size() == (size_t) T * W * 4);
            std::vector<int32_t> idx_ref(T * W);
            memcpy(idx_ref.data(), it->second.data.data(), idx_ref.size() * 4);

            runner rt(nt);
            rt.n_tok = T;
            glm_dsa_debug dbg;
            std::vector<std::vector<int32_t>> ints;
            auto res = rt.run(*model, in, [&](const glm_graph_ctx & g, ggml_tensor * u) {
                ggml_tensor * out = build_glm_dsa_layer(g, 3, u, &dbg, c.topk);
                return std::vector<ggml_tensor *>{ out, dbg.qr, dbg.q, dbg.topk };
            }, &ints);
            CHECK(ints[0].size() == (size_t) T * W);
            int row_mismatch = 0, dropped = 0;
            for (int64_t t = 0; t < T; ++t) {
                row_mismatch += memcmp(&ints[0][t * W], &idx_ref[t * W], W * 4) != 0;
                int nvalid = 0; for (int64_t i = 0; i < W; ++i) nvalid += idx_ref[t * W + i] >= 0;
                dropped += nvalid < t + 1;
            }
            printf("  idx_topk slot-exact rows differing %d / %lld; queries that drop tokens (fixture) %d\n", row_mismatch, (long long) T, dropped);
            CHECK(row_mismatch == 0);
            if (c.topk) CHECK(dropped >= 4);
            const std::vector<float> zero(ref.size(), 0.f);
            expect_close("qr", res[1], qr_r, std::vector<float>(qr_r.size(), 0.f), TOL_RAGGED);
            expect_close("q", res[2], q_r, std::vector<float>(q_r.size(), 0.f), TOL_RAGGED);
            expect_close("attn_out", res[0], ref, zero, TOL_RAGGED);
            // the global max|ref| sits in row 0 (it attends to itself only, identical for every length), so also check
            // every row against its own scale: the rows that attend to many tokens are the ones the mask changes
            double worst_row = 0;
            for (int64_t t = 0; t < T; ++t) {
                double m = 0, d = 0;
                for (int64_t i = 0; i < N_EMBD; ++i) { m = std::max(m, (double) std::fabs(ref[t * N_EMBD + i])); d = std::max(d, (double) std::fabs(ref[t * N_EMBD + i] - res[0][t * N_EMBD + i])); }
                worst_row = std::max(worst_row, d / m);
            }
            printf("  attn_out worst per-row rel diff %.3e (tol %.0e)\n", worst_row, 10 * TOL_RAGGED);
            CHECK(worst_row < 10 * TOL_RAGGED);
            // the double reference agrees with HF on these lengths too (selection set and output)
            if (T >= 4) {
                const auto r = dsa_reference(*model, 3, in, qr_r, q_r, k_r, v_r, c.topk ? c.topk : 2048, (int) T);
                std::vector<float> rf(r.out.begin(), r.out.end());
                expect_close("double reference vs HF attn_out", rf, ref, zero, TOL_RAGGED);
            }
            if (c.topk) {   // masking really changes the answer: the all-visible T=16 HF output differs
                const auto full = as_f32(fx, "3.attn_out", n_act);
                const double gap = max_abs_diff(ref, full) / max_abs(full);
                printf("  budget-8 HF output vs all-visible HF output: rel diff %.3e\n", gap);
                CHECK(gap > 20 * TOL_RAGGED);
            }
        }
    }

    // ---- v1 prefill cap: a clear exception, not an allocator abort ------------------------------------------------
    {
        printf("DSA prefill cap (%lld tokens)\n", (long long) GLM_DSA_MAX_PREFILL_TOKENS);
        auto build_n = [&](int64_t n) {
            ggml_init_params ip = { 256u * 1024 * 1024, nullptr, true };
            ggml_context * ctx0 = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 32768, false);
            ggml_tensor * u = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, N_EMBD, n);
            const glm_graph_ctx g{ *model, ctx0, gf };
            std::string msg;
            try { build_glm_dsa_layer(g, 3, u); } catch (const std::runtime_error & e) { msg = e.what(); }
            ggml_free(ctx0);
            return msg;
        };
        const std::string over = build_n(GLM_DSA_MAX_PREFILL_TOKENS + 1);
        printf("  at limit + 1: \"%s\"\n", over.c_str());
        CHECK(over.find("4096") != std::string::npos && over.find("limit") != std::string::npos);
        CHECK(build_n(GLM_DSA_MAX_PREFILL_TOKENS).empty());   // the limit itself builds (graph only, nothing allocated)
    }

    llama_model_free(model);
    llama_backend_free();
    printf("test-glm-dsa-layers: OK\n");
    return 0;
}
