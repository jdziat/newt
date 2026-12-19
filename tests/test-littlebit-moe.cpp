// LittleBit MoE model test: granitemoe loader + graph wiring for expert stacks (docs/littlebit/format.md, "Expert stacks").
//
// A tiny granitemoe model is written twice from the SAME random per-expert LittleBit factors:
//   lb.gguf    attention linears as `blk.N.<linear>.weight.lb.*` and the three expert stacks as
//              `blk.N.ffn_{gate,up,down}_exps.weight.lb.*` with a trailing expert dimension (+ `.lb_res.*` on some)
//   dense.gguf the dense F32 reconstruction of every expert, built here in double from the raw bits (independent of the
//              op, the packer and the converter). The router, norms and embeddings are identical.
// Loading both and decoding the same tokens must give the same logits: that proves the loader maps every expert slice
// and the graph builder runs the expert op in place of mul_mat_id. The mup multipliers (embedding, residual, logit,
// attention scale) are set to non-trivial values so the Granite graph is exercised end to end.
//
// Controls (the comparison must be able to fail): a dense model with one rank of ONE expert's U sign-flipped differs by far
// more than the tolerance, for most experts (so the routing really spreads over the experts); a different seed differs;
// LittleBit factors with two experts' slices swapped differ.
//
// Env: LB_TEST_NGL (default 0) offloads all layers to a GPU backend when the build has one (wider tolerance).
#include "llama.h"
#include "llama-arch.h"
#include "llama-model.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)

namespace {

constexpr int N_EMBD = 64, N_HEAD = 4, N_HEAD_KV = 2, HEAD_DIM = 16, N_FF = 32, N_LAYER = 2, N_VOCAB = 50;
constexpr int N_EXPERT = 6, N_USED = 2;

struct path_f { // one factor path of one linear, or of an expert stack (E slices), host copies
    int64_t d_out = 0, d_in = 0, r = 0, n_exp = 1;
    std::vector<uint8_t> u, v;    // packed sign bytes, [E][d_out][rb] / [E][d_in][rb]
    std::vector<ggml_fp16_t> h, g, l; // [E][d_out], [E][d_in], [E][r]
};

struct linear_f {
    std::string name;   // blk.N.attn_q.weight / blk.N.ffn_up_exps.weight
    bool stack = false;
    path_f pri, res;
    bool has_res = false;
};

float f16r(float x) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)); }

path_f make_path(std::mt19937 & rng, int64_t d_out, int64_t d_in, int64_t r, int64_t n_exp) {
    path_f p;
    p.d_out = d_out; p.d_in = d_in; p.r = r; p.n_exp = n_exp;
    const int64_t rb = (r + 7) / 8;
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> sc(0.5f, 1.5f);
    p.u.resize(n_exp * rb * d_out); p.v.resize(n_exp * rb * d_in);
    for (auto & b : p.u) b = (uint8_t) byte(rng);
    for (auto & b : p.v) b = (uint8_t) byte(rng);
    if (r % 8 && r % 16 < 8) { // padding bits past r must not matter: random for half of the shapes
        const uint8_t keep = (uint8_t) ((1u << (r % 8)) - 1u);
        for (int64_t i = 0; i < n_exp * d_out; i++) p.u[i * rb + rb - 1] &= keep;
        for (int64_t i = 0; i < n_exp * d_in;  i++) p.v[i * rb + rb - 1] &= keep;
    }
    const float lscale = 0.1f / std::sqrt((float) r);
    for (int64_t i = 0; i < n_exp * d_out; i++) p.h.push_back(ggml_fp32_to_fp16(sc(rng)));
    for (int64_t i = 0; i < n_exp * d_in;  i++) p.g.push_back(ggml_fp32_to_fp16(sc(rng)));
    for (int64_t j = 0; j < n_exp * r;     j++) p.l.push_back(ggml_fp32_to_fp16(sc(rng) * lscale));
    return p;
}

// dense W [E][d_out][d_in] in double, from the raw bits
void add_dense(const path_f & p, std::vector<double> & w) {
    const int64_t rb = (p.r + 7) / 8;
    for (int64_t e = 0; e < p.n_exp; e++) {
        auto sgn = [&](const std::vector<uint8_t> & b, int64_t rows, int64_t row, int64_t j) {
            return ((b[((size_t) e * rows + row) * rb + j / 8] >> (j % 8)) & 1) ? 1.0 : -1.0;
        };
        for (int64_t k = 0; k < p.d_out; k++) {
            for (int64_t i = 0; i < p.d_in; i++) {
                double acc = 0;
                for (int64_t j = 0; j < p.r; j++) {
                    acc += sgn(p.u, p.d_out, k, j) * (double) ggml_fp16_to_fp32(p.l[e * p.r + j]) * sgn(p.v, p.d_in, i, j);
                }
                w[((size_t) e * p.d_out + k) * p.d_in + i] += acc * ggml_fp16_to_fp32(p.h[e * p.d_out + k]) * ggml_fp16_to_fp32(p.g[e * p.d_in + i]);
            }
        }
    }
}

struct model_spec {
    std::vector<linear_f> lin;
    std::vector<std::pair<std::string, std::vector<float>>> other; // F32 tensors
};

std::vector<int64_t> other_ne(const std::string & name) {
    if (name == "token_embd.weight") return { N_EMBD, N_VOCAB };
    if (name.find("ffn_gate_inp") != std::string::npos) return { N_EMBD, N_EXPERT };
    return { N_EMBD };
}

model_spec make_spec(uint32_t seed) {
    std::mt19937 rng(seed);
    model_spec m;
    struct lin_def { const char * n; int64_t d_in, d_out; bool stack; };
    const lin_def defs[] = {
        { "attn_q",        N_EMBD,                   (int64_t) N_HEAD * HEAD_DIM, false },
        { "attn_k",        N_EMBD,                   (int64_t) N_HEAD_KV * HEAD_DIM, false },
        { "attn_v",        N_EMBD,                   (int64_t) N_HEAD_KV * HEAD_DIM, false },
        { "attn_output",   (int64_t) N_HEAD * HEAD_DIM, N_EMBD, false },
        { "ffn_gate_exps", N_EMBD,                   N_FF, true },
        { "ffn_up_exps",   N_EMBD,                   N_FF, true },
        { "ffn_down_exps", N_FF,                     N_EMBD, true },
    };
    int idx = 0;
    for (int il = 0; il < N_LAYER; il++) {
        for (const auto & d : defs) {
            linear_f f;
            f.name = "blk." + std::to_string(il) + "." + d.n + ".weight";
            f.stack = d.stack;
            const int64_t r = 5 + 3 * (idx++ % 6) + (il % 2) * 2; // odd and even ranks, below and above 8
            const int64_t E = d.stack ? N_EXPERT : 1;
            f.pri = make_path(rng, d.d_out, d.d_in, r, E);
            f.has_res = (il == 1) || std::string(d.n) == "ffn_down_exps";
            if (f.has_res) f.res = make_path(rng, d.d_out, d.d_in, std::max<int64_t>(3, r - 2), E);
            m.lin.push_back(std::move(f));
        }
    }
    std::normal_distribution<float> nd(0.f, 0.3f);
    auto rnd = [&](const std::string & n, float sd) {
        std::vector<int64_t> ne = other_ne(n);
        size_t cnt = 1; for (auto x : ne) cnt *= x;
        std::vector<float> v(cnt);
        const bool norm = n.find("norm") != std::string::npos;
        for (auto & x : v) x = norm ? 1.0f + 0.1f * nd(rng) : sd * nd(rng) / 0.3f;
        m.other.emplace_back(n, std::move(v));
    };
    rnd("token_embd.weight", 0.3f);
    rnd("output_norm.weight", 0);
    for (int il = 0; il < N_LAYER; il++) {
        const std::string b = "blk." + std::to_string(il) + ".";
        rnd(b + "attn_norm.weight", 0);
        rnd(b + "ffn_norm.weight", 0);
        rnd(b + "ffn_gate_inp.weight", 1.0f); // a sharp router so the experts differ per token
    }
    return m;
}

gguf_context * make_kv() {
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "granitemoe");
    gguf_set_val_u32(g, "granitemoe.block_count", N_LAYER);
    gguf_set_val_u32(g, "granitemoe.context_length", 256);
    gguf_set_val_u32(g, "granitemoe.embedding_length", N_EMBD);
    gguf_set_val_u32(g, "granitemoe.feed_forward_length", N_FF);
    gguf_set_val_u32(g, "granitemoe.expert_feed_forward_length", N_FF);
    gguf_set_val_u32(g, "granitemoe.expert_count", N_EXPERT);
    gguf_set_val_u32(g, "granitemoe.expert_used_count", N_USED);
    gguf_set_val_u32(g, "granitemoe.attention.head_count", N_HEAD);
    gguf_set_val_u32(g, "granitemoe.attention.head_count_kv", N_HEAD_KV);
    gguf_set_val_u32(g, "granitemoe.rope.dimension_count", HEAD_DIM);
    gguf_set_val_f32(g, "granitemoe.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(g, "granitemoe.rope.freq_base", 10000.0f);
    gguf_set_val_u32(g, "granitemoe.vocab_size", N_VOCAB);
    // mup multipliers of the Granite family, non-trivial on purpose
    gguf_set_val_f32(g, "granitemoe.embedding_scale", 2.0f);
    gguf_set_val_f32(g, "granitemoe.residual_scale", 0.4f);
    gguf_set_val_f32(g, "granitemoe.logit_scale", 3.0f);
    gguf_set_val_f32(g, "granitemoe.attention.scale", 0.2f);
    gguf_set_val_str(g, "tokenizer.ggml.model", "none");
    return g;
}

struct write_opts {
    bool dense = false;       // dense reconstructions instead of factors
    int  flip_lin = -1;       // dense only: flip one sign bit of the primary U of this linear ...
    int  flip_expert = 0;     // ... in this expert
    int  swap_lin = -1;       // factors only: swap the primary U/h slices of experts 0 and 1 of this stack
    int  act_bits = 0;        // factors only: write littlebit.act_bits (0 = key absent)
};

std::string write_model(const char * name, const model_spec & spec, const write_opts & o) {
    gguf_context * g = make_kv();
    if (o.act_bits) {
        gguf_set_val_u32(g, "littlebit.act_bits", (uint32_t) o.act_bits);
        gguf_set_val_u32(g, "littlebit.format_minor", 1);
    }
    ggml_init_params ip = { 64u * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    CHECK(ctx);
    auto add = [&](const std::string & n, ggml_type t, std::vector<int64_t> ne, const void * data, size_t nbytes) {
        ggml_tensor * x = ggml_new_tensor(ctx, t, (int) ne.size(), ne.data());
        ggml_set_name(x, n.c_str());
        CHECK(ggml_nbytes(x) == nbytes);
        memcpy(x->data, data, nbytes);
        gguf_add_tensor(g, x);
    };
    for (const auto & [n, v] : spec.other) add(n, GGML_TYPE_F32, other_ne(n), v.data(), v.size() * sizeof(float));
    for (size_t li = 0; li < spec.lin.size(); li++) {
        const auto & f = spec.lin[li];
        const int64_t E = f.pri.n_exp;
        if (o.dense) {
            std::vector<double> w((size_t) E * f.pri.d_out * f.pri.d_in, 0.0);
            path_f pri = f.pri;
            if ((int) li == o.flip_lin) { // flip rank 0 of every row of ONE expert's U (a strong, local corruption: visible on a GPU too)
                const int64_t rb = (pri.r + 7) / 8;
                for (int64_t k = 0; k < pri.d_out; k++) pri.u[((size_t) o.flip_expert * pri.d_out + k) * rb] ^= 1;
            }
            add_dense(pri, w);
            if (f.has_res) add_dense(f.res, w);
            std::vector<float> wf(w.begin(), w.end());
            std::vector<int64_t> ne = { f.pri.d_in, f.pri.d_out };
            if (f.stack) ne.push_back(E);
            add(f.name, GGML_TYPE_F32, ne, wf.data(), wf.size() * sizeof(float));
            continue;
        }
        for (int pth = 0; pth < (f.has_res ? 2 : 1); pth++) {
            path_f p = pth ? f.res : f.pri;
            if (!pth && (int) li == o.swap_lin) { // swap expert 0 and 1 (U bits and h)
                const size_t ub = p.u.size() / E, hb = p.h.size() / E;
                for (size_t i = 0; i < ub; i++) std::swap(p.u[i], p.u[ub + i]);
                for (size_t i = 0; i < hb; i++) std::swap(p.h[i], p.h[hb + i]);
            }
            const std::string base = f.name + (pth ? ".lb_res" : ".lb");
            const int64_t rb = (p.r + 7) / 8;
            auto dims = [&](std::vector<int64_t> ne) { if (f.stack) ne.push_back(E); return ne; };
            add(base + ".u_sign", GGML_TYPE_I8, dims({ rb, p.d_out }), p.u.data(), p.u.size());
            add(base + ".v_sign", GGML_TYPE_I8, dims({ rb, p.d_in  }), p.v.data(), p.v.size());
            add(base + ".h", GGML_TYPE_F16, dims({ p.d_out }), p.h.data(), p.h.size() * 2);
            add(base + ".g", GGML_TYPE_F16, dims({ p.d_in  }), p.g.data(), p.g.size() * 2);
            add(base + ".l", GGML_TYPE_F16, dims({ p.r     }), p.l.data(), p.l.size() * 2);
        }
    }
    const std::string path = std::string("/tmp/") + name;
    CHECK(gguf_write_to_file(g, path.c_str(), false));
    gguf_free(g);
    ggml_free(ctx);
    return path;
}

llama_model * load(const std::string & path, int ngl) {
    llama_model_params mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.n_gpu_layers = ngl;
    return llama_model_load_from_file(path.c_str(), mp);
}

llama_context * make_ctx(llama_model * model, int nt) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_seq_max = 1;
    cp.n_threads = nt; cp.n_threads_batch = nt;
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    return llama_init_from_model(model, cp);
}

const int T = 12;

std::vector<float> run(llama_model * model, bool token_by_token, int nt) {
    llama_context * ctx = make_ctx(model, nt);
    CHECK(ctx);
    std::vector<float> out((size_t) T * N_VOCAB);
    auto batch_of = [&](int first, int n) {
        struct B { std::vector<llama_token> tok; std::vector<llama_pos> pos; std::vector<int32_t> ns; std::vector<llama_seq_id> seq; std::vector<llama_seq_id *> sp; std::vector<int8_t> lg; llama_batch b; };
        auto * b = new B();
        b->tok.resize(n); b->pos.resize(n); b->ns.assign(n, 1); b->seq.assign(n, 0); b->sp.resize(n); b->lg.assign(n, 1);
        for (int i = 0; i < n; i++) { b->tok[i] = (first + i) * 7 % N_VOCAB; b->pos[i] = first + i; b->sp[i] = &b->seq[i]; }
        b->b = { n, b->tok.data(), nullptr, b->pos.data(), b->ns.data(), b->sp.data(), b->lg.data() };
        return b;
    };
    if (!token_by_token) {
        auto * b = batch_of(0, T);
        CHECK(llama_decode(ctx, b->b) == 0);
        for (int i = 0; i < T; i++) memcpy(&out[(size_t) i * N_VOCAB], llama_get_logits_ith(ctx, i), N_VOCAB * sizeof(float));
        delete b;
    } else {
        for (int i = 0; i < T; i++) {
            auto * b = batch_of(i, 1);
            CHECK(llama_decode(ctx, b->b) == 0);
            memcpy(&out[(size_t) i * N_VOCAB], llama_get_logits_ith(ctx, 0), N_VOCAB * sizeof(float));
            delete b;
        }
    }
    llama_free(ctx);
    return out;
}

double rel_diff(const std::vector<float> & a, const std::vector<float> & b) {
    double mx = 0, md = 0;
    for (size_t i = 0; i < a.size(); i++) {
        CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        mx = std::max(mx, (double) std::fabs(b[i]));
        md = std::max(md, (double) std::fabs(a[i] - b[i]));
    }
    return md / mx;
}

int g_threads = 1;
int g_ngl = 0;
double g_tol = 2e-5;

// R1: an expert stack with littlebit.act_bits below 16 is refused at load (the expert op has no activation rounding; the Granite
// MoE path stays A16). Controls: the same model with act bits 16 or no key loads, so the refusal is not a broken file.
void test_act_bits_refusal() {
    printf("[1b] expert stacks with littlebit.act_bits < 16 are refused at load\n");
    const model_spec spec = make_spec(21);
    for (int bits : {8, 6, 4}) {
        write_opts o; o.act_bits = bits;
        const std::string p = write_model("lbmoe-act.gguf", spec, o);
        llama_model * m = load(p, 0);
        CHECK(m == nullptr);
        if (m) llama_model_free(m);
    }
    for (int bits : {16, 0}) {
        write_opts o; o.act_bits = bits;
        const std::string p = write_model("lbmoe-act.gguf", spec, o);
        llama_model * m = load(p, 0);
        CHECK(m != nullptr);
        if (m) llama_model_free(m);
    }
}

void test_synthetic() {
    printf("[1] tiny granitemoe (%d experts, top-%d), random per-expert factors vs their dense reconstruction (ngl %d, tol %.0e)\n", N_EXPERT, N_USED, g_ngl, g_tol);
    const model_spec spec = make_spec(21);
    size_t n_res = 0;
    for (const auto & f : spec.lin) n_res += f.has_res;
    const std::string lbp = write_model("lbmoe-lb.gguf", spec, {});
    write_opts d; d.dense = true;
    const std::string dp = write_model("lbmoe-dense.gguf", spec, d);

    llama_model * lbm = load(lbp, g_ngl);
    llama_model * dm  = load(dp, g_ngl);
    CHECK(lbm && dm);
    // loader: every linear and every expert stack registered, residual exactly where written, dense model has none
    CHECK(lbm->littlebit.size() == spec.lin.size());
    size_t got_res = 0;
    for (const auto & kv : lbm->littlebit) got_res += kv.second.residual.u != nullptr;
    CHECK(got_res == n_res);
    CHECK(dm->littlebit.empty());
    for (const auto & f : spec.lin) {
        bool seen = false;
        for (const auto & kv : lbm->littlebit) {
            if (strcmp(ggml_get_name(kv.first), f.name.c_str()) == 0) {
                seen = true;
                CHECK(kv.first->ne[0] == f.pri.d_in && kv.first->ne[1] == f.pri.d_out);
                CHECK(f.stack ? kv.first->ne[2] == N_EXPERT : kv.first->ne[2] == 1);
                CHECK(kv.second.primary.l->ne[0] == f.pri.r);
                CHECK(kv.second.primary.u->ne[2] == (f.stack ? N_EXPERT : 1));
                CHECK((kv.second.residual.u != nullptr) == f.has_res);
            }
        }
        CHECK(seen);
    }

    const auto dense_pre = run(dm, false, g_threads);
    const auto lb_pre    = run(lbm, false, g_threads);
    const auto lb_tok    = run(lbm, true, g_threads);
    double mx = 0; for (float x : dense_pre) mx = std::max(mx, (double) std::fabs(x));
    const double e_pre = rel_diff(lb_pre, dense_pre), e_tok = rel_diff(lb_tok, dense_pre);
    printf("    (noise floor) dense token-by-token vs dense prefill %.2e\n", rel_diff(run(dm, true, g_threads), dense_pre));
    printf("    max |logit| %.3f; LittleBit prefill vs dense %.2e; token-by-token vs dense %.2e\n", mx, e_pre, e_tok);
    CHECK(mx > 0.05);
    CHECK(e_pre < g_tol);
    CHECK(e_tok < g_tol);

    // controls: flip one sign of every row of ONE expert (layer 1 ffn_up_exps) in the dense model, for every expert
    int detected = 0;
    for (int e = 0; e < N_EXPERT; e++) {
        write_opts fl; fl.dense = true; fl.flip_lin = 1 * 7 + 5; fl.flip_expert = e;
        const std::string fp = write_model("lbmoe-flip.gguf", spec, fl);
        llama_model * fm = load(fp, g_ngl);
        CHECK(fm);
        const double e_flip = rel_diff(run(fm, false, g_threads), dense_pre);
        printf("    (control) rank-0 sign flipped in every row of expert %d: %.2e%s\n", e, e_flip, e_flip > (g_ngl > 0 ? 1.0 : 10.0) * g_tol ? "" : "  (not routed or too small)");
        detected += e_flip > (g_ngl > 0 ? 1.0 : 10.0) * g_tol;
        llama_model_free(fm);
    }
    CHECK(detected >= 4); // the router spreads the 12 tokens over most experts, so most flips are visible

    // LittleBit file with expert 0 and 1 of layer 0's ffn_up swapped must differ from the dense reconstruction
    write_opts sw; sw.swap_lin = 0 * 7 + 5;
    const std::string sp = write_model("lbmoe-swap.gguf", spec, sw);
    llama_model * swm = load(sp, g_ngl);
    CHECK(swm);
    const double e_swap = rel_diff(run(swm, false, g_threads), dense_pre);
    printf("    (control) experts 0 and 1 swapped in the factor file: %.2e\n", e_swap);
    CHECK(e_swap > 10 * g_tol);
    llama_model_free(swm);

    const model_spec other = make_spec(22);
    const std::string op = write_model("lbmoe-lb2.gguf", other, {});
    llama_model * om = load(op, g_ngl);
    CHECK(om);
    const double e_other = rel_diff(run(om, false, g_threads), dense_pre);
    printf("    (control) other factors vs dense: %.2e\n", e_other);
    CHECK(e_other > 10 * g_tol);
    llama_model_free(om);

    llama_model_free(lbm);
    llama_model_free(dm);
}

void test_fixture(const std::string & dir) {
    printf("[2] converter fixture %s (granite_moe.py convert, --dense-out)\n", dir.c_str());
    llama_model * lbm = load(dir + "/lb.gguf", g_ngl);
    llama_model * dm  = load(dir + "/dense.gguf", g_ngl);
    CHECK(lbm && dm);
    CHECK(!lbm->littlebit.empty() && dm->littlebit.empty());
    size_t stacks = 0;
    for (const auto & kv : lbm->littlebit) stacks += kv.first->ne[2] > 1;
    CHECK(stacks > 0);
    const auto d = run(dm, false, g_threads);
    const auto a = run(lbm, false, g_threads);
    const auto b = run(lbm, true, g_threads);
    const double e1 = rel_diff(a, d), e2 = rel_diff(b, d);
    double mx = 0; for (float x : d) mx = std::max(mx, (double) std::fabs(x));
    printf("    %zu LittleBit linears (%zu expert stacks), max |logit| %.3f; prefill vs dense %.2e; token-by-token vs dense %.2e\n",
           lbm->littlebit.size(), stacks, mx, e1, e2);
    CHECK(mx > 0.05);
    CHECK(e1 < g_tol && e2 < g_tol);
    llama_model_free(lbm);
    llama_model_free(dm);
}

} // namespace

int main(int argc, char ** argv) {
    g_threads = std::max(1, (int) std::min(8u, std::thread::hardware_concurrency()));
    if (const char * e = getenv("LB_TEST_NGL")) g_ngl = atoi(e);
    if (g_ngl > 0) g_tol = 4e-3;
    llama_backend_init();
    test_synthetic();
    test_act_bits_refusal();
    if (argc > 1) {
        test_fixture(argv[1]);
    } else {
        printf("[2] not run (no fixture directory argument; scripts/littlebit/make_moe_fixture.py --out DIR)\n");
    }
    llama_backend_free();
    printf("test-littlebit-moe: PASS\n");
    return 0;
}
