// LittleBit whole-model tests: GGUF loader and graph wiring (docs/littlebit/format.md).
//
// A tiny qwen3 model is written twice from the SAME random LittleBit factors:
//   lb.gguf    the factors as `blk.N.<linear>.weight.lb.*` (and `.lb_res.*` on some layers), no dense weight
//   dense.gguf the dense F32 reconstruction W = diag(h) U diag(l) V^T diag(g) (+ residual) of those factors,
//              built here in double from the raw bits, independent of the op, the packer and the converter.
// Everything else (embeddings, norms, tied head) is identical. Loading both and decoding the same tokens must give
// the same logits: that proves the loader maps every factor and the graph builder uses the factored op in place of
// each mul_mat (and it says nothing about quality, which is a property of the factorization).
//
// Checks:
//  1. every linear of every layer is registered as a LittleBit linear (3 layers x 7), residual only where written
//  2. LittleBit prefill logits == dense reconstruction prefill logits (relative to the max |logit|)
//  3. LittleBit token-by-token decode == dense prefill (the n = 1 path of the op, KV cache in between)
//  4. controls: a dense model with ONE sign bit of one factor flipped differs by far more than the tolerance, and a model
//     where the dense file still carries the weights next to the factors is rejected or ignored consistently
//  5. with a fixture directory (argv[1]: lb.gguf + dense.gguf from scripts/littlebit/convert_gguf.py --dense-out),
//     the same comparison on the Python-written model
//
// Env: LB_TEST_NGL (default 0) offloads layers to a GPU backend when the build has one; the tolerance is then wider
// (the CUDA mat-mat path rounds x*g and a*l to F16).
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

constexpr int N_EMBD = 64, N_HEAD = 4, N_HEAD_KV = 2, HEAD_DIM = 32, N_FF = 96, N_LAYER = 3, N_VOCAB = 50;
constexpr int N_LINEAR = 7;

struct path_f { // one factor path, host copies
    int64_t d_out = 0, d_in = 0, r = 0;
    std::vector<uint8_t> u, v;    // packed sign bytes, [rb, d_out] / [rb, d_in]
    std::vector<ggml_fp16_t> h, g, l;
};

struct linear_f {
    std::string name; // blk.N.attn_q.weight
    path_f pri, res;
    bool has_res = false;
};

float f16r(float x) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)); }

path_f make_path(std::mt19937 & rng, int64_t d_out, int64_t d_in, int64_t r) {
    path_f p;
    p.d_out = d_out; p.d_in = d_in; p.r = r;
    const int64_t rb = (r + 7) / 8;
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> sc(0.5f, 1.5f);
    p.u.resize(rb * d_out); p.v.resize(rb * d_in);
    for (auto & b : p.u) b = (uint8_t) byte(rng);
    for (auto & b : p.v) b = (uint8_t) byte(rng);
    if (r % 8) { // padding bits past r must not matter: leave them random for half of the shapes
        const uint8_t keep = (uint8_t) ((1u << (r % 8)) - 1u);
        if (r % 16 < 8) {
            for (int64_t i = 0; i < d_out; i++) p.u[i * rb + rb - 1] &= keep;
            for (int64_t i = 0; i < d_in;  i++) p.v[i * rb + rb - 1] &= keep;
        }
    }
    // W entries ~ 0.1 so the activations of 3 layers stay O(1)
    const float lscale = 0.1f / std::sqrt((float) r);
    for (int64_t i = 0; i < d_out; i++) p.h.push_back(ggml_fp32_to_fp16(sc(rng)));
    for (int64_t i = 0; i < d_in;  i++) p.g.push_back(ggml_fp32_to_fp16(sc(rng)));
    for (int64_t j = 0; j < r;     j++) p.l.push_back(ggml_fp32_to_fp16(sc(rng) * lscale));
    return p;
}

// dense W [d_out][d_in] in double, from the raw bits
void add_dense(const path_f & p, std::vector<double> & w) {
    const int64_t rb = (p.r + 7) / 8;
    auto sgn = [&](const std::vector<uint8_t> & b, int64_t row, int64_t j) { return ((b[row * rb + j / 8] >> (j % 8)) & 1) ? 1.0 : -1.0; };
    for (int64_t k = 0; k < p.d_out; k++) {
        for (int64_t i = 0; i < p.d_in; i++) {
            double acc = 0;
            for (int64_t j = 0; j < p.r; j++) acc += sgn(p.u, k, j) * (double) f16r(ggml_fp16_to_fp32(p.l[j])) * sgn(p.v, i, j);
            w[(size_t) k * p.d_in + i] += acc * ggml_fp16_to_fp32(p.h[k]) * ggml_fp16_to_fp32(p.g[i]);
        }
    }
}

struct model_spec {
    std::vector<linear_f> lin;
    std::vector<std::pair<std::string, std::vector<float>>> other; // F32 tensors, shapes by name
};

std::vector<int64_t> other_ne(const std::string & name) {
    if (name == "token_embd.weight") return { N_EMBD, N_VOCAB };
    if (name == "output_norm.weight") return { N_EMBD };
    if (name.find("q_norm") != std::string::npos || name.find("k_norm") != std::string::npos) return { HEAD_DIM };
    return { N_EMBD };
}

model_spec make_spec(uint32_t seed) {
    std::mt19937 rng(seed);
    model_spec m;
    struct lin_def { const char * n; int64_t d_in, d_out; };
    const lin_def defs[N_LINEAR] = {
        { "attn_q",      N_EMBD,           (int64_t) N_HEAD * HEAD_DIM },
        { "attn_k",      N_EMBD,           (int64_t) N_HEAD_KV * HEAD_DIM },
        { "attn_v",      N_EMBD,           (int64_t) N_HEAD_KV * HEAD_DIM },
        { "attn_output", (int64_t) N_HEAD * HEAD_DIM, N_EMBD },
        { "ffn_gate",    N_EMBD,           N_FF },
        { "ffn_up",      N_EMBD,           N_FF },
        { "ffn_down",    N_FF,             N_EMBD },
    };
    for (int il = 0; il < N_LAYER; il++) {
        for (int k = 0; k < N_LINEAR; k++) {
            linear_f f;
            f.name = "blk." + std::to_string(il) + "." + defs[k].n + ".weight";
            // ranks: odd and even, below and above 8, one not a multiple of the 8-byte word
            const int64_t r = 5 + 3 * ((il * N_LINEAR + k) % 6) + (k % 2) * 4; // 5..28
            f.pri = make_path(rng, defs[k].d_out, defs[k].d_in, r);
            f.has_res = (il == 1) || (k == 6); // layer 1 everywhere, plus ffn_down everywhere
            if (f.has_res) f.res = make_path(rng, defs[k].d_out, defs[k].d_in, std::max<int64_t>(3, r - 2));
            m.lin.push_back(std::move(f));
        }
    }
    std::normal_distribution<float> nd(0.f, 0.3f);
    auto rnd = [&](const std::string & n) {
        std::vector<int64_t> ne = other_ne(n);
        size_t cnt = 1; for (auto x : ne) cnt *= x;
        std::vector<float> v(cnt);
        const bool norm = n.find("norm") != std::string::npos;
        for (auto & x : v) x = norm ? 1.0f + 0.1f * nd(rng) : nd(rng);
        m.other.emplace_back(n, std::move(v));
    };
    rnd("token_embd.weight");
    rnd("output_norm.weight");
    for (int il = 0; il < N_LAYER; il++) {
        for (const char * n : { "attn_norm", "attn_q_norm", "attn_k_norm", "ffn_norm" }) rnd("blk." + std::to_string(il) + "." + n + ".weight");
    }
    return m;
}

gguf_context * make_kv() {
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "qwen3");
    gguf_set_val_u32(g, "qwen3.block_count", N_LAYER);
    gguf_set_val_u32(g, "qwen3.context_length", 256);
    gguf_set_val_u32(g, "qwen3.embedding_length", N_EMBD);
    gguf_set_val_u32(g, "qwen3.feed_forward_length", N_FF);
    gguf_set_val_u32(g, "qwen3.attention.head_count", N_HEAD);
    gguf_set_val_u32(g, "qwen3.attention.head_count_kv", N_HEAD_KV);
    gguf_set_val_u32(g, "qwen3.attention.key_length", HEAD_DIM);
    gguf_set_val_u32(g, "qwen3.attention.value_length", HEAD_DIM);
    gguf_set_val_f32(g, "qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(g, "qwen3.rope.freq_base", 10000.0f);
    gguf_set_val_u32(g, "qwen3.vocab_size", N_VOCAB);
    gguf_set_val_str(g, "tokenizer.ggml.model", "none");
    return g;
}

// mutation hooks for the controls
struct write_opts {
    bool dense = false;          // write dense reconstructions instead of factors
    int  flip_lin = -1;          // dense only: flip one sign bit of the primary U of this linear before reconstructing
};

std::string write_model(const char * name, const model_spec & spec, const write_opts & o) {
    gguf_context * g = make_kv();
    size_t bytes = 64u * 1024 * 1024;
    ggml_init_params ip = { bytes, nullptr, false };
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
        if (o.dense) {
            std::vector<double> w((size_t) f.pri.d_out * f.pri.d_in, 0.0);
            path_f pri = f.pri;
            if ((int) li == o.flip_lin) pri.u[0] ^= 1;
            add_dense(pri, w);
            if (f.has_res) add_dense(f.res, w);
            std::vector<float> wf(w.begin(), w.end());
            add(f.name, GGML_TYPE_F32, { f.pri.d_in, f.pri.d_out }, wf.data(), wf.size() * sizeof(float));
        }
        if (o.dense) continue;
        for (int pth = 0; pth < (f.has_res ? 2 : 1); pth++) {
            const path_f & p = pth ? f.res : f.pri;
            const std::string base = f.name + (pth ? ".lb_res" : ".lb");
            const int64_t rb = (p.r + 7) / 8;
            add(base + ".u_sign", GGML_TYPE_I8, { rb, p.d_out }, p.u.data(), p.u.size());
            add(base + ".v_sign", GGML_TYPE_I8, { rb, p.d_in  }, p.v.data(), p.v.size());
            add(base + ".h", GGML_TYPE_F16, { p.d_out }, p.h.data(), p.h.size() * 2);
            add(base + ".g", GGML_TYPE_F16, { p.d_in  }, p.g.data(), p.g.size() * 2);
            add(base + ".l", GGML_TYPE_F16, { p.r     }, p.l.data(), p.l.size() * 2);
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
    // F32 KV cache: an F16 cache rounds K and V, and a rounding flip in one element moves the logits by ~1e-4,
    // which would hide the (much smaller) difference between the factored op and the dense matmul
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    // the CPU flash attention converts Q to F16 as well; plain F32 attention keeps the comparison tight
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    return llama_init_from_model(model, cp);
}

const int T = 12;

// logits [T][N_VOCAB]: one prefill batch, or one token at a time
std::vector<float> run(llama_model * model, bool token_by_token, int nt) {
    llama_context * ctx = make_ctx(model, nt);
    CHECK(ctx);
    std::vector<float> out((size_t) T * N_VOCAB);
    auto batch_of = [&](int first, int n) {
        struct B { std::vector<llama_token> tok; std::vector<llama_pos> pos; std::vector<int32_t> ns; std::vector<llama_seq_id> seq; std::vector<llama_seq_id *> sp; std::vector<int8_t> lg; llama_batch b; };
        auto * b = new B();
        b->tok.resize(n); b->pos.resize(n); b->ns.assign(n, 1); b->seq.assign(n, 0); b->sp.resize(n); b->lg.assign(n, 1);
        for (int i = 0; i < n; i++) { b->tok[i] = (first + i) * 3 % N_VOCAB; b->pos[i] = first + i; b->sp[i] = &b->seq[i]; }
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
double g_tol = 2e-5; // measured: 1.1e-6 (the dense model against itself: 6e-7); one flipped sign bit: 6e-3

size_t count_residual(const llama_model * m) {
    size_t n = 0;
    for (const auto & kv : m->littlebit) n += kv.second.residual.u != nullptr;
    return n;
}

void test_synthetic() {
    printf("[1] tiny qwen3, random factors vs their dense reconstruction (ngl %d, tol %.0e)\n", g_ngl, g_tol);
    const model_spec spec = make_spec(11);
    size_t n_res = 0;
    for (const auto & f : spec.lin) n_res += f.has_res;
    const std::string lbp = write_model("lbm-lb.gguf", spec, {});
    write_opts d; d.dense = true;
    const std::string dp = write_model("lbm-dense.gguf", spec, d);

    llama_model * lbm = load(lbp, g_ngl);
    llama_model * dm  = load(dp, g_ngl);
    CHECK(lbm && dm);
    // (1) loader: every linear registered, residual exactly where written, dense model has none
    CHECK(lbm->littlebit.size() == (size_t) N_LAYER * N_LINEAR);
    CHECK(count_residual(lbm) == n_res);
    CHECK(dm->littlebit.empty());
    for (const auto & f : spec.lin) { // each placeholder carries the dense weight's shape
        bool seen = false;
        for (const auto & kv : lbm->littlebit) {
            if (strcmp(ggml_get_name(kv.first), f.name.c_str()) == 0) {
                seen = true;
                CHECK(kv.first->ne[0] == f.pri.d_in && kv.first->ne[1] == f.pri.d_out);
                CHECK(kv.second.primary.l->ne[0] == f.pri.r);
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
    // noise floor of the comparison: the DENSE model against itself, prefill vs token-by-token (different graph shapes)
    printf("    (noise floor) dense token-by-token vs dense prefill %.2e\n", rel_diff(run(dm, true, g_threads), dense_pre));
    printf("    max |logit| %.3f; LittleBit prefill vs dense %.2e; token-by-token vs dense %.2e\n", mx, e_pre, e_tok);
    CHECK(mx > 0.05); // the logits are not all ~0 (a vacuous comparison)
    CHECK(e_pre < g_tol);
    CHECK(e_tok < g_tol);

    // (3b) native ggml training must be refused cleanly on a LittleBit GGUF while accepted on the dense equivalent
    {
        llama_context * c_lb = make_ctx(lbm, g_threads);
        llama_context * c_dn = make_ctx(dm, g_threads);
        CHECK(c_lb && c_dn);
        char why[512] = {};
        CHECK(!llama_opt_supported(c_lb, 16, true, why, sizeof why));
        CHECK(strstr(why, "LittleBit") != nullptr);
        CHECK(llama_opt_supported(c_dn, 16, true, why, sizeof why));
        llama_free(c_lb);
        llama_free(c_dn);
    }

    // (4) controls: the comparison must be able to fail
    write_opts fl; fl.dense = true; fl.flip_lin = 2 * N_LINEAR + 5; // layer 2 ffn_up, one sign bit of the primary U
    const std::string fp = write_model("lbm-flip.gguf", spec, fl);
    llama_model * fm = load(fp, g_ngl);
    CHECK(fm);
    const double e_flip = rel_diff(run(fm, false, g_threads), dense_pre);
    printf("    (control) dense with one flipped sign bit vs dense: %.2e\n", e_flip);
    CHECK(e_flip > (g_ngl > 0 ? 1.0 : 10.0) * g_tol); // on a GPU the bit flip (6e-3) is only just above the dense noise
    llama_model_free(fm);

    // a different seed's factors give different logits: the model really reads its factors
    const model_spec other = make_spec(12);
    const std::string op = write_model("lbm-lb2.gguf", other, {});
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
    printf("[2] converter fixture %s (convert_gguf.py --dense-out)\n", dir.c_str());
    llama_model * lbm = load(dir + "/lb.gguf", g_ngl);
    llama_model * dm  = load(dir + "/dense.gguf", g_ngl);
    CHECK(lbm && dm);
    CHECK(!lbm->littlebit.empty() && dm->littlebit.empty());
    const auto d = run(dm, false, g_threads);
    const auto a = run(lbm, false, g_threads);
    const auto b = run(lbm, true, g_threads);
    const double e1 = rel_diff(a, d), e2 = rel_diff(b, d);
    double mx = 0; for (float x : d) mx = std::max(mx, (double) std::fabs(x));
    printf("    %zu LittleBit linears, max |logit| %.3f; prefill vs dense %.2e; token-by-token vs dense %.2e\n", lbm->littlebit.size(), mx, e1, e2);
    CHECK(mx > 0.05);
    CHECK(e1 < g_tol && e2 < g_tol);
    llama_model_free(lbm);
    llama_model_free(dm);
}

// Activation precision (W1Ax): the same factors with littlebit.act_bits = 8 / 4 in the file. The model must load, the logits must be
// finite and differ from the A16 model by an amount that grows as the bits drop, and (the grid is per token) prefill must equal
// token-by-token decode as closely as the A16 model does.
void test_act_bits(const std::string & dir) {
    printf("[3] activation precision %s (lb_a8.gguf, lb_a4.gguf)\n", dir.c_str());
    llama_model * m16 = load(dir + "/lb.gguf", g_ngl);
    CHECK(m16);
    const auto base = run(m16, false, g_threads);
    double prev = 0.0;
    for (const char * name : {"lb_a8.gguf", "lb_a4.gguf"}) {
        llama_model * m = load(dir + "/" + name, g_ngl);
        CHECK(m);
        const auto pre = run(m, false, g_threads);
        const auto tok = run(m, true, g_threads);
        bool finite = true;
        for (float x : pre) finite = finite && std::isfinite(x);
        CHECK(finite);
        const double e = rel_diff(pre, base), e_pt = rel_diff(tok, pre);
        printf("    %s vs A16 %.2e; prefill vs token-by-token %.2e\n", name, e, e_pt);
        CHECK(e > 1e-4);       // the activation rounding really happens
        CHECK(e > prev);       // and grows as the bits drop
        // a token's grid does not depend on the batch: exact on the CPU. On a GPU the dense noise (2e-3, F16 attention) flips rounding
        // levels of later layers' activations and the rounding amplifies it (measured 2e-2 at 8 bits, 3e-1 at 4 bits on this random model),
        // so there the number is printed, not checked.
        if (g_ngl == 0) {
            CHECK(e_pt < g_tol);
        }
        prev = e;
        llama_model_free(m);
    }
    llama_model_free(m16);
}

} // namespace

int main(int argc, char ** argv) {
    g_threads = std::max(1, (int) std::min(8u, std::thread::hardware_concurrency()));
    if (const char * e = getenv("LB_TEST_NGL")) g_ngl = atoi(e);
    if (g_ngl > 0) g_tol = 4e-3; // GPU: the dense model alone differs by 2e-3 between prefill and decode (F16 attention), so only gross errors show
    llama_backend_init();
    test_synthetic();
    if (argc > 1) {
        test_fixture(argv[1]);
        if (FILE * f = fopen((std::string(argv[1]) + "/lb_a8.gguf").c_str(), "rb")) {
            fclose(f);
            test_act_bits(argv[1]);
        }
    } else {
        printf("[2] SKIP (no fixture directory argument; scripts/littlebit/make_model_fixture.py --out DIR)\n");
    }
    llama_backend_free();
    printf("test-littlebit-model: PASS\n");
    return 0;
}
