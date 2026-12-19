// LittleBit GLM-5.3 (`glm-dsa`) end-to-end model test: loader + build_glm_moe -> build_lora_mm_id -> GGML_OP_LITTLEBIT_MUL_MAT_ID.
//
// Builds a tiny 2-layer glm-dsa model (layer 0 = dense KDA, layer 1 = sparse MoE DSA with mHC + clamped SwiGLU + shared expert)
// twice from the SAME random per-expert LittleBit factors:
//   lb.gguf    routed expert stacks as `blk.1.ffn_{gate,up,down}_exps.weight.lb.*` (and `.lb_res.*` when residual=true)
//   dense.gguf double-precision dense F32 reconstruction of those exact factors
// Verifies prefill and token-by-token decode logits match within tolerance for both dual-path (pri+res) and single-path (pri-only),
// plus a negative control that flips sign bits on one expert to confirm LittleBit MoE actually drives the output.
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
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)

namespace {

constexpr int N_EMBD      = 64;
constexpr int N_HEAD      = 4;
constexpr int HEAD_KDA    = 16;
constexpr int D_INNER     = N_HEAD * HEAD_KDA; // 64
constexpr int D_CONV      = 4;
constexpr int N_LORA_Q    = 24;
constexpr int N_LORA_KV   = 16;
constexpr int HEAD_K      = 16;
constexpr int HEAD_V      = 16;
constexpr int IDX_HEADS   = 2;
constexpr int IDX_DIM     = 8;
constexpr int IDX_POOL    = 4;
constexpr int IDX_TOPK    = 16;
constexpr int HC_MULT     = 2;
constexpr int HC_MIX      = (2 + HC_MULT) * HC_MULT; // 8
constexpr int N_FF_DENSE  = 48;
constexpr int N_FF_EXP    = 32;
constexpr int N_EXPERT    = 6;
constexpr int N_USED      = 2;
constexpr int N_LAYER     = 2;
constexpr int N_VOCAB     = 48;

struct path_f {
    int64_t d_out = 0, d_in = 0, r = 0, n_exp = 1;
    std::vector<uint8_t>     u, v;
    std::vector<ggml_fp16_t> h, g, l;
};

struct stack_f {
    std::string name;
    path_f pri, res;
    bool has_res = false;
};

path_f make_path(std::mt19937 & rng, int64_t d_out, int64_t d_in, int64_t r, int64_t n_exp) {
    path_f p;
    p.d_out = d_out; p.d_in = d_in; p.r = r; p.n_exp = n_exp;
    const int64_t rb = (r + 7) / 8;
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> sc(0.5f, 1.5f);
    p.u.resize((size_t) n_exp * rb * d_out);
    p.v.resize((size_t) n_exp * rb * d_in);
    for (auto & b : p.u) b = (uint8_t) byte(rng);
    for (auto & b : p.v) b = (uint8_t) byte(rng);
    const float lscale = 0.08f / std::sqrt((float) r);
    for (int64_t i = 0; i < n_exp * d_out; ++i) p.h.push_back(ggml_fp32_to_fp16(sc(rng)));
    for (int64_t i = 0; i < n_exp * d_in;  ++i) p.g.push_back(ggml_fp32_to_fp16(sc(rng)));
    for (int64_t j = 0; j < n_exp * r;     ++j) p.l.push_back(ggml_fp32_to_fp16(sc(rng) * lscale));
    return p;
}

void add_dense(const path_f & p, std::vector<double> & w) {
    const int64_t rb = (p.r + 7) / 8;
    for (int64_t e = 0; e < p.n_exp; ++e) {
        auto sgn = [&](const std::vector<uint8_t> & b, int64_t rows, int64_t row, int64_t j) {
            return ((b[((size_t) e * rows + row) * rb + j / 8] >> (j % 8)) & 1) ? 1.0 : -1.0;
        };
        for (int64_t k = 0; k < p.d_out; ++k) {
            for (int64_t i = 0; i < p.d_in; ++i) {
                double acc = 0.0;
                for (int64_t j = 0; j < p.r; ++j) {
                    acc += sgn(p.u, p.d_out, k, j) * (double) ggml_fp16_to_fp32(p.l[e * p.r + j]) * sgn(p.v, p.d_in, i, j);
                }
                w[((size_t) e * p.d_out + k) * p.d_in + i] +=
                    acc * ggml_fp16_to_fp32(p.h[e * p.d_out + k]) * ggml_fp16_to_fp32(p.g[e * p.d_in + i]);
            }
        }
    }
}

struct tensor_blob {
    std::string name;
    std::vector<int64_t> ne;
    std::vector<float> data;
};

struct glm_spec {
    std::vector<tensor_blob> dense;
    std::vector<stack_f>     experts;
};

glm_spec make_spec(uint32_t seed, bool residual) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    glm_spec m;

    auto add_rand = [&](const std::string & name, std::vector<int64_t> ne, float scale = 0.05f) {
        int64_t n = 1;
        for (auto d : ne) n *= d;
        std::vector<float> v((size_t) n);
        for (auto & x : v) x = nd(rng) * (scale / 0.05f);
        m.dense.push_back({ name, std::move(ne), std::move(v) });
    };
    auto add_const = [&](const std::string & name, std::vector<int64_t> ne, float val) {
        int64_t n = 1;
        for (auto d : ne) n *= d;
        m.dense.push_back({ name, std::move(ne), std::vector<float>((size_t) n, val) });
    };

    add_rand("token_embd.weight",  { N_EMBD, N_VOCAB }, 0.1f);
    add_const("output_norm.weight", { N_EMBD }, 1.0f);
    add_rand("output.weight",      { N_EMBD, N_VOCAB }, 0.1f);

    for (int il = 0; il < N_LAYER; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_const(p + "attn_norm.weight", { N_EMBD }, 1.0f);
        add_const(p + "ffn_norm.weight",  { N_EMBD }, 1.0f);
        add_rand(p + "hc_attn_fn",    { HC_MULT * N_EMBD, HC_MIX }, 0.02f);
        add_rand(p + "hc_attn_base",  { HC_MIX }, 0.05f);
        add_const(p + "hc_attn_scale", { 3 }, 0.1f);
        add_rand(p + "hc_ffn_fn",     { HC_MULT * N_EMBD, HC_MIX }, 0.02f);
        add_rand(p + "hc_ffn_base",   { HC_MIX }, 0.05f);
        add_const(p + "hc_ffn_scale",  { 3 }, 0.1f);

        if (il == 0) {
            // Layer 0: KDA + leading dense MLP
            add_rand(p + "ssm_conv1d_q.weight", { D_CONV, 1, D_INNER, 1 });
            add_rand(p + "ssm_conv1d_k.weight", { D_CONV, 1, D_INNER, 1 });
            add_rand(p + "ssm_conv1d_v.weight", { D_CONV, 1, D_INNER, 1 });
            add_rand(p + "attn_q.weight",  { N_EMBD, D_INNER });
            add_rand(p + "attn_k.weight",  { N_EMBD, D_INNER });
            add_rand(p + "attn_v.weight",  { N_EMBD, D_INNER });
            add_rand(p + "ssm_f_a.weight", { N_EMBD, HEAD_KDA });
            add_rand(p + "ssm_f_b.weight", { HEAD_KDA, D_INNER });
            add_rand(p + "ssm_beta.weight", { N_EMBD, N_HEAD });
            add_const(p + "ssm_a",          { 1, N_HEAD, 1, 1 }, -0.5f);
            add_rand(p + "ssm_dt.bias",     { D_INNER });
            add_rand(p + "ssm_g_a.weight",  { N_EMBD, HEAD_KDA });
            add_rand(p + "ssm_g_b.weight",  { HEAD_KDA, D_INNER });
            add_const(p + "ssm_norm.weight", { HEAD_KDA }, 1.0f);
            add_rand(p + "attn_output.weight", { D_INNER, N_EMBD });

            add_rand(p + "ffn_gate.weight", { N_EMBD, N_FF_DENSE });
            add_rand(p + "ffn_up.weight",   { N_EMBD, N_FF_DENSE });
            add_rand(p + "ffn_down.weight", { N_FF_DENSE, N_EMBD });
        } else {
            // Layer 1: DSA + sparse MoE
            add_rand(p + "attn_q_a.weight",        { N_EMBD, N_LORA_Q });
            add_const(p + "attn_q_a_norm.weight",  { N_LORA_Q }, 1.0f);
            add_rand(p + "attn_q_b.weight",        { N_LORA_Q, N_HEAD * HEAD_K });
            add_rand(p + "attn_kv_a_mqa.weight",   { N_EMBD, N_LORA_KV });
            add_const(p + "attn_kv_a_norm.weight", { N_LORA_KV }, 1.0f);
            add_rand(p + "attn_kv_b.weight",       { N_LORA_KV, N_HEAD * (HEAD_K + HEAD_V) });
            add_rand(p + "attn_output.weight",     { N_HEAD * HEAD_V, N_EMBD });

            add_rand(p + "indexer.attn_q_b.weight",  { N_LORA_Q, IDX_HEADS * IDX_DIM });
            add_rand(p + "indexer.attn_k.weight",    { N_EMBD, IDX_DIM });
            add_const(p + "indexer.k_norm.weight",   { IDX_DIM }, 1.0f);
            add_const(p + "indexer.k_norm.bias",     { IDX_DIM }, 0.0f);
            add_rand(p + "indexer.proj.weight",      { N_EMBD, IDX_HEADS });
            add_rand(p + "indexer.kpool_ape",        { IDX_DIM, IDX_POOL });
            add_rand(p + "indexer.kpool_gate",       { N_EMBD, IDX_DIM });

            add_rand(p + "ffn_gate_inp.weight", { N_EMBD, N_EXPERT }, 0.3f);
            add_rand(p + "exp_probs_b.bias",    { N_EXPERT }, 0.05f);
            add_rand(p + "ffn_gate_shexp.weight", { N_EMBD, N_FF_EXP });
            add_rand(p + "ffn_up_shexp.weight",   { N_EMBD, N_FF_EXP });
            add_rand(p + "ffn_down_shexp.weight", { N_FF_EXP, N_EMBD });

            auto add_stack = [&](const std::string & nm, int64_t d_in, int64_t d_out, int64_t r) {
                stack_f sf;
                sf.name = nm;
                sf.has_res = residual;
                sf.pri = make_path(rng, d_out, d_in, r, N_EXPERT);
                if (residual) sf.res = make_path(rng, d_out, d_in, r, N_EXPERT);
                m.experts.push_back(std::move(sf));
            };
            add_stack(p + "ffn_gate_exps.weight", N_EMBD,   N_FF_EXP, 16);
            add_stack(p + "ffn_up_exps.weight",   N_EMBD,   N_FF_EXP, 16);
            add_stack(p + "ffn_down_exps.weight", N_FF_EXP, N_EMBD,   12);
        }
    }
    return m;
}

std::string write_model(const char * fname, const glm_spec & spec, bool as_dense) {
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "glm-dsa");
    gguf_set_val_str(g, "general.name", "glm-dsa-littlebit-test");
    gguf_set_val_str(g, "tokenizer.ggml.model", "none");
    gguf_set_val_u32(g, "glm-dsa.vocab_size", N_VOCAB);
    gguf_set_val_u32(g, "glm-dsa.block_count", N_LAYER);
    gguf_set_val_u32(g, "glm-dsa.context_length", 128);
    gguf_set_val_u32(g, "glm-dsa.embedding_length", N_EMBD);
    gguf_set_val_u32(g, "glm-dsa.feed_forward_length", N_FF_DENSE);
    gguf_set_val_u32(g, "glm-dsa.attention.head_count", N_HEAD);
    gguf_set_val_f32(g, "glm-dsa.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(g, "glm-dsa.kda.head_dim", HEAD_KDA);
    gguf_set_val_u32(g, "glm-dsa.ssm.conv_kernel", D_CONV);
    gguf_set_val_u32(g, "glm-dsa.attention.q_lora_rank", N_LORA_Q);
    gguf_set_val_u32(g, "glm-dsa.attention.kv_lora_rank", N_LORA_KV);
    gguf_set_val_u32(g, "glm-dsa.attention.key_length", HEAD_K);
    gguf_set_val_u32(g, "glm-dsa.attention.value_length", HEAD_V);
    gguf_set_val_u32(g, "glm-dsa.attention.index_topk", IDX_TOPK);
    gguf_set_val_u32(g, "glm-dsa.attention.indexer.head_count", IDX_HEADS);
    gguf_set_val_u32(g, "glm-dsa.attention.indexer.key_length", IDX_DIM);
    gguf_set_val_u32(g, "glm-dsa.attention.indexer.pool_size", IDX_POOL);
    gguf_set_val_u32(g, "glm-dsa.mhc.hc_mult", HC_MULT);
    gguf_set_val_u32(g, "glm-dsa.mhc.sinkhorn_iters", 10);
    gguf_set_val_f32(g, "glm-dsa.mhc.eps", 1e-6f);
    gguf_set_val_u32(g, "glm-dsa.expert_count", N_EXPERT);
    gguf_set_val_u32(g, "glm-dsa.expert_used_count", N_USED);
    gguf_set_val_u32(g, "glm-dsa.expert_shared_count", 1);
    gguf_set_val_f32(g, "glm-dsa.expert_weights_scale", 2.5f);
    gguf_set_val_u32(g, "glm-dsa.leading_dense_block_count", 1);
    gguf_set_val_u32(g, "glm-dsa.expert_feed_forward_length", N_FF_EXP);
    const char * ltypes[N_LAYER] = { "linear_attention", "deepseek_sparse_attention" };
    gguf_set_arr_str(g, "glm-dsa.attention.layer_types", ltypes, N_LAYER);

    ggml_init_params ip = { 64 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    CHECK(ctx);
    auto add_tensor = [&](const std::string & name, ggml_type type, const std::vector<int64_t> & ne, const void * src, size_t nbytes) {
        ggml_tensor * t = ggml_new_tensor(ctx, type, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        CHECK(ggml_nbytes(t) == nbytes);
        memcpy(t->data, src, nbytes);
        gguf_add_tensor(g, t);
    };

    for (const auto & tb : spec.dense) {
        add_tensor(tb.name, GGML_TYPE_F32, tb.ne, tb.data.data(), tb.data.size() * sizeof(float));
    }

    std::vector<std::vector<float>> dense_bufs;
    for (const auto & sf : spec.experts) {
        if (as_dense) {
            const int64_t d_out = sf.pri.d_out, d_in = sf.pri.d_in, E = sf.pri.n_exp;
            std::vector<double> wd((size_t) E * d_out * d_in, 0.0);
            add_dense(sf.pri, wd);
            if (sf.has_res) add_dense(sf.res, wd);
            dense_bufs.emplace_back(wd.size());
            for (size_t i = 0; i < wd.size(); ++i) dense_bufs.back()[i] = (float) wd[i];
            add_tensor(sf.name, GGML_TYPE_F32, { d_in, d_out, E }, dense_bufs.back().data(), dense_bufs.back().size() * sizeof(float));
        } else {
            for (int pth = 0; pth < (sf.has_res ? 2 : 1); ++pth) {
                const path_f & p = pth ? sf.res : sf.pri;
                const std::string base = sf.name + (pth ? ".lb_res" : ".lb");
                const int64_t rb = (p.r + 7) / 8;
                add_tensor(base + ".u_sign", GGML_TYPE_I8,  { rb, p.d_out, p.n_exp }, p.u.data(), p.u.size());
                add_tensor(base + ".v_sign", GGML_TYPE_I8,  { rb, p.d_in,  p.n_exp }, p.v.data(), p.v.size());
                add_tensor(base + ".h",      GGML_TYPE_F16, { p.d_out,     p.n_exp }, p.h.data(), p.h.size() * 2);
                add_tensor(base + ".g",      GGML_TYPE_F16, { p.d_in,      p.n_exp }, p.g.data(), p.g.size() * 2);
                add_tensor(base + ".l",      GGML_TYPE_F16, { p.r,         p.n_exp }, p.l.data(), p.l.size() * 2);
            }
        }
    }

    const std::string path = std::string("/tmp/") + fname;
    CHECK(gguf_write_to_file(g, path.c_str(), false));
    gguf_free(g);
    ggml_free(ctx);
    return path;
}

std::vector<float> run_logits(const std::string & path, bool token_by_token, int ngl) {
    llama_model_params mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    CHECK(model != nullptr);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_seq_max = 1;
    cp.n_threads = 2; cp.n_threads_batch = 2;
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    CHECK(ctx != nullptr);

    constexpr int T = 8;
    std::vector<float> out((size_t) T * N_VOCAB);
    auto run_slice = [&](int first, int n) {
        std::vector<llama_token>  tok(n);
        std::vector<llama_pos>    pos(n);
        std::vector<int32_t>           ns(n, 1);
        std::vector<llama_seq_id> seq(n, 0);
        std::vector<llama_seq_id *> sp(n);
        std::vector<int8_t>            lg(n, 1);
        for (int i = 0; i < n; ++i) {
            tok[i] = ((first + i) * 5 + 1) % N_VOCAB;
            pos[i] = first + i;
            sp[i]  = &seq[i];
        }
        llama_batch b = { n, tok.data(), nullptr, pos.data(), ns.data(), sp.data(), lg.data() };
        CHECK(llama_decode(ctx, b) == 0);
        for (int i = 0; i < n; ++i) {
            memcpy(&out[(size_t) (first + i) * N_VOCAB], llama_get_logits_ith(ctx, i), N_VOCAB * sizeof(float));
        }
    };
    if (!token_by_token) {
        run_slice(0, T);
    } else {
        for (int i = 0; i < T; ++i) run_slice(i, 1);
    }
    llama_free(ctx);
    llama_model_free(model);
    return out;
}

double rel_diff(const std::vector<float> & a, const std::vector<float> & b) {
    double mx = 0.0, md = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        mx = std::max(mx, (double) std::fabs(b[i]));
        md = std::max(md, (double) std::fabs(a[i] - b[i]));
    }
    return md / std::max(mx, 1e-12);
}

void verify_mode(bool residual, int ngl, double tol) {
    const char * tag = residual ? "dual-path (pri+res)" : "single-path (pri-only)";
    printf("[glm-dsa] %s, ngl=%d, tol=%.0e\n", tag, ngl, tol);
    glm_spec spec = make_spec(residual ? 101 : 202, residual);
    const std::string p_lb    = write_model("glm-dsa-lb.gguf",    spec, false);
    const std::string p_dense = write_model("glm-dsa-dense.gguf", spec, true);

    const auto lb_prefill    = run_logits(p_lb,    false, ngl);
    const auto dense_prefill = run_logits(p_dense, false, ngl);
    const double d_pre = rel_diff(lb_prefill, dense_prefill);
    printf("  prefill rel_diff = %.3e\n", d_pre);
    CHECK(d_pre <= tol);

    const auto lb_dec    = run_logits(p_lb,    true, ngl);
    const auto dense_dec = run_logits(p_dense, true, ngl);
    const double d_dec = rel_diff(lb_dec, dense_dec);
    printf("  decode  rel_diff = %.3e\n", d_dec);
    CHECK(d_dec <= tol);

    // Negative control: flip all signs in primary down_exps and verify logits diverge far beyond tol
    glm_spec bad = spec;
    for (auto & b : bad.experts.back().pri.u) b ^= 0xffu;
    const std::string p_bad = write_model("glm-dsa-bad.gguf", bad, false);
    const auto bad_prefill = run_logits(p_bad, false, ngl);
    const double d_bad = rel_diff(bad_prefill, dense_prefill);
    printf("  flipped-sign control rel_diff = %.3e (must exceed 1e-2)\n", d_bad);
    CHECK(d_bad > 1e-2);

    // Native training on glm-dsa must be refused cleanly up front (no KDA backward / stateless training graph)
    {
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        llama_model * m = llama_model_load_from_file(p_dense.c_str(), mp);
        CHECK(m != nullptr);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 32; cp.n_batch = 16; cp.n_ubatch = 16; cp.n_threads = 2; cp.n_threads_batch = 2;
        llama_context * c = llama_init_from_model(m, cp);
        CHECK(c != nullptr);
        char why[512] = {};
        CHECK(!llama_opt_supported(c, 16, true, why, sizeof why));
        CHECK(std::strstr(why, "glm-dsa") != nullptr);
        llama_free(c);
        llama_model_free(m);
    }

    remove(p_lb.c_str());
    remove(p_dense.c_str());
    remove(p_bad.c_str());
}

} // namespace

int main() {
    llama_backend_init();
    const char * env_ngl = std::getenv("LB_TEST_NGL");
    const int ngl = env_ngl ? std::atoi(env_ngl) : 0;
    const double tol = ngl > 0 ? 1e-3 : 5e-5;

    verify_mode(true,  ngl, tol);
    verify_mode(false, ngl, tol);

    llama_backend_free();
    printf("test-littlebit-glm-dsa: OK\n");
    return 0;
}
