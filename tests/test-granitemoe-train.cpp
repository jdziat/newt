// IBM Granite 3.x MoE (arch granitemoe) training through the native llama trainer, CPU, on a tiny synthetic checkpoint written by this test (random weights, 2 layers,
// 4 experts, top-2, tied embeddings like the real checkpoints, non-trivial mup multipliers: embedding_multiplier, attention_multiplier, residual_multiplier, logits_scaling).
// SHARED=1 (default case list also runs it) adds the Granite-4-style shared expert.
//
//   gate_*                         the training gate: granitemoe is trainable with LoRA and with a full fine-tune; an arch with an untested configuration stays refused
//   matches_independent_reference  the inference graph == an independent double-precision implementation of the HF Granite MoE (mup multipliers, top-k softmax, experts, shared expert, GQA, RoPE)
//   router_gradient_reaches_router the router weights (softmax over the top-k) carry a gradient: d loss / d ffn_gate_inp is non-zero (GET_ROWS of a 3-D source used to give zero)
//   train_forward_equals_inference the training graph (opt eval pass, lr = nothing) loss == the cross entropy of the inference graph's logits, with and without a LoRA adapter;
//                                  each mup multiplier matters (changing it changes the loss), so the equality is not between two ignorers
//   gradients_match_finite_diff    the gradient of every LoRA A / B tensor (attention, expert gate/up/down, router, shared expert) matches the slope of the loss along it
//   expert_weights_train           the routed expert tensors THEMSELVES as parameters (full fine-tune smoke): they move, the loss falls, the lr ~ 0 control does not
//   loss_decreases_20_steps        20 AdamW steps lower the loss; the lr ~ 0 control does not
// GRANITE_TEST_ONLY=<substring> runs one test (the mutation checks run one at a time). GRANITE_TEST_NGL=99 runs the same tests on the GPU backend.
#include "llama.h"
#include "llama-model.h"
#include "llama-adapter.h"
#include "llama-context.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-opt.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

#include <unistd.h>

static int32_t test_set_adapter_lora(llama_context * ctx, llama_adapter_lora * adapter, float scale) {
    return llama_set_adapters_lora(ctx, &adapter, 1, &scale);
}

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)

static const int N_LAYER = 2, N_EMBD = 48, N_HEAD = 4, N_HEAD_KV = 2, N_FF = 32, N_EXPERT = 4, N_USED = 2, VOCAB = 96, N_SHEXP_FF = 24;
static const int N_TRAIN = 24;

struct fixture_opts {
    bool  shared      = false;   // a shared expert (granitemoeshared / Granite 4 style)
    bool  tied        = true;    // no output.weight: the head is the token embedding
    float emb_mult    = 12.0f;   // embedding_multiplier (real 3.1-1b-a400m: 12)
    float att_mult    = 0.125f;      // attention_multiplier (real 3.1-1b: 0.015625; larger here so the softmax over 24 tokens is not uniform and q / k carry signal)
    float res_mult    = 0.22f;   // residual_multiplier (real: 0.22)
    float logit_scale = 6.0f;    // logits_scaling (real: 6)
};

static void quiet_log(ggml_log_level level, const char * text, void *) {
    static const bool verbose = getenv("GRANITE_TEST_VERBOSE") != nullptr;
    if (verbose || level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

typedef std::map<std::string, std::vector<float>> weight_map;

static std::string write_tiny_granitemoe(const std::string & path, const fixture_opts & fo, bool with_text_vocab = false, weight_map * keep = nullptr) {
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "granitemoe");
    gguf_set_val_str(g, "general.name", "tiny-granitemoe-train");
    gguf_set_val_u32(g, "granitemoe.block_count", N_LAYER);
    gguf_set_val_u32(g, "granitemoe.context_length", 256);
    gguf_set_val_u32(g, "granitemoe.embedding_length", N_EMBD);
    gguf_set_val_u32(g, "granitemoe.feed_forward_length", N_FF);
    gguf_set_val_u32(g, "granitemoe.attention.head_count", N_HEAD);
    gguf_set_val_u32(g, "granitemoe.attention.head_count_kv", N_HEAD_KV);
    gguf_set_val_f32(g, "granitemoe.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_u32(g, "granitemoe.rope.dimension_count", N_EMBD / N_HEAD);
    gguf_set_val_f32(g, "granitemoe.rope.freq_base", 10000.0f);
    gguf_set_val_u32(g, "granitemoe.vocab_size", VOCAB);
    gguf_set_val_u32(g, "granitemoe.expert_count", N_EXPERT);
    gguf_set_val_u32(g, "granitemoe.expert_used_count", N_USED);
    gguf_set_val_f32(g, "granitemoe.embedding_scale", fo.emb_mult);
    gguf_set_val_f32(g, "granitemoe.attention.scale", fo.att_mult);
    gguf_set_val_f32(g, "granitemoe.residual_scale", fo.res_mult);
    gguf_set_val_f32(g, "granitemoe.logit_scale", fo.logit_scale);
    if (fo.shared) gguf_set_val_u32(g, "granitemoe.expert_shared_feed_forward_length", N_SHEXP_FF);
    // with_text_vocab: a single-character vocabulary, so llama-finetune can tokenize a text file with the fixture (the CLI runs)
    gguf_set_val_str(g, "tokenizer.ggml.model", with_text_vocab ? "llama" : "none");
    {
        std::vector<std::string> toks;
        for (int i = 0; i < VOCAB; ++i) toks.push_back("t" + std::to_string(i));
        if (with_text_vocab) {
            toks[0] = "<unk>"; toks[1] = "<s>"; toks[2] = "</s>";
            for (int c = 0; c < 91; ++c) toks[3 + c] = std::string(1, (char) (0x20 + c));
            toks[94] = "\xe2\x96\x81"; toks[95] = "<0x0A>";
        }
        std::vector<const char *> p;
        for (auto & t : toks) p.push_back(t.c_str());
        gguf_set_arr_str(g, "tokenizer.ggml.tokens", p.data(), p.size());
        std::vector<int32_t> tt(VOCAB, 1);
        if (with_text_vocab) { tt[0] = 2; tt[1] = 3; tt[2] = 3; tt[95] = 6; }
        gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tt.data(), tt.size());
        std::vector<float> sc(VOCAB, 0.0f);
        gguf_set_arr_data(g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, sc.data(), sc.size());
        if (with_text_vocab) {
            gguf_set_val_u32(g, "tokenizer.ggml.unknown_token_id", 0);
            gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", 1);
            gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 2);
        }
    }
    struct spec { std::string name; std::vector<int64_t> ne; bool norm; };
    std::vector<spec> specs;
    const int hd = N_EMBD / N_HEAD;
    specs.push_back({ "token_embd.weight", { N_EMBD, VOCAB }, false });
    specs.push_back({ "output_norm.weight", { N_EMBD }, true });
    if (!fo.tied) specs.push_back({ "output.weight", { N_EMBD, VOCAB }, false });
    for (int i = 0; i < N_LAYER; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        specs.push_back({ b + "attn_norm.weight", { N_EMBD }, true });
        specs.push_back({ b + "attn_q.weight", { N_EMBD, N_HEAD * hd }, false });
        specs.push_back({ b + "attn_k.weight", { N_EMBD, N_HEAD_KV * hd }, false });
        specs.push_back({ b + "attn_v.weight", { N_EMBD, N_HEAD_KV * hd }, false });
        specs.push_back({ b + "attn_output.weight", { N_HEAD * hd, N_EMBD }, false });
        specs.push_back({ b + "ffn_norm.weight", { N_EMBD }, true });
        specs.push_back({ b + "ffn_gate_inp.weight", { N_EMBD, N_EXPERT }, false });
        specs.push_back({ b + "ffn_gate_exps.weight", { N_EMBD, N_FF, N_EXPERT }, false });
        specs.push_back({ b + "ffn_up_exps.weight", { N_EMBD, N_FF, N_EXPERT }, false });
        specs.push_back({ b + "ffn_down_exps.weight", { N_FF, N_EMBD, N_EXPERT }, false });
        if (fo.shared) {
            specs.push_back({ b + "ffn_gate_shexp.weight", { N_EMBD, N_SHEXP_FF }, false });
            specs.push_back({ b + "ffn_up_shexp.weight", { N_EMBD, N_SHEXP_FF }, false });
            specs.push_back({ b + "ffn_down_shexp.weight", { N_SHEXP_FF, N_EMBD }, false });
        }
    }
    size_t bytes = 0;
    for (const auto & s : specs) { int64_t n = 1; for (auto x : s.ne) n *= x; bytes += n * 4 + 256; }
    ggml_init_params ip = { bytes + (16u << 20), nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    CHECK(ctx);
    for (const auto & s : specs) {
        ggml_tensor * t = ggml_new_tensor(ctx, GGML_TYPE_F32, (int) s.ne.size(), s.ne.data());
        ggml_set_name(t, s.name.c_str());
        std::mt19937 rng((uint32_t) std::hash<std::string>{}(s.name));
        const bool router = s.name.find("ffn_gate_inp") != std::string::npos;
        const bool qk = s.name.find("attn_q") != std::string::npos || s.name.find("attn_k") != std::string::npos;
        std::normal_distribution<float> nd(0.f, router ? 1.5f : qk ? 0.35f : s.name.find("token_embd") != std::string::npos ? 0.05f : 0.12f);
        float * p = (float *) t->data;
        for (int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = s.norm ? 1.0f + 0.1f * nd(rng) : nd(rng);
        if (keep) (*keep)[s.name] = std::vector<float>(p, p + ggml_nelements(t));
        gguf_add_tensor(g, t);
    }
    CHECK(gguf_write_to_file(g, path.c_str(), false));
    gguf_free(g);
    ggml_free(ctx);
    return path;
}

// ---- an independent reference: Granite 3.x MoE in plain double precision (no ggml) ---------------------------------------------------------------
// Written from the HF modeling_granitemoe(shared) semantics, not from src/models/granite.cpp: embedding * embedding_multiplier; per layer RMSNorm -> attention (RoPE on adjacent
// pairs, scale = attention_multiplier, causal, grouped KV heads) -> x += residual_multiplier * attn; RMSNorm -> router logits, TOP-K OF THE LOGITS then softmax over those k
// (HF's choice; the graph does softmax then renormalises the top-k, the same numbers), experts silu(gate) * up -> down, + the shared expert -> x += residual_multiplier * ffn;
// final RMSNorm, tied head, logits / logits_scaling.
static std::vector<double> reference_logits(const weight_map & W, const fixture_opts & fo, const std::vector<int32_t> & tok) {
    const int T = (int) tok.size(), hd = N_EMBD / N_HEAD, grp = N_HEAD / N_HEAD_KV;
    auto rms = [&](const std::vector<double> & x, const std::vector<float> & w) {
        double ss = 0; for (double v : x) ss += v * v;
        const double r = 1.0 / std::sqrt(ss / (double) x.size() + 1e-6);
        std::vector<double> o(x.size());
        for (size_t i = 0; i < x.size(); ++i) o[i] = x[i] * r * w[i];
        return o;
    };
    auto matvec = [&](const std::vector<float> & w, size_t off, int n_in, int n_out, const std::vector<double> & x) {   // ggml [n_in, n_out]: row o holds the n_in inputs of output o
        std::vector<double> o(n_out, 0.0);
        for (int r = 0; r < n_out; ++r) { double a = 0; for (int c = 0; c < n_in; ++c) a += (double) w[off + (size_t) r * n_in + c] * x[c]; o[r] = a; }
        return o;
    };
    auto silu = [](double v) { return v / (1.0 + std::exp(-v)); };
    const std::vector<float> & emb = W.at("token_embd.weight");
    std::vector<std::vector<double>> x(T, std::vector<double>(N_EMBD));
    for (int t = 0; t < T; ++t) for (int i = 0; i < N_EMBD; ++i) x[t][i] = (double) emb[(size_t) tok[t] * N_EMBD + i] * fo.emb_mult;
    for (int il = 0; il < N_LAYER; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        std::vector<std::vector<double>> q(T), k(T), v(T);
        for (int t = 0; t < T; ++t) {
            const auto h = rms(x[t], W.at(b + "attn_norm.weight"));
            q[t] = matvec(W.at(b + "attn_q.weight"), 0, N_EMBD, N_HEAD * hd, h);
            k[t] = matvec(W.at(b + "attn_k.weight"), 0, N_EMBD, N_HEAD_KV * hd, h);
            v[t] = matvec(W.at(b + "attn_v.weight"), 0, N_EMBD, N_HEAD_KV * hd, h);
            for (auto * vec : { &q[t], &k[t] }) {   // RoPE, adjacent pairs (rope type NORM: the converter permutes the HF rotate_half layout into it)
                const int nh = (int) vec->size() / hd;
                for (int hh = 0; hh < nh; ++hh) for (int i = 0; i < hd / 2; ++i) {
                    const double th = (double) t * std::pow(10000.0, -2.0 * i / hd), c = std::cos(th), sn = std::sin(th);
                    double & a = (*vec)[hh * hd + 2 * i]; double & bb = (*vec)[hh * hd + 2 * i + 1];
                    const double a0 = a, b0 = bb; a = a0 * c - b0 * sn; bb = a0 * sn + b0 * c;
                }
            }
        }
        std::vector<std::vector<double>> att(T, std::vector<double>(N_HEAD * hd, 0.0));
        for (int t = 0; t < T; ++t) for (int hh = 0; hh < N_HEAD; ++hh) {
            std::vector<double> sc(t + 1);
            double mx = -1e300;
            for (int j = 0; j <= t; ++j) { double a = 0; for (int d = 0; d < hd; ++d) a += q[t][hh * hd + d] * k[j][(hh / grp) * hd + d]; sc[j] = a * fo.att_mult; mx = std::max(mx, sc[j]); }
            double z = 0; for (double & e : sc) { e = std::exp(e - mx); z += e; }
            for (int j = 0; j <= t; ++j) for (int d = 0; d < hd; ++d) att[t][hh * hd + d] += sc[j] / z * v[j][(hh / grp) * hd + d];
        }
        for (int t = 0; t < T; ++t) {
            const auto o = matvec(W.at(b + "attn_output.weight"), 0, N_HEAD * hd, N_EMBD, att[t]);
            for (int i = 0; i < N_EMBD; ++i) x[t][i] += (double) fo.res_mult * o[i];
            const auto h = rms(x[t], W.at(b + "ffn_norm.weight"));
            const auto lg = matvec(W.at(b + "ffn_gate_inp.weight"), 0, N_EMBD, N_EXPERT, h);
            std::vector<int> ord(N_EXPERT);
            for (int e = 0; e < N_EXPERT; ++e) ord[e] = e;
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int c) { return lg[a] > lg[c]; });
            double mxl = lg[ord[0]], zz = 0;
            std::vector<double> w(N_USED);
            for (int i = 0; i < N_USED; ++i) { w[i] = std::exp(lg[ord[i]] - mxl); zz += w[i]; }
            std::vector<double> moe(N_EMBD, 0.0);
            for (int i = 0; i < N_USED; ++i) {
                const int e = ord[i];
                const auto g = matvec(W.at(b + "ffn_gate_exps.weight"), (size_t) e * N_FF * N_EMBD, N_EMBD, N_FF, h);
                const auto u = matvec(W.at(b + "ffn_up_exps.weight"), (size_t) e * N_FF * N_EMBD, N_EMBD, N_FF, h);
                std::vector<double> a(N_FF);
                for (int f = 0; f < N_FF; ++f) a[f] = silu(g[f]) * u[f];
                const auto d = matvec(W.at(b + "ffn_down_exps.weight"), (size_t) e * N_EMBD * N_FF, N_FF, N_EMBD, a);
                for (int c = 0; c < N_EMBD; ++c) moe[c] += w[i] / zz * d[c];
            }
            if (fo.shared) {
                const auto g = matvec(W.at(b + "ffn_gate_shexp.weight"), 0, N_EMBD, N_SHEXP_FF, h);
                const auto u = matvec(W.at(b + "ffn_up_shexp.weight"), 0, N_EMBD, N_SHEXP_FF, h);
                std::vector<double> a(N_SHEXP_FF);
                for (int f = 0; f < N_SHEXP_FF; ++f) a[f] = silu(g[f]) * u[f];
                const auto d = matvec(W.at(b + "ffn_down_shexp.weight"), 0, N_SHEXP_FF, N_EMBD, a);
                for (int c = 0; c < N_EMBD; ++c) moe[c] += d[c];
            }
            for (int i = 0; i < N_EMBD; ++i) x[t][i] += (double) fo.res_mult * moe[i];
        }
    }
    std::vector<double> out((size_t) T * VOCAB);
    for (int t = 0; t < T; ++t) {
        const auto h = rms(x[t], W.at("output_norm.weight"));
        for (int vv = 0; vv < VOCAB; ++vv) { double a = 0; for (int i = 0; i < N_EMBD; ++i) a += (double) emb[(size_t) vv * N_EMBD + i] * h[i]; out[(size_t) t * VOCAB + vv] = a / (double) fo.logit_scale; }
    }
    return out;
}

static llama_model * load(const std::string & path, int ngl = -1) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl >= 0 ? ngl : getenv("GRANITE_TEST_NGL") ? atoi(getenv("GRANITE_TEST_NGL")) : 0;
    mp.load_mode     = LLAMA_LOAD_MODE_NONE;
    llama_model * m = llama_model_load_from_file(path.c_str(), mp);
    CHECK(m != nullptr);
    return m;
}

static llama_context * make_ctx(llama_model * m, uint32_t n = N_TRAIN) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n; cp.n_batch = n; cp.n_ubatch = n; cp.n_seq_max = 1;
    cp.n_threads = 8; cp.n_threads_batch = 8;
    cp.flash_attn_type = getenv("GRANITE_TEST_FA") ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;   // GRANITE_TEST_FA=1: the flash-attention training path
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    cp.op_offload = m->n_gpu_layers() > 0;
    llama_context * c = llama_init_from_model(m, cp);
    CHECK(c != nullptr);
    return c;
}

static std::vector<int32_t> make_tokens(int n, int vocab, uint32_t seed = 7) {
    // a learnable language: next = (7 * cur + 3) mod vocab with a few random jumps: a loss trend exists, and the experts get varied tokens
    std::mt19937 rng(seed);
    std::vector<int32_t> t(n);
    int32_t cur = (int32_t) (rng() % (uint32_t) vocab);
    for (int i = 0; i < n; ++i) { t[i] = cur; cur = (rng() % 7 == 0) ? (int32_t) (rng() % (uint32_t) vocab) : (7 * cur + 3) % vocab; }
    return t;
}

static const char * ATTN_TARGETS[]   = { "attn_q", "attn_k", "attn_v", "attn_output" };
static const char * EXPERT_TARGETS[] = { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" };
static const char * ALL_TARGETS[]    = { "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_inp", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp" };
#define NT(a) ((int) (sizeof(a) / sizeof((a)[0])))

static llama_adapter_lora * make_adapter(llama_model * m, int rank, float scale, const char ** targets, int n_targets, uint32_t seed = 11) {
    ggml_backend_buffer_type_t lora_buft = nullptr;
    if (m->n_gpu_layers() > 0) {
        ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        CHECK(gpu != nullptr);
        lora_buft = ggml_backend_dev_buffer_type(gpu);
    }
    llama_adapter_lora * a = llama_adapter_lora_create(m, rank, (float) rank, targets, n_targets, lora_buft);
    CHECK(a != nullptr);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<std::string> names;
    for (auto & kv : a->ab_map) names.push_back(kv.first);
    std::sort(names.begin(), names.end());
    for (const auto & n : names) {   // create() zeroes B (dL/dA would be exactly 0): small random values in both
        for (ggml_tensor * t : { a->ab_map[n].a, a->ab_map[n].b }) {
            std::vector<float> v(ggml_nelements(t));
            for (auto & x : v) x = nd(rng);
            ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4);
        }
    }
    return a;
}

static std::vector<float> get_f32(const ggml_tensor * t) { std::vector<float> v(ggml_nelements(t)); ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4); return v; }
static void set_f32(ggml_tensor * t, const std::vector<float> & v) { CHECK((size_t) ggml_nelements(t) == v.size()); ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4); }

static std::vector<float> inference_logits(llama_context * ctx, const std::vector<int32_t> & tok) {
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_batch b = llama_batch_init((int32_t) tok.size(), 0, 1);
    b.n_tokens = (int32_t) tok.size();
    for (int i = 0; i < (int) tok.size(); ++i) { b.token[i] = tok[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = true; }
    CHECK(llama_decode(ctx, b) == 0);
    const int64_t V = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    const float * lg = llama_get_logits(ctx);
    std::vector<float> out(lg, lg + (size_t) V * tok.size());
    llama_batch_free(b);
    return out;
}

static double mean_ce(const std::vector<float> & logits, int64_t V, const std::vector<int32_t> & labels) {
    double s = 0;
    for (int64_t i = 0; i < (int64_t) labels.size(); ++i) {
        const float * l = logits.data() + i * V;
        double mx = l[0];
        for (int64_t j = 1; j < V; ++j) mx = std::max(mx, (double) l[j]);
        double z = 0;
        for (int64_t j = 0; j < V; ++j) z += std::exp((double) l[j] - mx);
        s += std::log(z) + mx - (double) l[labels[i]];
    }
    return s / (double) labels.size();
}

// ---- optimizer helpers -------------------------------------------------------------------------------------------------------------------
struct pars_t { float lr; float wd; };
static ggml_opt_optimizer_params get_pars(void * ud) {
    const pars_t * p = (const pars_t *) ud;
    ggml_opt_optimizer_params r = ggml_opt_get_default_optimizer_params(nullptr);
    r.sgd.alpha = p->lr; r.sgd.wd = p->wd;
    r.adamw.alpha = p->lr; r.adamw.wd = p->wd;
    return r;
}
static bool no_base_params(const ggml_tensor *, void *) { return false; }
static bool all_params(const ggml_tensor *, void *) { return true; }

static llama_opt_params opt_params(pars_t * pars, ggml_opt_optimizer_type type, bool lora = true) {
    llama_opt_params p{};
    p.n_ctx_train     = N_TRAIN;
    p.param_filter    = lora ? no_base_params : all_params;
    p.get_opt_pars    = get_pars;
    p.get_opt_pars_ud = pars;
    p.optimizer_type  = type;
    p.max_grad_norm   = 0.0f;
    return p;
}

static ggml_opt_dataset_t make_dataset(const std::vector<int32_t> & tok) {
    CHECK((int) tok.size() == N_TRAIN + 1);
    ggml_opt_dataset_t ds = ggml_opt_dataset_init(GGML_TYPE_I32, GGML_TYPE_I32, N_TRAIN, N_TRAIN, 1, 1);
    memcpy(ggml_opt_dataset_data(ds)->data,   tok.data(),     N_TRAIN * 4);
    memcpy(ggml_opt_dataset_labels(ds)->data, tok.data() + 1, N_TRAIN * 4);
    return ds;
}

static double eval_loss(llama_context * ctx, ggml_opt_dataset_t ds) {
    ggml_opt_result_t rt = ggml_opt_result_init(), re = ggml_opt_result_init();
    llama_opt_epoch(ctx, ds, rt, re, /*idata_split=*/ 0, nullptr, nullptr);
    CHECK(ggml_opt_last_compute_status(llama_opt_get_context(ctx)) == GGML_STATUS_SUCCESS);
    double l, u;
    ggml_opt_result_loss(re, &l, &u);
    ggml_opt_result_free(rt); ggml_opt_result_free(re);
    return l;
}
static double train_step(llama_context * ctx, ggml_opt_dataset_t ds) {
    ggml_opt_result_t rt = ggml_opt_result_init(), re = ggml_opt_result_init();
    llama_opt_epoch(ctx, ds, rt, re, /*idata_split=*/ 1, nullptr, nullptr);
    CHECK(ggml_opt_last_compute_status(llama_opt_get_context(ctx)) == GGML_STATUS_SUCCESS);
    double l, u;
    ggml_opt_result_loss(rt, &l, &u);
    ggml_opt_result_free(rt); ggml_opt_result_free(re);
    return l;
}

static std::string g_dir;
static std::string path_for(const char * tag, const fixture_opts & fo) { return write_tiny_granitemoe(g_dir + "/granitemoe-" + tag + ".gguf", fo); }

static bool throws_with(const std::function<void()> & f, const char * needle) {
    try { f(); } catch (const std::exception & e) { return strstr(e.what(), needle) != nullptr; }
    return false;
}

// ---- tests -------------------------------------------------------------------------------------------------------------------------------

// the training gate: a granitemoe model trains (LoRA and full), the unsupported hybrid is refused with its own reason
static void test_gate() {
    printf("gate\n");
    fixture_opts fo;
    llama_model * m = load(path_for("gate", fo));
    llama_context * ctx = make_ctx(m);
    char why[512] = { 0 };
    const bool ok_lora = llama_opt_supported(ctx, N_TRAIN, true, why, sizeof why);
    printf("  granitemoe LoRA: supported=%d reason='%s'\n", ok_lora, why);
    CHECK(ok_lora && why[0] == 0);
    why[0] = 0;
    const bool ok_full = llama_opt_supported(ctx, N_TRAIN, false, why, sizeof why);
    printf("  granitemoe full fine-tune: supported=%d reason='%s'\n", ok_full, why);
    CHECK(ok_full && why[0] == 0);
    // an adapter on a tensor the graph never hooks would train nothing: the default target set of a granitemoe model must only hold hooked projections
    llama_adapter_lora * a = llama_adapter_lora_create(m, 4, 4.0f, nullptr, 0);
    CHECK(a != nullptr);
    int n_attn = 0, n_exps = 0, n_router = 0;
    for (auto & kv : a->ab_map) {
        const std::string & n = kv.first;
        n_attn   += n.find("attn_") != std::string::npos;
        n_exps   += n.find("_exps") != std::string::npos;
        n_router += n.find("ffn_gate_inp") != std::string::npos;
    }
    printf("  default LoRA targets: %zu tensors (attention %d, routed experts %d, router %d)\n", a->ab_map.size(), n_attn, n_exps, n_router);
    CHECK(n_attn == 4 * N_LAYER && n_exps == 3 * N_LAYER);
    CHECK(n_router == 0);   // the router is opt-in (--lora-targets ffn_gate_inp): the default set is the projections
    m->loras.erase(a); delete a;
    // an untested configuration stays refused, with a message that says why (not an abort in the backward expansion): Granite 4 hybrid (Mamba-2 layers, no SSM_SCAN backward)
    {
        const llm_arch real = m->arch;
        m->arch = LLM_ARCH_GRANITE_HYBRID;
        const std::string why_h = llama_opt_unsupported_reason(*m, nullptr, true, N_TRAIN, 0, 0);
        m->arch = real;
        printf("  granitehybrid: '%s'\n", why_h.c_str());
        CHECK(why_h.find("granitehybrid training is not supported") != std::string::npos);
        CHECK(why_h.find("SSM_SCAN") != std::string::npos);
        CHECK(llama_opt_unsupported_reason(*m, nullptr, true, N_TRAIN, 0, 0).empty());   // the arch restored: granitemoe is not affected
    }
    llama_free(ctx);
    llama_model_free(m);
    printf("  PASS\n");
}

// the graph computes Granite MoE as the HF model defines it: inference logits == the independent double-precision reference, with and without the shared expert. This is what
// pins the semantics (the training graph is the inference graph, see train_forward_equals_inference).
static void test_reference() {
    printf("matches_independent_reference\n");
    const auto tok = make_tokens(N_TRAIN, VOCAB, 3);
    for (int shared = 0; shared < 2; ++shared) {
        fixture_opts fo; fo.shared = shared;
        weight_map W;
        const std::string path = g_dir + "/granitemoe-ref" + std::to_string(shared) + ".gguf";
        write_tiny_granitemoe(path, fo, false, &W);
        llama_model * m = load(path);
        llama_context * ctx = make_ctx(m);
        const auto lg = inference_logits(ctx, tok);
        const auto ref = reference_logits(W, fo, tok);
        double md = 0, mag = 0;
        for (size_t i = 0; i < ref.size(); ++i) { md = std::max(md, std::fabs((double) lg[i] - ref[i])); mag = std::max(mag, std::fabs(ref[i])); }
        printf("  %s: max|logit diff| %.3e (|logit| up to %.3f)\n", shared ? "shared expert" : "plain MoE", md, mag);
        CHECK(mag > 0.05);
        CHECK(md < 2e-4 * std::max(1.0, mag));
        llama_free(ctx);
        llama_model_free(m);
    }
    printf("  PASS\n");
}

// the router (softmax over the logits, top-k weights) must carry a gradient: the weights multiply the expert outputs
static void test_router_gradient() {
    printf("router_gradient_reaches_router\n");
    fixture_opts fo;
    llama_model * m = load(path_for("router", fo));
    const auto tok = make_tokens(N_TRAIN + 1, VOCAB);
    static const char * R[] = { "ffn_gate_inp" };
    llama_adapter_lora * a = make_adapter(m, 4, 0.05f, R, 1);
    llama_context * ctx = make_ctx(m);
    test_set_adapter_lora(ctx, a, 1.0f);
    pars_t pars = { 1.0f, 0.0f };
    llama_opt_init(ctx, m, opt_params(&pars, GGML_OPT_OPTIMIZER_TYPE_SGD));
    ggml_opt_dataset_t ds = make_dataset(tok);
    std::vector<std::vector<float>> p0;
    std::vector<ggml_tensor *> ts;
    std::vector<std::string> names;
    for (auto & kv : a->ab_map) names.push_back(kv.first);
    std::sort(names.begin(), names.end());
    for (auto & n : names) { ts.push_back(a->ab_map[n].a); ts.push_back(a->ab_map[n].b); }
    for (auto * t : ts) p0.push_back(get_f32(t));
    train_step(ctx, ds);   // SGD lr 1: p0 - p1 = grad
    double gn = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        const auto p1 = get_f32(ts[i]);
        double s = 0;
        for (size_t j = 0; j < p1.size(); ++j) { const double d = p0[i][j] - p1[j]; s += d * d; }
        printf("  %-32s |grad| %.4e\n", ts[i]->name, std::sqrt(s));
        gn += s;
    }
    gn = std::sqrt(gn);
    printf("  router adapter |grad| total %.4e\n", gn);
    CHECK(gn > 1e-5);   // before the GET_ROWS 3-D backward the router gradient was exactly 0 / a few 1e-7 (a constant stream of noise): a real one is ~1e-4..1e-3
    ggml_opt_dataset_free(ds);
    llama_opt_cleanup(ctx);
    llama_free(ctx);
    m->loras.erase(a); delete a;
    llama_model_free(m);
    printf("  PASS\n");
}

// the training graph's loss (opt eval pass) == the mean cross entropy of the inference graph's logits at the same weights
static double train_graph_loss(const std::string & path, const std::vector<int32_t> & tok, bool with_adapter, double * inf_loss) {
    llama_model * m = load(path);
    llama_adapter_lora * a = with_adapter ? make_adapter(m, 4, 0.08f, ALL_TARGETS, NT(ALL_TARGETS)) : nullptr;
    llama_context * ctx = make_ctx(m);
    if (a) test_set_adapter_lora(ctx, a, 1.0f);
    // the inference loss first (the opt init resizes the scheduler and clears the training graph state on cleanup)
    {
        const auto lg = inference_logits(ctx, std::vector<int32_t>(tok.begin(), tok.begin() + N_TRAIN));
        const std::vector<int32_t> labels(tok.begin() + 1, tok.begin() + N_TRAIN + 1);
        *inf_loss = mean_ce(lg, VOCAB, labels);
    }
    pars_t pars = { 1e-12f, 0.0f };
    llama_opt_init(ctx, m, opt_params(&pars, GGML_OPT_OPTIMIZER_TYPE_ADAMW, a != nullptr));
    ggml_opt_dataset_t ds = make_dataset(tok);
    const double l = eval_loss(ctx, ds);
    ggml_opt_dataset_free(ds);
    llama_opt_cleanup(ctx);
    llama_free(ctx);
    if (a) { m->loras.erase(a); delete a; }
    llama_model_free(m);
    return l;
}

static void test_forward_equals_inference() {
    printf("train_forward_equals_inference\n");
    const auto tok = make_tokens(N_TRAIN + 1, VOCAB);
    for (int shared = 0; shared < 2; ++shared) {
        fixture_opts fo; fo.shared = shared;
        const std::string base = path_for(shared ? "fwd-shared" : "fwd", fo);
        double inf = 0;
        const double tr = train_graph_loss(base, tok, false, &inf);
        double inf_a = 0;
        const double tr_a = train_graph_loss(base, tok, true, &inf_a);
        printf("  %s: base: train %.6f inference %.6f (diff %.2e);  with LoRA: train %.6f inference %.6f (diff %.2e)\n", shared ? "shared expert" : "plain MoE", tr, inf, std::fabs(tr - inf), tr_a, inf_a, std::fabs(tr_a - inf_a));
        CHECK(std::fabs(tr - inf) < 2e-5 * std::max(1.0, inf));
        CHECK(std::fabs(tr_a - inf_a) < 2e-5 * std::max(1.0, inf_a));
        CHECK(std::fabs(tr_a - tr) > 1e-4);   // the adapter changes the function: the second equality is not "adapter ignored"
        if (shared) continue;
        // each mup multiplier is live in BOTH graphs: change one, the loss moves (the equality above is not two graphs that both ignore the multiplier)
        struct mut { const char * name; fixture_opts fo; };
        std::vector<mut> muts;
        { fixture_opts f = fo; f.emb_mult = 6.0f;   muts.push_back({ "embedding_multiplier 12 -> 6", f }); }
        { fixture_opts f = fo; f.att_mult = 0.5f;   muts.push_back({ "attention_multiplier 1/8 -> 1/2", f }); }
        { fixture_opts f = fo; f.res_mult = 0.7f;   muts.push_back({ "residual_multiplier 0.22 -> 0.7", f }); }
        { fixture_opts f = fo; f.logit_scale = 2.0f; muts.push_back({ "logits_scaling 6 -> 2", f }); }
        for (size_t k = 0; k < muts.size(); ++k) {
            double inf_m = 0;
            const double tr_m = train_graph_loss(path_for(("fwd-mut" + std::to_string(k)).c_str(), muts[k].fo), tok, false, &inf_m);
            printf("    %-34s train %.6f (base %.6f) inference %.6f (base %.6f)\n", muts[k].name, tr_m, tr, inf_m, inf);
            CHECK(std::fabs(tr_m - tr) > 1e-3 && std::fabs(inf_m - inf) > 1e-3);
            CHECK(std::fabs(tr_m - inf_m) < 2e-5 * std::max(1.0, inf_m));
        }
    }
    printf("  PASS\n");
}

// slope of the loss along the gradient direction of a group of tensors == |g| (see tests/test-deepseek4-train.cpp)
static void test_gradients_match_finite_diff_t(const char * label, bool shared, const char ** targets, int n_targets, int min_tensors) {
    printf("gradients_match_finite_diff (%s)\n", label);
    if (const char * only = getenv("GRANITE_TEST_TARGETS")) { static const char * one[1]; one[0] = only; targets = one; n_targets = 1; min_tensors = 0; }   // debugging: one target substring
    fixture_opts fo; fo.shared = shared;
    llama_model * m = load(path_for(shared ? "fd-shared" : "fd", fo));
    const auto tok = make_tokens(N_TRAIN + 1, VOCAB);
    llama_adapter_lora * a = make_adapter(m, 4, 0.05f, targets, n_targets);
    llama_context * ctx = make_ctx(m);
    test_set_adapter_lora(ctx, a, 1.0f);
    pars_t pars = { 1.0f, 0.0f };   // x <- x - 1.0 * grad: the parameter delta IS the gradient
    llama_opt_init(ctx, m, opt_params(&pars, GGML_OPT_OPTIMIZER_TYPE_SGD));
    ggml_opt_dataset_t ds = make_dataset(tok);

    std::vector<std::pair<std::string, ggml_tensor *>> params;
    for (auto & kv : a->ab_map) { params.push_back({ kv.first + ".A", kv.second.a }); params.push_back({ kv.first + ".B", kv.second.b }); }
    std::sort(params.begin(), params.end(), [](auto & x, auto & y) { return x.first < y.first; });
    std::vector<std::vector<float>> p0;
    for (auto & p : params) p0.push_back(get_f32(p.second));

    const double L0 = eval_loss(ctx, ds);
    train_step(ctx, ds);
    std::vector<std::vector<float>> grad(params.size());
    for (size_t i = 0; i < params.size(); ++i) {
        const auto p1 = get_f32(params[i].second);
        grad[i].resize(p1.size());
        for (size_t j = 0; j < p1.size(); ++j) grad[i][j] = p0[i][j] - p1[j];
        set_f32(params[i].second, p0[i]);
    }
    CHECK(std::fabs(eval_loss(ctx, ds) - L0) < 1e-6);   // restored

    const int K = 8;
    const double span = getenv("GRANITE_TEST_SPAN") ? atof(getenv("GRANITE_TEST_SPAN")) : 0.01;
    auto norm_of = [&](const std::vector<size_t> & idx) { double gn = 0; for (size_t i : idx) for (float x : grad[i]) gn += (double) x * x; return std::sqrt(gn); };
    // The route is discrete (top-k): a step that flips a selection makes the loss jump. The span is small enough that the routing of the 24 tokens does not change; the check
    // also bails out loudly when it does (loss jump) instead of fitting through it.
    auto fit_slope = [&](const std::vector<size_t> & idx, double gn) {
        double sxy = 0, sxx = 0;
        for (int k = -K; k <= K; ++k) {
            const double sk = span * k / K;
            for (size_t i : idx) {
                std::vector<float> v(p0[i]);
                for (size_t j = 0; j < v.size(); ++j) v[j] = (float) (p0[i][j] + sk * grad[i][j] / gn);
                set_f32(params[i].second, v);
            }
            sxy += sk * (eval_loss(ctx, ds) - L0); sxx += sk * sk;
        }
        for (size_t i : idx) set_f32(params[i].second, p0[i]);
        return sxy / sxx;
    };
    int n_bad = 0, n_dead = 0;
    std::map<std::string, std::vector<size_t>> groups;
    std::vector<size_t> all;
    for (size_t i = 0; i < params.size(); ++i) {
        const std::string & nm = params[i].first;
        const double gi = norm_of({ i });
        // the B of a pair is the one with a gradient from step 0 even with A random; both are random here, so every tensor must have one
        printf("  %-40s |grad| %.3e\n", nm.c_str(), gi);
        if (gi == 0.0) { printf("    <-- DEAD: no gradient reaches this adapter tensor\n"); ++n_dead; }
        const size_t d1 = nm.find('.'), d2 = nm.find('.', d1 + 1);
        const std::string tgt = nm.substr(d2 + 1, nm.find('.', d2 + 1) - d2 - 1);   // attn_q / ffn_gate_exps / ...
        groups[tgt].push_back(i);
        all.push_back(i);
    }
    groups["ALL"] = all;
    double worst = 0;
    for (auto & kv : groups) {
        const double gn = norm_of(kv.second);
        if (gn < 1e-5) { printf("  group %-14s |grad| %.2e  <-- BAD (no gradient)\n", kv.first.c_str(), gn); ++n_bad; continue; }
        const double fd = fit_slope(kv.second, gn);
        const double rel = std::fabs(fd - gn) / gn;
        worst = std::max(worst, rel);
        // measured on CPU: worst group 2.2e-2 (the router, a small signal); the float32 loss floor and the discrete routing set it. On a GPU backend the loss itself is noisier
        // (TF32-class matmuls and top-k ties: worst group 0.19 with the shared expert, while the analytic group norms equal the CPU ones to 3 digits) and a slope fit cannot see
        // a subtle kernel fault there. The GPU bar only catches a dead or order-of-magnitude-wrong gradient; the kernel-level checks are
        // tests/test-mul-mat-broadcast-grad.cpp (MULMAT_GRAD_GPU=1, the V-cache case is the one that found the CUDA ACC fault) and the CPU-vs-CUDA loss parity of the real run.
        const bool bad = rel > (getenv("GRANITE_TEST_NGL") && atoi(getenv("GRANITE_TEST_NGL")) > 0 ? 0.30 : 0.04);
        n_bad += bad;
        printf("  group %-14s |grad| %.3e  fd-slope %.3e  rel err %.2e%s\n", kv.first.c_str(), gn, fd, rel, bad ? "  <-- BAD" : "");
    }
    printf("  %zu tensors in %zu groups, worst group rel err %.3e\n", params.size(), groups.size(), worst);
    CHECK((int) params.size() >= min_tensors);
    CHECK(n_dead == 0);
    CHECK(n_bad == 0);
    ggml_opt_dataset_free(ds);
    llama_opt_cleanup(ctx);
    llama_free(ctx);
    m->loras.erase(a); delete a;
    llama_model_free(m);
    printf("  PASS\n");
}
static void test_gradients_match_finite_diff() {
    test_gradients_match_finite_diff_t("attention + routed experts + router, plain MoE", false, ALL_TARGETS, NT(ALL_TARGETS), 2 * N_LAYER * 8);
    test_gradients_match_finite_diff_t("attention + routed experts + router + shared expert", true, ALL_TARGETS, NT(ALL_TARGETS), 2 * N_LAYER * 11);
}

// the routed expert tensors THEMSELVES as parameters under the real trainer (full fine-tune smoke): mul_mat_id's src0 backward
static void test_expert_weights_train() {
    printf("expert_weights_train\n");
    const auto tok = make_tokens(N_TRAIN + 1, VOCAB);
    fixture_opts fo;
    const std::string path = path_for("full", fo);
    struct out { std::vector<double> loss; std::vector<std::vector<float>> before, after; std::vector<std::string> names; int n_param_exps = 0; };
    auto run = [&](float lr) {
        out o;
        llama_model * m = load(path);
        llama_context * ctx = make_ctx(m);
        pars_t pars = { lr, 0.0f };
        llama_opt_init(ctx, m, opt_params(&pars, GGML_OPT_OPTIMIZER_TYPE_ADAMW, /*lora=*/ false));
        std::vector<ggml_tensor *> ts;
        for (const auto & kv : llama_internal_get_tensor_map(m)) {
            if (kv.first.find("_exps.weight") != std::string::npos) {
                o.n_param_exps += (kv.second->flags & GGML_TENSOR_FLAG_PARAM) != 0;
                ts.push_back(kv.second); o.names.push_back(kv.first);
            }
        }
        for (auto * t : ts) o.before.push_back(get_f32(t));
        ggml_opt_dataset_t ds = make_dataset(tok);
        for (int s = 0; s < 20; ++s) o.loss.push_back(train_step(ctx, ds));
        for (auto * t : ts) o.after.push_back(get_f32(t));
        ggml_opt_dataset_free(ds);
        llama_opt_cleanup(ctx);
        llama_free(ctx);
        llama_model_free(m);
        return o;
    };
    const out tr = run(1e-2f);
    const out ctl = run(1e-12f);
    double moved = 0, ctl_moved = 0;
    int n_changed = 0;
    for (size_t i = 0; i < tr.before.size(); ++i) {
        // per expert slice of [n_embd * n_ff] elements: which experts moved
        const size_t per = tr.before[i].size() / N_EXPERT;
        for (int e = 0; e < N_EXPERT; ++e) {
            double d = 0;
            for (size_t j = 0; j < per; ++j) d = std::max(d, (double) std::fabs(tr.after[i][e * per + j] - tr.before[i][e * per + j]));
            moved = std::max(moved, d);
            n_changed += d > 1e-6;
        }
        for (size_t j = 0; j < tr.before[i].size(); ++j) ctl_moved = std::max(ctl_moved, (double) std::fabs(ctl.after[i][j] - ctl.before[i][j]));
    }
    printf("  expert tensors marked as parameters: %d of %zu; (tensor, expert) slices that moved: %d of %zu; max move %.3e; control max move %.3e\n", tr.n_param_exps, tr.names.size(), n_changed, tr.names.size() * N_EXPERT, moved, ctl_moved);
    printf("  loss %.5f -> %.5f (control %.5f -> %.5f)\n", tr.loss.front(), tr.loss.back(), ctl.loss.front(), ctl.loss.back());
    CHECK(tr.n_param_exps == (int) tr.names.size() && tr.names.size() == 3 * N_LAYER);
    CHECK(n_changed >= (int) tr.names.size() * 2);   // 24 tokens x top-2 of 4 experts: several experts per tensor see tokens
    CHECK(moved > 1e-4);
    CHECK(ctl_moved < 1e-6);
    CHECK(tr.loss.back() < tr.loss.front() * 0.9);
    CHECK(std::fabs(ctl.loss.back() - ctl.loss.front()) < 1e-4);
    printf("  PASS\n");
}

static void test_loss_decreases_t(const char * label, bool shared, const char ** targets, int n_targets) {
    printf("loss_decreases_20_steps (%s)\n", label);
    fixture_opts fo; fo.shared = shared;
    llama_model * m = load(path_for(shared ? "dec-shared" : "dec", fo));
    const auto tok = make_tokens(N_TRAIN + 1, VOCAB);
    double first = 0, last = 0, ctl_first = 0, ctl_last = 0;
    for (int control = 0; control < 2; ++control) {
        llama_adapter_lora * a = make_adapter(m, 4, 0.02f, targets, n_targets);
        llama_context * ctx = make_ctx(m);
        test_set_adapter_lora(ctx, a, 1.0f);
        pars_t pars = { control ? 1e-12f : 6e-2f, 0.0f };   // lr 0 is refused by the optimizer (alpha > 0): an lr this small is the frozen-adapter control
        llama_opt_init(ctx, m, opt_params(&pars, GGML_OPT_OPTIMIZER_TYPE_ADAMW));
        ggml_opt_dataset_t ds = make_dataset(tok);
        double l0 = 0, l = 0;
        for (int step = 0; step < 20; ++step) {
            l = train_step(ctx, ds);
            if (step == 0) l0 = l;
            if (step % 5 == 0 || step == 19) printf("  %s step %2d loss %.5f\n", control ? "control" : "train  ", step, l);
        }
        (control ? ctl_first : first) = l0;
        (control ? ctl_last : last) = l;
        ggml_opt_dataset_free(ds);
        llama_opt_cleanup(ctx);
        llama_free(ctx);
        m->loras.erase(a); delete a;
    }
    printf("  train: %.5f -> %.5f   control: %.5f -> %.5f\n", first, last, ctl_first, ctl_last);
    CHECK(std::isfinite(last));
    CHECK(last < first * 0.95);   // measured 4.578 -> 4.219 (-7.8 %) at lr 6e-2: a random tiny model with a ln(96) loss floor learns slowly; the control moves by < 1e-4
    CHECK(std::fabs(ctl_last - ctl_first) < 1e-4);
    llama_model_free(m);
    printf("  PASS\n");
}
static void test_loss_decreases() {
    test_loss_decreases_t("attention + routed experts + router", false, ALL_TARGETS, NT(ALL_TARGETS));
    test_loss_decreases_t("routed experts only", false, EXPERT_TARGETS, NT(EXPERT_TARGETS));
    test_loss_decreases_t("attention + routed experts + router + shared expert", true, ALL_TARGETS, NT(ALL_TARGETS));
}

int main() {
    ggml_log_set(quiet_log, nullptr);
    llama_backend_init();
    ggml_log_set(quiet_log, nullptr);
    llama_log_set(quiet_log, nullptr);
    if (const char * dump = getenv("GRANITE_TEST_DUMP")) {   // a fixture with a text vocabulary for the llama-finetune CLI runs (docs/multi-gpu-training.md)
        fixture_opts fo; fo.shared = getenv("SHARED") != nullptr;
        write_tiny_granitemoe(dump, fo, true);
        printf("wrote %s\n", dump);
        return 0;
    }
    g_dir = std::string(getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp") + "/granitemoe-train-" + std::to_string((long) getpid());
    CHECK(system(("mkdir -p " + g_dir).c_str()) == 0);
    const char * only = getenv("GRANITE_TEST_ONLY");
    auto run = [&](const char * name, void (*fn)()) { if (!only || strstr(name, only)) fn(); };
    run("gate", test_gate);
    run("matches_independent_reference", test_reference);
    run("router_gradient_reaches_router", test_router_gradient);
    run("train_forward_equals_inference", test_forward_equals_inference);
    run("gradients_match_finite_diff", test_gradients_match_finite_diff);
    run("expert_weights_train", test_expert_weights_train);
    run("loss_decreases_20_steps", test_loss_decreases);
    CHECK(system(("rm -rf " + g_dir).c_str()) == 0);
    printf("ALL PASS\n");
    return 0;
}
