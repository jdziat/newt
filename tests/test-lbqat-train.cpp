// Native LittleBit QAT on a whole (tiny) model: the model graph, the trainer, checkpoint / resume, export (plan P6c).
//
// A tiny qwen3 (3 layers, GQA, tied head) is written as a dense F32 GGUF with random weights. Latents are made here (random Dual-SVID-like
// factors: random latents and scales, not an SVD: the trainer does not care where they come from).
//   [1] teacher graph == llama_decode logits of the same dense GGUF (the Qwen3 graph of src/llama-lbqat-model.h is the library's)
//   [2] export parity: student forward (native graph, F16-rounded scales) == the exported LittleBit GGUF through the unchanged loader
//   [3] training: the loss falls over 40 steps, every gradient reaches every factor and scale, the dense weights do not change
//   [4] accumulation: batch 2 of one repeated sequence == batch 1 of that sequence (same parameters after the step)
//   [5] save / resume at step 5 == the uninterrupted 10 steps (parameters and optimizer state, byte-compared), AdamW and MeqMuon
//   [6] controls (each must FAIL the comparison it guards): a flipped sign changes the export parity, a different seed changes the data order
#include "llama.h"
#include "../src/llama-lbqat-train.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); g_fail++; } } while (0)
static int g_fail = 0;
static bool g_gpu = false;          // LB_TEST_BACKEND=CUDA0: the graphs run on that device (TF32 / F16 K,V: looser tolerances, see tol())
static double tol(double cpu) { return g_gpu ? cpu*300 : cpu; }

static const int N_EMBD = 64, N_HEAD = 4, N_HEAD_KV = 2, HEAD_DIM = 32, N_FF = 96, N_LAYER = 3, N_VOCAB = 50, SEQ = 24;

static std::vector<int64_t> ne_of(const std::string & n) {
    if (n == "token_embd.weight") return { N_EMBD, N_VOCAB };
    if (n.find("q_norm") != std::string::npos || n.find("k_norm") != std::string::npos) return { HEAD_DIM };
    if (n.find("norm") != std::string::npos) return { N_EMBD };
    for (int k = 0; k < LBQ_N_LIN; ++k) if (n.find(lbq_lin_names[k]) != std::string::npos) {
        lbq_hparams h; h.n_embd = N_EMBD; h.n_head = N_HEAD; h.n_head_kv = N_HEAD_KV; h.head_dim = HEAD_DIM; h.n_ff = N_FF;
        return { h.d_in(k), h.d_out(k) };
    }
    return { N_EMBD };
}

static std::string write_dense(const char * name, uint32_t seed) {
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
    ggml_context * ctx = ggml_init({ 64u*1024*1024, nullptr, false });
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<std::string> names = { "token_embd.weight", "output_norm.weight" };
    for (int il = 0; il < N_LAYER; ++il) {
        for (const char * n : { "attn_norm", "attn_q_norm", "attn_k_norm", "ffn_norm" }) names.push_back(lbq_tn(il, n));
        for (int k = 0; k < LBQ_N_LIN; ++k) names.push_back(lbq_tn(il, lbq_lin_names[k]));
    }
    for (const std::string & n : names) {
        std::vector<int64_t> ne = ne_of(n);
        ggml_tensor * t = ggml_new_tensor(ctx, GGML_TYPE_F32, (int) ne.size(), ne.data());
        ggml_set_name(t, n.c_str());
        float * d = (float *) t->data;
        const bool norm = n.find("norm") != std::string::npos;
        const float s = norm ? 0.0f : (n == "token_embd.weight" ? 0.5f : 1.0f/std::sqrt((float) ne[0]));
        for (int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = norm ? 1.0f + 0.1f*nd(rng) : s*nd(rng);
        gguf_add_tensor(g, t);
    }
    const std::string path = std::string("/tmp/") + name;
    if (!gguf_write_to_file(g, path.c_str(), false)) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(2); }
    gguf_free(g); ggml_free(ctx);
    return path;
}

// random latents GGUF at ranks 8 / 6 (primary / residual) with F32 scales around the size that keeps the activations O(1)
static std::string write_latents(const char * name, uint32_t seed, bool residual = true) {
    gguf_context * g = gguf_init_empty();
    ggml_context * ctx = ggml_init({ 64u*1024*1024, nullptr, false });
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    lbq_hparams h; h.n_embd = N_EMBD; h.n_head = N_HEAD; h.n_head_kv = N_HEAD_KV; h.head_dim = HEAD_DIM; h.n_ff = N_FF;
    for (int il = 0; il < N_LAYER; ++il) for (int k = 0; k < LBQ_N_LIN; ++k) for (int p = 0; p < (residual ? 2 : 1); ++p) {
        const int64_t r = p ? 6 : 8, d_out = h.d_out(k), d_in = h.d_in(k);
        const char * pn = p ? "res" : "pri";
        struct { const char * w; int64_t a, b; float sd; float mean; } spec[5] = {
            { "u", r, d_out, 1.0f, 0.0f }, { "v", r, d_in, 1.0f, 0.0f }, { "h", d_out, 1, 0.1f, 1.0f }, { "g", d_in, 1, 0.1f, 1.0f }, { "l", r, 1, 0.02f, 0.15f } };
        for (auto & s : spec) {
            ggml_tensor * t = s.b > 1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.a, s.b) : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, s.a);
            ggml_set_name(t, lbq_pname(il, k, pn, s.w).c_str());
            float * d = (float *) t->data;
            for (int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = s.mean + s.sd*nd(rng);
            gguf_add_tensor(g, t);
        }
    }
    gguf_set_val_f32(g, "lbqat.bpw", 1.0f);
    const std::string path = std::string("/tmp/") + name;
    if (!gguf_write_to_file(g, path.c_str(), false)) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(2); }
    gguf_free(g); ggml_free(ctx);
    return path;
}

static std::vector<int32_t> make_ids(uint32_t seed, size_t n) {
    std::mt19937 rng(seed); std::vector<int32_t> v(n);
    // a learnable stream: a short repeating pattern with noise, so the loss can fall
    for (size_t i = 0; i < n; ++i) v[i] = (rng() % 8 == 0) ? (int32_t) (rng() % N_VOCAB) : (int32_t) ((i*7 + 3) % N_VOCAB);
    return v;
}

static std::vector<float> get(const ggml_tensor * t) { return lbq_tensor_f32(t); }

static double max_rel(const std::vector<float> & a, const std::vector<float> & b) {
    double mx = 0, md = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;   // NaN must fail a comparison, not pass it
        mx = std::max(mx, (double) std::fabs(b[i])); md = std::max(md, (double) std::fabs(a[i] - b[i]));
    }
    return md/std::max(mx, 1e-30);
}

// [0] flash attention backward vs plain softmax attention, same inputs. The reference is the softmax attention on the CPU backend (autodiff of
// mul_mat / soft_max_ext, no fused kernel); the flash kernel and the softmax graph on the tested backend are both compared with it.
// Gradients of q, k, v for MHA and GQA.
static std::vector<std::vector<float>> attention_grads(ggml_backend_t be, int variant, int n_head, int n_head_kv, bool kv_f16, int D, int T) {
    ggml_context * pc = ggml_init({ 16*ggml_tensor_overhead(), nullptr, true });
    ggml_tensor * q = ggml_new_tensor_3d(pc, GGML_TYPE_F32, D, n_head, T), * k = ggml_new_tensor_3d(pc, GGML_TYPE_F32, D, n_head_kv, T), * v = ggml_new_tensor_3d(pc, GGML_TYPE_F32, D, n_head_kv, T);
    ggml_tensor * w = ggml_new_tensor_2d(pc, GGML_TYPE_F32, D*n_head, T);   // a random weighting of the output: loss = sum(out * w)
    ggml_set_name(q, "q"); ggml_set_name(k, "k"); ggml_set_name(v, "v"); ggml_set_name(w, "w");
    ggml_backend_buffer_t pb = ggml_backend_alloc_ctx_tensors(pc, be);
    std::mt19937 rng(5); std::normal_distribution<float> nd(0.f, 1.f);
    for (ggml_tensor * t : { q, k, v, w }) { std::vector<float> d(ggml_nelements(t)); for (auto & x : d) x = nd(rng); ggml_backend_tensor_set(t, d.data(), 0, d.size()*4); }
    const size_t nodes = 1024;
    ggml_context * x = ggml_init({ nodes*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(nodes, true) + 4096, nullptr, true });
    ggml_tensor * dummy = ggml_new_tensor_1d(x, GGML_TYPE_F32, 1); ggml_set_input(dummy);
    for (ggml_tensor * t : { q, k, v }) ggml_set_param(t);
    int64_t rows; std::vector<ggml_fp16_t> md = lbq_causal_mask(T, &rows);
    ggml_tensor * mask = ggml_new_tensor_2d(x, GGML_TYPE_F16, T, rows); ggml_set_input(mask);
    ggml_tensor * qp = ggml_permute(x, q, 0, 2, 1, 3), * kp = ggml_permute(x, k, 0, 2, 1, 3), * vp = ggml_permute(x, v, 0, 2, 1, 3);
    if (kv_f16 && variant == 0) { kp = ggml_cast(x, kp, GGML_TYPE_F16); vp = ggml_cast(x, vp, GGML_TYPE_F16); }
    ggml_tensor * a;
    if (variant == 0) { a = ggml_flash_attn_ext(x, qp, kp, vp, mask, 1.0f/std::sqrt((float) D), 0.0f, 0.0f); ggml_prec_set_acc(a, GGML_PREC_F32); }
    else {
        ggml_tensor * kq = ggml_soft_max_ext(x, ggml_mul_mat(x, kp, qp), mask, 1.0f/std::sqrt((float) D), 0.0f);
        a = ggml_cont(x, ggml_permute(x, ggml_mul_mat(x, ggml_cont(x, ggml_permute(x, vp, 1, 0, 2, 3)), kq), 0, 2, 1, 3));
    }
    ggml_tensor * out = ggml_sum(x, ggml_mul(x, ggml_reshape_2d(x, a, D*n_head, T), w));
    ggml_set_output(out);
    ggml_cgraph * gf = ggml_new_graph_custom(x, nodes, true);
    ggml_build_forward_expand(gf, out);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    std::vector<ggml_backend_t> bs = { be }; if (!ggml_backend_is_cpu(be)) bs.push_back(cpu);
    ggml_backend_sched_t sched = ggml_backend_sched_new(bs.data(), nullptr, (int) bs.size(), nodes, false, true);
    ggml_opt_params op = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_SUM);
    op.get_opt_pars = [](void *) { ggml_opt_optimizer_params p = ggml_opt_get_default_optimizer_params(nullptr); p.adamw.alpha = 1e-30f; return p; };
    ggml_opt_context_t opt = ggml_opt_init(op);
    ggml_opt_set_reuse_graphs(opt, true);
    ggml_opt_prepare_alloc(opt, x, gf, dummy, out);
    ggml_opt_alloc(opt, true);
    ggml_backend_tensor_set(mask, md.data(), 0, md.size()*sizeof(ggml_fp16_t));
    ggml_opt_result_t res = ggml_opt_result_init();
    ggml_opt_eval(opt, res);
    std::vector<std::vector<float>> grads;
    for (ggml_tensor * t : { q, k, v }) { std::vector<float> g(ggml_nelements(t)); ggml_backend_tensor_get(ggml_opt_grad_acc(opt, t), g.data(), 0, g.size()*4); grads.push_back(g); }
    ggml_opt_result_free(res); ggml_opt_free(opt); ggml_backend_sched_free(sched); ggml_backend_free(cpu); ggml_free(x);
    ggml_backend_buffer_free(pb); ggml_free(pc);
    return grads;
}

static void test_attention_backward(ggml_backend_t be, int n_head, int n_head_kv, bool kv_f16, double tol, int D = 32, int T = 24) {
    ggml_backend_t cpu = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(cpu, 4);
    const auto ref = attention_grads(cpu, 1, n_head, n_head_kv, false, D, T);
    for (int variant = 0; variant < 2; ++variant) {
        const auto g = attention_grads(be, variant, n_head, n_head_kv, kv_f16, D, T);
        for (int i = 0; i < 3; ++i) {
            double n0 = 0; for (float v : g[i]) n0 += (double) v*v;
            const double d = max_rel(g[i], ref[i]);
            const char * nm = i == 0 ? "q" : i == 1 ? "k" : "v";
            printf("    heads %d/%d D %d T %d kv %s: d%s %s vs softmax-on-CPU %.2e\n", n_head, n_head_kv, D, T, kv_f16 ? "f16" : "f32", nm, variant ? "softmax" : "flash  ", d);
            if (!(g_gpu && variant == 0 && D >= 64)) CHECK(n0 > 0, "d%s of the %s is exactly zero: the comparison is vacuous", nm, variant ? "softmax graph" : "flash attention");
            if (!(g_gpu && variant == 0 && D >= 64)) CHECK(d < tol, "d%s of the %s differs from the reference (%d heads over %d, head %d, T %d, kv f16 %d): %.3e", nm, variant ? "softmax graph" : "flash attention", n_head, n_head_kv, D, T, (int) kv_f16, d);
        }
    }
    ggml_backend_free(cpu);
}

struct env {
    ggml_backend_t be;
    std::vector<ggml_backend_t> bks;
    std::unique_ptr<lbq_model_file> mf;
    lbq_dense dense;
    explicit env(const std::string & dense_path) {
        ggml_backend_load_all();
        be = nullptr;
        if (const char * want = getenv("LB_TEST_BACKEND")) {
            if (ggml_backend_dev_t d = ggml_backend_dev_by_name(want)) be = ggml_backend_dev_init(d, nullptr);
            if (!be) { fprintf(stderr, "backend %s not available\n", want); exit(2); }
            g_gpu = true;
        } else {
            be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
            ggml_backend_cpu_set_n_threads(be, 4);
        }
        bks = { be };
        if (g_gpu) { ggml_backend_t c = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(c, 4); bks.push_back(c); }
        mf = lbq_load_model(dense_path, be);
        dense = lbq_bind_dense(mf->g, mf->ctx);
    }
    ~env() { mf.reset(); for (size_t i = 1; i < bks.size(); ++i) ggml_backend_free(bks[i]); ggml_backend_free(be); }
};

// library logits of a GGUF for the first SEQ ids
static std::vector<float> library_logits(const std::string & path, const std::vector<int32_t> & ids) {
    llama_model_params mp = llama_model_default_params(); mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.n_gpu_layers = g_gpu ? -1 : 0;
    llama_model * m = llama_model_load_from_file(path.c_str(), mp);
    if (!m) { fprintf(stderr, "cannot load %s\n", path.c_str()); exit(2); }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_seq_max = 1; cp.n_threads = 4; cp.n_threads_batch = 4;
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * c = llama_init_from_model(m, cp);
    std::vector<llama_token> tok(ids.begin(), ids.begin() + SEQ); std::vector<llama_pos> pos(SEQ); std::vector<int32_t> ns(SEQ, 1);
    std::vector<llama_seq_id> seq(SEQ, 0); std::vector<llama_seq_id *> sp(SEQ); std::vector<int8_t> lg(SEQ, 1);
    for (int i = 0; i < SEQ; ++i) { pos[i] = i; sp[i] = &seq[i]; }
    llama_batch b = { SEQ, tok.data(), nullptr, pos.data(), ns.data(), sp.data(), lg.data() };
    if (llama_decode(c, b) != 0) { fprintf(stderr, "decode failed\n"); exit(2); }
    std::vector<float> out((size_t) SEQ*N_VOCAB);
    for (int i = 0; i < SEQ; ++i) memcpy(&out[(size_t) i*N_VOCAB], llama_get_logits_ith(c, i), N_VOCAB*4);
    llama_free(c); llama_model_free(m);
    return out;
}

// logits of the native graph (teacher when st == null) for the first SEQ ids
static std::vector<float> native_logits(env & e, const lbq_student * st, const std::vector<int32_t> & ids) {
    const size_t nodes = 16384;
    ggml_context * x = ggml_init({ nodes*ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false) + 4096, nullptr, true });
    ggml_tensor * tok = ggml_new_tensor_1d(x, GGML_TYPE_I32, SEQ); ggml_set_input(tok);
    ggml_tensor * pos = ggml_new_tensor_1d(x, GGML_TYPE_I32, SEQ); ggml_set_input(pos);
    int64_t rows; std::vector<ggml_fp16_t> md = lbq_causal_mask(SEQ, &rows);
    ggml_tensor * mask = ggml_new_tensor_2d(x, GGML_TYPE_F16, SEQ, rows); ggml_set_input(mask);
    lbq_graph_in in = { tok, pos, mask };
    lbq_graph_out o = lbq_forward(x, e.dense, in, [&](int il, int w, ggml_tensor * h) {
        if (st) return llama_lb_linear_train(x, st->path[il][w], h, 100.0f, true);
        ggml_tensor * y = ggml_mul_mat(x, e.dense.layer[il].lin[w], h); ggml_prec_set_acc(y, GGML_PREC_F32); return y;
    }, false, false);
    ggml_set_output(o.logits);
    ggml_cgraph * gf = ggml_new_graph_custom(x, nodes, false);
    ggml_build_forward_expand(gf, o.logits);
    std::vector<ggml_backend_buffer_type_t> bufts;
    for (auto b : e.bks) bufts.push_back(ggml_backend_get_default_buffer_type(b));
    ggml_backend_sched_t ga = ggml_backend_sched_new(e.bks.data(), bufts.data(), (int) e.bks.size(), nodes, false, false);
    ggml_backend_sched_alloc_graph(ga, gf);
    std::vector<int32_t> pd(SEQ); for (int i = 0; i < SEQ; ++i) pd[i] = i;
    ggml_backend_tensor_set(tok, ids.data(), 0, SEQ*4); ggml_backend_tensor_set(pos, pd.data(), 0, SEQ*4);
    ggml_backend_tensor_set(mask, md.data(), 0, md.size()*2);
    ggml_backend_sched_graph_compute(ga, gf);
    std::vector<float> out((size_t) SEQ*N_VOCAB);
    ggml_backend_tensor_get(o.logits, out.data(), 0, out.size()*4);
    ggml_backend_sched_free(ga); ggml_free(x);
    return out;
}

static std::map<std::string, std::vector<float>> snapshot(const lbq_student & st) {
    std::map<std::string, std::vector<float>> m;
    for (ggml_tensor * p : st.params) m[p->name] = get(p);
    return m;
}

static lbq_train_opts base_opts(const std::string & out, int64_t steps) {
    lbq_train_opts o; o.steps = steps; o.log_every = 1000; o.eval_every = 1000000; o.save_every = 0; o.lr = 2e-3f; o.matrix_lr = 2e-3f;
    o.warmup = 0.1f; o.clip = 1.0f; o.seed = 3; o.out_dir = out; o.quiet = true; o.val_seqs = 2;
    return o;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);   // a hang or abort must not swallow the section markers
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 0);   // graph capture of the training step aborts on the RTX PRO 6000; see tools/lbqat/main.cpp
    const std::string dense_path = write_dense("lbqt-dense.gguf", 21);
    const std::string lat_path = write_latents("lbqt-latents.gguf", 5);
    const std::vector<int32_t> ids = make_ids(9, 4096), vids = make_ids(10, 512);
    env e(dense_path);
    lbq_cfg cfg; cfg.seq = SEQ; cfg.accum = 1; cfg.exact_f32 = true; cfg.kv_f16 = false; cfg.softmax_attn = g_gpu;   // head size 32: F32 K/V on every backend

    if (getenv("LBQ_ATTN_SWEEP")) {   // exploration: which shapes does the flash backward of this backend get right? (never fails)
        const int hs[][2] = { {8, 8}, {16, 8}, {16, 16}, {4, 1} };
        for (auto & h : hs) for (int D : { 64, 128 }) for (int T : { 64, 256 }) for (int f16 : { 0, 1 }) {
            ggml_backend_t cpu = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(cpu, 8);
            const auto ref = attention_grads(cpu, 1, h[0], h[1], false, D, T);
            const auto g = attention_grads(e.be, 0, h[0], h[1], f16, D, T);
            printf("sweep heads %2d/%2d D %3d T %3d kv %s: dq %.1e dk %.1e dv %.1e\n", h[0], h[1], D, T, f16 ? "f16" : "f32", max_rel(g[0], ref[0]), max_rel(g[1], ref[1]), max_rel(g[2], ref[2]));
            ggml_backend_free(cpu);
        }
        return 0;
    }
    printf("[0] flash attention backward vs softmax attention\n");
    test_attention_backward(e.be, 4, 4, false, g_gpu ? 5e-3 : 1e-4);
    test_attention_backward(e.be, 4, 2, false, g_gpu ? 5e-3 : 1e-4);
    if (g_gpu) { test_attention_backward(e.be, 16, 8, true, 5e-3, 128, 256); test_attention_backward(e.be, 16, 8, false, 5e-3, 128, 256); test_attention_backward(e.be, 16, 8, true, 5e-3, 128, 24); }   // the Qwen3-0.6B shape: 16 heads over 8, head 128, F16 and F32 K/V

    // [1] teacher graph vs the library
    printf("[1] teacher graph vs llama_decode\n");
    {
        const std::vector<float> a = native_logits(e, nullptr, ids), b = library_logits(dense_path, ids);
        const double d = max_rel(a, b);
        printf("    max |native - library| / max |logit| = %.2e\n", d);
        CHECK(d < tol(1e-5), "teacher graph differs from the library: %.3e", d);
        double mx = 0; for (float v : b) mx = std::max(mx, (double) std::fabs(v));
        CHECK(mx > 0.05, "the logits are all ~0 (vacuous)");
        // control: the library with another weight seed must differ by far more
        const std::string other = write_dense("lbqt-dense2.gguf", 22);
        CHECK(max_rel(a, library_logits(other, ids)) > 20*d + 1e-3, "control: another model gives the same logits");
    }

    // [2] export parity
    printf("[2] export through the unchanged loader vs the native student graph\n");
    {
        auto st = lbq_load_student(lat_path, e.dense.hp, e.be);
        // the exported file rounds the scales to F16: the same rounding in the native graph, so that only the graph is compared
        for (ggml_tensor * p : st->params) if (lbq_student::is_scale(p)) { auto v = get(p); for (auto & x : v) x = lbq_f16r(x); ggml_backend_tensor_set(p, v.data(), 0, v.size()*4); }
        const std::string out = "/tmp/lbqt-export.gguf";
        lbq_export(dense_path, *st, e.dense.hp, out);
        const std::vector<float> a = native_logits(e, st.get(), ids), b = library_logits(out, ids);
        const double d = max_rel(a, b);
        printf("    native student vs exported LittleBit GGUF: %.2e\n", d);
        CHECK(d < tol(2e-5), "export parity %.3e", d);
        // control: flip one latent sign before export
        std::vector<float> u = get(st->path[1][LBQ_UP][0].u); u[0] = u[0] >= 0 ? -1.0f : 1.0f;
        ggml_backend_tensor_set(st->path[1][LBQ_UP][0].u, u.data(), 0, u.size()*4);
        lbq_export(dense_path, *st, e.dense.hp, "/tmp/lbqt-export-flip.gguf");
        const double df = max_rel(a, library_logits("/tmp/lbqt-export-flip.gguf", ids));
        printf("    (control) one flipped sign: %.2e\n", df);
        CHECK(df > (g_gpu ? 5 : 20)*d, "control: a flipped sign is not seen (%.3e vs %.3e)", df, d);
    }

    // [3] training
    printf("[3] training: loss falls, gradients reach every factor, the dense model is untouched\n");
    {
        auto st = lbq_load_student(lat_path, e.dense.hp, e.be);
        auto teacher = lbq_make_teacher(e.dense, 16, e.be);
        const auto before = snapshot(*st);
        std::vector<std::vector<float>> dense_before;
        for (int il = 0; il < N_LAYER; ++il) for (int k = 0; k < LBQ_N_LIN; ++k) dense_before.push_back(get(e.dense.layer[il].lin[k]));
        const std::vector<float> emb_before = get(e.dense.tok_embd);
        lbq_train_opts o = base_opts("", 40);
        const auto rows = lbq_train(e.dense, teacher->dense, *st, cfg, o, ids, vids, e.be, 4);
        printf("    loss %.4g -> %.4g (kl %.4g mse %.4g)\n", rows.front().loss, rows.back().loss, rows.back().kl, rows.back().mse);
        CHECK(rows.size() == 40, "rows");
        CHECK(rows.back().loss < 0.8*rows.front().loss, "the loss did not fall: %.4g -> %.4g", rows.front().loss, rows.back().loss);
        const auto after = snapshot(*st);
        int moved = 0;
        for (auto & kv : before) { const double d = max_rel(after.at(kv.first), kv.second); if (d > 1e-6) ++moved; else CHECK(false, "parameter %s did not move", kv.first.c_str()); }
        CHECK(moved == (int) before.size(), "moved %d of %zu", moved, before.size());
        int i = 0;
        for (int il = 0; il < N_LAYER; ++il) for (int k = 0; k < LBQ_N_LIN; ++k) CHECK(get(e.dense.layer[il].lin[k]) == dense_before[i++], "teacher linear changed");
        CHECK(get(e.dense.tok_embd) == emb_before, "embedding changed");
    }

    // [3b] GSQ temperature annealing: k(step) log-ramps cleanly and training converges with accum > 1
    printf("[3b] GSQ temperature annealing\n");
    {
        const float k0 = llama_lb_gsq_k_at(0, 10, 8.0f, 48.0f);
        const float km = llama_lb_gsq_k_at(5, 10, 8.0f, 48.0f);
        const float k1 = llama_lb_gsq_k_at(9, 10, 8.0f, 48.0f);
        CHECK(std::fabs(k0 - 8.0f) < 1e-4f && km > k0 && km < k1 && std::fabs(k1 - 48.0f) < 1e-4f,
              "gsq_k_at out of range: %.3f, %.3f, %.3f", k0, km, k1);
        auto st = lbq_load_student(lat_path, e.dense.hp, e.be);
        auto teacher = lbq_make_teacher(e.dense, 16, e.be);
        lbq_cfg c = cfg; c.accum = 2;
        lbq_train_opts o = base_opts("", 6);
        o.gsq_anneal = true; o.gsq_k_start = 8.0f; o.gsq_k_end = 48.0f;
        const auto rows = lbq_train(e.dense, teacher->dense, *st, c, o, ids, {}, e.be, 4);
        CHECK(rows.size() == 6 && std::isfinite(rows.back().loss), "GSQ training produced non-finite loss");
        CHECK(rows.back().loss < rows.front().loss, "GSQ loss did not fall: %.4g -> %.4g", rows.front().loss, rows.back().loss);
        printf("    GSQ loss %.4g -> %.4g (k 8 -> 48)\n", rows.front().loss, rows.back().loss);
    }

    // [4] gradient accumulation: 2 copies of one sequence with accum 2 == that sequence with accum 1
    printf("[4] accumulation equals the single-sequence step\n");
    {
        std::vector<int32_t> rep(2*SEQ);
        for (int i = 0; i < SEQ; ++i) rep[i] = rep[SEQ + i] = ids[i];
        // n_seq = 2 identical rows: any visit order is the same sequence
        auto run = [&](int accum, const std::vector<int32_t> & data) {
            auto st = lbq_load_student(lat_path, e.dense.hp, e.be);
            auto teacher = lbq_make_teacher(e.dense, 16, e.be);
            lbq_cfg c = cfg; c.accum = accum;
            lbq_train_opts o = base_opts("", 1); o.optimizer = "meqmuon";
            lbq_train(e.dense, teacher->dense, *st, c, o, data, {}, e.be, 4);
            return snapshot(*st);
        };
        const auto a = run(1, std::vector<int32_t>(ids.begin(), ids.begin() + SEQ));
        const auto b = run(2, rep);
        double worst = 0;
        for (auto & kv : a) worst = std::max(worst, max_rel(b.at(kv.first), kv.second));
        printf("    worst parameter difference %.2e\n", worst);
        CHECK(worst < tol(2e-5), "accum 2 != accum 1: %.3e", worst);
        // control: a different second sequence changes the update
        std::vector<int32_t> rep2(rep); for (int i = 0; i < SEQ; ++i) rep2[SEQ + i] = ids[SEQ + i];
        double w2 = 0; const auto c = run(2, rep2);
        for (auto & kv : a) w2 = std::max(w2, max_rel(c.at(kv.first), kv.second));
        CHECK(w2 > 20*worst + 1e-6, "control: a different micro-batch gives the same step (%.3e)", w2);
    }

    // [5] save / resume
    printf("[5] checkpoint and resume at step 5 equal the uninterrupted 10 steps\n");
    for (const char * optn : { "adamw", "meqmuon" }) {
        const std::string dir = std::string("/tmp/lbqt-run-") + optn;
        if (system(("rm -rf " + dir + " && mkdir -p " + dir + "/a " + dir + "/b").c_str()) != 0) return 2;
        lbq_cfg c = cfg; c.accum = 2;
        auto teacher = lbq_make_teacher(e.dense, 16, e.be);
        lbq_train_opts o = base_opts(dir + "/a", 10); o.optimizer = optn;
        auto s1 = lbq_load_student(lat_path, e.dense.hp, e.be);
        lbq_train(e.dense, teacher->dense, *s1, c, o, ids, {}, e.be, 4);
        const auto full = snapshot(*s1);
        // first half
        lbq_train_opts h = base_opts(dir + "/b", 10); h.optimizer = optn; h.stop_at = 5;
        auto s2 = lbq_load_student(lat_path, e.dense.hp, e.be);
        lbq_train(e.dense, teacher->dense, *s2, c, h, ids, {}, e.be, 4);
        // second half from the checkpoint
        lbq_train_opts r = base_opts(dir + "/b", 10); r.optimizer = optn; r.resume = dir + "/b/ckpt.gguf";
        auto s3 = lbq_load_student(r.resume, e.dense.hp, e.be);
        lbq_train(e.dense, teacher->dense, *s3, c, r, ids, {}, e.be, 4);
        const auto res = snapshot(*s3);
        double worst = 0; for (auto & kv : full) worst = std::max(worst, max_rel(res.at(kv.first), kv.second));
        printf("    %s: resumed vs uninterrupted, worst parameter difference %.2e\n", optn, worst);
        CHECK(worst == 0.0 || (g_gpu && worst < 1e-5), "%s: resume differs from the uninterrupted run by %.3e", optn, worst);
        // the optimizer state files of the two runs hold the same bytes
        ggml_context * c1 = nullptr, * c2 = nullptr;
        gguf_context * g1 = gguf_init_from_file((dir + "/a/ckpt.gguf").c_str(), { false, &c1 });
        gguf_context * g2 = gguf_init_from_file((dir + "/b/ckpt.gguf").c_str(), { false, &c2 });
        CHECK(g1 && g2, "checkpoint files");
        int n_state = 0;
        if (g1 && g2) {
            CHECK(gguf_get_n_tensors(g1) == gguf_get_n_tensors(g2), "tensor count");
            for (int64_t i = 0; i < gguf_get_n_tensors(g1); ++i) {
                const char * nm = gguf_get_tensor_name(g1, i);
                ggml_tensor * t1 = ggml_get_tensor(c1, nm), * t2 = ggml_get_tensor(c2, nm);
                if (!t2 || ggml_nbytes(t1) != ggml_nbytes(t2) || (!g_gpu && memcmp(t1->data, t2->data, ggml_nbytes(t1)) != 0)) CHECK(false, "%s differs in %s", optn, nm);
                n_state += strncmp(nm, "opt/", 4) == 0;
            }
            CHECK(lbq_kv_i64(g2, "lbqat.step", -1) == 10 && lbq_kv_i64(g1, "lbqat.iter", -1) == lbq_kv_i64(g2, "lbqat.iter", -2), "step / iter");
        }
        CHECK(n_state > 0, "no optimizer state in the checkpoint");
        if (g1) gguf_free(g1); if (g2) gguf_free(g2); if (c1) ggml_free(c1); if (c2) ggml_free(c2);
        // control: another seed visits the data in another order, so the parameters differ
        lbq_train_opts d = base_opts("", 10); d.optimizer = optn; d.seed = 4;
        auto s4 = lbq_load_student(lat_path, e.dense.hp, e.be);
        lbq_train(e.dense, teacher->dense, *s4, c, d, ids, {}, e.be, 4);
        double w4 = 0; const auto o4 = snapshot(*s4);
        for (auto & kv : full) w4 = std::max(w4, max_rel(o4.at(kv.first), kv.second));
        CHECK(w4 > 1e-4, "control: another seed gives the same parameters (%.3e)", w4);
    }

    // [6] refusals
    printf("[6] refusals\n");
    {
        bool threw = false;
        try { auto s = lbq_load_student(lat_path, e.dense.hp, e.be); lbq_train_opts o = base_opts("", 2); o.optimizer = "sgd";
              auto t = lbq_make_teacher(e.dense, 16, e.be); lbq_train(e.dense, t->dense, *s, cfg, o, ids, {}, e.be, 4); } catch (const std::exception &) { threw = true; }
        CHECK(threw, "an optimizer that is not ported must be refused");
        threw = false;
        try { lbq_load_student("/tmp/lbqt-dense.gguf", e.dense.hp, e.be); } catch (const std::exception &) { threw = true; }
        CHECK(threw, "a dense GGUF is not latents");
    }
    if (argc <= 1) printf("[7] SKIPPED: no trace directory given (ci/run_lbqat_model_gate.py generates it)\n");
    // [7] the whole-model Python trace (scripts/littlebit/make_model_trace.py DIR): a tiny HF Qwen3 and 3 steps of qat.py's recipe
    if (argc > 1) {
        const std::string dir = argv[1];
        printf("[7] Python HF Qwen3 trace in %s: forward, 3 steps (accum 2, clip 1.0) with AdamW and MeqMuon\n", dir.c_str());
        env pe(dir + "/dense.gguf");
        ggml_context * tctx = nullptr;
        gguf_context * tg = gguf_init_from_file((dir + "/trace.gguf").c_str(), { false, &tctx });
        if (!tg) { fprintf(stderr, "no %s/trace.gguf\n", dir.c_str()); return 2; }
        auto tr = [&](const std::string & n) { ggml_tensor * t = ggml_get_tensor(tctx, n.c_str()); if (!t) { fprintf(stderr, "trace lacks %s\n", n.c_str()); exit(2); } return std::vector<float>((float *) t->data, (float *) t->data + ggml_nelements(t)); };
        const std::vector<int32_t> pids = lbq_read_npy_ids(dir + "/ids.npy");
        {   // forward at init: the student and the teacher logits of row 0
            auto st = lbq_load_student(dir + "/latents.gguf", pe.dense.hp, pe.be);
            std::vector<int32_t> r0(pids.begin(), pids.begin() + SEQ);
            const double ds = max_rel(native_logits(pe, st.get(), r0), tr("step0/logits")), dt = max_rel(native_logits(pe, nullptr, r0), tr("step0/teacher_logits"));
            printf("    forward at init vs HF: student %.2e, teacher %.2e\n", ds, dt);
            CHECK(ds < tol(1e-4) && dt < tol(1e-5), "forward differs from the HF reference: student %.3e teacher %.3e", ds, dt);
        }
        const std::vector<int64_t> rows = { 3, 5, 0, 6, 2, 7 };
        for (const char * optn : { "adamw", "meqmuon" }) {
            auto st = lbq_load_student(dir + "/latents.gguf", pe.dense.hp, pe.be);
            auto teacher = lbq_make_teacher(pe.dense, 16, pe.be);
            lbq_cfg c = cfg; c.accum = 2; c.lam = 10.0f;
            lbq_train_opts o = base_opts("", 3); o.optimizer = optn; o.lr = 2e-3f; o.matrix_lr = 2e-3f; o.warmup = 0.1f; o.clip = 1.0f; o.rows = rows;
            const auto lr = lbq_train(pe.dense, teacher->dense, *st, c, o, pids, {}, pe.be, 4);
            const std::string P = std::string(optn) + "/";
            const auto L = tr(P + "loss"), K = tr(P + "kl"), M = tr(P + "mse"), G = tr(P + "gnorm");
            double dl = 0, dk = 0, dm = 0, dg = 0;
            for (int i = 0; i < 3; ++i) {
                dl = std::max(dl, std::fabs(lr[i].loss - L[i])/L[i]); dk = std::max(dk, std::fabs(lr[i].kl - K[i])/K[i]);
                dm = std::max(dm, std::fabs(lr[i].mse - M[i])/M[i]); dg = std::max(dg, std::fabs(lr[i].gnorm - G[i])/G[i]);
            }
            double dp = 0, dp_scale = 0; std::string worst;
            for (ggml_tensor * p : st->params) {
                const double d = max_rel(get(p), tr(P + p->name));
                if (lbq_student::is_scale(p)) dp_scale = std::max(dp_scale, d);
                else if (d > dp) { dp = d; worst = p->name; }
            }
            printf("    %s: loss %.1e kl %.1e mse %.1e gnorm %.1e; parameters after 3 steps: latents %.2e (%s), scales %.2e\n", optn, dl, dk, dm, dg, dp, worst.c_str(), dp_scale);
            for (int i = 0; i < 3; ++i) printf("      step %d native loss %.6f kl %.6f mse %.6f gnorm %.5f / python %.6f %.6f %.6f %.5f\n", i, lr[i].loss, lr[i].kl, lr[i].mse, lr[i].gnorm, L[i], K[i], M[i], G[i]);
            CHECK(dl < tol(1e-5) && dk < tol(1e-5) && dm < tol(1e-5) && dg < tol(1e-5), "%s: loss curve off the reference", optn);
            CHECK(dp < tol(1e-4) && dp_scale < tol(1e-4), "%s: parameters off the reference (latents %.3e scales %.3e)", optn, dp, dp_scale);
            // control: the reference of the OTHER optimizer must be far from this run
            const std::string Q = std::string(optn == std::string("adamw") ? "meqmuon" : "adamw") + "/";
            double dx = 0; for (ggml_tensor * p : st->params) if (!lbq_student::is_scale(p)) dx = std::max(dx, max_rel(get(p), tr(Q + p->name)));
            CHECK(dx > 20*dp + 1e-3, "control: the other optimizer's reference is as close (%.3e vs %.3e)", dx, dp);
        }
        gguf_free(tg); ggml_free(tctx);
    }
    printf(g_fail ? "FAILED (%d)\n" : "OK\n", g_fail);
    return g_fail ? 1 : 0;
}
