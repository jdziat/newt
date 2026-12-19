// qwen4exp (Qwen4-35B-A3B) training through the native llama trainer, CPU, on the tiny fixtures of tests/qwen4exp/make_fixtures.py
// (the Qwen4 ratios: 40 layers of [GDN x3, QSA attention], PLE layer, 256 experts top 8, four-stream gated residual).
//
//   gate               llama_opt_supported says LoRA training of qwen4exp is supported, and a model-default adapter only holds projections the graph hooks
//   forward_equals     the training graph's loss (opt eval pass) == the cross entropy of the inference graph's logits at the same weights, with and without an adapter
//   fd_gradients       the gradient of every LoRA A / B tensor group (attention, GDN, hyper-connection, PLE, shared expert, routed experts) == the slope of the loss along it
//   loss_decreases     N AdamW steps lower the loss; the lr ~ 0 control does not
//   adapter_reload     a saved adapter, reloaded for inference, gives the logits of the training-time adapter
//
// Needs QWEN4EXP_TRAIN_DIR = a make_fixtures.py output directory (--geometry qwen4); prints SKIP and passes without it. QWEN4EXP_TRAIN_ONLY=<substring> runs one test.
#include "llama.h"
#include "llama-model.h"
#include "llama-adapter.h"
#include "llama-context.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-opt.h"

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
#include <vector>

#include <unistd.h>

static int32_t test_set_adapter_lora(llama_context * ctx, llama_adapter_lora * adapter, float scale) {
    return llama_set_adapters_lora(ctx, &adapter, 1, &scale);
}

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)

static int N_TRAIN = 24;   // tokens per training window (the fixture prompt has 40: N_TRAIN + 1 are used)

static void quiet_log(ggml_log_level level, const char * text, void *) {
    static const bool verbose = getenv("QWEN4EXP_TRAIN_VERBOSE") != nullptr;
    if (verbose || level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

static std::string g_dir;
static std::vector<int32_t> g_tokens;
static int64_t g_vocab = 0;

// QWEN4EXP_TRAIN_NODEDUMP=<file>: the name, op, shape and L2 norm of every node of ONE training step (the gradient step of fd_gradients), in execution order. Two dumps (CPU and
// CUDA) are compared by tests/qwen4exp/compare_node_dumps.py: the first node whose norm departs is where the backends diverge.
static bool g_node_dump_on = false;
static FILE * g_node_dump = nullptr;
static bool node_dump_cb(struct ggml_tensor * t, bool ask, void *) {
    if (!g_node_dump_on) return false;
    if (ask) return true;
    if (t->type != GGML_TYPE_F32 || ggml_nelements(t) == 0 || !t->buffer) return true;
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t) <= v.size() * 4 ? ggml_nbytes(t) : v.size() * 4);
    if (!ggml_is_contiguous(t)) return true;   // a strided view: its parent is dumped under its own name
    double ss = 0; size_t nbad = 0;
    for (float x : v) { if (!std::isfinite(x)) { ++nbad; continue; } ss += (double) x * x; }
    fprintf(g_node_dump, "%s\t%s\t%ld,%ld,%ld,%ld\t%.9e\t%zu\n", t->name[0] ? t->name : "-", ggml_op_name(t->op), (long) t->ne[0], (long) t->ne[1], (long) t->ne[2], (long) t->ne[3], std::sqrt(ss), nbad);
    return true;
}

static llama_model * load(const std::string & path) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = getenv("QWEN4EXP_TRAIN_NGL") ? atoi(getenv("QWEN4EXP_TRAIN_NGL")) : 0;
    mp.load_mode    = getenv("QWEN4EXP_TRAIN_MMAP") != nullptr ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;   // the real 59 GB Q8_0 file is mapped, the tiny fixtures are read
    llama_model * m = llama_model_load_from_file(path.c_str(), mp);
    CHECK(m != nullptr);
    return m;
}

static llama_context * make_ctx(llama_model * m, uint32_t n = 0) {
    n = n ? n : (uint32_t) N_TRAIN;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n; cp.n_batch = n; cp.n_ubatch = n; cp.n_seq_max = 1;
    cp.n_threads = getenv("QWEN4EXP_TRAIN_THREADS") ? atoi(getenv("QWEN4EXP_TRAIN_THREADS")) : 8; cp.n_threads_batch = cp.n_threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    cp.op_offload = m->n_gpu_layers() > 0;
    if (getenv("QWEN4EXP_TRAIN_NODEDUMP")) { cp.cb_eval = node_dump_cb; cp.cb_eval_user_data = nullptr; }
    llama_context * c = llama_init_from_model(m, cp);
    CHECK(c != nullptr);
    return c;
}

static std::vector<float> get_f32(const ggml_tensor * t) { std::vector<float> v(ggml_nelements(t)); ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4); return v; }
static void set_f32(ggml_tensor * t, const std::vector<float> & v) { CHECK((size_t) ggml_nelements(t) == v.size()); ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4); }

static ggml_backend_buffer_type_t adapter_buft(const llama_model * m) {
    if (m->n_gpu_layers() == 0) return nullptr;
    ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    CHECK(gpu != nullptr);
    return ggml_backend_dev_buffer_type(gpu);
}

static llama_adapter_lora * make_adapter(llama_model * m, int rank, float scale, const char ** targets, int n_targets, uint32_t seed = 11) {
    ggml_backend_buffer_type_t lora_buft = adapter_buft(m);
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

// ---- optimizer helpers ----------------------------------------------------------------------------------------------------------------------
struct pars_t { float lr; float wd; };
static ggml_opt_optimizer_params get_pars(void * ud) {
    const pars_t * p = (const pars_t *) ud;
    ggml_opt_optimizer_params r = ggml_opt_get_default_optimizer_params(nullptr);
    r.sgd.alpha = p->lr; r.sgd.wd = p->wd;
    r.adamw.alpha = p->lr; r.adamw.wd = p->wd;
    return r;
}
static bool no_base_params(const ggml_tensor *, void *) { return false; }

static llama_opt_params opt_params(pars_t * pars, ggml_opt_optimizer_type type) {
    llama_opt_params p{};
    p.n_ctx_train     = N_TRAIN;
    p.param_filter    = no_base_params;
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

// the projections the training graph hooks (build_lora_mm / build_lora_mm_id): attention, GDN, gated residual, PLE, shared expert, routed experts
static const char * ATTN_TARGETS[] = { "attn_q.", "attn_k.", "attn_v.", "attn_output." };
static const char * GDN_TARGETS[]  = { "attn_qkv.", "attn_gate.", "ssm_beta", "ssm_alpha", "ssm_out" };
static const char * ALL_TARGETS[]  = { "attn_q.", "attn_k.", "attn_v.", "attn_output.", "attn_qkv.", "attn_gate.", "ssm_beta", "ssm_alpha", "ssm_out",
                                       "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_inp.",
                                       "hc_attn_down", "hc_attn_up", "hc_attn_inject", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject", "ple_key", "ple_value", "output." };
#define NT(a) ((int) (sizeof(a) / sizeof((a)[0])))

static bool want(const char * name) {
    const char * only = getenv("QWEN4EXP_TRAIN_ONLY");
    return !only || strstr(name, only) != nullptr;
}

// ---- tests --------------------------------------------------------------------------------------------------------------------------------

static void test_gate() {
    printf("gate\n");
    llama_model * m = load(g_dir + "/qwen4exp-tiny-f32.gguf");
    llama_context * ctx = make_ctx(m);
    char why[512] = { 0 };
    const bool ok = llama_opt_supported(ctx, N_TRAIN, true, why, sizeof why);
    printf("  qwen4exp LoRA: supported=%d reason='%s'\n", ok, why);
    CHECK(ok && why[0] == 0);
    // a model-default adapter only holds projections the graph hooks: no indexer, no PLE conv kernel, no router, no NextN
    llama_adapter_lora * a = llama_adapter_lora_create(m, 4, 4.0f, nullptr, 0);
    CHECK(a != nullptr);
    int n_idx = 0, n_conv = 0, n_router = 0, n_exps = 0, n_hc = 0, n_ple = 0, n_attn = 0, n_gdn = 0;
    for (auto & kv : a->ab_map) {
        const std::string & n = kv.first;
        n_idx    += n.find(".indexer.") != std::string::npos;
        n_conv   += n.find("ple_conv1d") != std::string::npos;
        n_router += n.find(".ffn_gate_inp.") != std::string::npos;
        n_exps   += n.find("_exps") != std::string::npos;
        n_hc     += n.find("hc_") != std::string::npos;
        n_ple    += n.find("ple_key") != std::string::npos || n.find("ple_value") != std::string::npos;
        n_attn   += n.find("attn_q.") != std::string::npos || n.find("attn_output.") != std::string::npos;
        n_gdn    += n.find("ssm_out") != std::string::npos;
    }
    printf("  default targets: %zu tensors (indexer %d, ple conv %d, router %d | routed experts %d, hyper-connection %d, ple %d, attention q/o %d, gdn out %d)\n",
           a->ab_map.size(), n_idx, n_conv, n_router, n_exps, n_hc, n_ple, n_attn, n_gdn);
    CHECK(n_idx == 0 && n_conv == 0 && n_router == 0);
    CHECK(n_exps == 3 * 40 && n_hc > 0 && n_ple == 2 && n_attn == 20 && n_gdn == 30);
    m->loras.erase(a); delete a;
    // refusals say why instead of aborting in the backward expansion: micro-batch smaller than the window, an MTP head, tensor parallelism
    {
        const std::string why_u = llama_opt_unsupported_reason(*m, nullptr, true, N_TRAIN, N_TRAIN / 2, 0);
        printf("  ubatch < ctx: '%s'\n", why_u.c_str());
        CHECK(why_u.find("must hold the whole training context") != std::string::npos);
        CHECK(llama_opt_unsupported_reason(*m, nullptr, true, N_TRAIN, N_TRAIN, 0).empty());
        m->hparams.nextn_only = true;
        const std::string why_m = llama_opt_unsupported_reason(*m, nullptr, true, N_TRAIN, N_TRAIN, 0);
        m->hparams.nextn_only = false;
        printf("  nextn head: '%s'\n", why_m.c_str());
        CHECK(why_m.find("NextN") != std::string::npos);
        CHECK(llama_opt_unsupported_reason(*m, nullptr, true, N_TRAIN, N_TRAIN, 0).empty());
    }
    llama_free(ctx);
    llama_model_free(m);
    printf("  PASS\n");
}

// the training graph's loss (opt eval pass) == the mean cross entropy of the inference graph's logits at the same weights
static double train_graph_loss(const std::string & path, const std::vector<int32_t> & tok, bool with_adapter, double * inf_loss) {
    llama_model * m = load(path);
    // the base case is an adapter with B = 0 (the default init): the function is the base model, and the trainer has parameters
    llama_adapter_lora * a = with_adapter ? make_adapter(m, 4, 0.08f, ALL_TARGETS, NT(ALL_TARGETS))
                                               : llama_adapter_lora_create(m, 4, 4.0f, ALL_TARGETS, NT(ALL_TARGETS), adapter_buft(m));
    CHECK(a != nullptr);
    llama_context * ctx = make_ctx(m);
    test_set_adapter_lora(ctx, a, 1.0f);
    {
        const auto lg = inference_logits(ctx, std::vector<int32_t>(tok.begin(), tok.begin() + N_TRAIN));
        const std::vector<int32_t> labels(tok.begin() + 1, tok.begin() + N_TRAIN + 1);
        *inf_loss = mean_ce(lg, g_vocab, labels);
    }
    pars_t pars = { 1e-12f, 0.0f };
    llama_opt_init(ctx, m, opt_params(&pars, GGML_OPT_OPTIMIZER_TYPE_ADAMW));
    ggml_opt_dataset_t ds = make_dataset(tok);
    const double l = eval_loss(ctx, ds);
    ggml_opt_dataset_free(ds);
    llama_opt_cleanup(ctx);
    llama_free(ctx);
    m->loras.erase(a); delete a;
    llama_model_free(m);
    return l;
}

static void test_forward_equals_inference() {
    printf("forward_equals_inference\n");
    const std::string base = g_dir + "/qwen4exp-tiny-f32.gguf";
    double inf = 0, inf_a = 0;
    const double tr   = train_graph_loss(base, g_tokens, false, &inf);
    const double tr_a = train_graph_loss(base, g_tokens, true,  &inf_a);
    printf("  base: train %.6f inference %.6f (diff %.2e);  with LoRA: train %.6f inference %.6f (diff %.2e)\n", tr, inf, std::fabs(tr - inf), tr_a, inf_a, std::fabs(tr_a - inf_a));
    // the CPU graphs agree to ~1e-7; on a GPU the two graphs round differently (TF32 tensor cores: the loss itself moves by ~7e-4 between the CPU and the GPU)
    const double tol = (getenv("QWEN4EXP_TRAIN_NGL") && atoi(getenv("QWEN4EXP_TRAIN_NGL")) > 0) ? 2e-3 : 2e-5;
    CHECK(std::fabs(tr - inf) < tol * std::max(1.0, inf));
    CHECK(std::fabs(tr_a - inf_a) < tol * std::max(1.0, inf_a));
    CHECK(std::fabs(tr_a - tr) > 1e-4);   // the adapter changes the function: the second equality is not "adapter ignored"
    printf("  PASS\n");
}

// d loss / d every LoRA tensor == the slope of the loss along it. Groups are the projection kinds; a dead group (no gradient) or a wrong slope fails.
static void test_fd_gradients(const char * label, const std::string & path, const char ** targets, int n_targets, double tol, int min_tensors) {
    printf("fd_gradients (%s)\n", label);
    llama_model * m = load(path);
    if (const char * ns = getenv("QWEN4EXP_TRAIN_EMBD_NOISE")) {
        // sensitivity probe: multiply every token-embedding value by (1 + sigma * N(0,1)). The gradients of the perturbed model against the unperturbed one measure how strongly this
        // fixture amplifies forward rounding noise of relative size sigma (the CUDA-vs-HF gradient gap is read against this curve).
        const double sigma = atof(ns);
        std::vector<float> e(ggml_nelements(m->tok_embd));
        ggml_backend_tensor_get(m->tok_embd, e.data(), 0, e.size() * 4);
        std::mt19937 rg(4242);
        std::normal_distribution<double> nd(0.0, 1.0);
        for (auto & x : e) x = (float) (x * (1.0 + sigma * nd(rg)));
        ggml_backend_tensor_set(m->tok_embd, e.data(), 0, e.size() * 4);
    }
    llama_adapter_lora * a = make_adapter(m, 4, getenv("QWEN4EXP_TRAIN_SCALE") ? (float) atof(getenv("QWEN4EXP_TRAIN_SCALE")) : 0.05f, targets, n_targets);
    llama_context * ctx = make_ctx(m);
    test_set_adapter_lora(ctx, a, 1.0f);
    pars_t pars = { 1.0f, 0.0f };   // x <- x - 1.0 * grad: the parameter delta IS the gradient
    llama_opt_init(ctx, m, opt_params(&pars, GGML_OPT_OPTIMIZER_TYPE_SGD));
    ggml_opt_dataset_t ds = make_dataset(g_tokens);

    std::vector<std::pair<std::string, ggml_tensor *>> params;
    for (auto & kv : a->ab_map) { params.push_back({ kv.first + ".A", kv.second.a }); params.push_back({ kv.first + ".B", kv.second.b }); }
    std::sort(params.begin(), params.end(), [](auto & x, auto & y) { return x.first < y.first; });
    std::vector<std::vector<float>> p0;
    for (auto & p : params) p0.push_back(get_f32(p.second));

    const double L0 = eval_loss(ctx, ds);
    if (const char * nd = getenv("QWEN4EXP_TRAIN_NODEDUMP")) { g_node_dump = fopen(nd, "w"); CHECK(g_node_dump != nullptr); g_node_dump_on = true; }
    train_step(ctx, ds);
    if (g_node_dump) { g_node_dump_on = false; fclose(g_node_dump); g_node_dump = nullptr; printf("  node dump written\n"); }
    std::vector<std::vector<float>> grad(params.size());
    for (size_t i = 0; i < params.size(); ++i) {
        const auto p1 = get_f32(params[i].second);
        grad[i].resize(p1.size());
        for (size_t j = 0; j < p1.size(); ++j) grad[i][j] = p0[i][j] - p1[j];
        set_f32(params[i].second, p0[i]);
    }
    const bool on_gpu = m->n_gpu_layers() > 0;   // a GPU reduction order may differ between two evaluations of the same parameters
    const double L1r = eval_loss(ctx, ds);
    if (std::fabs(L1r - L0) >= 1e-6) printf("  restored-parameter loss %.8f vs initial %.8f (diff %.3e)\n", L1r, L0, L1r - L0);
    CHECK(std::fabs(L1r - L0) < (on_gpu ? 5e-3 : 1e-6));   // restored

    // QWEN4EXP_TRAIN_DUMP=<file>: every adapter tensor (A, B), its gradient and the loss, for tests/qwen4exp/hf_autograd_ref.py (the HF float32 autograd comparison)
    if (const char * dump = getenv("QWEN4EXP_TRAIN_DUMP")) {
        FILE * f = fopen(dump, "wb");
        CHECK(f != nullptr);
        const int64_t n = (int64_t) params.size();
        fwrite(&L0, 8, 1, f);
        fwrite(&n, 8, 1, f);
        for (size_t i = 0; i < params.size(); ++i) {
            const int64_t len = (int64_t) params[i].first.size(), ne0 = params[i].second->ne[0], ne1 = params[i].second->ne[1], cnt = (int64_t) p0[i].size();
            fwrite(&len, 8, 1, f); fwrite(params[i].first.data(), 1, len, f);
            fwrite(&ne0, 8, 1, f); fwrite(&ne1, 8, 1, f); fwrite(&cnt, 8, 1, f);
            fwrite(p0[i].data(), 4, cnt, f); fwrite(grad[i].data(), 4, cnt, f);
        }
        fclose(f);
        printf("  dumped %zu tensors, loss %.8f to %s\n", params.size(), L0, dump);
    }

    if (getenv("QWEN4EXP_TRAIN_NOFIT")) {   // determinism / dump runs: the gradient norm of every tensor kind, no slope fit
        double tot = 0;
        for (size_t i = 0; i < params.size(); ++i) { double q = 0; for (float x : grad[i]) q += (double) x * x; tot += q; }
        printf("  loss %.8f  |grad| total %.8f (%zu tensors)\n", L0, std::sqrt(tot), params.size());
        ggml_opt_dataset_free(ds);
        llama_opt_cleanup(ctx);
        llama_free(ctx);
        m->loras.erase(a); delete a;
        llama_model_free(m);
        return;
    }
    const int K = 8;
    const double span = getenv("QWEN4EXP_TRAIN_SPAN") ? atof(getenv("QWEN4EXP_TRAIN_SPAN")) : 0.01;
    auto norm_of = [&](const std::vector<size_t> & idx) { double gn = 0; for (size_t i : idx) for (float x : grad[i]) gn += (double) x * x; return std::sqrt(gn); };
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
        if (norm_of({ i }) == 0.0) { printf("    DEAD: no gradient reaches %s\n", nm.c_str()); ++n_dead; }
        // blk.N.attn_q.weight.A -> attn_q
        const size_t d1 = nm.find('.'), d2 = nm.find('.', d1 + 1);
        std::string tgt = nm.substr(d2 + 1, nm.find('.', d2 + 1) - d2 - 1);
        if (tgt.find("ffn_") == std::string::npos && tgt.find("attn") == std::string::npos && tgt.find("ssm") == std::string::npos) tgt = "other";
        groups[tgt].push_back(i);
        all.push_back(i);
    }
    groups["ALL"] = all;
    double worst = 0;
    for (auto & kv : groups) {
        const double gn = norm_of(kv.second);
        if (gn < 1e-6) { printf("  group %-14s |grad| %.2e  <-- BAD (no gradient)\n", kv.first.c_str(), gn); ++n_bad; continue; }
        const double fd = fit_slope(kv.second, gn);
        const double rel = std::fabs(fd - gn) / gn;
        worst = std::max(worst, rel);
        // On a GPU the forward carries TF32 / reduction-order noise of ~1e-4 relative, and this 40-layer random fixture amplifies it ~240x (measured against injected noise,
        // docs/qwen4.md): a difference quotient of that forward is not a per-group judge. The GPU run therefore enforces the aggregate
        // and the dead-group check here; the per-group verdict on a GPU is the HF float64 comparison (tests/qwen4exp/run_train_tests.sh).
        const bool on_gpu = m->n_gpu_layers() > 0;
        const bool bad = on_gpu ? (kv.first == "ALL" && rel > 5e-2) : rel > tol;
        n_bad += bad;
        printf("  group %-14s %3zu tensors |grad| %.3e  fd-slope %.3e  rel err %.2e%s\n", kv.first.c_str(), kv.second.size(), gn, fd, rel, bad ? "  <-- BAD" : "");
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

// N AdamW steps lower the loss; the lr ~ 0 control does not. Then the adapter is saved, reloaded into a FRESH model and context, and its inference logits must equal
// the logits of the in-memory trained adapter.
static void test_loss_decreases_and_reload() {
    printf("loss_decreases + adapter_reload\n");
    const std::string path = getenv("QWEN4EXP_TRAIN_MODEL") ? getenv("QWEN4EXP_TRAIN_MODEL") : g_dir + "/qwen4exp-tiny-f32.gguf";
    const bool real = getenv("QWEN4EXP_TRAIN_MODEL") != nullptr;   // the real weights: one mapped model for training and reload (the reload still comes from the saved file)
    const int steps = getenv("QWEN4EXP_TRAIN_STEPS") ? atoi(getenv("QWEN4EXP_TRAIN_STEPS")) : 12;
    std::vector<float> logits_mem;
    const std::string adapter_path = "/tmp/qwen4exp-train-test-adapter.gguf";
    llama_model * shared_model = real ? load(path) : nullptr;
    auto first_loss_guard = [](double v) { return v; };
    auto run = [&](float lr, double * first, double * last, bool keep) {
        llama_model * m = shared_model ? shared_model : load(path);
        llama_adapter_lora * a = make_adapter(m, 4, 0.02f, ALL_TARGETS, NT(ALL_TARGETS), 3);
        llama_context * ctx = make_ctx(m);
        test_set_adapter_lora(ctx, a, 1.0f);
        pars_t pars = { lr, 0.0f };
        llama_opt_init(ctx, m, opt_params(&pars, GGML_OPT_OPTIMIZER_TYPE_ADAMW));
        ggml_opt_dataset_t ds = make_dataset(g_tokens);
        *first = eval_loss(ctx, ds);
        if (keep) {
            // Is the forward a pure function of the parameters? (the real-weight lr ~ 0 control drifted by 0.02 and looked like stale state between epochs.) Three claims:
            //  1. repeated forwards at identical parameters are BIT-identical (no state carried between epochs: a work buffer, a cached input, the recurrent memory);
            //  2. a 1e-10 perturbation of every parameter moves the loss on the quantized path (activation quantization to q8_0 and the expert routing are discontinuous in the
            //     parameters: one rounding flip is ~1 / 127 of a block scale), by an amount that is measured and printed, while the F32 model barely moves;
            //  3. restoring the parameters restores the loss EXACTLY (so the movement in 2 is the parameters, not hidden state).
            const double r0 = eval_loss(ctx, ds), r1 = eval_loss(ctx, ds), r2 = eval_loss(ctx, ds);
            CHECK(r0 == first_loss_guard(*first) && r1 == r0 && r2 == r0);
            std::vector<std::vector<float>> save;
            for (auto & kv : a->ab_map) for (ggml_tensor * t : { kv.second.a, kv.second.b }) { auto v = get_f32(t); save.push_back(v); for (size_t j = 0; j < v.size(); ++j) v[j] += (float) ((j & 1) ? 1e-10 : -1e-10); set_f32(t, v); }
            const double rp = eval_loss(ctx, ds);
            size_t k = 0;
            for (auto & kv : a->ab_map) for (ggml_tensor * t : { kv.second.a, kv.second.b }) set_f32(t, save[k++]);
            const double rr = eval_loss(ctx, ds);
            printf("  repeatability: 3 forwards bit-identical (%.8f); all parameters +-1e-10 -> %.8f (moved %.2e); restored -> %.8f (%s)\n", r0, rp, rp - r0, rr, rr == r0 ? "exact" : "NOT EXACT");
            CHECK(rr == r0);
        }
        for (int i = 0; i < steps; ++i) {
            const double l = train_step(ctx, ds);
            if (real) {
                double sum_ab = 0;
                for (auto & kv : a->ab_map) for (ggml_tensor * t : { kv.second.a, kv.second.b }) { const auto v = get_f32(t); for (float x : v) sum_ab += std::fabs((double) x); }
                printf("    step %2d loss %.6f  (sum|A|+|B| %.12e)  eval %.6f\n", i, l, sum_ab, eval_loss(ctx, ds)), fflush(stdout);
            }
        }
        *last = eval_loss(ctx, ds);
        ggml_opt_dataset_free(ds);
        llama_opt_cleanup(ctx);
        if (keep) {
            CHECK(llama_adapter_lora_save(a, m, adapter_path.c_str()));
            logits_mem = inference_logits(ctx, std::vector<int32_t>(g_tokens.begin(), g_tokens.begin() + N_TRAIN));
        }
        llama_free(ctx);
        m->loras.erase(a); delete a;
        if (!shared_model) llama_model_free(m);
    };
    double f1, l1, f0, l0;
    run(getenv("QWEN4EXP_TRAIN_LR1") ? (float) atof(getenv("QWEN4EXP_TRAIN_LR1")) : 2e-3f, &f1, &l1, true);
    run(1e-12f, &f0, &l0, false);
    printf("  lr 2e-3: loss %.6f -> %.6f after %d steps;  control lr ~ 0: %.6f -> %.6f\n", f1, l1, steps, f0, l0);
    CHECK(l1 < f1 - (real ? 0.02 : 0.05));
    // the control: parameters that move by ~1e-12 must not move the loss. A quantized (Q8_0) forward is discontinuous (activation rounding, expert routing): the repeat/perturb
    // diagnostic above measures a 3.8e-4 loss change from a 1e-10 perturbation on the tiny Q8_0 model (2e-6 on F32) and ~3e-2 on the real Q8_0 weights, while repeated forwards at identical
    // parameters are bit-identical. So an F32 control is exact (1e-4) and a quantized one is bounded by that measured floor, far below the trained decrease.
    const bool quantized = path.find("q8") != std::string::npos || path.find("Q8") != std::string::npos;
    CHECK(std::fabs(l0 - f0) < (quantized ? (real ? 0.06 : 2e-3) : 1e-4));
    // reload into a fresh model + context
    llama_model * m2 = shared_model ? shared_model : load(path);
    llama_adapter_lora * a2 = llama_adapter_lora_init(m2, adapter_path.c_str());
    CHECK(a2 != nullptr);
    llama_context * c2 = make_ctx(m2);
    test_set_adapter_lora(c2, a2, 1.0f);
    const auto logits_re = inference_logits(c2, std::vector<int32_t>(g_tokens.begin(), g_tokens.begin() + N_TRAIN));
    llama_context * c0 = make_ctx(m2);   // the same model without the adapter: the control that the adapter changes the logits
    m2->loras.clear();
    double d_re = 0, d_base = 0;
    CHECK(logits_re.size() == logits_mem.size());
    const auto base = inference_logits(c0, std::vector<int32_t>(g_tokens.begin(), g_tokens.begin() + N_TRAIN));
    for (size_t i = 0; i < logits_mem.size(); ++i) {
        d_re   = std::max(d_re,   (double) std::fabs(logits_re[i] - logits_mem[i]));
        d_base = std::max(d_base, (double) std::fabs(base[i]     - logits_mem[i]));
    }
    printf("  reloaded adapter vs in-memory trained adapter: max|logit diff| %.3e;  vs no adapter (control): %.3e\n", d_re, d_base);
    CHECK(d_re < 1e-4);
    CHECK(d_base > 1e-2);
    llama_free(c0);
    llama_free(c2);
    m2->loras.erase(a2); delete a2;
    llama_model_free(m2);
    printf("  PASS\n");
}

static void load_fixture(const std::string & dir) {
    std::ifstream js(dir + "/fixtures.json");
    CHECK(js.good());
    const nlohmann::json fx = nlohmann::json::parse(js);
    g_tokens = fx["tokens"].get<std::vector<int32_t>>();
    g_vocab  = fx["n_vocab"].get<int64_t>();
    if (const char * tf = getenv("QWEN4EXP_TRAIN_TOKENS")) {   // real text: whitespace separated token ids
        std::ifstream f(tf);
        CHECK(f.good());
        g_tokens.clear();
        for (int64_t t; f >> t;) g_tokens.push_back((int32_t) t);
    }
    CHECK((int) g_tokens.size() >= N_TRAIN + 1);
    g_tokens.resize(N_TRAIN + 1);
}

int main() {
    const char * dir_c = getenv("QWEN4EXP_TRAIN_DIR");
    if (!dir_c || !*dir_c) {
        printf("test-qwen4exp-train: SKIP (QWEN4EXP_TRAIN_DIR not set; run tests/qwen4exp/make_fixtures.py DIR --geometry qwen4)\n");
        return 0;
    }
    g_dir = dir_c;
    llama_backend_init();
    llama_log_set(quiet_log, nullptr);
    if (const char * n = getenv("QWEN4EXP_TRAIN_N")) N_TRAIN = atoi(n);
    load_fixture(g_dir);

    if (want("gate"))                 test_gate();
    if (want("forward_equals"))       test_forward_equals_inference();
    if (want("loss_decreases"))     test_loss_decreases_and_reload();
    if (want("fd_gradients") && getenv("QWEN4EXP_TRAIN_REPEAT")) {   // the same configuration N times in one process: the gradient norm must not move
        for (int r = 0; r < atoi(getenv("QWEN4EXP_TRAIN_REPEAT")); ++r) test_fd_gradients("repeat", g_dir + "/qwen4exp-tiny-f32.gguf", ALL_TARGETS, NT(ALL_TARGETS), 0.05, 100);
        return 0;
    }
    if (want("fd_gradients")) {
        test_fd_gradients("every hooked projection, QSA budget 2048 (all blocks kept)", g_dir + "/qwen4exp-tiny-f32.gguf", ALL_TARGETS, NT(ALL_TARGETS), 0.05, 100);
        if (getenv("QWEN4EXP_TRAIN_DIR_SPARSE")) {   // budget 8: QSA selects sparsely from position 11, so the mask depends on the selection
            g_dir = getenv("QWEN4EXP_TRAIN_DIR_SPARSE");
            load_fixture(g_dir);
            test_fd_gradients("every hooked projection, QSA budget 8 (sparse selection)", g_dir + "/qwen4exp-tiny-f32.gguf", ALL_TARGETS, NT(ALL_TARGETS), 0.05, 100);
        }
    }
    printf("test-qwen4exp-train: all passed\n");
    return 0;
}
