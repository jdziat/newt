// DeepSeek V4 Flash LoRA training on the dense trunk, CPU only, on the tiny f32 control GGUF
// (tests/deepseek4/make_tiny_gguf.py: random weights, 6 layers with compress ratios 0 0 4 128 4 128, 6 experts, window 16).
// Needs DSV4_TEST_GGUF = that directory; prints SKIP without it. DSV4_TEST_ONLY=<substring> runs one test (the mutation checks run one test at a time).
//
//   gate_*                          llama_opt_init rejects every DS4 configuration the training graph cannot honour with a clear std::runtime_error (no adapter, a
//                                   LoRA target the graph never hooks, ubatch < context, ...) instead of aborting in the backward expansion
//   actq_backward_is_ste            GGML_OP_DSV4_ACTQ has a backward (straight-through): d/dx sum(w * actq(x)) == w
//   train_forward_equals_inference  the training graph (plain ops, no ring state, no memory object) == the inference graph (fused ops, ring memory): logits
//   adapter_loss_inference_vs_train a nonzero LoRA adapter gives the same loss through llama_decode and through the opt_epoch eval pass
//   gradients_match_finite_diff     the gradient of every LoRA A / B tensor (read back through an SGD step of lr 1) matches the central finite difference along it
//   loss_decreases_20_steps         20 AdamW steps on LoRA lower the loss; the lr = 0 control does not
#include "llama.h"
#include "llama-model.h"
#include "llama-adapter.h"
#include "models/models.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-opt.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static int32_t test_set_adapter_lora(llama_context * ctx, llama_adapter_lora * adapter, float scale) {
    return llama_set_adapters_lora(ctx, &adapter, 1, &scale);
}

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)

static int g_threads = getenv("DSV4_TEST_THREADS") ? atoi(getenv("DSV4_TEST_THREADS")) : 8;
static const int N_TRAIN = 160;   // training window: wraps the window of 16, 40 ratio-4 entries, one ratio-128 entry (visible to the last 33 queries)

// DSV4_TEST_VERBOSE=1 also prints the info log (graph split counts of the inference and training graphs)
static void quiet_log(ggml_log_level level, const char * text, void *) {
    static const bool verbose = getenv("DSV4_TEST_VERBOSE") != nullptr;
    if (verbose || level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

static llama_model * load(const std::string & path, int ngl = -1) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl >= 0 ? ngl : getenv("DSV4_TEST_NGL") ? atoi(getenv("DSV4_TEST_NGL")) : 0;   // DSV4_TEST_NGL=99: the same tests on the GPU backend
    mp.load_mode     = LLAMA_LOAD_MODE_NONE;
    llama_model * m = llama_model_load_from_file(path.c_str(), mp);
    CHECK(m != nullptr);
    return m;
}

static llama_context * make_ctx(llama_model * m, uint32_t n_ctx = N_TRAIN, uint32_t n_ubatch = N_TRAIN) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = n_ctx; cp.n_ubatch = n_ubatch; cp.n_seq_max = 1;
    cp.n_threads = g_threads; cp.n_threads_batch = g_threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    // a model with no offloaded layer is the CPU reference of a device run: with op_offload the scheduler would still run its big matmuls on the GPU backend
    cp.op_offload = m->n_gpu_layers() > 0;
    llama_context * c = llama_init_from_model(m, cp);
    CHECK(c != nullptr);
    return c;
}

static std::vector<int32_t> make_tokens(int n, int vocab, uint32_t seed = 7) {
    std::mt19937 rng(seed);
    std::vector<int32_t> t(n);
    for (auto & x : t) x = (int32_t) (rng() % (uint32_t) vocab);
    return t;
}

// the projections the DS4 graph hooks with build_lora_mm / build_lora_mm_id (wo_a is the grouped projection, not a plain mul_mat). The routed experts (MXFP4, frozen) get ONE adapter
// pair per tensor shared by all experts.
static const char * LORA_TARGETS[] = { "attn_q_a", "attn_q_b", "attn_kv", "attn_o_b", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "compressor.wkv", "compressor.wgate",
                                       "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" };
static const char * EXPERT_TARGETS[] = { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" };

// create() zeroes B (then dL/dA is exactly 0 and nothing would be tested): fill A and B with small random values
static llama_adapter_lora * make_adapter(llama_model * m, int rank, float scale, uint32_t seed = 11, const char ** targets = LORA_TARGETS,
                                              int n_targets = (int) (sizeof LORA_TARGETS / sizeof LORA_TARGETS[0])) {
    const char * only_target = getenv("DSV4_TEST_TARGETS");   // debugging: restrict the default target set to one substring
    if (only_target && targets == LORA_TARGETS) { static const char * one[1]; one[0] = only_target; targets = one; n_targets = 1; }
    // like the server (tools/server/server-training.cpp): the adapter lives in the device buffer type when the model is offloaded (a CPU adapter makes every LoRA input a
    // cross-backend copy: one scheduler split then holds more than GGML_SCHED_MAX_SPLIT_INPUTS of them)
    ggml_backend_buffer_type_t lora_buft = nullptr;
    if (getenv("DSV4_TEST_NGL") && atoi(getenv("DSV4_TEST_NGL")) > 0) {
        ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!gpu) gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);   // Vulkan on a unified-memory APU (Strix Halo) reports an integrated GPU
        CHECK(gpu != nullptr);
        lora_buft = ggml_backend_dev_buffer_type(gpu);
    }
    llama_adapter_lora * a = llama_adapter_lora_create(m, rank, (float) rank, targets, n_targets, lora_buft);
    CHECK(a != nullptr);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, scale);
    for (auto & kv : a->ab_map) {
        for (ggml_tensor * t : { kv.second.a, kv.second.b }) {
            std::vector<float> v(ggml_nelements(t));
            for (auto & x : v) x = nd(rng);
            ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4);
        }
    }
    return a;
}

static std::vector<float> get_f32(const ggml_tensor * t) { std::vector<float> v(ggml_nelements(t)); ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4); return v; }
static void set_f32(ggml_tensor * t, const std::vector<float> & v) { CHECK((size_t) ggml_nelements(t) == v.size()); ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4); }

// the inference logits of all N positions (one ubatch)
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

// mean cross entropy of logits [V, n] against the next token (labels[i] = tok[i + 1]), over the first n - 1 positions... the opt path scores all n with labels = tok shifted by one
static double mean_ce(const std::vector<float> & logits, int64_t V, const std::vector<int32_t> & labels) {
    double s = 0;
    const int64_t n = (int64_t) labels.size();
    for (int64_t i = 0; i < n; ++i) {
        const float * l = logits.data() + i * V;
        double mx = l[0];
        for (int64_t j = 1; j < V; ++j) mx = std::max(mx, (double) l[j]);
        double z = 0;
        for (int64_t j = 0; j < V; ++j) z += std::exp((double) l[j] - mx);
        s += std::log(z) + mx - (double) l[labels[i]];
    }
    return s / (double) n;
}

// ---- optimizer helpers --------------------------------------------------------------------------------------------------------------
struct sgd_pars { float lr; float wd; };
static ggml_opt_optimizer_params get_pars(void * ud) {
    const sgd_pars * p = (const sgd_pars *) ud;
    ggml_opt_optimizer_params r = ggml_opt_get_default_optimizer_params(nullptr);
    r.sgd.alpha = p->lr; r.sgd.wd = p->wd;
    r.adamw.alpha = p->lr; r.adamw.wd = p->wd;
    r.adamw4bit.alpha = p->lr; r.adamw4bit.wd = p->wd;
    r.resqadam.alpha = p->lr; r.resqadam.wd = p->wd;
    return r;
}

static bool no_base_params(const ggml_tensor *, void *) { return false; }

static llama_opt_params opt_params(sgd_pars * pars, ggml_opt_optimizer_type type, uint32_t n_ctx_train = N_TRAIN) {
    llama_opt_params p{};
    p.n_ctx_train     = n_ctx_train;
    p.param_filter    = no_base_params;
    p.get_opt_pars    = get_pars;
    p.get_opt_pars_ud = pars;
    p.optimizer_type  = type;
    p.gradient_checkpointing = false;
    p.max_grad_norm   = 0.0f;
    return p;
}

// one datapoint: tokens[0 .. n) and labels = tokens[1 .. n + 1)
static ggml_opt_dataset_t make_dataset(const std::vector<int32_t> & tok) {
    CHECK((int) tok.size() == N_TRAIN + 1);
    ggml_opt_dataset_t ds = ggml_opt_dataset_init(GGML_TYPE_I32, GGML_TYPE_I32, N_TRAIN, N_TRAIN, 1, 1);
    memcpy(ggml_opt_dataset_data(ds)->data,   tok.data(),     N_TRAIN * 4);
    memcpy(ggml_opt_dataset_labels(ds)->data, tok.data() + 1, N_TRAIN * 4);
    return ds;
}

static double eval_loss(llama_context * ctx, ggml_opt_dataset_t ds) {
    // the eval half of llama_opt_epoch: a pure loss measurement at the optimizer's real learning rate (test eval_pass_changes_nothing pins that it changes nothing)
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

// ---- tests --------------------------------------------------------------------------------------------------------------------------
static std::string path_of;

static bool throws_with(const std::function<void()> & f, const char * needle) {
    try { f(); } catch (const std::exception & e) {
        const std::string w = e.what();
        printf("    rejected: %s\n", w.c_str());
        return w.find(needle) != std::string::npos && w.find("deepseek4") != std::string::npos;
    }
    return false;
}

static void test_gate() {
    printf("gate\n");
    llama_model * m = load(path_of);
    sgd_pars pars = { 1e-2f, 0.0f };
    {   // no adapter: the F32 base tensors are not what DS4 trains, and the experts are MXFP4
        llama_context * ctx = make_ctx(m);
        CHECK(throws_with([&] { llama_opt_init(ctx, m, opt_params(&pars, GGML_OPT_OPTIMIZER_TYPE_ADAMW)); }, "LoRA"));
        llama_free(ctx);
    }
    {   // the routed experts are hooked now (build_lora_mm_id): an adapter on them is accepted ...
        const char * t[] = { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" };
        llama_adapter_lora * a = make_adapter(m, 4, 0.02f, 11, t, 3);
        llama_context * ctx = make_ctx(m);
        test_set_adapter_lora(ctx, a, 1.0f);
        sgd_pars p2 = { 1e-2f, 0.0f };
        llama_opt_init(ctx, m, opt_params(&p2, GGML_OPT_OPTIMIZER_TYPE_ADAMW));
        llama_opt_cleanup(ctx);
        llama_free(ctx);
        m->loras.erase(a); delete a;
    }
    {   // ... the router is not (an adapter on it would silently train nothing)
        const char * t[] = { "ffn_gate_inp" };
        llama_adapter_lora * a = make_adapter(m, 4, 0.02f, 11, t, 1);
        llama_context * ctx = make_ctx(m);
        test_set_adapter_lora(ctx, a, 1.0f);
        CHECK(throws_with([&] { llama_opt_init(ctx, m, opt_params(&pars, GGML_OPT_OPTIMIZER_TYPE_ADAMW)); }, "ffn_gate_inp"));
        llama_free(ctx);
        m->loras.erase(a); delete a;
    }
    {   // the grouped wo_a and the indexer projections are not plain mul_mats of the graph either
        for (const char * name : { "attn_o_a", "indexer.wq_b" }) {
            const char * t[] = { name };
            llama_adapter_lora * a = make_adapter(m, 4, 0.02f, 11, t, 1);
            llama_context * ctx = make_ctx(m);
            test_set_adapter_lora(ctx, a, 1.0f);
            CHECK(throws_with([&] { llama_opt_init(ctx, m, opt_params(&pars, GGML_OPT_OPTIMIZER_TYPE_ADAMW)); }, name));
            llama_free(ctx);
            m->loras.erase(a); delete a;
        }
    }
    {   // ubatch smaller than the training context: the graph has no ring state, a second ubatch would not see the first
        llama_adapter_lora * a = make_adapter(m, 4, 0.02f);
        llama_context * ctx = make_ctx(m, N_TRAIN, 64);
        test_set_adapter_lora(ctx, a, 1.0f);
        CHECK(throws_with([&] { llama_opt_init(ctx, m, opt_params(&pars, GGML_OPT_OPTIMIZER_TYPE_ADAMW)); }, "ubatch"));
        llama_free(ctx);
        m->loras.erase(a); delete a;
    }
    {   // batch-parallel windows
        llama_adapter_lora * a = make_adapter(m, 4, 0.02f);
        llama_context * ctx = make_ctx(m);
        test_set_adapter_lora(ctx, a, 1.0f);
        llama_opt_params p = opt_params(&pars, GGML_OPT_OPTIMIZER_TYPE_ADAMW);
        p.n_batch_attn = 2;
        CHECK(throws_with([&] { llama_opt_init(ctx, m, p); }, "batch"));
        llama_free(ctx);
        m->loras.erase(a); delete a;
    }
    {   // the supported configuration is accepted
        llama_adapter_lora * a = make_adapter(m, 4, 0.02f);
        llama_context * ctx = make_ctx(m);
        test_set_adapter_lora(ctx, a, 1.0f);
        llama_opt_init(ctx, m, opt_params(&pars, GGML_OPT_OPTIMIZER_TYPE_ADAMW));
        llama_opt_cleanup(ctx);
        llama_free(ctx);
        m->loras.erase(a); delete a;
    }
    llama_model_free(m);
    printf("  PASS\n");
}

static void test_actq_backward() {
    printf("actq_backward_is_ste\n");
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 2);
    for (int mode : { GGML_DSV4_ACTQ_FP8_E4M3, GGML_DSV4_ACTQ_FP4_E2M1 }) {
        const int block = mode == GGML_DSV4_ACTQ_FP8_E4M3 ? 16 : 32;
        ggml_init_params ip = { 64u * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 3);
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 3);
        ggml_set_param(x);
        ggml_set_input(w);
        ggml_tensor * y = ggml_dsv4_actq(ctx, x, mode, block, true);
        ggml_tensor * loss = ggml_sum(ctx, ggml_mul(ctx, y, w));
        ggml_set_loss(loss);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, true);
        ggml_build_forward_expand(gf, loss);
        ggml_build_backward_expand(ctx, gf, nullptr, GGML_TYPE_F32, nullptr);
        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        CHECK(ggml_gallocr_alloc_graph(ga, gf));
        std::mt19937 rng(3);
        std::normal_distribution<float> nd(0, 1);
        std::vector<float> xv(ggml_nelements(x)), wv(ggml_nelements(w));
        for (auto & v : xv) v = nd(rng);
        for (auto & v : wv) v = nd(rng);
        set_f32(x, xv); set_f32(w, wv);
        ggml_graph_reset(gf);
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        const auto g = get_f32(ggml_graph_get_grad(gf, x));
        double md = 0;
        for (size_t i = 0; i < g.size(); ++i) md = std::max(md, (double) std::fabs(g[i] - wv[i]));
        printf("  mode %d: max |grad - w| = %.3e\n", mode, md);
        CHECK(md == 0.0);
        ggml_gallocr_free(ga);
        ggml_free(ctx);
    }
    ggml_backend_free(cpu);
    printf("  PASS\n");
}

// the router weights scores[idx[i, t], t] must carry a gradient to the scores in the training graph (both forms: the one-hot contraction, and, since the shared GET_ROWS backward
// handles a 3-D source, the plain GET_ROWS): d sum(w * c) / d scores
// is c at the picked experts and 0 elsewhere
static void test_router_pick_gradient() {
    printf("router_pick_has_gradient\n");
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 2);
    const int64_t NE = 6, NU = 2, T = 5;
    std::vector<float> scv(NE * T), cv(NU * T);
    std::vector<int32_t> iv(NU * T);
    for (size_t i = 0; i < scv.size(); ++i) scv[i] = 0.1f * (float) (i % 7) + 0.3f;
    for (int64_t t = 0; t < T; ++t) for (int64_t i = 0; i < NU; ++i) { iv[t * NU + i] = (int32_t) ((t + 2 * i) % NE); cv[t * NU + i] = 1.0f + (float) (t * NU + i); }
    std::vector<float> want_w(NU * T), want_g(NE * T, 0.0f);
    for (int64_t t = 0; t < T; ++t) for (int64_t i = 0; i < NU; ++i) { want_w[t * NU + i] = scv[t * NE + iv[t * NU + i]]; want_g[t * NE + iv[t * NU + i]] = cv[t * NU + i]; }
    // one graph per question: the forward values (no backward in the graph, so no buffer is reused) and the gradient of sum(w * c) with respect to the scores
    auto run = [&](bool training, bool backward, std::vector<float> & out) {
        ggml_init_params ip = { 64u * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * sc  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NE, T);
        ggml_tensor * idx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, NU, T);
        ggml_tensor * c   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NU, T);
        if (backward) ggml_set_param(sc); else ggml_set_input(sc);
        ggml_set_input(idx); ggml_set_input(c);
        ggml_tensor * w = dsv4_router_pick(ctx, sc, idx, training);
        ggml_tensor * wo = ggml_cont(ctx, w);   // an output of its own: w is a view of the contraction, whose buffer the allocator may reuse
        ggml_set_output(wo);
        ggml_tensor * loss = ggml_sum(ctx, ggml_mul(ctx, wo, c));
        ggml_set_loss(loss);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, true);
        ggml_build_forward_expand(gf, loss);
        if (backward) ggml_build_backward_expand(ctx, gf, nullptr, GGML_TYPE_F32, nullptr);
        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        CHECK(ggml_gallocr_alloc_graph(ga, gf));
        ggml_graph_reset(gf);
        set_f32(sc, scv); set_f32(c, cv);
        ggml_backend_tensor_set(idx, iv.data(), 0, iv.size() * 4);
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        out = backward ? get_f32(ggml_graph_get_grad(gf, sc)) : get_f32(wo);
        ggml_gallocr_free(ga);
        ggml_free(ctx);
    };
    auto maxdiff = [](const std::vector<float> & a, const std::vector<float> & b) { double m = 0; for (size_t i = 0; i < a.size(); ++i) m = std::max(m, (double) std::fabs(a[i] - b[i])); return m; };
    std::vector<float> o;
    run(true,  false, o); const double fw_train = maxdiff(o, want_w);
    run(false, false, o); const double fw_inf   = maxdiff(o, want_w);
    run(true,  true,  o); const double g_train  = maxdiff(o, want_g);
    run(false, true,  o); const double g_inf    = maxdiff(o, want_g);
    printf("  forward max|diff|: training form %.3e, inference form %.3e;  gradient max|diff|: training form %.3e, inference (GET_ROWS) form %.3e\n", fw_train, fw_inf, g_train, g_inf);
    CHECK(fw_train == 0.0 && fw_inf == 0.0);   // bit-identical values
    CHECK(g_train == 0.0);                       // the training form has the exact gradient
    CHECK(g_inf == 0.0);                         // the GET_ROWS form is exact too: ggml_compute_backward used to give a 3-D GET_ROWS a zero gradient (tests/test-get-rows-3d-grad.cpp); the one-hot form stays as the DS4 training form
    ggml_backend_free(cpu);
    printf("  PASS\n");
}

// the training graph on the model directly: no memory object, no ring tensors
static std::vector<float> train_graph_logits(llama_model & m, ggml_backend_t cpu, const std::vector<int32_t> & tok, const std::function<ggml_tensor *(ggml_tensor *, ggml_tensor *)> & lora_mm) {
    const int64_t T = (int64_t) tok.size();
    ggml_init_params ip = { 512u * 1024 * 1024, nullptr, true };
    ggml_context * ctx0 = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 131072, false);
    ggml_tensor * tt = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, T);
    ggml_set_input(tt);
    std::vector<dsv4_attn_state> st(m.hparams.n_layer());
    dsv4_train_inputs in = dsv4_train_make_inputs(ctx0, m.hparams, T, st.data());
    dsv4_graph_ctx g{ m, ctx0, gf };
    g.training = true;
    g.lora_mm  = lora_mm;
    ggml_tensor * logits = build_dsv4_model_graph(g, tt, nullptr, nullptr, st.data(), nullptr);
    ggml_set_output(logits);
    ggml_build_forward_expand(gf, logits);
    std::vector<float> out;
    if (getenv("DSV4_TEST_NODECMP")) {
        // debugging: run the graph node by node on the GPU and the CPU backend and report the nodes whose results differ (the first ones are the culprits)
        ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
        if (!gpu) gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, nullptr);   // Vulkan on a unified-memory APU reports an integrated GPU
        CHECK(gpu != nullptr);
        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
        CHECK(ggml_gallocr_alloc_graph(ga, gf));
        ggml_backend_tensor_set(tt, tok.data(), 0, (size_t) T * 4);
        dsv4_train_upload(in, m.hparams, T);
        int n_report = 0;
        struct ud_t { int * n; } ud = { &n_report };
        ggml_backend_compare_graph_backend(gpu, cpu, gf, [](int idx, ggml_tensor * t1, ggml_tensor * t2, void * u) -> bool {
            if (t1->type != GGML_TYPE_F32 || ggml_is_empty(t1)) return true;
            std::vector<float> a(ggml_nelements(t1)), b(ggml_nelements(t2));
            ggml_backend_tensor_get(t1, a.data(), 0, a.size() * 4);
            ggml_backend_tensor_get(t2, b.data(), 0, b.size() * 4);
            double d = 0, r = 0;
            for (size_t i = 0; i < a.size(); ++i) { const double e = (double) a[i] - b[i]; if (std::isfinite(e)) d += e * e; else d += 1e30; r += (double) b[i] * b[i]; }
            const double nmse = d / std::max(r, 1e-30);
            int * n = ((ud_t *) u)->n;
            if (nmse > 1e-6 && *n < 40) { (*n)++; printf("  node %5d %-14s %-30s ne=[%lld %lld %lld] src0=%s(%s) src1=%s(%s) a0=%g b0=%g nmse %.3e\n", idx, ggml_op_name(t1->op), t1->name, (long long) t1->ne[0], (long long) t1->ne[1], (long long) t1->ne[2], t1->src[0] ? t1->src[0]->name : "", t1->src[0] ? ggml_type_name(t1->src[0]->type) : "", t1->src[1] ? t1->src[1]->name : "", t1->src[1] ? ggml_type_name(t1->src[1]->type) : "", a[0], b[0], nmse); }
            return true;
        }, &ud, nullptr, 0);
         ggml_gallocr_free(ga); ggml_backend_free(gpu); ggml_free(ctx0);
        return {};
    }
    if (getenv("DSV4_TEST_NGL") && atoi(getenv("DSV4_TEST_NGL")) > 0) {
        // the weights live on the GPU (DSV4_TEST_NGL): schedule the graph over the GPU backend and the CPU, as the context does
        ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
        if (!gpu) gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, nullptr);   // Vulkan on a unified-memory APU reports an integrated GPU
        CHECK(gpu != nullptr);
        ggml_backend_t backends[2] = { gpu, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 131072, false, false);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        ggml_backend_tensor_set(tt, tok.data(), 0, (size_t) T * 4);
        dsv4_train_upload(in, m.hparams, T);
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        printf("  train graph on the GPU backend: %d splits\n", ggml_backend_sched_get_n_splits(sched));
        out = get_f32(logits);
        ggml_backend_sched_free(sched);
        ggml_backend_free(gpu);
    } else {
        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        CHECK(ggml_gallocr_alloc_graph(ga, gf));
        ggml_backend_tensor_set(tt, tok.data(), 0, (size_t) T * 4);
        dsv4_train_upload(in, m.hparams, T);
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        out = get_f32(logits);
        ggml_gallocr_free(ga);
    }
    ggml_free(ctx0);
    return out;
}

static double rel_diff(const std::vector<float> & a, const std::vector<float> & ref) {
    CHECK(a.size() == ref.size());
    double d = 0, mx = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double e = std::fabs((double) a[i] - (double) ref[i]);
        if (!(e <= INFINITY)) return INFINITY;
        d = std::max(d, e);
        mx = std::max(mx, (double) std::fabs(ref[i]));
    }
    return d / mx;
}

static double rms_rel(const std::vector<float> & a, const std::vector<float> & ref) {
    double s = 0, r = 0;
    for (size_t i = 0; i < a.size(); ++i) { const double e = (double) a[i] - (double) ref[i]; s += e * e; r += (double) ref[i] * ref[i]; }
    return std::sqrt(s / std::max(r, 1e-300));
}

static void test_forward_equals_inference() {
    printf("train_forward_equals_inference\n");
    llama_model * m = load(path_of);
    llama_context * ctx = make_ctx(m);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, g_threads);
    const auto tok = make_tokens(N_TRAIN, (int) m->vocab.n_tokens());
    const auto ref = inference_logits(ctx, tok);
    const auto got = train_graph_logits(*m, cpu, tok, nullptr);
    // the noise floor of this model: the inference graph against ITSELF with another (equivalent) set of ops. The routed experts are MXFP4 and ggml quantises their input
    // activation to Q8_0, so one ulp of upstream float noise occasionally flips a rounding step of one element (measured in test-deepseek4-model-graph: 1e-3 .. 1e-2 on 150
    // tokens). Fused vs plain inference is the same graph function; its gap is what "equal" means here.
    setenv("LLAMA_DSV4_FUSED", "0", 1);
    llama_context * pctx = make_ctx(m);
    const auto plain = inference_logits(pctx, tok);
    llama_free(pctx);
    unsetenv("LLAMA_DSV4_FUSED");
    const int64_t V = m->vocab.n_tokens();
    if (getenv("DSV4_TEST_NGL") && atoi(getenv("DSV4_TEST_NGL")) > 0) {
        // On the device the logits themselves are not comparable element by element: on Blackwell the CUDA matmul quantises the activations of the MXFP4 routed experts to MXFP4
        // itself (about 2 % nmse per expert matmul against the CPU, measured node by node; test-backend-ops allows 2e-2 for the same reason), the activation simulation and the
        // top-k routing then flip on that noise, and the random tiny model amplifies it (logits max-rel 0.07 .. 0.5, also between the fused and the plain inference graph on the
        // same device). What stays comparable is the mean cross entropy over the positions (the quantity the optimiser sees): the CPU run of the inference graph is the reference,
        // the three device graphs (fused inference, plain inference, training) must land on it. Measured: 3e-4 relative on a build without native FP4 activations (compiled for
        // sm_89), 6e-3 on Blackwell. DSV4_TEST_LOSS_TOL overrides the bound.
        llama_model * mc = load(path_of, 0);
        llama_context * cc = make_ctx(mc);
        const auto cref = inference_logits(cc, tok);
        const std::vector<int32_t> labels(tok.begin() + 1, tok.end());
        auto ce = [&](const std::vector<float> & lg) { return mean_ce(lg, V, labels); };
        const double l_cpu = ce(cref), l_fused = ce(ref), l_plain = ce(plain), l_train = ce(got);
        printf("  mean CE over %d positions: CPU inference %.6f, device inference fused %.6f, plain %.6f, device training graph %.6f\n", N_TRAIN - 1, l_cpu, l_fused, l_plain, l_train);
        printf("  vs the CPU loss: fused %.3e  plain %.3e  training %.3e (relative)\n", std::fabs(l_fused - l_cpu) / l_cpu, std::fabs(l_plain - l_cpu) / l_cpu, std::fabs(l_train - l_cpu) / l_cpu);
        const double tol = getenv("DSV4_TEST_LOSS_TOL") ? atof(getenv("DSV4_TEST_LOSS_TOL")) : 1e-2;
        CHECK(std::fabs(l_fused - l_cpu) < tol * l_cpu);
        CHECK(std::fabs(l_plain - l_cpu) < tol * l_cpu);
        CHECK(std::fabs(l_train - l_cpu) < tol * l_cpu);
        llama_free(cc);
        llama_model_free(mc);
        ggml_backend_free(cpu);
        llama_free(ctx);
        llama_model_free(m);
        printf("  PASS\n");
        return;
    }
    const double r = rel_diff(got, ref), floor_r = rel_diff(plain, ref);
    printf("  train vs inference: max-rel %.3e  rms-rel %.3e;  inference plain vs fused (noise floor): max-rel %.3e\n", r, rms_rel(got, ref), floor_r);
    int bad = 0;
    for (int64_t t = 0; t < N_TRAIN; ++t) {
        bad += (std::max_element(got.begin() + t * V, got.begin() + (t + 1) * V) - got.begin()) != (std::max_element(ref.begin() + t * V, ref.begin() + (t + 1) * V) - ref.begin());
    }
    printf("  argmax differs at %d / %d positions\n", bad, N_TRAIN);
    CHECK(r < 5e-3);   // a wrong mask, rope position or routing weight moves the logits by O(0.1 .. 1)
    CHECK(rms_rel(got, ref) < 5e-4);
    CHECK(bad <= 1);
    ggml_backend_free(cpu);
    llama_free(ctx);
    llama_model_free(m);
    printf("  PASS\n");
}

static void test_adapter_loss_inference_vs_train() {
    printf("adapter_loss_inference_vs_train\n");
    llama_model * m = load(path_of);
    const auto tok = make_tokens(N_TRAIN + 1, (int) m->vocab.n_tokens());
    llama_adapter_lora * a = make_adapter(m, 4, 0.2f);
    // inference loss, adapter attached
    llama_context * ictx = make_ctx(m);
    test_set_adapter_lora(ictx, a, 1.0f);
    const auto lg  = inference_logits(ictx, std::vector<int32_t>(tok.begin(), tok.begin() + N_TRAIN));
    const auto lg0 = [&] { llama_set_adapters_lora(ictx, nullptr, 0, nullptr); return inference_logits(ictx, std::vector<int32_t>(tok.begin(), tok.begin() + N_TRAIN)); }();
    const int64_t V = m->vocab.n_tokens();
    const std::vector<int32_t> labels(tok.begin() + 1, tok.begin() + 1 + N_TRAIN);
    const double l_inf = mean_ce(lg, V, labels), l_base = mean_ce(lg0, V, labels);
    printf("  inference loss with adapter %.6f, without %.6f\n", l_inf, l_base);
    CHECK(std::fabs(l_inf - l_base) > 1e-3);   // the adapter is not a no-op: the inference graph applies it
    llama_free(ictx);
    // training eval pass
    llama_context * tctx = make_ctx(m);
    test_set_adapter_lora(tctx, a, 1.0f);
    sgd_pars pars = { 1e-3f, 0.0f };
    llama_opt_init(tctx, m, opt_params(&pars, GGML_OPT_OPTIMIZER_TYPE_SGD));
    ggml_opt_dataset_t ds = make_dataset(tok);
    const double l_train = eval_loss(tctx, ds);
    printf("  training-graph loss %.6f\n", l_train);
    // CPU: 1e-4. On a device the two graphs differ by the same chaotic noise as in train_forward_equals_inference (measured 5e-4 relative, 2.4e-3 absolute); an adapter that
    // one of the graphs ignores moves the loss by l_inf - l_base (4.6e-2 here), so the device bound is 2.5e-3 relative: 5x the noise, 4x below the signal
    const bool device = getenv("DSV4_TEST_NGL") && atoi(getenv("DSV4_TEST_NGL")) > 0;
    CHECK(std::fabs(l_train - l_inf) < (device ? 2.5e-3 : 1e-4) * std::fabs(l_inf));
    ggml_opt_dataset_free(ds);
    llama_opt_cleanup(tctx);
    llama_free(tctx);
    m->loras.erase(a); delete a;
    llama_model_free(m);
    printf("  PASS\n");
}

// DSV4_TEST_TRACE=<file>: one training step with a per-node trace (op, name, shape, sum, sum|x|, max|x| of every F32 node the scheduler computes) -- run it once on the CPU and once
// with DSV4_TEST_NGL=99 (both with LLAMA_LORA_UNFUSED=1, so the two graphs hold the same nodes) and diff the files to find the first node a device computes wrongly.
static bool trace_node(ggml_tensor * t, bool ask, void * ud) {
    if (ask) return true;
    FILE * f = (FILE *) ud;
    double sum = 0, sabs = 0, mx = 0;
    const bool ok = t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) > 0;
    if (ok) {
        std::vector<float> v(ggml_nelements(t));
        ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4);
        for (float x : v) { sum += x; sabs += std::fabs(x); mx = std::max(mx, (double) std::fabs(x)); }
    }
    fprintf(f, "%s|%s|%lld,%lld,%lld,%lld|%.9e|%.9e|%.9e\n", ggml_op_name(t->op), t->name, (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], sum, sabs, mx);
    return true;
}
static void test_trace_train_step() {
    printf("trace_train_step -> %s\n", getenv("DSV4_TEST_TRACE"));
    FILE * f = fopen(getenv("DSV4_TEST_TRACE"), "w");
    CHECK(f != nullptr);
    setenv("LLAMA_DSV4_ACT_SIM", "none", 1);
    llama_model * m = load(path_of);
    const auto tok = make_tokens(N_TRAIN + 1, (int) m->vocab.n_tokens());
    const char * only_exp = getenv("DSV4_TEST_TRACE_EXPERTS");
    llama_adapter_lora * a = only_exp ? make_adapter(m, 4, 0.05f, 11, EXPERT_TARGETS, 3) : make_adapter(m, 4, 0.05f, 11);
    llama_context * ctx = make_ctx(m);
    test_set_adapter_lora(ctx, a, 1.0f);
    llama_set_eval_callback(ctx, trace_node, f);
    sgd_pars pars = { 1.0f, 0.0f };
    llama_opt_init(ctx, m, opt_params(&pars, GGML_OPT_OPTIMIZER_TYPE_SGD));
    ggml_opt_dataset_t ds = make_dataset(tok);
    train_step(ctx, ds);
    fclose(f);
    ggml_opt_dataset_free(ds);
    llama_opt_cleanup(ctx);
    llama_free(ctx);
    m->loras.erase(a); delete a;
    llama_model_free(m);
    unsetenv("LLAMA_DSV4_ACT_SIM");
    printf("  done\n");
}

// DSV4_TEST_GRAD_OUT=<file> / DSV4_TEST_GRAD_REF=<file>: the ANALYTIC gradient of every LoRA A / B tensor after one SGD step of lr 1 (parameter delta = gradient), written to a file by one
// run (CPU) and compared with the file of another (DSV4_TEST_NGL=99) -- per layer and class (attention / shared expert / compressor / routed expert), A and B apart: norms, ratio, cosine.
// No finite differences (a staircase of Q8 / FP4 expert inputs makes them useless on a real model and each loss evaluation costs a full forward). Both runs should set
// LLAMA_LORA_UNFUSED=1 so both build the same graph. Knobs: DSV4_TEST_GRAD_TARGETS=all|experts|noexperts (default all), DSV4_TEST_GRAD_BZERO=1 starts every B at 0 (a fresh LoRA: dL/dA is then
// exactly 0 and only B learns), DSV4_TEST_GRAD_TEXT=<file> trains on the first window of that text instead of random tokens (DSV4_TEST_GRAD_SKIP=<n> tokens in), DSV4_TEST_GRAD_SCALE (adapter init std, 0.05).
static void grad_write(const char * path, const std::vector<std::pair<std::string, std::vector<float>>> & g) {
    FILE * f = fopen(path, "wb");
    CHECK(f != nullptr);
    for (auto & kv : g) {
        const uint32_t nl = (uint32_t) kv.first.size();
        const uint64_t n  = kv.second.size();
        CHECK(fwrite(&nl, 4, 1, f) == 1 && fwrite(kv.first.data(), 1, nl, f) == nl && fwrite(&n, 8, 1, f) == 1 && fwrite(kv.second.data(), 4, n, f) == n);
    }
    fclose(f);
}
static std::map<std::string, std::vector<float>> grad_read(const char * path) {
    std::map<std::string, std::vector<float>> out;
    FILE * f = fopen(path, "rb");
    CHECK(f != nullptr);
    uint32_t nl;
    while (fread(&nl, 4, 1, f) == 1) {
        std::string name(nl, '\0');
        uint64_t n;
        CHECK(fread(&name[0], 1, nl, f) == nl && fread(&n, 8, 1, f) == 1);
        std::vector<float> v(n);
        CHECK(fread(v.data(), 4, n, f) == n);
        out[name] = std::move(v);
    }
    fclose(f);
    return out;
}
static std::string grad_class(const std::string & nm) {
    if (nm.find("_exps.") != std::string::npos)       return "routed";
    if (nm.find("_shexp.") != std::string::npos)      return "shared";
    if (nm.find("compressor.") != std::string::npos)  return "compress";
    return "attn";
}
static void test_grad_report() {
    printf("grad_report\n");
    setenv("LLAMA_DSV4_ACT_SIM", "none", 1);
    llama_model * m = load(path_of);
    std::vector<int32_t> tok;
    if (const char * tf = getenv("DSV4_TEST_GRAD_TEXT")) {
        FILE * f = fopen(tf, "rb");
        CHECK(f != nullptr);
        std::string text;
        char buf[65536];
        size_t r;
        while ((r = fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, r);
        fclose(f);
        std::vector<llama_token> all(text.size() + 16);
        const int32_t n = llama_tokenize(llama_model_get_vocab(m), text.data(), (int32_t) text.size(), all.data(), (int32_t) all.size(), true, false);
        const int skip = getenv("DSV4_TEST_GRAD_SKIP") ? atoi(getenv("DSV4_TEST_GRAD_SKIP")) : 0;
        CHECK(n >= skip + N_TRAIN + 1);
        tok.assign(all.begin() + skip, all.begin() + skip + N_TRAIN + 1);
    } else {
        tok = make_tokens(N_TRAIN + 1, (int) m->vocab.n_tokens());
    }
    const std::string tg = getenv("DSV4_TEST_GRAD_TARGETS") ? getenv("DSV4_TEST_GRAD_TARGETS") : "all";
    const float scale = getenv("DSV4_TEST_GRAD_SCALE") ? (float) atof(getenv("DSV4_TEST_GRAD_SCALE")) : 0.05f;
    llama_adapter_lora * a = nullptr;
    if (tg == "experts") {
        a = make_adapter(m, 4, scale, 11, EXPERT_TARGETS, 3);
    } else if (tg == "noexperts") {
        a = make_adapter(m, 4, scale, 11, LORA_TARGETS, (int) (sizeof LORA_TARGETS / sizeof LORA_TARGETS[0]) - 3);
    } else {
        a = make_adapter(m, 4, scale, 11);
    }
    std::vector<std::pair<std::string, ggml_tensor *>> params;
    for (auto & kv : a->ab_map) { params.push_back({ kv.first + ".A", kv.second.a }); params.push_back({ kv.first + ".B", kv.second.b }); }
    std::sort(params.begin(), params.end(), [](auto & x, auto & y) { return x.first < y.first; });
    if (getenv("DSV4_TEST_GRAD_BZERO")) {
        for (auto & p : params) if (p.first.size() > 2 && p.first.compare(p.first.size() - 2, 2, ".B") == 0) { std::vector<float> z(ggml_nelements(p.second), 0.0f); set_f32(p.second, z); }
    }
    llama_context * ctx = make_ctx(m);
    test_set_adapter_lora(ctx, a, 1.0f);
    sgd_pars pars = { 1.0f, 0.0f };
    llama_opt_init(ctx, m, opt_params(&pars, GGML_OPT_OPTIMIZER_TYPE_SGD));
    ggml_opt_dataset_t ds = make_dataset(tok);
    std::vector<std::vector<float>> p0;
    for (auto & p : params) p0.push_back(get_f32(p.second));
    const double loss = train_step(ctx, ds);
    printf("  %zu adapter tensors, step loss %.6f\n", params.size(), loss);
    std::vector<std::pair<std::string, std::vector<float>>> grads;
    for (size_t i = 0; i < params.size(); ++i) {
        const auto p1 = get_f32(params[i].second);
        std::vector<float> g(p1.size());
        for (size_t j = 0; j < p1.size(); ++j) g[j] = p0[i][j] - p1[j];
        grads.push_back({ params[i].first, std::move(g) });
    }
    if (const char * o = getenv("DSV4_TEST_GRAD_OUT")) { grad_write(o, grads); printf("  gradients -> %s\n", o); }
    if (const char * rf = getenv("DSV4_TEST_GRAD_REF")) {
        const auto ref = grad_read(rf);
        struct acc { double rr = 0, dd = 0, rd = 0; int n = 0; };
        std::map<std::string, acc> rows, classes;   // key "layer class A|B" and "class A|B"
        for (auto & kv : grads) {
            auto it = ref.find(kv.first);
            CHECK(it != ref.end() && it->second.size() == kv.second.size());
            const std::string & nm = kv.first;
            int layer = -1;
            if (sscanf(nm.c_str(), "blk.%d.", &layer) != 1) layer = -1;
            const std::string ab = nm.substr(nm.size() - 1), cl = grad_class(nm);
            char k1[96], k2[96];
            snprintf(k1, sizeof k1, "L%d %-8s %s", layer, cl.c_str(), ab.c_str());
            snprintf(k2, sizeof k2, "ALL %-8s %s", cl.c_str(), ab.c_str());
            for (acc * ac : { &rows[k1], &classes[k2] }) {
                for (size_t j = 0; j < kv.second.size(); ++j) {
                    const double r = it->second[j], d = kv.second[j];
                    ac->rr += r * r; ac->dd += d * d; ac->rd += r * d;
                }
                ac->n++;
            }
        }
        auto print = [](const std::map<std::string, acc> & t) {
            printf("  %-18s %4s %12s %12s %10s %8s\n", "group", "n", "|g| ref", "|g| dev", "dev/ref", "cosine");
            for (auto & kv : t) {
                const acc & x = kv.second;
                const double nr = std::sqrt(x.rr), nd = std::sqrt(x.dd);
                printf("  %-18s %4d %12.4e %12.4e %10.4f %8.4f\n", kv.first.c_str(), x.n, nr, nd, nr > 0 ? nd / nr : 0.0, nr > 0 && nd > 0 ? x.rd / (nr * nd) : 0.0);
            }
        };
        printf("per layer / class (ref = DSV4_TEST_GRAD_REF, dev = this run)\n");
        print(rows);
        printf("per class over all layers\n");
        print(classes);
    }
    ggml_opt_dataset_free(ds);
    llama_opt_cleanup(ctx);
    llama_free(ctx);
    m->loras.erase(a); delete a;
    llama_model_free(m);
    unsetenv("LLAMA_DSV4_ACT_SIM");
    printf("  done\n");
}

static void test_gradients_match_finite_diff_t(const char * label, const char ** targets, int n_targets) {
    printf("gradients_match_finite_diff (%s)\n", label);
    // the activation simulation is a staircase: a finite difference sees none of the straight-through slope, so the check runs with it off (the graph is the same otherwise)
    setenv("LLAMA_DSV4_ACT_SIM", "none", 1);
    llama_model * m = load(path_of);
    const auto tok = make_tokens(N_TRAIN + 1, (int) m->vocab.n_tokens());
    llama_adapter_lora * a = make_adapter(m, 4, 0.05f, 11, targets, n_targets);
    llama_context * ctx = make_ctx(m);
    test_set_adapter_lora(ctx, a, 1.0f);
    sgd_pars pars = { 1.0f, 0.0f };   // x <- x - 1.0 * grad: the parameter delta IS the gradient
    llama_opt_init(ctx, m, opt_params(&pars, GGML_OPT_OPTIMIZER_TYPE_SGD));
    ggml_opt_dataset_t ds = make_dataset(tok);

    std::vector<std::pair<std::string, ggml_tensor *>> params;
    for (auto & kv : a->ab_map) { params.push_back({ kv.first + ".A", kv.second.a }); params.push_back({ kv.first + ".B", kv.second.b }); }
    std::sort(params.begin(), params.end(), [](auto & x, auto & y) { return x.first < y.first; });
    std::vector<std::vector<float>> p0;
    for (auto & p : params) p0.push_back(get_f32(p.second));

    const double L0 = eval_loss(ctx, ds);
    if (getenv("DSV4_TEST_DBG")) printf("  dbg evals %.6f %.6f %.6f\n", L0, eval_loss(ctx, ds), eval_loss(ctx, ds));
    // gradients: one SGD step with lr 1, then restore
    train_step(ctx, ds);
    std::vector<std::vector<float>> grad(params.size());
    for (size_t i = 0; i < params.size(); ++i) {
        const auto p1 = get_f32(params[i].second);
        grad[i].resize(p1.size());
        for (size_t j = 0; j < p1.size(); ++j) grad[i][j] = p0[i][j] - p1[j];
        set_f32(params[i].second, p0[i]);
    }
    CHECK(std::fabs(eval_loss(ctx, ds) - L0) < 1e-6);   // restored

    // The routed experts are MXFP4 and ggml quantises their input activation to Q8_0 (and the router picks experts discretely), so the loss is a fine staircase of the
    // parameters: along a single tensor's gradient (|g| ~ 1e-2) the true change over a usable step is ~1e-3, below the staircase (~5e-3, measured). The check therefore
    // fits the slope of the loss along the gradient direction of a GROUP of tensors (all the adapters of one layer, then all of them), where the signal is |g_group| * span
    // and the staircase averages out in a least-squares fit over 2K+1 points. The slope along the unit direction u = g / |g| equals |g| exactly when g is the gradient;
    // a wrong gradient in any tensor of the group lowers it (the slope is g . grad_true / |g|). Single tensors are printed for diagnosis, not asserted.
    const int K = getenv("DSV4_TEST_K") ? atoi(getenv("DSV4_TEST_K")) : 12;
    const double span = getenv("DSV4_TEST_SPAN") ? atof(getenv("DSV4_TEST_SPAN")) : 0.3;
    auto fit_slope = [&](const std::vector<size_t> & idx, double gn) {
        double sxy = 0, sxx = 0;
        for (int k = -K; k <= K; ++k) {
            const double sk = span * k / K;
            for (size_t i : idx) {
                std::vector<float> v(p0[i]);
                for (size_t j = 0; j < v.size(); ++j) v[j] = (float) (p0[i][j] + sk * grad[i][j] / gn);
                set_f32(params[i].second, v);
            }
            const double dl = eval_loss(ctx, ds) - L0;
            sxy += sk * dl; sxx += sk * sk;
        }
        for (size_t i : idx) set_f32(params[i].second, p0[i]);
        return sxy / sxx;
    };
    auto norm_of = [&](const std::vector<size_t> & idx) {
        double gn = 0;
        for (size_t i : idx) for (float x : grad[i]) gn += (double) x * x;
        return std::sqrt(gn);
    };
    int n_checked = 0, n_bad = 0, n_dead = 0;
    double worst = 0;
    std::map<std::string, std::vector<size_t>> groups;
    std::vector<size_t> all;
    for (size_t i = 0; i < params.size(); ++i) {
        const std::string & nm = params[i].first;
        groups[nm.substr(0, nm.find('.', 4))].push_back(i);   // "blk.N"
        all.push_back(i);
        ++n_checked;
        printf("  %-34s |grad| %.3e\n", nm.c_str(), norm_of({ i }));
        if (norm_of({ i }) == 0.0) { printf("    <-- DEAD: no gradient reaches this adapter tensor\n"); ++n_dead; }   // an unwired hook gives an exactly zero gradient; a group sum would hide it
    }
    groups["ALL"] = all;
    for (auto & kv : groups) {
        const double gn = norm_of(kv.second);
        if (gn < 1e-4) { printf("  group %-8s |grad| %.2e  <-- BAD (no gradient reaches this layer)\n", kv.first.c_str(), gn); ++n_bad; continue; }
        const double fd = fit_slope(kv.second, gn);
        const double rel = std::fabs(fd - gn) / gn;
        worst = std::max(worst, rel);
        // on a device the same finite difference runs against the device's own loss and gradient (a cross-device gradient comparison is useless here: the routing and the
        // Q8 / FP4 expert-input staircases move the gradient by 10 % (sm_89 build) to 75 % (Blackwell native FP4 activations) between two correct backends); measured on
        // Blackwell: 0.16 total
        const bool device = getenv("DSV4_TEST_NGL") && atoi(getenv("DSV4_TEST_NGL")) > 0;
        const bool bad = rel > (kv.first == "ALL" ? (device ? 0.25 : 0.15) : 0.45);   // staircase noise of the Q8 expert inputs: 1% .. 40% per layer, 9% in total (measured)
        n_bad += bad;
        printf("  group %-8s |grad| %.3e  fd-slope %.3e  rel err %.2e%s\n", kv.first.c_str(), gn, fd, rel, bad ? "  <-- BAD" : "");
    }
    printf("  %d tensors checked in %zu groups, worst group rel err %.3e\n", n_checked, groups.size(), worst);
    CHECK(n_checked >= 20 || (n_targets == 3 && n_checked >= 30));
    CHECK(n_bad == 0);
    CHECK(n_dead == 0);
    ggml_opt_dataset_free(ds);
    llama_opt_cleanup(ctx);
    llama_free(ctx);
    m->loras.erase(a); delete a;
    llama_model_free(m);
    unsetenv("LLAMA_DSV4_ACT_SIM");
    printf("  PASS\n");
}

// ROOT CAUSE test (opt_epoch_iter, cached graph): the eval half of llama_opt_epoch must be a pure loss measurement. It used to run the full backward + optimizer graph
// (gb_opt) with the real learning rate, so every "eval" ubatch stepped the weights, advanced the AdamW iteration and moved the momenta. Everything here runs with a LARGE
// lr and without any lr-vanishing trick: if the eval touched the optimizer, the adapter would move.
static std::vector<std::vector<float>> snapshot(const std::vector<ggml_tensor *> & ts) { std::vector<std::vector<float>> r; for (auto * t : ts) r.push_back(get_f32(t)); return r; }
static double max_abs_diff(const std::vector<std::vector<float>> & a, const std::vector<std::vector<float>> & b) {
    double d = 0;
    for (size_t i = 0; i < a.size(); ++i) for (size_t j = 0; j < a[i].size(); ++j) d = std::max(d, (double) std::fabs(a[i][j] - b[i][j]));
    return d;
}
static std::vector<ggml_tensor *> adapter_tensors(llama_adapter_lora * a) {
    std::vector<std::pair<std::string, ggml_tensor *>> named;
    for (auto & kv : a->ab_map) { named.push_back({ kv.first + ".A", kv.second.a }); named.push_back({ kv.first + ".B", kv.second.b }); }
    std::sort(named.begin(), named.end(), [](auto & x, auto & y) { return x.first < y.first; });
    std::vector<ggml_tensor *> r;
    for (auto & n : named) r.push_back(n.second);
    return r;
}
static void test_eval_changes_nothing() {
    printf("eval_pass_changes_nothing\n");
    llama_model * m = load(path_of);
    const auto tok = make_tokens(N_TRAIN + 1, (int) m->vocab.n_tokens());
    for (int opt = 0; opt < 2; ++opt) {
        const bool adamw = opt == 1;
        // A: train, EVAL x3, train.   B: train, train.   The eval passes must leave no trace: A == B parameter for parameter.
        const bool device = getenv("DSV4_TEST_NGL") && atoi(getenv("DSV4_TEST_NGL")) > 0;
        std::vector<std::vector<float>> final_p[3];   // [2]: a repeat of B, on a device only (the run-to-run noise floor of identical runs)
        double eval_losses[3] = { 0, 0, 0 };
        for (int variant = 0; variant < (device ? 3 : 2); ++variant) {
            llama_adapter_lora * a = make_adapter(m, 4, 0.05f);
            llama_context * ctx = make_ctx(m);
            test_set_adapter_lora(ctx, a, 1.0f);
            sgd_pars pars = { adamw ? 2e-2f : 0.5f, 0.0f };   // large: an eval that stepped would move the adapter visibly
            llama_opt_init(ctx, m, opt_params(&pars, adamw ? GGML_OPT_OPTIMIZER_TYPE_ADAMW : GGML_OPT_OPTIMIZER_TYPE_SGD));
            ggml_opt_dataset_t ds = make_dataset(tok);
            const auto ts = adapter_tensors(a);
            train_step(ctx, ds);
            if (variant == 0) {
                const auto before = snapshot(ts);
                for (int k = 0; k < 3; ++k) eval_losses[k] = eval_loss(ctx, ds);
                const double moved = max_abs_diff(before, snapshot(ts));
                printf("  %s: three eval passes moved the adapter by max |dp| = %.3e\n", adamw ? "adamw" : "sgd  ", moved);
                CHECK(moved == 0.0);
                CHECK(std::fabs(eval_losses[0] - eval_losses[1]) < 1e-6 && std::fabs(eval_losses[1] - eval_losses[2]) < 1e-6);
            }
            train_step(ctx, ds);
            final_p[variant] = snapshot(ts);
            ggml_opt_dataset_free(ds);
            llama_opt_cleanup(ctx);
            llama_free(ctx);
            m->loras.erase(a); delete a;
        }
        const double d = max_abs_diff(final_p[0], final_p[1]);
        printf("  %s: train/eval/eval/eval/train vs train/train: max |dp| = %.3e\n", adamw ? "adamw" : "sgd  ", d);
        // bit for bit on the CPU: the eval passes advanced no optimizer state (iteration count, momenta, accumulators). On a device the training steps themselves are not
        // reproducible bit for bit (atomics in the backward kernels): SGD differs by 9e-5 between two identical train/train runs (measured), the bound there sits between
        // that noise and the signal of one leaked step (2.2e-2 at lr 0.5, see the eval fix in ggml-opt). AdamW normalises: a gradient component of ~0 whose sign flips with
        // the noise still moves by about the lr (see the noise floor line printed above), so one leaked Adam step is not distinguishable from the noise there; on a device only the
        // part above (the eval passes themselves move nothing) is asserted for AdamW, the CPU run asserts the full bit identity.
        if (device) {
            printf("  %s: noise floor, train/train vs train/train again: max |dp| = %.3e\n", adamw ? "adamw" : "sgd  ", max_abs_diff(final_p[1], final_p[2]));
            if (!adamw) CHECK(d < 2e-3);
        } else {
            CHECK(d == 0.0);
        }
    }
    llama_model_free(m);
    printf("  PASS\n");
}

static void test_gradients_match_finite_diff() {
    test_gradients_match_finite_diff_t("all targets", LORA_TARGETS, (int) (sizeof LORA_TARGETS / sizeof LORA_TARGETS[0]));
}
// the routed experts alone: the gradient that reaches A / B of ffn_{gate,up,down}_exps (shared across the experts of a tensor) through mul_mat_id's src1 path
static void test_expert_lora_gradients_match_finite_diff() {
    test_gradients_match_finite_diff_t("routed experts only", EXPERT_TARGETS, 3);
}

static void test_loss_decreases_t(const char * label, const char ** targets, int n_targets) {
    printf("loss_decreases_20_steps (%s)\n", label);
    llama_model * m = load(path_of);
    const auto tok = make_tokens(N_TRAIN + 1, (int) m->vocab.n_tokens());
    double first = 0, last = 0, ctl_first = 0, ctl_last = 0;
    for (int control = 0; control < 2; ++control) {
        llama_adapter_lora * a = make_adapter(m, 4, 0.02f, 11, targets, n_targets);
        llama_context * ctx = make_ctx(m);
        test_set_adapter_lora(ctx, a, 1.0f);
        sgd_pars pars = { control ? 0.0f : 2e-2f, 0.0f };
        llama_opt_params op = opt_params(&pars, GGML_OPT_OPTIMIZER_TYPE_ADAMW);
        if (control) {
            pars.lr = 1e-12f;   // lr 0 is refused by the optimizer (alpha > 0 is asserted): an lr this small moves nothing, it is the frozen-adapter control, not an eval workaround
        }
        llama_opt_init(ctx, m, op);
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
    CHECK(last < first * 0.9);                       // a real decrease
    CHECK(std::fabs(ctl_last - ctl_first) < 1e-4);   // the same loop with a frozen adapter does not move: the decrease is the adapter learning
    llama_model_free(m);
    printf("  PASS\n");
}

static void test_loss_decreases() {
    test_loss_decreases_t("all targets", LORA_TARGETS, (int) (sizeof LORA_TARGETS / sizeof LORA_TARGETS[0]));
}
static void test_expert_lora_loss_decreases() {
    test_loss_decreases_t("routed experts only", EXPERT_TARGETS, 3);
}

static void test_cautious_adamw4bit_loss_decreases() {
    printf("test_cautious_adamw4bit_loss_decreases...\n");
    llama_model * m = load(path_of);
    const auto tok = make_tokens(N_TRAIN + 1, (int) m->vocab.n_tokens(), 11);
    auto run_one = [&](bool cautious, int q8_block, double * out_l0) -> double {
        llama_adapter_lora * a = make_adapter(m, 4, 0.02f, 11, EXPERT_TARGETS, 3);
        llama_context * ctx = make_ctx(m);
        test_set_adapter_lora(ctx, a, 1.0f);
        sgd_pars pars = { 2e-2f, 0.0f };
        llama_opt_params op = opt_params(&pars, GGML_OPT_OPTIMIZER_TYPE_ADAMW4BIT);
        op.cautious = cautious;
        op.q8_block = q8_block;
        llama_opt_init(ctx, m, op);
        ggml_opt_dataset_t ds = make_dataset(tok);
        double l0 = 0, l = 0;
        for (int step = 0; step < 12; ++step) {
            l = train_step(ctx, ds);
            if (step == 0) l0 = l;
        }
        ggml_opt_dataset_free(ds);
        llama_opt_cleanup(ctx);
        llama_free(ctx);
        m->loras.erase(a); delete a;
        *out_l0 = l0;
        return l;
    };
    double l0_c = 0, l0_p = 0;
    const double l_cautious = run_one(true,  128, &l0_c);
    const double l_plain    = run_one(false, 128, &l0_p);
    printf("  cautious adamw4bit: %.5f -> %.5f   plain adamw4bit: %.5f -> %.5f\n", l0_c, l_cautious, l0_p, l_plain);
    CHECK(std::isfinite(l_cautious) && std::isfinite(l_plain));
    CHECK(l_cautious < l0_c * 0.95);
    CHECK(l_plain    < l0_p * 0.95);
    CHECK(std::fabs(l_cautious - l_plain) > 1e-2);  // confirms llama_opt_params::cautious reached ggml_opt_params (well above device noise)
    llama_model_free(m);
    printf("  PASS\n");
}

int main() {
    ggml_log_set(quiet_log, nullptr);
    const char * dir = getenv("DSV4_TEST_GGUF");
    if (!dir || !*dir) { printf("SKIP (DSV4_TEST_GGUF not set)\n"); return 0; }
    path_of = std::string(dir) + "/dsv4-tiny-f32.gguf";
    llama_backend_init();
    const char * only = getenv("DSV4_TEST_ONLY");
    auto run = [&](const char * name, void (*fn)()) { if (!only || strstr(name, only)) fn(); };
    if (getenv("DSV4_TEST_TRACE")) { test_trace_train_step(); return 0; }
    if (getenv("DSV4_TEST_GRAD_OUT") || getenv("DSV4_TEST_GRAD_REF")) { test_grad_report(); return 0; }
    run("gate", test_gate);
    run("actq_backward_is_ste", test_actq_backward);
    run("router_pick_has_gradient", test_router_pick_gradient);
    run("train_forward_equals_inference", test_forward_equals_inference);
    run("adapter_loss_inference_vs_train", test_adapter_loss_inference_vs_train);
    run("gradients_match_finite_diff", test_gradients_match_finite_diff);
    run("expert_lora_gradients_match_finite_diff", test_expert_lora_gradients_match_finite_diff);
    run("eval_pass_changes_nothing", test_eval_changes_nothing);
    run("loss_decreases_20_steps", test_loss_decreases);
    run("expert_lora_loss_decreases", test_expert_lora_loss_decreases);
    run("cautious_adamw4bit_loss_decreases", test_cautious_adamw4bit_loss_decreases);
    printf("ALL PASS\n");
    return 0;
}
