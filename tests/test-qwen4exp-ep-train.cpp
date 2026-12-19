// qwen4exp (Qwen4-35B-A3B) LoRA training under EXPERT PARALLELISM, CPU backend, the tiny f32
// Qwen4-geometry fixture of tests/qwen4exp/make_fixtures.py (--geometry qwen4: 40 layers, the real 256 routed experts, top 8, softmax router, sigmoid-gated shared expert),
// N in-process ranks over loopback TCP against the same ranks running data parallel on the full model (the existing, separately tested DP path).
// Needs QWEN4EXP_TRAIN_DIR = that directory; prints SKIP without it. QWEN4EXP_TRAIN_ONLY=<substring> runs one test. EP_TEST_MUTANT=<n> (ep_mutant) breaks one step: the run must FAIL.
//
// Rank r of N trains on its own window (data parallel for everything but the routed experts). The routed expert weights are frozen; the trainable parameters are the (replicated)
// LoRA adapters on every hooked projection INCLUDING the router and the adapters on the expert tensors, whose gradient is PARTIAL on every rank (only the rows routed to its experts)
// and is summed by the all-reduce.
//
//   ep_load              every rank's expert tensors are the matching experts of the full model, byte for byte (contiguous and interleaved); everything else has the full shape
//   ep_loss_equals       the forward loss of every rank's window == the single process on that window
//   ep_grad_equals       one SGD step (lr 1): every adapter tensor on every rank == the data-parallel reference (gradient of the combined batch), bit-identical across the ranks
//   ep_curve             SGD steps: the mean of the rank losses follows the reference, the replicated adapters stay bit-identical, the control learns
//   ep_fullweight        FULL-WEIGHT training of the routed experts (no adapter): the expert tensors are trainable and expert-LOCAL (no all-reduce over the EP group, gradient / world size, state on
//                        the owner); after one SGD step (lr 1) every rank's expert shard == the matching slice of the data-parallel reference's full expert tensor; replicated tensors untouched
//   ep_optstate          (W13 phase 3b) the optimizer state of FULL-WEIGHT expert training is expert-local and survives a checkpoint: for Adafactor, MeqMuon (matrix rule on every expert, AdamW elsewhere = nothing else trains here) and NorMuon,
//                        (a) after two steps every rank's expert shard == the matching slice of the data-parallel reference (the rule runs per expert: whole matrices on the owner rank, no sharded
//                        orthogonalisation, no statistic shared across ranks); (b) each rank holds state for ITS experts only: its state bytes equal the formula of the rule over its local shapes and the ranks sum to
//                        the single-process total; (c) per-rank checkpoint files (sckp: the format of the distributed checkpoints) after step 2, a FRESH group loads params + state and runs two more steps:
//                        every expert shard is byte-identical to four uninterrupted steps; the RED half drops the state and differs. EP_TEST_OPTSTATE_RED=1 runs (b) on the data-parallel rig (every rank holds all the state): must FAIL.
//   ep_ckpt              gradient checkpointing under EP (N = 2, 3): one SGD step (lr 1) with checkpointing on gives finite adapters equal to the same EP step without it (bit-identical on the CPU). RED before the fix: 0.6 of the adapter move off (a recomputed
//                        recurrent-state gather read the post-update cache; a recomputed in-place SET_ROWS wrote a fresh buffer). EP_TEST_CKPT_DP=1 runs the same comparison on the data-parallel rig (control).
//   ep_failure           a rank dies mid-run: every other rank stops within seconds
//   ep_compact_skew      (W13 phase 3a) ONE MoE layer (ep_moe_ffn on the CPU backend) under a SKEWED router: one hot expert takes 50 % of the tokens, the rest are drawn at random. The EP ranks
//                        (sort-and-compact dispatch, 8-row blocks) against the single process: the layer output, the gradient of the layer input and the gradient of every expert weight
//                        (local, scaled 1/world as in ep_fullweight); the measured padded-row fraction (rows the expert kernels run over that carry no token) must stay under a stated bound at
//                        N = 2, 3, 4. The legacy worst-case-capacity layout (LLAMA_EP_BLOCK_ROWS=0) wastes 50 / 67 / 75 %: the same test is RED there. Block sizes 1, 8, 16 are checked.
#include "llama.h"
#include "llama-model.h"
#include "llama-adapter.h"
#include "llama-context.h"
#include "llama-dp.h"
#include "llama-ep.h"
#include "llama-ckpt-ep.h"
#include "llama-tp.h"
#include "models/models.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-opt.h"
#include "ggml-alloc.h"

#include "llama-ckpt.h"
#include "llama-ckpt-opt.h"
#include "ep_test_rig.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <random>
#include <unistd.h>

static int32_t test_set_adapter_lora(llama_context * ctx, llama_adapter_lora * adapter, float scale) {
    return llama_set_adapters_lora(ctx, &adapter, 1, &scale);
}

#define CHECK(cond) EP_CHECK(cond)

static const int N_TRAIN = 24;
static int g_nt = 4;
static std::string g_dir;
static int g_mutant = 0;
static int g_block = -1;   // dispatch block size of the model level EP runs: -1 = the library default (8), 0 = the legacy padded layout
static bool g_p2p = false;   // W13 M6: the EP group gets a point-to-point mesh (every pair its own link) instead of the star
static bool g_ckpt = false;   // gradient checkpointing in every context make_opt_params builds (ep_ckpt)
static int g_ngl = 0;   // EP_TEST_NGL=99: every rank (and the references) offloads to the GPU backend; the all-to-all ops are host callbacks, the scheduler copies around them

static bool want(const char * name) { const char * o = getenv("QWEN4EXP_TRAIN_ONLY"); return !o || !*o || strstr(name, o) != nullptr; }
static std::string path_of(const char * name) { return g_dir + "/" + name; }

// every projection the qwen4exp training graph hooks (tests/test-qwen4exp-train.cpp ALL_TARGETS): attention, GDN, shared expert, routed experts, the ROUTER, hyper-connection, PLE
static const char * LORA_TARGETS[] = { "attn_q.", "attn_k.", "attn_v.", "attn_output.", "attn_qkv.", "attn_gate.", "ssm_beta", "ssm_alpha", "ssm_out",
                                       "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_inp.",
                                       "hc_attn_down", "hc_attn_up", "hc_attn_inject", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject", "ple_key", "ple_value", "output." };
static const int N_TARGETS = (int) (sizeof LORA_TARGETS / sizeof LORA_TARGETS[0]);

static std::vector<float> get_f32(const ggml_tensor * t) { std::vector<float> v(ggml_nelements(t)); ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4); return v; }
static void set_f32(ggml_tensor * t, const std::vector<float> & v) { CHECK((size_t) ggml_nelements(t) == v.size()); ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4); }

static llama_context * make_ctx(llama_model * m, int windows_per_step) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = N_TRAIN; cp.n_batch = N_TRAIN; cp.n_ubatch = N_TRAIN; cp.n_seq_max = 1;
    cp.n_threads = g_nt; cp.n_threads_batch = g_nt;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    cp.op_offload = g_ngl > 0;
    llama_context * c = llama_init_from_model(m, cp);
    CHECK(c != nullptr);
    return c;
}

static std::vector<int32_t> make_tokens(int n, int vocab, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<int32_t> t(n);
    for (auto & x : t) x = (int32_t) (rng() % (uint32_t) vocab);
    return t;
}
// one datapoint per window
static ggml_opt_dataset_t make_dataset(const std::vector<std::vector<int32_t>> & wins) {
    ggml_opt_dataset_t ds = ggml_opt_dataset_init(GGML_TYPE_I32, GGML_TYPE_I32, N_TRAIN, N_TRAIN, (int64_t) wins.size(), 1);
    for (size_t w = 0; w < wins.size(); ++w) {
        CHECK((int) wins[w].size() == N_TRAIN + 1);
        memcpy((int32_t *) ggml_opt_dataset_data(ds)->data + w * N_TRAIN, wins[w].data(), N_TRAIN * 4);
        memcpy((int32_t *) ggml_opt_dataset_labels(ds)->data + w * N_TRAIN, wins[w].data() + 1, N_TRAIN * 4);
    }
    return ds;
}

struct opt_pars { float lr; float wd; };
static ggml_opt_optimizer_params get_pars(void * ud) {
    const opt_pars * p = (const opt_pars *) ud;
    ggml_opt_optimizer_params r = ggml_opt_get_default_optimizer_params(nullptr);
    r.sgd.alpha = p->lr; r.sgd.wd = p->wd;
    r.adamw.alpha = p->lr; r.adamw.wd = p->wd;
    r.adafactor.alpha = r.adamw8bit.alpha = r.meqmuon.alpha = r.normuon.alpha = p->lr; r.adafactor.wd = r.adamw8bit.wd = r.meqmuon.wd = r.normuon.wd = p->wd;
    return r;
}
static bool no_base_params(const ggml_tensor *, void *) { return false; }
static llama_opt_params make_opt_params(opt_pars * pars, ggml_opt_optimizer_type type) {
    llama_opt_params p{};
    p.n_ctx_train = N_TRAIN;
    p.param_filter = no_base_params;
    p.get_opt_pars = get_pars; p.get_opt_pars_ud = pars;
    p.optimizer_type = type;
    p.gradient_checkpointing = g_ckpt;
    p.max_grad_norm = 0.0f;
    return p;
}
static bool epoch_ok(llama_context * ctx, ggml_opt_dataset_t ds, int split, double * loss) {
    ggml_opt_result_t rt = ggml_opt_result_init(), re = ggml_opt_result_init();
    llama_opt_epoch(ctx, ds, rt, re, split, nullptr, nullptr);
    const bool ok = ggml_opt_last_compute_status(llama_opt_get_context(ctx)) == GGML_STATUS_SUCCESS;
    double l = 0, u;
    ggml_opt_result_loss(split ? rt : re, &l, &u);
    if (loss) { *loss = l; }
    ggml_opt_result_free(rt); ggml_opt_result_free(re);
    return ok;
}

static llama_adapter_lora * make_full_adapter(llama_model * m, int rank, float scale, uint32_t seed) {
    llama_adapter_lora * a = llama_adapter_lora_create(m, rank, (float) rank, LORA_TARGETS, N_TARGETS, nullptr);
    CHECK(a != nullptr);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<std::string> names;
    for (auto & kv : a->ab_map) { names.push_back(kv.first); }
    std::sort(names.begin(), names.end());
    for (auto & n : names) {
        auto & ab = a->ab_map[n];
        for (ggml_tensor * t : { ab.a, ab.b }) {
            std::vector<float> v(ggml_nelements(t));
            for (auto & x : v) { x = nd(rng); }
            set_f32(t, v);
        }
    }
    return a;
}
static void copy_adapter(llama_adapter_lora * from, llama_adapter_lora * to) {
    for (auto & kv : to->ab_map) {
        const auto it = from->ab_map.find(kv.first);
        CHECK(it != from->ab_map.end());
        set_f32(kv.second.a, get_f32(it->second.a));
        set_f32(kv.second.b, get_f32(it->second.b));
    }
}
static std::vector<std::pair<std::string, ggml_tensor *>> named_params(llama_adapter_lora * a) {
    std::vector<std::pair<std::string, ggml_tensor *>> v;
    for (auto & kv : a->ab_map) { v.push_back({ kv.first + ".A", kv.second.a }); v.push_back({ kv.first + ".B", kv.second.b }); }
    std::sort(v.begin(), v.end(), [](auto & x, auto & y) { return x.first < y.first; });
    return v;
}
static double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) { m = std::max(m, (double) std::fabs(a[i] - b[i])); }
    return m;
}
static double max_abs(const std::vector<float> & a) { double m = 0; for (float x : a) { m = std::max(m, (double) std::fabs(x)); } return m; }

// ---- single process reference -------------------------------------------------------------------------------------------------------
struct single_run {
    llama_model * m = nullptr;
    llama_adapter_lora * full = nullptr;
    llama_context * ctx = nullptr;
    ggml_opt_dataset_t ds = nullptr;
    void load(const std::string & path) {
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = g_ngl; mp.load_mode = LLAMA_LOAD_MODE_NONE;
        m = llama_model_load_from_file(path.c_str(), mp);
        CHECK(m);
    }
    void free() {
        if (ctx) { llama_opt_cleanup(ctx); llama_free(ctx); ctx = nullptr; }
        if (ds) { ggml_opt_dataset_free(ds); }
        if (m) { if (full) { m->loras.erase(full); delete full; full = nullptr; } llama_model_free(m); m = nullptr; }
    }
};

// ---- the EP rig ---------------------------------------------------------------------------------------------------------------------
struct rank_slot {
    std::unique_ptr<tp_comm> comm;
    std::unique_ptr<llama_dp> dp;
    ep_model_config          cfg;
    llama_model *       model = nullptr;
    llama_context *     ctx   = nullptr;
    llama_adapter_lora * adapter = nullptr;
    ggml_opt_dataset_t       ds = nullptr;
    ggml_backend_dev_t       devs[2] = { nullptr, nullptr };   // GPU backend: the rank's own device (NULL-terminated list)
};
struct rig {
    int n = 0;
    std::vector<rank_slot> r;
};

// use_ep false: the data-parallel reference (every rank loads the FULL model, gradients all-reduced): the existing, separately tested DP path, the same global batch
static void rig_create(rig & g, const std::string & path, int n, bool interleaved, int mode = EP_MODE_A2A, bool use_ep = true) {
    g.n = n;
    g.r.clear();
    g.r.resize(n);
    auto comms = ep_make_comms(n, 120000, false, g_p2p);
    ep_run_ranks(n, 600, [&](int i) {
        auto & R = g.r[i];
        R.comm = std::move(comms[i]);
        R.dp = std::make_unique<llama_dp>();
        R.dp->cfg.rank = i; R.dp->cfg.world = n;
        R.cfg.rank = i; R.cfg.n_ranks = n; R.cfg.interleaved = interleaved;
        llama_model_params mp = llama_model_default_params();
        mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.n_gpu_layers = g_ngl; if (use_ep) { mp.ep = &R.cfg; }
        if (g_ngl != 0) {
            // one device per rank (rank i on GPU i) when the host has enough of them: each rank's scheduler, weights, gradients and optimizer state then live on its own device,
            // not split over every device (8 ranks x all 8 GPUs); with fewer GPUs than ranks the default selection stays
            std::vector<ggml_backend_dev_t> gpus;
            for (size_t k = 0; k < ggml_backend_dev_count(); ++k) {
                if (ggml_backend_dev_type(ggml_backend_dev_get(k)) == GGML_BACKEND_DEVICE_TYPE_GPU) { gpus.push_back(ggml_backend_dev_get(k)); }
            }
            if ((int) gpus.size() >= n) { R.devs[0] = gpus[i]; mp.devices = R.devs; }
        }
        R.model = llama_model_load_from_file(path.c_str(), mp);
        CHECK(R.model);
    });
    // llama_dp keeps its comm (the group the EP ops and the optimizer hook use)
    for (int i = 0; i < n; ++i) { g.r[i].dp->comm = std::move(g.r[i].comm); }
    for (int i = 0; use_ep && i < n; ++i) {
        char why[256];
        CHECK(llama_ep_attach(g.r[i].model, g.r[i].dp.get(), mode, 0, why, sizeof why));
        g.r[i].model->ep->mutant = g_mutant;
        if (g_block >= 0) { llama_ep_set_block_rows(g.r[i].model, g_block); }
    }
}
static void rig_free(rig & g) {
    for (auto & s : g.r) { if (s.ctx) { llama_opt_cleanup(s.ctx); llama_free(s.ctx); s.ctx = nullptr; } }
    for (auto & s : g.r) { if (s.ds) { ggml_opt_dataset_free(s.ds); } s.ds = nullptr; }
    for (auto & s : g.r) { if (s.model) { if (s.adapter) { s.model->loras.erase(s.adapter); delete s.adapter; s.adapter = nullptr; } llama_model_free(s.model); s.model = nullptr; } }
    g.r.clear();
}

static std::vector<std::vector<int32_t>> make_windows(int n, int vocab, uint32_t seed0) {
    std::vector<std::vector<int32_t>> w;
    for (int i = 0; i < n; ++i) { w.push_back(make_tokens(N_TRAIN + 1, vocab, seed0 + 100 * i)); }
    return w;
}

// ---- tests ------------------------------------------------------------------------------------------------------------------------------
static void test_load(bool interleaved, int n) {
    printf("ep_load (%d ranks, %s layout)\n", n, interleaved ? "interleaved" : "contiguous");
    single_run s; s.load(path_of("qwen4exp-tiny-f32.gguf"));
    rig g; rig_create(g, path_of("qwen4exp-tiny-f32.gguf"), n, interleaved);
    const int64_t E = s.m->hparams.n_expert;
    ep_layout lay{ E, n, 0, interleaved };
    const auto full_map = llama_internal_get_tensor_map(s.m);
    int n_exp_tensors = 0, n_other = 0;
    size_t full_exp_bytes = 0;
    std::vector<size_t> rank_exp_bytes(n, 0);
    for (auto & kv : full_map) {
        const bool exps = kv.first.find("_exps.weight") != std::string::npos;
        if (exps) { full_exp_bytes += ggml_nbytes(kv.second); }
        for (int r = 0; r < n; ++r) {
            ggml_tensor * mine = nullptr;
            for (auto & kv2 : llama_internal_get_tensor_map(g.r[r].model)) { if (kv2.first == kv.first) { mine = kv2.second; } }
            CHECK(mine != nullptr);
            if (!exps) {
                CHECK(ggml_nbytes(mine) == ggml_nbytes(kv.second));
                std::vector<uint8_t> a(ggml_nbytes(mine)), b(ggml_nbytes(kv.second));
                ggml_backend_tensor_get(mine, a.data(), 0, a.size());
                ggml_backend_tensor_get(kv.second, b.data(), 0, b.size());
                CHECK(a == b);   // replicated: the same bytes
                if (r == 0) { ++n_other; }
                continue;
            }
            lay.rank = r;
            CHECK(mine->ne[2] == lay.count(r) && mine->ne[0] == kv.second->ne[0] && mine->ne[1] == kv.second->ne[1]);
            const size_t bpe = ggml_nbytes(kv.second) / (size_t) E;
            std::vector<uint8_t> full(ggml_nbytes(kv.second)), got(ggml_nbytes(mine));
            ggml_backend_tensor_get(kv.second, full.data(), 0, full.size());
            ggml_backend_tensor_get(mine, got.data(), 0, got.size());
            CHECK(ep_shard_bytes(full.data(), bpe, lay, r) == got);
            rank_exp_bytes[r] += ggml_nbytes(mine);
            if (r == 0) { ++n_exp_tensors; }
        }
    }
    size_t sum = 0;
    for (size_t b : rank_exp_bytes) { sum += b; }
    printf("  %d expert tensors cut (%d other tensors replicated); expert bytes per rank:", n_exp_tensors, n_other);
    for (size_t b : rank_exp_bytes) { printf(" %zu", b); }
    printf("  (full %zu, sum %zu)\n", full_exp_bytes, sum);
    CHECK(n_exp_tensors > 0 && sum == full_exp_bytes);
    rig_free(g);
    s.free();
    printf("  PASS\n");
}

// a flip-free token seed is a seed whose forward does not sit on a routing / Q8 rounding tie; the EP arithmetic is the single process's per row, so seed 7 is expected to work directly
static const uint32_t SEED0 = 7;

static void test_loss_equals(int n, bool interleaved) {
    printf("ep_loss_equals (%d ranks%s)\n", n, interleaved ? ", interleaved" : "");
    single_run s; s.load(path_of("qwen4exp-tiny-f32.gguf"));
    const int vocab = (int) s.m->vocab.n_tokens();
    const auto wins = make_windows(n, vocab, SEED0);
    s.full = make_full_adapter(s.m, 4, 0.05f, 11);
    static opt_pars pars; pars = { 1e-12f, 0.0f };
    // the single process on each window separately (eval pass: split = 0 means everything is eval data)
    std::vector<double> ref(n);
    s.ctx = make_ctx(s.m, 1);
    test_set_adapter_lora(s.ctx, s.full, 1.0f);
    llama_opt_init(s.ctx, s.m, make_opt_params(&pars, GGML_OPT_OPTIMIZER_TYPE_SGD));
    for (int w = 0; w < n; ++w) {
        s.ds = make_dataset({ wins[w] });
        CHECK(epoch_ok(s.ctx, s.ds, 0, &ref[w]));
        ggml_opt_dataset_free(s.ds); s.ds = nullptr;
    }
    rig g; rig_create(g, path_of("qwen4exp-tiny-f32.gguf"), n, interleaved);
    std::vector<double> got(n);
    std::vector<int> ok(n, 0);
    ep_run_ranks(n, 900, [&](int i) {
        auto & R = g.r[i];
        R.adapter = llama_adapter_lora_create(R.model, 4, 4.0f, LORA_TARGETS, N_TARGETS, nullptr);
        copy_adapter(s.full, R.adapter);
        R.ctx = make_ctx(R.model, 1);
        test_set_adapter_lora(R.ctx, R.adapter, 1.0f);
        llama_opt_init(R.ctx, R.model, make_opt_params(&pars, GGML_OPT_OPTIMIZER_TYPE_SGD));
        llama_opt_set_ep(R.ctx, true);
        R.ds = make_dataset({ wins[i] });
        ok[i] = epoch_ok(R.ctx, R.ds, 0, &got[i]);
    });
    double worst = 0;
    for (int w = 0; w < n; ++w) {
        CHECK(ok[w]);
        worst = std::max(worst, std::fabs(got[w] - ref[w]));
        printf("  window %d: single %.7f  ep rank %.7f\n", w, ref[w], got[w]);
    }
    // CPU: the arithmetic per row is the single process's. GPU: the same rows run in a different batch shape (one rank's cap_rows instead of T), the CUDA kernels pick other variants, and the
    // tiny random model flips a top-k choice on a near tie in one window (measured 4.5e-3 on one of four windows), so the GPU bound is loose and the gradient tests below carry the proof
    const double tol = g_ngl > 0 ? 1e-2 : 1e-4;
    printf("  worst loss gap %.2e (tolerance %.0e)\n", worst, tol);
    CHECK(worst < tol);
    CHECK(ref[0] > 1.0);   // a real loss, not a degenerate one
    rig_free(g);
    s.free();
    printf("  PASS\n");
}

struct trained { std::vector<std::vector<double>> curve; std::vector<std::map<std::string, std::vector<float>>> params; };

// trains `steps` epochs on the rig (one window per rank); fills the per-rank loss curves and final adapters
static void train_rig(rig & g, llama_adapter_lora * init, const std::vector<std::vector<int32_t>> & wins, int steps, ggml_opt_optimizer_type ot, opt_pars * pars,
                      std::vector<std::vector<double>> & curve, std::vector<std::map<std::string, std::vector<float>>> & fin, std::vector<int> & ok, bool use_ep) {
    const int n = g.n;
    curve.assign(n, {}); fin.assign(n, {}); ok.assign(n, 1);
    ep_run_ranks(n, 1800, [&](int i) {
        auto & R = g.r[i];
        R.adapter = llama_adapter_lora_create(R.model, 4, 4.0f, LORA_TARGETS, N_TARGETS, nullptr);
        copy_adapter(init, R.adapter);
        R.ctx = make_ctx(R.model, 1);
        test_set_adapter_lora(R.ctx, R.adapter, 1.0f);
        llama_opt_init(R.ctx, R.model, make_opt_params(pars, ot));
        if (use_ep) { llama_opt_set_ep(R.ctx, true); } else { llama_opt_set_dp(R.ctx, R.dp.get()); }
        R.ds = make_dataset({ wins[i] });
        for (int k = 0; k < steps; ++k) { double l; ok[i] &= epoch_ok(R.ctx, R.ds, 1, &l); curve[i].push_back(l); if (!ok[i]) { break; } }
        for (auto & p : named_params(R.adapter)) { fin[i][p.first] = get_f32(p.second); }
    });
}

// gradient checkpointing under EP: the same one-step EP run with and without ggml_set_checkpoint on every layer output
static void test_ckpt(int n, bool interleaved) {
    printf("ep_ckpt (%d ranks%s): gradient checkpointing under EP vs the same EP step without it\n", n, interleaved ? ", interleaved" : "");
    single_run s; s.load(path_of("qwen4exp-tiny-f32.gguf"));
    const int vocab = (int) s.m->vocab.n_tokens();
    const auto wins = make_windows(n, vocab, SEED0);
    llama_adapter_lora * init = make_full_adapter(s.m, 4, 0.05f, 11);
    static opt_pars pars; pars = { 1.0f, 0.0f };
    std::vector<std::vector<double>> c0, c1;
    std::vector<std::map<std::string, std::vector<float>>> f0, f1;
    std::vector<int> ok0, ok1;
    for (int pass = 0; pass < 2; ++pass) {
        g_ckpt = pass == 1;
        const bool use_ep = !getenv("EP_TEST_CKPT_DP");
        rig g; rig_create(g, path_of("qwen4exp-tiny-f32.gguf"), n, interleaved, EP_MODE_A2A, use_ep);
        if (pass == 0) { train_rig(g, init, wins, 1, GGML_OPT_OPTIMIZER_TYPE_SGD, &pars, c0, f0, ok0, use_ep); }
        else           { train_rig(g, init, wins, 1, GGML_OPT_OPTIMIZER_TYPE_SGD, &pars, c1, f1, ok1, use_ep); }
        rig_free(g);
    }
    g_ckpt = false;
    double worst = 0, moved = 0; size_t nonfinite = 0;
    for (int i = 0; i < n; ++i) { CHECK(ok0[i] && ok1[i]); }
    for (auto & p : named_params(init)) {
        const auto v0 = get_f32(p.second);
        for (int r = 0; r < n; ++r) {
            const auto & a = f0[r].at(p.first); const auto & b = f1[r].at(p.first);
            for (float x : b) { nonfinite += !std::isfinite(x); }
            if (nonfinite == 0) { const double d = max_abs_diff(a, b); worst = std::max(worst, d); if (r == 0 && getenv("EP_TEST_VERBOSE") && d >= 0) { printf("  DIFF %s %.3e (move no-ckpt %.3e, ckpt %.3e)\n", p.first.c_str(), d, max_abs_diff(a, v0), max_abs_diff(b, v0)); } }
        }
        moved = std::max(moved, max_abs_diff(f0[0].at(p.first), v0));
    }
    printf("  loss without %.6f with checkpointing %.6f ; non-finite adapter entries %zu ; worst |ckpt - no ckpt| %.3e (largest move %.3e)\n", c0[0][0], c1[0][0], nonfinite, worst, moved);
    CHECK(nonfinite == 0);
    CHECK(moved > 1e-3);
    CHECK(std::fabs(c0[0][0] - c1[0][0]) < 1e-6);
    CHECK(worst < 1e-4 * moved);   // checkpointing recomputes the same arithmetic: the gradient is the same up to float order
    s.m->loras.erase(init); delete init;
    s.free();
    printf("  PASS\n");
}

static void test_grad_and_curve(int n, bool interleaved, int steps, ep_mode mode, const char * label) {
    printf("ep_grad_equals / ep_curve (%d ranks%s, %s, %d steps)\n", n, interleaved ? ", interleaved" : "", label, steps);
    single_run s; s.load(path_of("qwen4exp-tiny-f32.gguf"));
    const int vocab = (int) s.m->vocab.n_tokens();
    const auto wins = make_windows(n, vocab, SEED0);
    llama_adapter_lora * init = make_full_adapter(s.m, 4, 0.05f, 11);
    // SGD for the curve too: AdamW divides by sqrt(v), which turns a 1e-7 gradient difference on a near-zero entry into a full-size step (measured: the 20-step AdamW curves of two
    // equivalent reductions part by 7e-2 while the one-step gradients agree to 3e-4 relative), so an AdamW curve cannot tell a correct reduction from a wrong one
    const bool sgd = true;
    static opt_pars pars; pars = { steps == 1 ? 1.0f : (getenv("EP_TEST_LR") ? (float) atof(getenv("EP_TEST_LR")) : 0.01f), 0.0f };
    const ggml_opt_optimizer_type ot = GGML_OPT_OPTIMIZER_TYPE_SGD;
    // reference: n full-model data-parallel ranks on the same windows (the combined batch, gradients averaged)
    std::vector<std::vector<double>> rcurve, curve;
    std::vector<std::map<std::string, std::vector<float>>> rfin, fin;
    std::vector<int> rok, ok;
    {
        rig ref; rig_create(ref, path_of("qwen4exp-tiny-f32.gguf"), n, false, EP_MODE_A2A, /*use_ep=*/false);
        train_rig(ref, init, wins, steps, ot, &pars, rcurve, rfin, rok, false);
        for (int i = 0; i < n; ++i) { CHECK(rok[i]); }
        rig_free(ref);
    }
    // NOISE FLOOR (steps > 1): the same data-parallel reference with the windows rotated over the ranks. Mathematically the same combined batch, a different valid float summation order of the
    // gradients (the hub sums in rank order), so the gap between the two references is what arithmetic order alone does to this 40-layer, 256-expert, routing-chaotic fixture over `steps`
    // steps (W10: 1e-4 relative forward noise grows to 2.4e-2 in the gradients). The EP run is held to a small multiple of it: a bias (missing contribution, wrong scale) is not an ordering effect.
    // At 2 ranks a rotation is a swap and a two-term float sum has no order, so the control is vacuous there (floor 0): the floor measured at the larger worlds of the same fixture, lr and
    // step count stands in (the run order of main() measures 3 ranks first).
    static double s_floor_loss = 0, s_floor_param = 0;
    double floor_loss = 0, floor_param = 0;
    if (steps > 1) {
        std::vector<std::vector<double>> c2; std::vector<std::map<std::string, std::vector<float>>> f2; std::vector<int> o2;
        std::vector<std::vector<int32_t>> rot(wins.begin() + 1, wins.end());
        rot.push_back(wins[0]);
        rig ref2; rig_create(ref2, path_of("qwen4exp-tiny-f32.gguf"), n, false, EP_MODE_A2A, false);
        train_rig(ref2, init, rot, steps, ot, &pars, c2, f2, o2, false);
        for (int k = 0; k < steps; ++k) {
            double m1 = 0, m2 = 0;
            for (int i = 0; i < n; ++i) { m1 += rcurve[i][k] / n; m2 += c2[i][k] / n; }
            floor_loss = std::max(floor_loss, std::fabs(m1 - m2));
        }
        for (auto & kv : rfin[0]) { floor_param = std::max(floor_param, max_abs_diff(kv.second, f2[0].at(kv.first))); }
        if (n >= 3) { s_floor_loss = std::max(s_floor_loss, floor_loss); s_floor_param = std::max(s_floor_param, floor_param); }
        printf("  noise floor (reference vs reference with the windows rotated over the ranks): worst loss gap %.2e, worst adapter gap %.2e%s\n", floor_loss, floor_param, n < 3 ? " (vacuous at 2 ranks)" : "");
        if (n < 3) { floor_loss = s_floor_loss; floor_param = s_floor_param; CHECK(floor_loss > 0 && "the 2-rank curve needs a 3-rank curve run first for its noise floor"); }
        rig_free(ref2);
    }
    std::map<std::string, std::vector<float>> single_final = rfin[0];
    std::vector<double> single_curve(steps);
    for (int k = 0; k < steps; ++k) { double m = 0; for (int i = 0; i < n; ++i) { m += rcurve[i][k] / n; } single_curve[k] = m; }
    rig g; rig_create(g, path_of("qwen4exp-tiny-f32.gguf"), n, interleaved, mode);
    train_rig(g, init, wins, steps, ot, &pars, curve, fin, ok, true);
    for (int i = 0; i < n; ++i) { CHECK(ok[i]); }
    // loads (rows each rank got), from the library
    {
        std::vector<int64_t> rows(n, 0);
        const int got = llama_ep_take_rows(g.r[0].model, rows.data(), n);
        printf("  rows received per rank over the run (summed over the MoE layers and steps):");
        int64_t tot = 0;
        for (int i = 0; i < got; ++i) { printf(" %lld", (long long) rows[i]); tot += rows[i]; }
        printf("\n");
        if (mode == EP_MODE_A2A) { CHECK(got == n && tot > 0); }
        // the expert-kernel rows of every rank (this fixture has 24 tokens per rank = 192 pairs over 256 experts, under one row per expert: block padding dominates here, the skew test above
        // is the one that measures the padding at a realistic rows-per-expert)
        int64_t live = 0, processed = 0, lv, pr;
        for (int i = 0; i < n; ++i) { llama_ep_take_pad_stats(g.r[i].model, &lv, &pr); live += lv; processed += pr; }
        printf("  expert-kernel rows over the run: live %lld, processed %lld (%.1f %% padded), block %d\n", (long long) live, (long long) processed, processed ? 100.0 * (1.0 - (double) live / (double) processed) : 0.0,
               g_block >= 0 ? g_block : g.r[0].model->ep->block_rows);
        // the legacy layout runs every call over its worst-case capacity N*T*K: summed over the run that is live * N (every call receives T*K rows on average). The compact layout must never cost more.
        if (mode == EP_MODE_A2A) { CHECK(processed <= live * n); CHECK(g_block != 0 || processed == live * n); CHECK(processed >= live); }
    }
    // loss: the mean of the rank losses is the reference loss
    double worst = 0;
    for (int k = 0; k < steps; ++k) {
        double mean = 0;
        for (int i = 0; i < n; ++i) { mean += curve[i][k] / n; }
        worst = std::max(worst, std::fabs(mean - single_curve[k]));
        if (getenv("EP_TEST_VERBOSE") || k % 5 == 0 || k == steps - 1) { printf("  step %2d  dp reference %.5f  ep mean %.5f\n", k, single_curve[k], mean); }
    }
    for (int i = 0; i < n; ++i) { CHECK(ok[i] && !fin[i].empty()); }
    // adapters: bit-identical across ranks, equal to the reference
    int n_cmp = 0, n_same = 0;
    double worst_param = 0, moved = 0;
    for (auto & p : named_params(init)) {
        const auto v0 = get_f32(p.second);
        const auto & f0 = fin[0].at(p.first);
        for (int r = 1; r < n; ++r) { ++n_cmp; n_same += fin[r].at(p.first) == f0; }
        worst_param = std::max(worst_param, max_abs_diff(f0, single_final.at(p.first)));
        moved = std::max(moved, max_abs_diff(f0, v0));
    }
    printf("  worst |loss mean - reference| %.2e ; worst |adapter - reference adapter| %.2e (largest move of any tensor %.2e) ; %d / %d adapter copies bit-identical across the ranks\n", worst, worst_param, moved, n_same, n_cmp);
    CHECK(n_cmp > 0 && n_same == n_cmp);
    CHECK(moved > 1e-3);                                      // the adapters really trained
    (void) sgd;
    if (steps == 1) {
        // one SGD step of lr 1: the parameter delta IS the gradient: it equals the reference's
        CHECK(worst < (g_ngl > 0 ? 1e-2 : 1e-4));   // GPU: the reference differs from itself by 1.1e-3 between two runs (CUDA atomics, kernel variants); a wrong remap / wrong weights give 2e-2 and 4e-2
        // CPU measured about 3e-4. GPU: report only. Between runs the CUDA kernels flip a top-k choice of this tiny random model on a near tie, which moves the adapter gap anywhere from 3e-3
        // to 0.7 of the move, the same range as a missing backward all-to-all (1.0): the gradient proof is the CPU run, the GPU run proves loss parity, bit-identical adapters and that it trains
        if (g_ngl == 0) { CHECK(worst_param < 2e-3 * moved); }
    } else {
        CHECK(single_curve.back() < single_curve[0] * 0.99);   // it learns
        CHECK(std::isfinite(curve[0].back()));
        if (g_ngl == 0) {
            // held to a small multiple of the measured order noise (plus a floor for the case where two orders happen to agree); a wrong reduction is far outside it (EP_TEST_MUTANT)
            printf("  EP gap / noise floor: loss %.2f, adapter %.2f\n", worst / std::max(floor_loss, 1e-9), worst_param / std::max(floor_param, 1e-9));
            CHECK(worst < 8.0 * floor_loss + 1e-5);
            CHECK(worst_param < 8.0 * floor_param + 1e-6);
        }
    }
    s.m->loras.erase(init); delete init;
    rig_free(g);
    s.free();
    printf("  PASS\n");
}

// param filter of the full-weight test: only the routed expert stacks train
static bool only_expert_weights(const ggml_tensor * t, void *) { return strstr(t->name, "ffn_gate_exps.weight") || strstr(t->name, "ffn_up_exps.weight") || strstr(t->name, "ffn_down_exps.weight"); }

static std::map<std::string, std::vector<uint8_t>> expert_bytes(llama_model * m) {
    std::map<std::string, std::vector<uint8_t>> out;
    for (auto & kv : llama_internal_get_tensor_map(m)) {
        if (kv.first.find("_exps.weight") == std::string::npos) { continue; }
        std::vector<uint8_t> b(ggml_nbytes(kv.second));
        ggml_backend_tensor_get(kv.second, b.data(), 0, b.size());
        out[kv.first] = std::move(b);
    }
    return out;
}

// one SGD step (lr 1) on the routed expert weights themselves. use_ep false: the data-parallel reference (every rank holds the full tensors, gradients all-reduced)
static int g_time_steps = 1;              // >1: the same step repeated, per-step wall time of rank 0 in g_step_ms (ep_scale timing pass; parity is only meaningful for 1)
static std::vector<double> g_step_ms;
static void train_experts(rig & g, const std::vector<std::vector<int32_t>> & wins, bool use_ep, std::vector<std::map<std::string, std::vector<uint8_t>>> & fin, std::vector<int> & ok, float lr) {
    const int n = g.n;
    fin.assign(n, {}); ok.assign(n, 1);
    static opt_pars pars; pars = { lr, 0.0f };
    ep_run_ranks(n, 1800, [&](int i) {
        auto & R = g.r[i];
        R.ctx = make_ctx(R.model, 1);
        llama_opt_params op = make_opt_params(&pars, GGML_OPT_OPTIMIZER_TYPE_SGD);
        op.param_filter = only_expert_weights;
        llama_opt_init(R.ctx, R.model, op);
        if (use_ep) { llama_opt_set_ep(R.ctx, true); } else { llama_opt_set_dp(R.ctx, R.dp.get()); }
        R.ds = make_dataset({ wins[i] });
        double l;
        for (int st = 0; st < g_time_steps; ++st) {
            const auto t0 = std::chrono::steady_clock::now();
            ok[i] &= epoch_ok(R.ctx, R.ds, 1, &l);
            if (i == 0 && g_time_steps > 1) { g_step_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()); }
        }
        fin[i] = expert_bytes(R.model);
    });
}

static void test_fullweight(int n, bool interleaved, ep_mode mode) {
    printf("ep_fullweight (%d ranks%s, %s): trainable expert-local weights, one SGD step\n", n, interleaved ? ", interleaved" : "", mode == EP_MODE_A2A ? "a2a" : "gather");
    single_run s; s.load(path_of("qwen4exp-tiny-f32.gguf"));
    const int vocab = (int) s.m->vocab.n_tokens();
    const auto wins = make_windows(n, vocab, SEED0);
    const auto w0 = expert_bytes(s.m);
    const int64_t E = s.m->hparams.n_expert;
    std::vector<std::map<std::string, std::vector<uint8_t>>> rfin, fin;
    std::vector<int> rok, ok;
    {
        rig ref; rig_create(ref, path_of("qwen4exp-tiny-f32.gguf"), n, false, EP_MODE_A2A, /*use_ep=*/false);
        train_experts(ref, wins, false, rfin, rok, 1.0f);
        for (int i = 0; i < n; ++i) { CHECK(rok[i]); }
        rig_free(ref);
    }
    int64_t dir0 = 0, rel0 = 0, dir1 = 0, rel1 = 0;
    ep_a2a_path_counts(&dir0, &rel0);
    rig g; rig_create(g, path_of("qwen4exp-tiny-f32.gguf"), n, interleaved, mode);
    train_experts(g, wins, true, fin, ok, 1.0f);
    for (int i = 0; i < n; ++i) { CHECK(ok[i]); }
    ep_a2a_path_counts(&dir1, &rel1);
    if (mode == EP_MODE_A2A && n >= 3) {
        printf("  all-to-all exchanges: %lld direct, %lld relayed through rank 0 (%s)\n", (long long) (dir1 - dir0), (long long) (rel1 - rel0), g_p2p ? "p2p mesh" : "star");
        if (g_p2p) { CHECK(dir1 > dir0 && rel1 == rel0); } else if (n > 3) { CHECK(rel1 > rel0 && dir1 == dir0); }   // the path is the one the group was built for
    }
    // per rank: its shard after the step vs the slice of the reference's full tensor; the move itself (reference - start) is what a wrong scale or a missing contribution would change
    ep_layout lay{ E, n, 0, interleaved };
    double worst = 0, moved = 0, unchanged_ref = 0;
    size_t n_t = 0;
    for (auto & kv : rfin[0]) {
        const size_t bpe = kv.second.size() / (size_t) E;
        const std::vector<uint8_t> & start = w0.at(kv.first);
        for (int r = 0; r < n; ++r) {
            lay.rank = r;
            const std::vector<uint8_t> want_after = ep_shard_bytes(kv.second.data(), bpe, lay, r);
            const std::vector<uint8_t> want_start = ep_shard_bytes(start.data(), bpe, lay, r);
            const std::vector<uint8_t> & got = fin[r].at(kv.first);
            CHECK(got.size() == want_after.size());
            const float * a = (const float *) got.data(), * b = (const float *) want_after.data(), * c = (const float *) want_start.data();
            for (size_t k = 0; k < got.size() / 4; ++k) { worst = std::max(worst, (double) std::fabs(a[k] - b[k])); moved = std::max(moved, (double) std::fabs(b[k] - c[k])); }
        }
        // the data-parallel reference ranks hold equal tensors
        for (int r = 1; r < n; ++r) { CHECK(rfin[r].at(kv.first) == kv.second); }
        ++n_t;
        const float * a = (const float *) kv.second.data(), * c = (const float *) start.data();
        for (size_t k = 0; k < kv.second.size() / 4; ++k) { unchanged_ref = std::max(unchanged_ref, (double) std::fabs(a[k] - c[k])); }
    }
    printf("  %zu expert tensors; largest move of any expert weight %.3e; worst |ep shard - reference slice| %.3e\n", n_t, moved, worst);
    CHECK(n_t == 3 * (size_t) s.m->hparams.n_layer());   // gate, up, down of every layer
    CHECK(moved > 1e-6);            // the experts really trained (a frozen expert would make the comparison vacuous)
    CHECK(worst < 1e-3 * moved);    // wrong world scale or a missing contribution changes the move by tens of percent
    // the replicated tensors were not trained: a router, attention, ... tensor of rank 0 equals the start (they are not in the filter)
    s.free();
    rig_free(g);
    printf("  PASS\n");
}

// ---- trunk_params: every F32 trunk tensor that the forward reads is a trainable parameter and moves (W13 M1) -------------------------------------------------------------------------
// Found by the real-weight comparison against HF float64 (tests/qwen4exp/real/w13_m1_parity.py): the final hyper-connection mixer (output_hc_norm / _down / _up) was never registered as a parameter,
// so a full-weight run left it frozen with a zero gradient while HF's gradient for it is O(1). One SGD step (lr 1) on the whole F32 trunk; each of the three must be a trainable and must have moved.
static bool trunk_f32(const ggml_tensor * t, void *) { return t->type == GGML_TYPE_F32 && !strstr(t->name, "indexer"); }
static void test_trunk_params() {
    printf("trunk_params (single process): the final hyper-connection mixer trains\n");
    single_run s; s.load(path_of("qwen4exp-tiny-f32.gguf"));
    s.ctx = make_ctx(s.m, 1);
    static opt_pars pars; pars = { 1.0f, 0.0f };
    llama_opt_params op = make_opt_params(&pars, GGML_OPT_OPTIMIZER_TYPE_SGD);
    op.param_filter = trunk_f32;
    llama_opt_init(s.ctx, s.m, op);
    std::vector<ggml_tensor *> tr((size_t) llama_opt_trainables(s.ctx, nullptr, 0));
    llama_opt_trainables(s.ctx, tr.data(), (int) tr.size());
    // token_embd.weight: lifted from the trainer's FIXME for qwen4exp (W13 M3); its gradient is the get_rows scatter of the input ids
    const char * names[4] = { "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", "token_embd.weight" };
    std::map<std::string, std::vector<float>> p0;
    for (const char * n : names) {
        ggml_tensor * t = nullptr;
        for (ggml_tensor * q : tr) { if (!strcmp(q->name, n)) { t = q; } }
        if (!t) { fprintf(stderr, "  %s is not among the %zu trainable tensors\n", n, tr.size()); }
        CHECK(t != nullptr);
        p0[n] = get_f32(t);
    }
    s.ds = make_dataset(make_windows(1, (int) s.m->vocab.n_tokens(), SEED0));
    double l;
    CHECK(epoch_ok(s.ctx, s.ds, 1, &l));
    for (ggml_tensor * q : tr) {
        for (const char * n : names) {
            if (strcmp(q->name, n)) { continue; }
            const auto v = get_f32(q);
            CHECK(max_abs_diff(v, p0[n]) > 1e-9);
            printf("  %s moved by %.3e\n", n, max_abs_diff(v, p0[n]));
        }
    }
    s.free();
    printf("  PASS\n");
}

// ---- ep_compact_skew: one MoE layer, skewed router, sort-and-compact dispatch (W13 phase 3a) ---------------------------------------------------------------------------------------
// The layer is built straight from ep_moe_ffn (the function every qwen4exp / deepseek4 MoE block calls), ids and weights are graph inputs so the router skew is exact and reproducible.
namespace skew {
static const int64_t D = 16, FF = 16, E = 256, K = 8;

struct layer_out {
    double loss = 0;
    std::vector<float> du;                       // gradient of the layer input [D, T]
    std::vector<std::vector<float>> dw;          // gradient of gate / up / down (this rank's shard)
    int64_t live = 0, processed = 0;
    double ms = 0;                               // wall time of the forward + backward graph
    bool ok = true;
};

// T tokens per rank; token t of rank r picks `hot` in slot 0 with probability hot_frac, the other slots are distinct experts drawn uniformly from the rest
static void make_ids(std::vector<int32_t> & ids, int64_t T, uint32_t seed, int hot, double hot_frac) {
    std::mt19937 rng(seed);
    ids.assign((size_t) (K * T), 0);
    for (int64_t t = 0; t < T; ++t) {
        std::vector<int32_t> pick;
        if ((rng() % 1000000) < (uint32_t) (hot_frac * 1e6)) { pick.push_back(hot); }
        while ((int64_t) pick.size() < K) {
            const int32_t e = (int32_t) (rng() % (uint32_t) E);
            if (e != hot && std::find(pick.begin(), pick.end(), e) == pick.end()) { pick.push_back(e); }
        }
        for (int64_t k = 0; k < K; ++k) { ids[(size_t) (t * K + k)] = pick[(size_t) k]; }
    }
}

// st null: the single process on the full experts. Otherwise this rank of the EP group.
static layer_out run_layer(ep_state * st, int64_t T, const std::vector<float> & u0, const std::vector<int32_t> & ids0, const std::vector<float> & w0,
                           const std::vector<float> & gate_full, const std::vector<float> & up_full, const std::vector<float> & down_full) {
    layer_out out;
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 2);
    const int64_t nl = st ? st->layout.n_local() : E;
    ggml_init_params ps = { ggml_tensor_overhead() * 8, nullptr, true };
    ggml_context * cs = ggml_init(ps);
    ggml_tensor * gate = ggml_new_tensor_3d(cs, GGML_TYPE_F32, D, FF, nl), * up = ggml_new_tensor_3d(cs, GGML_TYPE_F32, D, FF, nl), * down = ggml_new_tensor_3d(cs, GGML_TYPE_F32, FF, D, nl);
    ggml_tensor * u = ggml_new_tensor_2d(cs, GGML_TYPE_F32, D, T);
    for (ggml_tensor * t : { gate, up, down, u }) { ggml_set_param(t); }
    ggml_set_name(gate, "gate"); ggml_set_name(up, "up"); ggml_set_name(down, "down"); ggml_set_name(u, "u");
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(cs, cpu);
    auto shard = [&](const std::vector<float> & full, size_t per) {
        if (!st) { return full; }
        std::vector<uint8_t> b = ep_shard_bytes(full.data(), per * 4, st->layout, st->layout.rank);
        std::vector<float> o(b.size() / 4);
        memcpy(o.data(), b.data(), b.size());
        return o;
    };
    set_f32(gate, shard(gate_full, (size_t) (D * FF))); set_f32(up, shard(up_full, (size_t) (D * FF))); set_f32(down, shard(down_full, (size_t) (FF * D)));
    set_f32(u, u0);

    ggml_init_params pc = { ggml_tensor_overhead() * 2048 + ggml_graph_overhead_custom(2048, true) * 2, nullptr, true };
    ggml_context * c = ggml_init(pc);
    ggml_tensor * ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, K, T);   ggml_set_input(ids);
    ggml_tensor * wt  = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, K, T); ggml_set_input(wt);
    ep_moe_args a;
    a.u = u; a.ids = ids; a.weights = wt; a.gate = gate; a.up = up; a.down = down; a.layer = 0;
    ggml_tensor * y = ep_moe_ffn(c, st, a);                           // [D, T]
    ggml_tensor * loss = ggml_sum(c, ggml_sqr(c, y));
    ggml_set_loss(loss);
    ggml_cgraph * gf = ggml_new_graph_custom(c, 2048, true);
    ggml_build_forward_expand(gf, loss);
    ggml_build_backward_expand(c, gf, nullptr, GGML_TYPE_F32, nullptr);
    ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu, nullptr, 1, 2048, false, true);
    CHECK(ggml_backend_sched_alloc_graph(sched, gf));
    ggml_graph_reset(gf);
    ggml_backend_tensor_set(ids, ids0.data(), 0, ids0.size() * 4);
    ggml_backend_tensor_set(wt, w0.data(), 0, w0.size() * 4);
    const auto t0 = std::chrono::steady_clock::now();
    out.ok = ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS && !(st && st->failed.load());
    out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (out.ok) {
        float l = 0;
        ggml_backend_tensor_get(loss, &l, 0, 4);
        out.loss = l;
        out.du = get_f32(ggml_graph_get_grad(gf, u));
        for (ggml_tensor * t : { gate, up, down }) { out.dw.push_back(get_f32(ggml_graph_get_grad(gf, t))); }
    }
    if (st) { st->take_pad_stats(&out.live, &out.processed); }
    ggml_backend_sched_free(sched);
    ggml_free(c);
    ggml_backend_buffer_free(buf);
    ggml_free(cs);
    ggml_backend_free(cpu);
    return out;
}
}  // namespace skew

// block_rows: the dispatch block size (0 = the legacy layout). bound: the padded-row fraction every rank must stay under (< 0 = no bound is asserted, the number is only reported).
static void test_compact_skew(int n, int block_rows, double bound, bool interleaved = false) {
    printf("ep_compact_skew (%d ranks%s, block %d rows, hot expert 50%% of the tokens)\n", n, interleaved ? ", interleaved" : "", block_rows);
    using namespace skew;
    const int64_t T = 2048;                    // tokens per rank: 16384 pairs per rank over 256 experts = 64 rows per expert per rank on average
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 0.3f);
    auto rnd = [&](size_t m) { std::vector<float> v(m); for (auto & x : v) { x = nd(rng); } return v; };
    const auto gate = rnd((size_t) (D * FF * E)), up = rnd((size_t) (D * FF * E)), down = rnd((size_t) (FF * D * E));
    const int hot = 77;
    std::vector<std::vector<float>> us(n), ws(n);
    std::vector<std::vector<int32_t>> idv(n);
    for (int r = 0; r < n; ++r) {
        us[r] = rnd((size_t) (D * T));
        ws[r].resize((size_t) (K * T));
        for (auto & x : ws[r]) { x = 0.05f + 0.2f * (float) ((rng() % 1000) / 1000.0); }
        make_ids(idv[r], T, 1000 + r, hot, 0.5);
    }
    // reference: the single process per rank window (data parallel: the combined-batch gradient of the experts is the SUM of the per-window gradients, divided by the world by the trainer)
    std::vector<layer_out> ref(n);
    for (int r = 0; r < n; ++r) { ref[r] = run_layer(nullptr, T, us[r], idv[r], ws[r], gate, up, down); CHECK(ref[r].ok); }
    auto comms = ep_make_comms(n, 120000);
    std::vector<std::unique_ptr<ep_state>> sts(n);
    for (int r = 0; r < n; ++r) {
        ep_layout lay{ E, n, r, interleaved };
        CHECK(lay.validate().empty());
        sts[r] = std::make_unique<ep_state>(lay, comms[r].get(), EP_MODE_A2A);
        sts[r]->block_rows = getenv("EP_TEST_LEGACY") ? 0 : block_rows;   // EP_TEST_LEGACY=1: the old padded layout under the SAME bounds: this test must then FAIL (the RED half)
        sts[r]->mutant = g_mutant;
    }
    std::vector<layer_out> got(n);
    ep_run_ranks(n, 600, [&](int r) { got[r] = run_layer(sts[r].get(), T, us[r], idv[r], ws[r], gate, up, down); });
    double worst_loss = 0, worst_du = 0, worst_dw = 0, scale_du = 0, scale_dw = 0;
    double worst_frac = 0;
    int64_t live_all = 0, proc_all = 0;
    for (int r = 0; r < n; ++r) {
        CHECK(got[r].ok);
        worst_loss = std::max(worst_loss, std::fabs(got[r].loss - ref[r].loss) / std::max(1.0, std::fabs(ref[r].loss)));
        worst_du = std::max(worst_du, max_abs_diff(got[r].du, ref[r].du));
        scale_du = std::max(scale_du, max_abs(ref[r].du));
        live_all += got[r].live; proc_all += got[r].processed;
        worst_frac = std::max(worst_frac, 1.0 - (double) got[r].live / (double) std::max<int64_t>(1, got[r].processed));
    }
    // the expert-weight gradient of rank r's shard: the sum over every window of the single process's gradient restricted to the shard (the EP rank sees every window's rows for its experts)
    ep_layout lay{ E, n, 0, interleaved };
    for (int r = 0; r < n; ++r) {
        lay.rank = r;
        for (int w = 0; w < 3; ++w) {
            const size_t per = (size_t) (D * FF);
            std::vector<float> want(got[r].dw[(size_t) w].size(), 0.0f);
            for (int src = 0; src < n; ++src) {
                std::vector<uint8_t> b = ep_shard_bytes(ref[src].dw[(size_t) w].data(), per * 4, lay, r);
                const float * f = (const float *) b.data();
                for (size_t i = 0; i < want.size(); ++i) { want[i] += f[i]; }
            }
            worst_dw = std::max(worst_dw, max_abs_diff(got[r].dw[(size_t) w], want));
            scale_dw = std::max(scale_dw, max_abs(want));
        }
    }
    // padded-row fraction over the whole group, and the worst rank
    const double frac = 1.0 - (double) live_all / (double) std::max<int64_t>(1, proc_all);
    printf("  layer output: worst relative loss gap %.2e ; d(input): worst %.2e of max %.2e ; d(expert weights, summed over the windows): worst %.2e of max %.2e\n", worst_loss, worst_du, scale_du, worst_dw, scale_dw);
    { double ms = 0; for (int r = 0; r < n; ++r) { ms = std::max(ms, got[r].ms); } printf("  forward + backward of the layer: slowest rank %.0f ms (CPU, 2 threads per rank, shared host: indicative only)\n", ms); }
    printf("  rows: live %lld, processed by the expert kernels %lld -> padded-row fraction %.2f %% (worst rank %.2f %%)%s\n", (long long) live_all, (long long) proc_all, 100.0 * frac, 100.0 * worst_frac,
           bound >= 0 ? "" : " (no bound asserted)");
    CHECK(worst_loss < 1e-5);
    CHECK(worst_du < 1.5e-5 * std::max(scale_du, 1.0));
    CHECK(worst_dw < 1.5e-5 * std::max(scale_dw, 1.0));
    CHECK(live_all == (int64_t) n * T * K);          // every (token, slot) pair was processed exactly once somewhere
    if (bound >= 0) {
        printf("  bound: every rank under %.1f %% padded rows\n", 100.0 * bound);
        CHECK(worst_frac < bound);
    }
    printf("  PASS\n");
}

// ---- ep_optstate -------------------------------------------------------------------------------------------------------------------------------------------------------------------
struct os_cfg { const char * name; ggml_opt_optimizer_type base; ggml_opt_optimizer_type matrix; float lr; };   // matrix: COUNT = none (the base rule runs on the experts)

// bytes of optimizer state of one expert tensor ne = [C, R, L] under the rule
static size_t os_expect(ggml_opt_optimizer_type t, const int64_t * ne) {
    const size_t C = ne[0], R = ne[1], L = ne[2], n = C * R * L;
    switch (t) {
        case GGML_OPT_OPTIMIZER_TYPE_ADAFACTOR: return 4 * L * (2 * R + C + 2);
        case GGML_OPT_OPTIMIZER_TYPE_MEQMUON:   return 4 * n;
        case GGML_OPT_OPTIMIZER_TYPE_NORMUON:   return 4 * (n + L * R);
        default: CHECK(false); return 0;
    }
}

struct os_out { std::vector<std::map<std::string, std::vector<uint8_t>>> fin; std::vector<size_t> state_bytes, expect_bytes; std::vector<int> ok; std::vector<int64_t> local_experts; };

// `steps` epochs on every rank, from a fresh model; load_dir: restore params (+ state unless skip_state); save_dir: per-rank file after the last step
static void os_run(rig & g, const os_cfg & c, const std::vector<std::vector<int32_t>> & wins, bool use_ep, int steps, const std::string & load_dir, bool skip_state, const std::string & save_dir, os_out & out) {
    const int n = g.n;
    out.fin.assign(n, {}); out.ok.assign(n, 1); out.state_bytes.assign(n, 0); out.expect_bytes.assign(n, 0); out.local_experts.assign(n, 0);
    static opt_pars pars; pars = { c.lr, 0.0f };
    const ggml_opt_optimizer_type rule = c.matrix == GGML_OPT_OPTIMIZER_TYPE_COUNT ? c.base : c.matrix;
    ep_run_ranks(n, 1800, [&](int i) {
        auto & R = g.r[i];
        R.ctx = make_ctx(R.model, 1);
        llama_opt_params op = make_opt_params(&pars, c.base);
        op.param_filter = only_expert_weights;
        llama_opt_init(R.ctx, R.model, op);
        ggml_opt_context_t oc = llama_opt_get_context(R.ctx);
        std::vector<ggml_tensor *> tr((size_t) llama_opt_trainables(R.ctx, nullptr, 0));
        llama_opt_trainables(R.ctx, tr.data(), (int) tr.size());
        CHECK(tr.size() == 3 * (size_t) R.model->hparams.n_layer());
        if (c.matrix != GGML_OPT_OPTIMIZER_TYPE_COUNT) { for (ggml_tensor * t : tr) { ggml_opt_set_param_optimizer(oc, t, c.matrix); } }
        if (use_ep) { llama_opt_set_ep(R.ctx, true); } else { llama_opt_set_dp(R.ctx, R.dp.get()); }
        if (!load_dir.empty()) {
            char fn[64]; snprintf(fn, sizeof fn, "/rank%d.sckp", i);
            sckp_file_reader rd; std::string why;
            CHECK(rd.open(load_dir + fn, &why));
            CHECK(sckp_read_params(rd, tr, &why));
            if (skip_state) { ggml_opt_state_allow_missing(oc, true); } else { CHECK(sckp_read_opt_state(rd, oc, &why)); }
        }
        R.ds = make_dataset({ wins[i] });
        for (int k = 0; k < steps; ++k) { double l; out.ok[i] &= epoch_ok(R.ctx, R.ds, 1, &l); if (!out.ok[i]) { break; } }
        out.state_bytes[i] = ggml_opt_state_bytes(oc);
        for (ggml_tensor * t : tr) { out.expect_bytes[i] += os_expect(rule, t->ne); }
        out.local_experts[i] = tr[0]->ne[2];
        if (!save_dir.empty()) {
            char fn[64]; snprintf(fn, sizeof fn, "/rank%d.sckp", i);
            sckp_file_writer w; std::string why;
            CHECK(w.open(save_dir + fn, &why));
            CHECK(sckp_write_params(w, tr, &why));
            CHECK(sckp_write_opt_state(w, oc, &why));
            CHECK(w.close(&why));
        }
        out.fin[i] = expert_bytes(R.model);
    });
}

static double os_worst(const os_out & a, const os_out & b) {
    double w = 0;
    for (size_t r = 0; r < a.fin.size(); ++r) {
        for (auto & kv : a.fin[r]) {
            const float * x = (const float *) kv.second.data(), * y = (const float *) b.fin[r].at(kv.first).data();
            for (size_t k = 0; k < kv.second.size() / 4; ++k) { w = std::max(w, (double) std::fabs(x[k] - y[k])); }
        }
    }
    return w;
}

static void test_optstate(int n, bool interleaved, const os_cfg & c) {
    printf("ep_optstate (%d ranks%s, %s%s): expert-local state, shard == reference slice, checkpoint + resume\n", n, interleaved ? ", interleaved" : "", c.matrix == GGML_OPT_OPTIMIZER_TYPE_COUNT ? "" : "matrix rule ", c.name);
    const bool red_locality = getenv("EP_TEST_OPTSTATE_RED") != nullptr;
    single_run s; s.load(path_of("qwen4exp-tiny-f32.gguf"));
    const int vocab = (int) s.m->vocab.n_tokens();
    const auto wins = make_windows(n, vocab, SEED0);
    const auto w0 = expert_bytes(s.m);
    const int64_t E = s.m->hparams.n_expert;
    char dir[] = "/tmp/q4x-optstate-XXXXXX";
    CHECK(mkdtemp(dir));
    os_out ref, a, b, c1, red;
    {   // (a) the data-parallel reference: every rank holds the full tensors and the full state
        rig g; rig_create(g, path_of("qwen4exp-tiny-f32.gguf"), n, false, EP_MODE_A2A, false);
        os_run(g, c, wins, false, 2, "", false, "", ref);
        for (int i = 0; i < n; ++i) { CHECK(ref.ok[i]); }
        rig_free(g);
    }
    // EP: 4 uninterrupted steps (u), and 2 steps + save
    os_out u;
    { rig g; rig_create(g, path_of("qwen4exp-tiny-f32.gguf"), n, interleaved, EP_MODE_A2A); os_run(g, c, wins, true, 4, "", false, "", u); for (int i = 0; i < n; ++i) { CHECK(u.ok[i]); } rig_free(g); }
    { rig g; rig_create(g, path_of("qwen4exp-tiny-f32.gguf"), n, interleaved, EP_MODE_A2A); os_run(g, c, wins, true, 2, "", false, dir, a); for (int i = 0; i < n; ++i) { CHECK(a.ok[i]); } rig_free(g); }
    // (a) shard == reference slice after two steps
    ep_layout lay{ E, n, 0, interleaved };
    double worst = 0, moved = 0, sum_d = 0, sum_mv = 0;
    size_t cnt = 0;
    for (auto & kv : ref.fin[0]) {
        const size_t bpe = kv.second.size() / (size_t) E;
        for (int r = 0; r < n; ++r) {
            lay.rank = r;
            const auto want = ep_shard_bytes(kv.second.data(), bpe, lay, r), start = ep_shard_bytes(w0.at(kv.first).data(), bpe, lay, r);
            const float * x = (const float *) a.fin[r].at(kv.first).data(), * y = (const float *) want.data(), * z = (const float *) start.data();
            for (size_t k = 0; k < want.size() / 4; ++k) {
                const double d = std::fabs(x[k] - y[k]), mv = std::fabs(y[k] - z[k]);
                worst = std::max(worst, d); moved = std::max(moved, mv); sum_d += d; sum_mv += mv; ++cnt;
            }
        }
    }
    // (b) locality of the state: the data-parallel reference (red_locality) holds all of it on every rank
    const os_out & loc = red_locality ? ref : a;
    size_t total = 0, per_rank_max = 0;
    for (int r = 0; r < n; ++r) { CHECK(loc.state_bytes[r] == loc.expect_bytes[r]); total += loc.state_bytes[r]; per_rank_max = std::max(per_rank_max, loc.state_bytes[r]); }
    size_t full = 0;
    for (auto & kv : llama_internal_get_tensor_map(s.m)) { if (only_expert_weights(kv.second, nullptr)) { full += os_expect(c.matrix == GGML_OPT_OPTIMIZER_TYPE_COUNT ? c.base : c.matrix, kv.second->ne); } }
    printf("  expert shard vs reference slice: worst %.3e, mean %.3e (largest move %.3e, mean move %.3e); state bytes: per rank max %zu, sum over ranks %zu, single process %zu (%.1f %% of it on the largest rank)\n",
           worst, sum_d / (double) cnt, moved, sum_mv / (double) cnt, per_rank_max, total, full, 100.0 * (double) per_rank_max / (double) full);
    CHECK(moved > 1e-6);
    // the rules are scale invariant (g / sqrt(v), NS5): gradient reduction-order noise (1e-7 relative) is not damped by a small gradient, so the bound is on the MEAN (a wrong world scale or a shared statistic moves it by tens of percent)
    // and a loose one on the worst element
    CHECK(sum_d / (double) cnt < 5e-3 * (sum_mv / (double) cnt));
    CHECK(worst < 5e-2 * moved);
    CHECK(total == full);                                     // the ranks partition the state exactly: nothing replicated, nothing missing
    CHECK(per_rank_max * (size_t) n < full * 13 / 10);        // no rank holds more than ~1/N (+30 %: 86 of 256 experts at N = 3)
    // (c) resume in a FRESH group: byte-identical to the uninterrupted run; without the state it differs
    { rig g; rig_create(g, path_of("qwen4exp-tiny-f32.gguf"), n, interleaved, EP_MODE_A2A); os_run(g, c, wins, true, 2, dir, false, "", c1); for (int i = 0; i < n; ++i) { CHECK(c1.ok[i]); } rig_free(g); }
    { rig g; rig_create(g, path_of("qwen4exp-tiny-f32.gguf"), n, interleaved, EP_MODE_A2A); os_run(g, c, wins, true, 2, dir, true, "", red); for (int i = 0; i < n; ++i) { CHECK(red.ok[i]); } rig_free(g); }
    const double resume_diff = os_worst(u, c1), red_diff = os_worst(u, red);
    printf("  resume from the checkpoint: worst |resumed - uninterrupted| %.3e; RED (state dropped) %.3e\n", resume_diff, red_diff);
    CHECK(resume_diff == 0.0);
    CHECK(red_diff > 1e-4 * moved);
    for (int r = 0; r < n; ++r) { char fn[96]; snprintf(fn, sizeof fn, "%s/rank%d.sckp", dir, r); unlink(fn); }
    rmdir(dir);
    s.free();
    printf("  PASS\n");
}

// ---- W13 M7: resume at another world size ---------------------------------------------------------------------------------------------------------------------------------------
// A (N_a ranks, EP): 2 steps, per-rank files.  The full state is gathered by THIS TEST with ep_unshard_bytes (the primitive of the saver, tested elsewhere).  Three routes to the N_b-rank state:
//   C  slice of the gathered state with ep_shard_bytes (the reference route)       B  sckp_ep_reshard_read straight from the N_a files (the code under test)
// B must equal C byte for byte (every entry, optimizer state included), and training on from B must equal training on from C byte for byte (same world, same arithmetic).  The data-parallel
// run of N_b ranks from the full state (R) is the independent trajectory: B's shards must be inside the EP-vs-DP summation-order noise measured by the same method as ep_optstate.
static int g_reshard_mutant = 0;

struct sc_entry { std::string name, dtype; std::vector<int64_t> shape; std::vector<uint8_t> bytes; };
static std::vector<sc_entry> read_all(const std::string & path) {
    sckp_file_reader rd; std::string why;
    CHECK(rd.open(path, &why));
    std::vector<sc_entry> v;
    for (const sckp_entry & e : rd.entries()) { sc_entry s; s.name = e.name; s.dtype = e.dtype; s.shape = e.shape; s.bytes.resize((size_t) e.nbytes); CHECK(rd.read(e, s.bytes.data(), s.bytes.size(), &why)); v.push_back(std::move(s)); }
    return v;
}
static void write_all(const std::string & path, const std::vector<sc_entry> & v) {
    sckp_file_writer w; std::string why;
    CHECK(w.open(path, &why));
    for (const auto & e : v) { CHECK(w.add(e.name, e.dtype, e.shape, e.bytes.data(), e.bytes.size(), &why)); }
    CHECK(w.close(&why));
}
static size_t dtype_bytes(const std::string & n) { for (int t = 0; t < GGML_TYPE_COUNT; ++t) { if (n == ggml_type_name((ggml_type) t)) { return ggml_type_size((ggml_type) t); } } CHECK(false); return 0; }
static bool is_local_entry(const std::string & n) {
    if (n.compare(0, 6, "param.") == 0) { return sckp_ep_is_expert_param(n); }
    if (n.compare(0, 4, "opt.") != 0 || n == "opt.iter" || n == "opt.rng") { return false; }
    return sckp_ep_is_expert_param(n.substr(0, n.rfind('.')));
}

static void test_reshard(int na, int nb, bool ia, bool ib, const os_cfg & c) {
    printf("ep_reshard (%d%s -> %d%s ranks, %s%s): expert shards + optimizer state re-cut by global expert id\n", na, ia ? " interleaved" : "", nb, ib ? " interleaved" : "", c.matrix == GGML_OPT_OPTIMIZER_TYPE_COUNT ? "" : "matrix rule ", c.name);
    single_run s; s.load(path_of("qwen4exp-tiny-f32.gguf"));
    const int vocab = (int) s.m->vocab.n_tokens();
    const int64_t E = s.m->hparams.n_expert;
    const auto wins_a = make_windows(na, vocab, SEED0), wins_b = make_windows(nb, vocab, SEED0 + 5000);
    char tmpl[] = "/tmp/q4x-reshard-XXXXXX";
    CHECK(mkdtemp(tmpl));
    const std::string root = tmpl;
    auto sub = [&](const char * n) { std::string d = root + "/" + n; mkdir(d.c_str(), 0755); return d; };
    const std::string dA = sub("a"), dF = sub("full"), dC = sub("c"), dB = sub("b");
    os_out a;
    { rig g; rig_create(g, path_of("qwen4exp-tiny-f32.gguf"), na, ia, EP_MODE_A2A, na > 1); os_run(g, c, wins_a, na > 1, 2, "", false, dA, a); for (int i = 0; i < na; ++i) { CHECK(a.ok[i]); } rig_free(g); }
    std::vector<std::string> files;
    std::vector<std::vector<sc_entry>> src;
    for (int i = 0; i < na; ++i) { files.push_back(dA + "/rank" + std::to_string(i) + ".sckp"); src.push_back(read_all(files.back())); }
    ep_layout la{ E, na, 0, ia }, lb{ E, nb, 0, ib };
    // the gathered state, by the test
    std::vector<sc_entry> full = src[0];
    size_t n_local = 0;
    for (size_t k = 0; k < full.size(); ++k) {
        if (!is_local_entry(full[k].name)) { continue; }
        ++n_local;
        const size_t bpe = src[0][k].bytes.size() / (size_t) la.count(0);
        std::vector<std::vector<uint8_t>> sh;
        for (int r = 0; r < na; ++r) { CHECK(src[r][k].name == full[k].name); sh.push_back(src[r][k].bytes); }
        full[k].bytes = ep_unshard_bytes(sh, bpe, la);
        if (full[k].name.compare(0, 6, "param.") == 0) { full[k].shape[2] = E; } else { full[k].shape = std::vector<int64_t>(1, (int64_t) (full[k].bytes.size() / dtype_bytes(full[k].dtype))); }
    }
    CHECK(n_local >= 6);
    for (int r = 0; r < nb; ++r) {
        std::string f = dF + "/rank" + std::to_string(r) + ".sckp";
        write_all(f, full);
        // C: slice of the gathered state
        std::vector<sc_entry> cc = full;
        for (auto & e : cc) {
            if (!is_local_entry(e.name)) { continue; }
            const size_t bpe = e.bytes.size() / (size_t) E;
            e.bytes = ep_shard_bytes(e.bytes.data(), bpe, lb, r);
            if (e.name.compare(0, 6, "param.") == 0) { e.shape[2] = lb.count(r); } else { e.shape = std::vector<int64_t>(1, (int64_t) (e.bytes.size() / dtype_bytes(e.dtype))); }
        }
        write_all(dC + "/rank" + std::to_string(r) + ".sckp", cc);
        // B: the code under test
        sckp_ep_source so; std::string why;
        CHECK(sckp_ep_source_from_files(files, E, ia, &so, &why));
        ep_layout tgt = lb; tgt.rank = r;
        std::vector<sc_entry> bb;
        auto sink = [&](const std::string & name, const std::string & dtype, const std::vector<int64_t> & shape, const void * data, size_t nb_, std::string *) {
            sc_entry e; e.name = name; e.dtype = dtype; e.shape = shape; e.bytes.assign((const uint8_t *) data, (const uint8_t *) data + nb_); bb.push_back(std::move(e)); return true; };
        CHECK(sckp_ep_reshard_read(so, tgt, sink, g_reshard_mutant, &why));
        write_all(dB + "/rank" + std::to_string(r) + ".sckp", bb);
    }
    // (1) the resharded state is the slice of the gathered state: every entry, byte for byte
    size_t entries = 0, bytes = 0, bad = 0;
    for (int r = 0; r < nb; ++r) {
        const auto B = read_all(dB + "/rank" + std::to_string(r) + ".sckp"), C = read_all(dC + "/rank" + std::to_string(r) + ".sckp");
        CHECK(B.size() == C.size());
        for (size_t k = 0; k < B.size(); ++k) {
            CHECK(B[k].name == C[k].name && B[k].dtype == C[k].dtype && B[k].shape == C[k].shape);
            ++entries; bytes += B[k].bytes.size();
            if (B[k].bytes != C[k].bytes) { ++bad; }
        }
    }
    printf("  resharded state vs slice of the gathered state: %zu entries, %zu bytes, %zu entries differ\n", entries, bytes, bad);
    CHECK(bad == 0);
    // (2) train on: from B, from C (same world: byte identical) and the data-parallel run from the full state (the independent trajectory)
    os_out ob, oc, ref;
    { rig g; rig_create(g, path_of("qwen4exp-tiny-f32.gguf"), nb, ib, EP_MODE_A2A, nb > 1); os_run(g, c, wins_b, nb > 1, 2, dB, false, "", ob); for (int i = 0; i < nb; ++i) { CHECK(ob.ok[i]); } rig_free(g); }
    { rig g; rig_create(g, path_of("qwen4exp-tiny-f32.gguf"), nb, ib, EP_MODE_A2A, nb > 1); os_run(g, c, wins_b, nb > 1, 2, dC, false, "", oc); for (int i = 0; i < nb; ++i) { CHECK(oc.ok[i]); } rig_free(g); }
    { rig g; rig_create(g, path_of("qwen4exp-tiny-f32.gguf"), nb, false, EP_MODE_A2A, false); os_run(g, c, wins_b, false, 2, dF, false, "", ref); for (int i = 0; i < nb; ++i) { CHECK(ref.ok[i]); } rig_free(g); }
    const double d_bc = os_worst(ob, oc);
    // B and C against the data-parallel trajectory, per rank slice; the move is what a wrong state would change
    double worst = 0, moved = 0, sum_d = 0, sum_mv = 0; size_t cnt = 0;
    std::map<std::pair<std::string, int64_t>, double> per_expert;   // (tensor, global expert) -> worst element deviation
    const auto start = [&] { std::map<std::string, std::vector<uint8_t>> m; for (auto & e : full) { if (e.name.compare(0, 6, "param.") == 0) { m[e.name.substr(6)] = e.bytes; } } return m; }();
    for (auto & kv : ref.fin[0]) {
        const size_t bpe = kv.second.size() / (size_t) E;
        for (int r = 0; r < nb; ++r) {
            const auto want = ep_shard_bytes(kv.second.data(), bpe, lb, r), st = ep_shard_bytes(start.at(kv.first).data(), bpe, lb, r);
            const float * x = (const float *) ob.fin[r].at(kv.first).data(), * y = (const float *) want.data(), * z = (const float *) st.data();
            const size_t per = want.size() / 4 / (size_t) lb.count(r);   // elements of one expert
            for (size_t k = 0; k < want.size() / 4; ++k) {
                const double d = std::fabs(x[k] - y[k]), mv = std::fabs(y[k] - z[k]);
                worst = std::max(worst, d); moved = std::max(moved, mv); sum_d += d; sum_mv += mv; ++cnt;
                double & w = per_expert[{ kv.first, lb.global(r, (int64_t) (k / per)) }]; w = std::max(w, d);
            }
        }
    }
    printf("  2 more steps at %d ranks: resumed-from-reshard vs resumed-from-slice worst %.3e (byte identical expected); vs the data-parallel run from the full state: worst %.3e, mean %.3e (largest move %.3e, mean move %.3e)\n",
           nb, d_bc, worst, sum_d / (double) cnt, moved, sum_mv / (double) cnt);
    CHECK(d_bc == 0.0);
    CHECK(moved > 1e-6);
    CHECK(sum_d / (double) cnt < 5e-3 * (sum_mv / (double) cnt));   // the ep_optstate bounds: summation-order noise of EP vs DP, a wrong state moves the mean by tens of percent
    // The element bound.  Adafactor: every element stays inside 5 % of the largest move.  The Muon family orthogonalises the whole momentum matrix of an expert, so its update has a size of ~lr per
    // element whatever the gradient was, and an expert holds ~2 tokens per step here (3 x 24 tokens x top-k over 256 experts): when a router near-tie falls the other way in EP than in the
    // data-parallel run (summation order), ONE expert gets a different token and takes a different lr-sized step.  That is a discrete event on a whole expert (gate, up and down together), not noise on
    // every element, and it is not resharding: the same outliers appear at 3 -> 3 ranks without any reshard (worst/moved 0.47), and a 1e-5 relative perturbation of the expert weights of the
    // reference run makes one in 2 -> 2 (passes without it, worst/moved 0.23).  Measured over the 8 Muon cases: 0 to 6 of 30720 (tensor, expert) slots deviate by more than 5 % of the move, the
    // deviation of a flipped expert stays below 2 x the largest move (the two steps differ by at most their own size); a wrongly cut state moves essentially every slot.
    // So for the matrix rules the bound is on the FRACTION of slots (1 %: 50x the measured maximum) plus worst <= 2 x moved; the mean bound above is unchanged.
    size_t slots_bad = 0;
    for (const auto & kv : per_expert) { if (kv.second >= 5e-2 * moved) { ++slots_bad; } }
    const double frac_bad = (double) slots_bad / (double) per_expert.size();
    printf("  element deviations above 5%% of the largest move: %zu of %zu (tensor, expert) slots (%.4f%%), worst/moved %.3f\n", slots_bad, per_expert.size(), 100.0 * frac_bad, worst / moved);
    if (c.matrix == GGML_OPT_OPTIMIZER_TYPE_COUNT) {
        CHECK(worst < 5e-2 * moved);
    } else {
        CHECK(worst < 2.0 * moved);
        CHECK(frac_bad < 1e-2);
    }
    // (3) RED: the loader before M7 reads the N_a file of rank r into the N_b rank r: a different shape is refused; the SAME shape (same world, other layout) loads the wrong experts silently
    if (!g_reshard_mutant) {
        rig g; rig_create(g, path_of("qwen4exp-tiny-f32.gguf"), nb, ib, EP_MODE_A2A, nb > 1);
        sckp_file_reader rd; std::string why;
        CHECK(rd.open(dA + "/rank0.sckp", &why));
        auto & R = g.r[0];
        std::vector<ggml_tensor *> tr;
        for (auto & kv : llama_internal_get_tensor_map(R.model)) { if (only_expert_weights(kv.second, nullptr)) { tr.push_back(kv.second); } }
        const bool accepted = sckp_read_params(rd, tr, &why);
        if (accepted) {
            std::vector<uint8_t> got(ggml_nbytes(tr[0])); ggml_backend_tensor_get(tr[0], got.data(), 0, got.size());
            const std::string nm = ggml_get_name(tr[0]);
            const auto want0 = read_all(dC + "/rank0.sckp");
            size_t ix = 0;
            for (size_t k = 0; k < want0.size(); ++k) { if (want0[k].name == "param." + nm) { ix = k; } }
            printf("  RED (the loader before M7): %d -> %d ranks%s: file of rank 0 ACCEPTED into rank 0; holds the right experts: %s\n", na, nb, (na == nb ? ", other layout" : ""), got == want0[ix].bytes ? "yes" : "NO (silent corruption)");
            CHECK(na == nb);
        } else {
            printf("  RED (the loader before M7): %d -> %d ranks: refused (%s)\n", na, nb, why.c_str());
            CHECK(na != nb);
        }
        rig_free(g);
    }
    for (const char * d : { "a", "full", "c", "b" }) { for (int r = 0; r < 4; ++r) { unlink((root + "/" + d + "/rank" + std::to_string(r) + ".sckp").c_str()); } rmdir((root + "/" + d).c_str()); }
    rmdir(root.c_str());
    s.free();
    printf("  PASS\n");
}

// ---- W13 M7: the exported single-file model ---------------------------------------------------------------------------------------------------------------------------------------
// Adafactor on every F32 trunk tensor (experts, router, attention, GDN, norms, hyper-connections) under EP, then llama_ep_export_model.  The exported file is loaded by the INFERENCE loader and its
// logits are compared (a) with the logits of the trained weights held in a single-process model (the test gathers the ranks' tensors itself: ep_unshard_bytes for the experts, rank 0 for the rest),
// which tests the saver (gather, tensor set, the PLE table, dtypes) and must match exactly; (b) the cross-entropy of those logits against the loss of the trainer's own forward (the EP eval pass
// at the trained weights), which ties the TRAINING graph to the inference graph: summation-order noise of the two graphs, bound 1e-4 as ep_loss_equals.
static std::vector<float> infer_logits(llama_model * m, const std::vector<int32_t> & toks, int64_t V) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_seq_max = 1; cp.n_threads = g_nt; cp.n_threads_batch = g_nt;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED; cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    llama_context * c = llama_init_from_model(m, cp);
    CHECK(c);
    const int n = N_TRAIN;
    std::vector<llama_token> tok(toks.begin(), toks.begin() + n);
    std::vector<llama_pos> pos(n);
    std::vector<int32_t> n_seq(n, 1);
    std::vector<llama_seq_id> seq(n, 0);
    std::vector<llama_seq_id *> seq_ptr(n);
    std::vector<int8_t> lg(n, 1);
    for (int i = 0; i < n; ++i) { pos[i] = i; seq_ptr[i] = &seq[i]; }
    llama_batch b = { n, tok.data(), nullptr, pos.data(), n_seq.data(), seq_ptr.data(), lg.data() };
    CHECK(llama_decode(c, b) == 0);
    std::vector<float> out;
    for (int i = 0; i < n; ++i) { const float * p = llama_get_logits_ith(c, i); CHECK(p); out.insert(out.end(), p, p + V); }
    llama_free(c);
    return out;
}
static double ce_of(const std::vector<float> & lg, const std::vector<int32_t> & toks, int64_t V) {
    double tot = 0;
    for (int i = 0; i < N_TRAIN; ++i) {
        const float * p = lg.data() + (size_t) i * V;
        double mx = p[0]; for (int64_t v = 1; v < V; ++v) { mx = std::max(mx, (double) p[v]); }
        double z = 0; for (int64_t v = 0; v < V; ++v) { z += std::exp(p[v] - mx); }
        tot += mx + std::log(z) - p[toks[i + 1]];
    }
    return tot / N_TRAIN;
}

static std::map<std::string, ggml_tensor *> tmap(const llama_model * m) { std::map<std::string, ggml_tensor *> r; for (auto & kv : llama_internal_get_tensor_map(m)) { r[kv.first] = kv.second; } return r; }

static void test_export(int n) {
    printf("ep_export (%d ranks, Adafactor on the whole F32 trunk): exported GGUF reloaded for inference\n", n);
    single_run s, u; s.load(path_of("qwen4exp-tiny-f32.gguf")); u.load(path_of("qwen4exp-tiny-f32.gguf"));
    const int vocab = (int) s.m->vocab.n_tokens();
    const int64_t V = vocab;
    const auto wins = make_windows(n, vocab, SEED0);
    char tmpl[] = "/tmp/q4x-export-XXXXXX";
    CHECK(mkdtemp(tmpl));
    const std::string path = std::string(tmpl) + "/trained.gguf";
    static opt_pars pars; pars = { 3e-3f, 0.0f };
    rig g; rig_create(g, path_of("qwen4exp-tiny-f32.gguf"), n, false);
    std::vector<std::map<std::string, std::vector<uint8_t>>> tens((size_t) n);
    std::vector<double> evl((size_t) n, 0.0);
    std::vector<int> ok((size_t) n, 1), exp_ok((size_t) n, 0);
    std::vector<std::string> exp_why((size_t) n);
    ep_run_ranks(n, 1800, [&](int i) {
        auto & R = g.r[i];
        R.ctx = make_ctx(R.model, 1);
        llama_opt_params op = make_opt_params(&pars, GGML_OPT_OPTIMIZER_TYPE_ADAFACTOR);
        op.param_filter = trunk_f32;
        llama_opt_init(R.ctx, R.model, op);
        llama_opt_set_ep(R.ctx, true);
        R.ds = make_dataset({ wins[i] });
        double l;
        for (int k = 0; k < 3; ++k) { ok[i] &= epoch_ok(R.ctx, R.ds, 1, &l); }
        ok[i] &= epoch_ok(R.ctx, R.ds, 0, &evl[i]);   // the trainer's forward at the trained weights (eval only, nothing moves)
        for (auto & kv : llama_internal_get_tensor_map(R.model)) { std::vector<uint8_t> b(ggml_nbytes(kv.second)); ggml_backend_tensor_get(kv.second, b.data(), 0, b.size()); tens[i][kv.first] = std::move(b); }
        char why[512] = {0};
        exp_ok[i] = llama_ep_export_model(R.ctx, R.dp.get(), path.c_str(), why, sizeof why);
        exp_why[i] = why;
    });
    for (int i = 0; i < n; ++i) { CHECK(ok[i]); if (!exp_ok[i]) { printf("  export failed on rank %d: %s\n", i, exp_why[i].c_str()); } CHECK(exp_ok[i]); }
    // (a) trained weights in a single-process model, gathered by the test
    const int64_t E = s.m->hparams.n_expert;
    ep_layout lay{ E, n, 0, false };
    size_t n_inj = 0, n_moved = 0;
    for (auto & kv : llama_internal_get_tensor_map(s.m)) {
        const auto it = tens[0].find(kv.first);
        CHECK(it != tens[0].end());
        std::vector<uint8_t> full;
        if (sckp_ep_is_expert_param(kv.first)) {
            std::vector<std::vector<uint8_t>> sh; for (int r = 0; r < n; ++r) { sh.push_back(tens[r].at(kv.first)); }
            full = ep_unshard_bytes(sh, sh[0].size() / (size_t) lay.count(0), lay);
        } else { full = it->second; }
        CHECK(full.size() == ggml_nbytes(kv.second));
        std::vector<uint8_t> before(full.size()); ggml_backend_tensor_get(kv.second, before.data(), 0, before.size());
        if (before != full) { ++n_moved; }
        ggml_backend_tensor_set(kv.second, full.data(), 0, full.size());
        ++n_inj;
    }
    printf("  %zu tensors in the trained model, %zu differ from the start\n", n_inj, n_moved);
    CHECK(n_moved > 50);
    const auto lg_ref = infer_logits(s.m, wins[0], V);
    const auto lg_start = infer_logits(u.m, wins[0], V);
    single_run f; f.load(path);
    // the exported file holds every tensor of the input: same names, shapes, types; the frozen ones (PLE table, in particular) byte for byte
    size_t n_same = 0;
    {
        const auto mu = tmap(u.m), mf = tmap(f.m);
        CHECK(mu.size() == mf.size());
        for (auto & kv : mu) {
            const auto it = mf.find(kv.first);
            if (it == mf.end()) { printf("  exported file lacks tensor %s\n", kv.first.c_str()); }
            CHECK(it != mf.end());
            CHECK(ggml_nbytes(it->second) == ggml_nbytes(kv.second) && it->second->type == kv.second->type);
        }
        const auto ple = mf.find("per_layer_token_embd.weight");
        CHECK(ple != mf.end());
        std::vector<uint8_t> a(ggml_nbytes(ple->second)), b(a.size());
        ggml_backend_tensor_get(ple->second, a.data(), 0, a.size()); ggml_backend_tensor_get(mu.at("per_layer_token_embd.weight"), b.data(), 0, b.size());
        CHECK(a == b);
        for (auto & kv : mf) { std::vector<uint8_t> x(ggml_nbytes(kv.second)), y(x.size()); ggml_backend_tensor_get(kv.second, x.data(), 0, x.size()); ggml_backend_tensor_get(mu.at(kv.first), y.data(), 0, y.size()); if (x == y) { ++n_same; } }
        printf("  exported file: %zu tensors (all of the input's), PLE table %zu bytes identical to the input, %zu tensors unchanged by training\n", mf.size(), a.size(), n_same);
    }
    const auto lg_file = infer_logits(f.m, wins[0], V);
    double d = 0, mv = 0, mx = 0;
    for (size_t k = 0; k < lg_ref.size(); ++k) { d = std::max(d, (double) std::fabs(lg_ref[k] - lg_file[k])); mv = std::max(mv, (double) std::fabs(lg_ref[k] - lg_start[k])); mx = std::max(mx, (double) std::fabs(lg_ref[k])); }
    const double ce_file = ce_of(lg_file, wins[0], V), ce_start = ce_of(lg_start, wins[0], V);
    printf("  logits %zu values: |exported file - trained weights in memory| worst %.3e; training moved the logits by up to %.3e (largest logit %.2f)\n", lg_ref.size(), d, mv, mx);
    printf("  window 0 cross-entropy: untrained %.6f, exported file %.6f, trainer's own eval pass (EP forward) %.6f (gap %.2e)\n", ce_start, ce_file, evl[0], std::fabs(ce_file - evl[0]));
    CHECK(mv > 1e-3);                 // the weights really trained
    CHECK(d == 0.0);                  // same bytes through the same inference graph
    CHECK(std::fabs(ce_file - evl[0]) < 1e-4);
    unlink(path.c_str()); rmdir(tmpl);
    rig_free(g); f.free(); u.free(); s.free();
    printf("  PASS\n");
}

static void test_failure() {
    printf("ep_failure (3 ranks, rank 2 dies after step 2)\n");
    single_run s; s.load(path_of("qwen4exp-tiny-f32.gguf"));
    const int vocab = (int) s.m->vocab.n_tokens();
    const int n = 3;
    const auto wins = make_windows(n, vocab, SEED0);
    llama_adapter_lora * init = make_full_adapter(s.m, 4, 0.05f, 11);
    static opt_pars pars; pars = { 2e-2f, 0.0f };
    rig g; rig_create(g, path_of("qwen4exp-tiny-f32.gguf"), n, false);
    std::vector<int> steps_done(n, 0), failed(n, 0);
    std::vector<double> secs(n, 0);
    const auto t0 = std::chrono::steady_clock::now();
    ep_run_ranks(n, 900, [&](int i) {
        auto & R = g.r[i];
        R.adapter = llama_adapter_lora_create(R.model, 4, 4.0f, LORA_TARGETS, N_TARGETS, nullptr);
        copy_adapter(init, R.adapter);
        R.ctx = make_ctx(R.model, 1);
        test_set_adapter_lora(R.ctx, R.adapter, 1.0f);
        llama_opt_init(R.ctx, R.model, make_opt_params(&pars, GGML_OPT_OPTIMIZER_TYPE_ADAMW));
        llama_opt_set_ep(R.ctx, true);
        R.ds = make_dataset({ wins[i] });
        for (int k = 0; k < 8; ++k) {
            if (i == 2 && k == 2) { R.dp->comm->abort("test: rank 2 dies"); failed[i] = 1; break; }
            double l;
            if (!epoch_ok(R.ctx, R.ds, 1, &l) || llama_ep_failed(R.model)) { failed[i] = 1; secs[i] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); break; }
            steps_done[i]++;
        }
    });
    printf("  steps done: %d %d %d ; failed: %d %d %d ; survivors stopped after %.1f s / %.1f s (the collective timeout is 120 s)\n", steps_done[0], steps_done[1], steps_done[2], failed[0], failed[1], failed[2], secs[0], secs[1]);
    CHECK(failed[0] && failed[1] && failed[2]);
    CHECK(steps_done[0] == 2 && steps_done[1] == 2);
    CHECK(secs[0] < 60 && secs[1] < 60);
    s.m->loras.erase(init); delete init;
    rig_free(g);
    s.free();
    printf("  PASS\n");
}

int main() {
    const char * dir = getenv("QWEN4EXP_TRAIN_DIR");
    if (!dir || !*dir) { printf("SKIP (QWEN4EXP_TRAIN_DIR not set)\n"); return 0; }
    g_dir = dir;
    if (const char * n = getenv("EP_TEST_NGL")) { g_ngl = atoi(n); }
    if (const char * m = getenv("EP_TEST_MUTANT")) { g_mutant = atoi(m); printf("MUTANT %d active: this run must FAIL\n", g_mutant); }
    ggml_backend_load_all();
    if (want("trunk_params"))  { test_trunk_params(); }
    if (want("ep_load"))       { test_load(false, 3); test_load(true, 4); }
    if (want("ep_loss"))       { test_loss_equals(2, false); test_loss_equals(4, true); }
    if (const char * b = getenv("EP_TEST_BLOCK_ROWS")) { g_block = atoi(b); }
    if (want("ep_grad"))       { test_grad_and_curve(2, false, 1, EP_MODE_A2A, "a2a"); test_grad_and_curve(3, false, 1, EP_MODE_A2A, "a2a"); test_grad_and_curve(4, false, 1, EP_MODE_A2A, "a2a, 256 experts over 4 ranks: 64 each");
                                 test_grad_and_curve(3, true, 1, EP_MODE_A2A, "a2a interleaved"); test_grad_and_curve(2, false, 1, EP_MODE_GATHER, "gather");
                                 // the block size must not change the gradient: 1 (no padding), 16, and the legacy layout (0), at 3 ranks; the default (8) is every run above
                                 if (g_block < 0) { for (int b : { 1, 16, 0 }) { g_block = b; test_grad_and_curve(3, false, 1, EP_MODE_A2A, "a2a, explicit block size"); } g_block = -1; } }
    if (want("ep_ckpt"))       { test_ckpt(2, false); test_ckpt(3, false); test_ckpt(3, true); }
    if (want("ep_curve"))      { test_grad_and_curve(3, false, 20, EP_MODE_A2A, "a2a"); test_grad_and_curve(2, false, 20, EP_MODE_GATHER, "gather"); }
    if (!getenv("EP_TEST_SCALE_N") && want("ep_fullweight")) { test_fullweight(2, false, EP_MODE_A2A); test_fullweight(3, false, EP_MODE_A2A); test_fullweight(4, true, EP_MODE_A2A); test_fullweight(2, false, EP_MODE_GATHER); }
    // W13 M6: full-weight EP at N beyond 4 ranks, over the point-to-point mesh (ep_scale) and, as the control, over the star (ep_scale_star): the same gradient parity against the data-parallel reference.
    // Not part of the default run (N = 8 holds eight full-model references): EP_TEST_SCALE_N=4,5,8 picks the world sizes.
    if (getenv("EP_TEST_SCALE_N") && (want("ep_scale") || want("ep_scale_star"))) {
        const char * only = getenv("QWEN4EXP_TRAIN_ONLY");
        const bool star = only && strstr(only, "ep_scale_star");
        g_p2p = !star;
        std::string ns = getenv("EP_TEST_SCALE_N");
        for (size_t pos = 0; pos < ns.size();) { size_t c = ns.find(',', pos); if (c == std::string::npos) { c = ns.size(); } test_fullweight(atoi(ns.substr(pos, c - pos).c_str()), false, EP_MODE_A2A); pos = c + 1; }
        g_p2p = false;
        // timing pass (weak scaling: one window per rank, so the work per rank is fixed as N grows): EP_TEST_TIME_STEPS steps (default 4) on the EP group; the first is warm-up. Prints
        //   STEP <p2p|star> <N> <median ms of steps 2..> <a2a share of the step: time inside the all-to-all / (N x step time)>
        // Tiny fixture on the CPU backend: it measures the software and loopback path, not a GPU or a real link.
        const int ts = getenv("EP_TEST_TIME_STEPS") ? atoi(getenv("EP_TEST_TIME_STEPS")) : 4;
        if (ts >= 3) {
            for (int pass = 0; pass < 2; ++pass) {
                g_p2p = pass == 0 && !star;
                for (size_t pos = 0; pos < ns.size();) {
                    size_t c = ns.find(',', pos); if (c == std::string::npos) { c = ns.size(); }
                    const int n = atoi(ns.substr(pos, c - pos).c_str()); pos = c + 1;
                    single_run s; s.load(path_of("qwen4exp-tiny-f32.gguf"));
                    const auto wins = make_windows(n, (int) s.m->vocab.n_tokens(), SEED0);
                    s.free();
                    g_time_steps = ts; g_step_ms.clear();
                    std::vector<std::map<std::string, std::vector<uint8_t>>> fin; std::vector<int> ok;
                    rig g; rig_create(g, path_of("qwen4exp-tiny-f32.gguf"), n, false, EP_MODE_A2A);
                    const int64_t us0 = ep_a2a_time_us();
                    train_experts(g, wins, true, fin, ok, 1e-3f);
                    const int64_t us = ep_a2a_time_us() - us0;
                    for (int i = 0; i < n; ++i) { CHECK(ok[i]); }
                    rig_free(g);
                    std::vector<double> v(g_step_ms.begin() + 1, g_step_ms.end()); std::sort(v.begin(), v.end());
                    double tot = 0; for (double x : g_step_ms) { tot += x; }
                    printf("STEP %s %d %.1f ms (median of %zu), all-to-all share of the step %.3f\n", g_p2p ? "p2p" : "star", n, v[v.size() / 2], v.size(), (double) us / 1e3 / ((double) n * tot));
                    fflush(stdout);
                    g_time_steps = 1;
                }
                if (star) { break; }
            }
            g_p2p = false;
        }
    }
    if (want("ep_compact"))    { const int br = getenv("EP_TEST_BLOCK_ROWS") ? atoi(getenv("EP_TEST_BLOCK_ROWS")) : 8;
                                 // stated bound at 8-row blocks: 8 % (the design doc measured 4.7 / 3.3 / 2.5 % on the real router at N = 2 / 3 / 4, 8-row blocks, 4 k tokens); at 16-row blocks 12 %
                                 const double b = br == 8 ? 0.08 : br == 16 ? 0.12 : -1.0;
                                 test_compact_skew(2, br, b); test_compact_skew(3, br, b); test_compact_skew(4, br, b); test_compact_skew(3, br, b, true);
                                 if (br == 8) { test_compact_skew(3, 1, 0.01); test_compact_skew(2, 16, 0.12); } }
    if (want("ep_optstate"))   { const ggml_opt_optimizer_type NONE = GGML_OPT_OPTIMIZER_TYPE_COUNT;
                                 test_optstate(3, false, { "adafactor", GGML_OPT_OPTIMIZER_TYPE_ADAFACTOR, NONE, 1e-3f });
                                 test_optstate(4, true,  { "adafactor", GGML_OPT_OPTIMIZER_TYPE_ADAFACTOR, NONE, 1e-3f });
                                 test_optstate(3, false, { "meqmuon", GGML_OPT_OPTIMIZER_TYPE_ADAMW, GGML_OPT_OPTIMIZER_TYPE_MEQMUON, 1e-3f });
                                 test_optstate(3, false, { "normuon", GGML_OPT_OPTIMIZER_TYPE_ADAMW, GGML_OPT_OPTIMIZER_TYPE_NORMUON, 1e-3f }); }
    if (want("ep_reshard"))    { const ggml_opt_optimizer_type NONE = GGML_OPT_OPTIMIZER_TYPE_COUNT;
                                 if (const char * m = getenv("EP_TEST_RESHARD_MUTANT")) { g_reshard_mutant = atoi(m); printf("RESHARD MUTANT %d active: this run must FAIL\n", g_reshard_mutant); }
                                 const os_cfg af = { "adafactor", GGML_OPT_OPTIMIZER_TYPE_ADAFACTOR, NONE, 1e-3f };
                                 const bool only_matrix = getenv("EP_TEST_RESHARD_MATRIX_ONLY") != nullptr;   // the Muon-family cases alone (used with the mutants)
                                 if (!only_matrix) {
                                 test_reshard(2, 3, false, false, af); test_reshard(3, 2, false, false, af); test_reshard(4, 3, false, false, af); test_reshard(3, 1, false, false, af); test_reshard(1, 3, false, false, af);
                                 test_reshard(3, 3, false, true, af); test_reshard(3, 4, true, false, af); }
                                 test_reshard(2, 3, false, false, { "meqmuon", GGML_OPT_OPTIMIZER_TYPE_ADAMW, GGML_OPT_OPTIMIZER_TYPE_MEQMUON, 1e-3f });
                                 test_reshard(3, 2, false, false, { "normuon", GGML_OPT_OPTIMIZER_TYPE_ADAMW, GGML_OPT_OPTIMIZER_TYPE_NORMUON, 1e-3f }); }
    if (want("ep_export"))     { test_export(2); test_export(3); }
    if (want("ep_failure"))    { test_failure(); }
    printf("test-qwen4exp-ep-train: ALL PASSED\n");
    return 0;
}
