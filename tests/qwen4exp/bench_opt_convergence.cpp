// bench-q4x-optconv: W13 phase 3b. Does Adafactor (or 8-bit AdamW) converge on FULL-WEIGHT qwen4exp training comparably to AdamW? One process, CPU, one loss curve per run.
//
//   bench-q4x-optconv MODEL.gguf --opt adamw|adamw8bit|adafactor|sgd [--lr X] [--wd X] [--clip-d X] [--decay X] [--steps S] [--window T] [--pool K] [--heldout H]
//                     [--warmup W] [--final-frac F] [--seed N] [--threads N] [--eval-every E] [--experts 0|1] [--mmap 0|1] [--master none|fp32] [--vocab V] [--noise P]
//
// Trainable set: every F32 / BF16 tensor of the trunk except the PLE table, token_embd and the QSA indexer (the W13 recipe; the same filter as bench-q4x-g1-memory). With
// --experts 0 the routed experts stay frozen (dense-only control). BF16 parameters train with stochastic rounding (or an fp32 master copy with --master fp32).
//
// DATA is the SAME for every optimizer (fixed by --seed): a learnable bigram language over the first V token ids, next = perm[cur] with probability 1 - noise, else a uniform
// token (V = 64 and noise 0.15 by default: the best attainable loss is about 0.80 nats). `--pool K` training windows are cycled, one window = one optimizer step; `--heldout H` fresh windows
// from the same language measure generalisation (a model that only memorised the pool does not improve there).
// LR SCHEDULE (the same for every optimizer): linear warm-up over --warmup steps, then cosine decay to --final-frac x lr at the last step.
//
// Output, one line each:   STEP <s> <lr> <train loss>     EVAL <s> <held-out loss>     OPTCONV ... (the summary: first / last-10-mean / held-out / min / nonfinite / step time / state bytes / peak RSS)
// A run whose loss goes non-finite stops early and reports diverged=1.
#include "llama.h"
#include "llama-model.h"
#include "llama-context.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-opt.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)

static long kb_of(const char * key) {
    FILE * f = fopen("/proc/self/status", "r");
    if (!f) { return -1; }
    char line[256]; long v = -1; const size_t kl = strlen(key);
    while (fgets(line, sizeof line, f)) { if (!strncmp(line, key, kl)) { v = atol(line + kl); break; } }
    fclose(f);
    return v;
}
static void quiet_log(ggml_log_level level, const char * text, void *) {
    static const bool v = getenv("OPTCONV_VERBOSE") != nullptr;
    if (v || level >= GGML_LOG_LEVEL_ERROR) { fputs(text, stderr); }
}

static bool g_experts = true, g_head = true;
static bool trunk_filter(const ggml_tensor * t, void *) {
    const char * n = t->name;
    if (strstr(n, "per_layer_token_embd") || strstr(n, "token_embd") || strstr(n, "indexer")) { return false; }
    if (!g_experts && strstr(n, "_exps")) { return false; }
    if (!g_head && !strcmp(n, "output.weight")) { return false; }
    return true;
}

struct pars_t { float lr, wd, clip_d, decay, mlr, rho; };
static ggml_opt_optimizer_params get_pars(void * ud) {
    const pars_t * p = (const pars_t *) ud;
    ggml_opt_optimizer_params r = ggml_opt_get_default_optimizer_params(nullptr);
    r.sgd.alpha = r.adamw.alpha = r.adafactor.alpha = r.adamw8bit.alpha = p->lr;
    r.sgd.wd = r.adamw.wd = r.adafactor.wd = r.adamw8bit.wd = p->wd;
    if (p->clip_d > 0) { r.adafactor.clip_d = p->clip_d; }
    r.adafactor.decay = p->decay;
    r.meqmuon.alpha = r.normuon.alpha = p->mlr; r.meqmuon.wd = r.normuon.wd = p->wd;
    if (p->rho > 0) { r.meqmuon.rho = r.normuon.rho = p->rho; }
    return r;
}

static std::vector<int32_t> make_window(const std::vector<int32_t> & perm, int V, int T, double noise, std::mt19937 & rng) {
    std::vector<int32_t> w(T + 1);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    w[0] = (int32_t) (rng() % (uint32_t) V);
    for (int i = 1; i <= T; ++i) { w[i] = u(rng) < noise ? (int32_t) (rng() % (uint32_t) V) : perm[w[i - 1]]; }
    return w;
}

static ggml_opt_dataset_t make_ds(const std::vector<std::vector<int32_t>> & wins, int T) {
    ggml_opt_dataset_t ds = ggml_opt_dataset_init(GGML_TYPE_I32, GGML_TYPE_I32, T, T, (int64_t) wins.size(), 1);
    for (size_t w = 0; w < wins.size(); ++w) {
        memcpy((int32_t *) ggml_opt_dataset_data(ds)->data + w * T, wins[w].data(), (size_t) T * 4);
        memcpy((int32_t *) ggml_opt_dataset_labels(ds)->data + w * T, wins[w].data() + 1, (size_t) T * 4);
    }
    return ds;
}

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s MODEL.gguf --opt adamw|adamw8bit|adafactor|sgd [--lr X] ... (see the header of the source)\n", argv[0]); return 3; }
    const std::string model_path = argv[1];
    std::string opt = "adamw", master = "none";
    pars_t pars = { 1e-3f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    int stride = 0;   // --stride S: window i starts at token i*S (default T + 1), so a short window is a prefix of a longer one
    std::string tokens;   // real token ids (one line, space separated): consecutive windows of T + 1 tokens, the first --pool train, the next --heldout held-out (replaces the synthetic language)
    std::string muon;   // "" | meqmuon | normuon: the matrix rule of the hybrid (the 2-D / 3-D trunk matrices); --opt is the rule of everything else
    int steps = 200, T = 24, pool = 8, heldout = 4, warmup = 10, threads = 8, eval_every = 25, V = 64, use_mmap = 0;
    float final_frac = 0.1f, noise = 0.15f;
    unsigned seed = 1;
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string a = argv[i]; const char * v = argv[i + 1];
        if (a == "--opt") { opt = v; } else if (a == "--lr") { pars.lr = (float) atof(v); } else if (a == "--wd") { pars.wd = (float) atof(v); }
        else if (a == "--clip-d") { pars.clip_d = (float) atof(v); } else if (a == "--decay") { pars.decay = (float) atof(v); }
        else if (a == "--steps") { steps = atoi(v); } else if (a == "--window") { T = atoi(v); } else if (a == "--pool") { pool = atoi(v); }
        else if (a == "--heldout") { heldout = atoi(v); } else if (a == "--warmup") { warmup = atoi(v); } else if (a == "--final-frac") { final_frac = (float) atof(v); }
        else if (a == "--seed") { seed = (unsigned) atoi(v); } else if (a == "--threads") { threads = atoi(v); } else if (a == "--eval-every") { eval_every = atoi(v); }
        else if (a == "--experts") { g_experts = atoi(v) != 0; } else if (a == "--mmap") { use_mmap = atoi(v); } else if (a == "--master") { master = v; }
        else if (a == "--muon") { muon = v; } else if (a == "--mlr") { pars.mlr = (float) atof(v); } else if (a == "--rho") { pars.rho = (float) atof(v); }
        else if (a == "--tokens") { tokens = v; } else if (a == "--stride") { stride = atoi(v); } else if (a == "--head") { g_head = atoi(v) != 0; }
        else if (a == "--vocab") { V = atoi(v); } else if (a == "--noise") { noise = (float) atof(v); }
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 3; }
    }
    ggml_opt_optimizer_type ot = GGML_OPT_OPTIMIZER_TYPE_COUNT;
    if (opt == "adamw") { ot = GGML_OPT_OPTIMIZER_TYPE_ADAMW; } else if (opt == "adamw8bit") { ot = GGML_OPT_OPTIMIZER_TYPE_ADAMW8BIT; }
    else if (opt == "adafactor") { ot = GGML_OPT_OPTIMIZER_TYPE_ADAFACTOR; } else if (opt == "sgd") { ot = GGML_OPT_OPTIMIZER_TYPE_SGD; }
    CHECK(ot != GGML_OPT_OPTIMIZER_TYPE_COUNT);

    llama_backend_init();
    llama_log_set(quiet_log, nullptr);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0; mp.load_mode = use_mmap != 0 ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    llama_model * m = llama_model_load_from_file(model_path.c_str(), mp);
    CHECK(m != nullptr);
    V = std::min<int>(V, (int) m->vocab.n_tokens());
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = T; cp.n_batch = T; cp.n_ubatch = T; cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    llama_context * ctx = llama_init_from_model(m, cp);
    CHECK(ctx != nullptr);

    if (use_mmap) {   // mapped weights are read-only: re-home every trainable tensor into anonymous memory
        for (auto & kv : llama_internal_get_tensor_map(m)) {
            ggml_tensor * t = kv.second;
            if (!(t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_F32) || !trunk_filter(t, nullptr)) { continue; }
            const size_t nb = ggml_nbytes(t);
            void * p = aligned_alloc(64, (nb + 63) / 64 * 64);
            CHECK(p != nullptr);
            ggml_backend_tensor_get(t, p, 0, nb);
            t->data = p; t->buffer = ggml_backend_cpu_buffer_from_ptr(p, nb);
        }
    }

    llama_opt_params op{};
    op.n_ctx_train = T;
    op.param_filter = trunk_filter;
    op.get_opt_pars = get_pars; op.get_opt_pars_ud = &pars;
    op.optimizer_type = ot;
    op.gradient_checkpointing = false;
    op.max_grad_norm = 0.0f;
    op.train_low_precision = true;
    op.master_weights = master == "fp32" ? GGML_OPT_MASTER_FP32 : GGML_OPT_MASTER_NONE;
    op.sr_seed = 1;
    llama_opt_init(ctx, m, op);

    std::vector<ggml_tensor *> tr(1 << 16);
    CHECK(muon.empty() || muon == "meqmuon" || muon == "normuon");
    if (!muon.empty() && pars.mlr <= 0) { pars.mlr = pars.lr; }
    const int ntr = llama_opt_trainables(ctx, tr.data(), (int) tr.size());
    double n_par = 0, n_exp = 0, n_muon = 0;
    if (!muon.empty()) {   // the standard hybrid: the matrix rule on every 2-D / 3-D trunk matrix, the base optimizer on norms, the router, the LM head and the PLE projections
        for (int i = 0; i < ntr; ++i) {
            const char * n = tr[i]->name;
            if (ggml_n_dims(tr[i]) < 2 || strstr(n, "norm") || strstr(n, "ffn_gate_inp") || strstr(n, "output") || strstr(n, "ple")) { continue; }
            ggml_opt_set_param_optimizer(llama_opt_get_context(ctx), tr[i], muon == "meqmuon" ? GGML_OPT_OPTIMIZER_TYPE_MEQMUON : GGML_OPT_OPTIMIZER_TYPE_NORMUON);
            n_muon += (double) ggml_nelements(tr[i]);
        }
    }
    for (int i = 0; i < ntr; ++i) { n_par += (double) ggml_nelements(tr[i]); if (strstr(tr[i]->name, "_exps")) { n_exp += (double) ggml_nelements(tr[i]); } }

    // the data: identical for every optimizer
    std::mt19937 rng(seed);
    std::vector<int32_t> perm(V);
    for (int i = 0; i < V; ++i) { perm[i] = i; }
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<std::vector<int32_t>> train, held;
    if (!tokens.empty()) {
        std::vector<int32_t> ids; FILE * f = fopen(tokens.c_str(), "r"); CHECK(f != nullptr);
        long v; while (fscanf(f, "%ld", &v) == 1) { ids.push_back((int32_t) v); }
        fclose(f);
        const int st = stride > 0 ? stride : T + 1;
        CHECK((int) ids.size() >= (pool + heldout - 1) * st + T + 1);
        for (int i = 0; i < pool + heldout; ++i) { std::vector<int32_t> w(ids.begin() + (size_t) i * st, ids.begin() + (size_t) i * st + T + 1); (i < pool ? train : held).push_back(w); }
    } else {
        for (int i = 0; i < pool; ++i) { train.push_back(make_window(perm, V, T, noise, rng)); }
        for (int i = 0; i < heldout; ++i) { held.push_back(make_window(perm, V, T, noise, rng)); }
    }
    ggml_opt_dataset_t hds = heldout > 0 ? make_ds(held, T) : nullptr;

    auto eval_heldout = [&]() {
        if (!hds) { return 0.0; }
        ggml_opt_result_t rt = ggml_opt_result_init(), re = ggml_opt_result_init();
        llama_opt_epoch(ctx, hds, rt, re, /*idata_split=*/ 0, nullptr, nullptr);
        double l = 0, u; ggml_opt_result_loss(re, &l, &u);
        ggml_opt_result_free(rt); ggml_opt_result_free(re);
        return l;
    };

    const float lr0 = pars.lr, mlr0 = pars.mlr;
    std::vector<double> curve;
    double first = 0, last_eval = 0, min_loss = 1e30, held0 = 0;
    bool diverged = false;
    long peak_rss = 0;
    if (hds) { held0 = eval_heldout(); printf("EVAL 0 %.5f\n", held0); }
    const auto t0 = std::chrono::steady_clock::now();
    double step_secs = 0;
    for (int s = 0; s < steps; ++s) {
        const float prog = steps > warmup ? (float) std::max(0, s - warmup) / (float) (steps - warmup) : 0.0f;
        const float sched = s < warmup ? (float) (s + 1) / (float) warmup : final_frac + (1.0f - final_frac) * 0.5f * (1.0f + cosf((float) M_PI * prog));
        pars.lr = lr0 * sched; pars.mlr = mlr0 * sched;
        ggml_opt_dataset_t ds = make_ds({ train[s % pool] }, T);
        ggml_opt_result_t rt = ggml_opt_result_init(), re = ggml_opt_result_init();
        const auto ts = std::chrono::steady_clock::now();
        llama_opt_epoch(ctx, ds, rt, re, 1, nullptr, nullptr);
        step_secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
        CHECK(ggml_opt_last_compute_status(llama_opt_get_context(ctx)) == GGML_STATUS_SUCCESS);
        double l = 0, u; ggml_opt_result_loss(rt, &l, &u);
        ggml_opt_result_free(rt); ggml_opt_result_free(re); ggml_opt_dataset_free(ds);
        printf("STEP %d %.4e %.5f\n", s, pars.lr, l);
        if (s == 0) { first = l; }
        curve.push_back(l);
        if (std::isfinite(l)) { min_loss = std::min(min_loss, l); }
        peak_rss = std::max(peak_rss, kb_of("RssAnon:"));
        if (!std::isfinite(l) || l > 50.0) { diverged = true; fflush(stdout); break; }
        if (hds && eval_every > 0 && (s + 1) % eval_every == 0) { last_eval = eval_heldout(); printf("EVAL %d %.5f\n", s + 1, last_eval); }
        fflush(stdout);
    }
    if (hds && !diverged && (int) curve.size() == steps && !(eval_every > 0 && steps % eval_every == 0)) { last_eval = eval_heldout(); printf("EVAL %d %.5f\n", steps, last_eval); }
    const double state_b = (double) ggml_opt_state_bytes(llama_opt_get_context(ctx));
    double tail = 0; int nt = 0;
    for (size_t i = curve.size() > 10 ? curve.size() - 10 : 0; i < curve.size(); ++i) { if (std::isfinite(curve[i])) { tail += curve[i]; ++nt; } }
    tail = nt ? tail / nt : NAN;
    printf("OPTCONV opt=%s muon=%s mlr=%g muon_params=%.4fM lr=%g wd=%g clip_d=%g decay=%g steps=%d ran=%zu T=%d pool=%d seed=%u master=%s | params=%.4fM (experts %.4fM) state_bytes=%.0f (%.3f B/param) | "
           "loss0=%.5f tail10=%.5f min=%.5f heldout0=%.5f heldout_end=%.5f diverged=%d | step_ms=%.1f peak_anon_gb=%.2f\n",
           opt.c_str(), muon.empty() ? "none" : muon.c_str(), mlr0, n_muon / 1e6, lr0, pars.wd, pars.clip_d, pars.decay, steps, curve.size(), T, pool, seed, master.c_str(), n_par / 1e6, n_exp / 1e6, state_b, n_par > 0 ? state_b / n_par : 0.0,
           first, tail, min_loss, held0, last_eval, diverged ? 1 : 0, curve.empty() ? 0.0 : 1e3 * step_secs / curve.size(), peak_rss / 1048576.0);
    fflush(stdout);
    _exit(0);
}
