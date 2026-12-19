// bench-q4x-g1-memory: W13 gate G1. Peak memory of ONE full-weight training step of a qwen4exp model (real weights, CPU) as a function of the window length, with the
// recipe the W13 design proposes (BF16 trainable parameters + stochastic rounding, 8-bit AdamW or Adafactor) and with / without gradient checkpointing.
//
//   bench-q4x-g1-memory MODEL.gguf TOKENS.txt --window T [--opt adamw8bit|adafactor|adamw|sgd] [--ckpt 0|1] [--threads N] [--fa 0|1] [--steps S] [--experts 0|1]
//
//   MODEL.gguf  a qwen4exp GGUF, normally a leading-layer cut of the real BF16 file (tests/qwen4exp/real/w6_sparse_subset.py). Every F32 / BF16 tensor of the trunk is trainable
//               except the PLE table, token_embd (an existing FIXME of opt_init) and the QSA indexer (decision D2: no gradient).
//   --experts 0 leaves the routed experts frozen (dense-only control, to attribute the cost).
//
// It prints one `G1 ...` line with: parameters / state / gradient bytes of the trainable set, the anonymous and file-backed resident set at the peak of the step (sampled
// every 50 ms from /proc/self/status, so it is the real process figure, not an estimate), and the scheduler compute buffer. Anonymous memory is what a rank must hold in RAM / GTT;
// file-backed pages are the mapped weights (re-readable, they can be dropped).
#include "llama.h"
#include "llama-model.h"
#include "llama-context.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-opt.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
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

static std::atomic<long> g_peak_anon{0}, g_peak_file{0}, g_peak_rss{0};
static std::atomic<bool> g_run{true};
static void sampler() {
    while (g_run.load()) {
        const long a = kb_of("RssAnon:"), fl = kb_of("RssFile:");
        if (a > g_peak_anon.load()) { g_peak_anon = a; }
        if (fl > g_peak_file.load()) { g_peak_file = fl; }
        if (a + fl > g_peak_rss.load()) { g_peak_rss = a + fl; }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

static void quiet_log(ggml_log_level level, const char * text, void *) {
    static const bool v = getenv("G1_VERBOSE") != nullptr;
    if (v || level >= GGML_LOG_LEVEL_ERROR) { fputs(text, stderr); }
}

static bool g_experts = true;
static bool trunk_filter(const ggml_tensor * t, void *) {
    const char * n = t->name;
    if (strstr(n, "per_layer_token_embd") || strstr(n, "token_embd") || strstr(n, "indexer")) { return false; }
    if (!g_experts && strstr(n, "_exps")) { return false; }
    return true;
}

struct pars_t { float lr; };
static ggml_opt_optimizer_params get_pars(void * ud) {
    ggml_opt_optimizer_params r = ggml_opt_get_default_optimizer_params(nullptr);
    const float lr = ((pars_t *) ud)->lr;
    r.sgd.alpha = r.adamw.alpha = r.adafactor.alpha = r.adamw8bit.alpha = lr;
    return r;
}

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s MODEL.gguf TOKENS.txt --window T [--opt adamw8bit|adafactor|adamw|sgd] [--ckpt 0|1] [--threads N] [--fa 0|1] [--steps S] [--experts 0|1]\n", argv[0]); return 3; }
    const std::string model_path = argv[1], tok_path = argv[2];
    int T = 128, ckpt = 0, threads = 8, fa = 0, steps = 1;
    std::string opt = "adamw8bit";
    for (int i = 3; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--window") { T = atoi(argv[i + 1]); }
        else if (a == "--opt") { opt = argv[i + 1]; }
        else if (a == "--ckpt") { ckpt = atoi(argv[i + 1]); }
        else if (a == "--threads") { threads = atoi(argv[i + 1]); }
        else if (a == "--fa") { fa = atoi(argv[i + 1]); }
        else if (a == "--steps") { steps = atoi(argv[i + 1]); }
        else if (a == "--experts") { g_experts = atoi(argv[i + 1]) != 0; }
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 3; }
    }
    std::vector<int32_t> tok;
    { std::ifstream in(tok_path); long v; while (in >> v) { tok.push_back((int32_t) v); } }
    CHECK((int) tok.size() >= T + 1);

    std::thread th(sampler);
    llama_backend_init();
    llama_log_set(quiet_log, nullptr);
    const long rss0 = kb_of("VmRSS:");

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0; mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    llama_model * m = llama_model_load_from_file(model_path.c_str(), mp);
    CHECK(m != nullptr);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = T; cp.n_batch = T; cp.n_ubatch = T; cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    llama_context * ctx = llama_init_from_model(m, cp);
    CHECK(ctx != nullptr);
    const long anon_loaded = kb_of("RssAnon:"), file_loaded = kb_of("RssFile:");

    // The weights are a read-only file mapping: the optimizer step writes them. Re-home every trainable tensor into anonymous memory (what a trainer that loads the
    // trunk without mmap holds anyway); the PLE table, token_embd and the indexer stay mapped and untouched.
    size_t rehomed = 0;
    for (auto & kv : llama_internal_get_tensor_map(m)) {
        ggml_tensor * t = kv.second;
        if (!(t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_F32) || !trunk_filter(t, nullptr)) { continue; }
        const size_t nb = ggml_nbytes(t);
        void * p = aligned_alloc(64, (nb + 63) / 64 * 64);
        CHECK(p != nullptr);
        ggml_backend_tensor_get(t, p, 0, nb);
        t->data = p; t->buffer = ggml_backend_cpu_buffer_from_ptr(p, nb);
        rehomed += nb;
    }
    const long anon_rehomed = kb_of("RssAnon:");

    pars_t pars = { 1e-5f };
    llama_opt_params op{};
    op.n_ctx_train = T;
    op.param_filter = trunk_filter;
    op.get_opt_pars = get_pars; op.get_opt_pars_ud = &pars;
    op.optimizer_type = opt == "adafactor" ? GGML_OPT_OPTIMIZER_TYPE_ADAFACTOR : opt == "adamw" ? GGML_OPT_OPTIMIZER_TYPE_ADAMW : opt == "sgd" ? GGML_OPT_OPTIMIZER_TYPE_SGD : GGML_OPT_OPTIMIZER_TYPE_ADAMW8BIT;
    op.gradient_checkpointing = ckpt != 0;
    op.max_grad_norm = 0.0f;
    op.train_low_precision = true;       // BF16 weights train, stochastic rounding (master_weights NONE)
    op.master_weights = GGML_OPT_MASTER_NONE;
    op.sr_seed = 1;
    llama_opt_init(ctx, m, op);
    const long anon_init = kb_of("RssAnon:");

    // the trainable set
    std::vector<ggml_tensor *> tr(1 << 16);
    const int ntr = llama_opt_trainables(ctx, tr.data(), (int) tr.size());
    double p_bytes = 0, p_el = 0, p_bf16_el = 0, p_f32_el = 0, exp_el = 0;
    for (int i = 0; i < ntr; ++i) {
        const double n = (double) ggml_nelements(tr[i]);
        p_el += n; p_bytes += (double) ggml_nbytes(tr[i]);
        if (tr[i]->type == GGML_TYPE_BF16) { p_bf16_el += n; } else { p_f32_el += n; }
        if (strstr(tr[i]->name, "_exps")) { exp_el += n; }
    }

    // one window, `steps` optimizer steps
    ggml_opt_dataset_t ds = ggml_opt_dataset_init(GGML_TYPE_I32, GGML_TYPE_I32, T, T, 1, 1);
    memcpy(ggml_opt_dataset_data(ds)->data, tok.data(), (size_t) T * 4);
    memcpy(ggml_opt_dataset_labels(ds)->data, tok.data() + 1, (size_t) T * 4);
    g_peak_anon = 0; g_peak_file = 0; g_peak_rss = 0;   // the peak of the STEP (the load and the init are reported separately)
    double loss0 = 0, loss1 = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < steps; ++s) {
        ggml_opt_result_t rt = ggml_opt_result_init(), re = ggml_opt_result_init();
        llama_opt_epoch(ctx, ds, rt, re, /*idata_split=*/ 1, nullptr, nullptr);
        CHECK(ggml_opt_last_compute_status(llama_opt_get_context(ctx)) == GGML_STATUS_SUCCESS);
        double u; ggml_opt_result_loss(rt, s == 0 ? &loss0 : &loss1, &u);
        ggml_opt_result_free(rt); ggml_opt_result_free(re);
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double state_b = (double) ggml_opt_state_bytes(llama_opt_get_context(ctx));
    const long anon_after = kb_of("RssAnon:");
    g_run = false; th.join();

    const double GB = 1e9;
    printf("G1 model=%s T=%d opt=%s ckpt=%d fa=%d experts=%d | trainable_tensors=%d params=%.3fB (bf16 %.3fB, f32 %.3fB, experts %.3fB) param_bytes=%.2fGB state_bytes=%.2fGB (%.2f B/param) "
           "grad_accum_f32=%.2fGB | anon_loaded=%.2fGB anon_after_init=%.2fGB (rehomed %.2fGB, anon after rehome %.2fGB) file_loaded=%.2fGB | STEP peak anon=%.2fGB file=%.2fGB total=%.2fGB | anon_after=%.2fGB | step_s=%.1f loss=%.4f->%.4f\n",
           model_path.c_str(), T, opt.c_str(), ckpt, fa, g_experts ? 1 : 0, ntr, p_el / 1e9, p_bf16_el / 1e9, p_f32_el / 1e9, exp_el / 1e9, p_bytes / GB, state_b / GB, p_el > 0 ? state_b / p_el : 0.0,
           p_el * 4 / GB, anon_loaded * 1024.0 / GB, anon_init * 1024.0 / GB, rehomed / GB, anon_rehomed * 1024.0 / GB, file_loaded * 1024.0 / GB, g_peak_anon.load() * 1024.0 / GB, g_peak_file.load() * 1024.0 / GB, g_peak_rss.load() * 1024.0 / GB,
           anon_after * 1024.0 / GB, secs, loss0, steps > 1 ? loss1 : loss0);
    (void) rss0;
    fflush(stdout);
    _exit(0);   // no teardown of a multi-GB model
}
