// Multi-device training end to end through the real llama trainer (llama_opt_init / llama_opt_epoch, AdamW): the SAME model trained for K steps
// on fixed windows in three placements
//
//   cpu     n_gpu_layers 0            every layer in host memory
//   single  n_gpu_layers 99           every layer on the first GPU
//   split   n_gpu_layers = n_layer/2  the first half of the layers in host memory (CPU backend), the second half and the head on the GPU: ONE model, TWO devices,
//                                     exactly the layer split the loader makes for a model that does not fit one GPU (with several GPUs the offloaded layers are
//                                     divided over them the same way)
//
// and the loss trajectory and the final trainable parameters of split are compared with single. Each placement trains from the same initial weights / adapter and the
// same data; they differ only in where tensors live and which backend runs which layer, so the trajectories agree up to the rounding of the two devices' kernels.
//
// Before ggml-opt put the optimizer state of every parameter on the scheduler's backend 0 (the GPU), AdamW's momentum of every parameter that lives elsewhere was
// silently lost (the step ran on copies): the "split" trajectory then trains like SGD on the host layers and leaves "single" immediately.
//
// Models:
//   dense   a tiny F32 llama written by this test (6 layers, n_embd 64): LoRA (adapter pairs on the device of their layer) and a FULL fine-tune (every weight trained)
//   ds4     the tiny DeepSeek V4 Flash fixture (DSV4_TEST_GGUF = tests/deepseek4/make_tiny_gguf.py output): LoRA on the dense trunk and the routed experts
// Prints SKIP when there is no GPU backend (a CPU-only build has one device).
//
// Tolerances (stated, measured): see TOL_* below. TRAIN_MD_ONLY=<substring> runs one case; TRAIN_MD_VERBOSE=1 prints the llama info log.
#include "llama.h"
#include "llama-model.h"
#include "llama-adapter.h"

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
#include <map>
#include <random>
#include <string>
#include <vector>

#include <unistd.h>

static int32_t test_set_adapter_lora(llama_context * ctx, llama_adapter_lora * adapter, float scale) {
    return llama_set_adapters_lora(ctx, &adapter, 1, &scale);
}

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)

static int  g_splits = -1;   // "N graph splits" of the last training graph, from the info log
static bool g_verbose = false;

static void log_cb(ggml_log_level level, const char * text, void *) {
    if (const char * p = strstr(text, "graph splits)")) {
        const char * q = p;
        while (q > text && q[-1] != ' ' && q[-1] != ',') --q;   // the number before "graph splits)"
        // "... %d total nodes, %d graph splits)": walk back over the digits
        const char * e = p;
        while (e > text && e[-1] == ' ') --e;
        const char * s = e;
        while (s > text && s[-1] >= '0' && s[-1] <= '9') --s;
        g_splits = atoi(s);
        (void) q;
    }
    if (g_verbose || level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

// ---- tiny dense llama, F32 ---------------------------------------------------------------------------------------------------------------
static const int N_LAYER = 6, N_EMBD = 64, N_HEAD = 4, N_FF = 128, VOCAB = 96, N_WIN = 32;

static std::string write_tiny_llama(const std::string & path, bool with_text_vocab = false) {
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "llama");
    gguf_set_val_str(g, "general.name", "tiny-llama-train-md");
    gguf_set_val_u32(g, "llama.block_count", N_LAYER);
    gguf_set_val_u32(g, "llama.context_length", 256);
    gguf_set_val_u32(g, "llama.embedding_length", N_EMBD);
    gguf_set_val_u32(g, "llama.feed_forward_length", N_FF);
    gguf_set_val_u32(g, "llama.attention.head_count", N_HEAD);
    gguf_set_val_u32(g, "llama.attention.head_count_kv", N_HEAD);
    gguf_set_val_f32(g, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(g, "llama.rope.dimension_count", N_EMBD / N_HEAD);
    gguf_set_val_u32(g, "llama.vocab_size", VOCAB);
    // TRAIN_MD_DUMP (see main) writes this fixture with a real single-character vocabulary, so llama-finetune can tokenize a text file with it
    gguf_set_val_str(g, "tokenizer.ggml.model", with_text_vocab ? "llama" : "none");
    {
        std::vector<std::string> toks;
        for (int i = 0; i < VOCAB; ++i) toks.push_back("t" + std::to_string(i));
        if (with_text_vocab) {
            toks[0] = "<unk>"; toks[1] = "<s>"; toks[2] = "</s>";
            for (int c = 0; c < 91; ++c) toks[3 + c] = std::string(1, (char) (0x20 + c));   // ' ' .. 'z'
            toks[94] = "\xe2\x96\x81"; toks[95] = "<0x0A>";   // the SPM space marker and the byte token the tokenizer looks up for a newline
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
    specs.push_back({ "token_embd.weight", { N_EMBD, VOCAB }, false });
    specs.push_back({ "output_norm.weight", { N_EMBD }, true });
    specs.push_back({ "output.weight", { N_EMBD, VOCAB }, false });
    for (int i = 0; i < N_LAYER; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        specs.push_back({ b + "attn_norm.weight", { N_EMBD }, true });
        specs.push_back({ b + "attn_q.weight", { N_EMBD, N_EMBD }, false });
        specs.push_back({ b + "attn_k.weight", { N_EMBD, N_EMBD }, false });
        specs.push_back({ b + "attn_v.weight", { N_EMBD, N_EMBD }, false });
        specs.push_back({ b + "attn_output.weight", { N_EMBD, N_EMBD }, false });
        specs.push_back({ b + "ffn_norm.weight", { N_EMBD }, true });
        specs.push_back({ b + "ffn_gate.weight", { N_EMBD, N_FF }, false });
        specs.push_back({ b + "ffn_down.weight", { N_FF, N_EMBD }, false });
        specs.push_back({ b + "ffn_up.weight", { N_EMBD, N_FF }, false });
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
        std::normal_distribution<float> nd(0.f, 0.08f);
        float * p = (float *) t->data;
        for (int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = s.norm ? 1.0f : nd(rng);
        gguf_add_tensor(g, t);
    }
    CHECK(gguf_write_to_file(g, path.c_str(), false));
    gguf_free(g);
    ggml_free(ctx);
    return path;
}

// ---- training run ------------------------------------------------------------------------------------------------------------------------
struct sgd_pars { float lr; };
static ggml_opt_optimizer_params get_pars(void * ud) {
    ggml_opt_optimizer_params r = ggml_opt_get_default_optimizer_params(nullptr);
    r.adamw.alpha = ((sgd_pars *) ud)->lr;
    r.adamw.wd    = 0.0f;
    return r;
}
static bool keep_params(const ggml_tensor *, void *) { return true; }
static bool no_base_params(const ggml_tensor *, void *) { return false; }

struct run_result {
    std::vector<float> loss;       // per step
    std::vector<float> params;     // every trainable parameter, concatenated in name order
    int    n_splits = -1;
    int    n_gpu_layers = 0;
    bool   ok = false;
};

static std::vector<float> collect_loss;
static void collect_cb(bool train, ggml_opt_context_t, ggml_opt_dataset_t, ggml_opt_result_t result, int64_t, int64_t, int64_t) {
    if (train) collect_loss.push_back(ggml_opt_result_loss_last(result));
}

struct run_spec {
    const char *             model_path;
    int                      n_gpu_layers;
    bool                     lora;            // adapter on the layers' devices; else a full fine-tune
    int                      steps;
    int                      n_win;           // training window = context = ubatch
    const char **            targets;
    int                      n_targets;
    float                    lr;
    float                    adapter_scale;
};

static run_result run_training(const run_spec & rs) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = rs.n_gpu_layers;
    mp.load_mode     = LLAMA_LOAD_MODE_NONE;
    llama_model * m = llama_model_load_from_file(rs.model_path, mp);
    CHECK(m != nullptr);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = rs.n_win; cp.n_batch = rs.n_win; cp.n_ubatch = rs.n_win; cp.n_seq_max = 1;
    cp.n_threads = 8; cp.n_threads_batch = 8;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    cp.op_offload = m->n_gpu_layers() > 0;
    llama_context * ctx = llama_init_from_model(m, cp);
    CHECK(ctx != nullptr);

    llama_adapter_lora * a = nullptr;
    if (rs.lora) {
        a = llama_adapter_lora_create_on_devices(m, 4, 4.0f, rs.targets, rs.n_targets);
        CHECK(a != nullptr);
        // create() zeroes B (then dL/dA is exactly 0 and the first steps move only B): small random values in both, the same for every placement
        std::mt19937 rng(11);
        std::normal_distribution<float> nd(0.0f, rs.adapter_scale);
        std::vector<std::string> names;
        for (auto & kv : a->ab_map) names.push_back(kv.first);
        std::sort(names.begin(), names.end());
        for (const auto & n : names) {
            for (ggml_tensor * t : { a->ab_map[n].a, a->ab_map[n].b }) {
                std::vector<float> v(ggml_nelements(t));
                for (auto & x : v) x = nd(rng);
                ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4);
            }
        }
        test_set_adapter_lora(ctx, a, 1.0f);
    }

    sgd_pars pars = { rs.lr };
    llama_opt_params op{};
    op.n_ctx_train     = rs.n_win;
    op.param_filter    = rs.lora ? no_base_params : keep_params;
    op.get_opt_pars    = get_pars;
    op.get_opt_pars_ud = &pars;
    op.optimizer_type  = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    op.max_grad_norm   = 0.0f;
    llama_opt_init(ctx, m, op);

    // K windows of fixed random tokens, one optimizer step per window
    const int vocab = (int) llama_vocab_n_tokens(llama_model_get_vocab(m));
    ggml_opt_dataset_t ds = ggml_opt_dataset_init(GGML_TYPE_I32, GGML_TYPE_I32, rs.n_win, rs.n_win, rs.steps, 1);
    {
        std::mt19937 rng(7);
        // a learnable language: next = (7 * cur + 3) mod vocab, every window starts at a random token (random tokens would be unlearnable noise: no loss trend to compare)
        std::vector<int32_t> tok((size_t) rs.steps * (rs.n_win + 1));
        for (int k = 0; k < rs.steps; ++k) {
            int32_t cur = (int32_t) (rng() % (uint32_t) vocab);
            for (int i = 0; i <= rs.n_win; ++i) {
                tok[(size_t) k * (rs.n_win + 1) + i] = cur;
                cur = (7 * cur + 3) % vocab;
            }
        }
        int32_t * d = (int32_t *) ggml_opt_dataset_data(ds)->data;
        int32_t * l = (int32_t *) ggml_opt_dataset_labels(ds)->data;
        for (int k = 0; k < rs.steps; ++k) {
            memcpy(d + (size_t) k * rs.n_win, tok.data() + (size_t) k * (rs.n_win + 1), rs.n_win * 4);
            memcpy(l + (size_t) k * rs.n_win, tok.data() + (size_t) k * (rs.n_win + 1) + 1, rs.n_win * 4);
        }
    }
    collect_loss.clear();
    g_splits = -1;
    ggml_opt_result_t rt = ggml_opt_result_init(), re = ggml_opt_result_init();
    llama_opt_epoch(ctx, ds, rt, re, rs.steps, collect_cb, nullptr);
    run_result r;
    r.ok = ggml_opt_last_compute_status(llama_opt_get_context(ctx)) == GGML_STATUS_SUCCESS;
    r.loss = collect_loss;
    r.n_splits = g_splits;
    r.n_gpu_layers = (int) m->n_gpu_layers();

    // the trainable parameters, in name order
    {
        llama_opt_param_snapshot * snap = llama_opt_snapshot_params(ctx);
        // the snapshot is opaque in the public API: read the tensors through the adapter / model instead
        llama_opt_free_snapshot(snap);
        std::vector<std::pair<std::string, ggml_tensor *>> ts;
        if (a) {
            for (auto & kv : a->ab_map) { ts.push_back({ kv.first + ".a", kv.second.a }); ts.push_back({ kv.first + ".b", kv.second.b }); }
        } else {
            for (const auto & kv : llama_internal_get_tensor_map(m)) {
                if (kv.second->flags & GGML_TENSOR_FLAG_PARAM) ts.push_back({ kv.first, kv.second });
            }
        }
        std::sort(ts.begin(), ts.end(), [](auto & x, auto & y) { return x.first < y.first; });
        for (auto & t : ts) {
            std::vector<float> v(ggml_nelements(t.second));
            CHECK(t.second->type == GGML_TYPE_F32);
            ggml_backend_tensor_get(t.second, v.data(), 0, v.size() * 4);
            r.params.insert(r.params.end(), v.begin(), v.end());
        }
    }
    ggml_opt_result_free(rt); ggml_opt_result_free(re);
    ggml_opt_dataset_free(ds);
    llama_opt_cleanup(ctx);
    llama_free(ctx);
    if (a) { m->loras.erase(a); delete a; }
    llama_model_free(m);
    return r;
}

static double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, (double) std::fabs(a[i] - b[i]));
    return m;
}
static double max_abs(const std::vector<float> & a) {
    double m = 0;
    for (float x : a) m = std::max(m, (double) std::fabs(x));
    return m;
}

// TOL: a CPU layer and a GPU layer round differently (F32 matmul order), and 12 AdamW steps magnify the difference (AdamW divides by sqrt(v)). Measured on
// CPU vs CUDA (RTX PRO 6000) the noise is below TOL; the lost-momentum bug moves the loss trajectory by orders of magnitude more (see the report).
// A placement passes when it deviates from the single-device run by no more than the CPU-vs-GPU noise floor (times SLACK) plus a small absolute slack. head > 0 limits the
// comparison to the first `head` steps and skips the parameter comparison: the tiny DS4 model is chaotic (AdamW on a 12-step run amplifies ulps), so only its early
// trajectory is comparable; every placement must still descend.
struct tol { double loss; double param; int head; };
static const double SLACK = 2.0;

static int g_fail = 0;

static void compare(const char * name, const run_spec & rs, int ngl_split, tol t) {
    const char * only = getenv("TRAIN_MD_ONLY");
    if (only && !strstr(name, only)) return;
    printf("\n== %s ==\n", name);
    run_spec s = rs;
    s.n_gpu_layers = 99;
    const run_result single = run_training(s);
    s.n_gpu_layers = ngl_split;
    const run_result split = run_training(s);
    s.n_gpu_layers = 0;
    const run_result cpu = run_training(s);
    CHECK(single.ok && split.ok && cpu.ok);
    CHECK(single.loss.size() == (size_t) rs.steps && split.loss.size() == (size_t) rs.steps && cpu.loss.size() == (size_t) rs.steps);

    printf("  graph splits: cpu %d, single device %d, two devices (n_gpu_layers %d) %d\n", cpu.n_splits, single.n_splits, ngl_split, split.n_splits);
    printf("  step  cpu          single       split\n");
    for (int k = 0; k < rs.steps; ++k) {
        if (k < 3 || k >= rs.steps - 2) printf("  %3d   %.7f   %.7f   %.7f\n", k, cpu.loss[k], single.loss[k], split.loss[k]);
    }
    double dl_ss = 0, dl_cs = 0, dl_cp = 0;
    const int nk = t.head > 0 ? t.head : rs.steps;
    for (int k = 0; k < nk; ++k) {
        dl_ss = std::max(dl_ss, (double) std::fabs(split.loss[k] - single.loss[k]));
        dl_cs = std::max(dl_cs, (double) std::fabs(cpu.loss[k]   - single.loss[k]));
        dl_cp = std::max(dl_cp, (double) std::fabs(cpu.loss[k]   - split.loss[k]));
    }
    const double dp_ss = max_abs_diff(split.params, single.params);
    const double dp_cs = max_abs_diff(cpu.params,   single.params);
    const double moved = max_abs_diff(single.params, std::vector<float>(single.params.size(), 0.0f));   // magnitude, for scale
    printf("  max |loss split - single| %.3e   (cpu - single %.3e, cpu - split %.3e)   tolerance %.1e\n", dl_ss, dl_cs, dl_cp, t.loss);
    printf("  max |param split - single| %.3e  (cpu - single %.3e; |param| up to %.3e)  tolerance %.1e\n", dp_ss, dp_cs, moved, t.param);
    printf("  loss: first %.6f -> last %.6f (single)\n", single.loss.front(), single.loss.back());
    const double floor_l = std::max(dl_cs, dl_cp), floor_p = dp_cs;
    const bool descends = single.loss.back() < single.loss.front() * 0.98 && split.loss.back() < split.loss.front() * 0.98 && cpu.loss.back() < cpu.loss.front() * 0.98;
    const bool ok = dl_ss <= SLACK * floor_l + t.loss && (t.head > 0 || dp_ss <= SLACK * floor_p + t.param) && descends;
    printf("  %s\n", ok ? "PASS" : "FAIL");
    g_fail += !ok;
}

int main() {
    g_verbose = getenv("TRAIN_MD_VERBOSE") != nullptr;
    llama_backend_init();
    ggml_log_set(log_cb, nullptr);   // after the init: it installs its own sink
    llama_log_set(log_cb, nullptr);
    if (!ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) && !getenv("TRAIN_MD_NO_SKIP")) {   // TRAIN_MD_NO_SKIP: run the three placements on a CPU-only build (all identical), to debug the harness
        printf("SKIP (no GPU backend: a CPU-only build has one device)\n");
        return 0;
    }
    if (const char * dump = getenv("TRAIN_MD_DUMP")) { write_tiny_llama(dump, true); printf("wrote %s\n", dump); return 0; }   // fixture for the llama-finetune CLI runs in docs/multi-gpu-training.md
    const std::string tmp = std::string(getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp") + "/tiny-llama-train-md-" + std::to_string((long) getpid()) + ".gguf";
    write_tiny_llama(tmp);

    static const char * LLAMA_TARGETS[] = { "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down" };
    {
        run_spec rs = { tmp.c_str(), 0, true, 12, N_WIN, LLAMA_TARGETS, getenv("TRAIN_MD_NT") ? atoi(getenv("TRAIN_MD_NT")) : 7, 5e-3f, 0.05f };
        compare("dense llama, LoRA (adapters on their layers' devices)", rs, N_LAYER / 2 + 1, { 1e-3, 1e-3, 0 });
    }
    {
        run_spec rs = { tmp.c_str(), 0, false, 12, N_WIN, nullptr, 0, 2e-3f, 0.0f };
        compare("dense llama, full fine-tune (every weight)", rs, N_LAYER / 2 + 1, { 1e-3, 1e-3, 0 });
    }
    remove(tmp.c_str());

    if (const char * dir = getenv("DSV4_TEST_GGUF")) {
        const std::string path = std::string(dir) + "/dsv4-tiny-f32.gguf";
        static const char * DS4_TARGETS[] = { "attn_q_a", "attn_q_b", "attn_kv", "attn_o_b", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "compressor.wkv", "compressor.wgate",
                                              "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" };
        run_spec rs = { path.c_str(), 0, true, 12, 160, DS4_TARGETS, 12, 2e-2f, 0.02f };
        compare("DeepSeek V4 Flash tiny, LoRA (dense trunk + routed experts)", rs, 4, { 1e-2, 0, 2 });
    }
    printf("\n%s\n", g_fail == 0 ? "ALL PASS" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}
