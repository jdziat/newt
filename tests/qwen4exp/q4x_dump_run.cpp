// q4x-dump-run: decode a token file in ONE ubatch through a qwen4exp GGUF (CPU) and dump the per-layer tensors that
// tests/qwen4exp/real_layer_diff.py compares against the transformers float32 reference.
//
//   q4x-dump-run MODEL.gguf TOKENS.txt OUT_DIR --n N [--threads T] [--layers all|0-3] [--sub] [--logits-out FILE] [--n-logits K]
//
// Built twice from this one file: against llama (default) and against upstream llama.cpp (-DQ4X_UPSTREAM, include/llama.h; the
// graph tensor names are the same in both: l_out / l_last, hc_mixed, hc_inject, linear_attn_out, attn_output, ffn_out).
//
// Files in OUT_DIR (float32, [n_tokens][ne0] row-major):  l<L>.f32  the wide residual after layer L ([hc*d] per token); with --sub also
// l<L>.x_attn / .inj_attn / .y_attn / .x_ffn / .inj_ffn / .y_ffn (inj = the raw hc_inject tensor of the build: llama stores the
// logits, upstream stores logits / hc), written as  l<L>.<what>.f32. --logits-out writes the logits of the last K positions.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <vector>

#ifdef Q4X_UPSTREAM
#    include "llama.h"
#    define API(x) llama_##x
#    define LAYER_OUT "l_last"
using ctx_t   = llama_context;
using model_t = llama_model;
#else
#    include "llama.h"
#    include "llama-model.h"
#    define API(x) llama_##x
#    define LAYER_OUT "l_out"
using ctx_t   = llama_context;
using model_t = llama_model;
#endif

struct dump_state {
    std::string out_dir;
    bool sub = false;
    bool raw = false;                 // --raw: every named tensor of the selected layers, as l<L>.raw.<name>.<occurrence>
    int lo = 0, hi = 1 << 30;
    std::map<std::string, int> seen;  // name-il -> occurrences so far (hc_mixed etc. occur twice per layer)
    std::vector<uint8_t> buf;
    int n_dumped = 0;
};

static bool starts(const std::string & s, const char * p) { return s.rfind(p, 0) == 0; }

static bool cb_eval(ggml_tensor * t, bool ask, void * ud) {
    auto * st = (dump_state *) ud;
    const std::string name = t->name;
    const size_t dash = name.rfind('-');
    if (dash == std::string::npos) return false;
    const std::string base = name.substr(0, dash);
    char * end = nullptr;
    const int il = (int) strtol(name.c_str() + dash + 1, &end, 10);
    if (*end != 0 || il < st->lo || il > st->hi) return false;

    std::string tag;
    const int occ = [&] { return st->seen[name]; }();
    if (st->raw) {
        tag = "l" + std::to_string(il) + ".raw." + base + "." + std::to_string(occ);
    } else if (base == LAYER_OUT) {
        tag = "l" + std::to_string(il);
    } else if (st->sub) {
        // hc_mixed / hc_inject: first call of a layer is the attention block's, the second the FFN block's
        const char * blk = occ == 0 ? "attn" : "ffn";
        if (base == "hc_mixed") tag = "l" + std::to_string(il) + ".x_" + blk;
        else if (base == "hc_inject") tag = "l" + std::to_string(il) + ".inj_" + blk;
        else if (base == "linear_attn_out" || base == "attn_output") tag = "l" + std::to_string(il) + ".y_attn";
        else if (base == "ffn_out") tag = "l" + std::to_string(il) + ".y_ffn";
        else if (base == "ffn_moe_topk") tag = "l" + std::to_string(il) + ".moe_topk";   // I32 [n_expert_used][tokens]
        else if (base == "ffn_moe_probs") tag = "l" + std::to_string(il) + ".moe_probs";  // F32 [n_expert][tokens] (softmax of the router logits)
        else if (base == "ple_embd") tag = "l" + std::to_string(il) + ".ple_embd";
        else if (base == "ple_gate") tag = "l" + std::to_string(il) + ".ple_gate";
        else if (base == "ple_conv_out") tag = "l" + std::to_string(il) + ".ple_conv";
        else return false;
    } else {
        return false;
    }
    if (ask) return true;
    st->seen[name]++;
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32) { fprintf(stderr, "skip %s: type %d\n", name.c_str(), (int) t->type); return true; }
    const size_t n = ggml_nbytes(t);
    st->buf.resize(n);
    if (ggml_is_contiguous(t)) {
        ggml_backend_tensor_get(t, st->buf.data(), 0, n);
    } else {
        // gather row by row (ne0 contiguous, higher dims strided)
        const size_t row = t->ne[0] * sizeof(float);
        size_t o = 0;
        for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
            for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
                for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                    ggml_backend_tensor_get(t, st->buf.data() + o, i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1], row);
                    o += row;
                }
    }
    const size_t bytes = (size_t) ggml_nelements(t) * 4;   // f32 and i32 are both 4 bytes
    // one file per tensor; an ubatched run appends the ubatches in token order (every dumped tensor is [ne0][tokens of the ubatch] row-major)
    FILE * f = fopen((st->out_dir + "/" + tag + ".f32").c_str(), "ab");
    if (!f) { fprintf(stderr, "cannot write %s\n", tag.c_str()); exit(1); }
    fwrite(st->buf.data(), 1, bytes, f);
    fclose(f);
    st->n_dumped++;
    return true;
}

static void log_cb(ggml_log_level level, const char * text, void *) { static const bool all = getenv("Q4X_LOG") != nullptr; if (all || level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr); }

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s MODEL.gguf TOKENS.txt OUT_DIR --n N [--threads T] [--layers all|a-b] [--sub] [--logits-out F] [--n-logits K] [--fa 0|1] [--ubatch U] [--ngl N] [--kv f32|f16|q8_0]\n", argv[0]); return 3; }
    const std::string model_path = argv[1], tok_path = argv[2];
    dump_state st;
    st.out_dir = argv[3];
    int n = 0, threads = 4, n_logits = 0, fa = -1, ubatch = 0, ngl = 0;
    std::string kv_type;   // --kv: type of the K and V cache (default: the library's, f16)
    std::string logits_out;
    for (int i = 4; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--sub") st.sub = true;
        else if (a == "--raw") st.raw = true;
        else if (i + 1 < argc && a == "--n") n = atoi(argv[++i]);
        else if (i + 1 < argc && a == "--threads") threads = atoi(argv[++i]);
        else if (i + 1 < argc && a == "--logits-out") logits_out = argv[++i];
        else if (i + 1 < argc && a == "--n-logits") n_logits = atoi(argv[++i]);
        else if (i + 1 < argc && a == "--fa") fa = atoi(argv[++i]);
        else if (i + 1 < argc && a == "--ubatch") ubatch = atoi(argv[++i]);
        else if (i + 1 < argc && a == "--kv") kv_type = argv[++i];
        else if (i + 1 < argc && a == "--ngl") ngl = atoi(argv[++i]);   // layers offloaded to the device (Vulkan); 0 = CPU
        else if (i + 1 < argc && a == "--layers") {
            const std::string v = argv[++i];
            if (v != "all") { st.lo = atoi(v.c_str()); const size_t p = v.find('-'); st.hi = p == std::string::npos ? st.lo : atoi(v.c_str() + p + 1); }
        } else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 3; }
    }
    std::vector<int32_t> tok;
    { std::ifstream in(tok_path); long v; while (in >> v) tok.push_back((int32_t) v); }
    if (n > 0 && n < (int) tok.size()) tok.resize(n);
    n = (int) tok.size();
    if (n <= 0) { fprintf(stderr, "no tokens\n"); return 3; }
    if (n_logits <= 0 || n_logits > n) n_logits = n;
    if (ubatch <= 0 || ubatch > n) ubatch = n;

#ifdef Q4X_UPSTREAM
    llama_backend_init();
    llama_log_set(log_cb, nullptr);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;   // mmap is the default load mode of both upstream trees
    model_t * m = llama_model_load_from_file(model_path.c_str(), mp);
    if (!m) { fprintf(stderr, "cannot load %s\n", model_path.c_str()); return 1; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n; cp.n_batch = n; cp.n_ubatch = ubatch; cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = threads;
    if (fa == 0) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (fa == 1) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval = cb_eval; cp.cb_eval_user_data = &st;
    ctx_t * ctx = llama_init_from_model(m, cp);
    if (!ctx) { fprintf(stderr, "cannot create the context\n"); return 1; }
    const int64_t V = llama_vocab_n_tokens(llama_model_get_vocab(m));
    llama_batch b = llama_batch_init(n, 0, 1);
    b.n_tokens = n;
    for (int i = 0; i < n; ++i) { b.token[i] = tok[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
    if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
#else
    llama_backend_init();
    llama_log_set(log_cb, nullptr);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    mp.load_mode = ngl == 0 ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    model_t * m = llama_model_load_from_file(model_path.c_str(), mp);
    if (!m) { fprintf(stderr, "cannot load %s\n", model_path.c_str()); return 1; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n; cp.n_batch = n; cp.n_ubatch = ubatch; cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = threads;
    if (fa == 0) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (fa == 1) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (kv_type == "f32") { cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32; }
    else if (kv_type == "q8_0") { cp.type_k = GGML_TYPE_Q8_0; cp.type_v = GGML_TYPE_Q8_0; }
    else if (!kv_type.empty() && kv_type != "f16") { fprintf(stderr, "--kv: f32, f16 or q8_0\n"); return 3; }
    cp.cb_eval = cb_eval; cp.cb_eval_user_data = &st;
    ctx_t * ctx = llama_init_from_model(m, cp);
    if (!ctx) { fprintf(stderr, "cannot create the context\n"); return 1; }
    const int64_t V = llama_vocab_n_tokens(llama_model_get_vocab(m));
    std::vector<llama_pos> p(n);
    std::vector<int32_t> ns(n, 1);
    std::vector<llama_seq_id> sid(n, 0);
    std::vector<llama_seq_id *> sp(n);
    std::vector<int8_t> lg(n);
    for (int i = 0; i < n; ++i) { p[i] = i; sp[i] = &sid[i]; lg[i] = 1; }
    llama_batch b = { n, tok.data(), nullptr, p.data(), ns.data(), sp.data(), lg.data() };
    if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
#endif
    if (!logits_out.empty()) {
        FILE * lf = fopen(logits_out.c_str(), "wb");
        for (int i = n - n_logits; i < n; ++i) fwrite(API(get_logits_ith)(ctx, i), 4, (size_t) V, lf);
        fclose(lf);
    }
    printf("q4x-dump-run: %d tokens, %d tensors dumped to %s\n", n, st.n_dumped, st.out_dir.c_str());
    return 0;
}
