// dsv4-dump-run: decode a token file through the real llama_decode path of a deepseek4 GGUF with LLAMA_DSV4_DUMP_LAYERS set, CPU only unless --ngl N (Task 11.5).
//   dsv4-dump-run MODEL.gguf TOKENS.txt OUT_DIR [--n-decode 8] [--chunk 512] [--layers all|0,3,5-7] [--threads N] [--logits-out FILE] [--n-ctx N] [--ngl N]
// TOKENS.txt: whitespace separated token ids. The first N - n_decode tokens are the prefill (in ubatches of --chunk), every following token one decode step
// (the shape tests/deepseek4/real_layer_diff.py expects). OUT_DIR gets the dump (src/llama-dsv4-dump.h); --logits-out writes the logits of every position
// (float32 [n_tokens][n_vocab]). Used by the real_layer_diff tests (tiny GGUFs) and by the real-weight runs (a `convert --layers` subset GGUF) of Task 9 part B.
#include "llama.h"
#include "llama-model.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

static void log_cb(ggml_log_level level, const char * text, void *) { if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr); }

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s MODEL.gguf TOKENS.txt OUT_DIR [--n-decode 8] [--chunk 512] [--layers all] [--threads N] [--logits-out FILE] [--n-ctx N] [--ngl N]\n", argv[0]);
        return 3;
    }
    const std::string model_path = argv[1], tok_path = argv[2], out_dir = argv[3];
    int n_decode = 8, chunk = 512, threads = (int) std::min(8u, std::thread::hardware_concurrency()), n_ctx = 0, ngl = 0;
    std::string layers = "all", logits_out;
    for (int i = 4; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--n-decode") n_decode = atoi(argv[i + 1]);
        else if (a == "--chunk") chunk = atoi(argv[i + 1]);
        else if (a == "--layers") layers = argv[i + 1];
        else if (a == "--threads") threads = atoi(argv[i + 1]);
        else if (a == "--logits-out") logits_out = argv[i + 1];
        else if (a == "--n-ctx") n_ctx = atoi(argv[i + 1]);
        else if (a == "--ngl") ngl = atoi(argv[i + 1]);   // 99 = every layer on the GPU backend (Task 11.5: CPU vs Vulkan dumps)
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 3; }
    }
    std::vector<int32_t> tok;
    {
        std::ifstream in(tok_path);
        long v;
        while (in >> v) tok.push_back((int32_t) v);
    }
    const int n = (int) tok.size();
    if (n <= n_decode || n_decode < 0) { fprintf(stderr, "need more than --n-decode tokens (got %d)\n", n); return 3; }
    setenv("LLAMA_DSV4_DUMP_LAYERS", layers.c_str(), 1);
    setenv("LLAMA_DSV4_DUMP_DIR", out_dir.c_str(), 1);

    llama_backend_init();
    llama_log_set(log_cb, nullptr);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    llama_model * m = llama_model_load_from_file(model_path.c_str(), mp);
    if (!m) { fprintf(stderr, "cannot load %s\n", model_path.c_str()); return 1; }
    if (m->arch != LLM_ARCH_DEEPSEEK4) { fprintf(stderr, "%s is not a deepseek4 model\n", model_path.c_str()); return 1; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx > 0 ? n_ctx : n + 16;
    cp.n_batch = cp.n_ubatch = chunk;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.n_spec_rollback = 16;
    llama_context * ctx = llama_init_from_model(m, cp);
    if (!ctx) { fprintf(stderr, "cannot create the context\n"); return 1; }
    const int64_t V = llama_vocab_n_tokens(llama_model_get_vocab(m));
    FILE * lf = logits_out.empty() ? nullptr : fopen(logits_out.c_str(), "wb");

    int pos = 0;
    auto run = [&](int cnt) {
        std::vector<llama_token> t(tok.begin() + pos, tok.begin() + pos + cnt);
        std::vector<llama_pos> p(cnt);
        std::vector<int32_t> ns(cnt, 1);
        std::vector<llama_seq_id> sid(cnt, 0);
        std::vector<llama_seq_id *> sp(cnt);
        std::vector<int8_t> lg(cnt, lf ? 1 : (pos + cnt == n ? 1 : 0));
        for (int i = 0; i < cnt; ++i) { p[i] = pos + i; sp[i] = &sid[i]; }
        llama_batch b = { cnt, t.data(), nullptr, p.data(), ns.data(), sp.data(), lg.data() };
        const int rc = llama_decode(ctx, b);
        if (rc != 0) { fprintf(stderr, "llama_decode failed (%d) at position %d\n", rc, pos); exit(1); }
        if (lf) {
            for (int i = 0; i < cnt; ++i) fwrite(llama_get_logits_ith(ctx, i), 4, (size_t) V, lf);
        }
        pos += cnt;
    };
    while (pos < n - n_decode) run(std::min(chunk, n - n_decode - pos));
    while (pos < n) run(1);
    if (lf) fclose(lf);
    llama_free(ctx);
    llama_model_free(m);
    llama_backend_free();
    printf("dsv4-dump-run: %d tokens (%d prefill + %d decode) dumped to %s\n", n, n - n_decode, n_decode, out_dir.c_str());
    return 0;
}
